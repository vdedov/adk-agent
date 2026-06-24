// Package ollama implements the [model.LLM] interface backed by a local Ollama server.
package ollama

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"net/http"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/model"
)

// ollamaModel implements model.LLM by calling Ollama's native /api/chat endpoint.
type ollamaModel struct {
	baseURL    string
	modelName  string
	httpClient *http.Client
}

// NewModel returns a [model.LLM] backed by an Ollama server.
//
// baseURL is the address of the Ollama server (e.g. "http://localhost:11434");
// if empty it defaults to "http://localhost:11434". modelName is the name of a
// model pulled into Ollama (e.g. "qwen3:8b").
func NewModel(baseURL, modelName string) model.LLM {
	if baseURL == "" {
		baseURL = "http://localhost:11434"
	} else if !strings.Contains(baseURL, "://") {
		// OLLAMA_HOST is conventionally set to a bare "host:port" without scheme.
		baseURL = "http://" + baseURL
	}
	return &ollamaModel{
		baseURL:    strings.TrimSuffix(baseURL, "/"),
		modelName:  modelName,
		httpClient: http.DefaultClient,
	}
}

func (m *ollamaModel) Name() string {
	return m.modelName
}

// GenerateContent calls the underlying Ollama model. Ollama is always called
// non-streaming; the single resulting response is yielded once regardless of
// the stream argument.
func (m *ollamaModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		resp, err := m.generate(ctx, req)
		yield(resp, err)
	}
}

func (m *ollamaModel) generate(ctx context.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
	chatReq := chatRequest{
		Model:    m.resolveModelName(req),
		Stream:   false,
		Messages: toMessages(req),
		Tools:    toTools(req),
		Options:  toOptions(req),
	}

	body, err := json.Marshal(chatReq)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal ollama request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, m.baseURL+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("failed to build ollama request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")

	httpResp, err := m.httpClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("failed to call ollama: %w", err)
	}
	defer httpResp.Body.Close()

	respBody, err := io.ReadAll(httpResp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read ollama response: %w", err)
	}
	if httpResp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("ollama returned status %d: %s", httpResp.StatusCode, respBody)
	}

	var chatResp chatResponse
	if err := json.Unmarshal(respBody, &chatResp); err != nil {
		return nil, fmt.Errorf("failed to unmarshal ollama response: %w", err)
	}

	return toLLMResponse(&chatResp), nil
}

// resolveModelName returns the model name to use for the call, preferring
// req.Model (which can be set by a BeforeModelCallback) over the
// construction-time name.
func (m *ollamaModel) resolveModelName(req *model.LLMRequest) string {
	if req.Model != "" {
		return req.Model
	}
	return m.modelName
}

// chatRequest mirrors Ollama's /api/chat request body.
type chatRequest struct {
	Model    string         `json:"model"`
	Messages []chatMessage  `json:"messages"`
	Tools    []chatTool     `json:"tools,omitempty"`
	Stream   bool           `json:"stream"`
	Options  map[string]any `json:"options,omitempty"`
}

type chatMessage struct {
	Role      string         `json:"role"`
	Content   string         `json:"content"`
	ToolName  string         `json:"tool_name,omitempty"`
	ToolCalls []chatToolCall `json:"tool_calls,omitempty"`
}

type chatToolCall struct {
	ID       string           `json:"id,omitempty"`
	Function chatToolCallFunc `json:"function"`
}

type chatToolCallFunc struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type chatTool struct {
	Type     string       `json:"type"`
	Function chatToolFunc `json:"function"`
}

type chatToolFunc struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

// chatResponse mirrors Ollama's /api/chat response body.
type chatResponse struct {
	Message         chatMessage `json:"message"`
	DoneReason      string      `json:"done_reason"`
	PromptEvalCount int32       `json:"prompt_eval_count"`
	EvalCount       int32       `json:"eval_count"`
}

// toMessages converts the system instruction and content history into Ollama
// chat messages.
func toMessages(req *model.LLMRequest) []chatMessage {
	var msgs []chatMessage
	if req.Config != nil && req.Config.SystemInstruction != nil {
		if text := partsText(req.Config.SystemInstruction.Parts); text != "" {
			msgs = append(msgs, chatMessage{Role: "system", Content: text})
		}
	}
	for _, content := range req.Contents {
		if content == nil {
			continue
		}
		msgs = append(msgs, contentToMessages(content)...)
	}
	return msgs
}

// contentToMessages converts a single genai.Content into one or more Ollama
// messages. A model turn with function calls becomes one assistant message
// carrying tool_calls; a user turn carrying function responses becomes one
// "tool" message per response, since Ollama expects results as separate
// messages matched to their tool by name.
func contentToMessages(content *genai.Content) []chatMessage {
	role := "user"
	if content.Role == "model" {
		role = "assistant"
	}

	var msgs []chatMessage
	var text strings.Builder
	var toolCalls []chatToolCall

	flush := func() {
		if text.Len() == 0 && len(toolCalls) == 0 {
			return
		}
		msgs = append(msgs, chatMessage{Role: role, Content: text.String(), ToolCalls: toolCalls})
		text.Reset()
		toolCalls = nil
	}

	for _, part := range content.Parts {
		switch {
		case part == nil:
			continue
		case part.FunctionResponse != nil:
			flush()
			b, _ := json.Marshal(part.FunctionResponse.Response)
			msgs = append(msgs, chatMessage{Role: "tool", Content: string(b), ToolName: part.FunctionResponse.Name})
		case part.FunctionCall != nil:
			toolCalls = append(toolCalls, chatToolCall{
				ID: part.FunctionCall.ID,
				Function: chatToolCallFunc{
					Name:      part.FunctionCall.Name,
					Arguments: part.FunctionCall.Args,
				},
			})
		case part.Text != "":
			text.WriteString(part.Text)
		}
	}
	flush()
	return msgs
}

func partsText(parts []*genai.Part) string {
	var sb strings.Builder
	for _, part := range parts {
		if part != nil {
			sb.WriteString(part.Text)
		}
	}
	return sb.String()
}

// toTools converts genai function declarations (populated by the ADK from
// agent tools) into Ollama tool definitions.
func toTools(req *model.LLMRequest) []chatTool {
	if req.Config == nil {
		return nil
	}
	var tools []chatTool
	for _, t := range req.Config.Tools {
		if t == nil {
			continue
		}
		for _, fd := range t.FunctionDeclarations {
			if fd == nil {
				continue
			}
			tools = append(tools, chatTool{
				Type: "function",
				Function: chatToolFunc{
					Name:        fd.Name,
					Description: fd.Description,
					Parameters:  declarationParameters(fd),
				},
			})
		}
	}
	return tools
}

// declarationParameters extracts the parameter schema of a function
// declaration as a plain JSON Schema map. ADK tools populate either the
// genai-flavored Parameters field (uppercase type names, e.g. tools declared
// directly with genai types) or ParametersJsonSchema (standard JSON Schema,
// e.g. tools created via functiontool.New from a Go function); the latter is
// round-tripped through JSON since its concrete type varies by schema library.
func declarationParameters(fd *genai.FunctionDeclaration) map[string]any {
	if fd.Parameters != nil {
		return schemaToJSONSchema(fd.Parameters)
	}
	if fd.ParametersJsonSchema != nil {
		b, err := json.Marshal(fd.ParametersJsonSchema)
		if err != nil {
			return nil
		}
		var out map[string]any
		if err := json.Unmarshal(b, &out); err != nil {
			return nil
		}
		return out
	}
	return nil
}

// schemaToJSONSchema converts a genai.Schema (uppercase type names, e.g.
// "OBJECT") into a plain JSON Schema map (lowercase type names) as expected
// by Ollama's tool parameters.
func schemaToJSONSchema(s *genai.Schema) map[string]any {
	if s == nil {
		return nil
	}
	out := map[string]any{}
	if s.Type != "" {
		out["type"] = strings.ToLower(string(s.Type))
	}
	if s.Description != "" {
		out["description"] = s.Description
	}
	if len(s.Enum) > 0 {
		out["enum"] = s.Enum
	}
	if len(s.Properties) > 0 {
		props := make(map[string]any, len(s.Properties))
		for name, prop := range s.Properties {
			props[name] = schemaToJSONSchema(prop)
		}
		out["properties"] = props
	}
	if len(s.Required) > 0 {
		out["required"] = s.Required
	}
	if s.Items != nil {
		out["items"] = schemaToJSONSchema(s.Items)
	}
	return out
}

// toOptions maps the subset of genai.GenerateContentConfig sampling
// parameters that Ollama supports.
func toOptions(req *model.LLMRequest) map[string]any {
	cfg := req.Config
	if cfg == nil {
		return nil
	}
	opts := map[string]any{}
	if cfg.Temperature != nil {
		opts["temperature"] = *cfg.Temperature
	}
	if cfg.TopP != nil {
		opts["top_p"] = *cfg.TopP
	}
	if cfg.TopK != nil {
		opts["top_k"] = *cfg.TopK
	}
	if cfg.MaxOutputTokens != 0 {
		opts["num_predict"] = cfg.MaxOutputTokens
	}
	if len(opts) == 0 {
		return nil
	}
	return opts
}

// toLLMResponse converts an Ollama chat response into the ADK's model.LLMResponse.
func toLLMResponse(resp *chatResponse) *model.LLMResponse {
	var parts []*genai.Part
	if resp.Message.Content != "" {
		parts = append(parts, genai.NewPartFromText(resp.Message.Content))
	}
	for _, tc := range resp.Message.ToolCalls {
		parts = append(parts, &genai.Part{
			FunctionCall: &genai.FunctionCall{
				ID:   tc.ID,
				Name: tc.Function.Name,
				Args: tc.Function.Arguments,
			},
		})
	}

	finishReason := genai.FinishReasonStop
	if resp.DoneReason == "length" {
		finishReason = genai.FinishReasonMaxTokens
	}

	return &model.LLMResponse{
		Content: &genai.Content{
			Role:  "model",
			Parts: parts,
		},
		TurnComplete: true,
		FinishReason: finishReason,
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:     resp.PromptEvalCount,
			CandidatesTokenCount: resp.EvalCount,
		},
	}
}

var _ model.LLM = &ollamaModel{}
