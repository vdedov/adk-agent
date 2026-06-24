package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/agent/llmagent"
	"google.golang.org/adk/cmd/launcher"
	"google.golang.org/adk/cmd/launcher/full"
	"google.golang.org/adk/tool"
	"google.golang.org/adk/tool/functiontool"

	"adk-agent/model/ollama"
)

// timeArgs is the input for the get_current_time tool.
type timeArgs struct {
	// Timezone is an IANA timezone name, e.g. "Asia/Tokyo" or "Europe/Moscow".
	Timezone string `json:"timezone"`
}

// timeResult is the output of the get_current_time tool.
type timeResult struct {
	CurrentTime string `json:"current_time"`
	Timezone    string `json:"timezone"`
}

func getCurrentTime(_ tool.Context, args timeArgs) (timeResult, error) {
	loc, err := time.LoadLocation(args.Timezone)
	if err != nil {
		return timeResult{}, fmt.Errorf("unknown IANA timezone %q: %w", args.Timezone, err)
	}
	return timeResult{
		CurrentTime: time.Now().In(loc).Format(time.RFC1123),
		Timezone:    args.Timezone,
	}, nil
}

func main() {
	ctx := context.Background()

	llmModel := ollama.NewModel(os.Getenv("OLLAMA_HOST"), "qwen3:8b")
	// llmModel := ollama.NewModel(os.Getenv("OLLAMA_HOST"), "qwen3.5:0.8b")

	getTimeTool, err := functiontool.New(functiontool.Config{
		Name:        "get_current_time",
		Description: `Returns the current date and time for a given IANA timezone (e.g. "Asia/Tokyo").`,
	}, getCurrentTime)
	if err != nil {
		log.Fatalf("Failed to create get_current_time tool: %v", err)
	}

	timeAgent, err := llmagent.New(llmagent.Config{
		Name:        "hello_time_agent",
		Model:       llmModel,
		Description: "Tells the current time in a specified city.",
		Instruction: "You are a helpful assistant that tells the current time in a city. " +
			"When asked for the time in a city, work out its IANA timezone name " +
			"(for example Tokyo -> Asia/Tokyo, Moscow -> Europe/Moscow) and call the " +
			"get_current_time tool with that timezone.",
		Tools: []tool.Tool{
			getTimeTool,
		},
	})
	if err != nil {
		log.Fatalf("Failed to create agent: %v", err)
	}

	config := &launcher.Config{
		AgentLoader: agent.NewSingleLoader(timeAgent),
	}

	l := full.NewLauncher()
	if err = l.Execute(ctx, config, os.Args[1:]); err != nil {
		log.Fatalf("Run failed: %v\n\n%s", err, l.CommandLineSyntax())
	}
}
