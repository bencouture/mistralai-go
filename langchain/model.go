// Package langchain adapts Mistral chat completions to langchaingo's Model interface.
package langchain

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"

	sdk "github.com/bencouture/mistralai-go"
	"github.com/tmc/langchaingo/llms"
)

type model struct {
	client *sdk.Client
	name   string
}

// New creates a langchaingo model using a Mistral API key and model name.
// Options configure the underlying Mistral client.
func New(key, name string, options ...sdk.ClientOption) (llms.Model, error) {
	client, err := sdk.NewClient(key, options...)
	if err != nil {
		return nil, err
	}
	return &model{client: client, name: name}, nil
}

func (m *model) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	return llms.GenerateFromSinglePrompt(ctx, m, prompt, opts...)
}

func (m *model) GenerateContent(ctx context.Context, messages []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	cfg := llms.CallOptions{Model: m.name, Temperature: math.NaN(), TopP: math.NaN(), FrequencyPenalty: math.NaN(), PresencePenalty: math.NaN(), Seed: math.MinInt}
	for _, opt := range opts {
		opt(&cfg)
	}
	if cfg.Model == "" {
		cfg.Model = m.name
	}
	if cfg.TopK != 0 || cfg.MinLength != 0 || cfg.MaxLength != 0 || cfg.RepetitionPenalty != 0 || cfg.WebSearchOptions != nil || cfg.StreamingReasoningFunc != nil {
		return nil, errors.New("mistral langchain: unsupported generation option")
	}
	if len(cfg.Functions) != 0 && len(cfg.Tools) != 0 || cfg.FunctionCallBehavior != "" && cfg.ToolChoice != nil {
		return nil, errors.New("mistral langchain: conflicting function and tool options")
	}
	for i := range cfg.Functions {
		cfg.Tools = append(cfg.Tools, llms.Tool{Type: "function", Function: &cfg.Functions[i]})
	}
	if cfg.FunctionCallBehavior != "" {
		cfg.ToolChoice = string(cfg.FunctionCallBehavior)
	}
	req := sdk.ChatCompletionRequest{Model: cfg.Model, MaxTokens: cfg.MaxTokens, Stop: cfg.StopWords, Metadata: cfg.Metadata}
	if !math.IsNaN(cfg.Temperature) {
		req.Temperature = &cfg.Temperature
	}
	if !math.IsNaN(cfg.TopP) {
		req.TopP = &cfg.TopP
	}
	if !math.IsNaN(cfg.FrequencyPenalty) {
		req.FrequencyPenalty = &cfg.FrequencyPenalty
	}
	if !math.IsNaN(cfg.PresencePenalty) {
		req.PresencePenalty = &cfg.PresencePenalty
	}
	if cfg.Seed != math.MinInt {
		req.RandomSeed = &cfg.Seed
	}
	if cfg.N != 0 && cfg.CandidateCount != 0 && cfg.N != cfg.CandidateCount {
		return nil, errors.New("mistral langchain: conflicting choice counts")
	}
	n := cfg.N
	if n == 0 {
		n = cfg.CandidateCount
	}
	if n != 0 {
		req.N = &n
	}
	if cfg.JSONMode || cfg.ResponseMIMEType == "application/json" {
		req.ResponseFormat = &sdk.ResponseFormat{Type: sdk.ResponseFormatJSONObject}
	} else if cfg.ResponseMIMEType != "" && cfg.ResponseMIMEType != "text/plain" {
		return nil, fmt.Errorf("mistral langchain: unsupported response MIME type %q", cfg.ResponseMIMEType)
	}
	for _, tool := range cfg.Tools {
		if tool.Type != "function" || tool.Function == nil {
			return nil, fmt.Errorf("mistral langchain: unsupported tool %q", tool.Type)
		}
		raw, err := json.Marshal(tool.Function.Parameters)
		if err != nil {
			return nil, err
		}
		var params map[string]any
		if string(raw) != "null" {
			if err := json.Unmarshal(raw, &params); err != nil {
				return nil, fmt.Errorf("mistral langchain: tool parameters: %w", err)
			}
		}
		t := sdk.FunctionTool(tool.Function.Name, tool.Function.Description, params)
		t.Function.Strict = tool.Function.Strict
		req.Tools = append(req.Tools, t)
	}
	if cfg.ToolChoice != nil {
		raw, err := json.Marshal(cfg.ToolChoice)
		if err != nil {
			return nil, fmt.Errorf("mistral langchain: tool choice: %w", err)
		}
		if err := json.Unmarshal(raw, &req.ToolChoice); err != nil {
			return nil, fmt.Errorf("mistral langchain: tool choice: %w", err)
		}
	}
	for _, msg := range messages {
		var role string
		switch msg.Role {
		case llms.ChatMessageTypeHuman, llms.ChatMessageTypeGeneric:
			role = sdk.RoleUser
		case llms.ChatMessageTypeSystem:
			role = sdk.RoleSystem
		case llms.ChatMessageTypeAI:
			role = sdk.RoleAssistant
		case llms.ChatMessageTypeTool:
			role = sdk.RoleTool
		default:
			return nil, fmt.Errorf("mistral langchain: unsupported role %q", msg.Role)
		}
		if role == sdk.RoleTool {
			if len(msg.Parts) != 1 {
				return nil, errors.New("mistral langchain: tool message requires one result")
			}
			result, ok := msg.Parts[0].(llms.ToolCallResponse)
			if !ok {
				return nil, errors.New("mistral langchain: tool message requires a tool result")
			}
			req.Messages = append(req.Messages, sdk.ToolMessage(result.ToolCallID, result.Name, result.Content))
			continue
		}
		var parts []sdk.ChatMessageContentPart
		var calls []sdk.ToolCall
		for _, part := range msg.Parts {
			switch p := part.(type) {
			case llms.TextContent:
				parts = append(parts, sdk.TextPart(p.Text))
			case llms.ImageURLContent:
				if p.Detail != "" {
					return nil, errors.New("mistral langchain: image detail is unsupported")
				}
				parts = append(parts, sdk.ImageURLPart(p.URL))
			case llms.BinaryContent:
				if !strings.HasPrefix(p.MIMEType, "image/") {
					return nil, fmt.Errorf("mistral langchain: unsupported binary MIME type %q", p.MIMEType)
				}
				parts = append(parts, sdk.ImageURLPart(p.String()))
			case llms.ToolCall:
				if role != sdk.RoleAssistant || p.FunctionCall == nil {
					return nil, errors.New("mistral langchain: invalid assistant tool call")
				}
				calls = append(calls, sdk.ToolCall{ID: p.ID, Type: p.Type, Function: sdk.FunctionCall{Name: p.FunctionCall.Name, Arguments: p.FunctionCall.Arguments}})
			default:
				return nil, fmt.Errorf("mistral langchain: unsupported prompt part %T", part)
			}
		}
		message := sdk.ChatMessage{Role: role, ToolCalls: calls}
		if len(parts) > 0 {
			message.Content = parts
		}
		req.Messages = append(req.Messages, message)
	}
	if cfg.StreamingFunc != nil {
		return m.stream(ctx, req, cfg.StreamingFunc)
	}
	resp, err := m.client.ChatCompletion(ctx, req)
	if err != nil {
		return nil, err
	}
	if len(resp.Choices) == 0 {
		return nil, errors.New("mistral: chat response has no choices")
	}
	out := &llms.ContentResponse{}
	for _, c := range resp.Choices {
		choice := &llms.ContentChoice{StopReason: c.FinishReason, GenerationInfo: map[string]any{"prompt_tokens": resp.Usage.PromptTokens, "completion_tokens": resp.Usage.CompletionTokens, "total_tokens": resp.Usage.TotalTokens}}
		choice.Content = contentText(c.Message.Content)
		for _, call := range c.Message.ToolCalls {
			choice.ToolCalls = append(choice.ToolCalls, llms.ToolCall{ID: call.ID, Type: call.Type, FunctionCall: &llms.FunctionCall{Name: call.Function.Name, Arguments: call.Function.Arguments}})
		}
		if len(choice.ToolCalls) > 0 {
			choice.FuncCall = choice.ToolCalls[0].FunctionCall
		}
		out.Choices = append(out.Choices, choice)
	}
	return out, nil
}

func contentText(content any) string {
	var text strings.Builder
	switch v := content.(type) {
	case string:
		return v
	case sdk.TextContent:
		return string(v)
	case []sdk.ChatMessageContentPart:
		for _, p := range v {
			if p.Type == sdk.ContentPartText {
				text.WriteString(p.Text)
			}
		}
	case []any:
		for _, b := range v {
			p, _ := b.(map[string]any)
			if p["type"] == sdk.ContentPartText {
				s, _ := p["text"].(string)
				text.WriteString(s)
			}
		}
	}
	return text.String()
}
