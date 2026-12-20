package langchain

import (
	"context"
	"errors"
	"io"
	"sort"

	sdk "github.com/bencouture/mistralai-go"
	"github.com/tmc/langchaingo/llms"
)

func (m *model) stream(ctx context.Context, req sdk.ChatCompletionRequest, callback func(context.Context, []byte) error) (*llms.ContentResponse, error) {
	stream, err := m.client.ChatCompletionStream(ctx, req)
	if err != nil {
		return nil, err
	}
	defer stream.Close()
	choices := map[int]*llms.ContentChoice{}
	tools := map[int]map[int]*llms.ToolCall{}
	var usage *sdk.UsageInfo
	for {
		event, err := stream.Recv()
		if errors.Is(err, io.EOF) {
			if !stream.Completed() {
				return nil, sdk.ErrIncompleteStream
			}
			break
		}
		if err != nil {
			return nil, err
		}
		if event.Usage != nil {
			usage = event.Usage
		}
		for _, item := range event.Choices {
			choice := choices[item.Index]
			if choice == nil {
				choice = &llms.ContentChoice{}
				choices[item.Index] = choice
			}
			text := contentText(item.Delta.Content)
			choice.Content += text
			if item.Index == 0 && text != "" {
				if err := callback(ctx, []byte(text)); err != nil {
					return nil, err
				}
			}
			if item.FinishReason != "" {
				choice.StopReason = item.FinishReason
			}
			for _, delta := range item.Delta.ToolCalls {
				if delta.Index == nil {
					return nil, errors.New("mistral langchain: streamed tool call missing index")
				}
				if tools[item.Index] == nil {
					tools[item.Index] = map[int]*llms.ToolCall{}
				}
				call := tools[item.Index][*delta.Index]
				if call == nil {
					call = &llms.ToolCall{FunctionCall: &llms.FunctionCall{}}
					tools[item.Index][*delta.Index] = call
				}
				if delta.ID != "" {
					call.ID = delta.ID
				}
				if delta.Type != "" {
					call.Type = delta.Type
				}
				call.FunctionCall.Name += delta.Function.Name
				call.FunctionCall.Arguments += delta.Function.Arguments
			}
		}
	}
	if len(choices) == 0 {
		return nil, errors.New("mistral: chat response has no choices")
	}
	indices := make([]int, 0, len(choices))
	for i := range choices {
		indices = append(indices, i)
	}
	sort.Ints(indices)
	result := &llms.ContentResponse{}
	for _, i := range indices {
		choice := choices[i]
		ti := make([]int, 0, len(tools[i]))
		for j := range tools[i] {
			ti = append(ti, j)
		}
		sort.Ints(ti)
		for _, j := range ti {
			choice.ToolCalls = append(choice.ToolCalls, *tools[i][j])
		}
		if len(choice.ToolCalls) > 0 {
			choice.FuncCall = choice.ToolCalls[0].FunctionCall
		}
		if usage != nil {
			choice.GenerationInfo = map[string]any{"prompt_tokens": usage.PromptTokens, "completion_tokens": usage.CompletionTokens, "total_tokens": usage.TotalTokens}
		}
		result.Choices = append(result.Choices, choice)
	}
	return result, nil
}
