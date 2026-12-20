package langchain

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	sdk "github.com/bencouture/mistralai-go"
	"github.com/tmc/langchaingo/llms"
)

func TestPaperlessPrompts(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer key" {
			t.Errorf("unexpected request: %s %s", r.URL.Path, r.Header.Get("Authorization"))
		}
		var request struct {
			Model    string `json:"model"`
			Messages []struct {
				Content []sdk.ChatMessageContentPart `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
			return
		}
		if request.Model != "vision" || len(request.Messages) != 1 || len(request.Messages[0].Content) == 0 {
			t.Errorf("unexpected request: %+v", request)
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":[{"type":"thinking"},{"type":"text","text":"Invoice"}]},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()
	client, err := New("key", "vision", sdk.WithBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}
	text, err := client.Call(context.Background(), "Suggest a title")
	if err != nil || text != "Invoice" {
		t.Fatalf("Call: %q, %v", text, err)
	}
	response, err := client.GenerateContent(context.Background(), []llms.MessageContent{{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.ImageURLPart("data:image/jpeg;base64,YQ=="), llms.TextPart("Read")}}}, llms.WithTemperature(0), llms.WithMaxTokens(512))
	if err != nil {
		t.Fatal(err)
	}
	if len(response.Choices) != 1 || response.Choices[0].Content != "Invoice" || response.Choices[0].StopReason != "stop" {
		t.Fatalf("unexpected response: %+v", response)
	}
}

func TestToolsAndOptions(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages       []json.RawMessage `json:"messages"`
			Tools          []json.RawMessage `json:"tools"`
			N              int               `json:"n"`
			TopP           *float64          `json:"top_p"`
			RandomSeed     *int              `json:"random_seed"`
			ResponseFormat map[string]any    `json:"response_format"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		if len(body.Messages) != 4 || len(body.Tools) != 1 || body.N != 2 || body.TopP == nil || *body.TopP != 0 || body.RandomSeed == nil || *body.RandomSeed != 0 || body.ResponseFormat["type"] != "json_object" {
			t.Errorf("unexpected request: %+v", body)
		}
		var msg struct {
			Role       string `json:"role"`
			ToolCallID string `json:"tool_call_id"`
		}
		if err := json.Unmarshal(body.Messages[3], &msg); err != nil || msg.Role != "tool" || msg.ToolCallID != "call1" {
			t.Errorf("tool result: %+v, %v", msg, err)
		}
		fmt.Fprint(w, `{"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7},"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call2","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":"tool_calls"},{"message":{"role":"assistant","content":"second"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()
	client, err := New("key", "model", sdk.WithBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}
	messages := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "system"),
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
		{Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{llms.ToolCall{ID: "call1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"}}}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: "call1", Content: "result"}}},
	}
	resp, err := client.GenerateContent(context.Background(), messages, llms.WithTopP(0), llms.WithSeed(0), llms.WithN(2), llms.WithJSONMode(), llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "lookup", Parameters: map[string]any{"type": "object"}}}}))
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Choices) != 2 || len(resp.Choices[0].ToolCalls) != 1 || resp.Choices[0].ToolCalls[0].FunctionCall.Name != "lookup" || resp.Choices[1].Content != "second" || resp.Choices[0].GenerationInfo["total_tokens"] != 7 {
		t.Fatalf("unexpected response: %+v", resp)
	}
}

func TestStreamingAndIncompleteStream(t *testing.T) {
	for _, complete := range []bool{true, false} {
		t.Run(fmt.Sprint(complete), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello \"}}]}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n\n")
				if complete {
					fmt.Fprint(w, "data: [DONE]\n\n")
				}
			}))
			defer server.Close()
			client, err := New("key", "model", sdk.WithBaseURL(server.URL))
			if err != nil {
				t.Fatal(err)
			}
			var chunks string
			resp, err := client.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hello")}, llms.WithStreamingFunc(func(_ context.Context, chunk []byte) error { chunks += string(chunk); return nil }))
			if !complete {
				if !errors.Is(err, sdk.ErrIncompleteStream) {
					t.Fatalf("expected incomplete stream, got %v", err)
				}
				return
			}
			if err != nil || chunks != "Hello world" || resp.Choices[0].Content != chunks || resp.Choices[0].StopReason != "stop" {
				t.Fatalf("stream: %+v %q %v", resp, chunks, err)
			}
		})
	}
}

func TestValidationAndAPIErrors(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprint(w, `{"message":"slow down"}`)
	}))
	defer server.Close()
	client, err := New("key", "model", sdk.WithBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}
	valid := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hello")}
	tests := []struct {
		name     string
		messages []llms.MessageContent
		options  []llms.CallOption
	}{
		{"role", []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeFunction, "x")}, nil},
		{"binary", []llms.MessageContent{{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.BinaryPart("application/pdf", []byte("x"))}}}, nil},
		{"image detail", []llms.MessageContent{{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.ImageURLWithDetailPart("https://example.com/image", "high")}}}, nil},
		{"tool result", []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeTool, "x")}, nil},
		{"unsupported option", valid, []llms.CallOption{llms.WithTopK(1)}},
		{"tool type", valid, []llms.CallOption{llms.WithTools([]llms.Tool{{Type: "unknown"}})}},
		{"tool choice", valid, []llms.CallOption{llms.WithToolChoice(123)}},
		{"choice count", valid, []llms.CallOption{llms.WithN(2), llms.WithCandidateCount(3)}},
		{"response MIME", valid, []llms.CallOption{llms.WithResponseMIMEType("image/png")}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := client.GenerateContent(context.Background(), tc.messages, tc.options...)
			if err == nil {
				t.Fatal("expected error")
			}
			var apiErr *sdk.APIError
			if errors.As(err, &apiErr) {
				t.Fatalf("should reject before request: %v", err)
			}
		})
	}
	_, err = client.GenerateContent(context.Background(), valid)
	var apiErr *sdk.APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != 429 {
		t.Fatalf("expected API error, got %v", err)
	}
}

func TestStreamingToolsAndCallbackError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\",\"tool_calls\":[{\"index\":0,\"id\":\"call1\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\"}}]}}]}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"} \"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n")
	}))
	defer server.Close()
	client, err := New("key", "model", sdk.WithBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}
	prompt := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hello")}
	resp, err := client.GenerateContent(context.Background(), prompt, llms.WithStreamingFunc(func(context.Context, []byte) error { return nil }))
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Choices[0].ToolCalls) != 1 || resp.Choices[0].ToolCalls[0].FunctionCall.Arguments != "{} " || resp.Choices[0].ToolCalls[0].ID != "call1" {
		t.Fatalf("tool calls: %+v", resp.Choices[0].ToolCalls)
	}
	callbackErr := errors.New("stop")
	_, err = client.GenerateContent(context.Background(), prompt, llms.WithStreamingFunc(func(context.Context, []byte) error { return callbackErr }))
	if !errors.Is(err, callbackErr) {
		t.Fatalf("callback error: %v", err)
	}
}

func TestAdapterValidationAndEmptyResponse(t *testing.T) {
	if _, err := New("", "m"); err == nil {
		t.Fatal("empty API key accepted")
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, `{"choices":[]}`) }))
	defer server.Close()
	client, err := New("key", "m", sdk.WithBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}
	prompt := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}
	if _, err := client.GenerateContent(context.Background(), prompt); err == nil || !strings.Contains(err.Error(), "no choices") {
		t.Fatalf("empty response: %v", err)
	}
	invalid := []struct {
		name     string
		messages []llms.MessageContent
		options  []llms.CallOption
	}{
		{"tool result count", []llms.MessageContent{{Role: llms.ChatMessageTypeTool}}, nil},
		{"invalid tool call", []llms.MessageContent{{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.ToolCall{ID: "x"}}}}, nil},
		{"tool parameters array", prompt, []llms.CallOption{llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "x", Parameters: []string{"bad"}}}})}},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := client.GenerateContent(context.Background(), tc.messages, tc.options...); err == nil {
				t.Fatal("invalid request accepted")
			}
		})
	}
}

func TestContentTextVariants(t *testing.T) {
	for _, tc := range []struct {
		input any
		want  string
	}{
		{"plain", "plain"}, {sdk.TextContent("typed"), "typed"},
		{[]sdk.ChatMessageContentPart{{Type: "thinking", Text: "ignore"}, {Type: sdk.ContentPartText, Text: "hello"}}, "hello"},
		{[]any{nil, map[string]any{"type": "thinking", "text": "ignore"}, map[string]any{"type": "text", "text": "world"}}, "world"},
		{nil, ""},
	} {
		if got := contentText(tc.input); got != tc.want {
			t.Errorf("contentText(%v)=%q want %q", tc.input, got, tc.want)
		}
	}
}
