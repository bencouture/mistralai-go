package langchain

import (
	"context"
	"fmt"
	sdk "github.com/bencouture/mistralai-go"
	"github.com/tmc/langchaingo/llms"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

func TestStreamOrderingUsageAndTools(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, "data: {\"choices\":[{\"index\":1,\"delta\":{\"content\":\"second\",\"tool_calls\":[{\"index\":2,\"id\":\"b\",\"function\":{\"name\":\"two\",\"arguments\":\"{}\"}},{\"index\":0,\"id\":\"a\",\"function\":{\"name\":\"one\",\"arguments\":\"{}\"}}]}},{\"index\":0,\"delta\":{\"content\":\"first\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":3,\"total_tokens\":5},\"choices\":[]}\n\ndata: [DONE]\n\n")
	}))
	defer server.Close()
	client, err := New("key", "m", sdk.WithBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}
	var callbacks []string
	resp, err := client.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithStreamingFunc(func(_ context.Context, data []byte) error { callbacks = append(callbacks, string(data)); return nil }))
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Choices) != 2 || resp.Choices[0].Content != "first" || resp.Choices[1].Content != "second" || !reflect.DeepEqual(callbacks, []string{"first"}) {
		t.Fatalf("choices %+v callbacks %v", resp.Choices, callbacks)
	}
	calls := resp.Choices[1].ToolCalls
	if len(calls) != 2 || calls[0].ID != "a" || calls[1].ID != "b" || resp.Choices[1].FuncCall.Name != "one" {
		t.Fatalf("tool calls %+v", calls)
	}
	if resp.Choices[0].GenerationInfo["total_tokens"] != 5 || resp.Choices[1].GenerationInfo["prompt_tokens"] != 2 {
		t.Fatalf("usage %+v", resp.Choices)
	}
}

func TestStreamFailureCases(t *testing.T) {
	tests := []struct{ name, body, want string }{
		{"no choices", "data: [DONE]\n\n", "no choices"},
		{"missing tool index", "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"a\"}]}}]}\n\ndata: [DONE]\n\n", "missing index"},
		{"provider error", "data: {\"error\":{\"message\":\"stream failed\"}}\n\n", "stream failed"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, tc.body) }))
			defer server.Close()
			client, err := New("key", "m", sdk.WithBaseURL(server.URL))
			if err != nil {
				t.Fatal(err)
			}
			_, err = client.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")}, llms.WithStreamingFunc(func(context.Context, []byte) error { return nil }))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %v want %q", err, tc.want)
			}
		})
	}
}
