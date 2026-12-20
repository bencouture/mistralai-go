package mistralai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestFIMCompletionPaths(t *testing.T) {
	calls := 0
	status := http.StatusOK
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if r.Method != http.MethodPost || r.URL.Path != "/v1/fim/completions" {
			t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		if body["model"] != "codestral" || body["prompt"] != "prefix" || body["suffix"] != "suffix" {
			t.Errorf("unexpected body: %v", body)
		}
		if status != http.StatusOK {
			w.WriteHeader(status)
			fmt.Fprint(w, `{"message":"failed"}`)
			return
		}
		if body["stream"] == true {
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":\"middle\"}]}\n\ndata: [DONE]\n\n")
			return
		}
		fmt.Fprint(w, `{"choices":[{"text":"middle"}]}`)
	}))
	defer server.Close()
	client, err := NewClient("key", WithBaseURL(server.URL), WithMaxRetries(0))
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	for _, req := range []FIMCompletionRequest{{Prompt: "x"}, {Model: "m", Prompt: " "}} {
		if _, err := client.FIMCompletion(ctx, req); !errors.Is(err, ErrInvalidRequest) {
			t.Fatalf("buffered validation: %v", err)
		}
		if _, err := client.FIMCompletionStream(ctx, req); !errors.Is(err, ErrInvalidRequest) {
			t.Fatalf("stream validation: %v", err)
		}
	}
	if calls != 0 {
		t.Fatalf("invalid requests sent %d calls", calls)
	}
	req := FIMCompletionRequest{Model: "codestral", Prompt: "prefix", Suffix: "suffix"}
	result, err := client.FIMCompletion(ctx, req)
	if err != nil || len(result.Choices) != 1 || result.Choices[0].Text != "middle" {
		t.Fatalf("buffered: %+v %v", result, err)
	}
	stream, err := client.FIMCompletionStream(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	text, _, err := stream.Accumulate()
	if err != nil || text != "middle" || !stream.Completed() {
		t.Fatalf("stream: %q %v", text, err)
	}
	status = http.StatusBadRequest
	if _, err := client.FIMCompletion(ctx, req); err == nil {
		t.Error("buffered API error missing")
	}
	if _, err := client.FIMCompletionStream(ctx, req); err == nil {
		t.Error("stream API error missing")
	}
}
