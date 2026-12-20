package mistralai

import (
	"bufio"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestChatCompletionStream_fragmentedEvents(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"hel"))
		_, _ = w.Write([]byte("lo\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}]}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer srv.Close()

	client, err := NewClient("key", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := client.ChatCompletionStream(context.Background(), ChatCompletionRequest{
		Model: "mistral-small-latest", Messages: []ChatMessage{TextMessage(RoleUser, "hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stream.Close() }()
	text, last, err := stream.Accumulate()
	if err != nil {
		t.Fatal(err)
	}
	if text != "hello world" || last.Choices[0].FinishReason != "stop" {
		t.Fatalf("text=%q last=%+v", text, last)
	}
	if _, err := stream.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("after done err=%v", err)
	}
}

func TestChatCompletionStreamProviderError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"error\":{\"message\":\"bad stream\"}}\n\n"))
	}))
	defer srv.Close()
	client, err := NewClient("key", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := client.ChatCompletionStream(context.Background(), ChatCompletionRequest{
		Model: "m", Messages: []ChatMessage{TextMessage(RoleUser, "hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stream.Close() }()
	_, err = stream.Recv()
	var streamErr *StreamError
	if !errors.As(err, &streamErr) || streamErr.Message != "bad stream" {
		t.Fatalf("err=%v", err)
	}
}

// A body that stops before [DONE] is a truncated completion, not a short one:
// Accumulate must say so instead of returning the prefix with a nil error.
func TestChatCompletionStream_truncatedWithoutDone(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"par\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"tial\"}}]}\n\n"))
	}))
	defer srv.Close()

	client, err := NewClient("key", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := client.ChatCompletionStream(context.Background(), ChatCompletionRequest{
		Model: "m", Messages: []ChatMessage{TextMessage(RoleUser, "hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stream.Close() }()

	text, _, err := stream.Accumulate()
	if !errors.Is(err, ErrIncompleteStream) {
		t.Fatalf("err = %v", err)
	}
	if text != "partial" {
		t.Fatalf("text = %q, want the prefix read so far", text)
	}
}

func TestChatCompletionStream_rejectsOversizedEvents(t *testing.T) {
	newStream := func(body string) *ChatCompletionStream {
		reader := io.NopCloser(strings.NewReader(body))
		return &ChatCompletionStream{body: reader, reader: bufio.NewReader(reader)}
	}

	t.Run("single line", func(t *testing.T) {
		stream := newStream("data: " + strings.Repeat("x", maxStreamEventBytes) + "\n\n")
		defer func() { _ = stream.Close() }()
		if _, err := stream.Recv(); !errors.Is(err, ErrResponseTooLarge) {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("combined data", func(t *testing.T) {
		half := maxStreamEventBytes / 2
		stream := newStream(
			"data: " + strings.Repeat("x", half) + "\n" +
				"data: " + strings.Repeat("y", half) + "\n\n",
		)
		defer func() { _ = stream.Close() }()
		if _, err := stream.Recv(); !errors.Is(err, ErrResponseTooLarge) {
			t.Fatalf("err = %v", err)
		}
	})
}

func TestAccumulateMixedChunks(t *testing.T) {
	const events = `data: {"choices":[{"delta":{"content":[{"type":"thinking","text":"private"},{"type":"text","text":"Invoice "}]}}]}

data: {"choices":[{"delta":{"content":"4"}}]}

data: {"choices":[{"delta":{"content":[{"type":"unknown","text":"ignore"},{"type":"text","text":"2"}]}}]}

data: [DONE]

`
	stream := &ChatCompletionStream{reader: bufio.NewReader(strings.NewReader(events))}
	got, _, err := stream.Accumulate()
	if err != nil || got != "Invoice 42" {
		t.Fatalf("text=%q err=%v", got, err)
	}
}

func TestStreamProtocolCases(t *testing.T) {
	tests := []struct {
		name, body, text string
		wantDone         bool
		wantErr          string
	}{
		{"comments and CRLF", ": ping\r\ndata: {\"choices\":[{\"delta\":\"ok\"}]}\r\n\r\ndata: [DONE]\r\n\r\n", "ok", true, ""},
		{"multiline data", "data: {\"choices\":\ndata: [{\"delta\":\"ok\"}]}\n\ndata: [DONE]\n\n", "ok", true, ""},
		{"done without newline", "data: [DONE]", "", true, ""},
		{"malformed event", "data: {bad}\n\n", "", false, "decode SSE event"},
		{"provider string error", "data: {\"error\":\"bad\"}\n\n", "", false, "bad"},
		{"truncated empty", "", "", false, "before [DONE]"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			body := io.NopCloser(strings.NewReader(tc.body))
			stream := &ChatCompletionStream{body: body, reader: bufio.NewReader(body)}
			text, _, err := stream.Accumulate()
			if text != tc.text || stream.Completed() != tc.wantDone {
				t.Fatalf("text %q done %v", text, stream.Completed())
			}
			if tc.wantErr == "" && err != nil || tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Fatalf("error %v, want %q", err, tc.wantErr)
			}
			if err := stream.Close(); err != nil {
				t.Fatal(err)
			}
			if err := stream.Close(); err != nil {
				t.Fatal(err)
			}
			if _, err := stream.Recv(); err == nil {
				t.Fatal("receive after close succeeded")
			}
		})
	}
	var nilStream *ChatCompletionStream
	if nilStream.Completed() {
		t.Fatal("nil stream completed")
	}
	if err := nilStream.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := nilStream.Recv(); err == nil {
		t.Fatal("nil stream received")
	}
}

func TestChatStreamStartFailures(t *testing.T) {
	calls := 0
	transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		calls++
		return &http.Response{StatusCode: http.StatusBadRequest, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"message":"stream rejected"}`)), Request: req}, nil
	})
	client, err := NewClient("key", WithHTTPClient(&http.Client{Transport: transport}), WithMaxRetries(3))
	if err != nil {
		t.Fatal(err)
	}
	valid := ChatCompletionRequest{Model: "m", Messages: []ChatMessage{TextMessage(RoleUser, "hi")}}
	if _, err := client.ChatCompletionStream(context.Background(), ChatCompletionRequest{}); !errors.Is(err, ErrInvalidRequest) || calls != 0 {
		t.Fatalf("validation: %v calls %d", err, calls)
	}
	invalidJSON := valid
	invalidJSON.Metadata = map[string]any{"bad": make(chan int)}
	if _, err := client.ChatCompletionStream(context.Background(), invalidJSON); err == nil || calls != 0 {
		t.Fatalf("marshal: %v calls %d", err, calls)
	}
	_, err = client.ChatCompletionStream(context.Background(), valid)
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusBadRequest || calls != 1 {
		t.Fatalf("provider: %v calls %d", err, calls)
	}
}
