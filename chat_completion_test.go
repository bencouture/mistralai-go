package mistralai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
)

func TestChatMessageContentRoundTrip(t *testing.T) {
	fixtures := []string{
		`{"role":"user","content":"hello"}`,
		`{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":"https://example.test/image.png"}]}`,
		`{"role":"assistant","content":null,"tool_calls":[{"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}`,
	}
	for _, fixture := range fixtures {
		var message ChatMessage
		if err := json.Unmarshal([]byte(fixture), &message); err != nil {
			t.Fatalf("unmarshal %s: %v", fixture, err)
		}
		encoded, err := json.Marshal(message)
		if err != nil {
			t.Fatal(err)
		}
		var got, want any
		_ = json.Unmarshal(encoded, &got)
		_ = json.Unmarshal([]byte(fixture), &want)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("round trip:\n got %s\nwant %s", encoded, fixture)
		}
	}
}

func TestChatCompletionRejectsInvalidContentUnion(t *testing.T) {
	client, err := NewClient("key", WithBaseURL("http://127.0.0.1:1"))
	if err != nil {
		t.Fatal(err)
	}
	_, err = client.ChatCompletion(context.Background(), ChatCompletionRequest{
		Model: "model", Messages: []ChatMessage{{Role: RoleUser, Content: 42}},
	})
	if !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("err = %v", err)
	}
}

func TestFirstTextMultipart(t *testing.T) {
	response := ChatCompletionResponse{Choices: []ChatCompletionResponseChoice{{
		Message: MultipartMessage(RoleAssistant, TextPart("hello "), ImageURLPart("https://example.test/image"), TextPart("world")),
	}}}
	text, err := response.FirstText()
	if err != nil || text != "hello world" {
		t.Fatalf("text = %q err = %v", text, err)
	}
}

func TestAssistantToolCallsAllowEmptyText(t *testing.T) {
	message := AssistantToolCallsMessage([]ToolCall{{
		ID: "call-1", Type: ToolTypeFunction, Function: FunctionCall{Name: "ping", Arguments: `{}`},
	}})
	message.Content = TextContent("")
	request := ChatCompletionRequest{Model: "model", Messages: []ChatMessage{
		TextMessage(RoleUser, "ping"), message,
	}}
	if err := request.validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}
}

func TestChatCompletion_requestFields(t *testing.T) {
	var sent map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &sent)
		_ = json.NewEncoder(w).Encode(ChatCompletionResponse{
			Choices: []ChatCompletionResponseChoice{{Message: TextMessage(RoleAssistant, "ok")}},
		})
	}))
	defer srv.Close()

	cl, err := NewClient("k", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	_, err = cl.ChatCompletion(context.Background(), ChatCompletionRequest{
		Model:            "mistral-small-latest",
		Messages:         []ChatMessage{TextMessage(RoleUser, "hi")},
		Stop:             []string{"END"},
		RandomSeed:       new(42),
		Metadata:         map[string]any{"trace": "t1"},
		PresencePenalty:  new(0.5),
		FrequencyPenalty: new(-0.5),
		N:                new(2),
		Prediction:       PredictionContent("expected output"),
		PromptMode:       PromptModeReasoning,
		ReasoningEffort:  ReasoningEffortNone,
		PromptCacheKey:   "cache-1",
		SafePrompt:       true,
	})
	if err != nil {
		t.Fatal(err)
	}

	want := map[string]any{
		"stop":              []any{"END"},
		"random_seed":       float64(42),
		"metadata":          map[string]any{"trace": "t1"},
		"presence_penalty":  0.5,
		"frequency_penalty": -0.5,
		"n":                 float64(2),
		"prediction":        map[string]any{"type": "content", "content": "expected output"},
		"prompt_mode":       "reasoning",
		"reasoning_effort":  "none",
		"prompt_cache_key":  "cache-1",
		"safe_prompt":       true,
	}
	for key, w := range want {
		got, ok := sent[key]
		if !ok {
			t.Errorf("request body missing %q", key)
			continue
		}
		gj, _ := json.Marshal(got)
		wj, _ := json.Marshal(w)
		if string(gj) != string(wj) {
			t.Errorf("%s = %s want %s", key, gj, wj)
		}
	}
	if _, ok := sent["stream"]; ok {
		t.Error("stream must be omitted when unset")
	}
}

func TestChatCompletion_zeroValueFieldsOmitted(t *testing.T) {
	var sent map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &sent)
		_ = json.NewEncoder(w).Encode(ChatCompletionResponse{
			Choices: []ChatCompletionResponseChoice{{Message: TextMessage(RoleAssistant, "ok")}},
		})
	}))
	defer srv.Close()

	cl, err := NewClient("k", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	_, err = cl.ChatCompletion(context.Background(), ChatCompletionRequest{
		Model:    "mistral-small-latest",
		Messages: []ChatMessage{TextMessage(RoleUser, "hi")},
	})
	if err != nil {
		t.Fatal(err)
	}

	for _, key := range []string{
		"stream", "stop", "random_seed", "metadata", "presence_penalty",
		"frequency_penalty", "n", "prediction", "prompt_mode",
		"reasoning_effort", "prompt_cache_key", "safe_prompt",
	} {
		if _, ok := sent[key]; ok {
			t.Errorf("unset field %q must be omitted, got %v", key, sent[key])
		}
	}
}

func TestFirstTextReasoning(t *testing.T) {
	for _, tc := range []struct{ content, want string }{
		{`"Invoice 42"`, "Invoice 42"},
		{`[{"type":"thinking","thinking":[{"type":"text","text":"private"}]},{"type":"text","text":"Invoice "},{"type":"unknown","text":"ignore"},{"type":"text","text":"42"}]`, "Invoice 42"},
		{`[{"type":"thinking","text":"private"}]`, ""},
		{`[]`, ""},
		{`null`, ""},
	} {
		var response ChatCompletionResponse
		if err := json.Unmarshal([]byte(`{"choices":[{"message":{"role":"assistant","content":`+tc.content+`}}]}`), &response); err != nil {
			t.Fatal(err)
		}
		got, err := response.FirstText()
		var wantErr error
		if tc.want == "" {
			wantErr = ErrEmptyContent
		}
		if got != tc.want || !errors.Is(err, wantErr) {
			t.Errorf("content=%s got=%q err=%v", tc.content, got, err)
		}
	}
}

func TestContentPartValidation(t *testing.T) {
	valid := []ChatMessageContentPart{TextPart("hello"), FilePart("file"), DocumentURLPart("https://example.com/doc"), ImageURLPart("https://example.com/image")}
	for _, part := range valid {
		t.Run(part.Type, func(t *testing.T) {
			request := ChatCompletionRequest{Model: "m", Messages: []ChatMessage{MultipartMessage(RoleUser, part)}}
			if err := request.validate(); err != nil {
				t.Fatalf("valid part: %v", err)
			}
			bad := part
			switch part.Type {
			case ContentPartText:
				bad.Text = ""
			case ContentPartFile:
				bad.FileID = ""
			case ContentPartDocumentURL:
				bad.DocumentURL = ""
			case ContentPartImageURL:
				bad.ImageURL = ""
			}
			request.Messages[0].Content = []ChatMessageContentPart{bad}
			if !errors.Is(request.validate(), ErrInvalidRequest) {
				t.Fatal("missing value accepted")
			}
			bad = part
			if part.Type == ContentPartText {
				bad.FileID = "extra"
			} else {
				bad.Text = "extra"
			}
			request.Messages[0].Content = []ChatMessageContentPart{bad}
			if !errors.Is(request.validate(), ErrInvalidRequest) {
				t.Fatal("conflicting fields accepted")
			}
		})
	}
	request := ChatCompletionRequest{Model: "m", Messages: []ChatMessage{MultipartMessage(RoleUser, ChatMessageContentPart{Type: "unknown"})}}
	if !errors.Is(request.validate(), ErrInvalidRequest) {
		t.Fatal("unknown part accepted")
	}
}

func FuzzChatMessageJSON(f *testing.F) {
	for _, seed := range []string{`{"role":"user","content":"hello"}`, `{"role":"user","content":[{"type":"text","text":"hello"}]}`, `{"role":"assistant","content":null}`, `{"content":123}`} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, input string) {
		var message ChatMessage
		if json.Unmarshal([]byte(input), &message) != nil {
			return
		}
		encoded, err := json.Marshal(message)
		if err != nil {
			t.Fatalf("marshal parsed message: %v", err)
		}
		var again ChatMessage
		if err := json.Unmarshal(encoded, &again); err != nil {
			t.Fatalf("reparse %s: %v", encoded, err)
		}
	})
}

func TestChatRequestValidationPaths(t *testing.T) {
	call := ToolCall{ID: "id", Function: FunctionCall{Name: "lookup", Arguments: `{}`}}
	tests := []struct {
		name    string
		request ChatCompletionRequest
		valid   bool
	}{
		{"missing model", ChatCompletionRequest{Messages: []ChatMessage{TextMessage(RoleUser, "hi")}}, false},
		{"missing messages", ChatCompletionRequest{Model: "m"}, false},
		{"missing role", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{{Content: "hi"}}}, false},
		{"empty text", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{TextMessage(RoleUser, "")}}, false},
		{"empty typed text", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{{Role: RoleUser, Content: TextContent("")}}}, false},
		{"empty parts", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{{Role: RoleUser, Content: []ChatMessageContentPart{}}}}, false},
		{"nil user content", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{{Role: RoleUser}}}, false},
		{"unsupported content", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{{Role: RoleUser, Content: 42}}}, false},
		{"assistant nil with call", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{{Role: RoleAssistant, ToolCalls: []ToolCall{call}}}}, true},
		{"assistant empty with call", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{{Role: RoleAssistant, Content: TextContent(""), ToolCalls: []ToolCall{call}}}}, true},
		{"invalid tool", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{TextMessage(RoleUser, "hi")}, Tools: []Tool{{}}}, false},
		{"duplicate tools", ChatCompletionRequest{Model: "m", Messages: []ChatMessage{TextMessage(RoleUser, "hi")}, Tools: []Tool{FunctionTool("same", "", nil), FunctionTool("same", "", nil)}}, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.request.validate()
			if tc.valid && err != nil || !tc.valid && !errors.Is(err, ErrInvalidRequest) {
				t.Fatalf("validation: %v", err)
			}
		})
	}
}
