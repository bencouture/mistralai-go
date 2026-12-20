package mistralai

import (
	"net/http"
	"strings"
	"testing"
)

func TestAPIErrorStatusFormat(t *testing.T) {
	err := &APIError{StatusCode: 429}
	if !strings.Contains(err.Error(), "status code: 429") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestAPIErrorFallbackShapes(t *testing.T) {
	tests := []struct{ name, body, want string }{
		{"plain text", "bad gateway", "bad gateway"},
		{"empty body", "", "Bad Gateway"},
		{"nested validation", `{"message":{"detail":[{"loc":["body","input",0],"msg":"missing"}]}}`, "body.input.0: missing"},
		{"malformed detail", `{"detail":123}`, `{"detail":123}`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := apiError(http.StatusBadGateway, []byte(tc.body))
			if !strings.Contains(err.Error(), tc.want) || !err.Retryable() {
				t.Fatalf("error %v", err)
			}
		})
	}
}
