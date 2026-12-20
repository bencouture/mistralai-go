package mistralai

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestFileMetadataAndSignedURLPaths(t *testing.T) {
	calls := 0
	body := `{"id":"file-1","filename":"data.txt"}`
	status := http.StatusOK
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if r.Method != http.MethodGet {
			t.Errorf("method %s", r.Method)
		}
		if r.URL.Path != "/v1/files/file-1" && r.URL.Path != "/v1/files/file-1/url" {
			t.Errorf("path %s", r.URL.Path)
		}
		if r.URL.Path == "/v1/files/file-1/url" && r.URL.Query().Get("expiry") != "2" {
			t.Errorf("expiry %q", r.URL.RawQuery)
		}
		w.WriteHeader(status)
		fmt.Fprint(w, body)
	}))
	defer server.Close()
	client, err := NewClient("key", WithBaseURL(server.URL), WithMaxRetries(0))
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	expiry := 2
	file, err := client.GetFile(ctx, "file-1")
	if err != nil || file.ID != "file-1" || file.Filename != "data.txt" {
		t.Fatalf("file: %+v %v", file, err)
	}
	body = `{"url":"https://example.com/download"}`
	signed, err := client.GetFileSignedURL(ctx, "file-1", &expiry)
	if err != nil || signed.URL != "https://example.com/download" {
		t.Fatalf("signed: %+v %v", signed, err)
	}
	before := calls
	zero := 0
	negative := -1
	for _, e := range []*int{&zero, &negative} {
		if _, err := client.GetFileSignedURL(ctx, "file-1", e); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("expiry: %v", err)
		}
	}
	if _, err := client.GetFile(ctx, ".."); err == nil {
		t.Error("invalid file ID accepted")
	}
	if _, err := client.GetFileSignedURL(ctx, "..", nil); err == nil {
		t.Error("invalid signed URL ID accepted")
	}
	if calls != before {
		t.Error("invalid requests reached server")
	}
	body = `{}`
	if _, err := client.GetFileSignedURL(ctx, "file-1", &expiry); err == nil {
		t.Error("missing URL accepted")
	}
	status = http.StatusBadRequest
	body = `{"message":"failure"}`
	if _, err := client.GetFile(ctx, "file-1"); err == nil {
		t.Error("file API error missing")
	}
	if _, err := client.GetFileSignedURL(ctx, "file-1", &expiry); err == nil {
		t.Error("signed URL API error missing")
	}
}

func TestSignedFileURLDefaultExpiry(t *testing.T) {
	transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.URL.Path != "/v1/files/file/url" || req.URL.RawQuery != "" {
			t.Errorf("unexpected URL %s", req.URL)
		}
		return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"url":"https://example.com/file"}`)), Request: req}, nil
	})
	client, err := NewClient("key", WithHTTPClient(&http.Client{Transport: transport}))
	if err != nil {
		t.Fatal(err)
	}
	result, err := client.GetFileSignedURL(context.Background(), "file", nil)
	if err != nil || result.URL != "https://example.com/file" {
		t.Fatalf("result %+v error %v", result, err)
	}
}
