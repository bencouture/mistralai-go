package mistralai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestUploadFileMultipartFilename(t *testing.T) {
	const filename = `résumé "Q1";.pdf`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Fatal(err)
		}
		file, header, err := r.FormFile("file")
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = file.Close() }()
		if header.Filename != filename {
			t.Fatalf("filename = %q", header.Filename)
		}
		_ = json.NewEncoder(w).Encode(File{ID: "file-1", Filename: filename})
	}))
	defer srv.Close()
	client, err := NewClient("key", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	file, err := client.UploadFile(context.Background(), UploadFileRequest{
		Filename: filename, Content: bytes.NewReader([]byte("content")), ContentType: "application/pdf",
	})
	if err != nil {
		t.Fatal(err)
	}
	if file.ID != "file-1" {
		t.Fatalf("file = %+v", file)
	}
}

func TestUploadFileReaderError(t *testing.T) {
	sentinel := errors.New("source read failed")
	httpClient := &http.Client{Transport: roundTripFunc(func(request *http.Request) (*http.Response, error) {
		_, err := io.Copy(io.Discard, request.Body)
		return nil, err
	})}
	client, err := NewClient("key", WithHTTPClient(httpClient))
	if err != nil {
		t.Fatal(err)
	}
	_, err = client.UploadFile(context.Background(), UploadFileRequest{
		Filename: "broken.bin", Content: io.MultiReader(strings.NewReader("prefix"), errorReader{sentinel}),
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("err = %v", err)
	}
}

func TestOCRReturnsResponseWithCleanupError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/files":
			_ = json.NewEncoder(w).Encode(File{ID: "temporary-file"})
		case r.Method == http.MethodPost && r.URL.Path == "/v1/ocr":
			_ = json.NewEncoder(w).Encode(OCRResponse{Model: DefaultOCRModel, Pages: []OCRPage{{Index: 0}}})
		case r.Method == http.MethodDelete && r.URL.Path == "/v1/files/temporary-file":
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"message":"cleanup failed"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	client, err := NewClient("key", WithBaseURL(srv.URL), WithRetryPolicy(RetryPolicy{MaxAttempts: 1}))
	if err != nil {
		t.Fatal(err)
	}
	response, err := client.OCR(context.Background(), OCRRequest{
		Source: LocalFile{Name: "tiny.png", ContentType: "image/png", Reader: bytes.NewReader([]byte("png"))},
	})
	var cleanupError *OCRCleanupError
	if !errors.As(err, &cleanupError) || cleanupError.FileID != "temporary-file" {
		t.Fatalf("err = %v", err)
	}
	if len(response.Pages) != 1 {
		t.Fatalf("response = %+v", response)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(request *http.Request) (*http.Response, error) { return f(request) }

func TestOCRSourceAndFailureCases(t *testing.T) {
	calls := 0
	status := http.StatusOK
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if r.URL.Path != "/v1/ocr" {
			t.Errorf("unexpected path %s", r.URL.Path)
		}
		var body struct {
			Document struct {
				Type        string `json:"type"`
				FileID      string `json:"file_id"`
				DocumentURL string `json:"document_url"`
				ImageURL    string `json:"image_url"`
			} `json:"document"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body.Document.Type == "" {
			t.Error("document type missing")
		}
		w.WriteHeader(status)
		if status == http.StatusOK {
			fmt.Fprint(w, `{"model":"ocr-model"}`)
		} else {
			fmt.Fprint(w, `{"message":"ocr failed"}`)
		}
	}))
	defer server.Close()
	client, err := NewClient("key", WithBaseURL(server.URL), WithMaxRetries(0))
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	for _, source := range []OCRSource{UploadedFile{FileID: "f"}, DocumentURL{URL: "https://example.com/doc"}, ImageURL{URL: "https://example.com/image"}} {
		result, err := client.OCR(ctx, OCRRequest{Source: source})
		if err != nil || result.Model != "ocr-model" {
			t.Fatalf("source %T: %+v %v", source, result, err)
		}
	}
	negative := -1
	for _, req := range []OCRRequest{{}, {Source: UploadedFile{}}, {Source: DocumentURL{}}, {Source: ImageURL{}}, {Source: LocalFile{}}, {Source: LocalFile{Name: "file"}}, {Source: UploadedFile{FileID: "f"}, ImageLimit: &negative}, {Source: UploadedFile{FileID: "f"}, ImageMinSize: &negative}, {Source: UploadedFile{FileID: "f"}, DocumentAnnotationPrompt: "extract"}} {
		before := calls
		if _, err := client.OCR(ctx, req); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("request %+v: %v", req, err)
		}
		if calls != before {
			t.Error("invalid request reached server")
		}
	}
	status = http.StatusBadRequest
	if _, err := client.OCR(ctx, OCRRequest{Source: ImageURL{URL: "https://example.com/image"}}); err == nil {
		t.Error("OCR API failure ignored")
	}
}

func TestOCRPrimaryAndCleanupErrors(t *testing.T) {
	var deleted bool
	transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		status := http.StatusOK
		body := `{"id":"temporary"}`
		switch {
		case req.Method == http.MethodPost && req.URL.Path == "/v1/files":
		case req.Method == http.MethodPost && req.URL.Path == "/v1/ocr":
			status = http.StatusBadRequest
			body = `{"message":"ocr failed"}`
		case req.Method == http.MethodDelete && req.URL.Path == "/v1/files/temporary":
			deleted = true
			status = http.StatusBadRequest
			body = `{"message":"cleanup failed"}`
		default:
			t.Errorf("unexpected request %s %s", req.Method, req.URL.Path)
			status = http.StatusNotFound
		}
		if req.Body != nil {
			_, _ = io.Copy(io.Discard, req.Body)
			_ = req.Body.Close()
		}
		return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: req}, nil
	})
	client, err := NewClient("key", WithHTTPClient(&http.Client{Transport: transport}), WithMaxRetries(0))
	if err != nil {
		t.Fatal(err)
	}
	_, err = client.OCR(context.Background(), OCRRequest{Source: LocalFile{Name: "document.pdf", Reader: strings.NewReader("pdf")}})
	var cleanup *OCRCleanupError
	var apiErr *APIError
	if !deleted || !errors.As(err, &cleanup) || cleanup.FileID != "temporary" || !errors.As(err, &apiErr) || !strings.Contains(err.Error(), "ocr failed") || !strings.Contains(err.Error(), "cleanup failed") {
		t.Fatalf("deleted %v error %v", deleted, err)
	}
	if !errors.As(cleanup, &apiErr) {
		t.Fatalf("cleanup cause missing: %v", cleanup)
	}
}

func TestOCRCleanupSurvivesCallerCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	deleted := false
	transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Body != nil {
			_, _ = io.Copy(io.Discard, req.Body)
			_ = req.Body.Close()
		}
		body := `{}`
		switch {
		case req.Method == http.MethodPost && req.URL.Path == "/v1/files":
			body = `{"id":"temporary"}`
		case req.Method == http.MethodPost && req.URL.Path == "/v1/ocr":
			cancel()
			return nil, context.Canceled
		case req.Method == http.MethodDelete && req.URL.Path == "/v1/files/temporary":
			deleted = true
			if err := req.Context().Err(); err != nil {
				t.Errorf("cleanup context cancelled: %v", err)
			}
		default:
			t.Errorf("unexpected request %s %s", req.Method, req.URL.Path)
		}
		return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: req}, nil
	})
	client, err := NewClient("key", WithHTTPClient(&http.Client{Transport: transport}), WithMaxRetries(0))
	if err != nil {
		t.Fatal(err)
	}
	_, err = client.OCR(ctx, OCRRequest{Source: LocalFile{Name: "doc", Reader: strings.NewReader("body")}})
	if !errors.Is(err, context.Canceled) || !deleted {
		t.Fatalf("error %v deleted %v", err, deleted)
	}
}
