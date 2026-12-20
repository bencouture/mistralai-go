package mistralai

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

func TestEmbeddings_singleAndBatch(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/embeddings" || r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("Authorization") != "Bearer test-key" {
			t.Errorf("authorization %q", r.Header.Get("Authorization"))
		}
		var body struct {
			Model           string         `json:"model"`
			Input           any            `json:"input"`
			EncodingFormat  string         `json:"encoding_format"`
			OutputDimension *int           `json:"output_dimension"`
			OutputDType     string         `json:"output_dtype"`
			Metadata        map[string]any `json:"metadata"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		if body.Model != EmbeddingModelMistralEmbed {
			t.Errorf("model = %q", body.Model)
		}
		if body.EncodingFormat != string(EncodingFormatFloat) {
			t.Errorf("encoding_format = %q", body.EncodingFormat)
		}
		if body.OutputDimension == nil || *body.OutputDimension != 512 {
			t.Errorf("output_dimension = %v", body.OutputDimension)
		}
		if body.OutputDType != string(OutputDTypeFloat) {
			t.Errorf("output_dtype = %q", body.OutputDType)
		}
		if body.Metadata["source"] != "test" {
			t.Errorf("metadata = %v", body.Metadata)
		}

		inputs, ok := body.Input.([]any)
		if !ok || len(inputs) != 2 {
			t.Fatalf("input = %#v", body.Input)
		}

		_ = json.NewEncoder(w).Encode(EmbeddingResponse{
			ID:     "emb-1",
			Object: "list",
			Model:  body.Model,
			Data: []EmbeddingData{
				{Index: 0, Object: "embedding", Embedding: mustJSON(t, []float64{0.1, 0.2})},
				{Index: 1, Object: "embedding", Embedding: mustJSON(t, []float64{0.3, 0.4})},
			},
			Usage: UsageInfo{PromptTokens: 15, TotalTokens: 15},
		})
	}))
	defer srv.Close()

	cl, err := NewClient("test-key", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	dim := 512
	resp, err := cl.Embeddings(context.Background(), EmbeddingRequest{
		Model:           EmbeddingModelMistralEmbed,
		Input:           []string{"first", "second"},
		EncodingFormat:  EncodingFormatFloat,
		OutputDimension: &dim,
		OutputDType:     OutputDTypeFloat,
		Metadata:        map[string]any{"source": "test"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.ID != "emb-1" || resp.Model != EmbeddingModelMistralEmbed {
		t.Fatalf("response = %+v", resp)
	}
	vecs, err := resp.Float64Vectors()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(vecs, [][]float64{{0.1, 0.2}, {0.3, 0.4}}) {
		t.Fatalf("vectors = %v", vecs)
	}
}

func TestEmbeddings_singleInput(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		if body.Model != EmbeddingModelMistralEmbed {
			t.Errorf("model = %q", body.Model)
		}
		if len(body.Input) != 1 || body.Input[0] != "hello" {
			t.Errorf("input = %q", body.Input)
		}
		_ = json.NewEncoder(w).Encode(EmbeddingResponse{
			Object: "list",
			Model:  body.Model,
			Data: []EmbeddingData{
				{Index: 0, Object: "embedding", Embedding: mustJSON(t, []float64{1})},
			},
		})
	}))
	defer srv.Close()

	cl, err := NewClient("test-key", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	resp, err := cl.Embeddings(context.Background(), EmbeddingRequest{
		Model: EmbeddingModelMistralEmbed,
		Input: []string{"hello"},
	})
	if err != nil {
		t.Fatal(err)
	}
	vec, err := resp.Data[0].Float64s()
	if err != nil || len(vec) != 1 || vec[0] != 1 {
		t.Fatalf("vec = %v err = %v", vec, err)
	}
}

func TestEmbeddings_base64Encoding(t *testing.T) {
	raw := make([]byte, 8)
	binary.LittleEndian.PutUint32(raw[0:4], math.Float32bits(0.5))
	binary.LittleEndian.PutUint32(raw[4:8], math.Float32bits(-1.25))
	encoded := base64.StdEncoding.EncodeToString(raw)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(EmbeddingResponse{
			Object: "list",
			Model:  EmbeddingModelMistralEmbed,
			Data: []EmbeddingData{
				{Index: 0, Object: "embedding", Embedding: mustJSON(t, encoded)},
			},
		})
	}))
	defer srv.Close()

	cl, err := NewClient("test-key", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	resp, err := cl.Embeddings(context.Background(), EmbeddingRequest{
		Model:          EmbeddingModelMistralEmbed,
		Input:          []string{"x"},
		EncodingFormat: EncodingFormatBase64,
	})
	if err != nil {
		t.Fatal(err)
	}
	f32, err := resp.Data[0].Float32s()
	if err != nil {
		t.Fatal(err)
	}
	if len(f32) != 2 || f32[0] != 0.5 || f32[1] != -1.25 {
		t.Fatalf("float32s = %v", f32)
	}
}

func TestEmbeddings_validation(t *testing.T) {
	cl, err := NewClient("k", WithBaseURL("http://127.0.0.1:1"))
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name string
		req  EmbeddingRequest
		want string
	}{
		{"missing model", EmbeddingRequest{Input: []string{"x"}}, "model is required"},
		{"missing input", EmbeddingRequest{Model: "mistral-embed"}, "input is required"},
		{"empty string", EmbeddingRequest{Model: "mistral-embed", Input: []string{"  "}}, "input 0 is required"},
		{"empty batch", EmbeddingRequest{Model: "mistral-embed", Input: []string{}}, "input is required"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := cl.Embeddings(context.Background(), tc.req)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v want substring %q", err, tc.want)
			}
			if !errors.Is(err, ErrInvalidRequest) {
				t.Fatalf("err = %v want errors.Is ErrInvalidRequest", err)
			}
		})
	}
}

func TestEmbeddingEntry_batchJSONL(t *testing.T) {
	var jsonl strings.Builder
	err := EncodeBatchEntries(&jsonl, []BatchEntry{
		EmbeddingEntry("e1", EmbeddingRequest{
			Model: EmbeddingModelMistralEmbed,
			Input: []string{"doc"},
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(jsonl.String(), `"custom_id":"e1"`) || !strings.Contains(jsonl.String(), `"model":"mistral-embed"`) {
		t.Fatalf("jsonl = %s", jsonl.String())
	}
}

func TestEmbeddingVectors_validateIndexAndDType(t *testing.T) {
	response := EmbeddingResponse{
		OutputDType: OutputDTypeFloat,
		Data: []EmbeddingData{
			{Index: 1, Embedding: mustJSON(t, []float64{2})},
			{Index: 0, Embedding: mustJSON(t, []float64{1})},
		},
	}
	vectors, err := response.Float64Vectors()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(vectors, [][]float64{{1}, {2}}) {
		t.Fatalf("vectors = %v", vectors)
	}
	vectors32, err := response.Float32Vectors()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(vectors32, [][]float32{{1}, {2}}) {
		t.Fatalf("float32 vectors = %v", vectors32)
	}

	response.OutputDType = OutputDTypeInt8
	if _, err := response.Float64Vectors(); err == nil {
		t.Fatal("expected dtype mismatch")
	} else {
		if _, ok := errors.AsType[*ErrEmbeddingType](err); !ok {
			t.Fatalf("error = %v, want ErrEmbeddingType", err)
		}
	}

	response = EmbeddingResponse{Data: []EmbeddingData{
		{Index: 0, Embedding: mustJSON(t, []int8{-1, 2})},
		{Index: 0, Embedding: mustJSON(t, []int8{3})},
	}}
	if _, err := response.Int8Vectors(); err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("error = %v, want duplicate index error", err)
	}
}

func TestEmbeddingQuantizedBase64Decoders(t *testing.T) {
	raw := []byte{0, 255, 3}
	data := EmbeddingData{Embedding: mustJSON(t, base64.StdEncoding.EncodeToString(raw))}
	got, err := data.Uint8s()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, []uint8{0, 255, 3}) {
		t.Fatalf("uint8 = %v", got)
	}
	bits, err := data.Binary()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(bits, raw) {
		t.Fatalf("binary = %v", bits)
	}
}

func mustJSON(t *testing.T, v any) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestEmbeddingDecoderCases(t *testing.T) {
	tests := []struct {
		name   string
		raw    string
		decode func(EmbeddingData) (any, error)
		want   any
		bad    bool
	}{
		{"float64 array", `[1.25,-2]`, func(d EmbeddingData) (any, error) { return d.Float64s() }, []float64{1.25, -2}, false},
		{"float64 base64", `"AACAPwAAAMA="`, func(d EmbeddingData) (any, error) { return d.Float64s() }, []float64{1, -2}, false},
		{"float64 bad base64", `"%%%"`, func(d EmbeddingData) (any, error) { return d.Float64s() }, nil, true},
		{"int8 array", `[-128,127]`, func(d EmbeddingData) (any, error) { return d.Int8s() }, []int8{-128, 127}, false},
		{"int8 base64", `"gH8="`, func(d EmbeddingData) (any, error) { return d.Int8s() }, []int8{-128, 127}, false},
		{"int8 malformed", `"%%%"`, func(d EmbeddingData) (any, error) { return d.Int8s() }, nil, true},
		{"uint8 array", `[0,255]`, func(d EmbeddingData) (any, error) { return d.Uint8s() }, []uint8{0, 255}, false},
		{"uint8 base64", `"AP8="`, func(d EmbeddingData) (any, error) { return d.Uint8s() }, []uint8{0, 255}, false},
		{"uint8 malformed", `"%%%"`, func(d EmbeddingData) (any, error) { return d.Uint8s() }, nil, true},
		{"binary", `"AP8="`, func(d EmbeddingData) (any, error) { return d.Binary() }, []byte{0, 255}, false},
		{"ubinary", `"AP8="`, func(d EmbeddingData) (any, error) { return d.UBinary() }, []byte{0, 255}, false},
		{"binary malformed", `"%%%"`, func(d EmbeddingData) (any, error) { return d.Binary() }, nil, true},
		{"float invalid type", `{}`, func(d EmbeddingData) (any, error) { return d.Float32s() }, nil, true},
		{"int invalid type", `{}`, func(d EmbeddingData) (any, error) { return d.Int8s() }, nil, true},
		{"uint invalid type", `{}`, func(d EmbeddingData) (any, error) { return d.Uint8s() }, nil, true},
		{"binary empty", ``, func(d EmbeddingData) (any, error) { return d.Binary() }, nil, true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.decode(EmbeddingData{Embedding: json.RawMessage(tc.raw)})
			if tc.bad {
				if err == nil {
					t.Fatalf("expected error, got %v", got)
				}
				return
			}
			if err != nil || !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("got %v, %v; want %v", got, err, tc.want)
			}
		})
	}
}

func TestEmbeddingVectorTypesAndOrdering(t *testing.T) {
	data := []EmbeddingData{{Index: 1, Embedding: json.RawMessage(`"/w=="`)}, {Index: 0, Embedding: json.RawMessage(`"AA=="`)}}
	for _, tc := range []struct {
		name   string
		dtype  EmbeddingDType
		decode func(EmbeddingResponse) (any, error)
	}{
		{"uint8", OutputDTypeUint8, func(r EmbeddingResponse) (any, error) { return r.Uint8Vectors() }},
		{"binary", OutputDTypeBinary, func(r EmbeddingResponse) (any, error) { return r.BinaryVectors() }},
		{"ubinary", OutputDTypeUBinary, func(r EmbeddingResponse) (any, error) { return r.UBinaryVectors() }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.decode(EmbeddingResponse{OutputDType: tc.dtype, Data: data})
			if err != nil || !reflect.DeepEqual(got, [][]byte{{0}, {255}}) {
				t.Fatalf("got %v, %v", got, err)
			}
			_, err = tc.decode(EmbeddingResponse{OutputDType: OutputDTypeFloat, Data: data})
			var mismatch *ErrEmbeddingType
			if !errors.As(err, &mismatch) || mismatch.Want != tc.dtype || mismatch.Got != OutputDTypeFloat || mismatch.Error() == "" {
				t.Fatalf("dtype error: %v", err)
			}
			_, err = tc.decode(EmbeddingResponse{OutputDType: tc.dtype, Data: []EmbeddingData{{Index: 0, Embedding: json.RawMessage(`"%%%"`)}}})
			if err == nil {
				t.Fatal("malformed data accepted")
			}
		})
	}
}

func TestEmbeddingVectorFailurePaths(t *testing.T) {
	for _, tc := range []struct {
		name     string
		response EmbeddingResponse
		contains string
	}{
		{"empty", EmbeddingResponse{}, "no data"},
		{"negative index", EmbeddingResponse{Data: []EmbeddingData{{Index: -1}}}, "out of range"},
		{"large index", EmbeddingResponse{Data: []EmbeddingData{{Index: 1}}}, "out of range"},
		{"duplicate", EmbeddingResponse{Data: []EmbeddingData{{Index: 0, Embedding: json.RawMessage(`[1]`)}, {Index: 0, Embedding: json.RawMessage(`[2]`)}}}, "duplicate"},
		{"invalid element", EmbeddingResponse{Data: []EmbeddingData{{Index: 0, Embedding: json.RawMessage(`{}`)}}}, "index 0"},
		{"invalid float byte length", EmbeddingResponse{Data: []EmbeddingData{{Index: 0, Embedding: json.RawMessage(`"AA=="`)}}}, "multiple of 4"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := tc.response.Float32Vectors(); err == nil || !strings.Contains(err.Error(), tc.contains) {
				t.Fatalf("error %v", err)
			}
		})
	}
	for _, tc := range []struct {
		name string
		run  func() error
	}{
		{"float32 dtype", func() error { _, err := (EmbeddingResponse{OutputDType: OutputDTypeInt8}).Float32Vectors(); return err }},
		{"int8 dtype", func() error { _, err := (EmbeddingResponse{OutputDType: OutputDTypeFloat}).Int8Vectors(); return err }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var mismatch *ErrEmbeddingType
			if err := tc.run(); !errors.As(err, &mismatch) {
				t.Fatalf("error %v", err)
			}
		})
	}
}
