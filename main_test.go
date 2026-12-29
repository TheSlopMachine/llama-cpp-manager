package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestHealthDoesNotRequireToken(t *testing.T) {
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	req := httptest.NewRequest(http.MethodGet, "/health", nil)
	rec := httptest.NewRecorder()
	withAuth(newMux(newDownloadStore())).ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
}

func TestAuthRequiredWhenTokenSet(t *testing.T) {
	withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	handler := withAuth(newMux(newDownloadStore()))
	req := httptest.NewRequest(http.MethodGet, "/models", nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("missing token status = %d", rec.Code)
	}
	req = httptest.NewRequest(http.MethodGet, "/models", nil)
	req.Header.Set("Authorization", "Bearer secret")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("valid token status = %d body %s", rec.Code, rec.Body.String())
	}
}

func TestMutatingRoutesFailClosedWithoutToken(t *testing.T) {
	withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "")
	handler := withAuth(newMux(newDownloadStore()))
	req := httptest.NewRequest(http.MethodDelete, "/models/tiny", nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("status = %d", rec.Code)
	}
}

func TestModelIDTraversalRejected(t *testing.T) {
	withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	handler := withAuth(newMux(newDownloadStore()))
	req := httptest.NewRequest(http.MethodGet, "/models/../etc", nil)
	req.Header.Set("Authorization", "Bearer secret")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code == http.StatusOK {
		t.Fatal("traversal id was accepted")
	}
	req = httptest.NewRequest(http.MethodGet, "/models/Not_Valid", nil)
	req.Header.Set("Authorization", "Bearer secret")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d", rec.Code)
	}
}

func TestDiskErrorReturns500(t *testing.T) {
	withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	original := getDiskUsage
	getDiskUsage = func() (int64, int64, error) {
		return 0, 0, errors.New("statfs failed")
	}
	t.Cleanup(func() { getDiskUsage = original })
	handler := withAuth(newMux(newDownloadStore()))
	req := httptest.NewRequest(http.MethodGet, "/disk", nil)
	req.Header.Set("Authorization", "Bearer secret")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d body %s", rec.Code, rec.Body.String())
	}
}

func TestRuntimeRejectsUnknownKeys(t *testing.T) {
	root := withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	id := "tiny"
	dir := filepath.Join(root, id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeGGUFFile(t, filepath.Join(dir, "model.gguf"))
	if _, err := finalizeDir(dir, id, "upload", "", "", []string{"model.gguf"}); err != nil {
		t.Fatal(err)
	}
	handler := withAuth(newMux(newDownloadStore()))
	body, _ := json.Marshal(map[string]any{"ctx": 512, "argv": "--evil"})
	req := httptest.NewRequest(http.MethodPut, "/models/"+id+"/runtime", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer secret")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d body %s", rec.Code, rec.Body.String())
	}
}

func TestRuntimeAcceptsSmallContext(t *testing.T) {
	root := withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	id := "tiny"
	dir := filepath.Join(root, id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeGGUFFile(t, filepath.Join(dir, "model.gguf"))
	if _, err := finalizeDir(dir, id, "upload", "", "", []string{"model.gguf"}); err != nil {
		t.Fatal(err)
	}
	handler := withAuth(newMux(newDownloadStore()))
	body, _ := json.Marshal(map[string]any{"ctx": 128})
	req := httptest.NewRequest(http.MethodPut, "/models/"+id+"/runtime", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer secret")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d body %s", rec.Code, rec.Body.String())
	}
}

func TestUploadInspectFailureDoesNotKeepFile(t *testing.T) {
	root := withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	var body bytes.Buffer
	writer := multipartWriter(&body, "bad.gguf", []byte("GGUF truncated"))
	req := httptest.NewRequest(http.MethodPost, "/uploads", &body)
	req.Header.Set("Authorization", "Bearer secret")
	req.Header.Set("Content-Type", writer)
	rec := httptest.NewRecorder()
	withAuth(newMux(newDownloadStore())).ServeHTTP(rec, req)
	if rec.Code == http.StatusOK {
		t.Fatal("truncated upload succeeded")
	}
	entries, _ := os.ReadDir(root)
	for _, entry := range entries {
		if entry.Name() == ".staging" {
			continue
		}
		t.Fatalf("library entry left behind: %s", entry.Name())
	}
}

func TestUploadIncompleteShardStaysPending(t *testing.T) {
	root := withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	handler := withAuth(newMux(newDownloadStore()))
	payload := tensorGGUF(true)

	postShard := func(name string) *httptest.ResponseRecorder {
		t.Helper()
		var body bytes.Buffer
		writer := multipartWriter(&body, name, payload)
		req := httptest.NewRequest(http.MethodPost, "/uploads", &body)
		req.Header.Set("Authorization", "Bearer secret")
		req.Header.Set("Content-Type", writer)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		return rec
	}

	first := postShard("tiny-00001-of-00002.gguf")
	if first.Code != http.StatusOK {
		t.Fatalf("first shard status = %d body %s", first.Code, first.Body.String())
	}
	var pending map[string]any
	if err := json.Unmarshal(first.Body.Bytes(), &pending); err != nil {
		t.Fatal(err)
	}
	if pending["pending"] != true {
		t.Fatalf("first shard body = %s", first.Body.String())
	}
	if _, err := os.Stat(filepath.Join(root, "tiny", "model.json")); !os.IsNotExist(err) {
		t.Fatal("incomplete shard set entered the library")
	}

	second := postShard("tiny-00002-of-00002.gguf")
	if second.Code != http.StatusOK {
		t.Fatalf("second shard status = %d body %s", second.Code, second.Body.String())
	}
	if _, err := readModel("tiny"); err != nil {
		t.Fatalf("complete shard set: %v", err)
	}
}

func multipartWriter(body *bytes.Buffer, name string, data []byte) string {
	boundary := "bound123"
	body.WriteString("--" + boundary + "\r\n")
	body.WriteString(`Content-Disposition: form-data; name="file"; filename="` + name + `"` + "\r\n")
	body.WriteString("Content-Type: application/octet-stream\r\n\r\n")
	body.Write(data)
	body.WriteString("\r\n--" + boundary + "--\r\n")
	return "multipart/form-data; boundary=" + boundary
}

func TestResponsesIncludeNoSniffAndRejectTrailingJSON(t *testing.T) {
	root := withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	id := "tiny"
	dir := filepath.Join(root, id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeGGUFFile(t, filepath.Join(dir, "model.gguf"))
	if _, err := finalizeDir(dir, id, "upload", "", "", []string{"model.gguf"}); err != nil {
		t.Fatal(err)
	}
	handler := withAuth(newMux(newDownloadStore()))
	req := httptest.NewRequest(http.MethodPut, "/models/"+id+"/runtime", bytes.NewBufferString(`{"ctx":128}{"ctx":256}`))
	req.Header.Set("Authorization", "Bearer secret")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d body %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("missing nosniff header: %v", rec.Header())
	}
}

func TestReadCorruptModelReturns500(t *testing.T) {
	root := withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	dir := filepath.Join(root, "corrupt")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.json"), []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	handler := withAuth(newMux(newDownloadStore()))
	req := httptest.NewRequest(http.MethodGet, "/models/corrupt", nil)
	req.Header.Set("Authorization", "Bearer secret")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("GET status = %d body %s", rec.Code, rec.Body.String())
	}
	req = httptest.NewRequest(http.MethodPut, "/models/corrupt/runtime", bytes.NewBufferString(`{"ctx":128}`))
	req.Header.Set("Authorization", "Bearer secret")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("PUT status = %d body %s", rec.Code, rec.Body.String())
	}
}

func TestRuntimeUpdateRecomputesEstimatedRAM(t *testing.T) {
	root := withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	id := "tiny"
	dir := filepath.Join(root, id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeGGUFFile(t, filepath.Join(dir, "model.gguf"))
	base, err := finalizeDir(dir, id, "upload", "", "", []string{"model.gguf"})
	if err != nil {
		t.Fatal(err)
	}
	handler := withAuth(newMux(newDownloadStore()))
	body, _ := json.Marshal(map[string]any{"ctx": 1024, "cache_k": "q4_0", "cache_v": "q4_0"})
	req := httptest.NewRequest(http.MethodPut, "/models/"+id+"/runtime", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer secret")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d body %s", rec.Code, rec.Body.String())
	}
	var updated modelRecord
	if err := json.Unmarshal(rec.Body.Bytes(), &updated); err != nil {
		t.Fatal(err)
	}
	if updated.EstimatedRAM >= base.EstimatedRAM {
		t.Fatalf("expected reduced RAM estimate: updated=%d base=%d", updated.EstimatedRAM, base.EstimatedRAM)
	}
}

func TestDownloadConflictReturns409(t *testing.T) {
	withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	store := newDownloadStore()
	store.jobs["dl-1"] = &downloadJob{ID: "dl-1", State: "running"}
	handler := withAuth(newMux(store))
	body, _ := json.Marshal(map[string]any{"source": "url", "url": "https://huggingface.co/org/repo/resolve/abc/model.gguf"})
	req := httptest.NewRequest(http.MethodPost, "/downloads", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer secret")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusConflict {
		t.Fatalf("status = %d body %s", rec.Code, rec.Body.String())
	}
}

func TestUploadMismatchedShardDoesNotPoisonPending(t *testing.T) {
	withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	handler := withAuth(newMux(newDownloadStore()))
	payload := tensorGGUF(true)
	post := func(name string) *httptest.ResponseRecorder {
		var body bytes.Buffer
		ct := multipartWriter(&body, name, payload)
		req := httptest.NewRequest(http.MethodPost, "/uploads", &body)
		req.Header.Set("Authorization", "Bearer secret")
		req.Header.Set("Content-Type", ct)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		return rec
	}
	if rec := post("tiny-00001-of-00002.gguf"); rec.Code != http.StatusOK {
		t.Fatalf("shard 1 status = %d body %s", rec.Code, rec.Body.String())
	}
	if rec := post("tiny-00001-of-00003.gguf"); rec.Code != http.StatusBadRequest {
		t.Fatalf("mismatched shard status = %d body %s", rec.Code, rec.Body.String())
	}
	if rec := post("tiny-00002-of-00002.gguf"); rec.Code != http.StatusOK {
		t.Fatalf("shard 2 after mismatch failed: status = %d body %s", rec.Code, rec.Body.String())
	}
}

func TestUploadSkipsLeadingFormFieldAndRejectsConcurrentShardRace(t *testing.T) {
	withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	handler := withAuth(newMux(newDownloadStore()))
	payload := tensorGGUF(true)

	var body bytes.Buffer
	boundary := "bound456"
	body.WriteString("--" + boundary + "\r\n")
	body.WriteString("Content-Disposition: form-data; name=\"note\"\r\n\r\nhello\r\n")
	body.WriteString("--" + boundary + "\r\n")
	body.WriteString("Content-Disposition: form-data; name=\"file\"; filename=\"single.gguf\"\r\n")
	body.WriteString("Content-Type: application/octet-stream\r\n\r\n")
	body.Write(payload)
	body.WriteString("\r\n--" + boundary + "--\r\n")
	req := httptest.NewRequest(http.MethodPost, "/uploads", &body)
	req.Header.Set("Authorization", "Bearer secret")
	req.Header.Set("Content-Type", "multipart/form-data; boundary="+boundary)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("upload with leading field status = %d body %s", rec.Code, rec.Body.String())
	}

	var wg sync.WaitGroup
	codes := make([]int, 2)
	names := []string{"race-00001-of-00002.gguf", "race-00002-of-00002.gguf"}
	for i := range names {
		wg.Add(1)
		go func(idx int, name string) {
			defer wg.Done()
			var b bytes.Buffer
			ct := multipartWriter(&b, name, payload)
			r := httptest.NewRequest(http.MethodPost, "/uploads", &b)
			r.Header.Set("Authorization", "Bearer secret")
			r.Header.Set("Content-Type", ct)
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, r)
			codes[idx] = w.Code
		}(i, names[i])
	}
	wg.Wait()
	for i, code := range codes {
		if code != http.StatusOK {
			t.Fatalf("concurrent shard %d status = %d", i+1, code)
		}
	}
	if _, err := readModel("race"); err != nil {
		t.Fatalf("concurrent shard model missing: %v", err)
	}
}

func TestUploadDiskCapReturns507(t *testing.T) {
	withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	original := getDiskUsage
	getDiskUsage = func() (int64, int64, error) {
		return 0, diskMarginBytes + 10, nil
	}
	t.Cleanup(func() { getDiskUsage = original })

	var body bytes.Buffer
	ct := multipartWriter(&body, "chunked.gguf", tensorGGUF(true))
	req := httptest.NewRequest(http.MethodPost, "/uploads", bytes.NewReader(body.Bytes()))
	req.ContentLength = -1
	req.Header.Set("Authorization", "Bearer secret")
	req.Header.Set("Content-Type", ct)
	rec := httptest.NewRecorder()
	withAuth(newMux(newDownloadStore())).ServeHTTP(rec, req)
	if rec.Code != http.StatusInsufficientStorage {
		t.Fatalf("status = %d body %s", rec.Code, rec.Body.String())
	}
}

func TestUploadRejectsOversizedNonFileFormField(t *testing.T) {
	withModelsDir(t)
	t.Setenv("LLAMA_MANAGER_TOKEN", "secret")
	var body bytes.Buffer
	boundary := "bound789"
	body.WriteString("--" + boundary + "\r\n")
	body.WriteString("Content-Disposition: form-data; name=\"note\"\r\n\r\n")
	body.Write(bytes.Repeat([]byte("a"), maxMultipartNonFileBytes+1))
	body.WriteString("\r\n--" + boundary + "\r\n")
	body.WriteString("Content-Disposition: form-data; name=\"file\"; filename=\"single.gguf\"\r\n")
	body.WriteString("Content-Type: application/octet-stream\r\n\r\n")
	body.Write(tensorGGUF(true))
	body.WriteString("\r\n--" + boundary + "--\r\n")

	req := httptest.NewRequest(http.MethodPost, "/uploads", &body)
	req.Header.Set("Authorization", "Bearer secret")
	req.Header.Set("Content-Type", "multipart/form-data; boundary="+boundary)
	rec := httptest.NewRecorder()
	withAuth(newMux(newDownloadStore())).ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d body %s", rec.Code, rec.Body.String())
	}
}
