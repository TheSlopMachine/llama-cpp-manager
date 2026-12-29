package main

import (
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func TestDownloadURLRejectsHTTPAndUnknownHost(t *testing.T) {
	if _, err := checkDownloadURL("http://huggingface.co/model.gguf", nil, false); err == nil {
		t.Fatal("expected http to fail")
	}
	if _, err := checkDownloadURL("https://evil.example/model.gguf", nil, false); err == nil {
		t.Fatal("expected unknown host to fail")
	}
	if _, err := checkDownloadURL("https://github.com/org/repo/model.gguf", nil, false); err == nil {
		t.Fatal("expected github.com to fail")
	}
}

func TestDownloadURLRejectsPrivateAddress(t *testing.T) {
	original := lookupIP
	lookupIP = func(host string) ([]net.IP, error) {
		return []net.IP{net.ParseIP("127.0.0.1")}, nil
	}
	t.Cleanup(func() { lookupIP = original })
	if _, err := checkDownloadURL("https://huggingface.co/model.gguf", nil, false); err == nil {
		t.Fatal("expected private address to fail")
	}
}

func TestHuggingFaceRequiresCommitSHA(t *testing.T) {
	store := newDownloadStore()
	_, err := store.start(downloadRequest{
		Source: "huggingface", Repo: "org/repo", Commit: "main",
		Files: []downloadFile{{Path: "model.gguf"}}, ModelID: "repo",
	})
	if err == nil {
		t.Fatal("expected branch name to fail")
	}
}

func TestDownloadRedirectRejectsDisallowedHost(t *testing.T) {
	withModelsDir(t)
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "https://evil.example/stolen.gguf", http.StatusFound)
	}))
	t.Cleanup(server.Close)
	store := newDownloadStore()
	store.policy.allowPrivate = true
	store.policy.extraHosts = []string{"127.0.0.1"}
	store.policy.skipTLSVerify = true
	job, err := store.start(downloadRequest{
		Source: "url", URL: server.URL + "/model.gguf", ModelID: "redir",
	})
	if err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		got, ok := store.get(job.ID)
		if !ok {
			t.Fatal("job disappeared")
		}
		if got.State == "error" {
			return
		}
		if got.State == "done" {
			t.Fatal("redirect to a disallowed host succeeded")
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("download did not finish")
}

func TestFailedRedownloadKeepsExistingModel(t *testing.T) {
	root := withModelsDir(t)
	id := "stable"
	dir := filepath.Join(root, id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeGGUFFile(t, filepath.Join(dir, "model.gguf"))
	if _, err := finalizeDir(dir, id, "upload", "", "", []string{"model.gguf"}); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(filepath.Join(dir, "model.json"))
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "nope", http.StatusInternalServerError)
	}))
	t.Cleanup(server.Close)
	store := newDownloadStore()
	store.policy.allowPrivate = true
	store.policy.extraHosts = []string{"127.0.0.1"}
	store.policy.skipTLSVerify = true
	job, err := store.start(downloadRequest{
		Source: "url", URL: server.URL + "/model.gguf", ModelID: id,
	})
	if err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		got, _ := store.get(job.ID)
		if got.State == "error" {
			after, err := os.ReadFile(filepath.Join(dir, "model.json"))
			if err != nil {
				t.Fatalf("existing model.json missing: %v", err)
			}
			if string(after) != string(before) {
				t.Fatal("existing model.json changed")
			}
			if _, err := os.Stat(filepath.Join(dir, "model.gguf")); err != nil {
				t.Fatalf("existing weights missing: %v", err)
			}
			return
		}
		if got.State == "done" {
			t.Fatal("failed download reported success")
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("download did not finish")
}

func TestStartReturnsJobCopy(t *testing.T) {
	withModelsDir(t)
	started := make(chan struct{})
	release := make(chan struct{})
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(started)
		<-release
		_, _ = w.Write(tensorGGUF(true))
	}))
	t.Cleanup(server.Close)
	store := newDownloadStore()
	store.policy.allowPrivate = true
	store.policy.extraHosts = []string{"127.0.0.1"}
	store.policy.skipTLSVerify = true
	job, err := store.start(downloadRequest{
		Source: "url", URL: server.URL + "/model.gguf", ModelID: "copy-race",
	})
	if err != nil {
		t.Fatal(err)
	}
	<-started
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		_, _ = json.Marshal(job)
	}()
	go func() {
		defer wg.Done()
		_, _ = store.get(job.ID)
	}()
	wg.Wait()
	close(release)
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		got, _ := store.get(job.ID)
		if got.State == "done" || got.State == "error" {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
}
