package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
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

func TestIsPublicIPBlocksSpecialRanges(t *testing.T) {
	blocked := []string{
		"0.0.0.0", "10.0.0.1", "100.64.0.1", "127.0.0.1", "169.254.169.254",
		"172.16.0.1", "192.0.0.1", "192.0.2.1", "192.168.1.1", "198.18.0.1",
		"198.51.100.1", "203.0.113.1", "224.0.0.1", "240.0.0.1", "255.255.255.255",
		"::", "::1", "64:ff9b::127.0.0.1", "64:ff9b:1::1", "100::1",
		"2001:db8::1", "2002:7f00:1::1", "fc00::1", "fe80::1", "ff02::1",
		"::ffff:127.0.0.1", "::ffff:100.64.0.1", "::ffff:240.0.0.1",
	}
	for _, raw := range blocked {
		if isPublicIP(net.ParseIP(raw)) {
			t.Fatalf("expected %s to be blocked", raw)
		}
	}
	allowed := []string{"1.1.1.1", "8.8.8.8", "2606:4700:4700::1111"}
	for _, raw := range allowed {
		if !isPublicIP(net.ParseIP(raw)) {
			t.Fatalf("expected %s to be allowed", raw)
		}
	}
}

func TestCheckDownloadURLRejectsUserinfoDotsAndBadPort(t *testing.T) {
	original := lookupIP
	lookupIP = func(host string) ([]net.IP, error) {
		return []net.IP{net.ParseIP("1.1.1.1")}, nil
	}
	t.Cleanup(func() { lookupIP = original })

	bad := []string{
		"https://user:pass@huggingface.co/model.gguf",
		"https://.huggingface.co/model.gguf",
		"https://huggingface.co../model.gguf",
		"https://evil..huggingface.co/model.gguf",
		"https://huggingface.co:8443/model.gguf",
		"https://huggingface.co:22/model.gguf",
	}
	for _, raw := range bad {
		if _, err := checkDownloadURL(raw, nil, false); err == nil {
			t.Fatalf("expected %s to be rejected", raw)
		}
	}
	if _, err := checkDownloadURL("https://huggingface.co:443/model.gguf", nil, false); err != nil {
		t.Fatalf("expected port 443 to pass: %v", err)
	}
	if _, err := checkDownloadURL("https://huggingface.co./model.gguf", nil, false); err != nil {
		t.Fatalf("expected single trailing dot to pass: %v", err)
	}
}

func TestDialContextPinsPublicIPAndRejectsRebinding(t *testing.T) {
	original := lookupIP
	calls := 0
	lookupIP = func(host string) ([]net.IP, error) {
		calls++
		if calls == 1 {
			return []net.IP{net.ParseIP("1.1.1.1")}, nil
		}
		return []net.IP{net.ParseIP("127.0.0.1")}, nil
	}
	t.Cleanup(func() { lookupIP = original })

	store := newDownloadStore()
	if _, err := checkDownloadURL("https://huggingface.co/model.gguf", nil, false); err != nil {
		t.Fatalf("initial check failed: %v", err)
	}
	transport := store.httpClient().Transport.(*http.Transport)
	if transport.Proxy != nil {
		t.Fatal("expected Proxy to be disabled")
	}
	if _, err := transport.DialContext(context.Background(), "tcp", "huggingface.co:443"); err == nil {
		t.Fatal("expected DNS rebinding to 127.0.0.1 to fail at dial time")
	}
	if _, err := transport.DialContext(context.Background(), "tcp", "huggingface.co:22"); err == nil {
		t.Fatal("expected non-443 port to fail at dial time")
	}
}

func TestFilenameFromURLUnescapesAndRejectsTraversal(t *testing.T) {
	name, err := filenameFromURL("https://huggingface.co/org/repo/resolve/abc/my%20model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if name != "my model.gguf" {
		t.Fatalf("name = %q", name)
	}
	for _, raw := range []string{
		"https://huggingface.co/org/repo/resolve/abc/..%2Fevil.gguf",
		"https://huggingface.co/org/repo/resolve/abc/dir%5Cevil.gguf",
		"https://huggingface.co/org/repo/resolve/abc/evil%00.gguf",
	} {
		if _, err := filenameFromURL(raw); err == nil {
			t.Fatalf("expected %s to fail", raw)
		}
	}
}

func TestDownloadDoesNotSendTokenToNonHFHost(t *testing.T) {
	withModelsDir(t)
	var gotAuth string
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		_, _ = w.Write(tensorGGUF(true))
	}))
	t.Cleanup(server.Close)
	store := newDownloadStore()
	store.policy.allowPrivate = true
	store.policy.extraHosts = []string{"127.0.0.1"}
	store.policy.skipTLSVerify = true
	dest := filepath.Join(t.TempDir(), "model.gguf")
	if _, err := store.downloadFileTo(store.httpClient(), server.URL+"/model.gguf", "hf_secret", dest, "", &downloadJob{}); err != nil {
		t.Fatal(err)
	}
	if gotAuth != "" {
		t.Fatalf("Authorization header leaked to non-HF host: %q", gotAuth)
	}
}

func TestValidateDownloadRequestEdgeCases(t *testing.T) {
	store := newDownloadStore()
	commit := strings.Repeat("a", 40)
	cases := []downloadRequest{
		{Source: "huggingface", Repo: "org/..", Commit: commit, Files: []downloadFile{{Path: "model.gguf"}}},
		{Source: "huggingface", Repo: "org/repo", Commit: commit, Files: []downloadFile{{Path: "a/model.gguf"}, {Path: "b/Model.gguf"}}},
		{Source: "huggingface", Repo: "org/repo", Commit: commit, Files: []downloadFile{{Path: "model.gguf", SHA256: "not-a-sha"}}},
		{Source: "huggingface", Repo: "org/repo", Commit: commit, Files: []downloadFile{{Path: "mmproj-f16.gguf"}}},
		{Source: "huggingface", Repo: "org/repo", Commit: commit, Files: []downloadFile{{Path: "model-00001-of-00002.gguf"}}},
		{Source: "huggingface", Repo: "org/repo", Commit: commit, Files: []downloadFile{{Path: "bad\x00.gguf"}}},
		{Source: "url", URL: "https://huggingface.co/org/repo/resolve/abc/mmproj-f16.gguf"},
	}
	for i, req := range cases {
		if _, err := store.start(req); err == nil {
			t.Fatalf("case %d unexpectedly succeeded: %+v", i, req)
		}
	}
	req := downloadRequest{
		Source: "huggingface", Repo: "org/repo", Commit: commit,
		Files: []downloadFile{{Path: "mmproj-f16.gguf"}, {Path: "my-model.gguf"}},
	}
	if err := store.validateDownloadRequest(&req); err != nil {
		t.Fatalf("valid mmproj+weights request failed: %v", err)
	}
	if req.ModelID != "my-model" {
		t.Fatalf("ModelID = %q, want my-model", req.ModelID)
	}
}

func TestDownloadChunkedDiskCapRejectsTruncation(t *testing.T) {
	withModelsDir(t)
	original := getDiskUsage
	getDiskUsage = func() (int64, int64, error) {
		return 0, diskMarginBytes + 10, nil
	}
	t.Cleanup(func() { getDiskUsage = original })

	payload := tensorGGUF(true)
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		_, _ = w.Write(payload[:16])
		flusher.Flush()
		_, _ = w.Write(payload[16:])
	}))
	t.Cleanup(server.Close)

	store := newDownloadStore()
	store.policy.allowPrivate = true
	store.policy.extraHosts = []string{"127.0.0.1"}
	store.policy.skipTLSVerify = true
	dest := filepath.Join(t.TempDir(), "model.gguf")
	_, err := store.downloadFileTo(store.httpClient(), server.URL+"/model.gguf", "", dest, "", &downloadJob{})
	if !errors.Is(err, errInsufficientSpace) {
		t.Fatalf("err = %v, want %v", err, errInsufficientSpace)
	}
	if _, statErr := os.Stat(dest + ".part"); !os.IsNotExist(statErr) {
		t.Fatal("partial file was not removed")
	}
}

func TestSanitizeRequestErrorStripsURL(t *testing.T) {
	raw := &url.Error{Op: "Get", URL: "https://s3.us-east-1.amazonaws.com/b/m.gguf?X-Amz-Signature=secret", Err: errors.New("download host is not allowed")}
	got := sanitizeRequestError(raw).Error()
	if strings.Contains(got, "secret") {
		t.Fatalf("error leaked query string: %q", got)
	}
}

func TestDownloadStoreCapsFinishedJobs(t *testing.T) {
	store := newDownloadStore()
	now := time.Now()
	for i := 0; i < maxDownloadJobs+20; i++ {
		id := fmt.Sprintf("dl-%d", i+1)
		store.jobs[id] = &downloadJob{ID: id, State: "done", finishedAt: now.Add(time.Duration(i) * time.Second)}
	}
	store.mutex.Lock()
	store.expireLocked()
	count := len(store.jobs)
	store.mutex.Unlock()
	if count != maxDownloadJobs {
		t.Fatalf("jobs len = %d, want %d", count, maxDownloadJobs)
	}
}

func TestAllowAnyHostPolicy(t *testing.T) {
	policy := downloadPolicy{allowAnyHost: true}
	allowed := []string{
		"https://models.example.com/model.gguf",
		"https://cdn.other.org:443/model.gguf",
		"https://1.1.1.1/model.gguf",
		"https://[2606:4700:4700::1111]/model.gguf",
	}
	for _, raw := range allowed {
		if _, err := parseAllowedDownloadURLWithPolicy(raw, policy); err != nil {
			t.Fatalf("expected %s to be allowed: %v", raw, err)
		}
	}
	blocked := []string{
		"http://models.example.com/model.gguf",
		"https://models.example.com:8443/model.gguf",
		"https://user:pass@models.example.com/model.gguf",
		"https://localhost/model.gguf",
		"https://app.localhost/model.gguf",
		"https://nas.local/model.gguf",
		"https://svc.internal/model.gguf",
		"https://router.lan/model.gguf",
		"https://box.home.arpa/model.gguf",
		"https://127.0.0.1/model.gguf",
		"https://10.0.0.1/model.gguf",
		"https://192.168.1.1/model.gguf",
		"https://198.18.0.10/model.gguf",
		"https://[::1]/model.gguf",
	}
	for _, raw := range blocked {
		if _, err := parseAllowedDownloadURLWithPolicy(raw, policy); err == nil {
			t.Fatalf("expected %s to be blocked", raw)
		}
	}
	// Default strict behavior remains unchanged when allowAnyHost is false.
	if _, err := parseAllowedDownloadURLWithPolicy("https://models.example.com/model.gguf", downloadPolicy{}); err == nil {
		t.Fatal("expected arbitrary host to be blocked by default")
	}
}

func TestPolicyFromEnv(t *testing.T) {
	t.Setenv("LLAMA_MANAGER_USE_PROXY", "")
	t.Setenv("LLAMA_MANAGER_ALLOW_ANY_HOST", "")
	if p := policyFromEnv(); p.useProxy || p.allowAnyHost {
		t.Fatalf("expected defaults false, got %+v", p)
	}
	t.Setenv("LLAMA_MANAGER_USE_PROXY", "1")
	t.Setenv("LLAMA_MANAGER_ALLOW_ANY_HOST", "true")
	if p := policyFromEnv(); !p.useProxy || !p.allowAnyHost {
		t.Fatalf("expected both flags true, got %+v", p)
	}
}

func TestDownloadViaProxyHandlesFakeIPAndChecksAuthRedirect(t *testing.T) {
	withModelsDir(t)
	original := lookupIP
	// Simulate dockergateway Fake-IP DNS returning 198.18.0.10 for any external host.
	lookupIP = func(host string) ([]net.IP, error) {
		return []net.IP{net.ParseIP("198.18.0.10")}, nil
	}
	t.Cleanup(func() { lookupIP = original })

	var targetAuth string
	target := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		targetAuth = r.Header.Get("Authorization")
		_, _ = w.Write(tensorGGUF(true))
	}))
	t.Cleanup(target.Close)
	targetAddr := target.Listener.Addr().String()

	var proxyHit bool
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodConnect {
			http.Error(w, "CONNECT only", http.StatusBadRequest)
			return
		}
		proxyHit = true
		upstream, err := net.DialTimeout("tcp", targetAddr, 5*time.Second)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		hijacker, ok := w.(http.Hijacker)
		if !ok {
			upstream.Close()
			http.Error(w, "no hijack", http.StatusInternalServerError)
			return
		}
		conn, _, err := hijacker.Hijack()
		if err != nil {
			upstream.Close()
			return
		}
		_, _ = io.WriteString(conn, "HTTP/1.1 200 Connection Established\r\n\r\n")
		go func() {
			defer upstream.Close()
			defer conn.Close()
			_, _ = io.Copy(upstream, conn)
		}()
		go func() {
			defer upstream.Close()
			defer conn.Close()
			_, _ = io.Copy(conn, upstream)
		}()
	}))
	t.Cleanup(proxy.Close)

	proxyURL, err := url.Parse(proxy.URL)
	if err != nil {
		t.Fatal(err)
	}
	originalProxy := envProxy
	envProxy = func(_ *http.Request) (*url.URL, error) { return proxyURL, nil }
	t.Cleanup(func() { envProxy = originalProxy })
	store := newDownloadStore()
	store.policy = downloadPolicy{useProxy: true, allowAnyHost: true, skipTLSVerify: true}
	dest := filepath.Join(t.TempDir(), "model.gguf")
	if _, err := store.downloadFileTo(store.httpClient(), "https://models.example.com/model.gguf", "hf_secret", dest, "", &downloadJob{}); err != nil {
		t.Fatalf("proxied download failed: %v", err)
	}
	if !proxyHit {
		t.Fatal("expected request to go through HTTPS_PROXY")
	}
	if targetAuth != "" {
		t.Fatalf("Authorization header leaked to non-HF host via proxy: %q", targetAuth)
	}

	// With USE_PROXY=1 and no proxy matching the URL, Fake-IP/private DNS must still fail closed.
	envProxy = func(_ *http.Request) (*url.URL, error) { return nil, nil }
	dest2 := filepath.Join(t.TempDir(), "model2.gguf")
	if _, err := store.downloadFileTo(store.httpClient(), "https://models.example.com/model.gguf", "", dest2, "", &downloadJob{}); err == nil {
		t.Fatal("expected direct Fake-IP resolution to fail without HTTPS_PROXY")
	}
}
