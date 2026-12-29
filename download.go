package main

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

const (
	maxDownloadFiles = 256
	maxDownloadJobs  = 128
	jobTTL           = time.Hour
)

var (
	errDownloadRunning = errString("a download is already running")
	sha256Pattern      = regexp.MustCompile(`^[0-9a-fA-F]{64}$`)
	envProxy           = http.ProxyFromEnvironment
)

type downloadFile struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256,omitempty"`
	URL    string `json:"url,omitempty"`
}

type downloadRequest struct {
	Source  string         `json:"source"`
	Repo    string         `json:"repo"`
	Commit  string         `json:"commit"`
	URL     string         `json:"url"`
	Token   string         `json:"token"`
	ModelID string         `json:"model_id"`
	Files   []downloadFile `json:"files"`
}

type downloadJob struct {
	ID         string    `json:"id"`
	State      string    `json:"state"`
	Done       int64     `json:"done"`
	Total      int64     `json:"total"`
	Error      string    `json:"error,omitempty"`
	ModelID    string    `json:"model_id,omitempty"`
	FileName   string    `json:"file_name,omitempty"`
	finishedAt time.Time `json:"-"`
}

type downloadPolicy struct {
	allowPrivate  bool
	allowAnyHost  bool
	useProxy      bool
	extraHosts    []string
	skipTLSVerify bool
}

func isEnvEnabled(name string) bool {
	value := strings.ToLower(strings.TrimSpace(os.Getenv(name)))
	return value == "1" || value == "true" || value == "yes"
}

func policyFromEnv() downloadPolicy {
	return downloadPolicy{
		allowAnyHost: isEnvEnabled("LLAMA_MANAGER_ALLOW_ANY_HOST"),
		useProxy:     isEnvEnabled("LLAMA_MANAGER_USE_PROXY"),
	}
}

type downloadStore struct {
	mutex  sync.Mutex
	jobs   map[string]*downloadJob
	next   int
	policy downloadPolicy
	ctx    context.Context
	wg     sync.WaitGroup
}

func newDownloadStore() *downloadStore {
	return newDownloadStoreWithContext(context.Background())
}

func newDownloadStoreWithContext(ctx context.Context) *downloadStore {
	if ctx == nil {
		ctx = context.Background()
	}
	return &downloadStore{jobs: map[string]*downloadJob{}, ctx: ctx}
}

func (store *downloadStore) context() context.Context {
	if store.ctx == nil {
		return context.Background()
	}
	return store.ctx
}

func (store *downloadStore) wait(timeout time.Duration) {
	done := make(chan struct{})
	go func() {
		store.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(timeout):
	}
}

func (store *downloadStore) expireLocked() {
	cutoff := time.Now().Add(-jobTTL)
	for id, job := range store.jobs {
		if job.State != "running" && !job.finishedAt.IsZero() && job.finishedAt.Before(cutoff) {
			delete(store.jobs, id)
		}
	}
	for len(store.jobs) > maxDownloadJobs {
		var oldestID string
		var oldestTime time.Time
		for id, job := range store.jobs {
			if job.State == "running" {
				continue
			}
			if oldestID == "" || job.finishedAt.Before(oldestTime) {
				oldestID = id
				oldestTime = job.finishedAt
			}
		}
		if oldestID == "" {
			break
		}
		delete(store.jobs, oldestID)
	}
}

func (store *downloadStore) runningLocked() bool {
	for _, job := range store.jobs {
		if job.State == "running" {
			return true
		}
	}
	return false
}

func (store *downloadStore) start(request downloadRequest) (*downloadJob, error) {
	if err := store.validateDownloadRequest(&request); err != nil {
		return nil, err
	}
	store.mutex.Lock()
	store.expireLocked()
	if store.runningLocked() {
		store.mutex.Unlock()
		return nil, errDownloadRunning
	}
	store.next++
	job := &downloadJob{ID: fmt.Sprintf("dl-%d", store.next), State: "running", ModelID: request.ModelID}
	store.jobs[job.ID] = job
	copied := *job
	store.wg.Add(1)
	store.mutex.Unlock()
	go func() {
		defer store.wg.Done()
		store.run(job, request)
	}()
	return &copied, nil
}

func (store *downloadStore) get(id string) (*downloadJob, bool) {
	store.mutex.Lock()
	defer store.mutex.Unlock()
	store.expireLocked()
	job, ok := store.jobs[id]
	if !ok {
		return nil, false
	}
	copied := *job
	return &copied, true
}

func (store *downloadStore) validateDownloadRequest(request *downloadRequest) error {
	source := request.Source
	if source == "" {
		if request.URL != "" {
			source = "url"
		} else {
			source = "huggingface"
		}
		request.Source = source
	}
	switch source {
	case "url":
		if request.URL == "" {
			return fmt.Errorf("missing download URL")
		}
		if _, err := parseAllowedDownloadURLWithPolicy(request.URL, store.policy); err != nil {
			return err
		}
		name, err := filenameFromURL(request.URL)
		if err != nil {
			return err
		}
		if !isGGUFName(name) {
			return fmt.Errorf("file is not a GGUF model")
		}
		if strings.HasPrefix(strings.ToLower(name), "mmproj") {
			return fmt.Errorf("no GGUF weights found")
		}
		request.ModelID = normalizeModelID(request.ModelID, name)
	case "huggingface":
		if !repoPattern.MatchString(request.Repo) {
			return fmt.Errorf("invalid repository")
		}
		repoParts := strings.Split(request.Repo, "/")
		if repoParts[1] == "." || repoParts[1] == ".." {
			return fmt.Errorf("invalid repository")
		}
		if !commitPattern.MatchString(request.Commit) {
			return fmt.Errorf("Hugging Face downloads require a commit SHA")
		}
		if len(request.Files) == 0 {
			return fmt.Errorf("no files to download")
		}
		if len(request.Files) > maxDownloadFiles {
			return fmt.Errorf("too many files")
		}
		first := ""
		seenNames := map[string]bool{}
		baseNames := make([]string, 0, len(request.Files))
		hasWeights := false
		for _, file := range request.Files {
			if err := validateRepoPath(file.Path); err != nil {
				return err
			}
			name := path.Base(file.Path)
			if !isGGUFName(name) {
				return fmt.Errorf("file is not a GGUF model")
			}
			if _, err := safeFilePath(stagingRoot(), name); err != nil {
				return err
			}
			lowerName := strings.ToLower(name)
			if seenNames[lowerName] {
				return fmt.Errorf("duplicate file name")
			}
			seenNames[lowerName] = true
			baseNames = append(baseNames, name)
			if !strings.HasPrefix(lowerName, "mmproj") {
				hasWeights = true
			}
			if file.SHA256 != "" && !sha256Pattern.MatchString(file.SHA256) {
				return fmt.Errorf("invalid checksum")
			}
			if first == "" && !strings.HasPrefix(lowerName, "mmproj") {
				first = name
			}
			if file.URL != "" {
				if _, err := parseAllowedDownloadURLWithPolicy(file.URL, store.policy); err != nil {
					return err
				}
			}
		}
		if !hasWeights {
			return fmt.Errorf("no GGUF weights found")
		}
		if err := checkShardSets(baseNames); err != nil {
			return err
		}
		request.ModelID = normalizeModelID(request.ModelID, first)
	default:
		return fmt.Errorf("unknown download source")
	}
	if !modelIDPattern.MatchString(request.ModelID) {
		return fmt.Errorf("invalid model id")
	}
	return nil
}

func validateRepoPath(filePath string) error {
	if filePath == "" || strings.Contains(filePath, "\\") || strings.ContainsRune(filePath, 0) || strings.HasPrefix(filePath, "/") {
		return fmt.Errorf("invalid file name")
	}
	for _, part := range strings.Split(filePath, "/") {
		if part == "" || part == "." || part == ".." {
			return fmt.Errorf("invalid file name")
		}
	}
	return nil
}

func hfResolveURL(repo, commit, filePath string) (string, error) {
	if err := validateRepoPath(filePath); err != nil {
		return "", err
	}
	parts := strings.Split(filePath, "/")
	escaped := make([]string, len(parts))
	for i, part := range parts {
		escaped[i] = url.PathEscape(part)
	}
	repoParts := strings.Split(repo, "/")
	return "https://huggingface.co/" + url.PathEscape(repoParts[0]) + "/" + url.PathEscape(repoParts[1]) +
		"/resolve/" + commit + "/" + strings.Join(escaped, "/"), nil
}

func (store *downloadStore) proxyForURL(rawURL string) (*url.URL, error) {
	if !store.policy.useProxy {
		return nil, nil
	}
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("invalid download URL")
	}
	return envProxy(&http.Request{URL: parsed})
}

func (store *downloadStore) newHTTPClient(proxyURL *url.URL) *http.Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.ResponseHeaderTimeout = 30 * time.Second
	dialer := &net.Dialer{Timeout: 15 * time.Second, KeepAlive: 30 * time.Second}
	if proxyURL != nil {
		// Pin every request and redirect through the explicit proxy URL so the
		// trusted router proxy enforces allow-list and public-IP checks (and
		// Fake-IP DNS answers in 198.18.0.0/15 do not break downloads).
		transport.Proxy = http.ProxyURL(proxyURL)
		transport.DialContext = dialer.DialContext
	} else {
		// Disable proxy env vars so DialContext validates and pins the actual target IP.
		transport.Proxy = nil
		transport.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
			host, port, err := net.SplitHostPort(addr)
			if err != nil {
				return nil, err
			}
			if store.policy.allowPrivate {
				return dialer.DialContext(ctx, network, addr)
			}
			if port != "443" {
				return nil, fmt.Errorf("download port is not allowed")
			}
			ips, err := resolvePublicIPs(host)
			if err != nil {
				return nil, err
			}
			var lastErr error
			for _, ip := range ips {
				conn, dialErr := dialer.DialContext(ctx, network, net.JoinHostPort(ip.String(), port))
				if dialErr == nil {
					return conn, nil
				}
				lastErr = dialErr
			}
			return nil, lastErr
		}
	}
	if store.policy.skipTLSVerify {
		if transport.TLSClientConfig == nil {
			transport.TLSClientConfig = &tls.Config{}
		}
		transport.TLSClientConfig.InsecureSkipVerify = true
	}
	return &http.Client{
		Timeout:   0,
		Transport: transport,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 10 {
				return fmt.Errorf("too many redirects")
			}
			// DialContext (or the trusted proxy) validates IPs on every new connection.
			if _, err := parseAllowedDownloadURLWithPolicy(req.URL.String(), store.policy); err != nil {
				return err
			}
			if !isHuggingFaceHost(req.URL.Hostname()) {
				req.Header.Del("Authorization")
			}
			return nil
		},
	}
}

func (store *downloadStore) httpClient() *http.Client {
	return store.newHTTPClient(nil)
}

func (store *downloadStore) run(job *downloadJob, request downloadRequest) {
	if err := os.MkdirAll(stagingRoot(), 0o755); err != nil {
		store.fail(job, err)
		return
	}
	staging := filepath.Join(stagingRoot(), job.ID)
	_ = os.RemoveAll(staging)
	if err := os.MkdirAll(staging, 0o755); err != nil {
		store.fail(job, err)
		return
	}
	defer func() {
		store.mutex.Lock()
		state := job.State
		if state == "running" {
			job.State = "error"
			job.Error = "download aborted"
			job.finishedAt = time.Now()
		}
		state = job.State
		store.mutex.Unlock()
		if state != "done" {
			_ = os.RemoveAll(staging)
		}
	}()
	files := request.Files
	if request.Source == "url" {
		name, err := filenameFromURL(request.URL)
		if err != nil {
			store.fail(job, err)
			return
		}
		files = []downloadFile{{Path: name, URL: request.URL}}
	}
	if len(files) == 0 {
		store.fail(job, fmt.Errorf("no files to download"))
		return
	}
	client := store.httpClient()
	names := make([]string, 0, len(files))
	hashes := make(map[string]string, len(files))
	for _, file := range files {
		name := path.Base(file.Path)
		dest, err := safeFilePath(staging, name)
		if err != nil {
			store.fail(job, err)
			return
		}
		rawURL := file.URL
		if rawURL == "" {
			rawURL, err = hfResolveURL(request.Repo, request.Commit, file.Path)
			if err != nil {
				store.fail(job, err)
				return
			}
		}
		store.mutex.Lock()
		job.FileName = name
		store.mutex.Unlock()
		sum, err := store.downloadFileTo(client, rawURL, request.Token, dest, file.SHA256, job)
		if err != nil {
			store.fail(job, err)
			return
		}
		if isGGUFName(name) {
			if _, err := inspectGGUF(dest); err != nil {
				store.fail(job, err)
				return
			}
		}
		names = append(names, name)
		hashes[name] = sum
	}
	if err := checkShardSets(names); err != nil {
		store.fail(job, err)
		return
	}
	unlock := modelLocks.lock(request.ModelID)
	defer unlock()
	if _, err := finalizeDirWithHashes(staging, request.ModelID, request.Source, request.Repo, request.Commit, names, hashes); err != nil {
		store.fail(job, err)
		return
	}
	if err := promoteStaging(staging, request.ModelID); err != nil {
		store.fail(job, err)
		return
	}
	store.mutex.Lock()
	job.State = "done"
	job.finishedAt = time.Now()
	store.mutex.Unlock()
}

func (store *downloadStore) fail(job *downloadJob, err error) {
	store.mutex.Lock()
	job.State = "error"
	job.Error = err.Error()
	job.finishedAt = time.Now()
	store.mutex.Unlock()
}

func sanitizeRequestError(err error) error {
	var urlErr *url.Error
	if errors.As(err, &urlErr) && urlErr.Err != nil {
		return urlErr.Err
	}
	return err
}

func (store *downloadStore) downloadFileTo(client *http.Client, rawURL, token, dest, expect string, job *downloadJob) (string, error) {
	parsed, err := parseAllowedDownloadURLWithPolicy(rawURL, store.policy)
	if err != nil {
		return "", err
	}
	proxyURL, err := store.proxyForURL(rawURL)
	if err != nil {
		return "", err
	}
	requestClient := client
	if proxyURL != nil {
		requestClient = store.newHTTPClient(proxyURL)
		defer requestClient.CloseIdleConnections()
	} else {
		if err := checkPublicHost(parsed.Hostname(), store.policy.allowPrivate); err != nil {
			return "", err
		}
	}
	request, err := http.NewRequestWithContext(store.context(), http.MethodGet, rawURL, nil)
	if err != nil {
		return "", err
	}
	request.Header.Set("Accept-Encoding", "identity")
	if token != "" && isHuggingFaceHost(parsed.Hostname()) {
		request.Header.Set("Authorization", "Bearer "+token)
	}
	response, err := requestClient.Do(request)
	if err != nil {
		return "", sanitizeRequestError(err)
	}
	defer response.Body.Close()
	if response.StatusCode == http.StatusUnauthorized || response.StatusCode == http.StatusForbidden {
		if isHuggingFaceHost(response.Request.URL.Hostname()) {
			return "", fmt.Errorf("Hugging Face refused the download")
		}
		return "", fmt.Errorf("download refused")
	}
	if response.StatusCode == http.StatusNotFound {
		return "", fmt.Errorf("file not found")
	}
	if response.StatusCode < 200 || response.StatusCode > 299 {
		return "", fmt.Errorf("download failed with status %d", response.StatusCode)
	}
	if response.ContentLength > maxModelBytes {
		return "", errFileTooLarge
	}
	need := response.ContentLength
	if need < 0 {
		need = 0
	}
	if err := admitBytes(need); err != nil {
		return "", err
	}
	limit, diskLimited, err := streamLimit(response.ContentLength)
	if err != nil {
		return "", err
	}
	if response.ContentLength > 0 {
		store.mutex.Lock()
		job.Total += response.ContentLength
		store.mutex.Unlock()
	}
	temporary := dest + ".part"
	file, err := os.Create(temporary)
	if err != nil {
		return "", err
	}
	hash := sha256.New()
	written, err := io.Copy(io.MultiWriter(file, hash, progressWriter{job: job, store: store}), io.LimitReader(response.Body, limit))
	closeErr := file.Close()
	if err != nil {
		_ = os.Remove(temporary)
		return "", err
	}
	if closeErr != nil {
		_ = os.Remove(temporary)
		return "", closeErr
	}
	if written >= limit {
		_ = os.Remove(temporary)
		if diskLimited {
			return "", errInsufficientSpace
		}
		return "", errFileTooLarge
	}
	if response.ContentLength >= 0 && written != response.ContentLength {
		_ = os.Remove(temporary)
		return "", fmt.Errorf("download truncated")
	}
	sum := hex.EncodeToString(hash.Sum(nil))
	if expect != "" && !strings.EqualFold(expect, sum) {
		_ = os.Remove(temporary)
		return "", fmt.Errorf("checksum mismatch")
	}
	if written == 0 {
		_ = os.Remove(temporary)
		return "", fmt.Errorf("downloaded file is empty")
	}
	if err := os.Rename(temporary, dest); err != nil {
		_ = os.Remove(temporary)
		return "", err
	}
	return sum, nil
}

type progressWriter struct {
	job   *downloadJob
	store *downloadStore
}

func (writer progressWriter) Write(p []byte) (int, error) {
	writer.store.mutex.Lock()
	writer.job.Done += int64(len(p))
	writer.store.mutex.Unlock()
	return len(p), nil
}
