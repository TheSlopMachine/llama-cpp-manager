package main

import (
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	maxDownloadFiles = 256
	jobTTL           = time.Hour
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
	extraHosts    []string
	skipTLSVerify bool
}

type downloadStore struct {
	mutex  sync.Mutex
	jobs   map[string]*downloadJob
	next   int
	policy downloadPolicy
}

func newDownloadStore() *downloadStore {
	return &downloadStore{jobs: map[string]*downloadJob{}}
}

func (store *downloadStore) expireLocked() {
	cutoff := time.Now().Add(-jobTTL)
	for id, job := range store.jobs {
		if job.State != "running" && !job.finishedAt.IsZero() && job.finishedAt.Before(cutoff) {
			delete(store.jobs, id)
		}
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
		return nil, fmt.Errorf("a download is already running")
	}
	store.next++
	job := &downloadJob{ID: fmt.Sprintf("dl-%d", store.next), State: "running", ModelID: request.ModelID}
	store.jobs[job.ID] = job
	copied := *job
	store.mutex.Unlock()
	go store.run(job, request)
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
		parsed, err := url.Parse(request.URL)
		if err != nil || parsed.Scheme != "https" {
			return fmt.Errorf("download URL must use https")
		}
		if !hostAllowed(parsed.Hostname(), store.policy.extraHosts) {
			return fmt.Errorf("download host is not allowed")
		}
		name, err := filenameFromURL(request.URL)
		if err != nil {
			return err
		}
		if !isGGUFName(name) {
			return fmt.Errorf("file is not a GGUF model")
		}
		if request.ModelID == "" {
			request.ModelID = normalizeModelID("", name)
		} else {
			request.ModelID = normalizeModelID(request.ModelID, name)
		}
	case "huggingface":
		if !repoPattern.MatchString(request.Repo) {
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
		for _, file := range request.Files {
			if err := validateRepoPath(file.Path); err != nil {
				return err
			}
			name := path.Base(file.Path)
			if !isGGUFName(name) {
				return fmt.Errorf("file is not a GGUF model")
			}
			if first == "" {
				first = name
			}
			if file.URL != "" {
				parsed, err := url.Parse(file.URL)
				if err != nil || parsed.Scheme != "https" {
					return fmt.Errorf("download URL must use https")
				}
				if !hostAllowed(parsed.Hostname(), store.policy.extraHosts) {
					return fmt.Errorf("download host is not allowed")
				}
			}
		}
		if request.ModelID == "" {
			request.ModelID = normalizeModelID("", first)
		} else {
			request.ModelID = normalizeModelID(request.ModelID, first)
		}
	default:
		return fmt.Errorf("unknown download source")
	}
	if !modelIDPattern.MatchString(request.ModelID) {
		return fmt.Errorf("invalid model id")
	}
	return nil
}

func validateRepoPath(filePath string) error {
	if filePath == "" || strings.Contains(filePath, "\\") || strings.HasPrefix(filePath, "/") {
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

func (store *downloadStore) httpClient() *http.Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.ResponseHeaderTimeout = 30 * time.Second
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
			if _, err := checkDownloadURL(req.URL.String(), store.policy.extraHosts, store.policy.allowPrivate); err != nil {
				return err
			}
			if len(via) > 0 && isHuggingFaceHost(via[0].URL.Hostname()) && !isHuggingFaceHost(req.URL.Hostname()) {
				req.Header.Del("Authorization")
			}
			if len(via) > 0 && !isHuggingFaceHost(req.URL.Hostname()) {
				req.Header.Del("Authorization")
			}
			return nil
		},
	}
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
	names := []string{}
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
		if err := store.downloadFileTo(client, rawURL, request.Token, dest, file.SHA256, job); err != nil {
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
	}
	if err := checkShardSets(names); err != nil {
		store.fail(job, err)
		return
	}
	source := request.Source
	if source == "" {
		source = "huggingface"
	}
	if _, err := finalizeDir(staging, request.ModelID, source, request.Repo, request.Commit, names); err != nil {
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

func (store *downloadStore) downloadFileTo(client *http.Client, rawURL, token, dest, expect string, job *downloadJob) error {
	if _, err := checkDownloadURL(rawURL, store.policy.extraHosts, store.policy.allowPrivate); err != nil {
		return err
	}
	request, err := http.NewRequest(http.MethodGet, rawURL, nil)
	if err != nil {
		return err
	}
	if token != "" {
		request.Header.Set("Authorization", "Bearer "+token)
	}
	response, err := client.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode == http.StatusUnauthorized || response.StatusCode == http.StatusForbidden {
		return fmt.Errorf("Hugging Face refused the download")
	}
	if response.StatusCode == http.StatusNotFound {
		return fmt.Errorf("file not found")
	}
	if response.StatusCode < 200 || response.StatusCode > 299 {
		return fmt.Errorf("download failed with status %d", response.StatusCode)
	}
	if response.ContentLength > maxModelBytes {
		return fmt.Errorf("file is too large")
	}
	need := response.ContentLength
	if need < 0 {
		need = 0
	}
	if err := admitBytes(need); err != nil {
		return err
	}
	if response.ContentLength > 0 {
		store.mutex.Lock()
		job.Total += response.ContentLength
		store.mutex.Unlock()
	}
	temporary := dest + ".part"
	file, err := os.Create(temporary)
	if err != nil {
		return err
	}
	hash := sha256.New()
	limit := int64(maxModelBytes) + 1
	if response.ContentLength < 0 {
		_, free, diskErr := getDiskUsage()
		if diskErr != nil {
			_ = file.Close()
			_ = os.Remove(temporary)
			return diskErr
		}
		if free > diskMarginBytes {
			remain := free - diskMarginBytes
			if remain < limit {
				limit = remain + 1
			}
		}
	}
	written, err := io.Copy(io.MultiWriter(file, hash, progressWriter{job: job, store: store}), io.LimitReader(response.Body, limit))
	closeErr := file.Close()
	if err != nil {
		_ = os.Remove(temporary)
		return err
	}
	if closeErr != nil {
		_ = os.Remove(temporary)
		return closeErr
	}
	if written > maxModelBytes {
		_ = os.Remove(temporary)
		return fmt.Errorf("file is too large")
	}
	sum := hex.EncodeToString(hash.Sum(nil))
	if expect != "" && !strings.EqualFold(expect, sum) {
		_ = os.Remove(temporary)
		return fmt.Errorf("checksum mismatch")
	}
	if written == 0 {
		_ = os.Remove(temporary)
		return fmt.Errorf("downloaded file is empty")
	}
	if err := os.Rename(temporary, dest); err != nil {
		_ = os.Remove(temporary)
		return err
	}
	return nil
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
