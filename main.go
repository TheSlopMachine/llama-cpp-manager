package main

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	maxMultipartNonFileParts = 16
	maxMultipartNonFileBytes = 64 << 10
)

func resolvePort() (string, error) {
	port := os.Getenv("PORT")
	if port == "" {
		return "8090", nil
	}
	n, err := strconv.Atoi(port)
	if err != nil || n < 1 || n > 65535 {
		return "", fmt.Errorf("invalid PORT %q", port)
	}
	return port, nil
}

func main() {
	port, err := resolvePort()
	if err != nil {
		log.Fatal(err)
	}
	if len(os.Args) > 1 && os.Args[1] == "health" {
		client := &http.Client{Timeout: 2 * time.Second}
		response, err := client.Get("http://127.0.0.1:" + port + "/health")
		if err != nil {
			os.Exit(1)
		}
		_ = response.Body.Close()
		if response.StatusCode != http.StatusOK {
			os.Exit(1)
		}
		return
	}
	if err := os.MkdirAll(modelsRoot(), 0o755); err != nil {
		log.Fatal(err)
	}
	if err := os.MkdirAll(stagingRoot(), 0o755); err != nil {
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	store := newDownloadStoreWithContext(ctx)
	store.policy = policyFromEnv()
	address := ":" + port
	server := &http.Server{
		Addr:              address,
		Handler:           withAuth(newMux(store)),
		ReadHeaderTimeout: 10 * time.Second,
		// WriteTimeout starts after headers, so a short value would abort a large upload.
		WriteTimeout:   0,
		IdleTimeout:    120 * time.Second,
		MaxHeaderBytes: 1 << 20,
	}
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = server.Shutdown(shutdownCtx)
	}()
	log.Printf("listening on %s", address)
	if err := server.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
	store.wait(5 * time.Second)
}

func newMux(store *downloadStore) *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
	})
	mux.HandleFunc("GET /models", func(w http.ResponseWriter, _ *http.Request) {
		models, err := listModels()
		if err != nil {
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"models": models})
	})
	mux.HandleFunc("GET /models/{id}", func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		if _, err := safeModelDir(id); err != nil {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		record, err := readModel(id)
		if err != nil {
			writeReadModelError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, record)
	})
	mux.HandleFunc("PUT /models/{id}/runtime", func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		if _, err := safeModelDir(id); err != nil {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		var runtime map[string]any
		if err := decodeJSON(w, r, &runtime); err != nil {
			writeDecodeError(w, err)
			return
		}
		parsed, err := parseRuntime(runtime)
		if err != nil {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		unlock := modelLocks.lock(id)
		defer unlock()
		record, err := readModel(id)
		if err != nil {
			writeReadModelError(w, err)
			return
		}
		record.Runtime = parsed
		record.EstimatedRAM = estimateRAMForRuntime(record.SizeBytes, ggufInfo{
			ContextLength:   record.ContextLength,
			EmbeddingLength: record.EmbeddingLength,
			BlockCount:      record.BlockCount,
		}, parsed)
		if err := writeModel(record); err != nil {
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		writeJSON(w, http.StatusOK, record)
	})
	mux.HandleFunc("DELETE /models/{id}", func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		if _, err := safeModelDir(id); err != nil {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		unlock := modelLocks.lock(id)
		defer unlock()
		if err := deleteModel(id); err != nil {
			if errors.Is(err, errSymlinkNotAllowed) {
				writeError(w, http.StatusBadRequest, err)
				return
			}
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
	})
	mux.HandleFunc("POST /downloads", func(w http.ResponseWriter, r *http.Request) {
		var request downloadRequest
		if err := decodeJSON(w, r, &request); err != nil {
			writeDecodeError(w, err)
			return
		}
		job, err := store.start(request)
		if err != nil {
			if errors.Is(err, errDownloadRunning) {
				writeError(w, http.StatusConflict, err)
				return
			}
			writeError(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, http.StatusAccepted, job)
	})
	mux.HandleFunc("GET /downloads/{id}", func(w http.ResponseWriter, r *http.Request) {
		job, ok := store.get(r.PathValue("id"))
		if !ok {
			writeError(w, http.StatusNotFound, fmt.Errorf("download not found"))
			return
		}
		writeJSON(w, http.StatusOK, job)
	})
	mux.HandleFunc("POST /uploads", handleUpload)
	mux.HandleFunc("GET /disk", func(w http.ResponseWriter, _ *http.Request) {
		used, free, err := getDiskUsage()
		if err != nil {
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"used_bytes": used, "free_bytes": free})
	})
	return mux
}

func withAuth(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == "/health" {
			next.ServeHTTP(w, r)
			return
		}
		token := os.Getenv("LLAMA_MANAGER_TOKEN")
		mutating := r.Method != http.MethodGet && r.Method != http.MethodHead
		if token == "" {
			if mutating {
				writeError(w, http.StatusUnauthorized, fmt.Errorf("manager token is not configured"))
				return
			}
			next.ServeHTTP(w, r)
			return
		}
		got := bearerToken(r)
		// Hash both values so ConstantTimeCompare does not leak token length.
		gotHash := sha256.Sum256([]byte(got))
		wantHash := sha256.Sum256([]byte(token))
		if subtle.ConstantTimeCompare(gotHash[:], wantHash[:]) != 1 {
			writeError(w, http.StatusUnauthorized, fmt.Errorf("unauthorized"))
			return
		}
		next.ServeHTTP(w, r)
	})
}

func bearerToken(r *http.Request) string {
	header := r.Header.Get("Authorization")
	const prefix = "Bearer "
	if !strings.HasPrefix(header, prefix) {
		return ""
	}
	return strings.TrimSpace(header[len(prefix):])
}

func decodeJSON(w http.ResponseWriter, r *http.Request, dest any) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxJSONBytes)
	decoder := json.NewDecoder(r.Body)
	if err := decoder.Decode(dest); err != nil {
		return err
	}
	var trailing any
	if err := decoder.Decode(&trailing); err != io.EOF {
		return fmt.Errorf("unexpected trailing data")
	}
	return nil
}

func writeDecodeError(w http.ResponseWriter, err error) {
	var maxBytesErr *http.MaxBytesError
	if errors.As(err, &maxBytesErr) {
		writeError(w, http.StatusRequestEntityTooLarge, fmt.Errorf("request body is too large"))
		return
	}
	writeError(w, http.StatusBadRequest, err)
}

func writeReadModelError(w http.ResponseWriter, err error) {
	if errors.Is(err, os.ErrNotExist) {
		writeError(w, http.StatusNotFound, err)
		return
	}
	if errors.Is(err, errSymlinkNotAllowed) {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	writeError(w, http.StatusInternalServerError, err)
}

func handleUpload(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxModelBytes+(1<<20))
	reader, err := r.MultipartReader()
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	var part io.ReadCloser
	var rawName string
	remainingSkip := int64(maxMultipartNonFileBytes)
	for skipped := 0; skipped <= maxMultipartNonFileParts; skipped++ {
		next, err := reader.NextPart()
		if err != nil {
			writeError(w, http.StatusBadRequest, fmt.Errorf("missing file part"))
			return
		}
		if next.FileName() != "" {
			part = next
			rawName = next.FileName()
			break
		}
		drained, err := io.Copy(io.Discard, io.LimitReader(next, remainingSkip+1))
		if err != nil || drained > remainingSkip {
			writeError(w, http.StatusBadRequest, fmt.Errorf("form field is too large"))
			return
		}
		remainingSkip -= drained
		_ = next.Close()
	}
	if part == nil {
		writeError(w, http.StatusBadRequest, fmt.Errorf("missing file part"))
		return
	}
	defer part.Close()
	name := filepath.Base(strings.ReplaceAll(rawName, "\\", "/"))
	if name == "." || name == ".." || name == "" || strings.ContainsRune(name, 0) || !isGGUFName(name) {
		writeError(w, http.StatusBadRequest, fmt.Errorf("invalid file name"))
		return
	}
	modelID := normalizeModelID(r.URL.Query().Get("model_id"), name)
	if !modelIDPattern.MatchString(modelID) {
		writeError(w, http.StatusBadRequest, fmt.Errorf("invalid model id"))
		return
	}
	need := r.ContentLength
	if need < 0 {
		need = 0
	}
	if err := admitBytes(need); err != nil {
		if errors.Is(err, errFileTooLarge) {
			writeError(w, http.StatusRequestEntityTooLarge, err)
			return
		}
		if errors.Is(err, errInsufficientSpace) {
			writeError(w, http.StatusInsufficientStorage, err)
			return
		}
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	limit, diskLimited, err := streamLimit(r.ContentLength)
	if err != nil {
		if errors.Is(err, errInsufficientSpace) {
			writeError(w, http.StatusInsufficientStorage, err)
			return
		}
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	if err := os.MkdirAll(stagingRoot(), 0o755); err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	staging, err := os.MkdirTemp(stagingRoot(), "upload-")
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	keepStaging := false
	defer func() {
		if !keepStaging {
			_ = os.RemoveAll(staging)
		}
	}()
	temporary, err := safeFilePath(staging, name+".part")
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	file, err := os.Create(temporary)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	hash := sha256.New()
	written, copyErr := io.Copy(io.MultiWriter(file, hash), io.LimitReader(part, limit))
	closeErr := file.Close()
	if copyErr != nil || closeErr != nil {
		_ = os.Remove(temporary)
		var maxBytesErr *http.MaxBytesError
		if errors.As(copyErr, &maxBytesErr) {
			writeError(w, http.StatusRequestEntityTooLarge, errFileTooLarge)
			return
		}
		writeError(w, http.StatusInternalServerError, fmt.Errorf("write upload"))
		return
	}
	if written >= limit {
		_ = os.Remove(temporary)
		if diskLimited {
			writeError(w, http.StatusInsufficientStorage, errInsufficientSpace)
			return
		}
		writeError(w, http.StatusRequestEntityTooLarge, errFileTooLarge)
		return
	}
	if written == 0 {
		_ = os.Remove(temporary)
		writeError(w, http.StatusBadRequest, fmt.Errorf("uploaded file is empty"))
		return
	}
	sum := hex.EncodeToString(hash.Sum(nil))
	final, err := safeFilePath(staging, name)
	if err != nil {
		_ = os.Remove(temporary)
		writeError(w, http.StatusBadRequest, err)
		return
	}
	if err := os.Rename(temporary, final); err != nil {
		_ = os.Remove(temporary)
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	if _, err := inspectGGUF(final); err != nil {
		_ = os.Remove(final)
		writeError(w, http.StatusBadRequest, err)
		return
	}
	unlock := modelLocks.lock(modelID)
	defer unlock()
	if shardPattern.MatchString(name) {
		pending, err := pendingDir(modelID)
		if err != nil {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		if err := os.MkdirAll(pending, 0o755); err != nil {
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		target, err := safeFilePath(pending, name)
		if err != nil {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		if err := os.Rename(final, target); err != nil {
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		files, err := listWeightFiles(pending)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		if err := checkShardSets(files); err != nil {
			if errors.Is(err, errIncompleteShardSet) {
				writeJSON(w, http.StatusOK, map[string]any{
					"upload_id": modelID, "name": name, "size": written, "pending": true,
				})
				return
			}
			_ = os.Remove(target)
			writeError(w, http.StatusBadRequest, err)
			return
		}
		record, err := finalizeDirWithHashes(pending, modelID, "upload", "", "", files, map[string]string{name: sum})
		if err != nil {
			_ = os.Remove(target)
			writeError(w, http.StatusBadRequest, err)
			return
		}
		if err := promoteStaging(pending, modelID); err != nil {
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"upload_id": modelID, "name": name, "size": written, "model_id": record.ID,
		})
		return
	}
	record, err := finalizeDirWithHashes(staging, modelID, "upload", "", "", []string{name}, map[string]string{name: sum})
	if err != nil {
		_ = os.Remove(final)
		writeError(w, http.StatusBadRequest, err)
		return
	}
	if err := promoteStaging(staging, modelID); err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	keepStaging = true
	writeJSON(w, http.StatusOK, map[string]any{
		"upload_id": modelID, "name": name, "size": written, "model_id": record.ID,
	})
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func writeError(w http.ResponseWriter, status int, err error) {
	writeJSON(w, status, map[string]any{"error": err.Error()})
}
