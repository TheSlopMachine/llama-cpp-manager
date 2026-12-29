package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

var errSymlinkNotAllowed = errString("symlinks are not allowed")

type refLock struct {
	mu   sync.Mutex
	refs int
}

type keyLocker struct {
	mu    sync.Mutex
	locks map[string]*refLock
}

var modelLocks = &keyLocker{locks: map[string]*refLock{}}

func (k *keyLocker) lock(key string) func() {
	k.mu.Lock()
	entry := k.locks[key]
	if entry == nil {
		entry = &refLock{}
		k.locks[key] = entry
	}
	entry.refs++
	k.mu.Unlock()

	entry.mu.Lock()
	return func() {
		entry.mu.Unlock()
		k.mu.Lock()
		entry.refs--
		if entry.refs == 0 {
			delete(k.locks, key)
		}
		k.mu.Unlock()
	}
}

func rejectSymlink(path string) error {
	info, err := os.Lstat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return errSymlinkNotAllowed
	}
	return nil
}

var (
	modelIDPattern = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,80}$`)
	shardPattern   = regexp.MustCompile(`(?i)^(.+)-(\d{5})-of-(\d{5})\.gguf$`)
	shardIDPattern = regexp.MustCompile(`(?i)^(.+)-(\d{5})-of-(\d{5})$`)
	commitPattern  = regexp.MustCompile(`^[0-9a-fA-F]{40}$`)
	repoPattern    = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+$`)
)

type modelRecord struct {
	ID              string         `json:"id"`
	DisplayName     string         `json:"display_name"`
	Source          string         `json:"source"`
	Repo            string         `json:"repo,omitempty"`
	Commit          string         `json:"commit,omitempty"`
	Files           []string       `json:"files"`
	SizeBytes       int64          `json:"size_bytes"`
	SHA256          string         `json:"sha256,omitempty"`
	Architecture    string         `json:"architecture,omitempty"`
	Quantization    string         `json:"quantization,omitempty"`
	ParameterCount  uint64         `json:"parameter_count,omitempty"`
	ContextLength   uint64         `json:"context_length,omitempty"`
	EmbeddingLength uint64         `json:"embedding_length,omitempty"`
	BlockCount      uint64         `json:"block_count,omitempty"`
	EstimatedRAM    int64          `json:"estimated_ram_bytes"`
	Vision          bool           `json:"vision"`
	Embedding       bool           `json:"embedding"`
	Runtime         map[string]any `json:"runtime,omitempty"`
}

func modelsRoot() string {
	if root := os.Getenv("MODELS_DIR"); root != "" {
		return root
	}
	return "/models"
}

func stagingRoot() string {
	return filepath.Join(modelsRoot(), ".staging")
}

func underRoot(root, path string) error {
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return err
	}
	absPath, err := filepath.Abs(path)
	if err != nil {
		return err
	}
	rel, err := filepath.Rel(absRoot, absPath)
	if err != nil {
		return err
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return fmt.Errorf("path escapes models directory")
	}
	return nil
}

func safeModelDir(id string) (string, error) {
	if !modelIDPattern.MatchString(id) {
		return "", fmt.Errorf("invalid model id")
	}
	dir := filepath.Join(modelsRoot(), id)
	if err := underRoot(modelsRoot(), dir); err != nil {
		return "", err
	}
	return dir, nil
}

func safeFilePath(dir, name string) (string, error) {
	if name == "" || name != filepath.Base(name) || name == "." || name == ".." || strings.ContainsAny(name, `/\`) {
		return "", fmt.Errorf("invalid file name")
	}
	path := filepath.Join(dir, name)
	if err := underRoot(dir, path); err != nil {
		return "", err
	}
	return path, nil
}

func slugID(name string) string {
	base := strings.TrimSuffix(filepath.Base(name), filepath.Ext(name))
	base = strings.ToLower(base)
	var b strings.Builder
	for _, r := range base {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '.' || r == '_' || r == '-' {
			b.WriteRune(r)
		} else {
			b.WriteByte('-')
		}
	}
	id := strings.Trim(b.String(), "-._")
	if id == "" {
		id = "model"
	}
	if len(id) > 80 {
		id = id[:80]
	}
	return id
}

func normalizeModelID(id, fileName string) string {
	if fileName != "" {
		if match := shardPattern.FindStringSubmatch(fileName); match != nil {
			return slugID(match[1])
		}
	}
	if match := shardIDPattern.FindStringSubmatch(id); match != nil {
		return slugID(match[1])
	}
	if id != "" {
		return id
	}
	if fileName != "" {
		return slugID(fileName)
	}
	return "model"
}

func listModels() ([]modelRecord, error) {
	entries, err := os.ReadDir(modelsRoot())
	if err != nil {
		if os.IsNotExist(err) {
			return []modelRecord{}, nil
		}
		return nil, err
	}
	models := []modelRecord{}
	for _, entry := range entries {
		if !entry.IsDir() || !modelIDPattern.MatchString(entry.Name()) {
			continue
		}
		jsonPath := filepath.Join(modelsRoot(), entry.Name(), "model.json")
		if _, err := os.Stat(jsonPath); err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return nil, err
		}
		record, err := readModel(entry.Name())
		if err != nil {
			return nil, err
		}
		models = append(models, record)
	}
	return models, nil
}

func readModel(id string) (modelRecord, error) {
	dir, err := safeModelDir(id)
	if err != nil {
		return modelRecord{}, err
	}
	if err := rejectSymlink(dir); err != nil {
		return modelRecord{}, err
	}
	jsonPath := filepath.Join(dir, "model.json")
	if err := rejectSymlink(jsonPath); err != nil {
		return modelRecord{}, err
	}
	raw, err := os.ReadFile(jsonPath)
	if err != nil {
		return modelRecord{}, err
	}
	var record modelRecord
	if err := json.Unmarshal(raw, &record); err != nil {
		return modelRecord{}, err
	}
	return record, nil
}

func writeModelAt(dir string, record modelRecord) error {
	if err := rejectSymlink(dir); err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(record, "", "  ")
	if err != nil {
		return err
	}
	path := filepath.Join(dir, "model.json")
	if err := underRoot(modelsRoot(), path); err != nil {
		return err
	}
	if err := rejectSymlink(path); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".model-*.json.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(raw); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(0o644); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func writeModel(record modelRecord) error {
	dir, err := safeModelDir(record.ID)
	if err != nil {
		return err
	}
	return writeModelAt(dir, record)
}

func deleteModel(id string) error {
	dir, err := safeModelDir(id)
	if err != nil {
		return err
	}
	if err := rejectSymlink(dir); err != nil {
		return err
	}
	return os.RemoveAll(dir)
}

func listWeightFiles(directory string) ([]string, error) {
	entries, err := os.ReadDir(directory)
	if err != nil {
		return nil, err
	}
	files := []string{}
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || name == "model.json" || strings.HasSuffix(name, ".part") ||
			(strings.HasPrefix(name, ".model-") && strings.HasSuffix(name, ".tmp")) {
			continue
		}
		files = append(files, name)
	}
	return files, nil
}

var errIncompleteShardSet = fmt.Errorf("incomplete shard set")

func checkShardSets(files []string) error {
	type shardSet struct {
		total int
		seen  map[int]bool
	}
	sets := map[string]*shardSet{}
	for _, name := range files {
		match := shardPattern.FindStringSubmatch(name)
		if match == nil {
			continue
		}
		index, err := strconv.Atoi(match[2])
		if err != nil {
			return fmt.Errorf("invalid shard name")
		}
		total, err := strconv.Atoi(match[3])
		if err != nil {
			return fmt.Errorf("invalid shard name")
		}
		if total < 1 || index < 1 || index > total {
			return fmt.Errorf("invalid shard name")
		}
		key := strings.ToLower(match[1])
		set := sets[key]
		if set == nil {
			set = &shardSet{total: total, seen: map[int]bool{}}
			sets[key] = set
		}
		if set.total != total {
			return fmt.Errorf("shard set totals do not match")
		}
		set.seen[index] = true
	}
	for _, set := range sets {
		if len(set.seen) != set.total {
			return errIncompleteShardSet
		}
		for i := 1; i <= set.total; i++ {
			if !set.seen[i] {
				return errIncompleteShardSet
			}
		}
	}
	return nil
}

func finalizeDir(directory, id, source, repo, commit string, files []string) (modelRecord, error) {
	return finalizeDirWithHashes(directory, id, source, repo, commit, files, nil)
}

func finalizeDirWithHashes(directory, id, source, repo, commit string, files []string, hashes map[string]string) (modelRecord, error) {
	if !modelIDPattern.MatchString(id) {
		return modelRecord{}, fmt.Errorf("invalid model id")
	}
	if err := rejectSymlink(directory); err != nil {
		return modelRecord{}, err
	}
	sorted := append([]string(nil), files...)
	sort.Strings(sorted)
	if err := checkShardSets(sorted); err != nil {
		return modelRecord{}, err
	}
	var primary string
	var primaryName string
	var size int64
	vision := false
	names := []string{}
	for _, name := range sorted {
		path, err := safeFilePath(directory, name)
		if err != nil {
			return modelRecord{}, err
		}
		info, err := os.Lstat(path)
		if err != nil {
			return modelRecord{}, err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return modelRecord{}, errSymlinkNotAllowed
		}
		if !info.Mode().IsRegular() {
			return modelRecord{}, fmt.Errorf("invalid file type")
		}
		fileSize := info.Size()
		if fileSize > math.MaxInt64-size {
			return modelRecord{}, fmt.Errorf("total model size overflow")
		}
		size += fileSize
		names = append(names, name)
		lower := strings.ToLower(name)
		if isGGUFName(name) && strings.HasPrefix(lower, "mmproj") {
			vision = true
			continue
		}
		if primary == "" && isGGUFName(name) {
			primary = path
			primaryName = name
		}
	}
	if primary == "" {
		return modelRecord{}, fmt.Errorf("no GGUF weights found")
	}
	info, err := inspectGGUF(primary)
	if err != nil {
		return modelRecord{}, err
	}
	sum := hashes[primaryName]
	if sum == "" {
		sum, err = fileSHA256(primary)
		if err != nil {
			return modelRecord{}, err
		}
	}
	display := info.Name
	if display == "" {
		display = id
	}
	var runtime map[string]any
	if existing, err := readModel(id); err == nil {
		runtime = existing.Runtime
	}
	record := modelRecord{
		ID: id, DisplayName: display, Source: source, Repo: repo, Commit: commit,
		Files: names, SizeBytes: size, SHA256: sum, Architecture: info.Architecture,
		Quantization: info.Quantization, ParameterCount: info.ParameterCount,
		ContextLength: info.ContextLength, EmbeddingLength: info.EmbeddingLength,
		BlockCount: info.BlockCount, EstimatedRAM: estimateRAMForRuntime(size, info, runtime),
		Vision: vision, Embedding: strings.Contains(strings.ToLower(info.Architecture), "bert"),
		Runtime: runtime,
	}
	return record, writeModelAt(directory, record)
}

func promoteStaging(staging, id string) error {
	dest, err := safeModelDir(id)
	if err != nil {
		return err
	}
	if err := rejectSymlink(dest); err != nil {
		return err
	}
	if err := rejectSymlink(staging); err != nil {
		return err
	}
	if _, err := os.Stat(staging); err != nil {
		return err
	}
	if err := os.MkdirAll(stagingRoot(), 0o755); err != nil {
		return err
	}
	var backup string
	if _, err := os.Lstat(dest); err == nil {
		backup = filepath.Join(stagingRoot(), fmt.Sprintf("old-%s-%d", id, time.Now().UnixNano()))
		if err := os.Rename(dest, backup); err != nil {
			return err
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	if err := os.Rename(staging, dest); err != nil {
		if backup != "" {
			_ = os.Rename(backup, dest)
		}
		return err
	}
	if backup != "" {
		_ = os.RemoveAll(backup)
	}
	return nil
}

func cacheHalfBytes(runtime map[string]any, key string) uint64 {
	if runtime == nil {
		return 4
	}
	raw, _ := runtime[key].(string)
	switch raw {
	case "q8_0":
		return 2
	case "q4_0":
		return 1
	default:
		return 4
	}
}

func checkedMulUint64(a, b uint64) (uint64, bool) {
	if a == 0 || b == 0 {
		return 0, true
	}
	if a > math.MaxUint64/b {
		return 0, false
	}
	return a * b, true
}

func estimateRAM(size int64, info ggufInfo) int64 {
	return estimateRAMForRuntime(size, info, nil)
}

func estimateRAMForRuntime(size int64, info ggufInfo, runtime map[string]any) int64 {
	const overhead = int64(256 << 20)
	if size < 0 {
		size = 0
	}
	context := info.ContextLength
	if context == 0 || context > 8192 {
		context = 8192
	}
	if runtime != nil {
		if raw, ok := runtime["ctx"]; ok {
			if n, err := jsonInt(raw, 1, 1<<20); err == nil {
				context = uint64(n)
			}
		}
	}
	layers := info.BlockCount
	if layers == 0 {
		layers = 32
	}
	embed := info.EmbeddingLength
	if embed == 0 {
		embed = 4096
	}
	halfBytes := cacheHalfBytes(runtime, "cache_k") + cacheHalfBytes(runtime, "cache_v")
	kv, ok := checkedMulUint64(layers, context)
	if ok {
		kv, ok = checkedMulUint64(kv, embed)
	}
	if ok {
		kv, ok = checkedMulUint64(kv, halfBytes)
	}
	if !ok {
		return math.MaxInt64
	}
	kv /= 2
	if kv > math.MaxInt64 {
		return math.MaxInt64
	}
	total := int64(kv)
	if size > math.MaxInt64-total {
		return math.MaxInt64
	}
	total += size
	if overhead > math.MaxInt64-total {
		return math.MaxInt64
	}
	return total + overhead
}

func fileSHA256(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

func diskUsed() int64 {
	var used int64
	_ = filepath.Walk(modelsRoot(), func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil || !info.Mode().IsRegular() {
			return nil
		}
		fileSize := info.Size()
		if fileSize > math.MaxInt64-used {
			used = math.MaxInt64
			return nil
		}
		used += fileSize
		return nil
	})
	return used
}

func pendingDir(id string) (string, error) {
	if !modelIDPattern.MatchString(id) {
		return "", fmt.Errorf("invalid model id")
	}
	dir := filepath.Join(stagingRoot(), "pending-"+id)
	if err := underRoot(modelsRoot(), dir); err != nil {
		return "", err
	}
	return dir, nil
}
