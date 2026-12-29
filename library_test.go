package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func withModelsDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("MODELS_DIR", dir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestSafeModelDirRejectsTraversal(t *testing.T) {
	withModelsDir(t)
	for _, id := range []string{"../etc", "..", "foo/bar", `foo\bar`, "Foo", "", ".hidden"} {
		if _, err := safeModelDir(id); err == nil {
			t.Fatalf("expected %q to be rejected", id)
		}
	}
	if _, err := safeModelDir("tiny-model"); err != nil {
		t.Fatalf("valid id: %v", err)
	}
}

func TestListModelsFailsOnUnreadableJSON(t *testing.T) {
	root := withModelsDir(t)
	dir := filepath.Join(root, "broken")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.json"), []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := listModels(); err == nil {
		t.Fatal("expected unreadable model.json to fail listing")
	}
}

func TestShardSetsMustBeComplete(t *testing.T) {
	if err := checkShardSets([]string{"model-00001-of-00002.gguf"}); err == nil {
		t.Fatal("expected incomplete shard set to fail")
	}
	if err := checkShardSets([]string{"model-00001-of-00002.gguf", "model-00002-of-00002.gguf"}); err != nil {
		t.Fatalf("complete set: %v", err)
	}
	if got := normalizeModelID("model-00001-of-00002", "model-00001-of-00002.gguf"); got != "model" {
		t.Fatalf("grouped id = %q", got)
	}
}

func TestFilenameFromURLDropsQuery(t *testing.T) {
	name, err := filenameFromURL("https://huggingface.co/org/repo/resolve/abc/model.gguf?download=true")
	if err != nil {
		t.Fatal(err)
	}
	if name != "model.gguf" {
		t.Fatalf("name = %q", name)
	}
}

func TestPromoteStagingKeepsExistingOnFailure(t *testing.T) {
	root := withModelsDir(t)
	id := "keep-me"
	dest := filepath.Join(root, id)
	if err := os.MkdirAll(dest, 0o755); err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(dest, "model.json")
	if err := os.WriteFile(marker, []byte(`{"id":"keep-me"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	missing := filepath.Join(stagingRoot(), "missing-job")
	if err := promoteStaging(missing, id); err == nil {
		t.Fatal("expected promote of missing staging to fail")
	}
	if _, err := os.Stat(marker); err != nil {
		t.Fatalf("existing model was removed: %v", err)
	}
}

func TestSlugIDTrimsUnderscore(t *testing.T) {
	got := slugID("_private_model.gguf")
	if !modelIDPattern.MatchString(got) {
		t.Fatalf("slugID returned invalid model id %q", got)
	}
	if got != "private_model" {
		t.Fatalf("slugID = %q, want private_model", got)
	}
}

func TestEstimateRAMOverflowAndRuntimeCacheTypes(t *testing.T) {
	huge := estimateRAM(1024, ggufInfo{
		ContextLength:   8192,
		BlockCount:      math.MaxUint64,
		EmbeddingLength: math.MaxUint64,
	})
	if huge != math.MaxInt64 {
		t.Fatalf("overflow estimate = %d, want MaxInt64", huge)
	}
	baseInfo := ggufInfo{ContextLength: 4096, BlockCount: 16, EmbeddingLength: 1024}
	f16 := estimateRAMForRuntime(0, baseInfo, map[string]any{"cache_k": "f16", "cache_v": "f16"})
	q8 := estimateRAMForRuntime(0, baseInfo, map[string]any{"cache_k": "q8_0", "cache_v": "q8_0"})
	q4 := estimateRAMForRuntime(0, baseInfo, map[string]any{"cache_k": "q4_0", "cache_v": "q4_0"})
	const overhead = int64(256 << 20)
	if (f16-overhead) != 2*(q8-overhead) || (q8-overhead) != 2*(q4-overhead) {
		t.Fatalf("unexpected KV scaling: f16=%d q8=%d q4=%d", f16, q8, q4)
	}
}

func TestFinalizeDirSortsShardsAndIgnoresNonGGUFMMProj(t *testing.T) {
	root := withModelsDir(t)
	dir := filepath.Join(root, "sharded")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	shard1 := filepath.Join(dir, "m-00001-of-00002.gguf")
	shard2 := filepath.Join(dir, "m-00002-of-00002.gguf")
	notes := filepath.Join(dir, "mmproj-notes.txt")
	writeGGUFFile(t, shard1)
	writeGGUFFile(t, shard2)
	if err := os.WriteFile(notes, []byte("notes"), 0o644); err != nil {
		t.Fatal(err)
	}
	record, err := finalizeDir(dir, "m", "upload", "", "", []string{
		"mmproj-notes.txt", "m-00002-of-00002.gguf", "m-00001-of-00002.gguf",
	})
	if err != nil {
		t.Fatal(err)
	}
	if record.Vision {
		t.Fatal("non-GGUF mmproj file set vision=true")
	}
	if record.Files[0] != "m-00001-of-00002.gguf" {
		t.Fatalf("files = %v", record.Files)
	}
}

func TestRejectSymlinkOnModelFiles(t *testing.T) {
	root := withModelsDir(t)
	target := filepath.Join(t.TempDir(), "outside.json")
	if err := os.WriteFile(target, []byte(`{"id":"sym"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, "sym")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "model.json")
	if err := os.Symlink(target, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if _, err := readModel("sym"); err == nil {
		t.Fatal("expected symlink model.json to be rejected")
	}
	if err := writeModelAt(dir, modelRecord{ID: "sym"}); err == nil {
		t.Fatal("expected write through symlink model.json to be rejected")
	}
}
