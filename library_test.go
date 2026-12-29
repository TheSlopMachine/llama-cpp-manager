package main

import (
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
