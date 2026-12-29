package main

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

func TestReadGGUFRejectsOtherFiles(t *testing.T) {
	if _, err := readGGUF(bytes.NewReader([]byte("not-gguf")), 8); err == nil {
		t.Fatal("expected non-GGUF data to fail")
	}
}

func TestReadGGUFMetadata(t *testing.T) {
	raw := metadataGGUF()
	info, err := readGGUF(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if info.Architecture != "llama" || info.ContextLength != 4096 {
		t.Fatalf("info = %+v", info)
	}
}

func TestReadGGUFRejectsBadVersion(t *testing.T) {
	buffer := bytes.NewBuffer(nil)
	buffer.WriteString("GGUF")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(1))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(0))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(0))
	if _, err := readGGUF(bytes.NewReader(buffer.Bytes()), int64(buffer.Len())); err == nil {
		t.Fatal("expected version 1 to fail")
	}
}

func TestReadGGUFRejectsHostileKVCount(t *testing.T) {
	buffer := bytes.NewBuffer(nil)
	buffer.WriteString("GGUF")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(3))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(0))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(1<<63))
	if _, err := readGGUF(bytes.NewReader(buffer.Bytes()), int64(buffer.Len())); err == nil {
		t.Fatal("expected hostile KV count to fail")
	}
}

func TestReadGGUFRejectsTruncatedPayload(t *testing.T) {
	raw := tensorGGUF(true)
	if _, err := readGGUF(bytes.NewReader(raw), int64(len(raw))); err != nil {
		t.Fatalf("complete file: %v", err)
	}
	truncated := raw[:len(raw)-4]
	if _, err := readGGUF(bytes.NewReader(truncated), int64(len(truncated))); err == nil {
		t.Fatal("expected truncated payload to fail")
	}
}

func TestInspectSampleGGUF(t *testing.T) {
	path := filepath.Join(".tmp", "stories260K.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skip("sample GGUF is not present")
	}
	if _, err := inspectGGUF(path); err != nil {
		t.Fatalf("sample inspect: %v", err)
	}
}

func TestReadGGUFRejectsOversizedStringOnSmallFile(t *testing.T) {
	buffer := bytes.NewBuffer(nil)
	buffer.WriteString("GGUF")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(3))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(0))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(1))
	writeString(buffer, "general.name")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(8))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(16<<20))
	if _, err := readGGUF(bytes.NewReader(buffer.Bytes()), int64(buffer.Len())); err == nil {
		t.Fatal("expected truncated oversized string to fail")
	}
}

func TestReadGGUFSkipsUnknownStringAndScalarArray(t *testing.T) {
	buffer := bytes.NewBuffer(nil)
	buffer.WriteString("GGUF")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(2))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(0))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(4))
	writeString(buffer, "llama.context_length")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(4))
	_ = binary.Write(buffer, binary.LittleEndian, uint32(2048))
	writeString(buffer, "tokenizer.chat_template")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(8))
	writeString(buffer, "very long template that should be discarded")
	writeString(buffer, "tokenizer.ggml.scores")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(9))
	_ = binary.Write(buffer, binary.LittleEndian, uint32(6))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(3))
	_ = binary.Write(buffer, binary.LittleEndian, float32(1))
	_ = binary.Write(buffer, binary.LittleEndian, float32(2))
	_ = binary.Write(buffer, binary.LittleEndian, float32(3))
	writeString(buffer, "general.architecture")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(8))
	writeString(buffer, "llama")

	info, err := readGGUF(bytes.NewReader(buffer.Bytes()), int64(buffer.Len()))
	if err != nil {
		t.Fatalf("readGGUF v2: %v", err)
	}
	if info.Architecture != "llama" || info.ContextLength != 2048 {
		t.Fatalf("info = %+v", info)
	}
}

func TestReadGGUFRejectsInvalidAlignmentAndTruncatedArray(t *testing.T) {
	badAlign := bytes.NewBuffer(nil)
	badAlign.WriteString("GGUF")
	_ = binary.Write(badAlign, binary.LittleEndian, uint32(3))
	_ = binary.Write(badAlign, binary.LittleEndian, uint64(0))
	_ = binary.Write(badAlign, binary.LittleEndian, uint64(1))
	writeString(badAlign, "general.alignment")
	_ = binary.Write(badAlign, binary.LittleEndian, uint32(4))
	_ = binary.Write(badAlign, binary.LittleEndian, uint32(12))
	if _, err := readGGUF(bytes.NewReader(badAlign.Bytes()), int64(badAlign.Len())); err == nil {
		t.Fatal("expected non-power-of-two alignment to fail")
	}

	truncArr := bytes.NewBuffer(nil)
	truncArr.WriteString("GGUF")
	_ = binary.Write(truncArr, binary.LittleEndian, uint32(3))
	_ = binary.Write(truncArr, binary.LittleEndian, uint64(0))
	_ = binary.Write(truncArr, binary.LittleEndian, uint64(1))
	writeString(truncArr, "tokenizer.ggml.scores")
	_ = binary.Write(truncArr, binary.LittleEndian, uint32(9))
	_ = binary.Write(truncArr, binary.LittleEndian, uint32(6))
	_ = binary.Write(truncArr, binary.LittleEndian, uint64(100))
	if _, err := readGGUF(bytes.NewReader(truncArr.Bytes()), int64(truncArr.Len())); err == nil {
		t.Fatal("expected truncated scalar array to fail")
	}
}

func metadataGGUF() []byte {
	buffer := bytes.NewBuffer(nil)
	buffer.WriteString("GGUF")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(3))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(0))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(2))
	writeString(buffer, "general.architecture")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(8))
	writeString(buffer, "llama")
	writeString(buffer, "llama.context_length")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(4))
	_ = binary.Write(buffer, binary.LittleEndian, uint32(4096))
	return buffer.Bytes()
}

func tensorGGUF(withPayload bool) []byte {
	buffer := bytes.NewBuffer(nil)
	buffer.WriteString("GGUF")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(3))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(1))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(1))
	writeString(buffer, "general.architecture")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(8))
	writeString(buffer, "llama")
	writeString(buffer, "weight")
	_ = binary.Write(buffer, binary.LittleEndian, uint32(1))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(1))
	_ = binary.Write(buffer, binary.LittleEndian, uint32(0))
	_ = binary.Write(buffer, binary.LittleEndian, uint64(0))
	for buffer.Len()%32 != 0 {
		buffer.WriteByte(0)
	}
	if withPayload {
		_ = binary.Write(buffer, binary.LittleEndian, float32(1))
	}
	return buffer.Bytes()
}

func writeGGUFFile(t *testing.T, path string) {
	t.Helper()
	if err := os.WriteFile(path, tensorGGUF(true), 0o644); err != nil {
		t.Fatal(err)
	}
}

func writeString(buffer *bytes.Buffer, value string) {
	_ = binary.Write(buffer, binary.LittleEndian, uint64(len(value)))
	buffer.WriteString(value)
}
