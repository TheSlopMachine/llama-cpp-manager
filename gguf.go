package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
)

const (
	ggufMagic                 = "GGUF"
	ggufDefaultAlign          = 32
	maxGGUFKVCount            = 65536
	maxGGUFTensorCount        = 1 << 20
	maxGGUFArrayLen           = 1 << 21
	maxGGUFArrayElementsTotal = 8 << 20
	maxGGUFNesting            = 4
	maxGGUFKeyBytes           = 65535
	maxGGUFStringBytes        = 16 << 20
	maxGGUFKeptStringBytes    = 64 << 10
	maxGGUFTensorName         = 64
	maxGGUFDims               = 4
)

type ggufInfo struct {
	Architecture    string `json:"architecture,omitempty"`
	Quantization    string `json:"quantization,omitempty"`
	Name            string `json:"name,omitempty"`
	ContextLength   uint64 `json:"context_length,omitempty"`
	EmbeddingLength uint64 `json:"embedding_length,omitempty"`
	BlockCount      uint64 `json:"block_count,omitempty"`
	ParameterCount  uint64 `json:"parameter_count,omitempty"`
}

type ggmlTypeSize struct {
	block uint64
	size  uint64
}

var ggmlTypes = map[uint32]ggmlTypeSize{
	0:  {1, 4},     // F32
	1:  {1, 2},     // F16
	2:  {32, 18},   // Q4_0
	3:  {32, 20},   // Q4_1
	6:  {32, 22},   // Q5_0
	7:  {32, 24},   // Q5_1
	8:  {32, 34},   // Q8_0
	9:  {32, 36},   // Q8_1
	10: {256, 84},  // Q2_K
	11: {256, 110}, // Q3_K
	12: {256, 144}, // Q4_K
	13: {256, 176}, // Q5_K
	14: {256, 210}, // Q6_K
	15: {256, 292}, // Q8_K
	16: {256, 66},  // IQ2_XXS
	17: {256, 74},  // IQ2_XS
	18: {256, 98},  // IQ3_XXS
	19: {256, 50},  // IQ1_S
	20: {32, 18},   // IQ4_NL
	21: {256, 110}, // IQ3_S
	22: {256, 82},  // IQ2_S
	23: {256, 136}, // IQ4_XS
	24: {1, 1},     // I8
	25: {1, 2},     // I16
	26: {1, 4},     // I32
	27: {1, 8},     // I64
	28: {1, 8},     // F64
	29: {256, 56},  // IQ1_M
	30: {1, 2},     // BF16
	34: {256, 54},  // TQ1_0
	35: {256, 66},  // TQ2_0
	39: {32, 17},   // MXFP4
	40: {64, 36},   // NVFP4
	41: {128, 18},  // Q1_0
	42: {64, 18},   // Q2_0
	43: {1, 1},     // F8_E4M3
}

type countingReader struct {
	r io.Reader
	n int64
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += int64(n)
	return n, err
}

func inspectGGUF(path string) (ggufInfo, error) {
	file, err := os.Open(path)
	if err != nil {
		return ggufInfo{}, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return ggufInfo{}, err
	}
	return readGGUF(bufio.NewReaderSize(file, 64<<10), info.Size())
}

type ggufReadState struct {
	reader        *countingReader
	fileSize      int64
	arrayElements uint64
}

func (state *ggufReadState) remaining() (uint64, error) {
	rem := state.fileSize - state.reader.n
	if rem < 0 {
		return 0, fmt.Errorf("GGUF file is truncated")
	}
	return uint64(rem), nil
}

func keepGGUFKey(key string) bool {
	switch key {
	case "general.architecture", "general.name", "general.file_type",
		"general.alignment", "general.parameter_count":
		return true
	}
	return strings.HasSuffix(key, ".context_length") ||
		strings.HasSuffix(key, ".embedding_length") ||
		strings.HasSuffix(key, ".block_count")
}

func readGGUF(reader io.Reader, fileSize int64) (ggufInfo, error) {
	if fileSize < 0 {
		return ggufInfo{}, fmt.Errorf("invalid GGUF file size")
	}
	counted := &countingReader{r: reader}
	state := &ggufReadState{reader: counted, fileSize: fileSize}
	header := make([]byte, 24)
	if _, err := io.ReadFull(counted, header); err != nil {
		return ggufInfo{}, fmt.Errorf("read GGUF header: %w", err)
	}
	if string(header[:4]) != ggufMagic {
		return ggufInfo{}, fmt.Errorf("file is not a GGUF model")
	}
	version := binary.LittleEndian.Uint32(header[4:8])
	if version != 2 && version != 3 {
		return ggufInfo{}, fmt.Errorf("unsupported GGUF version %d", version)
	}
	tensorCount := binary.LittleEndian.Uint64(header[8:16])
	kvCount := binary.LittleEndian.Uint64(header[16:24])
	if tensorCount > maxGGUFTensorCount {
		return ggufInfo{}, fmt.Errorf("GGUF tensor count is too large")
	}
	if kvCount > maxGGUFKVCount {
		return ggufInfo{}, fmt.Errorf("GGUF metadata count is too large")
	}
	remaining, err := state.remaining()
	if err != nil {
		return ggufInfo{}, err
	}
	if kvCount > remaining/12 {
		return ggufInfo{}, fmt.Errorf("GGUF file is truncated")
	}
	values := map[string]any{}
	alignment := uint64(ggufDefaultAlign)
	for i := uint64(0); i < kvCount; i++ {
		key, err := readGGUFString(state, maxGGUFKeyBytes, true)
		if err != nil {
			return ggufInfo{}, err
		}
		keep := keepGGUFKey(key)
		value, err := readGGUFValue(state, 0, keep)
		if err != nil {
			return ggufInfo{}, err
		}
		if keep {
			values[key] = value
		}
		if key == "general.alignment" {
			if align := uintValue(value); align > 0 {
				alignment = align
			}
		}
	}
	if alignment < 8 || alignment > 1<<16 || alignment&(alignment-1) != 0 {
		return ggufInfo{}, fmt.Errorf("invalid GGUF alignment")
	}
	remaining, err = state.remaining()
	if err != nil {
		return ggufInfo{}, err
	}
	if tensorCount > remaining/32 {
		return ggufInfo{}, fmt.Errorf("GGUF file is truncated")
	}
	var payloadEnd uint64
	var dims [maxGGUFDims]uint64
	for i := uint64(0); i < tensorCount; i++ {
		name, err := readGGUFString(state, maxGGUFTensorName, true)
		if err != nil {
			return ggufInfo{}, err
		}
		if name == "" {
			return ggufInfo{}, fmt.Errorf("GGUF tensor name is empty")
		}
		var nDims uint32
		if err := binary.Read(counted, binary.LittleEndian, &nDims); err != nil {
			return ggufInfo{}, err
		}
		if nDims == 0 || nDims > maxGGUFDims {
			return ggufInfo{}, fmt.Errorf("invalid GGUF tensor dimensions")
		}
		elements := uint64(1)
		for d := uint32(0); d < nDims; d++ {
			if err := binary.Read(counted, binary.LittleEndian, &dims[d]); err != nil {
				return ggufInfo{}, err
			}
			if dims[d] == 0 {
				return ggufInfo{}, fmt.Errorf("invalid GGUF tensor shape")
			}
			if elements > math.MaxUint64/dims[d] {
				return ggufInfo{}, fmt.Errorf("GGUF tensor shape overflow")
			}
			elements *= dims[d]
		}
		var typ uint32
		if err := binary.Read(counted, binary.LittleEndian, &typ); err != nil {
			return ggufInfo{}, err
		}
		info, ok := ggmlTypes[typ]
		if !ok || info.block == 0 {
			return ggufInfo{}, fmt.Errorf("unsupported GGUF tensor type %d", typ)
		}
		if dims[0]%info.block != 0 {
			return ggufInfo{}, fmt.Errorf("GGUF tensor row is not a multiple of the type block size")
		}
		var offset uint64
		if err := binary.Read(counted, binary.LittleEndian, &offset); err != nil {
			return ggufInfo{}, err
		}
		if offset%alignment != 0 {
			return ggufInfo{}, fmt.Errorf("GGUF tensor offset is not aligned")
		}
		nbytes, err := tensorBytes(elements, info)
		if err != nil {
			return ggufInfo{}, err
		}
		if offset > math.MaxUint64-nbytes {
			return ggufInfo{}, fmt.Errorf("GGUF tensor payload overflow")
		}
		end := offset + nbytes
		if end > payloadEnd {
			payloadEnd = end
		}
	}
	if fileSize < counted.n {
		return ggufInfo{}, fmt.Errorf("GGUF file is truncated")
	}
	dataStart := uint64(counted.n)
	if tensorCount > 0 {
		if pad := dataStart % alignment; pad != 0 {
			add := alignment - pad
			if dataStart > math.MaxUint64-add {
				return ggufInfo{}, fmt.Errorf("GGUF file is truncated")
			}
			dataStart += add
		}
		if dataStart > uint64(fileSize) {
			return ggufInfo{}, fmt.Errorf("GGUF file is truncated")
		}
		if payloadEnd > uint64(fileSize)-dataStart {
			return ggufInfo{}, fmt.Errorf("GGUF tensor payload exceeds file size")
		}
	}
	info := ggufInfo{
		Architecture: stringValue(values["general.architecture"]),
		Name:         stringValue(values["general.name"]),
		Quantization: quantizationName(values["general.file_type"]),
	}
	if info.Architecture != "" {
		prefix := info.Architecture + "."
		info.ContextLength = uintValue(values[prefix+"context_length"])
		info.EmbeddingLength = uintValue(values[prefix+"embedding_length"])
		info.BlockCount = uintValue(values[prefix+"block_count"])
	}
	info.ParameterCount = uintValue(values["general.parameter_count"])
	return info, nil
}

func tensorBytes(elements uint64, info ggmlTypeSize) (uint64, error) {
	if elements%info.block != 0 {
		return 0, fmt.Errorf("GGUF tensor size is not a multiple of the type block size")
	}
	blocks := elements / info.block
	if info.size > 0 && blocks > math.MaxUint64/info.size {
		return 0, fmt.Errorf("GGUF tensor payload overflow")
	}
	return blocks * info.size, nil
}

func readGGUFString(state *ggufReadState, max uint64, keep bool) (string, error) {
	var length uint64
	if err := binary.Read(state.reader, binary.LittleEndian, &length); err != nil {
		return "", err
	}
	if length > max {
		return "", fmt.Errorf("GGUF string is too long")
	}
	remaining, err := state.remaining()
	if err != nil {
		return "", err
	}
	if length > remaining {
		return "", fmt.Errorf("GGUF file is truncated")
	}
	if !keep || length > maxGGUFKeptStringBytes {
		if _, err := io.CopyN(io.Discard, state.reader, int64(length)); err != nil {
			return "", err
		}
		return "", nil
	}
	buffer := make([]byte, length)
	if _, err := io.ReadFull(state.reader, buffer); err != nil {
		return "", err
	}
	return string(buffer), nil
}

func scalarGGUFSize(kind uint32) (uint64, bool) {
	switch kind {
	case 0, 1, 7:
		return 1, true
	case 2, 3:
		return 2, true
	case 4, 5, 6:
		return 4, true
	case 10, 11, 12:
		return 8, true
	default:
		return 0, false
	}
}

func readGGUFValue(state *ggufReadState, depth int, keep bool) (any, error) {
	var kind uint32
	if err := binary.Read(state.reader, binary.LittleEndian, &kind); err != nil {
		return nil, err
	}
	return readGGUFTyped(state, kind, depth, keep)
}

func readGGUFTyped(state *ggufReadState, kind uint32, depth int, keep bool) (any, error) {
	if depth > maxGGUFNesting {
		return nil, fmt.Errorf("GGUF array nesting is too deep")
	}
	reader := state.reader
	switch kind {
	case 0:
		var value uint8
		return value, binary.Read(reader, binary.LittleEndian, &value)
	case 1:
		var value int8
		return value, binary.Read(reader, binary.LittleEndian, &value)
	case 2:
		var value uint16
		return value, binary.Read(reader, binary.LittleEndian, &value)
	case 3:
		var value int16
		return value, binary.Read(reader, binary.LittleEndian, &value)
	case 4:
		var value uint32
		return value, binary.Read(reader, binary.LittleEndian, &value)
	case 5:
		var value int32
		return value, binary.Read(reader, binary.LittleEndian, &value)
	case 6:
		var value float32
		return value, binary.Read(reader, binary.LittleEndian, &value)
	case 7:
		var value uint8
		err := binary.Read(reader, binary.LittleEndian, &value)
		return value != 0, err
	case 8:
		return readGGUFString(state, maxGGUFStringBytes, keep)
	case 9:
		var item uint32
		if err := binary.Read(reader, binary.LittleEndian, &item); err != nil {
			return nil, err
		}
		var count uint64
		if err := binary.Read(reader, binary.LittleEndian, &count); err != nil {
			return nil, err
		}
		if count > maxGGUFArrayLen {
			return nil, fmt.Errorf("GGUF array is too long")
		}
		if count > maxGGUFArrayElementsTotal-state.arrayElements {
			return nil, fmt.Errorf("GGUF array element count is too large")
		}
		state.arrayElements += count
		remaining, err := state.remaining()
		if err != nil {
			return nil, err
		}
		if size, ok := scalarGGUFSize(item); ok {
			if count > remaining/size {
				return nil, fmt.Errorf("GGUF file is truncated")
			}
			if _, err := io.CopyN(io.Discard, reader, int64(count*size)); err != nil {
				return nil, err
			}
			return nil, nil
		}
		if item == 8 && count > remaining/8 {
			return nil, fmt.Errorf("GGUF file is truncated")
		}
		if item == 9 && count > remaining/12 {
			return nil, fmt.Errorf("GGUF file is truncated")
		}
		for i := uint64(0); i < count; i++ {
			if _, err := readGGUFTyped(state, item, depth+1, false); err != nil {
				return nil, err
			}
		}
		return nil, nil
	case 10:
		var value uint64
		return value, binary.Read(reader, binary.LittleEndian, &value)
	case 11:
		var value int64
		return value, binary.Read(reader, binary.LittleEndian, &value)
	case 12:
		var value float64
		return value, binary.Read(reader, binary.LittleEndian, &value)
	default:
		return nil, fmt.Errorf("unknown GGUF value type %d", kind)
	}
}

func stringValue(value any) string {
	text, _ := value.(string)
	return text
}

func uintValue(value any) uint64 {
	switch typed := value.(type) {
	case uint8:
		return uint64(typed)
	case uint16:
		return uint64(typed)
	case uint32:
		return uint64(typed)
	case uint64:
		return typed
	case int8:
		if typed > 0 {
			return uint64(typed)
		}
	case int16:
		if typed > 0 {
			return uint64(typed)
		}
	case int32:
		if typed > 0 {
			return uint64(typed)
		}
	case int64:
		if typed > 0 {
			return uint64(typed)
		}
	}
	return 0
}

func quantizationName(value any) string {
	code := uintValue(value)
	names := map[uint64]string{
		0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
		10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
		16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
	}
	if name, ok := names[code]; ok {
		return name
	}
	if code == 0 && value == nil {
		return ""
	}
	return fmt.Sprintf("%d", code)
}

func isGGUFName(name string) bool {
	return strings.HasSuffix(strings.ToLower(name), ".gguf")
}
