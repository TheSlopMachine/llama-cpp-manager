package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"
)

var cacheTypes = map[string]bool{
	"f16": true, "q8_0": true, "q4_0": true,
}

var flashModes = map[string]bool{
	"auto": true, "on": true, "off": true,
}

var reasoningModes = map[string]bool{
	"auto": true, "on": true, "off": true,
}

var reasoningFormats = map[string]bool{
	"auto": true, "deepseek": true, "none": true,
}

var ropeScalingModes = map[string]bool{
	"none": true, "linear": true, "yarn": true,
}

func parseRuntime(raw map[string]any) (map[string]any, error) {
	if raw == nil {
		return map[string]any{}, nil
	}
	out := map[string]any{}
	for key, value := range raw {
		switch key {
		case "ctx":
			n, err := jsonInt(value, 1, 1<<20)
			if err != nil {
				return nil, fmt.Errorf("invalid ctx")
			}
			out[key] = n
		case "ngl":
			parsed, err := parseNGL(value)
			if err != nil {
				return nil, err
			}
			out[key] = parsed
		case "threads":
			n, err := jsonInt(value, 1, 1024)
			if err != nil {
				return nil, fmt.Errorf("invalid threads")
			}
			out[key] = n
		case "threads_batch":
			n, err := jsonInt(value, 0, 1024)
			if err != nil {
				return nil, fmt.Errorf("invalid threads_batch")
			}
			out[key] = n
		case "batch":
			n, err := jsonInt(value, 1, 1<<20)
			if err != nil {
				return nil, fmt.Errorf("invalid batch")
			}
			out[key] = n
		case "ubatch":
			n, err := jsonInt(value, 1, 1<<20)
			if err != nil {
				return nil, fmt.Errorf("invalid ubatch")
			}
			out[key] = n
		case "parallel":
			n, err := jsonInt(value, 1, 256)
			if err != nil {
				return nil, fmt.Errorf("invalid parallel")
			}
			out[key] = n
		case "cache_reuse":
			n, err := jsonInt(value, 0, 1<<20)
			if err != nil {
				return nil, fmt.Errorf("invalid cache_reuse")
			}
			out[key] = n
		case "seed":
			n, err := jsonInt(value, -1, math.MaxInt32)
			if err != nil {
				return nil, fmt.Errorf("invalid seed")
			}
			out[key] = n
		case "reasoning_budget":
			n, err := jsonInt(value, -1, 1<<20)
			if err != nil {
				return nil, fmt.Errorf("invalid reasoning_budget")
			}
			out[key] = n
		case "top_k":
			n, err := jsonInt(value, 0, 500)
			if err != nil {
				return nil, fmt.Errorf("invalid top_k")
			}
			out[key] = n
		case "temperature":
			n, err := jsonFloat(value, 0, 2)
			if err != nil {
				return nil, fmt.Errorf("invalid temperature")
			}
			out[key] = n
		case "top_p":
			n, err := jsonFloat(value, 0, 1)
			if err != nil {
				return nil, fmt.Errorf("invalid top_p")
			}
			out[key] = n
		case "min_p":
			n, err := jsonFloat(value, 0, 1)
			if err != nil {
				return nil, fmt.Errorf("invalid min_p")
			}
			out[key] = n
		case "repeat_penalty":
			n, err := jsonFloat(value, 0.5, 2)
			if err != nil {
				return nil, fmt.Errorf("invalid repeat_penalty")
			}
			out[key] = n
		case "flash":
			text, ok := value.(string)
			if !ok || !flashModes[text] {
				return nil, fmt.Errorf("invalid flash")
			}
			out[key] = text
		case "reasoning":
			text, ok := value.(string)
			if !ok || !reasoningModes[text] {
				return nil, fmt.Errorf("invalid reasoning")
			}
			out[key] = text
		case "reasoning_format":
			text, ok := value.(string)
			if !ok || !reasoningFormats[text] {
				return nil, fmt.Errorf("invalid reasoning_format")
			}
			out[key] = text
		case "rope_scaling":
			text, ok := value.(string)
			if !ok || !ropeScalingModes[text] {
				return nil, fmt.Errorf("invalid rope_scaling")
			}
			out[key] = text
		case "cache_k", "cache_v":
			text, ok := value.(string)
			if !ok || !cacheTypes[text] {
				return nil, fmt.Errorf("invalid %s", key)
			}
			out[key] = text
		case "mmap", "mlock", "kv_offload", "cache_prompt", "context_shift", "jinja":
			flag, ok := value.(bool)
			if !ok {
				return nil, fmt.Errorf("invalid %s", key)
			}
			out[key] = flag
		case "template":
			text, ok := value.(string)
			if !ok || !utf8.ValidString(text) || strings.ContainsRune(text, 0) || len(text) > 64<<10 {
				return nil, fmt.Errorf("invalid template")
			}
			out[key] = text
		default:
			return nil, fmt.Errorf("unknown runtime key %q", key)
		}
	}
	batch, hasBatch := out["batch"].(int)
	ubatch, hasUbatch := out["ubatch"].(int)
	if hasBatch && hasUbatch && ubatch > batch {
		return nil, fmt.Errorf("ubatch cannot exceed batch")
	}
	return out, nil
}

func jsonFloat(value any, min, max float64) (float64, error) {
	var n float64
	switch typed := value.(type) {
	case float64:
		n = typed
	case int:
		n = float64(typed)
	case int64:
		n = float64(typed)
	default:
		return 0, fmt.Errorf("invalid number")
	}
	if math.IsNaN(n) || math.IsInf(n, 0) || n < min || n > max {
		return 0, fmt.Errorf("invalid number")
	}
	if n == 0 {
		n = 0
	}
	return n, nil
}

func parseNGL(value any) (any, error) {
	if text, ok := value.(string); ok {
		if text == "auto" {
			return text, nil
		}
		n, err := strconv.Atoi(text)
		if err != nil || n < 0 || n > 999 {
			return nil, fmt.Errorf("invalid ngl")
		}
		return n, nil
	}
	n, err := jsonInt(value, 0, 999)
	if err != nil {
		return nil, fmt.Errorf("invalid ngl")
	}
	return n, nil
}

func jsonInt(value any, min, max int) (int, error) {
	var n int64
	switch typed := value.(type) {
	case float64:
		if math.IsNaN(typed) || math.IsInf(typed, 0) || typed != math.Trunc(typed) || typed < float64(min) || typed > float64(max) {
			return 0, fmt.Errorf("invalid integer")
		}
		n = int64(typed)
	case int:
		n = int64(typed)
	case int64:
		n = typed
	default:
		return 0, fmt.Errorf("invalid integer")
	}
	if n < int64(min) || n > int64(max) {
		return 0, fmt.Errorf("invalid integer")
	}
	return int(n), nil
}
