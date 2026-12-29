package main

import (
	"math"
	"strings"
	"testing"
)

func TestParseRuntimeAllNewKeysValid(t *testing.T) {
	input := map[string]any{
		"ctx":              float64(4096),
		"ngl":              "auto",
		"threads":          float64(4),
		"threads_batch":    float64(2),
		"batch":            float64(1024),
		"ubatch":           float64(512),
		"parallel":         float64(2),
		"flash":            "on",
		"cache_k":          "q8_0",
		"cache_v":          "q4_0",
		"mmap":             true,
		"mlock":            true,
		"kv_offload":       false,
		"cache_prompt":     true,
		"cache_reuse":      float64(256),
		"context_shift":    false,
		"jinja":            true,
		"reasoning":        "on",
		"reasoning_format": "deepseek",
		"reasoning_budget": float64(-1),
		"rope_scaling":     "yarn",
		"seed":             float64(-1),
		"temperature":      float64(0.7),
		"top_p":            float64(0.9),
		"top_k":            float64(40),
		"min_p":            float64(0.05),
		"repeat_penalty":   float64(1.1),
		"template":         "{{- if true }}hi{{- endif }}",
	}
	got, err := parseRuntime(input)
	if err != nil {
		t.Fatalf("parseRuntime: %v", err)
	}
	if len(got) != len(input) {
		t.Fatalf("got %d keys, want %d", len(got), len(input))
	}
	if got["threads_batch"] != 2 || got["mlock"] != true || got["kv_offload"] != false ||
		got["reasoning_format"] != "deepseek" || got["rope_scaling"] != "yarn" ||
		got["seed"] != -1 || got["repeat_penalty"] != 1.1 {
		t.Fatalf("unexpected parsed values: %+v", got)
	}
}

func TestParseRuntimeNilReturnsEmpty(t *testing.T) {
	got, err := parseRuntime(nil)
	if err != nil {
		t.Fatalf("parseRuntime(nil): %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("got %+v, want empty map", got)
	}
}

func TestParseRuntimeRejectsInvalidValues(t *testing.T) {
	cases := []struct {
		name  string
		input map[string]any
	}{
		{"unknown key", map[string]any{"argv": "--bad"}},
		{"ctx zero", map[string]any{"ctx": float64(0)}},
		{"ctx fraction", map[string]any{"ctx": float64(128.5)}},
		{"ctx nan", map[string]any{"ctx": math.NaN()}},
		{"ctx inf", map[string]any{"ctx": math.Inf(1)}},
		{"ngl out of range", map[string]any{"ngl": "1000"}},
		{"ngl bad string", map[string]any{"ngl": "gpu"}},
		{"threads_batch negative", map[string]any{"threads_batch": float64(-1)}},
		{"threads_batch high", map[string]any{"threads_batch": float64(1025)}},
		{"ubatch exceeds batch", map[string]any{"batch": float64(256), "ubatch": float64(512)}},
		{"cache_reuse negative", map[string]any{"cache_reuse": float64(-1)}},
		{"seed too low", map[string]any{"seed": float64(-2)}},
		{"seed too high", map[string]any{"seed": float64(math.MaxInt32) + 1}},
		{"reasoning invalid", map[string]any{"reasoning": "maybe"}},
		{"reasoning_format invalid", map[string]any{"reasoning_format": "xml"}},
		{"reasoning_budget too low", map[string]any{"reasoning_budget": float64(-2)}},
		{"rope_scaling invalid", map[string]any{"rope_scaling": "ntk"}},
		{"temperature nan", map[string]any{"temperature": math.NaN()}},
		{"temperature inf", map[string]any{"temperature": math.Inf(-1)}},
		{"temperature high", map[string]any{"temperature": float64(2.1)}},
		{"top_p negative", map[string]any{"top_p": float64(-0.01)}},
		{"top_k high", map[string]any{"top_k": float64(501)}},
		{"min_p high", map[string]any{"min_p": float64(1.01)}},
		{"repeat_penalty low", map[string]any{"repeat_penalty": float64(0.4)}},
		{"repeat_penalty wrong type", map[string]any{"repeat_penalty": "1.0"}},
		{"mlock string", map[string]any{"mlock": "true"}},
		{"kv_offload int", map[string]any{"kv_offload": 1}},
		{"cache_prompt nil", map[string]any{"cache_prompt": nil}},
		{"context_shift string", map[string]any{"context_shift": "false"}},
		{"jinja int", map[string]any{"jinja": 0}},
		{"template nul", map[string]any{"template": "ok\x00bad"}},
		{"template invalid utf8", map[string]any{"template": string([]byte{0xff, 0xfe})}},
		{"template too long", map[string]any{"template": strings.Repeat("a", (64<<10)+1)}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := parseRuntime(tc.input); err == nil {
				t.Fatalf("expected error for %s: %+v", tc.name, tc.input)
			}
		})
	}
}

func TestParseRuntimeNormalizesNegZeroAndNGLString(t *testing.T) {
	got, err := parseRuntime(map[string]any{
		"temperature": math.Copysign(0, -1),
		"ngl":         "32",
		"seed":        float64(math.MaxInt32),
	})
	if err != nil {
		t.Fatalf("parseRuntime: %v", err)
	}
	temp := got["temperature"].(float64)
	if math.Signbit(temp) {
		t.Fatal("expected -0.0 to be normalized to +0.0")
	}
	if got["ngl"] != 32 {
		t.Fatalf("ngl = %#v, want 32", got["ngl"])
	}
	if got["seed"] != math.MaxInt32 {
		t.Fatalf("seed = %#v, want %d", got["seed"], math.MaxInt32)
	}
}
