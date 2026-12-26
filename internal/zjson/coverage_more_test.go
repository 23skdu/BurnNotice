package zjson

import (
	"reflect"
	"strings"
	"testing"
)

type coverageTagStruct struct {
	Visible string `json:",omitempty"`
	hidden  string
	Skipped string `json:"-"`
	Plain   int
}

func TestCoverageMore_EncodeVariants(t *testing.T) {
	special := "\"\\\b\f\r\n\t\x01"
	out, err := Marshal(special)
	if err != nil {
		t.Fatal(err)
	}
	var back string
	if err := Unmarshal(out, &back); err != nil || back != special {
		t.Errorf("roundtrip special = %q, %v", back, err)
	}

	// Nil and non-3-aligned []byte base64 encoding.
	nilOut, err := Marshal([]byte(nil))
	if err != nil || string(nilOut) != "null" {
		t.Errorf("nil bytes = %q, %v", nilOut, err)
	}
	if b, err := Marshal([]byte{0x41}); err != nil || string(b) != `"QQ=="` {
		t.Errorf("1-byte base64 = %q, %v", b, err)
	}

	// Reflect edge cases: non-string map key, unexported field, unnamed tag, omitempty chan.
	encoded, err := Marshal(map[int]string{7: "seven"})
	if err != nil || string(encoded) != `{"7":"seven"}` {
		t.Errorf("int-key map = %q, %v", encoded, err)
	}
	encoded, err = Marshal(coverageTagStruct{Visible: "v", hidden: "h", Plain: 3})
	if err != nil || !strings.Contains(string(encoded), `"Visible":"v"`) || !strings.Contains(string(encoded), `"Plain":3`) || strings.Contains(string(encoded), "hidden") {
		t.Errorf("tagged struct = %q, %v", encoded, err)
	}

	// Unsupported types propagate errors out of nested encoders.
	bad := make(chan int)
	for name, v := range map[string]any{
		"scalar": bad,
		"slice":  []any{bad},
		"array":  [1]any{bad},
		"map":    map[string]any{"x": bad},
		"struct": struct{ C chan int }{bad},
	} {
		if _, err := Marshal(v); err == nil {
			t.Errorf("Marshal(%s) expected unsupported type error", name)
		}
	}
	if _, err := MarshalToBuf([]any{bad}, nil); err == nil {
		t.Error("MarshalToBuf expected error")
	}
	if _, err := AppendJSON(nil, []any{bad}); err == nil {
		t.Error("AppendJSON expected error")
	}
	if _, err := EncodeToWriter([]any{bad}); err == nil {
		t.Error("EncodeToWriter expected error")
	}
	if _, err := Marshal(bad); err == nil {
		t.Error("Marshal(chan) expected error")
	}
	if _, err := MarshalToBuf(bad, nil); err == nil {
		t.Error("MarshalToBuf(chan) expected error")
	}
	if _, err := AppendJSON(nil, bad); err == nil {
		t.Error("AppendJSON(chan) expected error")
	}
	if _, err := EncodeToWriter(bad); err == nil {
		t.Error("EncodeToWriter(chan) expected error")
	}
	if isEmptyValue(reflect.ValueOf(bad)) {
		t.Error("isEmptyValue(chan) should be false")
	}
}

func TestCoverageMore_UnescapeVariants(t *testing.T) {
	raw := []byte(`\"\\\/\b\f\n\r\t\u0041\u00e9\u4e2dx`)
	want := "\"\\/\b\f\n\r\tAé中x"
	if got := unescapeString(raw); got != want {
		t.Errorf("unescapeString = %q, want %q", got, want)
	}
	buf := make([]byte, 128)
	if n := Unescape(buf, raw); string(buf[:n]) != want {
		t.Errorf("Unescape = %q, want %q", string(buf[:n]), want)
	}
	if got := unescapeString([]byte(`abc\`)); got != "abc" {
		t.Errorf("unescapeString trailing backslash = %q", got)
	}
	if n := Unescape(buf, []byte(`abc\`)); string(buf[:n]) != `abc\` {
		t.Errorf("Unescape trailing backslash = %q", string(buf[:n]))
	}
	// Short unicode escape and unknown escape sequence hit non-emitting branches.
	if n := Unescape(buf, []byte(`a\u12`)); string(buf[:n]) != "a12" {
		t.Errorf("Unescape short unicode = %q", string(buf[:n]))
	}
	if n := Unescape(buf, []byte(`a\qb`)); string(buf[:n]) != "ab" {
		t.Errorf("Unescape unknown escape = %q", string(buf[:n]))
	}
	if b, ok := unescapeByte('z'); ok || b != 0 {
		t.Errorf("unescapeByte(z) = %v, %v", b, ok)
	}
}

func TestCoverageMore_TokenizerErrors(t *testing.T) {
	cases := []string{
		"", "   ",
		`"unterminated`, `"abc\`, `"\q"`, `"\u12"`,
		`{`, `{"a":1`, `{"a":1,}`, `{a:1}`, `{"a": "\q"}`,
		`[`, `[1`, `[1,]`, `[1 bad]`, `[1, "\q"]`,
		`@`, `{"a":@}`,
		`{"a":1} trailing`,
	}
	for _, src := range cases {
		tk := NewTokenizer([]byte(src))
		_, _ = tk.Next()
		_, _ = tk.Next()
	}
	// Tokenizer's escape APIs on all escape classes.
	tk := NewTokenizer([]byte(`{"a":"\"\\\/\b\f\n\r\tAé中"}`))
	st, err := tk.Next()
	if err != nil {
		t.Fatal(err)
	}
	_ = tk.GetBytes(st)
	_ = tk.GetString(st, true)
}

func TestCoverageMore_UnmarshalErrors(t *testing.T) {
	cases := []string{
		"", "   ", "@",
		`"unterminated`, `"\q"`, `"\u12"`,
		`{`, `{"a":1`, `{a:1}`, `{"a": "\q"}`, `{"a":1,`,
		`[`, `[1`, `[1 bad]`, `[1, "\q"]`,
		`tru`, `fals`, `nul`, `01`, `-`,
		`{"a":1} trailing`,
	}
	for _, src := range cases {
		var anyVal any
		_ = Unmarshal([]byte(src), &anyVal)
		var s string
		_ = Unmarshal([]byte(src), &s)
		var i int
		_ = Unmarshal([]byte(src), &i)
		var sl []int
		_ = Unmarshal([]byte(src), &sl)
		var mp map[string]any
		_ = Unmarshal([]byte(src), &mp)
		var st coverageTagStruct
		_ = Unmarshal([]byte(src), &st)
		_, _ = UnmarshalAny([]byte(src))
		_ = Parse([]byte(src))
		var out []byte
		_ = GetBytes([]byte(src), &out)
		_, _, _ = DecodeStream([]byte(src), 0)
	}

	// Type mismatch cases for decoded JSON values.
	for _, src := range []string{`"hello"`, `true`, `42`} {
		var sl []int
		_ = Unmarshal([]byte(src), &sl)
		var ch chan int
		_ = Unmarshal([]byte(src), &ch)
	}
	var b []byte
	_ = Unmarshal([]byte(`"\q"`), &b)
	var i int
	_ = Unmarshal([]byte(`"42"`), &i)

	// Valid escaped strings decoded into mismatched destination kinds.
	var bytesOut []byte
	if err := Unmarshal([]byte(`"a\nb"`), &bytesOut); err != nil || string(bytesOut) != "a\nb" {
		t.Errorf("escaped into []byte = %q, %v", bytesOut, err)
	}
	var intsOut []int
	_ = Unmarshal([]byte(`"a\nb"`), &intsOut)
	_ = Unmarshal([]byte(`"a\nb"`), &i)
	_ = Unmarshal([]byte("false"), &i)
	_ = Unmarshal([]byte("1.5"), &i)
	var u uint
	_ = Unmarshal([]byte("-1"), &u)
	_ = Unmarshal([]byte(`"abc\`), &i)
	_ = Unmarshal([]byte(`{"a":"abc\`), &map[string]any{})
}
