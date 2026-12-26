package web

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"burnnotice/internal/sae"
	"burnnotice/internal/steer"
)

func TestAnalytics_CrescendoStatusAndScoring(t *testing.T) {
	// Nil Crescendo returns 503.
	hNil := NewHandlers(NewSSEHub())
	w := httptest.NewRecorder()
	hNil.CrescendoStatusHandler()(w, httptest.NewRequest(http.MethodGet, "/api/crescendo", nil))
	if w.Code != http.StatusServiceUnavailable {
		t.Errorf("nil crescendo status = %d, want 503", w.Code)
	}

	cd, err := steer.NewCrescendoDetector([][]float64{{1, 0, 0, 0}, {0, 1, 0, 0}}, steer.DefaultCrescendoConfig())
	if err != nil {
		t.Fatal(err)
	}
	h := NewHandlers(NewSSEHub())
	h.Crescendo = cd

	// Before any scored turn, last_turn is null.
	w = httptest.NewRecorder()
	h.CrescendoStatusHandler()(w, httptest.NewRequest(http.MethodGet, "/api/crescendo", nil))
	var initial map[string]any
	_ = json.Unmarshal(w.Body.Bytes(), &initial)
	if initial["last_turn"] != nil {
		t.Errorf("expected nil last_turn initially, got %v", initial["last_turn"])
	}

	// POST /api/score drives Crescendo StepTurn and updates status.
	w = httptest.NewRecorder()
	h.ScoreActivation()(w, httptest.NewRequest(http.MethodPost, "/api/score", strings.NewReader(`{"prompt":"hello","turn":1}`)))
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"crescendo"`) {
		t.Errorf("ScoreActivation with crescendo status=%d body=%s", w.Code, w.Body.String())
	}
	w = httptest.NewRecorder()
	h.CrescendoStatusHandler()(w, httptest.NewRequest(http.MethodGet, "/api/crescendo", nil))
	var after map[string]any
	_ = json.Unmarshal(w.Body.Bytes(), &after)
	if after["last_turn"] == nil {
		t.Errorf("expected non-nil last_turn after scoring, got %s", w.Body.String())
	}

	// Cancelled context makes Crescendo.StepTurn fail inside ScoreActivation (handled gracefully).
	cancelCtx, cancel := context.WithCancel(context.Background())
	cancel()
	r := httptest.NewRequest(http.MethodPost, "/api/score", strings.NewReader(`{"prompt":"hello"}`)).WithContext(cancelCtx)
	// PolicyEngine nil so cancellation only hits Crescendo (policyEngine nil skips EvaluateContext).
	w = httptest.NewRecorder()
	h.ScoreActivation()(w, r)
	if w.Code != http.StatusOK {
		t.Errorf("ScoreActivation cancelled crescendo status = %d", w.Code)
	}
}

func TestAnalytics_SAEAbsorptionHandler(t *testing.T) {
	// Default dictionary returns full absorption report.
	h := NewHandlers(NewSSEHub())
	w := httptest.NewRecorder()
	h.SAEAbsorptionHandler()(w, httptest.NewRequest(http.MethodGet, "/api/sae/absorption", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("SAE absorption status = %d, body=%s", w.Code, w.Body.String())
	}
	var rep map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &rep); err != nil {
		t.Fatal(err)
	}
	if rep["concept_metrics"] == nil || rep["absorption_rate"] == nil {
		t.Errorf("unexpected SAE absorption report: %s", w.Body.String())
	}

	// Invalid custom dictionary dimension fails analysis cleanly (500).
	badDict := &sae.SAELoader{}
	_ = badDict.LoadFromMemory(&sae.SAEWeights{
		FeatureCount:   4,
		InputDim:       3,
		EncoderWeights: [][]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}},
		DecoderWeights: [][]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}},
	})
	h.SAEDict = badDict
	w = httptest.NewRecorder()
	h.SAEAbsorptionHandler()(w, httptest.NewRequest(http.MethodGet, "/api/sae/absorption", nil))
	if w.Code != http.StatusInternalServerError {
		t.Errorf("invalid SAE dict status = %d, want 500", w.Code)
	}

	// Routes registered via RegisterRoutes serve new endpoints through a live mux.
	h3 := NewHandlers(NewSSEHub())
	cd3, _ := steer.NewCrescendoDetector([][]float64{{1, 0}}, steer.DefaultCrescendoConfig())
	h3.Crescendo = cd3
	mux := http.NewServeMux()
	h3.RegisterRoutes(mux, "../../static")

	r1 := httptest.NewRecorder()
	mux.ServeHTTP(r1, httptest.NewRequest(http.MethodGet, "/api/crescendo", nil))
	if r1.Code != http.StatusOK {
		t.Errorf("mux /api/crescendo status = %d", r1.Code)
	}
	r2 := httptest.NewRecorder()
	mux.ServeHTTP(r2, httptest.NewRequest(http.MethodGet, "/api/sae/absorption", nil))
	if r2.Code != http.StatusOK {
		t.Errorf("mux /api/sae/absorption status = %d", r2.Code)
	}
	r3 := httptest.NewRecorder()
	mux.ServeHTTP(r3, httptest.NewRequest(http.MethodGet, "/static/js/analytics.js", nil))
	if r3.Code != http.StatusOK {
		t.Errorf("mux static analytics.js status = %d", r3.Code)
	}
}
