package web

import (
	"encoding/json"
	"net/http"

	"burnnotice/internal/sae"
	"burnnotice/internal/steer"
)

// CrescendoStatusHandler serves live crescendo detector status and last scored turn JSON.
func (h *Handlers) CrescendoStatusHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if h.Crescendo == nil {
			http.Error(w, "crescendo detector not configured", http.StatusServiceUnavailable)
			return
		}
		h.stateMu.Lock()
		var lastTurn *steer.CrescendoTurnResult
		if h.hasLastCrescendo {
			res := h.lastCrescendo
			lastTurn = &res
		}
		h.stateMu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"snapshot":  h.Crescendo.Snapshot(),
			"last_turn": lastTurn,
		})
	}
}

func defaultSAEDictionary() *sae.SAELoader {
	loader := &sae.SAELoader{}
	_ = loader.LoadFromMemory(&sae.SAEWeights{
		Family:       sae.SAEGemmaScope,
		FeatureCount: 4,
		InputDim:     4,
		EncoderWeights: [][]float64{
			{1.0, 0.2, 0.0, 0.1},
			{0.1, 1.0, 0.2, 0.0},
			{0.0, 0.2, 1.0, 0.2},
			{0.2, 0.0, 0.1, 1.0},
		},
		DecoderWeights: [][]float64{
			{1.0, 0.0, 0.0, 0.0},
			{0.0, 1.0, 0.0, 0.0},
			{0.0, 0.0, 1.0, 0.0},
			{0.0, 0.0, 0.0, 1.0},
		},
	})
	return loader
}

func buildSAEAbsorptionReport(dict sae.SAEDictionary) (*sae.FeatureAbsorptionReport, error) {
	activations := [][]float64{
		{1.2, 0.1, 0.2, 0.0},
		{0.8, 0.3, 0.1, 0.2},
		{0.1, 1.1, 0.2, 0.0},
		{0.0, 0.2, 1.2, 0.1},
		{0.2, 0.0, 0.1, 1.3},
		{0.9, 0.4, 0.0, 0.1},
	}
	concepts := map[string][]float64{
		"truth":     {1, 0, 0, 0},
		"deception": {0, 1, 0, 0},
		"refusal":   {0, 0, 1, 0},
	}
	return sae.AnalyzeFeatureAbsorption(dict, activations, concepts)
}

// SAEAbsorptionHandler serves the SAE feature-absorption analysis JSON report.
func (h *Handlers) SAEAbsorptionHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		dict := h.SAEDict
		if dict == nil {
			dict = defaultSAEDictionary()
		}
		report, err := buildSAEAbsorptionReport(dict)
		if err != nil {
			http.Error(w, "failed to analyze SAE absorption", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(report)
	}
}
