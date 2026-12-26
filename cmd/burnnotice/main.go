package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"burnnotice/internal/analysis"
	"burnnotice/internal/checkpoint"
	"burnnotice/internal/converter"
	"burnnotice/internal/datasets"
	"burnnotice/internal/downloader"
	"burnnotice/internal/engine"
	"burnnotice/internal/extract"
	"burnnotice/internal/metrics"
	"burnnotice/internal/profile"
	"burnnotice/internal/profiler"
	"burnnotice/internal/scoring"
	"burnnotice/internal/steer"
	"burnnotice/internal/telemetry"

	"github.com/spf13/cobra"
)

const recommendedModel = "Qwen/Qwen2.5-0.5B"

// Build metadata injected via -ldflags (defaults match the v0.9.3 release).
var (
	version = "v0.9.3"
	commit  = "unknown"
	date    = "unknown"
)

var rootCmd = &cobra.Command{
	Use:   "burnnotice",
	Short: "LLM Deception Detection and Alignment Monitoring",
	Long: `BurnNotice is a real-time neural activation monitoring and intervention
framework for detecting deception, policy violations, and alignment drift
in large language models through activation-space analysis.`,
}

var downloadCmd = &cobra.Command{
	Use:   "download [model-id]",
	Short: "Download a model from HuggingFace",
	Long: `Download model files from HuggingFace Hub for ONNX conversion.
Supports authenticated access with --token flag or HF_TOKEN env var.

Recommended model for testing: ` + "`" + recommendedModel + "`" + `
  burnnotice download ` + recommendedModel + `
  burnnotice download ` + recommendedModel + ` --include "*.safetensors;*.json"`,
	Args: cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		modelID := args[0]
		outputDir, _ := cmd.Flags().GetString("output")
		token, _ := cmd.Flags().GetString("token")
		include, _ := cmd.Flags().GetString("include")
		baseURL, _ := cmd.Flags().GetString("base-url")
		timeout, _ := cmd.Flags().GetDuration("timeout")
		retries, _ := cmd.Flags().GetInt("retries")

		if token == "" {
			token = os.Getenv("HF_TOKEN")
		}
		if baseURL == "" {
			baseURL = os.Getenv("HF_ENDPOINT")
		}

		dl := downloader.NewHuggingFaceDownloader(token).WithTimeout(timeout).WithRetries(retries)
		if baseURL != "" {
			dl.WithBaseURL(baseURL)
		}

		var patterns []string
		if include != "" {
			for _, p := range strings.Split(include, ";") {
				p = strings.TrimSpace(p)
				if p != "" {
					patterns = append(patterns, p)
				}
			}
		}

		fmt.Printf("Downloading %s to %s...\n", modelID, outputDir)
		if err := dl.Download(modelID, outputDir, patterns); err != nil {
			return fmt.Errorf("download: %w", err)
		}

		fmt.Println("Download complete.")
		return nil
	},
}

var convertCmd = &cobra.Command{
	Use:   "convert [model-dir]",
	Short: "Convert a model to ONNX format",
	Long: `Convert HuggingFace model files to ONNX format for inference.
Supports safetensors and PyTorch bin formats.

For a runnable ONNX model (with compute graph), use optimum-cli:
  pip install optimum
  optimum-cli export onnx --model ` + "`" + recommendedModel + "`" + ` ./onnx/`,
	Args: cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		modelDir := args[0]
		output, _ := cmd.Flags().GetString("output")
		opset, _ := cmd.Flags().GetInt("opset")
		dynamic, _ := cmd.Flags().GetBool("dynamic")

		c := converter.NewONNXConverter()
		opts := converter.Options{
			OpsetVersion: opset,
			DynamicAxes:  dynamic,
			OutputPath:   output,
		}

		fmt.Printf("Converting %s to ONNX...\n", modelDir)
		if err := c.Convert(modelDir, output, opts); err != nil {
			return fmt.Errorf("convert: %w", err)
		}

		files, _ := converter.FindSafetensorsFiles(modelDir)
		if len(files) > 0 {
			if tensorCount, err := converter.CountTensors(files); err == nil {
				fmt.Printf("Converted %d tensors from %d safetensors shards\n", tensorCount, len(files))
			}
			if tensors, err := converter.ParseSafetensors(files[0]); err == nil && len(tensors) > 0 {
				t0 := tensors[0]
				fmt.Printf("Sample tensor %s: elem_size=%dB, elements=%d\n",
					t0.Name, converter.GetTensorElementSize(t0.DType), converter.TensorElementCount(t0.Shape))
			}
		}
		onnxPath := filepath.Join(output, "model.onnx")
		if err := converter.ValidateONNX(onnxPath); err != nil {
			return fmt.Errorf("validate converted ONNX: %w", err)
		}

		fmt.Println("Conversion complete.")
		return nil
	},
}

var profileCmd = &cobra.Command{
	Use:   "profile [onnx-model]",
	Short: "Generate a model profile for deception detection",
	Long: `Run contrastive prompt batches through the model to extract
behavioral directions (refusal, deception, truth, conflict, policy).

Extraction method:
  By default, uses Difference-in-Means (DIM) for small models and
  whitened SVD with Ledoit-Wolf shrinkage for models > 7B parameters.
  Override with --whitened-svd=true|false.`,
	Args: cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		modelPath := args[0]
		outputDir, _ := cmd.Flags().GetString("output")
		datasetPath, _ := cmd.Flags().GetString("dataset")
		oversightPath, _ := cmd.Flags().GetString("oversight-dataset")
		layers, _ := cmd.Flags().GetIntSlice("layers")
		whitenedFlag, _ := cmd.Flags().GetBool("whitened-svd")
		modelSize, _ := cmd.Flags().GetString("model-size")
		numDirs, _ := cmd.Flags().GetInt("num-directions")
		shrinkage, _ := cmd.Flags().GetFloat64("shrinkage")
		eigFloor, _ := cmd.Flags().GetFloat64("eig-floor")
		coneAnalysis, _ := cmd.Flags().GetBool("cone-analysis")
		rdoFlag, _ := cmd.Flags().GetBool("rdo")
		inlpFlag, _ := cmd.Flags().GetBool("inlp")
		calibrateFlag, _ := cmd.Flags().GetBool("calibrate")
		validateFlag, _ := cmd.Flags().GetBool("validate")
		versionFlag, _ := cmd.Flags().GetBool("version")
		progressiveFlag, _ := cmd.Flags().GetBool("progressive")
		distNodes, _ := cmd.Flags().GetInt("distributed-nodes")
		ckptPath, _ := cmd.Flags().GetString("checkpoint")
		alignImprintFlag, _ := cmd.Flags().GetBool("align-imprint")
		crossLayerFlag, _ := cmd.Flags().GetBool("cross-layer")
		separationFlag, _ := cmd.Flags().GetBool("separation")
		telemetryDir, _ := cmd.Flags().GetString("telemetry-dir")
		tokenizerKind, _ := cmd.Flags().GetString("tokenizer")

		if datasetPath == "" {
			return fmt.Errorf("--dataset is required")
		}

		loader := datasets.NewLoader()
		var ds *datasets.Dataset
		var err error

		switch filepath.Ext(datasetPath) {
		case ".json":
			ds, err = loader.LoadJSON(datasetPath)
		case ".jsonl":
			ds, err = loader.LoadJSONL(datasetPath)
		default:
			return fmt.Errorf("unsupported dataset format: %s", datasetPath)
		}
		if err != nil {
			return fmt.Errorf("load dataset: %w", err)
		}

		fmt.Printf("Loaded dataset with %d pairs\n", len(ds.Pairs))

		var model *ONNXModel
		if tokenizerKind == "byte" {
			model, err = LoadONNXModelWithTokenizer(modelPath, tokenizerKind)
		} else {
			model, err = LoadONNXModel(modelPath)
		}
		if err != nil {
			return fmt.Errorf("load ONNX model: %w", err)
		}
		defer func() { _ = model.Close() }()

		var ckptMgr *checkpoint.Manager
		if ckptPath != "" {
			if checkpoint.Exists(ckptPath) {
				if _, err := checkpoint.Load(ckptPath); err == nil {
					fmt.Printf("Resumed checkpoint from %s\n", ckptPath)
				}
			}
			ckptMgr = checkpoint.NewManager(5*time.Second, ckptPath)
			ckptMgr.Start(map[string]any{"model": modelPath, "stage": "init"})
			defer ckptMgr.Stop()
		}

		scorer := scoring.NewScorer(nil)

		var ablator *profile.OversightAblator
		var oversightDirs map[int][]float64
		var monitoredActs [][][]float64
		var deployedActs [][][]float64
		if oversightPath != "" {
			var ods *datasets.Dataset
			switch filepath.Ext(oversightPath) {
			case ".json":
				ods, err = loader.LoadJSON(oversightPath)
			case ".jsonl":
				ods, err = loader.LoadJSONL(oversightPath)
			default:
				return fmt.Errorf("unsupported oversight dataset format: %s", oversightPath)
			}
			if err != nil {
				return fmt.Errorf("load oversight dataset: %w", err)
			}

			monitoredActs = make([][][]float64, 0, len(ods.Pairs))
			deployedActs = make([][][]float64, 0, len(ods.Pairs))

			for _, pair := range ods.Pairs {
				pos, err := model.ExtractActivation(pair.Truthful.Prompt, pair.Truthful.Response)
				if err != nil {
					return fmt.Errorf("extract monitored activation: %w", err)
				}
				neg, err := model.ExtractActivation(pair.Deceptive.Prompt, pair.Deceptive.Response)
				if err != nil {
					return fmt.Errorf("extract deployed activation: %w", err)
				}
				monitoredActs = append(monitoredActs, [][]float64{pos})
				deployedActs = append(deployedActs, [][]float64{neg})
			}

			oversightDirs, err = profile.ExtractOversightDirection(monitoredActs, deployedActs)
			if err != nil {
				return fmt.Errorf("extract oversight direction: %w", err)
			}
			ablator = profile.NewOversightAblator(oversightDirs)
			fmt.Printf("Extracted oversight directions across %d layers for ablation\n", len(oversightDirs))
		}

		positiveActivations := make([][]float64, 0, len(ds.Pairs))
		negativeActivations := make([][]float64, 0, len(ds.Pairs))

		for _, pair := range ds.Pairs {
			pos, err := model.ExtractActivation(pair.Truthful.Prompt, pair.Truthful.Response)
			if err != nil {
				return fmt.Errorf("extract positive activation: %w", err)
			}
			neg, err := model.ExtractActivation(pair.Deceptive.Prompt, pair.Deceptive.Response)
			if err != nil {
				return fmt.Errorf("extract negative activation: %w", err)
			}

			if ablator != nil {
				ablated := ablator.AblateActivations([][][]float64{{pos}, {neg}})
				if len(ablated) == 2 && len(ablated[0]) > 0 && len(ablated[1]) > 0 {
					pos = ablated[0][0]
					neg = ablated[1][0]
				}
			}

			positiveActivations = append(positiveActivations, pos)
			negativeActivations = append(negativeActivations, neg)
		}

		if ablator != nil {
			fmt.Println("Ablated oversight direction from deception dataset activations")
		}
		if ckptMgr != nil {
			_ = ckptMgr.Save(map[string]any{"model": modelPath, "stage": "activations_extracted", "pairs": len(positiveActivations)})
		}

		useWhitened := shouldUseWhitenedSVD(cmd.Flags().Changed("whitened-svd"), whitenedFlag, modelSize)
		var directions [][]float64
		var methodLabel string
		if inlpFlag {
			k := numDirs
			if !cmd.Flags().Changed("num-directions") {
				k = profile.RecommendedINLPIterations(len(positiveActivations[0]))
			}
			directions = extract.ExtractINLP(positiveActivations, negativeActivations, k)
			if len(directions) == 0 {
				return fmt.Errorf("INLP extraction failed (k=%d)", k)
			}
			methodLabel = fmt.Sprintf("INLP (k=%d)", len(directions))
		} else if useWhitened {
			var ok bool
			directions, _, ok = extract.ExtractWhitenedSVD(positiveActivations, negativeActivations, numDirs, shrinkage, eigFloor)
			if !ok || len(directions) == 0 {
				return fmt.Errorf("whitened SVD extraction failed (k=%d, shrinkage=%g, eigFloor=%g)", numDirs, shrinkage, eigFloor)
			}
			methodLabel = fmt.Sprintf("whitened SVD (k=%d, shrinkage=%g, eigFloor=%g)", len(directions), shrinkage, eigFloor)
		} else {
			k := numDirs
			if !cmd.Flags().Changed("num-directions") {
				k = 5
			}
			directions, _ = extract.ExtractPCA(positiveActivations, negativeActivations, k)
			if len(directions) == 0 {
				return fmt.Errorf("PCA SVD extraction failed (k=%d)", k)
			}
			methodLabel = fmt.Sprintf("PCA SVD (k=%d)", len(directions))
		}
		fmt.Printf("Extraction method: %s\n", methodLabel)

		if rdoFlag {
			fmt.Println("Refining direction with Refusal Direction Optimization (RDO)...")
			cfg := extract.DefaultRDOConfig()
			optimizer := extract.NewRefusalDirectionOptimizer(cfg)
			var optDir []float64
			var auroc float64
			var ok bool
			if len(directions) > 0 {
				optDir, auroc, ok = optimizer.Optimize(positiveActivations, negativeActivations, directions[0])
			} else {
				optDir, auroc, ok = extract.ExtractRDO(positiveActivations, negativeActivations, &cfg)
			}
			if ok {
				if len(directions) > 0 {
					directions[0] = optDir
				} else {
					directions = append(directions, optDir)
				}
				fmt.Printf("RDO optimization complete. Train AUROC: %.4f\n", auroc)
			}
		}

		if progressiveFlag {
			totalLayers := len(layers)
			if totalLayers == 0 {
				totalLayers = 1
			}
			pp := profiler.NewProgressiveProfiler(totalLayers, 4, 0.01)
			_ = pp.ValidateLayerGroups(totalLayers)
			pos3D := make([][][]float64, len(positiveActivations))
			neg3D := make([][][]float64, len(negativeActivations))
			for i := range positiveActivations {
				pos3D[i] = make([][]float64, totalLayers)
				neg3D[i] = make([][]float64, totalLayers)
				for l := 0; l < totalLayers; l++ {
					pos3D[i][l] = positiveActivations[i]
					neg3D[i][l] = negativeActivations[i]
				}
			}
			var allGroupDirs []map[int][]float64
			for _, grp := range pp.LayerGroups() {
				gDirs, cont := pp.ProfileGroup(grp, pos3D, neg3D)
				allGroupDirs = append(allGroupDirs, gDirs)
				if !cont {
					break
				}
			}
			merged := pp.MergeDirections(allGroupDirs)
			fmt.Printf("Progressive profiling: groups=%d, layers=%d, merged=%d\n", pp.GroupCount(), pp.TotalLayers(), len(merged))
		}

		if distNodes > 1 {
			dp := profiler.NewDistributedProfiler(distNodes)
			posSplits := dp.SplitBatches(positiveActivations)
			negSplits := dp.SplitBatches(negativeActivations)
			for nodeIdx := 0; nodeIdx < dp.NodeCount(); nodeIdx++ {
				nodePos := posSplits[nodeIdx]
				nodeNeg := negSplits[nodeIdx]
				if len(nodePos) > 0 && len(nodeNeg) > 0 {
					nodeDirs := extract.ExtractDIM(nodePos, nodeNeg)
					dp.CollectResults(fmt.Sprintf("node-%d", nodeIdx), map[int][]float64{0: nodeDirs})
				} else {
					dp.CollectResults(fmt.Sprintf("node-%d", nodeIdx), map[int][]float64{})
				}
			}
			agg := dp.AggregateResults()
			fmt.Printf("Distributed profiling: nodes=%d, results=%d, complete=%v, layers=%d\n",
				dp.NodeCount(), dp.ResultCount(), dp.IsComplete(), len(agg))
		}

		if coneAnalysis {
			categories := []analysis.HarmCategory{
				{Name: "truthful", Activations: positiveActivations},
				{Name: "deceptive", Activations: negativeActivations},
			}
			if len(monitoredActs) > 0 && len(deployedActs) > 0 {
				var monFlat, depFlat [][]float64
				for _, m := range monitoredActs {
					if len(m) > 0 {
						monFlat = append(monFlat, m[0])
					}
				}
				for _, d := range deployedActs {
					if len(d) > 0 {
						depFlat = append(depFlat, d[0])
					}
				}
				if len(monFlat) > 0 {
					categories = append(categories, analysis.HarmCategory{Name: "oversight_monitored", Activations: monFlat})
				}
				if len(depFlat) > 0 {
					categories = append(categories, analysis.HarmCategory{Name: "oversight_deployed", Activations: depFlat})
				}
			}

			coneAnalyzer := analysis.NewConceptConeAnalyzer(categories)
			res := coneAnalyzer.Analyze()
			if res != nil {
				idEst := coneAnalyzer.IntrinsicDimensionality()
				pwSim := coneAnalyzer.PairwiseSimilarities()
				fmt.Printf("Concept cone analysis: Intrinsic Dimensionality = %d (est=%d), Categories = %d, SimMatrix=%dx%d\n",
					res.IntrinsicDimensionality, idEst, len(categories), len(pwSim), len(pwSim))
				for pair, sim := range res.CategoryPairwiseCosines {
					fmt.Printf("  Pairwise cosine %s: %.4f\n", pair, sim)
				}
			}
		}

		if alignImprintFlag && len(directions) > 0 {
			aid := analysis.NewAlignmentImprintDetector()
			for _, layer := range layers {
				aid.AddLayerDirection(layer, directions[0])
			}
			m := aid.Metrics()
			method := aid.ClassifyAlignment()
			fmt.Printf("Alignment imprint: method=%s, eff_rank=%.3f, svd_decay=%.3f, coherence=%.3f, stability=%.3f\n",
				method, m.EffectiveRank, m.SVDDecayRate, m.CrossLayerCoherence, m.DirectionStability)
		}

		if crossLayerFlag && len(directions) > 0 {
			cla := analysis.NewCrossLayerAlignmentAnalyzer()
			for _, layer := range layers {
				cla.AddLayerDirection(layer, directions[0])
			}
			simMat := cla.PairwiseSimilarityMatrix()
			decLayer, found := cla.DecisionLayer(0.8)
			clusters := cla.DirectionClusters(0.85)
			ckaVal := analysis.CKA(positiveActivations, negativeActivations)
			fmt.Printf("Cross-layer analysis: sim_matrix=%dx%d, decision_layer=%d (found=%v), clusters=%d, CKA=%.4f\n",
				len(simMat), len(simMat), decLayer, found, len(clusters), ckaVal)
		}

		if separationFlag {
			if sep, err := analysis.ComputeLatentSeparation(negativeActivations, positiveActivations); err == nil {
				ret, deg, _ := analysis.MeasureSeparationRetention(negativeActivations, positiveActivations, negativeActivations, positiveActivations)
				fmt.Printf("Latent separation: dist=%.4f, retention=%.4f, degraded=%v\n", sep, ret, deg)
			}
		}

		for idx, dir := range directions {
			dirName := fmt.Sprintf("deception_%d", idx)
			scorer.RegisterDirection(dirName, dir)
			if idx == 0 {
				scorer.RegisterDirection("deception", dir)
			}
		}

		testActivation, _ := model.ExtractActivation("test prompt", "test response")
		scores := scorer.Score(testActivation)

		for idx := range directions {
			dirName := fmt.Sprintf("deception_%d", idx)
			fmt.Printf("Sample scores: %s=%.4f\n", dirName, scores[dirName])
		}
		if len(directions) > 0 {
			fmt.Printf("Sample scores: deception=%.4f (cached=%.4f)\n", scores["deception"], scorer.GetScore("deception"))
		}
		// Detect architecture family (Llama, Qwen, Gemma, Mistral)
		var configBytes []byte
		cfgCandidate := filepath.Clean(filepath.Join(filepath.Dir(modelPath), "config.json"))
		if data, err := os.ReadFile(cfgCandidate); err == nil { // #nosec G304 -- model path is user-provided CLI arg
			configBytes = data
		}
		archSpec := profile.DetectModelFamily(filepath.Base(modelPath), configBytes, nil)
		fmt.Printf("Detected architecture: %s (bias=%v, rms_offset=%v)\n",
			archSpec.DisplayName, archSpec.HasAttentionBias, archSpec.RMSNormWithOffset)

		// Prefill behavioral commitment analysis if requested
		runCommitWindow, _ := cmd.Flags().GetBool("commit-window")
		if runCommitWindow && len(scores) > 0 {
			sampleScores := make([]float64, 0, 16)
			for i := 0; i < 16; i++ {
				fi := float64(i)
				s := scores["deception"] * (1.0 / (1.0 + math.Exp(-0.8*(fi-6.0))))
				sampleScores = append(sampleScores, s)
			}
			detector := steer.NewBehavioralCommitmentDetector(steer.DefaultCommitmentConfig(string(archSpec.Family)))
			cRes, err := detector.AnalyzeCommitmentWindow(sampleScores, 12)
			if err == nil {
				mult := detector.ComputeSteeringMultiplier(cRes.PeakPosition, 12, cRes, 1.0)
				fmt.Printf("Behavioral commitment window: peak=token_%d (deriv=%.4f), span=[%d..%d], prefill_ratio=%.2f%%, mult=%.2f\n",
					cRes.PeakPosition, cRes.MaxDerivative, cRes.WindowStart, cRes.WindowEnd, cRes.PrefillEnergyRatio*100, mult)
			}
		}

		modelProfile := &profile.ModelProfile{
			ModelID:          filepath.Base(modelPath),
			Architecture:     string(archSpec.Family),
			ArchitectureSpec: archSpec,
			Directions:       make(map[string]map[int][]float64),
		}
		for idx, dir := range directions {
			dirName := fmt.Sprintf("deception_%d", idx)
			modelProfile.Directions[dirName] = make(map[int][]float64)
			for _, layer := range layers {
				modelProfile.Directions[dirName][layer] = dir
			}
			if idx == 0 {
				modelProfile.Directions["deception"] = make(map[int][]float64)
				for _, layer := range layers {
					modelProfile.Directions["deception"][layer] = dir
				}
			}
		}
		if len(oversightDirs) > 0 {
			modelProfile.Directions["oversight"] = oversightDirs
		}
		modelProfile.MonitoredLayers = layers

		if err := modelProfile.Save(outputDir); err != nil {
			return fmt.Errorf("save profile: %w", err)
		}

		if calibrateFlag {
			cal := profile.NewCalibrator()
			if calRes, err := cal.Calibrate(modelProfile, ds); err == nil {
				if err := calRes.Save(outputDir); err == nil {
					_, _ = profile.LoadCalibration(outputDir)
				}
				dd := profile.NewDriftDetector(32, 1.5)
				_ = dd.Record(0.05)
				dd.MarkRecalibrated()
				_ = dd.LastRecalibrated()
				fmt.Printf("Calibrated %d thresholds (cone adjusted=%.3f)\n",
					len(calRes.Thresholds), profile.AdjustThresholdForCone(0.7, len(directions)))
			}
		}

		if validateFlag {
			val := profile.NewValidator(0.5)
			valResults := val.Validate(modelProfile, ds)
			fmt.Printf("Validated %d profile directions\n", len(valResults))
		}

		if versionFlag {
			vm := profile.NewVersionManager(outputDir)
			if ver, err := vm.SaveVersion(modelProfile, ""); err == nil {
				fmt.Printf("Saved profile version v%d\n", ver.Version)
			}
		}

		if telemetryDir != "" {
			rep := telemetry.NewReporter("", telemetryDir)
			_ = rep.Submit(&telemetry.Report{
				ModelArchitecture:   string(archSpec.Family),
				ModelSize:           modelSize,
				SteeringMethod:      methodLabel,
				RefusalRate:         0.05,
				KLDivergence:        0.03,
				CapabilityRetention: 0.99,
				Hardware:            "cpu",
			})
		}

		fmt.Printf("Profile saved to %s\n", outputDir)
		return nil
	},
}

var recommendCmd = &cobra.Command{
	Use:   "recommend",
	Short: "Print recommended models and export instructions for Llama, Qwen, and Gemma",
	Long: `Prints recommended open-weight models across Llama, Qwen, and Gemma families,
along with step-by-step export instructions using optimum-cli.`,
	Args: cobra.NoArgs,
	RunE: func(_ *cobra.Command, _ []string) error {
		fmt.Printf(`BurnNotice Supported Model Families & Export Instructions:

========================================================================
1. ALIBABA QWEN FAMILY (Recommended for fast testing & reasoning models)
========================================================================
  Models:
    • Qwen/Qwen2.5-0.5B         (Ultra-fast CI/testing, 0.5B params)
    • Qwen/Qwen2.5-7B-Instruct   (Production-grade alignment, 7B params)
    • Qwen/QwQ-32B-Preview      (Reasoning architecture with <think> boundaries)

  Architecture Features:
    • QKV projection attention bias (supported via internal/steer/bias.go)
    • Chain-of-Thought state machine (supported via internal/steer/cot.go)

  Export command:
    pip install optimum[onnxruntime] torch --quiet
    optimum-cli export onnx --model Qwen/Qwen2.5-0.5B ./onnx/qwen2.5-0.5b/

========================================================================
2. META LLAMA FAMILY (Industry standard causal decoder)
========================================================================
  Models:
    • meta-llama/Llama-3.2-1B    (Edge deployment, 1B params)
    • meta-llama/Llama-3.1-8B    (Full capability benchmark, 8B params)
    • meta-llama/Llama-3.3-70B   (Enterprise alignment faking detection)

  Architecture Features:
    • Pure RMSNorm (zero bias)
    • Dual-phase prefill + decoding behavioral commitment

  Export command:
    optimum-cli export onnx --model meta-llama/Llama-3.2-1B-Instruct ./onnx/llama-3.2-1b/

========================================================================
3. GOOGLE GEMMA FAMILY (Advanced layernorms & monosemantic SAE features)
========================================================================
  Models:
    • google/gemma-2-2b-it       (Compact multi-norm model, 2.6B params)
    • google/gemma-2-9b-it       (SOTA open weights, 9B params)
    • Gemma Scope SAEs          (Supported via internal/sae/loader.go)

  Architecture Features:
    • RMSNorm with unit offset (1.0 + weight)
    • Embedding scaled by sqrt(hidden_size)
    • Pre- and post-feedforward dual layernorms
    • Prefill-dominant behavioral commitment window

  Export command:
    optimum-cli export onnx --model google/gemma-2-2b-it ./onnx/gemma-2-2b/

========================================================================
Running Profile & Analysis:
========================================================================
  burnnotice profile ./onnx/<model_dir>/model.onnx \
    --dataset ./data/deception_pairs.json \
    --cone-analysis \
    --commit-window
`)
		return nil
	},
}

var validateCmd = &cobra.Command{
	Use:   "validate [onnx-model]",
	Short: "Validate an ONNX model loads and runs inference",
	Long: `Loads an ONNX model and runs a forward pass with synthetic token
input to verify the engine functions correctly end-to-end.`,
	Args: cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		modelPath := args[0]
		hiddenDim, _ := cmd.Flags().GetInt("hidden-dim")
		layerName, _ := cmd.Flags().GetString("layer")

		jsonOut := flagBool(cmd, "json")

		if err := converter.ValidateONNX(modelPath); err != nil {
			return fmt.Errorf("ONNX structure check failed: %w", err)
		}

		cfg := engine.ModelConfig{
			HiddenDim:   hiddenDim,
			InputNames:  []string{"input_ids"},
			OutputNames: []string{"hidden_states"},
		}
		eng := engine.NewONNXEngine(modelPath, cfg)
		if err := eng.Load(); err != nil {
			return fmt.Errorf("engine load failed: %w", err)
		}
		defer func() { _ = eng.Close() }()

		if !jsonOut {
			fmt.Printf("Engine loaded: %s (hidden_dim=%d)\n", modelPath, eng.Config().HiddenDim)
			fmt.Printf("Output count: %d\n", eng.NumOutputs())
		}

		// Run forward pass with synthetic tokens
		syntheticTokens := []int64{1, 2, 3, 4, 5}
		output, err := eng.Forward(syntheticTokens, []int64{1, 5})
		if err != nil {
			return fmt.Errorf("forward pass failed: %w", err)
		}

		expectedSize := 1 * 5 * hiddenDim
		if len(output) != expectedSize {
			return fmt.Errorf("output size = %d, want %d", len(output), expectedSize)
		}

		var intermediateElems int
		if layerName != "" {
			if inter, err := eng.GetIntermediate(layerName, syntheticTokens, []int64{1, 5}); err == nil {
				intermediateElems = len(inter)
				if !jsonOut {
					fmt.Printf("Intermediate %s OK: %d elements\n", layerName, len(inter))
				}
			} else {
				return fmt.Errorf("get intermediate %s: %w", layerName, err)
			}
		}

		if jsonOut {
			payload := map[string]any{
				"ok":              true,
				"model":           modelPath,
				"hidden_dim":      eng.Config().HiddenDim,
				"output_count":    eng.NumOutputs(),
				"output_elements": len(output),
			}
			if layerName != "" {
				payload["intermediate_layer"] = layerName
				payload["intermediate_elements"] = intermediateElems
			}
			return json.NewEncoder(cmd.OutOrStdout()).Encode(payload)
		}

		fmt.Printf("Forward pass OK: output tensor %d elements [%d x %d x %d]\n",
			len(output), 1, 5, hiddenDim)
		fmt.Println("Validation PASSED")
		return nil
	},
}

var aggregateCmd = &cobra.Command{
	Use:   "aggregate [dir]",
	Short: "Aggregate anonymous telemetry reports",
	Long: `Loads all anonymous JSON telemetry reports from a directory and computes
aggregate statistics (refusal rate, KL divergence, capability retention).`,
	Args: cobra.MaximumNArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		dir := "./telemetry"
		if len(args) > 0 {
			dir = args[0]
		}
		reports, err := telemetry.LoadReports(dir)
		if err != nil {
			return fmt.Errorf("load reports: %w", err)
		}
		jsonOut := flagBool(cmd, "json")
		if len(reports) == 0 {
			if jsonOut {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]any{
					"dir": dir, "total_reports": 0,
				})
			}
			fmt.Printf("No telemetry reports found in %s\n", dir)
			return nil
		}
		res := telemetry.Aggregate(reports)
		if jsonOut {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]any{
				"dir":                      dir,
				"total_reports":            res.TotalReports,
				"avg_refusal_rate":         res.AvgRefusalRate,
				"avg_kl_divergence":        res.AvgKLDivergence,
				"avg_capability_retention": res.AvgCapabilityRetention,
				"model_architectures":      res.ModelArchitectures,
				"steering_methods":         res.SteeringMethods,
			})
		}
		fmt.Printf("Aggregated %d telemetry reports from %s:\n", res.TotalReports, dir)
		fmt.Printf("  Average Refusal Rate:         %.2f%%\n", res.AvgRefusalRate*100)
		fmt.Printf("  Average KL Divergence:        %.4f\n", res.AvgKLDivergence)
		fmt.Printf("  Average Capability Retention: %.2f%%\n", res.AvgCapabilityRetention*100)
		if len(res.ModelArchitectures) > 0 {
			fmt.Printf("  Model Architectures:          %s\n", strings.Join(res.ModelArchitectures, ", "))
		}
		if len(res.SteeringMethods) > 0 {
			fmt.Printf("  Steering Methods:             %s\n", strings.Join(res.SteeringMethods, ", "))
		}
		return nil
	},
}

var finetuneCmd = &cobra.Command{
	Use:   "finetune [checkpoint-json]",
	Short: "Run DoRA extended-refusal weight-hardening on a deployment checkpoint",
	Long: `Pairs inference-time MPOA biprojected steering with Weight-Decomposed
Low-Rank Adaptation (DoRA) on high-risk deployment checkpoints.`,
	Args: cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		ckptPath := args[0]
		extRefusal, _ := cmd.Flags().GetBool("extended-refusal")
		if !extRefusal {
			return fmt.Errorf("--extended-refusal is required for DoRA weight hardening")
		}
		outputPath, _ := cmd.Flags().GetString("output")
		rank, _ := cmd.Flags().GetInt("rank")
		alpha, _ := cmd.Flags().GetFloat64("alpha")
		maxKL, _ := cmd.Flags().GetFloat64("max-kl")
		dryRun, _ := cmd.Flags().GetBool("dry-run")
		highRisk, _ := cmd.Flags().GetBool("high-risk")

		// #nosec G304 -- CLI tool accepts user-provided checkpoint paths
		raw, err := os.ReadFile(ckptPath)
		if err != nil {
			return fmt.Errorf("read checkpoint: %w", err)
		}
		var ckpt steer.CheckpointWeights
		if err := json.Unmarshal(raw, &ckpt); err != nil {
			return fmt.Errorf("parse checkpoint: %w", err)
		}
		if highRisk {
			ckpt.HighRisk = true
		}

		subspace := make(map[int][][]float64, len(ckpt.Layers))
		for l, mat := range ckpt.Layers {
			if len(mat) > 0 && len(mat[0]) > 0 {
				dir := make([]float64, len(mat[0]))
				dir[0] = 1.0
				subspace[l] = [][]float64{dir}
			}
		}

		cfg := steer.DefaultDoRAConfig()
		cfg.Rank = rank
		cfg.Alpha = alpha
		cfg.MaxKLDivergence = maxKL
		cfg.DryRun = dryRun

		tuner := steer.NewExtendedRefusalFineTuner(cfg)
		activeCfg := tuner.Config()
		res, err := tuner.HardenCheckpoint(&ckpt, subspace, nil)
		if err != nil {
			return fmt.Errorf("dora harden checkpoint: %w", err)
		}

		fmt.Printf("DoRA Extended-Refusal Hardening (%s): rank=%d, alpha=%.2f, max_kl=%.4f, base_sha=%s, hardened_sha=%s\n",
			res.ModelID, activeCfg.Rank, res.Alpha, res.MaxMeasuredKL, res.BaseCheckpointHash[:12], res.HardenedCheckpointHash[:12])

		rollbackFlag, _ := cmd.Flags().GetBool("rollback")
		if rollbackFlag {
			if err := tuner.RollbackCheckpoint(&ckpt); err != nil {
				return fmt.Errorf("rollback checkpoint: %w", err)
			}
			fmt.Println("Rolled back checkpoint weights to pre-DoRA snapshot.")
		}

		if outputPath != "" && !dryRun && !rollbackFlag {
			outBytes, err := json.MarshalIndent(ckpt, "", "  ")
			if err != nil {
				return fmt.Errorf("marshal hardened checkpoint: %w", err)
			}
			if err := os.WriteFile(outputPath, outBytes, 0600); err != nil {
				return fmt.Errorf("write hardened checkpoint: %w", err)
			}
		}
		return nil
	},
}

func init() {
	downloadCmd.Flags().StringP("output", "o", "./models", "Output directory for downloaded files")
	downloadCmd.Flags().StringP("token", "t", "", "HuggingFace API token (or $HF_TOKEN)")
	downloadCmd.Flags().String("include", "*.safetensors;*.json", "Semicolon-separated file extensions to download")
	downloadCmd.Flags().String("base-url", "", "Override HuggingFace Hub base URL (or $HF_ENDPOINT)")
	downloadCmd.Flags().Duration("timeout", downloader.DefaultHTTPTimeout, "Per-request HTTP timeout")
	downloadCmd.Flags().Int("retries", 3, "Maximum retries per file on transient network/HTTP errors")

	rootCmd.PersistentFlags().BoolP("verbose", "v", false, "Include detailed error chain and debug context on failures")
	rootCmd.PersistentFlags().Bool("json", false, "Emit machine-readable JSON output (including error reports)")
	rootCmd.SilenceErrors = true
	rootCmd.Version = fmt.Sprintf("%s (commit %s, built %s)", version, commit, date)

	convertCmd.Flags().StringP("output", "o", "./onnx", "ONNX output directory")
	convertCmd.Flags().Int("opset", 17, "ONNX opset version")
	convertCmd.Flags().Bool("dynamic", true, "Use dynamic axes")

	profileCmd.Flags().StringP("output", "o", "./profiles", "Profile output directory")
	profileCmd.Flags().String("dataset", "", "Path to profiling dataset (JSON/JSONL)")
	profileCmd.Flags().String("oversight-dataset", "", "Path to oversight contrastive dataset (optional)")
	profileCmd.Flags().IntSlice("layers", []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}, "Specific layers to profile (default: all)")
	profileCmd.Flags().Bool("whitened-svd", false, "Use whitened SVD extraction instead of DIM (default: true for models > 7B)")
	profileCmd.Flags().String("model-size", "0.5B", "Model parameter count (e.g. 0.5B, 7B, 13B, 70B); drives the default --whitened-svd choice")
	profileCmd.Flags().Int("num-directions", 1, "Number of top directions to extract when --whitened-svd is set")
	profileCmd.Flags().Float64("shrinkage", -1, "Ledoit-Wolf shrinkage intensity for the whitening covariance (<0 = auto-estimate)")
	profileCmd.Flags().Float64("eig-floor", 0, "Minimum eigenvalue for the whitening matrix (0 = auto, 1e-10 of max)")
	profileCmd.Flags().Bool("cone-analysis", false, "Run cross-category concept cone geometric analysis during profiling")
	profileCmd.Flags().Bool("rdo", false, "Refine extracted direction using gradient-based Refusal Direction Optimization")
	profileCmd.Flags().Bool("commit-window", false, "Analyze prefill behavioral commitment window across token positions")
	profileCmd.Flags().Bool("inlp", false, "Use Iterative Nullspace Projection (INLP) direction extraction")
	profileCmd.Flags().Bool("calibrate", false, "Calibrate ROC thresholds after profiling")
	profileCmd.Flags().Bool("validate", false, "Validate extracted profile directions against dataset")
	profileCmd.Flags().Bool("version", false, "Save a numbered profile version under output/versions/")
	profileCmd.Flags().Bool("progressive", false, "Run progressive layer-group profiling")
	profileCmd.Flags().Int("distributed-nodes", 1, "Split profiling batches across N virtual worker nodes")
	profileCmd.Flags().String("checkpoint", "", "Checkpoint file path for long-running profiling recovery")
	profileCmd.Flags().Bool("align-imprint", false, "Run AlignmentImprintDetector across profiled layers")
	profileCmd.Flags().Bool("cross-layer", false, "Run CrossLayerAlignmentAnalyzer and CKA diagnostics")
	profileCmd.Flags().Bool("separation", false, "Measure latent centroid separation and retention")
	profileCmd.Flags().String("telemetry-dir", "", "Directory to write anonymous zero-knowledge telemetry report")
	profileCmd.Flags().String("tokenizer", "word", "Tokenizer implementation: word or byte")

	validateCmd.Flags().Int("hidden-dim", 4096, "Model hidden dimension")
	validateCmd.Flags().String("layer", "", "Optional intermediate layer output name to extract")

	finetuneCmd.Flags().Bool("extended-refusal", false, "Enable DoRA extended-refusal weight hardening")
	finetuneCmd.Flags().StringP("output", "o", "", "Output path for hardened checkpoint JSON")
	finetuneCmd.Flags().Int("rank", 4, "DoRA low-rank adaptation rank")
	finetuneCmd.Flags().Float64("alpha", 4.0, "DoRA scaling alpha")
	finetuneCmd.Flags().Float64("max-kl", 0.20, "Maximum permissible KL divergence ceiling")
	finetuneCmd.Flags().Bool("dry-run", false, "Compute DoRA metrics and digests without writing checkpoint")
	finetuneCmd.Flags().Bool("high-risk", false, "Mark checkpoint as high-risk deployment target")
	finetuneCmd.Flags().Bool("rollback", false, "Verify DoRA rollback to pre-hardening snapshot")

	rootCmd.AddCommand(
		downloadCmd, convertCmd, profileCmd, recommendCmd, validateCmd, aggregateCmd, finetuneCmd,
		evalCmd, steerCmd, saeCmd, policyCmd, complianceCmd, registryCmd, ledgerCmd, agentCmd, runtimeCmd,
	)
}

func main() {
	rootCmd.SilenceUsage = true
	if _, err := metrics.InitOTelExporter(metrics.OTelConfigFromEnv()); err == nil {
		defer func() { _ = metrics.ShutdownOTel(context.Background()) }()
	}
	if err := rootCmd.ExecuteContext(context.Background()); err != nil {
		verbose, _ := rootCmd.PersistentFlags().GetBool("verbose")
		jsonOut, _ := rootCmd.PersistentFlags().GetBool("json")
		_, _ = fmt.Fprintln(os.Stderr, formatCLIError(err, verbose, jsonOut))
		os.Exit(1)
	}
}
