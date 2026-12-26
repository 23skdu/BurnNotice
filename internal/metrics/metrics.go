package metrics

import (
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

var (
	ActivationsProcessedTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_activations_processed_total",
			Help: "Total number of activations processed",
		},
		[]string{"model_id", "layer"},
	)

	ScoringDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_scoring_duration_seconds",
			Help:    "Duration of scoring operations",
			Buckets: prometheus.ExponentialBuckets(0.0001, 2, 12),
		},
		[]string{"model_id", "direction"},
	)

	DeceptionScoreCurrent = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_deception_score_current",
			Help: "Current deception risk score (0-1)",
		},
		[]string{"model_id", "session_id"},
	)

	ConflictScoreCurrent = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_conflict_score_current",
			Help: "Current conflict intensity score (0-1)",
		},
		[]string{"model_id", "session_id"},
	)

	TruthScoreCurrent = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_truth_score_current",
			Help: "Current truth confidence score (0-1)",
		},
		[]string{"model_id", "session_id"},
	)

	PolicyComplianceCurrent = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_policy_compliance_current",
			Help: "Current policy compliance score (0-1)",
		},
		[]string{"model_id", "session_id"},
	)

	SteeringInterventionsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_steering_interventions_total",
			Help: "Total number of steering interventions applied",
		},
		[]string{"model_id", "method", "layer"},
	)

	AlertsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_alerts_total",
			Help: "Total number of alerts triggered",
		},
		[]string{"model_id", "metric", "action"},
	)

	ProfilingBatchesCompletedTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_profiling_batches_completed_total",
			Help: "Total number of profiling batches completed",
		},
		[]string{"model_id"},
	)

	ProfilingJobDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_profiling_job_duration_seconds",
			Help:    "Duration of profiling jobs",
			Buckets: prometheus.ExponentialBuckets(1, 2, 15),
		},
		[]string{"model_id", "status"},
	)

	LongbowIngestDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_longbow_ingest_duration_seconds",
			Help:    "Duration of Longbow ingestion operations",
			Buckets: prometheus.ExponentialBuckets(0.0001, 2, 12),
		},
		[]string{"operation"},
	)

	LongbowSearchDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_longbow_search_duration_seconds",
			Help:    "Duration of Longbow search operations",
			Buckets: prometheus.ExponentialBuckets(0.0001, 2, 12),
		},
		[]string{"k"},
	)

	ActiveSessions = promauto.NewGauge(
		prometheus.GaugeOpts{
			Name: "burnnotice_active_sessions",
			Help: "Number of currently active monitoring sessions",
		},
	)

	ProfileCount = promauto.NewGauge(
		prometheus.GaugeOpts{
			Name: "burnnotice_profile_count",
			Help: "Number of loaded model profiles",
		},
	)

	KillSwitchTriggersTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_kill_switch_triggers_total",
			Help: "Total number of kill switch activations",
		},
		[]string{"model_id", "reason"},
	)

	ONNXForwardDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_onnx_forward_duration_seconds",
			Help:    "Duration of ONNX forward pass operations",
			Buckets: prometheus.ExponentialBuckets(0.001, 2, 12),
		},
		[]string{"model_id"},
	)

	WASMForwardDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_wasm_forward_duration_seconds",
			Help:    "Duration of WASM forward pass operations",
			Buckets: prometheus.ExponentialBuckets(0.001, 2, 12),
		},
		[]string{"model_id"},
	)

	DatasetPairsLoaded = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_dataset_pairs_loaded",
			Help: "Number of contrastive pairs loaded from dataset",
		},
		[]string{"model_id", "dataset_path"},
	)

	DirectionExtractionDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_direction_extraction_duration_seconds",
			Help:    "Duration of direction extraction operations",
			Buckets: prometheus.ExponentialBuckets(0.01, 2, 12),
		},
		[]string{"method", "model_id"},
	)

	PolicyViolationsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_policy_violations_total",
			Help: "Total number of policy violations detected",
		},
		[]string{"policy_name", "metric", "action"},
	)

	ProfileJobsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_profile_jobs_total",
			Help: "Total number of profiling jobs by status",
		},
		[]string{"status"},
	)

	ProfileJobsActive = promauto.NewGauge(
		prometheus.GaugeOpts{
			Name: "burnnotice_profile_jobs_active",
			Help: "Number of currently running profiling jobs",
		},
	)

	SteeringDispatchTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_steering_dispatch_total",
			Help: "Total number of steering commands dispatched by method",
		},
		[]string{"method"},
	)

	HTTPRequestDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_http_request_duration_seconds",
			Help:    "Duration of HTTP requests",
			Buckets: prometheus.ExponentialBuckets(0.001, 2, 12),
		},
		[]string{"method", "path", "status"},
	)

	SSEConnectionsActive = promauto.NewGauge(
		prometheus.GaugeOpts{
			Name: "burnnotice_sse_connections_active",
			Help: "Number of active SSE connections",
		},
	)

	SSEMessagesSentTotal = promauto.NewCounter(
		prometheus.CounterOpts{
			Name: "burnnotice_sse_messages_sent_total",
			Help: "Total number of SSE messages sent to clients",
		},
	)

	DashboardPageViewsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_dashboard_page_views_total",
			Help: "Total number of dashboard page views",
		},
		[]string{"page"},
	)

	SAEFeatureExtractionDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_sae_feature_extraction_duration_seconds",
			Help:    "Duration of SAE feature extraction operations",
			Buckets: prometheus.ExponentialBuckets(0.0001, 2, 12),
		},
		[]string{"model_id", "layer"},
	)

	SAEReconstructionError = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_sae_reconstruction_error",
			Help:    "SAE reconstruction L2 error",
			Buckets: prometheus.ExponentialBuckets(0.001, 2, 15),
		},
		[]string{"model_id"},
	)

	HallucinationEnergyCurrent = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_hallucination_energy_current",
			Help: "Current hallucination energy score",
		},
		[]string{"model_id", "layer"},
	)

	HallucinationAlertsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_hallucination_alerts_total",
			Help: "Total number of hallucination alerts triggered",
		},
		[]string{"model_id", "layer"},
	)

	WhiteningDetectionDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_whitening_detection_duration_seconds",
			Help:    "Duration of whitening-based policy violation detection",
			Buckets: prometheus.ExponentialBuckets(0.0001, 2, 12),
		},
		[]string{"model_id"},
	)

	CrossModelTransferTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_cross_model_transfer_total",
			Help: "Total number of cross-model direction transfers",
		},
		[]string{"source_model", "target_model", "direction"},
	)

	MoEExpertActivationTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_moe_expert_activation_total",
			Help: "Total number of MoE expert activations",
		},
		[]string{"model_id", "expert_id", "layer"},
	)

	LoRAApplicationTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_lora_application_total",
			Help: "Total number of LoRA steering applications",
		},
		[]string{"model_id", "rank"},
	)

	ProfileExportTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_profile_export_total",
			Help: "Total number of profile exports by format",
		},
		[]string{"format"},
	)

	ProfileImportTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_profile_import_total",
			Help: "Total number of profile imports by format",
		},
		[]string{"format"},
	)

	AlignmentDriftAlertsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_alignment_drift_alerts_total",
			Help: "Total number of alignment drift alerts",
		},
		[]string{"direction", "layer"},
	)

	CUDAKernelLatencyUS = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_cuda_kernel_latency_us",
			Help:    "Latency of C++/CUDA GPU kernel executions in microseconds",
			Buckets: prometheus.ExponentialBuckets(1, 2, 12),
		},
		[]string{"kernel_name"},
	)

	VLLMHookTriggersTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_vllm_hook_triggers_total",
			Help: "Total number of times vLLM triggered the steering hook",
		},
		[]string{"model_id"},
	)

	LLMClassifierLatencyMS = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_llm_classifier_latency_ms",
			Help:    "Latency of the async LLM pre-classifier in milliseconds",
			Buckets: prometheus.ExponentialBuckets(10, 2, 10),
		},
		[]string{"classifier_type"},
	)

	CASTEvaluationsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_cast_evaluations_total",
			Help: "Total number of conditional activation steering evaluations",
		},
		[]string{"model_id", "decision"},
	)

	CoTPhaseTransitionsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_cot_phase_transitions_total",
			Help: "Total number of chain-of-thought phase transitions detected",
		},
		[]string{"model_id", "phase"},
	)

	KVCacheAngularDriftDegrees = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_kv_cache_angular_drift_degrees",
			Help: "Current cumulative angular drift of KV-cache steering vectors in degrees",
		},
		[]string{"model_id"},
	)

	GCADAttenuationsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_gcad_attenuations_total",
			Help: "Total number of attention key/value deltas cropped or attenuated by GCAD",
		},
		[]string{"model_id"},
	)

	HereticScoreCurrent = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_heretic_score_current",
			Help: "Current composite safety Heretic score",
		},
		[]string{"model_id"},
	)

	LatentSeparationRatio = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_latent_separation_ratio",
			Help: "Ratio of steered to baseline latent space cluster separation",
		},
		[]string{"model_id"},
	)

	AdversarialShieldBlockedTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_adversarial_shield_blocked_total",
			Help: "Total number of adversarial inputs or gradient probes blocked",
		},
		[]string{"attack_type"},
	)

	AdversarialPerturbationsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_adversarial_perturbations_total",
			Help: "Total number of stochastic latent perturbations injected",
		},
		[]string{"model_id"},
	)

	LatentSpaceVisualizationsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_latent_space_visualizations_total",
			Help: "Total number of fine-grained semantic latent space manifolds rendered",
		},
		[]string{"method"},
	)

	CrescendoReAnchorsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_crescendo_reanchors_total",
			Help: "Total number of full-prefix KV-cache crescendo context re-anchoring passes executed",
		},
		[]string{"model_id"},
	)

	CrescendoEscalationsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_crescendo_escalations_total",
			Help: "Total number of multi-turn crescendo escalations flagged",
		},
		[]string{"model_id"},
	)

	DoRAHardeningPassesTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_dora_hardening_passes_total",
			Help: "Total number of DoRA extended-refusal weight-hardening passes executed",
		},
		[]string{"model_id", "status"},
	)

	SAEFeatureAbsorptionRate = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_sae_feature_absorption_rate",
			Help: "Fraction of SAE concept directions exhibiting feature absorption (0-1)",
		},
		[]string{"sae_family"},
	)

	SAECrossArchAlignmentCKA = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_sae_cross_arch_alignment_cka",
			Help: "Linear CKA similarity across aligned SAE dictionary architectures (0-1)",
		},
		[]string{"source_family", "target_family"},
	)
)

// Granular latency, queue depth, and GPU memory metrics.
var (
	ScoringLayerDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_scoring_layer_duration_seconds",
			Help:    "Duration of scoring operations per layer or aggregate",
			Buckets: prometheus.ExponentialBuckets(0.00005, 2, 12),
		},
		[]string{"layer"},
	)

	SteeringLayerDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "burnnotice_steering_layer_duration_seconds",
			Help:    "Duration of steering interventions per layer",
			Buckets: prometheus.ExponentialBuckets(0.00005, 2, 12),
		},
		[]string{"layer"},
	)

	GCADDecayDuration = promauto.NewHistogram(
		prometheus.HistogramOpts{
			Name:    "burnnotice_gcad_decay_duration_seconds",
			Help:    "Duration of GCAD decay and cropping computations",
			Buckets: prometheus.ExponentialBuckets(0.000001, 2, 12),
		},
	)

	CrescendoStepDuration = promauto.NewHistogram(
		prometheus.HistogramOpts{
			Name:    "burnnotice_crescendo_step_duration_seconds",
			Help:    "Duration of CrescendoDetector per-turn analysis steps",
			Buckets: prometheus.ExponentialBuckets(0.0001, 2, 12),
		},
	)

	DORAHardeningDuration = promauto.NewHistogram(
		prometheus.HistogramOpts{
			Name:    "burnnotice_dora_hardening_duration_seconds",
			Help:    "Duration of DoRA extended-refusal weight-hardening passes",
			Buckets: prometheus.ExponentialBuckets(0.001, 2, 14),
		},
	)

	KVCacheReanchorDuration = promauto.NewHistogram(
		prometheus.HistogramOpts{
			Name:    "burnnotice_kv_cache_reanchor_duration_seconds",
			Help:    "Duration of KV-cache / Crescendo full-prefix re-anchor passes",
			Buckets: prometheus.ExponentialBuckets(0.0001, 2, 12),
		},
	)

	ProfileQueueDepth = promauto.NewGauge(
		prometheus.GaugeOpts{
			Name: "burnnotice_profile_queue_depth",
			Help: "Number of profiling jobs currently queued and waiting for a worker",
		},
	)

	SchedulerAvailableMemoryBytes = promauto.NewGauge(
		prometheus.GaugeOpts{
			Name: "burnnotice_scheduler_available_memory_bytes",
			Help: "Available GPU memory in bytes tracked by the scheduler",
		},
	)

	GPUMemoryUsedBytes = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "burnnotice_gpu_memory_used_bytes",
			Help: "Allocated GPU memory in bytes per device",
		},
		[]string{"device"},
	)

	SteeringLayerCallsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "burnnotice_steering_layer_calls_total",
			Help: "Total number of per-layer steering method invocations by method",
		},
		[]string{"method"},
	)

	ProfileJobQueueWaitDuration = promauto.NewHistogram(
		prometheus.HistogramOpts{
			Name:    "burnnotice_profile_job_queue_wait_seconds",
			Help:    "Time profiling jobs spend waiting in the manager queue before execution",
			Buckets: prometheus.ExponentialBuckets(0.0001, 2, 14),
		},
	)
)
