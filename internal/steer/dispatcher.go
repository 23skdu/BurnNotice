package steer

import (
	"context"
	"math"
	"strconv"
	"time"

	"burnnotice/internal/metrics"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

var steerTracer = otel.Tracer("burnnotice/internal/steer")

func traceSpanAttrs(turnIndex int) []trace.SpanStartOption {
	return []trace.SpanStartOption{trace.WithAttributes(attribute.Int("turn_index", turnIndex))}
}

// Dispatcher routes steering commands to the appropriate method.
type Dispatcher struct {
	TargetLayers map[int]bool
	Methods      map[int]Method
}

// NewDispatcher creates a dispatcher with the given target layers and per-layer methods.
func NewDispatcher(layers []int, methods map[int]Method) *Dispatcher {
	layerSet := make(map[int]bool, len(layers))
	for _, l := range layers {
		layerSet[l] = true
	}
	return &Dispatcher{
		TargetLayers: layerSet,
		Methods:      methods,
	}
}

// Apply routes the activation through the correct steering method for the given layer.
func (d *Dispatcher) Apply(layerIdx int, activation, direction []float64, strength float64) []float64 {
	if !metrics.HotPathSampler.ShouldSample() {
		return d.apply(layerIdx, activation, direction, strength)
	}

	start := time.Now()
	_, span := steerTracer.Start(context.Background(), "steer.dispatch_layer",
		trace.WithAttributes(attribute.Int("layer", layerIdx)))
	out := d.apply(layerIdx, activation, direction, strength)
	span.End()

	method, ok := d.Methods[layerIdx]
	if !ok {
		method = MethodAddition
	}
	metrics.SteeringLayerDuration.WithLabelValues(strconv.Itoa(layerIdx)).Observe(time.Since(start).Seconds())
	metrics.SteeringLayerCallsTotal.WithLabelValues(methodLabel(method)).Inc()
	metrics.SteeringDispatchTotal.WithLabelValues(methodLabel(method)).Inc()
	return out
}

func methodLabel(m Method) string {
	switch m {
	case MethodAddition:
		return "addition"
	case MethodAngular:
		return "angular"
	case MethodSelective:
		return "selective"
	case MethodAblation:
		return "ablation"
	case MethodNormPreserving:
		return "norm_preserving"
	case MethodBiprojection:
		return "biprojection"
	default:
		return "unknown"
	}
}

func (d *Dispatcher) apply(layerIdx int, activation, direction []float64, strength float64) []float64 {
	if !d.TargetLayers[layerIdx] {
		return activation
	}
	method, ok := d.Methods[layerIdx]
	if !ok {
		method = MethodAddition
	}
	switch method {
	case MethodAddition:
		return ActAdd(activation, direction, strength)
	case MethodAngular:
		return Angular(activation, direction, strength)
	case MethodAblation:
		return Ablate(activation, direction)
	case MethodSelective:
		// Selective steering: dynamically check alignment projection along direction
		// direction is assumed to be the difference vector (truth - deception)
		v := normalizeVec(direction)
		proj := vecDot(activation, v)
		if proj >= 0 {
			// Compliant / not leaning towards deception, do not steer
			return activation
		}
		clamped := proj
		if clamped < -1 {
			clamped = -1
		}
		if clamped > 1 {
			clamped = 1
		}
		// Calculate the steering angle theta based on how far it is unaligned
		theta := strength * math.Asin(-clamped)
		return rotate2D(activation, v, theta)
	default:
		return activation
	}
}
