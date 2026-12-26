package longbow

import (
	"context"
	"testing"
	"time"

	"burnnotice/internal/resilience"

	"github.com/apache/arrow-go/v18/arrow/flight"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type failingFlightServer struct {
	flight.BaseFlightServer
}

func (s *failingFlightServer) DoPut(stream flight.FlightService_DoPutServer) error {
	// Consume until error or EOF; return Unavailable so DoPut writer fails or smart client fails.
	if _, err := stream.Recv(); err != nil {
		return status.Error(codes.Unavailable, "server unavailable")
	}
	return status.Error(codes.Unavailable, "server unavailable")
}

func (s *failingFlightServer) DoGet(*flight.Ticket, flight.FlightService_DoGetServer) error {
	return status.Error(codes.Unavailable, "server unavailable")
}

func (s *failingFlightServer) DoAction(*flight.Action, flight.FlightService_DoActionServer) error {
	return status.Error(codes.Unavailable, "server unavailable")
}

func startFailingFlightServer(t *testing.T) string {
	t.Helper()
	srv := flight.NewServerWithMiddleware(nil)
	srv.RegisterFlightService(&failingFlightServer{})
	if err := srv.Init("127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	go func() { _ = srv.Serve() }()
	t.Cleanup(srv.Shutdown)
	return srv.Addr().String()
}

func openTestBreaker() *resilience.CircuitBreaker {
	b := resilience.NewCircuitBreaker(1, time.Hour)
	b.RecordFailure()
	return b
}

func TestLongbow_MeshUnreachableGracefulDegradation(t *testing.T) {
	c := NewClient(Config{Addr: "127.0.0.1:1", Dim: 2})
	t.Cleanup(func() { _ = c.Close() })
	ctx := context.Background()
	if err := c.Ingest(ctx, [][]float32{{1, 0}, {0, 1}}, []uint64{1, 2}); err != nil {
		t.Fatalf("fallback Ingest: %v", err)
	}
	if !c.IsFallbackActive() {
		t.Fatal("expected fallback mode when mesh unreachable")
	}
	got, err := c.Query(ctx, []uint64{1, 2})
	if err != nil || len(got) != 2 {
		t.Errorf("fallback Query = %v, %v", got, err)
	}
	ids, _, err := c.Search(ctx, []float32{1, 0}, 1)
	if err != nil || len(ids) != 1 || ids[0] != 1 {
		t.Errorf("fallback Search = %v, %v", ids, err)
	}
}

func TestLongbow_FlightErrorsAndBreakerOpenFallback(t *testing.T) {
	addr := startFailingFlightServer(t)
	ctx := context.Background()

	// Ingest DoPut error triggers breaker RecordFailure + local fallback.
	cPut := newFlightClient(t, addr, 2)
	if err := cPut.Ingest(ctx, [][]float32{{1, 0}}, []uint64{1}); err != nil {
		t.Errorf("Ingest should fall back cleanly on DoPut error: %v", err)
	}

	// Query DoGet error triggers breaker RecordFailure + local fallback.
	cGet := newFlightClient(t, addr, 2)
	if _, err := cGet.Query(ctx, []uint64{1}); err != nil {
		t.Errorf("Query should fall back cleanly on DoGet error: %v", err)
	}

	// Search DoAction error triggers breaker RecordFailure + local fallback.
	cSearch := newFlightClient(t, addr, 2)
	if _, _, err := cSearch.Search(ctx, []float32{1, 0}, 1); err != nil {
		t.Errorf("Search should fall back cleanly on DoAction error: %v", err)
	}

	// Pre-open breaker paths skip Flight and use local fallback directly.
	cOpenPut := newFlightClient(t, addr, 2)
	cOpenPut.breaker = openTestBreaker()
	if err := cOpenPut.Ingest(ctx, [][]float32{{1, 0}}, []uint64{9}); err != nil {
		t.Errorf("breaker-open Ingest: %v", err)
	}

	cOpenGet := newFlightClient(t, addr, 2)
	cOpenGet.breaker = openTestBreaker()
	if _, err := cOpenGet.Query(ctx, []uint64{9}); err != nil {
		t.Errorf("breaker-open Query: %v", err)
	}

	cOpenSearch := newFlightClient(t, addr, 2)
	cOpenSearch.breaker = openTestBreaker()
	if _, _, err := cOpenSearch.Search(ctx, []float32{1, 0}, 1); err != nil {
		t.Errorf("breaker-open Search: %v", err)
	}
}
