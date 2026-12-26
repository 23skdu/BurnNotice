package longbow

import (
	"context"
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/apache/arrow-go/v18/arrow/flight"
)

type stubFlightServer struct {
	flight.BaseFlightServer
}

func (s *stubFlightServer) DoPut(stream flight.FlightService_DoPutServer) error {
	for {
		if _, err := stream.Recv(); err != nil {
			if errors.Is(err, io.EOF) {
				return stream.Send(&flight.PutResult{})
			}
			return err
		}
	}
}

func (s *stubFlightServer) DoGet(*flight.Ticket, flight.FlightService_DoGetServer) error {
	return nil
}

func (s *stubFlightServer) DoAction(*flight.Action, flight.FlightService_DoActionServer) error {
	return nil
}

func startStubFlightServer(t *testing.T) string {
	t.Helper()
	srv := flight.NewServerWithMiddleware(nil)
	srv.RegisterFlightService(&stubFlightServer{})
	if err := srv.Init("127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	go func() { _ = srv.Serve() }()
	t.Cleanup(srv.Shutdown)
	return srv.Addr().String()
}

func newFlightClient(t *testing.T, addr string, dim int) *Client {
	t.Helper()
	c := NewClient(Config{Dim: dim, Addr: addr})
	if c.IsFallbackActive() || c.sc == nil {
		t.Fatalf("expected connected SmartClient, fallback=%v sc=%v", c.IsFallbackActive(), c.sc)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c
}

func TestCoverage_FlightBackendPaths(t *testing.T) {
	addr := startStubFlightServer(t)
	ctx := context.Background()

	// Invalid Arrow dimension is rejected before building the record batch.
	zeroDim := newFlightClient(t, addr, 0)
	if err := zeroDim.Ingest(ctx, [][]float32{{1, 2}}, []uint64{1}); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Errorf("Ingest zero dimension = %v", err)
	}

	if err := newFlightClient(t, addr, 2).Ingest(ctx, [][]float32{{1, 2}}, []uint64{1}); err != nil {
		t.Errorf("Ingest via Flight = %v", err)
	}
	if _, err := newFlightClient(t, addr, 2).Query(ctx, []uint64{1}); err != nil {
		t.Errorf("Query via Flight = %v", err)
	}
	if _, _, err := newFlightClient(t, addr, 2).Search(ctx, []float32{1, 2}, 1); err != nil {
		t.Errorf("Search via Flight = %v", err)
	}
}

func TestCoverage_SQLiteErrorPaths(t *testing.T) {
	c := NewClient(Config{Dim: 2, Backend: "sqlite", Addr: "file:" + t.TempDir() + "/cov.db"})
	t.Cleanup(func() { _ = c.Close() })
	ctx := context.Background()

	// A CHECK constraint failure is surfaced as an insert error.
	if _, err := c.db.Exec(`DROP TABLE vectors`); err != nil {
		t.Fatal(err)
	}
	if _, err := c.db.Exec(`CREATE TABLE vectors (id INTEGER PRIMARY KEY, vector BLOB NOT NULL, dim INTEGER CHECK(dim > 10))`); err != nil {
		t.Fatal(err)
	}
	if err := c.Ingest(ctx, [][]float32{{1, 2}}, []uint64{1}); err == nil || !strings.Contains(err.Error(), "insert id 1") {
		t.Errorf("ingestSQLite insert error = %v", err)
	}

	// A negative ID cannot be scanned into the uint64 row ID column.
	if _, err := c.db.Exec(`DROP TABLE vectors`); err != nil {
		t.Fatal(err)
	}
	if _, err := c.db.Exec(`CREATE TABLE vectors (id INTEGER PRIMARY KEY, vector BLOB NOT NULL, dim INTEGER)`); err != nil {
		t.Fatal(err)
	}
	if _, err := c.db.Exec(`INSERT INTO vectors (id, vector, dim) VALUES (?, ?, ?)`, -1, serializeFloats([]float32{1, 2}), 2); err != nil {
		t.Fatal(err)
	}
	if _, _, err := c.Search(ctx, []float32{1, 2}, 1); err == nil || !strings.Contains(err.Error(), "scan:") {
		t.Errorf("searchSQLite scan error = %v", err)
	}
}
