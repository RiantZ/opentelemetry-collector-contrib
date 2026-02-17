// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

package ottl

// This test explains why the first Execute() call on a parsed OTTL statement
// is ~200x slower than subsequent calls (~50µs vs ~250ns).
//
// Run in isolation to observe the full cold start:
//
//	go test -v -run TestColdStartExplained -count=1 .
//
// Root causes demonstrated:
//
//  1. Demand paging: the OS loads closure code pages into RAM on first access.
//     First call triggers ~5 minor page faults; all subsequent calls trigger 0.
//
//  2. CPU cache hierarchy: after pages are loaded, L1/L2/L3 cache warming
//     explains the progressive speedup (~500ns → 250ns) and the partial
//     regression (~5µs) after cache pollution.
//
//  3. The overhead is per-code-path, not per-statement-instance: a second
//     independently-parsed statement is immediately fast because it shares
//     the same compiled code pages.

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math/rand"
	"runtime"
	"syscall"
	"testing"
	"time"

	"go.opentelemetry.io/collector/component/componenttest"
)

// ---------------------------------------------------------------------------
// Test infrastructure
// ---------------------------------------------------------------------------

type benchContext struct {
	intValue    int64
	intStatus   int64
	boolEnabled bool
}

// Custom enum values matching the Rust benchmark
const (
	benchStatusOK    Enum = 200
	benchStatusError Enum = 10000000
)

// benchSymbolTable maps enum symbols to their values
var benchSymbolTable = map[EnumSymbol]Enum{
	"STATUS_OK":    benchStatusOK,
	"STATUS_ERROR": benchStatusError,
}

// benchParseEnum parses enum symbols for the benchmark
func benchParseEnum(val *EnumSymbol) (*Enum, error) {
	if val != nil {
		if enum, ok := benchSymbolTable[*val]; ok {
			return &enum, nil
		}
	}
	return nil, nil
}

//go:noinline
func benchParsePath(p Path[*benchContext]) (GetSetter[*benchContext], error) {
	if p == nil {
		return nil, nil
	}
	var segments []string
	for current := p; current != nil; current = current.Next() {
		segments = append(segments, current.Name())
	}
	if len(segments) >= 3 && segments[0] == "my" {
		segment, field := segments[1], segments[2]
		switch {
		case segment == "int" && field == "value":
			return &StandardGetSetter[*benchContext]{
				Getter: func(_ context.Context, tCtx *benchContext) (any, error) { return tCtx.intValue, nil },
				Setter: func(_ context.Context, tCtx *benchContext, val any) error {
					if v, ok := val.(int64); ok {
						tCtx.intValue = v
					}
					return nil
				},
			}, nil
		case segment == "int" && field == "status":
			return &StandardGetSetter[*benchContext]{
				Getter: func(_ context.Context, tCtx *benchContext) (any, error) { return tCtx.intStatus, nil },
				Setter: func(_ context.Context, tCtx *benchContext, val any) error {
					if v, ok := val.(int64); ok {
						tCtx.intStatus = v
					}
					return nil
				},
			}, nil
		case segment == "bool" && field == "enabled":
			return &StandardGetSetter[*benchContext]{
				Getter: func(_ context.Context, tCtx *benchContext) (any, error) { return tCtx.boolEnabled, nil },
				Setter: func(_ context.Context, tCtx *benchContext, val any) error {
					if v, ok := val.(bool); ok {
						tCtx.boolEnabled = v
					}
					return nil
				},
			}, nil
		}
	}
	return &StandardGetSetter[*benchContext]{
		Getter: func(_ context.Context, _ *benchContext) (any, error) { return nil, nil },
		Setter: func(_ context.Context, _ *benchContext, _ any) error { return nil },
	}, nil
}

// setArguments holds arguments for the "set" editor function
type setArguments struct {
	Target Setter[*benchContext] `ottlarg:"0"`
	Value  Getter[*benchContext] `ottlarg:"1"`
}

// createSetFactory creates a "set" editor factory
//
//go:noinline
func createSetFactory() Factory[*benchContext] {
	return NewFactory("set", &setArguments{},
		func(_ FunctionContext, args Arguments) (ExprFunc[*benchContext], error) {
			setArgs := args.(*setArguments)
			return func(ctx context.Context, tCtx *benchContext) (any, error) {
				val, err := setArgs.Value.Get(ctx, tCtx)
				if err != nil {
					return nil, err
				}
				return nil, setArgs.Target.Set(ctx, tCtx, val)
			}, nil
		},
	)
}

const benchExpression = `set(my.int.value, my.int.status + 100) where ` +
	`(my.int.status == STATUS_OK or my.int.status < STATUS_ERROR) and my.bool.enabled == true`

func parseBenchStatement(t *testing.T) *Statement[*benchContext] {
	t.Helper()
	parser, err := NewParser(
		CreateFactoryMap(createSetFactory()),
		benchParsePath,
		componenttest.NewNopTelemetrySettings(),
		WithEnumParser[*benchContext](benchParseEnum),
	)
	if err != nil {
		t.Fatal(err)
	}
	stmts, err := parser.ParseStatements([]string{benchExpression})
	if err != nil {
		t.Fatal(err)
	}
	return stmts[0]
}

// measureExecute runs stmt.Execute once and returns its duration and the number
// of minor page faults observed during the call.
type execResult struct {
	duration time.Duration
	faults   int64
}

func measureExecute(stmt *Statement[*benchContext], tCtx *benchContext, ctx context.Context) execResult {
	tCtx.intValue = 0
	tCtx.intStatus = int64(rand.Int() % 1000000)

	var ruBefore, ruAfter syscall.Rusage
	syscall.Getrusage(syscall.RUSAGE_SELF, &ruBefore)
	start := time.Now()
	_, _, _ = stmt.Execute(ctx, tCtx)
	d := time.Since(start)
	syscall.Getrusage(syscall.RUSAGE_SELF, &ruAfter)

	return execResult{d, ruAfter.Minflt - ruBefore.Minflt}
}

// polluteAllCaches scans buf (should be >L3/SLC size) with read+write to evict
// cached data and instruction lines, then runs diverse code paths.
//
//go:noinline
func polluteAllCaches(buf []byte) {
	var sink byte
	for i := range buf {
		buf[i] = byte(i*7 + 3)
		sink ^= buf[i]
	}
	_ = sink
	for j := range 200 {
		h := sha256.New()
		h.Write(buf[j*1000 : j*1000+1000])
		_ = h.Sum(nil)
		b, _ := json.Marshal(map[string]any{"k": j, "n": map[string]any{"a": float64(j), "b": true}})
		_ = fmt.Sprintf("%d %s", j, string(b))
	}
}

// TestExecuteComplexRealistic tests parsing and executing a complex OTTL expression.
// This is equivalent to the Rust bench_execute_complex_realistic benchmark.
//
// Expression: set(my.int.value, 100) where (my.int.status == STATUS_OK or my.int.status < STATUS_ERROR) and my.bool.enabled
//
// The test measures:
// - Parsing time (once, not part of the loop)
// - Execution time per iteration
func TestExecuteComplexRealistic(t *testing.T) {

	settings := componenttest.NewNopTelemetrySettings()

	// Create the parser with the set function, custom path parser, and custom enum parser
	parser, err := NewParser(
		CreateFactoryMap(createSetFactory()),
		benchParsePath,
		settings,
		WithEnumParser[*benchContext](benchParseEnum),
	)
	if err != nil {
		t.Fatalf("failed to create parser: %v", err)
	}

	// Parse the complex expression - similar to the Rust benchmark expression
	// Note: OTTL requires explicit comparison for boolean paths, so we use "== true"
	expression := `set(my.int.value, my.int.status + 100) where (my.int.status == STATUS_OK or my.int.status < STATUS_ERROR) and my.bool.enabled == true`

	statements, err := parser.ParseStatements([]string{expression})
	if err != nil {
		t.Fatalf("failed to parse statement: %v", err)
	}

	if len(statements) != 1 {
		t.Fatalf("expected 1 statement, got %d", len(statements))
	}

	statement := statements[0]

	// Create the test context with test values
	// intStatus = 42 (which is less than STATUS_ERROR=500, so condition should pass)
	// boolEnabled = true (so the AND condition passes)
	tCtx := &benchContext{
		intValue:    0,
		intStatus:   42, // Similar to Rust: returns 42 for int paths
		boolEnabled: true,
	}

	ctx := context.Background()

	fmt.Printf("***********<warm up the cache>*************\n")
	for i := 0; i < 10; i++ {
		start := time.Now()

		tCtx.intValue = 0
		tCtx.intStatus = int64(rand.Int() % 1000000)

		v1, v2, err := statement.Execute(ctx, tCtx)
		if err != nil {
			t.Fatalf("execution failed with error: %v %v %v", err, v1, v2)
		}

		if tCtx.intValue != (tCtx.intStatus + 100) {
			t.Fatalf("execution failed with wrong values: %v!=%v %v %v iteration %v", tCtx.intValue, tCtx.intStatus, v1, v2, i)
		}
		elapsed := time.Since(start)
		fmt.Printf("Iterations: %d, Time: %v\n", i, elapsed)
		//WARNING:AZH: to reduce performance 100x - uncomment sleep ;)
		//time.Sleep(100 * time.Millisecond)
	}

	//pollutionBuf := make([]byte, 64*1024*1024)
	//runtime.GC()
	//polluteAllCaches(pollutionBuf)
	//WARNING:AZH: to reduce performance 100x - uncomment sleep ;)
	//time.Sleep(2 * time.Second)

	// Run the test
	start := time.Now()

	tCtx.intValue = 0
	tCtx.intStatus = int64(rand.Int() % 1000000)

	v1, v2, err := statement.Execute(ctx, tCtx)
	if err != nil {
		t.Fatalf("execution failed with error: %v %v %v", err, v1, v2)
	}

	if tCtx.intValue != (tCtx.intStatus + 100) {
		t.Fatalf("execution failed with wrong values: %v!=%v %v %v", tCtx.intValue, tCtx.intStatus, v1, v2)
	}

	fmt.Printf("Time used for last evaluation: %v ", time.Since(start))
}

func TestColdStartExplained(t *testing.T) {
	stmt1 := parseBenchStatement(t)
	tCtx := &benchContext{intValue: 0, intStatus: 42, boolEnabled: true}
	ctx := context.Background()

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	log := func(label string, r execResult) {
		fmt.Printf("%-45s time=%8v  page_faults=%d\n", label, r.duration, r.faults)
	}

	// 1. Demand paging: first call triggers minor page faults.
	//    The OS loads closure code pages + itab data pages into RAM.
	//    Expect: ~50µs, ~3-5 faults.
	fmt.Printf("--- 1. Demand paging (first call ever) ---\n")
	log("cold start", measureExecute(stmt1, tCtx, ctx))

	// 2. Steady state: pages are loaded, caches are warm.
	//    Expect: ~250ns, 0 faults.
	fmt.Printf("--- 2. Steady state ---\n")
	for range 5 {
		log("warm", measureExecute(stmt1, tCtx, ctx))
	}

	// 3. Cache hierarchy: pollute L1/L2/L3 with 64MB of data + diverse code,
	//    then measure. Pages are still mapped so 0 faults, but cache lines
	//    must be re-fetched from RAM → partial regression (~5µs, not ~50µs).
	fmt.Printf("--- 3. Cache hierarchy (64MB pollution) ---\n")
	pollutionBuf := make([]byte, 64*1024*1024)
	runtime.GC()
	polluteAllCaches(pollutionBuf)
	log("after cache pollution", measureExecute(stmt1, tCtx, ctx))
	log("re-warmed", measureExecute(stmt1, tCtx, ctx))

	// 4. Per-code-path: a separately-parsed statement using the same expression
	//    is immediately fast because it shares the same compiled code pages.
	//    Expect: ~250ns, 0 faults.
	fmt.Printf("--- 4. Per-code-path (second statement) ---\n")
	stmt2 := parseBenchStatement(t)
	log("stmt2 first call (same code pages)", measureExecute(stmt2, tCtx, ctx))
}
