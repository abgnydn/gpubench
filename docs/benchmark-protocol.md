# WebGPU benchmark protocol (working note, private draft)

## Current implemented measurements (source of truth: `src/lib/benchmark-runner.ts`)
- Protocol version: `BENCH_PROTOCOL_VERSION = 2` (stored with every run).
- Adapter: `requestAdapter({ powerPreference: "high-performance" })`; fallback adapters are rejected
  (`isFallbackAdapter`) and device-lost / uncaptured errors / validation or OOM error scopes mark
  the result invalid.
- Inputs: `random-floats` uniform in [-1, 1] via `crypto.getRandomValues`; or `random-seeds` u32.
- Warm-up: `warmupIterations` single dispatches, each synchronized with `queue.onSubmittedWorkDone()`.
- Timed samples:
  - per-submit protocol (v1-comparable): `benchmarkIterations` single dispatches, each timed with
    `performance.now()` around encode+submit+`onSubmittedWorkDone()` (includes browser/driver submit overhead).
  - batched protocol: `BATCH_ITERATIONS = 5` submits of `BATCH_SIZE = 8` dispatches sharing one command
    buffer; reported per-dispatch time = elapsed / 8.
- Reported metrics: mean/min/max/stdDev of per-submit times; mean of batched times; throughput =
  round(1000 / mean) per second (per-submit and batched). Median and coefficient of variation are
  computed for validity gating (CV <= 0.5 for both per-submit and batched samples).
- Correctness gate (added in B1 private candidate): read back output buffer and compare sampled
  indices against independent CPU f32 reference implementations for all six workloads; non-finite
  output, reference mismatch, unchecked workload, invalid or unstable timing, device loss,
  uncaptured error, validation/OOM scope error -> `valid: false`, `throughput: null`, with an
  `invalidReason`; invalid results are not submitted and are rendered as Inconclusive (never 0).
- Composite score (UI): geometric mean of per-submit throughput over valid workloads only; UI shows
  `N/M valid workloads` when partial.

## Known limits / gaps (honest)
- Timings are wall-clock around submission and queue completion, not disjoint GPU timestamp queries;
  compile/pipeline creation happens before timing but not separately reported.
- Correctness samples 3 population indices (`0`, `pop/2`, `pop-1`) with f32 tolerances; not exhaustive
  verification of every output element, and not yet run on a real GPU adapter in this private work.
- No cross-browser/adapters normalization; per-submit throughput is dominated by submit overhead on
  fast GPUs (documented in README); batched metric is reported alongside but composite score uses
  per-submit for historical comparability.
- Compile-time and warm-up duration are not stored with the run; provenance currently stores GPU
  vendor/arch/limits, browser/OS, backend, bench_version, and raw per-benchmark stats.
- No adaptive retry on unstable samples; unstable runs are marked invalid instead.
