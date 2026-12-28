export interface BenchmarkConfig {
  name: string;
  shader: string;
  populationSize: number;
  /** Elements per individual in the input buffer (4 for n-body, 1 minimum). */
  dimensions: number;
  /** Uniform buffer contents, e.g. [pop, dim] or [pop, genomeSize, steps].
   *  Must match the shader's params layout — nothing is inferred from the
   *  shader source. */
  params: number[];
  /** "random-floats": f32 in [-1, 1]. "random-seeds": u32 PRNG seeds. */
  input: "random-floats" | "random-seeds";
  warmupIterations: number;
  benchmarkIterations: number;
}

export interface BenchmarkResult {
  name: string;
  /** Dispatches/sec with one dispatch per submit (v1 protocol — includes
   *  per-submit browser/driver overhead; comparable with historical data). */
  throughput: number | null;
  meanTime: number;
  minTime: number;
  maxTime: number;
  stdDev: number;
  /** Per-dispatch ms when BATCH dispatches share one command buffer + submit.
   *  Much closer to pure GPU time — the v1 numbers are dominated by submit
   *  overhead on fast GPUs. */
  batchedMeanTime: number;
  batchedThroughput: number | null;
  iterations: number;
  populationSize: number;
  dimensions: number;
  valid: boolean;
  invalidReason?: string;
}

/** Bumped when the measurement protocol changes; stored with each run so
 *  aggregate queries never mix incomparable scores. v2 = adds batched timing
 *  + high-performance adapter (v1 rows predate both). */
export const BENCH_PROTOCOL_VERSION = 2;

export function safeOpsPerSecond(meanMs: number): number | null {
  if (!Number.isFinite(meanMs) || meanMs <= 0) return null;
  return Math.round(1000 / meanMs);
}

export function medianValue(values: number[]): number | null {
  const nums = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (nums.length === 0) return null;
  const mid = nums.length >> 1;
  return nums.length % 2 === 0 ? (nums[mid - 1]! + nums[mid]!) / 2 : nums[mid]!;
}

export function coefficientOfVariation(values: number[]): number | null {
  const nums = values.filter((v) => Number.isFinite(v));
  if (nums.length < 2) return null;
  const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
  if (mean === 0) return null;
  const variance = nums.reduce((a, t) => a + (t - mean) ** 2, 0) / nums.length;
  return Math.sqrt(variance) / Math.abs(mean);
}

export function isTimingStable(values: number[], maxCv = 0.5): boolean {
  const cv = coefficientOfVariation(values);
  if (cv === null) return false;
  return cv <= maxCv;
}

export function timingInvalidReason(times: number[], batchedTimes: number[], maxCv = 0.5): string | null {
  if (!times.length || !batchedTimes.length) return "no-samples";
  if (times.some((t) => !Number.isFinite(t) || t <= 0)) return "invalid-timing";
  if (batchedTimes.some((t) => !Number.isFinite(t) || t <= 0)) return "invalid-timing";
  const median = medianValue(times);
  if (median === null || median <= 0) return "invalid-timing";
  if (!isTimingStable(times, maxCv)) return "unstable-timing";
  if (!isTimingStable(batchedTimes, maxCv)) return "unstable-batched-timing";
  return null;
}

import { rastriginReference, nbodyFrozenReference, monteCarloReference, mountaincarReference, cartpoleReference, acrobotReference } from "./reference";
export { rastriginReference };

function sampleIndices(pop: number): number[] {
  return [0, Math.floor(pop / 2), pop - 1].filter((i, pos, arr) => i >= 0 && i < pop && arr.indexOf(i) === pos);
}

export function referenceMismatch(
  name: string,
  inputData: Float32Array | Uint32Array,
  out: Float32Array,
  params: number[],
): string | null {
  const pop = params[0] ?? 0;
  const idxs = sampleIndices(pop);
  const close = (got: number, expected: number, abs = 1e-2, rel = 1e-3) => Math.abs(got - expected) <= Math.max(abs, Math.abs(expected) * rel);
  switch (name) {
    case "Rastrigin": {
      const dim = params[1] ?? 0;
      for (const i of idxs) { const expected = rastriginReference(inputData as Float32Array, pop, dim, i); if (!close(out[i] as number, expected, 1e-1, 1e-3)) return `reference-mismatch@${i}`; }
      return null;
    }
    case "N-Body Simulation": {
      const steps = params[1] ?? 0;
      for (const i of idxs) { const expected = nbodyFrozenReference(inputData as Float32Array, pop, steps, i); if (!close(out[i] as number, expected, 1e-3, 1e-3)) return `reference-mismatch@${i}`; }
      return null;
    }
    case "Monte Carlo Pi": {
      const samples = params[1] ?? 0;
      for (const i of idxs) { const expected = monteCarloReference((inputData as Uint32Array)[i] as number, samples); if (!close(out[i] as number, expected, 1e-4, 1e-4)) return `reference-mismatch@${i}`; }
      return null;
    }
    case "MountainCar-v0": {
      const gSize = params[1] ?? 0; const steps = params[2] ?? 0;
      for (const i of idxs) { const expected = mountaincarReference(inputData as Float32Array, i * gSize, steps); if (!close(out[i] as number, expected, 1e-2, 1e-3)) return `reference-mismatch@${i}`; }
      return null;
    }
    case "CartPole-v1": {
      const gSize = params[1] ?? 0; const steps = params[2] ?? 0;
      for (const i of idxs) { const expected = cartpoleReference(inputData as Float32Array, i * gSize, steps); if (!close(out[i] as number, expected, 1e-2, 1e-3)) return `reference-mismatch@${i}`; }
      return null;
    }
    case "Acrobot-v1": {
      const gSize = params[1] ?? 0; const steps = params[2] ?? 0;
      for (const i of idxs) { const expected = acrobotReference(inputData as Float32Array, i * gSize, steps); if (!close(out[i] as number, expected, 1e-2, 1e-3)) return `reference-mismatch@${i}`; }
      return null;
    }
    default:
      return "unchecked-workload";
  }
}

export function readbackInvalidReason(
  name: string,
  inputData: Float32Array | Uint32Array,
  out: Float32Array,
  params: number[],
): string | null {
  for (let i = 0; i < out.length; i++) {
    const v = out[i] as number;
    if (!Number.isFinite(v)) return "non-finite-output";
  }
  return referenceMismatch(name, inputData, out, params);
}

export function hardwareInvalidReason(
  lostReason: string | null,
  uncapturedError: string | null,
  scopeError: string | null,
): string | null {
  if (lostReason) return "device-lost";
  if (uncapturedError) return "gpu-uncaptured-error";
  if (scopeError) return "gpu-validation-error";
  return null;
}

const BATCH_SIZE = 8;
const BATCH_ITERATIONS = 5;

export class BenchmarkRunner {
  private device: GPUDevice | null = null;
  private lostReason: string | null = null;
  private fallbackAdapter = false;
  private uncapturedError: string | null = null;

  async init(): Promise<void> {
    if (!navigator.gpu) throw new Error("WebGPU not supported");
    // Without powerPreference, dual-GPU laptops may hand us the integrated
    // GPU while the leaderboard row gets labeled with whatever adapter info
    // says — always ask for the fast one, matching the transformer bench.
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No GPU adapter found");
    this.fallbackAdapter = Boolean((adapter as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter);
    this.device = await adapter.requestDevice();
    this.device.lost.then((info) => { this.lostReason = info.message || info.reason || "device-lost"; });
    this.device.addEventListener("uncapturederror", (event) => {
      const e = event as unknown as { error?: { message?: string } };
      this.uncapturedError = e.error?.message ?? "uncaptured-error";
    });
  }

  async run(
    config: BenchmarkConfig,
    onProgress: (pct: number) => void,
    onPhase?: (phase: "warmup" | "running") => void
  ): Promise<BenchmarkResult> {
    const device = this.device;
    if (!device) throw new Error("Runner not initialized");
    if (this.fallbackAdapter) throw new Error("Fallback WebGPU adapter; benchmark result would be non-comparable");
    if (this.lostReason) throw new Error(`GPU device lost: ${this.lostReason}`);

    const { shader, populationSize, dimensions, params, input, warmupIterations, benchmarkIterations } = config;

    const shaderModule = device.createShaderModule({ code: shader });

    const buffersToDestroy: GPUBuffer[] = [];
    device.pushErrorScope("validation");
    device.pushErrorScope("out-of-memory");
    let scopeError: string | null = null;
    let scopePopped = false;
    try {
      // --- Input buffer ---
      const inputElementCount = populationSize * Math.max(dimensions, 1);
      const inputData =
        input === "random-seeds"
          ? new Uint32Array(populationSize)
          : new Float32Array(inputElementCount);

      const chunkSize = 16384;
      if (input === "random-seeds") {
        const rng = inputData as Uint32Array;
        for (let offset = 0; offset < rng.length; offset += chunkSize) {
          const len = Math.min(chunkSize, rng.length - offset);
          crypto.getRandomValues(rng.subarray(offset, offset + len));
        }
      } else {
        const floatData = inputData as Float32Array;
        const rng = new Uint32Array(Math.min(chunkSize, floatData.length));
        for (let offset = 0; offset < floatData.length; offset += rng.length) {
          const len = Math.min(rng.length, floatData.length - offset);
          crypto.getRandomValues(rng.subarray(0, len));
          for (let i = 0; i < len; i++) {
            floatData[offset + i] = ((rng[i] ?? 0) / 4294967295) * 2 - 1;
          }
        }
      }

      const inputBuffer = device.createBuffer({
        size: inputData.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(inputBuffer, 0, inputData);
      buffersToDestroy.push(inputBuffer);

      // --- Output buffer ---
      const outputBuffer = device.createBuffer({
        size: populationSize * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      buffersToDestroy.push(outputBuffer);

      // --- Params buffer (vec2<u32> = 8 bytes, vec3<u32> padded to 16) ---
      const paramsData = new Uint32Array(params);
      const paramsBuffer = device.createBuffer({
        size: params.length <= 2 ? 8 : 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(paramsBuffer, 0, paramsData);
      buffersToDestroy.push(paramsBuffer);

      // --- Pipeline + bind group ---
      const pipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module: shaderModule, entryPoint: "main" },
      });

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuffer } },
          { binding: 1, resource: { buffer: outputBuffer } },
          { binding: 2, resource: { buffer: paramsBuffer } },
        ],
      });

      const workgroupCount = Math.ceil(populationSize / 64);

      const encodeDispatches = (count: number) => {
        const encoder = device.createCommandEncoder();
        for (let i = 0; i < count; i++) {
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, bindGroup);
          pass.dispatchWorkgroups(workgroupCount);
          pass.end();
        }
        device.queue.submit([encoder.finish()]);
      };

      const totalUnits = benchmarkIterations + BATCH_ITERATIONS;
      let doneUnits = 0;
      const tick = () => {
        doneUnits++;
        onProgress(Math.round((doneUnits / totalUnits) * 100));
      };

      // --- Warmup ---
      onPhase?.("warmup");
      for (let i = 0; i < warmupIterations; i++) {
        encodeDispatches(1);
        await device.queue.onSubmittedWorkDone();
      }
      onPhase?.("running");

      // --- Benchmark: one dispatch per submit (v1 protocol) ---
      const times: number[] = [];
      for (let i = 0; i < benchmarkIterations; i++) {
        const start = performance.now();
        encodeDispatches(1);
        await device.queue.onSubmittedWorkDone();
        times.push(performance.now() - start);
        tick();
      }

      // --- Benchmark: BATCH_SIZE dispatches per submit ---
      const batchedTimes: number[] = [];
      for (let i = 0; i < BATCH_ITERATIONS; i++) {
        const start = performance.now();
        encodeDispatches(BATCH_SIZE);
        await device.queue.onSubmittedWorkDone();
        batchedTimes.push((performance.now() - start) / BATCH_SIZE);
        tick();
      }

      // --- Stats ---
      const mean = times.length ? times.reduce((a, b) => a + b, 0) / times.length : 0;
      const min = times.length ? Math.min(...times) : 0;
      const max = times.length ? Math.max(...times) : 0;
      const variance = times.length ? times.reduce((acc, t) => acc + (t - mean) ** 2, 0) / times.length : 0;
      const stdDev = Math.sqrt(variance);
      const batchedMean = batchedTimes.length ? batchedTimes.reduce((a, b) => a + b, 0) / batchedTimes.length : 0;

      // --- Readback + correctness check (after timing) ---
      const readback = device.createBuffer({
        size: populationSize * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      buffersToDestroy.push(readback);
      const readEncoder = device.createCommandEncoder();
      readEncoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, populationSize * 4);
      device.queue.submit([readEncoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();

      const memErr = await device.popErrorScope().catch(() => null);
      const valErr = await device.popErrorScope().catch(() => null);
      scopePopped = true;
      scopeError = memErr?.message ?? valErr?.message ?? null;

      const invalidReason = readbackInvalidReason(config.name, inputData, out, params)
        ?? timingInvalidReason(times, batchedTimes)
        ?? hardwareInvalidReason(this.lostReason, this.uncapturedError, scopeError)
        ?? undefined;
      const valid = invalidReason === undefined;

      return {
        name: config.name,
        throughput: valid ? safeOpsPerSecond(mean) : null,
        meanTime: mean,
        minTime: min,
        maxTime: max,
        stdDev,
        batchedMeanTime: batchedMean,
        batchedThroughput: valid ? safeOpsPerSecond(batchedMean) : null,
        iterations: benchmarkIterations,
        populationSize,
        dimensions,
        valid,
        invalidReason,
      };
    } finally {
      if (!scopePopped) {
        try { await device.popErrorScope(); } catch { /* already popped */ }
        try { await device.popErrorScope(); } catch { /* already popped */ }
      }
      for (const buf of buffersToDestroy) {
        buf.destroy();
      }
    }
  }

  destroy(): void {
    this.device?.destroy();
    this.device = null;
  }
}
