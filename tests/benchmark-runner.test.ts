import { describe, it, expect } from "vitest";
import { safeOpsPerSecond } from "@/lib/benchmark-runner";

describe("safeOpsPerSecond", () => {
  it("returns null for zero/negative/non-finite means (baseline: Math.round(1000/0)=Infinity leaked into score)", () => {
    // Baseline bug: throughput became Infinity/NaN and submissions were silently invalid/corrupt.
    expect(Math.round(1000 / 0)).toBe(Infinity); // documents baseline arithmetic
    expect(Number.isFinite(Math.round(1000 / 0))).toBe(false);
    expect(safeOpsPerSecond(0)).toBeNull();
    expect(safeOpsPerSecond(-1)).toBeNull();
    expect(safeOpsPerSecond(NaN)).toBeNull();
    expect(safeOpsPerSecond(Infinity)).toBeNull();
    expect(safeOpsPerSecond(-Infinity)).toBeNull();
  });

  it("returns rounded ops/sec for valid positive means", () => {
    expect(safeOpsPerSecond(10)).toBe(100);
    expect(safeOpsPerSecond(1)).toBe(1000);
    expect(safeOpsPerSecond(0.5)).toBe(2000);
  });
});

import { medianValue, coefficientOfVariation, isTimingStable } from "@/lib/benchmark-runner";

describe("median/CV validation", () => {
  it("median is robust to outlier vs mean", () => {
    const samples = [10, 11, 10, 9, 100]; // one outlier
    const mean = samples.reduce((a,b)=>a+b,0)/samples.length;
    expect(mean).toBe(28);
    expect(medianValue(samples)).toBe(10);
  });

  it("CV flags unstable runs (red/green)", () => {
    expect(coefficientOfVariation([10,10,10,10])).toBe(0);
    expect(isTimingStable([10,10,10,10], 0.2)).toBe(true);
    const unstable = [10, 50, 5, 60, 8];
    const cv = coefficientOfVariation(unstable)!;
    expect(cv).toBeGreaterThan(0.5);
    expect(isTimingStable(unstable, 0.2)).toBe(false);
  });

  it("invalid samples return null/false", () => {
    expect(medianValue([])).toBeNull();
    expect(coefficientOfVariation([1])).toBeNull();
    expect(isTimingStable([NaN, Infinity], 0.2)).toBe(false);
  });
});

import { timingInvalidReason } from "@/lib/benchmark-runner";

describe("timingInvalidReason gate", () => {
  it("accepts stable samples", () => {
    expect(timingInvalidReason([10, 10.1, 9.9, 10], [8, 8.1, 7.9])).toBeNull();
  });
  it("rejects empty, non-positive, and unstable timings", () => {
    expect(timingInvalidReason([], [8])).toBe("no-samples");
    expect(timingInvalidReason([10, 0], [8])).toBe("invalid-timing");
    expect(timingInvalidReason([10, 100, 5, 80], [8])).toBe("unstable-timing");
    expect(timingInvalidReason([10, 10], [8, 100, 1, 90])).toBe("unstable-batched-timing");
  });
});
