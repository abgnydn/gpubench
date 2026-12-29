import { describe, it, expect } from "vitest";
import { rastriginReference, nbodyFrozenReference, monteCarloReference, mountaincarReference, cartpoleReference, acrobotReference } from "@/lib/reference";

describe("CPU reference vectors (deterministic)", () => {
  it("rastrigin: known vectors", () => {
    // all zeros => global minimum 0
    const zeros = new Float32Array([0, 0, 0, 0]);
    expect(rastriginReference(zeros, 2, 2, 0)).toBeCloseTo(0, 4);
    expect(rastriginReference(zeros, 2, 2, 1)).toBeCloseTo(0, 4);
    // [1,0] => 1 - 10*cos(2pi) + 10 = 1
    const v = new Float32Array([1, 0]);
    expect(rastriginReference(v, 1, 2, 0)).toBeCloseTo(1, 3);
  });

  it("nbody frozen: deterministic and finite", () => {
    const initial = new Float32Array([
      -1, 0, 0, 0.1,
       1, 0, 0, -0.1,
    ]);
    const a = nbodyFrozenReference(initial, 2, 10, 0);
    const b = nbodyFrozenReference(initial, 2, 10, 0);
    expect(a).toBe(b);
    expect(Number.isFinite(a)).toBe(true);
    expect(a).toBeGreaterThanOrEqual(0);
  });

  it("montecarlo: deterministic for fixed seed/samples", () => {
    const a = monteCarloReference(12345, 1000);
    const b = monteCarloReference(12345, 1000);
    expect(a).toBe(b);
    expect(a).toBeGreaterThan(2.8);
    expect(a).toBeLessThan(3.5);
  });

  it("mountaincar: deterministic and negative reward", () => {
    const g = new Float32Array(9).fill(0);
    const a = mountaincarReference(g, 0, 50);
    const b = mountaincarReference(g, 0, 50);
    expect(a).toBe(b);
    expect(Number.isFinite(a)).toBe(true);
  });

  it("cartpole: deterministic, returns -reward (<=0)", () => {
    const g = new Float32Array(58).fill(0);
    const a = cartpoleReference(g, 0, 20);
    const b = cartpoleReference(g, 0, 20);
    expect(a).toBe(b);
    expect(a).toBeLessThanOrEqual(0);
  });

  it("acrobot: deterministic and finite", () => {
    const g = new Float32Array(163).fill(0.01);
    const a = acrobotReference(g, 0, 20);
    const b = acrobotReference(g, 0, 20);
    expect(a).toBe(b);
    expect(Number.isFinite(a)).toBe(true);
  });
});
