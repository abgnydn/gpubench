import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  rastriginReference,
  nbodyFrozenReference,
  monteCarloReference,
  cartpoleReference,
} from "@/lib/reference";

// Independent CPU golden values for deterministic inputs. Expected numbers
// were derived from the WGSL shader semantics in src/lib/shaders.ts (not from
// the reference implementation) so formula/constant drift fails here.
describe("CPU golden vectors (non-MountainCar workloads)", () => {
  it("Rastrigin known minima and single-term value", () => {
    expect(rastriginReference(new Float32Array([0, 0, 0, 0]), 2, 2, 0)).toBe(0);
    expect(rastriginReference(new Float32Array([0, 0, 0, 0]), 2, 2, 1)).toBe(0);
    expect(rastriginReference(new Float32Array([1, 0]), 1, 2, 0)).toBeCloseTo(1, 5);
  });

  it("N-Body two-body frozen energy golden (steps=10)", () => {
    const initial = new Float32Array([-1, 0, 0, 0.1, 1, 0, 0, -0.1]);
    expect(nbodyFrozenReference(initial, 2, 10, 0)).toBeCloseTo(0.004999977070838213, 9);
    expect(nbodyFrozenReference(initial, 2, 10, 1)).toBeCloseTo(0.004999977070838213, 9);
  });

  it("Monte Carlo deterministic seeds golden outputs", () => {
    expect(monteCarloReference(12345, 1000)).toBeCloseTo(3.191999912261963, 9);
    expect(monteCarloReference(1, 100)).toBeCloseTo(3.2799999713897705, 9);
  });

  it("CartPole zero-genome policy terminates and returns fixed reward", () => {
    const zero = new Float32Array(58).fill(0);
    expect(cartpoleReference(zero, 0, 20)).toBe(-9);
    expect(cartpoleReference(zero, 0, 500)).toBe(-9);
  });
});

describe("shader source invariants used by CPU references", () => {
  const src = readFileSync(resolve(process.cwd(), "src/lib/shaders.ts"), "utf8");

  it("all six shaders use workgroup_size(64) with main entry point", () => {
    const matches = src.match(/@compute @workgroup_size\(64\)/g) ?? [];
    expect(matches.length).toBeGreaterThanOrEqual(6);
    expect((src.match(/fn main\(/g) ?? []).length).toBeGreaterThanOrEqual(6);
  });

  it("MountainCar shader keeps overwrite reward semantics mirrored by reference", () => {
    expect(src).toMatch(/if \(position >= GOAL_POS\) \{ solved = true; reward = f32\(steps - t\); \}/);
    expect(src).toContain("const GOAL_POS: f32 = 0.5;");
    expect(src).toContain("const MIN_POS: f32 = -1.2;");
    expect(src).toContain("const MAX_SPEED: f32 = 0.07;");
    expect(src).toContain("const GRAVITY: f32 = 0.0025;");
  });

  it("genome layouts and physical constants match reference assumptions", () => {
    expect(src).toContain("genomes[genome_base + 96u + h]");
    expect(src).toContain("genomes[genome_base + 112u + 48u + o]");
    expect(src).toContain("genomes[g_base + 56u]");
    expect(src).toContain("genomes[g_base + 57u]");
    expect(src).toContain("747796405u + 2891336453u");
    expect(src).toContain("4294967295.0");
    expect(src).toContain("6.674e-3");
    expect(src).toContain("10.0 * f32(dim)");
  });
});
