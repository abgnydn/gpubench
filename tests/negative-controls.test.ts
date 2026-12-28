import { describe, it, expect } from "vitest";
import { readbackInvalidReason, hardwareInvalidReason, timingInvalidReason } from "@/lib/benchmark-runner";
import { rastriginReference, nbodyFrozenReference, monteCarloReference, mountaincarReference, cartpoleReference, acrobotReference } from "@/lib/reference";

describe("B1 negative controls: all-six reference validation", () => {
  it("Rastrigin: correct output passes, tampered fails, NaN fails", () => {
    const input = new Float32Array([0, 0, 1, 0]);
    const out = new Float32Array([rastriginReference(input, 2, 2, 0), rastriginReference(input, 2, 2, 1)]);
    expect(readbackInvalidReason("Rastrigin", input, out, [2, 2])).toBeNull();
    const bad = new Float32Array(out); bad[0] = 123;
    expect(readbackInvalidReason("Rastrigin", input, bad, [2, 2])).toBe("reference-mismatch@0");
    const nan = new Float32Array(out); nan[1] = NaN;
    expect(readbackInvalidReason("Rastrigin", input, nan, [2, 2])).toBe("non-finite-output");
  });

  it("N-Body: correct passes, tampered fails", () => {
    const input = new Float32Array([-1, 0, 0, 0.1, 1, 0, 0, -0.1]);
    const out = new Float32Array([nbodyFrozenReference(input, 2, 10, 0), nbodyFrozenReference(input, 2, 10, 1)]);
    expect(readbackInvalidReason("N-Body Simulation", input, out, [2, 10, 0])).toBeNull();
    const bad = new Float32Array(out); bad[0] = (bad[0] ?? 0) + 1;
    expect(readbackInvalidReason("N-Body Simulation", input, bad, [2, 10, 0])).toBe("reference-mismatch@0");
  });

  it("Monte Carlo: correct passes, tampered fails", () => {
    const input = new Uint32Array([12345, 67890]);
    const out = new Float32Array([monteCarloReference(12345, 1000), monteCarloReference(67890, 1000)]);
    expect(readbackInvalidReason("Monte Carlo Pi", input, out, [2, 1000])).toBeNull();
    const bad = new Float32Array(out); bad[1] = 4;
    expect(readbackInvalidReason("Monte Carlo Pi", input, bad, [2, 1000])).toBe("reference-mismatch@1");
  });

  it("MountainCar: correct passes, tampered fails", () => {
    const g = new Float32Array(18).fill(0.01);
    const input = g;
    const out = new Float32Array([mountaincarReference(g, 0, 20), mountaincarReference(g, 9, 20)]);
    expect(readbackInvalidReason("MountainCar-v0", input, out, [2, 9, 20])).toBeNull();
    const bad = new Float32Array(out); bad[0] = 0;
    expect(readbackInvalidReason("MountainCar-v0", input, bad, [2, 9, 20])).toBe("reference-mismatch@0");
  });

  it("CartPole: correct passes, tampered fails", () => {
    const g = new Float32Array(116).fill(0.001);
    const out = new Float32Array([cartpoleReference(g, 0, 20), cartpoleReference(g, 58, 20)]);
    expect(readbackInvalidReason("CartPole-v1", g, out, [2, 58, 20])).toBeNull();
    const bad = new Float32Array(out); bad[0] = 5;
    expect(readbackInvalidReason("CartPole-v1", g, bad, [2, 58, 20])).toBe("reference-mismatch@0");
  });

  it("Acrobot: correct passes, tampered fails", () => {
    const g = new Float32Array(326).fill(0.01);
    const out = new Float32Array([acrobotReference(g, 0, 10), acrobotReference(g, 163, 10)]);
    expect(readbackInvalidReason("Acrobot-v1", g, out, [2, 163, 10])).toBeNull();
    const bad = new Float32Array(out); bad[0] = 42;
    expect(readbackInvalidReason("Acrobot-v1", g, bad, [2, 163, 10])).toBe("reference-mismatch@0");
  });

  it("unknown workload is explicit unchecked => invalid", () => {
    expect(readbackInvalidReason("MysteryBench", new Float32Array([0]), new Float32Array([1]), [1])).toBe("unchecked-workload");
  });
});

describe("B1 negative controls: timing and hardware reasons", () => {
  it("covers every timing reason path", () => {
    expect(timingInvalidReason([], [1])).toBe("no-samples");
    expect(timingInvalidReason([1], [])).toBe("no-samples");
    expect(timingInvalidReason([-1, 2], [1, 1])).toBe("invalid-timing");
    expect(timingInvalidReason([1, 2], [0, 1])).toBe("invalid-timing");
    expect(timingInvalidReason([1, 100, 1, 100], [1, 1, 1])).toBe("unstable-timing");
    expect(timingInvalidReason([1, 1, 1], [1, 100, 1, 100])).toBe("unstable-batched-timing");
  });
  it("hardware precedence: lost > uncaptured > validation scope", () => {
    expect(hardwareInvalidReason("lost", "uncaptured", "scope")).toBe("device-lost");
    expect(hardwareInvalidReason(null, "uncaptured", "scope")).toBe("gpu-uncaptured-error");
    expect(hardwareInvalidReason(null, null, "scope")).toBe("gpu-validation-error");
    expect(hardwareInvalidReason(null, null, null)).toBeNull();
  });
});
