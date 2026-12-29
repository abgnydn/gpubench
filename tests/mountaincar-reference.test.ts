import { describe, it, expect } from "vitest";
import { mountaincarReference } from "@/lib/reference";

// Fixed genome found by deterministic search: this linear policy moves the car
// to the goal at t=192 of 200. The WGSL shader assigns `reward = steps - t`
// when solved (overwriting the accumulated -1/step), so its output is 7.
// The CPU reference must mirror shader semantics or real GPU runs get marked
// reference-mismatch and discarded as invalid.
const SOLVED_GENOME = new Float32Array([
  0.6653168823139661, -2.766850263675225, 2.0096706331479686,
  0.12019049872900567, 0.42066408605230254, -2.6116858166766415,
  0.9058188351258365, -0.03749122636632363, 2.132300326271535,
]);

const f32 = Math.fround;
/** Independent CPU transcription of MOUNTAINCAR_SHADER (shaders.ts). */
function shaderMountainCar(genomes: Float32Array, gBase: number, steps: number): number {
  let position = f32(-0.5), velocity = f32(0), reward = f32(0), solved = false;
  for (let t = 0; t < steps; t++) {
    if (solved) continue;
    let bestVal = -1e10, action = f32(0);
    for (let a = 0; a < 3; a++) {
      const val = f32(f32(f32(f32(genomes[gBase + a * 3] as number) * position) + f32(f32(genomes[gBase + a * 3 + 1] as number) * velocity)) + f32(genomes[gBase + a * 3 + 2] as number));
      if (val > bestVal) { bestVal = val; action = f32(a - 1); }
    }
    velocity = f32(velocity + f32(f32(action * f32(0.001)) + f32(Math.cos(f32(3 * position)) * f32(-0.0025))));
    velocity = f32(Math.max(-0.07, Math.min(0.07, velocity)));
    position = f32(position + velocity);
    position = f32(Math.max(-1.2, Math.min(0.6, position)));
    if (position <= -1.2 && velocity < 0) velocity = f32(0);
    if (position >= 0.5) { solved = true; reward = f32(steps - t); }
    reward = f32(reward - 1);
  }
  return reward;
}

describe("MountainCar reference matches WGSL shader semantics", () => {
  it("solved policy uses shader overwrite reward (7), not accumulated reward", () => {
    const expected = shaderMountainCar(SOLVED_GENOME, 0, 200);
    expect(expected).toBe(7);
    expect(mountaincarReference(SOLVED_GENOME, 0, 200)).toBe(expected);
  });

  it("unsolved zero policy agrees (-200)", () => {
    const zero = new Float32Array(9).fill(0);
    expect(shaderMountainCar(zero, 0, 50)).toBe(-50);
    expect(mountaincarReference(zero, 0, 50)).toBe(-50);
  });
});
