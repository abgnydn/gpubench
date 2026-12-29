const f32 = Math.fround;
const PI = f32(Math.PI);

export function rastriginReference(input: Float32Array, pop: number, dim: number, idx: number): number {
  let fitness = f32(10 * dim);
  const base = idx * dim;
  for (let i = 0; i < dim; i++) {
    const x = f32(input[base + i] as number);
    fitness = f32(fitness + f32(f32(x * x) - f32(10 * f32(Math.cos(f32(f32(2 * PI) * x))))));
  }
  return fitness;
}

export function nbodyFrozenReference(initial: Float32Array, n: number, steps: number, idx: number): number {
  const G = f32(6.674e-3);
  const DT = f32(0.01);
  const SOFTENING = f32(0.01);
  const base = idx * 4;
  let px = f32(initial[base + 0] as number);
  let py = f32(initial[base + 1] as number);
  let vx = f32(initial[base + 2] as number);
  let vy = f32(initial[base + 3] as number);
  for (let t = 0; t < steps; t++) {
    let ax = f32(0), ay = f32(0);
    for (let j = 0; j < n; j++) {
      if (j === idx) continue;
      const jbase = j * 4;
      const dx = f32(f32(initial[jbase + 0] as number) - px);
      const dy = f32(f32(initial[jbase + 1] as number) - py);
      const dist2 = f32(f32(f32(dx * dx) + f32(dy * dy)) + SOFTENING);
      const invDist = f32(1 / Math.sqrt(dist2));
      const invDist3 = f32(f32(invDist * invDist) * invDist);
      ax = f32(ax + f32(f32(G * dx) * invDist3));
      ay = f32(ay + f32(f32(G * dy) * invDist3));
    }
    vx = f32(vx + f32(ax * DT));
    vy = f32(vy + f32(ay * DT));
    px = f32(px + f32(vx * DT));
    py = f32(py + f32(vy * DT));
  }
  return f32(0.5 * f32(f32(vx * vx) + f32(vy * vy)));
}

function pcgHash(input: number): number {
  const state = Math.imul(input >>> 0, 747796405) + 2891336453 >>> 0;
  const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}
function randF32(state: { v: number }): number {
  state.v = pcgHash(state.v);
  return f32(state.v / 4294967295);
}
export function monteCarloReference(seed: number, samples: number): number {
  const s = { v: seed >>> 0 };
  let inside = 0;
  for (let i = 0; i < samples; i++) {
    const x = randF32(s);
    const y = randF32(s);
    if (f32(f32(x * x) + f32(y * y)) <= 1) inside++;
  }
  return f32(f32(4 * inside) / samples);
}

export function mountaincarReference(genomes: Float32Array, gBase: number, steps: number): number {
  let position = f32(-0.5);
  let velocity = f32(0);
  let reward = f32(0);
  let solved = false;
  const GRAVITY = f32(0.0025);
  for (let t = 0; t < steps; t++) {
    if (solved) continue;
    let bestVal = -1e10;
    let action = f32(0);
    for (let a = 0; a < 3; a++) {
      // Match WGSL f32 arithmetic order for policy logits.
      const val = f32(f32(f32(f32(genomes[gBase + a * 3] as number) * position) + f32(f32(genomes[gBase + a * 3 + 1] as number) * velocity)) + f32(genomes[gBase + a * 3 + 2] as number));
      if (val > bestVal) { bestVal = val; action = f32(a - 1); }
    }
    velocity = f32(velocity + f32(f32(action * f32(0.001)) + f32(Math.cos(f32(3 * position)) * f32(-GRAVITY))));
    velocity = f32(Math.max(-0.07, Math.min(0.07, velocity)));
    position = f32(position + velocity);
    position = f32(Math.max(-1.2, Math.min(0.6, position)));
    if (position <= -1.2 && velocity < 0) velocity = f32(0);
    // WGSL shader assigns (overwrites) reward = steps - t on solve; mirror it
    // so CPU reference validation matches real shader output.
    if (position >= 0.5) { solved = true; reward = f32(steps - t); }
    reward = f32(reward - 1);
  }
  return reward;
}

export function cartpoleReference(genomes: Float32Array, gBase: number, steps: number): number {
  const GRAVITY = f32(9.8);
  const POLE_MASS = f32(0.1);
  const TOTAL_MASS = f32(1.1);
  const POLE_HALF_LEN = f32(0.5);
  const FORCE_MAG = f32(10.0);
  const TAU = f32(0.02);
  const X_THRESHOLD = f32(2.4);
  const THETA_THRESHOLD = f32(0.2095);
  let x = f32(0), xDot = f32(0), theta = f32(0), thetaDot = f32(0), reward = f32(0), alive = true;
  for (let t = 0; t < steps; t++) {
    if (!alive) break;
    // nn
    const inputs = [x, xDot, theta, thetaDot];
    const hidden: number[] = [];
    for (let h = 0; h < 8; h++) {
      let sum = f32(genomes[gBase + 32 + h] as number);
      for (let i = 0; i < 4; i++) sum = f32(sum + f32(inputs[i]! * f32(genomes[gBase + h * 4 + i] as number)));
      hidden.push(Math.max(0, sum));
    }
    let out0 = f32(genomes[gBase + 56] as number);
    let out1 = f32(genomes[gBase + 57] as number);
    for (let h = 0; h < 8; h++) {
      out0 = f32(out0 + f32(hidden[h]! * f32(genomes[gBase + 40 + h] as number)));
      out1 = f32(out1 + f32(hidden[h]! * f32(genomes[gBase + 48 + h] as number)));
    }
    const action = out0 > out1 ? 0 : 1;
    const force = action === 1 ? FORCE_MAG : f32(-FORCE_MAG);
    const cosTheta = f32(Math.cos(theta));
    const sinTheta = f32(Math.sin(theta));
    const temp = f32(f32(force + f32(f32(f32(POLE_MASS * POLE_HALF_LEN) * f32(thetaDot * thetaDot)) * sinTheta)) / TOTAL_MASS);
    const thetaAcc = f32(f32(f32(GRAVITY * sinTheta) - f32(cosTheta * temp)) / f32(POLE_HALF_LEN * f32(f32(4/3) - f32(f32(f32(POLE_MASS * cosTheta) * cosTheta) / TOTAL_MASS))));
    const xAcc = f32(temp - f32(f32(f32(POLE_MASS * POLE_HALF_LEN) * thetaAcc) * cosTheta) / TOTAL_MASS);
    x = f32(x + f32(TAU * xDot));
    xDot = f32(xDot + f32(TAU * xAcc));
    theta = f32(theta + f32(TAU * thetaDot));
    thetaDot = f32(thetaDot + f32(TAU * thetaAcc));
    reward = f32(reward + 1);
    if (Math.abs(x) > X_THRESHOLD || Math.abs(theta) > THETA_THRESHOLD) alive = false;
  }
  return f32(-reward);
}

export function acrobotReference(genomes: Float32Array, gBase: number, steps: number): number {
  const LINK1=f32(1), LINK2=f32(1), M1=f32(1), M2=f32(1), LC1=f32(0.5), LC2=f32(0.5), I1=f32(1), I2=f32(1), GRAVITY=f32(9.8), DT=f32(0.05);
  let theta1=f32(0), theta2=f32(0), dtheta1=f32(0), dtheta2=f32(0), reward=f32(0);
  for (let t=0;t<steps;t++) {
    const s0=f32(Math.cos(theta1)), s1=f32(Math.sin(theta1)), s2=f32(Math.cos(theta2)), s3=f32(Math.sin(theta2));
    const inputs=[s0,s1,s2,s3,dtheta1,dtheta2];
    const hidden:number[]=[];
    for(let h=0;h<16;h++){ let sum=f32(genomes[gBase+96+h] as number); for(let i=0;i<6;i++) sum=f32(sum+f32((inputs[i] as number) * f32(genomes[gBase+h*6+i] as number))); hidden.push(f32(Math.tanh(sum))); }
    let bestVal=-1e10; let torque=f32(-1);
    for(let o=0;o<3;o++){ let sum=f32(genomes[gBase+112+48+o] as number); for(let h=0;h<16;h++) sum=f32(sum+f32((hidden[h] as number) * f32(genomes[gBase+112+o*16+h] as number))); if(sum>bestVal){bestVal=sum; torque=f32(o-1);} }
    const d1=f32(f32(f32(M1*f32(LC1*LC1)) + f32(M2*f32(f32(f32(LINK1*LINK1)+f32(LC2*LC2))+f32(f32(2*LINK1)*f32(LC2*f32(Math.cos(theta2))))))) + f32(I1+I2));
    const d2=f32(f32(M2*f32(f32(LC2*LC2)+f32(f32(LINK1*LC2)*f32(Math.cos(theta2))))) + I2);
    const phi2=f32(f32(M2*LC2)*f32(GRAVITY*f32(Math.cos(f32(f32(theta1+theta2)-f32(PI/2))))));
    const phi1=f32(f32(f32(-f32(f32(f32(M2*LINK1)*LC2)*f32(f32(dtheta2*dtheta2)*f32(Math.sin(theta2))))) - f32(f32(f32(f32(2*M2)*LINK1)*LC2)*f32(f32(f32(dtheta2*dtheta1)*f32(Math.sin(theta2)))))) + f32(f32(f32(f32(M1*LC1)+f32(M2*LINK1))*GRAVITY)*f32(Math.cos(f32(theta1-f32(PI/2))))) + phi2);
    const ddtheta2=f32(f32(f32(f32(torque + f32(f32(d2/d1)*phi1)) - f32(f32(f32(f32(M2*LINK1)*LC2)*f32(f32(dtheta1*dtheta1)*f32(Math.sin(theta2)))))) - phi2) / f32(f32(f32(M2*LC2)*LC2) + f32(I2 - f32(f32(d2*d2)/d1))));
    const ddtheta1=f32(-f32(f32(d2*ddtheta2)+phi1)/d1);
    dtheta1=f32(dtheta1+f32(ddtheta1*DT));
    dtheta2=f32(dtheta2+f32(ddtheta2*DT));
    theta1=f32(theta1+f32(dtheta1*DT));
    theta2=f32(theta2+f32(dtheta2*DT));
    dtheta1=f32(Math.max(f32(-4*PI), Math.min(f32(4*PI), dtheta1)));
    dtheta2=f32(Math.max(f32(-9*PI), Math.min(f32(9*PI), dtheta2)));
    const tipY=f32(-f32(LINK1*f32(Math.cos(theta1))) - f32(LINK2*f32(Math.cos(f32(theta1+theta2)))));
    if (tipY > LINK1) reward=f32(reward+1);
    reward=f32(reward-f32(0.01));
  }
  return reward;
}
