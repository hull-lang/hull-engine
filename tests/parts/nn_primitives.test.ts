// Unit tests & Pareto verification for next-gen deterministic neural primitives:
// - parts/nn/online_adapt.hull + parts/nn/online_adapt.ts (Damped Logit-Space Kaczmarz)
// - parts/nn/ortho_cell.hull + parts/nn/ortho_cell.ts (Reduction-Free DyT + O(k) Householder)

import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { resolveHullBin } from "@hull-lang/vite";
import {
  createOnlineAdaptRunner,
  DEFAULT_ONLINE_ADAPT_CONFIG,
  type OnlineAdaptConfig,
} from "../../parts/nn/online_adapt.ts";
import { createOrthoCellRunner } from "../../parts/nn/ortho_cell.ts";
import * as onlineAdaptMod from "../../dist/online-adapt/program.js";
import * as orthoCellMod from "../../dist/ortho-cell/program.js";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));

function runHull(args: string[]): string {
  const proc = Bun.spawnSync([HULL_BIN, ...args], { cwd: ROOT, stdout: "pipe", stderr: "pipe" });
  if (proc.exitCode !== 0) {
    throw new Error(`hull ${args.join(" ")} failed (${proc.exitCode}): ${proc.stderr.toString()}`);
  }
  return proc.stdout.toString();
}

interface AdaptBenchmarkCase {
  readonly x: Float32Array;
  readonly goal: Float32Array;
  readonly initLogit: readonly [number, number, number, number];
  readonly reversal: boolean;
}

interface ParetoOutcome {
  readonly reductionPct: number;
  readonly reversalRecoveryPct: number;
  readonly forgettingRmse: number;
  readonly postRmse: number;
}

function buildMultiRegimeBenchmark(): {
  readonly heldOutX: readonly Float32Array[];
  readonly heldOutY: readonly Float32Array[];
  readonly adaptCases: readonly AdaptBenchmarkCase[];
} {
  // 2 strictly orthogonal held-out regimes (dims 8..15) + 2 mildly correlated held-out regimes
  const heldOutX = [
    Float32Array.from([0, 0, 0, 0, 0, 0, 0, 0, 0.8, 0.6, 0, 0, 0, 0, 0, 0]),
    Float32Array.from([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.8, -0.6, 0, 0, 0, 0]),
    Float32Array.from([0.12, 0.06, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.85, 0.5, 0, 0]),
    Float32Array.from([0, 0, 0.1, -0.08, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.8, -0.58]),
  ];
  const heldOutY = [
    Float32Array.from([0.65, -0.55, 0.7, -0.45]),
    Float32Array.from([-0.6, 0.5, -0.65, 0.55]),
    Float32Array.from([0.55, 0.6, -0.5, 0.4]),
    Float32Array.from([-0.5, -0.65, 0.55, -0.6]),
  ];
  const adaptCases: readonly AdaptBenchmarkCase[] = [
    {
      x: Float32Array.from([0.9, 0.4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      goal: Float32Array.from([-0.9, 0.85, -0.88, 0.82]),
      initLogit: [2.6, -2.5, 2.4, -2.3],
      reversal: true,
    },
    {
      x: Float32Array.from([0, 0, 0.65, -0.44, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      goal: Float32Array.from([0.88, -0.86, 0.9, -0.85]),
      initLogit: [-2.4, 2.5, -2.6, 2.4],
      reversal: true,
    },
    {
      x: Float32Array.from([0, 0, 0, 0, 0.75, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      goal: Float32Array.from([0.72, -0.64, 0.58, -0.75]),
      initLogit: [-0.3, 0.4, -0.5, 0.2],
      reversal: false,
    },
    {
      x: Float32Array.from([0, 0, 0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0, 0]),
      goal: Float32Array.from([-0.85, -0.5, 0.82, 0.6]),
      initLogit: [2.2, 0.6, -2.1, -0.4],
      reversal: true,
    },
  ];
  return { heldOutX, heldOutY, adaptCases };
}

function evaluateAdaptConfig(cfg: Partial<OnlineAdaptConfig>): ParetoOutcome {
  const { heldOutX, heldOutY, adaptCases } = buildMultiRegimeBenchmark();
  const runner = createOnlineAdaptRunner(onlineAdaptMod.createProgram(), cfg);
  try {
    const initW = new Float32Array(64);
    for (let r = 0; r < heldOutX.length; r++) {
      const x = heldOutX[r];
      const y = heldOutY[r];
      if (!x || !y) continue;
      let nsq = 0;
      for (let i = 8; i < 16; i++) nsq += (x[i] ?? 0) * (x[i] ?? 0);
      for (let o = 0; o < 4; o++) {
        const g = y[o] ?? 0;
        const zt = 0.5 * Math.log((1 + g) / (1 - g));
        for (let i = 8; i < 16; i++) initW[o * 16 + i] = (initW[o * 16 + i] ?? 0) + (zt / nsq) * (x[i] ?? 0);
      }
    }
    for (const c of adaptCases) {
      let nsq = 0;
      for (let i = 0; i < 8; i++) nsq += (c.x[i] ?? 0) * (c.x[i] ?? 0);
      for (let o = 0; o < 4; o++) {
        const zl = c.initLogit[o] ?? 0;
        for (let i = 0; i < 8; i++) initW[o * 16 + i] = (initW[o * 16 + i] ?? 0) + (zl / nsq) * (c.x[i] ?? 0);
      }
    }
    runner.setWeights(initW);

    const baselineHeld = heldOutX.map((x) => runner.forward(x));
    let preSq = 0;
    let postSq = 0;
    let nPts = 0;
    let revTotal = 0;
    let revPass = 0;
    const preOut = new Float32Array(4);
    const postOut = new Float32Array(4);

    for (const c of adaptCases) {
      runner.forward(c.x, preOut);
      for (let o = 0; o < 4; o++) {
        const e0 = (c.goal[o] ?? 0) - (preOut[o] ?? 0);
        preSq += e0 * e0;
      }
      runner.adapt(c.x, c.goal, postOut);
      for (let o = 0; o < 4; o++) {
        const y1 = postOut[o] ?? 0;
        const g = c.goal[o] ?? 0;
        const e1 = g - y1;
        postSq += e1 * e1;
        nPts += 1;
        if (c.reversal && Math.abs(c.initLogit[o] ?? 0) > 1.5) {
          revTotal += 1;
          if (Math.sign(y1) === Math.sign(g)) revPass += 1;
        }
      }
    }

    let forgetSq = 0;
    let fPts = 0;
    const heldOut = new Float32Array(4);
    for (let r = 0; r < heldOutX.length; r++) {
      const x = heldOutX[r];
      const base = baselineHeld[r];
      if (!x || !base) continue;
      runner.forward(x, heldOut);
      for (let o = 0; o < 4; o++) {
        const d = (heldOut[o] ?? 0) - (base[o] ?? 0);
        forgetSq += d * d;
        fPts += 1;
      }
    }

    const preRmse = Math.sqrt(preSq / nPts);
    const postRmse = Math.sqrt(postSq / nPts);
    return {
      reductionPct: (1 - postRmse / preRmse) * 100,
      reversalRecoveryPct: (revPass / revTotal) * 100,
      forgettingRmse: Math.sqrt(forgetSq / fPts),
      postRmse,
    };
  } finally {
    runner.dispose();
  }
}

describe("parts/nn/online_adapt (Damped Logit-Space Kaczmarz)", () => {
  test("passes hull check --budget", () => {
    expect(runHull(["check", "--budget", "parts/nn/online_adapt.hull"])).toMatch(/budget\[PASS\]/);
  });

  test("Pareto defaults beat undamped baseline: >50% 1-shot RMSE cut, 100% reversal, <0.25 forgetting", () => {
    const undamped = evaluateAdaptConfig({ gain: 0.72, ridge: 0.0, dzClamp: 4.5, biasLr: 1.0 });
    expect(undamped.forgettingRmse).toBeGreaterThan(0.65);

    const damped = evaluateAdaptConfig(DEFAULT_ONLINE_ADAPT_CONFIG);
    expect(damped.reductionPct).toBeGreaterThan(50);
    expect(damped.reversalRecoveryPct).toBe(100);
    expect(damped.forgettingRmse).toBeLessThan(0.25);
    expect(damped.forgettingRmse).toBeLessThan(undamped.forgettingRmse * 0.4);
  });

  test("supports configurable sub-dimensions (8 -> 2) and exact forward parity", () => {
    const runner = createOnlineAdaptRunner(onlineAdaptMod.createProgram(), { inDim: 8, outDim: 2 });
    try {
      const w = new Float32Array(64);
      w[0] = 0.5;
      w[1] = -0.25;
      w[16] = -0.4;
      w[17] = 0.8;
      runner.setWeights(w, [0.1, -0.2]);
      const pred = runner.forward([1.0, 2.0, 0, 0, 0, 0, 0, 0]);
      expect(pred.length).toBe(2);
      expect(pred[0]).toBeCloseTo(Math.tanh(0.1 + 0.5 * 1.0 - 0.25 * 2.0), 5);
      expect(pred[1]).toBeCloseTo(Math.tanh(-0.2 - 0.4 * 1.0 + 0.8 * 2.0), 5);

      const m = runner.adapt([1.0, 2.0, 0, 0, 0, 0, 0, 0], [0.8, -0.75]);
      expect(m.updates).toBe(1);
      expect(m.normSq).toBeCloseTo(5.0, 5);
      expect(runner.getConfig().inDim).toBe(8);
      expect(runner.getConfig().outDim).toBe(2);
    } finally {
      runner.dispose();
    }
  });
});

describe("parts/nn/ortho_cell (Reduction-Free DyT + O(k) Householder)", () => {
  test("passes hull check --budget", () => {
    expect(runHull(["check", "--budget", "parts/nn/ortho_cell.hull"])).toMatch(/budget\[PASS\]/);
  });

  test("pure O(k) Householder reflection conserves ||h||_2 within 1e-4 over T=64 steps and is involutive", () => {
    const runner = createOrthoCellRunner(orthoCellMod.createProgram(), { dim: 16, alpha: 1.0, beta: 2.0 });
    try {
      const h0 = new Float32Array(16);
      for (let i = 0; i < 16; i++) h0[i] = Math.sin(i * 0.7 + 0.3) * 1.5;
      let norm0Sq = 0;
      for (let i = 0; i < 16; i++) norm0Sq += (h0[i] ?? 0) * (h0[i] ?? 0);
      const norm0 = Math.sqrt(norm0Sq);

      runner.setState(h0);
      // Verify exact involution H(v)^2 h == h
      const vOnce = Float32Array.from({ length: 16 }, (_, i) => Math.cos(i * 1.3 + 0.5));
      runner.applyHouseholder(vOnce);
      runner.applyHouseholder(vOnce);
      const afterTwice = runner.readState();
      for (let i = 0; i < 16; i++) {
        expect(Math.abs((afterTwice[i] ?? 0) - (h0[i] ?? 0))).toBeLessThan(1e-5);
      }

      // Apply 64 distinct orthogonal reflections and verify norm conservation < 1e-4
      runner.setState(h0);
      let lastNorm = norm0;
      for (let t = 0; t < 64; t++) {
        const vt = Float32Array.from({ length: 16 }, (_, i) => Math.sin((t + 1) * 1.13 + i * 0.67));
        const st = runner.applyHouseholder(vt);
        lastNorm = st.norm;
      }
      expect(Math.abs(lastNorm - norm0)).toBeLessThan(1e-4);
    } finally {
      runner.dispose();
    }
  });

  test("DyT-snapped recurrent stepping stays strictly bounded under large inputs and is bit-exact deterministic", () => {
    const rA = createOrthoCellRunner(orthoCellMod.createProgram(), { dim: 16, alpha: 0.75, beta: 2.0 });
    const rB = createOrthoCellRunner(orthoCellMod.createProgram(), { dim: 16, alpha: 0.75, beta: 2.0 });
    try {
      const gamma = Float32Array.from({ length: 16 }, (_, i) => 0.8 + (i % 4) * 0.1);
      const shift = Float32Array.from({ length: 16 }, (_, i) => (i % 2 === 0 ? 0.05 : -0.05));
      rA.setDyTParams(0.75, gamma, shift);
      rB.setDyTParams(0.75, gamma, shift);

      for (let t = 0; t < 128; t++) {
        const v = Float32Array.from({ length: 16 }, (_, i) => Math.cos(t * 0.4 + i * 0.9));
        const x = Float32Array.from({ length: 16 }, (_, i) => Math.sin(t * 1.7 + i) * 40.0);
        rA.stepDyT(x, v);
        rB.stepDyT(x, v);
      }
      const hA = rA.readState();
      const hB = rB.readState();
      for (let i = 0; i < 16; i++) {
        const va = hA[i] ?? Number.NaN;
        const vb = hB[i] ?? Number.NaN;
        expect(Number.isFinite(va)).toBe(true);
        expect(va).toBe(vb);
        const bound = Math.abs(gamma[i] ?? 1) + Math.abs(shift[i] ?? 0) + 1e-5;
        expect(Math.abs(va)).toBeLessThanOrEqual(bound);
      }
    } finally {
      rA.dispose();
      rB.dispose();
    }
  });
});
