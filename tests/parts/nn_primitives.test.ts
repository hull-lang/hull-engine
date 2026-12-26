// Unit & regression tests for `parts/nn/online_adapt.hull` + `parts/nn/online_adapt.ts`:
// Multi-regime thresholds, nonfinite/overflow guards, slab rollback sync, atomic writes, attach, AbortSignal.

import { describe, expect, test } from "bun:test";
import { SlabRuntime } from "../../core/host/runtime.ts";
import {
  createOnlineAdaptRunner,
  DEFAULT_ONLINE_ADAPT_CONFIG,
  loadOnlineAdaptProgram,
  type OnlineAdaptConfig,
} from "../../parts/nn/online_adapt.ts";
import * as onlineAdaptMod from "../../dist/online-adapt/program.js";
import { runHull } from "../_hull_bin.ts";

interface AdaptBenchmarkCase {
  readonly x: Float32Array;
  readonly goal: Float32Array;
  readonly initLogit: readonly [number, number, number, number];
  readonly reversal: boolean;
}

function buildMultiRegimeBenchmark(): {
  readonly heldOutX: readonly Float32Array[];
  readonly heldOutY: readonly Float32Array[];
  readonly adaptCases: readonly AdaptBenchmarkCase[];
} {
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

function evaluateAdaptConfig(cfg: Partial<OnlineAdaptConfig>): {
  readonly reductionPct: number;
  readonly reversalRecoveryPct: number;
  readonly forgettingRmse: number;
} {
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
    let preSq = 0, postSq = 0, nPts = 0, revTotal = 0, revPass = 0;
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
        postSq += (g - y1) * (g - y1);
        nPts += 1;
        if (c.reversal && Math.abs(c.initLogit[o] ?? 0) > 1.5) {
          revTotal += 1;
          if (Math.sign(y1) === Math.sign(g)) revPass += 1;
        }
      }
    }

    let forgetSq = 0, fPts = 0;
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
    };
  } finally {
    runner.dispose();
  }
}

describe("parts/nn/online_adapt (Damped Logit-Space Kaczmarz)", () => {
  test("passes hull check --budget", () => {
    expect(runHull(["check", "--budget", "parts/nn/online_adapt.hull"])).toMatch(/budget\[PASS\]/);
  });

  test("damped defaults beat undamped baseline: >50% 1-shot RMSE cut, 100% reversal, <0.25 forgetting", () => {
    const undamped = evaluateAdaptConfig({ gain: 0.72, ridge: 0.0, dzClamp: 4.5, biasLr: 1.0 });
    expect(undamped.forgettingRmse).toBeGreaterThan(0.65);

    const damped = evaluateAdaptConfig(DEFAULT_ONLINE_ADAPT_CONFIG);
    expect(damped.reductionPct).toBeGreaterThan(50);
    expect(damped.reversalRecoveryPct).toBe(100);
    expect(damped.forgettingRmse).toBeLessThan(0.25);
    expect(damped.forgettingRmse).toBeLessThan(undamped.forgettingRmse * 0.4);
  });

  test("P1 #3 & P2 #2: rejects NaN/Infinity/1e40, handles finite 1e20 without poisoning, atomic setWeights", () => {
    const runner = createOnlineAdaptRunner(onlineAdaptMod.createProgram(), { inDim: 2, outDim: 2 });
    try {
      const w = new Float32Array(64);
      w[0] = 0.25;
      w[17] = -0.5;
      runner.setWeights(w, [0.1, -0.1]);

      // P2 #2: atomic setWeights rejects partial bad array without mutating slab
      const badW = new Float32Array(w);
      badW[63] = Number.NaN;
      expect(() => runner.setWeights(badW)).toThrow(RangeError);
      expect(runner.program.tables.AdaptWeights.w[0]).toBeCloseTo(0.25, 6);

      // P1 #3: TS preflight rejects NaN, Infinity, and f32-overflowing 1e40 before slab mutation
      for (const badVal of [Number.NaN, Number.POSITIVE_INFINITY, 1e40]) {
        expect(() => runner.adapt([badVal, 1], [0.5, 0.5])).toThrow(RangeError);
        expect(() => runner.adapt([1, 1], [badVal, 0.5])).toThrow(RangeError);
        expect(() => runner.forward([badVal, 1])).toThrow(RangeError);
      }
      expect(runner.program.tables.AdaptStats.updates[0]).toBe(0);

      // Direct Wasm guard: writing NaN into slab input and calling adapt_step must NOT poison weights or bump updates
      runner.program.tables.AdaptInput.x[0] = Number.NaN;
      runner.program.actions.adapt_step();
      expect(runner.program.tables.AdaptStats.updates[0]).toBe(0);
      expect(Number.isFinite(runner.program.tables.AdaptWeights.w[0] ?? Number.NaN)).toBe(true);

      // Finite f32 1e20 feature: scale-invariant norm avoids f32 overflow and keeps weights/preds finite
      runner.resetWeights();
      const predOut = new Float32Array(2);
      const metrics = runner.adapt([1e20, 0], [0.8, -0.6], predOut);
      expect(metrics.updates).toBe(1);
      expect(Number.isFinite(predOut[0] ?? Number.NaN)).toBe(true);
      expect(Number.isFinite(predOut[1] ?? Number.NaN)).toBe(true);
      expect(Number.isFinite(runner.program.tables.AdaptWeights.w[0] ?? Number.NaN)).toBe(true);
    } finally {
      runner.dispose();
    }
  });

  test("P1 #4, P2 #3, P2 #9, P2 #10: slab single source of truth across restore/fork, clamp parity, AbortSignal", async () => {
    const rt = new SlabRuntime(onlineAdaptMod);
    try {
      const runner = createOnlineAdaptRunner(rt.program, { inDim: 2, outDim: 2, gain: 0.8, ridge: 0.1 });
      const w = new Float32Array(64);
      w[1] = 0.7;
      w[17] = -0.6;
      runner.setWeights(w, [0.05, -0.05]);
      const beforePred = runner.forward([0, 1]);
      const snap = rt.snapshot();

      // Mutate config (and verify P2 #3 identical clamping on configure)
      runner.configure({ inDim: 1, outDim: 1, gain: 9.0, ridge: -3.0, dzClamp: 0.001, biasLr: 5.0 });
      expect(runner.getConfig()).toEqual({
        inDim: 1, outDim: 1, gain: 2.0, ridge: 0.0, dzClamp: Math.fround(0.05), biasLr: 1.0,
      });

      // Restore snapshot -> getConfig() AND forward([0, 1]) must match pre-snapshot 2x2 state!
      rt.restore(snap);
      expect(runner.getConfig().inDim).toBe(2);
      expect(runner.getConfig().outDim).toBe(2);
      expect(Array.from(runner.forward([0, 1]))).toEqual(Array.from(beforePred));

      // P2 #9: attach to forked slab without erasing weights/config
      const forked = rt.fork();
      try {
        const attached = createOnlineAdaptRunner(forked.program, { initialize: false });
        expect(attached.getConfig().inDim).toBe(2);
        expect(Array.from(attached.forward([0, 1]))).toEqual(Array.from(beforePred));
      } finally {
        forked.dispose();
      }
    } finally {
      rt.dispose();
    }

    const ac = new AbortController();
    ac.abort();
    await expect(loadOnlineAdaptProgram(ac.signal)).rejects.toMatchObject({ name: "AbortError" });
  });
});
