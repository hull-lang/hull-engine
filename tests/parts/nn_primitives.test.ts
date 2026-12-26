// Unit & regression tests for `parts/nn/online_adapt.hull` + `parts/nn/online_adapt.ts`:
// Multi-regime thresholds, post-logit overflow preflight, last_ok status, slab rollback sync, attach, AbortSignal.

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
    { x: Float32Array.from([0.9, 0.4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), goal: Float32Array.from([-0.9, 0.85, -0.88, 0.82]), initLogit: [2.6, -2.5, 2.4, -2.3], reversal: true },
    { x: Float32Array.from([0, 0, 0.65, -0.44, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), goal: Float32Array.from([0.88, -0.86, 0.9, -0.85]), initLogit: [-2.4, 2.5, -2.6, 2.4], reversal: true },
    { x: Float32Array.from([0, 0, 0, 0, 0.75, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), goal: Float32Array.from([0.72, -0.64, 0.58, -0.75]), initLogit: [-0.3, 0.4, -0.5, 0.2], reversal: false },
    { x: Float32Array.from([0, 0, 0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0, 0]), goal: Float32Array.from([-0.85, -0.5, 0.82, 0.6]), initLogit: [2.2, 0.6, -2.1, -0.4], reversal: true },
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
      const x = heldOutX[r], y = heldOutY[r];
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
    const preOut = new Float32Array(4), postOut = new Float32Array(4);
    for (const c of adaptCases) {
      runner.forward(c.x, preOut);
      for (let o = 0; o < 4; o++) preSq += ((c.goal[o] ?? 0) - (preOut[o] ?? 0)) ** 2;
      runner.adapt(c.x, c.goal, postOut);
      for (let o = 0; o < 4; o++) {
        const y1 = postOut[o] ?? 0, g = c.goal[o] ?? 0;
        postSq += (g - y1) ** 2;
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
      const x = heldOutX[r], base = baselineHeld[r];
      if (!x || !base) continue;
      runner.forward(x, heldOut);
      for (let o = 0; o < 4; o++) {
        forgetSq += ((heldOut[o] ?? 0) - (base[o] ?? 0)) ** 2;
        fPts += 1;
      }
    }
    return {
      reductionPct: (1 - Math.sqrt(postSq / nPts) / Math.sqrt(preSq / nPts)) * 100,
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

  test("P1 #2 (r2), P2 #3 (r2), atomic setWeights (distinct prefix), and NaN/Inf/1e40/1e20 handling", () => {
    const runner = createOnlineAdaptRunner(onlineAdaptMod.createProgram(), { inDim: 2, outDim: 2 });
    try {
      const w = new Float32Array(64);
      w[0] = 0.25;
      w[17] = -0.5;
      runner.setWeights(w, [0.1, -0.1]);

      // Nit: put a distinct valid weight (0.99 != 0.25) BEFORE the NaN so partial writes fail
      const badW = new Float32Array(w);
      badW[0] = 0.99;
      badW[63] = Number.NaN;
      expect(() => runner.setWeights(badW)).toThrow(RangeError);
      expect(runner.program.tables.AdaptWeights.w[0]).toBeCloseTo(0.25, 6);

      for (const badVal of [Number.NaN, Number.POSITIVE_INFINITY, 1e40]) {
        expect(() => runner.adapt([badVal, 1], [0.5, 0.5])).toThrow(RangeError);
        expect(() => runner.adapt([1, 1], [badVal, 0.5])).toThrow(RangeError);
        expect(() => runner.forward([badVal, 1])).toThrow(RangeError);
      }
      expect(runner.program.tables.AdaptStats.updates[0]).toBe(0);

      // P1 #2 (r2) exact Astra repro: post-update logit overflow must be rejected BEFORE mutating w/updates/logit
      const pRepro = onlineAdaptMod.createProgram();
      try {
        pRepro.actions.adapt_init(3, 1, 1, 0, 2e38, 0);
        pRepro.tables.AdaptWeights.w[0] = 3.3e18;
        pRepro.tables.AdaptWeights.w[1] = -2.4e18;
        pRepro.tables.AdaptWeights.w[2] = -2.4e18;
        pRepro.tables.AdaptInput.x[0] = 1e20;
        pRepro.tables.AdaptInput.x[1] = 1e20;
        pRepro.tables.AdaptInput.x[2] = 1e20;
        pRepro.tables.AdaptInput.goal[0] = 0.99;
        const w0Before = pRepro.tables.AdaptWeights.w[0];
        pRepro.actions.adapt_step();
        expect(pRepro.tables.AdaptScratch.last_ok[0]).toBe(0);
        expect(pRepro.tables.AdaptStats.updates[0]).toBe(0);
        expect(pRepro.tables.AdaptWeights.w[0]).toBe(w0Before);
        expect(Number.isFinite(pRepro.tables.AdaptOut.logit[0] ?? Number.NaN)).toBe(true);
      } finally {
        pRepro.dispose?.();
      }

      // P2 #3 (r2) exact Astra repro: overflow in forward/adapt must throw RangeError, never return stale 0.462117 or NaN
      const rStale = createOnlineAdaptRunner(onlineAdaptMod.createProgram(), { inDim: 2, outDim: 1 });
      try {
        const sw = new Float32Array(64);
        sw[0] = 1e20;
        sw[1] = -1e20;
        rStale.setWeights(sw, [0.5, 0, 0, 0]);
        const warmPred = rStale.forward([0, 0]);
        expect(warmPred[0]).toBeCloseTo(Math.tanh(0.5), 5);
        expect(() => rStale.forward([1e20, 2e20])).toThrow(RangeError);
        expect(rStale.program.tables.AdaptScratch.last_ok[0]).toBe(0);
        expect(() => rStale.adapt([1e20, 2e20], [0.5])).toThrow(RangeError);
        expect(rStale.program.tables.AdaptStats.updates[0]).toBe(0);
      } finally {
        rStale.dispose();
      }

      // P1 #1 (r3) exact Astra SIMD-vs-scalar repro: 8-feature lane cancellation must never commit NaN with last_ok=1
      const rSimd = createOnlineAdaptRunner(onlineAdaptMod.createProgram(), { inDim: 8, outDim: 1, gain: 0.9, ridge: 0.1, dzClamp: 3.5, biasLr: 0 });
      try {
        const wSimd = new Float32Array(64);
        const pat = [1, 1, -1, -1, 1, 1, -1, -1];
        for (let i = 0; i < 8; i++) wSimd[i] = (pat[i] ?? 0) * 1e18;
        rSimd.setWeights(wSimd, [0, 0, 0, 0]);
        const x8 = Array.from({ length: 8 }, () => 1e20);
        const fwd = rSimd.forward(x8);
        expect(Number.isFinite(fwd[0] ?? Number.NaN)).toBe(true);
        const stepOut = new Float32Array(1);
        const st = rSimd.adapt(x8, [0.5], stepOut);
        expect(st.updates).toBe(1);
        expect(rSimd.program.tables.AdaptScratch.last_ok[0]).toBe(1);
        expect(Number.isFinite(stepOut[0] ?? Number.NaN)).toBe(true);
        for (let i = 0; i < 8; i++) {
          expect(Number.isFinite(rSimd.program.tables.AdaptWeights.w[i] ?? Number.NaN)).toBe(true);
        }
      } finally {
        rSimd.dispose();
      }

      // Finite f32 1e20 on clean weights succeeds with finite post-update weights & predictions
      runner.resetWeights();
      const predOut = new Float32Array(2);
      const metrics = runner.adapt([1e20, 0], [0.8, -0.6], predOut);
      expect(metrics.updates).toBe(1);
      expect(Number.isFinite(predOut[0] ?? Number.NaN)).toBe(true);
      expect(Number.isFinite(predOut[1] ?? Number.NaN)).toBe(true);
    } finally {
      runner.dispose();
    }
  });

  test("slab single source of truth across restore/fork, clamp parity, and AbortSignal", async () => {
    const rt = new SlabRuntime(onlineAdaptMod);
    try {
      const runner = createOnlineAdaptRunner(rt.program, { inDim: 2, outDim: 2, gain: 0.8, ridge: 0.1 });
      const w = new Float32Array(64);
      w[1] = 0.7;
      w[17] = -0.6;
      runner.setWeights(w, [0.05, -0.05]);
      const beforePred = runner.forward([0, 1]);
      const beforeHash = rt.program.actions.hull_slab_hash();
      const snap = rt.snapshot();
      // First rejection from last_ok=1 and @ephemeral AdaptScratch mutations must not alter hull_slab_hash()
      const wOvf = new Float32Array(64);
      wOvf[0] = 1e20;
      wOvf[1] = -1e20;
      runner.setWeights(wOvf, [0.5, 0]);
      rt.program.tables.AdaptInput.x.set([1e20, 2e20]);
      expect(rt.program.tables.AdaptScratch.last_ok[0]).toBe(1);
      const hashBeforeReject = rt.program.actions.hull_slab_hash();
      rt.program.actions.adapt_step();
      expect(rt.program.tables.AdaptScratch.last_ok[0]).toBe(0);
      expect(rt.program.actions.hull_slab_hash()).toBe(hashBeforeReject);
      rt.program.tables.AdaptScratch.cand_w[0] = 12345.0;
      expect(rt.program.actions.hull_slab_hash()).toBe(hashBeforeReject);
      rt.restore(snap);
      expect(rt.program.actions.hull_slab_hash()).toBe(beforeHash);

      runner.configure({ inDim: 1, outDim: 1, gain: 9.0, ridge: -3.0, dzClamp: 0.001, biasLr: 5.0 });
      expect(runner.getConfig()).toEqual({
        inDim: 1, outDim: 1, gain: 2.0, ridge: 0.0, dzClamp: Math.fround(0.05), biasLr: 1.0,
      });

      rt.restore(snap);
      expect(runner.getConfig().inDim).toBe(2);
      expect(Array.from(runner.forward([0, 1]))).toEqual(Array.from(beforePred));

      const forked = rt.fork();
      try {
        const attached = createOnlineAdaptRunner(forked.program, { initialize: false });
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
