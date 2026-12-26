// Unit & regression tests for `parts/nn/ortho_cell.hull` + `parts/nn/ortho_cell.ts`:
// 64-step norm conservation, scale invariance (1e-7 & 1e20), atomic writes, DyT bounds, attach, AbortSignal.

import { describe, expect, test } from "bun:test";
import { SlabRuntime } from "../../core/host/runtime.ts";
import { createOrthoCellRunner, loadOrthoCellProgram } from "../../parts/nn/ortho_cell.ts";
import * as orthoCellMod from "../../dist/ortho-cell/program.js";
import { runHull } from "../_hull_bin.ts";

describe("parts/nn/ortho_cell (Elementwise DyT + O(k) Scale-Invariant Householder)", () => {
  test("passes hull check --budget", () => {
    expect(runHull(["check", "--budget", "parts/nn/ortho_cell.hull"])).toMatch(/budget\[PASS\]/);
  });

  test("pure O(k) Householder conserves ||h||_2 within 1e-4 over T=64 steps and is involutive", () => {
    const runner = createOrthoCellRunner(orthoCellMod.createProgram(), { dim: 16, alpha: 1.0, beta: 2.0 });
    try {
      const h0 = Float32Array.from({ length: 16 }, (_, i) => Math.sin(i * 0.7 + 0.3) * 1.5);
      const norm0 = Math.sqrt(h0.reduce((s, v) => s + v * v, 0));

      runner.setState(h0);
      const vOnce = Float32Array.from({ length: 16 }, (_, i) => Math.cos(i * 1.3 + 0.5));
      runner.applyHouseholder(vOnce);
      runner.applyHouseholder(vOnce);
      const afterTwice = runner.readState();
      for (let i = 0; i < 16; i++) {
        expect(Math.abs((afterTwice[i] ?? 0) - (h0[i] ?? 0))).toBeLessThan(1e-5);
      }

      runner.setState(h0);
      let lastNorm = norm0;
      for (let t = 0; t < 64; t++) {
        const vt = Float32Array.from({ length: 16 }, (_, i) => Math.sin((t + 1) * 1.13 + i * 0.67));
        lastNorm = runner.applyHouseholder(vt).norm;
      }
      expect(Math.abs(lastNorm - norm0)).toBeLessThan(1e-4);
    } finally {
      runner.dispose();
    }
  });

  test("P2 #1 & #4: scale invariance ([1e-39, 0], [1e-7, 0], [1e20, 0] -> [-1, 2]), DyT subnormal safety, atomic writes", () => {
    const runner = createOrthoCellRunner(orthoCellMod.createProgram(), { dim: 2, alpha: 1.0, beta: 2.0 });
    try {
      for (const v of [[1e-39, 0], [1e-7, 0], [1e20, 0]]) {
        runner.setState([1, 2]);
        runner.applyHouseholder(v);
        const h = runner.readState();
        expect(h[0]).toBeCloseTo(-1, 5);
        expect(h[1]).toBeCloseTo(2, 5);
      }

      // P2 #4 (r3) exact Astra repro: huge h=[2e38, 2] + subnormal v=[1e-39, 0] -> exact [-2e38, 2] & finite DyT
      runner.setState([2e38, 2]);
      runner.applyHouseholder([1e-39, 0]);
      const hHuge = runner.readState();
      expect(hHuge[0]).toBe(Math.fround(-2e38));
      expect(hHuge[1]).toBeCloseTo(2, 5);

      runner.setState([2e38, 2]);
      runner.stepDyT([0, 0], [1e-39, 0]);
      const dytHuge = runner.readState();
      expect(dytHuge[0]).toBeCloseTo(-1, 5);
      expect(dytHuge[1]).toBeCloseTo(Math.tanh(2), 5);

      // P2 #4: subnormal v=[1e-39, 0] in stepDyT produces finite non-NaN output
      runner.setState([1, 2]);
      runner.stepDyT([0, 0], [1e-39, 0]);
      const dytSub = runner.readState();
      expect(Number.isFinite(dytSub[0] ?? Number.NaN)).toBe(true);
      expect(Number.isFinite(dytSub[1] ?? Number.NaN)).toBe(true);
      expect(dytSub[0]).toBeCloseTo(Math.tanh(-1), 5);
      expect(dytSub[1]).toBeCloseTo(Math.tanh(2), 5);

      // Exact zero vector acts as identity
      runner.setState([1, 2]);
      runner.applyHouseholder([0, 0]);
      expect(Array.from(runner.readState())).toEqual([1, 2]);

      // Atomic setState rejects [4, NaN] leaving [1, 2] untouched
      expect(() => runner.setState([4, Number.NaN])).toThrow(RangeError);
      expect(Array.from(runner.readState())).toEqual([1, 2]);
      expect(() => runner.setInputAffine([2, 1e40])).toThrow(RangeError);
      expect(() => runner.setDyTParams(1.0, [2, Number.POSITIVE_INFINITY])).toThrow(RangeError);
    } finally {
      runner.dispose();
    }
  });

  test("DyT-snapped recurrent stepping stays strictly bounded and bit-exact deterministic", () => {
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
        expect(Number.isFinite(va)).toBe(true);
        expect(va).toBe(hB[i] ?? Number.NaN);
        expect(Math.abs(va)).toBeLessThanOrEqual(Math.abs(gamma[i] ?? 1) + Math.abs(shift[i] ?? 0) + 1e-5);
      }
    } finally {
      rA.dispose();
      rB.dispose();
    }
  });

  test("P2 #9 & #10: attach to forked slab without reset and reject pre-aborted AbortSignal", async () => {
    const rt = new SlabRuntime(orthoCellMod);
    try {
      const runner = createOrthoCellRunner(rt.program, { dim: 4, alpha: 1.0, beta: 2.0 });
      runner.setState([1, -2, 3, -4]);
      const forked = rt.fork();
      try {
        const attached = createOrthoCellRunner(forked.program, { initialize: false });
        expect(attached.dim).toBe(4);
        expect(Array.from(attached.readState())).toEqual([1, -2, 3, -4]);
      } finally {
        forked.dispose();
      }
    } finally {
      rt.dispose();
    }

    const ac = new AbortController();
    ac.abort();
    await expect(loadOrthoCellProgram(ac.signal)).rejects.toMatchObject({ name: "AbortError" });
  });

  test("preserves small reflected components alongside 2e38 orthogonal entries in Householder and DyT", () => {
    const r = createOrthoCellRunner(orthoCellMod.createProgram(), { dim: 2, alpha: 1.0, beta: 2.0 });
    try {
      r.setState([2e38, 1e-8]);
      r.applyHouseholder([0, 1]);
      const hRef = r.readState();
      expect(hRef[0]).toBe(Math.fround(2e38));
      expect(Math.abs((hRef[1] ?? 0) + 1e-8)).toBeLessThan(1e-13);

      r.setState([2e38, 1e-8]);
      r.stepDyT([0, 0], [0, 1]);
      const hDyt = r.readState();
      expect(Math.abs((hDyt[0] ?? 0) - 1.0)).toBeLessThan(1e-6);
      expect(hDyt[1] ?? 0).toBeLessThan(0);
      expect(Math.abs((hDyt[1] ?? 0) + 1e-8)).toBeLessThan(1e-13);

      // Exact zero dot product (v ⊥ h) with large components must not introduce non-power-of-2 scaling drift
      const rOrtho = createOrthoCellRunner(orthoCellMod.createProgram(), { dim: 4, alpha: 1.0, beta: 2.0 });
      try {
        rOrtho.setState([3e8, -1e8, -4e8, 0]);
        rOrtho.applyHouseholder([1, 1, 0.5, 1]);
        expect(Array.from(rOrtho.readState())).toEqual([3e8, -1e8, -4e8, 0]);
        rOrtho.stepDyT([0, 0, 0, 0], [1, 1, 0.5, 1]);
        expect(rOrtho.readState()[3]).toBe(0);
      } finally {
        rOrtho.dispose();
      }
      // Kahan-compensated dot product cancels large exact-zero sums cleanly
      const rCancel = createOrthoCellRunner(orthoCellMod.createProgram(), { dim: 5, alpha: 1.0, beta: 2.0 });
      try {
        rCancel.setState([1e10, 5e9, -1e10, 0, -5e9]);
        rCancel.applyHouseholder([1, 1, 1, 1, 1]);
        expect(rCancel.readState()[3]).toBe(0);
        rCancel.setState([1e10, 5e9, -1e10, 0, -5e9]);
        rCancel.stepDyT([0, 0, 0, 0, 0], [1, 1, 1, 1, 1]);
        expect(rCancel.readState()[3]).toBe(0);
      } finally {
        rCancel.dispose();
      }
    } finally {
      r.dispose();
    }
  });
});
