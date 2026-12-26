// Unit & live Hull 0.12 integration tests for `core/host/bench.ts`:
// overflow-safe parity, interleaved A/B + control drift + coarse-clock guard,
// and fail-closed `hull check --wgsl --json` post-inject cost report parsing.

import { describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { measureParity, parseWgslCostReport, runInterleavedAB } from "../../core/host/bench.ts";
import { runHull } from "../_hull_bin.ts";

describe("core/host/bench measureParity", () => {
  test("computes finite norms, fails closed on NaN/Inf, and handles 1e200 / 1e-200 without overflow/underflow", () => {
    expect(measureParity([1, 2, 3], [1, 2, 3])).toEqual({
      count: 3, finiteCount: 3, nonFiniteCount: 0, allFinite: true, maxAbsErr: 0, rmsErr: 0, meanAbsErr: 0,
    });

    const perturbed = measureParity([1.1, 2.2, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]);
    expect(perturbed.allFinite).toBe(true);
    expect(perturbed.maxAbsErr).toBeCloseTo(0.2, 6);
    expect(perturbed.meanAbsErr).toBeCloseTo(0.075, 6);
    expect(perturbed.rmsErr).toBeCloseTo(Math.sqrt((0.01 + 0.04) / 4), 6);

    // P2 #8: overflow-safe (1e200) and underflow-safe (1e-200)
    const huge = measureParity([1e200, 1e200], [0, 0]);
    expect(huge.allFinite).toBe(true);
    expect(huge.maxAbsErr).toBe(1e200);
    expect(huge.meanAbsErr).toBe(1e200);
    expect(huge.rmsErr).toBe(1e200);

    const tiny = measureParity([1e-200, 1e-200], [0, 0]);
    expect(tiny.allFinite).toBe(true);
    expect(tiny.maxAbsErr).toBe(1e-200);
    expect(tiny.meanAbsErr).toBe(1e-200);
    expect(tiny.rmsErr).toBe(1e-200);

    const withNan = measureParity([1.0, Number.NaN, 3.0], [1.0, 2.0, 3.0]);
    expect(withNan.allFinite).toBe(false);
    expect(withNan.nonFiniteCount).toBe(1);
    expect(withNan.maxAbsErr).toBe(Number.POSITIVE_INFINITY);
    expect(withNan.rmsErr).toBe(Number.POSITIVE_INFINITY);
    expect(withNan.meanAbsErr).toBe(Number.POSITIVE_INFINITY);

    expect(() => measureParity([1, 2], [1])).toThrow(RangeError);
  });
});

describe("core/host/bench runInterleavedAB", () => {
  test("computes deterministic interleaved A/B stats and validates untouched control drift", () => {
    let clock = 0;
    const order: string[] = [];
    const res = runInterleavedAB({
      warmup: 2, iterations: 10, maxControlDriftPct: 1.5, nowMs: () => clock,
      baseline: () => { order.push("A"); clock += 2.0; },
      candidate: () => { order.push("B"); clock += 1.0; },
      control: () => { order.push("C"); clock += 1.0; },
    });

    expect(res.baselineMs).toBeCloseTo(2.0, 6);
    expect(res.candidateMs).toBeCloseTo(1.0, 6);
    expect(res.speedup).toBeCloseTo(2.0, 6);
    expect(res.controlDriftPct).toBeCloseTo(0, 6);
    expect(res.controlValid).toBe(true);
    expect(order.slice(6, 12)).toEqual(["A", "B", "C", "B", "A", "C"]);
  });

  test("rejects noisy runs (>maxControlDriftPct) AND P2 #7 coarse/unresolved 0ms mock clocks", () => {
    let clock = 0;
    let ctrlCalls = 0;
    const noisy = runInterleavedAB({
      warmup: 0, iterations: 8, maxControlDriftPct: 1.5, nowMs: () => clock,
      baseline: () => { clock += 2.0; },
      candidate: () => { clock += 1.5; },
      control: () => { ctrlCalls += 1; clock += ctrlCalls <= 4 ? 1.0 : 1.05; },
    });
    expect(noisy.controlDriftPct).toBeCloseTo(5.0, 4);
    expect(noisy.controlValid).toBe(false);

    // P2 #7: unresolved coarse clock (candidate or control median == 0) must mark controlValid=false
    let coarseClock = 0;
    const coarseCand = runInterleavedAB({
      warmup: 0, iterations: 6, nowMs: () => coarseClock,
      baseline: () => { coarseClock += 1.0; },
      candidate: () => { /* unresolved 0ms */ },
      control: () => { coarseClock += 1.0; },
    });
    expect(coarseCand.controlValid).toBe(false);
    expect(Number.isNaN(coarseCand.speedup)).toBe(true);

    const coarseCtrl = runInterleavedAB({
      warmup: 0, iterations: 6, nowMs: () => coarseClock,
      baseline: () => { coarseClock += 2.0; },
      candidate: () => { coarseClock += 1.0; },
      control: () => { /* unresolved 0ms */ },
    });
    expect(coarseCtrl.controlValid).toBe(false);
    expect(coarseCtrl.controlDriftPct).toBe(Number.POSITIVE_INFINITY);
  });

  test("runs live performance.now() timing cleanly", () => {
    let sink = 0;
    const live = runInterleavedAB({
      warmup: 2, iterations: 6,
      baseline: () => { for (let i = 0; i < 4000; i++) sink += Math.sin(i); },
      candidate: () => { for (let i = 0; i < 1500; i++) sink += Math.sin(i); },
    });
    expect(Number.isFinite(sink)).toBe(true);
    expect(live.baselineMs).toBeGreaterThan(0);
    expect(live.candidateMs).toBeGreaterThan(0);
    expect(live.controlValid).toBe(true);
  });
});

describe("core/host/bench parseWgslCostReport (live Hull 0.12 --wgsl --json)", () => {
  test("parses live compute.wgsl & render.wgsl cost reports and enforces budgets + P2 #6 fail-closed schema", () => {
    const tmpDir = mkdtempSync(join(tmpdir(), "hull-bench-wgsl-"));
    try {
      const poolOut = join(tmpDir, "pool");
      const skyOut = join(tmpDir, "sky");
      runHull(["build", "parts/particles/pool.hull", "--target=wasm", "--format=esm", `--out=${poolOut}`]);
      runHull(["build", "parts/atmosphere/sky.hull", "--target=wasm", "--format=esm", `--out=${skyOut}`]);

      const computeJson = runHull(["check", "--wgsl", "--json", join(poolOut, "compute.wgsl")]);
      const renderJson = runHull(["check", "--wgsl", "--json", join(skyOut, "render.wgsl")]);

      const computeReport = parseWgslCostReport(computeJson, { maxLiveScalars: 64 });
      expect(computeReport.ok).toBe(true);
      expect(computeReport.violations).toEqual([]);
      const stepCost = computeReport.computeCosts.find((c) => c.name === "step_particles");
      expect(stepCost?.peakLiveScalars ?? 0).toBeGreaterThan(0);
      expect(stepCost?.peakLine ?? 0).toBeGreaterThan(0);
      expect(stepCost?.peakLiveVars.length ?? 0).toBeGreaterThan(0);

      const strictCompute = parseWgslCostReport(computeJson, { maxLiveScalars: 4 });
      expect(strictCompute.ok).toBe(false);
      expect(strictCompute.violations[0]?.kind).toBe("live_scalars");
      expect(strictCompute.violations[0]?.peakLine ?? 0).toBeGreaterThan(0);

      const renderReport = parseWgslCostReport(renderJson, { maxUnconditionalTaps: 0 });
      expect(renderReport.ok).toBe(true);
      expect(renderReport.fragCosts.some((f) => f.name === "fs_sky" && f.unconditionalTaps === 0)).toBe(true);

      // P2 #6: reject minimal {"ok":true}, non-WGSL hull check --json output, and string numeric counts
      expect(() => parseWgslCostReport('{"ok":true}')).toThrow();
      const nonWgslJson = runHull(["check", "--json", "core/surface.hull"]);
      expect(() => parseWgslCostReport(nonWgslJson)).toThrow();
      expect(() =>
        parseWgslCostReport(
          JSON.stringify({
            ok: true, file: "bad.wgsl",
            compute_costs: [{ name: "k", peak_live_scalars: "19", peak_line: 10, peak_live_vars: [], alu_ops: 1, mem_ops: 1 }],
            frag_costs: [], diagnostics: [],
          }),
        ),
      ).toThrow();
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
