// Unit & live Hull 0.12 integration tests for `core/host/bench.ts`:
// overflow-safe parity, interleaved A/B + control drift + per-sample coarse-clock guard,
// and fail-closed `hull check --wgsl --json` post-inject cost report parsing.

import { describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { measureParity, parseWgslCostReport, runInterleavedAB } from "../../core/host/bench.ts";
import { runHull } from "../_hull_bin.ts";

describe("core/host/bench measureParity", () => {
  test("computes finite norms, fails closed on NaN/Inf, and handles 1e200 / 1e-200 safely", () => {
    expect(measureParity([1, 2, 3], [1, 2, 3])).toEqual({
      count: 3, finiteCount: 3, nonFiniteCount: 0, allFinite: true, maxAbsErr: 0, rmsErr: 0, meanAbsErr: 0,
    });

    const perturbed = measureParity([1.1, 2.2, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]);
    expect(perturbed.maxAbsErr).toBeCloseTo(0.2, 6);
    expect(perturbed.meanAbsErr).toBeCloseTo(0.075, 6);
    expect(perturbed.rmsErr).toBeCloseTo(Math.sqrt((0.01 + 0.04) / 4), 6);

    const huge = measureParity([1e200, 1e200], [0, 0]);
    expect(huge).toMatchObject({ allFinite: true, maxAbsErr: 1e200, meanAbsErr: 1e200, rmsErr: 1e200 });

    const tiny = measureParity([1e-200, 1e-200], [0, 0]);
    expect(tiny).toMatchObject({ allFinite: true, maxAbsErr: 1e-200, meanAbsErr: 1e-200, rmsErr: 1e-200 });

    const withNan = measureParity([1.0, Number.NaN, 3.0], [1.0, 2.0, 3.0]);
    expect(withNan).toMatchObject({
      allFinite: false, nonFiniteCount: 1,
      maxAbsErr: Number.POSITIVE_INFINITY, rmsErr: Number.POSITIVE_INFINITY, meanAbsErr: Number.POSITIVE_INFINITY,
    });
    expect(() => measureParity([1, 2], [1])).toThrow(RangeError);
  });
});

describe("core/host/bench runInterleavedAB", () => {
  test("computes interleaved A/B stats, rejects control drift, and P2 #8 rejects ANY unresolved sample", () => {
    let clock = 0;
    const order: string[] = [];
    const res = runInterleavedAB({
      warmup: 2, iterations: 10, maxControlDriftPct: 1.5, nowMs: () => clock,
      baseline: () => { order.push("A"); clock += 2.0; },
      candidate: () => { order.push("B"); clock += 1.0; },
      control: () => { order.push("C"); clock += 1.0; },
    });
    expect(res.speedup).toBeCloseTo(2.0, 6);
    expect(res.controlValid).toBe(true);
    expect(order.slice(6, 12)).toEqual(["A", "B", "C", "B", "A", "C"]);

    let nClock = 0, ctrlCalls = 0;
    const noisy = runInterleavedAB({
      warmup: 0, iterations: 8, maxControlDriftPct: 1.5, nowMs: () => nClock,
      baseline: () => { nClock += 2.0; },
      candidate: () => { nClock += 1.5; },
      control: () => { ctrlCalls += 1; nClock += ctrlCalls <= 4 ? 1.0 : 1.05; },
    });
    expect(noisy.controlDriftPct).toBeCloseTo(5.0, 4);
    expect(noisy.controlValid).toBe(false);

    // P2 #8 exact Astra repro: quantized coarse clock produces 0ms individual samples despite >0 median
    let t = 0;
    const quantized = runInterleavedAB({
      warmup: 0, iterations: 6, nowMs: () => Math.floor(t / 100),
      baseline: () => { t += 60; },
      candidate: () => { t += 60; },
      control: () => { t += 100; },
    });
    expect(quantized.controlValid).toBe(false);
    expect(Number.isNaN(quantized.speedup)).toBe(true);

    // P2 #6 (r3): non-finite clock tick [0, 1, 2, Infinity] must mark controlValid=false and speedup=NaN
    const ticks = [0, 1, 2, Number.POSITIVE_INFINITY];
    let ti = 0;
    const infClock = runInterleavedAB({
      warmup: 0, iterations: 1, nowMs: () => ticks[Math.min(ti++, ticks.length - 1)] ?? Number.POSITIVE_INFINITY,
      baseline: () => {},
      candidate: () => {},
    });
    expect(infClock.controlValid).toBe(false);
    expect(Number.isNaN(infClock.speedup)).toBe(true);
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
  test("parses live compute/render WGSL reports, validates budgets, integer counts, and advertised entry points", () => {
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
      const stepCost = computeReport.computeCosts.find((c) => c.name === "step_particles");
      expect(stepCost?.peakLine ?? 0).toBeGreaterThan(0);
      expect(stepCost?.peakLiveVars.length ?? 0).toBeGreaterThan(0);

      expect(parseWgslCostReport(computeJson, { maxLiveScalars: 4 }).ok).toBe(false);
      expect(parseWgslCostReport(renderJson, { maxUnconditionalTaps: 0 }).ok).toBe(true);

      // P2 #7: NaN / negative budgets fail closed (ok=false, kind=invalid_budget)
      const nanBudget = parseWgslCostReport(computeJson, { maxLiveScalars: Number.NaN });
      expect(nanBudget.ok).toBe(false);
      expect(nanBudget.violations[0]?.kind).toBe("invalid_budget");
      expect(parseWgslCostReport(renderJson, { maxUnconditionalTaps: -1 }).ok).toBe(false);

      // P2 #7: missing cost record for advertised entry point fails closed
      const missingCost = parseWgslCostReport(
        JSON.stringify({
          ok: true, file: "missing.wgsl", entry_points: 1,
          entry_point_list: [{ name: "missing_kernel", stage: "compute" }],
          compute_costs: [], frag_costs: [], diagnostics: [],
        }),
      );
      expect(missingCost.ok).toBe(false);
      expect(missingCost.violations[0]?.kind).toBe("missing_cost");

      // P2 #5 (r3) & P2 #7: missing entry_point_list, bad entry_points, unknown stage, fractional counts all fail closed
      expect(() => parseWgslCostReport('{"ok":true}')).toThrow();
      expect(() => parseWgslCostReport(runHull(["check", "--json", "core/surface.hull"]))).toThrow();
      expect(() =>
        parseWgslCostReport(JSON.stringify({ ok: true, file: "no_eps.wgsl", compute_costs: [], frag_costs: [], diagnostics: [] })),
      ).toThrow();
      expect(() =>
        parseWgslCostReport(
          JSON.stringify({ ok: true, file: "no_count.wgsl", entry_point_list: [], compute_costs: [], frag_costs: [], diagnostics: [] }),
        ),
      ).toThrow();
      expect(() =>
        parseWgslCostReport(
          JSON.stringify({
            ok: true, file: "neg_ep.wgsl", entry_points: -1, entry_point_list: [],
            compute_costs: [], frag_costs: [], diagnostics: [],
          }),
        ),
      ).toThrow();
      expect(() =>
        parseWgslCostReport(
          JSON.stringify({
            ok: true, file: "bad_stage.wgsl", entry_points: 1,
            entry_point_list: [{ name: "k", stage: "mesh" }],
            compute_costs: [], frag_costs: [], diagnostics: [],
          }),
        ),
      ).toThrow();
      expect(() =>
        parseWgslCostReport(
          JSON.stringify({
            ok: true, file: "frac.wgsl", entry_points: 1,
            entry_point_list: [{ name: "k", stage: "compute" }],
            compute_costs: [{ name: "k", peak_live_scalars: 19.5, peak_line: 10, peak_live_vars: [], alu_ops: 1, mem_ops: 1 }],
            frag_costs: [], diagnostics: [],
          }),
        ),
      ).toThrow();
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
