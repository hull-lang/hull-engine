// Unit & live Hull 0.12 integration tests for `core/host/bench.ts`:
// numerical parity (incl. NaN/Inf fail-closed), interleaved A/B + control drift,
// and live `hull check --wgsl --json` post-inject compute/frag cost parsing.

import { describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { resolveHullBin } from "@hull-lang/vite";
import { measureParity, parseWgslCostReport, runInterleavedAB } from "../../core/host/bench.ts";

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

describe("core/host/bench measureParity", () => {
  test("computes exact finite error norms and fails closed on NaN / +/-Infinity", () => {
    const exact = measureParity([1, 2, 3], [1, 2, 3]);
    expect(exact).toEqual({
      count: 3,
      finiteCount: 3,
      nonFiniteCount: 0,
      allFinite: true,
      maxAbsErr: 0,
      rmsErr: 0,
      meanAbsErr: 0,
    });

    const perturbed = measureParity([1.1, 2.2, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]);
    expect(perturbed.allFinite).toBe(true);
    expect(perturbed.maxAbsErr).toBeCloseTo(0.2, 6);
    expect(perturbed.meanAbsErr).toBeCloseTo(0.075, 6);
    expect(perturbed.rmsErr).toBeCloseTo(Math.sqrt((0.01 + 0.04) / 4), 6);

    const withNan = measureParity([1.0, Number.NaN, 3.0], [1.0, 2.0, 3.0]);
    expect(withNan.allFinite).toBe(false);
    expect(withNan.finiteCount).toBe(2);
    expect(withNan.nonFiniteCount).toBe(1);
    expect(withNan.maxAbsErr).toBe(Number.POSITIVE_INFINITY);
    expect(withNan.rmsErr).toBe(Number.POSITIVE_INFINITY);
    expect(withNan.meanAbsErr).toBe(Number.POSITIVE_INFINITY);

    const withInf = measureParity([1.0, 2.0], [1.0, Number.NEGATIVE_INFINITY]);
    expect(withInf.allFinite).toBe(false);
    expect(withInf.nonFiniteCount).toBe(1);

    expect(() => measureParity([1, 2], [1])).toThrow(RangeError);
  });
});

describe("core/host/bench runInterleavedAB", () => {
  test("computes deterministic interleaved A/B stats and validates untouched control drift", () => {
    let clock = 0;
    const order: string[] = [];
    const res = runInterleavedAB({
      warmup: 2,
      iterations: 10,
      maxControlDriftPct: 1.5,
      nowMs: () => clock,
      baseline: () => {
        order.push("A");
        clock += 2.0;
      },
      candidate: () => {
        order.push("B");
        clock += 1.0;
      },
      control: () => {
        order.push("C");
        clock += 1.0;
      },
    });

    expect(res.iterations).toBe(10);
    expect(res.baselineMs).toBeCloseTo(2.0, 6);
    expect(res.candidateMs).toBeCloseTo(1.0, 6);
    expect(res.speedup).toBeCloseTo(2.0, 6);
    expect(res.median).toEqual({ baseline: 2.0, candidate: 1.0 });
    expect(res.min).toEqual({ baseline: 2.0, candidate: 1.0 });
    expect(res.p95).toEqual({ baseline: 2.0, candidate: 1.0 });
    expect(res.controlDriftPct).toBeCloseTo(0, 6);
    expect(res.controlValid).toBe(true);
    // Warmup (2x A,B,C = 6 calls) followed by alternating A,B,C then B,A,C
    expect(order.slice(6, 12)).toEqual(["A", "B", "C", "B", "A", "C"]);
  });

  test("rejects noisy runs when untouched control drifts > maxControlDriftPct", () => {
    let clock = 0;
    let ctrlCalls = 0;
    const noisy = runInterleavedAB({
      warmup: 0,
      iterations: 8,
      maxControlDriftPct: 1.5,
      nowMs: () => clock,
      baseline: () => {
        clock += 2.0;
      },
      candidate: () => {
        clock += 1.5;
      },
      control: () => {
        ctrlCalls += 1;
        // First half: 1.0 ms; second half: 1.05 ms (+5% drift > 1.5% threshold)
        clock += ctrlCalls <= 4 ? 1.0 : 1.05;
      },
    });

    expect(noisy.controlDriftPct).toBeCloseTo(5.0, 4);
    expect(noisy.controlValid).toBe(false);
  });

  test("runs live performance.now() timing cleanly", () => {
    let sink = 0;
    const live = runInterleavedAB({
      warmup: 2,
      iterations: 6,
      baseline: () => {
        for (let i = 0; i < 400; i++) sink += Math.sin(i);
      },
      candidate: () => {
        for (let i = 0; i < 100; i++) sink += Math.sin(i);
      },
    });
    expect(Number.isFinite(sink)).toBe(true);
    expect(live.controlValid).toBe(true);
    expect(live.baselineMs).toBeGreaterThanOrEqual(0);
    expect(live.candidateMs).toBeGreaterThanOrEqual(0);
    expect(live.min.baseline).toBeLessThanOrEqual(live.median.baseline);
    expect(live.median.baseline).toBeLessThanOrEqual(live.p95.baseline);
  });
});

describe("core/host/bench parseWgslCostReport (live Hull 0.12 --wgsl --json)", () => {
  test("parses live compiled compute.wgsl and render.wgsl cost reports and enforces budgets", () => {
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
      expect(computeReport.computeCosts.length).toBeGreaterThanOrEqual(1);
      const stepCost = computeReport.computeCosts.find((c) => c.name === "step_particles");
      expect(stepCost).toBeDefined();
      expect(stepCost?.peakLiveScalars ?? 0).toBeGreaterThan(0);
      expect(stepCost?.peakLine ?? 0).toBeGreaterThan(0);
      expect(stepCost?.peakLiveVars.length ?? 0).toBeGreaterThan(0);
      expect(stepCost?.aluOps ?? 0).toBeGreaterThan(0);
      expect(stepCost?.memOps ?? 0).toBeGreaterThan(0);

      // Tight live-scalar budget must fail closed with peakLine + peakLiveVars details
      const strictCompute = parseWgslCostReport(computeJson, { maxLiveScalars: 4 });
      expect(strictCompute.ok).toBe(false);
      expect(strictCompute.violations.length).toBeGreaterThan(0);
      const firstV = strictCompute.violations[0];
      expect(firstV?.kind).toBe("live_scalars");
      expect(firstV?.peakLine ?? 0).toBeGreaterThan(0);
      expect(firstV?.peakLiveVars?.length ?? 0).toBeGreaterThan(0);

      const renderReport = parseWgslCostReport(renderJson, { maxUnconditionalTaps: 0 });
      expect(renderReport.ok).toBe(true);
      expect(renderReport.violations).toEqual([]);
      expect(renderReport.fragCosts.some((f) => f.name === "fs_sky" && f.unconditionalTaps === 0)).toBe(true);

      // Synthetic tap-budget violation + malformed payload checks
      const tapFail = parseWgslCostReport(
        JSON.stringify({
          ok: true,
          file: "synthetic.wgsl",
          compute_costs: [],
          frag_costs: [{ name: "fs_heavy", unconditional_taps: 3, total_taps: 5, loop_samples: 0 }],
          diagnostics: [],
        }),
        { maxUnconditionalTaps: 1 },
      );
      expect(tapFail.ok).toBe(false);
      expect(tapFail.violations[0]?.kind).toBe("unconditional_taps");
      expect(() => parseWgslCostReport("{bad json")).toThrow();
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
