// Reusable headless kernel micro-bench, overflow-safe parity checker, and fail-closed
// Hull 0.12+ `hull check --wgsl --json` cost report parser. Zero dependencies.

export interface ParityReport {
  readonly count: number;
  readonly finiteCount: number;
  readonly nonFiniteCount: number;
  readonly allFinite: boolean;
  readonly maxAbsErr: number;
  readonly rmsErr: number;
  readonly meanAbsErr: number;
}

export interface InterleavedABOptions {
  readonly baseline: () => void;
  readonly candidate: () => void;
  readonly warmup?: number;
  readonly iterations?: number;
  readonly control?: () => void;
  readonly maxControlDriftPct?: number;
  readonly nowMs?: () => number;
}

export interface ArmPairMetric {
  readonly baseline: number;
  readonly candidate: number;
}

export interface InterleavedABResult {
  readonly iterations: number;
  readonly baselineMs: number;
  readonly candidateMs: number;
  readonly speedup: number;
  readonly median: ArmPairMetric;
  readonly min: ArmPairMetric;
  readonly p95: ArmPairMetric;
  readonly controlDriftPct: number;
  readonly controlValid: boolean;
}

export interface WgslCostBudget {
  readonly maxLiveScalars?: number;
  readonly maxUnconditionalTaps?: number;
}

export interface WgslComputeCost {
  readonly name: string;
  readonly peakLiveScalars: number;
  readonly peakLine: number;
  readonly peakLiveVars: readonly string[];
  readonly aluOps: number;
  readonly memOps: number;
}

export interface WgslFragCost {
  readonly name: string;
  readonly unconditionalTaps: number;
  readonly totalTaps: number;
  readonly loopSamples: number;
}

export interface WgslDiagnostic {
  readonly code: string;
  readonly severity: string;
  readonly line: number;
  readonly col: number;
  readonly message: string;
}

export interface WgslBudgetViolation {
  readonly kind: "diagnostic" | "live_scalars" | "unconditional_taps";
  readonly entryPoint: string;
  readonly actual: number;
  readonly limit: number;
  readonly message: string;
  readonly peakLine?: number;
  readonly peakLiveVars?: readonly string[];
}

export interface WgslCostReport {
  readonly ok: boolean;
  readonly file: string;
  readonly violations: readonly WgslBudgetViolation[];
  readonly computeCosts: readonly WgslComputeCost[];
  readonly fragCosts: readonly WgslFragCost[];
  readonly diagnostics: readonly WgslDiagnostic[];
}

/** Overflow/underflow-safe max-scaled elementwise parity; fails closed on NaN/Inf. */
export function measureParity(actual: ArrayLike<number>, reference: ArrayLike<number>): ParityReport {
  const count = actual.length;
  if (count !== reference.length) throw new RangeError(`measureParity length mismatch: actual=${count}, reference=${reference.length}`);
  if (count === 0) return { count: 0, finiteCount: 0, nonFiniteCount: 0, allFinite: true, maxAbsErr: 0, rmsErr: 0, meanAbsErr: 0 };

  let finiteCount = 0;
  let maxAbsErr = 0;
  let maxHalfErr = 0;
  let diffOverflowed = false;
  for (let i = 0; i < count; i++) {
    const a = actual[i] ?? Number.NaN;
    const r = reference[i] ?? Number.NaN;
    if (!Number.isFinite(a) || !Number.isFinite(r)) continue;
    finiteCount += 1;
    const d = Math.abs(a - r);
    if (Number.isFinite(d)) {
      if (d > maxAbsErr) maxAbsErr = d;
    } else {
      diffOverflowed = true;
      const hd = Math.abs(a * 0.5 - r * 0.5);
      if (hd > maxHalfErr) maxHalfErr = hd;
    }
  }
  const nonFiniteCount = count - finiteCount;
  if (nonFiniteCount > 0) {
    return {
      count, finiteCount, nonFiniteCount, allFinite: false,
      maxAbsErr: Number.POSITIVE_INFINITY, rmsErr: Number.POSITIVE_INFINITY, meanAbsErr: Number.POSITIVE_INFINITY,
    };
  }
  if (!diffOverflowed && maxAbsErr === 0) {
    return { count, finiteCount, nonFiniteCount: 0, allFinite: true, maxAbsErr: 0, rmsErr: 0, meanAbsErr: 0 };
  }
  const mult = diffOverflowed ? 0.5 : 1;
  const scale = diffOverflowed ? (maxHalfErr > 0 ? maxHalfErr : 1) : maxAbsErr;
  let sumAbs = 0;
  let sumSq = 0;
  for (let i = 0; i < count; i++) {
    const s = Math.abs((actual[i] ?? 0) * mult - (reference[i] ?? 0) * mult) / scale;
    sumAbs += s;
    sumSq += s * s;
  }
  const undo = diffOverflowed ? 2 : 1;
  return {
    count, finiteCount, nonFiniteCount: 0, allFinite: true,
    maxAbsErr: diffOverflowed ? Number.POSITIVE_INFINITY : maxAbsErr,
    rmsErr: scale * Math.sqrt(sumSq / count) * undo,
    meanAbsErr: scale * (sumAbs / count) * undo,
  };
}

function quantileSorted(sorted: readonly number[], q: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0] ?? 0;
  const pos = (n - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const a = sorted[lo] ?? 0;
  return a + ((sorted[hi] ?? a) - a) * (pos - lo);
}

function summarizeSamples(samples: readonly number[]): { readonly median: number; readonly min: number; readonly p95: number } {
  const sorted = [...samples].sort((a, b) => a - b);
  return { median: quantileSorted(sorted, 0.5), min: sorted[0] ?? 0, p95: quantileSorted(sorted, 0.95) };
}

/** Interleaved A/B micro-bench with untouched-control drift rejection and unresolved-clock guard. */
export function runInterleavedAB(options: InterleavedABOptions): InterleavedABResult {
  const warmup = options.warmup ?? 5;
  const iterations = options.iterations ?? 25;
  const maxControlDriftPct = options.maxControlDriftPct ?? 1.5;
  const nowMs = options.nowMs ?? (() => performance.now());

  if (!Number.isInteger(warmup) || warmup < 0) throw new RangeError(`warmup must be integer >= 0 (got ${warmup})`);
  if (!Number.isInteger(iterations) || iterations < 1) throw new RangeError(`iterations must be integer >= 1 (got ${iterations})`);
  if (!Number.isFinite(maxControlDriftPct) || maxControlDriftPct < 0) {
    throw new RangeError(`maxControlDriftPct must be finite >= 0 (got ${maxControlDriftPct})`);
  }

  for (let i = 0; i < warmup; i++) {
    options.baseline();
    options.candidate();
    if (options.control) options.control();
  }

  const timeCall = (fn: () => void): number => {
    const t0 = nowMs();
    fn();
    return Math.max(0, nowMs() - t0);
  };

  const baseSamples: number[] = [];
  const candSamples: number[] = [];
  const ctrlSamples: number[] = [];
  for (let i = 0; i < iterations; i++) {
    if (i % 2 === 0) {
      baseSamples.push(timeCall(options.baseline));
      candSamples.push(timeCall(options.candidate));
    } else {
      candSamples.push(timeCall(options.candidate));
      baseSamples.push(timeCall(options.baseline));
    }
    if (options.control) {
      ctrlSamples.push(timeCall(options.control));
      if (iterations === 1) ctrlSamples.push(timeCall(options.control));
    }
  }

  const baseStats = summarizeSamples(baseSamples);
  const candStats = summarizeSamples(candSamples);
  const armsResolved = baseStats.median > 0 && candStats.median > 0;

  let controlDriftPct = 0;
  let controlValid = armsResolved;
  if (options.control && ctrlSamples.length >= 2) {
    const mid = Math.floor(ctrlSamples.length / 2);
    const firstMed = summarizeSamples(ctrlSamples.slice(0, mid)).median;
    const secondMed = summarizeSamples(ctrlSamples.slice(mid)).median;
    if (firstMed <= 0 || secondMed <= 0) {
      controlDriftPct = Number.POSITIVE_INFINITY;
      controlValid = false;
    } else {
      controlDriftPct = (Math.abs(secondMed - firstMed) / firstMed) * 100;
      controlValid = armsResolved && controlDriftPct <= maxControlDriftPct;
    }
  }

  return {
    iterations,
    baselineMs: baseStats.median,
    candidateMs: candStats.median,
    speedup: armsResolved ? baseStats.median / candStats.median : Number.NaN,
    median: { baseline: baseStats.median, candidate: candStats.median },
    min: { baseline: baseStats.min, candidate: candStats.min },
    p95: { baseline: baseStats.p95, candidate: candStats.p95 },
    controlDriftPct,
    controlValid,
  };
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function requireNonNegNum(obj: Record<string, unknown>, key: string, ctx: string): number {
  const val = obj[key];
  if (typeof val !== "number" || !Number.isFinite(val) || val < 0) {
    throw new Error(`Invalid hull --wgsl --json: ${ctx}.${key} must be a finite non-negative number`);
  }
  return val;
}

function requireStr(obj: Record<string, unknown>, key: string, ctx: string): string {
  const val = obj[key];
  if (typeof val !== "string") throw new Error(`Invalid hull --wgsl --json: ${ctx}.${key} must be a string`);
  return val;
}

function requireStrArray(obj: Record<string, unknown>, key: string, ctx: string): readonly string[] {
  const raw = obj[key];
  if (!Array.isArray(raw)) throw new Error(`Invalid hull --wgsl --json: ${ctx}.${key} must be a string array`);
  return raw.map((item, i) => {
    if (typeof item !== "string") throw new Error(`Invalid hull --wgsl --json: ${ctx}.${key}[${i}] must be a string`);
    return item;
  });
}

/** Fail-closed parser for `hull check --wgsl --json` output (Hull 0.12+ `peak_line` & `peak_live_vars`). */
export function parseWgslCostReport(jsonText: string, budget?: WgslCostBudget): WgslCostReport {
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    throw new Error(`Invalid hull --wgsl --json payload: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (!isRecord(parsed)) throw new Error("Invalid hull --wgsl --json payload: root value must be an object");
  if (typeof parsed["ok"] !== "boolean") throw new Error("Invalid hull --wgsl --json: missing boolean 'ok'");
  const file = requireStr(parsed, "file", "root");
  if (!Array.isArray(parsed["compute_costs"]) || !Array.isArray(parsed["frag_costs"]) || !Array.isArray(parsed["diagnostics"])) {
    throw new Error("Invalid hull --wgsl --json: expected 'compute_costs', 'frag_costs', and 'diagnostics' arrays");
  }
  const rawOk = parsed["ok"];

  const computeCosts: WgslComputeCost[] = parsed["compute_costs"].map((item, i) => {
    if (!isRecord(item)) throw new Error(`Invalid hull --wgsl --json: compute_costs[${i}] must be an object`);
    const ctx = `compute_costs[${i}]`;
    return {
      name: requireStr(item, "name", ctx),
      peakLiveScalars: requireNonNegNum(item, "peak_live_scalars", ctx),
      peakLine: requireNonNegNum(item, "peak_line", ctx),
      peakLiveVars: requireStrArray(item, "peak_live_vars", ctx),
      aluOps: requireNonNegNum(item, "alu_ops", ctx),
      memOps: requireNonNegNum(item, "mem_ops", ctx),
    };
  });
  const fragCosts: WgslFragCost[] = parsed["frag_costs"].map((item, i) => {
    if (!isRecord(item)) throw new Error(`Invalid hull --wgsl --json: frag_costs[${i}] must be an object`);
    const ctx = `frag_costs[${i}]`;
    return {
      name: requireStr(item, "name", ctx),
      unconditionalTaps: requireNonNegNum(item, "unconditional_taps", ctx),
      totalTaps: requireNonNegNum(item, "total_taps", ctx),
      loopSamples: requireNonNegNum(item, "loop_samples", ctx),
    };
  });
  const diagnostics: WgslDiagnostic[] = parsed["diagnostics"].map((item, i) => {
    if (!isRecord(item)) throw new Error(`Invalid hull --wgsl --json: diagnostics[${i}] must be an object`);
    const ctx = `diagnostics[${i}]`;
    return {
      code: requireStr(item, "code", ctx), severity: requireStr(item, "severity", ctx),
      line: requireNonNegNum(item, "line", ctx), col: requireNonNegNum(item, "col", ctx),
      message: requireStr(item, "message", ctx),
    };
  });

  const violations: WgslBudgetViolation[] = [];
  for (const d of diagnostics) {
    if (d.severity === "error" || !rawOk) {
      violations.push({ kind: "diagnostic", entryPoint: file, actual: 1, limit: 0, message: `${d.code} at ${d.line}:${d.col}: ${d.message}` });
    }
  }
  if (!rawOk && violations.length === 0) {
    violations.push({ kind: "diagnostic", entryPoint: file, actual: 1, limit: 0, message: `hull check --wgsl reported ok=false for ${file || "<unknown>"}` });
  }
  if (budget?.maxLiveScalars !== undefined) {
    for (const c of computeCosts) {
      if (c.peakLiveScalars > budget.maxLiveScalars) {
        violations.push({
          kind: "live_scalars", entryPoint: c.name, actual: c.peakLiveScalars, limit: budget.maxLiveScalars,
          peakLine: c.peakLine, peakLiveVars: c.peakLiveVars,
          message: `Compute entry '${c.name}' peak_live_scalars=${c.peakLiveScalars} exceeds budget ${budget.maxLiveScalars}${c.peakLine > 0 ? ` at line ${c.peakLine}` : ""}`,
        });
      }
    }
  }
  if (budget?.maxUnconditionalTaps !== undefined) {
    for (const f of fragCosts) {
      if (f.unconditionalTaps > budget.maxUnconditionalTaps) {
        violations.push({
          kind: "unconditional_taps", entryPoint: f.name, actual: f.unconditionalTaps, limit: budget.maxUnconditionalTaps,
          message: `Fragment entry '${f.name}' unconditional_taps=${f.unconditionalTaps} exceeds budget ${budget.maxUnconditionalTaps}`,
        });
      }
    }
  }
  return { ok: rawOk && violations.length === 0, file, violations, computeCosts, fragCosts, diagnostics };
}
