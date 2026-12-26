// Reusable headless kernel micro-bench, numerical parity checker, and Hull 0.12+
// `hull check --wgsl --json` post-inject cost report parser. Zero dependencies.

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

/** Compares `actual` vs `reference`, failing closed (`allFinite=false`, `Infinity` errors) on NaN/Inf. */
export function measureParity(actual: ArrayLike<number>, reference: ArrayLike<number>): ParityReport {
  const count = actual.length;
  if (count !== reference.length) {
    throw new RangeError(`measureParity length mismatch: actual=${count}, reference=${reference.length}`);
  }
  if (count === 0) {
    return { count: 0, finiteCount: 0, nonFiniteCount: 0, allFinite: true, maxAbsErr: 0, rmsErr: 0, meanAbsErr: 0 };
  }
  let finiteCount = 0;
  let maxAbsErr = 0;
  let sumAbs = 0;
  let sumSq = 0;
  for (let i = 0; i < count; i++) {
    const a = actual[i] ?? Number.NaN;
    const r = reference[i] ?? Number.NaN;
    if (!Number.isFinite(a) || !Number.isFinite(r)) continue;
    finiteCount += 1;
    const diff = Math.abs(a - r);
    if (diff > maxAbsErr) maxAbsErr = diff;
    sumAbs += diff;
    sumSq += diff * diff;
  }
  const nonFiniteCount = count - finiteCount;
  const allFinite = nonFiniteCount === 0;
  return {
    count,
    finiteCount,
    nonFiniteCount,
    allFinite,
    maxAbsErr: allFinite ? maxAbsErr : Number.POSITIVE_INFINITY,
    rmsErr: allFinite ? Math.sqrt(sumSq / count) : Number.POSITIVE_INFINITY,
    meanAbsErr: allFinite ? sumAbs / count : Number.POSITIVE_INFINITY,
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
  const b = sorted[hi] ?? a;
  return a + (b - a) * (pos - lo);
}

function summarizeSamples(samples: readonly number[]): { readonly median: number; readonly min: number; readonly p95: number } {
  const sorted = [...samples].sort((a, b) => a - b);
  return { median: quantileSorted(sorted, 0.5), min: sorted[0] ?? 0, p95: quantileSorted(sorted, 0.95) };
}

/** Runs interleaved back-to-back A/B micro-benchmarks with optional control-drift rejection (default 1.5%). */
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

  let controlDriftPct = 0;
  let controlValid = true;
  if (options.control && ctrlSamples.length >= 2) {
    const mid = Math.floor(ctrlSamples.length / 2);
    const firstMed = summarizeSamples(ctrlSamples.slice(0, mid)).median;
    const secondMed = summarizeSamples(ctrlSamples.slice(mid)).median;
    controlDriftPct = firstMed > 0 ? (Math.abs(secondMed - firstMed) / firstMed) * 100 : secondMed === 0 ? 0 : 100;
    controlValid = controlDriftPct <= maxControlDriftPct;
  }

  const speedup = candStats.median > 0 ? baseStats.median / candStats.median : baseStats.median > 0 ? Number.POSITIVE_INFINITY : 1;
  return {
    iterations,
    baselineMs: baseStats.median,
    candidateMs: candStats.median,
    speedup,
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

function readNum(obj: Record<string, unknown>, key: string): number {
  const val = obj[key];
  return typeof val === "number" && Number.isFinite(val) ? val : 0;
}

function readStr(obj: Record<string, unknown>, key: string): string {
  const val = obj[key];
  return typeof val === "string" ? val : "";
}

function readStrArray(obj: Record<string, unknown>, key: string): readonly string[] {
  const raw = obj[key];
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  for (const item of raw) if (typeof item === "string") out.push(item);
  return out;
}

/** Parses `hull check --wgsl --json` output (including Hull 0.12+ `peak_line` & `peak_live_vars`) and enforces budgets. */
export function parseWgslCostReport(jsonText: string, budget?: WgslCostBudget): WgslCostReport {
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    throw new Error(`Invalid hull --wgsl --json payload: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (!isRecord(parsed)) throw new Error("Invalid hull --wgsl --json payload: root value must be an object");

  const rawOk = parsed["ok"] === true;
  const file = readStr(parsed, "file");

  const computeCosts: WgslComputeCost[] = [];
  if (Array.isArray(parsed["compute_costs"])) {
    for (const item of parsed["compute_costs"]) {
      if (!isRecord(item)) continue;
      computeCosts.push({
        name: readStr(item, "name"),
        peakLiveScalars: readNum(item, "peak_live_scalars"),
        peakLine: readNum(item, "peak_line"),
        peakLiveVars: readStrArray(item, "peak_live_vars"),
        aluOps: readNum(item, "alu_ops"),
        memOps: readNum(item, "mem_ops"),
      });
    }
  }

  const fragCosts: WgslFragCost[] = [];
  if (Array.isArray(parsed["frag_costs"])) {
    for (const item of parsed["frag_costs"]) {
      if (!isRecord(item)) continue;
      fragCosts.push({
        name: readStr(item, "name"),
        unconditionalTaps: readNum(item, "unconditional_taps"),
        totalTaps: readNum(item, "total_taps"),
        loopSamples: readNum(item, "loop_samples"),
      });
    }
  }

  const diagnostics: WgslDiagnostic[] = [];
  if (Array.isArray(parsed["diagnostics"])) {
    for (const item of parsed["diagnostics"]) {
      if (!isRecord(item)) continue;
      diagnostics.push({
        code: readStr(item, "code"),
        severity: readStr(item, "severity"),
        line: readNum(item, "line"),
        col: readNum(item, "col"),
        message: readStr(item, "message"),
      });
    }
  }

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
          kind: "live_scalars",
          entryPoint: c.name,
          actual: c.peakLiveScalars,
          limit: budget.maxLiveScalars,
          peakLine: c.peakLine,
          peakLiveVars: c.peakLiveVars,
          message: `Compute entry '${c.name}' peak_live_scalars=${c.peakLiveScalars} exceeds budget ${budget.maxLiveScalars}` +
            (c.peakLine > 0 ? ` at line ${c.peakLine}` : ""),
        });
      }
    }
  }

  if (budget?.maxUnconditionalTaps !== undefined) {
    for (const f of fragCosts) {
      if (f.unconditionalTaps > budget.maxUnconditionalTaps) {
        violations.push({
          kind: "unconditional_taps",
          entryPoint: f.name,
          actual: f.unconditionalTaps,
          limit: budget.maxUnconditionalTaps,
          message: `Fragment entry '${f.name}' unconditional_taps=${f.unconditionalTaps} exceeds budget ${budget.maxUnconditionalTaps}`,
        });
      }
    }
  }

  return { ok: rawOk && violations.length === 0, file, violations, computeCosts, fragCosts, diagnostics };
}
