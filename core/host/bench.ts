// Reusable headless kernel micro-bench, overflow-safe parity checker, and fail-closed
// Hull 0.12+ `hull check --wgsl --json` cost report parser. Zero dependencies.

export {
  parseWgslCostReport,
  type WgslBudgetViolation,
  type WgslComputeCost,
  type WgslCostBudget,
  type WgslCostReport,
  type WgslDiagnostic,
  type WgslFragCost,
} from "./bench_wgsl.ts";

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

/** Interleaved A/B micro-bench with untouched-control drift rejection and per-sample clock-resolution guard. */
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
    const dt = nowMs() - t0;
    return Number.isFinite(dt) ? Math.max(0, dt) : Number.NaN;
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
  const allResolved = (xs: readonly number[]): boolean => xs.every((v) => Number.isFinite(v) && v > 0);
  const armsResolved =
    allResolved(baseSamples) &&
    allResolved(candSamples) &&
    Number.isFinite(baseStats.median) &&
    baseStats.median > 0 &&
    Number.isFinite(candStats.median) &&
    candStats.median > 0;

  let controlDriftPct = 0;
  let controlValid = armsResolved;
  if (options.control && ctrlSamples.length >= 2) {
    const mid = Math.floor(ctrlSamples.length / 2);
    const firstMed = summarizeSamples(ctrlSamples.slice(0, mid)).median;
    const secondMed = summarizeSamples(ctrlSamples.slice(mid)).median;
    if (!allResolved(ctrlSamples) || firstMed <= 0 || secondMed <= 0) {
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
