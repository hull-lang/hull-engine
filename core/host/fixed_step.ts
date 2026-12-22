// Deterministic fixed-timestep accumulator for frame-rate-independent simulation stepping.

export interface FixedStepAccumulatorOptions {
  readonly hz: number;
  readonly maxSubsteps?: number;
}

export interface FixedStepAccumulator {
  readonly fixedDt: number;
  step(dtSec: number, onTick: (fixedDt: number) => void): number;
  reset(): void;
  getAlpha(): number;
  getAccumSec(): number;
}

/**
 * Creates a deterministic fixed-timestep accumulator with spiral-of-death clamping.
 * Zero per-frame allocations; `getAlpha()` is always in `[0, 1]`.
 */
export function createFixedStepAccumulator(
  opts: FixedStepAccumulatorOptions,
): FixedStepAccumulator {
  if (!Number.isFinite(opts.hz) || opts.hz <= 0) {
    throw new RangeError(`FixedStepAccumulator hz must be finite and > 0 (got ${opts.hz})`);
  }
  const maxSubsteps = opts.maxSubsteps ?? 4;
  if (!Number.isInteger(maxSubsteps) || maxSubsteps < 1) {
    throw new RangeError(`FixedStepAccumulator maxSubsteps must be an integer >= 1 (got ${maxSubsteps})`);
  }

  const fixedDt = 1 / opts.hz;
  let accumSec = 0;

  const step = (dtSec: number, onTick: (dt: number) => void): number => {
    const safeDt = Number.isFinite(dtSec) && dtSec > 0 ? dtSec : 0;
    accumSec += safeDt;

    let ticks = 0;
    while (accumSec >= fixedDt && ticks < maxSubsteps) {
      onTick(fixedDt);
      accumSec -= fixedDt;
      ticks += 1;
    }

    // Clamp excess residual when saturated at maxSubsteps to prevent spiral-of-death lag.
    if (ticks === maxSubsteps && accumSec >= fixedDt) {
      accumSec = 0;
    }
    return ticks;
  };

  const reset = (): void => {
    accumSec = 0;
  };

  const getAlpha = (): number => {
    const raw = accumSec / fixedDt;
    if (raw <= 0) return 0;
    if (raw >= 1) return 1;
    return raw;
  };

  const getAccumSec = (): number => accumSec;

  return {
    fixedDt,
    step,
    reset,
    getAlpha,
    getAccumSec,
  };
}
