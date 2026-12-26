// Typed TypeScript host wrapper and damped defaults for `parts/nn/online_adapt.hull`
// (Damped Logit-Space Kaczmarz / Gauss-Newton online adaptation head, up to 16 -> 4).

export const ADAPT_MAX_IN_DIM = 16;
export const ADAPT_MAX_OUT_DIM = 4;
export const ADAPT_WEIGHT_LEN = ADAPT_MAX_OUT_DIM * ADAPT_MAX_IN_DIM; // 64

export interface OnlineAdaptConfig {
  readonly inDim: number;
  readonly outDim: number;
  readonly gain: number;
  readonly ridge: number;
  readonly dzClamp: number;
  readonly biasLr: number;
}

export interface OnlineAdaptInitOptions extends Partial<OnlineAdaptConfig> {
  /** When `false`, attaches to an existing/forked slab without calling `adapt_init()`. Default: `true`. */
  readonly initialize?: boolean;
}

/**
 * Empirically tuned default hyperparameters verified against compiled `online_adapt.hull` Wasm
 * to pass all three multi-regime thresholds (>50% 1-shot RMSE cut, 100% saturated sign-reversal
 * recovery, and <0.25 held-out forgetting RMSE vs 0.75 undamped spike).
 */
export const DEFAULT_ONLINE_ADAPT_CONFIG: OnlineAdaptConfig = {
  inDim: ADAPT_MAX_IN_DIM,
  outDim: ADAPT_MAX_OUT_DIM,
  gain: 0.9,
  ridge: 0.1,
  dzClamp: 3.5,
  biasLr: 0.02,
};

/** Structural contract matching `parts/nn/online_adapt.hull`'s compiled `HullProgram`. */
export interface OnlineAdaptProgramLike {
  readonly tables: {
    readonly AdaptConfig: {
      readonly in_dim: Uint32Array;
      readonly out_dim: Uint32Array;
      readonly gain: Float32Array;
      readonly ridge: Float32Array;
      readonly dz_clamp: Float32Array;
      readonly bias_lr: Float32Array;
    };
    readonly AdaptWeights: {
      readonly w: Float32Array;
      readonly b: Float32Array;
    };
    readonly AdaptInput: {
      readonly x: Float32Array;
      readonly goal: Float32Array;
    };
    readonly AdaptOut: {
      readonly logit: Float32Array;
      readonly pred: Float32Array;
      readonly last_dz: Float32Array;
      readonly last_step: Float32Array;
    };
    readonly AdaptStats: {
      readonly updates: Uint32Array;
      readonly last_norm_sq: Float32Array;
      readonly last_mse: Float32Array;
    };
    readonly AdaptScratch: {
      readonly last_ok: Uint32Array;
    };
  };
  readonly actions: {
    readonly adapt_configure: (
      inDim: number,
      outDim: number,
      gain: number,
      ridge: number,
      dzClamp: number,
      biasLr: number,
    ) => void;
    readonly adapt_init: (
      inDim: number,
      outDim: number,
      gain: number,
      ridge: number,
      dzClamp: number,
      biasLr: number,
    ) => void;
    readonly adapt_reset_weights: () => void;
    readonly adapt_forward: () => void;
    readonly adapt_step: () => void;
  };
  readonly disposed?: boolean;
  dispose?: () => void;
}

export interface OnlineAdaptStepMetrics {
  readonly updates: number;
  readonly preMse: number;
  readonly normSq: number;
}

export interface OnlineAdaptRunner {
  readonly program: OnlineAdaptProgramLike;
  configure(overrides?: Partial<OnlineAdaptConfig>): void;
  resetWeights(): void;
  setWeights(weights: ArrayLike<number>, bias?: ArrayLike<number>): void;
  forward(x: ArrayLike<number>, outPred?: Float32Array): Float32Array;
  adapt(x: ArrayLike<number>, goal: ArrayLike<number>, outPred?: Float32Array): OnlineAdaptStepMetrics;
  getConfig(): OnlineAdaptConfig;
  dispose(): void;
}

function assertDim(value: number, max: number, label: string): number {
  if (!Number.isInteger(value) || value < 1 || value > max) {
    throw new RangeError(`${label} must be an integer in [1, ${max}] (got ${value})`);
  }
  return value;
}

function assertFiniteF32(value: number, label: string): number {
  const f = Math.fround(value);
  if (!Number.isFinite(value) || !Number.isFinite(f)) {
    throw new RangeError(`${label} must be a finite float32 (got ${value})`);
  }
  return f;
}

function clampDimRead(raw: number, max: number): number {
  const n = Math.trunc(raw);
  return n < 1 ? 1 : n > max ? max : n;
}

function validateConfig(base: OnlineAdaptConfig, overrides?: Partial<OnlineAdaptConfig>): OnlineAdaptConfig {
  const inDim = assertDim(overrides?.inDim ?? base.inDim, ADAPT_MAX_IN_DIM, "inDim");
  const outDim = assertDim(overrides?.outDim ?? base.outDim, ADAPT_MAX_OUT_DIM, "outDim");
  const gain = Math.min(2.0, Math.max(0.0, assertFiniteF32(overrides?.gain ?? base.gain, "gain")));
  const ridge = Math.max(0.0, assertFiniteF32(overrides?.ridge ?? base.ridge, "ridge"));
  const dzClamp = Math.max(0.05, assertFiniteF32(overrides?.dzClamp ?? base.dzClamp, "dzClamp"));
  const biasLr = Math.min(1.0, Math.max(0.0, assertFiniteF32(overrides?.biasLr ?? base.biasLr, "biasLr")));
  return { inDim, outDim, gain, ridge, dzClamp, biasLr };
}

function makeAbortError(msg: string): Error {
  return new DOMException(msg, "AbortError");
}

function wrapFetchWithAbort(signal: AbortSignal): typeof fetch {
  const wrapped = (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) =>
    fetch(input, { ...init, signal });
  return Object.assign(wrapped, fetch);
}

/** Instantiates the compiled `parts/nn/online_adapt.hull` Wasm program with `AbortSignal` cleanup. */
export async function loadOnlineAdaptProgram(
  signal?: AbortSignal,
): Promise<OnlineAdaptProgramLike> {
  if (signal?.aborted) throw makeAbortError("Aborted while loading online_adapt Wasm module");
  const mod = await import("./online_adapt.hull?wasm");
  if (signal?.aborted) throw makeAbortError("Aborted while loading online_adapt Wasm module");
  const prog =
    typeof mod.wasmUrl === "string" && mod.wasmUrl.length > 0
      ? await mod.createProgramStreaming(
          mod.wasmUrl,
          signal ? { fetch: wrapFetchWithAbort(signal) } : undefined,
        )
      : mod.createProgram();
  if (signal?.aborted) {
    prog.dispose?.();
    throw makeAbortError("Aborted while loading online_adapt Wasm module");
  }
  return prog;
}

/**
 * Typed host wrapper over a compiled `online_adapt.hull` Wasm program.
 * Reads configuration directly from the authoritative slab so snapshot/restore stays in sync.
 */
export function createOnlineAdaptRunner(
  program: OnlineAdaptProgramLike,
  initialConfig?: OnlineAdaptInitOptions,
): OnlineAdaptRunner {
  const cfgTbl = program.tables.AdaptConfig;
  const wTbl = program.tables.AdaptWeights;
  const inTbl = program.tables.AdaptInput;
  const outTbl = program.tables.AdaptOut;
  const statsTbl = program.tables.AdaptStats;
  const scratchTbl = program.tables.AdaptScratch;

  const readConfig = (): OnlineAdaptConfig => ({
    inDim: clampDimRead(cfgTbl.in_dim[0] ?? ADAPT_MAX_IN_DIM, ADAPT_MAX_IN_DIM),
    outDim: clampDimRead(cfgTbl.out_dim[0] ?? ADAPT_MAX_OUT_DIM, ADAPT_MAX_OUT_DIM),
    gain: cfgTbl.gain[0] ?? DEFAULT_ONLINE_ADAPT_CONFIG.gain,
    ridge: cfgTbl.ridge[0] ?? DEFAULT_ONLINE_ADAPT_CONFIG.ridge,
    dzClamp: cfgTbl.dz_clamp[0] ?? DEFAULT_ONLINE_ADAPT_CONFIG.dzClamp,
    biasLr: cfgTbl.bias_lr[0] ?? DEFAULT_ONLINE_ADAPT_CONFIG.biasLr,
  });

  if (initialConfig?.initialize !== false) {
    const cfg = validateConfig(DEFAULT_ONLINE_ADAPT_CONFIG, initialConfig);
    program.actions.adapt_init(cfg.inDim, cfg.outDim, cfg.gain, cfg.ridge, cfg.dzClamp, cfg.biasLr);
  }

  const preflightFeatures = (x: ArrayLike<number>, d: number): Float32Array => {
    const buf = new Float32Array(d);
    for (let i = 0; i < d; i++) {
      buf[i] = assertFiniteF32(x[i] ?? 0, `x[${i}]`);
    }
    return buf;
  };

  const commitFeatures = (buf: Float32Array): void => {
    inTbl.x.set(buf, 0);
    for (let i = buf.length; i < ADAPT_MAX_IN_DIM; i++) inTbl.x[i] = 0;
  };

  return {
    program,
    configure(overrides?: Partial<OnlineAdaptConfig>): void {
      if (!overrides) return;
      const cfg = validateConfig(readConfig(), overrides);
      program.actions.adapt_configure(cfg.inDim, cfg.outDim, cfg.gain, cfg.ridge, cfg.dzClamp, cfg.biasLr);
    },
    resetWeights(): void {
      program.actions.adapt_reset_weights();
    },
    setWeights(weights: ArrayLike<number>, bias?: ArrayLike<number>): void {
      if (weights.length !== ADAPT_WEIGHT_LEN) {
        throw new RangeError(`Expected ${ADAPT_WEIGHT_LEN} weights (4x16 row-major), got ${weights.length}`);
      }
      const nextW = new Float32Array(ADAPT_WEIGHT_LEN);
      for (let i = 0; i < ADAPT_WEIGHT_LEN; i++) {
        nextW[i] = assertFiniteF32(weights[i] ?? 0, `weights[${i}]`);
      }
      let nextB: Float32Array | null = null;
      if (bias !== undefined) {
        nextB = new Float32Array(ADAPT_MAX_OUT_DIM);
        for (let o = 0; o < ADAPT_MAX_OUT_DIM; o++) {
          nextB[o] = assertFiniteF32(bias[o] ?? 0, `bias[${o}]`);
        }
      }
      wTbl.w.set(nextW);
      if (nextB !== null) wTbl.b.set(nextB);
    },
    forward(x: ArrayLike<number>, outPred?: Float32Array): Float32Array {
      const cfg = readConfig();
      const feat = preflightFeatures(x, cfg.inDim);
      commitFeatures(feat);
      program.actions.adapt_forward();
      if ((scratchTbl.last_ok[0] ?? 0) !== 1) {
        throw new RangeError("adapt_forward rejected: non-finite intermediate or float32 overflow");
      }
      const dst = outPred ?? new Float32Array(cfg.outDim);
      for (let o = 0; o < cfg.outDim; o++) dst[o] = outTbl.pred[o] ?? 0;
      return dst;
    },
    adapt(
      x: ArrayLike<number>,
      goal: ArrayLike<number>,
      outPred?: Float32Array,
    ): OnlineAdaptStepMetrics {
      const cfg = readConfig();
      const feat = preflightFeatures(x, cfg.inDim);
      const goals = new Float32Array(cfg.outDim);
      for (let o = 0; o < cfg.outDim; o++) {
        goals[o] = assertFiniteF32(goal[o] ?? 0, `goal[${o}]`);
      }
      commitFeatures(feat);
      for (let o = 0; o < cfg.outDim; o++) inTbl.goal[o] = goals[o] ?? 0;
      program.actions.adapt_step();
      if ((scratchTbl.last_ok[0] ?? 0) !== 1) {
        throw new RangeError("adapt_step rejected: non-finite intermediate or float32 overflow");
      }
      if (outPred !== undefined) {
        for (let o = 0; o < cfg.outDim; o++) outPred[o] = outTbl.pred[o] ?? 0;
      }
      return {
        updates: statsTbl.updates[0] ?? 0,
        preMse: statsTbl.last_mse[0] ?? 0,
        normSq: statsTbl.last_norm_sq[0] ?? 0,
      };
    },
    getConfig: readConfig,
    dispose(): void {
      if (program.dispose) program.dispose();
    },
  };
}
