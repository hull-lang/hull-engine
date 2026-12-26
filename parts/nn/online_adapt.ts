// Typed TypeScript host wrapper and Pareto-verified defaults for `parts/nn/online_adapt.hull`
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

/**
 * Pareto-verified default hyperparameters from multi-regime linear + saturated sign-reversal
 * sweeps against compiled `online_adapt.hull` Wasm (>70% 1-shot RMSE cut, 100% saturated
 * sign-reversal recovery, <0.25 held-out forgetting RMSE vs 0.75 undamped spike).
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
  };
  readonly actions: {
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

function clampDim(value: number, max: number, label: string): number {
  if (!Number.isInteger(value) || value < 1 || value > max) {
    throw new RangeError(`${label} must be an integer in [1, ${max}] (got ${value})`);
  }
  return value;
}

function assertFinite(value: number, label: string): number {
  if (!Number.isFinite(value)) {
    throw new RangeError(`${label} must be finite (got ${value})`);
  }
  return value;
}

/** Instantiates the compiled `parts/nn/online_adapt.hull` Wasm program via `@hull-lang/vite`. */
export async function loadOnlineAdaptProgram(
  signal?: AbortSignal,
): Promise<OnlineAdaptProgramLike> {
  const mod = await import("./online_adapt.hull?wasm");
  if (signal?.aborted) throw new Error("Aborted while loading online_adapt Wasm module");
  return typeof mod.wasmUrl === "string" && mod.wasmUrl.length > 0
    ? await mod.createProgramStreaming(mod.wasmUrl)
    : mod.createProgram();
}

/**
 * Zero-alloc runner wrapping a compiled `online_adapt.hull` Wasm program.
 * Initializes with Pareto-verified damped defaults unless overridden.
 */
export function createOnlineAdaptRunner(
  program: OnlineAdaptProgramLike,
  initialConfig?: Partial<OnlineAdaptConfig>,
): OnlineAdaptRunner {
  const cfgTbl = program.tables.AdaptConfig;
  const wTbl = program.tables.AdaptWeights;
  const inTbl = program.tables.AdaptInput;
  const outTbl = program.tables.AdaptOut;
  const statsTbl = program.tables.AdaptStats;

  let current: OnlineAdaptConfig = {
    inDim: clampDim(initialConfig?.inDim ?? DEFAULT_ONLINE_ADAPT_CONFIG.inDim, ADAPT_MAX_IN_DIM, "inDim"),
    outDim: clampDim(initialConfig?.outDim ?? DEFAULT_ONLINE_ADAPT_CONFIG.outDim, ADAPT_MAX_OUT_DIM, "outDim"),
    gain: assertFinite(initialConfig?.gain ?? DEFAULT_ONLINE_ADAPT_CONFIG.gain, "gain"),
    ridge: assertFinite(initialConfig?.ridge ?? DEFAULT_ONLINE_ADAPT_CONFIG.ridge, "ridge"),
    dzClamp: assertFinite(initialConfig?.dzClamp ?? DEFAULT_ONLINE_ADAPT_CONFIG.dzClamp, "dzClamp"),
    biasLr: assertFinite(initialConfig?.biasLr ?? DEFAULT_ONLINE_ADAPT_CONFIG.biasLr, "biasLr"),
  };

  program.actions.adapt_init(
    current.inDim,
    current.outDim,
    current.gain,
    current.ridge,
    current.dzClamp,
    current.biasLr,
  );

  const writeFeatures = (x: ArrayLike<number>): void => {
    const d = current.inDim;
    for (let i = 0; i < d; i++) {
      inTbl.x[i] = x[i] ?? 0;
    }
    for (let i = d; i < ADAPT_MAX_IN_DIM; i++) {
      inTbl.x[i] = 0;
    }
  };

  return {
    program,
    configure(overrides?: Partial<OnlineAdaptConfig>): void {
      if (!overrides) return;
      const inDim = clampDim(overrides.inDim ?? current.inDim, ADAPT_MAX_IN_DIM, "inDim");
      const outDim = clampDim(overrides.outDim ?? current.outDim, ADAPT_MAX_OUT_DIM, "outDim");
      const gain = assertFinite(overrides.gain ?? current.gain, "gain");
      const ridge = assertFinite(overrides.ridge ?? current.ridge, "ridge");
      const dzClamp = assertFinite(overrides.dzClamp ?? current.dzClamp, "dzClamp");
      const biasLr = assertFinite(overrides.biasLr ?? current.biasLr, "biasLr");
      current = { inDim, outDim, gain, ridge, dzClamp, biasLr };
      cfgTbl.in_dim[0] = inDim;
      cfgTbl.out_dim[0] = outDim;
      cfgTbl.gain[0] = gain;
      cfgTbl.ridge[0] = ridge;
      cfgTbl.dz_clamp[0] = dzClamp;
      cfgTbl.bias_lr[0] = biasLr;
    },
    resetWeights(): void {
      program.actions.adapt_reset_weights();
    },
    setWeights(weights: ArrayLike<number>, bias?: ArrayLike<number>): void {
      if (weights.length !== ADAPT_WEIGHT_LEN) {
        throw new RangeError(
          `Expected ${ADAPT_WEIGHT_LEN} weights (4x16 row-major), got ${weights.length}`,
        );
      }
      for (let i = 0; i < ADAPT_WEIGHT_LEN; i++) {
        wTbl.w[i] = assertFinite(weights[i] ?? 0, `weights[${i}]`);
      }
      if (bias !== undefined) {
        for (let o = 0; o < ADAPT_MAX_OUT_DIM; o++) {
          wTbl.b[o] = assertFinite(bias[o] ?? 0, `bias[${o}]`);
        }
      }
    },
    forward(x: ArrayLike<number>, outPred?: Float32Array): Float32Array {
      writeFeatures(x);
      program.actions.adapt_forward();
      const m = current.outDim;
      const dst = outPred ?? new Float32Array(m);
      for (let o = 0; o < m; o++) {
        dst[o] = outTbl.pred[o] ?? 0;
      }
      return dst;
    },
    adapt(
      x: ArrayLike<number>,
      goal: ArrayLike<number>,
      outPred?: Float32Array,
    ): OnlineAdaptStepMetrics {
      writeFeatures(x);
      const m = current.outDim;
      for (let o = 0; o < m; o++) {
        inTbl.goal[o] = goal[o] ?? 0;
      }
      program.actions.adapt_step();
      if (outPred !== undefined) {
        for (let o = 0; o < m; o++) {
          outPred[o] = outTbl.pred[o] ?? 0;
        }
      }
      return {
        updates: statsTbl.updates[0] ?? 0,
        preMse: statsTbl.last_mse[0] ?? 0,
        normSq: statsTbl.last_norm_sq[0] ?? 0,
      };
    },
    getConfig(): OnlineAdaptConfig {
      return {
        inDim: cfgTbl.in_dim[0] ?? current.inDim,
        outDim: cfgTbl.out_dim[0] ?? current.outDim,
        gain: cfgTbl.gain[0] ?? current.gain,
        ridge: cfgTbl.ridge[0] ?? current.ridge,
        dzClamp: cfgTbl.dz_clamp[0] ?? current.dzClamp,
        biasLr: cfgTbl.bias_lr[0] ?? current.biasLr,
      };
    },
    dispose(): void {
      if (program.dispose) {
        program.dispose();
      }
    },
  };
}
