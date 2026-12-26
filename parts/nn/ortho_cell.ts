// Typed TypeScript host wrapper for `parts/nn/ortho_cell.hull`
// (Reduction-Free DyT + O(k) Rank-1 Householder Orthogonal State-Transition Cell, k <= 16).

export const ORTHO_MAX_DIM = 16;

export interface OrthoCellConfig {
  readonly dim: number;
  readonly alpha: number;
  readonly beta: number;
}

export const DEFAULT_ORTHO_CELL_CONFIG: OrthoCellConfig = {
  dim: ORTHO_MAX_DIM,
  alpha: 1.0,
  beta: 2.0,
};

/** Structural contract matching `parts/nn/ortho_cell.hull`'s compiled `HullProgram`. */
export interface OrthoCellProgramLike {
  readonly tables: {
    readonly OrthoConfig: {
      readonly dim: Uint32Array;
      readonly alpha: Float32Array;
      readonly beta: Float32Array;
    };
    readonly OrthoParams: {
      readonly v: Float32Array;
      readonly w_in: Float32Array;
      readonly b_in: Float32Array;
      readonly gamma: Float32Array;
      readonly shift: Float32Array;
    };
    readonly OrthoState: {
      readonly h: Float32Array;
      readonly x: Float32Array;
    };
    readonly OrthoStats: {
      readonly step_count: Uint32Array;
      readonly norm_sq: Float32Array;
      readonly last_v_norm_sq: Float32Array;
    };
  };
  readonly actions: {
    readonly ortho_init: (dim: number, alpha: number, beta: number) => void;
    readonly apply_householder_step: () => void;
    readonly step_dyt_ortho_cell: () => void;
  };
  readonly disposed?: boolean;
  dispose?: () => void;
}

export interface OrthoCellStepStats {
  readonly stepCount: number;
  readonly normSq: number;
  readonly norm: number;
  readonly vNormSq: number;
}

export interface OrthoCellRunner {
  readonly program: OrthoCellProgramLike;
  readonly dim: number;
  setReflectionVector(v: ArrayLike<number>): void;
  setInputAffine(wIn: ArrayLike<number>, bIn?: ArrayLike<number>): void;
  setDyTParams(alpha: number, gamma?: ArrayLike<number>, shift?: ArrayLike<number>): void;
  setState(h: ArrayLike<number>): void;
  readState(out?: Float32Array): Float32Array;
  applyHouseholder(v?: ArrayLike<number>): OrthoCellStepStats;
  stepDyT(x: ArrayLike<number>, v?: ArrayLike<number>): OrthoCellStepStats;
  dispose(): void;
}

function assertDim(dim: number): number {
  if (!Number.isInteger(dim) || dim < 1 || dim > ORTHO_MAX_DIM) {
    throw new RangeError(`dim must be an integer in [1, ${ORTHO_MAX_DIM}] (got ${dim})`);
  }
  return dim;
}

function assertFinite(value: number, label: string): number {
  if (!Number.isFinite(value)) {
    throw new RangeError(`${label} must be finite (got ${value})`);
  }
  return value;
}

/** Instantiates the compiled `parts/nn/ortho_cell.hull` Wasm program via `@hull-lang/vite`. */
export async function loadOrthoCellProgram(
  signal?: AbortSignal,
): Promise<OrthoCellProgramLike> {
  const mod = await import("./ortho_cell.hull?wasm");
  if (signal?.aborted) throw new Error("Aborted while loading ortho_cell Wasm module");
  return typeof mod.wasmUrl === "string" && mod.wasmUrl.length > 0
    ? await mod.createProgramStreaming(mod.wasmUrl)
    : mod.createProgram();
}

/** Zero-alloc host wrapper for `parts/nn/ortho_cell.hull`. */
export function createOrthoCellRunner(
  program: OrthoCellProgramLike,
  initialConfig?: Partial<OrthoCellConfig>,
): OrthoCellRunner {
  const dim = assertDim(initialConfig?.dim ?? DEFAULT_ORTHO_CELL_CONFIG.dim);
  const alpha = assertFinite(initialConfig?.alpha ?? DEFAULT_ORTHO_CELL_CONFIG.alpha, "alpha");
  const beta = assertFinite(initialConfig?.beta ?? DEFAULT_ORTHO_CELL_CONFIG.beta, "beta");

  const cfgTbl = program.tables.OrthoConfig;
  const pTbl = program.tables.OrthoParams;
  const sTbl = program.tables.OrthoState;
  const stTbl = program.tables.OrthoStats;

  program.actions.ortho_init(dim, alpha, beta);

  const writeVec = (dst: Float32Array, src: ArrayLike<number>, label: string): void => {
    for (let i = 0; i < dim; i++) {
      dst[i] = assertFinite(src[i] ?? 0, `${label}[${i}]`);
    }
    for (let i = dim; i < ORTHO_MAX_DIM; i++) {
      dst[i] = 0;
    }
  };

  const readStats = (): OrthoCellStepStats => {
    const normSq = stTbl.norm_sq[0] ?? 0;
    return {
      stepCount: stTbl.step_count[0] ?? 0,
      normSq,
      norm: Math.sqrt(Math.max(normSq, 0)),
      vNormSq: stTbl.last_v_norm_sq[0] ?? 0,
    };
  };

  return {
    program,
    dim,
    setReflectionVector(v: ArrayLike<number>): void {
      writeVec(pTbl.v, v, "v");
    },
    setInputAffine(wIn: ArrayLike<number>, bIn?: ArrayLike<number>): void {
      writeVec(pTbl.w_in, wIn, "wIn");
      if (bIn !== undefined) {
        writeVec(pTbl.b_in, bIn, "bIn");
      }
    },
    setDyTParams(nextAlpha: number, gamma?: ArrayLike<number>, shift?: ArrayLike<number>): void {
      cfgTbl.alpha[0] = assertFinite(nextAlpha, "alpha");
      if (gamma !== undefined) {
        writeVec(pTbl.gamma, gamma, "gamma");
      }
      if (shift !== undefined) {
        writeVec(pTbl.shift, shift, "shift");
      }
    },
    setState(h: ArrayLike<number>): void {
      writeVec(sTbl.h, h, "h");
    },
    readState(out?: Float32Array): Float32Array {
      const dst = out ?? new Float32Array(dim);
      for (let i = 0; i < dim; i++) {
        dst[i] = sTbl.h[i] ?? 0;
      }
      return dst;
    },
    applyHouseholder(v?: ArrayLike<number>): OrthoCellStepStats {
      if (v !== undefined) {
        writeVec(pTbl.v, v, "v");
      }
      program.actions.apply_householder_step();
      return readStats();
    },
    stepDyT(x: ArrayLike<number>, v?: ArrayLike<number>): OrthoCellStepStats {
      if (v !== undefined) {
        writeVec(pTbl.v, v, "v");
      }
      writeVec(sTbl.x, x, "x");
      program.actions.step_dyt_ortho_cell();
      return readStats();
    },
    dispose(): void {
      if (program.dispose) {
        program.dispose();
      }
    },
  };
}
