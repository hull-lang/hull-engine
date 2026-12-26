// Typed TypeScript host wrapper for `parts/nn/ortho_cell.hull`
// (Elementwise DyT + O(k) scale-invariant Rank-1 Householder orthogonal cell, k <= 16).

export const ORTHO_MAX_DIM = 16;

export interface OrthoCellConfig {
  readonly dim: number;
  readonly alpha: number;
  readonly beta: number;
}

export interface OrthoCellInitOptions extends Partial<OrthoCellConfig> {
  /** When `false`, attaches to an existing/forked slab without calling `ortho_init()`. Default: `true`. */
  readonly initialize?: boolean;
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

function assertFiniteF32(value: number, label: string): number {
  const f = Math.fround(value);
  if (!Number.isFinite(value) || !Number.isFinite(f)) {
    throw new RangeError(`${label} must be a finite float32 (got ${value})`);
  }
  return f;
}

function clampDimRead(raw: number): number {
  const n = Math.trunc(raw);
  return n < 1 ? 1 : n > ORTHO_MAX_DIM ? ORTHO_MAX_DIM : n;
}

function makeAbortError(msg: string): Error {
  return new DOMException(msg, "AbortError");
}

function wrapFetchWithAbort(signal: AbortSignal): typeof fetch {
  const wrapped = (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) =>
    fetch(input, { ...init, signal });
  return Object.assign(wrapped, fetch);
}

/** Instantiates the compiled `parts/nn/ortho_cell.hull` Wasm program with `AbortSignal` cleanup. */
export async function loadOrthoCellProgram(
  signal?: AbortSignal,
): Promise<OrthoCellProgramLike> {
  if (signal?.aborted) throw makeAbortError("Aborted while loading ortho_cell Wasm module");
  const mod = await import("./ortho_cell.hull?wasm");
  if (signal?.aborted) throw makeAbortError("Aborted while loading ortho_cell Wasm module");
  const prog =
    typeof mod.wasmUrl === "string" && mod.wasmUrl.length > 0
      ? await mod.createProgramStreaming(
          mod.wasmUrl,
          signal ? { fetch: wrapFetchWithAbort(signal) } : undefined,
        )
      : mod.createProgram();
  if (signal?.aborted) {
    prog.dispose?.();
    throw makeAbortError("Aborted while loading ortho_cell Wasm module");
  }
  return prog;
}

/** Typed host wrapper for `parts/nn/ortho_cell.hull` with atomic finite-f32 validation. */
export function createOrthoCellRunner(
  program: OrthoCellProgramLike,
  initialConfig?: OrthoCellInitOptions,
): OrthoCellRunner {
  const cfgTbl = program.tables.OrthoConfig;
  const pTbl = program.tables.OrthoParams;
  const sTbl = program.tables.OrthoState;
  const stTbl = program.tables.OrthoStats;

  if (initialConfig?.initialize !== false) {
    const dim = assertDim(initialConfig?.dim ?? DEFAULT_ORTHO_CELL_CONFIG.dim);
    const alpha = assertFiniteF32(initialConfig?.alpha ?? DEFAULT_ORTHO_CELL_CONFIG.alpha, "alpha");
    const beta = assertFiniteF32(initialConfig?.beta ?? DEFAULT_ORTHO_CELL_CONFIG.beta, "beta");
    program.actions.ortho_init(dim, alpha, beta);
  }

  const readDim = (): number => clampDimRead(cfgTbl.dim[0] ?? ORTHO_MAX_DIM);

  const preflightVec = (src: ArrayLike<number>, dim: number, label: string): Float32Array => {
    const buf = new Float32Array(dim);
    for (let i = 0; i < dim; i++) {
      buf[i] = assertFiniteF32(src[i] ?? 0, `${label}[${i}]`);
    }
    return buf;
  };

  const commitVec = (dst: Float32Array, buf: Float32Array): void => {
    dst.set(buf, 0);
    for (let i = buf.length; i < ORTHO_MAX_DIM; i++) dst[i] = 0;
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
    get dim(): number {
      return readDim();
    },
    setReflectionVector(v: ArrayLike<number>): void {
      commitVec(pTbl.v, preflightVec(v, readDim(), "v"));
    },
    setInputAffine(wIn: ArrayLike<number>, bIn?: ArrayLike<number>): void {
      const d = readDim();
      const nextW = preflightVec(wIn, d, "wIn");
      const nextB = bIn !== undefined ? preflightVec(bIn, d, "bIn") : null;
      commitVec(pTbl.w_in, nextW);
      if (nextB !== null) commitVec(pTbl.b_in, nextB);
    },
    setDyTParams(nextAlpha: number, gamma?: ArrayLike<number>, shift?: ArrayLike<number>): void {
      const d = readDim();
      const a = assertFiniteF32(nextAlpha, "alpha");
      const nextGamma = gamma !== undefined ? preflightVec(gamma, d, "gamma") : null;
      const nextShift = shift !== undefined ? preflightVec(shift, d, "shift") : null;
      cfgTbl.alpha[0] = a;
      if (nextGamma !== null) commitVec(pTbl.gamma, nextGamma);
      if (nextShift !== null) commitVec(pTbl.shift, nextShift);
    },
    setState(h: ArrayLike<number>): void {
      commitVec(sTbl.h, preflightVec(h, readDim(), "h"));
    },
    readState(out?: Float32Array): Float32Array {
      const d = readDim();
      const dst = out ?? new Float32Array(d);
      for (let i = 0; i < d; i++) dst[i] = sTbl.h[i] ?? 0;
      return dst;
    },
    applyHouseholder(v?: ArrayLike<number>): OrthoCellStepStats {
      if (v !== undefined) commitVec(pTbl.v, preflightVec(v, readDim(), "v"));
      program.actions.apply_householder_step();
      return readStats();
    },
    stepDyT(x: ArrayLike<number>, v?: ArrayLike<number>): OrthoCellStepStats {
      const d = readDim();
      const nextX = preflightVec(x, d, "x");
      const nextV = v !== undefined ? preflightVec(v, d, "v") : null;
      if (nextV !== null) commitVec(pTbl.v, nextV);
      commitVec(sTbl.x, nextX);
      program.actions.step_dyt_ortho_cell();
      return readStats();
    },
    dispose(): void {
      if (program.dispose) program.dispose();
    },
  };
}
