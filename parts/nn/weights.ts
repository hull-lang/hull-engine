// Binary weight codec, quantization helpers, deterministic Gaussian initializer,
// and canonical Wasm SIMD128 MLP runner (`parts/nn/mlp_infer.hull`).
// Layout: W1[64*64] (0..4095) | b1[64] (4096..4159) | W2[6*64] (4160..4543) | b2[6] (4544..4549)
// Total: 4,550 f32 weights = 18,200 bytes (17.77 KiB).

export const MLP_INPUT_DIM = 64;
export const MLP_HIDDEN_DIM = 64;
export const MLP_OUTPUT_DIM = 6;

export const MLP_W1_OFFSET = 0;
export const MLP_W1_LEN = MLP_HIDDEN_DIM * MLP_INPUT_DIM; // 4,096
export const MLP_B1_OFFSET = MLP_W1_OFFSET + MLP_W1_LEN; // 4,096
export const MLP_B1_LEN = MLP_HIDDEN_DIM; // 64
export const MLP_W2_OFFSET = MLP_B1_OFFSET + MLP_B1_LEN; // 4,160
export const MLP_W2_LEN = MLP_OUTPUT_DIM * MLP_HIDDEN_DIM; // 384
export const MLP_B2_OFFSET = MLP_W2_OFFSET + MLP_W2_LEN; // 4,544
export const MLP_B2_LEN = MLP_OUTPUT_DIM; // 6
export const MLP_WEIGHT_COUNT = MLP_B2_OFFSET + MLP_B2_LEN; // 4,550
export const MLP_WEIGHT_BYTES = MLP_WEIGHT_COUNT * 4; // 18,200 B

export interface QuantizedWeightsInt8 {
  readonly scale: number;
  readonly data: Int8Array;
}

/** Structural contract matching `parts/nn/mlp_infer.hull`'s compiled `HullProgram`. */
export interface WasmMlpProgramLike {
  readonly tables: {
    readonly MlpWeights: { readonly data: Float32Array };
    readonly MlpObs: { readonly data: Float32Array };
    readonly MlpAction: { readonly data: Float32Array };
  };
  readonly actions: {
    readonly mlp_forward: () => void;
  };
  readonly disposed?: boolean;
  dispose?: () => void;
}

export interface WasmMlpRunner {
  readonly program: WasmMlpProgramLike;
  loadWeights(weights: Float32Array): void;
  loadWeightsBinary(bytes: Uint8Array): void;
  inferVector(obs: Float32Array, obsOffset: number, outVec: Float32Array, outOffset?: number): Float32Array;
  dispose(): void;
}

/** Validates exact weight count and finiteness of every float32 entry. */
export function validateWeights(weights: Float32Array): void {
  if (weights.length !== MLP_WEIGHT_COUNT) {
    throw new Error(
      `Invalid MLP weight count: got ${weights.length}, expected ${MLP_WEIGHT_COUNT}`,
    );
  }
  for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
    const v = weights[i] ?? Number.NaN;
    if (!Number.isFinite(v)) {
      throw new Error(`Non-finite MLP weight at index ${i}`);
    }
  }
}

/**
 * Canonical zero-alloc Wasm SIMD128 MLP runner wrapping a compiled `mlp_infer.hull` program.
 * All forward passes execute in Wasm SIMD128 (no duplicate JS forward pass).
 */
export function createWasmMlpRunner(
  program: WasmMlpProgramLike,
  initialWeights?: Float32Array,
): WasmMlpRunner {
  const wData = program.tables.MlpWeights.data;
  const obsData = program.tables.MlpObs.data;
  const actData = program.tables.MlpAction.data;
  const forward = program.actions.mlp_forward;

  const loadWeights = (weights: Float32Array): void => {
    validateWeights(weights);
    wData.set(weights);
  };

  if (initialWeights !== undefined) {
    loadWeights(initialWeights);
  }

  return {
    program,
    loadWeights,
    loadWeightsBinary(bytes: Uint8Array): void {
      loadWeights(decodeWeightsBinary(bytes));
    },
    inferVector(
      obs: Float32Array,
      obsOffset: number,
      outVec: Float32Array,
      outOffset = 0,
    ): Float32Array {
      for (let i = 0; i < MLP_INPUT_DIM; i++) {
        obsData[i] = obs[obsOffset + i] ?? 0;
      }
      forward();
      for (let o = 0; o < MLP_OUTPUT_DIM; o++) {
        outVec[outOffset + o] = actData[o] ?? 0;
      }
      return outVec;
    },
    dispose(): void {
      if (program.dispose) {
        program.dispose();
      }
    },
  };
}

/** Deterministic 32-bit integer hash for ES noise and match seed mixing. */
export function hashSeedU32(x: number): number {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d) >>> 0;
  h ^= h >>> 15;
  h = Math.imul(h, 0x846ca68b) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

/**
 * Fills `out` with deterministic standard normal `N(0, std)` samples from `seed`.
 * Zero heap allocations; identical output in main thread and worker threads.
 */
export function fillGaussianNoise(seed: number, out: Float32Array, std = 1.0): void {
  let state = hashSeedU32(seed ^ 0x9e3779b9);
  if (state === 0) state = 0x6d2b79f5;

  const n = out.length;
  for (let i = 0; i < n; i += 2) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    const u1 = Math.max(1e-7, ((state >>> 0) + 0.5) / 4294967296);

    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    const u2 = ((state >>> 0) + 0.5) / 4294967296;

    const r = Math.sqrt(-2.0 * Math.log(u1)) * std;
    const theta = 2.0 * Math.PI * u2;
    out[i] = Math.fround(r * Math.cos(theta));
    if (i + 1 < n) {
      out[i + 1] = Math.fround(r * Math.sin(theta));
    }
  }
}

/** Deterministic xorshift32 + Box-Muller initializer for baseline weight vectors. */
export function createRandomWeights(seed: number, std = 0.08): Float32Array {
  const weights = new Float32Array(MLP_WEIGHT_COUNT);
  fillGaussianNoise(seed, weights, std);
  return weights;
}

/** Parses a raw little-endian float32 `.bin` buffer (exact 18,200 bytes) into a `Float32Array`. */
export function decodeWeightsBinary(bytes: Uint8Array): Float32Array {
  if (bytes.byteLength !== MLP_WEIGHT_BYTES) {
    throw new Error(
      `Invalid MLP weight binary length: got ${bytes.byteLength}B, expected ${MLP_WEIGHT_BYTES}B (${MLP_WEIGHT_COUNT} f32)`,
    );
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float32Array(MLP_WEIGHT_COUNT);
  for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
    const v = view.getFloat32(i * 4, true);
    if (!Number.isFinite(v)) {
      throw new Error(`Non-finite weight at index ${i}`);
    }
    out[i] = v;
  }
  return out;
}

/** Encodes a 4,550-float `Float32Array` into little-endian raw bytes (18,200 B). */
export function encodeWeightsBinary(weights: Float32Array): Uint8Array {
  validateWeights(weights);
  const out = new Uint8Array(MLP_WEIGHT_BYTES);
  const view = new DataView(out.buffer);
  for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
    view.setFloat32(i * 4, weights[i] ?? 0, true);
  }
  return out;
}

/** Symmetric per-tensor int8 quantization (`q = round(w / scale)`, `scale = max(|w|) / 127`). */
export function quantizeWeightsInt8(weights: Float32Array): QuantizedWeightsInt8 {
  validateWeights(weights);
  let maxAbs = 0;
  for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
    const a = Math.abs(weights[i] ?? 0);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs > 0 ? maxAbs / 127 : 1;
  const invScale = maxAbs > 0 ? 127 / maxAbs : 0;
  const data = new Int8Array(MLP_WEIGHT_COUNT);
  for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
    const q = Math.round((weights[i] ?? 0) * invScale);
    data[i] = q < -127 ? -127 : q > 127 ? 127 : q;
  }
  return { scale, data };
}

/** Reconstructs float32 weights from a symmetric int8 quantized buffer. */
export function dequantizeWeightsInt8(
  quantized: QuantizedWeightsInt8,
  out: Float32Array = new Float32Array(MLP_WEIGHT_COUNT),
): Float32Array {
  if (quantized.data.length !== MLP_WEIGHT_COUNT) {
    throw new Error(
      `Invalid quantized weight count: got ${quantized.data.length}, expected ${MLP_WEIGHT_COUNT}`,
    );
  }
  if (!Number.isFinite(quantized.scale) || quantized.scale < 0) {
    throw new Error(`Invalid quantized scale: ${quantized.scale}`);
  }
  const s = quantized.scale;
  for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
    out[i] = Math.fround((quantized.data[i] ?? 0) * s);
  }
  return out;
}
