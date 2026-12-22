// Typed TypeScript loader over `parts/nn/mlp_infer.hull?wasm` for external package consumers.

import type { WasmMlpProgramLike } from "./weights";

/** Instantiates the compiled `parts/nn/mlp_infer.hull` Wasm SIMD128 MLP program. */
export async function loadMlpProgram(signal?: AbortSignal): Promise<WasmMlpProgramLike> {
  const mlpMod = await import("./mlp_infer.hull?wasm");
  if (signal?.aborted) throw new Error("Aborted while loading NN MLP Wasm module");
  return typeof mlpMod.wasmUrl === "string" && mlpMod.wasmUrl.length > 0
    ? await mlpMod.createProgramStreaming(mlpMod.wasmUrl)
    : mlpMod.createProgram();
}
