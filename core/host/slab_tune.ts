// Disposal-safe CPU Wasm `@tune` adapter for `SlabRuntime.autotune()`.

import {
  tuneWasmProgram,
  type CpuTuneConfig,
  type HullCpuTuneSpace,
  type HullTunableWasmProgramLike,
  type TuneWasmKernelResult,
  type TuneWasmProgramOptions,
  type TuneWasmResult,
} from "@hull-lang/sdk";
import type { HullProgramBase, HullProgramModuleLike, RichHullLayout } from "./slab_codec.ts";

export type {
  CpuTuneConfig,
  HullCpuTuneSpace,
  TuneWasmKernelResult,
  TuneWasmProgramOptions,
  TuneWasmResult,
};

/** Options for `SlabRuntime.autotune()`, locking `layout` and `snapshotBytes` to the full slab. */
export type SlabAutotuneOptions = Omit<TuneWasmProgramOptions, "layout" | "snapshotBytes">;

function createDisposeSafeProgram<TProg extends HullProgramBase>(
  program: TProg,
  spaces: Readonly<Record<string, HullCpuTuneSpace>>,
): HullTunableWasmProgramLike {
  // Capture memory before tuning: generated `program.dispose()` nulls `program.memory`,
  // which would otherwise crash `tuneWasmProgram`'s `finally` restore if disposed mid-probe.
  const memory = program.memory;
  return {
    memory,
    ...(program.exports !== undefined ? { exports: program.exports } : {}),
    setTuneConfig: (fnName, tile, unroll) => {
      if (program.disposed) return;
      if (typeof program.setTuneConfig === "function") {
        program.setTuneConfig(fnName, tile, unroll);
        return;
      }
      const space = spaces[fnName];
      if (!space) throw new Error(`SlabRuntime.autotune: unknown @tune function "${fnName}"`);
      const setTile = program.exports?.[space.tileSetter];
      const setUnroll = program.exports?.[space.unrollSetter];
      if (typeof setTile !== "function" || typeof setUnroll !== "function") {
        throw new Error(
          `SlabRuntime.autotune: missing setters "${space.tileSetter}" / "${space.unrollSetter}" for "${fnName}"`,
        );
      }
      Reflect.apply(setTile, program.exports, [tile]);
      Reflect.apply(setUnroll, program.exports, [unroll]);
    },
  };
}

/**
 * Runs `@hull-lang/sdk`'s `tuneWasmProgram` against `program` with full-slab `[0, layout.totalBytes)`
 * snapshot/restore enforced and mid-tune disposal converted into a clean `{ aborted: true }` result.
 */
export async function autotuneSlabProgram<TProg extends HullProgramBase>(
  program: TProg,
  mod: HullProgramModuleLike<TProg>,
  layout: RichHullLayout,
  probeInvoke: (fnName: string, program: TProg) => void,
  opts?: SlabAutotuneOptions,
): Promise<TuneWasmResult> {
  const spaces = mod.HULL_TUNE_SPACES ?? {};
  const userShouldAbort = opts?.shouldAbort;
  const adapter = createDisposeSafeProgram(program, spaces);
  const res = await tuneWasmProgram(
    adapter,
    spaces,
    (fnName) => {
      if (program.disposed) return;
      probeInvoke(fnName, program);
    },
    {
      ...opts,
      layout,
      snapshotBytes: layout.totalBytes,
      shouldAbort: () => program.disposed || (userShouldAbort?.() ?? false),
    },
  );
  return program.disposed && !res.aborted ? { ...res, aborted: true } : res;
}
