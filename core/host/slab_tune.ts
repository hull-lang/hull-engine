// Disposal-safe CPU Wasm `@tune` adapter and config propagation helpers for `SlabRuntime`.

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

function readTuneConfig<TProg extends HullProgramBase>(
  program: TProg,
  fnName: string,
): CpuTuneConfig {
  if (typeof program.getTuneConfig === "function") {
    return program.getTuneConfig(fnName);
  }
  const tileGetter = `__hull_get_tune_tile_${fnName}`;
  const unrollGetter = `__hull_get_tune_unroll_${fnName}`;
  const getTile = program.exports?.[tileGetter];
  const getUnroll = program.exports?.[unrollGetter];
  if (typeof getTile !== "function" || typeof getUnroll !== "function") {
    throw new Error(
      `SlabRuntime: missing getters "${tileGetter}" / "${unrollGetter}" for "${fnName}"`,
    );
  }
  const tile: unknown = Reflect.apply(getTile, program.exports, []);
  const unroll: unknown = Reflect.apply(getUnroll, program.exports, []);
  if (typeof tile !== "number" || typeof unroll !== "number") {
    throw new Error(`SlabRuntime: invalid tune getter result for "${fnName}"`);
  }
  return { tile, unroll };
}

function writeTuneConfig<TProg extends HullProgramBase>(
  program: TProg,
  space: HullCpuTuneSpace | undefined,
  fnName: string,
  tile: number,
  unroll: number,
): void {
  if (typeof program.setTuneConfig === "function") {
    program.setTuneConfig(fnName, tile, unroll);
    return;
  }
  if (!space) throw new Error(`SlabRuntime: unknown @tune function "${fnName}"`);
  const setTile = program.exports?.[space.tileSetter];
  const setUnroll = program.exports?.[space.unrollSetter];
  if (typeof setTile !== "function" || typeof setUnroll !== "function") {
    throw new Error(
      `SlabRuntime: missing setters "${space.tileSetter}" / "${space.unrollSetter}" for "${fnName}"`,
    );
  }
  Reflect.apply(setTile, program.exports, [tile]);
  Reflect.apply(setUnroll, program.exports, [unroll]);
}

/** Copies active `@tune` `(tile, unroll)` configs for every key in `mod.HULL_TUNE_SPACES` onto `dstProg`. */
export function copyTuneConfig<TProg extends HullProgramBase>(
  mod: HullProgramModuleLike<TProg>,
  srcProg: TProg,
  dstProg: TProg,
): void {
  const spaces = mod.HULL_TUNE_SPACES;
  if (!spaces) return;
  for (const [fnName, space] of Object.entries(spaces)) {
    const cfg = readTuneConfig(srcProg, fnName);
    writeTuneConfig(dstProg, space, fnName, cfg.tile, cfg.unroll);
  }
}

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
      writeTuneConfig(program, spaces[fnName], fnName, tile, unroll);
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
