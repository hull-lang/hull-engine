// Unit tests for SlabRuntime fork()/forkAsync() @tune propagation, raw-export fallback,
// streaming instantiation, and transactional disposal on failure.

import { describe, expect, test } from "bun:test";
import { createSlabRuntime, type HullCpuTuneSpace } from "../../core/host/runtime.ts";
import type { HullProgramBase, HullProgramModuleLike, RichHullLayout } from "../../core/host/slab_codec.ts";

const MIN_LAYOUT: RichHullLayout = {
  layoutHash: "fork-tune-test",
  totalBytes: 64,
  minPages: 1,
  tables: {},
};

const STEP_SPACE: HullCpuTuneSpace = {
  fnName: "step",
  tiles: [0, 64],
  unrolls: [1, 4],
  defaultTile: 0,
  defaultUnroll: 1,
  tileSetter: "__hull_set_tune_tile_step",
  unrollSetter: "__hull_set_tune_unroll_step",
  bitExact: true,
};

interface RawTuneProg extends HullProgramBase {
  readonly state: { tile: number; unroll: number };
  disposeCount: number;
}

function makeRawProg(opts?: {
  omitGetters?: boolean;
  throwOnSet?: boolean;
}): RawTuneProg {
  const state = { tile: 0, unroll: 1 };
  const exports: Record<string, unknown> = {
    __hull_set_tune_tile_step: (t: number) => {
      if (opts?.throwOnSet) throw new Error("injected-tune-setter-failure");
      state.tile = t;
    },
    __hull_set_tune_unroll_step: (u: number) => {
      state.unroll = u;
    },
  };
  if (!opts?.omitGetters) {
    exports["__hull_get_tune_tile_step"] = () => state.tile;
    exports["__hull_get_tune_unroll_step"] = () => state.unroll;
  }
  const prog: RawTuneProg = {
    memory: new WebAssembly.Memory({ initial: 1 }),
    disposed: false,
    state,
    disposeCount: 0,
    exports,
    dispose() {
      prog.disposeCount += 1;
      Reflect.set(prog, "disposed", true);
    },
  };
  return prog;
}

describe("SlabRuntime fork()/forkAsync() @tune edge & failure paths", () => {
  test("raw export fallback preserves tune state across fork() and streaming forkAsync()", async () => {
    let streamingCalls = 0;
    const mod: HullProgramModuleLike<RawTuneProg> = {
      HULL_LAYOUT: MIN_LAYOUT,
      HULL_TUNE_SPACES: { step: STEP_SPACE },
      wasmUrl: "https://example.test/program.wasm",
      createProgram: () => makeRawProg(),
      createProgramStreaming: async (url) => {
        expect(url).toBe("https://example.test/program.wasm");
        streamingCalls += 1;
        return makeRawProg();
      },
    };
    const rt = createSlabRuntime(mod);
    try {
      rt.program.state.tile = 64;
      rt.program.state.unroll = 4;
      const syncFork = rt.fork();
      const asyncFork = await rt.forkAsync();
      try {
        expect(streamingCalls).toBe(1);
        expect(syncFork.program.state).toEqual({ tile: 64, unroll: 4 });
        expect(asyncFork.program.state).toEqual({ tile: 64, unroll: 4 });
      } finally {
        syncFork.dispose();
        asyncFork.dispose();
      }
    } finally {
      rt.dispose();
    }
  });

  test("fork() fails closed and disposes child when getters are missing or setter throws", () => {
    const created: RawTuneProg[] = [];
    const missingGetterMod: HullProgramModuleLike<RawTuneProg> = {
      HULL_LAYOUT: MIN_LAYOUT,
      HULL_TUNE_SPACES: { step: STEP_SPACE },
      createProgram: () => {
        const p = makeRawProg({ omitGetters: true });
        created.push(p);
        return p;
      },
    };
    const rtNoGet = createSlabRuntime(missingGetterMod);
    try {
      expect(() => rtNoGet.fork()).toThrow(/missing getters/);
      expect(created[1]?.disposeCount).toBe(1);
    } finally {
      rtNoGet.dispose();
    }

    const throwChildren: RawTuneProg[] = [];
    let count = 0;
    const throwSetMod: HullProgramModuleLike<RawTuneProg> = {
      HULL_LAYOUT: MIN_LAYOUT,
      HULL_TUNE_SPACES: { step: STEP_SPACE },
      createProgram: () => {
        const p = makeRawProg({ throwOnSet: count++ > 0 });
        throwChildren.push(p);
        return p;
      },
    };
    const rtThrow = createSlabRuntime(throwSetMod);
    try {
      rtThrow.program.state.tile = 64;
      expect(() => rtThrow.fork()).toThrow("injected-tune-setter-failure");
      expect(throwChildren[1]?.disposeCount).toBe(1);
    } finally {
      rtThrow.dispose();
    }
  });

  test("forkAsync() disposes newly instantiated program and rejects if parent disposes mid-stream", async () => {
    const deferred: { resolve: ((prog: RawTuneProg) => void) | null } = { resolve: null };
    const mod: HullProgramModuleLike<RawTuneProg> = {
      HULL_LAYOUT: MIN_LAYOUT,
      HULL_TUNE_SPACES: { step: STEP_SPACE },
      wasmUrl: "https://example.test/deferred.wasm",
      createProgram: () => makeRawProg(),
      createProgramStreaming: () =>
        new Promise<RawTuneProg>((resolve) => {
          deferred.resolve = resolve;
        }),
    };
    const rt = createSlabRuntime(mod);
    const pendingFork = rt.forkAsync();
    rt.dispose();
    const streamedChild = makeRawProg();
    expect(deferred.resolve).not.toBeNull();
    deferred.resolve?.(streamedChild);
    await expect(pendingFork).rejects.toThrow(/disposed/);
    expect(streamedChild.disposeCount).toBe(1);
  });
});
