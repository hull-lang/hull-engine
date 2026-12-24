// Unit & integration tests for Hull 0.9.0 CPU Wasm `@tune` in SlabRuntime
// and `core/render/cull.hull` schedule-dependent atomic eligibility.

import { describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { createTuneCache } from "@hull-lang/sdk";
import { resolveHullBin } from "@hull-lang/vite";
import { createSlabRuntime, type CpuTuneConfig } from "../../core/host/runtime.ts";
import type { HullProgramBase, HullProgramModuleLike } from "../../core/host/slab_codec.ts";
import * as arenaMod from "../../dist/fixture-arena/program.js";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));

function makeHullEnv(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) if (v !== undefined) out[k] = v;
  out["HULL_BIN"] = HULL_BIN;
  return out;
}
const HULL_ENV = makeHullEnv();

interface TunableBodyProgram extends HullProgramBase {
  readonly actions: {
    readonly init_bodies: () => void;
    readonly step_bodies: () => void;
  };
  readonly tables: {
    readonly Bodies: {
      readonly px: Float32Array;
      readonly vx: Float32Array;
    };
    readonly Meta: {
      readonly ticks: Uint32Array;
    };
  };
  setTuneConfig(fnName: string, tile: number, unroll: number): void;
  getTuneConfig(fnName: string): CpuTuneConfig;
}

const TUNABLE_HULL_SRC = `
hull Bodies[512] {
  px: [512]f32
  vx: [512]f32
}

hull Meta[1] {
  ticks: u32
}

pub action init_bodies() {
  for i in 0..512 {
    Bodies.px[i] = f32(i) * 0.25
    Bodies.vx[i] = 1.5 - f32(i % 7) * 0.125
  }
  Meta.ticks[0] = 0
}

@tune(tile: [64, 128, 256, 0], unroll: [1, 2, 4])
pub action step_bodies() {
  for i in 0..512 {
    Bodies.px[i] = Bodies.px[i] + Bodies.vx[i] * 0.016666668
  }
  Meta.ticks[0] = Meta.ticks[0] + 1
}
`;

function isTunableModule(v: unknown): v is HullProgramModuleLike<TunableBodyProgram> {
  return (
    typeof v === "object" &&
    v !== null &&
    "HULL_LAYOUT" in v &&
    "createProgram" in v &&
    typeof v.createProgram === "function"
  );
}

describe("SlabRuntime.autotune() with real Hull 0.9.0 @tune Wasm modules", () => {
  test("tunes @tune kernel with 0-byte memory drift, bit-exact parity, cache hit, and disposed guard", async () => {
    const tmpDir = mkdtempSync(join(tmpdir(), "hull-engine-cpu-tune-"));
    try {
      const hullFile = join(tmpDir, "tunable.hull");
      const outDir = join(tmpDir, "out");
      writeFileSync(hullFile, TUNABLE_HULL_SRC, "utf8");

      const checkProc = Bun.spawnSync([HULL_BIN, "check", "--json", hullFile], {
        cwd: tmpDir,
        env: HULL_ENV,
        stdout: "pipe",
        stderr: "pipe",
      });
      expect(checkProc.exitCode).toBe(0);

      const buildProc = Bun.spawnSync(
        [HULL_BIN, "build", hullFile, "--target=wasm", "--format=esm", `--out=${outDir}`],
        { cwd: tmpDir, env: HULL_ENV, stdout: "pipe", stderr: "pipe" },
      );
      expect(buildProc.exitCode).toBe(0);

      const modRaw: unknown = await import(pathToFileURL(join(outDir, "program.js")).href);
      expect(isTunableModule(modRaw)).toBe(true);
      if (!isTunableModule(modRaw)) return;

      const space = modRaw.HULL_TUNE_SPACES?.["step_bodies"];
      expect(space).toBeDefined();
      expect(space?.bitExact).toBe(true);
      expect(space?.tiles).toEqual([64, 128, 256, 0]);
      expect(space?.unrolls).toEqual([1, 2, 4]);

      const cache = createTuneCache({ indexedDB: null, localStorage: null });
      const rt = createSlabRuntime(modRaw);
      try {
        rt.program.actions.init_bodies();
        rt.program.actions.step_bodies();
        const beforeSnap = rt.snapshot();
        expect(rt.program.tables.Meta.ticks[0]).toBe(1);

        let probes = 0;
        const result = await rt.autotune(
          (fnName, prog) => {
            if (fnName === "step_bodies") {
              probes += 1;
              prog.actions.step_bodies();
            }
          },
          { budgetMs: 5000, minSampleMs: 0.5, cache },
        );

        expect(probes).toBeGreaterThan(0);
        expect(result.aborted).toBe(false);
        const k = result.kernels["step_bodies"];
        expect(k).toBeDefined();
        if (!k || !space) return;
        expect(k.cached).toBe(false);
        expect(k.completed).toBe(true);
        expect(k.evaluations).toBeGreaterThan(0);
        expect(space.tiles).toContain(k.tile);
        expect(space.unrolls).toContain(k.unroll);

        // Applied directly onto the live Wasm program.
        expect(rt.program.getTuneConfig("step_bodies")).toEqual({ tile: k.tile, unroll: k.unroll });

        // Both fork() and forkAsync() preserve autotuned and explicit non-default (tile, unroll) configs.
        const altTile = space.tiles.find((t) => t !== space.defaultTile) ?? space.defaultTile;
        const altUnroll = space.unrolls.find((u) => u !== space.defaultUnroll) ?? space.defaultUnroll;
        expect(altTile).not.toBe(space.defaultTile);
        expect(altUnroll).not.toBe(space.defaultUnroll);
        const tunedCfg = { tile: k.tile, unroll: k.unroll };
        for (const [idx, target] of [tunedCfg, { tile: altTile, unroll: altUnroll }].entries()) {
          if (idx > 0) rt.program.setTuneConfig("step_bodies", target.tile, target.unroll);
          const syncFork = rt.fork();
          const asyncFork = await rt.forkAsync();
          try {
            expect(syncFork.program.getTuneConfig("step_bodies")).toEqual(target);
            expect(asyncFork.program.getTuneConfig("step_bodies")).toEqual(target);
            syncFork.program.setTuneConfig("step_bodies", space.defaultTile, space.defaultUnroll);
            expect(rt.program.getTuneConfig("step_bodies")).toEqual(target);
          } finally {
            syncFork.dispose();
            asyncFork.dispose();
          }
        }
        rt.program.setTuneConfig("step_bodies", k.tile, k.unroll);

        // Bit-exact 0-byte linear-memory invariance across all tuning probes.
        const afterSnap = rt.snapshot();
        expect(afterSnap).toEqual(beforeSnap);
        expect(rt.diffWith(beforeSnap)).toEqual([]);

        // Stepping with tuned config produces bit-exact output vs default config on a forked runtime.
        const defaultFork = rt.fork();
        try {
          defaultFork.program.setTuneConfig("step_bodies", space.defaultTile, space.defaultUnroll);
          for (let step = 0; step < 8; step++) {
            rt.program.actions.step_bodies();
            defaultFork.program.actions.step_bodies();
          }
          expect(rt.snapshot()).toEqual(defaultFork.snapshot());
          expect(rt.program.tables.Meta.ticks[0]).toBe(9);
        } finally {
          defaultFork.dispose();
        }

        // Second runtime with same cache gets an instant cache hit and applies cached config.
        const rtCached = createSlabRuntime(modRaw);
        try {
          rtCached.program.actions.init_bodies();
          const snapBeforeCached = rtCached.snapshot();
          let cachedProbes = 0;
          const cachedRes = await rtCached.autotune(
            (_fnName, prog) => {
              cachedProbes += 1;
              prog.actions.step_bodies();
            },
            { cache },
          );
          expect(cachedProbes).toBe(0);
          const ck = cachedRes.kernels["step_bodies"];
          expect(ck?.cached).toBe(true);
          expect(ck?.evaluations).toBe(0);
          expect(ck?.tile).toBe(k.tile);
          expect(ck?.unroll).toBe(k.unroll);
          expect(rtCached.program.getTuneConfig("step_bodies")).toEqual({ tile: k.tile, unroll: k.unroll });
          expect(rtCached.snapshot()).toEqual(snapBeforeCached);
        } finally {
          rtCached.dispose();
        }
      } finally {
        rt.dispose();
      }

      // Disposed BEFORE autotune fails closed.
      await expect(rt.autotune(() => {})).rejects.toThrow(/disposed/);

      // Disposed DURING async cache read resolves cleanly with aborted: true (no rejection).
      const rtMidCache = createSlabRuntime(modRaw);
      const midCacheRes = await rtMidCache.autotune(
        () => { throw new Error("probe must not run after mid-cache dispose"); },
        {
          cache: {
            backend: "memory",
            get: async () => { rtMidCache.dispose(); return undefined; },
            set: async () => {},
            delete: async () => {},
            clear: async () => {},
            invalidate: async () => 0,
            close: () => {},
          },
        },
      );
      expect(midCacheRes.aborted).toBe(true);

      // Disposed DURING probe search resolves cleanly with aborted: true (no setter throw).
      const rtMidProbe = createSlabRuntime(modRaw);
      rtMidProbe.program.actions.init_bodies();
      let probeCalls = 0;
      const midProbeRes = await rtMidProbe.autotune(
        (_fnName, prog) => {
          probeCalls += 1;
          prog.actions.step_bodies();
          if (probeCalls === 1) rtMidProbe.dispose();
        },
        { budgetMs: 5000, minSampleMs: 0.5, cache: createTuneCache({ indexedDB: null, localStorage: null }) },
      );
      expect(probeCalls).toBe(1);
      expect(midProbeRes.aborted).toBe(true);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  test("backwards-compatible no-op on untuned modules (with or without HULL_TUNE_SPACES)", async () => {
    const rt = createSlabRuntime(arenaMod);
    try {
      rt.program.actions.reset_arena(42, 0.016666668);
      const before = rt.snapshot();
      let called = 0;
      const res = await rt.autotune(() => {
        called += 1;
      });
      expect(called).toBe(0);
      expect(res.aborted).toBe(false);
      expect(res.kernels).toEqual({});
      expect(rt.snapshot()).toEqual(before);
    } finally {
      rt.dispose();
    }

    // Legacy module shape omitting HULL_TUNE_SPACES entirely
    const legacyMod: HullProgramModuleLike<ReturnType<typeof arenaMod.createProgram>> = {
      HULL_LAYOUT: arenaMod.HULL_LAYOUT,
      createProgram: arenaMod.createProgram,
    };
    const legacyRt = createSlabRuntime(legacyMod);
    try {
      const res = await legacyRt.autotune(() => {});
      expect(res.kernels).toEqual({});
      expect(res.aborted).toBe(false);
    } finally {
      legacyRt.dispose();
    }
  });

  test("core/render/cull.hull stays plain @compute(64) because cull_items & cull_transforms atomic_add are E_TUNE_INELIGIBLE", () => {
    const okProc = Bun.spawnSync([HULL_BIN, "check", "--json", "core/render/cull.hull"], {
      cwd: ROOT,
      env: HULL_ENV,
      stdout: "pipe",
      stderr: "pipe",
    });
    expect(okProc.exitCode).toBe(0);

    const cullSrc = readFileSync(resolve(ROOT, "core/render/cull.hull"), "utf8");
    for (const fnSig of ["fn cull_items(", "fn cull_transforms("]) {
      const tunedCopy = cullSrc.replace(
        `@compute(64)\n${fnSig}`,
        `@tune(workgroup: [64, 128], items: [1, 2])\n@compute(64)\n${fnSig}`,
      );
      expect(tunedCopy).not.toBe(cullSrc);

      const tmpProbe = resolve(ROOT, "core/render/__neg_cull_tune_probe.hull");
      const tmpOut = mkdtempSync(join(tmpdir(), "hull-engine-cull-neg-"));
      writeFileSync(tmpProbe, tunedCopy, "utf8");
      try {
        const negProc = Bun.spawnSync(
          [HULL_BIN, "build", "core/render/__neg_cull_tune_probe.hull", "--target=wasm", "--format=esm", `--out=${tmpOut}`],
          { cwd: ROOT, env: HULL_ENV, stdout: "pipe", stderr: "pipe" },
        );
        expect(negProc.exitCode).not.toBe(0);
        expect(`${negProc.stdout.toString()}\n${negProc.stderr.toString()}`).toContain("E_TUNE_INELIGIBLE");
      } finally {
        if (existsSync(tmpProbe)) rmSync(tmpProbe, { force: true });
        rmSync(tmpOut, { recursive: true, force: true });
      }
    }
  });
});
