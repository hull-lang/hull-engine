// Architectural layer boundary, provenance, zero-WGSL, and zero-UI-framework contract tests.

import { describe, expect, test } from "bun:test";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { resolveHullBin } from "@hull-lang/vite";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
const TSC_BIN = resolve(ROOT, "node_modules/.bin/tsc");
function makeHullEnv(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined) out[k] = v;
  }
  out["HULL_BIN"] = HULL_BIN;
  return out;
}
const HULL_ENV = makeHullEnv();

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function runCmd(cmd: string[]): { exitCode: number; stdout: string; stderr: string } {
  const proc = Bun.spawnSync(cmd, {
    cwd: ROOT,
    env: HULL_ENV,
    stdout: "pipe",
    stderr: "pipe",
  });
  return {
    exitCode: proc.exitCode ?? -1,
    stdout: proc.stdout.toString(),
    stderr: proc.stderr.toString(),
  };
}

function withTempFile<T>(relPath: string, content: string, fn: (absPath: string) => T): T {
  const absPath = resolve(ROOT, relPath);
  writeFileSync(absPath, content, "utf8");
  try {
    return fn(absPath);
  } finally {
    if (existsSync(absPath)) unlinkSync(absPath);
  }
}

describe("Repository invariants & package provenance", () => {
  test("zero tracked .wgsl files exist in git", () => {
    const res = runCmd(["git", "ls-files", "*.wgsl"]);
    expect(res.exitCode).toBe(0);
    expect(res.stdout.trim()).toBe("");
  });

  test("zero UI framework dependencies in package.json", () => {
    const raw: unknown = JSON.parse(readFileSync(resolve(ROOT, "package.json"), "utf8"));
    expect(isRecord(raw)).toBe(true);
    if (!isRecord(raw)) return;

    const banned = ["solid-js", "@solidjs/web", "vite-plugin-solid", "react"];
    const sections = ["dependencies", "devDependencies", "peerDependencies", "optionalDependencies"];
    for (const sec of sections) {
      const deps = raw[sec];
      if (!isRecord(deps)) continue;
      for (const pkg of banned) {
        expect(Object.prototype.hasOwnProperty.call(deps, pkg)).toBe(false);
      }
    }
  });

  test("installed @hull-lang/sdk and @hull-lang/vite resolve cleanly with zero file:/workspace: deps", () => {
    const raw: unknown = JSON.parse(readFileSync(resolve(ROOT, "package.json"), "utf8"));
    expect(isRecord(raw)).toBe(true);
    if (!isRecord(raw)) return;
    for (const sec of ["dependencies", "devDependencies", "peerDependencies"]) {
      const deps = raw[sec];
      if (!isRecord(deps)) continue;
      for (const [, spec] of Object.entries(deps)) {
        if (typeof spec === "string") {
          expect(spec.startsWith("file:") || spec.startsWith("workspace:")).toBe(false);
        }
      }
    }
    expect(existsSync(resolve(ROOT, "node_modules/@hull-lang/sdk/dist/index.js"))).toBe(true);
    expect(existsSync(resolve(ROOT, "node_modules/@hull-lang/vite/dist/index.js"))).toBe(true);
  });

  test("package.json exports .hull files before .ts wildcards and ships publishable dist/types/*.d.ts", () => {
    const raw: unknown = JSON.parse(readFileSync(resolve(ROOT, "package.json"), "utf8"));
    expect(isRecord(raw)).toBe(true);
    if (!isRecord(raw) || !isRecord(raw["exports"])) return;
    const keys = Object.keys(raw["exports"]);
    const coreHullIdx = keys.indexOf("./core/*.hull");
    const coreTsIdx = keys.indexOf("./core/*");
    const partsHullIdx = keys.indexOf("./parts/*.hull");
    const partsTsIdx = keys.indexOf("./parts/*");
    expect(coreHullIdx).toBeGreaterThanOrEqual(0);
    expect(partsHullIdx).toBeGreaterThanOrEqual(0);
    expect(coreHullIdx).toBeLessThan(coreTsIdx);
    expect(partsHullIdx).toBeLessThan(partsTsIdx);
    expect(existsSync(resolve(ROOT, "dist/types/core/render/camera.d.ts"))).toBe(true);
    expect(existsSync(resolve(ROOT, "dist/types/parts/water/ocean.d.ts"))).toBe(true);
  });

  test("external consumer resolves @hull-lang/engine .hull exports directly to .hull files (not .hull.ts)", () => {
    const tmpDir = mkdtempSync(join(tmpdir(), "hull-engine-consumer-"));
    try {
      mkdirSync(join(tmpDir, "node_modules", "@hull-lang"), { recursive: true });
      symlinkSync(ROOT, join(tmpDir, "node_modules", "@hull-lang", "engine"), "dir");
      writeFileSync(join(tmpDir, "package.json"), JSON.stringify({ name: "ext-consumer", type: "module" }), "utf8");

      const expectedSlab = realpathSync(resolve(ROOT, "core/slab.hull"));
      const expectedSurface = realpathSync(resolve(ROOT, "parts/water/surface.hull"));
      const expectedCamera = realpathSync(resolve(ROOT, "core/render/camera.ts"));

      const bunSlab = Bun.resolveSync("@hull-lang/engine/core/slab.hull", tmpDir);
      const bunSurface = Bun.resolveSync("@hull-lang/engine/parts/water/surface.hull", tmpDir);
      const bunCamera = Bun.resolveSync("@hull-lang/engine/core/render/camera", tmpDir);
      expect(bunSlab.endsWith(".hull")).toBe(true);
      expect(bunSlab.endsWith(".hull.ts")).toBe(false);
      expect(bunSurface.endsWith(".hull")).toBe(true);
      expect(bunSurface.endsWith(".hull.ts")).toBe(false);
      expect(realpathSync(bunSlab)).toBe(expectedSlab);
      expect(realpathSync(bunSurface)).toBe(expectedSurface);
      expect(realpathSync(bunCamera)).toBe(expectedCamera);

      const req = createRequire(join(tmpDir, "consumer.mjs"));
      const nodeSlab = req.resolve("@hull-lang/engine/core/slab.hull");
      const nodeSurface = req.resolve("@hull-lang/engine/parts/water/surface.hull");
      expect(nodeSlab.endsWith(".hull")).toBe(true);
      expect(nodeSlab.endsWith(".hull.ts")).toBe(false);
      expect(nodeSurface.endsWith(".hull")).toBe(true);
      expect(nodeSurface.endsWith(".hull.ts")).toBe(false);
      expect(realpathSync(nodeSlab)).toBe(expectedSlab);
      expect(realpathSync(nodeSurface)).toBe(expectedSurface);

      // Verify shipped .d.ts files contain zero relative .hull? imports and pass tsc --noEmit (skipLibCheck: false)
      for (const rel of [
        "dist/types/core/host/runtime.d.ts",
        "dist/types/core/host/slab_codec.d.ts",
        "dist/types/core/host/slab_tune.d.ts",
        "dist/types/core/host/fact_graph.d.ts",
        "dist/types/core/host/fact_graph_codec.d.ts",
        "dist/types/core/host/bench.d.ts",
        "dist/types/core/host/bench_wgsl.d.ts",
        "dist/types/parts/atmosphere/sky.d.ts",
        "dist/types/parts/water/ocean.d.ts",
        "dist/types/parts/particles/pool.d.ts",
        "dist/types/parts/particles/pool_tune.d.ts",
        "dist/types/parts/particles/render.d.ts",
        "dist/types/parts/nn/online_adapt.d.ts",
        "dist/types/parts/nn/ortho_cell.d.ts",
        "dist/types/parts/pbr/ntc_codec.d.ts",
        "dist/types/parts/pbr/ntc.d.ts",
        "dist/types/parts/pbr/material_bank.d.ts",
        "dist/types/parts/pbr/pass.d.ts",
        "dist/types/parts/lighting/lights.d.ts",
        "dist/types/parts/lighting/shadow_math.d.ts",
        "dist/types/parts/lighting/shadow.d.ts",
        "dist/types/parts/lighting/lit_pbr.d.ts",
        "dist/types/parts/sprites/anim.d.ts",
        "dist/types/parts/sprites/sprites.d.ts",
        "dist/types/parts/audio/bank.d.ts",
        "dist/types/parts/ui/font.d.ts",
        "dist/types/parts/ui/hud.d.ts",
        "dist/types/parts/post/post.d.ts",
      ]) {
        expect(readFileSync(resolve(ROOT, rel), "utf8")).not.toContain(".hull?");
      }
      symlinkSync(resolve(ROOT, "node_modules/@hull-lang/sdk"), join(tmpDir, "node_modules", "@hull-lang", "sdk"), "dir");
      symlinkSync(resolve(ROOT, "node_modules/@webgpu"), join(tmpDir, "node_modules", "@webgpu"), "dir");
      mkdirSync(join(tmpDir, "src"), { recursive: true });
      writeFileSync(
        join(tmpDir, "src", "consumer.ts"),
        [
          'import { createSlabRuntime, SlabRuntime } from "@hull-lang/engine/core/host/runtime";',
          'import { createSkyPass, skyShader } from "@hull-lang/engine/parts/atmosphere/sky";',
          'import { createOceanPass, readWaveParamsFromSlab } from "@hull-lang/engine/parts/water/ocean";',
          'import { createGpuParticlePool, createTunedGpuParticlePool, STEP_PARTICLES_TUNE_SPACE } from "@hull-lang/engine/parts/particles/pool";',
          'import { createParticleRenderPass } from "@hull-lang/engine/parts/particles/render";',
          'import { createPbrMaterialBank } from "@hull-lang/engine/parts/pbr/material_bank";',
          'import { createPbrMeshPass } from "@hull-lang/engine/parts/pbr/pass";',
          'import { encodeNtcMaterial, decodeNtcMaterial } from "@hull-lang/engine/parts/pbr/ntc";',
          'import { createLightBank } from "@hull-lang/engine/parts/lighting/lights";',
          'import { createShadowPass, computeTexelSnappedLightViewProj } from "@hull-lang/engine/parts/lighting/shadow";',
          'import { createLitPbrMeshPass } from "@hull-lang/engine/parts/lighting/lit_pbr";',
          'import { createSpritePass } from "@hull-lang/engine/parts/sprites/sprites";',
          'import { buildTilemapSprites, stepSpriteAnim } from "@hull-lang/engine/parts/sprites/anim";',
          'import { createSpatialAudioBank } from "@hull-lang/engine/parts/audio/bank";',
          'import { createHudPass } from "@hull-lang/engine/parts/ui/hud";',
          'import { createPostPass } from "@hull-lang/engine/parts/post/post";',
          'import { cameraRigFromSlab } from "@hull-lang/engine/core/render/camera";',
          "export const refs = [createSlabRuntime, SlabRuntime, createSkyPass, skyShader, createOceanPass, readWaveParamsFromSlab, createGpuParticlePool, createTunedGpuParticlePool, STEP_PARTICLES_TUNE_SPACE, createParticleRenderPass, createPbrMaterialBank, createPbrMeshPass, encodeNtcMaterial, decodeNtcMaterial, createLightBank, createShadowPass, computeTexelSnappedLightViewProj, createLitPbrMeshPass, createSpritePass, buildTilemapSprites, stepSpriteAnim, createSpatialAudioBank, createHudPass, createPostPass, cameraRigFromSlab];",
        ].join("\n"),
        "utf8",
      );
      writeFileSync(
        join(tmpDir, "tsconfig.json"),
        JSON.stringify({
          compilerOptions: {
            target: "ES2022",
            module: "ESNext",
            moduleResolution: "bundler",
            strict: true,
            noEmit: true,
            skipLibCheck: false,
            types: ["@webgpu/types"],
          },
          include: ["src/consumer.ts"],
        }),
        "utf8",
      );
      const tscProc = Bun.spawnSync([TSC_BIN, "-p", join(tmpDir, "tsconfig.json")], {
        cwd: tmpDir,
        env: HULL_ENV,
        stdout: "pipe",
        stderr: "pipe",
      });
      expect(tscProc.exitCode).toBe(0);

      // Verify README Quickstart .config.hull + use "@hull-lang/engine/core/slab.hull" passes hull check
      writeFileSync(
        join(tmpDir, ".config.hull"),
        [
          "config {",
          "  strict: true",
          "  packages {",
          '    "@hull-lang/engine": "./node_modules/@hull-lang/engine"',
          "  }",
          "  layers {",
          '    layer my_game { dir: "src", allow: ["self", "@hull-lang/engine"] }',
          "  }",
          "}",
        ].join("\n"),
        "utf8",
      );
      writeFileSync(
        join(tmpDir, "src", "game.hull"),
        'use "@hull-lang/engine/core/slab.hull"\nuse "@hull-lang/engine/core/physics.hull"\npub action reset_game(s: u32) {\n  core_reset_slab(s, 0.016666668)\n}\n',
        "utf8",
      );
      const hullProc = Bun.spawnSync([HULL_BIN, "check", "src/game.hull"], {
        cwd: tmpDir,
        env: HULL_ENV,
        stdout: "pipe",
        stderr: "pipe",
      });
      expect(hullProc.exitCode).toBe(0);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe("Fail-closed layer isolation negative controls", () => {
  test("core/ -> parts/ .hull import is rejected by hull check with E_LAYER_IMPORT", () => {
    const rel = "core/__neg_layer_import_test.hull";
    const src = 'use "../parts/water/surface.hull"\nhull NegBox[1] { v: f32 }\n';
    const res = withTempFile(rel, src, () => runCmd([HULL_BIN, "check", "--json", rel]));
    expect(res.exitCode).not.toBe(0);
    expect(`${res.stdout}\n${res.stderr}`).toContain("E_LAYER_IMPORT");
  });

  test("core/ -> parts/ .ts import is rejected by tsc -b core/tsconfig.json --force", () => {
    const rel = "core/__neg_layer_import_test.ts";
    const src = 'import { MLP_INPUT_DIM } from "../parts/nn/weights.ts";\nexport const n = MLP_INPUT_DIM;\n';
    const res = withTempFile(rel, src, () => runCmd([TSC_BIN, "-b", "core/tsconfig.json", "--force"]));
    expect(res.exitCode).not.toBe(0);
    expect(`${res.stdout}\n${res.stderr}`).toMatch(/TS6059|TS6307|error TS/);
  });

  test("tests/fixtures/arena/ -> parts/ .hull import is rejected by hull check with E_LAYER_IMPORT", () => {
    const rel = "tests/fixtures/arena/_neg_parts.hull";
    const src = 'use "../../../parts/water/surface.hull"\nhull NegArena[1] { v: f32 }\n';
    const res = withTempFile(rel, src, () => runCmd([HULL_BIN, "check", "--json", rel]));
    expect(res.exitCode).not.toBe(0);
    expect(`${res.stdout}\n${res.stderr}`).toContain("E_LAYER_IMPORT");
  });

  test("tests/fixtures/arena/ -> parts/ .ts import is rejected by tsc -b tests/fixtures/arena/tsconfig.json --force", () => {
    const rel = "tests/fixtures/arena/__neg_layer_import_test.ts";
    const src = 'import { MLP_INPUT_DIM } from "../../../parts/nn/weights.ts";\nexport const n = MLP_INPUT_DIM;\n';
    const res = withTempFile(rel, src, () =>
      runCmd([TSC_BIN, "-b", "tests/fixtures/arena/tsconfig.json", "--force"]),
    );
    expect(res.exitCode).not.toBe(0);
    expect(`${res.stdout}\n${res.stderr}`).toMatch(/TS6059|TS6307|error TS/);
  });
});
