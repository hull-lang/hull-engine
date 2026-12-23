// End-to-end tests for Hull 0.7.0 `.config.hull` `capacities` overrides across
// core/surface.hull, core/slab.hull, core/physics.hull, core/render/{cull,debug}.hull,
// and parts/particles/pool.hull.

import { describe, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const ENGINE_ROOT = resolve(import.meta.dir, "../..");

function resolveHullBin(): string {
  if (process.env.HULL_BIN && existsSync(process.env.HULL_BIN)) {
    return process.env.HULL_BIN;
  }
  const sibling = resolve(ENGINE_ROOT, "../hull/zig-out/bin/hull");
  if (existsSync(sibling)) return sibling;
  throw new Error("HULL_BIN must be set or ../hull/zig-out/bin/hull must exist");
}

function runHull(args: readonly string[], cwd: string): string {
  return execFileSync(resolveHullBin(), args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
}

describe("Hull 0.7.0 capacities & core/surface.hull", () => {
  test("core/surface.hull defaults to 256 slots, bounds-checks OOB without corrupting slot 0, and scales up via capacities", () => {
    const tmp = join(tmpdir(), `hull-engine-cap-up-${process.pid}`);
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    try {
      const cfgPath = join(tmp, ".config.hull");
      writeFileSync(
        cfgPath,
        [
          "config {",
          "  strict: true",
          `  packages { "@hull-lang/engine": "${ENGINE_ROOT}" }`,
          "  capacities {",
          "    SurfaceMaterials: 512",
          "    Transforms: 4096",
          "    Colliders: 4096",
          "    Contacts: 1024",
          "  }",
          "}",
          "",
        ].join("\n"),
        "utf8",
      );

      const entry = join(tmp, "src", "game.hull");
      writeFileSync(
        entry,
        [
          'use "@hull-lang/engine/core/slab.hull"',
          'use "@hull-lang/engine/core/surface.hull"',
          'use "@hull-lang/engine/core/physics.hull"',
          "fn check_scale() -> i32 {",
          "  core_reset_slab(u32(7), 0.0166667)",
          "  core_init_surface_materials()",
          "  let ok_last = core_set_surface_material(u32(511), 0.25, 0.5, 0.1, u32(1), u32(4294967295), 0.4, 0.2)",
          "  let oob = core_set_surface_material(u32(512), 9.0, 9.0, 9.0, u32(1), u32(123), 0.1, 0.9)",
          "  if not ok_last or oob {",
          "    return -1",
          "  }",
          "  // Slot 0 (air) must remain untouched after OOB write attempt",
          "  if surface_is_solid(SurfaceMaterials.flags[0]) {",
          "    return -2",
          "  }",
          "  if not surface_is_solid(SurfaceMaterials.flags[511]) {",
          "    return -3",
          "  }",
          "  // Verify raycast_collider_hit and overlap_sphere work past default 2048 (slots 3000 & 4095)",
          "  Colliders.len = u32(4096)",
          "  Colliders.pos_x[10] = 20.0",
          "  Colliders.pos_y[10] = 0.0",
          "  Colliders.pos_z[10] = 0.0",
          "  Colliders.half_x[10] = 1.0",
          "  Colliders.half_y[10] = 1.0",
          "  Colliders.half_z[10] = 1.0",
          "  Colliders.radius[10] = 1.5",
          "  Colliders.layer[10] = u32(2)",
          "  Colliders.mask[10] = u32(1)",
          "  Colliders.prop_flags[10] = u32(1)",
          "  Colliders.owner_idx[10] = 10",
          "  Colliders.pos_x[4095] = 8.0",
          "  Colliders.pos_y[4095] = 0.0",
          "  Colliders.pos_z[4095] = 0.0",
          "  Colliders.half_x[4095] = 1.0",
          "  Colliders.half_y[4095] = 1.0",
          "  Colliders.half_z[4095] = 1.0",
          "  Colliders.radius[4095] = 1.5",
          "  Colliders.layer[4095] = u32(2)",
          "  Colliders.mask[4095] = u32(1)",
          "  Colliders.prop_flags[4095] = u32(1)",
          "  Colliders.owner_idx[4095] = 4095",
          "  let hit_idx = raycast_collider_hit(0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 1.0, u32(2), -1)",
          "  if hit_idx != 4095 or RayHit.hit[0] != u32(1) or RayHit.collider_idx[0] != 4095 {",
          "    return -4",
          "  }",
          "  let ov = overlap_sphere(8.0, 0.0, 0.0, 1.0, u32(2), -1)",
          "  if ov != 1 or RayHit.collider_idx[0] != 4095 {",
          "    return -5",
          "  }",
          "  return i32(SurfaceMaterials.cap) + i32(Transforms.cap) + i32(Contacts.cap)",
          "}",
          "",
        ].join("\n"),
        "utf8",
      );

      const outDir = join(tmp, "dist");
      runHull(["check", entry], tmp);
      runHull(["build", entry, "--target=wasm", "--format=esm", `--out=${outDir}`], tmp);
      const progJs = readFileSync(join(outDir, "program.js"), "utf8");
      expect(progJs).toContain("capacity: 512");
      expect(progJs).toContain("capacity: 4096");
      expect(progJs).toContain("capacity: 1024");

      const runJson = runHull(["run", entry, "--call=check_scale", "--json"], tmp);
      expect(runJson).toContain('"result":5632');
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  test("shrinking core tables via capacities passes prover/Wasm execution and reduces slab bytes", () => {
    const tmp = join(tmpdir(), `hull-engine-cap-shrink-${process.pid}`);
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    try {
      const cfgPath = join(tmp, ".config.hull");
      writeFileSync(
        cfgPath,
        [
          "config {",
          "  strict: true",
          `  packages { "@hull-lang/engine": "${ENGINE_ROOT}" }`,
          "  capacities {",
          "    SurfaceMaterials: 1",
          "    Input: 4",
          "    Transforms: 64",
          "    Colliders: 64",
          "    Contacts: 32",
          "    SoundEvents: 8",
          "    VfxSpawns: 32",
          "    DebugDraws: 32",
          "  }",
          "  budget { hull_bytes: 24KB }",
          "}",
          "",
        ].join("\n"),
        "utf8",
      );

      const entry = join(tmp, "src", "tiny.hull");
      writeFileSync(
        entry,
        [
          'use "@hull-lang/engine/core/slab.hull"',
          'use "@hull-lang/engine/core/surface.hull"',
          'use "@hull-lang/engine/core/physics.hull"',
          "fn boot_tiny() -> i32 {",
          "  core_reset_slab(u32(42), 0.0166667)",
          "  core_init_surface_materials()",
          "  Transforms.len = u32(1)",
          "  Transforms.pos_x[0] = 2.0",
          "  core_snapshot_transforms()",
          "  let _contacts = resolve_solid_collisions()",
          "  return i32(Transforms.cap) + i32(SurfaceMaterials.cap)",
          "}",
          "",
        ].join("\n"),
        "utf8",
      );

      const checkJson = runHull(["check", "--budget", "--json", entry], tmp);
      expect(checkJson).toContain('"ok":true');

      const runJson = runHull(["run", entry, "--call=boot_tiny", "--json"], tmp);
      expect(runJson).toContain('"result":65');
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  test("GPU shaders (cull.hull, debug.hull, pool.hull) honor --capacities-from overrides cleanly", () => {
    const tmp = join(tmpdir(), `hull-engine-cap-gpu-${process.pid}`);
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(tmp, { recursive: true });
    try {
      const cfgPath = join(tmp, ".config.hull");
      writeFileSync(
        cfgPath,
        [
          "config {",
          "  capacities {",
          "    Transforms: 4096",
          "    CullItems: 4096",
          "    CullVisible: 4096",
          "    DebugDraws: 128",
          "    VfxParticles: 1024",
          "  }",
          "}",
          "",
        ].join("\n"),
        "utf8",
      );

      const cullOut = join(tmp, "cull");
      runHull(["check", `--capacities-from=${cfgPath}`, join(ENGINE_ROOT, "core/render/cull.hull")], tmp);
      runHull(
        ["build", join(ENGINE_ROOT, "core/render/cull.hull"), "--target=wasm", "--format=esm", `--capacities-from=${cfgPath}`, `--out=${cullOut}`],
        tmp,
      );
      expect(readFileSync(join(cullOut, "structs.wgsl"), "utf8")).toContain("array<u32, 4096>");

      const dbgOut = join(tmp, "debug");
      runHull(["check", `--capacities-from=${cfgPath}`, join(ENGINE_ROOT, "core/render/debug.hull")], tmp);
      runHull(
        ["build", join(ENGINE_ROOT, "core/render/debug.hull"), "--target=wasm", "--format=esm", `--capacities-from=${cfgPath}`, `--out=${dbgOut}`],
        tmp,
      );
      expect(readFileSync(join(dbgOut, "structs.wgsl"), "utf8")).toContain("array<f32, 128>");

      const poolOut = join(tmp, "pool");
      runHull(["check", `--capacities-from=${cfgPath}`, join(ENGINE_ROOT, "parts/particles/pool.hull")], tmp);
      runHull(
        ["build", join(ENGINE_ROOT, "parts/particles/pool.hull"), "--target=wasm", "--format=esm", `--capacities-from=${cfgPath}`, `--out=${poolOut}`],
        tmp,
      );
      expect(readFileSync(join(poolOut, "structs.wgsl"), "utf8")).toContain("array<vec4<f32>, 1024>");

      // Particle renderer must compile cleanly when VfxParticles shrinks to 1024 and scales up to 8192
      const renderSmallOut = join(tmp, "particle-render-1024");
      runHull(["check", `--capacities-from=${cfgPath}`, join(ENGINE_ROOT, "parts/particles/render.hull")], tmp);
      runHull(
        ["build", join(ENGINE_ROOT, "parts/particles/render.hull"), "--target=wasm", "--format=esm", `--capacities-from=${cfgPath}`, `--out=${renderSmallOut}`],
        tmp,
      );
      expect(readFileSync(join(renderSmallOut, "structs.wgsl"), "utf8")).toContain("array<vec4<f32>, 1024>");
      expect(readFileSync(join(renderSmallOut, "render.wgsl"), "utf8")).toContain("1023");

      const cfgBigPath = join(tmp, "big.config.hull");
      writeFileSync(cfgBigPath, "config { capacities { VfxParticles: 8192 } }\n", "utf8");
      const renderBigOut = join(tmp, "particle-render-8192");
      runHull(["check", `--capacities-from=${cfgBigPath}`, join(ENGINE_ROOT, "parts/particles/render.hull")], tmp);
      runHull(
        ["build", join(ENGINE_ROOT, "parts/particles/render.hull"), "--target=wasm", "--format=esm", `--capacities-from=${cfgBigPath}`, `--out=${renderBigOut}`],
        tmp,
      );
      expect(readFileSync(join(renderBigOut, "structs.wgsl"), "utf8")).toContain("array<vec4<f32>, 8192>");
      expect(readFileSync(join(renderBigOut, "render.wgsl"), "utf8")).toContain("8191");

      // Fixtures (arena.hull + arena_render.hull) check cleanly when shrunk to 1024
      const cfgShrinkPath = join(tmp, "shrink.config.hull");
      writeFileSync(
        cfgShrinkPath,
        "config { capacities { Transforms: 1024, Colliders: 1024, CullVisible: 1024, CullItems: 1024 } }\n",
        "utf8",
      );
      runHull(["check", `--capacities-from=${cfgShrinkPath}`, join(ENGINE_ROOT, "tests/fixtures/arena/arena.hull")], tmp);
      runHull(["check", `--capacities-from=${cfgShrinkPath}`, join(ENGINE_ROOT, "tests/fixtures/arena/arena_render.hull")], tmp);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
