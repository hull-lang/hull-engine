// Deterministic Wasm + rollback/reset-leak tests for `core/spatial.hull` and `parts/character/controller.hull`.

import { describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { resolveHullBin } from "@hull-lang/vite";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN = process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));

function makeEnv(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined) out[k] = v;
  }
  out["HULL_BIN"] = HULL_BIN;
  return out;
}
const ENV = makeEnv();

function runHull(cwd: string, args: string[]): { exitCode: number; stdout: string; stderr: string } {
  const proc = Bun.spawnSync([HULL_BIN, ...args], { cwd, env: ENV, stdout: "pipe", stderr: "pipe" });
  return { exitCode: proc.exitCode ?? -1, stdout: proc.stdout.toString(), stderr: proc.stderr.toString() };
}

function setupHarnessDir(hullSource: string): { dir: string; cleanup: () => void } {
  const dir = mkdtempSync(join(tmpdir(), "hull-v070-sim-"));
  mkdirSync(join(dir, "node_modules", "@hull-lang"), { recursive: true });
  mkdirSync(join(dir, "src"), { recursive: true });
  symlinkSync(ROOT, join(dir, "node_modules", "@hull-lang", "engine"), "dir");
  writeFileSync(
    join(dir, ".config.hull"),
    [
      "config {",
      "  strict: true",
      '  packages { "@hull-lang/engine": "./node_modules/@hull-lang/engine" }',
      '  layers { layer sim { dir: "src", allow: ["self", "@hull-lang/engine"] } }',
      "}",
    ].join("\n"),
    "utf8",
  );
  writeFileSync(join(dir, "src", "harness.hull"), hullSource, "utf8");
  return { dir, cleanup: () => rmSync(dir, { recursive: true, force: true }) };
}

interface SpatialHarnessProgram {
  tables: {
    SpatialGridCfg: { entry_count: Uint32Array; max_radius: Float32Array };
    SpatialHits: { len: number; entity_id: Int32Array; dist_sq: Float32Array };
  };
  actions: {
    reset_grid(cell: f32, is3d: u32): void;
    add_entity(id: i32, x: f32, y: f32, z: f32, r: f32): void;
    query_point(x: f32, y: f32, z: f32, r: f32): void;
    step_tick(): void;
  };
}
type f32 = number;
type u32 = number;
type i32 = number;

interface CharHarnessProgram {
  tables: {
    CharParams: { is_2d: Uint32Array; step_height: Float32Array; max_slope_cos: Float32Array; jump_buffer: Float32Array; coyote_time: Float32Array };
    CharState: {
      px: Float32Array; py: Float32Array; pz: Float32Array;
      vx: Float32Array; vy: Float32Array; vz: Float32Array;
      grounded: Uint32Array; coyote_timer: Float32Array;
    };
  };
  actions: {
    reset_scene(mode2d: u32): void;
    add_box(x: f32, y: f32, z: f32, hx: f32, hy: f32, hz: f32): void;
    add_trigger(x: f32, y: f32, z: f32, hx: f32, hy: f32, hz: f32): void;
    spawn_player(x: f32, y: f32, z: f32): void;
    step_player(mx: f32, mz: f32, jump: u32, dt: f32): void;
    step_tick(): void;
  };
}

describe("core/spatial.hull deterministic spatial hash grid", () => {
  const SPATIAL_SRC = `
use "@hull-lang/engine/core/spatial.hull"

hull SimTick[1] { t: u32 }

pub action reset_grid(cell: f32, is3d: u32) {
  SimTick.len = u32(1)
  SimTick.t[0] = u32(0)
  spatial_init(cell, is3d)
}

pub action reset_default() {
  SimTick.len = u32(1)
  SimTick.t[0] = u32(0)
  spatial_init(2.0, u32(0))
}

pub action add_entity(id: i32, x: f32, y: f32, z: f32, r: f32) {
  let _ok = spatial_insert(id, x, y, z, r)
}

pub action query_point(x: f32, y: f32, z: f32, r: f32) {
  let _n = spatial_query_radius(x, y, z, r)
}

pub action step_tick() {
  SimTick.t[0] = SimTick.t[0] + u32(1)
  spatial_clear()
  let ft = f32(SimTick.t[0]) * 0.25
  let _a = spatial_insert(10, ft, 0.0, 0.0, 0.5)
  let _b = spatial_insert(20, ft + 1.2, 0.0, 0.0, 0.5)
  let _c = spatial_insert(30, 50.0, 0.0, 50.0, 0.5)
  let _q = spatial_query_radius(ft, 0.0, 0.0, 1.0)
}
`;

  test("2D XZ & 3D XYZ insert/query recall, exact distance filtering, and rollback/reset-leak checks", async () => {
    const h = setupHarnessDir(SPATIAL_SRC);
    try {
      const build = runHull(h.dir, ["build", "src/harness.hull", "--target=wasm", "--format=esm", "--out=out"]);
      expect(build.exitCode).toBe(0);

      const mod: { createProgram(): SpatialHarnessProgram } = await import(pathToFileURL(join(h.dir, "out/program.js")).href);
      const prog = mod.createProgram();

      // 2D XZ mode ignores Y separation
      prog.actions.reset_grid(2.0, 0);
      prog.actions.add_entity(1, 0, 0, 0, 0.5);
      prog.actions.add_entity(2, 1.5, 99.0, 0, 0.5); // same XZ range, far Y -> hit in 2D
      prog.actions.add_entity(3, 10.0, 0, 10.0, 0.5); // far XZ -> miss
      expect(prog.tables.SpatialGridCfg.entry_count[0]).toBe(3);

      prog.actions.query_point(0, 0, 0, 1.2);
      const hits2d: number[] = [];
      for (let i = 0; i < prog.tables.SpatialHits.len; i++) hits2d.push(prog.tables.SpatialHits.entity_id[i] ?? -1);
      expect(hits2d.sort((a, b) => a - b)).toEqual([1, 2]);

      // 3D XYZ mode respects Y separation
      prog.actions.reset_grid(2.0, 1);
      prog.actions.add_entity(1, 0, 0, 0, 0.5);
      prog.actions.add_entity(2, 1.5, 99.0, 0, 0.5);
      prog.actions.add_entity(4, 0, 1.4, 0, 0.5);
      prog.actions.query_point(0, 0, 0, 1.2);
      const hits3d: number[] = [];
      for (let i = 0; i < prog.tables.SpatialHits.len; i++) hits3d.push(prog.tables.SpatialHits.entity_id[i] ?? -1);
      expect(hits3d.sort((a, b) => a - b)).toEqual([1, 4]);

      // Large-radius / huge-outlier linear fallback never drops hits
      prog.actions.reset_grid(1.0, 0);
      prog.actions.add_entity(1, 0, 0, 0, 0);
      prog.actions.add_entity(2, 500, 0, 0, 100);
      prog.actions.add_entity(3, -30, 0, 0, 0.5);
      prog.actions.add_entity(4, 30, 0, 0, 0.5);
      prog.actions.query_point(0, 0, 0, 1.0);
      expect(prog.tables.SpatialHits.len).toBe(1);
      expect(prog.tables.SpatialHits.entity_id[0]).toBe(1);
      prog.actions.query_point(0, 0, 0, 64.0);
      const wide: number[] = [];
      for (let i = 0; i < prog.tables.SpatialHits.len; i++) wide.push(prog.tables.SpatialHits.entity_id[i] ?? -1);
      expect(wide.sort((a, b) => a - b)).toEqual([1, 3, 4]);

      // Rollback & reset-leak determinism check via `hull run`
      const rb = runHull(h.dir, [
        "run", "src/harness.hull",
        "--rollback-check=reset_default:step_tick:24:6",
        "--reset-leak-check=reset_default:step_tick",
      ]);
      expect(rb.exitCode).toBe(0);
    } finally {
      h.cleanup();
    }
  });
});

describe("parts/character/controller.hull deterministic kinematic character controller", () => {
  const CHAR_SRC = `
use "@hull-lang/engine/core/slab.hull"
use "@hull-lang/engine/core/physics.hull"
use "@hull-lang/engine/parts/character/controller.hull"

fn add_box_impl(x: f32, y: f32, z: f32, hx: f32, hy: f32, hz: f32) {
  let idx = i32(Colliders.len)
  if idx >= i32(Colliders.cap) {
    return
  }
  Colliders.pos_x[idx] = x
  Colliders.pos_y[idx] = y
  Colliders.pos_z[idx] = z
  Colliders.half_x[idx] = hx
  Colliders.half_y[idx] = hy
  Colliders.half_z[idx] = hz
  Colliders.yaw[idx] = 0.0
  Colliders.radius[idx] = 0.0
  Colliders.layer[idx] = u32(2)
  Colliders.mask[idx] = u32(3)
  Colliders.prop_flags[idx] = u32(1)
  Colliders.owner_idx[idx] = idx
  Colliders.len = u32(idx + 1)
}

pub action reset_scene(mode2d: u32) {
  core_reset_slab(42, 0.016666668)
  init_char_params_defaults()
  CharParams.is_2d[0] = mode2d
  reset_char_states()
}

pub action reset_default() {
  core_reset_slab(42, 0.016666668)
  init_char_params_defaults()
  reset_char_states()
  add_box_impl(0.0, -0.5, 0.0, 20.0, 0.5, 20.0)
  let _ok = init_char_state(u32(0), 0.0, 1.5, 0.0)
}

pub action add_box(x: f32, y: f32, z: f32, hx: f32, hy: f32, hz: f32) {
  add_box_impl(x, y, z, hx, hy, hz)
}

pub action add_trigger(x: f32, y: f32, z: f32, hx: f32, hy: f32, hz: f32) {
  let idx = i32(Colliders.len)
  if idx >= i32(Colliders.cap) {
    return
  }
  add_box_impl(x, y, z, hx, hy, hz)
  Colliders.prop_flags[idx] = u32(0)
}

pub action spawn_player(x: f32, y: f32, z: f32) {
  let _ok = init_char_state(u32(0), x, y, z)
}

pub action step_player(mx: f32, mz: f32, jump: u32, dt: f32) {
  step_character_controller(u32(0), mx, mz, jump, dt)
}

pub action step_tick() {
  let jump = select(u32(0), u32(1), Clock.tick[0] == u32(15))
  step_character_controller(u32(0), 1.0, 0.25, jump, 0.016666668)
  Clock.tick[0] = Clock.tick[0] + u32(1)
}
`;

  test("floor grounding, coyote jump, jump buffer, wall move-and-slide, curb step-up, 2D Z-lock, and rollback", async () => {
    const h = setupHarnessDir(CHAR_SRC);
    try {
      const build = runHull(h.dir, ["build", "src/harness.hull", "--target=wasm", "--format=esm", "--out=out"]);
      expect(build.exitCode).toBe(0);

      const mod: { createProgram(): CharHarnessProgram } = await import(pathToFileURL(join(h.dir, "out/program.js")).href);
      const prog = mod.createProgram();
      const dt = 1 / 60;

      // 1. Floor landing + grounded + jump buffer landing
      prog.actions.reset_scene(0);
      prog.actions.add_box(0, -0.5, 0, 20, 0.5, 20); // floor top at y = 0
      prog.actions.spawn_player(0, 1.5, 0);
      for (let i = 0; i < 40; i++) prog.actions.step_player(0, 0, 0, dt);
      expect(prog.tables.CharState.grounded[0]).toBe(1);
      expect(prog.tables.CharState.py[0]).toBeGreaterThan(0.85);
      expect(prog.tables.CharState.py[0]).toBeLessThan(1.0);

      // Jump buffer: spawn slightly above ground, press jump mid-air, verify jump fires on landing
      prog.actions.spawn_player(0, 1.05, 0);
      prog.actions.step_player(0, 0, 1, dt); // mid-air press buffered
      for (let i = 0; i < 6; i++) prog.actions.step_player(0, 0, 0, dt);
      expect(prog.tables.CharState.vy[0]).toBeGreaterThan(5.0);

      // 2. Coyote time: walk off ledge at x = 2.0, jump 3 ticks after leaving floor
      prog.actions.reset_scene(0);
      prog.actions.add_box(0, -0.5, 0, 2.0, 0.5, 4.0); // ends at x = 2.0
      prog.actions.spawn_player(1.85, 0.91, 0);
      for (let i = 0; i < 4; i++) prog.actions.step_player(0, 0, 0, dt);
      expect(prog.tables.CharState.grounded[0]).toBe(1);
      // Walk right off the ledge until ungrounded
      let airTicks = 0;
      for (let i = 0; i < 20 && airTicks < 2; i++) {
        prog.actions.step_player(1, 0, 0, dt);
        if (prog.tables.CharState.grounded[0] === 0) airTicks++;
      }
      expect(prog.tables.CharState.grounded[0]).toBe(0);
      expect(prog.tables.CharState.coyote_timer[0]).toBeGreaterThan(0);
      prog.actions.step_player(1, 0, 1, dt); // coyote jump!
      expect(prog.tables.CharState.vy[0]).toBeGreaterThan(7.0);

      // 3. Wall move-and-slide + tall wall blocks vs low 0.22m curb step-up
      prog.actions.reset_scene(0);
      prog.actions.add_box(0, -0.5, 0, 20, 0.5, 20); // floor y=0
      prog.actions.add_box(3.5, 0.11, 0, 1.5, 0.11, 2.0); // low curb x=2.0..5.0, top y=0.22 (<= step_height 0.35)
      prog.actions.add_box(5.5, 1.0, 0, 0.5, 1.0, 10.0); // tall wall at x=5.0..6.0 (top y=2.0)
      prog.actions.spawn_player(1.0, 0.91, 0);
      for (let i = 0; i < 3; i++) prog.actions.step_player(0, 0, 0, dt);
      // Walk +X across curb and into tall wall diagonally (+X, +Z)
      for (let i = 0; i < 55; i++) prog.actions.step_player(1, 0, 0, dt);
      expect(prog.tables.CharState.px[0]).toBeGreaterThan(2.2); // stepped onto curb
      expect(prog.tables.CharState.py[0]).toBeGreaterThan(1.08); // elevated by ~0.22m
      // Continue walking diagonally into tall wall at x=5.0: X clamped < 4.65, Z slides freely!
      const zBefore = prog.tables.CharState.pz[0] ?? 0;
      for (let i = 0; i < 60; i++) prog.actions.step_player(1, 1, 0, dt);
      expect(prog.tables.CharState.px[0]).toBeLessThan(4.65);
      expect((prog.tables.CharState.pz[0] ?? 0) - zBefore).toBeGreaterThan(1.5);

      // 4. 2D mode locks Z even with nonzero move_z
      prog.actions.reset_scene(1);
      prog.actions.add_box(0, -0.5, 0, 20, 0.5, 20);
      prog.actions.spawn_player(0, 0.91, 3.5);
      for (let i = 0; i < 20; i++) prog.actions.step_player(1, 1, 0, dt);
      expect(prog.tables.CharState.pz[0]).toBeCloseTo(3.5, 5);
      expect(prog.tables.CharState.px[0]).toBeGreaterThan(0.5);

      // 5. Regression checks: 30 Hz thin-floor drop (no tunnel), non-solid trigger never grounds, jump_buffer=0 works
      prog.actions.reset_scene(0);
      prog.actions.add_box(0, -0.05, 0, 20, 0.05, 20); // thin 0.1m floor top at y=0
      prog.actions.spawn_player(0, 24.0, 0);
      for (let i = 0; i < 120; i++) prog.actions.step_player(0, 0, 0, 1 / 30);
      expect(prog.tables.CharState.py[0]).toBeGreaterThan(0.8);
      expect(prog.tables.CharState.grounded[0]).toBe(1);

      // Zero jump_buffer & coyote_time still allow grounded jump
      prog.tables.CharParams.jump_buffer[0] = 0;
      prog.tables.CharParams.coyote_time[0] = 0;
      prog.actions.step_player(0, 0, 1, dt);
      expect(prog.tables.CharState.vy[0]).toBeGreaterThan(7.0);

      // Non-solid trigger (prop_flags=0) never grounds or grants jump
      prog.actions.reset_scene(0);
      prog.actions.add_trigger(0, -0.5, 0, 20, 0.5, 20);
      prog.actions.spawn_player(0, 0.92, 0);
      prog.actions.step_player(0, 0, 0, dt);
      expect(prog.tables.CharState.grounded[0]).toBe(0);
      prog.actions.step_player(0, 0, 1, dt);
      expect(prog.tables.CharState.vy[0]).toBeLessThan(0);

      // 6. Rollback & reset-leak check via `hull run`
      const rb = runHull(h.dir, [
        "run", "src/harness.hull",
        "--rollback-check=reset_default:step_tick:30:6",
        "--reset-leak-check=reset_default:step_tick",
      ]);
      expect(rb.exitCode).toBe(0);
    } finally {
      h.cleanup();
    }
  });
});
