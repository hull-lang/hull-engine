// Unit & regression tests for level loaders (JSON, LDtk, GLB nodes, slab hydration),
// scene primitives (palettes, Hull-verified SceneEnvironment, SceneManager, readability),
// and Hull 0.8.0 zero-warning verification on core/render/cull.hull & core/scene/uniforms.hull.

import { describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { resolveHullBin } from "@hull-lang/vite";
import { extractLevelFromGlbNodes } from "../../core/level/glb_level.ts";
import { hydrateLevelToSlab, parseLdtkLevel, parseLevelJson } from "../../core/level/json_loader.ts";
import type { SlabSurfaceMaterialsLike } from "../../core/level/types.ts";
import {
  createSceneEnvironment,
  SCENE_UNIFORM_OFFSETS,
  SCENE_UNIFORMS_BYTES,
  SCENE_UNIFORMS_FLOATS,
  writeSceneUniforms,
} from "../../core/scene/environment.ts";
import { SceneManager } from "../../core/scene/manager.ts";
import { createSceneLightingRig, SCENE_PALETTES, type ScenePaletteName } from "../../core/scene/palette.ts";
import { measureFrameReadability } from "../../core/scene/readability.ts";
import * as arenaMod from "../../dist/fixture-arena/program.js";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN = process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));

function makeSurfaceTable(cap: number): SlabSurfaceMaterialsLike {
  return {
    cap, len: 0,
    friction: new Float32Array(cap), restitution: new Float32Array(cap),
    drag: new Float32Array(cap), flags: new Uint32Array(cap),
    color_u32: new Uint32Array(cap), roughness: new Float32Array(cap), metallic: new Float32Array(cap),
  };
}

function makeSolidRgba(w: number, h: number, r: number, g: number, b: number, a = 255): Uint8Array {
  const buf = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    buf[i * 4] = r; buf[i * 4 + 1] = g; buf[i * 4 + 2] = b; buf[i * 4 + 3] = a;
  }
  return buf;
}

describe("Hull 0.8.0 zero-warning & SceneUniforms compiler parity", () => {
  test("cull.hull & uniforms.hull pass hull check with 0 diagnostics and SceneUniforms offsets match WGSL", () => {
    for (const file of ["core/render/cull.hull", "core/scene/uniforms.hull"]) {
      const proc = Bun.spawnSync([HULL_BIN, "check", "--json", file], { cwd: ROOT, stdout: "pipe", stderr: "pipe" });
      expect(proc.exitCode).toBe(0);
      const parsed: unknown = JSON.parse(proc.stdout.toString());
      const ok =
        typeof parsed === "object" && parsed !== null &&
        "ok" in parsed && parsed.ok === true &&
        "diagnostics" in parsed && Array.isArray(parsed.diagnostics) && parsed.diagnostics.length === 0;
      expect(ok).toBe(true);
    }

    const tmp = mkdtempSync(join(tmpdir(), "hull-scene-u-"));
    try {
      const build = Bun.spawnSync(
        [HULL_BIN, "build", "core/scene/uniforms.hull", "--target=wasm", "--format=esm", `--out=${tmp}`],
        { cwd: ROOT, stdout: "pipe", stderr: "pipe" },
      );
      expect(build.exitCode).toBe(0);
      const wgsl = readFileSync(join(tmp, "structs.wgsl"), "utf8");
      expect(wgsl).toContain("std140 totalBytes=256");
      const expected: readonly (readonly [string, number])[] = [
        ["ambient_ground_fog_end", SCENE_UNIFORM_OFFSETS.AMBIENT_GROUND_FOG_END * 4],
        ["ambient_sky_fog_start", SCENE_UNIFORM_OFFSETS.AMBIENT_SKY_FOG_START * 4],
        ["cam_pos_time", SCENE_UNIFORM_OFFSETS.CAM_POS_TIME * 4],
        ["fog_color_density", SCENE_UNIFORM_OFFSETS.FOG_COLOR_DENSITY * 4],
        ["inv_view_proj", SCENE_UNIFORM_OFFSETS.INV_VIEW_PROJ * 4],
        ["key_color_exposure", SCENE_UNIFORM_OFFSETS.KEY_COLOR_EXPOSURE * 4],
        ["key_dir_intensity", SCENE_UNIFORM_OFFSETS.KEY_DIR_INTENSITY * 4],
        ["occlusion_origin_cell", SCENE_UNIFORM_OFFSETS.OCCLUSION_ORIGIN_CELL * 4],
        ["view_proj", SCENE_UNIFORM_OFFSETS.VIEW_PROJ * 4],
        ["wind_rim_intensity", SCENE_UNIFORM_OFFSETS.WIND_RIM_INTENSITY * 4],
      ];
      for (const [field, byteOff] of expected) {
        expect(wgsl).toMatch(new RegExp(`${field}:[^\\n]*relOffset:\\s*${byteOff}\\b`));
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe("Level loaders: JSON, LDtk, GLB nodes & slab hydration", () => {
  test("parseLevelJson validates fields, excludes directional light from bounds, and bounds tile-only levels", () => {
    const lvl = parseLevelJson({
      id: "courtyard_01", coordinateSpace: "3d",
      solids: [{ id: "floor", center: [1000, 0, 0], halfExtents: [5, 0.5, 5], materialId: 2 }],
      spawns: [{ id: "p0", kind: "player", position: [1001, 1, 0], yaw: 1.5, scale: 1.2, properties: { hp: 100 } }],
      triggers: [{ id: "goal_0", kind: "goal", center: [1004, 1, 0], halfExtents: [1, 1, 1] }],
      lights: [{ id: "sun", kind: "directional", direction: [0, -10, 0], color: [1.5, 1.4, 1.2], intensity: 2.0 }],
      surfaces: [{ id: 2, name: "stone", friction: 0.9, restitution: 0.1, drag: 0.02, roughness: 0.8, metallic: 0.05 }],
      metadata: { round: 1, mirrored: false },
    });
    expect(lvl.boundsMin[0]).toBe(995);
    expect(lvl.boundsMax[0]).toBe(1005);
    expect(lvl.lights[0]?.direction).toEqual([0, -1, 0]);

    const tileOnly = parseLevelJson({
      id: "tiles_2d", coordinateSpace: "2d",
      tileLayers: [{ id: "g", width: 4, height: 3, tileSize: 2, origin: [10, 20, 0], cells: new Array(12).fill(1) }],
    });
    expect(tileOnly.boundsMin).toEqual([10, 20, 0]);
    expect(tileOnly.boundsMax).toEqual([18, 26, 0]);

    expect(() => parseLevelJson(null)).toThrow();
    expect(() => parseLevelJson({ id: "" })).toThrow();
    expect(() => parseLevelJson({ id: "b", solids: [{ center: [NaN, 0, 0], halfExtents: [1, 1, 1] }] })).toThrow(/finite/);
    expect(() => parseLevelJson({ id: "b", solids: [{ center: [0, 0, 0], halfExtents: [1, -0.5, 1] }] })).toThrow(/negative/);
    expect(() => parseLevelJson({ id: "b", solids: [{ center: [0, 0, 0], halfExtents: [0, 0, 0] }] })).toThrow(/positive/);
    expect(() => parseLevelJson({ id: "b", solids: [{ center: [0, 0, 0], halfExtents: [1, 1, 1], materialId: 256 }] })).toThrow(/range/);
    expect(() => parseLevelJson({ id: "b", lights: [{ kind: "directional", direction: [0, 0, 0] }] })).toThrow(/zero/);
    expect(() => parseLevelJson({ id: "b", tileLayers: [{ width: 2, height: 2, tileSize: 1, cells: [1, 2, 3] }] })).toThrow(/length/);
  });

  test("parseLdtkLevel merges IntGrid rects, preserves small trigger sizes, and keeps structured fields", () => {
    const ldtkProject = {
      levels: [{
        identifier: "Level_0", pxWid: 64, pxHei: 48,
        layerInstances: [
          { __identifier: "Col", __type: "IntGrid", __cWid: 4, __cHei: 3, __gridSize: 16, intGridCsv: [1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 0, 0] },
          {
            __identifier: "Ent", __type: "Entities", __cWid: 4, __cHei: 3, __gridSize: 16,
            entityInstances: [
              { __identifier: "PlayerSpawn", iid: "p", px: [24, 32], width: 16, height: 16, __pivot: [0.5, 0.5], fieldInstances: [{ __identifier: "path", __value: [{ cx: 1, cy: 2 }] }] },
              { __identifier: "trigger_door", iid: "d", px: [48, 16], width: 4, height: 32, __pivot: [0, 0], __tags: ["goal"] },
            ],
          },
        ],
      }],
    };
    const lvl = parseLdtkLevel(ldtkProject, { levelIdentifier: "Level_0", pixelsPerUnit: 16, plane: "xy" });
    expect(lvl.solids.length).toBe(2);
    expect(lvl.solids[0]?.center).toEqual([1.5, 2.0, 0]);
    expect(lvl.solids[0]?.halfExtents).toEqual([1.5, 1.0, 0.5]);
    expect(lvl.solids[1]?.materialId).toBe(2);
    // Tile layer aligns with level bounds [0..4, 0..3] and bottom-up row order matches solids
    expect(lvl.tileLayers[0]?.origin).toEqual([0, 0, 0]);
    expect(lvl.tileLayers[0]?.cells.slice(0, 4)).toEqual([2, 2, 0, 0]);
    expect(lvl.tileLayers[0]?.cells.slice(8, 12)).toEqual([1, 1, 1, 0]);
    expect(lvl.spawns[0]?.properties["path"]).toBe('[{"cx":1,"cy":2}]');
    expect(lvl.triggers[0]?.halfExtents[0]).toBeCloseTo(0.125, 5);
    expect(lvl.triggers[0]?.halfExtents[1]).toBeCloseTo(1.0, 5);

    const fine = parseLdtkLevel(ldtkProject, { pixelsPerUnit: 100 });
    expect(fine.triggers[0]?.halfExtents[0]).toBeCloseTo(0.02, 5);
    expect(() => parseLdtkLevel(ldtkProject, { levelIdentifier: "Missing" })).toThrow(/not found/);
  });

  test("hydrateLevelToSlab clears stale tail rows for deterministic slab hashes and enforces bounds/f32 safety", () => {
    const progCold = arenaMod.createProgram();
    const progReload = arenaMod.createProgram();
    try {
      const lvlA = parseLevelJson({
        id: "A",
        solids: [
          { id: "a0", center: [1, 1, 1], halfExtents: [2, 2, 2], materialId: 2 },
          { id: "a1", center: [5, 1, 5], halfExtents: [1, 1, 1], materialId: 2 },
          { id: "a2", center: [-5, 1, -5], halfExtents: [1, 1, 1], materialId: 2 },
        ],
        spawns: [{ id: "sa", kind: "bot", position: [9, 1, 9] }],
        surfaces: [{ id: 2, friction: 0.01, restitution: 0.9, drag: 0.5 }],
      });
      const lvlB = parseLevelJson({
        id: "B",
        solids: [{ id: "b0", center: [3, 1, -4], halfExtents: [2, 1, 3], yaw: 0.25, materialId: 1 }],
        spawns: [{ id: "sb", kind: "bot", position: [10, 1.5, -2], scale: 1.5 }],
      });

      // No reset_arena before hydration + lowered len before reload: hashes must still match bit-exact!
      const surfCold = makeSurfaceTable(8);
      const surfReload = makeSurfaceTable(8);
      hydrateLevelToSlab(lvlB, { Transforms: progCold.tables.Transforms, Colliders: progCold.tables.Colliders, SurfaceMaterials: surfCold });
      hydrateLevelToSlab(lvlA, { Transforms: progReload.tables.Transforms, Colliders: progReload.tables.Colliders, SurfaceMaterials: surfReload });
      progReload.tables.Colliders.len = 0; // simulate runtime lowering len leaving stale tail rows
      hydrateLevelToSlab(lvlB, { Transforms: progReload.tables.Transforms, Colliders: progReload.tables.Colliders, SurfaceMaterials: surfReload });

      expect(progReload.actions.hull_slab_hash()).toBe(progCold.actions.hull_slab_hash());
      expect(surfReload.friction[2]).toBe(surfCold.friction[2]);
      expect(surfReload.len).toBe(8);

      const noSolidTf = hydrateLevelToSlab(lvlB, { Transforms: progCold.tables.Transforms, Colliders: progCold.tables.Colliders }, {
        writeSolidTransforms: false, writeSpawnTransforms: false,
      });
      expect(progCold.tables.Colliders.owner_idx[0]).toBe(-1);
      expect(noSolidTf.spawnsWritten).toBe(0);

      const tinyCol = { ...progCold.tables.Colliders, cap: 1, len: 1 };
      expect(() => hydrateLevelToSlab(lvlA, { Transforms: progCold.tables.Transforms, Colliders: tinyCol })).toThrow(RangeError);
      expect(tinyCol.len).toBe(1);
      const huge = parseLevelJson({ id: "h", solids: [{ id: "h", center: [1e39, 0, 0], halfExtents: [1, 1, 1] }] });
      expect(() => hydrateLevelToSlab(huge, { Transforms: progCold.tables.Transforms, Colliders: progCold.tables.Colliders })).toThrow(RangeError);
      const tiny = parseLevelJson({ id: "t", spawns: [{ id: "t", kind: "p", position: [0, 0, 0], scale: 1e-50 }] });
      expect(() => hydrateLevelToSlab(tiny, { Transforms: progCold.tables.Transforms, Colliders: progCold.tables.Colliders })).toThrow(RangeError);
    } finally {
      progCold.dispose();
      progReload.dispose();
    }
  });

  test("extractLevelFromGlbNodes handles world bounds, 90-deg tilts, mirror scale, dot suffixes, and glTF -Z lights", () => {
    const yaw90 = Math.PI * 0.5;
    const qYaw90: readonly [number, number, number, number] = [0, Math.sin(yaw90 * 0.5), 0, Math.cos(yaw90 * 0.5)];
    const qPitch90: readonly [number, number, number, number] = [Math.sin(yaw90 * 0.5), 0, 0, Math.cos(yaw90 * 0.5)];
    const qTilt2_5: readonly [number, number, number, number] = [Math.sin((2.5 * Math.PI) / 360), 0, 0, Math.cos((2.5 * Math.PI) / 360)];
    const mirrorMat = new Float32Array([-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const pitchedFlatMat = new Float32Array([2, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]);

    const lvl = extractLevelFromGlbNodes([
      { translation: [0, 0, 0] }, // legal unnamed glTF node -> skipped cleanly
      { name: "col_solid.001", boundsMin: [-0.5, 0, -4], boundsMax: [0.5, 2, 4], rotation: qYaw90 },
      { name: "UCX_pitched", translation: [0, 0, 0], rotation: qPitch90, localBoundsMin: [-1, -2, -3], localBoundsMax: [1, 2, 3] },
      { name: "col_solid_mirror_trs", scale: [-1, 1, 1], localBoundsMin: [2, 0, 0], localBoundsMax: [4, 2, 2] },
      { name: "col_solid_mirror_mat", worldMatrix: mirrorMat, localBoundsMin: [2, 0, 0], localBoundsMax: [4, 2, 2] },
      { name: "col_solid_flat_pitch", worldMatrix: pitchedFlatMat, localBoundsMin: [-1, -1, -1], localBoundsMax: [1, 1, 1] },
      { name: "spawn.001", translation: [1, 0, 3], rotation: qYaw90 },
      { name: "hazard.001", boundsMin: [0, -1, 0], boundsMax: [6, 1, 4], rotation: qYaw90 },
      { name: "trigger.001", translation: [12, 1, 0], scale: [4, 2, 4] },
      { name: "light.001", translation: [0, 5, 0] },
      { name: "light_spot_main", rotation: qYaw90, extras: { intensity: 3, innerConeRad: 0.2, outerConeRad: 0.5 } },
    ]);

    expect(lvl.solids.length).toBe(5);
    expect(lvl.solids[0]?.yaw).toBe(0);
    expect(lvl.solids[1]?.halfExtents[1]).toBeCloseTo(3, 5);
    expect(lvl.solids[2]?.center).toEqual(lvl.solids[3]?.center);
    expect(lvl.solids[4]?.halfExtents).toEqual([2, 1, 0]);
    expect(lvl.spawns.length).toBe(1);
    expect(lvl.triggers.length).toBe(2);
    expect(lvl.triggers[0]?.yaw).toBe(0);
    expect(lvl.lights[0]?.direction).toEqual([0, 0, -1]);
    expect(lvl.lights[1]?.kind).toBe("spot");
    expect(lvl.lights[1]?.innerConeRad).toBe(0.2);

    expect(() => extractLevelFromGlbNodes([{ name: "col_solid_ramp", rotation: qTilt2_5 }])).toThrow(/tilt/);
    expect(() => extractLevelFromGlbNodes([{ name: "col_solid_half", boundsMin: [0, 0, 0] }])).toThrow(/boundsMax/);
    expect(() => extractLevelFromGlbNodes([{ name: "light_zero", extras: { direction: [0, 0, 0] } }])).toThrow(/zero/);
    const s45 = Math.SQRT1_2;
    const shearMat = new Float32Array([4 * s45, 0, -s45, 0, 0, 1, 0, 0, 4 * s45, 0, s45, 0, 0, 0, 0, 1]);
    expect(() => extractLevelFromGlbNodes([{ name: "col_solid_shear", worldMatrix: shearMat }])).toThrow(/sheared/);
  });
});

describe("Scene primitives: palettes, SceneEnvironment, SceneManager & readability", () => {
  test("palettes allow unconstrained HDR overrides and createSceneEnvironment merges lighting + lightingOverrides", () => {
    const names: readonly ScenePaletteName[] = ["dark_moody", "daylight", "overcast", "warm_dusk", "vibrant_stylized"];
    for (const name of names) {
      expect(SCENE_PALETTES[name].name).toBe(name);
      const kd = createSceneLightingRig(name).keyLight.direction;
      expect(Math.hypot(kd[0], kd[1], kd[2])).toBeCloseTo(1.0, 5);
    }
    const hdr = createSceneLightingRig("vibrant_stylized", {
      keyLight: { color: [5.0, 0.0, 4.5], intensity: 12.0, direction: [0, 3, 4] },
      exposure: 4.25,
    });
    expect(hdr.keyLight.color).toEqual([5.0, 0.0, 4.5]);
    expect(hdr.exposure).toBe(4.25);

    const env = createSceneEnvironment({
      lighting: hdr,
      lightingOverrides: { exposure: 7.0 },
      camPos: [1, 2, 3], windVec: [4, 0, -2], timeSec: 12.5,
      occlusionGrid: { origin: [-32, -4, -32], cellSize: 2.0, dims: [32, 8, 32] },
    });
    expect(env.lighting.exposure).toBe(7.0);
    expect(SCENE_UNIFORMS_BYTES).toBe(256);
    expect(SCENE_UNIFORMS_FLOATS).toBe(64);
    const dst = new Float32Array(SCENE_UNIFORMS_FLOATS);
    writeSceneUniforms(dst, env);
    expect(Array.from(dst.subarray(SCENE_UNIFORM_OFFSETS.CAM_POS_TIME, SCENE_UNIFORM_OFFSETS.CAM_POS_TIME + 4))).toEqual([1, 2, 3, 12.5]);
    expect(dst[SCENE_UNIFORM_OFFSETS.KEY_COLOR_EXPOSURE + 3]).toBe(7.0);
    expect(Array.from(dst.subarray(SCENE_UNIFORM_OFFSETS.OCCLUSION_ORIGIN_CELL, SCENE_UNIFORM_OFFSETS.OCCLUSION_ORIGIN_CELL + 4))).toEqual([-32, -4, -32, 2.0]);
    expect(Array.from(dst.subarray(SCENE_UNIFORM_OFFSETS.WIND_RIM_INTENSITY, SCENE_UNIFORM_OFFSETS.WIND_RIM_INTENSITY + 4)))
      .toEqual([4, 0, -2, Math.fround(env.lighting.rimLight.intensity)]);
    expect(() => writeSceneUniforms(new Float32Array(63), env)).toThrow(RangeError);
    // Custom lighting rig passed directly must still be validated & normalized
    expect(() => createSceneEnvironment({ lighting: { ...hdr, keyLight: { ...hdr.keyLight, intensity: Number.NaN } } })).toThrow(/finite/);
  });

  test("SceneManager handles transitions, init failure, mid-transition dispose without leaks, and idempotent dispose", () => {
    const events: string[] = [];
    const mgr = new SceneManager<{ readonly tag: string }, { readonly enc: number }, { readonly view: number }>();
    mgr.register("a", (ctx) => {
      events.push(`init:a:${ctx.tag}`);
      return { update(dt, a) { events.push(`u:${dt}:${a}`); }, render() { events.push("r:a"); }, dispose() { events.push("disp:a"); } };
    });
    mgr.register("bad", () => { events.push("init:bad"); throw new Error("boom"); });
    mgr.register("self_dispose", () => {
      events.push("init:sd");
      mgr.dispose();
      return { update() {}, render() {}, dispose() { events.push("disp:sd"); } };
    });

    mgr.register("reentrant", () => ({ update() { mgr.render({ enc: 0 }, { view: 0 }); mgr.transitionTo("a", { tag: "nested" }); }, render() {}, dispose() {} }));
    mgr.transitionTo("reentrant", { tag: "r" });
    expect(() => mgr.update(0.016, 0.5)).toThrow(/inside update/);
    expect(mgr.currentId()).toBe("reentrant");
    mgr.transitionTo("a", { tag: "boot" });
    mgr.update(0.016, 0.5);
    mgr.render({ enc: 1 }, { view: 2 });
    expect(() => mgr.transitionTo("missing", { tag: "x" })).toThrow(/unknown/);
    expect(mgr.currentId()).toBe("a");

    expect(() => mgr.transitionTo("bad", { tag: "fail" })).toThrow("boom");
    expect(mgr.currentId()).toBeNull();

    // Disposing manager inside factory must immediately dispose `next` and throw!
    expect(() => mgr.transitionTo("self_dispose", { tag: "sd" })).toThrow(/disposed during/);
    expect(mgr.isDisposed).toBe(true);
    expect(mgr.currentId()).toBeNull();
    mgr.dispose(); // idempotent
    expect(events).toEqual(["init:a:boot", "u:0.016:0.5", "r:a", "disp:a", "init:bad", "init:sd", "disp:sd"]);
  });

  test("measureFrameReadability computes linearized WCAG contrast, saturation, clipping, and edge density", () => {
    const black = measureFrameReadability(makeSolidRgba(8, 8, 0, 0, 0), 8, 8);
    expect(black.meanLuma).toBe(0);
    expect(black.clippedBlackRatio).toBe(1);
    expect(black.nonBlackRatio).toBe(0);

    const red = measureFrameReadability(makeSolidRgba(8, 8, 255, 0, 0), 8, 8);
    expect(red.meanLuma).toBeCloseTo(0.2126, 4);
    expect(red.meanSaturation).toBeCloseTo(1.0, 5);
    expect(red.clippedWhiteRatio).toBe(0);

    const mid = new Uint8Array(8 * 8 * 4), check = new Uint8Array(8 * 8 * 4);
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const off = (y * 8 + x) * 4, mv = x < 4 ? 0 : 128, cv = ((x + y) & 1) === 0 ? 0 : 255;
        mid[off] = mv; mid[off + 1] = mv; mid[off + 2] = mv; mid[off + 3] = 255;
        check[off] = cv; check[off + 1] = cv; check[off + 2] = cv; check[off + 3] = 255;
      }
    }
    const midM = measureFrameReadability(mid, 8, 8);
    expect(midM.contrastRatio).toBeCloseTo(5.32, 1);
    expect(midM.edgeDensity).toBeCloseTo(8 / 64, 5);
    expect(measureFrameReadability(check, 8, 8).edgeDensity).toBeGreaterThan(0.9);
    expect(() => measureFrameReadability(new Uint8Array(10), 4, 4)).toThrow(RangeError);
  });
});
