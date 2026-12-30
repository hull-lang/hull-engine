import { describe, expect, it } from "bun:test";
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { compileHullFile } from "@hull-lang/vite";
import { getHullBin } from "../_hull_bin.ts";
import { cameraRigFromSlab } from "../../core/render/camera.ts";
import {
  evaluateCameraTrack,
  integrateTrackSimTime,
  type CameraKeyframe,
} from "../../parts/cinema/camera_track.ts";
import { verifyCameraTrackContinuity } from "../../parts/cinema/camera_verify.ts";

const ENGINE_ROOT = resolve(import.meta.dir, "..", "..");

describe("parts/cinema camera tracks, BeatGrid, 3D Euler PBR transforms, and AgX tonemap", () => {
  it("evaluates centripetal Catmull-Rom, ghost endpoints, hard cuts, nadir stability, monotonic time ramps, and SO(3) continuity", () => {
    const keys: CameraKeyframe[] = [
      { timeSec: 0, position: [0, 0.2, 2.0], target: [0, 0, 0], focalMm: 100, fStop: 2.8, timeScale: 1.0 },
      { timeSec: 2, position: [0.4, 0.225, 1.75], target: [0, 0, 0], focalMm: 100, fStop: 2.8, timeScale: 1.0 },
      { timeSec: 4, position: [0.8, 0.25, 1.5], target: [0, 0, 0], focalMm: 100, fStop: 2.8, timeScale: 0.25 },
      // Hard cut at 4.0s to overhead nadir shot (looking straight down -Y)
      {
        timeSec: 4, cut: true, position: [0, 2.5, 0], target: [0, 0, 0], up: [0, 0, -1],
        rollRad: 0.2, focalMm: 120, fStop: 4.0, timeScale: 0.03125,
      },
      {
        timeSec: 6, position: [0.1, 2.2, 0.05], target: [0, 0, 0], up: [0, 0, -1],
        rollRad: 0.5, focalMm: 120, fStop: 4.0, timeScale: 0.03125,
      },
    ];

    const f0 = evaluateCameraTrack(keys, 0, 2.4, { sensorHeightMm: 15 });
    expect(f0.shotIndex).toBe(0);
    expect(f0.focalMm).toBeCloseTo(100, 4);
    expect(f0.apertureRadiusM).toBeCloseTo(0.1 / (2 * 2.8), 6);

    const fCut = evaluateCameraTrack(keys, 4.0, 2.4, { sensorHeightMm: 15 });
    expect(fCut.shotIndex).toBe(1);
    expect(fCut.position).toEqual([0, 2.5, 0]);
    expect(fCut.forward[1]).toBeCloseTo(-1, 5);
    expect(Math.hypot(...fCut.up)).toBeCloseTo(1, 5);

    // Passes DEFAULT maxAccelPxPerFrameSq (1.5) cleanly thanks to reflected ghost endpoints & SO(3) angular velocity!
    const report = verifyCameraTrackContinuity(keys, { fps: 24, width: 1920, height: 800 });
    expect(report.ok).toBe(true);
    expect(report.cutFrames).toEqual([96]);

    // Constant-velocity 60 deg/s roll has ZERO angular acceleration -> must pass default 1.5 px/frame^2!
    const rollKeys: CameraKeyframe[] = [
      { timeSec: 0, position: [0, 0, 2], target: [0, 0, 0], rollRad: 0, focalMm: 50 },
      { timeSec: 1, position: [0, 0, 2], target: [0, 0, 0], rollRad: Math.PI / 3, focalMm: 50 },
    ];
    const rollReport = verifyCameraTrackContinuity(rollKeys, { fps: 24, width: 1920, height: 1080, sensorHeightMm: 24 });
    expect(rollReport.ok).toBe(true);
    expect(rollReport.maxAccelPxPerFrameSq).toBeLessThan(0.01);

    // 2-key linear dolly passes default 1.5 px/frame^2 (reflected ghost endpoints avoid endpoint whip)
    const linKeys: CameraKeyframe[] = [
      { timeSec: 0, position: [0, 0, 2], target: [0, 0, 0], focalMm: 50 },
      { timeSec: 2, position: [1, 0, 2], target: [0, 0, 0], focalMm: 50 },
    ];
    expect(verifyCameraTrackContinuity(linKeys, { fps: 24, width: 1920, height: 1080 }).ok).toBe(true);

    // Strict monotonicity across 1.0 -> 0.0 and 1.0 -> 1/32 cuts (never runs backward!)
    const cutRamp: CameraKeyframe[] = [
      { timeSec: 0, position: [0, 0, 2], target: [0, 0, 0], timeScale: 1.0 },
      { timeSec: 1, position: [0, 0, 2], target: [0, 0, 0], timeScale: 1.0 },
      { timeSec: 1, cut: true, position: [0, 0, 2], target: [0, 0, 0], timeScale: 0.0 },
      { timeSec: 2, position: [0, 0, 2], target: [0, 0, 0], timeScale: 0.0 },
    ];
    let prevSim = 0;
    for (let t = 0.98; t <= 1.05; t += 0.001) {
      const s = integrateTrackSimTime(cutRamp, t);
      expect(s).toBeGreaterThanOrEqual(prevSim - 1e-12);
      if (t >= 1.0) expect(s).toBeCloseTo(1.0, 9);
      prevSim = s;
    }
    expect(() => integrateTrackSimTime(cutRamp, 1.0, 0)).toThrow(RangeError);
    expect(() => integrateTrackSimTime(cutRamp, 1.0, Number.NaN)).toThrow(RangeError);

    // Smooth [1, 1/32, 1/32, 1] speed-ramp with clamped cubic dip must be strictly non-decreasing even at 1 us steps!
    const smoothRamp: CameraKeyframe[] = [
      { timeSec: 0, position: [0, 0, 2], target: [0, 0, 0], timeScale: 1.0 },
      { timeSec: 1, position: [0, 0, 2], target: [0, 0, 0], timeScale: 1 / 32 },
      { timeSec: 2, position: [0, 0, 2], target: [0, 0, 0], timeScale: 1 / 32 },
      { timeSec: 3, position: [0, 0, 2], target: [0, 0, 0], timeScale: 1.0 },
    ];
    let prevSmooth = 0;
    for (let f = 0; f <= 72; f += 1) {
      const s = integrateTrackSimTime(smoothRamp, f / 24);
      expect(s).toBeGreaterThanOrEqual(prevSmooth);
      prevSmooth = s;
    }
    const sA = integrateTrackSimTime(smoothRamp, 28 / 24);
    const sB = integrateTrackSimTime(smoothRamp, 28 / 24 + 1e-6);
    expect(sB).toBeGreaterThanOrEqual(sA);

    // Exact dyadic root fixture [35/32, 3/32, 3/32, 35/32] (hits fm === 0 at u = 0.5 -> must never jump backward!)
    const exactRootRamp: CameraKeyframe[] = [
      { timeSec: 0, position: [0, 0, 2], target: [0, 0, 0], timeScale: 35 / 32 },
      { timeSec: 1, position: [0, 0, 2], target: [0, 0, 0], timeScale: 3 / 32 },
      { timeSec: 2, position: [0, 0, 2], target: [0, 0, 0], timeScale: 3 / 32 },
      { timeSec: 3, position: [0, 0, 2], target: [0, 0, 0], timeScale: 35 / 32 },
    ];
    let prevExact = 0;
    for (const t of [1.25, 1.499999, 1.5, 1.500001, 1.75, 2.0]) {
      const s = integrateTrackSimTime(exactRootRamp, t);
      expect(s).toBeGreaterThanOrEqual(prevExact);
      prevExact = s;
    }

    // Negative controls: NaN inputs throw; 1.01s track with jump at t=1.0s fails continuity (ceil frame coverage)
    expect(() =>
      evaluateCameraTrack([{ timeSec: 0, position: [Number.NaN, 0, 2], target: [0, 0, 0] }], 0, 1.0),
    ).toThrow(RangeError);
    expect(() =>
      verifyCameraTrackContinuity(
        [{ timeSec: 0, position: [0, 0, 2], target: [0, 0, 0], focalMm: Number.NaN }],
        { fps: 24, width: 1920, height: 1080 },
      ),
    ).toThrow(RangeError);
    const tailJump: CameraKeyframe[] = [
      { timeSec: 0, position: [0, 0, 2], target: [0, 0, 0], focalMm: 50 },
      { timeSec: 0.96, position: [0, 0, 2], target: [0, 0, 0], focalMm: 50 },
      { timeSec: 1.01, position: [2, 0, 0], target: [0, 0, 0], focalMm: 50 },
    ];
    const tailReport = verifyCameraTrackContinuity(tailJump, { fps: 24, width: 1920, height: 1080 });
    expect(tailReport.ok).toBe(false);
    expect(tailReport.framesChecked).toBe(25);
  });

  it("matches Hull Wasm centripetal Catmull-Rom, rolled Camera.up_*, cut_flag, key validation, and BeatGrid sub-ULP edge cases", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-engine-cinema-wasm-"));
    try {
      mkdirSync(join(dir, "core"), { recursive: true });
      mkdirSync(join(dir, "parts/pbr"), { recursive: true });
      mkdirSync(join(dir, "parts/cinema"), { recursive: true });
      copyFileSync(join(ENGINE_ROOT, "core/slab.hull"), join(dir, "core/slab.hull"));
      copyFileSync(join(ENGINE_ROOT, "parts/pbr/brdf.hull"), join(dir, "parts/pbr/brdf.hull"));
      copyFileSync(join(ENGINE_ROOT, "parts/cinema/beat_grid.hull"), join(dir, "parts/cinema/beat_grid.hull"));
      copyFileSync(join(ENGINE_ROOT, "parts/cinema/camera_track.hull"), join(dir, "parts/cinema/camera_track.hull"));
      const driverPath = join(dir, "driver.hull");
      writeFileSync(
        driverPath,
        `use "./core/slab.hull"
use "./parts/pbr/brdf.hull"
use "./parts/cinema/beat_grid.hull"
use "./parts/cinema/camera_track.hull"

hull Out[1] {
  beat_s: f32
  beat_p: f32
  beat_subulp: f32
  wrapped: f32
  cr_x: f32
  bad_dec: u32
  bad_dup: u32
  interior_cut_flag: u32
  interior_cut_x: f32
  term_cut_flag: u32
  roll_up_x: f32
  roll_up_y: f32
  roll_up_z: f32
  bad_nan: u32
  near_vert_x: f32
  near_vert_y: f32
  near_vert_z: f32
  wrap_roll_y: f32
}

pub action test_math() effects pure {
  Out.len = u32(1)
  Out.beat_s[0] = beat_to_sec(4.0, 120.0)
  Out.beat_p[0] = beat_phase(1.25, 120.0)
  Out.beat_subulp[0] = beat_phase(-0.00000001, 120.0)
  Out.wrapped[0] = pbr_wrap_angle_lerp(3.1, -3.1, 0.5)

  // 1. Centripetal Catmull-Rom parity on non-uniform [0, 1, 2, 100] at t=1.5
  core_reset_slab(1u, 0.016)
  camera_track_reset(15.0)
  let _a0 = camera_track_push_key(0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.0, 2.8, 1.0, u32(0))
  let _a1 = camera_track_push_key(1.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.0, 2.8, 1.0, u32(0))
  let _a2 = camera_track_push_key(2.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.0, 2.8, 1.0, u32(0))
  let _a3 = camera_track_push_key(3.0, 100.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.0, 2.8, 1.0, u32(0))
  camera_track_eval(1.5)
  Out.cr_x[0] = Camera.pos_x[0]

  // 1b. Near-vertical eye (0, 1, 0.01) -> (0, 0, 0) with roll=0.3 must match TS basisFromLookAt (not flipped 180 deg)
  camera_track_reset(15.0)
  let _nv0 = camera_track_push_key(0.0, 0.0, 1.0, 0.01, 0.0, 0.0, 0.0, 0.3, 100.0, 1.0, 2.8, 1.0, u32(0))
  camera_track_eval(0.0)
  Out.near_vert_x[0] = Camera.up_x[0]
  Out.near_vert_y[0] = Camera.up_y[0]
  Out.near_vert_z[0] = Camera.up_z[0]

  // 1c. Shortest-arc wrapped roll (+170 deg -> -170 deg -> 0 deg) at t=0.5 matches TS endpoint slerp (upY ~ -1, upX ~ 0)
  camera_track_reset(15.0)
  let _wr0 = camera_track_push_key(0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.9670597, 50.0, 2.0, 2.8, 1.0, u32(0))
  let _wr1 = camera_track_push_key(1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, -2.9670597, 50.0, 2.0, 2.8, 1.0, u32(0))
  let _wr2 = camera_track_push_key(2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 50.0, 2.0, 2.8, 1.0, u32(0))
  camera_track_eval(0.5)
  Out.wrap_roll_y[0] = Camera.up_y[0]

  // 2. Key validation (decreasing + duplicate without cut + NaN rejected), interior cut_flag, terminal cut_flag, and 90-deg roll up_*
  camera_track_reset(15.0)
  let _k0 = camera_track_push_key(0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.0, 2.8, 1.0, u32(0))
  let dec_ok = camera_track_push_key(-1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.0, 2.8, 1.0, u32(0))
  let dup_ok = camera_track_push_key(0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.0, 2.8, 1.0, u32(0))
  let nan_val = sqrt(-1.0)
  let nan_ok = camera_track_push_key(nan_val, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.0, 2.8, 1.0, u32(0))
  Out.bad_dec[0] = select(u32(0), u32(1), dec_ok)
  Out.bad_dup[0] = select(u32(0), u32(1), dup_ok)
  Out.bad_nan[0] = select(u32(0), u32(1), nan_ok)

  let _k1 = camera_track_push_key(2.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.0, 2.8, 1.0, u32(0))
  let _k2 = camera_track_push_key(2.0, 5.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.5707963, 150.0, 2.0, 2.0, 0.25, u32(1))
  let _k3 = camera_track_push_key(4.0, 6.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.5707963, 150.0, 2.0, 2.0, 0.25, u32(0))
  let _k4 = camera_track_push_key(4.0, 9.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 85.0, 2.0, 2.8, 1.0, u32(1))

  camera_track_eval(2.0)
  Out.interior_cut_flag[0] = CameraLens.cut_flag[0]
  Out.interior_cut_x[0] = Camera.pos_x[0]
  Out.roll_up_x[0] = Camera.up_x[0]
  Out.roll_up_y[0] = Camera.up_y[0]
  Out.roll_up_z[0] = Camera.up_z[0]

  camera_track_eval(4.0)
  Out.term_cut_flag[0] = CameraLens.cut_flag[0]

  camera_track_eval(2.0)
}
`,
        "utf8",
      );

      const outDir = join(dir, "dist");
      execFileSync(getHullBin(), ["build", driverPath, "--target=wasm", "--format=esm", `--out=${outDir}`], { stdio: "pipe" });
      const mod = await import(pathToFileURL(join(outDir, "program.js")).href);
      const prog = await mod.createProgram();
      try {
        prog.actions.test_math();
        const o = prog.tables.Out;
        expect(o.beat_s[0]).toBeCloseTo(2.0, 5);
        expect(o.beat_p[0]).toBeCloseTo(0.5, 5);
        expect(o.beat_subulp[0]).toBe(0);
        expect(Math.abs(o.wrapped[0])).toBeGreaterThan(3.0);

        // Centripetal Catmull-Rom parity with TS (exact ~1.397937, NOT uniform overshoot -4.5625!)
        const tsRef = evaluateCameraTrack(
          [
            { timeSec: 0, position: [0, 0, 2], target: [0, 0, 0] },
            { timeSec: 1, position: [1, 0, 2], target: [0, 0, 0] },
            { timeSec: 2, position: [2, 0, 2], target: [0, 0, 0] },
            { timeSec: 3, position: [100, 0, 2], target: [0, 0, 0] },
          ],
          1.5,
          1.0,
        );
        expect(o.cr_x[0]).toBeCloseTo(tsRef.position[0], 4);

        // Key validation, NaN rejection, near-vertical + wrapped roll parity, interior + terminal cut_flag
        expect(o.bad_dec[0]).toBe(0);
        expect(o.bad_dup[0]).toBe(0);
        expect(o.bad_nan[0]).toBe(0);
        expect(o.wrap_roll_y[0]).toBeCloseTo(-1.0, 4);
        const tsNearVert = evaluateCameraTrack(
          [{ timeSec: 0, position: [0, 1, 0.01], target: [0, 0, 0], rollRad: 0.3, focalMm: 100 }],
          0,
          1.0,
        );
        expect(o.near_vert_x[0]).toBeCloseTo(tsNearVert.up[0], 4);
        expect(o.near_vert_y[0]).toBeCloseTo(tsNearVert.up[1], 4);
        expect(o.near_vert_z[0]).toBeCloseTo(tsNearVert.up[2], 4);
        expect(o.interior_cut_flag[0]).toBe(1);
        expect(o.interior_cut_x[0]).toBeCloseTo(5.0, 4);
        expect(o.term_cut_flag[0]).toBe(1);

        const rig = cameraRigFromSlab(prog.tables.Camera, 1.0);
        const tsRoll = evaluateCameraTrack(
          [{ timeSec: 2, position: [5, 0, 2], target: [0, 0, 0], rollRad: Math.PI / 2, focalMm: 150 }],
          2.0,
          1.0,
        );
        expect(rig.kind).toBe("perspective");
        if (rig.kind === "perspective") {
          expect(rig.upX).toBeCloseTo(tsRoll.up[0], 4);
          expect(rig.upY).toBeCloseTo(tsRoll.up[1], 4);
          expect(rig.upZ).toBeCloseTo(tsRoll.up[2], 4);
        }
      } finally {
        prog.dispose();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("emits valid WGSL containing AgX tonemap and full 3D Euler rotation for PBR and Lit PBR shaders", () => {
    const hullBin = getHullBin();
    for (const rel of ["parts/pbr/mesh_pbr.hull", "parts/lighting/shadow.hull"]) {
      const compiled = compileHullFile({ hullBin, root: ENGINE_ROOT, entryFile: resolve(ENGINE_ROOT, rel), target: "render", check: true });
      expect(compiled.wgslRenderPath).toBeTruthy();
      if (!compiled.wgslRenderPath) continue;
      const wgsl = readFileSync(compiled.wgslRenderPath, "utf8");
      expect(wgsl).toContain("pbr_agx_tonemap");
      expect(wgsl).toContain("pbr_rotate_euler");
      const out = execFileSync(hullBin, ["check", "--wgsl", "--json", compiled.wgslRenderPath], { encoding: "utf8" });
      const parsed: unknown = JSON.parse(out);
      expect(typeof parsed === "object" && parsed !== null && "ok" in parsed && parsed.ok === true).toBe(true);
    }
  });
});
