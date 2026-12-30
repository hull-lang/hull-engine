import { describe, expect, it } from "bun:test";
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { compileHullFile } from "@hull-lang/vite";
import { getHullBin } from "../_hull_bin.ts";
import {
  evaluateCameraTrack,
  integrateTrackSimTime,
  verifyCameraTrackContinuity,
  type CameraKeyframe,
} from "../../parts/cinema/camera_track.ts";

const ENGINE_ROOT = resolve(import.meta.dir, "..", "..");

describe("parts/cinema camera tracks, BeatGrid, 3D Euler PBR transforms, and AgX tonemap", () => {
  it("evaluates centripetal Catmull-Rom tracks, hard cuts, overhead nadir stability, time ramps, and continuity gates", () => {
    const keys: CameraKeyframe[] = [
      { timeSec: 0, position: [0, 0.2, 2.0], target: [0, 0, 0], focalMm: 100, fStop: 2.8, timeScale: 1.0 },
      { timeSec: 2, position: [0.4, 0.2, 1.8], target: [0, 0, 0], focalMm: 100, fStop: 2.8, timeScale: 1.0 },
      { timeSec: 4, position: [0.8, 0.25, 1.5], target: [0, 0, 0], focalMm: 100, fStop: 2.8, timeScale: 0.25 },
      // Hard cut at 4.0s to overhead nadir shot (looking straight down -Y)
      {
        timeSec: 4,
        cut: true,
        position: [0, 2.5, 0],
        target: [0, 0, 0],
        up: [0, 0, -1],
        rollRad: 0.2,
        focalMm: 120,
        fStop: 4.0,
        timeScale: 0.03125,
      },
      {
        timeSec: 6,
        position: [0.1, 2.2, 0.05],
        target: [0, 0, 0],
        up: [0, 0, -1],
        rollRad: 0.5,
        focalMm: 120,
        fStop: 4.0,
        timeScale: 0.03125,
      },
    ];

    const f0 = evaluateCameraTrack(keys, 0, 2.4, { sensorHeightMm: 15 });
    expect(f0.shotIndex).toBe(0);
    expect(f0.focalMm).toBeCloseTo(100, 4);
    expect(f0.apertureRadiusM).toBeCloseTo(0.1 / (2 * 2.8), 6);

    // At exact cut time 4.0s, selects shot 1 overhead nadir cleanly with zero NaN
    const fCut = evaluateCameraTrack(keys, 4.0, 2.4, { sensorHeightMm: 15 });
    expect(fCut.shotIndex).toBe(1);
    expect(fCut.position).toEqual([0, 2.5, 0]);
    expect(fCut.forward[1]).toBeCloseTo(-1, 5);
    expect(Math.hypot(...fCut.up)).toBeCloseTo(1, 5);

    // Monotonic smooth time-remap integration (2s real-time + 2s slow ramp + 2s 1/32x)
    const sim2 = integrateTrackSimTime(keys, 2.0);
    const sim4 = integrateTrackSimTime(keys, 4.0);
    const sim6 = integrateTrackSimTime(keys, 6.0);
    expect(sim2).toBeGreaterThan(1.8);
    expect(sim4).toBeGreaterThan(sim2);
    expect(sim6 - sim4).toBeCloseTo(2.0 * 0.03125, 2);

    // Smooth track passes continuity check and detects exact cut frame at 4s * 24fps = 96
    const report = verifyCameraTrackContinuity(keys, {
      fps: 24,
      width: 1920,
      height: 800,
      maxAccelPxPerFrameSq: 5.0,
      maxStepDeg: 4.0,
    });
    expect(report.ok).toBe(true);
    expect(report.cutFrames).toEqual([96]);

    // Negative control: remove `cut: true` on a sudden jump -> MUST fail continuity!
    const badKeys: CameraKeyframe[] = [
      { timeSec: 0, position: [0, 0, 2], target: [0, 0, 0], focalMm: 100 },
      { timeSec: 0.5, position: [0, 0, 2], target: [0, 0, 0], focalMm: 100 },
      { timeSec: 0.54, position: [3, 2, -2], target: [0, 0, 0], focalMm: 100 },
      { timeSec: 1.0, position: [3, 2, -2], target: [0, 0, 0], focalMm: 100 },
    ];
    const badReport = verifyCameraTrackContinuity(badKeys, {
      fps: 24,
      width: 1920,
      height: 800,
      maxAccelPxPerFrameSq: 1.5,
      maxStepDeg: 4.0,
    });
    expect(badReport.ok).toBe(false);
    expect(badReport.issues.length).toBeGreaterThan(0);
  });

  it("compiles pure .hull pbr_wrap_angle_lerp, beat_grid, and camera_track to Wasm and verifies math parity", async () => {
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
  wrapped: f32
  cut_x: f32
  cut_focal: f32
}

pub action test_math() effects pure {
  Out.len = u32(1)
  Out.beat_s[0] = beat_to_sec(4.0, 120.0)
  Out.beat_p[0] = beat_phase(1.25, 120.0)
  Out.wrapped[0] = pbr_wrap_angle_lerp(3.1, -3.1, 0.5)

  core_reset_slab(1u, 0.016)
  camera_track_reset(15.0)
  let _k0 = camera_track_push_key(0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 100.0, 2.2, 2.8, 1.0, u32(0))
  let _k1 = camera_track_push_key(2.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 120.0, 2.4, 4.0, 0.5, u32(0))
  let _k2 = camera_track_push_key(2.0, 5.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 150.0, 1.8, 2.0, 0.25, u32(1))
  camera_track_eval(2.0)
  Out.cut_x[0] = Camera.pos_x[0]
  Out.cut_focal[0] = CameraLens.focal_mm[0]
  camera_track_eval(1.0)
}
`,
        "utf8",
      );

      const outDir = join(dir, "dist");
      execFileSync(getHullBin(), ["build", driverPath, "--target=wasm", "--format=esm", `--out=${outDir}`], {
        stdio: "pipe",
      });
      const mod = await import(pathToFileURL(join(outDir, "program.js")).href);
      const prog = await mod.createProgram();
      try {
        prog.actions.test_math();
        const o = prog.tables.Out;
        // BeatGrid: 4 beats at 120 BPM = 2.0 s; 1.25 s at 120 BPM = 2.5 beats -> phase 0.5
        expect(o.beat_s[0]).toBeCloseTo(2.0, 5);
        expect(o.beat_p[0]).toBeCloseTo(0.5, 5);
        // Shortest-arc wrap across +-pi: midpoint of +3.1 and -3.1 is ~pi (~3.1416), NOT 0!
        expect(Math.abs(o.wrapped[0])).toBeGreaterThan(3.0);
        // Hard cut at t=2.0 selects keyframe 2 (pos_x=5, focal=150) without blending across cut
        expect(o.cut_x[0]).toBeCloseTo(5.0, 4);
        expect(o.cut_focal[0]).toBeCloseTo(150.0, 4);
        // Camera track evaluated mid-way between 0 and 2s -> pos_x ~ 0.5, focal ~ 110mm
        expect(prog.tables.Camera.pos_x[0]).toBeCloseTo(0.5, 4);
        expect(prog.tables.CameraLens.focal_mm[0]).toBeCloseTo(110.0, 4);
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
      const compiled = compileHullFile({
        hullBin,
        root: ENGINE_ROOT,
        entryFile: resolve(ENGINE_ROOT, rel),
        target: "render",
        check: true,
      });
      expect(compiled.wgslRenderPath).toBeTruthy();
      if (!compiled.wgslRenderPath) continue;
      const wgsl = readFileSync(compiled.wgslRenderPath, "utf8");
      expect(wgsl).toContain("pbr_agx_tonemap");
      expect(wgsl).toContain("pbr_rotate_euler");
      const out = execFileSync(hullBin, ["check", "--wgsl", "--json", compiled.wgslRenderPath], {
        encoding: "utf8",
      });
      const parsed: unknown = JSON.parse(out);
      expect(typeof parsed === "object" && parsed !== null && "ok" in parsed && parsed.ok === true).toBe(true);
    }
  });
});
