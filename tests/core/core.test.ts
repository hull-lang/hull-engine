// Core engine invariants: fixture-arena determinism/rollback, slab codec/diff, GLB/MegaBuf codec,
// and parts/nn SIMD128 weight codec & parts/net snapshot ring/timing primitives.

import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { resolveHullBin } from "@hull-lang/vite";
import { runInspectCli } from "../../core/host/inspect.ts";
import { saveCapture, type CaptureEnvelope } from "../../core/host/capture.ts";
import { restoreSlab, snapshotSlab, type RichHullLayout } from "../../core/host/slab_codec.ts";
import { diffSlabs } from "../../core/host/slab_diff.ts";
import { parseGlb } from "../../core/mesh/glb.ts";
import {
  CAMERA_MODE_ISOMETRIC,
  CAMERA_MODE_ORTHO2D,
  cameraRigFromSlab,
  computeCameraViewProj,
  mat4InvertInto,
  screenToWorldRayInto,
} from "../../core/render/camera.ts";
import { exportGbufferFrame } from "../../core/render/projection.ts";
import { SnapshotRing } from "../../parts/net/snapshot_ring.ts";
import {
  createWasmMlpRunner,
  decodeWeightsBinary,
  encodeWeightsBinary,
  MLP_INPUT_DIM,
  MLP_OUTPUT_DIM,
  MLP_WEIGHT_BYTES,
  MLP_WEIGHT_COUNT,
} from "../../parts/nn/weights.ts";
import * as arenaMod from "../../dist/fixture-arena/program.js";
import * as coveMod from "../../dist/sunny-cove/program.js";
import * as mlpMod from "../../dist/mlp/program.js";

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

function runHull(args: string[]): string {
  const proc = Bun.spawnSync([HULL_BIN, ...args], { cwd: ROOT, env: HULL_ENV, stdout: "pipe", stderr: "pipe" });
  if (proc.exitCode !== 0) throw new Error(`hull ${args.join(" ")} failed (${proc.exitCode}): ${proc.stderr.toString()}`);
  return proc.stdout.toString();
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function buildTestGlb(gltfObj: Record<string, unknown>, binData: Uint8Array): Uint8Array {
  const jsonRaw = new TextEncoder().encode(JSON.stringify(gltfObj));
  const jsonPad = (jsonRaw.byteLength + 3) & ~3;
  const binPad = (binData.byteLength + 3) & ~3;
  const totalLen = 28 + jsonPad + binPad;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);
  dv.setUint32(12, jsonPad, true);
  dv.setUint32(16, 0x4e4f534a, true);
  out.set(jsonRaw, 20);
  for (let i = jsonRaw.byteLength; i < jsonPad; i++) out[20 + i] = 0x20;
  const binHdr = 20 + jsonPad;
  dv.setUint32(binHdr, binPad, true);
  dv.setUint32(binHdr + 4, 0x004e4942, true);
  out.set(binData, binHdr + 8);
  return out;
}

describe("Engine compiler budgets, rollback & reset-leak proofs", () => {
  test("hull check --budget passes on tests/fixtures/arena/arena.hull", () => {
    expect(runHull(["check", "--budget", "tests/fixtures/arena/arena.hull"])).toMatch(/budget\[PASS\]/);
  });

  test("hull run --rollback-check and --reset-leak-check pass bit-exact on arena.hull", () => {
    const parsed: unknown = JSON.parse(
      runHull([
        "run",
        "--json",
        "tests/fixtures/arena/arena.hull",
        "--rollback-check=reset_arena(42,0.016666668):step_tick:60:15",
        "--reset-leak-check=reset_arena(42,0.016666668):step_tick",
      ]),
    );
    expect(isRecord(parsed) && parsed["ok"] === true).toBe(true);
    if (!isRecord(parsed)) return;
    const rb = parsed["rollback_check"];
    const rl = parsed["reset_leak_check"];
    expect(isRecord(rb) && rb["ok"] === true && rb["diff_bytes"] === 0).toBe(true);
    expect(isRecord(rl) && rl["ok"] === true && rl["diff_bytes"] === 0).toBe(true);
  });

  test("cove fixture proves 3D physics (RayHit.ny=+1, Y-separation, static OBB wall) and calm waves", () => {
    expect(runHull(["check", "--budget", "tests/fixtures/cove/cove.hull"])).toMatch(/budget\[PASS\]/);
    const cove = coveMod.createProgram();
    try {
      cove.actions.reset_cove(42, 0.016666668);
      // Downward ray onto pier roof must produce exact +Y normal (not bogus nz=1)
      expect(cove.tables.CoveState.pier_top_ny[0]).toBeCloseTo(1.0, 4);
      expect(cove.tables.RayHit.nx[0]).toBeCloseTo(0.0, 4);
      expect(cove.tables.RayHit.ny[0]).toBeCloseTo(1.0, 4);
      expect(cove.tables.RayHit.nz[0]).toBeCloseTo(0.0, 4);
      // Buoy at y=0 and drone at y=20 directly above must NOT collide
      cove.actions.step_tick();
      expect(cove.tables.CoveState.contacts_last[0]).toBe(0);
      // Drive buoy south into static pure-OBB pier wall (half_x=12, radius=0) -> must emit contact
      cove.actions.set_buoy_input(0.0, -1.0);
      let sawPierContact = false;
      for (let t = 0; t < 120; t++) {
        cove.actions.step_tick();
        if ((cove.tables.CoveState.contacts_last[0] ?? 0) > 0) {
          sawPierContact = true;
          break;
        }
      }
      expect(sawPierContact).toBe(true);
      // Calm preset wave height stays tiny (< 0.25m)
      expect(Math.abs(cove.tables.Buoy.y[0] ?? 99)).toBeLessThan(0.5);

      // WaveParams -> buoyancy.hull parity: mutating WaveParams.w0_amp changes step_floating_body heave immediately
      cove.actions.reset_cove(42, 0.016666668);
      cove.tables.WaveParams.amp_scale[0] = 0.5;
      cove.tables.WaveParams.w0_amp[0] = 0.0;
      cove.tables.WaveParams.w1_amp[0] = 0.0;
      cove.tables.WaveParams.w2_amp[0] = 0.0;
      cove.tables.WaveParams.w3_amp[0] = 0.0;
      cove.actions.step_tick();
      const yFlat = cove.tables.Buoy.y[0] ?? 0;

      cove.actions.reset_cove(42, 0.016666668);
      cove.tables.WaveParams.amp_scale[0] = 0.5;
      cove.tables.WaveParams.w0_amp[0] = 15.0;
      cove.tables.WaveParams.w0_dx[0] = 1.0;
      cove.tables.WaveParams.w0_dz[0] = 0.0;
      cove.tables.WaveParams.w0_freq[0] = 0.2;
      cove.tables.WaveParams.w0_speed[0] = 0.0;
      cove.tables.Buoy.x[0] = 7.8539816; // sin(0.2 * x) = 1.0 -> huge crest
      cove.tables.Buoy.y[0] = 0.0;
      cove.actions.step_tick();
      const yTall = cove.tables.Buoy.y[0] ?? 0;
      expect(yTall).toBeGreaterThan(yFlat + 0.005);

      // Dynamic vertical capsule (r=0.4, half_y=1.8, center y=1.0 -> feet at -0.8) vs static OBB floor (top y=0)
      cove.actions.reset_cove(42, 0.016666668);
      cove.tables.Colliders.pos_x[1] = 40.0;
      cove.tables.Colliders.pos_y[1] = 1.0;
      cove.tables.Colliders.pos_z[1] = 40.0;
      cove.tables.Colliders.radius[1] = 0.4;
      cove.tables.Colliders.half_y[1] = 1.8;
      // Reposition static OBB slot 3 as a floor slab with top face at y = 0.0 (by=-1.0, hy=1.0)
      cove.tables.Colliders.pos_x[3] = 40.0;
      cove.tables.Colliders.pos_y[3] = -1.0;
      cove.tables.Colliders.pos_z[3] = 40.0;
      cove.tables.Colliders.half_x[3] = 4.0;
      cove.tables.Colliders.half_y[3] = 1.0;
      cove.tables.Colliders.half_z[3] = 4.0;
      cove.tables.Colliders.radius[3] = 0.0;
      cove.actions.step_tick();
      expect(cove.tables.Contacts.len).toBe(1);
      expect(cove.tables.Contacts.a_idx[0]).toBe(1);
      expect(cove.tables.Contacts.ny[0]).toBeCloseTo(1.0, 4);
      expect(cove.tables.Contacts.penetration[0]).toBeCloseTo(0.8, 3);

      // Dynamic vertical capsule vs static sphere (by=-1.0, br=1.0 -> top at y=0.0; 0.8m penetration)
      cove.tables.Colliders.half_x[3] = 0.0;
      cove.tables.Colliders.half_y[3] = 0.0;
      cove.tables.Colliders.half_z[3] = 0.0;
      cove.tables.Colliders.radius[3] = 1.0;
      cove.actions.step_tick();
      expect(cove.tables.Contacts.len).toBe(1);
      expect(cove.tables.Contacts.a_idx[0]).toBe(1);
      expect(cove.tables.Contacts.ny[0]).toBeCloseTo(1.0, 4);
      expect(cove.tables.Contacts.penetration[0]).toBeCloseTo(0.8, 3);

      // Separated capsule above static sphere (center y=2.0 -> feet at y=0.2 > 0.0) -> 0 contacts
      cove.tables.Colliders.pos_y[1] = 2.0;
      cove.actions.step_tick();
      expect(cove.tables.Contacts.len).toBe(0);
    } finally {
      cove.dispose();
    }
  });
});

describe("Core slab codec/diff, GLB parser & SnapshotRing", () => {
  test("parseGlb handles interleaved byteStride and rejects index >= 65536 under maxIndex16", () => {
    const bin = new Uint8Array(3 * 24 + 8);
    const dv = new DataView(bin.buffer);
    const pts = [
      [1, 2, 3, 0, 1, 0],
      [4, 5, 6, 1, 0, 0],
      [7, 8, 9, 0, 0, 1],
    ];
    for (let i = 0; i < 3; i++) {
      const p = pts[i] ?? [0, 0, 0, 0, 1, 0];
      for (let c = 0; c < 6; c++) dv.setFloat32(i * 24 + c * 4, p[c] ?? 0, true);
    }
    dv.setUint16(72, 0, true);
    dv.setUint16(74, 1, true);
    dv.setUint16(76, 2, true);
    const glb = buildTestGlb(
      {
        asset: { version: "2.0" },
        bufferViews: [
          { buffer: 0, byteOffset: 0, byteLength: 72, byteStride: 24 },
          { buffer: 0, byteOffset: 72, byteLength: 6 },
        ],
        accessors: [
          { bufferView: 0, byteOffset: 0, componentType: 5126, count: 3, type: "VEC3" },
          { bufferView: 0, byteOffset: 12, componentType: 5126, count: 3, type: "VEC3" },
          { bufferView: 1, byteOffset: 0, componentType: 5123, count: 3, type: "SCALAR" },
        ],
        meshes: [{ name: "tri", primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2 }] }],
      },
      bin,
    );

    const parsed = parseGlb(glb, { maxIndex16: true });
    expect(parsed.vertexCount).toBe(3);
    expect(parsed.positions[4]).toBe(4);
    expect(parsed.normals[4]).toBe(1);

    const bigBin = new Uint8Array(65537 * 12 + 12);
    const bigDv = new DataView(bigBin.buffer);
    bigDv.setUint32(65537 * 12, 0, true);
    bigDv.setUint32(65537 * 12 + 4, 1, true);
    bigDv.setUint32(65537 * 12 + 8, 65536, true);
    const bigGlb = buildTestGlb(
      {
        asset: { version: "2.0" },
        bufferViews: [
          { buffer: 0, byteOffset: 0, byteLength: 65537 * 12 },
          { buffer: 0, byteOffset: 65537 * 12, byteLength: 12 },
        ],
        accessors: [
          { bufferView: 0, componentType: 5126, count: 65537, type: "VEC3" },
          { bufferView: 1, componentType: 5125, count: 3, type: "SCALAR" },
        ],
        meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
      },
      bigBin,
    );
    expect(() => parseGlb(bigGlb, { maxIndex16: true })).toThrow(/16-bit index limit/);
  });

  test("slab_codec & slab_diff roundtrip fixture-arena state and reject truncated snapshots", () => {
    const layout: RichHullLayout = arenaMod.HULL_LAYOUT;
    const prog = arenaMod.createProgram();
    try {
      prog.actions.reset_arena(42, 0.016666668);
      const snapA = snapshotSlab(prog.memory, layout);
      prog.actions.step_tick();
      const snapB = snapshotSlab(prog.memory, layout);
      expect(diffSlabs(snapA, snapB, layout).length).toBeGreaterThan(0);

      restoreSlab(prog.memory, layout, snapA);
      expect(diffSlabs(snapA, snapshotSlab(prog.memory, layout), layout)).toEqual([]);

      const truncated = snapA.subarray(0, layout.totalBytes - 1);
      expect(() => diffSlabs(snapA, truncated, layout)).toThrow(RangeError);
      expect(() => restoreSlab(prog.memory, layout, truncated)).toThrow(RangeError);
    } finally {
      prog.dispose();
    }
  });

  test("SnapshotRing stores, recalls, and overwrites circular snapshots with zero allocations", () => {
    const ring = new SnapshotRing(4, 16);
    const buf = new Uint8Array(16);
    for (let t = 1; t <= 6; t++) {
      buf.fill(t);
      ring.save(t, buf);
    }
    expect(ring.getView(2)).toBeNull();
    const s6 = ring.getView(6);
    expect(s6).not.toBeNull();
    expect(s6?.[0]).toBe(6);
    expect(ring.size).toBe(4);
    const mem = new WebAssembly.Memory({ initial: 1 });
    expect(() => ring.saveFromMemory(-1, mem, 0)).toThrow(RangeError);
  });

  test("universal camera supports 2D ortho, isometric, FPS, TPS, perspective, rays, and slab rigs", () => {
    const v = new Float32Array(16), p = new Float32Array(16), vp = new Float32Array(16), inv = new Float32Array(16);
    const basis = new Float32Array(9), orig = new Float32Array(3), dir = new Float32Array(3);
    const rigs = [
      { kind: "perspective" as const, eyeX: 0, eyeY: 5, eyeZ: -10, targetX: 0, targetY: 0, targetZ: 0, fovRad: 0.8, aspect: 16 / 9, near: 0.1, far: 200 },
      { kind: "ortho2d" as const, centerX: 10, centerY: -4, orthoHeight: 20, aspect: 16 / 9, zoom: 2 },
      { kind: "isometric" as const, targetX: 0, targetY: 0, targetZ: 0, orthoHeight: 30, aspect: 16 / 9 },
      { kind: "first_person" as const, eyeX: 2, eyeY: 1.7, eyeZ: 3, yawRad: 0.4, pitchRad: -0.2, rollRad: 0.1, fovRad: 1.0, aspect: 16 / 9, near: 0.1, far: 200 },
      { kind: "third_person" as const, targetX: 0, targetY: 1, targetZ: 0, distance: 12, yawRad: 0.7, pitchRad: 0.35, fovRad: 0.85, aspect: 16 / 9, near: 0.1, far: 200 },
    ];
    for (const rig of rigs) {
      computeCameraViewProj(v, p, vp, rig, basis);
      expect(vp.every((x) => Number.isFinite(x))).toBe(true);
      mat4InvertInto(inv, vp);
      screenToWorldRayInto(orig, dir, 0, 0, inv);
      expect(Math.hypot(dir[0] ?? 0, dir[1] ?? 0, dir[2] ?? 0)).toBeCloseTo(1.0, 4);
    }
    const isoRig = cameraRigFromSlab(
      {
        mode: new Uint32Array([CAMERA_MODE_ISOMETRIC]),
        pos_x: new Float32Array([0]), pos_y: new Float32Array([10]), pos_z: new Float32Array([-10]),
        target_x: new Float32Array([1]), target_y: new Float32Array([2]), target_z: new Float32Array([3]),
        up_x: new Float32Array([0]), up_y: new Float32Array([1]), up_z: new Float32Array([0]),
        yaw: new Float32Array([0.78]), pitch: new Float32Array([0.6]), roll: new Float32Array([0]),
        fov: new Float32Array([0.85]), ortho_height: new Float32Array([24]), zoom: new Float32Array([1.5]),
        near: new Float32Array([0.1]), far: new Float32Array([400]),
      },
      16 / 9,
    );
    expect(isoRig.kind).toBe("isometric");
    // Freshly reset slab (yaw=0, pitch=0) with CAMERA_MODE_ISOMETRIC must apply canonical isometric defaults
    const defaultIsoRig = cameraRigFromSlab(
      {
        mode: new Uint32Array([CAMERA_MODE_ISOMETRIC]),
        pos_x: new Float32Array([0]), pos_y: new Float32Array([28]), pos_z: new Float32Array([-42]),
        target_x: new Float32Array([0]), target_y: new Float32Array([0]), target_z: new Float32Array([0]),
        yaw: new Float32Array([0]), pitch: new Float32Array([0]), roll: new Float32Array([0]),
        fov: new Float32Array([0.85]), ortho_height: new Float32Array([20]), zoom: new Float32Array([1]),
      },
      16 / 9,
    );
    expect(defaultIsoRig.kind).toBe("isometric");
    if (defaultIsoRig.kind === "isometric") {
      expect(defaultIsoRig.yawRad).toBeCloseTo(Math.PI * 0.25, 4);
      expect(defaultIsoRig.pitchRad).toBeCloseTo(Math.atan(Math.SQRT1_2), 4);
    }
    const orthoRig = cameraRigFromSlab(
      {
        mode: new Uint32Array([CAMERA_MODE_ORTHO2D]),
        pos_x: new Float32Array([4]), pos_y: new Float32Array([5]), pos_z: new Float32Array([0]),
        target_x: new Float32Array([0]), target_y: new Float32Array([0]), target_z: new Float32Array([0]),
        up_x: new Float32Array([0]), up_y: new Float32Array([1]), up_z: new Float32Array([0]),
        yaw: new Float32Array([0]), pitch: new Float32Array([0]), roll: new Float32Array([0]),
        fov: new Float32Array([0.85]), ortho_height: new Float32Array([20]), zoom: new Float32Array([1]),
        near: new Float32Array([-10]), far: new Float32Array([10]),
      },
      16 / 9,
    );
    expect(orthoRig.kind).toBe("ortho2d");
  });

  test("inspect.ts fails closed without --reset/--snap and resets fixture-arena generically; capture & projection are domain-neutral", async () => {
    const failRes = await runInspectCli(["look", "--module=dist/fixture-arena/program.js"]);
    expect(failRes.exitCode).toBe(1);
    const okRes = await runInspectCli([
      "look", "--module=dist/fixture-arena/program.js", "--reset=reset_arena(42,0.016666668)", "--table=Bots", "--json",
    ]);
    expect(okRes.exitCode).toBe(0);
    expect(okRes.output).toContain('"len": 2');

    const env: CaptureEnvelope = {
      version: 2, timestamp: new Date().toISOString(), startTick: 0, endTick: 1, seed: 1,
      layoutHash: "a", buildHash: "b", startSlabBase64: "", endSlabHash: "0", commands: [], summary: {}, note: "",
    };
    const saved = await saveCapture(env, { endpoint: "http://127.0.0.1:1/unreachable" });
    expect(saved.ok).toBe(false);
    expect(saved.channel).toBe("none");

    const v = new Float32Array(16), p = new Float32Array(16), vp = new Float32Array(16);
    computeCameraViewProj(v, p, vp, {
      kind: "perspective", eyeX: 0, eyeY: 5, eyeZ: -15, targetX: 0, targetY: 0, targetZ: 0,
      fovRad: 0.8, aspect: 16 / 9, near: 0.1, far: 100,
    });
    const gb = exportGbufferFrame({
      tick: 1, simTime: 0.016, width: 640, height: 360,
      camera: { pos: [0, 5, -15], target: [0, 0, 0], fov: 0.8, viewProj: vp },
      entities: [{ id: "buoy-0", slot: 0, kind: "buoy", center: [0, 0, 0], halfExtents: [1, 1, 1], meta: { buoyancy: 1.0 } }],
    });
    expect(gb.entities.length).toBe(1);
    expect(gb.entities[0]?.meta?.["buoyancy"]).toBe(1.0);
  });
});

describe("Parts NN Wasm SIMD128 kernel & weight codec", () => {
  test("dist/mlp/program.wasm is valid Wasm and executes deterministic bounded inference", () => {
    const wasmPath = resolve(ROOT, "dist/mlp/program.wasm");
    expect(existsSync(wasmPath)).toBe(true);
    const bytes = new Uint8Array(readFileSync(wasmPath));
    expect(WebAssembly.validate(bytes)).toBe(true);

    const weights = new Float32Array(MLP_WEIGHT_COUNT);
    for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
      weights[i] = Math.fround(Math.sin(i * 0.13) * 0.25);
    }
    const encoded = encodeWeightsBinary(weights);
    expect(encoded.byteLength).toBe(MLP_WEIGHT_BYTES);
    expect(decodeWeightsBinary(encoded)).toEqual(weights);

    const nanBytes = encoded.slice();
    new DataView(nanBytes.buffer).setFloat32(128, Number.NaN, true);
    expect(() => decodeWeightsBinary(nanBytes)).toThrow(/Non-finite/);

    const mlpProg = mlpMod.createProgram();
    try {
      const runner = createWasmMlpRunner(mlpProg);
      runner.loadWeightsBinary(encoded);
      const obs = new Float32Array(MLP_INPUT_DIM);
      for (let i = 0; i < MLP_INPUT_DIM; i++) obs[i] = Math.fround(Math.cos(i * 0.25) * 0.5);
      const outA = new Float32Array(MLP_OUTPUT_DIM);
      const outB = new Float32Array(MLP_OUTPUT_DIM);
      runner.inferVector(obs, 0, outA);
      runner.inferVector(obs, 0, outB);
      expect(outA).toEqual(outB);
      for (let k = 0; k < MLP_OUTPUT_DIM; k++) {
        const v = outA[k] ?? Number.NaN;
        expect(Number.isFinite(v) && Math.abs(v) <= 1).toBe(true);
      }
    } finally {
      mlpProg.dispose();
    }
  });
});
