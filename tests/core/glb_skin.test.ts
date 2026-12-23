// Tests for skeletal clip evaluation, `core/mesh/skin.hull` (`@gpu_fn`),
// and headless Dawn GPU skinning & texture upload with 0/0/0 leak verification.

import { describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { createRenderBindGroup } from "@hull-lang/sdk";
import { alignBytesPerRow, installGpuLeakGuard, requestDawnDevice, resolveHullBin, type DawnAdapterLike } from "@hull-lang/vite";
import { createServer } from "vite";
import {
  computeBoneMatsLayout,
  computeSkinMatricesInto,
  createBoneMatrixUpload,
  createSkeletonPose,
  createSkinWorkspace,
  crossFadePoses,
  evaluateClipPose,
} from "../../core/mesh/anim.ts";
import { parseGlbScene } from "../../core/mesh/glb.ts";
import { uploadGlbTexture } from "../../core/mesh/textures.ts";
import { BinBuilder, buildGlb, f32, makeTestPng, must, u8, u16 } from "./_glb_fixtures.ts";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN = process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
const DAWN_CANDIDATES = [
  ...(process.env.DAWN_WEBGPU_PATH ? [resolve(process.env.DAWN_WEBGPU_PATH)] : []),
  resolve(ROOT, "node_modules/webgpu/index.js"),
  resolve(ROOT, "../hull-cosmos/node_modules/webgpu/index.js"),
];
const HAS_DAWN = DAWN_CANDIDATES.some((p) => existsSync(p));
let keepDawnAlive: unknown = null;
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const isGpuDevice = (v: unknown): v is GPUDevice =>
  isRecord(v) && "queue" in v && typeof v["createBuffer"] === "function" && typeof v["createTexture"] === "function" && typeof v["createRenderPipeline"] === "function";

function buildTwoBoneSkinnedGlb(normVec: [number, number, number] = [0, 1, 0], jointIdx = 1): Uint8Array {
  const bb = new BinBuilder();
  const bvPos = bb.add(f32([-0.4, -0.4, 0, 0.4, -0.4, 0, 0, 0.4, 0])), bvNorm = bb.add(f32([...normVec, ...normVec, ...normVec]));
  const bvJnt = bb.add(u16([jointIdx, 0, 0, 0, jointIdx, 0, 0, 0, jointIdx, 0, 0, 0])), bvWgt = bb.add(f32([2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0]));
  const bvIbm = bb.add(f32([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]));
  const bvTime = bb.add(f32([0, 1])), bvRot = bb.add(f32([0, 0, 0, 1, 0, 0, Math.SQRT1_2, Math.SQRT1_2]));
  const bvStep = bb.add(f32([0, 0, 0, 0.4, 0, 0])), bvCubic = bb.add(f32([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0]));
  const bvVec2 = bb.add(f32([0, 0, 1, 1]));
  const bvChk = bb.add(makeTestPng(2, 2, 6, u8([0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255]), 0));
  return buildGlb({
    asset: { version: "2.0" }, extensionsUsed: ["KHR_animation_pointer"], scene: 0, scenes: [{ nodes: [0, 2] }], bufferViews: bb.views,
    accessors: [
      { bufferView: bvPos, componentType: 5126, count: 3, type: "VEC3" }, { bufferView: bvNorm, componentType: 5126, count: 3, type: "VEC3" },
      { bufferView: bvJnt, componentType: 5123, count: 3, type: "VEC4" }, { bufferView: bvWgt, componentType: 5126, count: 3, type: "VEC4" },
      { bufferView: bvIbm, componentType: 5126, count: 2, type: "MAT4" }, { bufferView: bvTime, componentType: 5126, count: 2, type: "SCALAR" },
      { bufferView: bvRot, componentType: 5126, count: 2, type: "VEC4" }, { bufferView: bvStep, componentType: 5126, count: 2, type: "VEC3" },
      { bufferView: bvCubic, componentType: 5126, count: 6, type: "VEC3" }, { bufferView: bvVec2, componentType: 5126, count: 2, type: "VEC2" },
    ],
    images: [{ name: "chk", mimeType: "image/png", bufferView: bvChk }],
    meshes: [{ name: "rigged_tri", primitives: [{ attributes: { POSITION: 0, NORMAL: 1, JOINTS_0: 2, WEIGHTS_0: 3 } }] }],
    nodes: [{ name: "bone_root", children: [1] }, { name: "bone_arm" }, { name: "skinned_mesh", mesh: 0, skin: 0 }],
    skins: [{ name: "arm_skin", joints: [0, 1], inverseBindMatrices: 4 }],
    animations: [
      { name: "rot_step", samplers: [{ input: 5, output: 6, interpolation: "LINEAR" }, { input: 5, output: 7, interpolation: "STEP" }, { input: 5, output: 9 }], channels: [{ sampler: 0, target: { node: 1, path: "rotation" } }, { sampler: 1, target: { node: 0, path: "translation" } }, { sampler: 2, target: { path: "pointer" } }] },
      { name: "cubic_slide", samplers: [{ input: 5, output: 8, interpolation: "CUBICSPLINE" }], channels: [{ sampler: 0, target: { node: 0, path: "translation" } }] },
    ],
  }, bb.finish());
}

describe("Skeletal Animation, core/mesh/skin.hull @gpu_fn & Dawn GPU Skinning", () => {
  test("evaluates STEP/LINEAR/CUBICSPLINE clips, crossFades poses, enforces bounds, and verifies hull check + BoneMats capacities", () => {
    const scene = parseGlbScene(buildTwoBoneSkinnedGlb()), sub = must(scene.submeshes[0], "sub");
    expect([sub.joints?.[0], sub.weights?.[0]]).toEqual([1, 1]);
    expect(() => parseGlbScene(buildTwoBoneSkinnedGlb([0, 1, 0], 2))).toThrow(/joints\.length/);
    const noSkinAttr = buildGlb({ asset: { version: "2.0" }, bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 36 }], accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: "VEC3" }], meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }], nodes: [{ name: "j" }, { name: "m", mesh: 0, skin: 0 }], skins: [{ joints: [0] }] }, f32([0, 0, 0, 1, 0, 0, 0, 1, 0]));
    expect(() => parseGlbScene(noSkinAttr)).toThrow(/JOINTS_0 and WEIGHTS_0/);

    const poseA = createSkeletonPose(scene), poseB = createSkeletonPose(scene), blended = createSkeletonPose(scene);
    evaluateClipPose(scene, must(scene.animations[0], "clip0"), 1.0, poseA, { loop: false });
    evaluateClipPose(scene, must(scene.animations[1], "clip1"), 0.5, poseB, { loop: false });
    expect(poseA.translations[0]).toBeCloseTo(0.4, 4); expect(poseB.translations[0]).toBeCloseTo(1.0, 4);
    crossFadePoses(poseA, poseB, 0.5, blended); expect(blended.translations[0]).toBeCloseTo(0.7, 4);

    const layout = computeBoneMatsLayout(256), staging = new Float32Array(layout.byteLength / 4);
    const skin0 = must(scene.skins[0], "skin0");
    expect(computeSkinMatricesInto(scene, skin0, poseA, staging, layout, createSkinWorkspace(scene.nodes.length))).toBe(2);
    expect(() => computeSkinMatricesInto(scene, skin0, poseA, staging, computeBoneMatsLayout(1), createSkinWorkspace(scene.nodes.length))).toThrow(/exceeding BoneMats capacity/);
    expect(() => computeSkinMatricesInto(scene, skin0, poseA, staging, layout, createSkinWorkspace(1))).toThrow(/SkinWorkspace nodeCount/);
    const tinyPose = { nodeCount: 1, translations: new Float32Array(3), rotations: new Float32Array(4), scales: new Float32Array(3) };
    expect(() => computeSkinMatricesInto(scene, skin0, tinyPose, staging, layout, createSkinWorkspace(scene.nodes.length))).toThrow(/SkeletonPose nodeCount/);
    const c1Off = (layout.columns.c1.relOffset >>> 2) + 4;
    expect(staging[c1Off]).toBeCloseTo(-1, 4); expect(staging[c1Off + 1]).toBeCloseTo(0, 4);

    expect(Bun.spawnSync([HULL_BIN, "check", "core/mesh/skin.hull"], { cwd: ROOT, stdout: "pipe", stderr: "pipe" }).exitCode).toBe(0);
    expect(Bun.spawnSync([HULL_BIN, "check", "tests/fixtures/skin/skin_render.hull"], { cwd: ROOT, stdout: "pipe", stderr: "pipe" }).exitCode).toBe(0);
    const tmp = join(tmpdir(), `hull-skin-cap-${process.pid}`);
    rmSync(tmp, { recursive: true, force: true }); mkdirSync(tmp, { recursive: true });
    try {
      const cfg = join(tmp, ".config.hull"), outDir = join(tmp, "out");
      writeFileSync(cfg, "config { capacities { BoneMats: 64 } }\n", "utf8");
      expect(Bun.spawnSync([HULL_BIN, "build", join(ROOT, "core/mesh/skin.hull"), "--target=wasm", "--format=esm", `--capacities-from=${cfg}`, `--out=${outDir}`], { cwd: tmp, stdout: "pipe", stderr: "pipe" }).exitCode).toBe(0);
      const wgsl = readFileSync(join(outDir, "structs.wgsl"), "utf8");
      expect(wgsl).toContain("array<vec4<f32>, 64>"); expect(wgsl).toContain(`totalBytes=${computeBoneMatsLayout(64).byteLength}`);
    } finally { rmSync(tmp, { recursive: true, force: true }); }
  });

  test.skipIf(!HAS_DAWN && process.env.HULL_REQUIRE_DAWN !== "1")(
    "Dawn GPU executes skin_pos/skin_normal/skin_dir (incl. non-uniform & tiny scale), sRGB mips & oversized reject with 0/0/0 leaks",
    async () => {
      process.env.HULL_BIN = HULL_BIN;
      let mod: unknown = null;
      for (const p of DAWN_CANDIDATES) if (existsSync(p)) { mod = await import(pathToFileURL(p).href); break; }
      if (!isRecord(mod) || typeof mod["create"] !== "function") throw new Error("Dawn unavailable");
      if (isRecord(mod["globals"])) for (const [k, v] of Object.entries(mod["globals"])) if (!(k in globalThis)) Reflect.set(globalThis, k, v);
      const gpu: unknown = mod["create"]([]); keepDawnAlive = gpu;
      if (!isRecord(gpu) || typeof gpu["requestAdapter"] !== "function") throw new Error("Dawn provider invalid");
      const adapter: DawnAdapterLike | null = await gpu["requestAdapter"]();
      if (!adapter) throw new Error("Dawn adapter unavailable");
      const devRaw: unknown = await requestDawnDevice(adapter);
      if (!isGpuDevice(devRaw)) throw new Error("Dawn device invalid");
      const device = devRaw, errors: string[] = [];
      device.addEventListener("uncapturederror", (ev) => { ev.preventDefault(); errors.push(ev.error.message); });
      const guard = installGpuLeakGuard(device);
      const vite = await createServer({ root: ROOT, server: { middlewareMode: true }, logLevel: "error", appType: "custom" });
      try {
        const shaderMod = await vite.ssrLoadModule("/tests/fixtures/skin/skin_render.hull?render");
        const boneTbl = shaderMod["GPU_TABLES"].BoneMats, vertsTbl = shaderMod["GPU_TABLES"].SkinVerts;
        expect([computeBoneMatsLayout(boneTbl.capacity).byteLength, computeBoneMatsLayout(boneTbl.capacity).columns.c0.relOffset]).toEqual([boneTbl.byteLength, boneTbl.columns.c0.relOffset]);
        const scene = parseGlbScene(buildTwoBoneSkinnedGlb([Math.SQRT1_2, Math.SQRT1_2, 0])), sub = must(scene.submeshes[0], "sub"), img0 = must(scene.images[0], "img0");
        const bones = createBoneMatrixUpload(device, boneTbl.capacity, { layout: boneTbl });
        const texSrgb = await uploadGlbTexture(device, img0, { format: "rgba8unorm-srgb", mipmaps: true, usage: 0x04 | 0x02 | 0x01 });
        const texLin = await uploadGlbTexture(device, img0, { format: "rgba8unorm", mipmaps: true, usage: 0x04 | 0x02 | 0x01 });
        expect([texSrgb.mipLevelCount, texLin.mipLevelCount]).toEqual([2, 2]);
        await expect(uploadGlbTexture(device, { width: device.limits.maxTextureDimension2D + 1, height: 1, data: new Uint8Array((device.limits.maxTextureDimension2D + 1) * 4) })).rejects.toThrow(/maxTextureDimension2D/);
        const origSampler = device.createSampler.bind(device);
        device.createSampler = () => { throw new Error("fault-sampler"); };
        try { await expect(uploadGlbTexture(device, img0)).rejects.toThrow("fault-sampler"); } finally { device.createSampler = origSampler; }

        const uBuf = device.createBuffer({ label: "skin-u", size: 64, usage: 0x40 | 0x08 });
        const vBuf = device.createBuffer({ label: "skin-v", size: vertsTbl.byteLength, usage: 0x80 | 0x08 });
        const colorTex = device.createTexture({ label: "skin-rt", size: [64, 64, 1], format: "rgba8unorm", usage: 0x10 | 0x01 });
        const bpr = alignBytesPerRow(64 * 4), readBuf = device.createBuffer({ label: "skin-read", size: bpr * 64, usage: 0x01 | 0x08 });
        const mipRead = device.createBuffer({ label: "mip-read", size: 256, usage: 0x01 | 0x08 });
        try {
          const readMip1R = async (t: GPUTexture): Promise<number> => {
            const e = device.createCommandEncoder(); e.copyTextureToBuffer({ texture: t, mipLevel: 1 }, { buffer: mipRead, bytesPerRow: 256, rowsPerImage: 1 }, { width: 1, height: 1, depthOrArrayLayers: 1 });
            device.queue.submit([e.finish()]); await mipRead.mapAsync(0x01); const r = new Uint8Array(mipRead.getMappedRange())[0] ?? 0; mipRead.unmap(); return r;
          };
          expect(await readMip1R(texSrgb.texture)).toBeGreaterThanOrEqual(184);
          expect(await readMip1R(texLin.texture)).toBe(128);

          const writeArr = (b: GPUBuffer, off: number, a: ArrayBufferView): void => device.queue.writeBuffer(b, off, a.buffer, a.byteOffset, a.byteLength);
          writeArr(uBuf, 0, new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]));
          writeArr(vBuf, 0, new Uint32Array([vertsTbl.capacity, 0]));
          writeArr(vBuf, vertsTbl.columns.pos.relOffset, sub.positions); writeArr(vBuf, vertsTbl.columns.norm.relOffset, sub.normals);
          writeArr(vBuf, vertsTbl.columns.joints.relOffset, must(sub.joints, "joints")); writeArr(vBuf, vertsTbl.columns.weights.relOffset, must(sub.weights, "weights"));
          const sm = device.createShaderModule({ label: "skin-sm", code: shaderMod["default"] });
          const pipe = device.createRenderPipeline({ label: "skin-pipe", layout: "auto", vertex: { module: sm, entryPoint: shaderMod["ENTRY_POINTS"].vs_skin }, fragment: { module: sm, entryPoint: shaderMod["ENTRY_POINTS"].fs_skin, targets: [{ format: "rgba8unorm" }] } });
          const bg = createRenderBindGroup(device, pipe, shaderMod["ENTRY_BINDINGS"].vs_skin, shaderMod["ENTRY_BINDINGS"].fs_skin, 0, { _tbl_SkinFrameU: uBuf, _tbl_SkinVerts: vBuf, _tbl_BoneMats: bones.buffer });
          const drawSample = async (sx: number): Promise<readonly [number, number, number, number]> => {
            const e = device.createCommandEncoder(), p = e.beginRenderPass({ colorAttachments: [{ view: colorTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
            p.setPipeline(pipe); p.setBindGroup(0, bg); p.draw(3, 1, 0, 0); p.end();
            e.copyTextureToBuffer({ texture: colorTex }, { buffer: readBuf, bytesPerRow: bpr, rowsPerImage: 64 }, { width: 64, height: 64, depthOrArrayLayers: 1 });
            device.queue.submit([e.finish()]); await readBuf.mapAsync(0x01);
            const px = new Uint8Array(readBuf.getMappedRange()), o = 32 * bpr + sx * 4;
            const res: readonly [number, number, number, number] = [px[o] ?? 0, px[o + 1] ?? 0, px[o + 2] ?? 0, px[o + 3] ?? 0];
            readBuf.unmap(); return res;
          };
          const c0o = (bones.layout.columns.c0.relOffset >>> 2) + 4, c1o = (bones.layout.columns.c1.relOffset >>> 2) + 4, c2o = (bones.layout.columns.c2.relOffset >>> 2) + 4, c3o = (bones.layout.columns.c3.relOffset >>> 2) + 4;
          bones.staging[c0o] = 1; bones.staging[c0o + 1] = 0; bones.staging[c1o] = 0; bones.staging[c1o + 1] = 0.25; bones.staging[c2o + 2] = 1; bones.staging[c3o] = 0; bones.upload(2);
          const rgbAniso = await drawSample(32);
          expect(rgbAniso[0]).toBeGreaterThan(150); expect(rgbAniso[0]).toBeLessThan(170); expect(rgbAniso[1]).toBeGreaterThan(245); expect(rgbAniso[3]).toBeGreaterThan(245);
          bones.staging[c0o] = -1; bones.upload(2);
          const rgbMir = await drawSample(32);
          expect(rgbMir[0]).toBeLessThan(105); expect(rgbMir[1]).toBeGreaterThan(245);
          writeArr(uBuf, 0, new Float32Array([1e4, 0, 0, 0, 0, 1e4, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]));
          bones.staging[c0o] = 0; bones.staging[c0o + 1] = 1e-4; bones.staging[c1o] = -1e-4; bones.staging[c1o + 1] = 0; bones.staging[c2o + 2] = 1e-4; bones.upload(2);
          const rgbTiny = await drawSample(32);
          expect(rgbTiny[0]).toBeLessThan(48); expect(rgbTiny[1]).toBeGreaterThan(208);
        } finally { mipRead.destroy(); readBuf.destroy(); colorTex.destroy(); vBuf.destroy(); uBuf.destroy(); texLin.dispose(); texSrgb.dispose(); bones.dispose(); }
        expect(errors).toEqual([]);
        const st = guard.getStats();
        expect({ t: st.liveTextures, b: st.liveBuffers, m: st.msaaStoreViolations }).toEqual({ t: 0, b: 0, m: 0 });
      } finally { await vite.close(); guard.dispose(); device.destroy(); }
    },
    30_000,
  );
});
