// Headless Dawn/Metal WebGPU tests for `parts/pbr/`: GLB material ingestion, NTC GPU f16 decode,
// atomic capacity preflight, single-flight guards, multi-draw material isolation, double-sided,
// defaultMaterialId, pluggable user-space shader hooks + userParam, and 0/0/0 GPU leaks.

import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { alignBytesPerRow, installGpuLeakGuard, resolveHullBin, type DawnAdapterLike, type GpuLeakGuardHandle } from "@hull-lang/vite";
import { createServer, type ViteDevServer } from "vite";
import { buildMegaBuf } from "../../core/mesh/codec.ts";
import { parseGlbScene } from "../../core/mesh/glb_scene.ts";
import { computeCameraViewProj, mat4InvertInto } from "../../core/render/camera.ts";
import { createCoreRenderTargets, destroyCoreRenderTargets } from "../../core/render/targets.ts";
import { createSceneEnvironment } from "../../core/scene/environment.ts";
import { buildGlb, f32, makeTestPng, u16 } from "../core/_glb_fixtures.ts";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN = process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
const DAWN_CANDIDATES = [
  ...(process.env.DAWN_WEBGPU_PATH ? [resolve(process.env.DAWN_WEBGPU_PATH)] : []),
  ...(process.env.HULL_DAWN_WEBGPU_PATH ? [resolve(process.env.HULL_DAWN_WEBGPU_PATH)] : []),
  resolve(ROOT, "node_modules/webgpu/index.js"),
  resolve(ROOT, "../examples/cosmos/node_modules/webgpu/index.js"),
];
const HAS_DAWN = DAWN_CANDIDATES.some((p) => existsSync(p));
const TEX_COPY_SRC = 0x01, TEX_RENDER_ATTACHMENT = 0x10;
const BUF_MAP_READ = 0x0001, BUF_COPY_SRC = 0x0004, BUF_COPY_DST = 0x0008, BUF_STORAGE = 0x0080;

function isRecord(v: unknown): v is Record<string, unknown> { return typeof v === "object" && v !== null && !Array.isArray(v); }
function isGpuDevice(v: unknown): v is GPUDevice {
  return isRecord(v) && "queue" in v && typeof v["createBuffer"] === "function" && typeof v["createTexture"] === "function";
}

function makeDualQuadMegaBuf() {
  return buildMegaBuf([
    {
      name: "quad_front",
      positions: new Float32Array([-1, -1, 0, 1, 1, -1, 0, 1, 1, 1, 0, 1, -1, 1, 0, 1]),
      normals: new Float32Array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0]),
      uvsColors: new Float32Array([0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0]),
      indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    },
    {
      name: "quad_back",
      positions: new Float32Array([-1, -1, 0, 1, -1, 1, 0, 1, 1, 1, 0, 1, 1, -1, 0, 1]),
      normals: new Float32Array([0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0]),
      uvsColors: new Float32Array([0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0]),
      indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    },
  ]);
}

function makeGlbFixture(opts: { alpha?: number; doubleSided?: boolean } = {}): Uint8Array {
  const albedoPng = makeTestPng(2, 2, 6, new Uint8Array([
    240, 40, 40, 255, 240, 40, 40, 255, 240, 40, 40, 255, 240, 40, 40, 255,
  ]), 0);
  const normalPng = makeTestPng(2, 2, 6, new Uint8Array([
    128, 128, 255, 255, 128, 128, 255, 255, 128, 128, 255, 255, 128, 128, 255, 255,
  ]), 0);
  const ormPng = makeTestPng(2, 2, 6, new Uint8Array([
    255, 90, 20, 255, 255, 90, 20, 255, 255, 90, 20, 255, 255, 90, 20, 255,
  ]), 0);
  const pos = f32([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);
  const nrm = f32([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const uv = f32([0, 0, 1, 0, 1, 1, 0, 1]);
  const idx = u16([0, 1, 2, 0, 2, 3]);
  const chunks = [pos, nrm, uv, idx, albedoPng, normalPng, ormPng];
  const offsets: number[] = [];
  let cursor = 0;
  for (const c of chunks) { offsets.push(cursor); cursor = (cursor + c.byteLength + 3) & ~3; }
  const bin = new Uint8Array(cursor);
  for (let i = 0; i < chunks.length; i++) { const c = chunks[i], off = offsets[i]; if (c && off !== undefined) bin.set(c, off); }
  const alpha = opts.alpha ?? 1.0;
  return buildGlb({
    asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: [0] }], nodes: [{ name: "q", mesh: 0 }],
    meshes: [{ name: "q", primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
    materials: [{
      name: "red_mat", alphaMode: alpha < 1 ? "MASK" : "OPAQUE", alphaCutoff: 0.5, doubleSided: opts.doubleSided ?? false,
      pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, alpha], metallicFactor: 0.4, roughnessFactor: 0.5, baseColorTexture: { index: 0 }, metallicRoughnessTexture: { index: 2 } },
      normalTexture: { index: 1, scale: 1.0 }, occlusionTexture: { index: 2, strength: 1.0 },
    }],
    textures: [{ source: 0 }, { source: 1 }, { source: 2 }],
    images: [{ bufferView: 4, mimeType: "image/png" }, { bufferView: 5, mimeType: "image/png" }, { bufferView: 6, mimeType: "image/png" }],
    bufferViews: chunks.map((c, i) => ({ buffer: 0, byteOffset: offsets[i], byteLength: c.byteLength })),
    accessors: [
      { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-1, -1, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
      { bufferView: 2, componentType: 5126, count: 4, type: "VEC2" },
      { bufferView: 3, componentType: 5123, count: 6, type: "SCALAR" },
    ],
    buffers: [{ byteLength: bin.byteLength }],
  }, bin);
}

describe.skipIf(!HAS_DAWN && process.env["HULL_REQUIRE_DAWN"] !== "1")("Dawn/Metal headless WebGPU tests for parts/pbr", () => {
  let keepDawnAlive: unknown = null;
  let device: GPUDevice | null = null;
  let guard: GpuLeakGuardHandle | null = null;
  let vite: ViteDevServer | null = null;
  let gpuErrors: string[] = [];

  beforeAll(async () => {
    process.env["HULL_BIN"] = HULL_BIN;
    const dawnPath = DAWN_CANDIDATES.find((p) => existsSync(p));
    if (!dawnPath) throw new Error("Dawn webgpu module not found");
    const dawnMod: unknown = await import(pathToFileURL(dawnPath).href);
    if (!isRecord(dawnMod) || typeof dawnMod["create"] !== "function") throw new Error("Invalid Dawn module");
    if (isRecord(dawnMod["globals"])) for (const [k, v] of Object.entries(dawnMod["globals"])) if (!(k in globalThis)) Reflect.set(globalThis, k, v);
    const gpuRaw: unknown = dawnMod["create"]([]);
    keepDawnAlive = gpuRaw;
    expect(keepDawnAlive).toBeDefined();
    if (!isRecord(gpuRaw) || typeof gpuRaw["requestAdapter"] !== "function") throw new Error("Missing requestAdapter");
    const adapter: DawnAdapterLike | null = await Reflect.apply(gpuRaw["requestAdapter"], gpuRaw, []);
    if (!adapter) throw new Error("No Dawn adapter");
    const reqFeatures = adapter.features?.has("shader-f16") ? ["shader-f16"] : [];
    const devRaw: unknown = await adapter.requestDevice(reqFeatures.length > 0 ? { requiredFeatures: reqFeatures } : {});
    if (!isGpuDevice(devRaw)) throw new Error("Invalid Dawn device");
    device = devRaw;
    device.addEventListener("uncapturederror", (ev) => { ev.preventDefault(); gpuErrors.push(ev.error.message.trim()); });
    guard = installGpuLeakGuard(device);
    vite = await createServer({ root: ROOT, server: { middlewareMode: true }, logLevel: "error", appType: "custom" });
  }, 30_000);

  afterAll(async () => { await vite?.close(); guard?.dispose(); device?.destroy(); });

  const assertZeroLeaks = (label: string): void => {
    expect(gpuErrors).toEqual([]);
    expect({ label, ...guard?.getStats() }).toMatchObject({ label, liveBuffers: 0, liveTextures: 0, msaaStoreViolations: 0 });
  };

  test("GLB ingestion, alpha-mask without double-multiply, double-sided, defaultMaterialId, multi-draw isolation, NTC f16 & custom shader hook (0/0/0 leaks)", async () => {
    if (!device || !vite) throw new Error("Fixture unavailable");
    const dev = device;
    gpuErrors = [];
    const bankMod = await vite.ssrLoadModule("/parts/pbr/material_bank.ts");
    const passMod = await vite.ssrLoadModule("/parts/pbr/pass.ts");
    const ntcMod = await vite.ssrLoadModule("/parts/pbr/ntc.ts");

    const bank = bankMod["createPbrMaterialBank"](dev, { label: "test-pbr", arraySize: 32, arrayLayers: 8 });
    const megaBuf = makeDualQuadMegaBuf();
    const format: GPUTextureFormat = "rgba8unorm";
    const W = 64, H = 64, bpr = alignBytesPerRow(W * 4);
    const rt = createCoreRenderTargets(dev, W, H, format, 1);
    const colorTex = dev.createTexture({ label: "pbr-out", size: [W, H, 1], format, usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC });
    const pbrPass = passMod["createPbrMeshPass"]({ device: dev, format, megaBuf, materialBank: bank, msaaCount: 1 });
    try {
      // Atomic preflight: oversized NTC import must fail without consuming layerCount/texelCursor
      const bigNtc = ntcMod["createConstantNtcMaterial"]({ albedo: [0.5, 0.5, 0.5] }, "int4");
      expect(() => bank.addNtcMaterial(bigNtc, { width: 320, height: 320 })).toThrow(RangeError);
      expect(bank.layerCount).toBe(0);
      expect(bank.texelCursor).toBe(0);

      // Corrupt GLB imageIndex must fail closed
      const glbScene = parseGlbScene(makeGlbFixture({ alpha: 0.6, doubleSided: true }));
      await expect(bank.addGlbMaterial(glbScene.materials[0], [])).rejects.toThrow(RangeError);
      const glbIds: readonly number[] = await bank.addGlbSceneMaterials(glbScene);
      const glbMatId = glbIds[0] ?? 1;
      const greenMatId: number = bank.addFlatMaterial({ baseColor: [0.1, 0.9, 0.15, 1], roughness: 0.4, metallic: 0.0 });
      const ntcBlob = ntcMod["createConstantNtcMaterial"]({ albedo: [0.25, 0.72, 0.85], roughness: 0.35, metallic: 0.15, ao: 0.95 }, "int4");
      const ntcMatId: number = bank.addNtcMaterial(ntcBlob, { width: 16, height: 16 });

      // Single-flight & disposed guards on NtcGpuDecoder
      if (dev.features.has("shader-f16")) {
        const dec = ntcMod["createNtcGpuDecoder"](dev, { label: "ntc-guards" });
        const texTbl = (await vite.ssrLoadModule("/parts/pbr/ntc.hull?compute"))["GPU_TABLES"].PbrTexels;
        const outBuf = dev.createBuffer({ label: "ntc-out", size: texTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST | BUF_COPY_SRC });
        const readBuf = dev.createBuffer({ label: "ntc-read", size: 64, usage: BUF_MAP_READ | BUF_COPY_DST });
        try {
          const parsedNtc = ntcMod["decodeNtcMaterial"](ntcBlob);
          const enc = dev.createCommandEncoder();
          dec.decodeIntoTexels(enc, parsedNtc, outBuf, { width: 8, height: 8, albedoOffset: 0, normalOffset: 64, ormOffset: 128 });
          expect(() => dec.decodeIntoTexels(enc, parsedNtc, outBuf, { width: 8, height: 8, albedoOffset: 192, normalOffset: 256, ormOffset: 320 })).toThrow(/called twice/);
          enc.copyBufferToBuffer(outBuf, texTbl.columns.rgba.relOffset, readBuf, 0, 16);
          dev.queue.submit([enc.finish()]);
          await readBuf.mapAsync(BUF_MAP_READ);
          const px = new Uint8Array(readBuf.getMappedRange().slice(0));
          readBuf.unmap();
          expect(px[0]).toBeGreaterThan(120); expect(px[1]).toBeGreaterThan(200); expect(px[2]).toBeGreaterThan(220);
        } finally {
          readBuf.destroy(); outBuf.destroy(); dec.dispose();
        }
        const dummyEnc = dev.createCommandEncoder();
        expect(() => dec.decodeIntoTexels(dummyEnc, ntcMod["decodeNtcMaterial"](ntcBlob), bank.texelsBuffer, { width: 8, height: 8, albedoOffset: 0, normalOffset: 64, ormOffset: 128 })).toThrow(/disposed/);
        dummyEnc.finish();
      }

      const view = new Float32Array(16), proj = new Float32Array(16), vp = new Float32Array(16), inv = new Float32Array(16);
      computeCameraViewProj(view, proj, vp, { kind: "perspective", eyeX: 0, eyeY: 0.3, eyeZ: 2.5, targetX: 0, targetY: 0, targetZ: 0, fovRad: 0.9, aspect: 1, near: 0.1, far: 50 });
      mat4InvertInto(inv, vp);
      const env = createSceneEnvironment({ preset: "daylight", viewProj: vp, invViewProj: inv, camPos: [0, 0.3, 2.5], lightingOverrides: { keyLight: { direction: [0.65, 0.55, 0.52], color: [1, 0.96, 0.9], intensity: 1.4 } } });

      const readPx = async (drawFn: (pass: GPURenderPassEncoder) => void): Promise<readonly [number, number, number]> => {
        const enc = dev.createCommandEncoder();
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: colorTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
          depthStencilAttachment: { view: rt.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" },
        });
        drawFn(pass);
        pass.end();
        const rb = dev.createBuffer({ size: bpr * H, usage: BUF_MAP_READ | BUF_COPY_DST });
        try {
          enc.copyTextureToBuffer({ texture: colorTex }, { buffer: rb, bytesPerRow: bpr, rowsPerImage: H }, { width: W, height: H, depthOrArrayLayers: 1 });
          dev.queue.submit([enc.finish()]);
          await rb.mapAsync(BUF_MAP_READ);
          const data = new Uint8Array(rb.getMappedRange());
          const o = Math.floor(H / 2) * bpr + Math.floor(W / 2) * 4;
          const rgb: readonly [number, number, number] = [data[o] ?? 0, data[o + 1] ?? 0, data[o + 2] ?? 0];
          rb.unmap();
          return rgb;
        } finally { rb.destroy(); }
      };

      // 1. defaultMaterialId selects greenMatId on default transform without materialOverride
      pbrPass.update(env, { defaultMaterialId: greenMatId, materialOverride: -1 });
      const defGreen = await readPx((p) => pbrPass.draw(p, "quad_front"));
      expect(defGreen[1]).toBeGreaterThan(defGreen[0] + 40);

      // 2. Double-sided GLB material renders back-facing quad_back visibly red (alpha 0.6 > cutoff 0.5 survives!)
      const backRed = await readPx((p) => pbrPass.draw(p, "quad_back", 1, 0, { materialId: glbMatId }));
      expect(backRed[0]).toBeGreaterThan(backRed[2] + 30);

      // 3. Single-sided greenMatId culls back-facing quad_back to black
      const backCulled = await readPx((p) => pbrPass.draw(p, "quad_back", 1, 0, { materialId: greenMatId }));
      expect(backCulled).toEqual([0, 0, 0]);

      // 4. Default PBR & NTC materials render accurately, and pluggable user-space `.hull?render` shader hook receives userParam
      const pbrRed = await readPx((p) => pbrPass.draw(p, "quad_front", 1, 0, { materialId: glbMatId }));
      expect(pbrRed[0]).toBeGreaterThan(pbrRed[2] + 30);
      const ntcRgb = await readPx((p) => pbrPass.draw(p, "quad_front", 1, 0, { materialId: ntcMatId }));
      expect(ntcRgb[2]).toBeGreaterThan(ntcRgb[0] + 20);

      const customMod = await vite.ssrLoadModule("/tests/fixtures/cove/pbr_hook_test.hull?render");
      // Invalid hook stage / prototype key must fail synchronously before allocating any GPU buffers
      expect(() => passMod["createPbrMeshPass"]({
        device: dev, format, megaBuf, materialBank: bank, msaaCount: 1,
        shader: { code: customMod["default"], entryBindings: customMod["ENTRY_BINDINGS"], fragmentEntry: "vs_pbr_mesh" },
      })).toThrow(/not a @fragment/);
      expect(() => passMod["createPbrMeshPass"]({
        device: dev, format, megaBuf, materialBank: bank, msaaCount: 1,
        shader: { code: customMod["default"], entryBindings: customMod["ENTRY_BINDINGS"], fragmentEntry: "toString" },
      })).toThrow(/missing fragment entry/);

      const hookPass = passMod["createPbrMeshPass"]({
        device: dev,
        format,
        megaBuf,
        materialBank: bank,
        msaaCount: 1,
        userParam: 1.0,
        shader: {
          code: customMod["default"],
          entryBindings: customMod["ENTRY_BINDINGS"],
          fragmentEntry: "fs_custom_hook",
        },
      });
      try {
        hookPass.update(env, { userParam: 1.0 });
        const hookBlue = await readPx((p) => hookPass.draw(p, "quad_front"));
        expect(hookBlue[2]).toBeGreaterThan(hookBlue[0] + 100);
        hookPass.update(env, { userParam: 0.0 });
        const hookGreen = await readPx((p) => hookPass.draw(p, "quad_front"));
        expect(hookGreen[1]).toBeGreaterThan(hookGreen[2] + 80);
      } finally {
        hookPass.dispose();
      }

      // 5. Real parsed GLB mesh with alpha=0.6 & cutoff=0.5 does NOT double-multiply alpha to 0.36
      const glbSub = glbScene.submeshes[0];
      expect(glbSub).toBeDefined();
      if (glbSub) {
        const glbMb = buildMegaBuf([{ name: "glb_q", positions: glbSub.positions, normals: glbSub.normals, uvsColors: glbSub.uvsColors, indices: glbSub.indices }]);
        const glbPass = passMod["createPbrMeshPass"]({ device: dev, format, megaBuf: glbMb, materialBank: bank, msaaCount: 1 });
        try {
          glbPass.update(env, { materialOverride: glbMatId });
          const glbAlphaPx = await readPx((p) => glbPass.draw(p, "glb_q"));
          expect(glbAlphaPx[0]).toBeGreaterThan(glbAlphaPx[2] + 30);
        } finally { glbPass.dispose(); }
      }

      // 6. AgX tonemap, rgba16float scene-linear HDR bypass, and 3D Euler pitch rotation on real Dawn GPU
      pbrPass.update(env, { defaultMaterialId: greenMatId, materialOverride: -1, tonemap: "agx" });
      const agxGreen = await readPx((p) => pbrPass.draw(p, "quad_front"));
      expect(agxGreen[1]).toBeGreaterThan(agxGreen[0] + 30);

      const hdrTex = dev.createTexture({
        size: [W, H, 1],
        format: "rgba16float",
        usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC,
      });
      const hdrPass = passMod["createPbrMeshPass"]({
        device: dev,
        format: "rgba16float",
        megaBuf,
        materialBank: bank,
        msaaCount: 1,
      });
      const hdrBpr = alignBytesPerRow(W * 8);
      const hdrRb = dev.createBuffer({ size: hdrBpr * H, usage: BUF_MAP_READ | BUF_COPY_DST });
      try {
        hdrPass.update(env, { defaultMaterialId: greenMatId, materialOverride: -1 });
        const enc = dev.createCommandEncoder();
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: hdrTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
          depthStencilAttachment: { view: rt.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" },
        });
        hdrPass.draw(pass, "quad_front");
        pass.end();
        enc.copyTextureToBuffer({ texture: hdrTex }, { buffer: hdrRb, bytesPerRow: hdrBpr, rowsPerImage: H }, { width: W, height: H, depthOrArrayLayers: 1 });
        dev.queue.submit([enc.finish()]);
        await hdrRb.mapAsync(BUF_MAP_READ);
        const f16 = new Uint16Array(hdrRb.getMappedRange());
        const pxIdx = Math.floor(H / 2) * (hdrBpr / 2) + Math.floor(W / 2) * 4;
        // Green channel half-float bit pattern must be non-zero positive linear radiance
        const gBits = f16[pxIdx + 1] ?? 0;
        const rBits = f16[pxIdx] ?? 0;
        hdrRb.unmap();
        expect(gBits).toBeGreaterThan(rBits);
      } finally {
        hdrRb.destroy();
        hdrPass.dispose();
        hdrTex.destroy();
      }

      // 3D Euler pitch = PI flips quad_front (+Z) to face -Z so single-sided greenMatId culls it
      const slabMod = await vite.ssrLoadModule("/core/slab.hull?wasm");
      const pbrShaderMod = await vite.ssrLoadModule("/parts/pbr/mesh_pbr.hull?render");
      const tfLayout = slabMod["HULL_LAYOUT"].tables.Transforms;
      const pitchBuf = dev.createBuffer({
        size: pbrShaderMod["STRUCT_SIZES"].TransformsSlab,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
      const pitchPass = passMod["createPbrMeshPass"]({
        device: dev,
        format,
        megaBuf,
        materialBank: bank,
        transformsBuffer: pitchBuf,
        msaaCount: 1,
      });
      try {
        dev.queue.writeBuffer(pitchBuf, 0, new Uint32Array([1, 0, 0, 0]));
        dev.queue.writeBuffer(pitchBuf, tfLayout.columns.scale.offset - tfLayout.baseOffset, new Float32Array([1.0]));
        dev.queue.writeBuffer(pitchBuf, tfLayout.columns.flags.offset - tfLayout.baseOffset, new Uint32Array([0xffffffff]));
        dev.queue.writeBuffer(pitchBuf, tfLayout.columns.pitch.offset - tfLayout.baseOffset, new Float32Array([Math.PI]));
        dev.queue.writeBuffer(pitchBuf, tfLayout.columns.prev_pitch.offset - tfLayout.baseOffset, new Float32Array([Math.PI]));
        pitchPass.update(env, { defaultMaterialId: greenMatId, materialOverride: -1 });
        const pitchedCulled = await readPx((p) => pitchPass.draw(p, "quad_front"));
        expect(pitchedCulled).toEqual([0, 0, 0]);
      } finally {
        pitchPass.dispose();
        pitchBuf.destroy();
      }
    } finally {
      colorTex.destroy(); pbrPass.dispose(); bank.dispose(); destroyCoreRenderTargets(rt);
    }
    assertZeroLeaks("parts-pbr-full");
  }, 30_000);
});
