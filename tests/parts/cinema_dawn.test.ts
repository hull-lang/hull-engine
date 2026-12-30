// Headless Dawn/Metal WebGPU tests for cinema PBR upgrades: AgX vs ACES distinction,
// unclamped >1.0 scene-linear rgba16float HDR output, dynamic tonemap switching with sRGB parity,
// LitPbrMeshPass AgX/HDR mode, and full 3D Euler pitch rotation with 0/0/0 GPU leaks.

import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { alignBytesPerRow, installGpuLeakGuard, resolveHullBin, type DawnAdapterLike, type GpuLeakGuardHandle } from "@hull-lang/vite";
import { createServer, type ViteDevServer } from "vite";
import { buildMegaBuf } from "../../core/mesh/codec.ts";
import { computeCameraViewProj, mat4InvertInto } from "../../core/render/camera.ts";
import { createCoreRenderTargets, destroyCoreRenderTargets } from "../../core/render/targets.ts";
import { createSceneEnvironment } from "../../core/scene/environment.ts";
import { float16ToFloat32 } from "../../parts/pbr/ntc_codec.ts";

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
const BUF_MAP_READ = 0x0001, BUF_COPY_DST = 0x0008, BUF_STORAGE = 0x0080;

function isRecord(v: unknown): v is Record<string, unknown> { return typeof v === "object" && v !== null && !Array.isArray(v); }
function isGpuDevice(v: unknown): v is GPUDevice {
  return isRecord(v) && "queue" in v && typeof v["createBuffer"] === "function" && typeof v["createTexture"] === "function";
}

function makeQuadMegaBuf() {
  return buildMegaBuf([{
    name: "quad_front",
    positions: new Float32Array([-1, -1, 0, 1, 1, -1, 0, 1, 1, 1, 0, 1, -1, 1, 0, 1]),
    normals: new Float32Array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0]),
    uvsColors: new Float32Array([0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  }]);
}

describe.skipIf(!HAS_DAWN)("Dawn/Metal GPU verification for AgX, linear HDR (>1.0), dynamic tonemap switch & 3D Euler pitch", () => {
  let device: GPUDevice | null = null;
  let guard: GpuLeakGuardHandle | null = null;
  let vite: ViteDevServer | null = null;
  let keepDawnAlive: unknown = null;
  let gpuErrors: string[] = [];

  beforeAll(async () => {
    process.env["HULL_BIN"] = HULL_BIN;
    const dawnPath = DAWN_CANDIDATES.find((p) => existsSync(p));
    if (!dawnPath) return;
    const dawnMod: unknown = await import(pathToFileURL(dawnPath).href);
    if (!isRecord(dawnMod) || typeof dawnMod["create"] !== "function") return;
    if (isRecord(dawnMod["globals"])) {
      for (const [k, v] of Object.entries(dawnMod["globals"])) {
        if (!(k in globalThis)) Reflect.set(globalThis, k, v);
      }
    }
    const gpuRaw: unknown = Reflect.apply(dawnMod["create"], undefined, [[]]);
    keepDawnAlive = gpuRaw;
    if (!isRecord(gpuRaw) || typeof gpuRaw["requestAdapter"] !== "function") return;
    const adapter: DawnAdapterLike | null = await Reflect.apply(gpuRaw["requestAdapter"], gpuRaw, []);
    if (!adapter) return;
    const devRaw: unknown = await adapter.requestDevice({});
    if (!isGpuDevice(devRaw)) return;
    device = devRaw;
    device.addEventListener("uncapturederror", (ev) => { ev.preventDefault(); gpuErrors.push(ev.error.message.trim()); });
    guard = installGpuLeakGuard(device);
    vite = await createServer({ root: ROOT, server: { middlewareMode: true }, logLevel: "error", appType: "custom" });
  }, 30_000);

  afterAll(async () => { await vite?.close(); guard?.dispose(); device?.destroy(); keepDawnAlive = null; });

  test("verifies AgX vs ACES, unclamped >1.0 HDR radiance, dynamic none->agx sRGB parity (PBR & Lit), and 3D Euler pitch (0/0/0 leaks)", async () => {
    if (!device || !guard || !vite) throw new Error("Dawn fixture unavailable");
    const dev = device;
    gpuErrors = [];
    const passMod = await vite.ssrLoadModule("/parts/pbr/pass.ts");
    const litMod = await vite.ssrLoadModule("/parts/lighting/lit_pbr.ts");
    const shadowMod = await vite.ssrLoadModule("/parts/lighting/shadow.ts");
    const bankMod = await vite.ssrLoadModule("/parts/pbr/material_bank.ts");

    const W = 32, H = 32, format: GPUTextureFormat = "rgba8unorm";
    const bpr = alignBytesPerRow(W * 4);
    const megaBuf = makeQuadMegaBuf();

    const view = new Float32Array(16), proj = new Float32Array(16), vp = new Float32Array(16), inv = new Float32Array(16);
    computeCameraViewProj(view, proj, vp, {
      kind: "perspective", eyeX: 0, eyeY: 0, eyeZ: 2.5, targetX: 0, targetY: 0, targetZ: 0, fovRad: 0.9, aspect: 1, near: 0.1, far: 50,
    });
    mat4InvertInto(inv, vp);
    const env = createSceneEnvironment({
      preset: "daylight", viewProj: vp, invViewProj: inv, camPos: [0, 0, 2.5],
      lightingOverrides: { keyLight: { direction: [0, 0, 1], color: [1, 1, 1], intensity: 8.0 } },
    });

    const rt = createCoreRenderTargets(dev, W, H, format, 1);
    try {
      const colorTex = dev.createTexture({ label: "cinema-col", size: [W, H, 1], format, usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC });
      try {
        const bank = bankMod["createPbrMaterialBank"](dev, { label: "cinema-bank", arraySize: 16, arrayLayers: 4 });
        try {
          const hotMat = bank.addFlatMaterial({
            baseColor: [0.95, 0.25, 0.05, 1],
            emissive: [4.0, 0.6, 0.1],
            roughness: 0.4,
            metallic: 0.0,
          });
          const readRgba8 = async (drawFn: (pass: GPURenderPassEncoder) => void): Promise<readonly [number, number, number]> => {
            const rb = dev.createBuffer({ size: bpr * H, usage: BUF_MAP_READ | BUF_COPY_DST });
            try {
              const enc = dev.createCommandEncoder();
              const pass = enc.beginRenderPass({
                colorAttachments: [{ view: colorTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
                depthStencilAttachment: { view: rt.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" },
              });
              drawFn(pass);
              pass.end();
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

          // 1. PbrMeshPass: construct directly in AgX vs construct in "none" then dynamically switch to "agx" -> MUST match bit-exactly!
          const agxDirect = passMod["createPbrMeshPass"]({ device: dev, format, megaBuf, materialBank: bank, msaaCount: 1, tonemap: "agx" });
          try {
            const agxSwitched = passMod["createPbrMeshPass"]({ device: dev, format, megaBuf, materialBank: bank, msaaCount: 1, tonemap: "none" });
            try {
              agxDirect.update(env, { defaultMaterialId: hotMat, materialOverride: -1 });
              const pxAgxDirect = await readRgba8((p) => agxDirect.draw(p, "quad_front"));

              agxSwitched.update(env, { defaultMaterialId: hotMat, materialOverride: -1, tonemap: "agx" });
              const pxAgxSwitched = await readRgba8((p) => agxSwitched.draw(p, "quad_front"));
              expect(pxAgxSwitched).toEqual(pxAgxDirect);

              agxSwitched.update(env, { defaultMaterialId: hotMat, materialOverride: -1, tonemap: "aces" });
              const pxAces = await readRgba8((p) => agxSwitched.draw(p, "quad_front"));
              expect(pxAgxDirect).not.toEqual(pxAces);
              expect(pxAgxDirect[0]).toBeGreaterThan(200);
            } finally { agxSwitched.dispose(); }
          } finally { agxDirect.dispose(); }

          // 2. LitPbrMeshPass: dynamic none -> agx switch matches direct agx construction
          const shadow = shadowMod["createShadowPass"]({ device: dev, megaBuf, resolution: 128 });
          try {
            const litDirect = litMod["createLitPbrMeshPass"]({ device: dev, format, megaBuf, materialBank: bank, shadowPass: shadow, msaaCount: 1, tonemap: "agx" });
            try {
              const litSwitched = litMod["createLitPbrMeshPass"]({ device: dev, format, megaBuf, materialBank: bank, shadowPass: shadow, msaaCount: 1, tonemap: "none" });
              try {
                litDirect.update(env, { defaultMaterialId: hotMat, materialOverride: -1, shadowStrength: 0 });
                const pxLitDirect = await readRgba8((p) => litDirect.draw(p, "quad_front"));
                litSwitched.update(env, { defaultMaterialId: hotMat, materialOverride: -1, shadowStrength: 0, tonemap: "agx" });
                const pxLitSwitched = await readRgba8((p) => litSwitched.draw(p, "quad_front"));
                expect(pxLitSwitched).toEqual(pxLitDirect);
              } finally { litSwitched.dispose(); }
            } finally { litDirect.dispose(); }
          } finally { shadow.dispose(); }

          // 3. rgba16float HDR target defaults to tonemap="none" & preserves unclamped >1.0 scene-linear radiance
          const hdrTex = dev.createTexture({ label: "cinema-hdr", size: [W, H, 1], format: "rgba16float", usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC });
          try {
            const hdrPass = passMod["createPbrMeshPass"]({ device: dev, format: "rgba16float", megaBuf, materialBank: bank, msaaCount: 1 });
            try {
              const hdrBpr = alignBytesPerRow(W * 8);
              const hdrRb = dev.createBuffer({ size: hdrBpr * H, usage: BUF_MAP_READ | BUF_COPY_DST });
              try {
                hdrPass.update(env, { defaultMaterialId: hotMat, materialOverride: -1 });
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
                const rLin = float16ToFloat32(f16[pxIdx] ?? 0);
                const gLin = float16ToFloat32(f16[pxIdx + 1] ?? 0);
                hdrRb.unmap();
                expect(rLin).toBeGreaterThan(3.5);
                expect(rLin).toBeGreaterThan(gLin * 2.0);
              } finally { hdrRb.destroy(); }
            } finally { hdrPass.dispose(); }
          } finally { hdrTex.destroy(); }

          // 4. 3D Euler pitch = PI flips quad_front (+Z) to face -Z so single-sided material culls it
          const slabMod = await vite.ssrLoadModule("/core/slab.hull?wasm");
          const pbrShaderMod = await vite.ssrLoadModule("/parts/pbr/mesh_pbr.hull?render");
          const tfLayout = slabMod["HULL_LAYOUT"].tables.Transforms;
          const pitchBuf = dev.createBuffer({ size: pbrShaderMod["STRUCT_SIZES"].TransformsSlab, usage: BUF_STORAGE | BUF_COPY_DST });
          try {
            const pitchPass = passMod["createPbrMeshPass"]({
              device: dev, format, megaBuf, materialBank: bank, transformsBuffer: pitchBuf, msaaCount: 1,
            });
            try {
              dev.queue.writeBuffer(pitchBuf, 0, new Uint32Array([1, 0, 0, 0]));
              dev.queue.writeBuffer(pitchBuf, tfLayout.columns.scale.offset - tfLayout.baseOffset, new Float32Array([1.0]));
              dev.queue.writeBuffer(pitchBuf, tfLayout.columns.flags.offset - tfLayout.baseOffset, new Uint32Array([0xffffffff]));
              dev.queue.writeBuffer(pitchBuf, tfLayout.columns.pitch.offset - tfLayout.baseOffset, new Float32Array([Math.PI]));
              dev.queue.writeBuffer(pitchBuf, tfLayout.columns.prev_pitch.offset - tfLayout.baseOffset, new Float32Array([Math.PI]));
              pitchPass.update(env, { defaultMaterialId: hotMat, materialOverride: -1 });
              const pitchedCulled = await readRgba8((p) => pitchPass.draw(p, "quad_front"));
              expect(pitchedCulled).toEqual([0, 0, 0]);
            } finally { pitchPass.dispose(); }
          } finally { pitchBuf.destroy(); }
        } finally { bank.dispose(); }
      } finally { colorTex.destroy(); }
    } finally { destroyCoreRenderTargets(rt); }

    expect(gpuErrors).toEqual([]);
    expect(guard.getStats()).toMatchObject({ liveBuffers: 0, liveTextures: 0, msaaStoreViolations: 0 });
  }, 30_000);
});
