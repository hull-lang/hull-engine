// Headless Dawn/Metal WebGPU tests for v0.7.0 primitives:
// 1) parts/lighting/ (Lights[64] + ShadowPass depth32float PCF + LitPbrMeshPass)
// 2) parts/sprites/ (2D/2.5D sprites + normal-map relighting with Lights[64])
// 3) parts/ui/ (SDF HUD rounded rect, progress bar, circle, 8x8 bitmap text)
// 4) parts/post/ (Sobel depth/luma outlines, bloom, pixel-grid, vignette, hit-flash, shake)
// 5) Transactional init rollback + 0/0/0 GPU leaks.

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
const BUF_MAP_READ = 0x0001, BUF_COPY_DST = 0x0008;

function isRecord(v: unknown): v is Record<string, unknown> { return typeof v === "object" && v !== null && !Array.isArray(v); }
function isGpuDevice(v: unknown): v is GPUDevice {
  return isRecord(v) && "queue" in v && typeof v["createBuffer"] === "function" && typeof v["createTexture"] === "function";
}

function makeFloorAndOccluderMegaBuf() {
  return buildMegaBuf([
    {
      name: "floor",
      positions: new Float32Array([-4, 0, -4, 1, -4, 0, 4, 1, 4, 0, 4, 1, 4, 0, -4, 1]),
      normals: new Float32Array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
      uvsColors: new Float32Array([0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0]),
      indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    },
    {
      name: "occluder",
      positions: new Float32Array([-1.2, 2, -1.2, 1, -1.2, 2, 1.2, 1, 1.2, 2, 1.2, 1, 1.2, 2, -1.2, 1]),
      normals: new Float32Array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
      uvsColors: new Float32Array([0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0]),
      indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    },
  ]);
}

async function readbackRgba(device: GPUDevice, tex: GPUTexture, w: number, h: number): Promise<Uint8Array> {
  const bpr = alignBytesPerRow(w * 4);
  const staging = device.createBuffer({ size: bpr * h, usage: BUF_COPY_DST | BUF_MAP_READ });
  try {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: staging, bytesPerRow: bpr, rowsPerImage: h }, { width: w, height: h });
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(1);
    const mapped = new Uint8Array(staging.getMappedRange());
    const out = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) out.set(mapped.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
    staging.unmap();
    return out;
  } finally {
    staging.destroy();
  }
}

function samplePx(rgba: Uint8Array, w: number, x: number, y: number): [number, number, number] {
  const o = (y * w + x) * 4;
  return [rgba[o] ?? 0, rgba[o + 1] ?? 0, rgba[o + 2] ?? 0];
}

function makeEnv(eye: [number, number, number], target: [number, number, number], aspect = 1) {
  const view = new Float32Array(16), proj = new Float32Array(16), vp = new Float32Array(16), inv = new Float32Array(16), basis = new Float32Array(9);
  computeCameraViewProj(view, proj, vp, {
    kind: "perspective", eyeX: eye[0], eyeY: eye[1], eyeZ: eye[2],
    targetX: target[0], targetY: target[1], targetZ: target[2],
    fovRad: Math.PI / 3, aspect, near: 0.1, far: 100,
  }, basis);
  mat4InvertInto(inv, vp);
  const env = createSceneEnvironment({
    viewProj: vp, invViewProj: inv, camPos: eye, timeSec: 1.0,
    lightingOverrides: {
      keyLight: { direction: [0, 1, 0.05], color: [1, 1, 1], intensity: 2.8 },
      ambientSkyColor: [0.06, 0.06, 0.08],
      ambientGroundColor: [0.04, 0.04, 0.05],
      fog: { start: 40, end: 100, density: 0 },
      exposure: 1.0,
    },
  });
  return { env, basis };
}

describe.skipIf(!HAS_DAWN && process.env["HULL_REQUIRE_DAWN"] !== "1")("v0.7.0 Dawn/Metal GPU primitives + 0/0/0 leak guard", () => {
  let server: ViteDevServer | null = null;
  let device: GPUDevice | null = null;
  let guard: GpuLeakGuardHandle | null = null;
  let keepDawnAlive: unknown = null;
  let gpuErrors: string[] = [];

  beforeAll(async () => {
    process.env["HULL_BIN"] = HULL_BIN;
    const dawnPath = DAWN_CANDIDATES.find((p) => existsSync(p));
    if (!dawnPath) throw new Error("Dawn webgpu module not found");
    const mod: unknown = await import(pathToFileURL(dawnPath).href);
    if (!isRecord(mod) || typeof mod["create"] !== "function") throw new Error("Invalid Dawn module");
    const createFn = mod["create"];
    if (isRecord(mod["globals"])) for (const [k, v] of Object.entries(mod["globals"])) if (!(k in globalThis)) Reflect.set(globalThis, k, v);
    const gpu: unknown = createFn([]);
    keepDawnAlive = gpu;
    const reqAdapter = isRecord(gpu) && typeof gpu["requestAdapter"] === "function" ? gpu["requestAdapter"] : null;
    if (!reqAdapter) throw new Error("Missing requestAdapter");
    const adapter: DawnAdapterLike | null = await reqAdapter.call(gpu);
    const rawDev: unknown = adapter ? await adapter.requestDevice() : null;
    if (!isGpuDevice(rawDev)) throw new Error("Invalid Dawn device");
    device = rawDev;
    device.addEventListener("uncapturederror", (ev) => { ev.preventDefault(); gpuErrors.push(ev.error.message.trim()); });
    guard = installGpuLeakGuard(rawDev);
    server = await createServer({ root: ROOT, server: { middlewareMode: true }, logLevel: "error", appType: "custom" });
  }, 30_000);

  afterAll(async () => {
    if (server) await server.close();
    if (guard) {
      expect(gpuErrors).toEqual([]);
      expect(guard.getStats()).toMatchObject({ liveBuffers: 0, liveTextures: 0, msaaStoreViolations: 0 });
      guard.dispose();
    }
    device?.destroy();
    void keepDawnAlive;
  });

  test("parts/lighting/: ShadowPass + LitPbrMeshPass casts shadows & Lights[64] point light illuminates shadowed area", async () => {
    if (!device || !server) throw new Error("Dawn unavailable");
    const dev = device;
    const pbrBankMod = await server.ssrLoadModule("/parts/pbr/material_bank.ts");
    const lightMod = await server.ssrLoadModule("/parts/lighting/lights.ts");
    const shadowMod = await server.ssrLoadModule("/parts/lighting/shadow.ts");
    const litMod = await server.ssrLoadModule("/parts/lighting/lit_pbr.ts");

    const megaBuf = makeFloorAndOccluderMegaBuf();
    const bank = pbrBankMod.createPbrMaterialBank(dev);
    bank.addFlatMaterial({ baseColor: [0.85, 0.85, 0.85, 1], roughness: 0.7, metallic: 0.0, doubleSided: true });
    const lights = lightMod.createLightBank(dev);
    const shadow = shadowMod.createShadowPass({ device: dev, megaBuf, mapSize: 256, depthBias: 0.005, normalBias: 0.02 });
    const litPass = litMod.createLitPbrMeshPass({
      device: dev, format: "rgba8unorm", megaBuf, materialBank: bank, shadowPass: shadow, lightBank: lights, msaaCount: 1,
    });
    const w = 64, h = 64;
    const colorTex = dev.createTexture({ size: [w, h, 1], format: "rgba8unorm", usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC });
    const targets = createCoreRenderTargets(dev, w, h, "rgba8unorm", 1);

    try {
      const { env } = makeEnv([0, 4.5, 4.5], [0, 0, 0]);
      shadow.update({ lightDir: [0, 1, 0.05], focusPos: [0, 0, 0], orthoExtent: 5.0 });

      const renderFrame = async () => {
        litPass.update(env, { defaultMaterialId: 0, shadowStrength: 1.0 });
        const enc = dev.createCommandEncoder();
        shadow.encode(enc, [{ mesh: "occluder" }]);
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: colorTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
          depthStencilAttachment: { view: targets.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
        });
        litPass.draw(rp, "floor", 1, 0, { materialId: 0 });
        rp.end();
        dev.queue.submit([enc.finish()]);
        return readbackRgba(dev, colorTex, w, h);
      };

      // Pass 1: directional shadow only (center is under occluder, corner is sunlit)
      const shadowedImg = await renderFrame();
      const centerShadow = samplePx(shadowedImg, w, 32, 32);
      const sunlitCorner = samplePx(shadowedImg, w, 54, 32);
      expect(sunlitCorner[0]).toBeGreaterThan(centerShadow[0] + 40);

      // Pass 2: add red point light right under the occluder at (0, 0.8, 0)
      lights.setLights([{ kind: "point", position: [0, 0.8, 0], radius: 4.0, color: [1, 0.1, 0.05], intensity: 8.0 }]);
      const pointLitImg = await renderFrame();
      const centerPoint = samplePx(pointLitImg, w, 32, 32);
      expect(centerPoint[0]).toBeGreaterThan(centerShadow[0] + 40);
      expect(centerPoint[0]).toBeGreaterThan(centerPoint[2] + 30);
      // Pass 3: custom `.hull?render` shader hook on LitPbrMeshPass receives userParam and rejects wrong stage cleanly
      const customMod = await server.ssrLoadModule("/tests/fixtures/cove/pbr_hook_test.hull?render");
      expect(() => litMod.createLitPbrMeshPass({
        device: dev, format: "rgba8unorm", megaBuf, materialBank: bank, shadowPass: shadow, lightBank: lights, msaaCount: 1,
        shader: { code: customMod.default, entryBindings: customMod.ENTRY_BINDINGS, fragmentEntry: "vs_pbr_mesh" },
      })).toThrow(/not a @fragment/);
      const litHookPass = litMod.createLitPbrMeshPass({
        device: dev, format: "rgba8unorm", megaBuf, materialBank: bank, shadowPass: shadow, lightBank: lights, msaaCount: 1,
        userParam: 1.0,
        shader: { code: customMod.default, entryBindings: customMod.ENTRY_BINDINGS, fragmentEntry: "fs_custom_hook" },
      });
      try {
        litHookPass.update(env, { userParam: 1.0 });
        const encH1 = dev.createCommandEncoder();
        const rpH1 = encH1.beginRenderPass({
          colorAttachments: [{ view: colorTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
          depthStencilAttachment: { view: targets.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
        });
        litHookPass.draw(rpH1, "floor");
        rpH1.end();
        dev.queue.submit([encH1.finish()]);
        const hookBluePx = samplePx(await readbackRgba(dev, colorTex, w, h), w, 32, 32);
        expect(hookBluePx[2]).toBeGreaterThan(hookBluePx[0] + 100);
      } finally {
        litHookPass.dispose();
      }
    } finally {
      destroyCoreRenderTargets(targets);
      colorTex.destroy();
      litPass.dispose();
      shadow.dispose();
      lights.dispose();
      bank.dispose();
    }
  });

  test("parts/sprites/, parts/ui/, and parts/post/ render cleanly on Dawn with 0/0/0 leaks", async () => {
    if (!device || !server) throw new Error("Dawn unavailable");
    const dev = device;
    const lightMod = await server.ssrLoadModule("/parts/lighting/lights.ts");
    const spriteMod = await server.ssrLoadModule("/parts/sprites/sprites.ts");
    const hudMod = await server.ssrLoadModule("/parts/ui/hud.ts");
    const postMod = await server.ssrLoadModule("/parts/post/post.ts");

    const w = 64, h = 64;
    const lights = lightMod.createLightBank(dev);
    const sprites = spriteMod.createSpritePass({
      device: dev, format: "rgba8unorm", lightBank: lights, mode: "2d", useLighting: true, depthFormat: "depth32float", msaaCount: 1,
    });
    const hud = hudMod.createHudPass({ device: dev, format: "rgba8unorm", msaaCount: 1 });
    const post = postMod.createPostPass({ device: dev, format: "rgba8unorm" });
    const offscreen = dev.createTexture({ size: [w, h, 1], format: "rgba8unorm", usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC });
    const finalTex = dev.createTexture({ size: [w, h, 1], format: "rgba8unorm", usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC });
    const badDepth = dev.createTexture({ size: [w, h, 1], format: "depth24plus", usage: TEX_RENDER_ATTACHMENT });
    const targets = createCoreRenderTargets(dev, w, h, "rgba8unorm", 1, { depthFormat: "depth32float", copyableDepth: true });

    try {
      // 1. Sprite atlas (white albedo + tilted normal map) illuminated by blue-ish point light
      const diffImg = { width: 2, height: 2, data: new Uint8Array(16).fill(255) };
      const nrmImg = { width: 2, height: 2, data: new Uint8Array([128, 128, 255, 255, 128, 128, 255, 255, 128, 128, 255, 255, 128, 128, 255, 255]) };
      const diffL = sprites.addAtlasLayer(diffImg, { srgb: true });
      const nrmL = sprites.addAtlasLayer(nrmImg, { srgb: false });
      sprites.uploadSprites([{ position: [0, 0, 0], width: 2.2, height: 2.2, diffuseLayer: diffL, normalLayer: nrmL, tint: [1, 1, 1, 1] }]);
      lights.setLights([{ kind: "point", position: [0, 0, 1.5], radius: 6, color: [0.2, 0.5, 1.0], intensity: 6 }]);

      const { env, basis } = makeEnv([0, 0, 3.5], [0, 0, 0]);
      sprites.update(env, basis, { mode: "2d", useLighting: true });

      const enc1 = device.createCommandEncoder();
      const rp1 = enc1.beginRenderPass({
        colorAttachments: [{ view: offscreen.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0.02, g: 0.02, b: 0.02, a: 1 } }],
        depthStencilAttachment: { view: targets.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
      });
      sprites.draw(rp1);
      rp1.end();
      device.queue.submit([enc1.finish()]);
      const spritePx = await readbackRgba(device, offscreen, w, h);
      const spCenter = samplePx(spritePx, w, 32, 32);
      expect(spCenter[2]).toBeGreaterThan(80); // blue point-lit sprite visible

      // Fail-fast on non-depth32float depth texture
      const encBad = dev.createCommandEncoder();
      expect(() => post.encode(encBad, {
        colorTexture: offscreen, depthTexture: badDepth, targetView: finalTex.createView(), width: w, height: h,
      })).toThrow(/depth32float/);
      encBad.finish();

      // 2. PostPass: clampPostResolution Retina safety, proportional small-budget clamp, and NaN guard
      const [cw, ch] = postMod.clampPostResolution(3456, 2234);
      expect(Math.ceil((cw * 4) / 256) * 64 * ch).toBeLessThanOrEqual(postMod.POST_MAX_PIXELS);
      expect(cw).toBeGreaterThan(1000);
      expect(postMod.clampPostResolution(1080, 1920, 1024)).toEqual([9, 16]);
      expect(postMod.clampPostResolution(Number.NaN, 100)).toEqual([1, 100]);
      const enc2 = dev.createCommandEncoder();
      post.encode(enc2, {
        colorTexture: offscreen,
        depthTexture: targets.depthTexture,
        targetView: finalTex.createView(),
        width: w,
        height: h,
        params: { outlineStrength: 0.9, bloomStrength: 0.3, pixelSize: 2, vignetteStrength: 0.25, hitFlash: 0.5 },
        shake: 0.2,
        timeSec: 1.5,
      });
      expect(() => post.encode(enc2, {
        colorTexture: offscreen, targetView: finalTex.createView(), width: w, height: h,
      })).toThrow(/twice/);
      device.queue.submit([enc2.finish()]);
      const postPx = await readbackRgba(device, finalTex, w, h);
      const postCenter = samplePx(postPx, w, 32, 32);
      expect(postCenter[0]).toBeGreaterThan(spCenter[0] + 15); // hitFlash boosted red channel

      // 3. HudPass: rounded rect + progress bar + circle + 8x8 bitmap text
      hud.clear();
      hud.addRect({ x: 2, y: 2, width: 20, height: 12, fill: [0.1, 0.8, 0.2, 1], cornerRadius: 2, border: [1, 1, 1, 1], borderWidth: 1 });
      hud.addProgressBar({ x: 2, y: 18, width: 40, height: 8, value: 0.5, fill: [1, 0.2, 0.2, 1], background: [0.1, 0.1, 0.1, 1] });
      hud.addCircle({ cx: 52, cy: 12, radius: 6, fill: [0.2, 0.3, 1, 1] });
      expect(hud.addText("HP", 4, 34, { color: [1, 1, 0.1, 1], scale: 2 })).toBe(2);
      hud.flush(w, h, 0);

      const enc3 = device.createCommandEncoder();
      const rp3 = enc3.beginRenderPass({
        colorAttachments: [{ view: finalTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      hud.draw(rp3);
      rp3.end();
      device.queue.submit([enc3.finish()]);
      const hudPx = await readbackRgba(device, finalTex, w, h);
      expect(samplePx(hudPx, w, 12, 8)[1]).toBeGreaterThan(150); // green rect
      expect(samplePx(hudPx, w, 10, 22)[0]).toBeGreaterThan(180); // red bar fill
      expect(samplePx(hudPx, w, 52, 12)[2]).toBeGreaterThan(180); // blue circle
      // Text "HP" rendered yellow pixels inside bounding box [4..36, 34..50]
      let yellowGlyphPixels = 0;
      for (let y = 34; y < 50; y++) {
        for (let x = 4; x < 36; x++) {
          const [r, g, b] = samplePx(hudPx, w, x, y);
          if (r > 180 && g > 180 && b < 120) yellowGlyphPixels++;
        }
      }
      expect(yellowGlyphPixels).toBeGreaterThan(20);
    } finally {
      destroyCoreRenderTargets(targets);
      badDepth.destroy();
      finalTex.destroy();
      offscreen.destroy();
      post.dispose();
      hud.dispose();
      sprites.dispose();
      lights.dispose();
    }
  });

  test("transactional init rollback on createBuffer fault leaks 0/0/0 GPU resources", async () => {
    if (!device || !server) throw new Error("Dawn unavailable");
    const dev = device;
    const pbrBankMod = await server.ssrLoadModule("/parts/pbr/material_bank.ts");
    const pbrPassMod = await server.ssrLoadModule("/parts/pbr/pass.ts");
    const litMod = await server.ssrLoadModule("/parts/lighting/lit_pbr.ts");
    const shadowMod = await server.ssrLoadModule("/parts/lighting/shadow.ts");
    const spriteMod = await server.ssrLoadModule("/parts/sprites/sprites.ts");
    const hudMod = await server.ssrLoadModule("/parts/ui/hud.ts");
    const postMod = await server.ssrLoadModule("/parts/post/post.ts");
    const megaBuf = makeFloorAndOccluderMegaBuf();
    const bank = pbrBankMod.createPbrMaterialBank(dev);
    const shadow = shadowMod.createShadowPass({ device: dev, megaBuf, mapSize: 128 });

    const origCreateBuffer = dev.createBuffer.bind(dev);
    let calls = 0;
    const faultDevice = new Proxy(dev, {
      get(target, prop) {
        if (prop === "createBuffer") {
          return (desc: GPUBufferDescriptor) => {
            calls++;
            if (calls === 3) throw new Error("Injected createBuffer fault");
            return origCreateBuffer(desc);
          };
        }
        const v: unknown = Reflect.get(target, prop, target);
        return typeof v === "function" ? v.bind(target) : v;
      },
    });

    try {
      calls = 0; expect(() => pbrPassMod.createPbrMeshPass({ device: faultDevice, format: "rgba8unorm", megaBuf, materialBank: bank, msaaCount: 1 })).toThrow(/Injected/);
      calls = 0; expect(() => litMod.createLitPbrMeshPass({ device: faultDevice, format: "rgba8unorm", megaBuf, materialBank: bank, shadowPass: shadow, msaaCount: 1 })).toThrow(/Injected/);
      calls = 0; expect(() => shadowMod.createShadowPass({ device: faultDevice, megaBuf, mapSize: 128 })).toThrow(/Injected/);
      calls = 0; expect(() => spriteMod.createSpritePass({ device: faultDevice, format: "rgba8unorm" })).toThrow(/Injected/);
      calls = 0; expect(() => hudMod.createHudPass({ device: faultDevice, format: "rgba8unorm" })).toThrow(/Injected/);
      calls = 0; expect(() => postMod.createPostPass({ device: faultDevice, format: "rgba8unorm" })).toThrow(/Injected/);
      // Caller-owned bank & shadow remain alive and usable after failed pass construction
      expect(bank.disposed).toBe(false);
      expect(shadow.disposed).toBe(false);
    } finally {
      shadow.dispose();
      bank.dispose();
    }
    expect(guard?.getStats()).toMatchObject({ liveBuffers: 0, liveTextures: 0, msaaStoreViolations: 0 });
  });
});
