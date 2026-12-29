// Unit, Wasm BRDF math, NTC codec, offline WGSL, and headless Dawn/Metal WebGPU tests
// for First-Principles Hull PBR (`parts/pbr/`): GGX energy conservation, Look Cartridges
// (pbr | toon | ps1 | pixel_25d), hull-ntc 51KB/99KB decode parity, GLB ingestion, and 0/0/0 leaks.

import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import {
  alignBytesPerRow,
  compileHullFile,
  installGpuLeakGuard,
  resolveHullBin,
  type DawnAdapterLike,
  type GpuLeakGuardHandle,
} from "@hull-lang/vite";
import { createServer, type ViteDevServer } from "vite";
import { buildMegaBuf } from "../../core/mesh/codec.ts";
import { parseGlbScene } from "../../core/mesh/glb_scene.ts";
import { computeCameraViewProj, mat4InvertInto } from "../../core/render/camera.ts";
import { createCoreRenderTargets, destroyCoreRenderTargets } from "../../core/render/targets.ts";
import { createSceneEnvironment } from "../../core/scene/environment.ts";
import {
  createConstantNtcMaterial,
  decodeNtcMaterial,
  encodeNtcMaterial,
  evaluateNtcMaterialCpu,
  float16ToFloat32,
  float32ToFloat16,
  NTC_INT4_BYTES,
  NTC_INT8_BYTES,
  NTC_MLP_PARAMS,
} from "../../parts/pbr/ntc_codec.ts";
import { buildGlb, f32, makeTestPng, u16 } from "../core/_glb_fixtures.ts";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
const DAWN_CANDIDATES = [
  ...(process.env.DAWN_WEBGPU_PATH ? [resolve(process.env.DAWN_WEBGPU_PATH)] : []),
  ...(process.env.HULL_DAWN_WEBGPU_PATH ? [resolve(process.env.HULL_DAWN_WEBGPU_PATH)] : []),
  resolve(ROOT, "node_modules/webgpu/index.js"),
  resolve(ROOT, "../examples/cosmos/node_modules/webgpu/index.js"),
];
const HAS_DAWN = DAWN_CANDIDATES.some((p) => existsSync(p));
const TEX_COPY_SRC = 0x01;
const TEX_RENDER_ATTACHMENT = 0x10;
const BUF_MAP_READ = 0x0001;
const BUF_COPY_DST = 0x0008;
const BUF_COPY_SRC = 0x0004;
const BUF_STORAGE = 0x0080;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isGpuDevice(v: unknown): v is GPUDevice {
  return isRecord(v) && "queue" in v && typeof v["createBuffer"] === "function" && typeof v["createTexture"] === "function";
}

function makeUnitQuadMegaBuf() {
  return buildMegaBuf([{
    name: "quad",
    positions: new Float32Array([
      -1, -1, 0, 1,
       1, -1, 0, 1,
       1,  1, 0, 1,
      -1,  1, 0, 1,
    ]),
    normals: new Float32Array([
      0, 0, 1, 0,
      0, 0, 1, 0,
      0, 0, 1, 0,
      0, 0, 1, 0,
    ]),
    uvsColors: new Float32Array([
      0, 0, 0, 0,
      1, 0, 0, 0,
      1, 1, 0, 0,
      0, 1, 0, 0,
    ]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  }]);
}

function makeGlbWithPbrTextures(): Uint8Array {
  const albedoPng = makeTestPng(2, 2, 6, new Uint8Array([
    240, 40, 40, 255,  240, 40, 40, 255,
    240, 40, 40, 255,  240, 40, 40, 255,
  ]), 0);
  const normalPng = makeTestPng(2, 2, 6, new Uint8Array([
    128, 128, 255, 255,  128, 128, 255, 255,
    128, 128, 255, 255,  128, 128, 255, 255,
  ]), 0);
  const ormPng = makeTestPng(2, 2, 6, new Uint8Array([
    255, 90, 20, 255,  255, 90, 20, 255,
    255, 90, 20, 255,  255, 90, 20, 255,
  ]), 0);

  const pos = f32([-1, -1, 0, 1, -1, 0, 0, 1, 0]);
  const nrm = f32([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const uv = f32([0, 0, 1, 0, 0.5, 1]);
  const idx = u16([0, 1, 2]);
  const chunks = [pos, nrm, uv, idx, albedoPng, normalPng, ormPng];
  const offsets: number[] = [];
  let cursor = 0;
  for (const c of chunks) {
    offsets.push(cursor);
    cursor = (cursor + c.byteLength + 3) & ~3;
  }
  const bin = new Uint8Array(cursor);
  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    const off = offsets[i];
    if (c && off !== undefined) bin.set(c, off);
  }
  return buildGlb({
    asset: { version: "2.0" },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: "tri", mesh: 0 }],
    meshes: [{
      name: "tri",
      primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }],
    }],
    materials: [{
      name: "red_metal",
      pbrMetallicRoughness: {
        baseColorFactor: [1, 1, 1, 1],
        metallicFactor: 0.8,
        roughnessFactor: 0.5,
        baseColorTexture: { index: 0 },
        metallicRoughnessTexture: { index: 2 },
      },
      normalTexture: { index: 1, scale: 1.0 },
      occlusionTexture: { index: 2, strength: 1.0 },
    }],
    textures: [{ source: 0 }, { source: 1 }, { source: 2 }],
    images: [
      { bufferView: 4, mimeType: "image/png" },
      { bufferView: 5, mimeType: "image/png" },
      { bufferView: 6, mimeType: "image/png" },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: offsets[0], byteLength: pos.byteLength },
      { buffer: 0, byteOffset: offsets[1], byteLength: nrm.byteLength },
      { buffer: 0, byteOffset: offsets[2], byteLength: uv.byteLength },
      { buffer: 0, byteOffset: offsets[3], byteLength: idx.byteLength },
      { buffer: 0, byteOffset: offsets[4], byteLength: albedoPng.byteLength },
      { buffer: 0, byteOffset: offsets[5], byteLength: normalPng.byteLength },
      { buffer: 0, byteOffset: offsets[6], byteLength: ormPng.byteLength },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: "VEC3", min: [-1, -1, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: "VEC3" },
      { bufferView: 2, componentType: 5126, count: 3, type: "VEC2" },
      { bufferView: 3, componentType: 5123, count: 3, type: "SCALAR" },
    ],
    buffers: [{ byteLength: bin.byteLength }],
  }, bin);
}

describe("parts/pbr pure math, NTC codec, and offline WGSL checks", () => {
  test("hull-ntc binary codec enforces exact 51 KB INT4 / 99 KB INT8 budgets and round-trips bit-exactly", () => {
    expect(NTC_INT4_BYTES).toBe(52_688);
    expect(NTC_INT8_BYTES).toBe(101_840);
    expect(NTC_MLP_PARAMS).toBe(1_736);

    for (const v of [0, 1, -1, 0.5, -0.25, 3.14159, 0.0001]) {
      const h = float32ToFloat16(v);
      expect(Math.abs(float16ToFloat32(h) - v)).toBeLessThan(0.01);
    }

    const blob4 = createConstantNtcMaterial({ albedo: [0.82, 0.24, 0.14], roughness: 0.35, metallic: 0.6, ao: 0.9 }, "int4");
    expect(blob4.byteLength).toBe(NTC_INT4_BYTES);
    const dec4 = decodeNtcMaterial(blob4);
    expect(dec4.mode).toBe("int4");
    expect(encodeNtcMaterial(dec4)).toEqual(blob4);
    const sample4 = evaluateNtcMaterialCpu(dec4, 0.5, 0.5);
    expect(sample4.albedo[0]).toBeCloseTo(0.82, 2);
    expect(sample4.albedo[1]).toBeCloseTo(0.24, 2);
    expect(sample4.albedo[2]).toBeCloseTo(0.14, 2);
    expect(sample4.roughness).toBeCloseTo(0.35, 2);
    expect(sample4.metallic).toBeCloseTo(0.6, 2);
    expect(sample4.ao).toBeCloseTo(0.9, 2);

    const blob8 = createConstantNtcMaterial({ albedo: [0.2, 0.7, 0.9], roughness: 0.25, metallic: 0.1 }, "int8");
    expect(blob8.byteLength).toBe(NTC_INT8_BYTES);
    expect(encodeNtcMaterial(decodeNtcMaterial(blob8))).toEqual(blob8);

    // Reject bad magic and truncated blobs
    const badMagic = blob4.slice();
    badMagic[0] = 0x00;
    expect(() => decodeNtcMaterial(badMagic)).toThrow(/magic/i);
    expect(() => decodeNtcMaterial(blob4.subarray(0, 100))).toThrow(/length/i);
  });

  test("Wasm-compiled parts/pbr/brdf.hull satisfies GGX NDF/Smith-G and Bayer 4x4 invariants", async () => {
    const tmpDir = mkdtempSync(join(tmpdir(), "hull-pbr-brdf-"));
    try {
      const harnessPath = join(tmpDir, "brdf_test.hull");
      copyFileSync(resolve(ROOT, "parts/pbr/brdf.hull"), join(tmpDir, "brdf.hull"));
      writeFileSync(harnessPath, [
        'use "./brdf.hull"',
        "hull Out[1] {",
        "  d_peak: f32",
        "  d_rough: f32",
        "  g_grazing: f32",
        "  g_normal: f32",
        "  bayer_00: f32",
        "  bayer_30: f32",
        "}",
        "pub action eval_all() {",
        "  Out.len = u32(1)",
        "  Out.d_peak[0] = pbr_d_ggx(1.0, 0.15)",
        "  Out.d_rough[0] = pbr_d_ggx(1.0, 0.9)",
        "  Out.g_grazing[0] = pbr_g_smith(0.1, 0.1, 0.5)",
        "  Out.g_normal[0] = pbr_g_smith(1.0, 1.0, 0.5)",
        "  Out.bayer_00[0] = pbr_bayer4x4(u32(0), u32(0))",
        "  Out.bayer_30[0] = pbr_bayer4x4(u32(0), u32(3))",
        "}",
      ].join("\n"), "utf8");
      const outDir = join(tmpDir, "out");
      mkdirSync(outDir, { recursive: true });
      const res = Bun.spawnSync([HULL_BIN, "build", harnessPath, "--target=wasm", "--format=esm", `--out=${outDir}`], {
        cwd: tmpDir, stdout: "pipe", stderr: "pipe",
      });
      expect(res.exitCode).toBe(0);
      const mod: unknown = await import(pathToFileURL(join(outDir, "program.js")).href);
      if (!isRecord(mod) || typeof mod["createProgram"] !== "function") throw new Error("Missing createProgram");
      const prog: unknown = mod["createProgram"]();
      if (!isRecord(prog) || !isRecord(prog["actions"]) || !isRecord(prog["tables"])) throw new Error("Invalid prog");
      const evalAll = prog["actions"]["eval_all"];
      if (typeof evalAll !== "function") throw new Error("Missing eval_all");
      evalAll();
      const out = prog["tables"]["Out"];
      if (!isRecord(out)) throw new Error("Missing Out table");
      const read0 = (k: string): number => {
        const col = out[k];
        return col instanceof Float32Array ? (col[0] ?? 0) : 0;
      };
      // Smooth surfaces have much sharper GGX NDF peak than rough surfaces
      expect(read0("d_peak")).toBeGreaterThan(read0("d_rough") * 10);
      // Smith G term stays bounded in (0, 1] and increases toward normal incidence
      expect(read0("g_grazing")).toBeGreaterThan(0);
      expect(read0("g_normal")).toBeGreaterThan(read0("g_grazing"));
      expect(read0("g_normal")).toBeLessThanOrEqual(1.0001);
      // Bayer 4x4 matrix returns exact 0/16 and 15/16 thresholds
      expect(read0("bayer_00")).toBeCloseTo(0 / 16, 5);
      expect(read0("bayer_30")).toBeCloseTo(15 / 16, 5);
      if (typeof prog["dispose"] === "function") prog["dispose"]();
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  test("parts/pbr/mesh_pbr.hull and parts/pbr/ntc.hull pass hull check --wgsl --json with 0 diagnostics", () => {
    const specs: ReadonlyArray<{ readonly rel: string; readonly target: "render" | "compute" }> = [
      { rel: "parts/pbr/mesh_pbr.hull", target: "render" },
      { rel: "parts/pbr/ntc.hull", target: "compute" },
    ];
    for (const s of specs) {
      const compiled = compileHullFile({ hullBin: HULL_BIN, root: ROOT, entryFile: resolve(ROOT, s.rel), target: s.target, check: true });
      const wgslPath = s.target === "compute" ? compiled.wgslComputePath : compiled.wgslRenderPath;
      expect(wgslPath).toBeTruthy();
      if (!wgslPath) continue;
      const proc = Bun.spawnSync([HULL_BIN, "check", "--wgsl", "--json", wgslPath], { cwd: ROOT, stdout: "pipe", stderr: "pipe" });
      expect(proc.exitCode).toBe(0);
      const parsed: unknown = JSON.parse(proc.stdout.toString());
      expect(isRecord(parsed) && parsed["ok"] === true).toBe(true);
      if (isRecord(parsed)) {
        expect(Array.isArray(parsed["diagnostics"]) ? parsed["diagnostics"].length : -1).toBe(0);
        if (s.target === "compute") {
          expect(parsed["enable_f16"]).toBe(true);
          expect(typeof parsed["workgroup_bytes"] === "number" && parsed["workgroup_bytes"] <= 16384).toBe(true);
        }
      }
    }
  });
});

describe.skipIf(!HAS_DAWN && process.env["HULL_REQUIRE_DAWN"] !== "1")(
  "Dawn/Metal headless WebGPU tests for parts/pbr",
  () => {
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
      if (isRecord(dawnMod["globals"])) {
        for (const [k, v] of Object.entries(dawnMod["globals"])) {
          if (!(k in globalThis)) Reflect.set(globalThis, k, v);
        }
      }
      const gpuRaw: unknown = dawnMod["create"]([]);
      keepDawnAlive = gpuRaw;
      expect(keepDawnAlive).toBeDefined();
      if (!isRecord(gpuRaw) || typeof gpuRaw["requestAdapter"] !== "function") throw new Error("Missing requestAdapter");
      const adapter: DawnAdapterLike | null = await Reflect.apply(gpuRaw["requestAdapter"], gpuRaw, []);
      if (!adapter) throw new Error("No Dawn adapter");
      const reqFeatures: string[] = [];
      if (adapter.features?.has("shader-f16")) reqFeatures.push("shader-f16");
      const devRaw: unknown = await adapter.requestDevice(reqFeatures.length > 0 ? { requiredFeatures: reqFeatures } : {});
      if (!isGpuDevice(devRaw)) throw new Error("Invalid Dawn device");
      device = devRaw;
      device.addEventListener("uncapturederror", (ev) => { ev.preventDefault(); gpuErrors.push(ev.error.message.trim()); });
      guard = installGpuLeakGuard(device);
      vite = await createServer({ root: ROOT, server: { middlewareMode: true }, logLevel: "error", appType: "custom" });
    }, 30_000);

    afterAll(async () => {
      await vite?.close();
      guard?.dispose();
      device?.destroy();
    });

    const assertZeroLeaks = (label: string): void => {
      expect(gpuErrors).toEqual([]);
      expect({ label, ...guard?.getStats() }).toMatchObject({ label, liveBuffers: 0, liveTextures: 0, msaaStoreViolations: 0 });
    };

    test("PbrMaterialBank ingests GLB materials/images, bakes NTC on GPU (f16), and renders all 4 Look Cartridges with 0/0/0 leaks", async () => {
      if (!device || !vite) throw new Error("Fixture unavailable");
      const dev = device;
      gpuErrors = [];
      const bankMod = await vite.ssrLoadModule("/parts/pbr/material_bank.ts");
      const passMod = await vite.ssrLoadModule("/parts/pbr/pass.ts");
      const ntcMod = await vite.ssrLoadModule("/parts/pbr/ntc.ts");

      const bank = bankMod["createPbrMaterialBank"](device, { label: "test-pbr", arraySize: 32, arrayLayers: 8 });
      const megaBuf = makeUnitQuadMegaBuf();
      const format: GPUTextureFormat = "rgba8unorm";
      const W = 96, H = 96;
      const rt = createCoreRenderTargets(device, W, H, format, 1);
      const colorTex = device.createTexture({ label: "pbr-out", size: [W, H, 1], format, usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC });
      const pbrPass = passMod["createPbrMeshPass"]({
        device, format, megaBuf, materialBank: bank, style: "pbr", msaaCount: 1, label: "test-pbr-pass",
      });
      try {
        // 1. Ingest real GLB scene with PNG albedo/normal/ORM textures
        const scene = parseGlbScene(makeGlbWithPbrTextures());
        const glbIds: readonly number[] = await bank.addGlbSceneMaterials(scene);
        expect(glbIds.length).toBe(1);
        expect(bank.albedoArrayView).not.toBeNull();
        expect(bank.normalArrayView).not.toBeNull();
        expect(bank.ormArrayView).not.toBeNull();

        // 2. Bake 51 KB INT4 hull-ntc material (on GPU if shader-f16 available, CPU fallback otherwise)
        const ntcBlob = ntcMod["createConstantNtcMaterial"]({ albedo: [0.25, 0.72, 0.85], roughness: 0.35, metallic: 0.15, ao: 0.95 }, "int4");
        const ntcMatId: number = bank.addNtcMaterial(ntcBlob, { width: 16, height: 16 });
        expect(ntcMatId).toBeGreaterThan(0);

        // 3. Verify GPU NTC decode parity when shader-f16 is active
        if (device.features.has("shader-f16")) {
          const dec = ntcMod["createNtcGpuDecoder"](device, { label: "ntc-parity" });
          const texTbl = (await vite.ssrLoadModule("/parts/pbr/ntc.hull?compute"))["GPU_TABLES"].PbrTexels;
          const outBuf = device.createBuffer({ label: "ntc-out", size: texTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST | BUF_COPY_SRC });
          const readBuf = device.createBuffer({ label: "ntc-read", size: 64, usage: BUF_MAP_READ | BUF_COPY_DST });
          try {
            const enc = device.createCommandEncoder({ label: "ntc-parity-enc" });
            dec.decodeIntoTexels(enc, ntcMod["decodeNtcMaterial"](ntcBlob), outBuf, { width: 8, height: 8, albedoOffset: 0, normalOffset: 64, ormOffset: 128 });
            enc.copyBufferToBuffer(outBuf, texTbl.columns.rgba.relOffset, readBuf, 0, 16);
            device.queue.submit([enc.finish()]);
            await readBuf.mapAsync(BUF_MAP_READ);
            const px = new Uint8Array(readBuf.getMappedRange().slice(0));
            readBuf.unmap();
            // Linear 0.25, 0.72, 0.85 -> sRGB ~ 136, 220, 237
            expect(px[0]).toBeGreaterThan(120);
            expect(px[1]).toBeGreaterThan(200);
            expect(px[2]).toBeGreaterThan(220);
          } finally {
            readBuf.destroy();
            outBuf.destroy();
            dec.dispose();
          }
        }

        // 4. Render all 4 Look Cartridges via runtime setStyle() and verify non-black + distinct styles
        const view = new Float32Array(16), proj = new Float32Array(16), vp = new Float32Array(16), inv = new Float32Array(16);
        computeCameraViewProj(view, proj, vp, {
          kind: "perspective", eyeX: 0, eyeY: 0.4, eyeZ: 2.6, targetX: 0, targetY: 0, targetZ: 0,
          fovRad: 0.9, aspect: 1, near: 0.1, far: 50,
        });
        mat4InvertInto(inv, vp);
        const env = createSceneEnvironment({
          preset: "daylight",
          viewProj: vp,
          invViewProj: inv,
          camPos: [0, 0.4, 2.6],
          lightingOverrides: { keyLight: { direction: [0.4, 0.6, 0.7], color: [1, 0.96, 0.9], intensity: 1.5 } },
        });

        const bpr = alignBytesPerRow(W * 4);
        const readCenter = async (style: "pbr" | "toon" | "ps1" | "pixel_25d", matId: number): Promise<readonly [number, number, number]> => {
          pbrPass.setStyle(style);
          pbrPass.update(env, { materialOverride: matId });
          const enc = dev.createCommandEncoder({ label: `pbr-${style}` });
          const pass = enc.beginRenderPass({
            colorAttachments: [{ view: colorTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
            depthStencilAttachment: { view: rt.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" },
          });
          pbrPass.draw(pass, "quad", 1, 0);
          pass.end();
          const rb = dev.createBuffer({ label: `rb-${style}`, size: bpr * H, usage: BUF_MAP_READ | BUF_COPY_DST });
          try {
            enc.copyTextureToBuffer({ texture: colorTex }, { buffer: rb, bytesPerRow: bpr, rowsPerImage: H }, { width: W, height: H, depthOrArrayLayers: 1 });
            dev.queue.submit([enc.finish()]);
            await rb.mapAsync(BUF_MAP_READ);
            const data = new Uint8Array(rb.getMappedRange());
            const o = Math.floor(H / 2) * bpr + Math.floor(W / 2) * 4;
            const rgb: readonly [number, number, number] = [data[o] ?? 0, data[o + 1] ?? 0, data[o + 2] ?? 0];
            rb.unmap();
            return rgb;
          } finally {
            rb.destroy();
          }
        };

        const matId = glbIds[0] ?? 1;
        const pbrRgb = await readCenter("pbr", matId);
        const toonRgb = await readCenter("toon", matId);
        const ps1Rgb = await readCenter("ps1", matId);
        const px25Rgb = await readCenter("pixel_25d", matId);
        const ntcRgb = await readCenter("pbr", ntcMatId);
        expect(gpuErrors).toEqual([]);

        // GLB red texture renders visibly red across all styles; NTC cyan-blue renders visibly blue/green
        expect(pbrRgb[0]).toBeGreaterThan(pbrRgb[2] + 30);
        expect(toonRgb[0]).toBeGreaterThan(toonRgb[2] + 30);
        expect(ps1Rgb[0]).toBeGreaterThan(ps1Rgb[2] + 30);
        expect(px25Rgb[0]).toBeGreaterThan(px25Rgb[2] + 30);
        expect(ntcRgb[2]).toBeGreaterThan(ntcRgb[0] + 20);
        // Styles differ visually
        expect(pbrRgb).not.toEqual(toonRgb);
      } finally {
        colorTex.destroy();
        pbrPass.dispose();
        bank.dispose();
        destroyCoreRenderTargets(rt);
      }
      assertZeroLeaks("parts-pbr-full");
    }, 30_000);
  },
);
