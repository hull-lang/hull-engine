// Unit, shader, pure-TS PNG, budget cooker, and headless Dawn GPU tests for `core/assets/`.

import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { inflateSync } from "node:zlib";
import { createRenderBindGroup } from "@hull-lang/sdk";
import { compileHullFile, requestDawnDevice, resolveHullBin, type DawnAdapterLike, type GpuLeakGuardHandle } from "@hull-lang/vite";
import { createServer, type ViteDevServer } from "vite";
import { createAssetCatalog, defineAsset, type AssetPosePass, type AssetPoseRenderContext } from "../../core/assets/catalog.ts";
import { cookAssets, CookBudgetError, emitAssetsDts, emitAssetsJs } from "../../core/assets/cook.ts";
import { encodeRgbaPng } from "../../core/assets/png.ts";
import { diffRgbaFrames, packContactSheetRgba } from "../../core/assets/sheet.ts";
import { packTurntableUniforms } from "../../core/assets/turntable_math.ts";
import type { MegaBufMeshInput } from "../../core/mesh/codec.ts";
import { installCoreGpuLeakGuard } from "../../core/render/graph.ts";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN = process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
const DAWN_CANDIDATES = [
  ...(process.env.DAWN_WEBGPU_PATH ? [resolve(process.env.DAWN_WEBGPU_PATH)] : []),
  resolve(ROOT, "node_modules/webgpu/index.js"),
  resolve(ROOT, "../hull-cosmos/node_modules/webgpu/index.js"),
];
const HAS_DAWN_MODULE = DAWN_CANDIDATES.some((p) => existsSync(p));
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const packColorU32 = (r: number, g: number, b: number, a = 254): number =>
  ((((a & 127) === 127 ? (a & 255) - 1 : a & 255) << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0;

function makeBoxMesh(name: string, sx: number, sy: number, sz: number, yMin = 0, ox = 0): MegaBufMeshInput {
  const hx = sx * 0.5, hz = sz * 0.5, y0 = yMin, y1 = yMin + sy;
  const faces: ReadonlyArray<readonly [readonly [number, number, number], number, readonly (readonly [number, number, number])[]]> = [
    [[0, 0, 1], packColorU32(230, 56, 48), [[-hx, y0, hz], [hx, y0, hz], [hx, y1, hz], [-hx, y1, hz]]],
    [[0, 0, -1], packColorU32(48, 210, 110), [[hx, y0, -hz], [-hx, y0, -hz], [-hx, y1, -hz], [hx, y1, -hz]]],
    [[1, 0, 0], packColorU32(44, 118, 236), [[hx, y0, hz], [hx, y0, -hz], [hx, y1, -hz], [hx, y1, hz]]],
    [[-1, 0, 0], packColorU32(235, 190, 44), [[-hx, y0, -hz], [-hx, y0, hz], [-hx, y1, hz], [-hx, y1, -hz]]],
    [[0, 1, 0], packColorU32(228, 232, 240), [[-hx, y1, hz], [hx, y1, hz], [hx, y1, -hz], [-hx, y1, -hz]]],
    [[0, -1, 0], packColorU32(90, 96, 108), [[-hx, y0, -hz], [hx, y0, -hz], [hx, y0, hz], [-hx, y0, hz]]],
  ];
  const positions = new Float32Array(96), normals = new Float32Array(96), uvsColors = new Float32Array(96);
  const uvcWords = new Uint32Array(uvsColors.buffer), indices = new Uint32Array(36);
  for (let f = 0; f < 6; f++) {
    const face = faces[f];
    if (!face) continue;
    const [n, col, verts] = face;
    for (let k = 0; k < 4; k++) {
      const vi = (f * 4 + k) * 4, pt = verts[k] ?? [0, 0, 0];
      positions.set([pt[0] + ox, pt[1], pt[2], 1], vi);
      normals.set([n[0], n[1], n[2], 0], vi);
      uvsColors[vi] = k === 1 || k === 2 ? 1 : 0; uvsColors[vi + 1] = k >= 2 ? 1 : 0; uvcWords[vi + 2] = col;
    }
    const b = f * 4;
    indices.set([b, b + 1, b + 2, b, b + 2, b + 3], f * 6);
  }
  return { name, positions, normals, uvsColors, indices };
}

function makeTriGlb(extra?: { readonly extraPrim?: boolean; readonly withImage?: boolean; readonly mode?: number; readonly translateY?: number }): Uint8Array<ArrayBuffer> {
  const bin = new Uint8Array(new ArrayBuffer(80)), dv = new DataView(bin.buffer);
  const pts = [[-0.5, 0, 0, 0, 0, 1], [0.5, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 1]];
  for (let i = 0; i < 3; i++) for (let c = 0; c < 6; c++) dv.setFloat32(i * 24 + c * 4, pts[i]?.[c] ?? 0, true);
  dv.setUint16(72, 0, true); dv.setUint16(74, 1, true); dv.setUint16(76, 2, true);
  const prim = { attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, ...(extra?.mode !== undefined ? { mode: extra.mode } : {}) };
  const jsonRaw = new TextEncoder().encode(JSON.stringify({
    asset: { version: "2.0" },
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 72, byteStride: 24 }, { buffer: 0, byteOffset: 72, byteLength: 6 }],
    accessors: [{ bufferView: 0, byteOffset: 0, componentType: 5126, count: 3, type: "VEC3" }, { bufferView: 0, byteOffset: 12, componentType: 5126, count: 3, type: "VEC3" }, { bufferView: 1, byteOffset: 0, componentType: 5123, count: 3, type: "SCALAR" }],
    meshes: [{ name: "banner", primitives: extra?.extraPrim ? [prim, prim] : [prim] }],
    ...(extra?.translateY !== undefined ? { nodes: [{ mesh: 0, translation: [0, extra.translateY, 0] }] } : {}),
    ...(extra?.withImage ? { images: [{ mimeType: "image/jpeg", uri: "data:image/jpeg;base64,/9j/4AAQ" }] } : {}),
  }));
  const jsonPad = (jsonRaw.byteLength + 3) & ~3, binPad = (bin.byteLength + 3) & ~3, total = 28 + jsonPad + binPad;
  const out = new Uint8Array(new ArrayBuffer(total)), hdr = new DataView(out.buffer);
  hdr.setUint32(0, 0x46546c67, true); hdr.setUint32(4, 2, true); hdr.setUint32(8, total, true); hdr.setUint32(12, jsonPad, true); hdr.setUint32(16, 0x4e4f534a, true);
  out.set(jsonRaw, 20); out.fill(0x20, 20 + jsonRaw.byteLength, 20 + jsonPad);
  hdr.setUint32(20 + jsonPad, binPad, true); hdr.setUint32(24 + jsonPad, 0x004e4942, true); out.set(bin, 28 + jsonPad);
  return out;
}

describe("AssetCatalog, fail-closed cooker, contact sheet & pure-TS PNG", () => {
  test("defineAsset & createAssetCatalog resolve procedural/GLB/adapter and reject multi-prim, non-tri, node transforms, bad poses", () => {
    const glb = makeTriGlb();
    const catalog = createAssetCatalog([
      defineAsset({
        id: "crate", source: { kind: "procedural", mesh: makeBoxMesh("crate", 1.2, 1.0, 0.8) },
        materials: ["wood_painted"], tags: ["prop", "static"],
        colliders: [{ name: "UCX_crate", kind: "box", center: [0, 0.5, 0], halfExtents: [0.6, 0.5, 0.4] }],
      }),
      defineAsset({ id: "flag", source: { kind: "glb", bytes: glb }, animations: ["wind_idle"], materials: ["cloth"], tags: ["prop"] }),
      defineAsset({
        id: "hero",
        source: {
          kind: "glb", bytes: glb.buffer,
          adapter: (_b, id) => ({ mesh: makeBoxMesh(id, 0.8, 1.8, 0.5), animations: ["idle", "run"], materials: ["hero_suit"], textureMaxDim: 512 }),
        },
        poses: [{ name: "idle", clip: "idle", timeSec: 0 }, { name: "run", clip: "run", timeSec: 0.3 }],
        tags: ["character"],
      }),
    ]);
    expect([catalog.size, catalog.has("crate"), catalog.has("missing")]).toEqual([3, true, false]);
    expect(catalog.get("flag").mesh.indices.length).toBe(3);
    expect(catalog.get("hero").animations).toEqual(["idle", "run"]);
    expect(catalog.byTag("prop").map((a) => a.id)).toEqual(["crate", "flag"]);
    expect(() => createAssetCatalog([{ id: "raw_bad", source: { kind: "procedural", mesh: makeBoxMesh("a", 1, 1, 1) }, poses: [{ name: "x" }, { name: "x" }] }])).toThrow(/duplicate pose name/);
    const mpCat = createAssetCatalog([defineAsset({ id: "mp", source: { kind: "glb", bytes: makeTriGlb({ extraPrim: true }) } })]);
    const xfCat = createAssetCatalog([defineAsset({ id: "xform", source: { kind: "glb", bytes: makeTriGlb({ translateY: 5 }) } })]);
    expect([mpCat.get("mp").mesh.indices.length, xfCat.get("xform").mesh.positions[1]]).toEqual([6, 5]);
    expect(() => createAssetCatalog([defineAsset({ id: "lines", source: { kind: "glb", bytes: makeTriGlb({ mode: 1 }) } })])).toThrow(/TRIANGLES|primitive mode/i);
    expect(() => createAssetCatalog([defineAsset({ id: "mp_leg", source: { kind: "glb", bytes: makeTriGlb({ extraPrim: true }), parseOptions: { meshIndex: 0 } } })])).toThrow(/2 primitives/);
    expect(() => createAssetCatalog([defineAsset({ id: "dup", source: { kind: "procedural", mesh: makeBoxMesh("a", 1, 1, 1) } }), defineAsset({ id: "dup", source: { kind: "procedural", mesh: makeBoxMesh("b", 1, 1, 1) } })])).toThrow(/duplicate asset id/);
  });

  test("cookAssets enforces fail-closed budgets (NaN, UVs, colliders, raw+adapter GLB textures) and emits matching JS + .d.ts", () => {
    const good = defineAsset({
      id: "crate_a", source: { kind: "procedural", mesh: makeBoxMesh("crate_a", 2.0, 1.0, 1.0, 0.0) },
      animations: ["idle", "open"], materials: ["oak", "iron"],
      colliders: [{ name: "UCX_crate_a", kind: "box", center: [0, 0.5, 0], halfExtents: [1, 0.5, 0.5] }],
      textureMaxDim: 512,
    });
    const cooked = cookAssets([good], { maxTriangles: 64, maxVertices: 64, maxBoundsExtent: 4.0, groundingMinY: 0.0, groundingTolerance: 0.01, maxTextureDim: 1024 });
    expect([cooked.manifest.format, cooked.manifest.assets[0]?.triangleCount, cooked.megaBuf.manifest.totalVertices]).toEqual(["hull-assets-v1", 12, 24]);
    expect(cooked.dts).toContain('readonly "crate_a": 0;');
    expect(cooked.dts).toContain("export type AssetId = keyof typeof ASSET_IDS;");
    expect(cooked.dts).not.toMatch(/\bany\b/);
    expect(cooked.js).toContain('["crate_a"]: 0');
    expect(emitAssetsJs({ ...cooked.manifest, materialNames: ["__proto__"] })).toContain('["__proto__"]: 0');
    expect(emitAssetsDts({ ...cooked.manifest, animationNames: [], materialNames: [] })).toContain("export type AnimId = never;");

    expect(() => cookAssets([good], { maxTriangles: 8 })).toThrow(CookBudgetError);
    expect(() => cookAssets([good], { maxVertices: 16 })).toThrow(CookBudgetError);
    expect(() => cookAssets([good], { maxTextureDim: 256 })).toThrow(/maxTextureDim/);
    expect(() => cookAssets([good], { maxTriangles: Number.NaN })).toThrow(RangeError);
    expect(() => cookAssets([good], { groundingTolerance: Number.NaN })).toThrow(RangeError);
    const texGlb = makeTriGlb({ withImage: true });
    expect(() => cookAssets([defineAsset({ id: "tg", source: { kind: "glb", bytes: texGlb } })], { maxTextureDim: 256 })).toThrow(/textureMaxDim is unknown/);
    expect(() => cookAssets([defineAsset({ id: "tg0", source: { kind: "glb", bytes: texGlb }, textureMaxDim: 0 })], { maxTextureDim: 256 })).toThrow(/must be finite >= 1/);
    expect(() => cookAssets([defineAsset({ id: "tg0m", source: { kind: "glb", bytes: texGlb, adapter: (_b, id) => ({ mesh: makeBoxMesh(id, 1, 1, 1), textureMaxDim: 0 }) }, textureMaxDim: 512 })], { maxTextureDim: 1024 })).toThrow(/must be finite >= 1/);
    expect(() => cookAssets([defineAsset({ id: "tga", source: { kind: "glb", bytes: texGlb, adapter: (_b, id) => ({ mesh: makeBoxMesh(id, 1, 1, 1) }) } })], { maxTextureDim: 256 })).toThrow(/textureMaxDim is unknown/);
    expect(() => cookAssets([defineAsset({ id: "float", source: { kind: "procedural", mesh: makeBoxMesh("f", 1, 1, 1, 0.25) } })], { groundingMinY: 0, groundingTolerance: 0.02 })).toThrow(/groundingMinY/);
    expect(() => cookAssets([defineAsset({ id: "giant", source: { kind: "procedural", mesh: makeBoxMesh("g", 20, 1, 1, 0) } })], { maxBoundsExtent: 10 })).toThrow(/maxBoundsExtent/);
    expect(() => cookAssets([defineAsset({ id: "bc", source: { kind: "procedural", mesh: makeBoxMesh("bc", 1, 1, 1) }, colliders: [{ name: "b", kind: "box", center: [Number.NaN, 0, 0], halfExtents: [1, -1, 1] }] })])).toThrow(/invalidCollider/);
    const zeroN = makeBoxMesh("zn", 1, 1, 1, 0); zeroN.normals.fill(0, 0, 3);
    expect(() => cookAssets([defineAsset({ id: "zn", source: { kind: "procedural", mesh: zeroN } })])).toThrow(/invalidNormal/);
    const nanUv = makeBoxMesh("nu", 1, 1, 1, 0); nanUv.uvsColors[0] = Number.NaN;
    expect(() => cookAssets([defineAsset({ id: "nu", source: { kind: "procedural", mesh: nanUv } })])).toThrow(/invalidUv/);
  });

  test("packContactSheetRgba & pure-TS encodeRgbaPng emit valid PNG signature, IHDR, and zlib scanlines", () => {
    const mkTile = (w: number, h: number, r: number, g: number, b: number) => { const rgba = new Uint8Array(w * h * 4); for (let i = 0; i < rgba.length; i += 4) { rgba[i] = r; rgba[i + 1] = g; rgba[i + 2] = b; rgba[i + 3] = 255; } return { width: w, height: h, rgba }; };
    const sheet = packContactSheetRgba([mkTile(16, 12, 220, 40, 30), mkTile(16, 12, 30, 120, 230)], { columns: 2, padding: 2 });
    expect([sheet.width, sheet.height]).toEqual([38, 16]);
    const o0 = (2 * sheet.width + 2) * 4, o1 = (2 * sheet.width + 20) * 4;
    expect([sheet.rgba[o0], sheet.rgba[o0 + 1], sheet.rgba[o0 + 2], sheet.rgba[o1], sheet.rgba[o1 + 1], sheet.rgba[o1 + 2]]).toEqual([220, 40, 30, 30, 120, 230]);
    const bigW = 160, bigH = 120, bigRgba = new Uint8Array(bigW * bigH * 4);
    for (let i = 0; i < bigRgba.length; i += 4) { bigRgba[i] = (i >>> 2) & 255; bigRgba[i + 1] = 100; bigRgba[i + 2] = 180; bigRgba[i + 3] = 255; }
    const png = encodeRgbaPng(bigRgba, bigW, bigH);
    expect(Array.from(png.subarray(0, 8))).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
    const dv = new DataView(png.buffer, png.byteOffset, png.byteLength);
    expect([dv.getUint32(16, false), dv.getUint32(20, false), png[24], png[25]]).toEqual([bigW, bigH, 8, 6]);
    const inflated = inflateSync(png.subarray(41, 41 + dv.getUint32(33, false)));
    expect(inflated.byteLength).toBe(bigH * (1 + bigW * 4));
    expect(Array.from(inflated.subarray(0, 5))).toEqual([0, 0, 100, 180, 255]);
  });

  test("hull check core/assets/turntable.hull passes with 0 errors/warnings and dist/types has zero .hull?", () => {
    const chk = Bun.spawnSync([HULL_BIN, "check", "--json", "core/assets/turntable.hull"], { cwd: ROOT, stdout: "pipe", stderr: "pipe" });
    expect(chk.exitCode).toBe(0);
    const parsed: unknown = JSON.parse(chk.stdout.toString());
    expect(isRecord(parsed) && parsed["ok"] === true && Array.isArray(parsed["diagnostics"]) && parsed["diagnostics"].length === 0).toBe(true);
    const compiled = compileHullFile({ hullBin: HULL_BIN, root: ROOT, entryFile: resolve(ROOT, "core/assets/turntable.hull"), target: "render", check: true });
    expect(compiled.wgslRenderPath).toBeTruthy();
    if (compiled.wgslRenderPath) {
      const wgslChk = Bun.spawnSync([HULL_BIN, "check", "--wgsl", "--json", compiled.wgslRenderPath], { cwd: ROOT, stdout: "pipe", stderr: "pipe" });
      expect(wgslChk.exitCode).toBe(0);
      const wj: unknown = JSON.parse(wgslChk.stdout.toString());
      expect(isRecord(wj) && wj["ok"] === true && Array.isArray(wj["diagnostics"]) && wj["diagnostics"].length === 0).toBe(true);
    }
    const dtsPath = resolve(ROOT, "dist/types/core/assets/turntable.d.ts");
    expect(existsSync(dtsPath)).toBe(true);
    expect(readFileSync(dtsPath, "utf8")).not.toContain(".hull?");
  });
});

interface DawnProvider { requestAdapter(): Promise<DawnAdapterLike | null>; }
let keepDawnAlive: DawnProvider | null = null, sharedDevice: GPUDevice | null = null;
let sharedGuard: GpuLeakGuardHandle | null = null, sharedVite: ViteDevServer | null = null;
let gpuErrors: string[] = [];
const isGpuDevice = (v: unknown): v is GPUDevice =>
  isRecord(v) && "queue" in v && typeof v["createBuffer"] === "function" && typeof v["createTexture"] === "function";

async function acquireDawnDevice(): Promise<GPUDevice> {
  let mod: unknown = null;
  for (const p of DAWN_CANDIDATES) if (existsSync(p)) { mod = await import(pathToFileURL(p).href); break; }
  if (!isRecord(mod) || typeof mod["create"] !== "function") throw new Error("Dawn webgpu package unavailable");
  if (isRecord(mod["globals"])) for (const [k, v] of Object.entries(mod["globals"])) if (!(k in globalThis)) Reflect.set(globalThis, k, v);
  const gpuRaw: unknown = mod["create"]([]);
  if (!isRecord(gpuRaw) || typeof gpuRaw["requestAdapter"] !== "function") throw new Error("Dawn missing requestAdapter");
  const reqAdapter = gpuRaw["requestAdapter"];
  keepDawnAlive = { requestAdapter: () => reqAdapter.call(gpuRaw) };
  const adapter = await keepDawnAlive.requestAdapter();
  if (!adapter) throw new Error("Dawn adapter unavailable");
  const dev = await requestDawnDevice(adapter);
  if (!isGpuDevice(dev)) throw new Error("Dawn device invalid");
  return dev;
}

function assertZeroLeaks(label: string): void {
  expect(gpuErrors).toEqual([]);
  const s = sharedGuard?.getStats();
  expect(s).toBeDefined();
  if (s) expect({ label, t: s.liveTextures, b: s.liveBuffers, m: s.msaaStoreViolations }).toEqual({ label, t: 0, b: 0, m: 0 });
}

describe.skipIf(!HAS_DAWN_MODULE && process.env.HULL_REQUIRE_DAWN !== "1")(
  "Dawn headless WebGPU Studio Turntable & Pose Sheet verification",
  () => {
    beforeAll(async () => {
      process.env.HULL_BIN = HULL_BIN;
      sharedDevice = await acquireDawnDevice();
      sharedDevice.addEventListener("uncapturederror", (ev) => { ev.preventDefault(); gpuErrors.push(ev.error.message.trim()); });
      sharedGuard = installCoreGpuLeakGuard(sharedDevice);
      sharedVite = await createServer({ root: ROOT, server: { middlewareMode: true }, logLevel: "error", appType: "custom" });
    }, 30_000);
    afterAll(async () => {
      await sharedVite?.close(); sharedGuard?.dispose(); sharedDevice?.destroy();
      sharedVite = null; sharedGuard = null; sharedDevice = null;
    });

    test("4-view turntable frames off-origin & tiny props cleanly, measures asset-only coverage, skips floor below, checks formats & NaN", async () => {
      if (!sharedDevice || !sharedVite) throw new Error("Dawn fixture unavailable");
      gpuErrors = [];
      const ttMod = await sharedVite.ssrLoadModule("/core/assets/turntable.ts");
      const asset = defineAsset({ id: "asym_box", source: { kind: "procedural", mesh: makeBoxMesh("asym_box", 2.4, 1.2, 0.6, 0.0) } });
      const sheet = await ttMod["renderAssetSheet"](sharedDevice, asset, { tileWidth: 128, tileHeight: 128, msaaCount: 4 });
      expect(sheet.tiles.map((t: { readonly label: string }) => t.label)).toEqual(["front", "hero_3q", "side", "rear_top"]);
      for (const tile of sheet.tiles) expect([tile.coverage.foregroundPixels > 200, tile.coverage.touchesBorder, tile.rgba[3]]).toEqual([true, false, 255]);
      expect(diffRgbaFrames(sheet.tiles[0].rgba, sheet.tiles[2].rgba, 8).diffPixels).toBeGreaterThan(400);
      expect(Array.from(sheet.png().subarray(0, 8))).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);

      const frontOpt = { tileWidth: 64, tileHeight: 64, views: [{ name: "front", yawRad: 0, pitchRad: 0.15 }] };
      const empty = defineAsset({ id: "e", source: { kind: "procedural", mesh: { name: "e", positions: new Float32Array(12), normals: new Float32Array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]), uvsColors: new Float32Array(12), indices: new Uint32Array([0, 0, 0]) } } });
      const offOrigin = defineAsset({ id: "off", source: { kind: "procedural", mesh: makeBoxMesh("off", 1, 1, 1, 0, 20) } });
      const tinyProp = defineAsset({ id: "tiny", source: { kind: "procedural", mesh: makeBoxMesh("tiny", 0.05, 0.05, 0.05, 0) } });
      const emptySheet = await ttMod["renderAssetSheet"](sharedDevice, empty, frontOpt);
      const offSheet = await ttMod["renderAssetSheet"](sharedDevice, offOrigin, frontOpt);
      const tinySheet = await ttMod["renderAssetSheet"](sharedDevice, tinyProp, frontOpt);
      const underSheet = await ttMod["renderAssetSheet"](sharedDevice, asset, { tileWidth: 64, tileHeight: 64, views: [{ name: "below", yawRad: 0, pitchRad: -0.5 }] });
      const srgbSheet = await ttMod["renderAssetSheet"](sharedDevice, asset, { ...frontOpt, format: "rgba8unorm-srgb" });
      expect([emptySheet.tiles[0].coverage.foregroundPixels, emptySheet.tiles[0].coverage.touchesBorder]).toEqual([0, false]);
      expect(offSheet.tiles[0].coverage.foregroundPixels).toBeGreaterThan(600);
      expect(tinySheet.tiles[0].coverage.foregroundPixels).toBeGreaterThan(600);
      expect(underSheet.tiles[0].coverage.foregroundPixels).toBeGreaterThan(600);
      expect([srgbSheet.tiles[0].coverage.foregroundPixels > 100, srgbSheet.tiles[0].coverage.touchesBorder]).toEqual([true, false]);
      await expect(ttMod["renderAssetSheet"](sharedDevice, asset, { format: "bgra8unorm" })).rejects.toThrow(/unsupported format/);
      await expect(ttMod["renderAssetSheet"](sharedDevice, asset, { fovRad: Number.NaN })).rejects.toThrow(RangeError);
      assertZeroLeaks("turntable-static-and-coverage");
    }, 30_000);

    test("multi-pose sheet, concurrent validation scope isolation, dispose error propagation & fault rollback with 0/0/0 leaks", async () => {
      if (!sharedDevice || !sharedVite) throw new Error("Dawn fixture unavailable");
      gpuErrors = [];
      const ttMod = await sharedVite.ssrLoadModule("/core/assets/turntable.ts");
      const hs = await sharedVite.ssrLoadModule("/core/assets/turntable.hull?render");
      const animated = defineAsset({
        id: "rigged_prop", source: { kind: "procedural", mesh: makeBoxMesh("rigged_prop", 1.0, 1.4, 0.7, 0.0) },
        poses: [{ name: "idle", timeSec: 0, params: { liftY: 0, tint: 0 } }, { name: "jump", timeSec: 0.5, params: { liftY: 0.55, tint: 1 } }],
        createPosePass: (ctx: AssetPoseRenderContext): AssetPosePass => {
          const owned: GPUBuffer[] = [];
          try {
            const sizes = hs["STRUCT_SIZES"], eps = hs["ENTRY_POINTS"], ebs = hs["ENTRY_BINDINGS"], tbls = hs["GPU_TABLES"];
            const uBuf = ctx.device.createBuffer({ label: "pose-u", size: sizes.TurntableUniformsUniform, usage: 0x48 });
            const vBuf = ctx.device.createBuffer({ label: "pose-v", size: sizes.TurntableVertsSlab, usage: 0x88 });
            const iBuf = ctx.device.createBuffer({ label: "pose-i", size: sizes.TurntableIndicesSlab, usage: 0x88 });
            owned.push(uBuf, vBuf, iBuf);
            const mod = ctx.device.createShaderModule({ label: "pose-mod", code: hs["default"] });
            const pipe = ctx.device.createRenderPipeline({
              label: "pose-pipe", layout: "auto",
              vertex: { module: mod, entryPoint: eps.vs_turntable_mesh }, fragment: { module: mod, entryPoint: eps.fs_turntable_mesh, targets: [{ format: ctx.format }] },
              primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: { format: ctx.depthFormat, depthWriteEnabled: true, depthCompare: "less" },
              multisample: { count: ctx.sampleCount },
            });
            const bg = createRenderBindGroup(ctx.device, pipe, ebs.vs_turntable_mesh, ebs.fs_turntable_mesh, 0, { _tbl_TurntableUniforms: uBuf, _tbl_TurntableVerts: vBuf, _tbl_TurntableIndices: iBuf });
            const vc = tbls.TurntableVerts.columns, ic = tbls.TurntableIndices.columns;
            ctx.device.queue.writeBuffer(vBuf, vc.norm.relOffset, ctx.megaBuf.normals.buffer, ctx.megaBuf.normals.byteOffset, ctx.megaBuf.normals.byteLength);
            ctx.device.queue.writeBuffer(iBuf, ic.idx.relOffset, ctx.megaBuf.indices.buffer, ctx.megaBuf.indices.byteOffset, ctx.megaBuf.indices.byteLength);
            const scratch = new Float32Array(sizes.TurntableUniformsUniform / 4);
            const dPos = new Float32Array(ctx.megaBuf.positions.length), dUvc = new Float32Array(ctx.megaBuf.uvsColors.length), uvcW = new Uint32Array(dUvc.buffer);
            return {
              update(f) {
                const lift = f.pose.params?.["liftY"] ?? 0, col = (f.pose.params?.["tint"] ?? 0) > 0.5 ? packColorU32(45, 225, 240) : packColorU32(235, 95, 45);
                dPos.set(ctx.megaBuf.positions); dUvc.set(ctx.megaBuf.uvsColors);
                for (let i = 0; i < ctx.mesh.vertexCount; i++) { dPos[i * 4 + 1] = (ctx.megaBuf.positions[i * 4 + 1] ?? 0) + lift; uvcW[i * 4 + 2] = col; }
                ctx.device.queue.writeBuffer(vBuf, vc.pos.relOffset, dPos.buffer, dPos.byteOffset, dPos.byteLength);
                ctx.device.queue.writeBuffer(vBuf, vc.uvc.relOffset, dUvc.buffer, dUvc.byteOffset, dUvc.byteLength);
                packTurntableUniforms(scratch, {
                  viewProj: f.viewProj, camPos: f.camPos, target: f.target, boundsRadius: f.boundsRadius, groundY: ctx.mesh.aabbMin[1],
                  vertexOffset: 0, indexOffset: 0, isSrgbTarget: !f.encodeSrgb, exposure: 1.08,
                  floorRadius: Math.max(f.boundsRadius * 1.45, 1e-3), studioBgLinear: [0.055, 0.068, 0.09],
                });
                ctx.device.queue.writeBuffer(uBuf, 0, scratch.buffer, scratch.byteOffset, scratch.byteLength);
              },
              draw(pass) { pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(ctx.mesh.indexCount, 1, 0, 0); },
              dispose() { for (const b of owned) b.destroy(); },
            };
          } catch (err) { for (const b of owned) b.destroy(); throw err; }
        },
      });
      const sheet = await ttMod["renderAssetSheet"](sharedDevice, animated, { tileWidth: 128, tileHeight: 128, msaaCount: 4 });
      expect(sheet.tiles.length).toBe(2);
      expect(diffRgbaFrames(sheet.tiles[0].rgba, sheet.tiles[1].rgba, 8).diffPixels).toBeGreaterThan(300);

      await expect(ttMod["renderAssetSheet"](sharedDevice, defineAsset({ id: "pnp", source: { kind: "procedural", mesh: makeBoxMesh("pnp", 1, 1, 1) }, poses: [{ name: "idle" }] }), { tileWidth: 64, tileHeight: 64 })).rejects.toThrow(/without createPosePass/);
      const brokenPose = defineAsset({
        id: "bad_wgsl", source: { kind: "procedural", mesh: makeBoxMesh("bw", 1, 1, 1) }, poses: [{ name: "idle" }],
        createPosePass: (ctx) => {
          const m = ctx.device.createShaderModule({ code: "not valid wgsl {" });
          const p = ctx.device.createRenderPipeline({
            layout: "auto", vertex: { module: m, entryPoint: "vs" }, fragment: { module: m, entryPoint: "fs", targets: [{ format: ctx.format }] },
            depthStencil: { format: ctx.depthFormat, depthWriteEnabled: true, depthCompare: "less" }, multisample: { count: ctx.sampleCount },
          });
          return { update() {}, draw(pass) { pass.setPipeline(p); pass.draw(3); }, dispose() {} };
        },
      });
      const goodBox = defineAsset({ id: "gb", source: { kind: "procedural", mesh: makeBoxMesh("gb", 1, 1, 1) } });
      const [goodRes, badRes] = await Promise.allSettled([
        ttMod["renderAssetSheet"](sharedDevice, goodBox, { tileWidth: 64, tileHeight: 64, views: [{ name: "f", yawRad: 0, pitchRad: 0.15 }] }),
        ttMod["renderAssetSheet"](sharedDevice, brokenPose, { tileWidth: 64, tileHeight: 64 }),
      ]);
      expect([goodRes.status, badRes.status]).toEqual(["fulfilled", "rejected"]);
      const badDispose = defineAsset({
        id: "bd", source: { kind: "procedural", mesh: makeBoxMesh("bd", 1, 1, 1) }, poses: [{ name: "idle" }],
        createPosePass: () => ({ update() {}, draw() {}, dispose() { throw new Error("dispose-boom"); } }),
      });
      await expect(ttMod["renderAssetSheet"](sharedDevice, badDispose, { tileWidth: 64, tileHeight: 64 })).rejects.toThrow("dispose-boom");

      const origCreateBuffer = sharedDevice.createBuffer.bind(sharedDevice);
      let calls = 0;
      sharedDevice.createBuffer = (d: GPUBufferDescriptor): GPUBuffer => { if (++calls === 3) throw new Error("fault-inject-buffer-3"); return origCreateBuffer(d); };
      try { await expect(ttMod["renderAssetSheet"](sharedDevice, animated, { tileWidth: 64, tileHeight: 64 })).rejects.toThrow("fault-inject-buffer-3"); }
      finally { sharedDevice.createBuffer = origCreateBuffer; }
      assertZeroLeaks("turntable-pose-and-faults");
    }, 30_000);
  },
);
