// Pure-math, exhaustive binary16, NTC codec, GGX energy conservation, and offline WGSL checks
// for First-Principles Hull PBR (`parts/pbr/`).

import { describe, expect, test } from "bun:test";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { compileHullFile, resolveHullBin } from "@hull-lang/vite";
import { buildMegaBuf, packRgba8Safe } from "../../core/mesh/codec.ts";
import { createAssetCatalog } from "../../core/assets/catalog.ts";
import { CookBudgetError, cookAssets } from "../../core/assets/cook.ts";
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

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

describe("parts/pbr pure math, binary16, NTC codec, and offline WGSL checks", () => {
  test("IEEE-754 binary16 round-trips ALL 63,488 finite values bit-exactly (incl. subnormals)", () => {
    expect(float16ToFloat32(1)).toBe(Math.pow(2, -24));
    expect(float16ToFloat32(0x03ff)).toBe(1023 * Math.pow(2, -24));
    let failures = 0;
    for (let h = 0; h < 65536; h++) {
      const exp = (h >>> 10) & 0x1f;
      if (exp === 31) continue; // Inf / NaN
      const f = float16ToFloat32(h);
      const back = float32ToFloat16(f);
      if (back !== h) failures++;
    }
    expect(failures).toBe(0);
  });

  test("hull-ntc binary codec enforces exact 51 KB INT4 / 99 KB INT8 budgets and round-trips bit-exactly", () => {
    expect(NTC_INT4_BYTES).toBe(52_688);
    expect(NTC_INT8_BYTES).toBe(101_840);
    expect(NTC_MLP_PARAMS).toBe(1_736);

    const blob4 = createConstantNtcMaterial({ albedo: [0.82, 0.24, 0.14], roughness: 0.35, metallic: 0.6, ao: 0.9 }, "int4");
    expect(blob4.byteLength).toBe(NTC_INT4_BYTES);
    const dec4 = decodeNtcMaterial(blob4);
    expect(dec4.mode).toBe("int4");
    expect(encodeNtcMaterial(dec4)).toEqual(blob4);
    const s4 = evaluateNtcMaterialCpu(dec4, 0.5, 0.5);
    expect(s4.albedo[0]).toBeCloseTo(0.82, 2);
    expect(s4.albedo[1]).toBeCloseTo(0.24, 2);
    expect(s4.albedo[2]).toBeCloseTo(0.14, 2);
    expect(s4.roughness).toBeCloseTo(0.35, 2);
    expect(s4.metallic).toBeCloseTo(0.6, 2);
    expect(s4.ao).toBeCloseTo(0.9, 2);

    const blob8 = createConstantNtcMaterial({ albedo: [0.2, 0.7, 0.9], roughness: 0.25, metallic: 0.1 }, "int8");
    expect(blob8.byteLength).toBe(NTC_INT8_BYTES);
    expect(encodeNtcMaterial(decodeNtcMaterial(blob8))).toEqual(blob8);

    const badMagic = blob4.slice();
    badMagic[0] = 0x00;
    expect(() => decodeNtcMaterial(badMagic)).toThrow(/magic/i);
    expect(() => decodeNtcMaterial(blob4.subarray(0, 100))).toThrow(/length/i);
  });

  test("Wasm-compiled parts/pbr/brdf.hull conserves GGX energy down to roughness=0.04 and preserves Bayer/Smith invariants", async () => {
    const tmpDir = mkdtempSync(join(tmpdir(), "hull-pbr-brdf-"));
    try {
      const harnessPath = join(tmpDir, "brdf_test.hull");
      copyFileSync(resolve(ROOT, "parts/pbr/brdf.hull"), join(tmpDir, "brdf.hull"));
      writeFileSync(harnessPath, [
        'use "./brdf.hull"',
        "hull Out[1] {",
        "  int_004: f32",
        "  int_010: f32",
        "  int_025: f32",
        "  int_080: f32",
        "  g_grazing: f32",
        "  g_normal: f32",
        "  bayer_00: f32",
        "  bayer_30: f32",
        "}",
        "fn integrate_ggx(rough: f32) -> f32 {",
        "  // Integral over upper hemisphere: 2*pi * int_0^1 D(u) * u du",
        "  // Substitute u = 1 - s^4 (du = 4 * s^3 ds) to resolve narrow smooth GGX peaks (r=0.04).",
        "  let steps = 4000",
        "  let ds = 1.0 / f32(steps)",
        "  let mut acc: f32 = 0.0",
        "  for i in 0..steps {",
        "    let s = (f32(i) + 0.5) * ds",
        "    let s2 = s * s",
        "    let u = 1.0 - s2 * s2",
        "    acc += pbr_d_ggx(u, rough) * u * (4.0 * s2 * s * ds)",
        "  }",
        "  return acc * 6.2831853",
        "}",
        "pub action eval_all() {",
        "  Out.len = u32(1)",
        "  Out.int_004[0] = integrate_ggx(0.04)",
        "  Out.int_010[0] = integrate_ggx(0.10)",
        "  Out.int_025[0] = integrate_ggx(0.25)",
        "  Out.int_080[0] = integrate_ggx(0.80)",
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
      const read0 = (k: string): number => (out[k] instanceof Float32Array ? (out[k][0] ?? 0) : 0);

      // GGX NDF must stay normalized (~1.0) across smooth AND rough surfaces (incl. roughness=0.04)
      expect(read0("int_004")).toBeGreaterThan(0.95);
      expect(read0("int_004")).toBeLessThan(1.05);
      expect(read0("int_010")).toBeGreaterThan(0.98);
      expect(read0("int_010")).toBeLessThan(1.02);
      expect(read0("int_025")).toBeCloseTo(1.0, 2);
      expect(read0("int_080")).toBeCloseTo(1.0, 2);

      expect(read0("g_grazing")).toBeGreaterThan(0);
      expect(read0("g_normal")).toBeGreaterThan(read0("g_grazing"));
      expect(read0("g_normal")).toBeLessThanOrEqual(1.0001);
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

  test("buildMegaBuf and cookAssets fail closed on IEEE-754 NaN packed vertex colors while accepting packRgba8Safe", () => {
    const uvcBad = new Float32Array(12);
    const uvcBadU32 = new Uint32Array(uvcBad.buffer);
    // alpha=255 + blue=200 => 0xffc84020 (IEEE-754 NaN float32 bit pattern!)
    uvcBadU32[2] = (255 << 24) | (200 << 16) | (64 << 8) | 32;
    const badMesh = {
      name: "nan_tri",
      positions: new Float32Array([0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1]),
      normals: new Float32Array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0]),
      uvsColors: uvcBad,
      indices: new Uint32Array([0, 1, 2]),
    };
    expect(() => buildMegaBuf([badMesh])).toThrow(/packRgba8Safe/);
    const cat = createAssetCatalog([{ id: "nan_tri", source: { kind: "procedural", mesh: badMesh } }]);
    expect(() => cookAssets(cat)).toThrow(CookBudgetError);

    const uvcSafe = new Float32Array(12);
    const uvcSafeU32 = new Uint32Array(uvcSafe.buffer);
    const safePacked = packRgba8Safe(32, 64, 200, 255);
    uvcSafeU32[2] = safePacked;
    uvcSafeU32[6] = safePacked;
    uvcSafeU32[10] = safePacked;
    const goodMb = buildMegaBuf([{ ...badMesh, uvsColors: uvcSafe }]);
    expect(goodMb.manifest.totalVertices).toBe(3);
  });
});
