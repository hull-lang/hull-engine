// Fail-closed contract tests for the canonical 5-layer starter template (`templates/game/`).

import { describe, expect, test } from "bun:test";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { alignBytesPerRow, installGpuLeakGuard, requestDawnDevice, resolveHullBin, type DawnAdapterLike } from "@hull-lang/vite";
import { createServer } from "vite";
import { cameraRigFromSlab, computeCameraViewProj, type SlabCameraView } from "../../core/render/camera";

const ROOT = resolve(import.meta.dir, "../.."), TEMPLATE_DIR = resolve(ROOT, "templates/game");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN = process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
const HULL_VITE_BIN = resolve(ROOT, "node_modules/.bin/hull-vite");
const TSC_BIN = resolve(ROOT, "node_modules/.bin/tsc"), VITE_BIN = resolve(ROOT, "node_modules/.bin/vite");
const DAWN_CANDIDATES = [
  ...(process.env.DAWN_WEBGPU_PATH ? [resolve(process.env.DAWN_WEBGPU_PATH)] : []),
  resolve(ROOT, "node_modules/webgpu/index.js"), resolve(ROOT, "../hull-cosmos/node_modules/webgpu/index.js"),
];
const HAS_DAWN = DAWN_CANDIDATES.some((p) => existsSync(p));
const HULL_ENV: Record<string, string> = (() => {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) if (v !== undefined) out[k] = v;
  out["HULL_BIN"] = HULL_BIN;
  return out;
})();
let keepDawnAlive: unknown = null;

interface BuiltSimProgram {
  readonly memory: WebAssembly.Memory;
  readonly tables: {
    readonly Clock: { readonly tick: Uint32Array; readonly sim_time: Float32Array };
    readonly Camera: SlabCameraView;
    readonly CameraPrev: { readonly pos_x: Float32Array; readonly pos_y: Float32Array; readonly pos_z: Float32Array; readonly target_x: Float32Array; readonly target_y: Float32Array; readonly target_z: Float32Array };
    readonly GameState: { readonly dash_count: Uint32Array; readonly pillar_count: Uint32Array; readonly beacon_count: Uint32Array };
    readonly Actors: { readonly pos_x: Float32Array; readonly pos_y: Float32Array; readonly pos_z: Float32Array };
    readonly Transforms: { readonly len: number; readonly cap: number };
    readonly SurfaceMaterials: { readonly len: number; readonly cap: number };
  };
  readonly actions: {
    readonly reset_game: (seed: number, dt: number) => void; readonly set_player_input: (ax: number, ay: number, buttons: number) => void;
    readonly step_game: () => void; readonly step_game_scripted: () => void;
  };
  dispose(): void;
}

function isRecord(v: unknown): v is Record<string, unknown> { return typeof v === "object" && v !== null && !Array.isArray(v); }
function isGpuDevice(v: unknown): v is GPUDevice {
  return isRecord(v) && "queue" in v && typeof v["createBuffer"] === "function" && typeof v["createTexture"] === "function" && typeof v["createCommandEncoder"] === "function";
}
function isAdapter(v: unknown): v is DawnAdapterLike { return isRecord(v) && typeof v["requestDevice"] === "function"; }
function isBuiltSim(v: unknown): v is BuiltSimProgram {
  return isRecord(v) && isRecord(v["tables"]) && isRecord(v["actions"]) && typeof v["dispose"] === "function";
}
function isRenderer(v: unknown): v is { renderFrame(p: BuiltSimProgram, view: GPUTextureView, w: number, h: number, opts?: { alpha?: number }): void; dispose(): void } {
  return isRecord(v) && typeof v["renderFrame"] === "function" && typeof v["dispose"] === "function";
}

function walkFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    const abs = join(dir, entry);
    if (statSync(abs).isDirectory()) out.push(...walkFiles(abs)); else out.push(abs);
  }
  return out;
}
function runCmd(cmd: string[], cwd: string): { exitCode: number; stdout: string; stderr: string } {
  const proc = Bun.spawnSync(cmd, { cwd, env: HULL_ENV, stdout: "pipe", stderr: "pipe" });
  return { exitCode: proc.exitCode ?? -1, stdout: proc.stdout.toString(), stderr: proc.stderr.toString() };
}
function materializeTemplate(): string {
  const tmpDir = mkdtempSync(join(tmpdir(), "hull-game-template-"));
  cpSync(TEMPLATE_DIR, tmpDir, { recursive: true });
  const engDst = join(tmpDir, "node_modules", "@hull-lang", "engine");
  mkdirSync(engDst, { recursive: true });
  cpSync(resolve(ROOT, "core"), join(engDst, "core"), { recursive: true });
  cpSync(resolve(ROOT, "parts"), join(engDst, "parts"), { recursive: true });
  cpSync(resolve(ROOT, "package.json"), join(engDst, "package.json"));
  cpSync(resolve(ROOT, ".config.hull"), join(engDst, ".config.hull"));
  if (existsSync(resolve(ROOT, "dist/types"))) {
    mkdirSync(join(engDst, "dist"), { recursive: true });
    cpSync(resolve(ROOT, "dist/types"), join(engDst, "dist/types"), { recursive: true });
  }
  for (const rel of ["node_modules/@hull-lang/sdk", "node_modules/@hull-lang/vite", "node_modules/@webgpu", "node_modules/vite"] as const) {
    if (existsSync(resolve(ROOT, rel))) symlinkSync(resolve(ROOT, rel), join(tmpDir, rel), "dir");
  }
  return tmpDir;
}

function projectNdc(vp: Float32Array, x: number, y: number, z: number): readonly [number, number] {
  const cx = (vp[0] ?? 0) * x + (vp[4] ?? 0) * y + (vp[8] ?? 0) * z + (vp[12] ?? 0);
  const cy = (vp[1] ?? 0) * x + (vp[5] ?? 0) * y + (vp[9] ?? 0) * z + (vp[13] ?? 0);
  const cw = (vp[3] ?? 0) * x + (vp[7] ?? 0) * y + (vp[11] ?? 0) * z + (vp[15] ?? 1);
  return [cx / cw, cy / cw];
}

function assertOkJsonNoDiags(res: { exitCode: number; stdout: string }): void {
  expect(res.exitCode).toBe(0);
  const parsed: unknown = JSON.parse(res.stdout);
  expect(isRecord(parsed) && parsed["ok"] === true && Array.isArray(parsed["diagnostics"]) && parsed["diagnostics"].length === 0).toBe(true);
}

describe("templates/game static hygiene & line budgets", () => {
  test("zero .wgsl files, zero /Users/ leaks, zero Blender mentions, zero TS escape hatches", () => {
    const files = walkFiles(TEMPLATE_DIR);
    expect(files.length).toBeGreaterThan(0);
    const bannedTs = [/\bas\s+any\b/, /\bas\s+unknown\b/, /\bas\s+never\b/, /@ts-ignore/, /\w+![.[\]),;]/];
    for (const abs of files) {
      const rel = relative(TEMPLATE_DIR, abs);
      expect(rel.endsWith(".wgsl")).toBe(false);
      const content = readFileSync(abs, "utf8");
      expect(content).not.toContain("/Users/");
      expect(content.toLowerCase()).not.toContain("blender");
      if (rel.endsWith(".ts")) {
        expect(content.split("\n").length).toBeLessThan(350);
        for (const pat of bannedTs) expect(pat.test(content)).toBe(false);
      }
    }
  });

  test("schema.hull is < 200 lines and every .hull file is < 500 lines", () => {
    expect(readFileSync(resolve(TEMPLATE_DIR, "src/sim/schema.hull"), "utf8").split("\n").length).toBeLessThan(200);
    const hullFiles = walkFiles(TEMPLATE_DIR).filter((p) => p.endsWith(".hull") && !p.endsWith(".config.hull"));
    expect(hullFiles.length).toBeGreaterThanOrEqual(4);
    for (const abs of hullFiles) expect(readFileSync(abs, "utf8").split("\n").length).toBeLessThan(500);
  });

  test("package.json has zero UI framework deps, locks engine/sdk/vite ranges, and excludes templates from npm files", () => {
    const raw: unknown = JSON.parse(readFileSync(resolve(TEMPLATE_DIR, "package.json"), "utf8"));
    const rootPkg: unknown = JSON.parse(readFileSync(resolve(ROOT, "package.json"), "utf8"));
    expect(isRecord(raw) && isRecord(rootPkg)).toBe(true);
    if (!isRecord(raw) || !isRecord(rootPkg)) return;
    expect(Array.isArray(rootPkg["files"]) && !rootPkg["files"].includes("templates/")).toBe(true);
    for (const sec of ["dependencies", "devDependencies", "peerDependencies"]) {
      const deps = raw[sec];
      if (!isRecord(deps)) continue;
      for (const pkg of ["solid-js", "@solidjs/web", "vite-plugin-solid", "react", "react-dom"]) {
        expect(Object.prototype.hasOwnProperty.call(deps, pkg)).toBe(false);
      }
    }
    const deps = raw["dependencies"], devDeps = raw["devDependencies"];
    const peers = rootPkg["peerDependencies"], peerMeta = rootPkg["peerDependenciesMeta"];
    expect(isRecord(deps) && deps["@hull-lang/engine"]).toBe(`^${String(rootPkg["version"])}`);
    expect(isRecord(deps) && deps["@hull-lang/sdk"]).toBe("^0.12.1");
    expect(isRecord(devDeps) && devDeps["@hull-lang/vite"]).toBe("^0.12.1");
    expect(isRecord(peers) && peers["@hull-lang/vite"]).toBe("^0.12.1");
    expect(isRecord(peerMeta) && isRecord(peerMeta["@hull-lang/vite"]) && peerMeta["@hull-lang/vite"]["optional"]).toBe(true);
  });

  test(".gitignore exists (not _gitignore) and ignores node_modules/ and .env", () => {
    expect(existsSync(resolve(TEMPLATE_DIR, "_gitignore"))).toBe(false);
    const gitignorePath = resolve(TEMPLATE_DIR, ".gitignore");
    expect(existsSync(gitignorePath)).toBe(true);
    const body = readFileSync(gitignorePath, "utf8");
    expect(body).toContain("node_modules/");
    expect(body).toContain(".env");
  });
});

describe("templates/game live compiler, determinism, layer, controls & GPU verification", () => {
  test("hull fmt --check passes on all template .hull files", () => {
    const hullFiles = walkFiles(resolve(TEMPLATE_DIR, "src")).filter((p) => p.endsWith(".hull"));
    expect(runCmd([HULL_BIN, "fmt", "--check", ...hullFiles], TEMPLATE_DIR).exitCode).toBe(0);
  });

  test("budget, WGSL, rollback/reset-leak (idle + input-driven), negative layers, types, tsc & vite build pass", () => {
    const tmpDir = materializeTemplate();
    try {
      assertOkJsonNoDiags(runCmd([HULL_BIN, "check", "--budget", "--json", "src/sim/step.hull"], tmpDir));
      assertOkJsonNoDiags(runCmd([HULL_BIN, "check", "--json", "src/render/scene.hull"], tmpDir));

      const sceneOut = join(tmpDir, ".scene-out");
      expect(runCmd([HULL_BIN, "build", "src/render/scene.hull", "--target=wasm", "--format=esm", `--out=${sceneOut}`], tmpDir).exitCode).toBe(0);
      assertOkJsonNoDiags(runCmd([HULL_BIN, "check", "--wgsl", "--json", join(sceneOut, "render.wgsl")], tmpDir));
      rmSync(sceneOut, { recursive: true, force: true });

      for (const stepFn of ["step_game()", "step_game_scripted()"] as const) {
        const detRes = runCmd([HULL_BIN, "run", "src/sim/step.hull", `--rollback-check=reset_game(42,0.016666668):${stepFn}:60:16`, `--reset-leak-check=reset_game(42,0.016666668):${stepFn}`, "--json"], tmpDir);
        expect(detRes.exitCode).toBe(0);
        const detJson: unknown = JSON.parse(detRes.stdout);
        expect(isRecord(detJson) && detJson["ok"] === true).toBe(true);
        if (isRecord(detJson)) {
          const rb = detJson["rollback_check"], rl = detJson["reset_leak_check"];
          expect(isRecord(rb) && rb["ok"] === true && rb["diff_bytes"] === 0).toBe(true);
          expect(isRecord(rl) && rl["ok"] === true && rl["diff_bytes"] === 0).toBe(true);
        }
      }

      const negCases: ReadonlyArray<readonly [string, string, string, boolean]> = [
        ["src/content/_neg_branch.hull", "hull BadDef[4] { x: [4]u32 }\npub action populate_defs_bad(n: u32) { if n > u32(0) { BadDef.x[0] = n } }\n", "E_CONTENT_DATA_ONLY", true],
        ["src/sim/_neg_upward.hull", 'use "../render/scene.hull"\nhull BadSim[1] { v: u32 }\n', "E_LAYER_IMPORT", true],
        ["src/sim/_neg_monolith.hull", `${Array.from({ length: 505 }, (_, i) => `// line ${i + 1}`).join("\n")}\nhull BigMod[1] { v: u32 }\n`, "W_FILE_TOO_LARGE", false],
      ];
      for (const [rel, src, code, mustFail] of negCases) {
        const abs = join(tmpDir, rel);
        writeFileSync(abs, src, "utf8");
        const r = runCmd([HULL_BIN, "check", "--json", rel], tmpDir);
        if (mustFail) expect(r.exitCode).not.toBe(0); else expect(r.exitCode).toBe(0);
        expect(`${r.stdout}\n${r.stderr}`).toContain(code);
        rmSync(abs, { force: true });
      }

      const cmds = [[HULL_VITE_BIN, "types", tmpDir], [HULL_VITE_BIN, "types", tmpDir, "--check"], [TSC_BIN, "-p", join(tmpDir, "tsconfig.json"), "--noEmit", "--skipLibCheck", "false"], [VITE_BIN, "build"]];
      for (const cmd of cmds) expect(runCmd(cmd, tmpDir).exitCode).toBe(0);
      expect(existsSync(join(tmpDir, "dist/index.html"))).toBe(true);
    } finally { rmSync(tmpDir, { recursive: true, force: true }); }
  });

  test("controls map D->+screenX and W->+screenY, scripted step mutates dash_count, and beacons clear pillars", async () => {
    const tmpDir = materializeTemplate();
    try {
      const simOut = join(tmpDir, ".sim-out");
      expect(runCmd([HULL_BIN, "build", "src/sim/step.hull", "--target=wasm", "--format=esm", `--out=${simOut}`], tmpDir).exitCode).toBe(0);
      const mod: unknown = await import(pathToFileURL(join(simOut, "program.js")).href);
      expect(isRecord(mod) && typeof mod["createProgram"] === "function").toBe(true);
      if (!isRecord(mod) || typeof mod["createProgram"] !== "function") return;
      const rawProg: unknown = mod["createProgram"]();
      expect(isBuiltSim(rawProg)).toBe(true);
      if (!isBuiltSim(rawProg)) return;
      try {
        const view = new Float32Array(16), proj = new Float32Array(16), vp = new Float32Array(16), dt = 1 / 60;
        rawProg.actions.reset_game(42, dt);
        computeCameraViewProj(view, proj, vp, cameraRigFromSlab(rawProg.tables.Camera, 16 / 9));
        const [x0] = projectNdc(vp, rawProg.tables.Actors.pos_x[0] ?? 0, rawProg.tables.Actors.pos_y[0] ?? 0, rawProg.tables.Actors.pos_z[0] ?? 0);
        rawProg.actions.set_player_input(1, 0, 0);
        for (let i = 0; i < 10; i++) rawProg.actions.step_game();
        const [x1] = projectNdc(vp, rawProg.tables.Actors.pos_x[0] ?? 0, rawProg.tables.Actors.pos_y[0] ?? 0, rawProg.tables.Actors.pos_z[0] ?? 0);
        expect(x1).toBeGreaterThan(x0 + 0.02);

        rawProg.actions.reset_game(42, dt);
        computeCameraViewProj(view, proj, vp, cameraRigFromSlab(rawProg.tables.Camera, 16 / 9));
        const [, y0] = projectNdc(vp, rawProg.tables.Actors.pos_x[0] ?? 0, rawProg.tables.Actors.pos_y[0] ?? 0, rawProg.tables.Actors.pos_z[0] ?? 0);
        rawProg.actions.set_player_input(0, 1, 0);
        for (let i = 0; i < 10; i++) rawProg.actions.step_game();
        const [, y1] = projectNdc(vp, rawProg.tables.Actors.pos_x[0] ?? 0, rawProg.tables.Actors.pos_y[0] ?? 0, rawProg.tables.Actors.pos_z[0] ?? 0);
        expect(y1).toBeGreaterThan(y0 + 0.01);

        rawProg.actions.reset_game(42, dt);
        // Verify CameraPrev tracks exact T-1 -> T across 2-tick substeps while moving
        for (let t = 0; t < 4; t++) rawProg.actions.step_game_scripted();
        const camBefore = rawProg.tables.Camera.pos_x[0] ?? 0;
        rawProg.actions.step_game_scripted();
        const camT1 = rawProg.tables.Camera.pos_x[0] ?? 0;
        rawProg.actions.step_game_scripted();
        expect(rawProg.tables.CameraPrev.pos_x[0] ?? 0).toBeCloseTo(camT1, 5);
        expect(Math.abs((rawProg.tables.CameraPrev.pos_x[0] ?? 0) - camBefore)).toBeGreaterThan(0.01);

        for (let t = 6; t < 240; t++) {
          rawProg.actions.step_game_scripted();
          for (let b = 5; b < 9; b++) {
            const bx = rawProg.tables.Actors.pos_x[b] ?? 0, bz = rawProg.tables.Actors.pos_z[b] ?? 0;
            for (let p = 1; p < 5; p++) {
              const px = rawProg.tables.Actors.pos_x[p] ?? 0, pz = rawProg.tables.Actors.pos_z[p] ?? 0;
              expect(Math.hypot(Math.max(Math.abs(bx - px) - 1.1, 0), Math.max(Math.abs(bz - pz) - 1.1, 0))).toBeGreaterThan(0.55);
            }
          }
        }
        expect(rawProg.tables.GameState.dash_count[0] ?? 0).toBeGreaterThan(0);
      } finally { rawProg.dispose(); }
    } finally { rmSync(tmpDir, { recursive: true, force: true }); }
  });

  test.skipIf(!HAS_DAWN && process.env["HULL_REQUIRE_DAWN"] !== "1")("Dawn WebGPU renders starter template with motion, fault rollback & 0/0/0 leaks", async () => {
    const tmpDir = materializeTemplate();
    let server: Awaited<ReturnType<typeof createServer>> | null = null;
    let device: GPUDevice | null = null;
    let guard: ReturnType<typeof installGpuLeakGuard> | null = null;
    try {
      const dawnPath = DAWN_CANDIDATES.find((p) => existsSync(p));
      if (!dawnPath) throw new Error("Dawn webgpu module not found");
      const dawnMod: unknown = await import(pathToFileURL(dawnPath).href);
      if (!isRecord(dawnMod) || typeof dawnMod["create"] !== "function") throw new Error("Invalid Dawn module export");
      if (isRecord(dawnMod["globals"])) for (const [k, v] of Object.entries(dawnMod["globals"])) if (!(k in globalThis)) Reflect.set(globalThis, k, v);
      const gpuRaw: unknown = dawnMod["create"]([]);
      keepDawnAlive = gpuRaw;
      expect(keepDawnAlive).toBeDefined();
      if (!isRecord(gpuRaw) || typeof gpuRaw["requestAdapter"] !== "function") throw new Error("Dawn GPU provider missing requestAdapter");
      const adapterRaw: unknown = await Reflect.apply(gpuRaw["requestAdapter"], gpuRaw, []);
      if (!isAdapter(adapterRaw)) throw new Error("Dawn WebGPU adapter unavailable");
      const devRaw: unknown = await requestDawnDevice(adapterRaw);
      if (!isGpuDevice(devRaw)) throw new Error("Dawn WebGPU device unavailable");
      device = devRaw;
      const gpuErrors: string[] = [];
      device.addEventListener("uncapturederror", (ev) => { ev.preventDefault(); gpuErrors.push(ev.error.message.trim()); });
      guard = installGpuLeakGuard(device);
      process.env["HULL_BIN"] = HULL_BIN;
      server = await createServer({ root: tmpDir, configFile: join(tmpDir, "vite.config.ts"), logLevel: "error", appType: "custom", server: { middlewareMode: true }, optimizeDeps: { noDiscovery: true } });
      const simMod: unknown = await server.ssrLoadModule("/src/sim/step.hull?wasm");
      const rendMod: unknown = await server.ssrLoadModule("/src/render/renderer.ts");
      if (!isRecord(simMod) || typeof simMod["createProgram"] !== "function" || !isRecord(rendMod) || typeof rendMod["createGameRenderer"] !== "function") {
        throw new Error("Template Vite SSR module missing createProgram or createGameRenderer");
      }
      const createGameRendererFn = rendMod["createGameRenderer"];
      const rawProg: unknown = simMod["createProgram"]();
      const rawRend: unknown = createGameRendererFn({ device, targetFormat: "rgba8unorm", width: 320, height: 180 });
      if (!isBuiltSim(rawProg) || !isRenderer(rawRend)) throw new Error("Template program or renderer failed shape check");
      const W = 320, H = 180, bpr = alignBytesPerRow(W * 4);
      const readPixel = async (tex: GPUTexture): Promise<Uint8Array> => {
        const rb = devRaw.createBuffer({ size: bpr * H, usage: 0x0001 | 0x0008 });
        try {
          const enc = devRaw.createCommandEncoder();
          enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: bpr, rowsPerImage: H }, { width: W, height: H, depthOrArrayLayers: 1 });
          devRaw.queue.submit([enc.finish()]);
          await rb.mapAsync(0x0001);
          const copy = new Uint8Array(rb.getMappedRange()).slice();
          rb.unmap();
          return copy;
        } finally { rb.destroy(); }
      };
      const target = device.createTexture({ size: [W, H, 1], format: "rgba8unorm", usage: 0x10 | 0x01 });
      try {
        rawProg.actions.reset_game(42, 1 / 60);
        rawRend.renderFrame(rawProg, target.createView(), W, H, { alpha: 1.0 });
        const f0 = await readPixel(target);
        // Run a 2-tick substep and intercept SceneUniforms (256B) writeBuffer to verify exact T-1 -> T camera lerp
        for (let i = 0; i < 6; i++) rawProg.actions.step_game_scripted();
        let capturedCamX = Number.NaN;
        const origWrite = device.queue.writeBuffer.bind(device.queue);
        device.queue.writeBuffer = (buf, bufOff, data, dataOff, size) => {
          if (size === 256 && data instanceof ArrayBuffer && typeof dataOff === "number") {
            capturedCamX = new Float32Array(data, dataOff, 12)[8] ?? Number.NaN;
          }
          origWrite(buf, bufOff, data, dataOff, size);
        };
        try { rawRend.renderFrame(rawProg, target.createView(), W, H, { alpha: 0.5 }); }
        finally { device.queue.writeBuffer = origWrite; }
        const expectedCamX = ((rawProg.tables.CameraPrev.pos_x[0] ?? 0) + (rawProg.tables.Camera.pos_x[0] ?? 0)) * 0.5;
        expect(capturedCamX).toBeCloseTo(expectedCamX, 4);
        for (let i = 0; i < 24; i++) rawProg.actions.step_game_scripted();
        rawRend.renderFrame(rawProg, target.createView(), W, H, { alpha: 0.5 });
        const f1 = await readPixel(target);
        let nonBlack = 0, diff = 0;
        for (let i = 0; i < f0.length; i += 4) {
          if ((f0[i] ?? 0) + (f0[i + 1] ?? 0) + (f0[i + 2] ?? 0) > 45) nonBlack++;
          if (Math.abs((f0[i] ?? 0) - (f1[i] ?? 0)) > 8) diff++;
        }
        expect([nonBlack > 200, diff > 20]).toEqual([true, true]);
        await device.queue.onSubmittedWorkDone();
      } finally { rawRend.dispose(); rawRend.dispose(); target.destroy(); rawProg.dispose(); }
      expect(gpuErrors).toEqual([]);
      expect(guard.getStats()).toMatchObject({ liveBuffers: 0, liveTextures: 0, msaaStoreViolations: 0 });
      const origCreateBuffer = device.createBuffer.bind(device);
      let calls = 0;
      device.createBuffer = (d: GPUBufferDescriptor): GPUBuffer => { if (++calls === 3) throw new Error("injected-buffer-failure"); return origCreateBuffer(d); };
      try { expect(() => createGameRendererFn({ device, targetFormat: "rgba8unorm" })).toThrow("injected-buffer-failure"); }
      finally { device.createBuffer = origCreateBuffer; }
      const meshMod: unknown = await server.ssrLoadModule("/src/assets/meshes.ts");
      const ttMod: unknown = await server.ssrLoadModule("@hull-lang/engine/core/assets/turntable");
      expect(isRecord(meshMod) && typeof meshMod["createStarterCatalog"] === "function" && isRecord(ttMod) && typeof ttMod["renderAssetSheet"] === "function").toBe(true);
      if (isRecord(meshMod) && typeof meshMod["createStarterCatalog"] === "function" && isRecord(ttMod) && typeof ttMod["renderAssetSheet"] === "function") {
        const sheet: unknown = await ttMod["renderAssetSheet"](device, meshMod["createStarterCatalog"](), { tileWidth: 48, tileHeight: 48 });
        expect(isRecord(sheet) && Array.isArray(sheet["tiles"]) && sheet["tiles"].length === 16).toBe(true);
      }
      expect(guard.getStats()).toMatchObject({ liveBuffers: 0, liveTextures: 0, msaaStoreViolations: 0 });
    } finally { await server?.close(); guard?.dispose(); device?.destroy(); rmSync(tmpDir, { recursive: true, force: true }); }
  }, 30_000);
});
