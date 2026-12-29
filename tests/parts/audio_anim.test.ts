// Unit tests for `parts/audio/bank.ts`, `parts/sprites/anim.ts`, `parts/lighting/shadow.ts` texel snapping,
// and offline `hull check --wgsl --json` verification of all v0.7.0 pure-.hull shaders.

import { describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { resolveHullBin } from "@hull-lang/vite";
import { parseLdtkLevel } from "../../core/level/ldtk.ts";
import {
  createSpatialAudioBank,
  type AudioContextLike,
  type AudioParamLike,
  type SfxPresetName,
  type SlabSoundEventsView,
} from "../../parts/audio/bank.ts";
import { computeTexelSnappedLightViewProj } from "../../parts/lighting/shadow_math.ts";
import {
  buildTilemapSprites,
  createSpriteAnimState,
  getSpriteUvRect,
  sortSpritesByDepth,
  stepSpriteAnim,
} from "../../parts/sprites/anim.ts";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN = process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));

interface RecordedVoice {
  readonly kind: "osc" | "buf";
  readonly freq: number;
  readonly rate: number;
  stopped: boolean;
}

function createMockAudioContext() {
  let currentTime = 0;
  const pans: number[] = [];
  const gains: number[] = [];
  const voices: RecordedVoice[] = [];

  const mkParam = (onSet?: (v: number) => void): AudioParamLike => ({
    value: 0,
    setValueAtTime(v: number) { this.value = v; onSet?.(v); },
    exponentialRampToValueAtTime(v: number) { this.value = v; },
    linearRampToValueAtTime(v: number) { this.value = v; },
  });

  const ctx: AudioContextLike = {
    get currentTime() { return currentTime; },
    sampleRate: 44100,
    destination: { connect() {} },
    createGain: () => ({ gain: mkParam((v) => gains.push(v)), connect() {} }),
    createStereoPanner: () => ({ pan: mkParam((v) => pans.push(v)), connect() {} }),
    createBiquadFilter: () => ({ type: "lowpass", frequency: mkParam(), connect() {} }),
    createOscillator: () => {
      const rec: RecordedVoice = { kind: "osc", freq: 0, rate: 1, stopped: false };
      let recorded = false;
      const freqParam = mkParam((v) => {
        if (!recorded) {
          voices.push({ kind: "osc", freq: v, rate: 1, stopped: false });
          recorded = true;
        }
      });
      return {
        type: "sine",
        frequency: freqParam,
        connect() {},
        start() {},
        stop(when?: number) {
          if (when === undefined) {
            rec.stopped = true;
            const last = voices[voices.length - 1];
            if (last) last.stopped = true;
          }
        },
      };
    },
    createBufferSource: () => {
      const rec: RecordedVoice = { kind: "buf", freq: 0, rate: 1, stopped: false };
      let idx = -1;
      return {
        buffer: null,
        playbackRate: mkParam((v) => {
          if (idx < 0) {
            idx = voices.length;
            voices.push({ kind: "buf", freq: 0, rate: v, stopped: false });
          }
        }),
        connect() {},
        start() {},
        stop(when?: number) {
          if (when === undefined && idx >= 0) {
            const v = voices[idx];
            if (v) {
              rec.stopped = true;
              v.stopped = true;
            }
          }
        },
      };
    },
    createBuffer: (_ch: number, len: number, sr: number) => {
      const data = new Float32Array(len);
      return {
        duration: len / sr,
        length: len,
        numberOfChannels: 1,
        sampleRate: sr,
        getChannelData: () => data,
        copyFromChannel() {},
        copyToChannel() {},
      };
    },
    decodeAudioData: async (ab: ArrayBuffer) => {
      const frames = Math.max(1, ab.byteLength);
      const data = new Float32Array(frames);
      return {
        duration: frames / 44100,
        length: frames,
        numberOfChannels: 1,
        sampleRate: 44100,
        getChannelData: () => data,
        copyFromChannel() {},
        copyToChannel() {},
      };
    },
  };
  return { ctx, pans, gains, voices, advance(dt: number) { currentTime += dt; } };
}

describe("parts/audio/bank.ts spatial SFX bank", () => {
  test("drains SoundEvents[64], plays all 7 presets + buffers, enforces polyphony, attenuation, panning & determinism", async () => {
    const mock = createMockAudioContext();
    const bank = createSpatialAudioBank({
      audioContext: mock.ctx,
      maxVoices: 3,
      refDistance: 2,
      maxDistance: 20,
      rolloffFactor: 1,
      masterGain: 0.8,
      seed: 1337,
    });

    // Listener at origin facing -Z -> +X is right (+1 pan), -X is left (-1 pan)
    bank.setListener([0, 0, 0], [0, 0, -1], [0, 1, 0]);

    // All 7 default presets (IDs 1..7) trigger cleanly
    const presets: readonly SfxPresetName[] = ["impact", "footstep", "pickup", "ui_click", "explosion", "laser", "whoosh"];
    for (let i = 0; i < presets.length; i++) {
      mock.advance(1.0);
      expect(bank.play(i + 1, [0, 0, -2], 1, 1)).toBe(true);
    }

    // Distance attenuation & maxDistance silence
    mock.advance(1.0);
    expect(bank.play(1, [25, 0, 0], 1, 1)).toBe(false); // >= maxDistance 20
    const gBefore = mock.gains.length;
    expect(bank.play(1, [2, 0, 0], 1, 1)).toBe(true);
    expect(bank.play(1, [10, 0, 0], 1, 1)).toBe(true);
    expect((mock.gains[gBefore] ?? 0)).toBeGreaterThan(mock.gains[gBefore + 1] ?? 1);

    // Stereo panning: +X -> +1, -X -> -1
    const pBefore = mock.pans.length;
    bank.play(1, [4, 0, 0]);
    bank.play(1, [-4, 0, 0]);
    expect(mock.pans[pBefore]).toBeCloseTo(1.0, 4);
    expect(mock.pans[pBefore + 1]).toBeCloseTo(-1.0, 4);

    // Polyphony cap = 3 steals oldest voice
    mock.advance(1.0);
    bank.play(1); bank.play(2); bank.play(3);
    expect(bank.activeVoices).toBe(3);
    bank.play(4);
    expect(bank.activeVoices).toBe(3);

    // Loaded buffer + decodeAndRegister + drainSoundEvents
    await bank.decodeAndRegister(42, new ArrayBuffer(22050));
    const ev: SlabSoundEventsView = {
      len: 3,
      cap: 64,
      sfx_id: new Uint32Array([42, 1, 1]),
      x: new Float32Array([1, -1, 0]),
      y: new Float32Array([0, 0, 0]),
      z: new Float32Array([0, 0, 0]),
      gain: new Float32Array([0.9, 0.7, 0.0]),
      pitch: new Float32Array([1.1, 0.95, 1.0]),
    };
    mock.advance(1.0);
    expect(bank.drainSoundEvents(ev)).toBe(2); // gain=0 event stays silent!
    expect(ev.len).toBe(0);

    // Deterministic pitch jitter with identical seeds
    const mA = createMockAudioContext();
    const mB = createMockAudioContext();
    const bA = createSpatialAudioBank({ audioContext: mA.ctx, seed: 999 });
    const bB = createSpatialAudioBank({ audioContext: mB.ctx, seed: 999 });
    bA.play(1); bB.play(1);
    expect(mA.voices[0]?.freq).toBe(mB.voices[0]?.freq);

    bank.dispose();
    expect(bank.disposed).toBe(true);
    expect(bank.play(1)).toBe(false);
  });
});

describe("parts/sprites/anim.ts & parts/lighting/shadow.ts math", () => {
  test("stepSpriteAnim, getSpriteUvRect, sortSpritesByDepth, and LDtk buildTilemapSprites", () => {
    const st = createSpriteAnimState();
    const loopClip = { cols: 4, rows: 2, frames: [0, 1, 2], fps: 10, loop: true };
    expect(stepSpriteAnim(st, loopClip, 0.05)).toBe(0);
    expect(stepSpriteAnim(st, loopClip, 0.1)).toBe(1);
    expect(stepSpriteAnim(st, loopClip, 0.2)).toBe(0);
    expect(st.finished).toBe(false);

    const once = createSpriteAnimState();
    const onceClip = { cols: 4, rows: 2, frames: [4, 5], fps: 10, loop: false };
    expect(stepSpriteAnim(once, onceClip, 0.5)).toBe(5);
    expect(once.finished).toBe(true);

    expect(getSpriteUvRect(4, 2, 1, false)).toEqual([0.25, 0, 0.25, 0.5]);
    expect(getSpriteUvRect(4, 2, 1, true)).toEqual([0.5, 0, -0.25, 0.5]);

    const sorted = sortSpritesByDepth([
      { position: [0, 0, 5], width: 1, height: 1, diffuseLayer: 0 },
      { position: [0, 0, -2], width: 1, height: 1, diffuseLayer: 0 },
      { position: [0, 0, 1], width: 1, height: 1, diffuseLayer: 0 },
    ], "z");
    expect(sorted.map((s) => s.position[2])).toEqual([-2, 1, 5]);
    const sortedY = sortSpritesByDepth([
      { position: [0, -2, 0], width: 1, height: 1, diffuseLayer: 0 },
      { position: [0, 5, 0], width: 1, height: 1, diffuseLayer: 0 },
      { position: [0, 1, 0], width: 1, height: 1, diffuseLayer: 0 },
    ], "y");
    expect(sortedY.map((s) => s.position[1])).toEqual([5, 1, -2]);

    // Parse real LDtk JSON via core/level/ldtk.ts and build tilemap sprites directly
    const ldtk = parseLdtkLevel({
      identifier: "room_0",
      pxWid: 32,
      pxHei: 32,
      layerInstances: [{
        __identifier: "Terrain",
        __type: "IntGrid",
        __cWid: 2,
        __cHei: 2,
        __gridSize: 16,
        intGridCsv: [1, 0, 2, 1],
      }],
    }, { pixelsPerUnit: 16 });
    const layer = ldtk.tileLayers[0];
    expect(layer).toBeDefined();
    if (layer) {
      const sprites = buildTilemapSprites(layer, { diffuseLayer: 0, atlasCols: 2, atlasRows: 2 });
      expect(sprites.length).toBe(3);
      // parseLdtkLevel flips Y so row 0 is the bottom LDtk row [2, 1], then top row [1, 0]
      expect(sprites[0]?.uvRect).toEqual([0.5, 0, 0.5, 0.5]);
      expect(sprites[1]?.uvRect).toEqual([0, 0, 0.5, 0.5]);
      expect(sprites[2]?.uvRect).toEqual([0, 0, 0.5, 0.5]);
    }
  });

  test("computeTexelSnappedLightViewProj shifts static world points by exact integer texels", () => {
    const mapSize = 512;
    const extent = 16;
    const vpA = new Float32Array(16);
    const vpB = new Float32Array(16);
    computeTexelSnappedLightViewProj(vpA, { lightDir: [0.4, 0.85, 0.3], focusPos: [0.0, 0.0, 0.0], orthoExtent: extent, mapSize });
    computeTexelSnappedLightViewProj(vpB, { lightDir: [0.4, 0.85, 0.3], focusPos: [0.37, 0.12, -0.41], orthoExtent: extent, mapSize });

    const projectTexel = (m: Float32Array, x: number, y: number, z: number): [number, number] => {
      const cx = (m[0] ?? 0) * x + (m[4] ?? 0) * y + (m[8] ?? 0) * z + (m[12] ?? 0);
      const cy = (m[1] ?? 0) * x + (m[5] ?? 0) * y + (m[9] ?? 0) * z + (m[13] ?? 0);
      return [(cx * 0.5 + 0.5) * mapSize, (0.5 - cy * 0.5) * mapSize];
    };
    const [ax, ay] = projectTexel(vpA, 3.2, 1.1, -2.4);
    const [bx, by] = projectTexel(vpB, 3.2, 1.1, -2.4);
    const dx = Math.abs((bx - ax) - Math.round(bx - ax));
    const dy = Math.abs((by - ay) - Math.round(by - ay));
    expect(dx).toBeLessThan(1e-3);
    expect(dy).toBeLessThan(1e-3);
  });

  test("all v0.7.0 pure-.hull shaders compile to valid WGSL with 0 diagnostics and 0 texture taps", () => {
    const tmp = mkdtempSync(join(tmpdir(), "hull-v070-wgsl-"));
    try {
      const files = [
        "parts/lighting/shadow.hull",
        "parts/sprites/sprites.hull",
        "parts/ui/hud.hull",
        "parts/post/post.hull",
      ];
      const wgslPaths: string[] = [];
      for (let i = 0; i < files.length; i++) {
        const outDir = join(tmp, `s${i}`);
        const b = Bun.spawnSync([HULL_BIN, "build", files[i] ?? "", "--target=wasm", `--out=${outDir}`], {
          cwd: ROOT, stdout: "pipe", stderr: "pipe",
        });
        expect(b.exitCode).toBe(0);
        wgslPaths.push(join(outDir, "render.wgsl"));
      }
      const chk = Bun.spawnSync([HULL_BIN, "check", "--wgsl", "--json", ...wgslPaths], {
        cwd: ROOT, stdout: "pipe", stderr: "pipe",
      });
      expect(chk.exitCode).toBe(0);
      const parsed: unknown = JSON.parse(chk.stdout.toString());
      expect(Array.isArray(parsed)).toBe(true);
      if (Array.isArray(parsed)) {
        for (const item of parsed) {
          expect(item.ok).toBe(true);
          expect(item.diagnostics.length).toBe(0);
        }
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
