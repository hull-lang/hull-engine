// Deterministic sprite-sheet animation stepper, Y-sorting, and LDtk tilemap chunk builder
// for `parts/sprites/`. Pure TypeScript, zero external dependencies.

import type { LevelTileLayer } from "../../core/level/types.ts";

export type SpriteVec3 = readonly [number, number, number];
export type SpriteColor = readonly [number, number, number, number];
export type SpriteUvRect = readonly [number, number, number, number];

export interface SpriteInstance {
  readonly position: SpriteVec3;
  readonly rotation?: number;
  readonly width: number;
  readonly height: number;
  readonly diffuseLayer: number;
  readonly normalLayer?: number;
  readonly uvRect?: SpriteUvRect;
  readonly tint?: SpriteColor;
}

export interface SpriteAnimClip {
  readonly cols: number;
  readonly rows: number;
  readonly frames: readonly number[];
  readonly fps: number;
  readonly loop?: boolean;
}

export interface SpriteAnimState {
  elapsed: number;
  frameCursor: number;
  finished: boolean;
}

export function createSpriteAnimState(): SpriteAnimState {
  return { elapsed: 0, frameCursor: 0, finished: false };
}

/** Advances a deterministic sprite-sheet animation clip by `dt` seconds. */
export function stepSpriteAnim(state: SpriteAnimState, clip: SpriteAnimClip, dt: number): number {
  if (clip.frames.length === 0) return 0;
  const safeDt = Math.max(0, Number.isFinite(dt) ? dt : 0);
  const fps = Math.max(0.001, clip.fps);
  state.elapsed += safeDt;
  const rawIdx = Math.floor(state.elapsed * fps);
  if (clip.loop !== false) {
    state.frameCursor = rawIdx % clip.frames.length;
    state.finished = false;
  } else if (rawIdx >= clip.frames.length - 1) {
    state.frameCursor = clip.frames.length - 1;
    state.finished = true;
  } else {
    state.frameCursor = rawIdx;
    state.finished = false;
  }
  return clip.frames[state.frameCursor] ?? 0;
}

/** Computes `[u0, v0, du, dv]` UV rectangle for grid frame `frameIndex` on a `cols x rows` sheet. */
export function getSpriteUvRect(cols: number, rows: number, frameIndex: number, flipX = false): SpriteUvRect {
  const c = Math.max(1, Math.floor(cols));
  const r = Math.max(1, Math.floor(rows));
  const idx = Math.max(0, Math.floor(frameIndex)) % (c * r);
  const col = idx % c;
  const row = Math.floor(idx / c);
  const du = 1 / c;
  const dv = 1 / r;
  if (flipX) return [(col + 1) * du, row * dv, -du, dv];
  return [col * du, row * dv, du, dv];
}

/** Deterministically sorts sprites back-to-front: ascending Z (RH Y-up `-Z` forward) or descending Y (Y-up 2D/2.5D). */
export function sortSpritesByDepth(sprites: readonly SpriteInstance[], axis: "y" | "z" = "z"): SpriteInstance[] {
  const idx = axis === "y" ? 1 : 2;
  const dir = axis === "y" ? -1 : 1;
  return sprites
    .map((s, i) => ({ s, i, key: s.position[idx] ?? 0 }))
    .sort((a, b) => (a.key !== b.key ? (a.key - b.key) * dir : a.i - b.i))
    .map((e) => e.s);
}

export interface TilemapSpritesOptions {
  readonly diffuseLayer: number;
  readonly normalLayer?: number;
  readonly atlasCols: number;
  readonly atlasRows: number;
  readonly plane?: "xy" | "xz";
  readonly zOffset?: number;
  readonly tileIdToFrame?: (tileId: number) => number;
}

/** Builds GPU-ready sprite instances from an LDtk/Level `LevelTileLayer` (skipping empty cell 0). */
export function buildTilemapSprites(layer: LevelTileLayer, opts: TilemapSpritesOptions): SpriteInstance[] {
  const out: SpriteInstance[] = [];
  const plane = opts.plane ?? "xy";
  const ts = layer.tileSize;
  const zOff = opts.zOffset ?? 0;
  for (let row = 0; row < layer.height; row++) {
    for (let col = 0; col < layer.width; col++) {
      const cell = layer.cells[row * layer.width + col] ?? 0;
      if (cell <= 0) continue;
      const frame = opts.tileIdToFrame ? opts.tileIdToFrame(cell) : cell - 1;
      const uvRect = getSpriteUvRect(opts.atlasCols, opts.atlasRows, frame);
      const wx = layer.origin[0] + (col + 0.5) * ts;
      const wy = plane === "xz" ? layer.origin[1] + zOff : layer.origin[1] + (row + 0.5) * ts;
      const wz = plane === "xz" ? layer.origin[2] + (row + 0.5) * ts : layer.origin[2] + zOff;
      out.push({
        position: [wx, wy, wz],
        width: ts,
        height: ts,
        diffuseLayer: opts.diffuseLayer,
        ...(opts.normalLayer !== undefined ? { normalLayer: opts.normalLayer } : {}),
        uvRect,
      });
    }
  }
  return out;
}
