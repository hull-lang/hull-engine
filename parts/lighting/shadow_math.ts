// Pure TypeScript directional shadow frustum math (zero `.hull?render` imports so unit tests
// and CPU-only callers can import without Vite shader bundling).

import { mat4LookAt, mat4Mul, mat4Ortho } from "../../core/render/camera.ts";

export interface TexelSnapShadowOptions {
  /** Unit vector pointing TOWARD the directional light (matching SceneUniforms key_dir convention). */
  readonly lightDir: readonly [number, number, number];
  readonly focusPos: readonly [number, number, number];
  readonly orthoExtent: number;
  readonly mapSize: number;
  readonly depthRange?: number;
}

const TMP_VIEW = new Float32Array(16);
const TMP_PROJ = new Float32Array(16);

/** Computes a texel-snapped orthographic directional light view-projection matrix (eliminates swimming). */
export function computeTexelSnappedLightViewProj(out: Float32Array, opts: TexelSnapShadowOptions): Float32Array {
  const lx = opts.lightDir[0], ly = opts.lightDir[1], lz = opts.lightDir[2];
  const len = Math.hypot(lx, ly, lz) || 1;
  const dx = lx / len, dy = ly / len, dz = lz / len;
  const extent = Math.max(opts.orthoExtent, 0.5);
  const range = Math.max(opts.depthRange ?? extent * 4, 2.0);
  const halfRange = range * 0.5;
  const fx = opts.focusPos[0], fy = opts.focusPos[1], fz = opts.focusPos[2];

  const upY = Math.abs(dy) > 0.98 ? 0 : 1;
  const upZ = Math.abs(dy) > 0.98 ? 1 : 0;
  mat4LookAt(TMP_VIEW, fx + dx * halfRange, fy + dy * halfRange, fz + dz * halfRange, fx, fy, fz, undefined, 0, upY, upZ);

  // Snap focus origin in light-view XY to whole shadow-map texels
  const worldPerTexel = (extent * 2) / Math.max(1, opts.mapSize);
  const v0 = TMP_VIEW[0] ?? 1, v4 = TMP_VIEW[4] ?? 0, v8 = TMP_VIEW[8] ?? 0;
  const v1 = TMP_VIEW[1] ?? 0, v5 = TMP_VIEW[5] ?? 1, v9 = TMP_VIEW[9] ?? 0;
  const cx = v0 * fx + v4 * fy + v8 * fz;
  const cy = v1 * fx + v5 * fy + v9 * fz;
  const snapX = Math.floor(cx / worldPerTexel) * worldPerTexel - cx;
  const snapY = Math.floor(cy / worldPerTexel) * worldPerTexel - cy;

  mat4Ortho(TMP_PROJ, -extent + snapX, extent + snapX, -extent + snapY, extent + snapY, 0.1, range);
  return mat4Mul(out, TMP_PROJ, TMP_VIEW);
}
