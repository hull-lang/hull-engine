// Shared per-frame SceneEnvironment state and zero-allocation std140 uniform packer.
// Matches `core/scene/uniforms.hull` (`SceneUniformsUniform`, 256 bytes / 64 f32) byte-for-byte.

import {
  applySceneLightingOverrides,
  createSceneLightingRig,
  type SceneLightingOverrides,
  type SceneLightingRig,
  type ScenePaletteName,
  type SceneVec3,
} from "./palette.ts";

export const SCENE_UNIFORMS_BYTES = 256;
export const SCENE_UNIFORMS_FLOATS = 64;

/**
 * Canonical float32 offsets matching Hull's alphabetical std140 layout in
 * `core/scene/uniforms.hull` (`SceneUniformsUniform`, 256 bytes).
 */
export const SCENE_UNIFORM_OFFSETS = {
  /** vec4<f32>(ambientGroundColor.rgb, fog.end) (floats 0..3, bytes 0..15). */
  AMBIENT_GROUND_FOG_END: 0,
  /** vec4<f32>(ambientSkyColor.rgb, fog.start) (floats 4..7, bytes 16..31). */
  AMBIENT_SKY_FOG_START: 4,
  /** vec4<f32>(camPos.xyz, timeSec) (floats 8..11, bytes 32..47). */
  CAM_POS_TIME: 8,
  /** vec4<f32>(fog.color.rgb, fog.density) (floats 12..15, bytes 48..63). */
  FOG_COLOR_DENSITY: 12,
  /** mat4x4<f32> column-major inverse view-projection matrix (floats 16..31, bytes 64..127). */
  INV_VIEW_PROJ: 16,
  /** vec4<f32>(keyLight.color.rgb, exposure) (floats 32..35, bytes 128..143). */
  KEY_COLOR_EXPOSURE: 32,
  /** vec4<f32>(keyLight.direction.xyz, keyLight.intensity) (floats 36..39, bytes 144..159). */
  KEY_DIR_INTENSITY: 36,
  /** vec4<f32>(occlusionGrid.origin.xyz, occlusionGrid.cellSize) (floats 40..43, bytes 160..175). */
  OCCLUSION_ORIGIN_CELL: 40,
  /** mat4x4<f32> column-major view-projection matrix (floats 44..59, bytes 176..239). */
  VIEW_PROJ: 44,
  /** vec4<f32>(windVec.xyz, rimLight.intensity) (floats 60..63, bytes 240..255). */
  WIND_RIM_INTENSITY: 60,
} as const;

export interface SceneOcclusionGrid {
  readonly origin: SceneVec3;
  readonly cellSize: number;
  readonly dims: SceneVec3;
}

export interface SceneEnvironment {
  readonly viewProj: Float32Array;
  readonly invViewProj: Float32Array;
  camPos: SceneVec3;
  lighting: SceneLightingRig;
  windVec: SceneVec3;
  timeSec: number;
  occlusionGrid?: SceneOcclusionGrid;
}

export interface CreateSceneEnvironmentOptions {
  readonly preset?: ScenePaletteName;
  readonly lighting?: SceneLightingRig;
  readonly lightingOverrides?: SceneLightingOverrides;
  readonly viewProj?: Float32Array;
  readonly invViewProj?: Float32Array;
  readonly camPos?: SceneVec3;
  readonly windVec?: SceneVec3;
  readonly timeSec?: number;
  readonly occlusionGrid?: SceneOcclusionGrid;
}

function makeIdentityMat4(): Float32Array {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

export function createSceneEnvironment(opts: CreateSceneEnvironmentOptions = {}): SceneEnvironment {
  const lighting = opts.lighting !== undefined
    ? applySceneLightingOverrides(opts.lighting, opts.lightingOverrides)
    : createSceneLightingRig(opts.preset ?? "daylight", opts.lightingOverrides);
  const viewProj = opts.viewProj ?? makeIdentityMat4();
  const invViewProj = opts.invViewProj ?? makeIdentityMat4();
  if (viewProj.length < 16 || invViewProj.length < 16) {
    throw new RangeError("SceneEnvironment viewProj and invViewProj must each have >= 16 floats");
  }
  return {
    viewProj,
    invViewProj,
    camPos: opts.camPos ?? [0, 0, 0],
    lighting,
    windVec: opts.windVec ?? [0, 0, 0],
    timeSec: opts.timeSec ?? 0,
    ...(opts.occlusionGrid !== undefined ? { occlusionGrid: opts.occlusionGrid } : {}),
  };
}

/**
 * Packs `env` into the canonical 256-byte (`64 f32`) std140 `SceneUniformsUniform` layout
 * declared in `core/scene/uniforms.hull` with zero heap allocations.
 *
 * The compact 256-byte block carries camera matrices, `camPos`/`timeSec`, key light,
 * sky/ground ambient, fog, `windVec`, `rimLight.intensity`, and `occlusionGrid` origin/cellSize.
 * Extended fields (`fillLight`, `rimLight.direction`/`color`, `occlusionGrid.dims`) remain
 * on `SceneEnvironment` for passes with secondary uniform buffers.
 */
export function writeSceneUniforms(dst: Float32Array, env: SceneEnvironment): Float32Array {
  if (dst.length < SCENE_UNIFORMS_FLOATS) {
    throw new RangeError(
      `writeSceneUniforms destination too small (${dst.length} floats < ${SCENE_UNIFORMS_FLOATS})`,
    );
  }
  const vp = env.viewProj;
  const inv = env.invViewProj;
  if (vp.length < 16 || inv.length < 16) {
    throw new RangeError("SceneEnvironment matrices must have >= 16 floats");
  }

  const l = env.lighting;
  // 0..3 (bytes 0..15): ambient_ground_fog_end
  dst[0] = l.ambientGroundColor[0];
  dst[1] = l.ambientGroundColor[1];
  dst[2] = l.ambientGroundColor[2];
  dst[3] = l.fog.end;

  // 4..7 (bytes 16..31): ambient_sky_fog_start
  dst[4] = l.ambientSkyColor[0];
  dst[5] = l.ambientSkyColor[1];
  dst[6] = l.ambientSkyColor[2];
  dst[7] = l.fog.start;

  // 8..11 (bytes 32..47): cam_pos_time
  dst[8] = env.camPos[0];
  dst[9] = env.camPos[1];
  dst[10] = env.camPos[2];
  dst[11] = env.timeSec;

  // 12..15 (bytes 48..63): fog_color_density
  dst[12] = l.fog.color[0];
  dst[13] = l.fog.color[1];
  dst[14] = l.fog.color[2];
  dst[15] = l.fog.density;

  // 16..31 (bytes 64..127): inv_view_proj
  for (let i = 0; i < 16; i++) {
    dst[16 + i] = inv[i] ?? 0;
  }

  // 32..35 (bytes 128..143): key_color_exposure
  dst[32] = l.keyLight.color[0];
  dst[33] = l.keyLight.color[1];
  dst[34] = l.keyLight.color[2];
  dst[35] = l.exposure;

  // 36..39 (bytes 144..159): key_dir_intensity
  dst[36] = l.keyLight.direction[0];
  dst[37] = l.keyLight.direction[1];
  dst[38] = l.keyLight.direction[2];
  dst[39] = l.keyLight.intensity;

  // 40..43 (bytes 160..175): occlusion_origin_cell
  const occ = env.occlusionGrid;
  if (occ !== undefined) {
    dst[40] = occ.origin[0];
    dst[41] = occ.origin[1];
    dst[42] = occ.origin[2];
    dst[43] = occ.cellSize;
  } else {
    dst[40] = 0;
    dst[41] = 0;
    dst[42] = 0;
    dst[43] = 0;
  }

  // 44..59 (bytes 176..239): view_proj
  for (let i = 0; i < 16; i++) {
    dst[44 + i] = vp[i] ?? 0;
  }

  // 60..63 (bytes 240..255): wind_rim_intensity
  dst[60] = env.windVec[0];
  dst[61] = env.windVec[1];
  dst[62] = env.windVec[2];
  dst[63] = l.rimLight.intensity;

  return dst;
}
