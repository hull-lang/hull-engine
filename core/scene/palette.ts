// Opt-in scene lighting and atmosphere palettes with unconstrained user overrides.
// Presets provide fast starting points; zero forced luminance or saturation clamps.
// Light `direction` follows shader `L` convention: unit vector pointing TOWARD the light source.

export type SceneVec3 = readonly [number, number, number];

export type ScenePaletteName =
  | "dark_moody"
  | "daylight"
  | "overcast"
  | "warm_dusk"
  | "vibrant_stylized";

export interface DirectionalLightRig {
  /** Unit vector pointing toward the light source (shader L convention, e.g. +Y = overhead sun). */
  readonly direction: SceneVec3;
  readonly color: SceneVec3;
  readonly intensity: number;
}

export interface SceneFogConfig {
  readonly color: SceneVec3;
  readonly start: number;
  readonly end: number;
  readonly density: number;
}

export interface SceneLightingRig {
  readonly keyLight: DirectionalLightRig;
  readonly fillLight: DirectionalLightRig;
  readonly rimLight: DirectionalLightRig;
  readonly ambientSkyColor: SceneVec3;
  readonly ambientGroundColor: SceneVec3;
  readonly fog: SceneFogConfig;
  readonly exposure: number;
}

export interface ScenePalette {
  readonly name: ScenePaletteName;
  readonly lighting: SceneLightingRig;
}

export interface DirectionalLightOverrides {
  readonly direction?: SceneVec3;
  readonly color?: SceneVec3;
  readonly intensity?: number;
}

export interface SceneFogOverrides {
  readonly color?: SceneVec3;
  readonly start?: number;
  readonly end?: number;
  readonly density?: number;
}

export interface SceneLightingOverrides {
  readonly keyLight?: DirectionalLightOverrides;
  readonly fillLight?: DirectionalLightOverrides;
  readonly rimLight?: DirectionalLightOverrides;
  readonly ambientSkyColor?: SceneVec3;
  readonly ambientGroundColor?: SceneVec3;
  readonly fog?: SceneFogOverrides;
  readonly exposure?: number;
}

function normalizeVec3(v: SceneVec3, label: string): SceneVec3 {
  const x = v[0], y = v[1], z = v[2];
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    throw new Error(`Invalid ${label}: expected finite vec3`);
  }
  const len = Math.hypot(x, y, z);
  if (len < 1e-6) {
    throw new Error(`Invalid ${label}: direction vector cannot be zero`);
  }
  return [x / len, y / len, z / len];
}

function validateColor(v: SceneVec3, label: string): SceneVec3 {
  const r = v[0], g = v[1], b = v[2];
  if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
    throw new Error(`Invalid ${label}: expected finite RGB values`);
  }
  if (r < 0 || g < 0 || b < 0) {
    throw new Error(`Invalid ${label}: RGB channels must be >= 0`);
  }
  return [r, g, b];
}

function validateNonNegFinite(v: number, label: string): number {
  if (!Number.isFinite(v) || v < 0) {
    throw new Error(`Invalid ${label}: expected finite number >= 0`);
  }
  return v;
}

function validateFinite(v: number, label: string): number {
  if (!Number.isFinite(v)) {
    throw new Error(`Invalid ${label}: expected finite number`);
  }
  return v;
}

function mergeLight(
  base: DirectionalLightRig,
  over: DirectionalLightOverrides | undefined,
  label: string,
): DirectionalLightRig {
  const dir = normalizeVec3(over?.direction ?? base.direction, `${label}.direction`);
  const color = validateColor(over?.color ?? base.color, `${label}.color`);
  const intensity = validateNonNegFinite(over?.intensity ?? base.intensity, `${label}.intensity`);
  return { direction: dir, color, intensity };
}

export const SCENE_PALETTES: Readonly<Record<ScenePaletteName, ScenePalette>> = {
  dark_moody: {
    name: "dark_moody",
    lighting: {
      keyLight: { direction: normalizeVec3([0.45, 0.62, -0.64], "dark_moody.key"), color: [1.0, 0.84, 0.68], intensity: 1.15 },
      fillLight: { direction: normalizeVec3([-0.65, 0.35, 0.67], "dark_moody.fill"), color: [0.30, 0.44, 0.68], intensity: 0.42 },
      rimLight: { direction: normalizeVec3([-0.32, 0.48, -0.82], "dark_moody.rim"), color: [0.46, 0.68, 1.0], intensity: 0.85 },
      ambientSkyColor: [0.09, 0.13, 0.21],
      ambientGroundColor: [0.04, 0.05, 0.07],
      fog: { color: [0.05, 0.07, 0.11], start: 22.0, end: 240.0, density: 0.68 },
      exposure: 1.08,
    },
  },
  daylight: {
    name: "daylight",
    lighting: {
      keyLight: { direction: normalizeVec3([0.42, 0.72, -0.55], "daylight.key"), color: [1.0, 0.96, 0.88], intensity: 2.2 },
      fillLight: { direction: normalizeVec3([-0.55, 0.45, 0.70], "daylight.fill"), color: [0.64, 0.80, 1.0], intensity: 0.55 },
      rimLight: { direction: normalizeVec3([-0.40, 0.32, -0.86], "daylight.rim"), color: [0.95, 0.98, 1.0], intensity: 0.45 },
      ambientSkyColor: [0.44, 0.66, 0.94],
      ambientGroundColor: [0.24, 0.22, 0.18],
      fog: { color: [0.62, 0.78, 0.95], start: 80.0, end: 850.0, density: 0.28 },
      exposure: 1.0,
    },
  },
  overcast: {
    name: "overcast",
    lighting: {
      keyLight: { direction: normalizeVec3([0.28, 0.86, -0.42], "overcast.key"), color: [0.88, 0.91, 0.95], intensity: 1.25 },
      fillLight: { direction: normalizeVec3([-0.50, 0.60, 0.62], "overcast.fill"), color: [0.68, 0.73, 0.80], intensity: 0.65 },
      rimLight: { direction: normalizeVec3([-0.20, 0.55, -0.81], "overcast.rim"), color: [0.82, 0.86, 0.92], intensity: 0.35 },
      ambientSkyColor: [0.46, 0.50, 0.56],
      ambientGroundColor: [0.24, 0.25, 0.27],
      fog: { color: [0.54, 0.58, 0.63], start: 36.0, end: 460.0, density: 0.58 },
      exposure: 1.05,
    },
  },
  warm_dusk: {
    name: "warm_dusk",
    lighting: {
      keyLight: { direction: normalizeVec3([0.74, 0.24, -0.63], "warm_dusk.key"), color: [1.0, 0.56, 0.28], intensity: 1.85 },
      fillLight: { direction: normalizeVec3([-0.58, 0.44, 0.68], "warm_dusk.fill"), color: [0.42, 0.38, 0.68], intensity: 0.52 },
      rimLight: { direction: normalizeVec3([-0.68, 0.30, -0.67], "warm_dusk.rim"), color: [1.0, 0.68, 0.42], intensity: 0.75 },
      ambientSkyColor: [0.28, 0.22, 0.42],
      ambientGroundColor: [0.16, 0.11, 0.10],
      fog: { color: [0.46, 0.28, 0.26], start: 35.0, end: 520.0, density: 0.46 },
      exposure: 1.05,
    },
  },
  vibrant_stylized: {
    name: "vibrant_stylized",
    lighting: {
      keyLight: { direction: normalizeVec3([0.48, 0.70, -0.53], "vibrant_stylized.key"), color: [1.0, 0.94, 0.72], intensity: 2.35 },
      fillLight: { direction: normalizeVec3([-0.62, 0.40, 0.67], "vibrant_stylized.fill"), color: [0.28, 0.76, 1.0], intensity: 0.75 },
      rimLight: { direction: normalizeVec3([-0.36, 0.44, -0.82], "vibrant_stylized.rim"), color: [1.0, 0.42, 0.78], intensity: 0.95 },
      ambientSkyColor: [0.26, 0.68, 1.0],
      ambientGroundColor: [0.34, 0.24, 0.42],
      fog: { color: [0.44, 0.78, 1.0], start: 90.0, end: 900.0, density: 0.20 },
      exposure: 1.12,
    },
  },
};

/**
 * Applies unconstrained overrides onto an existing `SceneLightingRig`.
 * Values are validated for finiteness and non-negativity — never luminance- or saturation-clamped.
 */
export function applySceneLightingOverrides(
  base: SceneLightingRig,
  overrides?: SceneLightingOverrides,
): SceneLightingRig {
  const fogOver = overrides?.fog;
  const fogStart = validateFinite(fogOver?.start ?? base.fog.start, "fog.start");
  const fogEnd = validateFinite(fogOver?.end ?? base.fog.end, "fog.end");
  const fogDensity = validateNonNegFinite(fogOver?.density ?? base.fog.density, "fog.density");
  const fogColor = validateColor(fogOver?.color ?? base.fog.color, "fog.color");
  const exposure = validateNonNegFinite(overrides?.exposure ?? base.exposure, "exposure");

  return {
    keyLight: mergeLight(base.keyLight, overrides?.keyLight, "keyLight"),
    fillLight: mergeLight(base.fillLight, overrides?.fillLight, "fillLight"),
    rimLight: mergeLight(base.rimLight, overrides?.rimLight, "rimLight"),
    ambientSkyColor: validateColor(overrides?.ambientSkyColor ?? base.ambientSkyColor, "ambientSkyColor"),
    ambientGroundColor: validateColor(overrides?.ambientGroundColor ?? base.ambientGroundColor, "ambientGroundColor"),
    fog: { color: fogColor, start: fogStart, end: fogEnd, density: fogDensity },
    exposure,
  };
}

/**
 * Creates a `SceneLightingRig` from an opt-in preset with unconstrained overrides.
 * Values are validated for finiteness and non-negativity — never luminance- or saturation-clamped.
 */
export function createSceneLightingRig(
  preset: ScenePaletteName = "daylight",
  overrides?: SceneLightingOverrides,
): SceneLightingRig {
  return applySceneLightingOverrides(SCENE_PALETTES[preset].lighting, overrides);
}
