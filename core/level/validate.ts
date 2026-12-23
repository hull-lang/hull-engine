// Shared strict parsing and bounds helpers for `core/level/`.

import type {
  LevelCoordinateSpace,
  LevelEntitySpawn,
  LevelLight,
  LevelPropertyValue,
  LevelSolidBox,
  LevelTileLayer,
  LevelTrigger,
  Vec3,
} from "./types.ts";

export const DEFAULT_MAX_MATERIAL_ID = 255;
export const MAX_U32 = 0xffffffff;

export function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

export function readFinite(v: unknown, label: string): number {
  if (typeof v !== "number" || !Number.isFinite(v)) {
    throw new Error(`Invalid ${label}: expected finite number`);
  }
  return v;
}

export function readIntRange(v: unknown, min: number, max: number, label: string): number {
  const n = readFinite(v, label);
  if (!Number.isInteger(n) || n < min || n > max) {
    throw new Error(`Invalid ${label}: ${n} out of integer range [${min}, ${max}]`);
  }
  return n;
}

export function readVec3(v: unknown, label: string): Vec3 {
  if (!Array.isArray(v) || v.length !== 3) {
    throw new Error(`Invalid ${label}: expected 3-element numeric tuple`);
  }
  return [
    readFinite(v[0], `${label}[0]`),
    readFinite(v[1], `${label}[1]`),
    readFinite(v[2], `${label}[2]`),
  ];
}

export function readHalfExtents(v: unknown, label: string): Vec3 {
  const he = readVec3(v, label);
  if (he[0] < 0 || he[1] < 0 || he[2] < 0) {
    throw new Error(`Invalid ${label}: negative size not allowed`);
  }
  if (he[0] === 0 && he[1] === 0 && he[2] === 0) {
    throw new Error(`Invalid ${label}: halfExtents must have at least one positive axis`);
  }
  return he;
}

export function readStringArray(v: unknown, label: string): readonly string[] {
  if (v === undefined) return [];
  if (!Array.isArray(v)) throw new Error(`Invalid ${label}: expected string array`);
  const out: string[] = [];
  for (let i = 0; i < v.length; i++) {
    const item = v[i];
    if (typeof item !== "string") throw new Error(`Invalid ${label}[${i}]: expected string`);
    out.push(item);
  }
  return out;
}

export function readProperties(v: unknown, label: string): Readonly<Record<string, LevelPropertyValue>> {
  if (v === undefined) return {};
  if (!isRecord(v)) throw new Error(`Invalid ${label}: expected object`);
  const out: Record<string, LevelPropertyValue> = {};
  for (const [k, val] of Object.entries(v)) {
    if (typeof val === "string" || typeof val === "boolean") {
      out[k] = val;
    } else if (typeof val === "number" && Number.isFinite(val)) {
      out[k] = val;
    } else {
      throw new Error(`Invalid ${label}.${k}: expected string, boolean, or finite number`);
    }
  }
  return out;
}

export function computeLevelBounds(
  solids: readonly LevelSolidBox[],
  spawns: readonly LevelEntitySpawn[],
  triggers: readonly LevelTrigger[],
  lights: readonly LevelLight[] = [],
  tileLayers: readonly LevelTileLayer[] = [],
  coordinateSpace: LevelCoordinateSpace = "3d",
): { readonly boundsMin: Vec3; readonly boundsMax: Vec3 } {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  const expand = (x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): void => {
    if (x0 < minX) minX = x0;
    if (y0 < minY) minY = y0;
    if (z0 < minZ) minZ = z0;
    if (x1 > maxX) maxX = x1;
    if (y1 > maxY) maxY = y1;
    if (z1 > maxZ) maxZ = z1;
  };
  for (const s of solids) {
    const cy = Math.abs(Math.cos(s.yaw));
    const sy = Math.abs(Math.sin(s.yaw));
    const rx = s.halfExtents[0] * cy + s.halfExtents[2] * sy;
    const rz = s.halfExtents[0] * sy + s.halfExtents[2] * cy;
    expand(
      s.center[0] - rx, s.center[1] - s.halfExtents[1], s.center[2] - rz,
      s.center[0] + rx, s.center[1] + s.halfExtents[1], s.center[2] + rz,
    );
  }
  for (const t of triggers) {
    const cy = Math.abs(Math.cos(t.yaw));
    const sy = Math.abs(Math.sin(t.yaw));
    const rx = t.halfExtents[0] * cy + t.halfExtents[2] * sy;
    const rz = t.halfExtents[0] * sy + t.halfExtents[2] * cy;
    expand(
      t.center[0] - rx, t.center[1] - t.halfExtents[1], t.center[2] - rz,
      t.center[0] + rx, t.center[1] + t.halfExtents[1], t.center[2] + rz,
    );
  }
  for (const sp of spawns) {
    expand(sp.position[0], sp.position[1], sp.position[2], sp.position[0], sp.position[1], sp.position[2]);
  }
  // Directional lights are infinite and carry no spatial position; include only punctual lights.
  for (const lt of lights) {
    if (lt.kind === "directional") continue;
    expand(lt.position[0], lt.position[1], lt.position[2], lt.position[0], lt.position[1], lt.position[2]);
  }
  for (const layer of tileLayers) {
    if (layer.width === 0 || layer.height === 0) continue;
    const spanW = layer.width * layer.tileSize;
    const spanH = layer.height * layer.tileSize;
    const ox = layer.origin[0], oy = layer.origin[1], oz = layer.origin[2];
    if (coordinateSpace === "2d") {
      expand(ox, oy, oz, ox + spanW, oy + spanH, oz);
    } else {
      expand(ox, oy, oz, ox + spanW, oy, oz + spanH);
    }
  }
  if (!Number.isFinite(minX)) return { boundsMin: [0, 0, 0], boundsMax: [0, 0, 0] };
  return { boundsMin: [minX, minY, minZ], boundsMax: [maxX, maxY, maxZ] };
}
