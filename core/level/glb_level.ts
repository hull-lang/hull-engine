// Extracts a domain-neutral `LevelDef` from pre-flattened world-space glTF/GLB scene nodes
// using standard naming conventions (`col_solid_*`, `UCX_*`, `spawn_*`, `hazard_*`,
// `trigger_*`, `light_*`, including `.`/`-` duplicate suffixes) without duplicating GLB parsing.

import type {
  LevelDef, LevelEntitySpawn, LevelLight, LevelLightKind,
  LevelPropertyValue, LevelSolidBox, LevelTrigger, Vec3,
} from "./types.ts";
import { computeLevelBounds, DEFAULT_MAX_MATERIAL_ID, readFinite, readVec3 } from "./validate.ts";

export interface GlbLevelNodeInput {
  readonly name?: string;
  readonly translation?: Vec3;
  readonly rotation?: readonly [number, number, number, number];
  readonly scale?: Vec3;
  readonly worldMatrix?: ArrayLike<number>;
  readonly localBoundsMin?: Vec3; readonly localBoundsMax?: Vec3;
  readonly boundsMin?: Vec3; readonly boundsMax?: Vec3;
  readonly extras?: Readonly<Record<string, unknown>>;
}

export interface GlbLevelOptions {
  readonly id?: string; readonly name?: string;
  readonly defaultMaterialId?: number; readonly maxMaterialId?: number;
  readonly unitHalfExtent?: number;
  readonly hazardMode?: "auto" | "trigger" | "spawn" | "both";
}

interface DecomposedNode {
  readonly pos: Vec3; readonly signedScale: Vec3; readonly absScale: Vec3;
  readonly c0: Vec3; readonly c1: Vec3; readonly c2: Vec3;
  readonly yaw: number; readonly negZDir: Vec3;
  readonly normQuat: readonly [number, number, number, number] | null;
}

const SINE_TOL = 1e-3;

function matchesPrefix(lower: string, prefix: string): boolean {
  if (lower === prefix) return true;
  if (!lower.startsWith(prefix)) return false;
  const sep = lower[prefix.length];
  return sep === "_" || sep === "." || sep === "-";
}

function normalize3(x: number, y: number, z: number, fallback: Vec3): Vec3 {
  const len = Math.hypot(x, y, z);
  return len < 1e-6 ? fallback : [(x / len) || 0, (y / len) || 0, (z / len) || 0];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function scaleAxisSign(v: Vec3, s: number): Vec3 {
  return s < 0 ? [-v[0], -v[1], -v[2]] : v;
}

function rotatePointByQuat(
  px: number, py: number, pz: number, qx: number, qy: number, qz: number, qw: number,
): Vec3 {
  const ix = qw * px + qy * pz - qz * py;
  const iy = qw * py + qz * px - qx * pz;
  const iz = qw * pz + qx * py - qy * px;
  const iw = -qx * px - qy * py - qz * pz;
  return [
    ix * qw + iw * -qx + iy * -qz - iz * -qy,
    iy * qw + iw * -qy + iz * -qx - ix * -qz,
    iz * qw + iw * -qz + ix * -qy - iy * -qx,
  ];
}

function decomposeNode(node: GlbLevelNodeInput, ctx: string): DecomposedNode {
  if (node.worldMatrix !== undefined) {
    const m = node.worldMatrix;
    if (m.length < 16) throw new Error(`Invalid ${ctx}.worldMatrix: expected >= 16 floats`);
    const m0 = readFinite(m[0], `${ctx}.m[0]`), m1 = readFinite(m[1], `${ctx}.m[1]`), m2 = readFinite(m[2], `${ctx}.m[2]`);
    const m4 = readFinite(m[4], `${ctx}.m[4]`), m5 = readFinite(m[5], `${ctx}.m[5]`), m6 = readFinite(m[6], `${ctx}.m[6]`);
    const m8 = readFinite(m[8], `${ctx}.m[8]`), m9 = readFinite(m[9], `${ctx}.m[9]`), m10 = readFinite(m[10], `${ctx}.m[10]`);
    const tx = readFinite(m[12], `${ctx}.m[12]`), ty = readFinite(m[13], `${ctx}.m[13]`), tz = readFinite(m[14], `${ctx}.m[14]`);
    const sx = Math.hypot(m0, m1, m2), sy = Math.hypot(m4, m5, m6), sz = Math.hypot(m8, m9, m10);
    let c0 = sx >= 1e-6 ? ([m0 / sx, m1 / sx, m2 / sx] as const) : ([1, 0, 0] as const);
    let c1 = sy >= 1e-6 ? ([m4 / sy, m5 / sy, m6 / sy] as const) : ([0, 1, 0] as const);
    let c2 = sz >= 1e-6 ? ([m8 / sz, m9 / sz, m10 / sz] as const) : ([0, 0, 1] as const);
    // Reconstruct a single degenerate zero-scale axis from the other two via cross product.
    if (sx < 1e-6 && sy >= 1e-6 && sz >= 1e-6) c0 = normalize3(...cross3(c1, c2), [1, 0, 0]);
    else if (sy < 1e-6 && sx >= 1e-6 && sz >= 1e-6) c1 = normalize3(...cross3(c2, c0), [0, 1, 0]);
    else if (sz < 1e-6 && sx >= 1e-6 && sy >= 1e-6) c2 = normalize3(...cross3(c0, c1), [0, 0, 1]);
    const yaw = Math.hypot(c2[0], c2[2]) > 1e-6 ? Math.atan2(c2[0], c2[2]) : 0;
    return {
      pos: [tx, ty, tz], signedScale: [sx, sy, sz], absScale: [sx, sy, sz],
      c0, c1, c2, yaw, negZDir: normalize3(-c2[0], -c2[1], -c2[2], [0, 0, -1]), normQuat: null,
    };
  }

  const pos: Vec3 = node.translation ? readVec3(node.translation, `${ctx}.translation`) : [0, 0, 0];
  const signedScale: Vec3 = node.scale ? readVec3(node.scale, `${ctx}.scale`) : [1, 1, 1];
  const absScale: Vec3 = [Math.abs(signedScale[0]), Math.abs(signedScale[1]), Math.abs(signedScale[2])];
  let r0: Vec3 = [1, 0, 0], r1: Vec3 = [0, 1, 0], r2: Vec3 = [0, 0, 1];
  let normQuat: readonly [number, number, number, number] | null = null;
  if (node.rotation !== undefined) {
    const qx = readFinite(node.rotation[0], `${ctx}.rotation[0]`);
    const qy = readFinite(node.rotation[1], `${ctx}.rotation[1]`);
    const qz = readFinite(node.rotation[2], `${ctx}.rotation[2]`);
    const qw = readFinite(node.rotation[3], `${ctx}.rotation[3]`);
    const qlen = Math.hypot(qx, qy, qz, qw);
    if (qlen < 1e-6) throw new Error(`Invalid ${ctx}.rotation: zero quaternion`);
    const nx = qx / qlen, ny = qy / qlen, nz = qz / qlen, nw = qw / qlen;
    r0 = rotatePointByQuat(1, 0, 0, nx, ny, nz, nw);
    r1 = rotatePointByQuat(0, 1, 0, nx, ny, nz, nw);
    r2 = rotatePointByQuat(0, 0, 1, nx, ny, nz, nw);
    normQuat = [nx, ny, nz, nw];
  }
  const c0 = scaleAxisSign(r0, signedScale[0]);
  const c1 = scaleAxisSign(r1, signedScale[1]);
  const c2 = scaleAxisSign(r2, signedScale[2]);
  const yaw = Math.hypot(c2[0], c2[2]) > 1e-6 ? Math.atan2(c2[0], c2[2]) : 0;
  return { pos, signedScale, absScale, c0, c1, c2, yaw, negZDir: normalize3(-c2[0], -c2[1], -c2[2], [0, 0, -1]), normQuat };
}

function isVerticalAxis(v: Vec3): boolean {
  return Math.hypot(v[0], v[2]) <= SINE_TOL && Math.abs(v[1]) > 0.5;
}

/** Projects a rotated box onto yaw-only collider representation; permutes 90-deg tilts, rejects slopes & shear. */
function resolveYawBoxOrientation(
  dec: DecomposedNode, hx: number, hy: number, hz: number, ctx: string,
): { readonly halfExtents: Vec3; readonly yaw: number } {
  const dot01 = Math.abs(dec.c0[0] * dec.c1[0] + dec.c0[1] * dec.c1[1] + dec.c0[2] * dec.c1[2]);
  const dot02 = Math.abs(dec.c0[0] * dec.c2[0] + dec.c0[1] * dec.c2[1] + dec.c0[2] * dec.c2[2]);
  const dot12 = Math.abs(dec.c1[0] * dec.c2[0] + dec.c1[1] * dec.c2[1] + dec.c1[2] * dec.c2[2]);
  if (dot01 > SINE_TOL || dot02 > SINE_TOL || dot12 > SINE_TOL) {
    throw new Error(`Unsupported sheared worldMatrix on ${ctx}: box colliders require orthogonal axes`);
  }
  if (isVerticalAxis(dec.c1)) return { halfExtents: [hx, hy, hz], yaw: Math.atan2(dec.c2[0], dec.c2[2]) };
  if (isVerticalAxis(dec.c0)) return { halfExtents: [hy, hx, hz], yaw: Math.atan2(dec.c2[0], dec.c2[2]) };
  if (isVerticalAxis(dec.c2)) return { halfExtents: [hx, hz, hy], yaw: Math.atan2(-dec.c0[2], dec.c0[0]) };
  throw new Error(
    `Unsupported non-orthogonal pitch/roll tilt on ${ctx}: yaw-only box colliders support yaw and 90-degree axis rotations`,
  );
}

function resolveBoxGeometry(
  node: GlbLevelNodeInput, dec: DecomposedNode, unitHalfExtent: number, ctx: string,
): { readonly center: Vec3; readonly halfExtents: Vec3; readonly yaw: number; readonly hasExplicitBounds: boolean } {
  if ((node.boundsMin !== undefined) !== (node.boundsMax !== undefined)) {
    throw new Error(`Invalid ${ctx}: boundsMin and boundsMax must both be provided`);
  }
  if ((node.localBoundsMin !== undefined) !== (node.localBoundsMax !== undefined)) {
    throw new Error(`Invalid ${ctx}: localBoundsMin and localBoundsMax must both be provided`);
  }
  if (node.boundsMin !== undefined && node.boundsMax !== undefined) {
    const lo = readVec3(node.boundsMin, `${ctx}.boundsMin`);
    const hi = readVec3(node.boundsMax, `${ctx}.boundsMax`);
    const hx = (hi[0] - lo[0]) * 0.5, hy = (hi[1] - lo[1]) * 0.5, hz = (hi[2] - lo[2]) * 0.5;
    if (hx < 0 || hy < 0 || hz < 0 || (hx === 0 && hy === 0 && hz === 0)) {
      throw new Error(`Invalid ${ctx} world bounds: min exceeds max or zero volume`);
    }
    return { center: [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5], halfExtents: [hx, hy, hz], yaw: 0, hasExplicitBounds: true };
  }

  let center: Vec3 = dec.pos;
  let hx = unitHalfExtent * dec.absScale[0];
  let hy = unitHalfExtent * dec.absScale[1];
  let hz = unitHalfExtent * dec.absScale[2];
  let hasExplicitBounds = false;

  if (node.localBoundsMin !== undefined && node.localBoundsMax !== undefined) {
    const lo = readVec3(node.localBoundsMin, `${ctx}.localBoundsMin`);
    const hi = readVec3(node.localBoundsMax, `${ctx}.localBoundsMax`);
    const lcx = (lo[0] + hi[0]) * 0.5, lcy = (lo[1] + hi[1]) * 0.5, lcz = (lo[2] + hi[2]) * 0.5;
    const lhx = (hi[0] - lo[0]) * 0.5, lhy = (hi[1] - lo[1]) * 0.5, lhz = (hi[2] - lo[2]) * 0.5;
    if (lhx < 0 || lhy < 0 || lhz < 0 || (lhx === 0 && lhy === 0 && lhz === 0)) {
      throw new Error(`Invalid ${ctx} localBounds: min exceeds max or zero volume`);
    }
    hx = lhx * dec.absScale[0]; hy = lhy * dec.absScale[1]; hz = lhz * dec.absScale[2];
    if (node.worldMatrix !== undefined) {
      const m = node.worldMatrix;
      center = [
        (m[0] ?? 0) * lcx + (m[4] ?? 0) * lcy + (m[8] ?? 0) * lcz + (m[12] ?? 0),
        (m[1] ?? 0) * lcx + (m[5] ?? 0) * lcy + (m[9] ?? 0) * lcz + (m[13] ?? 0),
        (m[2] ?? 0) * lcx + (m[6] ?? 0) * lcy + (m[10] ?? 0) * lcz + (m[14] ?? 0),
      ];
    } else {
      const sx = lcx * dec.signedScale[0], sy = lcy * dec.signedScale[1], sz = lcz * dec.signedScale[2];
      const rot = dec.normQuat
        ? rotatePointByQuat(sx, sy, sz, dec.normQuat[0], dec.normQuat[1], dec.normQuat[2], dec.normQuat[3])
        : ([sx, sy, sz] as const);
      center = [dec.pos[0] + rot[0], dec.pos[1] + rot[1], dec.pos[2] + rot[2]];
    }
    hasExplicitBounds = true;
  }

  if (hx === 0 && hy === 0 && hz === 0) throw new Error(`Invalid ${ctx}: zero extent`);
  const oriented = resolveYawBoxOrientation(dec, hx, hy, hz, ctx);
  return { center, halfExtents: oriented.halfExtents, yaw: oriented.yaw, hasExplicitBounds };
}

function extractNodeProperties(
  extras: Readonly<Record<string, unknown>> | undefined, ctx: string,
): Readonly<Record<string, LevelPropertyValue>> {
  if (!extras) return {};
  const out: Record<string, LevelPropertyValue> = {};
  for (const [k, v] of Object.entries(extras)) {
    if (v === null || v === undefined || k === "tags") continue;
    if (typeof v === "string" || typeof v === "boolean") out[k] = v;
    else if (typeof v === "number") {
      if (!Number.isFinite(v)) throw new Error(`Invalid ${ctx}.extras.${k}: non-finite number`);
      out[k] = v;
    } else {
      out[k] = JSON.stringify(v);
    }
  }
  return out;
}

function extractExtraTags(extras: Readonly<Record<string, unknown>> | undefined): readonly string[] {
  if (!extras || !Array.isArray(extras["tags"])) return [];
  return extras["tags"].filter((t): t is string => typeof t === "string" && t.length > 0);
}

function suffixSubtype(rest: string, fallback: string): string {
  const cleaned = rest.replace(/^[_.-]+/, "");
  if (cleaned.length === 0) return fallback;
  const first = cleaned.split(/[_.-]/)[0];
  return first && first.length > 0 ? first.toLowerCase() : fallback;
}

/** Extracts solids, spawns, triggers, hazards, and lights from pre-flattened world-space glTF/GLB nodes. */
export function extractLevelFromGlbNodes(
  nodes: readonly GlbLevelNodeInput[], opts: GlbLevelOptions = {},
): LevelDef {
  const id = opts.id ?? "glb_level";
  const name = opts.name ?? id;
  const maxMatId = opts.maxMaterialId ?? DEFAULT_MAX_MATERIAL_ID;
  const defaultMatId = opts.defaultMaterialId ?? 1;
  const unitHalfExtent = opts.unitHalfExtent ?? 0.5;
  const hazardMode = opts.hazardMode ?? "auto";
  if (!Number.isFinite(unitHalfExtent) || unitHalfExtent <= 0) throw new Error("GlbLevelOptions.unitHalfExtent must be > 0");
  if (!Number.isInteger(defaultMatId) || defaultMatId < 0 || defaultMatId > maxMatId) {
    throw new Error(`Invalid defaultMaterialId=${defaultMatId} (max=${maxMatId})`);
  }

  const solids: LevelSolidBox[] = [];
  const spawns: LevelEntitySpawn[] = [];
  const triggers: LevelTrigger[] = [];
  const lights: LevelLight[] = [];

  for (let i = 0; i < nodes.length; i++) {
    const node = nodes[i];
    if (!node || typeof node.name !== "string") continue;
    const rawName = node.name.trim();
    if (rawName.length === 0) continue;
    const lower = rawName.toLowerCase();
    const ctx = `nodes[${i}]("${rawName}")`;

    if (matchesPrefix(lower, "col_solid") || matchesPrefix(lower, "ucx")) {
      const dec = decomposeNode(node, ctx);
      const geom = resolveBoxGeometry(node, dec, unitHalfExtent, ctx);
      const rawMat = node.extras?.["materialId"];
      let materialId = defaultMatId;
      if (rawMat !== undefined) {
        if (typeof rawMat !== "number" || !Number.isInteger(rawMat) || rawMat < 0 || rawMat > maxMatId) {
          throw new Error(`Invalid ${ctx}.extras.materialId=${String(rawMat)} (expected int in [0, ${maxMatId}])`);
        }
        materialId = rawMat;
      }
      const tags = extractExtraTags(node.extras);
      solids.push({ id: rawName, center: geom.center, halfExtents: geom.halfExtents, yaw: geom.yaw, materialId, layer: 2, mask: 1, propFlags: 1, ...(tags.length > 0 ? { tags } : {}) });
    } else if (matchesPrefix(lower, "spawn")) {
      const dec = decomposeNode(node, ctx);
      const subtype = suffixSubtype(rawName.slice(5), "entity");
      const uniformScale = Math.max((dec.absScale[0] + dec.absScale[1] + dec.absScale[2]) / 3, 1e-4);
      const tags = Array.from(new Set(["spawn", subtype, ...extractExtraTags(node.extras)]));
      spawns.push({ id: rawName, kind: subtype, position: dec.pos, yaw: dec.yaw, scale: uniformScale, tags, properties: extractNodeProperties(node.extras, ctx) });
    } else if (matchesPrefix(lower, "trigger")) {
      const dec = decomposeNode(node, ctx);
      const geom = resolveBoxGeometry(node, dec, unitHalfExtent, ctx);
      const subtype = suffixSubtype(rawName.slice(7), "zone");
      const tags = Array.from(new Set(["trigger", subtype, ...extractExtraTags(node.extras)]));
      triggers.push({ id: rawName, kind: subtype, center: geom.center, halfExtents: geom.halfExtents, yaw: geom.yaw, tags, properties: extractNodeProperties(node.extras, ctx) });
    } else if (matchesPrefix(lower, "hazard")) {
      const dec = decomposeNode(node, ctx);
      const hasBounds = node.boundsMin !== undefined || node.boundsMax !== undefined || node.localBoundsMin !== undefined || node.localBoundsMax !== undefined;
      const emitTrigger = hazardMode === "trigger" || hazardMode === "both" || (hazardMode === "auto" && hasBounds);
      const emitSpawn = hazardMode === "spawn" || hazardMode === "both" || (hazardMode === "auto" && !hasBounds);
      const subtype = suffixSubtype(rawName.slice(6), "hazard");
      const tags = Array.from(new Set(["hazard", subtype, ...extractExtraTags(node.extras)]));
      const props = extractNodeProperties(node.extras, ctx);
      if (emitTrigger) {
        const geom = resolveBoxGeometry(node, dec, unitHalfExtent, ctx);
        triggers.push({ id: rawName, kind: "hazard", center: geom.center, halfExtents: geom.halfExtents, yaw: geom.yaw, tags, properties: props });
      }
      if (emitSpawn) {
        const uniformScale = Math.max((dec.absScale[0] + dec.absScale[1] + dec.absScale[2]) / 3, 1e-4);
        spawns.push({ id: rawName, kind: "hazard", position: dec.pos, yaw: dec.yaw, scale: uniformScale, tags, properties: props });
      }
    } else if (matchesPrefix(lower, "light")) {
      const dec = decomposeNode(node, ctx);
      const subtype = suffixSubtype(rawName.slice(5), "point");
      const extraKind = node.extras?.["lightKind"] ?? node.extras?.["kind"];
      const kind: LevelLightKind =
        extraKind === "directional" || extraKind === "point" || extraKind === "spot"
          ? extraKind
          : subtype === "dir" || subtype === "directional" || subtype === "sun"
            ? "directional"
            : subtype === "spot" ? "spot" : "point";
      let dir = dec.negZDir;
      if (node.extras?.["direction"] !== undefined) {
        const rawDir = readVec3(node.extras["direction"], `${ctx}.extras.direction`);
        const dlen = Math.hypot(rawDir[0], rawDir[1], rawDir[2]);
        if (dlen < 1e-6) throw new Error(`Invalid ${ctx}.extras.direction: zero vector`);
        dir = [rawDir[0] / dlen, rawDir[1] / dlen, rawDir[2] / dlen];
      }
      const color = node.extras?.["color"] !== undefined ? readVec3(node.extras["color"], `${ctx}.extras.color`) : ([1, 1, 1] as const);
      if (color[0] < 0 || color[1] < 0 || color[2] < 0) throw new Error(`Invalid ${ctx}.extras.color: negative channel`);
      const intensity = node.extras?.["intensity"] === undefined ? 1 : readFinite(node.extras["intensity"], `${ctx}.extras.intensity`);
      if (intensity < 0) throw new Error(`Invalid ${ctx}.extras.intensity: must be >= 0`);
      const range = node.extras?.["range"] === undefined ? (kind === "directional" ? 0 : 12) : readFinite(node.extras["range"], `${ctx}.extras.range`);
      if (range < 0) throw new Error(`Invalid ${ctx}.extras.range: must be >= 0`);
      const innerConeRad = node.extras?.["innerConeRad"] === undefined ? undefined : readFinite(node.extras["innerConeRad"], `${ctx}.extras.innerConeRad`);
      const outerConeRad = node.extras?.["outerConeRad"] === undefined ? undefined : readFinite(node.extras["outerConeRad"], `${ctx}.extras.outerConeRad`);
      if (innerConeRad !== undefined && (innerConeRad < 0 || innerConeRad > Math.PI)) throw new Error(`Invalid ${ctx}.extras.innerConeRad`);
      if (outerConeRad !== undefined && (outerConeRad < 0 || outerConeRad > Math.PI)) throw new Error(`Invalid ${ctx}.extras.outerConeRad`);
      if (innerConeRad !== undefined && outerConeRad !== undefined && innerConeRad > outerConeRad) throw new Error(`Invalid ${ctx}: innerConeRad > outerConeRad`);
      lights.push({
        id: rawName, kind, position: dec.pos, direction: dir, color, intensity, range,
        ...(innerConeRad !== undefined ? { innerConeRad } : {}),
        ...(outerConeRad !== undefined ? { outerConeRad } : {}),
      });
    }
  }

  const bounds = computeLevelBounds(solids, spawns, triggers, lights);
  return {
    version: 1, id, name, coordinateSpace: "3d",
    boundsMin: bounds.boundsMin, boundsMax: bounds.boundsMax,
    solids, spawns, triggers, lights, tileLayers: [], surfaces: [], metadata: { source: "glb_nodes" },
  };
}

export { extractLevelFromGlb, type ExtractLevelFromGlbOptions } from "./glb_file.ts";
