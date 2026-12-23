// Strict JSON level parser, LDtk adapter entry point, and zero-allocation slab hydration
// targeting `core/slab.hull` (`Transforms`, `Colliders`) and `core/surface.hull` (`SurfaceMaterials`).

import type {
  LevelCoordinateSpace,
  LevelDef,
  LevelEntitySpawn,
  LevelLight,
  LevelLightKind,
  LevelSolidBox,
  LevelSurfaceDef,
  LevelTileLayer,
  LevelTrigger,
} from "./types.ts";
import {
  computeLevelBounds,
  DEFAULT_MAX_MATERIAL_ID,
  isRecord,
  MAX_U32,
  readFinite,
  readHalfExtents,
  readIntRange,
  readProperties,
  readStringArray,
  readVec3,
} from "./validate.ts";

export { hydrateLevelToSlab } from "./hydrate.ts";
export { parseLdtkLevel, type LdtkParseOptions } from "./ldtk.ts";

export interface ParseLevelJsonOptions {
  readonly maxMaterialId?: number;
}

function parseSolid(raw: unknown, idx: number, maxMatId: number): LevelSolidBox {
  const ctx = `solids[${idx}]`;
  if (!isRecord(raw)) throw new Error(`Invalid ${ctx}: expected object`);
  const id = raw["id"] === undefined ? `solid_${idx}` : raw["id"];
  if (typeof id !== "string" || id.length === 0) throw new Error(`Invalid ${ctx}.id`);
  const center = readVec3(raw["center"], `${ctx}.center`);
  const halfExtents = readHalfExtents(raw["halfExtents"], `${ctx}.halfExtents`);
  const yaw = raw["yaw"] === undefined ? 0 : readFinite(raw["yaw"], `${ctx}.yaw`);
  const materialId = raw["materialId"] === undefined ? 1 : readIntRange(raw["materialId"], 0, maxMatId, `${ctx}.materialId`);
  const layer = raw["layer"] === undefined ? 2 : readIntRange(raw["layer"], 0, MAX_U32, `${ctx}.layer`);
  const mask = raw["mask"] === undefined ? 1 : readIntRange(raw["mask"], 0, MAX_U32, `${ctx}.mask`);
  const propFlags = raw["propFlags"] === undefined ? 1 : readIntRange(raw["propFlags"], 0, MAX_U32, `${ctx}.propFlags`);
  const base: LevelSolidBox = { id, center, halfExtents, yaw, materialId, layer, mask, propFlags };
  if (raw["tags"] !== undefined) return { ...base, tags: readStringArray(raw["tags"], `${ctx}.tags`) };
  return base;
}

function parseLight(raw: unknown, idx: number): LevelLight {
  const ctx = `lights[${idx}]`;
  if (!isRecord(raw)) throw new Error(`Invalid ${ctx}: expected object`);
  const id = raw["id"] === undefined ? `light_${idx}` : raw["id"];
  if (typeof id !== "string" || id.length === 0) throw new Error(`Invalid ${ctx}.id`);
  const kindRaw = raw["kind"];
  if (kindRaw !== "directional" && kindRaw !== "point" && kindRaw !== "spot") {
    throw new Error(`Invalid ${ctx}.kind: expected "directional" | "point" | "spot"`);
  }
  const kind: LevelLightKind = kindRaw;
  const position = raw["position"] === undefined ? ([0, 0, 0] as const) : readVec3(raw["position"], `${ctx}.position`);
  const rawDir = raw["direction"] === undefined ? ([0, -1, 0] as const) : readVec3(raw["direction"], `${ctx}.direction`);
  const dirLen = Math.hypot(rawDir[0], rawDir[1], rawDir[2]);
  if ((kind === "directional" || kind === "spot") && dirLen < 1e-6) {
    throw new Error(`Invalid ${ctx}.direction: zero vector`);
  }
  const direction: readonly [number, number, number] =
    dirLen >= 1e-6 ? [rawDir[0] / dirLen, rawDir[1] / dirLen, rawDir[2] / dirLen] : [0, -1, 0];
  const color = raw["color"] === undefined ? ([1, 1, 1] as const) : readVec3(raw["color"], `${ctx}.color`);
  if (color[0] < 0 || color[1] < 0 || color[2] < 0) throw new Error(`Invalid ${ctx}.color: negative channel`);
  const intensity = raw["intensity"] === undefined ? 1 : readFinite(raw["intensity"], `${ctx}.intensity`);
  if (intensity < 0) throw new Error(`Invalid ${ctx}.intensity: must be >= 0`);
  const defaultRange = kind === "directional" ? 0 : 12;
  const range = raw["range"] === undefined ? defaultRange : readFinite(raw["range"], `${ctx}.range`);
  if (range < 0) throw new Error(`Invalid ${ctx}.range: must be >= 0`);
  const innerConeRad = raw["innerConeRad"] === undefined ? undefined : readFinite(raw["innerConeRad"], `${ctx}.innerConeRad`);
  const outerConeRad = raw["outerConeRad"] === undefined ? undefined : readFinite(raw["outerConeRad"], `${ctx}.outerConeRad`);
  if (innerConeRad !== undefined && (innerConeRad < 0 || innerConeRad > Math.PI)) throw new Error(`Invalid ${ctx}.innerConeRad`);
  if (outerConeRad !== undefined && (outerConeRad < 0 || outerConeRad > Math.PI)) throw new Error(`Invalid ${ctx}.outerConeRad`);
  if (innerConeRad !== undefined && outerConeRad !== undefined && innerConeRad > outerConeRad) {
    throw new Error(`Invalid ${ctx}: innerConeRad > outerConeRad`);
  }
  return {
    id, kind, position, direction, color, intensity, range,
    ...(innerConeRad !== undefined ? { innerConeRad } : {}),
    ...(outerConeRad !== undefined ? { outerConeRad } : {}),
  };
}

/** Strictly parses raw JSON input into a validated `LevelDef` (parse, don't validate). */
export function parseLevelJson(raw: unknown, opts: ParseLevelJsonOptions = {}): LevelDef {
  if (!isRecord(raw)) throw new Error("Level JSON root must be an object");
  const maxMatId = opts.maxMaterialId ?? DEFAULT_MAX_MATERIAL_ID;
  if (!Number.isInteger(maxMatId) || maxMatId < 0) throw new Error(`Invalid maxMaterialId: ${maxMatId}`);

  const id = raw["id"];
  if (typeof id !== "string" || id.length === 0) throw new Error("Level JSON missing non-empty string `id`");
  const name = raw["name"] === undefined ? id : raw["name"];
  if (typeof name !== "string" || name.length === 0) throw new Error("Invalid level `name`");
  const version = raw["version"] === undefined ? 1 : readIntRange(raw["version"], 1, 1_000_000, "version");
  const csRaw = raw["coordinateSpace"] ?? "3d";
  if (csRaw !== "2d" && csRaw !== "2.5d" && csRaw !== "3d") {
    throw new Error(`Invalid coordinateSpace "${String(csRaw)}"`);
  }
  const coordinateSpace: LevelCoordinateSpace = csRaw;

  const parseArr = <T>(key: string, fn: (item: unknown, i: number) => T): T[] => {
    const val = raw[key];
    if (val === undefined) return [];
    if (!Array.isArray(val)) throw new Error(`Invalid level.${key}: expected array`);
    return val.map(fn);
  };

  const solids = parseArr("solids", (item, i) => parseSolid(item, i, maxMatId));
  const spawns = parseArr<LevelEntitySpawn>("spawns", (item, i) => {
    const ctx = `spawns[${i}]`;
    if (!isRecord(item)) throw new Error(`Invalid ${ctx}: expected object`);
    const sid = item["id"] === undefined ? `spawn_${i}` : item["id"];
    if (typeof sid !== "string" || sid.length === 0) throw new Error(`Invalid ${ctx}.id`);
    const kind = item["kind"];
    if (typeof kind !== "string" || kind.length === 0) throw new Error(`Invalid ${ctx}.kind`);
    const position = readVec3(item["position"], `${ctx}.position`);
    const yaw = item["yaw"] === undefined ? 0 : readFinite(item["yaw"], `${ctx}.yaw`);
    const scale = item["scale"] === undefined ? 1 : readFinite(item["scale"], `${ctx}.scale`);
    if (scale <= 0) throw new Error(`Invalid ${ctx}.scale: must be > 0`);
    return {
      id: sid, kind, position, yaw, scale,
      tags: readStringArray(item["tags"], `${ctx}.tags`),
      properties: readProperties(item["properties"], `${ctx}.properties`),
    };
  });
  const triggers = parseArr<LevelTrigger>("triggers", (item, i) => {
    const ctx = `triggers[${i}]`;
    if (!isRecord(item)) throw new Error(`Invalid ${ctx}: expected object`);
    const tid = item["id"] === undefined ? `trigger_${i}` : item["id"];
    if (typeof tid !== "string" || tid.length === 0) throw new Error(`Invalid ${ctx}.id`);
    const kind = item["kind"];
    if (typeof kind !== "string" || kind.length === 0) throw new Error(`Invalid ${ctx}.kind`);
    return {
      id: tid, kind,
      center: readVec3(item["center"], `${ctx}.center`),
      halfExtents: readHalfExtents(item["halfExtents"], `${ctx}.halfExtents`),
      yaw: item["yaw"] === undefined ? 0 : readFinite(item["yaw"], `${ctx}.yaw`),
      tags: readStringArray(item["tags"], `${ctx}.tags`),
      properties: readProperties(item["properties"], `${ctx}.properties`),
    };
  });
  const lights = parseArr("lights", (item, i) => parseLight(item, i));
  const tileLayers = parseArr<LevelTileLayer>("tileLayers", (item, i) => {
    const ctx = `tileLayers[${i}]`;
    if (!isRecord(item)) throw new Error(`Invalid ${ctx}: expected object`);
    const lid = item["id"] === undefined ? `layer_${i}` : item["id"];
    if (typeof lid !== "string" || lid.length === 0) throw new Error(`Invalid ${ctx}.id`);
    const width = readIntRange(item["width"], 0, 1_000_000, `${ctx}.width`);
    const height = readIntRange(item["height"], 0, 1_000_000, `${ctx}.height`);
    const tileSize = readFinite(item["tileSize"], `${ctx}.tileSize`);
    if (tileSize <= 0) throw new Error(`Invalid ${ctx}.tileSize: must be > 0`);
    const origin = item["origin"] === undefined ? ([0, 0, 0] as const) : readVec3(item["origin"], `${ctx}.origin`);
    const cellsRaw = item["cells"];
    if (!Array.isArray(cellsRaw) || cellsRaw.length !== width * height) {
      throw new Error(`Invalid ${ctx}.cells: expected length ${width * height}`);
    }
    const cells = cellsRaw.map((c, ci) => readIntRange(c, 0, MAX_U32, `${ctx}.cells[${ci}]`));
    return { id: lid, width, height, tileSize, origin, cells };
  });
  const surfaces = parseArr<LevelSurfaceDef>("surfaces", (item, i) => {
    const ctx = `surfaces[${i}]`;
    if (!isRecord(item)) throw new Error(`Invalid ${ctx}: expected object`);
    const sid = readIntRange(item["id"], 0, maxMatId, `${ctx}.id`);
    const friction = item["friction"] === undefined ? 1 : readFinite(item["friction"], `${ctx}.friction`);
    const restitution = item["restitution"] === undefined ? 0 : readFinite(item["restitution"], `${ctx}.restitution`);
    const drag = item["drag"] === undefined ? 0 : readFinite(item["drag"], `${ctx}.drag`);
    const roughness = item["roughness"] === undefined ? 0.7 : readFinite(item["roughness"], `${ctx}.roughness`);
    const metallic = item["metallic"] === undefined ? 0 : readFinite(item["metallic"], `${ctx}.metallic`);
    if (friction < 0 || restitution < 0 || drag < 0) throw new Error(`Invalid ${ctx}: negative physics value`);
    if (roughness < 0 || roughness > 1 || metallic < 0 || metallic > 1) {
      throw new Error(`Invalid ${ctx}: roughness/metallic out of [0, 1]`);
    }
    const flags = item["flags"] === undefined ? 1 : readIntRange(item["flags"], 0, MAX_U32, `${ctx}.flags`);
    const colorU32 = item["colorU32"] === undefined ? 0xffcccccc : readIntRange(item["colorU32"], 0, MAX_U32, `${ctx}.colorU32`);
    const sName = item["name"];
    if (sName !== undefined && typeof sName !== "string") throw new Error(`Invalid ${ctx}.name`);
    return {
      id: sid, ...(sName !== undefined ? { name: sName } : {}),
      friction, restitution, drag, flags, colorU32, roughness, metallic,
    };
  });

  const computed = computeLevelBounds(solids, spawns, triggers, lights, tileLayers, coordinateSpace);
  const boundsMin = raw["boundsMin"] === undefined ? computed.boundsMin : readVec3(raw["boundsMin"], "boundsMin");
  const boundsMax = raw["boundsMax"] === undefined ? computed.boundsMax : readVec3(raw["boundsMax"], "boundsMax");
  if (boundsMin[0] > boundsMax[0] || boundsMin[1] > boundsMax[1] || boundsMin[2] > boundsMax[2]) {
    throw new Error("Invalid level bounds: boundsMin exceeds boundsMax");
  }
  return {
    version, id, name, coordinateSpace, boundsMin, boundsMax,
    solids, spawns, triggers, lights, tileLayers, surfaces,
    metadata: readProperties(raw["metadata"], "metadata"),
  };
}
