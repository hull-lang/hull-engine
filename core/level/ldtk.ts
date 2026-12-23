// LDtk JSON compatibility adapter converting LDtk projects or standalone levels
// into domain-neutral `LevelDef` with greedy 2D IntGrid rectangle merging.

import type {
  LevelDef,
  LevelEntitySpawn,
  LevelPropertyValue,
  LevelSolidBox,
  LevelTileLayer,
  LevelTrigger,
  Vec3,
} from "./types.ts";
import {
  DEFAULT_MAX_MATERIAL_ID,
  isRecord,
  readFinite,
  readIntRange,
  readStringArray,
} from "./validate.ts";

export interface LdtkParseOptions {
  readonly levelIndex?: number;
  readonly levelIdentifier?: string;
  readonly pixelsPerUnit?: number;
  readonly plane?: "xy" | "xz";
  readonly invertY?: boolean;
  readonly solidDepth?: number;
  readonly solidIntGridValues?: readonly number[];
  readonly triggerPrefix?: string;
  readonly maxMaterialId?: number;
}

interface MergedGridRect {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  val: number;
}

function mergeIntGridRects(
  cells: readonly number[],
  w: number,
  h: number,
  solidSet: ReadonlySet<number> | null,
): MergedGridRect[] {
  const done: MergedGridRect[] = [];
  let active = new Map<string, MergedGridRect>();
  for (let y = 0; y < h; y++) {
    const next = new Map<string, MergedGridRect>();
    let x = 0;
    while (x < w) {
      const val = cells[y * w + x] ?? 0;
      const isSolid = solidSet ? solidSet.has(val) : val > 0;
      if (!isSolid) {
        x++;
        continue;
      }
      const x0 = x;
      while (x < w && (cells[y * w + x] ?? 0) === val) x++;
      const key = `${x0}:${x}:${val}`;
      const prev = active.get(key);
      if (prev) {
        prev.y1 = y + 1;
        next.set(key, prev);
        active.delete(key);
      } else {
        next.set(key, { x0, x1: x, y0: y, y1: y + 1, val });
      }
    }
    for (const rect of active.values()) done.push(rect);
    active = next;
  }
  for (const rect of active.values()) done.push(rect);
  return done;
}

function inferPixelsPerUnit(layersRaw: readonly unknown[]): number {
  for (let i = 0; i < layersRaw.length; i++) {
    const layer = layersRaw[i];
    if (!isRecord(layer)) continue;
    const gs = layer["__gridSize"];
    if (typeof gs === "number" && Number.isFinite(gs) && gs > 0) return gs;
  }
  return 16;
}

function serializeLdtkField(fv: unknown, label: string): LevelPropertyValue | undefined {
  if (fv === null || fv === undefined) return undefined;
  if (typeof fv === "string" || typeof fv === "boolean") return fv;
  if (typeof fv === "number") {
    if (!Number.isFinite(fv)) throw new Error(`Invalid LDtk field ${label}: non-finite number`);
    return fv;
  }
  // Preserve structured LDtk fields (GridPoint, arrays, paths) losslessly as JSON strings.
  return JSON.stringify(fv);
}

/** Converts standard LDtk project JSON (`levels[]`) or standalone level JSON into a `LevelDef`. */
export function parseLdtkLevel(raw: unknown, opts: LdtkParseOptions = {}): LevelDef {
  if (!isRecord(raw)) throw new Error("LDtk JSON root must be an object");
  const maxMatId = opts.maxMaterialId ?? DEFAULT_MAX_MATERIAL_ID;
  if (!Number.isInteger(maxMatId) || maxMatId < 0) throw new Error(`Invalid maxMaterialId: ${maxMatId}`);
  const solidDepth = opts.solidDepth ?? 1;
  if (!Number.isFinite(solidDepth) || solidDepth <= 0) throw new Error("LDtk solidDepth must be > 0");
  const plane = opts.plane ?? "xy";
  const invertY = opts.invertY ?? (plane === "xy");
  const triggerPrefix = (opts.triggerPrefix ?? "trigger_").toLowerCase();
  const solidSet = opts.solidIntGridValues ? new Set(opts.solidIntGridValues) : null;

  let levelObj: Record<string, unknown>;
  if (Array.isArray(raw["levels"])) {
    const levels = raw["levels"];
    let found: unknown;
    if (opts.levelIdentifier !== undefined) {
      found = levels.find((l) => isRecord(l) && l["identifier"] === opts.levelIdentifier);
      if (!found) throw new Error(`LDtk level "${opts.levelIdentifier}" not found`);
    } else {
      const idx = opts.levelIndex ?? 0;
      if (!Number.isInteger(idx) || idx < 0 || idx >= levels.length) {
        throw new Error(`LDtk levelIndex=${idx} out of bounds (${levels.length})`);
      }
      found = levels[idx];
    }
    if (!isRecord(found)) throw new Error("LDtk level entry must be an object");
    levelObj = found;
  } else {
    levelObj = raw;
  }

  const id =
    typeof levelObj["identifier"] === "string" && levelObj["identifier"].length > 0
      ? levelObj["identifier"]
      : "ldtk_level";
  const pxWid = readFinite(levelObj["pxWid"], "ldtk.pxWid");
  const pxHei = readFinite(levelObj["pxHei"], "ldtk.pxHei");
  if (pxWid < 0 || pxHei < 0) throw new Error("LDtk pxWid/pxHei must be non-negative");
  const layersRaw = levelObj["layerInstances"];
  if (!Array.isArray(layersRaw)) throw new Error("LDtk level missing layerInstances array");

  const ppu = opts.pixelsPerUnit ?? inferPixelsPerUnit(layersRaw);
  if (!Number.isFinite(ppu) || ppu <= 0) throw new Error("LDtk pixelsPerUnit must be > 0");

  const mapPoint = (
    pxX: number,
    pxY: number,
    halfW: number,
    halfH: number,
  ): { readonly center: Vec3; readonly halfExtents: Vec3 } => {
    const wx = pxX / ppu;
    const mappedY = (invertY ? pxHei - pxY : pxY) / ppu;
    const hw = halfW / ppu;
    const hh = halfH / ppu;
    const hd = solidDepth * 0.5;
    return plane === "xz"
      ? { center: [wx, hd, mappedY], halfExtents: [hw, hd, hh] }
      : { center: [wx, mappedY, 0], halfExtents: [hw, hh, hd] };
  };

  const solids: LevelSolidBox[] = [];
  const spawns: LevelEntitySpawn[] = [];
  const triggers: LevelTrigger[] = [];
  const tileLayers: LevelTileLayer[] = [];

  for (let li = 0; li < layersRaw.length; li++) {
    const layer = layersRaw[li];
    if (!isRecord(layer)) throw new Error(`LDtk layerInstances[${li}] must be an object`);
    const lId = typeof layer["__identifier"] === "string" && layer["__identifier"].length > 0
      ? layer["__identifier"]
      : `layer_${li}`;
    const offX = layer["__pxTotalOffsetX"] === undefined ? 0 : readFinite(layer["__pxTotalOffsetX"], `${lId}.__pxTotalOffsetX`);
    const offY = layer["__pxTotalOffsetY"] === undefined ? 0 : readFinite(layer["__pxTotalOffsetY"], `${lId}.__pxTotalOffsetY`);

    if (Array.isArray(layer["intGridCsv"]) && layer["intGridCsv"].length > 0) {
      const cWid = readIntRange(layer["__cWid"], 0, 1_000_000, `${lId}.__cWid`);
      const cHei = readIntRange(layer["__cHei"], 0, 1_000_000, `${lId}.__cHei`);
      const gridSize = readFinite(layer["__gridSize"], `${lId}.__gridSize`);
      if (gridSize <= 0) throw new Error(`LDtk ${lId}.__gridSize must be > 0`);
      const csv = layer["intGridCsv"].map((c, ci) => readIntRange(c, 0, maxMatId, `${lId}.intGridCsv[${ci}]`));
      if (csv.length !== cWid * cHei) throw new Error(`LDtk ${lId}.intGridCsv length mismatch`);
      let tileCells: readonly number[] = csv;
      if (invertY && cHei > 1) {
        const flipped: number[] = new Array(csv.length);
        for (let row = 0; row < cHei; row++) {
          const srcRow = (cHei - 1 - row) * cWid;
          const dstRow = row * cWid;
          for (let col = 0; col < cWid; col++) {
            flipped[dstRow + col] = csv[srcRow + col] ?? 0;
          }
        }
        tileCells = flipped;
      }
      const minAxisPx = invertY ? pxHei - offY - cHei * gridSize : offY;
      const origin: Vec3 = plane === "xz"
        ? [offX / ppu, 0, minAxisPx / ppu]
        : [offX / ppu, minAxisPx / ppu, 0];
      tileLayers.push({ id: lId, width: cWid, height: cHei, tileSize: gridSize / ppu, origin, cells: tileCells });

      const rects = mergeIntGridRects(csv, cWid, cHei, solidSet);
      for (let ri = 0; ri < rects.length; ri++) {
        const r = rects[ri];
        if (!r) continue;
        const pxCenterX = offX + (r.x0 + r.x1) * 0.5 * gridSize;
        const pxCenterY = offY + (r.y0 + r.y1) * 0.5 * gridSize;
        const mapped = mapPoint(
          pxCenterX,
          pxCenterY,
          (r.x1 - r.x0) * 0.5 * gridSize,
          (r.y1 - r.y0) * 0.5 * gridSize,
        );
        solids.push({
          id: `${lId}_solid_${ri}`,
          center: mapped.center,
          halfExtents: mapped.halfExtents,
          yaw: 0,
          materialId: r.val,
          layer: 2,
          mask: 1,
          propFlags: 1,
        });
      }
    }

    if (Array.isArray(layer["entityInstances"])) {
      const entities = layer["entityInstances"];
      for (let ei = 0; ei < entities.length; ei++) {
        const ent = entities[ei];
        if (!isRecord(ent)) throw new Error(`LDtk ${lId}.entityInstances[${ei}] must be an object`);
        const kind = typeof ent["__identifier"] === "string" && ent["__identifier"].length > 0
          ? ent["__identifier"]
          : `entity_${ei}`;
        const eid = typeof ent["iid"] === "string" && ent["iid"].length > 0 ? ent["iid"] : `${kind}_${ei}`;
        const px = ent["px"];
        if (!Array.isArray(px) || px.length !== 2) throw new Error(`LDtk ${eid} missing px tuple`);
        const entW = ent["width"] === undefined ? 0 : readFinite(ent["width"], `${eid}.width`);
        const entH = ent["height"] === undefined ? 0 : readFinite(ent["height"], `${eid}.height`);
        if (entW < 0 || entH < 0) throw new Error(`LDtk ${eid} has negative width/height`);
        const rawPivot = ent["__pivot"];
        const pivX = Array.isArray(rawPivot) && rawPivot.length === 2 ? readFinite(rawPivot[0], `${eid}.pivot[0]`) : 0.5;
        const pivY = Array.isArray(rawPivot) && rawPivot.length === 2 ? readFinite(rawPivot[1], `${eid}.pivot[1]`) : 0.5;
        const cx = offX + readFinite(px[0], `${eid}.px[0]`) + (0.5 - pivX) * entW;
        const cy = offY + readFinite(px[1], `${eid}.px[1]`) + (0.5 - pivY) * entH;
        const tags = ent["__tags"] === undefined ? [] : readStringArray(ent["__tags"], `${eid}.__tags`);
        const props: Record<string, LevelPropertyValue> = {};
        if (Array.isArray(ent["fieldInstances"])) {
          for (const fi of ent["fieldInstances"]) {
            if (!isRecord(fi) || typeof fi["__identifier"] !== "string") continue;
            const serialized = serializeLdtkField(fi["__value"], `${eid}.${fi["__identifier"]}`);
            if (serialized !== undefined) props[fi["__identifier"]] = serialized;
          }
        }
        const isTrigger = kind.toLowerCase().startsWith(triggerPrefix) || tags.some((t) => t.toLowerCase() === "trigger");
        // Only apply default half-tile fallback when dimension is strictly zero.
        const halfW = entW > 0 ? entW * 0.5 : ppu * 0.5;
        const halfH = entH > 0 ? entH * 0.5 : ppu * 0.5;
        const mapped = mapPoint(cx, cy, halfW, halfH);
        if (isTrigger) {
          triggers.push({ id: eid, kind, center: mapped.center, halfExtents: mapped.halfExtents, yaw: 0, tags, properties: props });
        } else {
          spawns.push({ id: eid, kind, position: mapped.center, yaw: 0, scale: 1, tags, properties: props });
        }
      }
    }
  }

  const wMaxX = pxWid / ppu;
  const wMaxY = pxHei / ppu;
  const boundsMin: Vec3 = plane === "xz" ? [0, 0, 0] : [0, 0, -solidDepth * 0.5];
  const boundsMax: Vec3 = plane === "xz" ? [wMaxX, solidDepth, wMaxY] : [wMaxX, wMaxY, solidDepth * 0.5];
  return {
    version: 1,
    id,
    name: id,
    coordinateSpace: plane === "xz" ? "2.5d" : "2d",
    boundsMin,
    boundsMax,
    solids,
    spawns,
    triggers,
    lights: [],
    tileLayers,
    surfaces: [],
    metadata: { source: "ldtk" },
  };
}
