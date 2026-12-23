// Strict SoA slab binary codec, enum/handle decoder, snapshot, restore, and migration helpers.

import {
  migrateHullSlab,
  type CpuTuneConfig,
  type HullCpuTuneSpace,
  type HullSlabColumnLayoutLike,
  type HullSlabLayoutLike,
  type HullSlabMigrationResult,
  type HullSlabTableLayoutLike,
} from "@hull-lang/sdk";

export interface RichColumnLayout extends HullSlabColumnLayoutLike {
  readonly relOffset?: number;
  readonly elemType: string;
  readonly handleTarget?: string;
  readonly enumName?: string;
}

export interface RichTableLayout extends HullSlabTableLayoutLike {
  readonly baseOffset: number;
  readonly lenOffset: number;
  readonly orderOffset: number;
  readonly gensOffset: number;
  readonly policy?: "reject" | "ring" | "lru" | "drop_newest";
  readonly ephemeral?: boolean;
  readonly columns: Readonly<Record<string, RichColumnLayout>>;
}

export interface RichHullLayout extends HullSlabLayoutLike {
  readonly layoutHash: string;
  readonly buildHash?: string;
  readonly totalBytes: number;
  readonly minPages: number;
  readonly enums?: Readonly<Record<string, readonly string[]>>;
  readonly tables: Readonly<Record<string, RichTableLayout>>;
}

export interface HullProgramBase {
  readonly memory: WebAssembly.Memory;
  readonly disposed: boolean;
  readonly exports?: Readonly<Record<string, unknown>>;
  setTuneConfig?(fnName: string, tile: number, unroll: number): void;
  getTuneConfig?(fnName: string): CpuTuneConfig;
  dispose(): void;
}

export interface HullProgramModuleLike<TProg extends HullProgramBase = HullProgramBase> {
  readonly HULL_LAYOUT: RichHullLayout;
  readonly HULL_TUNE_SPACES?: Readonly<Record<string, HullCpuTuneSpace>>;
  readonly createProgram: (memory?: WebAssembly.Memory) => TProg;
  readonly createProgramStreaming?: (
    url: string,
    opts?: { readonly memory?: WebAssembly.Memory },
  ) => Promise<TProg>;
  readonly wasmUrl?: string;
}

export interface DecodedHandle {
  readonly raw: number;
  readonly slot: number;
  readonly gen: number;
  readonly isNull: boolean;
  readonly alive: boolean | null;
  readonly target: string | null;
  readonly formatted: string;
}

export interface DecodedCell {
  readonly raw: number;
  readonly display: string | number | boolean;
  readonly elemType: string;
  readonly enumName?: string;
  readonly handle?: DecodedHandle;
}

export function hasOwn(obj: object, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(obj, key);
}

export function toBytes(input: Uint8Array | ArrayBuffer): Uint8Array {
  return input instanceof Uint8Array ? input : new Uint8Array(input);
}

export function readRawElement(
  view: DataView,
  byteOffset: number,
  elemType: string,
  elemSize: number,
): number {
  if (byteOffset < 0 || byteOffset + elemSize > view.byteLength) return 0;
  switch (elemType) {
    case "f32": return view.getFloat32(byteOffset, true);
    case "f64": return view.getFloat64(byteOffset, true);
    case "i32": return view.getInt32(byteOffset, true);
    case "u32":
    case "handle": return view.getUint32(byteOffset, true);
    case "i16": return view.getInt16(byteOffset, true);
    case "u16": return view.getUint16(byteOffset, true);
    case "i8": return view.getInt8(byteOffset);
    case "u8":
    case "bool":
    case "enum": return view.getUint8(byteOffset);
    default:
      if (elemSize === 1) return view.getUint8(byteOffset);
      if (elemSize === 2) return view.getUint16(byteOffset, true);
      if (elemSize === 4) return view.getUint32(byteOffset, true);
      return view.getFloat64(byteOffset, true);
  }
}

export function decodeEnumValue(
  raw: number,
  layout: RichHullLayout,
  enumName: string,
): string {
  const variants =
    layout.enums && hasOwn(layout.enums, enumName) ? layout.enums[enumName] : undefined;
  const name = variants?.[raw];
  return name !== undefined ? name : `${enumName}(${raw})`;
}

/** Strictly encodes an enum ordinal or variant name against `layout.enums[enumName]`. */
export function encodeEnumValue(
  value: number | string,
  layout: RichHullLayout,
  enumName: string,
): number {
  const variants =
    layout.enums && hasOwn(layout.enums, enumName) ? layout.enums[enumName] : undefined;
  if (!variants || variants.length === 0) {
    throw new Error(`Unknown enum "${enumName}" in Hull layout`);
  }

  if (typeof value === "number") {
    if (!Number.isInteger(value) || value < 0 || value >= variants.length) {
      throw new RangeError(`Enum ordinal ${value} out of range [0, ${variants.length - 1}] for ${enumName}`);
    }
    return value;
  }
  const trimmed = value.trim();
  const idx = variants.indexOf(trimmed);
  if (idx >= 0) return idx;
  if (trimmed !== "") {
    const asNum = Number(trimmed);
    if (Number.isInteger(asNum)) {
      if (asNum < 0 || asNum >= variants.length) {
        throw new RangeError(`Enum ordinal ${asNum} out of range [0, ${variants.length - 1}] for ${enumName}`);
      }
      return asNum;
    }
  }
  throw new Error(`Unknown enum variant "${value}" for ${enumName}`);
}

/**
 * Writes a raw element into a slab DataView.
 * For `enum` columns, strictly validates against `layout.enums[enumName]` when supplied
 * and throws on out-of-range ordinals (e.g. 255) or unknown variant names.
 */
export function writeRawElement(
  view: DataView,
  byteOffset: number,
  elemType: string,
  elemSize: number,
  value: number | string,
  layout?: RichHullLayout,
  enumName?: string,
): void {
  if (byteOffset < 0 || byteOffset + elemSize > view.byteLength) {
    throw new RangeError(`Out-of-bounds slab write at byte offset ${byteOffset} (size ${elemSize})`);
  }

  if (elemType === "enum") {
    let ordinal: number;
    if (layout !== undefined && enumName !== undefined) {
      ordinal = encodeEnumValue(value, layout, enumName);
    } else if (typeof value === "string") {
      throw new Error("Cannot write enum string without layout and enumName");
    } else if (!Number.isInteger(value) || value < 0 || value > 255) {
      throw new RangeError(`Enum ordinal ${value} out of valid u8 range [0, 255]`);
    } else {
      ordinal = value;
    }
    view.setUint8(byteOffset, ordinal);
    return;
  }

  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new RangeError(`Invalid numeric slab write value "${String(value)}" for ${elemType}`);
  }

  switch (elemType) {
    case "f32": view.setFloat32(byteOffset, value, true); return;
    case "f64": view.setFloat64(byteOffset, value, true); return;
    case "i32": view.setInt32(byteOffset, value | 0, true); return;
    case "u32":
    case "handle": view.setUint32(byteOffset, value >>> 0, true); return;
    case "i16": view.setInt16(byteOffset, value | 0, true); return;
    case "u16": view.setUint16(byteOffset, value & 0xffff, true); return;
    case "i8": view.setInt8(byteOffset, value | 0); return;
    case "u8":
    case "bool": view.setUint8(byteOffset, value & 0xff); return;
    default:
      if (elemSize === 1) view.setUint8(byteOffset, value & 0xff);
      else if (elemSize === 2) view.setUint16(byteOffset, value & 0xffff, true);
      else if (elemSize === 4) view.setUint32(byteOffset, value >>> 0, true);
      else view.setFloat64(byteOffset, value, true);
  }
}

export function decodeHandle(
  raw: number,
  layout?: RichHullLayout,
  targetTable?: string,
  memBytes?: Uint8Array,
): DecodedHandle {
  const u = raw >>> 0;
  const slot = u & 0xffff;
  const gen = (u >>> 16) & 0xffff;
  const target = targetTable ?? null;
  if (u === 0) {
    return { raw: 0, slot: 0, gen: 0, isNull: true, alive: false, target, formatted: target ? `${target}(null)` : "null(0,0)" };
  }
  let alive: boolean | null = null;
  if (layout && targetTable && memBytes && hasOwn(layout.tables, targetTable)) {
    const tbl = layout.tables[targetTable];
    if (tbl && slot < tbl.capacity && tbl.gensOffset + (slot + 1) * 2 <= memBytes.byteLength) {
      const dv = new DataView(memBytes.buffer, memBytes.byteOffset, memBytes.byteLength);
      const liveGen = dv.getUint16(tbl.gensOffset + slot * 2, true);
      alive = (gen & 1) === 1 && liveGen === gen;
    } else {
      alive = false;
    }
  }
  const label = target ?? "Handle";
  const statusSuffix = alive === false ? ",stale" : "";
  return { raw: u, slot, gen, isNull: false, alive, target, formatted: `${label}(slot=${slot},gen=${gen}${statusSuffix})` };
}

export function decodeCell(
  memBytes: Uint8Array,
  layout: RichHullLayout,
  col: RichColumnLayout,
  index: number,
): DecodedCell {
  const view = new DataView(memBytes.buffer, memBytes.byteOffset, memBytes.byteLength);
  const raw = readRawElement(view, col.offset + index * col.elemSize, col.elemType, col.elemSize);
  if (col.elemType === "enum" && col.enumName) {
    const label = decodeEnumValue(raw, layout, col.enumName);
    return { raw, display: label, elemType: col.elemType, enumName: col.enumName };
  }
  if (col.elemType === "handle") {
    const handle = decodeHandle(raw, layout, col.handleTarget, memBytes);
    return { raw: handle.raw, display: handle.formatted, elemType: col.elemType, handle };
  }
  if (col.elemType === "bool") {
    return { raw, display: raw !== 0, elemType: col.elemType };
  }
  return { raw, display: raw, elemType: col.elemType };
}

/** Captures linear memory `[0, layout.totalBytes)` into `dst` (or a fresh Uint8Array). */
export function snapshotSlab(
  memory: WebAssembly.Memory,
  layout: RichHullLayout,
  dst?: Uint8Array,
): Uint8Array {
  const total = layout.totalBytes;
  if (memory.buffer.byteLength < total) {
    throw new RangeError(
      `Slab memory too small for snapshot (${memory.buffer.byteLength}B < ${total}B)`,
    );
  }
  const out = dst ?? new Uint8Array(total);
  if (out.byteLength < total) {
    throw new RangeError(`Snapshot destination too small (${out.byteLength}B < ${total}B)`);
  }
  out.set(new Uint8Array(memory.buffer, 0, total), 0);
  return out;
}

/** Validates byteLength and layoutHash, then restores/migrates a snapshot into `memory`. */
export function restoreSlab(
  memory: WebAssembly.Memory,
  layout: RichHullLayout,
  snap: Uint8Array | ArrayBuffer,
  fromLayout?: RichHullLayout,
): HullSlabMigrationResult {
  const src = toBytes(snap);
  const sourceLayout = fromLayout ?? layout;
  if (sourceLayout.layoutHash.length === 0 || layout.layoutHash.length === 0) {
    throw new Error("Slab restore requires non-empty layoutHash");
  }
  if (src.byteLength < sourceLayout.totalBytes) {
    throw new RangeError(
      `Snapshot truncated (${src.byteLength}B < expected ${sourceLayout.totalBytes}B)`,
    );
  }
  if (memory.buffer.byteLength < layout.totalBytes) {
    throw new RangeError(
      `Target slab memory too small (${memory.buffer.byteLength}B < ${layout.totalBytes}B)`,
    );
  }
  if (
    fromLayout !== undefined &&
    fromLayout.layoutHash === layout.layoutHash &&
    fromLayout.totalBytes !== layout.totalBytes
  ) {
    throw new Error(
      `Corrupt layout metadata: matching layoutHash "${layout.layoutHash}" with differing totalBytes (${fromLayout.totalBytes} vs ${layout.totalBytes})`,
    );
  }
  return migrateHullSlab(sourceLayout, src, layout, memory.buffer);
}

/** Migrates slab bytes from `oldLayout` into `newLayout` with strict bounds checks. */
export function migrateSlab(
  oldLayout: RichHullLayout,
  oldBytes: Uint8Array | ArrayBuffer,
  newLayout: RichHullLayout,
  newBytes: Uint8Array | ArrayBuffer,
): HullSlabMigrationResult {
  const src = toBytes(oldBytes);
  const dst = toBytes(newBytes);
  if (src.byteLength < oldLayout.totalBytes) {
    throw new RangeError(
      `Source slab truncated (${src.byteLength}B < ${oldLayout.totalBytes}B)`,
    );
  }
  if (dst.byteLength < newLayout.totalBytes) {
    throw new RangeError(
      `Destination slab too small (${dst.byteLength}B < ${newLayout.totalBytes}B)`,
    );
  }
  return migrateHullSlab(oldLayout, src, newLayout, dst);
}
