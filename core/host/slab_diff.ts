// Byte-exact structural SoA slab differ detecting length, generation, and column deltas.

import {
  decodeEnumValue,
  decodeHandle,
  readRawElement,
  toBytes,
  type DecodedHandle,
  type RichHullLayout,
} from "./slab_codec.ts";

export interface SlabCellDiff {
  readonly table: string;
  readonly row: number;
  readonly column: string;
  readonly elemType: string;
  readonly oldRaw: number;
  readonly newRaw: number;
  readonly oldValue: string | number | boolean | DecodedHandle;
  readonly newValue: string | number | boolean | DecodedHandle;
  readonly enumName?: string;
  readonly handleTarget?: string;
}

export interface DiffSlabsOptions {
  readonly tables?: readonly string[];
  readonly excludeTables?: readonly string[];
  readonly floatTolerance?: number;
  readonly maxDiffs?: number;
  readonly includeLenChanges?: boolean;
}

function bytesRangeEqual(
  a: Uint8Array,
  b: Uint8Array,
  offset: number,
  byteLength: number,
): boolean {
  const end = offset + byteLength;
  if (end > a.byteLength || end > b.byteLength) return false;
  for (let i = offset; i < end; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/**
 * Diffs two SoA slab snapshots against `layout`.
 * Throws on truncated snapshots (`byteLength < layout.totalBytes`), detects generation-only
 * (`gens`) mutations even when column values match, and optionally tracks `__len__` changes.
 */
export function diffSlabs(
  snapA: Uint8Array | ArrayBuffer,
  snapB: Uint8Array | ArrayBuffer,
  layout: RichHullLayout,
  opts: DiffSlabsOptions = {},
): SlabCellDiff[] {
  const a = toBytes(snapA);
  const b = toBytes(snapB);
  if (a.byteLength < layout.totalBytes) {
    throw new RangeError(
      `diffSlabs: snapA truncated (${a.byteLength}B < layout.totalBytes ${layout.totalBytes}B)`,
    );
  }
  if (b.byteLength < layout.totalBytes) {
    throw new RangeError(
      `diffSlabs: snapB truncated (${b.byteLength}B < layout.totalBytes ${layout.totalBytes}B)`,
    );
  }

  const viewA = new DataView(a.buffer, a.byteOffset, a.byteLength);
  const viewB = new DataView(b.buffer, b.byteOffset, b.byteLength);

  const includeSet = opts.tables ? new Set(opts.tables) : null;
  const excludeSet = opts.excludeTables ? new Set(opts.excludeTables) : null;
  const eps = opts.floatTolerance ?? 0;
  const maxDiffs = opts.maxDiffs ?? Number.POSITIVE_INFINITY;
  const includeLen = opts.includeLenChanges ?? true;

  const diffs: SlabCellDiff[] = [];

  for (const tableName of Object.keys(layout.tables)) {
    if (includeSet && !includeSet.has(tableName)) continue;
    if (excludeSet && excludeSet.has(tableName)) continue;
    const tbl = layout.tables[tableName];
    if (!tbl || tbl.gpuOnly) continue;

    if (includeLen && tbl.lenOffset + 4 <= layout.totalBytes) {
      const lenA = viewA.getUint32(tbl.lenOffset, true);
      const lenB = viewB.getUint32(tbl.lenOffset, true);
      if (lenA !== lenB) {
        diffs.push({
          table: tableName,
          row: 0,
          column: "__len__",
          elemType: "u32",
          oldRaw: lenA,
          newRaw: lenB,
          oldValue: lenA,
          newValue: lenB,
        });
        if (diffs.length >= maxDiffs) return diffs;
      }
    }

    const gensBytes = tbl.capacity * 2;
    if (
      gensBytes > 0 &&
      tbl.gensOffset + gensBytes <= layout.totalBytes &&
      !bytesRangeEqual(a, b, tbl.gensOffset, gensBytes)
    ) {
      for (let slot = 0; slot < tbl.capacity; slot++) {
        const off = tbl.gensOffset + slot * 2;
        const genA = viewA.getUint16(off, true);
        const genB = viewB.getUint16(off, true);
        if (genA !== genB) {
          diffs.push({
            table: tableName,
            row: slot,
            column: "__gen__",
            elemType: "u16",
            oldRaw: genA,
            newRaw: genB,
            oldValue: genA,
            newValue: genB,
          });
          if (diffs.length >= maxDiffs) return diffs;
        }
      }
    }

    for (const colName of Object.keys(tbl.columns)) {
      const col = tbl.columns[colName];
      if (!col || col.bytes <= 0) continue;
      if (bytesRangeEqual(a, b, col.offset, col.bytes)) continue;

      for (let i = 0; i < col.len; i++) {
        const off = col.offset + i * col.elemSize;
        if (off + col.elemSize > layout.totalBytes) break;
        const rawA = readRawElement(viewA, off, col.elemType, col.elemSize);
        const rawB = readRawElement(viewB, off, col.elemType, col.elemSize);

        if (rawA === rawB) continue;
        if (Number.isNaN(rawA) && Number.isNaN(rawB)) continue;
        if (
          eps > 0 &&
          (col.elemType === "f32" || col.elemType === "f64") &&
          Math.abs(rawA - rawB) <= eps
        ) {
          continue;
        }

        let oldValue: string | number | boolean | DecodedHandle = rawA;
        let newValue: string | number | boolean | DecodedHandle = rawB;
        if (col.elemType === "enum" && col.enumName) {
          oldValue = decodeEnumValue(rawA, layout, col.enumName);
          newValue = decodeEnumValue(rawB, layout, col.enumName);
        } else if (col.elemType === "handle") {
          oldValue = decodeHandle(rawA, layout, col.handleTarget, a);
          newValue = decodeHandle(rawB, layout, col.handleTarget, b);
        } else if (col.elemType === "bool") {
          oldValue = rawA !== 0;
          newValue = rawB !== 0;
        }

        diffs.push({
          table: tableName,
          row: i,
          column: colName,
          elemType: col.elemType,
          oldRaw: rawA,
          newRaw: rawB,
          oldValue,
          newValue,
          ...(col.enumName !== undefined ? { enumName: col.enumName } : {}),
          ...(col.handleTarget !== undefined ? { handleTarget: col.handleTarget } : {}),
        });
        if (diffs.length >= maxDiffs) return diffs;
      }
    }
  }

  return diffs;
}
