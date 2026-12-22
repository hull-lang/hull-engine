// Human-readable SoA slab table inspector with enum labels and decoded generational handles.

import {
  decodeCell,
  hasOwn,
  readRawElement,
  type DecodedHandle,
  type RichHullLayout,
  type RichTableLayout,
} from "./slab_codec.ts";

export interface InspectedRow {
  readonly slot: number;
  readonly gen: number | null;
  readonly cells: Readonly<Record<string, string | number | boolean | DecodedHandle>>;
}

export interface InspectedTable {
  readonly table: string;
  readonly len: number;
  readonly capacity: number;
  readonly policy: string;
  readonly usesOrder: boolean;
  readonly rows: readonly InspectedRow[];
}

function tableUsesGenerationalOrder(
  memBytes: Uint8Array,
  tbl: RichTableLayout,
  len: number,
): boolean {
  if (len <= 0 || tbl.capacity <= 1) return false;
  if (tbl.gensOffset + tbl.capacity * 2 > memBytes.byteLength) return false;
  const view = new DataView(memBytes.buffer, memBytes.byteOffset, memBytes.byteLength);
  for (let s = 0; s < tbl.capacity; s++) {
    const g = view.getUint16(tbl.gensOffset + s * 2, true);
    if (g !== 0) return true;
  }
  return false;
}

/** Inspects active rows of a single Hull SoA table from raw slab bytes. */
export function inspectTable(
  memBytes: Uint8Array,
  layout: RichHullLayout,
  tableName: string,
  rowLimit?: number,
): InspectedTable {
  if (!hasOwn(layout.tables, tableName)) {
    throw new Error(`Unknown Hull table "${tableName}"`);
  }
  const tbl = layout.tables[tableName];
  if (!tbl) throw new Error(`Unknown Hull table "${tableName}"`);

  const view = new DataView(memBytes.buffer, memBytes.byteOffset, memBytes.byteLength);
  const rawLen = tbl.lenOffset + 4 <= memBytes.byteLength ? view.getUint32(tbl.lenOffset, true) : 0;
  const len = Math.min(rawLen, tbl.capacity);
  const usesOrder = tableUsesGenerationalOrder(memBytes, tbl, len);

  const count = rowLimit !== undefined ? Math.min(len, Math.max(0, rowLimit)) : len;
  const slots: number[] = [];
  if (count === 0 && tbl.capacity === 1 && (rowLimit === undefined || rowLimit > 0)) {
    slots.push(0);
  } else {
    for (let i = 0; i < count; i++) {
      if (usesOrder && tbl.orderOffset + (i + 1) * 2 <= memBytes.byteLength) {
        slots.push(view.getUint16(tbl.orderOffset + i * 2, true));
      } else {
        slots.push(i);
      }
    }
  }

  const colNames = Object.keys(tbl.columns);
  const rows: InspectedRow[] = [];

  for (const slot of slots) {
    const gen =
      tbl.gensOffset + (slot + 1) * 2 <= memBytes.byteLength
        ? view.getUint16(tbl.gensOffset + slot * 2, true)
        : null;
    const cells: Record<string, string | number | boolean | DecodedHandle> = {};
    for (const colName of colNames) {
      const col = tbl.columns[colName];
      if (!col) continue;
      if (col.len > tbl.capacity && tbl.capacity > 0 && col.len % tbl.capacity === 0) {
        const stride = col.len / tbl.capacity;
        const baseIdx = slot * stride;
        const previewCount = Math.min(stride, 8);
        const vals: number[] = [];
        for (let k = 0; k < previewCount; k++) {
          const v = readRawElement(
            view,
            col.offset + (baseIdx + k) * col.elemSize,
            col.elemType,
            col.elemSize,
          );
          vals.push(Math.round(v * 1000) / 1000);
        }
        cells[colName] = `[${vals.join(", ")}${stride > previewCount ? ", ..." : ""}] (len=${stride})`;
        continue;
      }
      if (slot >= col.len) continue;
      const decoded = decodeCell(memBytes, layout, col, slot);
      cells[colName] = decoded.handle ?? decoded.display;
    }
    rows.push({ slot, gen, cells });
  }

  return {
    table: tableName,
    len,
    capacity: tbl.capacity,
    policy: tbl.policy ?? "reject",
    usesOrder,
    rows,
  };
}

/** Inspects every CPU-resident table in `layout`. */
export function inspectAllTables(
  memBytes: Uint8Array,
  layout: RichHullLayout,
  rowLimit?: number,
): readonly InspectedTable[] {
  const out: InspectedTable[] = [];
  for (const tableName of Object.keys(layout.tables)) {
    const tbl = layout.tables[tableName];
    if (!tbl || tbl.gpuOnly) continue;
    out.push(inspectTable(memBytes, layout, tableName, rowLimit));
  }
  return out;
}
