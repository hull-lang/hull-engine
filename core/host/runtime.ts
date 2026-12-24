// Glass-box SoA slab runtime: snapshot/restore, Wasm forking, mid-tick trap rollback,
// strict cell read/write, table inspection, and structural slab diffing.

import type { HullSlabMigrationResult } from "@hull-lang/sdk";
import {
  decodeCell,
  hasOwn,
  restoreSlab,
  snapshotSlab,
  writeRawElement,
  type DecodedCell,
  type HullProgramBase,
  type HullProgramModuleLike,
  type RichHullLayout,
} from "./slab_codec.ts";
import { diffSlabs, type DiffSlabsOptions, type SlabCellDiff } from "./slab_diff.ts";
import { inspectAllTables, inspectTable, type InspectedTable } from "./slab_inspect.ts";
import {
  autotuneSlabProgram,
  copyTuneConfig,
  type CpuTuneConfig,
  type HullCpuTuneSpace,
  type SlabAutotuneOptions,
  type TuneWasmKernelResult,
  type TuneWasmProgramOptions,
  type TuneWasmResult,
} from "./slab_tune.ts";

export type {
  CpuTuneConfig,
  HullCpuTuneSpace,
  SlabAutotuneOptions,
  TuneWasmKernelResult,
  TuneWasmProgramOptions,
  TuneWasmResult,
};

export interface TrapInfo {
  readonly func: string;
  readonly tick: number;
  readonly message: string;
  readonly isWasmTrap: boolean;
}

export type SafeStepResult<T> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly trap: TrapInfo };

function parseTrapFunctionName(err: unknown, fallbackLabel: string): string {
  if (err instanceof Error && typeof err.stack === "string") {
    const wasmFrame = err.stack.match(/wasm-function\[(\d+)\]|at\s+([A-Za-z0-9_$.<>]+)\s+\(wasm:/);
    if (wasmFrame) {
      if (wasmFrame[2]) return wasmFrame[2];
      if (wasmFrame[1]) return `${fallbackLabel}:wasm-function[${wasmFrame[1]}]`;
    }
  }
  return fallbackLabel;
}

export class SlabRuntime<TProg extends HullProgramBase = HullProgramBase> {
  readonly module: HullProgramModuleLike<TProg>;
  readonly layout: RichHullLayout;
  readonly program: TProg;
  private readonly preTickBuf: Uint8Array;

  constructor(mod: HullProgramModuleLike<TProg>, existingProgram?: TProg) {
    this.module = mod;
    this.layout = mod.HULL_LAYOUT;
    this.program = existingProgram ?? mod.createProgram();
    this.preTickBuf = new Uint8Array(this.layout.totalBytes);
  }

  get disposed(): boolean {
    return this.program.disposed;
  }

  private assertAlive(): void {
    if (this.program.disposed) {
      throw new Error("SlabRuntime: program has been disposed");
    }
  }

  /** Copies exact `[0, totalBytes)` linear memory into a reusable destination buffer (zero-alloc). */
  snapshotInto(dst: Uint8Array): Uint8Array {
    this.assertAlive();
    return snapshotSlab(this.program.memory, this.layout, dst);
  }

  /** Captures a zero-drift Uint8Array copy of the entire Hull slab. */
  snapshot(): Uint8Array {
    this.assertAlive();
    return snapshotSlab(this.program.memory, this.layout);
  }

  /** Restores or schema-migrates a snapshot into live linear memory. */
  restore(snap: Uint8Array | ArrayBuffer, fromLayout?: RichHullLayout): HullSlabMigrationResult {
    this.assertAlive();
    return restoreSlab(this.program.memory, this.layout, snap, fromLayout);
  }

  private cloneStateInto(child: SlabRuntime<TProg>): SlabRuntime<TProg> {
    try {
      const total = this.layout.totalBytes;
      const src = new Uint8Array(this.program.memory.buffer, 0, total);
      const dst = new Uint8Array(child.program.memory.buffer, 0, total);
      dst.set(src, 0);
      copyTuneConfig(this.module, this.program, child.program);
      return child;
    } catch (err) {
      child.dispose();
      throw err;
    }
  }

  /** Clones exact linear memory and active `@tune` configs into a brand-new, independent live Wasm instance. */
  fork(): SlabRuntime<TProg> {
    this.assertAlive();
    return this.cloneStateInto(new SlabRuntime<TProg>(this.module));
  }

  /** Clones exact linear memory and active `@tune` configs into a brand-new, independent live Wasm instance (browser-safe via streaming Wasm). */
  async forkAsync(): Promise<SlabRuntime<TProg>> {
    this.assertAlive();
    const prog = await instantiateHullProgram(this.module);
    if (this.program.disposed) {
      prog.dispose();
      throw new Error("SlabRuntime: program has been disposed");
    }
    return this.cloneStateInto(new SlabRuntime<TProg>(this.module, prog));
  }

  /** Reads Clock.tick[0] if present, else 0. */
  readTick(): number {
    if (this.program.disposed) return 0;
    const clockTbl = hasOwn(this.layout.tables, "Clock") ? this.layout.tables["Clock"] : undefined;
    const tickCol =
      clockTbl && hasOwn(clockTbl.columns, "tick") ? clockTbl.columns["tick"] : undefined;
    if (!tickCol) return 0;
    const dv = new DataView(this.program.memory.buffer);
    return dv.getUint32(tickCol.offset, true);
  }

  /**
   * Executes `fn(this.program)` with zero-alloc pre-tick snapshot protection.
   * Restores the exact pre-tick slab immediately if a Wasm trap or JS error occurs mid-tick.
   */
  safeStep<T>(fn: (prog: TProg) => T, label = "step_tick"): SafeStepResult<T> {
    this.assertAlive();
    const tickBefore = this.readTick();
    this.snapshotInto(this.preTickBuf);
    try {
      const value = fn(this.program);
      return { ok: true, value };
    } catch (err) {
      const dst = new Uint8Array(this.program.memory.buffer, 0, this.layout.totalBytes);
      dst.set(this.preTickBuf, 0);
      return {
        ok: false,
        trap: {
          func: parseTrapFunctionName(err, label),
          tick: tickBefore,
          message: err instanceof Error ? err.message : String(err),
          isWasmTrap: err instanceof WebAssembly.RuntimeError,
        },
      };
    }
  }

  /** Reads and decodes a single table cell (enum name, handle pair, or scalar). */
  readCell(tableName: string, colName: string, rowIndex: number): DecodedCell {
    this.assertAlive();
    if (!hasOwn(this.layout.tables, tableName)) {
      throw new Error(`Unknown table "${tableName}"`);
    }
    const tbl = this.layout.tables[tableName];
    if (!tbl || !hasOwn(tbl.columns, colName)) {
      throw new Error(`Unknown column "${tableName}.${colName}"`);
    }
    const col = tbl.columns[colName];
    if (!col) throw new Error(`Unknown column "${tableName}.${colName}"`);
    if (rowIndex < 0 || rowIndex >= col.len) {
      throw new RangeError(
        `Row ${rowIndex} out of bounds for ${tableName}.${colName} (len=${col.len})`,
      );
    }
    const mem = new Uint8Array(this.program.memory.buffer, 0, this.layout.totalBytes);
    return decodeCell(mem, this.layout, col, rowIndex);
  }

  /** Writes a scalar, enum variant, boolean, or handle (`slot:gen` or u32) into the live slab. */
  writeCell(
    tableName: string,
    colName: string,
    rowIndex: number,
    value: number | string | boolean,
  ): DecodedCell {
    this.assertAlive();
    if (!hasOwn(this.layout.tables, tableName)) {
      throw new Error(`Unknown table "${tableName}"`);
    }
    const tbl = this.layout.tables[tableName];
    if (!tbl) throw new Error(`Unknown table "${tableName}"`);

    const view = new DataView(this.program.memory.buffer);
    if (colName === "__len__") {
      const nextLen = typeof value === "number" ? value : Number(value);
      if (!Number.isFinite(nextLen) || nextLen < 0 || nextLen > tbl.capacity) {
        throw new RangeError(`Invalid __len__=${value} for ${tableName} (cap=${tbl.capacity})`);
      }
      view.setUint32(tbl.lenOffset, nextLen >>> 0, true);
      return { raw: nextLen >>> 0, display: nextLen >>> 0, elemType: "u32" };
    }

    if (!hasOwn(tbl.columns, colName)) {
      throw new Error(`Unknown column "${tableName}.${colName}"`);
    }
    const col = tbl.columns[colName];
    if (!col) throw new Error(`Unknown column "${tableName}.${colName}"`);
    if (rowIndex < 0 || rowIndex >= col.len) {
      throw new RangeError(
        `Row ${rowIndex} out of bounds for ${tableName}.${colName} (len=${col.len})`,
      );
    }

    const byteOffset = col.offset + rowIndex * col.elemSize;
    if (col.elemType === "enum") {
      if (typeof value === "boolean") {
        throw new Error(`Cannot assign boolean to enum column ${tableName}.${colName}`);
      }
      writeRawElement(view, byteOffset, col.elemType, col.elemSize, value, this.layout, col.enumName);
      return this.readCell(tableName, colName, rowIndex);
    }

    let numericValue: number;
    if (col.elemType === "handle" && typeof value === "string") {
      const trimmed = value.trim();
      if (trimmed === "null" || trimmed === "0") {
        numericValue = 0;
      } else if (trimmed.includes(":")) {
        const parts = trimmed.split(":");
        const slot = Number(parts[0]);
        const gen = Number(parts[1]);
        if (!Number.isInteger(slot) || !Number.isInteger(gen)) {
          throw new Error(`Invalid handle syntax "${value}" (expected "slot:gen" or u32)`);
        }
        numericValue = (((gen & 0xffff) << 16) | (slot & 0xffff)) >>> 0;
      } else {
        numericValue = Number(trimmed) >>> 0;
      }
    } else if (col.elemType === "bool") {
      if (typeof value === "boolean") numericValue = value ? 1 : 0;
      else if (typeof value === "string") numericValue = value.trim() === "true" || value.trim() === "1" ? 1 : 0;
      else numericValue = value !== 0 ? 1 : 0;
    } else {
      numericValue = typeof value === "boolean" ? (value ? 1 : 0) : Number(value);
      if (!Number.isFinite(numericValue)) {
        throw new Error(`Invalid numeric value "${String(value)}" for ${tableName}.${colName}`);
      }
    }

    writeRawElement(view, byteOffset, col.elemType, col.elemSize, numericValue);
    return this.readCell(tableName, colName, rowIndex);
  }

  inspectTable(tableName: string, rowLimit?: number): InspectedTable {
    this.assertAlive();
    const mem = new Uint8Array(this.program.memory.buffer, 0, this.layout.totalBytes);
    return inspectTable(mem, this.layout, tableName, rowLimit);
  }

  inspectAllTables(rowLimit?: number): readonly InspectedTable[] {
    this.assertAlive();
    const mem = new Uint8Array(this.program.memory.buffer, 0, this.layout.totalBytes);
    return inspectAllTables(mem, this.layout, rowLimit);
  }

  diffWith(otherSnap: Uint8Array | ArrayBuffer, opts?: DiffSlabsOptions): SlabCellDiff[] {
    this.assertAlive();
    const mem = new Uint8Array(this.program.memory.buffer, 0, this.layout.totalBytes);
    return diffSlabs(otherSnap, mem, this.layout, opts);
  }

  tableNames(): string[] {
    return Object.keys(this.layout.tables);
  }

  /**
   * Autotunes all `@tune` Wasm CPU kernels declared on `this.module` in-place via
   * `@hull-lang/sdk`'s `tuneWasmProgram` with full-slab `[0, layout.totalBytes)`
   * snapshot/restore, regression guards, persistent caching, and clean mid-tune
   * disposal abort (`{ aborted: true }`).
   */
  async autotune(
    probeInvoke: (fnName: string, program: TProg) => void,
    opts?: SlabAutotuneOptions,
  ): Promise<TuneWasmResult> {
    this.assertAlive();
    return autotuneSlabProgram(this.program, this.module, this.layout, probeInvoke, opts);
  }

  dispose(): void {
    this.program.dispose();
  }
}

/** Instantiates a Hull Wasm module via `createProgramStreaming()` in Vite browser bundles, or `createProgram()` headlessly. */
export async function instantiateHullProgram<TProg extends HullProgramBase>(
  mod: HullProgramModuleLike<TProg>,
  memory?: WebAssembly.Memory,
): Promise<TProg> {
  const opts = memory !== undefined ? { memory } : undefined;
  if (typeof mod.createProgramStreaming === "function" && typeof mod.wasmUrl === "string" && mod.wasmUrl.length > 0) {
    return await mod.createProgramStreaming(mod.wasmUrl, opts);
  }
  return mod.createProgram(memory);
}

export function createSlabRuntime<TProg extends HullProgramBase>(
  mod: HullProgramModuleLike<TProg>,
  existingProgram?: TProg,
): SlabRuntime<TProg> {
  return new SlabRuntime<TProg>(mod, existingProgram);
}

/** Creates a SlabRuntime via `createProgramStreaming()` when bundled by `@hull-lang/vite` (or `createProgram()` headlessly). */
export async function createSlabRuntimeAsync<TProg extends HullProgramBase>(
  mod: HullProgramModuleLike<TProg>,
): Promise<SlabRuntime<TProg>> {
  const prog = await instantiateHullProgram(mod);
  return new SlabRuntime<TProg>(mod, prog);
}
