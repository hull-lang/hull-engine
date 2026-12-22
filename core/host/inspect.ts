#!/usr/bin/env bun
// Glass-box CLI for agents & developers: `bun core/host/inspect.ts look|edit|step|fork|diff ...`

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { SlabRuntime } from "./runtime.ts";
import type { DecodedHandle, HullProgramBase, HullProgramModuleLike } from "./slab_codec.ts";
import { diffSlabs, type SlabCellDiff } from "./slab_diff.ts";

type ActionFn = (...args: number[]) => unknown;

interface ActionCapableProgram extends HullProgramBase {
  readonly actions: Readonly<Record<string, ActionFn | undefined>> & {
    readonly set_input?: (slot: number, axisX: number, axisY: number, aimYaw: number, buttons: number) => void;
    readonly step_tick?: () => void;
    readonly state_hash?: () => number;
    readonly hull_slab_hash?: () => number;
  };
}

interface ParsedCli {
  readonly cmd: string;
  readonly positionals: readonly string[];
  readonly flags: ReadonlyMap<string, readonly string[]>;
}

function parseArgs(argv: readonly string[]): ParsedCli {
  const cmd = argv[0] ?? "help";
  const positionals: string[] = [];
  const flags = new Map<string, string[]>();
  const pushFlag = (k: string, v: string): void => {
    const cur = flags.get(k);
    if (cur) cur.push(v);
    else flags.set(k, [v]);
  };
  for (let i = 1; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === undefined) continue;
    if (!arg.startsWith("--")) {
      positionals.push(arg);
      continue;
    }
    const eq = arg.indexOf("=");
    if (eq >= 0) {
      pushFlag(arg.slice(2, eq), arg.slice(eq + 1));
      continue;
    }
    const key = arg.slice(2);
    const next = argv[i + 1];
    if (next !== undefined && !next.startsWith("--") && key !== "json") {
      pushFlag(key, next);
      i += 1;
    } else {
      pushFlag(key, "true");
    }
  }
  return { cmd, positionals, flags };
}

function getFlag(parsed: ParsedCli, name: string): string | undefined {
  const vals = parsed.flags.get(name);
  return vals && vals.length > 0 ? vals[vals.length - 1] : undefined;
}

function getAllFlags(parsed: ParsedCli, name: string): readonly string[] {
  return parsed.flags.get(name) ?? [];
}

function getNumFlag(parsed: ParsedCli, name: string, fallback: number): number {
  const raw = getFlag(parsed, name);
  if (raw === undefined) return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n)) throw new Error(`Invalid numeric flag --${name}=${raw}`);
  return n;
}

function isProgramModule(mod: object): mod is HullProgramModuleLike<ActionCapableProgram> {
  return "HULL_LAYOUT" in mod && typeof mod.HULL_LAYOUT === "object" && mod.HULL_LAYOUT !== null &&
    "createProgram" in mod && typeof mod.createProgram === "function";
}

async function loadProgramModule(spec: string): Promise<HullProgramModuleLike<ActionCapableProgram>> {
  const progPath = spec.endsWith(".js") ? resolve(process.cwd(), spec) : resolve(process.cwd(), "dist", spec, "program.js");
  if (!existsSync(progPath)) throw new Error(`Compiled Hull module not found at ${progPath}`);
  const imported: object = await import(pathToFileURL(progPath).href);
  if (!isProgramModule(imported)) throw new Error(`Module ${progPath} does not export HULL_LAYOUT and createProgram`);
  return imported;
}

function parseSetExpr(expr: string): { readonly table: string; readonly row: number; readonly col: string; readonly value: string } {
  const eq = expr.indexOf("=");
  if (eq < 0) throw new Error(`Invalid --set "${expr}" (expected Table.row.col=value)`);
  const lhs = expr.slice(0, eq).trim();
  const value = expr.slice(eq + 1).trim();
  const parts = lhs.split(".");
  if (parts.length !== 3) throw new Error(`Invalid --set target "${lhs}" (expected Table.row.col)`);
  const table = parts[0] ?? "", row = Number(parts[1]), col = parts[2] ?? "";
  if (!table || !col || !Number.isInteger(row) || row < 0) {
    throw new Error(`Invalid --set target "${lhs}" (row must be non-negative integer)`);
  }
  return { table, row, col, value };
}

function parseInputExpr(expr: string): { readonly slot: number; readonly axisX: number; readonly axisY: number; readonly aimYaw: number; readonly buttons: number } {
  const parts = expr.split(":");
  if (parts.length !== 5) throw new Error(`Invalid --input "${expr}" (expected slot:axis_x:axis_y:aim_yaw:buttons)`);
  const nums = parts.map((p) => Number(p));
  if (nums.some((n) => !Number.isFinite(n))) throw new Error(`Invalid numeric value in --input "${expr}"`);
  return {
    slot: nums[0] ?? 0, axisX: Math.fround(nums[1] ?? 0), axisY: Math.fround(nums[2] ?? 0),
    aimYaw: Math.fround(nums[3] ?? 0), buttons: (nums[4] ?? 0) >>> 0,
  };
}

function parseResetExpr(expr: string): { readonly name: string; readonly args: readonly number[] } {
  const m = /^([A-Za-z_][A-Za-z0-9_]*)(?:\((.*)\))?$/.exec(expr.trim());
  if (!m || !m[1]) throw new Error(`Invalid --reset "${expr}" (expected action_name or action_name(arg1,arg2,...))`);
  const rawArgs = m[2]?.trim() ?? "";
  if (rawArgs === "") return { name: m[1], args: [] };
  const args = rawArgs.split(",").map((part) => {
    const n = Number(part.trim());
    if (!Number.isFinite(n)) throw new Error(`Invalid numeric argument "${part.trim()}" in --reset "${expr}"`);
    return n;
  });
  return { name: m[1], args };
}

function formatCellValue(val: string | number | boolean | DecodedHandle): string {
  if (typeof val === "object" && val !== null) return val.formatted;
  if (typeof val === "number") return Number.isInteger(val) ? String(val) : val.toFixed(4);
  return String(val);
}

function formatDiffLine(d: SlabCellDiff): string {
  return `  ${d.table}[${d.row}].${d.column} (${d.elemType}): ${formatCellValue(d.oldValue)} -> ${formatCellValue(d.newValue)}`;
}

function readProgramHash(rt: SlabRuntime<ActionCapableProgram>): string | null {
  const fn = rt.program.actions.state_hash ?? rt.program.actions.hull_slab_hash;
  return fn ? `0x${(fn() >>> 0).toString(16).padStart(8, "0")}` : null;
}

function initRuntime(
  mod: HullProgramModuleLike<ActionCapableProgram>,
  parsed: ParsedCli,
): { readonly ok: true; readonly rt: SlabRuntime<ActionCapableProgram> } | { readonly ok: false; readonly error: string } {
  const snapPath = getFlag(parsed, "snap");
  const resetExpr = getFlag(parsed, "reset");
  if (!snapPath && !resetExpr) {
    return { ok: false, error: "ERROR: either --snap=<file> or --reset=<action[(arg1,arg2,...)]> is required" };
  }
  const rt = new SlabRuntime(mod);
  try {
    if (snapPath) {
      rt.restore(new Uint8Array(readFileSync(resolve(process.cwd(), snapPath))));
      return { ok: true, rt };
    }
    const spec = parseResetExpr(resetExpr ?? "");
    const fn = rt.program.actions[spec.name];
    if (typeof fn !== "function") {
      rt.dispose();
      return { ok: false, error: `ERROR: reset action "${spec.name}" not found on module actions` };
    }
    fn(...spec.args);
    return { ok: true, rt };
  } catch (err) {
    rt.dispose();
    return { ok: false, error: `ERROR: ${err instanceof Error ? err.message : String(err)}` };
  }
}

function applyInputsAndStep(rt: SlabRuntime<ActionCapableProgram>, parsed: ParsedCli, ticks: number): void {
  const inputs = getAllFlags(parsed, "input").map(parseInputExpr);
  const setInput = rt.program.actions.set_input;
  const stepTick = rt.program.actions.step_tick;
  for (let t = 0; t < ticks; t++) {
    if (setInput) {
      for (const inp of inputs) setInput(inp.slot, inp.axisX, inp.axisY, inp.aimYaw, inp.buttons);
    }
    if (stepTick) {
      const res = rt.safeStep(() => stepTick(), "step_tick");
      if (!res.ok) throw new Error(`Wasm trap in ${res.trap.func} at tick ${res.trap.tick}: ${res.trap.message} (rolled back)`);
    }
  }
}

export interface InspectCliResult {
  readonly exitCode: number;
  readonly output: string;
  readonly data?: object;
}

export async function runInspectCli(argv: readonly string[]): Promise<InspectCliResult> {
  const parsed = parseArgs(argv);
  const asJson = parsed.flags.has("json");

  if (parsed.cmd === "help" || parsed.cmd === "--help" || parsed.cmd === "-h") {
    const usage = [
      "Usage: bun core/host/inspect.ts <look|edit|step|fork|diff> --module=<program.js> [options]",
      "  look  --module=<path> (--reset=action(args) | --snap=file) [--ticks=0] [--table=Clock] [--limit=8] [--json]",
      "  edit  --module=<path> (--reset=action(args) | --snap=file) --set Table.row.col=value [--out=file] [--json]",
      "  step  --module=<path> (--reset=action(args) | --snap=file) [--ticks=10] [--input=slot:axisX:axisY:aimYaw:btns] [--out=file] [--table=Clock] [--json]",
      "  fork  --module=<path> (--reset=action(args) | --snap=file) [--ticks=60] --set Table.row.col=value [--limit=30] [--json]",
      "  diff  <snapA.bin> <snapB.bin> --module=<path> [--limit=50] [--json]",
    ].join("\n");
    return { exitCode: 0, output: usage };
  }

  const target = getFlag(parsed, "module") ?? getFlag(parsed, "game");
  if (!target) return { exitCode: 1, output: "ERROR: --module=<program.js> (or --game=<name>) is required" };
  const mod = await loadProgramModule(target);

  if (parsed.cmd === "diff") {
    const pathA = parsed.positionals[0], pathB = parsed.positionals[1];
    if (!pathA || !pathB) return { exitCode: 1, output: "ERROR: diff requires <snapA.bin> <snapB.bin>" };
    const bytesA = new Uint8Array(readFileSync(resolve(process.cwd(), pathA)));
    const bytesB = new Uint8Array(readFileSync(resolve(process.cwd(), pathB)));
    const limit = getNumFlag(parsed, "limit", 50);
    const tableFilter = getAllFlags(parsed, "table");
    const diffs = diffSlabs(bytesA, bytesB, mod.HULL_LAYOUT, {
      ...(tableFilter.length > 0 ? { tables: tableFilter } : {}),
      maxDiffs: limit,
    });
    const payload = { layoutHash: mod.HULL_LAYOUT.layoutHash, diffCount: diffs.length, diffs };
    const text = [`Slab diff (${diffs.length} change(s), layoutHash=${mod.HULL_LAYOUT.layoutHash}):`, ...diffs.map(formatDiffLine)].join("\n");
    return { exitCode: 0, output: asJson ? JSON.stringify(payload, null, 2) : text, data: payload };
  }

  if (parsed.cmd !== "look" && parsed.cmd !== "edit" && parsed.cmd !== "step" && parsed.cmd !== "fork") {
    return { exitCode: 1, output: `ERROR: Unknown command "${parsed.cmd}". Run with --help.` };
  }

  const init = initRuntime(mod, parsed);
  if (!init.ok) return { exitCode: 1, output: init.error };
  const { rt } = init;
  try {
    if (parsed.cmd === "look") {
      const ticks = getNumFlag(parsed, "ticks", 0);
      if (ticks > 0) applyInputsAndStep(rt, parsed, ticks);
      const limit = getNumFlag(parsed, "limit", 8);
      const requested = getAllFlags(parsed, "table");
      const defaultTables = Object.keys(mod.HULL_LAYOUT.tables).filter((t) => !mod.HULL_LAYOUT.tables[t]?.gpuOnly).slice(0, 4);
      const inspected = (requested.length > 0 ? requested : defaultTables).map((t) => rt.inspectTable(t, limit));
      const stateHash = readProgramHash(rt);
      const payload = { target, layoutHash: mod.HULL_LAYOUT.layoutHash, tick: rt.readTick(), stateHash, tables: inspected };
      const lines = [`[${target}] tick=${payload.tick} layoutHash=${payload.layoutHash} stateHash=${stateHash ?? "n/a"}`];
      for (const tbl of inspected) {
        lines.push(`Table ${tbl.table} (len=${tbl.len}/${tbl.capacity}, policy=${tbl.policy}):`);
        for (const row of tbl.rows) {
          const pairs = Object.entries(row.cells).slice(0, 12).map(([k, v]) => `${k}=${formatCellValue(v)}`).join(" ");
          lines.push(`  [slot=${row.slot}${row.gen ? ` gen=${row.gen}` : ""}] ${pairs}`);
        }
      }
      return { exitCode: 0, output: asJson ? JSON.stringify(payload, null, 2) : lines.join("\n"), data: payload };
    }

    if (parsed.cmd === "edit") {
      const sets = getAllFlags(parsed, "set").map(parseSetExpr);
      if (sets.length === 0) return { exitCode: 1, output: "ERROR: edit requires at least one --set Table.row.col=value" };
      const applied = sets.map((s) => {
        const before = s.col === "__len__" ? rt.inspectTable(s.table, 0).len : rt.readCell(s.table, s.col, s.row);
        const after = rt.writeCell(s.table, s.col, s.row, s.value);
        return {
          target: `${s.table}.${s.row}.${s.col}`,
          before: typeof before === "number" ? before : (before.handle ?? before.display),
          after: after.handle ?? after.display,
        };
      });
      const outPath = getFlag(parsed, "out");
      if (outPath) writeFileSync(resolve(process.cwd(), outPath), rt.snapshot());
      const payload = { tick: rt.readTick(), applied, savedTo: outPath ?? null };
      const text = [`Edited ${applied.length} cell(s) at tick=${payload.tick}:`, ...applied.map((a) => `  ${a.target}: ${formatCellValue(a.before)} -> ${formatCellValue(a.after)}`)].join("\n");
      return { exitCode: 0, output: asJson ? JSON.stringify(payload, null, 2) : text, data: payload };
    }

    if (parsed.cmd === "step") {
      const ticks = getNumFlag(parsed, "ticks", 1);
      const beforeTick = rt.readTick();
      applyInputsAndStep(rt, parsed, ticks);
      const afterTick = rt.readTick();
      const outPath = getFlag(parsed, "out");
      if (outPath) writeFileSync(resolve(process.cwd(), outPath), rt.snapshot());
      const tableFlag = getFlag(parsed, "table");
      const tableView = tableFlag ? rt.inspectTable(tableFlag, getNumFlag(parsed, "limit", 8)) : null;
      const stateHash = readProgramHash(rt);
      const payload = { beforeTick, afterTick, ticksStepped: ticks, stateHash, savedTo: outPath ?? null, ...(tableView ? { table: tableView } : {}) };
      const text = `Stepped ${ticks} tick(s): ${beforeTick} -> ${afterTick} | stateHash=${stateHash ?? "n/a"}`;
      return { exitCode: 0, output: asJson ? JSON.stringify(payload, null, 2) : text, data: payload };
    }

    const sets = getAllFlags(parsed, "set").map(parseSetExpr);
    const ticks = getNumFlag(parsed, "ticks", 10);
    const limit = getNumFlag(parsed, "limit", 30);
    const branch = rt.fork();
    try {
      for (const s of sets) branch.writeCell(s.table, s.col, s.row, s.value);
      applyInputsAndStep(rt, parsed, ticks);
      applyInputsAndStep(branch, parsed, ticks);
      const diffs = diffSlabs(rt.snapshot(), branch.snapshot(), mod.HULL_LAYOUT, { maxDiffs: limit });
      const payload = {
        ticksStepped: ticks,
        mutations: sets.map((s) => `${s.table}.${s.row}.${s.col}=${s.value}`),
        baseHash: readProgramHash(rt),
        branchHash: readProgramHash(branch),
        diffCount: diffs.length,
        diffs,
      };
      const text = [`Forked & stepped ${ticks} ticks (${diffs.length} diff(s)):`, ...diffs.map(formatDiffLine)].join("\n");
      return { exitCode: 0, output: asJson ? JSON.stringify(payload, null, 2) : text, data: payload };
    } finally {
      branch.dispose();
    }
  } finally {
    rt.dispose();
  }
}

function isMainModule(): boolean {
  const entry = process.argv[1];
  return entry !== undefined && resolve(entry) === fileURLToPath(import.meta.url);
}

if (isMainModule()) {
  runInspectCli(process.argv.slice(2))
    .then((res) => {
      if (res.output) {
        if (res.exitCode === 0) console.log(res.output);
        else console.error(res.output);
      }
      process.exit(res.exitCode);
    })
    .catch((err: unknown) => {
      console.error(`ERROR: ${err instanceof Error ? err.message : String(err)}`);
      process.exit(1);
    });
}
