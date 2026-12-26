// Fail-closed parser for Hull 0.12+ `hull check --wgsl --json` cost reports.

export interface WgslCostBudget {
  readonly maxLiveScalars?: number;
  readonly maxUnconditionalTaps?: number;
}

export interface WgslComputeCost {
  readonly name: string;
  readonly peakLiveScalars: number;
  readonly peakLine: number;
  readonly peakLiveVars: readonly string[];
  readonly aluOps: number;
  readonly memOps: number;
}

export interface WgslFragCost {
  readonly name: string;
  readonly unconditionalTaps: number;
  readonly totalTaps: number;
  readonly loopSamples: number;
}

export interface WgslDiagnostic {
  readonly code: string;
  readonly severity: string;
  readonly line: number;
  readonly col: number;
  readonly message: string;
}

export interface WgslBudgetViolation {
  readonly kind: "diagnostic" | "live_scalars" | "unconditional_taps" | "invalid_budget" | "missing_cost";
  readonly entryPoint: string;
  readonly actual: number;
  readonly limit: number;
  readonly message: string;
  readonly peakLine?: number;
  readonly peakLiveVars?: readonly string[];
}

export interface WgslCostReport {
  readonly ok: boolean;
  readonly file: string;
  readonly violations: readonly WgslBudgetViolation[];
  readonly computeCosts: readonly WgslComputeCost[];
  readonly fragCosts: readonly WgslFragCost[];
  readonly diagnostics: readonly WgslDiagnostic[];
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function requireNonNegInt(obj: Record<string, unknown>, key: string, ctx: string): number {
  const val = obj[key];
  if (typeof val !== "number" || !Number.isInteger(val) || val < 0) {
    throw new Error(`Invalid hull --wgsl --json: ${ctx}.${key} must be a non-negative integer`);
  }
  return val;
}

function requireStr(obj: Record<string, unknown>, key: string, ctx: string): string {
  const val = obj[key];
  if (typeof val !== "string") throw new Error(`Invalid hull --wgsl --json: ${ctx}.${key} must be a string`);
  return val;
}

function requireStrArray(obj: Record<string, unknown>, key: string, ctx: string): readonly string[] {
  const raw = obj[key];
  if (!Array.isArray(raw)) throw new Error(`Invalid hull --wgsl --json: ${ctx}.${key} must be a string array`);
  return raw.map((item, i) => {
    if (typeof item !== "string") throw new Error(`Invalid hull --wgsl --json: ${ctx}.${key}[${i}] must be a string`);
    return item;
  });
}

/** Fail-closed parser for `hull check --wgsl --json` output (Hull 0.12+ `peak_line` & `peak_live_vars`). */
export function parseWgslCostReport(jsonText: string, budget?: WgslCostBudget): WgslCostReport {
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    throw new Error(`Invalid hull --wgsl --json payload: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (!isRecord(parsed)) throw new Error("Invalid hull --wgsl --json payload: root value must be an object");
  if (typeof parsed["ok"] !== "boolean") throw new Error("Invalid hull --wgsl --json: missing boolean 'ok'");
  const file = requireStr(parsed, "file", "root");
  if (!Array.isArray(parsed["compute_costs"]) || !Array.isArray(parsed["frag_costs"]) || !Array.isArray(parsed["diagnostics"])) {
    throw new Error("Invalid hull --wgsl --json: expected 'compute_costs', 'frag_costs', and 'diagnostics' arrays");
  }
  const rawOk = parsed["ok"];

  const computeCosts: WgslComputeCost[] = parsed["compute_costs"].map((item, i) => {
    if (!isRecord(item)) throw new Error(`Invalid hull --wgsl --json: compute_costs[${i}] must be an object`);
    const ctx = `compute_costs[${i}]`;
    return {
      name: requireStr(item, "name", ctx),
      peakLiveScalars: requireNonNegInt(item, "peak_live_scalars", ctx),
      peakLine: requireNonNegInt(item, "peak_line", ctx),
      peakLiveVars: requireStrArray(item, "peak_live_vars", ctx),
      aluOps: requireNonNegInt(item, "alu_ops", ctx),
      memOps: requireNonNegInt(item, "mem_ops", ctx),
    };
  });
  const fragCosts: WgslFragCost[] = parsed["frag_costs"].map((item, i) => {
    if (!isRecord(item)) throw new Error(`Invalid hull --wgsl --json: frag_costs[${i}] must be an object`);
    const ctx = `frag_costs[${i}]`;
    return {
      name: requireStr(item, "name", ctx),
      unconditionalTaps: requireNonNegInt(item, "unconditional_taps", ctx),
      totalTaps: requireNonNegInt(item, "total_taps", ctx),
      loopSamples: requireNonNegInt(item, "loop_samples", ctx),
    };
  });
  const diagnostics: WgslDiagnostic[] = parsed["diagnostics"].map((item, i) => {
    if (!isRecord(item)) throw new Error(`Invalid hull --wgsl --json: diagnostics[${i}] must be an object`);
    const ctx = `diagnostics[${i}]`;
    return {
      code: requireStr(item, "code", ctx), severity: requireStr(item, "severity", ctx),
      line: requireNonNegInt(item, "line", ctx), col: requireNonNegInt(item, "col", ctx),
      message: requireStr(item, "message", ctx),
    };
  });

  if (!Array.isArray(parsed["entry_point_list"])) {
    throw new Error("Invalid hull --wgsl --json: missing required 'entry_point_list' array");
  }
  const violations: WgslBudgetViolation[] = [];
  if (parsed["entry_points"] !== undefined) {
    const epCount = requireNonNegInt(parsed, "entry_points", "root");
    if (epCount !== parsed["entry_point_list"].length) {
      violations.push({
        kind: "missing_cost", entryPoint: file, actual: parsed["entry_point_list"].length, limit: epCount,
        message: `entry_points=${epCount} does not match entry_point_list.length=${parsed["entry_point_list"].length}`,
      });
    }
  }
  const computeNames = new Set(computeCosts.map((c) => c.name));
  const fragNames = new Set(fragCosts.map((f) => f.name));
  for (let i = 0; i < parsed["entry_point_list"].length; i++) {
    const ep = parsed["entry_point_list"][i];
    if (!isRecord(ep)) throw new Error(`Invalid hull --wgsl --json: entry_point_list[${i}] must be an object`);
    const name = requireStr(ep, "name", `entry_point_list[${i}]`);
    const stage = requireStr(ep, "stage", `entry_point_list[${i}]`);
    if (stage !== "compute" && stage !== "fragment" && stage !== "vertex") {
      throw new Error(`Invalid hull --wgsl --json: entry_point_list[${i}].stage unknown '${stage}'`);
    }
    if (stage === "compute" && !computeNames.has(name)) {
      violations.push({ kind: "missing_cost", entryPoint: name, actual: 0, limit: 1, message: `Missing compute_costs record for compute entry '${name}'` });
    } else if (stage === "fragment" && !fragNames.has(name)) {
      violations.push({ kind: "missing_cost", entryPoint: name, actual: 0, limit: 1, message: `Missing frag_costs record for fragment entry '${name}'` });
    }
  }

  for (const d of diagnostics) {
    if (d.severity === "error" || !rawOk) {
      violations.push({ kind: "diagnostic", entryPoint: file, actual: 1, limit: 0, message: `${d.code} at ${d.line}:${d.col}: ${d.message}` });
    }
  }
  if (!rawOk && violations.length === 0) {
    violations.push({ kind: "diagnostic", entryPoint: file, actual: 1, limit: 0, message: `hull check --wgsl reported ok=false for ${file || "<unknown>"}` });
  }

  if (budget?.maxLiveScalars !== undefined) {
    if (typeof budget.maxLiveScalars !== "number" || !Number.isFinite(budget.maxLiveScalars) || budget.maxLiveScalars < 0) {
      violations.push({ kind: "invalid_budget", entryPoint: file, actual: Number.NaN, limit: 0, message: `Invalid maxLiveScalars budget: ${String(budget.maxLiveScalars)}` });
    } else {
      for (const c of computeCosts) {
        if (c.peakLiveScalars > budget.maxLiveScalars) {
          violations.push({
            kind: "live_scalars", entryPoint: c.name, actual: c.peakLiveScalars, limit: budget.maxLiveScalars,
            peakLine: c.peakLine, peakLiveVars: c.peakLiveVars,
            message: `Compute entry '${c.name}' peak_live_scalars=${c.peakLiveScalars} exceeds budget ${budget.maxLiveScalars}${c.peakLine > 0 ? ` at line ${c.peakLine}` : ""}`,
          });
        }
      }
    }
  }
  if (budget?.maxUnconditionalTaps !== undefined) {
    if (typeof budget.maxUnconditionalTaps !== "number" || !Number.isFinite(budget.maxUnconditionalTaps) || budget.maxUnconditionalTaps < 0) {
      violations.push({ kind: "invalid_budget", entryPoint: file, actual: Number.NaN, limit: 0, message: `Invalid maxUnconditionalTaps budget: ${String(budget.maxUnconditionalTaps)}` });
    } else {
      for (const f of fragCosts) {
        if (f.unconditionalTaps > budget.maxUnconditionalTaps) {
          violations.push({
            kind: "unconditional_taps", entryPoint: f.name, actual: f.unconditionalTaps, limit: budget.maxUnconditionalTaps,
            message: `Fragment entry '${f.name}' unconditional_taps=${f.unconditionalTaps} exceeds budget ${budget.maxUnconditionalTaps}`,
          });
        }
      }
    }
  }
  return { ok: rawOk && violations.length === 0, file, violations, computeCosts, fragCosts, diagnostics };
}
