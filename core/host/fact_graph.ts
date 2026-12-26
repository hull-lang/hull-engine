// Typed TypeScript host controller for `core/fact_graph.hull`
// (Deterministic Zero-Forgetting SoA CSR Fact-Graph with atomic mutations & probability-conserving PPR).

import {
  assertAtomIdx,
  assertPositiveFiniteF32,
  assertU32,
  buildValidatedCsr,
  FACT_GRAPH_MAX_ATOMS,
  FACT_GRAPH_MAX_EDGES,
  FACT_GRAPH_MAX_U32,
  hashSymbol64,
  makeAbortError,
  resolveAtomHash,
  validateExplicitSymHash,
  wrapFetchWithAbort,
  type FactEdgeInput,
  type SymbolHash64,
} from "./fact_graph_codec.ts";

export {
  FACT_GRAPH_MAX_ATOMS,
  FACT_GRAPH_MAX_EDGES,
  hashSymbol64,
  type FactEdgeInput,
  type SymbolHash64,
};

export interface FactGraphProgramLike {
  readonly tables: {
    readonly FactGraphMeta: {
      readonly num_atoms: Uint32Array;
      readonly num_edges: Uint32Array;
      readonly alive_count: Uint32Array;
      readonly ppr_steps: Uint32Array;
    };
    readonly FactAtoms: {
      readonly alive: Uint32Array;
      readonly doc_id: Uint32Array;
      readonly atom_type: Uint32Array;
      readonly sym_hash0: Uint32Array;
      readonly sym_hash1: Uint32Array;
      readonly version: Uint32Array;
      readonly inv_sqrt_deg: Float32Array;
    };
    readonly FactEdges: {
      readonly row_off: Uint32Array;
      readonly col_dst: Uint32Array;
      readonly edge_weight: Float32Array;
    };
    readonly FactPprWork: {
      readonly seed_score: Float32Array;
      readonly seed_norm: Float32Array;
      readonly out_weight_sum: Float32Array;
      readonly prob_cur: Float32Array;
      readonly prob_next: Float32Array;
      readonly query_out: Float32Array;
    };
  };
  readonly actions: {
    readonly reset_graph: () => void;
    readonly tombstone_atom: (atomIdx: number) => void;
    readonly tombstone_doc: (targetDoc: number) => void;
    readonly lookup_exact: (h0: number, h1: number) => number;
    readonly run_ppr: (alpha: number, steps: number) => void;
  };
  readonly disposed?: boolean;
  dispose?: () => void;
}

export interface FactAtomInput {
  readonly docId: number;
  readonly atomType?: number;
  readonly symbol?: string;
  readonly symHash?: SymbolHash64;
  readonly version?: number;
}

export interface FactPprSeed {
  readonly atomIdx: number;
  readonly score: number;
}

export interface FactPprOptions {
  readonly alpha?: number;
  readonly steps?: number;
  readonly topK?: number;
}

export interface FactPprHit {
  readonly atomIdx: number;
  readonly docId: number;
  readonly atomType: number;
  readonly version: number;
  readonly score: number;
}

export interface FactGraphStats {
  readonly numAtoms: number;
  readonly numEdges: number;
  readonly aliveCount: number;
  readonly pprSteps: number;
}

export interface FactGraphHostOptions {
  /** When `false`, attaches to an existing/forked slab without calling `reset_graph()`. Default: `true`. */
  readonly initialize?: boolean;
}

export interface FactGraphHost {
  readonly program: FactGraphProgramLike;
  reset(): void;
  insertAtom(spec: FactAtomInput): number;
  supersedeAtom(
    oldAtomIdx: number,
    nextSpec: Omit<FactAtomInput, "version"> & { readonly version?: number },
  ): number;
  tombstoneAtom(atomIdx: number): void;
  tombstoneDoc(docId: number): void;
  setEdges(edges: readonly FactEdgeInput[], opts?: { readonly undirected?: boolean }): number;
  lookupExact(symbolOrHash: string | SymbolHash64): number;
  runPpr(seeds: readonly FactPprSeed[], opts?: FactPprOptions): readonly FactPprHit[];
  stats(): FactGraphStats;
  dispose(): void;
}

/** Instantiates the compiled `core/fact_graph.hull` Wasm program with full `AbortSignal` cleanup. */
export async function loadFactGraphProgram(
  signal?: AbortSignal,
): Promise<FactGraphProgramLike> {
  if (signal?.aborted) throw makeAbortError("Aborted while loading fact_graph Wasm module");
  const mod = await import("../fact_graph.hull?wasm");
  if (signal?.aborted) throw makeAbortError("Aborted while loading fact_graph Wasm module");
  const prog =
    typeof mod.wasmUrl === "string" && mod.wasmUrl.length > 0
      ? await mod.createProgramStreaming(
          mod.wasmUrl,
          signal ? { fetch: wrapFetchWithAbort(signal) } : undefined,
        )
      : mod.createProgram();
  if (signal?.aborted) {
    prog.dispose?.();
    throw makeAbortError("Aborted while loading fact_graph Wasm module");
  }
  return prog;
}

/** Typed host controller over a compiled `core/fact_graph.hull` SoA CSR slab. */
export function createFactGraphHost(
  program: FactGraphProgramLike,
  options?: FactGraphHostOptions,
): FactGraphHost {
  const meta = program.tables.FactGraphMeta;
  const atoms = program.tables.FactAtoms;
  const edgesTbl = program.tables.FactEdges;
  const work = program.tables.FactPprWork;

  if (options?.initialize !== false) {
    program.actions.reset_graph();
  }

  const validateAtomSpec = (
    spec: FactAtomInput,
    fallbackHash?: SymbolHash64,
  ): {
    readonly idx: number;
    readonly docId: number;
    readonly atomType: number;
    readonly version: number;
    readonly hash: SymbolHash64;
  } => {
    const idx = meta.num_atoms[0] ?? 0;
    if (idx >= FACT_GRAPH_MAX_ATOMS) {
      throw new RangeError(`FactGraph atom capacity exceeded (max ${FACT_GRAPH_MAX_ATOMS})`);
    }
    const docId = assertU32(spec.docId, "docId");
    const atomType = assertU32(spec.atomType ?? 0, "atomType");
    const version = assertU32(spec.version ?? 1, "version");
    const hash = resolveAtomHash(spec, fallbackHash);
    return { idx, docId, atomType, version, hash };
  };

  const commitAtom = (validated: {
    readonly idx: number;
    readonly docId: number;
    readonly atomType: number;
    readonly version: number;
    readonly hash: SymbolHash64;
  }): number => {
    const { idx, docId, atomType, version, hash } = validated;
    atoms.alive[idx] = 1;
    atoms.doc_id[idx] = docId;
    atoms.atom_type[idx] = atomType;
    atoms.sym_hash0[idx] = hash[0];
    atoms.sym_hash1[idx] = hash[1];
    atoms.version[idx] = version;
    atoms.inv_sqrt_deg[idx] = 0;
    meta.num_atoms[0] = idx + 1;
    meta.alive_count[0] = (meta.alive_count[0] ?? 0) + 1;
    return idx;
  };

  return {
    program,
    reset(): void {
      program.actions.reset_graph();
    },
    insertAtom(spec: FactAtomInput): number {
      return commitAtom(validateAtomSpec(spec));
    },
    supersedeAtom(oldAtomIdx, nextSpec): number {
      const n = meta.num_atoms[0] ?? 0;
      const oldIdx = assertAtomIdx(oldAtomIdx, n, "oldAtomIdx");
      const oldVer = atoms.version[oldIdx] ?? 0;
      if (nextSpec.version === undefined && oldVer >= FACT_GRAPH_MAX_U32) {
        throw new RangeError(`Cannot auto-increment version past u32 max (${FACT_GRAPH_MAX_U32})`);
      }
      const fallbackHash: SymbolHash64 = [
        atoms.sym_hash0[oldIdx] ?? 0,
        atoms.sym_hash1[oldIdx] ?? 0,
      ];
      const nextAtomSpec: FactAtomInput = {
        docId: nextSpec.docId,
        version: nextSpec.version ?? oldVer + 1,
        ...(nextSpec.atomType !== undefined ? { atomType: nextSpec.atomType } : {}),
        ...(nextSpec.symbol !== undefined ? { symbol: nextSpec.symbol } : {}),
        ...(nextSpec.symHash !== undefined ? { symHash: nextSpec.symHash } : {}),
      };
      // Atomic preflight: validate capacity, version, docId, and symbol BEFORE tombstoning old atom
      const validated = validateAtomSpec(nextAtomSpec, fallbackHash);
      program.actions.tombstone_atom(oldIdx);
      return commitAtom(validated);
    },
    tombstoneAtom(atomIdx: number): void {
      const n = meta.num_atoms[0] ?? 0;
      program.actions.tombstone_atom(assertAtomIdx(atomIdx, n, "atomIdx"));
    },
    tombstoneDoc(docId: number): void {
      program.actions.tombstone_doc(assertU32(docId, "docId"));
    },
    setEdges(edges: readonly FactEdgeInput[], opts?: { readonly undirected?: boolean }): number {
      const n = meta.num_atoms[0] ?? 0;
      const csr = buildValidatedCsr(n, edges, opts?.undirected ?? false);
      edgesTbl.row_off.set(csr.rowOff);
      edgesTbl.col_dst.set(csr.colDst, 0);
      edgesTbl.edge_weight.set(csr.edgeWeight, 0);
      for (let i = csr.totalEdges; i < FACT_GRAPH_MAX_EDGES; i++) {
        edgesTbl.col_dst[i] = 0;
        edgesTbl.edge_weight[i] = 0;
      }
      meta.num_edges[0] = csr.totalEdges;
      return csr.totalEdges;
    },
    lookupExact(symbolOrHash: string | SymbolHash64): number {
      const [h0, h1] =
        typeof symbolOrHash === "string"
          ? hashSymbol64(symbolOrHash)
          : validateExplicitSymHash(symbolOrHash);
      return program.actions.lookup_exact(h0, h1);
    },
    runPpr(seeds: readonly FactPprSeed[], opts?: FactPprOptions): readonly FactPprHit[] {
      const n = meta.num_atoms[0] ?? 0;
      const alpha = opts?.alpha ?? 0.85;
      const steps = opts?.steps ?? 5;
      const topK = opts?.topK;

      const alphaF32 = Math.fround(alpha);
      if (!Number.isFinite(alpha) || !Number.isFinite(alphaF32) || alphaF32 <= 0 || alphaF32 >= 1) {
        throw new RangeError(`alpha must be a finite float32 in (0, 1) (got ${alpha})`);
      }
      if (!Number.isInteger(steps) || steps < 1 || steps > 64) {
        throw new RangeError(`steps must be an integer in [1, 64] (got ${steps})`);
      }
      if (topK !== undefined && (!Number.isInteger(topK) || topK < 0)) {
        throw new RangeError(`topK must be an integer >= 0 (got ${topK})`);
      }

      const seedSums = new Map<number, number>();
      for (let i = 0; i < seeds.length; i++) {
        if (!(i in seeds)) {
          throw new RangeError(`seeds[${i}] is a sparse hole; provide a dense seed array`);
        }
        const s = seeds[i];
        if (s === undefined || s === null) {
          throw new RangeError(`seeds[${i}] must be a defined seed object`);
        }
        const atomIdx = assertAtomIdx(s.atomIdx, n, `seeds[${i}].atomIdx`);
        const score = assertPositiveFiniteF32(s.score, `seeds[${i}].score`);
        if ((atoms.alive[atomIdx] ?? 0) === 1) {
          seedSums.set(atomIdx, (seedSums.get(atomIdx) ?? 0) + score);
        }
      }

      let maxSeed = 0;
      for (const sum of seedSums.values()) {
        if (sum > maxSeed) maxSeed = sum;
      }
      for (let i = 0; i < n; i++) work.seed_score[i] = 0;
      if (maxSeed > 0) {
        for (const [atomIdx, sum] of seedSums.entries()) {
          work.seed_score[atomIdx] = Math.fround(sum / maxSeed);
        }
      }

      program.actions.run_ppr(alpha, steps);

      const hits: FactPprHit[] = [];
      for (let i = 0; i < n; i++) {
        const score = work.query_out[i] ?? 0;
        if (score > 0) {
          hits.push({
            atomIdx: i,
            docId: atoms.doc_id[i] ?? 0,
            atomType: atoms.atom_type[i] ?? 0,
            version: atoms.version[i] ?? 0,
            score,
          });
        }
      }
      hits.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.atomIdx - b.atomIdx));
      return topK !== undefined ? hits.slice(0, topK) : hits;
    },
    stats(): FactGraphStats {
      return {
        numAtoms: meta.num_atoms[0] ?? 0,
        numEdges: meta.num_edges[0] ?? 0,
        aliveCount: meta.alive_count[0] ?? 0,
        pprSteps: meta.ppr_steps[0] ?? 0,
      };
    },
    dispose(): void {
      if (program.dispose) program.dispose();
    },
  };
}
