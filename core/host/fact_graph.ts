// Typed TypeScript host helper for `core/fact_graph.hull`
// (Deterministic Zero-Forgetting SoA CSR Fact-Graph with O(1) tombstones & IDF-weighted PPR).

export const FACT_GRAPH_MAX_ATOMS = 2048;
export const FACT_GRAPH_MAX_EDGES = 8192;

export type SymbolHash64 = readonly [number, number];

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
    };
    readonly FactPprWork: {
      readonly seed_score: Float32Array;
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

export interface FactEdgeInput {
  readonly src: number;
  readonly dst: number;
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

export interface FactGraphHost {
  readonly program: FactGraphProgramLike;
  reset(): void;
  insertAtom(spec: FactAtomInput): number;
  supersedeAtom(oldAtomIdx: number, nextSpec: Omit<FactAtomInput, "version"> & { readonly version?: number }): number;
  tombstoneAtom(atomIdx: number): void;
  tombstoneDoc(docId: number): void;
  setEdges(edges: readonly FactEdgeInput[], opts?: { readonly undirected?: boolean }): number;
  lookupExact(symbolOrHash: string | SymbolHash64): number;
  runPpr(seeds: readonly FactPprSeed[], opts?: FactPprOptions): readonly FactPprHit[];
  stats(): FactGraphStats;
  dispose(): void;
}

/** Deterministic 64-bit FNV-1a / Murmur-mixed symbol hash pair (never returns [0, 0]). */
export function hashSymbol64(symbol: string): SymbolHash64 {
  let h0 = 0x811c9dc5 >>> 0;
  let h1 = 0x9e3779b9 >>> 0;
  for (let i = 0; i < symbol.length; i++) {
    const ch = symbol.charCodeAt(i);
    h0 = Math.imul(h0 ^ ch, 0x01000193) >>> 0;
    h1 = Math.imul(h1 ^ (ch + ((i + 1) * 131)), 0x85ebca6b) >>> 0;
  }
  h0 ^= h0 >>> 16;
  h0 = Math.imul(h0, 0x7feb352d) >>> 0;
  h0 ^= h0 >>> 15;
  h1 ^= h1 >>> 16;
  h1 = Math.imul(h1, 0x846ca68b) >>> 0;
  h1 ^= h1 >>> 15;
  if (h0 === 0 && h1 === 0) {
    return [1, 1];
  }
  return [h0 >>> 0, h1 >>> 0];
}

function resolveHash(spec: { readonly symbol?: string; readonly symHash?: SymbolHash64 }): SymbolHash64 {
  if (spec.symHash !== undefined) {
    return [spec.symHash[0] >>> 0, spec.symHash[1] >>> 0];
  }
  if (spec.symbol !== undefined && spec.symbol.length > 0) {
    return hashSymbol64(spec.symbol);
  }
  return [0, 0];
}

function assertAtomIdx(idx: number, numAtoms: number, label: string): void {
  if (!Number.isInteger(idx) || idx < 0 || idx >= numAtoms) {
    throw new RangeError(`${label} out of range [0, ${numAtoms}) (got ${idx})`);
  }
}

/** Instantiates the compiled `core/fact_graph.hull` Wasm program via `@hull-lang/vite`. */
export async function loadFactGraphProgram(
  signal?: AbortSignal,
): Promise<FactGraphProgramLike> {
  const mod = await import("../fact_graph.hull?wasm");
  if (signal?.aborted) throw new Error("Aborted while loading fact_graph Wasm module");
  return typeof mod.wasmUrl === "string" && mod.wasmUrl.length > 0
    ? await mod.createProgramStreaming(mod.wasmUrl)
    : mod.createProgram();
}

/** Typed host controller over a compiled `core/fact_graph.hull` SoA CSR slab. */
export function createFactGraphHost(program: FactGraphProgramLike): FactGraphHost {
  const meta = program.tables.FactGraphMeta;
  const atoms = program.tables.FactAtoms;
  const edgesTbl = program.tables.FactEdges;
  const work = program.tables.FactPprWork;

  program.actions.reset_graph();

  const insertAtom = (spec: FactAtomInput): number => {
    const idx = meta.num_atoms[0] ?? 0;
    if (idx >= FACT_GRAPH_MAX_ATOMS) {
      throw new RangeError(`FactGraph atom capacity exceeded (max ${FACT_GRAPH_MAX_ATOMS})`);
    }
    const [h0, h1] = resolveHash(spec);
    atoms.alive[idx] = 1;
    atoms.doc_id[idx] = spec.docId >>> 0;
    atoms.atom_type[idx] = (spec.atomType ?? 0) >>> 0;
    atoms.sym_hash0[idx] = h0;
    atoms.sym_hash1[idx] = h1;
    atoms.version[idx] = (spec.version ?? 1) >>> 0;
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
    insertAtom,
    supersedeAtom(oldAtomIdx, nextSpec): number {
      const n = meta.num_atoms[0] ?? 0;
      assertAtomIdx(oldAtomIdx, n, "oldAtomIdx");
      const oldVer = atoms.version[oldAtomIdx] ?? 0;
      const fallbackHash: SymbolHash64 = [
        atoms.sym_hash0[oldAtomIdx] ?? 0,
        atoms.sym_hash1[oldAtomIdx] ?? 0,
      ];
      program.actions.tombstone_atom(oldAtomIdx);
      const spec: FactAtomInput = {
        docId: nextSpec.docId,
        version: nextSpec.version ?? oldVer + 1,
        ...(nextSpec.atomType !== undefined ? { atomType: nextSpec.atomType } : {}),
        ...(nextSpec.symbol !== undefined
          ? { symbol: nextSpec.symbol }
          : { symHash: nextSpec.symHash ?? fallbackHash }),
      };
      return insertAtom(spec);
    },
    tombstoneAtom(atomIdx: number): void {
      const n = meta.num_atoms[0] ?? 0;
      assertAtomIdx(atomIdx, n, "atomIdx");
      program.actions.tombstone_atom(atomIdx);
    },
    tombstoneDoc(docId: number): void {
      program.actions.tombstone_doc(docId >>> 0);
    },
    setEdges(edges: readonly FactEdgeInput[], opts?: { readonly undirected?: boolean }): number {
      const n = meta.num_atoms[0] ?? 0;
      const undirected = opts?.undirected ?? false;
      const buckets: number[][] = Array.from({ length: n }, () => []);
      for (const edge of edges) {
        assertAtomIdx(edge.src, n, "edge.src");
        assertAtomIdx(edge.dst, n, "edge.dst");
        buckets[edge.src]?.push(edge.dst);
        if (undirected && edge.src !== edge.dst) {
          buckets[edge.dst]?.push(edge.src);
        }
      }

      let cursor = 0;
      const outDeg = new Uint32Array(n);
      const inDeg = new Uint32Array(n);
      for (let i = 0; i < n; i++) {
        const list = buckets[i] ?? [];
        list.sort((a, b) => a - b);
        edgesTbl.row_off[i] = cursor;
        let deg = 0;
        let prev = -1;
        for (const dst of list) {
          if (dst === prev) continue;
          prev = dst;
          if (cursor >= FACT_GRAPH_MAX_EDGES) {
            throw new RangeError(`FactGraph edge capacity exceeded (max ${FACT_GRAPH_MAX_EDGES})`);
          }
          edgesTbl.col_dst[cursor] = dst;
          cursor += 1;
          deg += 1;
          inDeg[dst] = (inDeg[dst] ?? 0) + 1;
        }
        outDeg[i] = deg;
      }
      for (let i = 0; i < n; i++) {
        const effDeg = undirected ? (outDeg[i] ?? 0) : (outDeg[i] ?? 0) + (inDeg[i] ?? 0);
        atoms.inv_sqrt_deg[i] = effDeg > 0 ? Math.fround(1 / Math.sqrt(effDeg)) : 0;
      }
      for (let i = n; i <= FACT_GRAPH_MAX_ATOMS; i++) {
        edgesTbl.row_off[i] = cursor;
      }
      meta.num_edges[0] = cursor;
      return cursor;
    },
    lookupExact(symbolOrHash: string | SymbolHash64): number {
      const [h0, h1] = typeof symbolOrHash === "string" ? hashSymbol64(symbolOrHash) : symbolOrHash;
      return program.actions.lookup_exact(h0 >>> 0, h1 >>> 0);
    },
    runPpr(seeds: readonly FactPprSeed[], opts?: FactPprOptions): readonly FactPprHit[] {
      const n = meta.num_atoms[0] ?? 0;
      for (let i = 0; i < n; i++) {
        work.seed_score[i] = 0;
      }
      for (const seed of seeds) {
        if (seed.atomIdx >= 0 && seed.atomIdx < n && Number.isFinite(seed.score)) {
          work.seed_score[seed.atomIdx] = seed.score;
        }
      }
      const alpha = opts?.alpha ?? 0.85;
      const steps = opts?.steps ?? 5;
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
      const topK = opts?.topK;
      return topK !== undefined && topK >= 0 ? hits.slice(0, topK) : hits;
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
      if (program.dispose) {
        program.dispose();
      }
    },
  };
}
