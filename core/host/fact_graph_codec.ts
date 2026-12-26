// Validation, 64-bit symbol hashing, and atomic CSR preflight builder for `core/host/fact_graph.ts`.

export const FACT_GRAPH_MAX_ATOMS = 2048;
export const FACT_GRAPH_MAX_EDGES = 8192;
export const FACT_GRAPH_MAX_U32 = 0xffffffff;

export type SymbolHash64 = readonly [number, number];

export interface FactEdgeInput {
  readonly src: number;
  readonly dst: number;
  readonly weight?: number;
}

export interface ValidatedCsr {
  readonly rowOff: Uint32Array;
  readonly colDst: Uint32Array;
  readonly edgeWeight: Float32Array;
  readonly totalEdges: number;
}

export function assertU32(value: number, label: string): number {
  if (!Number.isInteger(value) || value < 0 || value > FACT_GRAPH_MAX_U32) {
    throw new RangeError(`${label} must be an integer in [0, ${FACT_GRAPH_MAX_U32}] (got ${value})`);
  }
  return value;
}

export function assertAtomIdx(idx: number, numAtoms: number, label: string): number {
  if (!Number.isInteger(idx) || idx < 0 || idx >= numAtoms) {
    throw new RangeError(`${label} out of range [0, ${numAtoms}) (got ${idx})`);
  }
  return idx;
}

export function assertPositiveFiniteF32(value: number, label: string): number {
  const f = Math.fround(value);
  if (!Number.isFinite(value) || !Number.isFinite(f) || f <= 0) {
    throw new RangeError(`${label} must be a finite positive float32 (got ${value})`);
  }
  return f;
}

/** Deterministic 64-bit FNV-1a / Murmur-mixed symbol hash pair (never returns [0, 0]). */
export function hashSymbol64(symbol: string): SymbolHash64 {
  if (symbol.length === 0) {
    throw new RangeError("symbol must be a non-empty string");
  }
  let h0 = 0x811c9dc5 >>> 0;
  let h1 = 0x9e3779b9 >>> 0;
  for (let i = 0; i < symbol.length; i++) {
    const ch = symbol.charCodeAt(i);
    h0 = Math.imul(h0 ^ ch, 0x01000193) >>> 0;
    h1 = Math.imul(h1 ^ (ch + (i + 1) * 131), 0x85ebca6b) >>> 0;
  }
  h0 ^= h0 >>> 16;
  h0 = Math.imul(h0, 0x7feb352d) >>> 0;
  h0 ^= h0 >>> 15;
  h1 ^= h1 >>> 16;
  h1 = Math.imul(h1, 0x846ca68b) >>> 0;
  h1 ^= h1 >>> 15;
  return h0 === 0 && h1 === 0 ? [1, 1] : [h0 >>> 0, h1 >>> 0];
}

export function validateExplicitSymHash(symHash: SymbolHash64): SymbolHash64 {
  const h0 = assertU32(symHash[0], "symHash[0]");
  const h1 = assertU32(symHash[1], "symHash[1]");
  if (h0 === 0 && h1 === 0) {
    throw new RangeError("symHash [0, 0] is reserved for untagged atoms");
  }
  return [h0, h1];
}

export function resolveAtomHash(
  spec: { readonly symbol?: string; readonly symHash?: SymbolHash64 },
  fallback?: SymbolHash64,
): SymbolHash64 {
  if (spec.symbol !== undefined && spec.symHash !== undefined) {
    throw new RangeError("Specify either symbol or symHash, not both");
  }
  if (spec.symHash !== undefined) {
    return validateExplicitSymHash(spec.symHash);
  }
  if (spec.symbol !== undefined) {
    return hashSymbol64(spec.symbol);
  }
  return fallback ?? [0, 0];
}

/** Validates all endpoints/weights and constructs a deduplicated CSR completely off-slab. */
export function buildValidatedCsr(
  numAtoms: number,
  edges: readonly FactEdgeInput[],
  undirected: boolean,
): ValidatedCsr {
  const buckets: Map<number, number>[] = Array.from({ length: numAtoms }, () => new Map());
  for (let idx = 0; idx < edges.length; idx++) {
    if (!(idx in edges)) {
      throw new RangeError(`edges[${idx}] is a sparse hole; provide a dense edge array`);
    }
    const edge = edges[idx];
    if (edge === undefined || edge === null) {
      throw new RangeError(`edges[${idx}] must be a defined edge object`);
    }
    const src = assertAtomIdx(edge.src, numAtoms, `edges[${idx}].src`);
    const dst = assertAtomIdx(edge.dst, numAtoms, `edges[${idx}].dst`);
    const w = assertPositiveFiniteF32(edge.weight ?? 1.0, `edges[${idx}].weight`);
    const srcMap = buckets[src];
    if (srcMap && !srcMap.has(dst)) srcMap.set(dst, w);
    if (undirected && src !== dst) {
      const dstMap = buckets[dst];
      if (dstMap && !dstMap.has(src)) dstMap.set(src, w);
    }
  }

  let totalEdges = 0;
  for (let i = 0; i < numAtoms; i++) {
    totalEdges += buckets[i]?.size ?? 0;
  }
  if (totalEdges > FACT_GRAPH_MAX_EDGES) {
    throw new RangeError(
      `FactGraph edge capacity exceeded: ${totalEdges} > ${FACT_GRAPH_MAX_EDGES}`,
    );
  }

  const rowOff = new Uint32Array(FACT_GRAPH_MAX_ATOMS + 1);
  const colDst = new Uint32Array(totalEdges);
  const edgeWeight = new Float32Array(totalEdges);
  let cursor = 0;
  for (let i = 0; i < numAtoms; i++) {
    rowOff[i] = cursor;
    const entries = [...(buckets[i]?.entries() ?? [])].sort((a, b) => a[0] - b[0]);
    for (const [dst, w] of entries) {
      colDst[cursor] = dst;
      edgeWeight[cursor] = w;
      cursor += 1;
    }
  }
  for (let i = numAtoms; i <= FACT_GRAPH_MAX_ATOMS; i++) {
    rowOff[i] = cursor;
  }
  return { rowOff, colDst, edgeWeight, totalEdges: cursor };
}

export function makeAbortError(message: string): Error {
  return new DOMException(message, "AbortError");
}

export function wrapFetchWithAbort(signal: AbortSignal): typeof fetch {
  const wrapped = (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) =>
    fetch(input, { ...init, signal });
  return Object.assign(wrapped, fetch);
}
