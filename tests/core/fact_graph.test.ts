// Unit & regression tests for `core/fact_graph.hull` + `core/host/fact_graph.ts`:
// Atomic capacity mutations, probability-conserving PPR, live-induced-graph tombstone equivalence,
// strict u32/symbol/PPR validation, attach without reset, and AbortSignal handling.

import { describe, expect, test } from "bun:test";
import {
  createFactGraphHost,
  FACT_GRAPH_MAX_ATOMS,
  FACT_GRAPH_MAX_EDGES,
  hashSymbol64,
  loadFactGraphProgram,
  type FactEdgeInput,
} from "../../core/host/fact_graph.ts";
import { SlabRuntime } from "../../core/host/runtime.ts";
import * as factGraphMod from "../../dist/fact-graph/program.js";
import { runHull } from "../_hull_bin.ts";

function sumScores(scores: Float32Array, n: number): number {
  let s = 0;
  for (let i = 0; i < n; i++) s += scores[i] ?? 0;
  return s;
}

describe("core/fact_graph (Deterministic Zero-Forgetting SoA CSR Fact-Graph)", () => {
  test("passes hull check --budget", () => {
    expect(runHull(["check", "--budget", "core/fact_graph.hull"])).toMatch(/budget\[PASS\]/);
  });

  test("O(1) tombstone, version supersede, u32 validation, symbol identity, and 0% lookup leakage", () => {
    const host = createFactGraphHost(factGraphMod.createProgram());
    try {
      const a0 = host.insertAtom({ docId: 10, atomType: 1, symbol: "physics::gravity", version: 1 });
      const a1 = host.insertAtom({ docId: 10, atomType: 2, symbol: "render::fov", version: 1 });
      expect(host.lookupExact("physics::gravity")).toBe(a0);

      // P1 #5: u32 bounds rejected (2**32 does NOT wrap to 0 and delete doc 0)
      const docZero = host.insertAtom({ docId: 0, symbol: "doc::zero" });
      expect(() => host.tombstoneDoc(2 ** 32)).toThrow(RangeError);
      expect(() => host.tombstoneDoc(-1)).toThrow(RangeError);
      expect(() => host.insertAtom({ docId: 2 ** 32, symbol: "bad::doc" })).toThrow(RangeError);
      expect(host.lookupExact("doc::zero")).toBe(docZero);

      // P1 #5: version overflow on supersedeAtom throws atomically without tombstoning old atom
      const maxVerAtom = host.insertAtom({ docId: 7, symbol: "max::ver", version: 0xffffffff });
      expect(() => host.supersedeAtom(maxVerAtom, { docId: 8 })).toThrow(RangeError);
      expect(host.program.tables.FactAtoms.alive[maxVerAtom]).toBe(1);
      expect(host.lookupExact("max::ver")).toBe(maxVerAtom);

      // P2 #4: unambiguous symbol identity (reject both, empty string, and reserved [0, 0])
      expect(() => host.insertAtom({ docId: 1, symbol: "a", symHash: [1, 2] })).toThrow(RangeError);
      expect(() => host.insertAtom({ docId: 1, symbol: "" })).toThrow(RangeError);
      expect(() => host.insertAtom({ docId: 1, symHash: [0, 0] })).toThrow(RangeError);
      expect(() => host.lookupExact("")).toThrow(RangeError);
      expect(() => host.lookupExact([0, 0])).toThrow(RangeError);
      expect(() => hashSymbol64("")).toThrow(RangeError);

      const a2 = host.supersedeAtom(a0, { docId: 11, atomType: 1 });
      expect(host.program.tables.FactAtoms.alive[a0]).toBe(0);
      expect(host.program.tables.FactAtoms.version[a2]).toBe(2);
      expect(host.lookupExact("physics::gravity")).toBe(a2);

      host.tombstoneAtom(a2);
      expect(host.lookupExact("physics::gravity")).toBe(-1);
      host.tombstoneDoc(10);
      expect(host.lookupExact("render::fov")).toBe(-1);
      expect(a1).toBe(1);
    } finally {
      host.dispose();
    }
  });

  test("P1 #1: atomic slab preservation on rejected supersedeAtom (2048) and rejected setEdges (8193)", () => {
    const rt = new SlabRuntime(factGraphMod);
    try {
      const host = createFactGraphHost(rt.program);
      for (let i = 0; i < FACT_GRAPH_MAX_ATOMS; i++) {
        host.insertAtom({ docId: i, symbol: `atom::${i}` });
      }
      host.setEdges([{ src: 0, dst: 1 }, { src: 1, dst: 2 }]);
      const snapBeforeFull = rt.snapshot();

      // Capacity-full supersede must throw and leave slab byte-identical (atom 0 still alive!)
      expect(() => host.supersedeAtom(0, { docId: 9999 })).toThrow(RangeError);
      expect(Buffer.compare(rt.snapshot(), snapBeforeFull)).toBe(0);
      expect(host.program.tables.FactAtoms.alive[0]).toBe(1);

      // 8193 unique edges exceed FACT_GRAPH_MAX_EDGES (8192) -> must throw & leave CSR byte-identical
      const tooManyEdges: FactEdgeInput[] = [];
      for (let s = 0; s < 100 && tooManyEdges.length < FACT_GRAPH_MAX_EDGES + 1; s++) {
        for (let d = 0; d < 100 && tooManyEdges.length < FACT_GRAPH_MAX_EDGES + 1; d++) {
          tooManyEdges.push({ src: s, dst: d });
        }
      }
      expect(tooManyEdges.length).toBe(FACT_GRAPH_MAX_EDGES + 1);
      expect(() => host.setEdges(tooManyEdges)).toThrow(RangeError);
      expect(Buffer.compare(rt.snapshot(), snapBeforeFull)).toBe(0);
    } finally {
      rt.dispose();
    }
  });

  test("P1 #2: probability conservation (sum≈1 at step 1 & 64) across 4 topologies + PPR validation", () => {
    const cases: readonly { readonly name: string; readonly n: number; readonly edges: readonly FactEdgeInput[]; readonly undirected: boolean }[] = [
      { name: "isolated seed", n: 1, edges: [], undirected: false },
      { name: "directed 0<->1", n: 2, edges: [{ src: 0, dst: 1 }, { src: 1, dst: 0 }], undirected: false },
      { name: "undirected 0-1", n: 2, edges: [{ src: 0, dst: 1 }], undirected: true },
      { name: "two-leaf star", n: 3, edges: [{ src: 0, dst: 1 }, { src: 0, dst: 2 }], undirected: false },
    ];
    for (const c of cases) {
      const host = createFactGraphHost(factGraphMod.createProgram());
      try {
        for (let i = 0; i < c.n; i++) host.insertAtom({ docId: i + 1, symbol: `${c.name}::${i}` });
        host.setEdges(c.edges, { undirected: c.undirected });
        for (const steps of [1, 64]) {
          host.runPpr([{ atomIdx: 0, score: 2.5 }], { alpha: 0.85, steps });
          const total = sumScores(host.program.tables.FactPprWork.query_out, c.n);
          expect(Math.abs(total - 1.0)).toBeLessThan(1e-5);
        }
      } finally {
        host.dispose();
      }
    }

    // P2 #5: invalid PPR options & seeds rejected cleanly
    const host = createFactGraphHost(factGraphMod.createProgram());
    try {
      host.insertAtom({ docId: 1, symbol: "n0" });
      expect(() => host.runPpr([{ atomIdx: 0, score: 1 }], { alpha: 0 })).toThrow(RangeError);
      expect(() => host.runPpr([{ atomIdx: 0, score: 1 }], { alpha: 1 })).toThrow(RangeError);
      expect(() => host.runPpr([{ atomIdx: 0, score: 1 }], { steps: 0 })).toThrow(RangeError);
      expect(() => host.runPpr([{ atomIdx: 0, score: 1 }], { steps: 65 })).toThrow(RangeError);
      expect(() => host.runPpr([{ atomIdx: 0, score: 1 }], { topK: -1 })).toThrow(RangeError);
      expect(() => host.runPpr([{ atomIdx: 0, score: 0 }])).toThrow(RangeError);
      expect(() => host.runPpr([{ atomIdx: 0, score: Number.NaN }])).toThrow(RangeError);
      // Empty live seed mass returns empty array and zeroes query_out
      expect(host.runPpr([])).toEqual([]);
      expect(host.program.tables.FactPprWork.query_out[0]).toBe(0);
    } finally {
      host.dispose();
    }
  });

  test("P1 #2: tombstone equivalence matches physically removed edge graph within 1e-5 + 0% leakage", () => {
    const tombHost = createFactGraphHost(factGraphMod.createProgram());
    const cleanHost = createFactGraphHost(factGraphMod.createProgram());
    try {
      // Undirected 0-1, 0-2, 1-3 -> tombstone doc 3 (atom 3)
      for (let i = 0; i < 4; i++) tombHost.insertAtom({ docId: i, symbol: `node::${i}` });
      tombHost.setEdges([{ src: 0, dst: 1 }, { src: 0, dst: 2 }, { src: 1, dst: 3 }], { undirected: true });
      tombHost.tombstoneDoc(3);

      // Physically clean graph with only 0-1, 0-2
      for (let i = 0; i < 3; i++) cleanHost.insertAtom({ docId: i, symbol: `node::${i}` });
      cleanHost.setEdges([{ src: 0, dst: 1 }, { src: 0, dst: 2 }], { undirected: true });

      const tombHits = tombHost.runPpr([{ atomIdx: 0, score: 1.0 }, { atomIdx: 3, score: 5.0 }], { alpha: 0.85, steps: 12 });
      const cleanHits = cleanHost.runPpr([{ atomIdx: 0, score: 1.0 }], { alpha: 0.85, steps: 12 });

      expect(tombHits.map((h) => h.atomIdx)).toEqual(cleanHits.map((h) => h.atomIdx));
      expect(tombHost.program.tables.FactPprWork.query_out[3]).toBe(0);
      for (let i = 0; i < cleanHits.length; i++) {
        expect(Math.abs((tombHits[i]?.score ?? 0) - (cleanHits[i]?.score ?? 0))).toBeLessThan(1e-5);
      }
      expect(Math.abs(sumScores(tombHost.program.tables.FactPprWork.query_out, 4) - 1.0)).toBeLessThan(1e-5);
    } finally {
      tombHost.dispose();
      cleanHost.dispose();
    }
  });

  test("P2 #9 & #10: attach to forked slab without reset and reject pre-aborted AbortSignal", async () => {
    const rt = new SlabRuntime(factGraphMod);
    try {
      const host = createFactGraphHost(rt.program);
      const a0 = host.insertAtom({ docId: 42, symbol: "fork::keep" });
      const forked = rt.fork();
      try {
        const attached = createFactGraphHost(forked.program, { initialize: false });
        expect(attached.stats().numAtoms).toBe(1);
        expect(attached.lookupExact("fork::keep")).toBe(a0);
      } finally {
        forked.dispose();
      }
    } finally {
      rt.dispose();
    }

    const ac = new AbortController();
    ac.abort();
    await expect(loadFactGraphProgram(ac.signal)).rejects.toMatchObject({ name: "AbortError" });
  });
});
