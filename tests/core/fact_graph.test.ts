// Unit & regression tests for `core/fact_graph.hull` + `core/host/fact_graph.ts`:
// Atomic capacity mutations, Kahan-compensated scale-invariant PPR, reference distribution parity,
// tombstone equivalence, strict u32/f32-alpha/sparse-array/symbol validation, attach, AbortSignal.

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

function sumScoresF64(scores: Float32Array, n: number): number {
  let s = 0;
  for (let i = 0; i < n; i++) s += scores[i] ?? 0;
  return s;
}

function referencePprF64(
  n: number,
  edges: readonly { readonly src: number; readonly dst: number; readonly weight: number }[],
  seeds: readonly { readonly idx: number; readonly score: number }[],
  alpha: number,
  steps: number,
): number[] {
  const outDeg = new Array<number>(n).fill(0);
  for (const e of edges) outDeg[e.src] = (outDeg[e.src] ?? 0) + 1;
  const idf = outDeg.map((d) => 1 / Math.sqrt(Math.max(1, d)));
  const outSum = new Array<number>(n).fill(0);
  for (const e of edges) outSum[e.src] = (outSum[e.src] ?? 0) + e.weight * (idf[e.dst] ?? 1);
  const seed = new Array<number>(n).fill(0);
  let sSum = 0;
  for (const s of seeds) {
    seed[s.idx] = (seed[s.idx] ?? 0) + s.score;
    sSum += s.score;
  }
  const seedNorm = seed.map((v) => (sSum > 0 ? v / sSum : 0));
  let cur = [...seedNorm];
  for (let step = 0; step < steps; step++) {
    let dang = 0;
    for (let u = 0; u < n; u++) if ((outSum[u] ?? 0) <= 0) dang += cur[u] ?? 0;
    const next = seedNorm.map((sn) => (1 - alpha + alpha * dang) * sn);
    for (const e of edges) {
      const ws = outSum[e.src] ?? 0;
      if (ws > 0) next[e.dst] = (next[e.dst] ?? 0) + alpha * (cur[e.src] ?? 0) * ((e.weight * (idf[e.dst] ?? 1)) / ws);
    }
    cur = next;
  }
  return cur;
}

describe("core/fact_graph (Deterministic Zero-Forgetting SoA CSR Fact-Graph)", () => {
  test("passes hull check --budget", () => {
    expect(runHull(["check", "--budget", "core/fact_graph.hull"])).toMatch(/budget\[PASS\]/);
  });

  test("O(1) tombstone, supersede, u32/symbol identity, sparse arrays, and f32 alpha validation", () => {
    const host = createFactGraphHost(factGraphMod.createProgram());
    try {
      const a0 = host.insertAtom({ docId: 10, atomType: 1, symbol: "physics::gravity", version: 1 });
      const docZero = host.insertAtom({ docId: 0, symbol: "doc::zero" });
      expect(host.lookupExact("physics::gravity")).toBe(a0);

      expect(() => host.tombstoneDoc(2 ** 32)).toThrow(RangeError);
      expect(() => host.tombstoneDoc(-1)).toThrow(RangeError);
      expect(host.lookupExact("doc::zero")).toBe(docZero);

      const maxVer = host.insertAtom({ docId: 7, symbol: "max::ver", version: 0xffffffff });
      expect(() => host.supersedeAtom(maxVer, { docId: 8 })).toThrow(RangeError);
      expect(host.program.tables.FactAtoms.alive[maxVer]).toBe(1);

      expect(() => host.insertAtom({ docId: 1, symbol: "a", symHash: [1, 2] })).toThrow(RangeError);
      expect(() => host.insertAtom({ docId: 1, symbol: "" })).toThrow(RangeError);
      expect(() => host.insertAtom({ docId: 1, symHash: [0, 0] })).toThrow(RangeError);
      expect(() => host.lookupExact("")).toThrow(RangeError);
      expect(() => host.lookupExact([0, 0])).toThrow(RangeError);
      expect(() => hashSymbol64("")).toThrow(RangeError);

      // P2 #5: reject sparse holes in setEdges and runPpr while preserving []
      const sparseEdges = new Array<FactEdgeInput>(1);
      const sparseSeeds = new Array<{ readonly atomIdx: number; readonly score: number }>(1);
      expect(() => host.setEdges(sparseEdges)).toThrow(RangeError);
      expect(() => host.runPpr(sparseSeeds)).toThrow(RangeError);
      expect(host.setEdges([])).toBe(0);
      expect(host.runPpr([])).toEqual([]);

      // P2 #6: f32 alpha rounding to 0 or 1 rejected
      expect(() => host.runPpr([{ atomIdx: 0, score: 1 }], { alpha: 0.99999999 })).toThrow(RangeError);
      expect(() => host.runPpr([{ atomIdx: 0, score: 1 }], { alpha: 1e-50 })).toThrow(RangeError);

      const a2 = host.supersedeAtom(a0, { docId: 11, atomType: 1 });
      expect(host.lookupExact("physics::gravity")).toBe(a2);
      host.tombstoneAtom(a2);
      expect(host.lookupExact("physics::gravity")).toBe(-1);
    } finally {
      host.dispose();
    }
  });

  test("P1 #1 (r1): atomic slab preservation on rejected supersedeAtom (2048) and setEdges (8193)", () => {
    const rt = new SlabRuntime(factGraphMod);
    try {
      const host = createFactGraphHost(rt.program);
      for (let i = 0; i < FACT_GRAPH_MAX_ATOMS; i++) host.insertAtom({ docId: i, symbol: `atom::${i}` });
      host.setEdges([{ src: 0, dst: 1 }, { src: 1, dst: 2 }]);
      const snap = rt.snapshot();

      expect(() => host.supersedeAtom(0, { docId: 9999 })).toThrow(RangeError);
      expect(Buffer.compare(rt.snapshot(), snap)).toBe(0);

      const tooMany: FactEdgeInput[] = [];
      for (let s = 0; s < 100 && tooMany.length < FACT_GRAPH_MAX_EDGES + 1; s++) {
        for (let d = 0; d < 100 && tooMany.length < FACT_GRAPH_MAX_EDGES + 1; d++) tooMany.push({ src: s, dst: d });
      }
      expect(() => host.setEdges(tooMany)).toThrow(RangeError);
      expect(Buffer.compare(rt.snapshot(), snap)).toBe(0);
    } finally {
      rt.dispose();
    }
  });

  test("P1 #1 (r2): extreme-scale & 2000-node Kahan probability conservation + f64 multi-hop reference parity", () => {
    // Extreme weights & 2000-node stars at steps 1 and 64
    const stars = [
      { n: 3, weight: 2e38 },
      { n: 3, weight: 1e-40 },
      { n: 2000, weight: 0.1 },
      { n: 2000, weight: 1.0 },
    ];
    for (const s of stars) {
      const host = createFactGraphHost(factGraphMod.createProgram());
      try {
        for (let i = 0; i < s.n; i++) host.insertAtom({ docId: i });
        const edges: FactEdgeInput[] = [];
        for (let i = 1; i < s.n; i++) edges.push({ src: 0, dst: i, weight: s.weight });
        host.setEdges(edges);
        for (const steps of [1, 64]) {
          host.runPpr([{ atomIdx: 0, score: 1.0 }], { alpha: 0.85, steps });
          const sum = sumScoresF64(host.program.tables.FactPprWork.query_out, s.n);
          expect(Math.abs(sum - 1.0)).toBeLessThan(1e-5);
        }
      } finally {
        host.dispose();
      }
    }

    // Duplicate 2e38 seeds targeting the SAME atom + two distinct 2e38 seeds must conserve mass
    const seedHost = createFactGraphHost(factGraphMod.createProgram());
    try {
      for (let i = 0; i < 3; i++) seedHost.insertAtom({ docId: i });
      seedHost.setEdges([{ src: 0, dst: 2 }, { src: 1, dst: 2 }]);
      seedHost.runPpr([{ atomIdx: 0, score: 2e38 }, { atomIdx: 1, score: 2e38 }], { alpha: 0.85, steps: 8 });
      expect(Math.abs(sumScoresF64(seedHost.program.tables.FactPprWork.query_out, 3) - 1.0)).toBeLessThan(1e-5);
      for (const steps of [1, 64]) {
        seedHost.runPpr([{ atomIdx: 0, score: 2e38 }, { atomIdx: 0, score: 2e38 }], { alpha: 0.85, steps });
        expect(Math.abs(sumScoresF64(seedHost.program.tables.FactPprWork.query_out, 3) - 1.0)).toBeLessThan(1e-5);
      }
    } finally {
      seedHost.dispose();
    }

    // P2 #3 (r3) exact Astra 2000-atom fan-in: per-destination Kahan keeps atom 0 > atom 1999 matching f64
    const fanHost = createFactGraphHost(factGraphMod.createProgram());
    try {
      for (let i = 0; i < 2000; i++) fanHost.insertAtom({ docId: i });
      const fanEdges: FactEdgeInput[] = [];
      const fanSeeds: { readonly atomIdx: number; readonly score: number }[] = [];
      for (let i = 0; i < 2000; i++) {
        if (i !== 0 && i !== 1999) fanEdges.push({ src: i, dst: i < 1000 ? 0 : 1999 });
        fanSeeds.push({ atomIdx: i, score: i === 1999 ? 0.92 : 1.0 });
      }
      fanHost.setEdges(fanEdges);
      fanHost.runPpr(fanSeeds, { alpha: 0.85, steps: 64 });
      const qFan = fanHost.program.tables.FactPprWork.query_out;
      expect(qFan[0] ?? 0).toBeGreaterThan(qFan[1999] ?? 1);
      expect(Math.abs(sumScoresF64(qFan, 2000) - 1.0)).toBeLessThan(1e-5);
    } finally {
      fanHost.dispose();
    }

    // Nit: independently computed f64 reference distribution parity on multi-hop + hub graph
    const refHost = createFactGraphHost(factGraphMod.createProgram());
    try {
      for (let i = 0; i < 10; i++) refHost.insertAtom({ docId: i });
      const rawEdges = [
        { src: 0, dst: 1, weight: 1.0 }, { src: 1, dst: 2, weight: 1.0 }, { src: 2, dst: 3, weight: 1.0 },
        { src: 0, dst: 4, weight: 1.0 },
        { src: 4, dst: 5, weight: 1.0 }, { src: 4, dst: 6, weight: 1.0 }, { src: 4, dst: 7, weight: 1.0 },
        { src: 4, dst: 8, weight: 1.0 }, { src: 4, dst: 9, weight: 1.0 },
      ];
      refHost.setEdges(rawEdges);
      refHost.runPpr([{ atomIdx: 0, score: 1.0 }], { alpha: 0.85, steps: 10 });
      const expected = referencePprF64(10, rawEdges, [{ idx: 0, score: 1.0 }], 0.85, 10);
      const actual = refHost.program.tables.FactPprWork.query_out;
      for (let i = 0; i < 10; i++) {
        expect(Math.abs((actual[i] ?? 0) - (expected[i] ?? 0))).toBeLessThan(1e-5);
      }
      // Specific 1-hop node 1 beats high-degree hub 4 via IDF damping; multi-hop 2 & 3 receive mass
      expect(actual[1] ?? 0).toBeGreaterThan(actual[4] ?? 0);
      expect(actual[2] ?? 0).toBeGreaterThan(actual[3] ?? 0);
      expect(actual[3] ?? 0).toBeGreaterThan(0);
    } finally {
      refHost.dispose();
    }
  });

  test("tombstone equivalence within 1e-5, attach without reset, and AbortSignal rejection", async () => {
    const tombHost = createFactGraphHost(factGraphMod.createProgram());
    const cleanHost = createFactGraphHost(factGraphMod.createProgram());
    try {
      for (let i = 0; i < 4; i++) tombHost.insertAtom({ docId: i, symbol: `node::${i}` });
      tombHost.setEdges([{ src: 0, dst: 1 }, { src: 0, dst: 2 }, { src: 1, dst: 3 }], { undirected: true });
      tombHost.tombstoneDoc(3);
      for (let i = 0; i < 3; i++) cleanHost.insertAtom({ docId: i, symbol: `node::${i}` });
      cleanHost.setEdges([{ src: 0, dst: 1 }, { src: 0, dst: 2 }], { undirected: true });

      const tHits = tombHost.runPpr([{ atomIdx: 0, score: 1.0 }, { atomIdx: 3, score: 5.0 }], { alpha: 0.85, steps: 12 });
      const cHits = cleanHost.runPpr([{ atomIdx: 0, score: 1.0 }], { alpha: 0.85, steps: 12 });
      expect(tHits.map((h) => h.atomIdx)).toEqual(cHits.map((h) => h.atomIdx));
      for (let i = 0; i < cHits.length; i++) {
        expect(Math.abs((tHits[i]?.score ?? 0) - (cHits[i]?.score ?? 0))).toBeLessThan(1e-5);
      }
      // Tombstoned 2e38 seed must not crush a live 1e-8 seed during maxSeed rescaling
      const extremeHits = tombHost.runPpr([{ atomIdx: 0, score: 1e-8 }, { atomIdx: 3, score: 2e38 }], { alpha: 0.85, steps: 12 });
      expect(extremeHits.map((h) => h.atomIdx)).toEqual(cHits.map((h) => h.atomIdx));
      expect(Math.abs(extremeHits.reduce((s, h) => s + h.score, 0) - 1.0)).toBeLessThan(1e-5);
    } finally {
      tombHost.dispose();
      cleanHost.dispose();
    }

    const rt = new SlabRuntime(factGraphMod);
    try {
      const host = createFactGraphHost(rt.program);
      const a0 = host.insertAtom({ docId: 42, symbol: "fork::keep" });
      const forked = rt.fork();
      try {
        expect(createFactGraphHost(forked.program, { initialize: false }).lookupExact("fork::keep")).toBe(a0);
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
