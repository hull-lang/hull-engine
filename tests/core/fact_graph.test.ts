// Unit tests for `core/fact_graph.hull` + `core/host/fact_graph.ts`:
// O(1) tombstones, version supersede, doc unlearning, multi-hop CSR PPR, and 0% stale leakage.

import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { resolveHullBin } from "@hull-lang/vite";
import { createFactGraphHost, hashSymbol64 } from "../../core/host/fact_graph.ts";
import * as factGraphMod from "../../dist/fact-graph/program.js";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));

function runHull(args: string[]): string {
  const proc = Bun.spawnSync([HULL_BIN, ...args], { cwd: ROOT, stdout: "pipe", stderr: "pipe" });
  if (proc.exitCode !== 0) {
    throw new Error(`hull ${args.join(" ")} failed (${proc.exitCode}): ${proc.stderr.toString()}`);
  }
  return proc.stdout.toString();
}

describe("core/fact_graph (Deterministic Zero-Forgetting SoA CSR Fact-Graph)", () => {
  test("passes hull check --budget", () => {
    expect(runHull(["check", "--budget", "core/fact_graph.hull"])).toMatch(/budget\[PASS\]/);
  });

  test("O(1) tombstone, version supersede, and strictly 0% tombstoned lookup leakage", () => {
    const host = createFactGraphHost(factGraphMod.createProgram());
    try {
      const a0 = host.insertAtom({ docId: 10, atomType: 1, symbol: "physics::gravity", version: 1 });
      const a1 = host.insertAtom({ docId: 10, atomType: 2, symbol: "render::fov", version: 1 });
      expect(host.stats()).toEqual({ numAtoms: 2, numEdges: 0, aliveCount: 2, pprSteps: 0 });
      expect(host.lookupExact("physics::gravity")).toBe(a0);
      expect(host.lookupExact("render::fov")).toBe(a1);
      expect(host.lookupExact("missing::symbol")).toBe(-1);

      // Supersede gravity -> old atom tombstoned, new version returned
      const a2 = host.supersedeAtom(a0, { docId: 11, atomType: 1 });
      expect(host.stats().aliveCount).toBe(2);
      expect(host.program.tables.FactAtoms.alive[a0]).toBe(0);
      expect(host.program.tables.FactAtoms.alive[a2]).toBe(1);
      expect(host.program.tables.FactAtoms.version[a2]).toBe(2);
      expect(host.lookupExact("physics::gravity")).toBe(a2);

      // Tombstone the newer version -> 0% leakage back to v1 or v2
      host.tombstoneAtom(a2);
      expect(host.stats().aliveCount).toBe(1);
      expect(host.lookupExact("physics::gravity")).toBe(-1);

      // Idempotent double tombstone does not underflow aliveCount
      host.tombstoneAtom(a2);
      expect(host.stats().aliveCount).toBe(1);

      // Document-level surgical unlearning clears remaining doc 10 atom
      host.tombstoneDoc(10);
      expect(host.stats().aliveCount).toBe(0);
      expect(host.lookupExact("render::fov")).toBe(-1);
      expect(hashSymbol64("physics::gravity")).toEqual(hashSymbol64("physics::gravity"));
    } finally {
      host.dispose();
    }
  });

  test("multi-hop CSR PPR ranks by hop proximity + IDF weighting with 0% tombstoned leakage over 5 hops", () => {
    const host = createFactGraphHost(factGraphMod.createProgram());
    try {
      // Build two branches from seed node 0:
      // Branch A (specific low-degree path): 0 -> 1 -> 2 -> 3
      // Branch B (high-degree hub): 0 -> 4 -> {5, 6, 7, 8, 9}
      const n0 = host.insertAtom({ docId: 1, symbol: "seed::root" });
      const n1 = host.insertAtom({ docId: 1, symbol: "branch::hop1" });
      const n2 = host.insertAtom({ docId: 1, symbol: "branch::hop2" });
      const n3 = host.insertAtom({ docId: 1, symbol: "branch::hop3" });
      const hub = host.insertAtom({ docId: 2, symbol: "hub::generic" });
      const leaves: number[] = [];
      for (let i = 0; i < 5; i++) {
        leaves.push(host.insertAtom({ docId: 2, symbol: `hub::leaf_${i}` }));
      }

      const edges = [
        { src: n0, dst: n1 },
        { src: n1, dst: n2 },
        { src: n2, dst: n3 },
        { src: n0, dst: hub },
        ...leaves.map((leaf) => ({ src: hub, dst: leaf })),
      ];
      host.setEdges(edges, { undirected: false });

      const hitsBefore = host.runPpr([{ atomIdx: n0, score: 1.0 }], { alpha: 0.85, steps: 5 });
      const scoreOf = (idx: number): number => hitsBefore.find((h) => h.atomIdx === idx)?.score ?? 0;

      // Directed multi-hop: seed > hop1 > hop2 > hop3 > 0; specific hop1 beats high-degree hub via IDF
      expect(scoreOf(n0)).toBeGreaterThan(scoreOf(n1));
      expect(scoreOf(n1)).toBeGreaterThan(scoreOf(n2));
      expect(scoreOf(n2)).toBeGreaterThan(scoreOf(n3));
      expect(scoreOf(n3)).toBeGreaterThan(0);
      expect(scoreOf(n1)).toBeGreaterThan(scoreOf(hub));
      expect(host.stats().pprSteps).toBe(5);

      // Rebuild undirected for symmetric 5-hop tombstone leakage test
      host.setEdges(edges, { undirected: true });
      const deadLeaf = leaves[0] ?? 5;
      host.tombstoneAtom(n1);
      host.tombstoneAtom(deadLeaf);

      // Even if caller passes a tombstoned atom in seeds, Wasm masks it strictly to 0.0
      const hitsAfter = host.runPpr(
        [
          { atomIdx: n0, score: 1.0 },
          { atomIdx: n1, score: 10.0 },
        ],
        { alpha: 0.85, steps: 5 },
      );

      // Tombstoned atoms must never appear in hits and must hold exact 0.0 in query_out & prob_cur
      expect(hitsAfter.some((h) => h.atomIdx === n1 || h.atomIdx === deadLeaf)).toBe(false);
      expect(host.program.tables.FactPprWork.query_out[n1]).toBe(0);
      expect(host.program.tables.FactPprWork.prob_cur[n1]).toBe(0);
      expect(host.program.tables.FactPprWork.query_out[deadLeaf]).toBe(0);

      // Disconnected downstream nodes (n2, n3) behind tombstoned bridge n1 receive strictly 0.0
      expect(host.program.tables.FactPprWork.query_out[n2]).toBe(0);
      expect(host.program.tables.FactPprWork.query_out[n3]).toBe(0);

      // Live hub branch continues propagating normally
      const top3 = host.runPpr([{ atomIdx: n0, score: 1.0 }], { alpha: 0.85, steps: 5, topK: 3 });
      expect(top3.length).toBeLessThanOrEqual(3);
      expect(top3[0]?.atomIdx).toBe(n0);
      expect(top3.some((h) => h.atomIdx === hub)).toBe(true);
    } finally {
      host.dispose();
    }
  });
});
