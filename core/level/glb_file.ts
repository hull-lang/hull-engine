// End-to-end binary `.glb` level loader bridging `core/mesh/glb.ts` (`parseGlbScene`)
// directly into `core/level/glb_level.ts` (`extractLevelFromGlbNodes`).
// Preserves full local bounds + worldMatrix so rotated OBBs keep exact yaw and tilted/sheared
// boxes fail closed identically to `extractLevelFromGlbNodes`.

import { parseGlbScene, type GlbSubmesh, type ParseGlbSceneOptions } from "../mesh/glb.ts";
import { extractLevelFromGlbNodes, type GlbLevelNodeInput, type GlbLevelOptions } from "./glb_level.ts";
import type { LevelDef, Vec3 } from "./types.ts";

export interface ExtractLevelFromGlbOptions extends GlbLevelOptions {
  readonly sceneOptions?: ParseGlbSceneOptions;
}

const SOLID_COLLIDER_RE = /^(?:col_solid|ucx)(?:$|[_.-])/i;
const MARKER_PREFIX_RE = /^(?:spawn|hazard|light|trigger)(?:$|[_.-])/i;

function computeSubmeshLocalBounds(
  submeshes: readonly GlbSubmesh[],
): { readonly min: Vec3; readonly max: Vec3 } | null {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let any = false;
  for (const s of submeshes) {
    if (s.vertexCount === 0) continue;
    const lo = s.localAabbMin, hi = s.localAabbMax;
    if (lo[0] < minX) minX = lo[0]; if (lo[1] < minY) minY = lo[1]; if (lo[2] < minZ) minZ = lo[2];
    if (hi[0] > maxX) maxX = hi[0]; if (hi[1] > maxY) maxY = hi[1]; if (hi[2] > maxZ) maxZ = hi[2];
    any = true;
  }
  return any ? { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] } : null;
}

/**
 * Parses a binary glTF 2.0 `.glb` level (e.g. from `caulker`, `sculta`, or `hullyeah`)
 * via `parseGlbScene` and extracts `col_solid_*`/`UCX_*` solids, `spawn_*`, `hazard_*`,
 * `trigger_*`, and `light_*` nodes into a validated `LevelDef`.
 */
export function extractLevelFromGlb(
  input: Uint8Array | ArrayBuffer,
  opts: ExtractLevelFromGlbOptions = {},
): LevelDef {
  const scene = parseGlbScene(input, opts.sceneOptions);
  const nodes: GlbLevelNodeInput[] = [];
  const markerNodeIndices = new Set<number>();
  for (const m of scene.markers) {
    if (MARKER_PREFIX_RE.test(m.name.trim())) markerNodeIndices.add(m.nodeIndex);
  }
  const solidNodeIndices = new Set<number>();
  const markerColliders = new Map<number, { readonly min: Vec3; readonly max: Vec3 }>();

  for (const col of scene.colliders) {
    const rawNode = scene.nodes[col.nodeIndex];
    if (!rawNode) continue;
    // If the node itself is a named marker (e.g. `spawn_player` or `trigger_goal` with a `col_*`/`UCX_*` mesh), keep it in the marker pass and preserve its local bounds.
    if (markerNodeIndices.has(col.nodeIndex)) {
      markerColliders.set(col.nodeIndex, { min: col.localAabbMin, max: col.localAabbMax });
      continue;
    }
    if (!SOLID_COLLIDER_RE.test(col.name.trim())) {
      throw new Error(
        `Unmapped GLB collider "${col.name}" on node[${col.nodeIndex}]: prefix solid colliders with "col_solid_" or "UCX_"`,
      );
    }
    solidNodeIndices.add(col.nodeIndex);
    nodes.push({
      name: col.name,
      worldMatrix: rawNode.worldMatrix,
      localBoundsMin: col.localAabbMin,
      localBoundsMax: col.localAabbMax,
      ...(rawNode.extras !== undefined ? { extras: rawNode.extras } : {}),
    });
  }

  const submeshesByNode = new Map<number, GlbSubmesh[]>();
  for (const sub of scene.submeshes) {
    const list = submeshesByNode.get(sub.nodeIndex);
    if (list) list.push(sub);
    else submeshesByNode.set(sub.nodeIndex, [sub]);
  }

  for (const marker of scene.markers) {
    if (solidNodeIndices.has(marker.nodeIndex)) continue;
    const nodeSubs = submeshesByNode.get(marker.nodeIndex);
    const localBounds = (nodeSubs ? computeSubmeshLocalBounds(nodeSubs) : null) ?? markerColliders.get(marker.nodeIndex) ?? null;
    nodes.push({
      name: marker.name,
      worldMatrix: marker.worldMatrix,
      ...(localBounds !== null ? { localBoundsMin: localBounds.min, localBoundsMax: localBounds.max } : {}),
      ...(marker.extras !== undefined ? { extras: marker.extras } : {}),
    });
  }

  return extractLevelFromGlbNodes(nodes, opts);
}
