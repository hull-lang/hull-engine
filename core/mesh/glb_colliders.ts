// glTF 2.0 UCX_*/col_* collision hull extractor used by `parseGlbScene`.

import { readFloatAccessor, readIndicesAccessor } from "./glb_accessors.ts";
import { isRecord, readOptionalNonNegInt, readRequiredNonNegInt, type GlbContainer } from "./glb_container.ts";
import { mat4Determinant3x3 } from "./glb_math.ts";
import type { GlbSceneNode } from "./glb_nodes.ts";

export interface GlbColliderHull {
  readonly name: string;
  readonly nodeName: string;
  readonly nodeIndex: number;
  readonly aabbMin: readonly [number, number, number];
  readonly aabbMax: readonly [number, number, number];
  readonly localAabbMin: readonly [number, number, number];
  readonly localAabbMax: readonly [number, number, number];
  readonly vertices: Float32Array;
  readonly indices: Uint32Array;
}

export function buildColliderHull(
  c: GlbContainer,
  node: GlbSceneNode,
  meshObj: Record<string, unknown>,
  colliderName: string,
): GlbColliderHull {
  const prims = meshObj["primitives"];
  if (!Array.isArray(prims)) throw new Error(`GLB collider mesh[${node.meshIndex}] missing primitives`);
  const vertChunks: Float32Array[] = [];
  const idxChunks: Uint32Array[] = [];
  let totalVerts = 0;
  let totalIdxs = 0;
  let lMinX = Infinity, lMinY = Infinity, lMinZ = Infinity;
  let lMaxX = -Infinity, lMaxY = -Infinity, lMaxZ = -Infinity;
  const wm = node.worldMatrix;
  const flipWinding = mat4Determinant3x3(wm, 0) < 0;

  for (let p = 0; p < prims.length; p++) {
    const po = prims[p];
    if (!isRecord(po) || !isRecord(po["attributes"])) continue;
    const mode = readOptionalNonNegInt(po, "mode", `collider.primitives[${p}]`) ?? 4;
    if (mode !== 4) throw new Error(`GLB collider primitive mode=${mode} unsupported (expected 4 TRIANGLES)`);
    const posIdx = readRequiredNonNegInt(po["attributes"], "POSITION", "collider.attributes");
    const pos3 = readFloatAccessor(c, posIdx, ["VEC3"], "POSITION").data;
    const vc = pos3.length / 3;
    const worldPos = new Float32Array(vc * 3);
    for (let i = 0; i < vc; i++) {
      const x = pos3[i * 3] ?? 0, y = pos3[i * 3 + 1] ?? 0, z = pos3[i * 3 + 2] ?? 0;
      if (x < lMinX) lMinX = x; if (y < lMinY) lMinY = y; if (z < lMinZ) lMinZ = z;
      if (x > lMaxX) lMaxX = x; if (y > lMaxY) lMaxY = y; if (z > lMaxZ) lMaxZ = z;
      worldPos[i * 3] = (wm[0] ?? 1) * x + (wm[4] ?? 0) * y + (wm[8] ?? 0) * z + (wm[12] ?? 0);
      worldPos[i * 3 + 1] = (wm[1] ?? 0) * x + (wm[5] ?? 1) * y + (wm[9] ?? 0) * z + (wm[13] ?? 0);
      worldPos[i * 3 + 2] = (wm[2] ?? 0) * x + (wm[6] ?? 0) * y + (wm[10] ?? 1) * z + (wm[14] ?? 0);
    }
    const iAcc = readOptionalNonNegInt(po, "indices", "collider.primitive");
    const rawIdx = iAcc !== undefined ? readIndicesAccessor(c, iAcc) : Uint32Array.from({ length: vc }, (_, k) => k);
    const shifted = new Uint32Array(rawIdx.length);
    for (let i = 0; i < rawIdx.length; i++) {
      const idx = rawIdx[i] ?? 0;
      if (idx >= vc) throw new Error(`GLB collider index[${i}]=${idx} out of bounds (${vc})`);
      shifted[i] = idx + totalVerts;
    }
    if (flipWinding) {
      for (let i = 0; i + 2 < shifted.length; i += 3) {
        const tmp = shifted[i + 1] ?? 0;
        shifted[i + 1] = shifted[i + 2] ?? 0;
        shifted[i + 2] = tmp;
      }
    }
    vertChunks.push(worldPos);
    idxChunks.push(shifted);
    totalVerts += vc;
    totalIdxs += shifted.length;
  }

  const vertices = new Float32Array(totalVerts * 3);
  const indices = new Uint32Array(totalIdxs);
  let vOff = 0, iOff = 0;
  for (const vc of vertChunks) { vertices.set(vc, vOff); vOff += vc.length; }
  for (const ic of idxChunks) { indices.set(ic, iOff); iOff += ic.length; }

  let minX = totalVerts > 0 ? Infinity : 0, minY = totalVerts > 0 ? Infinity : 0, minZ = totalVerts > 0 ? Infinity : 0;
  let maxX = totalVerts > 0 ? -Infinity : 0, maxY = totalVerts > 0 ? -Infinity : 0, maxZ = totalVerts > 0 ? -Infinity : 0;
  for (let i = 0; i < totalVerts; i++) {
    const x = vertices[i * 3] ?? 0, y = vertices[i * 3 + 1] ?? 0, z = vertices[i * 3 + 2] ?? 0;
    if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
  }
  return {
    name: colliderName,
    nodeName: node.name || colliderName,
    nodeIndex: node.index,
    aabbMin: [minX, minY, minZ],
    aabbMax: [maxX, maxY, maxZ],
    localAabbMin: totalVerts > 0 ? [lMinX, lMinY, lMinZ] : [0, 0, 0],
    localAabbMax: totalVerts > 0 ? [lMaxX, lMaxY, lMaxZ] : [0, 0, 0],
    vertices,
    indices,
  };
}
