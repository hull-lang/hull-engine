// glTF 2.0 primitive mesh builder used by `parseGlbScene`.
// Bakes world transforms for unskinned nodes (scale-invariant cofactor normal matrix &
// negative-det winding flip), computes glTF flat normals when NORMAL is omitted (ignoring TANGENT),
// exposes TEXCOORD_1 (`uvs1`), enforces JOINTS_0+WEIGHTS_0 on skinned nodes, and stores partId in normals.w.

import {
  readColorAccessor,
  readFloatAccessor,
  readIndicesAccessor,
  readJointsAccessor,
  readWeightsAccessor,
} from "./glb_accessors.ts";
import {
  isRecord,
  packRgba8Safe,
  readOptionalNonNegInt,
  readRequiredNonNegInt,
  triPlanarUv,
  type GlbContainer,
} from "./glb_container.ts";
import type { GlbMaterial } from "./glb_materials.ts";
import { mat3NormalFromMat4Into, mat4Determinant3x3 } from "./glb_math.ts";
import type { GlbSceneNode } from "./glb_nodes.ts";
import type { GlbSkin } from "./glb_rig.ts";

export interface GlbSubmesh {
  readonly name: string;
  readonly nodeName: string;
  readonly nodeIndex: number;
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly materialIndex: number;
  readonly partId: number;
  readonly lodLevel: number;
  readonly lodGroup?: string;
  readonly skinIndex: number;
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly uvsColors: Float32Array;
  readonly indices: Uint32Array;
  readonly uvs1?: Float32Array;
  readonly tangents?: Float32Array;
  readonly joints?: Uint32Array;
  readonly weights?: Float32Array;
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly aabbMin: readonly [number, number, number];
  readonly aabbMax: readonly [number, number, number];
  readonly localAabbMin: readonly [number, number, number];
  readonly localAabbMax: readonly [number, number, number];
}

export interface BuildSubmeshContext {
  readonly container: GlbContainer;
  readonly node: GlbSceneNode;
  readonly meshObj: Record<string, unknown>;
  readonly effectiveName: string;
  readonly partId: number;
  readonly lodLevel: number;
  readonly lodGroup: string | undefined;
  readonly materials: readonly GlbMaterial[];
  readonly skins: readonly GlbSkin[];
  readonly maxIndex16: boolean;
  readonly defaultColor: readonly [number, number, number, number];
  readonly defaultMaterialId: number;
  readonly normMatScratch: Float32Array;
}

function flipTriangleWinding(indices: Uint32Array): void {
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const tmp = indices[i + 1] ?? 0;
    indices[i + 1] = indices[i + 2] ?? 0;
    indices[i + 2] = tmp;
  }
}

function hasSharedVertices(indices: Uint32Array, vc: number): boolean {
  const seen = new Uint8Array(vc);
  for (let i = 0; i < indices.length; i++) {
    const idx = indices[i] ?? 0;
    if (seen[idx] === 1) return true;
    seen[idx] = 1;
  }
  return false;
}

function gatherFloat(src: Float32Array, indices: Uint32Array, stride: number): Float32Array {
  const out = new Float32Array(indices.length * stride);
  for (let i = 0; i < indices.length; i++) {
    const s = (indices[i] ?? 0) * stride;
    const d = i * stride;
    for (let k = 0; k < stride; k++) out[d + k] = src[s + k] ?? 0;
  }
  return out;
}

function computeFlatNormals(pos3: Float32Array, indices: Uint32Array, vc: number): Float32Array {
  const out = new Float32Array(vc * 3);
  for (let i = 0; i < vc; i++) out[i * 3 + 1] = 1;
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const i0 = (indices[i] ?? 0) * 3, i1 = (indices[i + 1] ?? 0) * 3, i2 = (indices[i + 2] ?? 0) * 3;
    const ax = pos3[i0] ?? 0, ay = pos3[i0 + 1] ?? 0, az = pos3[i0 + 2] ?? 0;
    const e1x = (pos3[i1] ?? 0) - ax, e1y = (pos3[i1 + 1] ?? 0) - ay, e1z = (pos3[i1 + 2] ?? 0) - az;
    const e2x = (pos3[i2] ?? 0) - ax, e2y = (pos3[i2 + 1] ?? 0) - ay, e2z = (pos3[i2 + 2] ?? 0) - az;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const amax = Math.max(Math.abs(nx), Math.abs(ny), Math.abs(nz));
    let fx = 0, fy = 1, fz = 0;
    if (amax > 0) {
      const sx = nx / amax, sy = ny / amax, sz = nz / amax;
      const inv = 1 / Math.hypot(sx, sy, sz);
      fx = sx * inv; fy = sy * inv; fz = sz * inv;
    }
    out[i0] = fx; out[i0 + 1] = fy; out[i0 + 2] = fz;
    out[i1] = fx; out[i1 + 1] = fy; out[i1 + 2] = fz;
    out[i2] = fx; out[i2 + 1] = fy; out[i2 + 2] = fz;
  }
  return out;
}

export function buildNodeSubmeshes(ctx: BuildSubmeshContext, out: GlbSubmesh[]): void {
  const { container: c, node, meshObj, effectiveName, partId, lodLevel, materials, skins } = ctx;
  const prims = meshObj["primitives"];
  if (!Array.isArray(prims)) throw new Error(`GLB mesh[${node.meshIndex}] missing primitives`);

  const bakeWorld = node.skinIndex < 0;
  const wm = node.worldMatrix;
  const flipWinding = bakeWorld && mat4Determinant3x3(wm, 0) < 0;
  const normMat = ctx.normMatScratch;
  if (bakeWorld) mat3NormalFromMat4Into(normMat, wm, 0);

  for (let p = 0; p < prims.length; p++) {
    const po = prims[p];
    if (!isRecord(po) || !isRecord(po["attributes"])) throw new Error(`GLB mesh[${node.meshIndex}].primitives[${p}] missing attributes`);
    const mode = readOptionalNonNegInt(po, "mode", `mesh[${node.meshIndex}].primitives[${p}]`) ?? 4;
    if (mode !== 4) throw new Error(`GLB mesh[${node.meshIndex}].primitives[${p}].mode=${mode} unsupported (expected 4 TRIANGLES)`);
    const matIdx = readOptionalNonNegInt(po, "material", `mesh[${node.meshIndex}].primitives[${p}]`);
    if (matIdx !== undefined && matIdx >= materials.length) throw new Error(`GLB primitive.material=${matIdx} out of range (${materials.length})`);

    const attrs = po["attributes"];
    const posIdx = readRequiredNonNegInt(attrs, "POSITION", "primitive.attributes");
    const normIdx = readOptionalNonNegInt(attrs, "NORMAL", "primitive.attributes");
    const uvIdx = readOptionalNonNegInt(attrs, "TEXCOORD_0", "primitive.attributes");
    const uv1Idx = readOptionalNonNegInt(attrs, "TEXCOORD_1", "primitive.attributes");
    const colIdx = readOptionalNonNegInt(attrs, "COLOR_0", "primitive.attributes");
    const tanIdx = readOptionalNonNegInt(attrs, "TANGENT", "primitive.attributes");
    const jntIdx = readOptionalNonNegInt(attrs, "JOINTS_0", "primitive.attributes");
    const wgtIdx = readOptionalNonNegInt(attrs, "WEIGHTS_0", "primitive.attributes");

    if (node.skinIndex >= 0 && (jntIdx === undefined || wgtIdx === undefined)) {
      throw new Error(`GLB skinned mesh "${effectiveName}" primitive[${p}] requires both JOINTS_0 and WEIGHTS_0`);
    }

    let pos3 = readFloatAccessor(c, posIdx, ["VEC3"], "POSITION").data;
    let vc = pos3.length / 3;
    let norm3 = normIdx !== undefined ? readFloatAccessor(c, normIdx, ["VEC3"], "NORMAL").data : null;
    if (norm3 && norm3.length / 3 !== vc) throw new Error(`GLB NORMAL count (${norm3.length / 3}) != POSITION (${vc})`);
    let uv2 = uvIdx !== undefined ? readFloatAccessor(c, uvIdx, ["VEC2"], "TEXCOORD_0").data : null;
    if (uv2 && uv2.length / 2 !== vc) throw new Error(`GLB TEXCOORD_0 count (${uv2.length / 2}) != POSITION (${vc})`);
    let uv1 = uv1Idx !== undefined ? readFloatAccessor(c, uv1Idx, ["VEC2"], "TEXCOORD_1").data : undefined;
    if (uv1 && uv1.length / 2 !== vc) throw new Error(`GLB TEXCOORD_1 count (${uv1.length / 2}) != POSITION (${vc})`);
    let col4 = colIdx !== undefined ? readColorAccessor(c, colIdx) : null;
    if (col4 && col4.length / 4 !== vc) throw new Error(`GLB COLOR_0 count (${col4.length / 4}) != POSITION (${vc})`);
    // Per glTF 2.0 spec §3.7.2.1: ignore TANGENT when NORMAL is omitted.
    const tan4Raw = normIdx !== undefined && tanIdx !== undefined ? readFloatAccessor(c, tanIdx, ["VEC4"], "TANGENT").data : null;
    if (tan4Raw && tan4Raw.length / 4 !== vc) throw new Error(`GLB TANGENT count (${tan4Raw.length / 4}) != POSITION (${vc})`);
    let joints = jntIdx !== undefined ? readJointsAccessor(c, jntIdx) : undefined;
    if (joints && joints.length !== vc) throw new Error(`GLB JOINTS_0 count (${joints.length}) != POSITION (${vc})`);
    let weights = wgtIdx !== undefined ? readWeightsAccessor(c, wgtIdx) : undefined;
    if (weights && weights.length / 4 !== vc) throw new Error(`GLB WEIGHTS_0 count (${weights.length / 4}) != POSITION (${vc})`);

    if (node.skinIndex >= 0 && joints) {
      const skin = skins[node.skinIndex];
      const jLimit = skin ? skin.joints.length : 0;
      for (let i = 0; i < vc; i++) {
        const pk = joints[i] ?? 0;
        const js = [pk & 255, (pk >>> 8) & 255, (pk >>> 16) & 255, (pk >>> 24) & 255];
        for (let k = 0; k < 4; k++) {
          const w = weights ? (weights[i * 4 + k] ?? 0) : 1;
          const jv = js[k] ?? 0;
          if (w > 0 && jv >= jLimit) throw new Error(`GLB JOINTS_0[${i}][${k}]=${jv} >= skin[${node.skinIndex}].joints.length (${jLimit})`);
        }
      }
    }

    const iAcc = readOptionalNonNegInt(po, "indices", "primitive");
    let indices = iAcc !== undefined ? readIndicesAccessor(c, iAcc) : Uint32Array.from({ length: vc }, (_, k) => k);
    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i] ?? 0;
      if (idx >= vc) throw new Error(`GLB index[${i}]=${idx} out of bounds (vertexCount=${vc})`);
    }
    if (norm3 === null) {
      if (hasSharedVertices(indices, vc)) {
        const triIdx = indices.subarray(0, indices.length - (indices.length % 3));
        pos3 = gatherFloat(pos3, triIdx, 3);
        if (uv2) uv2 = gatherFloat(uv2, triIdx, 2);
        if (uv1) uv1 = gatherFloat(uv1, triIdx, 2);
        if (col4) col4 = gatherFloat(col4, triIdx, 4);
        if (joints) { const nj = new Uint32Array(triIdx.length); for (let i = 0; i < triIdx.length; i++) nj[i] = joints[triIdx[i] ?? 0] ?? 0; joints = nj; }
        if (weights) weights = gatherFloat(weights, triIdx, 4);
        vc = triIdx.length;
        indices = Uint32Array.from({ length: vc }, (_, k) => k);
      }
      norm3 = computeFlatNormals(pos3, indices, vc);
    }
    if (ctx.maxIndex16 && vc > 65536) throw new Error(`GLB vertexCount=${vc} exceeds 16-bit index limit (65536)`);
    if (ctx.maxIndex16) {
      for (let i = 0; i < indices.length; i++) if ((indices[i] ?? 0) >= 65536) throw new Error(`GLB index[${i}] exceeds 16-bit index limit (65535)`);
    }
    if (flipWinding) flipTriangleWinding(indices);

    const positions = new Float32Array(vc * 4), normals = new Float32Array(vc * 4), uvsColors = new Float32Array(vc * 4);
    const uvcWords = new Uint32Array(uvsColors.buffer);
    const tangents = tan4Raw ? new Float32Array(vc * 4) : undefined;
    const mat = matIdx !== undefined ? materials[matIdx] : undefined;
    const bcf: readonly [number, number, number, number] = mat ? mat.baseColorFactor : [1, 1, 1, 1];
    const defaultPacked = mat
      ? packRgba8Safe(bcf[0] * 255, bcf[1] * 255, bcf[2] * 255, bcf[3] * 255)
      : packRgba8Safe(ctx.defaultColor[0], ctx.defaultColor[1], ctx.defaultColor[2], ctx.defaultColor[3]);
    const matIdOut = matIdx !== undefined ? matIdx : ctx.defaultMaterialId;

    let minX = vc > 0 ? Infinity : 0, minY = vc > 0 ? Infinity : 0, minZ = vc > 0 ? Infinity : 0;
    let maxX = vc > 0 ? -Infinity : 0, maxY = vc > 0 ? -Infinity : 0, maxZ = vc > 0 ? -Infinity : 0;
    let lMinX = vc > 0 ? Infinity : 0, lMinY = vc > 0 ? Infinity : 0, lMinZ = vc > 0 ? Infinity : 0;
    let lMaxX = vc > 0 ? -Infinity : 0, lMaxY = vc > 0 ? -Infinity : 0, lMaxZ = vc > 0 ? -Infinity : 0;

    for (let i = 0; i < vc; i++) {
      let px = pos3[i * 3] ?? 0, py = pos3[i * 3 + 1] ?? 0, pz = pos3[i * 3 + 2] ?? 0;
      if (px < lMinX) lMinX = px; if (py < lMinY) lMinY = py; if (pz < lMinZ) lMinZ = pz;
      if (px > lMaxX) lMaxX = px; if (py > lMaxY) lMaxY = py; if (pz > lMaxZ) lMaxZ = pz;
      let nx = norm3[i * 3] ?? 0, ny = norm3[i * 3 + 1] ?? 1, nz = norm3[i * 3 + 2] ?? 0;
      if (bakeWorld) {
        const wx = (wm[0] ?? 1) * px + (wm[4] ?? 0) * py + (wm[8] ?? 0) * pz + (wm[12] ?? 0);
        const wy = (wm[1] ?? 0) * px + (wm[5] ?? 1) * py + (wm[9] ?? 0) * pz + (wm[13] ?? 0);
        const wz = (wm[2] ?? 0) * px + (wm[6] ?? 0) * py + (wm[10] ?? 1) * pz + (wm[14] ?? 0);
        px = wx; py = wy; pz = wz;
        const tnx = (normMat[0] ?? 1) * nx + (normMat[3] ?? 0) * ny + (normMat[6] ?? 0) * nz;
        const tny = (normMat[1] ?? 0) * nx + (normMat[4] ?? 1) * ny + (normMat[7] ?? 0) * nz;
        const tnz = (normMat[2] ?? 0) * nx + (normMat[5] ?? 0) * ny + (normMat[8] ?? 1) * nz;
        const nMax = Math.max(Math.abs(tnx), Math.abs(tny), Math.abs(tnz));
        if (nMax > 0) {
          const sx = tnx / nMax, sy = tny / nMax, sz = tnz / nMax, nInv = 1 / Math.hypot(sx, sy, sz);
          nx = sx * nInv; ny = sy * nInv; nz = sz * nInv;
        }
      }
      if (px < minX) minX = px; if (py < minY) minY = py; if (pz < minZ) minZ = pz;
      if (px > maxX) maxX = px; if (py > maxY) maxY = py; if (pz > maxZ) maxZ = pz;

      const uv = uv2 ? [uv2[i * 2] ?? 0, uv2[i * 2 + 1] ?? 0] : triPlanarUv(px, py, pz, nx, ny, nz);
      const packedColor = col4
        ? packRgba8Safe((col4[i * 4] ?? 1) * bcf[0] * 255, (col4[i * 4 + 1] ?? 1) * bcf[1] * 255, (col4[i * 4 + 2] ?? 1) * bcf[2] * 255, (col4[i * 4 + 3] ?? 1) * bcf[3] * 255)
        : defaultPacked;

      positions[i * 4] = px; positions[i * 4 + 1] = py; positions[i * 4 + 2] = pz; positions[i * 4 + 3] = 1;
      normals[i * 4] = nx; normals[i * 4 + 1] = ny; normals[i * 4 + 2] = nz; normals[i * 4 + 3] = partId;
      uvsColors[i * 4] = uv[0] ?? 0; uvsColors[i * 4 + 1] = uv[1] ?? 0; uvcWords[i * 4 + 2] = packedColor; uvsColors[i * 4 + 3] = matIdOut;

      if (tangents && tan4Raw) {
        let tx = tan4Raw[i * 4] ?? 1, ty = tan4Raw[i * 4 + 1] ?? 0, tz = tan4Raw[i * 4 + 2] ?? 0;
        const tw = (tan4Raw[i * 4 + 3] ?? 1) * (flipWinding ? -1 : 1);
        if (bakeWorld) {
          const wtx = (wm[0] ?? 1) * tx + (wm[4] ?? 0) * ty + (wm[8] ?? 0) * tz;
          const wty = (wm[1] ?? 0) * tx + (wm[5] ?? 1) * ty + (wm[9] ?? 0) * tz;
          const wtz = (wm[2] ?? 0) * tx + (wm[6] ?? 0) * ty + (wm[10] ?? 1) * tz;
          const tMax = Math.max(Math.abs(wtx), Math.abs(wty), Math.abs(wtz));
          if (tMax > 0) {
            const sx = wtx / tMax, sy = wty / tMax, sz = wtz / tMax, tInv = 1 / Math.hypot(sx, sy, sz);
            tx = sx * tInv; ty = sy * tInv; tz = sz * tInv;
          }
        }
        tangents[i * 4] = tx; tangents[i * 4 + 1] = ty; tangents[i * 4 + 2] = tz; tangents[i * 4 + 3] = tw;
      }
    }

    out.push({
      name: prims.length > 1 ? `${effectiveName}_p${p}` : effectiveName,
      nodeName: effectiveName, nodeIndex: node.index, meshIndex: node.meshIndex, primitiveIndex: p,
      materialIndex: matIdx ?? -1, partId, lodLevel,
      ...(ctx.lodGroup !== undefined ? { lodGroup: ctx.lodGroup } : {}),
      skinIndex: node.skinIndex,
      positions, normals, uvsColors, indices,
      ...(uv1 !== undefined ? { uvs1: uv1 } : {}),
      ...(tangents !== undefined ? { tangents } : {}),
      ...(joints !== undefined ? { joints } : {}),
      ...(weights !== undefined ? { weights } : {}),
      vertexCount: vc, indexCount: indices.length, aabbMin: [minX, minY, minZ], aabbMax: [maxX, maxY, maxZ],
      localAabbMin: [lMinX, lMinY, lMinZ], localAabbMax: [lMaxX, lMaxY, lMaxZ],
    });
  }
}
