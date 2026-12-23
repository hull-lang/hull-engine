// Layer 3 (Assets): AssetCatalog + fail-closed cookAssets over the starter geometry kit.
//
// Drop-in `.glb` asset hook:
// Author `.glb` meshes with headless 3D tools (`sculta`, `hullyeah`, `bonedry`, `caulker`),
// register them in `createStarterCatalog()` with `source: { kind: "glb", bytes }` (parsed via
// `parseGlbScene` with quantization, `UCX_*` colliders, materials, and animations), and inspect
// silhouettes/poses with `renderAssetSheet` before placing them into a level.

import {
  createAssetCatalog,
  defineAsset,
  type AssetCatalog,
} from "@hull-lang/engine/core/assets/catalog";
import { cookAssets, type CookAssetsResult } from "@hull-lang/engine/core/assets/cook";
import {
  findMeshDescriptor,
  type MegaBufBuildResult,
  type MegaBufMeshDesc,
  type MegaBufMeshInput,
} from "@hull-lang/engine/core/mesh/codec";

export type StarterAssetId = "floor" | "actor" | "pillar" | "beacon";

export interface StarterMeshKit {
  readonly catalog: AssetCatalog<StarterAssetId>;
  readonly cooked: CookAssetsResult;
  readonly megaBuf: MegaBufBuildResult;
  readonly floor: MegaBufMeshDesc;
  readonly actor: MegaBufMeshDesc;
  readonly pillar: MegaBufMeshDesc;
  readonly beacon: MegaBufMeshDesc;
}

type RgbaTuple = readonly [number, number, number, number];
type Vec3Tuple = readonly [number, number, number];

function packRgba8Safe(r: number, g: number, b: number, a: number): number {
  const alpha = (a & 127) === 127 ? (a & 255) - 1 : a & 255;
  return ((alpha << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0;
}

const BOX_FACES: ReadonlyArray<{
  readonly n: Vec3Tuple;
  readonly t: Vec3Tuple;
  readonly b: Vec3Tuple;
}> = [
  { n: [1, 0, 0], t: [0, 0, -1], b: [0, 1, 0] },
  { n: [-1, 0, 0], t: [0, 0, 1], b: [0, 1, 0] },
  { n: [0, 1, 0], t: [1, 0, 0], b: [0, 0, -1] },
  { n: [0, -1, 0], t: [1, 0, 0], b: [0, 0, 1] },
  { n: [0, 0, 1], t: [1, 0, 0], b: [0, 1, 0] },
  { n: [0, 0, -1], t: [-1, 0, 0], b: [0, 1, 0] },
];

const QUAD_CORNERS: ReadonlyArray<readonly [number, number]> = [
  [-0.5, -0.5],
  [0.5, -0.5],
  [0.5, 0.5],
  [-0.5, 0.5],
];

function createBoxMesh(
  name: string,
  sizeX: number,
  sizeY: number,
  sizeZ: number,
  rgba: RgbaTuple,
): MegaBufMeshInput {
  const vertCount = 24;
  const positions = new Float32Array(vertCount * 4);
  const normals = new Float32Array(vertCount * 4);
  const uvsColors = new Float32Array(vertCount * 4);
  const uvcWords = new Uint32Array(uvsColors.buffer);
  const indices = new Uint32Array(36);
  const packedColor = packRgba8Safe(rgba[0], rgba[1], rgba[2], rgba[3]);

  let v = 0;
  let idx = 0;
  for (let f = 0; f < BOX_FACES.length; f++) {
    const face = BOX_FACES[f];
    if (!face) continue;
    const base = v;
    for (let c = 0; c < QUAD_CORNERS.length; c++) {
      const corner = QUAD_CORNERS[c];
      if (!corner) continue;
      const [qu, qv] = corner;
      const lx = (face.n[0] * 0.5 + face.t[0] * qu + face.b[0] * qv) * sizeX;
      const ly = (face.n[1] * 0.5 + face.t[1] * qu + face.b[1] * qv) * sizeY;
      const lz = (face.n[2] * 0.5 + face.t[2] * qu + face.b[2] * qv) * sizeZ;
      const o = v * 4;
      positions[o] = lx;
      positions[o + 1] = ly;
      positions[o + 2] = lz;
      positions[o + 3] = 1.0;

      normals[o] = face.n[0];
      normals[o + 1] = face.n[1];
      normals[o + 2] = face.n[2];
      normals[o + 3] = 0.0;

      uvsColors[o] = qu + 0.5;
      uvsColors[o + 1] = qv + 0.5;
      uvcWords[o + 2] = packedColor;
      uvsColors[o + 3] = 0.0;
      v += 1;
    }
    indices[idx++] = base;
    indices[idx++] = base + 1;
    indices[idx++] = base + 2;
    indices[idx++] = base;
    indices[idx++] = base + 2;
    indices[idx++] = base + 3;
  }

  return { name, positions, normals, uvsColors, indices };
}

function createBeaconMesh(
  name: string,
  radius: number,
  halfHeight: number,
  rgba: RgbaTuple,
): MegaBufMeshInput {
  const equator: readonly Vec3Tuple[] = [
    [radius, 0, 0],
    [0, 0, -radius],
    [-radius, 0, 0],
    [0, 0, radius],
  ];
  const top: Vec3Tuple = [0, halfHeight, 0];
  const bot: Vec3Tuple = [0, -halfHeight, 0];
  const tris: Array<readonly [Vec3Tuple, Vec3Tuple, Vec3Tuple]> = [];
  for (let i = 0; i < 4; i++) {
    const a = equator[i];
    const b = equator[(i + 1) % 4];
    if (!a || !b) continue;
    tris.push([a, b, top]);
    tris.push([b, a, bot]);
  }

  const vertCount = tris.length * 3;
  const positions = new Float32Array(vertCount * 4);
  const normals = new Float32Array(vertCount * 4);
  const uvsColors = new Float32Array(vertCount * 4);
  const uvcWords = new Uint32Array(uvsColors.buffer);
  const indices = new Uint32Array(vertCount);
  const packedColor = packRgba8Safe(rgba[0], rgba[1], rgba[2], rgba[3]);

  let v = 0;
  for (let t = 0; t < tris.length; t++) {
    const tri = tris[t];
    if (!tri) continue;
    const [p0, p1, p2] = tri;
    const e1x = p1[0] - p0[0];
    const e1y = p1[1] - p0[1];
    const e1z = p1[2] - p0[2];
    const e2x = p2[0] - p0[0];
    const e2y = p2[1] - p0[1];
    const e2z = p2[2] - p0[2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    const len = Math.hypot(nx, ny, nz) || 1;
    const ux = nx / len;
    const uy = ny / len;
    const uz = nz / len;

    const pts: readonly Vec3Tuple[] = [p0, p1, p2];
    for (let k = 0; k < 3; k++) {
      const p = pts[k];
      if (!p) continue;
      const o = v * 4;
      positions[o] = p[0];
      positions[o + 1] = p[1];
      positions[o + 2] = p[2];
      positions[o + 3] = 1.0;

      normals[o] = ux;
      normals[o + 1] = uy;
      normals[o + 2] = uz;
      normals[o + 3] = 0.0;

      uvsColors[o] = k === 1 ? 1.0 : 0.0;
      uvsColors[o + 1] = k === 2 ? 1.0 : 0.0;
      uvcWords[o + 2] = packedColor;
      uvsColors[o + 3] = 0.0;

      indices[v] = v;
      v += 1;
    }
  }

  return { name, positions, normals, uvsColors, indices };
}

function requireDesc(megaBuf: MegaBufBuildResult, name: string): MegaBufMeshDesc {
  const desc = findMeshDescriptor(megaBuf.manifest, name);
  if (!desc) {
    throw new Error(`StarterMeshKit missing mesh "${name}"`);
  }
  return desc;
}

/** Registers the starter assets in a typed `AssetCatalog` ready for `cookAssets` and `renderAssetSheet`. */
export function createStarterCatalog(): AssetCatalog<StarterAssetId> {
  const white: RgbaTuple = [255, 255, 255, 254];
  return createAssetCatalog([
    defineAsset({
      id: "floor",
      source: { kind: "procedural", mesh: createBoxMesh("floor", 32.0, 0.5, 32.0, white) },
      tags: ["environment", "static"],
    }),
    defineAsset({
      id: "actor",
      source: { kind: "procedural", mesh: createBoxMesh("actor", 1.4, 1.4, 1.8, white) },
      tags: ["character", "turntable"],
    }),
    defineAsset({
      id: "pillar",
      source: { kind: "procedural", mesh: createBoxMesh("pillar", 2.2, 3.6, 2.2, white) },
      tags: ["environment", "turntable"],
    }),
    defineAsset({
      id: "beacon",
      source: { kind: "procedural", mesh: createBeaconMesh("beacon", 0.55, 0.85, white) },
      tags: ["prop", "turntable"],
    }),
  ]);
}

/** Cooks the starter `AssetCatalog` under fail-closed budgets into a validated MegaBuf kit. */
export function buildStarterMegaBuf(): StarterMeshKit {
  const catalog = createStarterCatalog();
  const cooked = cookAssets(catalog, {
    maxTriangles: 512,
    maxVertices: 512,
    maxBoundsExtent: 40.0,
  });
  const { megaBuf } = cooked;
  return {
    catalog,
    cooked,
    megaBuf,
    floor: requireDesc(megaBuf, "floor"),
    actor: requireDesc(megaBuf, "actor"),
    pillar: requireDesc(megaBuf, "pillar"),
    beacon: requireDesc(megaBuf, "beacon"),
  };
}

/** Produces a global-vertex-indexed u32 index array with each mesh's `vertexOffset` applied. */
export function packMegaBufIndices(megaBuf: MegaBufBuildResult): Uint32Array {
  const out = new Uint32Array(megaBuf.manifest.totalIndices);
  for (const mesh of megaBuf.manifest.meshes) {
    for (let i = 0; i < mesh.indexCount; i++) {
      const slot = mesh.indexOffset + i;
      out[slot] = ((megaBuf.indices[slot] ?? 0) + mesh.vertexOffset) >>> 0;
    }
  }
  return out;
}
