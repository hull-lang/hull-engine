// Full glTF 2.0 scene orchestrator (`parseGlbScene`):
// combines node hierarchy, PBR materials, embedded images, skins, animations,
// UCX_*/col_* collision hulls, *_LOD* submeshes, deterministic partIds, and markers.

import { buildColliderHull, type GlbColliderHull } from "./glb_colliders.ts";
import { isRecord, parseGlbContainer, readOptionalString } from "./glb_container.ts";
import { parseGlbImages, parseGlbMaterials, type GlbImageSlice, type GlbMaterial } from "./glb_materials.ts";
import { mat4DecomposeTrs } from "./glb_math.ts";
import { parseGlbNodesAndHierarchy, type GlbSceneNode } from "./glb_nodes.ts";
import { buildNodeSubmeshes, type GlbSubmesh } from "./glb_primitives.ts";
import { parseGlbAnimations, parseGlbSkins, type GlbAnimationClip, type GlbSkin } from "./glb_rig.ts";

export type { GlbColliderHull, GlbSceneNode, GlbSubmesh };

export interface ParseGlbSceneOptions {
  readonly sceneIndex?: number;
  readonly maxIndex16?: boolean;
  readonly defaultColor?: readonly [number, number, number, number];
  readonly defaultMaterialId?: number;
}

export interface GlbSceneNodeMarker {
  readonly name: string;
  readonly nodeIndex: number;
  readonly position: readonly [number, number, number];
  readonly rotation: readonly [number, number, number, number];
  readonly scale: readonly [number, number, number];
  readonly worldMatrix: Float32Array;
  readonly extras?: Record<string, unknown>;
}

export interface ParsedGlbScene {
  readonly nodes: readonly GlbSceneNode[];
  readonly rootNodes: readonly number[];
  readonly topoOrder: readonly number[];
  readonly submeshes: readonly GlbSubmesh[];
  readonly partNames: readonly string[];
  readonly colliders: readonly GlbColliderHull[];
  readonly markers: readonly GlbSceneNodeMarker[];
  readonly materials: readonly GlbMaterial[];
  readonly images: readonly GlbImageSlice[];
  readonly skins: readonly GlbSkin[];
  readonly animations: readonly GlbAnimationClip[];
}

const COLLIDER_RE = /^(?:UCX|col)(?:$|[_.-])/i;
const LOD_RE = /_LOD(\d+)$/i;
const MARKER_NAME_RE = /^(?:spawn|hazard|light|trigger)(?:$|[_.-])/i;

function detectLodInfo(name: string): { readonly level: number; readonly group: string } | undefined {
  const m = LOD_RE.exec(name);
  if (!m || m[1] === undefined) return undefined;
  return { level: Number.parseInt(m[1], 10), group: name.slice(0, m.index).toLowerCase() };
}

/** Parses a complete glTF 2.0 `.glb` scene with hierarchy, materials, skins, animations, colliders, LODs, and markers. */
export function parseGlbScene(
  input: Uint8Array | ArrayBuffer,
  opts: ParseGlbSceneOptions = {},
): ParsedGlbScene {
  const c = parseGlbContainer(input);
  const meshesRaw = c.gltf["meshes"];
  if (meshesRaw !== undefined && !Array.isArray(meshesRaw)) throw new Error("Invalid GLB meshes array");
  const meshList = Array.isArray(meshesRaw) ? meshesRaw : [];

  const { nodes, rootNodes, topoOrder, sceneOrder } = parseGlbNodesAndHierarchy(c, meshList.length, opts.sceneIndex);
  const images = parseGlbImages(c);
  const materials = parseGlbMaterials(c, images.length);
  const skins = parseGlbSkins(c, nodes.length);
  const animations = parseGlbAnimations(c, nodes.length);

  for (const n of nodes) {
    if (n.skinIndex >= skins.length) {
      throw new Error(`GLB nodes[${n.index}].skin=${n.skinIndex} out of range (${skins.length})`);
    }
  }

  const submeshes: GlbSubmesh[] = [];
  const partNames: string[] = [];
  const colliders: GlbColliderHull[] = [];
  const markers: GlbSceneNodeMarker[] = [];
  const normMatScratch = new Float32Array(9);
  const defaultColor = opts.defaultColor ?? [235, 235, 235, 254];
  const defaultMaterialId = opts.defaultMaterialId ?? 0;

  for (let ti = 0; ti < sceneOrder.length; ti++) {
    const nIdx = sceneOrder[ti];
    if (nIdx === undefined) continue;
    const node = nodes[nIdx];
    if (!node) continue;

    if (node.name.length > 0 && (node.meshIndex < 0 || MARKER_NAME_RE.test(node.name))) {
      const dec = mat4DecomposeTrs(node.worldMatrix, 0);
      markers.push({
        name: node.name,
        nodeIndex: node.index,
        position: dec.translation,
        rotation: dec.rotation,
        scale: dec.scale,
        worldMatrix: node.worldMatrix,
        ...(node.extras !== undefined ? { extras: node.extras } : {}),
      });
    }
    if (node.meshIndex < 0) continue;

    const meshObj = meshList[node.meshIndex];
    if (!isRecord(meshObj) || !Array.isArray(meshObj["primitives"])) {
      throw new Error(`GLB mesh[${node.meshIndex}] missing primitives`);
    }
    const meshName = readOptionalString(meshObj, "name") ?? `mesh_${node.meshIndex}`;
    const effectiveName = node.name.length > 0 ? node.name : meshName;

    if (COLLIDER_RE.test(effectiveName) || COLLIDER_RE.test(meshName)) {
      const colName = COLLIDER_RE.test(effectiveName) ? effectiveName : meshName;
      colliders.push(buildColliderHull(c, node, meshObj, colName));
      continue;
    }

    const partId = partNames.length;
    partNames.push(effectiveName);
    const lodInfo = detectLodInfo(effectiveName) ?? detectLodInfo(meshName);
    const lodLevel = lodInfo?.level ?? 0;
    const lodGroup = lodInfo?.group;

    buildNodeSubmeshes(
      {
        container: c,
        node,
        meshObj,
        effectiveName,
        partId,
        lodLevel,
        lodGroup,
        materials,
        skins,
        maxIndex16: opts.maxIndex16 === true,
        defaultColor,
        defaultMaterialId,
        normMatScratch,
      },
      submeshes,
    );
  }

  return { nodes, rootNodes, topoOrder, submeshes, partNames, colliders, markers, materials, images, skins, animations };
}
