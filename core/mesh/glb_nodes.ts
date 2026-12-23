// glTF 2.0 scene node hierarchy parser: TRS/matrix composition, parent-before-child
// topological order, and fail-closed cycle/multi-parent validation.

import {
  isRecord,
  readFiniteTuple,
  readOptionalNonNegInt,
  readOptionalString,
  type GlbContainer,
} from "./glb_container.ts";
import {
  mat4DecomposeTrs,
  mat4FromTrsInto,
  mat4IdentityInto,
  mat4MultiplyInto,
} from "./glb_math.ts";

export interface GlbSceneNode {
  readonly index: number;
  readonly name: string;
  readonly parentIndex: number;
  readonly children: readonly number[];
  readonly meshIndex: number;
  readonly skinIndex: number;
  readonly translation: readonly [number, number, number];
  readonly rotation: readonly [number, number, number, number];
  readonly scale: readonly [number, number, number];
  readonly localMatrix: Float32Array;
  readonly worldMatrix: Float32Array;
  readonly extras?: Record<string, unknown>;
}

export interface ParsedGlbHierarchy {
  readonly nodes: readonly GlbSceneNode[];
  readonly rootNodes: readonly number[];
  readonly topoOrder: readonly number[];
  readonly sceneOrder: readonly number[];
}

export function parseGlbNodesAndHierarchy(
  c: GlbContainer,
  meshCount: number,
  sceneIndexOpt: number | undefined,
): ParsedGlbHierarchy {
  const nodesRaw = c.gltf["nodes"];
  if (nodesRaw !== undefined && !Array.isArray(nodesRaw)) throw new Error("Invalid GLB nodes array");
  const count = Array.isArray(nodesRaw) ? nodesRaw.length : 0;

  if (count === 0 && meshCount > 0) {
    const nodes: GlbSceneNode[] = [];
    const roots: number[] = [];
    const meshesRaw = c.gltf["meshes"];
    for (let i = 0; i < meshCount; i++) {
      const mObj = Array.isArray(meshesRaw) ? meshesRaw[i] : undefined;
      const name = (isRecord(mObj) ? readOptionalString(mObj, "name") : undefined) ?? `mesh_${i}`;
      const localMatrix = new Float32Array(16);
      const worldMatrix = new Float32Array(16);
      mat4IdentityInto(localMatrix, 0);
      mat4IdentityInto(worldMatrix, 0);
      nodes.push({
        index: i, name, parentIndex: -1, children: [], meshIndex: i, skinIndex: -1,
        translation: [0, 0, 0], rotation: [0, 0, 0, 1], scale: [1, 1, 1],
        localMatrix, worldMatrix,
      });
      roots.push(i);
    }
    return { nodes, rootNodes: roots, topoOrder: roots.slice(), sceneOrder: roots.slice() };
  }

  const rawList = Array.isArray(nodesRaw) ? nodesRaw : [];
  const parents = new Int32Array(count).fill(-1);
  const childrenList: number[][] = [];
  const locals: Float32Array[] = [];
  const worlds: Float32Array[] = [];
  const meta: Array<{
    readonly t: readonly [number, number, number];
    readonly r: readonly [number, number, number, number];
    readonly s: readonly [number, number, number];
    readonly name: string;
    readonly meshIndex: number;
    readonly skinIndex: number;
    readonly extras?: Record<string, unknown>;
  }> = [];

  for (let i = 0; i < count; i++) {
    const item = rawList[i];
    if (!isRecord(item)) throw new Error(`Invalid GLB nodes[${i}]`);
    const ctx = `nodes[${i}]`;
    const meshIdx = readOptionalNonNegInt(item, "mesh", ctx);
    if (meshIdx !== undefined && meshIdx >= meshCount) {
      throw new Error(`GLB ${ctx}.mesh=${meshIdx} out of range (${meshCount})`);
    }
    const skinIdx = readOptionalNonNegInt(item, "skin", ctx);
    const chRaw = item["children"];
    const ch: number[] = [];
    if (chRaw !== undefined) {
      if (!Array.isArray(chRaw)) throw new Error(`Invalid GLB ${ctx}.children`);
      for (let k = 0; k < chRaw.length; k++) {
        const ci = chRaw[k];
        if (typeof ci !== "number" || !Number.isInteger(ci) || ci < 0 || ci >= count) {
          throw new Error(`GLB ${ctx}.children[${k}]=${String(ci)} out of range (${count})`);
        }
        if (parents[ci] !== -1) {
          throw new Error(`GLB node ${ci} has multiple parents (${parents[ci]} and ${i})`);
        }
        parents[ci] = i;
        ch.push(ci);
      }
    }
    childrenList.push(ch);

    const localMatrix = new Float32Array(16);
    let t: readonly [number, number, number] = [0, 0, 0];
    let r: readonly [number, number, number, number] = [0, 0, 0, 1];
    let s: readonly [number, number, number] = [1, 1, 1];
    if (item["matrix"] !== undefined) {
      const mat = readFiniteTuple(item["matrix"], 16, `${ctx}.matrix`);
      for (let m = 0; m < 16; m++) localMatrix[m] = mat[m] ?? 0;
      const dec = mat4DecomposeTrs(localMatrix, 0);
      t = dec.translation; r = dec.rotation; s = dec.scale;
    } else {
      if (item["translation"] !== undefined) {
        const tv = readFiniteTuple(item["translation"], 3, `${ctx}.translation`);
        t = [tv[0] ?? 0, tv[1] ?? 0, tv[2] ?? 0];
      }
      if (item["rotation"] !== undefined) {
        const rv = readFiniteTuple(item["rotation"], 4, `${ctx}.rotation`);
        r = [rv[0] ?? 0, rv[1] ?? 0, rv[2] ?? 0, rv[3] ?? 1];
      }
      if (item["scale"] !== undefined) {
        const sv = readFiniteTuple(item["scale"], 3, `${ctx}.scale`);
        s = [sv[0] ?? 1, sv[1] ?? 1, sv[2] ?? 1];
      }
      mat4FromTrsInto(localMatrix, 0, t[0], t[1], t[2], r[0], r[1], r[2], r[3], s[0], s[1], s[2]);
    }
    locals.push(localMatrix);
    worlds.push(new Float32Array(16));
    const extrasRaw = item["extras"];
    meta.push({
      t, r, s,
      name: readOptionalString(item, "name") ?? "",
      meshIndex: meshIdx ?? -1,
      skinIndex: skinIdx ?? -1,
      ...(isRecord(extrasRaw) ? { extras: extrasRaw } : {}),
    });
  }

  const rootNodes: number[] = [];
  const scenesRaw = c.gltf["scenes"];
  if (Array.isArray(scenesRaw) && scenesRaw.length > 0) {
    const defScene = readOptionalNonNegInt(c.gltf, "scene", "root") ?? 0;
    const sIdx = sceneIndexOpt ?? defScene;
    const sceneObj = scenesRaw[sIdx];
    if (!isRecord(sceneObj)) throw new Error(`GLB scenes[${sIdx}] out of range`);
    const sNodes = sceneObj["nodes"];
    if (Array.isArray(sNodes)) {
      const seenRoots = new Set<number>();
      for (let i = 0; i < sNodes.length; i++) {
        const ni = sNodes[i];
        if (typeof ni !== "number" || !Number.isInteger(ni) || ni < 0 || ni >= count) {
          throw new Error(`GLB scenes[${sIdx}].nodes[${i}]=${String(ni)} out of range`);
        }
        if (parents[ni] !== -1) {
          throw new Error(`GLB scenes[${sIdx}].nodes[${i}]=${ni} is not a root node (parent=${parents[ni]})`);
        }
        if (seenRoots.has(ni)) {
          throw new Error(`GLB scenes[${sIdx}].nodes contains duplicate root node ${ni}`);
        }
        seenRoots.add(ni);
        rootNodes.push(ni);
      }
    }
  } else {
    for (let i = 0; i < count; i++) if (parents[i] === -1) rootNodes.push(i);
  }

  const state = new Uint8Array(count);
  const topoOrder: number[] = [];
  const sceneOrder: number[] = [];
  const visit = (idx: number, parentWorld: Float32Array | null, inScene: boolean): void => {
    if (state[idx] === 1) throw new Error(`GLB node hierarchy contains a cycle at node ${idx}`);
    if (state[idx] === 2) return;
    state[idx] = 1;
    const local = locals[idx];
    const world = worlds[idx];
    if (local && world) {
      if (parentWorld) mat4MultiplyInto(world, 0, parentWorld, 0, local, 0);
      else world.set(local);
    }
    topoOrder.push(idx);
    if (inScene) sceneOrder.push(idx);
    const ch = childrenList[idx] ?? [];
    for (let k = 0; k < ch.length; k++) {
      const ci = ch[k];
      if (ci !== undefined) visit(ci, world ?? null, inScene);
    }
    state[idx] = 2;
  };
  for (let i = 0; i < rootNodes.length; i++) {
    const r = rootNodes[i];
    if (r !== undefined) visit(r, null, true);
  }
  for (let i = 0; i < count; i++) {
    if (state[i] === 0 && parents[i] === -1) visit(i, null, false);
  }
  for (let i = 0; i < count; i++) {
    if (state[i] === 0) throw new Error(`GLB node hierarchy contains a cycle involving node ${i}`);
  }

  const nodes: GlbSceneNode[] = [];
  for (let i = 0; i < count; i++) {
    const trs = meta[i];
    const localMatrix = locals[i];
    const worldMatrix = worlds[i];
    if (!trs || !localMatrix || !worldMatrix) continue;
    nodes.push({
      index: i,
      name: trs.name,
      parentIndex: parents[i] ?? -1,
      children: childrenList[i] ?? [],
      meshIndex: trs.meshIndex,
      skinIndex: trs.skinIndex,
      translation: trs.t,
      rotation: trs.r,
      scale: trs.s,
      localMatrix,
      worldMatrix,
      ...(trs.extras !== undefined ? { extras: trs.extras } : {}),
    });
  }
  return { nodes, rootNodes, topoOrder, sceneOrder };
}
