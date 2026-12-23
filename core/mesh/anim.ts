// Zero-allocation skeletal animation clip evaluator, pose cross-fader, and SoA `BoneMats`
// skinning matrix writer matching `core/mesh/skin.hull` (`gpu hull BoneMats[N]`).

import {
  computeBoneMatsLayout,
  createBoneMatrixUpload,
  type BoneMatrixUpload,
  type BoneMatrixUploadOptions,
  type BoneMatsColumnLike,
  type BoneMatsLayout,
} from "./bone_upload.ts";
import { mat4FromTrsInto, mat4MultiplyInto, quatNormalizeInto, quatSlerpInto } from "./glb_math.ts";
import type { GlbAnimationClip, GlbSkin } from "./glb_rig.ts";
import type { ParsedGlbScene } from "./glb_scene.ts";

export {
  computeBoneMatsLayout,
  createBoneMatrixUpload,
  type BoneMatrixUpload,
  type BoneMatrixUploadOptions,
  type BoneMatsColumnLike,
  type BoneMatsLayout,
};

export interface SkeletonPose {
  readonly nodeCount: number;
  readonly translations: Float32Array;
  readonly rotations: Float32Array;
  readonly scales: Float32Array;
}

export interface EvaluateClipOptions {
  readonly loop?: boolean;
  readonly preserveExisting?: boolean;
}

export interface SkinWorkspace {
  readonly nodeCount: number;
  readonly worldMatrices: Float32Array;
  readonly localMat: Float32Array;
  readonly jointMat: Float32Array;
}

export function createSkeletonPose(scene: ParsedGlbScene): SkeletonPose {
  const n = scene.nodes.length;
  const pose: SkeletonPose = {
    nodeCount: n,
    translations: new Float32Array(n * 3),
    rotations: new Float32Array(n * 4),
    scales: new Float32Array(n * 3),
  };
  resetPoseToBind(scene, pose);
  return pose;
}

export function resetPoseToBind(scene: ParsedGlbScene, outPose: SkeletonPose): void {
  const n = Math.min(scene.nodes.length, outPose.nodeCount);
  for (let i = 0; i < n; i++) {
    const node = scene.nodes[i];
    if (!node) continue;
    outPose.translations[i * 3] = node.translation[0];
    outPose.translations[i * 3 + 1] = node.translation[1];
    outPose.translations[i * 3 + 2] = node.translation[2];
    outPose.rotations[i * 4] = node.rotation[0];
    outPose.rotations[i * 4 + 1] = node.rotation[1];
    outPose.rotations[i * 4 + 2] = node.rotation[2];
    outPose.rotations[i * 4 + 3] = node.rotation[3];
    outPose.scales[i * 3] = node.scale[0];
    outPose.scales[i * 3 + 1] = node.scale[1];
    outPose.scales[i * 3 + 2] = node.scale[2];
  }
}

export function createSkinWorkspace(nodeCount: number): SkinWorkspace {
  return {
    nodeCount,
    worldMatrices: new Float32Array(nodeCount * 16),
    localMat: new Float32Array(16),
    jointMat: new Float32Array(16),
  };
}

function findKeyframeInterval(times: Float32Array, t: number): number {
  let lo = 0;
  let hi = times.length - 2;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const tMid = times[mid] ?? 0;
    const tNext = times[mid + 1] ?? 0;
    if (t < tMid) hi = mid - 1;
    else if (t >= tNext) lo = mid + 1;
    else return mid;
  }
  return Math.max(0, Math.min(times.length - 2, lo));
}

function evalCubicHermite(
  out: Float32Array,
  outOff: number,
  vals: Float32Array,
  k0: number,
  k1: number,
  comps: number,
  dt: number,
  s: number,
): void {
  const s2 = s * s;
  const s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1;
  const h10 = s3 - 2 * s2 + s;
  const h01 = -2 * s3 + 3 * s2;
  const h11 = s3 - s2;
  const v0Base = (k0 * 3 + 1) * comps;
  const b0Base = (k0 * 3 + 2) * comps;
  const a1Base = (k1 * 3) * comps;
  const v1Base = (k1 * 3 + 1) * comps;
  for (let c = 0; c < comps; c++) {
    out[outOff + c] =
      h00 * (vals[v0Base + c] ?? 0) +
      h10 * dt * (vals[b0Base + c] ?? 0) +
      h01 * (vals[v1Base + c] ?? 0) +
      h11 * dt * (vals[a1Base + c] ?? 0);
  }
}

/** Evaluates an animation clip at `timeSec` into `outPose` with zero heap allocations. */
export function evaluateClipPose(
  scene: ParsedGlbScene,
  clip: GlbAnimationClip,
  timeSec: number,
  outPose: SkeletonPose,
  opts: EvaluateClipOptions = {},
): void {
  if (opts.preserveExisting !== true) resetPoseToBind(scene, outPose);
  const loop = opts.loop !== false;
  let t = Number.isFinite(timeSec) ? timeSec : 0;
  if (clip.duration > 0) {
    if (loop) {
      t = t % clip.duration;
      if (t < 0) t += clip.duration;
    } else {
      t = Math.max(0, Math.min(clip.duration, t));
    }
  } else {
    t = 0;
  }

  for (let ci = 0; ci < clip.channels.length; ci++) {
    const ch = clip.channels[ci];
    if (!ch || ch.path === "weights" || ch.targetNode >= outPose.nodeCount) continue;
    const { input, output, interpolation, components } = ch.sampler;
    const keyCount = input.length;
    if (keyCount === 0) continue;

    const dst = ch.path === "translation"
      ? outPose.translations
      : ch.path === "rotation"
        ? outPose.rotations
        : outPose.scales;
    const dstOff = ch.targetNode * components;
    const stride = interpolation === "CUBICSPLINE" ? 3 : 1;
    const valSlot = interpolation === "CUBICSPLINE" ? 1 : 0;

    const firstT = input[0] ?? 0;
    const lastT = input[keyCount - 1] ?? 0;
    if (keyCount === 1 || t <= firstT) {
      const base = valSlot * components;
      for (let c = 0; c < components; c++) dst[dstOff + c] = output[base + c] ?? 0;
      if (ch.path === "rotation") {
        quatNormalizeInto(dst, dstOff, dst[dstOff] ?? 0, dst[dstOff + 1] ?? 0, dst[dstOff + 2] ?? 0, dst[dstOff + 3] ?? 1);
      }
      continue;
    }
    if (t >= lastT) {
      const base = ((keyCount - 1) * stride + valSlot) * components;
      for (let c = 0; c < components; c++) dst[dstOff + c] = output[base + c] ?? 0;
      if (ch.path === "rotation") {
        quatNormalizeInto(dst, dstOff, dst[dstOff] ?? 0, dst[dstOff + 1] ?? 0, dst[dstOff + 2] ?? 0, dst[dstOff + 3] ?? 1);
      }
      continue;
    }

    const k0 = findKeyframeInterval(input, t);
    const k1 = k0 + 1;
    const t0 = input[k0] ?? 0;
    const t1 = input[k1] ?? t0;
    const dt = t1 - t0;
    const s = dt > 1e-8 ? Math.max(0, Math.min(1, (t - t0) / dt)) : 0;

    if (interpolation === "STEP") {
      const base = k0 * components;
      for (let c = 0; c < components; c++) dst[dstOff + c] = output[base + c] ?? 0;
      if (ch.path === "rotation") {
        quatNormalizeInto(dst, dstOff, dst[dstOff] ?? 0, dst[dstOff + 1] ?? 0, dst[dstOff + 2] ?? 0, dst[dstOff + 3] ?? 1);
      }
    } else if (interpolation === "CUBICSPLINE") {
      evalCubicHermite(dst, dstOff, output, k0, k1, components, dt, s);
      if (ch.path === "rotation") {
        quatNormalizeInto(dst, dstOff, dst[dstOff] ?? 0, dst[dstOff + 1] ?? 0, dst[dstOff + 2] ?? 0, dst[dstOff + 3] ?? 1);
      }
    } else if (ch.path === "rotation") {
      const o0 = k0 * 4;
      const o1 = k1 * 4;
      quatSlerpInto(
        dst, dstOff,
        output[o0] ?? 0, output[o0 + 1] ?? 0, output[o0 + 2] ?? 0, output[o0 + 3] ?? 1,
        output[o1] ?? 0, output[o1 + 1] ?? 0, output[o1 + 2] ?? 0, output[o1 + 3] ?? 1,
        s,
      );
    } else {
      const o0 = k0 * components;
      const o1 = k1 * components;
      for (let c = 0; c < components; c++) {
        const a = output[o0 + c] ?? 0;
        const b = output[o1 + c] ?? 0;
        dst[dstOff + c] = a + (b - a) * s;
      }
    }
  }
}

/** Zero-allocation linear/slerp blend between two poses (`alpha` in `[0, 1]`). */
export function crossFadePoses(
  poseA: SkeletonPose,
  poseB: SkeletonPose,
  alpha: number,
  outPose: SkeletonPose,
): void {
  const n = Math.min(poseA.nodeCount, poseB.nodeCount, outPose.nodeCount);
  const w = Math.max(0, Math.min(1, alpha));
  for (let i = 0; i < n; i++) {
    const o3 = i * 3;
    outPose.translations[o3] = (poseA.translations[o3] ?? 0) + ((poseB.translations[o3] ?? 0) - (poseA.translations[o3] ?? 0)) * w;
    outPose.translations[o3 + 1] = (poseA.translations[o3 + 1] ?? 0) + ((poseB.translations[o3 + 1] ?? 0) - (poseA.translations[o3 + 1] ?? 0)) * w;
    outPose.translations[o3 + 2] = (poseA.translations[o3 + 2] ?? 0) + ((poseB.translations[o3 + 2] ?? 0) - (poseA.translations[o3 + 2] ?? 0)) * w;
    outPose.scales[o3] = (poseA.scales[o3] ?? 1) + ((poseB.scales[o3] ?? 1) - (poseA.scales[o3] ?? 1)) * w;
    outPose.scales[o3 + 1] = (poseA.scales[o3 + 1] ?? 1) + ((poseB.scales[o3 + 1] ?? 1) - (poseA.scales[o3 + 1] ?? 1)) * w;
    outPose.scales[o3 + 2] = (poseA.scales[o3 + 2] ?? 1) + ((poseB.scales[o3 + 2] ?? 1) - (poseA.scales[o3 + 2] ?? 1)) * w;
    const o4 = i * 4;
    quatSlerpInto(
      outPose.rotations, o4,
      poseA.rotations[o4] ?? 0, poseA.rotations[o4 + 1] ?? 0, poseA.rotations[o4 + 2] ?? 0, poseA.rotations[o4 + 3] ?? 1,
      poseB.rotations[o4] ?? 0, poseB.rotations[o4 + 1] ?? 0, poseB.rotations[o4 + 2] ?? 0, poseB.rotations[o4 + 3] ?? 1,
      w,
    );
  }
}

/**
 * Evaluates world transforms in topological order and writes `world[joint] * inverseBind[j]`
 * directly into the SoA `BoneMats` staging columns (`c0`, `c1`, `c2`, `c3`) with zero allocations.
 */
export function computeSkinMatricesInto(
  scene: ParsedGlbScene,
  skin: GlbSkin,
  pose: SkeletonPose,
  staging: Float32Array,
  layout: BoneMatsLayout,
  workspace: SkinWorkspace,
): number {
  if (staging.byteLength < layout.byteLength) {
    throw new RangeError(`BoneMats staging buffer (${staging.byteLength}B) < layout.byteLength (${layout.byteLength}B)`);
  }
  if (workspace.nodeCount < scene.nodes.length) {
    throw new RangeError(`SkinWorkspace nodeCount (${workspace.nodeCount}) < scene.nodes.length (${scene.nodes.length})`);
  }
  if (pose.nodeCount < scene.nodes.length) {
    throw new RangeError(`SkeletonPose nodeCount (${pose.nodeCount}) < scene.nodes.length (${scene.nodes.length})`);
  }
  const { worldMatrices, localMat, jointMat } = workspace;
  const order = scene.topoOrder;
  for (let i = 0; i < order.length; i++) {
    const idx = order[i];
    if (idx === undefined) continue;
    const node = scene.nodes[idx];
    if (!node) continue;
    const o3 = idx * 3;
    const o4 = idx * 4;
    mat4FromTrsInto(
      localMat, 0,
      pose.translations[o3] ?? 0, pose.translations[o3 + 1] ?? 0, pose.translations[o3 + 2] ?? 0,
      pose.rotations[o4] ?? 0, pose.rotations[o4 + 1] ?? 0, pose.rotations[o4 + 2] ?? 0, pose.rotations[o4 + 3] ?? 1,
      pose.scales[o3] ?? 1, pose.scales[o3 + 1] ?? 1, pose.scales[o3 + 2] ?? 1,
    );
    if (node.parentIndex >= 0) {
      mat4MultiplyInto(worldMatrices, idx * 16, worldMatrices, node.parentIndex * 16, localMat, 0);
    } else {
      worldMatrices.set(localMat, idx * 16);
    }
  }

  const c0Base = layout.columns.c0.relOffset >>> 2;
  const c1Base = layout.columns.c1.relOffset >>> 2;
  const c2Base = layout.columns.c2.relOffset >>> 2;
  const c3Base = layout.columns.c3.relOffset >>> 2;
  if (skin.joints.length > layout.capacity) {
    throw new RangeError(
      `Skin "${skin.name}" has ${skin.joints.length} joints, exceeding BoneMats capacity (${layout.capacity})`,
    );
  }
  const count = skin.joints.length;

  for (let j = 0; j < count; j++) {
    const jointNode = skin.joints[j];
    if (jointNode === undefined) continue;
    if (jointNode < 0 || jointNode >= scene.nodes.length) {
      throw new RangeError(`Skin "${skin.name}" joint[${j}]=${jointNode} out of range (${scene.nodes.length})`);
    }
    mat4MultiplyInto(jointMat, 0, worldMatrices, jointNode * 16, skin.inverseBindMatrices, j * 16);
    const jo = j * 4;
    staging[c0Base + jo] = jointMat[0] ?? 1; staging[c0Base + jo + 1] = jointMat[1] ?? 0;
    staging[c0Base + jo + 2] = jointMat[2] ?? 0; staging[c0Base + jo + 3] = jointMat[3] ?? 0;
    staging[c1Base + jo] = jointMat[4] ?? 0; staging[c1Base + jo + 1] = jointMat[5] ?? 1;
    staging[c1Base + jo + 2] = jointMat[6] ?? 0; staging[c1Base + jo + 3] = jointMat[7] ?? 0;
    staging[c2Base + jo] = jointMat[8] ?? 0; staging[c2Base + jo + 1] = jointMat[9] ?? 0;
    staging[c2Base + jo + 2] = jointMat[10] ?? 1; staging[c2Base + jo + 3] = jointMat[11] ?? 0;
    staging[c3Base + jo] = jointMat[12] ?? 0; staging[c3Base + jo + 1] = jointMat[13] ?? 0;
    staging[c3Base + jo + 2] = jointMat[14] ?? 0; staging[c3Base + jo + 3] = jointMat[15] ?? 1;
  }
  return count;
}
