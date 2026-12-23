// Pure math, auto-framing CameraRig setup, uniform packing, option validation, and studio clear
// color helpers for the studio turntable renderer (`core/assets/turntable.ts`).

import type { MegaBufMeshDesc } from "../mesh/codec.ts";
import { computeCameraViewProj, type CameraRig } from "../render/camera.ts";

export interface TurntableViewSpec {
  readonly name: string;
  readonly yawRad: number;
  readonly pitchRad: number;
  readonly distanceScale?: number;
}

export const STATIC_TURNTABLE_VIEWS: readonly TurntableViewSpec[] = [
  { name: "front", yawRad: 0.0, pitchRad: 0.14 },
  { name: "hero_3q", yawRad: Math.PI * 0.25, pitchRad: 0.26 },
  { name: "side", yawRad: Math.PI * 0.5, pitchRad: 0.14 },
  { name: "rear_top", yawRad: Math.PI * 1.18, pitchRad: 0.58 },
];

export const DEFAULT_POSE_VIEW: TurntableViewSpec = {
  name: "pose_3q",
  yawRad: Math.PI * 0.25,
  pitchRad: 0.22,
};

export interface FramedTurntableCamera {
  readonly view: Float32Array;
  readonly proj: Float32Array;
  readonly viewProj: Float32Array;
  readonly camPos: readonly [number, number, number];
  readonly target: readonly [number, number, number];
  readonly framingRadius: number;
  readonly groundY: number;
}

export interface TurntableUniformValues {
  readonly viewProj: Float32Array;
  readonly camPos: readonly [number, number, number];
  readonly target: readonly [number, number, number];
  readonly boundsRadius: number;
  readonly groundY: number;
  readonly vertexOffset: number;
  readonly indexOffset: number;
  readonly isSrgbTarget: boolean;
  readonly exposure: number;
  readonly floorRadius: number;
  readonly studioBgLinear: readonly [number, number, number];
}

export function validateTurntableView(view: TurntableViewSpec, ctx: string): void {
  if (!Number.isFinite(view.yawRad)) throw new RangeError(`${ctx}: yawRad must be finite (got ${view.yawRad})`);
  if (!Number.isFinite(view.pitchRad)) throw new RangeError(`${ctx}: pitchRad must be finite (got ${view.pitchRad})`);
  if (view.distanceScale !== undefined && (!Number.isFinite(view.distanceScale) || view.distanceScale <= 0)) {
    throw new RangeError(`${ctx}: distanceScale must be finite > 0 (got ${view.distanceScale})`);
  }
}

/** Auto-frames a perspective CameraRig around `mesh`'s AABB center (works for off-origin and tiny props). */
export function computeAutoFramedCamera(
  mesh: MegaBufMeshDesc,
  viewSpec: TurntableViewSpec,
  aspect: number,
  fovRad: number,
  framingPadding: number,
): FramedTurntableCamera {
  validateTurntableView(viewSpec, `view "${viewSpec.name}"`);
  const minX = mesh.aabbMin[0], minY = mesh.aabbMin[1], minZ = mesh.aabbMin[2];
  const maxX = mesh.aabbMax[0], maxY = mesh.aabbMax[1], maxZ = mesh.aabbMax[2];

  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const cz = 0.5 * (minZ + maxZ);

  const aabbRadius = Math.hypot(0.5 * (maxX - minX), 0.5 * (maxY - minY), 0.5 * (maxZ - minZ));
  const framingRadius = Math.max(aabbRadius, 1e-4);

  const safeAspect = Math.max(aspect, 0.1);
  const halfV = fovRad * 0.5;
  const halfH = Math.atan(Math.tan(halfV) * safeAspect);
  const vDist = framingRadius / Math.sin(halfV);
  const hDist = framingRadius / Math.sin(halfH);
  const distScale = viewSpec.distanceScale ?? 1.0;
  const distance = Math.max(vDist, hDist) * framingPadding * distScale;

  const cosP = Math.cos(viewSpec.pitchRad);
  const eyeX = cx + distance * cosP * Math.sin(viewSpec.yawRad);
  const eyeY = cy + distance * Math.sin(viewSpec.pitchRad);
  const eyeZ = cz + distance * cosP * Math.cos(viewSpec.yawRad);

  const rig: CameraRig = {
    kind: "perspective",
    eyeX, eyeY, eyeZ,
    targetX: cx, targetY: cy, targetZ: cz,
    fovRad,
    aspect: safeAspect,
    near: Math.max(distance * 0.01, 1e-5),
    far: Math.max(distance * 10.0, framingRadius * 20.0, 1.0),
  };

  const view = new Float32Array(16);
  const proj = new Float32Array(16);
  const viewProj = new Float32Array(16);
  computeCameraViewProj(view, proj, viewProj, rig);

  return {
    view,
    proj,
    viewProj,
    camPos: [eyeX, eyeY, eyeZ],
    target: [cx, cy, cz],
    framingRadius,
    groundY: minY,
  };
}

function acesChannel(x: number, exposure: number): number {
  const r = Math.max(x, 0) * exposure;
  const num = r * (r * 2.51 + 0.03);
  const den = r * (r * 2.43 + 0.59) + 0.14;
  return Math.min(Math.max(num / den, 0), 1);
}

/** Matches `turntable_output` ACES + display encode with alpha=0 for asset-only coverage masking. */
export function computeStudioClearColor(
  studioBgLinear: readonly [number, number, number],
  exposure: number,
  encodeSrgb: boolean,
): GPUColorDict {
  const e = Math.max(exposure, 0.05);
  const fr = acesChannel(studioBgLinear[0], e);
  const fg = acesChannel(studioBgLinear[1], e);
  const fb = acesChannel(studioBgLinear[2], e);
  return {
    r: encodeSrgb ? Math.pow(fr, 1 / 2.2) : fr,
    g: encodeSrgb ? Math.pow(fg, 1 / 2.2) : fg,
    b: encodeSrgb ? Math.pow(fb, 1 / 2.2) : fb,
    a: 0.0,
  };
}

/** Packs `TurntableUniformsUniform` (128 bytes / 32 floats, canonical alphabetical std140 layout). */
export function packTurntableUniforms(out: Float32Array, u: TurntableUniformValues): void {
  // cam_pos @ 0..3
  out[0] = u.camPos[0]; out[1] = u.camPos[1]; out[2] = u.camPos[2]; out[3] = u.boundsRadius;
  // flags0 @ 4..7
  out[4] = u.isSrgbTarget ? 1.0 : 0.0; out[5] = u.exposure; out[6] = u.vertexOffset; out[7] = u.indexOffset;
  // studio_bg @ 8..11
  out[8] = u.studioBgLinear[0]; out[9] = u.studioBgLinear[1]; out[10] = u.studioBgLinear[2]; out[11] = u.floorRadius;
  // target_ground @ 12..15
  out[12] = u.target[0]; out[13] = u.target[1]; out[14] = u.target[2]; out[15] = u.groundY;
  // view_proj @ 16..31
  for (let i = 0; i < 16; i++) out[16 + i] = u.viewProj[i] ?? 0.0;
}

export function alignBytesPerRow256(rowBytes: number): number {
  return (rowBytes + 255) & ~255;
}
