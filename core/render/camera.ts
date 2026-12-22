// Zero-allocation Float32Array column-major 4x4 camera math for Y-up RH WebGPU [0, 1] clip space.
// Supports 2D ortho, isometric, 3D perspective, first-person (with roll), and third-person rigs.

export const CAMERA_MODE_PERSPECTIVE = 0;
export const CAMERA_MODE_ORTHO2D = 1;
export const CAMERA_MODE_ISOMETRIC = 2;
export const CAMERA_MODE_FIRST_PERSON = 3;
export const CAMERA_MODE_THIRD_PERSON = 4;

export interface CameraParams {
  readonly eyeX: number; readonly eyeY: number; readonly eyeZ: number;
  readonly targetX: number; readonly targetY: number; readonly targetZ: number;
  readonly fovRad: number; readonly aspect: number; readonly near: number; readonly far: number;
}

export type CameraRig =
  | {
      readonly kind: "perspective";
      readonly eyeX: number; readonly eyeY: number; readonly eyeZ: number;
      readonly targetX: number; readonly targetY: number; readonly targetZ: number;
      readonly upX?: number; readonly upY?: number; readonly upZ?: number;
      readonly fovRad: number; readonly aspect: number; readonly near: number; readonly far: number;
    }
  | {
      readonly kind: "ortho2d";
      readonly centerX: number; readonly centerY: number;
      readonly orthoHeight: number; readonly aspect: number;
      readonly zoom?: number; readonly rotationRad?: number;
      readonly near?: number; readonly far?: number;
    }
  | {
      readonly kind: "isometric";
      readonly targetX: number; readonly targetY: number; readonly targetZ: number;
      readonly orthoHeight: number; readonly aspect: number;
      readonly distance?: number; readonly yawRad?: number; readonly pitchRad?: number;
      readonly zoom?: number; readonly near?: number; readonly far?: number;
    }
  | {
      readonly kind: "first_person";
      readonly eyeX: number; readonly eyeY: number; readonly eyeZ: number;
      readonly yawRad: number; readonly pitchRad: number; readonly rollRad?: number;
      readonly fovRad: number; readonly aspect: number; readonly near: number; readonly far: number;
    }
  | {
      readonly kind: "third_person";
      readonly targetX: number; readonly targetY: number; readonly targetZ: number;
      readonly distance: number; readonly yawRad: number; readonly pitchRad: number;
      readonly shoulderOffsetX?: number; readonly heightOffsetY?: number;
      readonly fovRad: number; readonly aspect: number; readonly near: number; readonly far: number;
    };

export interface SlabCameraView {
  readonly mode?: ArrayLike<number>;
  readonly pos_x: ArrayLike<number>; readonly pos_y: ArrayLike<number>; readonly pos_z: ArrayLike<number>;
  readonly target_x: ArrayLike<number>; readonly target_y: ArrayLike<number>; readonly target_z: ArrayLike<number>;
  readonly up_x?: ArrayLike<number>; readonly up_y?: ArrayLike<number>; readonly up_z?: ArrayLike<number>;
  readonly yaw?: ArrayLike<number>; readonly pitch?: ArrayLike<number>; readonly roll?: ArrayLike<number>;
  readonly fov: ArrayLike<number>; readonly ortho_height?: ArrayLike<number>; readonly zoom?: ArrayLike<number>;
  readonly near?: ArrayLike<number>; readonly far?: ArrayLike<number>;
}

const DEFAULT_ISO_YAW = Math.PI * 0.25;
const DEFAULT_ISO_PITCH = Math.atan(Math.SQRT1_2);

export function mat4Identity(out: Float32Array): Float32Array {
  out[0] = 1; out[1] = 0; out[2] = 0; out[3] = 0;
  out[4] = 0; out[5] = 1; out[6] = 0; out[7] = 0;
  out[8] = 0; out[9] = 0; out[10] = 1; out[11] = 0;
  out[12] = 0; out[13] = 0; out[14] = 0; out[15] = 1;
  return out;
}

/** Writes a right-handed WebGPU perspective projection matrix (clip Z in [0, 1]). */
export function mat4Perspective(
  out: Float32Array, fovRad: number, aspect: number, near: number, far: number,
): Float32Array {
  out.fill(0, 0, 16);
  const f = 1 / Math.tan(fovRad * 0.5), nf = 1 / (near - far);
  out[0] = f / Math.max(aspect, 0.1); out[5] = f;
  out[10] = far * nf; out[11] = -1; out[14] = near * far * nf;
  return out;
}

/** Writes a right-handed WebGPU orthographic projection matrix (clip Z in [0, 1]). */
export function mat4Ortho(
  out: Float32Array, left: number, right: number, bottom: number, top: number, near: number, far: number,
): Float32Array {
  out.fill(0, 0, 16);
  const rl = right - left, tb = top - bottom, nf = near - far;
  const invRl = Math.abs(rl) > 1e-8 ? 1 / rl : 1;
  const invTb = Math.abs(tb) > 1e-8 ? 1 / tb : 1;
  const invNf = Math.abs(nf) > 1e-8 ? 1 / nf : -1;
  out[0] = 2 * invRl; out[5] = 2 * invTb; out[10] = invNf;
  out[12] = -(right + left) * invRl; out[13] = -(top + bottom) * invTb; out[14] = near * invNf; out[15] = 1;
  return out;
}

/**
 * Writes a right-handed view matrix looking from `(ex, ey, ez)` to `(tx, ty, tz)`.
 * Supports arbitrary `(upX, upY, upZ)` with graceful collinear fallback for nadir/zenith/flight views.
 * When `basisOut` (length >= 9) is provided, stores `[right(3), up(3), forward(3)]`.
 */
export function mat4LookAt(
  out: Float32Array,
  ex: number, ey: number, ez: number,
  tx: number, ty: number, tz: number,
  basisOut?: Float32Array,
  upX = 0, upY = 1, upZ = 0,
): Float32Array {
  let fx = tx - ex, fy = ty - ey, fz = tz - ez;
  const flen = Math.hypot(fx, fy, fz);
  if (flen < 1e-8) { fx = 0; fy = 0; fz = -1; } else { fx /= flen; fy /= flen; fz /= flen; }

  let wux = upX, wuy = upY, wuz = upZ;
  const ulen = Math.hypot(wux, wuy, wuz);
  if (ulen < 1e-8) { wux = 0; wuy = 1; wuz = 0; } else { wux /= ulen; wuy /= ulen; wuz /= ulen; }

  // right = normalize(cross(f, up)); fallback to non-collinear axis when f || up
  let rx = fy * wuz - fz * wuy, ry = fz * wux - fx * wuz, rz = fx * wuy - fy * wux;
  let rlen = Math.hypot(rx, ry, rz);
  if (rlen < 1e-6) {
    const useZ = Math.abs(fz) < 0.9, ax = useZ ? 0 : 1, az = useZ ? 1 : 0;
    rx = fy * az; ry = fz * ax - fx * az; rz = -fy * ax;
    rlen = Math.hypot(rx, ry, rz) || 1;
  }
  rx /= rlen; ry /= rlen; rz /= rlen;

  const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;

  if (basisOut && basisOut.length >= 9) {
    basisOut[0] = rx; basisOut[1] = ry; basisOut[2] = rz;
    basisOut[3] = ux; basisOut[4] = uy; basisOut[5] = uz;
    basisOut[6] = fx; basisOut[7] = fy; basisOut[8] = fz;
  }

  out[0] = rx; out[1] = ux; out[2] = -fx; out[3] = 0;
  out[4] = ry; out[5] = uy; out[6] = -fy; out[7] = 0;
  out[8] = rz; out[9] = uz; out[10] = -fz; out[11] = 0;
  out[12] = -(rx * ex + ry * ey + rz * ez);
  out[13] = -(ux * ex + uy * ey + uz * ez);
  out[14] = fx * ex + fy * ey + fz * ez;
  out[15] = 1;
  return out;
}

/** Column-major 4x4 matrix multiply `out = a * b`. Safe when `out` aliases `a` or `b`. */
export function mat4Mul(out: Float32Array, a: Float32Array, b: Float32Array): Float32Array {
  const a00 = a[0] ?? 0, a01 = a[1] ?? 0, a02 = a[2] ?? 0, a03 = a[3] ?? 0;
  const a10 = a[4] ?? 0, a11 = a[5] ?? 0, a12 = a[6] ?? 0, a13 = a[7] ?? 0;
  const a20 = a[8] ?? 0, a21 = a[9] ?? 0, a22 = a[10] ?? 0, a23 = a[11] ?? 0;
  const a30 = a[12] ?? 0, a31 = a[13] ?? 0, a32 = a[14] ?? 0, a33 = a[15] ?? 0;

  for (let c = 0; c < 4; c++) {
    const c4 = c * 4;
    const b0 = b[c4] ?? 0, b1 = b[c4 + 1] ?? 0, b2 = b[c4 + 2] ?? 0, b3 = b[c4 + 3] ?? 0;
    out[c4] = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
    out[c4 + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
    out[c4 + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
    out[c4 + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
  }
  return out;
}

/** Zero-allocation 4x4 matrix inverse `out = inverse(m)`. Safe when `out === m`. */
export function mat4InvertInto(out: Float32Array, m: Float32Array): Float32Array {
  const a00 = m[0] ?? 0, a01 = m[1] ?? 0, a02 = m[2] ?? 0, a03 = m[3] ?? 0;
  const a10 = m[4] ?? 0, a11 = m[5] ?? 0, a12 = m[6] ?? 0, a13 = m[7] ?? 0;
  const a20 = m[8] ?? 0, a21 = m[9] ?? 0, a22 = m[10] ?? 0, a23 = m[11] ?? 0;
  const a30 = m[12] ?? 0, a31 = m[13] ?? 0, a32 = m[14] ?? 0, a33 = m[15] ?? 0;

  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;

  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) return mat4Identity(out);
  const inv = 1 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * inv; out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * inv;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * inv; out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * inv;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * inv; out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * inv;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * inv; out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * inv;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * inv; out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * inv;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * inv; out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * inv;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * inv; out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * inv;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * inv; out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * inv;
  return out;
}

/** Computes `view`, `proj`, and `viewProj = proj * view` into preallocated Float32Arrays. */
export function computeViewProjInto(
  viewOut: Float32Array, projOut: Float32Array, viewProjOut: Float32Array,
  params: CameraParams, basisOut?: Float32Array,
): Float32Array {
  mat4LookAt(
    viewOut, params.eyeX, params.eyeY, params.eyeZ,
    params.targetX, params.targetY, params.targetZ, basisOut,
  );
  mat4Perspective(projOut, params.fovRad, params.aspect, params.near, params.far);
  return mat4Mul(viewProjOut, projOut, viewOut);
}

/** Zero-allocation view, projection, viewProj, and optional basis computation for any CameraRig. */
export function computeCameraViewProj(
  viewOut: Float32Array, projOut: Float32Array, viewProjOut: Float32Array,
  rig: CameraRig, basisOut?: Float32Array,
): Float32Array {
  switch (rig.kind) {
    case "perspective":
      mat4LookAt(
        viewOut, rig.eyeX, rig.eyeY, rig.eyeZ, rig.targetX, rig.targetY, rig.targetZ,
        basisOut, rig.upX ?? 0, rig.upY ?? 1, rig.upZ ?? 0,
      );
      mat4Perspective(projOut, rig.fovRad, rig.aspect, rig.near, rig.far);
      return mat4Mul(viewProjOut, projOut, viewOut);
    case "ortho2d": {
      const halfH = (rig.orthoHeight * 0.5) / Math.max(rig.zoom ?? 1, 1e-4);
      const halfW = halfH * Math.max(rig.aspect, 0.1);
      const rot = rig.rotationRad ?? 0;
      mat4LookAt(viewOut, rig.centerX, rig.centerY, 0, rig.centerX, rig.centerY, -1, basisOut, -Math.sin(rot), Math.cos(rot), 0);
      mat4Ortho(projOut, -halfW, halfW, -halfH, halfH, rig.near ?? -1000, rig.far ?? 1000);
      return mat4Mul(viewProjOut, projOut, viewOut);
    }
    case "isometric": {
      const dist = Math.max(rig.distance ?? 100, 0.1);
      const yaw = rig.yawRad ?? DEFAULT_ISO_YAW, pitch = rig.pitchRad ?? DEFAULT_ISO_PITCH;
      const cosP = Math.cos(pitch);
      const halfH = (rig.orthoHeight * 0.5) / Math.max(rig.zoom ?? 1, 1e-4);
      const halfW = halfH * Math.max(rig.aspect, 0.1);
      mat4LookAt(
        viewOut, rig.targetX + dist * cosP * Math.sin(yaw), rig.targetY + dist * Math.sin(pitch),
        rig.targetZ + dist * cosP * Math.cos(yaw), rig.targetX, rig.targetY, rig.targetZ, basisOut,
      );
      mat4Ortho(projOut, -halfW, halfW, -halfH, halfH, rig.near ?? 0.1, rig.far ?? Math.max(dist * 4, 500));
      return mat4Mul(viewProjOut, projOut, viewOut);
    }
    case "first_person": {
      const sy = Math.sin(rig.yawRad), cy = Math.cos(rig.yawRad);
      const sp = Math.sin(rig.pitchRad), cp = Math.cos(rig.pitchRad);
      const sr = Math.sin(rig.rollRad ?? 0), cr = Math.cos(rig.rollRad ?? 0);
      mat4LookAt(
        viewOut, rig.eyeX, rig.eyeY, rig.eyeZ,
        rig.eyeX + sy * cp, rig.eyeY + sp, rig.eyeZ + cy * cp, basisOut,
        -sy * sp * cr - cy * sr, cp * cr, -cy * sp * cr + sy * sr,
      );
      mat4Perspective(projOut, rig.fovRad, rig.aspect, rig.near, rig.far);
      return mat4Mul(viewProjOut, projOut, viewOut);
    }
    case "third_person": {
      const sy = Math.sin(rig.yawRad), cy = Math.cos(rig.yawRad);
      const sp = Math.sin(rig.pitchRad), cp = Math.cos(rig.pitchRad);
      const fx = sy * cp, fy = sp, fz = cy * cp;
      const shoulder = rig.shoulderOffsetX ?? 0;
      const lookX = rig.targetX - cy * shoulder, lookY = rig.targetY + (rig.heightOffsetY ?? 0), lookZ = rig.targetZ + sy * shoulder;
      const dist = Math.max(rig.distance, 0.01);
      mat4LookAt(
        viewOut, lookX - fx * dist, lookY - fy * dist, lookZ - fz * dist,
        lookX, lookY, lookZ, basisOut, -sy * sp, cp, -cy * sp,
      );
      mat4Perspective(projOut, rig.fovRad, rig.aspect, rig.near, rig.far);
      return mat4Mul(viewProjOut, projOut, viewOut);
    }
  }
}

/** Unprojects WebGPU NDC `(ndcX, ndcY, 0..1)` into a world-space ray (`originOut`, unit `dirOut`). */
export function screenToWorldRayInto(
  originOut: Float32Array, dirOut: Float32Array,
  ndcX: number, ndcY: number, invViewProj: Float32Array,
): void {
  const bx = (invViewProj[0] ?? 0) * ndcX + (invViewProj[4] ?? 0) * ndcY + (invViewProj[12] ?? 0);
  const by = (invViewProj[1] ?? 0) * ndcX + (invViewProj[5] ?? 0) * ndcY + (invViewProj[13] ?? 0);
  const bz = (invViewProj[2] ?? 0) * ndcX + (invViewProj[6] ?? 0) * ndcY + (invViewProj[14] ?? 0);
  const bw = (invViewProj[3] ?? 0) * ndcX + (invViewProj[7] ?? 0) * ndcY + (invViewProj[15] ?? 0);
  const invWn = Math.abs(bw) > 1e-8 ? 1 / bw : 1;
  const ox = bx * invWn, oy = by * invWn, oz = bz * invWn;

  const fw = bw + (invViewProj[11] ?? 0);
  const invWf = Math.abs(fw) > 1e-8 ? 1 / fw : 1;
  let dx = (bx + (invViewProj[8] ?? 0)) * invWf - ox;
  let dy = (by + (invViewProj[9] ?? 0)) * invWf - oy;
  let dz = (bz + (invViewProj[10] ?? 0)) * invWf - oz;
  const len = Math.hypot(dx, dy, dz) || 1;
  originOut[0] = ox; originOut[1] = oy; originOut[2] = oz;
  dirOut[0] = dx / len; dirOut[1] = dy / len; dirOut[2] = dz / len;
}

/** Converts `core/slab.hull` `Camera[1]` columns into a typed `CameraRig`. */
export function cameraRigFromSlab(cam: SlabCameraView, aspect: number): CameraRig {
  const mode = (cam.mode?.[0] ?? CAMERA_MODE_PERSPECTIVE) | 0;
  const px = cam.pos_x[0] ?? 0, py = cam.pos_y[0] ?? 0, pz = cam.pos_z[0] ?? 0;
  const tx = cam.target_x[0] ?? 0, ty = cam.target_y[0] ?? 0, tz = cam.target_z[0] ?? 0;
  const fovRad = (cam.fov[0] ?? 0) > 1e-4 ? (cam.fov[0] ?? 0.85) : 0.85;
  const orthoHeight = (cam.ortho_height?.[0] ?? 0) > 1e-4 ? (cam.ortho_height?.[0] ?? 20) : 20;
  const zoom = (cam.zoom?.[0] ?? 0) > 1e-4 ? (cam.zoom?.[0] ?? 1) : 1;
  const rawNear = cam.near?.[0], rawFar = cam.far?.[0];
  const perspNear = rawNear !== undefined && rawNear > 0 ? rawNear : 0.1;
  const perspFar = rawFar !== undefined && rawFar > perspNear ? rawFar : 1000;
  const hasPlanes = rawNear !== undefined && rawFar !== undefined && rawFar > rawNear;

  if (mode === CAMERA_MODE_ORTHO2D) {
    return {
      kind: "ortho2d", centerX: px, centerY: py, orthoHeight, aspect, zoom,
      rotationRad: cam.roll?.[0] ?? 0, near: hasPlanes ? rawNear : -1000, far: hasPlanes ? rawFar : 1000,
    };
  }
  if (mode === CAMERA_MODE_ISOMETRIC) {
    const d = Math.hypot(px - tx, py - ty, pz - tz);
    const distance = d > 1e-3 ? d : 100;
    const rawYaw = cam.yaw?.[0] ?? 0;
    const rawPitch = cam.pitch?.[0] ?? 0;
    const anglesUnset =
      cam.yaw === undefined || (Math.abs(rawYaw) < 1e-6 && Math.abs(rawPitch) < 1e-6);
    return {
      kind: "isometric", targetX: tx, targetY: ty, targetZ: tz, orthoHeight, aspect, distance, zoom,
      yawRad: anglesUnset ? DEFAULT_ISO_YAW : rawYaw,
      pitchRad: anglesUnset ? DEFAULT_ISO_PITCH : rawPitch,
      near: hasPlanes ? rawNear : 0.1, far: hasPlanes ? rawFar : Math.max(distance * 4, 500),
    };
  }
  if (mode === CAMERA_MODE_FIRST_PERSON) {
    return {
      kind: "first_person", eyeX: px, eyeY: py, eyeZ: pz,
      yawRad: cam.yaw?.[0] ?? 0, pitchRad: cam.pitch?.[0] ?? 0, rollRad: cam.roll?.[0] ?? 0,
      fovRad, aspect, near: perspNear, far: perspFar,
    };
  }
  if (mode === CAMERA_MODE_THIRD_PERSON) {
    const d = Math.hypot(px - tx, py - ty, pz - tz);
    return {
      kind: "third_person", targetX: tx, targetY: ty, targetZ: tz, distance: d > 1e-3 ? d : 10,
      yawRad: cam.yaw?.[0] ?? 0, pitchRad: cam.pitch?.[0] ?? 0, fovRad, aspect, near: perspNear, far: perspFar,
    };
  }
  const ux = cam.up_x?.[0] ?? 0, uy = cam.up_y?.[0] ?? 0, uz = cam.up_z?.[0] ?? 0;
  const hasUp = Math.hypot(ux, uy, uz) > 1e-6;
  return {
    kind: "perspective", eyeX: px, eyeY: py, eyeZ: pz, targetX: tx, targetY: ty, targetZ: tz,
    upX: hasUp ? ux : 0, upY: hasUp ? uy : 1, upZ: hasUp ? uz : 0, fovRad, aspect, near: perspNear, far: perspFar,
  };
}
