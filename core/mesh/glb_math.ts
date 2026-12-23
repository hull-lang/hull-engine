// Pure zero-dependency column-major 4x4 matrix, 3x3 normal matrix, and quaternion math
// shared by glTF 2.0 scene hierarchy traversal and skeletal pose evaluation.

export interface DecomposedTrs {
  readonly translation: readonly [number, number, number];
  readonly rotation: readonly [number, number, number, number];
  readonly scale: readonly [number, number, number];
}

export function mat4IdentityInto(out: Float32Array, off: number): void {
  out[off] = 1; out[off + 1] = 0; out[off + 2] = 0; out[off + 3] = 0;
  out[off + 4] = 0; out[off + 5] = 1; out[off + 6] = 0; out[off + 7] = 0;
  out[off + 8] = 0; out[off + 9] = 0; out[off + 10] = 1; out[off + 11] = 0;
  out[off + 12] = 0; out[off + 13] = 0; out[off + 14] = 0; out[off + 15] = 1;
}

/** Computes column-major `out = a * b`; safe when `out` aliases `a` or `b`. */
export function mat4MultiplyInto(
  out: Float32Array,
  outOff: number,
  a: Float32Array,
  aOff: number,
  b: Float32Array,
  bOff: number,
): void {
  const a00 = a[aOff] ?? 0, a10 = a[aOff + 1] ?? 0, a20 = a[aOff + 2] ?? 0, a30 = a[aOff + 3] ?? 0;
  const a01 = a[aOff + 4] ?? 0, a11 = a[aOff + 5] ?? 0, a21 = a[aOff + 6] ?? 0, a31 = a[aOff + 7] ?? 0;
  const a02 = a[aOff + 8] ?? 0, a12 = a[aOff + 9] ?? 0, a22 = a[aOff + 10] ?? 0, a32 = a[aOff + 11] ?? 0;
  const a03 = a[aOff + 12] ?? 0, a13 = a[aOff + 13] ?? 0, a23 = a[aOff + 14] ?? 0, a33 = a[aOff + 15] ?? 0;

  for (let col = 0; col < 4; col++) {
    const bo = bOff + col * 4;
    const b0 = b[bo] ?? 0, b1 = b[bo + 1] ?? 0, b2 = b[bo + 2] ?? 0, b3 = b[bo + 3] ?? 0;
    const oo = outOff + col * 4;
    out[oo] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
    out[oo + 1] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
    out[oo + 2] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
    out[oo + 3] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;
  }
}

export function quatNormalizeInto(
  out: Float32Array,
  off: number,
  x: number,
  y: number,
  z: number,
  w: number,
): void {
  const len = Math.hypot(x, y, z, w);
  if (len <= 1e-12 || !Number.isFinite(len)) {
    out[off] = 0; out[off + 1] = 0; out[off + 2] = 0; out[off + 3] = 1;
    return;
  }
  const inv = 1 / len;
  out[off] = x * inv;
  out[off + 1] = y * inv;
  out[off + 2] = z * inv;
  out[off + 3] = w * inv;
}

export function quatSlerpInto(
  out: Float32Array,
  off: number,
  ax: number, ay: number, az: number, aw: number,
  bx: number, by: number, bz: number, bw: number,
  t: number,
): void {
  let dot = ax * bx + ay * by + az * bz + aw * bw;
  let tx = bx, ty = by, tz = bz, tw = bw;
  if (dot < 0) {
    dot = -dot;
    tx = -bx; ty = -by; tz = -bz; tw = -bw;
  }
  if (dot > 0.9995) {
    quatNormalizeInto(
      out, off,
      ax + (tx - ax) * t,
      ay + (ty - ay) * t,
      az + (tz - az) * t,
      aw + (tw - aw) * t,
    );
    return;
  }
  const theta0 = Math.acos(Math.min(1, Math.max(-1, dot)));
  const sin0 = Math.sin(theta0);
  const theta = theta0 * t;
  const s0 = Math.cos(theta) - (dot * Math.sin(theta)) / sin0;
  const s1 = Math.sin(theta) / sin0;
  quatNormalizeInto(
    out, off,
    ax * s0 + tx * s1,
    ay * s0 + ty * s1,
    az * s0 + tz * s1,
    aw * s0 + tw * s1,
  );
}

/** Composes column-major `T * R * S` matrix into `out[off .. off + 16)`. */
export function mat4FromTrsInto(
  out: Float32Array,
  off: number,
  tx: number, ty: number, tz: number,
  qx: number, qy: number, qz: number, qw: number,
  sx: number, sy: number, sz: number,
): void {
  const qLen = Math.hypot(qx, qy, qz, qw);
  let x = 0, y = 0, z = 0, w = 1;
  if (qLen > 1e-12 && Number.isFinite(qLen)) {
    const inv = 1 / qLen;
    x = qx * inv; y = qy * inv; z = qz * inv; w = qw * inv;
  }
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;

  out[off] = (1 - (yy + zz)) * sx;
  out[off + 1] = (xy + wz) * sx;
  out[off + 2] = (xz - wy) * sx;
  out[off + 3] = 0;

  out[off + 4] = (xy - wz) * sy;
  out[off + 5] = (1 - (xx + zz)) * sy;
  out[off + 6] = (yz + wx) * sy;
  out[off + 7] = 0;

  out[off + 8] = (xz + wy) * sz;
  out[off + 9] = (yz - wx) * sz;
  out[off + 10] = (1 - (xx + yy)) * sz;
  out[off + 11] = 0;

  out[off + 12] = tx;
  out[off + 13] = ty;
  out[off + 14] = tz;
  out[off + 15] = 1;
}

export function mat4Determinant3x3(m: Float32Array, off: number): number {
  const m00 = m[off] ?? 0, m10 = m[off + 1] ?? 0, m20 = m[off + 2] ?? 0;
  const m01 = m[off + 4] ?? 0, m11 = m[off + 5] ?? 0, m21 = m[off + 6] ?? 0;
  const m02 = m[off + 8] ?? 0, m12 = m[off + 9] ?? 0, m22 = m[off + 10] ?? 0;
  return (
    m00 * (m11 * m22 - m12 * m21) -
    m01 * (m10 * m22 - m12 * m20) +
    m02 * (m10 * m21 - m11 * m20)
  );
}

/** Writes inverse-transpose of upper-left 3x3 (column-major 9 floats) for normal transformation. */
export function mat3NormalFromMat4Into(out9: Float32Array, m: Float32Array, off: number): void {
  const m00 = m[off] ?? 0, m10 = m[off + 1] ?? 0, m20 = m[off + 2] ?? 0;
  const m01 = m[off + 4] ?? 0, m11 = m[off + 5] ?? 0, m21 = m[off + 6] ?? 0;
  const m02 = m[off + 8] ?? 0, m12 = m[off + 9] ?? 0, m22 = m[off + 10] ?? 0;

  const c00 = m11 * m22 - m12 * m21;
  const c10 = m02 * m21 - m01 * m22;
  const c20 = m01 * m12 - m02 * m11;
  const c01 = m12 * m20 - m10 * m22;
  const c11 = m00 * m22 - m02 * m20;
  const c21 = m02 * m10 - m00 * m12;
  const c02 = m10 * m21 - m11 * m20;
  const c12 = m01 * m20 - m00 * m21;
  const c22 = m00 * m11 - m01 * m10;

  const det = m00 * c00 + m01 * c01 + m02 * c02;
  const cmax = Math.max(
    Math.abs(c00), Math.abs(c10), Math.abs(c20),
    Math.abs(c01), Math.abs(c11), Math.abs(c21),
    Math.abs(c02), Math.abs(c12), Math.abs(c22),
  );
  if (cmax === 0 || !Number.isFinite(cmax) || !Number.isFinite(det)) {
    out9[0] = m00; out9[1] = m10; out9[2] = m20;
    out9[3] = m01; out9[4] = m11; out9[5] = m21;
    out9[6] = m02; out9[7] = m12; out9[8] = m22;
    return;
  }
  // Scale-invariant signed cofactor matrix: proportional to (M^-1)^T across all scales.
  const inv = (det < 0 ? -1 : 1) / cmax;
  out9[0] = c00 * inv; out9[1] = c10 * inv; out9[2] = c20 * inv;
  out9[3] = c01 * inv; out9[4] = c11 * inv; out9[5] = c21 * inv;
  out9[6] = c02 * inv; out9[7] = c12 * inv; out9[8] = c22 * inv;
}

function cross3(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
): [number, number, number] {
  return [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
}

function norm3(x: number, y: number, z: number, fx: number, fy: number, fz: number): [number, number, number] {
  const m = Math.max(Math.abs(x), Math.abs(y), Math.abs(z));
  if (m === 0) return [fx, fy, fz];
  const sx = x / m, sy = y / m, sz = z / m;
  const inv = 1 / Math.hypot(sx, sy, sz);
  return [sx * inv, sy * inv, sz * inv];
}

function orthonormalBasisFromOneAxis(u: readonly [number, number, number]): [number, number, number] {
  const ux = u[0], uy = u[1], uz = u[2];
  const ax = Math.abs(ux) < 0.9 ? 1 : 0;
  const ay = Math.abs(ux) < 0.9 ? 0 : 1;
  const c = cross3(ux, uy, uz, ax, ay, 0);
  return norm3(c[0], c[1], c[2], 0, 1, 0);
}

/** Decomposes a column-major affine 4x4 matrix into TRS, handling flat/degenerate zero-scale axes cleanly. */
export function mat4DecomposeTrs(m: Float32Array, off: number): DecomposedTrs {
  const tx = m[off + 12] ?? 0;
  const ty = m[off + 13] ?? 0;
  const tz = m[off + 14] ?? 0;

  let sx = Math.hypot(m[off] ?? 0, m[off + 1] ?? 0, m[off + 2] ?? 0);
  const sy = Math.hypot(m[off + 4] ?? 0, m[off + 5] ?? 0, m[off + 6] ?? 0);
  const sz = Math.hypot(m[off + 8] ?? 0, m[off + 9] ?? 0, m[off + 10] ?? 0);
  if (mat4Determinant3x3(m, off) < 0) sx = -sx;

  const hasX = Math.abs(sx) > 1e-12;
  const hasY = sy > 1e-12;
  const hasZ = sz > 1e-12;
  let c0: [number, number, number] = hasX ? [(m[off] ?? 0) / sx, (m[off + 1] ?? 0) / sx, (m[off + 2] ?? 0) / sx] : [1, 0, 0];
  let c1: [number, number, number] = hasY ? [(m[off + 4] ?? 0) / sy, (m[off + 5] ?? 0) / sy, (m[off + 6] ?? 0) / sy] : [0, 1, 0];
  let c2: [number, number, number] = hasZ ? [(m[off + 8] ?? 0) / sz, (m[off + 9] ?? 0) / sz, (m[off + 10] ?? 0) / sz] : [0, 0, 1];

  const nzCount = (hasX ? 1 : 0) + (hasY ? 1 : 0) + (hasZ ? 1 : 0);
  if (nzCount === 2) {
    if (!hasX) {
      const xRaw = cross3(c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]);
      c0 = norm3(xRaw[0], xRaw[1], xRaw[2], ...orthonormalBasisFromOneAxis(c1));
      const zRaw = cross3(c0[0], c0[1], c0[2], c1[0], c1[1], c1[2]);
      c2 = norm3(zRaw[0], zRaw[1], zRaw[2], 0, 0, 1);
    } else if (!hasY) {
      const yRaw = cross3(c2[0], c2[1], c2[2], c0[0], c0[1], c0[2]);
      c1 = norm3(yRaw[0], yRaw[1], yRaw[2], ...orthonormalBasisFromOneAxis(c0));
      const zRaw = cross3(c0[0], c0[1], c0[2], c1[0], c1[1], c1[2]);
      c2 = norm3(zRaw[0], zRaw[1], zRaw[2], 0, 0, 1);
    } else {
      const zRaw = cross3(c0[0], c0[1], c0[2], c1[0], c1[1], c1[2]);
      c2 = norm3(zRaw[0], zRaw[1], zRaw[2], ...orthonormalBasisFromOneAxis(c0));
      const yRaw = cross3(c2[0], c2[1], c2[2], c0[0], c0[1], c0[2]);
      c1 = norm3(yRaw[0], yRaw[1], yRaw[2], 0, 1, 0);
    }
  } else if (nzCount === 1) {
    if (hasX) {
      c1 = orthonormalBasisFromOneAxis(c0);
      const zRaw = cross3(c0[0], c0[1], c0[2], c1[0], c1[1], c1[2]);
      c2 = norm3(zRaw[0], zRaw[1], zRaw[2], 0, 0, 1);
    } else if (hasY) {
      c2 = orthonormalBasisFromOneAxis(c1);
      const xRaw = cross3(c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]);
      c0 = norm3(xRaw[0], xRaw[1], xRaw[2], 1, 0, 0);
    } else {
      c0 = orthonormalBasisFromOneAxis(c2);
      const yRaw = cross3(c2[0], c2[1], c2[2], c0[0], c0[1], c0[2]);
      c1 = norm3(yRaw[0], yRaw[1], yRaw[2], 0, 1, 0);
    }
  } else if (nzCount === 0) {
    return { translation: [tx, ty, tz], rotation: [0, 0, 0, 1], scale: [0, 0, 0] };
  }

  const r00 = c0[0], r10 = c0[1], r20 = c0[2];
  const r01 = c1[0], r11 = c1[1], r21 = c1[2];
  const r02 = c2[0], r12 = c2[1], r22 = c2[2];

  const trace = r00 + r11 + r22;
  let qx = 0, qy = 0, qz = 0, qw = 1;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1);
    qw = 0.25 / s;
    qx = (r21 - r12) * s;
    qy = (r02 - r20) * s;
    qz = (r10 - r01) * s;
  } else if (r00 > r11 && r00 > r22) {
    const s = 2 * Math.sqrt(1 + r00 - r11 - r22);
    qw = (r21 - r12) / s;
    qx = 0.25 * s;
    qy = (r01 + r10) / s;
    qz = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = 2 * Math.sqrt(1 + r11 - r00 - r22);
    qw = (r02 - r20) / s;
    qx = (r01 + r10) / s;
    qy = 0.25 * s;
    qz = (r12 + r21) / s;
  } else {
    const s = 2 * Math.sqrt(1 + r22 - r00 - r11);
    qw = (r10 - r01) / s;
    qx = (r02 + r20) / s;
    qy = (r12 + r21) / s;
    qz = 0.25 * s;
  }
  const len = Math.hypot(qx, qy, qz, qw);
  const inv = len > 1e-12 ? 1 / len : 1;
  return {
    translation: [tx, ty, tz],
    rotation: [qx * inv, qy * inv, qz * inv, qw * inv],
    scale: [sx, sy, sz],
  };
}
