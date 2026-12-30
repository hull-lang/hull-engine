// Pure 3D vector, Shepperd quaternion, orthonormal look-at basis, and centripetal Catmull-Rom math.

export type Vec3Tuple = readonly [number, number, number];
export type QuatTuple = readonly [number, number, number, number]; // [x, y, z, w]

export function sub3(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function dot3(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross3(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function len3(a: Vec3Tuple): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function norm3(a: Vec3Tuple, fallback: Vec3Tuple): Vec3Tuple {
  const l = len3(a);
  return l > 1e-8 ? [a[0] / l, a[1] / l, a[2] / l] : fallback;
}

export function reflectGhost3(anchor: Vec3Tuple, neighbor: Vec3Tuple): Vec3Tuple {
  return [2 * anchor[0] - neighbor[0], 2 * anchor[1] - neighbor[1], 2 * anchor[2] - neighbor[2]];
}

export function reflectGhostScalar(anchor: number, neighbor: number): number {
  return 2 * anchor - neighbor;
}

export function basisFromLookAt(
  eye: Vec3Tuple,
  target: Vec3Tuple,
  upHint: Vec3Tuple,
  rollRad: number,
): { readonly right: Vec3Tuple; readonly up: Vec3Tuple; readonly forward: Vec3Tuple; readonly quat: QuatTuple } {
  const forward = norm3(sub3(target, eye), [0, 0, -1]);
  const upRef = norm3(upHint, [0, 1, 0]);
  let right = cross3(forward, upRef);
  if (len3(right) < 1e-5) {
    const alt: Vec3Tuple = Math.abs(forward[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1];
    right = cross3(forward, alt);
  }
  right = norm3(right, [1, 0, 0]);
  let up = norm3(cross3(right, forward), [0, 1, 0]);

  if (Math.abs(rollRad) > 1e-8) {
    const c = Math.cos(rollRad);
    const s = Math.sin(rollRad);
    const r2: Vec3Tuple = [
      right[0] * c + up[0] * s,
      right[1] * c + up[1] * s,
      right[2] * c + up[2] * s,
    ];
    const u2: Vec3Tuple = [
      up[0] * c - right[0] * s,
      up[1] * c - right[1] * s,
      up[2] * c - right[2] * s,
    ];
    right = norm3(r2, right);
    up = norm3(u2, up);
  }

  // Convert orthonormal basis [right, up, -forward] to unit quaternion [x, y, z, w].
  const m00 = right[0], m01 = up[0], m02 = -forward[0];
  const m10 = right[1], m11 = up[1], m12 = -forward[1];
  const m20 = right[2], m21 = up[2], m22 = -forward[2];
  const tr = m00 + m11 + m22;
  let qx: number, qy: number, qz: number, qw: number;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    qw = 0.25 * s; qx = (m21 - m12) / s; qy = (m02 - m20) / s; qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    qw = (m21 - m12) / s; qx = 0.25 * s; qy = (m01 + m10) / s; qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    qw = (m02 - m20) / s; qx = (m01 + m10) / s; qy = 0.25 * s; qz = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    qw = (m10 - m01) / s; qx = (m02 + m20) / s; qy = (m12 + m21) / s; qz = 0.25 * s;
  }
  const ql = Math.hypot(qx, qy, qz, qw) || 1;
  return { right, up, forward, quat: [qx / ql, qy / ql, qz / ql, qw / ql] };
}

export function quatSlerp(a: QuatTuple, b: QuatTuple, t: number): QuatTuple {
  let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  let bx = b[0], by = b[1], bz = b[2], bw = b[3];
  if (dot < 0) {
    dot = -dot;
    bx = -bx; by = -by; bz = -bz; bw = -bw;
  }
  if (dot > 0.9995) {
    const x = a[0] + t * (bx - a[0]);
    const y = a[1] + t * (by - a[1]);
    const z = a[2] + t * (bz - a[2]);
    const w = a[3] + t * (bw - a[3]);
    const l = Math.hypot(x, y, z, w) || 1;
    return [x / l, y / l, z / l, w / l];
  }
  const theta0 = Math.acos(Math.max(-1, Math.min(1, dot)));
  const sin0 = Math.sin(theta0);
  const s0 = Math.sin((1 - t) * theta0) / sin0;
  const s1 = Math.sin(t * theta0) / sin0;
  return [s0 * a[0] + s1 * bx, s0 * a[1] + s1 * by, s0 * a[2] + s1 * bz, s0 * a[3] + s1 * bw];
}

export function basisFromQuat(q: QuatTuple): { readonly right: Vec3Tuple; readonly up: Vec3Tuple; readonly forward: Vec3Tuple } {
  const [x, y, z, w] = q;
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  const right: Vec3Tuple = [1 - 2 * (yy + zz), 2 * (xy + wz), 2 * (xz - wy)];
  const up: Vec3Tuple = [2 * (xy - wz), 1 - 2 * (xx + zz), 2 * (yz + wx)];
  const forward: Vec3Tuple = [-(2 * (xz + wy)), -(2 * (yz - wx)), -(1 - 2 * (xx + yy))];
  return { right, up, forward };
}

/** Computes axis-angle rotation vector (radians) mapping unit quaternion `prev` to `curr` along the shortest arc. */
export function quatRelativeRotationVec(prev: QuatTuple, curr: QuatTuple): Vec3Tuple {
  // qDelta = curr * conj(prev)
  const px = -prev[0], py = -prev[1], pz = -prev[2], pw = prev[3];
  const cx = curr[0], cy = curr[1], cz = curr[2], cw = curr[3];
  let dx = cw * px + cx * pw + cy * pz - cz * py;
  let dy = cw * py - cx * pz + cy * pw + cz * px;
  let dz = cw * pz + cx * py - cy * px + cz * pw;
  let dw = cw * pw - cx * px - cy * py - cz * pz;
  if (dw < 0) {
    dx = -dx; dy = -dy; dz = -dz; dw = -dw;
  }
  const vLen = Math.hypot(dx, dy, dz);
  if (vLen <= 1e-12) return [0, 0, 0];
  const angle = 2 * Math.atan2(vLen, Math.max(0, dw));
  const scale = angle / vLen;
  return [dx * scale, dy * scale, dz * scale];
}

/** Centripetal Catmull-Rom (alpha = 0.5) over 4 3D points at local u in [0, 1] — eliminates cusps & overshoot. */
export function centripetalCatmullRom3(
  p0: Vec3Tuple,
  p1: Vec3Tuple,
  p2: Vec3Tuple,
  p3: Vec3Tuple,
  u: number,
): Vec3Tuple {
  const eps = 1e-4;
  const d01 = Math.pow(Math.max(len3(sub3(p1, p0)), eps), 0.5);
  const d12 = Math.pow(Math.max(len3(sub3(p2, p1)), eps), 0.5);
  const d23 = Math.pow(Math.max(len3(sub3(p3, p2)), eps), 0.5);
  const t0 = 0;
  const t1 = t0 + d01;
  const t2 = t1 + d12;
  const t3 = t2 + d23;
  const t = t1 + Math.max(0, Math.min(1, u)) * (t2 - t1);

  const lerp3 = (a: Vec3Tuple, b: Vec3Tuple, ta: number, tb: number): Vec3Tuple => {
    const denom = tb - ta;
    const w = Math.abs(denom) > 1e-8 ? (t - ta) / denom : 0;
    return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w];
  };
  const a1 = lerp3(p0, p1, t0, t1);
  const a2 = lerp3(p1, p2, t1, t2);
  const a3 = lerp3(p2, p3, t2, t3);
  const b1 = lerp3(a1, a2, t0, t2);
  const b2 = lerp3(a2, a3, t1, t3);
  return lerp3(b1, b2, t1, t2);
}

/** Smooth C1 scalar cubic Hermite interpolation (Catmull-Rom tangents). */
export function catmullRomScalar(v0: number, v1: number, v2: number, v3: number, u: number): number {
  const t = Math.max(0, Math.min(1, u));
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * v1 +
      (-v0 + v2) * t +
      (2 * v0 - 5 * v1 + 4 * v2 - v3) * t2 +
      (-v0 + 3 * v1 - 3 * v2 + v3) * t3)
  );
}

function evalCubicPoly(c0: number, c1: number, c2: number, c3: number, u: number): number {
  return c0 + u * (c1 + u * (c2 + u * c3));
}

function bisectCubicRoot(c0: number, c1: number, c2: number, c3: number, lo: number, hi: number): number {
  let a = lo, b = hi;
  let fa = evalCubicPoly(c0, c1, c2, c3, a);
  if (fa === 0) return a;
  for (let i = 0; i < 56; i += 1) {
    const mid = 0.5 * (a + b);
    const fm = evalCubicPoly(c0, c1, c2, c3, mid);
    if (fm === 0) return mid;
    if ((fa < 0 && fm < 0) || (fa > 0 && fm > 0)) {
      a = mid;
      fa = fm;
    } else {
      b = mid;
    }
  }
  return 0.5 * (a + b);
}

/**
 * Exact analytical integral of `max(0, catmullRomScalar(v0, v1, v2, v3, u))` over `u in [uStart, uEnd]`.
 * Splits at critical points and exact real roots so positive/negative regions never overlap.
 */
export function integrateNonNegativeCatmullRom(
  v0: number,
  v1: number,
  v2: number,
  v3: number,
  uStart: number,
  uEnd: number,
): number {
  if (uEnd <= uStart) return 0;
  const c0 = v1;
  const c1 = 0.5 * (-v0 + v2);
  const c2 = 0.5 * (2 * v0 - 5 * v1 + 4 * v2 - v3);
  const c3 = 0.5 * (-v0 + 3 * v1 - 3 * v2 + v3);

  const breaks: number[] = [uStart, uEnd];
  const qa = 3 * c3, qb = 2 * c2, qc = c1;
  if (Math.abs(qa) > 1e-14) {
    const disc = qb * qb - 4 * qa * qc;
    if (disc >= 0) {
      const s = Math.sqrt(disc);
      const r1 = (-qb - s) / (2 * qa);
      const r2 = (-qb + s) / (2 * qa);
      if (r1 > uStart && r1 < uEnd) breaks.push(r1);
      if (r2 > uStart && r2 < uEnd) breaks.push(r2);
    }
  } else if (Math.abs(qb) > 1e-14) {
    const r = -qc / qb;
    if (r > uStart && r < uEnd) breaks.push(r);
  }
  breaks.sort((x, y) => x - y);

  const antideriv = (u: number): number => u * (c0 + u * (0.5 * c1 + u * (c2 / 3 + u * (0.25 * c3))));
  const integrateSignConstant = (a: number, b: number): number => {
    if (b <= a) return 0;
    const midVal = evalCubicPoly(c0, c1, c2, c3, 0.5 * (a + b));
    return midVal > 0 ? Math.max(0, antideriv(b) - antideriv(a)) : 0;
  };

  let area = 0;
  for (let i = 0; i < breaks.length - 1; i += 1) {
    const a = breaks[i] ?? uStart;
    const b = breaks[i + 1] ?? uEnd;
    if (b <= a) continue;
    const fa = evalCubicPoly(c0, c1, c2, c3, a);
    const fb = evalCubicPoly(c0, c1, c2, c3, b);
    if ((fa > 0 && fb < 0) || (fa < 0 && fb > 0)) {
      const root = bisectCubicRoot(c0, c1, c2, c3, a, b);
      area += integrateSignConstant(a, root) + integrateSignConstant(root, b);
    } else {
      area += integrateSignConstant(a, b);
    }
  }
  return area;
}
