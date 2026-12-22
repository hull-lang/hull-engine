// Zero-allocation WebGPU frustum plane extraction and bounding-sphere visibility tests.

/**
 * Extracts normalized frustum planes from a column-major WebGPU `viewProj` matrix (clip Z in [0, 1]).
 * Writes 6 planes (left, right, bottom, top, near, far) when `out.length >= 24`, or 5 planes
 * (left, right, bottom, top, near) when `out.length >= 20`. A point is inside when `dot(n, p) + d >= 0`.
 */
export function extractFrustumPlanesInto(
  out: Float32Array,
  m: Float32Array,
): Float32Array {
  const planeCount = out.length >= 24 ? 6 : 5;
  for (let p = 0; p < planeCount; p++) {
    let a = 0;
    let b = 0;
    let c = 0;
    let d = 0;
    if (p === 0) {
      // Left: row3 + row0
      a = (m[3] ?? 0) + (m[0] ?? 0);
      b = (m[7] ?? 0) + (m[4] ?? 0);
      c = (m[11] ?? 0) + (m[8] ?? 0);
      d = (m[15] ?? 0) + (m[12] ?? 0);
    } else if (p === 1) {
      // Right: row3 - row0
      a = (m[3] ?? 0) - (m[0] ?? 0);
      b = (m[7] ?? 0) - (m[4] ?? 0);
      c = (m[11] ?? 0) - (m[8] ?? 0);
      d = (m[15] ?? 0) - (m[12] ?? 0);
    } else if (p === 2) {
      // Bottom: row3 + row1
      a = (m[3] ?? 0) + (m[1] ?? 0);
      b = (m[7] ?? 0) + (m[5] ?? 0);
      c = (m[11] ?? 0) + (m[9] ?? 0);
      d = (m[15] ?? 0) + (m[13] ?? 0);
    } else if (p === 3) {
      // Top: row3 - row1
      a = (m[3] ?? 0) - (m[1] ?? 0);
      b = (m[7] ?? 0) - (m[5] ?? 0);
      c = (m[11] ?? 0) - (m[9] ?? 0);
      d = (m[15] ?? 0) - (m[13] ?? 0);
    } else if (p === 4) {
      // Near (WebGPU z >= 0): row2
      a = m[2] ?? 0;
      b = m[6] ?? 0;
      c = m[10] ?? 0;
      d = m[14] ?? 0;
    } else {
      // Far (WebGPU z <= w): row3 - row2
      a = (m[3] ?? 0) - (m[2] ?? 0);
      b = (m[7] ?? 0) - (m[6] ?? 0);
      c = (m[11] ?? 0) - (m[10] ?? 0);
      d = (m[15] ?? 0) - (m[14] ?? 0);
    }

    const invLen = 1 / (Math.hypot(a, b, c) || 1);
    const o = p * 4;
    out[o] = a * invLen;
    out[o + 1] = b * invLen;
    out[o + 2] = c * invLen;
    out[o + 3] = d * invLen;
  }
  return out;
}

/** Returns true if a sphere centered at `(x, y, z)` with `radius` intersects or lies inside `planes`. */
export function isSphereInFrustum(
  planes: Float32Array,
  x: number,
  y: number,
  z: number,
  radius: number,
): boolean {
  const limit = Math.min(planes.length - (planes.length % 4), 24);
  for (let o = 0; o < limit; o += 4) {
    const dist =
      (planes[o] ?? 0) * x +
      (planes[o + 1] ?? 0) * y +
      (planes[o + 2] ?? 0) * z +
      (planes[o + 3] ?? 0);
    if (dist < -radius) return false;
  }
  return true;
}
