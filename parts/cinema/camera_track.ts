// Zero-dependency centripetal Catmull-Rom cinematic camera tracks, quaternion orientation,
// physical thin-lens optical parameters, smooth time remapping, and pixel-acceleration continuity verification.

import { computeCameraViewProj, type CameraRig } from "../../core/render/camera.ts";

export type Vec3Tuple = readonly [number, number, number];
export type QuatTuple = readonly [number, number, number, number]; // [x, y, z, w]

export interface CameraKeyframe {
  /** Keyframe wall-clock timestamp in seconds (strictly non-decreasing; equal timestamps allowed on a hard cut). */
  readonly timeSec: number;
  readonly position: Vec3Tuple;
  readonly target: Vec3Tuple;
  /** Optional explicit world up hint for overhead/nadir shots (default `[0, 1, 0]`). */
  readonly up?: Vec3Tuple;
  /** Camera roll around forward sightline in radians (default `0`). */
  readonly rollRad?: number;
  /** Physical focal length in millimeters (default `50`). */
  readonly focalMm?: number;
  /** Focus plane distance in scene meters (default distance from position to target). */
  readonly focusDist?: number;
  /** Physical aperture f-number (default `2.8`). */
  readonly fStop?: number;
  /** Simulation time multiplier (default `1.0`; e.g. `0.03125` for 1/32x slow motion). */
  readonly timeScale?: number;
  /** Starts a new shot at this keyframe (breaks spline tangents & continuity checks cleanly). */
  readonly cut?: boolean;
}

export interface EvaluatedCameraFrame {
  readonly timeSec: number;
  readonly shotIndex: number;
  readonly position: Vec3Tuple;
  readonly target: Vec3Tuple;
  readonly forward: Vec3Tuple;
  readonly right: Vec3Tuple;
  readonly up: Vec3Tuple;
  readonly orientation: QuatTuple;
  readonly focalMm: number;
  readonly sensorHeightMm: number;
  readonly fovRad: number;
  readonly focusDist: number;
  readonly fStop: number;
  readonly apertureRadiusM: number;
  readonly timeScale: number;
  readonly rig: CameraRig;
}

export interface CameraTrackOptions {
  /** Sensor height in mm (default `15.0` for 36x15 mm 2.40:1 cinema frame, or `24.0` for full-frame 3:2). */
  readonly sensorHeightMm?: number;
  readonly near?: number;
  readonly far?: number;
}

export interface CameraContinuityOptions {
  readonly fps: number;
  readonly width: number;
  readonly height: number;
  readonly sensorHeightMm?: number;
  /** Maximum allowed lens-projected angular acceleration per frame^2 in pixels (default `1.5`). */
  readonly maxAccelPxPerFrameSq?: number;
  /** Maximum allowed single-frame angular step outside declared cuts in degrees (default `4.0`). */
  readonly maxStepDeg?: number;
}

export interface CameraContinuityIssue {
  readonly frame: number;
  readonly timeSec: number;
  readonly kind: "step_deg" | "accel_px";
  readonly value: number;
  readonly limit: number;
}

export interface CameraContinuityReport {
  readonly ok: boolean;
  readonly framesChecked: number;
  readonly cutFrames: readonly number[];
  readonly maxStepDeg: number;
  readonly maxAccelPxPerFrameSq: number;
  readonly issues: readonly CameraContinuityIssue[];
}

interface ShotSegment {
  readonly shotIndex: number;
  readonly startSec: number;
  readonly endSec: number;
  readonly keys: readonly CameraKeyframe[];
}

function sub3(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function dot3(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross3(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function len3(a: Vec3Tuple): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function norm3(a: Vec3Tuple, fallback: Vec3Tuple): Vec3Tuple {
  const l = len3(a);
  return l > 1e-8 ? [a[0] / l, a[1] / l, a[2] / l] : fallback;
}

function basisFromLookAt(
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
    qw = 0.25 * s;
    qx = (m21 - m12) / s;
    qy = (m02 - m20) / s;
    qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  const ql = Math.hypot(qx, qy, qz, qw) || 1;
  return { right, up, forward, quat: [qx / ql, qy / ql, qz / ql, qw / ql] };
}

function quatSlerp(a: QuatTuple, b: QuatTuple, t: number): QuatTuple {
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

function basisFromQuat(q: QuatTuple): { readonly right: Vec3Tuple; readonly up: Vec3Tuple; readonly forward: Vec3Tuple } {
  const [x, y, z, w] = q;
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  const right: Vec3Tuple = [1 - 2 * (yy + zz), 2 * (xy + wz), 2 * (xz - wy)];
  const up: Vec3Tuple = [2 * (xy - wz), 1 - 2 * (xx + zz), 2 * (yz + wx)];
  const forward: Vec3Tuple = [-(2 * (xz + wy)), -(2 * (yz - wx)), -(1 - 2 * (xx + yy))];
  return { right, up, forward };
}

/** Centripetal Catmull-Rom (alpha = 0.5) over 4 3D points at local u in [0, 1] — eliminates cusps & overshoot. */
function centripetalCatmullRom3(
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

/** Smooth C1 scalar cubic Hermite interpolation (Catmull-Rom tangents) clamped to avoid negative optical values. */
function catmullRomScalar(v0: number, v1: number, v2: number, v3: number, u: number): number {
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

/** Splits a validated keyframe list into independent continuous shots broken at `cut: true`. */
function partitionShots(keys: readonly CameraKeyframe[]): readonly ShotSegment[] {
  if (keys.length === 0) {
    throw new Error("CameraTrack requires at least 1 keyframe");
  }
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i];
    if (!k || !Number.isFinite(k.timeSec)) {
      throw new RangeError(`CameraTrack keyframe[${i}] has non-finite timeSec`);
    }
    if (i > 0) {
      const prev = keys[i - 1];
      if (prev && k.timeSec < prev.timeSec) {
        throw new RangeError(
          `CameraTrack keyframes must be non-decreasing in timeSec (key[${i}]=${k.timeSec} < key[${i - 1}]=${prev.timeSec})`,
        );
      }
      if (prev && k.timeSec === prev.timeSec && !k.cut) {
        throw new RangeError(
          `CameraTrack duplicate timestamp ${k.timeSec}s at key[${i}] requires cut: true`,
        );
      }
    }
  }

  const shots: ShotSegment[] = [];
  let cur: CameraKeyframe[] = [];
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i];
    if (!k) continue;
    if (i > 0 && k.cut) {
      const first = cur[0];
      const last = cur[cur.length - 1];
      if (first && last) {
        shots.push({ shotIndex: shots.length, startSec: first.timeSec, endSec: last.timeSec, keys: cur });
      }
      cur = [k];
    } else {
      cur.push(k);
    }
  }
  const first = cur[0];
  const last = cur[cur.length - 1];
  if (first && last) {
    shots.push({ shotIndex: shots.length, startSec: first.timeSec, endSec: last.timeSec, keys: cur });
  }
  return shots;
}

/** Evaluates a keyframed camera track at wall-clock `timeSec` with centripetal Catmull-Rom + quaternion roll/orientation. */
export function evaluateCameraTrack(
  keys: readonly CameraKeyframe[],
  timeSec: number,
  aspect: number,
  opts: CameraTrackOptions = {},
): EvaluatedCameraFrame {
  if (!Number.isFinite(timeSec)) throw new RangeError(`Invalid timeSec: ${timeSec}`);
  if (!Number.isFinite(aspect) || aspect <= 0) throw new RangeError(`Invalid aspect: ${aspect}`);
  const sensorHeightMm = Math.max(1, opts.sensorHeightMm ?? 15.0);
  const near = opts.near ?? 0.002;
  const far = opts.far ?? 100.0;
  const shots = partitionShots(keys);

  // Locate active shot: at exact cut boundary `t === shot.startSec`, select the new shot.
  let active = shots[0];
  for (let i = 0; i < shots.length; i += 1) {
    const s = shots[i];
    if (s && timeSec >= s.startSec) {
      active = s;
    }
  }
  if (!active) throw new Error("CameraTrack has no active shot");
  const sk = active.keys;

  const evalSingleKey = (k: CameraKeyframe): EvaluatedCameraFrame => {
    const focalMm = Math.max(1, k.focalMm ?? 50);
    const fStop = Math.max(0.5, k.fStop ?? 2.8);
    const focusDist = Math.max(0.0005, k.focusDist ?? len3(sub3(k.target, k.position)));
    const fovRad = 2 * Math.atan((sensorHeightMm * 0.5) / focalMm);
    const b = basisFromLookAt(k.position, k.target, k.up ?? [0, 1, 0], k.rollRad ?? 0);
    return {
      timeSec,
      shotIndex: active.shotIndex,
      position: k.position,
      target: k.target,
      forward: b.forward,
      right: b.right,
      up: b.up,
      orientation: b.quat,
      focalMm,
      sensorHeightMm,
      fovRad,
      focusDist,
      fStop,
      apertureRadiusM: (focalMm * 0.001) / (2 * fStop),
      timeScale: Math.max(0, k.timeScale ?? 1),
      rig: {
        kind: "perspective",
        eyeX: k.position[0],
        eyeY: k.position[1],
        eyeZ: k.position[2],
        targetX: k.target[0],
        targetY: k.target[1],
        targetZ: k.target[2],
        upX: b.up[0],
        upY: b.up[1],
        upZ: b.up[2],
        fovRad,
        aspect,
        near,
        far,
      },
    };
  };

  const firstKey = sk[0];
  const lastKey = sk[sk.length - 1];
  if (!firstKey || !lastKey) throw new Error("Empty camera shot");
  if (sk.length === 1 || timeSec <= firstKey.timeSec) return evalSingleKey(firstKey);
  if (timeSec >= lastKey.timeSec) return evalSingleKey(lastKey);

  let seg = 0;
  for (let i = 0; i < sk.length - 1; i += 1) {
    const a = sk[i];
    const b = sk[i + 1];
    if (a && b && timeSec >= a.timeSec && timeSec <= b.timeSec) {
      seg = i;
      break;
    }
  }

  const k1 = sk[seg] ?? firstKey;
  const k2 = sk[seg + 1] ?? lastKey;
  const k0 = sk[Math.max(0, seg - 1)] ?? k1;
  const k3 = sk[Math.min(sk.length - 1, seg + 2)] ?? k2;
  const span = Math.max(k2.timeSec - k1.timeSec, 1e-6);
  const u = Math.max(0, Math.min(1, (timeSec - k1.timeSec) / span));

  const position = centripetalCatmullRom3(k0.position, k1.position, k2.position, k3.position, u);
  const target = centripetalCatmullRom3(k0.target, k1.target, k2.target, k3.target, u);

  // Smoothly interpolate roll & up orientation via quaternion slerp between endpoint up frames,
  // then align forward cleanly onto the spline target so tracking stays locked with zero gimbal flips.
  const b1 = basisFromLookAt(k1.position, k1.target, k1.up ?? [0, 1, 0], k1.rollRad ?? 0);
  const b2 = basisFromLookAt(k2.position, k2.target, k2.up ?? [0, 1, 0], k2.rollRad ?? 0);
  const slerpedUp = basisFromQuat(quatSlerp(b1.quat, b2.quat, u)).up;
  const finalBasis = basisFromLookAt(position, target, slerpedUp, 0);

  const focalMm = Math.max(1, catmullRomScalar(k0.focalMm ?? 50, k1.focalMm ?? 50, k2.focalMm ?? 50, k3.focalMm ?? 50, u));
  const fStop = Math.max(0.5, catmullRomScalar(k0.fStop ?? 2.8, k1.fStop ?? 2.8, k2.fStop ?? 2.8, k3.fStop ?? 2.8, u));
  const fd0 = k0.focusDist ?? len3(sub3(k0.target, k0.position));
  const fd1 = k1.focusDist ?? len3(sub3(k1.target, k1.position));
  const fd2 = k2.focusDist ?? len3(sub3(k2.target, k2.position));
  const fd3 = k3.focusDist ?? len3(sub3(k3.target, k3.position));
  const focusDist = Math.max(0.0005, catmullRomScalar(fd0, fd1, fd2, fd3, u));
  const timeScale = Math.max(
    0,
    catmullRomScalar(k0.timeScale ?? 1, k1.timeScale ?? 1, k2.timeScale ?? 1, k3.timeScale ?? 1, u),
  );
  const fovRad = 2 * Math.atan((sensorHeightMm * 0.5) / focalMm);

  return {
    timeSec,
    shotIndex: active.shotIndex,
    position,
    target,
    forward: finalBasis.forward,
    right: finalBasis.right,
    up: finalBasis.up,
    orientation: finalBasis.quat,
    focalMm,
    sensorHeightMm,
    fovRad,
    focusDist,
    fStop,
    apertureRadiusM: (focalMm * 0.001) / (2 * fStop),
    timeScale,
    rig: {
      kind: "perspective",
      eyeX: position[0],
      eyeY: position[1],
      eyeZ: position[2],
      targetX: target[0],
      targetY: target[1],
      targetZ: target[2],
      upX: finalBasis.up[0],
      upY: finalBasis.up[1],
      upZ: finalBasis.up[2],
      fovRad,
      aspect,
      near,
      far,
    },
  };
}

/**
 * Integrates simulation time across the track's smooth `timeScale` curve from `0` to `wallTimeSec`
 * using composite Simpson quadrature so speed ramps (e.g. 1x -> 1/32x -> 1x) are strictly monotonic and exact.
 */
export function integrateTrackSimTime(
  keys: readonly CameraKeyframe[],
  wallTimeSec: number,
  substepsPerSec = 120,
): number {
  if (!Number.isFinite(wallTimeSec) || wallTimeSec <= 0) return 0;
  const steps = Math.max(2, Math.ceil(wallTimeSec * substepsPerSec) * 2);
  const h = wallTimeSec / steps;
  const evalTs = (t: number): number => evaluateCameraTrack(keys, t, 1.0).timeScale;
  let sum = evalTs(0) + evalTs(wallTimeSec);
  for (let i = 1; i < steps; i += 1) {
    sum += (i % 2 === 0 ? 2 : 4) * evalTs(i * h);
  }
  return (sum * h) / 3;
}

/**
 * Verifies camera smoothness across every output frame of a keyframed track, checking projected
 * lens angular step and second-difference pixel acceleration (skipping declared `cut: true` transitions).
 */
export function verifyCameraTrackContinuity(
  keys: readonly CameraKeyframe[],
  opts: CameraContinuityOptions,
): CameraContinuityReport {
  const { fps, width, height } = opts;
  if (!Number.isFinite(fps) || fps <= 0) throw new RangeError(`Invalid fps: ${fps}`);
  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new RangeError(`Invalid dimensions: ${width}x${height}`);
  }
  const maxStepLimit = opts.maxStepDeg ?? 4.0;
  const maxAccelLimit = opts.maxAccelPxPerFrameSq ?? 1.5;
  const shots = partitionShots(keys);
  const lastShot = shots[shots.length - 1];
  const endSec = lastShot?.endSec ?? 0;
  const totalFrames = Math.max(1, Math.round(endSec * fps));
  const aspect = width / height;
  const view = new Float32Array(16);
  const proj = new Float32Array(16);
  const vp = new Float32Array(16);

  const cutFrames: number[] = [];
  const issues: CameraContinuityIssue[] = [];
  let maxStepDeg = 0;
  let maxAccelPx = 0;

  let prev: EvaluatedCameraFrame | null = null;
  let prior: EvaluatedCameraFrame | null = null;

  for (let f = 0; f < totalFrames; f += 1) {
    const t = f / fps;
    const cur = evaluateCameraTrack(keys, t, aspect, {
      ...(opts.sensorHeightMm !== undefined ? { sensorHeightMm: opts.sensorHeightMm } : {}),
    });
    // Ensure matrix construction succeeds cleanly on every frame (no NaNs/singular views).
    computeCameraViewProj(view, proj, vp, cur.rig);
    if (prev && cur.shotIndex !== prev.shotIndex) {
      cutFrames.push(f);
      prior = null;
      prev = cur;
      continue;
    }

    if (prev) {
      const fDeg = (Math.acos(Math.max(-1, Math.min(1, dot3(cur.forward, prev.forward)))) * 180) / Math.PI;
      const uDeg = (Math.acos(Math.max(-1, Math.min(1, dot3(cur.up, prev.up)))) * 180) / Math.PI;
      const stepDeg = Math.max(fDeg, uDeg);
      if (stepDeg > maxStepDeg) maxStepDeg = stepDeg;
      if (stepDeg > maxStepLimit) {
        issues.push({ frame: f, timeSec: t, kind: "step_deg", value: stepDeg, limit: maxStepLimit });
      }
    }

    if (prev && prior) {
      const focalPx = (height * 0.5) / Math.tan(cur.fovRad * 0.5);
      for (const axis of ["forward", "up"] as const) {
        const a0 = prior[axis];
        const a1 = prev[axis];
        const a2 = cur[axis];
        const d2 = Math.hypot(
          a2[0] - 2 * a1[0] + a0[0],
          a2[1] - 2 * a1[1] + a0[1],
          a2[2] - 2 * a1[2] + a0[2],
        );
        const accelPx = d2 * focalPx;
        if (accelPx > maxAccelPx) maxAccelPx = accelPx;
        if (accelPx > maxAccelLimit) {
          issues.push({ frame: f, timeSec: t, kind: "accel_px", value: accelPx, limit: maxAccelLimit });
        }
      }
    }

    prior = prev;
    prev = cur;
  }

  return {
    ok: issues.length === 0,
    framesChecked: totalFrames,
    cutFrames,
    maxStepDeg: Math.round(maxStepDeg * 10000) / 10000,
    maxAccelPxPerFrameSq: Math.round(maxAccelPx * 10000) / 10000,
    issues,
  };
}
