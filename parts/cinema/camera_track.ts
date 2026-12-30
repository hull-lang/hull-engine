// Zero-dependency centripetal Catmull-Rom cinematic camera tracks, quaternion orientation,
// physical thin-lens optical parameters, and piecewise-smooth monotonic time remapping.

import type { CameraRig } from "../../core/render/camera.ts";
import {
  basisFromLookAt,
  basisFromQuat,
  catmullRomScalar,
  centripetalCatmullRom3,
  integrateNonNegativeCatmullRom,
  len3,
  quatSlerp,
  reflectGhost3,
  reflectGhostScalar,
  sub3,
  type QuatTuple,
  type Vec3Tuple,
} from "./camera_math.ts";

export type { QuatTuple, Vec3Tuple } from "./camera_math.ts";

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

export interface CameraShotSegment {
  readonly shotIndex: number;
  readonly startSec: number;
  readonly endSec: number;
  readonly keys: readonly CameraKeyframe[];
}

function assertFiniteVec3(v: Vec3Tuple, label: string): void {
  if (!Number.isFinite(v[0]) || !Number.isFinite(v[1]) || !Number.isFinite(v[2])) {
    throw new RangeError(`${label} contains non-finite component`);
  }
}

function validateKeyframe(k: CameraKeyframe, index: number): void {
  if (!Number.isFinite(k.timeSec)) throw new RangeError(`CameraTrack key[${index}] has non-finite timeSec`);
  assertFiniteVec3(k.position, `CameraTrack key[${index}].position`);
  assertFiniteVec3(k.target, `CameraTrack key[${index}].target`);
  if (k.up !== undefined) {
    assertFiniteVec3(k.up, `CameraTrack key[${index}].up`);
    if (len3(k.up) <= 1e-8) throw new RangeError(`CameraTrack key[${index}].up must be non-zero`);
  }
  if (k.rollRad !== undefined && !Number.isFinite(k.rollRad)) {
    throw new RangeError(`CameraTrack key[${index}].rollRad must be finite`);
  }
  if (k.focalMm !== undefined && (!Number.isFinite(k.focalMm) || k.focalMm <= 0)) {
    throw new RangeError(`CameraTrack key[${index}].focalMm must be finite and > 0`);
  }
  if (k.focusDist !== undefined && (!Number.isFinite(k.focusDist) || k.focusDist <= 0)) {
    throw new RangeError(`CameraTrack key[${index}].focusDist must be finite and > 0`);
  }
  if (k.fStop !== undefined && (!Number.isFinite(k.fStop) || k.fStop <= 0)) {
    throw new RangeError(`CameraTrack key[${index}].fStop must be finite and > 0`);
  }
  if (k.timeScale !== undefined && (!Number.isFinite(k.timeScale) || k.timeScale < 0)) {
    throw new RangeError(`CameraTrack key[${index}].timeScale must be finite and >= 0`);
  }
}

/** Validates keyframes and splits them into independent continuous shots broken at `cut: true`. */
export function partitionCameraShots(keys: readonly CameraKeyframe[]): readonly CameraShotSegment[] {
  if (keys.length === 0) throw new Error("CameraTrack requires at least 1 keyframe");
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i];
    if (!k) throw new RangeError(`CameraTrack key[${i}] is missing`);
    validateKeyframe(k, i);
    if (i > 0) {
      const prev = keys[i - 1];
      if (prev && k.timeSec < prev.timeSec) {
        throw new RangeError(
          `CameraTrack keyframes must be non-decreasing in timeSec (key[${i}]=${k.timeSec} < key[${i - 1}]=${prev.timeSec})`,
        );
      }
      if (prev && k.timeSec === prev.timeSec && !k.cut) {
        throw new RangeError(`CameraTrack duplicate timestamp ${k.timeSec}s at key[${i}] requires cut: true`);
      }
    }
  }

  const shots: CameraShotSegment[] = [];
  let cur: CameraKeyframe[] = [];
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i];
    if (!k) continue;
    if (i > 0 && k.cut) {
      const first = cur[0], last = cur[cur.length - 1];
      if (first && last) {
        shots.push({ shotIndex: shots.length, startSec: first.timeSec, endSec: last.timeSec, keys: cur });
      }
      cur = [k];
    } else {
      cur.push(k);
    }
  }
  const first = cur[0], last = cur[cur.length - 1];
  if (first && last) {
    shots.push({ shotIndex: shots.length, startSec: first.timeSec, endSec: last.timeSec, keys: cur });
  }
  return shots;
}

function evalScalarTrack(sk: readonly CameraKeyframe[], seg: number, u: number, pick: (k: CameraKeyframe) => number): number {
  const k1 = sk[seg];
  const k2 = sk[seg + 1];
  if (!k1 || !k2) return 0;
  const v1 = pick(k1);
  const v2 = pick(k2);
  const prev = seg > 0 ? sk[seg - 1] : undefined;
  const next = seg + 2 < sk.length ? sk[seg + 2] : undefined;
  const v0 = prev ? pick(prev) : reflectGhostScalar(v1, v2);
  const v3 = next ? pick(next) : reflectGhostScalar(v2, v1);
  return catmullRomScalar(v0, v1, v2, v3, u);
}

/** Evaluates a keyframed camera track at wall-clock `timeSec` with centripetal Catmull-Rom + quaternion orientation. */
export function evaluateCameraTrack(
  keys: readonly CameraKeyframe[],
  timeSec: number,
  aspect: number,
  opts: CameraTrackOptions = {},
): EvaluatedCameraFrame {
  if (!Number.isFinite(timeSec)) throw new RangeError(`Invalid timeSec: ${timeSec}`);
  if (!Number.isFinite(aspect) || aspect <= 0) throw new RangeError(`Invalid aspect: ${aspect}`);
  const sensorHeightMm = opts.sensorHeightMm ?? 15.0;
  const near = opts.near ?? 0.002;
  const far = opts.far ?? 100.0;
  if (!Number.isFinite(sensorHeightMm) || sensorHeightMm < 1) throw new RangeError(`Invalid sensorHeightMm: ${sensorHeightMm}`);
  if (!Number.isFinite(near) || !Number.isFinite(far) || near <= 0 || far <= near) {
    throw new RangeError(`Invalid clip planes: near=${near}, far=${far}`);
  }
  const shots = partitionCameraShots(keys);

  // Locate active shot: at exact cut boundary `t === shot.startSec`, select the new shot.
  let active = shots[0];
  for (let i = 0; i < shots.length; i += 1) {
    const s = shots[i];
    if (s && timeSec >= s.startSec) active = s;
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
      timeSec, shotIndex: active.shotIndex, position: k.position, target: k.target,
      forward: b.forward, right: b.right, up: b.up, orientation: b.quat,
      focalMm, sensorHeightMm, fovRad, focusDist, fStop,
      apertureRadiusM: (focalMm * 0.001) / (2 * fStop),
      timeScale: Math.max(0, k.timeScale ?? 1),
      rig: {
        kind: "perspective", eyeX: k.position[0], eyeY: k.position[1], eyeZ: k.position[2],
        targetX: k.target[0], targetY: k.target[1], targetZ: k.target[2],
        upX: b.up[0], upY: b.up[1], upZ: b.up[2], fovRad, aspect, near, far,
      },
    };
  };

  const firstKey = sk[0], lastKey = sk[sk.length - 1];
  if (!firstKey || !lastKey) throw new Error("Empty camera shot");
  if (sk.length === 1 || timeSec <= firstKey.timeSec) return evalSingleKey(firstKey);
  if (timeSec >= lastKey.timeSec) return evalSingleKey(lastKey);

  let seg = 0;
  for (let i = 0; i < sk.length - 1; i += 1) {
    const a = sk[i], b = sk[i + 1];
    if (a && b && timeSec >= a.timeSec && timeSec <= b.timeSec) {
      seg = i;
      break;
    }
  }

  const k1 = sk[seg] ?? firstKey;
  const k2 = sk[seg + 1] ?? lastKey;
  const p0 = seg > 0 ? (sk[seg - 1]?.position ?? k1.position) : reflectGhost3(k1.position, k2.position);
  const p3 = seg + 2 < sk.length ? (sk[seg + 2]?.position ?? k2.position) : reflectGhost3(k2.position, k1.position);
  const t0 = seg > 0 ? (sk[seg - 1]?.target ?? k1.target) : reflectGhost3(k1.target, k2.target);
  const t3 = seg + 2 < sk.length ? (sk[seg + 2]?.target ?? k2.target) : reflectGhost3(k2.target, k1.target);
  const span = Math.max(k2.timeSec - k1.timeSec, 1e-6);
  const u = Math.max(0, Math.min(1, (timeSec - k1.timeSec) / span));

  const position = centripetalCatmullRom3(p0, k1.position, k2.position, p3, u);
  const target = centripetalCatmullRom3(t0, k1.target, k2.target, t3, u);

  const b1 = basisFromLookAt(k1.position, k1.target, k1.up ?? [0, 1, 0], k1.rollRad ?? 0);
  const b2 = basisFromLookAt(k2.position, k2.target, k2.up ?? [0, 1, 0], k2.rollRad ?? 0);
  const slerpedUp = basisFromQuat(quatSlerp(b1.quat, b2.quat, u)).up;
  const finalBasis = basisFromLookAt(position, target, slerpedUp, 0);

  const focalMm = Math.max(1, evalScalarTrack(sk, seg, u, (k) => k.focalMm ?? 50));
  const fStop = Math.max(0.5, evalScalarTrack(sk, seg, u, (k) => k.fStop ?? 2.8));
  const focusDist = Math.max(0.0005, evalScalarTrack(sk, seg, u, (k) => k.focusDist ?? len3(sub3(k.target, k.position))));
  const timeScale = Math.max(0, evalScalarTrack(sk, seg, u, (k) => k.timeScale ?? 1));
  const fovRad = 2 * Math.atan((sensorHeightMm * 0.5) / focalMm);

  return {
    timeSec, shotIndex: active.shotIndex, position, target,
    forward: finalBasis.forward, right: finalBasis.right, up: finalBasis.up, orientation: finalBasis.quat,
    focalMm, sensorHeightMm, fovRad, focusDist, fStop,
    apertureRadiusM: (focalMm * 0.001) / (2 * fStop),
    timeScale,
    rig: {
      kind: "perspective", eyeX: position[0], eyeY: position[1], eyeZ: position[2],
      targetX: target[0], targetY: target[1], targetZ: target[2],
      upX: finalBasis.up[0], upY: finalBasis.up[1], upZ: finalBasis.up[2],
      fovRad, aspect, near, far,
    },
  };
}

/**
 * Analytically integrates simulation time across the track's clamped non-negative `timeScale` curve
 * from `0` to `wallTimeSec`, piecewise per shot and segment (monotonically non-decreasing everywhere,
 * strictly increasing wherever `timeScale > 0`, flat where `timeScale == 0`).
 */
export function integrateTrackSimTime(
  keys: readonly CameraKeyframe[],
  wallTimeSec: number,
  substepsPerSec = 120,
): number {
  if (!Number.isFinite(wallTimeSec)) throw new RangeError(`Invalid wallTimeSec: ${wallTimeSec}`);
  if (!Number.isFinite(substepsPerSec) || substepsPerSec <= 0) {
    throw new RangeError(`Invalid substepsPerSec: ${substepsPerSec}`);
  }
  const shots = partitionCameraShots(keys);
  if (wallTimeSec <= 0) return 0;

  let total = 0;
  const firstShot = shots[0];
  if (firstShot && firstShot.startSec > 0) {
    const preEnd = Math.min(wallTimeSec, firstShot.startSec);
    total += preEnd * Math.max(0, firstShot.keys[0]?.timeScale ?? 1);
    if (wallTimeSec <= firstShot.startSec) return total;
  }

  for (let si = 0; si < shots.length; si += 1) {
    const shot = shots[si];
    if (!shot || shot.startSec >= wallTimeSec) break;
    const nextStart = si + 1 < shots.length ? (shots[si + 1]?.startSec ?? wallTimeSec) : wallTimeSec;
    const shotWallEnd = Math.min(wallTimeSec, nextStart);
    const sk = shot.keys;

    if (sk.length === 1) {
      const a = Math.max(0, shot.startSec);
      const b = Math.max(a, shotWallEnd);
      total += (b - a) * Math.max(0, sk[0]?.timeScale ?? 1);
      continue;
    }

    for (let seg = 0; seg < sk.length - 1; seg += 1) {
      const k1 = sk[seg];
      const k2 = sk[seg + 1];
      if (!k1 || !k2) continue;
      const a = Math.max(0, k1.timeSec);
      const b = Math.min(shotWallEnd, k2.timeSec);
      if (b <= a) continue;
      const span = Math.max(k2.timeSec - k1.timeSec, 1e-6);
      const v1 = k1.timeScale ?? 1;
      const v2 = k2.timeScale ?? 1;
      const v0 = seg > 0 ? (sk[seg - 1]?.timeScale ?? 1) : reflectGhostScalar(v1, v2);
      const v3 = seg + 2 < sk.length ? (sk[seg + 2]?.timeScale ?? 1) : reflectGhostScalar(v2, v1);
      const uStart = Math.max(0, Math.min(1, (a - k1.timeSec) / span));
      const uEnd = Math.max(0, Math.min(1, (b - k1.timeSec) / span));
      total += span * integrateNonNegativeCatmullRom(v0, v1, v2, v3, uStart, uEnd);
    }

    // Hold last key of shot until next shot starts (or until wallTimeSec).
    const holdStart = Math.max(0, shot.endSec);
    if (shotWallEnd > holdStart) {
      total += (shotWallEnd - holdStart) * Math.max(0, sk[sk.length - 1]?.timeScale ?? 1);
    }
  }
  return total;
}
