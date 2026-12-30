// Lens-projected SO(3) angular step and angular-acceleration continuity verification for camera tracks.

import { computeCameraViewProj } from "../../core/render/camera.ts";
import { len3, quatRelativeRotationVec, sub3, type Vec3Tuple } from "./camera_math.ts";
import {
  evaluateCameraTrack,
  partitionCameraShots,
  type CameraKeyframe,
  type EvaluatedCameraFrame,
} from "./camera_track.ts";

export interface CameraContinuityOptions {
  readonly fps: number;
  readonly width: number;
  readonly height: number;
  readonly sensorHeightMm?: number;
  /** Maximum allowed lens-projected angular acceleration per frame^2 in pixels (default `1.5`). */
  readonly maxAccelPxPerFrameSq?: number;
  /** Maximum allowed single-frame SO(3) angular step outside declared cuts in degrees (default `4.0`). */
  readonly maxStepDeg?: number;
}

export interface CameraContinuityIssue {
  readonly frame: number;
  readonly timeSec: number;
  readonly kind: "step_deg" | "accel_px" | "non_finite";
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

/**
 * Verifies camera smoothness across every output frame `[0, ceil(endSec * fps))` of a keyframed track.
 * Measures exact SO(3) relative quaternion angular velocity `omega` and angular acceleration `|omega_i - omega_{i-1}|`
 * projected through the active focal length so constant-velocity pans/rolls have zero angular acceleration.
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
  if (!Number.isFinite(maxStepLimit) || maxStepLimit < 0) {
    throw new RangeError(`Invalid maxStepDeg: ${maxStepLimit}`);
  }
  if (!Number.isFinite(maxAccelLimit) || maxAccelLimit < 0) {
    throw new RangeError(`Invalid maxAccelPxPerFrameSq: ${maxAccelLimit}`);
  }

  const shots = partitionCameraShots(keys);
  const lastShot = shots[shots.length - 1];
  const endSec = lastShot?.endSec ?? 0;
  const totalFrames = Math.max(1, Math.ceil(endSec * fps));
  const aspect = width / height;
  const view = new Float32Array(16);
  const proj = new Float32Array(16);
  const vp = new Float32Array(16);

  const cutFrames: number[] = [];
  const issues: CameraContinuityIssue[] = [];
  let maxStepDeg = 0;
  let maxAccelPx = 0;

  let prev: EvaluatedCameraFrame | null = null;
  let prevOmega: Vec3Tuple | null = null;

  for (let f = 0; f < totalFrames; f += 1) {
    const t = f / fps;
    const cur = evaluateCameraTrack(keys, t, aspect, {
      ...(opts.sensorHeightMm !== undefined ? { sensorHeightMm: opts.sensorHeightMm } : {}),
    });
    computeCameraViewProj(view, proj, vp, cur.rig);

    let matrixFinite = Number.isFinite(cur.fovRad) && cur.fovRad > 0 && cur.fovRad < Math.PI;
    for (let i = 0; i < 16 && matrixFinite; i += 1) {
      if (!Number.isFinite(vp[i])) matrixFinite = false;
    }
    if (!matrixFinite) {
      issues.push({ frame: f, timeSec: t, kind: "non_finite", value: Number.NaN, limit: 0 });
      prev = null;
      prevOmega = null;
      continue;
    }

    if (prev && cur.shotIndex !== prev.shotIndex) {
      cutFrames.push(f);
      prev = cur;
      prevOmega = null;
      continue;
    }

    if (prev) {
      const omega = quatRelativeRotationVec(prev.orientation, cur.orientation);
      const stepRad = len3(omega);
      const stepDeg = (stepRad * 180) / Math.PI;
      if (!Number.isFinite(stepDeg)) {
        issues.push({ frame: f, timeSec: t, kind: "non_finite", value: Number.NaN, limit: maxStepLimit });
      } else {
        if (stepDeg > maxStepDeg) maxStepDeg = stepDeg;
        if (stepDeg > maxStepLimit) {
          issues.push({ frame: f, timeSec: t, kind: "step_deg", value: stepDeg, limit: maxStepLimit });
        }
      }

      if (prevOmega) {
        const focalPx = (height * 0.5) / Math.tan(cur.fovRad * 0.5);
        const accelRad = len3(sub3(omega, prevOmega));
        const accelPx = accelRad * focalPx;
        if (!Number.isFinite(accelPx)) {
          issues.push({ frame: f, timeSec: t, kind: "non_finite", value: Number.NaN, limit: maxAccelLimit });
        } else {
          if (accelPx > maxAccelPx) maxAccelPx = accelPx;
          if (accelPx > maxAccelLimit) {
            issues.push({ frame: f, timeSec: t, kind: "accel_px", value: accelPx, limit: maxAccelLimit });
          }
        }
      }
      prevOmega = omega;
    }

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
