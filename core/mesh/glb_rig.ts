// glTF 2.0 skeletal skins and keyframe animation clip parsers.

import { readFloatAccessor } from "./glb_accessors.ts";
import {
  isRecord,
  readOptionalNonNegInt,
  readOptionalString,
  readRequiredNonNegInt,
  type GlbContainer,
} from "./glb_container.ts";
import { mat4IdentityInto } from "./glb_math.ts";

export interface GlbSkin {
  readonly name: string;
  readonly joints: readonly number[];
  readonly skeleton?: number;
  readonly inverseBindMatrices: Float32Array;
}

export type GlbAnimationInterpolation = "STEP" | "LINEAR" | "CUBICSPLINE";
export type GlbAnimationPath = "translation" | "rotation" | "scale" | "weights";

export interface GlbAnimationSampler {
  readonly input: Float32Array;
  readonly output: Float32Array;
  readonly interpolation: GlbAnimationInterpolation;
  readonly components: number;
}

export interface GlbAnimationChannel {
  readonly targetNode: number;
  readonly path: GlbAnimationPath;
  readonly sampler: GlbAnimationSampler;
}

export interface GlbAnimationClip {
  readonly name: string;
  readonly duration: number;
  readonly channels: readonly GlbAnimationChannel[];
}

export function parseGlbSkins(c: GlbContainer, nodeCount: number): GlbSkin[] {
  const raw = c.gltf["skins"];
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) throw new Error("Invalid GLB skins array");
  const out: GlbSkin[] = [];

  for (let i = 0; i < raw.length; i++) {
    const item = raw[i];
    if (!isRecord(item)) throw new Error(`Invalid GLB skins[${i}]`);
    const ctx = `skins[${i}]`;
    const jointsRaw = item["joints"];
    if (!Array.isArray(jointsRaw) || jointsRaw.length === 0) {
      throw new Error(`GLB ${ctx}.joints must be a non-empty array`);
    }
    const joints: number[] = [];
    for (let j = 0; j < jointsRaw.length; j++) {
      const idx = jointsRaw[j];
      if (typeof idx !== "number" || !Number.isInteger(idx) || idx < 0 || idx >= nodeCount) {
        throw new Error(`GLB ${ctx}.joints[${j}]=${String(idx)} out of node range (${nodeCount})`);
      }
      joints.push(idx);
    }
    const skel = readOptionalNonNegInt(item, "skeleton", ctx);
    if (skel !== undefined && skel >= nodeCount) {
      throw new Error(`GLB ${ctx}.skeleton=${skel} out of node range (${nodeCount})`);
    }
    const ibmIdx = readOptionalNonNegInt(item, "inverseBindMatrices", ctx);
    let inverseBindMatrices: Float32Array;
    if (ibmIdx !== undefined) {
      const res = readFloatAccessor(c, ibmIdx, ["MAT4"], `${ctx}.inverseBindMatrices`);
      if (res.count < joints.length) {
        throw new Error(
          `GLB ${ctx}.inverseBindMatrices count (${res.count}) < joints.length (${joints.length})`,
        );
      }
      inverseBindMatrices = res.count === joints.length ? res.data : res.data.slice(0, joints.length * 16);
    } else {
      inverseBindMatrices = new Float32Array(joints.length * 16);
      for (let j = 0; j < joints.length; j++) mat4IdentityInto(inverseBindMatrices, j * 16);
    }

    out.push({
      name: readOptionalString(item, "name") ?? `skin_${i}`,
      joints,
      ...(skel !== undefined ? { skeleton: skel } : {}),
      inverseBindMatrices,
    });
  }
  return out;
}

export function parseGlbAnimations(c: GlbContainer, nodeCount: number): GlbAnimationClip[] {
  const raw = c.gltf["animations"];
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) throw new Error("Invalid GLB animations array");
  const clips: GlbAnimationClip[] = [];

  for (let i = 0; i < raw.length; i++) {
    const item = raw[i];
    if (!isRecord(item)) throw new Error(`Invalid GLB animations[${i}]`);
    const ctx = `animations[${i}]`;
    const samplersRaw = item["samplers"];
    const channelsRaw = item["channels"];
    if (!Array.isArray(samplersRaw) || !Array.isArray(channelsRaw)) {
      throw new Error(`GLB ${ctx} missing samplers or channels`);
    }

    interface DecodedSampler {
      readonly input: Float32Array;
      readonly output: Float32Array;
      readonly interpolation: GlbAnimationInterpolation;
      readonly outputComps: number;
    }
    const samplerCache = new Map<number, DecodedSampler>();
    const resolveSampler = (sIdx: number): DecodedSampler => {
      const cached = samplerCache.get(sIdx);
      if (cached) return cached;
      const sr = samplersRaw[sIdx];
      if (!isRecord(sr)) throw new Error(`Invalid GLB ${ctx}.samplers[${sIdx}]`);
      const inIdx = readRequiredNonNegInt(sr, "input", `${ctx}.samplers[${sIdx}]`);
      const outIdx = readRequiredNonNegInt(sr, "output", `${ctx}.samplers[${sIdx}]`);
      const interpRaw = sr["interpolation"];
      let interpolation: GlbAnimationInterpolation = "LINEAR";
      if (interpRaw !== undefined) {
        if (interpRaw !== "STEP" && interpRaw !== "LINEAR" && interpRaw !== "CUBICSPLINE") {
          throw new Error(`Invalid GLB ${ctx}.samplers[${sIdx}].interpolation="${String(interpRaw)}"`);
        }
        interpolation = interpRaw;
      }
      const inp = readFloatAccessor(c, inIdx, ["SCALAR"], `${ctx}.samplers[${sIdx}].input`);
      if (inp.count === 0) throw new Error(`GLB ${ctx}.samplers[${sIdx}].input is empty`);
      for (let k = 1; k < inp.count; k++) {
        if ((inp.data[k] ?? 0) < (inp.data[k - 1] ?? 0)) {
          throw new Error(`GLB ${ctx}.samplers[${sIdx}].input timestamps must be non-decreasing`);
        }
      }
      const outp = readFloatAccessor(
        c, outIdx, ["SCALAR", "VEC3", "VEC4"], `${ctx}.samplers[${sIdx}].output`,
      );
      const dec: DecodedSampler = { input: inp.data, output: outp.data, interpolation, outputComps: outp.comps };
      samplerCache.set(sIdx, dec);
      return dec;
    };

    const channels: GlbAnimationChannel[] = [];
    let duration = 0;
    for (let ch = 0; ch < channelsRaw.length; ch++) {
      const cr = channelsRaw[ch];
      if (!isRecord(cr)) throw new Error(`Invalid GLB ${ctx}.channels[${ch}]`);
      const target = cr["target"];
      if (!isRecord(target)) throw new Error(`Invalid GLB ${ctx}.channels[${ch}].target`);
      const nodeIdx = readOptionalNonNegInt(target, "node", `${ctx}.channels[${ch}].target`);
      if (nodeIdx === undefined) continue;
      if (nodeIdx >= nodeCount) {
        throw new Error(`GLB ${ctx}.channels[${ch}].target.node=${nodeIdx} out of range (${nodeCount})`);
      }
      const pathRaw = target["path"];
      if (pathRaw !== "translation" && pathRaw !== "rotation" && pathRaw !== "scale" && pathRaw !== "weights") {
        throw new Error(`Invalid GLB ${ctx}.channels[${ch}].target.path="${String(pathRaw)}"`);
      }
      const samplerIdx = readRequiredNonNegInt(cr, "sampler", `${ctx}.channels[${ch}]`);
      if (samplerIdx >= samplersRaw.length) throw new Error(`GLB ${ctx}.channels[${ch}].sampler=${samplerIdx} out of range`);
      const smp = resolveSampler(samplerIdx);

      const mult = smp.interpolation === "CUBICSPLINE" ? 3 : 1;
      let components = smp.outputComps;
      if (pathRaw === "translation" || pathRaw === "scale") {
        if (smp.outputComps !== 3) throw new Error(`GLB ${ctx}.channels[${ch}] ${pathRaw} requires VEC3 output`);
        components = 3;
      } else if (pathRaw === "rotation") {
        if (smp.outputComps !== 4) throw new Error(`GLB ${ctx}.channels[${ch}] rotation requires VEC4 output`);
        components = 4;
      } else {
        const denom = smp.input.length * mult;
        if (smp.output.length % denom !== 0 || smp.output.length === 0) {
          throw new Error(`GLB ${ctx}.channels[${ch}] weights output length mismatch`);
        }
        components = smp.output.length / denom;
      }
      if (smp.output.length !== smp.input.length * components * mult) {
        throw new Error(
          `GLB ${ctx}.channels[${ch}] output length ${smp.output.length} != expected ${smp.input.length * components * mult}`,
        );
      }
      const lastT = smp.input[smp.input.length - 1] ?? 0;
      if (lastT > duration) duration = lastT;
      channels.push({
        targetNode: nodeIdx,
        path: pathRaw,
        sampler: { input: smp.input, output: smp.output, interpolation: smp.interpolation, components },
      });
    }

    clips.push({ name: readOptionalString(item, "name") ?? `anim_${i}`, duration, channels });
  }
  return clips;
}
