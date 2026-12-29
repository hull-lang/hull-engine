// Pure RGBA image resampling, ORM channel packing, and CPU NTC layer baking helpers for `parts/pbr`.

import type { MegaBufBuildResult } from "../../core/mesh/codec.ts";
import type { DecodedRgbaImage } from "../../core/mesh/textures.ts";
import { evaluateNtcMaterialCpu, type NtcMaterialData } from "./ntc_codec.ts";

/** Bakes per-mesh `vertexOffset` into a flat global `Uint32Array` index buffer for vertex-pulling shaders. */
export function bakeMegaBufGlobalIndices(megaBuf: MegaBufBuildResult): Uint32Array {
  const out = new Uint32Array(megaBuf.indices.length);
  out.set(megaBuf.indices);
  for (const m of megaBuf.manifest.meshes) {
    if (m.vertexOffset === 0) continue;
    for (let i = 0; i < m.indexCount; i++) {
      const idx = m.indexOffset + i;
      out[idx] = ((out[idx] ?? 0) + m.vertexOffset) >>> 0;
    }
  }
  return out;
}

function linearToSrgbU8(c: number): number {
  const cl = Math.max(0, Math.min(1, c));
  const s = cl <= 0.0031308 ? cl * 12.92 : 1.055 * Math.pow(cl, 1 / 2.4) - 0.055;
  return Math.max(0, Math.min(255, Math.round(s * 255)));
}

export function resampleRgbaNearest(src: DecodedRgbaImage, dstW: number, dstH: number): Uint8Array {
  if (src.width === dstW && src.height === dstH) return src.data;
  const out = new Uint8Array(dstW * dstH * 4);
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(src.height - 1, Math.floor(((y + 0.5) * src.height) / dstH));
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(src.width - 1, Math.floor(((x + 0.5) * src.width) / dstW));
      const si = (sy * src.width + sx) * 4;
      const di = (y * dstW + x) * 4;
      out[di] = src.data[si] ?? 0;
      out[di + 1] = src.data[si + 1] ?? 0;
      out[di + 2] = src.data[si + 2] ?? 0;
      out[di + 3] = src.data[si + 3] ?? 255;
    }
  }
  return out;
}

export function packOrmImages(occ: DecodedRgbaImage | null, mr: DecodedRgbaImage | null): DecodedRgbaImage | null {
  if (!occ && !mr) return null;
  const w = mr?.width ?? occ?.width ?? 1;
  const h = mr?.height ?? occ?.height ?? 1;
  const out = new Uint8Array(w * h * 4);
  const mrBytes = mr ? resampleRgbaNearest(mr, w, h) : null;
  const occBytes = occ ? resampleRgbaNearest(occ, w, h) : null;
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    out[o] = occBytes ? (occBytes[o] ?? 255) : 255;
    out[o + 1] = mrBytes ? (mrBytes[o + 1] ?? 255) : 255;
    out[o + 2] = mrBytes ? (mrBytes[o + 2] ?? 255) : 255;
    out[o + 3] = 255;
  }
  return { width: w, height: h, data: out };
}

export function bakeNtcLayersCpu(
  data: NtcMaterialData,
  width: number,
  height: number,
): { readonly albedo: DecodedRgbaImage; readonly normal: DecodedRgbaImage; readonly orm: DecodedRgbaImage } {
  const alb = new Uint8Array(width * height * 4);
  const nrm = new Uint8Array(width * height * 4);
  const orm = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const v = (y + 0.5) / height;
    for (let x = 0; x < width; x++) {
      const s = evaluateNtcMaterialCpu(data, (x + 0.5) / width, v);
      const o = (y * width + x) * 4;
      alb[o] = linearToSrgbU8(s.albedo[0]); alb[o + 1] = linearToSrgbU8(s.albedo[1]); alb[o + 2] = linearToSrgbU8(s.albedo[2]); alb[o + 3] = 255;
      nrm[o] = Math.round((s.normal[0] * 0.5 + 0.5) * 255); nrm[o + 1] = Math.round((s.normal[1] * 0.5 + 0.5) * 255); nrm[o + 2] = Math.round((s.normal[2] * 0.5 + 0.5) * 255); nrm[o + 3] = 255;
      orm[o] = Math.round(s.ao * 255); orm[o + 1] = Math.round(s.roughness * 255); orm[o + 2] = Math.round(s.metallic * 255); orm[o + 3] = 255;
    }
  }
  return {
    albedo: { width, height, data: alb },
    normal: { width, height, data: nrm },
    orm: { width, height, data: orm },
  };
}
