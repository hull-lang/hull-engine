// Shared binary GLB 2.0 and PNG fixture builders for `tests/core/glb_*.test.ts`.

import { deflateSync } from "node:zlib";

export function must<T>(v: T | undefined, label: string): T {
  if (v === undefined) throw new Error(`Missing ${label}`);
  return v;
}

export const f32 = (a: number[]): Uint8Array => new Uint8Array(new Float32Array(a).buffer);
export const u16 = (a: number[]): Uint8Array => new Uint8Array(new Uint16Array(a).buffer);
export const i16 = (a: number[]): Uint8Array => new Uint8Array(new Int16Array(a).buffer);
export const i8 = (a: number[]): Uint8Array => new Uint8Array(new Int8Array(a).buffer);
export const u8 = (a: number[]): Uint8Array => new Uint8Array(a);

export function buildGlb(gltf: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const jsonRaw = new TextEncoder().encode(JSON.stringify(gltf));
  const jsonPad = (jsonRaw.byteLength + 3) & ~3;
  const binPad = (bin.byteLength + 3) & ~3;
  const out = new Uint8Array(28 + jsonPad + binPad);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, out.byteLength, true);
  dv.setUint32(12, jsonPad, true);
  dv.setUint32(16, 0x4e4f534a, true);
  out.set(jsonRaw, 20);
  for (let i = jsonRaw.byteLength; i < jsonPad; i++) out[20 + i] = 0x20;
  const bh = 20 + jsonPad;
  dv.setUint32(bh, binPad, true);
  dv.setUint32(bh + 4, 0x004e4942, true);
  out.set(bin, bh + 8);
  return out;
}

export function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const o = new Uint8Array(12 + data.length);
  const dv = new DataView(o.buffer);
  dv.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) o[4 + i] = type.charCodeAt(i);
  o.set(data, 8);
  let crc = 0xffffffff;
  for (let i = 4; i < 8 + data.length; i++) {
    crc ^= o[i] ?? 0;
    for (let k = 0; k < 8; k++) crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
  }
  dv.setUint32(8 + data.length, (crc ^ 0xffffffff) >>> 0, false);
  return o;
}

export function packPng(
  w: number,
  h: number,
  bitDepth: number,
  colorType: number,
  rawScanlines: Uint8Array,
  extra: Uint8Array[] = [],
): Uint8Array {
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w, false);
  dv.setUint32(4, h, false);
  ihdr[8] = bitDepth;
  ihdr[9] = colorType;
  const parts = [
    new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk("IHDR", ihdr),
    ...extra,
    pngChunk("IDAT", new Uint8Array(deflateSync(rawScanlines))),
    pngChunk("IEND", new Uint8Array(0)),
  ];
  const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

export function makeTestPng(
  w: number,
  h: number,
  colorType: 2 | 6,
  pixels: Uint8Array,
  filterMode: 0 | 1 | 2 | 4,
): Uint8Array {
  const bpp = colorType === 6 ? 4 : 3;
  const stride = w * bpp;
  const raw = new Uint8Array(h * (1 + stride));
  for (let y = 0; y < h; y++) {
    raw[y * (1 + stride)] = filterMode;
    for (let x = 0; x < stride; x++) {
      const cur = pixels[y * stride + x] ?? 0;
      const a = x >= bpp ? (pixels[y * stride + x - bpp] ?? 0) : 0;
      const b = y > 0 ? (pixels[(y - 1) * stride + x] ?? 0) : 0;
      const c = y > 0 && x >= bpp ? (pixels[(y - 1) * stride + x - bpp] ?? 0) : 0;
      let pred = filterMode === 1 ? a : filterMode === 2 ? b : 0;
      if (filterMode === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - c);
        pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      raw[y * (1 + stride) + 1 + x] = (cur - pred) & 255;
    }
  }
  return packPng(w, h, 8, colorType, raw);
}

export class BinBuilder {
  private readonly chunks: Uint8Array[] = [];
  private offset = 0;
  readonly views: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];

  add(bytes: Uint8Array): number {
    const pad = (4 - (this.offset & 3)) & 3;
    if (pad > 0) {
      this.chunks.push(new Uint8Array(pad));
      this.offset += pad;
    }
    const idx = this.views.length;
    this.views.push({ buffer: 0, byteOffset: this.offset, byteLength: bytes.byteLength });
    this.chunks.push(bytes);
    this.offset += bytes.byteLength;
    return idx;
  }

  finish(): Uint8Array {
    const out = new Uint8Array(this.offset);
    let o = 0;
    for (const c of this.chunks) {
      out.set(c, o);
      o += c.byteLength;
    }
    return out;
  }
}
