// Pure TypeScript zero-dependency PNG decoder (1/2/4/8/16-bit Grayscale, Indexed PLTE+tRNS,
// RGB, Gray+Alpha, RGBA) with chunk CRC-32 verification and bounded Web Streams inflation.

const MAX_TEXTURE_DIM = 16384;
const MAX_TEXTURE_PIXELS = 67_108_864;
const PNG_SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] as const;

export interface DecodedRgbaImage {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8Array;
}

const CRC_TABLE = ((): Uint32Array => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32Bytes(buf: Uint8Array, start: number, end: number): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = (CRC_TABLE[(c ^ (buf[i] ?? 0)) & 255] ?? 0) ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function isPngSignature(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 8) return false;
  for (let i = 0; i < 8; i++) if (bytes[i] !== PNG_SIG[i]) return false;
  return true;
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

async function inflateZlibBounded(compressed: Uint8Array, maxBytes: number): Promise<Uint8Array> {
  if (typeof DecompressionStream !== "function") {
    throw new Error("PNG decompression requires Web Streams DecompressionStream('deflate')");
  }
  const copy = new Uint8Array(compressed.byteLength);
  copy.set(compressed);
  const stream = new ReadableStream<BufferSource>({
    start(controller) { controller.enqueue(copy); controller.close(); },
  }).pipeThrough(new DecompressionStream("deflate"));
  const reader = stream.getReader();
  const out = new Uint8Array(maxBytes);
  let total = 0;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value) continue;
      if (total + value.byteLength > maxBytes) {
        await reader.cancel();
        throw new Error(`PNG inflated payload exceeds expected scanline size (${maxBytes}B)`);
      }
      out.set(value, total);
      total += value.byteLength;
    }
  } finally {
    reader.releaseLock();
  }
  if (total < maxBytes) {
    throw new Error(`PNG inflated data truncated (${total}B < expected ${maxBytes}B)`);
  }
  return out;
}

function unfilterScanlines(raw: Uint8Array, stride: number, height: number, bpp: number): Uint8Array {
  const out = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const srcRow = y * (1 + stride), filter = raw[srcRow] ?? 0;
    const dstRow = y * stride, prevRow = (y - 1) * stride;
    for (let x = 0; x < stride; x++) {
      const f = raw[srcRow + 1 + x] ?? 0;
      const a = x >= bpp ? (out[dstRow + x - bpp] ?? 0) : 0;
      const b = y > 0 ? (out[prevRow + x] ?? 0) : 0;
      const c = y > 0 && x >= bpp ? (out[prevRow + x - bpp] ?? 0) : 0;
      let val = f;
      if (filter === 0) val = f;
      else if (filter === 1) val = (f + a) & 255;
      else if (filter === 2) val = (f + b) & 255;
      else if (filter === 3) val = (f + ((a + b) >>> 1)) & 255;
      else if (filter === 4) val = (f + paethPredictor(a, b, c)) & 255;
      else throw new Error(`Unsupported PNG scanline filter type ${filter}`);
      out[dstRow + x] = val;
    }
  }
  return out;
}

function isValidBitDepth(colorType: number, bitDepth: number): boolean {
  if (colorType === 0) return bitDepth === 1 || bitDepth === 2 || bitDepth === 4 || bitDepth === 8 || bitDepth === 16;
  if (colorType === 3) return bitDepth === 1 || bitDepth === 2 || bitDepth === 4 || bitDepth === 8;
  if (colorType === 2 || colorType === 4 || colorType === 6) return bitDepth === 8 || bitDepth === 16;
  return false;
}

function readSubByteSample(pixels: Uint8Array, rowOff: number, x: number, bitDepth: number): number {
  const bitPos = x * bitDepth;
  const byteVal = pixels[rowOff + (bitPos >>> 3)] ?? 0;
  const shift = 8 - bitDepth - (bitPos & 7);
  return (byteVal >>> shift) & ((1 << bitDepth) - 1);
}

/** Decodes a non-interlaced PNG buffer into exact RGBA8 bytes (zero premultiply/color drift). */
export async function decodePngToRgba(bytes: Uint8Array): Promise<DecodedRgbaImage> {
  if (!isPngSignature(bytes)) throw new Error("Invalid PNG signature");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 8, width = 0, height = 0, bitDepth = 0, colorType = -1;
  let hasIhdr = false, hasIend = false;
  let palette: Uint8Array | null = null, trns: Uint8Array | null = null;
  const idatChunks: Uint8Array[] = [];
  let idatTotal = 0;

  while (off + 12 <= bytes.byteLength) {
    const len = dv.getUint32(off, false);
    if (len > 0x7fffffff || off + 12 + len > bytes.byteLength) {
      throw new Error(`PNG chunk at offset ${off} overflows buffer (len=${len})`);
    }
    const type = String.fromCharCode(bytes[off + 4] ?? 0, bytes[off + 5] ?? 0, bytes[off + 6] ?? 0, bytes[off + 7] ?? 0);
    const dataStart = off + 8, crcOff = dataStart + len;
    const expectedCrc = dv.getUint32(crcOff, false);
    const actualCrc = crc32Bytes(bytes, off + 4, crcOff);
    if (actualCrc !== expectedCrc) {
      throw new Error(`PNG chunk "${type}" CRC mismatch (got 0x${actualCrc.toString(16)}, expected 0x${expectedCrc.toString(16)})`);
    }
    const chunk = bytes.subarray(dataStart, crcOff);
    off = crcOff + 4;

    if (type === "IHDR") {
      if (hasIhdr) throw new Error("Duplicate PNG IHDR chunk");
      if (len !== 13) throw new Error(`Invalid PNG IHDR length ${len}`);
      width = dv.getUint32(dataStart, false); height = dv.getUint32(dataStart + 4, false);
      bitDepth = bytes[dataStart + 8] ?? 0; colorType = bytes[dataStart + 9] ?? 0;
      const compression = bytes[dataStart + 10] ?? 0, filter = bytes[dataStart + 11] ?? 0, interlace = bytes[dataStart + 12] ?? 0;
      if (width === 0 || height === 0 || width > MAX_TEXTURE_DIM || height > MAX_TEXTURE_DIM || width * height > MAX_TEXTURE_PIXELS) {
        throw new Error(`Invalid PNG dimensions ${width}x${height}`);
      }
      if (compression !== 0 || filter !== 0 || interlace !== 0) {
        throw new Error(`Unsupported PNG mode (compression=${compression}, filter=${filter}, interlace=${interlace})`);
      }
      if (!isValidBitDepth(colorType, bitDepth)) {
        throw new Error(`Unsupported PNG colorType=${colorType} with bitDepth=${bitDepth}`);
      }
      hasIhdr = true;
    } else if (!hasIhdr) {
      throw new Error(`PNG first chunk must be IHDR, got "${type}"`);
    } else if (type === "PLTE") {
      if (len === 0 || len % 3 !== 0 || len > 768) throw new Error(`Invalid PNG PLTE length ${len}`);
      palette = chunk;
    } else if (type === "tRNS") {
      trns = chunk;
    } else if (type === "IDAT") {
      idatChunks.push(chunk); idatTotal += len;
    } else if (type === "IEND") {
      hasIend = true;
      break;
    }
  }
  if (!hasIhdr || !hasIend || idatTotal === 0) throw new Error("Incomplete PNG stream (missing IHDR, IDAT, or IEND)");

  const channels = colorType === 0 || colorType === 3 ? 1 : colorType === 2 ? 3 : colorType === 4 ? 2 : 4;
  const bitsPerPixel = channels * bitDepth;
  const stride = Math.ceil((width * bitsPerPixel) / 8);
  const bpp = Math.max(1, bitsPerPixel >>> 3);
  const compressed = new Uint8Array(idatTotal);
  let pos = 0;
  for (const ch of idatChunks) { compressed.set(ch, pos); pos += ch.byteLength; }
  const inflated = await inflateZlibBounded(compressed, height * (1 + stride));
  const pixels = unfilterScanlines(inflated, stride, height, bpp);

  const rgba = new Uint8Array(width * height * 4);
  if (colorType === 6 && bitDepth === 8) {
    rgba.set(pixels.subarray(0, width * height * 4));
    return { width, height, data: rgba };
  }
  const sampleBytes = bitDepth === 16 ? 2 : 1;
  const maxVal = (1 << bitDepth) - 1;
  const trnsGray = colorType === 0 && trns && trns.byteLength >= 2 ? ((trns[0] ?? 0) << 8) | (trns[1] ?? 0) : -1;
  const trnsR = colorType === 2 && trns && trns.byteLength >= 6 ? ((trns[0] ?? 0) << 8) | (trns[1] ?? 0) : -1;
  const trnsG = colorType === 2 && trns && trns.byteLength >= 6 ? ((trns[2] ?? 0) << 8) | (trns[3] ?? 0) : -1;
  const trnsB = colorType === 2 && trns && trns.byteLength >= 6 ? ((trns[4] ?? 0) << 8) | (trns[5] ?? 0) : -1;

  if (colorType === 3) {
    if (!palette) throw new Error("PNG indexed colorType=3 missing PLTE chunk");
    const palCount = palette.byteLength / 3;
    for (let y = 0; y < height; y++) {
      const rowOff = y * stride;
      for (let x = 0; x < width; x++) {
        const idx = bitDepth < 8 ? readSubByteSample(pixels, rowOff, x, bitDepth) : (pixels[rowOff + x] ?? 0);
        if (idx >= palCount) throw new Error(`PNG palette index ${idx} out of range (${palCount})`);
        const d = (y * width + x) * 4;
        rgba[d] = palette[idx * 3] ?? 0; rgba[d + 1] = palette[idx * 3 + 1] ?? 0; rgba[d + 2] = palette[idx * 3 + 2] ?? 0;
        rgba[d + 3] = trns && idx < trns.byteLength ? (trns[idx] ?? 255) : 255;
      }
    }
    return { width, height, data: rgba };
  }

  for (let y = 0; y < height; y++) {
    const rowOff = y * stride;
    for (let x = 0; x < width; x++) {
      const d = (y * width + x) * 4;
      if (colorType === 0) {
        const raw = bitDepth < 8
          ? readSubByteSample(pixels, rowOff, x, bitDepth)
          : sampleBytes === 2
            ? ((pixels[rowOff + x * 2] ?? 0) << 8) | (pixels[rowOff + x * 2 + 1] ?? 0)
            : (pixels[rowOff + x] ?? 0);
        const g = bitDepth < 8 ? Math.round((raw * 255) / maxVal) : sampleBytes === 2 ? raw >>> 8 : raw;
        rgba[d] = g; rgba[d + 1] = g; rgba[d + 2] = g;
        rgba[d + 3] = trnsGray >= 0 && raw === trnsGray ? 0 : 255;
      } else if (colorType === 2) {
        const s = rowOff + x * bpp;
        const r = pixels[s] ?? 0, g = pixels[s + sampleBytes] ?? 0, b = pixels[s + sampleBytes * 2] ?? 0;
        const r16 = sampleBytes === 2 ? (r << 8) | (pixels[s + 1] ?? 0) : r;
        const g16 = sampleBytes === 2 ? (g << 8) | (pixels[s + 3] ?? 0) : g;
        const b16 = sampleBytes === 2 ? (b << 8) | (pixels[s + 5] ?? 0) : b;
        rgba[d] = r; rgba[d + 1] = g; rgba[d + 2] = b;
        rgba[d + 3] = trnsR >= 0 && r16 === trnsR && g16 === trnsG && b16 === trnsB ? 0 : 255;
      } else if (colorType === 4) {
        const s = rowOff + x * bpp, g = pixels[s] ?? 0;
        rgba[d] = g; rgba[d + 1] = g; rgba[d + 2] = g; rgba[d + 3] = pixels[s + sampleBytes] ?? 255;
      } else {
        const s = rowOff + x * bpp;
        rgba[d] = pixels[s] ?? 0; rgba[d + 1] = pixels[s + sampleBytes] ?? 0;
        rgba[d + 2] = pixels[s + sampleBytes * 2] ?? 0; rgba[d + 3] = pixels[s + sampleBytes * 3] ?? 255;
      }
    }
  }
  return { width, height, data: rgba };
}
