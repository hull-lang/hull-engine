// Zero-dependency pure TypeScript RGBA8 -> PNG encoder (RFC 2083 + RFC 1950/1951 stored deflate).
// Browser, Bun, and Node safe with zero `node:*` imports.

const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
const MAX_STORED_BLOCK = 65535;
const ADLER_MOD = 65521;

const CRC32_TABLE = buildCrc32Table();

function buildCrc32Table(): Uint32Array {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
}

function crc32(bytes: Uint8Array, start: number, length: number): number {
  let c = 0xffffffff;
  const end = start + length;
  for (let i = start; i < end; i++) {
    const idx = (c ^ (bytes[i] ?? 0)) & 0xff;
    c = (CRC32_TABLE[idx] ?? 0) ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function writeU32BE(out: Uint8Array, offset: number, value: number): void {
  out[offset] = (value >>> 24) & 0xff;
  out[offset + 1] = (value >>> 16) & 0xff;
  out[offset + 2] = (value >>> 8) & 0xff;
  out[offset + 3] = value & 0xff;
}

function writeChunk(
  out: Uint8Array,
  offset: number,
  type0: number,
  type1: number,
  type2: number,
  type3: number,
  payload: Uint8Array,
): number {
  const len = payload.byteLength;
  writeU32BE(out, offset, len);
  out[offset + 4] = type0;
  out[offset + 5] = type1;
  out[offset + 6] = type2;
  out[offset + 7] = type3;
  out.set(payload, offset + 8);
  const crc = crc32(out, offset + 4, 4 + len);
  writeU32BE(out, offset + 8 + len, crc);
  return offset + 12 + len;
}

function encodeZlibStored(raw: Uint8Array): Uint8Array {
  const len = raw.byteLength;
  const blockCount = Math.max(1, Math.ceil(len / MAX_STORED_BLOCK));
  const out = new Uint8Array(2 + blockCount * 5 + len + 4);
  // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (no dict, FCHECK valid: 0x7801 % 31 === 0)
  out[0] = 0x78;
  out[1] = 0x01;

  let srcPos = 0;
  let dstPos = 2;
  let s1 = 1;
  let s2 = 0;

  for (let b = 0; b < blockCount; b++) {
    const remaining = len - srcPos;
    const blockLen = Math.min(MAX_STORED_BLOCK, remaining);
    const isFinal = b === blockCount - 1 ? 1 : 0;
    out[dstPos++] = isFinal;
    out[dstPos++] = blockLen & 0xff;
    out[dstPos++] = (blockLen >>> 8) & 0xff;
    const nlen = (~blockLen) & 0xffff;
    out[dstPos++] = nlen & 0xff;
    out[dstPos++] = (nlen >>> 8) & 0xff;

    for (let i = 0; i < blockLen; i++) {
      const byte = raw[srcPos++] ?? 0;
      out[dstPos++] = byte;
      s1 += byte;
      if (s1 >= ADLER_MOD) s1 -= ADLER_MOD;
      s2 += s1;
      if (s2 >= ADLER_MOD) s2 -= ADLER_MOD;
    }
  }

  const adler = ((s2 << 16) | s1) >>> 0;
  writeU32BE(out, dstPos, adler);
  return out;
}

/**
 * Encodes tightly-packed RGBA8 pixel bytes into a standards-compliant PNG byte buffer.
 * Uses pure TypeScript uncompressed zlib stored blocks so it works identically in browsers,
 * Bun, and Node with zero external or `node:*` dependencies.
 */
export function encodeRgbaPng(rgba: Uint8Array, width: number, height: number): Uint8Array {
  if (
    !Number.isInteger(width) || width < 1 || width > 0x7fffffff ||
    !Number.isInteger(height) || height < 1 || height > 0x7fffffff
  ) {
    throw new RangeError(`encodeRgbaPng: width and height must be integers in [1, 2^31-1] (got ${width}x${height})`);
  }
  const expectedBytes = width * height * 4;
  if (rgba.byteLength !== expectedBytes) {
    throw new RangeError(
      `encodeRgbaPng: expected ${expectedBytes} RGBA bytes for ${width}x${height}, got ${rgba.byteLength}`,
    );
  }

  const rowStride = width * 4;
  const filtered = new Uint8Array(height * (1 + rowStride));
  for (let y = 0; y < height; y++) {
    const dstRow = y * (1 + rowStride);
    filtered[dstRow] = 0; // Filter type 0 (None)
    filtered.set(rgba.subarray(y * rowStride, (y + 1) * rowStride), dstRow + 1);
  }

  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, width);
  writeU32BE(ihdr, 4, height);
  ihdr[8] = 8; // Bit depth
  ihdr[9] = 6; // Color type: RGBA
  ihdr[10] = 0; // Compression: deflate
  ihdr[11] = 0; // Filter: adaptive
  ihdr[12] = 0; // Interlace: none

  const idat = encodeZlibStored(filtered);
  const empty = new Uint8Array(0);
  const totalBytes =
    PNG_SIGNATURE.byteLength +
    (12 + ihdr.byteLength) +
    (12 + idat.byteLength) +
    12;

  const png = new Uint8Array(totalBytes);
  png.set(PNG_SIGNATURE, 0);
  let cursor = PNG_SIGNATURE.byteLength;
  cursor = writeChunk(png, cursor, 73, 72, 68, 82, ihdr); // IHDR
  cursor = writeChunk(png, cursor, 73, 68, 65, 84, idat); // IDAT
  writeChunk(png, cursor, 73, 69, 78, 68, empty);         // IEND
  return png;
}
