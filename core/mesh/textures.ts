// Embedded GLB texture decode & transactional WebGPU upload helpers for Albedo, Normal,
// and Packed ORM (R=AO, G=Roughness, B=Metallic) maps. Works in browsers and headless Dawn.

import type { GlbImageSlice } from "./glb_materials.ts";
import { decodePngToRgba, isPngSignature, type DecodedRgbaImage } from "./png_decode.ts";

export { decodePngToRgba, type DecodedRgbaImage };

const TEX_COPY_DST = 0x02;
const TEX_TEXTURE_BINDING = 0x04;

export type GlbRgbaTextureFormat = "rgba8unorm" | "rgba8unorm-srgb";

export interface UploadGlbTextureOptions {
  readonly format?: GlbRgbaTextureFormat;
  readonly mipmaps?: boolean;
  readonly usage?: GPUTextureUsageFlags;
  readonly label?: string;
  readonly sampler?: GPUSamplerDescriptor;
}

export interface UploadedGlbTexture {
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
  readonly sampler: GPUSampler;
  readonly width: number;
  readonly height: number;
  readonly format: GlbRgbaTextureFormat;
  readonly mipLevelCount: number;
  readonly disposed: boolean;
  dispose(): void;
}

const SRGB_TO_LIN = ((): Float32Array => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    lut[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  return lut;
})();

function linearToSrgbByte(lin: number): number {
  const cl = Math.max(0, Math.min(1, lin));
  const s = cl <= 0.0031308 ? cl * 12.92 : 1.055 * Math.pow(cl, 1 / 2.4) - 0.055;
  return Math.max(0, Math.min(255, Math.round(s * 255)));
}

/** Decodes an embedded GLB image slice (exact PNG decoder everywhere; createImageBitmap for JPEG/WebP in browsers). */
export async function decodeGlbImageToRgba(
  image: GlbImageSlice | Uint8Array,
  mimeType?: string,
): Promise<DecodedRgbaImage> {
  const bytes = image instanceof Uint8Array ? image : image.bytes;
  const mime = mimeType ?? (image instanceof Uint8Array ? "image/png" : image.mimeType);
  if (mime === "image/png" || isPngSignature(bytes)) {
    return decodePngToRgba(bytes);
  }
  if (typeof createImageBitmap === "function" && typeof OffscreenCanvas === "function") {
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const blob = new Blob([copy.buffer], { type: mime });
    const bmp = await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    try {
      const canvas = new OffscreenCanvas(bmp.width, bmp.height);
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Failed to acquire 2D context on OffscreenCanvas");
      ctx.drawImage(bmp, 0, 0);
      const imgData = ctx.getImageData(0, 0, bmp.width, bmp.height);
      return { width: bmp.width, height: bmp.height, data: new Uint8Array(imgData.data.buffer) };
    } finally {
      bmp.close();
    }
  }
  throw new Error(`Unsupported GLB image mimeType "${mime}" in headless runtime (PNG is supported natively)`);
}

function downsampleRgba2x(src: Uint8Array, w: number, h: number, isSrgb: boolean): DecodedRgbaImage {
  const nw = Math.max(1, w >>> 1);
  const nh = Math.max(1, h >>> 1);
  const dst = new Uint8Array(nw * nh * 4);
  for (let y = 0; y < nh; y++) {
    const sy0 = Math.min(h - 1, y * 2);
    const sy1 = Math.min(h - 1, sy0 + 1);
    for (let x = 0; x < nw; x++) {
      const sx0 = Math.min(w - 1, x * 2);
      const sx1 = Math.min(w - 1, sx0 + 1);
      const o00 = (sy0 * w + sx0) * 4;
      const o10 = (sy0 * w + sx1) * 4;
      const o01 = (sy1 * w + sx0) * 4;
      const o11 = (sy1 * w + sx1) * 4;
      const d = (y * nw + x) * 4;
      for (let c = 0; c < 3; c++) {
        if (isSrgb) {
          const avg =
            ((SRGB_TO_LIN[src[o00 + c] ?? 0] ?? 0) +
              (SRGB_TO_LIN[src[o10 + c] ?? 0] ?? 0) +
              (SRGB_TO_LIN[src[o01 + c] ?? 0] ?? 0) +
              (SRGB_TO_LIN[src[o11 + c] ?? 0] ?? 0)) * 0.25;
          dst[d + c] = linearToSrgbByte(avg);
        } else {
          dst[d + c] =
            ((src[o00 + c] ?? 0) + (src[o10 + c] ?? 0) + (src[o01 + c] ?? 0) + (src[o11 + c] ?? 0) + 2) >>> 2;
        }
      }
      dst[d + 3] =
        ((src[o00 + 3] ?? 255) + (src[o10 + 3] ?? 255) + (src[o01 + 3] ?? 255) + (src[o11 + 3] ?? 255) + 2) >>> 2;
    }
  }
  return { width: nw, height: nh, data: dst };
}

function isDecodedRgbaImage(v: GlbImageSlice | DecodedRgbaImage): v is DecodedRgbaImage {
  return "data" in v && "width" in v && "height" in v;
}

/** Uploads an embedded GLB image (or decoded RGBA buffer) into a WebGPU texture with transactional cleanup. */
export async function uploadGlbTexture(
  device: GPUDevice,
  source: GlbImageSlice | DecodedRgbaImage,
  opts: UploadGlbTextureOptions = {},
): Promise<UploadedGlbTexture> {
  const decoded = isDecodedRgbaImage(source) ? source : await decodeGlbImageToRgba(source);
  if (decoded.width <= 0 || decoded.height <= 0 || decoded.data.byteLength < decoded.width * decoded.height * 4) {
    throw new Error(`Invalid decoded RGBA image (${decoded.width}x${decoded.height}, ${decoded.data.byteLength}B)`);
  }
  const maxDim = device.limits?.maxTextureDimension2D ?? 8192;
  if (decoded.width > maxDim || decoded.height > maxDim) {
    throw new RangeError(
      `Texture dimensions ${decoded.width}x${decoded.height} exceed device.limits.maxTextureDimension2D (${maxDim})`,
    );
  }
  const format: GlbRgbaTextureFormat = opts.format ?? "rgba8unorm";
  const isSrgb = format === "rgba8unorm-srgb";
  const mipLevelCount = opts.mipmaps === true
    ? Math.floor(Math.log2(Math.max(decoded.width, decoded.height))) + 1
    : 1;
  const label = opts.label ?? (isDecodedRgbaImage(source) ? "glb-texture" : `glb-tex-${source.name}`);
  let texture: GPUTexture | null = null;
  let view: GPUTextureView;
  let sampler: GPUSampler;

  try {
    texture = device.createTexture({
      label,
      size: [decoded.width, decoded.height, 1],
      mipLevelCount,
      format,
      usage: opts.usage ?? (TEX_TEXTURE_BINDING | TEX_COPY_DST),
    });
    let cur = decoded;
    for (let mip = 0; mip < mipLevelCount; mip++) {
      device.queue.writeTexture(
        { texture, mipLevel: mip },
        cur.data.buffer,
        { offset: cur.data.byteOffset, bytesPerRow: cur.width * 4, rowsPerImage: cur.height },
        [cur.width, cur.height, 1],
      );
      if (mip + 1 < mipLevelCount) cur = downsampleRgba2x(cur.data, cur.width, cur.height, isSrgb);
    }
    view = texture.createView({ label: `${label}-view` });
    sampler = device.createSampler({
      label: `${label}-sampler`,
      magFilter: "linear",
      minFilter: "linear",
      mipmapFilter: mipLevelCount > 1 ? "linear" : "nearest",
      addressModeU: "repeat",
      addressModeV: "repeat",
      ...opts.sampler,
    });
  } catch (err) {
    try { texture?.destroy(); } catch { /* rollback */ }
    throw err;
  }

  const ownedTex = texture;
  let disposed = false;
  return {
    texture: ownedTex,
    view,
    sampler,
    width: decoded.width,
    height: decoded.height,
    format,
    mipLevelCount,
    get disposed() { return disposed; },
    dispose() {
      if (disposed) return;
      disposed = true;
      ownedTex.destroy();
    },
  };
}
