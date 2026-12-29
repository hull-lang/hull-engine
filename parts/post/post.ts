// Depth-aware full-screen post-process pass compiled from `parts/post/post.hull?render`.
// Supports Sobel depth/luma ink outlines, threshold bloom, pixel-grid quantization, vignette,
// and hit-flash / shake impulse driven by `Camera.shake` (zero `.wgsl`, 0/0/0 GPU leaks).

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import rawPostShader, {
  ENTRY_BINDINGS as RAW_POST_BINDINGS,
  ENTRY_POINTS as RAW_POST_POINTS,
  GPU_TABLES as RAW_POST_TABLES,
  STRUCT_SIZES as RAW_POST_SIZES,
} from "./post.hull?render";

export const postShader: string = rawPostShader;
export const POST_ENTRY_POINTS: { readonly vs_post: "vs_post"; readonly fs_post: "fs_post" } = RAW_POST_POINTS;
export const POST_ENTRY_BINDINGS: { readonly vs_post: ShaderBindingMap; readonly fs_post: ShaderBindingMap } = RAW_POST_BINDINGS;
export const POST_MAX_PIXELS: number = RAW_POST_TABLES.PostColorBuf.capacity;

/** Clamps `(width, height)` proportionally so its 256B-aligned row stride fits inside `PostColorBuf.cap` (safe on 4K/5K Retina). */
export function clampPostResolution(width: number, height: number, maxPixels: number = POST_MAX_PIXELS): readonly [number, number] {
  const safeMax = Number.isFinite(maxPixels)
    ? Math.min(POST_MAX_PIXELS, Math.max(64, Math.floor(maxPixels)))
    : POST_MAX_PIXELS;
  const origW = Number.isFinite(width) ? Math.max(1, Math.floor(width)) : 1;
  const origH = Number.isFinite(height) ? Math.max(1, Math.floor(height)) : 1;
  const fits = (cw: number, ch: number): boolean => (Math.ceil((cw * 4) / 256) * 64) * ch <= safeMax;
  if (fits(origW, origH)) return [origW, origH];
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 32; i++) {
    const mid = (lo + hi) * 0.5;
    const cw = Math.max(1, Math.floor(origW * mid));
    const ch = Math.max(1, Math.floor(origH * mid));
    if (fits(cw, ch)) lo = mid;
    else hi = mid;
  }
  return [Math.max(1, Math.floor(origW * lo)), Math.max(1, Math.floor(origH * lo))];
}

export interface PostFxParams {
  readonly outlineStrength?: number;
  readonly outlineDepthThreshold?: number;
  readonly outlineLumaThreshold?: number;
  readonly bloomStrength?: number;
  readonly bloomThreshold?: number;
  readonly pixelSize?: number;
  readonly vignetteStrength?: number;
  readonly hitFlash?: number;
}

export interface PostPassOptions {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly defaults?: PostFxParams;
  readonly label?: string;
}

export interface PostEncodeOptions {
  /** Offscreen color texture (rgba8unorm / bgra8unorm, must include COPY_SRC usage). */
  readonly colorTexture: GPUTexture;
  /** Optional offscreen depth32float texture (must include COPY_SRC usage) for depth Sobel outlines. */
  readonly depthTexture?: GPUTexture;
  readonly targetView: GPUTextureView;
  readonly width: number;
  readonly height: number;
  readonly params?: PostFxParams;
  /** Directly feed `prog.tables.Camera.shake[0]` to drive screen shake + vignette/chromatic impulse. */
  readonly shake?: number;
  readonly timeSec?: number;
}

export interface PostPass {
  readonly disposed: boolean;
  encode(encoder: GPUCommandEncoder, opts: PostEncodeOptions): void;
  dispose(): void;
}

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

/** Creates a transactional full-screen depth-aware post-process pass with 0/0/0 GPU leaks. */
export function createPostPass(opts: PostPassOptions): PostPass {
  const { device } = opts;
  const tag = opts.label ?? "parts-post";
  const cTbl = RAW_POST_TABLES.PostColorBuf;
  const dTbl = RAW_POST_TABLES.PostDepthBuf;

  const owned: GPUBuffer[] = [];
  let uniformBuf: GPUBuffer, colorBuf: GPUBuffer, depthBuf: GPUBuffer;
  let pipeline: GPURenderPipeline, bindGroup: GPUBindGroup;

  try {
    uniformBuf = device.createBuffer({ label: `${tag}-u`, size: RAW_POST_SIZES.PostUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(uniformBuf);
    colorBuf = device.createBuffer({ label: `${tag}-color-buf`, size: cTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    owned.push(colorBuf);
    depthBuf = device.createBuffer({ label: `${tag}-depth-buf`, size: dTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    owned.push(depthBuf);

    device.queue.writeBuffer(colorBuf, 0, new Uint32Array([cTbl.capacity, 0]));
    device.queue.writeBuffer(depthBuf, 0, new Uint32Array([dTbl.capacity, 0]));

    const module = device.createShaderModule({ label: `${tag}-shader`, code: postShader });
    pipeline = device.createRenderPipeline({
      label: `${tag}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: POST_ENTRY_POINTS.vs_post },
      fragment: { module, entryPoint: POST_ENTRY_POINTS.fs_post, targets: [{ format: opts.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });

    bindGroup = createRenderBindGroup(device, pipeline, POST_ENTRY_BINDINGS.vs_post, POST_ENTRY_BINDINGS.fs_post, 0, {
      _tbl_PostUniforms: uniformBuf,
      _tbl_PostColorBuf: colorBuf,
      _tbl_PostDepthBuf: depthBuf,
    }, { label: `${tag}-bg` });
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) { try { owned[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  const defaults = opts.defaults ?? {};
  const uScratch = new Float32Array(16);
  const usedEncoders = new WeakSet<GPUCommandEncoder>();
  let disposed = false;

  return {
    get disposed() { return disposed; },
    encode(encoder, eOpts) {
      if (disposed) throw new Error("PostPass has been disposed");
      if (usedEncoders.has(encoder)) {
        throw new Error("PostPass.encode() called twice on the same GPUCommandEncoder; submit between post passes");
      }
      usedEncoders.add(encoder);

      const fmt = eOpts.colorTexture.format;
      const isBgra = fmt === "bgra8unorm" || fmt === "bgra8unorm-srgb";
      if (!isBgra && fmt !== "rgba8unorm" && fmt !== "rgba8unorm-srgb") {
        throw new Error(`PostPass: colorTexture format "${fmt}" must be rgba8unorm(-srgb) or bgra8unorm(-srgb)`);
      }
      const w = Math.max(1, Math.floor(eOpts.width));
      const h = Math.max(1, Math.floor(eOpts.height));
      const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
      const rowStride = bytesPerRow >>> 2;
      if (rowStride * h > cTbl.capacity) {
        throw new RangeError(`PostPass frame ${w}x${h} (stride=${rowStride}) exceeds PostColorBuf.cap (${cTbl.capacity})`);
      }

      encoder.copyTextureToBuffer(
        { texture: eOpts.colorTexture },
        { buffer: colorBuf, offset: cTbl.columns.rgba.relOffset, bytesPerRow, rowsPerImage: h },
        { width: w, height: h, depthOrArrayLayers: 1 },
      );

      const hasDepth = eOpts.depthTexture !== undefined;
      if (hasDepth && eOpts.depthTexture) {
        if (eOpts.depthTexture.format !== "depth32float") {
          throw new Error(`PostPass: depthTexture format "${eOpts.depthTexture.format}" must be "depth32float"`);
        }
        if (rowStride * h > dTbl.capacity) {
          throw new RangeError(`PostPass depth ${w}x${h} exceeds PostDepthBuf.cap (${dTbl.capacity})`);
        }
        encoder.copyTextureToBuffer(
          { texture: eOpts.depthTexture, aspect: "depth-only" },
          { buffer: depthBuf, offset: dTbl.columns.depth.relOffset, bytesPerRow, rowsPerImage: h },
          { width: w, height: h, depthOrArrayLayers: 1 },
        );
      }

      const p = eOpts.params ?? {};
      // PostUniformsUniform alphabetical: fx0 @ 0..3, fx1 @ 4..7, fx2 @ 8..11, size0 @ 12..15.
      uScratch[0] = p.outlineStrength ?? defaults.outlineStrength ?? 0;
      uScratch[1] = p.outlineDepthThreshold ?? defaults.outlineDepthThreshold ?? 0.01;
      uScratch[2] = p.outlineLumaThreshold ?? defaults.outlineLumaThreshold ?? 0.35;
      uScratch[3] = p.bloomStrength ?? defaults.bloomStrength ?? 0;
      uScratch[4] = p.bloomThreshold ?? defaults.bloomThreshold ?? 0.75;
      uScratch[5] = p.pixelSize ?? defaults.pixelSize ?? 1;
      uScratch[6] = p.vignetteStrength ?? defaults.vignetteStrength ?? 0;
      uScratch[7] = p.hitFlash ?? defaults.hitFlash ?? 0;
      uScratch[8] = Math.max(0, eOpts.shake ?? 0);
      uScratch[9] = eOpts.timeSec ?? 0;
      uScratch[10] = isBgra ? 1.0 : 0.0;
      uScratch[11] = hasDepth ? 1.0 : 0.0;
      const targetIsSrgb = opts.format.endsWith("-srgb");
      uScratch[12] = w; uScratch[13] = h; uScratch[14] = rowStride; uScratch[15] = targetIsSrgb ? 1.0 : 0.0;
      device.queue.writeBuffer(uniformBuf, 0, uScratch.buffer, uScratch.byteOffset, uScratch.byteLength);

      const pass = encoder.beginRenderPass({
        label: `${tag}-pass`,
        colorAttachments: [{ view: eOpts.targetView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3, 1, 0, 0);
      pass.end();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (let i = owned.length - 1; i >= 0; i--) owned[i]?.destroy();
    },
  };
}
