// Single-draw instanced SDF 2D HUD & built-in 8x8 bitmap text pass compiled from `parts/ui/hud.hull?render`.
// Zero external deps, zero texture bindings, works identically in browsers & headless Dawn VQA (0/0/0 leaks).

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import { buildHudFontAtlas } from "./font.ts";
import rawHudShader, {
  ENTRY_BINDINGS as RAW_HUD_BINDINGS,
  ENTRY_POINTS as RAW_HUD_POINTS,
  GPU_TABLES as RAW_HUD_TABLES,
  STRUCT_SIZES as RAW_HUD_SIZES,
} from "./hud.hull?render";

export const hudShader: string = rawHudShader;
export const HUD_ENTRY_POINTS: { readonly vs_hud: "vs_hud"; readonly fs_hud: "fs_hud" } = RAW_HUD_POINTS;
export const HUD_ENTRY_BINDINGS: { readonly vs_hud: ShaderBindingMap; readonly fs_hud: ShaderBindingMap } = RAW_HUD_BINDINGS;

export type HudColor = readonly [number, number, number, number];

export interface HudPassOptions {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly msaaCount?: 1 | 4;
  readonly depthFormat?: GPUTextureFormat;
  readonly encodeSrgb?: boolean;
  readonly label?: string;
}

export interface HudRectOptions {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly fill: HudColor;
  readonly border?: HudColor;
  readonly cornerRadius?: number;
  readonly borderWidth?: number;
}

export interface HudProgressBarOptions {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly value: number;
  readonly fill: HudColor;
  readonly background: HudColor;
  readonly cornerRadius?: number;
}

export interface HudCircleOptions {
  readonly cx: number;
  readonly cy: number;
  readonly radius: number;
  readonly fill: HudColor;
  readonly border?: HudColor;
  readonly borderWidth?: number;
}

export interface HudTextOptions {
  readonly color?: HudColor;
  readonly scale?: number;
  readonly letterSpacing?: number;
}

export interface HudPass {
  readonly quadCount: number;
  readonly capacity: number;
  readonly disposed: boolean;
  clear(): void;
  addRect(opts: HudRectOptions): boolean;
  addProgressBar(opts: HudProgressBarOptions): boolean;
  addCircle(opts: HudCircleOptions): boolean;
  addText(text: string, x: number, y: number, opts?: HudTextOptions): number;
  flush(screenWidth: number, screenHeight: number, timeSec?: number): void;
  draw(pass: GPURenderPassEncoder): void;
  dispose(): void;
}

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

/** Creates a transactional single-draw SDF 2D HUD + bitmap text render pass with 0/0/0 leaks. */
export function createHudPass(opts: HudPassOptions): HudPass {
  const { device } = opts;
  const tag = opts.label ?? "parts-ui-hud";
  const qTbl = RAW_HUD_TABLES.HudQuads;
  const fTbl = RAW_HUD_TABLES.HudFontGlyphs;
  const encodeSrgb = opts.encodeSrgb ?? !opts.format.endsWith("-srgb");

  const owned: GPUBuffer[] = [];
  let uniformBuf: GPUBuffer, quadsBuf: GPUBuffer, fontBuf: GPUBuffer;
  let pipeline: GPURenderPipeline, bindGroup: GPUBindGroup;

  try {
    uniformBuf = device.createBuffer({ label: `${tag}-u`, size: RAW_HUD_SIZES.HudUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(uniformBuf);
    quadsBuf = device.createBuffer({ label: `${tag}-quads`, size: qTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    owned.push(quadsBuf);
    fontBuf = device.createBuffer({ label: `${tag}-font`, size: fTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    owned.push(fontBuf);

    const atlas = buildHudFontAtlas();
    device.queue.writeBuffer(fontBuf, 0, new Uint32Array([fTbl.capacity, 0]));
    device.queue.writeBuffer(fontBuf, fTbl.columns.hi.relOffset, atlas.hi.buffer, atlas.hi.byteOffset, atlas.hi.byteLength);
    device.queue.writeBuffer(fontBuf, fTbl.columns.lo.relOffset, atlas.lo.buffer, atlas.lo.byteOffset, atlas.lo.byteLength);
    device.queue.writeBuffer(quadsBuf, 0, new Uint32Array([qTbl.capacity, 0]));

    const module = device.createShaderModule({ label: `${tag}-shader`, code: hudShader });
    pipeline = device.createRenderPipeline({
      label: `${tag}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: HUD_ENTRY_POINTS.vs_hud },
      fragment: {
        module,
        entryPoint: HUD_ENTRY_POINTS.fs_hud,
        targets: [{
          format: opts.format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      ...(opts.depthFormat !== undefined
        ? { depthStencil: { format: opts.depthFormat, depthWriteEnabled: false, depthCompare: "always" } }
        : {}),
      multisample: { count: opts.msaaCount ?? 1 },
    });

    bindGroup = createRenderBindGroup(device, pipeline, HUD_ENTRY_BINDINGS.vs_hud, HUD_ENTRY_BINDINGS.fs_hud, 0, {
      _tbl_HudUniforms: uniformBuf,
      _tbl_HudQuads: quadsBuf,
      _tbl_HudFontGlyphs: fontBuf,
    }, { label: `${tag}-bg` });
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) { try { owned[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  const stagingBuf = new ArrayBuffer(qTbl.byteLength);
  const stagingF32 = new Float32Array(stagingBuf);
  const bBase = qTbl.columns.border_color.relOffset >>> 2;
  const fBase = qTbl.columns.fill_color.relOffset >>> 2;
  const pBase = qTbl.columns.params0.relOffset >>> 2;
  const rBase = qTbl.columns.rect.relOffset >>> 2;
  const uScratch = new Float32Array(4);
  let count = 0;
  let flushedCount = 0;
  let disposed = false;

  const pushQuad = (
    x: number, y: number, w: number, h: number,
    fill: HudColor, border: HudColor,
    kind: number, p1: number, p2: number, feather = 1.0,
  ): boolean => {
    if (disposed || count >= qTbl.capacity) return false;
    const o = count * 4;
    stagingF32[rBase + o] = x; stagingF32[rBase + o + 1] = y; stagingF32[rBase + o + 2] = w; stagingF32[rBase + o + 3] = h;
    stagingF32[fBase + o] = fill[0]; stagingF32[fBase + o + 1] = fill[1]; stagingF32[fBase + o + 2] = fill[2]; stagingF32[fBase + o + 3] = fill[3];
    stagingF32[bBase + o] = border[0]; stagingF32[bBase + o + 1] = border[1]; stagingF32[bBase + o + 2] = border[2]; stagingF32[bBase + o + 3] = border[3];
    stagingF32[pBase + o] = kind; stagingF32[pBase + o + 1] = p1; stagingF32[pBase + o + 2] = p2; stagingF32[pBase + o + 3] = feather;
    count++;
    return true;
  };

  return {
    get quadCount() { return count; },
    capacity: qTbl.capacity,
    get disposed() { return disposed; },
    clear() { count = 0; },
    addRect(r) {
      return pushQuad(r.x, r.y, r.width, r.height, r.fill, r.border ?? r.fill, 0, r.cornerRadius ?? 0, r.borderWidth ?? 0);
    },
    addProgressBar(b) {
      return pushQuad(b.x, b.y, b.width, b.height, b.fill, b.background, 2, b.cornerRadius ?? 2, Math.max(0, Math.min(1, b.value)));
    },
    addCircle(c) {
      const d = c.radius * 2;
      return pushQuad(c.cx - c.radius, c.cy - c.radius, d, d, c.fill, c.border ?? c.fill, 1, 0, c.borderWidth ?? 0);
    },
    addText(text, x, y, tOpts = {}) {
      const color = tOpts.color ?? [1, 1, 1, 1];
      const scale = Math.max(1, tOpts.scale ?? 2);
      const stepX = 8 * scale + (tOpts.letterSpacing ?? scale);
      let cx = x, cy = y, emitted = 0;
      for (let i = 0; i < text.length; i++) {
        const code = text.charCodeAt(i);
        if (code === 10) { cx = x; cy += 10 * scale; continue; }
        if (code >= 32 && code < 128) {
          if (code !== 32 && pushQuad(cx, cy, 8 * scale, 8 * scale, color, color, 3, code, 0, 1)) emitted++;
        }
        cx += stepX;
      }
      return emitted;
    },
    flush(screenWidth, screenHeight, timeSec = 0) {
      if (disposed) return;
      uScratch[0] = Math.max(1, screenWidth);
      uScratch[1] = Math.max(1, screenHeight);
      uScratch[2] = encodeSrgb ? 1.0 : 0.0;
      uScratch[3] = timeSec;
      device.queue.writeBuffer(uniformBuf, 0, uScratch.buffer, uScratch.byteOffset, uScratch.byteLength);
      flushedCount = count;
      if (flushedCount > 0) {
        const slice = flushedCount * 16;
        device.queue.writeBuffer(quadsBuf, qTbl.columns.border_color.relOffset, stagingBuf, qTbl.columns.border_color.relOffset, slice);
        device.queue.writeBuffer(quadsBuf, qTbl.columns.fill_color.relOffset, stagingBuf, qTbl.columns.fill_color.relOffset, slice);
        device.queue.writeBuffer(quadsBuf, qTbl.columns.params0.relOffset, stagingBuf, qTbl.columns.params0.relOffset, slice);
        device.queue.writeBuffer(quadsBuf, qTbl.columns.rect.relOffset, stagingBuf, qTbl.columns.rect.relOffset, slice);
      }
    },
    draw(pass) {
      if (disposed || flushedCount <= 0) return;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(6, flushedCount, 0, 0);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (let i = owned.length - 1; i >= 0; i--) owned[i]?.destroy();
    },
  };
}
