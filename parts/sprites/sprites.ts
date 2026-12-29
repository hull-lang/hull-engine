// GPU-instanced batched 2D & 2.5D sprite + tilemap renderer compiled from `parts/sprites/sprites.hull?render`.
// Supports ortho2d, 2.5D billboard/upright sprites, normal-map relighting with `SceneUniforms` + `Lights[64]`,
// transactional init rollback, and 0/0/0 GPU leaks.

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import type { DecodedRgbaImage } from "../../core/mesh/textures.ts";
import { SCENE_UNIFORMS_FLOATS, writeSceneUniforms, type SceneEnvironment } from "../../core/scene/environment.ts";
import { createLightBank, type LightBank } from "../lighting/lights.ts";
import type { SpriteInstance } from "./anim.ts";
import rawSpriteShader, {
  ENTRY_BINDINGS as RAW_SPRITE_BINDINGS,
  ENTRY_POINTS as RAW_SPRITE_POINTS,
  GPU_TABLES as RAW_SPRITE_TABLES,
  STRUCT_SIZES as RAW_SPRITE_SIZES,
} from "./sprites.hull?render";

export const spriteShader: string = rawSpriteShader;
export const SPRITE_ENTRY_POINTS: { readonly vs_sprites: "vs_sprites"; readonly fs_sprites: "fs_sprites" } = RAW_SPRITE_POINTS;
export const SPRITE_ENTRY_BINDINGS: { readonly vs_sprites: ShaderBindingMap; readonly fs_sprites: ShaderBindingMap } = RAW_SPRITE_BINDINGS;

export type SpriteRenderMode = "2d" | "billboard" | "upright";

export interface SpritePassOptions {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly lightBank?: LightBank;
  readonly mode?: SpriteRenderMode;
  readonly useLighting?: boolean;
  readonly alphaCutoff?: number;
  readonly msaaCount?: 1 | 4;
  readonly depthFormat?: GPUTextureFormat;
  readonly depthWrite?: boolean;
  readonly encodeSrgb?: boolean;
  readonly label?: string;
}

export interface SpritePass {
  readonly spriteCount: number;
  readonly capacity: number;
  readonly layerCount: number;
  readonly disposed: boolean;
  addAtlasLayer(image: DecodedRgbaImage, opts?: { readonly srgb?: boolean }): number;
  uploadSprites(sprites: readonly SpriteInstance[]): number;
  update(env: SceneEnvironment, camBasis?: Float32Array, opts?: { readonly mode?: SpriteRenderMode; readonly useLighting?: boolean }): void;
  draw(pass: GPURenderPassEncoder): void;
  dispose(): void;
}

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

const MODE_IDS: Readonly<Record<SpriteRenderMode, number>> = { "2d": 0, billboard: 1, upright: 2 };

/** Creates a transactional GPU-instanced 2D/2.5D sprite & tilemap render pass with 0/0/0 leaks. */
export function createSpritePass(opts: SpritePassOptions): SpritePass {
  const { device } = opts;
  const tag = opts.label ?? "parts-sprites";
  const spTbl = RAW_SPRITE_TABLES.Sprites;
  const layTbl = RAW_SPRITE_TABLES.SpriteTexLayers;
  const texTbl = RAW_SPRITE_TABLES.SpriteTexels;
  const encodeSrgb = opts.encodeSrgb ?? !opts.format.endsWith("-srgb");

  const ownedBufs: GPUBuffer[] = [];
  let ownedLights: LightBank | null = null;
  let sceneBuf: GPUBuffer, frameBuf: GPUBuffer, spritesBuf: GPUBuffer, layersBuf: GPUBuffer, texelsBuf: GPUBuffer;
  let pipeline: GPURenderPipeline, bindGroup: GPUBindGroup;
  let lightBank: LightBank;

  try {
    sceneBuf = device.createBuffer({ label: `${tag}-scene-u`, size: RAW_SPRITE_SIZES.SceneUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    ownedBufs.push(sceneBuf);
    frameBuf = device.createBuffer({ label: `${tag}-frame-u`, size: RAW_SPRITE_SIZES.SpriteFrameUUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    ownedBufs.push(frameBuf);
    spritesBuf = device.createBuffer({ label: `${tag}-sprites`, size: spTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    ownedBufs.push(spritesBuf);
    layersBuf = device.createBuffer({ label: `${tag}-layers`, size: layTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    ownedBufs.push(layersBuf);
    texelsBuf = device.createBuffer({ label: `${tag}-texels`, size: texTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    ownedBufs.push(texelsBuf);

    if (opts.lightBank) {
      lightBank = opts.lightBank;
    } else {
      ownedLights = createLightBank(device, { label: `${tag}-default-lights` });
      lightBank = ownedLights;
    }

    const module = device.createShaderModule({ label: `${tag}-shader`, code: spriteShader });
    pipeline = device.createRenderPipeline({
      label: `${tag}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: SPRITE_ENTRY_POINTS.vs_sprites },
      fragment: {
        module,
        entryPoint: SPRITE_ENTRY_POINTS.fs_sprites,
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
        ? { depthStencil: { format: opts.depthFormat, depthWriteEnabled: opts.depthWrite ?? true, depthCompare: "less-equal" } }
        : {}),
      multisample: { count: opts.msaaCount ?? 1 },
    });

    bindGroup = createRenderBindGroup(device, pipeline, SPRITE_ENTRY_BINDINGS.vs_sprites, SPRITE_ENTRY_BINDINGS.fs_sprites, 0, {
      _tbl_SceneUniforms: sceneBuf,
      _tbl_SpriteFrameU: frameBuf,
      _tbl_Sprites: spritesBuf,
      _tbl_SpriteTexLayers: layersBuf,
      _tbl_SpriteTexels: texelsBuf,
      _tbl_Lights: lightBank.buffer,
    }, { label: `${tag}-bg` });
  } catch (err) {
    ownedLights?.dispose();
    for (let i = ownedBufs.length - 1; i >= 0; i--) { try { ownedBufs[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  device.queue.writeBuffer(spritesBuf, 0, new Uint32Array([spTbl.capacity, 0]));
  device.queue.writeBuffer(layersBuf, 0, new Uint32Array([layTbl.capacity, 0]));
  device.queue.writeBuffer(texelsBuf, 0, new Uint32Array([texTbl.capacity, 0]));

  const stagingBuf = new ArrayBuffer(spTbl.byteLength);
  const stagingF32 = new Float32Array(stagingBuf);
  const stagingHdr = new Uint32Array(stagingBuf, 0, 2);
  stagingHdr[0] = spTbl.capacity >>> 0;
  const posBase = spTbl.columns.pos_rot.relOffset >>> 2;
  const szBase = spTbl.columns.size_layer.relOffset >>> 2;
  const tintBase = spTbl.columns.tint.relOffset >>> 2;
  const uvBase = spTbl.columns.uv_rect.relOffset >>> 2;

  const sceneScratch = new Float32Array(SCENE_UNIFORMS_FLOATS);
  const frameScratch = new Float32Array(12);
  const u1 = new Uint32Array(1);
  let mode: SpriteRenderMode = opts.mode ?? "2d";
  let useLighting = opts.useLighting ?? false;
  const alphaCutoff = opts.alphaCutoff ?? 0.05;
  let spriteCount = 0, layerCount = 0, texelCursor = 0;
  let disposed = false;

  return {
    get spriteCount() { return spriteCount; },
    capacity: spTbl.capacity,
    get layerCount() { return layerCount; },
    get disposed() { return disposed; },
    addAtlasLayer(image, lOpts = {}) {
      if (disposed) throw new Error("SpritePass has been disposed");
      const pixels = image.width * image.height;
      if (image.width <= 0 || image.height <= 0 || image.data.byteLength < pixels * 4) {
        throw new RangeError(`Invalid sprite RGBA image (${image.width}x${image.height})`);
      }
      if (layerCount >= layTbl.capacity) throw new RangeError(`SpriteTexLayers capacity (${layTbl.capacity}) exceeded`);
      if (texelCursor + pixels > texTbl.capacity) throw new RangeError(`SpriteTexels capacity (${texTbl.capacity}) exceeded`);
      const id = layerCount++;
      const offset = texelCursor;
      texelCursor += pixels;
      u1[0] = (lOpts.srgb !== false ? 1 : 0) >>> 0; device.queue.writeBuffer(layersBuf, layTbl.columns.layer_flags.relOffset + id * 4, u1);
      u1[0] = image.height >>> 0; device.queue.writeBuffer(layersBuf, layTbl.columns.tex_height.relOffset + id * 4, u1);
      u1[0] = image.width >>> 0; device.queue.writeBuffer(layersBuf, layTbl.columns.tex_width.relOffset + id * 4, u1);
      u1[0] = offset >>> 0; device.queue.writeBuffer(layersBuf, layTbl.columns.texel_offset.relOffset + id * 4, u1);
      device.queue.writeBuffer(texelsBuf, texTbl.columns.rgba.relOffset + offset * 4, image.data.buffer, image.data.byteOffset, pixels * 4);
      return id;
    },
    uploadSprites(sprites) {
      if (disposed) throw new Error("SpritePass has been disposed");
      const n = Math.min(sprites.length, spTbl.capacity);
      for (let i = 0; i < n; i++) {
        const s = sprites[i];
        if (!s) continue;
        const o = i * 4;
        stagingF32[posBase + o] = s.position[0]; stagingF32[posBase + o + 1] = s.position[1];
        stagingF32[posBase + o + 2] = s.position[2]; stagingF32[posBase + o + 3] = s.rotation ?? 0;
        stagingF32[szBase + o] = s.width; stagingF32[szBase + o + 1] = s.height;
        stagingF32[szBase + o + 2] = s.diffuseLayer; stagingF32[szBase + o + 3] = s.normalLayer ?? -1;
        const t = s.tint ?? [1, 1, 1, 1];
        stagingF32[tintBase + o] = t[0]; stagingF32[tintBase + o + 1] = t[1]; stagingF32[tintBase + o + 2] = t[2]; stagingF32[tintBase + o + 3] = t[3];
        const uv = s.uvRect ?? [0, 0, 1, 1];
        stagingF32[uvBase + o] = uv[0]; stagingF32[uvBase + o + 1] = uv[1]; stagingF32[uvBase + o + 2] = uv[2]; stagingF32[uvBase + o + 3] = uv[3];
      }
      spriteCount = n;
      if (n > 0) {
        const slice = n * 16;
        device.queue.writeBuffer(spritesBuf, spTbl.columns.pos_rot.relOffset, stagingBuf, spTbl.columns.pos_rot.relOffset, slice);
        device.queue.writeBuffer(spritesBuf, spTbl.columns.size_layer.relOffset, stagingBuf, spTbl.columns.size_layer.relOffset, slice);
        device.queue.writeBuffer(spritesBuf, spTbl.columns.tint.relOffset, stagingBuf, spTbl.columns.tint.relOffset, slice);
        device.queue.writeBuffer(spritesBuf, spTbl.columns.uv_rect.relOffset, stagingBuf, spTbl.columns.uv_rect.relOffset, slice);
      }
      return n;
    },
    update(env, camBasis, uOpts) {
      if (disposed) return;
      if (uOpts?.mode !== undefined) mode = uOpts.mode;
      if (uOpts?.useLighting !== undefined) useLighting = uOpts.useLighting;
      writeSceneUniforms(sceneScratch, env);
      device.queue.writeBuffer(sceneBuf, 0, sceneScratch.buffer, sceneScratch.byteOffset, sceneScratch.byteLength);
      // SpriteFrameUUniform alphabetical: cam_right @ 0..3, cam_up @ 4..7, flags0 @ 8..11.
      frameScratch[0] = camBasis?.[0] ?? 1; frameScratch[1] = camBasis?.[1] ?? 0; frameScratch[2] = camBasis?.[2] ?? 0; frameScratch[3] = MODE_IDS[mode];
      frameScratch[4] = camBasis?.[3] ?? 0; frameScratch[5] = camBasis?.[4] ?? 1; frameScratch[6] = camBasis?.[5] ?? 0; frameScratch[7] = lightBank.lightCount;
      frameScratch[8] = encodeSrgb ? 1.0 : 0.0; frameScratch[9] = useLighting ? 1.0 : 0.0; frameScratch[10] = alphaCutoff; frameScratch[11] = 0;
      device.queue.writeBuffer(frameBuf, 0, frameScratch.buffer, frameScratch.byteOffset, frameScratch.byteLength);
    },
    draw(pass) {
      if (disposed || spriteCount <= 0) return;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(6, spriteCount, 0, 0);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      ownedLights?.dispose(); ownedLights = null;
      for (let i = ownedBufs.length - 1; i >= 0; i--) ownedBufs[i]?.destroy();
    },
  };
}
