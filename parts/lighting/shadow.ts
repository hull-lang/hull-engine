// Single-pass texel-snapped directional shadow map (`depth32float`, PCF 3x3) compiled from
// `parts/lighting/shadow.hull?render` (zero hand-written `.wgsl`, transactional 0/0/0 GPU leaks).

import { createShaderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import { findMeshDescriptor, type MegaBufBuildResult, type MegaBufMeshDesc } from "../../core/mesh/codec.ts";
import { HULL_LAYOUT as SLAB_LAYOUT } from "../../core/slab.hull?wasm";
import { bakeMegaBufGlobalIndices } from "../pbr/tex_pack.ts";
import { computeTexelSnappedLightViewProj, type TexelSnapShadowOptions } from "./shadow_math.ts";
export { computeTexelSnappedLightViewProj, type TexelSnapShadowOptions } from "./shadow_math.ts";
import rawShadowShader, {
  ENTRY_BINDINGS as RAW_SHADOW_BINDINGS,
  ENTRY_POINTS as RAW_SHADOW_POINTS,
  GPU_TABLES as RAW_SHADOW_TABLES,
  STRUCT_SIZES as RAW_SHADOW_SIZES,
} from "./shadow.hull?render";

export const shadowShader: string = rawShadowShader;
export const SHADOW_ENTRY_POINTS: { readonly vs_shadow: "vs_shadow"; readonly vs_shadow_skinned: "vs_shadow_skinned" } = {
  vs_shadow: RAW_SHADOW_POINTS.vs_shadow,
  vs_shadow_skinned: RAW_SHADOW_POINTS.vs_shadow_skinned,
};
export const SHADOW_ENTRY_BINDINGS: { readonly vs_shadow: ShaderBindingMap; readonly vs_shadow_skinned: ShaderBindingMap } = {
  vs_shadow: RAW_SHADOW_BINDINGS.vs_shadow,
  vs_shadow_skinned: RAW_SHADOW_BINDINGS.vs_shadow_skinned,
};

export interface ShadowDrawItem {
  readonly mesh: MegaBufMeshDesc | string;
  readonly instanceCount?: number;
  readonly firstInstance?: number;
}

export interface ShadowPassOptions {
  readonly device: GPUDevice;
  readonly megaBuf: MegaBufBuildResult;
  readonly transformsBuffer?: GPUBuffer;
  readonly boneMatsBuffer?: GPUBuffer;
  readonly skinned?: boolean;
  readonly mapSize?: number;
  readonly depthBias?: number;
  readonly normalBias?: number;
  readonly allowReadback?: boolean;
  readonly label?: string;
}

export interface ShadowUpdateOptions extends Omit<TexelSnapShadowOptions, "mapSize"> {
  readonly depthBias?: number;
  readonly normalBias?: number;
  /** Render interpolation alpha in [0, 1] matching PbrMeshPass / LitPbrMeshPass (default 1.0). */
  readonly alpha?: number;
  /** When true, casts shadows even for transforms with flags == 0 (matching materialOverride >= 0). */
  readonly forceVisible?: boolean;
}

export interface ShadowPass {
  readonly mapSize: number;
  readonly depthTexture: GPUTexture;
  readonly depthView: GPUTextureView;
  readonly depthBuffer: GPUBuffer;
  readonly uniformBuffer: GPUBuffer;
  readonly lightViewProj: Float32Array;
  readonly disposed: boolean;
  update(opts: ShadowUpdateOptions): void;
  encode(encoder: GPUCommandEncoder, draws: readonly ShadowDrawItem[]): void;
  dispose(): void;
}

const BUF_COPY_SRC = 0x0004;
const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;
const TEX_COPY_SRC = 0x01;
const TEX_TEXTURE_BINDING = 0x04;
const TEX_RENDER_ATTACHMENT = 0x10;

function writeIdentityTransform(device: GPUDevice, buf: GPUBuffer): void {
  const tf = SLAB_LAYOUT.tables.Transforms;
  device.queue.writeBuffer(buf, 0, new Uint32Array([1, 0, 0, 0]));
  device.queue.writeBuffer(buf, tf.columns.scale.offset - tf.baseOffset, new Float32Array([1.0]));
  device.queue.writeBuffer(buf, tf.columns.flags.offset - tf.baseOffset, new Uint32Array([1]));
}

/** Creates a transactional single-pass `depth32float` directional shadow map pass with 0/0/0 leaks. */
export function createShadowPass(opts: ShadowPassOptions): ShadowPass {
  const { device, megaBuf } = opts;
  const tag = opts.label ?? "parts-lighting-shadow";
  const skinned = opts.skinned === true;
  if (skinned && (!opts.boneMatsBuffer || !megaBuf.joints || !megaBuf.weights)) {
    throw new Error("createShadowPass: skinned=true requires boneMatsBuffer and MegaBuf joints/weights");
  }
  const mapSize = Math.max(64, Math.min(2048, Math.floor(opts.mapSize ?? 2048)));
  const bytesPerRow = Math.ceil((mapSize * 4) / 256) * 256;
  const rowStrideFloats = bytesPerRow >>> 2;
  const sbufTbl = RAW_SHADOW_TABLES.ShadowDepthBuf;
  if (rowStrideFloats * mapSize > sbufTbl.capacity) {
    throw new RangeError(`Shadow map ${mapSize}x${mapSize} (stride=${rowStrideFloats}) exceeds ShadowDepthBuf.cap (${sbufTbl.capacity})`);
  }
  const mv = RAW_SHADOW_TABLES.PbrMeshVerts;
  const mi = RAW_SHADOW_TABLES.PbrMeshIndices;
  const sv = RAW_SHADOW_TABLES.PbrSkinVerts;
  if (megaBuf.manifest.totalVertices > mv.capacity) {
    throw new RangeError(`MegaBuf vertices (${megaBuf.manifest.totalVertices}) exceed PbrMeshVerts.cap (${mv.capacity})`);
  }
  if (megaBuf.manifest.totalIndices > mi.capacity) {
    throw new RangeError(`MegaBuf indices (${megaBuf.manifest.totalIndices}) exceed PbrMeshIndices.cap (${mi.capacity})`);
  }

  const ownedBufs: GPUBuffer[] = [];
  const ownedTexs: GPUTexture[] = [];
  let uniformBuffer: GPUBuffer, depthBuffer: GPUBuffer, vertsBuf: GPUBuffer, indicesBuf: GPUBuffer, transformsBuf: GPUBuffer;
  let skinBuf: GPUBuffer | null = null;
  let depthTexture: GPUTexture, depthView: GPUTextureView;
  let pipeline: GPURenderPipeline, bindGroup: GPUBindGroup;

  try {
    uniformBuffer = device.createBuffer({ label: `${tag}-u`, size: RAW_SHADOW_SIZES.ShadowUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    ownedBufs.push(uniformBuffer);
    depthBuffer = device.createBuffer({
      label: `${tag}-depth-buf`,
      size: sbufTbl.byteLength,
      usage: BUF_STORAGE | BUF_COPY_DST | (opts.allowReadback === true ? BUF_COPY_SRC : 0),
    });
    ownedBufs.push(depthBuffer);
    vertsBuf = device.createBuffer({ label: `${tag}-verts`, size: mv.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    ownedBufs.push(vertsBuf);
    indicesBuf = device.createBuffer({ label: `${tag}-indices`, size: mi.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    ownedBufs.push(indicesBuf);

    device.queue.writeBuffer(depthBuffer, 0, new Uint32Array([sbufTbl.capacity, 0]));
    device.queue.writeBuffer(vertsBuf, 0, new Uint32Array([megaBuf.manifest.totalVertices >>> 0, 0]));
    if (megaBuf.positions.byteLength > 0) {
      device.queue.writeBuffer(vertsBuf, mv.columns.pos.relOffset, megaBuf.positions.buffer, megaBuf.positions.byteOffset, megaBuf.positions.byteLength);
    }
    device.queue.writeBuffer(indicesBuf, 0, new Uint32Array([megaBuf.manifest.totalIndices >>> 0, 0]));
    if (megaBuf.indices.byteLength > 0) {
      const baked = bakeMegaBufGlobalIndices(megaBuf);
      device.queue.writeBuffer(indicesBuf, mi.columns.idx.relOffset, baked.buffer, baked.byteOffset, baked.byteLength);
    }
    if (skinned && megaBuf.joints && megaBuf.weights) {
      skinBuf = device.createBuffer({ label: `${tag}-skin`, size: sv.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
      ownedBufs.push(skinBuf);
      device.queue.writeBuffer(skinBuf, 0, new Uint32Array([megaBuf.manifest.totalVertices >>> 0, 0]));
      device.queue.writeBuffer(skinBuf, sv.columns.joints.relOffset, megaBuf.joints.buffer, megaBuf.joints.byteOffset, megaBuf.joints.byteLength);
      device.queue.writeBuffer(skinBuf, sv.columns.weights.relOffset, megaBuf.weights.buffer, megaBuf.weights.byteOffset, megaBuf.weights.byteLength);
    }

    if (opts.transformsBuffer) {
      transformsBuf = opts.transformsBuffer;
    } else {
      transformsBuf = device.createBuffer({ label: `${tag}-tf`, size: RAW_SHADOW_SIZES.TransformsSlab, usage: BUF_STORAGE | BUF_COPY_DST });
      ownedBufs.push(transformsBuf);
      writeIdentityTransform(device, transformsBuf);
    }

    depthTexture = device.createTexture({
      label: `${tag}-depth-tex`,
      size: [mapSize, mapSize, 1],
      format: "depth32float",
      usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC | TEX_TEXTURE_BINDING,
    });
    ownedTexs.push(depthTexture);
    depthView = depthTexture.createView({ label: `${tag}-depth-view` });

    const vsEntry = skinned ? SHADOW_ENTRY_POINTS.vs_shadow_skinned : SHADOW_ENTRY_POINTS.vs_shadow;
    const vsBind = skinned ? SHADOW_ENTRY_BINDINGS.vs_shadow_skinned : SHADOW_ENTRY_BINDINGS.vs_shadow;
    const module = device.createShaderModule({ label: `${tag}-shader`, code: shadowShader });
    pipeline = device.createRenderPipeline({
      label: `${tag}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: vsEntry },
      primitive: { topology: "triangle-list", frontFace: "ccw", cullMode: "none" },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2.0 },
    });
    const bgRes: Record<string, GPUBindingResource> = {
      _tbl_ShadowUniforms: uniformBuffer,
      _tbl_Transforms: transformsBuf,
      _tbl_PbrMeshVerts: vertsBuf,
      _tbl_PbrMeshIndices: indicesBuf,
    };
    if (skinned && skinBuf && opts.boneMatsBuffer) {
      bgRes["_tbl_PbrSkinVerts"] = skinBuf;
      bgRes["_tbl_BoneMats"] = opts.boneMatsBuffer;
    }
    bindGroup = createShaderBindGroup(device, pipeline, vsBind, 0, bgRes, { label: `${tag}-bg` });
  } catch (err) {
    for (let i = ownedTexs.length - 1; i >= 0; i--) { try { ownedTexs[i]?.destroy(); } catch { /* rollback */ } }
    for (let i = ownedBufs.length - 1; i >= 0; i--) { try { ownedBufs[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  const lightViewProj = new Float32Array(16);
  const uScratch = new Float32Array(24);
  let depthBias = opts.depthBias ?? 0.002;
  let normalBias = opts.normalBias ?? 0.04;
  let disposed = false;

  const resolveMesh = (mesh: MegaBufMeshDesc | string): MegaBufMeshDesc => {
    if (typeof mesh !== "string") return mesh;
    const found = findMeshDescriptor(megaBuf.manifest, mesh);
    if (!found) throw new Error(`ShadowPass: unknown mesh "${mesh}" in MegaBuf`);
    return found;
  };

  return {
    mapSize, depthTexture, depthView, depthBuffer, uniformBuffer, lightViewProj,
    get disposed() { return disposed; },
    update(uOpts) {
      if (disposed) return;
      computeTexelSnappedLightViewProj(lightViewProj, { ...uOpts, mapSize });
      if (uOpts.depthBias !== undefined) depthBias = uOpts.depthBias;
      if (uOpts.normalBias !== undefined) normalBias = uOpts.normalBias;
      uScratch.set(lightViewProj, 0);
      uScratch[16] = mapSize; uScratch[17] = depthBias; uScratch[18] = normalBias; uScratch[19] = rowStrideFloats;
      uScratch[20] = Math.max(0, Math.min(1, uOpts.alpha ?? 1.0));
      uScratch[21] = uOpts.forceVisible === true ? 1.0 : 0.0;
      uScratch[22] = 0; uScratch[23] = 0;
      device.queue.writeBuffer(uniformBuffer, 0, uScratch.buffer, uScratch.byteOffset, uScratch.byteLength);
    },
    encode(encoder, draws) {
      if (disposed) return;
      const pass = encoder.beginRenderPass({
        label: `${tag}-pass`,
        colorAttachments: [],
        depthStencilAttachment: { view: depthView, depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "store" },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      for (const d of draws) {
        const desc = resolveMesh(d.mesh);
        const inst = d.instanceCount ?? 1;
        if (inst > 0) pass.draw(desc.indexCount, inst, desc.indexOffset, d.firstInstance ?? 0);
      }
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: depthTexture, aspect: "depth-only" },
        { buffer: depthBuffer, offset: sbufTbl.columns.depth.relOffset, bytesPerRow, rowsPerImage: mapSize },
        { width: mapSize, height: mapSize, depthOrArrayLayers: 1 },
      );
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (let i = ownedTexs.length - 1; i >= 0; i--) ownedTexs[i]?.destroy();
      for (let i = ownedBufs.length - 1; i >= 0; i--) ownedBufs[i]?.destroy();
    },
  };
}
