// Drop-in First-Principles PBR Mesh Render Pass compiled from `parts/pbr/mesh_pbr.hull?render`.
// Vertex-pulling MegaBuf + Transforms (+ optional CullVisible & BoneMats skinning),
// runtime Look Cartridge switching (pbr | toon | ps1 | pixel_25d), transactional init, 0/0/0 leaks.

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import { findMeshDescriptor, type MegaBufBuildResult, type MegaBufMeshDesc } from "../../core/mesh/codec.ts";
import {
  SCENE_UNIFORMS_FLOATS,
  writeSceneUniforms,
  type SceneEnvironment,
} from "../../core/scene/environment.ts";
import { HULL_LAYOUT as SLAB_LAYOUT } from "../../core/slab.hull?wasm";
import type { PbrMaterialBank } from "./material_bank.ts";
import rawPbrShader, {
  ENTRY_BINDINGS as RAW_PBR_ENTRY_BINDINGS,
  ENTRY_POINTS as RAW_PBR_ENTRY_POINTS,
  GPU_TABLES as RAW_PBR_GPU_TABLES,
  STRUCT_SIZES as RAW_PBR_STRUCT_SIZES,
} from "./mesh_pbr.hull?render";

export const pbrMeshShader: string = rawPbrShader;
export const PBR_ENTRY_POINTS: {
  readonly vs_pbr_mesh: "vs_pbr_mesh";
  readonly vs_pbr_mesh_culled: "vs_pbr_mesh_culled";
  readonly vs_pbr_mesh_skinned: "vs_pbr_mesh_skinned";
  readonly vs_pbr_mesh_skinned_culled: "vs_pbr_mesh_skinned_culled";
  readonly fs_pbr_mesh: "fs_pbr_mesh";
} = RAW_PBR_ENTRY_POINTS;

export const PBR_ENTRY_BINDINGS: {
  readonly vs_pbr_mesh: ShaderBindingMap;
  readonly vs_pbr_mesh_culled: ShaderBindingMap;
  readonly vs_pbr_mesh_skinned: ShaderBindingMap;
  readonly vs_pbr_mesh_skinned_culled: ShaderBindingMap;
  readonly fs_pbr_mesh: ShaderBindingMap;
} = RAW_PBR_ENTRY_BINDINGS;

export type PbrLookStyle = "pbr" | "toon" | "ps1" | "pixel_25d";

export const PBR_STYLE_IDS: Readonly<Record<PbrLookStyle, number>> = {
  pbr: 0,
  toon: 1,
  ps1: 2,
  pixel_25d: 3,
};

export interface PbrMeshPassOptions {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly megaBuf: MegaBufBuildResult;
  readonly materialBank: PbrMaterialBank;
  readonly style?: PbrLookStyle;
  readonly transformsBuffer?: GPUBuffer;
  readonly cullVisibleBuffer?: GPUBuffer;
  readonly boneMatsBuffer?: GPUBuffer;
  readonly msaaCount?: 1 | 4;
  readonly depthFormat?: GPUTextureFormat;
  readonly skinned?: boolean;
  readonly culled?: boolean;
  readonly encodeSrgb?: boolean;
  readonly cullMode?: GPUCullMode;
  readonly label?: string;
}

export interface PbrMeshUpdateOptions {
  readonly alpha?: number;
  readonly defaultMaterialId?: number;
  readonly vertexOffset?: number;
  readonly indexOffset?: number;
  readonly materialOverride?: number;
}

export interface PbrMeshPass {
  readonly style: PbrLookStyle;
  readonly disposed: boolean;
  setStyle(style: PbrLookStyle): void;
  update(env: SceneEnvironment, opts?: PbrMeshUpdateOptions): void;
  draw(pass: GPURenderPassEncoder, mesh: MegaBufMeshDesc | string, instanceCount?: number, firstInstance?: number): void;
  drawIndirect(pass: GPURenderPassEncoder, indirectBuffer: GPUBuffer, indirectOffset: number): void;
  dispose(): void;
}

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

function writeDefaultSingleTransform(device: GPUDevice, buf: GPUBuffer): void {
  const tf = SLAB_LAYOUT.tables.Transforms;
  const scaleOff = tf.columns.scale.offset - tf.baseOffset;
  const flagsOff = tf.columns.flags.offset - tf.baseOffset;
  device.queue.writeBuffer(buf, 0, new Uint32Array([1, 0, 0, 0]));
  device.queue.writeBuffer(buf, scaleOff, new Float32Array([1.0]));
  device.queue.writeBuffer(buf, flagsOff, new Uint32Array([1]));
}

function bakeGlobalMeshIndices(megaBuf: MegaBufBuildResult): Uint32Array {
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

/** Creates a transactional First-Principles PBR mesh render pass with runtime Look Cartridge switching. */
export function createPbrMeshPass(opts: PbrMeshPassOptions): PbrMeshPass {
  const { device, megaBuf, materialBank } = opts;
  const tag = opts.label ?? "parts-pbr-mesh";
  const skinned = opts.skinned === true;
  const culled = opts.culled === true;
  if (culled && !opts.cullVisibleBuffer) {
    throw new Error("createPbrMeshPass: culled=true requires cullVisibleBuffer");
  }
  if (skinned && (!opts.boneMatsBuffer || !megaBuf.joints || !megaBuf.weights)) {
    throw new Error("createPbrMeshPass: skinned=true requires boneMatsBuffer and MegaBuf joints/weights sections");
  }

  const mv = RAW_PBR_GPU_TABLES.PbrMeshVerts;
  const mi = RAW_PBR_GPU_TABLES.PbrMeshIndices;
  const sv = RAW_PBR_GPU_TABLES.PbrSkinVerts;
  if (megaBuf.manifest.totalVertices > mv.capacity) {
    throw new RangeError(`MegaBuf vertices (${megaBuf.manifest.totalVertices}) exceed PbrMeshVerts.cap (${mv.capacity})`);
  }
  if (megaBuf.manifest.totalIndices > mi.capacity) {
    throw new RangeError(`MegaBuf indices (${megaBuf.manifest.totalIndices}) exceed PbrMeshIndices.cap (${mi.capacity})`);
  }

  const encodeSrgb = opts.encodeSrgb ?? !opts.format.endsWith("-srgb");
  const owned: GPUBuffer[] = [];
  let sceneUniformBuf: GPUBuffer, frameOptsBuf: GPUBuffer, vertsBuf: GPUBuffer, indicesBuf: GPUBuffer;
  let skinBuf: GPUBuffer | null = null;
  let transformsBuf: GPUBuffer;
  let pipeline: GPURenderPipeline;
  let bindGroup: GPUBindGroup;

  try {
    sceneUniformBuf = device.createBuffer({
      label: `${tag}-scene-u`,
      size: RAW_PBR_STRUCT_SIZES.SceneUniformsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(sceneUniformBuf);

    frameOptsBuf = device.createBuffer({
      label: `${tag}-frame-opts`,
      size: RAW_PBR_STRUCT_SIZES.PbrFrameOptsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(frameOptsBuf);

    vertsBuf = device.createBuffer({ label: `${tag}-verts`, size: mv.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    owned.push(vertsBuf);
    indicesBuf = device.createBuffer({ label: `${tag}-indices`, size: mi.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    owned.push(indicesBuf);

    device.queue.writeBuffer(vertsBuf, 0, new Uint32Array([megaBuf.manifest.totalVertices >>> 0, 0]));
    if (megaBuf.positions.byteLength > 0) {
      device.queue.writeBuffer(vertsBuf, mv.columns.pos.relOffset, megaBuf.positions.buffer, megaBuf.positions.byteOffset, megaBuf.positions.byteLength);
      device.queue.writeBuffer(vertsBuf, mv.columns.nrm.relOffset, megaBuf.normals.buffer, megaBuf.normals.byteOffset, megaBuf.normals.byteLength);
      device.queue.writeBuffer(vertsBuf, mv.columns.uvc.relOffset, megaBuf.uvsColors.buffer, megaBuf.uvsColors.byteOffset, megaBuf.uvsColors.byteLength);
    }
    device.queue.writeBuffer(indicesBuf, 0, new Uint32Array([megaBuf.manifest.totalIndices >>> 0, 0]));
    if (megaBuf.indices.byteLength > 0) {
      const bakedIndices = bakeGlobalMeshIndices(megaBuf);
      device.queue.writeBuffer(indicesBuf, mi.columns.idx.relOffset, bakedIndices.buffer, bakedIndices.byteOffset, bakedIndices.byteLength);
    }

    if (skinned && megaBuf.joints && megaBuf.weights) {
      skinBuf = device.createBuffer({ label: `${tag}-skin`, size: sv.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
      owned.push(skinBuf);
      device.queue.writeBuffer(skinBuf, 0, new Uint32Array([megaBuf.manifest.totalVertices >>> 0, 0]));
      device.queue.writeBuffer(skinBuf, sv.columns.joints.relOffset, megaBuf.joints.buffer, megaBuf.joints.byteOffset, megaBuf.joints.byteLength);
      device.queue.writeBuffer(skinBuf, sv.columns.weights.relOffset, megaBuf.weights.buffer, megaBuf.weights.byteOffset, megaBuf.weights.byteLength);
    }

    if (opts.transformsBuffer) {
      transformsBuf = opts.transformsBuffer;
    } else {
      transformsBuf = device.createBuffer({
        label: `${tag}-default-tf`,
        size: RAW_PBR_STRUCT_SIZES.TransformsSlab,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
      owned.push(transformsBuf);
      writeDefaultSingleTransform(device, transformsBuf);
    }

    const vsEntry = skinned
      ? (culled ? PBR_ENTRY_POINTS.vs_pbr_mesh_skinned_culled : PBR_ENTRY_POINTS.vs_pbr_mesh_skinned)
      : (culled ? PBR_ENTRY_POINTS.vs_pbr_mesh_culled : PBR_ENTRY_POINTS.vs_pbr_mesh);
    const vsBindings = skinned
      ? (culled ? PBR_ENTRY_BINDINGS.vs_pbr_mesh_skinned_culled : PBR_ENTRY_BINDINGS.vs_pbr_mesh_skinned)
      : (culled ? PBR_ENTRY_BINDINGS.vs_pbr_mesh_culled : PBR_ENTRY_BINDINGS.vs_pbr_mesh);

    const module = device.createShaderModule({ label: `${tag}-shader`, code: pbrMeshShader });
    pipeline = device.createRenderPipeline({
      label: `${tag}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: vsEntry },
      fragment: { module, entryPoint: PBR_ENTRY_POINTS.fs_pbr_mesh, targets: [{ format: opts.format }] },
      primitive: { topology: "triangle-list", frontFace: "ccw", cullMode: opts.cullMode ?? "back" },
      depthStencil: { format: opts.depthFormat ?? "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: opts.msaaCount ?? 4 },
    });

    const resources: Record<string, GPUBindingResource> = {
      _tbl_SceneUniforms: sceneUniformBuf,
      _tbl_PbrFrameOpts: frameOptsBuf,
      _tbl_Transforms: transformsBuf,
      _tbl_PbrMeshVerts: vertsBuf,
      _tbl_PbrMeshIndices: indicesBuf,
      _tbl_PbrMaterials: materialBank.materialsBuffer,
      _tbl_PbrTexLayers: materialBank.layersBuffer,
      _tbl_PbrTexels: materialBank.texelsBuffer,
    };
    if (culled && opts.cullVisibleBuffer) resources["_tbl_CullVisible"] = opts.cullVisibleBuffer;
    if (skinned && skinBuf && opts.boneMatsBuffer) {
      resources["_tbl_PbrSkinVerts"] = skinBuf;
      resources["_tbl_BoneMats"] = opts.boneMatsBuffer;
    }

    bindGroup = createRenderBindGroup(device, pipeline, vsBindings, PBR_ENTRY_BINDINGS.fs_pbr_mesh, 0, resources, {
      label: `${tag}-bg`,
    });
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) { try { owned[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  const sceneScratch = new Float32Array(SCENE_UNIFORMS_FLOATS);
  const optsScratch = new Float32Array(8);
  let currentStyle: PbrLookStyle = opts.style ?? "pbr";
  let lastAlpha = 1.0;
  let lastDefaultMat = 0;
  let lastVertexOffset = 0;
  let lastIndexOffset = 0;
  let lastMatOverride = -1;
  let disposed = false;

  const uploadFrameOpts = (): void => {
    // PbrFrameOptsUniform alphabetical std140 layout: draw0 @ 0..3, flags0 @ 4..7.
    optsScratch[0] = lastVertexOffset;
    optsScratch[1] = lastIndexOffset;
    optsScratch[2] = lastMatOverride;
    optsScratch[3] = 0;
    optsScratch[4] = encodeSrgb ? 1.0 : 0.0;
    optsScratch[5] = lastAlpha;
    optsScratch[6] = PBR_STYLE_IDS[currentStyle];
    optsScratch[7] = lastDefaultMat;
    device.queue.writeBuffer(frameOptsBuf, 0, optsScratch.buffer, optsScratch.byteOffset, optsScratch.byteLength);
  };

  uploadFrameOpts();

  const resolveMesh = (mesh: MegaBufMeshDesc | string): MegaBufMeshDesc => {
    if (typeof mesh !== "string") return mesh;
    const found = findMeshDescriptor(megaBuf.manifest, mesh);
    if (!found) throw new Error(`PbrMeshPass: unknown mesh "${mesh}" in MegaBuf`);
    return found;
  };

  return {
    get style() { return currentStyle; },
    get disposed() { return disposed; },
    setStyle(next) {
      currentStyle = next;
      if (!disposed) uploadFrameOpts();
    },
    update(env, updateOpts) {
      if (disposed) return;
      writeSceneUniforms(sceneScratch, env);
      device.queue.writeBuffer(sceneUniformBuf, 0, sceneScratch.buffer, sceneScratch.byteOffset, sceneScratch.byteLength);
      if (updateOpts?.alpha !== undefined) lastAlpha = Math.max(0, Math.min(1, updateOpts.alpha));
      if (updateOpts?.defaultMaterialId !== undefined) lastDefaultMat = updateOpts.defaultMaterialId;
      if (updateOpts?.vertexOffset !== undefined) lastVertexOffset = updateOpts.vertexOffset;
      if (updateOpts?.indexOffset !== undefined) lastIndexOffset = updateOpts.indexOffset;
      if (updateOpts?.materialOverride !== undefined) lastMatOverride = updateOpts.materialOverride;
      uploadFrameOpts();
    },
    draw(pass, mesh, instanceCount = 1, firstInstance = 0) {
      if (disposed || instanceCount <= 0) return;
      const desc = resolveMesh(mesh);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(desc.indexCount, instanceCount, desc.indexOffset, firstInstance);
    },
    drawIndirect(pass, indirectBuffer, indirectOffset) {
      if (disposed) return;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.drawIndirect(indirectBuffer, indirectOffset);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (let i = owned.length - 1; i >= 0; i--) owned[i]?.destroy();
    },
  };
}
