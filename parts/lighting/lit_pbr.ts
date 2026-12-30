// Composed PBR + PCF 3x3 Directional Shadow + Dynamic Point/Spot Lights render pass.
// Compiled from `parts/lighting/shadow.hull?render` (`vs_pbr_mesh*` + `fs_pbr_lit`), zero `.wgsl`, 0/0/0 GPU leaks.

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import { findMeshDescriptor, type MegaBufBuildResult, type MegaBufMeshDesc } from "../../core/mesh/codec.ts";
import { SCENE_UNIFORMS_FLOATS, writeSceneUniforms, type SceneEnvironment } from "../../core/scene/environment.ts";
import { HULL_LAYOUT as SLAB_LAYOUT } from "../../core/slab.hull?wasm";
import type { PbrMaterialBank } from "../pbr/material_bank.ts";
import {
  pbrTonemapToFloat,
  resolveCustomPbrShaderBindings,
  type CustomPbrShaderHook,
  type PbrDrawOptions,
  type PbrMeshUpdateOptions,
  type PbrTonemapMode,
} from "../pbr/pass.ts";
import { bakeMegaBufGlobalIndices } from "../pbr/tex_pack.ts";
import { createLightBank, type LightBank } from "./lights.ts";
import type { ShadowPass } from "./shadow.ts";
import rawLitShader, {
  ENTRY_BINDINGS as RAW_LIT_BINDINGS,
  ENTRY_POINTS as RAW_LIT_POINTS,
  GPU_TABLES as RAW_LIT_TABLES,
  STRUCT_SIZES as RAW_LIT_SIZES,
} from "./shadow.hull?render";

export const litPbrShader: string = rawLitShader;
export const LIT_PBR_ENTRY_POINTS: {
  readonly vs_pbr_mesh: "vs_pbr_mesh";
  readonly vs_pbr_mesh_culled: "vs_pbr_mesh_culled";
  readonly vs_pbr_mesh_skinned: "vs_pbr_mesh_skinned";
  readonly vs_pbr_mesh_skinned_culled: "vs_pbr_mesh_skinned_culled";
  readonly fs_pbr_lit: "fs_pbr_lit";
} = {
  vs_pbr_mesh: RAW_LIT_POINTS.vs_pbr_mesh,
  vs_pbr_mesh_culled: RAW_LIT_POINTS.vs_pbr_mesh_culled,
  vs_pbr_mesh_skinned: RAW_LIT_POINTS.vs_pbr_mesh_skinned,
  vs_pbr_mesh_skinned_culled: RAW_LIT_POINTS.vs_pbr_mesh_skinned_culled,
  fs_pbr_lit: RAW_LIT_POINTS.fs_pbr_lit,
};
export const LIT_PBR_ENTRY_BINDINGS: {
  readonly vs_pbr_mesh: ShaderBindingMap;
  readonly vs_pbr_mesh_culled: ShaderBindingMap;
  readonly vs_pbr_mesh_skinned: ShaderBindingMap;
  readonly vs_pbr_mesh_skinned_culled: ShaderBindingMap;
  readonly fs_pbr_lit: ShaderBindingMap;
} = {
  vs_pbr_mesh: RAW_LIT_BINDINGS.vs_pbr_mesh,
  vs_pbr_mesh_culled: RAW_LIT_BINDINGS.vs_pbr_mesh_culled,
  vs_pbr_mesh_skinned: RAW_LIT_BINDINGS.vs_pbr_mesh_skinned,
  vs_pbr_mesh_skinned_culled: RAW_LIT_BINDINGS.vs_pbr_mesh_skinned_culled,
  fs_pbr_lit: RAW_LIT_BINDINGS.fs_pbr_lit,
};

export interface LitPbrMeshPassOptions {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly megaBuf: MegaBufBuildResult;
  readonly materialBank: PbrMaterialBank;
  readonly shadowPass: ShadowPass;
  readonly lightBank?: LightBank;
  readonly shadowStrength?: number;
  /** Optional user-space compiled Hull render shader hook (replaces default `fs_pbr_lit` while reusing shadow/light/material bindings). */
  readonly shader?: CustomPbrShaderHook;
  /** Free float written to `PbrFrameOpts.flags0.z` for custom user-space shaders. */
  readonly userParam?: number;
  /** Display transform in stock fragment shader: defaults to `"none"` on `rgba16float`/`rg11b10ufloat` HDR targets, `"aces"` otherwise (`"agx"` enables AgX). */
  readonly tonemap?: PbrTonemapMode;
  readonly transformsBuffer?: GPUBuffer;
  readonly cullVisibleBuffer?: GPUBuffer;
  readonly boneMatsBuffer?: GPUBuffer;
  readonly msaaCount?: 1 | 4;
  readonly depthFormat?: GPUTextureFormat;
  readonly skinned?: boolean;
  readonly culled?: boolean;
  /** Manual sRGB encode override. Defaults to `!format.endsWith("-srgb") && !isHdrFormat && tonemap !== "none"` evaluated dynamically per draw. */
  readonly encodeSrgb?: boolean;
  readonly cullMode?: GPUCullMode;
  readonly label?: string;
}

export interface LitPbrMeshPass {
  readonly disposed: boolean;
  update(env: SceneEnvironment, opts?: PbrMeshUpdateOptions & { readonly shadowStrength?: number }): void;
  draw(pass: GPURenderPassEncoder, mesh: MegaBufMeshDesc | string, instanceCount?: number, firstInstance?: number, opts?: PbrDrawOptions): void;
  drawIndirect(pass: GPURenderPassEncoder, indirectBuffer: GPUBuffer, indirectOffset: number, opts?: PbrDrawOptions): void;
  dispose(): void;
}

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

function writeDefaultTransform(device: GPUDevice, buf: GPUBuffer): void {
  const tf = SLAB_LAYOUT.tables.Transforms;
  device.queue.writeBuffer(buf, 0, new Uint32Array([1, 0, 0, 0]));
  device.queue.writeBuffer(buf, tf.columns.scale.offset - tf.baseOffset, new Float32Array([1.0]));
  device.queue.writeBuffer(buf, tf.columns.flags.offset - tf.baseOffset, new Uint32Array([0xffffffff]));
}

/** Creates a transactional PBR mesh pass composed with 3x3 PCF shadows and `Lights[64]` point/spot lights. */
export function createLitPbrMeshPass(opts: LitPbrMeshPassOptions): LitPbrMeshPass {
  const { device, megaBuf, materialBank, shadowPass } = opts;
  const tag = opts.label ?? "parts-lighting-lit-pbr";
  const skinned = opts.skinned === true;
  const culled = opts.culled === true;
  if (culled && !opts.cullVisibleBuffer) throw new Error("createLitPbrMeshPass: culled=true requires cullVisibleBuffer");
  if (skinned && (!opts.boneMatsBuffer || !megaBuf.joints || !megaBuf.weights)) {
    throw new Error("createLitPbrMeshPass: skinned=true requires boneMatsBuffer and MegaBuf joints/weights");
  }

  const mv = RAW_LIT_TABLES.PbrMeshVerts;
  const mi = RAW_LIT_TABLES.PbrMeshIndices;
  const sv = RAW_LIT_TABLES.PbrSkinVerts;
  if (megaBuf.manifest.totalVertices > mv.capacity) {
    throw new RangeError(`MegaBuf vertices (${megaBuf.manifest.totalVertices}) exceed PbrMeshVerts.cap (${mv.capacity})`);
  }
  if (megaBuf.manifest.totalIndices > mi.capacity) {
    throw new RangeError(`MegaBuf indices (${megaBuf.manifest.totalIndices}) exceed PbrMeshIndices.cap (${mi.capacity})`);
  }

  const defaultVsEntry = skinned
    ? (culled ? LIT_PBR_ENTRY_POINTS.vs_pbr_mesh_skinned_culled : LIT_PBR_ENTRY_POINTS.vs_pbr_mesh_skinned)
    : (culled ? LIT_PBR_ENTRY_POINTS.vs_pbr_mesh_culled : LIT_PBR_ENTRY_POINTS.vs_pbr_mesh);
  const customShader = opts.shader;
  const vsEntry = customShader?.vertexEntry ?? defaultVsEntry;
  const fsEntry = customShader?.fragmentEntry ?? LIT_PBR_ENTRY_POINTS.fs_pbr_lit;
  const { vsBindings, fsBindings } = customShader
    ? resolveCustomPbrShaderBindings("createLitPbrMeshPass", customShader, vsEntry, fsEntry)
    : {
        vsBindings: skinned
          ? (culled ? LIT_PBR_ENTRY_BINDINGS.vs_pbr_mesh_skinned_culled : LIT_PBR_ENTRY_BINDINGS.vs_pbr_mesh_skinned)
          : (culled ? LIT_PBR_ENTRY_BINDINGS.vs_pbr_mesh_culled : LIT_PBR_ENTRY_BINDINGS.vs_pbr_mesh),
        fsBindings: LIT_PBR_ENTRY_BINDINGS.fs_pbr_lit,
      };

  const isHdrFormat = opts.format === "rgba16float" || opts.format === "rg11b10ufloat";
  let tonemapMode: PbrTonemapMode = opts.tonemap ?? (isHdrFormat ? "none" : "aces");
  const defaultEncodeSrgb = !opts.format.endsWith("-srgb") && !isHdrFormat;
  const explicitEncodeSrgb = opts.encodeSrgb;
  const owned: GPUBuffer[] = [];
  let ownedLights: LightBank | null = null;
  let sceneBuf: GPUBuffer, vertsBuf: GPUBuffer, indicesBuf: GPUBuffer, transformsBuf: GPUBuffer;
  let skinBuf: GPUBuffer | null = null;
  let lightBank: LightBank;
  let pipeline: GPURenderPipeline;
  const baseRes: Record<string, GPUBindingResource> = {};
  const slotBufs: GPUBuffer[] = [];
  const slotBgs: GPUBindGroup[] = [];

  const allocSlot = (i: number): { buf: GPUBuffer; bg: GPUBindGroup } => {
    const eb = slotBufs[i], eg = slotBgs[i];
    if (eb && eg) return { buf: eb, bg: eg };
    const buf = device.createBuffer({ label: `${tag}-fo-${i}`, size: RAW_LIT_SIZES.PbrFrameOptsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(buf);
    const bg = createRenderBindGroup(device, pipeline, vsBindings, fsBindings, 0, {
      ...baseRes,
      _tbl_PbrFrameOpts: buf,
    }, { label: `${tag}-bg-${i}` });
    slotBufs[i] = buf; slotBgs[i] = bg;
    return { buf, bg };
  };

  try {
    sceneBuf = device.createBuffer({ label: `${tag}-scene-u`, size: RAW_LIT_SIZES.SceneUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(sceneBuf);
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
      const baked = bakeMegaBufGlobalIndices(megaBuf);
      device.queue.writeBuffer(indicesBuf, mi.columns.idx.relOffset, baked.buffer, baked.byteOffset, baked.byteLength);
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
      transformsBuf = device.createBuffer({ label: `${tag}-tf`, size: RAW_LIT_SIZES.TransformsSlab, usage: BUF_STORAGE | BUF_COPY_DST });
      owned.push(transformsBuf);
      writeDefaultTransform(device, transformsBuf);
    }

    if (opts.lightBank) {
      lightBank = opts.lightBank;
    } else {
      ownedLights = createLightBank(device, { label: `${tag}-lights` });
      lightBank = ownedLights;
    }

    const module = device.createShaderModule({ label: `${tag}-shader`, code: customShader?.code ?? litPbrShader });
    pipeline = device.createRenderPipeline({
      label: `${tag}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: vsEntry },
      fragment: { module, entryPoint: fsEntry, targets: [{ format: opts.format }] },
      primitive: { topology: "triangle-list", frontFace: "ccw", cullMode: opts.cullMode ?? "none" },
      depthStencil: { format: opts.depthFormat ?? "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: opts.msaaCount ?? 4 },
    });

    baseRes["_tbl_SceneUniforms"] = sceneBuf;
    baseRes["_tbl_Transforms"] = transformsBuf;
    baseRes["_tbl_PbrMeshVerts"] = vertsBuf;
    baseRes["_tbl_PbrMeshIndices"] = indicesBuf;
    baseRes["_tbl_PbrMaterials"] = materialBank.materialsBuffer;
    baseRes["_tbl_PbrTexLayers"] = materialBank.layersBuffer;
    baseRes["_tbl_PbrTexels"] = materialBank.texelsBuffer;
    baseRes["_tbl_ShadowUniforms"] = shadowPass.uniformBuffer;
    baseRes["_tbl_ShadowDepthBuf"] = shadowPass.depthBuffer;
    baseRes["_tbl_Lights"] = lightBank.buffer;
    if (culled && opts.cullVisibleBuffer) baseRes["_tbl_CullVisible"] = opts.cullVisibleBuffer;
    if (skinned && skinBuf && opts.boneMatsBuffer) {
      baseRes["_tbl_PbrSkinVerts"] = skinBuf;
      baseRes["_tbl_BoneMats"] = opts.boneMatsBuffer;
    }
    if (customShader?.extraResources) {
      for (const [k, v] of Object.entries(customShader.extraResources)) {
        baseRes[k] = v;
      }
    }
    allocSlot(0);
  } catch (err) {
    ownedLights?.dispose();
    for (let i = owned.length - 1; i >= 0; i--) { try { owned[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  const sceneScratch = new Float32Array(SCENE_UNIFORMS_FLOATS);
  const optsScratch = new Float32Array(8);
  let userParam = opts.userParam ?? 0.0;
  let shadowStrength = opts.shadowStrength ?? 1.0;
  let lastAlpha = 1.0, lastDefaultMat = 0, lastMatOverride = -1, slotCursor = 0;
  let disposed = false;

  const writeSlot = (matOverride: number): GPUBindGroup => {
    const slot = allocSlot(slotCursor++);
    optsScratch[0] = lightBank.lightCount;
    optsScratch[1] = shadowStrength;
    optsScratch[2] = matOverride;
    optsScratch[3] = pbrTonemapToFloat(tonemapMode);
    optsScratch[4] = (explicitEncodeSrgb ?? (defaultEncodeSrgb && tonemapMode !== "none")) ? 1.0 : 0.0;
    optsScratch[5] = lastAlpha;
    optsScratch[6] = userParam;
    optsScratch[7] = lastDefaultMat;
    device.queue.writeBuffer(slot.buf, 0, optsScratch.buffer, optsScratch.byteOffset, optsScratch.byteLength);
    return slot.bg;
  };

  const resolveMesh = (mesh: MegaBufMeshDesc | string): MegaBufMeshDesc => {
    if (typeof mesh !== "string") return mesh;
    const found = findMeshDescriptor(megaBuf.manifest, mesh);
    if (!found) throw new Error(`LitPbrMeshPass: unknown mesh "${mesh}" in MegaBuf`);
    return found;
  };

  return {
    get disposed() { return disposed; },
    update(env, uOpts) {
      if (disposed) return;
      slotCursor = 0;
      writeSceneUniforms(sceneScratch, env);
      device.queue.writeBuffer(sceneBuf, 0, sceneScratch.buffer, sceneScratch.byteOffset, sceneScratch.byteLength);
      if (uOpts?.alpha !== undefined) lastAlpha = Math.max(0, Math.min(1, uOpts.alpha));
      if (uOpts?.defaultMaterialId !== undefined) lastDefaultMat = uOpts.defaultMaterialId;
      if (uOpts?.materialOverride !== undefined) lastMatOverride = uOpts.materialOverride;
      if (uOpts?.shadowStrength !== undefined) shadowStrength = Math.max(0, Math.min(1, uOpts.shadowStrength));
      if (uOpts?.userParam !== undefined) userParam = uOpts.userParam;
      if (uOpts?.tonemap !== undefined) tonemapMode = uOpts.tonemap;
    },
    draw(pass, mesh, instanceCount = 1, firstInstance = 0, drawOpts) {
      if (disposed || instanceCount <= 0) return;
      const desc = resolveMesh(mesh);
      const bg = writeSlot(drawOpts?.materialId ?? lastMatOverride);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.draw(desc.indexCount, instanceCount, desc.indexOffset, firstInstance);
    },
    drawIndirect(pass, indirectBuffer, indirectOffset, drawOpts) {
      if (disposed) return;
      const bg = writeSlot(drawOpts?.materialId ?? lastMatOverride);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.drawIndirect(indirectBuffer, indirectOffset);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      ownedLights?.dispose(); ownedLights = null;
      for (let i = owned.length - 1; i >= 0; i--) owned[i]?.destroy();
    },
  };
}
