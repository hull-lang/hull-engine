// Drop-in First-Principles PBR Mesh Render Pass compiled from `parts/pbr/mesh_pbr.hull?render`.
// Vertex-pulling MegaBuf + Transforms (+ optional CullVisible & BoneMats skinning),
// pluggable user-space `.hull?render` shader hook, transactional init, 0/0/0 leaks.

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import { findMeshDescriptor, type MegaBufBuildResult, type MegaBufMeshDesc } from "../../core/mesh/codec.ts";
import {
  SCENE_UNIFORMS_FLOATS,
  writeSceneUniforms,
  type SceneEnvironment,
} from "../../core/scene/environment.ts";
import { HULL_LAYOUT as SLAB_LAYOUT } from "../../core/slab.hull?wasm";
import type { PbrMaterialBank } from "./material_bank.ts";
import { bakeMegaBufGlobalIndices } from "./tex_pack.ts";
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

/** Optional user-space compiled Hull render shader hook overriding fragment (and optionally vertex) shading. */
export interface CustomPbrShaderHook {
  /** Compiled WGSL output from a user Hull render shader importing `parts/pbr/mesh_pbr.hull` or `parts/lighting/shadow.hull`. */
  readonly code: string;
  /** Reflected `ENTRY_BINDINGS` map from that compiled Hull render shader. */
  readonly entryBindings: Readonly<Record<string, ShaderBindingMap>>;
  /** Fragment entry point name in `code` (e.g. `"fs_custom_toon"`). */
  readonly fragmentEntry: string;
  /** Optional custom vertex entry point in `code` (defaults to engine `vs_pbr_mesh*`). */
  readonly vertexEntry?: string;
  /** Optional extra GPU binding resources referenced by the custom shader (e.g. `_tbl_MyStyleUniforms`). */
  readonly extraResources?: Readonly<Record<string, GPUBindingResource>>;
}

export type PbrTonemapMode = "aces" | "agx" | "none";

export function pbrTonemapToFloat(mode: PbrTonemapMode): number {
  if (mode === "agx") return 1.0;
  if (mode === "none") return 2.0;
  return 0.0;
}

export interface PbrMeshPassOptions {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly megaBuf: MegaBufBuildResult;
  readonly materialBank: PbrMaterialBank;
  /** Optional user-space compiled Hull render shader hook (replaces default `fs_pbr_mesh` while reusing engine vertex-pulling & material bindings). */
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

export interface PbrMeshUpdateOptions {
  readonly alpha?: number;
  readonly defaultMaterialId?: number;
  readonly materialOverride?: number;
  /** Free float written to `PbrFrameOpts.flags0.z` for custom user-space shaders. */
  readonly userParam?: number;
  readonly tonemap?: PbrTonemapMode;
}

export interface PbrDrawOptions {
  readonly materialId?: number;
}

export interface PbrMeshPass {
  readonly disposed: boolean;
  update(env: SceneEnvironment, opts?: PbrMeshUpdateOptions): void;
  draw(pass: GPURenderPassEncoder, mesh: MegaBufMeshDesc | string, instanceCount?: number, firstInstance?: number, opts?: PbrDrawOptions): void;
  drawIndirect(pass: GPURenderPassEncoder, indirectBuffer: GPUBuffer, indirectOffset: number, opts?: PbrDrawOptions): void;
  dispose(): void;
}

const BUF_COPY_DST = 0x0008, BUF_UNIFORM = 0x0040, BUF_STORAGE = 0x0080;

function hasWgslEntryStage(code: string, stage: "vertex" | "fragment", entry: string): boolean {
  const clean = code.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\/\/[^\n]*/g, " ");
  return new RegExp(`@${stage}\\b[^;{}]*\\bfn\\s+${entry.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*\\(`).test(clean);
}

/** Validates a CustomPbrShaderHook synchronously (own-property bindings + WGSL stage match) before GPU allocation. */
export function resolveCustomPbrShaderBindings(
  caller: string, shader: CustomPbrShaderHook, vsEntry: string, fsEntry: string,
): { readonly vsBindings: ShaderBindingMap; readonly fsBindings: ShaderBindingMap } {
  const customVs = Object.prototype.hasOwnProperty.call(shader.entryBindings, vsEntry) ? shader.entryBindings[vsEntry] : undefined;
  const customFs = Object.prototype.hasOwnProperty.call(shader.entryBindings, fsEntry) ? shader.entryBindings[fsEntry] : undefined;
  if (!customVs) throw new Error(`${caller}: custom shader entryBindings missing vertex entry "${vsEntry}"`);
  if (!customFs) throw new Error(`${caller}: custom shader entryBindings missing fragment entry "${fsEntry}"`);
  if (!hasWgslEntryStage(shader.code, "vertex", vsEntry)) throw new Error(`${caller}: custom shader entry "${vsEntry}" is not a @vertex entry point`);
  if (!hasWgslEntryStage(shader.code, "fragment", fsEntry)) throw new Error(`${caller}: custom shader entry "${fsEntry}" is not a @fragment entry point`);
  return { vsBindings: customVs, fsBindings: customFs };
}

function writeDefaultSingleTransform(device: GPUDevice, buf: GPUBuffer): void {
  const tf = SLAB_LAYOUT.tables.Transforms;
  device.queue.writeBuffer(buf, 0, new Uint32Array([1, 0, 0, 0]));
  device.queue.writeBuffer(buf, tf.columns.scale.offset - tf.baseOffset, new Float32Array([1.0]));
  device.queue.writeBuffer(buf, tf.columns.flags.offset - tf.baseOffset, new Uint32Array([0xffffffff]));
}

/** Creates a transactional First-Principles PBR mesh render pass with optional user-space shader hook. */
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

  const defaultVsEntry = skinned
    ? (culled ? PBR_ENTRY_POINTS.vs_pbr_mesh_skinned_culled : PBR_ENTRY_POINTS.vs_pbr_mesh_skinned)
    : (culled ? PBR_ENTRY_POINTS.vs_pbr_mesh_culled : PBR_ENTRY_POINTS.vs_pbr_mesh);
  const customShader = opts.shader;
  const vsEntry = customShader?.vertexEntry ?? defaultVsEntry;
  const fsEntry = customShader?.fragmentEntry ?? PBR_ENTRY_POINTS.fs_pbr_mesh;
  const resolvedBindings = customShader
    ? resolveCustomPbrShaderBindings("createPbrMeshPass", customShader, vsEntry, fsEntry)
    : {
        vsBindings: skinned
          ? (culled ? PBR_ENTRY_BINDINGS.vs_pbr_mesh_skinned_culled : PBR_ENTRY_BINDINGS.vs_pbr_mesh_skinned)
          : (culled ? PBR_ENTRY_BINDINGS.vs_pbr_mesh_culled : PBR_ENTRY_BINDINGS.vs_pbr_mesh),
        fsBindings: PBR_ENTRY_BINDINGS.fs_pbr_mesh,
      };
  const { vsBindings, fsBindings } = resolvedBindings;

  const isHdrFormat = opts.format === "rgba16float" || opts.format === "rg11b10ufloat";
  let tonemapMode: PbrTonemapMode = opts.tonemap ?? (isHdrFormat ? "none" : "aces");
  const defaultEncodeSrgb = !opts.format.endsWith("-srgb") && !isHdrFormat;
  const explicitEncodeSrgb = opts.encodeSrgb;
  const owned: GPUBuffer[] = [];
  let sceneUniformBuf: GPUBuffer, vertsBuf: GPUBuffer, indicesBuf: GPUBuffer;
  let skinBuf: GPUBuffer | null = null;
  let transformsBuf: GPUBuffer;
  let pipeline: GPURenderPipeline;
  const baseResources: Record<string, GPUBindingResource> = {};
  const frameOptBufs: GPUBuffer[] = [];
  const slotBindGroups: GPUBindGroup[] = [];

  const allocSlot = (slotIdx: number): { buf: GPUBuffer; bg: GPUBindGroup } => {
    const existingBuf = frameOptBufs[slotIdx];
    const existingBg = slotBindGroups[slotIdx];
    if (existingBuf && existingBg) return { buf: existingBuf, bg: existingBg };
    const buf = device.createBuffer({
      label: `${tag}-frame-opts-${slotIdx}`,
      size: RAW_PBR_STRUCT_SIZES.PbrFrameOptsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(buf);
    const bg = createRenderBindGroup(
      device, pipeline, vsBindings, fsBindings, 0,
      { ...baseResources, _tbl_PbrFrameOpts: buf },
      { label: `${tag}-bg-${slotIdx}` },
    );
    frameOptBufs[slotIdx] = buf;
    slotBindGroups[slotIdx] = bg;
    return { buf, bg };
  };

  try {
    sceneUniformBuf = device.createBuffer({
      label: `${tag}-scene-u`,
      size: RAW_PBR_STRUCT_SIZES.SceneUniformsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(sceneUniformBuf);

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
      const bakedIndices = bakeMegaBufGlobalIndices(megaBuf);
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

    const module = device.createShaderModule({ label: `${tag}-shader`, code: customShader?.code ?? pbrMeshShader });
    pipeline = device.createRenderPipeline({
      label: `${tag}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: vsEntry },
      fragment: { module, entryPoint: fsEntry, targets: [{ format: opts.format }] },
      // Default cullMode "none" lets fragment shaders enforce per-material PBR_MAT_FLAG.DOUBLE_SIDED.
      primitive: { topology: "triangle-list", frontFace: "ccw", cullMode: opts.cullMode ?? "none" },
      depthStencil: { format: opts.depthFormat ?? "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: opts.msaaCount ?? 4 },
    });

    baseResources["_tbl_SceneUniforms"] = sceneUniformBuf;
    baseResources["_tbl_Transforms"] = transformsBuf;
    baseResources["_tbl_PbrMeshVerts"] = vertsBuf;
    baseResources["_tbl_PbrMeshIndices"] = indicesBuf;
    baseResources["_tbl_PbrMaterials"] = materialBank.materialsBuffer;
    baseResources["_tbl_PbrTexLayers"] = materialBank.layersBuffer;
    baseResources["_tbl_PbrTexels"] = materialBank.texelsBuffer;
    if (culled && opts.cullVisibleBuffer) baseResources["_tbl_CullVisible"] = opts.cullVisibleBuffer;
    if (skinned && skinBuf && opts.boneMatsBuffer) {
      baseResources["_tbl_PbrSkinVerts"] = skinBuf;
      baseResources["_tbl_BoneMats"] = opts.boneMatsBuffer;
    }
    if (customShader?.extraResources) {
      for (const [k, v] of Object.entries(customShader.extraResources)) {
        baseResources[k] = v;
      }
    }
    allocSlot(0);
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) { try { owned[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  const sceneScratch = new Float32Array(SCENE_UNIFORMS_FLOATS);
  const optsScratch = new Float32Array(8);
  let userParam = opts.userParam ?? 0.0;
  let lastAlpha = 1.0;
  let lastDefaultMat = 0;
  let lastMatOverride = -1;
  let slotCursor = 0;
  let disposed = false;

  const writeSlotBindGroup = (matOverride: number): GPUBindGroup => {
    const slot = allocSlot(slotCursor++);
    // PbrFrameOptsUniform alphabetical std140 layout: draw0 @ 0..3, flags0 @ 4..7.
    optsScratch[0] = 0; optsScratch[1] = 0; optsScratch[2] = matOverride; optsScratch[3] = pbrTonemapToFloat(tonemapMode);
    optsScratch[4] = (explicitEncodeSrgb ?? (defaultEncodeSrgb && tonemapMode !== "none")) ? 1.0 : 0.0;
    optsScratch[5] = lastAlpha; optsScratch[6] = userParam; optsScratch[7] = lastDefaultMat;
    device.queue.writeBuffer(slot.buf, 0, optsScratch.buffer, optsScratch.byteOffset, optsScratch.byteLength);
    return slot.bg;
  };

  const resolveMesh = (mesh: MegaBufMeshDesc | string): MegaBufMeshDesc => {
    if (typeof mesh !== "string") return mesh;
    const found = findMeshDescriptor(megaBuf.manifest, mesh);
    if (!found) throw new Error(`PbrMeshPass: unknown mesh "${mesh}" in MegaBuf`);
    return found;
  };

  return {
    get disposed() { return disposed; },
    update(env, updateOpts) {
      if (disposed) return;
      slotCursor = 0;
      writeSceneUniforms(sceneScratch, env);
      device.queue.writeBuffer(sceneUniformBuf, 0, sceneScratch.buffer, sceneScratch.byteOffset, sceneScratch.byteLength);
      if (updateOpts?.alpha !== undefined) lastAlpha = Math.max(0, Math.min(1, updateOpts.alpha));
      if (updateOpts?.defaultMaterialId !== undefined) lastDefaultMat = updateOpts.defaultMaterialId;
      if (updateOpts?.materialOverride !== undefined) lastMatOverride = updateOpts.materialOverride;
      if (updateOpts?.userParam !== undefined) userParam = updateOpts.userParam;
      if (updateOpts?.tonemap !== undefined) tonemapMode = updateOpts.tonemap;
    },
    draw(pass, mesh, instanceCount = 1, firstInstance = 0, drawOpts) {
      if (disposed || instanceCount <= 0) return;
      const desc = resolveMesh(mesh);
      const bg = writeSlotBindGroup(drawOpts?.materialId ?? lastMatOverride);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.draw(desc.indexCount, instanceCount, desc.indexOffset, firstInstance);
    },
    drawIndirect(pass, indirectBuffer, indirectOffset, drawOpts) {
      if (disposed) return;
      const bg = writeSlotBindGroup(drawOpts?.materialId ?? lastMatOverride);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.drawIndirect(indirectBuffer, indirectOffset);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (let i = owned.length - 1; i >= 0; i--) owned[i]?.destroy();
    },
  };
}
