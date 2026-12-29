// Transactional PBR Material & Texture Array Bank ingesting glTF 2.0 `parseGlbScene` materials,
// decoded RGBA textures, flat materials, and `hull-ntc` neural materials with 0/0/0 GPU leaks.

import type { GlbImageSlice, GlbMaterial } from "../../core/mesh/glb_materials.ts";
import { decodeGlbImageToRgba, type DecodedRgbaImage } from "../../core/mesh/textures.ts";
import { GPU_TABLES as RAW_PBR_TABLES } from "./mesh_pbr.hull?render";
import { createNtcGpuDecoder, decodeNtcMaterial, type NtcGpuDecoder, type NtcMaterialData, type NtcSurfaceSample, type NtcVec3 } from "./ntc.ts";
import { bakeNtcLayersCpu, packOrmImages, resampleRgbaNearest } from "./tex_pack.ts";

export type SurfaceSample = NtcSurfaceSample;

export const PBR_MAT_FLAG = {
  FLAT: 1, TEXTURE_ARRAY: 2, PROCEDURAL: 4, NTC: 8, ALPHA_MASK: 16, DOUBLE_SIDED: 32, GLB_VCOLOR_BAKED: 64,
} as const;
export const PBR_LAYER_FLAG = { SRGB: 1, NEAREST: 2, CLAMP_U: 4, CLAMP_V: 8 } as const;
export const PBR_NO_LAYER = 0xffffffff;

export type PbrArraySlot = "albedo" | "normal" | "orm" | "emissive";

export interface PbrMaterialDesc {
  readonly baseColor?: readonly [number, number, number, number];
  readonly roughness?: number;
  readonly metallic?: number;
  readonly aoStrength?: number;
  readonly alphaCutoff?: number;
  readonly emissive?: NtcVec3;
  readonly uvScale?: number;
  readonly uvOffset?: readonly [number, number];
  readonly uvRotation?: number;
  readonly normalScale?: number;
  readonly flags?: number;
  readonly albedoLayer?: number;
  readonly normalLayer?: number;
  readonly ormLayer?: number;
  readonly emissiveLayer?: number;
  readonly ntcSlot?: number;
}

export interface PbrTextureLayerOptions {
  readonly srgb?: boolean;
  readonly nearest?: boolean;
  readonly clampU?: boolean;
  readonly clampV?: boolean;
  readonly arraySlot?: PbrArraySlot;
}

export interface PbrMaterialBankOptions {
  readonly label?: string;
  readonly createTextureArrays?: boolean;
  readonly arraySize?: number;
  readonly arrayLayers?: number;
}

export interface AddNtcMaterialOptions {
  readonly width?: number;
  readonly height?: number;
  readonly baseColor?: readonly [number, number, number, number];
  readonly roughness?: number;
  readonly metallic?: number;
  readonly aoStrength?: number;
  readonly useGpuDecode?: boolean;
}

export interface PbrMaterialBank {
  readonly materialsBuffer: GPUBuffer;
  readonly layersBuffer: GPUBuffer;
  readonly texelsBuffer: GPUBuffer;
  readonly albedoArray: GPUTexture | null;
  readonly albedoArrayView: GPUTextureView | null;
  readonly normalArray: GPUTexture | null;
  readonly normalArrayView: GPUTextureView | null;
  readonly ormArray: GPUTexture | null;
  readonly ormArrayView: GPUTextureView | null;
  readonly emissiveArray: GPUTexture | null;
  readonly emissiveArrayView: GPUTextureView | null;
  readonly materialCount: number;
  readonly layerCount: number;
  readonly texelCursor: number;
  readonly materialCapacity: number;
  readonly layerCapacity: number;
  readonly texelCapacity: number;
  readonly disposed: boolean;
  addFlatMaterial(desc: PbrMaterialDesc): number;
  addTextureLayer(image: DecodedRgbaImage, opts?: PbrTextureLayerOptions): number;
  addGlbMaterial(material: GlbMaterial, images: readonly GlbImageSlice[]): Promise<number>;
  addGlbSceneMaterials(scene: { readonly materials: readonly GlbMaterial[]; readonly images: readonly GlbImageSlice[] }): Promise<readonly number[]>;
  addNtcMaterial(blob: Uint8Array | NtcMaterialData, opts?: AddNtcMaterialOptions): number;
  dispose(): void;
}

const BUF_COPY_DST = 0x0008;
const BUF_STORAGE = 0x0080;
const TEX_COPY_DST = 0x02;
const TEX_TEXTURE_BINDING = 0x04;

/** Creates a transactional PBR material & texture-array bank with 0/0/0 GPU leak cleanup. */
export function createPbrMaterialBank(device: GPUDevice, opts: PbrMaterialBankOptions = {}): PbrMaterialBank {
  const tag = opts.label ?? "parts-pbr-bank";
  const matTbl = RAW_PBR_TABLES.PbrMaterials;
  const layTbl = RAW_PBR_TABLES.PbrTexLayers;
  const texTbl = RAW_PBR_TABLES.PbrTexels;
  const createArrays = opts.createTextureArrays ?? true;
  const arraySize = Math.max(4, Math.floor(opts.arraySize ?? 64));
  const arrayLayers = Math.max(2, Math.floor(opts.arrayLayers ?? 16));

  const ownedBufs: GPUBuffer[] = [];
  const ownedTexs: GPUTexture[] = [];
  let materialsBuffer: GPUBuffer, layersBuffer: GPUBuffer, texelsBuffer: GPUBuffer;
  let albedoArray: GPUTexture | null = null, albedoArrayView: GPUTextureView | null = null;
  let normalArray: GPUTexture | null = null, normalArrayView: GPUTextureView | null = null;
  let ormArray: GPUTexture | null = null, ormArrayView: GPUTextureView | null = null;
  let emissiveArray: GPUTexture | null = null, emissiveArrayView: GPUTextureView | null = null;

  try {
    materialsBuffer = device.createBuffer({ label: `${tag}-mats`, size: matTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    ownedBufs.push(materialsBuffer);
    layersBuffer = device.createBuffer({ label: `${tag}-layers`, size: layTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    ownedBufs.push(layersBuffer);
    texelsBuffer = device.createBuffer({ label: `${tag}-texels`, size: texTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    ownedBufs.push(texelsBuffer);

    if (createArrays) {
      const makeArr = (name: string, format: GPUTextureFormat): { tex: GPUTexture; view: GPUTextureView } => {
        const tex = device.createTexture({
          label: `${tag}-${name}-arr`,
          size: [arraySize, arraySize, arrayLayers],
          format,
          usage: TEX_TEXTURE_BINDING | TEX_COPY_DST,
        });
        ownedTexs.push(tex);
        return { tex, view: tex.createView({ label: `${tag}-${name}-view`, dimension: "2d-array" }) };
      };
      const a = makeArr("albedo", "rgba8unorm-srgb"); albedoArray = a.tex; albedoArrayView = a.view;
      const n = makeArr("normal", "rgba8unorm"); normalArray = n.tex; normalArrayView = n.view;
      const o = makeArr("orm", "rgba8unorm"); ormArray = o.tex; ormArrayView = o.view;
      const e = makeArr("emissive", "rgba8unorm-srgb"); emissiveArray = e.tex; emissiveArrayView = e.view;
    }
  } catch (err) {
    for (let i = ownedTexs.length - 1; i >= 0; i--) { try { ownedTexs[i]?.destroy(); } catch { /* rollback */ } }
    for (let i = ownedBufs.length - 1; i >= 0; i--) { try { ownedBufs[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  device.queue.writeBuffer(materialsBuffer, 0, new Uint32Array([matTbl.capacity, 0]));
  device.queue.writeBuffer(layersBuffer, 0, new Uint32Array([layTbl.capacity, 0]));
  device.queue.writeBuffer(texelsBuffer, 0, new Uint32Array([texTbl.capacity, 0]));

  const f4 = new Float32Array(4);
  const u1 = new Uint32Array(1);
  const arraySlotCursors: Record<PbrArraySlot, number> = { albedo: 0, normal: 0, orm: 0, emissive: 0 };
  let materialCount = 0, layerCount = 0, texelCursor = 0, ntcCount = 0;
  let ntcDecoder: NtcGpuDecoder | null = null;
  let disposed = false;

  const uploadToArraySlot = (slot: PbrArraySlot, image: DecodedRgbaImage): void => {
    const tex = slot === "albedo" ? albedoArray : slot === "normal" ? normalArray : slot === "orm" ? ormArray : emissiveArray;
    if (!tex) return;
    const z = arraySlotCursors[slot];
    if (z >= arrayLayers) return;
    arraySlotCursors[slot] = z + 1;
    const resized = resampleRgbaNearest(image, arraySize, arraySize);
    device.queue.writeTexture(
      { texture: tex, origin: [0, 0, z] },
      resized.buffer,
      { offset: resized.byteOffset, bytesPerRow: arraySize * 4, rowsPerImage: arraySize },
      [arraySize, arraySize, 1],
    );
  };

  const preflightCapacity = (matsNeeded: number, layersNeeded: number, texelsNeeded: number): void => {
    if (materialCount + matsNeeded > matTbl.capacity) {
      throw new RangeError(`PbrMaterials capacity (${matTbl.capacity}) exceeded (need ${materialCount + matsNeeded})`);
    }
    if (layerCount + layersNeeded > layTbl.capacity) {
      throw new RangeError(`PbrTexLayers capacity (${layTbl.capacity}) exceeded (need ${layerCount + layersNeeded})`);
    }
    if (texelsNeeded < 0 || texelCursor + texelsNeeded > texTbl.capacity) {
      throw new RangeError(`PbrTexels capacity (${texTbl.capacity}) exceeded (need ${texelCursor + texelsNeeded})`);
    }
  };

  const allocateLayer = (width: number, height: number, flags: number): { id: number; offset: number } => {
    const pixels = width * height;
    if (pixels <= 0) throw new RangeError(`Invalid layer dimensions (${width}x${height})`);
    preflightCapacity(0, 1, pixels);
    const id = layerCount++;
    const offset = texelCursor;
    texelCursor += pixels;
    u1[0] = offset >>> 0; device.queue.writeBuffer(layersBuffer, layTbl.columns.texel_offset.relOffset + id * 4, u1);
    u1[0] = width >>> 0; device.queue.writeBuffer(layersBuffer, layTbl.columns.tex_width.relOffset + id * 4, u1);
    u1[0] = height >>> 0; device.queue.writeBuffer(layersBuffer, layTbl.columns.tex_height.relOffset + id * 4, u1);
    u1[0] = flags >>> 0; device.queue.writeBuffer(layersBuffer, layTbl.columns.layer_flags.relOffset + id * 4, u1);
    return { id, offset };
  };

  const addFlatMaterial = (desc: PbrMaterialDesc): number => {
    if (disposed) throw new Error("PbrMaterialBank has been disposed");
    if (materialCount >= matTbl.capacity) throw new RangeError(`PbrMaterials capacity (${matTbl.capacity}) exceeded`);
    const id = materialCount++;
    const bc = desc.baseColor ?? [1, 1, 1, 1];
    f4[0] = bc[0]; f4[1] = bc[1]; f4[2] = bc[2]; f4[3] = bc[3];
    device.queue.writeBuffer(materialsBuffer, matTbl.columns.base_color.relOffset + id * 16, f4);
    f4[0] = desc.roughness ?? 0.65; f4[1] = desc.metallic ?? 0.0; f4[2] = desc.aoStrength ?? 1.0; f4[3] = desc.alphaCutoff ?? 0.5;
    device.queue.writeBuffer(materialsBuffer, matTbl.columns.pbr_factors.relOffset + id * 16, f4);
    const em = desc.emissive ?? [0, 0, 0];
    f4[0] = em[0]; f4[1] = em[1]; f4[2] = em[2]; f4[3] = desc.uvScale ?? 1.0;
    device.queue.writeBuffer(materialsBuffer, matTbl.columns.emissive_uv.relOffset + id * 16, f4);
    const uvOff = desc.uvOffset ?? [0, 0];
    f4[0] = uvOff[0]; f4[1] = uvOff[1]; f4[2] = desc.normalScale ?? 1.0; f4[3] = desc.uvRotation ?? 0.0;
    device.queue.writeBuffer(materialsBuffer, matTbl.columns.uv_xform.relOffset + id * 16, f4);

    const hasTex = (desc.albedoLayer ?? PBR_NO_LAYER) !== PBR_NO_LAYER || (desc.normalLayer ?? PBR_NO_LAYER) !== PBR_NO_LAYER
      || (desc.ormLayer ?? PBR_NO_LAYER) !== PBR_NO_LAYER || (desc.emissiveLayer ?? PBR_NO_LAYER) !== PBR_NO_LAYER;
    u1[0] = (desc.flags ?? (hasTex ? PBR_MAT_FLAG.TEXTURE_ARRAY : PBR_MAT_FLAG.FLAT)) >>> 0;
    device.queue.writeBuffer(materialsBuffer, matTbl.columns.mat_flags.relOffset + id * 4, u1);
    u1[0] = (desc.albedoLayer ?? PBR_NO_LAYER) >>> 0; device.queue.writeBuffer(materialsBuffer, matTbl.columns.albedo_layer.relOffset + id * 4, u1);
    u1[0] = (desc.normalLayer ?? PBR_NO_LAYER) >>> 0; device.queue.writeBuffer(materialsBuffer, matTbl.columns.normal_layer.relOffset + id * 4, u1);
    u1[0] = (desc.ormLayer ?? PBR_NO_LAYER) >>> 0; device.queue.writeBuffer(materialsBuffer, matTbl.columns.orm_layer.relOffset + id * 4, u1);
    u1[0] = (desc.emissiveLayer ?? PBR_NO_LAYER) >>> 0; device.queue.writeBuffer(materialsBuffer, matTbl.columns.emissive_layer.relOffset + id * 4, u1);
    u1[0] = (desc.ntcSlot ?? PBR_NO_LAYER) >>> 0; device.queue.writeBuffer(materialsBuffer, matTbl.columns.ntc_slot.relOffset + id * 4, u1);
    return id;
  };

  const addTextureLayer = (image: DecodedRgbaImage, layerOpts: PbrTextureLayerOptions = {}): number => {
    if (disposed) throw new Error("PbrMaterialBank has been disposed");
    if (image.width <= 0 || image.height <= 0 || image.data.byteLength < image.width * image.height * 4) {
      throw new RangeError(`Invalid RGBA image (${image.width}x${image.height}, ${image.data.byteLength}B)`);
    }
    const flags = (layerOpts.srgb ? PBR_LAYER_FLAG.SRGB : 0) | (layerOpts.nearest ? PBR_LAYER_FLAG.NEAREST : 0)
      | (layerOpts.clampU ? PBR_LAYER_FLAG.CLAMP_U : 0) | (layerOpts.clampV ? PBR_LAYER_FLAG.CLAMP_V : 0);
    const { id, offset } = allocateLayer(image.width, image.height, flags);
    device.queue.writeBuffer(texelsBuffer, texTbl.columns.rgba.relOffset + offset * 4, image.data.buffer, image.data.byteOffset, image.width * image.height * 4);
    if (layerOpts.arraySlot !== undefined) uploadToArraySlot(layerOpts.arraySlot, image);
    return id;
  };

  const addGlbMaterial = async (mat: GlbMaterial, images: readonly GlbImageSlice[]): Promise<number> => {
    if (disposed) throw new Error("PbrMaterialBank has been disposed");
    const decodeRef = async (ref: { readonly imageIndex: number } | undefined, slotName: string): Promise<DecodedRgbaImage | null> => {
      if (!ref) return null;
      const slice = ref.imageIndex >= 0 ? images[ref.imageIndex] : undefined;
      if (!slice) {
        throw new RangeError(`GLB material "${mat.name}" ${slotName} imageIndex=${ref.imageIndex} out of range (${images.length})`);
      }
      return decodeGlbImageToRgba(slice);
    };
    const [albImg, nrmImg, mrImg, occImg, emImg] = await Promise.all([
      decodeRef(mat.baseColorTexture, "baseColorTexture"), decodeRef(mat.normalTexture, "normalTexture"),
      decodeRef(mat.metallicRoughnessTexture, "metallicRoughnessTexture"), decodeRef(mat.occlusionTexture, "occlusionTexture"),
      decodeRef(mat.emissiveTexture, "emissiveTexture"),
    ]);
    const ormImg = packOrmImages(occImg, mrImg);
    const imgs = [albImg, nrmImg, ormImg, emImg].filter((x): x is DecodedRgbaImage => x !== null);
    const neededTexels = imgs.reduce((acc, im) => acc + im.width * im.height, 0);
    preflightCapacity(1, imgs.length, neededTexels);

    const smp = mat.baseColorTexture?.sampler;
    const common = {
      nearest: smp?.magFilter === "nearest",
      clampU: smp?.addressModeU === "clamp-to-edge",
      clampV: smp?.addressModeV === "clamp-to-edge",
    };
    const albedoLayer = albImg ? addTextureLayer(albImg, { ...common, srgb: true, arraySlot: "albedo" }) : PBR_NO_LAYER;
    const normalLayer = nrmImg ? addTextureLayer(nrmImg, { ...common, srgb: false, arraySlot: "normal" }) : PBR_NO_LAYER;
    const ormLayer = ormImg ? addTextureLayer(ormImg, { ...common, srgb: false, arraySlot: "orm" }) : PBR_NO_LAYER;
    const emissiveLayer = emImg ? addTextureLayer(emImg, { ...common, srgb: true, arraySlot: "emissive" }) : PBR_NO_LAYER;
    const hasTex = albedoLayer !== PBR_NO_LAYER || normalLayer !== PBR_NO_LAYER || ormLayer !== PBR_NO_LAYER || emissiveLayer !== PBR_NO_LAYER;
    const flags = (hasTex ? PBR_MAT_FLAG.TEXTURE_ARRAY : PBR_MAT_FLAG.FLAT)
      | PBR_MAT_FLAG.GLB_VCOLOR_BAKED
      | (mat.alphaMode === "MASK" ? PBR_MAT_FLAG.ALPHA_MASK : 0)
      | (mat.doubleSided ? PBR_MAT_FLAG.DOUBLE_SIDED : 0);
    const xform = mat.baseColorTexture?.transform;
    return addFlatMaterial({
      baseColor: mat.baseColorFactor, roughness: mat.roughnessFactor, metallic: mat.metallicFactor,
      aoStrength: mat.occlusionTexture?.strength ?? 1.0, alphaCutoff: mat.alphaCutoff, emissive: mat.emissiveFactor,
      uvScale: xform ? xform.scale[0] : 1.0, uvOffset: xform ? xform.offset : [0, 0], uvRotation: xform ? xform.rotation : 0.0,
      normalScale: mat.normalTexture?.scale ?? 1.0, flags, albedoLayer, normalLayer, ormLayer, emissiveLayer,
    });
  };

  const addNtcMaterial = (blob: Uint8Array | NtcMaterialData, ntcOpts: AddNtcMaterialOptions = {}): number => {
    if (disposed) throw new Error("PbrMaterialBank has been disposed");
    const data = blob instanceof Uint8Array ? decodeNtcMaterial(blob) : blob;
    const w = Math.max(4, Math.floor(ntcOpts.width ?? 64));
    const h = Math.max(4, Math.floor(ntcOpts.height ?? 64));
    preflightCapacity(1, 3, w * h * 3);
    const alb = allocateLayer(w, h, PBR_LAYER_FLAG.SRGB);
    const nrm = allocateLayer(w, h, 0);
    const orm = allocateLayer(w, h, 0);
    if (ntcOpts.useGpuDecode !== false && device.features.has("shader-f16")) {
      if (!ntcDecoder) ntcDecoder = createNtcGpuDecoder(device, { label: `${tag}-ntc` });
      const enc = device.createCommandEncoder({ label: `${tag}-ntc-bake` });
      ntcDecoder.decodeIntoTexels(enc, data, texelsBuffer, {
        width: w, height: h, albedoOffset: alb.offset, normalOffset: nrm.offset, ormOffset: orm.offset,
      });
      device.queue.submit([enc.finish()]);
    } else {
      const baked = bakeNtcLayersCpu(data, w, h);
      device.queue.writeBuffer(texelsBuffer, texTbl.columns.rgba.relOffset + alb.offset * 4, baked.albedo.data.buffer, baked.albedo.data.byteOffset, baked.albedo.data.byteLength);
      device.queue.writeBuffer(texelsBuffer, texTbl.columns.rgba.relOffset + nrm.offset * 4, baked.normal.data.buffer, baked.normal.data.byteOffset, baked.normal.data.byteLength);
      device.queue.writeBuffer(texelsBuffer, texTbl.columns.rgba.relOffset + orm.offset * 4, baked.orm.data.buffer, baked.orm.data.byteOffset, baked.orm.data.byteLength);
    }
    return addFlatMaterial({
      baseColor: ntcOpts.baseColor ?? [1, 1, 1, 1], roughness: ntcOpts.roughness ?? 1.0,
      metallic: ntcOpts.metallic ?? 1.0, aoStrength: ntcOpts.aoStrength ?? 1.0,
      flags: PBR_MAT_FLAG.NTC, albedoLayer: alb.id, normalLayer: nrm.id, ormLayer: orm.id, ntcSlot: ntcCount++,
    });
  };

  // Reserve slot 0 as neutral default solid PBR material.
  addFlatMaterial({ baseColor: [0.8, 0.8, 0.8, 1.0], roughness: 0.65, metallic: 0.0, aoStrength: 1.0, flags: PBR_MAT_FLAG.FLAT });

  return {
    materialsBuffer, layersBuffer, texelsBuffer,
    albedoArray, albedoArrayView, normalArray, normalArrayView, ormArray, ormArrayView, emissiveArray, emissiveArrayView,
    get materialCount() { return materialCount; },
    get layerCount() { return layerCount; },
    get texelCursor() { return texelCursor; },
    materialCapacity: matTbl.capacity, layerCapacity: layTbl.capacity, texelCapacity: texTbl.capacity,
    get disposed() { return disposed; },
    addFlatMaterial, addTextureLayer, addGlbMaterial,
    async addGlbSceneMaterials(scene) {
      const ids: number[] = [];
      for (const m of scene.materials) ids.push(await addGlbMaterial(m, scene.images));
      return ids;
    },
    addNtcMaterial,
    dispose() {
      if (disposed) return;
      disposed = true;
      ntcDecoder?.dispose(); ntcDecoder = null;
      for (let i = ownedTexs.length - 1; i >= 0; i--) ownedTexs[i]?.destroy();
      for (let i = ownedBufs.length - 1; i >= 0; i--) ownedBufs[i]?.destroy();
    },
  };
}
