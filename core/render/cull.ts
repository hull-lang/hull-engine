// Domain-neutral GPU-driven frustum culling & indirect draw compaction host over
// `core/render/cull.hull?compute` + `core/render/cull.hull?wasm` (`HULL_LAYOUT` / `GPU_TABLES`).
// Metal-safe 3-pass `dispatchChainedCompute` (reset -> cull -> clamp) and 0/0/0 leak cleanup.

import {
  createShaderBindGroup,
  dispatchChainedCompute,
  type ComputeDispatchSpec,
} from "@hull-lang/sdk";
import cullComputeWgsl, {
  ENTRY_BINDINGS,
  ENTRY_POINTS,
  GPU_TABLES,
  STRUCT_SIZES,
} from "./cull.hull?compute";
import { HULL_LAYOUT } from "./cull.hull?wasm";

const BUF_COPY_SRC = 0x0004;
const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;
const BUF_INDIRECT = 0x0100;
const WORKGROUP_SIZE = 64;

export const CULL_MAX_ITEMS = GPU_TABLES.CullVisible.capacity;
export const CULL_MAX_BATCHES = 8;
export const CULL_INDIRECT_STRIDE_BYTES = 20;
export const CULL_INDIRECT_ARGS_OFFSET = GPU_TABLES.CullIndirect.columns.args.relOffset;
export const CULL_INDIRECT_SLAB_BYTES = GPU_TABLES.CullIndirect.byteLength;
export const CULL_VISIBLE_INDICES_OFFSET = GPU_TABLES.CullVisible.columns.indices.relOffset;
export const CULL_VISIBLE_SLAB_BYTES = GPU_TABLES.CullVisible.byteLength;

const CULL_ITEMS_TBL = HULL_LAYOUT.tables.CullItems;
export const CULL_ITEMS_CX_OFFSET = CULL_ITEMS_TBL.columns.cx.offset - CULL_ITEMS_TBL.baseOffset;
export const CULL_ITEMS_CY_OFFSET = CULL_ITEMS_TBL.columns.cy.offset - CULL_ITEMS_TBL.baseOffset;
export const CULL_ITEMS_CZ_OFFSET = CULL_ITEMS_TBL.columns.cz.offset - CULL_ITEMS_TBL.baseOffset;
export const CULL_ITEMS_PACKED_OFFSET = CULL_ITEMS_TBL.columns.packed.offset - CULL_ITEMS_TBL.baseOffset;
export const CULL_ITEMS_RADIUS_OFFSET = CULL_ITEMS_TBL.columns.radius.offset - CULL_ITEMS_TBL.baseOffset;
export const CULL_ITEMS_SLAB_BYTES = STRUCT_SIZES.CullItemsSlab;

/** Draw template for non-indexed (`drawIndirect`) or indexed (`drawIndexedIndirect`) batches. */
export interface CullDrawTemplate {
  /** Vertex count (non-indexed) or index count (indexed). */
  readonly count: number;
  /** First vertex (non-indexed) or first index (indexed). */
  readonly first?: number;
  /** Base vertex (indexed) or first instance (non-indexed). */
  readonly baseOrFirstInstance?: number;
  /** First instance (indexed; ignored by non-indexed drawIndirect). */
  readonly firstInstance?: number;
}

export interface GpuFrustumCullerOptions {
  readonly device: GPUDevice;
  /** Non-indexed or indexed draw templates for batches 0..N-1 (1..8 batches). */
  readonly batches: readonly CullDrawTemplate[];
  /** When supplied, culls `Transforms` directly (`cull_transforms`). */
  readonly transformsBuffer?: GPUBuffer;
  /** When supplied (and `transformsBuffer` is omitted), binds caller's zero-copy `CullItems` buffer. */
  readonly itemsBuffer?: GPUBuffer;
  /** Bounding sphere multiplier applied to `Transforms.scale` (default 1.0). */
  readonly radiusScale?: number;
  /** Minimum bounding sphere radius in world units (default 0.5). */
  readonly minRadius?: number;
  /** Test the far frustum plane in addition to left/right/bottom/top/near (default true). */
  readonly testFarPlane?: boolean;
  /** Add `COPY_SRC` usage to `indirectBuffer`/`visibleBuffer` for GPU readback tests (default false). */
  readonly allowReadback?: boolean;
  /** Optional debug label prefix. */
  readonly label?: string;
}

export interface GpuFrustumCuller {
  readonly indirectBuffer: GPUBuffer;
  readonly visibleBuffer: GPUBuffer;
  readonly itemsBuffer: GPUBuffer | null;
  readonly batchCount: number;
  readonly batchStride: number;
  readonly disposed: boolean;
  /** Byte offset into `indirectBuffer` for `drawIndirect` / `drawIndexedIndirect` of `batchIdx`. */
  batchIndirectOffset(batchIdx: number): number;
  /** Element base index into `CullVisible.indices` for `batchIdx` (`batchIdx * batchStride`). */
  batchBase(batchIdx: number): number;
  /** Uploads SoA `CullItems` columns (when culler owns `itemsBuffer`). */
  uploadItems(
    cx: Float32Array, cy: Float32Array, cz: Float32Array,
    radius: Float32Array, packed: Uint32Array, itemCount: number,
  ): void;
  /** Encodes GPU batch-counter reset + frustum cull + batch clamp via Metal-safe chained passes. */
  encode(encoder: GPUCommandEncoder, viewProj: Float32Array, itemCount: number): void;
  dispose(): void;
}

/** Packs `(batchId, active, sourceIdx)` into `CullItems.packed[i]` layout. */
export function packCullItemMeta(batchId: number, active: boolean, sourceIdx: number): number {
  return ((sourceIdx & 0x07ffffff) << 5) | (active ? 16 : 0) | (batchId & 7);
}

/** Writes static WebGPU draw templates into a `CullIndirect` storage+indirect buffer. */
export function writeCullIndirectTemplates(
  queue: GPUQueue,
  indirectBuffer: GPUBuffer,
  batches: readonly CullDrawTemplate[],
): void {
  if (batches.length < 1 || batches.length > CULL_MAX_BATCHES) {
    throw new RangeError(`batches.length must be in [1, ${CULL_MAX_BATCHES}], got ${batches.length}`);
  }
  const header = new Uint32Array([GPU_TABLES.CullIndirect.capacity, 0]);
  queue.writeBuffer(indirectBuffer, 0, header);
  const args = new Uint32Array(CULL_MAX_BATCHES * 5);
  for (let b = 0; b < batches.length; b++) {
    const tpl = batches[b];
    if (!tpl) continue;
    const o = b * 5;
    args[o] = tpl.count >>> 0;
    args[o + 1] = 0;
    args[o + 2] = (tpl.first ?? 0) >>> 0;
    args[o + 3] = (tpl.baseOrFirstInstance ?? 0) >>> 0;
    args[o + 4] = (tpl.firstInstance ?? 0) >>> 0;
  }
  queue.writeBuffer(indirectBuffer, CULL_INDIRECT_ARGS_OFFSET, args);
}

export function createGpuFrustumCuller(opts: GpuFrustumCullerOptions): GpuFrustumCuller {
  const { device } = opts;
  const label = opts.label ?? "hull-core-cull";
  if (opts.batches.length < 1 || opts.batches.length > CULL_MAX_BATCHES) {
    throw new RangeError(`batches.length must be in [1, ${CULL_MAX_BATCHES}], got ${opts.batches.length}`);
  }
  const batchCount = opts.batches.length;
  const batchStride = Math.floor(CULL_MAX_ITEMS / batchCount);
  const radiusScale = opts.radiusScale ?? 1.0;
  const minRadius = opts.minRadius ?? 0.5;
  const testFar = opts.testFarPlane ?? true;
  const readbackBit = opts.allowReadback === true ? BUF_COPY_SRC : 0;
  const useTransforms = opts.transformsBuffer !== undefined;

  if (STRUCT_SIZES.CullIndirectSlab !== CULL_INDIRECT_SLAB_BYTES) {
    throw new Error(`CullIndirectSlab mismatch: ${STRUCT_SIZES.CullIndirectSlab} != ${CULL_INDIRECT_SLAB_BYTES}`);
  }
  if (STRUCT_SIZES.CullVisibleSlab !== CULL_VISIBLE_SLAB_BYTES) {
    throw new Error(`CullVisibleSlab mismatch: ${STRUCT_SIZES.CullVisibleSlab} != ${CULL_VISIBLE_SLAB_BYTES}`);
  }
  if (CULL_ITEMS_TBL.totalBytes !== CULL_ITEMS_SLAB_BYTES) {
    throw new Error(`CullItemsSlab mismatch: ${CULL_ITEMS_TBL.totalBytes} != ${CULL_ITEMS_SLAB_BYTES}`);
  }

  const owned: GPUBuffer[] = [];
  let uniformBuffer: GPUBuffer, indirectBuffer: GPUBuffer, visibleBuffer: GPUBuffer;
  let itemsBuffer: GPUBuffer | null = null, ownsItemsBuffer = false;
  let resetPipeline: GPUComputePipeline, cullPipeline: GPUComputePipeline, clampPipeline: GPUComputePipeline;
  let resetBindGroup: GPUBindGroup, cullBindGroup: GPUBindGroup, clampBindGroup: GPUBindGroup;

  try {
    uniformBuffer = device.createBuffer({
      label: `${label}-uniforms`,
      size: STRUCT_SIZES.CullUniformsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(uniformBuffer);

    indirectBuffer = device.createBuffer({
      label: `${label}-indirect`,
      size: CULL_INDIRECT_SLAB_BYTES,
      usage: BUF_STORAGE | BUF_INDIRECT | BUF_COPY_DST | readbackBit,
    });
    owned.push(indirectBuffer);

    visibleBuffer = device.createBuffer({
      label: `${label}-visible`,
      size: CULL_VISIBLE_SLAB_BYTES,
      usage: BUF_STORAGE | BUF_COPY_DST | readbackBit,
    });
    owned.push(visibleBuffer);

    if (!useTransforms) {
      if (opts.itemsBuffer !== undefined) {
        itemsBuffer = opts.itemsBuffer;
      } else {
        itemsBuffer = device.createBuffer({
          label: `${label}-items`,
          size: CULL_ITEMS_SLAB_BYTES,
          usage: BUF_STORAGE | BUF_COPY_DST,
        });
        owned.push(itemsBuffer);
        ownsItemsBuffer = true;
      }
    }

    const module = device.createShaderModule({ label: `${label}-compute`, code: cullComputeWgsl });

    resetPipeline = device.createComputePipeline({
      label: `${label}-reset-pipe`,
      layout: "auto",
      compute: { module, entryPoint: ENTRY_POINTS.cull_reset_batches },
    });
    resetBindGroup = createShaderBindGroup(
      device, resetPipeline, ENTRY_BINDINGS.cull_reset_batches, 0,
      { _tbl_CullUniforms: uniformBuffer, _tbl_CullIndirect: indirectBuffer },
      { label: `${label}-reset-bg` },
    );

    clampPipeline = device.createComputePipeline({
      label: `${label}-clamp-pipe`,
      layout: "auto",
      compute: { module, entryPoint: ENTRY_POINTS.cull_clamp_batches },
    });
    clampBindGroup = createShaderBindGroup(
      device, clampPipeline, ENTRY_BINDINGS.cull_clamp_batches, 0,
      { _tbl_CullUniforms: uniformBuffer, _tbl_CullIndirect: indirectBuffer },
      { label: `${label}-clamp-bg` },
    );

    if (useTransforms && opts.transformsBuffer !== undefined) {
      cullPipeline = device.createComputePipeline({
        label: `${label}-transforms-pipe`, layout: "auto",
        compute: { module, entryPoint: ENTRY_POINTS.cull_transforms },
      });
      cullBindGroup = createShaderBindGroup(
        device, cullPipeline, ENTRY_BINDINGS.cull_transforms, 0,
        {
          _tbl_CullUniforms: uniformBuffer, _tbl_Transforms: opts.transformsBuffer,
          _tbl_CullVisible: visibleBuffer, _tbl_CullIndirect: indirectBuffer,
        },
        { label: `${label}-transforms-bg` },
      );
    } else if (itemsBuffer !== null) {
      cullPipeline = device.createComputePipeline({
        label: `${label}-items-pipe`, layout: "auto",
        compute: { module, entryPoint: ENTRY_POINTS.cull_items },
      });
      cullBindGroup = createShaderBindGroup(
        device, cullPipeline, ENTRY_BINDINGS.cull_items, 0,
        {
          _tbl_CullUniforms: uniformBuffer, _tbl_CullItems: itemsBuffer,
          _tbl_CullVisible: visibleBuffer, _tbl_CullIndirect: indirectBuffer,
        },
        { label: `${label}-items-bg` },
      );
    } else {
      throw new Error("GpuFrustumCuller requires either transformsBuffer or items mode");
    }
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) { try { owned[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  writeCullIndirectTemplates(device.queue, indirectBuffer, opts.batches);
  const visHdr = new Uint32Array([CULL_MAX_ITEMS, 0]);
  device.queue.writeBuffer(visibleBuffer, 0, visHdr);
  if (itemsBuffer !== null && ownsItemsBuffer) {
    device.queue.writeBuffer(itemsBuffer, 0, visHdr);
  }

  const uniformScratch = new Float32Array(STRUCT_SIZES.CullUniformsUniform / 4);
  const cullWorkgroups: [number, number, number] = [1, 1, 1];
  const specs: readonly [ComputeDispatchSpec, ComputeDispatchSpec, ComputeDispatchSpec] = [
    { label: `${label}-reset`, pipeline: resetPipeline, bindGroups: [resetBindGroup], workgroups: [1, 1, 1] },
    { label: `${label}-compact`, pipeline: cullPipeline, bindGroups: [cullBindGroup], workgroups: cullWorkgroups },
    { label: `${label}-clamp`, pipeline: clampPipeline, bindGroups: [clampBindGroup], workgroups: [1, 1, 1] },
  ];
  const resetOnlySpecs: readonly [ComputeDispatchSpec] = [specs[0]];
  const encodedEncoders = new WeakSet<GPUCommandEncoder>();

  let disposed = false;

  const assertBatchIdx = (batchIdx: number): void => {
    if (!Number.isInteger(batchIdx) || batchIdx < 0 || batchIdx >= batchCount) {
      throw new RangeError(`batchIdx out of range [0, ${batchCount - 1}]: ${batchIdx}`);
    }
  };

  const batchIndirectOffset = (batchIdx: number): number => {
    assertBatchIdx(batchIdx);
    return CULL_INDIRECT_ARGS_OFFSET + batchIdx * CULL_INDIRECT_STRIDE_BYTES;
  };

  const batchBase = (batchIdx: number): number => {
    assertBatchIdx(batchIdx);
    return batchIdx * batchStride;
  };

  const uploadItems = (
    cx: Float32Array, cy: Float32Array, cz: Float32Array,
    radius: Float32Array, packed: Uint32Array, itemCount: number,
  ): void => {
    if (disposed || itemsBuffer === null) return;
    const n = Math.max(0, Math.min(CULL_MAX_ITEMS, itemCount | 0));
    if (n === 0) return;
    const bytes = n * 4;
    device.queue.writeBuffer(itemsBuffer, CULL_ITEMS_CX_OFFSET, cx.buffer, cx.byteOffset, bytes);
    device.queue.writeBuffer(itemsBuffer, CULL_ITEMS_CY_OFFSET, cy.buffer, cy.byteOffset, bytes);
    device.queue.writeBuffer(itemsBuffer, CULL_ITEMS_CZ_OFFSET, cz.buffer, cz.byteOffset, bytes);
    device.queue.writeBuffer(itemsBuffer, CULL_ITEMS_RADIUS_OFFSET, radius.buffer, radius.byteOffset, bytes);
    device.queue.writeBuffer(itemsBuffer, CULL_ITEMS_PACKED_OFFSET, packed.buffer, packed.byteOffset, bytes);
  };

  const encode = (encoder: GPUCommandEncoder, viewProj: Float32Array, itemCount: number): void => {
    if (disposed) return;
    if (encodedEncoders.has(encoder)) {
      throw new Error(
        "GpuFrustumCuller.encode() called twice on the same GPUCommandEncoder; create one culler per view/pass",
      );
    }
    encodedEncoders.add(encoder);
    const n = Math.max(0, Math.min(CULL_MAX_ITEMS, itemCount | 0));
    // CullUniformsUniform std140 layout (96B): params0@0, params1@4, vp_c0..vp_c3@8..23.
    uniformScratch[0] = n; uniformScratch[1] = batchCount; uniformScratch[2] = batchStride; uniformScratch[3] = radiusScale;
    uniformScratch[4] = minRadius; uniformScratch[5] = testFar ? 1.0 : 0.0; uniformScratch[6] = 0; uniformScratch[7] = 0;
    uniformScratch.set(viewProj.subarray(0, 16), 8);
    device.queue.writeBuffer(uniformBuffer, 0, uniformScratch.buffer, uniformScratch.byteOffset, uniformScratch.byteLength);
    if (n === 0) { dispatchChainedCompute(encoder, resetOnlySpecs); return; }
    cullWorkgroups[0] = Math.ceil(n / WORKGROUP_SIZE);
    dispatchChainedCompute(encoder, specs);
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    for (let i = owned.length - 1; i >= 0; i--) {
      owned[i]?.destroy();
    }
  };

  return {
    get indirectBuffer() { return indirectBuffer; },
    get visibleBuffer() { return visibleBuffer; },
    get itemsBuffer() { return itemsBuffer; },
    batchCount,
    batchStride,
    get disposed() { return disposed; },
    batchIndirectOffset,
    batchBase,
    uploadItems,
    encode,
    dispose,
  };
}
