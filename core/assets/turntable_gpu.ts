// Internal WebGPU helpers for `core/assets/turntable.ts` (transactional buffers, synchronous
// validation error scopes, pass encoding, and tightly-packed RGBA8 alpha-mask readback).

import type { CoreRenderTargets } from "../render/targets.ts";
import {
  isAssetCatalog,
  resolveAsset,
  type AssetCatalog,
  type AssetDefinition,
  type ResolvedAssetEntry,
} from "./catalog.ts";
import { computeAlphaMaskCoverage, type TileCoverageMetrics } from "./sheet.ts";

export const BUF_MAP_READ = 0x0001;
export const BUF_COPY_DST = 0x0008;
export const BUF_UNIFORM = 0x0040;
export const BUF_STORAGE = 0x0080;
export const TEX_COPY_SRC = 0x01;
export const TEX_RENDER_ATTACHMENT = 0x10;

export function resolveTurntableTargets(
  input: AssetDefinition | ResolvedAssetEntry | AssetCatalog,
  assetId: string | undefined,
): readonly ResolvedAssetEntry[] {
  if (isAssetCatalog(input)) {
    if (assetId !== undefined) {
      if (!input.has(assetId)) throw new Error(`renderAssetSheet: unknown assetId "${assetId}" in catalog`);
      return [input.get(assetId)];
    }
    const list = input.list();
    if (list.length === 0) throw new RangeError("renderAssetSheet: catalog contains 0 assets");
    return list;
  }
  const resolved = resolveAsset(input);
  if (assetId !== undefined && resolved.id !== assetId) {
    throw new Error(`renderAssetSheet: assetId "${assetId}" does not match "${resolved.id}"`);
  }
  return [resolved];
}

/** Runs synchronous GPU work inside a validation scope that is ALWAYS popped before any `await`. */
export function runValidationScoped<T>(
  device: GPUDevice,
  scopes: Promise<GPUError | null>[],
  fn: () => T,
): T {
  const canScope = typeof device.pushErrorScope === "function" && typeof device.popErrorScope === "function";
  if (canScope) device.pushErrorScope("validation");
  try {
    return fn();
  } finally {
    if (canScope) scopes.push(device.popErrorScope());
  }
}

export function destroyAllGpu(items: ReadonlyArray<{ destroy(): void }>): void {
  for (let i = items.length - 1; i >= 0; i--) {
    try {
      items[i]?.destroy();
    } catch {
      // Best-effort rollback cleanup
    }
  }
}

export function createStorageUploadBuffer(
  device: GPUDevice,
  label: string,
  data: ArrayBufferView,
  owned: GPUBuffer[],
): GPUBuffer {
  const size = Math.max(16, (data.byteLength + 15) & ~15);
  const buf = device.createBuffer({ label, size, usage: BUF_STORAGE | BUF_COPY_DST });
  owned.push(buf);
  if (data.byteLength > 0) {
    device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
  }
  return buf;
}

export function beginTurntableRenderPass(
  enc: GPUCommandEncoder,
  renderTargets: CoreRenderTargets,
  colorView: GPUTextureView,
  msaaCount: 1 | 4,
  clearValue: GPUColorDict,
): GPURenderPassEncoder {
  const colorAttachment: GPURenderPassColorAttachment =
    msaaCount > 1 && renderTargets.msaaColorView
      ? { view: renderTargets.msaaColorView, resolveTarget: colorView, loadOp: "clear", storeOp: "discard", clearValue }
      : { view: colorView, loadOp: "clear", storeOp: "store", clearValue };
  return enc.beginRenderPass({
    colorAttachments: [colorAttachment],
    depthStencilAttachment: {
      view: renderTargets.depthView,
      depthClearValue: 1.0,
      depthLoadOp: "clear",
      depthStoreOp: "discard",
    },
  });
}

export async function flushValidationScopes(scopes: Promise<GPUError | null>[]): Promise<void> {
  if (scopes.length === 0) return;
  const pending = scopes.splice(0, scopes.length);
  const results = await Promise.all(pending);
  for (const err of results) {
    if (err !== null) {
      throw new Error(`renderAssetSheet: WebGPU validation error: ${err.message}`);
    }
  }
}

export interface TileReadbackResult {
  readonly rgba: Uint8Array;
  readonly coverage: TileCoverageMetrics;
}

export async function readbackSubmittedTile(
  device: GPUDevice,
  scopes: Promise<GPUError | null>[],
  readbackBuf: GPUBuffer,
  width: number,
  height: number,
  bytesPerRow: number,
): Promise<TileReadbackResult> {
  await flushValidationScopes(scopes);
  const mapPromise = runValidationScoped(device, scopes, () => readbackBuf.mapAsync(BUF_MAP_READ));
  try {
    await mapPromise;
  } catch (err) {
    const pending = scopes.splice(0, scopes.length);
    const results = await Promise.all(pending);
    for (const gpuErr of results) {
      if (gpuErr !== null) {
        throw new Error(`renderAssetSheet: WebGPU validation error: ${gpuErr.message}`, { cause: err });
      }
    }
    throw err;
  }
  await flushValidationScopes(scopes);
  let unmapped = false;
  try {
    const mapped = new Uint8Array(readbackBuf.getMappedRange());
    const tightRow = width * 4;
    const out = new Uint8Array(tightRow * height);
    for (let y = 0; y < height; y++) {
      const srcOff = y * bytesPerRow;
      out.set(mapped.subarray(srcOff, srcOff + tightRow), y * tightRow);
    }
    readbackBuf.unmap();
    unmapped = true;
    const coverage = computeAlphaMaskCoverage(out, width, height, 1);
    for (let i = 3; i < out.byteLength; i += 4) out[i] = 255;
    return { rgba: out, coverage };
  } finally {
    if (!unmapped) {
      try { readbackBuf.unmap(); } catch { /* device lost */ }
    }
  }
}
