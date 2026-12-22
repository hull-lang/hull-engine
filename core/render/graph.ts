// Thin domain-neutral wrappers over @hull-lang/sdk pass timing and GPU leak guard primitives.

import {
  createGpuPassTimer,
  installGpuLeakGuard,
  type GpuLeakGuardDeviceLike,
  type GpuLeakGuardHandle,
  type GpuLeakGuardOptions,
  type GpuPassTimerDeviceLike,
  type GpuPassTimerEncoderLike,
  type GpuPassTimerHandle,
  type GpuPassTimestampWrites,
  type GpuQuerySetLike,
  type GpuReadbackBufferLike,
  type GpuResourceDelta,
  type GpuResourceStats,
} from "@hull-lang/sdk";

export type {
  GpuLeakGuardHandle,
  GpuLeakGuardOptions,
  GpuPassTimestampWrites,
  GpuResourceDelta,
  GpuResourceStats,
};

export interface CorePassTimer<
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
> {
  readonly supported: boolean;
  readonly labels: readonly string[];
  passWrites(index: number): GpuPassTimestampWrites<TQuerySet> | undefined;
  resolve(encoder: GpuPassTimerEncoderLike<TQuerySet, TBuffer>): void;
  markSubmitted(): void;
  poll(): void;
  getPassUs(): Readonly<Record<string, number>>;
  dispose(): void;
}

/** Creates a zero-allocation double-buffered WebGPU per-pass timestamp timer. */
export function createCorePassTimer<
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
>(
  device: GpuPassTimerDeviceLike<TQuerySet, TBuffer>,
  passLabels: readonly string[],
): CorePassTimer<TQuerySet, TBuffer> {
  const labels = passLabels.slice();
  const inner: GpuPassTimerHandle<TQuerySet, TBuffer> = createGpuPassTimer(device, labels);
  return {
    get supported() {
      return inner.supported;
    },
    labels,
    passWrites: (index) => inner.passWrites(index),
    resolve: (encoder) => inner.resolve(encoder),
    markSubmitted: () => inner.markSubmitted(),
    poll: () => inner.poll(),
    getPassUs: () => inner.getPassUs(),
    dispose: () => inner.dispose(),
  };
}

/** Installs the @hull-lang/sdk GPU resource leak & TBDR MSAA storeOp guard on `device`. */
export function installCoreGpuLeakGuard(
  device: GpuLeakGuardDeviceLike,
  opts: GpuLeakGuardOptions = {},
): GpuLeakGuardHandle {
  return installGpuLeakGuard(device, opts);
}
