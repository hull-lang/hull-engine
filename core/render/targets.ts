// Transactional WebGPU depth + MSAA color render target allocator and teardown.
// Guarantees zero leaked GPUTextures if any allocation step throws.

export interface CoreRenderTargets {
  readonly width: number;
  readonly height: number;
  readonly format: GPUTextureFormat;
  readonly msaaCount: number;
  readonly sampleableDepth: boolean;
  readonly depthTexture: GPUTexture;
  readonly depthView: GPUTextureView;
  readonly msaaColorTexture: GPUTexture | null;
  readonly msaaColorView: GPUTextureView | null;
}

export interface CoreRenderTargetOptions {
  readonly sampleableDepth?: boolean;
  readonly depthFormat?: "depth24plus" | "depth32float";
  readonly copyableDepth?: boolean;
}

const TEX_COPY_SRC = 0x01;
const TEX_TEXTURE_BINDING = 0x04;
const TEX_RENDER_ATTACHMENT = 0x10;

/**
 * Allocates depth (`depth24plus`) and optional MSAA color targets transactionally.
 * If creating any texture or view throws, all previously created textures are destroyed
 * before the error is rethrown.
 */
export function createCoreRenderTargets(
  device: GPUDevice,
  width: number,
  height: number,
  format: GPUTextureFormat,
  msaaCount = 4,
  sampleableDepthOrOpts: boolean | CoreRenderTargetOptions = false,
): CoreRenderTargets {
  const safeW = Math.max(1, Math.floor(width));
  const safeH = Math.max(1, Math.floor(height));
  if (msaaCount !== 1 && msaaCount !== 4) {
    throw new RangeError(`createCoreRenderTargets: msaaCount must be 1 or 4 (got ${msaaCount})`);
  }
  const sampleableDepth =
    typeof sampleableDepthOrOpts === "boolean"
      ? sampleableDepthOrOpts
      : sampleableDepthOrOpts.sampleableDepth === true;
  const depthFormat: GPUTextureFormat =
    typeof sampleableDepthOrOpts === "boolean"
      ? "depth24plus"
      : (sampleableDepthOrOpts.depthFormat ?? "depth24plus");
  const copyableDepth =
    typeof sampleableDepthOrOpts !== "boolean" && sampleableDepthOrOpts.copyableDepth === true;
  if (copyableDepth && depthFormat !== "depth32float") {
    throw new RangeError('createCoreRenderTargets: copyableDepth requires depthFormat="depth32float"');
  }
  const depthUsage =
    TEX_RENDER_ATTACHMENT |
    (sampleableDepth ? TEX_TEXTURE_BINDING : 0) |
    (copyableDepth ? TEX_COPY_SRC : 0);

  const owned: GPUTexture[] = [];
  try {
    const depthTexture = device.createTexture({
      label: "core-depth",
      size: [safeW, safeH, 1],
      format: depthFormat,
      sampleCount: msaaCount,
      usage: depthUsage,
    });
    owned.push(depthTexture);
    const depthView = depthTexture.createView();

    let msaaColorTexture: GPUTexture | null = null;
    let msaaColorView: GPUTextureView | null = null;
    if (msaaCount > 1) {
      msaaColorTexture = device.createTexture({
        label: "core-msaa-color",
        size: [safeW, safeH, 1],
        format,
        sampleCount: msaaCount,
        usage: TEX_RENDER_ATTACHMENT,
      });
      owned.push(msaaColorTexture);
      msaaColorView = msaaColorTexture.createView();
    }

    return {
      width: safeW,
      height: safeH,
      format,
      msaaCount,
      sampleableDepth,
      depthTexture,
      depthView,
      msaaColorTexture,
      msaaColorView,
    };
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) {
      try {
        owned[i]?.destroy();
      } catch {
        // Best-effort rollback cleanup
      }
    }
    throw err;
  }
}

/** Idempotently destroys all GPU textures owned by `targets`. */
export function destroyCoreRenderTargets(targets: CoreRenderTargets | null | undefined): void {
  if (!targets) return;
  targets.depthTexture.destroy();
  targets.msaaColorTexture?.destroy();
}
