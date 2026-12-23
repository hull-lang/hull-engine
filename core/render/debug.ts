// Domain-neutral debug line-list render pass compiled from `core/render/debug.hull?render`.
// Zero hand-written WGSL, typed @hull-lang/sdk bind groups, transactional init, zero per-frame allocs.

import { createRenderBindGroup } from "@hull-lang/sdk";
import debugShader, {
  ENTRY_BINDINGS,
  ENTRY_POINTS,
  STRUCT_SIZES,
} from "./debug.hull?render";
import { HULL_LAYOUT } from "./debug.hull?wasm";

const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;
const BUF_COPY_DST = 0x0008;
const MAX_DEBUG_SEGMENTS = HULL_LAYOUT.tables.DebugDraws.capacity;

export interface DebugLinePassOptions {
  readonly device: GPUDevice;
  readonly targetFormat: GPUTextureFormat;
  readonly sampleCount?: number;
  readonly depthFormat?: GPUTextureFormat;
  readonly depthCompare?: GPUCompareFunction;
}

export class DebugLinePass {
  private readonly device: GPUDevice;
  private readonly pipeline: GPURenderPipeline;
  private readonly uniformBuffer: GPUBuffer;
  private readonly drawsBuffer: GPUBuffer;
  private readonly bindGroup: GPUBindGroup;
  private readonly uniformScratch = new Float32Array(STRUCT_SIZES.DebugUniformsUniform / 4);
  private segmentCount = 0;
  private disposed = false;

  constructor(opts: DebugLinePassOptions) {
    this.device = opts.device;
    const owned: GPUBuffer[] = [];
    try {
      this.uniformBuffer = this.device.createBuffer({
        label: "core-debug-uniforms",
        size: STRUCT_SIZES.DebugUniformsUniform,
        usage: BUF_UNIFORM | BUF_COPY_DST,
      });
      owned.push(this.uniformBuffer);

      this.drawsBuffer = this.device.createBuffer({
        label: "core-debug-draws",
        size: STRUCT_SIZES.DebugDrawsSlab,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
      owned.push(this.drawsBuffer);

      const module = this.device.createShaderModule({
        label: "core-debug-shader",
        code: debugShader,
      });

      this.pipeline = this.device.createRenderPipeline({
        label: "core-debug-line-pipeline",
        layout: "auto",
        vertex: {
          module,
          entryPoint: ENTRY_POINTS.vs_debug,
        },
        fragment: {
          module,
          entryPoint: ENTRY_POINTS.fs_debug,
          targets: [
            {
              format: opts.targetFormat,
              blend: {
                color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
                alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
              },
            },
          ],
        },
        primitive: {
          topology: "line-list",
        },
        depthStencil: {
          format: opts.depthFormat ?? "depth24plus",
          depthWriteEnabled: false,
          depthCompare: opts.depthCompare ?? "less-equal",
        },
        multisample: {
          count: opts.sampleCount ?? 4,
        },
      });

      this.bindGroup = createRenderBindGroup(
        this.device,
        this.pipeline,
        ENTRY_BINDINGS.vs_debug,
        ENTRY_BINDINGS.fs_debug,
        0,
        {
          _tbl_DebugUniforms: this.uniformBuffer,
          _tbl_DebugDraws: this.drawsBuffer,
        },
        { label: "core-debug-bg" },
      );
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

  /** Uploads camera `viewProj`, optional flags0 `[opacity, 0, 0, 0]`, and raw DebugDraws slab bytes. */
  upload(
    viewProj: Float32Array,
    debugDrawsBytes: Uint8Array,
    segmentCount: number,
    opacity = 1.0,
  ): void {
    if (this.disposed) return;
    const clamped = Math.max(0, Math.min(MAX_DEBUG_SEGMENTS, Math.floor(segmentCount)));
    this.segmentCount = clamped;
    if (clamped === 0) return;

    // DebugUniformsUniform std140 layout: flags0 @ offset 0 (4 floats), view_proj @ offset 16 (16 floats).
    this.uniformScratch[0] = opacity;
    this.uniformScratch[1] = 0;
    this.uniformScratch[2] = 0;
    this.uniformScratch[3] = 0;
    for (let i = 0; i < 16; i++) {
      this.uniformScratch[4 + i] = viewProj[i] ?? 0;
    }
    this.device.queue.writeBuffer(
      this.uniformBuffer,
      0,
      this.uniformScratch.buffer,
      this.uniformScratch.byteOffset,
      this.uniformScratch.byteLength,
    );

    const copyBytes = Math.min(debugDrawsBytes.byteLength, STRUCT_SIZES.DebugDrawsSlab);
    if (copyBytes > 0) {
      this.device.queue.writeBuffer(
        this.drawsBuffer,
        0,
        debugDrawsBytes.buffer,
        debugDrawsBytes.byteOffset,
        copyBytes,
      );
    }
  }

  /** Issues instanced line-list draw for the currently uploaded debug segments. */
  draw(pass: GPURenderPassEncoder): void {
    if (this.disposed || this.segmentCount === 0) return;
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(2, this.segmentCount, 0, 0);
  }

  get activeSegmentCount(): number {
    return this.disposed ? 0 : this.segmentCount;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.segmentCount = 0;
    this.uniformBuffer.destroy();
    this.drawsBuffer.destroy();
  }
}

export function createDebugLinePass(opts: DebugLinePassOptions): DebugLinePass {
  return new DebugLinePass(opts);
}
