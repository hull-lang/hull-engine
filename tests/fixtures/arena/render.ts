// WebGPU renderer for fixture-arena built strictly over core/render/*, @hull-lang/sdk,
// and pure .hull -> WGSL shaders (`arena_render.hull?render`, zero .wgsl files).

import {
  createRenderBindGroup,
  createTableBuffers,
  type HullMemoryProgramLike,
  type TableBuffersHandle,
} from "@hull-lang/sdk";
import { computeViewProjInto } from "../../../core/render/camera";
import { createGpuFrustumCuller, type GpuFrustumCuller } from "../../../core/render/cull";
import { createDebugLinePass, type DebugLinePass } from "../../../core/render/debug";
import { createCorePassTimer, type CorePassTimer } from "../../../core/render/graph";
import {
  createCoreRenderTargets,
  destroyCoreRenderTargets,
  type CoreRenderTargets,
} from "../../../core/render/targets";
import { HULL_LAYOUT } from "./arena.hull?wasm";
import arenaShader, {
  ENTRY_BINDINGS,
  ENTRY_POINTS,
  STRUCT_SIZES,
} from "./arena_render.hull?render";

const BUF_UNIFORM = 0x0040;
const BUF_COPY_DST = 0x0008;
const CUBE_VERTICES = 36;
const CLEAR_COLOR: GPUColorDict = { r: 0.06, g: 0.08, b: 0.13, a: 1.0 };

export interface ArenaProgramLike extends HullMemoryProgramLike {
  readonly tables: {
    readonly Clock: { readonly tick: Uint32Array; readonly sim_time: Float32Array };
    readonly Camera: {
      readonly pos_x: Float32Array;
      readonly pos_y: Float32Array;
      readonly pos_z: Float32Array;
      readonly target_x: Float32Array;
      readonly target_y: Float32Array;
      readonly target_z: Float32Array;
      readonly fov: Float32Array;
    };
    readonly Transforms: { readonly len: number; readonly cap: number };
    readonly DebugDraws: { readonly len: number };
  };
}

export interface ArenaRendererOptions {
  readonly device: GPUDevice;
  readonly targetFormat: GPUTextureFormat;
  readonly width?: number;
  readonly height?: number;
  readonly msaaCount?: 1 | 4;
  readonly encodeSrgb?: boolean;
  readonly showDebugLines?: boolean;
}

export interface ArenaEncodeOptions {
  readonly showDebugLines?: boolean;
  readonly alpha?: number;
}

export class ArenaRenderer {
  private readonly device: GPUDevice;
  private readonly targetFormat: GPUTextureFormat;
  private readonly msaaCount: 1 | 4;
  private readonly encodeSrgb: boolean;
  private readonly defaultDebugLines: boolean;
  private readonly pipeline: GPURenderPipeline;
  private readonly uniformBuffer: GPUBuffer;
  private readonly tableBuffers: TableBuffersHandle<"Transforms">;
  private readonly culler: GpuFrustumCuller;
  private readonly bindGroup: GPUBindGroup;
  private readonly debugPass: DebugLinePass;
  private readonly passTimer: CorePassTimer;
  private targets: CoreRenderTargets | null = null;

  // Preallocated zero-GC per-frame scratch buffers
  private readonly viewMat = new Float32Array(16);
  private readonly projMat = new Float32Array(16);
  private readonly viewProjMat = new Float32Array(16);
  private readonly uniformScratch = new Float32Array(STRUCT_SIZES.ArenaUniformsUniform / 4);
  private cachedMemBuf: ArrayBuffer | null = null;
  private cachedDebugBytes: Uint8Array | null = null;
  private disposed = false;

  constructor(opts: ArenaRendererOptions) {
    this.device = opts.device;
    this.targetFormat = opts.targetFormat;
    this.msaaCount = opts.msaaCount ?? 4;
    this.encodeSrgb = opts.encodeSrgb ?? !opts.targetFormat.endsWith("-srgb");
    this.defaultDebugLines = opts.showDebugLines ?? true;

    const cleanups: (() => void)[] = [];
    try {
      this.uniformBuffer = this.device.createBuffer({
        label: "fixture-arena-uniforms",
        size: STRUCT_SIZES.ArenaUniformsUniform,
        usage: BUF_UNIFORM | BUF_COPY_DST,
      });
      cleanups.push(() => this.uniformBuffer.destroy());

      this.tableBuffers = createTableBuffers(this.device, HULL_LAYOUT, ["Transforms"] as const);
      cleanups.push(() => this.tableBuffers.destroy());

      this.culler = createGpuFrustumCuller({
        device: this.device,
        batches: [{ count: CUBE_VERTICES }],
        transformsBuffer: this.tableBuffers.buffers.Transforms,
        radiusScale: 3.5,
        minRadius: 1.5,
        label: "fixture-arena-cull",
      });
      cleanups.push(() => this.culler.dispose());

      const module = this.device.createShaderModule({
        label: "fixture-arena-shader",
        code: arenaShader,
      });

      this.pipeline = this.device.createRenderPipeline({
        label: "fixture-arena-pipeline",
        layout: "auto",
        vertex: {
          module,
          entryPoint: ENTRY_POINTS.vs_arena,
        },
        fragment: {
          module,
          entryPoint: ENTRY_POINTS.fs_arena,
          targets: [{ format: this.targetFormat }],
        },
        primitive: {
          topology: "triangle-list",
          frontFace: "ccw",
          cullMode: "back",
        },
        depthStencil: {
          format: "depth24plus",
          depthWriteEnabled: true,
          depthCompare: "less",
        },
        multisample: {
          count: this.msaaCount,
        },
      });

      this.bindGroup = createRenderBindGroup(
        this.device,
        this.pipeline,
        ENTRY_BINDINGS.vs_arena,
        ENTRY_BINDINGS.fs_arena,
        0,
        {
          _tbl_ArenaUniforms: this.uniformBuffer,
          _tbl_Transforms: this.tableBuffers.buffers.Transforms,
          _tbl_CullVisible: this.culler.visibleBuffer,
        },
        { label: "fixture-arena-bg" },
      );

      this.debugPass = createDebugLinePass({
        device: this.device,
        targetFormat: this.targetFormat,
        sampleCount: this.msaaCount,
        depthFormat: "depth24plus",
      });
      cleanups.push(() => this.debugPass.dispose());

      this.passTimer = createCorePassTimer(this.device, ["arena-main"]);
      cleanups.push(() => this.passTimer.dispose());

      if (opts.width !== undefined && opts.height !== undefined) {
        this.targets = createCoreRenderTargets(
          this.device,
          opts.width,
          opts.height,
          this.targetFormat,
          this.msaaCount,
        );
        cleanups.push(() => destroyCoreRenderTargets(this.targets));
      }
    } catch (err) {
      for (let i = cleanups.length - 1; i >= 0; i--) {
        try {
          cleanups[i]?.();
        } catch {
          // Best-effort transactional rollback
        }
      }
      throw err;
    }
  }

  get timerSupported(): boolean {
    return this.passTimer.supported;
  }

  getPassUs(): Readonly<Record<string, number>> {
    return this.passTimer.getPassUs();
  }

  private ensureTargets(width: number, height: number): CoreRenderTargets {
    const safeW = Math.max(1, Math.floor(width));
    const safeH = Math.max(1, Math.floor(height));
    if (this.targets && this.targets.width === safeW && this.targets.height === safeH) {
      return this.targets;
    }
    const next = createCoreRenderTargets(this.device, safeW, safeH, this.targetFormat, this.msaaCount);
    destroyCoreRenderTargets(this.targets);
    this.targets = next;
    return next;
  }

  private getDebugDrawsSlice(prog: ArenaProgramLike): Uint8Array {
    const buf = prog.memory.buffer;
    if (this.cachedMemBuf !== buf || this.cachedDebugBytes === null) {
      const tbl = HULL_LAYOUT.tables.DebugDraws;
      this.cachedMemBuf = buf;
      this.cachedDebugBytes = new Uint8Array(buf, tbl.baseOffset, tbl.totalBytes);
    }
    return this.cachedDebugBytes;
  }

  /**
   * Uploads uniforms + Transforms + DebugDraws and encodes the arena render pass.
   * Caller MUST submit the finished command buffer via `device.queue.submit([cmd])`
   * and then call `pollTimings()` strictly AFTER submission.
   */
  encodePass(
    encoder: GPUCommandEncoder,
    prog: ArenaProgramLike,
    colorView: GPUTextureView,
    width: number,
    height: number,
    opts?: ArenaEncodeOptions,
  ): void {
    if (this.disposed) return;
    const targets = this.ensureTargets(width, height);
    const cam = prog.tables.Camera;
    const eyeX = cam.pos_x[0] ?? 0;
    const eyeY = cam.pos_y[0] ?? 18;
    const eyeZ = cam.pos_z[0] ?? -28;

    computeViewProjInto(this.viewMat, this.projMat, this.viewProjMat, {
      eyeX,
      eyeY,
      eyeZ,
      targetX: cam.target_x[0] ?? 0,
      targetY: cam.target_y[0] ?? 1.5,
      targetZ: cam.target_z[0] ?? 0,
      fovRad: cam.fov[0] ?? 0.75,
      aspect: targets.width / targets.height,
      near: 0.25,
      far: 200.0,
    });

    // ArenaUniformsUniform std140 layout (112B): cam_pos@0, flags0@16, view_proj@32, time@96.
    const alpha = opts?.alpha !== undefined && Number.isFinite(opts.alpha) ? Math.max(0, Math.min(1, opts.alpha)) : 1.0;
    const u = this.uniformScratch;
    u[0] = eyeX; u[1] = eyeY; u[2] = eyeZ; u[3] = 0;
    u[4] = this.encodeSrgb ? 1.0 : 0.0; u[5] = alpha; u[6] = 0; u[7] = 0;
    for (let i = 0; i < 16; i++) u[8 + i] = this.viewProjMat[i] ?? 0;
    u[24] = prog.tables.Clock.sim_time[0] ?? 0; u[25] = 0; u[26] = 0; u[27] = 0;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u.buffer, u.byteOffset, u.byteLength);

    const instanceCount = Math.max(0, Math.min(prog.tables.Transforms.cap, prog.tables.Transforms.len));
    this.tableBuffers.uploadTable(prog, "Transforms", {
      activeRows: instanceCount,
      revision: prog.tables.Clock.tick[0] ?? 0,
    });
    this.culler.encode(encoder, this.viewProjMat, instanceCount);

    const showDebug = opts?.showDebugLines ?? this.defaultDebugLines;
    if (showDebug) {
      this.debugPass.upload(this.viewProjMat, this.getDebugDrawsSlice(prog), prog.tables.DebugDraws.len, 0.9);
    }

    const colorAttachment: GPURenderPassColorAttachment =
      targets.msaaColorView !== null
        ? { view: targets.msaaColorView, resolveTarget: colorView, loadOp: "clear", storeOp: "discard", clearValue: CLEAR_COLOR }
        : { view: colorView, loadOp: "clear", storeOp: "store", clearValue: CLEAR_COLOR };

    const depthAttachment: GPURenderPassDepthStencilAttachment = {
      view: targets.depthView,
      depthClearValue: 1.0,
      depthLoadOp: "clear",
      depthStoreOp: "discard",
    };

    const timestampWrites = this.passTimer.passWrites(0);
    const passDesc: GPURenderPassDescriptor =
      timestampWrites !== undefined
        ? { label: "fixture-arena-main", colorAttachments: [colorAttachment], depthStencilAttachment: depthAttachment, timestampWrites }
        : { label: "fixture-arena-main", colorAttachments: [colorAttachment], depthStencilAttachment: depthAttachment };

    const pass = encoder.beginRenderPass(passDesc);
    if (instanceCount > 0) {
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.drawIndirect(this.culler.indirectBuffer, this.culler.batchIndirectOffset(0));
    }
    if (showDebug) {
      this.debugPass.draw(pass);
    }
    pass.end();
    this.passTimer.resolve(encoder);
  }

  /** Polls resolved GPU timestamps. Must be called strictly AFTER `device.queue.submit([cmd])`. */
  pollTimings(): void {
    if (this.disposed) return;
    this.passTimer.poll();
  }

  /** Encodes, submits, and polls GPU timestamps in one self-contained frame call. */
  renderFrame(
    prog: ArenaProgramLike,
    colorView: GPUTextureView,
    width: number,
    height: number,
    opts?: ArenaEncodeOptions,
  ): void {
    if (this.disposed) return;
    const encoder = this.device.createCommandEncoder({ label: "fixture-arena-frame" });
    this.encodePass(encoder, prog, colorView, width, height, opts);
    const cmd = encoder.finish();
    this.device.queue.submit([cmd]);
    this.pollTimings();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    destroyCoreRenderTargets(this.targets);
    this.targets = null;
    this.debugPass.dispose();
    this.passTimer.dispose();
    this.culler.dispose();
    this.tableBuffers.destroy();
    this.uniformBuffer.destroy();
    this.cachedMemBuf = null;
    this.cachedDebugBytes = null;
  }
}

export function createArenaRenderer(opts: ArenaRendererOptions): ArenaRenderer {
  return new ArenaRenderer(opts);
}
