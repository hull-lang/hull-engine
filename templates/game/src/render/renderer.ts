// Layer 4 (Render): WebGPU renderer built over `@hull-lang/sdk`, `@hull-lang/engine/core/render/*`,
// and `./scene.hull?render` (zero hand-written `.wgsl`). Transactional init rollback + idempotent dispose.

import {
  createGpuContext, createRenderBindGroup, createTableBuffers,
  type GpuContext, type HullMemoryProgramLike, type TableBuffersHandle,
} from "@hull-lang/sdk";
import {
  cameraRigFromSlab, computeCameraViewProj, mat4InvertInto, type SlabCameraView,
} from "@hull-lang/engine/core/render/camera";
import {
  createSceneEnvironment, SCENE_UNIFORMS_FLOATS, writeSceneUniforms,
} from "@hull-lang/engine/core/scene/environment";
import {
  createCorePassTimer, installCoreGpuLeakGuard,
  type CorePassTimer, type GpuLeakGuardHandle,
} from "@hull-lang/engine/core/render/graph";
import {
  createCoreRenderTargets, destroyCoreRenderTargets, type CoreRenderTargets,
} from "@hull-lang/engine/core/render/targets";
import { buildStarterMegaBuf, packMegaBufIndices, type StarterMeshKit } from "../assets/meshes";
import { HULL_LAYOUT } from "../sim/step.hull?wasm";
import sceneShader, { ENTRY_BINDINGS, ENTRY_POINTS, GPU_TABLES, STRUCT_SIZES } from "./scene.hull?render";

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;
const CLEAR_COLOR: GPUColorDict = { r: 0.06, g: 0.08, b: 0.12, a: 1.0 };

export interface GameProgramLike extends HullMemoryProgramLike {
  readonly tables: {
    readonly Clock: { readonly tick: Uint32Array; readonly sim_time: Float32Array };
    readonly Camera: SlabCameraView;
    readonly CameraPrev: {
      readonly pos_x: ArrayLike<number>; readonly pos_y: ArrayLike<number>; readonly pos_z: ArrayLike<number>;
      readonly target_x: ArrayLike<number>; readonly target_y: ArrayLike<number>; readonly target_z: ArrayLike<number>;
    };
    readonly GameState: { readonly pillar_count: Uint32Array; readonly beacon_count: Uint32Array };
    readonly Transforms: { readonly len: number; readonly cap: number };
    readonly SurfaceMaterials: { readonly len: number; readonly cap: number };
  };
}

export interface GameRendererOptions {
  readonly device: GPUDevice;
  readonly targetFormat: GPUTextureFormat;
  readonly width?: number;
  readonly height?: number;
  readonly msaaCount?: 1 | 4;
  readonly encodeSrgb?: boolean;
  readonly ownedContext?: GpuContext<HTMLCanvasElement>;
  readonly ownedLeakGuard?: GpuLeakGuardHandle;
}

export interface GameCanvasRendererOptions {
  readonly msaaCount?: 1 | 4;
  readonly maxDpr?: number;
  readonly signal?: AbortSignal;
  readonly onLost?: (reason: GPUDeviceLostReason, message: string) => void;
  readonly onError?: (message: string) => void;
}

export interface GameRenderFrameOptions {
  readonly alpha?: number;
}

export interface GameRenderer {
  readonly device: GPUDevice;
  readonly gpuContext: GpuContext<HTMLCanvasElement> | null;
  readonly leakGuard: GpuLeakGuardHandle | null;
  readonly disposed: boolean;
  getPassUs(): Readonly<Record<string, number>>;
  encodePass(
    encoder: GPUCommandEncoder, prog: GameProgramLike, colorView: GPUTextureView,
    width: number, height: number, opts?: GameRenderFrameOptions,
  ): void;
  pollTimings(): void;
  renderFrame(
    prog: GameProgramLike, colorView: GPUTextureView,
    width: number, height: number, opts?: GameRenderFrameOptions,
  ): void;
  dispose(): void;
}

function uploadStarterMeshes(
  device: GPUDevice, kit: StarterMeshKit, vertsBuf: GPUBuffer, indicesBuf: GPUBuffer,
): void {
  const { manifest, positions, normals, uvsColors } = kit.megaBuf;
  const mv = GPU_TABLES.MeshVerts, mi = GPU_TABLES.MeshIndices;
  if (manifest.totalVertices > mv.capacity) {
    throw new RangeError(`MegaBuf vertices (${manifest.totalVertices}) exceed MeshVerts.cap (${mv.capacity})`);
  }
  if (manifest.totalIndices > mi.capacity) {
    throw new RangeError(`MegaBuf indices (${manifest.totalIndices}) exceed MeshIndices.cap (${mi.capacity})`);
  }
  device.queue.writeBuffer(vertsBuf, 0, new Uint32Array([manifest.totalVertices >>> 0, 0]));
  device.queue.writeBuffer(vertsBuf, mv.columns.pos.relOffset, positions.buffer, positions.byteOffset, positions.byteLength);
  device.queue.writeBuffer(vertsBuf, mv.columns.nrm.relOffset, normals.buffer, normals.byteOffset, normals.byteLength);
  device.queue.writeBuffer(vertsBuf, mv.columns.uvc.relOffset, uvsColors.buffer, uvsColors.byteOffset, uvsColors.byteLength);
  const packedIdx = packMegaBufIndices(kit.megaBuf);
  device.queue.writeBuffer(indicesBuf, 0, new Uint32Array([manifest.totalIndices >>> 0, 0]));
  device.queue.writeBuffer(indicesBuf, mi.columns.idx.relOffset, packedIdx.buffer, packedIdx.byteOffset, packedIdx.byteLength);
}

export function createGameRenderer(opts: GameRendererOptions): GameRenderer {
  const { device, targetFormat } = opts;
  const msaaCount = opts.msaaCount ?? 4;
  const encodeSrgb = opts.encodeSrgb ?? !targetFormat.endsWith("-srgb");

  if (HULL_LAYOUT.tables.Transforms.totalBytes !== STRUCT_SIZES.TransformsSlab) {
    throw new Error(`Transforms slab mismatch (${HULL_LAYOUT.tables.Transforms.totalBytes}B != ${STRUCT_SIZES.TransformsSlab}B)`);
  }
  if (HULL_LAYOUT.tables.SurfaceMaterials.totalBytes !== STRUCT_SIZES.SurfaceMaterialsSlab) {
    throw new Error(
      `SurfaceMaterials slab mismatch (${HULL_LAYOUT.tables.SurfaceMaterials.totalBytes}B != ${STRUCT_SIZES.SurfaceMaterialsSlab}B)`,
    );
  }

  const kit = buildStarterMegaBuf();
  const cleanups: Array<() => void> = [];
  let targets: CoreRenderTargets | null = null;
  let uniformBuf: GPUBuffer, frameOptsBuf: GPUBuffer, meshVertsBuf: GPUBuffer, meshIndicesBuf: GPUBuffer;
  let tableBuffers: TableBuffersHandle<"Transforms" | "SurfaceMaterials">;
  let pipeline: GPURenderPipeline, bindGroup: GPUBindGroup, passTimer: CorePassTimer;

  try {
    uniformBuf = device.createBuffer({ label: "game-scene-uniforms", size: STRUCT_SIZES.SceneUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    cleanups.push(() => uniformBuf.destroy());
    frameOptsBuf = device.createBuffer({ label: "game-frame-opts", size: STRUCT_SIZES.FrameOptsUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    cleanups.push(() => frameOptsBuf.destroy());
    meshVertsBuf = device.createBuffer({ label: "game-megabuf-verts", size: GPU_TABLES.MeshVerts.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    cleanups.push(() => meshVertsBuf.destroy());
    meshIndicesBuf = device.createBuffer({ label: "game-megabuf-indices", size: GPU_TABLES.MeshIndices.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    cleanups.push(() => meshIndicesBuf.destroy());

    uploadStarterMeshes(device, kit, meshVertsBuf, meshIndicesBuf);

    tableBuffers = createTableBuffers(device, HULL_LAYOUT, ["Transforms", "SurfaceMaterials"] as const);
    cleanups.push(() => tableBuffers.destroy());

    const module = device.createShaderModule({ label: "game-scene-shader", code: sceneShader });
    pipeline = device.createRenderPipeline({
      label: "game-scene-pipeline",
      layout: "auto",
      vertex: { module, entryPoint: ENTRY_POINTS.vs_main },
      fragment: { module, entryPoint: ENTRY_POINTS.fs_main, targets: [{ format: targetFormat }] },
      primitive: { topology: "triangle-list", frontFace: "ccw", cullMode: "back" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: msaaCount },
    });

    bindGroup = createRenderBindGroup(
      device, pipeline, ENTRY_BINDINGS.vs_main, ENTRY_BINDINGS.fs_main, 0,
      { _tbl_SceneUniforms: uniformBuf, _tbl_FrameOpts: frameOptsBuf, _tbl_Transforms: tableBuffers.buffers.Transforms, _tbl_SurfaceMaterials: tableBuffers.buffers.SurfaceMaterials, _tbl_MeshVerts: meshVertsBuf, _tbl_MeshIndices: meshIndicesBuf },
      { label: "game-scene-bg" },
    );

    passTimer = createCorePassTimer(device, ["scene-main"]);
    cleanups.push(() => passTimer.dispose());

    if (opts.width !== undefined && opts.height !== undefined) {
      targets = createCoreRenderTargets(device, opts.width, opts.height, targetFormat, msaaCount);
      cleanups.push(() => destroyCoreRenderTargets(targets));
    }
  } catch (err) {
    for (let i = cleanups.length - 1; i >= 0; i--) {
      try { cleanups[i]?.(); } catch { /* best-effort rollback */ }
    }
    throw err;
  }

  const viewMat = new Float32Array(16), projMat = new Float32Array(16);
  const viewProjMat = new Float32Array(16), invViewProjMat = new Float32Array(16);
  const u = new Float32Array(SCENE_UNIFORMS_FLOATS);
  const frameOptsScratch = new Float32Array(4);
  const camPosScratch: [number, number, number] = [0, 0, 0];
  const sceneEnv = createSceneEnvironment({
    preset: "dark_moody",
    lightingOverrides: {
      keyLight: { direction: [0.48, 0.82, 0.32], color: [1.0, 0.94, 0.85], intensity: 1.15 },
      rimLight: { intensity: 0.42 },
      ambientSkyColor: [0.32, 0.40, 0.52], ambientGroundColor: [0.10, 0.12, 0.17], exposure: 1.05,
      fog: { start: 28, end: 88, density: 1, color: [0.08, 0.11, 0.16] },
    },
    viewProj: viewProjMat, invViewProj: invViewProjMat, camPos: camPosScratch,
  });
  const interpCam = new Float32Array(6);
  const camPosX = interpCam.subarray(0, 1), camPosY = interpCam.subarray(1, 2), camPosZ = interpCam.subarray(2, 3);
  const camTgtX = interpCam.subarray(3, 4), camTgtY = interpCam.subarray(4, 5), camTgtZ = interpCam.subarray(5, 6);
  let lastCamSrc: SlabCameraView | null = null;
  let camView: SlabCameraView | null = null;
  let materialRev = 0, lastTick = -1, disposed = false;

  const ensureTargets = (width: number, height: number): CoreRenderTargets => {
    const safeW = Math.max(1, Math.floor(width)), safeH = Math.max(1, Math.floor(height));
    if (targets && targets.width === safeW && targets.height === safeH) return targets;
    const next = createCoreRenderTargets(device, safeW, safeH, targetFormat, msaaCount);
    destroyCoreRenderTargets(targets);
    targets = next;
    return next;
  };

  const encodePass = (
    encoder: GPUCommandEncoder, prog: GameProgramLike, colorView: GPUTextureView,
    width: number, height: number, frameOpts?: GameRenderFrameOptions,
  ): void => {
    if (disposed) return;
    const curTargets = ensureTargets(width, height);
    const alphaRaw = frameOpts?.alpha;
    const alpha = alphaRaw !== undefined && Number.isFinite(alphaRaw) ? Math.max(0, Math.min(1, alphaRaw)) : 1.0;
    const tick = prog.tables.Clock.tick[0] ?? 0;
    if (lastTick < 0 || tick === 0 || tick < lastTick) materialRev += 1;
    lastTick = tick;

    const cam = prog.tables.Camera, prev = prog.tables.CameraPrev;
    const cx = cam.pos_x[0] ?? 0, cy = cam.pos_y[0] ?? 14.5, cz = cam.pos_z[0] ?? 19.5;
    const tx0 = cam.target_x[0] ?? 0, ty0 = cam.target_y[0] ?? 1.3, tz0 = cam.target_z[0] ?? 0;
    const px = prev.pos_x[0] ?? cx, py = prev.pos_y[0] ?? cy, pz = prev.pos_z[0] ?? cz;
    const ptx = prev.target_x[0] ?? tx0, pty = prev.target_y[0] ?? ty0, ptz = prev.target_z[0] ?? tz0;
    interpCam[0] = px + (cx - px) * alpha;
    interpCam[1] = py + (cy - py) * alpha;
    interpCam[2] = pz + (cz - pz) * alpha;
    interpCam[3] = ptx + (tx0 - ptx) * alpha;
    interpCam[4] = pty + (ty0 - pty) * alpha;
    interpCam[5] = ptz + (tz0 - ptz) * alpha;
    if (lastCamSrc !== cam || camView === null) {
      lastCamSrc = cam;
      camView = { ...cam, pos_x: camPosX, pos_y: camPosY, pos_z: camPosZ, target_x: camTgtX, target_y: camTgtY, target_z: camTgtZ };
    }
    computeCameraViewProj(viewMat, projMat, viewProjMat, cameraRigFromSlab(camView, curTargets.width / curTargets.height));
    mat4InvertInto(invViewProjMat, viewProjMat);

    // Extract true world-space eye from orthonormal viewMat (-R^T * t) so all 5 CameraRig modes match.
    const tx = viewMat[12] ?? 0, ty = viewMat[13] ?? 0, tz = viewMat[14] ?? 0;
    camPosScratch[0] = -((viewMat[0] ?? 0) * tx + (viewMat[1] ?? 0) * ty + (viewMat[2] ?? 0) * tz);
    camPosScratch[1] = -((viewMat[4] ?? 0) * tx + (viewMat[5] ?? 0) * ty + (viewMat[6] ?? 0) * tz);
    camPosScratch[2] = -((viewMat[8] ?? 0) * tx + (viewMat[9] ?? 0) * ty + (viewMat[10] ?? 0) * tz);
    sceneEnv.timeSec = prog.tables.Clock.sim_time[0] ?? 0;
    writeSceneUniforms(u, sceneEnv);
    device.queue.writeBuffer(uniformBuf, 0, u.buffer, u.byteOffset, u.byteLength);
    frameOptsScratch[0] = encodeSrgb ? 1.0 : 0.0;
    frameOptsScratch[1] = alpha;
    device.queue.writeBuffer(frameOptsBuf, 0, frameOptsScratch.buffer, frameOptsScratch.byteOffset, frameOptsScratch.byteLength);

    const activeTransforms = Math.max(0, Math.min(prog.tables.Transforms.cap, prog.tables.Transforms.len));
    tableBuffers.uploadTable(prog, "Transforms", { activeRows: activeTransforms, revision: tick });
    tableBuffers.uploadTable(prog, "SurfaceMaterials", { revision: materialRev });

    const colorAttachment: GPURenderPassColorAttachment =
      curTargets.msaaColorView !== null
        ? { view: curTargets.msaaColorView, resolveTarget: colorView, loadOp: "clear", storeOp: "discard", clearValue: CLEAR_COLOR }
        : { view: colorView, loadOp: "clear", storeOp: "store", clearValue: CLEAR_COLOR };
    const depthAttachment: GPURenderPassDepthStencilAttachment = {
      view: curTargets.depthView, depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "discard",
    };
    const timestampWrites = passTimer.passWrites(0);
    const passDesc: GPURenderPassDescriptor =
      timestampWrites !== undefined
        ? { label: "game-scene-main", colorAttachments: [colorAttachment], depthStencilAttachment: depthAttachment, timestampWrites }
        : { label: "game-scene-main", colorAttachments: [colorAttachment], depthStencilAttachment: depthAttachment };

    const pass = encoder.beginRenderPass(passDesc);
    if (activeTransforms > 0) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(kit.floor.indexCount, 1, kit.floor.indexOffset, 0);
      if (activeTransforms > 1) pass.draw(kit.actor.indexCount, 1, kit.actor.indexOffset, 1);
      const pillarCount = Math.min(prog.tables.GameState.pillar_count[0] ?? 0, Math.max(0, activeTransforms - 2));
      if (pillarCount > 0) pass.draw(kit.pillar.indexCount, pillarCount, kit.pillar.indexOffset, 2);
      const beaconStart = 2 + pillarCount;
      const beaconCount = Math.min(prog.tables.GameState.beacon_count[0] ?? 0, Math.max(0, activeTransforms - beaconStart));
      if (beaconCount > 0) pass.draw(kit.beacon.indexCount, beaconCount, kit.beacon.indexOffset, beaconStart);
    }
    pass.end();
    passTimer.resolve(encoder);
  };

  const pollTimings = (): void => { if (!disposed) passTimer.poll(); };
  const renderFrame = (
    prog: GameProgramLike, colorView: GPUTextureView, width: number, height: number, frameOpts?: GameRenderFrameOptions,
  ): void => {
    if (disposed) return;
    const encoder = device.createCommandEncoder({ label: "game-scene-frame" });
    encodePass(encoder, prog, colorView, width, height, frameOpts);
    device.queue.submit([encoder.finish()]);
    passTimer.markSubmitted();
    pollTimings();
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    destroyCoreRenderTargets(targets); targets = null;
    passTimer.dispose(); tableBuffers.destroy();
    meshIndicesBuf.destroy(); meshVertsBuf.destroy(); frameOptsBuf.destroy(); uniformBuf.destroy();
    opts.ownedLeakGuard?.dispose(); opts.ownedContext?.dispose();
  };

  return {
    device,
    gpuContext: opts.ownedContext ?? null,
    leakGuard: opts.ownedLeakGuard ?? null,
    get disposed() { return disposed; },
    getPassUs: () => passTimer.getPassUs(),
    encodePass,
    pollTimings,
    renderFrame,
    dispose,
  };
}

/** Bootstraps WebGPU on `canvas` with `createGpuContext` + `installCoreGpuLeakGuard` and returns a GameRenderer. */
export async function createGameCanvasRenderer(
  canvas: HTMLCanvasElement,
  opts: GameCanvasRendererOptions = {},
): Promise<GameRenderer> {
  const gpuContext = await createGpuContext(canvas, {
    srgb: true,
    leakGuard: false,
    ...(opts.maxDpr !== undefined ? { maxDpr: opts.maxDpr } : {}),
    ...(opts.signal !== undefined ? { signal: opts.signal } : {}),
    ...(opts.onLost !== undefined ? { onLost: (info) => opts.onLost?.(info.reason, info.message) } : {}),
    ...(opts.onError !== undefined ? { onError: (err) => opts.onError?.(err.message) } : {}),
  });
  let leakGuard: GpuLeakGuardHandle | null = null;
  try {
    leakGuard = installCoreGpuLeakGuard(gpuContext.device);
    const size = gpuContext.resize();
    return createGameRenderer({
      device: gpuContext.device,
      targetFormat: gpuContext.outputFormat,
      width: size.width,
      height: size.height,
      ...(opts.msaaCount !== undefined ? { msaaCount: opts.msaaCount } : {}),
      ownedContext: gpuContext,
      ownedLeakGuard: leakGuard,
    });
  } catch (err) {
    leakGuard?.dispose();
    gpuContext.dispose();
    throw err;
  }
}
