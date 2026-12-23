// Studio Turntable Renderer compiled from `core/assets/turntable.hull?render` (zero hand-written WGSL).
// Renders 4-view static studio sheets or custom-shader animated pose sheets with transactional GPU
// resource ownership guaranteed 0/0/0 leaks under `installCoreGpuLeakGuard` (including on rollback).

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import { buildMegaBuf } from "../mesh/codec.ts";
import { createCoreRenderTargets, destroyCoreRenderTargets, type CoreRenderTargets } from "../render/targets.ts";
import type { AssetCatalog, AssetDefinition, AssetPosePass, ResolvedAssetEntry } from "./catalog.ts";
import { encodeRgbaPng } from "./png.ts";
import { packContactSheetRgba, type TileCoverageMetrics } from "./sheet.ts";
import {
  beginTurntableRenderPass, BUF_COPY_DST, BUF_MAP_READ, BUF_STORAGE, BUF_UNIFORM,
  createStorageUploadBuffer, destroyAllGpu, flushValidationScopes, readbackSubmittedTile,
  resolveTurntableTargets, runValidationScoped, TEX_COPY_SRC, TEX_RENDER_ATTACHMENT,
} from "./turntable_gpu.ts";
import {
  alignBytesPerRow256, computeAutoFramedCamera, computeStudioClearColor, DEFAULT_POSE_VIEW,
  packTurntableUniforms, STATIC_TURNTABLE_VIEWS, validateTurntableView, type TurntableViewSpec,
} from "./turntable_math.ts";
import rawTurntableShader, {
  ENTRY_BINDINGS as RAW_TURNTABLE_ENTRY_BINDINGS,
  ENTRY_POINTS as RAW_TURNTABLE_ENTRY_POINTS,
  GPU_TABLES as RAW_TURNTABLE_GPU_TABLES,
  STRUCT_SIZES as RAW_TURNTABLE_STRUCT_SIZES,
} from "./turntable.hull?render";

export const turntableShader: string = rawTurntableShader;
export const TURNTABLE_ENTRY_POINTS: {
  readonly vs_turntable_mesh: "vs_turntable_mesh"; readonly fs_turntable_mesh: "fs_turntable_mesh";
  readonly vs_turntable_floor: "vs_turntable_floor"; readonly fs_turntable_floor: "fs_turntable_floor";
} = RAW_TURNTABLE_ENTRY_POINTS;
export const TURNTABLE_ENTRY_BINDINGS: {
  readonly vs_turntable_mesh: ShaderBindingMap; readonly fs_turntable_mesh: ShaderBindingMap;
  readonly vs_turntable_floor: ShaderBindingMap; readonly fs_turntable_floor: ShaderBindingMap;
} = RAW_TURNTABLE_ENTRY_BINDINGS;
export const TURNTABLE_STRUCT_SIZES: {
  readonly TurntableUniformsUniform: number; readonly TurntableVertsSlab: number;
  readonly TurntableIndicesSlab: number; readonly TurntableMeshVsOut: number; readonly TurntableFloorVsOut: number;
} = RAW_TURNTABLE_STRUCT_SIZES;
export default turntableShader;

const DEFAULT_STUDIO_BG_LINEAR: readonly [number, number, number] = [0.055, 0.068, 0.09];

export type TurntableTextureFormat = "rgba8unorm" | "rgba8unorm-srgb";

export interface RenderAssetSheetOptions {
  readonly assetId?: string;
  readonly mode?: "auto" | "static" | "poses";
  readonly tileWidth?: number;
  readonly tileHeight?: number;
  readonly format?: TurntableTextureFormat;
  readonly msaaCount?: 1 | 4;
  readonly fovRad?: number;
  readonly framingPadding?: number;
  readonly exposure?: number;
  readonly encodeSrgb?: boolean;
  readonly showFloor?: boolean;
  readonly studioBgLinear?: readonly [number, number, number];
  readonly views?: readonly TurntableViewSpec[];
  readonly columns?: number;
  readonly padding?: number;
  readonly label?: string;
}

export interface RenderedAssetTile {
  readonly assetId: string;
  readonly label: string;
  readonly kind: "static_view" | "pose";
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
  readonly coverage: TileCoverageMetrics;
  readonly camPos: readonly [number, number, number];
  readonly target: readonly [number, number, number];
}

export interface RenderedAssetSheet {
  readonly width: number;
  readonly height: number;
  readonly columns: number;
  readonly rows: number;
  readonly padding: number;
  readonly tileWidth: number;
  readonly tileHeight: number;
  readonly rgba: Uint8Array;
  readonly tiles: readonly RenderedAssetTile[];
  readonly png: () => Uint8Array;
}

/**
 * Renders one or more catalog assets onto a studio turntable and packs every rendered tile into
 * a single RGBA8 contact sheet with asset-only coverage metrics and guaranteed 0/0/0 GPU leaks.
 */
export async function renderAssetSheet(
  device: GPUDevice,
  assetOrCatalog: AssetDefinition | ResolvedAssetEntry | AssetCatalog,
  opts: RenderAssetSheetOptions = {},
): Promise<RenderedAssetSheet> {
  const entries = resolveTurntableTargets(assetOrCatalog, opts.assetId);
  const tileW = Math.floor(opts.tileWidth ?? 256);
  const tileH = Math.floor(opts.tileHeight ?? 256);
  if (!Number.isInteger(tileW) || tileW < 1 || !Number.isInteger(tileH) || tileH < 1) {
    throw new RangeError(`renderAssetSheet: invalid tile size ${tileW}x${tileH}`);
  }
  const format: TurntableTextureFormat = opts.format ?? "rgba8unorm";
  if (format !== "rgba8unorm" && format !== "rgba8unorm-srgb") {
    throw new RangeError(`renderAssetSheet: unsupported format "${String(format)}" (expected "rgba8unorm" or "rgba8unorm-srgb")`);
  }
  const fovRad = opts.fovRad ?? 0.65;
  if (!Number.isFinite(fovRad) || fovRad <= 0 || fovRad >= Math.PI) {
    throw new RangeError(`renderAssetSheet: fovRad must be finite in (0, PI) (got ${fovRad})`);
  }
  const framingPadding = opts.framingPadding ?? 1.28;
  if (!Number.isFinite(framingPadding) || framingPadding < 1.0) {
    throw new RangeError(`renderAssetSheet: framingPadding must be finite >= 1.0 (got ${framingPadding})`);
  }
  const exposure = opts.exposure ?? 1.08;
  if (!Number.isFinite(exposure) || exposure <= 0) {
    throw new RangeError(`renderAssetSheet: exposure must be finite > 0 (got ${exposure})`);
  }
  const studioBgLinear = opts.studioBgLinear ?? DEFAULT_STUDIO_BG_LINEAR;
  if (
    !Number.isFinite(studioBgLinear[0]) || studioBgLinear[0] < 0 ||
    !Number.isFinite(studioBgLinear[1]) || studioBgLinear[1] < 0 ||
    !Number.isFinite(studioBgLinear[2]) || studioBgLinear[2] < 0
  ) {
    throw new RangeError("renderAssetSheet: studioBgLinear components must be finite >= 0");
  }
  const views = opts.views ?? STATIC_TURNTABLE_VIEWS;
  if (views.length === 0) throw new RangeError("renderAssetSheet: views must contain at least 1 view");
  for (let i = 0; i < views.length; i++) {
    const v = views[i];
    if (v) validateTurntableView(v, `renderAssetSheet views[${i}]`);
  }

  const msaaCount: 1 | 4 = opts.msaaCount ?? 4;
  const depthFormat: GPUTextureFormat = "depth24plus";
  const showFloor = opts.showFloor ?? true;
  const encodeSrgb = opts.encodeSrgb ?? format === "rgba8unorm";
  const isSrgbTarget = !encodeSrgb;
  const mode = opts.mode ?? "auto";
  const tag = opts.label ?? "core-turntable";

  const clearValue = computeStudioClearColor(studioBgLinear, exposure, encodeSrgb);
  const bytesPerRow = alignBytesPerRow256(tileW * 4);
  const uniformScratch = new Float32Array(TURNTABLE_STRUCT_SIZES.TurntableUniformsUniform / 4);
  const ownedBuffers: GPUBuffer[] = [];
  const ownedTextures: GPUTexture[] = [];
  const validationScopes: Promise<GPUError | null>[] = [];
  let renderTargets: CoreRenderTargets | null = null;

  try {
    const setup = runValidationScoped(device, validationScopes, () => {
      const rt = createCoreRenderTargets(device, tileW, tileH, format, msaaCount);
      renderTargets = rt;
      const colorTex = device.createTexture({
        label: `${tag}-color`, size: [tileW, tileH, 1], format, usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC,
      });
      ownedTextures.push(colorTex);
      const colorView = colorTex.createView();
      const readbackBuf = device.createBuffer({
        label: `${tag}-readback`, size: bytesPerRow * tileH, usage: BUF_MAP_READ | BUF_COPY_DST,
      });
      ownedBuffers.push(readbackBuf);
      const uniformBuf = device.createBuffer({
        label: `${tag}-uniforms`, size: TURNTABLE_STRUCT_SIZES.TurntableUniformsUniform, usage: BUF_UNIFORM | BUF_COPY_DST,
      });
      ownedBuffers.push(uniformBuf);
      const module = device.createShaderModule({ label: `${tag}-shader`, code: turntableShader });
      const floorPipeline = device.createRenderPipeline({
        label: `${tag}-floor-pipe`, layout: "auto",
        vertex: { module, entryPoint: RAW_TURNTABLE_ENTRY_POINTS.vs_turntable_floor },
        fragment: { module, entryPoint: RAW_TURNTABLE_ENTRY_POINTS.fs_turntable_floor, targets: [{ format }] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: "less" },
        multisample: { count: msaaCount },
      });
      const floorBindGroup = createRenderBindGroup(
        device, floorPipeline, RAW_TURNTABLE_ENTRY_BINDINGS.vs_turntable_floor,
        RAW_TURNTABLE_ENTRY_BINDINGS.fs_turntable_floor, 0,
        { _tbl_TurntableUniforms: uniformBuf }, { label: `${tag}-floor-bg` },
      );
      return { rt, colorTex, colorView, readbackBuf, uniformBuf, module, floorPipeline, floorBindGroup };
    });

    let meshPipeline: GPURenderPipeline | null = null;
    const tiles: RenderedAssetTile[] = [];
    const aspect = tileW / tileH;

    const uploadUniforms = (framed: ReturnType<typeof computeAutoFramedCamera>): void => {
      packTurntableUniforms(uniformScratch, {
        viewProj: framed.viewProj, camPos: framed.camPos, target: framed.target,
        boundsRadius: framed.framingRadius, groundY: framed.groundY,
        vertexOffset: 0, indexOffset: 0, isSrgbTarget, exposure,
        floorRadius: Math.max(framed.framingRadius * 1.45, 1e-3),
        studioBgLinear,
      });
      device.queue.writeBuffer(setup.uniformBuf, 0, uniformScratch.buffer, uniformScratch.byteOffset, uniformScratch.byteLength);
    };

    for (const entry of entries) {
      const megaBuf = buildMegaBuf([entry.mesh]);
      const meshDesc = megaBuf.manifest.meshes[0];
      if (!meshDesc) throw new Error(`renderAssetSheet: failed to pack mesh "${entry.id}"`);
      if (mode === "auto" && entry.poses.length > 0 && entry.createPosePass === undefined) {
        throw new Error(`renderAssetSheet("${entry.id}"): asset declares ${entry.poses.length} pose(s) without createPosePass; pass mode: "static" to opt out`);
      }
      const usePoseMode = mode === "poses" ? true : mode === "static" ? false : entry.createPosePass !== undefined && entry.poses.length > 0;
      if (usePoseMode && (entry.createPosePass === undefined || entry.poses.length === 0)) {
        throw new Error(`renderAssetSheet("${entry.id}"): mode="poses" requires createPosePass and >= 1 pose`);
      }

      const perAssetBuffers: GPUBuffer[] = [];
      let activePosePass: AssetPosePass | null = null;
      let entryFailed = false;
      try {
        if (usePoseMode && entry.createPosePass !== undefined) {
          const factory = entry.createPosePass;
          activePosePass = runValidationScoped(device, validationScopes, () =>
            factory({
              device, format, depthFormat, sampleCount: msaaCount, asset: entry, mesh: meshDesc, megaBuf,
              positionsBuffer: createStorageUploadBuffer(device, `${tag}-pos`, megaBuf.positions, perAssetBuffers),
              normalsBuffer: createStorageUploadBuffer(device, `${tag}-norm`, megaBuf.normals, perAssetBuffers),
              uvsColorsBuffer: createStorageUploadBuffer(device, `${tag}-uvc`, megaBuf.uvsColors, perAssetBuffers),
              indicesBuffer: createStorageUploadBuffer(device, `${tag}-idx`, megaBuf.indices, perAssetBuffers),
            }),
          );
          for (let pIdx = 0; pIdx < entry.poses.length; pIdx++) {
            const pose = entry.poses[pIdx];
            if (!pose) continue;
            const poseView: TurntableViewSpec = {
              name: pose.name,
              yawRad: pose.view?.yawRad ?? DEFAULT_POSE_VIEW.yawRad,
              pitchRad: pose.view?.pitchRad ?? DEFAULT_POSE_VIEW.pitchRad,
              ...(pose.view?.distanceScale !== undefined ? { distanceScale: pose.view.distanceScale } : {}),
            };
            const framed = computeAutoFramedCamera(meshDesc, poseView, aspect, fovRad, framingPadding);
            const posePass = activePosePass;
            runValidationScoped(device, validationScopes, () => {
              uploadUniforms(framed);
              posePass.update({
                pose, poseIndex: pIdx, viewProj: framed.viewProj, view: framed.view, proj: framed.proj,
                camPos: framed.camPos, target: framed.target, boundsRadius: framed.framingRadius, encodeSrgb,
              });
              const enc = device.createCommandEncoder({ label: `${tag}-pose-${pose.name}` });
              const pass = beginTurntableRenderPass(enc, setup.rt, setup.colorView, msaaCount, clearValue);
              if (showFloor && framed.camPos[1] > framed.groundY) {
                pass.setPipeline(setup.floorPipeline); pass.setBindGroup(0, setup.floorBindGroup); pass.draw(6, 1, 0, 0);
              }
              posePass.draw(pass);
              pass.end();
              enc.copyTextureToBuffer({ texture: setup.colorTex }, { buffer: setup.readbackBuf, bytesPerRow, rowsPerImage: tileH }, { width: tileW, height: tileH, depthOrArrayLayers: 1 });
              device.queue.submit([enc.finish()]);
            });
            const read = await readbackSubmittedTile(device, validationScopes, setup.readbackBuf, tileW, tileH, bytesPerRow);
            tiles.push({ assetId: entry.id, label: pose.name, kind: "pose", width: tileW, height: tileH, rgba: read.rgba, coverage: read.coverage, camPos: framed.camPos, target: framed.target });
          }
        } else {
          const vertsCap = RAW_TURNTABLE_GPU_TABLES.TurntableVerts.capacity;
          const idxCap = RAW_TURNTABLE_GPU_TABLES.TurntableIndices.capacity;
          if (meshDesc.vertexCount > vertsCap) throw new RangeError(`renderAssetSheet("${entry.id}"): vertexCount=${meshDesc.vertexCount} exceeds ${vertsCap}`);
          if (meshDesc.indexCount > idxCap) throw new RangeError(`renderAssetSheet("${entry.id}"): indexCount=${meshDesc.indexCount} exceeds ${idxCap}`);

          const { pipe, meshBindGroup } = runValidationScoped(device, validationScopes, () => {
            if (meshPipeline === null) {
              meshPipeline = device.createRenderPipeline({
                label: `${tag}-mesh-pipe`, layout: "auto",
                vertex: { module: setup.module, entryPoint: RAW_TURNTABLE_ENTRY_POINTS.vs_turntable_mesh },
                fragment: { module: setup.module, entryPoint: RAW_TURNTABLE_ENTRY_POINTS.fs_turntable_mesh, targets: [{ format }] },
                primitive: { topology: "triangle-list", cullMode: "none" },
                depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: "less" },
                multisample: { count: msaaCount },
              });
            }
            const vertsBuf = device.createBuffer({ label: `${tag}-verts`, size: TURNTABLE_STRUCT_SIZES.TurntableVertsSlab, usage: BUF_STORAGE | BUF_COPY_DST });
            perAssetBuffers.push(vertsBuf);
            const indicesBuf = device.createBuffer({ label: `${tag}-indices`, size: TURNTABLE_STRUCT_SIZES.TurntableIndicesSlab, usage: BUF_STORAGE | BUF_COPY_DST });
            perAssetBuffers.push(indicesBuf);
            const vc = RAW_TURNTABLE_GPU_TABLES.TurntableVerts.columns, ic = RAW_TURNTABLE_GPU_TABLES.TurntableIndices.columns;
            if (megaBuf.positions.byteLength > 0) {
              device.queue.writeBuffer(vertsBuf, vc.pos.relOffset, megaBuf.positions.buffer, megaBuf.positions.byteOffset, megaBuf.positions.byteLength);
              device.queue.writeBuffer(vertsBuf, vc.norm.relOffset, megaBuf.normals.buffer, megaBuf.normals.byteOffset, megaBuf.normals.byteLength);
              device.queue.writeBuffer(vertsBuf, vc.uvc.relOffset, megaBuf.uvsColors.buffer, megaBuf.uvsColors.byteOffset, megaBuf.uvsColors.byteLength);
            }
            if (megaBuf.indices.byteLength > 0) {
              device.queue.writeBuffer(indicesBuf, ic.idx.relOffset, megaBuf.indices.buffer, megaBuf.indices.byteOffset, megaBuf.indices.byteLength);
            }
            const bg = createRenderBindGroup(
              device, meshPipeline, RAW_TURNTABLE_ENTRY_BINDINGS.vs_turntable_mesh, RAW_TURNTABLE_ENTRY_BINDINGS.fs_turntable_mesh, 0,
              { _tbl_TurntableUniforms: setup.uniformBuf, _tbl_TurntableVerts: vertsBuf, _tbl_TurntableIndices: indicesBuf },
              { label: `${tag}-mesh-bg` },
            );
            return { pipe: meshPipeline, meshBindGroup: bg };
          });

          for (const viewSpec of views) {
            const framed = computeAutoFramedCamera(meshDesc, viewSpec, aspect, fovRad, framingPadding);
            runValidationScoped(device, validationScopes, () => {
              uploadUniforms(framed);
              const enc = device.createCommandEncoder({ label: `${tag}-view-${viewSpec.name}` });
              const pass = beginTurntableRenderPass(enc, setup.rt, setup.colorView, msaaCount, clearValue);
              if (showFloor && framed.camPos[1] > framed.groundY) {
                pass.setPipeline(setup.floorPipeline); pass.setBindGroup(0, setup.floorBindGroup); pass.draw(6, 1, 0, 0);
              }
              if (meshDesc.indexCount > 0) { pass.setPipeline(pipe); pass.setBindGroup(0, meshBindGroup); pass.draw(meshDesc.indexCount, 1, 0, 0); }
              pass.end();
              enc.copyTextureToBuffer({ texture: setup.colorTex }, { buffer: setup.readbackBuf, bytesPerRow, rowsPerImage: tileH }, { width: tileW, height: tileH, depthOrArrayLayers: 1 });
              device.queue.submit([enc.finish()]);
            });
            const read = await readbackSubmittedTile(device, validationScopes, setup.readbackBuf, tileW, tileH, bytesPerRow);
            tiles.push({ assetId: entry.id, label: viewSpec.name, kind: "static_view", width: tileW, height: tileH, rgba: read.rgba, coverage: read.coverage, camPos: framed.camPos, target: framed.target });
          }
        }
      } catch (err) {
        entryFailed = true;
        throw err;
      } finally {
        destroyAllGpu(perAssetBuffers);
        if (activePosePass !== null) {
          if (entryFailed) {
            try { activePosePass.dispose(); } catch { /* preserve primary error */ }
          } else {
            activePosePass.dispose();
          }
        }
      }
    }

    await flushValidationScopes(validationScopes);

    const packed = packContactSheetRgba(tiles, {
      ...(opts.columns !== undefined ? { columns: opts.columns } : {}),
      ...(opts.padding !== undefined ? { padding: opts.padding } : {}),
    });
    return { ...packed, tiles, png: () => encodeRgbaPng(packed.rgba, packed.width, packed.height) };
  } finally {
    if (validationScopes.length > 0) await Promise.allSettled(validationScopes);
    destroyAllGpu(ownedBuffers);
    destroyAllGpu(ownedTextures);
    destroyCoreRenderTargets(renderTargets);
  }
}
