# Camera, Culling & Rendering

`core/render/` and `core/mesh/` provide zero-allocation camera math, Metal-safe GPU frustum culling, transactional MSAA targets, debug line rendering, pass timing, screen-space AABB projection, and GLB/MegaBuf geometry codecs.

All coordinates use a **right-handed Y-up** world and WebGPU `[0, 1]` clip-space depth.

## 5-Mode Universal Camera (`core/render/camera.ts`)

`CameraRig` is a discriminated union supporting 2D, isometric, and 3D games without changing camera APIs:

| `rig.kind` | Slab `Camera.mode` | Projection | Key Fields |
| :--- | :--- | :--- | :--- |
| **`"perspective"`** | `0` (`CAMERA_MODE_PERSPECTIVE`) | Perspective | `eye{X,Y,Z}`, `target{X,Y,Z}`, optional `up{X,Y,Z}`, `fovRad`, `aspect`, `near`, `far` |
| **`"ortho2d"`** | `1` (`CAMERA_MODE_ORTHO2D`) | Orthographic | `centerX`, `centerY`, `orthoHeight`, `aspect`, `zoom`, `rotationRad`, `near`, `far` |
| **`"isometric"`** | `2` (`CAMERA_MODE_ISOMETRIC`) | Orthographic | `target{X,Y,Z}`, `orthoHeight`, `aspect`, `distance`, `yawRad` (default $\pi/4$), `pitchRad` (default $\arctan(1/\sqrt{2})$), `zoom` |
| **`"first_person"`** | `3` (`CAMERA_MODE_FIRST_PERSON`) | Perspective | `eye{X,Y,Z}`, `yawRad`, `pitchRad`, `rollRad`, `fovRad`, `aspect`, `near`, `far` |
| **`"third_person"`** | `4` (`CAMERA_MODE_THIRD_PERSON`) | Perspective | `target{X,Y,Z}`, `distance`, `yawRad`, `pitchRad`, `shoulderOffsetX`, `heightOffsetY`, `fovRad`, `aspect`, `near`, `far` |

### Zero-Allocation Frame Math & Ray Picking

```ts
import {
  cameraRigFromSlab,
  computeCameraViewProj,
  mat4InvertInto,
  screenToWorldRayInto,
} from "@hull-lang/engine/core/render/camera";

const view = new Float32Array(16);
const proj = new Float32Array(16);
const viewProj = new Float32Array(16);
const invViewProj = new Float32Array(16);
const basis = new Float32Array(9); // [right(3), up(3), forward(3)]
const rayOrigin = new Float32Array(3);
const rayDir = new Float32Array(3);

// Build view/proj/viewProj directly from the slab Camera[1] table
const rig = cameraRigFromSlab(prog.tables.Camera, canvas.width / canvas.height);
computeCameraViewProj(view, proj, viewProj, rig, basis);
mat4InvertInto(invViewProj, viewProj);

// Unproject cursor NDC (-1..1) into a world-space ray (works for both perspective and ortho)
screenToWorldRayInto(rayOrigin, rayDir, ndcX, ndcY, invViewProj);
```

`mat4LookAt` accepts arbitrary `(upX, upY, upZ)` vectors and automatically falls back to a non-collinear axis when looking straight up or down (nadir/zenith/flight views).

## 3-Pass GPU Frustum Culling (`core/render/cull.ts` & `cull.hull`)

`createGpuFrustumCuller` compiles `core/render/cull.hull?compute` to cull up to `CULL_MAX_ITEMS` (`CullVisible.cap`, default `2048`) items into up to `CULL_MAX_BATCHES` (`8`) indirect draw batches completely on the GPU:

1. **Pass 1 (`cull_reset_batches`)** — Resets each batch's `instanceCount` to `0`.
2. **Pass 2 (`cull_transforms` or `cull_items`)** — Tests bounding spheres against the 5 or 6 frustum planes extracted from `viewProj`, atomically appends surviving indices into `CullVisible.indices[batchIdx * batchStride + slot]`, and increments `CullIndirect.args[batch * 5 + 1]`.
3. **Pass 3 (`cull_clamp_batches`)** — Clamps `instanceCount <= batchStride` so an overflowing batch can never spill into and draw the next batch's indices.

All 3 passes execute through `@hull-lang/sdk`'s `dispatchChainedCompute` (explicit pass boundaries safe on Apple Metal).

```ts
import { createGpuFrustumCuller, packCullItemMeta } from "@hull-lang/engine/core/render/cull";

const culler = createGpuFrustumCuller({
  device,
  batches: [
    { count: meshA.indexCount, first: meshA.indexOffset, baseOrFirstInstance: 0, firstInstance: 0 },
    { count: meshB.indexCount, first: meshB.indexOffset, baseOrFirstInstance: 0, firstInstance: 0 },
  ],
  testFarPlane: true,
});

// Upload SoA CullItems columns (or pass `transformsBuffer` at init to cull `Transforms` directly)
culler.uploadItems(cx, cy, cz, radius, packed, itemCount);
culler.encode(encoder, viewProj, itemCount);

// Inside render pass:
renderPass.drawIndexedIndirect(culler.indirectBuffer, culler.batchIndirectOffset(0));
// Vertex shader reads visible index from CullVisible.indices[culler.batchBase(batchIdx) + instanceIndex]
```

> [!IMPORTANT]
> **One culler per view per submit.** Calling `culler.encode()` twice on the same `GPUCommandEncoder` throws immediately (`WeakSet<GPUCommandEncoder>` guard) so a second view (shadow pass, split-screen, reflection) can never silently overwrite the first view's uniform buffer before queue submission. Allocate one `GpuFrustumCuller` per view.

CPU-side frustum helpers are also available in `core/render/frustum.ts`: `extractFrustumPlanesInto(out, viewProj)` and `isSphereInFrustum(planes, x, y, z, radius)`.

## Render Targets, Debug Lines, Timing & Projection

### `core/render/targets.ts`
`createCoreRenderTargets(device, width, height, format, msaaCount = 4, opts?)` allocates `depth24plus` + optional 4× MSAA color textures transactionally (zero leaks on failure). Pass `{ sampleableDepth: true }` when depth needs `TEXTURE_BINDING` usage (soft particles, SSAO, water depth fade). Tear down with `destroyCoreRenderTargets(targets)`.

### `core/render/debug.ts`
`createDebugLinePass({ device, targetFormat, sampleCount?, depthFormat?, depthCompare? })` renders up to `DebugDraws.cap` (default `512`) world-space line segments straight from `core/slab.hull`'s `DebugDraws` bytes via `debug.hull?render`:

```ts
const debugPass = createDebugLinePass({ device, targetFormat: format, sampleCount: 4 });
debugPass.upload(viewProj, debugDrawsBytes, prog.tables.DebugDraws.len, 0.9);
debugPass.draw(renderPass);
```

### `core/render/graph.ts`
Thin wrappers over `@hull-lang/sdk`:
- `createCorePassTimer(device, passLabels)` — Double-buffered WebGPU timestamp profiler (`passWrites`, `resolve`, `markSubmitted`, `poll`, `getPassUs`, `dispose`).
- `installCoreGpuLeakGuard(device, opts)` — Tracks live GPU buffers, textures, and query sets plus TBDR MSAA `storeOp: "discard"` checks.

### `core/render/projection.ts`
Domain-neutral 2D screen-space AABB projection for automated visual testing and overlays:
- `projectAabb(vp, cx, cy, cz, hx, hy, hz, width, height)` -> `{ bboxPx, bboxNorm, depth } | null`
- `exportGbufferFrame({ tick, simTime, width, height, camera, entities })` -> `GbufferFrameExport` (version 2, carrying caller-supplied `id`, `slot`, `kind`, and optional generic `meta`).

## Geometry Pipeline (`core/mesh/`)

- **`core/mesh/glb.ts` (`parseGlb`)** — Strict, zero-dependency GLB 2.0 binary parser honoring interleaved `byteStride`, accessor bounds, finite floats, and optional `maxIndex16` checks. Outputs 16-byte-aligned `vec4` `positions`, `normals`, `uvsColors`, and `Uint32Array` `indices`.
- **`core/mesh/codec.ts` (`buildMegaBuf`, `validateMegaBuf`, `parseMegaBufManifest`, `findMeshDescriptor`)** — Packs multiple meshes into one validated `hull-megabuf-v1` storage buffer for vertex pulling with a JSON manifest (`vertexOffset`, `indexOffset`, `boundsRadius`, `aabbMin`/`aabbMax`).
