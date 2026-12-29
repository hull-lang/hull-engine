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
`createCoreRenderTargets(device, width, height, format, msaaCount = 4, opts?)` allocates depth + optional 4× MSAA color textures transactionally (zero leaks on failure). Pass `{ sampleableDepth: true }` for `TEXTURE_BINDING` usage, or `{ depthFormat: "depth32float", copyableDepth: true }` (with `msaaCount: 1`) when copying depth into `parts/post/` (`createPostPass`) for Sobel depth outlines. Tear down with `destroyCoreRenderTargets(targets)`.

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

## Geometry, glTF 2.0 `.glb` & GPU Skinning (`core/mesh/`)

- **`core/mesh/glb.ts` (`parseGlb`, `parseGlbScene`)** — Zero-dependency glTF 2.0 `.glb` boundary compatible with headless 3D toolchains (`sculta`, `hullyeah`, `bonedry`, `caulker`) or any standard glTF 2.0 asset:
  - `parseGlb`: single-primitive static mesh parser honoring `byteStride`, accessor bounds, finite floats, and optional `maxIndex16`.
  - `parseGlbScene`: full scene hierarchy walk (baked local-to-world TRS/matrix transforms), multi-primitive meshes with per-primitive `materialIndex`, `COLOR_0`, `TANGENT`, `TEXCOORD_1`, **`KHR_mesh_quantization`** (i8/u8/i16/u16 normalized & unnormalized), PBR materials + sampler/transform metadata, embedded image slices (Albedo, Normal, Packed ORM `R=AO/G=Roughness/B=Metallic`), `UCX_*`/`col_*` convex collision hull extraction, `*_LOD*` detection, deterministic named node `partId` in `normals.w`, scene markers (`spawn_*`/`hazard_*`/`trigger_*`/`light_*`), and `JOINTS_0`/`WEIGHTS_0`/`skins`/`animations`.
- **`core/mesh/textures.ts` (`decodeGlbImageToRgba`, `uploadGlbTexture`)** — Pure-TS embedded PNG decoder (1–16 bit, palette, `tRNS`, Packed ORM/sRGB) + browser `createImageBitmap` support + transactional WebGPU texture/mipmap uploader (`0/0/0` leaks on failure).
- **`core/mesh/codec.ts` (`buildMegaBuf`, `validateMegaBuf`, `parseMegaBufManifest`, `findMeshDescriptor`, `packRgba8Safe`)** — Packs static and skinned meshes into one validated `hull-megabuf-v1` buffer with optional `tangents` (`vec4<f32>`), `joints` (`u32` packed 4×u8), and `weights` (`vec4<f32>`) sections. All section offsets require **16-byte alignment**; `validateMegaBuf` checks section strides, formats, non-overlap, and per-mesh local index bounds. `buildMegaBuf` rejects IEEE-754 NaN packed vertex colors in `uvsColors[i * 4 + 2]`; pack procedural RGBA8 vertex colors via `packRgba8Safe(r, g, b, a)` (which decrements `a` by 1 when `blue >= 128 && (a & 0x7f) === 0x7f`, turning `127 -> 126` and `255 -> 254` to avoid NaN bit patterns).
- **`core/mesh/skin.hull` + `core/mesh/anim.ts` + `core/mesh/bone_upload.ts`** — Declares `gpu hull BoneMats[256]` (scalable via `.config.hull` `capacities`) and Hull 0.8.0 `@gpu_fn` helpers (`skin_pos`, `skin_normal`, `skin_dir`) paired with zero-alloc `evaluateClipPose` (`STEP`/`LINEAR`/`CUBICSPLINE`), `crossFadePoses`, `computeSkinMatricesInto`, and `createBoneMatrixUpload`.

## Asset Catalog, Studio Turntable & Cooker (`core/assets/`)

- **`core/assets/catalog.ts` (`defineAsset`, `createAssetCatalog`, `adaptGlbScene`)** — Typed registry accepting procedural `MegaBufMeshInput` or `.glb` bytes (parsed automatically via `parseGlbScene` with multi-primitive merge, node transforms, `KHR_mesh_quantization`, `UCX_*` colliders, materials, animations, and PNG dimension detection), collider metadata, custom `.hull?render` pose hooks, and named pose specs.
- **`core/assets/turntable.{hull,ts}` (`renderAssetSheet`), `sheet.ts` (`packContactSheetRgba`), `png.ts` (`encodeRgbaPng`)** — Renders 4-view auto-framed static studio turntables (pure `.hull?render` PBR studio shader, zero `.wgsl`) or multi-pose animated sheets through an asset's own `.hull?render` shader, returning per-tile RGBA8 buffers, asset-only alpha coverage, and a pure-TS PNG contact sheet (`0/0/0` GPU leaks).
- **`core/assets/cook.ts` (`cookAssets`, `emitAssetsJs`, `emitAssetsDts`)** — Enforces fail-closed budgets (triangles, vertices, bounds, grounding, finite non-zero normals, `invalidColor` NaN packed vertex colors, texture dimension caps), packs `MegaBuf`, and emits matching ESM JS + strict zero-`any` `assets.d.ts` (`AssetId`, `AnimId`, `MatId`).

## Data-Driven Levels & Lean Scene Primitives (`core/level/`, `core/scene/`)

- **`core/level/` (`parseLevelJson`, `parseLdtkLevel`, `extractLevelFromGlb`, `extractLevelFromGlbNodes`, `hydrateLevelToSlab`)** — Parses typed JSON levels, LDtk IntGrid/entity exports (with 2D solid rectangle merging), and 3D `.glb` scenes/marker nodes (`col_solid_*`/`UCX_*`/`spawn_*`/`hazard_*`/`trigger_*`/`light_*`) and hydrates `Transforms`, `Colliders`, and `SurfaceMaterials` in a single atomic pass with full-capacity tail clearing for history-independent `hull_slab_hash()`.
- **`core/scene/` (`SCENE_PALETTES`, `createSceneLightingRig`, `SceneEnvironment`, `writeSceneUniforms`, `SceneManager`, `measureFrameReadability`)** — Canonical 256-byte std140 `SceneUniforms` (`core/scene/uniforms.hull`), opt-in lighting presets with unconstrained overrides (zero forced art-direction clamps), transactional `SceneManager<TContext>`, and advisory readability metrics (`meanLuma`, WCAG `contrastRatio`, saturation, clipping, edge density).
