// Cross-track integration tests: `parseGlbScene` -> `AssetCatalog`/`cookAssets` and
// `extractLevelFromGlb` -> `hydrateLevelToSlab`, including LOD groups, skinning safety,
// PNG dimension lower bounds, global MAT_IDS remapping, and rotated/tilted OBB fidelity.

import { describe, expect, test } from "bun:test";
import { createAssetCatalog, defineAsset } from "../../core/assets/catalog.ts";
import { cookAssets, CookBudgetError } from "../../core/assets/cook.ts";
import { extractLevelFromGlb } from "../../core/level/glb_level.ts";
import { hydrateLevelToSlab } from "../../core/level/hydrate.ts";
import { BinBuilder, buildGlb, f32, i16, makeTestPng, u16 } from "./_glb_fixtures.ts";

describe("Cross-track glTF 2.0 integration (AssetCatalog + cookAssets + extractLevelFromGlb)", () => {
  test("AssetCatalog + cookAssets handle quantized multi-prim, per-group LODs, PNG bounds, MAT_IDS remap & fail-closed skinning", () => {
    const bb = new BinBuilder();
    const bvPos = bb.add(i16([0, 0, 0, 16384, 0, 0, 0, 16384, 0]));
    const bvNorm = bb.add(f32([0, 0, 1, 0, 0, 1, 0, 0, 1]));
    const bvIdx = bb.add(u16([0, 1, 2]));
    const bvCol = bb.add(f32([-1, 0, -1, 1, 0, -1, 1, 2, 1, -1, 2, 1]));
    const bvColIdx = bb.add(u16([0, 1, 2, 0, 2, 3]));
    const bvTime = bb.add(f32([0, 1]));
    const bvTrans = bb.add(f32([0, 0, 0, 0, 1, 0]));
    const bvPng = bb.add(makeTestPng(4, 2, 6, new Uint8Array(4 * 2 * 4).fill(200), 0));

    const glb = buildGlb({
      asset: { version: "2.0" }, extensionsUsed: ["KHR_mesh_quantization"], scene: 0, scenes: [{ nodes: [0, 1, 2, 3] }],
      bufferViews: bb.views,
      accessors: [
        { bufferView: bvPos, componentType: 5122, count: 3, type: "VEC3", normalized: true },
        { bufferView: bvNorm, componentType: 5126, count: 3, type: "VEC3" },
        { bufferView: bvIdx, componentType: 5123, count: 3, type: "SCALAR" },
        { bufferView: bvCol, componentType: 5126, count: 4, type: "VEC3" },
        { bufferView: bvColIdx, componentType: 5123, count: 6, type: "SCALAR" },
        { bufferView: bvTime, componentType: 5126, count: 2, type: "SCALAR" },
        { bufferView: bvTrans, componentType: 5126, count: 2, type: "VEC3" },
      ],
      images: [{ name: "albedo", mimeType: "image/png", bufferView: bvPng }],
      textures: [{ source: 0 }],
      materials: [{ name: "painted_metal", pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
      meshes: [
        { name: "prop", primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 }, { attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 }] },
        { name: "wheel_m", primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 }] },
        { name: "col_mesh", primitives: [{ attributes: { POSITION: 3 }, indices: 4 }] },
      ],
      nodes: [
        { name: "body_LOD0", mesh: 0 },
        { name: "body_LOD1", mesh: 1 },
        { name: "wheel", mesh: 1 },
        { name: "UCX_prop", mesh: 2, translation: [2, 0, 0] },
      ],
      animations: [{ name: "bob", samplers: [{ input: 5, output: 6, interpolation: "LINEAR" }], channels: [{ sampler: 0, target: { node: 0, path: "translation" } }] }],
    }, bb.finish());

    // Default LOD0 keeps body_LOD0 (6 idx) + unsuffixed wheel (3 idx) = 9 indices; lodLevel: 1 keeps body_LOD1 (3) + wheel (3) = 6
    const cat0 = createAssetCatalog([defineAsset({ id: "quant_prop", source: { kind: "glb", bytes: glb } })]);
    const cat1 = createAssetCatalog([defineAsset({ id: "quant_lod1", source: { kind: "glb", bytes: glb, sceneOptions: { lodLevel: 1 } } })]);
    expect([cat0.get("quant_prop").mesh.indices.length, cat1.get("quant_lod1").mesh.indices.length]).toEqual([9, 6]);
    expect(cat0.get("quant_prop").colliders).toEqual([{ name: "UCX_prop", kind: "convex", center: [2, 1, 0], halfExtents: [1, 1, 1] }]);
    expect([cat0.get("quant_prop").materials, cat0.get("quant_prop").animations, cat0.get("quant_prop").textureMaxDim]).toEqual([["painted_metal"], ["bob"], 4]);

    // Global MAT_IDS remapping across 2 assets ("red" -> 0, "blue" -> 1)
    const mkColorGlb = (matName: string) => {
      const b2 = new BinBuilder();
      const p = b2.add(f32([0, 0, 0, 1, 0, 0, 0, 1, 0])), n = b2.add(f32([0, 0, 1, 0, 0, 1, 0, 0, 1]));
      return buildGlb({
        asset: { version: "2.0" }, bufferViews: b2.views,
        accessors: [{ bufferView: p, componentType: 5126, count: 3, type: "VEC3" }, { bufferView: n, componentType: 5126, count: 3, type: "VEC3" }],
        materials: [{ name: matName }], meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, material: 0 }] }],
      }, b2.finish());
    };
    const cookedMats = cookAssets([
      defineAsset({ id: "a_red", source: { kind: "glb", bytes: mkColorGlb("red") } }),
      defineAsset({ id: "b_blue", source: { kind: "glb", bytes: mkColorGlb("blue") } }),
    ]);
    expect(cookedMats.manifest.materialNames).toEqual(["red", "blue"]);
    expect([cookedMats.megaBuf.uvsColors[3], cookedMats.megaBuf.uvsColors[3 * 4 + 3]]).toEqual([0, 1]);

    // Oversized 64px PNG + JPEG cannot be bypassed by smaller declared textureMaxDim
    const b3 = new BinBuilder();
    const p3 = b3.add(f32([0, 0, 0, 1, 0, 0, 0, 1, 0])), n3 = b3.add(f32([0, 0, 1, 0, 0, 1, 0, 0, 1]));
    const bigPng = b3.add(makeTestPng(64, 1, 6, new Uint8Array(64 * 4).fill(180), 0));
    const mixTexGlb = buildGlb({
      asset: { version: "2.0" }, bufferViews: b3.views,
      accessors: [{ bufferView: p3, componentType: 5126, count: 3, type: "VEC3" }, { bufferView: n3, componentType: 5126, count: 3, type: "VEC3" }],
      images: [{ mimeType: "image/png", bufferView: bigPng }, { mimeType: "image/jpeg", uri: "data:image/jpeg;base64,/9j/4AAQ" }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 } }] }],
    }, b3.finish());
    expect(() => cookAssets([defineAsset({ id: "mix", source: { kind: "glb", bytes: mixTexGlb }, textureMaxDim: 16 })], { maxTextureDim: 16 })).toThrow(CookBudgetError);

    // External image URI rejected on default parseGlbScene path
    const extGlb = buildGlb({
      asset: { version: "2.0" }, bufferViews: b3.views.slice(0, 2),
      accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: "VEC3" }, { bufferView: 1, componentType: 5126, count: 3, type: "VEC3" }],
      images: [{ uri: "albedo.png" }], meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 } }] }],
    }, b3.finish());
    expect(() => createAssetCatalog([defineAsset({ id: "ext", source: { kind: "glb", bytes: extGlb } })])).toThrow(/bufferView or base64 data URI/);

    // Mixed skinned + rigid submeshes and multiple skins fail closed
    const b4 = new BinBuilder();
    const sPos = b4.add(f32([0, 0, 0, 1, 0, 0, 0, 1, 0])), sNorm = b4.add(f32([0, 0, 1, 0, 0, 1, 0, 0, 1]));
    const sJnt = b4.add(u16([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])), sWgt = b4.add(f32([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]));
    const mkSkGlb = (nodes: unknown[], skins: unknown[]) => buildGlb({
      asset: { version: "2.0" }, bufferViews: b4.views,
      accessors: [
        { bufferView: sPos, componentType: 5126, count: 3, type: "VEC3" }, { bufferView: sNorm, componentType: 5126, count: 3, type: "VEC3" },
        { bufferView: sJnt, componentType: 5123, count: 3, type: "VEC4" }, { bufferView: sWgt, componentType: 5126, count: 3, type: "VEC4" },
      ],
      meshes: [
        { name: "sk", primitives: [{ attributes: { POSITION: 0, NORMAL: 1, JOINTS_0: 2, WEIGHTS_0: 3 } }] },
        { name: "rg", primitives: [{ attributes: { POSITION: 0, NORMAL: 1 } }] },
      ],
      nodes, skins,
    }, b4.finish());
    expect(() => createAssetCatalog([defineAsset({ id: "mix_sk", source: { kind: "glb", bytes: mkSkGlb([{ name: "j0" }, { name: "body", mesh: 0, skin: 0 }, { name: "sword", mesh: 1 }], [{ joints: [0] }]) } })])).toThrow(/mixed skinned/);
    expect(() => createAssetCatalog([defineAsset({ id: "mix_sk_rev", source: { kind: "glb", bytes: mkSkGlb([{ name: "j0" }, { name: "unsk_j", mesh: 0 }, { name: "body", mesh: 0, skin: 0 }], [{ joints: [0] }]) } })])).toThrow(/mixed skinned/);
    expect(createAssetCatalog([defineAsset({ id: "solo_unsk_j", source: { kind: "glb", bytes: mkSkGlb([{ name: "unsk_j", mesh: 0 }], []) } })]).get("solo_unsk_j").mesh.joints).toBeUndefined();
    expect(() => createAssetCatalog([defineAsset({ id: "two_sk", source: { kind: "glb", bytes: mkSkGlb([{ name: "j0" }, { name: "j1" }, { name: "a", mesh: 0, skin: 0 }, { name: "b", mesh: 0, skin: 1 }], [{ joints: [0] }, { joints: [1] }]) } })])).toThrow(/multiple skins/);

    // Mesh-name LOD suffixes (unsuffixed node names) & duplicate glTF material names ["a","a","b"] -> lanes [0,0,1]
    const b5 = new BinBuilder(), p5 = b5.add(f32([0, 0, 0, 1, 0, 0, 0, 1, 0])), n5 = b5.add(f32([0, 0, 1, 0, 0, 1, 0, 0, 1]));
    const meshLodGlb = buildGlb({
      asset: { version: "2.0" }, bufferViews: b5.views,
      accessors: [{ bufferView: p5, componentType: 5126, count: 3, type: "VEC3" }, { bufferView: n5, componentType: 5126, count: 3, type: "VEC3" }],
      materials: [{ name: "a" }, { name: "a" }, { name: "b" }],
      meshes: [
        { name: "body_LOD0", primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, material: 0 }, { attributes: { POSITION: 0, NORMAL: 1 }, material: 1 }, { attributes: { POSITION: 0, NORMAL: 1 }, material: 2 }] },
        { name: "body_LOD1", primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, material: 2 }] },
      ],
      nodes: [{ name: "Body", mesh: 0 }, { name: "Body.001", mesh: 1 }],
    }, b5.finish());
    const dupCook = cookAssets([defineAsset({ id: "mlod", source: { kind: "glb", bytes: meshLodGlb } })]);
    expect(dupCook.megaBuf.manifest.totalIndices).toBe(9); // LOD0 only (3 prims), LOD1 excluded
    expect(dupCook.manifest.materialNames).toEqual(["a", "b"]);
    expect([dupCook.megaBuf.uvsColors[3], dupCook.megaBuf.uvsColors[3 * 4 + 3], dupCook.megaBuf.uvsColors[6 * 4 + 3]]).toEqual([0, 0, 1]);
    expect(createAssetCatalog([defineAsset({ id: "mlod1", source: { kind: "glb", bytes: meshLodGlb, sceneOptions: { lodLevel: 1 } } })]).get("mlod1").mesh.indices.length).toBe(3);
  });

  test("extractLevelFromGlb preserves 45-deg yaw OBBs, rejects 30-deg tilts & unmapped col_*, handles ./- names, and hydrates slab", () => {
    const bb = new BinBuilder();
    const bvWall = bb.add(f32([-4, -1, -0.5, 4, -1, -0.5, 4, 1, 0.5, -4, 1, 0.5]));
    const bvIdx = bb.add(u16([0, 1, 2, 0, 2, 3]));
    const q45 = [0, Math.sin(Math.PI / 8), 0, Math.cos(Math.PI / 8)];
    const glb = buildGlb({
      asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: [0, 1, 2, 3, 4, 5, 6, 7] }], bufferViews: bb.views,
      accessors: [{ bufferView: bvWall, componentType: 5126, count: 4, type: "VEC3" }, { bufferView: bvIdx, componentType: 5123, count: 6, type: "SCALAR" }],
      meshes: [{ name: "UCX_wall", primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }, { name: "col_box", primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
      nodes: [
        { name: "wall_a", mesh: 0, translation: [10, 1, -5], rotation: q45, extras: { materialId: 3 } },
        { name: "UCX.001", mesh: 0, translation: [0, 1, 0] },
        { name: "spawn_player", mesh: 1, translation: [5, 1, 7] },
        { name: "trigger.001", mesh: 0, translation: [0, 1, -12], rotation: q45 },
        { name: "hazard-lava", translation: [-4, 0, 4] },
        { name: "col_solid_pad", translation: [0, -0.5, 0], scale: [20, 1, 20] },
        { name: "light_sun", extras: { color: [1, 0.95, 0.9], intensity: 2.0 } },
        { name: "hazard_zone", mesh: 0, translation: [0, 1, 8] },
      ],
    }, bb.finish());

    const level = extractLevelFromGlb(glb, { id: "glb_arena" });
    expect(level.solids.length).toBe(3);
    expect(level.solids[0]?.id).toBe("UCX_wall");
    expect(level.solids[0]?.halfExtents[0]).toBeCloseTo(4, 5);
    expect(level.solids[0]?.halfExtents[1]).toBeCloseTo(1, 5);
    expect(level.solids[0]?.halfExtents[2]).toBeCloseTo(0.5, 5);
    expect(level.solids[0]?.yaw).toBeCloseTo(Math.PI / 4, 4);
    expect(level.solids[1]?.id).toBe("UCX.001");
    expect(level.spawns.find((s) => s.id === "spawn_player")?.position).toEqual([5, 1, 7]);
    expect(level.spawns.find((s) => s.id === "hazard-lava")?.kind).toBe("hazard");
    expect(level.triggers.find((t) => t.id === "trigger.001")?.halfExtents[0]).toBeCloseTo(4, 5);
    expect(level.triggers.find((t) => t.id === "trigger.001")?.halfExtents[1]).toBeCloseTo(1, 5);
    expect(level.triggers.find((t) => t.id === "trigger.001")?.halfExtents[2]).toBeCloseTo(0.5, 5);
    expect(level.triggers.find((t) => t.id === "trigger.001")?.yaw).toBeCloseTo(Math.PI / 4, 4);
    expect(level.triggers.find((t) => t.id === "hazard_zone")?.halfExtents[0]).toBeCloseTo(4, 5);
    expect(level.spawns.find((s) => s.id === "hazard_zone")).toBeUndefined();

    // 30-degree pitch tilt on UCX_ramp rejects; unmapped col_wall rejects
    const qTilt = [Math.sin(Math.PI / 12), 0, 0, Math.cos(Math.PI / 12)];
    const tiltGlb = buildGlb({ asset: { version: "2.0" }, bufferViews: bb.views, accessors: [{ bufferView: bvWall, componentType: 5126, count: 4, type: "VEC3" }, { bufferView: bvIdx, componentType: 5123, count: 6, type: "SCALAR" }], meshes: [{ name: "box", primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }], nodes: [{ name: "UCX_ramp", mesh: 0, rotation: qTilt }] }, bb.finish());
    expect(() => extractLevelFromGlb(tiltGlb)).toThrow(/pitch\/roll tilt/);
    const unmappedGlb = buildGlb({ asset: { version: "2.0" }, bufferViews: bb.views, accessors: [{ bufferView: bvWall, componentType: 5126, count: 4, type: "VEC3" }, { bufferView: bvIdx, componentType: 5123, count: 6, type: "SCALAR" }], meshes: [{ name: "box", primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }], nodes: [{ name: "col_wall", mesh: 0 }] }, bb.finish());
    expect(() => extractLevelFromGlb(unmappedGlb)).toThrow(/Unmapped GLB collider/);

    const cap = 16, mkCol = () => new Float32Array(cap);
    const tables = {
      Transforms: { len: 0, cap, pos_x: mkCol(), pos_y: mkCol(), pos_z: mkCol(), yaw: mkCol(), pitch: mkCol(), roll: mkCol(), scale: mkCol(), prev_pos_x: mkCol(), prev_pos_y: mkCol(), prev_pos_z: mkCol(), prev_yaw: mkCol(), prev_pitch: mkCol(), prev_roll: mkCol(), flags: new Uint32Array(cap) },
      Colliders: { len: 0, cap, pos_x: mkCol(), pos_y: mkCol(), pos_z: mkCol(), half_x: mkCol(), half_y: mkCol(), half_z: mkCol(), yaw: mkCol(), radius: mkCol(), layer: new Uint32Array(cap), mask: new Uint32Array(cap), prop_flags: new Uint32Array(cap), owner_idx: new Int32Array(cap) },
    };
    expect(hydrateLevelToSlab(level, tables).collidersCount).toBe(3);
  });
});
