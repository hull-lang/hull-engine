// Tests for glTF 2.0 `.glb` scene parsing, KHR_mesh_quantization, embedded PNG/ORM decoding,
// and extended MegaBuf skinning/tangent sections.

import { describe, expect, test } from "bun:test";
import { buildMegaBuf, parseMegaBufManifest, validateMegaBuf } from "../../core/mesh/codec.ts";
import { parseGlb, parseGlbScene } from "../../core/mesh/glb.ts";
import { decodeGlbImageToRgba } from "../../core/mesh/textures.ts";
import { BinBuilder, buildGlb, f32, i8, i16, makeTestPng, must, packPng, pngChunk, u8, u16 } from "./_glb_fixtures.ts";

describe("glTF 2.0 Scene Parser, Quantization, Embedded PNG & MegaBuf", () => {
  test("parses hierarchy, multi-prim/materials, UV1, samplers, COLOR_0, TANGENT, UCX_/col_, LODs, partId, markers & edge cases", async () => {
    const bb = new BinBuilder(), s2 = Math.SQRT1_2;
    const bvPos = bb.add(f32([0, 0, 0, 1, 0, 0, 0, 1, 0])), bvNorm = bb.add(f32([s2, s2, 0, s2, s2, 0, s2, s2, 0]));
    const bvTan = bb.add(f32([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1])), bvCol = bb.add(u8([255, 128, 0, 255, 255, 255, 0, 255, 255]));
    const bvUv1 = bb.add(f32([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])), bvIdx = bb.add(u16([0, 1, 2]));
    const bvOrm = bb.add(makeTestPng(2, 2, 2, u8([200, 120, 40, 220, 100, 10, 180, 140, 80, 255, 60, 0]), 4));
    const bvAlb = bb.add(makeTestPng(2, 2, 6, u8([255, 0, 0, 255, 0, 255, 0, 200, 0, 0, 255, 128, 255, 255, 0, 64]), 1));
    const glb = buildGlb({
      asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: [0, 4, 5, 6, 7, 8] }], bufferViews: bb.views,
      accessors: [
        { bufferView: bvPos, componentType: 5126, count: 3, type: "VEC3" }, { bufferView: bvNorm, componentType: 5126, count: 3, type: "VEC3" },
        { bufferView: bvTan, componentType: 5126, count: 3, type: "VEC4" }, { bufferView: bvCol, componentType: 5121, count: 3, type: "VEC3", normalized: true },
        { bufferView: bvIdx, componentType: 5123, count: 3, type: "SCALAR" }, { bufferView: bvUv1, componentType: 5126, count: 3, type: "VEC2" },
      ],
      images: [{ name: "orm_map", mimeType: "image/png", bufferView: bvOrm }, { name: "albedo_map", mimeType: "image/png", bufferView: bvAlb }],
      samplers: [{ magFilter: 9728, minFilter: 9987, wrapS: 33071, wrapT: 33648 }],
      textures: [{ source: 0, sampler: 0 }, { source: 1 }],
      materials: [
        { name: "hull_metal", pbrMetallicRoughness: { baseColorFactor: [0.5, 1, 1, 1], metallicFactor: 0.85, roughnessFactor: 0.35, baseColorTexture: { index: 1, extensions: { KHR_texture_transform: { offset: [0.25, 0.5], scale: [2, 2], rotation: 0 } } }, metallicRoughnessTexture: { index: 0, texCoord: 1 } }, occlusionTexture: { index: 0, strength: 0.9 }, emissiveFactor: [0.1, 0.2, 0.3], alphaMode: "MASK", alphaCutoff: 0.4, doubleSided: true },
        { name: "trim", pbrMetallicRoughness: { baseColorFactor: [0.2, 0.4, 0.6, 1] } },
      ],
      meshes: [
        { name: "chassis", primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TANGENT: 2, COLOR_0: 3, TEXCOORD_1: 5 }, indices: 4, material: 0 }, { attributes: { POSITION: 0, NORMAL: 1 }, indices: 4, material: 1 }] },
        { name: "box", primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TANGENT: 2 }, indices: 4 }] },
      ],
      nodes: [
        { name: "root", translation: [10, 0, 0], children: [1, 2, 3] }, { name: "turret_LOD2", mesh: 0, translation: [0, 2, 0] },
        { name: "mirrored_LOD0", mesh: 1, scale: [-3e-5, 6e-5, 3e-5] }, { name: "UCX_turret", mesh: 1, translation: [0, 5, 0] },
        { name: "col_floor", mesh: 1, matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -4, 0, 2, 1] },
        { name: "spawn_player", translation: [3, 1, -2], extras: { team: 1 } },
        { name: "trigger_flat", rotation: [s2, 0, 0, s2], scale: [2, 0, 3] },
        { name: "aniso_pos", mesh: 1, scale: [3e-5, 6e-5, 3e-5] },
        { name: "no_norm_tan", mesh: 0 },
      ],
    }, bb.finish());

    const scene = parseGlbScene(glb);
    expect(scene.partNames).toEqual(["turret_LOD2", "mirrored_LOD0", "aniso_pos", "no_norm_tan"]);
    const s0 = must(scene.submeshes[0], "s0"), s1 = must(scene.submeshes[1], "s1"), sMir = must(scene.submeshes[2], "sMir"), sAniso = must(scene.submeshes[3], "sAniso");
    expect([s0.lodLevel, s0.partId, s0.normals[3], s0.materialIndex, s1.materialIndex, s1.partId, s0.positions[0], s0.positions[1]]).toEqual([2, 0, 0, 0, 1, 0, 10, 2]);
    expect(s0.uvs1?.[0]).toBeCloseTo(0.1, 4);
    const packed0 = new Uint32Array(s0.uvsColors.buffer)[2] ?? 0;
    expect([packed0 & 255, (packed0 >>> 8) & 255, (packed0 >>> 24) & 255, sMir.partId, sMir.normals[3], ...Array.from(sMir.indices), sMir.tangents?.[3]]).toEqual([128, 128, 254, 1, 1, 0, 2, 1, -1]);
    expect(sAniso.normals[0]).toBeCloseTo(0.8944, 3); expect(sAniso.normals[1]).toBeCloseTo(0.4472, 3);
    expect(sMir.normals[0]).toBeCloseTo(-0.8944, 3); expect(sMir.normals[1]).toBeCloseTo(0.4472, 3);
    expect([scene.colliders.map((c) => c.name), scene.colliders[0]?.aabbMin, scene.colliders[1]?.aabbMin]).toEqual([["UCX_turret", "col_floor"], [10, 5, 0], [-4, 0, 2]]);
    expect([scene.materials[0]?.alphaMode, scene.materials[0]?.metallicRoughnessTexture?.sampler?.addressModeU, scene.materials[0]?.metallicRoughnessTexture?.sampler?.magFilter, scene.materials[0]?.baseColorTexture?.transform?.offset]).toEqual(["MASK", "clamp-to-edge", "nearest", [0.25, 0.5]]);
    const flatM = must(scene.markers.find((m) => m.name === "trigger_flat"), "trigger_flat");
    expect(Math.abs(flatM.rotation[0])).toBeCloseTo(s2, 3); expect(Math.abs(flatM.rotation[3])).toBeCloseTo(s2, 3);

    const decOrm = await decodeGlbImageToRgba(must(scene.images[0], "orm")), decAlb = await decodeGlbImageToRgba(must(scene.images[1], "alb"));
    expect([decOrm.width, decOrm.height, decOrm.data[0], decOrm.data[1], decOrm.data[2], decOrm.data[3], decAlb.data[4], decAlb.data[5], decAlb.data[6], decAlb.data[7]]).toEqual([2, 2, 200, 120, 40, 255, 0, 255, 0, 200]);
    const idx4Png = packPng(2, 1, 4, 3, u8([0, 0x01]), [pngChunk("PLTE", u8([10, 20, 30, 40, 50, 60])), pngChunk("tRNS", u8([123, 255]))]);
    expect(Array.from((await decodeGlbImageToRgba(idx4Png, "image/png")).data)).toEqual([10, 20, 30, 123, 40, 50, 60, 255]);
    const gray1Png = packPng(2, 1, 1, 0, u8([0, 0x80]));
    expect(Array.from((await decodeGlbImageToRgba(gray1Png, "image/png")).data)).toEqual([255, 255, 255, 255, 0, 0, 0, 255]);
    const bombPng = packPng(1, 1, 8, 0, new Uint8Array(64));
    await expect(decodeGlbImageToRgba(bombPng, "image/png")).rejects.toThrow(/exceeds expected scanline/);
    const badCrc = new Uint8Array(must(scene.images[0], "orm").bytes); badCrc[badCrc.length - 1] = (badCrc[badCrc.length - 1] ?? 0) ^ 0xff;
    await expect(decodeGlbImageToRgba(badCrc, "image/png")).rejects.toThrow(/CRC mismatch/);

    expect(() => parseGlbScene(buildGlb({ asset: { version: "2.0" }, extensionsRequired: ["KHR_draco_mesh_compression"] }, new Uint8Array(4)))).toThrow(/Unsupported required glTF extension/);
    expect(() => parseGlbScene(buildGlb({ asset: { version: "2.0" }, nodes: [{ children: [1] }, { children: [0] }] }, new Uint8Array(4)))).toThrow(/cycle/i);
    const mBb = new BinBuilder(), mPos = mBb.add(f32([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1])), mTan = mBb.add(f32([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1])), mIdx = mBb.add(u16([0, 1, 2, 0, 2, 3]));
    const mGlb = buildGlb({
      asset: { version: "2.0" }, scenes: [{ nodes: [0] }, { nodes: [1] }], bufferViews: mBb.views,
      accessors: [{ bufferView: mPos, componentType: 5126, count: 4, type: "VEC3" }, { componentType: 5126, count: 4, type: "VEC3", sparse: { count: 1 } }, { bufferView: mTan, componentType: 5126, count: 4, type: "VEC4" }, { bufferView: mIdx, componentType: 5123, count: 6, type: "SCALAR" }],
      meshes: [{ name: "mA", primitives: [{ attributes: { POSITION: 0, TANGENT: 2 }, indices: 3 }] }, { name: "mB", primitives: [{ attributes: { POSITION: 1 } }] }],
      nodes: [{ name: "inA", mesh: 0 }, { name: "inB", mesh: 1 }],
    }, mBb.finish());
    const sc0 = parseGlbScene(mGlb, { sceneIndex: 0 });
    expect([sc0.partNames, sc0.submeshes[0]?.tangents, sc0.submeshes[0]?.vertexCount]).toEqual([["inA"], undefined, 6]);
    expect(sc0.submeshes[0]?.normals[2]).toBeCloseTo(1, 4); expect(sc0.submeshes[0]?.normals[12]).toBeCloseTo(1, 4);
    expect(() => parseGlbScene(mGlb, { sceneIndex: 1 })).toThrow(/sparse is not supported/);
    expect(() => parseGlbScene(buildGlb({ asset: { version: "2.0" }, bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 8 }], accessors: [{ bufferView: 0, componentType: 5126, count: 1, type: "VEC3" }], meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }] }, new Uint8Array(8)))).toThrow(/overflows/);
  });

  test("decodes KHR_mesh_quantization (i16/u16/i8 normalized & unnormalized) and validates extended MegaBuf", () => {
    const bb = new BinBuilder();
    const bvPos = bb.add(i16([0, 32767, -32767, 16384, 0, 0, -16384, 0, 0])), bvPosRaw = bb.add(i16([2, -3, 4, 5, 6, 7, 8, 9, 10]));
    const bvNorm = bb.add(i8([0, 127, 0, 127, 0, 0, 0, 0, -127])), bvUv = bb.add(u16([0, 65535, 32768, 0, 65535, 32768]));
    const bvTan = bb.add(i16([32767, 0, 0, 32767, 0, 32767, 0, -32767, 0, 0, 32767, 32767]));
    const glb = buildGlb({
      asset: { version: "2.0" }, extensionsUsed: ["KHR_mesh_quantization"], bufferViews: bb.views,
      accessors: [
        { bufferView: bvPos, componentType: 5122, count: 3, type: "VEC3", normalized: true }, { bufferView: bvNorm, componentType: 5120, count: 3, type: "VEC3", normalized: true },
        { bufferView: bvUv, componentType: 5123, count: 3, type: "VEC2", normalized: true }, { bufferView: bvTan, componentType: 5122, count: 3, type: "VEC4", normalized: true },
        { bufferView: bvPosRaw, componentType: 5122, count: 3, type: "VEC3", normalized: false },
      ],
      meshes: [{ name: "q_norm", primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, TANGENT: 3 } }] }, { name: "q_raw", primitives: [{ attributes: { POSITION: 4 } }] }],
    }, bb.finish());

    const scene = parseGlbScene(glb), s0 = must(scene.submeshes[0], "q_norm"), s1 = must(scene.submeshes[1], "q_raw");
    expect(s0.positions[1]).toBeCloseTo(1, 4); expect(s0.positions[2]).toBeCloseTo(-1, 4);
    expect(s0.normals[1]).toBeCloseTo(1, 4); expect(s0.uvsColors[1]).toBeCloseTo(1, 4); expect(s0.tangents?.[7]).toBeCloseTo(-1, 4);
    expect([s1.positions[0], s1.positions[1]]).toEqual([2, -3]);
    expect(() => parseGlb(glb)).toThrow(/FLOAT \(5126\)/);

    const staticMb = buildMegaBuf([{ name: "st", positions: s0.positions, normals: s0.normals, uvsColors: s0.uvsColors, indices: s0.indices }]);
    expect(staticMb.manifest.sections.tangents).toBeUndefined();
    expect(() => buildMegaBuf([{ name: "badSkin", positions: s0.positions, normals: s0.normals, uvsColors: s0.uvsColors, indices: s0.indices, joints: new Uint32Array([0, 0, 0]) }])).toThrow(/both "joints" and "weights"/);
    expect(() => buildMegaBuf([{ name: "a", positions: s0.positions, normals: s0.normals, uvsColors: s0.uvsColors, indices: s0.indices }, { name: "b", positions: s0.positions, normals: s0.normals, uvsColors: s0.uvsColors, indices: new Uint32Array([0, 1, 5]) }])).toThrow(/local bounds/);
    const skinnedMb = buildMegaBuf([{
      name: "sk", positions: s0.positions, normals: s0.normals, uvsColors: s0.uvsColors, indices: s0.indices,
      tangents: must(s0.tangents, "tangents"), joints: new Uint32Array([0x00000100, 1, 2]), weights: new Float32Array([0.5, 0.5, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    }]);
    const rt = parseMegaBufManifest(JSON.parse(JSON.stringify(skinnedMb.manifest)));
    validateMegaBuf(rt, skinnedMb.buffer);
    const jSec = must(rt.sections.joints, "joints"), wSec = must(rt.sections.weights, "weights");
    expect(jSec.byteOffset % 16).toBe(0);
    expect(() => validateMegaBuf({ ...rt, sections: { ...rt.sections, joints: { ...jSec, byteOffset: jSec.byteOffset + 4 } } }, skinnedMb.buffer)).toThrow(/16-byte aligned/);
    expect(() => validateMegaBuf({ ...rt, sections: { ...rt.sections, weights: { ...wSec, byteOffset: rt.sections.positions.byteOffset } } }, skinnedMb.buffer)).toThrow(/overlap/);
    expect(() => validateMegaBuf({ ...rt, sections: { ...rt.sections, joints: { ...jSec, stride: 8 } } }, skinnedMb.buffer)).toThrow(/stride/);
  });
});
