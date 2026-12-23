// Zero-allocation hydration writing `LevelDef` directly into live Hull SoA slab tables
// (`Transforms`, `Colliders`, and optional `SurfaceMaterials`). Fails fast atomically on
// overflow or non-f32-representable values, and resets stale tail slots when clearing so
// `hull_slab_hash()` is bit-identical regardless of prior level load history.

import type {
  HydratedLevelSummary,
  HydrateLevelOptions,
  LevelDef,
  LevelSlabTables,
  SlabCollidersLike,
  SlabSurfaceMaterialsLike,
  SlabTransformsLike,
} from "./types.ts";

function isF32Finite(v: number): boolean {
  return Number.isFinite(v) && Number.isFinite(Math.fround(v));
}

function clearTransformRange(tf: SlabTransformsLike, start: number, end: number): void {
  for (let i = start; i < end; i++) {
    tf.pos_x[i] = 0; tf.pos_y[i] = 0; tf.pos_z[i] = 0;
    tf.yaw[i] = 0; tf.pitch[i] = 0; tf.roll[i] = 0;
    tf.scale[i] = 1.0;
    tf.prev_pos_x[i] = 0; tf.prev_pos_y[i] = 0; tf.prev_pos_z[i] = 0;
    tf.prev_yaw[i] = 0; tf.prev_pitch[i] = 0; tf.prev_roll[i] = 0;
    tf.flags[i] = 0;
  }
}

function clearColliderRange(col: SlabCollidersLike, start: number, end: number): void {
  for (let i = start; i < end; i++) {
    col.pos_x[i] = 0; col.pos_y[i] = 0; col.pos_z[i] = 0;
    col.half_x[i] = 0; col.half_y[i] = 0; col.half_z[i] = 0;
    col.yaw[i] = 0; col.radius[i] = 0;
    col.layer[i] = 0; col.mask[i] = 0; col.prop_flags[i] = 0;
    col.owner_idx[i] = -1;
  }
}

/** Matches `core_init_surface_materials()` defaults in `core/surface.hull`. */
function resetSurfaceMaterials(surf: SlabSurfaceMaterialsLike, surfCap: number): void {
  for (let i = 0; i < surfCap; i++) {
    surf.friction[i] = 1.0;
    surf.restitution[i] = 0.0;
    surf.drag[i] = 0.0;
    surf.flags[i] = 0;
    surf.color_u32[i] = 4286545791;
    surf.roughness[i] = 0.7;
    surf.metallic[i] = 0.0;
  }
  if (surfCap > 0) {
    surf.friction[0] = 0.0;
    surf.color_u32[0] = 0;
    surf.roughness[0] = 1.0;
  }
  if (surfCap > 1) {
    surf.flags[1] = 1;
    surf.color_u32[1] = 4292136912;
    surf.roughness[1] = 0.72;
    surf.metallic[1] = 0.04;
  }
}

/**
 * Hydrates a parsed `LevelDef` directly into `Transforms`, `Colliders`, and optional
 * `SurfaceMaterials` SoA buffers with zero hot-path allocations.
 * Validates all bounds and float32-representable values before mutating any slab column.
 *
 * When `clearExisting` is true (default), all unused tail rows `[needed, cap)` in
 * `Colliders` and `Transforms` and all slots `[0, cap)` in `SurfaceMaterials` are reset
 * to canonical `core/slab.hull` / `core/surface.hull` defaults so `hull_slab_hash()` is
 * bit-identical regardless of prior load history. Callers join collider `collidersStart + i`
 * to its surface material via `level.solids[i].materialId`.
 */
export function hydrateLevelToSlab(
  level: LevelDef,
  tables: LevelSlabTables,
  opts: HydrateLevelOptions = {},
): HydratedLevelSummary {
  const clearExisting = opts.clearExisting ?? true;
  const writeSolidTransforms = opts.writeSolidTransforms ?? true;
  const writeSpawnTransforms = opts.writeSpawnTransforms ?? true;
  const solidFlag = (opts.solidTransformFlag ?? 1) >>> 0;
  const spawnFlag = (opts.spawnTransformFlag ?? 2) >>> 0;
  const solidOwnerOffset = opts.solidOwnerOffset;

  const tf = tables.Transforms;
  const col = tables.Colliders;
  const surf = tables.SurfaceMaterials;

  const colCap = Math.min(col.cap, col.pos_x.length);
  const tfCap = Math.min(tf.cap, tf.pos_x.length);
  const collidersStart = clearExisting ? 0 : col.len;
  const transformsStart = clearExisting ? 0 : tf.len;
  if (
    !Number.isInteger(collidersStart) || collidersStart < 0 ||
    !Number.isInteger(transformsStart) || transformsStart < 0
  ) {
    throw new RangeError(`Invalid slab start length: Colliders.len=${col.len}, Transforms.len=${tf.len}`);
  }

  const solidTfCount = writeSolidTransforms ? level.solids.length : 0;
  const spawnTfCount = writeSpawnTransforms ? level.spawns.length : 0;
  const neededColliders = collidersStart + level.solids.length;
  const neededTransforms = transformsStart + solidTfCount + spawnTfCount;

  if (neededColliders > colCap) {
    throw new RangeError(`Colliders capacity exceeded: level requires ${neededColliders} slots, cap=${colCap}`);
  }
  if (neededTransforms > tfCap) {
    throw new RangeError(`Transforms capacity exceeded: level requires ${neededTransforms} slots, cap=${tfCap}`);
  }

  for (let i = 0; i < level.solids.length; i++) {
    const s = level.solids[i];
    if (!s) continue;
    const fhx = Math.fround(s.halfExtents[0]);
    const fhy = Math.fround(s.halfExtents[1]);
    const fhz = Math.fround(s.halfExtents[2]);
    const scaleMag = Math.hypot(s.halfExtents[0], s.halfExtents[1], s.halfExtents[2]);
    if (
      !isF32Finite(s.center[0]) || !isF32Finite(s.center[1]) || !isF32Finite(s.center[2]) ||
      !isF32Finite(s.halfExtents[0]) || !isF32Finite(s.halfExtents[1]) || !isF32Finite(s.halfExtents[2]) ||
      fhx < 0 || fhy < 0 || fhz < 0 || (fhx === 0 && fhy === 0 && fhz === 0) ||
      !isF32Finite(s.yaw) || !isF32Finite(scaleMag)
    ) {
      throw new RangeError(`Solid "${s.id}" contains non-f32-finite transform or degenerate/negative size`);
    }
  }
  for (let i = 0; i < level.spawns.length; i++) {
    const sp = level.spawns[i];
    if (!sp) continue;
    if (
      !isF32Finite(sp.position[0]) || !isF32Finite(sp.position[1]) || !isF32Finite(sp.position[2]) ||
      !isF32Finite(sp.yaw) || !isF32Finite(sp.scale) || Math.fround(sp.scale) <= 0
    ) {
      throw new RangeError(`Spawn "${sp.id}" contains invalid f32 transform or non-positive scale`);
    }
  }

  let surfCap = 0;
  if (surf !== undefined) {
    surfCap = Math.min(
      surf.cap, surf.friction.length, surf.restitution.length, surf.drag.length,
      surf.flags.length, surf.color_u32.length, surf.roughness.length, surf.metallic.length,
    );
    for (let i = 0; i < level.surfaces.length; i++) {
      const m = level.surfaces[i];
      if (!m || !Number.isInteger(m.id) || m.id < 0 || m.id >= surfCap) {
        throw new RangeError(`SurfaceMaterials capacity exceeded: surface id=${m?.id} out of [0, ${surfCap - 1}]`);
      }
      if (
        !isF32Finite(m.friction) || !isF32Finite(m.restitution) || !isF32Finite(m.drag) ||
        !isF32Finite(m.roughness) || !isF32Finite(m.metallic) ||
        m.friction < 0 || m.restitution < 0 || m.drag < 0 ||
        m.roughness < 0 || m.roughness > 1 || m.metallic < 0 || m.metallic > 1
      ) {
        throw new RangeError(`Surface id=${m.id} contains invalid physics or PBR parameter`);
      }
    }
    for (let i = 0; i < level.solids.length; i++) {
      const s = level.solids[i];
      if (!s || !Number.isInteger(s.materialId) || s.materialId < 0 || s.materialId >= surfCap) {
        throw new RangeError(`Solid materialId=${s?.materialId} exceeds SurfaceMaterials cap=${surfCap}`);
      }
    }
  }

  for (let i = 0; i < level.solids.length; i++) {
    const s = level.solids[i];
    if (!s) continue;
    const ci = collidersStart + i;
    const cx = s.center[0], cy = s.center[1], cz = s.center[2];
    const hx = s.halfExtents[0], hy = s.halfExtents[1], hz = s.halfExtents[2];
    col.pos_x[ci] = cx; col.pos_y[ci] = cy; col.pos_z[ci] = cz;
    col.half_x[ci] = hx; col.half_y[ci] = hy; col.half_z[ci] = hz;
    col.yaw[ci] = s.yaw;
    col.radius[ci] = 0.0;
    col.layer[ci] = s.layer >>> 0;
    col.mask[ci] = s.mask >>> 0;
    col.prop_flags[ci] = s.propFlags >>> 0;
    col.owner_idx[ci] = writeSolidTransforms
      ? (transformsStart + i)
      : (solidOwnerOffset !== undefined ? solidOwnerOffset + i : -1);

    if (writeSolidTransforms) {
      const ti = transformsStart + i;
      tf.pos_x[ti] = cx; tf.pos_y[ti] = cy; tf.pos_z[ti] = cz;
      tf.prev_pos_x[ti] = cx; tf.prev_pos_y[ti] = cy; tf.prev_pos_z[ti] = cz;
      tf.yaw[ti] = s.yaw; tf.prev_yaw[ti] = s.yaw;
      tf.pitch[ti] = 0; tf.prev_pitch[ti] = 0;
      tf.roll[ti] = 0; tf.prev_roll[ti] = 0;
      tf.scale[ti] = Math.hypot(hx, hy, hz);
      tf.flags[ti] = solidFlag;
    }
  }

  const spawnTransformStart = transformsStart + solidTfCount;
  if (writeSpawnTransforms) {
    for (let i = 0; i < level.spawns.length; i++) {
      const sp = level.spawns[i];
      if (!sp) continue;
      const ti = spawnTransformStart + i;
      const px = sp.position[0], py = sp.position[1], pz = sp.position[2];
      tf.pos_x[ti] = px; tf.pos_y[ti] = py; tf.pos_z[ti] = pz;
      tf.prev_pos_x[ti] = px; tf.prev_pos_y[ti] = py; tf.prev_pos_z[ti] = pz;
      tf.yaw[ti] = sp.yaw; tf.prev_yaw[ti] = sp.yaw;
      tf.pitch[ti] = 0; tf.prev_pitch[ti] = 0;
      tf.roll[ti] = 0; tf.prev_roll[ti] = 0;
      tf.scale[ti] = sp.scale;
      tf.flags[ti] = spawnFlag;
    }
  }

  if (clearExisting) {
    clearColliderRange(col, neededColliders, colCap);
    clearTransformRange(tf, neededTransforms, tfCap);
  }
  col.len = neededColliders;
  tf.len = neededTransforms;

  let surfacesWritten = 0;
  if (surf !== undefined) {
    if (clearExisting) resetSurfaceMaterials(surf, surfCap);
    let maxId = -1;
    for (let i = 0; i < level.surfaces.length; i++) {
      const m = level.surfaces[i];
      if (!m) continue;
      surf.friction[m.id] = m.friction;
      surf.restitution[m.id] = m.restitution;
      surf.drag[m.id] = m.drag;
      surf.flags[m.id] = m.flags >>> 0;
      surf.color_u32[m.id] = m.colorU32 >>> 0;
      surf.roughness[m.id] = m.roughness;
      surf.metallic[m.id] = m.metallic;
      if (m.id > maxId) maxId = m.id;
      surfacesWritten++;
    }
    if (clearExisting) {
      // Matches `core_init_surface_materials()` (`SurfaceMaterials.len = SurfaceMaterials.cap`).
      surf.len = surfCap;
    } else if (maxId + 1 > surf.len) {
      surf.len = maxId + 1;
    }
  }

  return {
    levelId: level.id,
    solidsWritten: level.solids.length,
    spawnsWritten: spawnTfCount,
    surfacesWritten,
    transformsStart,
    transformsCount: solidTfCount + spawnTfCount,
    collidersStart,
    collidersCount: level.solids.length,
    solidTransformStart: transformsStart,
    spawnTransformStart,
  };
}
