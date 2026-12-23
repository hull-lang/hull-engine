// Domain-neutral data-driven level schema and SoA slab table contracts for @hull-lang/engine.
// Zero genre-specific entity assumptions; compatible with 2D, 2.5D, and 3D worlds.

export type Vec2 = readonly [number, number];
export type Vec3 = readonly [number, number, number];
export type LevelPropertyValue = string | number | boolean;
export type LevelCoordinateSpace = "2d" | "2.5d" | "3d";
export type LevelLightKind = "directional" | "point" | "spot";

export interface LevelSolidBox {
  readonly id: string;
  readonly center: Vec3;
  readonly halfExtents: Vec3;
  readonly yaw: number;
  readonly materialId: number;
  readonly layer: number;
  readonly mask: number;
  readonly propFlags: number;
  readonly tags?: readonly string[];
}

export interface LevelEntitySpawn {
  readonly id: string;
  readonly kind: string;
  readonly position: Vec3;
  readonly yaw: number;
  readonly scale: number;
  readonly tags: readonly string[];
  readonly properties: Readonly<Record<string, LevelPropertyValue>>;
}

export interface LevelTrigger {
  readonly id: string;
  readonly kind: string;
  readonly center: Vec3;
  readonly halfExtents: Vec3;
  readonly yaw: number;
  readonly tags: readonly string[];
  readonly properties: Readonly<Record<string, LevelPropertyValue>>;
}

export interface LevelLight {
  readonly id: string;
  readonly kind: LevelLightKind;
  readonly position: Vec3;
  /** Light emission/travel direction (glTF KHR_lights_punctual convention; negate for shader toward-light L). */
  readonly direction: Vec3;
  readonly color: Vec3;
  readonly intensity: number;
  readonly range: number;
  readonly innerConeRad?: number;
  readonly outerConeRad?: number;
}

export interface LevelTileLayer {
  readonly id: string;
  readonly width: number;
  readonly height: number;
  readonly tileSize: number;
  readonly origin: Vec3;
  readonly cells: readonly number[];
}

export interface LevelSurfaceDef {
  readonly id: number;
  readonly name?: string;
  readonly friction: number;
  readonly restitution: number;
  readonly drag: number;
  readonly flags: number;
  readonly colorU32: number;
  readonly roughness: number;
  readonly metallic: number;
}

export interface LevelDef {
  readonly version: number;
  readonly id: string;
  readonly name: string;
  readonly coordinateSpace: LevelCoordinateSpace;
  readonly boundsMin: Vec3;
  readonly boundsMax: Vec3;
  readonly solids: readonly LevelSolidBox[];
  readonly spawns: readonly LevelEntitySpawn[];
  readonly triggers: readonly LevelTrigger[];
  readonly lights: readonly LevelLight[];
  readonly tileLayers: readonly LevelTileLayer[];
  readonly surfaces: readonly LevelSurfaceDef[];
  readonly metadata: Readonly<Record<string, LevelPropertyValue>>;
}

/** Structural contract matching `core/slab.hull` `Transforms` table view. */
export interface SlabTransformsLike {
  readonly cap: number;
  len: number;
  readonly pos_x: Float32Array;
  readonly pos_y: Float32Array;
  readonly pos_z: Float32Array;
  readonly yaw: Float32Array;
  readonly pitch: Float32Array;
  readonly roll: Float32Array;
  readonly scale: Float32Array;
  readonly prev_pos_x: Float32Array;
  readonly prev_pos_y: Float32Array;
  readonly prev_pos_z: Float32Array;
  readonly prev_yaw: Float32Array;
  readonly prev_pitch: Float32Array;
  readonly prev_roll: Float32Array;
  readonly flags: Uint32Array;
}

/** Structural contract matching `core/slab.hull` `Colliders` table view. */
export interface SlabCollidersLike {
  readonly cap: number;
  len: number;
  readonly pos_x: Float32Array;
  readonly pos_y: Float32Array;
  readonly pos_z: Float32Array;
  readonly half_x: Float32Array;
  readonly half_y: Float32Array;
  readonly half_z: Float32Array;
  readonly yaw: Float32Array;
  readonly radius: Float32Array;
  readonly layer: Uint32Array;
  readonly mask: Uint32Array;
  readonly prop_flags: Uint32Array;
  readonly owner_idx: Int32Array;
}

/** Structural contract matching `core/surface.hull` `SurfaceMaterials` table view. */
export interface SlabSurfaceMaterialsLike {
  readonly cap: number;
  len: number;
  readonly friction: Float32Array;
  readonly restitution: Float32Array;
  readonly drag: Float32Array;
  readonly flags: Uint32Array;
  readonly color_u32: Uint32Array;
  readonly roughness: Float32Array;
  readonly metallic: Float32Array;
}

export interface LevelSlabTables {
  readonly Transforms: SlabTransformsLike;
  readonly Colliders: SlabCollidersLike;
  readonly SurfaceMaterials?: SlabSurfaceMaterialsLike;
}

export interface HydrateLevelOptions {
  readonly clearExisting?: boolean;
  readonly writeSolidTransforms?: boolean;
  readonly writeSpawnTransforms?: boolean;
  readonly solidTransformFlag?: number;
  readonly spawnTransformFlag?: number;
  readonly solidOwnerOffset?: number;
}

export interface HydratedLevelSummary {
  readonly levelId: string;
  readonly solidsWritten: number;
  readonly spawnsWritten: number;
  readonly surfacesWritten: number;
  readonly transformsStart: number;
  readonly transformsCount: number;
  readonly collidersStart: number;
  readonly collidersCount: number;
  readonly solidTransformStart: number;
  readonly spawnTransformStart: number;
}
