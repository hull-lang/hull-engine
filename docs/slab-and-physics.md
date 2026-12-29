# Canonical Slab & 3D Physics

`core/slab.hull` defines the domain-neutral SoA world memory shared by every game, tool, and host. `core/physics.hull` builds deterministic 3D raycasts, sphere overlaps, and solid collision detection directly on top of that slab.

## `core/slab.hull` Tables

### Authoritative State

| Table | Cap | Columns | Role |
| :--- | :--- | :--- | :--- |
| **`Clock`** | `1` | `tick: u32`, `sim_dt`, `real_dt`, `sim_time: f32`, `rng_state: u32` | Deterministic simulation clock and PRNG state |
| **`Input`** | `32` | `axis_x`, `axis_y`, `look_x`, `look_y`, `aim_yaw`, `aim_pitch`, `trigger_l`, `trigger_r: f32`, `buttons: u32` | Up to 32 actors; supports 2D, isometric, FPS, TPS, and flight controls |
| **`Camera`** | `1` | `mode: u32`, `pos_{x,y,z}`, `target_{x,y,z}`, `up_{x,y,z}`, `yaw`, `pitch`, `roll`, `fov`, `ortho_height`, `zoom`, `near`, `far`, `shake`, `shake_decay: f32` | Universal 5-mode camera state (`0=perspective`, `1=ortho2d`, `2=isometric`, `3=first_person`, `4=third_person`) |
| **`Transforms`** | `2048` | `pos_{x,y,z}`, `yaw`, `pitch`, `roll`, `scale`, `prev_pos_{x,y,z}`, `prev_{yaw,pitch,roll}: f32`, `flags: u32` | Current and previous poses for render alpha interpolation and GPU frustum culling |
| **`Colliders`** | `2048` | `pos_{x,y,z}`, `half_{x,y,z}`, `yaw`, `radius: f32`, `layer`, `mask`, `prop_flags: u32`, `owner_idx: i32` | Oriented boxes (rotated by `yaw` around Y) and bounding spheres |
| **`Contacts`** | `512, ring` | `a_idx`, `b_idx: i32`, `p{x,y,z}`, `n{x,y,z}`, `penetration: f32`, `kind: u32` | Deterministic collision contact outputs (`kind`: `1=dyn-dyn`, `2=dyn-static`, `3=circle-bounds`) |

### `@ephemeral` Event Rings & Scratch

| Table | Cap | Columns | Role |
| :--- | :--- | :--- | :--- |
| **`SoundEvents`** | `64, ring` | `sfx_id: u32`, `x`, `y`, `z`, `gain`, `pitch: f32` | Spatial audio triggers drained by host after each tick |
| **`VfxSpawns`** | `1024, ring` | `vfx_id: u32`, `x`, `y`, `z`, `vx`, `vy`, `vz`, `scale: f32`, `color_u32: u32` | Particle/VFX spawn requests drained into `GpuParticlePool` |
| **`DebugDraws`** | `512, ring` | `kind: u32`, `a{x,y,z}`, `b{x,y,z}: f32`, `color_u32: u32` | World-space line segments uploaded to `DebugLinePass` |
| **`RayHit`** | `1` | `hit: u32`, `t`, `p{x,y,z}`, `n{x,y,z}: f32`, `collider_idx`, `owner_idx: i32` | Zero-alloc result record written by `raycast_collider_hit` and `overlap_sphere` |

### Core Slab Functions

All table capacities above are compile-time defaults overridable per workspace via `.config.hull` `capacities { ... }` in Hull `0.7.0+` (keep `ring` tables power-of-2). Every loop and bounds check in `core/` uses `Table.cap`.

- `core_reset_slab(seed: u32, dt: f32)` — Zeros all tables cleanly, seeds `Clock.rng_state[0]` via `hash_u32`, and initializes `Camera[0]` defaults. Call inside every game's reset action so `--reset-leak-check` passes with zero stale bytes.
- `core_snapshot_transforms()` — Copies `pos_*`/`yaw`/`pitch`/`roll` into `prev_*` before integrating a tick so the renderer can interpolate using `FixedStepAccumulator.getAlpha()`.
- `core_clear_frame_events()` — Resets `Contacts.len`, `SoundEvents.len`, `VfxSpawns.len`, and `DebugDraws.len` to `0` at the start of a tick.
- `core_next_u32() -> u32` / `core_rand_f32() -> f32` — Deterministic per-slab PRNG backed by `Clock.rng_state[0]`.

## `core/surface.hull` Material Table

Opt-in domain-neutral surface material lookup table (`SurfaceMaterials[256]` by default; override via `.config.hull` `capacities { SurfaceMaterials: N }`):

- **Columns:** `friction`, `restitution`, `drag`, `roughness`, `metallic: f32`, `flags`, `color_u32: u32`.
- **Flags:** bit `0` (`u32(1)`) = `SOLID` (`@shared fn surface_is_solid(flags: u32) -> bool`); bits `1..31` are game-defined. Keep genre-specific material columns in game or `parts/` sidecar tables indexed by the same material ID.
- **Helpers:** `core_init_surface_materials()` initializes neutral defaults (slot `0` = open medium/air, slot `1` = default solid when `SurfaceMaterials.cap > 1`); `core_set_surface_material(...) -> bool` bounds-checks `id < SurfaceMaterials.cap` and returns `false` on out-of-range IDs without wrapping.

## `core/spatial.hull` Uniform Spatial Hash Grid

Rollback-safe $O(1)$ deterministic SoA 2D/3D uniform spatial hash grid backed by fixed linear Wasm memory (zero allocations, zero stale bytes after reset):

- **Tables:** `SpatialGridCfg[1]` (`cell_size`, `inv_cell_size`, `is_3d`, `entry_count`, `max_radius`), `SpatialBuckets[1024]` (`head`), `SpatialEntries[2048]` (`entity_id`, `px`, `py`, `pz`, `radius`, `next`), and `@ephemeral SpatialHits[256, ring]` (`entity_id`, `dist_sq`). All table capacities are overridable via `.config.hull` `capacities`.
- **Functions:** `spatial_init(cell_size, is_3d)` (`is_3d = 0` hashes XZ; `is_3d = 1` hashes XYZ), `spatial_clear()`, `spatial_insert(entity_id, x, y, z, radius) -> bool`, `spatial_query_radius(qx, qy, qz, radius) -> i32` (deduplicates hash-colliding cells and writes exact distance-checked hits into `SpatialHits`).

## `core/physics.hull` Primitives

### Layer & Flag Conventions

- `Colliders.prop_flags` bit `0` (`u32(1)`) marks a collider as **SOLID** for `resolve_solid_collisions()`, `clearance_at()`, and `emit_circle_bounds_contacts()`. Bits `1..31` are game-defined.
- `Colliders.layer` bit `0` (`u32(1)`) identifies **dynamic** bodies; bit `1` (`u32(2)`) identifies **static** obstacles.
- All dynamic-static and dynamic-dynamic pairs check symmetric layer/mask filtering:
  `(layer_i & mask_j) != 0 and (layer_j & mask_i) != 0`.

### Spatial Queries

```hull
// Swept segment vs rotated OBB (yaw around Y).
// Writes closest hit (including true 3D nx, ny, nz for top/bottom/side faces) to RayHit[0].
// Returns winning collider index or -1.
let idx = raycast_collider_hit(ox, oy, oz, dx, dy, dz, max_t, mask, ignore_collider)

// 3D sphere overlap against layer-masked Colliders.
// Writes nearest collider to RayHit[0] with zeroed normals; returns total overlap count.
let count = overlap_sphere(cx, cy, cz, r, mask, ignore_collider)

// Minimum horizontal clearance from (x, y, z, r) to vertically overlapping SOLID static obstacles.
// Supports both rotated OBBs and spheres. Returns 1000000.0 if none overlap vertically.
let clear = clearance_at(x, y, z, r)
```

### Solid Collision Phase

```hull
// Tests dynamic SOLID bodies (layer 1) against:
//   - static SOLID obstacles (layer 2): 3D sphere vs rotated OBB (when half_x/y/z set) or 3D sphere vs sphere
//   - dynamic SOLID bodies (layer 1): Y-gated 3D sphere/capsule collisions
// Appends contacts into Contacts[Contacts.cap, ring] (kind=1 dyn-dyn, kind=2 dyn-static).
// Returns total contacts detected (values > Contacts.cap signal ring saturation).
let detected = resolve_solid_collisions()
```

**Shape dispatch for static obstacles:** A static collider is treated as a rotated OBB when `(half_x > 0 and half_z > 0)` or `((half_x > 0 or half_y > 0 or half_z > 0) and radius <= 0)`; otherwise it collides as a 3D sphere using `radius`.

### Opt-In Circular Bounds

Games with circular arenas can opt into boundary helpers without baking arena rules into `resolve_solid_collisions()`:

```hull
let boundary_contacts = emit_circle_bounds_contacts(cx, cz, arena_radius) // kind = 3
let wall_clearance = clearance_to_circle(x, z, r, cx, cz, arena_radius)
```

### Event & Math Helpers

- `push_contact(a_idx, b_idx, px, py, pz, nx, ny, nz, penetration, kind) -> bool`
- `push_sound(sfx_id, x, y, z, gain, pitch)`
- `push_vfx(vfx_id, x, y, z, vx, vy, vz, scale, color_u32)`
- `push_debug_draw(kind, ax, ay, az, bx, by, bz, color_u32)`
- `wrap_angle(a: f32) -> f32` — $O(1)$ loop-free angle wrap into $[-\pi, \pi]$.

## Minimal Game Integration

```hull
use "@hull-lang/engine/core/slab.hull"
use "@hull-lang/engine/core/physics.hull"

@budget(hull_kb: 512, tables: 12)

action reset_world(seed: u32, dt: f32) {
  core_reset_slab(seed, dt)
  // Spawn dynamic actor + static rotated OBB wall into Transforms and Colliders...
}

action step_tick() {
  core_snapshot_transforms()
  core_clear_frame_events()
  let _contacts = resolve_solid_collisions()
  // Read Contacts[0..Contacts.len] and resolve impulses in game logic
  Clock.tick[0] = Clock.tick[0] + u32(1)
  Clock.sim_time[0] = Clock.sim_time[0] + Clock.sim_dt[0]
}
```
