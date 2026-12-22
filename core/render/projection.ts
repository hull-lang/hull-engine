// Domain-neutral 2D screen-space AABB projection and G-buffer frame export.
// Uses caller-supplied composite entity IDs and the actual rendered camera pose.

export interface ProjectedEntityBox {
  readonly id: string;
  readonly slot: number;
  readonly kind: string;
  readonly meta?: Readonly<Record<string, number | string | boolean>>;
  readonly worldPos: readonly [number, number, number];
  readonly bboxPx: readonly [number, number, number, number];
  readonly bboxNorm: readonly [number, number, number, number];
  readonly depth: number;
}

export interface GbufferEntityInput {
  readonly id: string;
  readonly slot: number;
  readonly kind: string;
  readonly meta?: Readonly<Record<string, number | string | boolean>>;
  readonly center: readonly [number, number, number];
  readonly halfExtents: readonly [number, number, number];
  readonly worldPos?: readonly [number, number, number];
}

export interface GbufferCameraPose {
  readonly pos: readonly [number, number, number];
  readonly target: readonly [number, number, number];
  readonly fov: number;
  readonly viewProj: Float32Array | readonly number[];
}

export interface GbufferFrameExport {
  readonly version: 2;
  readonly tick: number;
  readonly simTime: number;
  readonly width: number;
  readonly height: number;
  readonly camera: {
    readonly pos: readonly [number, number, number];
    readonly target: readonly [number, number, number];
    readonly fov: number;
    readonly viewProj: readonly number[];
  };
  readonly entities: readonly ProjectedEntityBox[];
}

export interface ProjectedAabbResult {
  readonly bboxPx: readonly [number, number, number, number];
  readonly bboxNorm: readonly [number, number, number, number];
  readonly depth: number;
}

export interface ExportGbufferFrameOptions {
  readonly tick: number;
  readonly simTime: number;
  readonly width: number;
  readonly height: number;
  readonly camera: GbufferCameraPose;
  readonly entities: readonly GbufferEntityInput[];
}

/** Projects a world-space AABB through `vp` into viewport pixel and normalized `[0, 1]` boxes. */
export function projectAabb(
  vp: Float32Array | readonly number[],
  cx: number,
  cy: number,
  cz: number,
  hx: number,
  hy: number,
  hz: number,
  width: number,
  height: number,
): ProjectedAabbResult | null {
  if (width <= 0 || height <= 0) return null;

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let visible = false;

  const m0 = vp[0] ?? 0, m1 = vp[1] ?? 0, m2 = vp[2] ?? 0, m3 = vp[3] ?? 0;
  const m4 = vp[4] ?? 0, m5 = vp[5] ?? 0, m6 = vp[6] ?? 0, m7 = vp[7] ?? 0;
  const m8 = vp[8] ?? 0, m9 = vp[9] ?? 0, m10 = vp[10] ?? 0, m11 = vp[11] ?? 0;
  const m12 = vp[12] ?? 0, m13 = vp[13] ?? 0, m14 = vp[14] ?? 0, m15 = vp[15] ?? 0;

  for (let i = 0; i < 8; i++) {
    const x = cx + ((i & 1) === 0 ? -hx : hx);
    const y = cy + ((i & 2) === 0 ? -hy : hy);
    const z = cz + ((i & 4) === 0 ? -hz : hz);
    const w = m3 * x + m7 * y + m11 * z + m15;
    if (w <= 0.1) continue;
    const invW = 1 / w;
    const ndcX = (m0 * x + m4 * y + m8 * z + m12) * invW;
    const ndcY = (m1 * x + m5 * y + m9 * z + m13) * invW;
    const ndcZ = (m2 * x + m6 * y + m10 * z + m14) * invW;
    const sx = (ndcX * 0.5 + 0.5) * width;
    const sy = (0.5 - ndcY * 0.5) * height;
    if (sx < minX) minX = sx;
    if (sy < minY) minY = sy;
    if (sx > maxX) maxX = sx;
    if (sy > maxY) maxY = sy;
    if (ndcZ < minZ) minZ = ndcZ;
    visible = true;
  }

  if (!visible || maxX < 0 || maxY < 0 || minX > width || minY > height) return null;
  const x0 = Math.max(0, Math.min(width, minX));
  const y0 = Math.max(0, Math.min(height, minY));
  const x1 = Math.max(0, Math.min(width, maxX));
  const y1 = Math.max(0, Math.min(height, maxY));
  if (x1 - x0 < 1 || y1 - y0 < 1) return null;
  return {
    bboxPx: [Math.round(x0), Math.round(y0), Math.round(x1), Math.round(y1)],
    bboxNorm: [x0 / width, y0 / height, x1 / width, y1 / height],
    depth: Math.max(0, Math.min(1, minZ)),
  };
}

/** Projects caller-supplied entities against the exact rendered camera pose. */
export function exportGbufferFrame(opts: ExportGbufferFrameOptions): GbufferFrameExport {
  const { tick, simTime, width, height, camera, entities } = opts;
  const projected: ProjectedEntityBox[] = [];

  for (let i = 0; i < entities.length; i++) {
    const e = entities[i];
    if (!e) continue;
    const box = projectAabb(
      camera.viewProj,
      e.center[0],
      e.center[1],
      e.center[2],
      e.halfExtents[0],
      e.halfExtents[1],
      e.halfExtents[2],
      width,
      height,
    );
    if (!box) continue;
    projected.push({
      id: e.id,
      slot: e.slot,
      kind: e.kind,
      ...(e.meta !== undefined ? { meta: e.meta } : {}),
      worldPos: e.worldPos ?? e.center,
      ...box,
    });
  }

  return {
    version: 2,
    tick: tick >>> 0,
    simTime,
    width,
    height,
    camera: {
      pos: [camera.pos[0], camera.pos[1], camera.pos[2]],
      target: [camera.target[0], camera.target[1], camera.target[2]],
      fov: camera.fov,
      viewProj: Array.from(camera.viewProj),
    },
    entities: projected,
  };
}
