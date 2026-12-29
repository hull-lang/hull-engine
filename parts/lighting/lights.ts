// Dynamic SoA point & spot light bank (`gpu hull Lights[64]`) for `parts/lighting/lights.hull`.
// Zero per-frame heap allocations, transactional GPU buffer ownership, and 0/0/0 leaks.

import { GPU_TABLES as RAW_LIGHT_TABLES } from "./shadow.hull?render";

export type LightVec3 = readonly [number, number, number];

export interface PointLightDesc {
  readonly kind: "point";
  readonly position: LightVec3;
  readonly radius: number;
  readonly color: LightVec3;
  readonly intensity: number;
  readonly enabled?: boolean;
}

export interface SpotLightDesc {
  readonly kind: "spot";
  readonly position: LightVec3;
  readonly direction: LightVec3;
  readonly radius: number;
  readonly color: LightVec3;
  readonly intensity: number;
  readonly innerConeRad: number;
  readonly outerConeRad: number;
  readonly enabled?: boolean;
}

export type LightDesc = PointLightDesc | SpotLightDesc;

export interface LightBankOptions {
  readonly label?: string;
}

export interface LightBank {
  readonly buffer: GPUBuffer;
  readonly capacity: number;
  readonly lightCount: number;
  readonly disposed: boolean;
  setLights(lights: readonly LightDesc[]): void;
  clear(): void;
  dispose(): void;
}

const BUF_COPY_DST = 0x0008;
const BUF_STORAGE = 0x0080;

/** Creates a transactional GPU light bank matching `gpu hull Lights[N]` in `parts/lighting/lights.hull`. */
export function createLightBank(device: GPUDevice, opts: LightBankOptions = {}): LightBank {
  const tag = opts.label ?? "parts-lighting-lights";
  const tbl = RAW_LIGHT_TABLES.Lights;
  const capacity = tbl.capacity;
  const stagingBuf = new ArrayBuffer(tbl.byteLength);
  const stagingF32 = new Float32Array(stagingBuf);
  const headerU32 = new Uint32Array(stagingBuf, 0, 2);
  headerU32[0] = capacity >>> 0;
  headerU32[1] = 0;

  const colBase = tbl.columns.color_intensity.relOffset >>> 2;
  const dirBase = tbl.columns.dir_cone.relOffset >>> 2;
  const posBase = tbl.columns.pos_radius.relOffset >>> 2;
  const flgBase = tbl.columns.spot_flags.relOffset >>> 2;

  let buffer: GPUBuffer | null = null;
  try {
    buffer = device.createBuffer({ label: `${tag}-buf`, size: tbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    device.queue.writeBuffer(buffer, 0, stagingBuf, 0, tbl.byteLength);
  } catch (err) {
    try { buffer?.destroy(); } catch { /* rollback */ }
    throw err;
  }

  const ownedBuf = buffer;
  let lightCount = 0;
  let disposed = false;

  const clear = (): void => {
    if (disposed) return;
    stagingF32.fill(0, 2);
    headerU32[0] = capacity >>> 0;
    headerU32[1] = 0;
    lightCount = 0;
    device.queue.writeBuffer(ownedBuf, 0, stagingBuf, 0, tbl.byteLength);
  };

  const setLights = (lights: readonly LightDesc[]): void => {
    if (disposed) throw new Error("LightBank has been disposed");
    const count = Math.min(lights.length, capacity);
    stagingF32.fill(0, 2);
    headerU32[0] = capacity >>> 0;
    headerU32[1] = 0;
    for (let i = 0; i < count; i++) {
      const l = lights[i];
      if (!l) continue;
      const o = i * 4;
      const enabled = l.enabled !== false && l.radius > 0 && l.intensity > 0;
      stagingF32[colBase + o] = l.color[0];
      stagingF32[colBase + o + 1] = l.color[1];
      stagingF32[colBase + o + 2] = l.color[2];
      stagingF32[colBase + o + 3] = Math.max(0, l.intensity);

      stagingF32[posBase + o] = l.position[0];
      stagingF32[posBase + o + 1] = l.position[1];
      stagingF32[posBase + o + 2] = l.position[2];
      stagingF32[posBase + o + 3] = Math.max(0, l.radius);

      if (l.kind === "spot") {
        const dx = l.direction[0], dy = l.direction[1], dz = l.direction[2];
        const len = Math.hypot(dx, dy, dz) || 1;
        const outer = Math.max(0.001, Math.min(Math.PI * 0.5, l.outerConeRad));
        const inner = Math.max(0, Math.min(outer - 0.001, l.innerConeRad));
        stagingF32[dirBase + o] = dx / len;
        stagingF32[dirBase + o + 1] = dy / len;
        stagingF32[dirBase + o + 2] = dz / len;
        stagingF32[dirBase + o + 3] = Math.cos(outer);
        stagingF32[flgBase + o] = Math.cos(inner);
        stagingF32[flgBase + o + 1] = 1.0;
      } else {
        stagingF32[dirBase + o + 1] = -1.0;
        stagingF32[dirBase + o + 3] = -1.0;
        stagingF32[flgBase + o] = -1.0;
        stagingF32[flgBase + o + 1] = 0.0;
      }
      stagingF32[flgBase + o + 2] = enabled ? 1.0 : 0.0;
      stagingF32[flgBase + o + 3] = 2.0;
    }
    lightCount = count;
    device.queue.writeBuffer(ownedBuf, 0, stagingBuf, 0, tbl.byteLength);
  };

  return {
    buffer: ownedBuf,
    capacity,
    get lightCount() { return lightCount; },
    get disposed() { return disposed; },
    setLights,
    clear,
    dispose() {
      if (disposed) return;
      disposed = true;
      ownedBuf.destroy();
    },
  };
}
