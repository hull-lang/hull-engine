// Preallocated GPU `BoneMats` storage buffer + zero-alloc SoA staging uploader
// matching `core/mesh/skin.hull` (`gpu hull BoneMats[N]`) with transactional cleanup.

const BUF_COPY_SRC = 0x0004;
const BUF_COPY_DST = 0x0008;
const BUF_STORAGE = 0x0080;
const ALIGN_16 = (n: number): number => (n + 15) & ~15;

export interface BoneMatsColumnLike {
  readonly relOffset: number;
  readonly bytes: number;
}

export interface BoneMatsLayout {
  readonly capacity: number;
  readonly byteLength: number;
  readonly columns: {
    readonly c0: BoneMatsColumnLike;
    readonly c1: BoneMatsColumnLike;
    readonly c2: BoneMatsColumnLike;
    readonly c3: BoneMatsColumnLike;
  };
}

export interface BoneMatrixUploadOptions {
  readonly layout?: BoneMatsLayout;
  readonly allowReadback?: boolean;
  readonly label?: string;
}

export interface BoneMatrixUpload {
  readonly buffer: GPUBuffer;
  readonly layout: BoneMatsLayout;
  readonly maxBones: number;
  readonly staging: Float32Array;
  readonly disposed: boolean;
  writeIdentity(count?: number): void;
  upload(boneCount?: number): void;
  dispose(): void;
}

/** Computes the exact Hull 0.8.0 `BoneMatsSlab` GPU byte layout for any bone capacity. */
export function computeBoneMatsLayout(maxBones = 256): BoneMatsLayout {
  if (!Number.isInteger(maxBones) || maxBones < 1 || maxBones > 65536) {
    throw new RangeError(`maxBones must be an integer in [1, 65536], got ${maxBones}`);
  }
  const colBytes = maxBones * 16;
  const c0Off = ALIGN_16(Math.max(8 + maxBones * 4, 16));
  const c1Off = c0Off + colBytes;
  const c2Off = c1Off + colBytes;
  const c3Off = c2Off + colBytes;
  const byteLength = ALIGN_16(c3Off + colBytes + 4);
  return {
    capacity: maxBones,
    byteLength,
    columns: {
      c0: { relOffset: c0Off, bytes: colBytes },
      c1: { relOffset: c1Off, bytes: colBytes },
      c2: { relOffset: c2Off, bytes: colBytes },
      c3: { relOffset: c3Off, bytes: colBytes },
    },
  };
}

/** Creates a preallocated GPU `BoneMats` storage buffer + zero-alloc SoA staging view. */
export function createBoneMatrixUpload(
  device: GPUDevice,
  maxBones = 256,
  opts: BoneMatrixUploadOptions = {},
): BoneMatrixUpload {
  const layout = opts.layout ?? computeBoneMatsLayout(maxBones);
  if (layout.capacity < 1 || layout.byteLength < 16 || layout.byteLength % 4 !== 0) {
    throw new RangeError(`Invalid BoneMats layout (capacity=${layout.capacity}, byteLength=${layout.byteLength})`);
  }
  const label = opts.label ?? "hull-bone-mats";
  const stagingBuf = new ArrayBuffer(layout.byteLength);
  const staging = new Float32Array(stagingBuf);
  const headerU32 = new Uint32Array(stagingBuf, 0, 2);
  headerU32[0] = layout.capacity >>> 0;
  headerU32[1] = 0;

  const c0Base = layout.columns.c0.relOffset >>> 2;
  const c1Base = layout.columns.c1.relOffset >>> 2;
  const c2Base = layout.columns.c2.relOffset >>> 2;
  const c3Base = layout.columns.c3.relOffset >>> 2;

  const writeIdentity = (count = layout.capacity): void => {
    const n = Math.max(0, Math.min(layout.capacity, count | 0));
    for (let j = 0; j < n; j++) {
      const jo = j * 4;
      staging[c0Base + jo] = 1; staging[c0Base + jo + 1] = 0; staging[c0Base + jo + 2] = 0; staging[c0Base + jo + 3] = 0;
      staging[c1Base + jo] = 0; staging[c1Base + jo + 1] = 1; staging[c1Base + jo + 2] = 0; staging[c1Base + jo + 3] = 0;
      staging[c2Base + jo] = 0; staging[c2Base + jo + 1] = 0; staging[c2Base + jo + 2] = 1; staging[c2Base + jo + 3] = 0;
      staging[c3Base + jo] = 0; staging[c3Base + jo + 1] = 0; staging[c3Base + jo + 2] = 0; staging[c3Base + jo + 3] = 1;
    }
  };
  writeIdentity(layout.capacity);

  let buffer: GPUBuffer | null = null;
  try {
    buffer = device.createBuffer({
      label,
      size: layout.byteLength,
      usage: BUF_STORAGE | BUF_COPY_DST | (opts.allowReadback === true ? BUF_COPY_SRC : 0),
    });
    device.queue.writeBuffer(buffer, 0, stagingBuf, 0, layout.byteLength);
  } catch (err) {
    try { buffer?.destroy(); } catch { /* rollback */ }
    throw err;
  }

  const ownedBuf = buffer;
  let disposed = false;

  const upload = (boneCount = layout.capacity): void => {
    if (disposed) return;
    const n = Math.max(0, Math.min(layout.capacity, boneCount | 0));
    if (n === 0) return;
    if (n === layout.capacity) {
      device.queue.writeBuffer(ownedBuf, 0, stagingBuf, 0, layout.byteLength);
      return;
    }
    const sliceBytes = n * 16;
    device.queue.writeBuffer(ownedBuf, layout.columns.c0.relOffset, stagingBuf, layout.columns.c0.relOffset, sliceBytes);
    device.queue.writeBuffer(ownedBuf, layout.columns.c1.relOffset, stagingBuf, layout.columns.c1.relOffset, sliceBytes);
    device.queue.writeBuffer(ownedBuf, layout.columns.c2.relOffset, stagingBuf, layout.columns.c2.relOffset, sliceBytes);
    device.queue.writeBuffer(ownedBuf, layout.columns.c3.relOffset, stagingBuf, layout.columns.c3.relOffset, sliceBytes);
  };

  return {
    get buffer() { return ownedBuf; },
    layout,
    maxBones: layout.capacity,
    staging,
    get disposed() { return disposed; },
    writeIdentity,
    upload,
    dispose() {
      if (disposed) return;
      disposed = true;
      ownedBuf.destroy();
    },
  };
}
