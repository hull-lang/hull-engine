// Fixed-capacity, zero-allocation ring buffer for `(tick, bytes)` state snapshots.
// Provides O(1) lookup by tick, direct WebAssembly.Memory save/restore, pruning, and clear.

const EMPTY_TICK = -1;

export class SnapshotRing {
  readonly capacity: number;
  readonly snapshotBytes: number;

  private readonly mask: number;
  private readonly isPowerOfTwo: boolean;
  private readonly pool: Uint8Array;
  private readonly ticks: Int32Array;
  private readonly slotViews: readonly Uint8Array[];
  private liveCount = 0;

  // Cached view over the last WebAssembly.Memory buffer to avoid per-tick wrapper allocs.
  private cachedBuf: ArrayBuffer | null = null;
  private cachedMemView: Uint8Array | null = null;

  constructor(capacity: number, snapshotBytes: number) {
    if (!Number.isInteger(capacity) || capacity < 1) {
      throw new RangeError(`SnapshotRing capacity must be a positive integer, got ${capacity}`);
    }
    if (!Number.isInteger(snapshotBytes) || snapshotBytes < 1) {
      throw new RangeError(
        `SnapshotRing snapshotBytes must be a positive integer, got ${snapshotBytes}`,
      );
    }

    this.capacity = capacity;
    this.snapshotBytes = snapshotBytes;
    this.isPowerOfTwo = (capacity & (capacity - 1)) === 0;
    this.mask = capacity - 1;

    this.pool = new Uint8Array(capacity * snapshotBytes);
    this.ticks = new Int32Array(capacity);
    this.ticks.fill(EMPTY_TICK);

    const views: Uint8Array[] = [];
    for (let i = 0; i < capacity; i++) {
      const start = i * snapshotBytes;
      views.push(this.pool.subarray(start, start + snapshotBytes));
    }
    this.slotViews = views;
  }

  private slotOf(tick: number): number {
    if (this.isPowerOfTwo) {
      return tick & this.mask;
    }
    const rem = tick % this.capacity;
    return rem < 0 ? rem + this.capacity : rem;
  }

  private viewForMemory(memory: WebAssembly.Memory): Uint8Array {
    const buf = memory.buffer;
    if (this.cachedBuf !== buf || this.cachedMemView === null) {
      this.cachedBuf = buf;
      this.cachedMemView = new Uint8Array(buf);
    }
    return this.cachedMemView;
  }

  /** Number of currently occupied snapshot slots. */
  get size(): number {
    return this.liveCount;
  }

  /** O(1) check whether a snapshot for `tick` is currently stored. */
  has(tick: number): boolean {
    if (tick < 0) return false;
    return this.ticks[this.slotOf(tick)] === tick;
  }

  /**
   * O(1) zero-allocation lookup returning the preallocated slice for `tick`,
   * or `null` if `tick` is absent or has been evicted/pruned.
   */
  getView(tick: number): Uint8Array | null {
    if (tick < 0) return null;
    const slot = this.slotOf(tick);
    if (this.ticks[slot] !== tick) return null;
    return this.slotViews[slot] ?? null;
  }

  /**
   * Stores `snapshotBytes` copied from `src` starting at `srcOffset` under `tick`.
   * Zero allocations on the hot path.
   */
  save(tick: number, src: Uint8Array, srcOffset = 0): void {
    if (tick < 0) {
      throw new RangeError(`SnapshotRing tick must be non-negative, got ${tick}`);
    }
    const len = this.snapshotBytes;
    if (srcOffset < 0 || srcOffset + len > src.byteLength) {
      throw new RangeError(
        `SnapshotRing.save out of bounds: offset=${srcOffset}, len=${len}, src=${src.byteLength}`,
      );
    }
    const slot = this.slotOf(tick);
    const dstStart = slot * len;
    if (srcOffset === 0 && src.byteLength === len) {
      this.pool.set(src, dstStart);
    } else {
      for (let i = 0; i < len; i++) {
        this.pool[dstStart + i] = src[srcOffset + i] ?? 0;
      }
    }
    if (this.ticks[slot] === EMPTY_TICK) {
      this.liveCount += 1;
    }
    this.ticks[slot] = tick;
  }

  /**
   * Stores `snapshotBytes` directly from a `WebAssembly.Memory` starting at `byteOffset`.
   * Zero allocations after the first call (re-binds automatically if memory grows).
   */
  saveFromMemory(tick: number, memory: WebAssembly.Memory, byteOffset = 0): void {
    if (tick < 0) {
      throw new RangeError(`SnapshotRing tick must be non-negative, got ${tick}`);
    }
    const mem = this.viewForMemory(memory);
    const len = this.snapshotBytes;
    if (byteOffset < 0 || byteOffset + len > mem.byteLength) {
      throw new RangeError(
        `SnapshotRing.saveFromMemory out of bounds: offset=${byteOffset}, len=${len}, mem=${mem.byteLength}`,
      );
    }
    const slot = this.slotOf(tick);
    const dst = this.slotViews[slot];
    if (!dst) return;
    dst.set(mem.subarray(byteOffset, byteOffset + len));
    if (this.ticks[slot] === EMPTY_TICK) {
      this.liveCount += 1;
    }
    this.ticks[slot] = tick;
  }

  /**
   * O(1) lookup and copy of `tick`'s bytes into `dst` at `dstOffset`.
   * Returns `false` if `tick` is not present.
   */
  restore(tick: number, dst: Uint8Array, dstOffset = 0): boolean {
    const view = this.getView(tick);
    if (view === null) return false;
    if (dstOffset < 0 || dstOffset + this.snapshotBytes > dst.byteLength) {
      throw new RangeError(
        `SnapshotRing.restore out of bounds: offset=${dstOffset}, len=${this.snapshotBytes}, dst=${dst.byteLength}`,
      );
    }
    dst.set(view, dstOffset);
    return true;
  }

  /**
   * O(1) lookup and restore of `tick`'s bytes directly into `memory` at `byteOffset`.
   * Returns `false` if `tick` is not present.
   */
  restoreToMemory(tick: number, memory: WebAssembly.Memory, byteOffset = 0): boolean {
    const view = this.getView(tick);
    if (view === null) return false;
    const mem = this.viewForMemory(memory);
    if (byteOffset < 0 || byteOffset + this.snapshotBytes > mem.byteLength) {
      throw new RangeError(
        `SnapshotRing.restoreToMemory out of bounds: offset=${byteOffset}, len=${this.snapshotBytes}, mem=${mem.byteLength}`,
      );
    }
    mem.set(view, byteOffset);
    return true;
  }

  /**
   * Drops all stored snapshots with `tick < minTick`. Returns the number pruned.
   */
  pruneBefore(minTick: number): number {
    let pruned = 0;
    for (let i = 0; i < this.capacity; i++) {
      const t = this.ticks[i] ?? EMPTY_TICK;
      if (t !== EMPTY_TICK && t < minTick) {
        this.ticks[i] = EMPTY_TICK;
        pruned += 1;
      }
    }
    this.liveCount = Math.max(0, this.liveCount - pruned);
    return pruned;
  }

  /** Removes all snapshots without releasing the backing pool. */
  clear(): void {
    this.ticks.fill(EMPTY_TICK);
    this.liveCount = 0;
  }
}
