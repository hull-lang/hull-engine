// Domain-neutral lazy Web Audio context host with deterministic shared noise buffer.
// Auto-initializes on user gesture via unlock(); silent no-op in headless Node/Bun/Dawn.

export interface CoreAudioContextOptions {
  readonly masterGain?: number;
  readonly noiseSeconds?: number;
  readonly noiseSeed?: number;
}

function getAudioContextCtor(): (new () => AudioContext) | null {
  if (typeof globalThis === "undefined") return null;
  if (typeof globalThis.AudioContext === "function") return globalThis.AudioContext;
  return null;
}

export class CoreAudioContext {
  private readonly ctor: (new () => AudioContext) | null;
  private readonly defaultGain: number;
  private readonly noiseSeconds: number;
  private readonly noiseSeed: number;
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private noiseBuf: AudioBuffer | null = null;
  private muted = false;
  private disposed = false;

  constructor(opts: CoreAudioContextOptions = {}) {
    this.ctor = getAudioContextCtor();
    this.defaultGain = opts.masterGain ?? 0.42;
    this.noiseSeconds = opts.noiseSeconds ?? 2;
    this.noiseSeed = (opts.noiseSeed ?? 0x51a7c3d1) >>> 0;
  }

  get unlocked(): boolean {
    return this.ctx !== null && this.ctx.state === "running";
  }

  get isMuted(): boolean {
    return this.muted;
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  private ensureCreated(): void {
    if (this.disposed || this.ctor === null || this.ctx !== null) return;
    try {
      const ac = new this.ctor();
      const master = ac.createGain();
      master.gain.value = this.muted ? 0 : this.defaultGain;
      master.connect(ac.destination);

      const sr = ac.sampleRate;
      const frames = Math.max(1, Math.round(sr * this.noiseSeconds));
      const buf = ac.createBuffer(1, frames, sr);
      const ch = buf.getChannelData(0);
      let seed = this.noiseSeed;
      for (let i = 0; i < ch.length; i++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        ch[i] = (seed / 0xffffffff) * 2 - 1;
      }

      this.ctx = ac;
      this.masterGain = master;
      this.noiseBuf = buf;
    } catch {
      this.ctx = null;
      this.masterGain = null;
      this.noiseBuf = null;
    }
  }

  /** Creates/resumes the underlying AudioContext on a user gesture. */
  unlock(): void {
    if (this.disposed || this.ctor === null) return;
    this.ensureCreated();
    if (this.ctx && this.ctx.state === "suspended") {
      void this.ctx.resume().catch(() => {});
    }
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(
        this.muted ? 0 : this.defaultGain,
        this.ctx.currentTime,
        0.02,
      );
    }
  }

  getContext(): AudioContext | null {
    return this.disposed ? null : this.ctx;
  }

  getMasterGain(): GainNode | null {
    return this.disposed ? null : this.masterGain;
  }

  getNoiseBuffer(): AudioBuffer | null {
    return this.disposed ? null : this.noiseBuf;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    const ac = this.ctx;
    this.ctx = null;
    this.masterGain = null;
    this.noiseBuf = null;
    if (ac) {
      void ac.close().catch(() => {});
    }
  }
}

export function createCoreAudioContext(opts?: CoreAudioContextOptions): CoreAudioContext {
  return new CoreAudioContext(opts);
}
