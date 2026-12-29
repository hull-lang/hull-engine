// Zero-dep WebAudio spatial SFX bank automatically draining `core/slab.hull` `SoundEvents[64]`.
// Supports loaded AudioBuffers + 7 built-in procedural synth presets, polyphony cap,
// 3D inverse-distance rolloff, stereo panning, deterministic pitch jitter, and headless mock contexts.

import { CoreAudioContext } from "../../core/host/audio_context.ts";

export type SfxPresetName = "impact" | "footstep" | "pickup" | "ui_click" | "explosion" | "laser" | "whoosh";
export type AudioVec3 = readonly [number, number, number];

export interface AudioParamLike {
  value: number;
  setValueAtTime(value: number, startTime: number): void;
  exponentialRampToValueAtTime(value: number, endTime: number): void;
  linearRampToValueAtTime(value: number, endTime: number): void;
}

export interface AudioNodeLike {
  connect(dest: AudioNodeLike): void;
  disconnect?(): void;
}

export interface GainNodeLike extends AudioNodeLike {
  readonly gain: AudioParamLike;
}

export interface StereoPannerNodeLike extends AudioNodeLike {
  readonly pan: AudioParamLike;
}

export interface OscillatorNodeLike extends AudioNodeLike {
  type: OscillatorType;
  readonly frequency: AudioParamLike;
  start(when?: number): void;
  stop(when?: number): void;
}

export interface BufferSourceNodeLike extends AudioNodeLike {
  buffer: AudioBuffer | null;
  readonly playbackRate: AudioParamLike;
  start(when?: number): void;
  stop(when?: number): void;
}

export interface BiquadFilterNodeLike extends AudioNodeLike {
  type: BiquadFilterType;
  readonly frequency: AudioParamLike;
}

export interface AudioContextLike {
  readonly currentTime: number;
  readonly sampleRate: number;
  readonly destination: AudioNodeLike;
  createGain(): GainNodeLike;
  createOscillator(): OscillatorNodeLike;
  createBufferSource(): BufferSourceNodeLike;
  createBiquadFilter(): BiquadFilterNodeLike;
  createStereoPanner?(): StereoPannerNodeLike;
  createBuffer(channels: number, length: number, sampleRate: number): AudioBuffer;
  decodeAudioData?(data: ArrayBuffer): Promise<AudioBuffer>;
}

export interface SlabSoundEventsView {
  len: number;
  readonly cap: number;
  readonly sfx_id: ArrayLike<number>;
  readonly x: ArrayLike<number>;
  readonly y: ArrayLike<number>;
  readonly z: ArrayLike<number>;
  readonly gain: ArrayLike<number>;
  readonly pitch: ArrayLike<number>;
}

export interface RegisterSfxOptions {
  readonly gain?: number;
  readonly pitch?: number;
  readonly pitchJitter?: number;
}

export interface SpatialAudioBankOptions {
  readonly audioContext?: AudioContextLike;
  readonly coreAudio?: CoreAudioContext;
  readonly maxVoices?: number;
  readonly refDistance?: number;
  readonly maxDistance?: number;
  readonly rolloffFactor?: number;
  readonly masterGain?: number;
  readonly seed?: number;
}

export interface SpatialAudioBank {
  readonly activeVoices: number;
  readonly maxVoices: number;
  readonly disposed: boolean;
  unlock(): void;
  setListener(pos: AudioVec3, forward: AudioVec3, up?: AudioVec3): void;
  registerPreset(sfxId: number, preset: SfxPresetName, opts?: RegisterSfxOptions): void;
  registerBuffer(sfxId: number, buffer: AudioBuffer, opts?: RegisterSfxOptions): void;
  decodeAndRegister(sfxId: number, encoded: ArrayBuffer, opts?: RegisterSfxOptions): Promise<void>;
  play(sfxId: number, pos?: AudioVec3, gain?: number, pitch?: number): boolean;
  drainSoundEvents(events: SlabSoundEventsView): number;
  dispose(): void;
}

type SfxEntry =
  | { readonly kind: "preset"; readonly preset: SfxPresetName; readonly gain: number; readonly pitch: number; readonly pitchJitter: number }
  | { readonly kind: "buffer"; readonly buffer: AudioBuffer; readonly gain: number; readonly pitch: number; readonly pitchJitter: number };

interface ActiveVoice {
  readonly stopAt: number;
  readonly stop: () => void;
}

const DEFAULT_PRESET_MAP: readonly SfxPresetName[] = [
  "impact", "footstep", "pickup", "ui_click", "explosion", "laser", "whoosh",
];

function computeSpatial(
  pos: AudioVec3 | undefined,
  lPos: readonly [number, number, number],
  lRight: readonly [number, number, number],
  refDist: number,
  maxDist: number,
  rolloff: number,
): { readonly atten: number; readonly pan: number } {
  if (!pos) return { atten: 1, pan: 0 };
  const dx = pos[0] - lPos[0], dy = pos[1] - lPos[1], dz = pos[2] - lPos[2];
  const dist = Math.hypot(dx, dy, dz);
  if (dist >= maxDist) return { atten: 0, pan: 0 };
  const clamped = Math.max(dist, refDist);
  const atten = refDist / (refDist + rolloff * (clamped - refDist));
  const pan = dist > 1e-4 ? Math.max(-1, Math.min(1, (dx * lRight[0] + dy * lRight[1] + dz * lRight[2]) / dist)) : 0;
  return { atten, pan };
}

function createNoiseBuffer(ac: AudioContextLike, seed: number): AudioBuffer {
  const frames = Math.max(1, Math.round(ac.sampleRate * 0.5));
  const buf = ac.createBuffer(1, frames, ac.sampleRate);
  const ch = buf.getChannelData(0);
  let s = seed >>> 0;
  for (let i = 0; i < ch.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    ch[i] = (s / 0xffffffff) * 2 - 1;
  }
  return buf;
}

function triggerPreset(
  ac: AudioContextLike,
  preset: SfxPresetName,
  dest: AudioNodeLike,
  noiseBuf: AudioBuffer,
  gain: number,
  pitch: number,
  now: number,
): ActiveVoice {
  const env = ac.createGain();
  env.connect(dest);
  const safePitch = Math.max(0.25, Math.min(4.0, pitch));
  const g = Math.max(0.0001, gain);

  if (preset === "explosion" || preset === "whoosh" || preset === "footstep") {
    const dur = preset === "explosion" ? 0.45 : preset === "whoosh" ? 0.25 : 0.08;
    const src = ac.createBufferSource();
    src.buffer = noiseBuf;
    src.playbackRate.setValueAtTime(safePitch, now);
    const flt = ac.createBiquadFilter();
    flt.type = preset === "whoosh" ? "bandpass" : "lowpass";
    flt.frequency.setValueAtTime((preset === "explosion" ? 520 : preset === "whoosh" ? 1400 : 900) * safePitch, now);
    flt.frequency.exponentialRampToValueAtTime(120, now + dur);
    env.gain.setValueAtTime(g, now);
    env.gain.exponentialRampToValueAtTime(0.0001, now + dur);
    src.connect(flt); flt.connect(env);
    src.start(now); src.stop(now + dur);
    return { stopAt: now + dur, stop: () => { try { src.stop(); } catch { /* ended */ } } };
  }

  const osc = ac.createOscillator();
  const dur = preset === "impact" ? 0.14 : preset === "pickup" ? 0.18 : preset === "laser" ? 0.16 : 0.045;
  osc.type = preset === "laser" ? "sawtooth" : preset === "pickup" ? "triangle" : "sine";
  const fStart = preset === "impact" ? 180 : preset === "pickup" ? 520 : preset === "laser" ? 980 : 1200;
  const fEnd = preset === "impact" ? 45 : preset === "pickup" ? 1040 : preset === "laser" ? 190 : 880;
  osc.frequency.setValueAtTime(fStart * safePitch, now);
  osc.frequency.exponentialRampToValueAtTime(Math.max(20, fEnd * safePitch), now + dur);
  env.gain.setValueAtTime(g, now);
  env.gain.exponentialRampToValueAtTime(0.0001, now + dur);
  osc.connect(env);
  osc.start(now); osc.stop(now + dur);
  return { stopAt: now + dur, stop: () => { try { osc.stop(); } catch { /* ended */ } } };
}

/** Creates a zero-dep spatial WebAudio SFX bank draining `SoundEvents[64]` each tick. */
export function createSpatialAudioBank(opts: SpatialAudioBankOptions = {}): SpatialAudioBank {
  const maxVoices = Math.max(1, Math.floor(opts.maxVoices ?? 16));
  const refDist = Math.max(0.1, opts.refDistance ?? 2.0);
  const maxDist = Math.max(refDist + 1, opts.maxDistance ?? 80.0);
  const rolloff = Math.max(0, opts.rolloffFactor ?? 1.0);
  const masterGainVal = Math.max(0, opts.masterGain ?? 0.65);

  const ownedCore = !opts.audioContext && !opts.coreAudio ? new CoreAudioContext({ masterGain: masterGainVal }) : null;
  const coreAudio = opts.coreAudio ?? ownedCore;
  const entries = new Map<number, SfxEntry>();
  for (let i = 0; i < DEFAULT_PRESET_MAP.length; i++) {
    const p = DEFAULT_PRESET_MAP[i];
    if (p) entries.set(i + 1, { kind: "preset", preset: p, gain: 1, pitch: 1, pitchJitter: 0.04 });
  }

  let rng = (opts.seed ?? 0x9e3779b9) >>> 0;
  const nextRand = (): number => {
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
    return (rng >>> 8) / 16777216;
  };

  let cachedAc: AudioContextLike | null = opts.audioContext ?? null;
  let cachedNoise: AudioBuffer | null = null;
  const voices: ActiveVoice[] = [];
  const listenerPos: [number, number, number] = [0, 0, 0];
  const listenerRight: [number, number, number] = [1, 0, 0];
  let disposed = false;

  const getAc = (): AudioContextLike | null => {
    if (disposed) return null;
    if (cachedAc) return cachedAc;
    const raw = coreAudio?.getContext();
    if (raw) cachedAc = raw;
    return cachedAc;
  };

  const pruneVoices = (now: number): void => {
    for (let i = voices.length - 1; i >= 0; i--) {
      if ((voices[i]?.stopAt ?? 0) <= now) voices.splice(i, 1);
    }
  };

  const play = (sfxId: number, pos?: AudioVec3, gain = 1, pitch = 1): boolean => {
    if (disposed) return false;
    const ac = getAc();
    const entry = entries.get(sfxId);
    if (!ac || !entry) return false;
    const now = ac.currentTime;
    pruneVoices(now);
    const { atten, pan } = computeSpatial(pos, listenerPos, listenerRight, refDist, maxDist, rolloff);
    const masterNode = coreAudio?.getMasterGain() ?? null;
    const baseGain = masterNode ? 1 : masterGainVal;
    const finalGain = Math.max(0, gain * entry.gain * atten * baseGain);
    if (finalGain <= 0.0005) return false;
    if (voices.length >= maxVoices) {
      const oldest = voices.shift();
      oldest?.stop();
    }

    const jitter = entry.pitchJitter > 0 ? 1 + (nextRand() * 2 - 1) * entry.pitchJitter : 1;
    const finalPitch = Math.max(0.25, Math.min(4.0, (pitch > 0 ? pitch : 1) * entry.pitch * jitter));
    const rootDest: AudioNodeLike = masterNode ?? ac.destination;
    let dest: AudioNodeLike = rootDest;
    if (typeof ac.createStereoPanner === "function") {
      const panner = ac.createStereoPanner();
      panner.pan.setValueAtTime(pan, now);
      panner.connect(rootDest);
      dest = panner;
    }

    let voice: ActiveVoice;
    if (entry.kind === "buffer") {
      const src = ac.createBufferSource();
      src.buffer = entry.buffer;
      src.playbackRate.setValueAtTime(finalPitch, now);
      const gn = ac.createGain();
      gn.gain.setValueAtTime(finalGain, now);
      src.connect(gn); gn.connect(dest);
      src.start(now);
      const dur = entry.buffer.duration / finalPitch;
      voice = { stopAt: now + dur, stop: () => { try { src.stop(); } catch { /* ended */ } } };
    } else {
      if (!cachedNoise) cachedNoise = coreAudio?.getNoiseBuffer() ?? createNoiseBuffer(ac, rng ^ 0xa5a5a5a5);
      voice = triggerPreset(ac, entry.preset, dest, cachedNoise, finalGain, finalPitch, now);
    }
    voices.push(voice);
    return true;
  };

  return {
    get activeVoices() { const ac = getAc(); if (ac) pruneVoices(ac.currentTime); return voices.length; },
    maxVoices,
    get disposed() { return disposed; },
    unlock() { coreAudio?.unlock(); },
    setListener(pos, forward, up = [0, 1, 0]) {
      listenerPos[0] = pos[0]; listenerPos[1] = pos[1]; listenerPos[2] = pos[2];
      // right = normalize(cross(forward, up))
      const rx = forward[1] * up[2] - forward[2] * up[1];
      const ry = forward[2] * up[0] - forward[0] * up[2];
      const rz = forward[0] * up[1] - forward[1] * up[0];
      const rl = Math.hypot(rx, ry, rz) || 1;
      listenerRight[0] = rx / rl; listenerRight[1] = ry / rl; listenerRight[2] = rz / rl;
    },
    registerPreset(sfxId, preset, rOpts = {}) {
      entries.set(sfxId, { kind: "preset", preset, gain: rOpts.gain ?? 1, pitch: rOpts.pitch ?? 1, pitchJitter: rOpts.pitchJitter ?? 0.04 });
    },
    registerBuffer(sfxId, buffer, rOpts = {}) {
      entries.set(sfxId, { kind: "buffer", buffer, gain: rOpts.gain ?? 1, pitch: rOpts.pitch ?? 1, pitchJitter: rOpts.pitchJitter ?? 0 });
    },
    async decodeAndRegister(sfxId, encoded, rOpts = {}) {
      const ac = getAc();
      if (!ac || typeof ac.decodeAudioData !== "function") throw new Error("AudioContext.decodeAudioData unavailable");
      const buf = await ac.decodeAudioData(encoded.slice(0));
      entries.set(sfxId, { kind: "buffer", buffer: buf, gain: rOpts.gain ?? 1, pitch: rOpts.pitch ?? 1, pitchJitter: rOpts.pitchJitter ?? 0 });
    },
    play,
    drainSoundEvents(events) {
      if (disposed) return 0;
      const n = Math.max(0, Math.min(events.cap, events.len | 0));
      let played = 0;
      for (let i = 0; i < n; i++) {
        const id = events.sfx_id[i] ?? 0;
        const g = events.gain[i] ?? 1;
        const p = events.pitch[i] ?? 1;
        if (play(id, [events.x[i] ?? 0, events.y[i] ?? 0, events.z[i] ?? 0], g > 0 ? g : 1, p > 0 ? p : 1)) {
          played++;
        }
      }
      events.len = 0;
      return played;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const v of voices) v.stop();
      voices.length = 0;
      ownedCore?.dispose();
    },
  };
}
