// Domain-neutral netcode RTT EWMA, jitter estimator, client tick-lead planner,
// and smooth clock slew controller. Zero per-tick allocations on the hot path.

export interface NetTimingOptions {
  /** Simulation fixed tick rate in Hz (default 60). */
  readonly tickHz?: number;
  /** EWMA smoothing factor for RTT (default 0.125, RFC 6298). */
  readonly rttAlpha?: number;
  /** EWMA smoothing factor for jitter / mean deviation (default 0.25). */
  readonly jitterAlpha?: number;
  /** Extra safety lead ticks added on top of ceil((rtt*0.5 + jitter)/tickMs) (default 0). */
  readonly leadMarginTicks?: number;
  /** Minimum one-way target lead in ticks (default 1). */
  readonly minLeadTicks?: number;
  /** Maximum one-way target lead in ticks (default 20). */
  readonly maxLeadTicks?: number;
  /** Maximum proportional clock speed adjustment (+/- ratio, default 0.05 = +/- 5%). */
  readonly maxSlewRatio?: number;
  /** Proportional gain converting signed tick error into slew ratio (default 0.08). */
  readonly slewGain?: number;
  /** Deadband in ticks where slew stays 0 to avoid micro-oscillation (default 0.5). */
  readonly deadbandTicks?: number;
  /** Absolute tick error above which caller should hard-snap instead of slewing (default 12). */
  readonly snapErrorTicks?: number;
  /** Initial RTT estimate in ms before first pong arrives (default 0). */
  readonly initialRttMs?: number;
}

export interface NetTimingSnapshot {
  readonly rttMs: number;
  readonly jitterMs: number;
  readonly minRttMs: number;
  readonly samples: number;
  readonly tickMs: number;
  readonly targetLeadTicks: number;
  readonly clockErrorTicks: number;
  readonly slewRatio: number;
  readonly effectiveStepScale: number;
}

export interface ClockSlewUpdate {
  readonly desiredTick: number;
  readonly errorTicks: number;
  readonly slewRatio: number;
  readonly shouldSnap: boolean;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Computes one-way client tick lead required so inputs reach the server ahead
 * of tick execution: `ceil((rttMs * 0.5 + jitterMs) / tickMs) + marginTicks`.
 */
export function computeTargetLeadTicks(
  rttMs: number,
  jitterMs: number,
  tickMs: number,
  minLeadTicks = 1,
  maxLeadTicks = 20,
  marginTicks = 0,
): number {
  if (!Number.isFinite(tickMs) || tickMs <= 0) {
    return minLeadTicks;
  }
  const safeRtt = Number.isFinite(rttMs) && rttMs > 0 ? rttMs : 0;
  const safeJitter = Number.isFinite(jitterMs) && jitterMs > 0 ? jitterMs : 0;
  const raw = Math.ceil((safeRtt * 0.5 + safeJitter) / tickMs) + marginTicks;
  return clamp(raw, minLeadTicks, maxLeadTicks);
}

export class NetTimingController {
  readonly tickHz: number;
  readonly tickMs: number;

  private readonly rttAlpha: number;
  private readonly jitterAlpha: number;
  private readonly leadMarginTicks: number;
  private readonly minLeadTicks: number;
  private readonly maxLeadTicks: number;
  private readonly maxSlewRatio: number;
  private readonly slewGain: number;
  private readonly deadbandTicks: number;
  private readonly snapErrorTicks: number;
  private readonly initialRttMs: number;

  private rttMs: number;
  private jitterMs = 0;
  private minRttMs = 0;
  private samples = 0;
  private clockErrorTicks = 0;
  private slewRatio = 0;

  // Preallocated scratch records for zero-alloc hot-path queries.
  private readonly slewResult: {
    desiredTick: number;
    errorTicks: number;
    slewRatio: number;
    shouldSnap: boolean;
  } = { desiredTick: 0, errorTicks: 0, slewRatio: 0, shouldSnap: false };

  constructor(opts?: NetTimingOptions) {
    const hz = opts?.tickHz ?? 60;
    this.tickHz = Number.isFinite(hz) && hz > 0 ? hz : 60;
    this.tickMs = 1000 / this.tickHz;
    this.rttAlpha = clamp(opts?.rttAlpha ?? 0.125, 0.01, 1);
    this.jitterAlpha = clamp(opts?.jitterAlpha ?? 0.25, 0.01, 1);
    this.leadMarginTicks = Math.max(0, Math.floor(opts?.leadMarginTicks ?? 0));
    this.minLeadTicks = Math.max(0, Math.floor(opts?.minLeadTicks ?? 1));
    this.maxLeadTicks = Math.max(this.minLeadTicks, Math.floor(opts?.maxLeadTicks ?? 20));
    this.maxSlewRatio = clamp(opts?.maxSlewRatio ?? 0.05, 0, 0.5);
    this.slewGain = clamp(opts?.slewGain ?? 0.08, 0.001, 1);
    this.deadbandTicks = Math.max(0, opts?.deadbandTicks ?? 0.5);
    this.snapErrorTicks = Math.max(1, opts?.snapErrorTicks ?? 12);
    this.initialRttMs = Math.max(0, opts?.initialRttMs ?? 0);
    this.rttMs = this.initialRttMs;
  }

  /** Incorporates one measured round-trip time sample (in milliseconds). */
  recordRttSample(sampleMs: number): void {
    if (!Number.isFinite(sampleMs) || sampleMs < 0) return;
    if (this.samples === 0) {
      this.rttMs = sampleMs;
      this.jitterMs = 0;
      this.minRttMs = sampleMs;
      this.samples = 1;
      return;
    }
    const deviation = Math.abs(sampleMs - this.rttMs);
    this.jitterMs = (1 - this.jitterAlpha) * this.jitterMs + this.jitterAlpha * deviation;
    this.rttMs = (1 - this.rttAlpha) * this.rttMs + this.rttAlpha * sampleMs;
    if (sampleMs < this.minRttMs) {
      this.minRttMs = sampleMs;
    }
    this.samples += 1;
  }

  /** Convenience helper for ping/pong timestamps in milliseconds. */
  recordPong(sentAtMs: number, receivedAtMs: number): void {
    const rtt = receivedAtMs - sentAtMs;
    if (Number.isFinite(rtt) && rtt >= 0) {
      this.recordRttSample(rtt);
    }
  }

  /** Current one-way target lead in ticks: `ceil((rttMs * 0.5 + jitterMs) / tickMs)`. */
  getTargetLeadTicks(): number {
    return computeTargetLeadTicks(
      this.rttMs,
      this.jitterMs,
      this.tickMs,
      this.minLeadTicks,
      this.maxLeadTicks,
      this.leadMarginTicks,
    );
  }

  /**
   * Estimates the server's current tick at the instant a frame carrying
   * `receivedServerTick` arrives on the client (compensating for downlink OWD).
   */
  estimateServerNowTick(receivedServerTick: number): number {
    const downlinkTicks = (this.rttMs * 0.5) / this.tickMs;
    return receivedServerTick + downlinkTicks;
  }

  /**
   * Target local prediction tick so inputs sent now arrive before the server
   * executes that tick: `ceil(serverNowTick) + targetLeadTicks`.
   */
  computeDesiredClientTick(receivedServerTick: number): number {
    const serverNow = this.estimateServerNowTick(receivedServerTick);
    return Math.ceil(serverNow) + this.getTargetLeadTicks();
  }

  /**
   * Updates the smooth clock slew controller from the latest confirmed/received
   * server tick and the client's current local prediction tick.
   * Returns a reused scratch object (zero allocation).
   */
  updateClock(receivedServerTick: number, localTick: number): ClockSlewUpdate {
    const desiredTick = this.computeDesiredClientTick(receivedServerTick);
    const errorTicks = desiredTick - localTick;
    this.clockErrorTicks = errorTicks;

    const absErr = Math.abs(errorTicks);
    const shouldSnap = absErr >= this.snapErrorTicks;
    if (shouldSnap) {
      this.slewRatio = 0;
    } else if (absErr <= this.deadbandTicks) {
      this.slewRatio = 0;
    } else {
      const signedMag = errorTicks > 0 ? errorTicks - this.deadbandTicks : errorTicks + this.deadbandTicks;
      this.slewRatio = clamp(signedMag * this.slewGain, -this.maxSlewRatio, this.maxSlewRatio);
    }

    this.slewResult.desiredTick = desiredTick;
    this.slewResult.errorTicks = errorTicks;
    this.slewResult.slewRatio = this.slewRatio;
    this.slewResult.shouldSnap = shouldSnap;
    return this.slewResult;
  }

  /** Scales a wall-clock frame delta (ms) by the active clock slew multiplier. */
  scaleDeltaMs(rawDtMs: number): number {
    if (!Number.isFinite(rawDtMs) || rawDtMs <= 0) return 0;
    return rawDtMs * (1 + this.slewRatio);
  }

  get rtt(): number {
    return this.rttMs;
  }

  get jitter(): number {
    return this.jitterMs;
  }

  get slew(): number {
    return this.slewRatio;
  }

  reset(): void {
    this.rttMs = this.initialRttMs;
    this.jitterMs = 0;
    this.minRttMs = 0;
    this.samples = 0;
    this.clockErrorTicks = 0;
    this.slewRatio = 0;
  }

  getSnapshot(): NetTimingSnapshot {
    return {
      rttMs: this.rttMs,
      jitterMs: this.jitterMs,
      minRttMs: this.minRttMs,
      samples: this.samples,
      tickMs: this.tickMs,
      targetLeadTicks: this.getTargetLeadTicks(),
      clockErrorTicks: this.clockErrorTicks,
      slewRatio: this.slewRatio,
      effectiveStepScale: 1 + this.slewRatio,
    };
  }
}
