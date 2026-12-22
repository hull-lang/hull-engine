// Domain-neutral deterministic capture envelope (v2), rolling command tape,
// base64 slab codec, and collision-free dev-middleware / download persistence.

export interface CaptureCommand {
  readonly tick: number;
  readonly slot: number;
  readonly axisX: number;
  readonly axisY: number;
  readonly aimYaw: number;
  readonly buttons: number;
  readonly lookX?: number;
  readonly lookY?: number;
  readonly aimPitch?: number;
  readonly triggerL?: number;
  readonly triggerR?: number;
}

export interface CaptureEnvelope {
  readonly version: 2;
  readonly timestamp: string;
  readonly startTick: number;
  readonly endTick: number;
  readonly seed: number;
  readonly layoutHash: string;
  readonly buildHash: string;
  readonly startSlabBase64: string;
  readonly endSlabHash: string;
  readonly commands: readonly CaptureCommand[];
  readonly summary: Readonly<Record<string, number | string | boolean | null>>;
  readonly note: string;
}

export interface SaveCaptureOptions {
  readonly endpoint?: string;
  readonly prefix?: string;
}

export interface SaveCaptureResult {
  readonly ok: boolean;
  readonly channel: "dev-middleware" | "download" | "none";
  readonly path: string;
  readonly envelope: CaptureEnvelope;
}

export class RollingCommandTape {
  private readonly capacity: number;
  private readonly tickBuf: Uint32Array;
  private readonly slotBuf: Uint8Array;
  private readonly axisXBuf: Float32Array;
  private readonly axisYBuf: Float32Array;
  private readonly aimYawBuf: Float32Array;
  private readonly btnBuf: Uint32Array;
  private readonly lookXBuf: Float32Array;
  private readonly lookYBuf: Float32Array;
  private readonly aimPitchBuf: Float32Array;
  private readonly triggerLBuf: Float32Array;
  private readonly triggerRBuf: Float32Array;
  private head = 0;
  private count = 0;

  constructor(capacity = 360) {
    if (!Number.isInteger(capacity) || capacity < 1) {
      throw new RangeError(`RollingCommandTape capacity must be integer >= 1 (got ${capacity})`);
    }
    this.capacity = capacity;
    this.tickBuf = new Uint32Array(capacity);
    this.slotBuf = new Uint8Array(capacity);
    this.axisXBuf = new Float32Array(capacity);
    this.axisYBuf = new Float32Array(capacity);
    this.aimYawBuf = new Float32Array(capacity);
    this.btnBuf = new Uint32Array(capacity);
    this.lookXBuf = new Float32Array(capacity);
    this.lookYBuf = new Float32Array(capacity);
    this.aimPitchBuf = new Float32Array(capacity);
    this.triggerLBuf = new Float32Array(capacity);
    this.triggerRBuf = new Float32Array(capacity);
  }

  record(
    tick: number,
    slot: number,
    axisX: number,
    axisY: number,
    aimYaw: number,
    buttons: number,
    lookX = 0,
    lookY = 0,
    aimPitch = 0,
    triggerL = 0,
    triggerR = 0,
  ): void {
    const i = this.head;
    this.tickBuf[i] = tick >>> 0;
    this.slotBuf[i] = slot & 0xff;
    this.axisXBuf[i] = axisX;
    this.axisYBuf[i] = axisY;
    this.aimYawBuf[i] = aimYaw;
    this.btnBuf[i] = buttons >>> 0;
    this.lookXBuf[i] = lookX;
    this.lookYBuf[i] = lookY;
    this.aimPitchBuf[i] = aimPitch;
    this.triggerLBuf[i] = triggerL;
    this.triggerRBuf[i] = triggerR;
    this.head = (i + 1) % this.capacity;
    if (this.count < this.capacity) this.count += 1;
  }

  clear(): void {
    this.head = 0;
    this.count = 0;
  }

  snapshot(): CaptureCommand[] {
    const out: CaptureCommand[] = [];
    const start = (this.head - this.count + this.capacity) % this.capacity;
    for (let k = 0; k < this.count; k++) {
      const idx = (start + k) % this.capacity;
      const lx = this.lookXBuf[idx] ?? 0;
      const ly = this.lookYBuf[idx] ?? 0;
      const ap = this.aimPitchBuf[idx] ?? 0;
      const tl = this.triggerLBuf[idx] ?? 0;
      const tr = this.triggerRBuf[idx] ?? 0;
      out.push({
        tick: this.tickBuf[idx] ?? 0,
        slot: this.slotBuf[idx] ?? 0,
        axisX: this.axisXBuf[idx] ?? 0,
        axisY: this.axisYBuf[idx] ?? 0,
        aimYaw: this.aimYawBuf[idx] ?? 0,
        buttons: this.btnBuf[idx] ?? 0,
        ...(lx !== 0 ? { lookX: lx } : {}),
        ...(ly !== 0 ? { lookY: ly } : {}),
        ...(ap !== 0 ? { aimPitch: ap } : {}),
        ...(tl !== 0 ? { triggerL: tl } : {}),
        ...(tr !== 0 ? { triggerR: tr } : {}),
      });
    }
    return out;
  }
}

export function encodeBytesBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.byteLength; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength));
    let s = "";
    for (let j = 0; j < slice.length; j++) {
      s += String.fromCharCode(slice[j] ?? 0);
    }
    parts.push(s);
  }
  return btoa(parts.join(""));
}

export function decodeBytesBase64(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i) & 0xff;
  }
  return out;
}

function isSavedResponse(v: unknown): v is { readonly ok: boolean; readonly path?: string } {
  return typeof v === "object" && v !== null && "ok" in v && typeof v.ok === "boolean";
}

/** Saves a CaptureEnvelope via dev middleware (if available) or collision-free browser download. */
export async function saveCapture(
  envelope: CaptureEnvelope,
  opts: SaveCaptureOptions = {},
): Promise<SaveCaptureResult> {
  const prefix = opts.prefix ?? "capture";
  const endpoint = opts.endpoint ?? "/__capture";
  const filename = `${prefix}-${envelope.endTick}-${Date.now()}.json`;
  const body = JSON.stringify(envelope, null, 2);

  if (typeof fetch === "function") {
    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Capture-Filename": filename,
        },
        body,
      });
      if (res.ok) {
        const parsed: unknown = await res.json();
        if (isSavedResponse(parsed) && parsed.ok) {
          return {
            ok: true,
            channel: "dev-middleware",
            path: parsed.path ?? `captures/${filename}`,
            envelope,
          };
        }
      }
    } catch {
      // Fall back to direct file download outside dev server
    }
  }

  if (typeof document !== "undefined" && typeof URL !== "undefined") {
    const blob = new Blob([body], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return {
      ok: true,
      channel: "download",
      path: filename,
      envelope,
    };
  }

  return {
    ok: false,
    channel: "none",
    path: "",
    envelope,
  };
}
