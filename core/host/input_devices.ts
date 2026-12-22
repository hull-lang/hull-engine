// Domain-neutral keyboard and pointer input device trackers with automatic full-reset
// on window blur, document visibilitychange (hidden), and pointercancel so latched state
// never survives focus loss or OS gesture interruption.

export interface KeyEventLike {
  readonly code: string;
  readonly repeat?: boolean;
  readonly metaKey?: boolean;
  readonly ctrlKey?: boolean;
  readonly altKey?: boolean;
  preventDefault(): void;
}

export interface PointerEventLike {
  readonly pointerId: number;
  readonly pointerType: string;
  readonly clientX: number;
  readonly clientY: number;
  readonly button: number;
  readonly buttons: number;
  readonly target: EventTarget | null;
}

export interface EventTargetLike {
  addEventListener(type: string, listener: EventListener): void;
  removeEventListener(type: string, listener: EventListener): void;
}

export interface DocumentVisibilityLike extends EventTargetLike {
  readonly hidden?: boolean;
}

export interface PointerElementLike extends EventTargetLike {
  getBoundingClientRect(): { readonly left: number; readonly top: number; readonly width: number; readonly height: number };
  setPointerCapture?(pointerId: number): void;
  releasePointerCapture?(pointerId: number): void;
}

export interface KeyboardStateOptions {
  readonly targetWindow?: EventTargetLike | null;
  readonly targetDocument?: DocumentVisibilityLike | null;
  readonly preventDefaultCodes?: readonly string[];
  readonly onKeyDown?: (ev: KeyEventLike) => void;
  readonly onReset?: () => void;
}

export class KeyboardState {
  private readonly held = new Set<string>();
  private readonly pressed = new Set<string>();
  private readonly preventCodes: ReadonlySet<string>;
  private readonly win: EventTargetLike | null;
  private readonly doc: DocumentVisibilityLike | null;
  private readonly onKeyDownCb: ((ev: KeyEventLike) => void) | undefined;
  private readonly onResetCb: (() => void) | undefined;
  private disposed = false;

  constructor(opts: KeyboardStateOptions = {}) {
    this.win = opts.targetWindow !== undefined ? opts.targetWindow : typeof window !== "undefined" ? window : null;
    this.doc = opts.targetDocument !== undefined ? opts.targetDocument : typeof document !== "undefined" ? document : null;
    this.preventCodes = new Set(opts.preventDefaultCodes ?? []);
    this.onKeyDownCb = opts.onKeyDown;
    this.onResetCb = opts.onReset;

    this.win?.addEventListener("keydown", this.handleKeyDown);
    this.win?.addEventListener("keyup", this.handleKeyUp);
    this.win?.addEventListener("blur", this.handleBlur);
    this.doc?.addEventListener("visibilitychange", this.handleVisibilityChange);
  }

  private readonly handleKeyDown: EventListener = (rawEv: Event): void => {
    if (this.disposed) return;
    if (!("code" in rawEv) || typeof rawEv.code !== "string") return;
    const ev: KeyEventLike = {
      code: rawEv.code,
      repeat: "repeat" in rawEv && typeof rawEv.repeat === "boolean" ? rawEv.repeat : false,
      metaKey: "metaKey" in rawEv && typeof rawEv.metaKey === "boolean" ? rawEv.metaKey : false,
      ctrlKey: "ctrlKey" in rawEv && typeof rawEv.ctrlKey === "boolean" ? rawEv.ctrlKey : false,
      altKey: "altKey" in rawEv && typeof rawEv.altKey === "boolean" ? rawEv.altKey : false,
      preventDefault: () => rawEv.preventDefault(),
    };
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (this.preventCodes.has(ev.code)) ev.preventDefault();
    this.held.add(ev.code);
    if (!ev.repeat) this.pressed.add(ev.code);
    this.onKeyDownCb?.(ev);
  };

  private readonly handleKeyUp: EventListener = (rawEv: Event): void => {
    if (this.disposed) return;
    if ("code" in rawEv && typeof rawEv.code === "string") {
      this.held.delete(rawEv.code);
    }
  };

  private readonly handleBlur: EventListener = (): void => {
    this.reset();
  };

  private readonly handleVisibilityChange: EventListener = (): void => {
    if (this.doc?.hidden === true) this.reset();
  };

  isDown(code: string): boolean {
    return this.held.has(code);
  }

  consumePressed(code: string): boolean {
    if (!this.pressed.has(code)) return false;
    this.pressed.delete(code);
    return true;
  }

  clearPressed(): void {
    this.pressed.clear();
  }

  axis(negCodes: readonly string[], posCodes: readonly string[]): number {
    const neg = negCodes.some((c) => this.held.has(c)) ? 1 : 0;
    const pos = posCodes.some((c) => this.held.has(c)) ? 1 : 0;
    return pos - neg;
  }

  heldCount(): number {
    return this.held.size;
  }

  reset(): void {
    const hadAny = this.held.size > 0 || this.pressed.size > 0;
    this.held.clear();
    this.pressed.clear();
    if (hadAny) this.onResetCb?.();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.held.clear();
    this.pressed.clear();
    this.win?.removeEventListener("keydown", this.handleKeyDown);
    this.win?.removeEventListener("keyup", this.handleKeyUp);
    this.win?.removeEventListener("blur", this.handleBlur);
    this.doc?.removeEventListener("visibilitychange", this.handleVisibilityChange);
  }
}

export interface TrackedPointer {
  readonly id: number;
  readonly pointerType: string;
  readonly startX: number;
  readonly startY: number;
  readonly x: number;
  readonly y: number;
  readonly prevX: number;
  readonly prevY: number;
  readonly button: number;
  readonly buttons: number;
}

export interface PointerTrackerOptions {
  readonly element: PointerElementLike;
  readonly targetWindow?: EventTargetLike | null;
  readonly targetDocument?: DocumentVisibilityLike | null;
  readonly capturePointers?: boolean;
  readonly shouldIgnoreTarget?: (target: EventTarget | null) => boolean;
  readonly onDown?: (pt: TrackedPointer, rectWidth: number, rectHeight: number) => void;
  readonly onMove?: (pt: TrackedPointer, rectWidth: number, rectHeight: number) => void;
  readonly onUp?: (pt: TrackedPointer) => void;
  readonly onCancel?: (pt: TrackedPointer) => void;
  readonly onReset?: () => void;
}

function readPointerEvent(rawEv: Event): PointerEventLike | null {
  if (
    !("pointerId" in rawEv) ||
    typeof rawEv.pointerId !== "number" ||
    !("clientX" in rawEv) ||
    typeof rawEv.clientX !== "number" ||
    !("clientY" in rawEv) ||
    typeof rawEv.clientY !== "number"
  ) {
    return null;
  }
  return {
    pointerId: rawEv.pointerId,
    pointerType: "pointerType" in rawEv && typeof rawEv.pointerType === "string" ? rawEv.pointerType : "mouse",
    clientX: rawEv.clientX,
    clientY: rawEv.clientY,
    button: "button" in rawEv && typeof rawEv.button === "number" ? rawEv.button : 0,
    buttons: "buttons" in rawEv && typeof rawEv.buttons === "number" ? rawEv.buttons : 0,
    target: rawEv.target,
  };
}

export class PointerTracker {
  private readonly active = new Map<number, TrackedPointer>();
  private readonly element: PointerElementLike;
  private readonly win: EventTargetLike | null;
  private readonly doc: DocumentVisibilityLike | null;
  private readonly opts: PointerTrackerOptions;
  private touchObserved: boolean;
  private disposed = false;

  constructor(opts: PointerTrackerOptions) {
    this.opts = opts;
    this.element = opts.element;
    this.win = opts.targetWindow !== undefined ? opts.targetWindow : typeof window !== "undefined" ? window : null;
    this.doc = opts.targetDocument !== undefined ? opts.targetDocument : typeof document !== "undefined" ? document : null;
    this.touchObserved =
      typeof window !== "undefined" &&
      ("ontouchstart" in window || (typeof navigator !== "undefined" && navigator.maxTouchPoints > 0));

    this.element.addEventListener("pointerdown", this.handleDown);
    this.element.addEventListener("pointermove", this.handleMove);
    this.element.addEventListener("pointerup", this.handleUp);
    this.element.addEventListener("pointercancel", this.handleCancel);
    this.element.addEventListener("lostpointercapture", this.handleCancel);
    this.win?.addEventListener("blur", this.handleBlur);
    this.doc?.addEventListener("visibilitychange", this.handleVisibilityChange);
  }

  private readonly handleDown: EventListener = (rawEv: Event): void => {
    if (this.disposed) return;
    const ev = readPointerEvent(rawEv);
    if (!ev || this.opts.shouldIgnoreTarget?.(ev.target)) return;
    if (ev.pointerType === "touch") this.touchObserved = true;
    const rect = this.element.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    if (this.opts.capturePointers !== false && ev.pointerType !== "mouse") {
      try { this.element.setPointerCapture?.(ev.pointerId); } catch { /* synthetic event */ }
    }
    const pt: TrackedPointer = {
      id: ev.pointerId, pointerType: ev.pointerType,
      startX: x, startY: y, x, y, prevX: x, prevY: y,
      button: ev.button, buttons: ev.buttons,
    };
    this.active.set(ev.pointerId, pt);
    this.opts.onDown?.(pt, rect.width, rect.height);
  };

  private readonly handleMove: EventListener = (rawEv: Event): void => {
    if (this.disposed) return;
    const ev = readPointerEvent(rawEv);
    if (!ev) return;
    const cur = this.active.get(ev.pointerId);
    if (!cur) return;
    const rect = this.element.getBoundingClientRect();
    const next: TrackedPointer = {
      ...cur, prevX: cur.x, prevY: cur.y,
      x: ev.clientX - rect.left, y: ev.clientY - rect.top, buttons: ev.buttons,
    };
    this.active.set(ev.pointerId, next);
    this.opts.onMove?.(next, rect.width, rect.height);
  };

  private readonly handleUp: EventListener = (rawEv: Event): void => {
    if (this.disposed) return;
    const ev = readPointerEvent(rawEv);
    if (!ev) return;
    const cur = this.active.get(ev.pointerId);
    if (!cur) return;
    this.active.delete(ev.pointerId);
    this.opts.onUp?.(cur);
  };

  private readonly handleCancel: EventListener = (rawEv: Event): void => {
    if (this.disposed) return;
    const ev = readPointerEvent(rawEv);
    if (!ev) {
      this.reset();
      return;
    }
    const cur = this.active.get(ev.pointerId);
    if (!cur) return;
    this.active.delete(ev.pointerId);
    this.opts.onCancel?.(cur);
  };

  private readonly handleBlur: EventListener = (): void => {
    this.reset();
  };

  private readonly handleVisibilityChange: EventListener = (): void => {
    if (this.doc?.hidden === true) this.reset();
  };

  get(pointerId: number): TrackedPointer | undefined {
    return this.active.get(pointerId);
  }

  getActive(): readonly TrackedPointer[] {
    return Array.from(this.active.values());
  }

  activeCount(): number {
    return this.active.size;
  }

  hasTouchObserved(): boolean {
    return this.touchObserved;
  }

  reset(): void {
    if (this.active.size === 0) return;
    const cancelled = Array.from(this.active.values());
    this.active.clear();
    for (const pt of cancelled) {
      this.opts.onCancel?.(pt);
    }
    this.opts.onReset?.();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.active.clear();
    this.element.removeEventListener("pointerdown", this.handleDown);
    this.element.removeEventListener("pointermove", this.handleMove);
    this.element.removeEventListener("pointerup", this.handleUp);
    this.element.removeEventListener("pointercancel", this.handleCancel);
    this.element.removeEventListener("lostpointercapture", this.handleCancel);
    this.win?.removeEventListener("blur", this.handleBlur);
    this.doc?.removeEventListener("visibilitychange", this.handleVisibilityChange);
  }
}
