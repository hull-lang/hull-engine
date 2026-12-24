// Layer 5 (Host): thin browser host wiring Wasm sim, fixed-step loop, keyboard input, and WebGPU renderer.

import { createFixedStepAccumulator } from "@hull-lang/engine/core/host/fixed_step";
import { KeyboardState } from "@hull-lang/engine/core/host/input_devices";
import { createSlabRuntime } from "@hull-lang/engine/core/host/runtime";
import { createGameCanvasRenderer } from "../render/renderer";
import * as simModule from "../sim/step.hull?wasm";
import { createProgramStreaming, wasmUrl } from "../sim/step.hull?wasm";

const SIM_HZ = 60;
const INITIAL_SEED = 42;
const DEFAULT_HUD = "WASD / Arrows: Move  |  Space: Dash  |  R: Reset";
const PREVENT_KEYS = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"] as const;

export interface GameHostHandle {
  readonly disposed: boolean;
  reset(seed?: number): void;
  dispose(): void;
}

function setHudStatus(text: string): void {
  const status = typeof document !== "undefined" ? document.getElementById("hud-status") : null;
  if (status) status.textContent = text;
}

export async function mountGame(canvas: HTMLCanvasElement): Promise<GameHostHandle> {
  const program = await createProgramStreaming(wasmUrl);
  let runtime: ReturnType<typeof createSlabRuntime<typeof program>> | null = null;
  let keyboard: KeyboardState | null = null;
  let renderer: Awaited<ReturnType<typeof createGameCanvasRenderer>>;
  const accum = createFixedStepAccumulator({ hz: SIM_HZ, maxSubsteps: 4 });
  let disposed = false;
  let halted = false;
  let deviceLost = false;
  let rafId = 0;
  let lastMs = performance.now();

  const stopLoop = (): void => {
    if (rafId !== 0) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  };

  try {
    runtime = createSlabRuntime(simModule, program);
    keyboard = new KeyboardState({
      preventDefaultCodes: PREVENT_KEYS,
      onKeyDown: (ev) => {
        if (ev.code === "KeyR" && !ev.repeat && halted && !deviceLost && !disposed) {
          reset(INITIAL_SEED);
        }
      },
    });
    renderer = await createGameCanvasRenderer(canvas, {
      msaaCount: 4,
      maxDpr: 2,
      onLost: (reason, message) => {
        deviceLost = true;
        halted = true;
        stopLoop();
        const detail = message.length > 0 ? `: ${message}` : "";
        setHudStatus(`WebGPU device lost (${reason})${detail} — reload page`);
      },
      onError: (message) => {
        console.error(`WebGPU uncaptured error: ${message}`);
      },
    });
  } catch (err) {
    keyboard?.dispose();
    if (runtime) runtime.dispose();
    else program.dispose();
    throw err;
  }

  const activeRuntime = runtime;
  const activeKeyboard = keyboard;

  const scheduleNext = (): void => {
    if (!disposed && !halted && rafId === 0) {
      rafId = requestAnimationFrame(frame);
    }
  };

  const reset = (seed = INITIAL_SEED): void => {
    if (disposed || deviceLost) return;
    halted = false;
    activeRuntime.program.actions.reset_game(seed >>> 0, accum.fixedDt);
    accum.reset();
    lastMs = performance.now();
    setHudStatus(DEFAULT_HUD);
    scheduleNext();
  };

  const onResize = (): void => {
    if (!disposed && !deviceLost) renderer.gpuContext?.resize();
  };
  window.addEventListener("resize", onResize);

  const frame = (nowMs: number): void => {
    rafId = 0;
    if (disposed || halted) return;
    const dtSec = Math.min(Math.max((nowMs - lastMs) * 0.001, 0), 0.1);
    lastMs = nowMs;

    if (activeKeyboard.consumePressed("KeyR")) {
      reset(INITIAL_SEED);
      return;
    }

    const ax = activeKeyboard.axis(["KeyA", "ArrowLeft"], ["KeyD", "ArrowRight"]);
    const ay = activeKeyboard.axis(["KeyS", "ArrowDown"], ["KeyW", "ArrowUp"]);
    const dashBit = activeKeyboard.isDown("Space") ? 1 : 0;
    activeRuntime.program.actions.set_player_input(ax, ay, dashBit);

    accum.step(dtSec, () => {
      if (halted) return;
      const stepRes = activeRuntime.safeStep((p) => p.actions.step_game(), "step_game");
      if (!stepRes.ok) {
        halted = true;
        const msg = `Wasm trap at tick ${stepRes.trap.tick}: ${stepRes.trap.message}`;
        console.error(msg);
        setHudStatus(`${msg} — press R to reset`);
      }
    });
    if (halted) return;

    const gpuCtx = renderer.gpuContext;
    if (gpuCtx && !gpuCtx.disposed) {
      const size = gpuCtx.resize();
      renderer.renderFrame(activeRuntime.program, gpuCtx.getCurrentView(), size.width, size.height, {
        alpha: accum.getAlpha(),
      });
    }

    scheduleNext();
  };

  reset(INITIAL_SEED);

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    halted = true;
    stopLoop();
    window.removeEventListener("resize", onResize);
    activeKeyboard.dispose();
    renderer.dispose();
    activeRuntime.dispose();
  };

  return {
    get disposed() {
      return disposed;
    },
    reset,
    dispose,
  };
}

function boot(): void {
  const el = document.getElementById("game-canvas");
  if (!(el instanceof HTMLCanvasElement)) return;
  let activeHost: GameHostHandle | null = null;
  let tornDown = false;

  const cleanup = (): void => {
    if (tornDown) return;
    tornDown = true;
    window.removeEventListener("pagehide", onPageHide);
    activeHost?.dispose();
    activeHost = null;
  };
  const onPageHide = (ev: PageTransitionEvent): void => {
    if (ev.persisted) return;
    cleanup();
  };
  window.addEventListener("pagehide", onPageHide);

  void mountGame(el).then(
    (host) => {
      if (tornDown) {
        host.dispose();
        return;
      }
      activeHost = host;
    },
    (err: unknown) => {
      const msg = err instanceof Error ? err.message : String(err);
      setHudStatus(`WebGPU unavailable: ${msg}`);
    },
  );
}

if (typeof document !== "undefined") {
  boot();
}
