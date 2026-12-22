// Headless-compatible + browser-compatible entry point for fixture-arena.
// Imports strictly from core/*, @hull-lang/sdk, and local arena modules.

import { createGpuContext, type GpuContext } from "@hull-lang/sdk";
import {
  createFixedStepAccumulator,
  type FixedStepAccumulator,
} from "../../../core/host/fixed_step";
import { KeyboardState } from "../../../core/host/input_devices";
import { createSlabRuntime, instantiateHullProgram, type SlabRuntime } from "../../../core/host/runtime";
import * as arenaMod from "../arena.hull?wasm";
import { ArenaRenderer, createArenaRenderer } from "./render.ts";

export type ArenaProgram = ReturnType<typeof arenaMod.createProgram>;

export interface FixtureArenaSessionOptions {
  readonly seed?: number;
  readonly hz?: number;
  readonly maxSubsteps?: number;
  readonly existingProgram?: ArenaProgram;
}

export interface FixtureArenaSession {
  readonly runtime: SlabRuntime<ArenaProgram>;
  readonly program: ArenaProgram;
  readonly layout: typeof arenaMod.HULL_LAYOUT;
  readonly accumulator: FixedStepAccumulator;
  reset(seed?: number): void;
  setInput(slot: number, ax: number, ay: number, aimYaw: number, buttons: number): void;
  stepTick(): void;
  stepFixed(dtSec: number): number;
  getAlpha(): number;
  dispose(): void;
}

/** Creates a headless-ready deterministic fixture-arena simulation session. */
export function createFixtureArenaSession(
  opts: FixtureArenaSessionOptions = {},
): FixtureArenaSession {
  const initialSeed = (opts.seed ?? 42) >>> 0;
  const hz = opts.hz ?? 60;
  const fixedDt = 1 / hz;
  const runtime = createSlabRuntime<ArenaProgram>(arenaMod, opts.existingProgram);
  const accumulator = createFixedStepAccumulator({
    hz,
    maxSubsteps: opts.maxSubsteps ?? 4,
  });
  let disposed = false;

  runtime.program.actions.reset_arena(initialSeed, fixedDt);

  const reset = (seed = initialSeed): void => {
    if (disposed) return;
    accumulator.reset();
    runtime.program.actions.reset_arena(seed >>> 0, fixedDt);
  };

  const setInput = (
    slot: number,
    ax: number,
    ay: number,
    aimYaw: number,
    buttons: number,
  ): void => {
    if (disposed) return;
    runtime.program.actions.set_input(slot | 0, ax, ay, aimYaw, buttons >>> 0);
  };

  const stepTick = (): void => {
    if (disposed) return;
    runtime.program.actions.step_tick();
  };

  const stepFixed = (dtSec: number): number => {
    if (disposed) return 0;
    return accumulator.step(dtSec, () => {
      runtime.program.actions.step_tick();
    });
  };

  const getAlpha = (): number => accumulator.getAlpha();

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    runtime.dispose();
  };

  return {
    runtime,
    program: runtime.program,
    layout: arenaMod.HULL_LAYOUT,
    accumulator,
    reset,
    setInput,
    stepTick,
    stepFixed,
    getAlpha,
    dispose,
  };
}

export interface MountFixtureArenaOptions {
  readonly seed?: number;
  readonly msaaCount?: 1 | 4;
  readonly showDebugLines?: boolean;
  readonly signal?: AbortSignal;
}

export interface MountedFixtureArena {
  readonly session: FixtureArenaSession;
  readonly gpu: GpuContext;
  readonly renderer: ArenaRenderer;
  dispose(): void;
}

/** Mounts fixture-arena onto a browser HTMLCanvasElement with keyboard control and clean teardown. */
export async function mountFixtureArena(
  canvas: HTMLCanvasElement,
  opts: MountFixtureArenaOptions = {},
): Promise<MountedFixtureArena> {
  const gpuOpts = opts.signal !== undefined ? { signal: opts.signal } : {};
  const gpu = await createGpuContext(canvas, gpuOpts);
  const existingProgram = await instantiateHullProgram(arenaMod);
  const session = createFixtureArenaSession({
    ...(opts.seed !== undefined ? { seed: opts.seed } : {}),
    existingProgram,
  });

  const initialSize = gpu.resize();
  let renderer: ArenaRenderer;
  try {
    const rendererOpts = {
      device: gpu.device,
      targetFormat: gpu.outputFormat,
      width: initialSize.width,
      height: initialSize.height,
      ...(opts.msaaCount !== undefined ? { msaaCount: opts.msaaCount } : {}),
      ...(opts.showDebugLines !== undefined ? { showDebugLines: opts.showDebugLines } : {}),
    };
    renderer = createArenaRenderer(rendererOpts);
  } catch (err) {
    session.dispose();
    gpu.dispose();
    throw err;
  }

  const keyboard = new KeyboardState({
    preventDefaultCodes: ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"],
  });

  let rafId = 0;
  let lastMs = performance.now();
  let disposed = false;

  const frame = (nowMs: number): void => {
    if (disposed || opts.signal?.aborted) return;
    const dtSec = Math.min(Math.max((nowMs - lastMs) * 0.001, 0), 0.1);
    lastMs = nowMs;

    const ax = keyboard.axis(["KeyA", "ArrowLeft"], ["KeyD", "ArrowRight"]);
    const ay = keyboard.axis(["KeyS", "ArrowDown"], ["KeyW", "ArrowUp"]);
    const buttons = keyboard.isDown("Space") ? 1 : 0;
    const aimYaw = ax !== 0 || ay !== 0 ? Math.atan2(ax, ay) : session.program.tables.Bots.yaw[0] ?? 0;

    session.setInput(0, ax, ay, aimYaw, buttons);
    session.stepFixed(dtSec);

    const frameSize = gpu.resize();
    const view = gpu.getCurrentView();
    renderer.renderFrame(session.program, view, frameSize.width, frameSize.height, {
      alpha: session.getAlpha(),
    });
    rafId = requestAnimationFrame(frame);
  };

  rafId = requestAnimationFrame(frame);

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    cancelAnimationFrame(rafId);
    keyboard.dispose();
    renderer.dispose();
    session.dispose();
    gpu.dispose();
  };

  if (opts.signal) {
    if (opts.signal.aborted) {
      dispose();
    } else {
      opts.signal.addEventListener("abort", dispose, { once: true });
    }
  }

  return { session, gpu, renderer, dispose };
}
