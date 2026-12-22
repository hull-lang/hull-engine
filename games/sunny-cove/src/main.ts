// Browser entry point for Sunny Cove proof game (clear_day sky, calm ocean, floating buoy, 3D OBB pier, GPU particles).

import { createGpuContext, type GpuContext } from "@hull-lang/sdk";
import { createFixedStepAccumulator } from "../../../core/host/fixed_step";
import { KeyboardState } from "../../../core/host/input_devices";
import { instantiateHullProgram } from "../../../core/host/runtime";
import * as coveMod from "../cove.hull?wasm";
import { createCoveRenderer, type CoveRenderer } from "./render.ts";

export interface MountSunnyCoveOptions {
  readonly seed?: number;
  readonly msaaCount?: 1 | 4;
  readonly showDebugLines?: boolean;
  readonly signal?: AbortSignal;
}

export interface MountedSunnyCove {
  readonly gpu: GpuContext;
  readonly renderer: CoveRenderer;
  dispose(): void;
}

export async function mountSunnyCove(
  canvas: HTMLCanvasElement,
  opts: MountSunnyCoveOptions = {},
): Promise<MountedSunnyCove> {
  const gpu = await createGpuContext(canvas, opts.signal !== undefined ? { signal: opts.signal } : {});
  const prog = await instantiateHullProgram(coveMod);
  const accum = createFixedStepAccumulator({ hz: 60, maxSubsteps: 4 });
  prog.actions.reset_cove((opts.seed ?? 42) >>> 0, accum.fixedDt);

  const initialSize = gpu.resize();
  let renderer: CoveRenderer;
  try {
    renderer = createCoveRenderer({
      device: gpu.device,
      targetFormat: gpu.outputFormat,
      width: initialSize.width,
      height: initialSize.height,
      ...(opts.msaaCount !== undefined ? { msaaCount: opts.msaaCount } : {}),
      ...(opts.showDebugLines !== undefined ? { showDebugLines: opts.showDebugLines } : {}),
    });
  } catch (err) {
    prog.dispose();
    gpu.dispose();
    throw err;
  }

  const keyboard = new KeyboardState({
    preventDefaultCodes: ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"],
  });

  let rafId = 0;
  let lastMs = performance.now();
  let disposed = false;

  const frame = (nowMs: number): void => {
    if (disposed || opts.signal?.aborted) return;
    const dtSec = Math.min(Math.max((nowMs - lastMs) * 0.001, 0), 0.1);
    lastMs = nowMs;

    const tx = keyboard.axis(["KeyA", "ArrowLeft"], ["KeyD", "ArrowRight"]);
    const tz = keyboard.axis(["KeyS", "ArrowDown"], ["KeyW", "ArrowUp"]);
    prog.actions.set_buoy_input(tx, tz);
    accum.step(dtSec, () => {
      prog.actions.step_tick();
    });

    const sz = gpu.resize();
    renderer.renderFrame(prog, gpu.getCurrentView(), sz.width, sz.height, { dt: dtSec });
    rafId = requestAnimationFrame(frame);
  };

  rafId = requestAnimationFrame(frame);

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    cancelAnimationFrame(rafId);
    keyboard.dispose();
    renderer.dispose();
    prog.dispose();
    gpu.dispose();
  };

  if (opts.signal) {
    if (opts.signal.aborted) dispose();
    else opts.signal.addEventListener("abort", dispose, { once: true });
  }

  return { gpu, renderer, dispose };
}
