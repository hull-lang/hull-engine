// Shared Hull CLI helper for unit tests using HULL_BIN or @hull-lang/vite's resolver.

import { resolve } from "node:path";
import { resolveHullBin } from "@hull-lang/vite";

export const ENGINE_ROOT = resolve(import.meta.dir, "..");

export function getHullBin(): string {
  return process.env.HULL_BIN ?? resolveHullBin(ENGINE_ROOT);
}

export function runHull(args: readonly string[], cwd: string = ENGINE_ROOT): string {
  const proc = Bun.spawnSync([getHullBin(), ...args], { cwd, stdout: "pipe", stderr: "pipe" });
  if (proc.exitCode !== 0) {
    throw new Error(`hull ${args.join(" ")} failed (${proc.exitCode}): ${proc.stderr.toString()}`);
  }
  return proc.stdout.toString();
}
