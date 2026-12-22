import { resolve } from "node:path";
import { hull } from "@hull-lang/vite";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [
    hull({
      hullBin: process.env.HULL_BIN || resolve(process.cwd(), "../hull/zig-out/bin/hull"),
      check: true,
      dts: false,
    }),
  ],
  build: {
    outDir: "dist/app",
    emptyOutDir: true,
    target: "es2022",
  },
});
