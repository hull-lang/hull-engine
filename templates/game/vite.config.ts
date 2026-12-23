import { hull } from "@hull-lang/vite";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [hull({ check: true })],
  build: {
    target: "es2022",
  },
});
