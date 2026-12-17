import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";

export default defineConfig({
  build: {
    lib: {
      entry: {
        index: fileURLToPath(new URL("./src/index.ts", import.meta.url)),
        // WebGPU-free, so the Node benchmark runner can import it.
        "bench-stats": fileURLToPath(new URL("./src/bench-stats.ts", import.meta.url)),
        // The mock GPUDevice, for consumers' unit tests.
        testing: fileURLToPath(new URL("./src/testing.ts", import.meta.url)),
      },
      formats: ["es"],
    },
    outDir: "dist",
    // Leave dependencies to the consumer's bundler so a project that also imports fflate
    // directly ends up with one copy, not two.
    rollupOptions: { external: ["fflate"] },
  },
});
