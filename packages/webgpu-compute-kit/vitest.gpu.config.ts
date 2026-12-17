import { defineConfig } from "vitest/config";

// Tests that run the kit's WGSL on a real GPU, in Node (Dawn via the `webgpu` package; see
// bench/node-gpu.mjs). `npm run test:gpu`.
export default defineConfig({
  test: {
    include: ["test/gpu/**/*.test.ts"],
    environment: "node",
    setupFiles: ["./test/gpu/setup.ts"],
    testTimeout: 60_000,
    // One GPU device per file; files in parallel would just contend for the same GPU.
    fileParallelism: false,
  },
});
