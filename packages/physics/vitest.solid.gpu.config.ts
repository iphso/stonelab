import { defineConfig } from "vitest/config";

// Solid mechanics on a real GPU, in Node (Dawn via the kit's node-gpu entry point). Skipped
// without a GPU. `npm run test:gpu:solid`.
export default defineConfig({
  test: {
    include: ["test/solid/gpu/**/*.test.ts"],
    environment: "node",
    setupFiles: ["./test/solid/gpu/setup.ts"],
    testTimeout: 300_000,
    fileParallelism: false,
  },
});
