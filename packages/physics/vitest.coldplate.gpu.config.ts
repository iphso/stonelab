import { defineConfig } from "vitest/config";

// Cold-plate solvers on a real GPU, in Node (Dawn via the kit's node-gpu entry point). Skipped
// without a GPU. `npm run test:gpu:coldplate`.
export default defineConfig({
  test: {
    include: ["test/coldplate/gpu/**/*.test.ts"],
    environment: "node",
    setupFiles: ["./test/coldplate/gpu/setup.ts"],
    testTimeout: 300_000,
    fileParallelism: false,
  },
});
