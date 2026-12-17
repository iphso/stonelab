import { defineConfig } from "vitest/config";

// The FDM print thermal solve on a real GPU, in Node (Dawn via the kit's node-gpu entry point). Skipped
// without a GPU. `npm run test:gpu:manufacturing`.
export default defineConfig({
  test: {
    include: ["test/manufacturing/gpu/**/*.test.ts"],
    environment: "node",
    setupFiles: ["./test/manufacturing/gpu/setup.ts"],
    testTimeout: 300_000,
    fileParallelism: false,
  },
});
