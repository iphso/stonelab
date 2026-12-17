import { defineConfig } from "vitest/config";

// Solver3D on a real GPU, in Node (Dawn via the kit's node-gpu entry point): MGPCG, projection,
// the Poiseuille steady state, scalar boundedness. Skipped without a GPU. `npm run test:gpu3d`.
export default defineConfig({
  test: {
    include: ["test/solver3d/gpu/**/*.test.ts"],
    environment: "node",
    setupFiles: ["./test/solver3d/gpu/setup.ts"],
    testTimeout: 120_000,
    fileParallelism: false,
  },
});
