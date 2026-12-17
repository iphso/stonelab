import { defineConfig } from "vitest/config";

// The diffuse kernel, HeatSolver and FdtdSolver on a real GPU, in Node (Dawn via the kit's
// node-gpu entry point). `npm run test:gpu`.
export default defineConfig({
  test: {
    include: ["test/heat/gpu/**/*.test.ts", "test/neutron/gpu/**/*.test.ts", "test/plasma/gpu/**/*.test.ts", "test/em/gpu/**/*.test.ts", "test/neutrals/gpu/**/*.test.ts"],
    environment: "node",
    setupFiles: ["./test/heat/gpu/setup.ts"],
    testTimeout: 60_000,
    fileParallelism: false,
  },
});
