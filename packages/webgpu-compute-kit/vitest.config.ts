import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    // Real-GPU tests need a WebGPU device: npm run test:gpu.
    exclude: ["test/gpu/**", "node_modules/**"],
    environment: "node",
    setupFiles: ["./test/setup.ts"],
  },
});
