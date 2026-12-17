import { defineConfig } from "vitest/config";

// Scripts that need a GPU, run by hand:

export default defineConfig({
  test: {
    include: ["scripts/**/*.test.ts"],
    environment: "node",
    
    testTimeout: 300_000,
    fileParallelism: false,
  },
});
