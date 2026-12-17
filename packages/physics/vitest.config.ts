import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    exclude: ["test/heat/gpu/**", "test/neutron/gpu/**", "node_modules/**", "test/plasma/gpu/**", "test/solver3d/gpu/**", "test/coldplate/gpu/**", "test/solid/gpu/**", "test/manufacturing/gpu/**", "test/em/gpu/**", "test/neutrals/gpu/**"],
    environment: "node",
    setupFiles: ["./test/setup.ts"],
  },
});
