// npm run build:lib -> dist-lib/tide-hero.js: the hero (src/hero.ts) as one ES module with
// webgpu-compute-kit bundled in, for vendoring into a site (iph.so's homepage).
import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";

export default defineConfig({
  build: {
    outDir: "dist-lib",
    emptyOutDir: true,
    target: "es2022",
    sourcemap: false,
    lib: {
      entry: fileURLToPath(new URL("./src/hero.ts", import.meta.url)),
      formats: ["es"],
      fileName: () => "tide-hero.js",
    },
    rollupOptions: { output: { inlineDynamicImports: true } },
  },
});
