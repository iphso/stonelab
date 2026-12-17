import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";

export default defineConfig({
  server: {
    fs: { strict: false },
  },
  build: {
    rollupOptions: {
      input: {
        main: fileURLToPath(new URL("./index.html", import.meta.url)),
        microwave: fileURLToPath(new URL("./microwave.html", import.meta.url)),
        slab: fileURLToPath(new URL("./slab.html", import.meta.url)),
      },
    },
  },
});
