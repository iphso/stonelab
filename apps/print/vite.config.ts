import { defineConfig } from "vite";

// PAGE=break.html builds that page alone, for scripts/artifact.mjs.
const page = process.env.PAGE;
export default defineConfig({
  server: { fs: { strict: false } },
  build: { rollupOptions: { input: page ?? ["index.html", "break.html", "design.html"] }, outDir: page ? `dist/${page.replace(".html", "")}` : "dist" },
});
