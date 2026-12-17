// npm run build:lib -> dist-lib/: tide-hero.js (vite, see vite.lib.config.ts), its types, and
// a package.json, so the folder can be copied whole into a site's vendor/ directory and
// installed as a file: dependency.
import { copyFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { build } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
await build({ root, configFile: `${root}/vite.lib.config.ts`, logLevel: "warn" });
copyFileSync(`${root}/lib/tide-hero.d.ts`, `${root}/dist-lib/tide-hero.d.ts`);
writeFileSync(
  `${root}/dist-lib/package.json`,
  JSON.stringify(
    {
      name: "tide-hero",
      version: "0.0.1",
      description:
        "Tide (real-time ST-FLIP liquid in WebGPU) as an embeddable hero. Pre-built copy: dist only, no build/test tooling -- the source is src/hero.ts in the Tide repo. Re-sync by running npm run build:lib there and copying dist-lib/ over.",
      type: "module",
      main: "tide-hero.js",
      module: "tide-hero.js",
      types: "tide-hero.d.ts",
      exports: { ".": { import: "./tide-hero.js", types: "./tide-hero.d.ts" } },
      sideEffects: false,
    },
    null,
    2,
  ) + "\n",
);
console.log("dist-lib/: tide-hero.js, tide-hero.d.ts, package.json");
