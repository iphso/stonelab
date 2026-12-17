// npm run build:artifact -> dist-artifact/fire.html
//
// The live app as ONE self-contained HTML file (no separate chunks, nothing fetched): for
// hosts that serve a single page, such as a claude.ai artifact. The host supplies the
// document skeleton, so this emits the page's <title>, <style> and body content plus one
// inline module script.

import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { build } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const tmp = `${root}/dist-artifact/.build`;
rmSync(tmp, { recursive: true, force: true });
await build({
  root,
  logLevel: "warn",
  build: {
    outDir: tmp,
    emptyOutDir: true,
    modulePreload: false,
    // Readable output: the page is small either way.
    minify: false,
    rollupOptions: { input: `${root}/index.html`, output: { inlineDynamicImports: true } },
  },
});

const html = readFileSync(`${tmp}/index.html`, "utf8");
const scriptSrc = html.match(/<script type="module"[^>]*src="\/([^"]+)"[^>]*><\/script>/)?.[1];
if (!scriptSrc) throw new Error("no module script in the built index.html");
const code = readFileSync(`${tmp}/${scriptSrc}`, "utf8").replace(/<\/script/gi, "<\\/script");
const styles = [...html.matchAll(/<style>[\s\S]*?<\/style>/g)].map((m) => m[0]).join("\n");
const body = html.match(/<body>([\s\S]*)<\/body>/)?.[1];
if (!body) throw new Error("no body in the built index.html");

const page = `<title>Crucible Fire</title>
${styles}
${body.trim()}
<script type="module">
${code}
</script>
`;
mkdirSync(`${root}/dist-artifact`, { recursive: true });
writeFileSync(`${root}/dist-artifact/fire.html`, page);
rmSync(tmp, { recursive: true, force: true });
console.log(`dist-artifact/fire.html: ${(page.length / 1024).toFixed(0)} KB`);
