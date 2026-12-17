// A one-page build -> one self-contained file, without the html/head/body tags the host adds.
// PAGE=break.html npx vite build && node scripts/artifact.mjs out.html break
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
const d = new URL(`../dist/${process.argv[3] ?? "index"}/`, import.meta.url).pathname;
const js = readdirSync(d + "assets").filter((f) => f.endsWith(".js"));
if (js.length !== 1) throw new Error("expected one script, got " + js.join(", "));
const code = readFileSync(`${d}assets/${js[0]}`, "utf8").replace(/<\/script/gi, "<\\/script").replace(/<!--/g, "<\\!--");
let h = readFileSync(`${d}${process.argv[3] ?? "index"}.html`, "utf8");
h = h.replace(/<script[^>]*src=[^>]*><\/script>/g, "").replace(/<link[^>]*>/g, "").replace(/<!doctype[^>]*>|<\/?(html|head|body)\b[^>]*>|<meta (charset|name="viewport")[^>]*>/gi, "").trim();
h = h.replace(/\/([\w-]+\.jpg)/g, (_, f) => "data:image/jpeg;base64," + readFileSync(d + f).toString("base64"));
writeFileSync(process.argv[2], h + `\n<script type="module">${code}</script>\n`);
