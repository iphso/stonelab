// Full run of the page on this machine's GPU -> src/stored.json and public/poster.jpg. node scripts/store.mjs url
import { writeFileSync } from "node:fs";
import { launchGpuBrowser } from "webgpu-compute-kit/bench-runner";
const url = process.argv[2], here = new URL("..", import.meta.url).pathname;
const { browser: b } = await launchGpuBrowser({ probeUrl: url });
const p = await b.newPage(); await p.setViewport({ width: 1500, height: 860 });
p.on("pageerror", (e) => console.log("pageerror", e.message));
await p.goto(url);
const set = (id, v) => p.evaluate((id, v) => { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event(e.tagName === "SELECT" ? "change" : "input")); }, id, v);
await p.waitForFunction(() => window.__print?.gpu, { timeout: 30000 });
const info = await p.evaluate(() => window.__print.gpu);
if (info.soft) throw new Error("software GPU: refusing to store from it");
const results = {};
await p.evaluate(() => document.getElementById("all").click());
for (const kind of ["cantilever", "bend3", "tension"]) {
  if (kind !== "cantilever") await set("load", kind);
  await p.waitForFunction(() => /^Solved/.test(document.getElementById("status").textContent) && window.__print.left === 0, { timeout: 280000, polling: 500 });
  results[kind] = await p.evaluate(() => window.__print.parts.map((x) => x.results));
  console.log(kind, await p.$eval("#status", (e) => e.textContent));
  await new Promise((r) => setTimeout(r, 300));
}
for (const k in results) if (results[k].length !== 6 || results[k].some((r) => r.length !== 6)) throw new Error(`incomplete ${k}`);
const parts = await p.evaluate(() => window.__print.parts.map(({ view, results, painted, live, error, ...q }) => q));
writeFileSync(here + "src/stored.json", JSON.stringify({ gpu: process.argv[3] ?? info.name, date: new Date().toLocaleDateString("sv-SE"), parts, results }) + "\n");
await set("colour", "angle"); await new Promise((r) => setTimeout(r, 500));
// A page screenshot: an element screenshot leaves the WebGPU canvas blank.
const r = await p.$eval("#stage", (e) => { const b = e.getBoundingClientRect(); return { x: b.x, y: b.y, width: b.width, height: b.height - 45 }; });
await p.screenshot({ path: here + "public/poster.jpg", type: "jpeg", quality: 72, clip: r, captureBeyondViewport: false });
await b.close();
