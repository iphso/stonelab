// Wildfire in the real app: screenshots over time + frame-time hitches.
//   node scripts/wildfire-look.mjs [--secs=60] [--every=10] [--tag=a]
import { mkdirSync } from "node:fs";
import { launchGpuBrowser } from "webgpu-compute-kit/bench-runner";
const args = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
const base = args.url ?? "http://localhost:5195/";
const secs = Number(args.secs ?? 60), every = Number(args.every ?? 10), tag = args.tag ?? "a";
mkdirSync("snapshots", { recursive: true });
const { browser } = await launchGpuBrowser({ probeUrl: base });
const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 800 });
const errors = [];
page.on("console", (m) => { const t = m.text(); if (m.type() === "error" || m.type() === "warning") errors.push(t); else if (/window|hitch/.test(t)) console.log("  [page]", t); });
page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
await page.goto(`${base}?scene=${args.scene ?? "wildfire"}&debugWindow&res=${args.res ?? 96}`);
await page.evaluate(() => {
  window.__ft = []; let last = performance.now();
  new PerformanceObserver((l) => { for (const e of l.getEntries()) console.log(`hitch longtask ${e.duration.toFixed(0)} ms`); }).observe({ entryTypes: ["longtask"] });
  const f = (t) => { window.__ft.push(t - last); if (t - last > 50) console.log(`hitch frame ${(t - last).toFixed(0)} ms at ${(t / 1000).toFixed(2)} s`); last = t; requestAnimationFrame(f); }; requestAnimationFrame(f);
});
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
for (let s = every; s <= secs; s += every) {
  await wait(every * 1000);
  const ft = await page.evaluate(() => { const a = window.__ft ?? []; window.__ft = []; return a; });
  const sorted = [...ft].sort((a, b) => a - b);
  const hitches = ft.filter((x) => x > 50).map((x) => x.toFixed(0));
  console.log(`t=${s}s frames ${ft.length} median ${sorted[sorted.length >> 1]?.toFixed(1)} ms p99 ${sorted[Math.floor(sorted.length * 0.99)]?.toFixed(1)} hitches>50ms [${hitches.join(",")}] |`, await page.$eval("#status", (e) => e.textContent));
  const pc = await page.evaluate(() => __crucible.pacer?.());
  if (pc) console.log(`    pacer: slices ${pc.sliceMs.map((x) => x.toFixed(2)).join("/")} ms, other ${pc.otherMs.toFixed(2)} ms, sim rate ${pc.rate.toFixed(2)}`);
  await page.screenshot({ path: `snapshots/wild-${tag}-${s}.png` });
  if ("top" in args) {
    const prev = await page.evaluate((args) => { const c = __crucible.camera(), b = __crucible.solver().bounds; const prev = { t: [...c.target], y: c.yaw, p: c.pitch, d: c.distance };
      c.target = [(b.lo[0] + b.hi[0]) / 2, 0, (b.lo[2] + b.hi[2]) / 2]; c.pitch = 1.45; c.distance = Number(args.dist ?? 40); return prev; }, args);
    await wait(400);
    await page.screenshot({ path: `snapshots/wild-${tag}-${s}-top.png` });
    await page.evaluate((p) => { const c = __crucible.camera(); c.target = p.t; c.yaw = p.y; c.pitch = p.p; c.distance = p.d; }, prev);
  }
}
if ("hose" in args) {
  // hold the hose on the fire from the default view, and from close in
  await page.keyboard.press("9");
  const [hx, hy] = (args.hose === undefined ? "560,560" : args.hose).split(",").map(Number);
  await page.mouse.move(hx, hy); await page.mouse.down();
  for (const k of [0.6, 1.5, 3]) { await wait(k === 0.6 ? 600 : 900); await page.screenshot({ path: `snapshots/wild-${tag}-hose-${k}.png` }); }
  await page.mouse.up();
}
console.log(errors.length ? `errors:\n${errors.slice(0, 10).join("\n")}` : "no console errors");
await browser.close();
