// npm run test:browser [-- --app=fire,water] [--only=campfire] [--out=dir] [--dev]
//
// Every app, page and scene in the system Chrome on the hardware GPU. Each app is built for
// production and served from that build (--dev: from Vite's dev server instead), then every page
// must: get a hardware adapter, load without page, console or WebGPU errors or failed requests, draw something
// (not a blank canvas), and, where it simulates, keep changing. Pages that solve on demand are
// solved. Screenshots and results.json go to --out (default: a temp directory).
// Needs a DISPLAY on Linux (see the kit's bench/runner.mjs); not run in CI, which has no GPU.
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build, createServer, preview } from "vite";
import { launchGpuBrowser } from "webgpu-compute-kit/bench-runner";

const root = fileURLToPath(new URL("..", import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).map((a) => { const [k, ...v] = a.replace(/^--/, "").split("="); return [k, v.length ? v.join("=") : true]; }));
const list = (s) => (typeof s === "string" ? s.split(",") : null);
const out = typeof args.out === "string" ? resolve(args.out) : mkdtempSync(join(tmpdir(), "stonelab-browser-"));
mkdirSync(out, { recursive: true });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const text = (page, sel) => page.$eval(sel, (e) => e.textContent.trim()).catch(() => "");
/** Waits until the status line matches; throws with what it said instead. */
const until = async (page, sel, re, ms) => {
  const t0 = Date.now();
  for (;;) {
    const s = await text(page, sel);
    if (re.test(s)) return s;
    if (Date.now() - t0 > ms) throw new Error(`after ${ms / 1000} s ${sel} still says "${s.slice(0, 200)}"`);
    await wait(500);
  }
};
const click = (page, sel) => page.$eval(sel, (e) => e.click());

/** Pages per app: moving = the canvas must keep changing; status = its status line; ready = a run's done text. */
const solvePlate = async (page) => {
  await click(page, "#run");
  await page.waitForFunction(() => document.getElementById("run").textContent === "Solve", { timeout: 900_000, polling: 500 });
  const s = await page.$eval("#status", (e) => [e.className, e.textContent]);
  if (/err/.test(s[0]) || (await page.$eval("#out", (e) => e.classList.contains("hidden")))) throw new Error(`no solution: ${s[1]}`);
  return (await text(page, "#tiles")).replace(/\s+/g, " ");
};
const example = (id) => async (page) => {
  await click(page, "#tabImport");
  await click(page, id);
  await until(page, "#status", /choose an inlet/, 120_000);
  await wait(500);
  return solvePlate(page);
};
const APPS = {
  fire: async (load) => Object.keys((await load("/src/scenes.ts")).SCENES).map((k) => ({ name: k, url: `/?scene=${k}`, status: "#status", moving: true })),
  water: async (load) => [
    ...Object.entries((await load("@stonelab/physics/liquid/scene")).SCENES).filter(([, s]) => !s.offline).map(([k]) => k).map((k) => ({ name: k, url: `/?scene=${k}`, status: "#status", moving: k !== "pool" && k !== "calm" })),
    { name: "hero", url: "/hero.html?scene=dambreak&replay=1", status: "#status", moving: true },
  ],
  twofluid: async () => ["jet", "dambreak", "splash"].map((k) => ({ name: k, url: `/?scene=${k}`, status: "#stats", moving: true })),
  heat: async () => [
    { name: "wave", url: "/", status: "#status", moving: true },
    { name: "microwave", url: "/microwave.html", status: "#status", moving: false },
    { name: "microwave-live", url: "/microwave.html", status: "#status", moving: true, act: (page) => click(page, "#heatFromLive") },
    { name: "slab", url: "/slab.html", status: "#status", moving: true },
  ],
  coldplate: async () => [
    { name: "plate", url: "/", status: "#status", act: solvePlate },
    { name: "import-channels", url: "/", status: "#status", act: example("#exChannels") },
    { name: "import-pins", url: "/", status: "#status", act: example("#exPins") },
  ],
  print: async () => [
    { name: "compare", url: "/", status: "#status", act: (page) => until(page, "#status", /^Solved/, 900_000) },
    { name: "break", url: "/break.html", status: "#status", moving: true, act: async (page) => { await wait(3000); if (/^Pull/.test(await text(page, "#go"))) await click(page, "#go"); /* (it may have started by itself) */ await until(page, "#status", /(0\.\d*[1-9]\d*|[1-9][\d.]*) mm/, 300_000); } },
    { name: "design", url: "/design.html", status: "#status", moving: true, act: async (page) => { await wait(3000); if (/^Break/.test(await text(page, "#go"))) await click(page, "#go"); /* (it may have started by itself) */ await until(page, "#status", /(0\.\d*[1-9]\d*|[1-9][\d.]*) mm/, 300_000); } },
  ],
};

/** Contrast of a screenshot, and how much of it differs from an earlier one (decoded in the browser). */
const compare = (scratch, a, b) => scratch.evaluate(async (a, b) => {
  const px = async (s) => {
    const i = new Image(); i.src = "data:image/png;base64," + s; await i.decode();
    const c = new OffscreenCanvas(i.width, i.height).getContext("2d"); c.drawImage(i, 0, 0);
    return c.getImageData(0, 0, i.width, i.height).data;
  };
  const p = await px(a), q = await px(b);
  let n = 0, m = 0, s = 0, moved = 0;
  for (let i = 0; i < q.length; i += 4) {
    const v = (q[i] + q[i + 1] + q[i + 2]) / 3; n++; const d = v - m; m += d / n; s += d * (v - m);
    if (Math.abs(p[i] - q[i]) + Math.abs(p[i + 1] - q[i + 1]) + Math.abs(p[i + 2] - q[i + 2]) > 12) moved++;
  }
  return { mean: m, contrast: Math.sqrt(s / n), moved: moved / n };
}, a, b);

const results = [];
let browser = null, scratch, failed = 0;
for (const [app, pages] of Object.entries(APPS)) {
  if (list(args.app) && !list(args.app).includes(app)) continue;
  const appRoot = join(root, "apps", app);
  // (a dev server either way: it loads the scene lists from TypeScript)
  const dev = await createServer({ root: appRoot, logLevel: "error", server: { port: 0, host: "127.0.0.1", hmr: false } });
  await dev.listen();
  let base = `http://127.0.0.1:${dev.httpServer.address().port}`, served = null;
  const todo = (await pages((id) => dev.ssrLoadModule(id))).filter((p) => !list(args.only) || list(args.only).includes(p.name));
  if (!args.dev) {
    const outDir = join(out, "build", app);
    process.chdir(appRoot); // (as npm run build -w does: some configs name their pages relative to it)
    await build({ root: appRoot, logLevel: "error", build: { outDir, emptyOutDir: true } });
    served = await preview({ root: appRoot, logLevel: "error", build: { outDir }, preview: { port: 0, host: "127.0.0.1" } });
    base = `http://127.0.0.1:${served.httpServer.address().port}`;
  }
  for (const p of todo) {
    // A browser each: a page that takes the GPU process down must not fail the ones after it.
    const b = await launchGpuBrowser({ probeUrl: base }), first = !browser;
    browser = b.browser; scratch = await browser.newPage();
    if (first) console.log(`adapter: ${b.adapter.vendor} ${b.adapter.architecture} ${b.adapter.description}, ${await browser.version()}`);
    const page = await browser.newPage(), problems = [], t0 = Date.now();
    await page.setViewport({ width: 1280, height: 800 });
    page.on("console", (m) => { if (/favicon\.ico$/.test(m.location()?.url ?? "")) return; if (m.type() === "error" || (m.type() === "warn" || m.type() === "warning") && /gpu|wgsl|shader|dawn|buffer|pipeline|device/i.test(m.text())) problems.push(`${m.type()}: ${m.text()} ${m.location()?.url ?? ""}`); });
    page.on("pageerror", (e) => problems.push(`page error: ${e.message} ${(e.stack ?? "").split("\n").slice(1, 4).join(" ")}`));
    page.on("requestfailed", (r) => { if (r.failure()?.errorText !== "net::ERR_ABORTED") problems.push(`request failed: ${r.url()} ${r.failure()?.errorText}`); });
    let said = "", shot = null, note = "";
    try {
      await page.goto(base + p.url, { waitUntil: "load", timeout: 120_000 });
      await page.bringToFront();
      const t1 = Date.now();
      for (;;) { // until the page says it is running
        await wait(1000);
        said = await text(page, p.status);
        if (!/compiling|loading|building|starting|…$/i.test(said) || problems.length || Date.now() - t1 > 180_000) break;
      }
      if (p.act) note = (await p.act(page)) ?? "";
      await wait(4000);
      const a = await page.screenshot({ encoding: "base64" });
      await wait(2500);
      const b = await page.screenshot({ encoding: "base64" });
      writeFileSync(join(out, `${app}-${p.name}.png`), atob(b), "latin1");
      shot = await compare(scratch, a, b);
      said = await text(page, p.status);
      if (shot.contrast < 3) problems.push(`blank: contrast ${shot.contrast.toFixed(2)}`);
      if (p.moving && shot.moved < 1e-4) problems.push(`frozen: ${(shot.moved * 100).toFixed(4)}% of pixels changed in 2.5 s`);
      if (/no webgpu|gpu error|device lost|needs webgpu|stopped/i.test(said)) problems.push(`status: ${said}`);
    } catch (e) {
      problems.push(e.message);
      await page.screenshot({ path: join(out, `${app}-${p.name}.png`) }).catch(() => {});
    }
    await browser.close();
    const ok = problems.length === 0;
    if (!ok) failed++;
    results.push({ app, page: p.name, ok, seconds: (Date.now() - t0) / 1000, status: said, note, ...shot, problems: [...new Set(problems)].slice(0, 8) });
    console.log(`${ok ? "ok  " : "FAIL"} ${app}/${p.name} ${((Date.now() - t0) / 1000).toFixed(0)} s, contrast ${shot?.contrast.toFixed(0) ?? "-"}, moved ${shot ? (shot.moved * 100).toFixed(2) : "-"}% | ${(note || said).replace(/\s+/g, " ").slice(0, 160)}`);
    for (const x of results.at(-1).problems) console.log(`     ${x.slice(0, 400)}`);
    writeFileSync(join(out, "results.json"), JSON.stringify(results, null, 1));
  }
  await served?.httpServer.close();
  await dev.close();
}
console.log(`${results.length - failed} of ${results.length} pages pass; screenshots in ${out}`);
process.exit(failed || !results.length ? 1 : 0);
