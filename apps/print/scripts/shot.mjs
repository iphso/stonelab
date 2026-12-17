// Runs the demo on the real GPU and takes screenshots. node scripts/shot.mjs outDir [width height] (dev server on :5199)
import { launchGpuBrowser } from "webgpu-compute-kit/bench-runner";
const out = process.argv[2], W = Number(process.argv[3] ?? 1500), H = Number(process.argv[4] ?? 860);
const { browser: b, adapter } = await launchGpuBrowser({ probeUrl: "http://localhost:5199/" });
console.log(adapter);
const p = await b.newPage(); await p.setViewport({ width: W, height: H });
p.on("console", (m) => { if (["error", "warning"].includes(m.type()) || m.text().startsWith("!")) console.log("console", m.type(), m.text().slice(0, 300)); }); p.on("pageerror", (e) => console.log("pageerror", e.message));
await p.goto("http://localhost:5199/"); 
console.log(await p.evaluate(async () => { const a = await navigator.gpu?.requestAdapter(); return a ? `${a.info.vendor} ${a.info.architecture} fallback=${a.info.isFallbackAdapter}` : "no adapter"; }));
const t = Date.now();
await p.waitForFunction(() => /^Solved/.test(document.getElementById("status").textContent), { timeout: 170000 }).catch((e) => console.log("wait:", e.message));
console.log("status", await p.$eval("#status", (e) => e.textContent), (Date.now() - t) / 1e3, "s"); console.log(await p.$eval("aside", (e) => e.innerText.slice(0, 1800)));
const set = async (id, v) => p.evaluate((id, v) => { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event(e.tagName === "SELECT" ? "change" : "input")); }, id, v);
const shot = async (n) => { await new Promise((r) => setTimeout(r, 400)); await p.screenshot({ path: `${out}/${n}.png` }); };
await set("colour", "angle"); await set("time", "0.55"); await shot("angle"); await set("time", "1"); await set("colour", "stress"); await set("deform", "0.6"); await shot("stress"); await set("view", "design"); await shot("design");
await b.close();
