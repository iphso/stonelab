// Drives the real app in Chrome on the hardware GPU (an off-screen window, see the kit's
// bench/runner.mjs): loads it, checks for errors, exercises each tool with the mouse, and
// screenshots each stage into snapshots/app-*.png.
//   node scripts/app-check.mjs [--url=http://localhost:5195/] [--scene=campfire] [--res=96]
import { mkdirSync, writeFileSync } from "node:fs";
import { launchGpuBrowser } from "webgpu-compute-kit/bench-runner";

const args = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
const base = args.url ?? "http://localhost:5195/";
const url = `${base}?scene=${args.scene ?? "campfire"}&res=${args.res ?? 96}`;
mkdirSync("snapshots", { recursive: true });
const { browser, adapter } = await launchGpuBrowser({ probeUrl: base });
console.log("adapter:", adapter && `${adapter.vendor} ${adapter.architecture} ${adapter.description}${adapter.software ? " (SOFTWARE)" : ""}`);
const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 800 });
const errors = [];
page.on("console", (m) => { if (m.type() === "error" || m.type() === "warning") errors.push(`${m.type()}: ${m.text()}`); });
page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
await page.goto(url);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const status = () => page.$eval("#status", (e) => e.textContent);
await wait(5000);
console.log("status:", await status());
await page.screenshot({ path: "snapshots/app-1-load.png" });

const tool = async (key) => page.keyboard.press(key);
const dragPath = async (pts, ms = 40) => {
  await page.mouse.move(...pts[0]);
  await page.mouse.down();
  for (const p of pts.slice(1)) { await page.mouse.move(...p, { steps: 4 }); await wait(ms); }
  await page.mouse.up();
};
// torch: sweep the source left and right
await tool("2");
await dragPath([[560, 560], [450, 470], [700, 420], [520, 520], [640, 470]], 120);
await wait(600);
await page.screenshot({ path: "snapshots/app-2-torch.png" });
console.log("after torch:", await status());
// ignite: two fireballs
await tool("3");
await page.mouse.click(420, 600); await wait(200); await page.mouse.click(760, 600);
await wait(900);
await page.screenshot({ path: "snapshots/app-3-ignite.png" });
// ball: drag it into the plume
await tool("4");
await dragPath([[560, 300], [560, 380], [600, 400]], 100);
await wait(1500);
await page.screenshot({ path: "snapshots/app-4-ball.png" });
// wind
await tool("5");
await dragPath([[500, 300], [700, 300]], 60);
await wait(2000);
await page.screenshot({ path: "snapshots/app-5-wind.png" });
// hose: spray across the fire for 3 s, then a bucket (fresh scene, so wind and ball are gone)
await page.keyboard.press("r");
await wait(2500);
await tool("6");
await page.mouse.move(560, 560);
await page.mouse.down();
for (let k = 0; k < 15; k++) { await page.mouse.move(520 + 6 * k, 560, { steps: 2 }); await wait(200); }
await page.screenshot({ path: "snapshots/app-6-hose.png" });
await page.mouse.up();
await tool("7");
await page.mouse.click(600, 580);
await wait(700);
await page.screenshot({ path: "snapshots/app-7-bucket.png" });
// build a fire: the Build scene, more logs and kindling, a strip of grass, then light it
await page.evaluate(() => [...document.querySelectorAll("#panel .scenes button")].find((b) => b.textContent === "Build")?.click());
await wait(3000);
await tool("8"); // grass
await dragPath([[700, 600], [760, 590], [820, 600], [860, 610]], 60);
await tool("6"); // logs
for (const [x, y] of [[520, 600], [560, 610], [540, 590]]) { await page.mouse.click(x, y); await wait(150); }
await tool("7"); // kindling
await page.mouse.click(540, 605);
await wait(500);
await page.screenshot({ path: "snapshots/app-8-built.png" });
await tool("3"); // ignite
await page.mouse.click(540, 605);
await wait(9000);
await page.screenshot({ path: "snapshots/app-9-lit.png" });
console.log("built + lit:", await status());
// plant a tree beside it (the oak, sapling-sized for this box)
await page.keyboard.press("t");
await page.mouse.click(760, 560);
await wait(6000);
await page.screenshot({ path: "snapshots/app-9-tree.png" });
console.log("tree planted:", await status());
// export a flipbook: intercept the download and check a PNG came out
await page.evaluate(() => {
  window.__fb = null;
  HTMLAnchorElement.prototype.click = function () { fetch(this.href).then((r) => r.blob()).then((b) => { window.__fb = { size: b.size, type: b.type, name: this.download }; }); };
  [...document.querySelectorAll("#panel button")].find((b) => b.textContent === "Export flipbook")?.click();
});
await page.waitForFunction(() => window.__fb !== null, { timeout: 120000 });
console.log("flipbook:", JSON.stringify(await page.evaluate(() => window.__fb)));
// objects: the statue scene, drag the knot through the flame, add a sphere, import an OBJ
await page.evaluate(() => [...document.querySelectorAll("#panel .scenes button")].find((b) => b.textContent === "Statue in the plume")?.click());
await wait(4000);
await page.keyboard.press("o");
await dragPath([[640, 330], [560, 330], [500, 360], [600, 330], [700, 320]], 120);
await wait(800);
await page.screenshot({ path: "snapshots/app-10-object.png" });
console.log("object dragged:", await status());
await page.evaluate(() => [...document.querySelectorAll("#panel button")].find((b) => b.textContent === "Sphere")?.click());
await wait(1500);
const objPath = "snapshots/tetra.obj";
writeFileSync(objPath, "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n");
const input = await page.$('#panel input[type="file"]');
await input.uploadFile(objPath);
await wait(2500);
await page.screenshot({ path: "snapshots/app-11-import.png" });
await page.evaluate(() => [...document.querySelectorAll("#panel .scenes button")].find((b) => b.textContent === "Wildfire")?.click());
await page.keyboard.press("1");
for (let k = 0; k < 4; k++) { await wait(8000); console.log(`wildfire +${8 * (k + 1)} s:`, await status()); }
await page.screenshot({ path: "snapshots/app-12-wildfire.png" });
console.log("objects:", await page.evaluate(() => [...document.querySelectorAll("#panel label")].map((l) => l.textContent).filter((t) => /tetra|Sphere|Torus/.test(t)).join(", ")), await status());
// switch to scenes with other boxes (the grid is rebuilt) and back
for (const name of ["Grass fire", "Bonfire", "Campfire"]) {
  await page.evaluate((n) => [...document.querySelectorAll("#panel .scenes button")].find((b) => b.textContent === n)?.click(), name);
  await wait(4000);
  await page.screenshot({ path: `snapshots/app-scene-${name.replace(" ", "")}.png` });
  console.log(`${name}:`, await status());
}
console.log("final:", await status());
const fpsSamples = [];
for (let i = 0; i < 4; i++) { await wait(600); fpsSamples.push(await status()); }
console.log(fpsSamples.join("\n"));
console.log(errors.length ? `errors:\n${errors.slice(0, 20).join("\n")}` : "no console errors");
await browser.close();
process.exit(errors.some((e) => !e.startsWith("warning")) ? 1 : 0);
