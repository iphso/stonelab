// Exports a scene as a game flipbook (premultiplied RGBA PNG atlas), in Node (Dawn):
//   npm run flipbook -- [--scene=campfire] [--res=96] [--warmup=3] [--cols=8] [--rows=8]
//                       [--tile=256] [--interval=0.0667] [--out=snapshots] [--yaw --pitch --distance --target-y]
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { captureFlipbook } from "@stonelab/render/fire/flipbook";
import { applyScene, cameraFor, createFire, FireDirector } from "../src/setup.js";
import { isSceneKey, SCENES, type Scene } from "../src/scenes.js";
import { nodeDevice, parseArgs, png } from "./common.js";

const args = parseArgs();
const key = typeof args.scene === "string" ? args.scene : "campfire";
if (!isSceneKey(key)) throw new Error(`unknown scene ${key}`);
const device = await nodeDevice();
const { sim, solver, renderer } = await createFire(device, Number(args.res ?? 96), (SCENES[key] as Scene).domain);
const director = new FireDirector();
director.load(solver, applyScene(renderer, key));
const warmup = Number(args.warmup ?? 3);
for (let t = 0; t < warmup; t += 1 / 60) {
  const enc = device.createCommandEncoder();
  director.update(solver, 1 / 60);
  sim.step(enc, 1 / 60);
  device.queue.submit([enc.finish()]);
}
const camera = cameraFor(solver.grid.size);
if (args.yaw) camera.yaw = Number(args.yaw);
if (args.pitch) camera.pitch = Number(args.pitch);
if (args.distance) camera.distance = Number(args.distance);
if (args["target-y"]) camera.target = [camera.target[0], Number(args["target-y"]), camera.target[2]];
const cols = Number(args.cols ?? 8), rows = Number(args.rows ?? 8), tile = Number(args.tile ?? 256);
const t0 = performance.now();
const fb = await captureFlipbook(device, renderer, (s, dt) => director.update(s, dt), {
  cols, rows, tile, interval: Number(args.interval ?? 1 / 15), viewProj: camera.viewProj(1), eye: camera.eye,
  onProgress: (f, n) => { if (f % 16 === 0 || f === n) console.log(`frame ${f}/${n}`); },
});
const out = typeof args.out === "string" ? args.out : "snapshots";
mkdirSync(out, { recursive: true });
const file = join(out, `${key}-flipbook-${cols}x${rows}.png`);
writeFileSync(file, png(fb.rgba, fb.width, fb.height));
console.log(`${file}  ${fb.width}x${fb.height}, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
