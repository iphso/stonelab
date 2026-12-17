// Renders a fire scene to PNG stills in Node (Dawn), for looking at the renderer without a browser.
//   npm run snapshot -- [--scene=campfire] [--res=64] [--times=1,2,4] [--size=960x720] [--out=snapshots]
//                       [--variants=k:v,..;k:v,..]  [--yaw=0.6 --pitch=0.25 --distance=6 --target-y=0.2]
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { HdrPost } from "@stonelab/render/post/post";
import { FireRenderer } from "@stonelab/render/fire/renderer";
import { applyScene, cameraFor, createFire, FireDirector } from "../src/setup.js";
import { isSceneKey, SCENES, type Scene } from "../src/scenes.js";
import { TextureReader } from "@stonelab/render/cinema";
import { nodeDevice, parseArgs, png } from "./common.js";

const args = parseArgs();
const sceneKey = typeof args.scene === "string" ? args.scene : "campfire";
if (!isSceneKey(sceneKey)) throw new Error(`unknown scene ${sceneKey}`);
const res = Number(args.res ?? 64);
const times = (typeof args.times === "string" ? args.times : "1,2,4").split(",").map(Number);
const [width, height] = (typeof args.size === "string" ? args.size : "960x720").split("x").map(Number) as [number, number];
const out = typeof args.out === "string" ? args.out : "snapshots";
mkdirSync(out, { recursive: true });

const device = await nodeDevice();
const { sim, solver, renderer } = await createFire(device, res, (SCENES[sceneKey] as Scene).domain, args.dense !== undefined ? { sparse: false } : {});
const errors = await FireRenderer.checkShaders(device, solver.grid);
if (errors.length) throw new Error(errors.join("\n"));
const scene = applyScene(renderer, sceneKey);
// --hose=x,y,z,vx,vy,vz[,kg/s]: a nozzle (metres, m/s) switched on at --hose-at seconds
const hose = typeof args.hose === "string" ? args.hose.split(",").map(Number) : null;
const hoseAt = Number(args["hose-at"] ?? 0);
const director = new FireDirector();
director.load(solver, scene);
// --look=intensity:0.8,gamma:0.5  --params=vorticity:4  override the scene's settings
const overrides = (s: unknown) => Object.fromEntries((typeof s === "string" ? s.split(",") : []).map((kv) => { const [k, v] = kv.split(":"); return [k!, Number.isNaN(Number(v)) ? v : Number(v)]; }));
Object.assign(renderer.look, overrides(args.look));
Object.assign(solver.params, overrides(args.params));
const tag = typeof args.tag === "string" ? `-${args.tag}` : "";
const camera = cameraFor(solver.grid.size);
if (args.yaw) camera.yaw = Number(args.yaw);
if (args.pitch) camera.pitch = Number(args.pitch);
if (args.distance) camera.distance = Number(args.distance);
if (args["target-y"]) camera.target = [camera.target[0], Number(args["target-y"]), camera.target[2]];
const post = new HdrPost(device, "rgba8unorm");
post.resize(width, height);
const target = device.createTexture({ size: [width, height], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
const reader = new TextureReader(device, width, height);

const dt = 1 / 60;
let t = 0;
const temporal = Number(args.temporal ?? 0.75);
const render = (enc: GPUCommandEncoder) => {
  renderer.encode(enc, post.hdrView, width, height, camera.viewProj(width / height), camera.eye, t);
  post.encode(enc, target.createView(), { exposure: Number(args.exposure ?? 1), autoExposure: args.manual === undefined, dt: 0.25, temporal, bloom: Number(args.bloom ?? 0.04), bloomRadius: 1 });
};
for (const at of times) {
  // the last frames before a still are rendered too, so temporal accumulation and the
  // exposure meter settle the way they do in the app
  const lead = 10;
  while (t < at - 1e-6) {
    const enc = device.createCommandEncoder();
    director.update(solver, dt);
    if (hose && t >= hoseAt && !sim.spray.sources.some((w) => w.kind === "nozzle")) {
      sim.spray.sources.push({ kind: "nozzle", position: [hose[0]!, hose[1]!, hose[2]!], velocity: [hose[3]!, hose[4]!, hose[5]!], spread: 0.08, flow: hose[6] ?? 1.5, dropRadius: 5e-4 });
    }
    sim.step(enc, dt);
    t += dt;
    if (t > at - lead * dt) render(enc);
    device.queue.submit([enc.finish()]);
  }
  // --variants=k:v,k:v;k:v,... renders the same state with each look in turn (A/B a look change)
  const variants = typeof args.variants === "string" ? args.variants.split(";") : [""];
  const base = { ...renderer.look };
  for (const [vi, variant] of variants.entries()) {
    Object.assign(renderer.look, base, overrides(variant));
    // let temporal AA and exposure settle on the variant
    for (let k = 0; k < (variant ? 12 : 0); k++) { const e = device.createCommandEncoder(); render(e); device.queue.submit([e.finish()]); }
    const enc = device.createCommandEncoder();
    render(enc);
    device.queue.submit([enc.finish()]);
    const rgba = await reader.read(target);
    const file = join(out, `${sceneKey}${tag}${variants.length > 1 ? `-v${vi}` : ""}-${at.toFixed(1)}.png`);
    writeFileSync(file, png(rgba, width, height));
    console.log(`${file}  (${scene.label}, t=${at}s${variant ? `, ${variant}` : ""})`);
  }
  Object.assign(renderer.look, base);
}
process.exit(0);

