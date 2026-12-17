// Measures frame-to-frame flicker of the renderer in Node (Dawn), from a fixed camera.
//
//   npm run flicker -- [--scene=lagoon] [--at=2] [--frames=12] [--size=960x540]
//                      [--view=x,y,z,yaw,pitch,distance] [--foam=0] [--dt=1/60] [--jitter=1] [--out=flicker]
//
// Two measurements, both on luminance (0-255):
//  - frozen: the same simulation state drawn --frames times. Any difference at all is the
//    renderer disagreeing with itself (a race, a time-seeded pattern) -- it should be 0.
//  - running: real-time 1/60 s frames. Motion changes a pixel smoothly from frame to frame;
//    flicker reverses it. The second difference |L(t+1) - (L(t) + L(t+2)) / 2| separates the
//    two: near 0 for steady change, large for a pixel that pops and comes back.
// Writes <out>/<scene>-flicker.png: a frame, and beside it the running flicker (white = most).
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import { SCENES, type SceneKey } from "@stonelab/physics/liquid/scene";
import { BENCH_SEED, createSimulation, defaultCamera, domainOf } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs, png } from "./common.js";
import { TextureReader } from "@stonelab/render/cinema";

const args = parseArgs();
const sceneKey = (typeof args.scene === "string" ? args.scene : "lagoon") as SceneKey;
if (!(sceneKey in SCENES)) throw new Error(`unknown scene ${sceneKey}; one of ${Object.keys(SCENES).join(", ")}`);
const at = typeof args.at === "string" ? Number(args.at) : 2;
const frames = typeof args.frames === "string" ? Number(args.frames) : 12;
const [width, height] = (typeof args.size === "string" ? args.size : "960x540").split("x").map(Number) as [number, number];
const frameDt = typeof args.dt === "string" ? 1 / Number(args.dt.replace(/^1\//, "")) : 1 / 60;
const out = typeof args.out === "string" ? args.out : "flicker";

const device = await nodeDevice();
// A fixed seed: runs differ only in what the flags change.
const { solver, scene } = createSimulation(device, sceneKey, { seed: BENCH_SEED, jitter: typeof args.jitter === "string" ? Number(args.jitter) : undefined });
if (args.foam === "0") solver.whitewaterActive = false;
const renderer = new LiquidRenderer(device, "rgba8unorm", solver, scene.glass);
await renderer.ready;
const camera = defaultCamera(domainOf(solver), solver.scene.view);
if (typeof args.view === "string") {
  const [x, y, z, yaw, pitch, distance] = args.view.split(",").map(Number) as [number, number, number, number, number, number];
  camera.setState({ target: [x, y, z], yaw, pitch, distance });
}
const target = device.createTexture({ size: [width, height], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
const reader = new TextureReader(device, width, height);

async function draw(): Promise<{ rgba: Uint8Array; luma: Float32Array }> {
  renderer.render({ getCurrentTexture: () => target }, camera, width / height);
  const rgba = await reader.read(target);
  const luma = new Float32Array(width * height);
  for (let p = 0; p < width * height; p++) luma[p] = 0.2126 * rgba[p * 4]! + 0.7152 * rgba[p * 4 + 1]! + 0.0722 * rgba[p * 4 + 2]!;
  return { rgba, luma };
}

const percentile = (values: Float32Array, q: number) => [...values].sort((a, b) => a - b)[Math.floor(q * (values.length - 1))]!;

while (solver.simTime < at - 1e-6) solver.advanceFrame(Math.min(1 / 60, at - solver.simTime));
console.log(`${sceneKey}: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, ${solver.numParticles} particles, t = ${solver.simTime.toFixed(2)} s`);

// Frozen.
const first = await draw();
const frozen = new Float32Array(width * height);
for (let f = 1; f < frames; f++) {
  const { luma } = await draw();
  for (let i = 0; i < luma.length; i++) frozen[i] = Math.max(frozen[i]!, Math.abs(luma[i]! - first.luma[i]!));
}
const frozenChanged = frozen.reduce((n, v) => n + (v > 0 ? 1 : 0), 0);
console.log(`frozen:  ${((100 * frozenChanged) / frozen.length).toFixed(2)}% of pixels differ between draws, max ${frozen.reduce((m, v) => Math.max(m, v), 0).toFixed(0)}`);

// Running.
const lumas: Float32Array[] = [first.luma];
for (let f = 1; f < frames; f++) {
  solver.advanceFrame(frameDt);
  lumas.push((await draw()).luma);
}
const flicker = new Float32Array(width * height);
const change = new Float32Array(width * height);
for (let f = 0; f + 2 < lumas.length; f++) {
  const [a, b, c] = [lumas[f]!, lumas[f + 1]!, lumas[f + 2]!];
  for (let i = 0; i < flicker.length; i++) {
    flicker[i] = flicker[i]! + Math.abs(b[i]! - 0.5 * (a[i]! + c[i]!)) / (lumas.length - 2);
    change[i] = change[i]! + Math.abs(c[i]! - a[i]!) / 2 / (lumas.length - 2);
  }
}
const mean = (v: Float32Array) => v.reduce((s, x) => s + x, 0) / v.length;
console.log(
  `running: flicker mean ${mean(flicker).toFixed(2)}, p99 ${percentile(flicker, 0.99).toFixed(1)}, ` +
    `${((100 * flicker.reduce((n, v) => n + (v > 8 ? 1 : 0), 0)) / flicker.length).toFixed(2)}% above 8 ` +
    `(steady change per frame: mean ${mean(change).toFixed(2)})`,
);

const sheet = new Uint8Array(width * 2 * height * 4);
for (let y = 0; y < height; y++) {
  sheet.set(first.rgba.subarray(y * width * 4, (y + 1) * width * 4), y * width * 8);
  for (let x = 0; x < width; x++) {
    const v = Math.min(255, Math.round(flicker[y * width + x]! * 8));
    const o = (y * width * 2 + width + x) * 4;
    sheet.set([v, v, v, 255], o);
  }
}
mkdirSync(out, { recursive: true });
const file = join(out, `${sceneKey}-flicker.png`);
writeFileSync(file, png(sheet, width * 2, height));
console.log(`-> ${file}`);
process.exit(0);
