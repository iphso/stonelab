// Renders the hero's opening seconds to a video in Node (Dawn), at a detail no GPU draws live:
// the same scene, speed, look, spray and camera move as the live hero (hero.ts, hero-camera.ts),
// so the page can play the video first and fade onto the live picture at its end.
//
//   npm run hero:video -- [--out=hero-intro.mp4] [--seconds=4.4] [--detail=2.5] [--size=1920x1080]
//                         [--supersample=2] [--fps=60] [--speed=0.5] [--shift=0.18] [--look=sunset]
//                         [--spray=neural|sprites] [--drops=0.5] [--drop-size=0.5] [--sun=3] [--crf=18]
//                         [--webm] [--gpu=auto]
//
// --seconds is simulated time (the move's own length by default); the video lasts seconds / speed.
// Frames go straight to ffmpeg (H.264, yuv420p, faststart); --webm writes a VP9 WebM beside it too.
import { FfmpegSink, TextureReader } from "@stonelab/render/cinema/node";
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import { isLookKey, LOOKS, type LookKey } from "@stonelab/render/liquid/looks";
import { createSimulation, defaultCamera, domainOf } from "@stonelab/physics/liquid/setup";
import { SCENES } from "@stonelab/physics/liquid/scene";
import { frameShiftOffset, OPENING_MOVE_SECONDS, placeOnMove } from "../src/hero-camera.js";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const num = (key: string, fallback: number) => (typeof args[key] === "string" ? Number(args[key]) : fallback);
const out = typeof args.out === "string" ? args.out : "hero-intro.mp4";
const seconds = num("seconds", OPENING_MOVE_SECONDS);
const detail = num("detail", 2.5);
const [width, height] = (typeof args.size === "string" ? args.size : "1920x1080").split("x").map(Number) as [number, number];
const supersample = num("supersample", 2);
const fps = num("fps", 60);
const speed = num("speed", 0.5);
const shift = num("shift", 0.18);
const crf = num("crf", 18);
const lookKey: LookKey = isLookKey(args.look as string) ? (args.look as LookKey) : "sunset";
const [W, H] = [width * supersample, height * supersample];
const aspect = width / height;

const device = await nodeDevice();
const res = Math.round(SCENES.dambreak.build().cellsPerMeter * detail);
const { solver, scene } = createSimulation(device, "dambreak", { res });
const renderer = new LiquidRenderer(device, "rgba8unorm", solver, scene.glass, { look: LOOKS[lookKey] });
renderer.sprayMode = args.spray === "sprites" ? "sprites" : "neural";
if (renderer.spraySettings) {
  renderer.spraySettings.droplets = num("drops", 0.5);
  renderer.spraySettings.size = num("drop-size", 0.5);
  renderer.spraySettings.sunBoost = num("sun", 3);
}
await renderer.ready;
const domain = domainOf(solver);
const camera = defaultCamera(domain, scene.view);
const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
const reader = new TextureReader(device, W, H);
const frames = Math.round((seconds / speed) * fps);
console.log(`dam break at ${res} cells/m: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, ${solver.numParticles} particles; ${frames} frames at ${width}x${height} (drawn at ${W}x${H}) -> ${out}`);

const sink = new FfmpegSink({ out, width, height, inputWidth: W, inputHeight: H, fps, crf, webm: !!args.webm });
const started = performance.now();
let steps = 0;
for (let frame = 0; frame < frames; frame++) {
  if (frame > 0) steps += await solver.advanceFrameExact(speed / fps);
  placeOnMove(camera, domain, solver.simTime);
  const base = [...camera.target] as [number, number, number];
  const o = frameShiftOffset(camera, aspect, shift);
  camera.target = [base[0] + o[0], base[1] + o[1], base[2] + o[2]];
  renderer.render({ getCurrentTexture: () => target }, camera, aspect);
  camera.target = base;
  await sink.add(await reader.read(target));
  if (frame % fps === 0 || frame === frames - 1) {
    const elapsed = (performance.now() - started) / 1000;
    console.log(`frame ${frame + 1}/${frames}  t = ${solver.simTime.toFixed(2)} s  ${steps} steps  ${elapsed.toFixed(0)} s elapsed, ~${((elapsed / (frame + 1)) * (frames - frame - 1)).toFixed(0)} s left`);
  }
}
for (const file of await sink.finish()) console.log(`wrote ${file}`);
reader.destroy();
renderer.destroy();
solver.destroy();
device.destroy();
