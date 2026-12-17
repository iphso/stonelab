// Steps a roaming scene's wakes (wakes.ts) and prints each level's largest |eta| per frame:
//   npm run wake-check -- [--frames=120] [--stone=x,z,r,d] [--boat=radius] [--no-force] [--one-way] [--stir=s]
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import { LOOKS } from "@stonelab/render/liquid/looks";
import { createSimulation, defaultCamera, domainOf } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const frames = typeof args.frames === "string" ? Number(args.frames) : 120;
const device = await nodeDevice();
const { solver, scene } = createSimulation(device, "ocean", {});
const renderer = new LiquidRenderer(device, "rgba8unorm", solver, scene.glass, { look: LOOKS.ocean });
await renderer.ready;
const wakes = renderer.wakes!;
wakes.forcing = !args["no-force"];
wakes.feedback = !args["one-way"];
if (typeof args.stone === "string") {
  const [x, z, r, d] = args.stone.split(",").map(Number) as [number, number, number, number];
  wakes.drop(x, z, r, d);
}
if (typeof args.boat === "string") {
  const d = domainOf(solver);
  wakes.boat = { centre: [d[0] / 2, d[2] / 2], radius: Number(args.boat), speed: 6, length: 8, beam: 2.6, draft: 0.5 };
}
const camera = defaultCamera(domainOf(solver), scene.view, true);
const target = device.createTexture({ size: [64, 64], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });
const stir = typeof args.stir === "string" ? Number(args.stir) : 0;
for (let f = 0; f < frames; f++) {
  if (stir > 0) {
    const d = domainOf(solver);
    const a = 2.5 * solver.simTime;
    solver.hand =
      solver.simTime < stir
        ? { position: [d[0] / 2 + 0.5 * Math.cos(a), scene.sea!.level - 0.05, d[2] / 2 + 0.5 * Math.sin(a)], velocity: [-1.25 * Math.sin(a), 0, 1.25 * Math.cos(a)], radius: 0.16, strength: 0.35 }
        : { ...solver.hand, strength: 0 };
  }
  solver.advanceFrame(1 / 60);
  renderer.render({ getCurrentTexture: () => target }, camera, 1);
  const e = await wakes.extremes();
  if (f % Math.max(1, Math.floor(frames / 30)) === 0 || f === frames - 1)
    console.log(`f ${String(f).padStart(4)} t ${solver.simTime.toFixed(2)}  ring ${e[0]!.ring!.toExponential(2)}  eta ${e.map((v) => v.eta.toExponential(1)).join(" ")}`);
}
