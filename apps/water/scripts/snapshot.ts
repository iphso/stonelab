// Renders a scene to PNG stills in Node (Dawn), for looking at the renderer without a browser.
//
//   npm run snapshot -- [--scene=dambreak] [--detail=1.5 | --res=48] [--times=0.5,1,2]
//                       [--size=1280x720] [--view=x,y,z,yaw,pitch,distance] [--out=dir] [--gpu=auto]
//                       [--auto [--speed=0.5]] [--sheet=4] [--look=studio|lagoon|pool|ocean|sunset]
//                       [--spray=sprites|neural [--drops=0..1] [--drop-size=0..1] [--sun=1..8]]
//                       [--roam=vx,vz] [--boat=radius] [--stone=x,z,radius,depth] [--stir=seconds]
//                       [--relocate=dx,dz,at[,seconds]] [--air[=density]]
//
// Steps the simulation at real time (1/60 s frames) and writes <out>/<scene>-<t>.png at each
// time in --times. --view takes the app's ?view= string (the camera persists it in the URL).
// --auto lets the Director fly the camera (director.ts), as the app's Auto camera does at
// playback --speed (viewing time = simulated time / speed). --sheet=N tiles every still into
// one N-column contact sheet, <out>/<scene>-sheet.png, for judging a camera path at a glance;
// --every=s adds a still every s simulated seconds up to the last of --times.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { PipelineCache } from "webgpu-compute-kit";
import { Director, InterestProbe } from "../src/director.js";
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import { isLookKey, LOOKS, type LookKey } from "@stonelab/render/liquid/looks";
import { SCENES, type SceneKey } from "@stonelab/physics/liquid/scene";
import { createSimulation, defaultCamera, domainOf } from "@stonelab/physics/liquid/setup";
import { TankMover, type TankPhase } from "@stonelab/physics/liquid/relocate";
import { nodeDevice, parseArgs, png } from "./common.js";
import { TextureReader } from "@stonelab/render/cinema";

const args = parseArgs();
const sceneKey = (typeof args.scene === "string" ? args.scene : "dambreak") as SceneKey;
if (!(sceneKey in SCENES)) throw new Error(`unknown scene ${sceneKey}; one of ${Object.keys(SCENES).join(", ")}`);
const baseRes = SCENES[sceneKey].build().cellsPerMeter;
const res = typeof args.res === "string" ? Number(args.res) : Math.round(baseRes * (typeof args.detail === "string" ? Number(args.detail) : 1));
let times = (typeof args.times === "string" ? args.times : "1").split(",").map(Number).sort((a, b) => a - b);
if (typeof args.every === "string") {
  const every = Number(args.every);
  const last = times[times.length - 1]!;
  times = Array.from({ length: Math.floor(last / every + 1e-9) + 1 }, (_, i) => +(i * every).toFixed(6));
}
const speed = typeof args.speed === "string" ? Number(args.speed) : 0.5;
const sheetColumns = typeof args.sheet === "string" ? Number(args.sheet) : 0;
const [width, height] = (typeof args.size === "string" ? args.size : "1280x720").split("x").map(Number) as [number, number];
const out = typeof args.out === "string" ? args.out : "snapshots";
// --roam=vx,vz: a roaming tank (scene.sea.roam) sails across the sea at this velocity (m/s),
// the camera with it.
const roam = typeof args.roam === "string" ? (args.roam.split(",").map(Number) as [number, number]) : null;
const drift: [number, number] = [0, 0];

const device = await nodeDevice();
// --air[=density]: the air simulated (two fluids), as the app's ?air.
const airDensity = args.air === undefined ? undefined : args.air === true || args.air === "true" ? 0.0012 : Number(args.air);
const { solver, scene } = createSimulation(device, sceneKey, { res, airDensity });
if (typeof args.look === "string" && !isLookKey(args.look)) throw new Error(`unknown --look: ${args.look} (${Object.keys(LOOKS).join(", ")})`);
const renderer = new LiquidRenderer(device, "rgba8unorm", solver, scene.glass, { look: LOOKS[isLookKey(args.look as string) ? (args.look as LookKey) : isLookKey(scene.look) ? scene.look : "studio"] });
await renderer.ready;
// --spray=sprites|neural (neural-spray.ts); default the renderer's (sprites).
if (args.spray === "neural" || args.spray === "sprites") renderer.sprayMode = args.spray;
// --drops, --drop-size (0..1), --sun (1..8): the neural spray's look (neural-spray.ts SpraySettings).
if (renderer.spraySettings) {
  if (typeof args.drops === "string") renderer.spraySettings.droplets = Number(args.drops);
  if (typeof args["drop-size"] === "string") renderer.spraySettings.size = Number(args["drop-size"]);
  if (typeof args.sun === "string") renderer.spraySettings.sunBoost = Number(args.sun);
}
const camera = defaultCamera(domainOf(solver), solver.scene.view, solver.scene.sea?.roam === true);
if (typeof args.view === "string") {
  const [x, y, z, yaw, pitch, distance] = args.view.split(",").map(Number) as [number, number, number, number, number, number];
  camera.setState({ target: [x, y, z], yaw, pitch, distance });
}
// Wakes (wakes.ts; a roaming tank's scene): --boat=radius circles a boat round the tank's
// middle, --stone drops one at the start (the tank's coordinates, m). The wakes step as the
// renderer draws, so every frame is drawn.
const wakes = renderer.wakes;
if (wakes && typeof args.boat === "string") {
  const d = domainOf(solver);
  wakes.boat = { centre: [d[0] / 2, d[2] / 2], radius: Number(args.boat), speed: 6, length: 8, beam: 2.6, draft: 0.5 };
}
if (wakes && typeof args.stone === "string") {
  const [x, z, r, depth] = args.stone.split(",").map(Number) as [number, number, number, number];
  wakes.drop(x, z, r, depth);
}
if (wakes && args["no-force"]) wakes.forcing = false;
// --relocate=dx,dz,at[,seconds]: at simulated time `at` the camera pans (dx, dz) m over
// `seconds` (default 0.5), and the tank follows as the app's does (relocate.ts).
const relocate = typeof args.relocate === "string" ? args.relocate.split(",").map(Number) : null;
const mover = relocate && solver.roams ? new TankMover({ dx: solver.grid.dx, cells: [solver.grid.nx, solver.grid.nz] }) : null;
let phase: TankPhase = "shown";
// --stir=s: the app's hand (main.ts) sweeps a circle through the tank's middle for s seconds.
const stir = typeof args.stir === "string" ? Number(args.stir) : 0;
const director = args.auto ? new Director(domainOf(solver)) : null;
const probe = director ? new InterestProbe(device, new PipelineCache(device), solver) : null;
const stills: Uint8Array[] = [];
const target = device.createTexture({ size: [width, height], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
const reader = new TextureReader(device, width, height);
mkdirSync(out, { recursive: true });
console.log(`${sceneKey} at ${res} cells/m: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, ${solver.numParticles} particles`);

for (const time of times) {
  while (solver.simTime < time - 1e-6) {
    const step = Math.min(1 / 60, time - solver.simTime);
    if (stir > 0) {
      const d = domainOf(solver);
      const level = solver.scene.sea?.level ?? d[1] / 2;
      const [w, r] = [2.5, 0.5];
      const a = w * solver.simTime;
      solver.hand =
        solver.simTime < stir
          ? { position: [d[0] / 2 + r * Math.cos(a), level - 0.05, d[2] / 2 + r * Math.sin(a)], velocity: [-r * w * Math.sin(a), 0, r * w * Math.cos(a)], radius: 0.16, strength: 0.35 }
          : { ...solver.hand, strength: 0 };
    }
    solver.advanceFrame(step);
    if (roam) {
      const cells = [0, 1].map((a) => {
        drift[a]! += roam[a]! * step;
        const n = Math.trunc(drift[a]! / solver.grid.dx);
        drift[a]! -= n * solver.grid.dx;
        return n;
      });
      solver.shiftWindow(cells[0]!, cells[1]!);
    }
    if (director) director.update(camera, await probe!.measure(), step / speed, width / height);
    if (mover && relocate) {
      const [px, pz, at, over = 0.5] = relocate as [number, number, number, number?];
      const state = camera.state();
      const t0 = solver.simTime - step;
      const share = Math.max(0, Math.min(solver.simTime, at + over) - Math.max(t0, at)) / over;
      state.target[0] += px * share;
      state.target[2] += pz * share;
      const { dx, nx, nz } = solver.grid;
      const move = mover.update([state.target[0] - (nx * dx) / 2, state.target[2] - (nz * dx) / 2], step, step);
      if (move.shift) {
        solver.shiftWindow(move.shift[0], move.shift[1]);
        state.target[0] -= move.shift[0] * dx;
        state.target[2] -= move.shift[1] * dx;
      }
      renderer.tankPresence = move.presence;
      phase = move.phase;
      camera.setState(state);
    }
    if (wakes && solver.simTime < time - 1e-6) {
      renderer.render({ getCurrentTexture: () => target }, camera, width / height);
      await device.queue.onSubmittedWorkDone();
    }
  }
  renderer.render({ getCurrentTexture: () => target }, camera, width / height);
  const rgba = await reader.read(target);
  const view = [...camera.target, camera.yaw, camera.pitch, camera.distance].map((v) => +v.toFixed(3)).join(",");
  if (mover) console.log(`  tank ${phase}, showing ${renderer.tankPresence.toFixed(2)}`);
  if (roam || mover) {
    await solver.syncParticleCount();
    console.log(`  sea origin (${solver.seaOrigin.map((v) => v.toFixed(2)).join(", ")}) m, ${solver.numParticles} particles (capacity ${solver.capacity}), max speed ${solver.maxSpeed.toFixed(2)} m/s`);
  }
  if (sheetColumns > 0) {
    stills.push(rgba);
    console.log(`t = ${solver.simTime.toFixed(2)} s (view ${view})`);
    continue;
  }
  const file = join(out, `${sceneKey}-${time.toFixed(2)}.png`);
  writeFileSync(file, png(rgba, width, height));
  console.log(`t = ${solver.simTime.toFixed(2)} s (view ${view}) -> ${file}`);
  if (args.sun) await writeFloorLight(join(out, `${sceneKey}-${time.toFixed(2)}-sun.png`));
}

if (sheetColumns > 0) {
  const rows = Math.ceil(stills.length / sheetColumns);
  const [sw, sh] = [width * sheetColumns, height * rows];
  const sheet = new Uint8Array(sw * sh * 4);
  stills.forEach((rgba, i) => {
    const [ox, oy] = [(i % sheetColumns) * width, Math.floor(i / sheetColumns) * height];
    for (let y = 0; y < height; y++) sheet.set(rgba.subarray(y * width * 4, (y + 1) * width * 4), ((oy + y) * sw + ox) * 4);
  });
  const file = join(out, `${sceneKey}-sheet.png`);
  writeFileSync(file, png(sheet, sw, sh));
  console.log(`${stills.length} stills -> ${file}`);
}

/** --sun: the sun pass's floor irradiance as an image, 1 = white (x right, z down). */
async function writeFloorLight(file: string): Promise<void> {
  const texture = renderer.sun.texture;
  const [w, h] = [texture.width, texture.height];
  const floorReader = new TextureReader(device, w, h, "rgba16float");
  const light = await floorReader.readFloat(texture);
  floorReader.destroy();
  const rgba = new Uint8Array(w * h * 4);
  let total = 0;
  let peak = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < 3; c++) {
        const v = light[(y * w + x) * 4 + c]!;
        if (c === 1) {
          total += v;
          peak = Math.max(peak, v);
        }
        rgba[(y * w + x) * 4 + c] = Math.min(255, Math.round(Math.sqrt(Math.max(v, 0)) * 255));
      }
      rgba[(y * w + x) * 4 + 3] = 255;
    }
  }
  writeFileSync(file, png(rgba, w, h));
  console.log(`  floor light ${w}x${h}: mean ${(total / (w * h)).toFixed(3)}, peak ${peak.toFixed(2)} (green) -> ${file}`);
}
