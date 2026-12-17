// A fire the way a host world lights one (Loom's elements.ts): a FireWorld on the shared
// scheduler at a world position, its fuel laid on the ground there -- run headless, in Node (Dawn),
// at the world origin or far from it, printing what burns. A host's fire that dies where the
// app's lives is a world-position bug:
//   npm run host-fire -- [--at=951300,1237.6,636835] [--kind=campfire|grass] [--res=64] [--seconds=20]
//   --scheduled: paced by the Scheduler a 60 Hz frame at a time, as a host runs it (else whole steps)
//   --frame=s: the wall time a frame stands for (shorter than the step: its slices spread over frames)
//   --render: the standalone renderer draws every frame too (960x600, offscreen)
//   --move-at=s: move the window at s simulated seconds (one block over, or --move-dims=96,80,96
//     --move-shift=-16,0,-16 cells)
//   --still: the window stays where it was made (no FireWorld.update)
//   --trace-window: log every window check and move
//   --relight: afterwards a new fire at the same place: how much fuel it finds on the burnt ground
//   --wind=m/s: a breeze along (0.82, 0, 0.57) (Loom's prevailing wind)
//   --map=kg: grass from a host's ground-fuel map (kg/m^2, patchy in 3 m stripes) instead of the patch
//   --slope=g: the ground rises along +x at gradient g (terrain under the window; the grass is lit
//     in its middle, and how far it has burnt up and down the slope is printed)
//   --burn-map=file.png: at the end, the surface map around the fire (60 m across: burnt red, charred
//     dark, visited grey; the last window outlined), and the burnt texels' extent printed
//   --coarsest=m: the coarsest cells the window may take on (FireWorld.coarsest; 0: never)
//   --front: the ground fire beyond the window (GroundFront) on the --map grass, as a host runs it
//   --gate: refined as Loom runs it -- the window's grass follows the front (FireSolverOptions.frontGate), the
//     front lit at the patch, only a nested child owning its ground (implies --front)
//   --eye=dx,dy,dz: an eye that far from the fire (m): refinement nests a finer child where it looks
//     (--px=pixels per radian, default 600; --finest=m, the finest cells a child may have; --child-res=n: its
//     cells as a res-n box's; --child-height=m)
//   --eye-at=t:dx,dy,dz/t:dx,dy,dz...: the eye moves there at sim time t (s) -- with --farthest=m, the window
//     coarsens for a far eye (FireWorld.farthest) and refines as it comes back
//   --front-delay=s: with --gate, when the front is lit at the patch (default 6); --debug-front: its texel there
import { Scheduler, SurfaceMap } from "@stonelab/physics/stack";
import { campfire, FireWorld, GroundFront, grassPatch, gridFor, groundBelow, layFuel, onGround, starterDirector } from "@stonelab/physics/fire";
import { FireRenderer } from "@stonelab/render/fire";
import { FireSim } from "@stonelab/physics/fire/sim";
import { migrate, WindowManager } from "@stonelab/physics/fire/window";
import { writeFileSync } from "node:fs";
import { SURFACE_CELL, SURFACE_TEXELS } from "@stonelab/physics/stack";
import { nodeDevice, parseArgs, png, readF32 } from "./common.js";

const args = parseArgs();
if (args["trace-window"]) (globalThis as { __windowTimings?: boolean }).__windowTimings = true;
const at = (typeof args.at === "string" ? args.at.split(",").map(Number) : [0, 0, 0]) as [number, number, number];
const kind = args.kind === "grass" ? "grass" : "campfire";
const res = Number(args.res ?? 64), seconds = Number(args.seconds ?? 20);
const domain: [number, number, number] = kind === "grass" ? [8, 3, 8] : [2.5, 3.5, 2.5];
const device = await nodeDevice();
const scheduler = new Scheduler(device);
const surface = new SurfaceMap(device);
const [x, y, z] = at;
const slope = Number(args.slope ?? 0);
const ground = slope ? (gx: number) => y + slope * (gx - x) : null;
// (the window's floor under the lowest ground it may reach; its box tall enough for the rise)
const low = ground ? groundBelow((gx) => ground(gx), x - domain[0] / 2, z - domain[2] / 2, domain[0], domain[2]) : y;
if (slope) domain[1] += Math.abs(slope) * domain[0];
const mapLoad = args.map !== undefined ? Number(args.map) : 0;
const groundFuel = mapLoad ? { load: (_gx: number, gz: number) => mapLoad * (0.6 + 0.4 * Math.sin(gz / 3)) } : null;
const gated = !!args.gate && !!groundFuel;
const world = await FireWorld.create(device, { scheduler, surface, ...gridFor(res, domain), origin: [x - domain[0] / 2, low, z - domain[2] / 2], baseCells: res ** 3 * 1.5, ...(ground ? { ground: (gx: number) => ground(gx) } : {}), ...(groundFuel ? { groundFuel } : {}), ...(gated ? { frontGate: true } : {}) });
layFuel(world.solver, onGround(kind === "grass" ? (mapLoad ? grassPatch([x, z], 0.5, [x, z], 0.05) : grassPatch([x, z], 3.6, slope ? [x, z] : [x - 3.2, z])) : campfire([x, z], 0.32, 6), y));
world.beforeStep = starterDirector();
if (args.coarsest !== undefined) world.coarsest = Number(args.coarsest);
if (typeof args.eye === "string") {
  const d = args.eye.split(",").map(Number);
  world.eye = [x + d[0]!, y + d[1]!, z + d[2]!];
  world.pxPerRadian = Number(args.px ?? 600);
  if (args.finest !== undefined) world.finest = Number(args.finest);
  if (args["child-height"] !== undefined) world.childHeight = Number(args["child-height"]);
  if (args["child-res"] !== undefined) world.childCells = 1.5 * Number(args["child-res"]) ** 3;
}
const eyePath = typeof args["eye-at"] === "string" ? args["eye-at"].split("/").map((p) => { const [t, d] = p.split(":"); return { t: Number(t), d: d!.split(",").map(Number) }; }) : [];
if (eyePath.length) world.pxPerRadian = Number(args.px ?? 600);
if (args.farthest !== undefined) world.farthest = Number(args.farthest);
if (args.wind !== undefined) { const w = Number(args.wind); world.solver.params.wind = [0.8211 * w, 0, 0.5707 * w]; world.solver.params.windStrength = 0.5; }
const front = (args.front || gated) && groundFuel ? new GroundFront(device, surface, { load: groundFuel.load, ...(ground ? { height: (gx: number) => ground(gx) } : {}) }) : null;
if (front && args.wind !== undefined) front.wind = [0.8211 * Number(args.wind), 0.5707 * Number(args.wind)];
const rect = () => {
  if (gated) { const b = world.fineBox; return b ? [{ lo: [b.lo[0], b.lo[2]] as [number, number], hi: [b.hi[0], b.hi[2]] as [number, number] }] : []; }
  const s = world.solver;
  return [{ lo: [s.origin[0], s.origin[2]] as [number, number], hi: [s.origin[0] + s.grid.size[0], s.origin[2] + s.grid.size[2]] as [number, number] }];
};
if (gated) front!.ignite(x, z, 0.5, Number(args["front-delay"] ?? 6));
const renderer = args.render ? world.attach<FireRenderer>((d, sim, prev) => new FireRenderer(d, sim, prev)) : null;
const target = device.createTexture({ size: [960, 600], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT });
const vp = new Float32Array([1.2, 0, 0, 0, 0, 1.9, 0, 0, 0, 0, -1, -1, -x * 1.2, -(y + 1) * 1.9, z + 5, z + 5.1]);
const dt = 1 / 60;
let next = 2, moved = false;
for (let t = 0; t < seconds; t += dt) {
  const enc = device.createCommandEncoder();
  if (renderer) renderer().encode(enc, target.createView(), 960, 600, vp, [x, y + 1, z + 5], t);
  if (args.scheduled) {
    scheduler.frame(enc, Number(args.frame ?? dt));
    front?.encode(enc, dt, rect(), gated ? [{ lo: [world.solver.origin[0], world.solver.origin[2]], hi: [world.solver.origin[0] + world.solver.grid.size[0], world.solver.origin[2] + world.solver.grid.size[2]] }] : []);
    scheduler.endFrame(enc);
    device.queue.submit([enc.finish()]);
    scheduler.afterSubmit();
    front?.afterSubmit();
    await device.queue.onSubmittedWorkDone();
  } else {
    world.beforeStep?.(world.solver, dt);
    world.sim.step(enc, dt);
    device.queue.submit([enc.finish()]);
  }
  const ep = eyePath.filter((p) => p.t <= world.solver.time).pop();
  if (ep) world.eye = [x + ep.d[0]!, y + ep.d[1]!, z + ep.d[2]!];
  if (!args.still) world.update();
  if (args["move-at"] !== undefined && !moved && world.solver.time >= Number(args["move-at"])) {
    moved = true;
    const s = world.solver, o = s.origin, b = 8 * s.grid.dx;
    const before = (await readF32(device, s.buffers.fuel)).reduce((n, v, i) => n + (i % 4 === 1 && v > 700 ? 1 : 0), 0);
    // (as FireWorld's follow does: a new sim at the new window, the old one migrated into it)
    const dims = (typeof args["move-dims"] === "string" ? args["move-dims"].split(",").map(Number) : s.grid.dims) as [number, number, number];
    const sh = typeof args["move-shift"] === "string" ? args["move-shift"].split(",").map((c) => Number(c) * s.grid.dx) : [b, 0, 0];
    const fresh = await FireSim.create(device, { dims, height: dims[1] * s.grid.dx, origin: [o[0] + sh[0]!, o[1], o[2] + sh[2]!], surface });
    await migrate(device, world.sim, fresh, new WindowManager().pages);
    (world as unknown as { swap(n: FireSim): void }).swap(fresh);
    const after = (await readF32(device, world.solver.buffers.fuel)).reduce((n, v, i) => n + (i % 4 === 1 && v > 700 ? 1 : 0), 0);
    console.log(`  moved at sim ${s.time.toFixed(2)} s: fuel cells > 700 K ${before} -> ${after}`);
  }
  if (args["debug-front"] && front && t < 3 && Math.round(t / dt) % 30 === 0) {
    const fr = await readF32(device, surface.front), N = SURFACE_TEXELS, i = 4 * ((((Math.floor(x / SURFACE_CELL) % N) + N) % N) + N * (((Math.floor(z / SURFACE_CELL) % N) + N) % N));
    console.log(`front at the patch t=${t.toFixed(2)}: ${Array.from(fr.subarray(i, i + 4)).map((v) => v.toFixed(3)).join(", ")}`);
  }
  if (t >= next) {
    next += 2;
    const s = world.solver, q = await readF32(device, s.buffers.q), f = await readF32(device, s.buffers.fuel);
    let flame = 0, hot = 0, fuel = 0, laid = 0, ymax = 0, tmax = 0, bright = 0, fuelGas = 0;
    const [nx, ny] = s.grid.dims;
    for (let i = 0; i < q.length; i += 4) {
      tmax = Math.max(tmax, q[i]!); if (q[i]! > 1300) bright++; fuelGas += q[i + 1]!;
      if (q[i]! > 1000) { flame++; ymax = Math.max(ymax, Math.floor(i / 4 / nx) % ny); }
      if (f[i + 1]! > 700 && f[i + 3]! > 0) hot++;
      fuel += f[i]!; laid += f[i + 3]!;
    }
    const v = s.grid.dx ** 3;
    const e = world.entry;
    if (slope) {
      // burnt (under half the load left) furthest up (+x) and down (-x) the slope from the middle
      const g = await readF32(device, s.buffers.ground), [gx, , gz] = s.grid.dims;
      let up = 0, down = 0, below = 0;
      for (let k = 0; k < gz; k++) for (let i = 0; i < gx; i++) {
        const c = 4 * (i + gx * k), wx = s.origin[0] + (i + 0.5) * s.grid.dx - x;
        if (g[c + 3]! > 0 && g[c + 2]! < 0.5 * g[c + 3]!) { up = Math.max(up, wx); down = Math.max(down, -wx); }
      }
      // gas hot where the terrain is (should be none: those cells are solid)
      for (let i = 0; i < q.length; i += 4) {
        const c = i / 4, ci = c % nx, cj = Math.floor(c / nx) % ny, ck = Math.floor(c / nx / ny);
        if ((cj + 0.5) * s.grid.dx < s.floorHeights[ci + nx * ck]! - s.grid.dx && q[i]! > 400) below++;
      }
      console.log(`  slope ${slope}: burnt ${up.toFixed(2)} m up, ${down.toFixed(2)} m down; hot cells inside the terrain ${below}`);
    }
    const ch = world.sim.child?.solver;
    let childNote = front ? ` | front rates x${front.scale.toFixed(2)}${front.measured ? ` (measured ${front.measured.ratio.toFixed(2)} over ${front.measured.texels})` : ""}` : "";
    if (ch) {
      const cq = await readF32(device, ch.buffers.q);
      let cf = 0, cmax = 0;
      for (let i = 0; i < cq.length; i += 4) { cmax = Math.max(cmax, cq[i]!); if (cq[i]! > 1000) cf++; }
      const cfu = await readF32(device, ch.buffers.fuel);
      let mass = 0, hotF = 0;
      for (let i = 0; i < cfu.length; i += 4) { mass += cfu[i]!; if (cfu[i]! > 0) hotF = Math.max(hotF, cfu[i + 1]!); }
      childNote += ` | child ${ch.grid.dims.join("x")} at ${(ch.grid.dx * 100).toFixed(1)} cm, corner ${(ch.origin[0] - x).toFixed(2)},${(ch.origin[2] - z).toFixed(2)} m: flame ${(cf * ch.grid.dx ** 3 * 1000).toFixed(1)} L, max ${cmax.toFixed(0)} K, fuel ${(mass * ch.grid.dx ** 3).toFixed(2)} kg, hottest ${hotF.toFixed(0)} K`;
    }
    console.log(`t=${t.toFixed(1)} sim ${world.solver.time.toFixed(1)} s (rate ${e.rate.toFixed(2)}, ${(100 * s.activeFraction).toFixed(0)}% active, ${e.stepMs.toFixed(1)} ms/step) window ${s.grid.dims.join("x")} at ${(s.grid.dx * 100).toFixed(1)} cm, y ${s.origin[1].toFixed(2)}${childNote}: flame cells ${flame}, > 1300 K ${bright}, max ${tmax.toFixed(0)} K, gas fuel ${fuelGas.toFixed(0)} (top ${(ymax * s.grid.dx).toFixed(2)} m), fuel cells > 700 K ${hot}, fuel ${(fuel * v).toFixed(2)} of ${(laid * v).toFixed(2)} kg, ${s.emitters.length} emitters`);
  }
}
if (typeof args["burn-map"] === "string") {
  const m = await readF32(device, surface.buffer), fr = await readF32(device, surface.front), N = SURFACE_TEXELS, span = 120, px = 4;
  const img = new Uint8Array(span * px * span * px * 4);
  const s = world.solver, wlo = [s.origin[0], s.origin[2]], whi = [s.origin[0] + s.grid.size[0], s.origin[2] + s.grid.size[2]];
  let lo = [Infinity, Infinity], hi = [-Infinity, -Infinity], burnt = 0;
  for (let v = 0; v < span; v++) for (let u = 0; u < span; u++) {
    const wx = x + (u - span / 2 + 0.5) * SURFACE_CELL, wz = z + (v - span / 2 + 0.5) * SURFACE_CELL;
    const tx = (((Math.floor(wx / SURFACE_CELL) % N) + N) % N), tz = (((Math.floor(wz / SURFACE_CELL) % N) + N) % N), t = 4 * (tx + N * tz);
    const b = m[t]!, c = m[t + 1]!, vis = m[t + 3]! > 0;
    if (b > 0.5) { burnt++; lo = [Math.min(lo[0]!, wx), Math.min(lo[1]!, wz)]; hi = [Math.max(hi[0]!, wx), Math.max(hi[1]!, wz)]; }
    const edge = (Math.abs(wx - wlo[0]!) < 0.25 || Math.abs(wx - whi[0]!) < 0.25) && wz > wlo[1]! && wz < whi[1]! || (Math.abs(wz - wlo[1]!) < 0.25 || Math.abs(wz - whi[1]!) < 0.25) && wx > wlo[0]! && wx < whi[0]!;
    const rgb = edge ? [60, 160, 255] : fr[t + 3]! > 0 ? [255, 220, 40] : vis ? [Math.round(90 + 160 * b * (1 - 0.6 * c)), Math.round(90 * (1 - b)), Math.round(90 * (1 - b))] : [30, 60, 30];
    for (let j = 0; j < px; j++) for (let i = 0; i < px; i++) img.set([...rgb, 255], 4 * ((u * px + i) + span * px * ((span - 1 - v) * px + j)));
  }
  writeFileSync(args["burn-map"], png(img, span * px, span * px));
  console.log(`burn map: ${burnt} texels burnt (${(burnt * SURFACE_CELL ** 2).toFixed(0)} m^2), x ${(lo[0]! - x).toFixed(1)}..${(hi[0]! - x).toFixed(1)} m, z ${(lo[1]! - z).toFixed(1)}..${(hi[1]! - z).toFixed(1)} m; window ${s.grid.dims.join("x")} at ${(s.grid.dx * 100).toFixed(1)} cm`);
}
world.destroy();
if (args.relight) {
  const m = await readF32(device, surface.buffer);
  let vis = 0, b1 = 0, b5 = 0, bsum = 0;
  for (let i = 0; i < m.length; i += 4) if (m[i + 3]! > 0) { vis++; if (m[i]! > 0.01) b1++; if (m[i]! > 0.5) b5++; bsum += m[i]!; }
  console.log(`surface: visited ${vis}, burnt > 0.01: ${b1}, > 0.5: ${b5}, sum ${bsum.toFixed(1)}`);
  const again = await FireWorld.create(device, { scheduler, surface, ...gridFor(res, domain), origin: [x - domain[0] / 2, low, z - domain[2] / 2], baseCells: res ** 3 * 1.5, ...(groundFuel ? { groundFuel } : {}) });
  layFuel(again.solver, onGround(kind === "grass" ? (mapLoad ? grassPatch([x, z], 0.5, [x, z], 0.05) : grassPatch([x, z], 3.6, [x - 3.2, z])) : campfire([x, z], 0.32, 6), y));
  for (let k = 0; k < 30; k++) { const enc = device.createCommandEncoder(); scheduler.frame(enc, dt); scheduler.endFrame(enc); device.queue.submit([enc.finish()]); scheduler.afterSubmit(); await device.queue.onSubmittedWorkDone(); }
  const f = await readF32(device, again.solver.buffers.fuel);
  let laid = 0; for (let i = 3; i < f.length; i += 4) laid += f[i]!;
  console.log(`relit: ${(laid * again.solver.grid.dx ** 3).toFixed(2)} kg laid in the new window`);
  again.destroy();
}
