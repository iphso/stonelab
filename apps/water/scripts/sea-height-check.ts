// npm run sea-height [-- --scene=storm|stormShip --res=3 --from=40 --to=160 --tolerance=0.15 --zones=x0,x1,z0,z1 --zoneProfile=n] [--gpu=auto]
//
// The simulated sea's wave height against the analytic sea it is driven by (physics/liquid/sea.ts,
// swell.ts): the significant wave height Hs = 4 sigma of the surface's height, over the run, at a grid of
// points in the tank's interior (clear of the relaxation zones), the FLIP surface (each 1 x 1 m column's
// highest particle) beside the analytic surface (Swell.height) at the same points and times. The ratio,
// root-mean-square over the points, must be within the tolerance of 1. Exit status 1 when it is not.
//
// (Hs came out near half the analytic before the zones were reshaped: zones of 10 m, a fifteenth of the
// peak wavelength, with the steep Jacobsen profile, forced only their outer few metres and let the
// interior's waves die down. See sea.ts zoneSides and zoneProfile.)
//
// With the ship scene the ship is taken out: this checks the sea, bodies-check the ship.
import { solverSettings } from "@stonelab/physics/liquid/setup";
import { SCENES } from "@stonelab/physics/liquid/scene";
import { FlipSolver } from "@stonelab/physics/liquid/solver";
import { oceanOf } from "@stonelab/physics/liquid/ocean";
import { Swell } from "@stonelab/physics/liquid/swell";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const sceneName = String(args.scene ?? "stormShip") as "storm" | "stormShip";
const res = Number(args.res ?? 3), from = Number(args.from ?? 40), to = Number(args.to ?? 160), dt = 0.5;
const tolerance = Number(args.tolerance ?? 0.15);
const device = await nodeDevice();
const scene = SCENES[sceneName].build(res);
scene.bodies = [];
// (a still window: the analytic sea is then at fixed points; --zones tries other zones)
scene.sea = { ...scene.sea!, roam: false };
if (args.zones) scene.sea.waves = { ...scene.sea.waves!, zoneSides: String(args.zones).split(",").map(Number) as [number, number, number, number] };
if (args.zoneProfile) scene.sea.waves = { ...scene.sea.waves!, zoneProfile: Number(args.zoneProfile) };
const solver = new FlipSolver(device, scene, solverSettings(scene, { res, offline: true }));
await solver.syncParticleCount();
const ocean = oceanOf(scene.sea!, scene.gravity, solver.grid.dx)!;
const swell = new Swell(ocean);
swell.origin[0] = solver.seaOrigin[0];
swell.origin[1] = solver.seaOrigin[1];

// the interior: between the zones, a 9 x 3 grid of points
const [L, , W] = scene.domain;
const [zx0, zx1, zz0, zz1] = ocean.zoneSides;
const xs = Array.from({ length: 9 }, (_, i) => zx0 + 0.05 * (L - zx0 - zx1) + (i / 8) * 0.9 * (L - zx0 - zx1));
const zMid = (zz0 + W - zz1) / 2, zHalf = Math.max((W - zz1 - zz0) / 2, 0);
const zs = [zMid - 0.8 * zHalf, zMid, zMid + 0.8 * zHalf];
const pts = zs.flatMap((z) => xs.map((x) => [x, z] as [number, number]));
console.log(`${scene.name} at ${res} cells/m: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, zones ${ocean.zoneSides.join(" ")} m, profile ${ocean.zoneProfile}`);
console.log(`  ${pts.length} points, x ${xs[0]!.toFixed(0)}..${xs[8]!.toFixed(0)} m, z ${zs.map((z) => z.toFixed(0)).join(" ")} m; ${from}..${to} s`);

const wall = performance.now();
const sim: number[][] = [], ana: number[][] = [];
for (let t = from; t <= to + 1e-6; t += dt) {
  while (solver.simTime < t - 1e-6) await solver.advanceFrameExact(Math.min(1 / 30, t - solver.simTime));
  const d = await solver.readDiagnostics();
  const tops = pts.map(() => -1);
  for (let i = 0; i < solver.numParticles; i++) {
    const x = d.positions[4 * i]!, y = d.positions[4 * i + 1]!, z = d.positions[4 * i + 2]!;
    pts.forEach(([px, pz], k) => { if (Math.abs(x - px) < 0.5 && Math.abs(z - pz) < 0.5 && y > tops[k]!) tops[k] = y; });
  }
  sim.push(tops);
  ana.push(pts.map(([x, z]) => swell.height(x, z, t)));
}
const hs = (v: number[]) => { const m = v.reduce((a, b) => a + b, 0) / v.length; return 4 * Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length); };
let vs = 0, va = 0;
pts.forEach((_, k) => {
  const s = hs(sim.map((r) => r[k]!)), a = hs(ana.map((r) => r[k]!));
  vs += s * s;
  va += a * a;
});
const ratio = Math.sqrt(vs / va);
const ok = Math.abs(ratio - 1) <= tolerance;
console.log(`  sim Hs ${Math.sqrt(vs / pts.length).toFixed(2)} m, analytic ${Math.sqrt(va / pts.length).toFixed(2)} m (${((performance.now() - wall) / 1000).toFixed(0)} s)`);
console.log(`  ${ok ? "ok  " : "FAIL"} sim / analytic Hs: ${ratio.toFixed(3)} (within ${tolerance} of 1)`);
process.exit(ok ? 0 : 1);
