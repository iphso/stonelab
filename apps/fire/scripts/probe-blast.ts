// The blowout's fireball, measured (Node, Dawn): its energy books -- heat released by burning against heat
// radiated away (sooty hydrocarbon fireballs radiate ~25-40%) -- and how hot its soot is, at given times:
//   npx vite-node scripts/probe-blast.ts -- [--res=160] [--at=0.52,0.83,1.5] [--params=sootAbsorption:6,...] [--lines]
// --lines: temperature/soot/fuel/oxygen along lines out from the middle window
import { applyScene, createFire, FireDirector } from "../src/setup.js";
import { MILL_ROOM, SCENES, type Scene } from "../src/scenes.js";
import { nodeDevice, parseArgs, readF32 } from "./common.js";
const args = parseArgs();
const device = await nodeDevice();
const res = Number(args.res ?? 320);
const { sim, solver, renderer } = await createFire(device, res, (SCENES.roomBlast as Scene).domain, { sparse: false });
const director = new FireDirector();
director.load(solver, applyScene(renderer, "roomBlast"));
Object.assign(solver.params, Object.fromEntries((typeof args.params === "string" ? args.params.split(",") : []).map((kv) => { const [k, v] = kv.split(":"); return [k!, Number(v)]; })));
const [nx, ny, nz] = solver.grid.dims, dx = solver.grid.dx;
const at = (typeof args.at === "string" ? args.at : "0.52,0.83").split(",").map(Number);
const dt = 1 / 240;
let t = 0, released = 0, radiatedE = 0, nStep = 0;
const cellV = dx ** 3;
for (const T of at) {
  while (t < T - 1e-9) {
    const enc = device.createCommandEncoder(); director.update(solver, dt); sim.step(enc, dt); device.queue.submit([enc.finish()]); t += dt;
    // energy books every 4th step: burned (fuel units/s) x heatRelease (K at Ta) x rho_a cp, and the power radiated
    if (nStep++ % 4 === 0) {
      const r = await readF32(device, solver.buffers.reaction);
      let b = 0, w = 0;
      for (let c = 0; c < r.length; c += 2) { b += r[c]!; w += r[c + 1]!; }
      released += 4 * dt * b * solver.params.heatRelease * 1.2 * 1005 * cellV;
      radiatedE += 4 * dt * w * cellV;
    }
  }
  console.log(`t=${T.toFixed(2)} heat released ${(released / 1e6).toFixed(1)} MJ, radiated ${(radiatedE / 1e6).toFixed(1)} MJ: ${(100 * radiatedE / released).toFixed(0)}%`);
  const [q, q2] = await Promise.all([readF32(device, solver.buffers.q), readF32(device, (solver.buffers as unknown as Record<string, GPUBuffer>).q2!)]);
  const id = (i: number, j: number, k: number) => 4 * (i + nx * (j + ny * k));
  // soot by temperature: where the smoke is, how hot is it?
  const bins = [300, 500, 750, 1000, 1300, 1600, 3000];
  const mass = new Array(bins.length - 1).fill(0);
  let tot = 0;
  for (let c = 0; c < q.length; c += 4) { const s = q[c + 2]!; if (s < 0.05) continue; tot += s; for (let b = 0; b < bins.length - 1; b++) if (q[c]! < bins[b + 1]!) { mass[b] += s; break; } }
  console.log(`t=${T.toFixed(2)} soot by T: ` + mass.map((m, b) => `${bins[b]}-${bins[b + 1]}K ${(100 * m / tot).toFixed(0)}%`).join("  "));
  { const ws: [number, number][] = []; for (let c = 0; c < q.length; c += 4) if (q[c + 2]! > 0.05 && q[c]! > 400) ws.push([q[c]!, q[c + 2]!]); ws.sort((a, b) => a[0] - b[0]); const W = ws.reduce((a, x) => a + x[1], 0); const pct = (f: number) => { let acc = 0; for (const [T, w] of ws) { acc += w; if (acc >= f * W) return T; } return 0; }; console.log(`  hot soot T p10 ${pct(0.1).toFixed(0)}  p50 ${pct(0.5).toFixed(0)}  p90 ${pct(0.9).toFixed(0)} K`); }
  // lines from the middle window out (+z) at three heights, and straight up from the fireball's middle
  const [wx] = MILL_ROOM.windows[1]!;
  const i = Math.round(wx / dx), k0 = Math.round(MILL_ROOM.front / dx);
  if (args.lines !== undefined) for (const yOff of [0, 1, 2]) {
    const j = Math.round(((MILL_ROOM.sill + MILL_ROOM.head) / 2 + yOff) / dx);
    const row: string[] = [];
    for (let k = k0; k < Math.min(nz, k0 + Math.round(7 / dx)); k += 3) {
      const c = id(i, j, k);
      if (q[c + 2]! < 0.02 && q[c]! < 350 && q[c + 1]! < 0.05) continue;
      row.push(`${((k - k0) * dx).toFixed(1)}:${q[c]!.toFixed(0)}K/s${q[c + 2]!.toFixed(2)}/f${q[c + 1]!.toFixed(1)}/o${q2[c]!.toFixed(2)}`);
    }
    console.log(`  y=+${yOff} m out from the window: ${row.join(" ")}`);
  }
}
process.exit(0);
