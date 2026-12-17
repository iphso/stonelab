// Probe the blast's masonry on the CPU (no GPU, still air): what it is cut into, how it flies and lands, what
// breaks, the knocks that raise dust, and the time it takes. npm run probe-masonry (vite-node).
import { MILL, blastPieces, blastPlan, blastStatics, brickBuilding } from "@stonelab/render/geometry";
import { DebrisSim } from "@stonelab/render/geometry/debris";
import { MILL_BLAST } from "../src/scenes.js";

const until = Number(process.argv[2] ?? 3);
const bm = brickBuilding(MILL, MILL_BLAST);
const plan = blastPlan(MILL, MILL_BLAST);
const pieces = blastPieces(bm, plan, 14, 5);
const mason = pieces.map((_, i) => i).filter((i) => pieces[i]!.rest);
const first = mason.filter((i) => Number.isFinite(pieces[i]!.release));
console.log(`pieces ${pieces.length}: masonry ${mason.length} (let go whole: ${first.filter((i) => !pieces[i]!.flake).length} chunks, ${first.filter((i) => pieces[i]!.flake).length} chips), waiting on a break: ${mason.length - first.length}`);
for (const p of bm.masonry!.panels) console.log(`  ${p.kind} at ${p.release.toFixed(3)} s: ${p.blocks.length} blocks, frame u ${p.frame.u0.toFixed(2)}..${p.frame.u1.toFixed(2)} v ${p.frame.v0.toFixed(2)}..${p.frame.v1.toFixed(2)}`);
const sim = new DebrisSim(pieces, blastStatics(MILL, bm, MILL_BLAST));
const t0 = performance.now();
let impacts = 0, hard = 0, maxSpeed = 0, maxAt = 0;
for (let t = 0; t <= until + 1e-9; t += 1 / 30) {
  sim.advance(t);
  for (const h of sim.takeImpacts()) { impacts++; if (h.dv > 5) hard++; }
  for (const b of sim.world.bodies) { const v = Math.hypot(b.v[0]!, b.v[1]!, b.v[2]!); if (v > maxSpeed) { maxSpeed = v; maxAt = t; } }
  if (Math.abs(t * 2 - Math.round(t * 2)) < 1e-6) {
    let live = 0, asleep = 0, mz = 0, broken = 0;
    for (const i of mason) { const ps = sim.pose(i, sim.t); if (!ps) continue; live++; mz = Math.max(mz, ps.pos[2]); }
    for (const b of sim.world.bodies) if (b.asleep) asleep++;
    console.log(`t ${t.toFixed(2)} s: bodies ${sim.world.bodies.length} (asleep ${asleep}), masonry drawn ${live}, furthest out ${mz.toFixed(1)} m, impacts ${impacts} (${hard} over 5 m/s), ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    void broken;
  }
}
console.log(`fastest body ${maxSpeed.toFixed(1)} m/s at ${maxAt.toFixed(2)} s`);
// below the ground or inside the wall?
let under = 0, inWall = 0;
for (const i of mason) { const ps = sim.pose(i, sim.t); if (!ps || pieces[i]!.flake) continue; if (ps.pos[1] < -0.02) under++; if (ps.pos[2] < -0.05 && ps.pos[2] > -0.5 && ps.pos[1] > 0.7 && ps.pos[1] < 4) inWall++; }
console.log(`under the road: ${under}, inside the wall below the blast: ${inWall}`);
