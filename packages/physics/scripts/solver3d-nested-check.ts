// Nested Laplace boxes gate (docs/solver3d.md, "EHD as built"): the space-charge-free tip field by nested
// Laplace boxes (nested.ts).
//   vite-node scripts/solver3d-nested-check.ts -- hyper <r_tip_mm> <factors> <out.json> [gpu]
//       an isolated hyperboloid point at gap 19.3 mm from a plane, the root box's frame on the exact
//       prolate-spheroidal potential; E0 and the field line against the exact solution
// Levels: the boxes' refinement factors over their parents, e.g. 4,4,2 (128^3 cells each). The JSON carries E0 (V/m per V), the field
// line E(x) per volt, and every level's grid: the input of stonelab.corona_onset (ionization-criterion onset).
import { writeFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { buildElectrostatics, type Electrode } from "../src/solver3d/electrostatics.js";
import type { GridGeom } from "../src/solver3d/geometry.js";
import { addBox, makeLevel, solveLaplace, tipProfile, type Level } from "../src/solver3d/nested.js";

const [mode = "hyper", rArg = "0.1", lvArg = "3", out = "nested.json", gpuArg = "1"] = process.argv.slice(2);
await selectNvidiaGpu(Number(gpuArg), 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => console.log("ERR", e.message) });

const rt = Number(rArg) * 1e-3;
// refinement factor of each box over its parent, e.g. "4,4,2"
const factors = lvArg.split(",").map(Number);
const nLevels = factors.length;
const NB = Number(process.env.NESTED_NB ?? 128);
const t0 = performance.now();
const levels: Level[] = [];
let conductors: Electrode[];
let emitter: Electrode;
let guess: [number, number, number];
let exact: Record<string, unknown> = {};

if (mode === "hyper") {
  const d = 19.3e-3;
  const a = Math.sqrt(d * (d + rt));
  const eta0 = d / a;
  const atanh = (v: number) => 0.5 * Math.log((1 + v) / (1 - v));
  const etaOf = (x: number, y: number, z: number) => {
    const r1 = Math.hypot(x, y, z + a), r2 = Math.hypot(x, y, z - a);
    return Math.max(-1 + 1e-12, Math.min(1 - 1e-12, (r1 - r2) / (2 * a)));
  };
  const hyp: Electrode = {
    name: "hyperboloid", potential: 1,
    sdf: (x, y, z) => {
      const e = etaOf(x, y, z);
      const dd = 1e-7;
      const gx = (etaOf(x + dd, y, z) - etaOf(x - dd, y, z)) / (2 * dd), gy = (etaOf(x, y + dd, z) - etaOf(x, y - dd, z)) / (2 * dd), gz = (etaOf(x, y, z + dd) - etaOf(x, y, z - dd)) / (2 * dd);
      return (0.9 * (eta0 - e)) / Math.max(Math.hypot(gx, gy, gz), 1e-9);
    },
  };
  const plane: Electrode = { name: "plane", potential: 0, sdf: (_x, _y, z) => z };
  const exactPhi = (x: number, y: number, z: number) => (z <= 0 ? 0 : Math.min(1, atanh(etaOf(x, y, z)) / atanh(eta0)));
  // root: 144^3 cube of h 0.25 mm, z in [-2, 34] mm, frame on the exact potential
  const n0 = 144, h0 = 0.25e-3;
  const g: GridGeom = { nx: n0, ny: n0, nz: n0, h: h0, hz: h0, origin: [-0.5 * n0 * h0, -0.5 * n0 * h0, -2e-3] };
  const fh = 0.5 * n0 * h0 - 1.5 * h0;
  const zc = g.origin[2] + 0.5 * n0 * h0;
  const frame: Electrode = {
    name: "frame", potential: 0, potentialAt: exactPhi,
    sdf: (x, y, z) => -(Math.max(Math.abs(x), Math.abs(y), Math.abs(z - zc)) - fh), // a lower bound; fine for tracing
  };
  conductors = [hyp, plane];
  const sys = buildElectrostatics(g, [hyp, plane, frame]);
  const sol = await solveLaplace(device, sys);
  levels.push(makeLevel(sys, sol, false, [-fh * 0.5, -fh * 0.5, g.origin[2] + 0.25 * n0 * h0], [fh * 0.5, fh * 0.5, g.origin[2] + 0.75 * n0 * h0]));
  // the root's own error against the exact potential (gas cells)
  let maxErr = 0;
  for (let c = 0; c < sol.phi.length; c++) {
    if (!sys.gas[c]) continue;
    const i = c % n0, j = Math.floor(c / n0) % n0, k = Math.floor(c / (n0 * n0));
    maxErr = Math.max(maxErr, Math.abs(sol.phi[c]! - exactPhi(g.origin[0] + (i + 0.5) * h0, g.origin[1] + (j + 0.5) * h0, g.origin[2] + (k + 0.5) * h0)));
  }
  emitter = hyp;
  guess = [0, 0, d];
  const lg = Math.log((a + d) / (a - d));
  exact = { E0: (2 * a) / (rt * d * lg), rootPhiMaxErr: maxErr, d, a };
  // root levels[0] trusted region is its middle: but parents for the first box must cover its frame; the
  // first box (h0/4, 8 mm) lies inside the root's middle, fine.
  levels[0]!.lo = [-Infinity, -Infinity, -Infinity];
  levels[0]!.hi = [Infinity, Infinity, Infinity];
} else {
  throw new Error(`unknown mode ${mode} (hyper)`);
}
console.log(JSON.stringify({ level: 0, h: levels[0]!.sys.geom.h, iters: levels[0]!.iters, converged: levels[0]!.converged, ms: Math.round(performance.now() - t0), ...exact }));

const profiles = [];
let h = levels[0]!.sys.geom.h;
for (let q = 1; q <= nLevels; q++) {
  h /= factors[q - 1]!;
  const L = await addBox(device, levels, conductors, guess, NB, h);
  const prof = tipProfile(levels, emitter, guess, Math.max(1.5 * rt, 12 * h) + rt * 3, 0.002);
  console.log(JSON.stringify({ level: q, h, iters: L.iters, converged: L.converged, E0: prof.E0, apex: prof.apex, second: prof.second, secondAt: prof.secondAt, ms: Math.round(performance.now() - t0) }));
  profiles.push({ level: q, h, E0: prof.E0, apex: prof.apex, normal: prof.normal, second: prof.second, secondAt: prof.secondAt });
  if (q === nLevels) {
    writeFileSync(out, JSON.stringify({ mode, r_tip: rt, levels: levels.map((l) => ({ geom: l.sys.geom, iters: l.iters, converged: l.converged })), perLevel: profiles, ...exact, E0: prof.E0, apex: prof.apex, normal: prof.normal, x: prof.x, E: prof.E, path: prof.path.filter((_, i) => i % 4 === 0) }, null, 0));
  }
  // re-centre the next box on the found max-field point
  guess = prof.apex;
}
process.exit(0);
