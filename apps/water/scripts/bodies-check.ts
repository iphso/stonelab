// npm run bodies [-- --only=float,drop] [--gpu=auto]
//
// Two-way coupling checks (physics/liquid/bodies.ts), in Node on Dawn: moving rigid bodies in the FLIP
// solver, each scenario against bounds a correct coupling meets. Exit status 1 when a check fails.
//
//   float  a 1 x 0.5 x 0.8 m box at half the water's density, let go 0.15 m high in a still tank: it
//          settles at half its height under the surface (0.25 m), level, and the water's volume (the
//          level far from it, with the box's displacement) is kept.
//   ship   the 42 m trawler (rigid/vessel.ts) let go at its design draft in still water: it stays at that
//          draft (3.70 m), level, and nearly still. (The coupling's force on the asymmetric hull has a
//          small standing bias ahead while the hull bobs: with surge locked, a mean -3.9 kN at 4 cells/m
//          and -1.7 kN at 6 -- 0.04% and 0.02% of its weight, going as dx^2, independent of its speed: the
//          free surface's discretisation at the flared bow against the transom, not a feedback. Free, the
//          1050 t ship creeps ahead on it, nothing else holding it; a helm's hold takes it in cm.)
//   drop   a 0.3 m box at 2000 kg/m^3 dropped from 0.6 m into a pool: it throws a splash well above the
//          surface, sinks to the floor and rests there, and the water's volume is kept.
//   rise   a small light box (0.24 x 0.06 x 0.1 m at 650 kg/m^3, the drag force model, a few cells high like the
//          tsunami's debris) let go 0.4 m under a still pool, at 48 and 96 cells/m: it rises at the speed its
//          buoyancy holds against form drag and wave radiation (~0.3 m/s), the same at both, never lifts
//          clear of the water, and floats at rest. (The surface pass once took water lifted on its lid for the
//          surface: breaching, it kept full buoyancy and rose on at 0.6 m/s to the tank's lid, at both.)
//   beside a box spinning and lifting off a ledge, a quarter cell from a quay wall (static solids) and the tank's
//          side: the closed faces of the ledge, the quay and the tank carry no flow (they are at rest), only the box's
//          own carry its motion. (The solids' velocity was the nearest body's within two cells of it, whatever closed
//          the face: the tsunami's debris on the ground and against the quay pumped water through them.)
//   flood  a box at 500 kg/m^3 (the drag force model) resting on a dry floor, flooded by a dam break: it lifts off and
//          floats. (A surface pass that called a body on the floor dry under pinned every container and car in the
//          tsunami, and the flood shattered on them.)
//   shallow  a box at 500 kg/m^3 resting in still water 1.5 cm deep, under its 3 cm draft: it stays put.
//   jet    a box at 700 kg/m^3 (the drag force model) resting against a wall, a thin stream (3 cm, less than the box
//          needs to float) running at the wall at 3 m/s: it turns up the wall as a thin sheet, the box stays down. (The
//          surface pass once took the sheet's top for the water's surface -- it stands on the ground -- and buoyed and
//          dragged the box up it as if under water to there: the tsunami's run-up threw cars and a container tens of
//          meters up the first facade.)
import { particleCensus } from "@stonelab/physics/liquid/census";
import { BENCH_SEED, createSimulation, solverSettings } from "@stonelab/physics/liquid/setup";
import { boxBody } from "@stonelab/physics/liquid/bodies";
import { FlipSolver as Solver } from "@stonelab/physics/liquid/solver";
import { solidField } from "@stonelab/physics/liquid/solids";
import { readBuffers } from "webgpu-compute-kit";
import type { Scene } from "@stonelab/physics/liquid/scene";
import type { FlipSolver } from "@stonelab/physics/liquid/solver";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const only = typeof args.only === "string" ? args.only.split(",") : null;
const device = await nodeDevice();
let failed = 0;
const check = (name: string, value: number, min?: number, max?: number) => {
  const ok = (min === undefined || value >= min) && (max === undefined || value <= max);
  const bounds = [min !== undefined ? `>= ${min}` : "", max !== undefined ? `<= ${max}` : ""].filter(Boolean).join(", ");
  console.log(`  ${ok ? "ok  " : "FAIL"} ${name}: ${+value.toPrecision(4)}${bounds ? ` (${bounds})` : ""}`);
  if (!ok) failed++;
};

/** The free surface's mean height over the columns whose centres lie in `ring` (x0, x1, z0, z1, and a
 * box to leave out), from the particles: each column's highest. */
async function surfaceLevel(solver: FlipSolver, keepOut: [number, number, number, number]): Promise<number> {
  const d = await solver.readDiagnostics();
  const g = solver.grid;
  const top = new Float32Array(g.nx * g.nz).fill(-1);
  for (let i = 0; i < solver.numParticles; i++) {
    const x = d.positions[4 * i]!, y = d.positions[4 * i + 1]!, z = d.positions[4 * i + 2]!;
    if (!(x >= 0)) continue;
    const c = Math.floor(x / g.dx) + g.nx * Math.floor(z / g.dx);
    if (y > top[c]!) top[c] = y;
  }
  let sum = 0, n = 0;
  for (let k = 2; k < g.nz - 2; k++)
    for (let i = 2; i < g.nx - 2; i++) {
      const x = (i + 0.5) * g.dx, z = (k + 0.5) * g.dx;
      if (x > keepOut[0] && x < keepOut[1] && z > keepOut[2] && z < keepOut[3]) continue;
      const t = top[i + g.nx * k]!;
      if (t > 0) { sum += t; n++; }
    }
  // (the highest particle sits about a quarter cell under the surface on average: 8 a cell, stratified)
  return sum / n + 0.25 * g.dx;
}

/** Steps exactly to `seconds` (each step's body force read before the next: advanceFrameExact). */
async function advanceTo(_device: GPUDevice, solver: FlipSolver, seconds: number): Promise<void> {
  while (solver.simTime < seconds - 1e-6) await solver.advanceFrameExact(Math.min(1 / 60, seconds - solver.simTime));
}

const tilt = (q: Float64Array) => 2 * Math.asin(Math.min(1, Math.hypot(q[0]!, q[2]!))) * (180 / Math.PI);

if (!only || only.includes("float")) {
  const { scene, solver } = createSimulation(device, "floatBox", { seed: BENCH_SEED, offline: true });
  const body = solver.bodies!.bodies[0]!;
  const L = scene.domain, area = L[0] * L[2];
  const half = [0.5, 0.25, 0.4];
  console.log(`float: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, ${solver.numParticles} particles, box mass ${solver.bodies!.massOf(0).toFixed(1)} kg`);
  const start = solver.numParticles;
  const ys: number[] = [];
  const wall = performance.now();
  const T = 10;
  for (let t = 0.05; t <= T + 1e-3; t += 0.05) {
    await advanceTo(device, solver, t);
    ys.push(body.p[1]!);
    if (Math.round(t * 20) % 10 === 0) console.log(`  t ${t.toFixed(2)}  centre y ${body.p[1]!.toFixed(4)}  tilt ${tilt(body.q).toFixed(2)} deg  v ${body.v[1]!.toFixed(3)}  F/W ${(solver.bodies!.forceOn(0).force[1]! / (solver.bodies!.massOf(0) * 9.81)).toFixed(3)}`);
  }
  const level = await surfaceLevel(solver, [L[0] / 2 - half[0]! - 0.25, L[0] / 2 + half[0]! + 0.25, L[2] / 2 - half[2]! - 0.25, L[2] / 2 + half[2]! + 0.25]);
  // the mean over the last 3 s (the box still bobs a little: the tank's walls send its waves back)
  const last = ys.slice(-60);
  const mean = last.reduce((a, b) => a + b, 0) / last.length;
  const swing = (from: number, to: number) => Math.max(...ys.slice(from, to)) - Math.min(...ys.slice(from, to));
  const draft = level - (mean - half[1]!);
  // The water seeded (the tank to 1 m, less what the box's bottom 0.1 m took), plus the box's displacement
  // once floating (half its volume), over the tank's area.
  const expected = (area * 1.0 - 1.0 * 0.8 * 0.1 + 0.5 * 1.0 * 0.8 * 0.5) / area;
  console.log(`  ${((performance.now() - wall) / 1000).toFixed(1)} s for ${T} s simulated; surface away from the box ${level.toFixed(4)} m (expected ${expected.toFixed(4)})`);
  check("draft (m, mean of the last 3 s), expected 0.25", draft, 0.235, 0.265);
  check("bobbing, last 3 s over the first 2 s (peak to peak)", swing(-60, undefined as unknown as number) / swing(0, 40), 0, 0.5);
  check("tilt (deg)", tilt(body.q), 0, 3);
  check("water level away from the box / expected", level / expected, 0.985, 1.015);
  check("particles kept", solver.numParticles / start, 0.999, 1.001);
  const d = await solver.readDiagnostics();
  const c = particleCensus(scene, solver.grid, d.positions, d.velocities, solver.numParticles);
  check("non-finite particles", c.nonFinite, 0, 0);
  check("particles inside the box", insideBox(d.positions, solver.numParticles, body.p, body.q, half), 0, 1e-3);
  solver.destroy();
}

if (!only || only.includes("drop")) {
  const { scene, solver } = createSimulation(device, "dropBox", { seed: BENCH_SEED, offline: true });
  const body = solver.bodies!.bodies[0]!;
  const L = scene.domain, area = L[0] * L[2];
  console.log(`drop: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, ${solver.numParticles} particles, box mass ${solver.bodies!.massOf(0).toFixed(1)} kg`);
  const start = solver.numParticles;
  let splash = 0;
  const wall = performance.now();
  for (let t = 1 / 30; t <= 4.001; t += 1 / 30) {
    await advanceTo(device, solver, t);
    if (t < 1.2) {
      const d = await solver.readDiagnostics();
      for (let i = 0; i < solver.numParticles; i++) if (d.positions[4 * i]! >= 0) splash = Math.max(splash, d.positions[4 * i + 1]!);
    }
    if (Math.round(t * 30) % 6 === 0) console.log(`  t ${t.toFixed(2)}  centre y ${body.p[1]!.toFixed(3)}  v ${body.v[1]!.toFixed(2)}  splash top ${splash.toFixed(3)}`);
  }
  const level = await surfaceLevel(solver, [L[0] / 2 - 0.45, L[0] / 2 + 0.45, L[2] / 2 - 0.45, L[2] / 2 + 0.45]);
  const expected = (area * 0.6 + 0.3 ** 3) / area;
  console.log(`  ${((performance.now() - wall) / 1000).toFixed(1)} s for 4 s simulated`);
  check("splash height over the surface (m)", splash - 0.6, 0.25);
  check("box centre at rest on the floor (m), expected 0.15", body.p[1]!, 0.13, 0.19);
  check("box speed at the end (m/s)", Math.hypot(body.v[0]!, body.v[1]!, body.v[2]!), 0, 0.05);
  check("water level / expected", level / expected, 0.985, 1.015);
  check("particles kept", solver.numParticles / start, 0.999, 1.001);
  const d = await solver.readDiagnostics();
  const c = particleCensus(scene, solver.grid, d.positions, d.velocities, solver.numParticles);
  check("non-finite particles", c.nonFinite, 0, 0);
  check("particles inside the box", insideBox(d.positions, solver.numParticles, body.p, body.q, [0.15, 0.15, 0.15]), 0, 1e-3);
  solver.destroy();
}

if (!only || only.includes("rise")) {
  const level = 0.7, half: [number, number, number] = [0.12, 0.03, 0.05], density = 650;
  const rest = level - half[1] * (2 * (density / 1000) - 1);
  const peaks: number[] = [];
  for (const cellsPerMeter of [48, 96]) {
    const scene: Scene = {
      name: "rising box",
      domain: [1.2, 1.0, 1.2],
      cellsPerMeter,
      liquid: [{ min: [0, 0, 0], max: [1.2, level, 1.2] }],
      gravity: 9.81,
      targetCfl: 4,
      bodies: [{ ...boxBody("box", half, density, [0.6, level - 0.4, 0.6]), force: "drag", drag: { cd: 1, cf: 0.01, radiation: 0.3 } }],
    };
    const solver = new Solver(device, scene, solverSettings(scene, { seed: BENCH_SEED, offline: true }));
    const body = solver.bodies!.bodies[0]!;
    let top = -Infinity, peak = 0;
    for (let t = 0.02; t <= 3 + 1e-3; t += 0.02) {
      await advanceTo(device, solver, t);
      top = Math.max(top, body.p[1]!);
      peak = Math.max(peak, body.v[1]!);
    }
    peaks.push(peak);
    console.log(`rise at ${cellsPerMeter} cells/m: ${solver.numParticles} particles, peak rise ${peak.toFixed(3)} m/s, highest centre ${top.toFixed(4)} m, at 3 s ${body.p[1]!.toFixed(4)} m (rest ${rest.toFixed(4)})`);
    check(`  ${cellsPerMeter}/m: highest centre over the surface (m): never clear of the water`, top - level, -Infinity, half[1]);
    check(`  ${cellsPerMeter}/m: peak rise speed (m/s), ~0.3 from buoyancy against drag`, peak, 0.2, 1.0);
    check(`  ${cellsPerMeter}/m: centre at 3 s - its rest height (m)`, Math.abs(body.p[1]! - rest), 0, 0.015);
    solver.destroy();
  }
  check("rise: peak speed at 96 / at 48 cells/m", peaks[1]! / peaks[0]!, 1 / 1.5, 1.5);
}

if (!only || only.includes("beside")) {
  const cellsPerMeter = 64, dx = 1 / cellsPerMeter;
  const quay = 0.15, ledge = 0.1, half: [number, number, number] = [0.05, 0.04, 0.06];
  const scene: Scene = {
    name: "box beside the quay",
    domain: [0.6, 0.5, 0.6],
    cellsPerMeter,
    liquid: [{ min: [quay, ledge, 0], max: [0.6, 0.3, 0.6] }],
    gravity: 9.81,
    targetCfl: 4,
    // a quay wall from x = 0 to `quay`, and a ledge `ledge` high in front of it
    solid: { shapes: [{ kind: "box", min: [0, 0, 0], max: [quay, 0.45, 0.6] }, { kind: "box", min: [0, 0, 0], max: [0.6, ledge, 0.6] }] },
    bodies: [{ ...boxBody("box", half, 2000, [quay + half[0] + 0.25 * dx, ledge + half[1] + 0.25 * dx, 0.6 - half[2] - 0.25 * dx], { velocity: [-0.3, 0.4, 0.2] }), spin: [2, -3, 8] }],
  };
  const solver = new Solver(device, scene, solverSettings(scene, { seed: BENCH_SEED, offline: true }));
  const g = solver.grid, statics = solidField(scene.solid).sdf, shape = scene.bodies![0]!.shape;
  const body = solver.bodies!.bodies[0]!;
  await solver.advanceFrameExact(1 / 240);
  const [ap, vel] = await readBuffers(device, [
    { buffer: (solver as unknown as { apertures: GPUBuffer }).apertures, byteLength: g.numFaces * 4 },
    { buffer: solver.gridVel, byteLength: g.numFaces * 4 },
  ]);
  // every closed face within three cells of the box: whose it is (the nearer surface's) and the speed it carries
  const dims = [[g.nx + 1, g.ny, g.nz], [g.nx, g.ny + 1, g.nz], [g.nx, g.ny, g.nz + 1]] as const, off = [0, g.offV, g.offW];
  const local = new Float64Array(3);
  let staticMax = 0, bodyMax = 0, staticFaces = 0, bodyFaces = 0;
  for (let a = 0; a < 3; a++) {
    const [nx, ny, nz] = dims[a]!;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const f = off[a]! + i + nx * (j + ny * k);
          if (ap![f]! !== 0) continue;
          const x: [number, number, number] = [(i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx];
          x[a] = [i, j, k][a]! * dx;
          const r = [x[0] - body.p[0]!, x[1] - body.p[1]!, x[2] - body.p[2]!];
          const [qx, qy, qz, qw] = [-body.q[0]!, -body.q[1]!, -body.q[2]!, body.q[3]!];
          const tx = 2 * (qy * r[2]! - qz * r[1]!), ty = 2 * (qz * r[0]! - qx * r[2]!), tz = 2 * (qx * r[1]! - qy * r[0]!);
          local[0] = r[0]! + qw * tx + (qy * tz - qz * ty); local[1] = r[1]! + qw * ty + (qz * tx - qx * tz); local[2] = r[2]! + qw * tz + (qx * ty - qy * tx);
          const db = shape.sdf(local[0]!, local[1]!, local[2]!);
          if (db > 3 * dx) continue;
          // the tank's walls are static too (outside the domain's box)
          const ds = Math.min(statics(x), x[0], x[1], x[2], 0.6 - x[0], 0.5 - x[1], 0.6 - x[2]);
          const u = Math.abs(vel![f]!);
          // (a face in the gap the box sits in, within a quarter cell of both, is either's: the box moves a little in a step)
          if (ds < db - 0.25 * dx) { staticFaces++; staticMax = Math.max(staticMax, u); }
          else if (db < ds - 0.25 * dx) { bodyFaces++; bodyMax = Math.max(bodyMax, u); }
        }
  }
  console.log(`beside: ${g.nx}x${g.ny}x${g.nz}, ${solver.numParticles} particles; closed faces within 3 cells of the box: ${staticFaces} the solids', ${bodyFaces} the box's`);
  check("beside: the fastest flow through a closed face of the quay, the ledge or the tank (m/s)", staticMax, 0, 1e-6);
  check("beside: the fastest through one of the box's own (m/s): its motion", bodyMax, 0.1);
  check("beside: closed faces of the solids next to the box (some, or the check is empty)", staticFaces, 20);
  solver.destroy();
}

if (!only || only.includes("shallow")) {
  // A light box resting in still water shallower than its draft: it stays put (no skating, no bobbing).
  const cellsPerMeter = 64, dx = 1 / cellsPerMeter, half: [number, number, number] = [0.04, 0.03, 0.05], density = 500, depth = 0.015;
  const scene: Scene = {
    name: "box in shallow water",
    domain: [0.5, 0.25, 0.3],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [0.5, depth, 0.3] }],
    gravity: 9.81,
    targetCfl: 4,
    bodies: [{ ...boxBody("box", half, density, [0.25, half[1] + 0.25 * dx, 0.15]), force: "drag", drag: { cd: 1, cf: 0.01, radiation: 0.3 } }],
  };
  const solver = new Solver(device, scene, solverSettings(scene, { seed: BENCH_SEED, offline: true }));
  const body = solver.bodies!.bodies[0]!;
  let moved = 0, fast = 0, p0: number[] = [];
  for (let t = 0.05; t <= 2 + 1e-3; t += 0.05) {
    await advanceTo(device, solver, t);
    // (from 0.25 s: it first settles the quarter cell it starts above the floor)
    if (t < 0.25 - 1e-3) continue;
    if (!p0.length) p0 = [...body.p];
    moved = Math.max(moved, Math.hypot(body.p[0]! - p0[0]!, body.p[1]! - p0[1]!, body.p[2]! - p0[2]!));
    fast = Math.max(fast, Math.hypot(body.v[0]!, body.v[1]!, body.v[2]!));
  }
  console.log(`shallow: ${solver.numParticles} particles; from 0.25 s the box moved at most ${moved.toFixed(4)} m, at most ${fast.toFixed(4)} m/s`);
  check("shallow: the box stays put (most it moves, m)", moved, 0, 0.005);
  check("shallow: no skating or bobbing (peak speed, m/s)", fast, 0, 0.05);
  solver.destroy();
}

if (!only || only.includes("jet")) {
  const cellsPerMeter = 64, dx = 1 / cellsPerMeter;
  const wall = 0.1, depth = 0.03, run = 3, band = 0.12, half: [number, number, number] = [0.04, 0.03, 0.05], density = 700;
  const scene: Scene = {
    name: "box in a run-up",
    domain: [1.2, 0.9, 0.3],
    cellsPerMeter,
    // (the stream in a band beside the box, never at it: the sheet climbs the wall next to the box)
    liquid: [{ min: [wall, 0, band], max: [1.2, depth, 0.3] }],
    gravity: 9.81,
    targetCfl: 4,
    solid: { shapes: [{ kind: "box", min: [0, 0, 0], max: [wall, 0.9, 0.3] }] },
    initialVelocity: { at: () => [-run, 0, 0], wgsl: `fn sceneInitialVelocity(p: vec3f) -> vec3f { return vec3f(${-run}, 0.0, 0.0); }` },
    bodies: [{ ...boxBody("box", half, density, [wall + half[0] + 0.25 * dx, half[1] + 0.25 * dx, band - half[2] - 0.5 * dx]), force: "drag", drag: { cd: 1, cf: 0.01, radiation: 0.3 } }],
  };
  const solver = new Solver(device, scene, solverSettings(scene, { seed: BENCH_SEED, offline: true }));
  const body = solver.bodies!.bodies[0]!, start = body.p[1]!;
  let top = start, jet = 0;
  for (let t = 0.02; t <= 1.2 + 1e-3; t += 0.02) {
    await advanceTo(device, solver, t);
    top = Math.max(top, body.p[1]!);
    const d = await solver.readDiagnostics();
    for (let i = 0; i < solver.numParticles; i++) if (d.positions[4 * i]! >= 0 && d.positions[4 * i]! < wall + 3 * dx) jet = Math.max(jet, d.positions[4 * i + 1]!);
  }
  console.log(`jet: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, ${solver.numParticles} particles; the run-up to ${jet.toFixed(3)} m, the box's centre from ${start.toFixed(4)} to at most ${top.toFixed(4)} m, at 1.2 s ${body.p[1]!.toFixed(4)} m`);
  check("jet: the run-up climbs the wall (m over the stream)", jet - depth, 0.2);
  check("jet: the box's rise over the run-up's (most)", (top - start) / (jet - depth), 0, 0.25);
  solver.destroy();
}

if (!only || only.includes("flood")) {
  // A light box resting on a dry floor, flooded by a dam break: water gets under it, it lifts off and floats.
  const cellsPerMeter = 64, dx = 1 / cellsPerMeter, half: [number, number, number] = [0.04, 0.03, 0.05], density = 500;
  const scene: Scene = {
    name: "box flooded",
    domain: [1.0, 0.5, 0.3],
    cellsPerMeter,
    liquid: [{ min: [0.6, 0, 0], max: [1.0, 0.36, 0.3] }],
    gravity: 9.81,
    targetCfl: 4,
    bodies: [{ ...boxBody("box", half, density, [0.2, half[1] + 0.25 * dx, 0.15]), force: "drag", drag: { cd: 1, cf: 0.01, radiation: 0.3 } }],
  };
  const solver = new Solver(device, scene, solverSettings(scene, { seed: BENCH_SEED, offline: true }));
  const body = solver.bodies!.bodies[0]!;
  let lift = 0;
  for (let t = 0.05; t <= 3 + 1e-3; t += 0.05) {
    await advanceTo(device, solver, t);
    if (t >= 2) lift += (body.p[1]! - half[1]) / 20;
  }
  // (settled depth ~0.144 m; floating at half its height, its bottom ~0.114 m up)
  console.log(`flood: ${solver.numParticles} particles; the box's bottom over the floor, mean of 2-3 s: ${lift.toFixed(4)} m`);
  // (the tank still sloshes at 2-3 s: the bound is lift-off, the draft is "float"'s to check)
  check("flood: the box lifts off and floats (bottom over the floor, m)", lift, 0.07, 0.2);
  solver.destroy();
}

if (!only || only.includes("ship")) {
  const { scene, solver } = createSimulation(device, "floatShip", { seed: BENCH_SEED, offline: true });
  const body = solver.bodies!.bodies[0]!;
  const vessel = scene.bodies![0]!.vessel!;
  await solver.syncParticleCount();
  console.log(`ship: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, ${solver.numParticles} particles, mass ${(solver.bodies!.massOf(0) / 1000).toFixed(0)} t`);
  const x0 = body.p[0]!;
  const keel: number[] = [], heel: number[] = [], trim: number[] = [];
  const wall = performance.now();
  const T = 20;
  for (let t = 0.25; t <= T + 1e-3; t += 0.25) {
    await advanceTo(device, solver, t);
    const [x, y, z, w] = [body.q[0]!, body.q[1]!, body.q[2]!, body.q[3]!];
    // the keel under the centre of gravity: its height less the cg's height turned
    keel.push(body.p[1]! - vessel.cg[1] * (1 - 2 * (x * x + z * z)));
    heel.push((Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + z * z)) * 180) / Math.PI);
    trim.push((Math.asin(Math.max(-1, Math.min(1, 2 * (w * z - x * y)))) * 180) / Math.PI);
  }
  const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
  const level = await surfaceLevel(solver, [x0 - 26, x0 + 26, scene.domain[2] / 2 - 8, scene.domain[2] / 2 + 8]);
  const draft = level - mean(keel.slice(-40));
  console.log(`  ${((performance.now() - wall) / 1000).toFixed(1)} s for ${T} s simulated; level ${level.toFixed(3)} m`);
  check("draft (m, mean of the last 10 s), design 3.70", draft, 3.55, 3.85);
  check("heel (deg, largest)", Math.max(...heel.map(Math.abs)), 0, 1);
  check("trim (deg, mean of the last 10 s)", Math.abs(mean(trim.slice(-40))), 0, 0.5);
  // (measured 2.25 m (2.34 before the rounded hull's sheer: unchanged under water), nearly all ahead: the bias of the face-pressure sum on a raked stem against a flat
  // transom, ~6 kN on 10 MN; a ship in the films holds station under its helm)
  check("drift (m in 20 s)", Math.hypot(body.p[0]! - x0, body.p[2]! - scene.domain[2] / 2), 0, 3);
  // (a narrow band: the particle count follows the band, not the water; its volume is the level, the
  // hull displacing what it was seeded without)
  check("water level away from the ship / 8 m", level / 8, 0.99, 1.01);
  solver.destroy();
}

/** The share of particles inside the box (deeper than a tenth of a cell). */
function insideBox(pos: Float32Array, n: number, p: Float64Array, q: Float64Array, half: number[]): number {
  let inside = 0;
  const [qx, qy, qz, qw] = [-q[0]!, -q[1]!, -q[2]!, q[3]!];
  for (let i = 0; i < n; i++) {
    const vx = pos[4 * i]! - p[0]!, vy = pos[4 * i + 1]! - p[1]!, vz = pos[4 * i + 2]! - p[2]!;
    const tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx);
    const b = [vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx)];
    if (b.every((v, a) => Math.abs(v) < half[a]! - 0.01)) inside++;
  }
  return inside / n;
}

process.exit(failed > 0 ? 1 : 0);
