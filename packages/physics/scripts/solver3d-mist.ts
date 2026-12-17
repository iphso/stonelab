// Charged mist on a frozen flow (docs/solver3d.md, "EHD as built") -- one case per JSON file.
//   vite-node scripts/solver3d-mist.ts -- <case.json> [gpu]
// The case names the field (an axisymmetric table, a uniform field, a dumped Solver3D disc-edge corona
// (phi.f32 + rho.f32 + meta.json), a Laplace stand-in on annular plates, or a 3D grid from another run), the gas
// velocity (1/7-power pipe or an axisymmetric table), the plates, the drop classes and the run options;
// writes <case.out> with per-class fates, exit charge, the radial distribution of what escapes, the
// residence statistics and (optionally) the radial residence bins. Validation drivers:
// validation/solver3d_mist/gate_*.py.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { buildElectrostatics, discElectrode, tubeElectrode, type Electrode } from "../src/solver3d/electrostatics.js";
import type { GridGeom } from "../src/solver3d/geometry.js";
import { IonCorona } from "../src/solver3d/ions.js";
import { ChargedMist, E_CHARGE, FATE, fieldFromPotential, pipeFlow, uniformInlet, type AxiTable, type ChargedMistOptions, type ParcelInit, type Plate } from "../src/solver3d/chargedMist.js";

const [caseArg, gpuArg = "1"] = process.argv.slice(2);
if (!caseArg) throw new Error("usage: solver3d-mist.ts <case.json> [gpu]");
const C = JSON.parse(readFileSync(caseArg, "utf8"));
await selectNvidiaGpu(gpuArg === "auto" ? "auto" : (Number(gpuArg) as never));
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => console.log("ERR", e.message) });

const f32 = (path: string) => { const b = readFileSync(path); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4).slice(); };
const table = (t: { nr: number; nz: number; dr: number; dz: number; file: string }): AxiTable => ({ nr: t.nr, nz: t.nz, dr: t.dr, dz: t.dz, data: f32(t.file) });

/** An annular plate with rounded edges, periodic in z (the deposition/stand-in electrode). */
function ringElectrode(p: Plate, potential: number, lz: number, name = "ring"): Electrode {
  const a = 0.5 * p.thickness;
  const rin = p.rIn > 0 ? p.rIn + a : -Infinity, rout = p.rOut - a;
  return {
    name, potential,
    sdf: (x, y, z) => {
      const r = Math.hypot(x, y);
      let dz = z - p.z;
      if (lz > 0) dz -= lz * Math.round(dz / lz);
      const dr = r < rin ? r - rin : r > rout ? r - rout : 0;
      return Math.hypot(dr, dz) - a;
    },
  };
}

function cellGrid(R: number, lz: number, hT: number): GridGeom {
  const nz = 4 * Math.max(1, Math.round(lz / hT / 4));
  const h = lz / nz;
  const nx = 16 * Math.ceil(((2 * R) / h + 4) / 16);
  return { nx, ny: nx, nz, h, hz: h, origin: [-0.5 * nx * h, -0.5 * nx * h, 0] };
}

let field: ChargedMistOptions["field"];
const F = C.field;
let fieldInfo: Record<string, unknown> = { kind: F.kind };
if (F.kind === "axi") {
  field = { kind: "axi", table: table(F.table) };
} else if (F.kind === "uniform") {
  field = { kind: "axi", table: { nr: 2, nz: 2, dr: C.R, dz: 1, data: new Float32Array(Array(4).fill([F.Er ?? 0, F.Ez ?? 0, F.n ?? 0, 0]).flat()) } };
} else if (F.kind === "e2dump") {
  // A dumped Solver3D sub-grid disc corona (meta.json with the disc cell, phi.f32, rho.f32): the same disc cell
  // rebuilt for the cut links, phi and rho read back.
  const meta = JSON.parse(readFileSync(`${F.dir}/meta.json`, "utf8"));
  const g: GridGeom = { nx: meta.nx, ny: meta.ny, nz: meta.nz, h: meta.h, hz: meta.hz, origin: meta.origin };
  const sys = buildElectrostatics(g, [discElectrode(meta.s / 2, meta.rd, meta.t, F.polarity, meta.s), tubeElectrode(meta.R, 0)]);
  const phi = f32(`${F.dir}/phi_${F.kV}.f32`);
  const rho = f32(`${F.dir}/rho_${F.kV}.f32`);
  const n = rho.map((v) => v / E_CHARGE);
  const data = fieldFromPotential(sys, phi, [F.polarity * F.kV * 1e3, 0], n);
  field = { kind: "grid", geom: g, data, periodic: true };
  fieldInfo = { ...fieldInfo, cells: g.nx * g.ny * g.nz, h: g.h };
} else if (F.kind === "laplace") {
  // STAND-IN: the Laplace field of the plates at voltage V on a z-periodic cell (h ~ F.h), with a uniform
  // ion density n0 in the gas (no corona model). Labelled as such in the output.
  const lz = C.platePeriod as number;
  const g = cellGrid(C.R, lz, F.h);
  const els = [...(C.plates as Plate[]).map((p, m) => ringElectrode(p, F.V, lz, `plate${m}`)), tubeElectrode(C.R, 0)];
  const sys = buildElectrostatics(g, els);
  const ions = new IonCorona(device, sys, { mobility: C.mobility, polarity: C.polarity, emitters: [] });
  ions.setPotentialScale(1);
  await ions.start();
  const { phi } = await ions.readFields();
  ions.destroy();
  const n = new Float32Array(g.nx * g.ny * g.nz);
  for (let c = 0; c < n.length; c++) n[c] = sys.gas[c] ? F.n0 : 0;
  if (F.annulus) {
    // ions only between r_in and R (tips emit outward to the wall)
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
      const c = i + g.nx * (j + g.ny * k);
      const r = Math.hypot(g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h);
      if (r < F.annulus) n[c] = 0;
    }
  }
  field = { kind: "grid", geom: g, data: fieldFromPotential(sys, phi, els.map((e) => e.potential), n), periodic: true };
  fieldInfo = { ...fieldInfo, standIn: true, cells: g.nx * g.ny * g.nz, h: g.h, V: F.V, n0: F.n0, annulus: F.annulus ?? 0 };
} else if (F.kind === "grid") {
  // A 3D field from another run: meta JSON {nx, ny, nz, h, hz, origin, periodic, sectors?} and a vec4 f32 file
  // (E_x, E_y, E_z, n_ion) per cell, index i + nx (j + ny k).
  const meta = JSON.parse(readFileSync(F.meta, "utf8"));
  const g: GridGeom = { nx: meta.nx, ny: meta.ny, nz: meta.nz, h: meta.h, hz: meta.hz, origin: meta.origin };
  field = { kind: "grid", geom: g, data: f32(F.data), periodic: !!meta.periodic, sectors: meta.sectors ?? 0 };
  fieldInfo = { ...fieldInfo, cells: g.nx * g.ny * g.nz, h: g.h, sectors: meta.sectors ?? 0 };
} else throw new Error(`unknown field kind ${F.kind}`);

const pf = pipeFlow(C.U, C.R);
const velocity = C.velocity ? table(C.velocity) : undefined;
// a 3D (u, v, w, D) table on the field's grid (vec4 f32, the field's cell order)
const velocity3d = C.velocity3d ? f32(C.velocity3d) : undefined;
const inl = C.inlet;
const radii: number[] = inl.radii;
const nf: number[] = inl.numberFlows ?? radii.map(() => 1);
let uIn = (r: number) => pf.Umax * Math.max(1 - r / C.R, 0) ** (1 / 7);
if (inl.profile === "grid3d" && velocity3d && field.kind === "grid") {
  // well mixed upstream: the inlet number flux follows the table's azimuthal mean w(r) in the layer at z0
  const g = field.geom;
  const k = Math.min(g.nz - 1, Math.max(0, Math.round((((C.z0 - g.origin[2]) % (g.nz * g.hz)) + g.nz * g.hz) % (g.nz * g.hz) / g.hz - 0.5)));
  const nb = 150, acc = new Float64Array(nb), cnt = new Float64Array(nb);
  for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
    const r = Math.hypot(g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h);
    const b = Math.floor((r / C.R) * nb);
    if (b >= nb) continue;
    acc[b] += velocity3d[4 * (i + g.nx * (j + g.ny * k)) + 2]!;
    cnt[b]++;
  }
  const wr = Array.from(acc, (v, b) => (cnt[b] ? v / cnt[b]! : 0));
  uIn = (r: number) => Math.max(0, wr[Math.min(nb - 1, Math.floor((r / C.R) * nb))]!);
} else if (inl.profile === "table" && velocity) {
  // well mixed upstream: uniform concentration, so the inlet number flux follows the table's own u_z(r) at z0
  const v = velocity;
  const j = Math.min(v.nz - 1, Math.max(0, Math.round((((C.z0 % (v.nz * v.dz)) + v.nz * v.dz) % (v.nz * v.dz)) / v.dz - 0.5)));
  uIn = (r: number) => {
    const fr = Math.min(Math.max(r / v.dr - 0.5, 0), v.nr - 1.0001);
    const i = Math.floor(fr), t = fr - i;
    return Math.max(0, (1 - t) * v.data[4 * (i + v.nr * j) + 1]! + t * v.data[4 * (i + 1 + v.nr * j) + 1]!);
  };
}
let parcels: ParcelInit = uniformInlet(radii, nf, inl.perClass, C.R, C.z0, uIn, C.seed ?? 1, inl.q0);
if (inl.fixedRadius !== undefined) {
  // gate b: every parcel at one point
  for (let m = 0; m < parcels.x.length; m++) { parcels.x[m] = inl.fixedRadius; parcels.y[m] = 0; }
}
const opts: ChargedMistOptions = {
  R: C.R, U: C.U, z0: C.z0, z1: C.z1, field, velocity, plates: C.plates ?? [], platePeriod: C.platePeriod ?? 0,
  velocity3d, inertia: C.inertia ?? "none",
  mobility: C.mobility ?? 2e-4, polarity: C.polarity ?? 1, gravityZ: C.gravityZ ?? -1, dScale: C.dScale ?? 1,
  dtMax: C.dtMax, cfl: C.cfl, cflDiffusion: C.cflDiffusion, noPenetration: C.noPenetration, hMin: C.hMin, substeps: C.substeps, maxSteps: C.maxSteps, charging: C.charging,
  frozen: C.frozen, reflectWall: C.reflectWall, noDispersion: C.noDispersion, noDrift: C.noDrift, radialBins: C.radialBins ?? 0, seed: C.seed ?? 1,
};

const times: number[] = C.times ?? [0];
const results: unknown[] = [];
for (const tEnd of times) {
  const o = { ...opts };
  if (C.frozen) { o.dtMax = C.dtMax; o.maxSteps = Math.max(1, Math.round(tEnd / C.dtMax)); }
  const mist = new ChargedMist(device, o, parcels, radii.length);
  const res = await mist.run(C.batch ?? 8, C.verbose ? (a, d) => console.log(`  alive ${a} after ${d} dispatches`) : undefined);
  mist.destroy();
  const k = radii.length;
  const nRad = C.exitBins ?? 15;
  const per = radii.map((a, c) => {
    let tot = 0, ex = 0, wall = 0, plate = 0, alive = 0, qSum = 0, qN = 0, tw = 0, twAll = 0, steps = 0, nPc = 0;
    const exitR = new Array(nRad).fill(0), inR = new Array(nRad).fill(0), escIn = new Array(nRad).fill(0), wallZ = new Array(20).fill(0);
    const qs: number[] = [];
    for (let m = 0; m < res.state.length; m++) {
      if (parcels.cls[m] !== c) continue;
      const w = parcels.w[m]!;
      tot += w; nPc++;
      steps += res.steps[m]!;
      const r0 = Math.hypot(parcels.x[m]!, parcels.y[m]!);
      const b0 = Math.min(nRad - 1, Math.floor((r0 / C.R) * nRad));
      inR[b0] += w;
      if (res.state[m] === FATE.EXITED) escIn[b0] += w;
      twAll += w * res.tRes[m]!;
      qs.push(res.q[m]!);
      const s = res.state[m]!;
      if (s === FATE.EXITED) {
        ex += w; qSum += w * res.q[m]!; qN += w; tw += w * res.tRes[m]!;
        exitR[Math.min(nRad - 1, Math.floor((Math.hypot(res.x[m]!, res.y[m]!) / C.R) * nRad))] += w;
      } else if (s === FATE.WALL) {
        wall += w;
        wallZ[Math.min(19, Math.max(0, Math.floor(((res.z[m]! - C.z0) / (C.z1 - C.z0)) * 20)))] += w;
      } else if (s === FATE.PLATE) plate += w;
      else alive += w;
    }
    qs.sort((a_, b_) => a_ - b_);
    return {
      a, d_um: 2 * a * 1e6, parcels: nPc, escaped: ex / tot, wall: wall / tot, plate: plate / tot, stalled: alive / tot,
      closure: (ex + wall + plate + alive) / tot - 1,
      exitCharge: qN ? qSum / qN : 0, chargeMedian: qs[qs.length >> 1] ?? 0, chargeMean: qs.reduce((x, y) => x + y, 0) / Math.max(qs.length, 1),
      meanResidenceExited: qN ? tw / qN : 0, holdUpPerFlow: twAll / tot, meanSteps: steps / Math.max(nPc, 1),
      exitRadial: exitR.map((v) => v / tot), inletRadial: inR.map((v) => v / tot), escapedByInletRadius: escIn.map((v, b) => (inR[b] ? v / inR[b] : 0)),
      wallZ: wallZ.map((v) => v / tot),
    };
  });
  const bins = res.bins ? Array.from({ length: k }, (_, c) => Array.from(res.bins!.slice(c * (C.radialBins as number), (c + 1) * (C.radialBins as number)))) : undefined;
  results.push({ t: tEnd, ms: Math.round(res.ms), classes: per, bins, qAll: C.frozen ? Array.from(res.q) : undefined, aAll: C.frozen ? Array.from(parcels.a) : undefined });
  console.log(JSON.stringify({ t: tEnd, ms: Math.round(res.ms), classes: per.map((p) => ({ d_um: p.d_um, escaped: +p.escaped.toFixed(4), wall: +p.wall.toFixed(4), plate: +p.plate.toFixed(4), stalled: p.stalled, exitCharge: p.exitCharge, meanSteps: Math.round(p.meanSteps) })) }));
}
const out = { case: caseArg, field: fieldInfo, uStar: pf.uStar, Umax: pf.Umax, results };
if (C.out) { mkdirSync(dirname(C.out), { recursive: true }); writeFileSync(C.out, JSON.stringify(out)); }
process.exit(0);
