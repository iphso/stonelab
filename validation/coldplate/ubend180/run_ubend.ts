// Rung 22: turbulent flow through a 180-degree bend of square cross-section -- the hairpin turn of a
// serpentine cold plate. ERCOFTAC Classic Collection case 006 (CC BY-NC-SA 4.0): Choi, Moon & Yang
// (1990, Proc. Int. Symp. Eng. Turbulence Modelling and Measurement, Dubrovnik), rotatable hot wire;
// the same bend as Chang, Humphrey & Modavi (1983, PhysicoChem. Hydrodyn. 4:243).
// D = 88.9 mm, centreline radius Rc = 3.357 D (r_i 2.857 D, r_o 3.857 D), air, W_B = 11 m/s,
// Re = W_B D / nu = 56 690; fully developed inflow after ~30 D of straight duct. Data: W, V, U / W_B on
// 4 x 14 points over the half section at Psi = 0, 45, 90, 135, 180 degrees (data/sqd-vel-*.dat:
// x/D from a side wall (0) to the symmetry plane (0.5), y/D from the inner (0) to the outer wall (1);
// W streamwise, V radial (+ outward), U spanwise (+ toward the symmetry plane)), plus a developed
// inlet profile (data/inlet-data.dat, half section, U V W k eps). No pressure data; measurement errors
// "analysed but no published values".
//
// Geometry (as bend90/run_bend.ts): centre of curvature at the origin, the bend in x >= 0 from polar
// angle +90 to -90 degrees (clockwise); inlet duct along +x at y in [r_i, r_o], outlet duct along -x at
// y in [-r_o, -r_i]; both open on the x- side. Half the span, z in [0, D/2]: symmetry at z = 0, wall
// at z = D/2. The straight ducts' walls lie on grid faces; the curved walls cut the cells.
// Inflow (INLET): "data" (default) the measured developed profile LUP (default 3 D; ERCOFTAC suggests
// at least 1 D) upstream, with the inflow turbulence intensity from its k; "uniform" a plug flow LUP
// upstream (set LUP ~ 30 D, the experiment's straight). SST, k-based wall function, linear upwind.
// Reported: RMS of W/W_B (streamwise, 280 points) and of the secondary velocity (V, U) against the
// data, per station; loss K = (p_in - p_out)/(rho W_B^2 / 2) between 1 D upstream and 1 D downstream.
// Usage: npx vite-node run_ubend.ts [cells across D, default 20]   env: RE, INLET (data | uniform | lam), LUP (duct lengths, in D), HUP
//   (streamwise cell multiple in the ducts, 2), MAXSST, LOG, SHOW=1, OUT (json), NOSST (laminar check)
import { readFileSync, writeFileSync } from "node:fs";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { FlowSolver, schemeFlag } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";
import { GpuSst } from "../../../packages/physics/src/coldplate/gpuSst";
import { SstModel } from "../../../packages/physics/src/coldplate/rans";
import { cutCellApertures, orientOutward } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, axisFaces } from "../../../packages/physics/src/coldplate/grid";

const nD = Number(process.argv[2] ?? 20);
const D = 88.9, h = D / nD, ri = 2.857 * D, ro = 3.857 * D, Hs = D / 2; // mm
const inletKind = process.env.INLET ?? "data";
// Both ducts open on the x- face, so they have the same length L.
const Lup = Number(process.env.LUP ?? (inletKind === "data" ? 3 : 30)) * D, Ld = Lup;
const hUp = Number(process.env.HUP ?? 2) * h;
const Wb = 11, Re = Number(process.env.RE ?? 56690), rho = 1.2, mu = (rho * Wb * D * 1e-3) / Re;
const here = (f: string) => new URL(`./data/${f}`, import.meta.url);

// Measured stations: rows x/D, y/D, W, V, U.
const PSI = [0, 45, 90, 135, 180];
const stations = PSI.map((psi) => ({
  psi,
  rows: readFileSync(here(`sqd-vel-${String(psi).padStart(3, "0")}.dat`), "utf8").split("\n").filter((l) => /^\s*[\d.-]/.test(l)).map((l) => l.trim().split(/\s+/).map(Number) as [number, number, number, number, number]),
}));

// Inlet profile (x half-span from the side wall, y across the duct, m; u v w k eps) -> bilinear W and mean k.
const inl = readFileSync(here("inlet-data.dat"), "utf8").split("\n").filter((l) => /^\s*[\d.-]/.test(l)).map((l) => l.trim().split(/\s+/).map(Number));
const ixs = [...new Set(inl.map((r) => r[0]!))].sort((a, b) => a - b), iys = [...new Set(inl.map((r) => r[1]!))].sort((a, b) => a - b);
const Wtab = new Float64Array(ixs.length * iys.length), Ktab = new Float64Array(ixs.length * iys.length);
for (const r of inl) { const q = ixs.indexOf(r[0]!) + ixs.length * iys.indexOf(r[1]!); Wtab[q] = r[4]!; Ktab[q] = r[5]!; }
const bil = (tab: Float64Array, xm: number, ym: number) => {
  const f = (c: number[], v: number) => { let i = 0; while (i < c.length - 2 && c[i + 1]! < v) i++; return [i, Math.max(0, Math.min(1, (v - c[i]!) / (c[i + 1]! - c[i]!)))] as const; };
  const [i, a] = f(ixs, xm), [j, b] = f(iys, ym), n = ixs.length;
  return (1 - a) * (1 - b) * tab[i + n * j]! + a * (1 - b) * tab[i + 1 + n * j]! + (1 - a) * b * tab[i + n * (j + 1)]! + a * b * tab[i + 1 + n * (j + 1)]!;
};
// Mean W and k over the half section (quadrature) to scale W to W_B exactly and set the intensity.
let wMean = 0, kMean = 0; const NQ = 60;
for (let p = 0; p < NQ; p++) for (let q = 0; q < NQ; q++) { const xm = ((p + 0.5) / NQ) * (Hs * 1e-3), ym = ((q + 0.5) / NQ) * (D * 1e-3); wMean += bil(Wtab, xm, ym); kMean += bil(Ktab, xm, ym); }
wMean /= NQ * NQ; kMean /= NQ * NQ;
const intensity = inletKind === "data" ? Math.sqrt((2 / 3) * kMean) / wMean : Number(process.env.INT ?? 0.03);
// Inlet face: y in [ri, ro] (mm), z from the symmetry plane; data x = Hs - z (from the side wall).
// INLET=lam: the fully developed laminar square-duct profile (series solution, Shah & London), mean W_B.
const lamW = (() => {
  const a = 0.5, f = (Y: number, Z: number) => { // Y, Z in [-a, a]
    let s = 0;
    for (let n = 1; n < 60; n += 2) s += ((-1) ** ((n - 1) / 2) / n ** 3) * (1 - Math.cosh((n * Math.PI * Z) / (2 * a)) / Math.cosh((n * Math.PI) / 2)) * Math.cos((n * Math.PI * Y) / (2 * a));
    return s;
  };
  let m = 0; const NQ = 80;
  for (let p = 0; p < NQ; p++) for (let q = 0; q < NQ; q++) m += f(-a + ((p + 0.5) / NQ) * 2 * a, -a + ((q + 0.5) / NQ) * 2 * a);
  m /= NQ * NQ;
  return (y: number, z: number) => (Wb * f((y * 1e3 - 0.5 * (ri + ro)) / D, (z * 1e3) / D)) / m;
})();
const inletW = inletKind === "data" ? (y: number, z: number) => (Wb * bil(Wtab, Hs * 1e-3 - z, y - ri * 1e-3)) / wMean : inletKind === "lam" ? lamW : () => Wb;

// Grid (mm -> m): uniform h over the bend [0, ro] x [-ro, ro], hUp along the straight ducts.
const mm = (f: Float64Array) => f.map((v) => v * 1e-3);
const Lx = Math.max(Lup, Ld);
const xs = mm(axisFaces([{ length: Lx, n: Math.round(Lx / hUp) }, { length: ro, n: Math.round(ro / h) }], -Lx));
const ys = mm(axisFaces([{ length: 2 * ro, n: Math.round((2 * ro) / h) }], -ro));
const zs = mm(axisFaces([{ length: Hs, n: Math.round(Hs / h) }]));
const grid = new Grid3(xs, ys, zs);

// Coolant volume: the swept square from the inlet plane round the bend to the outlet plane.
const nArc = 1440, ext = 5;
const inner: [number, number][] = [[-Lup - ext, ri]], outer: [number, number][] = [[-Lup - ext, ro]];
for (let q = 0; q <= nArc; q++) {
  const phi = Math.PI / 2 - (q / nArc) * Math.PI;
  inner.push([ri * Math.cos(phi), ri * Math.sin(phi)]);
  outer.push([ro * Math.cos(phi), ro * Math.sin(phi)]);
}
inner.push([-Ld - ext, -ri]); outer.push([-Ld - ext, -ro]);
const pos: number[] = [], idx: number[] = [];
const z0 = -ext, z1 = Hs + ext, m = inner.length;
const V = (q: number, s: number, t: number) => 4 * q + 2 * s + t;
for (let q = 0; q < m; q++) for (const s of [0, 1]) for (const t of [0, 1]) { const p = s ? outer[q]! : inner[q]!; pos.push(p[0], p[1], t ? z1 : z0); }
const quad = (a: number, b: number, c: number, d: number) => idx.push(a, b, c, a, c, d);
for (let q = 0; q + 1 < m; q++) {
  quad(V(q, 0, 0), V(q + 1, 0, 0), V(q + 1, 0, 1), V(q, 0, 1));
  quad(V(q, 1, 0), V(q, 1, 1), V(q + 1, 1, 1), V(q + 1, 1, 0));
  quad(V(q, 0, 0), V(q, 1, 0), V(q + 1, 1, 0), V(q + 1, 0, 0));
  quad(V(q, 0, 1), V(q + 1, 0, 1), V(q + 1, 1, 1), V(q, 1, 1));
}
quad(V(0, 0, 0), V(0, 0, 1), V(0, 1, 1), V(0, 1, 0));
quad(V(m - 1, 0, 0), V(m - 1, 1, 0), V(m - 1, 1, 1), V(m - 1, 0, 1));
const mesh = orientOutward({ positions: new Float32Array(pos), indices: new Uint32Array(idx) });
const cut = cutCellApertures(grid, () => true, [mesh], 1e-3, 8, Number(process.env.MINFRAC ?? 0.02), true);
const flow = new FlowSolver({
  grid, rho, mu, fluid: cut.fluid, apert: cut.apert, vfrac: cut.vfrac,
  boundaries: [
    { name: "inlet", side: "x-", kind: "inlet", velocity: (_x, y, z) => inletW(y, z), rect: [ri * 1e-3, ro * 1e-3, 0, Hs * 1e-3] },
    { name: "outlet", side: "x-", kind: "outlet", p: 0, rect: [-ro * 1e-3, -ri * 1e-3, 0, Hs * 1e-3] },
    { name: "sym", side: "z-", kind: "symmetry" },
  ],
});

if (process.env.CLOSEDCONV === "0") flow.closedFaceConvection = false; // the discretisation before 2026-12-16
if (process.env.POT !== "0") { const r = flow.potentialInit(); if (!r.converged) console.log("potential start: pressure solve not converged"); }
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxBufferSize", "maxStorageBufferBindingSize"] });
const t0 = performance.now();
const gs = new GpuSimplec(device, flow, { alphaU: Number(process.env.ALPHA ?? 0.7), ...(process.env.SCHEME ? { scheme: process.env.SCHEME as "vanleer" | "central" | "linearUpwind" } : {}) });
let fr: Awaited<ReturnType<GpuSimplec["solve"]>>;
let sstIters = 0;
let sstNut: Float64Array | null = null;
let sstRef: SstModel | null = null;
if (process.env.NOSST) fr = await gs.solve({ tol: 1e-6, maxOuter: 6000, stall: 1000 });
else {
  const sst = new SstModel(flow, { intensity, length: 0.07 * D * 1e-3, wallFunction: "k" });
  sst.applyNearWall();
  gs.setMu(flow.mu);
  const gsst = await GpuSst.create(device, gs, sst);
  let r = await gs.solve({ tol: 1e-9, maxOuter: 20, stall: 100000, project: false });
  for (; sstIters < Number(process.env.MAXSST ?? 1500); sstIters++) {
    r = await gs.solve({ tol: 1e-9, maxOuter: 20, stall: 100000, project: false });
    const su = await gsst.update();
    const h0 = r.history[r.history.length - 1]!;
    if (process.env.LOG && sstIters % 50 === 0) console.log(`sst ${sstIters}: mass ${h0[0].toExponential(1)} mom ${h0[1].toExponential(1)} nut max/nu ${(su.nutMax / (mu / rho)).toFixed(0)} dNut ${su.dNut.toExponential(1)}`);
    if (su.dNut < 1e-5 && h0[1] < 1e-6) break;
  }
  await gsst.download();
  sstNut = sst.nut;
  sstRef = sst;
  if (process.env.FROZEN) {
    // Diagnostic (as bend90/run_bend.ts): another solution's eddy viscosity (float64 rows x, y, z, nut,
    // omega, k in m; OpenFOAM's from openfoam/nut_dump.py) by nearest cell centre, frozen into mu_eff;
    // the wall-function viscosity stays this solver's. Then the flow alone to convergence.
    const raw = new Float64Array(readFileSync(process.env.FROZEN).buffer.slice(0));
    const m = raw.length / 6, cellH = h * 1e-3, hash = new Map<string, number[]>();
    const key = (x: number, y: number, z: number) => `${Math.floor(x / cellH)},${Math.floor(y / cellH)},${Math.floor(z / cellH)}`;
    for (let q = 0; q < m; q++) { const kq = key(raw[6 * q]!, raw[6 * q + 1]!, raw[6 * q + 2]!); (hash.get(kq) ?? hash.set(kq, []).get(kq)!).push(q); }
    for (let k = 0; k < grid.nz; k++) for (let j = 0; j < grid.ny; j++) for (let i = 0; i < grid.nx; i++) {
      const c = grid.idx(i, j, k);
      if (!cut.fluid[c]) continue;
      const x = grid.xc[i]!, y = grid.yc[j]!, z = grid.zc[k]!;
      let best = -1, bd = Infinity;
      const [bx, by, bz] = [Math.floor(x / cellH), Math.floor(y / cellH), Math.floor(z / cellH)];
      for (let dx = -2; dx <= 2; dx++) for (let dy = -2; dy <= 2; dy++) for (let dz = -2; dz <= 2; dz++)
        for (const q of hash.get(`${bx + dx},${by + dy},${bz + dz}`) ?? []) {
          const d = (raw[6 * q]! - x) ** 2 + (raw[6 * q + 1]! - y) ** 2 + (raw[6 * q + 2]! - z) ** 2;
          if (d < bd) { bd = d; best = q; }
        }
      if (best >= 0) { flow.mu[c] = mu + rho * raw[6 * best + 3]!; sst.nut[c] = raw[6 * best + 3]!; }
    }
    gs.setMu(flow.mu);
    fr = await gs.solve({ tol: 1e-8, maxOuter: 4000, stall: 100000 });
    console.log(`frozen nut from ${process.env.FROZEN}: outer ${fr.outer} converged ${fr.converged}`);
  } else fr = await gs.solve({ tol: 1e-9, maxOuter: 300, stall: 100000 });
}
await gs.download();
const secs = (performance.now() - t0) / 1e3;

// Cell-centred velocity; trilinear sampling over flow cells (vfrac >= 0.5), weights renormalised.
const { nx, ny, nz } = grid;
const cu = [new Float64Array(grid.n), new Float64Array(grid.n), new Float64Array(grid.n)];
for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
  const c = grid.idx(i, j, k);
  if (!cut.fluid[c]) continue;
  cu[0]![c] = 0.5 * (flow.vel[0]![i + (nx + 1) * (j + ny * k)]! + flow.vel[0]![i + 1 + (nx + 1) * (j + ny * k)]!);
  cu[1]![c] = 0.5 * (flow.vel[1]![i + nx * (j + (ny + 1) * k)]! + flow.vel[1]![i + nx * (j + 1 + (ny + 1) * k)]!);
  cu[2]![c] = 0.5 * (flow.vel[2]![i + nx * (j + ny * k)]! + flow.vel[2]![i + nx * (j + ny * (k + 1))]!);
}
const loc = (c: Float64Array, v: number): [number, number] => {
  if (v <= c[0]!) return [0, 0];
  let i = 0;
  while (i < c.length - 2 && c[i + 1]! < v) i++;
  return [i, Math.min(1, (v - c[i]!) / (c[i + 1]! - c[i]!))];
};
function sample(x: number, y: number, z: number): [number, number, number] {
  const [i, a] = loc(grid.xc, x * 1e-3), [j, b] = loc(grid.yc, y * 1e-3), [k, c] = loc(grid.zc, z * 1e-3);
  const out: [number, number, number] = [0, 0, 0];
  let W = 0;
  for (const [di, wa] of [[0, 1 - a], [1, a]] as const) for (const [dj, wb] of [[0, 1 - b], [1, b]] as const) for (const [dk, wc] of [[0, 1 - c], [1, c]] as const) {
    const w = wa * wb * wc;
    const cc = grid.idx(Math.min(i + di, nx - 1), Math.min(j + dj, ny - 1), Math.min(k + dk, nz - 1));
    if (w === 0 || !cut.fluid[cc] || cut.vfrac[cc]! < 0.5) continue;
    for (let d = 0; d < 3; d++) out[d] += w * cu[d]![cc]!;
    W += w;
  }
  return W > 0 ? [out[0] / W, out[1] / W, out[2] / W] : [NaN, NaN, NaN];
}
/** (W, V, U) / W_B at station psi, data point (x/D from the side wall, y/D from the inner wall). */
function wvu(psi: number, xD: number, yD: number): [number, number, number] {
  const phi = ((90 - psi) * Math.PI) / 180, r = ri + yD * D, z = Hs - xD * D;
  const v = sample(r * Math.cos(phi), r * Math.sin(phi), z);
  const W = v[0] * Math.sin(phi) - v[1] * Math.cos(phi), Vr = v[0] * Math.cos(phi) + v[1] * Math.sin(phi);
  return [W / Wb, Vr / Wb, -v[2] / Wb];
}
// Section-mean pressure 1 D upstream (inlet duct, x = -D) and 1 D downstream (outlet duct, x = -D).
const secP = (yLo: number, yHi: number) => {
  let s = 0, A = 0;
  const i = grid.xc.findIndex((v) => v > -D * 1e-3);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) {
    const c = grid.idx(i, j, k);
    if (!cut.fluid[c] || grid.yc[j]! < yLo * 1e-3 || grid.yc[j]! > yHi * 1e-3) continue;
    const a = grid.dy[j]! * grid.dz[k]!;
    s += flow.p[c]! * a; A += a;
  }
  return s / A;
};
const K = (secP(ri, ro) - secP(-ro, -ri)) / (0.5 * rho * Wb * Wb);

// BINS=1: 0.25 D bins along the centreline path (s / D: < 0 inlet duct, 0 - pi Rc/D the bend, beyond it
// the outlet duct): volume means of p and |U|^2 / 2 (/ W_B^2 / 2), the total-pressure loss from the
// first bin, and nu_t / nu -- as openfoam/bins.py for the OpenFOAM fields.
if (process.env.BINS) {
  const Rc = 0.5 * (ri + ro), bins = new Map<number, number[]>();
  const nutF = sstNut;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = grid.idx(i, j, k);
    if (!cut.fluid[c]) continue;
    const x = grid.xc[i]! * 1e3, y = grid.yc[j]! * 1e3;
    const s = x < 0 ? (y > 0 ? x : Math.PI * Rc - x) : (Math.PI / 2 - Math.atan2(y, x)) * Rc;
    const b = Math.floor(s / (0.25 * D)), v = grid.dx[i]! * grid.dy[j]! * grid.dz[k]! * cut.vfrac[c]!;
    const a = bins.get(b) ?? [0, 0, 0, 0];
    a[0] += v; a[1] += (v * flow.p[c]!) / rho; a[2] += v * 0.5 * (cu[0]![c]! ** 2 + cu[1]![c]! ** 2 + cu[2]![c]! ** 2); a[3] += (v * (nutF ? nutF[c]! : 0)) / (mu / rho);
    bins.set(b, a);
  }
  const q = 0.5 * Wb * Wb;
  let ref: number | null = null;
  for (const b of [...bins.keys()].sort((u, w) => u - w)) {
    const a = bins.get(b)!, P = a[1]! / a[0]! / q, KE = a[2]! / a[0]! / q;
    ref ??= P + KE;
    console.log(`s/D ${(b * 0.25).toFixed(2).padStart(6)}  p ${P.toFixed(3).padStart(7)}  ke ${KE.toFixed(3)}  p0loss ${(ref - P - KE).toFixed(3).padStart(6)}  nut/nu ${(a[3]! / a[0]!).toFixed(1).padStart(6)}`);
  }
}

// WALLTAU=1: the wall-function shear per wall (inner, outer curved; top flat) by sector (inlet duct
// -2 D..0, bend Psi 0-45 ... 135-180, outlet duct 0..-2 D), area-weighted Cf = tau / (rho W_B^2 / 2) with
// tau = muWall |u| / yw (the shear the wall function intends) and, for the curved walls, "applied / intended":
// the force the momentum equation's projected partial-face shear puts along the wall, muWall (u |A_y| +
// v |A_x|) . t / yw, over tau times the wall area -- as openfoam/walls.py reports OpenFOAM's wallShearStress.
if (process.env.WALLTAU && sstRef) {
  const yw = sstRef.yw, Rc = 0.5 * (ri + ro);
  const acc = new Map<string, [number, number, number]>(); // sum tau A, sum A, sum applied
  const ax = cut.apert[0], ay = cut.apert[1];
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = grid.idx(i, j, k);
    if (!cut.fluid[c] || !(yw[c]! > 0)) continue;
    const x = grid.xc[i]! * 1e3, y = grid.yc[j]! * 1e3;
    let sec: string;
    if (x < 0) { if (x < -2 * D) continue; sec = y > 0 ? "a inlet duct" : "z outlet duct"; }
    else { const s4 = Math.min(3, Math.floor((90 - (Math.atan2(y, x) * 180) / Math.PI) / 45)); sec = `bend ${s4 * 45}-${(s4 + 1) * 45}`; }
    const mw = Number.isNaN(flow.muWall[c]!) ? mu : flow.muWall[c]!;
    const u = cu[0]![c]!, v = cu[1]![c]!, w = cu[2]![c]!, sp = Math.hypot(u, v, w);
    const tau = (mw * sp) / yw[c]!;
    const dx = grid.dx[i]!, dy = grid.dy[j]!, dz = grid.dz[k]!;
    const Ax = (ax[i + (nx + 1) * (j + ny * k)]! - ax[i + 1 + (nx + 1) * (j + ny * k)]!) * dy * dz;
    const Ay = (ay[i + nx * (j + (ny + 1) * k)]! - ay[i + nx * (j + 1 + (ny + 1) * k)]!) * dx * dz;
    const Aw = Math.hypot(Ax, Ay);
    if (Aw > 1e-3 * dx * dz) {
      const r = Math.hypot(x, y), wall = x < 0 ? (Math.abs(Math.abs(y) - ri) < Math.abs(Math.abs(y) - ro) ? "inner" : "outer") : r < Rc ? "inner" : "outer";
      // In-plane tangent of the wall (normal (Ax, Ay) / Aw), oriented with the flow.
      let tx = -Ay / Aw, ty = Ax / Aw;
      if (tx * u + ty * v < 0) { tx = -tx; ty = -ty; }
      const applied = (mw * (u * Math.abs(Ay) * tx + v * Math.abs(Ax) * ty)) / yw[c]!;
      const key = `${sec} ${wall}`, a = acc.get(key) ?? [0, 0, 0];
      a[0] += tau * Aw; a[1] += Aw; a[2] += applied; acc.set(key, a);
    }
    if (k === nz - 1) {
      const key = `${sec} top`, a = acc.get(key) ?? [0, 0, 0], At = dx * dy * cut.vfrac[c]!;
      a[0] += tau * At; a[1] += At; a[2] += tau * At; acc.set(key, a);
    }
  }
  const q = 0.5 * rho * Wb * Wb;
  for (const [key, [tA, A, ap]] of [...acc.entries()].sort()) console.log(`wall ${key.padEnd(22)} Cf ${(tA / A / q).toFixed(5)}  area ${(A * 1e4).toFixed(1)} cm2  applied/intended ${(ap / tA).toFixed(3)}`);
}

// ENERGY=1: the mechanical-energy budget of the converged discrete solution between the two loss planes
// (x = -D in both ducts), in units of Q rho W_B^2 / 2 (so comparable with K):
//   flux   = net (p + rho |u|^2 / 2) u . n inflow through the two planes (the total-pressure loss);
//   wall   = sum over faces of the momentum equation's wall-shear coefficient times u_f^2 (the work of the
//            wall shear: its coefficients are a_P with this solver's muWall minus a_P with no wall shear);
//   visc   = 1/2 sum over face pairs of the diffusion coefficient times (u_f - u_nb)^2 (a_N with mu minus
//            a_N with mu -> 0);
//   fixed  = diffusion into fixed neighbour faces along the component's own axis (closed by a wall, or
//            the inlet), which sits on the diagonal: (a_P - a_P(mu -> 0)) - wall - sum of the a_N parts, times u_f^2;
//   rest   = flux - wall - visc - fixed: dissipation by the convection discretisation (and the terms left out --
//            diffusion into closed faces, the transposed-gradient part), the scheme's numerical loss.
if (process.env.ENERGY) {
  const W = (flow as unknown as { work: { aP: Float64Array; aN: Float64Array; bS: Float64Array; nb: Int32Array }[] }).work;
  const muSave = flow.mu.slice(), mwSave = flow.muWall.slice();
  const tiny = 1e-30;
  const xF = [grid.xf, grid.yf, grid.zf];
  const inside = (a: number, f: number) => {
    // Face centre x (mm) > -D: the control volume between the planes.
    const d0 = a === 0 ? nx + 1 : nx;
    const i = f % d0;
    const x = a === 0 ? grid.xf[i]! : grid.xc[i]!;
    return x * 1e3 > -D + 1e-6;
  };
  void xF;
  const sch = schemeFlag((process.env.SCHEME ?? "linearUpwind") as "vanleer" | "central" | "linearUpwind");
  const assemble = (a: number) => { flow.momentum(a, 1, 1, 0, sch); const w = W[a]!; return { aP: w.aP.slice(), aN: w.aN.slice(), bS: w.bS.slice(), nb: w.nb.slice() }; };
  const pSave = flow.p.slice();
  let Pw = 0, Pv = 0, Pfix = 0, Wd = 0, Wc = 0, Wp = 0;
  for (let a = 0; a < 3; a++) {
    flow.mu.set(muSave); flow.muWall.set(mwSave);
    const full = assemble(a);
    flow.muWall.fill(tiny);
    for (let c = 0; c < grid.n; c++) if (!cut.fluid[c]) flow.muWall[c] = NaN;
    const noWall = assemble(a);
    flow.mu.fill(tiny);
    const noVisc = assemble(a);
    flow.p.fill(0);
    const noP = assemble(a);
    flow.p.set(pSave);
    const u = flow.vel[a]!;
    for (let f = 0; f < u.length; f++) {
      if (!(full.aP[f]! > 0) || !inside(a, f)) continue;
      const wallC = full.aP[f]! - noWall.aP[f]!;
      Pw += wallC * u[f]! ** 2;
      let sumD = 0;
      for (let m = 0; m < 6; m++) {
        const Dn = full.aN[6 * f + m]! - noVisc.aN[6 * f + m]!;
        sumD += Dn;
        if (Dn !== 0) Pv += 0.5 * Dn * (u[f]! - u[full.nb[6 * f + m]!]!) ** 2;
      }
      // Diffusion into fixed (closed or inlet) neighbour faces: on the diagonal only, not in a_N.
      Pfix += (full.aP[f]! - noVisc.aP[f]! - wallC - sumD) * u[f]! ** 2;
      // Exact work of each discrete operator on u: diffusion (no wall part), convection, pressure.
      let accD = 0, accC = 0;
      for (let m = 0; m < 6; m++) {
        const q = full.nb[6 * f + m]!;
        accD += (full.aN[6 * f + m]! - noVisc.aN[6 * f + m]!) * u[q]!;
        if (noP.aN[6 * f + m]! !== 0) accC += noP.aN[6 * f + m]! * u[noP.nb[6 * f + m]!]!;
      }
      Wd += u[f]! * (accD - (full.aP[f]! - noVisc.aP[f]! - wallC) * u[f]!);
      Wc += u[f]! * (accC + noP.bS[f]! - noP.aP[f]! * u[f]!);
      Wp += u[f]! * (noVisc.bS[f]! - noP.bS[f]!);
    }
  }
  flow.mu.set(muSave); flow.muWall.set(mwSave);
  // Energy flux through the planes: the u-faces at the first x-face >= -D.
  const iF = grid.xf.findIndex((v) => v * 1e3 >= -D - 1e-9);
  let Pf = 0, Qin = 0, KEin = 0, Pin = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) {
    const f = iF + (nx + 1) * (j + ny * k), A = cut.apert[0][f]! * grid.dy[j]! * grid.dz[k]!;
    if (!(A > 0)) continue;
    const cL = grid.idx(iF - 1, j, k), cR = grid.idx(iF, j, k), uf = flow.vel[0]![f]!;
    const vv = 0.5 * (cu[1]![cL]! + cu[1]![cR]!), ww = 0.5 * (cu[2]![cL]! + cu[2]![cR]!);
    Pf += (0.5 * (flow.p[cL]! + flow.p[cR]!) + 0.5 * rho * (uf * uf + vv * vv + ww * ww)) * uf * A;
    KEin += 0.5 * rho * (uf * uf + vv * vv + ww * ww) * uf * A; Pin += 0.5 * (flow.p[cL]! + flow.p[cR]!) * uf * A;
    if (uf > 0) Qin += uf * A;
  }
  const norm = Qin * 0.5 * rho * Wb * Wb;
  console.log(`energy (/ Q rho W_B^2/2): flux ${(Pf / norm).toFixed(4)}  wall ${(Pw / norm).toFixed(4)}  visc ${(Pv / norm).toFixed(4)}  fixed-face diffusion ${(Pfix / norm).toFixed(4)}  rest ${((Pf - Pw - Pv - Pfix) / norm).toFixed(4)}  (Q ${(Qin / (Wb * D * Hs * 1e-6)).toFixed(4)} of W_B A)`);
  // Exact operator works: diffusion dissipation -Wd; convection's numerical dissipation KE_in - Wc; pressure
  // work Wp against the pressure flux in; their sum with the wall work is the momentum residual's work.
  console.log(`energy works: diffusion dissipation ${(-Wd / norm).toFixed(4)}  convection numerical dissipation ${((KEin - Wc) / norm).toFixed(4)} (KE in ${(KEin / norm).toFixed(4)})  pressure work ${(Wp / norm).toFixed(4)} vs p flux in ${(Pin / norm).toFixed(4)}  residual work ${((Wd + Wc + Wp - Pw) / norm).toFixed(4)}`);
}

// LINE=<psi>: the cells along the radial line at station psi through the middle of the half span:
// fluid fraction, streamwise velocity, mu_eff / mu, muWall / mu, the SST's nu_t and wall distance.
if (process.env.LINE && sstRef) {
  const phi = ((90 - Number(process.env.LINE)) * Math.PI) / 180, k = Math.floor(nz / 2);
  const seen = new Set<number>();
  for (let s = -0.2; s <= 1.2; s += 0.01) {
    const r = (ri + s * D) * 1e-3, x = r * Math.cos(phi), y = r * Math.sin(phi);
    const i = grid.xc.findIndex((v, q) => Math.abs(v - x) <= 0.5 * grid.dx[q]!), j = grid.yc.findIndex((v, q) => Math.abs(v - y) <= 0.5 * grid.dy[q]!);
    if (i < 0 || j < 0) continue;
    const c = grid.idx(i, j, k);
    if (seen.has(c) || !cut.fluid[c]) continue;
    seen.add(c);
    const rc = Math.hypot(grid.xc[i]!, grid.yc[j]!) * 1e3, ph = Math.atan2(grid.yc[j]!, grid.xc[i]!);
    const W = cu[0]![c]! * Math.sin(ph) - cu[1]![c]! * Math.cos(ph);
    console.log(`line r-ri ${((rc - ri) / D).toFixed(3)} D  vf ${cut.vfrac[c]!.toFixed(2)}  W/Wb ${(W / Wb).toFixed(3)}  mu_eff/mu ${(flow.mu[c]! / mu).toFixed(1)}  muWall/mu ${Number.isNaN(flow.muWall[c]!) ? "-" : (flow.muWall[c]! / mu).toFixed(1)}  nut_SST/nu ${(sstRef.nut[c]! / (mu / rho)).toFixed(1)}  yw ${(sstRef.yw[c]! * 1e3).toFixed(2)} mm`);
  }
}

const rows = stations.map((st) => {
  let eW = 0, eS = 0, mx = 0;
  const ours = st.rows.map(([xD, yD]) => wvu(st.psi, xD, yD));
  st.rows.forEach(([, , W, Vv, U], q) => {
    const o = ours[q]!;
    eW += (o[0] - W) ** 2; eS += (o[1] - Vv) ** 2 + (o[2] - U) ** 2; mx = Math.max(mx, Math.abs(o[0] - W));
  });
  return { psi: st.psi, n: st.rows.length, rmsW: Math.sqrt(eW / st.rows.length), rmsSec: Math.sqrt(eS / (2 * st.rows.length)), maxW: mx, ours };
});
const N = rows.reduce((a, r) => a + r.n, 0);
const rmsW = Math.sqrt(rows.reduce((a, r) => a + r.rmsW ** 2 * r.n, 0) / N), rmsSec = Math.sqrt(rows.reduce((a, r) => a + r.rmsSec ** 2 * r.n, 0) / N);
console.log(JSON.stringify({ case: `U-bend Re ${Re} ${process.env.NOSST ? "laminar" : "SST"}`, inlet: inletKind, intensity: Number(intensity.toFixed(4)), nD, h: Number(h.toFixed(3)), LupD: Lup / D, cells: grid.n, flowCells: cut.fluid.reduce((a, b) => a + b, 0), sstIters, outer: fr.outer, converged: fr.converged, s: Math.round(secs), rmsW: Number(rmsW.toFixed(4)), rmsSec: Number(rmsSec.toFixed(4)), K: Number(K.toFixed(3)) }));
for (const r of rows) {
  console.log(`  Psi ${String(r.psi).padStart(3)}: RMS W ${r.rmsW.toFixed(3)} (max ${r.maxW.toFixed(3)})  RMS V,U ${r.rmsSec.toFixed(3)}  (${r.n} pts)`);
  if (process.env.SHOW) {
    const st = stations.find((s) => s.psi === r.psi)!;
    for (const xD of [...new Set(st.rows.map((x) => x[0]))]) {
      const sel = st.rows.map((row, q) => [row, r.ours[q]!] as const).filter(([row]) => row[0] === xD);
      console.log(`     x/D ${xD.toFixed(3)} W exp  ${sel.map(([row]) => row[2].toFixed(2)).join(" ")}\n               ours ${sel.map(([, o]) => o[0].toFixed(2)).join(" ")}`);
    }
  }
}
if (process.env.OUT) writeFileSync(process.env.OUT, JSON.stringify({ nD, inlet: inletKind, cells: grid.n, secs, K, rmsW, rmsSec, rows }, null, 1));
process.exit(0);
