// Rung 21: developing flow through a 90-degree bend of square cross-section (Taylor, Whitelaw &
// Yianneskis, NASA CR-3367, 1981; the ERCOFTAC/Humphrey bend). D = 40 mm, mean radius 92 mm (radius
// ratio Rc / (D/2) = 2.3), water. Laminar Re 790 (De 368): streamwise velocity on a 5 x 10 grid of LDV
// points over the half cross-section at 8 stations from 0.5 D upstream of the bend to 2.5 D downstream.
//
// Geometry: the bend lies in the x-y plane, centre of curvature at the origin. Upstream straight duct
// along +x (y in [ri, ro], x < 0), bend from polar angle 90 to 0 degrees (clockwise), downstream duct
// along -y (x in [ri, ro], y < 0). Half the span, z in [0, D/2]: symmetry at z = 0 (the plane of
// symmetry), wall at z = D/2. The straight ducts' walls lie on grid faces (body-fitted); the bend's two
// curved walls cut the Cartesian cells (cutCellApertures, fluidInside). Velocity inlet at x = -Lup
// (uniform, or a developed laminar profile with INLET=dev), static-pressure outlet at y = -Ld.
//
// The inlet length: the experiment's flow entered the bend still developing (boundary layers a quarter
// of D thick at x_H = -0.25). With a uniform inlet the length Lup is the one free input; it is set so
// the profile at x_H = -0.5 matches the measured one (bisect it with LUP=...). All other stations are
// predictions.
// Turbulent Re 40 000 (RE=40000; De 18 700): the same geometry and stations from x_H = -0.25 (Table II,
// 371 points), plus the wall pressure (Table III); GPU SST (wall functions) with the inlet turbulence
// INT (default 0.03) and length 0.1 D. Turbulent defaults: linear-upwind convection (SCHEME; van Leer
// dissipated through the turn) and the k-based wall function (WF=k, OpenFOAM's nutkWallFunction;
// Spalding's law in cut cells gave too much friction, tilted_channel.ts).
// Usage: npx vite-node run_bend.ts [h_mm] [Lup_mm]   env: RE (790 | 40000), LD (downstream length, mm,
//   default 200), HUP (upstream cell size multiple of h, default 2), QCR=1, INT, OUT (json)
import { readFileSync, writeFileSync } from "node:fs";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";
import { GpuSst } from "../../../packages/physics/src/coldplate/gpuSst";
import { SstModel } from "../../../packages/physics/src/coldplate/rans";
import { cutCellApertures, cutCellWalls, orientOutward } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, axisFaces } from "../../../packages/physics/src/coldplate/grid";

const h = Number(process.argv[2] ?? 2), Lup = Number(process.argv[3] ?? 400);
const Ld = Number(process.env.LD ?? 200), hUp = Number(process.env.HUP ?? 2) * h;
const D = 40, ri = 72, ro = 112, Hs = D / 2; // mm
const Re = Number(process.env.RE ?? 790), turb = Re > 2300;
const rho = 998.2, mu = 1.002e-3, Vb = (Re * mu) / (rho * D * 1e-3);
const data = JSON.parse(readFileSync(new URL(turb ? "./data/turbulent_re40000.json" : "./data/laminar_re790_U.json", import.meta.url), "utf8"));
// Both files as [span, U/Vb] pairs per gap location (the laminar file lists U on a common span set).
type Station = { station: string; kind: string; x: number; U: Record<string, [number, number][]> };
const stations: Station[] = data.stations.map((st: { station: string; kind: string; x: number; U: Record<string, unknown[]> }) => ({
  ...st, U: Object.fromEntries(Object.entries(st.U).map(([g, v]) => [g, Array.isArray(v[0]) ? v : (v as (number | null)[]).flatMap((e, q) => (e == null ? [] : [[data.span[q], e]]))])),
}));

// Grid (mm -> m): uniform h over the bend quadrant [0, ro]^2, uniform hUp along the straight ducts.
const mm = (f: Float64Array) => f.map((v) => v * 1e-3);
const xs = mm(axisFaces([{ length: Lup, n: Math.round(Lup / hUp) }, { length: ro, n: Math.round(ro / h) }], -Lup));
const ys = mm(axisFaces([{ length: Ld, n: Math.round(Ld / hUp) }, { length: ro, n: Math.round(ro / h) }], -Ld));
const zs = mm(axisFaces([{ length: Hs, n: Math.round(Hs / h) }]));
const grid = new Grid3(xs, ys, zs);

// The coolant volume: the duct's centreline path, inner (ri) and outer (ro) walls swept along it,
// extruded over z (past the domain on every open side so only the duct walls cut cells).
const nArc = 720, ext = 5;
const inner: [number, number][] = [[-Lup - ext, ri]], outer: [number, number][] = [[-Lup - ext, ro]];
for (let q = 0; q <= nArc; q++) {
  const phi = Math.PI / 2 - (q / nArc) * (Math.PI / 2);
  inner.push([ri * Math.cos(phi), ri * Math.sin(phi)]);
  outer.push([ro * Math.cos(phi), ro * Math.sin(phi)]);
}
inner.push([ri, -Ld - ext]); outer.push([ro, -Ld - ext]);
const pos: number[] = [], idx: number[] = [];
const z0 = -ext, z1 = Hs + ext, m = inner.length;
// Vertex (q, side 0 inner / 1 outer, z 0 / 1) -> index.
const V = (q: number, s: number, t: number) => 4 * q + 2 * s + t;
for (let q = 0; q < m; q++) for (const s of [0, 1]) for (const t of [0, 1]) { const p = s ? outer[q]! : inner[q]!; pos.push(p[0], p[1], t ? z1 : z0); }
const quad = (a: number, b: number, c: number, d: number) => idx.push(a, b, c, a, c, d);
for (let q = 0; q + 1 < m; q++) {
  quad(V(q, 0, 0), V(q + 1, 0, 0), V(q + 1, 0, 1), V(q, 0, 1)); // inner wall
  quad(V(q, 1, 0), V(q, 1, 1), V(q + 1, 1, 1), V(q + 1, 1, 0)); // outer wall
  quad(V(q, 0, 0), V(q, 1, 0), V(q + 1, 1, 0), V(q + 1, 0, 0)); // z0 cap
  quad(V(q, 0, 1), V(q + 1, 0, 1), V(q + 1, 1, 1), V(q, 1, 1)); // z1 cap
}
quad(V(0, 0, 0), V(0, 0, 1), V(0, 1, 1), V(0, 1, 0));
quad(V(m - 1, 0, 0), V(m - 1, 1, 0), V(m - 1, 1, 1), V(m - 1, 0, 1));
const mesh = orientOutward({ positions: new Float32Array(pos), indices: new Uint32Array(idx) });
const cut = cutCellApertures(grid, () => true, [mesh], 1e-3, 8, Number(process.env.MINFRAC ?? 0.02), true);

const inletU = process.env.INLET === "dev" ? devProfile() : () => Vb;
// MODE=wd (diagnostic): stair-stepped cells (at least half coolant) with Shortley-Weller wall distances
// instead of apertures; the samplers below still use the cut-cell fractions.
const wdFluid = Uint8Array.from(cut.vfrac, (v, q) => (cut.fluid[q] && v >= 0.5 ? 1 : 0));
const flow = new FlowSolver({
  grid, rho, mu,
  ...(process.env.MODE === "wd" ? { fluid: wdFluid, wallDist: cutCellWalls(grid, (q) => wdFluid[q] === 1, [mesh], 1e-3).wallDist } : { fluid: cut.fluid, apert: cut.apert, vfrac: cut.vfrac }),
  boundaries: [
    { name: "inlet", side: "x-", kind: "inlet", velocity: (_x, y, z) => inletU(y, z), rect: [ri * 1e-3, ro * 1e-3, 0, Hs * 1e-3] },
    { name: "outlet", side: "y-", kind: "outlet", p: 0, rect: [ri * 1e-3, ro * 1e-3, 0, Hs * 1e-3] },
    { name: "sym", side: "z-", kind: "symmetry" },
  ],
});

// Potential-flow start (default for the turbulent case; POT=0 starts from rest, POT=1 forces it).
if (process.env.POT === "1" || (turb && process.env.POT !== "0")) { const r = flow.potentialInit(); if (!r.converged) console.log("potential start: pressure solve not converged"); }
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxBufferSize", "maxStorageBufferBindingSize"] });
const t0 = performance.now();
const gs = new GpuSimplec(device, flow, { alphaU: Number(process.env.ALPHA ?? (turb ? 0.7 : 0.8)), scheme: (process.env.SCHEME ?? "linearUpwind") as "vanleer" | "central" | "linearUpwind" });
let fr: Awaited<ReturnType<GpuSimplec["solve"]>>;
let sstIters = 0;
let sstRef: SstModel | null = null;
if (!turb || process.env.NOSST) fr = await gs.solve({ tol: Number(process.env.TOL ?? 1e-6), maxOuter: Number(process.env.MAXOUT ?? 6000), stall: 1000, log: process.env.LOG ? console.log : undefined });
else {
  // SST, segregated: 20 SIMPLEC outer iterations per turbulence update, as square_duct/run_duct.ts.
  const sst = (sstRef = new SstModel(flow, { intensity: Number(process.env.INT ?? 0.03), length: 0.1 * D * 1e-3, qcr: process.env.QCR === "1", ...((process.env.WF ?? (turb ? "k" : "spalding")) === "k" ? { wallFunction: "k" as const } : {}) }));
  sst.applyNearWall();
  gs.setMu(flow.mu);
  const gsst = await GpuSst.create(device, gs, sst);
  let r = await gs.solve({ tol: 1e-9, maxOuter: 20, stall: 100000, project: false });
  for (; sstIters < Number(process.env.MAXSST ?? 1500); sstIters++) {
    r = await gs.solve({ tol: 1e-9, maxOuter: 20, stall: 100000, project: false });
    const su = await gsst.update();
    const h0 = r.history[r.history.length - 1]!;
    if (process.env.LOG && sstIters % Number(process.env.LOGN ?? 50) === 0) console.log(`sst ${sstIters}: mass ${h0[0].toExponential(1)} mom ${h0[1].toExponential(1)} nut max/nu ${(su.nutMax / (mu / rho)).toFixed(0)} dNut ${su.dNut.toExponential(1)}`);
    if (su.dNut < 1e-5 && h0[1] < 1e-6) break;
  }
  await gsst.download();
  fr = await gs.solve({ tol: 1e-9, maxOuter: 300, stall: 100000 });
  if (process.env.FROZEN) {
    // Diagnostic: the eddy viscosity of another solution (rows x, y, z, nut, omega, k in m, float64;
    // openfoam's, from cmp/of_nut_dump.py) by nearest cell centre, frozen; the wall-function
    // viscosity stays this solver's. Then the flow alone to convergence.
    const raw = new Float64Array(readFileSync(process.env.FROZEN).buffer.slice(0));
    const m = raw.length / 6, cellH = 4e-3, hash = new Map<string, number[]>();
    const key = (x: number, y: number, z: number) => `${Math.floor(x / cellH)},${Math.floor(y / cellH)},${Math.floor(z / cellH)}`;
    for (let q = 0; q < m; q++) { const kq = key(raw[6 * q]!, raw[6 * q + 1]!, raw[6 * q + 2]!); (hash.get(kq) ?? hash.set(kq, []).get(kq)!).push(q); }
    for (let k = 0; k < grid.nz; k++) for (let j = 0; j < grid.ny; j++) for (let i = 0; i < grid.nx; i++) {
      const c = grid.idx(i, j, k);
      if (!cut.fluid[c]) continue;
      const x = grid.xc[i]!, y = grid.yc[j]!, z = grid.zc[k]!;
      let best = -1, bd = Infinity;
      const [bx, by, bz] = [Math.floor(x / cellH), Math.floor(y / cellH), Math.floor(z / cellH)];
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++)
        for (const q of hash.get(`${bx + dx},${by + dy},${bz + dz}`) ?? []) {
          const d = (raw[6 * q]! - x) ** 2 + (raw[6 * q + 1]! - y) ** 2 + (raw[6 * q + 2]! - z) ** 2;
          if (d < bd) { bd = d; best = q; }
        }
      if (best >= 0) { flow.mu[c] = mu + rho * raw[6 * best + 3]!; sst.nut[c] = raw[6 * best + 3]!; }
    }
    gs.setMu(flow.mu);
    fr = await gs.solve({ tol: 1e-7, maxOuter: 4000, stall: 100000 });
    console.log(`frozen nut from ${process.env.FROZEN}: outer ${fr.outer} converged ${fr.converged}`);
  }
}
await gs.download();
const secs = (performance.now() - t0) / 1e3;

// Cell-centred velocity, then trilinear sampling over flow cells only (weights renormalised).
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
// Streamwise velocity / Vb at a station, gap g = (r - ro)/(ri - ro), span s = z / (D/2).
function streamwise(st: { kind: string; x: number }, g: number, s: number): number {
  const z = s * Hs;
  if (st.kind === "up") { const v = sample(st.x * D, ro - g * D, z); return v[0] / Vb; }
  if (st.kind === "down") { const v = sample(ro - g * D, -st.x * D, z); return -v[1] / Vb; }
  const phi = ((90 - st.x) * Math.PI) / 180, r = ro - g * D;
  const v = sample(r * Math.cos(phi), r * Math.sin(phi), z);
  return (v[0] * Math.sin(phi) - v[1] * Math.cos(phi)) / Vb;
}

// Pressure drop: section-mean p at x_H = -0.5 (upstream) minus at x_H = +2.5 (downstream), / (rho Vb^2 / 2).
const secP = (axis: 0 | 1, at: number) => {
  let s = 0, A = 0;
  const cs = axis === 0 ? grid.xc : grid.yc, i = cs.findIndex((v) => v > at * 1e-3);
  for (let k = 0; k < nz; k++) for (let t = 0; t < (axis === 0 ? ny : nx); t++) {
    const c = axis === 0 ? grid.idx(i, t, k) : grid.idx(t, i, k);
    if (!cut.fluid[c]) continue;
    const a = (axis === 0 ? grid.dy[t]! : grid.dx[t]!) * grid.dz[k]!;
    s += flow.p[c]! * a; A += a;
  }
  return s / A;
};

// BINS=1: 10 mm bins along the centreline (Rm 92 mm): volume-mean p, 0.5|U|^2, p0 loss (/ 0.5 Vb^2, from
// the first bin) and nu_t / nu, as openfoam/of_bins.py for the OpenFOAM fields.
if (process.env.BINS) {
  const bins = new Map<number, number[]>(), nu = mu / rho;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = grid.idx(i, j, k);
    if (!cut.fluid[c]) continue;
    const x = grid.xc[i]! * 1e3, y = grid.yc[j]! * 1e3;
    const s = x < 0 ? x : y < 0 ? 46 * Math.PI - y : (((90 - (Math.atan2(y, x) * 180) / Math.PI) * Math.PI) / 180) * 92;
    if (s < -80 || s > 260) continue;
    const b = Math.floor(s / 10), v = grid.dx[i]! * grid.dy[j]! * grid.dz[k]! * cut.vfrac[c]!;
    const a = bins.get(b) ?? [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    // Cut cells (vf < 1) and the rest, by distance from the curved walls: r in mm in the bend.
    const isCut = cut.vfrac[c]! < 0.999, S2 = sstRef ? (sstRef as unknown as { S2: Float64Array }).S2[c]! : 0, kk2 = sstRef ? sstRef.k[c]! : 0;
    if (isCut) { a[4] += v; a[5] += (v * (sstRef ? sstRef.nut[c]! : 0)) / nu; a[8] += v * S2; } else { a[6] += v; a[7] += (v * (sstRef ? sstRef.nut[c]! : 0)) / nu; a[9] += v * kk2; }
    a[0] += v; a[1] += (v * flow.p[c]!) / rho; a[2] += v * 0.5 * (cu[0]![c]! ** 2 + cu[1]![c]! ** 2 + cu[2]![c]! ** 2); a[3] += (v * (sstRef ? sstRef.nut[c]! : 0)) / nu;
    bins.set(b, a);
  }
  const q = 0.5 * Vb * Vb;
  let ref: number | null = null;
  for (const b of [...bins.keys()].sort((u, w) => u - w)) {
    const a = bins.get(b)!, P = a[1]! / a[0]! / q, K = a[2]! / a[0]! / q;
    ref ??= P + K;
    console.log(`s ${String(b * 10).padStart(5)}  p ${P.toFixed(3).padStart(7)}  ke ${K.toFixed(3)}  p0loss ${(ref - P - K).toFixed(3).padStart(6)}  nut/nu ${(a[3]! / a[0]!).toFixed(1).padStart(7)}  cut: vol ${(a[4]! / a[0]!).toFixed(3)} nut/nu ${(a[4]! > 0 ? a[5]! / a[4]! : 0).toFixed(1)} S ${(a[4]! > 0 ? Math.sqrt(a[8]! / a[4]!) : 0).toFixed(0)}  rest: nut/nu ${(a[7]! / a[6]!).toFixed(1)} k ${(a[9]! / a[6]!).toExponential(2)}`);
  }
}
const rows: { station: string; rms: number; maxAbs: number; pts: number; ours: Record<string, number[]>; qRatio: number }[] = [];
let all = 0, nAll = 0;
for (const st of stations) {
  let se = 0, n = 0, mx = 0;
  const ours: Record<string, number[]> = {};
  for (const [gs_, vals] of Object.entries(st.U)) {
    const g = Number(gs_);
    ours[gs_] = vals.map(([s]) => Number(streamwise(st, g, s).toFixed(3)));
    vals.forEach(([, e], q) => {
      const d = ours[gs_]![q]! - e;
      se += d * d; n++; mx = Math.max(mx, Math.abs(d));
    });
  }
  // Flow-rate check: the same point-sum over the 50 measured points, measured / ours (1 = the
  // measured profile carries the same flow as ours where it was sampled).
  let qe = 0, qo = 0;
  for (const [g, vals] of Object.entries(st.U)) vals.forEach(([, e], q) => { qe += e; qo += ours[g]![q]!; });
  rows.push({ station: st.station, rms: Math.sqrt(se / n), maxAbs: mx, pts: n, ours, qRatio: qe / qo });
  all += se; nAll += n;
}
const dpK = (secP(0, -0.5 * D) - secP(1, -2.5 * D)) / (0.5 * rho * Vb * Vb);
// Wall pressure (turbulent, Table III): Cp against p at theta 0 on the outer wall in the symmetry
// plane; the other taps on the side wall z = D/2, at gap locations. p from the nearest flow cell centre.
const pNear = (x: number, y: number, z: number) => {
  let best = -1, bd = Infinity;
  const [i0] = loc(grid.xc, x * 1e-3), [j0] = loc(grid.yc, y * 1e-3), [k0] = loc(grid.zc, z * 1e-3);
  for (let i = Math.max(0, i0 - 2); i <= Math.min(nx - 1, i0 + 3); i++) for (let j = Math.max(0, j0 - 2); j <= Math.min(ny - 1, j0 + 3); j++) for (let k = Math.max(0, k0 - 2); k <= Math.min(nz - 1, k0 + 3); k++) {
    const c = grid.idx(i, j, k);
    if (!cut.fluid[c] || cut.vfrac[c]! < 0.5) continue;
    const d = (grid.xc[i]! - x * 1e-3) ** 2 + (grid.yc[j]! - y * 1e-3) ** 2 + (grid.zc[k]! - z * 1e-3) ** 2;
    if (d < bd) { bd = d; best = c; }
  }
  return flow.p[best]!;
};
const wallP = (theta: number, g: number, s: number) => { const phi = ((90 - theta) * Math.PI) / 180, r = ro - g * D; return pNear(r * Math.cos(phi), r * Math.sin(phi), s * Hs); };
const cpRows = turb ? (data.wallPressure as { theta: number; Cp: [number, number, number][] }[]).map((w) => ({ theta: w.theta, pts: w.Cp.map(([g, s, e]) => [g, e, (wallP(w.theta, g, s) - wallP(0, 0, 0)) / (0.5 * rho * Vb * Vb)] as const) })) : [];
console.log(JSON.stringify({ case: turb ? `turbulent Re ${Re}${process.env.QCR === "1" ? " SST-QCR" : " SST"}` : "laminar Re 790", sstIters, h, Lup, Ld, hUp, cells: grid.n, flowCells: cut.fluid.reduce((a, b) => a + b, 0), cutCells: cut.cutCells, outer: fr.outer, converged: fr.converged, floor: fr.floor, projection: fr.projection, s: Math.round(secs), rmsU: Number(Math.sqrt(all / nAll).toFixed(4)), dpK: Number(dpK.toFixed(3)) }));
for (const r of rows) {
  console.log(`  ${r.station.padEnd(11)} RMS(U/Vb) ${r.rms.toFixed(3)}  max |dU| ${r.maxAbs.toFixed(3)}  (${r.pts} pts)  point-sum exp/ours ${r.qRatio.toFixed(3)}`);
  if (process.env.SHOW) for (const [g, v] of Object.entries(r.ours)) console.log(`      gap ${g}: ours ${v.map((x) => x.toFixed(2)).join(" ")}\n               exp  ${stations.find((s) => s.station === r.station)!.U[g]!.map((x) => x[1].toFixed(2)).join(" ")}`);
}
if (cpRows.length) {
  let se = 0, n = 0;
  for (const w of cpRows) { console.log(`  wall Cp theta ${w.theta}: ${w.pts.map(([g, e, o]) => `${g}: ${e.toFixed(3)}/${o.toFixed(3)}`).join("  ")}  (gap: exp/ours)`); for (const [, e, o] of w.pts) { se += (o - e) ** 2; n++; } }
  console.log(`  wall Cp RMS ${Math.sqrt(se / n).toFixed(3)} (${n} taps)`);
}
if (process.env.OUT) writeFileSync(process.env.OUT, JSON.stringify({ Re, h, Lup, Ld, cells: grid.n, secs, rows, dpK, cpRows }, null, 1));
process.exit(0);

/** Fully developed laminar velocity in the duct (series solution for a rectangle), mean Vb, at
 *  (y, z) in m on the inlet face. */
function devProfile(): (y: number, z: number) => number {
  const a = D / 2, b = D / 2; // half-widths, mm
  const f = (Y: number, Z: number) => {
    let s = 0;
    for (let n = 1; n < 60; n += 2) s += ((n % 4 === 1 ? 1 : -1) / n ** 3) * (1 - Math.cosh((n * Math.PI * Z) / (2 * a)) / Math.cosh((n * Math.PI * b) / (2 * a))) * Math.cos((n * Math.PI * Y) / (2 * a));
    return s;
  };
  // Mean of f over the section by quadrature.
  let mean = 0; const N = 80;
  for (let p = 0; p < N; p++) for (let q = 0; q < N; q++) mean += f(-a + ((p + 0.5) / N) * 2 * a, -b + ((q + 0.5) / N) * 2 * b);
  mean /= N * N;
  return (y, z) => (Vb * f(y * 1e3 - (ri + ro) / 2, z * 1e3)) / mean;
}
