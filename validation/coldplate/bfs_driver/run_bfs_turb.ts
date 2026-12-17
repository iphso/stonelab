// Turbulent backward-facing step, Driver & Seegmiller (1985), Re_H 36 000: the NASA Turbulence
// Modeling Resource validation case 2DBFS (data and the CFL3D SST solution in this directory).
// Geometry in step heights H: upstream channel y 1..9 from x = -130 (the TMR inflow length, which
// grows the lower-wall boundary layer to ~1.5 H at the step), step at x = 0, downstream channel y
// 0..9 to x = 50; both walls no-slip, uniform inflow, freestream turbulence as TMR (Tu 0.061%,
// nu_t / nu 0.009). Incompressible, 2-D (one cell deep, symmetry in z), GPU SIMPLEC + GPU SST.
// Usage: npx vite-node run_bfs_turb.ts [scale] [y1]   scale multiplies every cell count (default 1:
// 320 x 144); y1 the wall-adjacent cell height in H (default 2e-3, first-cell y+ ~ 1.4).
// Env: ITERS (SST updates, default 4000), EVERY (SIMPLEC iterations per update, 10), DT (time step
// in H / U: pseudo-transient instead of steady SIMPLEC), AVG (URANS average over this many further
// updates when time-stepping), RELAX (k/omega relaxation after the start-up, 0.95), WF=0 (no wall function), KL=1 (Kato-Launder), OUT=result.json.
import { readFileSync, writeFileSync } from "node:fs";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { SstModel } from "../../../packages/physics/src/coldplate/rans";
import { GpuSst } from "../../../packages/physics/src/coldplate/gpuSst";
import { Grid3, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
import { SST } from "../../../packages/physics/src/turbulence/sst";

const scale = Number(process.argv[2] ?? 1), y1 = Number(process.argv[3] ?? 2e-3) / scale;
const ReH = 36000;

// Stretched 1-D faces: tanh clustering (grid.ts axisFaces) with beta chosen so that the cell next to
// each clustered end has size h0.
type Cl = "both" | "start" | "end";
const st = (xi: number, b: number, cl: Cl) => { const t = Math.tanh(b); return cl === "both" ? 0.5 * (1 + Math.tanh(b * (2 * xi - 1)) / t) : cl === "start" ? 1 + Math.tanh(b * (xi - 1)) / t : Math.tanh(b * xi) / t; };
function seg(x0: number, L: number, n: number, cl: Cl, h0: number): number[] {
  const first = (b: number) => (cl === "end" ? L * (1 - st(1 - 1 / n, b, cl)) : L * st(1 / n, b, cl));
  let lo = 1e-4, hi = 12;
  if (first(lo) <= h0) hi = lo; // uniform is already fine enough
  for (let k = 0; k < 100 && hi > lo; k++) { const m = 0.5 * (lo + hi); if (first(m) > h0) lo = m; else hi = m; }
  const b = hi;
  return Array.from({ length: n }, (_, i) => x0 + L * st((i + 1) / n, b, cl));
}
const faces = (x0: number, segs: number[][]) => Float64Array.from([x0, ...segs.flat()]);
const N = (n: number) => Math.max(2, Math.round(n * scale));
const dxStep = 0.01 / scale;
const xf = faces(-130, [seg(-130, 130, N(120), "end", dxStep), seg(0, 50, N(200), "start", dxStep)]);
const yf = faces(0, [seg(0, 1, N(48), "both", y1), seg(1, 8, N(96), "both", y1)]);
const grid = new Grid3(xf, yf, uniformFaces(0, 0.1, 1));
const { nx, ny } = grid;
const fluid = new Uint8Array(grid.n);
for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) fluid[grid.idx(i, j, 0)] = grid.xc[i]! < 0 && grid.yc[j]! < 1 ? 0 : 1;
const jStep = yf.findIndex((y) => Math.abs(y - 1) < 1e-12); // first cell row above the step top
const iStep = xf.findIndex((x) => Math.abs(x) < 1e-12);

// Uref is the centre-channel speed near x = -4 (the BL displacement accelerates the core ~5%); the
// inflow speed is set so that Uref ~ 1 and Re_H = Uref H / nu = 36 000 is then checked a posteriori.
const U0 = 0.95, rho = 1, nu = 1 / ReH, mu = rho * nu;
const flow = new FlowSolver({ grid, fluid, rho, mu, boundaries: [
  { name: "inlet", side: "x-", kind: "inlet", rect: [1, 9, -1, 1], velocity: U0 },
  { name: "outlet", side: "x+", kind: "outlet", p: 0 },
  { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
] });
// TMR freestream: Tu = 0.061%, nu_t / nu = 0.009 -> k = 1.5 (Tu U)^2, omega = k / nu_t, and the
// mixing length that sstInlet turns into that omega.
// Env TU, NUTR override them (the TMR values leave this solver's boundary layer laminar over the
// 130 H inflow length; CFL3D's transitions early).
const Tu = Number(process.env.TU ?? 0.00061), nutR = Number(process.env.NUTR ?? 0.009);
const kIn = 1.5 * (Tu * U0) ** 2, wIn = kIn / (nutR * nu);
const lIn = Math.sqrt(kIn) / (SST.betaStar ** 0.25 * wIn);
const sst = new SstModel(flow, { intensity: Tu, length: lIn, wallFunction: process.env.WF !== "0", katoLaunder: process.env.KL === "1" });

// Initial interior turbulence (OpenFOAM's internalField; the inflow stays as above): env INITNUT =
// nu_t / nu at Tu 3% (default 100). SST has a stable laminar boundary-layer state at the TMR
// freestream levels, which this solver otherwise stays in over the 130 H inflow length; started
// turbulent, the lower-wall layer sustains itself and the freestream decays to the inflow levels.
const initR = Number(process.env.INITNUT ?? 100);
if (initR > 0) {
  const k0 = 1.5 * (0.03 * U0) ** 2, w0 = k0 / (initR * nu);
  for (let c = 0; c < grid.n; c++) {
    if (!fluid[c]) continue;
    sst.k[c] = k0;
    if (!(sst.yw[c]! > 0)) sst.omega[c] = w0;
    sst.nut[c] = sst.nutMom[c] = k0 / sst.omega[c]!;
  }
}
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const gs = new GpuSimplec(device, flow, { alphaU: 0.7 });
sst.applyNearWall();
gs.setMu(flow.mu);
const gsst = await GpuSst.create(device, gs, sst);
console.log(`BFS Re_H ${ReH}: ${nx} x ${ny} = ${grid.n} cells (${fluid.reduce((a, b) => a + b, 0)} fluid), first cell ${y1.toExponential(1)} H, dx at step ${dxStep}`);

// ---- post-processing (all lengths in H)
const X = nx + 1;
const uFace = (i: number, j: number) => flow.vel[0]![i + X * j]!;
const uCell = (i: number, j: number) => 0.5 * (uFace(i, j) + uFace(i + 1, j));
const iAt = (x: number) => { let b = 0; for (let i = 0; i < nx; i++) if (Math.abs(grid.xc[i]! - x) < Math.abs(grid.xc[b]! - x)) b = i; return b; };
const jAt = (y: number) => { let b = 0; for (let j = 0; j < ny; j++) if (Math.abs(grid.yc[j]! - y) < Math.abs(grid.yc[b]! - y)) b = j; return b; };
// Uref: centre-channel speed at x = -4 (y = 5).
let Uref = 1;
const measureUref = () => (Uref = uCell(iAt(-4), jAt(5)));
// Wall shear on the lower wall: the wall-adjacent row (j = jStep upstream, j = 0 downstream), with
// the wall-function viscosity where one applies (flow.muWall).
const cfAt = (i: number) => {
  const j = grid.xc[i]! < 0 ? jStep : 0, c = grid.idx(i, j, 0);
  const mw = flow.muWall[c]!, yw = grid.yc[j]! - (j === 0 ? 0 : 1);
  return ((Number.isNaN(mw) ? mu : mw) * uCell(i, j)) / yw / (0.5 * rho * Uref * Uref);
};
// Reattachment: the last sign change of u in the wall row downstream of the step (negative -> positive).
const reattach = () => { let x = NaN; for (let i = iStep; i < nx - 1; i++) { const a = uFace(i, 0), b = uFace(i + 1, 0); if (a < 0 && b >= 0) x = xf[i]! + (xf[i + 1]! - xf[i]!) * (a / (a - b)); } return x; };
// Interpolate a lower-wall quantity at x.
const interp = (f: (i: number) => number, x: number) => {
  for (let i = 0; i < nx - 1; i++) if (grid.xc[i]! <= x && grid.xc[i + 1]! >= x && fluid[grid.idx(i, grid.xc[i]! < 0 ? jStep : 0, 0)] && fluid[grid.idx(i + 1, grid.xc[i + 1]! < 0 ? jStep : 0, 0)]) {
    const w = (x - grid.xc[i]!) / (grid.xc[i + 1]! - grid.xc[i]!);
    return (1 - w) * f(i) + w * f(i + 1);
  }
  return NaN;
};
const pWall = (i: number) => flow.p[grid.idx(i, grid.xc[i]! < 0 ? jStep : 0, 0)]!;
const cpAt = (x: number) => (interp(pWall, x) - interp(pWall, 40)) / (0.5 * rho * Uref * Uref);


const every = Number(process.env.EVERY ?? 10), iters = Number(process.env.ITERS ?? 20000), dt = Number(process.env.DT ?? 0);
const t0 = performance.now();
if (dt) gs.setDt(dt);
let it = 0;
const probes: [number, number][] = [];
for (; it < iters; it++) {
  let mom = 0;
  if (dt) for (let k = 0; k < every; k++) await gs.step({ tol: 1e-5, maxOuter: 30 });
  else { const fr = await gs.solve({ tol: 1e-9, maxOuter: every, stall: 1e9, project: false }); mom = fr.history[fr.history.length - 1]![1]; }
  const su = await gsst.update();
  // k/omega relaxation: 0.7 through the start-up transient, then RELAX (default 0.95; cht.ts does the same).
  if (su.du / every < 1e-3) sst.relax = Number(process.env.RELAX ?? 0.95);
  if (it % 100 === 0) console.log(`it ${it}: nut max ${(su.nutMax / nu).toFixed(0)} nu, d ${su.dNut.toExponential(1)}, flow change/step ${(su.du / every).toExponential(1)}${dt ? "" : `, mom ${mom.toExponential(1)}`} (${((performance.now() - t0) / 1e3).toFixed(0)} s)`);
  if (!Number.isFinite(su.nutMax) || !Number.isFinite(su.du)) throw new Error(`diverged at update ${it}`);
  if (su.dNut < 1e-5 && su.du / every < 1e-7) { console.log(`settled at update ${it}`); break; }
  // The residual-type measures above stay ~1e-6 while the recovering downstream layer still drifts
  // (scale 2: Cf at x/H 36 moved 10% between 2000 and 5000 updates), so time-stepped runs stop on the
  // outputs: reattachment and Cf at x/H 30 changed by < 0.005 H and < 0.2% over the last 500 updates.
  if (dt && it % 100 === 99) {
    await gsst.download();
    await gs.download();
    measureUref();
    probes.push([reattach(), interp(cfAt, 30)]);
    const m = probes.length;
    if (m % 5 === 0) console.log(`  update ${it + 1}: reattachment ${probes[m - 1]![0]!.toFixed(4)}, Cf(30) ${(probes[m - 1]![1]! * 1e3).toFixed(4)}e-3`);
    if (m > 6) {
      const [x0, c0] = probes[m - 6]!, [x1, c1] = probes[m - 1]!;
      if (Math.abs(x1 - x0) < 0.005 && Math.abs(c1 / c0 - 1) < 2e-3) { console.log(`outputs settled at update ${it + 1}`); it++; break; }
    }
  }
}
const nAvg = dt ? Number(process.env.AVG ?? 0) : 0;
if (nAvg > 0) {
  const sv = flow.vel.map((v) => new Float64Array(v.length)), sp = new Float64Array(flow.p.length);
  for (let m = 0; m < nAvg; m++) {
    for (let k = 0; k < every; k++) await gs.step({ tol: 1e-5, maxOuter: 30 });
    await gsst.update();
    await gs.download();
    flow.vel.forEach((v, a) => { for (let f = 0; f < v.length; f++) sv[a]![f] += v[f]!; });
    for (let c = 0; c < sp.length; c++) sp[c] += flow.p[c]!;
  }
  flow.vel.forEach((v, a) => { for (let f = 0; f < v.length; f++) v[f] = sv[a]![f]! / nAvg; });
  for (let c = 0; c < sp.length; c++) flow.p[c] = sp[c]! / nAvg;
  console.log(`URANS average over ${nAvg} updates (${(nAvg * every * dt).toFixed(1)} H/U)`);
} else if (!dt) {
  await gsst.download();
  const fr = await gs.solve({ tol: 1e-9, maxOuter: 300, stall: 1e9 });
  console.log(`steady finish: ${fr.outer} outer, converged ${fr.converged}`);
} // time-stepped and settled: keep the stepped state (a steady SIMPLEC finish stalls at the f32 floor here)
await gsst.download();
await gs.download();
const secs = (performance.now() - t0) / 1e3;
measureUref();
const ReAct = Uref / nu, xr = reattach();

// Reference data (TMR files in this directory).
const rows = (f: string) => readFileSync(new URL(f, import.meta.url), "utf8").split("\n").filter((l) => /^\s*-?[\d.]/.test(l)).map((l) => l.trim().split(/\s+/).map(Number));
const cfExp = rows("cf.exp.dat"), cpExp = rows("cp.expnew.dat");
const cfl = rows("backstep_cfl3d_cf_sst.dat");
const cflAt = (x: number) => { for (let k = 0; k < cfl.length - 1; k++) if (cfl[k]![0]! <= x && cfl[k + 1]![0]! >= x) { const w = (x - cfl[k]![0]!) / (cfl[k + 1]![0]! - cfl[k]![0]!); return (1 - w) * cfl[k]![1]! + w * cfl[k + 1]![1]!; } return NaN; };
// CFL3D reattachment: last - to + crossing of its Cf downstream of the step.
let xrCfl = NaN;
for (let k = 0; k < cfl.length - 1; k++) if (cfl[k]![0]! > 0 && cfl[k]![1]! < 0 && cfl[k + 1]![1]! >= 0) xrCfl = cfl[k]![0]! + (cfl[k + 1]![0]! - cfl[k]![0]!) * (cfl[k]![1]! / (cfl[k]![1]! - cfl[k + 1]![1]!));

console.log(`\n${secs.toFixed(0)} s, ${it} SST updates. Uref ${Uref.toFixed(4)} (Re_H ${ReAct.toFixed(0)})`);
console.log(`reattachment x/H: ${xr.toFixed(3)}   experiment 6.26 +- 0.10   CFL3D SST ${xrCfl.toFixed(3)} (TMR: ~6.50)`);
console.log(`\n  x/H     Cf*1e3  exp (+-)        CFL3D`);
const cfOut: number[][] = [];
for (const [x, c, e] of cfExp) {
  const v = interp(cfAt, x!);
  cfOut.push([x!, v, c!, e!, cflAt(x!)]);
  console.log(`${x!.toFixed(2).padStart(7)}  ${(v * 1e3).toFixed(3).padStart(7)}  ${(c! * 1e3).toFixed(2).padStart(6)} (${(e! * 1e3).toFixed(2)})  ${(cflAt(x!) * 1e3).toFixed(3).padStart(7)}`);
}
const cpOut: number[][] = [];
let cpErr = 0, cpN = 0;
for (const [x, c] of cpExp) { const v = cpAt(x!); if (Number.isFinite(v)) { cpOut.push([x!, v, c!]); cpErr += (v - c!) ** 2; cpN++; } }
console.log(`Cp (shifted to 0 at x/H 40): RMS vs exp ${Math.sqrt(cpErr / cpN).toFixed(4)} over ${cpN} taps; min Cp ${Math.min(...cpOut.map((r) => r[1]!)).toFixed(3)} (exp ${Math.min(...cpOut.map((r) => r[2]!)).toFixed(3)})`);
// u profiles at x/H = 1, 4, 6, 10 against the experiment.
const prof = readFileSync(new URL("profiles.exp.dat", import.meta.url), "utf8").split(/zone/i).slice(1);
// CFL3D SST u profiles (zones "x/H=..."), linearly interpolated in y.
const cflVel = new Map<number, number[][]>();
for (const z of readFileSync(new URL("backstep_cfl3d_vel_sst.dat", import.meta.url), "utf8").split(/ZONE/).slice(1)) {
  const x = Number(/x\/H=\s*(-?[\d.]+)/.exec(z)?.[1]);
  cflVel.set(x, z.split("\n").filter((l) => /^\s*-?\d/.test(l)).map((l) => l.trim().split(/\s+/).map(Number)).map((r) => [r[1]!, r[2]!]).sort((a, b) => a[0]! - b[0]!));
}
const cflU = (x: number, y: number) => { const d = cflVel.get(x); if (!d) return NaN; for (let k = 0; k < d.length - 1; k++) if (d[k]![0]! <= y && d[k + 1]![0]! >= y) { const w = (y - d[k]![0]!) / (d[k + 1]![0]! - d[k]![0]! || 1); return (1 - w) * d[k]![1]! + w * d[k + 1]![1]!; } return NaN; };
const profOut: Record<string, number[][]> = {};
for (const z of prof) {
  const x = Number(/x\/H=\s*(-?[\d.]+)/.exec(z)?.[1]);
  const d = z.split("\n").filter((l) => /^\s*\d/.test(l)).map((l) => l.trim().split(/\s+/).map(Number));
  const i = iAt(x);
  let e2 = 0, c2 = 0, s2 = 0, nc = 0;
  const out: number[][] = [];
  for (const r of d) {
    const y = r[1]!, j = jAt(y);
    // linear in y between the two bracketing cells
    const j2 = grid.yc[j]! > y ? Math.max(j - 1, 0) : Math.min(j + 1, ny - 1);
    const w = j2 === j ? 0 : (y - grid.yc[j]!) / (grid.yc[j2]! - grid.yc[j]!);
    const u = ((1 - w) * uCell(i, j) + w * uCell(i, j2)) / Uref;
    const uc = cflU(x, y);
    out.push([y, u, r[2]!, uc]);
    e2 += (u - r[2]!) ** 2;
    if (Number.isFinite(uc)) { c2 += (uc - r[2]!) ** 2; s2 += (u - uc) ** 2; nc++; }
  }
  profOut[x] = out;
  console.log(`u/Uref at x/H ${x}: RMS vs exp ${Math.sqrt(e2 / d.length).toFixed(4)} over ${d.length} points (CFL3D vs exp ${nc ? Math.sqrt(c2 / nc).toFixed(4) : "-"}; this vs CFL3D ${nc ? Math.sqrt(s2 / nc).toFixed(4) : "-"})`);
}
if (process.env.OUT) writeFileSync(process.env.OUT, JSON.stringify({ scale, y1, nx, ny, secs, Uref, ReH: ReAct, xr, xrCfl, cf: cfOut, cp: cpOut, u: profOut }));
