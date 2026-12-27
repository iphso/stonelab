// Rung 21 diagnostic: Stokes flow round the bend's annulus (r_i 72, r_o 112 mm) driven by an azimuthal
// body force G / r (a pressure gradient along theta that no single-valued p can hold). The walls are
// cut cells meeting the grid at every angle, with no inlet, outlet or periodic seam. Exact:
//   u_theta(r) = -(G / 2 mu) r ln r + A r + B / r,  u(r_i) = u(r_o) = 0.
// Reported: the flow rate through the ray theta = 0 (the v faces on y = 0, x > 0) against the exact one
// (a friction error e shows as Q / Q_exact = 1 / (1 + e) to first order), and the profile there.
// Usage: npx vite-node annulus.ts [h_mm]   env MODE=apert (default) | wd (stair-stepped + wall distances),
//   MINFRAC, ITERS, GPU=1, PROFILE=1
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { FlowSolver, type FlowProblem } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";
import { cutCellApertures, cutCellWalls, cylinderMesh } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, axisFaces } from "../../../packages/physics/src/coldplate/grid";

const h = Number(process.argv[2] ?? 2), mode = process.env.MODE ?? "apert";
const ri = 72e-3, ro = 112e-3, R = 116; // m; box half-width R mm
const rho = 998.2, mu = 1.002e-3, Uref = 1e-3; // Stokes: Re on the gap ~ 0.04
const n = Math.round((2 * R) / h);
const faces = axisFaces([{ length: 2 * R, n }], -R).map((v) => v * 1e-3);
const grid = new Grid3(faces, faces, axisFaces([{ length: h, n: 1 }]).map((v) => v * 1e-3));
const outer = cylinderMesh(2, -5, h + 5, 0, 0, ro * 1e3, 1440), inner = cylinderMesh(2, -5, h + 5, 0, 0, ri * 1e3, 1440);
const cut = cutCellApertures(grid, () => true, [outer, inner], 1e-3, 8, Number(process.env.MINFRAC ?? 0.02), [true, false]);
// G so that the mean exact velocity is ~ Uref.
const exact = (G: number) => {
  const C = -G / (2 * mu);
  // A r + B / r = -C r ln r at r_i, r_o.
  const fi = -C * ri * Math.log(ri), fo = -C * ro * Math.log(ro);
  const A = (fo * ro - fi * ri) / (ro * ro - ri * ri), B = (fi - A * ri) * ri;
  const u = (r: number) => C * r * Math.log(r) + A * r + B / r;
  let Q = 0; const N = 2000;
  for (let q = 0; q < N; q++) Q += u(ri + ((q + 0.5) / N) * (ro - ri)) * ((ro - ri) / N);
  return { u, Q };
};
const G = Uref / (exact(1).Q / (ro - ri));
const ex = exact(G);
const sym = [{ name: "z-", side: "z-" as const, kind: "symmetry" as const }, { name: "z+", side: "z+" as const, kind: "symmetry" as const }];
const wdFluid = Uint8Array.from(cut.vfrac, (v, q) => (cut.fluid[q] && v >= 0.5 ? 1 : 0));
const prob: FlowProblem = mode === "wd"
  ? { grid, fluid: wdFluid, rho, mu, boundaries: sym, wallDist: cutCellWalls(grid, (q) => wdFluid[q] === 1, [outer, inner], 1e-3).wallDist }
  : { grid, fluid: cut.fluid, rho, mu, boundaries: sym, apert: cut.apert, vfrac: cut.vfrac };
const flow = new FlowSolver(prob);
flow.massScale = () => rho * Uref * (ro - ri) * grid.dz[0]!;
// Body force G / r along theta on every velocity face (at the face centre).
const { nx, ny } = grid;
const bx = new Float64Array(flow.vel[0]!.length), by = new Float64Array(flow.vel[1]!.length);
for (let j = 0; j < ny; j++) for (let i = 0; i <= nx; i++) { const x = faces[i]!, y = grid.yc[j]!, r2 = x * x + y * y; bx[i + (nx + 1) * j] = (-G * y) / r2; }
for (let j = 0; j <= ny; j++) for (let i = 0; i < nx; i++) { const x = grid.xc[i]!, y = faces[j]!, r2 = x * x + y * y; by[i + nx * j] = (G * x) / r2; }
flow.bodyForce = [bx, by, new Float64Array(flow.vel[2]!.length)];
// VORTEX=1: the free vortex u_theta = Gam / r, p = -rho Gam^2 / (2 r^2) (an exact Euler solution, no
// loss) put in the discrete momentum equations with mu ~ 0 and no body force: the residual force on
// each node times its velocity is the scheme's spurious power. Summed separately over nodes whose
// face is cut (0 < A < 1), nodes beside a cut face, and the rest; scaled by rho U^3 x (gap x dz),
// the power a loss coefficient K = 1 per unit length of duct would take.
if (process.env.VORTEX) {
  const Gam = Uref * 0.092 * 10; // U ~ 0.01 m/s at the mean radius
  flow.mu.fill(1e-12);
  flow.bodyForce = null;
  const Ao = mode === "wd" ? null : cut.apert;
  const fx = faces;
  for (const a of [0, 1]) {
    const v = flow.vel[a]!, d0 = a === 0 ? nx + 1 : nx, d1 = a === 0 ? ny : ny + 1;
    for (let j = 0; j < d1; j++) for (let i = 0; i < d0; i++) {
      const f = i + d0 * j;
      if (flow.status[a]![f] === 2 || (Ao && !(Ao[a][f]! > 0))) { continue; }
      // Mean over the face's open part (16 samples).
      let sum = 0, m = 0;
      for (let q = 0; q < 16; q++) {
        const t = (q + 0.5) / 16, x = a === 0 ? fx[i]! : fx[i]! + t * (fx[i + 1]! - fx[i]!), y = a === 0 ? fx[j]! + t * (fx[j + 1]! - fx[j]!) : fx[j]!;
        const r2 = x * x + y * y, r = Math.sqrt(r2);
        if (r <= ri || r >= ro) continue;
        sum += a === 0 ? (-Gam * y) / r2 : (Gam * x) / r2; m++;
      }
      v[f] = m ? sum / m : 0;
    }
  }
  // VORTEX=p0: p = 0, the convective part of the residual alone.
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const c = grid.idx(i, j, 0), r2 = grid.xc[i]! ** 2 + grid.yc[j]! ** 2; flow.p[c] = process.env.VORTEX === "p0" ? 0 : (-rho * Gam * Gam) / (2 * r2); }
  const w = (flow as unknown as { work: { aP: Float64Array; aN: Float64Array; bS: Float64Array; nb: Int32Array }[] }).work;
  const U = Gam / 0.092, scale = rho * U ** 3 * (ro - ri) * grid.dz[0]!;
  const tot = { cut: 0, near: 0, rest: 0 }, cnt = { cut: 0, near: 0, rest: 0 };
  for (const scheme of [process.env.CENTRAL === "1" ? false : process.env.CENTRAL === "lu" ? ("lu" as const) : true]) for (const a of [0, 1]) {
    flow.momentum(a, 1, 1, 0, scheme);
    const { aP, aN, bS, nb } = w[a]!, v = flow.vel[a]!, A = Ao?.[a], d0 = a === 0 ? nx + 1 : nx;
    for (let f = 0; f < aP.length; f++) {
      if (!(aP[f]! > 0)) continue;
      let r = bS[f]! - aP[f]! * v[f]!;
      for (let m = 0; m < 6; m++) if (aN[6 * f + m]) r += aN[6 * f + m]! * v[nb[6 * f + m]!]!;
      const af = A ? A[f]! : 1;
      const nearCut = A ? [f - 1, f + 1, f - d0, f + d0].some((g2) => g2 >= 0 && g2 < A.length && A[g2]! > 0 && A[g2]! < 0.999) : false;
      const kind = af < 0.999 ? "cut" : nearCut ? "near" : "rest";
      tot[kind] += r * v[f]!; cnt[kind]++;
    }
  }
  console.log(JSON.stringify({ vortex: process.env.VORTEX, h, mode, powerOverRhoU3A: { cut: +(tot.cut / scale).toExponential(3), near: +(tot.near / scale).toExponential(3), rest: +(tot.rest / scale).toExponential(3) }, nodes: cnt, lossPerLengthEquivalent: "K per (power/(rho U^3 A)) x arc length" }));
  process.exit(0);
}
const t0 = performance.now();
let info: unknown;
if (process.env.GPU === "1") {
  await selectNvidiaGpu("auto", 2048);
  await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxBufferSize", "maxStorageBufferBindingSize"] });
  const gs = new GpuSimplec(device, flow, { alphaU: 0.9 });
  const r = await gs.solve({ tol: 1e-7, maxOuter: Number(process.env.ITERS ?? 20000), stall: 5000 });
  await gs.download();
  info = { outer: r.outer, converged: r.converged, last: r.history[r.history.length - 1] };
} else {
  const r = flow.solve({ tol: 1e-9, maxOuter: Number(process.env.ITERS ?? 20000), alphaU: 0.9 });
  info = { outer: r.outer, converged: r.converged, last: r.history[r.history.length - 1] };
}
// Flow through theta = 0: v faces on the y = 0 face line (index ny / 2), x in (ri, ro).
const j0 = ny / 2;
let Q = 0;
for (let i = 0; i < nx; i++) {
  if (grid.xc[i]! < 0) continue;
  const f = i + nx * j0;
  Q += flow.vel[1]![f]! * grid.dx[i]! * (mode === "wd" ? 1 : cut.apert[1][f]!);
}
console.log(JSON.stringify({ h, mode, cells: grid.n, cutCells: cut.cutCells, info, s: +((performance.now() - t0) / 1e3).toFixed(1), QoverQex: +(Q / ex.Q).toFixed(5), fricErr: +((ex.Q / Q - 1) * 100).toFixed(2) }));
if (process.env.PROFILE) for (let i = 0; i < nx; i++) {
  const x = grid.xc[i]!;
  if (x < ri - h * 1e-3 || x > ro + h * 1e-3) continue;
  console.log(`  r ${(x * 1e3).toFixed(2)} v/Uref ${(flow.vel[1]![i + nx * j0]! / Uref).toFixed(4)} exact ${(x > ri && x < ro ? ex.u(x) / Uref : 0).toFixed(4)} A ${mode === "wd" ? "-" : cut.apert[1][i + nx * j0]!.toFixed(2)}`);
}
process.exit(0);
