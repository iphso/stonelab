// Rung 21 diagnostic: developed plane channel (full width H between two walls) tilted at ANG degrees to
// the grid, on a box periodic along x and y, driven along x at the channel's bulk flow. The walls cut the
// Cartesian cells (cutCellApertures, fluidInside), as the bend's curved walls do. With ANG 0 and OFF 0
// the walls lie on grid faces (the reference); OFF shifts them by that fraction of a cell.
//
// The wall shear from the force balance along the channel: the x body force gradP on the fluid (area
// H per unit channel length) has the component gradP cos(ANG) along it, held by two walls, so
// tau_w = gradP H cos(ANG) / 2. Laminar: Cf = 12 / Re_H. Turbulent (SST, wall functions): Dean's
// 0.073 Re_H^-0.25 (Re on 2h = H), and the same solver with the walls on grid faces.
// Usage: npx vite-node tilted_channel.ts [h_mm] [ANG 0|45] [Re_H]   env OFF, MINFRAC, LOG, MAXSST, SCHEME,
//   STILL=<f> (TANG=1 along the channel, INIT=1 from the exact field, PROFILE=1), RESID=1|3, SEAM=1, CPU=1
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { FlowSolver, schemeFlag } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";
import { GpuSst } from "../../../packages/physics/src/coldplate/gpuSst";
import { SstModel } from "../../../packages/physics/src/coldplate/rans";
import { cutCellApertures, cutCellWalls, orientOutward } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, axisFaces } from "../../../packages/physics/src/coldplate/grid";

const h = Number(process.argv[2] ?? 2), ang = Number(process.argv[3] ?? 45), Re = Number(process.argv[4] ?? 40000);
const turb = Re > 2300, H = 40, off = Number(process.env.OFF ?? 0); // mm
const rho = 998.2, mu = 1.002e-3, U = (Re * mu) / (rho * H * 1e-3);
const th = (ang * Math.PI) / 180, c = Math.cos(th), s = Math.sin(th);
// Box: 45 deg, L x L with L = 2 sqrt2 H (images of the band every 2H across it); 0 deg, 16 cells by 2H.
const n45 = Math.round((2 * Math.SQRT2 * H) / h);
const Lx = ang === 0 ? 16 * h : n45 * h, Ly = ang === 0 ? 2 * H : n45 * h;
if (ang !== 0 && ang !== 45) throw new Error("ANG 0 or 45");
const dz = h;
const mm = (f: Float64Array) => f.map((v) => v * 1e-3);
const grid = new Grid3(mm(axisFaces([{ length: Lx, n: Math.round(Lx / h) }])), mm(axisFaces([{ length: Ly, n: Math.round(Ly / h) }])), mm(axisFaces([{ length: dz, n: 1 }])));
// The band n.x in [c0, c0 + H], n = (-sin, cos), and its periodic images (period Ly cos along n).
const c0 = 0.5 * Ly * c - 0.5 * H + off * h;
const per = Ly * c, S = Lx + Ly + 20, ext = 5;
const meshes = [];
for (let q = -2; q <= 2; q++) {
  const a0 = c0 + q * per, a1 = a0 + H;
  // Corners (along t from -S to S) at n.x = a0 and a1; point = t*(c, s) + nn*(-s, c).
  const P = (t: number, nn: number) => [t * c - nn * s, t * s + nn * c] as const;
  const corners = [P(-S, a0), P(S, a0), P(S, a1), P(-S, a1)];
  const pos: number[] = [];
  for (const [x, y] of corners) pos.push(x, y, -ext, x, y, dz + ext);
  // Vertex 2i bottom, 2i+1 top.
  const idx: number[] = [];
  const quad = (a: number, b: number, cc: number, d: number) => idx.push(a, b, cc, a, cc, d);
  for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; quad(2 * i, 2 * j, 2 * j + 1, 2 * i + 1); }
  quad(0, 6, 4, 2); quad(1, 3, 5, 7);
  meshes.push(orientOutward({ positions: new Float32Array(pos), indices: new Uint32Array(idx) }));
}
const cut = cutCellApertures(grid, () => true, meshes, 1e-3, 8, Number(process.env.MINFRAC ?? 0.02), true);
// CW=1: the cut wall of every u / v control volume from the exact band (FlowProblem.cutWall): the wall
// length inside the CV, the normal into the solid and the distance from the node's open-part centre.
function exactCutWall() {
  const { nx, ny } = grid;
  const mk = () => [new Float32Array((nx + 1) * ny), new Float32Array(nx * (ny + 1)), new Float32Array(nx * ny * 2)] as [Float32Array, Float32Array, Float32Array];
  const area = mk(), dist = mk();
  const normal = [new Float32Array(3 * (nx + 1) * ny), new Float32Array(3 * nx * (ny + 1)), new Float32Array(3 * nx * ny * 2)] as [Float32Array, Float32Array, Float32Array];
  const n = [-s, c];
  const walls: { w: number; into: number }[] = [];
  for (let q = -3; q <= 3; q++) { walls.push({ w: c0 + q * per, into: -1 }, { w: c0 + H + q * per, into: 1 }); }
  const segLen = (w: number, x0: number, x1: number, y0: number, y1: number) => {
    let lo = -Infinity, hi = Infinity;
    const px = w * n[0]!, py = w * n[1]!; // point on the line; direction (c, s)
    for (const [p0, d, a0, a1] of [[px, c, x0, x1], [py, s, y0, y1]] as const) {
      if (Math.abs(d) < 1e-12) { if (p0 < a0 || p0 > a1) return 0; continue; }
      const t0 = (a0 - p0) / d, t1 = (a1 - p0) / d;
      lo = Math.max(lo, Math.min(t0, t1)); hi = Math.min(hi, Math.max(t0, t1));
    }
    return Math.max(0, hi - lo);
  };
  const inFluid = (x: number, y: number) => { let e = (-x * s + y * c - c0) / H; e -= Math.floor(e / (per / H)) * (per / H); return e > 0 && e < 1; };
  for (const a of [0, 1]) {
    const d0 = a === 0 ? nx + 1 : nx, d1 = a === 0 ? ny : ny + 1;
    for (let j = 0; j < d1; j++) for (let i = 0; i < d0; i++) {
      const f = i + d0 * j;
      if (!(cut.apert[a][f]! > 0)) continue;
      const [x0, x1, y0, y1] = a === 0 ? [(i - 0.5) * h, (i + 0.5) * h, j * h, (j + 1) * h] : [i * h, (i + 1) * h, (j - 0.5) * h, (j + 0.5) * h];
      // Node: centre of the face's open part.
      let sx = 0, sy = 0, m = 0;
      for (let q = 0; q < 64; q++) {
        const tq = (q + 0.5) / 64, [x, y] = a === 0 ? [i * h, j * h + tq * h] : [i * h + tq * h, j * h];
        if (inFluid(x, y)) { sx += x; sy += y; m++; }
      }
      if (!m) continue;
      const px = sx / m, py = sy / m;
      for (const wl of walls) {
        const L = segLen(wl.w, x0, x1, y0, y1);
        if (L <= 1e-9 * h) continue;
        area[a][f] += L * dz * 1e-6;
        normal[a][3 * f] = wl.into * n[0]!; normal[a][3 * f + 1] = wl.into * n[1]!;
        dist[a][f] = Math.abs(px * n[0]! + py * n[1]! - wl.w) * 1e-3;
      }
    }
  }
  return { area, normal, dist };
}
// WD=1: stair-stepped cells (fluid where the cell is at least half coolant) with Shortley-Weller wall
// distances (FlowProblem.wallDist) instead of apertures.
const wdFluid = Uint8Array.from(cut.vfrac, (v, q) => (cut.fluid[q] && v >= 0.5 ? 1 : 0));
const flow = new FlowSolver(process.env.WD === "1" ? {
  grid, fluid: wdFluid, rho, mu, wallDist: cutCellWalls(grid, (q) => wdFluid[q] === 1, meshes, 1e-3).wallDist,
  boundaries: [{ name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
  periodic: [true, true, false], drive: { axis: 0 as const, massFlow: rho * U * H * 1e-3 * dz * 1e-3 },
} : {
  grid, fluid: cut.fluid, rho, mu, apert: cut.apert, vfrac: cut.vfrac,
  boundaries: [{ name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
  periodic: [true, true, false], ...(process.env.STILL ? {} : { drive: { axis: 0 as const, massFlow: rho * U * H * 1e-3 * dz * 1e-3 } }),
});
// SEAM=1: apertures and fluid flags on the two sides of each periodic seam (they must match).
if (process.env.SEAM) {
  const { nx, ny } = grid;
  for (let j = 0; j < ny; j++) { const a0 = cut.apert[0][(nx + 1) * j]!, a1 = cut.apert[0][nx + (nx + 1) * j]!; if (a0 > 0 || a1 > 0) console.log(`x-seam j ${j}: A(i=0) ${a0.toFixed(3)} A(i=nx) ${a1.toFixed(3)} fluid ${cut.fluid[grid.idx(0, j, 0)]} ${cut.fluid[grid.idx(nx - 1, j, 0)]} vf ${cut.vfrac[grid.idx(0, j, 0)]!.toFixed(2)} ${cut.vfrac[grid.idx(nx - 1, j, 0)]!.toFixed(2)}`); }
  for (let i = 0; i < nx; i++) { const a0 = cut.apert[1][i]!, a1 = cut.apert[1][i + nx * ny]!; if (a0 > 0 || a1 > 0) console.log(`y-seam i ${i}: A(j=0) ${a0.toFixed(3)} A(j=ny) ${a1.toFixed(3)}`); }
  process.exit(0);
}
// RESID=1: the exact Poiseuille field (open-part face averages, sampled 16 points per face) put in the
// discrete momentum equations with the matching tangential body force; prints the residual force per
// face, summed by open fraction, against the total applied force.
if (process.env.RESID) {
  const fT = (12 * mu * U) / (H * 1e-3) ** 2, fv = [c * fT, s * fT, 0];
  flow.bodyForce = [0, 1, 2].map((a) => new Float64Array(flow.vel[a]!.length).fill(fv[a]!)) as [Float64Array, Float64Array, Float64Array];
  const etaOf = (x: number, y: number) => { let e = (-x * s + y * c - c0) / H; e -= Math.floor(e / (per / H)) * (per / H); return e; };
  const ut = (x: number, y: number) => { const e = etaOf(x, y); return e > 0 && e < 1 ? 6 * U * e * (1 - e) : 0; };
  const { nx, ny } = grid, xf = grid.xf ?? null;
  const X = Array.from({ length: nx + 1 }, (_, i) => i * (Lx / nx)), Y = Array.from({ length: ny + 1 }, (_, j) => j * (Ly / ny));
  void xf;
  const NS = 16;
  for (let a = 0; a < 2; a++) {
    const v = flow.vel[a]!, ap = cut.apert[a];
    const d0 = a === 0 ? nx + 1 : nx, d1 = a === 0 ? ny : ny + 1;
    for (let j = 0; j < d1; j++) for (let i = 0; i < d0; i++) {
      const f = i + d0 * j;
      if (!(ap[f]! > 0)) { v[f] = 0; continue; }
      // Face along the other axis: x-face at X[i] spanning y in [Y[j], Y[j+1]]; y-face at Y[j] spanning x.
      let sum = 0, n = 0;
      for (let q = 0; q < NS; q++) {
        const t = (q + 0.5) / NS;
        const [x, y] = a === 0 ? [X[i]!, Y[j]! + t * h] : [X[i]! + t * h, Y[j]!];
        const e = etaOf(x, y);
        if (e > 0 && e < 1) { sum += ut(x, y) * (a === 0 ? c : s); n++; }
      }
      v[f] = n ? sum / n : 0;
    }
  }
  flow.syncPeriodic();
  flow.p.fill(0);
  const w = (flow as unknown as { work: { aP: Float64Array; aN: Float64Array; bS: Float64Array; nb: Int32Array }[] }).work;
  for (let a = 0; a < 2; a++) {
    flow.momentum(a, 1, 1, 0, schemeFlag((process.env.SCHEME ?? "linearUpwind") as "vanleer" | "linearUpwind" | "central"));
    const { aP, aN, bS, nb } = w[a]!, v = flow.vel[a]!, ap = cut.apert[a];
    const bins: Record<string, [number, number]> = {};
    const etaBins = Array.from({ length: 10 }, () => [0, 0, 0]);
    let tot = 0, applied = 0, rabs = 0;
    for (let f = 0; f < aP.length; f++) {
      if (!(aP[f]! > 0)) continue;
      let r = bS[f]! - aP[f]! * v[f]!;
      for (let m = 0; m < 6; m++) if (aN[6 * f + m]) r += aN[6 * f + m]! * v[nb[6 * f + m]!]!;
      const A = ap[f]!;
      const key = A >= 0.999 ? "1" : A > 0.5 ? ">0.5" : A > 0.2 ? "0.2-0.5" : "<0.2";
      bins[key] ??= [0, 0]; bins[key][0] += r; bins[key][1]++;
      if (process.env.RESID === "2" && a === 0) {
        const fi = f % (nx + 1), fj = Math.floor(f / (nx + 1));
        if (fi === Math.floor(nx / 2)) {
          const e = etaOf(X[fi]!, (fj + 0.5) * h);
          if (e < 0.25 || e > 0.75) console.log(`  eta ${e.toFixed(3)} Af ${A.toFixed(2)} u/U ${(v[f]! / U).toFixed(3)} aP ${aP[f]!.toExponential(2)} r/(f V) ${(r / (fv[a]! * (h * 1e-3) ** 2 * dz * 1e-3)).toFixed(3)} nb ${[0, 1, 2, 3].map((m) => (aN[6 * f + m]! / aP[f]!).toFixed(2)).join(" ")}`);
        }
      }
      if (process.env.RESID === "3" && a === 0) {
        // Residual by position across the band (eta of the face centre, 10 slabs), per open-face force.
        const fi = f % (nx + 1), fj = Math.floor(f / (nx + 1));
        const e = etaOf(X[fi]!, (fj + 0.5) * h), slab = Math.min(9, Math.max(0, Math.floor(e * 10)));
        etaBins[slab]![0] += r; etaBins[slab]![1] += fv[a]! * (h * 1e-3) ** 2 * dz * 1e-3 * A; etaBins[slab]![2]++;
      }
      tot += r; rabs += Math.abs(r); applied += fv[a]! * h * 1e-3 * dz * 1e-3 * A * h * 1e-3;
    }
    if (process.env.RESID === "3" && a === 0) for (let b = 0; b < 10; b++) console.log(`   eta ${(b / 10).toFixed(1)}-${((b + 1) / 10).toFixed(1)}: ${etaBins[b]![2]} faces, residual / applied ${(etaBins[b]![0] / Math.max(etaBins[b]![1], 1e-30)).toFixed(3)}`);
    console.log(`component ${a}: applied ${applied.toExponential(3)} N, net residual ${tot.toExponential(3)} (${((tot / applied) * 100).toFixed(1)}% of applied), sum |r| ${((rabs / applied) * 100).toFixed(1)}%`);
    for (const [k, [r, n]] of Object.entries(bins)) console.log(`   open ${k.padEnd(7)} ${String(n).padStart(5)} faces: residual ${((r / applied) * 100).toFixed(2)}%`);
  }
  process.exit(0);
}
// STILL=1: no flow; a uniform body force STILL Pa/m across the band (along n), held by the walls. The
// exact answer is u = 0 and p linear across the band: any velocity is spurious.
if (process.env.STILL) {
  const fN = Number(process.env.STILL), fv = process.env.TANG ? [c * fN, s * fN, 0] : [-s * fN, c * fN, 0];
  if (process.env.INIT && process.env.TANG) {
    // Start from the exact Poiseuille field (open-part face averages): the solver only has to settle
    // to its own discrete answer, not spin the flow up over H^2 / nu.
    const Ue = (fN * (H * 1e-3) ** 2) / (12 * mu), { nx, ny } = grid;
    const eta = (x: number, y: number) => { let e = (-x * s + y * c - c0) / H; e -= Math.floor(e / (per / H)) * (per / H); return e; };
    for (let a = 0; a < 2; a++) {
      const v = flow.vel[a]!, d0 = a === 0 ? nx + 1 : nx, d1 = a === 0 ? ny : ny + 1;
      for (let j = 0; j < d1; j++) for (let i = 0; i < d0; i++) {
        const f = i + d0 * j;
        if (!(cut.apert[a][f]! > 0)) { v[f] = 0; continue; }
        let sum = 0, m = 0;
        for (let q = 0; q < 16; q++) {
          const t = (q + 0.5) / 16, x = a === 0 ? i * h : (i + t) * h, y = a === 0 ? (j + t) * h : j * h, e = eta(x, y);
          if (e > 0 && e < 1) { sum += 6 * Ue * e * (1 - e) * (a === 0 ? c : s); m++; }
        }
        v[f] = m ? sum / m : 0;
      }
    }
    flow.syncPeriodic();
  }
  flow.bodyForce = [0, 1, 2].map((a) => new Float64Array(flow.vel[a]!.length).fill(fv[a]!)) as [Float64Array, Float64Array, Float64Array];
  const r = flow.solve({ tol: 1e-14, maxOuter: Number(process.env.ITERS ?? 3000), alphaU: 0.8, scheme: (process.env.SCHEME ?? "linearUpwind") as "vanleer" | "linearUpwind" | "central" });
  let um = 0;
  for (let a = 0; a < 2; a++) for (const v of flow.vel[a]!) um = Math.max(um, Math.abs(v));
  // Velocity scale of the force: sqrt(f H / rho).
  if (process.env.TANG) {
    // Bulk velocity through x = 0 (one crossing of the band, length H / cos along y) against Poiseuille.
    let q = 0;
    const { nx, ny } = grid;
    for (let j = 0; j < ny; j++) q += flow.vel[0]![(nx + 1) * j]! * grid.dy[j]! * (cut.apert[0][(nx + 1) * j]!);
    // The same flux through interior lines x = const (they must all agree).
    const lines = [1, nx >> 2, nx >> 1].map((i) => { let qi = 0; for (let j = 0; j < ny; j++) qi += flow.vel[0]![i + (nx + 1) * j]! * grid.dy[j]! * cut.apert[0][i + (nx + 1) * j]!; return +(qi / (H * 1e-3)).toFixed(5); });
    console.log(JSON.stringify({ seamUb: q / (H * 1e-3), interiorUb: lines }));
    const Ub = q / (H * 1e-3), Uex = (fN * (H * 1e-3) ** 2) / (12 * mu);
    console.log(JSON.stringify({ tang: fN, h, ang, off, outer: r.outer, converged: r.converged, Ub, Uex, CfErr: +(((Uex / Ub) ** 2 - 1) * 100).toFixed(2) }));
    if (!process.env.PROFILE) process.exit(0);
  }
  console.log(JSON.stringify({ still: fN, h, ang, outer: r.outer, maxU: um, scale: Math.sqrt((fN * H * 1e-3) / rho), ratio: um / Math.sqrt((fN * H * 1e-3) / rho) }));
  if (process.env.PROFILE) {
  // Cells along y at the box's middle column: their n coordinate across the band, eta in [0, 1], and the
  // along-channel velocity u_t = u c + v s against the exact 6 U eta (1 - eta).
  const { nx, ny } = grid, i = Math.floor(nx / 2);
  for (let j = 0; j < ny; j++) {
    const q = grid.idx(i, j, 0);
    if (!cut.fluid[q]) continue;
    const x = grid.xc[i]! * 1e3, y = grid.yc[j]! * 1e3;
    let eta = (-x * s + y * c - c0) / H; eta -= Math.floor(eta / (per / H)) * (per / H);
    if (eta > 1.2) continue;
    const u = 0.5 * (flow.vel[0]![i + (nx + 1) * j]! + flow.vel[0]![i + 1 + (nx + 1) * j]!), v = 0.5 * (flow.vel[1]![i + nx * j]! + flow.vel[1]![i + nx * (j + 1)]!);
    console.log(`eta ${eta.toFixed(3)} vf ${cut.vfrac[q]!.toFixed(2)} ut/U ${((u * c + v * s) / U).toFixed(4)} exact ${(6 * eta * (1 - eta)).toFixed(4)} un/U ${((-u * s + v * c) / U).toFixed(4)}`);
  }
}
process.exit(0);
}
let vf = 0;
for (let q = 0; q < grid.n; q++) if (cut.fluid[q]) vf += cut.vfrac[q]!;
const fluidFrac = vf / grid.n, expectFrac = H / (Ly * c);

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const t0 = performance.now();
const scheme = (process.env.SCHEME ?? "linearUpwind") as "vanleer" | "linearUpwind" | "central";
const gs = new GpuSimplec(device, flow, { alphaU: 0.7, scheme });
let it = 0;
let sstRef: SstModel | null = null;
if (!turb && process.env.CPU === "1") { const r = flow.solve({ tol: 1e-9, maxOuter: 20000, alphaU: 0.8, scheme }); if (!r.converged) console.log("CPU solve not converged"); }
else if (!turb) { const r = await gs.solve({ tol: 1e-8, maxOuter: 20000, stall: 5000 }); console.log(JSON.stringify({ outer: r.outer, converged: r.converged, last: r.history[r.history.length - 1], projection: r.projection })); }
else {
  const sst = (sstRef = new SstModel(flow, { intensity: 0.05, length: 0.1 * H * 1e-3, ...(process.env.WF === "k" ? { wallFunction: "k" as const } : {}) }));
  sst.applyNearWall();
  gs.setMu(flow.mu);
  const gsst = await GpuSst.create(device, gs, sst);
  for (; it < Number(process.env.MAXSST ?? 2000); it++) {
    const r = await gs.solve({ tol: 1e-9, maxOuter: 20, stall: 100000, project: false });
    const su = await gsst.update();
    const h0 = r.history[r.history.length - 1]!;
    if (process.env.LOG && it % 100 === 0) console.log(`sst ${it}: mom ${h0[1].toExponential(1)} dNut ${su.dNut.toExponential(1)} gradP ${flow.gradP.toFixed(3)}`);
    if (su.dNut < 1e-6 && h0[1] < 1e-7) break;
  }
  await gsst.download();
  await gs.solve({ tol: 1e-9, maxOuter: 300, stall: 100000 });
}
if (process.env.CPU !== "1") await gs.download();
const tauW = (flow.gradP * H * 1e-3 * c) / 2;
// The drive's gradP acts on the cut-cell open volume; the fluid area per unit length is H only if the
// solver's open volume matches, so report the fluid fraction too.
const Cf = tauW / (0.5 * rho * U * U), ref = turb ? 0.073 * Re ** -0.25 : 12 / Re;
if (process.env.WALLDUMP && sstRef) {
  // Near-wall cells at the middle column (lower wall): distance, fluid fraction, speed, wall-function
  // viscosity, k, omega, nu_t, the SST's y and yw, and the wall shear the cell's muWall gives.
  const st = sstRef as unknown as { y: Float64Array; yw: Float64Array; k: Float64Array; omega: Float64Array; nut: Float64Array };
  const { nx, ny } = grid, i = Math.floor(nx / 2), utau = Math.sqrt((0.5 * ref) * U * U), nu = mu / rho;
  for (let j = 0; j < ny; j++) {
    const q = grid.idx(i, j, 0);
    if (!cut.fluid[q]) continue;
    const x = grid.xc[i]! * 1e3, y = grid.yc[j]! * 1e3;
    let eta = (-x * s + y * c - c0) / H; eta -= Math.floor(eta / (per / H)) * (per / H);
    if (eta > per / H - 0.2) eta -= per / H;
    if (eta > 0.25) continue;
    const u = 0.5 * (flow.vel[0]![i + (nx + 1) * j]! + flow.vel[0]![i + 1 + (nx + 1) * j]!);
    const mw = flow.muWall[q]!;
    console.log(`  d ${(eta * H).toFixed(2)} mm vf ${cut.vfrac[q]!.toFixed(2)} u/U ${(u / U).toFixed(3)} y+(Dean) ${((eta * H * 1e-3 * utau) / nu).toFixed(1)} y ${(st.y[q]! * 1e3).toFixed(2)} yw ${(st.yw[q]! * 1e3).toFixed(2)} muW/mu ${(mw / mu).toFixed(2)} tau_w(cell)/tau_Dean ${(Number.isNaN(mw) ? 0 : (mw * u) / Math.max(st.yw[q]!, 1e-12) / (rho * utau * utau)).toFixed(3)} k ${st.k[q]!.toExponential(2)} om ${st.omega[q]!.toExponential(2)} nut/nu ${(st.nut[q]! / nu).toFixed(1)}`);
  }
}
console.log(JSON.stringify({ h, ang, off, Re, turb, cells: grid.n, cutCells: cut.cutCells, fluidFrac: +fluidFrac.toFixed(4), expectFrac: +expectFrac.toFixed(4), sstIters: it, s: +((performance.now() - t0) / 1e3).toFixed(1), Cf: +Cf.toExponential(4), ref: +ref.toExponential(4), err: +((Cf / ref - 1) * 100).toFixed(2) }));
if (process.env.PROFILE) {
  // Cells along y at the box's middle column: their n coordinate across the band, eta in [0, 1], and the
  // along-channel velocity u_t = u c + v s against the exact 6 U eta (1 - eta).
  const { nx, ny } = grid, i = Math.floor(nx / 2);
  for (let j = 0; j < ny; j++) {
    const q = grid.idx(i, j, 0);
    if (!cut.fluid[q]) continue;
    const x = grid.xc[i]! * 1e3, y = grid.yc[j]! * 1e3;
    let eta = (-x * s + y * c - c0) / H; eta -= Math.floor(eta / (per / H)) * (per / H);
    if (eta > 1.2) continue;
    const u = 0.5 * (flow.vel[0]![i + (nx + 1) * j]! + flow.vel[0]![i + 1 + (nx + 1) * j]!), v = 0.5 * (flow.vel[1]![i + nx * j]! + flow.vel[1]![i + nx * (j + 1)]!);
    console.log(`eta ${eta.toFixed(3)} vf ${cut.vfrac[q]!.toFixed(2)} ut/U ${((u * c + v * s) / U).toFixed(4)} exact ${(6 * eta * (1 - eta)).toFixed(4)} un/U ${((-u * s + v * c) / U).toFixed(4)}`);
  }
}
process.exit(0);
