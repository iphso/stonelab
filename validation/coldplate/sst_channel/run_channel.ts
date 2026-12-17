// SST verification: developed turbulent plane channel (half channel, symmetry at the centre plane), GPU SIMPLEC + CPU k-omega.
// Usage: npx vite-node run_channel.ts <Re> <ny> <beta> <L/h> <nx>   (env ITERS, EVERY, OUT=profile.json,
// FORM=g|omega (omega transport variable, default g), CPUSST=1 for the CPU k-omega update)
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { SstModel } from "../../../packages/physics/src/coldplate/rans";
import { GpuSst } from "../../../packages/physics/src/coldplate/gpuSst";
import { Grid3, axisFaces, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
const Re = Number(process.argv[2] ?? 20000), ny = Number(process.argv[3] ?? 60), beta = Number(process.argv[4] ?? 1.08), Lh = Number(process.argv[5] ?? 80), nx = Number(process.argv[6] ?? 160);
const h = 0.01, U = 1, rho = 1000, nu = (U * 2 * h) / Re, mu = rho * nu;
const grid = new Grid3(axisFaces([{ length: Lh * h, n: nx }]), axisFaces([{ length: h, n: ny, cluster: "start", beta }]), uniformFaces(0, 0.1 * h, 1));
const fluid = new Uint8Array(grid.n).fill(1);
const flow = new FlowSolver({ grid, fluid, rho, mu, boundaries: [
  { name: "inlet", side: "x-", kind: "inlet", velocity: U },
  { name: "outlet", side: "x+", kind: "outlet", p: 0 },
  { name: "centre", side: "y+", kind: "symmetry" },
  { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
] });
const sst = new SstModel(flow, { intensity: 0.05, length: 0.1 * h, wallFunction: process.env.WF !== "0", omegaForm: process.env.FORM === "omega" ? "omega" : "g", nearWall: process.env.NW === "1" });
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const gs = new GpuSimplec(device, flow, { alphaU: 0.7 });
sst.applyNearWall(); // mu_eff from the initial eddy viscosity
gs.setMu(flow.mu);
const gsst = process.env.CPUSST === "1" ? null : await GpuSst.create(device, gs, sst);
const every = Number(process.env.EVERY ?? 20);
const CfDean = 0.073 * Re ** -0.25;
const utauDean = U * Math.sqrt(CfDean / 2);
console.log(`Re ${Re}: first cell centre y+ (Dean u_tau) ${(grid.yc[0]! * utauDean / nu).toFixed(2)}, cells ${grid.n}`);
const t0 = performance.now();
let it = 0;
for (; it < Number(process.env.ITERS ?? 300); it++) {
  const fr = await gs.solve({ tol: 1e-9, maxOuter: every, stall: 100000, project: false });
  let su: { dNut: number; nutMax: number; kIts?: number; wIts?: number };
  if (gsst) su = await gsst.update();
  else {
    await gs.download();
    su = sst.update();
    gs.setMu(flow.mu);
  }
  const h0 = fr.history[fr.history.length - 1]!;
  if (it % 20 === 0) console.log(`it ${it}: flow mass ${h0[0].toExponential(1)} mom ${h0[1].toExponential(1)}; nut max ${su.nutMax.toExponential(2)} (${(su.nutMax / nu).toFixed(0)} nu), d ${su.dNut.toExponential(1)}, its ${su.kIts}/${su.wIts}`);
  if (su.dNut < 1e-5 && h0[1] < 1e-7) { console.log(`converged at ${it}`); break; }
}
if (gsst) await gsst.download();
await gs.solve({ tol: 1e-9, maxOuter: 200, stall: 100000 });
// Developed section: wall shear from the last quarter's pressure gradient, and from the wall cell.
const pAt = (i: number) => { let s = 0, A = 0; for (let j = 0; j < ny; j++) { s += flow.p[grid.idx(i, j, 0)]! * grid.dy[j]!; A += grid.dy[j]!; } return s / A; };
const i1 = Math.round(0.7 * nx), i2 = Math.round(0.9 * nx);
const dpdx = (pAt(i2) - pAt(i1)) / (grid.xc[i2]! - grid.xc[i1]!);
const tauP = -dpdx * h;
const uWall = 0.5 * (flow.vel[0]![i2 + (nx + 1) * 0] ! + flow.vel[0]![i2 + 1]!);
const muW0 = Number.isNaN(flow.muWall[grid.idx(i2, 0, 0)]!) ? mu : flow.muWall[grid.idx(i2, 0, 0)]!;
const tauW = muW0 * uWall / grid.yc[0]!;
const Cf = tauP / (0.5 * rho * U * U), CfW = tauW / (0.5 * rho * U * U);
console.log(`${((performance.now() - t0) / 1e3).toFixed(1)} s, ${it} SST updates. Cf from dp/dx ${Cf.toExponential(4)}, from wall cell ${CfW.toExponential(4)}; Dean ${CfDean.toExponential(4)} -> E ${((Cf / CfDean - 1) * 100).toFixed(1)}% / ${((CfW / CfDean - 1) * 100).toFixed(1)}%`);
const ut = Math.sqrt(tauP / rho);
const rows: string[] = [];
for (let j = 0; j < ny; j += Math.max(1, Math.floor(ny / 12))) {
  const u = 0.5 * (flow.vel[0]![i2 + (nx + 1) * j]! + flow.vel[0]![i2 + 1 + (nx + 1) * j]!);
  const yp = grid.yc[j]! * ut / nu, up = u / ut;
  rows.push(`y+ ${yp.toFixed(1)} u+ ${up.toFixed(2)} (log ${(Math.log(yp) / 0.41 + 5.2).toFixed(2)}) nut/nu ${(sst.nut[grid.idx(i2, j, 0)]! / nu).toFixed(1)}`);
}
console.log(rows.join("\n"));
{ const prof: number[][] = []; for (let j = 0; j < ny; j++) { const u = 0.5 * (flow.vel[0]![i2 + (nx + 1) * j]! + flow.vel[0]![i2 + 1 + (nx + 1) * j]!); prof.push([grid.yc[j]! * ut / nu, u / ut, sst.nut[grid.idx(i2, j, 0)]! / nu, sst.k[grid.idx(i2, j, 0)]! / (ut * ut)]); } if (process.env.OUT) (await import("node:fs")).writeFileSync(process.env.OUT, JSON.stringify({ Re, Cf, CfDean, ut, prof })); }
const uc = 0.5 * (flow.vel[0]![i2 + (nx + 1) * (ny - 1)]! + flow.vel[0]![i2 + 1 + (nx + 1) * (ny - 1)]!);
console.log(`centreline U_c / U_b ${(uc / U).toFixed(4)} (Dean: 1.28 Re^-0.0116 = ${(1.28 * Re ** -0.0116).toFixed(4)})`);
if (process.env.DIAG) {
  const S2 = (sst as unknown as { S2: Float64Array }).S2;
  for (let j = 0; j < ny; j += Math.max(1, Math.floor(ny / 15))) {
    const c = grid.idx(i2, j, 0);
    const u = 0.5 * (flow.vel[0]![i2 + (nx + 1) * j]! + flow.vel[0]![i2 + 1 + (nx + 1) * j]!);
    console.log(`j ${j} y ${(grid.yc[j]! * 1e3).toFixed(3)} mm (walld ${(sst.y[c]! * 1e3).toFixed(3)}, yw ${(sst.yw[c]! * 1e3).toFixed(3)}): u ${u.toFixed(3)} k ${sst.k[c]!.toExponential(2)} w ${sst.omega[c]!.toExponential(2)} S ${Math.sqrt(S2[c]!).toExponential(2)} nut/nu ${(sst.nut[c]! / nu).toFixed(1)} F1 ${sst.F1[c]!.toFixed(2)}; Pk/eps ${(sst.nut[c]! * S2[c]! / (0.09 * sst.k[c]! * sst.omega[c]!)).toFixed(2)}`);
  }
}
{
  const out: string[] = [];
  for (const fr of [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]) {
    const i = Math.round(fr * nx);
    const uw = 0.5 * (flow.vel[0]![i]! + flow.vel[0]![i + 1]!);
    const mw = flow.muWall[grid.idx(i, 0, 0)]!;
    const cf = ((Number.isNaN(mw) ? mu : mw) * uw / grid.yc[0]!) / (0.5 * rho * U * U); // wall-function viscosity where one applies
    const ucl = 0.5 * (flow.vel[0]![i + (nx + 1) * (ny - 1)]! + flow.vel[0]![i + 1 + (nx + 1) * (ny - 1)]!);
    out.push(`x/h ${(grid.xc[i]! / h).toFixed(0)}: Cf ${cf.toExponential(3)} (${((cf / CfDean - 1) * 100).toFixed(1)}%) Uc ${ucl.toFixed(3)} nut_c/nu ${(sst.nut[grid.idx(i, ny - 1, 0)]! / nu).toFixed(1)}`);
  }
  console.log(out.join("\n"));
}
