// Rung 19: developed turbulent flow in a square duct (side 2h) on ONE periodic streamwise cell, one
// quadrant of the cross-section (walls y-, z-; symmetry at the duct centre), mass flow held by the
// drive. Against the DNS of Pirozzoli, Modesti, Orlandi & Grasso (JFM 2018; CC BY 4.0,
// newton.dma.uniroma1.it/square_duct): Cf = 2 (u*_tau / u_b)^2 from the DNS's own columns, the
// centreline velocity, U/u_b along the wall bisector, and the secondary flow (linear SST has none;
// QCR=1 turns on the quadratic constitutive relation).
// Usage: npx vite-node run_duct.ts <dns.dat> [n] [beta]   GPU=1, QCR=1, WF=0
import { readFileSync } from "node:fs";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { SstModel } from "../../../packages/physics/src/coldplate/rans";
import { Grid3, axisFaces } from "../../../packages/physics/src/coldplate/grid";

const file = process.argv[2]!, n = Number(process.argv[3] ?? 48), beta = Number(process.argv[4] ?? 2.2);
// DNS: Tecplot POINT, columns z y u/ub u/utau* v/ub w/ub ... ; one quadrant, walls at -1, centre at 0.
const rows = readFileSync(file, "utf8").split("\n").filter((l) => /^\s*-?\d/.test(l)).map((l) => l.trim().split(/\s+/).map(Number));
const utauUb = rows[0]![2]! / rows[0]![3]!;
const CfDns = 2 * utauUb * utauUb;
const title = readFileSync(file, "utf8").match(/Retau=(\d+)/)![1]!;
const ReB: Record<string, number> = { "150": 4410, "220": 7000, "500": 17800, "1000": 40000, "2000": 84000 };
const Re = Number(process.env.RE ?? ReB[title]);
// Bisector profile: the DNS column nearest the centre plane z = 0 (the quadrant's last z).
const zMax = Math.max(...rows.map((r) => r[0]!));
const bis = rows.filter((r) => r[0] === zMax).map((r) => [1 + r[1]!, r[2]!] as const).sort((a, b) => a[0] - b[0]);
const ucDns = bis[bis.length - 1]![1];
let secDns = 0;
for (const r of rows) secDns = Math.max(secDns, Math.hypot(r[4]!, r[5]!));

const h = 0.01, U = 1, rho = 1000, nu = (U * 2 * h) / Re, mu = rho * nu, nx = 2;
const ax = axisFaces([{ length: h, n, cluster: "start", beta }]);
const grid = new Grid3(axisFaces([{ length: 0.5 * h, n: nx }]), ax, ax);
const flow = new FlowSolver({
  grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu,
  boundaries: [{ name: "cy", side: "y+", kind: "symmetry" }, { name: "cz", side: "z+", kind: "symmetry" }],
  periodic: [true, false, false], drive: { axis: 0, massFlow: rho * U * h * h },
});
const sst = new SstModel(flow, { intensity: 0.05, length: 0.1 * h, wallFunction: process.env.WF !== "0", omegaForm: "omega", qcr: process.env.QCR === "1" });
sst.applyNearWall();
const t0 = performance.now();
let it = 0;
let gpu: { gs: import("../../../packages/physics/src/coldplate/gpuSimplec").GpuSimplec; gsst: import("../../../packages/physics/src/coldplate/gpuSst").GpuSst } | null = null;
if (process.env.GPU === "1") {
  const { requestComputeDevice } = await import("webgpu-compute-kit");
  const { installNodeWebGpu, selectNvidiaGpu } = await import("webgpu-compute-kit/node-gpu");
  const { GpuSimplec } = await import("../../../packages/physics/src/coldplate/gpuSimplec");
  const { GpuSst } = await import("../../../packages/physics/src/coldplate/gpuSst");
  await selectNvidiaGpu("auto", 2048);
  await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
  const gs = new GpuSimplec(device, flow, { alphaU: 0.7 });
  gs.setMu(flow.mu);
  gpu = { gs, gsst: await GpuSst.create(device, gs, sst) };
}
for (; it < 4000; it++) {
  const fr = gpu ? await gpu.gs.solve({ tol: 1e-9, maxOuter: 20, stall: 100000, project: false }) : flow.solve({ tol: 1e-12, maxOuter: 20, alphaU: 0.7 });
  const su = gpu ? await gpu.gsst.update() : sst.update();
  if (gpu && it % 50 === 0) await gpu.gs.download();
  const h0 = fr.history[fr.history.length - 1]!;
  if (it % 50 === 0) console.log(`it ${it}: mass ${h0[0].toExponential(1)} mom ${h0[1].toExponential(1)} nut max/nu ${(su.nutMax / nu).toFixed(1)} d ${su.dNut.toExponential(1)} gradP ${flow.gradP.toFixed(4)}`);
  if (gpu ? su.dNut < 1e-5 && h0[1] < 1e-6 : su.dNut < 1e-7 && h0[1] < 1e-8) break;
}
if (gpu) { await gpu.gsst.download(); await gpu.gs.solve({ tol: 1e-9, maxOuter: 300, stall: 100000 }); await gpu.gs.download(); }
else flow.solve({ tol: 1e-12, maxOuter: 500, alphaU: 0.7 });

// Cf from the perimeter-averaged wall stress: tau_w * (perimeter 2h) = G * area h^2 in the quadrant.
const Cf = (flow.gradP * h * 0.5) / (0.5 * rho * U * U);
const uCell = (j: number, k: number) => 0.5 * (flow.vel[0]![(nx + 1) * (j + grid.ny * k)]! + flow.vel[0]![1 + (nx + 1) * (j + grid.ny * k)]!);
const uc = uCell(n - 1, n - 1);
// Secondary flow: max |(v, w)| at cell centres (face averages).
let sec = 0;
for (let k = 0; k < n; k++) for (let j = 0; j < n; j++) {
  const v = 0.5 * (flow.vel[1]![0 + nx * (j + (n + 1) * k)]! + flow.vel[1]![0 + nx * (j + 1 + (n + 1) * k)]!);
  const w = 0.5 * (flow.vel[2]![0 + nx * (j + n * k)]! + flow.vel[2]![0 + nx * (j + n * (k + 1))]!);
  sec = Math.max(sec, Math.hypot(v, w));
}
// Bisector profile error (z at the centre plane, y from the wall), interpolated onto the DNS points.
const yc = grid.yc, prof = Array.from({ length: n }, (_, j) => uCell(j, n - 1));
const interp = (y: number) => { const s = y * h; if (s <= yc[0]!) return prof[0]! * (s / yc[0]!); for (let j = 1; j < n; j++) if (s <= yc[j]!) { const t = (s - yc[j - 1]!) / (yc[j]! - yc[j - 1]!); return prof[j - 1]! + t * (prof[j]! - prof[j - 1]!); } return prof[n - 1]!; };
let rms = 0, cnt = 0;
// Secondary flow on the corner bisector (diagonal) at half the half-side: velocity along the
// diagonal towards the corner (+), ours (nearest cell) and DNS (nearest point).
const jd = yc.findIndex((y) => y >= 0.5 * h);
const vC = (j: number, k: number) => 0.5 * (flow.vel[1]![nx * (j + (n + 1) * k)]! + flow.vel[1]![nx * (j + 1 + (n + 1) * k)]!);
const wC = (j: number, k: number) => 0.5 * (flow.vel[2]![nx * (j + n * k)]! + flow.vel[2]![nx * (j + n * (k + 1))]!);
const diag = -(vC(jd, jd) + wC(jd, jd)) / Math.SQRT2;
let best = 1e9, diagDns = 0;
for (const r of rows) { const d = Math.hypot(r[0]! + 0.5, r[1]! + 0.5); if (d < best) { best = d; diagDns = -(r[4]! + r[5]!) / Math.SQRT2; } }
for (const [y, u] of bis) if (y > 0.05) { rms += (interp(y) - u) ** 2; cnt++; }
console.log(JSON.stringify({
  case: `Retau${title}`, Re, n, beta, gpu: !!gpu, qcr: process.env.QCR === "1", wf: process.env.WF !== "0", updates: it, s: +((performance.now() - t0) / 1e3).toFixed(1),
  Cf: +Cf.toExponential(4), CfDns: +CfDns.toExponential(4), errCf: +((Cf / CfDns - 1) * 100).toFixed(2),
  Uc: +uc.toFixed(4), UcDns: +ucDns.toFixed(4), bisectorRms: +Math.sqrt(rms / cnt).toFixed(4), secMax: +sec.toExponential(2), secDns: +secDns.toExponential(2), diag: +diag.toExponential(2), diagDns: +diagDns.toExponential(2),
}));
