// Rung 20: round turbulent jet impinging on a uniformly heated flat plate (ERCOFTAC Classic Collection
// case 025; Baughn et al. 1992 heat transfer, Cooper et al. 1993 flow): fully developed pipe jet, air,
// Re_D 23 000 (or 70 000), nozzle-to-plate H/D 2 or 6. Local Nu(r/D) = q D / (k (T_w - T_jet)) against the
// measured Nu / Re^0.7 to r/D 5.
// Quarter domain (symmetry x = 0 and z = 0); the plate is y = 0 (uniform flux q); the top y = H is the
// jet exit (1/7-power pipe profile, r < D/2) and otherwise an open (p = 0) boundary for entrainment, as
// are the far sides at r ~ 6D. SST (KL=1: Kato-Launder production; QCR=1) on the GPU via solveChtGpu.
// Usage: npx vite-node run_jet.ts <H/D> [Re] [nr] [ny]     data: ij{2,6}lr-nuss.dat (lr = Re 23 000) in $STONELAB_DATA/ercoftac/case025 (scripts/fetch-data.sh)
import { readFileSync } from "node:fs";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { solveChtGpu, type ChtProblem } from "../../../packages/physics/src/coldplate/cht";
import { Grid3, axisFaces } from "../../../packages/physics/src/coldplate/grid";
import { dataPath } from "../../../packages/physics/test/data";

// ERCOFTAC case 025's files, from scripts/fetch-data.sh
const DATA = dataPath("ercoftac", "case025");

const HD = Number(process.argv[2] ?? 2), Re = Number(process.argv[3] ?? 23000), nr = Number(process.argv[4] ?? 64), nyIn = Number(process.argv[5] ?? 48);
const D = 0.02, R = D / 2, H = HD * D, Lr = 6 * D;
const rho = 1.2, mu = 1.8e-5, cp = 1005, Pr = 0.71, k = (mu * cp) / Pr, Ub = (Re * mu) / (rho * D), q = 1000, Tin = 300;
// Radial axes: ~quarter of the cells across the jet (uniform), the rest stretched outwards.
const nJet = Math.round(nr / 4);
const ax = axisFaces([{ length: R, n: nJet }, { length: Lr - R, n: nr - nJet, cluster: "start", beta: 1.6 }]);
// Wall-normal: clustered at the plate (first cell ~ y+ 1 in the wall jet), mildly at the exit.
const ny = nyIn;
const grid = new Grid3(ax, axisFaces([{ length: H, n: ny, cluster: "both", beta: Number(process.env.BETA ?? 3) }]), ax);
const fluid = new Uint8Array(grid.n).fill(1);
const n7 = 7, Umax = Ub / ((2 * n7 * n7) / ((n7 + 1) * (2 * n7 + 1)));
const jetU = (x: number, _y: number, z: number) => { const r = Math.hypot(x, z); return r < R ? Umax * (1 - r / R) ** (1 / n7) : 0; };
// Top: the jet's square [0, R]^2 is an inlet (zero velocity outside the circle), the rest open.
const p: ChtProblem = {
  grid, mat: new Uint8Array(grid.n), materials: [{ name: "air", k }], fluidMaterial: 0,
  coolant: { name: "air", rho, cp, k, mu }, Tin,
  flowBoundaries: [
    { name: "jet", side: "y+", kind: "inlet", velocity: jetU, rect: [0, R, 0, R] },
    { name: "top1", side: "y+", kind: "outlet", p: 0, totalPressure: true, rect: [R, Lr, 0, Lr] },
    { name: "top2", side: "y+", kind: "outlet", p: 0, totalPressure: true, rect: [0, R, R, Lr] },
    { name: "plate", side: "y-", kind: "wall" },
    { name: "sx", side: "x-", kind: "symmetry" }, { name: "sz", side: "z-", kind: "symmetry" },
    { name: "ox", side: "x+", kind: "outlet", p: 0, totalPressure: true }, { name: "oz", side: "z+", kind: "outlet", p: 0, totalPressure: true },
  ],
  thermalBoundaries: [{ name: "plate", side: "y-", kind: "flux", q }],
};
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const t0 = performance.now();
const r = await solveChtGpu(device, p, {
  turbulence: { intensity: 0.04, length: 0.07 * D, katoLaunder: process.env.KL === "1", qcr: process.env.QCR === "1", ambientK: Number(process.env.AMBK ?? 1e-3), ...(process.env.TWF ? { thermalWallFunction: process.env.TWF === "auto" ? ("auto" as const) : process.env.TWF === "1" } : {}), ...(process.env.PRT ? { prt: process.env.PRT === "kays" ? ("kays" as const) : Number(process.env.PRT) } : {}), gpuSst: true },
  log: process.env.LOG ? console.log : undefined,
});
const T = r.T;
// Nu along the two symmetry rows (z = 0 and x = 0), first-cell temperature extrapolated to the wall
// with the conduction of the first half cell (y+ < 1 there).
const y1 = grid.yc[0]!;
const nuAt = (c: number) => (q * D) / (k * (T[c]! + (q * y1) / k - Tin));
const exp = readFileSync(`${DATA}/ij${HD}lr-nuss.dat`, "utf8").split("\n").filter((l) => /^\s*[\d.]/.test(l)).map((l) => l.trim().split(/\s+/).map(Number) as [number, number]);
const ours = Array.from({ length: grid.nx }, (_, i) => [grid.xc[i]! / D, 0.5 * (nuAt(grid.idx(i, 0, 0)) + nuAt(grid.idx(0, 0, i))) / Re ** 0.7] as const);
const at = (rd: number) => { for (let i = 1; i < ours.length; i++) if (ours[i]![0] >= rd) { const [a, b] = [ours[i - 1]!, ours[i]!]; return a[1] + ((rd - a[0]) / (b[0] - a[0])) * (b[1] - a[1]); } return NaN; };
// First-cell y+ on the plate (wall shear from the wall-function viscosity), max over the plate.
let ypMax = 0;
for (let k2 = 0; k2 < grid.nz; k2++) for (let i = 0; i < grid.nx; i++) {
  const c = grid.idx(i, 0, k2), fl = r.flow, nx = grid.nx, ny = grid.ny;
  const u = 0.5 * (fl.vel[0]![i + (nx + 1) * (ny * k2)]! + fl.vel[0]![i + 1 + (nx + 1) * (ny * k2)]!);
  const w = 0.5 * (fl.vel[2]![i + nx * (ny * k2)]! + fl.vel[2]![i + nx * (ny * (k2 + 1))]!);
  const mw = Number.isNaN(fl.muWall[c]!) ? mu : fl.muWall[c]!;
  ypMax = Math.max(ypMax, (y1 * Math.sqrt((mw * Math.hypot(u, w)) / y1 / rho)) / (mu / rho));
}
let rms = 0, nrm = 0;
const table = exp.map(([rd, nu]) => { const o = Math.abs(rd) < 1e-9 ? ours[0]![1] : at(rd); rms += (o / nu - 1) ** 2; nrm++; return { rd, exp: nu, ours: +o.toFixed(4), err: +((o / nu - 1) * 100).toFixed(1) }; });
console.log(JSON.stringify({ HD, Re, nr, ny, kl: process.env.KL === "1", qcr: process.env.QCR === "1", cells: grid.n, couplings: r.couplings, s: +((performance.now() - t0) / 1e3).toFixed(0), y1plusMax: +ypMax.toFixed(2), closure: +(r.audit.net / r.audit.advectedOut).toExponential(1), rmsPct: +(Math.sqrt(rms / nrm) * 100).toFixed(1) }));
// Mean radial velocity profiles against Cooper et al. (single wire, ij{H/D}lr-{r/D*10}-sw-mu.dat):
// along the z = 0 row, |u| / U_b against y / D, linear interpolation in y.
for (const rd of [0.5, 1, 1.5, 2, 2.5, 3]) {
  let txt: string;
  try { txt = readFileSync(`${DATA}/ij${HD}lr-${String(Math.round(rd * 10)).padStart(2, "0")}-sw-mu.dat`, "utf8"); } catch { continue; }
  const pts = txt.split("\n").filter((l) => /^\s*[\d.]/.test(l)).map((l) => l.trim().split(/\s+/).map(Number) as [number, number]);
  const i = grid.xc.findIndex((x) => x >= rd * D);
  const fl = r.flow, nx = grid.nx;
  const prof = Array.from({ length: grid.ny }, (_, j) => [grid.yc[j]! / D, 0.5 * (fl.vel[0]![i + (nx + 1) * j]! + fl.vel[0]![i + 1 + (nx + 1) * j]!) / Ub] as const);
  const ui = (y: number) => { if (y <= prof[0]![0]) return prof[0]![1] * (y / prof[0]![0]); for (let j = 1; j < prof.length; j++) if (y <= prof[j]![0]) { const [a, b] = [prof[j - 1]!, prof[j]!]; return a[1] + ((y - a[0]) / (b[0] - a[0])) * (b[1] - a[1]); } return NaN; };
  let e2 = 0, m = 0, eMax = 0, yE = 0, oMax = 0, yO = 0;
  for (const [y, u] of pts) { const o = ui(y); if (!Number.isFinite(o)) continue; e2 += (o - u) ** 2; m++; if (u > eMax) { eMax = u; yE = y; } }
  for (const [y, u] of prof) if (y < 0.5 && u > oMax) { oMax = u; yO = y; }
  console.log(`  profile r/D ${rd}: RMS(U/Ub) ${Math.sqrt(e2 / m).toFixed(3)}; wall-jet peak exp ${eMax.toFixed(3)} at y/D ${yE.toFixed(3)}, ours ${oMax.toFixed(3)} at ${yO.toFixed(3)}`);
}
// Probes (cell nearest (r/D, y/D) on the z = 0 row): velocity magnitude / U_b and k / U_b^2.
if (r.sst) for (const [rd, yd] of [[0, 1.5], [0, 1], [0, 0.5], [0, 0.2], [0, 0.05], [0.5, 0.05], [1, 0.03], [1.5, 0.03], [2, 0.03], [3, 0.04]] as const) {
  const i = grid.xc.reduce((b, x, ii) => (Math.abs(x - rd * D) < Math.abs(grid.xc[b]! - rd * D) ? ii : b), 0);
  const j = grid.yc.reduce((b, y, jj) => (Math.abs(y - yd * D) < Math.abs(grid.yc[b]! - yd * D) ? jj : b), 0);
  const c = grid.idx(i, j, 0), fl = r.flow, nx = grid.nx, ny = grid.ny;
  const u = 0.5 * (fl.vel[0]![i + (nx + 1) * j]! + fl.vel[0]![i + 1 + (nx + 1) * j]!), v = 0.5 * (fl.vel[1]![i + nx * j]! + fl.vel[1]![i + nx * (j + 1)]!);
  console.log(`  probe r/D ${rd} y/D ${yd}: |U|/Ub ${(Math.hypot(u, v) / Ub).toFixed(3)} k/Ub^2 ${(r.sst.k[c]! / Ub / Ub).toExponential(2)} nut/nu ${(r.sst.nut[c]! / (mu / rho)).toFixed(1)}`);
}
for (const t of table) console.log(`  r/D ${t.rd.toFixed(2)}: Nu/Re^0.7 exp ${t.exp.toFixed(4)} ours ${t.ours.toFixed(4)} (${t.err}%)`);
process.exit(0);
