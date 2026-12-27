// Turbulent heat transfer: developed plane channel (half channel, symmetry at the centre plane) over a
// thin copper wall heated at uniform flux, SST through solveChtGpu (the coolant conductivity gains
// rho cp nu_t / Pr_t). Developed Nu_Dh (Dh = 4h, both walls heated) against Gnielinski and
// Dittus-Boelter, on wall-resolved and wall-function grids.
// Usage: npx vite-node run_heated.ts <Re_2h> <Pr> <ny> <beta> [L/h] [nx]
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { solveChtGpu, type ChtProblem } from "../../../packages/physics/src/coldplate/cht";
import { kaderTPlus } from "../../../packages/physics/src/turbulence/sst";
import { Grid3, axisFaces, uniformFaces } from "../../../packages/physics/src/coldplate/grid";

const Re = Number(process.argv[2] ?? 20000), Pr = Number(process.argv[3] ?? 6), ny = Number(process.argv[4] ?? 60), beta = Number(process.argv[5] ?? 1.08);
const Lh = Number(process.argv[6] ?? 80), nx = Number(process.argv[7] ?? 160);
const h = 0.01, U = 1, rho = 1000, cp = 4180, nu = (U * 2 * h) / Re, mu = rho * nu, k = (mu * cp) / Pr;
const ts = 0.5e-3, kCu = 390, q = 1e5;
const grid = new Grid3(axisFaces([{ length: Lh * h, n: nx }]), axisFaces([{ length: ts, n: 2 }, { length: h, n: ny, cluster: "start", beta }], -ts), uniformFaces(0, 0.1 * h, 1));
const mat = new Uint8Array(grid.n);
for (let c = 0; c < grid.n; c++) mat[c] = process.env.NOSOLID || grid.yc[Math.floor(c / grid.nx) % grid.ny]! > 0 ? 1 : 0;
const p: ChtProblem = {
  grid, mat, materials: [{ name: "copper", k: kCu }, { name: "coolant", k }], fluidMaterial: 1,
  coolant: { name: "coolant", rho, cp, k, mu }, Tin: 300,
  flowBoundaries: [
    { name: "inlet", side: "x-", kind: "inlet", velocity: U, rect: [process.env.NOSOLID ? -1 : 0, h, -1, 1] },
    { name: "outlet", side: "x+", kind: "outlet", p: 0, rect: [process.env.NOSOLID ? -1 : 0, h, -1, 1] },
    { name: "centre", side: "y+", kind: "symmetry" },
    { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
  ],
  thermalBoundaries: [{ name: "heater", side: "y-", kind: "flux", q }],
};
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const t0 = performance.now();
const r = await solveChtGpu(device, p, { flow: { ...(process.env.ALPHA ? { alphaU: Number(process.env.ALPHA) } : {}), ...(process.env.SCHEME ? { scheme: process.env.SCHEME as "vanleer" | "linearUpwind" | "central" } : {}) }, turbulence: { intensity: 0.05, length: 0.1 * h, wallFunction: process.env.WF !== "0", gpuSst: process.env.CPUSST !== "1", nearWall: process.env.NW === "1", ...(process.env.PRT ? { prt: process.env.PRT === "kays" ? "kays" as const : Number(process.env.PRT) } : {}), ...(process.env.TWF ? { thermalWallFunction: process.env.TWF === "auto" ? "auto" as const : process.env.TWF === "1" } : {}) }, log: process.env.LOG ? console.log : undefined });
const T = r.T, vel = r.flow.vel[0]!;
const fe = Math.log(2 * Re);
const f = (0.79 * fe - 1.64) ** -2, ReD = 2 * Re;
const gn = ((f / 8) * (ReD - 1000) * Pr) / (1 + 12.7 * Math.sqrt(f / 8) * (Pr ** (2 / 3) - 1));
const db = 0.023 * ReD ** 0.8 * Pr ** 0.4;
const jf = 2; // first fluid row
const utau = Math.sqrt((0.073 * Re ** -0.25) / 2) * U;
console.log(`Re_2h ${Re} (Re_Dh ${ReD}), Pr ${Pr}, ny ${ny}: first fluid centre y+ ${(grid.yc[jf]! * utau / nu).toFixed(2)} (Dean u_tau); ${grid.n} cells; ${((performance.now() - t0) / 1e3).toFixed(0)} s; closure ${(r.audit.net / r.audit.advectedOut).toExponential(1)}`);
for (const fr of [0.5, 0.7, 0.9]) {
  const i = Math.round(fr * nx);
  let num = 0, den = 0;
  for (let j = jf; j < grid.ny; j++) {
    const c = grid.idx(i, j, 0), u = 0.5 * (vel[i + (nx + 1) * j]! + vel[i + 1 + (nx + 1) * j]!);
    num += u * T[c]! * grid.dy[j]!;
    den += u * grid.dy[j]!;
  }
  const Tb = num / den, Tw = T[grid.idx(i, 1, 0)]! - (q * 0.5 * grid.dy[1]!) / kCu;
  const Nu = (q * 4 * h) / (k * (Tw - Tb));
  const cw = grid.idx(i, jf, 0), s = r.sst!;
  const uw = 0.5 * (vel[i + (nx + 1) * jf]! + vel[i + 1 + (nx + 1) * jf]!), mw = r.flow.muWall[cw]!;
  const utauS = Math.sqrt(((Number.isNaN(mw) ? mu : mw) * uw) / (grid.yc[jf]! * rho)), ustarK = 0.09 ** 0.25 * Math.sqrt(s.k[cw]!);
  console.log(`x/h ${(grid.xc[i]! / h).toFixed(0)}: Nu_Dh ${Nu.toFixed(1)}; Gnielinski ${gn.toFixed(1)} (${((Nu / gn - 1) * 100).toFixed(1)}%), Dittus-Boelter ${db.toFixed(1)} (${((Nu / db - 1) * 100).toFixed(1)}%); wall cell u_tau (shear) ${utauS.toFixed(4)}, u* (k) ${ustarK.toFixed(4)}, Dean ${utau.toFixed(4)}`);
  if (process.env.PROFILE) for (let j = jf; j < Math.min(grid.ny, jf + 5); j++) {
    const c = grid.idx(i, j, 0), yp = (grid.yc[j]! * utauS) / nu;
    console.log(`  y+ ${yp.toFixed(1)}: T+ ${(((Tw - T[c]!) * rho * cp * utauS) / q).toFixed(2)} (Kader ${kaderTPlus(yp, Pr).toFixed(2)}), nu_t/nu ${(s.nut[c]! / nu).toFixed(2)}`);
  }
}
process.exit(0);
