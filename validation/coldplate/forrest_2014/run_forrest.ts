// Rung 23: turbulent and transitional heat transfer in a wide, shallow water channel heated on one side --
// the channel of a battery or power-module cold plate. Forrest, E.C., "Study of turbulent single-phase
// heat transfer and onset of nucleate boiling in high aspect ratio mini-channels to support the MITR
// LEU conversion", MIT PhD thesis 2014 (hdl:1721.1/92100); J. Heat Transfer 138(2) 021704 (2016).
// Test section: gap 1.96 mm, width 55.9 mm (29:1, D_h = 2 x gap = 3.91 mm), channel 482.6 mm, one wall
// (316 stainless steel, 1.52 mm) Joule-heated at uniform flux over a width of 51 mm and a length of
// 304.8 mm, vertical upflow; the facing wall is unheated. Data: thesis Table C1 (data/table_c1.json,
// 463 points: Re 3 765 - 65 922, Pr 2.2 - 5.6), local Nu at the channel's transverse centre at
// z/D_h = 43.5 - 84.0 from the channel inlet, with each point's 95% uncertainty (~ +-7-18%).
// Nu = q'' D_h / (k (T_w - T_b)), T_w the wetted surface temperature.
//
// Model: the channel's transverse centre as a 2-D plane channel (x along the flow, y across the gap),
// the heated wall at y = 0 with q'' on x in [x_h, x_h + 304.8 mm], the other wall adiabatic. The heater
// is assumed centred on the channel (x_h = 88.9 mm; the thesis gives the lengths, not the offset).
// Constant properties at each point's bulk Pr, Re; uniform inflow (5% intensity) at the channel inlet
// (the test section is fed by a smooth nozzle). SST with the solver's defaults (thermal wall function
// "auto", Kays Pr_t), wall-resolved grid (first cell y+ < 1).
// Reported: per condition (mass flux G, heat flux), the mean over its points of Nu_model / Nu_exp at the
// same z/D_h, and the fraction of points inside the experiment's 95% band.
// Usage: npx vite-node run_forrest.ts [every Nth condition, default 1]   env: NY (cells across the gap,
//   80), BETA (wall clustering, 1.10), DX (mm, 1), ONLY (comma list of condition indices), OUT (json)
import { readFileSync, writeFileSync } from "node:fs";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { solveChtGpu, type ChtProblem } from "../../../packages/physics/src/coldplate/cht";
import { Grid3, axisFaces, uniformFaces } from "../../../packages/physics/src/coldplate/grid";

type Row = [number, number, number, number, number, number, number, number, number, number, number]; // P G q z+ Tb Tw Pr Re eRe Nu eNu
const rows: Row[] = JSON.parse(readFileSync(new URL("./data/table_c1.json", import.meta.url), "utf8")).rows;
// Conditions: consecutive rows with the same G and q'' (one bulk inlet temperature).
const conds: Row[][] = [];
for (const r of rows) { const last = conds.at(-1); if (last && last[0]![1] === r[1] && last[0]![2] === r[2] && r[3] > last.at(-1)![3]) last.push(r); else conds.push([r]); }
const every = Number(process.argv[2] ?? 1);
const only = process.env.ONLY ? process.env.ONLY.split(",").map(Number) : null;
const pick = conds.map((c, i) => [c, i] as const).filter(([, i]) => (only ? only.includes(i) : i % every === 0));

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });

const gap = 1.96e-3, Dh = 2 * gap, Lc = 0.4826, LH = 0.3048, xh = (Lc - LH) / 2;
const ny = Number(process.env.NY ?? 80), beta = Number(process.env.BETA ?? 1.1), dx = Number(process.env.DX ?? 1) * 1e-3;
const out: unknown[] = [];
let allIn = 0, allN = 0, sumLog = 0;
for (const [c, ci] of pick) {
  // Mean Re and Pr over the condition's points (they drift a few % with the bulk temperature).
  const Re = c.reduce((a, r) => a + r[7], 0) / c.length, Pr = c.reduce((a, r) => a + r[6], 0) / c.length;
  const rho = 1000, cp = 4180, U = 1, nu = (U * Dh) / Re, mu = rho * nu, k = (mu * cp) / Pr;
  const q = 1e4 * (k / 0.6); // any flux: constant properties make Nu independent of it
  const grid = new Grid3(axisFaces([{ length: Lc, n: Math.round(Lc / dx) }]), axisFaces([{ length: gap, n: ny, cluster: "both", beta }]), uniformFaces(0, gap, 1));
  const p: ChtProblem = {
    grid, mat: new Uint8Array(grid.n), materials: [{ name: "water", k }], fluidMaterial: 0,
    coolant: { name: "water", rho, cp, k, mu }, Tin: 300,
    flowBoundaries: [
      { name: "inlet", side: "x-", kind: "inlet", velocity: U }, { name: "outlet", side: "x+", kind: "outlet", p: 0 },
      { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
    ],
    thermalBoundaries: [{ name: "heater", side: "y-", kind: "flux", q, rect: [xh, xh + LH, -1, 1] }],
  };
  const t0 = performance.now();
  const r = await solveChtGpu(device, p, { turbulence: { intensity: 0.05, length: 0.1 * gap }, log: process.env.LOG ? console.log : undefined });
  const T = r.T, vel = r.flow.vel[0]!, nx = grid.nx;
  const nuAt = (zp: number) => {
    const x = zp * Dh, i = Math.min(nx - 1, Math.max(0, Math.round(x / dx - 0.5)));
    let num = 0, den = 0;
    for (let j = 0; j < grid.ny; j++) { const u = 0.5 * (vel[i + (nx + 1) * j]! + vel[i + 1 + (nx + 1) * j]!); num += u * T[grid.idx(i, j, 0)]! * grid.dy[j]!; den += u * grid.dy[j]!; }
    const Tb = num / den, Tw = T[grid.idx(i, 0, 0)]! + (q * grid.yc[0]!) / k; // first cell y+ < 1: linear to the wall
    return (q * Dh) / (k * (Tw - Tb));
  };
  const pts = c.map((row) => { const m = nuAt(row[3]); return { zp: row[3], Re: row[7], Pr: row[6], exp: row[9], eNu: row[10], model: Number(m.toFixed(2)), inBand: Math.abs(m - row[9]) <= row[10] }; });
  const ratio = pts.reduce((a, x) => a + x.model / x.exp, 0) / pts.length;
  const inB = pts.filter((x) => x.inBand).length;
  allIn += inB; allN += pts.length; sumLog += pts.reduce((a, x) => a + Math.log(x.model / x.exp), 0);
  // First fluid cell y+ (Dean C_f for the scale).
  const yp = (grid.yc[0]! * Math.sqrt((0.073 * (Re / 2) ** -0.25) / 2) * U) / nu;
  const gn = (() => { const f = (0.79 * Math.log(Re) - 1.64) ** -2; return ((f / 8) * (Re - 1000) * Pr) / (1 + 12.7 * Math.sqrt(f / 8) * (Pr ** (2 / 3) - 1)); })();
  console.log(`cond ${String(ci).padStart(2)}: G ${c[0]![1]} q ${c[0]![2]} kW/m2  Re ${Re.toFixed(0).padStart(6)} Pr ${Pr.toFixed(2)}  Nu model/exp ${ratio.toFixed(3)} (${inB}/${pts.length} in band)  exp ${pts.map((x) => x.exp.toFixed(1)).join(" ")}  model ${pts.map((x) => x.model.toFixed(1)).join(" ")}  Gnielinski ${gn.toFixed(1)}  y+ ${yp.toFixed(2)}  ${((performance.now() - t0) / 1e3).toFixed(0)} s`);
  out.push({ cond: ci, G: c[0]![1], q: c[0]![2], Re, Pr, ratio, inBand: inB, pts });
}
console.log(`ALL: ${allN} points, geometric-mean Nu model/exp ${Math.exp(sumLog / allN).toFixed(3)}, ${allIn}/${allN} (${((100 * allIn) / allN).toFixed(0)}%) inside the experiment's 95% band`);
if (process.env.OUT) writeFileSync(process.env.OUT, JSON.stringify(out, null, 1));
process.exit(0);
