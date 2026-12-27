// Rung 17: turbulent flow and endwall heat transfer in a staggered pin-fin array (Ames et al.; ERCOFTAC
// KBwiki UFR 4-18, the SIG15 workshop case). 8 rows, D = 25.4 mm, S/D = X/D = 2.5, H/D = 2, air,
// Re_D (gap bulk velocity V_BG = P/(P-D) V0) 3000 / 10000 / 30000, uniform heat flux on the bottom
// endwall (the pins and the top wall adiabatic).
// Domain as the workshop's (X_inlet = -10 D, X_outlet = 32.5 D, row 1 at X = 0), but one half pitch
// wide between symmetry planes through the pin centres (row 1 pins centred on y = 0, row 2 on
// y = 1.25 D) instead of two pitches with periodic sides: equivalent for a steady or symmetric mean flow.
// Below the endwall a thin low-conductivity board (0.02 D, k 0.2 W/m K, the foil's epoxy backing) takes
// the flux at its bottom face so the endwall temperature is the board's top face, as in sst_channel.
// Outputs as the workshop defines them:
//   f = dp / (2 rho V_BG^2 N_rows), dp between the sections X/D = -5 and 22.5 (section-mean p);
//   Nu = q D / (lambda (Tw - Tref(X))), Tref = Tin + q S_h(X) / (rho cp V0 S_inlet), S_h the heated
//   area upstream of X; Nu_av its average over the bottom wall for -2.5 <= X/D <= 20.
// Usage: npx vite-node run_pinfin.ts <Re_D> [scale]   env: SSTDT (D/V_BG units, default 0.1), SSTAVG
//   (default 100; 0 = steady), WF=0 (wall-resolved), INT (inlet intensity of V_BG, default 0.05),
//   CUT=ap (cut-cell apertures for the flow), TURB=0 (laminar: the code-to-code check against openfoam/ at low Re).
import { writeFileSync } from "node:fs";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { solveChtGpu, type ChtProblem } from "../../../packages/physics/src/coldplate/cht";
import { cutCellApertures, cutCellWalls, cylinderMesh, mergeMeshes, voxelizeMesh } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, axisFaces } from "../../../packages/physics/src/coldplate/grid";

const Re = Number(process.argv[2] ?? 10000), scale = Number(process.argv[3] ?? 1);
const D = 0.0254, P = 2.5 * D, H = 2 * D, NR = 8;
const rho = 1.177, mu = 1.846e-5, cp = 1006, Pr = 0.71, lam = (mu * cp) / Pr, nu = mu / rho;
const VBG = (Re * nu) / D, V0 = ((P - D) / P) * VBG;
const q = 500, Tin = 300, tb = 0.02 * D, kb = 0.2;
const xIn = -10 * D, xOut = 32.5 * D, W = P / 2;
// PER=1: one full pitch wide with periodic sides (y from -W to W; odd rows straddle the wrap), so the
// wakes may shed antisymmetrically; default: the half pitch between symmetry planes.
const PER = process.env.PER === "1", y0 = PER ? -W : 0, Wd = PER ? 2 * W : W;

// Grid: uniform h = D / (16 s) over the pins (X/D -2.5 .. 20), stretched up- and downstream.
const n = Math.round(16 * scale), h = D / n;
const xs = axisFaces([
  { length: -2.5 * D - xIn, n: Math.round(18 * scale), cluster: "end", beta: 1.6 },
  { length: 22.5 * D, n: Math.round(22.5 * n) },
  { length: xOut - 20 * D, n: Math.round(36 * scale), cluster: "start", beta: 1.6 },
], xIn);
const ys = axisFaces([{ length: Wd, n: Math.round((PER ? 2.5 : 1.25) * n) }], y0);
const zs = axisFaces([{ length: tb, n: 2 }, { length: H, n: Math.round(2 * n), cluster: "both", beta: 1.4 }], -tb);
const grid = new Grid3(xs, ys, zs);

// Pins: row r at X = r P, centred on y = 0 (even rows) or y = W (odd rows); cut cells on their walls.
const pins = Array.from({ length: NR }, (_, r) => ({ x: r * P, y: r % 2 ? W : 0 }));
if (PER) for (let r = 1; r < NR; r += 2) pins.push({ x: r * P, y: -W });
const mesh = mergeMeshes(pins.map((c) => cylinderMesh(2, 0, H + D, c.x, c.y, D / 2, 512)));
const inPin = voxelizeMesh(grid, mesh, 1).inside;
const BOARD = 0, AIR = 1, PIN = 2;
const mat = new Uint8Array(grid.n);
for (let c = 0; c < grid.n; c++) {
  const k = Math.floor(c / (grid.nx * grid.ny));
  mat[c] = grid.zc[k]! < 0 ? BOARD : inPin[c] ? PIN : AIR;
}
const wd = cutCellWalls(grid, (c) => mat[c] === AIR, [mesh], 1);
// CUT=ap: the flow sees the pins through partial face areas and cells (cutCellApertures) instead of
// whole blocked cells; default: whole cells with cut-cell wall distances.
const cut = process.env.CUT === "ap" ? cutCellApertures(grid, (c) => mat[c] !== BOARD, [mesh], 1) : undefined;
const inPinXY = (x: number, y: number) => pins.some((c) => (x - c.x) ** 2 + (y - c.y) ** 2 < (D / 2) ** 2);

const p: ChtProblem = {
  grid, mat, fluidMaterial: AIR, wallDist: wd.wallDist, Tin, cut, ...(PER ? { periodic: [false, true, false] as const } : {}),
  materials: [{ name: "board", k: kb }, { name: "air", k: lam }, { name: "pin (adiabatic)", k: 1e-4 }],
  coolant: { name: "air", rho, cp, k: lam, mu },
  flowBoundaries: [
    { name: "inlet", side: "x-", kind: "inlet", velocity: V0, rect: [y0, y0 + Wd, 0, H] },
    { name: "outlet", side: "x+", kind: "outlet", p: 0, rect: [y0, y0 + Wd, 0, H] },
    ...(PER ? [] : [{ name: "y-", side: "y-", kind: "symmetry" } as const, { name: "y+", side: "y+", kind: "symmetry" } as const]),
  ],
  // Flux into the board under the air only (the pins sit on unheated footprints, as the workshop's
  // adiabatic pin walls); the board's sides and the rest of the domain are adiabatic.
  thermalBoundaries: [{ name: "foil", side: "z-", kind: "flux", q: (x, y) => (inPinXY(x, y) ? 0 : q) }],
};

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxBufferSize", "maxStorageBufferBindingSize"] });
const t0 = performance.now();
const tUnit = D / VBG, avg = Number(process.env.SSTAVG ?? 100);
// Workshop URANS inflow: k = 1.5 (I V_BG)^2, omega from l = 0.1 kappa D_H (D_H = 2 H).
const I = Number(process.env.INT ?? 0.05);
const r = await solveChtGpu(device, p, {
  turbulence: process.env.TURB === "0" ? undefined : {
    intensity: (I * VBG) / V0, length: 0.1 * 0.42 * 2 * H,
    ...(process.env.WF === "0" ? { wallFunction: false } : process.env.WF === "k" ? { wallFunction: "k" as const } : {}),
    ...(process.env.TWF ? { thermalWallFunction: process.env.TWF === "auto" ? ("auto" as const) : process.env.TWF === "1" } : {}),
    ...(process.env.PRT ? { prt: process.env.PRT === "kays" ? ("kays" as const) : Number(process.env.PRT) } : {}),
    ...(avg > 0 ? { sstDt: Number(process.env.SSTDT ?? 0.1) * tUnit, sstAverage: avg } : {}),
  },
  ...(process.env.SCHEME ? { flow: { scheme: process.env.SCHEME as "vanleer" | "linearUpwind" | "central" } } : {}),
  log: process.env.LOG ? console.log : undefined,
});
const secs = (performance.now() - t0) / 1e3;

// Section-mean pressure at X (linear between the two cell centres around it).
const { nx, ny } = grid;
const air = (c: number) => mat[c] === AIR;
const pAt = (x: number) => {
  let i = 0; while (grid.xc[i + 1]! < x) i++;
  const w = (x - grid.xc[i]!) / (grid.xc[i + 1]! - grid.xc[i]!);
  let s = 0, A = 0;
  for (let k = 0; k < grid.nz; k++) for (let j = 0; j < ny; j++) {
    const c0 = grid.idx(i, j, k), c1 = grid.idx(i + 1, j, k);
    if (air(c0) && air(c1)) { const a = grid.dy[j]! * grid.dz[k]!; s += ((1 - w) * r.flow.p[c0]! + w * r.flow.p[c1]!) * a; A += a; }
  }
  return s / A;
};
const dp = pAt(-5 * D) - pAt(22.5 * D);
const f = dp / (2 * rho * VBG ** 2 * NR);
// Per-row loss coefficient between the sections half way between rows (X = (r - 1/2) P).
const pMid = Array.from({ length: NR + 1 }, (_, r) => pAt((r - 0.5) * P));
const fRow = pMid.slice(0, NR).map((v, r) => (v - pMid[r + 1]!) / (2 * rho * VBG ** 2));

// Endwall Nu: Tw from the board's top face (cell centre minus the conduction drop over half a cell).
const kAir = grid.zc.findIndex((z) => z > 0), kTop = kAir - 1;
const Sin = Wd * H, heatedTot = (() => { let s = 0; for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) if (!inPinXY(grid.xc[i]!, grid.yc[j]!)) s += grid.dx[i]! * grid.dy[j]!; return s; })();
const Lx = xOut - xIn;
let nuSum = 0, aSum = 0;
const rows: { x: number; nu: number }[] = [];
for (let i = 0; i < nx; i++) {
  const x = grid.xc[i]!;
  const Tref = Tin + (q * ((x - xIn) / Lx) * heatedTot) / (rho * cp * V0 * Sin);
  let ls = 0, la = 0;
  for (let j = 0; j < ny; j++) {
    const ca = grid.idx(i, j, kAir);
    if (!air(ca)) continue;
    const cb = grid.idx(i, j, kTop);
    const Tw = r.T[cb]! + (q * 0.5 * grid.dz[kTop]!) / kb;
    const Nu = (q * D) / (lam * (Tw - Tref)), a = grid.dx[i]! * grid.dy[j]!;
    ls += Nu * a; la += a;
  }
  if (la > 0) rows.push({ x: x / D, nu: ls / la });
  if (x >= -2.5 * D && x <= 20 * D) { nuSum += ls; aSum += la; }
}
const NuAv = nuSum / aSum;
const ref: Record<number, { f: number; nu: number; sstF?: number; sstNu?: number; les?: [number, number] }> = {
  3000: { f: 0.111, nu: 22.1, les: [0.1076, 21.6] },
  10000: { f: 0.095, nu: 54.1, sstF: 0.0883, sstNu: 33.1, les: [0.0939, 48.6] },
  30000: { f: 0.07, nu: 111.5, sstF: 0.0744, sstNu: 72 },
};
const e = ref[Re];
console.log(`Ames pin fins, Re_D ${Re}, scale ${scale}: ${grid.n} cells (D/h ${n}), ${cut ? `apertures: ${cut.cutFaces} cut faces, ${cut.cutCells} cut cells` : `cut ${wd.cut}`}, ${secs.toFixed(0)} s, couplings ${r.couplings}${r.unsteady ? `, URANS ${r.unsteady.steps} steps, fluctuation ${r.unsteady.fluctuation.toExponential(1)}` : ""}; closure ${(r.audit.net / r.audit.advectedOut).toExponential(1)}`);
console.log(`f ${f.toFixed(4)}${e ? ` (exp ${e.f}, ${((f / e.f - 1) * 100).toFixed(1)}%${e.sstF ? `; Code_Saturne SST ${e.sstF}` : ""}${e.les ? `; LES ${e.les[0]}` : ""})` : ""}`);
console.log(`per-row f ${fRow.map((v) => v.toFixed(4)).join(" ")}`);
console.log(`Nu_av ${NuAv.toFixed(1)}${e ? ` (exp ${e.nu}, ${((NuAv / e.nu - 1) * 100).toFixed(1)}%${e.sstNu ? `; Code_Saturne SST ${e.sstNu}` : ""}${e.les ? `; LES ${e.les[1]}` : ""})` : ""}`);
writeFileSync(process.env.OUT ?? `result_Re${Re}_s${scale}.json`, JSON.stringify({ Re, scale, cells: grid.n, secs, f, fRow, NuAv, rows }, null, 1));
process.exit(0);
