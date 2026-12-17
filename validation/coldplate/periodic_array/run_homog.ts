// Homogenisation: a pin array's porous-medium coefficients from its periodic unit cell, then the array
// as a Darcy-Forchheimer zone (FlowProblem.porous) against the resolved array.
//   1. Unit cell (square array, solid fraction c, cut-cell cylinder, periodic x and y) at superficial
//      speeds U_i: G(U) = mu d U + rho f U^2 / 2, least squares for d, f.
//   2. Channel of N rows (one cell wide, symmetry sides = the array's mirror planes), inlet U, outlet:
//      resolved cylinders vs the porous zone; dp over the middle rows and over the whole array.
// Usage: npx vite-node run_homog.ts [c] [n per pitch] [Re_L,...]  (Re_L = rho U L / mu, L the pitch)
import { cutCellApertures, cylinderMesh } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, axisFaces, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";

const c = Number(process.argv[2] ?? 0.3), n = Number(process.argv[3] ?? 32);
const Res = (process.argv[4] ?? "1,10,50,100").split(",").map(Number);
const L = 1e-3, mu = 1e-3, rho = 1000, a = Math.sqrt((c * L * L) / Math.PI), h = L / n;
const symZ = [{ name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }] as const;
// 1. Unit cell.
const cellGrid = new Grid3(uniformFaces(0, L, n), uniformFaces(0, L, n), uniformFaces(0, h, 1));
const cellAp = cutCellApertures(cellGrid, () => true, [cylinderMesh(2, -1, 1, L / 2, L / 2, a, 2048)], 1);
const pts: [number, number][] = [];
for (const Re of Res) {
  const U = (Re * mu) / (rho * L);
  const s = new FlowSolver({ grid: cellGrid, fluid: cellAp.fluid, apert: cellAp.apert, vfrac: cellAp.vfrac, rho, mu, boundaries: [...symZ], periodic: [true, true, false], drive: { axis: 0, massFlow: rho * U * L * h } });
  const r = s.solve({ tol: 1e-9, maxOuter: 20000 });
  pts.push([U, s.gradP]);
  console.log(`cell Re_L ${Re}: U ${U.toExponential(3)} G ${s.gradP.toExponential(4)} Pa/m (${r.outer} outer, ${r.converged ? "converged" : "NOT converged"})`);
}
// Least squares G/U = mu d + (rho f / 2) U.
let sx = 0, sy = 0, sxx = 0, sxy = 0;
for (const [U, G] of pts) { const x = U, y = G / U; sx += x; sy += y; sxx += x * x; sxy += x * y; }
const m = pts.length, slope = (m * sxy - sx * sy) / (m * sxx - sx * sx), icpt = (sy - slope * sx) / m;
const d = icpt / mu, f = (2 * slope) / rho;
console.log(`fit: d ${d.toExponential(4)} 1/m^2 (K = ${(1 / d).toExponential(3)} m^2), f ${f.toExponential(4)} 1/m`);
for (const [U, G] of pts) console.log(`  U ${U.toExponential(3)}: G ${G.toExponential(4)} fit ${(mu * d * U + 0.5 * rho * f * U * U).toExponential(4)}`);
// 2. Channel: 2 pitches in, N rows, 4 pitches out.
const N = 8, x0 = 2 * L, x1 = x0 + N * L, Lx = x1 + 4 * L;
const Re = Res[Res.length - 1]!, U = (Re * mu) / (rho * L);
const grid = new Grid3(uniformFaces(0, Lx, Math.round(Lx / h)), uniformFaces(0, L, n), uniformFaces(0, h, 1));
const bnd = [{ name: "in", side: "x-", kind: "inlet", velocity: U }, { name: "out", side: "x+", kind: "outlet", p: 0 }, { name: "y-", side: "y-", kind: "symmetry" }, { name: "y+", side: "y+", kind: "symmetry" }, ...symZ] as const;
const meshes = Array.from({ length: N }, (_, r) => cylinderMesh(2, -1, 1, x0 + (r + 0.5) * L, L / 2, a, 2048));
const ap = cutCellApertures(grid, () => true, meshes, 1);
const res = new FlowSolver({ grid, fluid: ap.fluid, apert: ap.apert, vfrac: ap.vfrac, rho, mu, boundaries: [...bnd] });
const rr = res.solve({ tol: 1e-9, maxOuter: 30000 });
const zone = new Uint8Array(grid.n);
for (let k = 0; k < grid.nz; k++) for (let j = 0; j < grid.ny; j++) for (let i = 0; i < grid.nx; i++) if (grid.xc[i]! > x0 && grid.xc[i]! < x1) zone[grid.idx(i, j, k)] = 1;
const por = new FlowSolver({ grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu, boundaries: [...bnd], porous: { zone, zones: [{ d: [d, d, d], f: [f, f, f] }] } });
const pr = por.solve({ tol: 1e-9, maxOuter: 30000 });
const pAt = (s: FlowSolver, x: number, vf?: Float32Array) => { let i = 0; while (grid.xc[i]! < x) i++; let pa = 0, A = 0; for (let j = 0; j < grid.ny; j++) { const cc = grid.idx(i, j, 0); if (!s.prob.fluid[cc]) continue; const w = grid.dy[j]! * (vf ? vf[cc]! : 1); pa += s.p[cc]! * w; A += w; } return pa / A; };
// Sections half way between rows (cell edges): rows 3-6 (developed) and the whole array +- half a pitch.
const dpMid = (s: FlowSolver, vf?: Float32Array) => pAt(s, x0 + 2 * L, vf) - pAt(s, x0 + 6 * L, vf);
const dpAll = (s: FlowSolver, vf?: Float32Array) => pAt(s, x0 - 0.5 * L, vf) - pAt(s, x1 + 0.5 * L, vf);
const out = { c, n, Re, d, f, resolved: { dpMid: dpMid(res, ap.vfrac), dpAll: dpAll(res, ap.vfrac), converged: rr.converged }, porous: { dpMid: dpMid(por), dpAll: dpAll(por), converged: pr.converged }, cellG: pts };
console.log(`channel Re_L ${Re}, ${N} rows: dp rows 3-6 resolved ${out.resolved.dpMid.toFixed(3)} Pa, porous ${out.porous.dpMid.toFixed(3)} Pa (${((out.porous.dpMid / out.resolved.dpMid - 1) * 100).toFixed(1)}%); whole array resolved ${out.resolved.dpAll.toFixed(3)}, porous ${out.porous.dpAll.toFixed(3)} (${((out.porous.dpAll / out.resolved.dpAll - 1) * 100).toFixed(1)}%)`);
console.log(JSON.stringify(out));
