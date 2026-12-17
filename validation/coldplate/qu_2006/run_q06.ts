import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { qu2006Case, Q06 } from "../../../packages/physics/src/coldplate/cases/qu2006";
import { sampleCells } from "../../../packages/physics/src/coldplate/cht";
const [Re, Tc, scale] = [Number(process.argv[2]), Number(process.argv[3]), Number(process.argv[4] ?? 1)];
const T = Tc + 273.15;
const mu = 2.414e-5 * 10 ** (247.8 / (T - 140)), rho = 1000 * (1 - ((Tc + 288.9414) / (508929.2 * (Tc + 68.12963))) * (Tc - 3.9863) ** 2);
const c = qu2006Case({ Re, rho, mu, scale });
const s = new FlowSolver({ grid: c.grid, fluid: c.fluid, rho, mu, boundaries: c.boundaries });
const t0 = performance.now();
const r = s.solve({ tol: 1e-7, maxOuter: 4000 });
const g = c.grid;
const pPlane = (x: number) => { let i = 0; while (g.xc[i + 1]! < x) i++; let a = 0, A = 0; for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const cc = g.idx(i, j, k); if (c.fluid[cc]) { const dA = g.dy[j]! * g.dz[k]!; a += s.p[cc]! * dA; A += dA; } } return a / A; };
// Pressure: inlet half-plenum start (x=0) to outlet plenum end (p=0).
const dpShallow = pPlane(1e-9);
// Deep -> shallow plenum contraction and shallow -> deep expansion are outside the domain: Table 2 with
// K_c1 = 0.674 + 1.2501 b + 0.3417 b^2 - 0.8358 b^3 (b = Wp2/Hch > 1? the paper's beta_p2) -- reported separately.
// Centre-line velocity along x (channel mid-plane y = Wp2/2 -> last y cell, z = Hch/2).
const uc: string[] = [];
const ucAt = (x: number) => sampleCells(g, Float64Array.from({ length: g.n }, (_, cc) => { const i = cc % g.nx, rest = (cc - i); return 0.5 * (s.vel[0]![i + (g.nx + 1) * (rest / g.nx)]! + s.vel[0]![i + 1 + (g.nx + 1) * (rest / g.nx)]!); }), x, Q06.Wp2 / 2, Q06.Hch / 2);
for (const xp of [0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.1]) uc.push(`${(xp * 100).toFixed(1)}cm ${ucAt(c.x0 + xp).toFixed(3)}`);
console.log(`Re ${Re} T ${Tc} C (mu ${mu.toExponential(4)}): ${g.nx}x${g.ny}x${g.nz}, outer ${r.outer} conv ${r.converged} ${((performance.now() - t0) / 1e3).toFixed(0)} s; um ${c.um.toFixed(3)} m/s; dp(shallow plenum, x=0 -> end) ${(dpShallow / 1e5).toFixed(4)} bar; u_c: ${uc.join(", ")}`);
