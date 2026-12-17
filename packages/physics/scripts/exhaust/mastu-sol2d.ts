// MAST-U SXD / ED / CD on the coupled 2-D SOL (Sol2D): the same SOLPS rings, carbon, 2-D neutrals and density scan
// as mastu-neutrals.ts, but the rings exchange particles and heat across the field (D, chi) and the outermost ring
// loses plasma through a far-side decay length (recycled at the wall). Tests whether cross-field / sidewall losses
// (Umansky 2017/2019) give MAST-U's Super-X front its low sensitivity, which independent rings cannot.
//   npx tsx scripts/exhaust/mastu-sol2d.ts <SXD|ED|CD> out.json
//   env: as mastu-neutrals (CC, NU0, NU1, FAC, RES, LAMQ, RINGS, MOL, TWOT, FI) plus D (m^2/s, 0.3), CHI (m^2/s, 1),
//        FAR (far-side decay length in mm, 5; "closed"). D=0 CHI=0 FAR=closed reproduces mastu-neutrals.
import { readFileSync, writeFileSync } from "node:fs";
import { HydrogenRates, RateTable } from "../../src/atomic";
import { MolecularRates } from "../../src/atomic";
import { Leg1D, Sol2D } from "../../src/edge";
import { polygon } from "../../src/numeric";
import { NeutralGrid2D, TubeNeutralCoupling, type CoupledTube } from "../../src/neutrals";

const [cfg, out] = process.argv.slice(2);
if (!process.env.STONELAB_DATA) throw new Error("set STONELAB_DATA to the data root holding exhaust/validation/data (MAST-U geometry)");
const V = `${process.env.STONELAB_DATA}/exhaust/validation/data`;
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const cf = JSON.parse(readFileSync("test/plasma/fixtures/carbon_mavrin_5e16.json", "utf8"));
const carbon = new RateTable(cf.Te, [1e17, 1e22], (cf.Lz as number[]).map((z) => [z, z]));
const geo = JSON.parse(readFileSync(`${V}/mastu_geometry.json`, "utf8"))[cfg!];
const wall = JSON.parse(readFileSync(`${V}/mastu_wall.json`, "utf8")).wall as [number, number][];
const rings = (process.env.RINGS ?? "21,22,23,24,25,26,27").split(",");
const interp = (x: number[], y: number[], v: number) => { if (v <= x[0]) return y[0]; for (let k = 1; k < x.length; k++) if (v <= x[k]) { const w = (v - x[k - 1]) / (x[k] - x[k - 1]); return y[k - 1] + w * (y[k] - y[k - 1]); } return y[y.length - 1]; };
const dr = rings.map((r) => geo.flux_tubes_all[r].dr_sep_omp_m as number);
const edges = dr.map((d, k) => [k === 0 ? d - (dr[1] - d) / 2 : (d + dr[k - 1]) / 2, k === dr.length - 1 ? d + (d - dr[k - 1]) / 2 : (d + dr[k + 1]) / 2]);
const Psol = 1.14e6, frac = 1 / 3, lamq = Number(process.env.LAMQ ?? 5e-3), Romp = geo.Rsep_omp_solps_m as number;
const cc = Number(process.env.CC ?? 0.03), nu0 = Number(process.env.NU0 ?? 4e18);
const coupled: (CoupledTube & { s: number[]; spol: number[]; L: number; Lpol: number })[] = rings.map((r, k) => {
  const G = geo.flux_tubes_all[r];
  const s: number[] = G.s_par_m, B: number[] = G.B_tot_T, Bp: number[] = G.B_pol_T, R: number[] = G.R_m, Z: number[] = G.Z_m;
  const q0 = (Psol * frac * (B[0] / Bp[0])) / (2 * Math.PI * Romp * lamq);
  const q = q0 * Math.exp(-dr[k] / lamq);
  const leg = new Leg1D({ length: G.L_par_total_m, area: (v) => B[0] / interp(s, B, v), nCells: 120, gridPacking: 0.8, qUpstream: q, nUpstream: nu0, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3, impurity: { cooling: carbon, fraction: cc }, ...(process.env.TWOT !== "0" ? { twoTemperature: true, sheathModel: "kinetic" as const, ionHeatFraction: Number(process.env.FI ?? 0.3) } : {}) });
  leg.solveAdaptive({ dt0: 1e-8, maxSteps: 20000, cycles: 3 });
  return { leg, s, spol: G.s_pol_m, L: G.L_par_total_m, Lpol: G.L_pol_total_m, dPsi: (Romp + dr[k]) * Bp[0] * (edges[k][1] - edges[k][0]),
    path: (v: number) => ({ R: interp(s, R, v), Z: interp(s, Z, v) }), B: (v: number) => interp(s, B, v) };
});
// Matching coordinate: poloidal distance from the OMP, normalised piecewise so every ring's X-point sits at ring 0's
// poloidal fraction there (SOLPS rings share the poloidal cell index, X-point at the same index).
const geoR = rings.map((r) => geo.flux_tubes_all[r]);
const pX0 = geoR[0].s_pol_m[geoR[0].xpoint_index] / geoR[0].L_pol_total_m;
const polTab = coupled.map((t, k) => {
  const sp = geoR[k].s_pol_m as number[], tot = geoR[k].L_pol_total_m as number, pX = sp[geoR[k].xpoint_index];
  return { s: t.s, phi: sp.map((p) => (p <= pX ? (pX0 * p) / pX : pX0 + ((1 - pX0) * (p - pX)) / (tot - pX))) };
});
const Dp = Number(process.env.D ?? 0.3), chi = Number(process.env.CHI ?? 1), farEnv = process.env.FAR ?? "5";
const s2 = new Sol2D(coupled.map((t, k) => {
  const G = geoR[k], Rr = G.R_m as number[], Bpr = G.B_pol_T as number[], f = Rr.map((R, i) => (Rr[0] * Bpr[0]) / (R * Bpr[i]));
  return { leg: t.leg, depth: dr[k], width: edges[k][1] - edges[k][0], expansion: (v: number) => interp(t.s, f, v),
    position: (v: number) => interp(polTab[k].s, polTab[k].phi, v), positionInverse: (x: number) => interp(polTab[k].phi, polTab[k].s, x),
    volumeFactor: (2 * Math.PI * t.dPsi) / (t.B(0) * (edges[k][1] - edges[k][0])) };
}), { D: Dp, chiE: chi, chiI: chi, far: farEnv === "closed" ? "closed" : { decay: Number(farEnv) * 1e-3 } });
console.log(`Sol2D: D ${Dp} chi ${chi} far ${farEnv}${farEnv === "closed" ? "" : " mm"}`);
const res = Number(process.env.RES ?? 0.01);
const rs = wall.map((p) => p[0]), zs = wall.map((p) => p[1]);
const R0 = Math.min(...rs) - res, R1 = Math.max(...rs) + res, Z0 = Math.min(...zs) - res, Z1 = 0; // lower half; Z = 0 is the DN symmetry plane
const grid = new NeutralGrid2D({ R0, R1, Z0, Z1, nR: Math.round((R1 - R0) / res), nZ: Math.round((Z1 - Z0) / res), wall: polygon(rs, zs) });
const kCore = (n: number) => n * H.ionisation.at(50, n);
const inCore = (R: number, Z: number) => ((R - 0.85) / 0.55) ** 2 + (Z / 1.05) ** 2 < 1;
console.log(`MAST-U ${cfg}: ${coupled.length} tubes (dr ${dr.map((x) => (x * 1e3).toFixed(1)).join(",")} mm), c_C ${cc}, grid ${grid.nR}x${grid.nZ} (${grid.nUnknown} cells)`);
// MOL=1: D2 molecules (AMJUEL reduced model); FMOL: recycled fraction as D2; WREC: wall recombination.
const molecules = process.env.MOL === "1" ? { rates: new MolecularRates(JSON.parse(readFileSync("test/plasma/fixtures/amjuel_h2.json", "utf8"))), fraction: Number(process.env.FMOL ?? 1), wallRecombination: Number(process.env.WREC ?? 1) } : undefined;
const pts: { nu: number; front: number; frontPol: number; frontIzPol?: number; frontRadPol?: number; Tt: number; iters: number; n0Div: number; mar: number }[] = [];
let nu = nu0;
const fac = Number(process.env.FAC ?? 1.08), nu1 = Number(process.env.NU1 ?? 3e19);
const xIdx = geo.flux_tubes_all[rings[0]].xpoint_index as number;
const sX = coupled[0].s[xIdx];
while (nu <= nu1) {
  for (const t of coupled) (t.leg.p as { nUpstream: number }).nUpstream = nu;
  const cpl = new TubeNeutralCoupling(grid, coupled, { neutralTemp: 3, lambdaMax: 0.1, relax: 0.5, backgroundLoss: (R, Z) => (inCore(R, Z) ? kCore(nu) : 0), molecules });
  let it = 0, r;
  let sr = { converged: false, steps: 0 } as { converged: boolean; steps: number };
  for (; it < 30; it++) {
    cpl.sideRecycle[coupled.length - 1] = s2.farLoss();
    r = cpl.step(() => {});
    try { sr = s2.solve({ dt0: 1e-6, tol: 1e-6, maxSteps: 2000 }); } catch (e) { console.log(`  Sol2D threw: ${(e as Error).message}`); sr = { converged: false, steps: 0 }; }
    if (it >= 2 && r.change < 2e-3 && sr.converged) break;
  }
  const t0 = coupled[0], d = s2.diagnostics(0);
  const bud = s2.budget();
  const frontPol = d.frontDistance > 0 ? t0.Lpol - interp(t0.s, t0.spol, t0.L - d.frontDistance) : 0;
  const strike = t0.path(t0.L - 0.02), c = grid.cellAt(strike.R, strike.Z);
  const n0Div = c >= 0 ? r!.neutral.n[c] : NaN;
  // Alternative front definitions, as poloidal distance from the target: ionisation front = nearest-target point where the
  // ion source reaches 10% of its peak (cf. Verhaegh's downstream end of the inferred ion source); radiation front = nearest-
  // target point where total (impurity + hydrogen) emissivity reaches 50% of its peak (cf. the IRVB 50%-of-peak marker).
  const P0 = t0.leg.profile(), polOf = (sv: number) => t0.Lpol - interp(t0.s, t0.spol, sv);
  const edge = (y: ArrayLike<number>, f: number) => { let mx = 0; for (let i = 0; i < y.length; i++) mx = Math.max(mx, y[i]); for (let i = y.length - 1; i >= 0; i--) if (y[i] >= f * mx) return polOf(P0.s[i]); return 0; };
  const rad = Float64Array.from(P0.pImpurity, (x, i) => x + P0.pHydrogen[i]);
  const frontIzPol = edge(P0.sIz, 0.1), frontRadPol = edge(rad, 0.5);
  pts.push({ nu, steady: sr.converged, farParticles: bud.far.particles, farPower: bud.far.energy, front: d.frontDistance, frontPol, frontIzPol, frontRadPol, Tt: d.targetTemp, iters: it + 1, n0Div, mar: P0.sMar.reduce((a, x, i) => a + x * t0.leg.Ac[i] * t0.leg.ds[i], 0) } as (typeof pts)[number]);
  console.log(`n_u ${nu.toExponential(2)}: ${it + 1} iterations (change ${r!.change.toExponential(1)}, Sol2D ${sr.converged ? "steady" : "NOT steady"}), far loss ${(bud.far.energy / 1e3).toFixed(1)} kW/m, ring-21 T_t ${d.targetTemp.toFixed(2)} front ${d.frontDistance.toFixed(2)} m (pol ${frontPol.toFixed(3)} m, iz ${frontIzPol.toFixed(3)}, rad ${frontRadPol.toFixed(3)}, X-point at ${(t0.L - sX).toFixed(2)} m), n0 at strike ${n0Div.toExponential(2)}; balance: recycled ${r!.recycled.toExponential(2)} ionised2D ${r!.ionised2D.toExponential(2)}${r!.molecules ? ` | D2: target ${r!.molecules.fromTarget.toExponential(2)} wall ${r!.molecules.fromWall.toExponential(2)} destroyed ${r!.molecules.destroyed.toExponential(2)} pumped ${r!.molecules.pumped.toExponential(2)} ions ${r!.molecules.ionsMade.toExponential(2)}` : ""}`);
  if (d.frontDistance > 0.95 * (t0.L - sX)) break;
  nu *= fac;
}
writeFileSync(out!, JSON.stringify({ cfg, cc, sol2d: { D: Dp, chi, far: farEnv }, points: pts }));
