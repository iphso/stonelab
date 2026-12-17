// Validation row "onset-aug-jet", case A: AUG #39520 (Body, Kallenbach, Eich 2025 s7.4).
// Find the nitrogen fraction (Ar fixed at the measured 1:20 ratio) at which the outer target reaches
// T_e = 2 eV (the experiment's detachment state), with inputs matched to the extended-Lengyel run.
//   npx tsx scripts/exhaust/aug-39520.ts [nu=3.3e19] [escapeWidth m or 0]
import { readFileSync } from "node:fs";
import { HydrogenRates, RateTable } from "../../src/atomic";
import { Leg1D, balanceProblems } from "../../src/edge";
import { goldstonKappaZ } from "../../src/plasma";
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const ar = JSON.parse(readFileSync("test/plasma/fixtures/radas_ar_ne.json", "utf8")).argon;
const nfit = JSON.parse(readFileSync(`test/plasma/fixtures/${process.env.NLZ ?? "nitrogen_mavrin_5e16"}.json`, "utf8"));
const lzN = (T: number) => { const t: number[] = nfit.Te, z: number[] = nfit.Lz; if (T <= t[0]) return z[0]; for (let i = 1; i < t.length; i++) if (T <= t[i]) { const w = Math.log(T / t[i - 1]) / Math.log(t[i] / t[i - 1]); return Math.exp((1 - w) * Math.log(z[i - 1]) + w * Math.log(z[i])); } return z[z.length - 1]; };
const ratioAr = 0.1 / 2.0; // measured c_Ar / c_N
// Effective cooling per unit c_N: L_N(T) + (c_Ar/c_N) L_Ar(T, n)
const eff = new RateTable(ar.Te, ar.ne, (ar.Te as number[]).map((T, i) => (ar.ne as number[]).map((_, j) => lzN(T) + ratioAr * ar.equilibrium_Lz[i][j])));
const nu = Number(process.argv[2] ?? 3.3e19), w = Number(process.argv[3] ?? 0);
// Inputs exactly as Body et al. s7.1 eq. 48 + s7.4: q_par,u = P_div,outer (1 - 1/e) (B_tor/B_pol)_u /
// (2 pi (R + a) lambda_q,u), P_div,outer = 3.66 MW, B_tor/B_pol = 5.15, R + a = 2.15 m, lambda_q,u =
// 2.4 mm (their model's value), L_par = 20 m, divertor broadening lambda_INT/lambda_q = 3 over the last
// L_div = 5 m (a smooth area step). Zeff from the measured mix.
const Pdiv = 3.66e6, lamq = 2.4e-3, Romp = 2.15;
const q = (Pdiv * (1 - 1 / Math.E) * 5.15) / (2 * Math.PI * Romp * lamq);
const L = 20, Ldiv = 5, b = 3;
const area = (s: number) => 1 + ((b - 1) * (1 + Math.tanh((s - (L - Ldiv)) / 0.25))) / 2;
// As in extended-lengyel's AUG_39520_t5s chain: kappa_e0 = 2390 with no Zeff correction, sheath gamma 8.
const match = process.env.MATCH !== "0";
const zeff = 1 + 0.02 * 7 * 6 + 0.001 * 18 * 17;
const leg = new Leg1D({ length: L, area, nCells: 160, gridPacking: 0.9, qUpstream: q, nUpstream: nu, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: match ? 8 : 7, neutralTemp: 3, kappaZ: match ? 1 : goldstonKappaZ(zeff),
  impurity: { cooling: eff, fraction: 0 }, ...(w > 0 ? { neutralEscape: { width: () => w } } : {}),
  // TWOT=1: separate ion energy equation + kinetic sheath (T_i != T_e; Moulton 2021 finds T_e = T_i alone ~1.5x in c_z).
  ...(process.env.TWOT !== "0" ? { twoTemperature: true, sheathModel: "kinetic" as const, ionHeatFraction: Number(process.env.FI ?? 0.3) } : {}) });
console.log(`[Lz N: ${nfit.source.slice(0, 40)}...; gamma ${match ? 8 : 7}; kappaZ ${match ? 1 : 'goldston'}] AUG #39520: q_par,u = ${(q / 1e9).toFixed(3)} GW/m2, n_u = ${nu.toExponential(2)}, Zeff ~ ${zeff.toFixed(2)}, escape ${w || "none"}`);
// ramp c_N until the target is at ~5 eV, then hold T_t = 2 eV with c_N as the unknown
let cz = 0;
for (; cz < 0.2; cz += 0.0025) {
  leg.p.impurity!.fraction = cz;
  const r = leg.solveAdaptive({ dt0: cz ? 1e-6 : 1e-8, maxSteps: 15000, cycles: 3 });
  const d = leg.diagnostics();
  console.log(`  ramp c_N=${(cz * 100).toFixed(2)}% conv=${r.converged} Tt=${d.targetTemp.toFixed(2)} Tu=${d.upstreamTemp.toFixed(1)}`);
  if (d.targetTemp < 6) break;
}
const r = leg.solveAtFront(0, { frontTemp: 2, dt0: 1e-6 });
const d = leg.diagnostics();
console.log(`RESULT c_N = ${(r.cz * 100).toFixed(2)} % (c_Ar = ${(r.cz * ratioAr * 100).toFixed(3)} %) converged=${r.converged} Tt=${d.targetTemp.toFixed(2)} Tu=${d.upstreamTemp.toFixed(1)} fmom=${d.momentumLossFraction.toFixed(2)} fpow=${d.powerLossFraction.toFixed(2)} ${balanceProblems(d).join(";")}`);
console.log("compare: measured c_N 2 +- 0.5 %, T_e,u ~100 eV, f_mom 0.58; extended Lengyel 3.7 % (repo notebook 8; paper 3.8 %), T_e,u 102.7 eV");
