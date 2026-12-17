// TCV-X21 validation of Leg1D on traced flux tubes (shot 65402, t = 1.0 s, LSN L-mode).
//   npx tsx scripts/exhaust/tcv-x21.ts <forward|reversed> <out.json>
// For each tube (depth r at the outboard midplane), the upstream density is taken from the
// midplane reciprocating probe (FHRP), and the parallel heat flux is adjusted until Leg1D's
// upstream temperature matches the FHRP T_e: the usual "given upstream, predict the target"
// test of a 1-D/two-point model. Target T_e, n_e, j_sat and q_par are then compared with the
// outer-target Langmuir probes and IR camera. No drifts, no cross-field transport, no carbon
// radiation (Z_eff = 1.5 enters only through the conductivity), T_i = T_e.
import { readFileSync, writeFileSync } from "node:fs";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D, buildSolTubes, machinePath } from "../../src/edge";
import { Equilibrium, parseGeqdsk } from "../../src/magnetics";
import { goldstonKappaZ } from "../../src/plasma/formulary";

const [field = "forward", outPath = "tcv-x21.json"] = process.argv.slice(2);
// The TCV-X21 dataset: TCVX21_DATA, else $STONELAB_DATA/tcvx21 (scripts/fetch-data.sh).
const W = process.env.TCVX21_DATA ?? machinePath("$STONELAB_DATA/tcvx21");
const data = JSON.parse(readFileSync(`${W}/tcvx21_profiles.json`, "utf8"))[field];
const g = parseGeqdsk(readFileSync(`${W}/65402_t1.eqdsk`, "utf8"));
const poly = JSON.parse(readFileSync(`${W}/divertor_polygon.json`, "utf8"));
g.rlim = Float64Array.from(poly.r_points);
g.zlim = Float64Array.from(poly.z_points);
const eq = Equilibrium.fromGeqdsk(g);
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));

// Smooth upstream profiles: least-squares fit of ln(y) linear in r (an exponential decay), over
// finite points with r > 0 (the probe's separatrix-crossing points are the least reliable).
function expFit(o: { r_cm: number[]; value: number[] }) {
  let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  o.r_cm.forEach((r, i) => {
    const y = o.value[i];
    if (!(r > 0 && y > 0 && Number.isFinite(y))) return;
    n++; sx += r; sy += Math.log(y); sxx += r * r; sxy += r * Math.log(y);
  });
  const b = (n * sxy - sx * sy) / (n * sxx - sx * sx), a = (sy - b * sx) / n;
  return { at: (rcm: number) => Math.exp(a + b * rcm), lambdaCm: -1 / b };
}
// UPS=raw: log-linear interpolation of the raw probe points instead of the exponential fit.
function rawInterp(o: { r_cm: number[]; value: (number | null)[] }) {
  const pts = o.r_cm.map((r, i) => [r, o.value[i]] as [number, number | null]).filter((p): p is [number, number] => p[1] !== null && p[1] > 0).sort((a, b) => a[0] - b[0]);
  return { at: (x: number) => {
    if (x <= pts[0][0]) return pts[0][1];
    for (let k = 1; k < pts.length; k++) if (x <= pts[k][0]) { const w = (x - pts[k - 1][0]) / (pts[k][0] - pts[k - 1][0]); return Math.exp((1 - w) * Math.log(pts[k - 1][1]) + w * Math.log(pts[k][1])); }
    return pts[pts.length - 1][1];
  }, lambdaCm: NaN };
}
const ups = process.env.UPS ?? "fit", mode = process.env.MODE ?? "temp";
const nFit = ups === "raw" ? rawInterp(data.FHRP.density) : expFit(data.FHRP.density);
const TFit = ups === "raw" ? rawInterp(data.FHRP.electron_temp) : expFit(data.FHRP.electron_temp);
const irQ = rawInterp(data["LFS-IR"].q_parallel);
console.log(`${field}: FHRP fits lambda_n = ${nFit.lambdaCm.toFixed(2)} cm, lambda_T = ${TFit.lambdaCm.toFixed(2)} cm; n(0) = ${nFit.at(0).toExponential(2)}, T(0) = ${TFit.at(0).toFixed(1)} eV`);

const depthsCm = [0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0];
const tubes = buildSolTubes(eq, depthsCm.map((x) => x / 100), 1);
const kappaZ = goldstonKappaZ(1.5);
const out: unknown[] = [];
for (const t of tubes) {
  const rcm = t.depth * 100, nu = nFit.at(rcm), Tu = TFit.at(rcm);
  // two-point-model first guess for q
  let q = (2 / 7) * (2390 / kappaZ) * Tu ** 3.5 / t.length;
  const leg = new Leg1D({ length: t.length, area: t.area, nCells: 120, gridPacking: 0.6, qUpstream: q, nUpstream: nu, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3, kappaZ, ...(process.env.ESCAPE_W ? { neutralEscape: { width: () => Number(process.env.ESCAPE_W) } } : {}), ...(process.env.TWOT !== "0" ? { twoTemperature: true, sheathModel: "kinetic" as const, ionHeatFraction: Number(process.env.FI ?? 0.3) } : {}) });
  let first = true, prev: { lq: number; lT: number } | null = null, ok = false;
  for (let it = 0; it < 12; it++) {
    leg.p.qUpstream = q;
    const r = leg.solveAdaptive({ dt0: first ? 1e-9 : 1e-6, maxSteps: 20000, cycles: 3 });
    first = false;
    // MODE=temp: match upstream T_e (FHRP). MODE=power: match the target q_par (IR camera).
    const dg = leg.diagnostics();
    const T0 = mode === "power" ? dg.targetHeatFlux : dg.upstreamTemp;
    const goal = mode === "power" ? irQ.at(rcm) : Tu;
    const lq = Math.log(q), lT = Math.log(T0);
    if (!r.converged) { console.log(`  r=${rcm}cm it ${it}: solve not converged`); }
    if (Math.abs(T0 / goal - 1) < 0.005 && r.converged) { ok = true; break; }
    // secant in log-log space (slope ~ 2/7 when conduction-limited, ~ 2/3 when sheath-limited)
    let slope = prev ? (lT - prev.lT) / (lq - prev.lq) : mode === "power" ? 1 : 2 / 7;
    if (!Number.isFinite(slope) || slope < 0.1) slope = 0.1;
    prev = { lq, lT };
    q = Math.exp(lq + Math.max(-1.5, Math.min(1.5, (Math.log(goal) - lT) / slope)));
  }
  const d = leg.diagnostics();
  const jsat = 1.602e-19 * d.targetFlux; // parallel ion flux at the target face times e (Bohm)
  const row = { rcm, L: t.length, nu, Tu, matched: ok, qUp: q, Tit: d.targetIonTemp, Tiu: d.upstreamIonTemp, Tt: d.targetTemp, nt: d.targetDensity, jsat, qt: d.targetHeatFlux, fmom: d.momentumLossFraction, fpow: d.powerLossFraction, Tu_model: d.upstreamTemp };
  console.log(`  r=${rcm.toFixed(1)}cm L=${t.length.toFixed(1)}m nu=${nu.toExponential(2)} Tu=${Tu.toFixed(1)} ${ok ? "" : "(T_u NOT matched) "}q_u=${(q / 1e6).toFixed(2)}MW/m2 -> Tt=${d.targetTemp.toFixed(1)} nt=${d.targetDensity.toExponential(2)} jsat=${(jsat / 1e3).toFixed(1)}kA/m2 qt=${(d.targetHeatFlux / 1e6).toFixed(2)}MW/m2`);
  out.push(row);
}
writeFileSync(outPath, JSON.stringify({ field, ups, mode, depthsCm, fits: { lambdaN: nFit.lambdaCm, lambdaT: TFit.lambdaCm }, rows: out, data }));
