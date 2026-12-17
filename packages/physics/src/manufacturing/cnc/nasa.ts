// Tool wear against the NASA Ames milling set (Agogino & Goebel; reduced by scripts/nasa-mill-prep.py).
// Each condition is simulated as one full-immersion pass of a 70 mm, 6-flute flat cutter (toolpath and insert lead
// angle are not documented), and life to VB = 0.3 mm is compared with the model's mean edge load.
import { parseNc, SMALL_VMC } from "./nc.js";
import { HeightField } from "./stock.js";
import { carbideEndmill, flankWear, FLANK_WEAR, NASA_IRON, NASA_STEEL, NASA_LIFE, type WorkMaterial } from "./tool.js";
import { mill } from "./mill.js";

export interface NasaRun { case: number; run: number; t: number; VB: number | null; DOC: number; feed: number; material: number; net: number | null; sat: boolean }
export interface NasaData { rpm: number; runs: NasaRun[] }

// The readme gives 200 m/min at 826 rpm, i.e. a 77 mm cutting diameter (the cutter is called a 70 mm face mill;
// the inserts reach past the body). 77 mm keeps the stated cutting speed, which the Taylor speed term needs.
const FLUTES = 6, D = (200 * 1000) / (Math.PI * 826);
const matName = (m: number) => (m === 1 ? "iron" : "steel");

/** Time (min) at which measured VB first reaches `lim`, linear between measurements. */
export function lifeTo(pts: [number, number][], lim = 0.3): number | null {
  const p = [...pts].sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < p.length; i++) if (p[i - 1]![1] < lim && p[i]![1] >= lim) return p[i - 1]![0] + ((lim - p[i - 1]![1]) * (p[i]![0] - p[i - 1]![0])) / (p[i]![1] - p[i - 1]![1]);
  return null;
}

/** Least squares X b = y (normal equations; small, well-posed systems only). */
function lsq(X: number[][], y: number[]): number[] {
  const k = X[0]!.length, A = Array.from({ length: k }, () => new Array<number>(k + 1).fill(0));
  for (let r = 0; r < X.length; r++) for (let i = 0; i < k; i++) { for (let j = 0; j < k; j++) A[i]![j]! += X[r]![i]! * X[r]![j]!; A[i]![k]! += X[r]![i]! * y[r]!; }
  for (let i = 0; i < k; i++) {
    let p = i; for (let r = i + 1; r < k; r++) if (Math.abs(A[r]![i]!) > Math.abs(A[p]![i]!)) p = r;
    [A[i], A[p]] = [A[p]!, A[i]!];
    for (let r = 0; r < k; r++) if (r !== i) { const f = A[r]![i]! / A[i]![i]!; for (let j = i; j <= k; j++) A[r]![j]! -= f * A[i]![j]!; }
  }
  return A.map((row, i) => row[k]! / row[i]!);
}

/** Mean edge load (N) and spindle power (W) of one steady full-immersion pass in the model. */
export function nasaPass(mat: WorkMaterial, ap: number, feedPerRev: number, rpm = 826, h = 0.5) {
  const text = `G21 G90 G17\nS${rpm} M3\nG0 X-50 Y0 Z5\nG0 Z${-ap}\nG1 X200 F${(feedPerRev * rpm).toFixed(1)}\nG0 Z5\nM5\n`;
  const stock = HeightField.block([0, -89, -20], [200, 89, 0], h);
  const tool = carbideEndmill(D, FLUTES, { helix: 0, fluteLength: 10, stickout: 60 });
  const r = mill(parseNc(text), tool, mat, stock, SMALL_VMC);
  const s = r.samples.filter((x) => x.x > 60 && x.x < 140);
  const Fe = s.reduce((a, x) => a + (x.torque * 1000) / (D / 2) / FLUTES, 0) / s.length;
  const power = s.reduce((a, x) => a + x.power, 0) / s.length;
  return { Fe, power, lifeUsedPerMin: r.lifeUsed / (r.cuttingTime / 60) };
}

export function analyseNasa(data: NasaData, Fref = 100) {
  const byCase = new Map<number, NasaRun[]>();
  for (const r of data.runs) { const a = byCase.get(r.case) ?? []; a.push(r); byCase.set(r.case, a); }
  const condKey = (r: NasaRun) => `${matName(r.material)} ${r.DOC} ${r.feed}`;

  // Fresh-tool current: intercept of net current against VB per case (unclipped runs), mean over replicates.
  const intercept = new Map<string, number[]>();
  const wearSlope: { material: string; ap: number; slope: number }[] = [];
  for (const [, R] of byCase) {
    const P = R.filter((r) => r.VB !== null && r.net !== null && !r.sat);
    if (P.length < 3) continue;
    const b = lsq(P.map((r) => [1, r.VB!]), P.map((r) => r.net!));
    const k = condKey(R[0]!); intercept.set(k, [...(intercept.get(k) ?? []), b[0]!]);
    wearSlope.push({ material: matName(R[0]!.material), ap: R[0]!.DOC, slope: b[1]! });
  }
  const current = new Map([...intercept].map(([k, v]) => [k, v.reduce((a, b) => a + b, 0) / v.length]));
  const currentFit = ["iron", "steel"].map((m) => {
    const pts = [...current].filter(([k]) => k.startsWith(m)).map(([k, I]) => { const [, ap, f] = k.split(" ").map(Number); return { x: (2 * (f! / FLUTES)) / Math.PI, y: I / ap! }; });
    const [c, s] = lsq(pts.map((p) => [1, p.x]), pts.map((p) => p.y));
    const rms = Math.sqrt(pts.reduce((a, p) => a + ((c! + s! * p.x) / p.y - 1) ** 2, 0) / pts.length);
    return { material: m, s: s!, kappa: c! / s!, rms };
  });
  const ktcRatio = currentFit[0]!.s / currentFit[1]!.s;
  const wearPower = ["iron", "steel"].flatMap((m) => [0.75, 1.5].map((ap) => {
    const v = wearSlope.filter((w) => w.material === m && w.ap === ap).map((w) => w.slope);
    return { material: m, ap, slope: v.reduce((a, b) => a + b, 0) / Math.max(1, v.length), n: v.length };
  })).filter((w) => w.n);

  // Model load per condition.
  const conds = new Map<string, { material: string; ap: number; feed: number; Fe: number; power: number; current: number | null; lives: number[] }>();
  for (const [, R] of byCase) {
    const k = condKey(R[0]!);
    if (conds.has(k)) continue;
    const r0 = R[0]!, p = nasaPass(r0.material === 1 ? NASA_IRON : NASA_STEEL, r0.DOC, r0.feed, data.rpm);
    conds.set(k, { material: matName(r0.material), ap: r0.DOC, feed: r0.feed, Fe: p.Fe, power: p.power, current: current.get(k) ?? null, lives: [] });
  }
  const cases: { case: number; key: string; material: string; ap: number; feed: number; life: number; Fe: number; pts: [number, number][]; pred: Record<string, number> }[] = [];
  for (const [c, R] of [...byCase].sort((a, b) => a[0] - b[0])) {
    const pts = R.filter((r) => r.VB !== null).map((r) => [r.t, r.VB!] as [number, number]);
    const L = lifeTo(pts);
    if (L === null) continue;
    const k = condKey(R[0]!), cd = conds.get(k)!;
    cd.lives.push(L);
    cases.push({ case: c, key: k, material: cd.material, ap: cd.ap, feed: cd.feed, life: L, Fe: cd.Fe, pts, pred: {} });
  }

  // Wear feeding back into force: net current against life fraction D = t / life per case (unclipped runs), in
  // newtons through the condition's fresh model load per volt of fresh current, then per unit Kte through the
  // model's load at Kte = 1 (rubbing on the engaged edge).
  const unitKte = new Map<number, number>();
  const wearEdge: { material: string; ap: number; feed: number; case: number; Kte: number }[] = [];
  for (const c of cases) {
    const R = byCase.get(c.case)!.filter((r) => r.net !== null && !r.sat);
    const cd = conds.get(c.key)!;
    if (R.length < 3 || cd.current === null) continue;
    const [, slope] = lsq(R.map((r) => [1, r.t / c.life]), R.map((r) => r.net!));
    if (!unitKte.has(c.ap)) unitKte.set(c.ap, nasaPass({ ...NASA_STEEL, Ktc: 0, Krc: 0, Kac: 0, Kte: 1, Kre: 0, Kae: 0 }, c.ap, 0.25, data.rpm).Fe);
    wearEdge.push({ material: c.material, ap: c.ap, feed: c.feed, case: c.case, Kte: (slope! * cd.Fe) / cd.current / unitKte.get(c.ap)! });
  }
  const wearEdgeFit = ["iron", "steel"].flatMap((m) => [0.75, 1.5].map((ap) => {
    const v = wearEdge.filter((w) => w.material === m && w.ap === ap).map((w) => w.Kte);
    return { material: m, ap, Kte: v.reduce((a, b) => a + b, 0) / Math.max(1, v.length), n: v.length };
  })).filter((w) => w.n);
  const wearEdgeMaterial = Object.fromEntries(["iron", "steel"].map((m) => { const v = wearEdge.filter((w) => w.material === m).map((w) => w.Kte); return [m, v.reduce((a, b) => a + b, 0) / v.length]; })) as { iron: number; steel: number };

  // Candidate laws, log life = X b. old: the previous per-height Taylor law at fixed speed, life ~ fz^-(a/n) with
  // the EST a/n = 1.2 and depth not entering; constant per material fitted.
  type Law = { params: number; row: (c: (typeof cases)[number]) => number[]; offset?: (c: (typeof cases)[number]) => number };
  const mat = (c: (typeof cases)[number]) => [c.material === "iron" ? 1 : 0, c.material === "steel" ? 1 : 0];
  const laws: Record<string, Law> = {
    load: { params: 3, row: (c) => [...mat(c), -Math.log(c.Fe / Fref)] },
    "load, m=1": { params: 2, row: mat, offset: (c) => -Math.log(c.Fe / Fref) },
    old: { params: 2, row: mat, offset: (c) => -1.2 * Math.log(c.feed / FLUTES) },
    regression: { params: 4, row: (c) => [...mat(c), Math.log(c.feed), Math.log(c.ap)] },
  };
  const fitLaw = (L: Law, train: typeof cases) => lsq(train.map(L.row), train.map((c) => Math.log(c.life) - (L.offset?.(c) ?? 0)));
  const predict = (L: Law, b: number[], c: (typeof cases)[number]) => Math.exp(L.row(c).reduce((a, x, i) => a + x * b[i]!, 0) + (L.offset?.(c) ?? 0));
  const loco: Record<string, { rms: number; params: number }> = {};
  for (const [name, L] of Object.entries(laws)) {
    let se = 0;
    for (const c of cases) {
      const b = fitLaw(L, cases.filter((x) => x.key !== c.key));
      c.pred[name] = predict(L, b, c);
      se += Math.log(c.pred[name]! / c.life) ** 2;
    }
    loco[name] = { rms: Math.sqrt(se / cases.length), params: L.params };
  }
  const bAll = fitLaw(laws.load!, cases);
  const b1 = fitLaw(laws["load, m=1"]!, cases);
  const fit = { m: bAll[2]!, Tref: { iron: Math.exp(bAll[0]!), steel: Math.exp(bAll[1]!) }, m1: { iron: Math.exp(b1[0]!), steel: Math.exp(b1[1]!) } };

  // Replicate floor: each run's log life about its pair's mean.
  let rse = 0, pairs = 0;
  for (const cd of conds.values()) if (cd.lives.length === 2) { const d = Math.log(cd.lives[0]! / cd.lives[1]!) / 2; rse += 2 * d * d; pairs++; }
  const replicateRms = Math.sqrt(rse / (2 * pairs));

  // VB in mm from the held-out life (m = 1 law, as in tool.ts) and the shared curve.
  let vse = 0, vn = 0, vse3 = 0, vn3 = 0;
  const vbPts: { case: number; t: number; VB: number; pred: number }[] = [];
  for (const c of cases) for (const [t, VB] of c.pts) {
    const p = flankWear(t / c.pred["load, m=1"]!);
    vbPts.push({ case: c.case, t, VB, pred: p });
    vse += (p - VB) ** 2; vn++;
    if (VB <= 0.3) { vse3 += (p - VB) ** 2; vn3++; }
  }
  return {
    Fref, curve: FLANK_WEAR, constants: NASA_LIFE, currentFit, ktcRatio, wearPower, wearEdge, wearEdgeFit, wearEdgeMaterial, conditions: [...conds.values()], cases, fit, loco, replicateRms, pairs,
    vb: { rms: Math.sqrt(vse / vn), n: vn, rmsTo03: Math.sqrt(vse3 / vn3), points: vbPts },
  };
}
