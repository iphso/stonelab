// Wear feeding back into force, against the PHM 2010 milling set (reduced by scripts/phm-means.py): static mean
// force of each cut over three cutters' lives, 6 mm 3-flute carbide ball end mill, stainless HRC52, 10400 rpm,
// 1555 mm/min, radial 0.125 mm, axial 0.2 mm, one 108 mm pass per cut, flank wear measured after each cut.
// The work material's cutting coefficients and the dynamometer's axis signs are not published; only the rise of
// the force with wear and its direction are used.
import { parseNc, SMALL_VMC } from "./nc.js";
import { HeightField } from "./stock.js";
import { ballEndmill, flankWear, AL7050, type WorkMaterial } from "./tool.js";
import { mill, axisRunout } from "./mill.js";
export { axisRunout };

export interface PhmRow { c: number; cut: number; zero: string; VB: number[]; F: number[]; rms: number[] }
export interface PhmData { rpm: number; feed: number; ae: number; ap: number; D: number; flutes: number; rows: PhmRow[] }

/** Minutes in cut per pass (108 mm at the programmed feed). */
export const phmMinutesPerCut = (d: Pick<PhmData, "feed">) => 108 / d.feed;
/** Stretches where the published wear is one value repeated (not measured): excluded wherever VB is used. */
export const PHM_FROZEN: Record<number, [number, number]> = { 1: [78, 100], 4: [159, 197] };
const frozen = (r: PhmRow) => { const f = PHM_FROZEN[r.c]; return !!f && r.cut >= f[0] && r.cut <= f[1]; };
const meanVB = (r: PhmRow) => (r.VB[0]! + r.VB[1]! + r.VB[2]!) / 3;

/** Least squares X b = y, several right-hand sides (columns of Y). */
function lsq(X: number[][], Y: number[][]): number[][] {
  const k = X[0]!.length, m = Y[0]!.length;
  const A = Array.from({ length: k }, () => new Array<number>(k + m).fill(0));
  for (let r = 0; r < X.length; r++) for (let i = 0; i < k; i++) {
    for (let j = 0; j < k; j++) A[i]![j]! += X[r]![i]! * X[r]![j]!;
    for (let j = 0; j < m; j++) A[i]![k + j]! += X[r]![i]! * Y[r]![j]!;
  }
  for (let i = 0; i < k; i++) {
    let p = i; for (let r = i + 1; r < k; r++) if (Math.abs(A[r]![i]!) > Math.abs(A[p]![i]!)) p = r;
    [A[i], A[p]] = [A[p]!, A[i]!];
    for (let r = 0; r < k; r++) if (r !== i) { const f = A[r]![i]! / A[i]![i]!; for (let j = i; j < k + m; j++) A[r]![j]! -= f * A[i]![j]!; }
  }
  return A.map((row, i) => row.slice(k).map((v) => v / row[i]!));
}

/** Mean force on the tool (along feed, along n = left of feed, axial Fa as in mill.ts) of one steady PHM pass with
 *  the previous pass on side `side` (+1: left of the feed). */
export function phmPass(mat: WorkMaterial, side: 1 | -1, h = 0.005, o: { initialWear?: number; runout?: number[] } = {}) {
  const tool = ballEndmill(6, 3, { helix: 30, fluteLength: 12, stickout: 30 });
  const stock = HeightField.block([0, -3.5, -1], [10, 3.5, 0], h);
  const nc = parseNc(`G21 G90\nS10400 M3\nG0 X-4 Y${side * 0.125} Z1\nG1 Z-0.2 F500\nG1 X14 F1555\nG0 Z1\nG0 X-4 Y0\nG1 Z-0.2 F500\nG1 X14 F1555\nG0 Z1\nM5\nM30\n`);
  const r = mill(nc, tool, mat, stock, SMALL_VMC, { ds: 0.02, dz: 0.005, initialWear: o.initialWear, runout: o.runout, waves: true });
  const s = r.samples.filter((x) => Math.abs(x.y) < 1e-6 && x.x > 5 && x.x < 6);
  const m = (g: (x: (typeof s)[number]) => number) => s.reduce((a, x) => a + g(x), 0) / s.length;
  // Spindle-order lines m = 1..9 (with runout; else tooth orders 3, 6, 9 only) of the force on the tool along f, n, a,
  // averaged over the samples: [re, im] with the convention X_m = (2/n) sum x_i exp(-2 pi i m i/n) over a revolution.
  const per = o.runout ? 1 : 3;
  const lines = (["f", "n", "a"] as const).map((k) => Array.from({ length: 9 }, (_, mi) => {
    const mm = mi + 1; if (mm % per) return [0, 0];
    let re = 0, im = 0;
    for (const x of s) { const w = x.wave![k], L = w.length; for (let i = 0; i < L; i++) { const t = (2 * Math.PI * (mm / per) * i) / L; re += (2 / L) * w[i]! * Math.cos(t); im -= (2 / L) * w[i]! * Math.sin(t); } }
    return [re / s.length, im / s.length];
  }));
  return { f: m((x) => x.Ff), n: m((x) => x.Fn), a: m((x) => x.Fa), power: m((x) => x.power), lines };
}

export function analysePhm(data: PhmData, o: { h?: number; cutMax?: number; sides?: (1 | -1)[] } = {}) {
  const tc = phmMinutesPerCut(data), cutMax = o.cutMax ?? 260;
  // Life to VB 0.3 under the shared flank-wear curve, pooled over the three cutters (frozen stretches out).
  const vbRows = data.rows.filter((r) => !frozen(r));
  const err = (T: number) => Math.sqrt(vbRows.reduce((a, r) => a + (flankWear((r.cut * tc) / T) - meanVB(r)) ** 2, 0) / vbRows.length);
  let life = 5, best = Infinity;
  for (let T = 5; T <= 200; T += 0.05) { const e = err(T); if (e < best) { best = e; life = T; } }
  const lifePer = [1, 4, 6].map((c) => {
    const R = vbRows.filter((r) => r.c === c); let L = 5, b = Infinity;
    for (let T = 5; T <= 200; T += 0.05) { const e = Math.sqrt(R.reduce((a, r) => a + (flankWear((r.cut * tc) / T) - meanVB(r)) ** 2, 0) / R.length); if (e < b) { b = e; L = T; } }
    return { c, life: L, rms: b };
  });
  const D = (r: PhmRow) => (r.cut * tc) / life;

  // Force against a wear state, F = a + b x per axis; fit on two cutters, predict the third (cuts <= cutMax, before
  // the late plateau). Error as rms / rms force, per axis.
  const states: Record<string, (r: PhmRow) => number> = {
    "life fraction D": D,
    "model VB = flankWear(D)": (r) => flankWear(D(r)),
    "measured VB": meanVB,
  };
  const heldOut: Record<string, { c: number; rel: number[] }[]> = {};
  for (const [name, x] of Object.entries(states)) {
    heldOut[name] = [1, 4, 6].map((c) => {
      const ok = (r: PhmRow) => r.cut <= cutMax && !(name === "measured VB" && frozen(r));
      const tr = data.rows.filter((r) => r.c !== c && ok(r)), te = data.rows.filter((r) => r.c === c && ok(r));
      const b = lsq(tr.map((r) => [1, x(r)]), tr.map((r) => r.F));
      const rel = [0, 1, 2].map((j) => Math.sqrt(te.reduce((a, r) => a + (b[0]![j]! + b[1]![j]! * x(r) - r.F[j]!) ** 2, 0) / te.reduce((a, r) => a + r.F[j]! ** 2, 0)));
      return { c, rel };
    });
  }
  // Force rise per unit D (all cutters, cuts <= cutMax), N, dynamometer axes.
  const pool = data.rows.filter((r) => r.cut <= cutMax);
  const fit = lsq(pool.map((r) => [1, D(r)]), pool.map((r) => r.F));
  const rise = fit[1]!, fresh = fit[0]!;

  // Direction: the model's mean force per unit rise of Kte and of Kre (both previous-pass sides), as force on the
  // work, under every assignment of (feed, n, axial) to the dynamometer's axes and signs. Two non-negative
  // amplitudes against three measured components: one degree of freedom tests the direction.
  const zero = { ...AL7050, Ktc: 0, Krc: 0, Kac: 0, Kte: 0, Kre: 0, Kae: 0, wearEdge: undefined };
  const dirs: { side: 1 | -1; Kte: number; Kre: number; rel: number; map: string }[] = [];
  for (const side of o.sides ?? ([1, -1] as const)) {
    const bt = phmPass({ ...zero, Kte: 1 }, side, o.h), br = phmPass({ ...zero, Kre: 1 }, side, o.h);
    let bestD: (typeof dirs)[number] | null = null;
    for (const swap of [false, true]) for (let sgn = 0; sgn < 8; sgn++) {
      const sx = sgn & 1 ? -1 : 1, sy = sgn & 2 ? -1 : 1, sz = sgn & 4 ? -1 : 1;
      const T = (b: { f: number; n: number; a: number }) => [-sx * (swap ? b.n : b.f), -sy * (swap ? b.f : b.n), -sz * b.a];
      const A = [T(bt), T(br)];
      const X = [0, 1, 2].map((j) => [A[0]![j]!, A[1]![j]!]);
      const [[kt], [kr]] = lsq(X, rise.map((v) => [v])) as [[number], [number]];
      if (!(kt >= 0 && kr >= 0)) continue;
      const res = Math.sqrt([0, 1, 2].reduce((a, j) => a + (kt * X[j]![0]! + kr * X[j]![1]! - rise[j]!) ** 2, 0) / rise.reduce((a, v) => a + v * v, 0));
      if (!bestD || res < bestD.rel) bestD = { side, Kte: kt, Kre: kr, rel: res, map: `${swap ? "x=n y=f" : "x=f y=n"} signs ${sx},${sy},${sz}` };
    }
    if (bestD) dirs.push(bestD);
  }
  dirs.sort((a, b) => a.rel - b.rel);
  return { minutesPerCut: tc, life, lifeRms: best, lifePer, heldOut, rise, fresh, direction: dirs, cutMax };
}
