// Mechanistic force model against measured cutting forces: NIST/ORNL "Cutting Force Monitoring Experiment 02"
// (doi 10.18434/mds2-3121). Makino a51nx, Kistler 9257B under an Al 6061-T6 block, 12.7 mm 3-flute end mill,
// 74.96 mm stickout, down milling along +X, ap 6.35 mm, ae 3.175 or 6.35 mm, fz 0.025-0.152 mm, 2500/5000 rpm.
//
// Input: the reduced passes written by the preprocessing script (mean forces over the steady part of each
// pass, and the force averaged over one tooth period), env NIST_FORCES. Pass 12 is a byte copy of pass 11 in
// the published archive and is dropped.
//
// Three predictions, all through `mill` on a height-field stock:
//   1. blind: textbook Al7050 coefficients, nothing fitted;
//   2. calibrated: Ktc Krc Kte Kre (from mean Fx, Fy), Kac Kae (from mean Fz) and the helix angle (from the
//      shape of the tooth-period force) fitted on passes 1-6 only (2500 rpm, ae 3.175);
//   3. held out: that calibration predicting ae 6.35 (passes 13-18) and 5000 rpm (passes 7-11).
// The model is linear in the six coefficients, so each pass is run once per unit coefficient and combined.
import { it } from "vitest";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { parseNc, SMALL_VMC } from "../src/manufacturing/cnc/nc.js";
import { HeightField } from "../src/manufacturing/cnc/stock.js";
import { carbideEndmill, AL7050, type WorkMaterial } from "../src/manufacturing/cnc/tool.js";
import { mill } from "../src/manufacturing/cnc/mill.js";

interface Pass { pass_: number; rpm: number; ap: number; ae: number; fz: number; mean: number[]; std: number[]; wave: number[][]; toothPeaks: number[] }
const passes: Pass[] = (JSON.parse(readFileSync(process.env.NIST_FORCES ?? "/tmp/nist-forces.json", "utf8")) as Pass[]).filter((p) => p.pass_ !== 12);
const OUT = process.env.OUT ?? "/tmp/nist";
const D = 12.7, R = D / 2, N = 3, ROT = 120;
const KEYS = ["Ktc", "Krc", "Kac", "Kte", "Kre", "Kae"] as const;
type K = Record<(typeof KEYS)[number], number>;

interface Basis { Ff: number; Fn: number; Fa: number; f: number[]; n: number[]; a: number[] }
/** Mean force and tooth-period wave for one pass with one unit coefficient. */
function runUnit(p: Pass, helix: number, key: (typeof KEYS)[number]): Basis {
  const mat: WorkMaterial = { ...AL7050, Ktc: 0, Krc: 0, Kac: 0, Kte: 0, Kre: 0, Kae: 0, [key]: 1 };
  const tool = carbideEndmill(D, N, { helix, stickout: 74.96, fluteLength: 25.4 });
  // Material y <= 0, tool centre at R - ae: material on the right of the feed, so a clockwise spindle down-mills.
  const stock = HeightField.block([0, -15, -15], [40, 0, 0], 0.05);
  const F = p.fz * N * p.rpm;
  const nc = parseNc(`G21 G90\nS${p.rpm} M3\nG0 X-10 Y${R - p.ae} Z5\nG0 Z${-p.ap}\nG1 X30 F${F.toFixed(3)}\nG0 Z5\nM5\nM30\n`);
  const r = mill(nc, tool, mat, stock, SMALL_VMC, { rot: ROT, waves: true });
  const s = r.samples.filter((x) => x.x > 15 && x.x < 25);
  const avg = (f: (x: (typeof s)[number]) => number) => s.reduce((a, x) => a + f(x), 0) / s.length;
  const w = s[Math.floor(s.length / 2)]!.wave!;
  return { Ff: avg((x) => x.Ff), Fn: avg((x) => x.Fn), Fa: avg((x) => x.Fa), f: w.f, n: w.n, a: w.a };
}
type Bases = Record<(typeof KEYS)[number], Basis>;
const bases = (p: Pass, helix: number) => Object.fromEntries(KEYS.map((k) => [k, runUnit(p, helix, k)])) as Bases;
function predict(b: Bases, k: K) {
  const lin = (g: (x: Basis) => number) => KEYS.reduce((a, key) => a + k[key] * g(b[key]), 0);
  const wav = (g: (x: Basis) => number[]) => g(b.Ktc).map((_, i) => KEYS.reduce((a, key) => a + k[key] * g(b[key])[i]!, 0));
  return { Fx: lin((x) => x.Ff), Fy: lin((x) => x.Fn), Fz: lin((x) => x.Fa), wx: wav((x) => x.f), wy: wav((x) => x.n), wz: wav((x) => x.a) };
}

/** Least squares: minimise |A x - y|^2 by normal equations (small, well-conditioned systems). */
function lsq(A: number[][], y: number[]): number[] {
  const n = A[0]!.length, M = Array.from({ length: n }, () => new Array(n + 1).fill(0));
  for (let r = 0; r < A.length; r++) for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) M[i]![j] += A[r]![i]! * A[r]![j]!; M[i]![n] += A[r]![i]! * y[r]!; }
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r]![c]!) > Math.abs(M[p]![c]!)) p = r;
    [M[c], M[p]] = [M[p]!, M[c]!];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r]![c]! / M[c]![c]!; for (let j = c; j <= n; j++) M[r]![j] -= f * M[c]![j]!; }
  }
  return M.map((row, i) => row[n]! / row[i]!);
}

/** Resultant xy over a tooth period, measured wave circularly shifted to best match the model's. */
function align(meas: number[][], mx: number[], my: number[]) {
  const n = mx.length, mag = mx.map((x, i) => Math.hypot(x, my[i]!));
  const meX = meas.map((r) => r[0]!), meY = meas.map((r) => r[1]!), meZ = meas.map((r) => r[2]!);
  const meMag = meX.map((x, i) => Math.hypot(x, meY[i]!));
  let best = -Infinity, sh = 0;
  for (let s = 0; s < n; s++) { let c = 0; for (let i = 0; i < n; i++) c += mag[i]! * meMag[(i + s) % n]!; if (c > best) { best = c; sh = s; } }
  const rot = (a: number[]) => a.map((_, i) => a[(i + sh) % n]!);
  return { x: rot(meX), y: rot(meY), z: rot(meZ), mag: rot(meMag) };
}
const rms = (a: number[], b: number[]) => Math.sqrt(a.reduce((s, x, i) => s + (x - b[i]!) ** 2, 0) / a.length);

it("NIST mds2-3121: blind, calibrated, held out", () => {
  mkdirSync(OUT, { recursive: true });
  const calib = passes.filter((p) => p.rpm === 2500 && p.ae < 4);
  const textbook: K = { Ktc: AL7050.Ktc, Krc: AL7050.Krc, Kac: AL7050.Kac, Kte: AL7050.Kte, Kre: AL7050.Kre, Kae: AL7050.Kae };
  // Helix sweep on the calibration passes: fit K for each helix, score the tooth-period shape.
  const helices = [15, 20, 25, 30, 35, 40, 45, 50];
  let bestH = 0, bestErr = Infinity, bestK: K = textbook;
  const sweep: { helix: number; waveRms: number }[] = [];
  const cache = new Map<string, Bases>();
  const B = (p: Pass, h: number) => { const k = `${p.pass_}:${h}`; let b = cache.get(k); if (!b) { b = bases(p, h); cache.set(k, b); } return b; };
  for (const h of helices) {
    const bs = calib.map((p) => B(p, h));
    const Axy: number[][] = [], yxy: number[] = [], Az: number[][] = [], yz: number[] = [];
    calib.forEach((p, i) => {
      const b = bs[i]!;
      Axy.push([b.Ktc.Ff, b.Krc.Ff, b.Kte.Ff, b.Kre.Ff]); yxy.push(p.mean[0]!);
      Axy.push([b.Ktc.Fn, b.Krc.Fn, b.Kte.Fn, b.Kre.Fn]); yxy.push(p.mean[1]!);
      Az.push([b.Kac.Fa, b.Kae.Fa]); yz.push(p.mean[2]!);
    });
    const [Ktc, Krc, Kte, Kre] = lsq(Axy, yxy) as [number, number, number, number];
    const [Kac, Kae] = lsq(Az, yz) as [number, number];
    const k: K = { Ktc, Krc, Kac, Kte, Kre, Kae };
    let e = 0;
    calib.forEach((p, i) => { const pr = predict(bs[i]!, k); const m = align(p.wave, pr.wx, pr.wy); e += rms(pr.wx.map((x, j) => Math.hypot(x, pr.wy[j]!)), m.mag) ** 2; });
    e = Math.sqrt(e / calib.length);
    sweep.push({ helix: h, waveRms: e });
    console.log(`helix ${h}: shape rms ${e.toFixed(1)} N, K ${KEYS.map((q) => `${q} ${k[q].toFixed(1)}`).join(" ")}`);
    if (e < bestErr) { bestErr = e; bestH = h; bestK = k; }
  }
  console.log(`fitted helix ${bestH}`);
  const rows = passes.map((p) => {
    const group = p.rpm === 2500 && p.ae < 4 ? "calibration" : p.ae > 4 ? "held out: ae 6.35" : "held out: 5000 rpm";
    const blind = predict(B(p, 35), textbook), cal = predict(B(p, bestH), bestK);
    const mc = align(p.wave, cal.wx, cal.wy), mb = align(p.wave, blind.wx, blind.wy);
    const peak = (x: number[], y: number[]) => Math.max(...x.map((v, i) => Math.hypot(v, y[i]!)));
    return {
      pass: p.pass_, group, rpm: p.rpm, ae: p.ae, fz: p.fz,
      meas: { Fx: p.mean[0]!, Fy: p.mean[1]!, Fz: p.mean[2]!, peak: Math.max(...mc.mag), peakRev: p.toothPeaks },
      blind: { Fx: blind.Fx, Fy: blind.Fy, Fz: blind.Fz, peak: peak(blind.wx, blind.wy) },
      cal: { Fx: cal.Fx, Fy: cal.Fy, Fz: cal.Fz, peak: peak(cal.wx, cal.wy) },
      wave: { meas: { x: mc.x, y: mc.y, z: mc.z }, cal: { x: cal.wx, y: cal.wy, z: cal.wz }, blindMeas: { x: mb.x, y: mb.y }, blind: { x: blind.wx, y: blind.wy } },
    };
  });
  const err = (g: string, f: (r: (typeof rows)[number]) => [number, number]) => {
    const rs = rows.filter((r) => r.group.startsWith(g)).map(f);
    return 100 * Math.sqrt(rs.reduce((a, [m, p]) => a + ((p - m) / m) ** 2, 0) / rs.length);
  };
  const res = (r: (typeof rows)[number], w: "cal" | "blind") => [Math.hypot(r.meas.Fx, r.meas.Fy), Math.hypot(r[w].Fx, r[w].Fy)] as [number, number];
  const summary: Record<string, Record<string, number>> = {};
  for (const g of ["calibration", "held out: ae", "held out: 5000"]) {
    summary[g] = {
      blindMeanXY: err(g, (r) => res(r, "blind")), calMeanXY: err(g, (r) => res(r, "cal")),
      calFx: err(g, (r) => [r.meas.Fx, r.cal.Fx]), calFy: err(g, (r) => [r.meas.Fy, r.cal.Fy]), calFz: err(g, (r) => [r.meas.Fz, r.cal.Fz]),
      blindPeak: err(g, (r) => [r.meas.peak, r.blind.peak]), calPeak: err(g, (r) => [r.meas.peak, r.cal.peak]),
    };
  }
  for (const r of rows) console.log(`pass ${r.pass} ${r.group.padEnd(20)} fz ${r.fz.toFixed(3)} meas Fx ${r.meas.Fx.toFixed(0)} Fy ${r.meas.Fy.toFixed(0)} Fz ${r.meas.Fz.toFixed(0)} pk ${r.meas.peak.toFixed(0)} | cal ${r.cal.Fx.toFixed(0)} ${r.cal.Fy.toFixed(0)} ${r.cal.Fz.toFixed(0)} pk ${r.cal.peak.toFixed(0)} | blind ${r.blind.Fx.toFixed(0)} ${r.blind.Fy.toFixed(0)} ${r.blind.Fz.toFixed(0)} pk ${r.blind.peak.toFixed(0)}`);
  console.log("rms % error by group", JSON.stringify(summary, null, 1));
  writeFileSync(`${OUT}/nist.json`, JSON.stringify({ helix: bestH, K: bestK, textbook, sweep, summary, rows }));
});
