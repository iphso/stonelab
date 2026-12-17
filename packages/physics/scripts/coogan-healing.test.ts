// Calibrates and scores the weld landing model (src/manufacturing/fdm/weld.ts) on Coogan & Kazmer's HIPS interlayer
// strengths. Inputs from validation/fdm/coogan_healing.py (EXPORT=...): measured melt, bed, air, bond width, and the
// previous layer's temperature at landing from that script's 2D wall model at an assumed box perimeter.
// Same protocol as coogan_healing.py: s_inf and tRef from conditions 1 and 12; 2-11, 13, 14 held out; 15, 16 seen.
// IN=<json> [OUT=<json>] npx vitest run scripts/coogan-healing.test.ts
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { HIPS_HEAL, landing, healed } from "../src/manufacturing/fdm/weld";

interface Row { cond: number; T: number; h: number; w: number; v: number; s: number; bw: number; Tm: number; Tb: number; Ti: number; tl: number; Tsub: number }
it("coogan", () => {
  const rows: Row[] = JSON.parse(readFileSync(process.env.IN!, "utf8")), by = new Map(rows.map((r) => [r.cond, r]));
  const hconv = Number(process.env.HCONV ?? 10), side = process.env.SIDE !== "0";
  const J = new Map(rows.map((r) => [r.cond, landing(HIPS_HEAL, { Tm: r.Tm, Tsub: r.Tsub, Tinf: r.Ti, h: r.h * 1e-3, hconv, side: side ? r.w * 1e-3 : 0 })]));
  const D = (r: Row, tRef: number) => healed({ ...HIPS_HEAL, tRef }, J.get(r.cond)!.J);
  const c1 = by.get(1)!, c12 = by.get(12)!, want = c12.s / c1.s;
  const ratio = (tr: number) => (c12.bw / c12.w * D(c12, tr)) / (c1.bw / c1.w * D(c1, tr));
  let lo = -8, hi = 6;
  for (let i = 0; i < 200; i++) { const m = (lo + hi) / 2; if (ratio(10 ** m) > want) lo = m; else hi = m; }
  const tRef = 10 ** ((lo + hi) / 2), sInf = c1.s / (c1.bw / c1.w * D(c1, tRef)), s1 = c1.s / (c1.bw / c1.w);
  const pred = (r: Row) => sInf * r.bw / r.w * D(r, tRef);
  const held = rows.filter((r) => ![1, 12, 15, 16].includes(r.cond));
  const rank = (a: number[]) => { const o = a.map((v, i) => [v, i] as const).sort((x, y) => x[0] - y[0]), out = new Array<number>(a.length); for (let i = 0; i < o.length;) { let j = i; while (j + 1 < o.length && o[j + 1]![0] === o[i]![0]) j++; for (let k = i; k <= j; k++) out[o[k]![1]] = (i + j) / 2; i = j + 1; } return out; };
  const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
  const rho = (a: number[], b: number[]) => { const A = rank(a), B = rank(b), ma = mean(A), mb = mean(B); let s = 0, sa = 0, sb = 0; A.forEach((x, i) => { s += (x - ma) * (B[i]! - mb); sa += (x - ma) ** 2; sb += (B[i]! - mb) ** 2; }); return s / Math.sqrt(sa * sb); };
  const score = (name: string, f: (r: Row) => number) => {
    const p = held.map(f), o = held.map((r) => r.s), e = Math.sqrt(mean(p.map((x, i) => (x - o[i]!) ** 2))) / mean(o);
    console.log(`  ${name.padEnd(22)} n=${p.length} rel RMS ${(100 * e).toFixed(1)}%  bias ${(100 * (mean(p) / mean(o) - 1)).toFixed(1)}%  rho ${rho(p, o).toFixed(2)}`);
    return e;
  };
  console.log(`hconv ${hconv}, side ${side}: tRef(200 C) = ${tRef.toPrecision(3)} s, s_inf = ${sInf.toFixed(2)} MPa`);
  score("constant", () => c1.s); score("contact only", (r) => s1 * r.bw / r.w); const e = score("contact x healing", pred);
  console.log("cond  Tm     Tsub   peak   t>Tg   D     meas   pred");
  for (const r of rows) { const j = J.get(r.cond)!; console.log(`${String(r.cond).padStart(4)} ${r.Tm.toFixed(1)} ${r.Tsub.toFixed(1)} ${j.peak.toFixed(1)} ${j.above.toFixed(2).padStart(6)} ${D(r, tRef).toFixed(2)} ${r.s.toFixed(2).padStart(6)} ${pred(r).toFixed(2).padStart(6)}${[1, 12].includes(r.cond) ? " CAL" : [15, 16].includes(r.cond) ? " seen" : ""}`); }
  if (process.env.OUT) writeFileSync(process.env.OUT, JSON.stringify({ material: "HIPS", tRef, Tref: HIPS_HEAL.Tref, sInf, hconv, side, heldOutRelRms: e, source: "Coogan & Kazmer 2020, doi 10.17632/z3yfkxvkz5.2; packages/physics/scripts/coogan-healing.test.ts" }, null, 1));
});
