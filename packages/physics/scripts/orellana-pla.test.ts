// PLA weld healing against Orellana-Barrasa, Carrasco-Otermin & Pastor 2025, Polymers 17:3106,
// doi:10.3390/polym17233106 (CC BY 4.0): one PLA 4043D road crossing one road on the bed, pulled apart (Prusa MK3S+,
// 0.4 mm nozzle, 35 mm/s, lab 22 C). Table 3: nozzle x bed set point, n, fraction that broke AT the joint, and the
// apparent tensile strength (ATS) of those; bed temperatures as measured by IR (their Table 1).
//
// Landing: a road at the nozzle temperature on a road of the same height lying on the bed (held at the measured bed
// temperature one road down), single road, side losses. Layer height and fan are not reported: 0.2 mm and both fan
// scenarios. The joint stays on the bed for the landing model's 120 s.
//
// Protocol (fixed before any prediction was computed): calibrate on the 180 C nozzle rows (7 bed temperatures), hold
// out the rest. Held-out ATS rows: 190/30, 190/45, 200/30, 210/30. Rows where no joint broke (190/60, 200/45, 210/45,
// 215/30, 215/60) should come out at least as strong as the strongest joint measured (47 MPa).
// ATS is conditional on the joint breaking first, so it is biased low where few joints broke (180/120: 1 of 12).
// npx vitest run --config /dev/null scripts/orellana-pla.test.ts
import { it } from "vitest";
import { PLA_HEAL, healed, landing, type HealingMaterial } from "../src/manufacturing/fdm/weld";

const BED: Record<number, number> = { 30: 29.8, 45: 45.4, 60: 56.9, 75: 70.0, 90: 82.4, 105: 96.5, 120: 111.0 };
// nozzle, bed set, n, P(joint), ATS (NaN: none broke at the joint)
const ROWS: [number, number, number, number, number][] = [
  [180, 30, 12, 0.92, 33], [180, 45, 18, 0.5, 39], [180, 60, 60, 0.53, 40], [180, 75, 12, 0.5, 42], [180, 90, 12, 0.42, 43],
  [180, 105, 12, 0.33, 47], [180, 120, 12, 0.08, 44], [190, 30, 12, 0.83, 41], [190, 45, 12, 0.58, 42], [190, 60, 12, 0, NaN],
  [200, 30, 12, 0.92, 46], [200, 45, 12, 0, NaN], [210, 30, 12, 0.83, 46], [210, 45, 12, 0, NaN], [215, 30, 12, 0, NaN], [215, 60, 12, 0, NaN],
];

/** Dorgan et al.'s PLA WLF (log10 reading, re-referenced to Tg 60 C: 11.9 / 44.9 K) with the physical reptation time
 *  ~0.02 s at 195 C (Costanzo 2020 tau_d 0.0175 s at 200 C; Lacambra-Andreu 2022 tau_w 23 ms at 190 C). Not fitted. */
const PLA_PHYS: HealingMaterial = { ...PLA_HEAL, name: "PLA (published rheology)", C1: 11.9, C2: 44.9, tRef: 0.02, Tref: 195 };
const PLA_DORGAN: HealingMaterial = { ...PLA_PHYS, name: "PLA (Dorgan WLF, tRef fitted)" };

it("orellana", () => {
  const h = 0.2e-3, w = 0.45e-3, out: string[] = [];
  const cal = ROWS.filter((r) => r[0] === 180), held = ROWS.filter((r) => r[0] !== 180 && !Number.isNaN(r[4])), cens = ROWS.filter((r) => Number.isNaN(r[4]));
  for (const hconv of [10, 60]) {
    const J = (m: HealingMaterial, r: (typeof ROWS)[number]) => landing(m, { Tm: r[0], Tsub: BED[r[1]]!, Tinf: 22, h, hconv, side: w, depth: h }).J;
    // J at tRef = 1 s, then D for any tRef by scaling: D = (J1 / tRef)^(1/4) with J1 in "seconds at Tref".
    const score = (m: HealingMaterial, fitT: boolean) => {
      const J1 = new Map(ROWS.map((r) => [r, J(m, r)]));
      const fitS = (t: number) => { let a = 0, b = 0; for (const r of cal) { const D = healed({ ...m, tRef: t }, J1.get(r)!); a += r[4] * D; b += D * D; } return a / b; };
      const sse = (t: number) => { const S = fitS(t); return cal.reduce((e, r) => e + (S * healed({ ...m, tRef: t }, J1.get(r)!) - r[4]) ** 2, 0); };
      let tRef = m.tRef;
      if (fitT) { let best = Infinity; for (let e = -8; e <= 6; e += 0.02) { const t = 10 ** e, v = sse(t); if (v < best) { best = v; tRef = t; } } }
      const S = fitS(tRef), D = (r: (typeof ROWS)[number]) => healed({ ...m, tRef }, J1.get(r)!);
      const pred = (r: (typeof ROWS)[number]) => S * D(r);
      const rms = (rs: typeof ROWS) => Math.sqrt(rs.reduce((e, r) => e + ((pred(r) - r[4]) / r[4]) ** 2, 0) / rs.length);
      out.push(`  ${m.name.padEnd(36)} tRef ${tRef.toExponential(2)} s @${m.Tref}C  S_inf ${S.toFixed(1)}  cal rms ${(100 * rms(cal)).toFixed(1)}%  held-out rms ${(100 * rms(held)).toFixed(1)}%  none-broke rows >= 47: ${cens.filter((r) => pred(r) >= 47).length}/${cens.length}`);
      out.push(`    ` + ROWS.map((r) => `${r[0]}/${r[1]} ${Number.isNaN(r[4]) ? "--" : r[4]}:${pred(r).toFixed(0)} (D ${D(r).toFixed(2)})`).join("  "));
    };
    out.push(`\nfan hconv ${hconv} W/m2K`);
    const mean = cal.reduce((a, r) => a + r[4], 0) / cal.length;
    out.push(`  constant ${mean.toFixed(1)} MPa: held-out rms ${(100 * Math.sqrt(held.reduce((e, r) => e + ((mean - r[4]) / r[4]) ** 2, 0) / held.length)).toFixed(1)}%, none-broke rows >= 47: 0/${cens.length}`);
    score(PLA_PHYS, false);
    score(PLA_DORGAN, true);
    score({ ...PLA_HEAL, name: "PLA from HIPS WLF, tRef fitted" }, true);
    const r0 = landing(PLA_PHYS, { Tm: 180, Tsub: 29.8, Tinf: 22, h, hconv, side: w, depth: h }), r1 = landing(PLA_PHYS, { Tm: 180, Tsub: 111, Tinf: 22, h, hconv, side: w, depth: h });
    out.push(`  interface peak at 180/30: ${r0.peak.toFixed(0)} C, above Tg ${r0.above.toFixed(2)} s; at 180/120: ${r1.peak.toFixed(0)} C, ${r1.above.toFixed(0)} s`);
  }
  console.log(out.join("\n"));
}, 300000);
