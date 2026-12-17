// Porosity and printed thickness of parallel roads (src/manufacturing/fdm/section.ts) against published cross-sections:
//   Serdeczny et al. 2019 (10.1016/j.addma.2019.05.024) Table 2: PLA, D 0.4 mm, V/U 1, measured porosity.
//   FDMProperties report (hackaday.io/project/12439): ABS, D 0.4, A = pi 0.2^2 mm^2 (V/U 1), aligned 0 deg roads;
//     test 1 t = s = 0.4 mm, 5 layers, voids 0.2198, horizontal bond 0.358, thickness: A-series 1.71-1.82 mm (2.00
//     commanded); test 2 t = s = 0.36 mm, 6 layers, voids 0.0909, bond 0.594, thickness 2.19-2.46 (2.16 commanded).
// Nothing is fitted: the bead heights are Serdeczny 2018's, read before these numbers were compared.
// npx vitest run scripts/section-validate.test.ts
import { it } from "vitest";
import { printSection } from "../src/manufacturing/fdm/section";

const A = Math.PI / 4;
const CASES = [
  { name: "Ser19 t1.0 s1.0 aligned", t: 1, s: 1, layout: "aligned", layers: 10, porosity: [0.15, 0.03] },
  { name: "Ser19 t0.8 s1.2 aligned", t: 0.8, s: 1.2, layout: "aligned", layers: 10, porosity: [0.1, 0.02] },
  { name: "Ser19 t1.0 s1.0 skewed", t: 1, s: 1, layout: "skewed", layers: 10, porosity: [0.06, 0.01] },
  { name: "Ser19 t1.0 s1.15 skewed", t: 1, s: 1.15, layout: "skewed", layers: 10, porosity: [0.11, 0.03] },
  { name: "FDMProp test 1 (0.4 mm)", t: 1, s: 1, layout: "aligned", layers: 5, porosity: [0.2198, NaN], bond: 0.358, T: [1.71, 1.82] },
  { name: "FDMProp test 2 (0.36 mm)", t: 0.9, s: 0.9, layout: "aligned", layers: 6, porosity: [0.0909, NaN], bond: 0.594, T: [2.19, 2.46] },
] as const;

it("section validation", () => {
  const D = 0.4;
  const rows: string[] = [];
  for (const [model, heights, spill] of [["commanded", "measured", "low"], ["gap", "measured", "low"], ["gap", "measured", "beside"], ["gap", "cfd", "low"], ["gap", "cfd", "beside"]] as const) {
    rows.push(`\n${model}${model === "gap" ? `, ${heights} heights, spill ${spill}` : ""}`);
    for (const c of CASES) {
      const r = printSection({ A, t: c.t, s: c.s, layers: c.layers, roads: 14, layout: c.layout, model, heights, spill });
      const T = "T" in c ? `  T ${(r.thickness * D).toFixed(2)} mm (meas ${c.T[0]}-${c.T[1]})` : "";
      const b = "bond" in c ? `  bond ${r.bondLayer.toFixed(2)} (meas ${c.bond})` : `  bond ${r.bondLayer.toFixed(2)}`;
      rows.push(`${c.name.padEnd(26)} porosity ${r.porosity.toFixed(3)} (meas ${c.porosity[0]}${Number.isNaN(c.porosity[1]) ? "" : " +- " + c.porosity[1]})${b} lateral ${r.bondRoad.toFixed(2)}${T}  pitch ${r.pitch.toFixed(2)}D  H ${r.height.map((h) => h.toFixed(2)).join(" ")}  moved ${(100 * r.moved).toFixed(0)}% lost ${(100 * r.lost).toFixed(0)}%`);
    }
  }
  console.log(rows.join("\n"));
}, 120000);
