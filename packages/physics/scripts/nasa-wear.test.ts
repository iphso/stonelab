// Not a test: tool wear against the NASA Ames milling set (test/manufacturing/fixtures/nasa-mill.json, from
// scripts/nasa-mill-prep.py). npx vitest run -c vitest.scripts.config.ts scripts/nasa-wear.test.ts  (OUT=dir)
// 70 mm face mill, 6 inserts, 826 rpm (200 m/min); ap 0.75/1.5 mm; 0.25/0.5 mm/rev; cast iron and steel; each
// condition run twice with fresh inserts; flank wear VB measured between runs. Toolpath and insert lead angle are
// not documented: modelled as a full-immersion pass of a flat 6-flute cutter (the same for every case, so it
// shifts constants, not ratios).
import { it } from "vitest";
import { readFileSync, writeFileSync } from "node:fs";
import { analyseNasa } from "../src/manufacturing/cnc/nasa.js";

it("NASA wear", () => {
  const data = JSON.parse(readFileSync(new URL("../test/manufacturing/fixtures/nasa-mill.json", import.meta.url), "utf8"));
  const a = analyseNasa(data);
  const pct = (x: number) => `${(100 * x).toFixed(0)} %`;
  console.log("Edge-force split from fresh-tool spindle current (I/ap = s (hbar + Kte/Ktc)):");
  for (const k of a.currentFit) console.log(`  ${k.material}: Kte/Ktc ${k.kappa.toFixed(4)} mm, s ${k.s.toFixed(1)}, rms ${pct(k.rms)}`);
  console.log(`  Ktc iron / Ktc steel ${a.ktcRatio.toFixed(2)}`);
  console.log("Model mean edge load and measured fresh current, per condition:");
  for (const c of a.conditions) console.log(`  ${c.material.padEnd(5)} ap ${c.ap} f ${c.feed}: Fe ${c.Fe.toFixed(0).padStart(4)} N  P ${(c.power / 1000).toFixed(2)} kW  current ${c.current?.toFixed(2) ?? "-"} V  lives ${c.lives.map((l) => l.toFixed(1)).join(", ")} min`);
  console.log(`Fitted (all): m ${a.fit.m.toFixed(2)}, Tref iron ${a.fit.Tref.iron.toFixed(1)} min, steel ${a.fit.Tref.steel.toFixed(1)} min at Fref ${a.Fref} N; with m = 1: iron ${a.fit.m1.iron.toFixed(1)}, steel ${a.fit.m1.steel.toFixed(1)} min`);
  console.log("Leave one condition out (both replicates), rms of log life error:");
  for (const [k, v] of Object.entries(a.loco)) console.log(`  ${k.padEnd(12)} ${pct(v.rms)}  (${v.params} params)`);
  console.log(`  replicate floor ${pct(a.replicateRms)} (sd of one run about its pair's mean, ${a.pairs} pairs)`);
  for (const c of a.cases) console.log(`  case ${String(c.case).padStart(2)} ${c.material.padEnd(5)} ap ${c.ap} f ${c.feed}: life ${c.life.toFixed(1).padStart(5)}  load ${c.pred.load.toFixed(1).padStart(5)}  old ${c.pred.old.toFixed(1).padStart(5)}  regr ${c.pred.regression.toFixed(1).padStart(5)}`);
  console.log(`VB curve (held-out life, shared shape): rms ${a.vb.rms.toFixed(3)} mm over ${a.vb.n} points; up to VB 0.3: ${a.vb.rmsTo03.toFixed(3)} mm`);
  console.log("Current rise with wear (V per mm VB), by depth:", a.wearPower.map((w) => `${w.material} ap ${w.ap}: ${w.slope.toFixed(1)}`).join("; "));
  console.log("Edge-coefficient rise at D = 1 (Kte, N/mm), from the current rise against t / life:");
  for (const w of a.wearEdgeFit) console.log(`  ${w.material.padEnd(5)} ap ${w.ap}: ${w.Kte.toFixed(1)}  (${w.n} cases: ${a.wearEdge.filter((x) => x.material === w.material && x.ap === w.ap).map((x) => x.Kte.toFixed(0)).join(", ")})`);
  console.log(`  per material, mean over cases: iron ${a.wearEdgeMaterial.iron.toFixed(1)}, steel ${a.wearEdgeMaterial.steel.toFixed(1)}`);
  if (process.env.OUT) writeFileSync(`${process.env.OUT}/nasa.json`, JSON.stringify(a));
});
