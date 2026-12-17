// Not a test: wear feeding back into force against the PHM 2010 milling set (test/manufacturing/fixtures/phm-means.json,
// from scripts/phm-means.py). npx vitest run -c vitest.scripts.config.ts scripts/phm-wear.test.ts  (OUT=dir)
import { it } from "vitest";
import { readFileSync, writeFileSync } from "node:fs";
import { analysePhm } from "../src/manufacturing/cnc/phm.js";

it("PHM wear force", () => {
  const data = JSON.parse(readFileSync(new URL("../test/manufacturing/fixtures/phm-means.json", import.meta.url), "utf8"));
  const a = analysePhm(data);
  const f = (v: number[], d = 2) => v.map((x) => x.toFixed(d)).join(", ");
  console.log(`${data.rows.length} cuts; ${a.minutesPerCut.toFixed(4)} min per cut`);
  console.log(`Life to VB 0.3 (shared flank-wear curve), pooled: ${a.life.toFixed(1)} min, VB rms ${(a.lifeRms * 1000).toFixed(0)} um; per cutter: ${a.lifePer.map((l) => `c${l.c} ${l.life.toFixed(1)} min (${(l.rms * 1000).toFixed(0)} um)`).join(", ")}`);
  console.log(`Force against wear state, fit on two cutters, third held out (cuts <= ${a.cutMax}), rms / rms force (x, y, z):`);
  for (const [k, v] of Object.entries(a.heldOut)) console.log(`  ${k.padEnd(24)} ${v.map((h) => `c${h.c} [${f(h.rel)}]`).join("  ")}`);
  console.log(`Pooled: fresh mean force [${f(a.fresh)}] N, rise per unit D [${f(a.rise, 1)}] N`);
  console.log("Direction of the rise: model mean force per unit Kte and Kre on the work, best axis map per side:");
  for (const d of a.direction) console.log(`  side ${d.side}: rel resid ${d.rel.toFixed(3)}  Kte rise ${d.Kte.toFixed(1)} N/mm, Kre rise ${d.Kre.toFixed(1)} N/mm (Kre/Kte ${(d.Kre / d.Kte).toFixed(2)})  ${d.map}`);
  if (process.env.OUT) writeFileSync(`${process.env.OUT}/phm.json`, JSON.stringify(a));
}, 600_000);
