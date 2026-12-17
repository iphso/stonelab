// Not a test: the pocket comparison, before and after feed scheduling. Writes NC and a JSON for the page.
//   npx vitest run -c vitest.scripts.config.ts scripts/mill-compare.test.ts   (OUT=dir to choose where)
import { it } from "vitest";
import { writeFileSync, mkdirSync } from "node:fs";
import { parseNc, SMALL_VMC } from "../src/manufacturing/cnc/nc.js";
import { HeightField } from "../src/manufacturing/cnc/stock.js";
import { carbideEndmill, STEEL1045 } from "../src/manufacturing/cnc/tool.js";
import { mill, type MillResult } from "../src/manufacturing/cnc/mill.js";
import { pocketNc, type Cutting, type Strategy } from "../src/manufacturing/cnc/pocket.js";
import { scheduleFeeds } from "../src/manufacturing/cnc/feeds.js";

const P = { W: 40, H: 30, depth: 9 };
const tool = carbideEndmill(10, 3, { fluteLength: 22, stickout: 35 });
const mat = STEEL1045;
const stockOf = () => HeightField.block([-5, -5, -15], [P.W + 5, P.H + 5, 0], 0.1);

function evaluate(text: string) {
  const nc = parseNc(text);
  const stock = stockOf();
  const result = mill(nc, tool, mat, stock, SMALL_VMC);
  const secOf = new Map<number, string>();
  for (const m of nc.moves) secOf.set((nc.gcode.items[m.item] as any).move.line, m.section);
  return { result, stock, sectionOf: (l: number) => secOf.get(l) ?? "" };
}

const fmt = (s: string, r: MillResult) =>
  `${s.padEnd(18)} cycle ${r.cycleTime.toFixed(0).padStart(4)} s  Fmax ${r.maxForce.toFixed(0).padStart(5)} N  SF ${r.minSafety.toFixed(1)}  life ${(100 * r.lifeUsed).toFixed(2)} %  ` +
  r.sections.map((x) => `[${x.section} ${x.cuttingTime.toFixed(0)} s ${x.maxForce.toFixed(0)} N ${(x.maxDeflection * 1000).toFixed(0)} um]`).join(" ");

it("pocket strategies", () => {
  const out = process.env.OUT ?? "/tmp/mill";
  mkdirSync(out, { recursive: true });
  const runs: [Strategy, Cutting][] = [
    ["zigzag", { D: 10, flutes: 3, rpm: 5000, hex: 0.05, ap: 3, ae: 6, ramp: 3 }],
    ["offset", { D: 10, flutes: 3, rpm: 5000, hex: 0.05, ap: 3, ae: 5, ramp: 3 }],
    ["adaptive", { D: 10, flutes: 3, rpm: 5000, hex: 0.05, ap: 9, ae: 1.5, ramp: 2 }],
  ];
  const limits = { force: { ROUGH: 1200, FINISH: 350, "*": 1200 }, hexMax: 0.08, minFactor: 0.2, maxFactor: 2, feedMax: SMALL_VMC.maxFeed[0] * 60, airFactor: 2 };
  const page: unknown[] = [];
  for (const [s, c] of runs) {
    const text = pocketNc(s, P, c);
    const base = evaluate(text);
    console.log(fmt(s, base.result));
    const opt = scheduleFeeds(text, evaluate, limits, 4);
    const after = evaluate(opt.text);
    console.log(fmt(`${s}+feeds`, after.result), " rounds:", opt.rounds.map((r) => `${r.cycleTime.toFixed(0)}s/${r.maxForce.toFixed(0)}N`).join(" "));
    writeFileSync(`${out}/${s}.nc`, text);
    writeFileSync(`${out}/${s}-feeds.nc`, opt.text);
    for (const [label, ev] of [[s, base], [`${s}+feeds`, after]] as const) {
      const r = ev.result;
      page.push({
        label, strategy: s, cutting: c,
        cycleTime: r.cycleTime, cuttingTime: r.cuttingTime, removed: r.removed, maxForce: r.maxForce, maxPower: r.maxPower,
        maxDeflection: r.maxDeflection, minSafety: r.minSafety, lifeUsed: r.lifeUsed, dz: r.dz, wear: Array.from(r.wear), sections: r.sections,
        events: r.events,
        // Every 4th sample keeps the page small.
        samples: r.samples.filter((_, i) => i % 4 === 0).map((x) => [+x.t.toFixed(3), +x.x.toFixed(2), +x.y.toFixed(2), +x.z.toFixed(2), Math.round(x.Fpeak), Math.round(x.power), +(x.deflection * 1000).toFixed(1), +x.arc.toFixed(3), +x.ap.toFixed(2), +x.hmax.toFixed(4)]),
      });
    }
  }
  const st = evaluate(pocketNc("offset", P, runs[1]![1])).stock;
  writeFileSync(`${out}/mill.json`, JSON.stringify({ pocket: P, tool, material: mat, machine: SMALL_VMC, limits, stock: { x0: st.x0, y0: st.y0, h: st.h, nx: st.nx, ny: st.ny, top: Array.from(st.top, (v) => +v.toFixed(2)) }, runs: page }));
}, 600_000);
