// node scripts/family-report.mjs DIR  (reads DIR/*-family.json from family.test.ts)
// Each finalist over its case's base: the six-range rule (3 welds x coarse, fine; called when every one is past 15 %)
// and the fine grid alone (the grid that does not flatter aligned prints).
import { readdirSync, readFileSync } from "node:fs";
const dir = process.argv[2], pct = (v) => `${v >= 0 ? "+" : ""}${(100 * v).toFixed(0)}%`;
const files = readdirSync(dir).filter((f) => f.endsWith("-family.json")).sort();
const arms = ["model+B", "stiff+S", "model+S", "loop", "loop+B"];
console.log(`| case | load | base | ${arms.join(" | ")} |\n|---|---|---|${arms.map(() => "---|").join("")}`);
const tally = Object.fromEntries(arms.map((a) => [a, { six: 0, fine: 0, n: 0 }]));
for (const f of files) {
  const { case: k, rows } = JSON.parse(readFileSync(`${dir}/${f}`, "utf8")), fin = Object.fromEntries(rows.filter((r) => r.final).map((r) => [r.final, r]));
  const b = fin.base; if (!b) continue;
  const cell = (a) => {
    const r = fin[a]; if (!r) return "";
    const six = [0, 1, 2].flatMap((i) => [r.coarse[i] / b.coarse[i] - 1, r.fine[i] / b.fine[i] - 1]), fine = [0, 1, 2].map((i) => r.fine[i] / b.fine[i] - 1);
    const lo = Math.min(...six), hi = Math.max(...six), flo = Math.min(...fine), fhi = Math.max(...fine), t = tally[a]; t.n++;
    if (lo > 0.15) t.six++; if (flo > 0.15) t.fine++;
    return `${pct(lo)}..${pct(hi)}${lo > 0.15 ? " **called**" : hi < -0.15 ? " (worse)" : ""}; fine ${pct(flo)}..${pct(fhi)}`;
  };
  console.log(`| ${k.id} | ${k.load ?? ""} | ${b.program}, ${b.fine[1].toFixed(0)} N | ${arms.map(cell).join(" | ")} |`);
}
console.log(`\nCalled (all six past +15 %) / fine grid alone past +15 %, of cases: ${arms.map((a) => `${a} ${tally[a].six}/${tally[a].fine} of ${tally[a].n}`).join("; ")}.`);
