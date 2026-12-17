// node scripts/coalign-report.mjs DIR [case ...]  (reads DIR/<case>-coalign.json from coalign.test.ts)
import { existsSync, readFileSync } from "node:fs";
const [dir, ...cs] = process.argv.slice(2), cases = cs.length ? cs : ["bridge", "shelf", "knock"];
const pct = (v) => (Number.isFinite(v) ? `${v >= 0 ? "+" : ""}${(100 * v).toFixed(0)}%` : "n/a"), mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
for (const c of cases) {
  const f = `${dir}/${c}-coalign.json`; if (!existsSync(f)) continue;
  const rows = JSON.parse(readFileSync(f, "utf8")), rec = rows.find((r) => r.recipe), fine = Object.fromEntries(rows.filter((r) => r.fine).map((r) => [r.fine, r]));
  console.log(`\n## ${c}\n\nUniform program G: ${rec?.G}. Aligned recipe R: ${rec?.walls} walls, ${rec?.offs.join("/")} deg about the stress.\n\n| on the stiffest shape | load (weld 0.6) |\n|---|---|`);
  for (const r of rows.filter((r) => r.arm === "recipe")) console.log(`| ${r.program} | ${r.score.toFixed(0)} N |`);
  // Cross: shape x print.
  const cr = rows.filter((r) => r.shape), S = [...new Set(rows.filter((r) => r.arm === "cross").map((r) => r.shape))];
  const at = (s, p) => cr.find((r) => r.arm === "cross" && r.shape === s && r.print === p)?.score;
  if (S.length) {
    console.log(`\n| shape \\ print | G | ${S.map((s) => `along ${s}`).join(" | ")} | own, turned 90 |\n|---|---|${S.map(() => "---|").join("")}---|`);
    for (const s of S) { const g = at(s, "G"); console.log(`| ${s} | ${g?.toFixed(0)} N | ${S.map((p) => `${pct(at(s, p) / g - 1)}${p === s ? " *" : ""}`).join(" | ")} | ${pct(at(s, "turned") / g - 1)} |`); }
    const L = (s, p) => Math.log(at(s, p)), full = S.filter((s) => S.every((p) => at(s, p))), all = full.flatMap((s) => S.map((p) => L(s, p))), mu = mean(all);
    const ms = Object.fromEntries(full.map((s) => [s, mean(S.map((p) => L(s, p)))])), mp = Object.fromEntries(S.map((p) => [p, mean(full.map((s) => L(s, p)))]));
    let tot = 0, a = 0, b = 0, ab = 0; for (const s of full) for (const p of S) { const v = L(s, p); tot += (v - mu) ** 2; a += (ms[s] - mu) ** 2; b += (mp[p] - mu) ** 2; ab += (v - ms[s] - mp[p] + mu) ** 2; }
    console.log(`\nAligned prints only, log load over ${full.length} shapes x ${S.length} fields: shape ${pct(a / tot)}, field ${pct(b / tot)}, interaction ${pct(ab / tot)} of the variance; interaction rms ${pct(Math.sqrt(ab / all.length))}.`);
    console.log(`Own field over the others' mean, per shape: ${full.map((s) => `${s} ${pct(Math.exp(L(s, s) - mean(S.filter((p) => p !== s).map((p) => L(s, p)))) - 1)}`).join(", ")}.`);
  }
  console.log(`\n| arm | best (weld 0.6) | print | printed breaks |\n|---|---|---|---|`);
  for (const e of rows.filter((r) => r.end)) console.log(`| ${e.arm} | ${e.score.toFixed(0)} N | ${e.program} | ${e.budget} |`);
  console.log(`\n| winner | coarse 0.4 / 0.6 / 0.8 | fine 0.4 / 0.6 / 0.8 |\n|---|---|---|`);
  for (const [a, r] of Object.entries(fine)) console.log(`| ${a} | ${r.coarse.map((v) => v.toFixed(0)).join(" / ")} | ${r.loads.map((v) => v.toFixed(0)).join(" / ")} |`);
  const six = (a, b) => (fine[a] && fine[b] ? [0, 1, 2].flatMap((i) => [fine[a].coarse[i] / fine[b].coarse[i] - 1, fine[a].loads[i] / fine[b].loads[i] - 1]) : null);
  const vs = (a, b) => { const r = six(a, b); if (!r) return; const lo = Math.min(...r), hi = Math.max(...r); console.log(`- ${a} over ${b}: ${pct(lo)}..${pct(hi)}${lo > 0.15 || hi < -0.15 ? " (called)" : ""}`); };
  console.log(""); vs("stiff+R", "stiff+G"); vs("model-flat+R", "stiff+R");
  for (const s of [...new Set(rows.filter((r) => r.end).map((r) => r.arm.split("-").pop()))]) { vs(`joint-${s}`, `ps+R-${s}`); vs(`joint-${s}`, `frozen-${s}`); vs(`frozen-${s}`, `ps-${s}`); vs(`ps+R-${s}`, `ps-${s}`); vs(`joint-${s}`, `ps-${s}`); }
}
