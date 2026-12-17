// node scripts/coopt-report.mjs DIR [case ...]  (reads DIR/<case>-coopt.json and, if there, DIR/<case>-surrogates.json)
import { existsSync, readFileSync } from "node:fs";
const [dir, ...cs] = process.argv.slice(2), cases = cs.length ? cs : ["bridge", "shelf", "knock"];
const gm = (a) => Math.exp(a.reduce((s, v) => s + Math.log(v), 0) / a.length), pct = (v) => (Number.isFinite(v) ? `${v >= 0 ? "+" : ""}${(100 * v).toFixed(0)}%` : "n/a");
const rank = (a) => { const o = a.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]), r = new Array(a.length); for (let i = 0; i < o.length;) { let j = i; while (j + 1 < o.length && o[j + 1][0] === o[i][0]) j++; for (let q = i; q <= j; q++) r[o[q][1]] = (i + j) / 2; i = j + 1; } return r; };
const spear = (a, b) => { if (a.length < 3) return NaN; const x = rank(a), y = rank(b), m = (x.length - 1) / 2; let s = 0, p = 0, q = 0; for (let i = 0; i < x.length; i++) { s += (x[i] - m) * (y[i] - m); p += (x[i] - m) ** 2; q += (y[i] - m) ** 2; } return p && q ? s / Math.sqrt(p * q) : NaN; };
const mean = (a) => { const b = a.filter(Number.isFinite); return b.length ? b.reduce((s, v) => s + v, 0) / b.length : NaN; };
for (const c of cases) {
  const f = `${dir}/${c}-coopt.json`; if (!existsSync(f)) continue;
  const rows = JSON.parse(readFileSync(f, "utf8")), ends = rows.filter((r) => r.end), fine = Object.fromEntries(rows.filter((r) => r.fine).map((r) => [r.fine, r]));
  console.log(`\n## ${c}\n\n| arm | best | program | printed breaks |\n|---|---|---|---|`);
  for (const e of ends) console.log(`| ${e.arm} | ${e.score.toFixed(0)} N | ${e.program} | ${e.budget} |`);
  // Ratios at each weld on each grid; called only if all six clear 15 % the same way.
  const six = (a, b) => (fine[a] && fine[b] ? [0, 1, 2].flatMap((i) => [fine[a].coarse[i] / fine[b].coarse[i] - 1, fine[a].loads[i] / fine[b].loads[i] - 1]) : null);
  const vs = (a, b) => { const r = six(a, b); if (!r) return; const lo = Math.min(...r), hi = Math.max(...r); console.log(`- ${a} over ${b}: ${pct(lo)}..${pct(hi)}${lo > 0.15 || hi < -0.15 ? " (called)" : ""}`); };
  console.log(""); const seeds = [...new Set(ends.filter((e) => e.arm.startsWith("joint-")).map((e) => e.arm.slice(6)))];
  for (const s of seeds) { vs(`joint-${s}`, `ps-${s}`); vs(`joint-${s}`, "seq"); vs(`ps-${s}`, "seq"); }
  vs("solid-seq", "seq"); vs("model-flat", "seq"); vs("model-standing", "seq");
  // Shape x program.
  const sw = rows.filter((r) => !r.end && !r.fine && r.n === 0 && !r.rescan && (r.sweep || ["seq", "solid-seq", "model-flat", "model-standing"].includes(r.arm))).map((r) => ({ shape: r.sweep ?? r.arm, program: r.program, v: Math.log(r.score) }));
  const S = [...new Set(sw.map((r) => r.shape))], P = [...new Set(sw.map((r) => r.program))], at = (s, p) => sw.find((r) => r.shape === s && r.program === p)?.v;
  if (S.length > 1) {
    const full = S.filter((s) => P.every((p) => at(s, p) !== undefined)), all = full.flatMap((s) => P.map((p) => at(s, p))), mu = mean(all), ms = Object.fromEntries(full.map((s) => [s, mean(P.map((p) => at(s, p)))])), mp = Object.fromEntries(P.map((p) => [p, mean(full.map((s) => at(s, p)))]));
    let tot = 0, a = 0, b = 0, ab = 0; for (const s of full) for (const p of P) { const v = at(s, p); tot += (v - mu) ** 2; a += (ms[s] - mu) ** 2; b += (mp[p] - mu) ** 2; ab += (v - ms[s] - mp[p] + mu) ** 2; }
    console.log(`\nlog load over ${full.length} shapes x ${P.length} programs: shape ${pct(a / tot)}, program ${pct(b / tot)}, interaction ${pct(ab / tot)} of the variance; interaction rms ${pct(Math.sqrt(ab / all.length))}`);
    const pstar = ends.find((e) => e.arm === "seq")?.program;
    console.log(`\n| shape | best program | its load | with seq's program (${pstar}) |\n|---|---|---|---|`);
    for (const s of full) { const best = P.reduce((x, y) => (at(s, y) > at(s, x) ? y : x)); console.log(`| ${s} | ${best} | ${Math.exp(at(s, best)).toFixed(0)} N | ${pct(Math.exp(at(s, pstar) - at(s, best)) - 1)} |`); }
  }
  const sf = `${dir}/${c}-surrogates.json`; if (!existsSync(sf)) continue;
  const sr = JSON.parse(readFileSync(sf, "utf8")), keys = ["stiffness", "solid-first", "solid-pnorm", "print-first", "print-pnorm", "solid-break", "weld-0.6"];
  const blind = new Set(["stiffness", "solid-first", "solid-pnorm", "solid-break"]), f2 = (v) => (Number.isFinite(v) ? v.toFixed(2) : "n/a"), by = (k) => Object.values(sr.reduce((o, r) => ((o[r[k]] ??= []).push(r), o), {}));
  const regret = (g, key) => mean(g.map((q) => { if (new Set(q.map((r) => r[key])).size < 2) return NaN; const pick = q.reduce((x, y) => (y[key] > x[key] ? y : x)), top = Math.max(...q.map((r) => r.judge)); return 1 - pick.judge / top; }));
  console.log(`\n| surrogate | rank corr. all | choosing the program (per shape): corr. / regret | choosing the shape (per program): corr. / regret | top-1 overall regret |\n|---|---|---|---|---|`);
  for (const k of keys) { const shp = blind.has(k) ? ["n/a", "n/a"] : [f2(mean(by("shape").map((q) => spear(q.map((r) => r[k]), q.map((r) => r.judge))))), pct(regret(by("shape"), k))]; console.log(`| ${k} | ${f2(spear(sr.map((r) => r[k]), sr.map((r) => r.judge)))} | ${shp[0]} / ${shp[1]} | ${f2(mean(by("program").map((q) => spear(q.map((r) => r[k]), q.map((r) => r.judge)))))} / ${pct(regret(by("program"), k))} | ${pct(regret([sr], k))} |`); }
}
