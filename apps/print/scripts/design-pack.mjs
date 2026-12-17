// Runs of design-loop and design-eval -> src/design/stored.json. node scripts/design-pack.mjs <runs dir>
// Expects <case>-final.json, <case>-{stiff,solid}.f32, and per case the chosen loop as <case>-<tag>.json + -rN.f32.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { deflateRawSync } from "node:zlib";
const dir = process.argv[2], out = {}, R = (x) => Number(x.toPrecision(4));
const pack = (f) => { const b = readFileSync(f), a = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); return deflateRawSync(Uint8Array.from(a, (v) => Math.round(63 * Math.min(1, Math.max(0, v)))), { level: 9 }).toString("base64"); };
for (const c of ["bridge", "shelf", "knock"]) {
  const J = (n) => JSON.parse(readFileSync(`${dir}/${c}-${n}.json`, "utf8")), final = J("final"), loops = ["print", "print2"].filter((t) => existsSync(`${dir}/${c}-${t}.json`)).map((t) => ({ t, ...J(t) })), gm = (v) => v.reduce((a, b) => a * b, 1) ** (1 / v.length);
  const loop = loops.sort((a, b) => gm(b.coarse) - gm(a.coarse))[0], rows = {};
  for (const r of final) { const id = `${r.design}|${r.prog}`; (rows[id] ??= { design: r.design, prog: r.prog, iso: R(r.iso), mass: R(r.mass), unsupported: R(r.unsupported), runs: [] }).runs.push({ weld: r.weld, plane: r.plane, peak: R(r.peak), at: R(r.at), kind: r.kind }); }
  out[c] = { rows: Object.values(rows).filter((r) => ["stiff", "solid", loop.t].includes(r.design)).map((r) => ({ ...r, design: r.design === loop.t ? "loop" : r.design })), won: loop.won, start: loop.t === "print" ? "stiffness" : "strength", rounds: loop.rounds.map((r) => ({ n: r.n, score: R(r.score), loads: r.loads.map(R), mass: R(r.mass), rho: pack(`${dir}/${c}-${loop.t}-r${r.n}.f32`) })), other: loops.slice(1).map((l) => ({ score: R(gm(l.coarse)) })), rho: { stiff: pack(`${dir}/${c}-stiff.f32`), solid: pack(`${dir}/${c}-solid.f32`) } };
}
writeFileSync(new URL("../src/design/stored.json", import.meta.url), JSON.stringify(out)); console.log(JSON.stringify(out).length);
