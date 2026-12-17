// Browser-tier vessel damage vs OpenMC CE: the CPU reference transport on each library
// pack, its per-region group flux folded with the CE damage-energy / He response
// functions ($STONELAB_DATA/blanket/damage/runs/<run>/damage_sidecar.json), against the CE
// tallies of the same design (the same run's result.json, carried in the sidecar).
//   npx vite-node scripts/neutron-damage.ts -- [histories per seed] [seeds] [run filter]
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import {
  BlanketGeometry, parseNeutpack, transportReference, parseDamageSidecar, damageRatesFromFlux, damageFromRates,
  damageVolumes, DEFAULT_FILL, tbr,
} from "../src/neutron/index.js";

const N = Number(process.argv[2] ?? 100000);
const SEEDS = Number(process.argv[3] ?? 4);
const FILTER = process.argv[4] ?? "";
if (!process.env.STONELAB_DATA) throw new Error("set STONELAB_DATA to the data root holding blanket/ (neutpacks and OpenMC runs)");
const root = `${process.env.STONELAB_DATA}/blanket`;
const S = 525e6 / (17.59 * 1.602176634e-13);
const out: Record<string, unknown>[] = [];
for (const run of readdirSync(`${root}/damage/runs`).filter((d) => d.startsWith("VITAMIN-J-175") && d.includes(FILTER)).sort()) {
  const sp = `${root}/damage/runs/${run}/damage_sidecar.json`;
  if (!existsSync(sp)) continue;
  const sj = JSON.parse(readFileSync(sp, "utf8"));
  // geometry-only designs run as the browser does: the baseline pack and the baseline
  // response functions; only the CE reference comes from the design's own run
  const packKey = Object.keys(sj.design ?? {}).some((k) => k === "fw_material" || k === "li6_pct");
  const pk = `${root}/neutpack/${packKey ? run.replace("VITAMIN-J-175", "VITAMIN-J-175_hist64") : "VITAMIN-J-175_hist64"}`;
  if (!existsSync(`${pk}/manifest.json`)) continue;
  const side = parseDamageSidecar(packKey && process.env.RESP !== "baseline" ? sj : { ...JSON.parse(readFileSync(`${root}/damage/runs/VITAMIN-J-175/damage_sidecar.json`, "utf8")), ce: sj.ce });
  const bin = readFileSync(`${pk}/data.bin`);
  const pack = parseNeutpack(JSON.parse(readFileSync(`${pk}/manifest.json`, "utf8")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
  const design = sj.design ?? {};
  const geom = new BlanketGeometry(Object.fromEntries(Object.entries(design).filter(([k]) => k !== "fw_material" && k !== "li6_pct")) as never);
  const per: { dpa: Record<string, number>; he: Record<string, number>; tbr: number }[] = [];
  const t0 = performance.now();
  for (let s = 0; s < SEEDS; s++) {
    const t = transportReference(pack, geom, N, { seed: 1000 + s, batches: 10 });
    const r = damageRatesFromFlux(t.flux, pack.G, side, DEFAULT_FILL);
    const d = damageFromRates(r.dmgEV, r.heAtoms, side, geom, S, DEFAULT_FILL);
    per.push({ dpa: Object.fromEntries(Object.entries(d.layers).map(([k, v]) => [k, v.dpaPerFpy])),
      he: Object.fromEntries(Object.entries(d.layers).map(([k, v]) => [k, v.heAppmPerFpy])), tbr: tbr(t).mean });
  }
  const sec = (performance.now() - t0) / 1000;
  const stat = (xs: number[]) => {
    const m = xs.reduce((a, b) => a + b, 0) / xs.length;
    const se = xs.length > 1 ? Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1) / xs.length) : NaN;
    return { m, se };
  };
  const vols = damageVolumes(geom);
  const row: Record<string, unknown> = { run, responses: (packKey && process.env.RESP !== "baseline") || run === "VITAMIN-J-175" ? "own" : "baseline", histories: N * SEEDS, seconds: +sec.toFixed(1), TBR: +stat(per.map((p) => p.tbr)).m.toFixed(4) };
  for (const L of ["fw", "vv_in", "vv_out", "tank"]) {
    const ce = side.ce[L];
    if (!ce) continue;
    const he = stat(per.map((p) => p.he[L]!));
    row[`${L}_He`] = { mg: +he.m.toPrecision(4), se: +he.se.toPrecision(2), ce: +ce.He_appm_per_FPY.toPrecision(4), rel: +((he.m / ce.He_appm_per_FPY - 1) * 100).toFixed(2) };
    if (ce.dpa_per_FPY !== undefined) {
      const dp = stat(per.map((p) => p.dpa[L]!));
      row[`${L}_dpa`] = { mg: +dp.m.toPrecision(4), se: +dp.se.toPrecision(2), ce: +ce.dpa_per_FPY.toPrecision(4), rel: +((dp.m / ce.dpa_per_FPY - 1) * 100).toFixed(2) };
    }
    row[`${L}_vol_rel`] = +((vols[L]! / ce.volume_cm3 - 1) * 100).toFixed(3);
  }
  const v = per.map((p) => p.dpa.vv_in!);
  const vm = v.reduce((a, b) => a + b, 0) / v.length;
  row.vv_in_peak = { dpa: +(vm * side.vvInPeakOverAvg).toPrecision(4), He: +(stat(per.map((p) => p.he.vv_in!)).m * side.vvInPeakOverAvgHe).toPrecision(4), sector: side.vvInPeakSectorDeg };
  console.log(JSON.stringify(row));
  out.push(row);
}
writeFileSync(`${root}/damage/runs/browser_check${FILTER ? "_" + FILTER : ""}${process.env.RESP ? "_resp-" + process.env.RESP : ""}.json`, JSON.stringify(out, null, 1));
