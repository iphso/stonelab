// StoneLab's blanket transport on the example blanket against OpenMC's runs of the same model
// (validation/neutron_example; fixture test/neutron/fixtures/example_openmc.json). Writes the agreement
// table validation/neutron_example/agreement.json. Packs from $STONELAB_DATA/blanket/example/neutpack (own) and $STONELAB_DATA/neutpack (transfer):
//   own        example_VITAMIN-J-175_hist64_ng, made from the example's own OpenMC runs
//   transfer   VITAMIN-J-175_hist64_ng (if present), made on another build: what the simulator does
//              after a geometry edit, without regenerating cross sections
// Columns (GPU, standard errors from independent seeds):
//   coupled    photons transported           vs OpenMC CE coupled n-gamma heating
//   local      photons off, photon_factor 1  vs OpenMC CE heating-local (isolates the neutron MG error)
// and the CPU reference on the own pack (photons off) vs OpenMC in multigroup mode on the same library (informational:
// that OpenMC MG run sits 8% above its own CE TBR, so it is not a usable reference).
//   npx vite-node scripts/neutron/example-openmc.ts -- [histories per seed] [seeds] [cpu histories]
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import {
  BlanketGeometry, damageFromRates, DEFAULT_FILL, EXAMPLE_BLANKET, GpuTransport, parseDamageSidecar, parseNeutpack,
  REGIONS, transportReference, type Neutpack,
} from "../../src/neutron/index.js";
import { dataPath } from "../../test/data.js";

const N = Number(process.argv[2] ?? 2_000_000), SEEDS = Number(process.argv[3] ?? 10), NCPU = Number(process.argv[4] ?? 200_000);
const fx = JSON.parse(readFileSync(fileURLToPath(new URL("../../test/neutron/fixtures/example_openmc.json", import.meta.url)), "utf8"));
const OUT = fileURLToPath(new URL("../../../../validation/neutron_example/agreement.json", import.meta.url));
const LAY = ["fw", "vv_in", "channel", "be", "vv_out", "blanket", "tank", "shield", "coil"] as const;
const idx = (r: string) => REGIONS.indexOf(r as (typeof REGIONS)[number]);
const S = fx.neutrons_per_s as number, eVtoMW = (S * 1.602176634e-19) / 1e6;
for (const [k, v] of Object.entries(EXAMPLE_BLANKET)) if (fx.params[k] !== v) throw new Error(`fixture made with ${k} = ${fx.params[k]}, EXAMPLE_BLANKET has ${v}: rerun validation/neutron_example/run.sh`);

// the example's packs live with its runs (blanket/example/neutpack); others in neutpack/
const load = (name: string): Neutpack | null => {
  const d = name.startsWith("example_") ? dataPath("blanket/example/neutpack", name) : dataPath("neutpack", name);
  if (!existsSync(`${d}/manifest.json`)) return null;
  const bin = readFileSync(`${d}/data.bin`);
  return parseNeutpack(JSON.parse(readFileSync(`${d}/manifest.json`, "utf8")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
};
const noFactor = (p: Neutpack): Neutpack => ({ ...p, cells: new Map([...p.cells].map(([k, c]) => [k, { ...c, photonFactor: 1 }])) });
const stat = (v: number[]) => {
  const m = v.reduce((a, x) => a + x, 0) / v.length;
  return [m, v.length > 1 ? Math.sqrt(v.reduce((a, x) => a + (x - m) ** 2, 0) / (v.length - 1) / v.length) : 0] as const;
};
const cmp = (b: readonly [number, number], o: readonly [number, number]) => ({
  stonelab: [+b[0].toPrecision(6), +b[1].toPrecision(2)], openmc: [+o[0].toPrecision(6), +o[1].toPrecision(2)],
  rel: +(b[0] / o[0] - 1).toFixed(5), z: +((b[0] - o[0]) / Math.hypot(b[1], o[1])).toFixed(2),
});

// energy bands for the spectra (eV), and the fast (>= 0.1 MeV lower edge) groups as gpu.ts counts them
const edges: number[] = fx.group_edges_eV, G = edges.length - 1;
const lower = (g: number) => edges[G - 1 - g]!;
const BANDS: [string, number, number][] = [[">1 MeV", 1e6, Infinity], ["0.1-1 MeV", 1e5, 1e6], ["1 keV-0.1 MeV", 1e3, 1e5], ["0.625 eV-1 keV", 0.625, 1e3], ["<0.625 eV", 0, 0.625]];
const band = (f: ArrayLike<number>, off = 0) => BANDS.map(([, lo, hi]) => { let s = 0; for (let g = 0; g < G; g++) { const e = lower(g); if (e >= lo && e < hi) s += f[off + g]!; } return s; });
const fast = (f: ArrayLike<number>, off = 0) => { let s = 0; for (let g = 0; g < G; g++) if (lower(g) >= 0.1e6) s += f[off + g]!; return s; };
// OpenMC group s.d. -> band s.d. (groups independent: an estimate)
const bandSd = (f: number[], rel: number[]) => BANDS.map(([, lo, hi]) => { let s = 0; for (let g = 0; g < G; g++) { const e = lower(g); if (e >= lo && e < hi) s += (f[g]! * rel[g]!) ** 2; } return Math.sqrt(s); });

await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice();
const geom = new BlanketGeometry(EXAMPLE_BLANKET);
const sideJ = dataPath("blanket/example/damage_sidecar.json");
const side = existsSync(sideJ) ? parseDamageSidecar(JSON.parse(readFileSync(sideJ, "utf8"))) : null;
const out: Record<string, unknown> = { generated: new Date().toISOString(), histories_per_seed: N, seeds: SEEDS, openmc: { ce: fx.ce.histories, coupled: fx.coupled.histories, mg: fx.mg?.histories }, packs: {} };
const tfO = fx.ce.tf_face, tfFast = [fast(tfO.flux_cm_per_src), Math.sqrt(tfO.flux_cm_per_src.reduce((a: number, f: number, g: number) => a + (lower(g) >= 0.1e6 ? (f * tfO.rel_sd[g]) ** 2 : 0), 0))] as const;

for (const [label, name] of [["own", "example_VITAMIN-J-175_hist64_ng"], ["transfer", "VITAMIN-J-175_hist64_ng"]] as const) {
  const pack = load(name);
  if (!pack) { console.log(`skip ${label}: no pack ${name}`); continue; }
  const res: Record<string, unknown> = { pack: name };
  const cols: Record<string, { heat: number[][]; tbr: number[]; tf: number[]; fw: number[]; spec: number[][]; dpa: Record<string, number>[]; sec: number }> = {};
  for (const [col, p, photons] of [["coupled", pack, true], ["local", noFactor(pack), false]] as const) {
    const tr = new GpuTransport(device, p, geom, DEFAULT_FILL, 1 << 18, 2, undefined, col === "coupled" ? side : null,
      { photons, spectra: col === "coupled" ? { r0: geom.coil.rmin, h: 5, n: 1 } : null });
    const c = { heat: [] as number[][], tbr: [] as number[], tf: [] as number[], fw: [] as number[], spec: [] as number[][], dpa: [] as Record<string, number>[], sec: 0 };
    const t0 = performance.now();
    for (let k = 0; k < SEEDS; k++) {
      const t = await tr.run(N, 1000 + k, undefined, false);
      c.heat.push(LAY.map((r) => t.heatingEV[idx(r)]! * eVtoMW));
      c.tbr.push(t.tritium[idx("channel")]! + t.tritium[idx("blanket")]!);
      c.tf.push(t.fastTrackCoil); c.fw.push(t.fastTrackFw);
      if (t.spectra) c.spec.push(Array.from(t.spectra.subarray(0, 4 * G)));
      if (side && col === "coupled") {
        const d = damageFromRates(t.dmgEV, t.heAtoms, side, geom, S, DEFAULT_FILL);
        c.dpa.push(Object.fromEntries(Object.entries(d.layers).flatMap(([k2, v]) => [[`${k2}_dpa`, v.dpaPerFpy], [`${k2}_He`, v.heAppmPerFpy]])));
      }
    }
    c.sec = (performance.now() - t0) / 1000;
    tr.destroy();
    cols[col] = c;
  }
  const cp = cols.coupled!, lo = cols.local!;
  res.seconds = { coupled: +cp.sec.toFixed(1), local: +lo.sec.toFixed(1) };
  res.TBR = { vs_ce: cmp(stat(cp.tbr), fx.ce.TBR), vs_coupled_run: cmp(stat(cp.tbr), fx.coupled.TBR) };
  res.heating_coupled_MW = Object.fromEntries(LAY.map((r, i) => [r, cmp(stat(cp.heat.map((h) => h[i]!)), fx.coupled.heating_MW[r])]));
  res.heating_local_MW = Object.fromEntries(LAY.map((r, i) => [r, cmp(stat(lo.heat.map((h) => h[i]!)), fx.ce.local_heating_MW[r])]));
  res.tf_face_fast_cm_per_src = cmp(stat(cp.tf), tfFast);
  const fwO = fx.ce.flux_cm_per_src.fw as number[];
  res.fw_fast_cm_per_src = cmp(stat(cp.fw), [fast(fwO), 0]);
  if (cp.spec.length) {
    const rows = [["tf_face", tfO.flux_cm_per_src, tfO.rel_sd], ["tank", fx.ce.flux_cm_per_src.tank, fx.ce.flux_rel_sd.tank],
      ["shield", fx.ce.flux_cm_per_src.shield, fx.ce.flux_rel_sd.shield], ["coil", fx.ce.flux_cm_per_src.coil, fx.ce.flux_rel_sd.coil]] as const;
    res.spectra_bands = Object.fromEntries(rows.map(([n, f, rel], k) => {
      const ours = cp.spec.map((s) => band(s, k * G)), o = band(f), os = bandSd(f as number[], rel as number[]);
      return [n, Object.fromEntries(BANDS.map(([b], j) => [b, cmp(stat(ours.map((x) => x[j]!)), [o[j]!, os[j]!])]))];
    }));
  }
  if (cp.dpa.length) {
    res.damage = Object.fromEntries(Object.entries(fx.ce.damage as Record<string, { dpa_per_FPY?: number; He_appm_per_FPY: number; rel_sd_damage: number }>).flatMap(([k, v]) => [
      ...(v.dpa_per_FPY !== undefined ? [[`${k}_dpa_per_FPY`, cmp(stat(cp.dpa.map((d) => d[`${k}_dpa`]!)), [v.dpa_per_FPY, v.dpa_per_FPY * v.rel_sd_damage])]] : []),
      [`${k}_He_appm_per_FPY`, cmp(stat(cp.dpa.map((d) => d[`${k}_He`]!)), [v.He_appm_per_FPY, 0])],
    ]));
  }
  (out.packs as Record<string, unknown>)[label] = res;
  console.log(`\n== ${label} (${name}), ${(N * SEEDS) / 1e6}M histories`);
  console.log(JSON.stringify(res, null, 1));
}

// CPU reference vs OpenMC multigroup mode on the same library (photons off, local heating)
const own = load("example_VITAMIN-J-175_hist64");
if (own && fx.mg) {
  const t0 = performance.now();
  const t = transportReference(noFactor(own), geom, NCPU, { seed: 4242, batches: 40, photons: false });
  const bm = t.batchTBR.reduce((a, b) => a + b, 0) / t.batchTBR.length;
  const bse = Math.sqrt(t.batchTBR.reduce((a, b) => a + (b - bm) ** 2, 0) / (t.batchTBR.length - 1) / t.batchTBR.length);
  const tb = t.tritium[idx("channel")]! + t.tritium[idx("blanket")]!;
  out.cpu_vs_openmc_mg = {
    histories: NCPU, seconds: +((performance.now() - t0) / 1000).toFixed(1),
    TBR: cmp([tb, bse], [fx.mg.TBR, fx.mg.TBR_sd_est]),
    local_heating_rel: Object.fromEntries(LAY.map((r) => [r, +(t.heatingEV[idx(r)]! * eVtoMW / fx.mg.local_heating_MW[r] - 1).toFixed(4)])),
  };
  console.log("\n== CPU reference vs OpenMC MG");
  console.log(JSON.stringify(out.cpu_vs_openmc_mg, null, 1));
}
writeFileSync(OUT, JSON.stringify(out, null, 1));
console.log(`wrote ${OUT}`);
device.destroy();
