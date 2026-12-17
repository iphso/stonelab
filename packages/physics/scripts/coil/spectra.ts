// TF-coil check: the browser transport's TF-face fast fluence (design.ts metricsFrom's formula),
// magnet life and group spectra in the TF face, tank wall, shield, coil and an inboard radial
// profile (3 cm bins, |Z| < 1 m; the same bins as the OpenMC coil reference), over
// independent seeds. Neutrons only (photons never touch the neutron tallies).
//   PACK=<neutpack dir> npx vite-node scripts/coil/spectra.ts [histories per seed] [seeds] [out tag] [geometry json]
// Writes ~/runs/blanket/coil/browser_<tag>.json.
import { readFileSync, writeFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { BlanketGeometry, GpuTransport, parseNeutpack, TF_FACE_CM, TF_HALF_H_CM } from "../../src/neutron/index.js";
import { TF_FLUENCE_LIMIT } from "../../src/neutron/index.js";
await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice();
const V = process.env.PACK_ROOT ?? (process.env.STONELAB_DATA ? `${process.env.STONELAB_DATA}/neutpack` : "");
if (!V) throw new Error("set PACK_ROOT, or STONELAB_DATA to the data root holding neutpack");
const PK = process.env.PACK ?? "VITAMIN-J-175_hist64";
const bin = readFileSync(`${V}/${PK}/data.bin`);
const pack = parseNeutpack(JSON.parse(readFileSync(`${V}/${PK}/manifest.json`, "utf8")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const N = Number(process.argv[2] ?? 8_000_000), SEEDS = Number(process.argv[3] ?? 10), TAG = process.argv[4] ?? PK;
const geomOver = process.argv[5] ? JSON.parse(process.argv[5]) : {};
const geom = new BlanketGeometry(geomOver);
const sr = geom.shield.rmin;
const spec = { r0: sr - 3 * 22, h: 3, n: 40 };
const S = (525e6) / (17.59 * 1.602176634e-13), FPY_S = 3.15576e7;
const vFace = Math.PI * (sr ** 2 - (sr - TF_FACE_CM) ** 2) * 2 * TF_HALF_H_CM;
// local KERMA heating (photon energy deposited where born): photon_factor off, as OpenMC heating-local
const local = { ...pack, cells: new Map([...pack.cells].map(([k, c]) => [k, { ...c, photonFactor: 1 }])) };
const tr = new GpuTransport(device, local, geom, undefined, 1 << 18, 2, undefined, null, { photons: false, spectra: spec });
const runs: { tf: number; spectra: number[]; tbr: number; heatCoilEV: number; heatShieldEV: number }[] = [];
const t0 = performance.now();
for (let k = 0; k < SEEDS; k++) {
  const t = await tr.run(N, 7000 + k, undefined, false);
  runs.push({ tf: t.fastTrackCoil, spectra: Array.from(t.spectra!), tbr: t.tritium[3]! + t.tritium[6]!, heatCoilEV: t.heatingEV[9]!, heatShieldEV: t.heatingEV[8]! });
  console.log(`seed ${k}: TF face fast track ${t.fastTrackCoil.toExponential(4)} cm/src -> life ${(TF_FLUENCE_LIMIT / (t.fastTrackCoil / vFace * S * FPY_S)).toFixed(2)} FPY`);
}
const sec = (performance.now() - t0) / 1000;
tr.destroy();
const st = (v: number[]) => { const m = v.reduce((a, x) => a + x, 0) / v.length; return [m, Math.sqrt(v.reduce((a, x) => a + (x - m) ** 2, 0) / (v.length - 1) / v.length)]; };
const [tf, tfs] = st(runs.map((r) => r.tf));
const fl = (tf! / vFace) * S * FPY_S;
const G = pack.G, rows = 4 + spec.n;
const mean = new Array(rows * G).fill(0), sd = new Array(rows * G).fill(0);
for (let i = 0; i < rows * G; i++) { const [m, s] = st(runs.map((r) => r.spectra[i]!)); mean[i] = m; sd[i] = s; }
const out = {
  pack: PK, geometry: geomOver, histories: N * SEEDS, seeds: SEEDS, seconds: sec,
  face_fast_track_cm_per_src: [tf, tfs], face_fast_fluence_per_fpy: [fl, (fl * tfs!) / tf!],
  magnet_life_fpy: [TF_FLUENCE_LIMIT / fl, (TF_FLUENCE_LIMIT / fl) * (tfs! / tf!)],
  TBR: st(runs.map((r) => r.tbr)), heating_local_coil_W: st(runs.map((r) => r.heatCoilEV * S * 1.602176634e-19)),
  heating_local_shield_W: st(runs.map((r) => r.heatShieldEV * S * 1.602176634e-19)),
  rows: ["coil_face", "tank", "shield", "coil", ...Array.from({ length: spec.n }, (_, i) => `prof${i}`)],
  prof_r: Array.from({ length: spec.n + 1 }, (_, i) => spec.r0 + spec.h * i), G, spectra: mean, spectra_sd: sd,
  per_seed_tf: runs.map((r) => r.tf),
};
writeFileSync(`${process.env.HOME}/runs/blanket/coil/browser_${TAG}.json`, JSON.stringify(out));
console.log(`${PK}: ${N * SEEDS / 1e6}M histories in ${sec.toFixed(1)} s; TF face fluence ${fl.toExponential(3)} ± ${(100 * tfs! / tf!).toFixed(1)}% /FPY -> magnet life ${out.magnet_life_fpy[0]!.toFixed(2)} ± ${out.magnet_life_fpy[1]!.toFixed(2)} FPY; TBR ${out.TBR[0]!.toFixed(4)}`);
device.destroy();
