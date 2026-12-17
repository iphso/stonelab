// Activation tier vs the OpenMC depletion reference ($STONELAB_DATA/blanket/activation): the sidecar's
// coarse-group cross sections + pruned chains + CRAM-48 in TS, driven by
//   (a) the CE run's own coarse-group track (isolates chain pruning, collapse and solver), and
//   (b) the GPU multigroup transport's track (the browser path end to end),
// against reference.json (OpenMC IndependentOperator, full 3820-nuclide chain).
//   npx vite-node scripts/neutron-activation.ts -- [histories] [seeds] [run dir] [sidecar run dir]
// The run dir holds the design's reference.json and its own sidecar (whose CE track drives (a));
// the sidecar run dir (default: the same) supplies the cross sections and chains, so a geometry
// variant can be checked the way the browser runs it: baseline sidecar, the variant's transport.
import { readFileSync, writeFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import {
  DEFAULT_FILL, BlanketGeometry, GpuTransport, activationTrackCE, activationVolumes, computeActivation, parseActivationSidecar, parseNeutpack,
  type ActivationResult, type NeutpackManifest,
} from "../src/neutron/index.js";

const N = Number(process.argv[2] ?? 4_000_000);
const SEEDS = Number(process.argv[3] ?? 4);
if (!process.env.STONELAB_DATA) throw new Error("set STONELAB_DATA to the data root holding blanket/ (neutpacks and OpenMC runs)");
const V = `${process.env.STONELAB_DATA}/blanket`;
const RUN = process.argv[4] ?? `${V}/activation/runs/VITAMIN-J-175`;
const SIDE_RUN = process.argv[5] ?? RUN;
const sj = JSON.parse(readFileSync(`${SIDE_RUN}/activation_sidecar.json`, "utf8"));
const side = parseActivationSidecar(sj);
const own = SIDE_RUN === RUN ? side : parseActivationSidecar(JSON.parse(readFileSync(`${RUN}/activation_sidecar.json`, "utf8")));
const ref = JSON.parse(readFileSync(`${RUN}/reference.json`, "utf8"));
const S: number = sj.neutrons_per_s;
const design = Object.fromEntries(Object.entries(own.design).filter(([k]) => k !== "fw_material" && k !== "li6_pct"));
const geom = new BlanketGeometry(design as never);
const cool: number[] = ref.cooling_s;
const labels: string[] = ref.cooling_labels;
const half: Record<string, number | null> = ref.half_life_s;
const QTY = [["activity", "activityBq", "by_nuclide_activity", "activity_Bq"], ["heat", "decayHeatW", "by_nuclide_heat", "decay_heat_W"], ["dose", "contactDoseSvPerH", "by_nuclide_dose", "contact_dose_Sv_h"]] as const;
// reference contributors outside the cell's pruned chain: CRAM round-off (nuclides not reachable
// from the initial composition within 4 reactions + decays: physically empty, nonzero only through
// IPF's absolute error times a large lambda) vs. physics the depth-2 pruning dropped
// points compared: the clean reference is >= SIG x its shutdown value and < 50% noise
const SIG = 1e-9;

const vols = activationVolumes(geom);
const report: Record<string, unknown> = {
  run: RUN.split("/").pop(), sidecar: SIDE_RUN.split("/").pop(), histories_per_seed: N, seeds: SEEDS, cooling_labels: labels, cooling_s: cool,
  volume_rel: Object.fromEntries(Object.keys(ref.cells).map((c) => [c, vols[c]! / ref.cells[c].volume_cm3 - 1])),
  significance: `a point is compared when reference_clean >= ${SIG} x the reference's shutdown value and round-off noise is < 50% of the reference total`,
  note: "rel = ours / reference - 1. reference_in_chain sums the reference's own by-nuclide values over the browser cell's pruned chain; out_of_chain splits what the reference has outside it into noise (not reachable within 4 reactions + decays: CRAM round-off) and physical (reachable, dropped by the depth-2 pruning)",
};

function compare(res: ActivationResult) {
  const out: Record<string, unknown> = {};
  for (const [c, rc] of Object.entries<any>(ref.cells)) {
    const r = res.regions[c];
    if (!r) continue;
    const chain = new Set(Array.from(side.cells.get(c)!.nuclides, (g) => side.nuclides[g]!.name));
    const reach4 = new Set<string>(rc.reach4);
    const row: Record<string, unknown> = {};
    for (const [q, key, byn, tot] of QTY) {
      row[q] = labels.map((lab, k) => {
        const ours = (r as any)[key][k] as number;
        const refTot = rc[tot][k] as number;
        const by: Record<string, number> = rc[byn][k];
        let inChain = 0, noise = 0, phys = 0;
        const outList: [string, number, number | null][] = [];
        for (const [x, v] of Object.entries(by)) {
          if (chain.has(x)) { inChain += v; continue; }
          const h = half[x] ?? null;
          if (!reach4.has(x)) noise += v; else phys += v;
          if (v > 1e-3 * refTot) outList.push([x, v / refTot, h]);
        }
        const clean = refTot - noise;
        const sd = rc.shutdown[tot] as number;
        const significant = clean >= SIG * sd && noise < 0.5 * refTot;
        return {
          t: lab, ours, reference: refTot, rel: ours / refTot - 1,
          reference_clean: clean, rel_clean: ours / clean - 1, significant,
          reference_in_chain: inChain, rel_in_chain: inChain > 0 ? ours / inChain - 1 : null,
          out_of_chain_noise_frac: noise / refTot, out_of_chain_physical_frac: phys / refTot,
          out_of_chain_top: outList.sort((a, b) => b[1] - a[1]).slice(0, 4),
        };
      });
    }
    out[c] = row;
  }
  // worst significant |rel_clean| per cell and quantity
  const worst: Record<string, Record<string, { rel: number; t: string } | null>> = {};
  for (const [c, row] of Object.entries<any>(out)) {
    worst[c] = {};
    for (const [q] of QTY) {
      let w: { rel: number; t: string } | null = null;
      for (const e of row[q]) if (e.significant && (!w || Math.abs(e.rel_clean) > Math.abs(w.rel))) w = { rel: e.rel_clean, t: e.t };
      worst[c][q] = w;
    }
  }
  out._worst = worst;
  return out;
}

// (a) CE track
const ceRes = computeActivation(side, activationTrackCE(own, DEFAULT_FILL), geom, S, { coolingS: cool, top: 5 });
report.ce_track = compare(ceRes);
report.ce_track_ms = ceRes.ms;
console.log("CE-track activation", ceRes.ms.toFixed(1), "ms");

// (b) GPU multigroup transport
await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice();
const dir = `${V}/neutpack/VITAMIN-J-175_hist64`;
const man = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8")) as NeutpackManifest;
const bin = readFileSync(`${dir}/data.bin`);
const pack = parseNeutpack(man, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const tr = new GpuTransport(device, pack, geom, DEFAULT_FILL, 1 << 16, 2, undefined, null, { activation: side });
const tracks: Float64Array[] = [];
const t0 = performance.now();
for (let s = 0; s < SEEDS; s++) tracks.push((await tr.run(N, 101 + s, undefined, false)).actTrack);
const gpuSec = (performance.now() - t0) / 1000;
tr.destroy();
const mean = tracks[0]!.map((_, i) => tracks.reduce((a, t) => a + t[i]!, 0) / SEEDS);
const gpuRes = computeActivation(side, mean, geom, S, { coolingS: cool, top: 5 });
report.gpu = compare(gpuRes);
report.gpu_seconds = gpuSec;
report.gpu_activation_ms = gpuRes.ms;
// per-seed spread of the GPU result (standard error of the mean over seeds)
const perSeed = tracks.map((t) => computeActivation(side, t, geom, S, { coolingS: cool }));
const se: Record<string, Record<string, number[]>> = {};
for (const c of Object.keys(gpuRes.regions)) {
  se[c] = {};
  for (const [q, key] of QTY) {
    se[c][q] = cool.map((_, k) => {
      const v = perSeed.map((p) => (p.regions[c] as any)[key][k] as number);
      const m = v.reduce((a, b) => a + b, 0) / v.length;
      return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1) / v.length) / m;
    });
  }
}
report.gpu_rel_se = se;
// coarse-group track: GPU vs CE, per region
report.track_rel = Object.fromEntries([...own.cells.entries()].map(([c, cell]) => {
  const ri = ["plasma", "fw", "vv_in", "channel", "be", "vv_out", "blanket", "tank", "shield", "coil"].indexOf(c);
  return [c, Array.from(cell.ceTrack, (v, g) => (v > 0 ? mean[ri * side.Gc + g]! / v - 1 : null)).map((x) => (x === null ? null : +x.toFixed(4)))];
}));

const OUT = process.env.OUT ?? `${V}/activation/runs/validation_${report.run}${SIDE_RUN === RUN ? "" : "_with_" + report.sidecar}.json`;
writeFileSync(OUT, JSON.stringify(report, null, 1));
const f = (x: number | null) => (x === null ? "   n/a" : `${(x * 100).toFixed(1).padStart(6)}`);
for (const [name, rep] of [["CE track", report.ce_track], ["GPU", report.gpu]] as const) {
  console.log(`\n== ${name}: rel (%) vs OpenMC (round-off-cleaned; . = below significance), activity | heat | dose, at ${labels.join(", ")}`);
  for (const [c, row] of Object.entries<any>(rep)) {
    if (c === "_worst") continue;
    console.log(c.padEnd(8), QTY.map(([q]) => row[q].map((e: any) => (e.significant ? f(e.rel_clean) : "     .")).join("")).join("  |"));
  }
}
console.log("wrote", OUT, "gpu", gpuSec.toFixed(1), "s");
process.exit(0);
