// Checks the GPU density sensitivities (gpu.ts, opts.sensitivity) against central finite
// differences with common random numbers: region r's cell scaled by 1 +- h in a copy of the pack.
//   npx vite-node scripts/sens/check.ts [histories]
import { readFileSync, writeFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { BlanketGeometry, GpuTransport, REGIONS, parseNeutpack, type Neutpack, type NeutpackManifest } from "../../src/neutron/index.js";
await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice();
if (!process.env.STONELAB_DATA) throw new Error("set STONELAB_DATA to the data root holding neutpack/VITAMIN-J-175_hist64");
const dir = `${process.env.STONELAB_DATA}/neutpack/VITAMIN-J-175_hist64`;
const man = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8")) as NeutpackManifest;
const bin = readFileSync(`${dir}/data.bin`);
const pack = parseNeutpack(man, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const N = Number(process.argv[2] ?? 4_000_000), geom = new BlanketGeometry();
const scaled = (p: Neutpack, cell: string, a: number): Neutpack => {
  const c = p.cells.get(cell)!, cells = new Map(p.cells);
  cells.set(cell, { ...c, sigmaT: c.sigmaT.map((v) => v * a), nuScatterOut: c.nuScatterOut.map((v) => v * a), sigmaTritium: c.sigmaTritium.map((v) => v * a), kerma: c.kerma.map((v) => v * a) });
  return { ...p, cells };
};
const run = async (p: Neutpack, sens = false) => {
  const tr = new GpuTransport(device, p, geom, undefined, undefined, undefined, undefined, null, { sensitivity: sens });
  try { return await tr.run(N, 3, undefined, false); } finally { tr.destroy(); }
};
let t0 = performance.now();
const base = await run(pack);
const tBase = (performance.now() - t0) / 1000;
t0 = performance.now();
const s = await run(pack, true);
const tSens = (performance.now() - t0) / 1000;
const tbrOf = (t: { tritium: Float64Array }) => t.tritium[3]! + t.tritium[6]!;
console.log(`TBR ${tbrOf(base).toFixed(4)} (plain, ${tBase.toFixed(1)} s) vs ${tbrOf(s).toFixed(4)} (sensitivity run, inflated majorant, ${tSens.toFixed(1)} s)`);
const h = 0.1, rows: Record<string, unknown>[] = [];
for (let r = 1; r <= 9; r++) {
  const name = REGIONS[r]!;
  const up = await run(scaled(pack, name, 1 + h)), dn = await run(scaled(pack, name, 1 - h));
  const fdT = (tbrOf(up) - tbrOf(dn)) / (2 * h), fdF = (up.fastTrackCoil - dn.fastTrackCoil) / (2 * h) / base.fastTrackCoil;
  const lrT = s.sensTBR![r - 1]!, lrF = s.sensTF![r - 1]! / s.fastTrackCoil;
  rows.push({ region: name, dTBR_LR: +lrT.toFixed(4), dTBR_FD: +fdT.toFixed(4), dlnTF_LR: +lrF.toFixed(3), dlnTF_FD: +fdF.toFixed(3) });
}
console.table(rows);
writeFileSync(`${process.env.HOME}/runs/blanket/sens_check.json`, JSON.stringify({ histories: N, h, rows, tBase, tSens }, null, 1));
device.destroy();
