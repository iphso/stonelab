import { readFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { BlanketGeometry, GpuTransport, parseNeutpack, REGIONS, transportReference } from "../../src/neutron/index.js";
import { dataPath } from "../../test/data.js";
await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } });
const PK = process.argv[2] ?? "VITAMIN-J-175_hist64_ngsmoke", N = Number(process.argv[3] ?? 40000);
const dir = dataPath("neutpack", PK);
const bin = readFileSync(`${dir}/data.bin`);
const pack = parseNeutpack(JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const g = new BlanketGeometry();
const cpu = transportReference(pack, g, N, { seed: 7 });
for (const ph of [false, true]) {
  const t = new GpuTransport(device, pack, g, undefined, 4096, 2, undefined, null, { photons: ph });
  const t0 = performance.now();
  const r = await t.run(N, 7);
  console.log(ph ? "coupled" : "factor", ((performance.now() - t0) / 1000).toFixed(2), "s TBR", (r.tritium[3]! + r.tritium[6]!).toFixed(5), "cpu", (cpu.tritium[3]! + cpu.tritium[6]!).toFixed(5));
  if (ph) console.log(REGIONS.map((n, i) => `${n} ${(r.heatingEV[i]! / cpu.heatingEV[i]!).toFixed(4)} ph ${(r.photonHeatingEV[i]! / cpu.photonHeatingEV[i]!).toFixed(4)}`).join("\n"));
  t.destroy();
}
