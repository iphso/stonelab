// Conformal GPU path smoke test: the same axisymmetric torus through the 2-D (nphi = 1)
// and the 3-D (nphi > 1, fold + flip + period rotation) paths must agree statistically.
import { readFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { ConformalGeometry, evaluateConformal, parseNeutpack, type NeutpackManifest } from "../../src/neutron/index.js";
await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice();
if (!process.env.STONELAB_DATA) throw new Error("set STONELAB_DATA to the data root holding blanket/ (neutpacks and OpenMC runs)");
const dir = `${process.env.STONELAB_DATA}/neutpack/VITAMIN-J-175_hist64`;
const man = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8")) as NeutpackManifest;
const bin = readFileSync(`${dir}/data.bin`);
const pack = parseNeutpack(man, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const N = 2_000_000;
for (const [label, s] of [
  ["2-D", { nfp: 1, rc: [[450], [120]], zs: [[0], [180]] }],
  ["3-D", { nfp: 3, rc: [[0, 450, 0], [0, 120, 0]], zs: [[0, 0, 0], [0, 180, 0]] }],
] as const) {
  const g = await ConformalGeometry.build(device, s, {}, { gridCm: 2 });
  const t0 = performance.now();
  const m = await evaluateConformal(device, pack, g, { fusionPowerMW: 525 }, N);
  console.log(label, `grid ${g.nr}x${g.nz}x${g.nphi}`, `TBR ${m.tbr.toFixed(4)} +- ${m.tbrErr.toFixed(4)}`, `M ${m.energyMultiplication.toFixed(3)}`,
    `TF ${m.tfFluencePerFpy.toExponential(2)} (${(m.tfRelErr * 100).toFixed(1)}%)`, `${((performance.now() - t0) / 1000).toFixed(1)} s`);
}
device.destroy();
