// The LIBRA experiments in raster mode: GPU vs CPU reference on the same histories,
// then the GPU against OpenMC CE on the identical simplified model (libra_simple.py).
// Needs $STONELAB_DATA/neutpack/libra_<repo>; skipped without it.
import { existsSync, readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTransport, libraGeometry, parseNeutpack, transportReference, type NeutpackManifest } from "../../../src/neutron/index.js";
import { dataPath } from "../../data";

const ROOT = dataPath("neutpack");
let device: GPUDevice;
const load = (repo: string) => {
  const dir = `${ROOT}/libra_${repo}`;
  const man = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8")) as NeutpackManifest;
  const bin = readFileSync(`${dir}/data.bin`);
  const pack = parseNeutpack(man, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
  const ids = new Uint8Array(readFileSync(`${dir}/raster.u8`));
  return { man, pack, geom: libraGeometry(man.libra!, ids) };
};
const stats = (b: number[]) => {
  const m = b.reduce((a, x) => a + x, 0) / b.length;
  return { m, se: Math.sqrt(b.reduce((a, x) => a + (x - m) ** 2, 0) / (b.length - 1) / b.length) };
};

for (const repo of ["BABY-1L-run-4", "FLiBe-1L-run-1"]) {
  describe.skipIf(!existsSync(`${ROOT}/libra_${repo}/manifest.json`))(`LIBRA ${repo}`, () => {
    beforeAll(async () => {
      ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
    });

    it("GPU tracks the CPU reference", async () => {
      const { man, pack, geom } = load(repo);
      const N = 200_000;
      const cpu = transportReference(pack, geom, N, { seed: 3, batches: 20, breeders: [man.libra!.breeder] });
      const gt = new GpuTransport(device, pack, geom, undefined, 1 << 14, 2, [man.libra!.breeder]);
      const gpu = await gt.run(N, 3);
      gt.destroy();
      const k = man.libra!.materials.indexOf(man.libra!.breeder);
      console.log(repo, "cpu", cpu.tritium[k], "gpu", gpu.tritium[k]);
      expect(Math.abs(gpu.tritium[k]! / cpu.tritium[k]! - 1)).toBeLessThan(1e-3);
    }, 300_000);

    it("matches OpenMC CE on the same simplified model", async () => {
      const { man, pack, geom } = load(repo);
      const gt = new GpuTransport(device, pack, geom, undefined, 1 << 18, 2, [man.libra!.breeder]);
      const t0 = performance.now();
      const r = await gt.run(20_000_000, 11);
      const sec = (performance.now() - t0) / 1000;
      gt.destroy();
      const { m, se } = stats(r.batchTBR);
      const [ce, ceSd] = man.libra!.ce_TBR;
      console.log(repo, JSON.stringify({ gpu: m, gpuSe: se, ce, ceSd, rel: m / ce - 1, seconds: sec }));
      expect(Math.abs(m - ce)).toBeLessThan(4 * Math.hypot(se, ceSd) + 0.01 * ce);
    }, 600_000);
  });
}
