// Coupled n-gamma on the GPU. (1) Against the CPU reference on the same pack, geometry,
// seed and histories: the photon stream forks off the neutron's, so twins track each other
// until f32 rounding parts them; TBR is untouched by photons to the bit. (2) The safe-step
// photon tracker (local majorant inside the safe sphere) against plain global-majorant delta
// tracking (photonKappa = 1e30) in the tokamak, the tokamak with ports, and the conformal 3-D
// geometry (no CPU reference there): the same expected heating per layer, within 4 standard
// errors over independent seeds.
// Needs the photon-extended neutpack VITAMIN-J-175_hist64_ng (from export_photon.py): $NEUTPACK_NG,
// else $STONELAB_DATA/neutpack/VITAMIN-J-175_hist64_ng.
import { existsSync, readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { BlanketGeometry, ConformalGeometry, GpuTransport, millerSurface, parseNeutpack, REGIONS, transportReference, type Neutpack, type PortSpec } from "../../../src/neutron/index.js";
import { dataPath } from "../../data";

const NG = process.env.NEUTPACK_NG ?? dataPath("neutpack/VITAMIN-J-175_hist64_ng");
const LAYERS = ["fw", "vv_in", "channel", "be", "vv_out", "blanket"] as const;
let device: GPUDevice, pack: Neutpack;
const idx = (r: string) => REGIONS.indexOf(r as (typeof REGIONS)[number]);

describe.skipIf(!existsSync(`${NG}/manifest.json`))("coupled n-gamma transport, GPU", () => {
  beforeAll(async () => {
    ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
    const bin = readFileSync(`${NG}/data.bin`);
    pack = parseNeutpack(JSON.parse(readFileSync(`${NG}/manifest.json`, "utf8")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
  });

  it("tracks the CPU reference; photons leave the neutrons alone", async () => {
    const geom = new BlanketGeometry(), N = 40000;
    const cpu = transportReference(pack, geom, N, { seed: 7 });
    expect(cpu.photons).toBe(true);
    const on = new GpuTransport(device, pack, geom, undefined, 4096, 2);
    const off = new GpuTransport(device, pack, geom, undefined, 4096, 2, undefined, null, { photons: false });
    expect(on.photons).toBe(true);
    const a = await on.run(N, 7), b = await off.run(N, 7);
    on.destroy(); off.destroy();
    expect(Array.from(a.tritium)).toEqual(Array.from(b.tritium));
    expect(a.fastTrackCoil).toBe(b.fastTrackCoil);
    const ratio = Object.fromEntries(REGIONS.map((r, i) => [r, cpu.heatingEV[i]! > 0 ? [a.heatingEV[i]! / cpu.heatingEV[i]!, a.photonHeatingEV[i]! / cpu.photonHeatingEV[i]!] : null]));
    console.log(JSON.stringify(ratio));
    for (const r of [...LAYERS, "tank", "shield"]) {
      const [h, p] = ratio[r]!;
      const tol = r === "tank" || r === "shield" ? 0.05 : 0.01;
      expect(Math.abs(h! - 1)).toBeLessThan(tol);
      expect(Math.abs(p! - 1)).toBeLessThan(tol);
    }
  }, 300_000);

  const cases: [string, () => Promise<BlanketGeometry | ConformalGeometry>, PortSpec | null][] = [
    ["tokamak", async () => new BlanketGeometry(), null],
    ["tokamak + 4 ports", async () => new BlanketGeometry(), { n: 4, width_cm: 150, height_cm: 150 }],
    ["conformal", async () => ConformalGeometry.build(device, millerSurface(450, 120, 1.6, 0.4), {}, { gridCm: 2 }), null],
  ];
  for (const [label, mk, ports] of cases) {
    it(`safe-step tracking = global-majorant tracking (${label})`, async () => {
      const geom = await mk();
      const runs = async (kappa: number) => {
        const tr = new GpuTransport(device, pack, geom, undefined, 1 << 15, 2, undefined, null, { ports, photonKappa: kappa });
        const out: Float64Array[] = [];
        const t0 = performance.now();
        for (let k = 0; k < 8; k++) out.push((await tr.run(1 << 15, 100 + k, undefined, false)).photonHeatingEV);
        tr.destroy();
        return { out, sec: (performance.now() - t0) / 1000 };
      };
      const fast = await runs(2), slow = await runs(1e30);
      const st = (o: Float64Array[], i: number) => {
        const v = o.map((x) => x[i]!), m = v.reduce((a, x) => a + x, 0) / v.length;
        return [m, Math.sqrt(v.reduce((a, x) => a + (x - m) ** 2, 0) / (v.length - 1) / v.length)] as const;
      };
      const rows: string[] = [];
      for (const r of [...LAYERS, "tank", "shield"]) {
        const [a, sa] = st(fast.out, idx(r)), [b, sb] = st(slow.out, idx(r));
        rows.push(`${r} ${(a / b).toFixed(4)} (${(Math.abs(a - b) / Math.hypot(sa, sb)).toFixed(1)} sd)`);
        expect(Math.abs(a - b)).toBeLessThan(4 * Math.hypot(sa, sb) + 1e-3 * b);
      }
      console.log(label, `safe-step ${fast.sec.toFixed(2)} s, global ${slow.sec.toFixed(2)} s:`, rows.join(", "));
    }, 600_000);
  }
});
