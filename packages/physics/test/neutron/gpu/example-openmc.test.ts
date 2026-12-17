// The GPU transport on the example blanket against OpenMC CE runs of the same model (fixtures/example_openmc.json,
// validation/neutron_example/run.py), on the pack made from those runs ($STONELAB_DATA/blanket/example/neutpack/
// example_VITAMIN-J-175_hist64_ng; skipped without it): TBR, coupled n-gamma heating per layer, the TF-face fast
// fluence and the deep-shield spectra. Tolerances: 4 combined standard errors plus the systematic floor the
// multigroup tier is known to carry (agreement.json, scripts/neutron/example-openmc.ts, has the full table).
import { existsSync, readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { BlanketGeometry, GpuTransport, parseNeutpack, REGIONS, type Neutpack } from "../../../src/neutron/index.js";
import { dataPath } from "../../data";

const NG = dataPath("blanket/example/neutpack/example_VITAMIN-J-175_hist64_ng");
const fx = JSON.parse(readFileSync(new URL("../fixtures/example_openmc.json", import.meta.url), "utf8"));
const idx = (r: string) => REGIONS.indexOf(r as (typeof REGIONS)[number]);
const eVtoMW = (fx.neutrons_per_s * 1.602176634e-19) / 1e6;
const edges: number[] = fx.group_edges_eV, G = edges.length - 1;
const fastG = (g: number) => edges[G - 1 - g]! >= 0.1e6;
const stat = (v: number[]) => {
  const m = v.reduce((a, x) => a + x, 0) / v.length;
  return [m, Math.sqrt(v.reduce((a, x) => a + (x - m) ** 2, 0) / (v.length - 1) / v.length)] as const;
};
// [layer, systematic floor (relative)]
const HEAT_TOL: [string, number][] = [["fw", 0.015], ["vv_in", 0.01], ["channel", 0.01], ["be", 0.01], ["vv_out", 0.01], ["blanket", 0.01], ["tank", 0.06], ["shield", 0.05]];

describe.skipIf(!existsSync(`${NG}/manifest.json`))("example blanket: GPU vs OpenMC CE", () => {
  let device: GPUDevice, pack: Neutpack;
  const SEEDS = 6, N = 500_000;
  const runs: { heat: number[]; tbr: number; tf: number; spec: Float64Array }[] = [];
  beforeAll(async () => {
    ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
    const bin = readFileSync(`${NG}/data.bin`);
    pack = parseNeutpack(JSON.parse(readFileSync(`${NG}/manifest.json`, "utf8")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
    const geom = new BlanketGeometry();
    const tr = new GpuTransport(device, pack, geom, undefined, 1 << 17, 2, undefined, null, { spectra: { r0: geom.coil.rmin, h: 5, n: 1 } });
    for (let k = 0; k < SEEDS; k++) {
      const t = await tr.run(N, 500 + k, undefined, false);
      runs.push({ heat: Array.from(t.heatingEV, (h) => h * eVtoMW), tbr: t.tritium[idx("channel")]! + t.tritium[idx("blanket")]!, tf: t.fastTrackCoil, spec: t.spectra! });
    }
    tr.destroy();
  }, 600_000);

  it("TBR", () => {
    const [m, se] = stat(runs.map((r) => r.tbr)), [o, os] = fx.coupled.TBR;
    console.log("TBR", m, se, o, os, m / o - 1);
    expect(Math.abs(m - o)).toBeLessThan(4 * Math.hypot(se, os) + 0.003 * o);
  });

  it("coupled n-gamma heating per layer", () => {
    const rows: Record<string, number> = {};
    for (const [r, floor] of HEAT_TOL) {
      const [m, se] = stat(runs.map((x) => x.heat[idx(r)]!)), [o, os] = fx.coupled.heating_MW[r];
      rows[r] = m / o - 1;
      expect(Math.abs(m - o)).toBeLessThan(4 * Math.hypot(se, os) + floor * o);
    }
    console.log(JSON.stringify(rows));
  });

  it("TF-face fast fluence and the tank-wall and shield fast flux", () => {
    const tf = fx.ce.tf_face;
    let o = 0, ov = 0;
    for (let g = 0; g < G; g++) if (fastG(g)) { o += tf.flux_cm_per_src[g]; ov += (tf.flux_cm_per_src[g] * tf.rel_sd[g]) ** 2; }
    const [m, se] = stat(runs.map((r) => r.tf));
    console.log("TF face fast", m, se, o, Math.sqrt(ov), m / o - 1);
    expect(Math.abs(m - o)).toBeLessThan(4 * Math.hypot(se, Math.sqrt(ov)) + 0.1 * o);
    // spectra rows 1..2: tank wall, shield. The coil pack as a whole is ~40% low (its constants are the fill
    // run's in every group, the design run left it under-sampled); the TF face, its plasma side, is not.
    ["tank", "shield"].forEach((c, k) => {
      const f = fx.ce.flux_cm_per_src[c] as number[], rel = fx.ce.flux_rel_sd[c] as number[];
      let oc = 0, ocv = 0;
      for (let g = 0; g < G; g++) if (fastG(g)) { oc += f[g]!; ocv += (f[g]! * rel[g]!) ** 2; }
      const [mc, sc] = stat(runs.map((r) => { let s = 0; for (let g = 0; g < G; g++) if (fastG(g)) s += r.spec[(k + 1) * G + g]!; return s; }));
      console.log(c, "fast", mc / oc - 1);
      expect(Math.abs(mc - oc)).toBeLessThan(4 * Math.hypot(sc, Math.sqrt(ocv)) + 0.1 * oc);
    });
  });
});
