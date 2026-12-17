// Coupled n-gamma pieces on the CPU: the photon tracker's safe distance is a lower bound on
// the distance to the region boundary (it flies on the region's own cross section inside
// it), and on a pack with the photon extension the neutron histories are untouched by
// photons (same TBR to the bit), while the heating moves between layers.
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { BlanketGeometry, HistoryRng, OUTSIDE, parseNeutpack, transportReference } from "../../src/neutron/index.js";
import { dataPath } from "../data";

const NG = process.env.NEUTPACK_NG ?? dataPath("neutpack/VITAMIN-J-175_hist64_ng");

describe("photon safe distance", () => {
  for (const [label, params] of [["example", {}], ["thick VV, no Be", { vv_in_cm: 4, be_cm: 0 }], ["thin shield", { shield_in_cm: 20, fw_cm: 0.3 }]] as const) {
    it(`never reaches another region (${label})`, () => {
      const g = new BlanketGeometry(params);
      const rng = new HistoryRng(11, 0);
      let tested = 0;
      const bad: string[] = [];
      for (let i = 0; i < 20000; i++) {
        const R = g.coil.rmin * 0.5 + rng.next() * (g.coil.rmax - g.coil.rmin * 0.5);
        const Z = g.coil.zmin + rng.next() * (g.coil.zmax - g.coil.zmin);
        const reg = g.region(R, Z);
        if (reg === OUTSIDE) continue;
        const rho = g.safeDistance(R, Z, reg);
        if (rho <= 0) continue;
        tested++;
        // random 3-D directions from (R, 0, Z), out to the sphere
        for (let k = 0; k < 8; k++) {
          const mu = 2 * rng.next() - 1, ph = 2 * Math.PI * rng.next(), st = Math.sqrt(1 - mu * mu), t = rho * Math.cbrt(rng.next());
          const x = R + t * st * Math.cos(ph), y = t * st * Math.sin(ph), z = Z + t * mu;
          const r2 = g.region(Math.hypot(x, y), z);
          if (r2 !== reg) bad.push(`(${R.toFixed(2)}, ${Z.toFixed(2)}) reg ${reg} rho ${rho.toFixed(3)} -> reg ${r2} at ${t.toFixed(3)}`);
        }
      }
      expect(tested).toBeGreaterThan(5000);
      expect(bad.slice(0, 5)).toEqual([]);
    });
  }
});

describe.skipIf(!existsSync(`${NG}/manifest.json`))("coupled n-gamma, CPU reference", () => {
  it("leaves the neutron histories alone and moves heat between layers", () => {
    const bin = readFileSync(`${NG}/data.bin`);
    const pack = parseNeutpack(JSON.parse(readFileSync(`${NG}/manifest.json`, "utf8")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
    expect(pack.photon?.P).toBeGreaterThan(0);
    const g = new BlanketGeometry();
    const off = transportReference(pack, g, 4000, { seed: 3, photons: false });
    const on = transportReference(pack, g, 4000, { seed: 3 });
    expect(on.photons).toBe(true);
    expect(Array.from(on.tritium)).toEqual(Array.from(off.tritium));
    expect(on.fastTrackCoil).toBe(off.fastTrackCoil);
    const sum = (a: Float64Array) => a.reduce((x, y) => x + y, 0);
    // total coupled heating vs local x photon_factor: the same energy, redistributed (photon leakage aside)
    expect(Math.abs(sum(on.heatingEV) / sum(off.heatingEV) - 1)).toBeLessThan(0.03);
    expect(sum(on.photonHeatingEV) / sum(on.heatingEV)).toBeGreaterThan(0.15);
  }, 120_000);
});
