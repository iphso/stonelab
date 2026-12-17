import { describe, expect, it } from "vitest";
import { offsetPolygon, revolvedVolume, damageVolumes, damageFromRates, parseDamageSidecar, BlanketGeometry, DEFAULT_FILL, REGIONS } from "../../src/neutron/index.js";

describe("vessel damage geometry", () => {
  it("revolves a rectangle exactly and offsets it mitred, either winding", () => {
    const sq = Float64Array.from([200, -10, 220, -10, 220, 10, 200, 10]); // CCW in (R, Z)
    const vol = (r0: number, r1: number, h: number) => Math.PI * (r1 * r1 - r0 * r0) * h;
    expect(revolvedVolume(sq)).toBeCloseTo(vol(200, 220, 20), 6);
    for (const p of [sq, Float64Array.from([200, 10, 220, 10, 220, -10, 200, -10])]) {
      expect(revolvedVolume(offsetPolygon(p, 1))).toBeCloseTo(vol(199, 221, 22), 6);
    }
  });

  it("converts rates with NRT 0.8/(2 Ed)", () => {
    const cell = { sig_damage: [1], sig_he: [1], atom_density: 8e22, Ed_eV: 40 };
    const side = parseDamageSidecar({ format_version: 1, G: 1, vv_in_peak_over_avg: 1.2, vv_in_peak_over_avg_He: 1.3,
      vv_in_peak_sector_deg: [350, 360], vv_in_plasma_side_over_avg: 1.05, cells: { vv_in: cell }, ce: {} });
    const geom = new BlanketGeometry();
    const d = new Float64Array(REGIONS.length), h = new Float64Array(REGIONS.length);
    d[2] = 1e4; h[2] = 1e-3;
    const out = damageFromRates(d, h, side, geom, 1e20, DEFAULT_FILL);
    const NV = 8e22 * damageVolumes(geom).vv_in!;
    expect(out.layers.vv_in!.dpaPerFpy).toBeCloseTo((0.01 * 1e4 * 1e20 * 3.15576e7) / NV, 10);
    expect(out.vvInPeakHeAppmPerFpy).toBeCloseTo(1.3 * (1e6 * 1e-3 * 1e20 * 3.15576e7) / NV, 8);
  });
});
