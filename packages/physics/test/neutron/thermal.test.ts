// The fast thermal tier (thermal.ts, the slab estimate of Sorbom et al. 2015 eqs. 30-33) against its own closed
// forms on an example build: Pappus wall area, channel and bulk energy balances, Dittus-Boelter film, slab conduction.
// The check against the paper's own numbers on its design lives with that device model, outside StoneLab.
import { describe, expect, it } from "vitest";
import { FLIBE, kInconel718, millerArea, vvThermal } from "../../src/neutron/index.js";

describe("VV thermal tier (closed forms)", () => {
  it("a circular torus's area is 4 pi^2 R0 a; elongation adds area", () => {
    expect(millerArea(4.5, 1.2, 1, 0) / (4 * Math.PI ** 2 * 4.5 * 1.2) - 1).toBeLessThan(1e-4);
    expect(millerArea(4.5, 1.2, 1.6, 0.4)).toBeGreaterThan(millerArea(4.5, 1.2, 1, 0));
  });

  it("closes the channel and bulk energy balances and the wall's film + conduction drops", () => {
    const heatingMW = { fw: 10, vv_in: 30, channel: 40, be: 60, vv_out: 20, blanket: 250 };
    const wallArea = millerArea(4.5, 1.2, 1.6, 0.4);
    const inp = { heatingMW, qPlasma: 0.2, wallArea, R0: 4.5, channelGap: 0.02, fwThick: 0.01, vvInThick: 0.015,
      channelVelocity: 2, tIn: 800, bulkMassFlow: 2000 };
    const r = vvThermal(inp);
    const f = FLIBE;
    const pVv = (10 + 30 + 40 + 60 + 20) * 1e6 + 0.2e6 * wallArea;
    const mdot = f.rho * 2 * 0.02 * 2 * Math.PI * 4.5;
    expect(r.channelMassFlow / mdot - 1).toBeLessThan(1e-12);
    // two poloidal halves share the VV heat
    expect(r.channelOutlet - 800).toBeCloseTo((0.5 * pVv) / (mdot * f.cp), 6);
    // the bulk carries everything (VV channels exhaust into the tank)
    expect(r.bulkOutlet - 800).toBeCloseTo((pVv + 250e6) / (2000 * f.cp), 6);
    // Dittus-Boelter on Dh = 2 gap
    const Re = (f.rho * 2 * 0.04) / f.mu, Pr = (f.mu * f.cp) / f.k;
    expect(r.Nu / (0.023 * Re ** 0.8 * Pr ** 0.4) - 1).toBeLessThan(1e-12);
    const q = 0.2e6 + (40e6) / wallArea;
    expect(r.wallHeatFlux / q - 1).toBeLessThan(1e-12);
    expect(r.dTFilm).toBeCloseTo(q / ((r.Nu * f.k) / 0.04), 9);
    // slab conduction at the layer's mean temperature (three fixed-point passes: within 1%)
    expect(Math.abs(r.dTVv / ((q * 0.015) / kInconel718(r.channelOutlet + r.dTFilm + r.dTVv / 2)) - 1)).toBeLessThan(0.01);
    expect(r.vvMax).toBeCloseTo(r.channelOutlet + r.dTFilm + r.dTVv, 9);
  });
});
