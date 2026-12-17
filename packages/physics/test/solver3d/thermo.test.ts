import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as T from "../../src/solver3d/thermo.js";
import { lognormalBins } from "../../src/solver3d/parcels.js";

const F = JSON.parse(readFileSync(new URL("./fixtures/thermo.json", import.meta.url), "utf8")) as Record<string, number[]>;
const rel = (a: number, b: number) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-300);

describe("solver3d thermo port against stonelab.spray_tower", () => {
  const n = F.a!.length;
  it("saturation, properties, Kelvin-Thomson", () => {
    for (let i = 0; i < n; i++) {
      expect(rel(T.pSat(F.Tg![i]!), F.psat![i]!)).toBeLessThan(1e-12);
      expect(rel(T.dpSatdT(F.Tg![i]!), F.dpsat![i]!)).toBeLessThan(1e-5); // analytic vs the Python's central difference
      expect(rel(T.rhoDry(F.Tg![i]!, F.w![i]!), F.rho_dry![i]!)).toBeLessThan(1e-12);
      expect(rel(T.vaporDiffusivity(F.Tg![i]!), F.Dv![i]!)).toBeLessThan(1e-12);
      expect(rel(T.kelvinThomson(F.a![i]!, F.q![i]!, F.Td![i]!), F.kt![i]!)).toBeLessThan(1e-12);
    }
  });
  it("transfer numbers, drop rates, wet bulb, Abramzon-Sirignano, conduction lag", () => {
    for (let i = 0; i < n; i++) {
      const [nu, sh] = T.transferNumbers(F.a![i]!, F.vrel![i]!, F.rho_g![i]!);
      expect(rel(nu, F.nu![i]!)).toBeLessThan(1e-12);
      expect(rel(sh, F.sh![i]!)).toBeLessThan(1e-12);
      const [md, qc] = T.dropRates(F.a![i]!, F.q![i]!, F.Td![i]!, F.Tg![i]!, F.w![i]!, nu, sh);
      expect(rel(md, F.md![i]!)).toBeLessThan(1e-10);
      expect(rel(qc, F.qc![i]!)).toBeLessThan(1e-10);
      expect(Math.abs(T.wetBulb(F.a![i]!, F.q![i]!, F.Tg![i]!, F.w![i]!, nu, sh) - F.Twb![i]!)).toBeLessThan(1e-6);
      const [nuA, shA, chi] = T.filmAS(F.a![i]!, F.q![i]!, F.vrel![i]!, F.rho_g![i]!, F.Td![i]!, F.Tg![i]!, F.w![i]!, nu, sh);
      expect(rel(nuA, F.nuA![i]!)).toBeLessThan(1e-9);
      expect(rel(shA, F.shA![i]!)).toBeLessThan(1e-9);
      expect(rel(chi, F.chi![i]!)).toBeLessThan(1e-9);
      expect(rel(T.conductionLag(F.Bi![i]!), F.lag![i]!)).toBeLessThan(1e-12);
    }
  });
  it("mist: Cunningham, settling, thermophoresis, Wood deposition, scavenging efficiency", () => {
    for (let i = 0; i < F.am!.length; i++) {
      expect(rel(T.cunningham(F.am![i]!), F.cunn![i]!)).toBeLessThan(1e-12);
      expect(rel(T.terminalVelocity(F.am![i]!), F.vt_m![i]!)).toBeLessThan(1e-10);
      expect(rel(T.thermophoreticK(F.am![i]!, F.lam![i]!), F.Kth![i]!)).toBeLessThan(1e-12);
      expect(rel(T.woodDeposition(F.am![i]!, F.ustar![i]!), F.vd![i]!)).toBeLessThan(1e-12);
      expect(rel(T.scavengeEfficiency(F.am![i]!, F.ac![i]!, F.vr![i]!, F.q2![i]!), F.e_sc![i]!)).toBeLessThan(1e-12);
    }
  });
  it("equal-mass log-normal spray classes", () => {
    lognormalBins(500e-6, 1.5, 5).forEach((d, k) => expect(rel(d, F.d_bins![k]!)).toBeLessThan(1e-8));
  });
});
