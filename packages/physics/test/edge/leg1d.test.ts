import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D, balanceProblems } from "../../src/edge";
import { E_CHARGE, KAPPA_E0 } from "../../src/plasma";

const H = new HydrogenRates(JSON.parse(readFileSync(fileURLToPath(new URL("../plasma/fixtures/rates_deuterium.json", import.meta.url)), "utf8")));

describe("Leg1D (SD1D-class divertor leg)", () => {
  // Sheath-limited-to-high-recycling case: cheap (~1-2 s) and exercises every term but impurities.
  const leg = new Leg1D({ length: 120, nCells: 80, qUpstream: 1e9, nUpstream: 3e19, hydrogen: H });
  const run = leg.solve();
  const d = leg.diagnostics();
  const P = leg.profile();

  it("reaches steady state", () => {
    expect(run.converged).toBe(true);
  });
  it("passes the physical power-balance checks", () => {
    expect(balanceProblems(d)).toEqual([]);
  });
  it("neutral exchange never heats the plasma (no fixed-T_n heat bath)", () => {
    // Everything in sources().energy except the explicit sinks is CX / ionised-neutral / recombination
    // exchange. An ionised neutral may bring at most the local thermal energy (1.5 T per ionisation);
    // anything more is energy from nowhere -- at every temperature, including below T_n.
    const eIz = 13.6 * E_CHARGE;
    for (const T of [0.2, 0.5, 1, 2, 2.9, 3.5, 5, 10, 50]) {
      const s = leg.sources(1e20, 1e3, T, 1e19);
      const exchange = s.energy + s.pZ + s.pH + eIz * s.sIz - 1.5 * T * E_CHARGE * s.sIz;
      expect(exchange, `T = ${T} eV`).toBeLessThanOrEqual(0);
    }
  });
  it("conserves particles and energy to solver tolerance", () => {
    expect(Math.abs(d.particleResidual)).toBeLessThan(1e-8);
    expect(Math.abs(d.balance.residual) / d.balance.in).toBeLessThan(1e-6);
  });
  it("holds the upstream density and has Bohm outflow at the target", () => {
    expect(P.n[0] / 3e19).toBeCloseTo(1, 4);
    for (let i = 0; i < leg.n; i++) expect(P.v[i]).toBeGreaterThan(0);
    const cs = Math.sqrt((2 * d.targetTemp * E_CHARGE) / leg.mi);
    expect(d.targetFlux / (d.targetDensity * cs)).toBeCloseTo(1, 6);
  });
  it("matches the two-point conduction relation upstream within the convective share", () => {
    const L = 120, q = 1e9;
    const Tu2pm = (d.targetTemp ** 3.5 + (3.5 * q * L) / KAPPA_E0) ** (2 / 7);
    expect(Math.abs(d.upstreamTemp / Tu2pm - 1)).toBeLessThan(0.02);
  });
  it("open divertor: escaping neutrals close the particle balance and thin the target", () => {
    const open = new Leg1D({ length: 120, nCells: 80, qUpstream: 1e9, nUpstream: 3e19, hydrogen: H, neutralEscape: { width: () => 0.05 } });
    expect(open.solve().converged).toBe(true);
    const o = open.diagnostics();
    expect(o.neutralEscaped).toBeGreaterThan(0);
    expect(Math.abs(o.particleResidual)).toBeLessThan(1e-6);
    expect(balanceProblems(o)).toEqual([]);
    expect(o.targetDensity).toBeLessThan(d.targetDensity);
  });

  it("solves a leg heated by an external source with q_u ~ 0 (Hermes-style; admissibility cap counts it)", () => {
    const q = 5e7, Lx = 10;
    const leg = new Leg1D({ length: 30, nCells: 80, gridPacking: 0.6, qUpstream: q * 1e-4, nUpstream: 1.5e19, hydrogen: H, recycling: 0.99, neutralTemp: 3.5, twoTemperature: true, sheathModel: "kinetic", external: { energy: (s) => (s < Lx ? (q * (1 - 1e-4)) / Lx : 0) } });
    expect(leg.solve({ maxSteps: 20000 }).converged).toBe(true);
    const P = leg.profile();
    expect(P.Ti[0]).toBeGreaterThan(80); // ions far above a cap built from q_u alone (~77 eV)
    expect(balanceProblems(leg.diagnostics())).toEqual([]);
  });

  it("fuel-only upstream pin: n_sep is a floor, nothing is removed upstream, the balance closes", () => {
    // An open tube refuelled from a neutral reservoir: with the two-sided pin part of the plasma made
    // in the leg flows back and is removed upstream; fuel-only makes the midplane a stagnation point.
    const mk = (pin: "two-sided" | "fuel-only") => {
      const leg = new Leg1D({ length: 120, nCells: 80, qUpstream: 1e9, nUpstream: 3e19, hydrogen: H, upstreamPin: pin, neutralEscape: { width: () => 0.01, background: 3e17 } });
      return { leg, r: leg.solve({ maxSteps: 20000 }) };
    };
    const two = mk("two-sided"), fuel = mk("fuel-only");
    expect(two.r.converged && fuel.r.converged).toBe(true);
    const P = fuel.leg.profile(), d = fuel.leg.diagnostics();
    expect(P.n[0]).toBeGreaterThanOrEqual(0.99 * 3e19);
    expect(Math.abs(d.balance.upstreamSink ?? 0)).toBe(0);
    expect(balanceProblems(d)).toEqual([]);
    // the two-sided pin removes ~half the input upstream here: an artificial heat pump, now flagged
    expect(balanceProblems(two.leg.diagnostics()).some((m) => m.startsWith("upstream pin removes"))).toBe(true);
  });

  describe("two-temperature mode", () => {
    const base = { length: 120, nCells: 80, qUpstream: 1e9, nUpstream: 3e19, hydrogen: H };
    it("collapses onto the single-temperature model when equipartition is very strong", () => {
      // lnL 1e7: equipartition far faster than transport (lnL 1e5 still leaves ~5 % at the upstream
      // cell, where half of q enters the ions, which barely conduct)
      const two = new Leg1D({ ...base, twoTemperature: true, coulombLog: 1e7 });
      expect(two.solve().converged).toBe(true);
      const t = two.diagnostics();
      expect(Math.abs(t.upstreamIonTemp / t.upstreamTemp - 1)).toBeLessThan(0.01);
      // the remaining difference is ion conduction (kappa_i/kappa_e ~ 2.5 %), absent in single-T mode
      expect(Math.abs(t.upstreamTemp / d.upstreamTemp - 1)).toBeLessThan(0.015);
      expect(Math.abs(t.targetTemp / d.targetTemp - 1)).toBeLessThan(0.03);
      expect(Math.abs(t.targetFlux / d.targetFlux - 1)).toBeLessThan(0.03);
    });
    it("closes the power balance and heats ions above electrons when they take half the power", () => {
      const two = new Leg1D({ ...base, twoTemperature: true });
      expect(two.solve().converged).toBe(true);
      const t = two.diagnostics();
      expect(balanceProblems(t)).toEqual([]);
      expect(Math.abs(t.particleResidual)).toBeLessThan(1e-6);
      expect(t.upstreamIonTemp).toBeGreaterThan(1.3 * t.upstreamTemp);
    });
  });

  it("time-accurate march (tEnd) lands exactly on tEnd and splits additively", () => {
    const mk = () => new Leg1D({ length: 30, nCells: 40, qUpstream: 2e8, nUpstream: 3e19, hydrogen: H });
    const a = mk(), b = mk();
    const r = a.solve({ dt0: 1e-6, dtMax: 2.5e-5, tEnd: 1e-4, maxSteps: 2000 });
    expect(r.t).toBeCloseTo(1e-4, 12);
    // two halves of 5e-5 give (nearly) the same state as one march of 1e-4: it is physical time
    a.solve({ dt0: 1e-6, dtMax: 2.5e-5, tEnd: 1e-4, maxSteps: 2000 });
    for (let k = 0; k < 4; k++) b.solve({ dt0: 1e-6, dtMax: 2.5e-5, tEnd: 5e-5, maxSteps: 2000 });
    const Ta = a.profile().T, Tb = b.profile().T;
    for (let i = 0; i < Ta.length; i++) expect(Math.abs(Ta[i] / Tb[i] - 1)).toBeLessThan(0.05);
  });

  describe("momentum books", () => {
    for (const twoTemperature of [false, true]) for (const sheathFlux of ["ghost", "consistent"] as const) {
      it(`equal m_i x integral of d(nv)/dt at an unsteady state (${twoTemperature ? "2-T" : "1-T"}, ${sheathFlux} sheath, flared area, external momentum)`, () => {
        const l = new Leg1D({ length: 30, nCells: 40, qUpstream: 3e8, nUpstream: 3e19, hydrogen: H, sheathFlux, area: (s) => 1 + (s / 30) ** 2, ...(twoTemperature ? { twoTemperature, sheathModel: "kinetic" as const } : {}),
          external: { momentum: (s, n, _T, v) => -1e-3 * n * v * (s > 20 ? 1 : 0) } });
        l.solve({ maxSteps: 25 });
        const out = new Float64Array(l.u.length);
        l.rhs(l.u, out);
        let m = 0;
        for (let i = 0; i < l.n; i++) m += (l.mi * out[i * l.nv + 1] * l.Ac[i] * l.ds[i]) / l.Af[0];
        const b = l.diagnostics().momentum;
        expect(Math.abs(b.residual - m) / (Math.abs(b.upstream) + Math.abs(b.target))).toBeLessThan(1e-10);
        expect(Math.abs(b.mirror)).toBeGreaterThan(0);
        expect(Math.abs(b.external)).toBeGreaterThan(0);
      });
    }
  });

});
