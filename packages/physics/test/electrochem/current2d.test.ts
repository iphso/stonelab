import { describe, expect, it } from "vitest";
import {
  type Body, type Reaction, disc, gramsPerAmpHour, insideCircle, minimumSaltFraction,
  reactionRate, solveCell2D, solveSurfacePotential, wallOutside,
} from "../../src/electrochem";

const T = 973;
const rxn = (name: string, E0: number, i0: number, extra: Partial<Reaction> = {}): Reaction =>
  ({ name, n: 1, E0, i0, alphaA: 0.5, alphaC: 0.5, ...extra });

describe("kinetics", () => {
  it("Butler-Volmer with limiting currents saturates at the limits and inverts", () => {
    const r = rxn("x", 0, 10, { LR: 500, LO: 200 });
    expect(reactionRate(r, 5, T).j).toBeCloseTo(500, 6);
    expect(reactionRate(r, -5, T).j).toBeCloseTo(-200, 6);
    expect(reactionRate(r, 0, T).j).toBe(0);
    const dV = solveSurfacePotential([r], 123, T);
    expect(reactionRate(r, dV, T).j).toBeCloseTo(123, 8);
    expect(Number.isNaN(solveSurfacePotential([r], 600, T))).toBe(true);
    // analytic derivative
    const e = 0.031, d = 1e-6;
    const num = (reactionRate(r, e + d, T).j - reactionRate(r, e - d, T).j) / (2 * d);
    expect(reactionRate(r, e, T).dj).toBeCloseTo(num, 4);
  });

  it("an absent product self-limits at the Nernst rate; a pure-phase cap is continuous", () => {
    const fe = rxn("Fe -> Fe2+", -1.2, 5000, { n: 2, alphaA: 1, alphaC: 1, aO: 0, LO: 2000 });
    const f = 96485.33212 / (8.314462618 * T);
    for (const eps of [-0.6, -0.9]) expect(reactionRate(fe, -1.2 + eps, T).j / (2000 * Math.exp(2 * f * eps))).toBeCloseTo(1, 3);
    const re = rxn("RE on Fe", -3.0, 5000, { n: 3, aR: 0, LR: 0.01, capR: true });
    // the switch happens where the surface activity reaches 1: j there is -LR (as aR_s = -j / LR)
    let lo = -4, hi = -2.5;
    for (let k = 0; k < 100; k++) { const m = 0.5 * (lo + hi); if (-reactionRate(re, m, T).j / 0.01 > 1) lo = m; else hi = m; }
    const below = reactionRate(re, lo - 1e-9, T).j, above = reactionRate(re, hi + 1e-9, T).j;
    expect(Math.abs(below - above)).toBeLessThan(1e-4);
  });

  it("Faraday yields: Dy(III) 2.02 g/Ah, Nd(III) 1.79 g/Ah; 2.5 g/Ah Dy needs >= 19 % salt", () => {
    expect(gramsPerAmpHour("Dy", 3)).toBeCloseTo(2.0206, 3);
    expect(gramsPerAmpHour("Nd", 3)).toBeCloseTo(1.7937, 3);
    expect(minimumSaltFraction(2.5, gramsPerAmpHour("Dy", 3))).toBeCloseTo(0.1918, 3);
  });
});

/** Concentric cell: rod cathode radius a on the axis, crucible wall anode at R. Exact: the bath
 * drop is I ln(R/a) / (2 pi kappa), and each surface carries I / (2 pi r) -- one scalar equation in I. */
function concentricExact(a: number, R: number, kappa: number, an: Reaction, ca: Reaction, Va: number, Vc: number): number {
  const drop = (I: number) => {
    const dVa = solveSurfacePotential([an], I / (2 * Math.PI * R), T);
    const dVc = solveSurfacePotential([ca], -I / (2 * Math.PI * a), T);
    return dVa - dVc + (I * Math.log(R / a)) / (2 * Math.PI * kappa) - (Va - Vc);
  };
  let lo = 0, hi = 1e7;
  for (let k = 0; k < 200; k++) { const m = 0.5 * (lo + hi); if (drop(m) > 0) hi = m; else lo = m; }
  return 0.5 * (lo + hi);
}

describe("current2d", () => {
  const a = 0.003175, R = 0.03175, kappa = 200;
  const an = rxn("Cl2 evolution", 0, 2000);
  const ca = rxn("RE deposition", -3.0, 5000, { n: 3 });
  const Va = 0.35, Vc = -3.4;

  const concentric = (h: number) => solveCell2D({
    container: insideCircle(0, 0, R + 4 * h), bounds: [-R - 2 * h, -R - 2 * h, R + 2 * h, R + 2 * h], h, kappa, T,
    bodies: [
      { name: "cathode", sdf: disc(0, 0, a), surface: [ca], drive: { kind: "potential", V: Vc } },
      { name: "anode", sdf: wallOutside(0, 0, R), surface: [an], drive: { kind: "potential", V: Va } },
    ],
  });

  it("concentric cylinders with nonlinear kinetics match the exact solution, converging with h", () => {
    const exact = concentricExact(a, R, kappa, an, ca, Va, Vc);
    const errs: number[] = [];
    for (const h of [0.0008, 0.0004]) {
      const r = concentric(h);
      expect(r.converged).toBe(true);
      const [cath, anode] = r.bodies;
      // charge conservation
      expect(Math.abs(cath.I + anode.I) / anode.I).toBeLessThan(1e-8);
      // wetted perimeters from the face weights
      expect(cath.perimeter / (2 * Math.PI * a)).toBeCloseTo(1, 1);
      expect(anode.perimeter / (2 * Math.PI * R)).toBeCloseTo(1, 1);
      errs.push(Math.abs(anode.I / exact - 1));
    }
    expect(errs[1]).toBeLessThan(0.02);
    expect(errs[1]).toBeLessThan(errs[0]);
  });

  it("two rods in a large insulating disc: the line-source resistance with images", () => {
    const fast = (E: number) => rxn("fast", E, 1e9);
    const d = 0.03175, Rb = 0.06, h = 0.0005, dV = 1;
    const r = solveCell2D({
      container: insideCircle(0, 0, Rb), bounds: [-Rb, -Rb, Rb, Rb], h, kappa, T,
      bodies: [
        { name: "A", sdf: disc(d / 2, 0, a), surface: [fast(0)], drive: { kind: "potential", V: dV } },
        { name: "C", sdf: disc(-d / 2, 0, a), surface: [fast(0)], drive: { kind: "potential", V: 0 } },
      ],
    });
    const s = d / 2;
    const exactI = (Math.PI * kappa * dV) / (Math.acosh(d / (2 * a)) + Math.log((Rb * Rb + s * s) / (Rb * Rb - s * s)));
    expect(r.bodies[0].I / exactI).toBeGreaterThan(0.97);
    expect(r.bodies[0].I / exactI).toBeLessThan(1.03);
  });

  it("a floating Fe ladle: off below its reaction threshold, bipolar above it between the electrodes, shielded behind the cathode", () => {
    // Fe ladle: it can dissolve (Fe -> Fe2+, E0 -1.2 V on the Cl2 scale; no Fe2+ in the bath) on its
    // anode-facing side and plate RE (E0 -3.0 V; no RE on it yet, pure RE nucleates at a_RE = 1) on
    // its cathode-facing side: it conducts only once the bath drop across it passes ~1.8 V.
    const feLadle: Reaction[] = [
      rxn("Fe dissolution", -1.2, 5000, { n: 2, alphaA: 1, alphaC: 1, aO: 0, LO: 2000 }),
      rxn("RE deposition on Fe", -3.0, 5000, { n: 3, aR: 0, LR: 0.01, capR: true }),
    ];
    // control: a ladle wetted by product metal (RE deposits and redissolves): no threshold
    const reLadle: Reaction[] = [rxn("RE deposition/dissolution", -3.0, 5000, { n: 3 })];
    const run = (lx: number, surface: Reaction[], Vcell: number) => {
      const Rc = 0.0572, h = 0.0008;
      const bodies: Body[] = [
        { name: "anode", sdf: disc(0.019, 0, 0.0048), surface: [an], drive: { kind: "potential", V: 0 } },
        { name: "cathode", sdf: disc(-0.019, 0, 0.0032), surface: [ca], drive: { kind: "potential", V: -Vcell } },
        { name: "ladle", sdf: disc(lx, 0, 0.004), surface, drive: { kind: "floating" } },
      ];
      return solveCell2D({ container: insideCircle(0, 0, Rc), bounds: [-Rc, -Rc, Rc, Rc], h, kappa: 150, T, bodies });
    };
    const bip = (r: ReturnType<typeof run>) => r.bodies[2].Ia / r.bodies[0].I;
    const runs = {
      fe4Between: run(0, feLadle, 4), fe8Between: run(0, feLadle, 8), fe8Behind: run(-0.040, feLadle, 8),
      reBetween: run(0, reLadle, 4), reBehind: run(-0.040, reLadle, 4),
    };
    for (const r of Object.values(runs)) {
      expect(r.converged).toBe(true);
      expect(Math.abs(r.bodies[2].I)).toBeLessThan(1e-6 * Math.abs(r.bodies[0].I));   // floating: no net current
    }
    // no threshold: the ladle between the electrodes carries a real share, much less behind the cathode
    expect(bip(runs.reBetween)).toBeGreaterThan(0.05);
    expect(bip(runs.reBehind)).toBeLessThan(0.25 * bip(runs.reBetween));
    // threshold: off at 4 V (no zero-field corrosion either), on at 8 V between, still off behind
    expect(bip(runs.fe4Between)).toBeLessThan(1e-7);
    expect(bip(runs.fe8Between)).toBeGreaterThan(1e-5);
    expect(bip(runs.fe8Behind)).toBeLessThan(1e-3 * bip(runs.fe8Between));
  });
});
