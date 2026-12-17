import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { Equilibrium, fluxTube, parseGeqdsk } from "../../src/magnetics";

describe("Equilibrium on an analytic circular field", () => {
  // psi = c r^2 / 2 about (R0, 0), F constant: field lines wind on circles with B/Bp constant on
  // each, so one poloidal turn has parallel length 2 pi r sqrt(c^2 r^2 + F^2) / (c r) exactly.
  const R0 = 3, c = 0.8, F = 12, n = 121;
  const r = Array.from({ length: n }, (_, i) => 1 + (4 * i) / (n - 1));
  const z = Array.from({ length: n }, (_, j) => -2 + (4 * j) / (n - 1));
  const psi = new Float64Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) psi[j * n + i] = (c * ((r[i] - R0) ** 2 + z[j] ** 2)) / 2;
  const ring = Array.from({ length: 64 }, (_, k) => (2 * Math.PI * k) / 64);
  const eq = new Equilibrium({
    r, z, psi, psiAxis: 0, psiBoundary: (c * 1.5 ** 2) / 2, axis: { R: R0 + 0.01, Z: 0.02 },
    fpol: new Float64Array(16).fill(F), wallR: ring.map((t) => R0 + 1.9 * Math.cos(t)), wallZ: ring.map((t) => 1.9 * Math.sin(t)),
  });
  it("finds the axis and the separatrix radius", () => {
    expect(eq.axis.R).toBeCloseTo(R0, 9);
    expect(eq.axis.Z).toBeCloseTo(0, 9);
    expect(eq.midplaneR()).toBeCloseTo(R0 + 1.5, 9);
  });
  it("traces one poloidal turn with the exact parallel length", () => {
    const rr = 1.2;
    const Lturn = (2 * Math.PI * rr * Math.hypot(c * rr, F)) / (c * rr);
    const tr = eq.trace(R0 + rr, 0, { maxLength: Lturn });
    const k = tr.L.length - 1;
    expect(tr.end).toBe("maxLength");
    expect(tr.R[k]).toBeCloseTo(R0 + rr, 6);
    expect(tr.Z[k]).toBeCloseTo(0, 6);
  });
});

describe("example double null (analytic Solov'ev, make_example_geqdsk.py)", () => {
  const text = readFileSync(fileURLToPath(new URL("./fixtures/geqdsk-example", import.meta.url)), "utf8");
  const g = parseGeqdsk(text);
  const eq = Equilibrium.fromGeqdsk(g);
  const xs = eq.xPoints();
  // By construction (Cerfon & Freidberg 2010): R0 4.5, a 1.2, kappa 1.6, delta 0.4; separatrix through
  // (R0 +/- a, 0) and X-points at (R0 (1 - 1.1 delta eps), +/-1.1 kappa a).
  it("parses the file", () => {
    expect(g.nw).toBe(129);
    expect(g.current).toBeCloseTo(-10e6, 0);
    expect(eq.psiScale).toBe(1);
  });
  it("finds the up-down symmetric X-points where the analytic solution puts them", () => {
    expect(xs.length).toBe(2);
    for (const x of xs) {
      expect(x.R).toBeCloseTo(4.5 - 1.1 * 0.4 * 1.2, 3);
      expect(Math.abs(x.Z)).toBeCloseTo(1.1 * 1.6 * 1.2, 3);
      expect(x.psiN).toBeCloseTo(1, 5);
    }
    expect(xs[0].Z * xs[1].Z).toBeLessThan(0);
    expect(eq.midplaneR()).toBeCloseTo(5.7, 4);
  });
  it("traces the 1 mm SOL field line past the X-point to the divertor target, symmetric with the upper", () => {
    const Rsep = eq.midplaneR();
    const lo = fluxTube(eq, eq.trace(Rsep + 1e-3, eq.axis.Z, { direction: -1 }), xs);
    const up = fluxTube(eq, eq.trace(Rsep + 1e-3, eq.axis.Z, { direction: 1 }), xs);
    expect(Math.abs(lo.length - up.length)).toBeLessThan(0.02);
    expect(lo.Z[lo.Z.length - 1]).toBeCloseTo(-2.4, 6); // the lower target plate
    const pass = lo.xPoints.find((x) => x.point.Z < 0)!;
    expect(pass.distance).toBeLessThan(0.3);
    expect(lo.length).toBeGreaterThan(pass.L);
  });
});

describe("gEQDSK flux convention (COCOS) detection", () => {
  const text = readFileSync(fileURLToPath(new URL("./fixtures/geqdsk-example", import.meta.url)), "utf8");
  it("reads psi-per-radian files unchanged and rescales files written with psi in Wb", () => {
    const g = parseGeqdsk(text);
    const a = Equilibrium.fromGeqdsk(g);
    expect(a.psiScale).toBe(1);
    const k = 2 * Math.PI;
    const w = { ...g, psirz: Float64Array.from(g.psirz, (x) => x * k), simag: g.simag * k, sibry: g.sibry * k };
    const b = Equilibrium.fromGeqdsk(w);
    expect(b.psiScale).toBeCloseTo(k, 12);
    const R = a.midplaneR() + 2e-3;
    expect(b.field(R, a.axis.Z).Bp).toBeCloseTo(a.field(R, a.axis.Z).Bp, 10);
    expect(b.psiN(R, a.axis.Z)).toBeCloseTo(a.psiN(R, a.axis.Z), 10);
  });
});
