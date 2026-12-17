import { describe, expect, it } from "vitest";
import { polygon } from "../../src/numeric";
import { NeutralGrid2D } from "../../src/neutrals";

/** Modified Bessel K0 (Abramowitz & Stegun 9.8.1, 9.8.5, 9.8.6). */
function besselK0(x: number): number {
  if (x <= 2) {
    const t = (x / 3.75) ** 2;
    const I0 = 1 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))));
    const y = (x / 2) ** 2;
    return -Math.log(x / 2) * I0 - 0.57721566 + y * (0.4227842 + y * (0.23069756 + y * (0.0348859 + y * (0.00262698 + y * (0.0001075 + y * 0.0000074)))));
  }
  const y = 2 / x;
  return (Math.exp(-x) / Math.sqrt(x)) * (1.25331414 + y * (-0.07832358 + y * (0.02189568 + y * (-0.01062446 + y * (0.00587872 + y * (-0.0025154 + y * 0.00053208))))));
}

const box = (R0: number, Z0: number, w: number) => polygon([R0, R0 + w, R0 + w, R0], [Z0, Z0, Z0 + w, Z0 + w]);

describe("2-D diffusive neutrals", () => {
  it("matches the analytic line-source solution n = q/(2 pi D) K0(r / l) in an absorbing medium", () => {
    const R0 = 100, w = 2, nC = 201;
    const g = new NeutralGrid2D({ R0, R1: R0 + w, Z0: -1, Z1: 1, nR: nC, nZ: nC, wall: box(R0, -1, w) });
    const N = nC * nC, D = 1, k = 100, ell = Math.sqrt(D / k);
    const S = new Float64Array(N), centre = g.cellAt(R0 + 1, 0);
    const Sc = 1e20; S[centre] = Sc;
    const sol = g.solve({ D: new Float64Array(N).fill(D), k: new Float64Array(N).fill(k), S, vbar: 1e4 });
    const q = Sc * g.dR * g.dZ; // source per unit toroidal length
    const ic = Math.floor(centre / nC), jc = centre % nC;
    for (const cells of [5, 10, 20, 30]) {
      const r = cells * g.dZ;
      const exact = (q / (2 * Math.PI * D)) * besselK0(r / ell);
      const got = sol.n[ic * nC + jc + cells];
      expect(Math.abs(got / exact - 1), `r = ${r.toFixed(2)} m`).toBeLessThan(0.03);
    }
  });

  it("conserves particles: source = volumetric loss + wall absorption, and pumps lower the density", () => {
    const w = 0.5, nC = 60, N = nC * nC;
    const g = new NeutralGrid2D({ R0: 1, R1: 1 + w, Z0: -0.25, Z1: 0.25, nR: nC, nZ: nC, wall: box(1, -0.25, w) });
    const S = new Float64Array(N); S[g.cellAt(1.25, 0)] = 1e22;
    const base = { D: new Float64Array(N).fill(50), k: new Float64Array(N).fill(1e3), S, vbar: 1.2e4 };
    const refl = g.solve(base);
    expect(Math.abs(refl.balance.residual)).toBeLessThan(1e-10);
    expect(refl.balance.wall).toBe(0);
    const pumped = g.solve({ ...base, albedo: () => 0.2 });
    expect(Math.abs(pumped.balance.residual)).toBeLessThan(1e-10);
    expect(pumped.balance.wall).toBeGreaterThan(0);
    const sum = (a: Float64Array) => a.reduce((x, y) => x + y, 0);
    expect(sum(pumped.n)).toBeLessThan(sum(refl.n));
  });
  it("is reciprocal: a unit source at a gives at b what a unit source at b gives at a (symmetric operator)", () => {
    // Any assembly slip (a one-sided face area, a wall face counted from one side only, an R-weighting error) breaks
    // the symmetry of the finite-volume operator, so this holds only if every face is assembled consistently --
    // here with an obstacle, a partly absorbing wall and non-uniform D and k.
    const grid = new NeutralGrid2D({ R0: 1, R1: 2, Z0: -1, Z1: 0, nR: 24, nZ: 20, wall: polygon([1, 2, 2, 1], [-1, -1, 0, 0]), obstacles: [polygon([1.4, 1.6, 1.6, 1.4], [-0.6, -0.6, -0.4, -0.4])] });
    const nC = grid.nR * grid.nZ, D = new Float64Array(nC), k = new Float64Array(nC);
    for (let c = 0; c < nC; c++) { D[c] = 50 * (1 + 0.8 * Math.sin(0.7 * c)); k[c] = 200 * (1 + Math.cos(0.3 * c)); }
    const albedo = (R: number, Z: number) => (Z < -0.95 && R > 1.5 ? 0.6 : 0.97);
    const open = Array.from({ length: nC }, (_, c) => c).filter((c) => grid.index[c] >= 0);
    const pairs = [[open[3], open[open.length - 7]], [open[50], open[200]], [open[11], open[12]]];
    const unit = (c: number) => { const S = new Float64Array(nC); S[c] = 1 / (grid.Rc[Math.floor(c / grid.nZ)] * grid.dR * grid.dZ); return grid.solve({ D, k, S, vbar: 1e4, albedo }).n; };
    for (const [a, b] of pairs) {
      const na = unit(a), nb = unit(b);
      expect(na[b] / nb[a]).toBeCloseTo(1, 10);
    }
  });
});
