import { describe, expect, it } from "vitest";
import { BicubicSpline, CubicSpline, contains, firstCrossing, polygon, rk45 } from "../../src/numeric";

describe("CubicSpline (not-a-knot)", () => {
  it("reproduces a cubic exactly on a non-uniform grid, with derivatives", () => {
    const p = (x: number) => 0.3 * x ** 3 - 1.2 * x ** 2 + 0.5 * x - 2;
    const xs = [0, 0.3, 0.7, 1.6, 2.0, 2.9, 4.0];
    const s = new CubicSpline(xs, xs.map(p));
    for (const v of [-0.5, 0.11, 1.0, 2.5, 3.99, 4.4]) {
      expect(s.eval(v)).toBeCloseTo(p(v), 11);
      expect(s.eval(v, 1)).toBeCloseTo(0.9 * v * v - 2.4 * v + 0.5, 10);
      expect(s.eval(v, 2)).toBeCloseTo(1.8 * v - 2.4, 9);
    }
  });
  it("interpolates exp to O(h^4)", () => {
    const err = (n: number) => {
      const xs = Array.from({ length: n }, (_, i) => i / (n - 1));
      const s = new CubicSpline(xs, xs.map(Math.exp));
      let e = 0;
      for (let k = 0; k <= 997; k++) {
        const v = k / 997;
        e = Math.max(e, Math.abs(s.eval(v) - Math.exp(v)));
      }
      return e;
    };
    const ratio = err(17) / err(33);
    expect(ratio).toBeGreaterThan(12);
    expect(ratio).toBeLessThan(20);
  });
});

describe("BicubicSpline", () => {
  it("reproduces a bicubic polynomial and its derivatives exactly", () => {
    const f = (x: number, y: number) => x ** 3 * y - 2 * x * y ** 3 + x * x * y * y + 3 * y - 1;
    const xs = [0, 0.4, 1.1, 1.5, 2.3, 3.0];
    const ys = [-1, -0.2, 0.5, 0.9, 2.0];
    const vals = new Float64Array(xs.length * ys.length);
    ys.forEach((y, j) => xs.forEach((x, i) => (vals[j * xs.length + i] = f(x, y))));
    const s = new BicubicSpline(xs, ys, vals);
    for (const [x, y] of [[0.2, 0.1], [1.7, -0.6], [2.9, 1.9], [1.1, 0.5]] as const) {
      const e = s.eval(x, y);
      expect(e.f).toBeCloseTo(f(x, y), 10);
      expect(e.fx).toBeCloseTo(3 * x * x * y - 2 * y ** 3 + 2 * x * y * y, 9);
      expect(e.fy).toBeCloseTo(x ** 3 - 6 * x * y * y + 2 * x * x * y + 3, 9);
      expect(e.fxy).toBeCloseTo(3 * x * x - 6 * y * y + 4 * x * y, 8);
      expect(e.fxx).toBeCloseTo(6 * x * y + 2 * y * y, 8);
      expect(e.fyy).toBeCloseTo(-12 * x * y + 2 * x * x, 8);
    }
  });
});

describe("rk45", () => {
  it("integrates a harmonic oscillator for 10 periods to tolerance", () => {
    const r = rk45((_t, y, d) => { d[0] = y[1]; d[1] = -y[0]; }, 0, [1, 0], 20 * Math.PI, { rtol: 1e-10, atol: 1e-12 });
    const n = r.t.length;
    expect(r.end).toBe("t1");
    expect(r.y[2 * (n - 1)]).toBeCloseTo(1, 7);
    expect(r.y[2 * (n - 1) + 1]).toBeCloseTo(0, 7);
  });
  it("stops at a crossing with the cut fraction", () => {
    const r = rk45((_t, _y, d) => { d[0] = 1; }, 0, [0], 10, {
      hMax: 0.7,
      stop: (_a, y0, _b, y1) => (y1[0] >= 2.5 ? (2.5 - y0[0]) / (y1[0] - y0[0]) : undefined),
    });
    expect(r.end).toBe("stop");
    expect(r.t[r.t.length - 1]).toBeCloseTo(2.5, 12);
  });
});

describe("polygons", () => {
  const sq = polygon([0, 1, 1, 0, 0], [0, 0, 1, 1, 0]);
  it("contains", () => {
    expect(sq.xs.length).toBe(4);
    expect(contains(sq, 0.5, 0.5)).toBe(true);
    expect(contains(sq, 1.5, 0.5)).toBe(false);
  });
  it("finds the first crossing", () => {
    const c = firstCrossing(sq, 0.5, 0.5, 2.5, 0.5)!;
    expect(c.s).toBeCloseTo(0.25, 12);
    expect(c.edge).toBe(1);
  });
});
