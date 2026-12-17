import { describe, expect, it } from "vitest";
import { equidistribute, remapConservative } from "../../src/numeric/adapt1d";
import { contourLines } from "../../src/numeric/contour";

describe("equidistribute", () => {
  it("gathers cells where the monitor is large and respects the neighbour ratio", () => {
    const n = 100, L = 10;
    const sf = Float64Array.from({ length: n + 1 }, (_, k) => (L * k) / n);
    const w = Float64Array.from({ length: n }, (_, i) => 1 + 200 * Math.exp(-(((i + 0.5) / n * L - 7) ** 2) / 0.05));
    const out = equidistribute(sf, w, { maxRatio: 1.25, maxRatioPasses: 2000 });
    expect(out[0]).toBe(0);
    expect(out[n]).toBe(L);
    let near = 0, worst = 1;
    for (let k = 0; k < n; k++) if (Math.abs(0.5 * (out[k] + out[k + 1]) - 7) < 0.5) near++;
    for (let k = 0; k < n - 1; k++) { const a = out[k + 1] - out[k], b = out[k + 2] - out[k + 1]; worst = Math.max(worst, a / b, b / a); }
    expect(near).toBeGreaterThan(25); // uniform would put 10 cells there
    expect(worst).toBeLessThanOrEqual(1.25 + 1e-9);
  });
});

describe("remapConservative", () => {
  it("conserves volume-weighted integrals exactly and keeps positive data positive", () => {
    const n = 60, L = 5;
    const from = Float64Array.from({ length: n + 1 }, (_, k) => L * (k / n) ** 1.5);
    const to = Float64Array.from({ length: n + 1 }, (_, k) => L * Math.sin((Math.PI / 2) * (k / n)));
    const A = (s: number) => 1 + 0.3 * Math.sin(s);
    const vFrom = Float64Array.from({ length: n }, (_, i) => A(0.5 * (from[i] + from[i + 1])));
    const vTo = Float64Array.from({ length: n }, (_, i) => A(0.5 * (to[i] + to[i + 1])));
    const nv = 2;
    const u = new Float64Array(n * nv);
    for (let i = 0; i < n; i++) { const c = 0.5 * (from[i] + from[i + 1]); u[i * 2] = 1 + Math.exp(-((c - 3) ** 2) * 20); u[i * 2 + 1] = c < 2 ? 5 : 0.01; }
    const out = remapConservative(from, u, nv, vFrom, to, vTo);
    for (let v = 0; v < nv; v++) {
      let a = 0, b = 0;
      for (let i = 0; i < n; i++) { a += vFrom[i] * (from[i + 1] - from[i]) * u[i * nv + v]; b += vTo[i] * (to[i + 1] - to[i]) * out[i * nv + v]; }
      expect(Math.abs(b / a - 1)).toBeLessThan(1e-13);
    }
    for (let k = 0; k < n * nv; k++) expect(out[k]).toBeGreaterThan(0);
  });
});

describe("contourLines", () => {
  it("traces a circle as one closed polyline of the right radius", () => {
    const n = 81, xs = Array.from({ length: n }, (_, i) => -2 + (4 * i) / (n - 1));
    const f = new Float64Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) f[j * n + i] = Math.hypot(xs[i], xs[j]);
    const lines = contourLines(xs, xs, f, 1.3);
    expect(lines.length).toBe(1);
    for (const [x, y] of lines[0]) expect(Math.abs(Math.hypot(x, y) - 1.3)).toBeLessThan(0.01);
    const a = lines[0][0], b = lines[0][lines[0].length - 1];
    expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeLessThan(1e-9);
  });
});
