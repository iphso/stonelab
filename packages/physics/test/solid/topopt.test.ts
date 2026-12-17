import { describe, expect, it } from "vitest";
import { TopoOpt, cpuSolver, type TopoProblem } from "../../src/solid/topopt.js";

function small(o: Partial<TopoProblem>): TopoProblem {
  const nx = 8, ny = 5, nz = 4, n = nx * ny * nz, nn = (nx + 1) * (ny + 1) * (nz + 1), fixed = new Float64Array(3 * nn).fill(NaN), force = new Float64Array(3 * nn), keep = new Float64Array(n).fill(NaN);
  for (let q = 0; q < nn; q++) { const i = q % (nx + 1), j = Math.floor(q / (nx + 1)) % (ny + 1); if (i === 0) fixed.fill(0, 3 * q, 3 * q + 3); if (i === nx && j === ny) { force[3 * q + 1] = -2; force[3 * q + 2] = 1; } }
  return { nx, ny, nz, h: 1, keep, fixed, force, E: 3000, nu: 0.35, volume: 0.5, up: 2, objective: "strength", strength: [55, 33, 33], shear: 1 / Math.sqrt(3), crush: 45, radius: 1.5, ...o };
}
describe("topopt", () => {
  for (const objective of ["stiffness", "strength", "both"] as const) for (const up of [-1, 1, 2] as const) it(`${objective} derivative, build axis ${up}`, async () => {
    const t = new TopoOpt(small({ objective, up }), cpuSolver); t.beta = 2; t.mix = { c: 0.5, p: 0.1, share: 0.7 };
    for (let c = 0; c < t.n; c++) t.x[c] = 0.45 + 0.35 * Math.sin(1.7 * c + 0.3 * c * c);
    const x0 = t.x.slice(), e = await t.evaluate(true);
    for (const c of [3, 22, 57, 91, 128]) {
      const d = 1e-4; t.x = x0.slice(); t.x[c]! += d; const a = (await t.evaluate(false)).value; t.x = x0.slice(); t.x[c]! -= d; const b = (await t.evaluate(false)).value, fd = (a - b) / (2 * d);
      expect(Math.abs(fd - e.g[c]!)).toBeLessThan(2e-3 * Math.max(Math.abs(fd), 1e-3 * Math.abs(e.value)));
    }
  });
  // Printed beads: every second cell two laminae (crossing beads, weaker), the rest none (assumed beads).
  for (const objective of ["strength", "both"] as const) it(`${objective} derivative with printed beads`, async () => {
    const t = new TopoOpt(small({ objective, up: 2 }), cpuSolver); t.beta = 2; t.mix = { c: 0.5, p: 0.1, share: 0.7 };
    for (let c = 0; c < t.n; c++) t.x[c] = 0.45 + 0.35 * Math.sin(1.7 * c + 0.3 * c * c);
    const ptr = new Int32Array(t.n + 1), ang: number[] = [], T: number[] = [], w: number[] = [];
    for (let c = 0; c < t.n; c++) { if (c % 2 === 0) { ang.push(0.3 * c, 0.3 * c + 1.2); T.push(50, 30, 28, 40, 25, 20); w.push(0.7, 0.3); } ptr[c + 1] = ang.length; }
    t.printed = { ptr, angle: Float64Array.from(ang), T: Float64Array.from(T), w: Float64Array.from(w) };
    const x0 = t.x.slice(), e = await t.evaluate(true);
    for (const c of [3, 22, 57, 91, 128]) {
      const d = 1e-4; t.x = x0.slice(); t.x[c]! += d; const a = (await t.evaluate(false)).value; t.x = x0.slice(); t.x[c]! -= d; const b = (await t.evaluate(false)).value, fd = (a - b) / (2 * d);
      expect(Math.abs(fd - e.g[c]!)).toBeLessThan(2e-3 * Math.max(Math.abs(fd), 1e-3 * Math.abs(e.value)));
    }
    // A weaker print raises the index it reports.
    const before = Math.max(...t.index); t.printed.T = t.printed.T.map((v) => v / 2); await t.evaluate(false); expect(Math.max(...t.index)).toBeGreaterThan(before);
  });
  it("build filter leaves nothing over empty space", () => {
    const t = new TopoOpt(small({ up: 2 })), x = new Float64Array(t.n); // a floating slab two layers up
    t.beta = 8; for (let c = 0; c < t.n; c++) x[c] = c >= 2 * 40 ? 1 : 0;
    expect(Math.max(...t.forward(x).rho)).toBeLessThan(0.35);
  });
  it("stiffness steps descend inside the plastic budget and beat a uniform part", async () => {
    const t = new TopoOpt(small({ objective: "stiffness", up: -1 })); const v: number[] = []; let r; for (let k = 0; k < 25; k++) { r = await t.step(); v.push(r.value); }
    expect(v.at(-1)!).toBeLessThan(0.75 * v[0]!); expect(r!.volume).toBeLessThan(0.505);
  });
  it("strength steps lower the worst crack index", async () => {
    const t = new TopoOpt(small({})); const v: number[] = []; for (let k = 0; k < 25; k++) v.push((await t.step(0.1)).value);
    expect(Math.min(...v.slice(-5))).toBeLessThan(0.85 * v[0]!);
  });
});
