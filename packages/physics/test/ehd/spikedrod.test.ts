/** Spiked-rod section against stonelab.ehd_particles.SpikedRodSection (reference numbers from the Python
 * build and solve_corona of the same case), and gradedFaces pins. */
import { describe, expect, it } from "vitest";
import { solveCorona } from "../../src/ehd/corona";
import { gradedFaces } from "../../src/ehd/electrostatics";
import { spikedRodSection } from "../../src/ehd/section";

describe("gradedFaces pins", () => {
  it("puts a face on every pin and is unchanged without pins", () => {
    const f = gradedFaces(0, 0.05, [0.01, 0.03], 1e-4, 2e-3, 1.2, [0.0213, 0.03]);
    for (const p of [0.0213, 0.03]) expect(f.includes(p)).toBe(true);
    for (let i = 1; i < f.length; i++) expect(f[i]).toBeGreaterThan(f[i - 1]);
    expect(Array.from(gradedFaces(0, 0.05, [0.01], 1e-4, 2e-3, 1.2, []))).toEqual(Array.from(gradedFaces(0, 0.05, [0.01], 1e-4, 2e-3, 1.2)));
  });
});

describe("spiked-rod section vs stonelab.ehd_particles", () => {
  it("grid and corona current match the Python reference", async () => {
    const { g, es } = spikedRodSection({ R: 0.05, rodRadius: 0.004, tipRadiusFromAxis: 0.014, tipRadius: 150e-6, period: 0.021,
      nPeriods: 1, voltage: -16e3, mobility: 2e-4, edgeCells: 8, onsetScale: 0.35 }).build();
    expect([g.nr, g.nz]).toEqual([118, 66]);
    expect(g.rFaces.reduce((a, b) => a + b, 0)).toBeCloseTo(1.5736215897974344, 12);
    expect(g.zFaces.reduce((a, b) => a + b, 0)).toBeCloseTo(0.6986098782339535, 12);
    const sol = await solveCorona(es, 2e-4, -1);
    expect(sol.converged).toBe(true);
    expect(Math.abs(sol.currentWall / -3.740157843147987e-05 - 1)).toBeLessThan(1e-6);
  }, 300_000);
});
