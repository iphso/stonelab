import { describe, expect, it } from "vitest";
import { BADARINATH22, HUTCHINSON24, SETPOINT, ZHANG21 } from "../../src/manufacturing/fdm/melt.js";
import { deposit } from "../../src/manufacturing/fdm/deposit.js";
import type { Beads } from "../../src/manufacturing/fdm/beads.js";

describe("deposit temperature from set point and flow", () => {
  it("reproduces the sources' numbers and the spread between them", () => {
    expect(ZHANG21(200, 10.64)).toBeCloseTo(189, 6); // Zhang 2021 Fig. 6b, sample 4
    expect(HUTCHINSON24(215, 8)).toBeCloseTo(164, 6); // Hutchinson 2024 Fig. 11, v6 standard
    expect(BADARINATH22(210, 10)).toBeCloseTo(-5.98 + 0.9187 * 210 + 23.61 - 6.197 - 0.01159 * 2100, 6);
    const at = (m: (T: number, Q: number) => number) => 210 - m(210, 7.5);
    console.log(`drop at 210 C, 7.5 mm^3/s: zhang ${at(ZHANG21).toFixed(1)} K, badarinath ${at(BADARINATH22).toFixed(1)} K, hutchinson ${at(HUTCHINSON24).toFixed(1)} K`);
    expect(at(ZHANG21)).toBeGreaterThan(5); expect(at(ZHANG21)).toBeLessThan(10);
    expect(at(BADARINATH22)).toBeGreaterThan(25); expect(at(BADARINATH22)).toBeLessThan(32);
    expect(at(HUTCHINSON24)).toBeGreaterThan(40); expect(at(HUTCHINSON24)).toBeLessThan(50);
    for (const m of [ZHANG21, HUTCHINSON24]) { expect(m(210, 0)).toBe(210); expect(m(210, 1)).toBeLessThan(m(210, 0.5) + 1e-12); expect(m(210, 50)).toBe(m(210, 20)); }
    expect(SETPOINT(210, 7.5)).toBe(210);
  });

  it("deposit uses the bead's own flow", () => {
    // Two beads of the same volume, one laid in 1 s and one in 0.1 s: the fast one lands colder.
    const n = 2, f = () => new Float64Array(n);
    const b: Beads = { n, p: new Float64Array([1e-3, 1e-3, 0.2e-3, 5e-3, 1e-3, 0.2e-3, 1e-3, 3e-3, 0.2e-3, 5e-3, 3e-3, 0.2e-3]), t0: new Float64Array([0, 2]), t1: new Float64Array([1, 2.1]),
      volume: new Float64Array([0.4e-9, 0.4e-9]), width: new Float64Array([0.5e-3, 0.5e-3]), height: new Float64Array([0.2e-3, 0.2e-3]), nozzleT: new Float64Array([210, 210]), fan: f(),
      layer: new Int32Array(n), tool: new Int32Array(n), line: new Int32Array(n), feature: new Uint16Array(n), features: ["x"], statedWidth: f(), duration: 3, strayVolume: 0 };
    const g = { nx: 14, ny: 10, nz: 1, h: 0.4e-3, origin: [0, 0, 0] as const };
    const at = (T: Float32Array, y: number) => T[Math.floor(3e-3 / g.h) + g.nx * Math.floor(y / g.h)]!;
    const plain = deposit(b, g), hot = deposit(b, g, { melt: HUTCHINSON24 });
    expect(at(plain.T, 1e-3)).toBe(210); expect(at(plain.T, 3e-3)).toBe(210);
    expect(at(hot.T, 1e-3)).toBeCloseTo(HUTCHINSON24(210, 0.4), 4); // 0.4 mm^3/s
    expect(at(hot.T, 3e-3)).toBeCloseTo(HUTCHINSON24(210, 4), 4);   // 4 mm^3/s
  });
});
