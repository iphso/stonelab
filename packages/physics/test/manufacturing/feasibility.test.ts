import { describe, expect, it } from "vitest";
import { parseGcode } from "../../src/manufacturing/fdm/gcode.js";
import { plan } from "../../src/manufacturing/fdm/motion.js";
import { extractBeads } from "../../src/manufacturing/fdm/beads.js";
import { deposit, gridFor } from "../../src/manufacturing/fdm/deposit.js";
import { feasibility, unsupported } from "../../src/manufacturing/fdm/feasibility.js";

const beads = (layers: [number, number, number][]) => { // z, x0, x1 (mm): one 0.4 mm bead each at y = 10
  let s = "G21\nG90\nM83\nM104 S210\n";
  for (const [z, a, b] of layers) s += `G1 X${a} Y10 Z${z} F3000\nG1 X${b} Y10 E${((b - a) * 0.0333).toFixed(4)} F1200\n`;
  const g = parseGcode(s), p = plan(g); return extractBeads(g, p.timed, p.duration);
};

describe("feasibility", () => {
  it("reports what it checked and what it did not", () => {
    const r = feasibility(beads([[0.2, 5, 25]]), { maxSpeed: 50 });
    expect(r.findings).toEqual([]); expect(r.checked).toEqual(["speed"]);
    expect(r.unchecked).toContain("flow"); expect(r.unchecked).toContain("x max");
  });
  it("finds a bead off the bed and names its line", () => {
    const r = feasibility(beads([[0.2, 5, 25], [0.4, 5, 45]]), { bed: [40, 40, 40] });
    expect(r.findings).toHaveLength(1);
    expect(r.findings[0]!.check).toBe("x max"); expect(r.findings[0]!.worst).toBeCloseTo(45, 6); expect(r.findings[0]!.lines).toEqual([8]);
  });
  it("a missing nozzle temperature does not pass a temperature check", () => {
    const b = beads([[0.2, 5, 25]]); b.nozzleT.fill(NaN);
    expect(feasibility(b, { nozzleT: [180, 260] }).findings.map((f) => f.check)).toEqual(["nozzle hot", "nozzle cold"]);
  });
  it("half an overhanging second layer is unsupported", () => {
    const b = beads([[0.2, 5, 15], [0.4, 5, 25]]), d = deposit(b, gridFor(b, 1e-4));
    expect(unsupported(b, d).fraction).toBeGreaterThan(0.31); expect(unsupported(b, d).fraction).toBeLessThan(0.36);
  });
});
