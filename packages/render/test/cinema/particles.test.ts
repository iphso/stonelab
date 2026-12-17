import { describe, expect, test } from "vitest";
import { levelSet, particleDensity } from "../../src/cinema/particles";

const dims = [20, 20, 20] as const, dx = 0.1;

// a block of 8 particles per cell (2x2x2 jittered-free lattice) filling cells [4, 12) on each axis
function block(): Float32Array {
  const p: number[] = [];
  for (let k = 8; k < 24; k++) for (let j = 8; j < 24; j++) for (let i = 8; i < 24; i++) p.push((i + 0.5) * dx / 2, (j + 0.5) * dx / 2, (k + 0.5) * dx / 2, 0);
  return Float32Array.from(p);
}

describe("particleDensity", () => {
  test("about 1 inside the liquid, 0 well outside, dead and unread particles ignored", () => {
    const pos = block();
    const extra = Float32Array.from([...pos, -1, 0.5, 0.5, 0, 0.55, 0.55, 0.55, 0]); // a dead one, then one past `live`
    const d = particleDensity({ positions: extra, live: pos.length / 4 + 1, dims, dx, origin: [0, 0, 0], perCell: 8 });
    const at = (i: number, j: number, k: number) => d[i + 20 * (j + 20 * k)]!;
    expect(at(8, 8, 8)).toBeCloseTo(1, 5);
    expect(at(1, 1, 1)).toBe(0);
    expect(at(18, 18, 18)).toBe(0);
    // mass is conserved: 8 per cell over 8^3 cells
    expect(d.reduce((a, b) => a + b, 0)).toBeCloseTo(8 ** 3, 2);
  });
  test("narrow-band interior cells are full", () => {
    const interior = new Float32Array(new Uint32Array(20 ** 3).fill(0).map((_, c) => (c === 5 + 20 * (5 + 20 * 5) ? 1 : 0)).buffer);
    const d = particleDensity({ positions: new Float32Array(0), live: 0, dims, dx, origin: [0, 0, 0], perCell: 8, interior });
    expect(d[5 + 20 * (5 + 20 * 5)]).toBe(1);
  });
});

describe("levelSet", () => {
  test("a ball's signed distance, within half a cell, banded at 3 cells", () => {
    const c = 10, R = 5; // cells
    const density = new Float32Array(20 ** 3);
    for (let k = 0; k < 20; k++) for (let j = 0; j < 20; j++) for (let i = 0; i < 20; i++)
      density[i + 20 * (j + 20 * k)] = Math.min(1, Math.max(0, R - Math.hypot(i - c, j - c, k - c) + 0.5));
    const phi = levelSet(density, dims, dx);
    let worst = 0;
    for (let k = 0; k < 20; k++) for (let j = 0; j < 20; j++) for (let i = 0; i < 20; i++) {
      const exact = (Math.hypot(i - c, j - c, k - c) - R) * dx;
      const v = phi[i + 20 * (j + 20 * k)]!;
      if (Math.abs(exact) < 2 * dx) worst = Math.max(worst, Math.abs(v - exact));
      if (exact > 4 * dx) expect(v).toBeCloseTo(3 * dx, 6);
      if (exact < -4 * dx) expect(v).toBeCloseTo(-3 * dx, 6);
    }
    expect(worst).toBeLessThan(0.5 * dx);
  });
});
