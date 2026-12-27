import { describe, expect, it } from "vitest";
import { TRAWLER, Vessel } from "../../src/rigid/vessel";
import { RigidWorld } from "../../src/rigid/world";
import { FloatingHull, HeightGrid } from "../../src/liquid/floating";

const vessel = new Vessel(TRAWLER);

/** Signed volume and area vector of a triangle soup (closed and outward: volume > 0, area vector 0). */
function measure(P: Float32Array, I: Uint32Array) {
  let vol = 0;
  const S = [0, 0, 0];
  for (let t = 0; t < I.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => [P[3 * I[t + k]!]!, P[3 * I[t + k]! + 1]!, P[3 * I[t + k]! + 2]!]) as [number[], number[], number[]];
    const e1 = [b[0]! - a[0]!, b[1]! - a[1]!, b[2]! - a[2]!], e2 = [c[0]! - a[0]!, c[1]! - a[1]!, c[2]! - a[2]!];
    const n = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
    for (let k = 0; k < 3; k++) S[k]! += n[k]! / 2;
    vol += ((a[0]! + b[0]! + c[0]!) / 3) * (n[0]! / 2);
  }
  return { vol, S };
}

describe("Vessel", () => {
  it("has a closed, outward skin holding the hull's volume", () => {
    const { positions, indices } = vessel.skin();
    const { vol, S } = measure(positions, indices);
    for (const s of S) expect(Math.abs(s)).toBeLessThan(1e-2);
    // the hull's volume from its lines, keel to deck
    let lines = 0;
    for (let x = -21; x < 21.5; x += 0.05) for (let y = vessel.keelAt(x); y < vessel.deckAt(x); y += 0.02) lines += 2 * vessel.halfBreadth(x, y) * 0.05 * 0.02;
    expect(vol / lines).toBeGreaterThan(0.99);
    expect(vol / lines).toBeLessThan(1.01);
  });

  it("puts its centre of gravity over its centre of buoyancy, with the metacentric height asked for", () => {
    expect(vessel.cg[0]).toBeCloseTo(vessel.cb[0], 6);
    expect(vessel.cg[1]).toBeCloseTo(vessel.cb[1] + vessel.waterplaneI / vessel.displacement - TRAWLER.gm, 6);
    // a trawler's displacement: 42 m, ~1000 t
    expect(vessel.mass / 1000).toBeGreaterThan(800);
    expect(vessel.mass / 1000).toBeLessThan(1300);
  });

  it("agrees with itself: the sdf's sign and the half-breadth", () => {
    for (const [x, y] of [[0, 2], [-15, 3], [12, 4], [18, 6]] as const) {
      const b = vessel.halfBreadth(x, y);
      expect(vessel.sdfHull(x, y, b - 0.05)).toBeLessThan(0);
      expect(vessel.sdfHull(x, y, b + 0.05)).toBeGreaterThan(0);
    }
    // the house stands on the forecastle deck
    const t = vessel.tiers()[0]!;
    expect(vessel.sdfHull((t.x0 + t.x1) / 2, t.top - 0.5, 0)).toBeLessThan(0);
  });
});

describe("FloatingHull (one-way)", () => {
  const level = 16;
  const setup = (rollDeg: number) => {
    const world = new RigidWorld({ sleepSpeed: 0 });
    const a = (rollDeg * Math.PI) / 360;
    const body = world.add({ shape: vessel.shape(), density: vessel.density, position: [0, level - TRAWLER.draft + vessel.cg[1], 0], rotation: [Math.sin(a), 0, 0, Math.cos(a)] });
    const grid = new HeightGrid([-40, -20], 2, 41, 21, 0.05);
    grid.heights.fill(level);
    return { world, body, grid, hull: new FloatingHull(vessel, body) };
  };

  it("floats at its design draft in still water", () => {
    const { hull, body, grid } = setup(0);
    hull.apply(grid);
    expect(hull.lastForce[1]! / (body.mass * 9.81)).toBeCloseTo(1, 2);
    expect(Math.abs(hull.lastTorque[2]!) / (body.mass * 9.81)).toBeLessThan(0.02); // no trim moment (m)
  });

  it("rights itself with GZ = GM sin(heel) at small heel", () => {
    for (const deg of [3, 6]) {
      const { hull, body, grid } = setup(deg);
      hull.apply(grid);
      const gz = -hull.lastTorque[0]! / (body.mass * 9.81);
      expect(gz / (TRAWLER.gm * Math.sin((deg * Math.PI) / 180))).toBeGreaterThan(0.95);
      expect(gz / (TRAWLER.gm * Math.sin((deg * Math.PI) / 180))).toBeLessThan(1.08);
    }
  });

  it("settles back to its draft after a drop", () => {
    const { hull, body, grid, world } = setup(0);
    body.p[1] = body.p[1]! + 0.6;
    for (let s = 0; s < 120 * 25; s++) {
      hull.apply(grid);
      world.step(1 / 120);
    }
    expect(level - (body.p[1]! - vessel.cg[1])).toBeCloseTo(TRAWLER.draft, 2);
  });
});
