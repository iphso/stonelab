import { describe, expect, it } from "vitest";
import { MILL, Rng, blastPieces, blastPlan, blastStatics, bounds, brickBuilding, buildingHeight, buildingWidth, fractureRect, intactBlastWindows, shatterRect } from "../../src/geometry/index.js";
import { DebrisSim, type Gas } from "../../src/geometry/debris.js";

const area = (p: [number, number][]) => { let a = 0; for (let i = 0; i < p.length; i++) { const q = p[i]!, r = p[(i + 1) % p.length]!; a += q[0] * r[1] - r[0] * q[1]; } return a / 2; };

describe("shatter", () => {
  it("cuts a rectangle into convex cells that tile it", () => {
    const cells = shatterRect(0.4, 0.5, [0.2, 0.3], 9, new Rng(4));
    expect(cells.length).toBeGreaterThan(3);
    const total = cells.reduce((s, c) => s + area(c), 0);
    expect(total).toBeCloseTo(0.2, 6);
    for (const c of cells) expect(area(c)).toBeGreaterThan(0);
  });
  it("breaks a pane out from where it fails: convex shards, a few big and many small, chips for the rest", () => {
    for (const seed of [1, 2, 3, 4]) {
      const { shards, chips } = fractureRect(0.41, 0.23, [0.2, 0.12], new Rng(seed));
      expect(shards.length).toBeGreaterThan(5);
      expect(chips.length).toBeGreaterThan(10);
      const areas = shards.map(area);
      for (const [k, c] of shards.entries()) {
        expect(areas[k]).toBeGreaterThan(0);
        // convex: every turn the same way
        for (let i = 0; i < c.length; i++) {
          const a = c[i]!, b = c[(i + 1) % c.length]!, d = c[(i + 2) % c.length]!;
          expect((b[0] - a[0]) * (d[1] - b[1]) - (b[1] - a[1]) * (d[0] - b[0])).toBeGreaterThan(-1e-9);
        }
      }
      // they tile the pane but for what went to chips, and don't overlap it
      const total = areas.reduce((s, x) => s + x, 0);
      expect(total).toBeLessThan(0.41 * 0.23 + 1e-9);
      expect(total).toBeGreaterThan(0.41 * 0.23 * 0.75);
      const sorted = areas.slice().sort((a, b) => a - b);
      // sizes spread over decades, shards to chips: the biggest shard is many times the typical chip
      expect(sorted[sorted.length - 1]! / sorted[sorted.length >> 1]!).toBeGreaterThan(2);
      const chipSizes = chips.map((c) => c.size).sort((a, b) => a - b);
      expect(Math.sqrt(sorted[sorted.length - 1]!) / chipSizes[chipSizes.length >> 1]!).toBeGreaterThan(8);
      for (const c of chips) expect(c.size).toBeLessThanOrEqual(0.045 + 1e-9);
    }
  });
});

describe("brick mill", () => {
  const blast = { storey: 1, bays: [3, 4, 5], light: 0.3, sweep: 0.1 };
  const bm = brickBuilding(MILL, blast);
  const plan = blastPlan(MILL, blast);
  it("stays in its footprint (plus pavement, cornice and pipes)", () => {
    const { lo, hi } = bounds(bm.mesh);
    expect(lo[1]).toBeGreaterThanOrEqual(-1e-6);
    expect(hi[1]).toBeLessThan(buildingHeight(MILL) + 1.3);
    expect(hi[0]).toBeLessThan(buildingWidth(MILL) + 3.3);
  });
  it("leaves the blast's windows out as breakables, failing after the room is lit", () => {
    expect(bm.breakables.length).toBe(3);
    for (const b of bm.breakables) expect(b.panes.length).toBeGreaterThan(10);
    for (const w of plan.windows) expect(w.breaks).toBeGreaterThan(blast.light);
    expect(intactBlastWindows(bm, plan, 0).indices.length).toBeGreaterThan(0);
    expect(intactBlastWindows(bm, plan, 10).indices.length).toBe(0);
  });
  it("blows out the glass of nearby front windows as the blast wave reaches them, leaving the rest as it was", () => {
    const sb = { ...blast, shock: { reach: 12, speed: 8 } };
    const sbm = brickBuilding(MILL, sb), splan = blastPlan(MILL, sb);
    const hit = sbm.breakables.filter((b) => b.shock);
    expect(hit.length).toBeGreaterThan(4);
    // the blasted windows are the same three, and every shocked window is out of the blast bays
    expect(sbm.breakables.filter((b) => !b.shock).length).toBe(3);
    for (const b of hit) expect(blast.storey === b.opening.storey && blast.bays.includes(b.opening.bay)).toBe(false);
    // the wave leaves with the first window to fail; the first glass it reaches goes fastest
    const first = Math.min(...splan.windows.map((w) => w.breaks));
    for (const b of hit) expect(b.shock!.breaks).toBeGreaterThan(first);
    const byTime = [...hit].sort((a, b) => a.shock!.breaks - b.shock!.breaks);
    expect(byTime[0]!.shock!.speed).toBeGreaterThanOrEqual(byTime[byTime.length - 1]!.shock!.speed);
    // its glass is drawn until it goes, then gone
    expect(intactBlastWindows(sbm, splan, 0).indices.length).toBeGreaterThan(intactBlastWindows(bm, plan, 0).indices.length);
    expect(intactBlastWindows(sbm, splan, 10).indices.length).toBe(0);
    // the existing blast's pieces come out exactly as before; the new glass is all flakes, appended
    const base = blastPieces(bm, plan, 14, 5), withShock = blastPieces(sbm, splan, 14, 5);
    expect(withShock.length).toBeGreaterThan(base.length);
    expect(withShock.slice(0, base.length)).toEqual(base);
    for (const p of withShock.slice(base.length)) { expect(p.flake).toBe(true); expect(p.vel[2]).toBeGreaterThan(0); }
  });
  // one window's debris (all three take a minute): its glass and sash lengths as rigid bodies
  const pieces = blastPieces(bm, plan, 14, 5);
  const first = Math.min(...pieces.map((p) => p.release));
  const one = pieces.filter((p) => p.pos[0] > bm.breakables[0]!.opening.u0 - 0.2 && p.pos[0] < bm.breakables[0]!.opening.u1 + 0.2);
  const statics = blastStatics(MILL, bm, blast);
  it("breaks the sashes into lengths that start apart, with the glass thrown faster than the wood", () => {
    const wood = pieces.filter((p) => p.half), glass = pieces.filter((p) => p.outline && !p.flake);
    expect(wood.length).toBeGreaterThan(60);
    expect(glass.length).toBeGreaterThan(300);
    const vz = (ps: typeof pieces) => ps.reduce((s, p) => s + p.vel[2], 0) / ps.length;
    expect(vz(glass)).toBeGreaterThan(10);
    expect(vz(wood)).toBeLessThan(vz(glass) * 0.7);
    for (const p of wood) expect(Math.max(...p.half!)).toBeGreaterThan(0.01);
  });
  it("flies the debris as rigid bodies out over the pavement and settles it on the ground", () => {
    const sim = new DebrisSim(one, statics);
    sim.advance(first + 2.2);
    let out = 0;
    for (let i = 0; i < one.length; i++) {
      const p = sim.pose(i, sim.t)!;
      expect(Number.isFinite(p.pos[0])).toBe(true);
      // nothing through the ground, the pavement or the wall
      expect(p.pos[1]).toBeGreaterThan(-0.01);
      if (p.pos[2] > 0.3) { out++; expect(p.pos[1]).toBeLessThan(0.6); }
      else expect(p.pos[2] < -MILL.wall - 0.01 && p.pos[1] < 3).toBe(false);
    }
    expect(out / one.length).toBeGreaterThan(0.85);
    sim.dispose();
  }, 120000);
  it("flies the chips as flakes that tumble down and lie (nearly) flat where they land", () => {
    const flakes = one.filter((p) => p.flake);
    expect(flakes.length).toBeGreaterThan(200);
    const sim = new DebrisSim(flakes, statics);
    sim.advance(first + 0.1);
    const spinning = flakes.filter((_, i) => Math.hypot(...sim.pose(i, sim.t)!.spin) > 5).length;
    expect(spinning / flakes.length).toBeGreaterThan(0.8);
    sim.advance(first + 4);
    for (let i = 0; i < flakes.length; i++) {
      const p = sim.pose(i, sim.t)!;
      expect(p.pos[1]).toBeGreaterThan(-0.001);
      expect(p.pos[1]).toBeLessThan(0.6);
      expect(Math.abs(p.axes[2][1])).toBeGreaterThan(0.95);
      expect(Math.hypot(...p.vel)).toBe(0);
    }
    sim.dispose();
  });
  it("lets the gas carry the debris: drag against the flow, not the still air", () => {
    const glass = one.filter((p) => p.outline && !p.flake).slice(0, 40);
    const still = new DebrisSim(glass, statics), blown = new DebrisSim(glass, statics);
    const wind: Gas = (_t, _x, _y, _z, o) => { o[0] = 12; o[1] = 0; o[2] = 0; o[3] = 1.2; };
    still.advance(first + 0.25); blown.advance(first + 0.25, wind);
    const mx = (s: DebrisSim) => glass.reduce((a, _, i) => a + s.pose(i, s.t)!.vel[0], 0) / glass.length;
    expect(mx(blown) - mx(still)).toBeGreaterThan(1);
    // hot gas is thin: the same wind at 1500 K pushes far less
    const hot = new DebrisSim(glass, statics);
    hot.advance(first + 0.25, (t, x, y, z, o) => { wind(t, x, y, z, o); o[3] = (1.2 * 293) / 1500; });
    expect(mx(hot) - mx(still)).toBeLessThan((mx(blown) - mx(still)) * 0.5);
    for (const s of [still, blown, hot]) s.dispose();
  }, 120000);
  it("gives flying debris a velocity field that matches how its vertices move", () => {
    const sim = new DebrisSim(one, statics);
    const t0 = first + 0.15, h = 4 / 480;
    sim.advance(t0);
    const a = sim.mesh(t0);
    sim.advance(t0 + h);
    const b = sim.mesh(t0 + h);
    sim.dispose();
    expect(a.motion).toBeDefined();
    expect(b.positions.length).toBe(a.positions.length);
    const err: number[] = [], spd: number[] = [];
    for (let t = 0; t < a.indices.length / 3; t += 7) {
      const M = a.motion!.subarray(6 * t, 6 * t + 6);
      const k = a.indices[3 * t]!;
      const p = [a.positions[3 * k]!, a.positions[3 * k + 1]!, a.positions[3 * k + 2]!];
      const v = [M[0]! + M[4]! * p[2]! - M[5]! * p[1]!, M[1]! + M[5]! * p[0]! - M[3]! * p[2]!, M[2]! + M[3]! * p[1]! - M[4]! * p[0]!];
      const fd = [0, 1, 2].map((q) => (b.positions[3 * k + q]! - p[q]!) / h);
      err.push(Math.hypot(v[0]! - fd[0]!, v[1]! - fd[1]!, v[2]! - fd[2]!));
      spd.push(Math.hypot(fd[0]!, fd[1]!, fd[2]!));
    }
    const med = (x: number[]) => x.slice().sort((p, q) => p - q)[x.length >> 1]!;
    expect(med(spd)).toBeGreaterThan(2);
    expect(med(err) / med(spd)).toBeLessThan(0.1);
  });
});
