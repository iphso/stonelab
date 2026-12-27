import { describe, expect, it } from "vitest";
import { MILL, blastPieces, blastPlan, blastStatics, brickBuilding, headJoints, masonryDust, dustPuffs, gatherImpacts, Rng, type DustSource, BRICK_COURSE, type Blast, type Piece } from "../../src/geometry/index.js";
import { DebrisSim } from "../../src/geometry/debris.js";

const BLAST: Blast = { storey: 1, bays: [3, 4, 5], light: 0.3, sweep: 0.1, masonry: { aprons: [3, 4, 5], piers: [4], speed: 6, chunk: 12, seed: 1 } };
const vol = (p: Piece) => 8 * p.half![0] * p.half![1] * p.half![2];
const overlap = (a: Piece, b: Piece) => [0, 1, 2].every((k) => Math.abs(a.pos[k]! - b.pos[k]!) < a.half![k]! + b.half![k]! - 1e-6);

describe("masonry", () => {
  it("lays head joints where the path tracer draws them (common bond, a header course every sixth)", () => {
    // wallBrick: a stretcher course's bricks start at k * 0.213 - off (off: half a brick on odd courses), a
    // header course's at k * 0.1065 - 0.25 * 0.213; the joint is the brick's first 10 mm
    expect(headJoints(1, 0, 0.5)).toEqual([0.213 - 0.1065 + 0.005, 0.426 - 0.1065 + 0.005].map((x) => expect.closeTo(x, 9)));
    expect(headJoints(2, 0, 0.5)).toEqual([0.005, 0.218, 0.431].map((x) => expect.closeTo(x, 9)));
    const h = headJoints(6, 0, 0.3);
    for (let i = 1; i < h.length; i++) expect(h[i]! - h[i - 1]!).toBeCloseTo(0.1065, 9);
    expect(headJoints(-5, 0, 0.3)).toEqual(headJoints(1, 0, 0.3));
  });

  it("cuts the blast's masonry into boxes that fill its holes without overlapping, and children that fill their parent", () => {
    const bm = brickBuilding(MILL, BLAST);
    const pieces = blastPieces(bm, blastPlan(MILL, BLAST), 14, 5);
    const mason = pieces.filter((p) => p.rest && p.half);
    const first = mason.filter((p) => Number.isFinite(p.release) && p.material !== 22);
    // the holes' volume (all of the wall's depth, but behind the sills)
    let holes = 0;
    for (const [, l] of bm.masonry!.holes) for (const [a, b] of l) holes += (b - a) * BRICK_COURSE * MILL.wall;
    const lost = [...bm.masonry!.windows.values()].filter((w) => w.sill).length;
    const sills = lost * 1.5 * 2 * BRICK_COURSE * 0.2;
    const brick = first.reduce((s, p) => s + vol(p), 0);
    // (the chunks are a hair inside their cuts; the lintels' ends sit in the piers, outside the holes)
    expect(brick).toBeGreaterThan((holes - sills) * 0.97);
    expect(brick).toBeLessThan(holes - sills + 1e-6);
    for (let i = 0; i < first.length; i++) for (let j = i + 1; j < first.length; j++) expect(overlap(first[i]!, first[j]!)).toBe(false);
    for (const p of mason) {
      if (!p.children) continue;
      const kids = p.children.map((k) => pieces[k]!);
      expect(kids.reduce((s, k) => s + vol(k), 0)).toBeCloseTo(vol(p), 3);
      for (const k of kids) {
        expect(k.release).toBe(Infinity);
        for (let a = 0; a < 3; a++) expect(Math.abs(k.pos[a]! - p.pos[a]!) + k.half![a]!).toBeLessThanOrEqual(p.half![a]! + 1e-6);
      }
    }
    // a spread of chunk sizes: many small, a few big
    // every piece a real box (collide refuses a flat one), whichever seed cuts it
    for (const seed of [1, 2, 3, 4, 5, 6, 7, 8]) for (const p of blastPieces(bm, blastPlan(MILL, BLAST), 14, seed)) if (p.half) for (const h of p.half) expect(h).toBeGreaterThan(0.004);
    const sizes = first.map(vol).sort((a, b) => a - b);
    expect(sizes[Math.floor(sizes.length * 0.9)]! / sizes[Math.floor(sizes.length * 0.3)]!).toBeGreaterThan(4);
    // nothing it is let go from is a static it starts inside
    const statics = blastStatics(MILL, bm, BLAST);
    for (const p of first) for (const s of statics) {
      const inside = [0, 1, 2].every((k) => p.pos[k]! + p.half![k]! > s.lo[k]! + 1e-4 && p.pos[k]! - p.half![k]! < s.hi[k]! - 1e-4);
      expect(inside, `piece at ${p.pos.map((x) => x.toFixed(3))} inside static ${s.lo.map((x) => x.toFixed(3))}..${s.hi.map((x) => x.toFixed(3))}`).toBe(false);
    }
  });

  it("blows a panel out fastest at its free middle, all at once and clear of the held edges, and drops the wall over a lost pier bottom up", () => {
    const bm = brickBuilding(MILL, BLAST);
    const pieces = blastPieces(bm, blastPlan(MILL, BLAST), 14, 5).filter((p) => p.rest && p.half && Number.isFinite(p.release) && p.material !== 22);
    const apron = bm.masonry!.panels[0]!;
    const inApron = pieces.filter((p) => p.pos[0] > apron.frame.u0 && p.pos[0] < apron.frame.u1 && p.pos[1] < apron.frame.v1 - 0.2);
    const mid = inApron.filter((p) => Math.abs(p.pos[0] - (apron.frame.u0 + apron.frame.u1) / 2) < 0.3 && p.pos[1] > apron.frame.v1 - 0.5);
    const edge = inApron.filter((p) => p.pos[0] < apron.frame.u0 + 0.15 && p.pos[1] < apron.frame.v0 + 0.3);
    const mean = (l: Piece[], f: (p: Piece) => number) => l.reduce((s, p) => s + f(p), 0) / l.length;
    expect(mid.length && edge.length).toBeTruthy();
    expect(mean(mid, (p) => p.vel[2])).toBeGreaterThan(mean(edge, (p) => p.vel[2]) * 1.5);
    // the panel lets go at once (a late piece appears inside a neighbour that has moved), and nothing starts
    // toward an edge the wall holds (it would bind the panel on the standing brick toothed round it)
    expect(new Set(inApron.map((p) => p.release)).size).toBe(1);
    for (const p of inApron) {
      if (apron.hold[0]) expect(p.vel[0]).toBeGreaterThanOrEqual(0);
      if (apron.hold[1]) expect(p.vel[0]).toBeLessThanOrEqual(0);
      if (apron.hold[2]) expect(p.vel[1]).toBeGreaterThanOrEqual(0);
    }
    const drop = bm.masonry!.panels.find((p) => p.kind === "drop")!;
    const fall = pieces.filter((p) => p.pos[1] > drop.frame.v0 && p.pos[0] > drop.frame.u0 && p.pos[0] < drop.frame.u1);
    const low = fall.filter((p) => p.pos[1] < drop.frame.v0 + 0.4), high = fall.filter((p) => p.pos[1] > drop.frame.v1 - 0.4);
    expect(mean(high, (p) => p.release)).toBeGreaterThan(mean(low, (p) => p.release) + 0.2);
    for (const p of fall) expect(Math.abs(p.vel[2])).toBeLessThan(1);
  });

  it("breaks a chunk where it lands hard: its children in its place and motion, their mass its mass", () => {
    const I: [[number, number, number], [number, number, number], [number, number, number]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const kid = (x: number): Piece => ({ half: [0.1 - 2.5e-4, 0.1 - 2.5e-4, 0.1 - 2.5e-4], thickness: 0.2, material: 21, pos: [x, 3, 0], axes: I, vel: [0, 0, 0], spin: [0, 0, 0], release: Infinity, radius: 0.17, density: 1800, rest: [x, 3, 0], wall: 0.5, dusty: true });
    const parent: Piece = { half: [0.2 - 2.5e-4, 0.1 - 2.5e-4, 0.1 - 2.5e-4], thickness: 0.2, material: 21, pos: [0, 3, 0], axes: I, vel: [1, 0, 0], spin: [0, 0, 0], release: 0, radius: 0.25, density: 1800, rest: [0, 3, 0], wall: 0.5, dusty: true, children: [1, 2], split: 2 };
    const pieces = [parent, kid(-0.1), kid(0.1)];
    const sim = new DebrisSim(pieces, []);
    let impacts = 0;
    for (let t = 0; t < 1.2; t += 1 / 30) { sim.advance(t); impacts += sim.takeImpacts().length; }
    // it fell 2.9 m (~7.5 m/s at the ground): broken, the halves on the ground near where it landed
    expect(sim.pose(0, sim.t)).toBeNull();
    const a = sim.pose(1, sim.t)!, b = sim.pose(2, sim.t)!;
    expect(a && b).toBeTruthy();
    expect(a.pos[1]).toBeLessThan(0.2); expect(b.pos[1]).toBeLessThan(0.2);
    expect(Math.abs((a.pos[0] + b.pos[0]) / 2 - 0.75)).toBeLessThan(0.6);
    expect(impacts).toBeGreaterThan(0);
    const mass = sim.world.bodies.reduce((s, x) => s + x.mass, 0);
    expect(mass).toBeCloseTo(1800 * 8 * parent.half![0] * parent.half![1] * parent.half![2], 0);
    sim.dispose();
  });

  it("raises dust as panels go and gathers a frame's knocks into a few puffs", () => {
    const bm = brickBuilding(MILL, BLAST);
    const dust = masonryDust(bm.masonry!);
    expect(dust.length).toBeGreaterThanOrEqual(bm.masonry!.panels.length * 2);
    for (const d of dust) { expect(d.dust).toBeGreaterThan(0); expect(d.at).toBeGreaterThan(0.3); }
    // no flat boxes on the wall: soft balls only, which hold about the box's dust between them
    for (const d of dust) expect(d.round).toBe(true);
    const box: DustSource = { lo: [0, 0, 0], hi: [4.4, 1.2, 0.5], dust: 0.6, velocity: [0, -0.8, 0.4], at: 0.4, life: 0.35 };
    const balls = dustPuffs(box, 0.45, new Rng(3));
    expect(balls.length).toBeGreaterThan(8);
    const held = balls.reduce((s, b) => s + b.dust * 0.5 * (4 / 3) * Math.PI * ((b.hi[0] - b.lo[0]) / 2) ** 3, 0);
    expect(held / (0.6 * 4.4 * 1.2 * 0.5)).toBeGreaterThan(0.75);
    expect(held / (0.6 * 4.4 * 1.2 * 0.5)).toBeLessThan(1.25);
    const hits = Array.from({ length: 40 }, (_, i) => ({ at: [i % 4 * 0.1, 0, Math.floor(i / 4) * 2] as [number, number, number], dv: 2 + (i % 5), mass: 3 }));
    const g = gatherImpacts(hits, 0.6, 12);
    expect(g.length).toBe(10);
    expect(g.reduce((s, h) => s + h.mass, 0)).toBeCloseTo(120, 6);
  });
});
