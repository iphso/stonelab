// Convex-hull bodies: exact mass properties, collide's manifolds against analytic shapes, an exact
// sdf and surface samples against fields; rocks from a field's zero set.
import { describe, expect, it } from "vitest";
import { CollisionWorld } from "wasm-compute-kit/collide";
import {
  box, fieldShape, groundPlane, hullFieldGap, hullProps, hullPropsFromField, hullShape, RigidWorld, rotate, shapeFromHull, staticBox,
  sphere, type Body, type HullProps, type StaticField,
} from "../../src/rigid";

const H = 1 / 60;
function run(w: RigidWorld, seconds: number): void { for (let i = 0; i < Math.round(seconds / H); i++) w.step(H); }
function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; };
}
const unitQuat = (r: () => number): [number, number, number, number] => {
  const q = [r() - 0.5, r() - 0.5, r() - 0.5, r() - 0.5], l = Math.hypot(...q);
  return q.map((x) => x / l) as [number, number, number, number];
};

/** Rock-like fields: a noisy ellipsoid, a crag with a dent (concave), three lumps smooth-unioned (concave). */
const ROCKS: Array<{ name: string; dist: (x: number, y: number, z: number) => number; min: number[]; max: number[] }> = [
  { name: "noisy ellipsoid", dist: (x, y, z) => (Math.hypot(x / 1.2, y / 0.7, z / 0.9) - 1) * 0.7 + 0.06 * Math.sin(5 * x) * Math.sin(4 * y + 1) * Math.sin(5 * z + 2), min: [-1.4, -0.9, -1.1], max: [1.4, 0.9, 1.1] },
  {
    name: "dented crag", min: [-1, -0.7, -0.8], max: [1, 0.7, 0.8],
    dist: (x, y, z) => {
      const qx = Math.abs(x) - 0.8, qy = Math.abs(y) - 0.5, qz = Math.abs(z) - 0.6;
      const b = Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qy, qz), 0) - 0.05;
      return Math.max(b, -(Math.hypot(x - 0.3, y - 0.75, z) - 0.45));
    },
  },
  {
    name: "lumpy", min: [-1.1, -0.7, -0.8], max: [1, 0.8, 0.7],
    dist: (x, y, z) => {
      const a = Math.hypot(x + 0.5, y, z) - 0.5, b = Math.hypot(x - 0.45, y + 0.1, z - 0.1) - 0.45, c = Math.hypot(x, y - 0.3, z + 0.3) - 0.35;
      const sm = (p: number, q: number, k = 0.15) => { const h = Math.max(k - Math.abs(p - q), 0) / k; return Math.min(p, q) - (h * h * k) / 4; };
      return sm(sm(a, b), c);
    },
  },
];
let rockProps: HullProps[] | null = null;
const rocks = () => (rockProps ??= ROCKS.map((r) => hullPropsFromField(r.dist, r.min, r.max, { res: 32 })));

/** Lowest point of a hull body (its vertices). */
function lowest(b: Body): number {
  const v = (b.shape as { hull?: Float64Array }).hull!, t = new Float64Array(3);
  let lo = Infinity;
  for (let k = 0; k < v.length; k += 3) { rotate(b.q, 0, v[k]!, v[k + 1]!, v[k + 2]!, t); lo = Math.min(lo, b.p[1]! + t[1]!); }
  return lo;
}

describe("hull shapes", () => {
  it("exact mass properties, principal frame, and an exact sdf (a box's corners hull to the box)", () => {
    // a 2 x 1 x 0.5 box, turned 30 degrees about z and moved, with interior points: the hull is the box
    const c = Math.cos(Math.PI / 6), s = Math.sin(Math.PI / 6), pts: number[] = [];
    for (let i = 0; i < 8; i++) {
      const x = i & 1 ? 1 : -1, y = i & 2 ? 0.5 : -0.5, z = i & 4 ? 0.25 : -0.25;
      pts.push(c * x - s * y + 3, s * x + c * y + 1, z - 2);
    }
    pts.push(3, 1, -2, 3.2, 1.1, -2.1);
    const P = hullProps(pts), ref = box(1, 0.5, 0.25);
    expect(P.points.length / 3).toBe(8);
    expect(P.volume).toBeCloseTo(1, 12);
    expect(P.com[0]).toBeCloseTo(3, 12); expect(P.com[1]).toBeCloseTo(1, 12); expect(P.com[2]).toBeCloseTo(-2, 12);
    const pi = [...P.inertia].sort((a, b) => a - b), ri = [...ref.inertia].sort((a, b) => a - b);
    for (let i = 0; i < 3; i++) expect(pi[i]! / ri[i]!).toBeCloseTo(1, 10);
    // in its body frame the hull's sdf is the box's (up to the principal axes' order and signs)
    const sh = shapeFromHull(P), g = new Float64Array(3), g2 = new Float64Array(3), r = rng(2);
    const R = P.R;
    let worst = 0;
    for (let i = 0; i < 4000; i++) {
      const x = r() * 4 - 2, y = r() * 3 - 1.5, z = r() * 2 - 1;
      // body point -> source -> the reference box's frame
      const sx = R[0]! * x + R[1]! * y + R[2]! * z, sy = R[3]! * x + R[4]! * y + R[5]! * z, sz = R[6]! * x + R[7]! * y + R[8]! * z;
      worst = Math.max(worst, Math.abs(sh.sdf(x, y, z, g) - ref.sdf(c * sx + s * sy, -s * sx + c * sy, sz, g2)));
    }
    expect(worst).toBeLessThan(1e-12);
    // scaled: lengths x 2, volume x 8, inertia x 32
    const big = shapeFromHull(P, 2);
    expect(big.volume).toBeCloseTo(8, 10);
    for (let i = 0; i < 3; i++) expect(big.inertia[i]! / sh.inertia[i]!).toBeCloseTo(32, 9);
    expect(big.sdf(0, 0, 0, g)).toBeCloseTo(2 * sh.sdf(0, 0, 0, g2), 12);
  });

  it("rocks from fields: hull within the measured gap of the field", () => {
    for (let i = 0; i < ROCKS.length; i++) {
      const r = ROCKS[i]!, P = rocks()[i]!, gap = hullFieldGap(r.dist, P, r.min, r.max, 40);
      console.log(`${r.name}: ${P.points.length / 3} vertices, ${P.offsets.length - 1} faces; hull over the field (concavities) max ${(gap.excessMax * 1e3).toFixed(0)} mm, mean ${(gap.excessMean * 1e3).toFixed(1)} mm; field outside the hull max ${(gap.missedMax * 1e3).toFixed(0)} mm, mean ${(gap.missedMean * 1e3).toFixed(1)} mm; radius ${gap.size.toFixed(2)} m`);
      expect(P.points.length / 3).toBeLessThanOrEqual(64);
      // the dropped vertices cost at most ~6% of the radius anywhere, ~1.5% on average
      expect(gap.missedMax / gap.size).toBeLessThan(0.07);
      expect(gap.missedMean / gap.size).toBeLessThan(0.015);
    }
  });
});

describe("hull bodies", () => {
  it("a tumbling irregular hull comes to rest on the ground and sleeps", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const b = w.add({ shape: shapeFromHull(rocks()[0]!, 0.5), position: [0, 2, 0], rotation: unitQuat(rng(9)), spin: [3, 1, 2], velocity: [1, 0, 0.5] });
    w.step(H);
    let asleepAt = -1;
    for (let i = 1; i < 600 && asleepAt < 0; i++) { w.step(H); if (b.asleep) asleepAt = (i + 1) * H; }
    console.log(`tumbling hull: asleep at ${asleepAt.toFixed(2)} s, lowest vertex ${(lowest(b) * 1e3).toFixed(2)} mm`);
    expect(asleepAt).toBeGreaterThan(0);
    expect(Math.abs(lowest(b))).toBeLessThan(2e-3);
  });

  it("a hull spinning in place catches a wall its corner swings into (no linear motion to sweep along)", () => {
    // a plank 0.4 m long, still but turning at 20 rad/s about z, its end swinging out toward a wall it
    // starts 25 mm short of (past the margin; the swing covers ~50 mm a step): nothing in v to sweep along
    const pts: number[] = [];
    for (let i = 0; i < 8; i++) pts.push(i & 1 ? 0.2 : -0.2, i & 2 ? 0.02 : -0.02, i & 4 ? 0.02 : -0.02);
    const sh = hullShape(pts);
    const a0 = Math.PI / 3, wallX = 0.2 * Math.cos(a0) + 0.02 * Math.sin(a0) + 0.025;
    const w = new RigidWorld({ gravity: [0, 0, 0] });
    w.statics.push(staticBox([0.5, 0.5, 0.5], [wallX + 0.5, 0, 0]));
    const b = w.add({ shape: sh, position: [0, 0, 0], rotation: [0, 0, Math.sin(-a0 / 2), Math.cos(-a0 / 2)], spin: [0, 0, 20] });
    const v = new Float64Array(3);
    let deepest = 0;
    for (let i = 0; i < 60; i++) {
      w.step(H);
      for (let k = 0; k < sh.hull.length; k += 3) {
        rotate(b.q, 0, sh.hull[k]!, sh.hull[k + 1]!, sh.hull[k + 2]!, v);
        deepest = Math.max(deepest, b.p[0]! + v[0]! - wallX);
      }
    }
    console.log(`spinning hull by a wall: deepest ${(deepest * 1e3).toFixed(2)} mm past it`);
    expect(deepest).toBeLessThan(w.margin);
  });

  it("a 10-stack of box hulls stands like the boxes", () => {
    const corners: number[] = [];
    for (let i = 0; i < 8; i++) corners.push(i & 1 ? 0.5 : -0.5, i & 2 ? 0.5 : -0.5, i & 4 ? 0.5 : -0.5);
    const cube = hullShape(corners);
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const boxes = Array.from({ length: 10 }, (_, i) => w.add({ shape: cube, position: [0.002 * (i % 3), 0.5 + i * 1.0005, 0] }));
    run(w, 5);
    expect(boxes.every((b) => b.asleep)).toBe(true);
    expect(Math.abs(boxes[9]!.p[1]! - 9.5)).toBeLessThan(5e-3);
    expect(Math.abs(boxes[9]!.p[0]!)).toBeLessThan(5e-3);
  });

  it("three rock hulls stacked stay stacked", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    // the crag's flat faces down, each smaller on top
    const P = rocks()[1]!;
    const bs = [0.5, 0.4, 0.3].map((s, i) => w.add({ shape: shapeFromHull(P, s), position: [0, 0, 0], rotation: [0, 0, 0, 1], density: 2600 - 100 * i }));
    // stand each on the one below by its lowest vertex
    let top = 0;
    for (const b of bs) { b.p[1] = 0; b.p[1] = top - lowest(b) + 0.001; top = maxY(b); }
    run(w, 4);
    expect(bs.every((b) => b.asleep)).toBe(true);
    for (const b of bs) expect(Math.hypot(b.p[0]!, b.p[2]!)).toBeLessThan(0.05);
  });

  it("a pile of 50 mixed hulls settles and sleeps without passing through each other", () => {
    const r = rng(4), R = rocks();
    const pebble = hullProps(Array.from({ length: 30 }, () => r() * 2 - 1)); // 10 random points
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const bodies: Body[] = [];
    for (let i = 0; i < 50; i++) {
      const P = i % 4 < 3 ? R[i % 4]! : pebble;
      bodies.push(w.add({ shape: shapeFromHull(P, 0.22 + 0.12 * r()), position: [(i % 5) * 1.0 - 2 + 0.1 * r(), 0.5 + Math.floor(i / 5) * 0.9, ((i * 7) % 3) * 1.0 - 1], rotation: unitQuat(r), density: 2600 }));
    }
    // true penetration of every hull pair: collide's own depth (EPA) on a mirror of the poses
    const mirror = new CollisionWorld();
    mirror.params(0.05, 0);
    const hs = bodies.map((b) => mirror.add(mirror.convex((b.shape as { hull?: Float64Array }).hull!), [...b.p, ...b.q]));
    const depth = () => {
      mirror.setPoses(hs, Float64Array.from(bodies.flatMap((b) => [...b.p, ...b.q])));
      mirror.update();
      const K = mirror.contacts();
      let d = 0;
      for (let k = 0; k < K.length; k += 13) d = Math.max(d, -K[k + 3]!);
      return d;
    };
    let t = 0, asleepAt = -1;
    const steps = 600, per: number[] = [];
    for (let i = 0; i < steps; i++) {
      const t0 = performance.now(); w.step(H); t += performance.now() - t0;
      if (i % 3 === 0) per.push(depth());
      if (asleepAt < 0 && bodies.every((b) => b.asleep)) asleepAt = (i + 1) * H;
    }
    per.sort((a, b) => a - b);
    const end = depth();
    console.log(`pile of 50 hulls: ${(t / steps).toFixed(2)} ms per step over 10 s; deepest hull-hull overlap ${(per[per.length - 1]! * 1e3).toFixed(1)} mm (95th percentile of steps ${(per[Math.floor(per.length * 0.95)]! * 1e3).toFixed(1)} mm), at rest ${(end * 1e3).toFixed(2)} mm; all asleep at ${asleepAt.toFixed(2)} s`);
    expect(asleepAt).toBeGreaterThan(0);
    expect(end).toBeLessThan(5e-3);
    expect(per[Math.floor(per.length * 0.95)]!).toBeLessThan(0.04);
    for (const b of bodies) expect(lowest(b)).toBeGreaterThan(-5e-3);
    mirror.dispose();
  });

  it("a hull rests on a static field (terrain, sample path) and a field rock rests on a hull", () => {
    // rolling terrain as a field only: no analytic shape, so the hull's samples meet its sdf
    const terrain: StaticField = {
      friction: 0.7,
      sdf(x, y, z, g) {
        const h = 0.1 * Math.sin(0.5 * x) * Math.cos(0.4 * z), sx = 0.05 * Math.cos(0.5 * x) * Math.cos(0.4 * z), sz = -0.04 * Math.sin(0.5 * x) * Math.sin(0.4 * z);
        const l = Math.hypot(sx, 1, sz);
        g[0] = -sx / l; g[1] = 1 / l; g[2] = -sz / l;
        return (y - h) / l;
      },
    };
    const w = new RigidWorld();
    w.statics.push(terrain);
    const rock = w.add({ shape: shapeFromHull(rocks()[1]!, 0.6), position: [0.5, 1.2, 0.3], rotation: unitQuat(rng(1)), density: 2600 });
    const blob = fieldShape((x, y, z) => Math.hypot(x, y / 0.6, z) - 0.25, [-0.3, -0.2, -0.3], [0.3, 0.2, 0.3], { res: 20 });
    run(w, 3);
    expect(rock.asleep).toBe(true);
    // the hull's samples touch the terrain, none below it
    const t = new Float64Array(3), g = new Float64Array(3), S = rock.shape.samples;
    let lo = Infinity;
    for (let k = 0; k < S.length; k += 4) {
      rotate(rock.q, 0, S[k]!, S[k + 1]!, S[k + 2]!, t);
      lo = Math.min(lo, terrain.sdf(rock.p[0]! + t[0]!, rock.p[1]! + t[1]!, rock.p[2]! + t[2]!, g));
    }
    expect(Math.abs(lo)).toBeLessThan(3e-3);
    // a field rock dropped on the hull (samples both ways: the blob's against the hull's sdf, the hull's against the blob's)
    const top = rock.p[1]! + rock.shape.radius + 0.3;
    const f = w.add({ shape: blob, position: [rock.p[0]!, top, rock.p[2]!], density: 2000 });
    run(w, 3);
    const v = new Float64Array(3);
    rotate([-rock.q[0]!, -rock.q[1]!, -rock.q[2]!, rock.q[3]!], 0, f.p[0]! - rock.p[0]!, f.p[1]! - rock.p[1]!, f.p[2]! - rock.p[2]!, v);
    // on the hull (its centre above the hull by about its half-height), not through it and not off it
    const d = rock.shape.sdf(v[0]!, v[1]!, v[2]!, g);
    expect(f.p[1]! > rock.p[1]!).toBe(true);
    expect(d).toBeGreaterThan(0.1);
    expect(d).toBeLessThan(0.3);
  });

  it("hulls take collide's manifolds against boxes, balls and each other", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const h = w.add({ shape: shapeFromHull(rocks()[2]!, 0.4), position: [0, 0.6, 0] });
    w.add({ shape: box(0.2, 0.2, 0.2), position: [0, 1.4, 0] });
    w.add({ shape: sphere(0.15), position: [0.6, 0.3, 0] });
    run(w, 0.5);
    expect(w.contacts.length).toBeGreaterThan(0);
    // the hull's pairs carry manifold keys (|c), plus samples off the manifold's points (|x)
    const mine = w.contacts.filter((c) => c.a === h || c.b === h);
    expect(mine.some((c) => c.key.includes("|c"))).toBe(true);
    expect(mine.every((c) => c.key.includes("|c") || c.key.includes("|x"))).toBe(true);
    expect(h.shape.kind).toBe("hull");
  });
});

describe("hull determinism", () => {
  it("two identical runs of a mixed hull pile give bitwise-identical poses", () => {
    const scene = () => {
      const r = rng(8), R = rocks(), w = new RigidWorld();
      w.statics.push(groundPlane());
      for (let i = 0; i < 24; i++) w.add({ shape: shapeFromHull(R[i % 3]!, 0.25 + 0.1 * r()), position: [(i % 4) * 0.9, 0.5 + Math.floor(i / 4) * 0.8, ((i * 5) % 3) * 0.9], rotation: unitQuat(r) });
      run(w, 3);
      const out = new Float64Array(w.bodies.length * 7);
      w.bodies.forEach((b, i) => { out.set(b.p, i * 7); out.set(b.q, i * 7 + 3); });
      w.dispose();
      return out;
    };
    const a = scene(), b = scene();
    expect(Buffer.from(a.buffer).equals(Buffer.from(b.buffer))).toBe(true);
  });
});

function maxY(b: Body): number {
  const v = (b.shape as { hull?: Float64Array }).hull!, t = new Float64Array(3);
  let hi = -Infinity;
  for (let k = 0; k < v.length; k += 3) { rotate(b.q, 0, v[k]!, v[k + 1]!, v[k + 2]!, t); hi = Math.max(hi, b.p[1]! + t[1]!); }
  return hi;
}
