// The rigid solver on wasm-compute-kit's collide module: its broad phase for every pair, its
// manifolds between analytic shapes (and analytic statics), sample spheres wherever a field is.
import { describe, expect, it } from "vitest";
import {
  box, capsule, fieldShape, groundPlane, RigidWorld, sphere, staticBox, staticHeightfield, staticPlane, type Body,
} from "../../src/rigid";

const H = 1 / 60;
function run(w: RigidWorld, seconds: number): void { for (let i = 0; i < Math.round(seconds / H); i++) w.step(H); }

function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; };
}

/** Deepest overlap (m) between neighbours of an upright stack, and of the bottom box with the ground. */
function stackPenetration(boxes: Body[], half = 0.5): number {
  let pen = Math.max(0, half - boxes[0]!.p[1]!);
  for (let i = 1; i < boxes.length; i++) pen = Math.max(pen, 2 * half - (boxes[i]!.p[1]! - boxes[i - 1]!.p[1]!));
  return pen;
}

describe("contacts from collide's manifolds", () => {
  it("a 10-stack of boxes rests on face manifolds: no drift, sub-mm penetration, asleep", () => {
    const w = new RigidWorld({ iterations: 10 });
    w.statics.push(groundPlane());
    const boxes = Array.from({ length: 10 }, (_, i) => w.add({ shape: box(0.5, 0.5, 0.5), position: [0.002 * (i % 3), 0.5 + i * 1.0005, 0] }));
    w.step(H);
    // four points per face pair (the ground too), keyed by feature id
    expect(w.contacts.length).toBe(40);
    expect(w.contacts.every((c) => c.key.includes("|c"))).toBe(true);
    let pen = 0, asleepAt = -1;
    for (let i = 1; i < 300; i++) {
      w.step(H);
      if (i > 30) pen = Math.max(pen, stackPenetration(boxes));
      if (asleepAt < 0 && boxes.every((b) => b.asleep)) asleepAt = (i + 1) * H;
    }
    const top = boxes[9]!;
    console.log(`10-stack on manifolds: asleep at ${asleepAt.toFixed(2)} s, deepest ${(pen * 1e3).toFixed(3)} mm, top (${(top.p[0]! * 1e3).toFixed(2)}, ${((top.p[1]! - 9.5) * 1e3).toFixed(2)}) mm`);
    expect(asleepAt).toBeGreaterThan(0);
    expect(asleepAt).toBeLessThan(1.5);
    expect(pen).toBeLessThan(1e-3);
    expect(Math.abs(top.p[0]!)).toBeLessThan(5e-3);
    expect(Math.abs(top.p[1]! - 9.5)).toBeLessThan(5e-3);
  });

  it("a 20-stack stands at 10 iterations (sample spheres let it collapse)", () => {
    const w = new RigidWorld({ iterations: 10 });
    w.statics.push(groundPlane());
    const boxes = Array.from({ length: 20 }, (_, i) => w.add({ shape: box(0.5, 0.5, 0.5), position: [0.002 * (i % 3), 0.5 + i * 1.0005, 0] }));
    run(w, 5);
    expect(boxes.every((b) => b.asleep)).toBe(true);
    expect(stackPenetration(boxes)).toBeLessThan(1e-3);
    expect(Math.abs(boxes[19]!.p[1]! - 19.5)).toBeLessThan(0.01);
  });

  it("a capsule lies on a box: two points, the capsule at the box's top + its radius", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const b = w.add({ shape: box(1, 0.5, 1), position: [0, 0.5, 0] });
    // lying along x (rotated 90 degrees about z), a little high
    const c = w.add({ shape: capsule(0.6, 0.2), position: [0.1, 1.25, 0], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] });
    run(w, 2);
    const pair = w.contacts.filter((k) => (k.a === c && k.b === b) || (k.a === b && k.b === c));
    if (w.contacts.length) expect(pair.length).toBe(2);
    expect(Math.abs(c.p[1]! - 1.2)).toBeLessThan(2e-3);
    expect(Math.abs(b.p[1]! - 0.5)).toBeLessThan(2e-3);
    expect(c.asleep && b.asleep).toBe(true);
  });

  it("an analytic slope: stick at mu 0.6, slide at g (sin - mu cos) within 2%", () => {
    const th = (20 * Math.PI) / 180, nx = Math.sin(th), ny = Math.cos(th);
    const rot: [number, number, number, number] = [0, 0, -Math.sin(th / 2), Math.cos(th / 2)];
    const at = (d: number): [number, number, number] => [0.5 * nx + d * Math.cos(th), 0.5 * ny - d * Math.sin(th), 0];
    const hold = new RigidWorld();
    hold.statics.push(staticPlane([nx, ny, 0], [0, 0, 0], 0.6));
    const a = hold.add({ shape: box(0.5, 0.5, 0.5), position: at(0), rotation: rot, friction: 0.6 });
    run(hold, 3);
    expect(Math.hypot(a.p[0]! - at(0)[0], a.p[1]! - at(0)[1])).toBeLessThan(1e-3);
    const slide = new RigidWorld();
    slide.statics.push(staticPlane([nx, ny, 0], [0, 0, 0], 0.1));
    const b = slide.add({ shape: box(0.5, 0.5, 0.5), position: at(0), rotation: rot, friction: 0.1 });
    run(slide, 0.5);
    const p0 = [b.p[0]!, b.p[1]!];
    run(slide, 1);
    expect(slide.contacts.every((c) => c.key.includes("|c"))).toBe(true);
    const s = Math.hypot(b.p[0]! - p0[0]!, b.p[1]! - p0[1]!), want = 9.81 * (Math.sin(th) - 0.1 * Math.cos(th));
    expect(Math.abs(s / want - 1)).toBeLessThan(0.02);
  });

  it("static boxes and a height field: analytic bodies on manifolds, a field body on the sdf", () => {
    const w = new RigidWorld();
    const nx = 17, nz = 17, hs: number[] = [];
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) hs.push(0.05 * Math.sin(i * 0.4) + 0.03 * j * 0); // gentle waves along x
    const hf = staticHeightfield(nx, nz, 0.5, 0.5, hs, [-4, 0, -4]);
    w.statics.push(hf, staticBox([1, 0.25, 1], [6, 0.25, 0]));
    const ball = w.add({ shape: sphere(0.3), position: [0.1, 1, 0.2] });
    const onBox = w.add({ shape: box(0.3, 0.3, 0.3), position: [6, 1.2, 0] });
    const field = fieldShape((x, y, z) => Math.hypot(x, y, z) - 0.3, [-0.4, -0.4, -0.4], [0.4, 0.4, 0.4], { res: 24 });
    const rock = w.add({ shape: field, position: [-2, 1, 1] });
    run(w, 3);
    const g = new Float64Array(3);
    // each rests on its surface
    expect(Math.abs(hf.sdf(ball.p[0]!, ball.p[1]!, ball.p[2]!, g) - 0.3)).toBeLessThan(5e-3);
    expect(Math.abs(onBox.p[1]! - 0.8)).toBeLessThan(2e-3);
    expect(Math.abs(hf.sdf(rock.p[0]!, rock.p[1]!, rock.p[2]!, g) - 0.3)).toBeLessThan(0.02);
  });

  it("a sleeping box wakes when a ball lands on it", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const b = w.add({ shape: box(0.5, 0.5, 0.5), position: [0, 0.5, 0] });
    run(w, 2);
    expect(b.asleep).toBe(true);
    const ball = w.add({ shape: sphere(0.2), position: [0, 2, 0], density: 3000 });
    let woke = false;
    for (let i = 0; i < 60 && !woke; i++) { w.step(H); woke = !b.asleep; }
    expect(woke).toBe(true);
    run(w, 3);
    // on the box's top (the 100 kg landing presses the box a few mm into the ground)
    expect(Math.abs(ball.p[1]! - b.p[1]! - 0.7)).toBeLessThan(2e-3);
    expect(Math.abs(b.p[1]! - 0.5)).toBeLessThan(5e-3);
  });

  it("a rolling ball stays on the ground (the normal row on its centre, not its surface point)", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const b = w.add({ shape: sphere(0.2), position: [0, 0.2, 0], velocity: [2, 0, 0], spin: [0, 0, -10] });
    let lo = Infinity;
    for (let i = 0; i < 120; i++) { w.step(H); lo = Math.min(lo, b.p[1]!); }
    // (keeping the surface point as the anchor sank it 2.7 mm a step: below the ground in a second)
    expect(lo).toBeGreaterThan(0.199);
    expect(b.p[0]!).toBeGreaterThan(3.5);
    expect(Math.abs(b.v[0]! + b.w[2]! * 0.2)).toBeLessThan(0.05); // rolling, not sliding
  });
});

describe("collide's broad phase", () => {
  it("finds every pair brute force does, through motion (mixed shapes and fields)", () => {
    const r = rng(11);
    const w = new RigidWorld({ gravity: [0, 0, 0], sleepSpeed: 0 });
    const blob = fieldShape((x, y, z) => Math.hypot(x / 1.3, y, z) - 0.35, [-0.5, -0.4, -0.4], [0.5, 0.4, 0.4], { res: 16, samples: 24 });
    const shapes = [sphere(0.3), box(0.3, 0.2, 0.4), capsule(0.3, 0.15), blob];
    for (let i = 0; i < 300; i++) {
      w.add({
        shape: shapes[i % 4]!, density: i % 23 === 0 ? 0 : 1000,
        position: [r() * 12, r() * 4, r() * 12], rotation: [r() - 0.5, r() - 0.5, r() - 0.5, r() - 0.5].map((x, _i, q) => x / Math.hypot(...q)) as [number, number, number, number],
        velocity: [r() * 4 - 2, r() * 4 - 2, r() * 4 - 2],
      });
    }
    let checked = 0;
    for (let step = 0; step < 30; step++) {
      // brute force at the step's start poses: shapes' boxes (fields: their sphere) within margin + motion
      const B = w.bodies, box6 = B.map((b) => aabb(b, w.margin + (b.active ? Math.hypot(b.v[0]!, b.v[1]!, b.v[2]!) * H : 0)));
      const want = new Set<string>();
      for (let i = 0; i < B.length; i++) for (let j = i + 1; j < B.length; j++) {
        if (!B[i]!.active && !B[j]!.active) continue;
        const a = box6[i]!, b = box6[j]!;
        if (a[0]! <= b[3]! && b[0]! <= a[3]! && a[1]! <= b[4]! && b[1]! <= a[4]! && a[2]! <= b[5]! && b[2]! <= a[5]!) want.add(`${Math.min(B[i]!.id, B[j]!.id)}|${Math.max(B[i]!.id, B[j]!.id)}`);
      }
      w.step(H);
      const got = new Set(w.pairs.map(([a, b]) => `${a.id}|${b.id}`));
      for (const k of want) expect(got.has(k), `step ${step}: ${k}`).toBe(true);
      // and in (lower id, higher id) order
      for (let i = 1; i < w.pairs.length; i++) {
        const [a0, b0] = w.pairs[i - 1]!, [a1, b1] = w.pairs[i]!;
        expect(a0.id < a1.id || (a0.id === a1.id && b0.id < b1.id)).toBe(true);
      }
      checked += want.size;
    }
    expect(checked).toBeGreaterThan(100);
  });

  it("sphere-sphere contacts are exactly the pairs brute force finds within margin + motion", () => {
    const r = rng(5);
    const w = new RigidWorld({ gravity: [0, 0, 0], sleepSpeed: 0 });
    for (let i = 0; i < 400; i++) {
      w.add({ shape: sphere(0.2 + 0.2 * r()), position: [r() * 10, r() * 3, r() * 10], velocity: [r() * 6 - 3, r() * 6 - 3, r() * 6 - 3] });
    }
    for (let step = 0; step < 20; step++) {
      const B = w.bodies, want = new Set<string>();
      for (let i = 0; i < B.length; i++) for (let j = i + 1; j < B.length; j++) {
        const a = B[i]!, b = B[j]!;
        const sw = (x: Body) => Math.hypot(x.v[0]!, x.v[1]!, x.v[2]!) + Math.hypot(x.w[0]!, x.w[1]!, x.w[2]!) * x.shape.radius;
        const m = w.margin + (sw(a) + sw(b)) * H;
        const d = Math.hypot(a.p[0]! - b.p[0]!, a.p[1]! - b.p[1]!, a.p[2]! - b.p[2]!) - a.shape.radius - b.shape.radius;
        if (d < m) want.add(`${a.id}|${b.id}`);
      }
      w.step(H);
      const got = new Set(w.contacts.map((c) => `${Math.min(c.a.id, c.b!.id)}|${Math.max(c.a.id, c.b!.id)}`));
      expect([...got].sort()).toEqual([...want].sort());
    }
  });
});

describe("determinism", () => {
  it("two identical runs give bitwise-identical poses", () => {
    const scene = () => {
      const w = new RigidWorld();
      w.statics.push(groundPlane());
      const r = rng(3);
      const blob = fieldShape((x, y, z) => Math.hypot(x, y / 0.7, z) - 0.3, [-0.4, -0.3, -0.4], [0.4, 0.3, 0.4], { res: 16, samples: 24 });
      const shapes = [sphere(0.25), box(0.3, 0.2, 0.25), capsule(0.25, 0.12), blob];
      for (let i = 0; i < 60; i++) {
        w.add({ shape: shapes[i % 4]!, position: [r() * 3, 0.5 + r() * 6, r() * 3], rotation: [r() - 0.5, r() - 0.5, r() - 0.5, 1].map((x, _i, q) => x / Math.hypot(...q)) as [number, number, number, number] });
      }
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

/** World box of a body's collision shape grown by g (fields: their bounding sphere). */
function aabb(b: Body, g: number): number[] {
  const s = b.shape, q = b.q, x = q[0]!, y = q[1]!, z = q[2]!, w = q[3]!;
  const R = [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
  let e: number[];
  if (s.kind === "box") { const d = s.dims!; e = [0, 1, 2].map((i) => Math.abs(R[i * 3]!) * d[0]! + Math.abs(R[i * 3 + 1]!) * d[1]! + Math.abs(R[i * 3 + 2]!) * d[2]!); }
  else if (s.kind === "capsule") { const d = s.dims!; e = [0, 1, 2].map((i) => Math.abs(R[i * 3 + 1]!) * d[0]! + d[1]!); }
  else e = [s.radius, s.radius, s.radius];
  return [b.p[0]! - e[0]! - g, b.p[1]! - e[1]! - g, b.p[2]! - e[2]! - g, b.p[0]! + e[0]! + g, b.p[1]! + e[1]! + g, b.p[2]! + e[2]! + g];
}
