import { describe, expect, it } from "vitest";
import { box, fieldProps, fieldShape, groundPlane, RigidWorld, shapeFromProps, sphere, type StaticField } from "../../src/rigid";

const H = 1 / 60;

function run(w: RigidWorld, seconds: number): void { for (let i = 0; i < Math.round(seconds / H); i++) w.step(H); }

/** A plane through the origin tilted by theta about z (rising toward -x). */
function incline(theta: number, friction: number): StaticField {
  const nx = Math.sin(theta), ny = Math.cos(theta);
  return { friction, sdf(x, y, _z, g) { g[0] = nx; g[1] = ny; g[2] = 0; return x * nx + y * ny; } };
}

describe("AVBD rigid bodies", () => {
  it("a box comes to rest on the ground", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const b = w.add({ shape: box(0.5, 0.5, 0.5), position: [0, 2, 0], rotation: [0.1, 0.2, 0.05, 0.97] });
    run(w, 4);
    expect(b.p[1]).toBeGreaterThan(0.495);
    expect(b.p[1]).toBeLessThan(0.505);
    expect(w.energy()).toBeLessThan(1e-3);
  });

  it("a sphere rests at its radius", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const b = w.add({ shape: sphere(0.3), position: [0, 1, 0] });
    run(w, 3);
    expect(Math.abs(b.p[1]! - 0.3)).toBeLessThan(2e-3);
  });

  it("a stack of 10 boxes stands at 10 iterations and settles at 20", () => {
    for (const iterations of [10, 20]) {
      const w = new RigidWorld({ iterations });
      w.statics.push(groundPlane());
      const boxes = Array.from({ length: 10 }, (_, i) => w.add({ shape: box(0.5, 0.5, 0.5), position: [0.002 * (i % 3), 0.5 + i * 1.0005, 0] }));
      let colours = 0;
      for (let i = 0; i < 300; i++) { w.step(H); colours = Math.max(colours, w.colours); }
      const top = boxes[9]!;
      expect(Math.abs(top.p[0]!)).toBeLessThan(0.02);
      expect(Math.abs(top.p[1]! - 9.5)).toBeLessThan(0.03);
      expect(colours).toBeGreaterThanOrEqual(2);
      // at 10 the top box rocks at a few cm/s of rim speed until the island sleeps; at 20 it settles first
      if (iterations === 20) expect(w.energy() / 10).toBeLessThan(1e-2);
      console.log(`10-stack, ${iterations} iterations: asleep ${boxes.filter((b) => b.asleep).length}/10`);
    }
  });

  it("a 1000:1 mass ratio: a heavy block on a light one", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const light = w.add({ shape: box(0.25, 0.25, 0.25), density: 100, position: [0, 0.25, 0] });
    const heavy = w.add({ shape: box(1, 0.5, 1), density: 100 * 1000 / 32, position: [0, 1.0, 0] });
    expect(heavy.mass / light.mass).toBeCloseTo(1000, 0);
    run(w, 4);
    expect(Math.abs(light.p[1]! - 0.25)).toBeLessThan(0.01);
    expect(Math.abs(heavy.p[1]! - 1.0)).toBeLessThan(0.02);
  });

  it("static friction holds a box on a 20 degree slope; low friction slides at g (sin - mu cos)", () => {
    const th = (20 * Math.PI) / 180;
    const nx = Math.sin(th), ny = Math.cos(th);
    const rot: [number, number, number, number] = [0, 0, -Math.sin(th / 2), Math.cos(th / 2)];
    // sits on the slope, rotated with it
    const at = (d: number): [number, number, number] => [0.5 * nx + d * Math.cos(th), 0.5 * ny - d * Math.sin(th), 0];
    const hold = new RigidWorld();
    hold.statics.push(incline(th, 0.6));
    const a = hold.add({ shape: box(0.5, 0.5, 0.5), position: at(0), rotation: rot, friction: 0.6 });
    run(hold, 3);
    expect(Math.hypot(a.p[0]! - at(0)[0], a.p[1]! - at(0)[1])).toBeLessThan(0.01);

    const slide = new RigidWorld();
    slide.statics.push(incline(th, 0.1));
    const b = slide.add({ shape: box(0.5, 0.5, 0.5), position: at(0), rotation: rot, friction: 0.1 });
    run(slide, 0.5);
    const p0 = [b.p[0]!, b.p[1]!];
    run(slide, 1);
    const s = Math.hypot(b.p[0]! - p0[0]!, b.p[1]! - p0[1]!);
    // over 1 s from t = 0.5: s = a (1.5^2 - 0.5^2) / 2 = a
    const expectA = 9.81 * (Math.sin(th) - 0.1 * Math.cos(th));
    expect(s / expectA).toBeGreaterThan(0.9);
    expect(s / expectA).toBeLessThan(1.1);
  });
});

describe("field shapes and the host API", () => {
  it("a field box has the analytic box's mass properties, and rests like it", () => {
    // a 2 x 1 x 0.5 box, rotated 30 degrees about z and offset, as a plain distance function
    const c = Math.cos(Math.PI / 6), s = Math.sin(Math.PI / 6);
    const dist = (x: number, y: number, z: number) => {
      const lx = c * (x - 3) + s * (y - 1), ly = -s * (x - 3) + c * (y - 1), lz = z + 2;
      const qx = Math.abs(lx) - 1, qy = Math.abs(ly) - 0.5, qz = Math.abs(lz) - 0.25;
      return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qy, qz), 0);
    };
    const f = fieldShape(dist, [1.5, -0.5, -2.6], [4.5, 2.5, -1.4], { res: 48 });
    const ref = box(1, 0.5, 0.25);
    expect(Math.abs(f.volume / ref.volume - 1)).toBeLessThan(0.01);
    expect(f.frame.com[0]).toBeCloseTo(3, 2); expect(f.frame.com[1]).toBeCloseTo(1, 2); expect(f.frame.com[2]).toBeCloseTo(-2, 2);
    const fi = [...f.inertia].sort((a, b) => a - b), ri = [...ref.inertia].sort((a, b) => a - b);
    for (let i = 0; i < 3; i++) expect(fi[i]! / ri[i]!).toBeGreaterThan(0.9), expect(fi[i]! / ri[i]!).toBeLessThan(1.1);
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const b = w.add({ shape: f, position: [0, 3, 0], rotation: [0.2, 0.1, 0.3, 0.93] });
    run(w, 5);
    // lands on its largest face: the centre 0.25 above the ground
    expect(Math.abs(b.p[1]! - 0.25)).toBeLessThan(0.02);
  });

  it("sleeps when still, wakes when struck; an impulse gives m dv", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const b = w.add({ shape: box(0.5, 0.5, 0.5), position: [0, 0.5, 0] });
    run(w, 2);
    expect(b.asleep).toBe(true);
    b.applyImpulse(b.mass * 2, 0, 0, b.p[0]!, b.p[1]!, b.p[2]!);
    expect(b.asleep).toBe(false);
    expect(b.v[0]).toBeCloseTo(2, 6);
    w.step(H);
    expect(b.p[0]!).toBeGreaterThan(0.02);
    // an off-centre impulse spins it
    const c = w.add({ shape: box(0.5, 0.5, 0.5), position: [5, 3, 0] });
    c.applyImpulse(0, 0, 10, c.p[0]! + 0.5, c.p[1]!, c.p[2]!);
    expect(Math.abs(c.w[1]!)).toBeGreaterThan(0);
  });

  it("a force carried by a resting body: a weight on a box loads its contacts", () => {
    const w = new RigidWorld();
    w.statics.push(groundPlane());
    const b = w.add({ shape: box(0.5, 0.5, 0.5), position: [0, 0.5, 0] });
    for (let i = 0; i < 60; i++) { b.applyForce(0, -1000 * 9.81, 0, 0.3, 1, 0); w.step(H); }
    let ln = 0;
    for (const c of w.contacts) ln -= c.lambda[0]!;
    expect(ln / ((b.mass + 1000) * 9.81)).toBeCloseTo(1, 1);
  });
});

describe("measured once, placed at any scale", () => {
  it("shapeFromProps(scale 2) matches measuring the scaled field", () => {
    const unit = (x: number, y: number, z: number) => Math.hypot(x / 1.5, y, z / 0.7) - 0.5; // an ellipsoid-ish field
    const P = fieldProps(unit, [-1, -0.6, -0.5], [1, 0.6, 0.5], { res: 32 });
    const placed = shapeFromProps(unit, P, 2 / 32 / 4, 2);
    const direct = fieldShape((x, y, z) => 2 * unit(x / 2, y / 2, z / 2), [-2, -1.2, -1], [2, 1.2, 1], { res: 32 });
    expect(placed.volume / direct.volume).toBeCloseTo(1, 3);
    for (let i = 0; i < 3; i++) expect(placed.inertia[i]! / direct.inertia[i]!).toBeCloseTo(1, 3);
    const g = new Float64Array(3), h = new Float64Array(3);
    for (const p of [[0.3, 0.9, 0.1], [1.2, -0.2, 0.4], [0, 0, 0]] as const) {
      expect(placed.sdf(p[0], p[1], p[2], g)).toBeCloseTo(direct.sdf(p[0], p[1], p[2], h), 2);
    }
  });
});
