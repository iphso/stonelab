import { describe, expect, it } from "vitest";
import { CONTACT_START, CONTACT_STOP, CollisionWorld, handleIndex, SELFTEST_1, selftest, SENSOR, STATIC, type Handle } from "../src/collide";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; };
}
const FAR = [950_000, 0, -950_000];

/** Ray vs sphere, the plain-TS reference. */
function raySphere(o: number[], d: number[], c: number[], r: number, tmax: number): number | null {
  const m = [o[0]! - c[0]!, o[1]! - c[1]!, o[2]! - c[2]!];
  const a = d[0]! ** 2 + d[1]! ** 2 + d[2]! ** 2, b = m[0]! * d[0]! + m[1]! * d[1]! + m[2]! * d[2]!;
  const cc = m[0]! ** 2 + m[1]! ** 2 + m[2]! ** 2 - r * r;
  if (cc <= 0) return 0;
  if (b > 0) return null;
  const disc = b * b - a * cc;
  if (disc < 0) return null;
  const t = (-b - Math.sqrt(disc)) / a;
  return t <= tmax ? t : null;
}

describe("collide (wasm)", () => {
  it("is bitwise the native build (the determinism self-test)", () => {
    expect(selftest()).toBe(SELFTEST_1);
  });

  it("batched rays match a brute-force reference, 950 km from the origin", () => {
    const w = new CollisionWorld(undefined, FAR);
    const r = rng(1), balls: number[][] = [], shapes = [w.ball(0.5), w.ball(1.2)];
    for (let i = 0; i < 2000; i++) {
      const c = [FAR[0]! + r() * 300, r() * 20, FAR[2]! + r() * 300], k = i & 1;
      balls.push([...c, k ? 1.2 : 0.5]);
      w.add(shapes[k]!, c, { flags: i % 3 ? 0 : STATIC });
    }
    w.update();
    const n = 4000, rays = new Float64Array(7 * n);
    for (let k = 0; k < n; k++) {
      const d = [1, r() * 0.2 - 0.1, r() * 2 - 1], l = Math.hypot(...d);
      rays.set([FAR[0]! - 5, r() * 20, FAR[2]! + r() * 300, d[0]! / l, d[1]! / l, d[2]! / l, 400], 7 * k);
    }
    const out = w.castRays(rays);
    for (let k = 0; k < n; k++) {
      const o = [...rays.subarray(7 * k, 7 * k + 3)], d = [...rays.subarray(7 * k + 3, 7 * k + 6)];
      let best: number | null = null, bi = -1;
      balls.forEach((b, i) => { const t = raySphere(o, d, b, b[3]!, 400); if (t !== null && (best === null || t < best)) { best = t; bi = i; } });
      expect(out[6 * k + 4]).toBe(bi);
      if (best !== null) expect(Math.abs(out[6 * k]! - best)).toBeLessThan(1e-9);
    }
    const los = w.castRays(rays, undefined, "blocked");
    for (let k = 0; k < n; k++) expect(los[6 * k] === 0).toBe(out[6 * k + 4]! >= 0);
    w.dispose();
  });

  it("pairs, groups, sensors and handles", () => {
    const w = new CollisionWorld();
    const b = w.ball(1);
    const floor = w.add(w.cuboid(50, 0.5, 50), [0, -0.5, 0], { flags: STATIC });
    const p1 = w.add(b, [0, 5, 0], { mem: 1, filter: 1 });
    const p2 = w.add(b, [0, 5.5, 0], { mem: 2, filter: 2 });     // never meets p1
    const trap = w.add(w.cuboid(2, 2, 2), [10, 0, 0], { flags: STATIC | SENSOR });
    w.update();
    expect(w.stats().pairs).toBe(0);
    w.setPose(p1, [10, 1, 0]);
    w.update();
    const s = w.stats();
    expect(s.pairs).toBe(2);   // p1 with the floor's box (fat) and with the trap
    w.remove(p2);
    const p3 = w.add(b, [0, 9, 0]);
    expect(handleIndex(p3)).toBe(handleIndex(p2));
    expect(p3).not.toBe(p2);
    expect(w.setPose(p2, [0, 0, 0])).toBe(false);  // stale handle
    expect(w.getPose(floor)![1]).toBe(-0.5);
    void trap; void CONTACT_START; void CONTACT_STOP;
    w.dispose();
  });

  it("pairs() lists sensor pairs too; speculative contacts come from disps", () => {
    const w = new CollisionWorld();
    const ball = w.ball(0.5);
    const a = w.add(ball, [0, 0, 0]), b = w.add(ball, [1.2, 0, 0]), s = w.add(ball, [0, 0.95, 0], { flags: SENSOR });
    w.update();
    const p = Array.from(w.pairs());
    // a-b (0.2 apart: fat boxes overlap, no contact), a-s (sensor, touching), b-s (boxes only)
    expect(p).toEqual([handleIndex(a), handleIndex(b), 0, handleIndex(a), handleIndex(s), 1, handleIndex(b), handleIndex(s), 0]);
    expect(w.contacts().length).toBe(0);
    w.speculative(true);
    w.setPoses([a, b], [0, 0, 0, 0, 0, 0, 1, 1.2, 0, 0, 0, 0, 0, 1], [0.15, 0, 0, -0.15, 0, 0]);
    w.update();
    const c = w.contacts();
    expect(c.length).toBe(13);
    expect(c[3]).toBeCloseTo(0.2, 12);
    w.dispose();
  });

  it("convexData: a hull's vertices, planes, loops and mass", () => {
    const w = new CollisionWorld();
    const pts: number[] = [];
    for (let i = 0; i < 8; i++) pts.push(i & 1 ? 1 : -1, i & 2 ? 0.5 : -0.5, i & 4 ? 2 : -2);
    pts.push(0, 0, 0, 0.3, 0.1, 0.2); // interior points are dropped
    const d = w.convexData(w.convex(pts))!;
    expect(d.points.length).toBe(24);
    expect(d.offsets.length - 1).toBe(6); // coplanar triangles merged: six quads
    expect(d.indices.length).toBe(24);
    expect(d.volume).toBeCloseTo(8, 10);
    for (let c = 0; c < 3; c++) expect(Math.abs(d.centroid[c]!)).toBeLessThan(1e-12);
    // box 2 x 1 x 4: Ixx = V/12 (1 + 16)
    expect(d.inertia[0]).toBeCloseTo((8 / 12) * 17, 9);
    for (let f = 0; f < 6; f++) for (let k = d.offsets[f]!; k < d.offsets[f + 1]!; k++) {
      const i = d.indices[k]!, x = d.points[i * 3]!, y = d.points[i * 3 + 1]!, z = d.points[i * 3 + 2]!;
      expect(d.planes[f * 4]! * x + d.planes[f * 4 + 1]! * y + d.planes[f * 4 + 2]! * z - d.planes[f * 4 + 3]!).toBeCloseTo(0, 12);
    }
    expect(w.convexData(w.ball(1))).toBeNull();
    w.dispose();
  });

  it("batched box queries equal one-at-a-time ones", () => {
    const w = new CollisionWorld(undefined, FAR);
    const r = rng(2), b = w.ball(0.4);
    for (let i = 0; i < 3000; i++) w.add(b, [FAR[0]! + r() * 200, r() * 5, FAR[2]! + r() * 200], { flags: i & 1 ? STATIC : 0 });
    w.update();
    const n = 500, boxes = new Float64Array(6 * n);
    for (let k = 0; k < n; k++) { const x = FAR[0]! + r() * 200, z = FAR[2]! + r() * 200; boxes.set([x - 4, 0, z - 4, x + 4, 5, z + 4], 6 * k); }
    const { offsets, items } = w.intersectAabbs(boxes);
    for (let k = 0; k < n; k++) {
      const one = [...w.intersectAabb(boxes.subarray(6 * k, 6 * k + 3), boxes.subarray(6 * k + 3, 6 * k + 6))].sort((a, b) => a - b);
      expect([...items.subarray(offsets[k]!, offsets[k + 1]!)]).toEqual(one);
    }
    w.dispose();
  });

  it("height field rays land on the surface; shapes are shared", () => {
    const w = new CollisionWorld(undefined, FAR);
    const nx = 129, nz = 129, h = new Float32Array(nx * nz);
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) h[j * nx + i] = Math.sin(i * 0.1) * 3 + Math.cos(j * 0.07) * 2;
    const hf = w.heightfield(nx, nz, 2, 2, h);
    for (let t = 0; t < 4; t++) w.add(hf, [FAR[0]! + 256 * (t & 1), 0, FAR[2]! + 256 * (t >> 1)], { flags: STATIC });
    w.update();
    const r = rng(4);
    let hits = 0;
    for (let k = 0; k < 500; k++) {
      const x = r() * 500, z = r() * 500;
      const hit = w.castRay([FAR[0]! + x, 50, FAR[2]! + z], [0, -1, 0], 100);
      if (!hit) continue;
      hits++;
      expect(hit.normal[1]).toBeGreaterThan(0);
      const lx = x % 256, lz = z % 256;
      if (lx < 255.9 && lz < 255.9) expect(Math.abs(50 - hit.t - (Math.sin(lx / 2 * 0.1) * 3 + Math.cos(lz / 2 * 0.07) * 2))).toBeLessThan(0.2);
    }
    expect(hits).toBeGreaterThan(450);
    expect(w.freeShape(hf)).toBe(false);
    w.dispose();
  });
});

/** A closed, star-shaped, bumpy sphere mesh (a subdivided octahedron), CCW from outside. */
function rockMesh(r: () => number, sub = 3): { v: number[]; i: number[] } {
  const v: number[] = [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1];
  let t: number[] = [0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5];
  const norm = (k: number) => { const l = Math.hypot(v[3 * k]!, v[3 * k + 1]!, v[3 * k + 2]!); v[3 * k]! /= l; v[3 * k + 1]! /= l; v[3 * k + 2]! /= l; };
  for (let s = 0; s < sub; s++) {
    const mid = new Map<string, number>(), nt: number[] = [];
    const m = (a: number, b: number) => {
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      let k = mid.get(key);
      if (k === undefined) { k = v.length / 3; v.push(v[3 * a]! + v[3 * b]!, v[3 * a + 1]! + v[3 * b + 1]!, v[3 * a + 2]! + v[3 * b + 2]!); norm(k); mid.set(key, k); }
      return k;
    };
    for (let f = 0; f < t.length; f += 3) {
      const [a, b, c] = [t[f]!, t[f + 1]!, t[f + 2]!], ab = m(a, b), bc = m(b, c), ca = m(c, a);
      nt.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca);
    }
    t = nt;
  }
  for (let k = 0; k < v.length / 3; k++) { const s = 0.7 + 0.6 * r(); v[3 * k]! *= s; v[3 * k + 1]! *= s; v[3 * k + 2]! *= s; }
  return { v, i: t };
}

describe("collide gaps (scale, rebuild, hull rays, per-ray filters, all hits, signed meshes)", () => {
  it("one shared shape at many scales equals baked copies, and holds a fraction of the memory", () => {
    const r = rng(11), lib = [rockMesh(r), rockMesh(r)];
    const hull: number[] = [];
    for (let k = 0; k < 400; k++) { const x = r() - 0.5, y = (r() - 0.5) * 0.6, z = r() - 0.5, l = Math.hypot(x, y, z); hull.push(x / l, y / l, z / l); }
    const shared = new CollisionWorld(undefined, FAR), baked = new CollisionWorld(undefined, FAR);
    const ids = [...lib.map((m) => shared.trimesh(m.v, m.i)), shared.convex(hull)];
    for (let n = 0; n < 120; n++) {
      const j = n % 3, k = [0.5 + 2 * r(), 0.5 + r(), 0.5 + 2 * r()];
      const src = j < 2 ? lib[j]!.v : hull, sv = src.map((x, q) => x * k[q % 3]!);
      const pose = [FAR[0]! + r() * 100, r() * 5, FAR[2]! + r() * 100, 0, Math.sin(n), 0, Math.cos(n)];
      const a = shared.add(ids[j]!, pose, { flags: STATIC, scale: k });
      const b = baked.add(j < 2 ? baked.trimesh(sv, lib[j]!.i) : baked.convex(sv), pose, { flags: STATIC });
      expect(handleIndex(a)).toBe(handleIndex(b));
      expect(shared.getScale(a)).toEqual(k);
    }
    shared.update(); baked.update();
    const n = 3000, rays = new Float64Array(7 * n), pts = new Float64Array(3 * n);
    for (let q = 0; q < n; q++) {
      const d = [r() - 0.5, -r(), r() - 0.5], l = Math.hypot(...d);
      rays.set([FAR[0]! + r() * 100, 12, FAR[2]! + r() * 100, d[0]! / l, d[1]! / l, d[2]! / l, 40], 7 * q);
      pts.set([FAR[0]! + r() * 100, r() * 6, FAR[2]! + r() * 100], 3 * q);
    }
    const ra = shared.castRays(rays), rb = baked.castRays(rays);
    let hits = 0;
    for (let q = 0; q < n; q++) {
      expect(ra[6 * q + 4]).toBe(rb[6 * q + 4]);
      if (ra[6 * q + 4]! >= 0) { hits++; expect(Math.abs(ra[6 * q]! - rb[6 * q]!)).toBeLessThan(1e-7); }
    }
    expect(hits).toBeGreaterThan(200);
    const pa = shared.projectPoints(pts, 10), pb = baked.projectPoints(pts, 10);
    for (let q = 0; q < n; q++) {
      expect(pa[6 * q + 4]).toBe(pb[6 * q + 4]);
      if (pa[6 * q + 4]! >= 0) expect(Math.abs(pa[6 * q + 3]! - pb[6 * q + 3]!)).toBeLessThan(1e-7);
    }
    // shared: 3 shapes; baked: 120
    expect(shared.memory().shapes * 20).toBeLessThan(baked.memory().shapes);
    // a scale the shape cannot take
    expect(() => shared.add(shared.ball(1), [0, 0, 0], { scale: [1, 2, 1] })).toThrow();
    expect(shared.setScale(shared.handle(0), [1, 0, 1])).toBe(false);
    expect(shared.setScale(shared.handle(0), 2)).toBe(true);
    expect(shared.getScale(shared.handle(0))).toEqual([2, 2, 2]);
    shared.dispose(); baked.dispose();
  });

  it("pending colliders go into the tree past 32; rebuild() flushes", () => {
    const w = new CollisionWorld(), b = w.ball(0.5), r = rng(3);
    for (let k = 0; k < 2000; k++) w.add(b, [r() * 300, 0, r() * 300], { flags: STATIC });
    w.update();
    for (let f = 0; f < 5; f++) {
      for (let k = 0; k < 40; k++) w.add(b, [r() * 300, 0, r() * 300], { flags: STATIC });
      w.update();
      expect(w.stats().staticPending).toBe(0);
    }
    expect(w.stats().staticInserts).toBeGreaterThanOrEqual(200);
    for (let k = 0; k < 10; k++) w.add(b, [r() * 300, 0, r() * 300], { flags: STATIC });
    w.update();
    expect(w.stats().staticPending).toBe(10);
    w.rebuild();
    expect(w.stats().staticPending).toBe(0);
    w.dispose();
  });

  it("per-ray groups in one call equal one call per class; skips and all hits", () => {
    const w = new CollisionWorld(undefined, FAR), r = rng(5);
    const sh = [w.ball(0.5), w.cuboid(0.4, 0.8, 0.4), w.capsule(0.5, 0.3)];
    const N = 1500;
    for (let k = 0; k < N; k++) w.add(sh[k % 3]!, [FAR[0]! + r() * 60, r() * 4, FAR[2]! + r() * 60], { mem: 1 << (k % 6), flags: k & 1 ? STATIC : 0 });
    w.update();
    const n = 2000, rays = new Float64Array(7 * n), groups = new Uint32Array(2 * n);
    for (let q = 0; q < n; q++) {
      const d = [1, (r() - 0.5) * 0.1, (r() - 0.5) * 0.6], l = Math.hypot(...d);
      rays.set([FAR[0]! - 2, r() * 4, FAR[2]! + r() * 60, d[0]! / l, d[1]! / l, d[2]! / l, 80], 7 * q);
      groups[2 * q] = 0xffffffff; groups[2 * q + 1] = (1 << (q % 4)) | (q % 3 ? 1 << 5 : 0);
    }
    const one = w.castRays(rays, { groups });
    for (const mask of new Set(Array.from({ length: n }, (_, q) => groups[2 * q + 1]!))) {
      const idx = [...Array(n).keys()].filter((q) => groups[2 * q + 1] === mask);
      const packed = new Float64Array(7 * idx.length);
      idx.forEach((q, j) => packed.set(rays.subarray(7 * q, 7 * q + 7), 7 * j));
      const per = w.castRays(packed, { filter: mask });
      idx.forEach((q, j) => { for (let c = 0; c < 6; c++) expect(one[6 * q + c]).toBe(per[6 * j + c]); });
    }
    // all hits, sorted, equal walking the ray with a growing skip list
    const all = w.castRaysAll(rays.subarray(0, 7 * 200), 6, { groups: groups.subarray(0, 400) });
    for (let q = 0; q < 200; q++) {
      const skip: Handle[] = [];
      for (let j = all.offsets[q]!; j < all.offsets[q + 1]!; j++) {
        const h = w.castRays(rays.subarray(7 * q, 7 * q + 7), { filter: groups[2 * q + 1]!, skip });
        expect(h[4]).toBe(all.hits[6 * j + 4]);
        expect(h[0]).toBe(all.hits[6 * j]);
        if (j > all.offsets[q]!) expect(all.hits[6 * j]!).toBeGreaterThanOrEqual(all.hits[6 * j - 6]!);
        skip.push(w.handle(all.hits[6 * j + 4]!));
      }
      if (all.offsets[q + 1]! - all.offsets[q]! < 6) expect(w.castRays(rays.subarray(7 * q, 7 * q + 7), { filter: groups[2 * q + 1]!, skip })[4]).toBe(-1);
    }
    // per-ray skips (CSR): ray q skips its own first hit
    const first = Array.from({ length: 200 }, (_, q) => one[6 * q + 4]!);
    const skip: number[] = [], offs = [0];
    first.forEach((c) => { if (c >= 0) skip.push(w.handle(c)); offs.push(skip.length); });
    const second = w.castRays(rays.subarray(0, 7 * 200), { groups: groups.subarray(0, 400), skip, skipOffsets: offs });
    for (let q = 0; q < 200; q++) {
      const k = all.offsets[q + 1]! - all.offsets[q]!;
      expect(second[6 * q + 4]).toBe(k > 1 ? all.hits[6 * (all.offsets[q]! + 1) + 4] : -1);
    }
    w.dispose();
  });

  it("closed meshes project with a sign; hull ray methods agree", () => {
    const w = new CollisionWorld(), r = rng(9), m = rockMesh(r, 2);
    const s = w.trimesh(m.v, m.i);
    w.add(s, [5, 0, 0], { flags: STATIC, scale: [2, 1, 1.5] });
    w.update();
    let inside = 0;
    const n = 2000, pts = new Float64Array(3 * n);
    for (let q = 0; q < n; q++) pts.set([5 + (r() - 0.5) * 4, (r() - 0.5) * 2, (r() - 0.5) * 3], 3 * q);
    const pr = w.projectPoints(pts, 10);
    for (let q = 0; q < n; q++) {
      // inside iff the ray from the centre through p leaves the mesh beyond p (star-shaped)
      const d = [pts[3 * q]! - 5, pts[3 * q + 1]!, pts[3 * q + 2]!], l = Math.hypot(...d);
      const h = w.castRay([5, 0, 0], [d[0]! / l, d[1]! / l, d[2]! / l], 10)!;
      if (Math.abs(h.t - l) < 1e-9) continue;
      expect(pr[6 * q + 3]! < 0).toBe(l < h.t);
      if (l < h.t) inside++;
    }
    expect(inside).toBeGreaterThan(300);
    const pts2: number[] = [];
    for (let k = 0; k < 600; k++) { const x = r() - 0.5, y = (r() - 0.5) * 0.6, z = r() - 0.5, l = Math.hypot(x, y, z); pts2.push(x / l, y / l, z / l); }
    const hull = w.convex(pts2), rays = new Float64Array(7 * 2000);
    for (let q = 0; q < 2000; q++) {
      const o = [r() * 4 - 2, r() * 4 - 2, r() * 4 - 2], t = [(r() - 0.5) * 0.5, (r() - 0.5) * 0.3, (r() - 0.5) * 0.5];
      const d = [t[0]! - o[0]!, t[1]! - o[1]!, t[2]! - o[2]!], l = Math.hypot(...d);
      rays.set([...o, d[0]! / l, d[1]! / l, d[2]! / l, 10], 7 * q);
    }
    for (const solid of [true, false]) {
      const a = w.shapeRays(hull, rays, "planes", solid), b = w.shapeRays(hull, rays, "faces", solid), g = w.shapeRays(hull, rays, "gjk", solid);
      for (let q = 0; q < 2000; q++) {
        expect(a[6 * q]! >= 0).toBe(b[6 * q]! >= 0);
        expect(Math.abs(a[6 * q]! - b[6 * q]!)).toBeLessThan(1e-12);
        if (a[6 * q]! >= 0) expect(Math.abs(a[6 * q]! - g[6 * q]!)).toBeLessThan(1e-6);
      }
    }
    w.dispose();
  });
});
