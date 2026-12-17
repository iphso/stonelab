// The collide features Loom's integration asked for, measured in one Node process (relative
// numbers: the machine runs other jobs):
//   1. scaled instances: memory of 464 placed rocks as baked copies vs one library mesh each + scale
//   2. convex-hull rays: us per ray for the plane test, the face BVH and GJK, by face count
//   3. per-ray groups: one castRays call vs one call per size class (Loom's packing)
//   npx vite-node bench/collide-gaps.ts
import { COLLIDE_WASM_BASE64, COLLIDE_WASM_SHA } from "../src/collide/collide.wasm";
import { CollisionWorld, STATIC, type CollideExports, type CollideModule } from "../src/collide";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; };
}
const median = (a: number[]) => { const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]!; };
/** A fresh module instance (its own linear memory, so its growth is this run's alone). */
function fresh(): CollideModule {
  const bytes = new Uint8Array(Buffer.from(COLLIDE_WASM_BASE64, "base64"));
  const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
  return { exports: inst.exports as unknown as CollideExports, sha: COLLIDE_WASM_SHA };
}
/** A closed bumpy rock: a subdivided octahedron, radially perturbed (2 * 4^(sub+1) triangles). */
function rock(r: () => number, sub: number): { v: Float64Array; i: Uint32Array } {
  const v: number[] = [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1];
  let t: number[] = [0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5];
  for (let s = 0; s < sub; s++) {
    const mid = new Map<number, number>(), nt: number[] = [];
    const m = (a: number, b: number) => {
      const key = Math.min(a, b) * 1e6 + Math.max(a, b);
      let k = mid.get(key);
      if (k === undefined) {
        k = v.length / 3;
        const x = v[3 * a]! + v[3 * b]!, y = v[3 * a + 1]! + v[3 * b + 1]!, z = v[3 * a + 2]! + v[3 * b + 2]!, l = Math.hypot(x, y, z);
        v.push(x / l, y / l, z / l); mid.set(key, k);
      }
      return k;
    };
    for (let f = 0; f < t.length; f += 3) {
      const a = t[f]!, b = t[f + 1]!, c = t[f + 2]!, ab = m(a, b), bc = m(b, c), ca = m(c, a);
      nt.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca);
    }
    t = nt;
  }
  const f1 = 1 + r() * 3, f2 = 1 + r() * 5;
  for (let k = 0; k < v.length / 3; k++) {
    const x = v[3 * k]!, y = v[3 * k + 1]!, z = v[3 * k + 2]!;
    const s = 1 + 0.15 * Math.sin(f1 * x + 2 * y) * Math.cos(f2 * z) + 0.05 * (r() - 0.5);
    v[3 * k] = x * s * 1.3; v[3 * k + 1] = y * s * 0.7; v[3 * k + 2] = z * s;
  }
  return { v: Float64Array.from(v), i: Uint32Array.from(t) };
}
const kb = (b: number) => (b / 1024 / 1024).toFixed(1).padStart(7) + " MB";

// ------------------------------------------------------------------------------------------------
// 1. memory: 464 rocks over 24 library meshes (Loom's rocky biome: 464 placed, ~820k triangles)
{
  const r = rng(1), N_LIB = 24, N_ROCKS = 464;
  const lib = Array.from({ length: N_LIB }, (_, j) => rock(r, j % 6 === 0 ? 3 : 4)); // 512 or 2048 tris
  const place = Array.from({ length: N_ROCKS }, (_, k) => ({ j: k % N_LIB, s: 0.4 + 3 * r(), p: [r() * 2000, r() * 20, r() * 2000, 0, Math.sin(k), 0, Math.cos(k)] }));
  const tris = place.reduce((a, x) => a + lib[x.j]!.i.length / 3, 0);
  console.log(`1. ${N_ROCKS} placed rocks over ${N_LIB} library meshes, ${(tris / 1000).toFixed(0)}k triangles placed`);
  // rays down onto the rocks: the same hits either way
  const n = 20000, rays = new Float64Array(7 * n);
  for (let q = 0; q < n; q++) { const x = place[q % N_ROCKS]!; rays.set([x.p[0]! + (r() - 0.5) * 3 * x.s, 40, x.p[2]! + (r() - 0.5) * 3 * x.s, 0, -1, 0, 80], 7 * q); }
  const run = (shared: boolean) => {
    const mod = fresh(), m0 = mod.exports.memory.buffer.byteLength;
    const w = new CollisionWorld(mod, [1000, 0, 1000]);
    const t0 = performance.now();
    const ids = shared ? lib.map((m) => w.trimesh(m.v, m.i)) : [];
    for (const x of place) {
      const m = lib[x.j]!;
      if (shared) w.add(ids[x.j]!, x.p, { flags: STATIC, scale: x.s });
      else w.add(w.trimesh(m.v.map((c) => c * x.s), m.i), x.p, { flags: STATIC });
    }
    w.update();
    const ms = performance.now() - t0;
    const mem = w.memory(), grown = mod.exports.memory.buffer.byteLength - m0;
    w.castRays(rays);
    const times: number[] = [];
    let out: Float64Array = new Float64Array(0);
    for (let k = 0; k < 7; k++) { const a = performance.now(); out = w.castRays(rays); times.push((performance.now() - a) / n * 1e3); }
    let hits = 0;
    for (let q = 0; q < n; q++) if (out[6 * q + 4]! >= 0) hits++;
    w.dispose();
    return { ms, mem, grown, us: median(times), hits };
  };
  const a = run(false), b = run(true);
  console.log(`   baked copies:  shapes ${kb(a.mem.shapes)}, total ${kb(a.mem.total)}, wasm memory +${kb(a.grown)}, build ${a.ms.toFixed(0)} ms, ray ${a.us.toFixed(2)} us (${a.hits} hits)`);
  console.log(`   shared + scale: shapes ${kb(b.mem.shapes)}, total ${kb(b.mem.total)}, wasm memory +${kb(b.grown)}, build ${b.ms.toFixed(0)} ms, ray ${b.us.toFixed(2)} us (${b.hits} hits)`);
  console.log(`   ${(a.mem.total / b.mem.total).toFixed(1)}x less held, ${(a.grown / b.grown).toFixed(1)}x less wasm memory\n`);
}

// ------------------------------------------------------------------------------------------------
// 2. hull rays by face count
{
  console.log("2. convex hull rays, us per ray (rays from around the hull at points near it; ~half hit)");
  console.log("   points  faces   planes    faces      gjk   [trimesh of the same surface]");
  const r = rng(2), w = new CollisionWorld();
  for (const np of [8, 12, 16, 24, 32, 64, 128, 256, 512, 2048]) {
    const pts: number[] = [];
    for (let k = 0; k < np; k++) { const x = r() - 0.5, y = (r() - 0.5) * 0.7, z = r() - 0.5, l = Math.hypot(x, y, z); pts.push(x / l * 1.3, y / l * 0.7, z / l); }
    const h = w.convex(pts), d = w.convexData(h)!, nf = d.offsets.length - 1;
    // the hull's surface as a trimesh (fans of its faces), for the comparison
    const ti: number[] = [];
    for (let f = 0; f < nf; f++) for (let k = d.offsets[f]! + 1; k + 1 < d.offsets[f + 1]!; k++) ti.push(d.indices[d.offsets[f]!]!, d.indices[k]!, d.indices[k + 1]!);
    const tm = w.trimesh(d.points, ti);
    const n = 20000, rays = new Float64Array(7 * n);
    for (let q = 0; q < n; q++) {
      const a = r() * Math.PI * 2, e = (r() - 0.5) * 2, o = [Math.cos(a) * 3, e, Math.sin(a) * 3];
      const t = [(r() - 0.5) * 2, (r() - 0.5) * 1, (r() - 0.5) * 2], dd = [t[0]! - o[0]!, t[1]! - o[1]!, t[2]! - o[2]!], l = Math.hypot(...dd);
      rays.set([...o, dd[0]! / l, dd[1]! / l, dd[2]! / l, 10], 7 * q);
    }
    const time = (f: () => Float64Array) => { f(); const ts: number[] = []; for (let k = 0; k < 7; k++) { const a = performance.now(); f(); ts.push((performance.now() - a) / n * 1e3); } return median(ts); };
    const tp = time(() => w.shapeRays(h, rays, "planes")), tf = time(() => w.shapeRays(h, rays, "faces")), tg = time(() => w.shapeRays(h, rays, "gjk"));
    const tt = time(() => w.shapeRays(tm, rays));
    console.log(`   ${String(np).padStart(6)} ${String(nf).padStart(6)} ${tp.toFixed(3).padStart(8)} ${tf.toFixed(3).padStart(8)} ${tg.toFixed(3).padStart(8)}   [${tt.toFixed(3)}]`);
  }
  w.dispose();
  console.log("");
}

// ------------------------------------------------------------------------------------------------
// 3. per-ray groups: one call vs one call per size class
{
  const r = rng(3), w = new CollisionWorld(undefined, [250, 0, 250]);
  const sh = [w.ball(0.3), w.cuboid(0.5, 0.5, 0.5), w.capsule(0.4, 0.2)];
  const N = 20000;
  for (let k = 0; k < N; k++) w.add(sh[k % 3]!, [r() * 500, r() * 4, r() * 500], { mem: 1 << ((k * 7) % 28), flags: k & 7 ? STATIC : 0 });
  w.update();
  console.log(`3. ${N} colliders in 28 size classes; a frame of rays from bodies of K sizes (each ray a solid-to-its-size mask)`);
  console.log("   rays   K   one call   per class   one per ray");
  for (const [n, K] of [[200, 4], [2000, 4], [2000, 12], [10000, 8]] as const) {
    const rays = new Float64Array(7 * n), groups = new Uint32Array(2 * n), masks = Array.from({ length: K }, (_, c) => ((0xfffffff << (c * 2)) & 0xfffffff) >>> 0);
    for (let q = 0; q < n; q++) {
      const a = r() * Math.PI * 2;
      rays.set([r() * 500, 1.5, r() * 500, Math.cos(a), (r() - 0.5) * 0.2, Math.sin(a), 60], 7 * q);
      groups[2 * q] = 0xffffffff; groups[2 * q + 1] = masks[(r() * K) | 0]!;
    }
    const one = () => w.castRays(rays, { groups });
    const perClass = () => {
      // Loom's raycastMany: pack each class, cast, scatter back
      const out = new Float64Array(6 * n), done = new Uint8Array(n);
      for (let a = 0; a < n; a++) {
        if (done[a]) continue;
        const mask = groups[2 * a + 1]!, idx: number[] = [];
        for (let b = a; b < n; b++) if (!done[b] && groups[2 * b + 1] === mask) { idx.push(b); done[b] = 1; }
        const packed = new Float64Array(idx.length * 7);
        idx.forEach((k, j) => packed.set(rays.subarray(k * 7, k * 7 + 7), j * 7));
        const o = w.castRays(packed, { filter: mask });
        idx.forEach((k, j) => out.set(o.subarray(6 * j, 6 * j + 6), 6 * k));
      }
      return out;
    };
    const perRay = () => {
      const out = new Float64Array(6 * n);
      for (let q = 0; q < n; q++) out.set(w.castRays(rays.subarray(7 * q, 7 * q + 7), { filter: groups[2 * q + 1]! }), 6 * q);
      return out;
    };
    const a = one(), b = perClass(), c = perRay();
    for (let k = 0; k < 6 * n; k++) if (a[k] !== b[k] || a[k] !== c[k]) throw new Error("results differ");
    const time = (f: () => unknown) => { const ts: number[] = []; for (let k = 0; k < 9; k++) { const t0 = performance.now(); f(); ts.push(performance.now() - t0); } return median(ts); };
    const t1 = time(one), t2 = time(perClass), t3 = time(perRay);
    console.log(`   ${String(n).padStart(5)} ${String(K).padStart(3)} ${t1.toFixed(2).padStart(8)} ms ${t2.toFixed(2).padStart(8)} ms ${t3.toFixed(2).padStart(9)} ms   (${(t2 / t1).toFixed(2)}x, ${(t3 / t1).toFixed(2)}x)`);
  }
  w.dispose();
}
