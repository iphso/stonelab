// Whole-body IK in wasm, the same scene as ik/examples/bench.rs, driven through the TS API (so the
// JS side of a frame -- writing the pose and the task records -- is in the timing):
//   npx vite-node bench/ik.ts
import { fixtureHumanoid, IkBody, loadIkSync } from "../src/ik";

const mod = loadIkSync();
const h = fixtureHumanoid(mod);
console.log(`bones ${h.skel.nbones} joints ${h.skel.njoints} dofs ${h.skel.ndof}`);
const B = h.bones;
const qexp = (x: number, y: number, z: number): [number, number, number, number] => {
  const t = Math.hypot(x, y, z);
  if (t < 1e-12) return [0, 0, 0, 1];
  const s = Math.sin(t / 2) / t;
  return [x * s, y * s, z * s, Math.cos(t / 2)];
};
const qmul = (a: number[], b: number[]) => [
  a[3]! * b[0]! + a[0]! * b[3]! + a[1]! * b[2]! - a[2]! * b[1]!,
  a[3]! * b[1]! - a[0]! * b[2]! + a[1]! * b[3]! + a[2]! * b[0]!,
  a[3]! * b[2]! + a[0]! * b[1]! - a[1]! * b[0]! + a[2]! * b[3]!,
  a[3]! * b[3]! - a[0]! * b[0]! - a[1]! * b[1]! - a[2]! * b[2]!,
];

for (const [name, full, steps] of [["upper body, 1 step", false, 1], ["full body, 1 step", true, 1], ["full body, 2 steps", true, 2]] as const) {
  const b = new IkBody(h.skel);
  b.locals.set(h.locals);
  b.solve(0);
  const w0 = b.world();
  const foot0 = [0, 1].map((i) => Array.from(w0.subarray(B.foot[i]! * 7, B.foot[i]! * 7 + 7)));
  const frames = 20000;
  const locals = new Float64Array(h.locals);
  let err = 0;
  const o = B.spine[1]! * 7 + 3, sq = Array.from(h.locals.subarray(o, o + 4));
  const t0 = performance.now();
  for (let f = 0; f < frames; f++) {
    const t = f / 60;
    const q = qmul(sq, qexp(0.05 * Math.sin(1.3 * t), 0.08 * Math.sin(t), 0));
    locals[o] = q[0]!; locals[o + 1] = q[1]!; locals[o + 2] = q[2]!; locals[o + 3] = q[3]!;
    b.locals.set(locals);
    const tgt = [-0.05 + 0.1 * Math.sin(2 * t), 1.1 + 0.1 * Math.cos(1.7 * t), 0.35] as const;
    b.pose(B.hand[1]!, tgt, qexp(-1.2, 0.2 * Math.sin(t), 0));
    b.rel(B.hand[1]!, [0, 0.08, 0.12], B.hand[0]!, [0, 0.08, 0]);
    b.aimAt(B.head, [0, 0, 1], [0.5 * Math.sin(t), 1.4, 3], [0, 0, 0], { w: 0.5 });
    if (full) {
      for (const i of [0, 1]) {
        const p = foot0[i]!;
        b.pose(B.foot[i]!, [p[0]!, p[1]! + 0.05 * Math.max(0, Math.sin(t + i)), p[2]!], [p[3]!, p[4]!, p[5]!, p[6]!], [0, 0, 0], { w: 3, wr: 1 });
      }
      b.plane([0, 1, 0], 0, 4);
    }
    b.solve(steps);
    if (f > 60 && f % 50 === 0) {
      const w = b.world(), k = B.hand[1]! * 7;
      err = Math.max(err, Math.hypot(w[k]! - tgt[0], w[k + 1]! - tgt[1], w[k + 2]! - tgt[2]));
    }
  }
  const dt = (performance.now() - t0) / frames;
  console.log(`${name.padEnd(20)}: ${(dt * 1000).toFixed(2).padStart(7)} us/solve (${Math.round(1000 / dt)} solves/s)  lead-hand max err ${(err * 1000).toFixed(1)} mm`);
  b.free();
}
