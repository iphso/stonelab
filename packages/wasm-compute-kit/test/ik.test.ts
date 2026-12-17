import { describe, expect, it } from "vitest";
import { fixtureHumanoid, IkBody, IkSkeleton, loadIkSync } from "../src/ik";

const dist = (w: Float64Array, bone: number, t: number[]) =>
  Math.hypot(w[bone * 7]! - t[0]!, w[bone * 7 + 1]! - t[1]!, w[bone * 7 + 2]! - t[2]!);

describe("ik (wasm)", () => {
  const mod = loadIkSync();

  it("loads and builds the fixture rig", () => {
    const h = fixtureHumanoid(mod);
    expect(h.skel.ndof).toBe(57);
    expect(h.skel.njoints).toBe(20);
    expect(h.skel.jointBones[0]).toBe(h.bones.hips);
  });

  it("reaches a point, then tracks it one step per frame", () => {
    const h = fixtureHumanoid(mod);
    const b = new IkBody(h.skel);
    b.locals.set(h.locals);
    const t = [0.12, 1.25, 0.35];
    for (let i = 0; i < 20; i++) { b.point(h.bones.hand[0]!, t); b.solve(2); }
    expect(dist(b.world(), h.bones.hand[0]!, t)).toBeLessThan(2e-3);
    let worst = 0;
    for (let f = 0; f < 240; f++) {
      const s = f / 60, tg = [0.25 + 0.1 * Math.sin(2 * s), 1.15 + 0.12 * Math.cos(3 * s), 0.3 + 0.05 * Math.sin(s)];
      b.locals.set(h.locals);
      b.point(h.bones.hand[0]!, tg);
      b.solve(1);
      if (f > 30) worst = Math.max(worst, dist(b.world(), h.bones.hand[0]!, tg));
    }
    expect(worst).toBeLessThan(0.01);
    b.free();
  });

  it("writes joint outputs that rebuild the solved pose", () => {
    const h = fixtureHumanoid(mod);
    const b = new IkBody(h.skel);
    b.locals.set(h.locals);
    for (let i = 0; i < 10; i++) { b.point(h.bones.hand[1]!, [-0.15, 1.2, 0.3]); b.solve(2); }
    // copies: creating b2 below allocates, and a grown wasm memory detaches earlier views
    const out = b.out.slice(), w = b.world().slice();
    // apply out to the locals and re-solve with no tasks and zero posture pull: world must not move
    const locals = new Float64Array(h.locals);
    for (let j = 0; j < h.skel.njoints; j++) locals.set(out.subarray(j * 7, j * 7 + 7), h.skel.jointBones[j]! * 7);
    const b2 = new IkBody(h.skel, { postureGain: 0 });
    b2.locals.set(locals);
    b2.solve(0);
    const w2 = b2.world();
    for (let i = 0; i < h.skel.nbones * 7; i++) expect(Math.abs(w2[i]! - w[i]!)).toBeLessThan(1e-9);
    b.free(); b2.free();
  });

  it("builds a skeleton from JS: a 3-bone arm with an elbow hinge", () => {
    // shoulder at origin, bones along +y in their frames, rest pointing down -y
    const down = [0, 0, 1, 0]; // 180 deg about z: +y -> -y
    const parents = [-1, 0, 1, 2];
    const bind = [...down, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
    const skel = new IkSkeleton(mod, parents, bind, [
      { bone: 1, kind: "ball", stiffness: 0.2 },
      { bone: 2, kind: "hinge", a: [1, 0, 0], lim1: [0, 2.6] },
    ]);
    expect(skel.ndof).toBe(4);
    const b = new IkBody(skel);
    b.locals.set([0, 0, 0, ...down, 0, 0, 0, 0, 0, 0, 1, 0, 0.3, 0, 0, 0, 0, 1, 0, 0.3, 0, 0, 0, 0, 1]);
    const t = [0.2, -0.25, 0.25];
    for (let i = 0; i < 30; i++) { b.point(3, t); b.solve(2); }
    expect(dist(b.world(), 3, t)).toBeLessThan(1e-3);
    b.free(); skel.release();
  });
});
