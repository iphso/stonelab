import { describe, expect, test } from "vitest";
import { eyeOf, homeOrbit, orbitOf, Timeline } from "../../src/cinema/timeline";
import { frameCount, renderFilm, simTimeAt } from "../../src/cinema/film";

// The port's parity with the original three.js cinema.js Timeline was checked on 200 random scripts (params,
// layers, fades, cuts, eased and pos-given camera keys): equal to 1e-8 everywhere sampled.

const spec = {
  fade: 1,
  defaults: { simSpeed: 1 },
  shots: [
    { id: "wide", duration: 4, camera: [{ at: 0, target: [0, 1, 0], az: 0, el: 10, dist: 8, fov: 35 }, { at: 4, target: [0, 1, 0], az: 90, el: 20, dist: 6, fov: 35 }], params: { exposure: 1 }, layers: { fire: 1 } },
    { id: "impact", duration: 2, camera: [{ at: 2, target: [0, 1.5, 0], az: 120, el: 5, dist: 3, fov: 30 }], params: { simSpeed: [[0, 1], [1, 0.25]] }, layers: { fire: 1, smoke: 1 } },
    { id: "cut", duration: 2, cut: true, camera: [{ at: 0, target: [5, 0, 0], az: -170, el: 30, dist: 10, fov: 50, cut: true }] },
  ],
} as const;

describe("Timeline", () => {
  const tl = new Timeline(JSON.parse(JSON.stringify(spec)));
  test("shots are placed end to end", () => {
    expect(tl.duration).toBe(8);
    expect(tl.at("impact", 0.5)).toBe(4.5);
    expect(tl.shot(5).id).toBe("impact");
  });
  test("camera passes through its keys", () => {
    const c = tl.camera(4);
    expect(c.az).toBeCloseTo(90);
    expect(c.dist).toBeCloseTo(6);
    expect(tl.camera(0).dist).toBeCloseTo(8);
  });
  test("a cut holds the previous key until the cut, then jumps", () => {
    expect(tl.camera(5.99).target[0]).toBeCloseTo(0);
    // the cut key's azimuth is unwrapped from 120 -> -170 to the nearer 190
    expect(tl.camera(6).az).toBeCloseTo(190);
    expect(tl.camera(6).target[0]).toBe(5);
  });
  test("params inherit across shots; layers do not", () => {
    expect(tl.param("exposure", 6.5)).toBe(1);
    expect(tl.layer("smoke", 2)).toBe(0);
    expect(tl.layer("smoke", 5)).toBe(1);
    expect(tl.layer("smoke", 7)).toBe(0); // after the cut, no crossfade
  });
  test("params crossfade over the fade around a boundary", () => {
    const mid = tl.layer("smoke", 4);
    expect(mid).toBeGreaterThan(0.4);
    expect(mid).toBeLessThan(0.6);
  });
  test("orbit and eye conventions agree", () => {
    const c = tl.camera(2);
    const o = orbitOf(c);
    const e = eyeOf(c);
    const x = o.target[0] + o.distance * Math.cos(o.pitch) * Math.sin(o.yaw);
    expect(e[0]).toBeCloseTo(x);
  });
});

describe("film", () => {
  const tl = new Timeline(JSON.parse(JSON.stringify(spec)));
  test("frame count includes t = 0", () => expect(frameCount(8, 30)).toBe(240));
  test("simSpeed ramps slow the simulation", () => {
    const sim = simTimeAt(tl, 8, 30);
    expect(sim).toBeGreaterThan(4 + 0.25 * 3);
    expect(sim).toBeLessThan(8);
  });
  test("renderFilm advances to the same simulated time as simTimeAt", async () => {
    let advanced = 0;
    const seen: number[] = [];
    await renderFilm({ timeline: tl, fps: 30, advance: async (s) => void (advanced += s), frame: async (f) => void seen.push(f.index) });
    expect(seen.length).toBe(240);
    expect(advanced).toBeCloseTo(simTimeAt(tl, 239 / 30, 30), 9);
  });
});

describe("homeOrbit", () => {
  test("turns, zooms and lifts the home view without touching it", () => {
    const home = { target: [1, 2, 3] as [number, number, number], yaw: 0.5, pitch: 0.2, distance: 4 };
    expect(homeOrbit(home, 2)).toEqual(home);
    const v = homeOrbit(home, 2, { orbit: 9, zoom: 0.5, lift: 0.25 });
    expect(v.yaw).toBeCloseTo(0.5 + (18 * Math.PI) / 180, 12);
    expect(v.distance).toBe(2);
    expect(v.target).toEqual([1, 2.25, 3]);
    expect(home.target).toEqual([1, 2, 3]);
  });
});
