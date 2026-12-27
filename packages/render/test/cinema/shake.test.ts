import { describe, expect, it } from "vitest";
import { applyShake, impactsFromMotion, shakeAt, shakeCamera, shakeEnvelope, type BodyMotion } from "../../src/cinema/shake";
import { eyeOf } from "../../src/cinema/timeline";

describe("camera shake", () => {
  it("is still before a key, peaks just after it and dies away", () => {
    const key = { at: 2, amp: 1 };
    expect(shakeEnvelope(1.99, key)).toBe(0);
    expect(shakeEnvelope(2.05, key)).toBeGreaterThan(0.8);
    expect(shakeEnvelope(3.5, key)).toBeLessThan(0.01);
    const quiet = shakeAt(1.5, [key]);
    expect([quiet.yaw, quiet.pitch, quiet.roll, ...quiet.pos].every((x) => x === 0)).toBe(true);
    // jitters: over the first quarter second the aim moves both ways, about a degree at most
    const pitches = Array.from({ length: 30 }, (_, i) => shakeAt(2 + i / 120, [key]).pitch);
    expect(Math.max(...pitches)).toBeGreaterThan(0.1);
    expect(Math.min(...pitches)).toBeLessThan(-0.1);
    expect(Math.max(...pitches.map(Math.abs))).toBeLessThan(1.2);
  });

  it("is the same every time (a re-render shakes alike)", () => {
    const keys = [{ at: 1, amp: 1.5, freq: 9 }];
    expect(shakeAt(1.13, keys)).toEqual(shakeAt(1.13, keys));
  });

  it("turns the aim by the offsets and keeps the distance", () => {
    const eye = [0, 0, 0], target = [10, 0, 0];
    const moved = applyShake(eye, target, { yaw: 0, pitch: 1, roll: 0, pos: [0, 0, 0] });
    expect(Math.hypot(...moved.target)).toBeCloseTo(10, 6);
    expect((Math.atan2(moved.target[1], 10) * 180) / Math.PI).toBeCloseTo(1, 2);
    const rolled = applyShake(eye, target, { yaw: 0, pitch: 0, roll: 2, pos: [0.1, 0, 0] });
    expect(rolled.eye[0]).toBeCloseTo(0.1, 9);
    expect((Math.asin(Math.abs(rolled.up[2])) * 180) / Math.PI).toBeCloseTo(2, 3);
  });

  it("finds a slam in a body's motion and keys a shake there", () => {
    // a body falling freely (felt 0 g), then stopped hard over two frames at t = 1.0 s, then afloat (1 g)
    const fps = 24, frames: BodyMotion[] = [];
    for (let i = 0; i <= 48; i++) {
      const t = i / fps;
      const vy = t < 1 ? -9.81 * t : t < 1 + 2 / fps ? -9.81 * (1 - (t - 1) * 12) : 0;
      frames.push({ t, v: [0, vy, 0], w: [0, 0, 0] });
    }
    const keys = impactsFromMotion(frames);
    expect(keys.length).toBe(1);
    expect(keys[0]!.at).toBeGreaterThan(1);
    expect(keys[0]!.at).toBeLessThan(1 + 4 / fps);
    expect(keys[0]!.amp).toBeGreaterThan(0.5);
    // sinking slowly and easing to a stop over half a second: no shake
    const gentle = frames.map((f) => ({ ...f, v: [0, f.t < 1 ? -1 : -Math.max(0, 1 - (f.t - 1) / 0.5), 0] }));
    expect(impactsFromMotion(gentle)).toEqual([]);
  });
});

describe("shakeCamera", () => {
  it("keeps the eye where the offset puts it and turns the aim by the shake", () => {
    const c = { target: [10, 2, 5] as [number, number, number], az: 30, el: 10, dist: 40, fov: 40 };
    const still = shakeCamera(c, { yaw: 0, pitch: 0, roll: 0, pos: [0, 0, 0] });
    expect(still.az).toBeCloseTo(30, 9);
    expect(still.el).toBeCloseTo(10, 9);
    expect(still.target[0]).toBeCloseTo(10, 9);
    const moved = shakeCamera(c, { yaw: 0, pitch: 1, roll: 0, pos: [0, 0.2, 0] });
    // the eye moved up by the offset alone; the aim tilted a degree (the target moves round the eye)
    const e0 = eyeOf(c), e1 = eyeOf(moved);
    expect(e1[0]).toBeCloseTo(e0[0], 6);
    expect(e1[1]).toBeCloseTo(e0[1] + 0.2, 6);
    expect(Math.abs(moved.el - c.el)).toBeCloseTo(1, 3);
  });
});
