import { describe, expect, it } from "vitest";
import { OrbitCamera } from "../src/render/camera.js";

describe("OrbitCamera", () => {
  it("casts the center ray straight at the target", () => {
    const cam = new OrbitCamera({ target: [1, 2, 3], yaw: 0.7, pitch: 0.3, distance: 5 });
    const { origin, direction } = cam.ray(0, 0, 1.6);
    const toTarget = cam.target.map((t, i) => t - origin[i]!);
    const len = Math.hypot(...toTarget);
    toTarget.forEach((c, i) => expect(direction[i]!).toBeCloseTo(c / len, 6));
  });

  it("puts NDC corners at the edges of the vertical field of view", () => {
    const cam = new OrbitCamera({ fovY: Math.PI / 2, pitch: 0, yaw: 0, target: [0, 0, 0], distance: 1 });
    const { direction } = cam.ray(0, 1, 1);
    // 90 degree vertical FOV: the top-center ray is 45 degrees above forward (-z).
    expect(direction[1]).toBeCloseTo(Math.SQRT1_2, 6);
    expect(direction[2]).toBeCloseTo(-Math.SQRT1_2, 6);
  });

  it("pans the target within the view plane only", () => {
    const cam = new OrbitCamera({ target: [0, 0, 0], yaw: 0.4, pitch: 0.2, distance: 3 });
    const { forward } = cam.basis();
    cam.pan(0.5, -0.25);
    const moved = cam.target;
    expect(moved[0] * forward[0] + moved[1] * forward[1] + moved[2] * forward[2]).toBeCloseTo(0, 6);
    expect(Math.hypot(...moved)).toBeCloseTo(Math.hypot(0.5, 0.25), 6);
  });

  it("frames a box exactly: its outermost corner lands on the edge of the view", () => {
    const cam = new OrbitCamera({ target: [1, 0.5, 0.5], yaw: 0.6, pitch: 0.35, fovY: 0.8 });
    const min: [number, number, number] = [0, 0, 0];
    const max: [number, number, number] = [2, 1, 1];
    const aspect = 16 / 9;
    cam.distance = cam.distanceToFrame(min, max, aspect);
    const viewProj = cam.viewProj(aspect);
    let edge = 0;
    for (let n = 0; n < 8; n++) {
      const p = [n & 1 ? max[0] : min[0], n & 2 ? max[1] : min[1], n & 4 ? max[2] : min[2], 1];
      const clip = [0, 1, 3].map((r) => p.reduce((s, v, c) => s + viewProj[c * 4 + r]! * v, 0));
      edge = Math.max(edge, Math.abs(clip[0]! / clip[2]!), Math.abs(clip[1]! / clip[2]!));
    }
    expect(edge).toBeCloseTo(1, 6);
    expect(cam.distanceToFrame(min, max, aspect, 1.2)).toBeGreaterThan(cam.distance);
  });

  it("clamps pitch to its limits and resets to home", () => {
    const cam = new OrbitCamera({ pitch: 0.3, minPitch: 0.05, maxPitch: 1.2 });
    cam.orbit(0, -5);
    expect(cam.pitch).toBe(0.05);
    cam.orbit(1, 10);
    expect(cam.pitch).toBe(1.2);
    cam.pan(1, 1);
    cam.reset();
    expect(cam.pitch).toBe(0.3);
    expect(cam.target).toEqual([0.5, 0.5, 0.5]);
  });
});
