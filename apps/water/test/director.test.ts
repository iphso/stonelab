import { OrbitCamera, type Vec3 } from "webgpu-compute-kit";
import { describe, expect, it } from "vitest";
import { clearDistance, Director, interestFromMoments, smoothDamp, type Interest } from "../src/director.js";
import { defaultCamera } from "@stonelab/physics/liquid/setup";

const domain: Vec3 = [3.22, 1, 1];

/** A wave running along +x near the far wall, in a shallow layer of water. */
const wave: Interest = {
  liquidCenter: [1.6, 0.15, 0.5],
  liquidSpread: [0.9, 0.08, 0.28],
  actionCenter: [2.6, 0.3, 0.5],
  actionSpread: [0.3, 0.15, 0.28],
  energy: 2,
  flow: [1.5, 0],
};

function fly(camera: OrbitCamera, interest: Interest | null, seconds: number, dt = 1 / 60): Vec3[] {
  const director = new Director(domain);
  const eyes: Vec3[] = [];
  for (let t = 0; t < seconds; t += dt) {
    director.update(camera, interest, dt, 16 / 9);
    eyes.push(camera.eye);
  }
  return eyes;
}

describe("smoothDamp", () => {
  it("settles on the goal without overshooting", () => {
    let [x, v] = [0, 0];
    let peak = 0;
    for (let i = 0; i < 600; i++) {
      [x, v] = smoothDamp(x, v, 1, 0.5, 1 / 60);
      peak = Math.max(peak, x);
    }
    expect(x).toBeCloseTo(1, 4);
    expect(peak).toBeLessThanOrEqual(1 + 1e-9);
  });
});

describe("interestFromMoments", () => {
  it("recovers centroids and spreads from raw moments", () => {
    // Two particles at x = 1 and 3 (y = z = 0), the second moving at 2 m/s along x.
    const m = [2, 4, 0, 0, 10, 0, 0, 4, 12, 0, 0, 36, 0, 0, 8, 0];
    const it = interestFromMoments(m)!;
    expect(it.liquidCenter[0]).toBeCloseTo(2);
    expect(it.liquidSpread[0]).toBeCloseTo(1);
    expect(it.actionCenter[0]).toBeCloseTo(3);
    expect(it.actionSpread[0]).toBeCloseTo(0);
    expect(it.energy).toBeCloseTo(2);
    expect(it.flow[0]).toBeCloseTo(2);
  });

  it("refuses an empty or broken sample", () => {
    expect(interestFromMoments(new Array(16).fill(0))).toBeNull();
    expect(interestFromMoments([1, NaN, ...new Array(14).fill(0)])).toBeNull();
  });
});

describe("clearDistance", () => {
  it("is where the ray from the target leaves the grown tank", () => {
    // Looking straight along -z from the front (yaw 0, pitch 0): the eye must clear z = 1 + 0.1.
    expect(clearDistance({ yaw: 0, pitch: 0, target: [1, 0.5, 0.5] }, domain, 0.1)).toBeCloseTo(0.6);
    // A target outside the tank needs no clearance.
    expect(clearDistance({ yaw: 0, pitch: 0, target: [1, 0.5, 5] }, domain, 0.1)).toBe(0);
  });
});

describe("Director", () => {
  it("holds still at first, then circles one way round the tank", () => {
    const camera = defaultCamera(domain);
    const startYaw = camera.yaw;
    const director = new Director(domain);
    for (let i = 0; i < 30; i++) director.update(camera, wave, 1 / 60, 16 / 9);
    expect(Math.abs(camera.yaw - startYaw)).toBeLessThan(0.01);
    let last = camera.yaw;
    for (let i = 0; i < 60 * 120; i++) {
      director.update(camera, wave, 1 / 60, 16 / 9);
      expect(camera.yaw).toBeGreaterThanOrEqual(last);
      last = camera.yaw;
    }
    // Two minutes at a ~50 s loop: well past one full turn.
    expect(camera.yaw - startYaw).toBeGreaterThan(2 * Math.PI);
  });

  it("lingers broadside to the flow and hurries past head-on", () => {
    const camera = defaultCamera(domain);
    const director = new Director(domain);
    // Seconds spent per radian of arc, in each kind of view.
    const spent: Record<"broadside" | "headOn", [number, number]> = { broadside: [0, 0], headOn: [0, 0] };
    let prev = camera.yaw;
    for (let i = 0; i < 60 * 200; i++) {
      director.update(camera, wave, 1 / 60, 16 / 9);
      // The flow runs along x: yaw 0 or pi looks across it, pi/2 or 3pi/2 along it.
      const along = Math.abs(Math.sin(camera.yaw));
      const kind = along < 0.3 ? spent.broadside : along > 0.95 ? spent.headOn : null;
      if (kind && i > 60 * 10) {
        kind[0] += 1 / 60;
        kind[1] += camera.yaw - prev;
      }
      prev = camera.yaw;
    }
    const broadTime = spent.broadside[0]! / spent.broadside[1]!;
    const headTime = spent.headOn[0]! / spent.headOn[1]!;
    expect(broadTime / headTime).toBeGreaterThan(3);
  });

  it("never puts the eye inside the tank or below the ground", () => {
    const camera = defaultCamera(domain);
    for (const eye of fly(camera, wave, 120)) {
      const inside = eye.every((c, a) => c > 0 && c < domain[a]!);
      expect(inside).toBe(false);
      expect(eye[1]).toBeGreaterThan(0);
    }
  });

  it("is deterministic, and copes with no measurement at all", () => {
    const a = fly(defaultCamera(domain), wave, 20);
    const b = fly(defaultCamera(domain), wave, 20);
    expect(a).toEqual(b);
    const blind = fly(defaultCamera(domain), null, 20);
    expect(blind.every((e) => e.every(Number.isFinite))).toBe(true);
  });
});
