import { describe, expect, it } from "vitest";
import { box, RigidWorld, staticHeightfield } from "../../src/rigid";

describe("contacts at a blow-up's speeds", () => {
  it("a step stays quick however fast the bodies move over a fine height field", () => {
    const n = 300, dx = 0.01;
    const h = new Float32Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) h[j * n + i] = 0.003 * Math.sin(i * 0.7) * Math.cos(j * 0.5);
    const w = new RigidWorld({ gravity: [0, -9.81, 0], sleepSpeed: 0, iterations: 4 });
    w.statics.push(staticHeightfield(n, n, dx, dx, h, [0, 0, 0]));
    // small boxes resting on it, thrown at 30 m/s and spinning at hundreds of rad/s
    for (let k = 0; k < 12; k++) {
      const b = w.add({ shape: box(0.045, 0.015, 0.018), density: 400, position: [0.6 + 0.15 * (k % 6), 0.02, 0.8 + 0.6 * Math.floor(k / 6)] });
      b.v.set([30 * Math.cos(k), -5, 30 * Math.sin(k)]);
      b.w.set([300, -200 + 30 * k, 150]);
    }
    const t0 = performance.now();
    for (let s = 0; s < 10; s++) w.step(0.02);
    const ms = performance.now() - t0;
    expect(ms).toBeLessThan(5000);
    expect(w.bodies.every((b) => Number.isFinite(b.p[0]! + b.p[1]! + b.p[2]!))).toBe(true);
  });
});
