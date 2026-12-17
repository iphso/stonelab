import { describe, expect, it } from "vitest";
import { TankMover } from "../../src/liquid/relocate.js";

const FRAME = 1 / 60;

describe("the roaming tank's mover", () => {
  const dx = 1 / 32;
  const cells: [number, number] = [128, 128];

  it("follows a target sailing slowly, shown all the way", () => {
    const mover = new TankMover({ dx, cells });
    const centre: [number, number] = [0, 0];
    let x = 0;
    let lowest = 1;
    for (let f = 0; f < 600; f++) {
      x += 0.6 * FRAME;
      const move = mover.update([x - centre[0], -centre[1]], FRAME, FRAME);
      if (move.shift) centre[0] += move.shift[0] * dx;
      lowest = Math.min(lowest, move.presence);
    }
    expect(lowest).toBe(1);
    expect(Math.abs(centre[0] - x)).toBeLessThan(0.1);
  });

  it("fades out for a big move, jumps once the view is still, settles, and fades back in", () => {
    const mover = new TankMover({ dx, cells });
    const centre: [number, number] = [0, 0];
    const phases: string[] = [];
    let target: [number, number] = [0, 0];
    for (let f = 0; f < 400; f++) {
      // A fast pan for the first half second, 200 m away, then still.
      if (f < 30) target = [(200 * (f + 1)) / 30, 50 * ((f + 1) / 30)];
      const move = mover.update([target[0] - centre[0], target[1] - centre[1]], FRAME, FRAME);
      if (move.shift) {
        centre[0] += move.shift[0] * dx;
        centre[1] += move.shift[1] * dx;
      }
      if (phases.at(-1) !== move.phase) phases.push(move.phase);
      // Never jumps while shown.
      if (move.shift && move.presence > 0) expect(Math.max(...move.shift.map(Math.abs))).toBeLessThanOrEqual(4);
    }
    // (Leaving from the first frame: it already puts the target 6.7 m off.)
    expect(phases).toEqual(["leaving", "away", "settling", "arriving", "shown"]);
    expect(Math.hypot(centre[0] - 200, centre[1] - 50)).toBeLessThan(dx * 2);
    expect(mover.presence).toBe(1);
  });

  it("stays hidden while the view keeps moving", () => {
    const mover = new TankMover({ dx, cells });
    const centre: [number, number] = [0, 0];
    let last = mover.update([0, 0], FRAME, FRAME);
    for (let f = 0; f < 300; f++) {
      const x = 5 * f * FRAME * 10;
      last = mover.update([x - centre[0], 0], FRAME, FRAME);
      if (last.shift) centre[0] += last.shift[0] * dx;
    }
    expect(last.phase).toBe("away");
    expect(last.presence).toBe(0);
  });
});
