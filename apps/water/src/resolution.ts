/**
 * Automatic render-resolution scaling, from a signal every browser gives: whether the frame
 * loop had to skip a frame because the GPU was still busy with earlier ones (main.ts's
 * frames-in-flight cap). GPU timestamp queries would say more, but phones and Safari often
 * don't have them.
 *
 * - Down: more than SKIP_HIGH of the frames in a window were skipped -> one step lower. The
 *   next window checks it helped (skips fell by at least a quarter); if not, the frame is bound
 *   by something resolution doesn't touch (the simulation), so the step is undone and lowering
 *   rests for REST_S.
 * - Up: a quiet stretch (no skips) -> one step higher, as a probe on probation for PROBATION_S:
 *   any window in it skipping more than SKIP_LOW fails it (a GPU slightly over budget falls
 *   behind slowly, so one window isn't enough to tell). A failed probe steps back down, lets the
 *   backlog drain, and doubles the quiet stretch the next probe to that level needs (up to
 *   MAX_QUIET_S) -- so a GPU sitting just under a step settles instead of flipping.
 */
export const RESOLUTION_STEPS = [1, 0.875, 0.75, 0.625, 0.5];

const WINDOW_S = 0.5;
const SKIP_HIGH = 0.08;
const SKIP_LOW = 0.02;
const QUIET_S = 3;
const MAX_QUIET_S = 30;
const PROBATION_S = 2;
const REST_S = 10;

export class ResolutionController {
  /** Index into RESOLUTION_STEPS. */
  private level = 0;
  private windowStart = -1;
  private frames = 0;
  private skips = 0;
  private quietSince = -1;
  /** Per level: the quiet stretch a probe up to it needs (doubles when one fails). */
  private readonly quietNeeded = RESOLUTION_STEPS.map(() => QUIET_S);
  /** No decisions before this (a failed probe's backlog draining). */
  private settleUntil = -Infinity;
  /** No lowering before this (lowering was found not to help). */
  private restUntil = -Infinity;
  /** A step down being checked (the skip rate before it). */
  private lowered: { rateBefore: number } | null = null;
  /** A step up on probation until `until`. */
  private probe: { until: number } | null = null;

  constructor(private readonly minScale = 0.5) {}

  get scale(): number {
    return RESOLUTION_STEPS[this.level]!;
  }

  /** One frame opportunity at `now` (seconds): drawn, or skipped because the GPU was behind.
   * Returns the scale to draw at. */
  update(now: number, skipped: boolean): number {
    if (this.windowStart < 0) {
      this.windowStart = now;
      this.quietSince = now;
    }
    this.frames++;
    if (skipped) {
      this.skips++;
      this.quietSince = now;
    }
    if (now - this.windowStart >= WINDOW_S) {
      this.judge(now, this.skips / this.frames);
      this.windowStart = now;
      this.frames = 0;
      this.skips = 0;
    }
    return this.scale;
  }

  private judge(now: number, rate: number): void {
    if (this.probe) {
      if (rate > SKIP_LOW) {
        this.quietNeeded[this.level] = Math.min(MAX_QUIET_S, this.quietNeeded[this.level]! * 2);
        this.level++;
        this.probe = null;
        this.quietSince = now;
        this.settleUntil = now + 2 * WINDOW_S;
        return;
      }
      if (now < this.probe.until) return;
      this.probe = null;
    }
    const lowered = this.lowered;
    this.lowered = null;
    if (lowered && rate > SKIP_HIGH && rate > 0.75 * lowered.rateBefore) {
      // Lowering didn't help: not resolution-bound.
      this.level--;
      this.restUntil = now + REST_S;
      this.quietSince = now;
      return;
    }
    if (now < this.settleUntil) return;
    if (rate > SKIP_HIGH && now >= this.restUntil && this.level < RESOLUTION_STEPS.length - 1 && RESOLUTION_STEPS[this.level + 1]! >= this.minScale) {
      this.level++;
      this.lowered = { rateBefore: rate };
    } else if (rate === 0 && this.level > 0 && now - this.quietSince >= this.quietNeeded[this.level - 1]!) {
      this.level--;
      this.probe = { until: now + PROBATION_S };
      this.quietSince = now;
    }
  }
}
