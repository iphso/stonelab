/**
 * Where a roaming tank (scene.sea.roam) goes as the view moves: a few metres of simulated water
 * in a sea kilometres across, kept where the camera looks.
 *
 * Followed cell by cell (FlipSolver.shiftWindow), the tank slid across the sea under every pan
 * -- a square of different-looking water dragged about with the view. Instead it follows only
 * small moves (sailing: the water it holds stays put in the world as it goes), and for a big
 * one it moves the way a level of detail does (Loom's terrain keeps the coarse tile on screen
 * until the fine one is ready):
 *
 *   shown --(target far off)--> leaving: fades out over the open sea, drawn over it
 *   leaving --> away: hidden while the view keeps moving
 *   away --(view still)--> the tank jumps under the target, and settles hidden (its water
 *     takes up the sea's there through its relaxation zones; the wakes carry on meanwhile)
 *   settling --> arriving: fades in
 *
 * While it is hidden its water does not set the wakes' (Wakes.presence), so what it did where
 * it was goes on across the sea, and its settling leaves no mark.
 */

export type TankPhase = "shown" | "leaving" | "away" | "settling" | "arriving";

export interface TankMoverOptions {
  /** The tank's cell size (m) and cells along x and z. */
  dx: number;
  cells: readonly [number, number];
  /** How far off the tank's centre (m, either axis) the target may get before the tank moves
   * there rather than following. Default: 35% of the tank. */
  reach?: number;
  /** Cells the tank follows by at most per frame. Default 4. */
  follow?: number;
  /** Fade times (s, wall clock), how long the view must be still before the jump (s, wall
   * clock), and how long the tank settles hidden (s, simulated). */
  fadeOut?: number;
  fadeIn?: number;
  still?: number;
  settle?: number;
}

export interface TankMove {
  /** Cells to shift the tank by now (FlipSolver.shiftWindow), or null. */
  shift: [number, number] | null;
  /** How much the tank shows, 0..1 (LiquidRenderer.tankPresence). */
  presence: number;
  phase: TankPhase;
}

export class TankMover {
  phase: TankPhase = "shown";
  presence = 1;
  private readonly dx: number;
  private readonly reach: number;
  private readonly follow: number;
  private readonly fadeOut: number;
  private readonly fadeIn: number;
  private readonly still: number;
  private readonly settle: number;
  private timer = 0;
  private lastOffset: [number, number] | null = null;

  constructor(options: TankMoverOptions) {
    this.dx = options.dx;
    this.reach = options.reach ?? 0.35 * Math.min(options.cells[0], options.cells[1]) * options.dx;
    this.follow = options.follow ?? 4;
    this.fadeOut = options.fadeOut ?? 0.3;
    this.fadeIn = options.fadeIn ?? 1;
    this.still = options.still ?? 0.25;
    this.settle = options.settle ?? 1.2;
  }

  /** Per frame: `offset`, the target's place relative to the tank's centre (m, x and z); `dt`
   * the frame's wall-clock time and `simDt` the simulated time it advanced (s). The caller
   * applies the shift (and moves the target with the tank: in its coordinates the target moves
   * back by as much). */
  update(offset: readonly [number, number], dt: number, simDt: number): TankMove {
    const far = Math.max(Math.abs(offset[0]), Math.abs(offset[1])) > this.reach;
    const moved = this.lastOffset ? Math.hypot(offset[0] - this.lastOffset[0], offset[1] - this.lastOffset[1]) : 0;
    this.lastOffset = [offset[0], offset[1]];
    let shift: [number, number] | null = null;
    const toward = (limit: number): [number, number] | null => {
      const c = (o: number) => Math.max(-limit, Math.min(limit, Math.trunc(o / this.dx)));
      const s: [number, number] = [c(offset[0]), c(offset[1])];
      return s[0] !== 0 || s[1] !== 0 ? s : null;
    };
    switch (this.phase) {
      case "shown":
      case "arriving":
        if (far) {
          this.phase = "leaving";
          break;
        }
        shift = toward(this.follow);
        if (this.phase === "arriving") {
          this.presence = Math.min(1, this.presence + dt / this.fadeIn);
          if (this.presence >= 1) this.phase = "shown";
        }
        break;
      case "leaving":
        this.presence = Math.max(0, this.presence - dt / this.fadeOut);
        if (this.presence <= 0) {
          this.phase = "away";
          this.timer = 0;
        }
        break;
      case "away":
        // Still: the target moving less than a cell a frame.
        this.timer = moved < this.dx ? this.timer + dt : 0;
        if (this.timer >= this.still) {
          // Under the target, wherever it is (any distance: shiftWindow takes it whole).
          shift = toward(Infinity);
          this.phase = "settling";
          this.timer = this.settle;
        }
        break;
      case "settling":
        if (far) {
          this.phase = "away";
          this.timer = 0;
          break;
        }
        shift = toward(this.follow);
        this.timer -= simDt;
        if (this.timer <= 0) this.phase = "arriving";
        break;
    }
    if (shift) this.lastOffset = [offset[0] - shift[0] * this.dx, offset[1] - shift[1] * this.dx];
    return { shift, presence: this.presence, phase: this.phase };
  }
}
