// Timestamps: the trapezoidal lookahead planner most firmware shares. It is an ESTIMATE: it leaves out
// step-buffer depth, input shaping, pressure advance, S-curves, homing and heat-up times.
//   junction speed, junction deviation (Marlin JD, Klipper):  v^2 = a jd s / (1 - s), s = sin(theta/2)
//   junction speed, classic jerk: the largest common speed whose per-axis jump stays within the jerk;
//   starting from or stopping to rest is a jump from or to zero, so those speeds are not zero either.

import type { GcodeProgram, Item, Move } from "./gcode.js";

export interface Timed {
  item: Item;
  t0: number;
  t1: number;
  /** Moves only: speeds along the move, mm/s, and acceleration, mm/s^2. */
  vIn: number;
  vCruise: number;
  vOut: number;
  accel: number;
}

const length = (m: Move) => Math.hypot(m.b[0] - m.a[0], m.b[1] - m.a[1], m.b[2] - m.a[2]);

interface Block { i: number; L: number; u: [number, number, number, number]; v: number; a: number; vin2: number; vout2: number; vmax2: number }

function block(i: number, m: Move): Block {
  const Lxyz = length(m);
  const L = Lxyz > 0 ? Lxyz : Math.abs(m.e);
  const u: [number, number, number, number] = [(m.b[0] - m.a[0]) / L, (m.b[1] - m.a[1]) / L, (m.b[2] - m.a[2]) / L, m.e / L];
  let v = m.f;
  let a = Lxyz === 0 ? m.limits.retract : m.e > 0 ? m.limits.print : m.limits.travel;
  for (let k = 0; k < 4; k++) {
    const c = Math.abs(u[k]!);
    if (c > 0) { v = Math.min(v, m.limits.maxFeed[k]! / c); a = Math.min(a, m.limits.maxAccel[k]! / c); }
  }
  if (!(v > 0 && a > 0)) throw new Error(`line ${m.line}: non-positive speed or acceleration limit`);
  return { i, L, u, v, a, vin2: 0, vout2: 0, vmax2: v * v };
}

function junction2(p: Block, q: Block, m: Move): number {
  const cap = Math.min(p.vmax2, q.vmax2);
  const pXY = p.u[0] || p.u[1] || p.u[2], qXY = q.u[0] || q.u[1] || q.u[2];
  const jd = m.limits.junctionDeviation;
  if (jd !== undefined && !(pXY && qXY)) return 0; // extruder-only moves start and end at rest
  if (jd !== undefined) {
    const cosT = -(p.u[0] * q.u[0] + p.u[1] * q.u[1] + p.u[2] * q.u[2]);
    if (cosT > 0.999999) return 0;
    if (cosT < -0.999999) return cap;
    const s = Math.sqrt(0.5 * (1 - cosT));
    let v2 = Math.min(cap, (Math.min(p.a, q.a) * jd * s) / (1 - s));
    if (m.limits.segmentLimit) {
      // tan(theta/2) = s / sqrt(1 - s^2), theta the angle between -u1 and u2.
      const tan = s / Math.sqrt(Math.max(1e-12, 1 - s * s));
      v2 = Math.min(v2, 0.5 * p.L * p.a * tan, 0.5 * q.L * q.a * tan);
    }
    return v2;
  }
  let v = Math.sqrt(cap);
  for (let k = 0; k < 4; k++) {
    const d = Math.abs(p.u[k]! - q.u[k]!);
    if (d > 1e-12) v = Math.min(v, m.limits.jerk[k]! / d);
  }
  // Stopping within the jerk and restarting within it is always allowed, so a corner is never slower
  // than that (a reversal would otherwise run at half the jerk).
  return Math.max(v * v, Math.min(rest2(p, m), rest2(q, m), cap));
}

/** Speed^2 at which a block may start from, or stop to, rest. */
function rest2(q: Block, m: Move): number {
  if (m.limits.junctionDeviation !== undefined) return 0;
  let v = Math.sqrt(q.vmax2);
  for (let k = 0; k < 4; k++) { const c = Math.abs(q.u[k]!); if (c > 1e-12) v = Math.min(v, m.limits.jerk[k]! / c); }
  return v * v;
}

/** Time every item. Consecutive moves are planned together; anything else that waits is a full stop. */
export function plan(g: GcodeProgram): { timed: Timed[]; duration: number } {
  const { items } = g;
  const timed: Timed[] = new Array(items.length);
  let t = 0;
  let queue: Block[] = [];
  const flush = () => {
    const n = queue.length;
    for (let j = 0; j < n; j++) {
      const q = queue[j]!;
      const mv = (items[q.i] as { move: Move }).move;
      q.vin2 = j === 0 ? rest2(q, mv) : junction2(queue[j - 1]!, q, mv);
    }
    const last = n ? queue[n - 1]! : undefined;
    const end = last ? rest2(last, (items[last.i] as { move: Move }).move) : 0;
    let next = end;
    for (let j = n - 1; j >= 0; j--) { const q = queue[j]!; q.vin2 = Math.min(q.vin2, next + 2 * q.a * q.L); next = q.vin2; }
    for (let j = 0; j < n; j++) {
      const q = queue[j]!;
      const want = j + 1 < n ? queue[j + 1]!.vin2 : end;
      q.vout2 = Math.min(want, q.vin2 + 2 * q.a * q.L);
      if (j + 1 < n) queue[j + 1]!.vin2 = q.vout2;
      const peak2 = Math.min(q.vmax2, (q.vin2 + q.vout2) / 2 + q.a * q.L);
      const vi = Math.sqrt(q.vin2), vo = Math.sqrt(q.vout2), vc = Math.sqrt(peak2);
      const dCruise = Math.max(0, q.L - (2 * peak2 - q.vin2 - q.vout2) / (2 * q.a));
      const dt = (vc - vi) / q.a + (vc - vo) / q.a + dCruise / vc;
      timed[q.i] = { item: items[q.i]!, t0: t, t1: t + dt, vIn: vi, vCruise: vc, vOut: vo, accel: q.a };
      t += dt;
    }
    queue = [];
  };
  for (let i = 0; i < items.length; i++) {
    const it = items[i]!;
    if (it.kind === "move") { queue.push(block(i, it.move)); continue; }
    // Non-waiting settings do not stop motion; flush only for stops, but keep the item's time order.
    const stops = it.kind === "dwell" || it.kind === "home" || it.kind === "tool" || (it.kind === "set" && it.wait);
    if (stops) flush();
    const dt = it.kind === "dwell" ? it.seconds : 0;
    timed[i] = { item: it, t0: t, t1: t + dt, vIn: 0, vCruise: 0, vOut: 0, accel: 0 };
    t += dt;
  }
  flush();
  // Settings issued mid-queue take effect where the following move starts.
  let nextT = t;
  for (let i = items.length - 1; i >= 0; i--) {
    const x = timed[i]!;
    if (x.item.kind === "set" && !x.item.wait) { x.t0 = nextT; x.t1 = nextT; } else nextT = x.t0;
  }
  return { timed, duration: t };
}

/** Distance along a timed move at time t (clamped), mm. */
export function distanceAt(x: Timed, t: number): number {
  const s = Math.max(0, Math.min(t, x.t1) - x.t0), T = x.t1 - x.t0;
  const ta = (x.vCruise - x.vIn) / x.accel, td = (x.vCruise - x.vOut) / x.accel, tc = T - ta - td;
  let d = x.vIn * Math.min(s, ta) + 0.5 * x.accel * Math.min(s, ta) ** 2;
  if (s > ta) d += x.vCruise * Math.min(s - ta, tc);
  if (s > ta + tc) { const r = s - ta - tc; d += x.vCruise * r - 0.5 * x.accel * r * r; }
  return d;
}
