// A manufacturing program: a time-ordered sequence of localized actions on a workpiece,
//   s_{t+1} = F(s_t, u_t; theta).
// Nothing here knows about layers, G-code, Cartesian machines or material being added: an action is
// an interval of time, a place (where it acts) and an effect (what it does there). FDM is one backend
// (fdm/); a cut is a "remove" along a tool sweep, a laser track an "energy" along a path, a press brake
// a "deform" over a region. SI units throughout.
//
// Every process number carries where it came from. A commanded bead width is not a measured one, and
// a property derived from it must not be reported as if it were.

/** commanded: literally in the program. derived: follows from commanded values by arithmetic.
 *  estimated: a model with assumptions (planner timing, bead shape). measured: an observation. */
export type Provenance = "commanded" | "derived" | "estimated" | "measured";

export interface Quantity {
  value: number;
  /** One standard deviation, when known. Absent means unknown, never zero. */
  sd?: number;
  from: Provenance;
}

export type Vec3 = readonly [number, number, number];

/** Where an action acts. */
export type Locus =
  | { kind: "path"; points: readonly Vec3[]; /** Tool axis, default -z. */ axis?: Vec3 }
  | { kind: "box"; min: Vec3; max: Vec3 }
  | { kind: "global" };

export type Effect =
  | { kind: "deposit"; material: number; volume: Quantity; width: Quantity; height: Quantity; temperature: Quantity }
  | { kind: "remove"; toolRadius: Quantity; depth: Quantity }
  | { kind: "energy"; energy: Quantity; radius: Quantity }
  | { kind: "deform"; displacement: Vec3 }
  | { kind: "compose"; material: number; fraction: Quantity }
  | { kind: "condition"; name: string; target?: number; value: Quantity }
  | { kind: "move" };

export interface Action {
  t0: number;
  t1: number;
  locus: Locus;
  effect: Effect;
  /** Where in the source program this came from (G-code line number, NC block, ...). */
  source?: number;
}

export interface Program {
  readonly duration: number;
  /** Time-ordered by t0. A generator, so a million-move program need not exist as objects. */
  actions(): Iterable<Action>;
}

/** A process model: theta is captured by the implementation. */
export interface Process<S> {
  initial(): S;
  /** Apply one action. May mutate and return the same state. */
  apply(state: S, action: Action): S;
}

export function run<S>(program: Program, process: Process<S>): S {
  let s = process.initial();
  let last = -Infinity;
  for (const a of program.actions()) {
    if (a.t0 < last) throw new Error(`program actions out of order at t=${a.t0}`);
    last = a.t0;
    s = process.apply(s, a);
  }
  return s;
}
