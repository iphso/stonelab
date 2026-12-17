// Detachment-front continuation: c_z as a function of the front's height above the target.
import { balanceProblems, type Leg1D } from "./leg1d";
import type { StepStats } from "../numeric/implicit1d";

export interface FrontPoint {
  front: number;
  cz: number;
  targetTemp: number;
  upstreamTemp: number;
}

/**
 * Trace c_z(front) from the leg's current state up to `fmax` metres above the target. The first
 * point is reached by the gentle constrained march (state may be attached); later points by small
 * front steps solved Newton-like (hard constraint, large dt) from the last converged state, which
 * uses the true steady sensitivity and so walks steep or folded branches. A failed step restores
 * the last good state and halves the step; every accepted point must pass balanceProblems().
 */
export function traceFront(
  leg: Leg1D,
  o: { control?: "impurity" | "density"; f0?: number; fmax: number; df0?: number; dfMin?: number; newtonMin?: number; maxSteps?: number; dt0?: number; regridEvery?: number; onStep?: (t: number, s: StepStats) => void; onPoint?: (p: FrontPoint) => void; onFail?: (info: { from: number; to: number; steps: number; converged: boolean; frontError: number; cz: number; problems: string[] }) => void },
): { points: FrontPoint[]; reached: number; complete: boolean } {
  const control = o.control ?? "impurity";
  if (control === "impurity" && !leg.p.impurity) throw new Error("traceFront needs an impurity (or control: density)");
  const P = leg.p as { nUpstream: number; impurity?: { fraction: number } };
  // The controlled quantity, read and written uniformly (impurity fraction or upstream density).
  const imp = { get fraction() { return control === "density" ? P.nUpstream : P.impurity!.fraction; }, set fraction(v: number) { if (control === "density") P.nUpstream = v; else P.impurity!.fraction = v; } };
  const points: FrontPoint[] = [];
  const record = (f: number) => {
    const d = leg.diagnostics();
    const p = { front: f, cz: imp.fraction, targetTemp: d.targetTemp, upstreamTemp: d.upstreamTemp };
    points.push(p);
    o.onPoint?.(p);
  };
  // First point: several strategies from the starting state (restored between attempts) --
  // Newton-like (hard constraint, large dt) then the gentle constrained march, at f0 and smaller.
  const f0req = o.f0 ?? 0.1;
  const start = Float64Array.from(leg.u), startFaces = Float64Array.from(leg.sf), startCz = imp.fraction;
  let f0 = 0;
  attempts: for (const f of [f0req, f0req / 4]) {
    for (const opt of [{ dt0: 1e-3, tau: 1e-6, maxStepChange: 0.2, maxSteps: 2000, cycles: 2 }, { dt0: 1e-6 }]) {
      const r = leg.solveAtFront(f, { ...opt, control });
      if (r.converged && balanceProblems(leg.diagnostics()).length === 0) { f0 = f; break attempts; }
      leg.setFaces(startFaces); leg.u.set(start); imp.fraction = startCz;
    }
  }
  if (!f0) return { points, reached: 0, complete: false };
  record(f0);
  let f = f0, df = o.df0 ?? 0.05, sinceRegrid = 0, prevDf = 0;
  let prev: { u: Float64Array; faces: Float64Array; cz: number } | null = null;
  const sameGrid = (a: Float64Array, b: Float64Array) => a.length === b.length && a.every((x, i) => x === b[i]);
  const dfMin = o.dfMin ?? 1e-4, newtonMin = o.newtonMin ?? 5e-4;
  while (f < o.fmax && df > dfMin) {
    const good = Float64Array.from(leg.u), faces = Float64Array.from(leg.sf), cz = imp.fraction;
    const next = Math.min(o.fmax, f + df);
    // Steady Newton continuation (no pseudo-time). Its basin can be ~1 mm of front motion in the
    // recycling cushion near the target, so a Newton failure halves the step (cheap) and the
    // pseudo-time march is only the last resort at the smallest step. Regrid every few points.
    // Secant predictor along the branch (same grid only): Newton starts near the new point instead
    // of at the old one, so its basin scales with the step rather than staying ~1 mm.
    if (prev && sameGrid(prev.faces, leg.sf) && prevDf > 0) {
      const r = (next - f) / prevDf;
      for (let k = 0; k < leg.u.length; k++) leg.u[k] = good[k] + r * (good[k] - prev.u[k]);
      imp.fraction = Math.exp(Math.log(cz) + r * (Math.log(cz) - Math.log(prev.cz)));
      leg.projectState();
    }
    let ok = leg.newtonAtFront(next, { control });
    if (!ok) { leg.u.set(good); imp.fraction = cz; }
    if (ok && ++sinceRegrid >= (o.regridEvery ?? 4)) {
      const keep = Float64Array.from(leg.u), keepF = Float64Array.from(leg.sf);
      leg.regrid();
      if (leg.newtonAtFront(next, { control })) sinceRegrid = 0; else { leg.setFaces(keepF); leg.u.set(keep); }
    }
    let r = { converged: ok, steps: 0, frontError: ok ? Math.log(leg.temperatureAbove(next) / 5) : NaN };
    if (!ok && df <= newtonMin) {
      const m = leg.solveAtFront(next, { control, dt0: o.dt0 ?? 1e-3, tau: 1e-6, maxStepChange: 0.2, maxSteps: o.maxSteps ?? 3000, cycles: 2, onStep: o.onStep });
      r = { converged: m.converged, steps: m.steps, frontError: m.frontError };
      ok = m.converged;
    }
    if (ok && balanceProblems(leg.diagnostics()).length === 0) {
      prev = { u: good, faces, cz };
      prevDf = next - f;
      f = next;
      record(f);
      df = Math.min(df * 1.25, Math.max(0.05, 0.2 * f));
    } else {
      o.onFail?.({ from: f, to: next, steps: r.steps, converged: r.converged, frontError: r.frontError, cz: imp.fraction, problems: r.converged ? balanceProblems(leg.diagnostics()) : [] });
      leg.setFaces(faces);
      leg.u.set(good);
      imp.fraction = cz;
      df /= 2;
    }
  }
  return { points, reached: f, complete: f >= o.fmax };
}
