// Feed scheduling: the optimizer, kept apart from the evaluator. It only rewrites F words, then hands the
// new program back to the evaluator; nothing here predicts what the new feeds will do.
//
// Per NC line, the evaluator reports the peak resultant force and the largest chip thickness. Each cutting
// line's feed is scaled toward the tighter of the force limit of its section and the chip-thickness cap;
// lines that cut nothing may go up to `airFactor` x. Plunges and steep ramps (mostly axial thrust, which the
// limits do not cover), rapids and a stopped spindle in material are never sped up. Force is affine in feed (edge forces do not scale), so
// the update is damped and iterated against the evaluator.

import type { MillResult } from "./mill.js";

export interface FeedLimits {
  /** Peak tool force allowed, N, by section name (CAM operation comment); "*" for the rest. */
  force: Record<string, number>;
  /** Max undeformed chip thickness, mm. */
  hexMax: number;
  /** Scale bounds per round. */
  minFactor: number; maxFactor: number;
  /** Max feed, mm/min (machine). */
  feedMax: number;
  /** Factor for feed moves that remove nothing. */
  airFactor: number;
}

const MOTION = /\bG0*([0-3])(?![0-9.])/i;

/** Rewrite F on every feed line; `factor(line)` multiplies the line's current modal feed. */
export function rescaleFeeds(text: string, factor: (line: number) => number, feedMax: number): string {
  const lines = text.split(/\r?\n/);
  let motion = 0, F = 0;
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i]!;
    const code = raw.replace(/\([^)]*\)/g, "").replace(/;.*/, "");
    const m = MOTION.exec(code); if (m) motion = Number(m[1]);
    const fm = /F\s*([-+]?\d*\.?\d+)/i.exec(code); if (fm) F = Number(fm[1]);
    const moves = /[XYZ]\s*[-+]?\d*\.?\d/i.test(code);
    if (!moves || motion === 0 || !(F > 0)) continue;
    const Fn = Math.min(feedMax, F * factor(i + 1));
    const stripped = raw.replace(/\s*F\s*[-+]?\d*\.?\d+/i, "");
    lines[i] = `${stripped} F${Math.round(Fn)}`;
  }
  return lines.join("\n");
}

export interface ScheduleRound { cycleTime: number; maxForce: number; lifeUsed: number }

/** Iterate: evaluate, rescale, re-evaluate. Returns the final program and every round's metrics. */
export function scheduleFeeds(text: string, evaluate: (nc: string) => { result: MillResult; sectionOf: (line: number) => string }, lim: FeedLimits, rounds = 4): { text: string; rounds: ScheduleRound[]; result: MillResult } {
  let cur = text;
  const hist: ScheduleRound[] = [];
  let ev = evaluate(cur);
  for (let r = 0; r < rounds; r++) {
    hist.push({ cycleTime: ev.result.cycleTime, maxForce: ev.result.maxForce, lifeUsed: ev.result.lifeUsed });
    const F = new Map<number, number>(), H = new Map<number, number>();
    const unloaded = new Set(ev.result.events.filter((e) => e.kind === "plunge" || e.kind === "rapid-in-material" || e.kind === "spindle-off-in-material").map((e) => e.line));
    for (const s of ev.result.samples) {
      F.set(s.line, Math.max(F.get(s.line) ?? 0, s.Fpeak));
      H.set(s.line, Math.max(H.get(s.line) ?? 0, s.hmax));
    }
    const factor = (line: number) => {
      // Plunges and steep ramps keep their feed: their load is mostly axial thrust, which the limits do not cover.
      if (unloaded.has(line)) return 1;
      const f = F.get(line);
      if (f === undefined) return lim.airFactor ** (1 / rounds);
      const sec = ev.sectionOf(line);
      const Fl = lim.force[sec] ?? lim.force["*"] ?? Infinity;
      const h = H.get(line)!;
      const k = Math.min(Fl / f, h > 0 ? lim.hexMax / h : lim.maxFactor);
      return Math.max(lim.minFactor, Math.min(lim.maxFactor, Math.pow(k, 0.8)));
    };
    cur = rescaleFeeds(cur, factor, lim.feedMax);
    ev = evaluate(cur);
  }
  hist.push({ cycleTime: ev.result.cycleTime, maxForce: ev.result.maxForce, lifeUsed: ev.result.lifeUsed });
  return { text: cur, rounds: hist, result: ev.result };
}
