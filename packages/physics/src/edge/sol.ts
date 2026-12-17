/** Scrape-off-layer flux tubes across the SOL width, from a traced equilibrium: the geometry each
 * 1-D leg model runs on, the upstream heat flux each tube carries, and the map from a tube's
 * parallel coordinate back to (R, Z) so solutions can be drawn where they live.
 *
 * Tubes are independent here: each runs its own 1-D model, with no cross-field exchange. The
 * band a tube is drawn in (between the midway surfaces to its neighbours) shows that tube's
 * solution only; nothing is interpolated across field lines. */

import type { Equilibrium, FieldLineTrace } from "../magnetics/equilibrium";
import { atLength, fluxTube, type FluxTube } from "../magnetics/fluxtube";

export interface SolTube {
  /** Distance outside the separatrix at the outboard midplane (m), and the flux label. */
  depth: number;
  psiN: number;
  trace: FieldLineTrace;
  tube: FluxTube;
  /** OMP -> target parallel length (m). */
  length: number;
  /** Parallel length to the primary / secondary X-point passes (m), where the line comes within
   * 0.3 m of them. */
  xPointL: number[];
  strike: { R: number; Z: number };
  /** Field-line angle to the wall at the strike point (rad), with the coarse wall contour. */
  incidence: number;
  /** Flux-tube area relative to upstream, A(s) = B(0) / B(s). */
  area: (s: number) => number;
  /** (B / B_pol)^2 along the tube: the projection of isotropic neutral diffusion onto the field
   * line (Leg1D neutralDiffusionFactor; Hermes-3 dneut). Capped at 1e5 (singular at an X-point). */
  pitchSq: (s: number) => number;
  /** Private-flux tubes (depth < 0): (R B_pol) at the outboard midplane point with the same psi (inside the
   * separatrix), the reference for the depth, the band's flux and poloidalExpansion; the trace starts below the X-point. */
  pfr?: { RBp: number };
}

/** Trace one tube per depth (m) from the outboard midplane toward the divertor (direction -1 =
 * lower divertor for the ARC file's field sign). */
export function buildSolTubes(eq: Equilibrium, depths: number[], direction: 1 | -1 = -1): SolTube[] {
  const xs = eq.xPoints();
  const Rsep = eq.midplaneR();
  return depths.map((depth) => {
    const R0 = Rsep + depth;
    const trace = eq.trace(R0, eq.axis.Z, { direction, hMax: 0.25 });
    const tube = fluxTube(eq, trace, xs);
    const n = trace.L.length;
    return {
      depth,
      psiN: eq.psiN(R0, eq.axis.Z),
      trace,
      tube,
      length: tube.length,
      xPointL: tube.xPoints.filter((x) => x.distance < 0.3).map((x) => x.L).sort((a, b) => a - b),
      strike: { R: trace.R[n - 1], Z: trace.Z[n - 1] },
      incidence: trace.incidence ?? NaN,
      area: (s: number) => atLength(tube, tube.totalExpansion, s),
      pitchSq: (() => { const ps = Float64Array.from(tube.B, (b, k) => Math.min(1e5, (b / Math.max(tube.Bp[k], 1e-6)) ** 2)); return (s: number) => atLength(tube, ps, s); })(),
    };
  });
}

/** Private-flux-region tubes: one per depth < 0 (m, the outboard-midplane distance inside the separatrix with the same
 * psi, the coordinate TCV-X21 and SOLPS map target profiles with). Each is traced from the PFR side of the primary
 * X-point -- on the ray bisecting the PFR sector (psiN < 1 below the X-point) -- to the target in `direction`, which
 * must be the target the SOL tubes `ref` reach (their strike points within 25 cm). The start is the tube's upstream
 * end, closed (a symmetry point between the two legs' halves of the PFR). poloidalExpansion is relative to the OMP
 * reference (R B_pol)_ref, so cross-field distances (depth difference x expansion) are real; area(s) = B(0) / B(s) as for
 * SOL tubes. */
export function buildPfrTubes(eq: Equilibrium, depths: number[], direction: 1 | -1, ref: SolTube): SolTube[] {
  const xs = eq.xPoints(), Zax = eq.axis.Z;
  // The primary X-point: the one the reference SOL tube passes first.
  const xp = ref.tube.xPoints.filter((x) => x.distance < 0.3).sort((a, b) => a.L - b.L)[0]?.point;
  if (!xp) throw new Error("buildPfrTubes: the reference SOL tube passes no X-point");
  const Rsep = eq.midplaneR(), below = xp.Z < Zax ? -1 : 1;
  // PFR sector: psiN < 1 on the far side of the X-point from the core.
  const rr = 0.01, inPfr: number[] = [];
  for (let a = 0; a < 720; a++) { const t = (a * Math.PI) / 360, R = xp.R + rr * Math.cos(t), Z = xp.Z + rr * Math.sin(t); if (eq.psiN(R, Z) < 1 && (Z - xp.Z) * below > 0) inPfr.push(t); }
  if (!inPfr.length) throw new Error("buildPfrTubes: no private-flux sector at the X-point");
  const am = 0.5 * (inPfr[0] + inPfr[inPfr.length - 1]), dR = Math.cos(am), dZ = Math.sin(am);
  return depths.map((depth) => {
    if (!(depth < 0)) throw new Error(`buildPfrTubes: depth ${depth} is not inside the separatrix`);
    const psiN = eq.psiN(Rsep + depth, Zax);
    let lo = 1e-5, hi = 0.3;
    if (!(eq.psiN(xp.R + hi * dR, xp.Z + hi * dZ) < psiN)) throw new Error(`buildPfrTubes: psiN ${psiN.toFixed(4)} (${(depth * 1e3).toFixed(1)} mm) not reached within 30 cm of the X-point`);
    for (let it = 0; it < 80; it++) { const m = 0.5 * (lo + hi); if (eq.psiN(xp.R + m * dR, xp.Z + m * dZ) > psiN) lo = m; else hi = m; }
    const trace = eq.trace(xp.R + lo * dR, xp.Z + lo * dZ, { direction, hMax: 0.05 });
    const n = trace.L.length, strike = { R: trace.R[n - 1], Z: trace.Z[n - 1] };
    if (trace.end !== "wall" || Math.hypot(strike.R - ref.strike.R, strike.Z - ref.strike.Z) > 0.25) throw new Error(`buildPfrTubes: the ${(depth * 1e3).toFixed(1)} mm PFR line ends at (${strike.R.toFixed(3)}, ${strike.Z.toFixed(3)}), not on the SOL tubes' target (${ref.strike.R.toFixed(3)}, ${ref.strike.Z.toFixed(3)})`);
    const raw = fluxTube(eq, trace, xs), fo = eq.field(Rsep + depth, Zax), RBp = (Rsep + depth) * fo.Bp;
    const tube = { ...raw, poloidalExpansion: Float64Array.from(raw.Bp, (b, k) => RBp / (raw.R[k] * b)) };
    return {
      depth, psiN, trace, tube, length: tube.length, xPointL: [], strike, incidence: trace.incidence ?? NaN,
      area: (s: number) => atLength(tube, tube.totalExpansion, s),
      pitchSq: (() => { const ps = Float64Array.from(tube.B, (b, k) => Math.min(1e5, (b / Math.max(tube.Bp[k], 1e-6)) ** 2)); return (s: number) => atLength(tube, ps, s); })(),
      pfr: { RBp },
    };
  });
}

/** Problems that make a traced fan unusable as ONE structured grid (Sol2D pairs cell i of every tube): a tube
 * whose strike point jumps away from its neighbours' (it ends on another surface, e.g. a baffle nose near the
 * X-point, so it is not the same divertor leg), or whose connection length breaks the fan's trend. Each strike-to-
 * strike step is compared with the median step; `maxJump` x the median flags it (audit 2026-11-23: SPARC's 4.8 mm
 * tube struck at (1.646, -1.179), 33 cm from the outer target, 50x the median step; ARC's largest step is 5x). */
export function fanProblems(tubes: SolTube[], o: { maxJump?: number } = {}): string[] {
  const out: string[] = [], maxJump = o.maxJump ?? 10;
  if (tubes.length < 3) return out;
  const steps = tubes.slice(1).map((t, i) => Math.hypot(t.strike.R - tubes[i].strike.R, t.strike.Z - tubes[i].strike.Z));
  const med = [...steps].sort((a, b) => a - b)[Math.floor(steps.length / 2)];
  steps.forEach((d, i) => {
    if (d > maxJump * Math.max(med, 1e-4)) out.push(`tube ${i + 1} (${(tubes[i + 1].depth * 1e3).toFixed(2)} mm) strikes at (${tubes[i + 1].strike.R.toFixed(3)}, ${tubes[i + 1].strike.Z.toFixed(3)}), ${(d * 100).toFixed(1)} cm from tube ${i}'s strike (median step ${(med * 100).toFixed(2)} cm): it ends on another surface`);
  });
  return out;
}

/** (R, Z) at parallel distance s along a tube. */
export function tubePoint(t: SolTube, s: number): { R: number; Z: number } {
  return { R: atLength(t.tube, t.tube.R, s), Z: atLength(t.tube, t.tube.Z, s) };
}

/** Upstream parallel heat flux for a tube at depth r: an exponential SOL profile whose integral
 * matches the power to one divertor, q(r) = q0 exp(-r / lambda_q) with
 * q0 = P_sep f_div pitch / (2 pi (R + a) lambda_q) (the same convention as cfspopcon's
 * q_parallel, which is this profile's mean over the first lambda_q). */
export function upstreamHeatFlux(depth: number, o: { Psep: number; fDiv: number; lambdaQ: number; majorRadius: number; minorRadius: number; pitch: number }): number {
  const q0 = (o.Psep * o.fDiv * o.pitch) / (2 * Math.PI * (o.majorRadius + o.minorRadius) * o.lambdaQ);
  return q0 * Math.exp(-depth / o.lambdaQ);
}
