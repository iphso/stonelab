/** The scrape-off layer as a fan of traced flux tubes: one object owning the geometry every part of the coupled edge
 * model needs, so they cannot disagree (audit 2026-11-23: four unit systems -- per unit upstream area in Leg1D, per
 * unit binormal length in Sol2D, per radian in the 2-D coupling, per second in the drivers -- and two different tube
 * volumes produced a 9% particle leak and a 3e-5 volume mismatch).
 *
 * Tube i sits at midplane depth depths[i] outside the separatrix and represents the band between the midway surfaces
 * to its neighbours (edges[i]..edges[i+1], width widths[i]; the innermost band starts at the separatrix). Its real
 * (full-torus) volume per unit of band width x A(s) ds is volumeFactor[i] = 2 pi R_omp (B_pol / B)_omp, taken from the
 * tube's own trace, so
 *   cell volume (m^3)              = bandArea[i] x A_c ds_c / A_f(0)      (Leg1D's A is per unit upstream area)
 *   per-unit-upstream-area -> /s   = x bandArea[i]
 *   coupling (per radian) dPsi     = R_omp B_pol,omp widths[i]            (cellVolume there = this / 2 pi)
 * The matching coordinate phi (Sol2D pairs cell i of every tube) is the normalised poloidal distance from the
 * midplane, piecewise so every tube's primary X-point pass sits at the same phi ("x-point", default) or one global
 * normalisation ("poloidal"). */
import type { Equilibrium } from "../magnetics/equilibrium";
import { atLength } from "../magnetics/fluxtube";
import type { CoupledTube } from "../neutrals/coupling";
import type { Leg1D } from "./leg1d";
import { buildPfrTubes, buildSolTubes, fanProblems, type SolTube } from "./sol";
import type { Sol2DTube } from "./sol2d";

export interface FanOptions {
  /** Field-line trace direction from the outboard midplane to the simulated target. */
  direction: 1 | -1;
  matching?: "x-point" | "poloidal";
  /** Accept a fan whose strike points jump (fanProblems); default false = throw. */
  allowJumps?: boolean;
  /** Tubes outward of the first strike-point jump end on a baffle (or dome) near the X-point instead of the target
   * ("x-point" matching only). They share the fan's cells along the main SOL, up to the outermost target tube's
   * X-point pass (or `stub` metres before their own end, whichever is first); their remaining length is their own
   * end segment, which exchanges nothing with its neighbours (sharedPhi). Tubes that do not reach the X-point
   * region (main-wall limited) are refused. Default false. */
  baffleTubes?: boolean;
  /** Parallel length (m) a baffle tube keeps as its own end segment, at least (default 0.5). */
  stub?: number;
}

/** Band edges midway between tube depths; the separatrix (0) is always an edge: the first SOL band starts there and,
 * with private-flux tubes (depths < 0), the last PFR band ends there. The outermost bands extend half a step out. */
export function fanBandEdges(depths: number[]): number[] {
  const n = depths.length, m = depths.filter((d) => d < 0).length;
  if (n - m < 2) throw new Error("fanBandEdges: need at least two SOL tubes");
  if (m === 1) throw new Error("fanBandEdges: need no private-flux tubes or at least two");
  const mids = depths.slice(0, -1).map((d, i) => (i === m - 1 ? 0 : 0.5 * (d + depths[i + 1])));
  const first = m ? depths[0] - 0.5 * (depths[1] - depths[0]) : 0;
  return [first, ...mids, depths[n - 1] + 0.5 * (depths[n - 1] - depths[n - 2])];
}

function interp(xs: ArrayLike<number>, ys: ArrayLike<number>, x: number): number {
  const n = xs.length;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[n - 1]) return ys[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
  return ys[lo] + ((x - xs[lo]) / (xs[hi] - xs[lo])) * (ys[hi] - ys[lo]);
}

export class TubeFan {
  readonly tubes: SolTube[];
  readonly depths: number[];
  readonly edges: number[];
  readonly widths: number[];
  readonly Rsep: number;
  /** Full-torus volume per unit band width x A ds (m): 2 pi R_omp (B_pol / B)_omp. */
  readonly volumeFactor: number[];
  /** Full-torus area of each band perpendicular to B at the outboard midplane (m^2) = volumeFactor x width. */
  readonly bandArea: number[];
  /** phi of the primary X-point pass ("x-point" matching), else NaN. */
  readonly phiX: number;
  /** Whether each tube ends on the simulated target (false: on a baffle; baffleTubes). */
  readonly endsOnTarget: boolean[];
  /** phi up to which each tube's cells sit beside their neighbours' (1 for target tubes). */
  readonly sharedPhi: number[];
  /** phi from which each tube's cells sit beside their neighbours' (phiX for private-flux tubes, else 0). */
  readonly sharedFrom: number[];
  /** Index of the first SOL tube (the separatrix tube; the number of private-flux tubes before it). */
  readonly sep: number;
  /** (R B_pol) of each tube's depth reference at the outboard midplane (Wb/rad per m of depth). */
  private readonly refRBp: number[];
  private readonly pol: { L: Float64Array; phi: Float64Array }[];

  constructor(eq: Equilibrium, depths: number[], readonly o: FanOptions) {
    this.depths = [...depths];
    for (let i = 1; i < depths.length; i++) if (!(depths[i] > depths[i - 1])) throw new Error("TubeFan: depths must increase");
    this.edges = fanBandEdges(depths);
    this.widths = depths.map((_, i) => this.edges[i + 1] - this.edges[i]);
    const sep = depths.filter((d) => d < 0).length;
    this.sep = sep;
    const sol = buildSolTubes(eq, depths.slice(sep), o.direction);
    if (sep && o.baffleTubes) throw new Error("TubeFan: private-flux tubes with baffleTubes are not supported");
    if (sep && (o.matching ?? "x-point") !== "x-point") throw new Error("TubeFan: private-flux tubes need x-point matching");
    this.tubes = [...(sep ? buildPfrTubes(eq, depths.slice(0, sep), o.direction, sol[0]) : []), ...sol];
    // Target tubes: up to the first strike-point jump (baffleTubes), else all.
    let nTarget = this.tubes.length;
    if (o.baffleTubes) {
      const jump = fanProblems(this.tubes).map((m) => Number(/^tube (\d+)/.exec(m)?.[1])).filter(Number.isFinite);
      if (jump.length) nTarget = Math.min(...jump);
      if (nTarget < 2) throw new Error("TubeFan: baffleTubes needs at least two target tubes inside the first baffle tube");
      if ((o.matching ?? "x-point") !== "x-point") throw new Error("TubeFan: baffleTubes needs x-point matching");
    }
    this.endsOnTarget = this.tubes.map((_, i) => i < nTarget);
    const bad = fanProblems(this.tubes.slice(sep, nTarget)).map((m) => m.replace(/^tube (\d+)/, (_, k) => `tube ${Number(k) + sep}`));
    if (bad.length && !o.allowJumps) throw new Error(`flux-tube fan is not one divertor leg:\n  ${bad.join("\n  ")}`);
    this.Rsep = eq.midplaneR();
    // 2 pi (R B_pol)_ref / B(0): SOL tubes start at the midplane (the reference); PFR tubes below the X-point, with
    // Leg1D's area relative to B(0) there, so the cell volume 2 pi dPsi ds / B(s) comes out right for both.
    this.refRBp = this.tubes.map((t) => t.pfr?.RBp ?? t.tube.R[0] * t.tube.Bp[0]);
    this.volumeFactor = this.tubes.map((t, i) => (2 * Math.PI * this.refRBp[i]) / t.tube.B[0]);
    this.bandArea = this.volumeFactor.map((v, i) => v * this.widths[i]);
    // Matching coordinate.
    const raw = this.tubes.map((t) => {
      const T = t.tube, n = T.L.length, p = new Float64Array(n);
      for (let k = 1; k < n; k++) p[k] = p[k - 1] + (T.L[k] - T.L[k - 1]) * 0.5 * (T.Bp[k] / T.B[k] + T.Bp[k - 1] / T.B[k - 1]);
      return p;
    });
    const xMatch = (o.matching ?? "x-point") === "x-point";
    if (xMatch && this.tubes.some((t, i) => i >= sep && i < nTarget && !t.xPointL.length)) throw new Error("TubeFan: x-point matching needs every target tube to pass an X-point");
    const r0 = raw[sep], t0 = this.tubes[sep], pX0 = xMatch ? interp(t0.tube.L, r0, t0.xPointL[0]) : NaN, leg0 = r0[r0.length - 1] - pX0;
    this.phiX = xMatch ? pX0 / r0[r0.length - 1] : NaN;
    // Baffle tubes are matched by poloidal distance from the midplane against the outermost target tube's X-point pass.
    const ref = nTarget - 1, pXref = xMatch ? interp(this.tubes[ref].tube.L, raw[ref], this.tubes[ref].xPointL[0]) : NaN, stub = o.stub ?? 0.5;
    this.sharedPhi = this.tubes.map(() => 1);
    this.sharedFrom = this.tubes.map((_, i) => (i < sep ? this.phiX : 0));
    this.pol = this.tubes.map((t, i) => {
      const T = t.tube, n = T.L.length, r = raw[i], tot = r[n - 1], phi = new Float64Array(n);
      if (i < sep) {
        // PFR tube: the part within the separatrix leg's poloidal length of the target (at least 90% of the tube) sits
        // beside the SOL leg, stretched onto phi in [phiX, 1]; the rest (near the start, below the X-point) is its own
        // segment on [0, phiX], closed sideways.
        const pc = Math.max(tot - leg0, 0.1 * tot);
        for (let k = 0; k < n; k++) phi[k] = r[k] <= pc ? (this.phiX * r[k]) / pc : this.phiX + ((1 - this.phiX) * (r[k] - pc)) / (tot - pc);
        return { L: T.L, phi };
      }
      if (i >= nTarget) {
        const rStub = interp(T.L, r, Math.max(0, t.length - stub)), rCut = Math.min(pXref, rStub);
        if (!(rCut > 0.5 * pXref)) throw new Error(`TubeFan: tube ${i} (${(t.depth * 1e3).toFixed(2)} mm, ${t.length.toFixed(2)} m) ends before the X-point region (poloidal ${tot.toFixed(2)} m of ${pXref.toFixed(2)} m): a main-wall tube, not a baffle tube`);
        const pc = (this.phiX * rCut) / pXref;
        this.sharedPhi[i] = pc;
        for (let k = 0; k < n; k++) phi[k] = r[k] <= rCut ? (this.phiX * r[k]) / pXref : pc + ((1 - pc) * (r[k] - rCut)) / (tot - rCut);
        return { L: T.L, phi };
      }
      const pX = xMatch ? interp(T.L, r, t.xPointL[0]) : NaN;
      for (let k = 0; k < n; k++) phi[k] = !xMatch ? r[k] / tot : r[k] <= pX ? (this.phiX * r[k]) / pX : this.phiX + ((1 - this.phiX) * (r[k] - pX)) / (tot - pX);
      return { L: T.L, phi };
    });
  }

  get length(): number { return this.tubes.length; }

  /** Matching coordinate of parallel position s on tube i, and its inverse. */
  position(i: number, s: number): number { return interp(this.pol[i].L, this.pol[i].phi, s); }
  positionInverse(i: number, phi: number): number { return interp(this.pol[i].phi, this.pol[i].L, phi); }

  /** A state-independent production grid: n + 1 shared faces in phi, graded toward the target. Cell density along
   * tube 0 (x = distance from its target, m) is w(x) = 1 / (a + x) + b: geometric grading from a first cell of about
   * a C(L) / n at the target (C(L) = ln(1 + L / a) + b L) to uniform cells upstream; b is set so that
   * `uniformFraction` of the cells are spread uniformly. Doubling n halves every cell (a convergence study refines
   * one fixed mapping). Faces are mapped to phi through tube 0, so every tube shares them (Sol2D). Replaces the
   * adaptive grid for converged runs: the adaptive grid only moved after a 1.5-cell drift, so the converged state
   * depended on the grid's history (2026-11-26: two paths to one case, 12% in fuel, 28% in core leak). */
  gradedPhiFaces(n: number, o: { targetLength: number; uniformFraction: number }): Float64Array {
    const a = o.targetLength, f = o.uniformFraction, L = this.tubes[this.sep].length;
    if (!(a > 0) || !(f >= 0 && f < 1) || !(n >= 2)) throw new Error(`TubeFan.gradedPhiFaces: bad options (n ${n}, a ${a}, f ${f})`);
    const b = ((f / (1 - f)) * Math.log1p(L / a)) / L;
    const C = (x: number) => Math.log1p(x / a) + b * x, CL = C(L);
    const out = new Float64Array(n + 1);
    out[n] = 1;
    for (let j = 1; j < n; j++) {
      const c = (CL * (n - j)) / n;
      let lo = 0, hi = L;
      for (let it = 0; it < 200 && hi - lo > 1e-14 * L; it++) { const m = 0.5 * (lo + hi); if (C(m) < c) lo = m; else hi = m; }
      out[j] = this.position(this.sep, L - 0.5 * (lo + hi));
    }
    for (let j = 1; j <= n; j++) if (!(out[j] > out[j - 1])) throw new Error(`TubeFan.gradedPhiFaces: faces not increasing at ${j} (n ${n} too large for the tube's phi map?)`);
    return out;
  }

  /** (R, Z) and |B| at parallel position s on tube i. */
  point(i: number, s: number): { R: number; Z: number } {
    const T = this.tubes[i].tube;
    return { R: atLength(T, T.R, s), Z: atLength(T, T.Z, s) };
  }
  B(i: number, s: number): number { const T = this.tubes[i].tube; return atLength(T, T.B, s); }

  /** Poloidal flux the band carries per radian (Wb/rad): R_omp B_pol,omp width. */
  dPsi(i: number): number { return this.refRBp[i] * this.widths[i]; }

  /** Full-torus volume (m^3) of cell c of a leg on tube i. */
  cellVolume(i: number, leg: Leg1D, c: number): number { return (this.bandArea[i] * leg.Ac[c] * leg.ds[c]) / leg.Af[0]; }
  /** Full-torus area (m^2) of face k of a leg on tube i (k = n: the target, perpendicular to B). */
  faceArea(i: number, leg: Leg1D, k: number): number { return (this.bandArea[i] * leg.Af[k]) / leg.Af[0]; }
  /** A per-unit-upstream-area quantity of tube i (Leg1D diagnostics) as a full-torus total. */
  total(i: number, perUpstreamArea: number): number { return perUpstreamArea * this.bandArea[i]; }

  /** Sol2D's view of the legs (one per tube, in order). */
  sol2dTubes(legs: Leg1D[]): Sol2DTube[] {
    this.checkLegs(legs);
    return this.tubes.map((t, i) => ({
      leg: legs[i], depth: t.depth, width: this.widths[i], volumeFactor: this.volumeFactor[i],
      expansion: (s: number) => atLength(t.tube, t.tube.poloidalExpansion, s), bPol: (s: number) => atLength(t.tube, t.tube.Bp, s),
      position: (s: number) => this.position(i, s), positionInverse: (x: number) => this.positionInverse(i, x),
      ...(this.sharedPhi[i] < 1 ? { sharedPhi: this.sharedPhi[i] } : {}), ...(this.sharedFrom[i] > 0 ? { sharedFrom: this.sharedFrom[i] } : {}),
    }));
  }

  /** TubeNeutralCoupling's view of the legs: per-radian flux, |B|, path and poloidal band width along the tube. */
  coupledTubes(legs: Leg1D[]): CoupledTube[] {
    this.checkLegs(legs);
    return this.tubes.map((t, i) => {
      const dPsi = this.dPsi(i), T = t.tube;
      return {
        leg: legs[i], dPsi, path: (s: number) => this.point(i, s), B: (s: number) => this.B(i, s),
        width: (s: number) => dPsi / (atLength(T, T.R, s) * atLength(T, T.Bp, s)),
      };
    });
  }

  private checkLegs(legs: Leg1D[]): void {
    if (legs.length !== this.tubes.length) throw new Error(`TubeFan: ${legs.length} legs for ${this.tubes.length} tubes`);
    legs.forEach((l, i) => { if (Math.abs(l.p.length / this.tubes[i].length - 1) > 1e-9) throw new Error(`TubeFan: leg ${i} is ${l.p.length} m, tube ${this.tubes[i].length} m`); });
  }
}
