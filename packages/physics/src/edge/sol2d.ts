/**
 * Coupled 2-D SOL: N Leg1D flux tubes side by side, solved as ONE implicit system. The cross-field
 * transport between tubes is in the Newton Jacobian, not lagged: the lagged tube-by-tube iteration
 * (RadialExchange + RadialIteration) stalls when exchange across a sub-mm band (D / d w ~ 1e5 /s) is
 * much faster than parallel losses (c_s / L ~ 1e3 /s); it converges at ~(loss / exchange) per sweep.
 *
 * Grid: all tubes share their cell faces in a matching coordinate phi in [0, 1] (default s / L; traced
 * tubes use the normalised poloidal distance), so cell i of every tube sits at the same place and
 * exchanges only with cell i of its neighbours -- the structured, field-aligned grid of SOLPS/Hermes-3.
 * The stacked state is laid out cell-major (cell i holds every tube's variables), so the 2-D Jacobian is
 * block-tridiagonal along the field with nTubes x nVars blocks, and Implicit1D solves it as is. Regridding
 * equidistributes the largest per-tube monitor in phi and remaps every tube conservatively.
 *
 * Fluxes across the interface between tubes k and j = k + 1 in cell i, per unit binormal length
 * (Hermes-3 anomalous_diffusion), with f the poloidal flux expansion and I the shared side area
 * 0.5 (A_k ds_k / f_k + A_j ds_j / f_j):
 *   particles  G     = D (n_j - n_k) / (d fbar) I,  fbar = sqrt(f_k f_j), d = depth_j - depth_k
 *   heat, s    Q_s   = 3/2 T_s,upwind G + chi_s nbar (T_s,j - T_s,k) / (d fbar) I     (s = e, i)
 *   momentum   M     = v_upwind G                    (Leg1D's momentum variable is n v)
 * Each is added to tube k as  +X / V_k  and to tube j as  -X / V_j  (V = w A ds): conservative to round-off.
 * The innermost tube's separatrix side is closed (core sources go in through addCoreSources); the outermost
 * tube's far side is closed or a decay length lambda (G = D n / (lambda f) A ds / f, heat 3/2 T G plus
 * chi n T / (lambda f) A ds / f).
 */
import { equidistribute } from "../numeric/adapt1d";
import { Implicit1D, type Constraint1D, type StepStats } from "../numeric/implicit1d";
import type { Leg1D, LegDiagnostics } from "./leg1d";

const E = 1.602176634e-19;

export interface Sol2DTube {
  leg: Leg1D;
  /** Midplane depth outside the separatrix and band width (m). */
  depth: number;
  width: number;
  /** Poloidal flux expansion relative to the midplane at parallel position s. */
  expansion: (s: number) => number;
  /** Matching coordinate phi(s) in [0, 1], monotonic, and its inverse s(phi). Default s / L. */
  position?: (s: number) => number;
  positionInverse?: (phi: number) => number;
  /** The tube's real volume per unit of width x A(s) ds (e.g. 2 pi R_mid B_pol,mid / B_mid for a toroidal band).
   * Interface fluxes are computed per unit binormal length, scaled by the mean of the two tubes' factors and
   * shared out by each tube's own factor, so the exchange conserves particles, energy and momentum in REAL
   * volumes. Without it (default 1) it conserves only per unit binormal length: tubes at different R or
   * B_pol / B then create or destroy plasma at every interface (audit 2026-11-23: 4.4e19 /s, 9% of the
   * fuelling, on SPARC). */
  volumeFactor?: number;
  /** phi up to which this tube sits beside its neighbours (default 1: everywhere). A tube ending short of the others'
   * target (on a baffle) maps its own end segment onto phi in (sharedPhi, 1]; those cells exchange nothing across
   * field lines, and an inner neighbour's cells there see the far boundary instead (TubeFan baffleTubes). */
  sharedPhi?: number;
  /** Poloidal field (T) at parallel position s: needed by the E x B drift (Sol2DOptions.exb). */
  bPol?: (s: number) => number;
  /** phi from which this tube sits beside its neighbours (default 0). A private-flux tube maps its start (below the
   * X-point, beside the other leg's half of the PFR) onto [0, sharedFrom); those cells exchange nothing across field
   * lines, and a neighbour's cells there see a closed side (the SOL tube beside it is above the X-point, by the core). */
  sharedFrom?: number;
}

export interface Sol2DOptions {
  D: number;
  chiE?: number;
  chiI?: number;
  /** Energy carried per particle by the cross-field particle flux, in units of T (each species): 1.5 (default; Hermes-3
   * anomalous_diffusion) or 2.5 (SOLPS-ITER's 5/2 T Gamma convective flux). A convention bracket for comparing chi with
   * codes using 5/2; the exchange is pairwise, so energy is conserved for any value. */
  exchangeEnthalpy?: number;
  /** Divertor-leg transport: D, chi_e and chi_i (and the far-boundary loss) x factor in cells whose phi centre is at or
   * past `from` (the X-point's phi: the leg below it). Divertor-leg turbulence broadens the target profiles beyond what
   * the upstream coefficients give (TCV: Galassi 2017, Nespoli 2023). Pairwise, so every exchange still conserves. */
  legTransport?: { from: number; factor: number };
  /** Radially rising transport in the SOL: D and chi_e, chi_i (and the far-boundary loss) x (1 + radialRamp x / 1 cm)
   * at a face x outside the separatrix (x = depth > 0; the pair face at the two tubes' mean depth, the far boundary
   * at the outer tube's band edge); 1 inside it. The far-SOL broadening of the blob-dominated region that fitted
   * SOLPS cases put in by hand (rising D_perp profiles). Pairwise, so every exchange still conserves. Default 0. */
  radialRamp?: number;
  /** The particle diffusivity's own ramp: D x (1 + radialRampD x / 1 cm) outside the separatrix (default radialRamp),
   * chi keeping radialRamp. Far-SOL density shoulders (TCV: Vianello 2017) come from filaments that carry particles
   * farther than heat; this lets D rise faster than chi. Pairwise, so every exchange still conserves. */
  radialRampD?: number;
  /** Radial E x B drift across the tubes from the poloidal electric field of phi = lambda T_e (lambda default 3, the
   * sheath potential drop): v_r = -sign lambda (dT_e/ds) / B_pol, positive toward larger depth. With T_e falling
   * toward the target, sign = -1 drives plasma from the SOL into the private flux (TCV forward field: ion grad-B
   * drift toward the X-point, B_t along -phi; E_pol x B_t points to -R, and the LFS PFR lies inward of the SOL);
   * +1 empties it (reversed). A convective pairwise flux n v_r A_side with central (smooth) face averages of n, T
   * and v: conserves like the diffusive exchange. Needs every tube's bPol.
   * potential "sheath" (default): d phi/ds = lambda dT_e/ds. "ohm": the current-free parallel Ohm's law,
   * d phi/ds = (T_e / e) d ln n/ds + 1.71 dT_e/ds (lambda unused): the textbook field along the line, smaller where
   * the density rises toward the target.
   * upwind: carry n, T and v from the donor cell (first-order upwind) instead of the central face average. Monotone at
   * any cell Peclet number v_r d / D; the central average oscillates once that exceeds 2, which the Ohm's-law field
   * reaches in the presheath (d ln n / ds large over the target cells) and the march then never settles.
   * upwind "smooth": Peclet-weighted face values, sigma(P) x donor-side + (1 - sigma(P)) x other side, sigma the logistic
   * function and P = v_r I / (D g) the drift's cell Peclet number against the pair's own particle diffusion (the
   * weighting of Scharfetter-Gummel exponential fitting): central where diffusion dominates, upwind where the drift does,
   * and smooth in v_r. The hard donor switch makes the Jacobian jump where v_r changes sign (the Ohm's-law field does,
   * near the target) and Newton then cycles between two iterates; this keeps it differentiable. */
  exb?: { sign: 1 | -1; lambda?: number; potential?: "sheath" | "ohm"; upwind?: boolean | "smooth" };
  far?: "closed" | { decay: number };
  /** Cross-field transport of the tubes' neutral atoms between neighbours (implicit, like the plasma):
   * G_n = (nn_j - nn_k) I / (d fbar / D_n + 4 / vbar), with D_n = (e T_n / m_i) / (n (<sv>_cx + <sv>_iz))
   * the same collisional diffusivity as along the tube (harmonic mean of the two cells, i.e. in series),
   * limited by the one-way thermal flux vbar n / 4 when the gap is thinner than a mean free path. No
   * neutral flux through the outer sides (an external 2-D model owns those: TubeNeutralCoupling with
   * implicitNeighbours). Default off. */
  neutrals?: boolean;
  /** The shared phi faces to start on (a checkpoint's phiFaces). Default: tube 0's faces mapped to phi. The phi <-> s
   * maps are interpolated, so phi(s(phi)) is not exactly phi near the X-point (where phi is nearly flat in s): deriving
   * the faces again from tube 0 on a restart moved other tubes' faces by up to 1.2% of a cell and perturbed a
   * converged state (audit 2026-11-26). */
  phiFaces?: ArrayLike<number>;
  /** Scale of the momentum variable n v (m^-2 s^-1) in the Newton damping, the equilibration and the steadiness norm
   * (default 1e22). Newton damps the whole update to at most 50% relative change, relative to max(|u|, scale): with
   * 1e22, a near-target cell whose flow reverses (n v ~ 1e23-1e24 through zero, resolved on a target-graded grid)
   * throttles every Newton step to ~1% of the update and the march stalls at dt ~ 1e-10 s (2026-11-28). */
  momentumScale?: number;
  /** The tube whose cell faces define the default phi faces and the regrid's (default 0; the separatrix tube when
   * private-flux tubes come first). */
  refTube?: number;
}

export interface ExchangeField { S: Float64Array; Qe: Float64Array; Qi: Float64Array; M: Float64Array; N: Float64Array }

export class Sol2D {
  readonly nT: number;
  /** Cells per tube and variables per tube cell. */
  readonly n: number;
  readonly nv: number;
  /** Variables per stacked cell (nT * nv). */
  readonly NV: number;
  readonly U: Float64Array;
  private readonly solver: Implicit1D;
  /** Linear solves of the Newton systems by path (sparse frontal / block Thomas / frontal pivot fallbacks). */
  get linStats() { return this.solver.linStats; }
  private readonly tu: Float64Array[];
  private readonly to: Float64Array[];
  private readonly fx: Float64Array[];
  private readonly D: number;
  private readonly chiE: number;
  private readonly xh: number;
  private readonly chiI: number;
  /** Cells of each tube that sit beside their neighbours' (sharedPhi), from the current phi faces. */
  shared: number[] = [];
  /** First cell of each tube that sits beside its neighbours (sharedFrom). */
  sharedStart: number[] = [];
  /** Per-cell transport multiplier (legTransport), from the current phi faces. */
  legMult = new Float64Array(0);
  /** Per tube, per cell: 1 / B_pol at the cell centre (exb), refreshed with the phi faces. */
  private invBp: Float64Array[] = [];
  rhsCalls = 0;
  private scale: number[] = [];

  constructor(readonly tubes: Sol2DTube[], readonly o: Sol2DOptions) {
    const legs = tubes.map((t) => t.leg);
    this.nT = legs.length; this.n = legs[0].n; this.nv = legs[0].nv; this.NV = this.nT * this.nv;
    if (legs.some((l) => l.n !== this.n || l.nv !== this.nv)) throw new Error("Sol2D: every tube needs the same nCells and temperature model");
    this.D = o.D; this.chiE = o.chiE ?? 0; this.chiI = o.chiI ?? 0; this.xh = o.exchangeEnthalpy ?? 1.5;
    this.tu = legs.map((l) => new Float64Array(l.u.length));
    this.to = legs.map((l) => new Float64Array(l.u.length));
    this.fx = legs.map((l) => new Float64Array(l.n));
    this.U = new Float64Array(this.n * this.NV);
    // Share tube 0's faces (in phi) with every tube.
    if (o.phiFaces && o.phiFaces.length !== this.n + 1) throw new Error(`Sol2D: phiFaces has ${o.phiFaces.length} entries, the tubes ${this.n + 1} faces`);
    const rt = o.refTube ?? 0;
    this.setPhiFaces(o.phiFaces ? Float64Array.from(o.phiFaces) : Float64Array.from(legs[rt].sf, (s) => this.phi(rt, s)));
    const ms = o.momentumScale ?? 1e22;
    const tubeScale = this.nv === 5 ? [1e19, ms, 1e3, 1e16, 1e3] : [1e19, ms, 1e3, 1e16];
    const scale = Array.from({ length: this.NV }, (_, k) => tubeScale[k % this.nv]);
    this.scale = scale;
    const growth = (this.nv === 5 ? [0, 2, 4] : [0, 2]).flatMap((v) => legs.map((_, k) => k * this.nv + v));
    // Jacobian colouring: tube k's variables reach tubes k-1..k+1 only, so tubes k = c mod 3 are perturbed together.
    const varGroups: number[][] = [];
    for (let c = 0; c < 3; c++) for (let v = 0; v < this.nv; v++) {
      const g: number[] = [];
      for (let k = c; k < this.nT; k += 3) g.push(k * this.nv + v);
      if (g.length) varGroups.push(g);
    }
    // fdFloor 1e-4: perturb each variable by fdEps max(|u|, 1e-4 scale). With the full scale as the floor, the cold
    // 1e16 m^-3 private-flux / far-SOL cells by the target saw ~0.5% kicks in T, an inexact Jacobian, and Newton
    // converging only linearly (8-15 iterations, dt stuck near 3e-6 s); at 1e-4, 1-3 iterations (TCV-X21, 2026-12-06).
    const varRows = (V: number) => { const k = Math.floor(V / this.nv), r: number[] = []; for (let j = Math.max(0, k - 1); j <= Math.min(this.nT - 1, k + 1); j++) for (let v = 0; v < this.nv; v++) r.push(j * this.nv + v); return r; };
    this.solver = new Implicit1D(
      { nCells: this.n, nVars: this.NV, scale, rhs: (u, out) => this.rhs(u, out), project: (u) => this.project(u), ...(globalThis.process?.env?.SOL2D_NOCOLOUR ? {} : { varGroups, varRows, gridCols: this.nT, gridCol: (V: number) => Math.floor(V / this.nv) }) },
      { newtonTol: 1e-7, maxNewton: 15, fdFloor: Number(globalThis.process?.env?.SOL2D_FDFLOOR ?? 1e-4), equilibrate: !globalThis.process?.env?.SOL2D_NOEQ, stepGrowth: { vars: growth, factor: Number(globalThis.process?.env?.LEG_STEP_GROWTH ?? 4) }, admissible: (u, uOld) => this.admissible(u, uOld) },
    );
    this.pack();
  }

  private phi(k: number, s: number): number {
    const t = this.tubes[k];
    return t.position ? t.position(s) : s / t.leg.p.length;
  }
  private sOf(k: number, phi: number): number {
    const t = this.tubes[k];
    return t.positionInverse ? t.positionInverse(phi) : phi * t.leg.p.length;
  }

  /** Put every tube on the faces phi (n + 1 values, 0..1), remapping conservatively. */
  /** The shared faces in phi the tubes are on now (save with the tubes' states for an exact restart). */
  phiFaces = new Float64Array(0);
  setPhiFaces(phiF: Float64Array): void {
    this.phiFaces = Float64Array.from(phiF);
    this.shared = this.tubes.map((t) => { const p = t.sharedPhi ?? 1; let m = 0; while (m < phiF.length - 1 && phiF[m + 1] <= p + 1e-12) m++; return m; });
    const lt = this.o.legTransport;
    this.legMult = Float64Array.from({ length: phiF.length - 1 }, (_, i) => (lt && 0.5 * (phiF[i] + phiF[i + 1]) >= lt.from ? lt.factor : 1));
    this.sharedStart = this.tubes.map((t) => { const p = t.sharedFrom ?? 0; let m = 0; while (m < phiF.length - 1 && phiF[m] < p - 1e-12) m++; return m; });
    this.tubes.forEach((t, k) => {
      const sf = Float64Array.from(phiF, (p, j) => (j === 0 ? 0 : j === phiF.length - 1 ? t.leg.p.length : this.sOf(k, p)));
      t.leg.remapTo(sf);
      for (let i = 0; i < t.leg.n; i++) this.fx[k][i] = Math.max(t.expansion(t.leg.sc[i]), 1e-6);
    });
    if (this.o.exb) this.invBp = this.tubes.map((t, k) => {
      if (!t.bPol) throw new Error(`Sol2D exb: tube ${k} has no bPol`);
      return Float64Array.from(t.leg.sc, (sc) => 1 / Math.max(Math.abs(t.bPol!(sc)), 1e-3));
    });
  }

  /** Stack the tubes' states into U (cell-major). */
  pack(): void {
    const { n, nv, NV } = this;
    this.tubes.forEach((t, k) => { const u = t.leg.u; for (let i = 0; i < n; i++) for (let v = 0; v < nv; v++) this.U[i * NV + k * nv + v] = u[i * nv + v]; });
  }
  /** Write U back into the tubes. */
  unpack(U: Float64Array = this.U): void {
    const { n, nv, NV } = this;
    this.tubes.forEach((t, k) => { const u = t.leg.u; for (let i = 0; i < n; i++) for (let v = 0; v < nv; v++) u[i * nv + v] = U[i * NV + k * nv + v]; });
  }
  private split(U: Float64Array, into: Float64Array[]): void {
    const { n, nv, NV } = this;
    for (let k = 0; k < this.nT; k++) { const u = into[k]; for (let i = 0; i < n; i++) for (let v = 0; v < nv; v++) u[i * nv + v] = U[i * NV + k * nv + v]; }
  }
  private join(from: Float64Array[], U: Float64Array): void {
    const { n, nv, NV } = this;
    for (let k = 0; k < this.nT; k++) { const u = from[k]; for (let i = 0; i < n; i++) for (let v = 0; v < nv; v++) U[i * NV + k * nv + v] = u[i * nv + v]; }
  }

  /** Each tube's time derivative du/dt (per cell, Leg1D layout) at the current state, cross-field exchange and far
   * loss included: what is left of every conservation law when the state is not (yet) steady. */
  rates(): Float64Array[] {
    this.pack();
    const OUT = new Float64Array(this.U.length);
    this.rhs(this.U, OUT);
    const r = this.tubes.map((t) => new Float64Array(t.leg.u.length));
    this.split(OUT, r);
    return r;
  }

  /** Where the plasma is least steady: the tube, cell and variable with the largest |du/dt| tau / max(|u|, scale)
   * (the solver's steadiness norm, tau = 1e-3 s as solve() uses). */
  worstSteadiness(): { value: number; tube: number; cell: number; variable: number } {
    const R = this.rates(), sc = this.scale;
    let w = { value: 0, tube: -1, cell: -1, variable: -1 };
    R.forEach((r, k) => { const u = this.tubes[k].leg.u; for (let i = 0; i < this.n; i++) for (let v = 0; v < this.nv; v++) { const x = (Math.abs(r[i * this.nv + v]) * 1e-3) / Math.max(Math.abs(u[i * this.nv + v]), sc[k * this.nv + v]); if (x > w.value) w = { value: x, tube: k, cell: i, variable: v }; } });
    return w;
  }

  private project(U: Float64Array): void {
    this.split(U, this.tu);
    this.tubes.forEach((t, k) => t.leg.project(this.tu[k]));
    this.join(this.tu, U);
  }
  /** Each tube's own admissibility (runaway caps), with the cross-field exchange visible as an external source
   * (the caps scale with the power a tube receives; outer tubes are heated only across field lines). */
  private tuOld: Float64Array[] | null = null;
  private admissible(U: Float64Array, Uold?: Float64Array): boolean {
    let old: Float64Array[] | undefined;
    if (Uold) {
      if (!this.tuOld || this.tuOld.some((a, k) => a.length !== this.tu[k].length)) this.tuOld = this.tu.map((a) => new Float64Array(a.length));
      this.split(Uold, this.tuOld); old = this.tuOld.map((a) => Float64Array.from(a));
    }
    this.split(U, this.tu);
    const X = this.exchange(this.tu, false);
    return this.tubes.every((t, k) => this.withExchange(k, X[k], () => t.leg.admissible(this.tu[k], old?.[k])));
  }

  /** Run fn with tube k's exchange field installed as an external source (cell lookup by centre). */
  private withExchange<T>(k: number, X: ExchangeField, fn: () => T): T {
    const leg = this.tubes[k].leg, prev = leg.p.external;
    const cell = (s: number) => { const sc = leg.sc; let lo = 0, hi = leg.n - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (sc[m] <= s) lo = m; else hi = m; } return Math.abs(sc[hi] - s) < Math.abs(sc[lo] - s) ? hi : lo; };
    leg.p.external = {
      particles: (s, n, T) => (prev?.particles?.(s, n, T) ?? 0) + X.S[cell(s)],
      energy: prev?.energy,
      energySpecies: (s, n, Te, Ti) => { const [a, b] = prev?.energySpecies?.(s, n, Te, Ti) ?? [0, 0]; const c = cell(s); return [a + X.Qe[c], b + X.Qi[c]]; },
      momentum: (s, n, T, v) => (prev?.momentum?.(s, n, T, v) ?? 0) + X.M[cell(s)],
      neutrals: (s) => (prev?.neutrals?.(s) ?? 0) + X.N[cell(s)],
    };
    try { return fn(); } finally { leg.p.external = prev; }
  }

  /** Cross-field exchange sources (per unit volume of each tube's cells) for the per-tube states u.
   * withFar = false leaves out the far-boundary loss (the admissibility caps scale with the power a tube
   * RECEIVES; netting the wall loss against it drove the outer tube's cap to ~50 eV and froze the march). */
  /** The radialRamp transport multiplier at depth x (m). */
  ramp(x: number): number { return 1 + (this.o.radialRamp ?? 0) * Math.max(x, 0) / 1e-2; }
  /** D's multiplier over ramp(x) at depth x: (1 + radialRampD x / 1 cm) / ramp(x); 1 without radialRampD. */
  rampD(x: number): number { return this.o.radialRampD === undefined ? 1 : (1 + this.o.radialRampD * Math.max(x, 0) / 1e-2) / this.ramp(x); }
  exchange(u: Float64Array[], withFar = true): ExchangeField[] {
    const { n, nv, nT } = this, two = nv === 5;
    const X = this.tubes.map(() => ({ S: new Float64Array(n), Qe: new Float64Array(n), Qi: new Float64Array(n), M: new Float64Array(n), N: new Float64Array(n) }));
    const neut = !!this.o.neutrals, exb = this.o.exb, mult0 = 1; // the drift is not a turbulence term: no legTransport factor
    // Neutral diffusivity of tube k's cell i (collisional, as Leg1D uses along the field).
    const Dn = (k: number, i: number, c: { n: number; Te: number; Ti: number }) =>
      this.tubes[k].leg.neutralDiffusivity(i, c.n, Math.max(c.Te, 0.05), Math.max(c.Ti, 0.05));
    const st = (k: number, i: number) => {
      const a = u[k], b = i * nv, d = a[b];
      const Te = two ? a[b + 2] / (1.5 * d * E) : a[b + 2] / (3 * d * E), Ti = two ? a[b + 4] / (1.5 * d * E) : Te;
      return { n: d, v: a[b + 1] / d, Te, Ti };
    };
    for (let k = 0; k < nT; k++) {
      const tk = this.tubes[k], lk = tk.leg, last = k === nT - 1, j = k + 1, ck = tk.volumeFactor ?? 1;
      for (let i = 0; i < n; i++) {
        const a = st(k, i), Vk = tk.width * lk.Ac[i] * lk.ds[i], fk = this.fx[k][i], mult = this.legMult[i];
        // Beside a neighbour only where both tubes' cells are on the shared faces; a tube's own end segment
        // (baffle tube past its cut) is closed sideways; a shared cell with no neighbour sees the far boundary.
        if (i >= this.shared[k] || i < this.sharedStart[k]) continue;
        if (!last && i < this.sharedStart[j]) continue; // a private-flux neighbour's own segment: closed
        if (!last && i < this.shared[j]) {
          const cj = this.tubes[j].volumeFactor ?? 1, cbar = 0.5 * (ck + cj), wk = cbar / ck, wj = cbar / cj;
          const tj = this.tubes[j], lj = tj.leg, b = st(j, i), fj = this.fx[j][i], Vj = tj.width * lj.Ac[i] * lj.ds[i];
          const fbar = Math.sqrt(fk * fj), I = 0.5 * ((lk.Ac[i] * lk.ds[i]) / fk + (lj.Ac[i] * lj.ds[i]) / fj), g = (mult * this.ramp(0.5 * (tk.depth + tj.depth)) * I) / ((tj.depth - tk.depth) * fbar);
          const G = this.D * this.rampD(0.5 * (tk.depth + tj.depth)) * (b.n - a.n) * g, up = G > 0 ? b : a, nbar = 0.5 * (a.n + b.n);
          const Qe = this.xh * E * up.Te * G + this.chiE * nbar * E * (b.Te - a.Te) * g;
          const Qi = this.xh * E * up.Ti * G + this.chiI * nbar * E * (b.Ti - a.Ti) * g;
          const M = up.v * G;
          X[k].S[i] += (wk * G) / Vk; X[k].Qe[i] += (wk * Qe) / Vk; X[k].Qi[i] += (wk * Qi) / Vk; X[k].M[i] += (wk * M) / Vk;
          X[j].S[i] -= (wj * G) / Vj; X[j].Qe[i] -= (wj * Qe) / Vj; X[j].Qi[i] -= (wj * Qi) / Vj; X[j].M[i] -= (wj * M) / Vj;
          if (exb) {
            // v_r = -sign (d phi/ds) / B_pol at the face: the two tubes' own central differences (one-sided at the
            // ends), averaged. Convective flux with central face values (smooth in u).
            const ohm = exb.potential === "ohm", lam = exb.lambda ?? 3;
            const dPhids = (q: number) => {
              const l = this.tubes[q].leg, i0 = Math.max(i - 1, 0), i1 = Math.min(i + 1, n - 1), p0 = st(q, i0), p1 = st(q, i1), h = l.sc[i1] - l.sc[i0];
              return ohm ? (0.5 * (p0.Te + p1.Te) * Math.log(p1.n / p0.n) + 1.71 * (p1.Te - p0.Te)) / h : (lam * (p1.Te - p0.Te)) / h;
            };
            const vr = -exb.sign * 0.5 * (dPhids(k) * this.invBp[k][i] + dPhids(j) * this.invBp[j][i]);
            // v_r > 0 carries k (smaller depth) into j; the donor cell is k then.
            // Weight of cell k (the side v_r > 0 carries from) in the face values: 1/0 upwind, 1/2 central, logistic in P smooth.
            const Dg = this.D * this.rampD(0.5 * (tk.depth + tj.depth)) * g;
            const wa = exb.upwind === "smooth" ? (Dg > 0 ? 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, (vr * I * mult0) / Dg)))) : vr > 0 ? 1 : 0) : exb.upwind ? (vr > 0 ? 1 : 0) : 0.5;
            const fc = (x: number, y: number) => wa * x + (1 - wa) * y;
            const Gd = vr * fc(a.n, b.n) * I * mult0, Te = fc(a.Te, b.Te), Ti = fc(a.Ti, b.Ti), vb = fc(a.v, b.v);
            const Qed = this.xh * E * Te * Gd, Qid = this.xh * E * Ti * Gd, Md = vb * Gd;
            X[k].S[i] -= (wk * Gd) / Vk; X[k].Qe[i] -= (wk * Qed) / Vk; X[k].Qi[i] -= (wk * Qid) / Vk; X[k].M[i] -= (wk * Md) / Vk;
            X[j].S[i] += (wj * Gd) / Vj; X[j].Qe[i] += (wj * Qed) / Vj; X[j].Qi[i] += (wj * Qid) / Vj; X[j].M[i] += (wj * Md) / Vj;
          }
          if (neut) {
            const Lk = lk, Tn = Lk.p.atomEnergyTemp ?? Lk.p.neutralTemp, vbar = Math.sqrt((8 * Tn * E) / (Math.PI * Lk.mi));
            const dk = Dn(k, i, a), dj = Dn(j, i, b), Dh = (2 * dk * dj) / (dk + dj);
            const Gn = ((u[j][i * nv + 3] - u[k][i * nv + 3]) * I) / ((tj.depth - tk.depth) * fbar / Dh + 4 / vbar);
            X[k].N[i] += (wk * Gn) / Vk; X[j].N[i] -= (wj * Gn) / Vj;
          }
        } else if (withFar && this.o.far && this.o.far !== "closed") {
          // n ~ exp(-x / lam) beyond the band edge, which sits half a band width outside the cell centre.
          const lam = this.o.far.decay, g = ((mult * this.ramp(tk.depth + 0.5 * tk.width) * lk.Ac[i] * lk.ds[i]) / (fk * fk * lam)) * Math.exp(-0.5 * tk.width / lam);
          const G = -this.D * this.rampD(tk.depth + 0.5 * tk.width) * a.n * g;
          X[k].S[i] += G / Vk;
          X[k].Qe[i] += (this.xh * E * a.Te * G - this.chiE * a.n * E * a.Te * g) / Vk;
          X[k].Qi[i] += (this.xh * E * a.Ti * G - this.chiI * a.n * E * a.Ti * g) / Vk;
          X[k].M[i] += (a.v * G) / Vk;
        }
      }
    }
    return X;
  }

  /** du/dt of the stacked system: each tube's own Leg1D physics (with its external sources, e.g. core
   * fuelling/heating) plus the cross-field exchange. */
  rhs(U: Float64Array, OUT: Float64Array): void {
    this.rhsCalls++;
    const { n, nv, nT } = this;
    this.split(U, this.tu);
    for (let k = 0; k < nT; k++) this.tubes[k].leg.rhs(this.tu[k], this.to[k]);
    const X = this.exchange(this.tu);
    for (let k = 0; k < nT; k++) {
      const o = this.to[k], x = X[k];
      for (let i = 0; i < n; i++) {
        const b = i * nv;
        o[b] += x.S[i]; o[b + 1] += x.M[i]; o[b + 3] += x.N[i];
        if (nv === 5) { o[b + 2] += x.Qe[i]; o[b + 4] += x.Qi[i]; } else o[b + 2] += x.Qe[i] + x.Qi[i];
      }
    }
    this.join(this.to, OUT);
  }

  /** A constraint holding the upstream (cell 0) density of tube k at nTarget by adjusting a positive source
   * amplitude (e.g. the core fuelling of addCoreSources): Hermes-3's upstream_density_feedback, solved exactly. */
  densityConstraint(k: number, nTarget: number, amplitude: { get(): number; set(x: number): void }, o: { tau?: number; maxStepChange?: number } = {}): Constraint1D {
    const at = k * this.nv;
    // Constraint1D convention: lambda relaxes as c/tau, so c must fall as the fuelling rises.
    return {
      get: () => Math.log(amplitude.get()), set: (l) => amplitude.set(Math.exp(l)),
      residual: (U) => 1 - U[at] / nTarget, tau: o.tau ?? 1e-4, maxStepChange: o.maxStepChange ?? 0.3, maxStep: 1,
    };
  }

  /** Called after regrid() moves the cells, with each tube's old cell centres: per-cell inputs that
   * live outside the plasma state (e.g. a TubeNeutralCoupling's neutral backgrounds and its tube ->
   * grid cell map) must follow the cells. */
  onRegrid?: (sOld: Float64Array[]) => void;

  /** Shared regrid: equidistribute the largest per-tube monitor over phi, then remap every tube. */
  regrid(o: { minMove?: number } = {}): number {
    this.unpack();
    const mons = this.tubes.map((t) => t.leg.monitor());
    const rt = this.o.refTube ?? 0, phiF = Float64Array.from(this.tubes[rt].leg.sf, (s) => this.phi(rt, s));
    // Leg1D.monitor() is a density per unit s / L; equidistribution runs in phi, so convert each tube's
    // monitor to a density per unit phi (x ds / (L dphi)) before taking the max over tubes. Without this,
    // fronts where dphi/ds ~ B_pol/B is small (X-point, divertor leg) got B_pol/B too few cells.
    const w = Float64Array.from({ length: this.n }, (_, i) => {
      const dphi = Math.max(phiF[i + 1] - phiF[i], 1e-12);
      return Math.max(...mons.map((m, k) => (m[i] * this.tubes[k].leg.ds[i]) / (this.tubes[k].leg.p.length * dphi)));
    });
    const newF = equidistribute(phiF, w, { smoothing: 2, uniformFraction: 0.2, maxRatio: 1.5, maxRatioPasses: 30 });
    let move = 0;
    for (let k = 1; k < this.n; k++) move = Math.max(move, Math.abs(newF[k] - phiF[k]) / Math.min(phiF[k] - phiF[k - 1], phiF[k + 1] - phiF[k]));
    if (move < (o.minMove ?? 0)) return move;
    const sOld = this.tubes.map((t) => Float64Array.from(t.leg.sc));
    this.setPhiFaces(newF);
    this.pack();
    this.onRegrid?.(sOld);
    return move;
  }

  /** Put every tube on the given shared phi faces (a fixed production grid), remapping conservatively, and tell
   * onRegrid so per-cell inputs follow. A no-op when the tubes are already on exactly these faces. */
  moveTo(phiF: ArrayLike<number>): boolean {
    if (phiF.length !== this.n + 1) throw new Error(`Sol2D.moveTo: ${phiF.length} faces for ${this.n} cells`);
    if (Array.prototype.every.call(phiF, (p: number, j: number) => p === this.phiFaces[j])) return false;
    this.unpack();
    const sOld = this.tubes.map((t) => Float64Array.from(t.leg.sc));
    this.setPhiFaces(Float64Array.from(phiF));
    this.pack();
    this.onRegrid?.(sOld);
    return true;
  }

  /** March to steady state (pseudo-transient backward Euler on the whole 2-D system). */
  solve(o: { dt0?: number; tol?: number; maxSteps?: number; tEnd?: number; dtMax?: number; regridEvery?: number; constraint?: Constraint1D; onStep?: (t: number, s: StepStats) => void; steadyDt?: number } = {}) {
    this.pack();
    let k = 0;
    const every = o.regridEvery ?? 0;
    const r = this.solver.solveSteady(this.U, {
      dt0: o.dt0 ?? 1e-8, tol: o.tol ?? 1e-6, tauSteady: 1e-3, maxSteps: o.maxSteps ?? 4000, tEnd: o.tEnd, dtMax: o.dtMax, constraint: o.constraint, steadyDt: o.steadyDt,
      onStep: (t, s) => { if (every > 0 && ++k % every === 0) this.regrid({ minMove: 1.5 }); o.onStep?.(t, s); },
    });
    this.unpack();
    return r;
  }

  /** Plasma the outermost tube loses through the far boundary, per unit volume of each of its cells
   * (m^-3 s^-1, >= 0); zero for a closed far side. For recycling it into an external neutral model. */
  farLoss(): Float64Array { return this.farLosses()[this.nT - 1]; }
  /** farLoss for every tube: with baffle tubes (sharedPhi) an inner tube's cells beyond its neighbour's shared
   * segment also face the far boundary. */
  farLosses(): Float64Array[] {
    this.pack(); this.split(this.U, this.tu);
    const X = this.exchange(this.tu), Xin = this.exchange(this.tu, false);
    return X.map((x, k) => Float64Array.from(x.S, (v, i) => Math.max(0, Xin[k].S[i] - v)));
  }

  /** Per-tube integrated exchange and the far-boundary loss, in real volume (per unit binormal length x volumeFactor:
   * particles/s and W when the factors are set; per unit binormal length without them). */
  budget(): { particles: number[]; energy: number[]; far: { particles: number; energy: number }; imbalance: { particles: number; energy: number } } {
    this.pack(); this.split(this.U, this.tu);
    const X = this.exchange(this.tu);
    const P: number[] = [], Q: number[] = [];
    this.tubes.forEach((t, k) => { let p = 0, q = 0; for (let i = 0; i < this.n; i++) { const V = (t.volumeFactor ?? 1) * t.width * t.leg.Ac[i] * t.leg.ds[i]; p += X[k].S[i] * V; q += (X[k].Qe[i] + X[k].Qi[i]) * V; } P.push(p); Q.push(q); });
    const sum = (a: number[]) => a.reduce((x, y) => x + y, 0), abs = (a: number[]) => a.reduce((x, y) => x + Math.abs(y), 0) || 1;
    const far = { particles: -sum(P), energy: -sum(Q) };
    const inner = (a: number[], f: number) => { const b = a.slice(); b[b.length - 1] += f; return sum(b) / abs(b); };
    return { particles: P, energy: Q, far, imbalance: { particles: inner(P, far.particles), energy: inner(Q, far.energy) } };
  }

  /** Leg1D diagnostics of tube k with the exchange included as an external source (so the per-tube power
   * and particle balances close on the coupled state). */
  diagnostics(k: number): LegDiagnostics {
    this.pack(); this.split(this.U, this.tu);
    const X = this.exchange(this.tu)[k];
    return this.withExchange(k, X, () => this.tubes[k].leg.diagnostics());
  }
}
