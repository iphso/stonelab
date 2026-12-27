/** Time-dependent 1-D scrape-off-layer / divertor-leg fluid model along a flux tube, in the
 * SD1D / Hermes-3 1-D class (Dudson et al., PPCF 61 065008 (2019); Dudson et al., Hermes-3 (2024)):
 *
 *   dn/dt      = -(1/A) d(A n v)/ds + S_iz - S_rec
 *   d(nv)/dt   = -(1/A) d(A n v^2)/ds - (1/m) dp/ds - v (S_rec + R_cx)
 *   d(3/2 p)/dt= -(1/A) d(A (5/2 p v + q))/ds + v dp/ds - P_rad,z - P_rad,H - E_iz S_iz
 *                + 3/2 T_n S_iz - 3/2 (T - T_n) R_cx - 3 T S_rec
 *   dn0/dt     =  (1/A) d(A D0 dn0/ds)/ds - S_iz + S_rec + R * (recycled target flux)
 *
 * with p = 2 n T (T_e = T_i), q = -kappa0 T^2.5 dT/ds, A(s) the flux-tube area (A ~ 1/B from the
 * traced field line), Bohm sheath at the target (v >= c_s, energy flux gamma n T c_s), the
 * upstream density held at n_up and the parallel heat flux q_u imposed at s = 0.
 * Rates: radas/OpenADAS deuterium (SCD, ACD, CCD, PLT, PRB); impurity cooling L_z(T, n_e) at a
 * fixed concentration c_z of n_e. Recombination energy: Hermes-3's ADAS convention, the plasma
 * loses PRB n^2 - E_iz S_rec (the binding energy that PRB counts was never thermal).
 *
 * Numerics: finite volume, first-order Rusanov convection, Kirchhoff-form conduction (exact for
 * steady Spitzer conduction), grid packed toward the target, backward Euler + Newton through
 * numeric/Implicit1D. SI units except T in eV. */

import type { HydrogenRates, RateTable } from "../atomic/rates";
import type { MolecularRates } from "../atomic/amjuel";
import { Implicit1D, type Constraint1D, type StepStats } from "../numeric/implicit1d";
import { equidistribute, remapConservative, type EquidistributeOptions } from "../numeric/adapt1d";
import { AMU, E_CHARGE, KAPPA_E0 } from "../plasma/formulary";

export interface LegParams {
  /** OMP -> target parallel length (m). */
  length: number;
  nCells?: number;
  /** 0 = uniform; up to ~0.95 packs cells toward the target. */
  gridPacking?: number;
  /** Flux-tube area relative to upstream, A(s) (default 1: straight tube). */
  area?: (s: number) => number;
  /** Parallel heat flux into the tube at s = 0 (W/m^2). */
  qUpstream: number;
  /** Upstream (separatrix) density held fixed (m^-3). */
  nUpstream: number;
  /** "two-sided" (default): n_u = nUpstream exactly, the pin adds or removes plasma (removed plasma
   * takes its momentum and energy). "fuel-only": the pin only adds plasma where n_u < nUpstream (a
   * floor); excess plasma must leave through the target (stagnation-point upstream). */
  upstreamPin?: "two-sided" | "fuel-only";
  /** Ion mass (amu). */
  ionMass?: number;
  recycling?: number;
  sheathGamma?: number;
  /** Franck-Condon neutral temperature (eV). */
  neutralTemp?: number;
  /** Recycled-atom temperature (eV) for the atoms' ENERGY and their parallel (and Sol2D cross-tube) diffusivity, when
   * it differs from neutralTemp, e.g. target-reflected atoms that keep a share of their impact energy. The side escape
   * to an external gas model keeps neutralTemp (TubeNeutralCoupling requires one atom temperature for that hand-off).
   * The energy terms still use min(T, T_i) per cell; neutralPin.temp (kinetic atoms) wins over it. Default neutralTemp. */
  atomEnergyTemp?: number;
  hydrogen: HydrogenRates;
  impurity?: { cooling: RateTable; fraction: number };
  /** Electron conductivity Zeff correction: kappa = kappa0 / kappaZ. */
  kappaZ?: number;
  /** Ionisation potential (eV). */
  ionisationEnergy?: number;
  /** Neutrals leaving the flux tube sideways (an open divertor): rate v_n / width(s), with v_n the
   * neutral thermal speed and width(s) the perpendicular distance a neutral must cross to leave
   * (m). Neutrals that ionise first stay; the rest are lost to the tube (pumped / other flux
   * surfaces). Omitted = a closed tube (every recycled neutral stays until it ionises). */
  neutralEscape?: {
    width: (s: number) => number;
    /** Neutral density of the surrounding (pumped) divertor volume, m^-3. With it the exchange is
     * -(v_n / width)(n0 - background): the tube drains to it where over-full and is refilled (as by
     * a gas puff) where under-full. Default 0: pure loss. Use a width of Infinity where the tube is
     * not in contact with the reservoir (e.g. above the X-point). A Float64Array gives a density per
     * cell (an external 2-D neutral field, TubeNeutralCoupling exchange mode). */
    background?: number | Float64Array;
  };
  /** Projection of isotropic neutral diffusion onto the field line: neutrals cross a poloidal
   * distance d in the time they would need for d along s, i.e. a parallel distance d (B/B_pol), so
   * D_parallel = D (B/B_pol)^2. Default 1 (diffusion purely along s). Hermes-3's `dneut`. */
  neutralDiffusionFactor?: (s: number) => number;
  /** Separate electron and ion temperatures (energy equations for each, Braginskii ion
   * conduction, collisional equipartition, species sheath transmission). Default false: T_i = T_e. */
  twoTemperature?: boolean;
  /** Fraction of the upstream heat flux (and of external energy sources) that enters the ions
   * (two-temperature mode). Default 0.5. */
  ionHeatFraction?: number;
  /** Ion sheath heat transmission; the electron one is sheathGamma - sheathGammaIon, so the total
   * is sheathGamma when T_i = T_e. Default 2.5. */
  sheathGammaIon?: number;
  /** "fixed": sheathGamma / sheathGammaIon. "kinetic" (two-temperature mode): gamma_e = 2 + e phi/T_e
   * with the zero-current potential e phi/T_e = 0.5 ln[(m_i / 2 pi m_e) / (1 + T_i/T_e)], gamma_i = 2.5.
   * The ions' flow energy (m_i c_s^2 / 2) is NOT added: in this internal-energy formulation the
   * v dp/ds work term has already moved it out of E_i (Hermes-3 adds it to gamma_i and subtracts it
   * again in its boundary flux, sheath_boundary.cxx, so its net ion term is also 2.5 T_i). Adding it
   * here double-counts and drains the ions to the temperature floor. */
  sheathModel?: "fixed" | "kinetic";
  /** Target-face fluxes. "ghost" (legacy): last-cell n, T and a Rusanov ghost cell for momentum, whose
   * dissipation makes the momentum flux inconsistent with Gamma when the recycling layer is under-resolved
   * (grid-dependent T_t / n_t; audit 2026-11-15). "consistent" (Hermes-3 style): sheath-entrance n, T from
   * the last two cells (exponential extrapolation if falling toward the target, else zero gradient),
   * v_s = max(v, c_s(T_s)), and Gamma = n_s v_s, momentum n_s v_s^2 + p_s, energy gamma n_s T_s v_s.
   * EXPERIMENTAL: without the ghost cell's dissipation the last cell's velocity is not tied to the Bohm speed
   * and reverses on coarse grids (M = -0.29 in the 120 m / 1 GW m^-2 test). Default stays "ghost"; resolve the
   * recycling layer instead (smaller monitorLength). */
  sheathFlux?: "ghost" | "consistent";
  /** Parallel ion conductivity kappa0_i (W m^-1 eV^-3.5); default 60 (Stangeby; Braginskii 3.9 n T tau_i/m_i
   * gives ~74 for D at ln Lambda = 12). */
  kappaI0?: number;
  /** Coulomb logarithm for equipartition (two-temperature mode). Default 12. */
  coulombLog?: number;
  /** Parallel heat-flux limiter (SOLPS harmonic form): the conducted flux is q_SH / (1 + |q_SH| / q_FL) with
   * q_FL = alpha n e T sqrt(e T / m) (m = m_e for electrons, m_i for ions), n and T at the face. Omitted, or a
   * species' alpha omitted, = pure Spitzer-Harm (Braginskii) conduction. Typical SOLPS values: electron 0.15-0.2,
   * ion 0.5. Single-temperature legs apply the electron alpha to their (electron) conduction. */
  fluxLimiter?: { electron?: number; ion?: number };
  /** Sensitivity bracket for charge exchange, NOT a physics model: multipliers on the ion energy (1.5 (T_i - T_n) e R_cx)
   * and momentum (v R_cx) that charge exchange removes from the plasma. 1 (default): the hot CX atom takes it all
   * away (the atoms then have no energy equation, so it leaves the plasma). 0: every CX atom re-ionises in the same
   * cell and returns it. Conservative either way (the plasma books use these same sources). */
  cxLoss?: { energy?: number; momentum?: number };
  /** Frictional (viscous-mixing) heating of the ions: + 1/2 m_i v^2 (R_cx x cxLoss.momentum + S_iz + molecular ion
   * source), as Hermes-3 includes (v_n = 0 here). The energy equation is for internal energy only: an ion born at rest
   * (ionisation) or a CX exchange (momentum v R_cx lost) takes m_i v^2 per event out of the flow's kinetic energy,
   * of which 1/2 m_i v^2 leaves with the fast atom (CX) or is the newborn ion's share (ionisation), and the other
   * 1/2 m_i v^2 is thermalised. Without it that half disappears from the books. Default false (2026-12-05: kept
   * off until runs show its effect; see EXPERIMENT_LOG). Booked as balance.friction. With kinetic atoms (neutralPin.vpar)
   * the term is 1/2 m_i v (v - 2 v_n): then the plasma's total-energy gain from the atoms is exactly the Monte Carlo's
   * tally (internal + v F - 1/2 m v^2 S_iz = 3/2 T_n S_iz - (3/2 T_i - 3/2 T_n + 1/2 m v^2) R_cx). */
  frictionalHeating?: boolean;
  /** Neutrals owned by an external (2-D) neutral model: the tube's neutral density is held at
   * density[i] for cell i (a stiff implicit relaxation, like the upstream density pin), and the
   * tube's own recycling, neutral diffusion and escape are off -- the external model receives the
   * recycled target flux and returns the neutral field. Update `density` between solves.
   * Kinetic neutrals (opt-in): `temp` (eV) is the atoms' own temperature per cell, 2/3 of their mean kinetic energy, and
   * `vpar` (m/s) their mean velocity along the tube, both from a Monte Carlo solve (neutrals/kinetic.ts). They replace
   * the fixed bath T_n,eff = min(neutralTemp, T_i) in the ionisation and CX energy terms, and give ionised and CX'd atoms
   * their parallel momentum; at the coupled fixed point the plasma then gains exactly the energy and momentum the Monte
   * Carlo tallied (both rates are speed-independent there). Omitted: the fixed bath, unchanged. */
  neutralPin?: { density: Float64Array; rate?: number; temp?: Float64Array; vpar?: Float64Array };
  /** External volumetric sources at parallel position s, given the local n (m^-3) and T (eV):
   * particles (m^-3 s^-1) and energy (W/m^3). Used for cross-field exchange between coupled tubes;
   * a source that depends on the local state is treated implicitly by the solver. */
  /** Molecular hydrogen (D2) density per cell (m^-3), owned by an external (2-D) model like
   * neutralPin, with the reduced AMJUEL molecule model (atomic/amjuel.ts): MAR/MAD/MAI, dissociation
   * and molecular ionisation act on the plasma as ion sources/sinks, electron energy costs, the
   * thermal energy of the pairs MAR removes and the momentum they carry. The atoms the molecules
   * release are the external model's business (they appear in its atom source).
   * \`scale\` (default 1) multiplies \`density\`: a coupler rescales a lagged external field by the current
   * recycling flux between external solves (as SOLPS rescales EIRENE sources), so the recycling source
   * follows the plasma inside a solve instead of staying frozen. */
  molecules?: { density: Float64Array; rates: MolecularRates; scale?: number };
  external?: {
    particles?: (s: number, n: number, T: number) => number;
    /** Heating (W/m^3) shared between species (two-T: ionHeatFraction to the ions). */
    energy?: (s: number, n: number, T: number) => number;
    /** Heating per species [electrons, ions] (W/m^3) given T_e and T_i (single-T legs pass T twice and add
     * the two): cross-field conduction acts on each species' own temperature. */
    energySpecies?: (s: number, n: number, Te: number, Ti: number) => [number, number];
    momentum?: (s: number, n: number, T: number, v: number) => number;
    /** Neutral atom source (m^-3 s^-1), e.g. cross-field neutral transport between coupled tubes. */
    neutrals?: (s: number) => number;
  };
}

export const LEG_VARS = ["n", "flux", "energy", "neutral"] as const;

/**
 * What this Leg1D can be trusted to do. Validation rows declare the features they need and refuse
 * to run otherwise (no scoring of a version known to be wrong). Flip a flag only together with the
 * test that demonstrates it.
 */
export const LEG1D_FEATURES = {
  /** Neutrals cannot heat the plasma (test: "neutral exchange never heats"). */
  noNeutralHeatBath: true,
  /** Sideways neutral loss for open divertors (test: "open divertor ..."). */
  neutralEscape: true,
  /** traceFront walks c_z(front) through the detachment cliff (test: front.test.ts, sweep
   * 0.1 -> 1.5 m + fixed-c_z consistency; full 0.1 -> 15 m sweep matches fixed-c_z fronts at
   * 2 % and 3 % within 1.6 / 2.6 % in c_z). Grid noise in c_z ~3 % (sawtooth at regrids). */
  frontConstraint: true,
} as const;

export interface LegProfile {
  s: Float64Array;
  area: Float64Array;
  n: Float64Array;
  v: Float64Array;
  T: Float64Array;
  /** Ion temperature (= T in single-temperature mode). */
  Ti: Float64Array;
  p: Float64Array;
  nn: Float64Array;
  /** Volumetric sinks (W/m^3): impurity radiation, hydrogen radiation, ionisation potential. */
  pImpurity: Float64Array;
  pHydrogen: Float64Array;
  sIz: Float64Array;
  sRec: Float64Array;
  /** Molecular terms (zero without molecules): net ion source, MAR sink, electron energy cost (W/m^3). */
  sMol: Float64Array;
  sMar: Float64Array;
  pMol: Float64Array;
}

export interface LegDiagnostics {
  targetTemp: number;
  /** Ion temperatures (= the electron ones in single-temperature mode). */
  targetIonTemp: number;
  upstreamIonTemp: number;
  targetDensity: number;
  targetFlux: number;
  /** Heat flux to the target (W/m^2 parallel), and its fraction of the upstream flux, per area. */
  targetHeatFlux: number;
  powerLossFraction: number;
  /** 1 - (total pressure at the target) / (upstream total pressure). */
  momentumLossFraction: number;
  upstreamTemp: number;
  /** Parallel distance from the target to where T first rises above 5 eV (m). */
  frontDistance: number;
  /** Power balance (W per unit upstream area): in, to target, impurity, hydrogen, ionisation, other. */
  balance: { in: number; target: number; impurity: number; hydrogen: number; ionisation: number; flowWork: number;
    /** Energy brought in by ionised neutrals (their Franck-Condon / thermal 3/2 T_n,eff): a declared
     * input, bounded by 3/2 T_n per neutral supplied (checked in balanceProblems). */
    neutralEnergy: number;
    /** Neutrals supplied per unit upstream area per second: recycled target flux + recombination. */
    neutralSupply: number;
    /** CX and recombination exchange (must not heat). */
    otherSources: number; external: number;
    /** Frictional heating (frictionalHeating): flow kinetic energy thermalised by CX and ionisation (>= 0). It can only
     * come from the flow work, so it is bounded by flowWork (checked in balanceProblems). */
    friction?: number;
    /** Energy carried out by plasma the upstream density pin removes (>= 0; W per unit upstream area). */
    upstreamSink?: number;
    /** Electron energy spent breaking up / ionising molecules (W per unit upstream area). */
    molecular: number;
    residual: number };
  /** Particle balance: target flux * A_t vs net ionisation + upstream source (per unit A_u). */
  particleResidual: number;
  /** The neutral equation is pinned to an external field (neutralPin): the neutral books are not a balance. */
  neutralPinned?: boolean;
  /** The leg's neutral birth temperature (eV), for the neutral-energy bound. */
  neutralTemp: number;
  /** Neutrals lost sideways per unit upstream area per second (0 for a closed tube). */
  neutralEscaped: number;
  /** Net external particle source integrated over the tube (per unit upstream area, s^-1 m^-2). */
  externalParticles: number;
  /** Net neutral source from external.neutrals (per unit upstream area, s^-1 m^-2). */
  externalNeutrals?: number;
  /** Hydrogen nuclei the molecules give the tube (atoms released + net ions made; per unit upstream area, s^-1 m^-2):
   * 2 x the molecules destroyed in it, from the density the tube holds (molecules.density x scale). */
  moleculeNuclei: number;
  /** Parallel momentum books (force per unit upstream area, N/m^2), from the diagnostics' own target state:
   * upstream pressure force, total momentum flux into the target (p + m n v^2 at the sheath entrance), the mirror
   * force sum p dA (area change between faces), volumetric friction (CX, recombination, MAR) and external (e.g.
   * cross-field) momentum, and what a two-sided upstream pin removes. residual = upstream - target + mirror + friction + external + pin, which equals m_i x the
   * integral of d(nv)/dt: 0 at steady state. */
  momentum: { upstream: number; target: number; mirror: number; friction: number; external: number; pin: number; residual: number };
}

const M_E = 9.1093837e-31;

/** The harmonic flux limiter (LegParams.fluxLimiter): q_SH / (1 + |q_SH| / q_FL), q_FL = alpha n e T sqrt(e T / m).
 * alpha undefined or 0 returns q_SH unchanged. */
export function limitedFlux(qSH: number, n: number, T: number, m: number, alpha: number | undefined): number {
  if (!alpha) return qSH;
  const Tf = Math.max(T, 1e-3);
  const qFL = alpha * Math.max(n, 1) * E_CHARGE * Tf * Math.sqrt((E_CHARGE * Tf) / m);
  return qSH / (1 + Math.abs(qSH) / qFL);
}

export class Leg1D {
  readonly p: Required<Omit<LegParams, "impurity" | "area" | "external" | "neutralEscape" | "neutralDiffusionFactor" | "neutralPin" | "molecules" | "sheathFlux" | "fluxLimiter" | "cxLoss" | "frictionalHeating" | "atomEnergyTemp">> & Pick<LegParams, "impurity" | "area" | "external" | "neutralEscape" | "neutralDiffusionFactor" | "neutralPin" | "molecules" | "fluxLimiter" | "cxLoss" | "frictionalHeating" | "atomEnergyTemp">;
  readonly n: number;
  /** Faces (n + 1) and centres (n). */
  readonly sf: Float64Array; // faces; updated in place by setFaces (cell count is fixed)
  readonly sc: Float64Array;
  readonly Af: Float64Array;
  readonly Ac: Float64Array;
  readonly ds: Float64Array;
  readonly mi: number;
  readonly solver: Implicit1D;
  readonly u: Float64Array;
  /** Unknowns per cell: [n, n v, E, n0] (single T, E = 3 n T) or [n, n v, E_e, n0, E_i] (E_s = 3/2 n T_s). */
  readonly nv: number;
  /** Smallest length the adaptive monitor resolves (m). */
  monitorLength = 0.02;
  /** Holds n(0) at n_up through a stiff relaxation (implicit, so it costs nothing). */
  private readonly pinRate = 1e5;

  /** Target-face flux form (LegParams.sheathFlux; env LEG_SHEATH overrides the default for experiments). */
  sheathFlux: "ghost" | "consistent";
  constructor(params: LegParams) {
    this.sheathFlux = params.sheathFlux ?? ((globalThis.process?.env?.LEG_SHEATH as "ghost" | "consistent" | undefined) ?? "ghost");
    this.p = {
      nCells: 160, gridPacking: 0.9, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3,
      kappaZ: 1, ionisationEnergy: 13.6, twoTemperature: false, ionHeatFraction: 0.5, sheathGammaIon: 2.5, sheathModel: "fixed", kappaI0: 60, coulombLog: 12, upstreamPin: "two-sided", ...params,
    };
    const n = (this.n = this.p.nCells);
    const L = this.p.length, w = this.p.gridPacking;
    this.sf = new Float64Array(n + 1);
    for (let k = 0; k <= n; k++) { const x = k / n; this.sf[k] = L * ((1 - w) * x + w * (1 - (1 - x) ** 2)); }
    this.sc = new Float64Array(n);
    this.ds = new Float64Array(n);
    this.Af = new Float64Array(n + 1);
    this.Ac = new Float64Array(n);
    this.setFaces(this.sf);
    this.mi = this.p.ionMass * AMU;
    this.nv = this.p.twoTemperature ? 5 : 4;
    this.u = new Float64Array(n * this.nv);
    this.initialise();
    this.solver = new Implicit1D(
      { nCells: n, nVars: this.nv, scale: this.nv === 5 ? [1e19, 1e22, 1e3, 1e16, 1e3] : [1e19, 1e22, 1e3, 1e16], rhs: (u, out) => this.rhs(u, out), project: (u) => this.project(u) },
      { newtonTol: 1e-7, maxNewton: 15, stepGrowth: { vars: this.nv === 5 ? [0, 2, 4] : [0, 2], factor: Number(globalThis.process?.env?.LEG_STEP_GROWTH ?? 4) }, admissible: (u, uOld) => this.admissible(u, uOld) },
    );
  }

  /** Move the faces (same count) and recompute centres, widths and areas. Does not remap u. */
  setFaces(sf: ArrayLike<number>): void {
    const n = this.n;
    this.sf.set(sf);
    const A = this.p.area ?? (() => 1);
    for (let i = 0; i < n; i++) { this.sc[i] = 0.5 * (this.sf[i] + this.sf[i + 1]); this.ds[i] = this.sf[i + 1] - this.sf[i]; }
    for (let k = 0; k <= n; k++) this.Af[k] = A(this.sf[k]);
    for (let i = 0; i < n; i++) this.Ac[i] = A(this.sc[i]);
  }

  /** Resolution monitor: gradients of ln T, ln n and ln n0 (scaled by the domain length) plus the
   * radiated power density, so cells gather at radiation fronts, the sheath and the recycling
   * layer. */
  monitor(): Float64Array {
    const N = this.n, u = this.u, L = this.p.length;
    const w = new Float64Array(N);
    const lnT = new Float64Array(N), lnN = new Float64Array(N), lnNn = new Float64Array(N), rad = new Float64Array(N);
    let radMax = 0;
    for (let i = 0; i < N; i++) {
      const n = u[i * this.nv], T = this.T(u, i), nn = u[i * this.nv + 3];
      lnT[i] = Math.log(T); lnN[i] = Math.log(n); lnNn[i] = Math.log(Math.max(nn, 1e8));
      const s = this.sources(n, u[i * this.nv + 1] / n, T, nn, undefined, 0, i);
      rad[i] = s.pZ + s.pH;
      radMax = Math.max(radMax, rad[i]);
    }
    for (let i = 0; i < N; i++) {
      const a = Math.max(0, i - 1), b = Math.min(N - 1, i + 1);
      // Gradients over at least monitorLength: the sheath-entrance layer of a first-order fluid model
      // sits in the last cell whatever its size, so without a floor every regrid halves the cells
      // there (runaway refinement). Radiation fronts are a few cm and up, so 2 cm resolves them.
      const dsC = Math.max(this.sc[b] - this.sc[a], 2 * this.monitorLength);
      const g = (f: Float64Array) => (Math.abs(f[b] - f[a]) / dsC) * L;
      w[i] = 1 + 0.5 * g(lnT) + 0.3 * g(lnN) + 0.05 * g(lnNn) + 30 * (radMax > 0 ? rad[i] / radMax : 0);
    }
    return w;
  }

  /** Rezone the grid toward the current solution's fronts and remap the state conservatively
   * (particles, momentum and energy integrals over the tube are unchanged). Returns the largest
   * face displacement relative to the local cell width. */
  regrid(o: EquidistributeOptions & { minMove?: number } = {}): number {
    const oldF = Float64Array.from(this.sf), oldA = Float64Array.from(this.Ac), oldDs = Float64Array.from(this.ds);
    const newF = equidistribute(oldF, this.monitor(), { smoothing: 2, uniformFraction: 0.2, maxRatio: 1.5, maxRatioPasses: 30, ...o });
    let move = 0;
    for (let k = 1; k < this.n; k++) move = Math.max(move, Math.abs(newF[k] - oldF[k]) / Math.min(oldDs[k - 1], oldDs[k]));
    if (move < (o.minMove ?? 0)) return move;
    void oldA;
    this.remapTo(newF);
    return move;
  }

  /** Move the faces to newF and remap the state conservatively (particles, momentum and energy integrals kept). */
  remapTo(newF: ArrayLike<number>): void {
    const oldF = Float64Array.from(this.sf), oldA = Float64Array.from(this.Ac);
    const A = this.p.area ?? (() => 1);
    const nf = Float64Array.from(newF);
    const newA = Float64Array.from({ length: this.n }, (_, i) => A(0.5 * (nf[i] + nf[i + 1])));
    const u2 = remapConservative(oldF, this.u, this.nv, oldA, nf, newA);
    this.u.set(u2);
    this.setFaces(nf);
    this.project(this.u);
  }

  /** Steady state on an adapted grid: solve, regrid, re-solve until the grid settles. */
  solveAdaptive(o: { cycles?: number; moveTol?: number; dt0?: number; tol?: number; maxSteps?: number; regridEvery?: number; constraint?: Constraint1D; onStep?: (t: number, s: StepStats) => void } = {}) {
    // Converged when the outputs that matter stop changing between regrids: target temperature
    // within 1% and the 5 eV front within max(5 cm, 2% of its distance).
    let r = this.solve({ ...o, regridEvery: o.regridEvery ?? 100 });
    let cycles = 0, move = Infinity;
    let prev = this.diagnostics();
    let settled = false;
    for (; cycles < (o.cycles ?? 6); cycles++) {
      if (!r.converged) break;
      move = this.regrid();
      r = this.solve({ ...o, dt0: o.dt0 ?? 1e-7, regridEvery: o.regridEvery ?? 100 });
      if (!r.converged) break;
      const d = this.diagnostics();
      const dT = Math.abs(d.targetTemp - prev.targetTemp) / prev.targetTemp;
      const dF = Math.abs(d.frontDistance - prev.frontDistance);
      prev = d;
      if (cycles >= 1 && dT < (o.moveTol ?? 0.01) && dF < Math.max(0.05, 0.02 * d.frontDistance)) { settled = true; break; }
    }
    return { ...r, regrids: cycles + 1, lastMove: move, settled };
  }

  /** Temperature (eV) at a distance `h` above the target, linear between cell centres. */
  temperatureAbove(h: number): number {
    return this.temperatureAt(this.u, this.p.length - h);
  }

  /** Temperature (eV) of state u at position s, linear between cell centres. */
  temperatureAt(u: Float64Array, s: number): number {
    const N = this.n, sc = this.sc;
    if (s <= sc[0]) return this.T(u, 0);
    if (s >= sc[N - 1]) return this.T(u, N - 1);
    let i = 0;
    while (sc[i + 1] < s) i++;
    const w = (s - sc[i]) / (sc[i + 1] - sc[i]);
    return (1 - w) * this.T(u, i) + w * this.T(u, i + 1);
  }

  /**
   * Steady state with the detachment front (the `frontTemp`, default 5 eV, point) held at `front`
   * metres above the target, the impurity fraction being the unknown. Near detachment the front
   * moves a long way for a tiny change in c_z, so marching at fixed c_z waits out a slow drift.
   * Here ln c_z is a Newton unknown closed by T(front) = frontTemp inside every implicit step
   * (bordered system), which removes that slow mode and walks steep or bistable branches directly.
   */
  /** The front-position constraint (ln c_z unknown, T(front) = frontTemp), for solveAtFront and
   * steady Newton continuation. */
  /** Height (m) of the first T = Tf crossing above the target in state u, linear between cell
   * centres; negative (T_t - Tf over the target gradient) while the target is hotter than Tf, so it
   * is continuous through onset. */
  frontPosition(u: Float64Array, Tf = 5): number {
    const N = this.n, L = this.p.length, sc = this.sc;
    const Tt = this.T(u, N - 1);
    if (Tt >= Tf) {
      const g = (this.T(u, N - 2) - Tt) / (sc[N - 1] - sc[N - 2]);
      // Extrapolated below the last cell centre (height L - sc[N-1]): at T_t = Tf this meets the
      // interpolated crossing used once T_t < Tf (was "- (L - sc[N-1])": a one-cell jump at onset
      // that stalled front continuation of tubes sitting at onset).
      return L - sc[N - 1] - (Tt - Tf) / Math.max(Math.abs(g), 1e-6);
    }
    for (let i = N - 2; i >= 0; i--) {
      const Ti = this.T(u, i);
      if (Ti >= Tf) {
        const Tn = this.T(u, i + 1), w = (Tf - Tn) / (Ti - Tn);
        return L - (sc[i + 1] + w * (sc[i] - sc[i + 1]));
      }
    }
    return L;
  }

  /** The quantity a front constraint solves for: the impurity fraction (default) or the upstream
   * density (density-ramp detachment, as in fuelling experiments). */
  controlValue(control: "impurity" | "density" = "impurity"): number {
    return control === "density" ? this.p.nUpstream : this.p.impurity!.fraction;
  }

  frontConstraint(front: number, o: { frontTemp?: number; tau?: number; maxStepChange?: number; measure?: "temperature" | "position"; control?: "impurity" | "density" } = {}): Constraint1D {
    const imp = this.p.impurity;
    const dens = o.control === "density";
    if (!dens && !imp) throw new Error("frontConstraint needs an impurity (or control: density)");
    const Tf = o.frontTemp ?? 5, s = this.p.length - front;
    const P = this.p as { nUpstream: number };
    // "position": residual = front height - target (m); well-conditioned however sharp the front
    // (T(s*) at a fixed point jumps across a sharp front, which defeats Newton).
    const scale = Math.max(0.05, 0.05 * front);
    return {
      get: () => Math.log(dens ? P.nUpstream : imp!.fraction),
      set: (l) => { if (dens) P.nUpstream = Math.exp(l); else imp!.fraction = Math.exp(l); },
      residual: o.measure === "position"
        ? (u) => (this.frontPosition(u, Tf) - front) / scale
        : (u) => Math.log(Math.max(this.temperatureAt(u, s), 1e-3) / Tf),
      maxStep: 0.3,
      tau: o.tau ?? 0.02,
      maxStepChange: o.maxStepChange ?? 0.02,
    };
  }

  /**
   * Steady Newton on the bordered system (no pseudo-time: dt -> infinity), from the current state,
   * with the front held at `front`. For continuation from a nearby converged state; returns false
   * (state restored) if Newton does not converge.
   */
  newtonAtFront(front: number, o: { frontTemp?: number; maxStepChange?: number; tries?: number; control?: "impurity" | "density" } = {}): boolean {
    const con = this.frontConstraint(front, { frontTemp: o.frontTemp, tau: 1e-30, maxStepChange: o.maxStepChange ?? 0.5, measure: "position", control: o.control });
    const u0 = Float64Array.from(this.u), cz0 = con.get();
    for (let k = 0; k < (o.tries ?? 3); k++) {
      const st = this.solver.step(this.u, 1e30, con);
      if (!st.converged) break;
      if (this.solver.steadiness(this.u, 1e-3) < 1e-6) return true;
    }
    this.u.set(u0);
    con.set(cz0);
    return false;
  }

  solveAtFront(front: number, o: { tol?: number; cycles?: number; dt0?: number; maxSteps?: number; frontTemp?: number; tau?: number; maxStepChange?: number; control?: "impurity" | "density"; measure?: "temperature" | "position"; onStep?: (t: number, s: StepStats) => void } = {}) {
    const imp = this.p.impurity;
    if (o.control !== "density") {
      if (!imp) throw new Error("solveAtFront needs an impurity to control");
      imp.fraction = Math.max(imp.fraction, 1e-5);
    }
    const Tf = o.frontTemp ?? 5;
    const constraint = this.frontConstraint(front, { frontTemp: Tf, tau: o.tau ?? 0.02, maxStepChange: o.maxStepChange ?? 0.02, control: o.control, measure: o.measure });
    // The front is pinned, so no in-march regridding (it exists to follow moving fronts, and each
    // regrid shifts the interpolated T(front) discontinuously); regrid only between converged cycles.
    const r = this.solveAdaptive({ dt0: o.dt0, tol: o.tol, cycles: o.cycles ?? 4, maxSteps: o.maxSteps ?? 15000, regridEvery: 0, onStep: o.onStep, constraint });
    const frontError = Math.log(this.temperatureAbove(front) / Tf);
    // T(front) = Tf can also be met on a second, shallow crossing above the real front (a cold
    // plateau upstream of a T bump): the constraint is then satisfied but the front is elsewhere.
    // Require the first crossing from the target (frontPosition) to be at `front` as well.
    const positionError = this.frontPosition(this.u, Tf) - front;
    const posOk = Math.abs(positionError) < 0.01 + 0.02 * Math.abs(front);
    const tempOk = o.measure === "position" || Math.abs(frontError) < 1e-3;
    return { ...r, cz: this.controlValue(o.control), frontError, positionError, converged: r.converged && tempOk && posOk };
  }

  /** Conduction-limited start: T from the two-point profile, n from constant pressure. */
  initialise(Ttarget = 20): void {
    const { length: L, qUpstream: q, nUpstream: nu } = this.p;
    const kap = KAPPA_E0 / this.p.kappaZ;
    const Tu = (Ttarget ** 3.5 + (3.5 * q * L) / kap) ** (2 / 7);
    for (let i = 0; i < this.n; i++) {
      const T = (Ttarget ** 3.5 + (3.5 * q * (L - this.sc[i])) / kap) ** (2 / 7);
      const ni = (nu * Tu) / T;
      this.u[i * this.nv] = ni;
      this.u[i * this.nv + 1] = 0;
      this.u[i * this.nv + 2] = (this.nv === 5 ? 1.5 : 3) * ni * T * E_CHARGE;
      this.u[i * this.nv + 3] = 1e14;
      if (this.nv === 5) this.u[i * 5 + 4] = 1.5 * ni * T * E_CHARGE;
    }
  }

  /** Apply the state floors (density, temperature, neutrals) to the current state. */
  projectState(): void {
    this.project(this.u);
  }

  /** State floors (density, temperature, neutrals) applied to u in place. */
  project(u: Float64Array): void {
    for (let i = 0; i < this.n; i++) {
      u[i * this.nv] = Math.max(u[i * this.nv], 1e15);
      const c = this.nv === 5 ? 1.5 : 3;
      u[i * this.nv + 2] = Math.max(u[i * this.nv + 2], c * u[i * this.nv] * 0.05 * E_CHARGE); // T >= 0.05 eV
      u[i * this.nv + 3] = Math.max(u[i * this.nv + 3], 1e8);
      if (this.nv === 5) u[i * 5 + 4] = Math.max(u[i * 5 + 4], 1.5 * u[i * 5] * 0.05 * E_CHARGE);
    }
  }

  /** Physical bounds a march step must keep (Implicit1D `admissible`): no cell hotter than twice the
   * conduction-limited upstream temperature (3.5 q L / kappa)^(2/7) -- the hottest any tube carrying
   * q_u can be (ions: with kappa_i) -- and no flow faster than Mach 10 (starts relax through ~Mach 3.5). Without them a drained tube (exchange mode, ARC
   * 0.3 mm at 1.2% Ar) relaxation-oscillated between a sane state and 1e5 eV / Mach 10 backflow at
   * the upstream stagnation point, every pseudo-step Newton-converged and under the growth factor.
   * With uOld (the last accepted state) a cell above the cap is still admissible if it rises < 1% per step and stays
   * below 4x the cap (a runaway jumps far past both); the
   * cap is a steady-state bound on the power the tube receives NOW, and a tube started hot (or whose heat
   * was cut, e.g. upstream q moved to core sources in Sol2D) must be allowed to cool through it (SPARC
   * 2026-11-18: every step of a cooling tube was rejected and dt collapsed to 1e-15). */
  admissible(u: Float64Array, uOld?: Float64Array): boolean {
    const kap = KAPPA_E0 / this.p.kappaZ;
    // Power entering per unit upstream area: q_u plus any positive external volumetric heating
    // (Hermes-style benchmarks deposit almost everything that way and set q_u ~ 0).
    let qIn = Math.abs(this.p.qUpstream);
    const ext = this.p.external;
    if (ext?.energy || ext?.energySpecies) {
      const nv0 = this.nv;
      for (let i = 0; i < this.n; i++) {
        const n = u[i * nv0], T = this.T(u, i), Ti = nv0 === 5 ? this.Ti(u, i) : T;
        const [he, hi] = this.extHeat(this.sc[i], n, T, Ti);
        qIn += Math.max(0, he + hi) * (this.Ac[i] * this.ds[i]) / this.Af[0];
      }
    }
    const ql = 3.5 * qIn * this.p.length;
    const Tcap = 2 * (ql / kap) ** (2 / 7) + 50, TcapI = 2 * (ql / this.p.kappaI0) ** (2 / 7) + 50;
    const nv = this.nv;
    for (let i = 0; i < this.n; i++) {
      const n = u[i * nv], Te = this.T(u, i), Ti = nv === 5 ? this.Ti(u, i) : Te;
      const dbg = globalThis.process?.env?.DBG_NEWTON;
      const cooling = (T: number, f: (v: Float64Array, i: number) => number, cap: number) => uOld !== undefined && Number.isFinite(T) && T <= 4 * cap && T <= 1.01 * f(uOld, i);
      if ((!(Te <= Tcap) && !cooling(Te, (v, j) => this.T(v, j), Tcap)) || (!(Ti <= TcapI) && !cooling(Ti, (v, j) => (nv === 5 ? this.Ti(v, j) : this.T(v, j)), TcapI))) { if (dbg) console.log(`inadmissible: cell ${i} Te ${Te.toExponential(3)} Ti ${Ti.toExponential(3)} caps ${Tcap.toFixed(0)}/${TcapI.toFixed(0)} qIn ${qIn.toExponential(2)} L ${this.p.length.toFixed(1)}`); return false; }
      const cs = Math.sqrt(((Te + Ti) * E_CHARGE) / this.mi);
      if (!(Math.abs(u[i * nv + 1] / n) <= 10 * cs + 1e3)) { if (dbg) console.log(`inadmissible: cell ${i} Mach ${(u[i * nv + 1] / n / cs).toFixed(2)} n ${n.toExponential(2)} Te ${Te.toFixed(2)} Ti ${Ti.toFixed(2)}`); return false; }
    }
    return true;
  }

  /** Electron and ion sheath heat transmission at the target for T_e, T_i (eV). */
  /** External heating [electrons, ions] (W/m^3) at s for the local state (external.energy split by
   * ionHeatFraction, plus external.energySpecies). Single-T legs use the sum. */
  extHeat(s: number, n: number, Te: number, Ti: number): [number, number] {
    const ext = this.p.external;
    let e = 0, i = 0;
    if (ext?.energy) { const q = ext.energy(s, n, 0.5 * (Te + Ti)); const fi = this.nv === 5 ? this.p.ionHeatFraction : 0; e += (1 - fi) * q; i += fi * q; }
    if (ext?.energySpecies) { const [a, b] = ext.energySpecies(s, n, Te, Ti); e += a; i += b; }
    return [e, i];
  }

  sheathGammas(Te: number, Ti: number): [number, number] {
    if (this.p.sheathModel !== "kinetic") return [this.p.sheathGamma - this.p.sheathGammaIon, this.p.sheathGammaIon];
    const r = Ti / Math.max(Te, 1e-6);
    const ephi = 0.5 * Math.log(this.mi / (2 * Math.PI * 9.1093837e-31) / (1 + r));
    return [2 + ephi, 2.5];
  }

  /** Electron temperature (eV) of cell i (the single T when T_i = T_e). */
  private T(u: Float64Array, i: number): number {
    return this.nv === 5 ? u[i * 5 + 2] / (1.5 * u[i * 5] * E_CHARGE) : u[i * 4 + 2] / (3 * u[i * 4] * E_CHARGE);
  }

  /** Ion temperature (eV) of cell i. */
  private Ti(u: Float64Array, i: number): number {
    return this.nv === 5 ? u[i * 5 + 4] / (1.5 * u[i * 5] * E_CHARGE) : this.T(u, i);
  }

  /** Volumetric source terms at cell i (for rhs and diagnostics). */
  /** Volumetric source terms at one state (public for tests). */
  /** Per-cell memo of the rate-table values, keyed on the exact inputs (T_e, n, T_i): the coloured finite-difference
   * Jacobian re-evaluates every cell ~45 times per build while most cells' inputs are unchanged, so the lookups
   * (2 logs, a bicubic patch and an exp each) dominated the rhs. Exact-key hits return the same doubles: bit-identical. */
  private rateMemo?: { key: Float64Array; val: Float64Array; H: unknown; Z: unknown };
  private static readonly RK = 3;
  private static readonly RV = 7; // iz, rec, cx(T_i), line, recRad, cooling, cx(T_e)
  /** Rate values for cell (or uncached for cell < 0): [iz, rec, cx(T_i), line, recRad, cooling] at T_e, n, T_i (clamped). */
  private rates(cell: number, Te: number, n: number, Ti: number): Float64Array {
    const H = this.p.hydrogen, Z = this.p.impurity?.cooling, RK = Leg1D.RK, RV = Leg1D.RV;
    let m = this.rateMemo;
    if (!m || m.H !== H || m.Z !== Z || m.key.length !== this.n * RK) m = this.rateMemo = { key: new Float64Array(this.n * RK).fill(NaN), val: new Float64Array(this.n * RV), H, Z };
    const c = cell >= 0 && cell < this.n ? cell : -1;
    const kb = c * RK, vb = c * RV;
    if (c >= 0 && m.key[kb] === Te && m.key[kb + 1] === n && m.key[kb + 2] === Ti) return m.val.subarray(vb, vb + RV);
    const out = c >= 0 ? m.val.subarray(vb, vb + RV) : new Float64Array(RV);
    out[0] = H.ionisation.at(Te, n);
    out[1] = H.recombination.at(Te, n);
    out[2] = H.chargeExchange.at(Ti, n);
    out[3] = H.lineRadiation.at(Te, n);
    out[4] = H.recombinationRadiation.at(Te, n);
    out[5] = Z ? Z.at(Te, n) : 0;
    out[6] = NaN; // cx at T_e (the 2-T neutral diffusion coefficient): filled on demand
    if (c >= 0) { m.key[kb] = Te; m.key[kb + 1] = n; m.key[kb + 2] = Ti; }
    return out;
  }
  /** Charge exchange at T_e for cell (memoised beside rates(); the 2-T rhs's neutral diffusion uses it). */
  private cxAtTe(cell: number, Te: number, n: number, Ti: number): number {
    const r = this.rates(cell, Te, n, Ti);
    if (Number.isNaN(r[6])) r[6] = Ti === Te ? r[2] : this.p.hydrogen.chargeExchange.at(Te, n);
    return r[6];
  }

  /** Collisional neutral diffusivity of cell (T_e, T_i in eV, clamped at 0.05): (e T_n / m) / (n (<sv>_cx(T_e) + <sv>_iz) + 1e2),
   * memoised with the cell's rates (Leg1D's own neutral equation and Sol2D's cross-field neutral exchange). */
  neutralDiffusivity(cell: number, n: number, Te: number, Ti: number): number {
    return ((this.p.atomEnergyTemp ?? this.p.neutralTemp) * E_CHARGE) / this.mi / (n * (this.cxAtTe(cell, Te, n, Ti) + this.rates(cell, Te, n, Ti)[0]) + 1e2);
  }

  sources(n: number, v: number, T: number, nn: number, TiIn?: number, nm = 0, cell = -1) {
    const Te = Math.max(T, 0.05);
    const R = this.rates(cell, Te, n, Math.max(TiIn ?? Te, 0.05));
    const sIz = n * nn * R[0];
    const sRec = n * n * R[1];
    // Charge exchange is a function of the ion temperature (ADAS ccd / AMJUEL 3.1.8; = T_e in single-T).
    const rCx = n * nn * R[2];
    const eIz = this.p.ionisationEnergy * E_CHARGE;
    // Recombination: radiated power minus the 13.6 eV potential energy returned to the electrons. Not
    // clamped at 0: below ~1 eV at >= 1e20 three-body recombination is a net electron HEAT source (AMJUEL
    // H.10 2.1.8 note; Hermes-3 does not clamp). The old max(0, ...) removed it (audit 2026-11-15).
    const pH = n * nn * R[3] + n * n * R[4] - eIz * sRec;
    const pZ = this.p.impurity ? this.p.impurity.fraction * n * n * R[5] : 0;
    // Neutrals have no energy equation here, so they must not act as a heat reservoir: they exchange
    // energy at T_n,eff = min(T_n, T). Above T_n this is the usual CX/ionisation cooling; below it
    // (detached, cold plasma) a fixed 3 eV neutral bath would otherwise heat the plasma without
    // limit (it supplied up to ~2x the upstream power in deep detachment before this cap).
    // Electrons take radiation, the ionisation cost and their thermal share of recombination; ions
    // take charge exchange and the ionised neutral's energy (T_n,eff = min(T_n, T_i)) and their
    // share of recombination. With T_i = T_e the sum is the single-temperature source.
    const Ti = Math.max(TiIn ?? Te, 0.05);
    const kin = cell >= 0 ? this.p.neutralPin : undefined, kT = kin?.temp, kV = kin?.vpar;
    const Tn = kT ? kT[cell] : Math.min(this.p.atomEnergyTemp ?? this.p.neutralTemp!, Ti), vn = kV ? kV[cell] : 0;
    let eEnergy = -pZ - pH - eIz * sIz - 1.5 * Te * E_CHARGE * sRec;
    const cxE = this.p.cxLoss?.energy ?? 1, cxM = this.p.cxLoss?.momentum ?? 1;
    let iEnergy = 1.5 * Tn * E_CHARGE * sIz - cxE * 1.5 * (Ti - Tn) * E_CHARGE * rCx - 1.5 * Ti * E_CHARGE * sRec;
    // Molecules: ions born from them arrive at T_n,eff like ionised atoms; MAR removes pairs with
    // their thermal energy and momentum; electrons pay the dissociation/ionisation costs.
    let sMol = 0, sMar = 0, pMol = 0, eMolBorn = 0, sMolAtoms = 0;
    if (nm > 0 && this.p.molecules) {
      nm *= this.p.molecules.scale ?? 1;
      const m = this.p.molecules.rates.at(Te, n);
      sMar = n * nm * m.mar;
      sMol = n * nm * m.ions;
      pMol = n * nm * m.eLoss;
      sMolAtoms = n * nm * m.atoms;
      eMolBorn = 1.5 * Tn * E_CHARGE * (sMol + sMar);
      eEnergy -= pMol + 1.5 * Te * E_CHARGE * sMar;
      iEnergy += eMolBorn - 1.5 * Ti * E_CHARGE * sMar;
    }
    // With atoms that move (neutralPin.vpar, kinetic): 1/2 m v (v - 2 v_n) per CX / ionisation, the ions' internal
    // energy share of what the atoms' total-energy exchange takes from the flow (= 1/2 m v^2 at v_n = 0).
    const friction = this.p.frictionalHeating ? 0.5 * this.mi * v * ((v - 2 * vn) * (cxM * rCx + sIz) + v * sMol) : 0;
    iEnergy += friction;
    return { sIz, sRec, rCx, pH, pZ, sMol, sMar, pMol, sMolAtoms, friction, energy: eEnergy + iEnergy, eEnergy, iEnergy, neutralEnergy: 1.5 * Tn * E_CHARGE * sIz + eMolBorn, momentum: -v * (sRec + cxM * rCx + sMar) + vn * (sIz + cxM * rCx) };
  }

  rhs(u: Float64Array, out: Float64Array): void {
    if (this.nv === 5) return this.rhs2T(u, out);
    const N = this.n, mi = this.mi, { Af, Ac, ds, sc } = this;
    const kap = KAPPA_E0 / this.p.kappaZ;
    const Tn = this.p.atomEnergyTemp ?? this.p.neutralTemp; // parallel diffusivity; the side escape keeps neutralTemp
    out.fill(0);
    // Face fluxes, face k between cells k-1 and k.
    const Fn = new Float64Array(N + 1), Fm = new Float64Array(N + 1), Fe = new Float64Array(N + 1), Fnn = new Float64Array(N + 1);
    const pf = new Float64Array(N + 1);
    const cell = (i: number) => {
      const n = u[i * this.nv], G = u[i * this.nv + 1], E = u[i * this.nv + 2];
      const T = E / (3 * n * E_CHARGE), v = G / n, p = 2 * n * T * E_CHARGE;
      return { n, G, E, T, v, p, cs: Math.sqrt((2 * T * E_CHARGE) / mi) };
    };
    const cells = Array.from({ length: N }, (_, i) => cell(i));
    // Upstream face: no particle/momentum flux, imposed heat flux.
    Fe[0] = this.p.qUpstream;
    pf[0] = cells[0].p;
    for (let k = 1; k < N; k++) {
      const L = cells[k - 1], R = cells[k];
      const a = Math.max(Math.abs(L.v) + L.cs, Math.abs(R.v) + R.cs);
      Fn[k] = 0.5 * (L.G + R.G) - 0.5 * a * (R.n - L.n);
      Fm[k] = 0.5 * (L.G * L.v + R.G * R.v) - 0.5 * a * (R.G - L.G);
      const dsc = sc[k] - sc[k - 1];
      const cond = limitedFlux((-kap * (R.T ** 3.5 - L.T ** 3.5)) / (3.5 * dsc), 0.5 * (L.n + R.n), 0.5 * (L.T + R.T), M_E, this.p.fluxLimiter?.electron);
      Fe[k] = 0.5 * (2.5 * L.p * L.v + 2.5 * R.p * R.v) - 0.5 * a * (R.E - L.E) + cond;
      pf[k] = 0.5 * (L.p + R.p);
      // Neutral diffusion: D = (e T_n / m) / nu, nu = n (<sv>_cx + <sv>_iz).
      const D = (c: typeof L, i: number) => {
        const H = this.p.hydrogen, Te = Math.max(c.T, 0.05);
        const nu = c.n * (H.chargeExchange.at(Te, c.n) + H.ionisation.at(Te, c.n)) + 1e2;
        void i;
        return (Tn * E_CHARGE) / mi / nu;
      };
      const Dk = 0.5 * (D(L, k - 1) + D(R, k)) * (this.p.neutralDiffusionFactor ? this.p.neutralDiffusionFactor(0.5 * (sc[k - 1] + sc[k])) : 1);
      Fnn[k] = (-Dk * (u[k * this.nv + 3] - u[(k - 1) * this.nv + 3])) / dsc;
    }
    // Target face: Bohm sheath through a ghost cell (n, T copied, v_g = 2 v_b - v), so the face's
    // Rusanov dissipation pulls the last cell's velocity to the Bohm speed v_b = max(v, c_s) --
    // without it a cell-centred velocity is not tied to the sheath and reverses near the target.
    const t = cells[N - 1];
    if (this.sheathFlux === "consistent" && N > 1) {
      const m = cells[N - 2];
      const ns = sheathFace(m.n, t.n), Ts = sheathFace(m.T, t.T), vs = Math.max(t.v, t.cs * Math.sqrt(Ts / t.T));
      Fn[N] = ns * vs;
      Fm[N] = ns * vs * vs;
      Fe[N] = this.p.sheathGamma * ns * Ts * E_CHARGE * vs;
      pf[N] = (t.p * ns * Ts) / (t.n * t.T);
    } else {
    const vt = Math.max(t.v, t.cs);
    const vg = 2 * vt - t.v;
    const at = Math.max(Math.abs(t.v), Math.abs(vg)) + t.cs;
    Fn[N] = t.n * vt;
    Fm[N] = 0.5 * (t.G * t.v + t.n * vg * vg) - 0.5 * at * (t.n * vg - t.G);
    Fe[N] = this.p.sheathGamma * t.n * t.T * E_CHARGE * vt;
    pf[N] = t.p;
    }
    Fnn[N] = 0;
    for (let i = 0; i < N; i++) {
      const c = cells[i];
      const div = (F: Float64Array) => (Af[i + 1] * F[i + 1] - Af[i] * F[i]) / (Ac[i] * ds[i]);
      const s = this.sources(c.n, c.v, c.T, u[i * this.nv + 3], undefined, this.p.molecules?.density[i] ?? 0, i);
      out[i * this.nv] = -div(Fn) + s.sIz - s.sRec + s.sMol;
      out[i * this.nv + 1] = -div(Fm) - (pf[i + 1] - pf[i]) / (mi * ds[i]) + s.momentum;
      out[i * this.nv + 2] = -div(Fe) + c.v * (pf[i + 1] - pf[i]) / ds[i] + s.energy;
      out[i * this.nv + 3] = -div(Fnn) - s.sIz + s.sRec + s.sMolAtoms;
    }
    const ext = this.p.external;
    if (ext) {
      for (let i = 0; i < N; i++) {
        const c = cells[i];
        if (ext.particles) out[i * this.nv] += ext.particles(sc[i], c.n, c.T);
        if (ext.energy || ext.energySpecies) { const [he, hi] = this.extHeat(sc[i], c.n, c.T, c.T); out[i * this.nv + 2] += he + hi; }
        // d(nv)/dt: particles crossing in or out carry parallel momentum (per ion mass).
        if (ext.momentum) out[i * this.nv + 1] += ext.momentum(sc[i], c.n, c.T, c.v);
        if (ext.neutrals) out[i * this.nv + 3] += ext.neutrals(sc[i]);
      }
    }
    if (this.p.neutralEscape) {
      const vn = Math.sqrt((this.p.neutralTemp! * E_CHARGE) / mi);
      const bgv = this.p.neutralEscape.background ?? 0, bg = (i: number) => (typeof bgv === "number" ? bgv : bgv[i]);
      for (let i = 0; i < N; i++) out[i * this.nv + 3] -= (vn / this.p.neutralEscape.width(sc[i])) * (u[i * this.nv + 3] - bg(i));
    }
    // Recycling: R * target ion flux returns as neutrals in the last cell.
    out[(N - 1) * this.nv + 3] += (this.p.recycling * Af[N] * Fn[N]) / (Ac[N - 1] * ds[N - 1]);
    this.applyNeutralPin(u, out);
    // Upstream density held at n_up. (A one-sided, fuelling-only pin was tried: it did not prevent
    // transient blow-ups, and its kink sits exactly on the steady state, so Newton chatters.)
    this.applyUpstreamPin(u, out, [2]);
  }

  /** Two-temperature right-hand side: [n, n v, E_e, n0, E_i], E_s = 3/2 n T_s. */
  private rhs2T(u: Float64Array, out: Float64Array): void {
    const N = this.n, mi = this.mi, { Af, Ac, ds, sc } = this, P = this.p;
    const ke = KAPPA_E0 / P.kappaZ, ki = P.kappaI0;
    const fi = P.ionHeatFraction;
    out.fill(0);
    const Fn = new Float64Array(N + 1), Fm = new Float64Array(N + 1), Fee = new Float64Array(N + 1), Fei = new Float64Array(N + 1), Fnn = new Float64Array(N + 1);
    const pef = new Float64Array(N + 1), pif = new Float64Array(N + 1);
    const cells = Array.from({ length: N }, (_, i) => {
      const n = u[i * 5], G = u[i * 5 + 1], Ee = u[i * 5 + 2], Ei = u[i * 5 + 4];
      const Te = Ee / (1.5 * n * E_CHARGE), Ti = Ei / (1.5 * n * E_CHARGE), v = G / n;
      const pe = n * Te * E_CHARGE, pi = n * Ti * E_CHARGE;
      return { n, G, Ee, Ei, Te, Ti, v, pe, pi, cs: Math.sqrt(((Te + Ti) * E_CHARGE) / mi) };
    });
    // Neutral diffusion coefficient per cell, D = (e T_n / m) / (n (<sv>_cx(T_e) + <sv>_iz) + 1e2), once per cell.
    const pinned = !!P.neutralPin, Dn = new Float64Array(pinned ? 0 : N);
    if (!pinned) for (let i = 0; i < N; i++) {
      const c = cells[i];
      Dn[i] = this.neutralDiffusivity(i, c.n, Math.max(c.Te, 0.05), Math.max(c.Ti, 0.05));
    }
    Fee[0] = (1 - fi) * P.qUpstream;
    Fei[0] = fi * P.qUpstream;
    pef[0] = cells[0].pe;
    pif[0] = cells[0].pi;
    for (let k = 1; k < N; k++) {
      const L = cells[k - 1], R = cells[k];
      const a = Math.max(Math.abs(L.v) + L.cs, Math.abs(R.v) + R.cs);
      const dsc = sc[k] - sc[k - 1];
      Fn[k] = 0.5 * (L.G + R.G) - 0.5 * a * (R.n - L.n);
      Fm[k] = 0.5 * (L.G * L.v + R.G * R.v) - 0.5 * a * (R.G - L.G);
      const nf = 0.5 * (L.n + R.n), FL = P.fluxLimiter;
      Fee[k] = 0.5 * (2.5 * L.pe * L.v + 2.5 * R.pe * R.v) - 0.5 * a * (R.Ee - L.Ee) + limitedFlux((-ke * (R.Te ** 3.5 - L.Te ** 3.5)) / (3.5 * dsc), nf, 0.5 * (L.Te + R.Te), M_E, FL?.electron);
      Fei[k] = 0.5 * (2.5 * L.pi * L.v + 2.5 * R.pi * R.v) - 0.5 * a * (R.Ei - L.Ei) + limitedFlux((-ki * (R.Ti ** 3.5 - L.Ti ** 3.5)) / (3.5 * dsc), nf, 0.5 * (L.Ti + R.Ti), mi, FL?.ion);
      pef[k] = 0.5 * (L.pe + R.pe);
      pif[k] = 0.5 * (L.pi + R.pi);
      if (pinned) continue; // the neutral equation is replaced by the pin: Fnn unused
      const Dk = 0.5 * (Dn[k - 1] + Dn[k]) * (P.neutralDiffusionFactor ? P.neutralDiffusionFactor(0.5 * (sc[k - 1] + sc[k])) : 1);
      Fnn[k] = (-Dk * (u[k * 5 + 3] - u[(k - 1) * 5 + 3])) / dsc;
    }
    // Bohm sheath through the same ghost-cell construction as the single-T model.
    const t = cells[N - 1];
    if (this.sheathFlux === "consistent" && N > 1) {
      const m = cells[N - 2];
      const ns = sheathFace(m.n, t.n), Tes = sheathFace(m.Te, t.Te), Tis = sheathFace(m.Ti, t.Ti);
      const vs = Math.max(t.v, t.cs * Math.sqrt((Tes + Tis) / (t.Te + t.Ti)));
      Fn[N] = ns * vs;
      Fm[N] = ns * vs * vs;
      const [ge, gi] = this.sheathGammas(Tes, Tis);
      Fee[N] = ge * ns * Tes * E_CHARGE * vs;
      Fei[N] = gi * ns * Tis * E_CHARGE * vs;
      pef[N] = (t.pe * ns * Tes) / (t.n * t.Te);
      pif[N] = (t.pi * ns * Tis) / (t.n * t.Ti);
    } else {
    const vt = Math.max(t.v, t.cs), vg = 2 * vt - t.v;
    const at = Math.max(Math.abs(t.v), Math.abs(vg)) + t.cs;
    Fn[N] = t.n * vt;
    Fm[N] = 0.5 * (t.G * t.v + t.n * vg * vg) - 0.5 * at * (t.n * vg - t.G);
    const [ge, gi] = this.sheathGammas(t.Te, t.Ti);
    Fee[N] = ge * t.n * t.Te * E_CHARGE * vt;
    Fei[N] = gi * t.n * t.Ti * E_CHARGE * vt;
    pef[N] = t.pe;
    pif[N] = t.pi;
    }
    const meOverMi = 9.1093837e-31 / mi;
    // Flux divergence of face array F at cell i (one closure per call: a closure per cell cost ~10% under tsx's keepNames).
    const div = (F: Float64Array, i: number) => (Af[i + 1] * F[i + 1] - Af[i] * F[i]) / (Ac[i] * ds[i]);
    for (let i = 0; i < N; i++) {
      const c = cells[i];
      const s = this.sources(c.n, c.v, c.Te, u[i * 5 + 3], c.Ti, P.molecules?.density[i] ?? 0, i);
      // Collisional equipartition: Q = 3 (m_e/m_i) n nu_e (T_e - T_i), nu_e = 2.91e-12 n lnL T_e^-1.5.
      const nuE = (2.91e-12 * c.n * P.coulombLog) / Math.max(c.Te, 0.05) ** 1.5;
      const Q = 3 * meOverMi * c.n * nuE * (c.Te - c.Ti) * E_CHARGE;
      out[i * 5] = -div(Fn, i) + s.sIz - s.sRec + s.sMol;
      out[i * 5 + 1] = -div(Fm, i) - (pef[i + 1] + pif[i + 1] - pef[i] - pif[i]) / (mi * ds[i]) + s.momentum;
      out[i * 5 + 2] = -div(Fee, i) + (c.v * (pef[i + 1] - pef[i])) / ds[i] + s.eEnergy - Q;
      out[i * 5 + 4] = -div(Fei, i) + (c.v * (pif[i + 1] - pif[i])) / ds[i] + s.iEnergy + Q;
      out[i * 5 + 3] = -div(Fnn, i) - s.sIz + s.sRec + s.sMolAtoms;
    }
    const ext = P.external;
    if (ext) {
      for (let i = 0; i < N; i++) {
        const c = cells[i], Tm = 0.5 * (c.Te + c.Ti);
        if (ext.particles) out[i * 5] += ext.particles(sc[i], c.n, Tm);
        if (ext.energy || ext.energySpecies) { const [he, hi] = this.extHeat(sc[i], c.n, c.Te, c.Ti); out[i * 5 + 2] += he; out[i * 5 + 4] += hi; }
        if (ext.momentum) out[i * 5 + 1] += ext.momentum(sc[i], c.n, Tm, c.v);
        if (ext.neutrals) out[i * 5 + 3] += ext.neutrals(sc[i]);
      }
    }
    if (P.neutralEscape) {
      const vn = Math.sqrt((P.neutralTemp * E_CHARGE) / mi);
      const bgv = P.neutralEscape.background ?? 0, bg = (i: number) => (typeof bgv === "number" ? bgv : bgv[i]);
      for (let i = 0; i < N; i++) out[i * 5 + 3] -= (vn / P.neutralEscape.width(sc[i])) * (u[i * 5 + 3] - bg(i));
    }
    out[(N - 1) * 5 + 3] += (P.recycling * Af[N] * Fn[N]) / (Ac[N - 1] * ds[N - 1]);
    this.applyNeutralPin(u, out);
    this.applyUpstreamPin(u, out, [2, 4]);
  }

  /** Near-target resolution of the sheath: the target heat flux evaluated from the last cell's state ("ghost") and
   * from the face-extrapolated sheath-entrance state ("consistent"), whichever form the solver uses. Their ratio
   * measures how much the answer depends on the last cell: ~1 when the cell resolves the near-target gradients. */
  sheathHeatFluxForms(): { cell: number; face: number } {
    const N = this.n, P = this.profile(), mi = this.mi;
    const q = (n: number, Te: number, Ti: number, v: number) => {
      const vs = Math.max(v, Math.sqrt(((Te + Ti) * E_CHARGE) / mi));
      if (this.nv !== 5) return this.p.sheathGamma * n * Te * E_CHARGE * vs;
      const [ge, gi] = this.sheathGammas(Te, Ti);
      return (ge * Te + gi * Ti) * n * E_CHARGE * vs;
    };
    const cell = q(P.n[N - 1], P.T[N - 1], P.Ti[N - 1], P.v[N - 1]);
    if (N < 2) return { cell, face: cell };
    return { cell, face: q(sheathFace(P.n[N - 2], P.n[N - 1]), sheathFace(P.T[N - 2], P.T[N - 1]), sheathFace(P.Ti[N - 2], P.Ti[N - 1]), P.v[N - 1]) };
  }

  /** Momentum books (see LegDiagnostics.momentum) for profile P, with the sheath-entrance static pressure pS and
   * momentum flux mi * Fm (Pa) the diagnostics computed for the target. */
  private momentumBooks(P: LegProfile, pS: number, mFm: number): LegDiagnostics["momentum"] {
    const N = this.n, mi = this.mi, { Af, Ac, ds, sc } = this, ext = this.p.external;
    // Face pressures as the solver uses them (cell average between cells, sheath entrance at the target), acting on
    // the area change across each face (cell k-1 -> cell k; the last cell -> the target face).
    let mirror = 0, friction = 0, external = 0;
    for (let k = 1; k < N; k++) mirror += 0.5 * (P.p[k - 1] + P.p[k]) * (Ac[k] - Ac[k - 1]);
    mirror += pS * (Af[N] - Ac[N - 1]);
    for (let i = 0; i < N; i++) {
      const s = this.sources(P.n[i], P.v[i], P.T[i], P.nn[i], this.nv === 5 ? P.Ti[i] : undefined, this.p.molecules?.density[i] ?? 0, i);
      friction += mi * s.momentum * Ac[i] * ds[i];
      if (ext?.momentum) external += mi * ext.momentum(sc[i], P.n[i], this.nv === 5 ? 0.5 * (P.T[i] + P.Ti[i]) : P.T[i], P.v[i]) * Ac[i] * ds[i];
    }
    // A two-sided upstream pin that removes plasma takes its momentum too (lastPin: set by the rhs call diagnostics made).
    const pin = this.p.upstreamPin !== "fuel-only" && this.lastPin.S < 0 ? mi * this.lastPin.S * P.v[0] * Ac[0] * ds[0] : 0;
    const upstream = P.p[0] * Ac[0], target = (pS + mFm) * Af[N];
    return { upstream: upstream / Af[0], target: target / Af[0], mirror: mirror / Af[0], friction: friction / Af[0], external: external / Af[0], pin: pin / Af[0], residual: (upstream - target + mirror + friction + external + pin) / Af[0] };
  }

  /** Particle source the upstream density pin implies in cell 0 (s^-1 m^-3): the pin replaces the
   * cell's density equation, so the source is (pin rate) - (what the physics alone would give). */
  private upstreamPinSource(u: Float64Array, physics0: number): number {
    return this.pinRate * (this.p.nUpstream - u[0]) - physics0;
  }

  /** Hold n_up in cell 0. Where the pin REMOVES plasma it takes the removed particles' momentum and
   * thermal energy with them (like recombination); before 2026-11-12 it removed only particles, so
   * v = nv/n and T = E/n of the remaining plasma rose: a momentum and energy source. On ARC exchange
   * tubes that drove Mach -10 backflow, keV runaways in cell 0 and "flow work" supplying up to 5x the
   * input to the target. Where it ADDS plasma the particles come in cold and at rest (unchanged). */
  private lastPin = { S: 0, e: 0 };
  private applyUpstreamPin(u: Float64Array, out: Float64Array, energyVars: number[]): void {
    let e = 0; for (const k of energyVars) e += u[k];
    if (this.p.upstreamPin === "fuel-only") {
      // Source only (the core feeds the SOL; a symmetric double-null midplane is a stagnation point
      // and cannot drain plasma): S = rate * softplus(n_up - n), smoothed over 1% of n_up so Newton
      // does not chatter on the kink. n_u may then rise above n_up.
      const d = this.p.nUpstream - u[0], w = 0.01 * this.p.nUpstream;
      const S = this.pinRate * 0.5 * (d + Math.sqrt(d * d + w * w));
      this.lastPin = { S, e: e / u[0] };
      out[0] += S;
      return;
    }
    const S = this.upstreamPinSource(u, out[0]);
    this.lastPin = { S, e: e / u[0] };
    out[0] = this.pinRate * (this.p.nUpstream - u[0]);
    if (S < 0) {
      out[1] += (S * u[1]) / u[0];
      for (const k of energyVars) out[k] += (S * u[k]) / u[0];
    }
  }

  /** Replace the neutral equation by a relaxation to the external neutral field (neutralPin). */
  private applyNeutralPin(u: Float64Array, out: Float64Array): void {
    const pin = this.p.neutralPin;
    if (!pin) return;
    const nv = this.nv, rate = pin.rate ?? 1e5;
    for (let i = 0; i < this.n; i++) out[i * nv + 3] = rate * (Math.max(pin.density[i], 1e8) - u[i * nv + 3]);
  }

  /** Run to steady state. */
  /** March toward steady state (pseudo-transient). With \`tEnd\` it is a time-accurate backward-Euler
   * march of exactly tEnd seconds (steps capped at \`dtMax\`); it still stops early once steady. */
  solve(o: { dt0?: number; tol?: number; maxSteps?: number; onStep?: (t: number, s: StepStats) => void; regridEvery?: number; constraint?: Constraint1D; tEnd?: number; dtMax?: number } = {}) {
    let k = 0;
    const every = o.regridEvery ?? 0;
    const onStep = (t: number, s: StepStats) => {
      // Moving-front tracking: rezone during the march when the ideal grid has drifted by more
      // than ~1.5 cells (remap is conservative, so this is a state-preserving restart).
      if (every > 0 && ++k % every === 0) this.regrid({ minMove: 1.5 });
      o.onStep?.(t, s);
    };
    return this.solver.solveSteady(this.u, { dt0: o.dt0 ?? 1e-8, tol: o.tol ?? 1e-6, tauSteady: 1e-3, maxSteps: o.maxSteps ?? 4000, onStep, constraint: o.constraint, tEnd: o.tEnd, dtMax: o.dtMax });
  }

  profile(): LegProfile {
    const N = this.n, u = this.u;
    const f = () => new Float64Array(N);
    const P: LegProfile = { s: this.sc, area: this.Ac, n: f(), v: f(), T: f(), Ti: f(), p: f(), nn: f(), pImpurity: f(), pHydrogen: f(), sIz: f(), sRec: f(), sMol: f(), sMar: f(), pMol: f() };
    for (let i = 0; i < N; i++) {
      const n = u[i * this.nv], T = this.T(u, i), Ti = this.Ti(u, i), v = u[i * this.nv + 1] / n;
      P.n[i] = n; P.v[i] = v; P.T[i] = T; P.Ti[i] = Ti; P.p[i] = n * (T + Ti) * E_CHARGE; P.nn[i] = u[i * this.nv + 3];
      const s = this.sources(n, v, T, u[i * this.nv + 3], Ti, this.p.molecules?.density[i] ?? 0, i);
      P.pImpurity[i] = s.pZ; P.pHydrogen[i] = s.pH; P.sIz[i] = s.sIz; P.sRec[i] = s.sRec; P.sMol[i] = s.sMol; P.sMar[i] = s.sMar; P.pMol[i] = s.pMol;
    }
    return P;
  }

  diagnostics(): LegDiagnostics {
    const N = this.n, P = this.profile(), mi = this.mi, { Af, Ac, ds } = this;
    // Target values: the sheath entrance. "consistent" sheath: extrapolated face values (as the solver uses);
    // "ghost": the last cell centre.
    const face = this.sheathFlux === "consistent" && N > 1;
    const Tt = face ? sheathFace(P.T[N - 2], P.T[N - 1]) : P.T[N - 1], Tit = face ? sheathFace(P.Ti[N - 2], P.Ti[N - 1]) : P.Ti[N - 1], nt = face ? sheathFace(P.n[N - 2], P.n[N - 1]) : P.n[N - 1];
    const cs = Math.sqrt(((Tt + Tit) * E_CHARGE) / mi);
    const vt = Math.max(P.v[N - 1], cs);
    const qt = this.nv === 5
      ? (this.sheathGammas(Tt, Tit)[0] * Tt + this.sheathGammas(Tt, Tit)[1] * Tit) * nt * E_CHARGE * vt
      : this.p.sheathGamma * nt * Tt * E_CHARGE * vt;
    const ptot = (i: number) => P.p[i] + mi * P.n[i] * P.v[i] ** 2;
    // Total pressure through the target face, from the same face fluxes the solver uses.
    const vg = 2 * vt - P.v[N - 1];
    const at = Math.max(Math.abs(P.v[N - 1]), Math.abs(vg)) + cs;
    const FmT = face ? nt * vt * vt : 0.5 * (nt * P.v[N - 1] ** 2 + nt * vg * vg) - 0.5 * at * (nt * vg - nt * P.v[N - 1]);
    const pFace = face ? nt * (Tt + Tit) * E_CHARGE : P.p[N - 1];
    const pTarget = pFace + mi * FmT;
    let fric = 0, molNuclei = 0, mol = 0, imp = 0, hyd = 0, ion = 0, other = 0, neutralE = 0, rec = 0, net = 0, work = 0, extE = 0, extN = 0, extNn = 0;
    const ext = this.p.external;
    for (let i = 0; i < N; i++) {
      const vol = (Ac[i] * ds[i]) / Af[0];
      if (ext?.energy || ext?.energySpecies) { const [he, hi] = this.extHeat(this.sc[i], P.n[i], P.T[i], P.Ti[i]); extE += (he + hi) * vol; }
      if (ext?.particles) extN += ext.particles(this.sc[i], P.n[i], P.T[i]) * vol;
      if (ext?.neutrals) extNn += ext.neutrals(this.sc[i]) * vol;
    }
    // v dp/ds: thermal energy turned into flow (kinetic) energy, which leaves through the sheath.
    for (let i = 0; i < N; i++) {
      const pl = i === 0 ? P.p[0] : 0.5 * (P.p[i - 1] + P.p[i]);
      const pr = i === N - 1 ? pFace : 0.5 * (P.p[i] + P.p[i + 1]);
      work += (P.v[i] * (pr - pl) * Ac[i]) / Af[0];
    }
    const eIz = this.p.ionisationEnergy * E_CHARGE;
    for (let i = 0; i < N; i++) {
      const vol = Ac[i] * ds[i] / Af[0];
      const s = this.sources(P.n[i], P.v[i], P.T[i], P.nn[i], P.Ti[i], this.p.molecules?.density[i] ?? 0, i);
      imp += s.pZ * vol;
      hyd += s.pH * vol;
      ion += eIz * s.sIz * vol;
      neutralE += s.neutralEnergy * vol;
      rec += s.sRec * vol;
      mol += s.pMol * vol;
      molNuclei += (s.sMolAtoms + s.sMol) * vol;
      fric += s.friction * vol;
      other += (s.energy + s.pZ + s.pH + eIz * s.sIz + s.pMol - s.neutralEnergy - s.friction) * vol; // CX + recombination (+ MAR pairs), signed
      net += (s.sIz - s.sRec + s.sMol) * vol;
    }
    const qin = this.p.qUpstream;
    const toTarget = (qt * Af[N]) / Af[0];
    // Upstream particle source implied by the density pin: whatever the cells need net.
    const rhs = new Float64Array(N * this.nv);
    this.rhs(this.u, rhs);
    const gT = (nt * vt * Af[N]) / Af[0];
    // Energy the upstream pin takes out with the plasma it removes (<= 0; this.rhs just ran on this.u).
    const pinE = Math.min(this.lastPin.S, 0) * this.lastPin.e * (Ac[0] * ds[0]) / Af[0];
    const recycled = this.p.recycling * gT;
    let neutralNet = 0, escaped = 0, reservoirIn = 0;
    for (let i = 0; i < N; i++) neutralNet += (rhs[i * this.nv + 3] * Ac[i] * ds[i]) / Af[0];
    if (this.p.neutralEscape) {
      const vn = Math.sqrt((this.p.neutralTemp! * E_CHARGE) / this.mi);
      const bgv = this.p.neutralEscape.background ?? 0, bg = (i: number) => (typeof bgv === "number" ? bgv : bgv[i]);
      for (let i = 0; i < N; i++) {
        const x = ((vn / this.p.neutralEscape.width(this.sc[i])) * (P.nn[i] - bg(i)) * Ac[i] * ds[i]) / Af[0];
        escaped += x;
        if (x < 0) reservoirIn -= x;
      }
    }
    // Neutral balance: recycled = net ionisation (+ accumulation); plasma: target = upstream source + net.
    let frontDistance = 0;
    // Sub-cell: interpolate the first 5 eV crossing walking up from the target (T linear between centres).
    if (P.T[N - 1] < 5) {
      for (let i = N - 2; i >= 0; i--) {
        if (P.T[i] >= 5) {
          const w = (5 - P.T[i + 1]) / (P.T[i] - P.T[i + 1]);
          frontDistance = this.p.length - (this.sc[i + 1] + w * (this.sc[i] - this.sc[i + 1]));
          break;
        }
      }
    }
    return {
      targetTemp: Tt,
      targetIonTemp: Tit,
      upstreamIonTemp: P.Ti[0],
      targetDensity: nt,
      targetFlux: nt * vt,
      targetHeatFlux: qt,
      powerLossFraction: 1 - toTarget / qin,
      momentumLossFraction: 1 - pTarget / ptot(0),
      upstreamTemp: P.T[0],
      frontDistance,
      balance: { in: qin, target: toTarget, impurity: imp, hydrogen: hyd, ionisation: ion, flowWork: -work, neutralEnergy: neutralE, neutralSupply: recycled + rec + reservoirIn + molNuclei, otherSources: other, friction: fric, external: extE, molecular: mol, upstreamSink: -pinE, residual: qin - toTarget - imp - hyd - ion - mol + neutralE + other + fric + work + extE + pinE },
      particleResidual: (recycled + molNuclei + extNn - net - escaped - neutralNet) / Math.max(gT, 1),
      neutralEscaped: escaped,
      neutralPinned: !!this.p.neutralPin,
      neutralTemp: this.p.atomEnergyTemp ?? this.p.neutralTemp,
      externalParticles: extN,
      externalNeutrals: extNn,
      moleculeNuclei: molNuclei,
      momentum: this.momentumBooks(P, pFace, mi * FmT),
    };
  }
}

/**
 * Cowley et al 2022 (NF 62 086046) front definition: where the conducted electron power through the
 * tube, P_c ~ -A T^2.5 dT/ds (kappa cancels), drops fastest, with the narrowest window holding 50% of
 * its total drop from upstream to the target as the front's extent. Heights (m) above the target.
 * Complements the 5 eV crossing, which tracks the ionisation front rather than the power-loss front.
 */
/** Sheath-entrance value from the last two cell centres (prev, last): exponential extrapolation half a cell
 * out when the profile falls toward the target, zero gradient otherwise (Hermes-3 limitFree). */
/** Sheath-entrance value from the last two cells: the geometric extrapolation 0.5 (last + last^2 / prev) where the
 * profile falls towards the target (prev > last), the last cell's value where it does not. The switch is smoothed,
 * last - 0.5 last pos(1 - last / prev) with pos(x) = 0.5 (x + sqrt(x^2 + w^2)), w = SHEATH_FACE_SMOOTH (changes the value
 * by at most w / 4 relative, at the switch). With the hard switch the derivative jumps where prev = last, and a cell
 * sitting there (a cold, flat baffle-ending tube; SPARC 2026-12-04, tube 17 at 6.6 mm) made every Newton iteration
 * contract only linearly (8-15 iterations per step), so dt collapsed to ~1e-7 s and 200-step plasma solves moved the
 * state by ~1e-4 s each outer iteration. Smoothed: 4-5 iterations, dt to 12 s and a steady plasma in 30 steps. */
const SHEATH_FACE_SMOOTH = 1e-3;
export function sheathFace(prev: number, last: number): number {
  if (!(prev > 0)) return last;
  const x = 1 - last / prev;
  return last - 0.25 * last * (x + Math.sqrt(x * x + SHEATH_FACE_SMOOTH * SHEATH_FACE_SMOOTH));
}

export function conductionFront(P: LegProfile, length: number): { peak: number; lo: number; hi: number } {
  const N = P.s.length, pc = new Float64Array(N - 1), sf = new Float64Array(N - 1);
  for (let i = 0; i < N - 1; i++) {
    const ds = P.s[i + 1] - P.s[i], A = 0.5 * (P.area[i] + P.area[i + 1]);
    const t72 = (x: number) => Math.pow(Math.max(x, 0), 3.5);
    pc[i] = -A * (t72(P.T[i + 1]) - t72(P.T[i])) / ds; // ∝ conducted power toward the target
    sf[i] = 0.5 * (P.s[i] + P.s[i + 1]);
  }
  let best = 1, bv = -Infinity;
  for (let i = 1; i < N - 1; i++) { const d = (pc[i - 1] - pc[i]) / (sf[i] - sf[i - 1]); if (d > bv) { bv = d; best = i; } }
  const need = 0.5 * (pc[0] - pc[N - 2]);
  let lo = sf[0], hi = sf[N - 2], w = Infinity;
  if (need > 0) for (let a = 0; a < N - 1; a++) for (let b = a + 1; b < N - 1 && sf[b] - sf[a] < w; b++)
    if (pc[a] - pc[b] >= need) { w = sf[b] - sf[a]; lo = sf[a]; hi = sf[b]; break; }
  return { peak: length - 0.5 * (sf[best - 1] + sf[best]), lo: length - hi, hi: length - lo };
}

/** Every power channel as a fraction of the input, in one line (so a missing channel can't hide). */
export function formatBalance(d: LegDiagnostics): string {
  const b = d.balance, f = (x: number | undefined) => ((x ?? 0) / b.in).toFixed(3);
  return `in 1 | target ${f(b.target)} imp ${f(b.impurity)} hyd ${f(b.hydrogen)} mol ${f(b.molecular)} iz ${f(b.ionisation)} ` +
    `flow ${f(b.flowWork)} upSink ${f(b.upstreamSink)} | neutralE ${f(b.neutralEnergy)} other ${f(b.otherSources)} ext ${f(b.external)} | resid ${f(b.residual)}`;
}

/**
 * Physical sanity of a solved leg's power balance (per unit upstream area). Returns the list of
 * violations; empty means plausible. Catches energy appearing from nowhere: radiation above the
 * input, a net heating "other" term (neutral/recombination exchange must not be a heat source),
 * or a balance that does not close.
 */
export function balanceProblems(d: LegDiagnostics, tol = 0.02, neutralTemp: number | undefined = d.neutralPinned ? undefined : d.neutralTemp): string[] {
  const b = d.balance;
  const input = b.in + Math.max(0, b.external);
  const out: string[] = [];
  const rad = b.impurity + b.hydrogen + (b.molecular ?? 0);
  if (rad > (1 + tol) * input) out.push(`radiated ${(rad / input).toFixed(3)} of input`);
  if (b.otherSources > tol * input) out.push(`exchange terms heat the plasma: +${(b.otherSources / input).toFixed(3)} of input`);
  // Neutrals may only bring the energy they were born with: 3/2 T_n per neutral supplied. Not for a pinned leg (an external
  // neutral model owns its atoms: they are born elsewhere, e.g. recycled by other tubes, and kinetic ones carry the energy
  // CX gave them); that model's own energy books are the check there.
  if (neutralTemp !== undefined && b.neutralEnergy > (1 + tol) * 1.5 * neutralTemp * 1.602176634e-19 * b.neutralSupply)
    out.push(`neutrals deliver ${(b.neutralEnergy / (1.5 * neutralTemp * 1.602176634e-19 * Math.max(b.neutralSupply, 1))).toFixed(2)}x their 3/2 T_n`);
  if (Math.abs(b.residual) > 1e-3 * input) out.push(`balance residual ${(b.residual / input).toExponential(1)}`);
  if (b.target < 0) out.push("negative target heat flux");
  // More power to the target than goes in, or flow work net-heating the plasma (kinetic energy is
  // not tracked, so it can only come from a spurious momentum source): both are unphysical.
  if (b.target > (1 + tol) * input) out.push(`target receives ${(b.target / input).toFixed(2)}x the input`);
  if ((b.friction ?? 0) > b.flowWork + tol * input) out.push(`frictional heating ${((b.friction ?? 0) / input).toFixed(3)} exceeds the flow work ${(b.flowWork / input).toFixed(3)} of input`);
  if (b.flowWork < -tol * input) out.push(`flow work heats the plasma: +${(-b.flowWork / input).toFixed(3)} of input`);
  // A two-sided upstream pin removing a sizeable share of the input is an artificial heat pump: plasma
  // ionised in the leg flows back to the midplane and leaves with ~5 T_u per ion. It held a detached
  // ARC front at 92 m with zero argon (53% of P_in), so treat it as a problem, not a loss channel.
  if ((b.upstreamSink ?? 0) > 0.1 * input) out.push(`upstream pin removes ${((b.upstreamSink ?? 0) / input).toFixed(2)} of input`);
  return out;
}
