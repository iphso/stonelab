/** A tokamak divertor leg as a coupled edge model: the scrape-off layer as N flux tubes solved as one implicit system
 * (Sol2D: D_perp / chi_perp and the tubes' neutral atoms between tubes), coupled to the 2-D gas (GasDomain +
 * TubeNeutralCoupling in exchange / implicitNeighbours mode: atoms and, optionally, D2 molecules) by Picard iteration.
 *
 * Boundary physics (formerly in scripts/exhaust/edge-sol2d.ts):
 *   core       P_sep f_div and the fuelling enter tube 0 above its X-point; the fuelling is solved so that tube 0's
 *              upstream density is n_sep. Gas the 2-D field ionises in the confined plasma (psi_N < 1 above the
 *              X-point, rate n_sep <sv>_iz(100 eV)) is the "core leak", added to the core source, so the solved
 *              fuelling is the EXTERNAL rate.
 *   far SOL    the outer tube loses plasma through its far side (decay length `far`); it recycles at the first wall
 *              outward of the tube. Beyond the fan, in the main-chamber SOL, a plasma decaying from the outer tube's
 *              upstream state as exp(-x / far) ionises wall-born gas ("far-SOL screening"); those ions stream to the
 *              far SOL of this divertor and recycle at the outer tube's target-end wall cell next iteration.
 *   pumps      GasDomain (capture probability per pump; a controller may scale it when the pumps are not fixed).
 *
 * Everything is reported in full-torus units (particles/s, W). The ledger() is the model's own audit: every hand-off
 * between components as a pair that must agree, the lags that vanish at the coupled fixed point, and the global
 * balances that close at steady state. converged() requires all of the lags and balances, not just the atom residual
 * (molecules recirculate ~45x the pumped flux, so an unchecked 0.05% lag became a 2% particle error, audit 2026-11-23). */
import type { HydrogenRates, RateTable } from "../atomic/rates";
import type { MolecularRates } from "../atomic/amjuel";
import type { Equilibrium } from "../magnetics/equilibrium";
import { remapConservative } from "../numeric/adapt1d";
import { GasDomain, meanSpeed, type GasDomainSpec } from "../neutrals/gas";
import { TubeNeutralCoupling, type CouplingOptions, type CouplingReport, type CouplingState, type KineticSolver } from "../neutrals/coupling";
import type { NeutralSolution } from "../neutrals/diffusion2d";
import { plateToPolygon } from "../neutrals/divertor-geometry";
import { D_ON_W_NORMAL, type ReflectionTable } from "../neutrals/reflection";
import { contains } from "../numeric/geom2d";
import { TubeFan } from "./fan";
import { Leg1D, type LegDiagnostics } from "./leg1d";
import { addCoreSources } from "./radial-exchange";
import { buildSolTubes, upstreamHeatFlux } from "./sol";
import { Sol2D } from "./sol2d";
import type { StepStats } from "../numeric/implicit1d";

export interface EdgePlasmaConfig {
  /** Cross-field diffusivities (m^2/s). */
  D: number; chiE: number; chiI: number;
  /** Far side of the outer tube: closed, or an exponential decay length (m). */
  /** Far side of the outer tube: closed, a fixed decay length (m), or "simple-sol": the decay length is the simple-SOL
   * width sqrt(D L / c_s) (Stangeby, sheath-limited SOL with short connection length), with c_s from the outer tube's
   * upstream T_e + T_i (updated every outer iteration, so it is a lag the ledger checks) and L the parallel connection
   * length (OMP -> wall) of the field line midway between the fan's outer band edge and the first wall at the outboard
   * midplane (the wall-limited shadow beyond the fan). No free parameter; off unless chosen. */
  far: "closed" | number | { kind: "simple-sol"; length?: number };
  /** Power across the separatrix (W) and the share to this divertor; separatrix density (m^-3). */
  Psep: number; fDiv: number; nsep: number;
  /** Uniform impurity (argon) fraction; ion mass (amu); target and wall recycling. */
  cz: number; ionMass: number; recycling: number;
  /** Parallel heat-flux limiter (Leg1D fluxLimiter), off when omitted. SOLPS-typical: electron 0.15-0.2, ion 0.5. */
  fluxLimiter?: { electron?: number; ion?: number };
  /** Charge-exchange loss multipliers (Leg1D cxLoss): a sensitivity bracket, default 1 (no change). */
  cxLoss?: { energy?: number; momentum?: number };
  /** Leg1D frictionalHeating (1/2 m_i v^2 per CX / ionisation event to the ions). Default false. */
  frictionalHeating?: boolean;
  /** Sol2D exchangeEnthalpy: energy per cross-field particle in units of T (1.5 default, 2.5 SOLPS convention). */
  exchangeEnthalpy?: number;
  /** Divertor-leg transport multiplier (Sol2D legTransport from the fan's X-point phi): D and chi x this below the
   * X-point. Default 1 (uniform coefficients). Needs x-point matching. */
  legTransport?: number;
  /** Sol2D radialRamp: D and chi x (1 + ramp x / 1 cm) outside the separatrix. */
  radialRamp?: number;
  /** Sol2D radialRampD: D's own ramp (chi keeps radialRamp). */
  radialRampD?: number;
  /** Radial E x B drift in the tubes (Sol2D exb): "forward" (ion grad-B drift toward the X-point: SOL -> private flux
   * on the leg) or "reversed". Default off. */
  exb?: "forward" | "reversed";
  /** The potential along the line for exb: "sheath" (phi = 3 T_e, default) or "ohm" (current-free parallel Ohm's law). */
  exbPotential?: "sheath" | "ohm";
  /** Face values for the exb drift flux (Sol2D exb.upwind): true first-order upwind, "smooth" Peclet-weighted; default central. */
  exbUpwind?: boolean | "smooth";
  /** Atom temperature (eV): the tubes' own neutrals and the 2-D field alike. */
  atomTemp?: number;
  /** Project isotropic neutral diffusion onto the field line ((B / B_pol)^2); default true. */
  projectNeutralDiffusion?: boolean;
  twoTemperature?: boolean;
  /** Target-face flux form (Leg1D sheathFlux), REQUIRED: "consistent" (extrapolated sheath-entrance face; the
   * production BC since the 2026-11-15 audit found it grid-converged on ARC to ~4% while "ghost" walked 70 -> 301 eV
   * with resolution) or "ghost" (last-cell state). Every 2-D run before 2026-11-26 used "ghost" by accident (Leg1D's
   * default, LEG_SHEATH unset): on SPARC chi 0.04 that is 33 eV at the separatrix target instead of 98 eV. */
  sheathFlux: "ghost" | "consistent";
  /** The parallel grid, REQUIRED (2026-11-28):
   *   "graded"   (production) a state-independent grid, TubeFan.gradedPhiFaces: geometric grading toward the target from
   *              a length scale `targetLength` (m, along tube 0) to uniform cells upstream (`uniformFraction` of them).
   *              No regridding, so the converged state is a function of the configuration alone.
   *   "adaptive" Sol2D equidistributes the tubes' monitor every regridEvery steps once the ideal grid has drifted 1.5
   *              cells. The converged state then depends on the grid's history (11-26: 12% in fuel, 28% in core leak,
   *              T_t 13.0 vs 9.2 eV between two paths to one case), so use it only for exploration. */
  grid: { kind: "graded"; targetLength: number; uniformFraction: number } | { kind: "adaptive" };
  /** How the core power and particles (P_sep f_div, fuelling, core leak) are laid along tube 0 above its X-point,
   * REQUIRED (2026-11-28):
   *   "separatrix-flux"  (production) as the diffusive flux across the separatrix: with n, T and their psi-gradients
   *                      flux functions on the closed surfaces, q_perp = n chi R B_p |dT/dpsi| ~ R B_p, through a side
   *                      area 2 pi R (B_p / B) ds, so the deposit per unit length is ~ R^2 B_p^2 / B (mostly outboard,
   *                      ~0.3% within 10 cm of the X-point).
   *   "volume"           (legacy) uniform per unit volume of tube 0. Tube 0 dwells near the X-point (B_p -> 0), so
   *                      this put ~50% of P_div within 10 cm of the X-point (0.03 mm tube; more as tube 0 narrows):
   *                      the X-point q_par spike of 2026-11-26 that grew as tube 0 narrowed. */
  coreDeposit: "separatrix-flux" | "volume";
  /** Sol2D momentumScale (n v, m^-2 s^-1; default here 1e24): the Newton damping / steadiness scale of the momentum. */
  momentumScale?: number;
  /** Adaptive grid only: Leg1D monitor gradient floor (m) and Sol2D regrid interval (steps). */
  monitorLength?: number; regridEvery?: number;
  /** Neutral atoms between adjacent tubes (implicit in Sol2D); default true. */
  neutralsBetweenTubes?: boolean;
}

export interface EdgeGasConfig extends Omit<GasDomainSpec, "wall" | "ionMass" | "atomTemp"> {
  molecules?: { fraction: number; wallRecombination: number };
  /** Target recycling from reflection coefficients per tube (TubeNeutralCoupling reflection; default off). table
   * defaults to D on W at normal incidence (neutrals/reflection.ts D_ON_W_NORMAL, read by eye off the EIRENE plots). */
  reflection?: { split?: boolean; atomEnergy?: boolean; relax?: number; table?: ReflectionTable };
  /** Tube cell -> grid cell mapping, REQUIRED (TubeNeutralCoupling mapping): "footprint" (production since 2026-11-28:
   * each tube cell's real poloidal extent is shared among the grid cells it covers) or "centre" (legacy: the cell
   * holding its centre takes all of it, which leaves the fan porous to the gas on grids finer than the fan). */
  mapping: "centre" | "footprint";
  /** Kinetic (Monte Carlo) atoms, opt-in (TubeNeutralCoupling kinetic): the tubes are PINNED to the Monte Carlo atom
   * field (density, temperature, parallel velocity) instead of exchanging with a diffusive one, so the gas grid has to
   * resolve the fan (mm cells; "footprint" mapping). The Monte Carlo moves the atoms between tubes too, so Sol2D's
   * neutralsBetweenTubes is off (setting it true is an error). With a fixed seed the Monte Carlo is a deterministic
   * function of the plasma and the coupled iteration has a fixed point; the statistical error is the spread over seeds.
   * iterateAsync / ledgerAsync / warmUpAsync take an asynchronous Monte Carlo (GpuKinetic); the synchronous methods
   * use the CPU one. Molecules stay fluid. */
  kinetic?: NonNullable<CouplingOptions["kinetic"]>;
}

export interface EdgeCouplingConfig {
  relax?: number; anderson?: number;
  /** Largest Anderson step per iteration in ln(background) (TubeNeutralCoupling andersonCap; default 1). */
  andersonCap?: number;
  /** Count the core leak in the core source (default true) and screen the main-chamber SOL (default true). */
  coreLeak?: boolean; farScreen?: boolean;
  /** What holds tube 0's upstream density at n_sep inside each plasma solve (with gas; plasma-only is always "fuel"):
   *   "fuel"  the external fuelling, against a frozen gas. The nuclei balance (fuel = pumped + absorbed) then closes only
   *           as fast as Picard damps the gas inventory, a mode it hardly damps when the gas recirculates far more than
   *           is pumped (ARC S30: 4e23 /s recirculating, 5e18 /s pumped; 60 iterations left fuel 70x the pump flux).
   *   "gas"   (default) the fuelling is set to what the gas just solved removes (pumped + absorbed at targets / far
   *           wall + floor sink), and the plasma solve finds the neutral LEVEL (one factor on the tubes' backgrounds,
   *           their D2, the core leak and far-SOL ions: TubeNeutralCoupling.scaleNeutralLevel) that holds n_sep. The
   *           global balance is then imposed every iteration; the fixed point is the same (the level factor is 1 there). */
  nsepControl?: "fuel" | "gas";
  /** When the pumps are not fixed: raise their gain while the external fuelling is below fuelMin (/s). */
  fuelMin?: number;
  /** Free-streaming cap on the neutral mean free path (m). */
  lambdaMax?: number;
}

export interface EdgeSimConfig {
  eq: Equilibrium;
  /** Vessel wall contour (the gEQDSK limiter). */
  wall: { R: number[]; Z: number[] };
  depths: number[];
  direction: 1 | -1;
  cells: number;
  rates: { hydrogen: HydrogenRates; impurity: RateTable; molecular?: MolecularRates };
  plasma: EdgePlasmaConfig;
  /** Omit for the plasma alone (each tube keeps Leg1D's own recycling neutrals; no 2-D gas). */
  gas?: EdgeGasConfig;
  coupling?: EdgeCouplingConfig;
  matching?: "x-point" | "poloidal";
  allowFanJumps?: boolean;
  /** Tubes outward of the target tubes end on a baffle near the X-point (TubeFan baffleTubes). Default false. */
  baffleTubes?: boolean;
}

/** A checkpoint: enough to continue the iteration exactly. */
export interface EdgeSimState {
  version: 2;
  iteration: number;
  legs: { sf: number[]; u: number[] }[];
  /** External fuelling, core leak and far-SOL ionisation being recycled (/s); pump gain. */
  fuel: number; leak: number; farIon: number; pumpGain: number;
  coupling?: CouplingState;
  /** Sol2D's shared phi faces (exact restart; older files rebuild them from tube 0). */
  phiFaces?: number[];
  /** far: "simple-sol": the decay length in use (m), so a restart is exact. */
  farDecay?: number;
  /** Older run files: the tubes' exchange backgrounds only (per tube, per cell; interpolated if the cells differ). */
  backgrounds?: number[][];
}

/** A start state from an older run file (multi-tube transport json, edge-sol2d json before checkpoints were versioned). */
export function legacyState(j: { state: { sf: number[]; u: number[] }[]; coreParticles?: number; fuel?: number; leak?: number; farIon?: number; pumpGain?: number; fuelArea?: number; leakAmp?: number; background?: number[][] }, bandArea0: number): EdgeSimState {
  const fuel = j.fuelArea !== undefined ? j.fuelArea * bandArea0 : j.fuel ?? (j.coreParticles ?? 1e24) * bandArea0;
  const leak = j.leakAmp !== undefined ? j.leakAmp * bandArea0 : j.leak ?? 0;
  return { version: 2, iteration: 0, legs: j.state, fuel, leak, farIon: j.farIon ?? 0, pumpGain: j.pumpGain ?? 1, backgrounds: j.background };
}

export interface SolveOptions {
  /** Plasma pseudo-time steps per iteration, first step (s), steadiness tolerance; PHYS_DT-style lockstep (s, 0 = steady). */
  steps?: number; dt0?: number; tol?: number; physDt?: number;
  /** Plasma also steady when a pseudo-time step of at least this (s, default 1e3) converges at its first Newton
   * iteration (Implicit1D.solveSteady steadyDt; Infinity = rate norm only). */
  steadyDt?: number;
  /** Called after every accepted plasma step (pseudo-time t, step stats). */
  onStep?: (t: number, s: StepStats) => void;
  /** Warm-started plasma march (steady solves only, off by default). The first iteration starts at dt0. After a plasma
   * solve whose first step was accepted at once within 4 Newton iterations (Implicit1D's fast step) the next one starts
   * 100x later, up to steadyDt; a slower first step keeps the start; a first step that had to be cut moves it 100x
   * earlier, down to dt0. Near the fixed point the march then takes ~2
   * steps instead of the ~30 that doubling from 1e-6 s to 1e3 s needs (TCV-X21: 22 s -> 2 s per iteration). Same steady
   * equations and tolerances, so the converged state is unchanged to the solver tolerance. */
  warmStart?: boolean;
  /** warmStart: the first iteration's first step (s; default dt0). A start already near the fixed point (a converged
   * neighbour, a predicted state) can begin at steadyDt; a first step that fails is cut by Implicit1D as usual. */
  warmStartDt?: number;
}

export interface IterationReport {
  iteration: number;
  plasmaSteady: boolean; plasmaSteps: number; steadiness: number;
  /** Atom fixed-point residual (coupling, ionisation-weighted) and largest relative background change. */
  residual: number; change: number;
  /** Molecules: tube vs 2-D mismatch, wall-source lag, largest |ln| rescale in the plasma solve. */
  molMismatch: number; molWallLag: number; molScale: number;
  fuel: number; leak: number; farIon: number; pumped: number; pumpGain: number; pumpGainBefore: number;
  /** nsepControl "gas": the neutral level factor the plasma solve settled on (1 at the fixed point); else 1. */
  level: number;
  coupling?: CouplingReport;
  /** The plasma solve threw (the state is the last accepted step). */
  error?: string;
  seconds: number;
  /** First pseudo-time step of this iteration's plasma solve (s). */
  dtStart: number;
}

export type LedgerKind = "handoff" | "lag" | "balance" | "resolution";
export interface LedgerRow {
  kind: LedgerKind;
  name: string;
  /** The two sides (full torus, /s or W) and the scale the difference is judged against. */
  a: number; b: number; scale: number;
  /** |a - b| / scale. */
  rel: number;
  tol: number;
  ok: boolean;
}

export interface Tolerances {
  /** Atom fixed-point residual, molecule mismatch / wall lag, and the global / lag rows (relative). */
  residual?: number; molecules?: number; balance?: number;
  /** Hand-off rows: identities at any state (relative). */
  handoff?: number;
}
const TOL = { residual: 1e-3, molecules: 1e-3, balance: 1e-2, handoff: 1e-8 };

export class EdgeSimulation {
  readonly fan: TubeFan;
  readonly legs: Leg1D[];
  readonly s2: Sol2D;
  readonly gas?: GasDomain;
  readonly cpl?: TubeNeutralCoupling;
  readonly Pdiv: number;
  /** External fuelling (/s), the core leak in the core source now (/s), far-SOL ions being recycled (/s). */
  fuel: number;
  leak: number;
  farIon: number;
  iteration: number;
  last?: IterationReport;
  /** SolveOptions.warmStart: the next plasma solve's first step (undefined: start at dt0). */
  private dtWarm?: number;
  private readonly core: { sCore: number; particles: number; power: number; ionFraction: number; weight?: (s: number) => number };
  private readonly cfg: EdgeSimConfig;
  private readonly kCore: number;
  private readonly xPointZ: number;
  private readonly midPsi: Float64Array;
  private readonly midR: Float64Array;
  private farScreenState = { n: 0, T: 1 };
  /** Far-side decay length in use (m; NaN when closed) and, for "simple-sol", the shadow connection length (m). */
  farDecay = NaN;
  farShadowLength = NaN;
  private farDecayFromState = false;
  /** sqrt(D L / c_s) with c_s from the outer tube's upstream T_e + T_i. */
  simpleSolDecay(): number {
    const l = this.legs[this.outer], n = l.u[0], Te = l.temperatureAt(l.u, 0);
    const Ti = l.nv === 5 ? l.u[4] / (1.5 * n * 1.602176634e-19) : Te;
    const cs = Math.sqrt(((Math.max(Te, 0.1) + Math.max(Ti, 0.1)) * 1.602176634e-19) / l.mi);
    return Math.sqrt((this.cfg.plasma.D * this.farShadowLength) / cs);
  }

  constructor(cfg: EdgeSimConfig, state: EdgeSimState) {
    this.cfg = cfg;
    const P = cfg.plasma, H = cfg.rates.hydrogen, eq = cfg.eq;
    if (cfg.gas?.kinetic && P.neutralsBetweenTubes) throw new Error("EdgeSimulation: kinetic atoms move between the tubes themselves (neutralsBetweenTubes must be off)");
    this.fan = new TubeFan(eq, cfg.depths, { direction: cfg.direction, matching: cfg.matching, allowJumps: cfg.allowFanJumps, baffleTubes: cfg.baffleTubes });
    const fan = this.fan;
    if (state.legs.length !== fan.length) throw new Error(`EdgeSimulation: state has ${state.legs.length} tubes, the fan ${fan.length}`);
    this.Pdiv = P.Psep * P.fDiv;
    const atomTemp = P.atomTemp ?? 3;
    // Legs: the state's plasma, refined to `cells` if the state is coarser (conservative remap).
    this.legs = fan.tubes.map((t, i) => {
      const leg = new Leg1D({
        length: t.length, nCells: cfg.cells, area: t.area, qUpstream: this.Pdiv / fan.bandArea[fan.sep], nUpstream: P.nsep, hydrogen: H, ionMass: P.ionMass,
        impurity: { cooling: cfg.rates.impurity, fraction: P.cz }, upstreamPin: "fuel-only", recycling: P.recycling, neutralTemp: atomTemp,
        ...((P.projectNeutralDiffusion ?? true) ? { neutralDiffusionFactor: t.pitchSq } : {}),
        ...(P.twoTemperature ? { twoTemperature: true, sheathModel: "kinetic" as const } : {}), sheathFlux: P.sheathFlux,
        ...(P.fluxLimiter ? { fluxLimiter: P.fluxLimiter } : {}), ...(P.cxLoss ? { cxLoss: P.cxLoss } : {}), ...(P.frictionalHeating ? { frictionalHeating: true } : {}),
      });
      const st = state.legs[i], n0 = st.sf.length - 1, refine = cfg.cells / n0;
      if (refine === 1) { leg.setFaces(Float64Array.from(st.sf)); leg.u.set(st.u); }
      else {
        if (!Number.isInteger(refine) || refine < 1) throw new Error(`EdgeSimulation: cells (${cfg.cells}) must be an integer multiple of the state's (${n0})`);
        const old = new Leg1D({ ...leg.p, nCells: n0 }); old.setFaces(Float64Array.from(st.sf)); old.u.set(st.u);
        const nf = new Float64Array(leg.n + 1);
        for (let k = 0; k < n0; k++) for (let j = 0; j < refine; j++) nf[k * refine + j] = old.sf[k] + (j / refine) * (old.sf[k + 1] - old.sf[k]);
        nf[leg.n] = old.sf[n0];
        leg.setFaces(nf);
        leg.u.set(remapConservative(old.sf, old.u, leg.nv, old.Ac, leg.sf, leg.Ac));
      }
      if (leg.nv !== (P.twoTemperature ? 5 : 4) || !leg.u.every(Number.isFinite)) throw new Error(`EdgeSimulation: tube ${i} state does not fit the leg model`);
      (leg.p as { qUpstream: number }).qUpstream = 0;
      (leg.p as { nUpstream: number }).nUpstream = 1e12;
      leg.monitorLength = P.monitorLength ?? 0.02;
      return leg;
    });
    // Core sources in the separatrix tube (the first SOL tube), per unit of its upstream area.
    this.fuel = state.fuel; this.leak = state.leak; this.farIon = state.farIon; this.iteration = state.iteration;
    const s0 = fan.sep;
    this.core = { sCore: fan.tubes[s0].xPointL[0], particles: 0, power: this.Pdiv / fan.bandArea[s0], ionFraction: 0.5 };
    this.setCoreParticles();
    addCoreSources(this.legs[s0], Object.assign(this.core, { weight: P.coreDeposit === "separatrix-flux" ? separatrixFluxWeight(fan.tubes[s0].tube) : undefined }));
    if (typeof P.far === "number") this.farDecay = P.far;
    else if (P.far !== "closed") {
      this.farShadowLength = P.far.length ?? shadowConnectionLength(eq, cfg.wall, fan, cfg.direction);
      // A fresh start: provisional (the gas set-up reads it), then set again once the state is on its final faces (applyGrid).
      this.farDecayFromState = state.farDecay !== undefined;
      this.farDecay = state.farDecay ?? this.simpleSolDecay();
    }
    this.s2 = new Sol2D(fan.sol2dTubes(this.legs), {
      D: P.D, chiE: P.chiE, chiI: P.chiI, ...(P.exchangeEnthalpy !== undefined ? { exchangeEnthalpy: P.exchangeEnthalpy } : {}),
      ...(P.exb ? { exb: { sign: P.exb === "forward" ? (-1 as const) : (1 as const), ...(P.exbPotential ? { potential: P.exbPotential } : {}), ...(P.exbUpwind ? { upwind: P.exbUpwind } : {}) } } : {}),
      ...(P.radialRamp ? { radialRamp: P.radialRamp } : {}),
      ...(P.radialRampD !== undefined ? { radialRampD: P.radialRampD } : {}),
      ...(P.legTransport !== undefined && P.legTransport !== 1 ? { legTransport: { from: legFrom(fan), factor: P.legTransport } } : {}), far: P.far === "closed" ? "closed" : { decay: this.farDecay }, neutrals: cfg.gas?.kinetic ? false : P.neutralsBetweenTubes ?? true, momentumScale: P.momentumScale ?? 1e24, refTube: fan.sep,
      ...(state.phiFaces && state.phiFaces.length === cfg.cells + 1 && state.legs[0].sf.length === cfg.cells + 1 ? { phiFaces: state.phiFaces } : {}),
    });
    // Regions for the background losses.
    const xs = eq.xPoints().filter((x) => x.Z < eq.axis.Z).sort((a, b) => b.Z - a.Z)[0];
    this.xPointZ = xs?.Z ?? -Infinity;
    this.kCore = P.nsep * H.ionisation.at(100, P.nsep);
    const span = Math.min(0.6, Math.max(...cfg.wall.R) - fan.Rsep - 1e-3);
    this.midR = Float64Array.from({ length: 400 }, (_, k) => fan.Rsep + (k * span) / 399);
    this.midPsi = Float64Array.from(this.midR, (R) => eq.psiN(R, eq.axis.Z));
    if (!cfg.gas) { this.applyGrid(); return; }
    // Gas.
    const G = cfg.gas, C = cfg.coupling ?? {};
    this.gas = new GasDomain({ ...G, wall: cfg.wall, ionMass: P.ionMass, atomTemp });
    this.gas.gain = state.pumpGain;
    const polys = (this.gas.geometry.baffles ?? []).map(plateToPolygon);
    fan.tubes.forEach((t, i) => { const T = t.tube; for (let k = 0; k < T.L.length; k++) for (const p of polys) if (contains(p, T.R[k], T.Z[k])) throw new Error(`tube ${i} (${(t.depth * 1e3).toFixed(2)} mm) passes through a baffle at R ${T.R[k].toFixed(3)} Z ${T.Z[k].toFixed(3)}`); });
    if (G.molecules && !cfg.rates.molecular) throw new Error("EdgeSimulation: molecules need rates.molecular");
    const M = G.molecules ? { rates: cfg.rates.molecular!, fraction: G.molecules.fraction, wallRecombination: G.molecules.wallRecombination, temp: this.gas.molecule.temp, albedo: this.gas.albedo(this.gas.molecule) } : undefined;
    this.updateFarScreen();
    const K = G.kinetic;
    this.cpl = new TubeNeutralCoupling(this.gas.grid, fan.coupledTubes(this.legs), {
      neutralTemp: atomTemp, lambdaMax: C.lambdaMax ?? 0.1, relax: C.relax ?? 0.5, anderson: C.anderson ?? 0, andersonCap: C.andersonCap ?? 1, albedo: this.gas.albedo(this.gas.atom),
      backgroundLoss: this.backgroundLoss, exchange: !K, implicitNeighbours: !K, ...(K ? { kinetic: K } : {}), mapping: G.mapping, sideRecycleStop: (R, Z) => this.gas!.inPlenum(R, Z), warm: !!state.coupling || !!state.backgrounds, recycling: P.recycling, molecules: M,
      ...(G.reflection && (G.reflection.split || G.reflection.atomEnergy) ? { reflection: { table: D_ON_W_NORMAL, ...G.reflection } } : {}),
    });
    this.s2.onRegrid = (sOld) => this.cpl!.tubesRegridded(sOld);
    if (state.coupling) this.cpl.loadState(state.coupling);
    else if (state.backgrounds) this.legs.forEach((l, i) => {
      const b = state.backgrounds![i], bg = l.p.neutralEscape?.background, sf = state.legs[i].sf;
      if (!b || !(bg instanceof Float64Array)) return;
      if (b.length === l.n) { bg.set(b); return; }
      const sc = Float64Array.from(b, (_, k) => 0.5 * (sf[k] + sf[k + 1]));
      for (let k = 0; k < l.n; k++) bg[k] = interp(sc, b, l.sc[k]);
    });
    this.applyGrid();
  }

  /** The graded production grid: move the state (and, through onRegrid, the coupling's per-cell inputs) onto it once.
   * A start already on it (a checkpoint of a graded run) is not touched, so restarts stay exact. */
  private applyGrid(): void {
    this.applyGridOnly();
    if (this.simpleSol && !this.farDecayFromState) { this.farDecay = this.simpleSolDecay(); (this.s2.o.far as { decay: number }).decay = this.farDecay; }
  }
  private applyGridOnly(): void {
    const G = this.cfg.plasma.grid;
    if (G.kind !== "graded") return;
    this.gridMoved = this.s2.moveTo(this.fan.gradedPhiFaces(this.cfg.cells, G));
  }
  /** The start state was not on the configured graded grid and was remapped onto it. */
  gridMoved = false;

  get outer(): number { return this.legs.length - 1; }
  get simpleSol(): boolean { const f = this.cfg.plasma.far; return typeof f === "object"; }
  get molecules(): boolean { return !!this.cfg.gas?.molecules; }
  /** Kinetic atoms: the tubes are pinned to the Monte Carlo field. */
  get kinetic(): boolean { return !!this.cfg.gas?.kinetic; }
  get pumpGain(): number { return this.gas?.gain ?? 1; }
  get nsepControl(): "fuel" | "gas" { return this.cpl ? this.cfg.coupling?.nsepControl ?? "gas" : "fuel"; }

  /** What leaves the system as nuclei (/s) with the gas of coupling solve r and the current plasma: pumped, absorbed
   * at the targets and the far wall (1 - R), and the 2-D floor sink. */
  sinks(r: { neutral: NeutralSolution; molecules?: { pumped: number; neutral?: NeutralSolution } }): { pumped: number; absorbed: number; floor: number; total: number } {
    const R = this.cfg.plasma.recycling, { target, far } = this.plasmaLosses();
    const pumped = this.pumpedOf(r), absorbed = (1 - R) * (target + far);
    const floor = this.lostTo({ neutral: r.neutral, molecules: r.molecules?.neutral ? { neutral: r.molecules.neutral } : undefined }, () => TubeNeutralCoupling.FLOOR_RATE);
    return { pumped, absorbed, floor, total: pumped + absorbed + floor };
  }

  /** Plasma particle losses (/s, full torus): ions to the targets, and through the outer tube's far boundary. */
  plasmaLosses(): { target: number; far: number } {
    const fan = this.fan, legs = this.legs;
    let target = 0, far = 0;
    legs.forEach((l, k) => { target += fan.total(k, (this.diag(k).targetFlux * l.Af[l.n]) / l.Af[0]); });
    this.s2.farLosses().forEach((fl, k) => { const l = legs[k]; for (let i = 0; i < l.n; i++) far += fl[i] * fan.cellVolume(k, l, i); });
    return { target, far };
  }

  private setCoreParticles(): void {
    const useLeak = this.cfg.coupling?.coreLeak ?? true;
    this.core.particles = (this.fuel + (useLeak ? this.leak : 0)) / this.fan.bandArea[this.fan.sep];
  }

  /** Confined-plasma loss rate (1/s) at (R, Z): psi_N < 1 above the X-point. */
  readonly coreRate = (R: number, Z: number): number => (Z > this.xPointZ && this.cfg.eq.psiN(R, Z) < 1 ? this.kCore : 0);
  /** Main-chamber far-SOL loss rate (1/s) beyond the fan. */
  readonly farRate = (R: number, Z: number): number => {
    const P = this.cfg.plasma;
    if (P.far === "closed" || !(this.cfg.coupling?.farScreen ?? true) || !(Z > this.xPointZ) || this.gas?.inPlenum(R, Z)) return 0;
    const psi = this.cfg.eq.psiN(R, Z);
    if (psi < 1) return 0;
    const x = interp(this.midPsi, this.midR, psi) - this.fan.Rsep - this.fan.edges[this.fan.edges.length - 1];
    if (x < 0) return 0;
    const n = this.farScreenState.n * Math.exp(-x / this.farDecay);
    return n * this.cfg.rates.hydrogen.ionisation.at(this.farScreenState.T, n);
  };
  private readonly backgroundLoss = (R: number, Z: number): number => this.coreRate(R, Z) || this.farRate(R, Z);

  /** The far-SOL screening plasma follows the outer tube's upstream state (part of the iteration, not frozen at start). */
  private updateFarScreen(): void {
    const l = this.legs[this.outer];
    this.farScreenState = { n: l.u[0], T: Math.max(l.temperatureAt(l.u, 0), 1) };
    this.cpl?.setBackgroundLoss(this.backgroundLoss);
  }

  /** Far-boundary plasma loss of the outer tube (per unit volume, Sol2D) plus the far-SOL ions being recycled
   * (deposited at its target-end cell), as the coupling's side-recycling source. */
  private applySideRecycle(): void {
    const all = this.s2.farLosses(), fl = all[this.outer], cpl = this.cpl!, R = Math.max(this.cfg.plasma.recycling, 1e-12);
    if (this.farIon > 0) { const k = this.legs[this.outer].n - 1; fl[k] += this.farIon / (2 * Math.PI * cpl.cellVolume(this.outer, k) * R); }
    // Inner tubes face the far boundary only beside a baffle tube's end segment (TubeFan baffleTubes).
    all.forEach((f, k) => { cpl.sideRecycle[k] = k === this.outer ? fl : f.some((x) => x > 0) ? f : undefined; });
  }

  /** Nuclei pumped (/s): atoms absorbed and not re-emitted as molecules, plus two per molecule absorbed. */
  pumpedOf(r: { neutral: { wallFlux: Float64Array; wallReturn: Float64Array }; molecules?: { pumped: number } }): number {
    let a = 0;
    for (let c = 0; c < r.neutral.wallFlux.length; c++) a += r.neutral.wallFlux[c] - r.neutral.wallReturn[c];
    return 2 * Math.PI * (a + 2 * (r.molecules?.pumped ?? 0));
  }

  /** Nuclei the 2-D fields lose to a background rate (/s): atoms + 2 x molecules. */
  private lostTo(r: { neutral: { n: Float64Array }; molecules?: { neutral: { n: Float64Array } } }, rate: (R: number, Z: number) => number): number {
    const g = this.gas!;
    return g.integrate(r.neutral.n, rate) + (r.molecules ? 2 * g.integrate(r.molecules.neutral.n, rate) : 0);
  }

  /** Molecules: iterate the gas alone on the current plasma (the wall-recombination source lags one solve and the
   * tubes' D2 starts empty, so a cold start would run its first plasma solves recycling-starved). */
  warmUp(n: number, log?: (s: string) => void): void {
    if (!this.cpl || !this.molecules) return;
    for (let k = 0; k < n; k++) { this.applySideRecycle(); this.logWarmUp(k, this.cpl.step(() => {}), log); }
  }
  /** warmUp with an asynchronous Monte Carlo (kinetic atoms). */
  async warmUpAsync(n: number, solver: KineticSolver, log?: (s: string) => void): Promise<void> {
    if (!this.cpl || !this.molecules) return;
    for (let k = 0; k < n; k++) { this.applySideRecycle(); this.logWarmUp(k, await this.cpl.stepAsync(() => {}, solver), log); }
  }
  private logWarmUp(k: number, w: CouplingReport, log?: (s: string) => void): void {
    const m = w.molecules!;
    log?.(`gas warm-up ${k + 1}: D2 /s target ${(2 * Math.PI * m.fromTarget).toExponential(2)} wall ${(2 * Math.PI * m.fromWall).toExponential(2)} tubes ${(2 * Math.PI * m.destroyed).toExponential(2)} pumped ${(2 * Math.PI * m.pumped).toExponential(2)} | wall lag ${m.wallLag.toExponential(2)}`);
  }

  /** One coupling iteration: gas from the current plasma (backgrounds relaxed / Anderson-mixed), core leak and far-SOL
   * ionisation from that gas, then the plasma to steady state (fuelling solved for n_sep), then the pump controller. */
  iterate(o: SolveOptions = {}): IterationReport {
    const t0 = performance.now();
    this.iteration++;
    if (this.cpl) this.applySideRecycle();
    return this.afterGas(this.cpl?.step(() => {}), o, t0);
  }
  /** iterate() with an asynchronous Monte Carlo for the kinetic atoms (e.g. (g, inp) => gpuKinetic.solve(inp)). */
  async iterateAsync(o: SolveOptions, solver: KineticSolver): Promise<IterationReport> {
    if (!this.cpl?.kineticMode) throw new Error("EdgeSimulation.iterateAsync: kinetic atoms only");
    const t0 = performance.now();
    this.iteration++;
    this.applySideRecycle();
    return this.afterGas(await this.cpl.stepAsync(() => {}, solver), o, t0);
  }
  /** The rest of an iteration once the gas has been solved (r: its report; undefined without gas). */
  private afterGas(r: CouplingReport | undefined, o: SolveOptions, t0: number): IterationReport {
    const C = this.cfg.coupling ?? {}, fuelMin = C.fuelMin ?? 1e21, A0 = this.fan.bandArea[this.fan.sep];
    const useLeak = C.coreLeak ?? true, gasControl = !!this.cpl && this.nsepControl === "gas";
    if (r) {
      this.leak = this.lostTo(r, this.coreRate);
      this.farIon = this.lostTo(r, this.farRate);
      // nsepControl "gas": the fuelling is what this gas solve removes from the system.
      if (gasControl) this.fuel = this.sinks(r).total;
    }
    this.setCoreParticles();
    let level = 1;
    const constraint = gasControl
      ? this.s2.densityConstraint(this.fan.sep, this.cfg.plasma.nsep, {
          get: () => level,
          set: (x) => {
            const ratio = x / level;
            if (ratio === 1) return;
            this.cpl!.scaleNeutralLevel(ratio);
            this.leak *= ratio; this.farIon *= ratio; level = x;
            this.setCoreParticles();
          },
        }, { maxStepChange: 0.05 })
      : this.s2.densityConstraint(this.fan.sep, this.cfg.plasma.nsep, {
          get: () => this.fuel / A0,
          set: (x) => { this.fuel = Math.max(x * A0, 0.01 * fuelMin); this.core.particles = (this.fuel + (useLeak ? this.leak : 0)) / A0; },
        });
    let molScale = 0, steps = 0, firstNewton = 0, firstT = 0;
    const physDt = o.physDt ?? 0, steadyDt = o.steadyDt ?? 1e3, dt0 = o.dt0 ?? 1e-6;
    const warm = !!o.warmStart && !(physDt > 0);
    const dtStart = physDt > 0 ? physDt / 32 : warm ? this.dtWarm ?? Math.max(dt0, o.warmStartDt ?? dt0) : dt0;
    let sr: { converged: boolean; steadiness: number; steps: number }, error: string | undefined;
    try {
      sr = this.s2.solve({
        constraint, dt0: dtStart, ...(physDt > 0 ? { tEnd: physDt, dtMax: physDt / 2 } : {}), tol: o.tol ?? 1e-6,
        maxSteps: o.steps ?? (physDt > 0 ? 200 : 2000), steadyDt: physDt > 0 ? undefined : steadyDt, regridEvery: this.cfg.plasma.grid.kind === "graded" ? 0 : this.cfg.plasma.regridEvery ?? 50,
        onStep: (t, st) => { if (steps++ === 0) { firstNewton = st.newtonIterations; firstT = t; } if (this.molecules) molScale = Math.max(molScale, this.cpl!.rescaleMolecules()); o.onStep?.(t, st); },
      });
    } catch (e) {
      if (!(e instanceof Error)) throw e;
      sr = { converged: false, steadiness: NaN, steps }; error = e.message;
    }
    if (warm) {
      // Judged on the first step alone (later rejections at large dt say nothing about the start): it was cut below
      // dtStart (first accepted step ended before t = dtStart) -> start earlier; accepted at once and fast -> later.
      const startCut = !!error || steps === 0 || firstT < dtStart * (1 - 1e-9);
      this.dtWarm = startCut ? Math.max(dt0, dtStart / 100) : sr.converged && firstNewton <= 4 ? Math.min(steadyDt, dtStart * 100) : dtStart;
    }
    if (gasControl) this.cpl!.shiftHistory(Math.log(level));
    if (this.simpleSol) { this.farDecay = this.simpleSolDecay(); (this.s2.o.far as { decay: number }).decay = this.farDecay; }
    this.updateFarScreen();
    // Pump controller (pumps not fixed): keep the external fuelling above fuelMin.
    const g = this.gas, before = this.pumpGain;
    if (g && !g.fixedPumps) {
      if (this.fuel < fuelMin) g.gain = Math.min(g.maxGain, g.gain * Math.min(1.5, Math.max(1.05, (fuelMin / this.fuel) ** 0.3)));
      else if (this.fuel > 4 * fuelMin && g.gain > 1) g.gain = Math.max(1, g.gain / Math.min(1.43, (this.fuel / (4 * fuelMin)) ** 0.3));
    }
    this.last = {
      iteration: this.iteration, plasmaSteady: sr.converged, plasmaSteps: sr.steps, steadiness: sr.steadiness,
      residual: r?.residual ?? 0, change: r?.change ?? 0, molMismatch: r?.molecules?.tubeMismatch ?? 0, molWallLag: r?.molecules?.wallLag ?? 0, molScale,
      fuel: this.fuel, leak: this.leak, farIon: this.farIon, pumped: r ? this.pumpedOf(r) : 0, pumpGain: this.pumpGain, pumpGainBefore: before, level,
      coupling: r, error, seconds: (performance.now() - t0) / 1000, dtStart,
    };
    return this.last;
  }

  /** Tube k's diagnostics with the cross-field exchange included (Sol2D). */
  diag(k: number): LegDiagnostics { return this.s2.diagnostics(k); }

  /** The model's audit on one consistent snapshot: the current plasma with a fresh (non-committing) gas solve.
   *   handoff  identities between components; must hold at any state (catch unit / volume / bookkeeping bugs)
   *   lag      quantities carried between iterations vs what the snapshot implies; vanish at the coupled fixed point
   *   balance  global particle and energy balances; close at steady state
   *   resolution  numerical-resolution indicators (reported; converged() does not gate on them) */
  ledger(tol: Tolerances = {}): LedgerRow[] {
    if (this.cpl) this.applySideRecycle();
    return this.ledgerOn(tol, this.cpl?.solveNeutrals({ commit: false }));
  }
  /** ledger() with an asynchronous Monte Carlo for the snapshot's kinetic atoms. */
  async ledgerAsync(tol: Tolerances, solver: KineticSolver): Promise<LedgerRow[]> {
    if (!this.cpl?.kineticMode) throw new Error("EdgeSimulation.ledgerAsync: kinetic atoms only");
    this.applySideRecycle();
    return this.ledgerOn(tol, await this.cpl.solveNeutralsAsync({ commit: false }, solver));
  }
  private ledgerOn(tol: Tolerances, snap: ReturnType<TubeNeutralCoupling["solveNeutrals"]> | undefined): LedgerRow[] {
    const T = { ...TOL, ...tol }, fan = this.fan, legs = this.legs, rows: LedgerRow[] = [];
    const kin = this.kinetic;
    const row = (kind: LedgerKind, name: string, a: number, b: number, scale: number, tolerance?: number) => {
      const rel = Math.abs(a - b) / Math.max(Math.abs(scale), 1e-300), t = tolerance ?? (kind === "handoff" ? T.handoff : T.balance);
      rows.push({ kind, name, a, b, scale, rel, tol: t, ok: rel <= t });
    };
    const d = legs.map((_, k) => this.diag(k));
    const tot = (f: (x: LegDiagnostics, k: number) => number) => d.reduce((s, x, k) => s + fan.total(k, f(x, k)), 0);
    const R = this.cfg.plasma.recycling;
    // --- Plasma side.
    const gT = d.map((x, k) => (x.targetFlux * legs[k].Af[legs[k].n]) / legs[k].Af[0]);
    const target = gT.reduce((s, x, k) => s + fan.total(k, x), 0);
    let coreSrc = 0;
    { const k0 = fan.sep, l = legs[k0], ext = l.p.external!; for (let i = 0; i < l.n; i++) coreSrc += ext.particles!(l.sc[i], 0, 0) * fan.cellVolume(k0, l, i); }
    const useLeak = this.cfg.coupling?.coreLeak ?? true;
    const fuelIn = this.fuel + (useLeak ? this.leak : 0);
    row("handoff", "core particle source in the separatrix tube | fuel + leak", coreSrc, fuelIn, fuelIn);
    const bud = this.s2.budget();
    row("handoff", "Sol2D interfaces: particles (net = far loss)", bud.particles.reduce((a, b) => a + b, 0), -bud.far.particles, Math.max(...bud.particles.map(Math.abs)));
    row("handoff", "Sol2D interfaces: energy (net = far loss)", bud.energy.reduce((a, b) => a + b, 0), -bud.far.energy, Math.max(...bud.energy.map(Math.abs)));
    // Far loss: the tubes' own particle books (core in - external net) vs Sol2D's far-boundary sink in real volume.
    const extNet = tot((x) => x.externalParticles);
    const fls = this.s2.farLosses(), fl = fls[this.outer];
    let farVol = 0;
    fls.forEach((f, k) => { const l = legs[k]; for (let i = 0; i < l.n; i++) farVol += f[i] * fan.cellVolume(k, l, i); });
    row("handoff", "far plasma loss: tube books | Sol2D far sink", coreSrc - extNet, farVol, coreSrc);
    // Energy: core power in vs the tubes' external energy net of the interface exchange.
    const extE = tot((x) => x.balance.external);
    row("handoff", "core power: P_div | tubes' external - interfaces", this.Pdiv, extE - bud.energy.reduce((a, b) => a + b, 0), this.Pdiv);
    // Global plasma balances (steady state).
    const resid = tot((x) => x.balance.residual);
    row("balance", "power: sum of tube residuals", resid, 0, this.Pdiv);
    // Leg1D's neutral books (recycled + molecules + external - net ionisation - escaped = the neutral equation's own
    // rhs): an identity at any state, a check that the diagnostics count what the solver solves.
    // Judged against the tube's largest neutral term (recycling, molecules, side exchange), not the target flux alone,
    // which can be small next to them far from steady state.
    // (Kinetic atoms: the tubes' atom equation is a relaxation to the pinned Monte Carlo field, not a balance; the atoms'
    // books are the Monte Carlo's own, the "2-D atoms" row below.)
    if (!kin) {
      const worstPart = Math.max(...d.map((x, k) => {
        const g = Math.max(Math.abs(x.targetFlux * legs[k].Af[legs[k].n]) / legs[k].Af[0], 1);
        return Math.abs(x.particleResidual * g) / Math.max(g, Math.abs(x.balance.neutralSupply), Math.abs(x.neutralEscaped));
      }));
      row("handoff", "tube neutral books: worst residual (relative to its largest neutral term)", worstPart, 0, 1);
    }
    // Unsteadiness in conserved units: d/dt of the ions + tube atoms over every tube (cross-field exchange and far loss
    // included). Independent of the solver's own steadiness norm.
    const rates = this.s2.rates(), nv = legs[0].nv;
    let dNdt = 0;
    let dEdt = 0, dMdt = 0;
    // (Kinetic atoms: the tubes hold no atoms of their own, only the pinned image of the gas's.)
    rates.forEach((rk, k) => { const l = legs[k]; for (let i = 0; i < l.n; i++) { const V = fan.cellVolume(k, l, i); dNdt += (rk[i * nv] + (kin ? 0 : rk[i * nv + 3])) * V; dEdt += (rk[i * nv + 2] + (nv === 5 ? rk[i * nv + 4] : 0)) * V; dMdt += l.mi * rk[i * nv + 1] * V; } });
    // Parallel momentum books (upstream pressure - target momentum flux + mirror force + friction + cross-field) against
    // m_i d(nv)/dt: an identity at any state; it ties the diagnostics' sheath-entrance state to the solver's.
    const momRes = tot((x) => x.momentum.residual), momScale = tot((x) => Math.abs(x.momentum.upstream) + Math.abs(x.momentum.target));
    row("handoff", "tube momentum books: sum of residuals | m d(nv)/dt", momRes, dMdt, momScale);
    // Leg1D's power books (in - target - radiation - ionisation ... + external) against the solver's own d(energy)/dt:
    // an identity at any state (each term of the books is a term the solver integrates).
    row("handoff", "tube power books: sum of residuals | d(energy)/dt", resid, dEdt, Math.max(this.Pdiv, Math.abs(dEdt)));
    // Near-target resolution: target power from the last cell's state vs the extrapolated sheath-entrance state, over
    // the tubes carrying >= 1% of the target power (worst ratio). Judged at 10%: beyond that the target heat flux
    // depends on the near-target cell size and on the sheath face form (ghost / consistent).
    {
      const forms = legs.map((l) => l.sheathHeatFluxForms());
      const Pt = d.map((x, k) => fan.total(k, (x.targetHeatFlux * legs[k].Af[legs[k].n]) / legs[k].Af[0]));
      const Ptot = Pt.reduce((a, b) => a + b, 0);
      let worst = 0, wf = 1, wc = 1;
      forms.forEach((f, k) => { if (Pt[k] >= 0.01 * Ptot && f.cell > 0) { const r = Math.abs(Math.log(f.face / f.cell)); if (r > worst) { worst = r; wf = f.face; wc = f.cell; } } });
      row("resolution", "sheath: target heat flux, extrapolated face | last cell (worst tube)", wf, wc, wc, 0.1);
    }
    if (!this.cpl) {
      row("balance", "particles: fuel | (1 - R) target + far loss", fuelIn, (1 - R) * target + farVol, fuelIn);
      row("balance", "particles: plasma + tube atoms dN/dt | 0", dNdt, 0, fuelIn);
      return rows;
    }
    // --- Gas side, on a fresh solve of the current plasma (the caller's snapshot).
    const cpl = this.cpl, tw = 2 * Math.PI;
    if (!snap) throw new Error("EdgeSimulation.ledger: no gas snapshot");
    const nb = snap.sol.balance;
    row("handoff", "2-D atoms: source | loss + wall", tw * nb.source, tw * (nb.loss + nb.wall), tw * nb.source);
    if (snap.mol) { const mb = snap.mol.neutral.balance; row("handoff", "2-D molecules: source | loss + wall", tw * mb.source, tw * (mb.loss + mb.wall), tw * mb.source); }
    if (kin) {
      // The coupling's main approximation (reported, not gated): the tubes rebuild the atoms' energy and parallel momentum
      // exchange with the ions (ionisation + CX) from the pinned n_n, T_n, v_par with fluid formulas, where SOLPS takes
      // EIRENE's tallies as the sources. Here the two are compared, summed over the fan, as total (internal + flow)
      // energy: the tubes' internal-energy source, plus frictional heating if on, plus the flow's kinetic-energy gain
      // v F - 1/2 m v^2 S_iz from the atoms' momentum F and particles S_iz. With frictionalHeating the two agree up to
      // sub-footprint correlations and the Monte Carlo noise; without it they differ by the friction term.
      const ks = snap.kinetic!, g = this.gas!.grid, eC = 1.602176634e-19;
      let eT = 0, mT = 0, mAbs = 0, mMC = 0;
      legs.forEach((l, k) => {
        const Pr = l.profile(), pin = l.p.neutralPin, cxE = l.p.cxLoss?.energy ?? 1, cxM = l.p.cxLoss?.momentum ?? 1;
        for (let i = 0; i < l.n; i++) {
          const s = l.sources(Pr.n[i], Pr.v[i], Pr.T[i], Pr.nn[i], Pr.Ti[i], 0, i), V = fan.cellVolume(k, l, i);
          const Ti = Math.max(Pr.Ti[i], 0.05), Tn = pin?.temp?.[i] ?? Math.min(l.p.neutralTemp!, Ti), vn = pin?.vpar?.[i] ?? 0, v = Pr.v[i];
          const m = l.mi * (vn * (s.sIz + cxM * s.rCx) - v * cxM * s.rCx);
          eT += ((1.5 * Tn * s.sIz - cxE * 1.5 * (Ti - Tn) * s.rCx) * eC + s.friction + v * m - 0.5 * l.mi * v * v * s.sIz) * V;
          mT += m * V; mAbs += Math.abs(m) * V;
        }
      });
      for (let c = 0; c < ks.ionMomentum.length; c++) if (ks.ionMomentum[c] !== 0) mMC += ks.ionMomentum[c] * g.Rc[Math.floor(c / g.nZ)] * g.dR * g.dZ;
      row("resolution", "atom energy to the ions (internal + flow): tubes (pinned T_n) | Monte Carlo", eT, tw * ks.energy.toIons, Math.max(Math.abs(tw * ks.energy.toIons), 1e-300), 0.1);
      row("resolution", "atom parallel momentum to the ions: tubes (pinned v_n) | Monte Carlo", mT, tw * mMC, Math.max(mAbs, 1e-300), 0.1);
    }
    if (!kin) {
      const escNet = tot((x) => x.neutralEscaped);
      row("handoff", "tube side exchange: Leg1D net | coupling out - in(tube)", escNet, tw * (snap.exchangeOut - snap.exchangeInTubes), tw * snap.exchangeOut);
    }
    // Far loss handed to the gas: (R x far + far-SOL ions) is what the coupling deposits.
    let dropped = 0;
    { const l = legs[this.outer], wc = cpl.wallCellOf, own = cpl.cellOf[this.outer]; for (let i = 0; i < l.n; i++) if ((wc.length === l.n ? wc[i] : own[i]) < 0) dropped += fl[i] * fan.cellVolume(this.outer, l, i); }
    row("handoff", "side recycling: R far + far-SOL ions | coupling deposit", R * (farVol - dropped) + this.farIon, tw * snap.sideRecycled, R * farVol + this.farIon);
    row("handoff", "side recycling: far loss with no deposit cell", dropped, 0, farVol);
    // Target recycling: atoms the tubes keep + molecules into the gas = R x target flux.
    // Kinetic atoms (pinned tubes): the coupling deposits all of it, atoms and D2, into the gas.
    if (kin) row("handoff", "target recycling: atoms + 2 D2 into the gas | R target", tw * (snap.recycled - snap.sideRecycled), R * target, R * target);
    else {
      const tubeRecyc = gT.reduce((s, x, k) => s + fan.total(k, legs[k].p.recycling * x), 0);
      row("handoff", "target recycling: tube atoms + 2 D2 to gas | R target", tubeRecyc + (snap.mol ? 2 * tw * snap.mol.fromTarget : 0), R * target, R * target);
    }
    // Global nuclei, on the snapshot: what leaves the system (pumped, absorbed at targets / far wall, floor sink).
    const sk = this.sinks({ neutral: snap.sol, molecules: snap.mol });
    const through = Math.max(fuelIn, sk.total), external = Math.max(this.fuel, sk.total);
    // Lags (vanish at the fixed point). Each is a spurious nuclei source or sink (/s) until it does, so each is judged
    // against the confined plasma's particle input (external fuel + core leak), not against its own size: the gas
    // recirculates up to 1e5x the pumped flux (ARC), and a lag of 8e-4 of the recirculation was the whole fuelling
    // (audit 2026-11-25). The external fuel itself is held to the stricter "nuclei: external fuel" row below.
    // D2: exchange mode, the nuclei the tubes take from their D2 (atoms into their own neutrals + ions) vs twice what the
    // 2-D field loses to them; kinetic (pinned), the atoms the D2 releases go into the gas from the 2-D D2 field, so only
    // the ions are the tubes' own: the ions the tubes make from their D2 vs those the 2-D D2 makes in them.
    const mol = snap.mol;
    let molNuc = 0;
    if (mol && kin) legs.forEach((l, k) => { const Pr = l.profile(); for (let i = 0; i < l.n; i++) molNuc += Pr.sMol[i] * fan.cellVolume(k, l, i); });
    else if (mol) molNuc = tot((x) => x.moleculeNuclei);
    let wallReturn = 0;
    if (mol) for (let c = 0; c < snap.sol.wallReturn.length; c++) wallReturn += snap.sol.wallReturn[c];
    // Atoms: exchange mode, what the tubes take in from their lagged backgrounds vs what the 2-D field loses to them;
    // kinetic, what the tubes ionise from their pinned atoms vs what the Monte Carlo has their plasma ionise.
    if (kin && !snap.kinetic) throw new Error("EdgeSimulation.ledger: kinetic snapshot without a Monte Carlo result");
    const lags = {
      atoms: kin ? [tw * snap.ionisedTubes, tw * snap.kinetic!.balance.ionised] : [tw * snap.exchangeInTubes, tw * snap.exchangeIn],
      d2: mol ? [molNuc, tw * (kin ? mol.ionsMade : 2 * mol.destroyed)] : [0, 0],
      wall: mol ? [2 * tw * mol.fromWall, tw * wallReturn] : [0, 0],
      leak: useLeak ? [this.leak, this.lostTo({ neutral: snap.sol, molecules: mol }, this.coreRate)] : [0, 0],
      far: [this.farIon, this.lostTo({ neutral: snap.sol, molecules: mol }, this.farRate)],
    };
    row("lag", kin ? "atoms ionised: by the tubes (pinned) | in the Monte Carlo" : "atoms into the tubes: their backgrounds | the 2-D field", lags.atoms[0], lags.atoms[1], through);
    if (mol) {
      row("lag", kin ? "D2 ions: made in the tubes | by the 2-D D2 in them" : "D2 nuclei: received by the tubes | destroyed by them in 2-D", lags.d2[0], lags.d2[1], through);
      row("lag", "D2 wall source (nuclei): used | implied by the atom wall flux", lags.wall[0], lags.wall[1], through);
    }
    row("lag", "core leak: in the core source | ionised in the core now", lags.leak[0], lags.leak[1], through);
    row("lag", "far-SOL ions: recycled | ionised now", lags.far[0], lags.far[1], through);
    if (this.simpleSol) { const now = this.simpleSolDecay(); row("lag", "far decay length (simple SOL): in use | from the plasma now", this.farDecay, now, now); }
    // Reflection recycling (per tube, relaxed between iterations): target-flux-weighted D2 share and atom temperature.
    const rl = cpl.reflectionLag();
    if (rl) {
      if (this.cfg.gas?.reflection?.split) row("lag", "reflection D2 share (target-flux weighted): in use | R_N now", rl.fMol[0], rl.fMol[1], Math.max(rl.fMol[1], 1e-6 * R * target));
      if (this.cfg.gas?.reflection?.atomEnergy) row("lag", "reflected atom T (target-flux weighted): in use | now", rl.atomTemp[0], rl.atomTemp[1], rl.atomTemp[1]);
    }
    // Global nuclei balance: external fuel = pumped + absorbed at targets / far wall (R < 1) + the floor sink.
    row("balance", "nuclei: external fuel | pumped + absorbed + floor sink", this.fuel, sk.total, external);
    row("balance", "nuclei: floor sink (numerical, should be negligible)", sk.floor, 0, external);
    // The identity that ties the books together (at plasma steady state, any coupling state): fuel - sinks is exactly
    // the sum of the lags. If it fails, some nuclei channel is in no row of this ledger.
    const sumLags = Object.values(lags).reduce((s, [a, b]) => s + (b - a), 0);
    row("balance", "particles: plasma + tube atoms dN/dt | 0", dNdt, 0, through);
    row("balance", "nuclei identity: fuel - sinks | sum of lags + dN/dt", this.fuel - sk.total, sumLags + dNdt, Math.max(tw * snap.exchangeOut, lags.atoms[1], lags.d2[1], R * target), 1e-6);
    return rows;
  }

  /** Converged: plasma steady, atom and molecule fixed points, every lag and balance row within tolerance. */
  converged(tol: Tolerances = {}, ledger?: LedgerRow[]): { ok: boolean; failing: string[] } {
    const T = { ...TOL, ...tol }, L = this.last, failing: string[] = [];
    if (!L) return { ok: false, failing: ["not iterated"] };
    if (!L.plasmaSteady) failing.push("plasma not steady");
    if (this.cpl) {
      if (!(L.residual < T.residual)) failing.push(`atom residual ${L.residual.toExponential(2)}`);
      if (this.molecules && !(L.molMismatch < T.molecules)) failing.push(`D2 tube mismatch ${L.molMismatch.toExponential(2)}`);
      if (this.molecules && !(L.molWallLag < T.molecules)) failing.push(`D2 wall lag ${L.molWallLag.toExponential(2)}`);
      if (L.pumpGain !== L.pumpGainBefore) failing.push("pump gain moving");
    }
    // Resolution rows say whether the converged answer is resolved, not whether it is converged: reported, not gated.
    for (const r of ledger ?? this.ledger(tol)) if (!r.ok && r.kind !== "resolution") failing.push(`${r.kind}: ${r.name} (${r.rel.toExponential(2)})`);
    return { ok: failing.length === 0, failing };
  }

  checkpoint(): EdgeSimState {
    return {
      version: 2, iteration: this.iteration, legs: this.legs.map((l) => ({ sf: Array.from(l.sf), u: Array.from(l.u) })),
      fuel: this.fuel, leak: this.leak, farIon: this.farIon, pumpGain: this.pumpGain, coupling: this.cpl?.saveState(), phiFaces: Array.from(this.s2.phiFaces),
      ...(this.simpleSol ? { farDecay: this.farDecay } : {}),
    };
  }

  /** Physics outputs for reporting and validation (full torus). */
  summary() {
    const fan = this.fan, legs = this.legs, d = legs.map((_, k) => this.diag(k));
    const rows = d.map((x, i) => ({ depthMm: fan.depths[i] * 1e3, nu: legs[i].u[0], Tu: legs[i].profile().T[0], Tt: x.targetTemp, nt: x.targetDensity, front: x.frontDistance, Pt: fan.total(i, x.balance.target + x.balance.flowWork) }));
    const terms: Record<string, number> = {};
    d.forEach((x, i) => { for (const [k, v] of Object.entries(x.balance)) terms[k] = (terms[k] ?? 0) + fan.total(i, v as number); });
    const out: Record<string, unknown> = { rows, power: terms, fuel: this.fuel, leak: this.leak, farIon: this.farIon, pumpGain: this.pumpGain };
    const r = this.last?.coupling, g = this.gas;
    if (!r || !g) return out;
    const n0 = r.neutral.n, nm = r.molecules?.neutral.n, eC = 1.602176634e-19;
    const div = (R: number, Z: number) => !(Z > this.xPointZ) || g.inPlenum(R, Z);
    const pump = (R: number, Z: number) => div(R, Z) && g.atPump(R, Z);
    const vA = meanSpeed(g.atom), vM = meanSpeed(g.molecule);
    let fMax = 0;
    g.forEachCell((c, R, Z) => { if (div(R, Z)) fMax = Math.max(fMax, (2 * (nm ? nm[c] : 0) * vM + n0[c] * vA) / 4); });
    const nAtomPump = g.mean(n0, pump), nMolPump = nm ? g.mean(nm, pump) : 0;
    const pumped = this.pumpedOf(r);
    return {
      ...out,
      pumped,
      species: { atomTemp: g.atom.temp, moleculeTemp: g.molecule.temp },
      pump: {
        speedNominal: { atom: g.pumpSpeed(g.atom), molecule: g.pumpSpeed(g.molecule) },
        nAtom: nAtomPump, nMolecule: nMolPump,
        /** Pressure at the pump face at each species' own temperature (Pa). */
        pressure: nAtomPump * g.atom.temp * eC + nMolPump * g.molecule.temp * eC,
        /** Effective speed: nuclei pumped / nuclei density at the pump face (m^3/s). */
        speedEffective: pumped / Math.max(nAtomPump + 2 * nMolPump, 1e-300),
        /** One-way nuclei flux as the equivalent 900 K D2 pressure (Kallenbach / CFS conversion, 8.8e22 m^-2 s^-1 Pa^-1). */
        kallenbach900: (nAtomPump * vA + 2 * nMolPump * vM) / 4 / 8.8e22,
      },
      divertorMax900: fMax / 8.8e22,
      molecules: r.molecules ? { fromTarget: 2 * Math.PI * r.molecules.fromTarget, fromWall: 2 * Math.PI * r.molecules.fromWall, destroyed: 2 * Math.PI * r.molecules.destroyed, background: 2 * Math.PI * r.molecules.backgroundDestroyed, pumped: 2 * Math.PI * r.molecules.pumped } : null,
    };
  }
}

/** A plasma-only start state: every tube solved alone with an exponential upstream heat-flux profile (lambda_q, m)
 * and n_sep at the separatrix tube falling as exp(-depth / 2 mm). The coupled iteration takes it from there. */
/** Independent-tube start: upstream q from lambdaQ, upstream density n_sep exp(-depth / lambdaN). lambdaN defaults to the
 * 2 mm used for SPARC/ARC; machines with centimetre SOLs (TCV) need their own, or the outer tubes start at the density
 * floor with hundreds of eV and the first coupled Newton steps all fail (2026-12-06). */
export function independentStart(cfg: EdgeSimConfig, lambdaQ: number, o: { maxSteps?: number; lambdaN?: number } = {}): EdgeSimState {
  const fan = new TubeFan(cfg.eq, cfg.depths, { direction: cfg.direction, matching: cfg.matching, allowJumps: cfg.allowFanJumps, baffleTubes: cfg.baffleTubes });
  const P = cfg.plasma, T = fan.tubes[fan.sep].tube;
  const legs = fan.tubes.map((t) => {
    // Private-flux tubes (depth < 0): no upstream power (they are heated across the field from the SOL leg); a start
    // at 10% of the separatrix tube's q and n_sep pfrStartDensity(depth).
    const pfr = t.depth < 0;
    const leg = new Leg1D({
      // Recycling capped at 0.99 for these isolated solves: a closed tube with R = 1 and a fuel-only upstream pin has no
      // particle sink, so its density only grows (a cold start at R = 1 began 10x over n_sep and the first coupled
      // solve failed, 2026-11-26). The coupled iteration then runs at the configured R.
      length: t.length, nCells: cfg.cells, area: t.area, hydrogen: cfg.rates.hydrogen, ionMass: P.ionMass, recycling: Math.min(P.recycling, 0.99), neutralTemp: P.atomTemp ?? 3,
      qUpstream: (pfr ? 0.1 : 1) * upstreamHeatFlux(Math.max(t.depth, 0), { Psep: P.Psep, fDiv: P.fDiv, lambdaQ, majorRadius: fan.Rsep, minorRadius: 0, pitch: T.B[0] / T.Bp[0] }),
      nUpstream: P.nsep * (pfr ? pfrStartDensity(t.depth) : Math.exp(-t.depth / (o.lambdaN ?? 2e-3))), impurity: { cooling: cfg.rates.impurity, fraction: 0 }, upstreamPin: "fuel-only",
      ...(P.twoTemperature ? { twoTemperature: true, sheathModel: "kinetic" as const } : {}), sheathFlux: P.sheathFlux,
        ...(P.fluxLimiter ? { fluxLimiter: P.fluxLimiter } : {}), ...(P.cxLoss ? { cxLoss: P.cxLoss } : {}), ...(P.frictionalHeating ? { frictionalHeating: true } : {}),
    });
    leg.solveAdaptive({ dt0: 1e-8, maxSteps: o.maxSteps ?? 15000, cycles: 2 });
    if (!leg.u.every(Number.isFinite)) throw new Error("independentStart: a tube did not stay finite");
    return { sf: Array.from(leg.sf), u: Array.from(leg.u) };
  });
  return { version: 2, iteration: 0, legs, fuel: 1e24 * fan.bandArea[fan.sep], leak: 0, farIon: 0, pumpGain: 1 };
}

/** A start state for a different set of tube depths: each new tube's plasma is interpolated (linearly in depth, on the
 * normalised cell faces s / L) between the two old tubes that bracket it (the nearest one outside the old range).
 * Every old tube must have the same cell count. The coupling state is dropped (the gas restarts cold); fuel, leak,
 * far-SOL ions and pump gain carry over. For resolution studies and as a different path to the same fixed point. */
/** Start density of a private-flux tube over the separatrix one: exp(depth / 10 mm), floored at 5%. A start heuristic
 * only (the coupled solve sets the converged state); a steeper 3 mm decay left the -28 mm TCV tube at 1e-4 n_sep and the
 * first coupled solve crawled at dt 2e-6 s (2026-12-06). */
/** The phi where the divertor leg starts (the fan's X-point), for Sol2D legTransport. */
function legFrom(fan: TubeFan): number {
  if (!(fan.phiX > 0 && fan.phiX < 1)) throw new Error("legTransport needs x-point matching (a fan phiX in (0, 1))");
  return fan.phiX;
}

export function pfrStartDensity(depth: number): number {
  return Math.max(Math.exp(depth / 10e-3), 0.05);
}

export function remapDepths(state: EdgeSimState, oldDepths: number[], newDepths: number[], newLengths: number[]): EdgeSimState {
  if (state.legs.length !== oldDepths.length) throw new Error("remapDepths: state and old depths differ in length");
  const n0 = state.legs[0].sf.length;
  if (state.legs.some((l) => l.sf.length !== n0)) throw new Error("remapDepths: old tubes differ in cell count");
  const legs = newDepths.map((d, k) => {
    let i = 0;
    while (i < oldDepths.length - 2 && oldDepths[i + 1] < d) i++;
    const w = oldDepths.length === 1 ? 0 : Math.min(1, Math.max(0, (d - oldDepths[i]) / (oldDepths[i + 1] - oldDepths[i])));
    const a = state.legs[i], b = state.legs[Math.min(i + 1, oldDepths.length - 1)];
    const La = a.sf[n0 - 1], Lb = b.sf[n0 - 1], L = newLengths[k];
    const sf = a.sf.map((x, j) => L * ((1 - w) * (x / La) + w * (b.sf[j] / Lb)));
    sf[0] = 0; sf[n0 - 1] = L;
    const u = a.u.map((x, j) => (1 - w) * x + w * b.u[j]);
    // A private-flux tube (depth < 0) outside an all-SOL old fan: the separatrix tube's plasma, density x pfrStartDensity
    // and temperatures halved (the PFR has no upstream power; the coupled solve takes it from there).
    if (d < 0 && oldDepths[0] > 0) {
      const f = pfrStartDensity(d), nv = u.length / (sf.length - 1);
      for (let j = 0; j < u.length; j++) { const v = j % nv; u[j] *= v === 2 || v === 4 ? 0.5 * f : f; }
    }
    return { sf, u };
  });
  return { version: 2, iteration: 0, legs, fuel: state.fuel, leak: state.leak, farIon: state.farIon, pumpGain: state.pumpGain };
}

/** Cumulative deposit weight along a traced tube for coreDeposit "separatrix-flux": W(s) = int_0^s R^2 B_p^2 / B ds
 * (trapezoid on the trace points, linear between them). */
export function separatrixFluxWeight(T: { L: ArrayLike<number>; R: ArrayLike<number>; Bp: ArrayLike<number>; B: ArrayLike<number> }): (s: number) => number {
  const n = T.L.length, W = new Float64Array(n), f = (k: number) => (T.R[k] ** 2 * T.Bp[k] ** 2) / T.B[k];
  for (let k = 1; k < n; k++) W[k] = W[k - 1] + 0.5 * (f(k) + f(k - 1)) * (T.L[k] - T.L[k - 1]);
  return (s: number) => interp(T.L, W, s);
}

function interp(xs: ArrayLike<number>, ys: ArrayLike<number>, x: number): number {
  const n = xs.length;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[n - 1]) return ys[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
  return ys[lo] + ((x - xs[lo]) / (xs[hi] - xs[lo])) * (ys[hi] - ys[lo]);
}

/** Parallel connection length (m, OMP -> wall in the fan's direction) of the field line midway between the fan's outer
 * band edge and the first wall at the outboard midplane: the wall-limited shadow the far boundary stands for. */
export function shadowConnectionLength(eq: Equilibrium, wall: { R: number[]; Z: number[] }, fan: TubeFan, direction: 1 | -1): number {
  const Z0 = eq.axis.Z, Rs = fan.Rsep, edge = fan.edges[fan.edges.length - 1];
  let Rw = Infinity;
  for (let i = 0; i + 1 < wall.R.length; i++) {
    const a = wall.Z[i] - Z0, b = wall.Z[i + 1] - Z0;
    if (a * b > 0 || a === b) continue;
    const R = wall.R[i] + (-a / (b - a)) * (wall.R[i + 1] - wall.R[i]);
    if (R > Rs + edge && R < Rw) Rw = R;
  }
  if (!Number.isFinite(Rw)) throw new Error("shadowConnectionLength: no wall outboard of the fan at the midplane");
  const d = 0.5 * (edge + (Rw - Rs));
  return buildSolTubes(eq, [d], direction)[0].length;
}
