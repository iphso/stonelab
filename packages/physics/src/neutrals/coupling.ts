/** 1-D plasma flux tubes coupled to the 2-D diffusive neutral model (the SOLPS split: fluid plasma
 * along field lines, neutrals on the poloidal plane), iterated to self-consistency.
 *
 * Mapping (conservative by construction): each tube cell belongs to the grid cell containing its
 * centre. The 2-D loss rate of a grid cell is the plasma volume-weighted ionisation rate of the tube
 * cells inside it, k_c = sum_p (n_e <sv>_iz)_p V_p / V_c, and every tube cell sees its grid cell's
 * neutral density -- so the 2-D ionisation sink and the tubes' ionisation source are the same sum.
 * Sources: each tube's recycled target flux R Gamma_t A_t at its strike point, and recombination
 * where it happens. Volumes and fluxes are per radian of toroidal angle: a tube's perpendicular
 * cross-section is A(s) = dPsi / B(s) (dPsi: the poloidal flux it carries, Wb/rad).
 *
 * Molecules (optional): a second 2-D field for D2, mapped the same way. A fraction of the recycled
 * flux leaves the target as molecules (two nuclei each), and atoms the wall absorbs but does not
 * pump recombine into molecules there (wallRecombination). Molecules are destroyed by the plasma
 * through the reduced AMJUEL model (atomic/amjuel.ts); the atoms they release are a source in the
 * atom solve, their ion production / MAR act on the tubes (Leg1D `molecules`). The two fields are
 * coupled through the Picard iteration (wall recombination lags one iteration).
 *
 * Exchange mode (`exchange: true`, tubes with a `width`): for plasmas thinner than a grid cell
 * whose recycling layer (~ a neutral mean free path, mm on ARC) the grid cannot resolve. Each tube
 * keeps its own 1-D neutrals and target recycling; neutrals cross its sides at the rate
 * nu_x = v_n / width(s) in both directions (Leg1D neutralEscape with the 2-D density as the per-cell
 * background). The 2-D model sees each tube cell as a source nu_x n_tube V and an absorber of rate
 * nu_x V / V_c -- the same term, so particles are conserved exactly -- and the tube plasma's own
 * ionisation is NOT a 2-D sink (neutrals inside the tube are the tube's). A transparent tube
 * (nu_x >> ionisation) reduces to the pinned coupling; an opaque one keeps its recycling layer. */
import { type MolecularRates } from "../atomic/amjuel";
import { E_CHARGE } from "../plasma/formulary";
import { type Leg1D } from "../edge/leg1d";
import { type NeutralGrid2D, type NeutralSolution } from "./diffusion2d";
import { solveKinetic, type KineticInput, type KineticSolution } from "./kinetic";
import { recyclingSplit, type ReflectionTable } from "./reflection";

export interface CoupledTube {
  leg: Leg1D;
  /** (R, Z) of the field line at parallel distance s (m). */
  path: (s: number) => { R: number; Z: number };
  /** |B| at s (T) and the poloidal flux the tube carries (Wb/rad). */
  B: (s: number) => number;
  dPsi: number;
  /** Exchange mode: the distance a neutral crosses to leave the tube sideways at s (m), e.g. its
   * poloidal width dPsi / (R B_p). */
  width?: (s: number) => number;
}

export interface CouplingOptions {
  recycling?: number;
  /** Where sideRecycle (plasma lost through the outer tube's far boundary) re-enters as atoms: "wall" =
   * the last in-vessel grid cell marching outward from the tube, normal to it (the far-SOL plasma decays onto
   * the first wall); "tube" = the tube cell's own grid cell (legacy: put the main-chamber recycling right
   * at the separatrix and inflated the core leak ~3x, audit 2026-11-15). Default "wall". */
  sideRecycleAt?: "wall" | "tube";
  neutralTemp?: number;
  /** Free-streaming cap on the neutral mean free path (m): D <= vbar lambdaMax / 3. */
  lambdaMax?: number;
  albedo?: (R: number, Z: number) => number;
  /** Log-space under-relaxation of the neutral field between iterations (0..1). */
  relax?: number;
  /** Anderson acceleration depth for the background (log-space) fixed-point iteration (0 = plain
   * relaxed Picard). The tube <-> background loop recirculates ~95% of the neutrals in a baffled
   * divertor, so its gain is close to 1 and Picard crawls; Anderson mixing (with \`relax\` as the
   * base mixing) extrapolates along the slow mode. Steps are capped at \`andersonCap\` in ln n. */
  anderson?: number;
  andersonCap?: number;
  /** The tubes' exchange backgrounds were restored from a converged state: relax iteration 1 too
   * instead of jumping straight to the cold 2-D solution. */
  warm?: boolean;
  /** Loss rate (1/s) from plasma not represented by the tubes, e.g. the confined plasma inside
   * the separatrix (core fuelling). A floor of 1e-3 1/s everywhere keeps isolated vessel pockets
   * from making the problem singular (negligible against any real loss). */
  backgroundLoss?: (R: number, Z: number) => number;
  /** Two-scale coupling through the tubes' sides (see the header); needs every tube's width. */
  exchange?: boolean;
  /** Exchange mode where the plasma solver itself moves neutrals between adjacent tubes, implicitly
   * (Sol2D with neutrals: true; tubes ordered from the separatrix outward): only the innermost tube's
   * inner side and the outermost tube's outer side exchange with the 2-D field, at half the tube's
   * v_n / width each; interior tubes have no 2-D exchange. Without it every tube sees the 2-D cell
   * average, which on ARC (2 cm cells, ~0.3 mm tubes, mm recycling layer) dilutes the neighbours' gas
   * ~100x and drains every tube sideways. (The lagged tube-to-tube "neighbours" mode was removed
   * 2026-11-24: Sol2D does the same implicitly.) */
  implicitNeighbours?: boolean;
  /** How a tube cell meets the grid:
   *   "centre"    (legacy) the one grid cell containing the cell centre takes all of it.
   *   "footprint" the tube cell's real extent in the poloidal plane (its poloidal width dPsi / (R B_p) across, its
   *               poloidal length along) is sampled and shared among the grid cells it covers (weights ~ R, sum 1).
   * With "centre", a gas grid finer than the fan's real width (~1 cm at the SPARC target, tubes 0.2-2 mm apart) sees
   * the plasma only on the tubes' centre lines: the fan becomes porous to the 2-D gas, and the pumped flux and the
   * core leak never converge with the gas cell size (2026-11-28: frozen SPARC plasma, 10 -> 1.25 mm cells, pumped
   * 1.70 -> 1.26e21 /s, core leak 0.92 -> 2.53e22 /s). Default "centre". */
  mapping?: "centre" | "footprint";
  /** Side recycling ("wall" mode): open cells where the outward march from the outer tube stops, as if solid (e.g.
   * pump plena: the far-SOL plasma reaches the vessel's plasma-facing wall, not the inside of a pump duct behind its
   * neck). Without it, on SPARC rays from the leg ran up through the plenum neck and deposited ~1e21 /s, about the
   * whole pumped flux, inside the plenum, a share that fell with the gas cell size (2026-11-28). */
  sideRecycleStop?: (R: number, Z: number) => boolean;
  /** Kinetic (Monte Carlo) atoms instead of the diffusive 2-D atom field (neutrals/kinetic.ts), pinned mode only (not
   * `exchange`): the plasma is mapped onto the gas grid through the same footprints (ionisation, CX at T_i, T_i, the
   * parallel flow and b), and the tubes get back the atom density plus the atoms' own temperature and parallel
   * velocity per cell (Leg1D neutralPin temp / vpar). Use a gas grid that resolves the fan. Runs in cutoff mode (no
   * roulette) with a fixed seed: the Monte Carlo is then a deterministic function of the plasma, the coupled iteration
   * has a fixed point, and the particle hand-off is exact; the statistical error is the spread over seeds. */
  kinetic?: {
    histories: number;
    seed?: number;
    /** Wall re-emission of returned atoms. Default: thermal at neutralTemp (an absorbed atom comes back as D2 that
     * dissociates into Franck-Condon atoms, the fluid model's picture). "keep" re-emits with the atom's own energy, which
     * lets hot CX atoms bounce off the walls without loss (an upper bound; TRIM-like reflection R_N, R_E is to come). */
    wall?: KineticInput["wall"];
    /** Cutoff weight fraction (default 1e-12). */
    cutoff?: number;
    /** Toroidal direction of b (+1 / -1; default +1): sets the sign of b_phi in the parallel projections. */
    bPhiSign?: number;
  };
  molecules?: {
    rates: MolecularRates;
    /** Fraction of recycled nuclei leaving the target as molecules (default 1). */
    fraction?: number;
    /** Of the atoms a wall face absorbs and does not pump, the fraction re-emitted as molecules
     * (default 1; the rest of the albedo reflects as atoms). */
    wallRecombination?: number;
    /** Molecule temperature (eV) for transport: AMJUEL's fits assume 0.1 eV. */
    temp?: number;
    /** Wall albedo seen by molecules (default: the atoms' \`albedo\`). A pump defined by a volumetric speed S
     * needs its own: 1 - a = S / (A vbar_D2 / 4). */
    albedo?: (R: number, Z: number) => number;
  };
  /** Target recycling from the reflection coefficients R_N, R_E (neutrals/reflection.ts) of each tube's impact energy
   * E0 = 2 T_i + 3 T_e, updated from the plasma at every step() (relaxed by relax, default 0.5) and checked as a lag
   * by the caller (reflectionLag). Default off: one fixed molecules.fraction and atoms at neutralTemp.
   * split: per-tube D2 share fMol = 1 - R_N in place of molecules.fraction (needs molecules; exchange mode sets the
   *   tube's own atom recycling to R (1 - fMol), as it does for the fixed fraction).
   * atomEnergy: the tube's recycled atoms at T = R_N min(2/3 (R_E/R_N) E0, T_i) + (1 - R_N) neutralTemp (Leg1D
   *   atomEnergyTemp: energy terms and parallel diffusivity; the side escape keeps neutralTemp). Not with kinetic atoms,
   *   whose own temperature is already pinned per cell. The reflected atoms' energy is not taken off the target's
   *   deposited power (a bracket, not a conservative reflection model). */
  reflection?: { table: ReflectionTable; split?: boolean; atomEnergy?: boolean; relax?: number };
}

export interface MoleculeReport {
  /** Molecules per radian per second: from the target, from wall recombination, destroyed by the
   * plasma, pumped. Atoms released by the molecules and ions they make (net). */
  fromTarget: number; fromWall: number; destroyed: number; pumped: number; atomsReleased: number; ionsMade: number;
  /** Molecules destroyed by the background loss (core / far SOL), per radian per second. */
  backgroundDestroyed: number;
  /** Lagged wall-recombination source: sum |new - used| / sum used over the grid cells (0 at the fixed point). The
   * D2 the walls emit in this solve came from the PREVIOUS atom solve. */
  wallLag: number;
  /** Destruction-weighted mean |ln(n_D2,2-D / n_D2,tube)| over the tube cells, with the tubes' density as the plasma
   * solve just used it (relaxed, times the rescale factor): the molecule part of the fixed-point residual. Set by
   * step(); NaN before the tubes hold a molecule density. */
  tubeMismatch: number;
  neutral: NeutralSolution;
}

/** Everything TubeNeutralCoupling carries between iterations beyond the tubes' plasma state (which the caller saves):
 * the per-cell backgrounds / pins / molecule densities, the lagged molecule wall source, the molecule rescale
 * references and the Anderson history. Restoring it onto tubes with the same cell faces reproduces the next
 * iteration exactly. */
export interface CouplingState {
  version: 1;
  iteration: number;
  molPrimed: boolean;
  molRefFlux: number[];
  wallMolecules: number[];
  aaX: number[][];
  aaF: number[][];
  tubes: { background?: number[]; pin?: number[]; molecules?: number[]; scale?: number; pinTemp?: number[]; pinVpar?: number[] }[];
  /** Per-tube recycling in use with reflection (D2 share; recycled-atom temperature, eV). */
  reflection?: { fMol: number[]; atomTemp: number[] };
}

/** An asynchronous Monte Carlo for kinetic mode, e.g. (g, inp) => gpuKinetic.solve(inp) (kinetic-gpu.ts). */
export type KineticSolver = (grid: NeutralGrid2D, input: KineticInput) => Promise<KineticSolution>;

export interface CouplingReport {
  iteration: number;
  /** Largest relative change of the neutral density seen by the tubes (ionisation-weighted). */
  change: number;
  /** Fixed-point residual |target/background - 1| before this update (ionisation-weighted). */
  residual?: number;
  /** The same residual per tube. */
  residualByTube?: number[];
  /** Global particle count per radian (s^-1): recycled + recombined in = ionised + wall/pump out. */
  recycled: number; recombined: number; ionised2D: number; ionisedTubes: number; wall: number;
  targetFluxes: number[];
  /** Exchange mode: neutrals leaving the tubes into the 2-D field and entering them from it (s^-1/rad). exchangeIn is
   * what the 2-D field loses to the tubes (its density); exchangeInTubes what the tubes take in (their lagged
   * backgrounds) -- equal at the fixed point. */
  exchangeOut?: number; exchangeIn?: number; exchangeInTubes?: number; sideRecycled?: number;
  neutral: NeutralSolution;
  molecules?: MoleculeReport;
}

export class TubeNeutralCoupling {
  readonly grid: NeutralGrid2D;
  readonly tubes: CoupledTube[];
  private readonly o: Required<Omit<CouplingOptions, "albedo" | "molecules" | "exchange" | "implicitNeighbours" | "anderson" | "andersonCap" | "warm" | "mapping" | "sideRecycleStop" | "kinetic" | "reflection">> & Pick<CouplingOptions, "albedo" | "molecules" | "exchange" | "implicitNeighbours" | "anderson" | "andersonCap" | "warm" | "mapping" | "sideRecycleStop" | "kinetic" | "reflection">;
  /** The last kinetic atom solve (kinetic mode only). */
  lastKinetic?: KineticSolution;
  /** stepAsync: captures the Monte Carlo input, then hands back the solver's result. */
  private kineticHook?: (inp: KineticInput) => KineticSolution;
  /** Molecule wall source carried between iterations (atoms recombined on the wall, per grid cell, s^-1/rad). */
  private wallMolecules: Float64Array;
  /** False until the tubes' molecule densities have been set once from a 2-D molecule solve. */
  private molPrimed = false;
  /** Per-tube target flux (per unit upstream area) when the tube D2 densities were last set; see rescaleMolecules. */
  private molRefFlux: number[] = [];
  /** Per-tube D2 share of the target recycling (molecules.fraction, or 1 - R_N with reflection.split). */
  private fMolTube: Float64Array;
  /** Per-tube recycled-atom temperature (eV) with reflection.atomEnergy; else neutralTemp. */
  private atomTempTube: Float64Array;
  private readonly mi: number;
  /** Per tube: grid cell of each tube cell (-1 outside the mask). Read-only outside this class. */
  cellOf: Int32Array[] = [];
  /** Per tube: the grid cells each tube cell covers (CSR: tube cell i owns entries start[i]..start[i+1]) with weights
   * summing to 1 (mapping "centre": its cellOf cell alone). Every tube <-> grid transfer goes through it. */
  foot: { start: Int32Array; cell: Int32Array; w: Float64Array }[] = [];
  /** Weighted mean of a grid field over tube ti's cell i footprint (NaN if the cell maps to no grid cell). */
  footMean(ti: number, i: number, f: ArrayLike<number>): number {
    const F = this.foot[ti];
    if (F.start[i] === F.start[i + 1]) return NaN;
    let x = 0;
    for (let e = F.start[i]; e < F.start[i + 1]; e++) x += F.w[e] * f[F.cell[e]];
    return x;
  }
  /** Add amount x (per radian, e.g. particles/s or rate x volume) to field a over tube ti's cell i footprint, as a
   * density per unit grid-cell volume. */
  private footAdd(ti: number, i: number, a: Float64Array, x: number): void {
    const F = this.foot[ti], g = this.grid;
    for (let e = F.start[i]; e < F.start[i + 1]; e++) { const c = F.cell[e]; a[c] += (F.w[e] * x) / (g.Rc[Math.floor(c / g.nZ)] * g.dR * g.dZ); }
  }
  /** Unit vector along the tube at s, (R, Z, phi) components: the poloidal part from the path, the toroidal part fills
   * the rest (sign given). */
  private bHat(t: CoupledTube, s: number, sign: number): [number, number, number] {
    const h = 1e-3, a = t.path(s - h), b = t.path(s + h);
    let bR = (b.R - a.R) / (2 * h), bZ = (b.Z - a.Z) / (2 * h);
    const p = Math.hypot(bR, bZ);
    if (p > 1) { bR /= p; bZ /= p; }
    return [bR, bZ, sign * Math.sqrt(Math.max(0, 1 - bR * bR - bZ * bZ))];
  }
  private mapped(ti: number, i: number): boolean { const F = this.foot[ti]; return F.start[i + 1] > F.start[i]; }
  private iteration = 0;
  /** Anderson history: iterates x_k and residuals f_k = G(x_k) - x_k (ln background, all tubes). */
  private aaX: Float64Array[] = [];
  private aaF: Float64Array[] = [];
  private kBackground: Float64Array;
  /** Loss rate (1/s) every open grid cell has on top of backgroundLoss, so isolated pockets stay non-singular. A real
   * (small) sink: the ledger counts it. */
  static readonly FLOOR_RATE = 1e-3;

  constructor(grid: NeutralGrid2D, tubes: CoupledTube[], o: CouplingOptions = {}) {
    this.grid = grid;
    this.tubes = tubes;
    this.o = { recycling: 0.99, sideRecycleAt: "wall", neutralTemp: 3, lambdaMax: 0.1, relax: 0.5, backgroundLoss: () => 0, ...o };
    const g = grid;
    this.kBackground = new Float64Array(g.nR * g.nZ);
    this.setBackgroundLoss(this.o.backgroundLoss);
    this.mi = tubes[0].leg.mi;
    // One atom temperature: the tubes' own neutrals (Leg1D) and the 2-D field exchange atoms at v_n(T_n) on both
    // sides; different values would make the hand-off non-conservative and the pressures incomparable.
    for (const [ti, t] of tubes.entries()) if (t.leg.p.neutralTemp !== this.o.neutralTemp) throw new Error(`TubeNeutralCoupling: tube ${ti} has neutralTemp ${t.leg.p.neutralTemp} eV, the coupling ${this.o.neutralTemp} eV`);
    if (tubes.some((t) => t.leg.mi !== this.mi)) throw new Error("TubeNeutralCoupling: every tube needs the same ion mass");
    this.wallMolecules = new Float64Array(g.nR * g.nZ);
    if (o.molecules) for (const t of tubes) {
      if (!t.leg.p.molecules) (t.leg.p as { molecules?: unknown }).molecules = { density: new Float64Array(t.leg.n), rates: o.molecules.rates };
    }
    if (o.kinetic && o.exchange) throw new Error("TubeNeutralCoupling: kinetic atoms need pinned tubes (exchange: false)");
    this.fMolTube = new Float64Array(tubes.length).fill(o.molecules ? (o.molecules.fraction ?? 1) : 0);
    this.atomTempTube = new Float64Array(tubes.length).fill(this.o.neutralTemp);
    if (o.reflection?.split && !o.molecules) throw new Error("TubeNeutralCoupling: reflection.split needs molecules");
    if (o.reflection?.atomEnergy && o.kinetic) throw new Error("TubeNeutralCoupling: reflection.atomEnergy is for fluid atoms (kinetic atoms carry their own temperature)");
    if (o.exchange) {
      // Molecules in exchange mode: the recycled fraction \`fraction\` leaves the target as D2 into the 2-D molecule
      // field at the strike cell (cold gas escapes the mm-wide tubes); the tube keeps (1 - fraction) as its own
      // atom recycling. Tube plasma destroys molecules (a 2-D sink); the atoms and ions they make go to the tube
      // (Leg1D \`molecules\`: sMolAtoms into its neutrals, sMol / MAR into the plasma).
      if (o.molecules) for (const [ti, t] of tubes.entries()) (t.leg.p as { recycling: number }).recycling = this.o.recycling * (1 - this.fMolTube[ti]);
      for (const t of tubes) {
        if (!t.width) throw new Error("TubeNeutralCoupling: exchange mode needs every tube's width");
        if (t.leg.p.neutralPin) throw new Error("TubeNeutralCoupling: exchange mode tubes must not be pinned");
        const ti = tubes.indexOf(t), f = o.implicitNeighbours ? this.edgeFraction(ti) : 1;
        const w = t.width;
        (t.leg.p as { neutralEscape?: unknown }).neutralEscape = { width: f > 0 ? (s: number) => w(s) / f : () => Infinity, background: new Float64Array(t.leg.n) };
      }
    } else for (const t of tubes) {
      if (!t.leg.p.neutralPin) {
        // Start from the tube's own neutral solution (closed tube), then hand neutrals to the 2-D model.
        (t.leg.p as { neutralPin?: { density: Float64Array } }).neutralPin = { density: Float64Array.from({ length: t.leg.n }, (_, i) => t.leg.u[i * t.leg.nv + 3]) };
      }
    }
    this.remap();
  }

  /** Replace the background loss rate (e.g. a far-SOL plasma that follows the outer tube); takes effect next solve. */
  setBackgroundLoss(f: (R: number, Z: number) => number): void {
    const g = this.grid;
    this.o.backgroundLoss = f;
    for (let i = 0; i < g.nR; i++) for (let j = 0; j < g.nZ; j++) this.kBackground[i * g.nZ + j] = TubeNeutralCoupling.FLOOR_RATE + f(g.Rc[i], g.Zc[j]);
  }

  /** Rezone every tube toward its current fronts between coupling iterations (fronts that move tens
   * of metres up a leg otherwise sit in cells sized for a near-target front and move in cell-sized
   * jumps, which puts a noise floor under the fixed-point residual). The plasma state is remapped
   * conservatively by Leg1D.regrid; the neutral background and molecule density are per-cell inputs,
   * interpolated here in ln n at the new centres, and so is the Anderson history. Returns the number of tubes that moved. */
  regridTubes(minMove = 1.5, external?: Float64Array[]): number {
    let moved = 0;
    const interp = (sOld: Float64Array, v: Float64Array, sNew: Float64Array) => {
      const out = new Float64Array(sNew.length); let j = 0;
      for (let i = 0; i < sNew.length; i++) {
        const s = sNew[i];
        while (j < sOld.length - 2 && sOld[j + 1] < s) j++;
        const a = Math.log(Math.max(v[j], 1e8)), b = Math.log(Math.max(v[j + 1], 1e8));
        const w = Math.min(1, Math.max(0, (s - sOld[j]) / (sOld[j + 1] - sOld[j])));
        out[i] = Math.exp(a + w * (b - a));
      }
      return out;
    };
    // Anderson history lives in ln n over the concatenated tube cells: carry it to the new cells too
    // (linear in ln n, i.e. the same interpolation as the backgrounds), so regridding does not reset
    // the acceleration. lin() interpolates a ln-space segment directly.
    const lin = (sOld: Float64Array, v: Float64Array, sNew: Float64Array) => {
      const out = new Float64Array(sNew.length); let j = 0;
      for (let i = 0; i < sNew.length; i++) {
        const s = sNew[i];
        while (j < sOld.length - 2 && sOld[j + 1] < s) j++;
        const w = Math.min(1, Math.max(0, (s - sOld[j]) / (sOld[j + 1] - sOld[j])));
        out[i] = v[j] + w * (v[j + 1] - v[j]);
      }
      return out;
    };
    const hist = [...this.aaX, ...this.aaF];
    const carry = (t: CoupledTube, sOld: Float64Array, off: number) => {
      const n = t.leg.n;
      const esc = t.leg.p.neutralEscape?.background, pin = t.leg.p.neutralPin?.density, md = t.leg.p.molecules?.density;
      for (const arr of [esc, pin, md]) if (arr instanceof Float64Array) arr.set(interp(sOld, arr, t.leg.sc));
      const kp = t.leg.p.neutralPin; // kinetic per-cell temperature (ln) and parallel velocity (linear)
      if (kp?.temp && kp.temp.length === sOld.length) kp.temp = interp(sOld, kp.temp, t.leg.sc);
      if (kp?.vpar && kp.vpar.length === sOld.length) kp.vpar = lin(sOld, kp.vpar, t.leg.sc);
      for (const h of hist) if (h.length >= off + n) h.set(lin(sOld, h.subarray(off, off + n), t.leg.sc), off);
    };
    let off = 0;
    if (external) {
      this.tubes.forEach((t, ti) => { carry(t, external[ti], off); off += t.leg.n; });
      this.remap();
      return this.tubes.length;
    }
    for (const t of this.tubes) {
      const sOld = Float64Array.from(t.leg.sc);
      if (t.leg.regrid({ minMove }) >= minMove) { moved++; carry(t, sOld, off); }
      off += t.leg.n;
    }
    if (moved) this.remap();
    return moved;
  }

  /** The tubes were regridded elsewhere (e.g. Sol2D.regrid, via its onRegrid hook): carry the
   * per-cell inputs (backgrounds, pins, molecules, Anderson history) to the new cells and remap
   * tube cells to grid cells. Without this the inputs stay on the old cell indices. */
  tubesRegridded(sOld: Float64Array[]): void { this.regridTubes(0, sOld); }

  /** Recompute each tube cell's grid cell (after a tube regrid). A tube cell whose containing grid
   * cell lies outside the wall mask (the plasma runs within half a grid cell of the wall -- on
   * shallow-pitch legs like ARC's the last metres of every tube do) is mapped to the nearest
   * in-vessel cell within `snapCells`; without this, recycling there was dropped and the
   * near-target plasma saw no neutrals at all. */
  remap(snapCells = 3): void {
    const g = this.grid;
    this.unmapped = 0; this.snapped = 0;
    this.snapStats = this.tubes.map(() => ({ count: 0, maxDist: 0, first: -1 }));
    this.cellOf = this.tubes.map((t, ti) => Int32Array.from(t.leg.sc, (s, ci) => {
      const p = t.path(s), c = g.cellAt(p.R, p.Z);
      if (c >= 0 && g.index[c] >= 0) return c;
      const fi = (p.R - g.Rc[0]) / g.dR, fj = (p.Z - g.Zc[0]) / g.dZ;
      let best = -1, bd = Infinity;
      const i0 = Math.round(fi), j0 = Math.round(fj);
      for (let i = i0 - snapCells; i <= i0 + snapCells; i++) for (let j = j0 - snapCells; j <= j0 + snapCells; j++) {
        if (i < 0 || j < 0 || i >= g.nR || j >= g.nZ || g.index[i * g.nZ + j] < 0) continue;
        const d = (i - fi) ** 2 + (j - fj) ** 2;
        if (d < bd) { bd = d; best = i * g.nZ + j; }
      }
      if (best < 0) this.unmapped++;
      else {
        this.snapped++;
        const st = this.snapStats[ti];
        st.count++; st.maxDist = Math.max(st.maxDist, Math.sqrt(bd) * Math.min(g.dR, g.dZ));
        if (st.first < 0) st.first = ci;
      }
      return best;
    }));
    this.computeWallCells();
    this.foot = this.tubes.map((t, ti) => this.o.mapping === "footprint" ? this.footprint(t, this.cellOf[ti]) : {
      start: Int32Array.from({ length: t.leg.n + 1 }, (_, i) => { let k = 0; for (let j = 0; j < i; j++) if (this.cellOf[ti][j] >= 0) k++; return k; }),
      cell: Int32Array.from(Array.from(this.cellOf[ti]).filter((c) => c >= 0)), w: Float64Array.from(Array.from(this.cellOf[ti]).filter((c) => c >= 0), () => 1),
    });
  }

  /** Footprint of every cell of tube t: sample points along the cell (following the field line's poloidal path) and
   * across its poloidal width, at about half a grid cell spacing; open grid cells take shares ~ R of the samples.
   * A cell none of whose samples is in the open vessel keeps its (snapped) centre cell. */
  private footprint(t: CoupledTube, centre: Int32Array): { start: Int32Array; cell: Int32Array; w: Float64Array } {
    const g = this.grid, leg = t.leg, L = leg.p.length, h = 0.5 * Math.min(g.dR, g.dZ);
    const start = new Int32Array(leg.n + 1), cells: number[] = [], ws: number[] = [];
    for (let i = 0; i < leg.n; i++) {
      const s0 = leg.sf[i], s1 = leg.sf[i + 1], a = t.path(s0), b = t.path(s1);
      const nl = Math.min(64, Math.max(1, Math.ceil(Math.hypot(b.R - a.R, b.Z - a.Z) / h)));
      const wd = t.width ? t.width(leg.sc[i]) : 0, na = Math.min(64, Math.max(1, Math.ceil(wd / h)));
      const acc = new Map<number, number>();
      for (let p = 0; p < nl; p++) {
        const s = s0 + ((p + 0.5) / nl) * (s1 - s0), q = t.path(s), e = Math.max((s1 - s0) / (2 * nl), 1e-4);
        const q1 = t.path(Math.max(0, s - e)), q2 = t.path(Math.min(L, s + e));
        let tR = q2.R - q1.R, tZ = q2.Z - q1.Z, m = Math.hypot(tR, tZ);
        if (!(m > 0)) { tR = b.R - a.R; tZ = b.Z - a.Z; m = Math.hypot(tR, tZ); }
        const nR = m > 0 ? -tZ / m : 0, nZ = m > 0 ? tR / m : 0;
        for (let k = 0; k < na; k++) {
          const off = ((k + 0.5) / na - 0.5) * wd, R = q.R + off * nR, Z = q.Z + off * nZ, c = g.cellAt(R, Z);
          if (c >= 0 && g.index[c] >= 0) acc.set(c, (acc.get(c) ?? 0) + R);
        }
      }
      if (!acc.size && centre[i] >= 0) acc.set(centre[i], 1);
      let tot = 0;
      for (const v of acc.values()) tot += v;
      for (const [c, v] of acc) { cells.push(c); ws.push(v / tot); }
      start[i + 1] = cells.length;
    }
    return { start, cell: Int32Array.from(cells), w: Float64Array.from(ws) };
  }
  /** Per tube, per cell: plasma lost sideways to a material surface (m^-3 s^-1, e.g. Sol2D's far-boundary
   * loss on the outermost tube), recycled (x recycling) as atoms into that cell's grid cell. */
  sideRecycle: (Float64Array | undefined)[] = [];
  /** Tube cells with no in-vessel grid cell within reach after remap (should be 0). */
  unmapped = 0;
  /** Tube cells whose own position is outside the open vessel (wall mask or a baffle) and were snapped to
   * a nearby open cell. Near-target cells on shallow legs are expected; cells far above the target mean a
   * tube passes through solid structure. */
  snapped = 0;
  /** Per tube: snapped cells, the largest snap distance (m, approximate: grid-index distance x the smaller cell side),
   * and the first snapped cell index. */
  snapStats: { count: number; maxDist: number; first: number }[] = [];
  /** Per tube cell of the outermost tube: the wall grid cell sideRecycle deposits into ("wall" mode). */
  wallCellOf: Int32Array = new Int32Array(0);

  private computeWallCells(): void {
    const g = this.grid, nT = this.tubes.length, t = this.tubes[nT - 1], inner = this.tubes[0];
    const stop = this.o.sideRecycleStop;
    const open = (R: number, Z: number) => { const c = g.cellAt(R, Z); return c >= 0 && g.index[c] >= 0 && !stop?.(g.Rc[Math.floor(c / g.nZ)], g.Zc[c % g.nZ]) ? c : -1; };
    const h = 0.5 * Math.min(g.dR, g.dZ), L = t.leg.p.length;
    this.wallCellOf = Int32Array.from(t.leg.sc, (s, i) => {
      const own = this.cellOf[nT - 1][i];
      const p = t.path(s), a = t.path(Math.max(0, s - 0.5)), b = t.path(Math.min(L, s + 0.5));
      let nR = -(b.Z - a.Z), nZ = b.R - a.R; const m = Math.hypot(nR, nZ);
      if (!(m > 0)) return own;
      nR /= m; nZ /= m;
      // Outward = away from the separatrix tube (phi-aligned cell i of tube 0).
      const q = inner.path(Math.min(inner.leg.p.length, inner.leg.sc[Math.min(i, inner.leg.n - 1)]));
      if ((p.R - q.R) * nR + (p.Z - q.Z) * nZ < 0) { nR = -nR; nZ = -nZ; }
      let last = own;
      for (let k = 1; k < 4000; k++) { const c = open(p.R + k * h * nR, p.Z + k * h * nZ); if (c < 0) break; last = c; }
      return last;
    });
  }
  /** Volume (m^3 per radian) of cell i of tube ti, from the tube's own area profile: dPsi / B(0) x A_i ds_i / A_f(0).
   * Every tube <-> 2-D transfer uses this, so the 2-D side and the tube's own balance see the same volume (the
   * former dPsi / B(s_i) ds_i differed from the tube's by up to 3e-5 through interpolation). */
  cellVolume(ti: number, i: number): number {
    const t = this.tubes[ti], l = t.leg;
    return ((t.dPsi / t.B(0)) * l.Ac[i] * l.ds[i]) / l.Af[0];
  }
  /** Area (m^2 per radian) of face k of tube ti (k = n: the target), consistent with cellVolume. */
  faceArea(ti: number, k: number): number {
    const t = this.tubes[ti], l = t.leg;
    return ((t.dPsi / t.B(0)) * l.Af[k]) / l.Af[0];
  }

  /** Fraction of tube ti's side exchange that goes to the 2-D field (1 without neighbours). */
  private edgeFraction(ti: number): number {
    if (!this.o.implicitNeighbours) return 1;
    const last = this.tubes.length - 1;
    return (ti === 0 ? 0.5 : 0) + (ti === last ? 0.5 : 0);
  }

  /** Solve the 2-D neutrals for the current plasma; returns the solution and the tube totals. */
  /** commit = false: evaluate only (the lagged molecule wall source is not advanced), e.g. for a ledger snapshot. */
  solveNeutrals(o: { commit?: boolean } = {}): { sol: NeutralSolution; recycled: number; recombined: number; ionisedTubes: number; targetFluxes: number[]; mol?: MoleculeReport; exchangeOut: number; exchangeIn: number; exchangeInTubes: number; sideRecycled: number; kinetic?: KineticSolution } {
    const g = this.grid, nC = g.nR * g.nZ;
    const k = Float64Array.from(this.kBackground), nu = new Float64Array(nC), S = new Float64Array(nC);
    const Vc = (c: number) => g.Rc[Math.floor(c / g.nZ)] * g.dR * g.dZ;
    const H = this.tubes[0].leg.p.hydrogen;
    let recycled = 0, recombined = 0, ionisedTubes = 0, exchangeOut = 0, exchangeIn = 0, exchangeInTubes = 0, sideRecycled = 0, molTarget = 0;
    const ex = !!this.o.exchange, vn = Math.sqrt((this.o.neutralTemp * E_CHARGE) / this.mi);
    const targetFluxes: number[] = [];
    const M = this.o.molecules;
    const Sm = new Float64Array(nC), km = Float64Array.from(this.kBackground), num = new Float64Array(nC);
    // Kinetic mode: per grid cell, tube ionisation and CX frequencies, and plasma-volume-weighted T_i, flow, b; source
    // temperature as a source-weighted mean (recycled atoms at neutralTemp, recombined at T_i).
    const K = this.o.kinetic;
    const kIz = K ? new Float64Array(nC) : undefined, kCx = K ? new Float64Array(nC) : undefined, kV = K ? new Float64Array(nC) : undefined;
    const kTi = K ? new Float64Array(nC) : undefined, kU = K ? new Float64Array(nC) : undefined, kST = K ? new Float64Array(nC) : undefined;
    const kbR = K ? new Float64Array(nC) : undefined, kbZ = K ? new Float64Array(nC) : undefined, kbP = K ? new Float64Array(nC) : undefined;
    this.tubes.forEach((t, ti) => {
      const leg = t.leg, P = leg.profile(), N = leg.n, cells = this.cellOf[ti];
      for (let i = 0; i < N; i++) {
        if (!this.mapped(ti, i)) continue;
        const Te = Math.max(P.T[i], 0.05), ne = P.n[i];
        const V = this.cellVolume(ti, i);
        this.footAdd(ti, i, nu, ne * (H.ionisation.at(Te, ne) + H.chargeExchange.at(Te, ne)) * V);
        ionisedTubes += P.sIz[i] * V;
        if (ex) {
          // Exchange through the tube's sides: the tube's neutrals are a source, the tube an absorber.
          const nux = (this.edgeFraction(ti) * vn) / t.width!(leg.sc[i]);
          if (nux > 0) { this.footAdd(ti, i, S, nux * P.nn[i] * V); this.footAdd(ti, i, k, nux * V); }
          exchangeOut += nux * P.nn[i] * V;
          const bgv = leg.p.neutralEscape?.background;
          exchangeInTubes += nux * (bgv instanceof Float64Array ? bgv[i] : (bgv ?? 0)) * V; // what the tube takes in (its lagged background)
          if (M) {
            const mc = M.rates.at(Te, ne);
            this.footAdd(ti, i, km, ne * mc.destroy * V);
            this.footAdd(ti, i, num, ne * mc.destroy * V);
          }
          continue;
        }
        this.footAdd(ti, i, k, ne * H.ionisation.at(Te, ne) * V);
        this.footAdd(ti, i, S, P.sRec[i] * V);
        recombined += P.sRec[i] * V;
        if (K) {
          const Ti = Math.max(P.Ti[i], 0.05), b = this.bHat(t, leg.sc[i], K.bPhiSign ?? 1);
          this.footAdd(ti, i, kIz!, ne * H.ionisation.at(Te, ne) * V);
          this.footAdd(ti, i, kCx!, ne * H.chargeExchange.at(Ti, ne) * V); // Leg1D's rCx: n nn <sv>_cx(T_i)
          this.footAdd(ti, i, kV!, V); this.footAdd(ti, i, kTi!, Ti * V); this.footAdd(ti, i, kU!, P.v[i] * V);
          this.footAdd(ti, i, kbR!, b[0] * V); this.footAdd(ti, i, kbZ!, b[1] * V); this.footAdd(ti, i, kbP!, b[2] * V);
          this.footAdd(ti, i, kST!, Ti * P.sRec[i] * V);
        }
        if (M) {
          const mc = M.rates.at(Te, ne);
          this.footAdd(ti, i, km, ne * mc.destroy * V);
          this.footAdd(ti, i, num, ne * mc.destroy * V);
        }
      }
      const side = this.sideRecycle[ti];
      if (side) for (let i = 0; i < N; i++) {
        const c = this.o.sideRecycleAt === "wall" && ti === this.tubes.length - 1 && this.wallCellOf.length === N ? this.wallCellOf[i] : cells[i];
        if (c < 0 || !(side[i] > 0)) continue;
        const x = this.o.recycling * side[i] * this.cellVolume(ti, i);
        S[c] += x / Vc(c); recycled += x; sideRecycled += x;
        if (K) kST![c] += (this.o.neutralTemp * x) / Vc(c);
      }
      // Recycled flux at the strike point (1 mm in front of the target, inside the vessel).
      const d = leg.diagnostics();
      const At = this.faceArea(ti, N);
      const rec = this.o.recycling * d.targetFlux * At;
      targetFluxes.push(d.targetFlux * At);
      // Strike point: the grid cell of the last tube cell (snapped into the vessel by remap).
      const c = cells[N - 1], fMol = this.fMolTube[ti];
      if (ex) { recycled += rec; if (M && c >= 0) { Sm[c] += (0.5 * fMol * rec) / Vc(c); molTarget += 0.5 * fMol * rec; } } // atoms recycled inside the tube; D2 into the 2-D field
      else if (c >= 0) { S[c] += ((1 - fMol) * rec) / Vc(c); Sm[c] += (0.5 * fMol * rec) / Vc(c); recycled += rec; molTarget += 0.5 * fMol * rec; if (K) kST![c] += (this.o.neutralTemp * (1 - fMol) * rec) / Vc(c); }
    });
    let mol: MoleculeReport | undefined;
    if (M) {
      // Molecules: target + wall recombination (from the previous atom solve), destroyed by the plasma.
      let fromWall = 0;
      for (let c = 0; c < nC; c++) if (this.wallMolecules[c] > 0) { Sm[c] += this.wallMolecules[c] / Vc(c); fromWall += this.wallMolecules[c]; }
      const Tm = M.temp ?? 0.1, mm = 2 * this.mi;
      const vth2m = (Tm * E_CHARGE) / mm;
      const Dm = Float64Array.from(num, (x) => vth2m / (x + Math.sqrt(vth2m) / this.o.lambdaMax));
      const msol = g.solve({ D: Dm, k: km, S: Sm, vbar: Math.sqrt((8 * Tm * E_CHARGE) / (Math.PI * mm)), albedo: M.albedo ?? this.o.albedo });
      // Atoms released (and ions made) by molecule destruction in each tube cell.
      let atomsReleased = 0, ionsMade = 0, destroyed = 0;
      this.tubes.forEach((t, ti) => {
        const leg = t.leg, P = leg.profile();
        for (let i = 0; i < leg.n; i++) {
          if (!this.mapped(ti, i)) continue;
          const Te = Math.max(P.T[i], 0.05), ne = P.n[i];
          const V = this.cellVolume(ti, i);
          const mc = M.rates.at(Te, ne), x = ne * this.footMean(ti, i, msol.n) * V;
          if (!ex) this.footAdd(ti, i, S, x * mc.atoms); // exchange: the tube's own neutrals receive them (Leg1D)
          if (!ex && K) this.footAdd(ti, i, kST!, this.o.neutralTemp * x * mc.atoms); // Franck-Condon atoms
          atomsReleased += x * mc.atoms; ionsMade += x * mc.ions; destroyed += x * mc.destroy;
        }
      });
      const fromTarget = molTarget;
      let bgDestroyed = 0;
      for (let c = 0; c < nC; c++) if (g.index[c] >= 0) bgDestroyed += this.kBackground[c] * msol.n[c] * Vc(c);
      mol = { fromTarget, fromWall, destroyed, pumped: msol.balance.wall, atomsReleased, ionsMade, backgroundDestroyed: bgDestroyed, wallLag: NaN, tubeMismatch: NaN, neutral: msol };
    }
    const vbar = Math.sqrt((8 * this.o.neutralTemp * E_CHARGE) / (Math.PI * this.mi));
    const vth2 = (this.o.neutralTemp * E_CHARGE) / this.mi;
    const D = Float64Array.from(nu, (x) => vth2 / (x + Math.sqrt(vth2) / this.o.lambdaMax));
    let albedo = this.o.albedo, returnFraction: ((R: number, Z: number) => number) | undefined;
    if (M) {
      // Atoms: the albedo is what the wall does not pump; of that, wallRecombination comes back as molecules.
      const wr = M.wallRecombination ?? 1, a0 = this.o.albedo ?? (() => 1);
      albedo = (R, Z) => a0(R, Z) * (1 - wr);
      returnFraction = (R, Z) => { const a = a0(R, Z), abs = 1 - a * (1 - wr); return abs > 0 ? (a * wr) / abs : 0; };
    }
    let sol: NeutralSolution, kinetic: KineticSolution | undefined;
    if (K) {
      const Ts = new Float64Array(nC), Ti = new Float64Array(nC).fill(0.05), up = new Float64Array(nC), bR = new Float64Array(nC), bZ = new Float64Array(nC), bP = new Float64Array(nC).fill(1);
      for (let c = 0; c < nC; c++) {
        Ts[c] = S[c] > 0 ? kST![c] / S[c] : this.o.neutralTemp;
        if (kV![c] > 0) {
          Ti[c] = kTi![c] / kV![c]; up[c] = kU![c] / kV![c];
          const x = kbR![c], y = kbZ![c], z = kbP![c], nb = Math.hypot(x, y, z);
          if (nb > 0) { bR[c] = x / nb; bZ[c] = y / nb; bP[c] = z / nb; }
        }
      }
      const kLoss = Float64Array.from(this.kBackground); // background (core, far SOL, floor): k less the tubes' ionisation
      const kin: KineticInput = {
        S, sourceTemp: Ts, nuIz: kIz!, nuCx: kCx!, kLoss, Ti, flow: { upar: up, bR, bZ, bPhi: bP }, mass: this.mi, albedo, returnFraction,
        wall: K.wall ?? { kind: "thermal", temp: this.o.neutralTemp }, histories: K.histories, seed: K.seed ?? 12345, rouletteBelow: 0, cutoff: K.cutoff ?? 1e-12,
      };
      const ks = this.kineticHook ? this.kineticHook(kin) : solveKinetic(g, kin);
      this.lastKinetic = kinetic = ks;
      const B = ks.balance;
      // The volumetric loss: ionisation + background (+ the cutoff remainder, <= 1e-12 of the source).
      sol = { n: ks.n, balance: { source: B.source, loss: B.ionised + B.loss + B.truncated, wall: B.pumped, residual: B.residual }, wallFlux: ks.wallFlux, wallReturn: ks.wallReturn };
    } else sol = g.solve({ D, k, S, vbar, albedo, returnFraction });
    if (ex) this.tubes.forEach((t, ti) => {
      const leg = t.leg;
      for (let i = 0; i < leg.n; i++) if (this.mapped(ti, i)) exchangeIn += ((this.edgeFraction(ti) * vn) / t.width!(leg.sc[i])) * this.footMean(ti, i, sol.n) * this.cellVolume(ti, i);
    });
    // Recombined atoms become next iteration's molecule wall source (two atoms per molecule).
    if (M) {
      const next = Float64Array.from(sol.wallReturn, (x) => 0.5 * x);
      let d = 0, u = 0;
      for (let c = 0; c < nC; c++) { d += Math.abs(next[c] - this.wallMolecules[c]); u += this.wallMolecules[c]; }
      mol!.wallLag = u > 0 ? d / u : d > 0 ? Infinity : 0; // Infinity: the walls emitted nothing yet (first solve)
      if (o.commit !== false) this.wallMolecules = next;
    }
    return { sol, recycled, recombined, ionisedTubes, targetFluxes, mol, exchangeOut, exchangeIn, exchangeInTubes, sideRecycled, kinetic };
  }

  /** Next ln-background from the current one (x) and its image (g): relaxed Picard, or Anderson
   * mixing over the last \`anderson\` iterates (type II, regularised normal equations, history reset
   * when the residual grows 2x or the tube grids change size). The first exchange iteration takes g. */
  private mix(x: Float64Array, g: Float64Array): Float64Array {
    const n = x.length, b = this.o.relax, f = new Float64Array(n);
    for (let i = 0; i < n; i++) f[i] = g[i] - x[i];
    if (this.iteration === 1 && this.o.exchange && !this.o.warm) { this.aaX = [x]; this.aaF = [f]; return Float64Array.from(g); }
    const m = this.o.anderson ?? 0;
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = x[i] + b * f[i];
    if (m <= 0) return out;
    const norm = (v: Float64Array) => Math.sqrt(v.reduce((a, y) => a + y * y, 0));
    const prev = this.aaF[this.aaF.length - 1];
    if (!prev || prev.length !== n || norm(f) > 2 * norm(prev)) { this.aaX = []; this.aaF = []; }
    this.aaX.push(x); this.aaF.push(f);
    while (this.aaX.length > m + 1) { this.aaX.shift(); this.aaF.shift(); }
    const h = this.aaX.length - 1;
    if (h >= 1) {
      const dX: Float64Array[] = [], dF: Float64Array[] = [];
      for (let j = 0; j < h; j++) {
        const a = new Float64Array(n), c = new Float64Array(n);
        for (let i = 0; i < n; i++) { a[i] = this.aaX[j + 1][i] - this.aaX[j][i]; c[i] = this.aaF[j + 1][i] - this.aaF[j][i]; }
        dX.push(a); dF.push(c);
      }
      // gamma = argmin |f - dF gamma|^2 (+ tiny Tikhonov), normal equations by Gaussian elimination.
      const A = Array.from({ length: h }, (_, r) => Array.from({ length: h + 1 }, (_, c) => {
        let s = 0; const v = c < h ? dF[c] : f; for (let i = 0; i < n; i++) s += dF[r][i] * v[i]; return s; }));
      let tr = 0; for (let r = 0; r < h; r++) tr += A[r][r];
      for (let r = 0; r < h; r++) A[r][r] += 1e-10 * tr + 1e-300;
      for (let c = 0; c < h; c++) { let p = c; for (let r = c + 1; r < h; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r; [A[c], A[p]] = [A[p], A[c]];
        for (let r = c + 1; r < h; r++) { const q = A[r][c] / A[c][c]; for (let cc = c; cc <= h; cc++) A[r][cc] -= q * A[c][cc]; } }
      const gam = new Array(h).fill(0);
      for (let r = h - 1; r >= 0; r--) { let s = A[r][h]; for (let c = r + 1; c < h; c++) s -= A[r][c] * gam[c]; gam[r] = s / A[r][r]; }
      if (gam.every(Number.isFinite)) for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < h; j++) s += gam[j] * (dX[j][i] + b * dF[j][i]); out[i] -= s; }
    }
    const cap = this.o.andersonCap ?? 1;
    for (let i = 0; i < n; i++) out[i] = x[i] + Math.max(-cap, Math.min(cap, out[i] - x[i]));
    return out;
  }

  /** Kinetic mode with an asynchronous Monte Carlo (GpuKinetic.solve, kinetic-gpu.ts): step() with `solver` in place
   * of solveKinetic. The input is assembled from the current plasma exactly as step() would (a first pass that stops at
   * the Monte Carlo and commits nothing), solved, and the iteration then runs as in step(). */
  async stepAsync(solveTube: (t: CoupledTube) => void, solver: KineticSolver): Promise<CouplingReport> {
    return this.withSolver(solver, () => this.step(solveTube));
  }

  /** solveNeutrals with an asynchronous Monte Carlo (kinetic mode), e.g. for a ledger snapshot. */
  async solveNeutralsAsync(o: { commit?: boolean }, solver: KineticSolver): Promise<ReturnType<TubeNeutralCoupling["solveNeutrals"]>> {
    return this.withSolver(solver, () => this.solveNeutrals(o));
  }

  get kineticMode(): boolean { return !!this.o.kinetic; }

  /** Assemble the Monte Carlo input from the current state (a pass of solveNeutrals that stops at the Monte Carlo and
   * commits nothing), solve it with `solver`, then run fn with that result standing in for solveKinetic. fn must make
   * exactly the same input (it runs on the same state), which is checked. */
  private async withSolver<T>(solver: KineticSolver, fn: () => T): Promise<T> {
    if (!this.o.kinetic) throw new Error("TubeNeutralCoupling: an asynchronous Monte Carlo needs kinetic mode");
    let captured: KineticInput | undefined;
    const stop = {};
    // The recycling split must be the one step() then uses: update it here, and step() skips its own update.
    this.updateReflection(); this.reflectionPending = false;
    this.kineticHook = (inp) => { captured = inp; throw stop; };
    try { this.solveNeutrals({ commit: false }); } catch (e) { if (e !== stop) throw e; } finally { this.kineticHook = undefined; }
    if (!captured) throw new Error("TubeNeutralCoupling: no kinetic input assembled");
    const res = await solver(this.grid, captured), first = captured;
    this.kineticHook = (inp) => {
      if (inp.S.length !== first.S.length || inp.S.some((x, c) => x !== first.S[c]) || inp.nuIz.some((x, c) => x !== first.nuIz[c])) throw new Error("TubeNeutralCoupling: the Monte Carlo input changed between assembly and use");
      return res;
    };
    try { return fn(); } finally { this.kineticHook = undefined; }
  }

  private reflectionPending = true;
  /** Per-tube recycling from the reflection coefficients at the current plasma (see CouplingOptions.reflection). */
  reflectionNow(): { fMol: Float64Array; atomTemp: Float64Array } {
    const R = this.o.reflection!, fMol = Float64Array.from(this.fMolTube), atomTemp = Float64Array.from(this.atomTempTube);
    this.tubes.forEach((t, ti) => {
      const d = t.leg.diagnostics(), x = recyclingSplit(R.table, Math.max(d.targetTemp, 0.05), Math.max(d.targetIonTemp ?? d.targetTemp, 0.05), this.o.neutralTemp);
      if (R.split) fMol[ti] = x.fMol;
      if (R.atomEnergy) atomTemp[ti] = x.atomTemp;
    });
    return { fMol, atomTemp };
  }
  /** Move the per-tube recycling toward reflectionNow() by reflection.relax (default 0.5) and hand it to the tubes. */
  updateReflection(): void {
    const R = this.o.reflection;
    if (!R || !(R.split || R.atomEnergy)) return;
    const now = this.reflectionNow(), w = R.relax ?? 0.5;
    for (let ti = 0; ti < this.tubes.length; ti++) {
      this.fMolTube[ti] += w * (now.fMol[ti] - this.fMolTube[ti]);
      this.atomTempTube[ti] += w * (now.atomTemp[ti] - this.atomTempTube[ti]);
    }
    this.applyReflection();
  }
  private applyReflection(): void {
    const R = this.o.reflection;
    this.tubes.forEach((t, ti) => {
      if (R?.split && this.o.exchange) (t.leg.p as { recycling: number }).recycling = this.o.recycling * (1 - this.fMolTube[ti]);
      if (R?.atomEnergy) (t.leg.p as { atomEnergyTemp?: number }).atomEnergyTemp = this.atomTempTube[ti];
    });
  }
  /** Lag of the per-tube recycling: target-flux-weighted sums of (in use, from the plasma now) for the D2 share and the
   * recycled-atom temperature; zero at the coupled fixed point. Undefined without reflection. */
  reflectionLag(): { fMol: [number, number]; atomTemp: [number, number] } | undefined {
    const R = this.o.reflection;
    if (!R || !(R.split || R.atomEnergy)) return undefined;
    const now = this.reflectionNow();
    let f0 = 0, f1 = 0, t0 = 0, t1 = 0;
    this.tubes.forEach((t, ti) => {
      const G = t.leg.diagnostics().targetFlux * this.faceArea(ti, t.leg.n);
      f0 += G * this.fMolTube[ti]; f1 += G * now.fMol[ti]; t0 += G * this.atomTempTube[ti]; t1 += G * now.atomTemp[ti];
    });
    return { fMol: [f0, f1], atomTemp: [t0, t1] };
  }
  /** Per-tube D2 share and recycled-atom temperature in use (copies). */
  recyclingInUse(): { fMol: number[]; atomTemp: number[] } { return { fMol: Array.from(this.fMolTube), atomTemp: Array.from(this.atomTempTube) }; }

  /** One coupling iteration: neutrals from the current plasma, then plasma from the new neutrals. */
  /** Between neutral solves, scale each tube's lagged D2 density by its target flux now over the flux it had when
   * the density was set (clamped to [lo, hi]), so molecular recycling follows the plasma inside a plasma solve
   * (SOLPS rescales EIRENE's sources the same way between EIRENE calls). Exact at the coupled fixed point, where
   * the ratio is 1. Call it every plasma step. Returns the largest |ln scale|. */
  rescaleMolecules(lo = 0.2, hi = 5): number {
    let worst = 0;
    this.tubes.forEach((t, ti) => {
      const m = t.leg.p.molecules, ref = this.molRefFlux[ti];
      if (!m || !ref) return;
      const sc = Math.min(hi, Math.max(lo, t.leg.diagnostics().targetFlux / ref));
      m.scale = sc; worst = Math.max(worst, Math.abs(Math.log(sc)));
    });
    return worst;
  }

  /** Multiply the neutral level the tubes take from the 2-D fields by `ratio`: the exchange backgrounds of the tubes in
   * 2-D contact (pinned mode: the pinned atom densities), every tube's D2 density, and the lagged D2 wall source. This is the global (inventory) mode of the
   * tube <-> gas fixed point, which Picard barely damps when the gas recirculates far more than is pumped (ARC: 1e5x);
   * a caller that knows the level from a global balance moves it directly (EdgeSimulation nsepControl "gas"). Leaves
   * the fixed point unchanged (at the fixed point the level is the 2-D field's own). Call shiftHistory(ln of the net
   * ratio) once the level is settled, so Anderson sees a translated trajectory rather than a jump. */
  scaleNeutralLevel(ratio: number): void {
    if (!(ratio > 0) || !Number.isFinite(ratio)) throw new Error(`TubeNeutralCoupling.scaleNeutralLevel: ratio ${ratio}`);
    this.tubes.forEach((t, ti) => {
      const esc = t.leg.p.neutralEscape?.background;
      if (esc instanceof Float64Array && this.edgeFraction(ti) > 0) for (let i = 0; i < esc.length; i++) esc[i] *= ratio;
      const pin = this.o.exchange ? undefined : t.leg.p.neutralPin?.density; // pinned tubes: the 2-D density itself
      if (pin) for (let i = 0; i < pin.length; i++) pin[i] *= ratio;
      const md = t.leg.p.molecules?.density;
      if (md) for (let i = 0; i < md.length; i++) md[i] *= ratio;
    });
    for (let c = 0; c < this.wallMolecules.length; c++) this.wallMolecules[c] *= ratio;
  }

  /** Translate the Anderson history of the tubes in 2-D contact by d (ln n), after scaleNeutralLevel. */
  shiftHistory(d: number): void {
    if (d === 0) return;
    let off = 0;
    this.tubes.forEach((t, ti) => {
      const n = t.leg.n;
      if (this.edgeFraction(ti) > 0) for (const h of this.aaX) if (h.length >= off + n) for (let i = off; i < off + n; i++) h[i] += d;
      off += n;
    });
  }

  /** Atom / molecule temperatures (eV) and mean speeds (m/s) the 2-D model uses. */
  get atomTemp(): number { return this.o.neutralTemp; }
  get moleculeTemp(): number { return this.o.molecules?.temp ?? 0.1; }
  vbar(species: "atom" | "molecule"): number {
    const T = species === "atom" ? this.atomTemp : this.moleculeTemp, m = species === "atom" ? this.mi : 2 * this.mi;
    return Math.sqrt((8 * T * E_CHARGE) / (Math.PI * m));
  }

  /** The between-iteration state (see CouplingState). The tubes' plasma states are the caller's. */
  saveState(): CouplingState {
    const arr = (a: ArrayLike<number> | undefined) => (a ? Array.from(a) : undefined);
    return {
      version: 1, iteration: this.iteration, molPrimed: this.molPrimed, molRefFlux: [...this.molRefFlux],
      wallMolecules: Array.from(this.wallMolecules), aaX: this.aaX.map((x) => Array.from(x)), aaF: this.aaF.map((x) => Array.from(x)),
      tubes: this.tubes.map((t) => {
        const esc = t.leg.p.neutralEscape?.background;
        const kp = t.leg.p.neutralPin;
        return { background: esc instanceof Float64Array ? arr(esc) : undefined, pin: arr(kp?.density), molecules: arr(t.leg.p.molecules?.density), scale: t.leg.p.molecules?.scale, pinTemp: arr(kp?.temp), pinVpar: arr(kp?.vpar) };
      }),
      ...(this.o.reflection ? { reflection: { fMol: Array.from(this.fMolTube), atomTemp: Array.from(this.atomTempTube) } } : {}),
    };
  }

  /** Restore saveState() onto tubes that already carry the saved plasma states (same cell counts). */
  loadState(st: CouplingState): void {
    if (st.version !== 1) throw new Error(`TubeNeutralCoupling.loadState: unknown version ${st.version}`);
    if (st.tubes.length !== this.tubes.length) throw new Error("TubeNeutralCoupling.loadState: tube count differs");
    const put = (dst: Float64Array | undefined, src: number[] | undefined, what: string, ti: number) => {
      if (!src || !dst) return;
      if (src.length !== dst.length) throw new Error(`TubeNeutralCoupling.loadState: tube ${ti} ${what} has ${src.length} cells, the tube ${dst.length}`);
      dst.set(src);
    };
    this.tubes.forEach((t, ti) => {
      const s = st.tubes[ti], esc = t.leg.p.neutralEscape?.background;
      put(esc instanceof Float64Array ? esc : undefined, s.background, "background", ti);
      put(t.leg.p.neutralPin?.density, s.pin, "pin", ti);
      put(t.leg.p.molecules?.density, s.molecules, "molecules", ti);
      if (t.leg.p.molecules && s.scale !== undefined) t.leg.p.molecules.scale = s.scale;
      const kp = t.leg.p.neutralPin as { temp?: Float64Array; vpar?: Float64Array } | undefined;
      if (kp && s.pinTemp) { if (s.pinTemp.length !== t.leg.n) throw new Error(`TubeNeutralCoupling.loadState: tube ${ti} pinTemp has ${s.pinTemp.length} cells, the tube ${t.leg.n}`); kp.temp = Float64Array.from(s.pinTemp); }
      if (kp && s.pinVpar) { if (s.pinVpar.length !== t.leg.n) throw new Error(`TubeNeutralCoupling.loadState: tube ${ti} pinVpar has ${s.pinVpar.length} cells, the tube ${t.leg.n}`); kp.vpar = Float64Array.from(s.pinVpar); }
    });
    if (st.wallMolecules.length !== this.wallMolecules.length) throw new Error("TubeNeutralCoupling.loadState: grid size differs");
    this.wallMolecules = Float64Array.from(st.wallMolecules);
    this.iteration = st.iteration; this.molPrimed = st.molPrimed; this.molRefFlux = [...st.molRefFlux];
    this.aaX = st.aaX.map((x) => Float64Array.from(x)); this.aaF = st.aaF.map((x) => Float64Array.from(x));
    // Reflection state: restored only when this run uses reflection (a start without it begins from the fixed split).
    if (this.o.reflection && st.reflection) { this.fMolTube = Float64Array.from(st.reflection.fMol); this.atomTempTube = Float64Array.from(st.reflection.atomTemp); this.applyReflection(); }
    this.remap();
  }

  step(solveTube: (t: CoupledTube) => void): CouplingReport {
    this.iteration++;
    if (this.reflectionPending) this.updateReflection();
    this.reflectionPending = true;
    const nr = this.solveNeutrals();
    let change = 0, wsum = 0;
    // Pass 1: x = ln(current background), g = ln(target) for every tube cell.
    const xs: number[] = [], gs: number[] = [];
    this.tubes.forEach((t, ti) => {
      const esc = t.leg.p.neutralEscape?.background;
      const pin = this.o.exchange && esc instanceof Float64Array ? esc : t.leg.p.neutralPin!.density;
      for (let i = 0; i < t.leg.n; i++) {
        const n2D = this.mapped(ti, i) ? this.footMean(ti, i, nr.sol.n) : 0;
        let target = Math.max(n2D, 1e8);
        if (this.o.implicitNeighbours && this.edgeFraction(ti) === 0) target = Math.max(pin[i], 1e8); // no 2-D contact
        xs.push(Math.log(Math.max(pin[i], 1e8))); gs.push(Math.log(target));
      }
    });
    const xNew = this.mix(Float64Array.from(xs), Float64Array.from(gs));
    // Kinetic mode: the atoms' own temperature and parallel velocity per tube cell (density-weighted over the footprint).
    const ks = this.o.kinetic ? this.lastKinetic : undefined;
    if (ks) {
      const nE = Float64Array.from(ks.n, (x, c) => x * ks.meanEnergy[c]), nV = Float64Array.from(ks.n, (x, c) => x * ks.meanVpar[c]);
      this.tubes.forEach((t, ti) => {
        const pin = t.leg.p.neutralPin! as { temp?: Float64Array; vpar?: Float64Array };
        if (!pin.temp || pin.temp.length !== t.leg.n) pin.temp = new Float64Array(t.leg.n).fill(this.o.neutralTemp);
        if (!pin.vpar || pin.vpar.length !== t.leg.n) pin.vpar = new Float64Array(t.leg.n);
        for (let i = 0; i < t.leg.n; i++) {
          if (!this.mapped(ti, i)) continue;
          const nn = this.footMean(ti, i, ks.n);
          if (!(nn > 0)) continue;
          pin.temp[i] = Math.max((2 / 3) * (this.footMean(ti, i, nE) / nn), 0.01);
          pin.vpar[i] = this.footMean(ti, i, nV) / nn;
        }
      });
    }
    let k = 0, resid = 0, rsum = 0, molMis = 0, molW = 0;
    const rT: number[] = [], wT: number[] = [];
    // Only tubes whose background comes from the 2-D field carry a fixed-point residual. With implicitNeighbours the
    // interior tubes' "target" is their own background (residual identically 0); counting their weight diluted the
    // residual ~10x on SPARC (audit 2026-11-23).
    const hasFixedPoint = (ti: number) => !(this.o.implicitNeighbours && this.edgeFraction(ti) === 0);
    this.tubes.forEach((t, ti) => {
      rT[ti] = 0; wT[ti] = 0;
      const esc = t.leg.p.neutralEscape?.background;
      const pin = this.o.exchange && esc instanceof Float64Array ? esc : t.leg.p.neutralPin!.density, P = t.leg.profile();
      for (let i = 0; i < t.leg.n; i++) {
        const old = Math.max(pin[i], 1e8);
        const ri = (P.sIz[i] + 1e-30) * Math.abs(Math.exp(gs[k] - xs[k]) - 1);
        rT[ti] += ri; wT[ti] += P.sIz[i] + 1e-30;
        if (hasFixedPoint(ti)) { resid += ri; rsum += P.sIz[i] + 1e-30; }
        const next = Math.exp(xNew[k++]);
        const w = P.sIz[i] + 1e-30;
        change += (w * Math.abs(next / old - 1)); wsum += w;
        pin[i] = next;
      }
      const md = t.leg.p.molecules?.density;
      if (md && nr.mol) for (let i = 0; i < t.leg.n; i++) {
        const mapped = this.mapped(ti, i);
        const target = mapped ? Math.max(this.footMean(ti, i, nr.mol.neutral.n), 1e8) : 1e8;
        const old = Math.max(md[i], 1e8);
        if (this.molPrimed && mapped) { // what the plasma solve used vs the 2-D field it implies
          const used = Math.max(md[i] * (t.leg.p.molecules!.scale ?? 1), 1e8);
          const w = P.n[i] * this.o.molecules!.rates.at(Math.max(P.T[i], 0.05), P.n[i]).destroy * target * this.cellVolume(ti, i);
          molMis += w * Math.abs(Math.log(target / used)); molW += w;
        }
        // First fill: take the 2-D solution as is. Relaxing in log space from the 1e8 floor would leave the
        // tubes ~10 decades short, halving per iteration, while each plasma solve runs recycling-starved.
        md[i] = this.molPrimed ? Math.exp((1 - this.o.relax) * Math.log(old) + this.o.relax * Math.log(target)) : target;
      }
    });
    if (nr.mol) {
      nr.mol.tubeMismatch = molW > 0 ? molMis / molW : NaN;
      this.molPrimed = true;
      this.molRefFlux = this.tubes.map((t) => Math.max(t.leg.diagnostics().targetFlux, 1e-30));
      for (const t of this.tubes) if (t.leg.p.molecules) t.leg.p.molecules.scale = 1;
    }
    for (const t of this.tubes) solveTube(t);
    // 2-D volumetric loss with the field just solved (includes the background / core loss).
    return { iteration: this.iteration, change: change / wsum, residual: resid / rsum, residualByTube: rT.map((x, i) => x / wT[i]), recycled: nr.recycled, recombined: nr.recombined, ionised2D: nr.sol.balance.loss, ionisedTubes: nr.ionisedTubes, wall: nr.sol.balance.wall, targetFluxes: nr.targetFluxes, neutral: nr.sol, molecules: nr.mol, exchangeOut: nr.exchangeOut, exchangeIn: nr.exchangeIn, exchangeInTubes: nr.exchangeInTubes, sideRecycled: nr.sideRecycled };
  }
}
