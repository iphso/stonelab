// k-omega SST on the coldplate flow solver's tensor grids (the closure is turbulence/sst.ts, the
// TS twin of the Python reference ehd_flow.SST). Cell-centred k and omega on fluid cells, coupled
// to the momentum solve through the per-cell viscosity mu_eff = mu + rho nu_t (FlowSolver.mu, or
// GpuSimplec.setMu), so neither flow solver changes.
//
// Discretisation (as ehd_flow's): upwind convection with the face mass fluxes of the flow solver,
// face diffusivity the arithmetic mean of the two cells, sources per cell; k = 0 at walls,
// omega fixed in wall-adjacent cells (omegaWall), inflow k and omega from an intensity and a length
// scale, outflow zero-gradient. k = 0 on walls (the resolved-sublayer condition of the Python
// developed_pipe_sst; zero flux, kqRWallFunction, belongs with wall functions). The k and omega equations are assembled into the same `Level`
// operator as the energy equation (mg.ts) and solved by BiCGStab + multigrid (energy.ts / mg.ts).
// Linearisation (Patankar): production and the positive part of cross diffusion explicit,
// destruction implicit (beta* omega for k, beta omega for omega, and the negative cross diffusion
// divided by omega), so the system is an M-matrix and k, omega stay positive; implicit
// under-relaxation.
//
// The omega equation is solved for g = omega^-1/2 by default (omegaForm "g"; Kalitzin, Gould &
// Benton 1996): omega ~ 6 nu / (beta1 y^2) in the viscous sublayer, which cell-centred differences
// and cell-centre source quadrature resolve badly unless the first cells sit at y+ << 1, while g is
// linear there. Same continuum equations; on a developed channel (validation/coldplate/sst_channel)
// the omega form's C_f drifts from -1.5% to -12% vs Dean as the first cell goes from y+ 0.05 to 2,
// the g form stays within 1% up to y+ 2.
//
// Wall distance: exact Euclidean distance to the nearest wall face (solid-fluid faces and wall
// patches of the box), by propagating nearest-wall points between neighbours until nothing changes.
//
// Not (yet) here: the transpose part of the turbulent stress, div(mu_eff (grad u)^T) (zero for a
// uniform mu_eff; first order where nu_t varies across a shear layer); wall functions for the
// momentum equation (the wall shear is mu u / y, so the first cell should sit at y+ ~ 1 -- the
// omega and production blends make y+ up to ~ 5 harmless).

import { SST, YPLUS_LAM, omegaWall, sstBlend, sstInlet, sstPk, sstTerms, nearWallEddyViscosity, spaldingViscosity, thermalWallVelocity, wallProduction, wallViscosity, wallYPlus } from "../turbulence/sst.js";
import { applyEnergy, bicgstab } from "./energy.js";
import type { FlowSolver } from "./flow.js";
import { buildMg, fillDiag, strengthSemi, type Level } from "../stencil/mg.js";

/** Largest factor g = omega^-1/2 may change by in one update (omega by its square). */
export const G_RATIO = 2;

export interface SstOptions {
  /** Inflow turbulence: intensity and mixing length (default 5%, 7% of the inlet's smaller size). */
  intensity?: number;
  length?: number;
  /** Implicit under-relaxation of k and omega (default 0.7). */
  relax?: number;
  /** Prandtl number of the turbulent heat flux (for an energy coupling): a constant, or "kays" (the default), the
   *  local Pr_t = 0.85 + 0.7 / Pe_t, Pe_t = (nu_t / nu) Pr (Kays 1994), which rises where the eddy
   *  viscosity is small next to a wall, so a resolved conductive sublayer at high Pr is not shorted by
   *  a constant Pr_t. */
  prt?: number | "kays";
  /** Two-layer near-wall eddy viscosity for the momentum equation (default false; needs the wall
   *  function): see SstModel.applyNearWall. Off by default: it takes the plane-channel C_f at a
   *  first-cell y+ of 7 (Re 5000) from +31% to +11%, but moves the Re 20 000 wall-function grids
   *  3-7% further from DNS, and on the 0.3 L/min SST demo plate the stepped flow stops settling
   *  once mu(T) varies (sst_channel/README.md). */
  nearWall?: boolean;
  /** Thermal wall function for an energy coupling (default "auto" whenever the momentum wall function
   *  is on): the coolant side of each wall face conducts with Kader's temperature law of the wall
   *  (turbulence/sst.ts thermalWallConductivity) instead of k + rho cp nu_t / Pr_t at the cell
   *  centre, which takes the log-layer nu_t across the conductive sublayer and over-predicts the
   *  wall heat transfer several-fold for water on a wall-function grid. "auto": only where the wall
   *  cell does not resolve the conductive sublayer (its centre y+ above 2, fully from 5): the Kader
   *  law is an equilibrium wall layer, and on a resolved grid it caps the model's own near-wall heat
   *  transport where the layer is far from equilibrium (impinging-jet wall jet: Nu 16% low). */
  thermalWallFunction?: boolean | "auto";
  /** Momentum wall function (default true = "spalding"): wall-adjacent cells take the wall shear of
   *  Spalding's law from their speed (flow.muWall), which is the laminar shear in the sublayer and
   *  the log law above it, so it is valid at any first-cell y+; "k" takes u_tau from k (OpenFOAM's
   *  nutkWallFunction) above y+ 11.53 and needs k in log-layer equilibrium. Either way k is zero-flux
   *  at the wall above y+ 11.53 (by k) and zero below. false: laminar wall shear everywhere. */
  wallFunction?: boolean | "spalding" | "k";
  /** Variable of the omega transport equation (default "g"): "g" solves for g = omega^-1/2, which is
   *  linear in the viscous sublayer (Kalitzin et al. 1996), so the cell-centred differences and
   *  source quadrature stay accurate with a first cell at y+ ~ 1-4; "omega" is the original form
   *  (as the Python reference), whose channel C_f drifts by -12% between y+ 0.05 and 2. Same model,
   *  same continuum equations; the wall-adjacent cells are pinned to omegaWall in both. */
  omegaForm?: "g" | "omega";
  /** Kato-Launder production (default false): k and omega production from S Omega instead of S^2
   *  (turbulence/sst.ts sstTerms), against the stagnation-point anomaly at impinging jets. */
  katoLaunder?: boolean;
  /** Quadratic constitutive relation (Spalart 2000, QCR2000; default false): the Reynolds stress
   *  gains -C_cr1 (O_ik tau_jk + O_jk tau_ik), O the rotation tensor normalised by |grad u|,
   *  C_cr1 = 0.3, which gives the normal-stress anisotropy that drives the corner secondary flow of
   *  non-circular ducts (absent with the linear Boussinesq stress). Applied as an explicit body
   *  force (its divergence) in flow.bodyForce, refreshed on every update. */
  qcr?: boolean;
  /** k of fluid entering through outlet / opening faces (entrainment), as a fraction of the inflow k
   *  (default 1: the inlet's k and omega everywhere); omega stays the inflow omega, so the entrained
   *  eddy viscosity scales by the same fraction (OpenFOAM's inletOutlet with a small inletValue). */
  ambientK?: number;
}

const fxI = (nx: number, ny: number, i: number, j: number, k: number) => i + (nx + 1) * (j + ny * k);
const fyI = (nx: number, ny: number, i: number, j: number, k: number) => i + nx * (j + (ny + 1) * k);
const fzI = (nx: number, ny: number, i: number, j: number, k: number) => i + nx * (j + ny * k);

export class SstModel {
  readonly flow: FlowSolver;
  readonly k: Float64Array;
  readonly omega: Float64Array;
  readonly nut: Float64Array;
  /** Distance to the nearest wall, m (fluid cells). */
  readonly y: Float64Array;
  /** Normal distance to the nearest adjacent wall face (wall-adjacent cells), else 0. */
  readonly yw: Float64Array;
  /** Nearest wall-adjacent cell (the one whose wall face is nearest), -1 where none (fluid cells). */
  readonly wallCell: Int32Array;
  /** Cell size along the direction to the nearest wall point (its dominant axis), m. */
  readonly hNormal: Float64Array;
  readonly muLam: Float64Array;
  /** Sum over a wall-adjacent cell's wall faces of area / (centre-to-face distance), m. */
  readonly gWall: Float64Array;
  readonly F1: Float64Array;
  readonly S2: Float64Array;
  /** S Omega at fluid cell centres (Kato-Launder production), or null. */
  readonly SO: Float64Array | null;
  private readonly fluid: Uint8Array;
  /** Inflow k and omega, implicit under-relaxation, wall function on (read by the GPU twin, gpuSst.ts). */
  readonly kIn: number;
  readonly wIn: number;
  /** k of fluid entering through outlets (SstOptions.ambientK). */
  readonly kOpen: number;
  /** Mutable: a driver may relax harder once the flow has organised (cht.ts; GpuSst picks it up on the next update). */
  relax: number;
  readonly wallFn: boolean;
  /** Momentum wall function: "spalding" (u_tau from the cell speed by Spalding's law, every wall
   *  cell) or "k" (nutkWallFunction, u_tau from k, above y+ 11.53). */
  readonly wallFnKind: "spalding" | "k";
  readonly gForm: boolean;
  readonly nearWall: boolean;
  readonly qcr: boolean;

  constructor(flow: FlowSolver, opts: SstOptions = {}) {
    this.flow = flow;
    const g = flow.g, n = g.n;
    this.fluid = flow.prob.fluid;
    this.muLam = Float64Array.from(flow.mu);
    this.k = new Float64Array(n);
    this.omega = new Float64Array(n);
    this.nut = new Float64Array(n);
    this.nutMom = new Float64Array(n);
    this.nearWall = opts.nearWall ?? false;
    this.F1 = new Float64Array(n);
    this.S2 = new Float64Array(n);
    this.SO = opts.katoLaunder ? new Float64Array(n) : null;
    this.qcr = opts.qcr ?? false;
    this.relax = opts.relax ?? 0.7;
    this.wallFn = (opts.wallFunction ?? true) !== false;
    this.wallFnKind = opts.wallFunction === "k" ? "k" : "spalding";
    this.gForm = (opts.omegaForm ?? "g") === "g";
    this.gWall = new Float64Array(n);
    const { y, yw, wc, hn } = this.wallDistance();
    this.y = y;
    this.yw = yw;
    this.wallCell = wc;
    this.hNormal = hn;
    // Inflow scale: mean inlet speed and the inlet's smaller extent.
    const { U, size } = this.inletScale();
    const ti = sstInlet(U, opts.intensity ?? 0.05, opts.length ?? 0.07 * size);
    this.kIn = ti.k;
    this.wIn = ti.omega;
    this.kOpen = ti.k * (opts.ambientK ?? 1);
    for (let c = 0; c < n; c++) {
      if (!this.fluid[c]) continue;
      this.k[c] = ti.k;
      const nu = this.muLam[c]! / flow.prob.rho;
      this.omega[c] = yw[c]! > 0 ? omegaWall(ti.k, nu, yw[c]!) : ti.omega;
      // Start from the inflow eddy viscosity (OpenFOAM's nut = k / omega initial field), not zero:
      // the first SIMPLEC iterations before the first update would otherwise be an impulsively
      // started laminar solve at the full Reynolds number, which on a coarse grid at Re 1e5 can
      // diverge before turbulence is ever applied (sst_channel, ny 6). The constructor leaves
      // flow.mu alone (it is read as the laminar viscosity above); applyNearWall() puts mu_eff there.
      this.nut[c] = ti.k / this.omega[c]!;
      this.nutMom[c] = this.nut[c]!;
    }
  }

  /** Mean inlet velocity magnitude and the smaller extent of the inlet patch's bounding box. */
  private inletScale(): { U: number; size: number } {
    const fl = this.flow, g = fl.g;
    let q = 0, A = 0;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const D = [g.dx, g.dy, g.dz], F = [g.xf, g.yf, g.zf];
    for (let a = 0; a < 3; a++) {
      const [d0, d1, d2] = fl.fd[a]!;
      const [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
      for (let kk = 0; kk < d2; kk++)
        for (let j = 0; j < d1; j++)
          for (let i = 0; i < d0; i++) {
            const f = i + d0 * (j + d1 * kk);
            if (fl.status[a]![f] !== 1 || fl.fixed[a]![f] === 0) continue;
            const ijk = [i, j, kk];
            const area = D[b1]![ijk[b1]!]! * D[b2]![ijk[b2]!]!;
            q += Math.abs(fl.fixed[a]![f]!) * area;
            A += area;
            for (const b of [b1, b2]) {
              lo[b] = Math.min(lo[b]!, F[b]![ijk[b]!]!);
              hi[b] = Math.max(hi[b]!, F[b]![ijk[b]! + 1]!);
            }
          }
    }
    const ext = [0, 1, 2].map((b) => hi[b]! - lo[b]!).filter((e) => e > 0 && Number.isFinite(e));
    const dr = fl.prob.drive;
    if (dr && A === 0) {
      // Streamwise-periodic: the bulk speed through the periodic plane and the plane's smaller extent.
      const [b1, b2] = dr.axis === 0 ? [1, 2] : dr.axis === 1 ? [0, 2] : [0, 1];
      const [d0, d1] = fl.fd[dr.axis]!;
      const [n0, n1, n2] = fl.fd[dr.axis]!;
      let Ap = 0;
      for (let kk = 0; kk < (dr.axis === 2 ? 1 : n2); kk++)
        for (let j = 0; j < (dr.axis === 1 ? 1 : n1); j++)
          for (let i = 0; i < (dr.axis === 0 ? 1 : n0); i++) {
            const f = i + d0 * (j + d1 * kk);
            if (fl.status[dr.axis]![f] !== 0) continue;
            const ijk = [i, j, kk];
            Ap += D[b1]![ijk[b1]!]! * D[b2]![ijk[b2]!]! * (fl.prob.apert ? fl.prob.apert[dr.axis][f]! : 1);
            for (const b of [b1, b2]) { lo[b] = Math.min(lo[b]!, F[b]![ijk[b]!]!); hi[b] = Math.max(hi[b]!, F[b]![ijk[b]! + 1]!); }
          }
      const e2 = [b1, b2].map((b) => hi[b]! - lo[b]!).filter((e) => e > 0 && Number.isFinite(e));
      return { U: Ap > 0 ? Math.abs(dr.massFlow) / (fl.prob.rho * Ap) : 1, size: e2.length ? Math.min(...e2) : 1 };
    }
    return { U: A > 0 ? q / A : 1, size: ext.length ? Math.min(...ext) : 1 };
  }

  /** Box sides' wall flag per boundary cell (flow.sym code 0 = wall). */
  private isBoxWall(side: number, i: number, j: number, k: number): boolean {
    const g = this.flow.g;
    const a = side >> 1;
    const [r, q, na] = a === 0 ? [j, k, g.ny] : a === 1 ? [i, k, g.nx] : [i, j, g.nx];
    return this.flow.sym[side]![r + na * q] === 0;
  }

  private wallDistance(): { y: Float64Array; yw: Float64Array; wc: Int32Array; hn: Float64Array } {
    const g = this.flow.g, n = g.n, fl = this.fluid, wdc = this.flow.prob.wallDist;
    const { nx, ny, nz } = g;
    const px = new Float64Array(n).fill(NaN), py = new Float64Array(n).fill(NaN), pz = new Float64Array(n).fill(NaN);
    const y = new Float64Array(n).fill(Infinity), yw = new Float64Array(n), wc = new Int32Array(n).fill(-1), hn = new Float64Array(n);
    const C = [g.xc, g.yc, g.zc], Fc = [g.xf, g.yf, g.zf], N = [nx, ny, nz];
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = g.idx(i, j, k);
          if (!fl[c]) continue;
          const ijk = [i, j, k];
          for (let a = 0; a < 3; a++)
            for (const hi of [0, 1]) {
              let t = ijk[a]! + (hi ? 1 : -1);
              const per = this.flow.per[a]!;
              if (per) t = (t + N[a]!) % N[a]!;
              let wall: boolean;
              if (t < 0 || t >= N[a]!) wall = this.isBoxWall(2 * a + hi, i, j, k);
              else {
                const nb = [...ijk];
                nb[a] = t;
                wall = !fl[g.idx(nb[0]!, nb[1]!, nb[2]!)];
              }
              // Cut cells with apertures (FlowProblem.apert): a partly blocked face is also a wall face; the
              // wall sits at the distance from the open part's centre, V h / 2 (V the cell's fluid
              // fraction), as the momentum equation puts its partial-wall shear at A h / 2.
              const apr = this.flow.prob.apert;
              let blocked = wall ? 1 : 0;
              if (apr && !wall) {
                const fi = a === 0 ? fxI(nx, ny, i + hi, j, k) : a === 1 ? fyI(nx, ny, i, j + hi, k) : fzI(nx, ny, i, j, k + hi);
                blocked = 1 - apr[a]![fi]!;
              }
              if (apr && blocked > 1e-3) {
                const vf = this.flow.prob.vfrac?.[c] ?? 1;
                const d = 0.5 * Math.max(vf, 0.04) * [g.dx, g.dy, g.dz][a]![ijk[a]!]!;
                const D2 = [g.dx, g.dy, g.dz], [c1, c2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
                if (d < y[c]!) {
                  y[c] = d;
                  const p = [g.xc[i]!, g.yc[j]!, g.zc[k]!];
                  p[a] = p[a]! + (hi ? d : -d);
                  px[c] = p[0]!; py[c] = p[1]!; pz[c] = p[2]!;
                  wc[c] = c;
                }
                yw[c] = yw[c]! > 0 ? Math.min(yw[c]!, d) : d;
                this.gWall[c] += (blocked * D2[c1]![ijk[c1]!]! * D2[c2]![ijk[c2]!]!) / d;
                continue;
              }
              if (!wall) continue;
              // Cut-cell walls (FlowProblem.wallDist): the wall sits wdist from the centre along a, not on
              // the cell face. The momentum equation puts the wall shear muWall u / wdist there, so the wall
              // function (muWall from Spalding's law at yw), omegaWall and the k sink must see the same
              // distance: with the face's h/2 instead, a cut cell whose wall passes near its centre had
              // its log-layer shear multiplied by h / (2 wdist) (up to 50x).
              const wcut = wdc && !this.flow.prob.apert ? wdc[6 * c + 2 * a + hi]! : 0;
              const face = wcut > 0 ? C[a]![ijk[a]!]! + (hi ? wcut : -wcut) : Fc[a]![ijk[a]! + hi]!;
              const d = Math.abs(face - C[a]![ijk[a]!]!);
              if (d < y[c]!) {
                y[c] = d;
                const p = [g.xc[i]!, g.yc[j]!, g.zc[k]!];
                p[a] = face;
                px[c] = p[0]!; py[c] = p[1]!; pz[c] = p[2]!;
                wc[c] = c;
              }
              yw[c] = yw[c]! > 0 ? Math.min(yw[c]!, d) : d;
              const D = [g.dx, g.dy, g.dz], [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
              this.gWall[c] += (D[b1]![ijk[b1]!]! * D[b2]![ijk[b2]!]!) / d;
            }
        }
    // Propagate nearest wall points (forward and backward sweeps until no change).
    for (let sweep = 0; sweep < 64; sweep++) {
      let changed = false;
      const fwd = sweep % 2 === 0;
      for (let kk = 0; kk < nz; kk++)
        for (let jj = 0; jj < ny; jj++)
          for (let ii = 0; ii < nx; ii++) {
            const i = fwd ? ii : nx - 1 - ii, j = fwd ? jj : ny - 1 - jj, k = fwd ? kk : nz - 1 - kk;
            const c = g.idx(i, j, k);
            if (!fl[c]) continue;
            const x0 = g.xc[i]!, y0 = g.yc[j]!, z0 = g.zc[k]!;
            // Neighbours, and across a periodic wrap the shift of the neighbour's wall point into this
            // cell's frame (wall points are kept unwrapped).
            const per = this.flow.per, Lx = g.xf[nx]! - g.xf[0]!, Ly = g.yf[ny]! - g.yf[0]!, Lz = g.zf[nz]! - g.zf[0]!;
            const nbs = [
              i > 0 ? c - 1 : per[0] ? c + nx - 1 : -1, i < nx - 1 ? c + 1 : per[0] ? c - nx + 1 : -1,
              j > 0 ? c - nx : per[1] ? c + nx * (ny - 1) : -1, j < ny - 1 ? c + nx : per[1] ? c - nx * (ny - 1) : -1,
              k > 0 ? c - nx * ny : per[2] ? c + nx * ny * (nz - 1) : -1, k < nz - 1 ? c + nx * ny : per[2] ? c - nx * ny * (nz - 1) : -1,
            ];
            const sh = [i > 0 ? 0 : -Lx, i < nx - 1 ? 0 : Lx, j > 0 ? 0 : -Ly, j < ny - 1 ? 0 : Ly, k > 0 ? 0 : -Lz, k < nz - 1 ? 0 : Lz];
            for (let q = 0; q < 6; q++) {
              const nb = nbs[q]!;
              if (nb < 0 || !fl[nb] || Number.isNaN(px[nb]!)) continue;
              const ox = q >> 1 === 0 ? sh[q]! : 0, oy = q >> 1 === 1 ? sh[q]! : 0, oz = q >> 1 === 2 ? sh[q]! : 0;
              const d = Math.hypot(x0 - px[nb]! - ox, y0 - py[nb]! - oy, z0 - pz[nb]! - oz);
              if (d < y[c]! * (1 - 1e-12)) {
                y[c] = d;
                px[c] = px[nb]! + ox; py[c] = py[nb]! + oy; pz[c] = pz[nb]! + oz;
                wc[c] = wc[nb]!;
                changed = true;
              }
            }
          }
      if (!changed && sweep > 0) break;
    }
    for (let c = 0; c < n; c++) {
      if (!fl[c] || Number.isNaN(px[c]!)) continue;
      const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
      const ax = Math.abs(px[c]! - g.xc[i]!), ay = Math.abs(py[c]! - g.yc[j]!), az = Math.abs(pz[c]! - g.zc[k]!);
      hn[c] = ax >= ay && ax >= az ? g.dx[i]! : ay >= az ? g.dy[j]! : g.dz[k]!;
    }
    for (let c = 0; c < n; c++) if (!fl[c] || !Number.isFinite(y[c]!)) y[c] = fl[c] ? 1 : 0;
    return { y, yw, wc, hn };
  }

  /** Cell-centred velocity component a of cell c (mean of its two faces). */
  /** Momentum eddy viscosity within y+ 60 of a wall from Spalding's law (nearWallEddyViscosity,
   *  with each cell's nearest wall cell's u_tau from the wall shear in flow.muWall), blended into
   *  this.nut, and mu_eff = mu + rho nu_t in flow.mu. `nut` itself stays the SST value, which the
   *  k and omega equations and the turbulent heat flux use. Off with `nearWall: false`. */
  readonly nutMom: Float64Array;
  applyNearWall(): void {
    const fl = this.flow, g = fl.g, rho = fl.prob.rho;
    this.nutMom.set(this.nut);
    if (this.nearWall && this.wallFn) {
      const ut = new Float64Array(g.n).fill(NaN);
      for (let c = 0; c < g.n; c++) {
        const yw = this.yw[c]!;
        if (!this.fluid[c] || !(yw > 0)) continue;
        const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, kk = Math.floor(c / (g.nx * g.ny));
        const sp = Math.hypot(this.ucell(0, i, j, kk), this.ucell(1, i, j, kk), this.ucell(2, i, j, kk));
        const mw = Number.isNaN(fl.muWall[c]!) ? this.muLam[c]! : fl.muWall[c]!;
        ut[c] = Math.sqrt((mw * sp) / (yw * rho));
      }
      for (let c = 0; c < g.n; c++) {
        const w = this.wallCell[c]!;
        if (!this.fluid[c] || w < 0 || !(ut[w]! > 0)) continue;
        const nw = nearWallEddyViscosity(this.muLam[c]! / rho, ut[w]!, this.y[c]!, this.hNormal[c]!, this.yw[c]! > 0);
        // Only ever lowers SST's nu_t (no eddy viscosity where SST has none: laminar regions).
        if (nw.weight > 0) this.nutMom[c] = nw.weight * Math.min(nw.nut, this.nut[c]!) + (1 - nw.weight) * this.nut[c]!;
      }
    }
    for (let c = 0; c < g.n; c++) if (this.fluid[c]) fl.mu[c] = this.muLam[c]! + rho * this.nutMom[c]!;
  }

  /** Thermal wall function velocity scale u* per wall-adjacent fluid cell (turbulence/sst.ts
   *  thermalWallVelocity; NaN elsewhere), from the current k and the momentum wall shear in
   *  flow.muWall. */
  wallHeatVelocity(): Float64Array {
    const fl = this.flow, g = fl.g, rho = fl.prob.rho, out = new Float64Array(g.n).fill(NaN);
    for (let c = 0; c < g.n; c++) {
      const yw = this.yw[c]!;
      if (!this.fluid[c] || !(yw > 0)) continue;
      const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, kk = Math.floor(c / (g.nx * g.ny));
      const sp = Math.hypot(this.ucell(0, i, j, kk), this.ucell(1, i, j, kk), this.ucell(2, i, j, kk));
      const mw = Number.isNaN(fl.muWall[c]!) ? this.muLam[c]! : fl.muWall[c]!;
      out[c] = thermalWallVelocity(this.k[c]!, this.muLam[c]! / rho, yw, Math.sqrt((mw * sp) / (yw * rho)));
    }
    return out;
  }

  private ucell(a: number, i: number, j: number, k: number): number {
    const g = this.flow.g, v = this.flow.vel[a]!;
    const { nx, ny } = g;
    if (a === 0) return 0.5 * (v[fxI(nx, ny, i, j, k)]! + v[fxI(nx, ny, i + 1, j, k)]!);
    if (a === 1) return 0.5 * (v[fyI(nx, ny, i, j, k)]! + v[fyI(nx, ny, i, j + 1, k)]!);
    return 0.5 * (v[fzI(nx, ny, i, j, k)]! + v[fzI(nx, ny, i, j, k + 1)]!);
  }

  /**
   * d phi / d x_b at cell (i,j,k) from the three-point non-uniform central difference. Neighbours:
   * a fluid cell gives its value at the centre spacing; a wall (solid cell, or a wall patch of the
   * box) gives `wallValue` at the face (half a cell) -- 0 for no-slip velocity, NaN for zero
   * gradient; other box sides are zero gradient.
   */
  private ddx(phi: (i: number, j: number, k: number) => number, b: number, i: number, j: number, k: number, noSlip: boolean): number {
    const g = this.flow.g, fl = this.fluid;
    const N = [g.nx, g.ny, g.nz], C = [g.xc, g.yc, g.zc], Fc = [g.xf, g.yf, g.zf];
    const ijk = [i, j, k], t = ijk[b]!;
    const pc = phi(i, j, k);
    const per = this.flow.per[b]!, Db = [g.dx, g.dy, g.dz][b]!;
    const side = (dir: 1 | -1): [number, number] => {
      let s = t + dir;
      const face = Fc[b]![dir > 0 ? t + 1 : t]!;
      const half = Math.abs(face - C[b]![t]!);
      if (per && (s < 0 || s >= N[b]!)) {
        s = (s + N[b]!) % N[b]!;
        const nb = [...ijk];
        nb[b] = s;
        if (!fl[g.idx(nb[0]!, nb[1]!, nb[2]!)]) return [noSlip ? 0 : pc, half];
        return [phi(nb[0]!, nb[1]!, nb[2]!), 0.5 * (Db[t]! + Db[s]!)];
      }
      if (s < 0 || s >= N[b]!) {
        const wall = this.isBoxWall(2 * b + (dir > 0 ? 1 : 0), i, j, k);
        return [wall && noSlip ? 0 : pc, half];
      }
      const nb = [...ijk];
      nb[b] = s;
      if (!fl[g.idx(nb[0]!, nb[1]!, nb[2]!)]) return [noSlip ? 0 : pc, half];
      return [phi(nb[0]!, nb[1]!, nb[2]!), Math.abs(C[b]![s]! - C[b]![t]!)];
    };
    const [pp, dp] = side(1), [pm, dm] = side(-1);
    return (dm * dm * (pp - pc) + dp * dp * (pc - pm)) / (dp * dm * (dp + dm));
  }

  /** S2 = 2 S:S at fluid cell centres. */
  private strain(): void {
    const g = this.flow.g, fl = this.fluid;
    const { nx, ny, nz } = g;
    const D = [g.dx, g.dy, g.dz];
    const V = this.flow.vel;
    const uc = [0, 1, 2].map((a) => (i: number, j: number, k: number) => this.ucell(a, i, j, k));
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = g.idx(i, j, k);
          if (!fl[c]) { this.S2[c] = 0; if (this.SO) this.SO[c] = 0; continue; }
          const dii = [
            (V[0]![fxI(nx, ny, i + 1, j, k)]! - V[0]![fxI(nx, ny, i, j, k)]!) / D[0]![i]!,
            (V[1]![fyI(nx, ny, i, j + 1, k)]! - V[1]![fyI(nx, ny, i, j, k)]!) / D[1]![j]!,
            (V[2]![fzI(nx, ny, i, j, k + 1)]! - V[2]![fzI(nx, ny, i, j, k)]!) / D[2]![k]!,
          ];
          let s2 = 2 * (dii[0]! ** 2 + dii[1]! ** 2 + dii[2]! ** 2), o2 = 0;
          for (let a = 0; a < 3; a++)
            for (let b = a + 1; b < 3; b++) {
              if ((a === 2 || b === 2) && nz === 1) continue;
              const ab = this.ddx(uc[a]!, b, i, j, k, true), ba = this.ddx(uc[b]!, a, i, j, k, true);
              s2 += (ab + ba) ** 2;
              o2 += (ab - ba) ** 2;
            }
          this.S2[c] = s2;
          if (this.SO) this.SO[c] = Math.sqrt(s2 * o2);
        }
  }

  /**
   * One coupled SST update from the flow's current velocities: strain, blending functions, the k
   * and omega equations (one linearised solve each), nu_t, and mu_eff written into flow.mu.
   * Returns the largest relative change of nu_t (normalised by the largest nu_t).
   */
  update(opts: { tol?: number } = {}): { dNut: number; nutMax: number; kIts: number; wIts: number } {
    const fl = this.flow, g = fl.g, n = g.n, rho = fl.prob.rho, fluid = this.fluid;
    const { nx, ny, nz } = g;
    this.strain();
    // Blending functions and closure terms per cell.
    const terms = new Array<ReturnType<typeof sstTerms> | null>(n);
    const kf = (i: number, j: number, k: number) => this.k[g.idx(i, j, k)]!;
    const wf = (i: number, j: number, k: number) => this.omega[g.idx(i, j, k)]!;
    const CD = new Float64Array(n);
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = g.idx(i, j, k);
          if (!fluid[c]) { terms[c] = null; continue; }
          let dot = 0;
          for (let b = 0; b < (nz === 1 ? 2 : 3); b++) dot += this.ddx(kf, b, i, j, k, false) * this.ddx(wf, b, i, j, k, false);
          const kc = this.k[c]!, wc = this.omega[c]!;
          CD[c] = (2 * SST.alphaOmega2 * dot) / wc;
          const nu = this.muLam[c]! / rho;
          const bl = sstBlend(kc, wc, this.y[c]!, nu, CD[c]!);
          this.F1[c] = bl.F1;
          terms[c] = sstTerms(kc, wc, this.S2[c]!, bl, this.SO?.[c]);
        }
    // k equation.
    const V = (i: number, j: number, k: number) => g.dx[i]! * g.dy[j]! * g.dz[k]!;
    const kIts = this.solveScalar(this.k, (c) => rho * (this.muLam[c]! / rho + terms[c]!.alphaK * terms[c]!.nut), [this.kIn, this.kOpen],
      (c, i, j, k) => {
        const t = terms[c]!, kc = this.k[c]!, wc = this.omega[c]!, nu = this.muLam[c]! / rho;
        let G = t.G;
        if (this.yw[c]! > 0) {
          // wall shear the momentum equation applies: utau^2 = (mu_w / rho) |u_t| / yw, u_t the cell speed
          const sp = Math.hypot(this.ucell(0, i, j, k), this.ucell(1, i, j, k), this.ucell(2, i, j, k));
          const muW = Number.isNaN(fl.muWall[c]!) ? this.muLam[c]! : fl.muWall[c]!;
          G = wallProduction(G, kc, nu, this.yw[c]!, (muW / rho) * sp / this.yw[c]!);
        }
        const vol = V(i, j, k);
        // k = 0 on the wall (resolved sublayer, as the Python developed_pipe_sst): conductance mu A / d;
        // zero flux (kqRWallFunction) where the wall function is active.
        const kWall = this.yw[c]! > 0 && !(this.wallFn && wallYPlus(kc, nu, this.yw[c]!) > YPLUS_LAM) ? this.muLam[c]! * this.gWall[c]! : 0;
        return { su: rho * vol * sstPk(G, kc, wc), sp: rho * vol * SST.betaStar * wc + kWall };
      }, null, opts.tol ?? 1e-6);
    // omega equation (wall-adjacent cells fixed to omegaWall).
    let wIts: number;
    if (!this.gForm) {
      wIts = this.solveScalar(this.omega, (c) => rho * (this.muLam[c]! / rho + terms[c]!.alphaOmega * terms[c]!.nut), this.wIn,
        (c, i, j, k) => {
          const t = terms[c]!, wc = this.omega[c]!, cdT = (1 - this.F1[c]!) * CD[c]!;
          const vol = V(i, j, k);
          return { su: rho * vol * (t.gamma * t.GbyNu + Math.max(cdT, 0)), sp: rho * vol * (t.beta * wc + Math.max(-cdT, 0) / wc) };
        },
        (c) => (this.yw[c]! > 0 ? omegaWall(this.k[c]!, this.muLam[c]! / rho, this.yw[c]!) : NaN), opts.tol ?? 1e-6);
    } else {
      // g = omega^-1/2:  rho Dg/Dt = div(G grad g) + rho beta / (2 g) + rho g^3 B- / 2
      //                              - 3 G |grad g|^2 / g - rho g^3 B+ / 2,
      // B+ = gamma GbyNu + max((1 - F1) CD, 0), B- = max(-(1 - F1) CD, 0); g = 0 on walls.
      // The B- term (negative cross diffusion, a sink of omega) is an explicit source ~ g^3 here
      // where the omega form has it as a Patankar sink, so a Picard update can run away while the
      // field is far from converged: g changes by at most a factor G_RATIO per update (inactive at
      // convergence; wall cells, which start at their pinned value, follow a fast-moving k over a
      // few updates).
      const gArr = Float64Array.from(this.omega, (w, c) => (fluid[c] ? w ** -0.5 : 0));
      const gf = (i: number, j: number, k: number) => gArr[g.idx(i, j, k)]!;
      const gamW = (c: number) => rho * (this.muLam[c]! / rho + terms[c]!.alphaOmega * terms[c]!.nut);
      wIts = this.solveScalar(gArr, gamW, this.wIn ** -0.5,
        (c, i, j, k) => {
          const t = terms[c]!, gc = gArr[c]!, cdT = (1 - this.F1[c]!) * CD[c]!;
          let dg2 = 0;
          for (let b = 0; b < (nz === 1 ? 2 : 3); b++) dg2 += this.ddx(gf, b, i, j, k, true) ** 2;
          const Bp = t.gamma * t.GbyNu + Math.max(cdT, 0), Bm = Math.max(-cdT, 0);
          const vol = V(i, j, k);
          // Newton linearisation of rho beta/(2g) and -rho g^3 B+/2 (Picard here gives the update
          // g_new = beta / (g_old^3 B+) where they balance, slope -3: a period-2 oscillation).
          return {
            su: rho * vol * (t.beta / gc + gc ** 3 * Bp + (gc ** 3 * Bm) / 2),
            sp: vol * ((rho * t.beta) / (2 * gc * gc) + 1.5 * rho * gc * gc * Bp + (3 * gamW(c) * dg2) / (gc * gc)),
          };
        },
        (c) => (this.yw[c]! > 0 ? omegaWall(this.k[c]!, this.muLam[c]! / rho, this.yw[c]!) ** -0.5 : NaN), opts.tol ?? 1e-6, 1e-12, G_RATIO);
      for (let c = 0; c < n; c++) if (fluid[c]) this.omega[c] = gArr[c]! ** -2;
    }
    // nu_t from the new k, omega (F2 from the blend at the new state) and mu_eff.
    let dmax = 0, nmax = 0;
    for (let c = 0; c < n; c++) {
      if (!fluid[c]) continue;
      const kc = this.k[c]!, wc = this.omega[c]!;
      const bl = sstBlend(kc, wc, this.y[c]!, this.muLam[c]! / rho, CD[c]!);
      const nt = sstTerms(kc, wc, this.S2[c]!, bl).nut;
      dmax = Math.max(dmax, Math.abs(nt - this.nut[c]!));
      nmax = Math.max(nmax, nt);
      this.nut[c] = nt;
      fl.mu[c] = this.muLam[c]! + rho * nt;
      if (this.yw[c]! > 0) {
        const ml = this.muLam[c]!, nu = ml / rho, yw = this.yw[c]!;
        if (!this.wallFn) fl.muWall[c] = ml;
        else if (this.wallFnKind === "k") fl.muWall[c] = wallViscosity(ml, this.k[c]!, nu, yw);
        else {
          const i = c % nx, j = Math.floor(c / nx) % ny, kk = Math.floor(c / (nx * ny));
          fl.muWall[c] = spaldingViscosity(ml, Math.hypot(this.ucell(0, i, j, kk), this.ucell(1, i, j, kk), this.ucell(2, i, j, kk)), nu, yw);
        }
      }
    }
    this.applyNearWall();
    if (this.qcr) this.qcrForce();
    return { dNut: nmax > 0 ? dmax / nmax : 0, nutMax: nmax, kIts, wIts };
  }

  /** QCR2000 extra stress tau_q = -C_cr1 (O tau^T + tau O^T)... per cell, and its divergence on
   *  the velocity faces (mean of the two cells' divergences) into flow.bodyForce. */
  qcrForce(): void {
    const fl = this.flow, g = fl.g, rho = fl.prob.rho, fluid = this.fluid;
    const { nx, ny, nz, n } = g;
    const C1 = 0.3;
    const V = fl.vel;
    const D = [g.dx, g.dy, g.dz];
    const uc = [0, 1, 2].map((a) => (i: number, j: number, k: number) => this.ucell(a, i, j, k));
    const tq = Array.from({ length: 6 }, () => new Float64Array(n)); // xx yy zz xy xz yz
    const pair = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]] as const;
    const Gm = new Float64Array(9);
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = g.idx(i, j, k);
          if (!fluid[c]) continue;
          Gm[0] = (V[0]![fxI(nx, ny, i + 1, j, k)]! - V[0]![fxI(nx, ny, i, j, k)]!) / D[0]![i]!;
          Gm[4] = (V[1]![fyI(nx, ny, i, j + 1, k)]! - V[1]![fyI(nx, ny, i, j, k)]!) / D[1]![j]!;
          Gm[8] = nz === 1 ? 0 : (V[2]![fzI(nx, ny, i, j, k + 1)]! - V[2]![fzI(nx, ny, i, j, k)]!) / D[2]![k]!;
          for (let a = 0; a < 3; a++)
            for (let b = 0; b < 3; b++) {
              if (a === b) continue;
              Gm[3 * a + b] = (nz === 1 && (a === 2 || b === 2)) ? 0 : this.ddx(uc[a]!, b, i, j, k, true);
            }
          let nrm = 0;
          for (let q = 0; q < 9; q++) nrm += Gm[q]! * Gm[q]!;
          if (!(nrm > 0)) continue;
          nrm = Math.sqrt(nrm);
          const mut = rho * this.nutMom[c]!;
          const tau = (a: number, b: number) => mut * (Gm[3 * a + b]! + Gm[3 * b + a]!);
          const O = (a: number, b: number) => (Gm[3 * a + b]! - Gm[3 * b + a]!) / nrm;
          for (let p = 0; p < 6; p++) {
            const [a, b] = pair[p]!;
            let s = 0;
            for (let q = 0; q < 3; q++) s += O(a, q) * tau(b, q) + O(b, q) * tau(a, q);
            tq[p]![c] = -C1 * s;
          }
        }
    // div tau_q at cell centres (zero-gradient beyond walls and box sides).
    const comp = (a: number, b: number) => tq[a === b ? a : a + b + 2]!; // (0,1)->3 (0,2)->4 (1,2)->5
    const div = [0, 1, 2].map(() => new Float64Array(n));
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = g.idx(i, j, k);
          if (!fluid[c]) continue;
          for (let a = 0; a < 3; a++) {
            let s = 0;
            for (let b = 0; b < (nz === 1 ? 2 : 3); b++) {
              const T = comp(a, b);
              s += this.ddx((ii, jj, kk) => T[g.idx(ii, jj, kk)]!, b, i, j, k, false);
            }
            div[a]![c] = s;
          }
        }
    if (!fl.bodyForce) fl.bodyForce = [new Float64Array(V[0]!.length), new Float64Array(V[1]!.length), new Float64Array(V[2]!.length)];
    for (let a = 0; a < 3; a++) {
      const out = fl.bodyForce[a]!;
      out.fill(0);
      const d0 = a === 0 ? nx + 1 : nx, d1 = a === 1 ? ny + 1 : ny, d2 = a === 2 ? nz + 1 : nz;
      const Na = a === 0 ? nx : a === 1 ? ny : nz;
      for (let k = 0; k < d2; k++)
        for (let j = 0; j < d1; j++)
          for (let i = 0; i < d0; i++) {
            const ijk = [i, j, k], t = ijk[a]!;
            let s = 0, w = 0;
            for (const tt of [t - 1, t]) {
              let u = tt;
              if (fl.per[a]) u = (u + Na) % Na;
              else if (u < 0 || u >= Na) continue;
              ijk[a] = u;
              const c = g.idx(ijk[0]!, ijk[1]!, ijk[2]!);
              if (fluid[c]) { s += div[a]![c]!; w++; }
            }
            out[i + d0 * (j + d1 * k)] = w ? s / w : 0;
          }
    }
  }

  /**
   * Assemble and solve one linearised transport equation for phi (in place): upwind convection with
   * the flow's face mass fluxes, diffusion with face Gamma = mean of the cells' Gamma(c), sources
   * su (explicit) and sp (implicit, >= 0) per cell, inflow value phiIn, optional fixed value per cell
   * (NaN = free), implicit under-relaxation.
   */
  private solveScalar(
    phi: Float64Array,
    gamma: (c: number) => number,
    phiIn: number | [number, number],
    source: (c: number, i: number, j: number, k: number) => { su: number; sp: number },
    fixed: ((c: number) => number) | null,
    tol: number,
    floor = 1e-20,
    maxRatio = Infinity,
  ): number {
    const fl = this.flow, g = fl.g, fluid = this.fluid, rho = fl.prob.rho;
    const { nx, ny, nz, n } = g;
    const L: Level = {
      nx, ny, nz,
      gx: new Float64Array((nx + 1) * ny * nz), gy: new Float64Array(nx * (ny + 1) * nz), gz: new Float64Array(nx * ny * (nz + 1)),
      fx: new Float64Array((nx + 1) * ny * nz), fy: new Float64Array(nx * (ny + 1) * nz), fz: new Float64Array(nx * ny * (nz + 1)),
      gb: new Float64Array(n), sp: new Float64Array(n), diag: new Float64Array(n),
      ...(fl.per.some((x) => x) ? { periodic: fl.per } : {}),
    };
    const sp = L.sp!; // all diagonal terms here are cell-local (see Level.sp)
    const b = new Float64Array(n);
    const Gam = new Float64Array(n);
    for (let c = 0; c < n; c++) if (fluid[c]) Gam[c] = gamma(c);
    const C = [g.xc, g.yc, g.zc], D = [g.dx, g.dy, g.dz], N = [nx, ny, nz];
    const G = [L.gx, L.gy, L.gz], Fa = [L.fx!, L.fy!, L.fz!];
    for (let a = 0; a < 3; a++) {
      const [d0, d1, d2] = fl.fd[a]!;
      const [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
      const u = fl.vel[a]!;
      for (let k = 0; k < d2; k++)
        for (let j = 0; j < d1; j++)
          for (let i = 0; i < d0; i++) {
            const f = i + d0 * (j + d1 * k);
            const ijk = [i, j, k], t = ijk[a]!;
            const area = D[b1]![ijk[b1]!]! * D[b2]![ijk[b2]!]! * (fl.prob.apert ? fl.prob.apert[a][f]! : 1);
            const Fv = rho * u[f]! * area;
            const pa = fl.per[a]!;
            if ((t > 0 || pa) && t < N[a]!) {
              const lo = [...ijk];
              lo[a] = t === 0 ? N[a]! - 1 : t - 1;
              const cL = g.idx(lo[0]!, lo[1]!, lo[2]!), cU = g.idx(i, j, k);
              if (!fluid[cL] || !fluid[cU]) continue;
              const dist = t === 0 ? 0.5 * (D[a]![0]! + D[a]![N[a]! - 1]!) : C[a]![t]! - C[a]![t - 1]!;
              G[a]![f] = (0.5 * (Gam[cL]! + Gam[cU]!) * area) / dist;
              Fa[a]![f] = Fv;
              if (t === 0) { const s = a === 0 ? 1 : a === 1 ? d0 : d0 * d1; G[a]![f + N[a]! * s] = G[a]![f]!; Fa[a]![f + N[a]! * s] = Fv; } // see Level.periodic
              continue;
            }
            if (pa) continue;
            if (Fv === 0) continue;
            const ci = [...ijk];
            ci[a] = t === 0 ? 0 : N[a]! - 1;
            const c = g.idx(ci[0]!, ci[1]!, ci[2]!);
            if (!fluid[c]) continue;
            const into = t === 0 ? Fv : -Fv;
            // [inlet value, value entering through outlets / openings]
            if (into > 0) b[c] += into * (typeof phiIn === "number" ? phiIn : fl.status[a]![f] === 2 ? phiIn[1] : phiIn[0]);
            else sp[c] -= into;
          }
    }
    let dmax = 0;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = g.idx(i, j, k);
          if (!fluid[c]) { sp[c] = 1; b[c] = phi[c]!; continue; }
          const s = source(c, i, j, k);
          sp[c] += s.sp;
          b[c] += s.su;
        }
    fillDiag(L);
    for (let c = 0; c < n; c++) if (fluid[c]) dmax = Math.max(dmax, L.diag[c]!);
    const alpha = this.relax;
    for (let c = 0; c < n; c++) {
      if (!fluid[c]) continue;
      const fv = fixed ? fixed(c) : NaN;
      if (!Number.isNaN(fv)) {
        const big = 1e8 * dmax;
        sp[c] += big; L.diag[c] += big; b[c] += big * fv;
        continue;
      }
      const extra = (L.diag[c]! * (1 - alpha)) / alpha;
      sp[c] += extra; L.diag[c] += extra; b[c] += extra * phi[c]!;
    }
    // Solve for the correction from the current phi: the residual b - A phi is small on the pinned and
    // heavily relaxed rows, so the relative tolerance measures the equations' actual imbalance (a
    // tolerance on ||b|| would be met by the relaxation and penalty terms alone).
    const mg = buildMg(L, { coarse: "series", semi: strengthSemi(0.25) });
    const apply = (xv: Float64Array, y: Float64Array) => applyEnergy(L, xv, y);
    const r0 = new Float64Array(n);
    apply(phi, r0);
    for (let c = 0; c < n; c++) r0[c] = b[c]! - r0[c]!;
    const dx = new Float64Array(n);
    const r = bicgstab(apply, r0, dx, mg.precond, tol, 200);
    for (let c = 0; c < n; c++) {
      if (!fluid[c]) continue;
      const old = phi[c]!;
      phi[c] = Math.min(Math.max(old + dx[c]!, floor, old / maxRatio), old * maxRatio);
    }
    return r.iterations;
  }

  /** Turbulent thermal conductivity per fluid cell, rho cp nu_t / Pr_t (for the energy equation). */
  turbulentConductivity(cp: number, prt = 0.85): Float64Array {
    const rho = this.flow.prob.rho;
    return Float64Array.from(this.nut, (v) => (rho * cp * v) / prt);
  }
}
