/** Kinetic (Monte Carlo) atoms on the masked (R, Z) gas grid: EIRENE's method in miniature, the CPU reference for a
 * GPU twin (the blanket's neutron transport is the pattern: reference.ts here, WGSL there, the same PCG stream per
 * history, agreement checked statistically).
 *
 * What it solves: the steady linear Boltzmann equation for atoms in a frozen plasma, per radian of toroidal angle,
 * on the same grid, sources, loss rates and wall albedo as the diffusive model (diffusion2d.ts), so the two can be
 * compared cell by cell. In the collisional limit with a speed-independent CX rate and T_i = T_n it reduces to that
 * model's equation (D = (T_n / m) / nu_cx); away from it (mean free path >~ cell, ballistic atoms in the private flux
 * region and the main chamber, hot CX atoms) it is what the diffusive model approximates.
 *
 * Tracking: exact straight-line flight in 3-D through the toroidal cells (cylinders R = const are quadratic, planes
 * Z = const linear), so curvature and the toroidal escape of fast atoms are in. The top row of the grid (zTop) is a
 * mirror, as in diffusion2d; every other face that leads outside the mask is a wall.
 *
 * Collisions:
 *  - Ionisation and any other absorption (kLoss: core, far SOL) are continuous: the weight decays as
 *    exp(-nu_abs t) along the flight (survival biasing), with Russian roulette below `rouletteBelow` of the birth
 *    weight. Absorbed weight is tallied where it is lost (track-length estimator), so the ionisation source is
 *    exactly the plasma's ionisation sink nu_iz n.
 *  - Charge exchange is analog: a CX event replaces the atom's velocity by an ion's, drawn from the local drifting
 *    Maxwellian (u_par b, T_i). The plasma gains the atom's momentum and energy and loses the ion's (collision
 *    estimator). `nuCx` is the speed-independent rate n_i <sv>_cx of the rate tables (the diffusive model's).
 * Walls: a face absorbs (1 - albedo) of the weight (pumped; tallied on the cell in front of it) and re-emits the rest
 * diffusely (cosine law) either at the wall temperature (flux-weighted half-Maxwellian) or with the atom's energy.
 *
 * Units: densities m^-3, rates m^-3 s^-1, energy W m^-3, momentum N m^-3 (parallel to b); totals are per radian, with
 * cell volume Rc dR dZ, as everywhere in src/neutrals. Ledger: source = ionised + lost to kLoss + pumped + roulette +
 * truncated, exactly per history (roulette's net is zero in expectation only). */
import { E_CHARGE } from "../plasma/formulary";
import { type NeutralGrid2D } from "./diffusion2d";

export interface KineticInput {
  /** Volumetric atom source (m^-3 s^-1), per grid cell (index i * nZ + j). */
  S: Float64Array;
  /** Birth temperature (eV) of the source atoms, isotropic Maxwellian: one value or per cell (e.g. Franck-Condon 3 eV
   * for dissociation, T_i for recombination). */
  sourceTemp: number | Float64Array;
  /** Ionisation frequency n_e <sv>_iz (1/s), per cell. */
  nuIz: Float64Array;
  /** Charge-exchange frequency n_i <sv>_cx (1/s), per cell. */
  nuCx: Float64Array;
  /** Other absorption (1/s) per cell: plasma the tubes do not represent (core, far SOL). */
  kLoss?: Float64Array;
  /** Ion temperature (eV) per cell: the velocity a CX atom takes. */
  Ti: Float64Array;
  /** Ion parallel flow (m/s) and the unit vector along B, (R, Z, phi) components, per cell. Omitted: no flow. */
  flow?: { upar: Float64Array; bR: Float64Array; bZ: Float64Array; bPhi: Float64Array };
  /** Atom mass (kg). */
  mass: number;
  /** Albedo of the wall face centred at (R, Z) (default 1: everything returns). */
  albedo?: (R: number, Z: number) => number;
  /** Of what a wall face absorbs, the fraction that comes back as another species (atoms recombining into molecules),
   * reported per cell as wallReturn, as in diffusion2d. Default 0. */
  returnFraction?: (R: number, Z: number) => number;
  /** Re-emission of the returned atoms: a flux-weighted half-Maxwellian at `temp` (eV), or "keep" the atom's speed. */
  wall?: { kind: "thermal"; temp: number } | { kind: "keep" };
  histories: number;
  seed?: number;
  /** Batches for the statistical error (default 10). */
  batches?: number;
  /** Roulette threshold and survival weight, as fractions of the birth weight (defaults 0.01, 0.1). rouletteBelow 0:
   * no roulette; a history ends below `cutoff` x its birth weight (default 1e-9) and the remainder is tallied as
   * truncated, so every tally is deterministic given the flights and the particle ledger closes to ~cutoff (coupled
   * use: the tubes' ionisation from n is then exactly the Monte Carlo's). */
  rouletteBelow?: number;
  cutoff?: number;
  rouletteSurvive?: number;
  /** Flight segments per history before it is truncated (tallied as `truncated`; default 1e6). */
  maxSegments?: number;
}

export interface KineticSolution {
  /** Atom density (m^-3), track-length estimator. */
  n: Float64Array;
  /** Ionisation (= the plasma's ion source) and CX event rate (m^-3 s^-1). */
  iz: Float64Array;
  cx: Float64Array;
  /** Energy (W m^-3) and parallel momentum (N m^-3) the ions gain: atoms ionised (their kinetic energy and momentum)
   * plus CX (atom in, ion out). */
  ionEnergy: Float64Array;
  ionMomentum: Float64Array;
  /** Density-weighted mean kinetic energy (eV) of the atoms; 3/2 T_n,eff for a Maxwellian. */
  meanEnergy: Float64Array;
  /** Density-weighted mean atom velocity along b (m/s); 0 without `flow`. */
  meanVpar: Float64Array;
  /** Absorbed at a wall per cell in front of the face (s^-1 per radian), and the part of it returned as another species
   * (returnFraction); the rest is pumped. */
  wallFlux: Float64Array;
  wallReturn: Float64Array;
  /** Atom energy ledger (W per radian): born + re-emitted at walls = given to ions (ionised atoms' energy + CX, net) +
   * carried into walls + lost to kLoss + roulette + truncated; residual is rounding. */
  energy: { born: number; wallOut: number; toIons: number; wallIn: number; loss: number; roulette: number; truncated: number; residual: number };
  /** Per radian, s^-1. residual = source - (ionised + loss + pumped + roulette + truncated): rounding only. */
  balance: { source: number; ionised: number; loss: number; pumped: number; roulette: number; truncated: number; residual: number };
  /** Batch standard error of the mean, relative: per cell for n (NaN where no batch scored), and of the total ionised. */
  relErr: { n: Float64Array; ionised: number };
  histories: number;
  segments: number;
}

/** PCG32 stream per history: the same generator as the blanket's HistoryRng (neutron/reference.ts), so a WGSL twin
 * reproduces each history until f32 rounding parts them. */
export class KineticRng {
  private s: number;
  constructor(seed: number, history: number) { this.s = pcgHash((pcgHash(seed >>> 0) ^ (history >>> 0)) >>> 0); }
  /** Uniform in (0, 1), 24 random bits (exact in f32). */
  next(): number {
    this.s = (Math.imul(this.s, 747796405) + 2891336453) >>> 0;
    return ((pcgOut(this.s) >>> 8) + 0.5) / 16777216;
  }
  /** Standard normal (Box-Muller; one of the pair). */
  normal(): number { return Math.sqrt(-2 * Math.log(this.next())) * Math.cos(2 * Math.PI * this.next()); }
}
function pcgOut(state: number): number {
  const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}
function pcgHash(x: number): number { return pcgOut((Math.imul(x >>> 0, 747796405) + 2891336453) >>> 0); }

const EPS = 1e-12; // m: a crossing closer than this is the one just made

export function solveKinetic(grid: NeutralGrid2D, inp: KineticInput): KineticSolution {
  const { nR, nZ, dR, dZ, Rc, Zc, index } = grid;
  const R0 = Rc[0] - dR / 2, Z0 = Zc[0] - dZ / 2, nC = nR * nZ;
  const V = (c: number) => Rc[Math.floor(c / nZ)] * dR * dZ;
  const m = inp.mass, kLoss = inp.kLoss, flow = inp.flow;
  const wall = inp.wall ?? { kind: "keep" as const };
  const albedo = inp.albedo ?? (() => 1);
  const B = Math.max(1, Math.floor(inp.batches ?? 10)), H = inp.histories;
  const rLow = inp.rouletteBelow ?? 0.01, rSurv = inp.rouletteSurvive ?? 0.1, maxSeg = inp.maxSegments ?? 1e6, cut = inp.cutoff ?? 1e-9;
  const retFrac = inp.returnFraction;
  const seed = inp.seed ?? 12345;

  // Source CDF over open cells.
  const cells: number[] = [], cdf: number[] = [];
  let source = 0;
  for (let c = 0; c < nC; c++) if (index[c] >= 0 && inp.S[c] > 0) { source += inp.S[c] * V(c); cells.push(c); cdf.push(source); }
  const n = new Float64Array(nC), iz = new Float64Array(nC), cx = new Float64Array(nC), eI = new Float64Array(nC), mI = new Float64Array(nC);
  const eTrack = new Float64Array(nC), vTrack = new Float64Array(nC), wallFlux = new Float64Array(nC), wallReturn = new Float64Array(nC);
  let eBorn = 0, eWallOut = 0, eToIons = 0, eWallIn = 0, eLoss = 0, eRoul = 0, eTrunc = 0;
  const nB = new Float64Array(B * nC), izB = new Float64Array(B);
  let ionised = 0, loss = 0, pumped = 0, roulette = 0, truncated = 0, segments = 0;
  if (!(source > 0) || H <= 0) {
    return { n, iz, cx, ionEnergy: eI, ionMomentum: mI, meanEnergy: new Float64Array(nC), meanVpar: vTrack, wallFlux, wallReturn, energy: { born: 0, wallOut: 0, toIons: 0, wallIn: 0, loss: 0, roulette: 0, truncated: 0, residual: 0 }, balance: { source: 0, ionised: 0, loss: 0, pumped: 0, roulette: 0, truncated: 0, residual: 0 }, relErr: { n: new Float64Array(nC).fill(NaN), ionised: NaN }, histories: H, segments: 0 };
  }
  const w0 = source / H; // per radian per second, carried by each history
  const half = E_CHARGE / m; // v^2 = 2 E e / m  <->  E (eV) = 0.5 m v^2 / e

  for (let h = 0; h < H; h++) {
    const rng = new KineticRng(seed, h), b = h % B;
    // Birth cell, then a point uniform in its toroidal volume (pdf ~ R) at phi = 0.
    const u0 = rng.next() * source;
    let lo = 0, hi = cdf.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < u0) lo = mid + 1; else hi = mid; }
    let c = cells[lo], i = Math.floor(c / nZ), j = c - i * nZ;
    const Rm = R0 + i * dR, Rp = Rm + dR;
    let x = Math.sqrt(Rm * Rm + rng.next() * (Rp * Rp - Rm * Rm)), y = 0, z = Z0 + (j + rng.next()) * dZ;
    const Ts = typeof inp.sourceTemp === "number" ? inp.sourceTemp : inp.sourceTemp[c];
    const vs = Math.sqrt((Ts * E_CHARGE) / m);
    let vx = vs * rng.normal(), vy = vs * rng.normal(), vz = vs * rng.normal();
    let w = w0, seg = 0;
    eBorn += w0 * 0.5 * m * (vx * vx + vy * vy + vz * vz);
    while (w > 0) {
      if (++seg > maxSeg) { truncated += w; eTrunc += w * 0.5 * m * (vx * vx + vy * vy + vz * vz); w = 0; break; }
      segments++;
      const v = Math.sqrt(vx * vx + vy * vy + vz * vz);
      const ux = vx / v, uy = vy / v, uz = vz / v;
      // Distances (m) to the cell's four faces along the flight.
      const cm = R0 + i * dR, cp = cm + dR, zm = Z0 + j * dZ, zp = zm + dZ;
      let tz = Infinity, face = -1;
      if (uz > 0) { tz = (zp - z) / uz; face = 3; } else if (uz < 0) { tz = (zm - z) / uz; face = 2; }
      if (tz < EPS) tz = EPS;
      let t = tz;
      const a = ux * ux + uy * uy;
      if (a > 1e-30) {
        const bq = 2 * (x * ux + y * uy), rr = x * x + y * y;
        // Outer cylinder: inside it, one root ahead (the larger).
        const co = rr - cp * cp, dO = bq * bq - 4 * a * co;
        if (co >= 0 && bq >= 0) { t = EPS; face = 1; } // on (or rounded past) the outer face, heading out
        else if (dO >= 0) {
          const s = Math.sqrt(dO), r1 = bq > 0 ? (-2 * co) / (bq + s) : (-bq + s) / (2 * a); // the root ahead, stably
          if (r1 > EPS && r1 < t) { t = r1; face = 1; }
        }
        // Inner cylinder: hit only when heading inward and the line comes within cm of the axis (smaller root).
        if (cm > 0 && bq < 0) {
          const ci = rr - cm * cm, dI = bq * bq - 4 * a * ci;
          if (dI >= 0) {
            const s = Math.sqrt(dI), q = -0.5 * (bq - s); // bq < 0: q > 0, roots q / a (far) and ci / q (near)
            const r0 = ci / q;
            if (r0 > EPS && r0 < t) { t = r0; face = 0; }
          }
        }
      }
      if (face < 0) throw new Error(`solveKinetic: no face ahead in cell (${i}, ${j})`);
      // Next CX (analog) and the continuous absorption along the flight.
      const nuCx = inp.nuCx[c], nuIz = inp.nuIz[c], nuL = kLoss ? kLoss[c] : 0, nuA = nuIz + nuL;
      const sCx = nuCx > 0 ? (-Math.log(rng.next()) * v) / nuCx : Infinity;
      const collide = sCx < t;
      const s = collide ? sCx : t, tau = s / v;
      const decay = nuA > 0 ? Math.exp(-nuA * tau) : 1;
      const track = nuA > 0 ? (w * (1 - decay)) / nuA : w * tau; // integral of w dt over the flight
      const E = (0.5 * v * v) / half; // eV
      const EJ = 0.5 * m * v * v;
      n[c] += track; nB[b * nC + c] += track; eTrack[c] += track * E;
      // Parallel velocity of the flight: b is per cell but e_R, e_phi turn along it; the midpoint is exact to O(s/R)^2.
      const vp = flow ? vPar(flow, c, x + 0.5 * ux * s, y + 0.5 * uy * s, vx, vy, vz) : 0;
      if (flow) vTrack[c] += track * vp;
      if (nuA > 0) {
        const absorbed = w * (1 - decay), wIz = (absorbed * nuIz) / nuA;
        iz[c] += wIz; ionised += wIz; izB[b] += wIz; loss += absorbed - wIz;
        eToIons += wIz * EJ; eLoss += (absorbed - wIz) * EJ;
        if (wIz > 0) {
          eI[c] += wIz * EJ;
          if (flow) mI[c] += wIz * m * vp;
        }
        w *= decay;
      }
      x += ux * s; y += uy * s; z += uz * s;
      if (collide) {
        // CX: the atom becomes an ion of the local drifting Maxwellian.
        cx[c] += w;
        const vt = Math.sqrt((inp.Ti[c] * E_CHARGE) / m);
        let nx = vt * rng.normal(), ny = vt * rng.normal(), nz = vt * rng.normal();
        if (flow) {
          const R = Math.hypot(x, y), eRx = x / R, eRy = y / R, up = flow.upar[c];
          nx += up * (flow.bR[c] * eRx - flow.bPhi[c] * eRy);
          ny += up * (flow.bR[c] * eRy + flow.bPhi[c] * eRx);
          nz += up * flow.bZ[c];
          mI[c] += w * m * (vPar(flow, c, x, y, vx, vy, vz) - vPar(flow, c, x, y, nx, ny, nz));
        }
        const dE = w * 0.5 * m * (v * v - (nx * nx + ny * ny + nz * nz));
        eI[c] += dE; eToIons += dE;
        vx = nx; vy = ny; vz = nz;
      } else {
        // Cross the face: the next cell, a mirror (the top row) or a wall.
        const ni = face === 0 ? i - 1 : face === 1 ? i + 1 : i, nj = face === 2 ? j - 1 : face === 3 ? j + 1 : j;
        if (nj >= nZ) { vz = -vz; z = zp - EPS; }
        else if (ni >= 0 && nj >= 0 && ni < nR && index[ni * nZ + nj] >= 0) { i = ni; j = nj; c = i * nZ + j; }
        else {
          const R = Math.hypot(x, y);
          const fR = face <= 1 ? (face === 0 ? cm : cp) : Rc[i], fZ = face <= 1 ? Zc[j] : face === 2 ? zm : zp;
          const al = albedo(fR, fZ), lost = w * (1 - al);
          pumped += lost; wallFlux[c] += lost; w -= lost;
          if (retFrac && lost > 0) wallReturn[c] += lost * retFrac(fR, fZ);
          eWallIn += (lost + w) * 0.5 * m * v * v; // everything arriving; the re-emitted part comes back as wallOut
          if (!(w > 0)) break;
          // Diffuse re-emission into the cell: normal component along -outward normal.
          const eRx = x / R, eRy = y / R;
          let nRx: number, nRy: number, nZn: number; // inward unit normal
          let t1x: number, t1y: number, t1z: number, t2x: number, t2y: number, t2z: number;
          if (face <= 1) {
            const sg = face === 1 ? -1 : 1;
            nRx = sg * eRx; nRy = sg * eRy; nZn = 0;
            t1x = -eRy; t1y = eRx; t1z = 0; t2x = 0; t2y = 0; t2z = 1;
          } else {
            nRx = 0; nRy = 0; nZn = face === 3 ? -1 : 1;
            t1x = eRx; t1y = eRy; t1z = 0; t2x = -eRy; t2y = eRx; t2z = 0;
          }
          let vn: number, v1: number, v2: number;
          if (wall.kind === "thermal") {
            const vt = Math.sqrt((wall.temp * E_CHARGE) / m);
            vn = vt * Math.sqrt(-2 * Math.log(rng.next())); v1 = vt * rng.normal(); v2 = vt * rng.normal();
          } else {
            const ct = Math.sqrt(rng.next()), st = Math.sqrt(1 - ct * ct), ph = 2 * Math.PI * rng.next();
            vn = v * ct; v1 = v * st * Math.cos(ph); v2 = v * st * Math.sin(ph);
          }
          vx = vn * nRx + v1 * t1x + v2 * t2x; vy = vn * nRy + v1 * t1y + v2 * t2y; vz = vn * nZn + v1 * t1z + v2 * t2z;
          eWallOut += w * 0.5 * m * (vx * vx + vy * vy + vz * vz);
          // Nudge off the face so the next flight starts strictly inside the cell.
          if (face <= 1) { const Rn = face === 1 ? cp - EPS : cm + EPS; x = eRx * Rn; y = eRy * Rn; } else z = face === 3 ? zp - EPS : zm + EPS;
        }
      }
      // Russian roulette on the decayed weight (or the deterministic cutoff).
      const Ek = 0.5 * m * (vx * vx + vy * vy + vz * vz);
      if (rLow <= 0) { if (w > 0 && w < cut * w0) { truncated += w; eTrunc += w * Ek; w = 0; } }
      else if (w > 0 && w < rLow * w0) {
        if (rng.next() < w / (rSurv * w0)) { roulette -= rSurv * w0 - w; eRoul -= (rSurv * w0 - w) * Ek; w = rSurv * w0; }
        else { roulette += w; eRoul += w * Ek; w = 0; }
      }
    }
  }

  const meanEnergy = new Float64Array(nC), relN = new Float64Array(nC).fill(NaN);
  for (let c = 0; c < nC; c++) {
    if (index[c] < 0) continue;
    const vol = V(c);
    meanEnergy[c] = n[c] > 0 ? eTrack[c] / n[c] : 0;
    vTrack[c] = n[c] > 0 ? vTrack[c] / n[c] : 0;
    if (n[c] > 0) {
      let s1 = 0, s2 = 0;
      for (let b = 0; b < B; b++) { const y = nB[b * nC + c] * B; s1 += y; s2 += y * y; }
      const mu = s1 / B, varM = B > 1 ? Math.max(0, s2 / B - mu * mu) / (B - 1) : NaN;
      relN[c] = mu > 0 ? Math.sqrt(varM) / mu : NaN;
    }
    n[c] /= vol; iz[c] /= vol; cx[c] /= vol; eI[c] /= vol; mI[c] /= vol;
  }
  let s1 = 0, s2 = 0;
  for (let b = 0; b < B; b++) { const y = izB[b] * B; s1 += y; s2 += y * y; }
  const muI = s1 / B, relI = muI > 0 && B > 1 ? Math.sqrt(Math.max(0, s2 / B - muI * muI) / (B - 1)) / muI : NaN;
  const residual = source - (ionised + loss + pumped + roulette + truncated);
  const eRes = eBorn + eWallOut - (eToIons + eWallIn + eLoss + eRoul + eTrunc);
  const energy = { born: eBorn, wallOut: eWallOut, toIons: eToIons, wallIn: eWallIn, loss: eLoss, roulette: eRoul, truncated: eTrunc, residual: eRes };
  return { n, iz, cx, ionEnergy: eI, ionMomentum: mI, meanEnergy, meanVpar: vTrack, wallFlux, wallReturn, energy, balance: { source, ionised, loss, pumped, roulette, truncated, residual }, relErr: { n: relN, ionised: relI }, histories: H, segments };
}

/** Velocity component along the cell's b at position (x, y). */
function vPar(f: NonNullable<KineticInput["flow"]>, c: number, x: number, y: number, vx: number, vy: number, vz: number): number {
  const R = Math.hypot(x, y), eRx = x / R, eRy = y / R;
  const vR = vx * eRx + vy * eRy, vP = -vx * eRy + vy * eRx;
  return vR * f.bR[c] + vz * f.bZ[c] + vP * f.bPhi[c];
}
