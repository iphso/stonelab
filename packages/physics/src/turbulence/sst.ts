// Menter's k-omega SST, 2003 form (Menter, Kuntz & Langtry 2003), term for term OpenFOAM-10's
// kOmegaSST (incompressible): the closure shared by every StoneLab RANS solver. This is the TS
// twin of the Python reference, src/stonelab/ehd_flow.py (SST, _sst_residual, _sst_initial; the
// spray tube's spray_sst.TubeSST uses the same), so a TS solver and the Python tier agree on the
// model and differ only in discretisation. Pure per-cell functions; no grid, no GPU.
//
//   nu_t   = a1 k / max(a1 omega, b1 F2 sqrt(S2))                  S2 = 2 S:S
//   P_k    = min(nu_t S2, c1 betaStar k omega)                       (production limiter)
//   k:     D k/Dt     = P_k - betaStar omega k + div((nu + sigma_k nu_t) grad k)
//   omega: D omega/Dt = gamma min(S2, (c1/a1) betaStar omega max(a1 omega, b1 F2 sqrt(S2)))
//                       - beta omega^2 + (1 - F1) CD + div((nu + sigma_w nu_t) grad omega)
//   CD     = 2 alphaOmega2 grad k . grad omega / omega;   CD+ = max(CD, 1e-10)
//   F1     = tanh(min(min(max(sqrt k / (betaStar omega y), 500 nu / (y^2 omega)), 4 alphaOmega2 k / (CD+ y^2)), 10)^4)
//   F2     = tanh(min(max(2 sqrt k / (betaStar omega y), 500 nu / (y^2 omega)), 100)^2)
//   phi    = F1 phi1 + (1 - F1) phi2 for alphaK, alphaOmega, beta, gamma
// Walls: k zero-flux (kqRWallFunction); omega in wall-adjacent cells from OpenFOAM's
// omegaWallFunction blend, sqrt((6 nu / (beta1 y^2))^2 + (sqrt k / (Cmu^1/4 kappa y))^2); the
// wall cell's production blends to the log-law value above y+ ~ 11.5 (YPLUS_LAM).

/** OpenFOAM's kOmegaSST defaults (identical to ehd_flow.SST). */
export const SST = {
  alphaK1: 0.85, alphaK2: 1.0, alphaOmega1: 0.5, alphaOmega2: 0.856, beta1: 0.075, beta2: 0.0828,
  gamma1: 5 / 9, gamma2: 0.44, betaStar: 0.09, a1: 0.31, b1: 1.0, c1: 10.0,
} as const;
export const KAPPA = 0.41;
/** OpenFOAM's wall-function E (B = ln E / kappa = 5.57). */
export const SPALDING_E = 9.8;
/** OpenFOAM's laminar/log switch, used as the centre of a smooth blend. */
export const YPLUS_LAM = 11.53;
export const CMU25 = SST.betaStar ** 0.25;

export interface SstBlend {
  F1: number;
  F2: number;
}

/** F1 and F2 at a cell: k, omega, wall distance y, laminar nu, CD = 2 alphaOmega2 grad k . grad omega / omega. */
export function sstBlend(k: number, w: number, y: number, nu: number, CD: number): SstBlend {
  const c = SST;
  const sk = Math.sqrt(k);
  const CDp = Math.max(CD, 1e-10);
  const visc = (500 * nu) / (y * y * w);
  const arg1 = Math.min(Math.min(Math.max(sk / (c.betaStar * w * y), visc), (4 * c.alphaOmega2 * k) / (CDp * y * y)), 10);
  const arg2 = Math.min(Math.max((2 * sk) / (c.betaStar * w * y), visc), 100);
  return { F1: Math.tanh(arg1 ** 4), F2: Math.tanh(arg2 * arg2) };
}

const blend = (F1: number, a: number, b: number) => F1 * (a - b) + b;

export interface SstTerms {
  nut: number;
  /** Diffusivity multipliers: Gamma_k = mu + rho alphaK nu_t, Gamma_omega = mu + rho alphaOmega nu_t. */
  alphaK: number;
  alphaOmega: number;
  beta: number;
  gamma: number;
  /** Production of k (before any wall-cell log-law blend) and the omega production term gamma G/nu. */
  G: number;
  GbyNu: number;
}

/**
 * The SST closure at a cell, given S2 = 2 S:S and the blending functions. SO, when given, replaces
 * S2 in the production terms by S Omega (Kato & Launder 1993; Omega = sqrt(2 W:W)): the same in a
 * shear layer (S = Omega), but zero in irrotational strain, so a jet stagnation point does not make
 * the spurious k that the plain S^2 production does (the stagnation-point anomaly). The nu_t
 * limiter keeps S.
 */
export function sstTerms(k: number, w: number, S2: number, b: SstBlend, SO?: number): SstTerms {
  const c = SST;
  const sS = Math.sqrt(S2);
  const den = Math.max(c.a1 * w, c.b1 * b.F2 * sS);
  const nut = (c.a1 * k) / den;
  return {
    nut,
    alphaK: blend(b.F1, c.alphaK1, c.alphaK2),
    alphaOmega: blend(b.F1, c.alphaOmega1, c.alphaOmega2),
    beta: blend(b.F1, c.beta1, c.beta2),
    gamma: blend(b.F1, c.gamma1, c.gamma2),
    G: nut * (SO ?? S2),
    GbyNu: Math.min(SO ?? S2, (c.c1 / c.a1) * c.betaStar * w * den),
  };
}

/** Limited k production: min(G, c1 betaStar k omega). */
export const sstPk = (G: number, k: number, w: number) => Math.min(G, SST.c1 * SST.betaStar * k * w);

/** omega in a wall-adjacent cell at distance yw from the wall (omegaWallFunction blend). */
export function omegaWall(k: number, nu: number, yw: number): number {
  const vis = (6 * nu) / (SST.beta1 * yw * yw);
  const log = Math.sqrt(k) / (CMU25 * KAPPA * yw);
  return Math.sqrt(vis * vis + log * log);
}

/** Wall-cell production: blend from G (sublayer) to the log-law value above y+ ~ YPLUS_LAM.
 *  utau2 = tau_w / rho from the wall shear the momentum equation applies. */
export function wallProduction(G: number, k: number, nu: number, yw: number, utau2: number): number {
  const Glog = (utau2 * CMU25 * Math.sqrt(k)) / (KAPPA * yw);
  const yplus = (CMU25 * yw * Math.sqrt(k)) / nu;
  const lam = 0.5 * (1 + Math.tanh((yplus - YPLUS_LAM) / 2));
  return (1 - lam) * G + lam * Glog;
}

/** Wall-adjacent cell's y+ from k (the wall-function velocity scale u* = Cmu^1/4 sqrt k). */
export const wallYPlus = (k: number, nu: number, yw: number) => (CMU25 * Math.sqrt(Math.max(k, 0)) * yw) / nu;

/** Effective viscosity for the wall shear of a wall-adjacent cell (OpenFOAM's nutkWallFunction,
 *  mu_w = mu (1 + nut_w / nu) = mu y+ kappa / ln(E y+) above YPLUS_LAM; the laminar mu below it, a
 *  resolved sublayer). Continuous at YPLUS_LAM (kappa y+ = ln(E y+) there). */
export function wallViscosity(muLam: number, k: number, nu: number, yw: number): number {
  const yp = wallYPlus(k, nu, yw);
  return yp > YPLUS_LAM ? (muLam * yp * KAPPA) / Math.log(SPALDING_E * yp) : muLam;
}

/** Kader's (1981) temperature law of the wall, T+ = (T_w - T) rho cp u* / q_w, one formula from the
 *  conductive sublayer (T+ = Pr y+) through the log layer (2.12 ln(1+y+) + beta(Pr)), fitted to data
 *  for Pr 0.007-170. Fluent's enhanced wall treatment uses this blend. */
export function kaderTPlus(yp: number, Pr: number): number {
  if (!(yp > 0)) return 0;
  const py = Pr * yp;
  const G = (0.01 * py ** 4) / (1 + 5 * Pr ** 3 * yp);
  const beta = (3.85 * Pr ** (1 / 3) - 1.3) ** 2 + 2.12 * Math.log(Pr);
  return py * Math.exp(-G) + (2.12 * Math.log(1 + yp) + beta) * Math.exp(-1 / Math.max(G, 1e-300));
}

/** Velocity scale for the thermal wall function of a wall-adjacent cell: the friction velocity of
 *  the momentum wall shear (utauShear, from Spalding's law and the cell speed) where the cell is in
 *  the sublayer or buffer layer, and the k-based u* = Cmu^1/4 sqrt k above it, blended across
 *  y+ = YPLUS_LAM as the GPU momentum wall function blends. The k-based scale stays finite at
 *  separation and impingement, where the wall shear vanishes (as OpenFOAM's
 *  alphatJayatillekeWallFunction), but in the buffer layer k exceeds its log-layer equilibrium (k+
 *  peaks near 4.5 at y+ 12, against 1/sqrt(Cmu) = 3.3) and u* reads up to 1.5x high there. */
export function thermalWallVelocity(k: number, nu: number, yw: number, utauShear: number): number {
  const ustar = CMU25 * Math.sqrt(Math.max(k, 0));
  const lam = 0.5 * (1 + Math.tanh(Math.max(-15, Math.min(15, ((ustar * yw) / nu - YPLUS_LAM) / 2))));
  return (1 - lam) * (Number.isFinite(utauShear) ? utauShear : ustar) + lam * ustar;
}

/** Thermal wall function: the conductivity that carries a wall-adjacent cell's heat flux across its
 *  wall distance yw with the temperature drop of Kader's law at y+ = u* yw / nu, k_w = rho cp u* yw /
 *  T+(y+), u* from thermalWallVelocity. Tends to the laminar k as y+ -> 0 (T+ -> Pr y+), so it is
 *  harmless on a wall-resolved grid. */
export function thermalWallConductivity(kLam: number, rhoCp: number, ustar: number, nu: number, yw: number): number {
  const yp = (ustar * yw) / nu;
  if (!(yp > 1e-3)) return kLam;
  const Pr = (rhoCp * nu) / kLam;
  return Math.max(kLam, (rhoCp * ustar * yw) / kaderTPlus(yp, Pr));
}

/** Coolant conductivity of a cell within the near-wall layer, from the slope of Kader's law averaged
 *  over the cell: k_eff = k Pr dy+ / (T+(y+ + h+/2) - T+(y+ - h+/2)), y the distance to the nearest
 *  wall and h the cell size along the wall normal (a wall cell: its outer half only), both in wall units of u* (thermalWallVelocity of
 *  the nearest wall cell). In the log layer Kader's slope 2.12 / (1 + y+) is the eddy diffusivity of
 *  nu_t = kappa y+ nu with Pr_t = 2.12 kappa = 0.87, so `weight` hands over to the model's
 *  k + rho cp nu_t / Pr_t smoothly: 1 below y+ 30, 0 above 60. Inside y+ ~ 30 the two-equation
 *  model's nu_t on a coarse grid is several times too large (k peaks in the buffer layer), and at
 *  Pr ~ 6 that layer still holds a quarter of the wall-to-bulk temperature drop. */
export function nearWallHeat(kLam: number, rhoCp: number, ustar: number, nu: number, y: number, h: number, wallCell = false): { k: number; weight: number } {
  const yp = (ustar * y) / nu, hp = (ustar * h) / nu;
  if (!(yp < 60) || !(hp > 0)) return { k: kLam, weight: 0 };
  // A wall cell's half towards the wall is the wall face's (thermalWallConductivity); its own k
  // serves the faces away from the wall, so it averages over the outer half only.
  const Pr = (rhoCp * nu) / kLam, lo = wallCell ? yp : Math.max(0, yp - hp / 2), hi = yp + hp / 2;
  const dT = kaderTPlus(hi, Pr) - kaderTPlus(lo, Pr);
  const k = dT > 0 ? Math.max(kLam, (kLam * Pr * (hi - lo)) / dT) : kLam;
  return { k, weight: Math.min(1, Math.max(0, (60 - yp) / 30)) };
}

/** u+ = U / u_tau of a wall-adjacent cell from Spalding's law (sublayer, buffer and log layer in one
 *  formula), y+ = u+ + (1/E)(e^(kappa u+) - 1 - kappa u+ - (kappa u+)^2/2 - (kappa u+)^3/6), given only
 *  Re_P = U yw / nu (y+ = Re_P / u+). F(u+) is increasing and has its root in (0, sqrt(Re_P)]
 *  (y+ >= u+), so a bracketed Newton iteration converges from any start. */
export function spaldingUPlus(reP: number): number {
  if (!(reP > 0)) return 0;
  const kap = KAPPA, iE = 1 / SPALDING_E;
  let lo = 0, hi = Math.sqrt(reP);
  // Start from the log law (a few fixed-point steps of u+ = ln(E Re_P / u+) / kappa), inside the bracket.
  let x = Math.log(SPALDING_E * hi) / kap;
  for (let it = 0; it < 3; it++) x = Math.log(Math.max(SPALDING_E * reP / x, 1.0001)) / kap;
  x = Math.min(Math.max(x, 1e-3 * hi), hi);
  for (let it = 0; it < 60; it++) {
    const kx = kap * x, ex = Math.exp(kx);
    const F = x + iE * (ex - 1 - kx - (kx * kx) / 2 - (kx * kx * kx) / 6) - reP / x;
    if (F > 0) hi = x; else lo = x;
    const dF = 1 + kap * iE * (ex - 1 - kx - (kx * kx) / 2) + reP / (x * x);
    let xn = x - F / dF;
    if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
    if (Math.abs(xn - x) <= 1e-12 * x) return xn;
    x = xn;
  }
  return x;
}

/** Spalding's y+(u+), the explicit direction of the law. */
export function spaldingYPlus(up: number): number {
  const kx = KAPPA * up;
  return up + (Math.exp(kx) - 1 - kx - (kx * kx) / 2 - (kx * kx * kx) / 6) / SPALDING_E;
}

/** u+ at a given y+ by Spalding's law (bracketed Newton; y+ is increasing in u+ and u+ <= y+). */
export function spaldingUPlusAt(yp: number): number {
  if (!(yp > 0)) return 0;
  let lo = 0, hi = yp, x = Math.min(yp, yp < 11 ? yp : Math.log(SPALDING_E * yp) / KAPPA);
  for (let it = 0; it < 60; it++) {
    const F = spaldingYPlus(x) - yp;
    if (F > 0) hi = x; else lo = x;
    const kx = KAPPA * x, dF = 1 + (KAPPA / SPALDING_E) * (Math.exp(kx) - 1 - kx - (kx * kx) / 2);
    let xn = x - F / dF;
    if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
    if (Math.abs(xn - x) <= 1e-12 * Math.max(x, 1e-12)) return xn;
    x = xn;
  }
  return x;
}

/** Eddy viscosity of a cell within the near-wall layer, from the slope of Spalding's law averaged
 *  over the cell: nu_t = nu (dy+ / du+ - 1), y the distance to the nearest wall and h the cell size
 *  along the wall normal, in wall units of the nearest wall cell's u_tau (a wall cell: its outer half
 *  only, since the half towards the wall is the momentum wall function's). Spalding's law becomes the
 *  log law, nu_t = kappa y+ nu, so `weight` hands over to the SST nu_t: 1 below y+ 30, 0 above 60
 *  (a band ending at y+ 30 instead left C_f +24% at a first-cell y+ of 8).
 *  On a coarse grid SST puts several times the true nu_t in the buffer layer (k peaks there), which
 *  with the first cell at y+ ~ 7 raises the channel C_f by 30% (sst_channel). */
export function nearWallEddyViscosity(nu: number, utau: number, y: number, h: number, wallCell = false): { nut: number; weight: number } {
  const yp = (utau * y) / nu, hp = (utau * h) / nu;
  if (!(yp < 60) || !(hp > 0)) return { nut: 0, weight: 0 };
  const lo = wallCell ? yp : Math.max(0, yp - hp / 2), hi = yp + hp / 2;
  const du = spaldingUPlusAt(hi) - spaldingUPlusAt(lo);
  const nut = du > 0 ? Math.max(0, nu * ((hi - lo) / du - 1)) : 0;
  return { nut, weight: Math.min(1, Math.max(0, (60 - yp) / 30)) };
}

/** Wall-shear viscosity from Spalding's law (OpenFOAM's nutUSpaldingWallFunction): with u_tau from
 *  the cell speed U, tau_w = rho u_tau^2 = mu_w U / yw, so mu_w = mu Re_P / u+^2. Equals mu in the
 *  sublayer (u+ = y+) and needs no k, so it holds where k is out of log-layer equilibrium. */
export function spaldingViscosity(muLam: number, U: number, nu: number, yw: number): number {
  const reP = (U * yw) / nu;
  if (reP < 1e-8) return muLam;
  const x = spaldingUPlus(reP);
  return (muLam * reP) / (x * x);
}

/** Inlet / initial values from a turbulence intensity I and a length scale l (OpenFOAM's
 *  turbulentIntensityKineticEnergyInlet and turbulentMixingLengthFrequencyInlet). */
export function sstInlet(U: number, intensity: number, length: number): { k: number; omega: number } {
  const k = 1.5 * (intensity * U) ** 2;
  return { k, omega: Math.sqrt(k) / (CMU25 * length) };
}
