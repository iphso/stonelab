// Forced convection in ducts: Nusselt correlations and Darcy friction factors.
// Generic (any fluid/duct); Nu and Re are based on the hydraulic diameter.

export type NusseltCorrelation = "dittus-boelter" | "gnielinski";

export interface ConvectionState {
  Re: number;
  Pr: number;
  Nu: number;
  /** Film coefficient, W/m^2/K. */
  h: number;
  /** Darcy friction factor. */
  f: number;
  /** false when Re or Pr is outside the correlation's stated range. */
  inRange: boolean;
  laminar: boolean;
}

/** Dittus-Boelter (heating), Nu = 0.023 Re^0.8 Pr^0.4. Stated range Re > 1e4,
 * 0.6 < Pr < 160, L/D > 10. Ambrosek et al. 2009 found FLiNaK in Inconel within +-15%. */
export function dittusBoelter(Re: number, Pr: number): number {
  return 0.023 * Math.pow(Re, 0.8) * Math.pow(Pr, 0.4);
}

/** Liquid metals (Pr < 0.1): Lyon (1951) uniform-flux form, Nu = 7 + 0.025 Pe^0.8, Pe = Re Pr.
 * Turbulent eddies carry little heat at low Pr, so Dittus-Boelter overpredicts several-fold
 * there. A transverse magnetic field damps turbulence further (not included: MHD). */
export function lyonLiquidMetal(Re: number, Pr: number): number {
  return 7 + 0.025 * Math.pow(Re * Pr, 0.8);
}
export const PR_LIQUID_METAL = 0.1;

/** Petukhov smooth-tube Darcy friction factor, f = (0.790 ln Re - 1.64)^-2 (3e3 < Re < 5e6). */
export function petukhovFriction(Re: number): number {
  const d = 0.79 * Math.log(Re) - 1.64;
  return 1 / (d * d);
}

/** Gnielinski (1976): Nu = (f/8)(Re-1000)Pr / (1 + 12.7 sqrt(f/8)(Pr^(2/3)-1)),
 * f from Petukhov. Stated range 3e3 < Re < 5e6, 0.5 < Pr < 2000. */
export function gnielinski(Re: number, Pr: number): number {
  const f8 = petukhovFriction(Re) / 8;
  return (f8 * (Re - 1000) * Pr) / (1 + 12.7 * Math.sqrt(f8) * (Math.pow(Pr, 2 / 3) - 1));
}

/** Laminar, fully developed, parallel plates, uniform flux on both walls (Nu on Dh = 2 gap). */
export const NU_LAMINAR_PLATES = 8.235;
/** Laminar parallel-plate Darcy friction, f Re = 96. */
export const FRE_LAMINAR_PLATES = 96;
export const RE_TRANSITION = 2300;

/** Film coefficient and friction for a duct with hydraulic diameter dh. */
export function ductConvection(
  correlation: NusseltCorrelation,
  rho: number, velocity: number, dh: number, mu: number, cp: number, k: number,
  out: ConvectionState = { Re: 0, Pr: 0, Nu: 0, h: 0, f: 0, inRange: true, laminar: false },
): ConvectionState {
  const Re = (rho * Math.abs(velocity) * dh) / mu;
  const Pr = (cp * mu) / k;
  let Nu: number, f: number, inRange: boolean;
  const laminar = Re < RE_TRANSITION;
  if (laminar) {
    Nu = NU_LAMINAR_PLATES; f = FRE_LAMINAR_PLATES / Math.max(Re, 1e-12); inRange = true;
  } else if (Pr < PR_LIQUID_METAL) {
    // whatever correlation was asked for, a liquid metal gets the liquid-metal one
    Nu = lyonLiquidMetal(Re, Pr); f = petukhovFriction(Re); inRange = Re >= 1e4;
  } else if (correlation === "dittus-boelter") {
    Nu = dittusBoelter(Re, Pr); f = petukhovFriction(Re); inRange = Re >= 1e4 && Pr >= 0.6 && Pr <= 160;
  } else {
    Nu = gnielinski(Re, Pr); f = petukhovFriction(Re); inRange = Re >= 3e3 && Re <= 5e6 && Pr >= 0.5 && Pr <= 2000;
  }
  out.Re = Re; out.Pr = Pr; out.Nu = Nu; out.h = (Nu * k) / dh; out.f = f; out.inRange = inRange; out.laminar = laminar;
  return out;
}

/** Hartmann number Ha = B L sqrt(sigma/mu) with L the half-gap. */
export function hartmann(B: number, halfGap: number, sigma: number, mu: number): number {
  return B * halfGap * Math.sqrt(sigma / mu);
}
/** Stuart (interaction) number N = sigma B^2 L / (rho v). */
export function stuart(B: number, halfGap: number, sigma: number, rho: number, velocity: number): number {
  return (sigma * B * B * halfGap) / (rho * Math.abs(velocity));
}
