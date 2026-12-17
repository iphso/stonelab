// Fast thermal tier for the VV cooling channel and the bulk blanket: the 1-D
// slab estimate of Sorbom et al. 2015 (ARC, arXiv 1409.3540, Sec. 5.4, eqs. 30-33),
// driven by the transport's per-layer heating instead of the paper's MCNP Table 6.
//
//   channel:  T_out = T_in + (P_vv / 2) / (mdot cp)          (two poloidal halves)
//   wall:     T_vv,max = T_out + dT_film + q (t_vv / k_vv) + q_pl (t_fw / k_fw) ...
//   film:     Dittus-Boelter, Nu = 0.023 Re^0.8 Pr^0.4, Dh = 2 x channel gap
//   bulk:     T_bulk,out = T_in + (P_vv + P_blanket) / (mdot_bulk cp)
//
// P_vv is everything deposited in the VV (first wall through outer VV, plus the
// plasma's radiated heat on the first wall). The paper's peak-Inconel figure
// (1030 K) is at the inner VV's plasma side; its eq. 31 has no tungsten term, we
// report the tile's own drop separately.

import { lyonLiquidMetal, PR_LIQUID_METAL } from "../thermal/convection.js";
import type { FluidProps } from "../thermal/materials.js";

/** A temperature-dependent coolant frozen at one temperature, for this tier's constants. */
export function propsAt(f: FluidProps, T: number): FlibeProps {
  return { rho: f.rho(T), cp: f.cp, mu: f.mu(T), k: f.k(T) };
}

export interface FlibeProps { rho: number; cp: number; mu: number; k: number }

/** FLiBe at ~950 K (Sorbom 2015 Table 5; the FESTIM ARC study uses the same). */
export const FLIBE: FlibeProps = { rho: 1940, cp: 2400, mu: 0.006, k: 1.0 };

/** Inconel 718 conductivity, W/m/K: linear fit to the Special Metals datasheet
 * (11.4 at 300 K, ~23 at 1100 K). */
export const kInconel718 = (T: number) => 11.4 + 0.0145 * (T - 300);
/** Tungsten, W/m/K, ~110 near 1000 K. */
export const kTungsten = (T: number) => 174 - 0.064 * (T - 300);

export interface ThermalInputs {
  /** Heating per layer, MW (transport output). */
  heatingMW: { fw: number; vv_in: number; channel: number; be: number; vv_out: number; blanket: number };
  /** Plasma radiative + charge-exchange heat flux on the first wall, MW/m^2 (paper: 0.2). */
  qPlasma: number;
  /** First-wall area, m^2. */
  wallArea: number;
  /** Major radius for the channel's toroidal flow area, m. */
  R0: number;
  channelGap: number; fwThick: number; vvInThick: number;
  channelVelocity: number; tIn: number;
  bulkMassFlow: number;
  flibe?: FlibeProps;
}

export interface ThermalResult {
  channelMassFlow: number;
  channelOutlet: number;
  Re: number; Pr: number; Nu: number; hFilm: number;
  wallHeatFlux: number;
  dTFilm: number; dTVv: number; dTFw: number;
  vvMax: number; fwSurface: number;
  bulkOutlet: number;
}

export function vvThermal(inp: ThermalInputs): ThermalResult {
  const f = inp.flibe ?? FLIBE;
  const h = inp.heatingMW;
  const pVv = (h.fw + h.vv_in + h.channel + h.be + h.vv_out) * 1e6 + inp.qPlasma * 1e6 * inp.wallArea;
  const area = inp.channelGap * 2 * Math.PI * inp.R0;
  const mdot = f.rho * inp.channelVelocity * area;
  const tOut = inp.tIn + 0.5 * pVv / (mdot * f.cp);
  const Dh = 2 * inp.channelGap;
  const Re = (f.rho * inp.channelVelocity * Dh) / f.mu;
  const Pr = (f.mu * f.cp) / f.k;
  // Dittus-Boelter; liquid metals (Pr < 0.1) take Lyon's correlation (thermal/convection.ts)
  const Nu = Pr < PR_LIQUID_METAL ? lyonLiquidMetal(Re, Pr) : 0.023 * Math.pow(Re, 0.8) * Math.pow(Pr, 0.4);
  const hFilm = (Nu * f.k) / Dh;
  // heat crossing the inner VV into the channel: plasma flux plus what the tile and
  // inner VV absorb, spread over the wall
  const q = inp.qPlasma * 1e6 + ((h.fw + h.vv_in) * 1e6) / inp.wallArea;
  const dTFilm = q / hFilm;
  // conduction drop through the inner VV, evaluated at its mean temperature (2 passes)
  let dTVv = 0;
  for (let i = 0; i < 3; i++) dTVv = (q * inp.vvInThick) / kInconel718(tOut + dTFilm + dTVv / 2);
  const vvMax = tOut + dTFilm + dTVv;
  const qFw = inp.qPlasma * 1e6 + (h.fw * 1e6) / inp.wallArea / 2;
  const dTFw = (qFw * inp.fwThick) / kTungsten(vvMax);
  // the VV channels exhaust into the tank, so the bulk carries everything:
  // Sorbom's 900 K outlet is this balance at 18 x 0.3 m^2 x 0.2 m/s
  const bulkOutlet = inp.tIn + (pVv + h.blanket * 1e6) / (inp.bulkMassFlow * f.cp);
  return { channelMassFlow: mdot, channelOutlet: tOut, Re, Pr, Nu, hFilm, wallHeatFlux: q,
    dTFilm, dTVv, dTFw, vvMax, fwSurface: vvMax + dTFw, bulkOutlet };
}

/** Surface area of a Miller-D torus, m^2 (Pappus on the poloidal perimeter). */
export function millerArea(R0m: number, am: number, kappa: number, delta: number, n = 720): number {
  const sd = Math.asin(delta);
  let area = 0;
  let pr = R0m + am, pz = 0;
  for (let i = 1; i <= n; i++) {
    const t = (2 * Math.PI * i) / n;
    const r = R0m + am * Math.cos(t + sd * Math.sin(t)), z = kappa * am * Math.sin(t);
    area += 2 * Math.PI * 0.5 * (r + pr) * Math.hypot(r - pr, z - pz);
    pr = r; pz = z;
  }
  return area;
}
