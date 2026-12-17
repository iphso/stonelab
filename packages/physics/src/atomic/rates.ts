/** Collisional-radiative rate tables on (T_e, n_e) grids: smooth log-log bicubic interpolation
 * (rates span tens of decades), clamped to the table (no extrapolation). Used for the hydrogen
 * isotope rates the edge fluid models need and for impurity cooling at the local density.
 * Data: radas (OpenADAS SCD/ACD/CCD/PLT/PRB), exported to JSON. */

import { BicubicSpline } from "../numeric/spline";
import type { RadasSpecies } from "./radas";

const FLOOR = 1e-300;

export class RateTable {
  private readonly spline: BicubicSpline;
  private readonly lnT0: number;
  private readonly lnT1: number;
  private readonly lnN0: number;
  private readonly lnN1: number;

  /** values[iTe][iNe] */
  constructor(Te: ArrayLike<number>, ne: ArrayLike<number>, values: ArrayLike<ArrayLike<number>>) {
    const lnT = Array.from(Te, Math.log), lnN = Array.from(ne, Math.log);
    const nx = lnT.length, ny = lnN.length;
    const f = new Float64Array(nx * ny);
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) f[j * nx + i] = Math.log(Math.max(values[i][j], FLOOR));
    this.spline = new BicubicSpline(lnT, lnN, f);
    this.lnT0 = lnT[0]; this.lnT1 = lnT[nx - 1];
    this.lnN0 = lnN[0]; this.lnN1 = lnN[ny - 1];
  }

  /** Value at (Te [eV], ne [m^-3]), clamped to the table's range. */
  at(Te: number, ne: number): number {
    const x = Math.min(Math.max(Math.log(Te), this.lnT0), this.lnT1);
    const y = Math.min(Math.max(Math.log(ne), this.lnN0), this.lnN1);
    return Math.exp(this.spline.value(x, y));
  }
}

/** Hydrogen-isotope rates: SCD of the neutral, ACD of the ion, resonant CX, line (per n_0 n_e) and
 * recombination + bremsstrahlung (per n_i n_e) radiation. */
export interface HydrogenRatesData {
  Te: number[];
  ne: number[];
  ionisation: number[][];
  recombination: number[][];
  charge_exchange: number[][];
  line_radiation: number[][];
  recombination_radiation: number[][];
}

export class HydrogenRates {
  readonly ionisation: RateTable;
  readonly recombination: RateTable;
  readonly chargeExchange: RateTable;
  readonly lineRadiation: RateTable;
  readonly recombinationRadiation: RateTable;
  constructor(d: HydrogenRatesData) {
    this.ionisation = new RateTable(d.Te, d.ne, d.ionisation);
    this.recombination = new RateTable(d.Te, d.ne, d.recombination);
    this.chargeExchange = new RateTable(d.Te, d.ne, d.charge_exchange);
    this.lineRadiation = new RateTable(d.Te, d.ne, d.line_radiation);
    this.recombinationRadiation = new RateTable(d.Te, d.ne, d.recombination_radiation);
  }
}

/** Impurity cooling L_z(T_e, n_e) (W m^3) at the table's fixed n_e tau. */
export function impurityCooling(sp: RadasSpecies): RateTable {
  return new RateTable(sp.Te, sp.ne, sp.equilibrium_Lz);
}
