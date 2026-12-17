/** Impurity radiation and charge-state data from radas (github.com/cfs-energy/radas, OpenADAS
 * rates evolved to equilibrium at a fixed n_e tau): cooling curves L_z(T_e; n_e) and mean
 * charge <Z>(T_e; n_e) on a log T_e x log n_e grid.
 *
 * The edge models need two things from a table: the curve at a reference density (linear
 * interpolation in n_e, as xarray's .interp does) and the "L_INT" integral
 * int_a^b L_z(T) sqrt(T) dT that sets how much power a seeded impurity can radiate along a flux
 * tube (Lengyel 1981; Pütterich 2019). Both are cubic splines through the grid -- not-a-knot,
 * matching scipy's InterpolatedUnivariateSpline -- with the spline taken as zero outside the
 * table for the integral (FITPACK splint) and clamped for <Z> (ext=3). */

import { CubicSpline } from "../numeric/spline";

/** One species' table, as exported from radas to JSON (atomic_radas.json). */
export interface RadasSpecies {
  atomic_number: number;
  ne_tau: number;
  /** eV, m^-3. */
  Te: number[];
  ne: number[];
  /** [Te][ne], W m^3. */
  equilibrium_Lz: number[][];
  equilibrium_mean_charge: number[][];
  coronal_Lz?: number[][];
}

/** A species' curves at one electron density. */
export class ImpurityCurve {
  readonly Te: Float64Array;
  /** W m^3 */
  readonly Lz: Float64Array;
  readonly meanCharge: Float64Array;
  private readonly lzSqrtTe: CubicSpline;
  private readonly z: CubicSpline;

  constructor(Te: ArrayLike<number>, Lz: ArrayLike<number>, meanCharge: ArrayLike<number>) {
    this.Te = Float64Array.from(Te);
    this.Lz = Float64Array.from(Lz);
    this.meanCharge = Float64Array.from(meanCharge);
    this.lzSqrtTe = new CubicSpline(this.Te, this.Lz.map((v, i) => v * Math.sqrt(this.Te[i])));
    this.z = new CubicSpline(this.Te, this.meanCharge);
  }

  /** int_a^b L_z(T) sqrt(T) dT in W m^3 eV^1.5 (a, b in eV; zero outside the table). */
  Lint(a: number, b: number): number {
    return this.lzSqrtTe.integral(a, b);
  }

  /** <Z>(T), held at the table's end values outside it. */
  charge(Te: number): number {
    const t = Math.min(Math.max(Te, this.Te[0]), this.Te[this.Te.length - 1]);
    return this.z.eval(t);
  }

  /** The spline that Lint integrates, for packing into GPU tables. */
  get LzSqrtTeSpline(): CubicSpline {
    return this.lzSqrtTe;
  }
  get chargeSpline(): CubicSpline {
    return this.z;
  }
}

/** Linear interpolation of a [Te][ne] table to one density (no extrapolation). */
function atDensity(table: number[][], ne: number[], density: number): Float64Array {
  let j = 0;
  if (density < ne[0] || density > ne[ne.length - 1]) throw new Error(`radas: n_e=${density} outside the table`);
  while (j < ne.length - 2 && ne[j + 1] < density) j++;
  const w = (density - ne[j]) / (ne[j + 1] - ne[j]);
  return Float64Array.from(table, (row) => row[j] + w * (row[j + 1] - row[j]));
}

export function impurityCurve(sp: RadasSpecies, electronDensity = 1e20): ImpurityCurve {
  return new ImpurityCurve(sp.Te, atDensity(sp.equilibrium_Lz, sp.ne, electronDensity), atDensity(sp.equilibrium_mean_charge, sp.ne, electronDensity));
}
