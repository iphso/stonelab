// Vessel radiation damage from the blanket transport: NRT dpa and He-4 production
// per full-power year, from 175-group response functions computed in OpenMC CE
// (exported from OpenMC as damage_sidecar.json):
//   sig_damage[g]  damage energy (MT 444) per unit flux, eV/cm
//   sig_he[g]      He-4 production (MT 207, (n,Xa)) per unit flux, 1/cm
// built exactly like the pack's sigma_tritium/kerma (CE rate / CE flux per group,
// in each cell's own spectrum; group 0 = highest energy).
//
// Region rate per source neutron = sum_g track[r, g] * R[g]. With per-region group
// flux (reference.ts) that sum is done here; the GPU kernel instead accumulates
// track * R[g] at every tentative collision, exactly as it does kerma, giving the
// same per-region totals (damageFromRates).
//
// dpa/FPY = 0.8 / (2 Ed) * D * S * FPY / (N V)      (NRT, Ed = 40 eV for Inconel 718)
// appm He/FPY = 1e6 * H * S * FPY / (N V)
// with D in eV and H in atoms per source neutron, S the neutron rate, N atoms/cm3,
// V the region volume. The VV layer volumes are exact solids of revolution of the
// mitred polygon offsets (the construction OpenMC uses), not grid-sampled: a 2 cm
// grid misreads a 1 cm layer by several percent.

import { BlanketGeometry, REGIONS } from "./geometry.js";
import type { RegionFill } from "./reference.js";

export interface DamageCell {
  sigDamage: Float64Array;
  sigHe: Float64Array;
  /** atoms/cm3 */
  atomDensity: number;
  /** NRT displacement energy, eV; 0 = no dpa reported for this material. */
  edEV: number;
}

export interface DamageSidecar {
  G: number;
  cells: Map<string, DamageCell>;
  /** CE peak poloidal-sector / layer-average ratio for the inner VV (dpa, He), and the sector. */
  vvInPeakOverAvg: number;
  vvInPeakOverAvgHe: number;
  vvInPeakSectorDeg: [number, number];
  /** Plasma-facing quarter of the inner VV over its average (radial gradient). */
  vvInPlasmaSideOverAvg: number;
  /** CE layer results the sidecar was made with, for display / regression. */
  ce: Record<string, { dpa_per_FPY?: number; He_appm_per_FPY: number; volume_cm3: number }>;
}

interface SidecarJson {
  format_version: number;
  G: number;
  vv_in_peak_over_avg: number;
  vv_in_peak_over_avg_He: number;
  vv_in_peak_sector_deg: [number, number];
  vv_in_plasma_side_over_avg: number;
  cells: Record<string, { sig_damage: number[]; sig_he: number[]; atom_density: number; Ed_eV: number }>;
  ce: DamageSidecar["ce"];
}

export function parseDamageSidecar(j: SidecarJson): DamageSidecar {
  if (j.format_version !== 1) throw new Error(`damage sidecar format ${j.format_version}; expected 1`);
  const cells = new Map<string, DamageCell>();
  for (const [n, c] of Object.entries(j.cells)) {
    cells.set(n, { sigDamage: Float64Array.from(c.sig_damage), sigHe: Float64Array.from(c.sig_he), atomDensity: c.atom_density, edEV: c.Ed_eV });
  }
  return {
    G: j.G, cells, vvInPeakOverAvg: j.vv_in_peak_over_avg, vvInPeakOverAvgHe: j.vv_in_peak_over_avg_He,
    vvInPeakSectorDeg: j.vv_in_peak_sector_deg, vvInPlasmaSideOverAvg: j.vv_in_plasma_side_over_avg, ce: j.ce,
  };
}

/** Mitred outward offset of a convex CCW-or-CW polygon by d (edges moved along their normals). */
export function offsetPolygon(poly: Float64Array, d: number): Float64Array {
  const n = poly.length / 2;
  // orientation: positive area = CCW, outward normal of edge (dx, dz) is (dz, -dx)
  let a2 = 0;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    a2 += poly[2 * i]! * poly[2 * j + 1]! - poly[2 * j]! * poly[2 * i + 1]!;
  }
  const s = a2 > 0 ? 1 : -1;
  const nx = new Float64Array(n), nz = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const dx = poly[2 * j]! - poly[2 * i]!, dz = poly[2 * j + 1]! - poly[2 * i + 1]!;
    const L = Math.hypot(dx, dz);
    nx[i] = (s * dz) / L; nz[i] = (-s * dx) / L;
  }
  const out = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) {
    const p = (i - 1 + n) % n; // edges p (into vertex i) and i (out of it)
    const k = d / (1 + nx[p]! * nx[i]! + nz[p]! * nz[i]!);
    out[2 * i] = poly[2 * i]! + k * (nx[p]! + nx[i]!);
    out[2 * i + 1] = poly[2 * i + 1]! + k * (nz[p]! + nz[i]!);
  }
  return out;
}

/** Volume (cm3) of the solid of revolution about Z of a closed (R, Z) polygon. */
export function revolvedVolume(poly: Float64Array): number {
  const n = poly.length / 2;
  let m = 0;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const x = poly[2 * i]!, y = poly[2 * i + 1]!, x1 = poly[2 * j]!, y1 = poly[2 * j + 1]!;
    m += (x + x1) * (x * y1 - x1 * y);
  }
  return 2 * Math.PI * Math.abs(m / 6);
}

/** Exact volumes (cm3) of the VV layers (fw .. vv_out) and the tank wall. */
export function damageVolumes(geom: BlanketGeometry): Record<string, number> {
  const vol: Record<string, number> = {};
  const names = ["fw", "vv_in", "channel", "be", "vv_out"];
  let prev = revolvedVolume(geom.poly);
  geom.layerEdges.forEach((e, k) => {
    const v = revolvedVolume(offsetPolygon(geom.poly, e));
    vol[names[k]!] = v - prev;
    prev = v;
  });
  const cyl = (b: { rmin: number; rmax: number; zmin: number; zmax: number }) => Math.PI * (b.rmax ** 2 - b.rmin ** 2) * (b.zmax - b.zmin);
  vol.tank = cyl(geom.tank) - cyl(geom.blanket);
  return vol;
}

export interface LayerDamage {
  /** NRT dpa per full-power year (layer average); NaN where the material has no Ed. */
  dpaPerFpy: number;
  /** He-4 appm per full-power year (layer average). */
  heAppmPerFpy: number;
}

export interface VesselDamage {
  layers: Record<string, LayerDamage>;
  /** Inner-VV peak: poloidal peak sector (CE peak/average ratio) applied to the live layer average. */
  vvInPeakDpaPerFpy: number;
  vvInPeakHeAppmPerFpy: number;
  vvInPeakSectorDeg: [number, number];
}

export const DAMAGE_REGIONS = ["fw", "vv_in", "vv_out", "tank"] as const;
const FPY_S = 3.15576e7;

/** Per-region damage energy (eV) and He atoms per source neutron -> dpa and appm per FPY.
 * `S` is the neutron source rate (n/s). What the GPU path calls with its two accumulators. */
export function damageFromRates(
  dmgEV: ArrayLike<number>, heAtoms: ArrayLike<number>, side: DamageSidecar, geom: BlanketGeometry | Record<string, number>,
  S: number, fill: RegionFill,
): VesselDamage {
  // a conformal (3-D) build passes its region volumes (cm^3); the sidecar's peak / average
  // factors are ARC's poloidal shape, so there the peaks are left out (NaN)
  const conformal = !(geom instanceof BlanketGeometry);
  const vols = conformal ? geom : damageVolumes(geom);
  const layers: Record<string, LayerDamage> = {};
  for (const r of DAMAGE_REGIONS) {
    const i = REGIONS.indexOf(r);
    const c = side.cells.get(fill[r] ?? r);
    if (!c || !vols[r]) continue;
    const NV = c.atomDensity * vols[r]!;
    layers[r] = {
      dpaPerFpy: c.edEV > 0 ? ((0.4 / c.edEV) * dmgEV[i]! * S * FPY_S) / NV : NaN,
      heAppmPerFpy: (1e6 * heAtoms[i]! * S * FPY_S) / NV,
    };
  }
  const v = layers.vv_in;
  return {
    layers,
    vvInPeakDpaPerFpy: v && !conformal ? v.dpaPerFpy * side.vvInPeakOverAvg : NaN,
    vvInPeakHeAppmPerFpy: v && !conformal ? v.heAppmPerFpy * side.vvInPeakOverAvgHe : NaN,
    vvInPeakSectorDeg: side.vvInPeakSectorDeg,
  };
}

/** Per-region rates from per-region group track length (reference.ts flux[r * G + g]). */
export function damageRatesFromFlux(flux: Float64Array, G: number, side: DamageSidecar, fill: RegionFill): { dmgEV: Float64Array; heAtoms: Float64Array } {
  if (G !== side.G) throw new Error(`damage sidecar has ${side.G} groups, flux ${G}`);
  const dmgEV = new Float64Array(REGIONS.length), heAtoms = new Float64Array(REGIONS.length);
  REGIONS.forEach((r, i) => {
    const n = fill[r];
    const c = n ? side.cells.get(n) : undefined;
    if (!c) return;
    let d = 0, h = 0;
    for (let g = 0; g < G; g++) {
      d += flux[i * G + g]! * c.sigDamage[g]!;
      h += flux[i * G + g]! * c.sigHe[g]!;
    }
    dmgEV[i] = d; heAtoms[i] = h;
  });
  return { dmgEV, heAtoms };
}
