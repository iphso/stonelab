// Deposit -> heterogeneous anisotropic stiffness. Voids smaller than the averaging window become a
// local void fraction and an orthotropic lamina; larger gaps (infill cells) stay as empty voxels.
// Assumes perfect bonding: the void fraction is the only source of anisotropy.

import type { Deposit } from "./deposit.js";
import { frameAlong, isotropic, orthotropic, rotate, type C6 } from "../../solid/voxel.js";

export type Lamina = (rho: number) => C6;

/** Rodriguez, Thomas & Renaud's mechanics-of-materials lamina; after the FDMProperties report
 *  (4.11-4.16), with one change: the printed G12 = G ab/(a+b) gives G/2 in void-free material, so the
 *  default doubles it (harmonic mean, exact at rho = 0). `printedG12` keeps the published form. rho is the void fraction of the section normal to the beads. */
export function rodriguez(E: number, nu: number, printedG12 = false): Lamina {
  const G = E / (2 * (1 + nu));
  return (rho) => {
    if (!(rho >= 0 && rho < 1)) throw new Error(`rodriguez: void fraction ${rho}`);
    const a = 1 - rho, b = 1 - Math.sqrt(rho);
    const E2 = b * E, G12 = (G * (printedG12 ? 1 : 2) * a * b) / (a + b);
    return orthotropic({ E1: a * E, E2, E3: E2, nu12: a * nu, nu13: a * nu, nu23: b * nu, G12, G13: G12, G23: b * G });
  };
}

/** A lamina whose stiffness across the beads (E2, E3 and every shear) is cut by kappa: imperfect welds.
 *  kappa = 1 is perfect bonding, which the FDMProperties coupons rule out at zero air gap. */
export function weakWelds(E: number, nu: number, kappa: number): Lamina {
  const G = E / (2 * (1 + nu));
  return (rho) => {
    const a = 1 - rho, b = (1 - Math.sqrt(rho)) * kappa, E2 = b * E, g = (1 - Math.sqrt(rho)), G12 = (kappa * G * 2 * a * g) / (a + g);
    return orthotropic({ E1: a * E, E2, E3: E2, nu12: a * nu, nu13: a * nu, nu23: b * nu, G12, G13: G12, G23: b * G });
  };
}

/** Stiffness in proportion to material, no direction: the weakest baseline worth beating. */
export const massOnly = (E: number, nu: number): Lamina => (rho) => isotropic(E * (1 - rho), nu);

export interface StiffnessField { nx: number; ny: number; nz: number; h: number; origin: readonly [number, number, number]; hz?: number; mat: Int32Array; palette: C6[]; rho: Float32Array }

/** `window`: half-width of the averaging box, voxels (in plane; z is not averaged).
 *  `stretch`: printed thickness over commanded, same plastic: voxels scale in z, voids change to match.
 *  `solid`: filled below this fraction counts as empty. */
export function stiffnessField(d: Deposit, lamina: Lamina, opts: { window?: number; solid?: number; angles?: number; levels?: number; stretch?: number } = {}): StiffnessField {
  const { nx, ny, nz } = d.grid, n = nx * ny * nz, R = opts.window ?? 1, solid = opts.solid ?? 0.25;
  const NA = opts.angles ?? 180, NL = opts.levels ?? 100;
  const stretch = opts.stretch ?? 1;
  const mat = new Int32Array(n).fill(-1), rho = new Float32Array(n).fill(NaN), palette: C6[] = [], key = new Map<number, number>();
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k);
    if (d.phi[c]! < solid) continue;
    let s = 0, m = 0;
    for (let b = Math.max(0, j - R); b <= Math.min(ny - 1, j + R); b++) for (let a = Math.max(0, i - R); a <= Math.min(nx - 1, i + R); a++) {
      const q = a + nx * (b + ny * k);
      if (d.phi[q]! >= solid) { s += d.phi[q]!; m++; }
    }
    const v = Math.min(0.98, Math.max(0, 1 - s / m / stretch)); rho[c] = v;
    // In-plane principal directions: lamina along each, mixed by weight (Voigt: an upper estimate).
    const q = 6 * c, xx = d.orient[q]!, yy = d.orient[q + 1]!, xy = d.orient[q + 3]!;
    const th = 0.5 * Math.atan2(2 * xy, xx - yy), w1 = 0.5 + Math.hypot((xx - yy) / 2, xy);
    const ia = ((Math.round((th / Math.PI) * NA) % NA) + NA) % NA, iv = Math.min(NL - 1, Math.round(v * NL)), iw = Math.min(20, Math.max(10, Math.round(w1 * 20)));
    const id = ia + NA * (iv + NL * iw);
    let p = key.get(id);
    if (p === undefined) {
      const C = lamina(iv / NL), t = (ia / NA) * Math.PI, f = iw / 20;
      const C1 = rotate(C, frameAlong([Math.cos(t), Math.sin(t), 0])), C2 = f < 1 ? rotate(C, frameAlong([-Math.sin(t), Math.cos(t), 0])) : C1;
      p = palette.length; palette.push(C1.map((x, r) => f * x + (1 - f) * C2[r]!)); key.set(id, p);
    }
    mat[c] = p;
  }
  return { nx, ny, nz, h: d.grid.h, hz: d.grid.h * stretch, origin: d.grid.origin, mat, palette, rho };
}
