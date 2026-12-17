// Deposit -> a part that can break. Voxels are the size of a bead in plane and a layer high; below that
// the void between beads enters as a lamina (effective.ts's), above it gaps stay open. Crack planes are
// the bead's: across it (bulk polymer), between beads and between layers (welds).

import type { Deposit } from "./deposit.js";
import type { BreakModel, OrthoBreak } from "../../solid/gpuFracture.js";

/** MPa, N/mm (= kJ/m^2), g/mm^3. `weld`, `weldGc`: weld over bulk. `shear`: shear over tensile strength. */
export interface BreakMaterial { name: string; E: number; nu: number; density: number; strength: number; Gc: number; weld: number; weldGc: number; shear: number; /** MPa, solid; default no limit */ crush?: number }
/** Generic PLA. Not a datasheet: strength and modulus are round mid-range values, Gc from K_Ic ~ 3 MPa m^1/2. */
export const PLA_BREAK: BreakMaterial = { name: "PLA", E: 3000, nu: 0.35, density: 1.24e-3, strength: 55, Gc: 3, weld: 0.6, weldGc: 1, shear: 1 / Math.sqrt(3) };

/** rho: void fraction of the section normal to the beads. f: share of the cell's plastic along axis 1 (the rest along 2).
 *  heal: healing (weld.ts) of the welds between beads and between layers; strength scales with it, fracture energy
 *  with its square (Wool: energy goes as interpenetration depth squared, strength as its first power). */
export function breakLamina(m: BreakMaterial, rho: number, f: number, heal: readonly [number, number] = [1, 1]): OrthoBreak {
  const G = m.E / (2 * (1 + m.nu)), a = 1 - rho, b = 1 - Math.sqrt(rho), E1 = a * m.E, E2 = b * m.E, G12 = (2 * G * a * b) / (a + b), mix = (x: number, y: number) => f * x + (1 - f) * y;
  const X = a * m.strength, Y = b * m.weld * m.strength * heal[0], Z = b * m.weld * m.strength * heal[1], g = m.Gc * a, w = m.Gc * m.weldGc * b * heal[0] ** 2, wz = m.Gc * m.weldGc * b * heal[1] ** 2;
  const Ea = mix(E1, E2), Eb = mix(E2, E1), nu12 = m.nu * Math.min(1, Math.sqrt(Eb / Ea)), nu3 = (E: number) => m.nu * Math.min(1, Math.sqrt(E2 / E)) * 1;
  return { E: [Ea, Eb, E2], G: [G12, mix(G12, b * G), mix(b * G, G12)], nu: [nu12, nu3(Ea), nu3(Eb) * 1], T: [mix(X, Y), mix(Y, X), Z], S: [m.shear * mix(X, Y), m.shear * mix(Y, X), m.shear * Z], Gc: [mix(g, w), mix(w, g), wz], ...(m.crush ? { crush: [mix(a, b) * m.crush, mix(b, a) * m.crush, b * m.crush] as const } : {}) };
}

export interface BreakField { nx: number; ny: number; nz: number; h: [number, number, number]; origin: [number, number, number]; mat: Int32Array; angle: Float32Array; phi: Float32Array; rho: Float32Array; palette: OrthoBreak[]; density: number; /** per element, when given */ heal?: { bead: Float32Array; layer: Float32Array } }

/** Groups `plane` x `plane` x 1 deposit voxels into one element (deposit on cubes of the layer height).
 *  The grid's one-voxel margin is dropped, so elements start at the part's edge. */
/** `heal`: per deposit voxel, healing of its welds between beads and between layers (weld.ts healField); default 1. */
export function breakField(d: Deposit, m: BreakMaterial, o: { plane?: number; solid?: number; heal?: { bead: Float32Array; layer: Float32Array } } = {}): BreakField {
  const q = o.plane ?? 2, g = d.grid, nx = Math.ceil((g.nx - 1) / q), ny = Math.ceil((g.ny - 1) / q), nz = g.nz, N = nx * ny * nz, solid = o.solid ?? 0.2;
  const hb = new Float32Array(N).fill(1), hl = new Float32Array(N).fill(1);
  const phi = new Float32Array(N), angle = new Float32Array(N), w1 = new Float32Array(N), mat = new Int32Array(N).fill(-1), rho = new Float32Array(N).fill(NaN), palette: OrthoBreak[] = [], key = new Map<number, number>();
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k); let s = 0, xx = 0, yy = 0, xy = 0, sb = 0, sl = 0;
    for (let b = 0; b < q; b++) for (let a = 0; a < q; a++) {
      const x = 1 + q * i + a, y = 1 + q * j + b; if (x >= g.nx || y >= g.ny) continue;
      const z = x + g.nx * (y + g.ny * k), p = d.phi[z]!; s += p; xx += p * d.orient[6 * z]!; yy += p * d.orient[6 * z + 1]!; xy += p * d.orient[6 * z + 3]!;
      if (o.heal) { sb += p * o.heal.bead[z]!; sl += p * o.heal.layer[z]!; }
    }
    if (o.heal && s > 0) { hb[c] = sb / s; hl[c] = sl / s; }
    phi[c] = s / (q * q); if (s <= 0) continue;
    xx /= s; yy /= s; xy /= s; angle[c] = 0.5 * Math.atan2(2 * xy, xx - yy); w1[c] = Math.min(1, 0.5 + Math.hypot((xx - yy) / 2, xy));
  }
  for (let c = 0; c < N; c++) {
    if (phi[c]! < solid) continue;
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny)); let s = 0, n = 0;
    for (let b = Math.max(0, j - 1); b <= Math.min(ny - 1, j + 1); b++) for (let a = Math.max(0, i - 1); a <= Math.min(nx - 1, i + 1); a++) { const p = phi[a + nx * (b + ny * k)]!; if (p >= solid) { s += p; n++; } }
    // Own fill, not the neighbours', where the cell is emptier: an infill line alone in its cell.
    const v = Math.min(0.9, Math.max(0, 1 - Math.min(phi[c]! + 0.1, s / n))); rho[c] = v;
    // Healing in 1/20 steps: the welds that matter (cold landings) are the weak few.
    const iv = Math.round(v * 50), iw = Math.round((w1[c]! - 0.5) * 20), ib = Math.round(hb[c]! * 20), il = Math.round(hl[c]! * 20), id = iv + 64 * (iw + 16 * (ib + 32 * il)); let p = key.get(id);
    if (p === undefined) { p = palette.length; palette.push(breakLamina(m, iv / 50, 0.5 + iw / 20, [ib / 20, il / 20])); key.set(id, p); }
    mat[c] = p;
  }
  const H = g.h * 1e3, O = g.origin.map((v) => v * 1e3) as [number, number, number];
  return { nx, ny, nz, h: [q * H, q * H, H], origin: [O[0] + H, O[1] + H, O[2]], mat, angle, phi, rho, palette, density: m.density, ...(o.heal ? { heal: { bead: hb, layer: hl } } : {}) };
}

/** `pad`: cells there keep their stiffness but cannot crack or crush. Load points need it: nodes driven directly are a
 *  bonded corner, and tear out at a load that falls with the grid. */
export function breakModel(f: BreakField, grip: BreakModel["grip"], pad?: (x: readonly [number, number, number]) => boolean): BreakModel {
  if (!pad) return { ...f, grip };
  const n = f.palette.length, mat = f.mat.slice(), B = 1e3;
  for (let c = 0; c < mat.length; c++) if (mat[c]! >= 0 && pad([f.origin[0] + f.h[0] * ((c % f.nx) + 0.5), f.origin[1] + f.h[1] * ((Math.floor(c / f.nx) % f.ny) + 0.5), f.origin[2] + f.h[2] * (Math.floor(c / (f.nx * f.ny)) + 0.5)])) mat[c]! += n;
  const up = (v: readonly [number, number, number], k: number): [number, number, number] => [v[0] * k, v[1] * k, v[2] * k];
  return { ...f, mat, grip, palette: [...f.palette, ...f.palette.map((q) => ({ ...q, T: up(q.T, B), S: up(q.S, B), Gc: up(q.Gc, B * B), ...(q.crush ? { crush: up(q.crush, B) } : {}) }))] };
}
