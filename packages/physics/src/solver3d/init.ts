// Initial states for Solver3D, built on the CPU in the MAC layout (vec4 per cell: u, v, w, 0).

import type { ResolvedConfig } from "./config.js";
import { MASK, type GridGeom } from "./geometry.js";

/** Bessel J1 (series, |x| < ~8 is all a swirl mode needs). */
export function besselJ1(x: number): number {
  let term = x / 2;
  let sum = term;
  for (let m = 1; m < 40; m++) {
    term *= -(x * x) / (4 * m * (m + 1));
    sum += term;
  }
  return sum;
}
/** First zero of J1. */
export const J1_ZERO = 3.8317059702075125;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function initialVelocity(c: ResolvedConfig, g: GridGeom, mask: Uint32Array): Float32Array {
  const { nx, ny, nz, h, hz, origin } = g;
  const vel = new Float32Array(4 * nx * ny * nz);
  const R = c.geometry.tube.radius;
  const Ub = c.init.bulk;
  const type = c.init.type;
  const lz = nz * hz;

  // Vector potential for the "turbulent" perturbation: a few random large-scale modes, damped to
  // zero at the wall. Its discrete curl (psi sampled at the edges) is exactly divergence-free.
  const rnd = mulberry32(c.init.seed);
  const modes = Array.from({ length: 24 }, () => ({
    comp: Math.floor(rnd() * 3),
    kx: ((1 + Math.floor(rnd() * 4)) * Math.PI) / R,
    ky: ((1 + Math.floor(rnd() * 4)) * Math.PI) / R,
    kz: ((1 + Math.floor(rnd() * 6)) * 2 * Math.PI) / lz,
    px: rnd() * 2 * Math.PI,
    py: rnd() * 2 * Math.PI,
    pz: rnd() * 2 * Math.PI,
    a: rnd() - 0.5,
  }));
  const psi = (comp: number, x: number, y: number, z: number) => {
    const r2 = (x * x + y * y) / (R * R);
    if (r2 >= 1) return 0;
    const damp = (1 - r2) ** 2;
    let s = 0;
    for (const m of modes) if (m.comp === comp) s += m.a * Math.sin(m.kx * x + m.px) * Math.sin(m.ky * y + m.py) * Math.sin(m.kz * z + m.pz);
    return damp * s;
  };

  const powerLaw = (r: number) => (r < R ? (60 / 49) * Ub * Math.pow(1 - r / R, 1 / 7) : 0);
  const pert = new Float32Array(4 * nx * ny * nz);
  let pertSq = 0;
  let pertN = 0;
  for (let k = 0; k < nz; k++) {
    const zc = origin[2] + (k + 0.5) * hz;
    const zf = origin[2] + k * hz;
    for (let j = 0; j < ny; j++) {
      const yc = origin[1] + (j + 0.5) * h;
      const yf = origin[1] + j * h;
      for (let i = 0; i < nx; i++) {
        const xc = origin[0] + (i + 0.5) * h;
        const xf = origin[0] + i * h;
        const cell = i + nx * (j + ny * k);
        const m = mask[cell]!;
        const o = 4 * cell;
        if (type === "poiseuille" && m & MASK.W) {
          const r = Math.hypot(xc, yc);
          vel[o + 2] = 2 * Ub * (1 - (r * r) / (R * R));
        }
        if (type === "swirl") {
          const A = c.init.amplitude;
          const ut = (x: number, y: number) => {
            const r = Math.hypot(x, y);
            return r > 0 && r < R ? (A * besselJ1((J1_ZERO * r) / R)) / r : 0; // u_theta / r
          };
          if (m & MASK.U) vel[o] = -yc * ut(xf, yc);
          if (m & MASK.V) vel[o + 1] = xc * ut(xc, yf);
        }
        if (type === "turbulent") {
          if (m & MASK.W) vel[o + 2] = powerLaw(Math.hypot(xc, yc));
          const hh = 0.5 * h;
          const hhz = 0.5 * hz;
          if (m & MASK.U) pert[o] = (psi(2, xf, yc + hh, zc) - psi(2, xf, yc - hh, zc)) / h - (psi(1, xf, yc, zc + hhz) - psi(1, xf, yc, zc - hhz)) / hz;
          if (m & MASK.V) pert[o + 1] = (psi(0, xc, yf, zc + hhz) - psi(0, xc, yf, zc - hhz)) / hz - (psi(2, xc + hh, yf, zc) - psi(2, xc - hh, yf, zc)) / h;
          if (m & MASK.W) pert[o + 2] = (psi(1, xc + hh, yc, zf) - psi(1, xc - hh, yc, zf)) / h - (psi(0, xc, yc + hh, zf) - psi(0, xc, yc - hh, zf)) / h;
          for (let a = 0; a < 3; a++) {
            if (m & (MASK.U << a)) {
              pertSq += pert[o + a]! ** 2;
              pertN++;
            }
          }
        }
      }
    }
  }
  if (type === "turbulent" && pertN > 0 && pertSq > 0) {
    const scale = (c.init.amplitude * Ub) / Math.sqrt(pertSq / pertN);
    for (let i = 0; i < vel.length; i++) vel[i]! += scale * pert[i]!;
  }
  return vel;
}

export function initialScalars(c: ResolvedConfig, n: number): Float32Array {
  const s = new Float32Array(4 * n);
  for (let i = 0; i < n; i++) for (let a = 0; a < c.scalars.length; a++) s[4 * i + a] = c.scalars[a]!.initial;
  return s;
}
