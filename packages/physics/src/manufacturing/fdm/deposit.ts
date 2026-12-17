// Beads -> voxels on a uniform grid: filament-resolved when voxels are a fraction of a bead, and
// homogenized (volume fraction + orientation tensor) when they are coarser. The commanded volume is
// conserved exactly: each bead's volume is spread over the voxels its stadium covers, by coverage.
// Where beads overlap more than the voxel can hold, the excess is recorded and moved to open voxels
// nearby (polymer squeezes sideways); whatever finds no room stays as overfill and is reported.

import type { Beads } from "./beads.js";
import type { MeltModel } from "./melt.js";

export interface DepositGrid { nx: number; ny: number; nz: number; h: number; origin: readonly [number, number, number] }

export interface Deposit {
  grid: DepositGrid;
  /** Volume fraction of polymer, after redistribution. */
  phi: Float32Array;
  /** First-deposit and last-deposit times, s; +inf / -inf where empty. */
  tFirst: Float64Array;
  tLast: Float64Array;
  /** Bead that laid the most volume, -1 where empty. */
  bead: Int32Array;
  /** Volume-weighted direction tensor t t^T: xx yy zz xy xz yz, normalized to trace 1 where filled. */
  orient: Float32Array;
  /** Volume-weighted deposit temperature, degC: the set point, or `melt` of it at the bead's flow (melt.ts). */
  T: Float32Array;
  /** Volumes, m^3: commanded, outside the grid, above phi=1 before and after redistribution. */
  audit: { commanded: number; placed: number; outside: number; overlap: number; overfill: number };
}

/** A grid with cubic voxels of side h that holds every bead with one voxel of margin, floor at z = 0. */
export function gridFor(b: Beads, h: number): DepositGrid {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = 0;
  for (let i = 0; i < b.n; i++) {
    const r = b.width[i]! / 2;
    for (const o of [6 * i, 6 * i + 3]) {
      x0 = Math.min(x0, b.p[o]! - r); x1 = Math.max(x1, b.p[o]! + r);
      y0 = Math.min(y0, b.p[o + 1]! - r); y1 = Math.max(y1, b.p[o + 1]! + r);
      z1 = Math.max(z1, b.p[o + 2]!);
    }
  }
  if (!(b.n > 0)) throw new Error("gridFor: no beads");
  const ox = x0 - h, oy = y0 - h;
  return { nx: Math.ceil((x1 + h - ox) / h), ny: Math.ceil((y1 + h - oy) / h), nz: Math.max(1, Math.ceil(z1 / h - 1e-9)), h, origin: [ox, oy, 0] };
}

export function deposit(b: Beads, g: DepositGrid, opts: { sub?: number; redistribute?: number; melt?: MeltModel } = {}): Deposit {
  const { nx, ny, nz, h, origin: O } = g;
  const n = nx * ny * nz, cellV = h * h * h;
  const sub = opts.sub ?? 3;
  const vol = new Float64Array(n), top = new Float32Array(n), tv = new Float64Array(n);
  const D: Deposit = {
    grid: g, phi: new Float32Array(n), tFirst: new Float64Array(n).fill(Infinity), tLast: new Float64Array(n).fill(-Infinity),
    bead: new Int32Array(n).fill(-1), orient: new Float32Array(6 * n), T: new Float32Array(n),
    audit: { commanded: 0, placed: 0, outside: 0, overlap: 0, overfill: 0 },
  };
  const cells: number[] = [], weights: number[] = [], along: number[] = [];
  for (let i = 0; i < b.n; i++) {
    const o = 6 * i, V = b.volume[i]!, w = b.width[i]!, ht = b.height[i]!;
    D.audit.commanded += V;
    const ax = b.p[o]!, ay = b.p[o + 1]!, az = b.p[o + 2]! - ht / 2, dx = b.p[o + 3]! - ax, dy = b.p[o + 4]! - ay, dz = b.p[o + 5]! - b.p[o + 2]!;
    const L2 = dx * dx + dy * dy, L = Math.hypot(dx, dy, dz), dur = b.t1[i]! - b.t0[i]!;
    const Tdep = opts.melt && dur > 0 ? opts.melt(b.nozzleT[i]!, (V / dur) * 1e9) : b.nozzleT[i]!;
    const core = Math.max(0, (w - ht) / 2), r2 = (ht / 2) ** 2;
    const lo = (a: number, d: number, pad: number, k: number) => Math.floor((Math.min(a, a + d) - pad - O[k]!) / h);
    const hi = (a: number, d: number, pad: number, k: number) => Math.floor((Math.max(a, a + d) + pad - O[k]!) / h);
    cells.length = weights.length = along.length = 0;
    let W = 0, inside = 0;
    for (let k = lo(az, dz, ht / 2, 2); k <= hi(az, dz, ht / 2, 2); k++)
      for (let j = lo(ay, dy, w / 2, 1); j <= hi(ay, dy, w / 2, 1); j++)
        for (let ii = lo(ax, dx, w / 2, 0); ii <= hi(ax, dx, w / 2, 0); ii++) {
          let c = 0, sAcc = 0;
          for (let sz = 0; sz < sub; sz++) for (let sy = 0; sy < sub; sy++) for (let sx = 0; sx < sub; sx++) {
            const px = O[0] + (ii + (sx + 0.5) / sub) * h - ax, py = O[1] + (j + (sy + 0.5) / sub) * h - ay;
            const s = (px * dx + py * dy) / L2;
            if (s < 0 || s > 1) continue;
            const q = Math.max(0, Math.abs(px * dy - py * dx) / Math.sqrt(L2) - core);
            const pz = O[2] + (k + (sz + 0.5) / sub) * h - (az + s * dz);
            if (q * q + pz * pz <= r2) { c++; sAcc += s; }
          }
          if (!c) continue;
          W += c;
          if (ii < 0 || j < 0 || k < 0 || ii >= nx || j >= ny || k >= nz) continue;
          inside += c; cells.push(ii + nx * (j + ny * k)); weights.push(c); along.push(sAcc / c);
        }
    if (W === 0) { // shorter than the sample spacing: all in the voxel at its middle
      const ii = Math.floor((ax + dx / 2 - O[0]) / h), j = Math.floor((ay + dy / 2 - O[1]) / h), k = Math.floor((az + dz / 2 - O[2]) / h);
      W = 1;
      if (ii >= 0 && j >= 0 && k >= 0 && ii < nx && j < ny && k < nz) { inside = 1; cells.push(ii + nx * (j + ny * k)); weights.push(1); along.push(0.5); }
    }
    D.audit.outside += V * (1 - inside / W);
    const u = [dx / L, dy / L, dz / L];
    for (let m = 0; m < cells.length; m++) {
      const c = cells[m]!, dv = (V * weights[m]!) / W, t = b.t0[i]! + along[m]! * (b.t1[i]! - b.t0[i]!);
      vol[c] += dv; tv[c] += dv * Tdep;
      if (t < D.tFirst[c]!) D.tFirst[c] = t;
      if (t > D.tLast[c]!) D.tLast[c] = t;
      if (dv > top[c]!) { top[c] = dv; D.bead[c] = i; }
      const q = 6 * c, sc = dv / cellV;
      D.orient[q] += sc * u[0]! * u[0]!; D.orient[q + 1] += sc * u[1]! * u[1]!; D.orient[q + 2] += sc * u[2]! * u[2]!;
      D.orient[q + 3] += sc * u[0]! * u[1]!; D.orient[q + 4] += sc * u[0]! * u[2]!; D.orient[q + 5] += sc * u[1]! * u[2]!;
    }
  }
  for (let c = 0; c < n; c++) if (vol[c]! > 0) {
    D.T[c] = tv[c]! / vol[c]!;
    let tr = 0; for (let k = 0; k < 3; k++) tr += D.orient[6 * c + k]!;
    for (let k = 0; k < 6; k++) D.orient[6 * c + k]! /= tr;
    D.audit.overlap += Math.max(0, vol[c]! - cellV);
  }
  // Squeeze-out: push excess to partly filled face neighbours in the same layer, then down.
  for (let it = 0; it < (opts.redistribute ?? 20); it++) {
    let moved = 0;
    for (let c = 0; c < n; c++) {
      let ex = vol[c]! - cellV;
      if (ex <= 1e-9 * cellV) continue;
      const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
      const nb = [i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1, k > 0 ? c - nx * ny : -1]
        .filter((q) => q >= 0 && vol[q]! > 0);
      // Iterate with diffusion through full neighbours: share half the excess with neighbours less full.
      const open = nb.filter((q) => vol[q]! < vol[c]!);
      if (!open.length) continue;
      const share = ex / (open.length + 1);
      for (const q of open) { const d = Math.min(share, (vol[c]! - vol[q]!) / 2); if (d > 0) { vol[q] += d; vol[c] -= d; ex -= d; moved += d; } }
    }
    if (moved < 1e-9 * D.audit.commanded) break;
  }
  for (let c = 0; c < n; c++) {
    D.phi[c] = Math.min(1, vol[c]! / cellV);
    D.audit.overfill += Math.max(0, vol[c]! - cellV);
    D.audit.placed += vol[c]!;
  }
  return D;
}
