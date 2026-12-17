// Nested Laplace solves for sub-grid emitters (docs/solver3d.md section 13): the space-charge-free
// field at an emitter whose curvature radius (0.05-0.5 mm) no flow-scale grid can resolve.
//
// A chain of cubic boxes, each a fixed factor finer than its parent, is centred on the emitter. Each box
// is an ordinary electrostatics system (electrostatics.ts: the same cut-link Shortley-Weller operator and
// MGPCG) whose outer frame is a Dirichlet "electrode" carrying the parent's potential, interpolated
// trilinearly at every frame crossing (one-way nesting). The parent's solid cells are filled with their
// electrode's potential, so the interpolation stays continuous where a conductor crosses the frame.
// The frame sits half a box from the emitter, where the parent resolves the field, so its interpolation
// error decays before it reaches the tip.
//
// What comes out (`tipProfile`): the maximum surface field per volt near the emitter and the field line
// leaving it, E(x), assembled from the finest box containing each point -- the input of
// stonelab.corona_onset (ionization-criterion onset) and of the sub-grid Kaptsov gain.

import { createStorageBuffer, readBuffers, type requestComputeDevice } from "webgpu-compute-kit";
import { buildElectrostatics, electroRhs, EPS0 as EPS0_, type Electrode, type ElectroSystem } from "./electrostatics.js";
import type { GridGeom } from "./geometry.js";
import { PeriodicPoisson, SC } from "./poisson.js";

type Device = Awaited<ReturnType<typeof requestComputeDevice>>["device"];
type V3 = [number, number, number];

export interface Level {
  sys: ElectroSystem;
  phi: Float32Array;
  /** phi with every solid cell set to its electrode's potential (for interpolation). */
  filled: Float32Array;
  periodicZ: boolean;
  /** Region where this level is trusted (a box: lo, hi); the whole domain for the root. */
  lo: V3;
  hi: V3;
  iters: number;
  converged: boolean;
}

/** MGPCG on a system's Laplace (or, with rho, Poisson) problem at unit potential scale. */
export async function solveLaplace(device: Device, sys: ElectroSystem, tol = 1e-7, maxIter = 800, rho?: Float32Array, potentialScale = 1): Promise<{ phi: Float32Array; iters: number; converged: boolean }> {
  const { nx, ny, nz } = sys.geom;
  const n = nx * ny * nz;
  const xb = createStorageBuffer(device, 4 * n), bb = createStorageBuffer(device, 4 * n);
  device.queue.writeBuffer(bb, 0, electroRhs(sys, rho, potentialScale) as Float32Array<ArrayBuffer>);
  const P = new PeriodicPoisson(device, sys.hierarchy, xb, bb, { tol, maxIter, preSmooth: 2, coarsestSweeps: 64 });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  P.encode(pass);
  pass.end();
  device.queue.submit([enc.finish()]);
  const [x, sc] = await readBuffers(device, [{ buffer: xb, byteLength: 4 * n }, { buffer: P.scalars, byteLength: 4 * SC.COUNT }]);
  P.destroy();
  xb.destroy();
  bb.destroy();
  return { phi: x!, iters: sc![SC.ITER]!, converged: sc![SC.CONV]! > 0 };
}

export function makeLevel(sys: ElectroSystem, sol: { phi: Float32Array; iters: number; converged: boolean }, periodicZ: boolean, lo?: V3, hi?: V3): Level {
  const { nx, ny, nz, h, hz, origin } = sys.geom;
  const filled = Float32Array.from(sol.phi);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k);
    if (sys.gas[c]) continue;
    const x = origin[0] + (i + 0.5) * h, y = origin[1] + (j + 0.5) * h, z = origin[2] + (k + 0.5) * hz;
    let best = Infinity, who = 0;
    sys.electrodes.forEach((e, q) => { const s = e.sdf(x, y, z); if (s < best) { best = s; who = q; } });
    const e = sys.electrodes[who]!;
    filled[c] = e.potentialAt ? e.potentialAt(x, y, z) : e.potential;
  }
  return {
    sys, phi: sol.phi, filled, periodicZ, iters: sol.iters, converged: sol.converged,
    lo: lo ?? [origin[0], origin[1], periodicZ ? -Infinity : origin[2]],
    hi: hi ?? [origin[0] + nx * h, origin[1] + ny * h, periodicZ ? Infinity : origin[2] + nz * hz],
  };
}

/** Trilinear interpolation of a level's filled potential. */
export function sampleLevel(L: Level, x: number, y: number, z: number): number {
  const { nx, ny, nz, h, hz, origin } = L.sys.geom;
  const fx = (x - origin[0]) / h - 0.5, fy = (y - origin[1]) / h - 0.5, fz = (z - origin[2]) / hz - 0.5;
  const i0 = Math.floor(fx), j0 = Math.floor(fy), k0 = Math.floor(fz);
  const tx = fx - i0, ty = fy - j0, tz = fz - k0;
  let v = 0;
  for (let dk = 0; dk < 2; dk++) for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
    let i = i0 + di, j = j0 + dj, k = k0 + dk;
    i = Math.min(Math.max(i, 0), nx - 1);
    j = Math.min(Math.max(j, 0), ny - 1);
    k = L.periodicZ ? ((k % nz) + nz) % nz : Math.min(Math.max(k, 0), nz - 1);
    const w = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty) * (dk ? tz : 1 - tz);
    v += w * L.filled[i + nx * (j + ny * k)]!;
  }
  return v;
}

const inside = (L: Level, p: V3, margin: number) => p.every((v, a) => v >= L.lo[a]! + margin && v <= L.hi[a]! - margin);

/** The finest level (last in the list) whose trusted region holds p with `cells` cells of margin. */
export function finestAt(levels: Level[], p: V3, cells = 2): Level {
  for (let q = levels.length - 1; q > 0; q--) if (inside(levels[q]!, p, cells * levels[q]!.sys.geom.h)) return levels[q]!;
  return levels[0]!;
}

export function potentialAt(levels: Level[], p: V3): number {
  return sampleLevel(finestAt(levels, p), p[0], p[1], p[2]);
}

/** E = -grad phi by central differences of the finest level's trilinear potential (step h/2). */
export function fieldAt(levels: Level[], p: V3): V3 {
  const L = finestAt(levels, p, 3);
  const d = 0.5 * L.sys.geom.h;
  const g = [0, 1, 2].map((a) => {
    const lo = [...p] as V3, hi = [...p] as V3;
    lo[a] = lo[a]! - d;
    hi[a] = hi[a]! + d;
    return -(sampleLevel(L, hi[0], hi[1], hi[2]) - sampleLevel(L, lo[0], lo[1], lo[2])) / (2 * d);
  });
  return g as V3;
}

const sdBox = (x: number, y: number, z: number, b: number) => {
  const qx = Math.abs(x) - b, qy = Math.abs(y) - b, qz = Math.abs(z) - b;
  return Math.min(Math.max(qx, qy, qz), 0) + Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
};

/** A Gaussian charge blob (total q, C) of width max(sigma, h) on a system's gas cells, as a density (C/m^3)
 * normalised analytically (a box holding part of it gets that part; point-charge responses). */
export function blobRho(sys: ElectroSystem, c: V3, q: number, sigma: number): Float32Array {
  const { nx, ny, nz, h, hz, origin } = sys.geom;
  const sg = Math.max(sigma, h);
  const rho = new Float32Array(nx * ny * nz);
  const r = Math.ceil((4 * sg) / h);
  const ic = Math.floor((c[0] - origin[0]) / h), jc = Math.floor((c[1] - origin[1]) / h), kc = Math.floor((c[2] - origin[2]) / hz);
  let sum = 0;
  for (let dk = -r; dk <= r; dk++) for (let dj = -r; dj <= r; dj++) for (let di = -r; di <= r; di++) {
    const i = ic + di, j = jc + dj, k = kc + dk;
    if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
    const kk = ((k % nz) + nz) % nz;
    const cell = i + nx * (j + ny * kk);
    if (!sys.gas[cell]) continue;
    const x = origin[0] + (i + 0.5) * h, y = origin[1] + (j + 0.5) * h, z = origin[2] + (k + 0.5) * hz;
    const w = Math.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * sg * sg));
    rho[cell] = rho[cell]! + w;
    sum += w;
  }
  // analytic normalisation: a box that holds only part of the blob gets only its part
  void sum;
  const f = q / (Math.pow(2 * Math.PI, 1.5) * sg * sg * sg);
  for (let m = 0; m < rho.length; m++) if (rho[m]) rho[m] = rho[m]! * f;
  return rho;
}

/** A cubic box of n^3 cells of size h centred at c, inside `levels` (its parents): the conductors plus a
 * frame 1.5 cells in from the box edge that carries the parents' potential. Solved and appended.
 * `rhoOf`: an optional space charge on the box's own grid (the parents carry theirs). */
export async function addBox(device: Device, levels: Level[], conductors: Electrode[], c: V3, n: number, h: number, tol = 1e-7, rhoOf?: (sys: ElectroSystem) => Float32Array): Promise<Level> {
  const half = 0.5 * n * h;
  const g: GridGeom = { nx: n, ny: n, nz: n, h, hz: h, origin: [c[0] - half, c[1] - half, c[2] - half] };
  const fh = half - 1.5 * h;
  const parents = levels.slice();
  const frame: Electrode = {
    name: "frame",
    potential: 0,
    sdf: (x, y, z) => -sdBox(x - c[0], y - c[1], z - c[2], fh),
    potentialAt: (x, y, z) => potentialAt(parents, [x, y, z]),
  };
  const sys = buildElectrostatics(g, [...conductors, frame]);
  const sol = await solveLaplace(device, sys, tol, 800, rhoOf?.(sys));
  // trusted: a quarter box in from the frame (the frame's interpolation error has decayed there)
  const tr = 0.5 * fh;
  const L = makeLevel(sys, sol, false, [c[0] - tr, c[1] - tr, c[2] - tr], [c[0] + tr, c[1] + tr, c[2] + tr]);
  levels.push(L);
  return L;
}

export interface TipProfile {
  /** Max-field surface point and its outward normal. */
  apex: V3;
  normal: V3;
  /** Surface field per volt (fit of phi along the normal on the finest box). */
  E0: number;
  /** The field line from the surface: distance x (m) and |E| per volt, x[0] = 0. */
  x: number[];
  E: number[];
  /** Points of the field line (m). */
  path: V3[];
  /** Finest h, and the strongest fitted field at least radius/3 from the apex (another corner) and where. */
  hFinest: number;
  second: number;
  secondAt: V3;
}

/** Max surface field of `emitter` near `guess` (within `radius`) on the finest level, the surface field
 * by a cubic fit of phi along the normal (phi(0) = V), and the field line out to `decay` x E0. */
export function tipProfile(levels: Level[], emitter: Electrode, guess: V3, radius: number, decay = 0.02, maxLen = 0.05): TipProfile {
  const F = levels[levels.length - 1]!;
  const { nx, ny, nz, h, origin } = F.sys.geom;
  const sdf = emitter.sdf;
  const V = emitter.potential;
  const nrm = (p: V3): V3 => {
    const e = 1e-3 * h;
    const gx = sdf(p[0] + e, p[1], p[2]) - sdf(p[0] - e, p[1], p[2]);
    const gy = sdf(p[0], p[1] + e, p[2]) - sdf(p[0], p[1] - e, p[2]);
    const gz = sdf(p[0], p[1], p[2] + e) - sdf(p[0], p[1], p[2] - e);
    const l = Math.hypot(gx, gy, gz) || 1;
    return [gx / l, gy / l, gz / l];
  };
  const surfaceField = (s: V3, n: V3): number => fitSurfaceField(F, V, s, n) * Math.sign(V || 1);
  // candidates: surface points projected (Newton on the SDF) from the finest grid's cells within `radius`
  // of the guess; the field fitted at each, then averaged over the candidates within 1.5 h of the maximum
  // (one max over noisy fits would be biased high)
  const project = (p: V3): { s: V3; n: V3 } => {
    let s: V3 = [...p];
    let n = nrm(s);
    for (let it = 0; it < 30; it++) {
      const d = sdf(s[0], s[1], s[2]);
      n = nrm(s);
      s = [s[0] - d * n[0], s[1] - d * n[1], s[2] - d * n[2]];
      if (Math.abs(d) < 1e-5 * h) break;
    }
    return { s, n: nrm(s) };
  };
  const cand: { s: V3; n: V3; e: number }[] = [];
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const p: V3 = [origin[0] + (i + 0.5) * h, origin[1] + (j + 0.5) * h, origin[2] + (k + 0.5) * h];
    if (Math.hypot(p[0] - guess[0], p[1] - guess[1], p[2] - guess[2]) > radius) continue;
    if (!inside(F, p, 4 * h)) continue;
    const d = sdf(p[0], p[1], p[2]);
    if (d < 0.5 * h || d > 1.5 * h) continue;
    const { s, n } = project(p);
    cand.push({ s, n, e: surfaceField(s, n) });
  }
  if (!cand.length) throw new Error("tipProfile: no surface candidates near the guess");
  let bi = 0;
  cand.forEach((c, i) => { if (c.e > cand[bi]!.e) bi = i; });
  const bestS = cand[bi]!.s, bestN = cand[bi]!.n;
  const near = cand.filter((c) => Math.hypot(c.s[0] - bestS[0], c.s[1] - bestS[1], c.s[2] - bestS[2]) < 1.5 * h);
  const E0 = near.reduce((a, c) => a + c.e, 0) / near.length;
  // the strongest competing surface point at least `radius / 3` away (another corner), for the record
  let second = -Infinity;
  let secondAt: V3 = bestS;
  for (const c of cand) {
    if (Math.hypot(c.s[0] - bestS[0], c.s[1] - bestS[1], c.s[2] - bestS[2]) > radius / 3 && c.e > second) { second = c.e; secondAt = c.s; }
  }
  // field line: from x = 2 h along the normal, then RK2 along E
  const x: number[] = [0], E: number[] = [E0], path: V3[] = [bestS];
  for (let m = 1; m <= 2; m++) {
    const p: V3 = [bestS[0] + m * h * bestN[0], bestS[1] + m * h * bestN[1], bestS[2] + m * h * bestN[2]];
    const f = fieldAt(levels, p);
    x.push(m * h);
    E.push(Math.hypot(...f) * Math.sign(V || 1));
    path.push(p);
  }
  let p = path[path.length - 1]!;
  let s = x[x.length - 1]!;
  while (s < maxLen) {
    const L = finestAt(levels, p, 3);
    const ds = 0.5 * L.sys.geom.h;
    const f = fieldAt(levels, p);
    const m = Math.hypot(...f);
    if (!(m > decay * Math.abs(E0))) break;
    const sg = Math.sign(V || 1);
    const pm: V3 = [p[0] + (0.5 * ds * sg * f[0]) / m, p[1] + (0.5 * ds * sg * f[1]) / m, p[2] + (0.5 * ds * sg * f[2]) / m];
    const fm = fieldAt(levels, pm);
    const mm = Math.hypot(...fm) || 1;
    p = [p[0] + (ds * sg * fm[0]) / mm, p[1] + (ds * sg * fm[1]) / mm, p[2] + (ds * sg * fm[2]) / mm];
    if (emitter.sdf(p[0], p[1], p[2]) < 0) break;
    s += ds;
    x.push(s);
    E.push(Math.hypot(...fieldAt(levels, p)));
    path.push(p);
  }
  return { apex: bestS, normal: bestN, E0, x, E, path, hFinest: h, second, secondAt };
}

/** The outward normal field at surface point s (normal n) of a conductor at potential V on level F: a cubic
 * least-squares fit of phi - V along the normal at 2..8 cells out, E = -d phi/dx at 0 (signed: positive
 * pointing out of the conductor). */
export function fitSurfaceField(F: Level, V: number, s: V3, n: V3): number {
  const h = F.sys.geom.h;
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
  for (let m = 2; m <= 8; m++) {
    const x = m * h;
    const y = sampleLevel(F, s[0] + x * n[0], s[1] + x * n[1], s[2] + x * n[2]) - V;
    const r = [x, x * x, x * x * x];
    for (let p = 0; p < 3; p++) { b[p]! += r[p]! * y; for (let q = 0; q < 3; q++) A[p]![q]! += r[p]! * r[q]!; }
  }
  return -solve3(A, b)[0]!;
}

function solve3(A: number[][], b: number[]): number[] {
  const M = A.map((r, i) => [...r, b[i]!]);
  for (let c = 0; c < 3; c++) {
    let piv = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r]![c]!) > Math.abs(M[piv]![c]!)) piv = r;
    [M[c], M[piv]] = [M[piv]!, M[c]!];
    for (let r = 0; r < 3; r++) {
      if (r === c) continue;
      const f = M[r]![c]! / M[c]![c]!;
      for (let q = c; q < 4; q++) M[r]![q]! -= f * M[c]![q]!;
    }
  }
  return [0, 1, 2].map((i) => M[i]![3]! / M[i]![i]!);
}

/** Trilinear stencil (cells, weights) of a point on a level, as `sampleLevel` reads it (clamped, z-periodic
 * on a periodic level). */
function stencil(L: { sys: ElectroSystem; periodicZ: boolean }, x: number, y: number, z: number): { c: number[]; w: number[] } {
  const { nx, ny, nz, h, hz, origin } = L.sys.geom;
  const fx = (x - origin[0]) / h - 0.5, fy = (y - origin[1]) / h - 0.5, fz = (z - origin[2]) / hz - 0.5;
  const i0 = Math.floor(fx), j0 = Math.floor(fy), k0 = Math.floor(fz);
  const tx = fx - i0, ty = fy - j0, tz = fz - k0;
  const c: number[] = [], w: number[] = [];
  for (let dk = 0; dk < 2; dk++) for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
    const i = Math.min(Math.max(i0 + di, 0), nx - 1), j = Math.min(Math.max(j0 + dj, 0), ny - 1);
    const k = L.periodicZ ? (((k0 + dk) % nz) + nz) % nz : Math.min(Math.max(k0 + dk, 0), nz - 1);
    c.push(i + nx * (j + ny * k));
    w.push((di ? tx : 1 - tx) * (dj ? ty : 1 - ty) * (dk ? tz : 1 - tz));
  }
  return { c, w };
}

/** Reciprocity weights of a sub-grid tip on a (production) root grid: W_c such that the apex surface field
 * (outward, the fitSurfaceField functional on the finest of a chain of boxes around the apex) changes by
 * sum_c W_c rho_c for a space charge rho (C/m^3) on the root cells, everything else fixed. It is the
 * discrete adjoint of the one-way nested chain: lambda_F = A_F^-1 l on the finest box (A symmetric), each
 * box's frame terms scattered back to the parent cells they were interpolated from, lambda_P = A_P^-1 s_P,
 * down to the root; W_c = (lambda_0[c] + sum over the boxes' cells inside root cell c of lambda_L) / eps0
 * (the boxes see the root's charge piecewise constant). `apex`, `normal`: the max-field surface point and
 * its outward normal (from the forward reference). */
export async function adjointTipWeights(device: Device, root: ElectroSystem, rootPeriodicZ: boolean, conductors: Electrode[], apex: V3, normal: V3, factors: number[], NB = 128, tol = 1e-8): Promise<Float64Array> {
  type Lv = { sys: ElectroSystem; periodicZ: boolean; lo: V3; hi: V3 };
  const g0 = root.geom;
  const lv: Lv[] = [{ sys: root, periodicZ: rootPeriodicZ, lo: [-Infinity, -Infinity, -Infinity], hi: [Infinity, Infinity, Infinity] }];
  let h = g0.h;
  for (const f of factors) {
    h /= f;
    const half = 0.5 * NB * h;
    const g: GridGeom = { nx: NB, ny: NB, nz: NB, h, hz: h, origin: [apex[0] - half, apex[1] - half, apex[2] - half] };
    const fh = half - 1.5 * h;
    const frame: Electrode = { name: "frame", potential: 0, sdf: (x, y, z) => -sdBox(x - apex[0], y - apex[1], z - apex[2], fh) };
    const sys = buildElectrostatics(g, [...conductors, frame]);
    const tr = 0.5 * fh;
    lv.push({ sys, periodicZ: false, lo: [apex[0] - tr, apex[1] - tr, apex[2] - tr], hi: [apex[0] + tr, apex[1] + tr, apex[2] + tr] });
  }
  const finest = (upTo: number, p: V3): number => {
    for (let q = upTo; q > 0; q--) if (p.every((v, a) => v >= lv[q]!.lo[a]! + 2 * lv[q]!.sys.geom.h && v <= lv[q]!.hi[a]! - 2 * lv[q]!.sys.geom.h)) return q;
    return 0;
  };
  const src = lv.map((L) => new Float32Array(L.sys.geom.nx * L.sys.geom.ny * L.sys.geom.nz));
  // l: the surface-field functional on the finest level
  const F = lv.length - 1;
  {
    const hF = lv[F]!.sys.geom.h;
    const xs = [2, 3, 4, 5, 6, 7, 8].map((m) => m * hF);
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const x of xs) { const r = [x, x * x, x * x * x]; for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) A[p]![q]! += r[p]! * r[q]!; }
    for (const x of xs) {
      // first row of (X^T X)^-1 X^T: the weight of this sample in a1; E = -a1
      const coef = solve3(A, [x, x * x, x * x * x])[0]!;
      const st = stencil(lv[F]!, apex[0] + x * normal[0], apex[1] + x * normal[1], apex[2] + x * normal[2]);
      st.c.forEach((c, i) => { if (lv[F]!.sys.gas[c]) src[F]![c] = src[F]![c]! - coef * st.w[i]!; });
    }
  }
  const lam: Float32Array[] = new Array(lv.length);
  for (let L = F; L >= 0; L--) {
    const sys = lv[L]!.sys;
    const sol = await solveLaplace(device, { ...sys, rhsBoundary: new Float32Array(src[L]!.length) }, tol, 1200, (() => { const r = new Float32Array(src[L]!.length); for (let c = 0; c < r.length; c++) r[c] = src[L]![c]! * EPS0_; return r; })());
    lam[L] = sol.phi;
    if (L === 0) break;
    // scatter the frame terms to the parents: rhs[c] += phi_parent(crossing) / (len dist)
    const C = sys.cuts, g = sys.geom, fe = sys.electrodes.length - 1;
    for (let m = 0; m < C.count; m++) {
      if (C.electrode[m] !== fe) continue;
      const c = C.cell[m]!;
      const lc = lam[L]![c]!;
      if (lc === 0) continue;
      const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
      const p: V3 = [g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.hz];
      p[C.axis[m]!] = p[C.axis[m]!]! + C.sign[m]! * C.dist[m]!;
      const len = C.axis[m] === 2 ? g.hz : g.h;
      const b = 1 / (len * C.dist[m]!);
      const P = finest(L - 1, p);
      const st = stencil(lv[P]!, p[0], p[1], p[2]);
      st.c.forEach((cc, q) => { if (lv[P]!.sys.gas[cc]) src[P]![cc] = src[P]![cc]! + lc * b * st.w[q]!; });
    }
  }
  // gather onto the root cells
  const W = new Float64Array(lam[0]!.length);
  for (let c = 0; c < W.length; c++) W[c] = root.gas[c] ? lam[0]![c]! : 0;
  for (let L = 1; L <= F; L++) {
    const g = lv[L]!.sys.geom;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
      const c = i + g.nx * (j + g.ny * k);
      if (!lv[L]!.sys.gas[c] || lam[L]![c] === 0) continue;
      const x = g.origin[0] + (i + 0.5) * g.h, y = g.origin[1] + (j + 0.5) * g.h, z = g.origin[2] + (k + 0.5) * g.hz;
      const ri = Math.floor((x - g0.origin[0]) / g0.h), rj = Math.floor((y - g0.origin[1]) / g0.h);
      let rk = Math.floor((z - g0.origin[2]) / g0.hz);
      if (rootPeriodicZ) rk = ((rk % g0.nz) + g0.nz) % g0.nz;
      if (ri < 0 || rj < 0 || rk < 0 || ri >= g0.nx || rj >= g0.ny || rk >= g0.nz) continue;
      const rc = ri + g0.nx * (rj + g0.ny * rk);
      if (root.gas[rc]) W[rc] = W[rc]! + lam[L]![c]!;
    }
  }
  for (let c = 0; c < W.length; c++) W[c] = W[c]! / EPS0_;
  return W;
}
