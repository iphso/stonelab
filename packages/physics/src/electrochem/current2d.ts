// Secondary current distribution in a planar cross-section of an electrolysis cell.
//
// The bath is a uniform ohmic conductor (kappa, S/m): div(kappa grad phi) = 0. Every metal body
// in it -- anodes, cathodes, a graphite crucible wall, a ladle, a collection cup -- is an
// equipotential Phi_k with a kinetic surface (kinetics.ts) on its wetted boundary. A body is
// driven at a set potential, at a set net current, or left floating (net current zero: a
// bipolar conductor, which is what a ladle or cup between the electrodes becomes).
//
// Discretisation: cell-centred finite volumes on a uniform grid of spacing h, per unit depth
// (currents in A/m; multiply by the immersed length for amps, ignoring end effects). Bodies
// and the container are signed-distance functions. A face between a bath cell P and a body
// cell N is cut at the interface, a distance theta*h from P (Shortley-Weller, theta from
// linear interpolation of the body's SDF). On that face the interface potential phi_s is an
// unknown, with
//   ohmic:    i_f = kappa (phi_s - phi_P) / theta              (A/m, into the bath)
//   kinetic:  i_f = A_f j(Phi_k - phi_s)                       (A_f = h |n . e_axis|)
// A_f is the share of true interface length the face stands for: the x-faces crossing an
// interface element dL number |n_x| dL / h, so weighting each by h|n_x| sums to
// int (n_x^2 + n_y^2) dL = perimeter. The staircase (4/pi too long for a circle) never enters
// the reaction area; and kappa d(phi)/dx = j_n n_x makes the two expressions consistent.
// Faces to the container wall (or the grid edge) are insulating.
//
// Unknowns: phi in each bath cell, phi_s on each cut face, Phi_k for floating / current-driven
// bodies. Damped Newton on the full system, sparse direct solves (ehd/sparse, nested
// dissection on the grid with the body potentials ordered last).

import { type Surface, surfaceRate } from "./kinetics";
import { SparseBuilder, SparseLU, nestedDissection } from "../ehd/sparse";

export type SDF = (x: number, y: number) => number;

export type Drive =
  | { kind: "potential"; V: number }
  | { kind: "current"; I: number }   // net anodic current per unit depth, A/m
  | { kind: "floating" };

export interface Body {
  name: string;
  /** Signed distance, < 0 inside the metal. */
  sdf: SDF;
  surface: Surface;
  drive: Drive;
}

export interface Cell2DSpec {
  /** Bath region, < 0 inside (e.g. the crucible's inner wall). */
  container: SDF;
  /** Grid box [x0, y0, x1, y1], m. */
  bounds: [number, number, number, number];
  h: number;
  /** Bath conductivity, S/m. */
  kappa: number;
  T: number;
  bodies: Body[];
}

export interface SolveOptions {
  maxIter: number;
  /** Largest Newton update of any potential, V. */
  maxStep: number;
  /** Converged when every current residual is below tol times the largest body current. */
  tol: number;
  /** Smallest theta (keeps a face whose interface nearly touches P well conditioned). */
  thetaMin: number;
}

export const SOLVE_DEFAULTS: SolveOptions = { maxIter: 200, maxStep: 0.1, tol: 1e-9, thetaMin: 1e-3 };

export interface Face {
  cell: number;        // bath cell index (grid index)
  body: number;
  theta: number;
  area: number;        // A_f, m per unit depth
  x: number; y: number; // interface point
  nx: number; ny: number; // outward normal of the body there
}

export interface BodyResult {
  name: string;
  Phi: number;
  /** Net anodic current per unit depth, A/m. */
  I: number;
  /** Sum of the anodic (> 0) and cathodic (< 0) face currents: a floating body's bipolar current is Ia = -Ic. */
  Ia: number;
  Ic: number;
  /** Net current of each reaction on this body, A/m (same order as body.surface). */
  byReaction: number[];
  /** Wetted perimeter the faces represent, m. */
  perimeter: number;
}

export interface Cell2DResult {
  nx: number; ny: number; h: number; x0: number; y0: number;
  /** Bath potential per grid cell (NaN off the bath). */
  phi: Float64Array;
  faces: Face[];
  /** Current density on each face, A/m^2 (anodic positive). */
  jFace: Float64Array;
  bodies: BodyResult[];
  iterations: number;
  converged: boolean;
  residual: number;
}

const BATH = -1, OUTSIDE = -2;

function sdfNormal(sdf: SDF, x: number, y: number, eps: number): [number, number] {
  const gx = sdf(x + eps, y) - sdf(x - eps, y);
  const gy = sdf(x, y + eps) - sdf(x, y - eps);
  const g = Math.hypot(gx, gy) || 1;
  return [gx / g, gy / g];
}

export function solveCell2D(spec: Cell2DSpec, options: Partial<SolveOptions> = {}): Cell2DResult {
  const o = { ...SOLVE_DEFAULTS, ...options };
  const { h, kappa, T, bodies } = spec;
  const [x0, y0, x1, y1] = spec.bounds;
  const nx = Math.round((x1 - x0) / h), ny = Math.round((y1 - y0) / h);
  const xc = (i: number) => x0 + (i + 0.5) * h, yc = (j: number) => y0 + (j + 0.5) * h;

  // classify cells: body index, BATH or OUTSIDE
  const kind = new Int32Array(nx * ny);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const x = xc(i), y = yc(j);
    let k = -1;
    for (let b = 0; b < bodies.length; b++) if (bodies[b].sdf(x, y) <= 0) { k = b; break; }
    kind[i * ny + j] = k >= 0 ? k : spec.container(x, y) < 0 ? BATH : OUTSIDE;
  }
  if (!bodies.some(b => b.drive.kind === "potential")) throw new Error("solveCell2D: at least one body must be potential-driven (sets the reference)");

  // unknown numbering
  const bathIdx = new Int32Array(nx * ny).fill(-1);
  const cellI: number[] = [], cellJ: number[] = [];
  let n = 0;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) if (kind[i * ny + j] === BATH) {
    bathIdx[i * ny + j] = n++; cellI.push(i); cellJ.push(j);
  }
  const nBath = n;
  if (nBath === 0) throw new Error("solveCell2D: no bath cells");

  // cut faces
  const faces: Face[] = [];
  const DIRS: [number, number][] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const c = i * ny + j;
    if (kind[c] !== BATH) continue;
    for (const [di, dj] of DIRS) {
      const ii = i + di, jj = j + dj;
      if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
      const b = kind[ii * ny + jj];
      if (b < 0) continue;
      const sdf = bodies[b].sdf;
      const sP = sdf(xc(i), yc(j)), sN = sdf(xc(ii), yc(jj));
      const theta = Math.max(o.thetaMin, Math.min(1, sP / (sP - sN)));
      const x = xc(i) + di * theta * h, y = yc(j) + dj * theta * h;
      const [nX, nY] = sdfNormal(sdf, x, y, 1e-3 * h);
      faces.push({ cell: c, body: b, theta, area: h * Math.abs(di !== 0 ? nX : nY), x, y, nx: nX, ny: nY });
    }
  }
  const nFace = faces.length;
  const faceBase = nBath;
  for (const f of faces) { cellI.push(Math.floor(f.cell / ny)); cellJ.push(f.cell % ny); }
  n += nFace;
  const bodyUnknown = new Int32Array(bodies.length).fill(-1);
  for (let b = 0; b < bodies.length; b++) if (bodies[b].drive.kind !== "potential") {
    bodyUnknown[b] = n++; cellI.push(-1); cellJ.push(-1);
  }
  const order = nestedDissection(Int32Array.from(cellI), Int32Array.from(cellJ), nx, ny);

  // state
  const Vset = bodies.filter(b => b.drive.kind === "potential").map(b => (b.drive as { V: number }).V);
  const mid = 0.5 * (Math.min(...Vset) + Math.max(...Vset));
  const x = new Float64Array(n).fill(mid);
  const Phi = (b: number) => {
    const d = bodies[b].drive;
    return d.kind === "potential" ? d.V : x[bodyUnknown[b]];
  };

  const F = new Float64Array(n);
  let iterations = 0, converged = false, residual = Infinity;
  const jFace = new Float64Array(nFace);
  const djFace = new Float64Array(nFace);

  const evaluate = (A: SparseBuilder | null) => {
    F.fill(0);
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const c = i * ny + j, p = bathIdx[c];
      if (p < 0) continue;
      for (const [di, dj] of DIRS) {
        const ii = i + di, jj = j + dj;
        if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
        const q = bathIdx[ii * ny + jj];
        if (q < 0) continue;
        // current into P from N
        F[p] += kappa * (x[q] - x[p]);
        if (A) { A.add(p, q, kappa); A.add(p, p, -kappa); }
      }
    }
    for (let f = 0; f < nFace; f++) {
      const fc = faces[f], p = bathIdx[fc.cell], s = faceBase + f, g = kappa / fc.theta;
      const r = surfaceRate(bodies[fc.body].surface, Phi(fc.body) - x[s], T);
      jFace[f] = r.j; djFace[f] = r.dj;
      // cell balance: + current entering P through the face
      F[p] += g * (x[s] - x[p]);
      // face: ohmic = kinetic
      F[s] = g * (x[s] - x[p]) - fc.area * r.j;
      const bu = bodyUnknown[fc.body];
      if (bu >= 0) F[bu] += fc.area * r.j;
      if (A) {
        A.add(p, s, g); A.add(p, p, -g);
        A.add(s, s, g + fc.area * r.dj); A.add(s, p, -g);
        if (bu >= 0) { A.add(s, bu, -fc.area * r.dj); A.add(bu, s, -fc.area * r.dj); A.add(bu, bu, fc.area * r.dj); }
      }
    }
    for (let b = 0; b < bodies.length; b++) {
      const bu = bodyUnknown[b], d = bodies[b].drive;
      if (bu >= 0 && d.kind === "current") F[bu] -= d.I;
    }
  };

  const currentScale = () => {
    const per = new Float64Array(bodies.length);
    for (let f = 0; f < nFace; f++) per[faces[f].body] += Math.abs(faces[f].area * jFace[f]);
    return Math.max(1e-30, ...per);
  };

  for (iterations = 0; iterations < o.maxIter; iterations++) {
    const A = new SparseBuilder(n, 8 * n, true);
    evaluate(A);
    residual = 0;
    for (let u = 0; u < n; u++) residual = Math.max(residual, Math.abs(F[u]));
    residual /= currentScale();
    if (residual < o.tol) { converged = true; break; }
    // the body rows of a floating body with all branches switched off are empty: pin them
    for (let b = 0; b < bodies.length; b++) if (bodyUnknown[b] >= 0) A.add(bodyUnknown[b], bodyUnknown[b], 1e-30);
    const neg = new Float64Array(n);
    for (let u = 0; u < n; u++) neg[u] = -F[u];
    const dx = SparseLU.factor(A.toCSC(), order, 0.1).solve(neg);
    let mx = 0;
    for (let u = 0; u < n; u++) mx = Math.max(mx, Math.abs(dx[u]));
    const s = mx > o.maxStep ? o.maxStep / mx : 1;
    for (let u = 0; u < n; u++) x[u] += s * dx[u];
  }
  evaluate(null);

  const phi = new Float64Array(nx * ny).fill(NaN);
  for (let c = 0; c < nx * ny; c++) if (bathIdx[c] >= 0) phi[c] = x[bathIdx[c]];
  const results: BodyResult[] = bodies.map((b, k) => ({
    name: b.name, Phi: Phi(k), I: 0, Ia: 0, Ic: 0, byReaction: b.surface.map(() => 0), perimeter: 0,
  }));
  for (let f = 0; f < nFace; f++) {
    const fc = faces[f], r = results[fc.body];
    const i = fc.area * jFace[f];
    r.I += i; if (i > 0) r.Ia += i; else r.Ic += i;
    r.perimeter += fc.area;
    const q = surfaceRate(bodies[fc.body].surface, r.Phi - x[faceBase + f], T);
    q.parts.forEach((v, m) => { r.byReaction[m] += fc.area * v; });
  }
  return { nx, ny, h, x0, y0, phi, faces, jFace, bodies: results, iterations, converged, residual };
}

// ---- geometry helpers --------------------------------------------------------------------

/** Solid disc (a rod's cross-section), < 0 inside. */
export const disc = (cx: number, cy: number, r: number): SDF => (x, y) => Math.hypot(x - cx, y - cy) - r;
/** The region inside a circle (a crucible's bath), < 0 inside. */
export const insideCircle = disc;
/** A crucible wall as a body: metal everywhere outside radius r, < 0 there. */
export const wallOutside = (cx: number, cy: number, r: number): SDF => (x, y) => r - Math.hypot(x - cx, y - cy);
/** Axis-aligned box, half-widths (hx, hy). */
export const box = (cx: number, cy: number, hx: number, hy: number): SDF => (x, y) => {
  const dx = Math.abs(x - cx) - hx, dy = Math.abs(y - cy) - hy;
  return Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0);
};
/** Annulus (a tube or cup wall's cross-section), < 0 in the metal between ri and ro. */
export const ring = (cx: number, cy: number, ri: number, ro: number): SDF => (x, y) => {
  const r = Math.hypot(x - cx, y - cy);
  return Math.max(r - ro, ri - r);
};
