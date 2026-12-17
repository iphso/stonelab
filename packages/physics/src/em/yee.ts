// The Yee grid FdtdSolver steps, its update coefficients, and a CPU reference step in f64.
//
// Layout. A box of nx x ny x nz cubic cells (side dx) has (nx+1)(ny+1)(nz+1) nodes,
// node(i, j, k) = i + (nx+1) * (j + (ny+1) * k), and E and H are one vec4 per node, Yee-staggered:
//
//   E.x at ((i+1/2) dx, j dx, k dx)        H.x at (i dx, (j+1/2) dx, (k+1/2) dx)
//   E.y at (i dx, (j+1/2) dx, k dx)        H.y at ((i+1/2) dx, j dx, (k+1/2) dx)
//   E.z at (i dx, j dx, (k+1/2) dx)        H.z at ((i+1/2) dx, (j+1/2) dx, k dx)
//
// A component whose position falls outside the box is unused and stays 0. The walls are PEC:
// tangential E on them is 0, which the coefficients enforce (ca = cb = 0 there), as they do on
// every edge of a PEC cell inside the box.
//
// Update (SI; leapfrog, H at half steps):
//   H -= (dt / (mu0 dx)) curl E
//   E  = ca E + cb curl H,  ca = (1 - s) / (1 + s),  cb = dt / (eps dx (1 + s)),  s = sigma dt / (2 eps)
// with eps and sigma the mean of the cells sharing the edge (the conductivity term
// semi-implicit, so any conductivity is stable).
//
// Courant limit for cubic cells: c dt <= dx / sqrt(3).
import type { Dims } from "../grid/grid.js";

export const C0 = 299_792_458;
export const MU0 = 4e-7 * Math.PI;
export const EPS0 = 1 / (MU0 * C0 * C0);

export interface YeeMaterials {
  /** relative permittivity per cell (cell(i, j, k) = i + nx (j + ny k)), or one value */
  permittivity: Float32Array | number;
  /** conductivity per cell, S/m, or one value */
  conductivity: Float32Array | number;
  /** 1 where a cell is PEC (metal) */
  pec?: Uint8Array;
}

export function nodeCount(dims: Dims): number {
  return (dims[0] + 1) * (dims[1] + 1) * (dims[2] + 1);
}

export function nodeIndex(dims: Dims, i: number, j: number, k: number): number {
  return i + (dims[0] + 1) * (j + (dims[1] + 1) * k);
}

export function cellCount(dims: Dims): number {
  return dims[0] * dims[1] * dims[2];
}

/** The largest stable step for cubic cells, times `courant` (< 1). */
export function stableDt(dx: number, courant = 0.99): number {
  return (courant * dx) / (C0 * Math.sqrt(3));
}

/** E's update coefficients, two vec4 per node: (ca.x, ca.y, ca.z, 0), (cb.x, cb.y, cb.z, 0). */
/** What each pair of faces is. x, y: PEC walls, or periodic (the box repeats: node n_a is node 0
 * again, and stays unused). z: PEC walls, or absorbing (first-order Mur on the tangential E, for
 * waves leaving along z through a homogeneous layer of cells at each face). Default: all PEC. */
export interface YeeBoundary {
  x?: "pec" | "periodic";
  y?: "pec" | "periodic";
  z?: "pec" | "absorbing";
}

const periodicAxes = (b?: YeeBoundary): [boolean, boolean, boolean] => [b?.x === "periodic", b?.y === "periodic", false];

/** Mur's first-order factor for a face of cells with relative permittivity eps_r:
 * (v dt - dx) / (v dt + dx), v = c / sqrt(eps_r). */
export function murFactor(dx: number, dt: number, permittivity: number): number {
  const v = (C0 / Math.sqrt(permittivity)) * dt;
  return (v - dx) / (v + dx);
}

export function yeeCoefficients(dims: Dims, dx: number, dt: number, materials: YeeMaterials, boundary?: YeeBoundary): Float32Array {
  const [nx, ny, nz] = dims;
  const periodic = periodicAxes(boundary);
  const at = (field: Float32Array | number, cell: number) => (typeof field === "number" ? field : field[cell]!);
  const out = new Float32Array(nodeCount(dims) * 8);
  // the cells sharing an edge, as (di, dj, dk) offsets from the edge's node, per component
  const sharing: [number, number, number][][] = [
    [[0, 0, 0], [0, -1, 0], [0, 0, -1], [0, -1, -1]],
    [[0, 0, 0], [-1, 0, 0], [0, 0, -1], [-1, 0, -1]],
    [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [-1, -1, 0]],
  ];
  const n3 = [nx, ny, nz];
  // a node index across axis a is a live edge position: off the walls, or anywhere but the
  // duplicate last node when the axis is periodic
  const off = (v: number, a: number) => (periodic[a] ? v < n3[a]! : v > 0 && v < n3[a]!);
  const wrap = (v: number, a: number) => (periodic[a] ? (v + n3[a]!) % n3[a]! : v);
  for (let k = 0; k <= nz; k++) {
    for (let j = 0; j <= ny; j++) {
      for (let i = 0; i <= nx; i++) {
        const n = nodeIndex(dims, i, j, k);
        for (let c = 0; c < 3; c++) {
          // inside the box along its own axis, off the walls across it
          const along = [i < nx, j < ny, k < nz][c];
          const across = [
            [off(j, 1), off(k, 2)],
            [off(i, 0), off(k, 2)],
            [off(i, 0), off(j, 1)],
          ][c]!;
          if (!along || !across[0] || !across[1]) continue;
          let eps = 0;
          let sigma = 0;
          let metal = false;
          for (const [di, dj, dk] of sharing[c]!) {
            const cell = wrap(i + di, 0) + nx * (wrap(j + dj, 1) + ny * (k + dk));
            if (materials.pec?.[cell]) metal = true;
            eps += at(materials.permittivity, cell) / 4;
            sigma += at(materials.conductivity, cell) / 4;
          }
          if (metal) continue;
          const e = EPS0 * eps;
          const s = (sigma * dt) / (2 * e);
          out[n * 8 + c] = (1 - s) / (1 + s);
          out[n * 8 + 4 + c] = dt / (e * dx * (1 + s));
        }
      }
    }
  }
  return out;
}

/** Whether node n's E component c is a live edge (not a wall or metal): a valid source spot. */
export function liveEdge(coefficients: Float32Array, node: number, component: number): boolean {
  return coefficients[node * 8 + 4 + component]! !== 0;
}

export interface YeeState {
  dims: Dims;
  e: Float64Array;
  h: Float64Array;
}

export function yeeState(dims: Dims): YeeState {
  return { dims, e: new Float64Array(nodeCount(dims) * 4), h: new Float64Array(nodeCount(dims) * 4) };
}

/** A soft source added to E after its update: one edge, or every live edge of one component in
 * the plane k = `plane` (a current sheet: a plane wave each way along z). */
export type YeeInject =
  | { node: number; component: number; value: number }
  | { plane: number; component: number; value: number };

/** One step on the CPU in f64 -- the same update as fdtd-wgsl.ts, written from the equations
 * above rather than from the WGSL. With an absorbing z boundary, `mur` gives the factor at the
 * z = 0 and z = nz faces (murFactor). */
export function yeeStepReference(
  state: YeeState,
  coefficients: Float32Array,
  hCoefficient: number,
  inject?: YeeInject,
  boundary?: YeeBoundary,
  mur?: [number, number],
): void {
  const { dims, e, h } = state;
  const [nx, ny, nz] = dims;
  const [px, py] = periodicAxes(boundary);
  const N = (i: number, j: number, k: number) => i + (nx + 1) * (j + (ny + 1) * k);
  const ip = (i: number) => (px ? (i + 1) % nx : i + 1);
  const jp = (j: number) => (py ? (j + 1) % ny : j + 1);
  const im = (i: number) => (px ? (i - 1 + nx) % nx : Math.max(i - 1, 0));
  const jm = (j: number) => (py ? (j - 1 + ny) % ny : Math.max(j - 1, 0));
  // the tangential E on and next to each z face, as it was before this step (Mur needs it)
  const absorbing = boundary?.z === "absorbing";
  const before = absorbing ? [0, 1, nz - 1, nz].map((k) => {
    const plane = new Float64Array((nx + 1) * (ny + 1) * 2);
    for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) {
      plane[(i + (nx + 1) * j) * 2] = e[N(i, j, k) * 4]!;
      plane[(i + (nx + 1) * j) * 2 + 1] = e[N(i, j, k) * 4 + 1]!;
    }
    return plane;
  }) : null;
  // H from curl E
  for (let k = 0; k <= nz; k++) {
    for (let j = 0; j <= ny; j++) {
      for (let i = 0; i <= nx; i++) {
        const n = N(i, j, k) * 4;
        if (j < ny && k < nz && (!px || i < nx)) {
          const dEz = e[N(i, jp(j), k) * 4 + 2]! - e[n + 2]!;
          const dEy = e[N(i, j, k + 1) * 4 + 1]! - e[n + 1]!;
          h[n] = h[n]! - hCoefficient * (dEz - dEy);
        }
        if (i < nx && k < nz && (!py || j < ny)) {
          const dEx = e[N(i, j, k + 1) * 4]! - e[n]!;
          const dEz = e[N(ip(i), j, k) * 4 + 2]! - e[n + 2]!;
          h[n + 1] = h[n + 1]! - hCoefficient * (dEx - dEz);
        }
        if (i < nx && j < ny) {
          const dEy = e[N(ip(i), j, k) * 4 + 1]! - e[n + 1]!;
          const dEx = e[N(i, jp(j), k) * 4]! - e[n]!;
          h[n + 2] = h[n + 2]! - hCoefficient * (dEy - dEx);
        }
      }
    }
  }
  // E from curl H (coefficients are 0 on walls and metal, so clamped neighbours there are inert)
  for (let k = 0; k <= nz; k++) {
    for (let j = 0; j <= ny; j++) {
      for (let i = 0; i <= nx; i++) {
        const n = N(i, j, k);
        const hc = n * 4;
        const him = N(im(i), j, k) * 4;
        const hjm = N(i, jm(j), k) * 4;
        const hkm = N(i, j, Math.max(k - 1, 0)) * 4;
        const curl = [
          h[hc + 2]! - h[hjm + 2]! - (h[hc + 1]! - h[hkm + 1]!),
          h[hc]! - h[hkm]! - (h[hc + 2]! - h[him + 2]!),
          h[hc + 1]! - h[him + 1]! - (h[hc]! - h[hjm]!),
        ];
        for (let c = 0; c < 3; c++) {
          e[hc + c] = coefficients[n * 8 + c]! * e[hc + c]! + coefficients[n * 8 + 4 + c]! * curl[c]!;
        }
      }
    }
  }
  if (inject) {
    if ("node" in inject) {
      const at = inject.node * 4 + inject.component;
      e[at] = e[at]! + inject.value;
    } else {
      for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) {
        const n = N(i, j, inject.plane);
        if (liveEdge(coefficients, n, inject.component)) e[n * 4 + inject.component] = e[n * 4 + inject.component]! + inject.value;
      }
    }
  }
  // Mur: each face's tangential E from the wave arriving at it, wherever the edge next in is live
  if (before && mur) {
    for (const [face, inner, k, kIn, m] of [[0, 1, 0, 1, mur[0]], [3, 2, nz, nz - 1, mur[1]]] as const) {
      for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) {
        for (let c = 0; c < 2; c++) {
          if (!liveEdge(coefficients, N(i, j, kIn), c)) continue;
          const slot = (i + (nx + 1) * j) * 2 + c;
          e[N(i, j, k) * 4 + c] = before[inner]![slot]! + m * (e[N(i, j, kIn) * 4 + c]! - before[face]![slot]!);
        }
      }
    }
  }
}

/** Normal-incidence transmission and reflection amplitudes |t|, |r| of a slab of relative
 * permittivity eps_r, conductivity sigma (S/m; the solver's loss) and thickness d (m) in vacuum,
 * at frequency f: the Airy sums with the complex index n = sqrt(eps_r - i sigma / (omega eps0)).
 *   r1 = (1 - n) / (1 + n), P = exp(-i k0 n d)
 *   t = (1 - r1^2) P / (1 - r1^2 P^2),   r = r1 (1 - P^2) / (1 - r1^2 P^2) */
export function slabTransmission(permittivity: number, thickness: number, frequency: number, conductivity = 0): { t: number; r: number } {
  type Z = [number, number];
  const mul = (a: Z, b: Z): Z => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
  const div = (a: Z, b: Z): Z => {
    const d = b[0] * b[0] + b[1] * b[1];
    return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d];
  };
  const sqrt = (a: Z): Z => {
    const m = Math.hypot(a[0], a[1]);
    const re = Math.sqrt((m + a[0]) / 2);
    const im = Math.sign(a[1] || 1) * Math.sqrt(Math.max(0, (m - a[0]) / 2));
    return [re, im];
  };
  const omega = 2 * Math.PI * frequency;
  // eps_r - i sigma / (omega eps0): with exp(+i omega t) the lossy index has a negative imaginary part
  const n = sqrt([permittivity, -conductivity / (omega * EPS0)]);
  const r1 = div([1 - n[0], -n[1]], [1 + n[0], n[1]]);
  const phase = mul([0, -(omega / C0) * thickness], n); // -i k0 n d
  const P: Z = [Math.exp(phase[0]) * Math.cos(phase[1]), Math.exp(phase[0]) * Math.sin(phase[1])];
  const r1sq = mul(r1, r1);
  const P2 = mul(P, P);
  const denom: Z = [1 - mul(r1sq, P2)[0], -mul(r1sq, P2)[1]];
  const t = div(mul([1 - r1sq[0], -r1sq[1]], P), denom);
  const r = div(mul(r1, [1 - P2[0], -P2[1]]), denom);
  return { t: Math.hypot(t[0], t[1]), r: Math.hypot(r[0], r[1]) };
}

/** The PEC box's TE/TM_mnp resonance (Hz) in a homogeneous fill, continuum. */
export function cavityFrequency(size: readonly [number, number, number], permittivity: number, mode: readonly [number, number, number]): number {
  const s = mode.reduce((acc, m, a) => acc + (m / size[a]!) ** 2, 0);
  return (C0 / (2 * Math.sqrt(permittivity))) * Math.sqrt(s);
}

/** The same resonance on the Yee grid: the scheme's exact discrete dispersion,
 * sin^2(omega dt / 2) = (v dt / dx)^2 sum_a sin^2(pi m_a / (2 n_a)), v = c / sqrt(eps_r). */
export function yeeCavityFrequency(dims: Dims, dx: number, dt: number, permittivity: number, mode: readonly [number, number, number]): number {
  const v = C0 / Math.sqrt(permittivity);
  const s = mode.reduce((acc, m, a) => acc + Math.sin((Math.PI * m) / (2 * dims[a]!)) ** 2, 0);
  const theta = 2 * Math.asin(((v * dt) / dx) * Math.sqrt(s));
  return theta / (2 * Math.PI * dt);
}
