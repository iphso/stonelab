// Axisymmetric (r, z) primary current distribution: the bath conductance between two equipotential
// electrodes in a round cell, with an optional local conductivity factor (gas voids, diaphragms).
//
// Finite volumes on a uniform cell-centred grid, r in [0, R], z in [0, H]. Every cell is salt,
// insulator, or an electrode held at a fixed potential (anode 1, cathode 0). Faces between salt cells
// conduct kappa_face * (face area) / h, with face areas 2 pi r_face h (radial) and 2 pi r h (axial)
// per radian-integrated ring; kappa_face is the harmonic mean of the two cells. Faces to an electrode
// cell conduct over h/2. Anything not salt or electrode is an insulator, as is the outer boundary.
// The symmetric positive-definite system is solved by Jacobi-preconditioned conjugate gradients.
//
// G = I / (phi_anode - phi_cathode), the conductance of the bath alone (no kinetics, no bubbles
// unless they are put into kappaFactor). Resolution error is first order in h at electrode corners;
// the tests check the coaxial-cylinder limit G = 2 pi kappa L / ln(b/a).

export type AxCell = "salt" | "anode" | "cathode" | "insulator";

export interface AxisymSpec {
  R: number;            // outer radius, m
  H: number;            // height, m
  h: number;            // cell size, m
  kappa: number;        // bulk conductivity, S/m
  cell: (r: number, z: number) => AxCell;
  /** Local multiplier on kappa (0..1), e.g. Bruggeman (1-eps)^1.5 in a bubble layer. */
  kappaFactor?: (r: number, z: number) => number;
}

export interface AxisymResult {
  G: number;            // conductance, S
  nr: number; nz: number;
  phi: Float64Array;    // potential, anode 1, cathode 0 (NaN in insulators)
  iterations: number; residual: number;
  /** Current density magnitude at the anode surface, binned by cell: { r, z, j (A/m^2 per volt) }. */
  anodeFlux: { r: number; z: number; j: number }[];
}

export function solveAxisym(s: AxisymSpec, tol = 1e-10, maxIter = 20000): AxisymResult {
  const nr = Math.round(s.R / s.h), nz = Math.round(s.H / s.h), h = s.h;
  const N = nr * nz, idx = (i: number, k: number) => k * nr + i;
  const type = new Array<AxCell>(N), kap = new Float64Array(N);
  for (let k = 0; k < nz; k++) for (let i = 0; i < nr; i++) {
    const r = (i + 0.5) * h, z = (k + 0.5) * h, n = idx(i, k);
    type[n] = s.cell(r, z);
    kap[n] = type[n] === "salt" ? s.kappa * (s.kappaFactor ? s.kappaFactor(r, z) : 1) : 0;
  }
  // unknowns: salt cells
  const map = new Int32Array(N).fill(-1); let m = 0;
  for (let n = 0; n < N; n++) if (type[n] === "salt") map[n] = m++;
  // assemble as neighbour lists (5-point)
  const diag = new Float64Array(m), b = new Float64Array(m);
  const nb: number[][] = Array.from({ length: m }, () => []), cf: number[][] = Array.from({ length: m }, () => []);
  // conductance between salt cell n and neighbour q across a face of area A
  const faceG = (n: number, q: number, A: number) => {
    if (type[q] === "salt") return (A / h) * (2 * kap[n] * kap[q]) / (kap[n] + kap[q] || 1);
    if (type[q] === "anode" || type[q] === "cathode") return (A / (h / 2)) * kap[n];
    return 0;
  };
  for (let k = 0; k < nz; k++) for (let i = 0; i < nr; i++) {
    const n = idx(i, k), u = map[n]; if (u < 0) continue;
    const r = (i + 0.5) * h;
    const nbrs: [number, number][] = [];
    if (i > 0) nbrs.push([idx(i - 1, k), 2 * Math.PI * (r - h / 2) * h]);
    if (i < nr - 1) nbrs.push([idx(i + 1, k), 2 * Math.PI * (r + h / 2) * h]);
    if (k > 0) nbrs.push([idx(i, k - 1), 2 * Math.PI * r * h]);
    if (k < nz - 1) nbrs.push([idx(i, k + 1), 2 * Math.PI * r * h]);
    for (const [q, A] of nbrs) {
      const g = faceG(n, q, A); if (g === 0) continue;
      diag[u] += g;
      if (type[q] === "salt") { nb[u].push(map[q]); cf[u].push(g); }
      else if (type[q] === "anode") b[u] += g * 1;
    }
  }
  const Ax = (x: Float64Array, y: Float64Array) => { for (let u = 0; u < m; u++) { let s2 = diag[u] * x[u]; const a = nb[u], c = cf[u]; for (let t = 0; t < a.length; t++) s2 -= c[t] * x[a[t]]; y[u] = s2; } };
  const x = new Float64Array(m).fill(0.5), rr = new Float64Array(m), z = new Float64Array(m), p = new Float64Array(m), q = new Float64Array(m);
  Ax(x, q); for (let u = 0; u < m; u++) { rr[u] = b[u] - q[u]; z[u] = diag[u] > 0 ? rr[u] / diag[u] : 0; p[u] = z[u]; }
  let rz = 0, bn = 0; for (let u = 0; u < m; u++) { rz += rr[u] * z[u]; bn += b[u] * b[u]; }
  bn = Math.sqrt(bn) || 1;
  let it = 0, res = Infinity;
  for (; it < maxIter; it++) {
    Ax(p, q); let pq = 0; for (let u = 0; u < m; u++) pq += p[u] * q[u];
    const a = rz / pq; let rn = 0;
    for (let u = 0; u < m; u++) { x[u] += a * p[u]; rr[u] -= a * q[u]; rn += rr[u] * rr[u]; }
    res = Math.sqrt(rn) / bn; if (res < tol) break;
    let rz2 = 0; for (let u = 0; u < m; u++) { z[u] = diag[u] > 0 ? rr[u] / diag[u] : 0; rz2 += rr[u] * z[u]; }
    const be = rz2 / rz; rz = rz2; for (let u = 0; u < m; u++) p[u] = z[u] + be * p[u];
  }
  const phi = new Float64Array(N);
  for (let n = 0; n < N; n++) phi[n] = type[n] === "salt" ? x[map[n]] : type[n] === "anode" ? 1 : type[n] === "cathode" ? 0 : NaN;
  // current leaving the anode = sum over salt cells adjacent to anode cells
  let I = 0; const anodeFlux: AxisymResult["anodeFlux"] = [];
  for (let k = 0; k < nz; k++) for (let i = 0; i < nr; i++) {
    const n = idx(i, k); if (type[n] !== "salt") continue;
    const r = (i + 0.5) * h;
    const nbrs: [number, number][] = [];
    if (i > 0) nbrs.push([idx(i - 1, k), 2 * Math.PI * (r - h / 2) * h]);
    if (i < nr - 1) nbrs.push([idx(i + 1, k), 2 * Math.PI * (r + h / 2) * h]);
    if (k > 0) nbrs.push([idx(i, k - 1), 2 * Math.PI * r * h]);
    if (k < nz - 1) nbrs.push([idx(i, k + 1), 2 * Math.PI * r * h]);
    for (const [q2, A] of nbrs) if (type[q2] === "anode") { const di = (A / (h / 2)) * kap[n] * (1 - phi[n]); I += di; anodeFlux.push({ r, z: (k + 0.5) * h, j: di / A }); }
  }
  return { G: I, nr, nz, phi, iterations: it, residual: res, anodeFlux };
}
