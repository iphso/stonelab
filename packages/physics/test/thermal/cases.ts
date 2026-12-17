// Verification cases for the thermal core: closed-form slab solutions and an
// independent finite-volume solve. Each returns the max error so the vitest suite and
// device validation scripts (importing @stonelab/physics/test/thermal/cases) share one definition.

import { constantConductivity, conductivity, INCONEL718, TUNGSTEN, type Conductivity } from "../../src/thermal/materials.js";
import { allocSlab, layerTemperature, sampleSlab, solveSlab, type SlabLayer, type SlabSolution } from "../../src/thermal/slab.js";

const rel = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);

/** Profile of the slab at its sample points vs an analytic T(x). Returns max relative error. */
function profileError(layers: SlabLayer[], s: SlabSolution, exact: (x: number) => number, n = 41): number {
  const p = sampleSlab(layers, s, n);
  let e = 0;
  for (let i = 0; i < p.x.length; i++) e = Math.max(e, rel(p.T[i], exact(p.x[i])));
  return e;
}

/** 1. One layer, constant k, uniform q''', plasma-side flux qs, convective far face. */
export function caseUniformSingle(): number {
  const k = 17, L = 0.013, qv = 2.3e7, qs = 4.1e5, h = 5200, Tf = 812.5;
  const layers: SlabLayer[] = [{ thickness: L, material: constantConductivity(k), generation: qv * L, decayLength: Infinity }];
  const s = solveSlab(layers, { kind: "flux", q: qs }, { kind: "convective", h, T: Tf });
  const Tw = Tf + (qs + qv * L) / h;
  return profileError(layers, s, (x) => Tw + (qs * (L - x)) / k + (qv * (L * L - x * x)) / (2 * k));
}

/** 2. Three layers, constant k each, uniform q''' each, contact resistance between 1-2,
 * temperature at x=0 and convective far face (unknown face flux: exercises the secant). */
export function caseUniformMulti(): number {
  const ks = [120, 18, 60], Ls = [0.01, 0.012, 0.02], qv = [3e7, 1.5e7, 5e6], hc = 2e4, h = 800, Tf = 850, T0 = 1100;
  const layers: SlabLayer[] = ks.map((k, i) => ({ thickness: Ls[i], material: constantConductivity(k), generation: qv[i] * Ls[i], decayLength: Infinity }));
  layers[0].contactToNext = hc;
  const s = solveSlab(layers, { kind: "temperature", T: T0 }, { kind: "convective", h, T: Tf });
  // exact: linear in q0. T at far face as function of q0, then close with the film.
  const far = (q0: number) => {
    let T = T0, q = q0;
    for (let i = 0; i < 3; i++) { if (i === 1) T -= q / hc; T -= (q * Ls[i] + (qv[i] * Ls[i] * Ls[i]) / 2) / ks[i]; q += qv[i] * Ls[i]; }
    return { T, q };
  };
  const a = far(0), b = far(1e5); // T_L = a.T + slope q0, q_L = a.q + q0 (wide step: no cancellation)
  const slope = (b.T - a.T) / 1e5;
  const q0 = (h * (a.T - Tf) - a.q) / (1 - h * slope);
  const exact = (x: number) => {
    let T = T0, q = q0, off = 0;
    for (let i = 0; i < 3; i++) {
      if (i === 1) T -= q / hc;
      if (x <= off + Ls[i] + 1e-15) { const xi = x - off; return T - (q * xi + (qv[i] * xi * xi) / 2) / ks[i]; }
      T -= (q * Ls[i] + (qv[i] * Ls[i] * Ls[i]) / 2) / ks[i]; q += qv[i] * Ls[i]; off += Ls[i];
    }
    return T;
  };
  // the contact jump makes the sample at x=L1 two-valued; compare inside layers only
  let e = 0;
  for (let i = 0; i < 3; i++) {
    const off = Ls.slice(0, i).reduce((p, c) => p + c, 0);
    for (let j = 1; j < 40; j++) {
      const xi = (Ls[i] * j) / 40;
      e = Math.max(e, rel(layerTemperature(layers[i], s.tStart[i], s.qStart[i], xi), exact(off + xi)));
    }
  }
  return e;
}

/** 3. Constant k, exponential q''' = G/(lam(1-e^{-L/lam})) e^{-x/lam}. */
export function caseExponential(): number {
  const k = 21, L = 0.03, lam = 0.012, G = 3.2e5, qs = 2e5, h = 4500, Tf = 900;
  const layers: SlabLayer[] = [{ thickness: L, material: constantConductivity(k), generation: G, decayLength: lam }];
  const s = solveSlab(layers, { kind: "flux", q: qs }, { kind: "convective", h, T: Tf });
  const Tw = Tf + (qs + G) / h, E = 1 - Math.exp(-L / lam);
  const I = (x: number) => qs * x + (G * (x - lam * (1 - Math.exp(-x / lam)))) / E;
  return profileError(layers, s, (x) => Tw + (I(L) - I(x)) / k);
}

/** 4. Linear k = k0 + k1 T (exact Kirchhoff: quadratic), uniform q'''. */
export function caseLinearK(): number {
  const k0 = 11.2133 - 0.0139237 * 273.15, k1 = 0.0139237; // Inconel 718 fit in K
  const mat: Conductivity = { name: "lin", coeffs: [k0, k1], offsetK: 0, validK: [0, 2000], source: "test" };
  const L = 0.01, qv = 3e7, qs = 6e5, h = 4000, Tf = 830;
  const layers: SlabLayer[] = [{ thickness: L, material: mat, generation: qv * L, decayLength: Infinity }];
  const s = solveSlab(layers, { kind: "flux", q: qs }, { kind: "convective", h, T: Tf });
  const Tw = Tf + (qs + qv * L) / h;
  const theta = (T: number) => k0 * T + 0.5 * k1 * T * T;
  return profileError(layers, s, (x) => {
    const th = theta(Tw) + qs * (L - x) + (qv * (L * L - x * x)) / 2;
    return (-k0 + Math.sqrt(k0 * k0 + 2 * k1 * th)) / k1;
  });
}

/** 5. Two convective faces (the outer-stack configuration), constant k, uniform q'''. */
export function caseTwoFilms(): number {
  const k = 15, L = 0.03, qv = 1e7, hl = 4800, Tl = 815, hr = 500, Tr = 850;
  const G = qv * L;
  const layers: SlabLayer[] = [{ thickness: L, material: constantConductivity(k), generation: G, decayLength: Infinity }];
  const s = solveSlab(layers, { kind: "convective", h: hl, T: Tl }, { kind: "convective", h: hr, T: Tr });
  const q0 = (hr * (Tl - (G * L) / (2 * k) - Tr) - G) / (1 + hr * (1 / hl + L / k));
  const T0 = Tl - q0 / hl;
  return profileError(layers, s, (x) => T0 - (q0 * x + (qv * x * x) / 2) / k);
}

/** 6. W (cubic k) over Inconel 718 (linear k), exponential q''', against an independent
 * cell-centred finite-volume solve (Picard on k). Returns max |dT| (K) per resolution. */
export function caseFiniteVolume(cellsPerLayer: number[]): { cells: number; maxAbsK: number }[] {
  const mats = [TUNGSTEN, INCONEL718], Ls = [0.01, 0.01], G = [2.6e5, 1.4e5], lam = 0.05;
  const qs = 2e5, h = 4500, Tf = 830;
  const layers: SlabLayer[] = mats.map((m, i) => ({ thickness: Ls[i], material: m, generation: G[i], decayLength: lam }));
  const s = solveSlab(layers, { kind: "flux", q: qs }, { kind: "convective", h, T: Tf }, allocSlab(2));
  return cellsPerLayer.map((n) => {
    const N = 2 * n, dx = [Ls[0] / n, Ls[1] / n];
    const xc = new Float64Array(N), src = new Float64Array(N), lay = new Int8Array(N);
    for (let i = 0; i < N; i++) {
      const l = i < n ? 0 : 1, j = i - l * n, x0 = l === 0 ? 0 : Ls[0];
      const xm = (j + 0.5) * dx[l];
      xc[i] = x0 + xm; lay[i] = l;
      // independent source: midpoint q''' times dx
      src[i] = (G[l] / (lam * (1 - Math.exp(-Ls[l] / lam)))) * Math.exp(-xm / lam) * dx[l];
    }
    const T = new Float64Array(N).fill(1000);
    const a = new Float64Array(N), b = new Float64Array(N), c = new Float64Array(N), r = new Float64Array(N);
    for (let it = 0; it < 200; it++) {
      for (let i = 0; i < N; i++) { a[i] = 0; b[i] = 0; c[i] = 0; r[i] = src[i]; }
      r[0] += qs;
      for (let i = 0; i < N - 1; i++) {
        const li = lay[i], lj = lay[i + 1];
        const Tface = 0.5 * (T[i] + T[i + 1]);
        const R = (0.5 * dx[li]) / conductivity(mats[li], li === lj ? Tface : T[i]) + (0.5 * dx[lj]) / conductivity(mats[lj], li === lj ? Tface : T[i + 1]);
        const g = 1 / R;
        b[i] += g; c[i] -= g; b[i + 1] += g; a[i + 1] -= g;
      }
      const gw = 1 / ((0.5 * dx[1]) / conductivity(mats[1], T[N - 1]) + 1 / h);
      b[N - 1] += gw; r[N - 1] += gw * Tf;
      // Thomas
      const cp = new Float64Array(N), dp = new Float64Array(N);
      cp[0] = c[0] / b[0]; dp[0] = r[0] / b[0];
      for (let i = 1; i < N; i++) { const m = b[i] - a[i] * cp[i - 1]; cp[i] = c[i] / m; dp[i] = (r[i] - a[i] * dp[i - 1]) / m; }
      let delta = 0;
      for (let i = N - 1; i >= 0; i--) { const v = dp[i] - (i < N - 1 ? cp[i] * T[i + 1] : 0); delta = Math.max(delta, Math.abs(v - T[i])); T[i] = v; }
      if (delta < 1e-11) break;
    }
    let e = 0;
    for (let i = 0; i < N; i++) {
      const l = lay[i], xi = xc[i] - (l === 0 ? 0 : Ls[0]);
      e = Math.max(e, Math.abs(T[i] - layerTemperature(layers[l], s.tStart[l], s.qStart[l], xi)));
    }
    return { cells: N, maxAbsK: e };
  });
}

/** 7. Interior peak: the zero-flux point equals a brute-force max over 20001 samples. */
export function caseInteriorPeak(): number {
  const layers: SlabLayer[] = [
    { thickness: 0.01, material: TUNGSTEN, generation: 2e5, decayLength: 0.05 },
    { thickness: 0.03, material: INCONEL718, generation: 4e5, decayLength: 0.05 },
  ];
  const s = solveSlab(layers, { kind: "convective", h: 5000, T: 820 }, { kind: "convective", h: 500, T: 850 });
  let brute = -Infinity;
  for (let i = 0; i < 2; i++) for (let j = 0; j <= 20000; j++) brute = Math.max(brute, layerTemperature(layers[i], s.tStart[i], s.qStart[i], (layers[i].thickness * j) / 20000));
  const tMax = Math.max(s.tMax[0], s.tMax[1]);
  return tMax - brute; // >= 0 and tiny
}

// ---------------------------------------------------------------- 2-D axisymmetric

import { bandGeometry as bandGeom, boundary, offsetBand, solveAxisym } from "../../src/thermal/axisym.js";

/** 8. Manufactured 2-D axisymmetric solution on a curvilinear periodic band (a circular
 * shell around R0 = 3 m, r = 0.5..0.6 m) with Inconel's linear k(T). The Kirchhoff
 * potential Theta(T) = k0 T + k1 T^2/2 is chosen as
 *   Theta = Theta(900) + A1 (R^2 - 2 Z^2) + A2 R^2 Z + A3 Z^2,
 * so div(k grad T) = lap(Theta) = 4 A2 Z + 2 A3 (axisymmetric Laplacian) and the source
 * is its negative. Inner face: film (h = 3000) with Tinf from the exact flux; outer face:
 * the exact flux. Returns max |T - T_exact| at cell centroids, K. */
export function caseAxisymMMS(ni: number, nj: number): { maxAbsK: number; picard: number; energyResidual: number } {
  const k0 = INCONEL718.coeffs[0] - INCONEL718.coeffs[1] * INCONEL718.offsetK, k1 = INCONEL718.coeffs[1];
  const th = (T: number) => k0 * T + 0.5 * k1 * T * T;
  const inv = (v: number) => (-k0 + Math.sqrt(k0 * k0 + 2 * k1 * v)) / k1;
  const A1 = 500, A2 = 300, A3 = -1e4, R0 = 3, r0 = 0.5, w = 0.1, h = 3000;
  const theta = (R: number, Z: number) => th(900) + A1 * (R * R - 2 * Z * Z - R0 * R0) + A2 * R * R * Z + A3 * Z * Z;
  const grad = (R: number, Z: number) => [2 * A1 * R + 2 * A2 * R * Z, -4 * A1 * Z + A2 * R * R + 2 * A3 * Z];
  const src = (_R: number, Z: number) => -(4 * A2 * Z + 2 * A3);
  const curve = { R: new Float64Array(nj), Z: new Float64Array(nj), nR: new Float64Array(nj), nZ: new Float64Array(nj) };
  for (let j = 0; j < nj; j++) {
    const t = (2 * Math.PI * j) / nj;
    curve.nR[j] = Math.cos(t); curve.nZ[j] = Math.sin(t);
    curve.R[j] = R0 + r0 * curve.nR[j]; curve.Z[j] = r0 * curve.nZ[j];
  }
  const depths = new Float64Array(ni + 1).map((_, i) => (w * i) / ni);
  const band = offsetBand(curve, depths, true, [INCONEL718], new Uint8Array(ni));
  const N = band.R.length / (ni + 1);
  const sourceW = new Float64Array(ni * nj);
  const inner = boundary(nj), outer = boundary(nj);
  // geometry for sources and face data
  const sol0 = { band, sourceW, inner, outer };
  const geomMod = bandGeom(band);
  for (let c = 0; c < ni * nj; c++) sourceW[c] = src(geomMod.Rc[c], geomMod.Zc[c]) * geomMod.vol[c];
  for (let j = 0; j < nj; j++) {
    for (const [i, bd, sign] of [[0, inner, -1], [ni, outer, 1]] as const) {
      const p = i * N + j, q = i * N + ((j + 1) % nj);
      const Rm = 0.5 * (band.R[p] + band.R[q]), Zm = 0.5 * (band.Z[p] + band.Z[q]);
      // outward normal of the body at this face (radial from the shell centre, sign for inner/outer)
      const nr = (Rm - R0) / Math.hypot(Rm - R0, Zm), nz = Zm / Math.hypot(Rm - R0, Zm);
      const [gR, gZ] = grad(Rm, Zm);
      const fluxIn = (gR * nr + gZ * nz) * sign; // heat into the body = grad(Theta).n_out
      if (i === 0) { bd.h[j] = h; bd.Tinf[j] = inv(theta(Rm, Zm)) + fluxIn / h; }
      else bd.q[j] = fluxIn;
    }
  }
  const s = solveAxisym({ ...sol0, geom: geomMod }, { tol: 1e-9 });
  let e = 0;
  for (let c = 0; c < ni * nj; c++) e = Math.max(e, Math.abs(s.T[c] - inv(theta(geomMod.Rc[c], geomMod.Zc[c]))));
  return { maxAbsK: e, picard: s.picard, energyResidual: s.energyResidual };
}
