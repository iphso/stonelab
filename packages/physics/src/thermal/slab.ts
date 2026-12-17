// Steady 1-D conduction through a stack of planar layers with temperature-dependent
// conductivity, volumetric generation, and optional contact resistance between layers.
//
// Each layer generates G W/m^2 in total, with q'''(xi) proportional to exp(-xi/lambda)
// from the layer's own x=0 face (lambda = Infinity: uniform). The heat flux q(x) (+x
// direction) then follows in closed form, and with the Kirchhoff transform
// Theta(T) = integral k dT,
//     Theta(T(xi)) = Theta(T(0)) - q(0) xi - integral_0^xi g(s) ds,
// with g the heat generated between 0 and s. Temperatures come from one Newton
// inversion of Theta per evaluation point: no mesh, no truncation error. Boundary
// conditions that need an unknown face flux are closed by a secant iteration on that
// flux (the residual is monotone and nearly linear, so it converges in 3-6 steps).
//
// Generic: nothing here knows about fusion. Units SI, temperatures in K.

import { conductivity, invertKirchhoff, kirchhoff, type Conductivity } from "./materials.js";

export interface SlabLayer {
  thickness: number; // m
  material: Conductivity;
  /** Total heat generated in the layer per unit face area, W/m^2. */
  generation: number;
  /** e-folding depth of q''' from the layer's x=0 face, m. Infinity = uniform. */
  decayLength: number;
  /** Contact conductance to the next layer, W/m^2/K. Infinity (default) = perfect. */
  contactToNext?: number;
}

/** A layer of zero (or negative) thickness is absent: no conduction drop and no contact
 * resistance (the interface does not exist). Any generation it still carries is
 * deposited as a surface source at its position, which is the thin-layer limit, so
 * results stay continuous as a layer's thickness goes to zero. */
export const isAbsent = (l: SlabLayer): boolean => !(l.thickness > 0);
const contactAfter = (l: SlabLayer): number => (isAbsent(l) ? Infinity : l.contactToNext ?? Infinity);

/** A face condition. Fluxes are along +x (from the x=0 face toward the far face).
 * flux: the +x heat flux through that face is given (left: heat entering; right:
 * heat leaving). temperature: the face temperature is given. convective: a fluid at
 * TK with film coefficient h wets that face. */
export type FaceBC =
  | { kind: "flux"; q: number }
  | { kind: "temperature"; T: number }
  | { kind: "convective"; h: number; T: number };

export interface SlabSolution {
  /** Per layer: temperature and +x flux at its x=0 and far faces. */
  tStart: Float64Array;
  tEnd: Float64Array;
  qStart: Float64Array;
  qEnd: Float64Array;
  /** Per layer: maximum temperature inside the layer and its depth within the layer. */
  tMax: Float64Array;
  xMax: Float64Array;
  /** Secant iterations used (0 when the BCs gave the face flux directly). */
  iterations: number;
}

export function allocSlab(n: number): SlabSolution {
  return {
    tStart: new Float64Array(n), tEnd: new Float64Array(n),
    qStart: new Float64Array(n), qEnd: new Float64Array(n),
    tMax: new Float64Array(n), xMax: new Float64Array(n), iterations: 0,
  };
}

// phi1(u) = (1 - e^-u)/u, phi2(u) = (u - 1 + e^-u)/u^2, with series near 0 (error < u^4/120).
function phi1(u: number): number {
  return u < 1e-3 ? 1 - u / 2 + (u * u) / 6 - (u * u * u) / 24 : -Math.expm1(-u) / u;
}
function phi2(u: number): number {
  return u < 1e-3 ? 0.5 - u / 6 + (u * u) / 24 - (u * u * u) / 120 : (u + Math.expm1(-u)) / (u * u);
}

/** Heat generated between the layer's x=0 face and depth xi, W/m^2. */
export function cumulativeGeneration(l: SlabLayer, xi: number): number {
  if (isAbsent(l)) return xi >= 0 ? l.generation : 0;
  const lam = l.decayLength;
  return (l.generation * xi * phi1(xi / lam)) / (l.thickness * phi1(l.thickness / lam));
}

/** integral_0^xi cumulativeGeneration(s) ds, W/m. */
export function generationMoment(l: SlabLayer, xi: number): number {
  if (isAbsent(l)) return 0;
  const lam = l.decayLength;
  return (l.generation * xi * xi * phi2(xi / lam)) / (l.thickness * phi1(l.thickness / lam));
}

/** Local q''' at depth xi, W/m^3. */
export function volumetricGeneration(l: SlabLayer, xi: number): number {
  if (isAbsent(l)) return 0;
  const lam = l.decayLength;
  const base = l.generation / (l.thickness * phi1(l.thickness / lam));
  return Number.isFinite(lam) ? base * Math.exp(-xi / lam) : base;
}

/** Depth inside the layer where q(xi) = qStart + g(xi) crosses zero, or -1. */
function zeroFluxDepth(l: SlabLayer, qStart: number): number {
  if (isAbsent(l)) return -1;
  if (!(qStart < 0) || !(qStart + l.generation > 0)) return -1;
  const r = -qStart / l.generation; // in (0, 1)
  const lam = l.decayLength;
  return Number.isFinite(lam) ? -lam * Math.log1p(r * Math.expm1(-l.thickness / lam)) : r * l.thickness;
}

/** T at depth xi given T and flux at the layer's x=0 face. */
export function layerTemperature(l: SlabLayer, tStart: number, qStart: number, xi: number): number {
  if (xi <= 0) return tStart;
  const drop = qStart * xi + generationMoment(l, xi);
  if (drop === 0) return tStart;
  const target = kirchhoff(l.material, tStart) - drop;
  return invertKirchhoff(l.material, target, tStart - drop / conductivity(l.material, tStart));
}

function finishLayer(l: SlabLayer, s: SlabSolution, i: number): void {
  let tMax = s.tStart[i], xMax = 0;
  if (s.tEnd[i] > tMax) { tMax = s.tEnd[i]; xMax = l.thickness; }
  const xz = zeroFluxDepth(l, s.qStart[i]);
  if (xz > 0) {
    const tz = layerTemperature(l, s.tStart[i], s.qStart[i], xz);
    if (tz > tMax) { tMax = tz; xMax = xz; }
  }
  s.tMax[i] = tMax; s.xMax[i] = xMax;
}

/** March from x=0 given its temperature and +x flux. Returns the far-face temperature. */
export function marchForward(layers: readonly SlabLayer[], t0: number, q0: number, s: SlabSolution): number {
  let T = t0, q = q0;
  for (let i = 0; i < layers.length; i++) {
    const l = layers[i];
    if (i > 0 && !isAbsent(l)) { const hc = contactAfter(layers[i - 1]); if (Number.isFinite(hc)) T -= q / hc; }
    s.tStart[i] = T; s.qStart[i] = q;
    if (!isAbsent(l)) T = layerTemperature(l, T, q, l.thickness);
    q += l.generation;
    s.tEnd[i] = T; s.qEnd[i] = q;
    finishLayer(l, s, i);
  }
  return T;
}

/** March back from the far face given its temperature and +x flux. Returns T(0). */
export function marchBackward(layers: readonly SlabLayer[], tL: number, qL: number, s: SlabSolution): number {
  let T = tL, q = qL;
  for (let i = layers.length - 1; i >= 0; i--) {
    const l = layers[i];
    if (i < layers.length - 1 && !isAbsent(layers[i + 1])) { const hc = contactAfter(l); if (Number.isFinite(hc)) T += q / hc; }
    const qs = q - l.generation;
    s.tEnd[i] = T; s.qEnd[i] = q; s.qStart[i] = qs;
    const rise = isAbsent(l) ? 0 : qs * l.thickness + generationMoment(l, l.thickness);
    const target = kirchhoff(l.material, T) + rise;
    T = rise === 0 ? T : invertKirchhoff(l.material, target, T + rise / conductivity(l.material, T));
    s.tStart[i] = T;
    q = qs;
    finishLayer(l, s, i);
  }
  return T;
}

export function totalGeneration(layers: readonly SlabLayer[]): number {
  let g = 0;
  for (const l of layers) g += l.generation;
  return g;
}

/** Solve the stack for any pair of face conditions (not both flux). */
export function solveSlab(layers: readonly SlabLayer[], left: FaceBC, right: FaceBC, s: SlabSolution = allocSlab(layers.length)): SlabSolution {
  const G = totalGeneration(layers);
  s.iterations = 0;
  if (left.kind === "flux" && right.kind === "flux") throw new Error("thermal: slab needs at least one temperature or convective face");
  // Face flux known up front: march backward from a known far-face temperature.
  if (left.kind === "flux" || right.kind === "flux") {
    const qL = left.kind === "flux" ? left.q + G : (right as { q: number }).q;
    if (right.kind !== "flux") {
      const tL = right.kind === "temperature" ? right.T : right.T + qL / right.h;
      marchBackward(layers, tL, qL, s);
      return s;
    }
    // right is flux, left is temperature/convective: q0 known, march forward
    const q0 = qL - G;
    const t0 = left.kind === "temperature" ? left.T : (left as { h: number; T: number }).T - q0 / (left as { h: number }).h;
    marchForward(layers, t0, q0, s);
    return s;
  }
  // Both faces fix a temperature or a film: secant on the left-face flux q0.
  const resid = (q0: number): number => {
    const t0 = left.kind === "temperature" ? left.T : left.T - q0 / left.h;
    const tL = marchForward(layers, t0, q0, s);
    const qL = q0 + G;
    return right.kind === "temperature" ? tL - right.T : qL - right.h * (tL - right.T);
  };
  // first guess: constant-k linear solution with k at the left face's temperature
  let kSum = 0;
  const tRef = left.T;
  for (const l of layers) if (!isAbsent(l)) kSum += l.thickness / conductivity(l.material, tRef) + (Number.isFinite(contactAfter(l)) ? 1 / contactAfter(l) : 0);
  const Rl = left.kind === "convective" ? 1 / left.h : 0;
  const Rr = right.kind === "convective" ? 1 / right.h : 0;
  let a = (left.T - right.T - G * (Rr + kSum / 2)) / (Rl + kSum + Rr);
  let b = a + Math.max(1, Math.abs(a) * 1e-3, Math.abs(G) * 1e-3);
  let fa = resid(a), fb = resid(b);
  const scale = Math.max(1, Math.abs(G), Math.abs(a));
  for (let it = 1; it <= 60; it++) {
    if (fb === fa) break;
    const c = b - (fb * (b - a)) / (fb - fa);
    a = b; fa = fb; b = c; fb = resid(b);
    s.iterations = it;
    if (Math.abs(b - a) <= 1e-12 * scale) return s; // s holds the march at b
  }
  if (Math.abs(fb) > 1e-6 * scale) throw new Error("thermal: slab secant did not converge");
  return s;
}

/** Sample T(x) through the stack for plotting: nPerLayer points per layer (>= 2). */
export function sampleSlab(layers: readonly SlabLayer[], s: SlabSolution, nPerLayer: number, x0 = 0): { x: Float64Array; T: Float64Array; layer: Int8Array } {
  const n = layers.length * nPerLayer;
  const x = new Float64Array(n), T = new Float64Array(n), layer = new Int8Array(n);
  let off = x0, k = 0;
  for (let i = 0; i < layers.length; i++) {
    const l = layers[i];
    for (let j = 0; j < nPerLayer; j++, k++) {
      const xi = isAbsent(l) ? 0 : (l.thickness * j) / (nPerLayer - 1);
      x[k] = off + xi;
      T[k] = j === nPerLayer - 1 ? s.tEnd[i] : isAbsent(l) ? s.tStart[i] : layerTemperature(l, s.tStart[i], s.qStart[i], xi);
      layer[k] = i;
    }
    off += Math.max(0, l.thickness);
  }
  return { x, T, layer };
}
