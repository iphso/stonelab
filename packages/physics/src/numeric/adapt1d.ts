/** Adaptive 1-D grids for finite-volume solvers: equidistribution of a monitor function (de Boor;
 * Huang & Russell, "Adaptive Moving Mesh Methods", 2011) and a conservative remap of cell averages
 * between grids. Rezoning a fixed number of cells toward fronts and boundary layers resolves
 * thin structures (radiation fronts, flame fronts, shocks) a uniform grid would need thousands
 * of cells for, and without the grid pinning an under-resolved front suffers from.
 *
 * Remap is conservative in a volume measure: with weights V(s) (cross-section area for a flux
 * tube, 1 for a plain line) the integral of V u over the domain is identical before and after,
 * for every variable, to round-off. */

export interface EquidistributeOptions {
  /** Passes of [1 2 1]/4 smoothing on the monitor (keeps neighbouring cell sizes comparable). */
  smoothing?: number;
  /** Fraction of the cells kept uniformly spread whatever the monitor says (0..1). */
  uniformFraction?: number;
  /** Target max ratio of neighbouring cell sizes, pursued with up to maxRatioPasses extra
   * smoothing passes (soft: a strongly peaked monitor keeps priority). */
  maxRatio?: number;
  maxRatioPasses?: number;
}

/** New faces (same count) for cell-centred monitor values w (> 0) on faces sf: each new cell holds
 * an equal share of the integral of w (w piecewise constant on the old cells). */
export function equidistribute(sf: Float64Array, w: ArrayLike<number>, o: EquidistributeOptions = {}): Float64Array {
  const n = sf.length - 1;
  let m = Float64Array.from(w);
  for (let k = 0; k < n; k++) if (!(m[k] > 0)) m[k] = 1e-300;
  const smooth = (a: Float64Array) => {
    const b = new Float64Array(n);
    for (let k = 0; k < n; k++) b[k] = 0.25 * a[Math.max(0, k - 1)] + 0.5 * a[k] + 0.25 * a[Math.min(n - 1, k + 1)];
    return b;
  };
  for (let p = 0; p < (o.smoothing ?? 4); p++) m = smooth(m);
  // Uniform floor: add a constant so that `uniformFraction` of the integral is spread evenly.
  const L = sf[n] - sf[0];
  let total = 0;
  for (let k = 0; k < n; k++) total += m[k] * (sf[k + 1] - sf[k]);
  const f = o.uniformFraction ?? 0.15;
  const floor = (f / (1 - f)) * (total / L);
  for (let k = 0; k < n; k++) m[k] += floor;
  const place = (mm: Float64Array) => {
    const cum = new Float64Array(n + 1);
    for (let k = 0; k < n; k++) cum[k + 1] = cum[k] + mm[k] * (sf[k + 1] - sf[k]);
    const out = new Float64Array(n + 1);
    out[0] = sf[0];
    out[n] = sf[n];
    let k = 0;
    for (let j = 1; j < n; j++) {
      const target = (cum[n] * j) / n;
      while (k < n - 1 && cum[k + 1] < target) k++;
      const frac = (target - cum[k]) / (cum[k + 1] - cum[k]);
      out[j] = sf[k] + frac * (sf[k + 1] - sf[k]);
    }
    return out;
  };
  let out = place(m);
  const maxRatio = o.maxRatio ?? 1.3;
  // Extra smoothing only while it is cheap: a thin front needs strong concentration, and smoothing
  // the monitor until any ratio holds would flatten it back toward uniform. Grading then comes
  // from the base smoothing passes; the ratio is a soft target.
  for (let pass = 0; pass < (o.maxRatioPasses ?? 30); pass++) {
    let worst = 1;
    for (let j = 0; j < n - 1; j++) {
      const a = out[j + 1] - out[j], b = out[j + 2] - out[j + 1];
      worst = Math.max(worst, a / b, b / a);
    }
    if (worst <= maxRatio) break;
    m = smooth(m);
    out = place(m);
  }
  return out;
}

/** Conservative remap of nv interleaved cell averages from faces `from` to faces `to` (same domain),
 * with piecewise-linear minmod-limited reconstruction. `vFrom` / `vTo` are the cell volume weights
 * (e.g. flux-tube area at cell centres); the remapped averages satisfy
 * sum_i vTo_i dsTo_i uTo_i = sum_i vFrom_i dsFrom_i uFrom_i for every variable. */
export function remapConservative(
  from: Float64Array,
  u: Float64Array,
  nv: number,
  vFrom: ArrayLike<number>,
  to: Float64Array,
  vTo: ArrayLike<number>,
): Float64Array {
  const n = from.length - 1, m = to.length - 1;
  const out = new Float64Array(m * nv);
  const c = new Float64Array(n);
  for (let i = 0; i < n; i++) c[i] = 0.5 * (from[i] + from[i + 1]);
  // Limited slopes of the volume-weighted density q = V u (so integrals of q are what we conserve).
  const q = new Float64Array(n * nv), slope = new Float64Array(n * nv);
  for (let i = 0; i < n; i++) for (let v = 0; v < nv; v++) q[i * nv + v] = vFrom[i] * u[i * nv + v];
  for (let i = 0; i < n; i++)
    for (let v = 0; v < nv; v++) {
      if (i === 0 || i === n - 1) continue;
      const l = (q[i * nv + v] - q[(i - 1) * nv + v]) / (c[i] - c[i - 1]);
      const r = (q[(i + 1) * nv + v] - q[i * nv + v]) / (c[i + 1] - c[i]);
      slope[i * nv + v] = l * r <= 0 ? 0 : Math.sign(l) * Math.min(Math.abs(l), Math.abs(r));
    }
  let i = 0;
  for (let j = 0; j < m; j++) {
    const a = to[j], b = to[j + 1];
    while (i < n - 1 && from[i + 1] <= a) i++;
    let k = i;
    const acc = new Float64Array(nv);
    while (k < n && from[k] < b) {
      const lo = Math.max(a, from[k]), hi = Math.min(b, from[k + 1]);
      if (hi > lo) {
        const len = hi - lo, mom = (hi * hi - lo * lo) / 2 - c[k] * len;
        for (let v = 0; v < nv; v++) acc[v] += q[k * nv + v] * len + slope[k * nv + v] * mom;
      }
      k++;
    }
    const vol = vTo[j] * (b - a);
    for (let v = 0; v < nv; v++) out[j * nv + v] = acc[v] / vol;
  }
  return out;
}
