// Graded 1-D node distributions for MHD boundary layers (Hartmann layers ~ 1/Ha, side
// layers ~ Ha^-1/2). tanh stretching (Vinokur 1983 one-sided form), with the stretching
// parameter solved so the first cell at a wall is a given fraction of the layer thickness.

/** Solve 2 beta / sinh(2 beta) = t (0 < t < 1) for beta (bisection; the function is monotone). */
function solveBeta(t: number): number {
  if (t >= 1) return 0;
  let lo = 1e-9, hi = 50;
  for (let it = 0; it < 200; it++) {
    const mid = 0.5 * (lo + hi);
    const g = 2 * mid / Math.sinh(2 * mid);
    if (g > t) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** n + 1 nodes on [0, L] clustered toward x = L, with first spacing at L about h0
 * (uniform if h0 >= L/n). x = L tanh(beta s)/tanh(beta), s in [0, 1]. */
export function clusterAtEnd(L: number, n: number, h0: number): Float64Array {
  const x = new Float64Array(n + 1);
  // first spacing ~ (L/n) * 2 beta / sinh(2 beta)
  const beta = solveBeta(h0 * n / L);
  for (let i = 0; i <= n; i++) {
    const s = i / n;
    x[i] = beta < 1e-6 ? L * s : L * Math.tanh(beta * s) / Math.tanh(beta);
  }
  x[n] = L;
  return x;
}

/** n + 1 nodes on [-L, L] clustered toward both ends (n even). */
export function clusterBothEnds(L: number, n: number, h0: number): Float64Array {
  const half = clusterAtEnd(L, n / 2, h0);
  const x = new Float64Array(n + 1);
  for (let i = 0; i <= n / 2; i++) { x[n / 2 + i] = half[i]!; x[n / 2 - i] = -half[i]!; }
  return x;
}
