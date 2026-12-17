/**
 * Anderson acceleration (type II, Walker & Ni 2011) for a fixed-point map x -> G(x): keeps the last m
 * differences of iterates and residuals f = G(x) - x and extrapolates along them,
 *   x+ = G(x_k) - dG gamma,   gamma = argmin |f_k - dF gamma|  (Tikhonov-regularised normal equations).
 * For a slowly converging, nearly linear map (a fixed-point spectral radius close to 1, e.g. strongly coupled
 * blocks solved one at a time) it behaves like GMRES on the linearisation.
 */
export class Anderson {
  private xs: Float64Array[] = [];
  private gs: Float64Array[] = [];
  constructor(readonly depth: number, readonly o: { regularisation?: number; maxStep?: number } = {}) {}

  reset(): void { this.xs = []; this.gs = []; }

  /** Given the current iterate x and its image g = G(x), return the next iterate. */
  step(x: Float64Array, g: Float64Array): Float64Array {
    this.xs.push(Float64Array.from(x)); this.gs.push(Float64Array.from(g));
    if (this.xs.length > this.depth + 1) { this.xs.shift(); this.gs.shift(); }
    const k = this.xs.length - 1, n = x.length;
    if (k === 0 || this.depth === 0) return Float64Array.from(g);
    const f = (j: number) => { const r = new Float64Array(n); for (let i = 0; i < n; i++) r[i] = this.gs[j][i] - this.xs[j][i]; return r; };
    const fs = this.xs.map((_, j) => f(j));
    const dF: Float64Array[] = [], dG: Float64Array[] = [];
    for (let j = 0; j < k; j++) {
      const a = new Float64Array(n), b = new Float64Array(n);
      for (let i = 0; i < n; i++) { a[i] = fs[j + 1][i] - fs[j][i]; b[i] = this.gs[j + 1][i] - this.gs[j][i]; }
      dF.push(a); dG.push(b);
    }
    // Normal equations (dF^T dF + lambda I) gamma = dF^T f_k.
    const A = Array.from({ length: k }, () => new Float64Array(k)), rhs = new Float64Array(k);
    let tr = 0;
    for (let p = 0; p < k; p++) {
      for (let q = 0; q <= p; q++) { let s = 0; for (let i = 0; i < n; i++) s += dF[p][i] * dF[q][i]; A[p][q] = A[q][p] = s; }
      tr += A[p][p];
      let s = 0; for (let i = 0; i < n; i++) s += dF[p][i] * fs[k][i]; rhs[p] = s;
    }
    const lam = (this.o.regularisation ?? 1e-10) * (tr / k || 1);
    for (let p = 0; p < k; p++) A[p][p] += lam;
    const gamma = solveSmall(A, rhs);
    if (!gamma) { this.reset(); return Float64Array.from(g); }
    const out = Float64Array.from(g);
    for (let j = 0; j < k; j++) for (let i = 0; i < n; i++) out[i] -= gamma[j] * dG[j][i];
    const cap = this.o.maxStep;
    if (cap !== undefined) {
      // Limit the extrapolation beyond the plain update: |out - g| <= cap componentwise.
      for (let i = 0; i < n; i++) out[i] = Math.min(g[i] + cap, Math.max(g[i] - cap, out[i]));
    }
    return out;
  }
}

/** Gaussian elimination with partial pivoting for a small dense system; null if singular. */
function solveSmall(A: Float64Array[], b: Float64Array): Float64Array | null {
  const n = b.length, M = A.map((r) => Float64Array.from(r)), x = Float64Array.from(b);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-300) return null;
    [M[c], M[p]] = [M[p], M[c]]; [x[c], x[p]] = [x[p], x[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let q = c; q < n; q++) M[r][q] -= f * M[c][q]; x[r] -= f * x[c]; }
  }
  for (let r = n - 1; r >= 0; r--) { let s = x[r]; for (let q = r + 1; q < n; q++) s -= M[r][q] * x[q]; x[r] = s / M[r][r]; }
  return x;
}
