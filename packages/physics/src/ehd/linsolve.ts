/** Repeated sparse solves on one grid layout (sparse.ts has the context):
 * multifrontal LU first, Gilbert-Peierls when a front has no pivot, and for a
 * sequence of nearby matrices (Newton steps, coupling iterations) the last
 * factorization reused as a preconditioner for f64 GMRES -- the answer is the
 * same to the GMRES tolerance, and a refactorization happens only when the
 * preconditioner has drifted too far to converge quickly. */

import { FrontalLU, FrontalPivotError } from "./frontal";
import { type CSC, matVec, nestedDissection, SparseLU } from "./sparse";

export interface Layout {
  cellI: Int32Array;     // per unknown; < 0 = border unknown
  cellJ: Int32Array;
  ni: number;
  nj: number;
  periodicJ: boolean;
}

interface Factorization { solve(b: Float64Array, out?: Float64Array): Float64Array }

export interface SolveStats { factorizations: number; reuses: number; gmresIters: number; fallbacks: number; analyses: number }

const SYMBOLIC_KEPT = 8;

/** FrontalPool (always the workers) or LazyFrontalPool (workers where they pay). */
export interface FactorPool { factor(lu: FrontalLU, A: CSC, pivTol?: number): Promise<void> }
let pool: FactorPool | null = null;
/** Systems at least this large factor on the pool (smaller ones are quicker in place). */
export const POOL_MIN_N = 8000;
/** Install (or with null remove) the worker pool factorAsync / solveAsync use. */
export function setFrontalPool(p: FactorPool | null): void { pool = p; }

export class GridSolver {
  readonly layout: Layout;
  private fac: Factorization | null = null;
  // symbolic analyses by pattern, most recent last: the corona's active set
  // moves among a few patterns, and an analysis costs ~2 numeric factorizations
  private symbolic = new Map<string, FrontalLU>();
  readonly stats: SolveStats = { factorizations: 0, reuses: 0, gmresIters: 0, fallbacks: 0, analyses: 0 };

  constructor(layout: Layout) { this.layout = layout; }

  private analysis(A: CSC): FrontalLU {
    const key = `${A.n}:${A.colPtr[A.n]}:${hashPattern(A)}`, L = this.layout;
    let lu = this.symbolic.get(key);
    if (lu) this.symbolic.delete(key);
    else {
      lu = new FrontalLU(A, L.cellI, L.cellJ, L.ni, L.nj, L.periodicJ);
      this.stats.analyses++;
      if (this.symbolic.size >= SYMBOLIC_KEPT) {
        const old = this.symbolic.keys().next().value!;
        const dropped = this.symbolic.get(old)!;
        this.symbolic.delete(old);
        if (dropped !== this.fac) dropped.dispose();     // resident engine memory back (the current factorization stays usable)
      }
    }
    this.symbolic.set(key, lu);
    return lu;
  }

  private fallback(A: CSC): void {
    const L = this.layout;
    this.fac = SparseLU.factor(A, nestedDissection(L.cellI, L.cellJ, L.ni, L.nj, L.periodicJ));
    this.stats.fallbacks++;
  }

  /** Factor A now (and keep it for reuse). */
  factor(A: CSC): void {
    try {
      this.fac = this.analysis(A).factor(A);
    } catch (e) {
      if (!(e instanceof FrontalPivotError)) throw e;
      this.fallback(A);
    }
    this.stats.factorizations++;
  }

  /** factor(), on the worker pool when one is installed and A is large: same factors, bitwise. */
  async factorAsync(A: CSC): Promise<void> {
    if (!pool || A.n < POOL_MIN_N) { this.factor(A); return; }
    try {
      const lu = this.analysis(A);
      await pool.factor(lu, A);
      this.fac = lu;
    } catch (e) {
      if (!(e instanceof FrontalPivotError)) throw e;
      this.fallback(A);
    }
    this.stats.factorizations++;
  }

  /** solve() with factorAsync. */
  async solveAsync(A: CSC, b: Float64Array, reuse = false, tol = 1e-12, maxIter = 12): Promise<Float64Array> {
    if (reuse && this.fac) {
      const x = gmres(A, b, this.fac, tol, maxIter);
      if (x) { this.stats.reuses++; this.stats.gmresIters += x.iters; return x.x; }
    }
    await this.factorAsync(A);
    return this.fac!.solve(b);
  }

  /** x = A \ b. reuse: try the kept factorization as a GMRES preconditioner first. */
  solve(A: CSC, b: Float64Array, reuse = false, tol = 1e-12, maxIter = 12): Float64Array {
    if (reuse && this.fac) {
      const x = gmres(A, b, this.fac, tol, maxIter);
      if (x) { this.stats.reuses++; this.stats.gmresIters += x.iters; return x.x; }
    }
    this.factor(A);
    return this.fac!.solve(b);
  }
}

function hashPattern(A: CSC): number {
  let h = 2166136261;
  const step = Math.max(1, Math.floor(A.rowIdx.length / 4096));
  for (let p = 0; p < A.rowIdx.length; p += step) h = Math.imul(h ^ A.rowIdx[p], 16777619);
  for (let j = 0; j <= A.n; j += Math.max(1, Math.floor(A.n / 1024))) h = Math.imul(h ^ A.colPtr[j], 16777619);
  return h >>> 0;
}

/** Right-preconditioned restarted-free GMRES (one cycle of up to maxIter
 * vectors), modified Gram-Schmidt, relative residual tol on ||b - A x||.
 * Returns null if it did not converge (the caller refactors). */
export function gmres(A: CSC, b: Float64Array, M: Factorization, tol: number, maxIter: number):
  { x: Float64Array; iters: number } | null {
  const n = A.n;
  const bnorm = norm(b);
  const x = new Float64Array(n);
  if (bnorm === 0) return { x, iters: 0 };
  const V: Float64Array[] = [Float64Array.from(b)];
  scale(V[0], 1 / bnorm);
  const H = new Float64Array((maxIter + 1) * maxIter);
  const cs = new Float64Array(maxIter), sn = new Float64Array(maxIter), g = new Float64Array(maxIter + 1);
  g[0] = bnorm;
  const Z: Float64Array[] = [];
  let k = 0, conv = false;
  const w = new Float64Array(n);
  for (; k < maxIter; k++) {
    const z = M.solve(V[k]);
    Z.push(z);
    matVec(A, z, w);
    for (let i = 0; i <= k; i++) {
      const h = dot(w, V[i]);
      H[i * maxIter + k] = h;
      axpy(-h, V[i], w);
    }
    const hk1 = norm(w);
    H[(k + 1) * maxIter + k] = hk1;
    for (let i = 0; i < k; i++) {
      const a = H[i * maxIter + k], c = H[(i + 1) * maxIter + k];
      H[i * maxIter + k] = cs[i] * a + sn[i] * c;
      H[(i + 1) * maxIter + k] = -sn[i] * a + cs[i] * c;
    }
    const a = H[k * maxIter + k], c = H[(k + 1) * maxIter + k], r = Math.hypot(a, c);
    cs[k] = a / r; sn[k] = c / r;
    H[k * maxIter + k] = r; H[(k + 1) * maxIter + k] = 0;
    g[k + 1] = -sn[k] * g[k]; g[k] = cs[k] * g[k];
    if (Math.abs(g[k + 1]) <= tol * bnorm) { k++; conv = true; break; }
    if (hk1 === 0) { k++; conv = true; break; }
    const v = Float64Array.from(w); scale(v, 1 / hk1); V.push(v);
  }
  if (!conv) return null;
  // back substitution for y, x = Z y
  const y = new Float64Array(k);
  for (let i = k - 1; i >= 0; i--) {
    let s = g[i];
    for (let j = i + 1; j < k; j++) s -= H[i * maxIter + j] * y[j];
    y[i] = s / H[i * maxIter + i];
  }
  for (let i = 0; i < k; i++) axpy(y[i], Z[i], x);
  // true residual check (the recurrence can drift on badly scaled systems)
  const res = matVec(A, x);
  for (let i = 0; i < n; i++) res[i] = b[i] - res[i];
  if (norm(res) > 10 * tol * bnorm) return null;
  return { x, iters: k };
}

function dot(a: Float64Array, b: Float64Array): number { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function norm(a: Float64Array): number { return Math.sqrt(dot(a, a)); }
function scale(a: Float64Array, f: number): void { for (let i = 0; i < a.length; i++) a[i] *= f; }
function axpy(f: number, x: Float64Array, y: Float64Array): void { for (let i = 0; i < y.length; i++) y[i] += f * x[i]; }
