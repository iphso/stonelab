/** Sparse direct solves in float64 for the EHD and spray solvers (the role
 * scipy's spsolve / splu plays in the Python reference, stonelab.ehd and
 * stonelab.spray_cfd).
 *
 * Every system those solvers build lives on a 2D tensor grid with a few
 * unknowns per cell, plus a handful of "border" unknowns (Kaptsov injection,
 * wall film): Poisson, upwind ion continuity, the corona Newton Jacobian, the
 * flow potential, SIMPLE's momentum and pressure-correction systems, the
 * coupled vapor / enthalpy / drop / film system. So the ordering is geometric
 * nested dissection on the grid (near-optimal fill on 2D grids, and a
 * periodic direction is cut twice so the wrap links do not fill), and the
 * factorization is Gilbert-Peierls left-looking LU with threshold partial
 * pivoting (CSparse's cs_lu; SuperLU makes the same choice), which handles
 * the non-symmetric, badly scaled Newton systems without assuming anything
 * about them. */

/** Compressed sparse column matrix, square. */
export interface CSC {
  n: number;
  colPtr: Int32Array;
  rowIdx: Int32Array;
  val: Float64Array;
}

/** Coordinate-format accumulator: add(i, j, v) any number of times, duplicates are summed. */
export class SparseBuilder {
  readonly n: number;
  private ri: Int32Array;
  private ci: Int32Array;
  private v: Float64Array;
  private m = 0;

  /** keepZeros: store exact zeros too, so a matrix whose entries vanish and reappear
   * with the state (upwinding) keeps one sparsity pattern -- and one symbolic analysis. */
  constructor(n: number, capacity = 8 * n, private readonly keepZeros = false) {
    this.n = n;
    this.ri = new Int32Array(capacity);
    this.ci = new Int32Array(capacity);
    this.v = new Float64Array(capacity);
  }

  add(i: number, j: number, v: number): void {
    if (v === 0 && !this.keepZeros) return;
    if (this.m === this.v.length) this.grow();
    this.ri[this.m] = i;
    this.ci[this.m] = j;
    this.v[this.m] = v;
    this.m++;
  }

  private grow(): void {
    const cap = this.v.length * 2;
    const ri = new Int32Array(cap), ci = new Int32Array(cap), v = new Float64Array(cap);
    ri.set(this.ri); ci.set(this.ci); v.set(this.v);
    this.ri = ri; this.ci = ci; this.v = v;
  }

  toCSC(): CSC {
    const n = this.n, m = this.m;
    const count = new Int32Array(n + 1);
    for (let k = 0; k < m; k++) count[this.ci[k] + 1]++;
    for (let j = 0; j < n; j++) count[j + 1] += count[j];
    const colPtr = count.slice();
    const next = count.slice(0, n);
    const rowIdx = new Int32Array(m), val = new Float64Array(m);
    for (let k = 0; k < m; k++) {
      const p = next[this.ci[k]]++;
      rowIdx[p] = this.ri[k];
      val[p] = this.v[k];
    }
    // sum duplicates within each column (marker per row)
    const mark = new Int32Array(n).fill(-1);
    const out = new Int32Array(n + 1);
    let nz = 0;
    for (let j = 0; j < n; j++) {
      const start = nz;
      for (let p = colPtr[j]; p < colPtr[j + 1]; p++) {
        const i = rowIdx[p];
        if (mark[i] >= start) {
          val[mark[i]] += val[p];
        } else {
          mark[i] = nz;
          rowIdx[nz] = i;
          val[nz] = val[p];
          nz++;
        }
      }
      out[j + 1] = nz;
    }
    return { n, colPtr: out, rowIdx: rowIdx.slice(0, nz), val: val.slice(0, nz) };
  }
}

/** y = A x */
export function matVec(A: CSC, x: Float64Array, y = new Float64Array(A.n)): Float64Array {
  y.fill(0);
  for (let j = 0; j < A.n; j++) {
    const xj = x[j];
    if (xj === 0) continue;
    for (let p = A.colPtr[j]; p < A.colPtr[j + 1]; p++) y[A.rowIdx[p]] += A.val[p] * xj;
  }
  return y;
}

/** Nested-dissection ordering for unknowns that sit on cells of an ni x nj
 * grid. cellI/cellJ give each unknown's cell; an unknown with cellI < 0 is a
 * border unknown and is ordered last. Unknowns of one cell stay together.
 * Returns the elimination order: order[k] = the unknown eliminated k-th. */
export function nestedDissection(cellI: Int32Array, cellJ: Int32Array, ni: number, nj: number,
                                 periodicJ = false, leaf = 48): Int32Array {
  const n = cellI.length;
  // bucket unknowns by cell
  const head = new Int32Array(ni * nj + 1);
  for (let u = 0; u < n; u++) if (cellI[u] >= 0) head[cellI[u] * nj + cellJ[u] + 1]++;
  for (let c = 0; c < ni * nj; c++) head[c + 1] += head[c];
  const fill = head.slice(0, ni * nj);
  const byCell = new Int32Array(head[ni * nj]);
  for (let u = 0; u < n; u++) if (cellI[u] >= 0) byCell[fill[cellI[u] * nj + cellJ[u]]++] = u;
  const order = new Int32Array(n);
  let k = 0;
  const emitCell = (i: number, j: number) => {
    const c = i * nj + j;
    for (let p = head[c]; p < head[c + 1]; p++) order[k++] = byCell[p];
  };
  const emitBox = (i0: number, i1: number, j0: number, j1: number) => {
    for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) emitCell(i, j);
  };
  const nd = (i0: number, i1: number, j0: number, j1: number): void => {
    const di = i1 - i0, dj = j1 - j0;
    if (di <= 0 || dj <= 0) return;
    if (di * dj <= leaf || (di <= 2 && dj <= 2)) { emitBox(i0, i1, j0, j1); return; }
    if (di >= dj) {
      const m = (i0 + i1) >> 1;
      nd(i0, m, j0, j1); nd(m + 1, i1, j0, j1); emitBox(m, m + 1, j0, j1);
    } else {
      const m = (j0 + j1) >> 1;
      nd(i0, i1, j0, m); nd(i0, i1, m + 1, j1); emitBox(i0, i1, m, m + 1);
    }
  };
  if (periodicJ && nj > 4) {
    // a ring: cut it at j = 0 and at j = m, leaving two open halves
    const m = nj >> 1;
    nd(0, ni, 1, m); nd(0, ni, m + 1, nj);
    emitBox(0, ni, m, m + 1); emitBox(0, ni, 0, 1);
  } else nd(0, ni, 0, nj);
  for (let u = 0; u < n; u++) if (cellI[u] < 0) order[k++] = u;
  if (k !== n) throw new Error(`nestedDissection: ordered ${k} of ${n} unknowns (cell index out of range?)`);
  return order;
}

/** LU factors of a column-permuted matrix: P A Q = L U, L unit lower (stored
 * with its unit diagonal first in each column), U upper (diagonal last). */
export class SparseLU {
  readonly n: number;
  private Lp: Int32Array; private Li: Int32Array; private Lx: Float64Array;
  private Up: Int32Array; private Ui: Int32Array; private Ux: Float64Array;
  private pinv: Int32Array; private q: Int32Array;

  private constructor(n: number, Lp: Int32Array, Li: Int32Array, Lx: Float64Array, Up: Int32Array, Ui: Int32Array,
                      Ux: Float64Array, pinv: Int32Array, q: Int32Array) {
    this.n = n; this.Lp = Lp; this.Li = Li; this.Lx = Lx; this.Up = Up; this.Ui = Ui; this.Ux = Ux;
    this.pinv = pinv; this.q = q;
  }

  get nnz(): number { return this.Lp[this.n] + this.Up[this.n]; }

  /** Factor A with column order q (e.g. from nestedDissection). tol in (0, 1]:
   * the diagonal entry (row q[k] for column q[k]) is kept as pivot when it is
   * at least tol times the largest candidate -- symmetric orderings keep their
   * fill estimate, and partial pivoting takes over where the diagonal is weak. */
  static factor(A: CSC, q: Int32Array, tol = 0.1): SparseLU {
    const n = A.n, Ap = A.colPtr, Ai = A.rowIdx, Ax = A.val;
    let lcap = 4 * Ax.length + n, ucap = 4 * Ax.length + n;
    let Lp = new Int32Array(n + 1), Li = new Int32Array(lcap), Lx = new Float64Array(lcap);
    let Up = new Int32Array(n + 1), Ui = new Int32Array(ucap), Ux = new Float64Array(ucap);
    const pinv = new Int32Array(n).fill(-1);
    const x = new Float64Array(n);
    const xi = new Int32Array(2 * n);      // reach stack (top part) + dfs work stack
    const pstack = new Int32Array(n);
    const marked = new Uint8Array(n);
    let lnz = 0, unz = 0;
    for (let k = 0; k < n; k++) {
      Lp[k] = lnz; Up[k] = unz;
      if (lnz + n > lcap) {
        lcap = Math.max(2 * lcap, lnz + n);
        const a = new Int32Array(lcap); a.set(Li.subarray(0, lnz)); Li = a;
        const b = new Float64Array(lcap); b.set(Lx.subarray(0, lnz)); Lx = b;
      }
      if (unz + n > ucap) {
        ucap = Math.max(2 * ucap, unz + n);
        const a = new Int32Array(ucap); a.set(Ui.subarray(0, unz)); Ui = a;
        const b = new Float64Array(ucap); b.set(Ux.subarray(0, unz)); Ux = b;
      }
      const col = q[k];
      // ---- reach: rows of x = L \ A(:,col) that can be nonzero, in topological order (xi[top..n-1])
      let top = n;
      for (let p = Ap[col]; p < Ap[col + 1]; p++) {
        const start = Ai[p];
        if (marked[start]) continue;
        // non-recursive DFS from start through the columns of L
        let head = 0;
        xi[n] = start;                       // work stack lives in xi[n..2n-1]
        while (head >= 0) {
          const j = xi[n + head];
          const jnew = pinv[j];
          if (!marked[j]) {
            marked[j] = 1;
            pstack[head] = jnew < 0 ? 0 : Lp[jnew];
          }
          let done = true;
          const p2 = jnew < 0 ? 0 : Lp[jnew + 1];
          for (let pp = pstack[head]; pp < p2; pp++) {
            const i = Li[pp];
            if (marked[i]) continue;
            pstack[head] = pp;
            xi[n + ++head] = i;
            done = false;
            break;
          }
          if (done) { head--; xi[--top] = j; }
        }
      }
      for (let p = top; p < n; p++) marked[xi[p]] = 0;
      // ---- numeric: x = L \ A(:,col)
      for (let p = top; p < n; p++) x[xi[p]] = 0;
      for (let p = Ap[col]; p < Ap[col + 1]; p++) x[Ai[p]] = Ax[p];
      for (let px = top; px < n; px++) {
        const j = xi[px], J = pinv[j];
        if (J < 0) continue;
        const xj = x[j];                    // L(J,J) = 1, stored first
        if (xj === 0) continue;
        for (let p = Lp[J] + 1; p < Lp[J + 1]; p++) x[Li[p]] -= Lx[p] * xj;
      }
      // ---- pivot
      let ipiv = -1, amax = -1;
      for (let p = top; p < n; p++) {
        const i = xi[p];
        if (pinv[i] < 0) {
          const t = Math.abs(x[i]);
          if (t > amax) { amax = t; ipiv = i; }
        } else {
          Ui[unz] = pinv[i]; Ux[unz] = x[i]; unz++;
        }
      }
      if (ipiv === -1 || amax <= 0) throw new Error(`SparseLU: structurally or numerically singular at column ${k}`);
      if (pinv[col] < 0 && Math.abs(x[col]) >= amax * tol) ipiv = col;
      const piv = x[ipiv];
      Ui[unz] = k; Ux[unz] = piv; unz++;
      pinv[ipiv] = k;
      Li[lnz] = ipiv; Lx[lnz] = 1; lnz++;
      for (let p = top; p < n; p++) {
        const i = xi[p];
        if (pinv[i] < 0) { Li[lnz] = i; Lx[lnz] = x[i] / piv; lnz++; }
        x[i] = 0;
      }
    }
    Lp[n] = lnz; Up[n] = unz;
    for (let p = 0; p < lnz; p++) Li[p] = pinv[Li[p]];
    return new SparseLU(n, Lp, Li.slice(0, lnz), Lx.slice(0, lnz), Up, Ui.slice(0, unz), Ux.slice(0, unz), pinv, q);
  }

  /** x = A \ b */
  solve(b: Float64Array, out = new Float64Array(this.n)): Float64Array {
    const n = this.n, y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[this.pinv[i]] = b[i];
    // L y = Pb (unit lower, diagonal first)
    for (let j = 0; j < n; j++) {
      const yj = y[j];
      if (yj === 0) continue;
      for (let p = this.Lp[j] + 1; p < this.Lp[j + 1]; p++) y[this.Li[p]] -= this.Lx[p] * yj;
    }
    // U z = y (diagonal last in each column)
    for (let j = n - 1; j >= 0; j--) {
      const pd = this.Up[j + 1] - 1;
      const yj = (y[j] /= this.Ux[pd]);
      if (yj === 0) continue;
      for (let p = this.Up[j]; p < pd; p++) y[this.Ui[p]] -= this.Ux[p] * yj;
    }
    for (let k = 0; k < n; k++) out[this.q[k]] = y[k];
    return out;
  }
}

/** One-shot A \ b with nested dissection on the given cell layout. */
export function spsolve(A: CSC, b: Float64Array, order: Int32Array, tol = 0.1): Float64Array {
  return SparseLU.factor(A, order, tol).solve(b);
}
