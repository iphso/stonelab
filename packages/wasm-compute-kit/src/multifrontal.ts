/** Resident multifrontal LU (kernels/src/frontal.rs): the assembly tree, the
 * contribution blocks in flight and the factors live in linear memory, and the
 * triangular solves run there too. One per (pattern, thread); a pool worker
 * builds one per tree it is sent and runs ranges of it (factorRange).
 *
 * The tree is the caller's symbolic analysis: fronts numbered in a postorder
 * where every assembly subtree is a contiguous range. Factors are packed per
 * front as k(2m-k) values (own rows of the factored front, then L21), pivots per
 * own row -- the layout FrontFactor and StoneLab's frontal.ts use, so factors
 * computed anywhere can be imported (importFactors). */

import { NoPivotError } from "./frontal";
import { Heap, Scratch } from "./heap";
import type { Kernels } from "./loader";

export interface FrontalTree {
  /** unknowns (solve only) */
  n: number;
  /** per front: size, own unknowns */
  m: ArrayLike<number>;
  k: ArrayLike<number>;
  /** A's entries assembled by front x: entOff[entPtr[x]..entPtr[x+1]] (offsets in its m x m front, row-major) */
  entPtr: Int32Array;
  entOff: Int32Array;
  /** per front: children in assembly order, and per child its contribution rows -> local index */
  children: readonly (readonly number[])[];
  maps: readonly (readonly Int32Array[])[];
  /** per front: its global unknowns (own first); omit where the tree is only factored, never solved */
  vars?: readonly Int32Array[];
}

const freeLater = typeof FinalizationRegistry === "function"
  ? new FinalizationRegistry<() => void>(f => f()) : null;

export class Multifrontal {
  readonly nn: number;
  readonly n: number;
  readonly factorSize: number;
  readonly permSize: number;
  private readonly k: Kernels;
  private readonly heap: Heap;
  private readonly scratch: Scratch;
  private readonly state: { h: number; buf: number; perm: number; bufBytes: number; permBytes: number };
  private readonly fOff: Float64Array;
  private readonly kOff: Int32Array;
  private readonly kk: Int32Array;
  private readonly solvable: boolean;
  /** True once every front's factors are in place (factor(), or importFactors over the whole tree). */
  factored = false;
  private imported = 0;

  constructor(kernels: Kernels, t: FrontalTree) {
    this.k = kernels;
    this.heap = new Heap(kernels);
    this.scratch = new Scratch(this.heap);
    const nn = t.m.length, ex = kernels.exports;
    this.nn = nn; this.n = t.n; this.solvable = !!t.vars;
    const childPtr = new Int32Array(nn + 1);
    for (let x = 0; x < nn; x++) childPtr[x + 1] = childPtr[x] + t.children[x].length;
    const nc = childPtr[nn], child = new Int32Array(nc), mapPtr = new Int32Array(nc + 1);
    for (let x = 0, ci = 0; x < nn; x++) for (let c = 0; c < t.children[x].length; c++, ci++) {
      child[ci] = t.children[x][c]; mapPtr[ci + 1] = mapPtr[ci] + t.maps[x][c].length;
    }
    const maps = new Int32Array(mapPtr[nc]);
    for (let x = 0, ci = 0; x < nn; x++) for (let c = 0; c < t.children[x].length; c++, ci++) maps.set(t.maps[x][c], mapPtr[ci]);
    let varPtr: Int32Array | null = null, vars: Int32Array | null = null;
    if (t.vars) {
      varPtr = new Int32Array(nn + 1);
      for (let x = 0; x < nn; x++) varPtr[x + 1] = varPtr[x] + t.vars[x].length;
      vars = new Int32Array(varPtr[nn]);
      for (let x = 0; x < nn; x++) vars.set(t.vars[x], varPtr[x]);
    }
    const arrays = [Int32Array.from(t.m), Int32Array.from(t.k), t.entPtr, t.entOff, childPtr, child, mapPtr, maps, varPtr, vars];
    const ptrs = arrays.map(a => a ? this.heap.alloc(Math.max(4, a.byteLength)) : 0);
    const i32 = this.heap.i32;
    arrays.forEach((a, i) => { if (a) i32.set(a, ptrs[i] >> 2); });
    const h = ex.wck_mf_new(nn, t.n, ...(ptrs as [number, number, number, number, number, number, number, number, number, number]));
    arrays.forEach((a, i) => { if (a) this.heap.free(ptrs[i], Math.max(4, a.byteLength)); });
    this.factorSize = ex.wck_mf_factor_size(h);
    this.permSize = ex.wck_mf_perm_size(h);
    this.fOff = new Float64Array(nn + 1); this.kOff = new Int32Array(nn + 1); this.kk = Int32Array.from(t.k);
    for (let x = 0; x <= nn; x++) { this.fOff[x] = x < nn ? ex.wck_mf_f_off(h, x) : this.factorSize; this.kOff[x] = x < nn ? ex.wck_mf_k_off(h, x) : this.permSize; }
    this.state = { h, buf: 0, perm: 0, bufBytes: 0, permBytes: 0 };
    const st = this.state, heap = this.heap;
    freeLater?.register(this, () => { if (st.buf) heap.free(st.buf, st.bufBytes); if (st.perm) heap.free(st.perm, st.permBytes); ex.wck_mf_free(st.h); }, this);
  }

  /** Free the tree and the factors now (else when this object is collected). */
  dispose(): void {
    const st = this.state, ex = this.k.exports;
    if (!st.h) return;
    this.releaseFactors();
    ex.wck_mf_free(st.h); st.h = 0;
    freeLater?.unregister(this);
  }

  /** Drop the resident factors (the tree stays): memory back for other solvers. */
  releaseFactors(): void {
    const st = this.state;
    if (st.buf) this.heap.free(st.buf, st.bufBytes);
    if (st.perm) this.heap.free(st.perm, st.permBytes);
    st.buf = st.perm = st.bufBytes = st.permBytes = 0;
    this.factored = false; this.imported = 0;
  }

  private ensureFactors(): void {
    const st = this.state;
    if (st.buf) return;
    st.bufBytes = Math.max(8, 8 * this.factorSize); st.permBytes = Math.max(4, 4 * this.permSize);
    st.buf = this.heap.alloc(st.bufBytes); st.perm = this.heap.alloc(st.permBytes);
  }

  /** Factor the whole tree; vals = A's values in entry order (entPtr). Factors stay resident. Throws NoPivotError (with front). */
  factor(vals: Float64Array, tiny: number): void {
    const ex = this.k.exports, st = this.state;
    this.ensureFactors();
    this.factored = false;
    this.scratch.begin(Scratch.size(8 * vals.length));
    const pv = this.scratch.take(8 * vals.length);
    this.heap.f64.set(vals, pv >> 3);
    const r = ex.wck_mf_factor_range(st.h, 0, this.nn - 1, pv, tiny, st.buf, st.perm);
    if (r !== -1) { ex.wck_mf_clear(st.h); this.fail(r); }
    this.factored = true;
  }

  private fail(r: number): never {
    if (r === -2) throw new Error("Multifrontal: a child's contribution block is missing");
    throw new NoPivotError(this.k.exports.wck_mf_fail_col(this.state.h), this.kk[r], r);
  }

  /** Install factors of fronts a..b computed elsewhere (packed from front a: buf[bufBase..], perm[permBase..]).
   * Call beginImport() first; ranges may arrive in any order. */
  importFactors(a: number, b: number, buf: Float64Array, bufBase: number, perm: Int32Array, permBase: number): void {
    this.ensureFactors();
    const st = this.state, nf = this.fOff[b + 1] - this.fOff[a], np = this.kOff[b + 1] - this.kOff[a];
    this.heap.f64.set(buf.subarray(bufBase, bufBase + nf), (st.buf >> 3) + this.fOff[a]);
    this.heap.i32.set(perm.subarray(permBase, permBase + np), (st.perm >> 2) + this.kOff[a]);
    this.imported += b - a + 1;
    this.factored = this.imported >= this.nn;
  }

  /** Begin a whole-tree import (a pool factorization); factored turns true once every front arrived. */
  beginImport(): void { this.imported = 0; this.factored = false; }

  /** x = A \ b with the resident factors. */
  solve(b: Float64Array, out = new Float64Array(this.n)): Float64Array {
    if (!this.solvable) throw new Error("Multifrontal.solve: tree built without vars");
    if (!this.factored) throw new Error("Multifrontal.solve: not factored");
    const st = this.state;
    this.scratch.begin(8 * this.n);
    const py = this.scratch.take(8 * this.n);
    const f64 = this.heap.f64;
    f64.set(b.subarray(0, this.n), py >> 3);
    this.k.exports.wck_mf_solve(st.h, st.buf, st.perm, py);
    out.set(this.heap.f64.subarray(py >> 3, (py >> 3) + this.n));
    return out;
  }

  /** A pool task: fronts a..b with A's values for them (entries entPtr[a]..entPtr[b+1]), contribution blocks of
   * children factored elsewhere (ext), returning their packed factors and the blocks `exports` need upstream. */
  factorRange(a: number, b: number, vals: Float64Array, tiny: number, ext: readonly [number, Float64Array][], exports: readonly number[]):
    { buf: Float64Array; perm: Int32Array; out: [number, Float64Array][] } {
    const ex = this.k.exports, h = this.state.h;
    for (const [x, C] of ext) {
      this.scratch.begin(8 * C.length);
      const pc = this.scratch.take(8 * C.length);
      this.heap.f64.set(C, pc >> 3);
      ex.wck_mf_put_contrib(h, x, pc, C.length);
    }
    const nf = this.fOff[b + 1] - this.fOff[a], np = this.kOff[b + 1] - this.kOff[a];
    this.scratch.begin(Scratch.size(8 * vals.length, 8 * nf, 4 * np));
    const pv = this.scratch.take(8 * vals.length), pb = this.scratch.take(8 * nf), pp = this.scratch.take(4 * np);
    this.heap.f64.set(vals, pv >> 3);
    const r = ex.wck_mf_factor_range(h, a, b, pv, tiny, pb, pp);
    if (r !== -1) { ex.wck_mf_clear(h); this.fail(r); }
    const buf = this.heap.f64.slice(pb >> 3, (pb >> 3) + nf), perm = this.heap.i32.slice(pp >> 2, (pp >> 2) + np);
    const out: [number, Float64Array][] = exports.map(x => {
      const len = ex.wck_mf_contrib_len(h, x);
      this.scratch.begin(8 * len);
      const pc = this.scratch.take(8 * len);
      ex.wck_mf_take_contrib(h, x, pc);
      return [x, this.heap.f64.slice(pc >> 3, (pc >> 3) + len)];
    });
    ex.wck_mf_clear(h);   // blocks this range made that no export carries (a parent inside the range consumed the rest)
    return { buf, perm, out };
  }
}
