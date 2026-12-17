/** Multifrontal building block: assemble one front (A's entries + children's
 * contribution blocks), factor its own columns, pack U | L21 and the Schur
 * complement -- the whole per-front kernel of a multifrontal LU, on the kit's
 * wasm kernels. The tree walk, symbolic analysis and scheduling stay with the
 * caller (they are cheap and solver-specific); this is the part that is
 * dense-arithmetic bound.
 *
 * Bitwise identical to the plain-TS loop nest in reference.ts (frontFactorReference). */

import { Heap, Scratch } from "./heap";
import type { Kernels } from "./loader";

export class NoPivotError extends Error {
  /** front: the failing front's index, where the caller factors a whole tree (Multifrontal). */
  constructor(readonly column: number, readonly k: number, readonly front = -1) {
    super(`${front >= 0 ? `front ${front}: ` : ""}no pivot for own column ${column} of ${k}`);
  }
}

export interface FrontChild { C: Float64Array; map: Int32Array }

export class FrontFactor {
  readonly kernels: Kernels;
  private readonly heap: Heap;
  private readonly scratch: Scratch;

  constructor(kernels: Kernels) {
    this.kernels = kernels;
    this.heap = new Heap(kernels);
    this.scratch = new Scratch(this.heap);
  }

  /**
   * Front of size m with k own (first) unknowns.
   *   entOff/vals: A's entries, F[entOff[t]] += vals[t] (in order)
   *   kids: contribution blocks, extend-added in order
   * Writes U | L21 (k(2m-k) values) to out[o..], the pivots to perm[po..po+k];
   * returns the (m-k)^2 Schur complement, or null when m == k.
   * Throws NoPivotError when an own column has no pivot (|max| not > tiny).
   */
  factor(m: number, k: number, entOff: Int32Array, vals: Float64Array, kids: readonly FrontChild[], tiny: number,
         out: Float64Array, o: number, perm: Int32Array, po: number): Float64Array | null {
    const ex = this.kernels.exports, mc = m - k;
    let kidMax = 0;
    for (const c of kids) kidMax = Math.max(kidMax, c.map.length);
    const ne = entOff.length;
    const S = this.scratch;
    S.begin(Scratch.size(8 * m * m, 4 * ne, 8 * ne, 8 * kidMax * kidMax, 4 * kidMax, 4 * k, 8 * k * (2 * m - k), 8 * mc * mc));
    const pF = S.take(8 * m * m), pOff = S.take(4 * ne), pVal = S.take(8 * ne), pC = S.take(8 * kidMax * kidMax),
      pMap = S.take(4 * kidMax), pPerm = S.take(4 * k), pOut = S.take(8 * k * (2 * m - k)), pSchur = S.take(8 * mc * mc);
    const f64 = this.heap.f64, i32 = this.heap.i32;   // no allocation past this point
    f64.fill(0, pF >> 3, (pF >> 3) + m * m);
    i32.set(entOff, pOff >> 2);
    f64.set(vals, pVal >> 3);
    ex.wck_scatter_add(pF, pOff, pVal, ne);
    for (const c of kids) {
      const n = c.map.length;
      f64.set(c.C.length === n * n ? c.C : c.C.subarray(0, n * n), pC >> 3);
      i32.set(c.map, pMap >> 2);
      ex.wck_extend_add(pF, m, pC, pMap, n);
    }
    const fail = ex.wck_lu_front(pF, m, k, pPerm, tiny);
    if (fail >= 0) throw new NoPivotError(fail, k);
    ex.wck_front_pack(pF, m, k, pOut, mc ? pSchur : 0);
    out.set(f64.subarray(pOut >> 3, (pOut >> 3) + k * (2 * m - k)), o);
    perm.set(i32.subarray(pPerm >> 2, (pPerm >> 2) + k), po);
    return mc ? f64.slice(pSchur >> 3, (pSchur >> 3) + mc * mc) : null;
  }

  /** In-place LU of a dense m x m row-major block's first k columns (lu_front's contract). Returns -1 or the failing column. */
  luFront(F: Float64Array, m: number, k: number, perm: Int32Array, tiny: number): number {
    const S = this.scratch;
    S.begin(Scratch.size(8 * m * m, 4 * k));
    const pF = S.take(8 * m * m), pPerm = S.take(4 * k);
    const f64 = this.heap.f64, ex = this.kernels.exports;
    f64.set(F.subarray(0, m * m), pF >> 3);
    const r = ex.wck_lu_front(pF, m, k, pPerm, tiny);
    F.set(f64.subarray(pF >> 3, (pF >> 3) + m * m));
    perm.set(this.heap.i32.subarray(pPerm >> 2, (pPerm >> 2) + k));
    return r;
  }
}
