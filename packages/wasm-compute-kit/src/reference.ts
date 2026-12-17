/** Plain-TS references the wasm kernels are verified against, bitwise. They are
 * also the fallback where WebAssembly SIMD is unavailable. */

import type { FrontChild } from "./frontal";
import { NoPivotError } from "./frontal";

export const LU_NB = 32;

/** lu_front (kernels/src/dense.rs): blocked partial-pivot LU of the first k
 * columns, pivots among rows 0..k-1. Returns -1 or the failing column. */
export function luFrontReference(F: Float64Array, m: number, k: number, perm: Int32Array, tiny: number): number {
  for (let p0 = 0; p0 < k; p0 += LU_NB) {
    const p1 = Math.min(p0 + LU_NB, k);
    for (let p = p0; p < p1; p++) {
      let ip = p, amax = Math.abs(F[p * m + p]);
      for (let i = p + 1; i < k; i++) { const v = Math.abs(F[i * m + p]); if (v > amax) { amax = v; ip = i; } }
      if (!(amax > tiny)) return p;
      perm[p] = ip;
      if (ip !== p) { const a = p * m, b = ip * m; for (let s = 0; s < m; s++) { const t = F[a + s]; F[a + s] = F[b + s]; F[b + s] = t; } }
      const prow = p * m, inv = 1 / F[prow + p];
      for (let i = p + 1; i < m; i++) {
        const ri = i * m, f = (F[ri + p] *= inv);
        if (f === 0) continue;
        for (let s = p + 1; s < p1; s++) F[ri + s] -= f * F[prow + s];
      }
    }
    if (p1 >= m) break;
    for (let p = p0; p < p1; p++) {
      const rp = p * m;
      for (let t = p0; t < p; t++) { const f = F[rp + t]; if (f === 0) continue; const rt = t * m; for (let s = p1; s < m; s++) F[rp + s] -= f * F[rt + s]; }
    }
    for (let i = p1; i < m; i++) {
      const ri = i * m;
      for (let t = p0; t < p1; t++) { const f = F[ri + t]; if (f === 0) continue; const rt = t * m; for (let s = p1; s < m; s++) F[ri + s] -= f * F[rt + s]; }
    }
  }
  return -1;
}

/** FrontFactor.factor in plain TS. */
export function frontFactorReference(m: number, k: number, entOff: Int32Array, vals: Float64Array, kids: readonly FrontChild[],
                                     tiny: number, out: Float64Array, o: number, perm: Int32Array, po: number): Float64Array | null {
  const F = new Float64Array(m * m);
  for (let t = 0; t < entOff.length; t++) F[entOff[t]] += vals[t];
  for (const { C, map } of kids) {
    const mc = map.length;
    for (let r = 0; r < mc; r++) { const row = map[r] * m, cr = r * mc; for (let q = 0; q < mc; q++) F[row + map[q]] += C[cr + q]; }
  }
  const fail = luFrontReference(F, m, k, perm.subarray(po, po + k), tiny);
  if (fail >= 0) throw new NoPivotError(fail, k);
  out.set(F.subarray(0, k * m), o);
  const lo = o + k * m;
  for (let i = k; i < m; i++) out.set(F.subarray(i * m, i * m + k), lo + (i - k) * k);
  if (m === k) return null;
  const mc = m - k, C = new Float64Array(mc * mc);
  for (let i = 0; i < mc; i++) C.set(F.subarray((i + k) * m + k, (i + k) * m + m), i * mc);
  return C;
}
