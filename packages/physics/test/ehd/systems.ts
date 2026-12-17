import { SparseBuilder } from "../../src/ehd/sparse";

export function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

/** A grid system like the corona Newton Jacobian: two unknowns per cell
 * (Poisson-like SPD block + upwind-like non-symmetric block, coupled), a
 * periodic j direction, a few border unknowns with zero diagonal. */
export function gridSystem(ni: number, nj: number, nb: number, seed: number) {
  const r = rng(seed), n = 2 * ni * nj + nb;
  const B = new SparseBuilder(n);
  const id = (i: number, j: number, d: number) => 2 * (i * nj + ((j + nj) % nj)) + d;
  for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) {
    const scale = 10 ** (6 * r() - 3);        // badly scaled rows, as on a graded grid
    let diag = 0;
    for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const ii = i + di;
      if (ii < 0 || ii >= ni) continue;
      const a = scale * (0.5 + r());
      B.add(id(i, j, 0), id(ii, j + dj, 0), -a); diag += a;
      B.add(id(i, j, 1), id(ii, j + dj, 1), -scale * r() * (r() < 0.5 ? 1 : 0));
    }
    B.add(id(i, j, 0), id(i, j, 0), diag + scale * 0.1);
    B.add(id(i, j, 0), id(i, j, 1), -scale * 0.3);
    B.add(id(i, j, 1), id(i, j, 1), scale * (1 + r()));
    B.add(id(i, j, 1), id(i, j, 0), scale * (r() - 0.5));
  }
  const used = new Set<number>();
  for (let k = 0; k < nb; k++) {            // border rows/cols: zero diagonal (Kaptsov-like constraints)
    // each on its own cell: two single-entry constraint rows on one cell make A singular
    let c: number;
    do c = id(Math.floor(r() * ni), Math.floor(r() * nj), 0); while (used.has(c));
    used.add(c);
    B.add(n - nb + k, c, 1 + r());
    B.add(c + 1, n - nb + k, -(1 + r()));
  }
  const cellI = new Int32Array(n).fill(-1), cellJ = new Int32Array(n).fill(-1);
  for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) for (let d = 0; d < 2; d++) { cellI[id(i, j, d)] = i; cellJ[id(i, j, d)] = j; }
  return { A: B.toCSC(), n, cellI, cellJ };
}
