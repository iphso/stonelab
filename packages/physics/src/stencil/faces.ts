// The 7-point face-conductance operator shared by StoneLab's structured-grid solvers (conduction,
// energy, pressure): per-face coefficients on a Cartesian grid, row = diag x_P - sum g_f x_nb.
// Face indices: x faces i + (nx+1)(j + ny k), y faces i + nx (j + (ny+1) k), z faces i + nx (j + ny k),
// with the face index along its axis running 0..n; boundary entries are zero (boundary conductance
// lives in `gbSum` and the diagonal). Assemblers (coldplate/conduction.ts FaceOperator, ...) produce
// this shape; the solvers here (mg.ts, krylov.ts, gpuStencil.ts) consume it.

export interface FaceStencil {
  grid: { nx: number; ny: number; nz: number };
  gx: Float64Array;
  gy: Float64Array;
  gz: Float64Array;
  /** Diagonal: sum of interior and boundary conductances (plus any extra, e.g. C/dt). */
  diag: Float64Array;
  /** Per-cell sum of boundary conductances. */
  gbSum: Float64Array;
  /** Periodic axes: the face at index 0 along such an axis (the same face as index n) links cell n - 1
   *  to cell 0; its conductance is stored at index 0 and is part of the diagonal like any interior face. */
  periodic?: readonly [boolean, boolean, boolean];
}

/** The wrap links of a stencil's periodic axes: [lower cell (n - 1), upper cell (0), conductance]. */
export function periodicLinks(op: FaceStencil, cb: (P: number, N: number, g: number) => void): void {
  const per = op.periodic;
  if (!per) return;
  const { nx, ny, nz } = op.grid;
  if (per[0]) for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) { const v = op.gx[(nx + 1) * (j + ny * k)]!; if (v) cb(nx - 1 + nx * (j + ny * k), nx * (j + ny * k), v); }
  if (per[1]) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const v = op.gy[i + nx * (ny + 1) * k]!; if (v) cb(i + nx * (ny - 1 + ny * k), i + nx * ny * k, v); }
  if (per[2]) for (let c = 0; c < nx * ny; c++) { const v = op.gz[c]!; if (v) cb(c + nx * ny * (nz - 1), c, v); }
}

/** y = A x. */
export function applyFaces(op: FaceStencil, x: Float64Array, y: Float64Array): void {
  const { nx, ny, nz } = op.grid;
  const n = nx * ny * nz;
  for (let c = 0; c < n; c++) y[c] = op.diag[c]! * x[c]!;
  for (let kk = 0; kk < nz; kk++)
    for (let j = 0; j < ny; j++) {
      const row = nx * (j + ny * kk);
      const frow = (nx + 1) * (j + ny * kk);
      for (let i = 1; i < nx; i++) {
        const v = op.gx[frow + i]!, P = row + i - 1, N = P + 1;
        y[P] = y[P]! - (v * x[N]!);
        y[N] = y[N]! - (v * x[P]!);
      }
    }
  for (let kk = 0; kk < nz; kk++)
    for (let j = 1; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const v = op.gy[i + nx * (j + (ny + 1) * kk)]!, N = i + nx * (j + ny * kk), P = N - nx;
        y[P] = y[P]! - (v * x[N]!);
        y[N] = y[N]! - (v * x[P]!);
      }
  const nxy = nx * ny;
  for (let kk = 1; kk < nz; kk++)
    for (let c = 0; c < nxy; c++) {
      const v = op.gz[c + nxy * kk]!, N = c + nxy * kk, P = N - nxy;
      y[P] = y[P]! - (v * x[N]!);
      y[N] = y[N]! - (v * x[P]!);
    }
  periodicLinks(op, (P, N, v) => {
    y[P] = y[P]! - v * x[N]!;
    y[N] = y[N]! - v * x[P]!;
  });
}
