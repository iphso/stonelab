"""Deterministic grid systems for the GridLU checks (shared by the native test and
the Pyodide run, which must agree bitwise)."""
import hashlib

import numpy as np
import scipy.sparse as sp


def grid_system(ni, nj, per_cell=1, border=0, periodic=False, seed=0, skew=0.7, reach=1):
    """Convection-diffusion-like nonsymmetric system: per_cell coupled unknowns per
    cell, plus `border` unknowns coupled to the last row (cell_i = -1). reach 1: the
    five-point stencil; reach r > 1: every cell within r in i and j (a (2r+1)^2 box)."""
    offs = ((1, 0), (-1, 0), (0, 1), (0, -1)) if reach == 1 else \
        tuple((di, dj) for di in range(-reach, reach + 1) for dj in range(-reach, reach + 1) if di or dj)
    rng = np.random.default_rng(seed)
    nc = ni * nj
    n = per_cell * nc + border
    rows, cols, vals = [], [], []

    def add(i, j, v):
        rows.append(i); cols.append(j); vals.append(v)

    for d in range(per_cell):
        for i in range(ni):
            for j in range(nj):
                u = d * nc + i * nj + j
                diag = 0.0
                for di, dj in offs:
                    ii, jj = i + di, j + dj
                    if periodic:
                        jj %= nj
                    if 0 <= ii < ni and 0 <= jj < nj:
                        w = 1.0 + skew * rng.standard_normal()
                        add(u, d * nc + ii * nj + jj, -w)
                        diag += abs(w)
                for e in range(per_cell):
                    if e != d:
                        add(u, e * nc + i * nj + j, 0.3 * rng.standard_normal())
                add(u, u, diag + 0.1 + rng.random())
    for b in range(border):
        u = per_cell * nc + b
        for j in range(b % nj, nj, max(1, border)):
            c = (ni - 1) * nj + j
            add(u, c, rng.standard_normal()); add(c, u, rng.standard_normal())
        add(u, u, 5.0 + rng.random())
    A = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    cell_i = np.full(n, -1, np.int32); cell_j = np.full(n, -1, np.int32)
    for d in range(per_cell):
        k = np.arange(nc)
        cell_i[d * nc + k] = k // nj; cell_j[d * nc + k] = k % nj
    b = rng.standard_normal(n)
    return A, (cell_i, cell_j, ni, nj, periodic), b


CASES = {
    "box": dict(ni=30, nj=40),
    "tall": dict(ni=120, nj=9, seed=1),
    "two_per_cell": dict(ni=25, nj=25, per_cell=2, seed=2),
    "border": dict(ni=20, nj=30, border=7, seed=3),
    "ring": dict(ni=16, nj=64, periodic=True, seed=4),
    "ring_wide": dict(ni=4, nj=90, periodic=True, border=3, seed=5),
    # two cells' reach (a Jacobian with nu_t's strain dependence): two-cell separators
    "reach2": dict(ni=24, nj=30, per_cell=3, border=1, seed=6, reach=2),
    "reach2_ring": dict(ni=20, nj=41, per_cell=2, border=2, periodic=True, seed=7, reach=2),
}


def run_all():
    """{case: (relative residual, sha of x)} with the loaded backend."""
    import wck
    out = {}
    for name, kw in CASES.items():
        A, lay, b = grid_system(**kw)
        lu = wck.GridLU(A, *lay).factor(A)
        x = lu.solve(b)
        res = float(np.linalg.norm(A @ x - b) / np.linalg.norm(b))
        out[name] = (res, hashlib.sha256(x.tobytes()).hexdigest()[:16], lu.fronts, lu.sep)
    return out


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import wck
    print(wck.backend().kind)
    print(json.dumps(run_all(), indent=1))
