"""Sparse solves on the solver grids, through wasm-compute-kit's multifrontal LU
(`wck`): the same Rust kernels natively (ctypes) and in the browser (Pyodide,
the kit's kernels.wasm), so a sweep and a browser run of this code do the same
arithmetic. wck is required: it runs its native library when built
(packages/wasm-compute-kit/scripts/build.sh) and otherwise the checked-in
kernels.wasm through wasmtime, with the same bits. SuperLU is used only for a
system GridLU cannot pivot or solve accurately (see solve()).

A layout says which grid cell each unknown lives in -- `per_cell` blocks of
ni*nj unknowns (row-major, i*nj + j), then `film` unknowns along the last row
(cell (ni-1, k)), then `border` unknowns with no cell (eliminated last):

    x = gridsolve.solve(A, b, nr, nz)                         # one unknown per cell
    x = gridsolve.solve(K, rhs, nr, nz, per_cell=2, film=True)
    lu = gridsolve.factorized(A, nr, nz); lu.solve(b)         # repeated solves
"""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla


def _load_wck():
    try:
        import wck
    except ImportError:
        # the in-repo kit: packages/wasm-compute-kit/python
        sib = Path(__file__).resolve().parents[2] / "packages" / "wasm-compute-kit" / "python"
        if not (sib / "wck" / "__init__.py").is_file():
            raise ImportError("stonelab.gridsolve needs wasm-compute-kit (wck): packages/wasm-compute-kit/python "
                              "not found next to this checkout") from None
        sys.path.insert(0, str(sib))
        import wck
    wck.backend()      # load the kernels now: native if built, else the wasm through wasmtime
    return wck


_wck = None
_solvers = {}


def wck():
    """The wck module, its kernels loaded."""
    global _wck
    if _wck is None:
        _wck = _load_wck()
    return _wck


def layout(ni, nj, per_cell=1, film=False, border=0):
    """(cell_i, cell_j) per unknown for the layout described in the module docstring."""
    nc = ni * nj
    n = per_cell * nc + (nj if film else 0) + border
    ci = np.full(n, -1, np.int32)
    cj = np.full(n, -1, np.int32)
    k = np.arange(nc)
    for d in range(per_cell):
        ci[d * nc + k], cj[d * nc + k] = k // nj, k % nj
    if film:
        ci[per_cell * nc + np.arange(nj)] = ni - 1
        cj[per_cell * nc + np.arange(nj)] = np.arange(nj)
    return ci, cj


def grid_solver(ni, nj, per_cell=1, film=False, border=0, periodic=False):
    """The cached wck.GridSolver for a layout."""
    w = wck()
    key = (ni, nj, per_cell, film, border, periodic)
    s = _solvers.get(key)
    if s is None:
        s = _solvers[key] = w.GridSolver(*layout(ni, nj, per_cell, film, border), ni, nj, periodic)
    return s


def factorized(A, ni, nj, per_cell=1, film=False, border=0, periodic=False):
    """A factorization of A with .solve(b), owned by the caller (kept as long as
    it is held: not one of the cached solvers' factorizations, which the next
    solve of the same pattern overwrites)."""
    w = wck()
    try:
        return _Checked(A, w.GridLU(A, *layout(ni, nj, per_cell, film, border), ni, nj, periodic).factor(A))
    except w.PivotError:
        return spla.splu(A.tocsc())


class _Checked:
    """A GridLU factorization whose solves check their residual (see solve())."""

    def __init__(self, A, lu):
        self.A, self.lu, self._slu = A.tocsr(), lu, None

    def solve(self, b):
        b = np.asarray(b, dtype=np.float64)
        if self._slu is not None:
            return self._slu.solve(b)
        x = self.lu.solve(b)
        nb = np.linalg.norm(b)
        r = b - self.A @ x
        if np.linalg.norm(r) > REFINE_TOL * nb:
            x = x + self.lu.solve(r)
            r = b - self.A @ x
            if not np.isfinite(x).all() or np.linalg.norm(r) > REFINE_TOL * nb:
                _stats_extra["superlu_after_refine"] += 1
                self._slu = spla.splu(self.A.tocsc())
                return self._slu.solve(b)
            _stats_extra["refined"] += 1
        return x


REFINE_TOL = 1e-9
_stats_extra = {"refined": 0, "superlu_after_refine": 0}


def solve(A, b, ni, nj, per_cell=1, film=False, border=0, periodic=False):
    """x = A \\ b (A: any scipy sparse format)."""
    s = grid_solver(ni, nj, per_cell, film, border, periodic)
    try:
        b = np.asarray(b, dtype=np.float64)
        lu = s.factor(A)
        x = lu.solve(b)
        # GridLU pivots statically: on an ill-conditioned system it can return an
        # inaccurate x without failing. Check the residual, refine once, and hand
        # the system to SuperLU if that is not enough.
        nb = np.linalg.norm(b)
        r = b - A @ x
        if np.linalg.norm(r) > REFINE_TOL * nb:
            x = x + lu.solve(r)
            r = b - A @ x
            if not np.isfinite(x).all() or np.linalg.norm(r) > REFINE_TOL * nb:
                _stats_extra["superlu_after_refine"] += 1
                return spla.spsolve(A.tocsc(), b)
            _stats_extra["refined"] += 1
        return x
    except RuntimeError:
        # GridLU pivot failure, then SuperLU found A exactly singular: give what the
        # scipy path gives (spsolve's answer for a singular system), as before wck
        return spla.spsolve(A.tocsc(), b)


def reset():
    """Forget every cached solver and free its memory (between independent runs; stats restart)."""
    _solvers.clear()
    wck().release_all()


def stats():
    """Per layout: factorizations, analyses, fallbacks (to SuperLU after a pivot failure)."""
    out = {k: dict(s.stats) for k, s in _solvers.items()}
    if any(_stats_extra.values()):
        out["solve"] = dict(_stats_extra)
    return out
