"""wasm-compute-kit for Python: the kit's kernels, natively (ctypes) or under
Pyodide (the same kernels.wasm), with the same bits either way.

    import wck
    lu = wck.GridLU(A, cell_i, cell_j, ni, nj)        # A: scipy CSC; symbolic analysis once per pattern
    lu.factor(A)                                      # raises wck.PivotError -> use a freely pivoting solver
    x = lu.solve(b)

    gs = wck.GridSolver(cell_i, cell_j, ni, nj)       # analyses cached by pattern, scipy fallback on a pivot failure
    x = gs.solve(A, b)

The solver is the multifrontal LU on the grid's nested dissection that
StoneLab's TS port uses (kernels/src/grid.rs): what replaces SuperLU in
StoneLab's grid solves, so a sweep and a browser run do the same arithmetic.
"""
import hashlib

import numpy as np

from ._backend import In, InOut, load

__all__ = ["GridLU", "GridSolver", "PivotError", "backend", "release_all"]

_B = None


def backend():
    """The loaded kernels (loaded on first use): .kind is "native" or "wasm"."""
    global _B
    if _B is None:
        _B = load()
    return _B


class PivotError(ArithmeticError):
    """A front had no acceptable pivot among its own rows (front, column: where)."""

    def __init__(self, front, column):
        super().__init__(f"wck: no pivot in front {front} (own column {column})")
        self.front, self.column = front, column


def _csc(A):
    """A as CSC with sorted indices and arrays exactly nnz long (scipy may leave spare room)."""
    import scipy.sparse as sp
    A = A.tocsc() if A.format != "csc" else A
    nnz = int(A.indptr[-1])
    if len(A.indices) != nnz or len(A.data) != nnz:
        A = sp.csc_matrix((A.data[:nnz], A.indices[:nnz], A.indptr), shape=A.shape)
    if not A.has_sorted_indices:
        A = A.sorted_indices()
    return A


class GridLU:
    """Sparse LU of one pattern on an ni x nj grid layout: cell_i/cell_j give each
    unknown's cell (cell_i < 0: a border unknown, eliminated last)."""

    def __init__(self, A, cell_i, cell_j, ni, nj, periodic_j=False, leaf=12):
        A = _csc(A)
        n = A.shape[0]
        self._h = 0
        if A.shape != (n, n):
            raise ValueError("GridLU: square matrix expected")
        cell_i, cell_j = np.asarray(cell_i, dtype=np.int32), np.asarray(cell_j, dtype=np.int32)
        if cell_i.shape != (n,) or cell_j.shape != (n,):
            raise ValueError(f"GridLU: layout of {cell_i.shape} / {cell_j.shape} cells for n = {n}")
        self.n, self.nnz = n, A.nnz
        self._b = b = backend()
        self._h = b.call("wck_gl_new", n, In(A.indptr.astype(np.uint32)), In(A.indices.astype(np.uint32)),
                         In(cell_i), In(cell_j), int(ni), int(nj), int(bool(periodic_j)), int(leaf))
        if not self._h:
            raise ValueError("GridLU: the layout does not place every unknown (or a cell is off the grid)")
        self.fronts = b.call("wck_gl_fronts", self._h)
        self.sep = b.call("wck_gl_sep", self._h)       # separator width: the pattern's reach in cells
        if b.kind == "native":                          # factor and solve on WCK_THREADS threads (same bits)
            b.call("wck_gl_set_threads", self._h, b.threads)
        self.flops = b.call("wck_gl_flops", self._h)
        # what a factorization holds: packed factors + pivots, plus the assembly maps (roughly)
        self.nbytes = 8 * b.call("wck_gl_factor_size", self._h) + 16 * self.nnz
        self.factored = False

    def factor(self, A, piv_tol=1e-14):
        """Factor A (the analysed pattern, CSC entry order) or its .data. Raises PivotError."""
        if not self._h:
            raise RuntimeError("GridLU.factor: released")
        val = A if isinstance(A, np.ndarray) else _csc(A).data
        if val.shape != (self.nnz,):
            raise ValueError(f"GridLU.factor: {val.shape} values for a pattern of {self.nnz}")
        r = self._b.call("wck_gl_factor", self._h, In(val.astype(np.float64, copy=False)), float(piv_tol))
        self.factored = r == -1
        if r >= 0:
            raise PivotError(r, self._b.call("wck_gl_fail_col", self._h))
        if r != -1:
            raise RuntimeError(f"GridLU.factor: internal error {r}")
        return self

    def solve(self, b):
        """x = A \\ b (b: n values, or n x k: column by column)."""
        b = np.asarray(b, dtype=np.float64)
        if b.ndim == 2:
            return np.stack([self.solve(b[:, c]) for c in range(b.shape[1])], axis=1)
        y = np.array(b, dtype=np.float64, copy=True, order="C")
        if y.shape != (self.n,):
            raise ValueError(f"GridLU.solve: {y.shape} right-hand side for n = {self.n}")
        if not self._h:
            raise RuntimeError("GridLU.solve: released (wck.release_all or close)")
        if not self._b.call("wck_gl_solve", self._h, InOut(y)):
            raise RuntimeError("GridLU.solve: not factored")
        return y

    def close(self):
        if self._h:
            self._b.call("wck_gl_free", self._h)
            self._h = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def pattern_key(A):
    """Key of A's sparsity pattern (CSC, sorted): analyses are cached by it."""
    h = hashlib.blake2b(digest_size=16)
    h.update(np.int64(A.shape[0]).tobytes())
    h.update(np.ascontiguousarray(A.indptr, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(A.indices, dtype=np.int32).tobytes())
    return h.digest()


def _entry_keys(A):
    """A's entries (CSC, sorted) as ascending keys col * n + row."""
    n = A.shape[0]
    cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(A.indptr))
    return cols * n + A.indices


def _pattern(keys, n):
    import scipy.sparse as sp
    indptr = np.searchsorted(keys, np.arange(n + 1, dtype=np.int64) * n)
    return sp.csc_matrix((np.zeros(len(keys)), (keys % n).astype(np.int32), indptr), shape=(n, n))


# Every GridSolver's kept analyses share one memory budget (a wasm instance has 4 GB and a
# browser tab often less): past it the least recently used analysis anywhere is dropped from
# the caches. Dropping does not free it under a caller: a factorization factor() handed out
# stays valid while it is referenced, and frees itself when the last reference goes.
BUDGET_BYTES = 192 << 20   # measured: 128 MB cost one extra analysis on a corona run, no time
_lru = {}          # id(entry) -> (solver, entry), least recently used first


def _touch(solver, e):
    _lru.pop(id(e), None)
    _lru[id(e)] = (solver, e)
    used = sum(x["lu"].nbytes for _, x in _lru.values())
    while used > BUDGET_BYTES and len(_lru) > 1:
        s, old = _lru.pop(next(iter(_lru)))
        if old is e:
            _lru[id(e)] = (solver, e)
            continue
        s._drop(old)
        used -= old["lu"].nbytes


def release_all():
    """Drop and free every kept analysis (all their memory back): e.g. between independent runs.
    A factorization still held from before raises on solve() instead of using freed memory."""
    for s, e in list(_lru.values()):
        s._drop(e, free=True)
    _lru.clear()


class GridSolver:
    """Repeated solves on one grid layout -- the TS GridSolver's policy:
    - the analyses of the most recent `kept` patterns are kept;
    - a pattern inside a kept one reuses it (its missing entries factored as
      explicit zeros): scipy drops zeros a Newton step happens to produce, so
      the pattern of a "fixed" Jacobian wanders from step to step. A new pattern
      that only adds a few entries to the last one is analysed as their union
      (at most `grow` x its own size), so the next steps fit inside it;
    - a pattern whose fronts have no pivot falls back to scipy's SuperLU
      (pivots freely).
    Deterministic: the same sequence of matrices makes the same analyses, so a
    native and a wasm run still match bitwise."""

    def __init__(self, cell_i, cell_j, ni, nj, periodic_j=False, kept=8, grow=1.25):
        self.layout = (np.asarray(cell_i, dtype=np.int32), np.asarray(cell_j, dtype=np.int32), int(ni), int(nj),
                       bool(periodic_j))
        self.kept, self.grow = kept, grow
        self._an = []          # [{keys, lu, alias: {pattern hash: scatter index or None}}], most recent last
        self.stats = dict(factorizations=0, analyses=0, fallbacks=0, embedded=0)

    def _use(self, e):
        self._an.pop(next(i for i, x in enumerate(self._an) if x is e))
        self._an.append(e)
        _touch(self, e)

    def _drop(self, e, free=False):
        for i, x in enumerate(self._an):
            if x is e:
                self._an.pop(i)
                break
        _lru.pop(id(e), None)
        if free:
            e["lu"].close()

    def analysis(self, A):
        """(GridLU, scatter) for A: scatter maps A's entries into the analysed pattern (None: the same)."""
        h = pattern_key(A)
        for e in reversed(self._an):
            if h in e["alias"]:
                self._use(e)
                return e["lu"], e["alias"][h]
        keys = _entry_keys(A)
        n = A.shape[0]
        for e in reversed(self._an):
            U = e["keys"]
            if len(U) < len(keys) or e["lu"].n != n:
                continue
            idx = np.searchsorted(U, keys)
            if idx.size and idx[-1] >= len(U):
                continue
            if np.array_equal(U[idx], keys):
                e["alias"][h] = idx
                self.stats["embedded"] += 1
                self._use(e)
                return e["lu"], idx
        last = next((e for e in reversed(self._an) if e["lu"].n == n), None)
        if last is not None:
            U = np.union1d(last["keys"], keys)
            if len(U) <= self.grow * len(keys):
                keys = U
        lu = GridLU(_pattern(keys, n), *self.layout)
        self.stats["analyses"] += 1
        if len(self._an) >= self.kept:
            self._drop(self._an[0])
        idx = None if len(keys) == A.nnz else np.searchsorted(keys, _entry_keys(A))
        e = dict(keys=keys, lu=lu, alias={h: idx})
        self._an.append(e)
        _touch(self, e)
        return lu, idx

    def factor(self, A):
        """A factorization of A with .solve(b): GridLU, or SuperLU after a pivot failure.
        Use it before the next factor() of this solver: a GridLU is the pattern's
        cached one, refactored (or freed) by later calls."""
        A = _csc(A)
        self.stats["factorizations"] += 1
        lu, idx = self.analysis(A)
        if idx is None:
            vals = A.data
        else:
            vals = np.zeros(lu.nnz)
            vals[idx] = A.data
        try:
            return lu.factor(vals)
        except PivotError:
            import scipy.sparse.linalg as spla
            self.stats["fallbacks"] += 1
            return spla.splu(A)

    def solve(self, A, b):
        return self.factor(A).solve(np.asarray(b, dtype=np.float64))
