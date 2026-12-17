"""wck under CPython (native kernels if built, else kernels.wasm through wasmtime). The same
cases under Pyodide must give the same hashes (tests/cases.py run_all; checked with Node's
Pyodide in the README)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wck  # noqa: E402
from cases import CASES, grid_system, run_all  # noqa: E402

# x's sha256 prefix per case, from the wasm kernels under Pyodide (and the native SSE2 / scalar paths)
EXPECTED = {"box": "a1942455bab93704", "tall": "10c62f4e9267d429", "two_per_cell": "5dbc11f532736a05",
            "border": "5f52ec86f67665d6", "ring": "7dc11a3f0550fd86", "ring_wide": "0dc03eb25e2e0095",
            "reach2": "3c7b7ecdc06534e3", "reach2_ring": "7b4330d2fde48a51"}


def test_separator_width_is_the_stencils_reach():
    for name, (res, sha, fronts, sep) in run_all().items():
        assert sep == CASES[name].get("reach", 1), name


def test_cases_solve_and_match_the_wasm_bits():
    for name, (res, sha, fronts, sep) in run_all().items():
        assert res < 1e-13, name
        assert sha == EXPECTED[name], name


def test_wasmtime_gives_the_wasm_bits(monkeypatch):
    """The fallback a fresh clone runs (no native library): the checked-in kernels.wasm under
    wasmtime, whatever backend the rest of this session uses."""
    wck.release_all()
    monkeypatch.setenv("WCK_BACKEND", "wasm")
    monkeypatch.setattr(wck, "_B", None)
    assert wck.backend().kind == "wasm"
    for name, (res, sha, fronts, sep) in run_all().items():
        assert sha == EXPECTED[name], name
    wck.release_all()


@pytest.mark.parametrize("name", list(CASES))
def test_matches_superlu(name):
    import scipy.sparse.linalg as spla
    A, lay, b = grid_system(**CASES[name])
    x = wck.GridLU(A, *lay).factor(A).solve(b)
    np.testing.assert_allclose(x, spla.spsolve(A, b), rtol=1e-9, atol=1e-12)


def test_pivot_failure_raises_and_solver_falls_back():
    A, lay, b = grid_system(ni=8, nj=8, seed=7)
    n = A.shape[0]
    A = A.tolil()
    for u in (0, n - 1):          # unknowns 0 and n-1 only couple to each other, off the diagonal:
        A[u, :] = 0               # 0's column has no entry in its own front's rows
        A[:, u] = 0
    A[0, n - 1] = A[n - 1, 0] = 1.0
    A = A.tocsc()
    with pytest.raises(wck.PivotError):
        wck.GridLU(A, *lay).factor(A)
    gs = wck.GridSolver(*lay)
    x = gs.solve(A, b)
    assert gs.stats["fallbacks"] == 1
    assert np.linalg.norm(A @ x - b) < 1e-10 * np.linalg.norm(b)


def test_subpattern_reuses_the_analysis():
    A, lay, b = grid_system(ni=20, nj=20, seed=8)
    gs = wck.GridSolver(*lay)
    x0 = gs.solve(A, b)
    B = A.tocoo()
    keep = np.ones(B.nnz, bool)
    keep[np.flatnonzero(B.row != B.col)[::7]] = False          # drop some off-diagonal entries
    A2 = sp.csc_matrix((B.data[keep], (B.row[keep], B.col[keep])), shape=A.shape)
    x2 = gs.solve(A2, b)
    assert gs.stats["analyses"] == 1 and gs.stats["embedded"] == 1
    assert np.linalg.norm(A2 @ x2 - b) < 1e-12 * np.linalg.norm(b)
    assert not np.allclose(x0, x2)


def test_memory_budget_drops_least_recent():
    old = wck.BUDGET_BYTES
    try:
        wck.release_all()
        A, lay, b = grid_system(ni=30, nj=30, seed=9)
        gs = wck.GridSolver(*lay)
        lu = gs.factor(A)
        wck.BUDGET_BYTES = lu.nbytes + 1           # room for one
        B = A.copy(); B[0, 899] = 1e-3; B[899, 0] = 1e-3     # a different pattern (far fill: not a union)
        gs.solve(B, b)
        assert len(gs._an) == 1 and len(wck._lru) == 1
        x = gs.solve(A, b)                         # re-analysed, still right
        assert np.linalg.norm(A @ x - b) < 1e-12 * np.linalg.norm(b)
    finally:
        wck.BUDGET_BYTES = old
        wck.release_all()


def test_wide_stencil_separators_cut_the_fill():
    """Two cells' reach on one-cell separators leaves the halves coupled: still exact, but the
    fill grows (StoneLab's SST flow Jacobian: 6x the flops of two-cell separators, 12x on
    the ring_spray cell). Two-cell separators keep it near the five-point stencil's."""
    A, lay, b = grid_system(ni=40, nj=48, per_cell=3, border=1, periodic=True, seed=10, reach=2)
    lu = wck.GridLU(A, *lay)
    assert lu.sep == 2
    x = lu.factor(A).solve(b)
    assert np.linalg.norm(A @ x - b) < 1e-12 * np.linalg.norm(b)
    A1, lay1, _ = grid_system(ni=40, nj=48, per_cell=3, border=1, periodic=True, seed=10)
    assert lu.flops < 10 * wck.GridLU(A1, *lay1).flops     # 7.3x here (9x the couplings per cell)


def test_a_few_far_links_keep_one_cell_separators():
    A, lay, b = grid_system(ni=30, nj=30, seed=11)
    lu0 = wck.GridLU(A, *lay)
    B = A.tolil()
    for u in range(0, 900, 97):                      # a handful of long links (an unknown in a neighbour's slot)
        B[u, (u + 3 * 30 + 2) % 900] = 0.01
    B = B.tocsc()
    lu = wck.GridLU(B, *lay)
    assert lu0.sep == 1 and lu.sep == 1
    x = lu.factor(B).solve(b)
    assert np.linalg.norm(B @ x - b) < 1e-12 * np.linalg.norm(b)


def test_bad_layout_raises_instead_of_reading_out_of_bounds():
    A, (ci, cj, ni, nj, per), b = grid_system(ni=6, nj=7, seed=12)
    with pytest.raises(ValueError):
        wck.GridLU(A, ci[:-1], cj[:-1], ni, nj)               # one cell short
    bad = ci.copy(); bad[5] = ni                                  # a cell off the grid
    with pytest.raises(ValueError):
        wck.GridLU(A, bad, cj, ni, nj)
    bad = cj.copy(); bad[5] = nj
    with pytest.raises(ValueError):
        wck.GridLU(A, ci, bad, ni, nj)


def test_held_factorization_survives_budget_eviction():
    """The memory budget drops an analysis from the caches, never from under a caller: the
    factorization factor() returned stays valid (the use-after-free behind a segfault with a
    wide-stencil SST preconditioner, whose LU alone was past the budget)."""
    old = wck.BUDGET_BYTES
    try:
        wck.release_all()
        A, lay, b = grid_system(ni=30, nj=30, seed=13)
        g1, g2 = wck.GridSolver(*lay), wck.GridSolver(*lay)
        lu = g1.factor(A)
        x0 = lu.solve(b)
        wck.BUDGET_BYTES = 1                               # every new analysis evicts the others
        B, _, _ = grid_system(ni=30, nj=30, seed=14, reach=2)
        g2.factor(B)
        assert not g1._an                                  # evicted from g1's cache ...
        assert np.array_equal(lu.solve(b), x0)             # ... but the held factorization still solves
        wck.BUDGET_BYTES = old
        lu2 = g1.factor(A)                                 # cached again
        wck.release_all()                                  # an explicit release frees it: solve raises
        with pytest.raises(RuntimeError):
            lu2.solve(b)
    finally:
        wck.BUDGET_BYTES = old
        wck.release_all()


def test_threads_give_the_same_bits(monkeypatch):
    """Factor and solve on several threads (independent subtrees, then the big top fronts'
    trailing updates split by rows): bitwise the one-thread result."""
    if wck.backend().kind != "native":
        pytest.skip("threads are native only")
    A, lay, b = grid_system(ni=60, nj=90, per_cell=3, border=1, periodic=True, seed=15, reach=2)
    xs = []
    for t in ("1", "8", "3"):
        monkeypatch.setenv("WCK_THREADS", t)
        xs.append(wck.GridLU(A, *lay).factor(A).solve(b))
    assert np.linalg.norm(A @ xs[0] - b) < 1e-12 * np.linalg.norm(b)
    assert np.array_equal(xs[0], xs[1]) and np.array_equal(xs[0], xs[2])
