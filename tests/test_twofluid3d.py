"""stonelab.twofluid3d: the 3D GPU port of the two-fluid method (Wretborn, Stomakhin & Batty
2026). Same checks as tests/test_twofluid.py, in 3D: exact rasterized volume, the MG-PCG
pressure solve against a direct solve at a 1000:1 coefficient contrast, a still pool, a lone
sub-grid droplet reaching the closure's terminal slip, and virtual mass leaving a steady
bubble slip unchanged. Runs in float64 (on the GPU if there is one)."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

torch = pytest.importorskip("torch")

from stonelab.twofluid3d import (  # noqa: E402
    Params3D, Poisson, TwoFluid3D, c2f, default_device, terminal_velocity, weights,
)

DEV = default_device()
F64 = torch.float64
MU_AIR, RHO_AIR, RHO_W = 1.81e-5, 1.204, 998.0


@pytest.mark.parametrize("V_over_h3", [1e-4, 0.125, 1.0, 3.7])
def test_rasterized_volume_is_exact_for_any_particle_size(V_over_h3):
    h, n = 0.1, 12
    g = torch.Generator(device=DEV).manual_seed(2)
    x = torch.rand((60, 3), generator=g, device=DEV, dtype=F64) * n * h
    V = torch.full((60,), V_over_h3 * h ** 3, device=DEV, dtype=F64)
    idx, w = weights(x, V, h, (n, n, n), (0.5, 0.5, 0.5), fold=True)
    phi = torch.zeros(n ** 3, device=DEV, dtype=F64).index_add_(0, idx.reshape(-1), (w * V[:, None]).reshape(-1))
    assert abs(float(phi.sum() / V.sum()) - 1) < 1e-12


def test_mgpcg_matches_a_direct_solve_at_high_contrast():
    rng = np.random.default_rng(3)
    nx, ny, nz = 16, 24, 8
    blob = rng.uniform(size=(nx, ny, nz)) < 0.5            # water (beta ~ 1/1000) vs air (~1/1.2)
    beta_c = np.where(blob, 1e-3, 1 / 1.2)
    c = []
    for a in range(3):
        f = c2f(torch.tensor(beta_c, device=DEV, dtype=F64), a)
        f.narrow(a, 0, 1).zero_()                           # wall below / left / back
        if a != 1:
            f.narrow(a, f.shape[a] - 1, 1).zero_()          # walls; y+ stays open (Dirichlet)
        c.append(f)
    P = Poisson(c)
    b = torch.tensor(rng.normal(size=(nx, ny, nz)), device=DEV, dtype=F64)
    x = P.solve(b, rtol=1e-10, maxit=300)
    assert P.iters < 60
    # direct: assemble the same operator with scipy
    n = nx * ny * nz
    idx = np.arange(n).reshape(nx, ny, nz)
    cc = [t.cpu().numpy() for t in c]
    D = sum(cc[a].take(range(cc[a].shape[a] - 1), axis=a) + cc[a].take(range(1, cc[a].shape[a]), axis=a)
            for a in range(3))
    rows, colz, vals = [idx.ravel()], [idx.ravel()], [D.ravel()]
    for a in range(3):
        m = idx.shape[a] - 1
        i0, i1 = idx.take(range(m), axis=a), idx.take(range(1, m + 1), axis=a)
        ci = cc[a].take(range(1, m + 1), axis=a)
        rows += [i0.ravel(), i1.ravel()]
        colz += [i1.ravel(), i0.ravel()]
        vals += [-ci.ravel(), -ci.ravel()]
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(colz))), shape=(n, n))
    xd = spla.spsolve(A.tocsc(), b.cpu().numpy().ravel())
    assert np.abs(x.cpu().numpy().ravel() - xd).max() < 1e-7 * np.abs(xd).max()


def test_still_pool_stays_still_and_keeps_its_volume():
    s = TwoFluid3D(16, 16, 16, 0.02, Params3D(rtol=1e-10), device=DEV, dtype=F64)
    s.fill_box((0, 0, 0), (0.32, 0.12, 0.32), per_cell=2, jitter=0.3)
    V0 = float(s.P.V.sum())
    while s.t < 0.5:
        s.step()
        assert s.divergence() < 1e-6
    assert float(s.P.V.sum()) == V0
    assert float(s.P.v.abs().max()) < 0.05
    assert s.ambient_speed() < 0.05
    assert float(s.P.x[:, 1].max()) < 0.12 + 0.02


def _fall(d_mm, law="paper", open_sides="y+", T=2.5, rho_s=RHO_W, rho_a=RHO_AIR, mu=MU_AIR, psi_VM=0.5,
          h=0.2, ny=60, y0=11.5):
    s = TwoFluid3D(6, ny, 6, h, Params3D(rho_s=rho_s, rho_a=rho_a, mu_a=mu, drag=law, psi_VM=psi_VM,
                                        dt_max=0.01, open_sides=open_sides, rtol=1e-10),
                   device=DEV, dtype=F64)
    r = d_mm / 2000
    s.P.append(torch.tensor([[3 * h, y0, 3 * h]], dtype=F64), torch.zeros(1, 3, dtype=F64), 1e-4 * h ** 3, r)
    while s.t < T:
        s.step()
    return float(s.slip_at_particles()[0, 1]), terminal_velocity(r, rho_s, rho_a, mu, law=law)


@pytest.mark.parametrize("d_mm,law", [(0.2, "paper"), (1.0, "paper"), (1.0, "schiller_naumann")])
def test_lone_droplet_reaches_the_closure_terminal_slip(d_mm, law):
    slip, ref = _fall(d_mm, law)
    assert abs(-slip / ref - 1) < 0.02


def test_open_sides_hold_hydrostatic_air():
    slip, ref = _fall(0.5, open_sides="x-x+y-y+z-z+")
    assert abs(-slip / ref - 1) < 0.02


def test_virtual_mass_does_not_change_a_steady_slip():
    out = []
    for vm in (0.0, 0.5):
        slip, ref = _fall(1.0, rho_s=1.2, rho_a=1000.0, mu=1e-3, psi_VM=vm, T=1.0, h=0.02, y0=0.1)
        out.append(slip)
    assert abs(out[0] / ref - 1) < 0.01
    assert abs(out[1] / ref - 1) < 0.01


@pytest.mark.skipif(not __import__("os").environ.get("STONELAB_SLOW"), reason="minutes on a GPU; STONELAB_SLOW=1")
def test_dambreak_front_against_martin_moyce():
    """Square-column collapse, 16 cells per column width, vs Martin & Moyce (1952) Table 1:
    front arrival times within 0.1 of T = t sqrt(g/a), 0.06 RMS after the authors' alignment."""
    from stonelab.benchmarks.twofluid3d import dambreak
    r = dambreak(16, device=DEV)
    assert r["max_raw"] < 0.1
    assert r["rms_aligned"] < 0.06
