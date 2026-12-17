"""stonelab.twofluid: two-fluid multi-scale immiscible flow (Wretborn, Stomakhin & Batty 2026).

Verified: the per-face coupled solve conserves momentum and the projection makes the mixture
flux divergence-free; rasterization is exact in volume for any particle size; a still pool
stays still and keeps its volume. Validated: a lone sub-grid droplet (and bubble) reaches the
closure's analytic terminal slip, and that closure is compared with Gunn & Kinzer's (1949)
measured terminal speeds of water drops in air."""
import warnings

import numpy as np
import pytest

from stonelab.twofluid import (
    GUNN_KINZER, Params, TwoFluid2D, face_solve, terminal_velocity, weights,
)

warnings.filterwarnings("ignore", message=".*SuperLU.*")
MU_AIR, RHO_AIR, RHO_W = 1.81e-5, 1.204, 998.0


def test_face_solve_conserves_momentum_and_drives_slip_to_zero():
    rng = np.random.default_rng(1)
    phs = rng.uniform(0, 1, 50)
    ms, ma = phs * 1000, (1 - phs) * 1.2
    uts, uta = rng.normal(size=50), rng.normal(size=50)
    for K in (0.0, 1.0, 1e9):
        As, Aa, Bs, Ba, beta = face_solve(ms, ma, phs, 1 - phs, K, uts, uta)
        # with Gp = 0 the exchange is internal: total momentum unchanged
        assert np.allclose(ms * As + ma * Aa, ms * uts + ma * uta)
        assert (beta > 0).all()
    # strong coupling locks the phases together (the Strubelj no-slip limit)
    As, Aa, *_ = face_solve(ms, ma, phs, 1 - phs, 1e12, uts, uta)
    assert np.abs(As - Aa).max() < 1e-6


@pytest.mark.parametrize("V_over_h2", [1e-4, 0.25, 1.0, 3.7])
def test_rasterized_volume_is_exact_for_any_particle_size(V_over_h2):
    h, n = 0.1, 20
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, n * h, (40, 2))  # includes particles whose support crosses walls
    V = np.full(40, V_over_h2 * h * h)
    idx, w = weights(x, V, h, (n, n), (0.5, 0.5), fold=True)
    phi = np.bincount(idx.ravel(), (w * V[:, None]).ravel(), minlength=n * n)
    assert np.isclose(phi.sum(), V.sum(), rtol=1e-12)


def test_still_pool_stays_still_and_keeps_its_volume():
    s = TwoFluid2D(32, 32, 0.01)
    s.fill_box(0, 0.32, 0, 0.12, per_cell=2, jitter=0.3)
    V0 = s.P.V.sum()
    while s.t < 1.0:
        s.step()
        assert s.divergence() < 1e-9
    assert s.P.V.sum() == V0
    assert np.abs(s.P.v).max() < 0.05          # spurious currents from the jittered seeding
    assert s.ambient_speed() < 0.05
    assert s.P.x[:, 1].max() < 0.12 + 0.02     # the surface has not risen or sprayed


def _fall(d_mm, law="paper", psi_VM=0.5, T=2.5, open_sides="t"):
    h = 0.2
    s = TwoFluid2D(6, 60, h, Params(rho_s=RHO_W, rho_a=RHO_AIR, mu_a=MU_AIR, drag=law,
                                    psi_VM=psi_VM, dt_max=0.01, open_sides=open_sides))
    r = d_mm / 2000
    s.P.append(np.array([[0.6, 11.5]]), np.zeros((1, 2)), 1e-4 * h * h, r)
    while s.t < T:
        s.step()
    return -s.slip_at_particles()[0, 1], terminal_velocity(r, RHO_W, RHO_AIR, MU_AIR, law=law)


@pytest.mark.parametrize("d_mm,law", [(0.2, "paper"), (1.0, "paper"), (1.0, "schiller_naumann")])
def test_lone_droplet_reaches_the_closure_terminal_slip(d_mm, law):
    slip, ref = _fall(d_mm, law)
    assert abs(slip / ref - 1) < 0.02


def test_open_sides_hold_hydrostatic_air():
    """With every side open (ghost pressures on the ambient hydrostatic profile), a falling
    droplet sees the same slip as in the closed box."""
    slip, ref = _fall(0.5, open_sides="lrbt")
    assert abs(slip / ref - 1) < 0.02


def test_virtual_mass_does_not_change_a_steady_slip():
    """The explicit half of VM must cancel the implicit half at steady slip (sign check)."""
    h = 0.02
    out = []
    for vm in (0.0, 0.5):
        s = TwoFluid2D(6, 60, h, Params(rho_s=1.2, rho_a=1000.0, mu_a=1e-3, psi_VM=vm, dt_max=0.005))
        s.P.append(np.array([[0.06, 0.1]]), np.zeros((1, 2)), 1e-4 * h * h, 0.5e-3)
        while s.t < 1.0:
            s.step()
        out.append(s.slip_at_particles()[0, 1])
    ref = terminal_velocity(0.5e-3, 1.2, 1000.0, 1e-3)
    assert abs(out[0] / ref - 1) < 0.01
    assert abs(out[1] / ref - 1) < 0.01


def test_closure_against_gunn_kinzer():
    """Measured terminal speeds of water drops in air (Gunn & Kinzer 1949). The paper's
    quadratic term (C_d = 1) holds for spray and is slow for millimetre drops;
    Schiller-Naumann holds up to 2 mm (beyond that, drops flatten)."""
    d, v = GUNN_KINZER[:, 0], GUNN_KINZER[:, 1]
    paper = np.array([terminal_velocity(x / 2000, RHO_W, RHO_AIR, MU_AIR) for x in d]) / v - 1
    sn = np.array([terminal_velocity(x / 2000, RHO_W, RHO_AIR, MU_AIR, law="schiller_naumann")
                   for x in d]) / v - 1
    assert np.abs(paper[d <= 0.6]).max() < 0.15
    assert (paper[d >= 0.8] < -0.15).all()
    assert np.abs(sn[(d >= 0.1) & (d <= 2.0)]).max() < 0.09
