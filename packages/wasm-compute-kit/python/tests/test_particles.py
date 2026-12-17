"""wck.particles: chunked runs give the same bits on any number of threads."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wck import particles  # noqa: E402


def _case(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    nr, nz, R, L = 24, 30, 0.05, 0.04
    rf = np.linspace(0, R, nr + 1) ** 1.0
    zf = np.linspace(0, L, nz + 1)
    rc, zc = 0.5 * (rf[1:] + rf[:-1]), 0.5 * (zf[1:] + zf[:-1])
    Er = 2e5 * (rc[:, None] / R) * np.ones((1, nz)) + 1e4 * rng.standard_normal((nr, nz))
    Ez = 1e4 * rng.standard_normal((nr, nz))
    n_ion = np.full((nr, nz), 1e14)
    gas = (np.zeros((nr, nz)), np.full((nr, nz), 2.0))
    cond = [("disc", L / 2, 0.025, 5e-4)]
    r = rng.uniform(0, 0.99 * R, n)
    a = rng.choice([2e-6, 5e-6, 1e-5], n)
    return dict(rf=rf, zf=zf, rc=rc, zc=zc, periodic=True, Er=Er, Ez=Ez, E=np.hypot(Er, Ez), n_ion=n_ion, gas=gas,
                conductors=cond, r=r, q=np.zeros(n), a=a, w=np.full(n, 1.0 / n), cls=(a > 3e-6).astype(int) + (a > 6e-6),
                mobility=2e-4, s=1.0, dt_max=0.005, cfl=0.4, settle=True, U_max=2.4, R=R, u_star=0.1, max_steps=20000,
                n_classes=3, seed=1234)


def test_thread_count_does_not_change_the_bits(monkeypatch):
    c = _case()
    monkeypatch.setenv("WCK_THREADS", "1")
    a = particles.ehd_track(**c)
    monkeypatch.setenv("WCK_THREADS", "6")
    b = particles.ehd_track(**c)
    for k in ("r", "q", "state", "wall", "emit", "rho_acc", "ion_acc"):
        assert np.array_equal(a[k], b[k]), k
    assert a["state"].min() >= 0 and (a["state"] > 0).mean() > 0.99
    assert a["wall"].sum() > 0


def _inertial_case():
    c = _case(n=1500)
    n = len(c["r"])
    c.update(v=np.full((n, 3), np.nan), wf=np.zeros((n, 3)), rho_p=998.0)
    return c


def test_wall_pdf_off_is_the_gaussian_model_and_on_is_thread_invariant(monkeypatch):
    c = _inertial_case()
    base = particles.ehd_track_inertial(**c)
    off = particles.ehd_track_inertial(**c, wall_pdf=False)
    monkeypatch.setenv("WCK_THREADS", "1")
    on1 = particles.ehd_track_inertial(**c, wall_pdf=True)
    monkeypatch.setenv("WCK_THREADS", "6")
    on6 = particles.ehd_track_inertial(**c, wall_pdf=True)
    for k in ("r", "q", "v", "wf", "state", "wall", "emit", "rho_acc", "ion_acc"):
        assert np.array_equal(base[k], off[k]), k
        assert np.array_equal(on1[k], on6[k]), k
    assert not np.array_equal(base["wf"], on1["wf"])     # the near-wall parcels see the DNS PDF
    assert on1["state"].min() >= 0 and (on1["state"] > 0).mean() > 0.99
