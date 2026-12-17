"""Needle and spiked-rod emitters (stonelab.ehd.needle_sdf, ehd_particles.NeedlePlaneCell,
ehd_particles.SpikedRodSection) against exact geometry, a closed-form tip field, and conservation.

  - needle_sdf is the exact signed distance of the round-cone profile (brute force on its boundary).
  - graded_faces(pins=...) puts a face exactly on every pin.
  - A long needle's Laplace tip field approaches the hyperboloid point-plane closed form
    (Eisenberg et al. 1954), and the onset no longer jumps with the coarse spacing (apex pinned).
  - Kaptsov corona of the needle: no current below onset, current rising above it.
  - SpikedRodSection: kernel-trackable shapes, onset linear in onset_scale and rising as rows close up (shielding),
    and every parcel of a short march is accounted for.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from stonelab.ehd import graded_faces, laplace_onset_voltage, needle_sdf, peek_onset_field, solve_corona  # noqa: E402
from stonelab.ehd_particles import NeedlePlaneCell, SpikedRodSection, march_section  # noqa: E402


def _profile(z_tip, rt, rb, L, n=40000):
    """Dense samples of the needle's r-z boundary: shank, tangent cone, tip arc."""
    c1, h = z_tip - L, L - rt
    b = (rb - rt) / h
    a = np.sqrt(1 - b * b)
    # tangent points: base circle at angle, tip circle at the same normal (a, b) in (r, z)
    p_base = np.array([rb * a, c1 + rb * b])
    p_tip = np.array([rt * a, c1 + h + rt * b])
    shank = np.stack([np.full(n, rb), np.linspace(c1 - 5 * rb, c1, n)], 1)
    base_arc_t = np.linspace(0, np.arctan2(b, a), n)
    base_arc = np.stack([rb * np.cos(base_arc_t), c1 + rb * np.sin(base_arc_t)], 1)
    cone = p_base + np.linspace(0, 1, n)[:, None] * (p_tip - p_base)
    tip_t = np.linspace(np.arctan2(b, a), np.pi / 2, n)
    tip = np.stack([rt * np.cos(tip_t), c1 + h + rt * np.sin(tip_t)], 1)
    return np.concatenate([shank, base_arc, cone, tip])


def test_needle_sdf_is_the_exact_distance() -> None:
    z_tip, rt, rb, L = 0.02, 150e-6, 0.6e-3, 0.01
    sdf = needle_sdf(z_tip, rt, rb, L)
    assert sdf(np.array(0.0), np.array(z_tip)) == pytest.approx(0.0, abs=1e-12)
    assert sdf(np.array(0.0), np.array(z_tip - rt)) == pytest.approx(-rt, rel=1e-9)
    bnd = _profile(z_tip, rt, rb, L)
    rng = np.random.default_rng(1)
    r = rng.uniform(0, 3e-3, 400)
    z = rng.uniform(z_tip - L - 1e-3, z_tip + 2e-3, 400)
    d = sdf(r, z)
    brute = np.min(np.hypot(r[:, None] - bnd[None, :, 0], z[:, None] - bnd[None, :, 1]), axis=1)
    assert (d < 0).sum() > 20 and (d > 0).sum() > 20
    assert np.allclose(np.abs(d), brute, atol=2e-7)
    # the shank ends where asked
    s2 = needle_sdf(z_tip, rt, rb, L, z_end=z_tip - L - 1e-3)
    assert np.isinf(s2(np.array(0.0), np.array(z_tip - L - 2e-3)))


def test_graded_faces_pins_are_faces() -> None:
    f = graded_faces(0.0, 0.05, [0.01, 0.03], 1e-4, 2e-3, growth=1.2, pins=[0.0213, 0.03])
    assert np.all(np.diff(f) > 0) and f[0] == 0.0 and f[-1] == 0.05
    for p in (0.0213, 0.03):
        k = np.argmin(np.abs(f - p))
        assert f[k] == p
        assert f[k + 1] - f[k] < 1.5e-4 and f[k] - f[k - 1] < 1.5e-4
    assert np.array_equal(graded_faces(0.0, 0.05, [0.01], 1e-4, 2e-3), graded_faces(0.0, 0.05, [0.01], 1e-4, 2e-3, pins=()))


def test_long_needle_tip_field_approaches_hyperboloid_and_is_grid_stable() -> None:
    from stonelab import corona_onset as co
    d, rt = 0.038, 150e-6
    E_hyp = co.hyperboloid_profile(rt, d).E1[0]                  # V/m per V, exact (Coelho & Debeau 1971)
    V_hyp = peek_onset_field(rt) / E_hyp
    V = {h: NeedlePlaneCell(gap=d, tip_radius=rt, needle_length=0.03, needle_radius=0.6e-3, voltage=-1.0,
                            h_coarse=h).onset_voltage() for h in (2e-3, 3e-3, 4e-3)}
    # a 30 mm needle on a plane is not a hyperboloid (cone half-angle 0.9 deg against the hyperboloid's
    # 3.6 deg asymptote, finite length) but its tip field must be within 10 %
    assert V[2e-3] == pytest.approx(V_hyp, rel=0.10)
    # apex pinned to a face, support resolved: no +-7 % jumps (nor the doubling a coarse cell
    # straddling the support plane gave) with the coarse spacing
    assert max(V.values()) / min(V.values()) < 1.04
    fine = NeedlePlaneCell(gap=d, tip_radius=rt, needle_length=0.03, needle_radius=0.6e-3, voltage=-1.0,
                           tip_cells=16).onset_voltage()
    assert V[2e-3] == pytest.approx(fine, rel=0.01)


def test_needle_corona_switches_on_at_onset() -> None:
    kw = dict(gap=0.02, tip_radius=150e-6, needle_length=0.01, needle_radius=0.6e-3, support_radius=0.008,
              h_coarse=2e-3, R_cell=0.05)
    V_on = NeedlePlaneCell(voltage=-1.0, **kw).onset_voltage()
    assert NeedlePlaneCell(voltage=-1.0, onset_scale=1.3, **kw).onset_voltage() == pytest.approx(1.3 * V_on, rel=1e-9)
    I = []
    for f in (0.9, 1.5, 2.5):
        s = solve_corona(NeedlePlaneCell(voltage=-f * V_on, **kw).build()[1], 2e-4, -1)
        assert s.converged
        I.append(abs(s.current_emitted))
    assert I[0] == 0.0
    assert 0 < I[1] < I[2]


def _rod(**kw):
    base = dict(R=0.05, rod_radius=0.004, tip_radius_from_axis=0.014, tip_radius=150e-6, period=0.021,
                n_periods=2, voltage=-1.0, edge_cells=8)
    base.update(kw)
    return SpikedRodSection(**base)


def test_spiked_rod_section_geometry_and_onset() -> None:
    g, es = _rod().build()
    assert [c.name for c in es.conductors] == ["spike_row", "rod"]
    assert all(hasattr(c.sdf, "kernel") for c in es.conductors)   # tracked by the compiled kernel
    assert g.periodic_z
    V_on = laplace_onset_voltage(es)
    assert laplace_onset_voltage(_rod(onset_scale=0.4).build()[1]) == pytest.approx(0.4 * V_on, rel=1e-9)
    # rows closer together shield each other's edges: the onset rises as the pitch falls
    assert laplace_onset_voltage(_rod(period=0.042).build()[1]) < V_on < laplace_onset_voltage(_rod(period=0.01).build()[1])
    with pytest.raises(ValueError):
        _rod(rod_radius=0.0139).build()


def test_spiked_rod_march_accounts_for_every_drop() -> None:
    sec = _rod(onset_scale=0.35, voltage=-16e3)
    radii = np.array([1e-6, 3e-6])
    n = 1e-5 / (1000 * 4 / 3 * np.pi * radii ** 3)
    r = march_section(sec, -1, 1.0, radii, n, n_per_class=60, seed=3)
    total = r.collected_frac + r.emitter_frac + r.escaped_frac + r.fell_back_frac
    assert np.allclose(total, 1.0, atol=1e-9)
    assert abs(r.current_no_mist) > 0
    assert np.all(r.collected_frac > 0)
