"""The closed forms everything else is scored against: checked against Maxwell's equations
themselves (boundary conditions, divergence, energy) and against Palace's own v0.18.1
regression output for its cylindrical cavity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from stonelab.em import C0, VACUUM, Box, Material, SampleGrid
from stonelab.em.backends.palace import read_eig_csv
from stonelab.em.reference import (
    CavityMode,
    cavity_q,
    complex_frequency,
    cylindrical_cavity_modes,
    rectangular_cavity_field,
    rectangular_cavity_modes,
    rectangular_mode_energy_integral,
)

FIXTURES = Path(__file__).parent / "fixtures" / "palace"
SIZE = (0.10, 0.06, 0.08)


def test_te101_matches_textbook_formula():
    modes = rectangular_cavity_modes(SIZE, VACUUM, 3e9)
    te101 = next(m for m in modes if m.family == "TE" and m.indices == (1, 0, 1))
    a, _, d = SIZE
    assert te101.frequency == pytest.approx(0.5 * C0 * math.sqrt(1 / a**2 + 1 / d**2), rel=1e-12)
    assert modes[0] == te101  # the fundamental of a box with b smallest
    assert math.isinf(te101.q)


def test_dielectric_fill_scales_every_frequency_by_one_over_sqrt_eps():
    empty = rectangular_cavity_modes(SIZE, VACUUM, 6e9)
    filled = rectangular_cavity_modes(SIZE, Material("d", permittivity=4.0), 3e9)
    assert [m.indices for m in filled] == [m.indices for m in empty if m.frequency <= 6e9][: len(filled)]
    np.testing.assert_allclose([m.frequency for m in filled], [m.frequency / 2 for m in empty[: len(filled)]], rtol=1e-12)


def test_te_and_tm_with_all_indices_nonzero_are_degenerate():
    modes = rectangular_cavity_modes(SIZE, VACUUM, 6e9)
    pairs = {}
    for m in modes:
        if min(m.indices) >= 1:
            pairs.setdefault(m.indices, []).append(m)
    assert pairs and all(len(p) == 2 and p[0].frequency == p[1].frequency for p in pairs.values())


def test_loss_tangent_q_matches_palace_regression():
    """Palace's cylinder cavity_pec case: eps_r 2.08, tan(delta) 4e-4, reference Q 2500.000146
    (constant tan(delta), so every mode has the same Q)."""
    material = Material("ptfe", permittivity=2.08, loss_tangent=4e-4)
    q = cavity_q(2.9e9, material)
    assert q == pytest.approx((1 + math.sqrt(1 + 4e-4**2)) / (2 * 4e-4), rel=1e-12)
    for row in read_eig_csv(FIXTURES / "cavity_pec-eig.csv"):
        assert row["q"] == pytest.approx(q, rel=1e-7)


def test_conductivity_q_is_omega_eps_over_sigma_for_small_loss():
    material = Material("c", permittivity=2.0, conductivity=1e-3)
    q = cavity_q(2e9, material)
    # first order in 1/Q; the exact root differs by ~1/(8 Q^2)
    assert q == pytest.approx(2 * math.pi * 2e9 * 8.8541878188e-12 * 2.0 / 1e-3, rel=1e-5)
    f = complex_frequency(2e9, material)
    assert f.imag > 0  # e^{j omega t}: decays


def test_cylinder_frequencies_match_palace_regression():
    """Palace's own cylindrical cavity (a = 2.74 cm, d = 2a, eps_r 2.08): the closed form and
    Palace's v0.18.1 regression eigenfrequencies agree to its mesh's discretization error."""
    material = Material("ptfe", permittivity=2.08, loss_tangent=4e-4)
    exact = cylindrical_cavity_modes(0.0274, 0.0548, material, 4.5e9)
    palace = [row["frequency"] for row in read_eig_csv(FIXTURES / "cavity_pec-eig.csv")]
    # TM010, then the TE111 pair (the mesh splits the degeneracy slightly)
    assert exact[0].family == "TM" and exact[0].indices == (0, 1, 0)
    assert exact[1].family == "TE" and exact[1].indices == (1, 1, 1)
    assert palace[0] == pytest.approx(exact[0].frequency, rel=1e-3)
    assert palace[1] == pytest.approx(exact[1].frequency, rel=1e-3)
    assert palace[2] == pytest.approx(exact[1].frequency, rel=1e-3)


@pytest.mark.parametrize("family,indices", [("TE", (1, 0, 1)), ("TE", (2, 1, 1)), ("TM", (1, 1, 0)), ("TM", (1, 2, 1))])
def test_fields_satisfy_pec_walls_divergence_and_energy(family, indices):
    box = Box((0.0, 0.0, 0.0), SIZE)
    mode = CavityMode(family, indices, 0.0, math.inf)  # type: ignore[arg-type]
    grid = SampleGrid.covering(box, (64, 48, 80))
    ez, ey, ex = rectangular_cavity_field(mode, box.lo, box.size, grid).real

    # tangential E vanishes on each wall: half a cell in, it is at most sin(k h / 2) of its peak
    k = [i * math.pi / s for i, s in zip(indices[::-1], SIZE[::-1])]  # along z, y, x
    for comp, axes in ((ex, (0, 1)), (ey, (0, 2)), (ez, (1, 2))):  # (z, y, x) array axes normal to walls
        peak = np.max(np.abs(comp)) or 1.0
        for ax in axes:
            edge = np.take(comp, [0, -1], axis=ax)
            bound = math.sin(k[ax] * grid.spacing[::-1][ax] / 2)
            assert np.max(np.abs(edge)) <= 1.01 * bound * peak

    dx, dy, dz = grid.spacing
    div = np.gradient(ex, dx, axis=2) + np.gradient(ey, dy, axis=1) + np.gradient(ez, dz, axis=0)
    scale = max(np.max(np.abs(c)) for c in (ex, ey, ez)) * math.pi / min(SIZE)
    assert np.max(np.abs(div[2:-2, 2:-2, 2:-2])) < 1e-2 * scale

    quadrature = np.sum(ex**2 + ey**2 + ez**2) * grid.cell_volume
    assert quadrature == pytest.approx(rectangular_mode_energy_integral(mode, SIZE), rel=1e-6)
