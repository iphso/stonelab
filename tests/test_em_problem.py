from __future__ import annotations

import json

import numpy as np
import pytest

from stonelab.em import (
    PEC,
    VACUUM,
    Box,
    Cylinder,
    Domain,
    Eigenmodes,
    Material,
    Problem,
    Resolution,
    SampleGrid,
    Solid,
)
from stonelab.em.validation import validation_cases

BOX = Box((0.0, 0.0, 0.0), (0.1, 0.06, 0.08))
RES = Resolution(fdtd_cell=2e-3, fem_element=1e-2)
GLASS = Material("glass", permittivity=4.0)
WATER = Material("water", permittivity=80.0, conductivity=0.05)


def _problem(**kw):
    return Problem("p", Domain(BOX), Eigenmodes(1e9, 3e9), RES, **kw)


@pytest.mark.parametrize("problem", validation_cases(), ids=lambda p: p.name)
def test_json_round_trip(problem, tmp_path):
    path = problem.save(tmp_path / "case.json")
    json.loads(path.read_text())
    assert Problem.load(path) == problem


def test_round_trip_with_every_shape_and_boundary(tmp_path):
    p = Problem(
        "mixed",
        Domain(BOX, boundaries={"x_min": "pec", "x_max": "absorbing", "y_min": "pmc", "y_max": "pmc", "z_min": "pec", "z_max": "absorbing"}),
        Eigenmodes(1e9, 3e9, sample=SampleGrid.covering(BOX, (4, 3, 5)), duration=1e-7),
        RES,
        solids=(Solid(Cylinder((0.05, 0.03, 0.04), 0.01, 0.02, axis="y"), WATER), Solid(Box((0, 0, 0), (0.01, 0.01, 0.01)), PEC)),
        reference_frequency=2e9,
    )
    assert Problem.load(p.save(tmp_path / "c.json")) == p


def test_later_solids_paint_over_earlier_ones():
    grid = SampleGrid.covering(BOX, (8, 6, 10))
    p = _problem(solids=(Solid(Box((0, 0, 0), (0.1, 0.06, 0.04)), GLASS), Solid(Box((0, 0, 0), (0.05, 0.06, 0.08)), WATER)))
    eps = p.property_field(grid, "permittivity")
    assert eps.shape == grid.shape
    X, _, Z = grid.mesh()
    assert np.all(eps[X < 0.05] == 80.0)
    assert np.all(eps[(X > 0.05) & (Z < 0.04)] == 4.0)
    assert np.all(eps[(X > 0.05) & (Z > 0.04)] == 1.0)


def test_effective_conductivity_adds_dielectric_loss_at_reference_frequency():
    m = Material("lossy", permittivity=2.0, conductivity=0.01, loss_tangent=1e-3)
    assert m.effective_conductivity(1e9) == pytest.approx(0.01 + 2 * np.pi * 1e9 * 8.8541878188e-12 * 2.0 * 1e-3)
    p = _problem(solids=(Solid(BOX, m),), reference_frequency=1e9)
    grid = SampleGrid.covering(BOX, (2, 2, 2))
    np.testing.assert_allclose(p.property_field(grid, "effective_conductivity"), m.effective_conductivity(1e9))


def test_homogeneous_detection():
    assert _problem().homogeneous == VACUUM
    assert _problem(solids=(Solid(BOX, GLASS),)).homogeneous == GLASS
    assert _problem(solids=(Solid(Box((0, 0, 0), (0.2, 0.2, 0.2)), GLASS),)).homogeneous == GLASS
    assert _problem(solids=(Solid(Box((0, 0, 0), (0.05, 0.06, 0.08)), GLASS),)).homogeneous is None
    assert _problem(solids=(Solid(BOX, GLASS), Solid(Box((0, 0, 0), (0.01, 0.01, 0.01)), WATER))).homogeneous is None


def test_sample_grid_points_follow_zyx_array_order():
    grid = SampleGrid((0, 0, 0), (1.0, 2.0, 3.0), (2, 3, 4))
    pts = grid.points()
    assert pts.shape == (24, 3)
    # C order of (nz, ny, nx): x varies fastest
    np.testing.assert_allclose(pts[0], [0.5, 1.0, 1.5])
    np.testing.assert_allclose(pts[1], [1.5, 1.0, 1.5])
    np.testing.assert_allclose(pts[4], [0.5, 3.0, 1.5])
    np.testing.assert_allclose(pts[12], [0.5, 1.0, 4.5])


@pytest.mark.parametrize(
    "build,message",
    [
        (lambda: Box((0, 0, 0), (1, 0, 1)), "must exceed"),
        (lambda: Material("m", permittivity=-1), "positive"),
        (lambda: Domain(BOX, boundaries={"x_min": "pec"}), "six faces"),
        (lambda: Domain(BOX, background=PEC), "background"),
        (lambda: Eigenmodes(3e9, 1e9), "f_min < f_max"),
        (lambda: Problem("p", Domain(BOX), Eigenmodes(1e9, 2e9, sample=SampleGrid((0, 0, 0), (1, 1, 1), (1, 1, 1))), RES), "inside"),
    ],
)
def test_invalid_input_is_rejected(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_two_different_materials_cannot_share_a_name():
    p = _problem(solids=(Solid(BOX, GLASS), Solid(BOX, Material("glass", permittivity=5.0))))
    with pytest.raises(ValueError, match="both named"):
        _ = p.materials
