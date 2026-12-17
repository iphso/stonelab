"""The Palace adapter without Palace: meshes (gmsh), configs validated against Palace v0.18.1's
own JSON schema, and its CSV outputs parsed from v0.18.1 regression files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from stonelab.em import (
    PEC,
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
from stonelab.em.backends.palace import (
    BOUNDARY_ATTRIBUTES,
    PalaceBackend,
    PalaceSettings,
    palace_config,
    read_eig_csv,
    read_probe_csv,
)
from stonelab.em.validation import validation_cases

gmsh = pytest.importorskip("gmsh")
jsonschema = pytest.importorskip("jsonschema")

FIXTURES = Path(__file__).parent / "fixtures" / "palace"
SCHEMA = json.loads((FIXTURES / "config-schema.json").read_text())
BOX = Box((0.0, 0.0, 0.0), (0.10, 0.06, 0.08))
RES = Resolution(fdtd_cell=2e-3, fem_element=2e-2, fem_order=2)


def _mesh_groups(path: Path) -> tuple[dict[tuple[int, int], str], int]:
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))
        groups = {(d, t): gmsh.model.getPhysicalName(d, t) for d, t in gmsh.model.getPhysicalGroups()}
        _, tets, _ = gmsh.model.mesh.getElements(3)
        return groups, sum(len(t) for t in tets)
    finally:
        gmsh.finalize()


@pytest.mark.parametrize("problem", validation_cases(), ids=lambda p: p.name)
def test_validation_cases_mesh_and_validate_against_palace_schema(problem, tmp_path):
    config = PalaceBackend(PalaceSettings()).prepare(problem, tmp_path)
    jsonschema.validate(config, SCHEMA)
    groups, tets = _mesh_groups(tmp_path / "mesh.msh")
    assert tets > 0
    assert groups[(2, BOUNDARY_ATTRIBUTES["pec"])] == "pec"
    volumes = {t for d, t in groups if d == 3}
    assert volumes == {m["Attributes"][0] for m in config["Domains"]["Materials"]}
    assert config["Model"]["L0"] == 1.0  # metres; Palace's default is micrometres


def test_overlapping_solids_pec_insert_and_mixed_boundaries(tmp_path):
    problem = Problem(
        "mixed",
        Domain(BOX, boundaries={"x_min": "pec", "x_max": "absorbing", "y_min": "pmc", "y_max": "pmc", "z_min": "pec", "z_max": "pec"}),
        Eigenmodes(1e9, 4e9),
        RES,
        solids=(
            Solid(Box((0.0, 0.0, 0.0), (0.05, 0.06, 0.04)), Material("glass", permittivity=4.0)),
            Solid(Cylinder((0.05, 0.03, 0.04), 0.01, 0.03, axis="z"), Material("water", permittivity=80.0, conductivity=0.05)),
            Solid(Box((0.08, 0.02, 0.05), (0.09, 0.04, 0.07)), PEC),
        ),
    )
    config = PalaceBackend(PalaceSettings()).prepare(problem, tmp_path)
    jsonschema.validate(config, SCHEMA)
    groups, _ = _mesh_groups(tmp_path / "mesh.msh")
    assert {name for (d, _), name in groups.items() if d == 2} == {"pec", "pmc", "absorbing"}
    assert {name for (d, _), name in groups.items() if d == 3} == {"vacuum", "glass", "water"}
    water = next(m for m in config["Domains"]["Materials"] if m["Permittivity"] == 80.0)
    assert water["Conductivity"] == 0.05
    assert config["Boundaries"]["Absorbing"] == {"Attributes": [3], "Order": 1}
    assert all(m["Attributes"] != [4] for m in config["Domains"]["Materials"])  # PEC is not a domain


def test_probes_follow_the_sample_grid(tmp_path):
    sample = SampleGrid.covering(BOX, (2, 3, 4))
    problem = Problem("p", Domain(BOX), Eigenmodes(1e9, 4e9, sample=sample), RES)
    config = palace_config(problem, tmp_path / "mesh.msh", {"pec": [1]}, PalaceSettings(device="CPU"))
    probes = config["Domains"]["Postprocessing"]["Probe"]
    assert [p["Index"] for p in probes] == list(range(1, 25))
    np.testing.assert_allclose([p["Center"] for p in probes], sample.points())
    assert config["Solver"]["Device"] == "CPU" and "Backend" not in config["Solver"]
    gpu = palace_config(problem, tmp_path / "mesh.msh", {"pec": [1]}, PalaceSettings())
    # Palace's GPU default (/gpu/cuda/magma) is not in the AICR build
    assert gpu["Solver"]["Device"] == "GPU" and gpu["Solver"]["Backend"] == "/gpu/cuda/shared"
    assert config["Solver"]["Eigenmode"]["Target"] == pytest.approx(1.0)  # GHz


def test_read_eig_csv_regression_file():
    rows = read_eig_csv(FIXTURES / "cavity_pec-eig.csv")
    assert rows[0]["m"] == 1
    assert rows[0]["frequency"] == pytest.approx(2.904769618774e9)
    assert rows[0]["q"] == pytest.approx(2500.000146549, rel=1e-9)


def test_read_probe_csv_real_and_complex_files():
    real = read_probe_csv(FIXTURES / "spheres-probe-E.csv")
    first = real[1]
    assert first.shape[1] == 3
    assert first[0, 0] == pytest.approx(2.337300901858e3)
    assert np.all(first.imag == 0)
    cplx = read_probe_csv(FIXTURES / "cpw-lumped_adaptive-probe-E.csv")
    row = next(iter(cplx.values()))
    assert np.any(row.imag != 0)


def test_collect_maps_probes_back_onto_the_grid(tmp_path):
    sample = SampleGrid.covering(BOX, (2, 2, 3))
    problem = Problem("p", Domain(BOX), Eigenmodes(1e9, 4e9, n_modes=2, sample=sample), RES)
    post = tmp_path / "postpro"
    post.mkdir()
    (post / "eig.csv").write_text(
        "m, Re{f} (GHz), Im{f} (GHz), Q, Error (Bkwd.), Error (Abs.)\n"
        "1, 2.4, 0.0012, 1000, 1e-12, 1e-11\n2, 2.9, 0.0, 0, 1e-12, 1e-11\n"
    )
    n = sample.size
    header = ["m"] + [f"{p}{{E_{c}[{k}]}} (V/m)" for k in range(1, n + 1) for c in "xyz" for p in ("Re", "Im")]
    rows = []
    for m in (1, 2):
        vals = [m]
        for k in range(1, n + 1):
            for c in range(3):
                vals += [100 * m + 10 * c + k, -k]
        rows.append(vals)
    (post / "probe-E.csv").write_text(", ".join(header) + "\n" + "\n".join(", ".join(map(str, r)) for r in rows) + "\n")
    result = PalaceBackend(PalaceSettings()).collect(problem, tmp_path)
    assert result.frequencies == pytest.approx([2.4e9, 2.9e9])
    assert result.modes[0].q == 1000 and result.modes[1].q == float("inf")
    e = result.modes[0].field.e  # (3, nz, ny, nx), components z, y, x
    # probe k is cell k-1 in C order; component x is index 2
    assert e[2].ravel()[0] == 100 + 0 + 1 - 1j
    assert e[0].ravel()[n - 1] == 100 + 20 + n - 1j * n
