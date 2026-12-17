"""Every backend on the validation suite. The reference backend runs everywhere; Meep, openEMS
and Palace run where they are installed (the cluster envs, cluster/envs/) and are skipped
elsewhere -- a skip here is not a pass, the cluster run is (docs/em.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stonelab.em import EigenResult
from stonelab.em.backends import BACKENDS, Unsupported, get_backend
from stonelab.em.cli import main
from stonelab.em.validation import compare, expected_frequencies, validation_cases

CASES = {p.name: p for p in validation_cases()}


def test_registry_knows_every_backend():
    for name in BACKENDS:
        assert get_backend(name).name == name
    with pytest.raises(KeyError):
        get_backend("comsol")


def test_reference_backend_matches_closed_form_and_round_trips(tmp_path):
    problem = CASES["cavity_ptfe_lossy"]
    result = get_backend("reference").run(problem, tmp_path)
    assert result.meta["labels"][0] == "TE101"
    expected = expected_frequencies(problem)
    assert expected is not None
    assert result.frequencies.tolist() == pytest.approx(expected[: len(result.modes)])
    result.save(tmp_path / "out")
    loaded = EigenResult.load(tmp_path / "out")
    assert loaded.frequencies.tolist() == result.frequencies.tolist()
    assert (loaded.modes[0].field.e == result.modes[0].field.e).all()
    assert all(r["rel_error"] == 0 for r in compare(loaded, problem))


def test_reference_backend_refuses_what_it_cannot_solve():
    with pytest.raises(Unsupported):
        get_backend("reference").check(CASES["cavity_loaded_block"])


def test_cli_run_writes_result_and_case(tmp_path, capsys):
    case = CASES["cavity_vacuum"].save(tmp_path / "cavity_vacuum.json")
    assert main(["run", str(case), "--backend", "reference", "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "result.json").exists() and (tmp_path / "out" / "case.json").exists()
    assert main(["compare", str(tmp_path)]) == 0
    assert "cavity_vacuum" in capsys.readouterr().out


@pytest.mark.parametrize("backend", ["meep", "openems", "palace"])
@pytest.mark.parametrize("case", ["cavity_vacuum", "cavity_ptfe_lossy"])
def test_solver_backend_finds_closed_form_modes(backend, case, tmp_path):
    b = get_backend(backend)
    if not b.available():
        pytest.skip(f"{backend} is not installed here; runs on {b.cluster}")
    problem = CASES[case]
    result = b.run(problem, tmp_path)
    expected = expected_frequencies(problem)
    assert expected is not None and result.modes
    errors = [r["rel_error"] for r in compare(result, problem)]
    assert max(errors) < 5e-3, errors
    if case == "cavity_ptfe_lossy":
        assert result.modes[0].q == pytest.approx(1000.0, rel=0.05)
        assert not math.isinf(result.modes[0].q)


@pytest.mark.parametrize("backend", ["meep", "openems", "palace"])
def test_solver_backend_samples_the_closed_form_field(backend, tmp_path):
    """The sampled TE101 field matches the closed form up to scale and phase (on Unity,
    2026-10-22: Meep 0.9988, openEMS 0.9936)."""
    b = get_backend(backend)
    if not b.available():
        pytest.skip(f"{backend} is not installed here; runs on {b.cluster}")
    problem = CASES["cavity_ptfe_lossy"]
    mode = b.run(problem, tmp_path).modes[0]
    exact = get_backend("reference").run(problem, tmp_path / "ref").modes[0]
    a, e = mode.field.e.ravel(), exact.field.e.ravel()
    assert abs(np.vdot(a, e)) / (np.linalg.norm(a) * np.linalg.norm(e)) > 0.99


@pytest.mark.parametrize("backend", ["meep", "openems"])
def test_fdtd_backend_takes_q_from_the_field_where_it_can(backend, tmp_path):
    """No closed form, but a bound: with lossless walls a mode loses energy only in the alumina,
    so Q >= 1/tan(delta) there. A weakly coupled mode's ring-down fits broke it (Meep, Unity
    2026-10-22: Q 3129 against a floor of 3489, fits spread 1291..inf); the field's energy
    balance must not."""
    from stonelab.em.problem import EPS0
    from stonelab.em.validation import ALUMINA

    b = get_backend(backend)
    if not b.available():
        pytest.skip(f"{backend} is not installed here; runs on {b.cluster}")
    result = b.run(CASES["cavity_loaded_block"], tmp_path)
    assert result.meta["q_source"] == ["field"] * len(result.modes)
    # projecting the stronger modes out of a field may remove leakage, not most of the field
    assert max(result.meta["field_removed"]) < 0.2, result.meta["field_removed"]
    for m, fit in zip(result.modes, result.meta["fits"]):
        floor = 2 * math.pi * m.frequency * EPS0 * ALUMINA.permittivity / ALUMINA.conductivity
        assert m.q >= floor, (m.frequency, m.q, floor)
        # where every probe's fit agrees, the fit is an independent measurement of the same Q
        # (alumina is conductivity-defined; for a loss tangent the two differ by design, since
        # the fit sees the conductivity the run used and the field Q the tangent at f)
        if fit["q_high"] is not None and fit["q_high"] < 1.05 * fit["q_low"]:
            assert m.q == pytest.approx(fit["q"], rel=0.05), (m.frequency, fit)


def test_fdtd_backends_agree_on_the_loaded_block(tmp_path):
    """No closed form, so the two FDTD codes check each other: different update schemes, source
    and probe handling, and material averaging. This is the test that caught Meep's mode 1 (its
    field Q 50% above openEMS while its DFT held the sources' near field), which every
    single-backend check passed. Mode fields must match too (eps-weighted overlap)."""
    backends = [get_backend(n) for n in ("meep", "openems")]
    if not all(b.available() for b in backends):
        pytest.skip("needs Meep and openEMS together; runs on unity")
    problem = CASES["cavity_loaded_block"]
    meep, openems = (b.run(problem, tmp_path / b.name) for b in backends)
    assert len(meep.modes) == len(openems.modes) == problem.study.n_modes
    eps = problem.property_field(problem.study.sample, "permittivity")
    for a, b in zip(meep.modes, openems.modes):
        assert a.frequency == pytest.approx(b.frequency, rel=1e-4)
        # 0.1-0.25% on three modes; 4.8% on the strongest, where the codes' tight ring-down fits
        # differ by 3.4% too (a discretization difference, not a field artefact)
        assert a.q == pytest.approx(b.q, rel=0.06), (a.frequency, a.q, b.q)
        ea, eb = a.field.e * np.sqrt(eps), b.field.e * np.sqrt(eps)
        assert abs(np.vdot(ea, eb)) / (np.linalg.norm(ea) * np.linalg.norm(eb)) > 0.98
