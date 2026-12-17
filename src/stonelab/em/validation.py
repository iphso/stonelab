"""The EM validation suite: cases every backend runs, and how results are scored.

Cases with a closed form (homogeneous PEC boxes) are scored against reference.py; cases
without one (a partially filled cavity) are scored by agreement between backends.

| case                | what it checks                                                      |
|---------------------|---------------------------------------------------------------------|
| cavity_vacuum       | TE/TM_mnp frequencies of an empty box, including degeneracies       |
| cavity_ptfe_lossy   | eps_r 2.1, tan(delta) 1e-3: frequency scaling 1/sqrt(eps), Q ~ 1000 |
|                     | and the sampled field -> loss density -> Heat3D coupling            |
| cavity_loaded_block | a dielectric block in one corner: no closed form, cross-backend;    |
|                     | Q from the field, at least 1/tan(delta) (lossless walls)            |
"""

from __future__ import annotations

import math
from typing import Any

from .backends import Unsupported
from .backends.reference import ReferenceBackend
from .problem import EPS0, Box, Domain, Eigenmodes, Material, Problem, Resolution, SampleGrid, Solid
from .reference import rectangular_cavity_modes
from .results import EigenResult, match_modes

# A 100 x 60 x 80 mm box: TE101 at 2.40 GHz in vacuum.
BOX = Box((0.0, 0.0, 0.0), (0.10, 0.06, 0.08))
PTFE = Material("ptfe", permittivity=2.1, loss_tangent=1e-3)
# Alumina's loss as a conductivity (tan(delta) 2e-4 at 2.25 GHz, the loaded case's band centre),
# not a loss tangent: FDTD backends model a loss tangent as exactly this conductivity while
# Palace keeps tan(delta) constant over frequency, so only a conductivity is the same physics in
# all three and lets their Qs be compared.
ALUMINA = Material("alumina", permittivity=9.8, conductivity=2 * math.pi * 2.25e9 * EPS0 * 9.8 * 2e-4)
RESOLUTION = Resolution(fdtd_cell=2e-3, fem_element=1.2e-2, fem_order=3)


def validation_cases() -> list[Problem]:
    return [
        Problem("cavity_vacuum", Domain(BOX), Eigenmodes(1.5e9, 4.5e9, n_modes=6), RESOLUTION),
        Problem(
            "cavity_ptfe_lossy",
            Domain(BOX, background=PTFE),
            Eigenmodes(1.0e9, 3.0e9, n_modes=3, sample=SampleGrid.covering(BOX, (16, 12, 20))),
            RESOLUTION,
            reference_frequency=2.4e9 / 2.1**0.5,
        ),
        Problem(
            "cavity_loaded_block",
            Domain(BOX),
            # sampled over the whole box at the FDTD cell (block faces on grid planes), so each
            # mode's Q comes from its field's energy balance (coupling.field_q)
            Eigenmodes(1.0e9, 3.5e9, n_modes=4, sample=SampleGrid.covering(BOX, (40, 30, 50))),
            RESOLUTION,
            solids=(Solid(Box((0.0, 0.0, 0.0), (0.04, 0.03, 0.03)), ALUMINA),),
        ),
    ]


def expected_frequencies(problem: Problem) -> list[float] | None:
    """The closed-form frequencies in the study band, or None without a closed form."""
    try:
        ReferenceBackend().check(problem)
    except Unsupported:
        return None
    fill = problem.homogeneous
    assert fill is not None
    return [m.frequency for m in rectangular_cavity_modes(problem.domain.box.size, fill, problem.study.f_max)
            if m.frequency >= problem.study.f_min]


def compare(result: EigenResult, problem: Problem | None) -> list[dict[str, Any]]:
    """One row per found mode: its error against the nearest closed-form mode (None if the case
    has none)."""
    expected = expected_frequencies(problem) if problem is not None else None
    errors = match_modes(expected, result.frequencies) if expected else [None] * len(result.modes)  # type: ignore[arg-type]
    return [
        {"problem": result.problem, "backend": result.backend, "frequency": m.frequency, "q": m.q,
         "rel_error": None if e is None else float(e)}
        for m, e in zip(result.modes, errors)
    ]
