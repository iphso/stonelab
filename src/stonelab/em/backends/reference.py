"""The analytic backend: a closed PEC box with a homogeneous fill, solved exactly
(reference.py). Ground truth for the other backends, and the way the pipeline (cases,
cluster arrays, coupling) is exercised without a solver installed."""

from __future__ import annotations

from pathlib import Path

from ..problem import Problem
from ..reference import rectangular_cavity_field, rectangular_cavity_modes
from ..results import EigenResult, Mode, SampledField
from . import Backend, Unsupported


class ReferenceBackend(Backend):
    name = "reference"
    cluster = "unity"

    def available(self) -> bool:
        return True

    def check(self, problem: Problem) -> None:
        if any(k != "pec" for k in problem.domain.boundaries.values()):
            raise Unsupported("the closed form is for an all-PEC box")
        fill = problem.homogeneous
        if fill is None or fill.pec:
            raise Unsupported("the closed form needs one homogeneous dielectric filling the box")
        if fill.loss_tangent and fill.conductivity:
            raise Unsupported("the closed form takes a loss tangent or a conductivity, not both")

    def run(self, problem: Problem, workdir: Path) -> EigenResult:
        self.check(problem)
        fill, box, study = problem.homogeneous, problem.domain.box, problem.study
        assert fill is not None
        cavity = [m for m in rectangular_cavity_modes(box.size, fill, study.f_max) if m.frequency >= study.f_min]
        modes = []
        for cm in cavity[: study.n_modes]:
            field = None
            if study.sample is not None:
                field = SampledField(study.sample, rectangular_cavity_field(cm, box.lo, box.size, study.sample))
            modes.append(Mode(cm.frequency, cm.q, field))
        labels = [f"{m.family}{''.join(map(str, m.indices))}" for m in cavity[: study.n_modes]]
        return EigenResult(self.name, problem.name, modes, {"labels": labels})
