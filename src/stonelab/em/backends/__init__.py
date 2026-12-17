"""EM solver backends behind one interface.

    backend = get_backend("meep")
    backend.check(problem)            # raises Unsupported, before any cluster time is spent
    result = backend.run(problem, workdir)

| backend   | method                    | runs on            | studies       |
|-----------|---------------------------|--------------------|---------------|
| reference | closed form (reference.py)| anywhere           | eigenmodes    |
| meep      | FDTD (Yee), Harminv       | Unity CPU (MPI)    | eigenmodes    |
| openems   | FDTD (EC-FDTD), pencil    | Unity CPU (threads)| eigenmodes    |
| palace    | FEM (Nedelec), SLEPc      | AICR GPU (CUDA)    | eigenmodes    |

Solver packages are imported only inside `run`, so the problem description, config generation
and parsing work (and are tested) where no solver is installed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from ..coupling import field_q, mode_overlaps, purify_fields
from ..problem import Problem
from ..results import EigenResult, Mode


class Unsupported(ValueError):
    """The backend cannot represent this problem (a boundary, shape or study it lacks)."""


class Backend(ABC):
    name: ClassVar[str]
    #: which cluster's array script runs it (stonelab.cluster)
    cluster: ClassVar[str]

    @abstractmethod
    def available(self) -> bool:
        """Whether the solver can run here."""

    def check(self, problem: Problem) -> None:
        """Raises Unsupported if this backend cannot solve `problem`."""

    @abstractmethod
    def run(self, problem: Problem, workdir: Path) -> EigenResult:
        """Solves `problem`, writing any solver files under `workdir`."""


def adopt_field_q(problem: Problem, modes: list[Mode]) -> dict[str, list]:
    """An FDTD backend's last step, in place: projects each sampled field off the stronger
    modes' (coupling.purify_fields), then replaces each fitted Q with the field's energy-balance
    Q where that is valid (coupling.field_q). Returns entries for the result's meta:
    `field_overlap` (coupling.mode_overlaps, before projection), `field_removed`, and
    `q_source` ("field" or "fit" per mode); the fits themselves stay in meta["fits"]."""
    overlap = mode_overlaps(problem, modes)
    removed = purify_fields(problem, modes)
    sources = []
    for m in modes:
        q = field_q(problem, m)
        if q is not None:
            m.q = q
        sources.append("fit" if q is None else "field")
    return {"field_overlap": overlap, "field_removed": removed, "q_source": sources}


def get_backend(name: str) -> Backend:
    from .meep import MeepBackend
    from .openems import OpenEMSBackend
    from .palace import PalaceBackend
    from .reference import ReferenceBackend

    backends: dict[str, type[Backend]] = {
        b.name: b for b in (ReferenceBackend, MeepBackend, OpenEMSBackend, PalaceBackend)
    }
    if name not in backends:
        raise KeyError(f"unknown EM backend {name!r}; have {sorted(backends)}")
    return backends[name]()


BACKENDS = ("reference", "meep", "openems", "palace")

__all__ = ["BACKENDS", "Backend", "Unsupported", "adopt_field_q", "get_backend"]
