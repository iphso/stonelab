"""Electromagnetics in StoneLab: one problem description, external solvers behind it (Meep,
openEMS, Palace) plus a closed-form reference, and coupling into heat.py / elastic.py.

    from stonelab.em import Box, Domain, Eigenmodes, Material, Problem, Resolution, Solid
    from stonelab.em.backends import get_backend
    from stonelab.em import coupling

See docs/em.md for the backends, what each supports, and how cluster runs are submitted.
"""

from .problem import (
    C0,
    EPS0,
    MU0,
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
from .results import EigenResult, Mode, SampledField

__all__ = [
    "C0", "EPS0", "MU0", "PEC", "VACUUM",
    "Box", "Cylinder", "Domain", "EigenResult", "Eigenmodes", "Material", "Mode", "Problem",
    "Resolution", "SampleGrid", "SampledField", "Solid",
]
