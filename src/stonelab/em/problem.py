"""A solver-neutral description of an electromagnetics problem.

One `Problem` is what every EM backend (Meep, openEMS, Palace, and the analytic reference)
consumes. It holds only what the backends genuinely share -- a box domain with per-face
boundaries, solids made of materials, a study, and discretization hints -- and each backend
says which parts it supports (`Backend.check`), rather than this module pretending they all
support everything.

Conventions (SI throughout: metres, seconds, Hz, S/m):

- Positions are `(x, y, z)` tuples in metres, in the problem's own frame.
- Fields sampled onto a StoneLab grid come back `(z, y, x)`-indexed, matching heat.py,
  flow.py and elastic.py, so an EM result drops straight into those solvers (see coupling.py).
- Solids are painted in order: where two overlap, the later one wins (Meep's rule; the openEMS
  and Palace adapters translate it into priorities and mesh fragments).
- A material's `loss_tangent` is tan(delta) of its permittivity. Palace models it as frequency
  independent; the FDTD backends model it as a conductivity chosen to match at
  `Problem.reference_frequency` (exact there, approximate away from it).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

EPS0 = 8.8541878188e-12
MU0 = 1.25663706212e-6
C0 = 299_792_458.0

Vec3 = tuple[float, float, float]
Axis = Literal["x", "y", "z"]
Face = Literal["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]
BoundaryKind = Literal["pec", "pmc", "absorbing"]

FACES: tuple[Face, ...] = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
BOUNDARY_KINDS: tuple[BoundaryKind, ...] = ("pec", "pmc", "absorbing")
AXES: tuple[Axis, ...] = ("x", "y", "z")


def _vec3(value: Any, name: str) -> Vec3:
    v = tuple(float(c) for c in value)
    if len(v) != 3:
        raise ValueError(f"{name} must have three components, got {value!r}")
    return v  # type: ignore[return-value]


@dataclass(frozen=True)
class Material:
    """A linear, isotropic, non-dispersive material. `pec=True` is a perfect electric conductor
    (its other properties are ignored)."""

    name: str
    permittivity: float = 1.0
    permeability: float = 1.0
    conductivity: float = 0.0
    loss_tangent: float = 0.0
    pec: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("material name must be non-empty")
        if self.permittivity <= 0 or self.permeability <= 0:
            raise ValueError(f"{self.name}: permittivity and permeability must be positive")
        if self.conductivity < 0 or self.loss_tangent < 0:
            raise ValueError(f"{self.name}: conductivity and loss_tangent must be non-negative")

    @property
    def lossy(self) -> bool:
        return not self.pec and (self.conductivity > 0 or self.loss_tangent > 0)

    def effective_conductivity(self, frequency: float) -> float:
        """sigma + omega eps0 eps_r tan(delta): the conductivity that dissipates the same power
        at `frequency` (S/m). What the FDTD backends use, and what loss density is built from."""
        return self.conductivity + 2 * np.pi * frequency * EPS0 * self.permittivity * self.loss_tangent


VACUUM = Material("vacuum")
PEC = Material("pec", pec=True)


@dataclass(frozen=True)
class Box:
    lo: Vec3
    hi: Vec3
    kind: Literal["box"] = "box"

    def __post_init__(self) -> None:
        object.__setattr__(self, "lo", _vec3(self.lo, "lo"))
        object.__setattr__(self, "hi", _vec3(self.hi, "hi"))
        if any(h <= l for l, h in zip(self.lo, self.hi)):
            raise ValueError(f"box hi {self.hi} must exceed lo {self.lo} on every axis")

    @property
    def size(self) -> Vec3:
        return tuple(h - l for l, h in zip(self.lo, self.hi))  # type: ignore[return-value]

    @property
    def center(self) -> Vec3:
        return tuple((h + l) / 2 for l, h in zip(self.lo, self.hi))  # type: ignore[return-value]

    def contains(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        (x0, y0, z0), (x1, y1, z1) = self.lo, self.hi
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)


@dataclass(frozen=True)
class Cylinder:
    """A right circular cylinder: `center` is the centre of its axis, `height` its length
    along `axis`."""

    center: Vec3
    radius: float
    height: float
    axis: Axis = "z"
    kind: Literal["cylinder"] = "cylinder"

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", _vec3(self.center, "center"))
        if self.radius <= 0 or self.height <= 0:
            raise ValueError("cylinder radius and height must be positive")
        if self.axis not in AXES:
            raise ValueError(f"cylinder axis must be one of {AXES}")

    def contains(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        p = {"x": x - self.center[0], "y": y - self.center[1], "z": z - self.center[2]}
        a, (u, v) = p[self.axis], [p[k] for k in AXES if k != self.axis]
        return (np.abs(a) <= self.height / 2) & (u**2 + v**2 <= self.radius**2)


Shape = Box | Cylinder


@dataclass(frozen=True)
class Solid:
    shape: Shape
    material: Material


@dataclass(frozen=True)
class Domain:
    """The simulated box, the material that fills it where no solid is, and what each of its six
    faces is: a perfect electric or magnetic wall, or absorbing (PML / first-order ABC)."""

    box: Box
    background: Material = VACUUM
    boundaries: dict[Face, BoundaryKind] = field(default_factory=lambda: {f: "pec" for f in FACES})

    def __post_init__(self) -> None:
        if set(self.boundaries) != set(FACES):
            raise ValueError(f"boundaries must name exactly the six faces {FACES}")
        bad = {f: k for f, k in self.boundaries.items() if k not in BOUNDARY_KINDS}
        if bad:
            raise ValueError(f"unknown boundary kinds {bad}; use one of {BOUNDARY_KINDS}")
        if self.background.pec:
            raise ValueError("the background cannot be PEC")

    @property
    def closed(self) -> bool:
        """Every face a perfect wall: a closed cavity."""
        return all(k in ("pec", "pmc") for k in self.boundaries.values())


@dataclass(frozen=True)
class SampleGrid:
    """A StoneLab structured grid to sample fields onto: `shape` is `(nz, ny, nx)` cells of
    `spacing` `(dx, dy, dz)`, cell centres at `origin + (i + 1/2) * spacing`. The same grid a
    Heat3D/LinearThermoelastic3D run uses (their dx, dy, dz), so results couple without
    resampling."""

    origin: Vec3
    spacing: Vec3
    shape: tuple[int, int, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "origin", _vec3(self.origin, "origin"))
        object.__setattr__(self, "spacing", _vec3(self.spacing, "spacing"))
        object.__setattr__(self, "shape", tuple(int(n) for n in self.shape))
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("shape must be three positive cell counts (nz, ny, nx)")
        if min(self.spacing) <= 0:
            raise ValueError("spacing must be positive")

    @classmethod
    def covering(cls, box: Box, cells: tuple[int, int, int]) -> SampleGrid:
        """`cells` `(nz, ny, nx)` filling `box` exactly."""
        nz, ny, nx = cells
        sx, sy, sz = box.size
        return cls(origin=box.lo, spacing=(sx / nx, sy / ny, sz / nz), shape=(nz, ny, nx))

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def cell_volume(self) -> float:
        return float(np.prod(self.spacing))

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cell-centre coordinates along x, y, z (1D)."""
        nz, ny, nx = self.shape
        (x0, y0, z0), (dx, dy, dz) = self.origin, self.spacing
        return (x0 + (np.arange(nx) + 0.5) * dx, y0 + (np.arange(ny) + 0.5) * dy, z0 + (np.arange(nz) + 0.5) * dz)

    def mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cell-centre coordinates `(X, Y, Z)`, each `(nz, ny, nx)`."""
        x, y, z = self.axes()
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        return X, Y, Z

    def points(self) -> np.ndarray:
        """Cell centres as `(N, 3)` `(x, y, z)` rows, in C order of the `(nz, ny, nx)` array."""
        X, Y, Z = self.mesh()
        return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    def within(self, box: Box) -> bool:
        lo, hi = self.origin, tuple(o + n * d for o, n, d in zip(self.origin, self.shape[::-1], self.spacing))
        return all(b0 <= a0 + 1e-12 and a1 <= b1 + 1e-12 for a0, a1, b0, b1 in zip(lo, hi, box.lo, box.hi))


@dataclass(frozen=True)
class Eigenmodes:
    """Resonant modes with frequencies in [f_min, f_max] (Hz): frequency, Q, and optionally each
    mode's E field on `sample`.

    FDTD backends find modes by ringing the domain down after a broadband pulse; a run must
    be long enough to resolve the mode spacing and Q (`duration`, seconds of simulated time;
    default 400 periods of f_min). FEM (Palace) solves the eigenproblem directly."""

    f_min: float
    f_max: float
    n_modes: int = 5
    sample: SampleGrid | None = None
    duration: float | None = None
    kind: Literal["eigenmodes"] = "eigenmodes"

    def __post_init__(self) -> None:
        if not 0 < self.f_min < self.f_max:
            raise ValueError("need 0 < f_min < f_max")
        if self.n_modes < 1:
            raise ValueError("n_modes must be at least 1")

    @property
    def center(self) -> float:
        return 0.5 * (self.f_min + self.f_max)

    @property
    def ringdown(self) -> float:
        return self.duration if self.duration is not None else 400.0 / self.f_min


Study = Eigenmodes


@dataclass(frozen=True)
class Resolution:
    """Discretization hints. FDTD backends use `fdtd_cell` (m, the Yee cell edge); Palace uses
    `fem_element` (m, the largest tetrahedron edge) with elements of `fem_order`."""

    fdtd_cell: float
    fem_element: float
    fem_order: int = 2

    def __post_init__(self) -> None:
        if self.fdtd_cell <= 0 or self.fem_element <= 0:
            raise ValueError("cell and element sizes must be positive")
        if not 1 <= self.fem_order <= 6:
            raise ValueError("fem_order must be in 1..6")


@dataclass(frozen=True)
class Problem:
    name: str
    domain: Domain
    study: Study
    resolution: Resolution
    solids: tuple[Solid, ...] = ()
    reference_frequency: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "solids", tuple(self.solids))
        if not self.name or "/" in self.name:
            raise ValueError("problem name must be non-empty and contain no '/'")
        if self.study.sample is not None and not self.study.sample.within(self.domain.box):
            raise ValueError("the sample grid must lie inside the domain")

    @property
    def frequency(self) -> float:
        """Where loss tangents are converted to conductivities (FDTD backends)."""
        return self.reference_frequency if self.reference_frequency is not None else self.study.center

    @property
    def materials(self) -> tuple[Material, ...]:
        """Distinct materials, background first, in first-use order."""
        out: dict[str, Material] = {self.domain.background.name: self.domain.background}
        for s in self.solids:
            prev = out.setdefault(s.material.name, s.material)
            if prev != s.material:
                raise ValueError(f"two different materials are both named {s.material.name!r}")
        return tuple(out.values())

    @property
    def homogeneous(self) -> Material | None:
        """The single material filling the whole domain, if there is one (what the analytic
        reference backend can solve)."""
        d = self.domain.box
        fill, start = self.domain.background, 0
        for i, s in enumerate(self.solids):
            if isinstance(s.shape, Box) and all(a <= b for a, b in zip(s.shape.lo, d.lo)) and all(a >= b for a, b in zip(s.shape.hi, d.hi)):
                fill, start = s.material, i + 1
        return fill if all(s.material == fill for s in self.solids[start:]) else None

    def material_index(self, grid: SampleGrid) -> np.ndarray:
        """Which of `materials` occupies each cell centre of `grid`, `(nz, ny, nx)` ints."""
        names = [m.name for m in self.materials]
        X, Y, Z = grid.mesh()
        index = np.zeros(grid.shape, dtype=np.int32)
        for s in self.solids:
            index[s.shape.contains(X, Y, Z)] = names.index(s.material.name)
        return index

    def property_field(self, grid: SampleGrid, prop: str) -> np.ndarray:
        """A per-cell material property on `grid` (`permittivity`, `conductivity`, ...), or the
        effective conductivity at the problem's frequency with `prop="effective_conductivity"`."""
        mats = self.materials
        if prop == "effective_conductivity":
            values = np.array([0.0 if m.pec else m.effective_conductivity(self.frequency) for m in mats])
        else:
            values = np.array([float(getattr(m, prop)) for m in mats])
        return values[self.material_index(grid)]

    # ---- serialization: one JSON file per case, what a cluster array task is handed ----

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Problem:
        def material(d: dict[str, Any]) -> Material:
            return Material(**d)

        def shape(d: dict[str, Any]) -> Shape:
            kinds: dict[str, type] = {"box": Box, "cylinder": Cylinder}
            if d.get("kind") not in kinds:
                raise ValueError(f"unknown shape kind {d.get('kind')!r}")
            return kinds[d["kind"]](**d)

        def study(d: dict[str, Any]) -> Study:
            if d.get("kind") != "eigenmodes":
                raise ValueError(f"unknown study kind {d.get('kind')!r}")
            sample = SampleGrid(**d["sample"]) if d.get("sample") else None
            return Eigenmodes(**{**d, "sample": sample})

        dom = data["domain"]
        return cls(
            name=data["name"],
            domain=Domain(box=Box(**dom["box"]), background=material(dom["background"]), boundaries=dict(dom["boundaries"])),
            study=study(data["study"]),
            resolution=Resolution(**data["resolution"]),
            solids=tuple(Solid(shape(s["shape"]), material(s["material"])) for s in data.get("solids", ())),
            reference_frequency=data.get("reference_frequency"),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> Problem:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def with_study(self, **changes: Any) -> Problem:
        return replace(self, study=replace(self.study, **changes))


__all__ = [
    "AXES",
    "BOUNDARY_KINDS",
    "C0",
    "EPS0",
    "FACES",
    "MU0",
    "PEC",
    "VACUUM",
    "Box",
    "Cylinder",
    "Domain",
    "Eigenmodes",
    "Material",
    "Problem",
    "Resolution",
    "SampleGrid",
    "Shape",
    "Solid",
    "Study",
]
