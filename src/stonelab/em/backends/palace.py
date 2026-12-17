"""Palace (AWS, Apache-2.0, high-order FEM on MFEM): eigenmodes by SLEPc, on GPU via CUDA.

Three stages, so the parts that need no solver are testable anywhere:

    prepare(problem, workdir)  gmsh mesh (mesh.msh) + Palace config (palace.json) + probe map
    execute(workdir)           the palace launcher under MPI (cluster only)
    collect(problem, workdir)  postpro/eig.csv and postpro/probe-E.csv -> EigenResult

Mesh: the domain box and every solid, fragmented by OpenCASCADE so shared faces are conformal;
each piece takes the material of the last solid containing it (the Problem's painting rule).
PEC solids are removed from the mesh and their surfaces become PEC boundaries. Mesh units are
metres (Model.L0 = 1; Palace's default is micrometres). Volume attributes are the problem's
materials in order (1-based); boundary attributes are 1 PEC, 2 PMC, 3 absorbing.

Fields: one Palace point probe per sample-grid cell centre (GSLIB interpolation of the
high-order solution), read back from probe-E.csv per mode. Probe output is a CSV column pair
per probe and component, so keep sample grids modest (tens of thousands of cells).

Pinned to Palace v0.18.1: the config schema and CSV headers are that version's
(tests/fixtures/palace/ holds its schema and reference outputs).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..problem import Box, Material, Problem
from ..results import EigenResult, Mode, SampledField
from . import Backend

PALACE_VERSION = "v0.18.1"
BOUNDARY_ATTRIBUTES = {"pec": 1, "pmc": 2, "absorbing": 3}
_PALACE_KEY = {"pec": "PEC", "pmc": "PMC", "absorbing": "Absorbing"}


@dataclass(frozen=True)
class PalaceSettings:
    """How Palace runs: `device` "GPU" needs a CUDA build; `ranks` MPI processes (one per GPU).
    `backend` is the libCEED backend on GPU: Palace's own default there is /gpu/cuda/magma, which
    a build without MAGMA leaves out, so there it aborts at startup.
    /gpu/cuda/shared reproduces the CPU eigenpairs to every printed digit (backward error ~1e-11);
    /gpu/cuda/gen (the libCEED Palace v0.18.1 pins, 0.12.0 by its header; B200) does not:
    backward errors ~1e-6, frequencies off by up to 1e-4, spurious Im{f} that reads as Q ~ 1e4
    in a lossless cavity, and a zero magnetic energy for one mode. On CPU Palace picks."""

    device: str = "GPU"
    backend: str = "/gpu/cuda/shared"
    ranks: int = 1
    tol: float = 1e-8
    linear_tol: float = 1e-8
    linear_max_its: int = 200

    @classmethod
    def from_env(cls) -> PalaceSettings:
        return cls(
            device=os.environ.get("STONELAB_PALACE_DEVICE", "GPU"),
            backend=os.environ.get("STONELAB_PALACE_BACKEND", "/gpu/cuda/shared"),
            ranks=int(os.environ.get("STONELAB_PALACE_RANKS", os.environ.get("SLURM_NTASKS", "1"))),
        )


def find_palace() -> str | None:
    """`PALACE_EXECUTABLE`, else `palace` on PATH."""
    env = os.environ.get("PALACE_EXECUTABLE")
    if env:
        return env if Path(env).is_file() else None
    return shutil.which("palace")


class PalaceBackend(Backend):
    name = "palace"
    cluster = "aicr"

    def __init__(self, settings: PalaceSettings | None = None) -> None:
        self.settings = settings or PalaceSettings.from_env()

    def available(self) -> bool:
        return find_palace() is not None

    def run(self, problem: Problem, workdir: Path) -> EigenResult:
        t0 = time.perf_counter()
        self.prepare(problem, workdir)
        t1 = time.perf_counter()
        self.execute(workdir)
        result = self.collect(problem, workdir)
        result.meta.update({"seconds_mesh": t1 - t0, "seconds_total": time.perf_counter() - t0})
        return result

    # ---- prepare ------------------------------------------------------------------------

    def prepare(self, problem: Problem, workdir: Path) -> dict[str, Any]:
        self.check(problem)
        workdir.mkdir(parents=True, exist_ok=True)
        mesh_path = workdir / "mesh.msh"
        mesh_info = build_mesh(problem, mesh_path)
        config = palace_config(problem, mesh_path.resolve(), mesh_info["boundaries"], self.settings)
        (workdir / "palace.json").write_text(json.dumps(config, indent=2))
        return config

    # ---- execute ------------------------------------------------------------------------

    def execute(self, workdir: Path) -> None:
        exe = find_palace()
        if exe is None:
            raise RuntimeError(f"Palace {PALACE_VERSION} not found: set PALACE_EXECUTABLE or put palace on PATH")
        ranks = self.settings.ranks
        cmd = [exe, "-np", str(ranks), "palace.json"] if ranks > 1 else [exe, "--serial", "palace.json"]
        with open(workdir / "palace.log", "w") as log:
            proc = subprocess.run(cmd, cwd=workdir, stdout=log, stderr=subprocess.STDOUT, check=False)
        if proc.returncode != 0:
            tail = (workdir / "palace.log").read_text().splitlines()[-30:]
            raise RuntimeError(f"palace exited {proc.returncode}:\n" + "\n".join(tail))

    # ---- collect ------------------------------------------------------------------------

    def collect(self, problem: Problem, workdir: Path) -> EigenResult:
        post = workdir / "postpro"
        eig = read_eig_csv(post / "eig.csv")
        study = problem.study
        fields: dict[int, SampledField] = {}
        if study.sample is not None:
            probes = read_probe_csv(post / "probe-E.csv")
            n = study.sample.size
            for m, values in probes.items():
                if values.shape[0] != n:
                    raise ValueError(f"probe-E.csv has {values.shape[0]} probes, expected {n}")
                # values: (N, 3) x, y, z components -> (3, nz, ny, nx) in z, y, x order
                e = values[:, ::-1].T.reshape(3, *study.sample.shape)
                fields[m] = SampledField(study.sample, e)
        modes = [
            Mode(row["frequency"], row["q"], fields.get(row["m"]))
            for row in eig if study.f_min <= row["frequency"] <= study.f_max
        ][: study.n_modes]
        meta = {"palace_version": PALACE_VERSION, "device": self.settings.device, "ranks": self.settings.ranks}
        return EigenResult(self.name, problem.name, modes, meta)


def palace_config(problem: Problem, mesh_path: Path, boundaries: dict[str, list[int]], settings: PalaceSettings) -> dict[str, Any]:
    """The Palace v0.18.1 configuration for an eigenmode study."""
    study = problem.study
    materials = []
    for index, m in enumerate(problem.materials, start=1):
        if m.pec:
            continue
        entry: dict[str, Any] = {"Attributes": [index], "Permittivity": m.permittivity, "Permeability": m.permeability}
        if m.loss_tangent:
            entry["LossTan"] = m.loss_tangent
        if m.conductivity:
            entry["Conductivity"] = m.conductivity
        materials.append(entry)
    volume_attrs = [e["Attributes"][0] for e in materials]
    postprocessing: dict[str, Any] = {"Energy": [{"Index": 1, "Attributes": volume_attrs}]}
    if study.sample is not None:
        postprocessing["Probe"] = [{"Index": i + 1, "Center": [float(c) for c in p]} for i, p in enumerate(study.sample.points())]
    return {
        "Problem": {"Type": "Eigenmode", "Verbose": 2, "Output": "postpro"},
        "Model": {"Mesh": str(mesh_path), "L0": 1.0},
        "Domains": {"Materials": materials, "Postprocessing": postprocessing},
        "Boundaries": {_PALACE_KEY[kind]: ({"Attributes": [BOUNDARY_ATTRIBUTES[kind]]} | ({"Order": 1} if kind == "absorbing" else {}))
                       for kind in BOUNDARY_ATTRIBUTES if kind in boundaries},
        "Solver": {
            "Order": problem.resolution.fem_order,
            "Device": settings.device,
            **({"Backend": settings.backend} if settings.device == "GPU" else {}),
            "Eigenmode": {"N": study.n_modes, "Tol": settings.tol, "Target": study.f_min / 1e9, "Save": 0},
            "Linear": {"Type": "Default", "KSPType": "GMRES", "Tol": settings.linear_tol, "MaxIts": settings.linear_max_its},
        },
    }


def build_mesh(problem: Problem, path: Path) -> dict[str, Any]:
    """Meshes `problem` with gmsh into `path` (MSH 2.2). Returns the boundary kinds present and
    their surface counts."""
    import gmsh

    box = problem.domain.box
    mats = problem.materials
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(problem.name)
        occ = gmsh.model.occ
        domain = occ.addBox(*box.lo, *box.size)
        solids = []
        for s in problem.solids:
            if isinstance(s.shape, Box):
                solids.append(occ.addBox(*s.shape.lo, *s.shape.size))
            else:
                i = "xyz".index(s.shape.axis)
                base = list(s.shape.center)
                base[i] -= s.shape.height / 2
                axis = [0.0, 0.0, 0.0]
                axis[i] = s.shape.height
                solids.append(occ.addCylinder(*base, *axis, s.shape.radius))
        if solids:
            _, pieces = occ.fragment([(3, domain)], [(3, t) for t in solids])
        else:  # (fragment needs a tool)
            pieces = [[(3, domain)]]
        occ.synchronize()

        inside = {t for _, t in pieces[0]}
        owner: dict[int, Material] = {t: problem.domain.background for t in inside}
        for s, parts in zip(problem.solids, pieces[1:]):
            for _, t in parts:
                if t in inside:
                    owner[t] = s.material
        outside = [(3, t) for _, t in gmsh.model.getEntities(3) if t not in inside]
        if outside:
            occ.remove(outside, recursive=True)

        pec_surfaces: set[int] = set()
        for t, m in list(owner.items()):
            if m.pec:
                pec_surfaces.update(abs(st) for _, st in gmsh.model.getBoundary([(3, t)], oriented=False))
                occ.remove([(3, t)])
                del owner[t]
        occ.synchronize()

        by_kind: dict[str, set[int]] = {k: set() for k in BOUNDARY_ATTRIBUTES}
        tol = 1e-6 * max(box.size) + 1e-6  # OCC pads bounding boxes by its tolerance (1e-7)
        # the union's boundary: the domain's faces plus every face shared with a removed PEC solid
        for _, st in gmsh.model.getBoundary([(3, t) for t in owner], combined=True, oriented=False):
            st = abs(st)
            if st in pec_surfaces:
                by_kind["pec"].add(st)
                continue
            face = _outer_face(gmsh.model.getBoundingBox(2, st), box, tol)
            if face is None:
                raise RuntimeError(f"surface {st} bounds the mesh but lies on no domain face")
            by_kind[problem.domain.boundaries[face]].add(st)  # type: ignore[index]

        for index, m in enumerate(mats, start=1):
            vols = [t for t, om in owner.items() if om.name == m.name]
            if vols:
                gmsh.model.addPhysicalGroup(3, vols, tag=index, name=m.name)
        present = {}
        for kind, surfaces in by_kind.items():
            if surfaces:
                gmsh.model.addPhysicalGroup(2, sorted(surfaces), tag=BOUNDARY_ATTRIBUTES[kind], name=kind)
                present[kind] = sorted(surfaces)

        h = problem.resolution.fem_element
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h / 20)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(3)
        gmsh.write(str(path))
        _, elem_tags, _ = gmsh.model.mesh.getElements(3)
        return {"boundaries": present, "tetrahedra": int(sum(len(t) for t in elem_tags))}
    finally:
        gmsh.finalize()


def _outer_face(bbox: tuple[float, ...], box: Box, tol: float) -> str | None:
    x0, y0, z0, x1, y1, z1 = bbox
    lo, hi = (x0, y0, z0), (x1, y1, z1)
    for i, ax in enumerate("xyz"):
        if abs(lo[i] - box.lo[i]) < tol and abs(hi[i] - box.lo[i]) < tol:
            return f"{ax}_min"
        if abs(lo[i] - box.hi[i]) < tol and abs(hi[i] - box.hi[i]) < tol:
            return f"{ax}_max"
    return None


# ---- Palace CSV output ----------------------------------------------------------------------

def _read_table(path: Path) -> tuple[list[str], np.ndarray]:
    with open(path) as f:
        header = [h.strip() for h in f.readline().split(",")]
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return header, data


def read_eig_csv(path: Path) -> list[dict[str, Any]]:
    """postpro/eig.csv: one row per converged mode -- index m, Re{f}, Im{f} (GHz), Q."""
    header, data = _read_table(path)
    col = {name.split(" (")[0]: i for i, name in enumerate(header)}
    rows = []
    for r in data:
        q = float(r[col["Q"]])
        rows.append({"m": round(r[col["m"]]), "frequency": float(r[col["Re{f}"]]) * 1e9,
                     "imag": float(r[col["Im{f}"]]) * 1e9, "q": q if math.isfinite(q) and q > 0 else math.inf})
    return rows


_PROBE_COLUMN = re.compile(r"^(?:(Re|Im)\{)?E_([xyz])\[(\d+)\](?:\[\d+\])?\}?")


def read_probe_csv(path: Path) -> dict[int, np.ndarray]:
    """postpro/probe-E.csv -> {row index m: (n_probes, 3) complex E (x, y, z)}. Columns are
    `Re{E_x[k]} (V/m)` / `Im{...}` for complex solves, `E_x[k] (V/m)` for real ones."""
    header, data = _read_table(path)
    parsed = []
    for i, name in enumerate(header[1:], start=1):
        match = _PROBE_COLUMN.match(name)
        if match is None:
            raise ValueError(f"unexpected probe column {name!r} in {path}")
        part, comp, index = match.groups()
        parsed.append((i, part or "Re", "xyz".index(comp), int(index)))
    n = max(p[3] for p in parsed)
    out = {}
    for row in data:
        e = np.zeros((n, 3), dtype=np.complex128)
        for col, part, comp, index in parsed:
            e[index - 1, comp] += row[col] if part == "Re" else 1j * row[col]
        out[round(row[0])] = e
    return out
