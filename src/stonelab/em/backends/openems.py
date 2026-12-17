"""openEMS (GPL, EC-FDTD on a rectilinear mesh): eigenmodes by ring-down and matrix pencil.

openEMS works in SI directly (delta unit 1 m). The mesh is the domain's and every solid's edges,
smoothed so no cell exceeds `Resolution.fdtd_cell` (CSXCAD's SmoothMeshLines, ratio 1.4).
Losses are an electric conductivity (`kappa`), a loss tangent converted at the problem's
reference frequency. Boundaries map one to one: PEC, PMC, and absorbing as an 8-cell PML.

A broadband Gaussian pulse rings the domain down while E-field point probes record it;
stonelab.em.spectral fits the probe signals. Fields come from a second run's frequency-domain
E dump (HDF5) at the found frequencies, interpolated onto the sample grid.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from ..problem import C0, Box, Problem
from ..results import EigenResult, Mode, SampledField, resample
from ..spectral import resonances
from . import Backend, adopt_field_q

_BOUNDARY = {"pec": "PEC", "pmc": "PMC", "absorbing": "PML_8"}
_PROBES = ((0.71, 0.58, 0.37), (0.43, 0.83, 0.61), (0.26, 0.39, 0.84))
_SOURCE = (0.31, 0.27, 0.23)


def _openems() -> tuple[Any, Any]:
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    return ContinuousStructure, openEMS


class OpenEMSBackend(Backend):
    name = "openems"
    cluster = "unity"

    def available(self) -> bool:
        try:
            _openems()
        except ImportError:
            return False
        return True

    def _mesh_lines(self, problem: Problem) -> dict[str, np.ndarray]:
        box, cell = problem.domain.box, problem.resolution.fdtd_cell
        lines: dict[str, list[float]] = {ax: [box.lo[i], box.hi[i]] for i, ax in enumerate("xyz")}
        for s in problem.solids:
            if isinstance(s.shape, Box):
                for i, ax in enumerate("xyz"):
                    lines[ax] += [s.shape.lo[i], s.shape.hi[i]]
            else:
                i = "xyz".index(s.shape.axis)
                lines[s.shape.axis] += [s.shape.center[i] - s.shape.height / 2, s.shape.center[i] + s.shape.height / 2]
        out = {}
        for i, ax in enumerate("xyz"):
            pts = np.unique(np.clip(lines[ax], box.lo[i], box.hi[i]))
            refined = [pts[0]]
            for a, b in pairwise(pts):
                n = max(1, math.ceil((b - a) / cell - 1e-9))
                refined.extend(np.linspace(a, b, n + 1)[1:])
            out[ax] = np.array(refined)
        return out

    def _build(self, problem: Problem, sim_dir: Path, steps: int, dumps: list[float] | None) -> tuple[Any, list[str]]:
        ContinuousStructure, openEMS = _openems()
        study, box = problem.study, problem.domain.box
        fdtd = openEMS(NrTS=steps, EndCriteria=0)
        fdtd.SetGaussExcite(study.center, 0.5 * (study.f_max - study.f_min))
        fdtd.SetBoundaryCond([_BOUNDARY[problem.domain.boundaries[f]] for f in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")])  # type: ignore[index]
        csx = ContinuousStructure()
        fdtd.SetCSX(csx)
        grid = csx.GetGrid()
        grid.SetDeltaUnit(1.0)
        for ax, lines in self._mesh_lines(problem).items():
            grid.AddLine(ax, lines)

        f_ref = problem.frequency
        bg = problem.domain.background
        if bg.permittivity != 1 or bg.permeability != 1 or bg.lossy:
            m = csx.AddMaterial(bg.name, epsilon=bg.permittivity, mue=bg.permeability, kappa=bg.effective_conductivity(f_ref))
            m.AddBox(priority=0, start=list(box.lo), stop=list(box.hi))
        props: dict[str, Any] = {}
        for priority, s in enumerate(problem.solids, start=1):
            mat = s.material
            if mat.name not in props:
                props[mat.name] = csx.AddMetal(mat.name) if mat.pec else csx.AddMaterial(
                    mat.name, epsilon=mat.permittivity, mue=mat.permeability, kappa=mat.effective_conductivity(f_ref))
            prop = props[mat.name]
            if isinstance(s.shape, Box):
                prop.AddBox(priority=priority, start=list(s.shape.lo), stop=list(s.shape.hi))
            else:
                i = "xyz".index(s.shape.axis)
                start, stop = list(s.shape.center), list(s.shape.center)
                start[i] -= s.shape.height / 2
                stop[i] += s.shape.height / 2
                prop.AddCylinder(priority=priority, start=start, stop=stop, radius=s.shape.radius)

        cell = problem.resolution.fdtd_cell
        src = [l + f * s for l, f, s in zip(box.lo, _SOURCE, box.size)]
        exc = csx.AddExcitation("excite", exc_type=0, exc_val=[1, 1, 1])
        exc.AddBox(start=src, stop=[c + cell for c in src])
        names = []
        for k, frac in enumerate(_PROBES):
            p = [l + f * s for l, f, s in zip(box.lo, frac, box.size)]
            name = f"probe{k}"
            csx.AddProbe(name, p_type=2).AddBox(start=p, stop=p)
            names.append(name)
        if dumps:
            g = study.sample
            assert g is not None
            g_hi = [o + n * d for o, n, d in zip(g.origin, g.shape[::-1], g.spacing)]
            # dump_type 10: E field, frequency domain; file_type 1: HDF5; dump_mode 1: at mesh nodes
            csx.AddDump("Efield", dump_type=10, frequency=dumps, file_type=1, dump_mode=1).AddBox(start=list(g.origin), stop=g_hi)
        fdtd.Run(str(sim_dir), cleanup=True, verbose=0, numThreads=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
        return fdtd, names

    def _steps(self, problem: Problem) -> int:
        # the Courant step on the finest cell, in vacuum (the shortest it can be)
        cells = self._mesh_lines(problem)
        d = [np.min(np.diff(v)) for v in cells.values()]
        dt = 1.0 / (C0 * math.sqrt(sum(1 / di**2 for di in d)))
        return math.ceil(problem.study.ringdown / dt)

    def run(self, problem: Problem, workdir: Path) -> EigenResult:
        self.check(problem)
        _openems()
        study = problem.study
        workdir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        steps = self._steps(problem)
        _, names = self._build(problem, workdir / "ringdown", steps, dumps=None)
        signals, dt = [], None
        for name in names:
            data = np.loadtxt(workdir / "ringdown" / name, comments="%")
            t = data[:, 0]
            dt = float(np.median(np.diff(t)))
            # after the pulse (openEMS's Gaussian with cutoff fc lasts 9 / (pi fc)): the free ring-down
            after = t > 1.1 * 9.0 / (math.pi * 0.5 * (study.f_max - study.f_min))
            signals.extend(data[after, c] for c in range(1, data.shape[1]))
        assert dt is not None
        poles = resonances(signals, dt, study.f_min, study.f_max)[: study.n_modes]
        t_find = time.perf_counter() - t0

        fields: list[SampledField | None] = [None] * len(poles)
        if study.sample is not None and poles:
            self._build(problem, workdir / "fields", steps, dumps=[p.frequency for p in poles])
            dumps = read_fd_dump(workdir / "fields" / "Efield.h5", [p.frequency for p in poles])
            for i, (axes, e) in enumerate(dumps):
                fields[i] = SampledField(study.sample, resample(axes, e, study.sample))

        modes = [Mode(p.frequency, p.q, fld) for p, fld in zip(poles, fields)]
        meta = {"timesteps": steps, "fits": [asdict(p) for p in poles], **adopt_field_q(problem, modes),
                "seconds_find": t_find, "seconds_total": time.perf_counter() - t0}
        return EigenResult(self.name, problem.name, modes, meta)


def read_fd_dump(path: Path, frequencies: list[float]) -> list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]]:
    """An openEMS frequency-domain HDF5 dump (format 0.3, openEMS v0.37): per frequency, the mesh
    axes (x, y, z) and E as `(3, nz, ny, nx)` in (z, y, x) component order.

    openEMS writes /Mesh/{x,y,z} and one complex dataset /FieldData/FD/f<i> per frequency,
    `(3, nx, ny, nz)` with `d_order = "NXYZ"` and its frequency as an attribute."""
    import h5py

    out = []
    with h5py.File(path, "r") as h5:
        version = float(h5.attrs.get("openEMS_HDF5_version", 0))
        if version != 0.3:
            raise ValueError(f"{path}: openEMS HDF5 format {version}, this reader knows 0.3")
        axes = tuple(np.asarray(h5["Mesh"][ax]) for ax in ("x", "y", "z"))
        fd = h5["FieldData"]["FD"]
        for i, f in enumerate(frequencies):
            ds = fd[f"f{i}"]
            order = ds.attrs["d_order"]
            order = order.decode() if isinstance(order, bytes) else str(order)
            if order != "NXYZ":
                raise ValueError(f"{path}: f{i} has d_order {order!r}, expected 'NXYZ'")
            if not np.isclose(float(ds.attrs["frequency"]), f, rtol=1e-6):
                raise ValueError(f"{path}: f{i} is at {float(ds.attrs['frequency'])} Hz, expected {f}")
            e = np.asarray(ds, dtype=np.complex128)
            if e.shape != (3, *(a.size for a in axes)):
                raise ValueError(f"{path}: f{i} shape {e.shape} does not match the mesh")
            # (component x,y,z; x, y, z) -> (component z,y,x; z, y, x)
            out.append((axes, np.transpose(e, (0, 3, 2, 1))[::-1]))
    return out
