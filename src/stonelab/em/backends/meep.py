"""Meep (MIT, FDTD): eigenmodes by broadband ring-down and Harminv.

Unit mapping: Meep is scale invariant, so the adapter picks a length unit `a` (the domain's
largest extent, m) and converts: lengths / a, frequency f a / c0, time t c0 / a, and an
electric conductivity sigma (S/m) to Meep's D_conductivity sigma a / (eps0 eps_r c0); a loss
tangent becomes the D_conductivity that matches it at the problem's reference frequency.

Boundaries: PEC faces are Meep's default metallic cell walls; absorbing faces get a PML added
*outside* the domain (Meep's PML overlaps the cell, so the cell grows to keep the domain
intact). Meep has no PMC wall, so PMC faces are unsupported.

Fields: a second run with DFT monitors at the found frequencies samples each mode on the
problem's grid. Near-degenerate modes come back as a superposition, as they would from any
driven measurement.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..problem import C0, EPS0, Box, Cylinder, Material, Problem
from ..results import EigenResult, Mode, SampledField, resample
from ..spectral import Pole, merge
from . import Backend, Unsupported, adopt_field_q

# off every symmetry plane of a box, so a dipole there couples to (almost) every mode
_SOURCE_FRACTIONS = ((0.31, 0.27, 0.23), (0.62, 0.41, 0.71), (0.17, 0.66, 0.53))
_COMPONENTS = ("Ex", "Ey", "Ez")
# |Q| beyond which a Harminv fit that grows is a lossless mode
_LOSSLESS_Q = 1e4


def _meep() -> Any:
    import meep as mp

    return mp


class MeepBackend(Backend):
    name = "meep"
    cluster = "unity"
    #: PML thickness on absorbing faces, in wavelengths at f_min in the background
    pml_wavelengths = 0.5

    def available(self) -> bool:
        try:
            _meep()
        except ImportError:
            return False
        return True

    def check(self, problem: Problem) -> None:
        if "pmc" in problem.domain.boundaries.values():
            raise Unsupported("Meep has no PMC wall; use a mirror symmetry or another backend")
        for s in problem.solids:
            if not isinstance(s.shape, (Box, Cylinder)):
                raise Unsupported(f"Meep adapter has no mapping for {type(s.shape).__name__}")

    # ---- unit mapping -------------------------------------------------------------------

    def _layout(self, problem: Problem) -> dict[str, Any]:
        box = problem.domain.box
        bg = problem.domain.background
        pml = self.pml_wavelengths * C0 / (problem.study.f_min * math.sqrt(bg.permittivity * bg.permeability))
        lo = [l - (pml if problem.domain.boundaries[f"{ax}_min"] == "absorbing" else 0) for l, ax in zip(box.lo, "xyz")]  # type: ignore[index]
        hi = [h + (pml if problem.domain.boundaries[f"{ax}_max"] == "absorbing" else 0) for h, ax in zip(box.hi, "xyz")]  # type: ignore[index]
        a = max(h - l for l, h in zip(lo, hi))
        return {"a": a, "lo": lo, "hi": hi, "center": [(l + h) / 2 for l, h in zip(lo, hi)], "pml": pml}

    def _medium(self, mp: Any, m: Material, a: float, f_ref: float) -> Any:
        if m.pec:
            return mp.metal
        sigma_d = m.effective_conductivity(f_ref) / (EPS0 * m.permittivity) * a / C0
        return mp.Medium(epsilon=m.permittivity, mu=m.permeability, D_conductivity=sigma_d)

    def _vec(self, mp: Any, p: tuple[float, ...], layout: dict[str, Any], *, offset: bool = True) -> Any:
        c = layout["center"] if offset else (0.0, 0.0, 0.0)
        return mp.Vector3(*((pi - ci) / layout["a"] for pi, ci in zip(p, c)))

    def _geometry(self, mp: Any, problem: Problem, layout: dict[str, Any]) -> list[Any]:
        a, f_ref = layout["a"], problem.frequency
        out = []
        for s in problem.solids:
            medium = self._medium(mp, s.material, a, f_ref)
            if isinstance(s.shape, Box):
                out.append(mp.Block(center=self._vec(mp, s.shape.center, layout), size=self._vec(mp, s.shape.size, layout, offset=False), material=medium))
            else:
                axis = mp.Vector3(*(1.0 if s.shape.axis == ax else 0.0 for ax in "xyz"))
                out.append(mp.Cylinder(radius=s.shape.radius / a, height=s.shape.height / a, axis=axis, center=self._vec(mp, s.shape.center, layout), material=medium))
        return out

    def _boundary_layers(self, mp: Any, problem: Problem, layout: dict[str, Any]) -> list[Any]:
        layers = []
        for ax, direction in zip("xyz", (mp.X, mp.Y, mp.Z)):
            for side, which in (("min", mp.Low), ("max", mp.High)):
                if problem.domain.boundaries[f"{ax}_{side}"] == "absorbing":  # type: ignore[index]
                    layers.append(mp.PML(thickness=layout["pml"] / layout["a"], direction=direction, side=which))
        return layers

    def _simulation(self, mp: Any, problem: Problem, layout: dict[str, Any]) -> Any:
        a, study, box = layout["a"], problem.study, problem.domain.box
        fcen, df = study.center * a / C0, (study.f_max - study.f_min) * a / C0
        sources = [
            mp.Source(mp.GaussianSource(fcen, fwidth=df), component=getattr(mp, comp),
                      center=self._vec(mp, tuple(l + f * s for l, f, s in zip(box.lo, frac, box.size)), layout))
            for frac, comp in zip(_SOURCE_FRACTIONS, _COMPONENTS)
        ]
        return mp.Simulation(
            cell_size=mp.Vector3(*((h - l) / a for l, h in zip(layout["lo"], layout["hi"]))),
            resolution=a / problem.resolution.fdtd_cell,
            geometry=self._geometry(mp, problem, layout),
            sources=sources,
            boundary_layers=self._boundary_layers(mp, problem, layout),
            default_material=self._medium(mp, problem.domain.background, a, problem.frequency),
            dimensions=3,
        )

    # ---- run ----------------------------------------------------------------------------

    def run(self, problem: Problem, workdir: Path) -> EigenResult:
        self.check(problem)
        mp = _meep()
        workdir.mkdir(parents=True, exist_ok=True)
        mp.verbosity(1)
        layout, study, box = self._layout(problem), problem.study, problem.domain.box
        a = layout["a"]
        to_hz = C0 / a
        fcen, df = study.center / to_hz, (study.f_max - study.f_min) / to_hz
        until = study.ringdown * to_hz
        t0 = time.perf_counter()

        sim = self._simulation(mp, problem, layout)
        # probes away from the sources and from every symmetry plane
        probes = [(0.71, 0.58, 0.37), (0.43, 0.83, 0.61), (0.26, 0.39, 0.84)]
        harminvs = [
            mp.Harminv(getattr(mp, comp), self._vec(mp, tuple(l + f * s for l, f, s in zip(box.lo, frac, box.size)), layout), fcen, df)
            for frac in probes for comp in _COMPONENTS
        ]
        sim.run(mp.after_sources(*harminvs), until_after_sources=until)
        detections: list[tuple[int, Pole]] = []
        for i, h in enumerate(harminvs):
            for m in h.modes:
                f = m.freq * to_hz
                if not (study.f_min <= f <= study.f_max and abs(m.err) < 1e-2):
                    continue
                # a lossless mode can fit as very slightly growing (Q ~ -1e6): that is Q = inf.
                # A strongly growing fit is not a mode.
                if m.Q > 2 or m.Q < -_LOSSLESS_Q:
                    decay = math.pi * f / m.Q if m.Q > 2 else 0.0
                    detections.append((i, Pole(f, decay, abs(m.amp))))
        found = merge(detections)[: study.n_modes]
        t_find = time.perf_counter() - t0

        fields: list[SampledField | None] = [None] * len(found)
        if study.sample is not None and found:
            sim.reset_meep()
            sim = self._simulation(mp, problem, layout)
            grid = study.sample
            g_lo = grid.origin
            g_hi = tuple(o + n * d for o, n, d in zip(grid.origin, grid.shape[::-1], grid.spacing))
            where = mp.Volume(center=self._vec(mp, tuple((l + h) / 2 for l, h in zip(g_lo, g_hi)), layout),
                              size=self._vec(mp, tuple(h - l for l, h in zip(g_lo, g_hi)), layout, offset=False))
            # the DFT starts once the sources are off: the ring-down is eigenmodes only, while
            # during the pulse each dipole's near field is in it too -- for a mode the sources
            # barely excite, that was 40% of its sampled energy (loaded block, 2026-10-22)
            sim.run(until_after_sources=0)
            dft = sim.add_dft_fields([mp.Ex, mp.Ey, mp.Ez], [r.frequency / to_hz for r in found], where=where)
            sim.run(until=until)
            x, y, z, _ = sim.get_array_metadata(dft_cell=dft)
            axes = tuple(np.asarray(c) * a + ctr for c, ctr in zip((x, y, z), layout["center"]))
            for i in range(len(found)):
                # Meep arrays are (x, y, z)-indexed: transpose to StoneLab's (z, y, x)
                comps = [np.asarray(sim.get_dft_array(dft, getattr(mp, c), i)).transpose(2, 1, 0) for c in ("Ez", "Ey", "Ex")]
                fields[i] = SampledField(grid, resample(axes, np.stack(comps), grid))  # type: ignore[arg-type]

        result_modes = [Mode(r.frequency, r.q, fld) for r, fld in zip(found, fields)]
        meta = {
            **adopt_field_q(problem, result_modes),
            "meep_version": mp.__version__,
            "ranks": mp.count_processors(),
            "length_unit_m": a,
            "resolution_px_per_unit": a / problem.resolution.fdtd_cell,
            "fits": [asdict(r) for r in found],
            "seconds_find": t_find,
            "seconds_total": time.perf_counter() - t0,
        }
        return EigenResult(self.name, problem.name, result_modes, meta)
