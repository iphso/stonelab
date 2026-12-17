"""What every EM backend returns: modes (frequency, Q) and, when asked, E fields on a StoneLab
grid. Saved as `result.json` (everything but arrays) beside `fields.npz`, so a cluster run's
outputs are small, diffable, and loadable without the solver that produced them."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .problem import SampleGrid


@dataclass
class SampledField:
    """A time-harmonic E field (complex phasor amplitudes, V/m) on `grid`.

    `e` is `(3, nz, ny, nx)` with components in `(z, y, x)` order -- the `(vz, vy, vx)` order
    heat.py, flow.py and elastic.py use for vectors. A mode's overall scale and phase are
    whatever its solver produced; coupling.py rescales to a physical drive."""

    grid: SampleGrid
    e: np.ndarray

    def __post_init__(self) -> None:
        self.e = np.asarray(self.e, dtype=np.complex128)
        if self.e.shape != (3, *self.grid.shape):
            raise ValueError(f"field shape {self.e.shape} does not match grid {(3, *self.grid.shape)}")

    @property
    def magnitude_squared(self) -> np.ndarray:
        """|E|^2 per cell, `(nz, ny, nx)`."""
        return np.sum(np.abs(self.e) ** 2, axis=0)

    def scaled(self, factor: float) -> SampledField:
        return SampledField(self.grid, self.e * factor)


@dataclass
class Mode:
    """One resonance. `q` is inf for a lossless mode; `frequency` is the real part (Hz)."""

    frequency: float
    q: float = math.inf
    field: SampledField | None = None

    @property
    def decay_rate(self) -> float:
        """Amplitude decay rate alpha (1/s): fields go as exp(-alpha t)."""
        return 0.0 if math.isinf(self.q) else math.pi * self.frequency / self.q


@dataclass
class EigenResult:
    backend: str
    problem: str
    modes: list[Mode]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.modes.sort(key=lambda m: m.frequency)

    @property
    def frequencies(self) -> np.ndarray:
        return np.array([m.frequency for m in self.modes])

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        modes = []
        for i, m in enumerate(self.modes):
            entry: dict[str, Any] = {"frequency": m.frequency, "q": None if math.isinf(m.q) else m.q}
            if m.field is not None:
                key = f"mode{i}"
                arrays[key] = m.field.e
                entry["field"] = {"key": key, "grid": _grid_dict(m.field.grid)}
            modes.append(entry)
        if arrays:
            np.savez_compressed(directory / "fields.npz", **arrays)
        payload = {"backend": self.backend, "problem": self.problem, "modes": modes, "meta": _finite(self.meta)}
        path = directory / "result.json"
        path.write_text(json.dumps(payload, indent=2, default=_json_default, allow_nan=False))
        return path

    @classmethod
    def load(cls, directory: str | Path) -> EigenResult:
        directory = Path(directory)
        payload = json.loads((directory / "result.json").read_text())
        arrays = np.load(directory / "fields.npz") if (directory / "fields.npz").exists() else None
        modes = []
        for m in payload["modes"]:
            f = None
            if m.get("field"):
                if arrays is None:
                    raise FileNotFoundError(f"{directory}/fields.npz is missing")
                f = SampledField(SampleGrid(**m["field"]["grid"]), arrays[m["field"]["key"]])
            modes.append(Mode(frequency=m["frequency"], q=math.inf if m["q"] is None else m["q"], field=f))
        return cls(payload["backend"], payload["problem"], modes, payload.get("meta", {}))


def _grid_dict(grid: SampleGrid) -> dict[str, Any]:
    return {"origin": list(grid.origin), "spacing": list(grid.spacing), "shape": list(grid.shape)}


def _finite(o: Any) -> Any:
    """Strict JSON has no inf/nan: non-finite floats (a lossless mode's Q) become null."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def match_modes(found: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """For each expected frequency, the relative error of the nearest found one (inf if none)."""
    found = np.asarray(found, dtype=float)
    if found.size == 0:
        return np.full(len(expected), np.inf)
    return np.array([np.min(np.abs(found - f)) / f for f in expected])


def resample(axes: tuple[np.ndarray, np.ndarray, np.ndarray], values: np.ndarray, grid: SampleGrid) -> np.ndarray:
    """Trilinear interpolation of `values` (`(..., nz, ny, nx)` on the monotonic 1D coordinate
    `axes` `(x, y, z)`) onto `grid`'s cell centres; points outside clamp to the nearest edge.
    How a backend's native field (Yee grid, mesh lines) becomes a StoneLab grid."""
    ax, ay, az = (np.asarray(a, dtype=float) for a in axes)
    if values.shape[-3:] != (az.size, ay.size, ax.size):
        raise ValueError(f"values {values.shape} do not match axes {(az.size, ay.size, ax.size)}")
    gx, gy, gz = grid.axes()

    def weights(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if src.size == 1:
            zeros = np.zeros(dst.size, dtype=int)
            return zeros, zeros, np.zeros(dst.size)
        d = np.clip(dst, src[0], src[-1])
        i = np.clip(np.searchsorted(src, d) - 1, 0, src.size - 2)
        t = (d - src[i]) / (src[i + 1] - src[i])
        return i, i + 1, t

    out = values
    for axis, (src, dst) in zip((-1, -2, -3), ((ax, gx), (ay, gy), (az, gz))):
        i0, i1, t = weights(src, dst)
        a, b = np.take(out, i0, axis=axis), np.take(out, i1, axis=axis)
        shape = [1] * out.ndim
        shape[axis] = t.size
        t = t.reshape(shape)
        out = a * (1 - t) + b * t
    return out
