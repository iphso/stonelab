"""EM into StoneLab's other solvers: absorbed power as a heat source, then heat as thermal stress.

A backend's mode or driven field comes back on a StoneLab `SampleGrid` (results.py); this module
turns it into the per-cell fields heat.py and elastic.py already take:

    E (V/m, peak phasor)  ->  loss density q = 1/2 sigma_eff |E|^2 (W/m^3)
                          ->  Heat3D `source` = q / (rho c_p) (K/s)
                          ->  temperature  ->  LinearThermoelastic3D

sigma_eff = sigma + omega eps0 eps_r tan(delta) per material (Material.effective_conductivity),
evaluated at the mode's own frequency.

A solver's field has an arbitrary scale, so the drive is set physically: either the mode's
stored energy W (J), or the power P (W) it dissipates -- in steady state, the power a source
feeds a resonance equals what it dissipates, P = omega W / Q_loss. Both use quadrature over the
sample grid, which must cover everywhere the mode stores energy (normally the whole domain).

Electromagnetic time scales (ns) and thermal ones (s) are far apart, so the coupling is one-way
and quasi-static: the cycle-averaged loss density is a constant source over a heat step.
Temperature-dependent material properties (eps(T), sigma(T)) would close the loop and are not
modelled here.
"""

from __future__ import annotations

import math

import numpy as np

from .problem import EPS0, Problem
from .results import Mode, SampledField


def _field(mode: Mode) -> SampledField:
    if mode.field is None:
        raise ValueError("this mode has no sampled field; request one with Eigenmodes(sample=...)")
    return mode.field


def _material_fields(problem: Problem, field: SampledField, frequency: float) -> tuple[np.ndarray, np.ndarray]:
    mats = problem.materials
    index = problem.material_index(field.grid)
    eps = np.array([0.0 if m.pec else m.permittivity for m in mats])[index]
    sigma = np.array([0.0 if m.pec else m.effective_conductivity(frequency) for m in mats])[index]
    return eps, sigma


def loss_density(problem: Problem, mode: Mode) -> np.ndarray:
    """Cycle-averaged dissipated power per volume, `(nz, ny, nx)` W/m^3, at the field's scale."""
    field = _field(mode)
    _, sigma = _material_fields(problem, field, mode.frequency)
    return 0.5 * sigma * field.magnitude_squared


def stored_energy(problem: Problem, mode: Mode) -> float:
    """Time-averaged total stored energy (J) at the field's scale: at resonance the electric and
    magnetic energies are equal, so W = 2 W_e = 1/2 integral eps |E|^2 dV."""
    field = _field(mode)
    eps, _ = _material_fields(problem, field, mode.frequency)
    return float(0.5 * EPS0 * np.sum(eps * field.magnitude_squared) * field.grid.cell_volume)


def dissipated_power(problem: Problem, mode: Mode) -> float:
    field = _field(mode)
    return float(np.sum(loss_density(problem, mode)) * field.grid.cell_volume)


def loss_q(problem: Problem, mode: Mode) -> float:
    """Q from the sampled field's own energy balance, omega W / P (inf when nothing dissipates):
    a check of a backend's field against the Q it reported."""
    p = dissipated_power(problem, mode)
    return math.inf if p == 0 else 2 * math.pi * mode.frequency * stored_energy(problem, mode) / p


def mode_overlaps(problem: Problem, modes: list[Mode], *, degenerate_tol: float = 1e-3) -> list[float | None]:
    """For each mode with a field, its largest eps-weighted overlap |<E_i, E_j>| / (|E_i| |E_j|)
    with another mode's field (None without a field, 0 with no other). A closed cavity's
    eigenmodes are eps-orthogonal, so a large value means the sampled field is not one mode:
    a source's near field, or a neighbour leaking in. Pairs within `degenerate_tol` (relative)
    in frequency are skipped: degenerate partners may mix legitimately."""
    fields = [m.field for m in modes]
    eps = None
    unit: list[np.ndarray | None] = []
    for f in fields:
        if f is None:
            unit.append(None)
            continue
        if eps is None:
            eps, _ = _material_fields(problem, f, modes[0].frequency)
        e = f.e * np.sqrt(eps)
        unit.append(e / np.linalg.norm(e))
    out: list[float | None] = []
    for i, ui in enumerate(unit):
        if ui is None:
            out.append(None)
            continue
        worst = 0.0
        for j, uj in enumerate(unit):
            if j == i or uj is None or uj.shape != ui.shape:
                continue
            if abs(modes[i].frequency - modes[j].frequency) <= degenerate_tol * modes[i].frequency:
                continue
            worst = max(worst, float(abs(np.vdot(ui, uj))))
        out.append(worst)
    return out


def purify_fields(problem: Problem, modes: list[Mode], *, degenerate_tol: float = 1e-3) -> list[float | None]:
    """Projects each mode's sampled field off every stronger mode's field (eps-weighted
    Gram-Schmidt, by field energy, strongest first), in place. Returns the fraction of each
    field's energy removed (None without a field).

    A DFT over a finite ring-down leaks every mode into every other frequency, in proportion to
    that mode's own field, so the leak is exactly what projection removes: on the loaded block
    a mode 450x stronger at the probes put 8% of Meep's weakest mode's energy into it, and
    projection brought its Q from 2% off openEMS to 0.2%. A non-modal contaminant (a source's
    near field) is not in the span and stays; `mode_overlaps` before projection flags it.
    Degenerate partners (within `degenerate_tol`) are left mixed, as there."""
    with_field = [i for i, m in enumerate(modes) if m.field is not None]
    if not with_field:
        return [None] * len(modes)
    eps, _ = _material_fields(problem, modes[with_field[0]].field, modes[with_field[0]].frequency)  # type: ignore[arg-type]

    def dot(a: np.ndarray, b: np.ndarray) -> complex:
        return complex(np.sum(eps * np.sum(np.conj(a) * b, axis=0)))

    energy = {i: dot(modes[i].field.e, modes[i].field.e).real for i in with_field}  # type: ignore[union-attr]
    removed: list[float | None] = [None] * len(modes)
    basis: list[tuple[int, np.ndarray]] = []
    for i in sorted(with_field, key=lambda i: -energy[i]):
        f = modes[i].field
        assert f is not None
        e = f.e.copy()
        for j, u in basis:
            if abs(modes[i].frequency - modes[j].frequency) > degenerate_tol * modes[i].frequency:
                e -= dot(u, e) * u
        left = dot(e, e).real
        removed[i] = 1.0 - left / energy[i] if energy[i] > 0 else 0.0
        if left > 0:
            basis.append((i, e / np.sqrt(left)))
        modes[i].field = SampledField(f.grid, e)
    return removed


#: sigma_eff / (omega eps) above which a material is a conductor, not a low-loss dielectric
_DIELECTRIC_LOSS_LIMIT = 0.1


def field_q(problem: Problem, mode: Mode) -> float | None:
    """`loss_q` where it is the mode's whole Q, else None. That needs: a closed domain (no
    radiation; PEC and PMC walls are lossless), a field grid covering the whole domain (all the
    stored energy and loss are on it), and only low-loss materials (a good conductor's loss is
    in a skin depth no sample grid resolves).

    FDTD backends prefer it to their ring-down fits: a fit's Q is only as good as the probes'
    coupling to the mode (a weakly coupled mode fitted Q 1291..inf across probes), while the
    energy balance uses the whole field. It also evaluates a loss tangent at the mode's own
    frequency, where the FDTD run could only match it at the problem's reference frequency."""
    if mode.field is None or not problem.domain.closed:
        return None
    grid, box = mode.field.grid, problem.domain.box
    hi = tuple(o + n * d for o, n, d in zip(grid.origin, grid.shape[::-1], grid.spacing))
    tol = 1e-9 * max(box.size)
    if any(abs(a - b) > tol for a, b in zip((*grid.origin, *hi), (*box.lo, *box.hi))):
        return None
    omega = 2 * math.pi * mode.frequency
    for m in problem.materials:
        if not m.pec and m.effective_conductivity(mode.frequency) > _DIELECTRIC_LOSS_LIMIT * omega * EPS0 * m.permittivity:
            return None
    return loss_q(problem, mode)


def scale_to_energy(problem: Problem, mode: Mode, energy: float) -> Mode:
    """The mode with its field rescaled to store `energy` J."""
    w = stored_energy(problem, mode)
    if w <= 0:
        raise ValueError("the sampled field stores no energy; does the grid cover the mode?")
    return Mode(mode.frequency, mode.q, _field(mode).scaled(math.sqrt(energy / w)))


def scale_to_power(problem: Problem, mode: Mode, power: float) -> Mode:
    """The mode with its field rescaled so it dissipates `power` W (steady state under a drive)."""
    p = dissipated_power(problem, mode)
    if p <= 0:
        raise ValueError("nothing on the sample grid is lossy; there is no power to set")
    return Mode(mode.frequency, mode.q, _field(mode).scaled(math.sqrt(power / p)))


def heat_source(loss: np.ndarray, volumetric_heat_capacity: np.ndarray | float) -> np.ndarray:
    """Loss density (W/m^3) as Heat3D.step's `source` (K/s): divide by rho c_p (J/m^3 K)."""
    c = np.asarray(volumetric_heat_capacity, dtype=float)
    if np.any(c <= 0):
        raise ValueError("volumetric heat capacity must be positive")
    return np.asarray(loss, dtype=float) / c


def absorbed_heat_source(problem: Problem, mode: Mode, power: float, volumetric_heat_capacity: np.ndarray | float) -> np.ndarray:
    """The whole chain for one resonance driven to dissipate `power` W: a `(nz, ny, nx)` K/s
    source for Heat3D on the mode's sample grid."""
    return heat_source(loss_density(problem, scale_to_power(problem, mode, power)), volumetric_heat_capacity)
