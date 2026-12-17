"""Guard for the headline of validation/fu2022 (Fu et al. 2022 needle-cylinder ESP, StoneLab-only):
the blind needle-cell V-I and onset, built by the validation script's own geometry (run.py), on a
coarser grid than the run (h_coarse 4 mm, 6 cells per tip radius: onset within ~3 %, current within
~5 % of the run's grid). Bands are the run's agreement with margin, not tolerances fitted to pass.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")

FU = Path(__file__).resolve().parents[1] / "validation" / "fu2022"
sys.path.insert(0, str(FU))
import run as fu  # noqa: E402

from stonelab.ehd import solve_corona  # noqa: E402


def _coarse(cell):
    return dataclasses.replace(cell, h_coarse=4e-3, tip_cells=6)


def _measured(rh, V):
    c = fu.DATA["fig6_VI"]["curves"][str(rh)]
    return c["I_mA"][c["V_kV"].index(V)]


def test_fu2022_geometry_from_data() -> None:
    assert fu.GAP == pytest.approx(0.038)
    assert fu.N_ROWS * fu.ROW_PITCH == pytest.approx(fu.ACTIVE_L)


@pytest.mark.parametrize("rh", [7, 50, 90])
def test_fu2022_needle_current_at_16kV(rh) -> None:
    cell = _coarse(fu.needle_cell(-16.0, rh))
    s = solve_corona(cell.build()[1], fu.gas(rh).mobility, fu.POL)
    assert s.converged
    ratio = abs(s.current_emitted) * fu.N_NEEDLES * 1e3 / _measured(rh, -16.0)
    assert BAND_16KV[rh][0] < ratio < BAND_16KV[rh][1]


def test_fu2022_onsets() -> None:
    peek = _coarse(fu.needle_cell(-1.0, 7)).onset_voltage() / 1e3
    ion = _coarse(fu.needle_cell(-1.0, 7, onset_model="ionization")).onset_voltage() / 1e3
    assert BAND_ONSET["peek"][0] < peek < BAND_ONSET["peek"][1]          # measured 5.2 kV dry: Peek is low
    assert BAND_ONSET["ionization"][0] < ion < BAND_ONSET["ionization"][1]


# validation run (results.md): blind -16 kV predicted / measured 1.19 / 1.11 / 0.99 at RH 7 / 50 / 90 %;
# onsets 3.37 kV (Peek) and 5.25 kV (ionization criterion) against 5.2 kV measured dry. Bands +-8 %.
BAND_16KV = {7: (1.09, 1.29), 50: (1.02, 1.20), 90: (0.91, 1.07)}
BAND_ONSET = {"peek": (3.1, 3.65), "ionization": (4.85, 5.65)}
