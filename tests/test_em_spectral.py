from __future__ import annotations

import math

import numpy as np
import pytest

from stonelab.em import Eigenmodes
from stonelab.em.spectral import Pole, band_signal, matrix_pencil, merge, resonances


def _ringdown(modes, dt, n, noise=0.0, seed=0):
    t = np.arange(n) * dt
    y = sum(a * np.exp(-math.pi * f / q * t) * np.cos(2 * math.pi * f * t + ph) for f, q, a, ph in modes)
    return y + noise * np.random.default_rng(seed).standard_normal(n)


def test_pencil_recovers_frequency_and_q_exactly_without_noise():
    dt = 1 / (20 * 3e9)
    y = _ringdown([(2.4e9, 1000.0, 1.0, 0.3), (2.9e9, 400.0, 0.5, 1.1)], dt, 1200)
    poles = matrix_pencil(y, dt)
    assert len(poles) == 2
    assert poles[0].frequency == pytest.approx(2.4e9, rel=1e-9)
    assert poles[0].q == pytest.approx(1000.0, rel=1e-6)
    assert poles[1].frequency == pytest.approx(2.9e9, rel=1e-9)
    assert poles[1].q == pytest.approx(400.0, rel=1e-6)


def test_resonances_merge_probes_drop_out_of_band_and_survive_noise():
    dt = 1 / (200 * 4e9)  # FDTD-like oversampling, decimated inside
    n = int(Eigenmodes(1.5e9, 4.5e9).ringdown / dt)  # the ring-down length the backends run
    modes = [(2.40e9, 1000.0, 1.0, 0.0), (3.13e9, 2000.0, 0.7, 0.4), (6.0e9, 500.0, 0.8, 0.0)]
    a = _ringdown(modes, dt, n, noise=1e-3, seed=1)
    b = _ringdown([(f, q, amp * 0.5, ph + 1) for f, q, amp, ph in modes], dt, n, noise=1e-3, seed=2)
    found = resonances([a, b], dt, 1.5e9, 4.5e9, rel_amplitude=1e-2)
    assert [p.frequency for p in found] == pytest.approx([2.40e9, 3.13e9], rel=1e-5)
    assert found[0].q == pytest.approx(1000.0, rel=0.02)
    assert found[1].q == pytest.approx(2000.0, rel=0.02)


def test_band_signal_shifts_the_band_to_baseband_and_decimates():
    dt = 1e-12
    y = _ringdown([(2e9, math.inf, 1.0, 0.0), (6e9, math.inf, 1.0, 0.0)], dt, 20_000)
    z, step, center = band_signal(y, dt, 1.5e9, 3.0e9)
    assert center == 2.25e9 and step > 50 * dt
    # the 2 GHz line sits at -0.25 GHz; the 6 GHz line is gone
    spectrum = np.abs(np.fft.fft(z))
    f = np.fft.fftfreq(z.size, step)
    assert f[np.argmax(spectrum)] == pytest.approx(-0.25e9, abs=2 / (z.size * step))
    assert np.max(np.abs(z)) == pytest.approx(0.5, rel=0.05)  # analytic: half the real amplitude


def test_resonances_on_an_openems_like_record_with_out_of_band_content():
    """What broke the first version on a real openEMS ring-down: in-band modes of very
    different strength beside a strong out-of-band line. All in-band modes must come back."""
    dt = 2.7e-11
    n = int(Eigenmodes(1.5e9, 4.5e9).ringdown / dt)
    modes = [(2.3995e9, 1e9, 1.0, 0.1), (2.9135e9, 1e9, 0.05, 0.7), (3.4640e9, 1e9, 0.2, 1.3),
             (4.3289e9, 1e9, 0.02, 2.0), (8.0e9, 1e9, 3.0, 0.0)]
    signals = [_ringdown(modes, dt, n, noise=1e-6, seed=k) for k in range(2)]
    found = resonances(signals, dt, 1.5e9, 4.5e9)
    assert [p.frequency for p in found] == pytest.approx([m[0] for m in modes[:4]], rel=1e-5)


def test_merge_needs_two_signals_and_takes_the_median_decay():
    f = 1.57e9
    fits = [(0, Pole(f, math.pi * f / 1291, 8e-3)), (1, Pole(f * (1 + 1e-5), math.pi * f / 3621, 3e-3)),
            (2, Pole(f, math.pi * f / 2755, 4e-3)), (3, Pole(2.2497e9, math.pi * 2.2497e9 / 653, 0.3))]
    (mode,) = merge(fits)  # the 2.25 GHz fit is one signal's artefact
    assert mode.frequency == pytest.approx(f, rel=1e-5)
    assert mode.q == pytest.approx(2755, rel=1e-3)  # not the strongest fit's 1291
    assert (mode.q_low, mode.q_high, mode.detections) == (pytest.approx(1291), pytest.approx(3621, rel=1e-4), 3)


def test_merge_reports_lossless_modes_as_infinite_q():
    (mode,) = merge([(0, Pole(2.4e9, 0.0, 1.0)), (1, Pole(2.4e9, -1.0, 1.0)), (2, Pole(2.4e9, 1e-3, 1.0))])
    assert math.isinf(mode.q)
