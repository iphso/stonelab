"""Harmonic inversion: complex frequencies from a ringing time signal.

FDTD backends find resonances the way a measurement would: kick the domain with a broadband
pulse, record the field at a few points, and fit the ring-down as a sum of damped sinusoids.
Meep has Harminv built in; this is the same job for backends that don't (openEMS).

Method: the matrix pencil (Hua & Sarkar 1990, IEEE Trans. ASSP 38(5)), applied to the band of
interest only, as Harminv's filter diagonalization is: the signal is made analytic, windowed to
[f_min, f_max], shifted down by the band centre and decimated to the band's own Nyquist rate.
Out-of-band content (the excitation's tails, grid-scale modes) then has nothing to fit, so a
fixed singular-value threshold picks the model order reliably. Fitting the raw real signal
instead (tried first) let out-of-band energy decide the order: on a real openEMS cavity
ring-down it kept 2 of 8 modes on one probe and 600 spurious poles on another.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pole:
    frequency: float  # Hz
    decay: float  # 1/s, amplitude goes as exp(-decay t)
    amplitude: float

    @property
    def q(self) -> float:
        return math.inf if self.decay <= 0 else math.pi * self.frequency / self.decay


def band_signal(signal: np.ndarray, dt: float, f_min: float, f_max: float, oversample: float = 2.0) -> tuple[np.ndarray, float, float]:
    """The analytic signal's content in [f_min, f_max] (sin^2 tapers 10% of the band wide outside
    each edge), shifted to baseband and decimated. Returns (complex samples, their step, the
    band centre that was shifted out)."""
    y = np.asarray(signal, dtype=float)
    n = y.size
    f = np.fft.fftfreq(n, dt)
    edge = 0.1 * (f_max - f_min)
    lo, hi = f_min - edge, f_max + edge
    w = np.sin(0.5 * np.pi * np.clip(np.minimum((f - lo) / edge, (hi - f) / edge), 0.0, 1.0)) ** 2
    center = 0.5 * (f_min + f_max)
    z = np.fft.ifft(np.fft.fft(y) * w) * np.exp(-2j * np.pi * center * dt * np.arange(n))
    stride = max(1, int(1.0 / (oversample * (hi - lo) * dt)))
    return z[::stride], dt * stride, center


def matrix_pencil(signal: np.ndarray, dt: float, rcond: float = 1e-4, offset: float = 0.0, growth_tol: float = 1e-6) -> list[Pole]:
    """Fits `signal[k] = sum_i A_i exp(s_i k dt)` (real or complex samples). The model order is
    the number of singular values above `rcond` of the largest. `offset` (Hz) is added back to
    every frequency (a baseband signal's centre). Poles growing by more than `growth_tol` per
    sample are dropped: a ring-down only decays. Real signals give conjugate pairs; only positive frequencies are returned."""
    y = np.asarray(signal)
    n = y.size
    if n < 8:
        raise ValueError("need at least 8 samples")
    hankel = np.lib.stride_tricks.sliding_window_view(y, n // 3 + 1)
    _, s, vh = np.linalg.svd(hankel, full_matrices=False)
    m = max(1, int(np.sum(s > rcond * s[0])))
    # rows of vh span the row space; shifting the window by one sample is z on its columns
    v = vh[:m].T
    z = np.linalg.eigvals(np.linalg.pinv(v[:-1]) @ v[1:])
    # (a lossless mode sits at |z| = 1 to within the fit's noise: allow that, report it as Q = inf)
    z = z[np.isfinite(z) & (np.abs(z) > 0) & (np.abs(z) <= 1 + growth_tol)]
    if z.size == 0:
        return []
    vander = z[np.newaxis, :] ** np.arange(n)[:, np.newaxis]
    amps, *_ = np.linalg.lstsq(vander, y.astype(complex), rcond=None)
    s_poles = np.log(z) / dt
    poles = [
        Pole(frequency=float(offset + sp.imag / (2 * math.pi)), decay=float(-sp.real), amplitude=float(abs(a)))
        for sp, a in zip(s_poles, amps)
    ]
    return sorted((p for p in poles if p.frequency > 0), key=lambda p: p.frequency)


@dataclass(frozen=True)
class Resonance:
    """A mode as several signals saw it: `frequency` the amplitude-weighted mean, `q` from the
    median decay rate, `q_low`/`q_high` the spread of the individual fits (the honest error bar
    on Q, wide for a mode the probes barely couple to)."""

    frequency: float
    q: float
    q_low: float
    q_high: float
    detections: int
    amplitude: float


def merge(detections: list[tuple[int, Pole]], *, merge_tol: float = 1e-3, min_signals: int = 2) -> list[Resonance]:
    """Clusters (signal index, pole) fits by frequency (`merge_tol` relative) into resonances,
    keeping those seen in at least `min_signals` distinct signals: a mode rings at most probes;
    a fit artefact usually shows up in one."""
    ordered = sorted(detections, key=lambda d: d[1].frequency)
    clusters: list[list[tuple[int, Pole]]] = []
    for d in ordered:
        if clusters and d[1].frequency - clusters[-1][-1][1].frequency <= merge_tol * d[1].frequency:
            clusters[-1].append(d)
        else:
            clusters.append([d])
    out = []
    for c in clusters:
        if len({i for i, _ in c}) < min_signals:
            continue
        poles = [p for _, p in c]
        w = np.array([p.amplitude for p in poles])
        f = float(np.sum(w * [p.frequency for p in poles]) / np.sum(w))
        decay = float(np.median([p.decay for p in poles]))
        qs = [p.q for p in poles]
        out.append(Resonance(f, math.inf if decay <= 0 else math.pi * f / decay, min(qs), max(qs), len(poles), float(w.max())))
    return out


def resonances(
    signals: list[np.ndarray],
    dt: float,
    f_min: float,
    f_max: float,
    *,
    min_q: float = 2.0,
    rel_amplitude: float = 1e-3,
    merge_tol: float = 1e-3,
    min_signals: int = 2,
) -> list[Resonance]:
    """Resonances in [f_min, f_max] seen in at least `min_signals` of `signals` (one per
    probe/component). Poles with Q < `min_q` are the fit absorbing what isn't a mode (the pulse,
    the band's edges); poles weaker than `rel_amplitude` of a signal's strongest are noise."""
    detections: list[tuple[int, Pole]] = []
    for i, sig in enumerate(signals):
        z, step, center = band_signal(sig, dt, f_min, f_max)
        poles = [p for p in matrix_pencil(z, step, offset=center) if f_min <= p.frequency <= f_max and p.q >= min_q]
        if not poles:
            continue
        peak = max(p.amplitude for p in poles)
        detections.extend((i, p) for p in poles if p.amplitude >= rel_amplitude * peak)
    return merge(detections, merge_tol=merge_tol, min_signals=min_signals)
