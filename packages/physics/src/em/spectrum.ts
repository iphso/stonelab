// Resonances from a probe's time record (FdtdSolver.readProbe): a Hann-windowed DFT at chosen
// frequencies (Goertzel, O(N) each), and its peaks refined by a parabola through the top three
// points. Kept free of the GPU so tests and pages share it.

/** Every `factor` samples averaged into one (a boxcar low-pass, then decimation): a spectrum
 * well below the step rate needs far fewer samples. */
export function decimate(samples: ArrayLike<number>, factor: number): Float64Array {
  const f = Math.max(1, Math.floor(factor));
  const n = Math.floor(samples.length / f);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = 0; k < f; k++) s += samples[i * f + k]!;
    out[i] = s / f;
  }
  return out;
}

/** `count` frequencies evenly spaced from fMin to fMax. */
export function frequencyGrid(fMin: number, fMax: number, count: number): Float64Array {
  const out = new Float64Array(count);
  for (let i = 0; i < count; i++) out[i] = fMin + ((fMax - fMin) * i) / Math.max(1, count - 1);
  return out;
}

/** |DFT| of `samples` (spacing dt, s) at each frequency (Hz). Hann-windowed by default, for a
 * record that is still ringing at its ends; "none" for a transient that has died away inside the
 * record (a transfer function: a window would weight early and late arrivals differently). */
export function spectrum(samples: ArrayLike<number>, dt: number, frequencies: ArrayLike<number>, window: "hann" | "none" = "hann"): Float64Array {
  const n = samples.length;
  const windowed = new Float64Array(n);
  for (let i = 0; i < n; i++) windowed[i] = samples[i]! * (window === "none" ? 1 : 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / Math.max(1, n - 1)));
  const out = new Float64Array(frequencies.length);
  for (let j = 0; j < frequencies.length; j++) {
    const w = 2 * Math.PI * frequencies[j]! * dt;
    const coeff = 2 * Math.cos(w);
    let s1 = 0;
    let s2 = 0;
    for (let i = 0; i < n; i++) {
      const s0 = windowed[i]! + coeff * s1 - s2;
      s2 = s1;
      s1 = s0;
    }
    out[j] = Math.sqrt(Math.max(0, s1 * s1 + s2 * s2 - coeff * s1 * s2));
  }
  return out;
}

export interface Peak {
  frequency: number;
  magnitude: number;
}

/** Local maxima of a spectrum at least `minRelative` of its largest, strongest first, each
 * refined by a parabola through it and its neighbours. A weaker maximum within `minSeparation`
 * (Hz) of a stronger one is the window's sidelobe, not a line, and is dropped: give it about
 * 2.5 / record length. */
export function peaks(
  frequencies: ArrayLike<number>,
  magnitudes: ArrayLike<number>,
  { count = 8, minRelative = 0.02, minSeparation = 0 } = {},
): Peak[] {
  let top = 0;
  for (let i = 0; i < magnitudes.length; i++) top = Math.max(top, magnitudes[i]!);
  const found: Peak[] = [];
  for (let i = 1; i < magnitudes.length - 1; i++) {
    const [a, b, c] = [magnitudes[i - 1]!, magnitudes[i]!, magnitudes[i + 1]!];
    if (!(b > a && b >= c) || b < minRelative * top) continue;
    const df = frequencies[i + 1]! - frequencies[i]!;
    const denom = a - 2 * b + c;
    const shift = denom !== 0 ? (0.5 * (a - c)) / denom : 0;
    found.push({ frequency: frequencies[i]! + shift * df, magnitude: b - 0.25 * (a - c) * shift });
  }
  const kept: Peak[] = [];
  for (const p of found.sort((a, b) => b.magnitude - a.magnitude)) {
    if (kept.every((k) => Math.abs(k.frequency - p.frequency) >= minSeparation)) kept.push(p);
  }
  return kept.slice(0, count);
}
