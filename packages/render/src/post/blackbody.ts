// Blackbody emission colour: Planck's law integrated against the CIE 1931 2-degree colour
// matching functions, then to linear sRGB. Fire, embers, molten metal and anything hot reads
// its colour from here (Nguyen, Fedkiw & Jensen 2002 render fire the same way).
//
// The matching functions are Wyman, Sloan & Shirley's multi-lobe Gaussian fit ("Simple
// Analytic Approximations to the CIE XYZ Color Matching Functions", JCGT 2(2), 2013) -- close
// to the tabulated data and no table to ship.
//
// Chromatic adaptation: a real 1500 K flame is deep orange next to daylight, but the eye
// adapts to a fire's own light, and fire photographed or seen at night reads yellow-white at
// the core. `whitePoint` adapts the blackbody at that temperature to white (Bradford), the
// knob Nguyen et al. describe for picking the "visual" adaptation.

const H = 6.62607015e-34;
const C = 2.99792458e8;
const KB = 1.380649e-23;

const lobe = (x: number, mu: number, s1: number, s2: number) => {
  const t = (x - mu) / (x < mu ? s1 : s2);
  return Math.exp(-0.5 * t * t);
};

/** CIE 1931 2-degree x-bar, y-bar, z-bar at wavelength `nm` (multi-lobe fit). */
export function cieXyzBar(nm: number): [number, number, number] {
  return [
    1.056 * lobe(nm, 599.8, 37.9, 31.0) + 0.362 * lobe(nm, 442.0, 16.0, 26.7) - 0.065 * lobe(nm, 501.1, 20.4, 26.2),
    0.821 * lobe(nm, 568.8, 46.9, 40.5) + 0.286 * lobe(nm, 530.9, 16.3, 31.1),
    1.217 * lobe(nm, 437.0, 11.8, 36.0) + 0.681 * lobe(nm, 459.0, 26.0, 13.8),
  ];
}

/** Spectral radiance B(lambda, T) in W / (sr m^2 m). */
export function planck(nm: number, kelvin: number): number {
  const l = nm * 1e-9;
  return (2 * H * C * C) / (l ** 5 * Math.expm1((H * C) / (l * KB * kelvin)));
}

/** CIE XYZ of a blackbody at `kelvin` (absolute; Y in arbitrary but consistent units). */
export function blackbodyXyz(kelvin: number): [number, number, number] {
  let x = 0, y = 0, z = 0;
  for (let nm = 360; nm <= 830; nm += 1) {
    const b = planck(nm, kelvin);
    const [xb, yb, zb] = cieXyzBar(nm);
    x += b * xb;
    y += b * yb;
    z += b * zb;
  }
  return [x * 1e-9, y * 1e-9, z * 1e-9];
}

export function xyzToLinearSrgb([x, y, z]: readonly number[]): [number, number, number] {
  return [
    3.2404542 * x! - 1.5371385 * y! - 0.4985314 * z!,
    -0.969266 * x! + 1.8760108 * y! + 0.041556 * z!,
    0.0556434 * x! - 0.2040259 * y! + 1.0572252 * z!,
  ];
}

const BRADFORD = [0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296];
const BRADFORD_INV = [0.9869929, -0.1470543, 0.1599627, 0.4323053, 0.5183603, 0.0492912, -0.0085287, 0.0400428, 0.9684867];
const D65 = [0.95047, 1, 1.08883];
const mul = (m: number[], v: readonly number[]): [number, number, number] => [
  m[0]! * v[0]! + m[1]! * v[1]! + m[2]! * v[2]!,
  m[3]! * v[0]! + m[4]! * v[1]! + m[5]! * v[2]!,
  m[6]! * v[0]! + m[7]! * v[1]! + m[8]! * v[2]!,
];

/** Bradford adaptation of `xyz` from the white `from` (XYZ) to D65. */
export function adaptToD65(xyz: readonly number[], from: readonly number[]): [number, number, number] {
  const s = mul(BRADFORD, from), d = mul(BRADFORD, D65), c = mul(BRADFORD, xyz);
  return mul(BRADFORD_INV, [(c[0] * d[0]!) / s[0], (c[1] * d[1]!) / s[1], (c[2] * d[2]!) / s[2]]);
}

export interface BlackbodyLutOptions {
  /** Temperature range the table covers (K). Default 600..6000. */
  minKelvin?: number;
  maxKelvin?: number;
  /** Entries. Default 256. */
  size?: number;
  /** Adapt so a blackbody at this temperature is white; 0 = no adaptation (daylight eye). */
  whitePoint?: number;
}

/**
 * RGBA float table, entry i at T = min + (max-min) * i/(size-1):
 *   rgb  linear sRGB chromaticity, scaled so the brightest channel is 1 (clamped at 0)
 *   a    log2 of luminance Y relative to Y at 1500 K
 * A shader takes radiance = rgb * exp2(a * gamma) * exposure: gamma = 1 is physical, below 1
 * compresses the ~10^4 range between an ember and a white-hot core into something a display
 * and a tonemapper can carry.
 */
export function blackbodyLut(options: BlackbodyLutOptions = {}): { data: Float32Array<ArrayBuffer>; minKelvin: number; maxKelvin: number; size: number } {
  const minKelvin = options.minKelvin ?? 600;
  const maxKelvin = options.maxKelvin ?? 6000;
  const size = options.size ?? 256;
  const white = options.whitePoint ? blackbodyXyz(options.whitePoint) : null;
  const yRef = blackbodyXyz(1500)[1];
  const data = new Float32Array(size * 4);
  for (let i = 0; i < size; i++) {
    const t = minKelvin + ((maxKelvin - minKelvin) * i) / (size - 1);
    let xyz = blackbodyXyz(t);
    const y = xyz[1];
    if (white) xyz = adaptToD65(xyz, white);
    const rgb = xyzToLinearSrgb(xyz).map((c) => Math.max(0, c));
    const peak = Math.max(...rgb, 1e-30);
    data.set([rgb[0]! / peak, rgb[1]! / peak, rgb[2]! / peak, Math.log2(y / yRef)], i * 4);
  }
  return { data, minKelvin, maxKelvin, size };
}

/** CIE xy chromaticity of a blackbody (for tests against the Planckian locus). */
export function blackbodyChromaticity(kelvin: number): [number, number] {
  const [x, y, z] = blackbodyXyz(kelvin);
  return [x / (x + y + z), y / (x + y + z)];
}

/** Float32 -> float16 bits (round to nearest), for uploading the table as rgba16float. */
export function toHalf(v: number): number {
  const f = new Float32Array([v]);
  const u = new Uint32Array(f.buffer)[0]!;
  const sign = (u >>> 16) & 0x8000;
  let exp = ((u >>> 23) & 0xff) - 127 + 15;
  let mant = u & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >> (1 - exp);
    return sign | ((mant + 0x1000) >> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  mant += 0x1000;
  if (mant & 0x800000) {
    mant = 0;
    exp += 1;
    if (exp >= 31) return sign | 0x7c00;
  }
  return sign | (exp << 10) | (mant >> 13);
}

export function toHalfArray(data: Float32Array): Uint16Array {
  const out = new Uint16Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = toHalf(data[i]!);
  return out;
}
