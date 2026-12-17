/**
 * Daylight sky: the analytic model of Preetham, Shirley & Smits, "A Practical Analytic Model
 * for Daylight" (SIGGRAPH 1999). Sky luminance Y and chromaticity x, y each follow the Perez
 * formula
 *
 *   F(theta, gamma) = (1 + A e^(B / cos theta)) (1 + C e^(D gamma) + E cos^2 gamma)
 *
 * (theta: the view direction's angle from the zenith; gamma: its angle from the sun),
 * relative to its value at the zenith, with coefficients and zenith values fitted as
 * functions of the atmosphere's turbidity T and the sun's height. The CPU fits them per look;
 * the shader (render-shaders.ts physicalSky) evaluates the formula per ray. Near the horizon
 * the chromaticity fit drifts to pink, so it is held at its value a little above it.
 */

type Vec3 = [number, number, number];

/** cos(theta) below which the sky's chromaticity (not its luminance) stops changing: ~9 deg. */
const HORIZON_TINT_COS = 0.15;

export interface SkyCoefficients {
  /** Perez A..E, each for (Y, x, y). */
  A: Vec3;
  B: Vec3;
  C: Vec3;
  D: Vec3;
  E: Vec3;
  /** (Y, x, y) at the zenith, divided by F(0, sun's zenith angle): the formula's scale. */
  zenith: Vec3;
  /** Multiplies Y so the zenith comes out at the requested brightness. */
  scale: number;
}

/** The Perez coefficients and zenith values for turbidity `turbidity` (2: very clear, 6:
 * hazy) and the sun towards `sun`, scaled so the zenith's luminance is `brightness`. */
export function preethamSky(sun: readonly [number, number, number], turbidity: number, brightness: number): SkyCoefficients {
  const T = turbidity;
  const len = Math.hypot(...sun);
  // The fit misbehaves with the sun below the horizon: hold it just above.
  const thetaS = Math.min(Math.acos(Math.max(-1, Math.min(1, sun[1] / len))), Math.PI / 2 - 0.02);
  const A: Vec3 = [0.1787 * T - 1.463, -0.0193 * T - 0.2592, -0.0167 * T - 0.2608];
  const B: Vec3 = [-0.3554 * T + 0.4275, -0.0665 * T + 0.0008, -0.095 * T + 0.0092];
  const C: Vec3 = [-0.0227 * T + 5.3251, -0.0004 * T + 0.2125, -0.0079 * T + 0.2102];
  const D: Vec3 = [0.1206 * T - 2.5771, -0.0641 * T - 0.8989, -0.0441 * T - 1.6537];
  const E: Vec3 = [-0.067 * T + 0.3703, -0.0033 * T + 0.0452, -0.0109 * T + 0.0529];

  const chi = (4 / 9 - T / 120) * (Math.PI - 2 * thetaS);
  const Yz = (4.0453 * T - 4.971) * Math.tan(chi) - 0.2155 * T + 2.4192;
  const t3 = thetaS ** 3;
  const t2 = thetaS ** 2;
  const xz =
    T * T * (0.00166 * t3 - 0.00375 * t2 + 0.00209 * thetaS) +
    T * (-0.02903 * t3 + 0.06377 * t2 - 0.03202 * thetaS + 0.00394) +
    (0.11693 * t3 - 0.21196 * t2 + 0.06052 * thetaS + 0.25886);
  const yz =
    T * T * (0.00275 * t3 - 0.0061 * t2 + 0.00317 * thetaS) +
    T * (-0.04214 * t3 + 0.0897 * t2 - 0.04153 * thetaS + 0.00516) +
    (0.15346 * t3 - 0.26756 * t2 + 0.0667 * thetaS + 0.26688);

  // F at the zenith (theta = 0, gamma = the sun's zenith angle), per channel.
  const f0 = [0, 1, 2].map((c) => (1 + A[c]! * Math.exp(B[c]!)) * (1 + C[c]! * Math.exp(D[c]! * thetaS) + E[c]! * Math.cos(thetaS) ** 2));
  const zenith: Vec3 = [Yz / f0[0]!, xz / f0[1]!, yz / f0[2]!];
  return { A, B, C, D, E, zenith, scale: brightness / Math.max(Yz, 1e-3) };
}

/** Linear sRGB of the sky towards `dir` (unit, above the horizon): the shader's physicalSky,
 * for tests. */
export function skyRadiance(sky: SkyCoefficients, sun: readonly [number, number, number], dir: readonly [number, number, number]): Vec3 {
  const len = Math.hypot(...sun);
  const cosTheta = [Math.max(dir[1], 0.02), Math.max(dir[1], HORIZON_TINT_COS), Math.max(dir[1], HORIZON_TINT_COS)];
  const cosGamma = Math.max(-1, Math.min(1, (dir[0] * sun[0] + dir[1] * sun[1] + dir[2] * sun[2]) / len));
  const gamma = Math.acos(cosGamma);
  const [Y, x, y] = [0, 1, 2].map(
    (c) => sky.zenith[c]! * (1 + sky.A[c]! * Math.exp(sky.B[c]! / cosTheta[c]!)) * (1 + sky.C[c]! * Math.exp(sky.D[c]! * gamma) + sky.E[c]! * cosGamma * cosGamma),
  ) as Vec3;
  const lum = Y * sky.scale;
  const X = (x / y) * lum;
  const Z = ((1 - x - y) / y) * lum;
  return [3.2406 * X - 1.5372 * lum - 0.4986 * Z, -0.9689 * X + 1.8758 * lum + 0.0415 * Z, 0.0557 * X - 0.204 * lum + 1.057 * Z];
}

/** WGSL: `physicalSky(rd) -> vec3f`, linear sRGB, from the VIEW uniforms skyA..skyE,
 * skyZenith, skyScale and lightDir (the same formula as skyRadiance). */
export const PHYSICAL_SKY_WGSL = /* wgsl */ `
fn physicalSky(rd: vec3f) -> vec3f {
  let cosTheta = max(vec3f(rd.y), vec3f(0.02, ${HORIZON_TINT_COS}, ${HORIZON_TINT_COS}));
  let cosGamma = clamp(dot(rd, view.lightDir), -1.0, 1.0);
  let gamma = acos(cosGamma);
  let f = (vec3f(1.0) + view.skyA * exp(view.skyB / cosTheta)) * (vec3f(1.0) + view.skyC * exp(view.skyD * gamma) + view.skyE * cosGamma * cosGamma);
  let Yxy = view.skyZenith * f;
  let lum = Yxy.x * view.skyScale;
  let X = Yxy.y / Yxy.z * lum;
  let Z = (1.0 - Yxy.y - Yxy.z) / Yxy.z * lum;
  return max(vec3f(
    3.2406 * X - 1.5372 * lum - 0.4986 * Z,
    -0.9689 * X + 1.8758 * lum + 0.0415 * Z,
    0.0557 * X - 0.204 * lum + 1.057 * Z,
  ), vec3f(0.0));
}`;
