import { describe, expect, it } from "vitest";
import { preethamSky, skyRadiance } from "../../src/liquid/sky.js";

type Vec3 = [number, number, number];
const norm = (v: Vec3): Vec3 => {
  const l = Math.hypot(...v);
  return [v[0] / l, v[1] / l, v[2] / l];
};
const luminance = (c: Vec3) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

describe("preethamSky", () => {
  const noon = norm([0.3, 0.9, 0.3]);
  const sky = preethamSky(noon, 3, 0.4);

  it("puts the requested brightness at the zenith, in blue", () => {
    const z = skyRadiance(sky, noon, [0, 1, 0]);
    expect(luminance(z)).toBeCloseTo(0.4, 2);
    expect(z[2]).toBeGreaterThan(z[0]);
  });

  it("brightens towards the sun and towards the horizon", () => {
    const zenith = luminance(skyRadiance(sky, noon, [0, 1, 0]));
    const nearSun = luminance(skyRadiance(sky, noon, norm([0.35, 0.85, 0.3])));
    const awayHorizon = luminance(skyRadiance(sky, noon, norm([-1, 0.05, -1])));
    const awayHigher = luminance(skyRadiance(sky, noon, norm([-1, 1.4, -1])));
    expect(nearSun).toBeGreaterThan(1.5 * zenith);
    expect(awayHorizon).toBeGreaterThan(awayHigher);
  });

  it("reddens the horizon under a low sun", () => {
    const low = norm([-0.6, 0.1, -0.75]);
    const evening = preethamSky(low, 4, 0.2);
    const towardSun = skyRadiance(evening, low, norm([-0.6, 0.05, -0.75]));
    const zenith = skyRadiance(evening, low, [0, 1, 0]);
    expect(towardSun[0] / towardSun[2]).toBeGreaterThan(zenith[0] / zenith[2]);
    for (const c of [...towardSun, ...zenith]) expect(Number.isFinite(c)).toBe(true);
  });
});
