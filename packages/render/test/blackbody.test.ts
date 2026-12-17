import { describe, expect, it } from "vitest";
import { blackbodyChromaticity, blackbodyLut, blackbodyXyz, cieXyzBar, toHalf } from "../src/post/blackbody.js";

describe("blackbody", () => {
  it("CIE fit peaks where the tabulated functions do", () => {
    // y-bar peaks at 555 nm with value ~1.0
    let best = 0, at = 0;
    for (let nm = 400; nm <= 700; nm++) if (cieXyzBar(nm)[1] > best) [best, at] = [cieXyzBar(nm)[1], nm];
    expect(at).toBeGreaterThan(550);
    expect(at).toBeLessThan(562);
    expect(best).toBeCloseTo(1.0, 1);
  });

  it("chromaticity lies on the Planckian locus", () => {
    // CIE 1931 xy of the Planckian locus (Kim et al. cubic spline / tabulated values)
    const locus: [number, number, number][] = [
      [2000, 0.5267, 0.4133],
      [3000, 0.4369, 0.4041],
      [4000, 0.3805, 0.3768],
      [6500, 0.3135, 0.3237],
    ];
    for (const [t, x, y] of locus) {
      const [cx, cy] = blackbodyChromaticity(t);
      expect(Math.abs(cx - x), `${t} K x`).toBeLessThan(0.006);
      expect(Math.abs(cy - y), `${t} K y`).toBeLessThan(0.006);
    }
  });

  it("luminance climbs steeply with temperature", () => {
    const y1 = blackbodyXyz(1000)[1], y2 = blackbodyXyz(2000)[1];
    expect(y2 / y1).toBeGreaterThan(300);
  });

  it("LUT: red at low T, near white when adapted to its own white point", () => {
    const { data, size, minKelvin, maxKelvin } = blackbodyLut({ whitePoint: 2500 });
    const at = (k: number) => Math.round(((k - minKelvin) / (maxKelvin - minKelvin)) * (size - 1)) * 4;
    const lo = at(900);
    expect(data[lo]).toBeCloseTo(1, 5);
    expect(data[lo + 2]!).toBeLessThan(0.05);
    const w = at(2500);
    for (let c = 0; c < 3; c++) expect(data[w + c]!).toBeGreaterThan(0.95);
    // log-luminance is 0 at the 1500 K reference and increasing
    for (let i = 1; i < size; i++) expect(data[i * 4 + 3]!).toBeGreaterThan(data[(i - 1) * 4 + 3]!);
  });

  it("toHalf rounds trips common values", () => {
    expect(toHalf(1)).toBe(0x3c00);
    expect(toHalf(-2)).toBe(0xc000);
    expect(toHalf(0.5)).toBe(0x3800);
    expect(toHalf(65504)).toBe(0x7bff);
    expect(toHalf(1e9)).toBe(0x7c00);
  });
});
