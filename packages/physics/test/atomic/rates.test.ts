import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates } from "../../src/atomic";

const d = JSON.parse(readFileSync(fileURLToPath(new URL("../plasma/fixtures/rates_deuterium.json", import.meta.url)), "utf8"));
const H = new HydrogenRates(d);

describe("HydrogenRates (radas / OpenADAS deuterium)", () => {
  it("reproduces table nodes exactly and the xarray-interpolated values closely", () => {
    const i = 30, j = 40;
    expect(H.ionisation.at(d.Te[i], d.ne[j]) / d.ionisation[i][j]).toBeCloseTo(1, 10);
    // xarray's (linear) interp at (10 eV, 1e20): the log-log spline differs only by scheme.
    expect(H.ionisation.at(10, 1e20) / 9.999391745000677e-15).toBeCloseTo(1, 2);
    expect(H.recombination.at(1, 1e20) / 1.5821817705663911e-18).toBeCloseTo(1, 1);
    expect(H.chargeExchange.at(10, 1e20) / 1.5261075337339227e-14).toBeCloseTo(1, 2);
  });
  it("clamps outside the table", () => {
    const top = d.Te[d.Te.length - 1];
    expect(H.ionisation.at(1e6, 1e20) / H.ionisation.at(top, 1e20)).toBeCloseTo(1, 12);
  });
});
