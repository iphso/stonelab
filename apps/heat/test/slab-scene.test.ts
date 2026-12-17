import { describe, expect, it } from "vitest";
import { slabTransmission } from "@stonelab/physics/em/yee";
import { reflectionFromEnvelope, slabConductivity, slabMaterials, waveThickness, SLAB_START, LENGTH } from "../src/slab/scene.js";

describe("the slab scene", () => {
  const slab = { permittivity: 4, thickness: 20, lossTangent: 0.01, lossAt: 5e9 };

  it("fills exactly the slab's cells", () => {
    const { permittivity, conductivity, material } = slabMaterials(slab, 3);
    const layer = 9;
    expect(permittivity[layer * (SLAB_START - 1)]).toBe(1);
    expect(permittivity[layer * SLAB_START]).toBe(4);
    expect(permittivity[layer * (SLAB_START + 19)]).toBe(4);
    expect(permittivity[layer * (SLAB_START + 20)]).toBe(1);
    expect(material.reduce((a, b) => a + b, 0)).toBe(20 * layer);
    expect(conductivity[layer * SLAB_START]).toBe(Math.fround(slabConductivity(slab)));
    expect(permittivity.length).toBe(layer * LENGTH);
  });

  it("puts the loss tangent at the stated frequency", () => {
    // sigma / (omega eps0 eps_r) at lossAt is the loss tangent
    const sigma = slabConductivity(slab);
    expect(sigma / (2 * Math.PI * 5e9 * 8.8541878128e-12 * 4)).toBeCloseTo(0.01, 6);
  });

  it("sizes half- and quarter-wave slabs the Airy formula agrees with", () => {
    const half = waveThickness(4, 3e9, 0.5);
    expect(slabTransmission(4, half * 1e-3, 3e9).t).toBeCloseTo(1, 9);
    const quarter = waveThickness(4, 3e9, 0.25);
    expect(slabTransmission(4, quarter * 1e-3, 3e9).r).toBeCloseTo(0.6, 9);
  });

  it("reads |Gamma| from a standing wave's envelope", () => {
    // incident 1, reflected 0.3: the envelope swings between 0.7 and 1.3
    const env = Array.from({ length: 200 }, (_, k) => Math.hypot(1 + 0.3 * Math.cos(0.2 * k), 0.3 * Math.sin(0.2 * k)));
    expect(reflectionFromEnvelope(env, 0, 200)).toBeCloseTo(0.3, 3);
    expect(reflectionFromEnvelope([0, 0], 0, 2)).toBeNull();
  });
});
