import { describe, expect, it } from "vitest";
import { registerBodyKind, type BodyConfig } from "../../src/solver3d/bodies.js";
import { resolveConfig, type Solver3DConfig } from "../../src/solver3d/config.js";
import { buildMask, gridGeom, makeSdf, MASK, sdfWgsl } from "../../src/solver3d/geometry.js";

// A toy body kind: a sphere of radius `r` centred on the axis at height `z` (m), periodic in z.
registerBodyKind("test-sphere", {
  build(cfg, { lz, index }) {
    const { z, r } = cfg as BodyConfig & { z: number; r: number };
    const near = (dz: number) => (lz > 0 ? dz - lz * Math.round(dz / lz) : dz);
    const fn = `testSphere${index}`;
    const decls = [`fn ${fn}(p: vec3f) -> f32 {`, `  var dz = p.z - ${z};`, ...(lz > 0 ? [`  dz -= ${lz} * round(dz / ${lz});`] : []),
      `  return length(vec3f(p.x, p.y, dz)) - ${r};`, `}`].join("\n");
    return {
      electrode: (potential, name) => ({ name, potential, sdf: (x, y, zz) => Math.hypot(x, y, near(zz - z)) - r }),
      wgsl: { decls, fn },
    };
  },
});

const base = (bodies: BodyConfig[]): Solver3DConfig => ({
  grid: { nx: 16, ny: 16, nz: 16, h: 0.01, hz: 0.01 }, geometry: { tube: { radius: 0.06 }, bodies },
  fluid: { nu: 1.5e-5 }, time: { tEnd: 1 },
});

describe("solver3d bodies (registered body kinds)", () => {
  it("a body enters the host SDF, the WGSL SDF and the flow mask", () => {
    const c = resolveConfig(base([{ kind: "test-sphere", z: 0.08, r: 0.03 }]));
    const sdf = makeSdf(c);
    expect(sdf(0, 0, 0.08)).toBeCloseTo(-0.03, 12);          // the sphere's centre: inside the body
    expect(sdf(0, 0, 0.08 + 0.16)).toBeCloseTo(-0.03, 12);   // periodic image (lz = 0.16)
    expect(sdf(0.045, 0, 0.0)).toBeCloseTo(0.015, 12);        // tube wall nearer than the sphere
    const w = sdfWgsl(c);
    expect(w).toContain("fn testSphere0(p: vec3f) -> f32");
    expect(w).toContain("d = min(d, testSphere0(p));");
    const g = gridGeom(c);
    const mask = buildMask(g, sdf);
    const centre = (i: number, j: number, k: number) => mask[i + g.nx * (j + g.ny * k)]! & MASK.CENTRE;
    expect(centre(8, 8, 8)).toBe(0);                          // cell at (0.005, 0.005, 0.085): in the sphere
    expect(centre(8, 8, 15)).not.toBe(0);                     // (.., 0.155): fluid between the images
  });

  it("an unregistered kind fails with a pointer to the plugin mechanism", () => {
    expect(() => makeSdf(resolveConfig(base([{ kind: "nope" }])))).toThrow(/unknown body kind "nope".*--plugin/);
  });
});
