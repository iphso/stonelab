// Dissolved-species transport on the RANS grid (src/flow/species.ts).
import { describe, expect, it } from "vitest";
import { bubbleExchange, higbieK, solveSpecies, stephanVogtK, type BoundaryFace } from "../../src/flow/species";
import { solveBubbly } from "../../src/flow/drift";
import type { AxiGrid } from "../../src/flow/rans";

const still = (g: AxiGrid) => ({ grid: g, u: new Float64Array((g.nr + 1) * g.nz), w: new Float64Array(g.nr * (g.nz + 1)), nut: new Float64Array(g.nr * g.nz) });

describe("species transport", () => {
  it("still liquid between a source floor and a sink lid: linear profile, flux D A dc / H, series wall resistance", () => {
    const nr = 6, nz = 40, H = 0.04, R = 0.03, h = H / nz;
    const g: AxiGrid = { r0: 0, z0: 0, h: R / nr, nr, nz: Math.round(H / (R / nr)), fluid: new Uint8Array(nr * Math.round(H / (R / nr))).fill(1) };
    void h;
    const Hn = g.nz * g.h, A = Math.PI * R * R, D = 2e-9;
    const bc = (k: number) => (f: BoundaryFace) => (f.dir === "z" && f.sign < 0 ? { k, cw: 1 } : f.dir === "z" && f.sign > 0 ? { k, cw: 0 } : null);
    const r = solveSpecies(still(g), { D, Sct: 1, boundary: bc(1e3) });
    const into = r.faces.filter((f) => f.face.sign < 0 && f.face.dir === "z").reduce((s, f) => s + f.flux, 0);
    // the wall coefficient acts to the wall cell's centre, so the diffusion length is H - h
    expect(into / (D * A / (Hn - g.h))).toBeCloseTo(1, 3);
    // finite wall coefficients in series: 1 / (1/k + H/D + 1/k)
    const k = 1e-7, r2 = solveSpecies(still(g), { D, Sct: 1, boundary: bc(k) });
    const in2 = r2.faces.filter((f) => f.face.sign < 0 && f.face.dir === "z").reduce((s, f) => s + f.flux, 0);
    expect(in2 / (A / (2 / k + (Hn - g.h) / D))).toBeCloseTo(1, 3);
  });
  it("first-order sink in still liquid: the source wall's flux is sqrt(D S) A (thick layer)", () => {
    const nr = 4, h = 2e-5, nz = 500;
    const g: AxiGrid = { r0: 0, z0: 0, h, nr, nz, fluid: new Uint8Array(nr * nz).fill(1) };
    const D = 1e-8, S = 1e-2, A = Math.PI * (nr * h) ** 2;   // penetration sqrt(D/S) = 1 mm = 50 cells << 1 cm
    const r = solveSpecies(still(g), { D, Sct: 1, sink: new Float64Array(nr * nz).fill(S), boundary: (f) => (f.dir === "z" && f.sign < 0 ? { k: 1e3, cw: 1 } : null) });
    const into = r.faces.reduce((s, f) => s + f.flux, 0);
    expect(into / (Math.sqrt(D * S) * A)).toBeGreaterThan(0.97);
    expect(into / (Math.sqrt(D * S) * A)).toBeLessThan(1.03);
    expect(r.sinkTotal / into).toBeCloseTo(1, 6);       // conservation
  });
  it("in a gas-stirred cell the species is conserved and stirring raises the wall exchange", () => {
    const nr = 16, nz = 24, h = 0.004;
    const g: AxiGrid = { r0: 0, z0: 0, h, nr, nz, fluid: new Uint8Array(nr * nz).fill(1) };
    const src = new Float64Array(nr * nz); src[0] = 1e-5;
    const flow = solveBubbly(g, src, { drift: { dBubble: 0.005 }, rans: { nu: 1e-6 }, vRef: 0.1, outer: 25 }).flow;
    const D = 1e-9;
    const bc = (f: BoundaryFace) => (f.dir === "z" && f.sign < 0 ? { k: 1e-5, cw: 1 } : f.dir === "z" && f.sign > 0 ? { k: 1e-5, cw: 0 } : null);
    const stirred = solveSpecies(flow, { D, Sct: 0.7, boundary: bc });
    const quiet = solveSpecies(still(g), { D, Sct: 0.7, boundary: bc });
    const net = stirred.faces.reduce((s, f) => s + f.flux, 0), floor = stirred.faces.filter((f) => f.face.sign < 0 && f.face.dir === "z").reduce((s, f) => s + f.flux, 0);
    expect(Math.abs(net) / floor).toBeLessThan(1e-8);
    const floorQ = quiet.faces.filter((f) => f.face.sign < 0 && f.face.dir === "z").reduce((s, f) => s + f.flux, 0);
    expect(floor / floorQ).toBeGreaterThan(5);
  }, 120000);
  it("bubble closures: Stephan-Vogt and Higbie values, exchange fields", () => {
    // hand-evaluated: VG 1 mm/s, d_b 1 mm, nu 1.2e-6, D 5e-9 (Sc 240)
    expect(stephanVogtK(1e-3, 1e-3, 1.2e-6, 5e-9)).toBeCloseTo(0.925 * Math.sqrt(1e-6 / 1.2e-6) * 240 ** 0.487 * 5e-6, 12);
    expect(higbieK(5e-9, 0.25, 1e-3)).toBeCloseTo(2 * Math.sqrt(1.25e-9 / (Math.PI * 1e-3)), 12);
    const alpha = Float64Array.from([0.1, 0.2, 0.3]), fluid = [1, 0, 1];
    const { sink, Dextra } = bubbleExchange(alpha, fluid, { D: 5e-9, slip: 0.25, dB: 1e-3 });
    const kL = higbieK(5e-9, 0.25, 1e-3);
    expect(sink[0]).toBeCloseTo((kL * 6 * 0.1) / 1e-3, 12);
    expect(sink[1]).toBe(0);
    expect(Dextra[2]).toBeCloseTo(0.6 * 0.3 * 1e-3 * 0.25, 15);
  });
});
