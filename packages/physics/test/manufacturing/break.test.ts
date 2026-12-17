import { describe, expect, it } from "vitest";
import { sliceGcode, type SliceOptions } from "../../src/manufacturing/fdm/slice";
import { reconstruct } from "../../src/manufacturing/fdm/compare";
import { breakField, breakLamina, breakModel, PLA_BREAK } from "../../src/manufacturing/fdm/failure";

const M = { name: "PLA", E: 3e9, nu: 0.35, density: 1240 };
const o: SliceOptions = { min: [0, 0, 0], max: [20, 20, 6], layer: 0.3, bead: 0.5, walls: 2, angles: [45, -45], density: 1, skins: 3, speed: 50, nozzleT: 210, bedT: 60, fan: 1 };
const ring = (x: number, y: number, z: number) => Math.max(Math.abs(Math.hypot(x - 10, y - 10) - 7) - 2.5, -z, z - 6);
describe("slicing an implicit shape", () => {
  it("a solid ring: the plastic laid is the ring's volume, and stays inside it", () => {
    const r = reconstruct(sliceGcode(ring, o), { h: 3e-4, material: M }), V = Math.PI * (9.5 ** 2 - 4.5 ** 2) * 6;
    expect(r.deposit.audit.commanded * 1e9 / V).toBeGreaterThan(0.95); expect(r.deposit.audit.commanded * 1e9 / V).toBeLessThan(1.03);
    expect(r.deposit.audit.overfill / r.deposit.audit.commanded).toBeLessThan(0.03); // sharp gaps between wall and infill ends
    for (let i = 0; i < r.beads.n; i++) { const x = r.beads.p[6 * i]! * 1e3 - 60, y = r.beads.p[6 * i + 1]! * 1e3 - 60, d = Math.hypot(x - 10, y - 10); expect(d).toBeGreaterThan(4.5 + 0.2); expect(d).toBeLessThan(9.5 - 0.2); }
  });
  it("sparse infill is closed by skins above and below, and uses less", () => {
    const solid = reconstruct(sliceGcode(ring, o), { h: 3e-4, material: M }).mass, text = sliceGcode(ring, { ...o, density: 0.2 }), sparse = reconstruct(text, { h: 3e-4, material: M }).mass;
    expect(sparse).toBeLessThan(0.85 * solid); const L = text.split(";LAYER_CHANGE"); expect(L[1]).not.toContain("Internal infill"); expect(L[10]).toContain("Internal infill"); expect(L[10]).not.toContain("Solid infill"); expect(L[20]).not.toContain("Internal infill");
  });
  it("a bead-direction field: each region filled along its own direction, the same plastic, seams where they meet", () => {
    const q: SliceOptions = { ...o, walls: 1, skins: 0, angles: [0] }, half = (x: number) => (x < 10 ? 30 : 120), text = sliceGcode(ring, { ...q, dir: (x) => half(x) });
    const r = reconstruct(text, { h: 3e-4, material: M }), plain = reconstruct(sliceGcode(ring, q), { h: 3e-4, material: M });
    expect(Math.abs(r.mass / plain.mass - 1)).toBeLessThan(0.03);
    // Infill moves: the direction of each, by the side of the ring it is on (bed x - 60).
    let px = 0, py = 0, inf = false, n = 0; const bad: string[] = [];
    for (const l of text.split("\n")) {
      if (l.startsWith(";TYPE:")) inf = l.includes("infill");
      const m = /^G1 X([\d.-]+) Y([\d.-]+)( E)?/.exec(l); if (!m) continue; const x = +m[1]!, y = +m[2]!;
      if (m[3] && inf && Math.hypot(x - px, y - py) > 1) { const a = ((Math.atan2(y - py, x - px) * 180) / Math.PI + 360) % 180, want = half((x + px) / 2 - 60); n++; if (Math.abs(a - want) > 0.5 && (x - 70) * (px - 70) > 0) bad.push(l); }
      px = x; py = y;
    }
    expect(n).toBeGreaterThan(100); expect(bad).toEqual([]);
    expect(sliceGcode(ring, { ...q, dir: () => 0 })).toContain("Internal infill"); // a constant field is one region
  });
  it("stream paths: beads follow a curving field with no seams, the same plastic", () => {
    // Circumferential beads around the ring's centre (bed 70, 70 -> slicing frame 10, 10): every infill move tangent.
    const q: SliceOptions = { ...o, walls: 1, skins: 0, angles: [0] }, circ = (x: number, y: number) => (Math.atan2(y - 10, x - 10) * 180) / Math.PI + 90;
    const text = sliceGcode(ring, { ...q, dir: circ, paths: "stream" }), r = reconstruct(text, { h: 3e-4, material: M }), V = Math.PI * (9.5 ** 2 - 4.5 ** 2) * 6, a = r.deposit.audit;
    expect((a.commanded * 1e9) / V).toBeGreaterThan(0.95); expect((a.commanded * 1e9) / V).toBeLessThan(1.03); expect(a.overfill / a.commanded).toBeLessThan(0.03);
    let px = 0, py = 0, inf = false, n = 0, off = 0;
    for (const l of text.split("\n")) {
      if (l.startsWith(";TYPE:")) inf = l.includes("infill");
      const m = /^G1 X([\d.-]+) Y([\d.-]+)( E)?/.exec(l); if (!m) continue; const x = +m[1]!, y = +m[2]!;
      if (m[3] && inf && Math.hypot(x - px, y - py) > 0.3) { n++; const a = Math.atan2(y - py, x - px), w = circ((x + px) / 2 - 60, (y + py) / 2 - 60) * Math.PI / 180, d = Math.abs(Math.sin(a - w)); if (d > Math.sin((10 * Math.PI) / 180)) off++; }
      px = x; py = y;
    }
    expect(n).toBeGreaterThan(50); expect(off / n).toBeLessThan(0.02);
  });
});
describe("a part that can break", () => {
  it("lamina: solid bead has bulk strength along, weld strength across; every entry is admissible", () => {
    const q = breakLamina(PLA_BREAK, 0, 1); expect(q.T[0]).toBeCloseTo(55, 9); expect(q.T[1]).toBeCloseTo(33, 9); expect(q.T[2]).toBeCloseTo(33, 9); expect(q.E[0]).toBeCloseTo(3000, 6);
    for (let v = 0; v <= 0.9; v += 0.05) for (let f = 0.5; f <= 1; f += 0.1) { const p = breakLamina(PLA_BREAK, v, f), r = (a: number, b: number) => Math.sqrt(p.E[b]! / p.E[a]!), a = p.nu[0] * r(0, 1), b = p.nu[1] * r(0, 2), c = p.nu[2] * r(1, 2); expect(1 - a * a - b * b - c * c - 2 * a * b * c).toBeGreaterThan(0.1); }
  });
  it("keeps the plastic, and pads keep stiffness but not cracks", () => {
    const r = reconstruct(sliceGcode(ring, o), { h: 3e-4, material: M }), f = breakField(r.deposit, PLA_BREAK); let v = 0; for (const p of f.phi) v += p;
    expect(Math.abs((v * f.h[0] * f.h[1] * f.h[2]) / (r.deposit.audit.commanded * 1e9) - 1)).toBeLessThan(0.02);
    const m = breakModel(f, () => [0, 0, 0], (x) => x[2] < 1), c = f.mat.findIndex((q) => q >= 0); expect(m.palette[m.mat[c]!]!.E).toEqual(f.palette[f.mat[c]!]!.E); expect(m.palette[m.mat[c]!]!.T[0]).toBeGreaterThan(100 * f.palette[f.mat[c]!]!.T[0]);
    const g = { ...f, palette: f.palette.map((q) => ({ ...q, crush: [70, 70, 70] as const })) }, w = breakModel(g, () => [0, 0, 0], (x) => x[2] < 1); expect(w.palette[w.mat[c]!]!.crush![0]).toBeGreaterThan(7000); // or a foot crushes under its own line of contact
  });
});
