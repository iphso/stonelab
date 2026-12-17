import { describe, expect, it } from "vitest";
import { parseGcode } from "../../src/manufacturing/fdm/gcode.js";
import { distanceAt, plan } from "../../src/manufacturing/fdm/motion.js";
import { beadProgram, beadWidth, extractBeads, stadiumArea, type Beads } from "../../src/manufacturing/fdm/beads.js";
import { deposit, gridFor } from "../../src/manufacturing/fdm/deposit.js";

const beadsOf = (text: string, opts = {}): Beads => { const g = parseGcode(text, opts); const p = plan(g); return extractBeads(g, p.timed, p.duration); };
const moves = (text: string, opts = {}) => parseGcode(text, opts).items.flatMap((i) => (i.kind === "move" ? [i.move] : []));
const AF = (Math.PI * 1.75 ** 2) / 4;
/** Filament length for a stadium bead, mm. */
const eFor = (w: number, h: number, L: number) => (stadiumArea(w, h) * L) / AF;

describe("G-code semantics", () => {
  it("absolute and relative extrusion give the same program", () => {
    const a = moves("M82\nG92 E0\nG1 F600 X10 E1\nG1 X20 E2\nG92 E0\nG1 X30 E1");
    const r = moves("M83\nG1 F600 X10 E1\nG1 X20 E1\nG1 X30 E1");
    expect(a.map((m) => m.e)).toEqual([1, 1, 1]);
    expect(r.map((m) => m.e)).toEqual([1, 1, 1]);
  });
  it("G91 switches the extruder on Marlin and not on Klipper", () => {
    const t = "G90\nM82\nG92 E5\nG91\nG1 F600 X1 E6";
    expect(moves(t, { flavor: "marlin" })[0]!.e).toBeCloseTo(6);
    expect(moves(t, { flavor: "klipper" })[0]!.e).toBeCloseTo(1);
  });
  it("G92 on an axis relabels it without moving the machine", () => {
    const m = moves("G1 F600 X10\nG92 X0\nG1 X5");
    expect(m[1]!.a[0]).toBe(10);
    expect(m[1]!.b[0]).toBe(15);
  });
  it("arcs: length converges to the circle, feed is conserved, both directions and R form", () => {
    const len = (ms: ReturnType<typeof moves>) => ms.reduce((s, m) => s + Math.hypot(m.b[0] - m.a[0], m.b[1] - m.a[1]), 0);
    const pre = "M83\nG1 F600 X10 Y0\n";
    const ccw = moves(pre + "G3 X0 Y10 I-10 J0 E3").slice(1);
    const cw = moves(pre + "G2 X0 Y10 I-10 J0 E3").slice(1);
    expect(len(ccw) / (5 * Math.PI)).toBeCloseTo(1, 3);
    expect(len(cw) / (15 * Math.PI)).toBeCloseTo(1, 3);
    expect(ccw.reduce((s, m) => s + m.e, 0)).toBeCloseTo(3, 10);
    expect(len(moves(pre + "G3 X0 Y10 R10").slice(1)) / (5 * Math.PI)).toBeCloseTo(1, 3);
    expect(len(moves(pre + "G2 X0 Y10 R-10").slice(1)) / (15 * Math.PI)).toBeCloseTo(1, 3);
    expect(len(moves(pre + "G3 I-10 J0").slice(1)) / (20 * Math.PI)).toBeCloseTo(1, 3);
  });
  it("reports what it does not model", () => {
    const g = parseGcode("M900 K0.2\nM73 P1\nM73 P2\nSET_PRESSURE_ADVANCE ADVANCE=0.03");
    expect(g.unmodelled.get("M73")).toBe(2);
    expect(g.unmodelled.get("M900")).toBe(1);
    expect(g.unmodelled.get("SET_PRESSURE_ADVANCE")).toBe(1);
  });
  it("reads both slicer families' comments", () => {
    const p = moves("M83\n;LAYER_CHANGE\n;TYPE:External perimeter\n;WIDTH:0.45\n;HEIGHT:0.2\nG1 F600 X10 E1")[0]!;
    const b = moves("M83\n; CHANGE_LAYER\n; FEATURE: Outer wall\n; LINE_WIDTH: 0.42\n; LAYER_HEIGHT: 0.2\nG1 F600 X10 E1")[0]!;
    expect([p.feature, p.statedWidth, p.statedHeight, p.layer]).toEqual(["External perimeter", 0.45, 0.2, 0]);
    expect([b.feature, b.statedWidth, b.statedHeight, b.layer]).toEqual(["Outer wall", 0.42, 0.2, 0]);
  });
});

describe("motion", () => {
  const T = (t: string) => plan(parseGcode(t)).duration;
  it("single move: trapezoid and triangle closed forms", () => {
    expect(T("M204 S1000\nM205 J0.02\nG1 F6000 X100")).toBeCloseTo(100 / 100 + 100 / 1000, 10);
    expect(T("M204 S1000\nM205 J0.02\nG1 F6000 X2")).toBeCloseTo(2 * Math.sqrt(2 / 1000), 10);
  });
  it("a straight line split into pieces takes the same time", () => {
    const parts = Array.from({ length: 50 }, (_, i) => `G1 F6000 X${2 * (i + 1)}`).join("\n");
    expect(T("M204 S1000\nM205 J0.02\n" + parts)).toBeCloseTo(T("M204 S1000\nM205 J0.02\nG1 F6000 X100"), 8);
    // Classic jerk starts and stops at the jerk speed (8 mm/s): t = L/v + (v - vj)^2 / (a v).
    expect(T("M204 S1000\nM205 X8\nG1 F6000 X100")).toBeCloseTo(1 + (92 * 92) / (1000 * 100), 10);
    expect(T("M204 S1000\n" + parts)).toBeCloseTo(T("M204 S1000\nG1 F6000 X100"), 8);
  });
  it("Klipper corner speed equals square_corner_velocity at 90 degrees", () => {
    const { timed } = plan(parseGcode("SET_VELOCITY_LIMIT ACCEL=3000 SQUARE_CORNER_VELOCITY=5\nG1 F6000 X50\nG1 Y50", { flavor: "klipper" }));
    const m = timed.filter((x) => x.item.kind === "move");
    expect(m[0]!.vOut).toBeCloseTo(5, 6);
  });
  it("distance at the end of every move is its length, and profiles never exceed limits", () => {
    let s = 7; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
    const g = parseGcode("M204 S2000\nM205 J0.02\n" + Array.from({ length: 300 }, () => `G1 F${600 + 9000 * rnd()} X${100 * rnd()} Y${100 * rnd()}`).join("\n"));
    const { timed } = plan(g);
    let prev = 0;
    for (const x of timed) {
      if (x.item.kind !== "move") continue;
      const m = x.item.move;
      expect(distanceAt(x, x.t1)).toBeCloseTo(Math.hypot(m.b[0] - m.a[0], m.b[1] - m.a[1]), 6);
      expect(x.vCruise).toBeLessThanOrEqual(m.f + 1e-9);
      expect(x.vIn).toBeCloseTo(prev, 9);
      prev = x.vOut;
    }
    expect(prev).toBe(0);
  });
});

describe("beads and deposit", () => {
  it("stadium width inverts its area, and a starved bead is a round strand", () => {
    expect(beadWidth(stadiumArea(0.45, 0.2), 0.2).width).toBeCloseTo(0.45, 12);
    const s = beadWidth(0.02, 0.2);
    expect(s.width).toBeCloseTo(Math.sqrt(0.08 / Math.PI), 12);
  });
  it("derived width matches the slicer's stated width", () => {
    const b = beadsOf(`M83\nM104 S215\n;HEIGHT:0.2\n;WIDTH:0.45\nG1 Z0.2 F600\nG1 X20 E${eFor(0.45, 0.2, 20)}`);
    expect(b.width[0]! * 1e3).toBeCloseTo(0.45, 9);
    expect(b.nozzleT[0]).toBe(215);
    const a = [...beadProgram(b).actions()];
    expect(a[0]!.effect.kind).toBe("deposit");
  });
  const single = `M83\nM104 S215\nG1 Z0.2 F600\nG1 X20 Y7 E${eFor(0.45, 0.2, Math.hypot(20, 7))}`;
  it("conserves commanded volume exactly at any resolution, sub- and super-bead", () => {
    const b = beadsOf(single);
    for (const h of [0.05e-3, 0.1e-3, 0.4e-3]) {
      const d = deposit(b, gridFor(b, h));
      let V = 0; for (const p of d.phi) V += p * h ** 3;
      expect(d.audit.outside).toBeLessThan(1e-12 * d.audit.commanded);
      expect((V + d.audit.overfill) / d.audit.commanded).toBeCloseTo(1, 5);
      expect(d.audit.placed / d.audit.commanded).toBeCloseTo(1, 12);
    }
  });
  it("sampling overlap of an ideal bead is under 1% at h = w/18", () => {
    const b = beadsOf(single);
    const err = [0.1e-3, 0.05e-3, 0.025e-3].map((h) => { const d = deposit(b, gridFor(b, h), { redistribute: 0 }); return d.audit.overlap / d.audit.commanded; });
    expect(err[2]!).toBeLessThan(0.01);
  });
  it("orientation and chronology", () => {
    const b = beadsOf(single), d = deposit(b, gridFor(b, 0.1e-3));
    const c = d.bead.findIndex((v) => v === 0);
    const L2 = 20 ** 2 + 7 ** 2;
    expect(d.orient[6 * c]).toBeCloseTo(400 / L2, 5);
    expect(d.orient[6 * c + 3]).toBeCloseTo(140 / L2, 5);
    let lo = Infinity, hi = -Infinity; for (const t of d.tFirst) if (t < Infinity) { lo = Math.min(lo, t); hi = Math.max(hi, t); }
    expect(lo).toBeGreaterThanOrEqual(b.t0[0]!); expect(hi).toBeLessThanOrEqual(b.t1[0]!);
    expect((hi - lo) / (b.t1[0]! - b.t0[0]!)).toBeGreaterThan(0.95);
  });
  it("a rectilinear layer at width spacing has the stadium voids: phi = A/(w h)", () => {
    const w = 0.45, h = 0.2, n = 24, L = 10;
    const layer = (pitch: number) => {
      let s = "M83\nM104 S215\nG1 Z0.2 F3000\n";
      for (let i = 0; i < n; i++) { const y = i * pitch, f = i % 2 === 0; s += `G0 X${f ? 0 : L} Y${y}\nG1 X${f ? L : 0} Y${y} E${eFor(w, h, L)}\n`; }
      return beadsOf(s);
    };
    const inner = (b: Beads, pitch: number) => {
      // Whole pitches only, so the mean is over complete unit cells.
      const hh = h * 1e-3 / 8, g0 = gridFor(b, hh), P = Math.round((pitch * 1e-3) / hh);
      const d = deposit(b, g0, { redistribute: 0 });
      let s = 0, m = 0;
      const j0 = Math.floor(g0.ny / 2) - 2 * P, i0 = Math.floor(g0.nx / 2);
      for (let k = 0; k < g0.nz; k++) for (let j = j0; j < j0 + 4 * P; j++) for (let i = i0 - 20; i < i0 + 20; i++) { s += d.phi[i + g0.nx * (j + g0.ny * k)]!; m++; }
      return s / m;
    };
    expect(inner(layer(0.45), 0.45)).toBeCloseTo(stadiumArea(w, h) / (w * h), 2);
  });
});
