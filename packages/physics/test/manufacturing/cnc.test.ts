import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { parseNc, SMALL_VMC } from "../../src/manufacturing/cnc/nc.js";
import { HeightField } from "../../src/manufacturing/cnc/stock.js";
import { carbideEndmill, ballEndmill, bullEndmill, AL6061 as AL6061b, AL7050, NASA_IRON, NASA_STEEL, NASA_LIFE, WEAR_EDGE, STEEL1045, flankWear } from "../../src/manufacturing/cnc/tool.js";
import { analyseNasa, nasaPass, type NasaData } from "../../src/manufacturing/cnc/nasa.js";
import { analysePhm, type PhmData } from "../../src/manufacturing/cnc/phm.js";
import { mill, axisRunout } from "../../src/manufacturing/cnc/mill.js";
import { plan } from "../../src/manufacturing/fdm/motion.js";

const M = AL7050;
/** Altintas' closed-form mean forces over a revolution, tool frame (x feed, y = n). */
function meanForce(N: number, a: number, c: number, p0: number, p1: number) {
  const fx = (p: number) => (N * a * c) / (8 * Math.PI) * (M.Ktc * Math.cos(2 * p) - M.Krc * (2 * p - Math.sin(2 * p))) + (N * a) / (2 * Math.PI) * (-M.Kte * Math.sin(p) + M.Kre * Math.cos(p));
  const fy = (p: number) => (N * a * c) / (8 * Math.PI) * (M.Ktc * (2 * p - Math.sin(2 * p)) + M.Krc * Math.cos(2 * p)) - (N * a) / (2 * Math.PI) * (M.Kte * Math.cos(p) + M.Kre * Math.sin(p));
  const T = (N * a) / (2 * Math.PI) * (M.Ktc * c * (Math.cos(p0) - Math.cos(p1)) + M.Kte * (p1 - p0)); // N mm per mm radius
  return { Fx: fx(p1) - fx(p0), Fy: fy(p1) - fy(p0), T };
}

const D = 10, R = 5, ap = 3, fzc = 0.08, rpm = 6000, N = 3;
const feed = fzc * N * rpm; // mm/min
const tool = carbideEndmill(D, N);
function straight(yOffset: number) {
  // Block x 0..60, y -20..20, z -10..0. Tool runs along +x at y = yOffset.
  const stock = HeightField.block([0, -20, -10], [60, 20, 0], 0.05);
  const nc = parseNc(`G21 G90\nS${rpm} M3\nG0 X-8 Y${yOffset} Z5\nG0 Z${-ap}\nG1 X50 F${feed}\nG0 Z5\nM5\nM30\n`);
  return { stock, r: mill(nc, tool, M, stock, SMALL_VMC) };
}
const mid = (r: ReturnType<typeof mill>) => r.samples.filter((s) => s.x > 20 && s.x < 40);
const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

describe("milling: NC parsing", () => {
  it("IJK and R arcs land on the same circle; G20 scales", () => {
    const a = parseNc("G21 G90 G0 X0 Y0 Z0\nG1 F600\nG2 X10 Y0 I5 J0\n");
    const b = parseNc("G21 G90 G0 X0 Y0 Z0\nG1 F600\nG2 X10 Y0 R5\n");
    const last = (p: ReturnType<typeof parseNc>) => p.gcode.items.filter((i) => i.kind === "move").map((i) => (i as any).move.b);
    const pa = last(a), pb = last(b);
    // CW from (0,0) to (10,0) around (5,0): passes through y = +5.
    expect(Math.max(...pa.map((p: number[]) => p[1]!))).toBeCloseTo(5, 2);
    expect(Math.max(...pb.map((p: number[]) => p[1]!))).toBeCloseTo(5, 2);
    const inch = parseNc("G20 G90 G0 X0 Y0 Z0\nG0 X1 Y2 Z0.5\n");
    expect((inch.gcode.items[0] as any).move.b).toEqual([25.4, 50.8, 12.7]);
  });
  it("cycle time of a long feed is L/v plus the acceleration ramps", () => {
    const nc = parseNc("G21 G90 S1000 M3\nG0 X0 Y0 Z0\nG1 X200 F3000\n");
    const { duration } = plan(nc.gcode);
    const v = 50, a = SMALL_VMC.accel[0];
    expect(duration).toBeCloseTo(200 / v + v / a, 3);
  });
  it("the start position is unknown until all three axes are named", () => {
    const nc = parseNc("G21 G90\nG0 Z30\nG0 X5 Y5\nG1 Z0 F100\n");
    expect(nc.moves.length).toBe(1); // only the feed from (5, 5, 30)
    expect((nc.gcode.items[nc.moves[0]!.item] as any).move.a).toEqual([5, 5, 30]);
    expect(nc.gcode.warnings.some((w) => /unknown start/.test(w))).toBe(true);
  });
  it("FreeCAD operation brackets name sections; comments inside them do not", () => {
    const nc = parseNc("G0 X0 Y0 Z5\n(begin operation: ADAPTIVE)\n(machine units: mm/min)\n(Helix to depth: 12)\nG1 X1 F100\n(finish operation: ADAPTIVE)\n(OTHER)\nG1 X2\n");
    expect(nc.moves.map((m) => m.section)).toEqual(["ADAPTIVE", "OTHER"]);
  });
});

describe("milling: material removal and mechanistic forces", () => {
  it("a slot removes D ap L + half a disk", () => {
    const { r } = straight(0);
    const want = ap * (D * 50 + (Math.PI * R * R) / 2);
    expect(r.removed / want).toBeGreaterThan(0.99);
    expect(r.removed / want).toBeLessThan(1.01);
    expect(r.events.filter((e) => e.kind !== "plunge")).toEqual([]);
  });
  it("slotting: engaged arc pi, mean forces and torque match the closed form", () => {
    const s = mid(straight(0).r);
    const ref = meanForce(N, ap, fzc, 0, Math.PI);
    expect(avg(s.map((x) => x.arc)) / Math.PI).toBeGreaterThan(0.97);
    expect(avg(s.map((x) => x.Ff)) / ref.Fx).toBeCloseTo(1, 1);
    expect(avg(s.map((x) => x.Fn)) / ref.Fy).toBeCloseTo(1, 1);
    expect(avg(s.map((x) => x.torque)) / (ref.T * R / 1000)).toBeCloseTo(1, 1);
  });
  for (const ae of [1, 2.5, 5]) {
    it(`side cut, ae = ${ae} mm: engaged arc and mean forces match the closed form`, () => {
      // Stock starts at y = -20, tool centre at -20 - R + ae: material on the +n side, phi in [0, phiEx].
      const s = mid(straight(-20 - R + ae).r);
      const p1 = Math.acos(1 - ae / R);
      const ref = meanForce(N, ap, fzc, 0, p1);
      expect(Math.abs(avg(s.map((x) => x.arc)) - p1)).toBeLessThan(0.06);
      expect(Math.abs(avg(s.map((x) => x.Ff)) - ref.Fx) / Math.hypot(ref.Fx, ref.Fy)).toBeLessThan(0.05);
      expect(Math.abs(avg(s.map((x) => x.Fn)) - ref.Fy) / Math.hypot(ref.Fx, ref.Fy)).toBeLessThan(0.05);
    });
  }
  it("wear sits on the engaged length of the flute only", () => {
    const { r } = straight(0);
    const iz = (z: number) => Math.floor(z / r.dz);
    expect(r.wear[iz(1)]!).toBeGreaterThan(0);
    expect(r.wear[iz(ap + 0.5)]!).toBe(0);
  });
});

import { rescaleFeeds, scheduleFeeds } from "../../src/manufacturing/cnc/feeds.js";
import { pocketNc } from "../../src/manufacturing/cnc/pocket.js";

describe("milling: programs and feed rewriting", () => {
  it("rescaling feeds changes F only, including modal F", () => {
    const t = rescaleFeeds("G0 X0 Y0 Z0\nG1 X10 F600\nX20\nG0 X0\n", () => 2, 1e9);
    const a = parseNc("G0 X0 Y0 Z0\nG1 X10 F600\nX20\nG0 X0\n"), b = parseNc(t);
    expect(a.moves.length).toBe(3);
    const pts = (p: ReturnType<typeof parseNc>) => p.gcode.items.map((i) => (i as any).move.b);
    expect(pts(b)).toEqual(pts(a));
    const f = (p: ReturnType<typeof parseNc>) => p.gcode.items.map((i) => (i as any).move.f);
    expect(f(b)).toEqual(f(a).map((x: number, i: number) => (a.moves[i]!.rapid ? x : 2 * x)));
  });
  it("every pocket strategy removes the same pocket", () => {
    const P = { W: 40, H: 30, depth: 9 };
    const vols = (["zigzag", "offset", "adaptive"] as const).map((s) => {
      const st = HeightField.block([-5, -5, -15], [45, 35, 0], 0.1);
      const r = mill(parseNc(pocketNc(s, P, { D: 10, flutes: 3, rpm: 5000, hex: 0.05, ap: 3, ae: s === "adaptive" ? 1.5 : 5, ramp: 3 })), tool, M, st, SMALL_VMC, { trace: false });
      expect(r.events.filter((e) => e.kind === "rapid-in-material" || e.kind === "spindle-off-in-material")).toEqual([]);
      return r.removed;
    });
    // Rectangle with R-rounded corners.
    const want = 9 * (40 * 30 - (4 - Math.PI) * R * R);
    for (const v of vols) expect(Math.abs(v / want - 1)).toBeLessThan(0.01);
  });
  it("tool changes switch the cutter: two slots, D10 then D6", () => {
    const st = HeightField.block([0, -20, -10], [60, 20, 0], 0.05);
    const t6 = carbideEndmill(6, 3, { fluteLength: 18, stickout: 30 });
    const nc = parseNc(`G21 G90\nT1 M6\nS${rpm} M3\nG0 X-8 Y-8 Z5\nG0 Z-2\nG1 X50 F${feed}\nG0 Z5\nT2 M6\nG0 X-8 Y8 Z5\nG0 Z-2\nG1 X50 F${feed}\nG0 Z5\n`);
    const r = mill(nc, (t) => (t === 2 ? t6 : tool), M, st, SMALL_VMC, { trace: false });
    const slot = (d: number) => 2 * (d * 50 + (Math.PI * d * d) / 8);
    expect(r.tools.map((t) => t.diameter)).toEqual([D, 6]);
    expect(r.removed / (slot(D) + slot(6))).toBeGreaterThan(0.99);
    expect(r.removed / (slot(D) + slot(6))).toBeLessThan(1.01);
    expect(r.tools[1]!.maxForce).toBeLessThan(r.tools[0]!.maxForce);
  });
  it("the feed scheduler never speeds up a straight plunge into material", () => {
    const text = `G21 G90\nS${rpm} M3\nG0 X10 Y0 Z5\nG1 Z-3 F100\nG1 X40 F${feed}\nG0 Z5\n`;
    const evaluate = (t: string) => {
      const n = parseNc(t), st = HeightField.block([0, -20, -10], [60, 20, 0], 0.1);
      return { result: mill(n, tool, M, st, SMALL_VMC), sectionOf: () => "" };
    };
    const out = scheduleFeeds(text, evaluate, { force: { "*": 1e9 }, hexMax: 1, minFactor: 0.2, maxFactor: 2, feedMax: 1e9, airFactor: 2 }, 3);
    expect(out.text.split("\n")[3]).toMatch(/F100$/);
  });
});

// Measured forces: NIST/ORNL mds2-3121 (see the fixture's source). AL6061 was fitted on passes 1-6 only; the
// other passes are held out. Bounds sit a little above what the model does now (docs/milling.md), so this
// guards against regressions rather than claiming accuracy.
import nistFixture from "./fixtures/nist-mds2-3121.json";
import { AL6061 } from "../../src/manufacturing/cnc/tool.js";
describe("milling: measured cutting forces (NIST mds2-3121)", () => {
  const Dn = 12.7, Rn = Dn / 2;
  const toolN = carbideEndmill(Dn, 3, { helix: 40, stickout: 74.96, fluteLength: 25.4 });
  const runs = nistFixture.rows.map((p) => {
    const stock = HeightField.block([0, -15, -15], [30, 0, 0], 0.05);
    const nc = parseNc(`G21 G90\nS${p.rpm} M3\nG0 X-10 Y${Rn - p.ae} Z5\nG0 Z-6.35\nG1 X25 F${(p.fz * 3 * p.rpm).toFixed(3)}\nG0 Z5\nM5\nM30\n`);
    const s = mill(nc, toolN, AL6061, stock, SMALL_VMC, { rot: 60 }).samples.filter((x) => x.x > 12 && x.x < 18);
    return { p, Fx: avg(s.map((x) => x.Ff)), Fy: avg(s.map((x) => x.Fn)), Fz: avg(s.map((x) => x.Fa)), peak: avg(s.map((x) => x.Fpeak)) };
  });
  const rmsRel = (g: string, f: (r: (typeof runs)[number]) => [number, number]) => {
    const e = runs.filter((r) => r.p.group.startsWith(g)).map(f).map(([m, q]) => ((q - m) / m) ** 2);
    return Math.sqrt(e.reduce((a, b) => a + b, 0) / e.length);
  };
  const xy = (r: (typeof runs)[number]) => [Math.hypot(r.p.Fx, r.p.Fy), Math.hypot(r.Fx, r.Fy)] as [number, number];
  it("calibration passes: mean xy force within 4 %", () => { expect(rmsRel("calibration", xy)).toBeLessThan(0.04); });
  it("held out, ae 6.35 mm: mean xy force within 15 %, tooth-period peak within 10 %", () => {
    expect(rmsRel("held out: ae", xy)).toBeLessThan(0.15);
    expect(rmsRel("held out: ae", (r) => [r.p.peak, r.peak])).toBeLessThan(0.1);
  });
  it("held out, 5000 rpm: mean xy force within 12 %", () => { expect(rmsRel("held out: 5000", xy)).toBeLessThan(0.12); });
});

// A real CAM program: FreeCAD 26.3 CAM, LinuxCNC post (scripts/freecad/make_part.py; 3D Surface sample 0.25 mm).
// Six operations, two tools, our own part, so the machined top can be checked against the design.
import fcMeta from "./fixtures/freecad-part/part.json";
describe("milling: FreeCAD CAM program", () => {
  const text = readFileSync(new URL("./fixtures/freecad-part/all.ngc", import.meta.url), "utf8");
  const [x0, y0, z0, x1, y1, z1] = fcMeta.stock;
  const stock = HeightField.block([x0!, y0!, z0!], [x1!, y1!, z1!], 0.1);
  const t1 = carbideEndmill(10, 3, { fluteLength: 30, stickout: 40 }), t2 = carbideEndmill(6, 3, { fluteLength: 18, stickout: 30 });
  const r = mill(parseNc(text), (t) => (t === 2 ? t2 : t1), AL6061, stock, SMALL_VMC, { trace: false });
  it("every operation cuts, and its planned time agrees with FreeCAD's estimate", () => {
    const cutting = r.sections.filter((s) => s.removed > 0);
    expect(cutting.map((s) => s.section)).toEqual(["FACE", "ADAPTIVE", "PROFILE", "POCKET", "HELIX", "SURFACE"]);
    for (const s of cutting) {
      const [hh, mm, ss] = fcMeta.ops.find((o) => o.name === s.section)!.cycleTime.split(":").map(Number);
      expect(Math.abs(s.time / (hh! * 3600 + mm! * 60 + ss!) - 1)).toBeLessThan(0.1);
    }
    expect(r.tools.map((t) => t.diameter)).toEqual([10, 6]);
  });
  it("no rapids in material; the straight plunges are flagged", () => {
    expect(r.events.filter((e) => e.kind === "rapid-in-material" || e.kind === "spindle-off-in-material")).toEqual([]);
    expect(r.events.filter((e) => e.kind === "plunge").length).toBe(8);
  });
  it("the machined top matches the design, except where the cutter cannot reach", () => {
    const z = (x: number, y: number) => stock.at(x, y);
    expect(z(23, 18)).toBeCloseTo(12, 2); // A floor
    expect(z(50, 26)).toBeCloseTo(14, 2); // B floor
    expect(z(58, 19)).toBeCloseTo(20, 2); // B island
    expect(z(22, 44)).toBeCloseTo(8, 2); // C bore floor
    expect(z(70, 45)).toBeCloseTo(20, 2); // faced top
    expect(z(-2, 30)).toBeLessThanOrEqual(0); // profiled away
    expect(z(8.4, 8.4)).toBeCloseTo(20, 2); // A corner: R4 corner, R5 cutter: left at full height
    expect(z(44.3, 8.3)).toBeCloseTo(20, 2); // B sharp corner, R3 cutter
    // Chamfer with a flat cutter: stair steps no deeper than the design and at most one stepover (0.9 mm) proud.
    let worst = 0;
    for (let y = 54.5; y < 59.5; y += 0.1) { const d = z(40, y) - (20 - (y - 54)); expect(d).toBeGreaterThan(-0.05); worst = Math.max(worst, d); }
    expect(worst).toBeLessThan(0.9);
  });
});

// Ball and bull-nose cutters. Mean power = Ktc x removal rate holds for any edge shape once edge forces are off
// (the chip area integrated over the engaged edge is the volume swept per tooth), so it checks engagement, chip
// thickness (with a vertical feed component) and the corner integrals against the stock's own removal.
describe("milling: ball and bull-nose cutters", () => {
  const pure = { ...AL6061b, Kte: 0, Kre: 0, Kae: 0 };
  const cutters = { flat: carbideEndmill(10, 2), ball: ballEndmill(10, 2), bull: bullEndmill(10, 2, 2) };
  const run = (t: (typeof cutters)["ball"], prog: string, sel: (s: { x: number; z: number }) => boolean) => {
    const st = HeightField.block([0, -15, -15], [60, 15, 0], 0.05);
    const r = mill(parseNc(prog), t, pure, st, SMALL_VMC);
    const s = r.samples.filter(sel);
    return { st, r, ratio: avg(s.map((x) => x.power)) / (pure.Ktc * avg(s.map((x) => x.mrr)) * 1e-3), Fa: avg(s.map((x) => x.Fa)), Veff: avg(s.map((x) => x.Veff)) };
  };
  const slot = (ap: number) => `G21 G90\nS8000 M3\nG0 X-10 Y0 Z5\nG0 Z${-ap}\nG1 X70 F1200\nG0 Z5\nM5\n`;
  const ramp = `G21 G90\nS8000 M3\nG0 X-10 Y0 Z5\nG0 Z-1\nG1 X10 F1200\nG1 X50 Z-5 F1200\nG0 Z5\nM5\n`;
  const plunge = `G21 G90\nS8000 M3\nG0 X30 Y0 Z5\nG1 Z-6 F160\nG0 Z5\nM5\n`;
  const midx = (s: { x: number }) => s.x > 20 && s.x < 40;
  it("power = Ktc x removal rate within 1 % in slots, ramps and plunges, for flat, ball and bull-nose", () => {
    for (const t of Object.values(cutters)) {
      for (const ap of [1, 3, 7]) expect(run(t, slot(ap), midx).ratio).toBeCloseTo(1, 2);
      expect(Math.abs(run(t, ramp, midx).ratio - 1)).toBeLessThan(0.01);
      expect(Math.abs(run(t, plunge, (s) => s.z < -2 && s.z > -5).ratio - 1)).toBeLessThan(0.01);
    }
  });
  it("a ball cuts a round groove; its tip is slow, so the load-weighted speed falls with depth", () => {
    const b = run(cutters.ball, slot(3), midx);
    for (const y of [-4, -2, 0, 1, 3]) expect(b.st.at(30, y + 0.025) - -3).toBeCloseTo(5 - Math.sqrt(25 - (y + 0.025) ** 2), 2);
    const V = (Math.PI * 10 * 8000) / 1000;
    expect(run(cutters.ball, slot(1), midx).Veff / V).toBeLessThan(0.45);
    expect(b.Veff / V).toBeLessThan(run(cutters.ball, slot(7), midx).Veff / V);
    expect(run(cutters.flat, slot(1), midx).Veff).toBeCloseTo(V, 6);
  });
  it("a flat end face plunging pushes back by Krc fz R per tooth; a vanishing corner is a flat cutter", () => {
    const fz = 160 / 8000 / 2;
    expect(run(cutters.flat, plunge, (s) => s.z < -2 && s.z > -5).Fa / -(pure.Krc * fz * 5 * 2)).toBeCloseTo(1, 2);
    const tiny = bullEndmill(10, 0.05, 2);
    for (const ap of [1, 3]) expect(run(tiny, slot(ap), midx).ratio / run(cutters.flat, slot(ap), midx).ratio).toBeCloseTo(1, 2);
  });
  // FreeCAD 26.3 3D Surface on the 45 deg chamfer with a D6 ball (make_part.py, SURF_TOOL=ball SURF_FINAL=12,
  // sample 0.25 mm, stepover 0.9 mm). The scallop a ball leaves on a 45 deg face at a 0.9 mm y-stepover is
  // R - sqrt(R^2 - (0.9 / cos 45 / 2)^2) = 0.068 mm normal to the face, 0.097 mm in z.
  it("FreeCAD ball surface pass: the chamfer is left within the scallop height and not gouged", () => {
    const text = readFileSync(new URL("./fixtures/freecad-ball/all.ngc", import.meta.url), "utf8");
    const meta = JSON.parse(readFileSync(new URL("./fixtures/freecad-ball/part.json", import.meta.url), "utf8"));
    const [x0, y0, z0, x1, y1, z1] = meta.stock as number[];
    const st = HeightField.block([x0!, y0!, z0!], [x1!, y1!, z1!], 0.1);
    const tl = (t: number) => (t === 3 ? ballEndmill(6, 3, { fluteLength: 18, stickout: 30 }) : t === 2 ? carbideEndmill(6, 3, { fluteLength: 18, stickout: 30 }) : carbideEndmill(10, 3, { fluteLength: 30, stickout: 40 }));
    const r = mill(parseNc(text), tl, AL6061b, st, SMALL_VMC, { trace: false });
    expect(r.tools.map((t) => t.tool)).toEqual([1, 2, 3]);
    let worst = 0;
    for (const x of [10, 40, 70]) for (let y = 54.05; y < 59.95; y += 0.1) {
      const d = st.at(x, y) - (20 - (y - 54));
      expect(d).toBeGreaterThan(-0.02);
      worst = Math.max(worst, d);
    }
    expect(worst).toBeGreaterThan(0.06);
    expect(worst).toBeLessThan(0.11);
  });
});

// Tool wear: NASA Ames milling set (70 mm face mill, cast iron and steel, flank wear measured between runs).
describe("milling: measured tool wear (NASA Ames mill set)", () => {
  const data = JSON.parse(readFileSync(new URL("./fixtures/nasa-mill.json", import.meta.url), "utf8")) as NasaData;
  const a = analyseNasa(data);
  it("life held out by condition: load law within 30 % rms, the old chip-thickness law worse than 50 %", () => {
    expect(a.cases.length).toBe(15);
    expect(a.replicateRms).toBeGreaterThan(0.1);
    expect(a.loco["load, m=1"]!.rms).toBeLessThan(0.3);
    expect(a.loco.old!.rms).toBeGreaterThan(0.5);
  });
  it("tool.ts constants are the fit: Tref per material within 2 %", () => {
    expect(a.fit.m1.iron / NASA_LIFE.iron.Tref).toBeCloseTo(1, 1);
    expect(a.fit.m1.steel / NASA_LIFE.steel.Tref).toBeCloseTo(1, 1);
  });
  it("wear integrated by mill() over a pass gives the measured lives (in sample)", () => {
    let se = 0;
    for (const c of a.cases) {
      const p = nasaPass(c.material === "iron" ? NASA_IRON : NASA_STEEL, c.ap, c.feed, data.rpm);
      const e = Math.log(p.lifeUsedPerMin * c.life);
      expect(Math.abs(e)).toBeLessThan(Math.log(1.8));
      se += e * e;
    }
    expect(Math.sqrt(se / a.cases.length)).toBeLessThan(0.25);
  });
  it("halving the depth of cut roughly doubles life; flank wear reads 0.3 mm at one life", () => {
    const deep = nasaPass(NASA_STEEL, 1.5, 0.25).lifeUsedPerMin, shallow = nasaPass(NASA_STEEL, 0.75, 0.25).lifeUsedPerMin;
    expect(deep / shallow).toBeGreaterThan(1.7);
    expect(deep / shallow).toBeLessThan(2.2);
    expect(flankWear(1)).toBeCloseTo(0.3, 6);
    expect(a.vb.rmsTo03).toBeLessThan(0.08);
  });
  it("tool.ts wear-force constants are the fit: Kte rise per material within 2 %", () => {
    expect(a.wearEdgeMaterial.iron / WEAR_EDGE.iron.Kte).toBeCloseTo(1, 1);
    expect(a.wearEdgeMaterial.steel / WEAR_EDGE.steel.Kte).toBeCloseTo(1, 1);
  });
});

describe("milling: wear feeding back into force", () => {
  // D10 3-flute slot in 1045, ap 3, coarse grid: the edge terms are linear in the life fraction worn.
  const run = (D0: number, wearForces = true) => {
    const stock = HeightField.block([0, -20, -10], [40, 20, 0], 0.1);
    const nc = parseNc(`G21 G90\nS3000 M3\nG0 X-8 Y0 Z5\nG0 Z-3\nG1 X30 F360\nG0 Z5\nM5\nM30\n`);
    const r = mill(nc, carbideEndmill(10, 3), STEEL1045, stock, SMALL_VMC, { initialWear: D0, wearForces });
    const s = r.samples.filter((x) => x.x > 10 && x.x < 20);
    return { Ff: avg(s.map((x) => x.Ff)), Fn: avg(s.map((x) => x.Fn)), P: avg(s.map((x) => x.power)), life: r.lifeUsed - D0 };
  };
  const r0 = run(0), r5 = run(0.5), r1 = run(1), off = run(1, false);
  it("forces and power rise linearly with initial wear; wearForces: false turns it off", () => {
    expect((r1.Ff - r0.Ff) / (r5.Ff - r0.Ff)).toBeCloseTo(2, 1);
    expect((r1.P - r0.P) / (r5.P - r0.P)).toBeCloseTo(2, 1);
    expect(r1.P / r0.P).toBeGreaterThan(1.1);
    expect(off.P / r0.P).toBeCloseTo(1, 2);
  });
  it("power rise = Kte rise x engaged edge length x cutting speed (slot: arc pi, ap 3, 3 flutes)", () => {
    // Mean torque from the rubbing: N ap R dKte / 2 (half a revolution engaged).
    const V = (Math.PI * 10 * 3000) / 60000; // m/s
    const expected = (3 * 3 * STEEL1045.wearEdge!.Kte * V) / 2;
    expect((r1.P - r0.P) / expected).toBeCloseTo(1, 1);
  });
  it("life is charged at the fresh-edge load", () => {
    expect(r1.life / r0.life).toBeCloseTo(1, 2);
  });
});

describe("milling: runout", () => {
  // D10 3-flute slot in Al7050, ap 3, fz 0.04 mm. Without edge terms, power = Ktc x removal rate whatever the runout.
  const cut = { ...AL7050, Kte: 0, Kre: 0, Kae: 0 };
  const run = (runout?: number[], mat = cut) => {
    const stock = HeightField.block([0, -20, -10], [40, 20, 0], 0.1);
    const nc = parseNc(`G21 G90\nS3000 M3\nG0 X-8 Y0 Z5\nG0 Z-3\nG1 X30 F360\nG0 Z5\nM5\nM30\n`);
    const r = mill(nc, carbideEndmill(10, 3), mat, stock, SMALL_VMC, { runout, waves: true });
    const s = r.samples.filter((x) => x.x > 10 && x.x < 20);
    // Spindle-order line m of the force along the feed, from the last sample's wave (a revolution with runout).
    const w = s.at(-1)!.wave!.f, M = runout ? 1 : 3;
    const line = (m: number) => { if (m % M) return 0; const q = m / M; return Math.hypot(...[Math.cos, Math.sin].map((f) => (2 / w.length) * w.reduce((a, v, i) => a + v * f((2 * Math.PI * q * i) / w.length), 0))); };
    return { Ff: avg(s.map((x) => x.Ff)), P: avg(s.map((x) => x.power)), mrr: avg(s.map((x) => x.mrr)), line, Fpeak: avg(s.map((x) => x.Fpeak)) };
  };
  const r0 = run(), z = run([0, 0, 0]), a = run(axisRunout(0.002, 30, 3)), b = run(axisRunout(0.004, 30, 3)), skip = run([0, -0.1, 0]);
  it("zero runout is the nominal cutter, sampled over a revolution", () => {
    expect(z.Ff / r0.Ff).toBeCloseTo(1, 3);
    expect(z.P / r0.P).toBeCloseTo(1, 3);
    expect(z.line(3) / r0.line(3)).toBeCloseTo(1, 3);
    expect(z.line(1) / z.line(3)).toBeLessThan(1e-6);
  });
  it("small runout: once-per-revolution line linear in the offset; mean force and tooth line barely change", () => {
    // Not exactly 2: near the slot's ends sin(phi) fz is under the runout and a flute leaves the cut.
    expect(b.line(1) / a.line(1)).toBeGreaterThan(1.9);
    expect(b.line(1) / a.line(1)).toBeLessThan(2.02);
    expect(a.line(1) / a.line(3)).toBeGreaterThan(0.02);
    expect(Math.abs(a.Ff / r0.Ff - 1)).toBeLessThan(0.02);
    expect(Math.abs(a.line(3) / r0.line(3) - 1)).toBeLessThan(0.02);
  });
  it("a flute set back by more than the feed cuts nothing; the next takes a double chip; power = Ktc x removal rate", () => {
    expect(skip.Fpeak / r0.Fpeak).toBeGreaterThan(1.6);
    for (const r of [r0, a, skip]) expect(r.P / ((cut.Ktc * r.mrr) / 1000)).toBeCloseTo(1, 2);
  });
});

// PHM 2010: static mean force over three ball cutters' lives (stainless HRC52, flank wear measured after each cut).
describe("milling: wear forces (PHM 2010 ball cutters)", () => {
  const data = JSON.parse(readFileSync(new URL("./fixtures/phm-means.json", import.meta.url), "utf8")) as PhmData;
  const a = analysePhm(data, { h: 0.01, sides: [-1] });
  const worst = (k: string) => Math.max(...a.heldOut[k]!.flatMap((h) => h.rel));
  it("force follows accumulated cutting: held-out cutter within 15 % on life fraction, worse than 30 % on measured VB", () => {
    expect(worst("life fraction D")).toBeLessThan(0.15);
    expect(worst("measured VB")).toBeGreaterThan(0.3);
    expect(worst("life fraction D")).toBeLessThan(worst("model VB = flankWear(D)"));
  });
  it("direction of the rise matches flank rubbing on the model's engaged edge within 15 %, Kre / Kte near the tool.ts ratio", () => {
    const d = a.direction[0]!;
    expect(d.rel).toBeLessThan(0.15);
    expect(d.Kre / d.Kte / WEAR_EDGE.KreOverKte).toBeCloseTo(1, 0);
    expect(d.Kte).toBeGreaterThan(80);
    expect(d.Kte).toBeLessThan(150);
  });
});
