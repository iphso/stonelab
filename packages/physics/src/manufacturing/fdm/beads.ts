// Timed G-code -> beads (SI units). Volume is derived from the commanded feed; width and height are
// estimates. The slicers' convention is a rounded rectangle (a "stadium"): A = (w - h) h + pi h^2 / 4.

import type { Program, Action, Vec3 } from "../program.js";
import type { GcodeProgram, Move } from "./gcode.js";
import type { Timed } from "./motion.js";

/** Columns over beads; metres, seconds, degC, m^3. */
export interface Beads {
  n: number;
  /** x0 y0 z0 x1 y1 z1: nozzle-tip path, i.e. the bead's top. */
  p: Float64Array;
  t0: Float64Array;
  t1: Float64Array;
  volume: Float64Array;
  width: Float64Array;
  height: Float64Array;
  nozzleT: Float64Array;
  fan: Float64Array;
  layer: Int32Array;
  tool: Int32Array;
  line: Int32Array;
  feature: Uint16Array;
  features: string[];
  /** Widths derived from volume / (length x height). `statedWidth` is the slicer's comment, or NaN. */
  statedWidth: Float64Array;
  duration: number;
  /** Filament that did not become beads, m^3: purge, priming and un-retractions net of retractions. */
  strayVolume: number;
}

/** Stadium width from cross-section area and height. Below a full circle, the bead is a free strand. */
export function beadWidth(area: number, h: number): { width: number; height: number } {
  const full = (Math.PI * h * h) / 4;
  if (area <= full) { const d = Math.sqrt((4 * area) / Math.PI); return { width: d, height: d }; }
  return { width: area / h + h * (1 - Math.PI / 4), height: h };
}

export const stadiumArea = (w: number, h: number): number => (w - h) * h + (Math.PI * h * h) / 4;

export interface BeadOptions {
  /** mm; default from the file's filament_diameter, else 1.75. */
  filamentDiameter?: number;
  /** Features left out of the part: start-up purge lines carry slicers' "Custom" label. */
  exclude?: readonly string[];
  /** Filament actually fed per mm commanded: the machine's extruder calibration. Default 1. */
  flow?: number;
  /** First nozzle temperature if the file sets none, degC. */
  nozzleT?: number;
}

export function extractBeads(g: GcodeProgram, timed: readonly Timed[], duration: number, opts: BeadOptions = {}): Beads {
  const cfg = (g.config.get("filament_diameter") ?? "").split(/[,;]/).map(Number).filter((v) => v > 0);
  const area = (tool: number) => { const d = opts.filamentDiameter ?? cfg[tool] ?? cfg[0] ?? 1.75; return (Math.PI * d * d) / 4; };
  const features: string[] = [];
  const rows: { m: Move; x: Timed; T: number; fan: number; h: number; V: number }[] = [];
  let fan = 0, stray = 0;
  const exclude = new Set(opts.exclude ?? ["Custom"]);
  const temp = new Map<number, number>();
  // Layer height without comments: rise over the last distinct lower extrusion height.
  let zNow = 0, zBelow = 0, seen = false;
  for (const x of timed) {
    const it = x.item;
    if (it.kind === "set") {
      if (it.what === "fan" && it.index <= 1) fan = it.value;
      if (it.what === "nozzleTarget" && it.value > 0) temp.set(it.index, it.value);
      continue;
    }
    if (it.kind !== "move") continue;
    const m = it.move;
    const Lxy = Math.hypot(m.b[0] - m.a[0], m.b[1] - m.a[1]);
    const V = m.e * area(m.tool) * (opts.flow ?? 1);
    if (m.e <= 0 || Lxy < 1e-6 || exclude.has(m.feature)) { stray += V; continue; }
    const z = m.b[2];
    if (!seen || z > zNow + 1e-6) { zBelow = seen ? zNow : 0; zNow = z; seen = true; }
    else if (z < zNow - 1e-6) { zNow = z; zBelow = NaN; } // a lower object / layer: needs a stated height
    const h = m.statedHeight > 0 ? m.statedHeight : zNow - zBelow;
    if (!(h > 0)) throw new Error(`line ${m.line}: layer height unknown (no HEIGHT comment and z went down)`);
    rows.push({ m, x, T: temp.get(m.tool) ?? opts.nozzleT ?? NaN, fan, h, V });
  }
  const n = rows.length;
  const f = () => new Float64Array(n);
  const b: Beads = {
    n, p: new Float64Array(6 * n), t0: f(), t1: f(), volume: f(), width: f(), height: f(), nozzleT: f(), fan: f(),
    layer: new Int32Array(n), tool: new Int32Array(n), line: new Int32Array(n), feature: new Uint16Array(n), features,
    statedWidth: f(), duration, strayVolume: stray * 1e-9,
  };
  const fid = new Map<string, number>();
  rows.forEach(({ m, x, T, fan: fn, h, V }, i) => {
    const L = Math.hypot(m.b[0] - m.a[0], m.b[1] - m.a[1], m.b[2] - m.a[2]);
    const s = beadWidth(V / L, h);
    for (let k = 0; k < 3; k++) { b.p[6 * i + k] = m.a[k]! * 1e-3; b.p[6 * i + 3 + k] = m.b[k]! * 1e-3; }
    b.t0[i] = x.t0; b.t1[i] = x.t1; b.volume[i] = V * 1e-9;
    b.width[i] = s.width * 1e-3; b.height[i] = s.height * 1e-3; b.statedWidth[i] = m.statedWidth * 1e-3;
    b.nozzleT[i] = T; b.fan[i] = fn; b.layer[i] = m.layer; b.tool[i] = m.tool; b.line[i] = m.line;
    let id = fid.get(m.feature);
    if (id === undefined) { id = features.length; features.push(m.feature); fid.set(m.feature, id); }
    b.feature[i] = id;
  });
  return b;
}

/** The beads as a process-independent program. */
export function beadProgram(b: Beads): Program {
  return {
    duration: b.duration,
    *actions(): Iterable<Action> {
      for (let i = 0; i < b.n; i++) {
        const q = b.p, o = 6 * i;
        const A: Vec3 = [q[o]!, q[o + 1]!, q[o + 2]!], B: Vec3 = [q[o + 3]!, q[o + 4]!, q[o + 5]!];
        yield {
          t0: b.t0[i]!, t1: b.t1[i]!, source: b.line[i]!, locus: { kind: "path", points: [A, B] },
          effect: {
            kind: "deposit", material: b.tool[i]!,
            volume: { value: b.volume[i]!, from: "derived" },
            width: { value: b.width[i]!, from: "estimated" },
            height: { value: b.height[i]!, from: "estimated" },
            // The nozzle set point: the melt leaves at some lower, unmeasured temperature.
            temperature: { value: b.nozzleT[i]!, from: "commanded" },
          },
        };
      }
    },
  };
}
