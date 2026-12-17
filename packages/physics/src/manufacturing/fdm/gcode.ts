// G-code interpretation: text -> moves and events, in mm, mm/s, degC as the file states them. No timing
// and no physics: motion.ts adds timestamps, beads.ts the bead estimate.
//
// Firmware differs in what the same line means. Those differences are explicit `Flavor` switches, not
// guesses buried in the parser. Commands this interpreter does not model are counted in `unmodelled`
// so a caller can see what was ignored; they are never silently dropped.

export type FlavorName = "marlin" | "klipper" | "bambu";

export interface Flavor {
  name: FlavorName;
  /** Marlin: G90/G91 also switch the extruder's mode. Klipper: they do not. */
  g90AffectsE: boolean;
}

export const FLAVORS: Record<FlavorName, Flavor> = {
  marlin: { name: "marlin", g90AffectsE: true },
  klipper: { name: "klipper", g90AffectsE: false },
  // Bambu slicer output always states M83 after G90, so the choice does not matter for its files.
  bambu: { name: "bambu", g90AffectsE: true },
};

export interface Limits {
  /** Print / travel / retract acceleration, mm/s^2. */
  print: number;
  travel: number;
  retract: number;
  /** Junction deviation, mm; undefined means classic jerk is used. */
  junctionDeviation?: number;
  /** Klipper's centripetal limit on short segments: v^2 <= L a tan(theta/2) / 2 for both moves. */
  segmentLimit?: boolean;
  /** Classic jerk per axis x, y, z, e, mm/s. */
  jerk: [number, number, number, number];
  maxAccel: [number, number, number, number];
  maxFeed: [number, number, number, number];
}

export interface Move {
  /** Start and end, mm. */
  a: [number, number, number];
  b: [number, number, number];
  /** Filament length fed, mm (negative: retraction), after M221 flow. */
  e: number;
  /** Feed rate requested, mm/s, after M220. */
  f: number;
  line: number;
  /** Slicer feature label, raw ("Outer wall", "External perimeter"), or "". */
  feature: string;
  layer: number;
  tool: number;
  /** Width and height the slicer states in comments, mm; NaN when it does not. */
  statedWidth: number;
  statedHeight: number;
  limits: Limits;
}

export type Setting = "nozzleTarget" | "bedTarget" | "chamberTarget" | "fan";

export type Item =
  | { kind: "move"; move: Move }
  | { kind: "set"; what: Setting; value: number; index: number; wait: boolean; line: number }
  | { kind: "dwell"; seconds: number; line: number }
  | { kind: "tool"; tool: number; line: number }
  /** Homing: duration and path are machine-defined and unknown. */
  | { kind: "home"; line: number };

export interface GcodeProgram {
  flavor: Flavor;
  items: Item[];
  /** key = value comments (slicer config block), raw strings. */
  config: Map<string, string>;
  unmodelled: Map<string, number>;
  warnings: string[];
  lines: number;
}

export interface ParseOptions {
  flavor?: FlavorName;
  limits?: Partial<Limits>;
  /** Max chord error for arcs, mm. */
  arcTolerance?: number;
  /** Firmware retraction (G10/G11) length mm and speed mm/s: lives in machine settings, not the file. */
  firmwareRetract?: { length: number; speed: number };
  /** Filament diameter for M200-free volumetric checks is not needed here; see beads.ts. */
}

export const DEFAULT_LIMITS: Limits = {
  print: 1000, travel: 1000, retract: 1000, jerk: [8, 8, 0.4, 5],
  maxAccel: [1e5, 1e5, 1e5, 1e5], maxFeed: [1e4, 1e4, 1e4, 1e4],
};

const WORD = /([A-Z])\s*([-+]?(?:\d+\.?\d*|\.\d+))/g;

export function detectFlavor(text: string): FlavorName {
  const head = text.slice(0, 20000) + text.slice(-40000);
  if (/BambuStudio|printer_model = Bambu/i.test(head)) return "bambu";
  if (/gcode_flavor\s*=\s*klipper|SET_VELOCITY_LIMIT|SET_PRESSURE_ADVANCE/i.test(head)) return "klipper";
  return "marlin";
}

export function parseGcode(text: string, opts: ParseOptions = {}): GcodeProgram {
  const flavor = FLAVORS[opts.flavor ?? detectFlavor(text)];
  const items: Item[] = [];
  const config = new Map<string, string>();
  const unmodelled = new Map<string, number>();
  const warnings: string[] = [];
  const arcTol = opts.arcTolerance ?? 0.01;
  const warn = (m: string) => { if (warnings.length < 200) warnings.push(m); };

  let limits: Limits = { ...DEFAULT_LIMITS, ...opts.limits };
  const pos: [number, number, number] = [0, 0, 0];
  // Logical minus machine position (G92 on X/Y/Z shifts this; geometry stays in machine space).
  const off: [number, number, number] = [0, 0, 0];
  let eLogical = 0;
  let absXYZ = true, absE = true;
  let unit = 1;
  let feed = 0;
  let speedFactor = 1, flow = 1;
  let layer = -1, tool = 0, feature = "";
  let width = NaN, height = NaN;
  let fwRetracted = false;
  let inThumbnail = false;

  const setLimits = (p: Partial<Limits>) => { limits = { ...limits, ...p }; };

  const pushMove = (b: [number, number, number], e: number, line: number) => {
    const a: [number, number, number] = [pos[0], pos[1], pos[2]];
    if (a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && e === 0) return;
    if (!(feed > 0)) { warn(`line ${line}: move before any feed rate; 1 mm/s assumed`); feed = 1; }
    items.push({ kind: "move", move: { a, b, e: e * flow, f: feed * speedFactor, line, feature, layer, tool, statedWidth: width, statedHeight: height, limits } });
    pos[0] = b[0]; pos[1] = b[1]; pos[2] = b[2];
  };

  const comment = (c: string) => {
    let m: RegExpExecArray | null;
    if (/^\s*thumbnail\S* begin/.test(c)) { inThumbnail = true; return; }
    if (/^\s*thumbnail\S* end/.test(c)) { inThumbnail = false; return; }
    if (inThumbnail) return;
    // PrusaSlicer / Orca: TYPE:, WIDTH:, HEIGHT:, LAYER_CHANGE. Bambu: "FEATURE: ", "LINE_WIDTH: ",
    // "LAYER_HEIGHT: ", "CHANGE_LAYER".
    if ((m = /^\s*(?:TYPE|FEATURE):\s*(.*?)\s*$/.exec(c))) { feature = m[1]!; return; }
    if ((m = /^\s*(?:WIDTH|LINE_WIDTH):\s*([\d.]+)/.exec(c))) { width = Number(m[1]); return; }
    if ((m = /^\s*(?:HEIGHT|LAYER_HEIGHT):\s*([\d.]+)/.exec(c))) { height = Number(m[1]); return; }
    if (/^\s*(?:LAYER_CHANGE|CHANGE_LAYER)\s*$/.test(c)) { layer++; return; }
    if ((m = /^\s*([a-z][a-z0-9_ ()[\].-]*?)\s*=\s*(.*?)\s*$/i.exec(c))) config.set(m[1]!, m[2]!);
  };

  let lineNo = 0;
  for (const rawLine of text.split(/\r?\n/)) {
    lineNo++;
    const sc = rawLine.indexOf(";");
    if (sc >= 0) comment(rawLine.slice(sc + 1));
    let code = (sc >= 0 ? rawLine.slice(0, sc) : rawLine).replace(/\([^)]*\)/g, "").trim();
    if (!code) continue;
    code = code.replace(/^N\d+\s*/i, "").replace(/\*\d+\s*$/, "");

    // Klipper extended commands.
    const ext = /^([A-Z_]{3,})(?:\s|$)/i.exec(code);
    if (ext && !/^[GMT]\d/i.test(code)) {
      const cmd = ext[1]!.toUpperCase();
      if (cmd === "SET_VELOCITY_LIMIT") {
        const acc = /\bACCEL=([\d.]+)/i.exec(code), scv = /SQUARE_CORNER_VELOCITY=([\d.]+)/i.exec(code), vel = /\bVELOCITY=([\d.]+)/i.exec(code);
        const p: Partial<Limits> = {};
        if (acc) { p.print = Number(acc[1]); p.travel = Number(acc[1]); }
        // Klipper: the junction deviation that gives this speed at a 90 degree corner.
        if (scv) p.segmentLimit = true;
        if (scv) p.junctionDeviation = (Number(scv[1]) ** 2 * (Math.SQRT2 - 1)) / (p.print ?? limits.print);
        if (vel) p.maxFeed = [Number(vel[1]), Number(vel[1]), limits.maxFeed[2], limits.maxFeed[3]];
        setLimits(p);
      } else unmodelled.set(cmd, (unmodelled.get(cmd) ?? 0) + 1);
      continue;
    }

    const w: Record<string, number> = {};
    let cmd = "";
    for (const m of code.toUpperCase().matchAll(WORD)) {
      if (!cmd && (m[1] === "G" || m[1] === "M" || m[1] === "T")) cmd = m[1]! + String(Number(m[2]));
      else w[m[1]!] = Number(m[2]);
    }
    if (!cmd) { const k = code.split(/\s/)[0]!; unmodelled.set(k, (unmodelled.get(k) ?? 0) + 1); continue; }

    switch (cmd) {
      case "G0": case "G1": case "G2": case "G3": {
        if (w.F !== undefined) feed = (w.F * unit) / 60;
        const b: [number, number, number] = [pos[0], pos[1], pos[2]];
        (["X", "Y", "Z"] as const).forEach((ax, i) => {
          const v = w[ax];
          if (v !== undefined) b[i] = absXYZ ? v * unit - off[i]! : pos[i]! + v * unit;
        });
        let e = 0;
        if (w.E !== undefined) { e = absE ? w.E * unit - eLogical : w.E * unit; eLogical += e; }
        if (cmd === "G0" || cmd === "G1") { pushMove(b, e, lineNo); break; }
        // Arcs in the XY plane; Z interpolates linearly (helix).
        const cw = cmd === "G2";
        let cx: number, cy: number;
        if (w.R !== undefined) {
          const r = w.R * unit, dx = b[0] - pos[0], dy = b[1] - pos[1], d = Math.hypot(dx, dy);
          if (d === 0 || d > 2 * Math.abs(r) + 1e-6) { warn(`line ${lineNo}: impossible arc`); pushMove(b, e, lineNo); break; }
          const h = Math.sqrt(Math.max(0, r * r - (d * d) / 4)) * (cw !== r < 0 ? 1 : -1);
          cx = pos[0] + dx / 2 + (h * dy) / d; cy = pos[1] + dy / 2 - (h * dx) / d;
        } else { cx = pos[0] + (w.I ?? 0) * unit; cy = pos[1] + (w.J ?? 0) * unit; }
        const r = Math.hypot(pos[0] - cx, pos[1] - cy), r1 = Math.hypot(b[0] - cx, b[1] - cy);
        if (Math.abs(r - r1) > 0.05 && r > 0) warn(`line ${lineNo}: arc radii differ by ${(r - r1).toFixed(3)} mm`);
        if (r < 1e-9) { pushMove(b, e, lineNo); break; }
        const a0 = Math.atan2(pos[1] - cy, pos[0] - cx);
        let sweep = Math.atan2(b[1] - cy, b[0] - cx) - a0;
        if (cw) { while (sweep >= -1e-9) sweep -= 2 * Math.PI; } else { while (sweep <= 1e-9) sweep += 2 * Math.PI; }
        const n = Math.max(1, Math.ceil(Math.abs(sweep) / (2 * Math.acos(Math.max(-1, 1 - Math.min(arcTol, r) / r)))));
        const z0 = pos[2];
        for (let s = 1; s <= n; s++) {
          const th = a0 + (sweep * s) / n;
          pushMove(s === n ? b : [cx + r * Math.cos(th), cy + r * Math.sin(th), z0 + ((b[2] - z0) * s) / n], e / n, lineNo);
        }
        break;
      }
      case "G4": items.push({ kind: "dwell", seconds: w.S ?? (w.P ?? 0) / 1000, line: lineNo }); break;
      case "G10": case "G11": {
        if (w.P !== undefined || w.L !== undefined) { unmodelled.set(cmd + " (tool offset)", (unmodelled.get(cmd + " (tool offset)") ?? 0) + 1); break; }
        const fw = opts.firmwareRetract;
        if (!fw) { warn(`line ${lineNo}: firmware retraction with no machine setting; ignored`); break; }
        const want = cmd === "G10";
        if (want === fwRetracted) break;
        fwRetracted = want;
        const f0 = feed, fl = flow;
        feed = fw.speed / speedFactor; flow = 1;
        pushMove([pos[0], pos[1], pos[2]], want ? -fw.length : fw.length, lineNo);
        feed = f0; flow = fl;
        break;
      }
      case "G20": unit = 25.4; break;
      case "G21": unit = 1; break;
      case "G28": {
        const all = w.X === undefined && w.Y === undefined && w.Z === undefined && !/[XYZ]/i.test(code.slice(3));
        if (all || /X/i.test(code)) { pos[0] = 0; off[0] = 0; }
        if (all || /Y/i.test(code)) { pos[1] = 0; off[1] = 0; }
        if (all || /Z/i.test(code)) { pos[2] = 0; off[2] = 0; }
        items.push({ kind: "home", line: lineNo });
        break;
      }
      case "G90": absXYZ = true; if (flavor.g90AffectsE) absE = true; break;
      case "G91": absXYZ = false; if (flavor.g90AffectsE) absE = false; break;
      case "G92": {
        const any = w.X !== undefined || w.Y !== undefined || w.Z !== undefined || w.E !== undefined;
        (["X", "Y", "Z"] as const).forEach((ax, i) => {
          if (w[ax] !== undefined || !any) off[i] = (w[ax] ?? 0) * unit - pos[i]!;
        });
        if (w.E !== undefined || !any) eLogical = (w.E ?? 0) * unit;
        break;
      }
      case "M82": absE = true; break;
      case "M83": absE = false; break;
      case "M104": case "M109": items.push({ kind: "set", what: "nozzleTarget", value: w.S ?? w.R ?? NaN, index: w.T ?? tool, wait: cmd === "M109", line: lineNo }); break;
      case "M140": case "M190": items.push({ kind: "set", what: "bedTarget", value: w.S ?? w.R ?? NaN, index: 0, wait: cmd === "M190", line: lineNo }); break;
      case "M141": case "M191": items.push({ kind: "set", what: "chamberTarget", value: w.S ?? w.R ?? NaN, index: 0, wait: cmd === "M191", line: lineNo }); break;
      case "M106": items.push({ kind: "set", what: "fan", value: Math.min(1, (w.S ?? 255) / 255), index: w.P ?? 0, wait: false, line: lineNo }); break;
      case "M107": items.push({ kind: "set", what: "fan", value: 0, index: w.P ?? 0, wait: false, line: lineNo }); break;
      case "M201": setLimits({ maxAccel: [w.X ?? limits.maxAccel[0], w.Y ?? limits.maxAccel[1], w.Z ?? limits.maxAccel[2], w.E ?? limits.maxAccel[3]] }); break;
      case "M203": setLimits({ maxFeed: [w.X ?? limits.maxFeed[0], w.Y ?? limits.maxFeed[1], w.Z ?? limits.maxFeed[2], w.E ?? limits.maxFeed[3]] }); break;
      case "M204": {
        const p: Partial<Limits> = {};
        if (w.S !== undefined) { p.print = w.S; p.travel = w.S; }
        if (w.P !== undefined) p.print = w.P;
        // Legacy Marlin "M204 S T": T is the retract acceleration. Modern "M204 P R T": travel.
        if (w.T !== undefined) { if (w.S !== undefined) p.retract = w.T; else p.travel = w.T; }
        if (w.R !== undefined) p.retract = w.R;
        setLimits(p);
        break;
      }
      case "M205": {
        const p: Partial<Limits> = {};
        if (w.J !== undefined && w.J > 0) p.junctionDeviation = w.J;
        if (w.X !== undefined || w.Y !== undefined || w.Z !== undefined || w.E !== undefined) {
          p.jerk = [w.X ?? limits.jerk[0], w.Y ?? w.X ?? limits.jerk[1], w.Z ?? limits.jerk[2], w.E ?? limits.jerk[3]];
          if (w.J === undefined) p.junctionDeviation = undefined;
        }
        setLimits(p);
        break;
      }
      case "M220": if (w.S !== undefined) speedFactor = w.S / 100; break;
      case "M221": if (w.S !== undefined) flow = w.S / 100; break;
      case "M400": items.push({ kind: "dwell", seconds: w.S ?? (w.P ?? 0) / 1000, line: lineNo }); break;
      default:
        if (/^T\d+$/.test(cmd)) {
          const t = Number(cmd.slice(1));
          // Bambu uses T255 / T1000 / T1001 as unload and calibration pseudo-tools.
          if (t < 250) { tool = t; items.push({ kind: "tool", tool: t, line: lineNo }); break; }
        }
        unmodelled.set(cmd, (unmodelled.get(cmd) ?? 0) + 1);
    }
  }
  return { flavor, items, config, unmodelled, warnings, lines: lineNo };
}
