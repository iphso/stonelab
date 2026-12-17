// 3-axis milling NC (Fanuc/Haas/LinuxCNC/Fusion "generic" dialect): text -> moves in mm, mm/s, rpm.
// No timing and no physics here; timing reuses the FDM lookahead planner (fdm/motion.ts) with e = 0, which
// is an ESTIMATE for a mill controller too (real ones add S-curves, look-ahead depth, servo lag).
//
// Modelled: G0 G1 G2 G3 (G17 plane, IJK incremental or R), G20/G21, G90/G91, G90.1/G91.1, F, S, M3/M4/M5,
// T/M6, G4 dwell, N, comments. Everything else is counted in `unmodelled`, never silently dropped.
// Tool length compensation and work offsets (G43, G54) are assumed to be set up so that program Z is the
// tool tip in part coordinates. The start position is unknown: axes stay unknown until the program
// names them, and moves that start from an unknown position are not simulated (one warning).
// Sections: FreeCAD posts bracket each operation with "(begin operation: NAME)" ... "(finish operation: NAME)";
// inside such a bracket other stand-alone comments do not start a new section.

import { DEFAULT_LIMITS, type GcodeProgram, type Item, type Limits, FLAVORS } from "../fdm/gcode.js";

export interface MachineLimits {
  /** Rapid traverse, mm/s, per axis. */
  rapid: [number, number, number];
  /** Max feed for G1/G2/G3, mm/s, per axis. */
  maxFeed: [number, number, number];
  /** Axis acceleration, mm/s^2. */
  accel: [number, number, number];
  /** Corner (junction deviation) tolerance, mm. */
  corner: number;
  /** Spindle: max rpm, continuous power W, max torque N m. */
  maxRpm: number;
  power: number;
  torque: number;
}

/** A small VMC (Haas Mini Mill class); numbers are public spec-sheet magnitudes, not a specific machine. */
export const SMALL_VMC: MachineLimits = {
  rapid: [254, 254, 254],
  maxFeed: [212, 212, 212],
  accel: [3000, 3000, 3000],
  corner: 0.01,
  maxRpm: 10000,
  power: 5600,
  torque: 45,
};

export interface NcMove {
  /** Index of the move in `gcode.items`. */
  item: number;
  rapid: boolean;
  /** Spindle rpm (0 = stopped), sign = direction (M3 positive). */
  rpm: number;
  tool: number;
  /** The last comment that stood alone on a line before this move (CAM operation names), or "". */
  section: string;
}

export interface NcProgram {
  /** Planner-compatible program (moves have e = 0; feature is "rapid" or "feed"). */
  gcode: GcodeProgram;
  moves: NcMove[];
  /** Tool comments the CAM wrote, raw, by tool number. */
  toolComments: Map<number, string>;
}

const WORD = /([A-Z])\s*([-+]?(?:\d+\.?\d*|\.\d+))/g;

function limitsFor(m: MachineLimits, rapid: boolean): Limits {
  const f = rapid ? m.rapid : m.maxFeed;
  return {
    ...DEFAULT_LIMITS,
    print: Math.min(...m.accel), travel: Math.min(...m.accel), retract: Math.min(...m.accel),
    junctionDeviation: m.corner,
    maxAccel: [m.accel[0], m.accel[1], m.accel[2], 1e9],
    maxFeed: [f[0], f[1], f[2], 1e9],
  };
}

export function parseNc(text: string, opts: { machine?: MachineLimits; arcTolerance?: number } = {}): NcProgram {
  const machine = opts.machine ?? SMALL_VMC;
  const arcTol = opts.arcTolerance ?? 0.002;
  const items: Item[] = [];
  const moves: NcMove[] = [];
  const unmodelled = new Map<string, number>();
  const warnings: string[] = [];
  const toolComments = new Map<number, string>();
  const warn = (s: string) => { if (warnings.length < 200) warnings.push(s); };
  const count = (k: string) => unmodelled.set(k, (unmodelled.get(k) ?? 0) + 1);
  const LR = limitsFor(machine, true), LF = limitsFor(machine, false);

  const pos: [number, number, number] = [NaN, NaN, NaN];
  let unknownStart = 0;
  let unit = 1, abs = true, arcAbs = false, motion = 0, feed = 0, rpm = 0, spindleOn = 0, tool = 0, pendingTool = 0;
  let plane = 17;
  let lines = 0;
  let section = "";
  let opLock = false;

  const push = (b: [number, number, number], rapid: boolean, line: number) => {
    if (b[0] === pos[0] && b[1] === pos[1] && b[2] === pos[2]) return;
    if (!(Number.isFinite(pos[0]) && Number.isFinite(pos[1]) && Number.isFinite(pos[2]))) {
      if (Number.isFinite(b[0]) && Number.isFinite(b[1]) && Number.isFinite(b[2]) && unknownStart++ === 0) warn(`line ${line}: first move from an unknown start position not simulated`);
      pos[0] = b[0]; pos[1] = b[1]; pos[2] = b[2];
      return;
    }
    let f = rapid ? Infinity : feed;
    if (!rapid && !(feed > 0)) { warn(`line ${line}: feed move before any F; 1 mm/s assumed`); f = 1; }
    if (!Number.isFinite(f)) f = 1e9;
    const a: [number, number, number] = [pos[0], pos[1], pos[2]];
    moves.push({ item: items.length, rapid, rpm: spindleOn * rpm, tool, section });
    items.push({ kind: "move", move: { a, b, e: 0, f, line, feature: rapid ? "rapid" : "feed", layer: 0, tool, statedWidth: NaN, statedHeight: NaN, limits: rapid ? LR : LF } });
    pos[0] = b[0]; pos[1] = b[1]; pos[2] = b[2];
  };

  const arc = (b: [number, number, number], cw: boolean, w: Map<string, number>, line: number) => {
    if (plane !== 17) { warn(`line ${line}: arc outside G17 not modelled, drawn as a line`); push(b, false, line); return; }
    let cx: number, cy: number;
    if (w.has("R")) {
      const r = w.get("R")! * unit;
      const dx = b[0] - pos[0], dy = b[1] - pos[1], d = Math.hypot(dx, dy);
      const hh = Math.sqrt(Math.max(0, r * r - (d * d) / 4));
      // R > 0: the shorter arc; the centre lies to the right of the chord for CW.
      const s = (cw ? 1 : -1) * (r > 0 ? 1 : -1);
      cx = pos[0] + dx / 2 + (s * hh * dy) / d;
      cy = pos[1] + dy / 2 - (s * hh * dx) / d;
    } else {
      const i = (w.get("I") ?? 0) * unit, j = (w.get("J") ?? 0) * unit;
      cx = arcAbs ? i : pos[0] + i; cy = arcAbs ? j : pos[1] + j;
    }
    const r0 = Math.hypot(pos[0] - cx, pos[1] - cy), r1 = Math.hypot(b[0] - cx, b[1] - cy);
    if (Math.abs(r0 - r1) > 0.01) warn(`line ${line}: arc radius mismatch ${r0.toFixed(4)} vs ${r1.toFixed(4)}`);
    const a0 = Math.atan2(pos[1] - cy, pos[0] - cx);
    let a1 = Math.atan2(b[1] - cy, b[0] - cx);
    let sweep = a1 - a0;
    if (cw) { while (sweep >= -1e-12) sweep -= 2 * Math.PI; } else { while (sweep <= 1e-12) sweep += 2 * Math.PI; }
    // Same start and end with no R means a full circle; otherwise strip a near-full spurious turn.
    const full = Math.hypot(b[0] - pos[0], b[1] - pos[1]) < 1e-9;
    if (!full && Math.abs(sweep) > 2 * Math.PI - 1e-9) sweep = cw ? sweep + 2 * Math.PI : sweep - 2 * Math.PI;
    const r = (r0 + r1) / 2;
    const dTheta = 2 * Math.acos(Math.max(-1, 1 - arcTol / Math.max(r, 1e-9)));
    const n = Math.max(1, Math.ceil(Math.abs(sweep) / Math.max(dTheta, 1e-3)));
    const z0 = pos[2];
    for (let k = 1; k <= n; k++) {
      const t = k / n, ang = a0 + sweep * t;
      const p: [number, number, number] = k === n ? [b[0], b[1], b[2]] : [cx + r * Math.cos(ang), cy + r * Math.sin(ang), z0 + (b[2] - z0) * t];
      push(p, false, line);
    }
  };

  for (const raw of text.split(/\r?\n/)) {
    lines++;
    const line = lines;
    let s = raw;
    // Comments: (...) and ;...
    const alone = /^\s*(?:N\d+\s*)?\(([^)]*)\)\s*$/.exec(s);
    if (alone && !/^\s*T\d+\s/.test(alone[1]!)) {
      const c = alone[1]!.trim(), b = /^begin operation:\s*(.*)$/i.exec(c);
      if (b) { section = b[1]!.trim(); opLock = true; }
      else if (/^finish operation/i.test(c)) opLock = false;
      else if (!opLock) section = c;
    }
    s = s.replace(/\(([^)]*)\)/g, (_, c: string) => {
      const m = /^\s*T(\d+)\s+(.*)$/.exec(c);
      if (m) toolComments.set(Number(m[1]), m[2]!.trim());
      return " ";
    });
    const semi = s.indexOf(";");
    if (semi >= 0) s = s.slice(0, semi);
    s = s.toUpperCase().trim();
    if (!s || s === "%") continue;
    const words: [string, number][] = [];
    for (const m of s.matchAll(WORD)) words.push([m[1]!, Number(m[2])]);
    const w = new Map<string, number>();
    const gs: number[] = [], ms: number[] = [];
    for (const [k, v] of words) {
      if (k === "G") gs.push(v); else if (k === "M") ms.push(v); else w.set(k, v);
    }
    let dwell = false;
    for (const g of gs) {
      if (g === 0 || g === 1 || g === 2 || g === 3) motion = g;
      else if (g === 20) unit = 25.4;
      else if (g === 21) unit = 1;
      else if (g === 90) abs = true;
      else if (g === 91) abs = false;
      else if (Math.abs(g - 90.1) < 1e-6) arcAbs = true;
      else if (Math.abs(g - 91.1) < 1e-6) arcAbs = false;
      else if (g === 17 || g === 18 || g === 19) plane = g;
      else if (g === 4) dwell = true;
      else if (g === 94 || g === 40 || g === 49 || g === 80 || g === 43 || g === 54 || g === 64 || g === 61) { /* modal context, assumed set up */ }
      else count(`G${g}`);
    }
    if (w.has("F")) feed = (w.get("F")! * unit) / 60;
    if (w.has("S")) rpm = w.get("S")!;
    if (w.has("T")) pendingTool = w.get("T")!;
    for (const m of ms) {
      if (m === 3) spindleOn = 1;
      else if (m === 4) spindleOn = -1;
      else if (m === 5) spindleOn = 0;
      else if (m === 6) { tool = pendingTool; items.push({ kind: "tool", tool, line }); }
      else if (m === 0 || m === 1 || m === 2 || m === 30 || m === 8 || m === 9 || m === 7) { /* program flow, coolant */ }
      else count(`M${m}`);
    }
    if (dwell) {
      const p = w.get("P") ?? 0;
      items.push({ kind: "dwell", seconds: p > 100 ? p / 1000 : p, line });
      continue;
    }
    if (!(w.has("X") || w.has("Y") || w.has("Z"))) continue;
    const b: [number, number, number] = [pos[0], pos[1], pos[2]];
    (["X", "Y", "Z"] as const).forEach((k, i) => {
      if (w.has(k)) b[i] = abs ? w.get(k)! * unit : pos[i]! + w.get(k)! * unit;
    });
    if (motion === 0) push(b, true, line);
    else if (motion === 1) push(b, false, line);
    else arc(b, motion === 2, w, line);
  }

  return {
    gcode: { flavor: FLAVORS.marlin, items, config: new Map(), unmodelled, warnings, lines },
    moves,
    toolComments,
  };
}
