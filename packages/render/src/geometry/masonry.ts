// Masonry a blast breaks out of the mill's front wall: window aprons (the wall from the floor up to a window,
// with its stone sill), piers between windows, and the wall over an opening whose pier has gone (lintels
// first, then a stair-stepped arch of brick, bottom up).
//
// The bricks are laid in the bond the path tracer draws on the wall (pathtrace/mesh.ts wallBrick: 213 x 67 mm on
// centres, 10 mm joints, a header course every sixth, stretcher courses broken by half a brick), so where a
// panel comes away along its joints its edge is toothed, one course to the next, as the drawn wall is.
//
// Each panel is pre-cut into a tree of boxes: a block splits along a bed joint, a collar joint (the face
// wythe off the backing) or across, at a head joint where it is one course tall and through the bricks
// (a snapped brick) where it is taller, down to single bricks. The panel lets go as chunks (the tree cut at
// sizes drawn from a power law), each a box -- a rigid body that is cheap, stacks, and never starts inside
// its neighbours -- that breaks into its own pieces when it hits something hard enough (debris.ts).
//
// Motion: a blown panel bulges out before it lets go -- most at the middle of its free span, least at the
// edges the wall still holds -- so a chunk leaves along the bulge's slope, spun by it, the edges a few ms
// late. Dropped masonry has nothing under it: it lets go course by course, bottom up, and falls.
//
// Frame: the building's (x along the front = u, y up = v, the front face at z = 0, the wall behind to
// z = -wall). Pieces are posed in it with the world's axes at rest (debris.ts flies them).
import { Rng } from "./rng.js";
import type { Vec3 } from "./mesh.js";
import type { Opening } from "./building.js";
import type { Piece } from "./shatter.js";

/** A brick's length on centres, the joint, a course (m): the path tracer's bond. */
export const BRICK_LENGTH = 0.213, BRICK_JOINT = 0.010, BRICK_COURSE = 0.0667;
const L = BRICK_LENGTH, CH = BRICK_COURSE, JW = BRICK_JOINT;
/** A brick's volume with its mortar (m^3): what "a brick" of a chunk means. */
const UNIT = L * CH * 0.1125;
/** Brickwork and stone (kg/m^3). */
export const BRICKWORK = 1800, STONE = 2300;
/** Rubble materials (pathtrace/mesh.ts): the wall's own face as it was, a cross-section through the courses,
 * a joint (bed or collar) it came away along, the inner (whitewashed) face, broken stone; and broken brick
 * still in the wall (the hole's edges). 20..24 read their rest position from the vertices (see `restUv`). */
export const M_RUBBLE_FACE = 20, M_RUBBLE_SECTION = 21, M_RUBBLE_STONE = 22, M_RUBBLE_JOINT = 23, M_RUBBLE_INNER = 24, M_BROKEN = 25;

const mod = (a: number, n: number) => ((a % n) + n) % n;

/** Course r's head joints (the joints' middles, m along the wall) in [a, b]. */
export function headJoints(r: number, a: number, b: number): number[] {
  const header = mod(r, 6) === 0, len = header ? L / 2 : L, off = header ? 0.25 * L : mod(r, 2) * 0.5 * L;
  const out: number[] = [];
  for (let k = Math.ceil((a + off - JW / 2) / len); ; k++) {
    const u = k * len - off + JW / 2;
    if (u > b + 1e-9) break;
    if (u >= a - 1e-9) out.push(u);
  }
  return out;
}

/** A vertex's rest position on a face (two coordinates, m) packed into the mesh's two per-vertex masks (wear,
 * cavity), 16 bits each on the GPU (0.6 mm steps over -4..36 m). The shader unpacks it as `restUv`. */
export const REST_OFFSET = 4, REST_SPAN = 40;
export const restMask = (x: number) => (x + REST_OFFSET) / REST_SPAN;

/** Which part of the wall a blast takes. Bays and piers are counted along the front from 0; pier i stands
 * between bays i and i + 1. */
export interface MasonrySpec {
  /** Bays whose apron -- the wall from the floor up to the window, and its stone sill -- blows out. */
  aprons?: number[];
  /** Piers that blow out; the wall over the two openings each held up comes down after it. */
  piers?: number[];
  /** The wall's outward speed (m/s) at a blown panel's bulge: the pulse's impulse over the wall's mass per area
   * (6 m/s through 0.5 m of brickwork is ~5 kPa s: tens of kPa held for a good part of a second). */
  speed?: number;
  /** Mean bricks in a chunk as a panel lets go (blown; the dropped arch comes down in smaller ones). */
  chunk?: number;
  /** Courses the arch over a lost pier rises above the lintels, at most. */
  arch?: number;
  seed?: number;
}

/** A box of brickwork: u0..u1 along the wall, courses r0..r1 (exclusive), z0..z1 through it (z0 < z1 <= 0). */
interface Block { u0: number; u1: number; r0: number; r1: number; z0: number; z1: number }

/** A panel: the blocks it is made of, the stones that go with it, how it moves and when. */
export interface MasonryPanel {
  kind: "blow" | "drop";
  blocks: Block[];
  stones: { lo: Vec3; hi: Vec3; parts: number; hinge?: -1 | 1 }[];
  /** The span the bulge is shaped over, and which of its edges the wall holds (left, right, bottom, top). */
  frame: { u0: number; u1: number; v0: number; v1: number };
  hold: [boolean, boolean, boolean, boolean];
  /** When it lets go (s), its speed at the bulge (m/s), mean bricks per chunk. A dropped panel lets go
   * course by course over `spread` s. */
  release: number;
  speed: number;
  chunk: number;
  spread: number;
}

/** What a window keeps when masonry round it goes: each part true = it goes (left out of the building). */
export interface WindowLoss { sill: boolean; lintel: boolean; bottom: boolean; head: boolean; left: boolean; right: boolean; frame: boolean }

export interface MasonryPlan {
  panels: MasonryPanel[];
  /** The masonry that comes out, by course: merged u intervals (window openings not included). */
  holes: Map<number, [number, number][]>;
  /** The courses and span that hold all of it (u0, u1, first course, last course exclusive), or null. */
  bounds: { u0: number; u1: number; r0: number; r1: number } | null;
  /** Window parts that go with the masonry, by bay. */
  windows: Map<number, WindowLoss>;
  /** The wall's thickness (m). */
  wall: number;
}

/** The masonry a blast takes. `ops`: the blast storey's openings along the front (all bays); `breaks`: when each
 * blasted bay's window fails (s); `floor`: the storey's floor line (m); the wall's thickness. */
export function masonryPlan(spec: MasonrySpec, ops: Opening[], breaks: Map<number, number>, floor: number, wall: number): MasonryPlan {
  const rng = new Rng((spec.seed ?? 1) * 7349 + 101);
  const panels: MasonryPanel[] = [];
  const windows = new Map<number, WindowLoss>();
  const loss = (bay: number) => {
    let w = windows.get(bay);
    if (!w) windows.set(bay, (w = { sill: false, lintel: false, bottom: false, head: false, left: false, right: false, frame: false }));
    return w;
  };
  const op = (bay: number) => ops.find((o) => o.bay === bay);
  const speed = spec.speed ?? 6, chunk = spec.chunk ?? 12;
  const rFloor = Math.round(floor / CH);
  const piers = new Set(spec.piers ?? []);
  // the face wythe, then the backing in layers of about a header's length
  for (const bay of spec.aprons ?? []) {
    const o = op(bay), t = breaks.get(bay);
    if (!o || t === undefined) continue;
    const rTop = Math.round(o.v0 / CH), rSill = rTop - 2;
    // a pier going beside it: no edge to hold on that side
    const holdL = !piers.has(bay - 1), holdR = !piers.has(bay);
    const blocks: Block[] = [];
    // the brickwork under the sill, its sides toothed where it comes away from the piers that stay: each course
    // breaks at the head joint nearest the window's line, one side of it or the other
    const rows: [number, number][] = [];
    for (let r = rFloor; r < rSill; r++) {
      const edge = (u: number, hold: boolean) => {
        if (!hold) return u;
        const j = headJoints(r, u - L, u + L);
        const lo = j.filter((x) => x <= u).pop() ?? u, hi = j.find((x) => x > u) ?? u;
        return rng.next() < 0.5 ? lo : hi;
      };
      rows.push([edge(o.u0, holdL), edge(o.u1, holdR)]);
    }
    blocks.push(...rowBlocks(rows, rFloor, -wall, 0));
    // behind the sill stone, two courses up to the window
    blocks.push({ u0: o.u0, u1: o.u1, r0: rSill, r1: rTop, z0: -wall, z1: -0.2 });
    // the sill (cracked in two or three)
    const stones: MasonryPanel["stones"] = [{ lo: [o.u0 - 0.1, o.v0 - 0.13, -0.2], hi: [o.u1 + 0.1, o.v0 + 0.005, 0.055], parts: 2 + rng.int(2) }];
    panels.push({ kind: "blow", blocks, stones, frame: { u0: o.u0, u1: o.u1, v0: rFloor * CH, v1: o.v0 }, hold: [holdL, holdR, true, false], release: t + 0.004, speed, chunk, spread: 0 });
    const w = loss(bay);
    w.sill = true; w.bottom = true; w.frame = true;
  }
  for (const i of piers) {
    const a = op(i), b = op(i + 1);
    if (!a || !b) continue;
    const ta = breaks.get(i), tb = breaks.get(i + 1);
    const t = Math.min(ta ?? Infinity, tb ?? Infinity);
    if (!Number.isFinite(t)) continue;
    const rHead = Math.round(a.v1 / CH);
    // the pier, floor to head: held at its foot and under the wall above it
    panels.push({
      kind: "blow", blocks: [{ u0: a.u1, u1: b.u0, r0: rFloor, r1: rHead, z0: -wall, z1: 0 }], stones: [],
      frame: { u0: a.u1, u1: b.u0, v0: rFloor * CH, v1: rHead * CH }, hold: [false, false, true, true], release: t + 0.008, speed: speed * 0.85, chunk, spread: 0,
    });
    // then what it held up: the two lintels (each cracked, the end over the pier dropping first), the wall
    // between and behind them, and above them an arch's worth of brick, stair-stepped as the bond cracks
    const drop = t + 0.06;
    const lintel = (o: Opening, hinge: -1 | 1) => ({ lo: [o.u0 - 0.16, o.v1, -0.1] as Vec3, hi: [o.u1 + 0.16, o.v1 + 4 * CH, 0.012] as Vec3, parts: 2, hinge });
    const rLin = rHead + 4;
    const blocks: Block[] = [
      { u0: a.u0, u1: b.u1, r0: rHead, r1: rLin, z0: -wall, z1: -0.1 },
      { u0: a.u1 + 0.16, u1: b.u0 - 0.16, r0: rHead, r1: rLin, z0: -0.1, z1: 0 },
    ];
    const rows: [number, number][] = [];
    let lo = a.u0, hi = b.u1;
    const n = spec.arch ?? 13;
    for (let k = 0; k < n && hi - lo > 0.8; k++) {
      const r = rLin + k;
      // each course steps in about half a brick a side: to the head joint nearest that
      const j = headJoints(r, lo - L, hi + L);
      const near = (x: number) => j.reduce((p, q) => (Math.abs(q - x) < Math.abs(p - x) ? q : p), x);
      const l = near(lo + rng.range(0.06, 0.16)), h = near(hi - rng.range(0.06, 0.16));
      if (h - l < 0.4) break;
      rows.push([l, h]);
      lo = l; hi = h;
    }
    blocks.push(...rowBlocks(rows, rLin, -wall, 0, 3));
    panels.push({
      kind: "drop", blocks, stones: [lintel(a, -1), lintel(b, 1)],
      frame: { u0: a.u0, u1: b.u1, v0: rHead * CH, v1: (rLin + rows.length) * CH }, hold: [true, true, false, true], release: drop, speed: 0, chunk: Math.max(3, chunk * 0.4), spread: 0.55,
    });
    const wa = loss(i), wb = loss(i + 1);
    wa.right = true; wb.left = true;
    wa.lintel = wb.lintel = wa.head = wb.head = true;
    wa.frame = wb.frame = true;
  }
  // the holes, course by course
  const holes = new Map<number, [number, number][]>();
  const add = (r: number, a: number, b: number) => { const l = holes.get(r) ?? []; l.push([a, b]); holes.set(r, l); };
  for (const p of panels) for (const k of p.blocks) for (let r = k.r0; r < k.r1; r++) add(r, k.u0, k.u1);
  let bounds: MasonryPlan["bounds"] = null;
  for (const [r, l] of holes) {
    l.sort((x, y) => x[0] - y[0]);
    const m: [number, number][] = [];
    for (const [a, b] of l) { const last = m[m.length - 1]; if (last && a <= last[1] + 1e-6) last[1] = Math.max(last[1], b); else m.push([a, b]); }
    holes.set(r, m);
    const u0 = m[0]![0], u1 = m[m.length - 1]![1];
    bounds = bounds ? { u0: Math.min(bounds.u0, u0), u1: Math.max(bounds.u1, u1), r0: Math.min(bounds.r0, r), r1: Math.max(bounds.r1, r + 1) } : { u0, u1, r0: r, r1: r + 1 };
  }
  return { panels, holes, bounds, windows, wall };
}

/** Rows of differing extents as boxes: the span every course in a band of `band` shares as one block, and
 * each course's teeth beyond it as blocks of their own. */
function rowBlocks(rows: [number, number][], r0: number, z0: number, z1: number, band = rows.length): Block[] {
  const out: Block[] = [];
  for (let s = 0; s < rows.length; s += band) {
    const part = rows.slice(s, s + band);
    const a = Math.max(...part.map((x) => x[0])), b = Math.min(...part.map((x) => x[1]));
    if (b - a > 0.05) out.push({ u0: a, u1: b, r0: r0 + s, r1: r0 + s + part.length, z0, z1 });
    part.forEach(([l, h], k) => {
      const r = r0 + s + k;
      if (b - a <= 0.05) { out.push({ u0: l, u1: h, r0: r, r1: r + 1, z0, z1 }); return; }
      if (a - l > 0.02) out.push({ u0: l, u1: a, r0: r, r1: r + 1, z0, z1 });
      if (h - b > 0.02) out.push({ u0: b, u1: h, r0: r, r1: r + 1, z0, z1 });
    });
  }
  return out;
}

/** The layers through a wall `wall` thick: the face wythe, then the backing in about header-length layers. */
function layers(wall: number): number[] {
  const face = 0.1125, n = Math.max(1, Math.round((wall - face) / 0.19));
  const out = [-face];
  for (let i = 1; i < n; i++) out.push(-face - ((wall - face) * i) / n);
  return out;
}

interface Node { b: Block; kids: Node[] }
const units = (b: Block) => ((b.u1 - b.u0) * (b.r1 - b.r0) * CH * (b.z1 - b.z0)) / UNIT;

/** Pre-cut a block into its tree of boxes. */
function cut(b: Block, zs: number[], rng: Rng): Node {
  const width = b.u1 - b.u0, rows = b.r1 - b.r0;
  const inner = zs.filter((z) => z > b.z0 + 0.02 && z < b.z1 - 0.02);
  let uCut: number | null = null;
  if (rows === 1) {
    const j = headJoints(b.r0, b.u0 + 0.05, b.u1 - 0.05);
    if (j.length) { const target = b.u0 + width * rng.range(0.3, 0.7); uCut = j.reduce((p, q) => (Math.abs(q - target) < Math.abs(p - target) ? q : p)); }
  } else if (width > 0.3) {
    uCut = b.u0 + width * rng.range(0.3, 0.7);
    // most cuts follow one course's head joint (and snap the bricks above and below it)
    if (rng.next() < 0.7) {
      const j = headJoints(b.r0 + rng.int(rows), Math.max(uCut - L / 2, b.u0 + 0.05), Math.min(uCut + L / 2, b.u1 - 0.05));
      if (j.length) uCut = j[0]!;
    }
  }
  const eu = uCut !== null ? width : 0, ev = rows > 1 ? rows * CH * 1.6 : 0, ez = inner.length ? (b.z1 - b.z0) * 1.2 : 0;
  const total = eu + ev + ez;
  if (total <= 0) return { b, kids: [] };
  const x = rng.next() * total;
  let kids: Block[];
  if (x < eu) kids = [{ ...b, u1: uCut! }, { ...b, u0: uCut! }];
  else if (x < eu + ev) {
    const r = b.r0 + Math.min(rows - 1, Math.max(1, Math.round(rows * rng.range(0.3, 0.7))));
    kids = [{ ...b, r1: r }, { ...b, r0: r }];
  } else {
    const z = inner[rng.int(inner.length)]!;
    kids = [{ ...b, z1: z }, { ...b, z0: z }];
  }
  return { b, kids: kids.map((k) => cut(k, zs, rng)) };
}

/** The tree cut into the chunks a panel lets go as: a node goes whole if it is under a size drawn from a
 * power law (many small chunks, a few big ones), otherwise its pieces are tried. */
function chunks(n: Node, mean: number, rng: Rng): Node[] {
  const limit = 1 + mean * 3 * rng.next() ** 2;
  if (units(n.b) <= limit || !n.kids.length) return [n];
  return n.kids.flatMap((k) => chunks(k, mean, rng));
}

/** How hard an impact (change in velocity, m/s) must be to break a chunk of this many bricks: a big chunk has
 * more joints to fail; a pair takes a solid knock. */
const splitAt = (u: number) => 1.6 + 2.4 / Math.sqrt(Math.max(u, 1));

/** The plan's pieces (indices into the returned list start at `base`): chunks posed at rest, each with its
 * pre-cut children (released by debris.ts when it breaks), the stones, and chips of brick and mortar (flakes). */
export function masonryPieces(plan: MasonryPlan, base: number, seed = 1): Piece[] {
  const rng = new Rng(seed * 92821 + 17);
  const out: Piece[] = [];
  const zs = layers(plan.wall);
  const I: [Vec3, Vec3, Vec3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (const p of plan.panels) {
    const f = p.frame, fw = f.u1 - f.u0, fh = f.v1 - f.v0;
    // the bulge over the panel's span (0..1): sin across a span held both sides, a ramp from the one edge held
    const shape = (s: number, lo: boolean, hi: boolean) => (lo && hi ? Math.sin(Math.PI * s) : lo ? s : hi ? 1 - s : 1);
    const bulge = (u: number, v: number) => {
      const s = Math.min(1, Math.max(0, (u - f.u0) / fw)), t = Math.min(1, Math.max(0, (v - f.v0) / fh));
      return Math.pow(Math.max(0, shape(s, p.hold[0], p.hold[1]) * shape(t, p.hold[2], p.hold[3])), 0.6);
    };
    /** A blown piece at (u, v, z): velocity out of the wall and along the bulge's slope away from its peak, and
     * the spin the bulge's curl gives it. The whole panel lets go at once: the held edges show as the slow end of
     * the bulge's speeds, not as late releases, since a piece let go late appears inside a deeper neighbour that
     * has already moved into its place, and the overlap jams the panel against the standing wall. For the same
     * reason the backing wythes leave a little slower than the face, so nothing behind overtakes what is in front. */
    const blown = (u: number, v: number, z: number, small: number): { vel: Vec3; spin: Vec3; delay: number } => {
      const e = 0.02, b = bulge(u, v);
      const du = (bulge(u + e, v) - bulge(u - e, v)) / (2 * e), dv = (bulge(u, v + e) - bulge(u, v - e)) / (2 * e);
      const depth = Math.min(1, Math.max(0, -z / plan.wall));
      const s = p.speed * (0.3 + 0.7 * b) * (1 - 0.2 * depth) * rng.range(0.97, 1.03);
      // (the slope, per metre, scaled to the span: a piece at the bulge's side leaves tipped out toward it)
      const su = du * Math.min(fw, 2) * 0.12, sv = dv * Math.min(fh, 2) * 0.12;
      const vel: Vec3 = [-su * p.speed + rng.gauss(0.05) * s, -sv * p.speed + rng.gauss(0.05) * s + 0.06 * s, s];
      // the bulge's curl: w = (d vz / dv, -d vz / du, 0)
      const k = p.speed * 0.25;
      // Nothing starts toward an edge the wall holds: the edge's standing brick is toothed round the panel, and
      // a piece driven into it from the first step (as the bulge's slope would) binds the whole panel there. The
      // fan-out comes after, from the spin and the gas. Little spin in the wall's plane, for the same reason.
      if (p.hold[0] && vel[0] < 0) vel[0] = 0;
      if (p.hold[1] && vel[0] > 0) vel[0] = 0;
      if (p.hold[2] && vel[1] < 0) vel[1] = 0;
      if (p.hold[3] && vel[1] > 0) vel[1] = 0;
      const tumble = 2.5 * small;
      const spin: Vec3 = [dv * k + rng.gauss(tumble), -du * k + rng.gauss(tumble), rng.gauss(tumble * 0.15)];
      return { vel, spin, delay: 0 };
    };
    const rowsUp = p.blocks.length ? [Math.min(...p.blocks.map((k) => k.r0)), Math.max(...p.blocks.map((k) => k.r1))] : [0, 1];
    /** A dropped piece by the course its bottom sits on: strictly later than every piece under it (one let go
     * before what it rests on would fall into that piece's place and be overlapped when it appears), the face a
     * little ahead of the backing outward for the same reason. */
    const dropped = (bottom: number, z: number): { vel: Vec3; spin: Vec3; delay: number } => {
      const t = (bottom / CH - rowsUp[0]!) / Math.max(1, rowsUp[1]! - rowsUp[0]!);
      const depth = Math.min(1, Math.max(0, -z / plan.wall));
      return {
        vel: [rng.gauss(0.08), -rng.range(0, 0.2), rng.range(0.25, 0.4) * (1 - 0.6 * depth)],
        spin: [rng.range(0.2, 1.4), rng.gauss(0.4), rng.gauss(0.6)],
        delay: 0.04 + p.spread * Math.pow(t, 0.8) + rng.range(0, 0.004),
      };
    };
    const motion = (c: Vec3, u: number, bottom = c[1]) => (p.kind === "blow" ? blown(c[0], c[1], c[2], Math.min(3, 1 / Math.sqrt(Math.max(u, 1)))) : dropped(bottom, c[2]));
    const emit = (n: Node, release: number, vel: Vec3, spin: Vec3): number => {
      const b = n.b, i = base + out.length;
      const g = 2.5e-4; // (a hair apart, so neighbours start out of contact)
      const pos: Vec3 = [(b.u0 + b.u1) / 2, ((b.r0 + b.r1) / 2) * CH, (b.z0 + b.z1) / 2];
      const half: Vec3 = [(b.u1 - b.u0) / 2 - g, ((b.r1 - b.r0) * CH) / 2 - g, (b.z1 - b.z0) / 2 - g];
      const u = units(b);
      const piece: Piece = {
        half, thickness: half[2] * 2, material: M_RUBBLE_SECTION, pos, axes: I, vel, spin, release, radius: Math.hypot(...half),
        density: BRICKWORK, rest: pos, wall: plan.wall, dusty: true,
      };
      out.push(piece);
      if (n.kids.length) {
        piece.split = splitAt(u);
        piece.children = n.kids.map((k) => emit(k, Infinity, [0, 0, 0], [0, 0, 0]));
      }
      return i;
    };
    for (const blk of p.blocks) {
      for (const c of chunks(cut(blk, zs, rng), p.chunk, rng)) {
        const b = c.b, ctr: Vec3 = [(b.u0 + b.u1) / 2, ((b.r0 + b.r1) / 2) * CH, (b.z0 + b.z1) / 2];
        const m = motion(ctr, units(b), b.r0 * CH);
        emit(c, p.release + m.delay, m.vel, m.spin);
      }
    }
    // stones: cracked across into parts; a lintel's half over the lost pier drops first, hinging on its
    // other end; each part breaks again where it lands
    for (const s of p.stones) {
      const len = s.hi[0] - s.lo[0];
      const cuts = [s.lo[0]];
      for (let k = 1; k < s.parts; k++) cuts.push(s.lo[0] + (len * (k + rng.range(-0.2, 0.2))) / s.parts);
      cuts.push(s.hi[0]);
      for (let k = 0; k + 1 < cuts.length; k++) {
        const lo: Vec3 = [cuts[k]! + 3e-4, s.lo[1], s.lo[2]], hi: Vec3 = [cuts[k + 1]! - 3e-4, s.hi[1], s.hi[2]];
        const pos: Vec3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
        const half: Vec3 = [(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, (hi[2] - lo[2]) / 2];
        let m = motion(pos, 4);
        if (s.hinge) {
          // the part away from the hinge end (over the pier) goes first
          const far = s.hinge < 0 ? k === cuts.length - 2 : k === 0;
          m = { vel: [0, -0.1, rng.range(0.05, 0.25)], spin: [rng.range(0.1, 0.5), 0, (far ? 0 : 1) * -s.hinge * rng.range(0.8, 1.8)], delay: far ? 0 : rng.range(0.02, 0.06) };
        }
        const piece: Piece = { half, thickness: half[2] * 2, material: M_RUBBLE_STONE, pos, axes: I, vel: m.vel, spin: m.spin, release: p.release + m.delay, radius: Math.hypot(...half), density: STONE, rest: pos, wall: plan.wall, dusty: true };
        out.push(piece);
        // and in two where it lands hard
        const cu = pos[0] + rng.range(-0.25, 0.25) * half[0];
        piece.split = 3.5;
        piece.children = [[lo[0], cu - 3e-4], [cu + 3e-4, hi[0]]].map(([a, c]) => {
          const pp: Vec3 = [(a! + c!) / 2, pos[1], pos[2]], hh: Vec3 = [(c! - a!) / 2, half[1], half[2]];
          out.push({ half: hh, thickness: hh[2] * 2, material: M_RUBBLE_STONE, pos: pp, axes: I, vel: [0, 0, 0], spin: [0, 0, 0], release: Infinity, radius: Math.hypot(...hh), density: STONE, rest: pp, wall: plan.wall, dusty: true });
          return base + out.length - 1;
        });
      }
    }
    // chips: crumbs of brick and mortar spalled off the cracks as the panel goes, flown as flakes
    const area = p.blocks.reduce((a, k) => a + (k.z1 > -0.01 ? (k.u1 - k.u0) * (k.r1 - k.r0) * CH : 0), 0);
    const nChips = Math.round(area * (p.kind === "blow" ? 70 : 30));
    const faceBlocks = p.blocks.filter((k) => k.z1 > -0.01);
    for (let c = 0; c < nChips && faceBlocks.length; c++) {
      const k = faceBlocks[rng.int(faceBlocks.length)]!;
      const u = rng.range(k.u0, k.u1), v = rng.range(k.r0, k.r1) * CH;
      const size = 0.008 + 0.03 * rng.next() ** 2.5;
      const m = motion([u, v, 0], 0.1);
      const a = rng.next() * 2 * Math.PI, e = rng.range(0.4, 0.8);
      const outline: [number, number][] = [[Math.cos(a) * size * 0.6, Math.sin(a) * size * 0.6], [Math.cos(a + 2.2) * size * 0.5, Math.sin(a + 2.2) * size * 0.5 * e], [Math.cos(a + 3.9) * size * 0.5 * e, Math.sin(a + 3.9) * size * 0.5]];
      const sp = p.kind === "blow" ? 1.0 + rng.range(0, 0.5) : 1;
      const vel: Vec3 = [m.vel[0] * sp + rng.gauss(0.12) * p.speed, m.vel[1] * sp + rng.gauss(0.12) * p.speed, m.vel[2] * sp];
      const pos: Vec3 = [u, v, 0.01];
      out.push({ outline, thickness: size * 0.6, material: M_RUBBLE_SECTION, pos, axes: I, vel, spin: [rng.gauss(30), rng.gauss(30), rng.gauss(30)], release: p.release + m.delay * 0.7 + rng.range(0, 0.012), radius: size * 0.6, flake: true, density: BRICKWORK, rest: pos, wall: plan.wall });
    }
  }
  return out;
}

/** A dust source over time: a box (building frame), its dust rate (kg/m^3 s), the gas velocity it imposes, from
 * `at` for `life` s. */
export interface DustSource {
  lo: Vec3; hi: Vec3; dust: number; velocity: Vec3; at: number; life: number;
  /** A soft ball (the solver's sphere emitter, fading over its outer half) filling the box's width, not the box. */
  round?: boolean;
}

/** The dust a plan raises by itself (impacts add theirs as they happen, debris.ts): a burst out of every
 * blown panel's cracks as it lets go, a puff off the dropped wall as it lets go, and dust sifting down from
 * the broken edges for a couple of seconds after. */
export function masonryDust(plan: MasonryPlan): DustSource[] {
  const out: DustSource[] = [];
  const rng = new Rng(4099);
  for (const p of plan.panels) {
    const f = p.frame;
    if (p.kind === "blow") {
      out.push(...dustPuffs({ lo: [f.u0, f.v0, -0.05], hi: [f.u1, f.v1, 0.35], dust: 1.5, velocity: [0, 0.3, p.speed * 0.7], at: p.release, life: 0.12 }, 0.35, rng));
      out.push(...dustPuffs({ lo: [f.u0, f.v0, 0.0], hi: [f.u1, f.v1, 0.5], dust: 0.25, velocity: [0, 0, p.speed * 0.3], at: p.release + 0.12, life: 0.3 }, 0.45, rng));
    } else {
      out.push(...dustPuffs({ lo: [f.u0, f.v0 - 0.1, -0.2], hi: [f.u1, f.v1, 0.3], dust: 0.6, velocity: [0, -0.8, 0.4], at: p.release + 0.03, life: 0.35 }, 0.45, rng));
    }
    // sifting from the hole's top edge
    out.push(...dustPuffs({ lo: [f.u0 + 0.1, f.v1 - 0.15, -0.1], hi: [f.u1 - 0.1, f.v1, 0.15], dust: 0.06, velocity: [0, 0, 0], at: p.release + 0.3, life: 2.2 }, 0.2, rng));
  }
  return out;
}

/** A box of dust as overlapping soft balls of radius ~r tiling its face (u, v), jittered in place, size, speed
 * and timing, holding the box's dust in all. A box emitter's edge is one cell wide, so a thin box of dust on
 * the wall hangs there as a flat sheet with a hard outline; balls fade over their outer half and bulge off
 * the wall, and their unevenness reads as dust breaking out along the cracks. */
export function dustPuffs(s: DustSource, r: number, rng: Rng): DustSource[] {
  const w = s.hi[0] - s.lo[0], h = s.hi[1] - s.lo[1], d = Math.max(s.hi[2] - s.lo[2], 0.2);
  const nu = Math.max(1, Math.round(w / (1.3 * r))), nv = Math.max(1, Math.round(h / (1.3 * r)));
  // (a ball's smoothstep fade keeps ~half of it: the box's volume over the balls' kept volume)
  const keep = 0.5 * (4 / 3) * Math.PI;
  const out: DustSource[] = [];
  for (let i = 0; i < nu; i++) {
    for (let j = 0; j < nv; j++) {
      const rr = r * rng.range(0.75, 1.3);
      const c: Vec3 = [
        s.lo[0] + ((i + 0.5 + rng.range(-0.35, 0.35)) / nu) * w,
        s.lo[1] + ((j + 0.5 + rng.range(-0.35, 0.35)) / nv) * h,
        s.lo[2] + d * 0.5 + rr * rng.range(0.1, 0.5),
      ];
      const k = rng.range(0.7, 1.3);
      out.push({
        lo: [c[0] - rr, c[1] - rr, c[2] - rr], hi: [c[0] + rr, c[1] + rr, c[2] + rr],
        dust: ((s.dust * w * h * d) / (nu * nv * keep * rr * rr * rr)) * rng.range(0.6, 1.4),
        velocity: [s.velocity[0] + rng.gauss(0.15) * (Math.abs(s.velocity[2]) + 0.5), s.velocity[1] * k, s.velocity[2] * k],
        at: s.at + rng.range(0, 0.06), life: s.life * rng.range(0.8, 1.2), round: true,
      });
    }
  }
  return out;
}

/** Bump when debris.ts or this file changes how pieces fly, break or knock: a render cache bakes the dust the
 * knocks raised, and the fire film.ts refuses to replay a blast's cache made under another version.
 * 1: pt-masonry 0df8456; 2: b7bd124 (manifold hull contacts, round impact dust); 3: the plan's own dust as soft puffs. */
export const DEBRIS_VERSION = 3;

/** The dust an impact raises (debris.ts impacts): a puff at the point, sized by how hard it hit. */
export function impactDust(at: Vec3, dv: number, mass: number, t: number): DustSource {
  const e = Math.min(1, (0.5 * mass * dv * dv) / 400);
  // wide and soft: a ball on the knock (its lower half in the ground: a dome), fading over its outer half, so
  // neighbouring knocks blend into a haze rolling off the pile instead of stacking up as boxes. (About the
  // box's dust: the ball's fade and the ground take ~60% of it, made up in density.)
  const r = 0.3 + 0.7 * e;
  return { lo: [at[0] - r, at[1] - r, at[2] - r], hi: [at[0] + r, at[1] + r, at[2] + r], dust: 0.3 + 1.1 * e, velocity: [0, 0.5 + 1.0 * e, 0], at: t, life: 0.08, round: true };
}

/** A frame's knocks as a few dust puffs: the hardest first, each taking in the others within `reach` m (their
 * energies summed into its dv), at most `max`. */
export function gatherImpacts(hits: { at: Vec3; dv: number; mass: number }[], reach = 0.6, max = 12): { at: Vec3; dv: number; mass: number }[] {
  const e = (h: { dv: number; mass: number }) => 0.5 * h.mass * h.dv * h.dv;
  const out: { at: Vec3; dv: number; mass: number; e: number }[] = [];
  for (const h of [...hits].sort((a, b) => e(b) - e(a))) {
    const near = out.find((o) => Math.hypot(o.at[0] - h.at[0], o.at[1] - h.at[1], o.at[2] - h.at[2]) < reach);
    if (near) { near.e += e(h); near.mass += h.mass; near.dv = Math.sqrt((2 * near.e) / near.mass); continue; }
    if (out.length < max) out.push({ ...h, e: e(h) });
  }
  return out.map(({ at, dv, mass }) => ({ at, dv, mass }));
}
