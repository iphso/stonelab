// A brick mill building: load-bearing brick walls on a granite plinth, tall multi-pane windows in deep
// reveals under stone lintels and over stone sills, a corbelled brick cornice and a coped parapet, cast-iron
// downpipes, a faded painted sign, open mill floors behind the glass (floors, ceilings, a row of columns).
// The brick itself is not modelled: the faces carry the brick material and the path tracer lays the courses
// (pathtrace/mesh.ts), so a wall is a few quads.
//
// The building frame: x along the front (0..width), y up (0 = the pavement), the front face at z = 0 and the
// body behind it (z < 0). The right side faces +x at x = width.
//
// A blast (blastPlan) names a storey and some bays: those windows are left out of the static mesh and come
// back as breakable windows (windowAssembly) that the debris (shatter.ts) takes over when they fail.
import { MeshBuilder, type Mesh, type Vec3 } from "./mesh.js";
import { box, cylinder, quadOut, tube } from "./primitives.js";
import { strokeText, decal } from "./text.js";
import { Rng } from "./rng.js";
import { shatterPane, type Piece } from "./shatter.js";
import { masonryPlan, masonryPieces, M_BROKEN, BRICK_COURSE, type MasonryPlan, type MasonrySpec, type WindowLoss } from "./masonry.js";

export const BUILDING_MATERIALS = ["brick", "stone", "frame", "glass", "interior", "granite", "iron", "infill", "sign", "plywood", "paving"] as const;
export const M_BRICK = 8, M_STONE = 9, M_SASH = 10, M_GLASS = 11, M_INTERIOR = 12, M_GRANITE = 13, M_IRON = 14, M_INFILL = 15, M_SIGN = 16, M_PLY = 17, M_PAVE = 18;
/** Broken glass in flight or on the ground: the panes' glass, but its chipped faces and edges catch the sun and
 * the fire (a narrow highlight that looks for them) where a whole pane is a clean mirror. */
export const M_SHARD = 19;

/** One brick course (m): a 57 mm brick and a 10 mm joint. Openings are set out in whole courses. */
export const COURSE = 0.0667;
const snap = (y: number) => Math.round(y / COURSE) * COURSE;

export interface BuildingSpec {
  /** Bays along the front and down the right side; bay width (m, centre to centre). */
  bays: number;
  sideBays: number;
  bayWidth: number;
  /** The depth (m) if not sideBays bays (a building sized to a footprint): the side walls run to it, their
   * windows' bays from the front. */
  depth?: number;
  storeys: number;
  storeyHeight: number;
  /** Wall thickness (m) and the window's set-back in it (m). */
  wall: number;
  reveal: number;
  /** Window width (m), its sill and head above each floor (m). */
  windowWidth: number;
  sill: number;
  head: number;
  /** Panes per sash, across and up (two sashes, one above the other). */
  panes: [number, number];
  /** Granite plinth height (m). */
  plinth: number;
  seed: number;
  /** A faded painted sign on the right side wall, or none. */
  sign?: string[];
}

export const MILL: BuildingSpec = {
  bays: 9, sideBays: 5, bayWidth: 2.9, storeys: 4, storeyHeight: 4.0, wall: 0.5, reveal: 0.16,
  windowWidth: 1.5, sill: 0.85, head: 3.15, panes: [3, 4], plinth: 0.7, seed: 3,
  sign: ["MILL NO 3", "PAPER BOXES"],
};

/** The pavement's width (m) in front of the walls, its top 0.15 m up. */
export const PAVEMENT = 3.2;
export const pavementAt = (s: BuildingSpec) => (x: number, z: number) => ((z < PAVEMENT && z > -buildingDepth(s) - 12 && x < buildingWidth(s) + PAVEMENT && x > -12 && (z > 0 || x > buildingWidth(s))) ? 0.15 : 0);
export const buildingDepth = (s: BuildingSpec) => s.depth ?? s.sideBays * s.bayWidth;
export const buildingWidth = (s: BuildingSpec) => s.bays * s.bayWidth;
export const buildingHeight = (s: BuildingSpec) => s.storeys * s.storeyHeight;

/** A window opening in a wall's own frame: u along the wall, v up. */
export interface Opening { u0: number; u1: number; v0: number; v1: number; storey: number; bay: number }

function openings(s: BuildingSpec, bays: number): Opening[] {
  const out: Opening[] = [];
  for (let k = 0; k < s.storeys; k++) for (let i = 0; i < bays; i++) {
    const c = (i + 0.5) * s.bayWidth;
    const base = k * s.storeyHeight + (k === 0 ? s.plinth * 0.5 : 0);
    out.push({ u0: c - s.windowWidth / 2, u1: c + s.windowWidth / 2, v0: snap(base + s.sill), v1: snap(k * s.storeyHeight + s.head), storey: k, bay: i });
  }
  return out;
}

/** A wall face at w = 0 (normal +w) over u in [0, len], v in [v0, v1], with rectangular holes. */
function wallFace(b: MeshBuilder, len: number, v0: number, v1: number, holes: Opening[]): void {
  const us = new Set([0, len]), vs = new Set([v0, v1]);
  for (const h of holes) { us.add(h.u0); us.add(h.u1); vs.add(h.v0); vs.add(h.v1); }
  const U = [...us].filter((u) => u >= 0 && u <= len).sort((a, c) => a - c), V = [...vs].filter((v) => v >= v0 && v <= v1).sort((a, c) => a - c);
  for (let i = 0; i + 1 < U.length; i++) for (let j = 0; j + 1 < V.length; j++) {
    const cu = (U[i]! + U[i + 1]!) / 2, cv = (V[j]! + V[j + 1]!) / 2;
    if (holes.some((h) => cu > h.u0 && cu < h.u1 && cv > h.v0 && cv < h.v1)) continue;
    quadOut(b, [U[i]!, V[j]!, 0], [U[i + 1]!, V[j]!, 0], [U[i + 1]!, V[j + 1]!, 0], [U[i]!, V[j + 1]!, 0], [0, 0, 1], 0);
  }
}

/** The opening's reveals: jambs and head soffit through the wall's thickness (brick), the sill (stone). Parts in
 * `lost` go with a blast's masonry (masonry.ts) and are left out. */
function reveals(b: MeshBuilder, o: Opening, wall: number, lost?: WindowLoss): void {
  b.part(M_BRICK, () => {
    if (!lost?.left) quadOut(b, [o.u0, o.v0, -wall], [o.u0, o.v0, 0], [o.u0, o.v1, 0], [o.u0, o.v1, -wall], [1, 0, 0], 0);
    if (!lost?.right) quadOut(b, [o.u1, o.v0, -wall], [o.u1, o.v0, 0], [o.u1, o.v1, 0], [o.u1, o.v1, -wall], [-1, 0, 0], 0);
    if (!lost?.head) quadOut(b, [o.u0, o.v1, -wall], [o.u1, o.v1, -wall], [o.u1, o.v1, 0], [o.u0, o.v1, 0], [0, -1, 0], 0);
    if (!lost?.bottom) quadOut(b, [o.u0, o.v0, -wall], [o.u1, o.v0, -wall], [o.u1, o.v0, 0], [o.u0, o.v0, 0], [0, 1, 0], 0);
  });
  // stone sill, sloped top read from the chamfer, proud of the face; a stone lintel over the head
  b.part(M_STONE, () => {
    if (!lost?.sill) box(b, [o.u0 - 0.1, o.v0 - 0.13, -0.2], [o.u1 + 0.1, o.v0 + 0.005, 0.055], 0.012);
    if (!lost?.lintel) box(b, [o.u0 - 0.16, o.v1, -0.1], [o.u1 + 0.16, o.v1 + 4 * COURSE, 0.012], 0.008);
  });
}

/** The front wall's openings on the blast storey and the masonry the blast takes (or null). */
export function blastMasonry(s: BuildingSpec, blast: Blast): MasonryPlan | null {
  if (!blast.masonry) return null;
  const plan = blastPlan(s, blast);
  const ops = openings(s, s.bays).filter((o) => o.storey === blast.storey);
  const breaks = new Map(plan.windows.map((w) => [w.opening.bay, w.breaks] as [number, number]));
  return masonryPlan(blast.masonry, ops, breaks, blast.storey * s.storeyHeight, s.wall);
}

/** Inside the masonry's bounds on the front: course by course, the brick face left standing (round the holes
 * and the windows) and the holes' broken edges through the wall -- each course's ends, and the ledges where
 * one course reaches further than the next. Window openings keep their own reveals. */
function masonryFront(b: MeshBuilder, m: MasonryPlan, ops: Opening[]): void {
  const B = m.bounds!, CH = BRICK_COURSE, wall = m.wall;
  const wins = (r: number) => ops.filter((o) => o.v0 <= r * CH + 1e-6 && o.v1 >= (r + 1) * CH - 1e-6).map((o) => [o.u0, o.u1] as [number, number]);
  const inside = (l: [number, number][], u: number) => l.some(([a, c]) => u > a && u < c);
  const hole = (r: number, u: number) => inside(m.holes.get(r) ?? [], u);
  const win = (r: number, u: number) => inside(wins(r), u);
  const solid = (r: number, u: number) => !hole(r, u) && !win(r, u);
  for (let r = B.r0; r < B.r1; r++) {
    const v0 = r * CH, v1 = (r + 1) * CH;
    // the face left standing
    const cuts = [...new Set([B.u0, B.u1, ...(m.holes.get(r) ?? []).flat(), ...wins(r).flat()])].filter((u) => u >= B.u0 && u <= B.u1).sort((x, y) => x - y);
    b.part(M_BRICK, () => {
      for (let i = 0; i + 1 < cuts.length; i++) {
        const a = cuts[i]!, c = cuts[i + 1]!;
        if (c - a > 1e-6 && solid(r, (a + c) / 2)) quadOut(b, [a, v0, 0], [c, v0, 0], [c, v1, 0], [a, v1, 0], [0, 0, 1], 0);
      }
    });
    b.part(M_BROKEN, () => {
      // each hole's ends, where the wall beside it stands
      for (const [a, c] of m.holes.get(r) ?? []) {
        if (solid(r, a - 1e-4)) quadOut(b, [a, v0, -wall], [a, v0, 0], [a, v1, 0], [a, v1, -wall], [1, 0, 0], 0);
        if (solid(r, c + 1e-4)) quadOut(b, [c, v0, 0], [c, v0, -wall], [c, v1, -wall], [c, v1, 0], [-1, 0, 0], 0);
      }
      // the ledges between this course and the next
      const xs = [...new Set([B.u0, B.u1, ...(m.holes.get(r) ?? []).flat(), ...(m.holes.get(r + 1) ?? []).flat(), ...wins(r).flat(), ...wins(r + 1).flat()])].sort((x, y) => x - y);
      for (let i = 0; i + 1 < xs.length; i++) {
        const a = xs[i]!, c = xs[i + 1]!, u = (a + c) / 2;
        if (c - a < 1e-6) continue;
        if (hole(r, u) && solid(r + 1, u)) quadOut(b, [a, v1, 0], [c, v1, 0], [c, v1, -wall], [a, v1, -wall], [0, -1, 0], 0);
        else if (solid(r, u) && hole(r + 1, u)) quadOut(b, [a, v1, -wall], [c, v1, -wall], [c, v1, 0], [a, v1, 0], [0, 1, 0], 0);
      }
      if (r === B.r0) {
        // the floor of the lowest holes
        for (const [a, c] of m.holes.get(r) ?? []) quadOut(b, [a, v0, -wall], [c, v0, -wall], [c, v0, 0], [a, v0, 0], [0, 1, 0], 0);
      }
    });
  }
}

/** The masonry's bounds on the front as a hole (u0, u1, v0, v1). */
const masonryRect = (m: MasonryPlan, storey: number, bay: number): Opening => ({ u0: m.bounds!.u0, u1: m.bounds!.u1, v0: m.bounds!.r0 * BRICK_COURSE, v1: m.bounds!.r1 * BRICK_COURSE, storey, bay });

export interface WindowOptions {
  /** Panes missing (0..1) and boarded (0..1) over this window. */
  missing?: number;
  /** Seeded variation. */
  rng: Rng;
  /** Leave the glass out (it is drawn by the debris instead). */
  noGlass?: boolean;
  /** Where the outer frame goes (default: with the rest): a blasted window keeps its frame in the wall. */
  frameTo?: MeshBuilder;
  /** Filled with the sashes' members (stiles, rails, glazing bars) as boxes, in the builder's output frame. */
  members?: Box3[];
  /** Filled with the outer frame's boxes, likewise. */
  frameBoxes?: Box3[];
}

/** An axis-aligned box (lo, hi). */
export interface Box3 { lo: Vec3; hi: Vec3 }

/** A pane of glass, as its corners in the builder's frame (for shattering). */
export interface Pane { corners: [Vec3, Vec3, Vec3, Vec3] }

/** A double-hung sash window filling an opening at depth `reveal` behind the face: a frame, two sashes of
 * panes x rows panes (the upper sash outside the lower), glass. Returns the panes. */
export function windowAssembly(b: MeshBuilder, o: Opening, reveal: number, panes: [number, number], opt: WindowOptions): Pane[] {
  const out: Pane[] = [];
  const fw = 0.075, fd = 0.11, z0 = -reveal - fd;
  const { u0, u1, v0, v1 } = o;
  // (a box in the output frame: the corners' bounds, exact for the walls' quarter turns)
  const at = (lo: Vec3, hi: Vec3): Box3 => {
    const p = b.at(lo), q = b.at(hi);
    return { lo: [Math.min(p[0], q[0]), Math.min(p[1], q[1]), Math.min(p[2], q[2])], hi: [Math.max(p[0], q[0]), Math.max(p[1], q[1]), Math.max(p[2], q[2])] };
  };
  const member = (lo: Vec3, hi: Vec3, r: number) => { box(b, lo, hi, r); opt.members?.push(at(lo, hi)); };
  const fb = opt.frameTo ?? b;
  fb.part(M_SASH, () => {
    for (const [lo, hi] of [
      [[u0, v0, z0], [u0 + fw, v1, -reveal]], [[u1 - fw, v0, z0], [u1, v1, -reveal]],
      [[u0, v1 - fw, z0], [u1, v1, -reveal]], [[u0, v0, z0], [u1, v0 + fw * 1.2, -reveal + 0.02]],
    ] as [Vec3, Vec3][]) { box(fb, lo, hi, 0.006); opt.frameBoxes?.push(at(lo, hi)); }
  });
  const iu0 = u0 + fw, iu1 = u1 - fw, iv0 = v0 + fw * 1.2, iv1 = v1 - fw;
  const mid = (iv0 + iv1) / 2;
  const sw = 0.045, mw = 0.022, sd = 0.04;
  for (const [s0, s1, zf] of [[iv0, mid + 0.02, -reveal - 0.065], [mid - 0.02, iv1, -reveal - 0.02]] as const) {
    b.part(M_SASH, () => {
      member([iu0, s0, zf - sd], [iu0 + sw, s1, zf], 0.004);
      member([iu1 - sw, s0, zf - sd], [iu1, s1, zf], 0.004);
      member([iu0 + sw, s0, zf - sd], [iu1 - sw, s0 + sw, zf], 0.004);
      member([iu0 + sw, s1 - sw, zf - sd], [iu1 - sw, s1, zf], 0.004);
    });
    const pu0 = iu0 + sw, pu1 = iu1 - sw, pv0 = s0 + sw, pv1 = s1 - sw;
    const [nx, ny] = panes;
    const cw = (pu1 - pu0) / nx, ch = (pv1 - pv0) / ny;
    b.part(M_SASH, () => {
      for (let i = 1; i < nx; i++) member([pu0 + i * cw - mw / 2, pv0, zf - sd * 0.8], [pu0 + i * cw + mw / 2, pv1, zf - 0.004], 0.003);
      for (let j = 1; j < ny; j++) member([pu0, pv0 + j * ch - mw / 2, zf - sd * 0.8], [pu1, pv0 + j * ch + mw / 2, zf - 0.004], 0.003);
    });
    const zg = zf - sd * 0.45;
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const a = pu0 + i * cw + (i ? mw / 2 : 0), c = pu0 + (i + 1) * cw - (i < nx - 1 ? mw / 2 : 0);
      const d = pv0 + j * ch + (j ? mw / 2 : 0), e = pv0 + (j + 1) * ch - (j < ny - 1 ? mw / 2 : 0);
      const r = opt.rng.next();
      if (r < (opt.missing ?? 0)) continue;
      const corners: [Vec3, Vec3, Vec3, Vec3] = [[a, d, zg], [c, d, zg], [c, e, zg], [a, e, zg]];
      if (r < (opt.missing ?? 0) * 1.6) {
        // a boarded pane
        b.part(M_PLY, () => box(b, [a, d, zg - 0.006], [c, e, zg + 0.006]));
        continue;
      }
      out.push({ corners: corners.map((p) => b.at(p)) as [Vec3, Vec3, Vec3, Vec3] });
      if (!opt.noGlass) b.part(M_GLASS, () => quadOut(b, corners[0], corners[1], corners[2], corners[3], [0, 0, 1], 0));
    }
  }
  return out;
}

/** The storey and bays (along the front) of a blast, and the timing of the room's explosion. */
export interface Blast {
  storey: number;
  bays: number[];
  /** When the room is lit (s), the flame front's sweep from back to front (s). */
  light: number;
  sweep: number;
  /** Masonry the blast takes with the windows (masonry.ts): aprons, piers and what they held up. */
  masonry?: MasonrySpec;
  /** The blast wave beyond the room: front windows within `reach` m of the ignition point lose their glass
   * as the wave gets to them. */
  shock?: Shock;
}

/** The pressure wave out of a vented room: it leaves when the first blasted window fails and travels at
 * `wave` m/s (about sound speed). The glass it breaks leaves at `speed` m/s at 3 m from the ignition point,
 * falling off as 1/r (overpressure from a vent). Panes near `reach` often survive (glass that the wave only
 * just cracks stays in). The sashes stay. Its shards are flown as flakes (Piece.flake), not rigid bodies:
 * a few hundred more panes as rigid shards would swamp the contact solve. */
export interface Shock {
  reach: number;
  speed: number;
  wave?: number;
  seed?: number;
}

/** The blast room in the building frame, the ignition point and each blasted window with when it fails. */
export interface BlastPlan {
  room: { x0: number; x1: number; floor: number; ceil: number; back: number; front: number; wall: number; sill: number; head: number };
  origin: Vec3;
  windows: { opening: Opening; centre: number; width: number; breaks: number }[];
}

export function blastPlan(s: BuildingSpec, blast: Blast): BlastPlan {
  const ops = openings(s, s.bays).filter((o) => o.storey === blast.storey && blast.bays.includes(o.bay));
  const lo = Math.min(...ops.map((o) => o.u0)) - s.bayWidth * 0.5, hi = Math.max(...ops.map((o) => o.u1)) + s.bayWidth * 0.5;
  const floor = blast.storey * s.storeyHeight + 0.05, ceil = (blast.storey + 1) * s.storeyHeight - 0.35;
  const room = { x0: lo, x1: hi, floor, ceil, back: -Math.min(buildingDepth(s) - s.wall, 6), front: 0, wall: s.wall, sill: ops[0]!.v0, head: ops[0]!.v1 };
  const origin: Vec3 = [lo + (hi - lo) * 0.3, floor + 0.7, room.back + 0.5];
  const diag = Math.hypot(hi - lo, ceil - floor, room.front - room.wall - room.back);
  const windows = ops.map((o) => {
    const c = (o.u0 + o.u1) / 2;
    const d = Math.hypot(c - origin[0], (o.v0 + o.v1) / 2 - origin[1], -s.wall - origin[2]) / diag;
    return { opening: o, centre: c, width: o.u1 - o.u0, breaks: blast.light + d * blast.sweep * 0.8 };
  });
  return { room, origin, windows };
}

export interface BuildingMesh {
  mesh: Mesh;
  /** The blasted windows, in the building frame: the sashes' mesh (the outer frame stays in the wall), their
   * members as boxes, the panes. */
  breakables: { opening: Opening; frame: Mesh; members: Box3[]; frameBoxes: Box3[]; panes: Pane[]; shock?: { breaks: number; speed: number } }[];
  /** The masonry the blast takes (or null). */
  masonry: MasonryPlan | null;
}

/** The building, with the blast's windows (if any) left out as breakables. */
export function brickBuilding(s: BuildingSpec, blast?: Blast): BuildingMesh {
  const rng = new Rng(s.seed * 7919 + 13);
  const b = new MeshBuilder();
  const W = buildingWidth(s), D = buildingDepth(s), H = buildingHeight(s);
  const top = H + 1.25; // parapet top
  const breakables: BuildingMesh["breakables"] = [];
  const masonry = blast ? blastMasonry(s, blast) : null;
  const isBlast = (face: string, o: Opening) => face === "front" && !!blast && o.storey === blast.storey && blast.bays.includes(o.bay);
  // the blast wave: when it reaches a front window (from the ignition point, leaving as the first window
  // fails), how fast its glass goes, and the odds a pane breaks (sure out to half the reach, none at its edge).
  // (Pane corners are in the building frame, which on the front face is the face's own frame.)
  const shock = blast?.shock;
  const shockPlan = shock ? blastPlan(s, blast!) : null;
  const shockRng = shock ? new Rng((shock.seed ?? 1) * 6151 + 29) : null;
  const shockAt = (o: Opening): { breaks: number; speed: number; odds: number } | null => {
    if (!shock || !shockPlan) return null;
    const [ox, oy, oz] = shockPlan.origin;
    const r = Math.hypot((o.u0 + o.u1) / 2 - ox, (o.v0 + o.v1) / 2 - oy, oz);
    if (r > shock.reach) return null;
    const first = Math.min(...shockPlan.windows.map((w) => w.breaks));
    return {
      breaks: first + r / (shock.wave ?? 340),
      speed: shock.speed * 3 / Math.max(r, 3),
      odds: Math.min(1, 2 * (1 - r / shock.reach)),
    };
  };

  // the four walls, each in its own frame (u along, v up, w out)
  const faces: { name: string; len: number; at: Vec3; yaw: number; bays: number; windows: boolean }[] = [
    { name: "front", len: W, at: [0, 0, 0], yaw: 0, bays: s.bays, windows: true },
    { name: "right", len: D, at: [W, 0, 0], yaw: 90, bays: s.sideBays, windows: true },
    { name: "back", len: W, at: [W, 0, -D], yaw: 180, bays: s.bays, windows: false },
    { name: "left", len: D, at: [0, 0, -D], yaw: -90, bays: s.sideBays, windows: false },
  ];
  for (const f of faces) {
    b.push().translate(...f.at).rotate("y", f.yaw);
    const ops = f.windows ? openings(s, f.bays) : [];
    // a few openings bricked up long ago (not on the blast storey's front)
    const open: Opening[] = [], filled: Opening[] = [];
    for (const o of ops) {
      if (!isBlast(f.name, o) && rng.next() < 0.07 && !(blast && o.storey === blast.storey)) filled.push(o);
      else open.push(o);
    }
    const mason = f.name === "front" && masonry?.bounds ? masonry : null;
    b.part(M_BRICK, () => wallFace(b, f.len, s.plinth, H, mason ? [...open, masonryRect(mason, blast!.storey, -1)] : open));
    if (mason) masonryFront(b, mason, open);
    // the plinth: granite, a little proud
    b.part(M_GRANITE, () => box(b, [-0.04, 0, -0.3], [f.len + 0.04, s.plinth, 0.04], 0.01));
    // corbelled cornice: three stepped courses, then the parapet and its coping
    b.part(M_BRICK, () => {
      for (let k = 0; k < 3; k++) box(b, [-0.05 * (k + 1), H + k * 3 * COURSE, -0.3], [f.len + 0.05 * (k + 1), H + (k + 1) * 3 * COURSE, 0.05 * (k + 1)]);
      box(b, [0, H + 9 * COURSE, -0.3], [f.len, top - 0.1, 0]);
    });
    b.part(M_STONE, () => box(b, [-0.06, top - 0.1, -0.34], [f.len + 0.06, top, 0.06], 0.01));
    for (const o of filled) {
      b.part(M_INFILL, () => quadOut(b, [o.u0, o.v0, -0.04], [o.u1, o.v0, -0.04], [o.u1, o.v1, -0.04], [o.u0, o.v1, -0.04], [0, 0, 1], 0));
      reveals(b, { ...o, v0: o.v0, v1: o.v1 }, 0.04);
    }
    for (const o of open) {
      const lost = f.name === "front" && o.storey === blast?.storey ? masonry?.windows.get(o.bay) : undefined;
      reveals(b, o, s.wall, lost);
      if (isBlast(f.name, o)) {
        const fb = new MeshBuilder();
        fb.xf = b.xf.slice();
        const members: Box3[] = [], frameBoxes: Box3[] = [];
        // (a window whose masonry goes loses its frame too: it breaks up with the sashes)
        const panes = windowAssembly(fb, o, s.reveal, s.panes, { rng, noGlass: true, frameTo: lost?.frame ? fb : b, members, frameBoxes });
        if (lost?.frame) members.push(...frameBoxes.splice(0));
        breakables.push({ opening: o, frame: fb.build(), members, frameBoxes, panes });
      } else {
        const missing = o.storey === 0 ? 0.25 : rng.next() < 0.3 ? 0.12 : 0.02;
        const hit = f.name === "front" ? shockAt(o) : null;
        if (!hit) { windowAssembly(b, o, s.reveal, s.panes, { rng, missing }); continue; }
        // (the same rng draws as an intact window, so the rest of the building doesn't change)
        const panes = windowAssembly(b, o, s.reveal, s.panes, { rng, missing, noGlass: true });
        const broken: Pane[] = [];
        for (const p of panes) {
          if (shockRng!.next() < hit.odds) broken.push(p);
          else b.part(M_GLASS, () => quadOut(b, p.corners[0], p.corners[1], p.corners[2], p.corners[3], [0, 0, 1], 0));
        }
        if (broken.length) breakables.push({ opening: o, frame: new MeshBuilder().build(), members: [], frameBoxes: [], panes: broken, shock: { breaks: hit.breaks, speed: hit.speed } });
      }
    }
    // cast-iron downpipes at the ends of the long faces, with brackets
    if (f.name === "front" || f.name === "back") {
      for (const u of [0.35, f.len - 0.35]) {
        b.part(M_IRON, () => {
          tube(b, [[u, 0.05, 0.11], [u, H - 0.3, 0.11], [u, H - 0.1, 0.2]], 0.055, 10);
          box(b, [u - 0.2, H - 0.25, -0.02], [u + 0.2, H - 0.02, 0.32], 0.01); // hopper head
          for (let y = 1.5; y < H - 0.5; y += 1.8) box(b, [u - 0.07, y, 0], [u + 0.07, y + 0.05, 0.08]);
        });
      }
    }
    // a faded painted sign high on the right side
    if (f.name === "right" && s.sign) {
      const lines = s.sign;
      const hgt = [0.9, 0.6];
      let y = H - 0.6;
      b.part(M_SIGN, () => {
        for (let i = 0; i < lines.length; i++) {
          const t = strokeText(lines[i]!, hgt[i] ?? 0.6, 0.16);
          const u0 = (f.len - t.width) / 2;
          y -= (hgt[i] ?? 0.6) + 0.35;
          decal(b, t.polys, (u, v) => ({ p: [u0 + u, y + v, 0], n: [0, 0, 1] }), 0.5, [], [], 1.5e-3);
        }
      });
    }
    b.pop();
  }
  // the pavement along the front and the right side: concrete slabs, a granite kerb
  const pw = PAVEMENT, ph = 0.15;
  b.part(M_PAVE, () => {
    quadOut(b, [-12, ph, 0], [W + pw, ph, 0], [W + pw, ph, pw], [-12, ph, pw], [0, 1, 0], 0);
    quadOut(b, [W, ph, -D - 12], [W + pw, ph, -D - 12], [W + pw, ph, 0], [W, ph, 0], [0, 1, 0], 0);
  });
  b.part(M_GRANITE, () => {
    box(b, [-12, 0, pw - 0.15], [W + pw, ph + 0.003, pw], 0.01);
    box(b, [W + pw - 0.15, 0, -D - 12], [W + pw, ph + 0.003, pw], 0.01);
  });
  // the roof
  b.part(M_STONE, () => quadOut(b, [0, top - 1.0, 0], [W, top - 1.0, 0], [W, top - 1.0, -D], [0, top - 1.0, -D], [0, 1, 0], 0));
  // inside: each storey's floor and ceiling, the back wall's inner face, a row of cast-iron columns
  b.part(M_INTERIOR, () => {
    const zi = -s.wall, zb = -D + s.wall;
    for (let k = 0; k < s.storeys; k++) {
      const fy = k * s.storeyHeight + (k === 0 ? s.plinth * 0.5 : 0.05), cy = (k + 1) * s.storeyHeight - 0.35;
      quadOut(b, [s.wall, fy, zi], [W - s.wall, fy, zi], [W - s.wall, fy, zb], [s.wall, fy, zb], [0, 1, 0], 0);
      quadOut(b, [s.wall, cy, zi], [W - s.wall, cy, zi], [W - s.wall, cy, zb], [s.wall, cy, zb], [0, -1, 0], 0);
      quadOut(b, [s.wall, fy, zb], [W - s.wall, fy, zb], [W - s.wall, cy, zb], [s.wall, cy, zb], [0, 0, 1], 0);
      quadOut(b, [s.wall, fy, zi], [s.wall, fy, zb], [s.wall, cy, zb], [s.wall, cy, zi], [1, 0, 0], 0);
      quadOut(b, [W - s.wall, fy, zi], [W - s.wall, fy, zb], [W - s.wall, cy, zb], [W - s.wall, cy, zi], [-1, 0, 0], 0);
      // beams under the ceiling, front to back, on the bay lines
      for (let i = 1; i < s.bays; i++) box(b, [i * s.bayWidth - 0.12, cy - 0.3, zb], [i * s.bayWidth + 0.12, cy, zi]);
    }
  });
  // the blast room's own walls (partitions across the floor at its ends): the fire lights only its room
  if (blast) {
    const r = blastPlan(s, blast).room;
    b.part(M_INTERIOR, () => {
      for (const x of [r.x0, r.x1]) quadOut(b, [x, r.floor - 0.05, -s.wall], [x, r.floor - 0.05, r.back], [x, r.ceil + 0.05, r.back], [x, r.ceil + 0.05, -s.wall], [1, 0, 0], 0);
      quadOut(b, [r.x0, r.floor - 0.05, r.back], [r.x1, r.floor - 0.05, r.back], [r.x1, r.ceil + 0.05, r.back], [r.x0, r.ceil + 0.05, r.back], [0, 0, 1], 0);
    });
  }
  b.part(M_IRON, () => {
    for (let k = 0; k < s.storeys; k++) {
      const fy = k * s.storeyHeight + 0.05, cy = (k + 1) * s.storeyHeight - 0.65;
      for (let i = 1; i < s.bays; i++) {
        b.push().translate(i * s.bayWidth, 0, -D / 2).rotate("x", -90);
        cylinder(b, 0.1, fy, cy, 10, false);
        b.pop();
      }
    }
  });
  return { mesh: b.build(), breakables, masonry };
}

/** Glass (kg/m^3, m) and the sashes' painted pine: the blast's impulse per area moves each by its mass per area. */
const GLASS_AREAL = 2500 * 0.004, PINE = 550;

/** The blasted windows' pieces: every pane in shards, the sashes' members broken into lengths, thrown out
 * of the face (+z in the building frame) when each window fails. `speed`: the glass's launch speed (m/s) at
 * the middle of a window -- the pressure pulse's impulse p tau over the glass's mass per area; a pane nearer
 * the window's edge gets less, and the heavier wood goes slower in proportion to its mass per area. */
export function blastPieces(bm: BuildingMesh, plan: BlastPlan, speed = 16, seed = 5): Piece[] {
  const rng = new Rng(seed * 104729 + 7);
  const pieces: Piece[] = [], shocked: Piece[] = [];
  const srng = new Rng(seed * 7919 + 101);
  for (const br of bm.breakables) {
    if (br.shock) {
      // the blast wave's glass: all of it flown as flakes (see Shock), on its own rng and after everything
      // else, so the blasted windows and the masonry come out as they do without it
      for (const p of br.panes) {
        for (const q of shatterPane(p.corners, [0, 0, 1], br.shock.speed * srng.range(0.8, 1.2), br.shock.breaks + srng.range(0, 0.004), M_SHARD, srng)) shocked.push({ ...q, flake: true });
      }
      continue;
    }
    const w = plan.windows.find((x) => x.opening.bay === br.opening.bay && x.opening.storey === br.opening.storey);
    if (!w) continue;
    const o = br.opening, cu = (o.u0 + o.u1) / 2, cv = (o.v0 + o.v1) / 2;
    // the pulse over the opening: strongest at its middle (the vent's jet), weaker toward the reveals
    const pulse = (x: number, y: number) => 1.1 - 0.45 * Math.min(1, Math.hypot((x - cu) / (o.u1 - o.u0), (y - cv) / (o.v1 - o.v0)) * 1.6);
    for (const p of br.panes) {
      const c = p.corners, px = (c[0][0] + c[2][0]) / 2, py = (c[0][1] + c[2][1]) / 2;
      // (the pane cracks at the pulse's arrival, a few ms apart across the window)
      const t = w.breaks + 0.006 * Math.hypot((px - cu) / (o.u1 - o.u0), (py - cv) / (o.v1 - o.v0));
      pieces.push(...shatterPane(c, [0, 0, 1], speed * pulse(px, py), t, M_SHARD, rng));
    }
    // the sashes: each member snaps at its joints and once or twice along its length, a few ms after the glass
    for (const m of splitMembers(br.members, rng)) {
      const e: Vec3 = [m.hi[0] - m.lo[0], m.hi[1] - m.lo[1], m.hi[2] - m.lo[2]];
      const long = e[0] >= e[1] ? 0 : 1;
      const u: Vec3 = long === 0 ? [1, 0, 0] : [0, 1, 0], v: Vec3 = long === 0 ? [0, 1, 0] : [-1, 0, 0], n: Vec3 = [0, 0, 1];
      const half: Vec3 = [e[long]! / 2, e[1 - long]! / 2, e[2] / 2];
      const pos: Vec3 = [(m.lo[0] + m.hi[0]) / 2, (m.lo[1] + m.hi[1]) / 2, (m.lo[2] + m.hi[2]) / 2];
      const s = (speed * pulse(pos[0], pos[1]) * GLASS_AREAL) / (PINE * e[2]) * rng.range(0.85, 1.15);
      pieces.push({
        half, thickness: e[2], material: M_SASH, pos, axes: [u, v, n],
        vel: [rng.gauss(0.08) * s, rng.range(0, 0.12) * s, s], spin: [rng.gauss(5), rng.gauss(5), rng.gauss(5)],
        release: w.breaks + rng.range(0.004, 0.015), radius: Math.hypot(...half),
      });
    }
  }
  if (bm.masonry) pieces.push(...masonryPieces(bm.masonry, pieces.length, seed));
  pieces.push(...shocked);
  return pieces;
}

/** Sash members into the lengths they break into: a member running across others (a glazing bar through
 * its neighbours) is cut where they cross it, then any length over 0.3 m snaps once or twice at random. */
function splitMembers(members: Box3[], rng: Rng): Box3[] {
  const out: Box3[] = [];
  for (const m of members) {
    const e = [m.hi[0] - m.lo[0], m.hi[1] - m.lo[1]];
    const a = e[0]! >= e[1]! ? 0 : 1, c = 1 - a;
    // where others cross it: their span along its axis, if they overlap it across and in depth
    const cuts: [number, number][] = [];
    for (const k of members) {
      if (k === m) continue;
      if (k.lo[c]! < m.hi[c]! && k.hi[c]! > m.lo[c]! && k.lo[2] < m.hi[2] && k.hi[2] > m.lo[2] && k.lo[a]! > m.lo[a]! - 1e-6 && k.hi[a]! < m.hi[a]! + 1e-6 && k.hi[a]! - k.lo[a]! < e[a]! * 0.5)
        cuts.push([k.lo[a]!, k.hi[a]!]);
    }
    cuts.sort((p, q) => p[0] - q[0]);
    let x = m.lo[a]!;
    const spans: [number, number][] = [];
    for (const [c0, c1] of cuts) { if (c0 - x > 0.02) spans.push([x, c0]); x = Math.max(x, c1); }
    if (m.hi[a]! - x > 0.02) spans.push([x, m.hi[a]!]);
    for (const [s0, s1] of spans) {
      const pts = [s0];
      const L = s1 - s0, snaps = L > 0.6 ? 2 : L > 0.3 ? 1 : 0;
      for (let i = 1; i <= snaps; i++) pts.push(s0 + (L * (i + rng.range(-0.25, 0.25))) / (snaps + 1));
      pts.push(s1);
      for (let i = 0; i + 1 < pts.length; i++) {
        const lo = m.lo.slice() as Vec3, hi = m.hi.slice() as Vec3;
        // (a hair apart, so the lengths start out of contact)
        lo[a] = pts[i]! + 5e-4; hi[a] = pts[i + 1]! - 5e-4;
        out.push({ lo, hi });
      }
    }
  }
  return out;
}

/** What the debris collides with, in the building frame: the front wall round its openings (the blasted
 * windows open; the others closed at their glass), every opening's sill and lintel, the blasted windows'
 * frames that stay in the wall, the blast room's floor, ceiling and walls, the plinth, and the pavement with
 * its kerb (the road is the ground, y = 0). */
/** Boxes minus the box (lo, hi): each box it cuts becomes up to six round the hole. */
function carve(boxes: Box3[], lo: Vec3, hi: Vec3): void {
  for (let i = boxes.length - 1; i >= 0; i--) {
    const b = boxes[i]!;
    if (![0, 1, 2].every((k) => b.lo[k]! < hi[k]! && lo[k]! < b.hi[k]!)) continue;
    boxes.splice(i, 1);
    const l: Vec3 = [...b.lo], h: Vec3 = [...b.hi];
    for (let k = 0; k < 3; k++) {
      if (l[k]! < lo[k]!) { const a: Vec3 = [...l], c: Vec3 = [...h]; c[k] = lo[k]!; boxes.push({ lo: a, hi: c }); l[k] = lo[k]!; }
      if (h[k]! > hi[k]!) { const a: Vec3 = [...l], c: Vec3 = [...h]; a[k] = hi[k]!; boxes.push({ lo: a, hi: c }); h[k] = hi[k]!; }
    }
  }
}

export function blastStatics(s: BuildingSpec, bm: BuildingMesh, blast: Blast): Box3[] {
  const W = buildingWidth(s), D = buildingDepth(s), H = buildingHeight(s);
  const out: Box3[] = [];
  const add = (lo: Vec3, hi: Vec3) => out.push({ lo, hi });
  const ops = openings(s, s.bays);
  const blasted = (o: Opening) => o.storey === blast.storey && blast.bays.includes(o.bay);
  // the wall: cells of the openings' grid that are brick
  const m = bm.masonry?.bounds ? bm.masonry : null;
  const mr = m ? masonryRect(m, blast.storey, -1) : null;
  const us = [...new Set([0, W, ...ops.flatMap((o) => [o.u0, o.u1]), ...(mr ? [mr.u0, mr.u1] : [])])].sort((a, b) => a - b);
  const vs = [...new Set([s.plinth, H, ...ops.flatMap((o) => [o.v0, o.v1]), ...(mr ? [mr.v0, mr.v1] : [])])].sort((a, b) => a - b);
  for (let i = 0; i + 1 < us.length; i++) for (let j = 0; j + 1 < vs.length; j++) {
    const cu = (us[i]! + us[i + 1]!) / 2, cv = (vs[j]! + vs[j + 1]!) / 2;
    if (mr && cu > mr.u0 && cu < mr.u1 && cv > mr.v0 && cv < mr.v1) continue;
    const hole = ops.find((o) => cu > o.u0 && cu < o.u1 && cv > o.v0 && cv < o.v1);
    if (!hole) add([us[i]!, vs[j]!, -s.wall], [us[i + 1]!, vs[j + 1]!, 0]);
    // a window that stays: solid from its glass back
    else if (!blasted(hole)) add([us[i]!, vs[j]!, -s.wall], [us[i + 1]!, vs[j + 1]!, -s.reveal - 0.04]);
  }
  if (m && mr) {
    // inside the masonry's bounds: the brick left standing, course by course (runs of equal courses merged)
    const CH = BRICK_COURSE;
    const standing = (r: number): [number, number][] => {
      const cuts = [...new Set([mr.u0, mr.u1, ...(m.holes.get(r) ?? []).flat(), ...ops.filter((o) => o.v0 <= r * CH + 1e-6 && o.v1 >= (r + 1) * CH - 1e-6).flatMap((o) => [o.u0, o.u1])])].filter((u) => u >= mr.u0 && u <= mr.u1).sort((a, b) => a - b);
      const out: [number, number][] = [];
      for (let i = 0; i + 1 < cuts.length; i++) {
        const u = (cuts[i]! + cuts[i + 1]!) / 2;
        const inHole = (m.holes.get(r) ?? []).some(([a, c]) => u > a && u < c);
        const inWin = ops.some((o) => u > o.u0 && u < o.u1 && o.v0 <= r * CH + 1e-6 && o.v1 >= (r + 1) * CH - 1e-6);
        if (!inHole && !inWin) out.push([cuts[i]!, cuts[i + 1]!]);
      }
      return out;
    };
    const b0 = m.bounds!.r0, b1 = m.bounds!.r1;
    let start = b0, prev = JSON.stringify(standing(b0));
    for (let r = b0 + 1; r <= b1; r++) {
      const cur = r < b1 ? JSON.stringify(standing(r)) : "";
      if (cur === prev) continue;
      for (const [a, c] of JSON.parse(prev) as [number, number][]) add([a, start * CH, -s.wall], [c, r * CH, 0]);
      start = r; prev = cur;
    }
  }
  for (const o of ops) {
    const lost = o.storey === blast.storey ? m?.windows.get(o.bay) : undefined;
    if (!lost?.sill) add([o.u0 - 0.1, o.v0 - 0.13, -0.2], [o.u1 + 0.1, o.v0 + 0.005, 0.055]);
    if (!lost?.lintel) add([o.u0 - 0.16, o.v1, -0.1], [o.u1 + 0.16, o.v1 + 4 * COURSE, 0.012]);
  }
  // the sills and lintels that go bear on the standing jambs: their ends are cut out of the wall's boxes, or a
  // stone starts 0.1 m inside the wall and the overlap clamps it and the panel under it in place
  if (m) for (const p of m.panels) for (const st of p.stones) carve(out, st.lo, st.hi);
  // a blown panel's standing edge is toothed round it, and a piece under a tooth binds against it as the panel
  // goes: the collision boxes stop at the panel's outline (teeth and all); the toothed face is still drawn
  if (m) for (const p of m.panels) if (p.kind === "blow" && p.blocks.length) {
    const u0 = Math.min(...p.blocks.map((k) => k.u0)), u1 = Math.max(...p.blocks.map((k) => k.u1));
    const r0 = Math.min(...p.blocks.map((k) => k.r0)), r1 = Math.max(...p.blocks.map((k) => k.r1));
    carve(out, [u0, r0 * BRICK_COURSE, -s.wall], [u1, r1 * BRICK_COURSE, 0.2]);
  }
  for (const br of bm.breakables) for (const f of br.frameBoxes) add(f.lo, f.hi);
  // the blast room
  const r = blastPlan(s, blast).room;
  add([r.x0, r.floor - 0.3, r.back], [r.x1, r.floor, -s.wall]);
  add([r.x0, r.ceil, r.back], [r.x1, r.ceil + 0.3, -s.wall]);
  add([r.x0, r.floor, r.back - 0.3], [r.x1, r.ceil, r.back]);
  add([r.x0 - 0.3, r.floor, r.back], [r.x0, r.ceil, -s.wall]);
  add([r.x1, r.floor, r.back], [r.x1 + 0.3, r.ceil, -s.wall]);
  // the plinth, the pavement and kerb (front and right side)
  add([-0.04, 0, -0.3], [W + 0.04, s.plinth, 0.04]);
  add([-12, 0, 0], [W + PAVEMENT, 0.15, PAVEMENT]);
  add([W, 0, -D - 12], [W + PAVEMENT, 0.15, 0]);
  return out;
}

/** The blasted windows still standing at time t: frame, sashes and glass, until each fails. */
export function intactBlastWindows(bm: BuildingMesh, plan: BlastPlan, t: number): Mesh {
  const b = new MeshBuilder();
  for (const br of bm.breakables) {
    if (br.shock) {
      if (t < br.shock.breaks) b.part(M_GLASS, () => { for (const p of br.panes) quadOut(b, p.corners[0], p.corners[1], p.corners[2], p.corners[3], [0, 0, 1], 0); });
      continue;
    }
    const w = plan.windows.find((x) => x.opening.bay === br.opening.bay && x.opening.storey === br.opening.storey);
    if (w && t >= w.breaks) continue;
    b.merge(br.frame);
    b.part(M_GLASS, () => { for (const p of br.panes) quadOut(b, p.corners[0], p.corners[1], p.corners[2], p.corners[3], [0, 0, 1], 0); });
  }
  return b.build();
}
