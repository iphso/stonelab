// A ship to render, built from the hull's own lines (@stonelab/physics rigid/vessel.ts), so what is drawn is
// what the solver floats: the same half-breadths, keel, sheer and forecastle, the same houses. Everything is
// in the hull frame (x forward from midships, y up from the keel's baseline, z to starboard).
//
// The ship is several meshes, one per paint (the path tracer's container materials take their colour per
// instance): the topsides with the bulwarks and the transom; the bottom below the boot top (antifouling);
// the deck; the house (with its windows in glass, the mast, stack and liferafts); and the working gear aft
// (gantry, winch drums). Each gets a per-triangle motion buffer so a renderer can blur it as the ship moves.
import { TRAWLER, Vessel } from "@stonelab/physics/rigid/vessel";
import { MeshBuilder, type Mesh, type Vec3 } from "./mesh.js";
import { box, tube } from "./primitives.js";

export interface ShipMeshes {
  vessel: Vessel;
  topsides: Mesh;
  bottom: Mesh;
  deck: Mesh;
  house: Mesh;
  gear: Mesh;
  /** The working deck's clutter: nets on the drum and heaped, floats, fish boxes (a fishing vessel's;
   * absent on small boats). */
  net?: Mesh;
  /** The lamps, in the hull's frame (its origin amidships at the keel, x forward): where each is, the way
   * it faces, and which (the lamp materials: 30 flood, 31 port, 32 starboard, 33 masthead). */
  lamps: { at: Vec3; face: Vec3; kind: number }[];
}

/** The boot top above the design draft (m). */
export const BOOT_TOP = 0.35;
/** The material ids (pathtrace/mesh.ts): 0 paint, 1 paint (finer chips); 30-33 lamps (flood, port and
 * starboard sidelights, masthead); 34 a ship's window (dark glass, a dim lit room behind); 35 a ship's plating
 * (welded panels, weeping rust, salt); 36 a hull's bottom (antifouling, fouling under the boot top, scrapes,
 * streaming wet). */
const PAINT = 0, PAINT_FINE = 1, WINDOW = 34, PLATING = 35, BOTTOM = 36, FLOOD = 30, PORT_LIGHT = 31, STBD_LIGHT = 32, MASTHEAD = 33;

export function shipMeshes(vessel: Vessel = new Vessel(TRAWLER), stations = 180): ShipMeshes {
  const s = vessel.spec;
  const L = s.length, x0 = -L / 2, x1 = L / 2;
  // stations packed towards the ends (the stem and the stern turn quickly)
  const xs = Array.from({ length: stations + 1 }, (_, i) => {
    const u = i / stations;
    return x0 + (x1 - x0) * (u - 0.035 * Math.sin(2 * Math.PI * u));
  });
  const boot = s.draft + BOOT_TOP;
  // the bulwark as the solver has it (rigid/vessel.ts sdfBulwark), freeing ports and all
  const BULWARK = s.bulwark?.height ?? 1.05;
  const BULWARK_T = s.bulwark?.thickness ?? 0.14;
  const ports = s.bulwark?.ports;
  const inPort = (x: number) => {
    if (!ports) return false;
    const u = x - x0 - ports.spacing / 2;
    const m = u - ports.spacing * Math.round(u / ports.spacing);
    return Math.abs(m) < ports.length / 2 && x > x0 + ports.spacing / 2 - ports.length;
  };
  // rust streaks: below each freeing port and the hawse pipes, a stain running down the topsides
  const streak = (x: number, y: number) => {
    const deck = vessel.deckAt(x);
    let w = 0;
    if (ports) {
      const u = x - x0 - ports.spacing / 2;
      const m = u - ports.spacing * Math.round(u / ports.spacing);
      // a narrow run under the port's middle, a little to one side at random
      const off = 0.25 * Math.sin(Math.round(u / ports.spacing) * 12.9898);
      w = Math.max(w, Math.max(0, 1 - Math.abs(m - off) / 0.35) * Math.max(0, 1 - (deck - y) / 2.6));
    }
    // the hawse pipe forward, its anchor's rust smear
    const hx = x1 - 4.5;
    w = Math.max(w, Math.max(0, 1 - Math.abs(x - hx) / 0.6) * Math.max(0, 1 - Math.abs(y - (deck - 1.2)) / 2.2));
    return Math.min(1, w);
  };
  const hb = (x: number, y: number) => vessel.halfBreadth(x, y);
  // outward normal of the starboard side at (x, y): the gradient of |z| - halfBreadth
  const sideNormal = (x: number, y: number): Vec3 => {
    const e = 0.04;
    const bx = (hb(x + e, y) - hb(x - e, y)) / (2 * e);
    const by = (hb(x, y + e) - hb(x, y - e)) / (2 * e);
    const n = Math.hypot(bx, by, 1);
    return [-bx / n, -by / n, 1 / n];
  };

  /** Both sides' skin between y = lo(x) and y = hi(x), `levels` rows; `bulwark` rows sit over the deck at
   * the deck edge's breadth (vertical). */
  const sides = (b: MeshBuilder, lo: (x: number) => number, hi: (x: number) => number, levels: number, packed: boolean, bulwark = false) => {
    for (const side of [1, -1]) {
      const grid: number[][] = [];
      for (const x of xs) {
        const row: number[] = [];
        const y0 = lo(x), y1 = hi(x);
        const deck = vessel.deckAt(x);
        for (let j = 0; j <= levels; j++) {
          const t = j / levels;
          const y = y0 + (y1 - y0) * (packed ? (1 - Math.cos((t * Math.PI) / 2)) ** 0.85 : t);
          const atDeck = bulwark ? Math.min(y, deck) : y;
          const z = hb(x, atDeck);
          const n = sideNormal(x, bulwark ? deck - 0.05 : Math.min(y, deck - 0.02));
          if (bulwark) { n[1] = 0; const m = Math.hypot(n[0], n[2]) || 1; n[0] /= m; n[2] /= m; }
          // wear: the top edge of the bulwark, the stem's forward edge, rust streaks down the sides
          const wear = bulwark && j === levels ? 1 : Math.max(Math.min(1, Math.max(0, (x - (x1 - 1.2)) / 1.2)) * 0.6, 0.85 * streak(x, y));
          row.push(b.vertex([x, y, side * z], [n[0], n[1], side * n[2]], wear));
        }
        grid.push(row);
      }
      for (let i = 0; i < xs.length - 1; i++)
        for (let j = 0; j < levels; j++) {
          const a = grid[i]![j]!, c = grid[i + 1]![j]!, d = grid[i + 1]![j + 1]!, e = grid[i]![j + 1]!;
          // outward: starboard (+z) seen from +z, x forward, y up is counter-clockwise a c d e
          if (side > 0) { b.tri(a, c, d); b.tri(a, d, e); }
          else { b.tri(a, d, c); b.tri(a, e, d); }
        }
    }
  };
  /** The transom (x = x0, facing aft) between two heights. */
  const transom = (b: MeshBuilder, y0: number, y1: number, rows: number) => {
    for (let j = 0; j < rows; j++) {
      const ya = y0 + ((y1 - y0) * j) / rows, yb = y0 + ((y1 - y0) * (j + 1)) / rows;
      const deck = vessel.deckAt(x0);
      const za = hb(x0 + 1e-3, Math.min(ya, deck)), zb = hb(x0 + 1e-3, Math.min(yb, deck));
      b.quad([x0, ya, za], [x0, ya, -za], [x0, yb, -zb], [x0, yb, zb], j === rows - 1 && yb > deck ? [0, 0, 1, 1] : 0);
    }
  };

  // Topsides: boot top to the deck edge, then the bulwark's outside, its cap and its inside, the transom.
  const top = new MeshBuilder();
  top.material = PLATING;
  sides(top, () => boot, (x) => vessel.deckAt(x), 12, false);
  transom(top, boot, vessel.deckAt(x0) + BULWARK, 8);
  // The bulwarks, span by span: outside, inside and cap rail, open at the foot over each freeing port
  // (its lintel's underside closing the gap); they end where the bow narrows (as sdfBulwark's).
  for (const side of [1, -1]) {
    for (let i = 0; i < xs.length - 1; i++) {
      const xa = xs[i]!, xb = xs[i + 1]!;
      const da = vessel.deckAt(xa), db = vessel.deckAt(xb);
      const za = hb(xa, da - 0.02), zb = hb(xb, db - 0.02);
      if (za < 0.3 || zb < 0.3) continue;
      const ia = za - BULWARK_T, ib = zb - BULWARK_T;
      const lift = inPort((xa + xb) / 2) ? ports!.height : 0;
      const nOut: Vec3 = [0, 0, side];
      const wa = 0.85 * streak(xa, da), wb = 0.85 * streak(xb, db);
      quadFacing(top, [[xa, da + lift, side * za], [xb, db + lift, side * zb], [xb, db + BULWARK, side * zb], [xa, da + BULWARK, side * za]], nOut, Math.max(wa, wb));
      quadFacing(top, [[xa, da + lift, side * ia], [xb, db + lift, side * ib], [xb, db + BULWARK, side * ib], [xa, da + BULWARK, side * ia]], [0, 0, -side], 0);
      quadFacing(top, [[xa, da + BULWARK, side * za], [xb, db + BULWARK, side * zb], [xb, db + BULWARK, side * ib], [xa, da + BULWARK, side * ia]], [0, 1, 0], 1);
      if (lift > 0) quadFacing(top, [[xa, da + lift, side * za], [xb, db + lift, side * zb], [xb, db + lift, side * ib], [xa, da + lift, side * ia]], [0, -1, 0], 0.6);
      // the port's ends (jambs) where a span starts or stops one
      const prevPort = inPort((xs[Math.max(i - 1, 0)]! + xa) / 2), nextPort = inPort((xb + xs[Math.min(i + 2, xs.length - 1)]!) / 2);
      if (lift > 0 && !prevPort) quadFacing(top, [[xa, da, side * za], [xa, da, side * ia], [xa, da + lift, side * ia], [xa, da + lift, side * za]], [1, 0, 0], 0.6);
      if (lift > 0 && !nextPort) quadFacing(top, [[xb, db, side * zb], [xb, db, side * ib], [xb, db + lift, side * ib], [xb, db + lift, side * zb]], [-1, 0, 0], 0.6);
    }
  }
  // A rubbing strake (a half-round steel fender) a little under the deck edge, stem to stern: the sheer
  // as a line of light along the hull.
  for (const side of [1, -1]) {
    const path: Vec3[] = [];
    for (let i = 0; i < xs.length; i += 3) {
      const x = xs[i]!, y = vessel.deckAt(x) - 0.3, z = hb(x, y);
      if (z < 0.25) continue;
      path.push([x, y, side * (z + 0.06)]);
    }
    tube(top, path, 0.11, 8, false);
  }
  // across the transom: its inside face and cap (the solver's stern wall)
  {
    const d = vessel.deckAt(x0), z = hb(x0 + 1e-3, d - 0.02), xi = x0 + BULWARK_T;
    quadFacing(top, [[xi, d, -z], [xi, d, z], [xi, d + BULWARK, z], [xi, d + BULWARK, -z]], [1, 0, 0], 0);
    quadFacing(top, [[x0, d + BULWARK, -z], [x0, d + BULWARK, z], [xi, d + BULWARK, z], [xi, d + BULWARK, -z]], [0, 1, 0], 1);
  }

  // Bottom: the keel to the boot top, the flat of the keel, the transom below the boot top.
  const bot = new MeshBuilder();
  bot.material = BOTTOM;
  sides(bot, (x) => vessel.keelAt(x), () => boot, 14, true);
  for (let i = 0; i < xs.length - 1; i++) {
    const xa = xs[i]!, xb = xs[i + 1]!, ka = vessel.keelAt(xa), kb = vessel.keelAt(xb);
    const za = hb(xa, ka), zb = hb(xb, kb);
    if (za + zb > 1e-4) quadFacing(bot, [[xa, ka, za], [xb, kb, zb], [xb, kb, -zb], [xa, ka, -za]], [0, -1, 0], 0);
  }
  transom(bot, vessel.keelAt(x0), boot, 6);

  // Deck: across between the bulwarks' insides, along the stations; and the forecastle's front bulkhead.
  const dk = new MeshBuilder();
  dk.material = PAINT_FINE;
  {
    const across = 8;
    const grid: number[][] = [];
    for (const x of xs) {
      const d = vessel.deckAt(x), e = 0.05;
      const slope = (vessel.deckAt(x + e) - vessel.deckAt(x - e)) / (2 * e);
      const w = Math.max(hb(x, d) - BULWARK_T, 0);
      const n = Math.hypot(slope, 1);
      const row: number[] = [];
      for (let k = 0; k <= across; k++) {
        const z = -w + (2 * w * k) / across;
        // a little camber: the deck sheds water to the sides
        const camber = 0.12 * (1 - (z / Math.max(s.beam / 2, 1)) ** 2);
        row.push(dk.vertex([x, d + camber, z], [-slope / n, 1 / n, 0], 0, k === 0 || k === across ? 0.8 : 0));
      }
      grid.push(row);
    }
    for (let i = 0; i < xs.length - 1; i++)
      for (let k = 0; k < across; k++) {
        const a = grid[i]![k]!, c = grid[i + 1]![k]!, d = grid[i + 1]![k + 1]!, e = grid[i]![k + 1]!;
        // facing up: x forward, z to starboard: (a, e, d), (a, d, c)
        dk.tri(a, e, d); dk.tri(a, d, c);
      }
  }

  // House: the tiers (chamfered boxes), windows, the stack, the mast and its radar, liferafts, roof rails.
  const hs = new MeshBuilder();
  hs.material = PLATING;
  const tiers = vessel.tiers();
  // (generous chamfers: welded plate houses have rolled corners, and the boxes read softer)
  for (const t of tiers) box(hs, [t.x0, t.bottom, -t.half], [t.x1, t.top, t.half], 0.22);
  const wh = tiers[tiers.length - 1]!;
  hs.material = WINDOW;
  {
    // the wheelhouse: a band of windows all round (forward raked panes would be the next step)
    const y0 = wh.top - 1.45, y1 = wh.top - 0.45, eps = 0.012;
    const fw = 2 * wh.half, n = 6, gap = 0.12, pw = (fw - gap * (n + 1)) / n;
    for (let k = 0; k < n; k++) {
      const z0 = -wh.half + gap + k * (pw + gap), z1 = z0 + pw;
      quadFacing(hs, [[wh.x1 + eps, y0, z0], [wh.x1 + eps, y0, z1], [wh.x1 + eps, y1, z1], [wh.x1 + eps, y1, z0]], [1, 0, 0], 0);
      quadFacing(hs, [[wh.x0 - eps, y0, z0], [wh.x0 - eps, y0, z1], [wh.x0 - eps, y1, z1], [wh.x0 - eps, y1, z0]], [-1, 0, 0], 0);
    }
    for (const side of [1, -1]) {
      const len = wh.x1 - wh.x0, m = 4, sw = (len - gap * (m + 1)) / m;
      for (let k = 0; k < m; k++) {
        const xa = wh.x0 + gap + k * (sw + gap), xb = xa + sw, z = side * (wh.half + eps);
        quadFacing(hs, [[xa, y0, z], [xb, y0, z], [xb, y1, z], [xa, y1, z]], [0, 0, side], 0);
      }
      // the lower tier: a row of small rectangular ports
      const lt = tiers[0]!;
      for (let x = lt.x0 + 0.8; x < lt.x1 - 0.8; x += 1.6) {
        const z = side * (lt.half + eps), ya = lt.top - 1.3, yb = lt.top - 0.7;
        quadFacing(hs, [[x, ya, z], [x + 0.7, ya, z], [x + 0.7, yb, z], [x, yb, z]], [0, 0, side], 0);
      }
    }
  }
  hs.material = PAINT;
  // a visor over the wheelhouse's front windows, and its wings out to the sides
  box(hs, [wh.x1 - 0.1, wh.top - 0.32, -wh.half - 0.15], [wh.x1 + 0.55, wh.top - 0.2, wh.half + 0.15], 0.04);
  for (const side of [1, -1]) box(hs, [wh.x1 - 1.6, wh.top - 1.6, side > 0 ? wh.half : -wh.half - 1.1], [wh.x1 - 0.2, wh.top - 1.45, side > 0 ? wh.half + 1.1 : -wh.half], 0.03);
  // Lamps: working floods on the wheelhouse's front corners (looking forward and down at the bow), on
  // its back (down onto the working deck) and on the gantry; sidelights on the bridge wings, a masthead
  // light. Each a small housing with a lens of lamp material.
  const lamps: ShipMeshes["lamps"] = [];
  const lamp = (at: Vec3, face: Vec3, mat: number, size = 0.45) => {
    const h = size / 2;
    lamps.push({ at: [at[0] + face[0] * (h + 0.05), at[1] + face[1] * (h + 0.05), at[2] + face[2] * (h + 0.05)], face, kind: mat });
    box(hs, [at[0] - h, at[1] - h, at[2] - h], [at[0] + h, at[1] + h, at[2] + h], 0.03);
    hs.material = mat;
    const c: Vec3 = [at[0] + face[0] * (h + 0.01), at[1] + face[1] * (h + 0.01), at[2] + face[2] * (h + 0.01)];
    const u: Vec3 = Math.abs(face[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const v: Vec3 = [face[1] * u[2] - face[2] * u[1], face[2] * u[0] - face[0] * u[2], face[0] * u[1] - face[1] * u[0]];
    const r = h * 0.8;
    const P = (a: number, b: number): Vec3 => [c[0] + (u[0] * a + v[0] * b) * r, c[1] + (u[1] * a + v[1] * b) * r, c[2] + (u[2] * a + v[2] * b) * r];
    quadFacing(hs, [P(-1, -1), P(1, -1), P(1, 1), P(-1, 1)], face, 0);
    hs.material = PAINT;
  };
  for (const side of [1, -1]) {
    lamp([wh.x1 + 0.1, wh.top + 0.25, side * (wh.half - 0.4)], [0.94, -0.34, 0], FLOOD);
    lamp([wh.x0 - 0.1, wh.top + 0.25, side * (wh.half - 0.6)], [-0.9, -0.44, 0], FLOOD);
    lamp([wh.x1 - 0.9, wh.top - 1.35, side * (wh.half + 0.95)], [0, 0, side], side > 0 ? STBD_LIGHT : PORT_LIGHT, 0.34);
  }
  // mast on the wheelhouse roof, a radar bar and a crosstree
  const mx = (wh.x0 + wh.x1) / 2 - 0.8;
  tube(hs, [[mx, wh.top, 0], [mx - 0.25, wh.top + 6.5, 0]], 0.14, 10);
  lamp([mx - 0.12, wh.top + 5.2, 0], [1, 0, 0], MASTHEAD, 0.32);
  tube(hs, [[mx - 0.12, wh.top + 3.6, -1.6], [mx - 0.12, wh.top + 3.6, 1.6]], 0.06, 8);
  box(hs, [mx + 0.3, wh.top + 0.9, -1.9], [mx + 0.45, wh.top + 1.05, 1.9], 0.02);
  box(hs, [mx + 0.1, wh.top + 0.1, -0.25], [mx + 0.6, wh.top + 0.9, 0.25], 0.04);
  // roof rails: posts and a top rail round the wheelhouse roof
  {
    const r = 0.03, h = 0.95, inset = 0.15;
    const ring: Vec3[] = [
      [wh.x0 + inset, wh.top + h, -wh.half + inset], [wh.x1 - inset, wh.top + h, -wh.half + inset],
      [wh.x1 - inset, wh.top + h, wh.half - inset], [wh.x0 + inset, wh.top + h, wh.half - inset], [wh.x0 + inset, wh.top + h, -wh.half + inset],
    ];
    tube(hs, ring, r, 6, false);
    for (let k = 0; k < 4; k++) {
      const [a, c] = [ring[k]!, ring[k + 1]!];
      const len = Math.hypot(c[0] - a[0], c[2] - a[2]), m = Math.max(1, Math.round(len / 1.4));
      for (let q = 0; q < m; q++) {
        const u = q / m, p: Vec3 = [a[0] + (c[0] - a[0]) * u, wh.top, a[2] + (c[2] - a[2]) * u];
        tube(hs, [p, [p[0], wh.top + h, p[2]]], r, 6, false);
      }
    }
  }
  // the exhaust stack aft of the house, and two liferaft canisters on the lower tier's sides
  const lt = tiers[0]!;
  const stackX = lt.x0 - 1.4, stackBase = vessel.deckAt(stackX);
  tube(hs, [[stackX, stackBase - 0.2, 0], [stackX - 0.3, wh.top + 1.6, 0]], 0.55, 16);
  for (const side of [1, -1]) {
    const z = side * (lt.half - 0.55), y = lt.top + 0.45;
    tube(hs, [[lt.x0 + 0.9, y, z], [lt.x0 + 2.4, y, z]], 0.4, 14);
  }

  // Gear: the stern gantry (an A-frame over the ramp), the trawl winch drums, a gallows each side.
  const gr = new MeshBuilder();
  gr.material = PAINT;
  {
    const gx = x0 + 1.4, gd = vessel.deckAt(gx), w = hb(gx, gd) - 0.5, h = 7.2;
    for (const side of [1, -1]) tube(gr, [[gx, gd, side * w], [gx + 0.9, gd + h, side * (w - 0.5)]], 0.26, 12);
    tube(gr, [[gx + 0.9, gd + h, -(w - 0.5) - 0.3], [gx + 0.9, gd + h, w - 0.5 + 0.3]], 0.3, 12);
    // floods under the gantry's beam, onto the working deck
    for (const side of [1, -1]) {
      box(gr, [gx + 1.0, gd + h - 0.55, side * 2.6 - 0.15], [gx + 1.3, gd + h - 0.3, side * 2.6 + 0.15], 0.02);
      gr.material = FLOOD;
      lamps.push({ at: [gx + 1.36, gd + h - 0.42, side * 2.6], face: [0.6, -0.8, 0], kind: FLOOD });
      quadFacing(gr, [[gx + 1.31, gd + h - 0.52, side * 2.6 - 0.12], [gx + 1.31, gd + h - 0.52, side * 2.6 + 0.12], [gx + 1.31, gd + h - 0.33, side * 2.6 + 0.12], [gx + 1.31, gd + h - 0.33, side * 2.6 - 0.12]], [1, 0, 0], 0);
      gr.material = PAINT;
    }
    // its sheave blocks
    for (const side of [1, -1]) box(gr, [gx + 0.6, gd + h - 0.9, side * 1.6 - 0.2], [gx + 1.2, gd + h - 0.3, side * 1.6 + 0.2], 0.05);
    const wx = -7.5, wd = vessel.deckAt(wx);
    for (const side of [1, -1]) {
      tube(gr, [[wx, wd + 0.9, side * 0.4], [wx, wd + 0.9, side * 2.6]], 0.75, 18);
      box(gr, [wx - 0.9, wd, side * 2.6 - 0.15], [wx + 0.9, wd + 1.8, side * 2.6 + 0.15], 0.04);
      box(gr, [wx - 0.9, wd, side * 0.4 - 0.15], [wx + 0.9, wd + 1.8, side * 0.4 + 0.15], 0.04);
      // gallows over the side, aft
      const gx2 = -14, gd2 = vessel.deckAt(gx2), z2 = side * (hb(gx2, gd2) - 0.3);
      tube(gr, [[gx2 - 1, gd2, z2], [gx2 - 1, gd2 + 3.4, z2], [gx2 + 1, gd2 + 3.4, z2], [gx2 + 1, gd2, z2]], 0.13, 10, false);
    }
  }

  // Rigging: a forestay from the masthead to the stem, a backstay to the gantry's beam, shrouds to the
  // wheelhouse roof's corners; and the trawl warps, from the winch drums up to the gantry's blocks and
  // down over the stern into the sea. (Thicker than life: a wire a pixel wide at 150 m.)
  const mastTop: Vec3 = [mx - 0.25, wh.top + 6.5, 0];
  const big = L >= 30;
  if (big) {
    const stem: Vec3 = [x1 - 0.6, vessel.deckAt(x1 - 0.6) + 1.0, 0];
    const gx = x0 + 1.4, gd = vessel.deckAt(gx), gh = 7.2;
    tube(hs, [mastTop, stem], 0.05, 5, false);
    tube(hs, [[mx - 0.12, wh.top + 3.6, 0], [gx + 0.9, gd + gh + 0.2, 0]], 0.05, 5, false);
    for (const side of [1, -1]) {
      tube(hs, [[mx - 0.12, wh.top + 3.6, side * 1.55], [wh.x0 + 0.2, wh.top + 0.05, side * (wh.half - 0.1)]], 0.035, 5, false);
      tube(hs, [[mx - 0.12, wh.top + 3.6, side * 1.55], [wh.x1 - 0.2, wh.top + 0.05, side * (wh.half - 0.1)]], 0.035, 5, false);
      tube(hs, [mastTop, [mx - 0.12, wh.top + 3.6, side * 1.55]], 0.03, 5, false);
      // the warps: drum, block, over the stern and down
      const wx = -7.5, wd = vessel.deckAt(wx);
      tube(gr, [[wx, wd + 1.5, side * 1.5], [gx + 0.9, gd + gh - 0.9, side * 1.6], [gx - 3.0, wd - 4.5, side * 2.2]], 0.045, 5, false);
    }
  }
  // The working deck's clutter (fishing vessels): the net drum forward of the gantry wound with net, a
  // heap of net over the ramp, the trawl doors hung on the gallows, floats, fish boxes stacked by the house.
  let net: Mesh | undefined;
  if (big) {
    const nb = new MeshBuilder();
    nb.material = PAINT_FINE;
    const gx = x0 + 1.4;
    // the net drum: its flanges (gear paint) and the net on it, lumpy
    const dx = gx + 4.2, dd = vessel.deckAt(dx), dh = dd + 1.6;
    for (const side of [1, -1]) tube(gr, [[dx, dh, side * 2.2], [dx, dh, side * 2.35]], 1.25, 20);
    for (const side of [1, -1]) box(gr, [dx - 0.8, dd, side * 2.35], [dx + 0.8, dh, side * 2.5], 0.04);
    for (let k = 0; k < 7; k++) {
      const z = -2.0 + (4.0 * (k + 0.5)) / 7, bulge = 0.95 + 0.12 * Math.sin(k * 2.3);
      tube(nb, [[dx, dh, z - 0.3], [dx, dh, z + 0.3]], bulge, 16);
    }
    // a heap of net and floats on the ramp, spilling forward
    const heap = (cx: number, cz: number, rx: number, rz: number, hgt: number, seed: number) => {
      const base = vessel.deckAt(cx);
      for (let k = 0; k < 9; k++) {
        const a = seed + k * 1.7, px = cx + rx * 0.6 * Math.sin(a * 3.1), pz = cz + rz * 0.6 * Math.cos(a * 2.3);
        const r = 0.35 + 0.25 * Math.abs(Math.sin(a * 5.7));
        box(nb, [px - r * 1.6, base, pz - r], [px + r * 1.6, base + hgt * (0.5 + 0.5 * Math.abs(Math.cos(a))), pz + r], r * 0.9);
      }
    };
    heap(gx + 1.6, 0.6, 1.4, 1.6, 0.8, 1);
    heap(dx + 2.2, -1.4, 1.2, 1.0, 0.6, 7);
    // fish boxes stacked by the house's after end, port side
    const fx = tiers[0]!.x0 - 3.4, fd = vessel.deckAt(fx);
    for (let k = 0; k < 6; k++) {
      const col = k % 3, row = Math.floor(k / 3);
      box(nb, [fx + col * 0.82, fd + row * 0.42, -3.4], [fx + col * 0.82 + 0.78, fd + row * 0.42 + 0.4, -2.6], 0.05);
    }
    // the trawl doors: big steel boards hung on each gallows
    for (const side of [1, -1]) {
      const g2 = -14, d2 = vessel.deckAt(g2), z2 = side * (hb(g2, d2) + 0.25);
      box(gr, [g2 - 1.3, d2 - 0.6, z2 - 0.12], [g2 + 1.3, d2 + 2.6, z2 + 0.12], 0.08);
    }
    // floats: a string of round buoys along the gantry's legs
    for (let k = 0; k < 5; k++) for (const side of [1, -1]) {
      const y = vessel.deckAt(gx) + 1.2 + k * 0.7, z = side * (hb(gx, vessel.deckAt(gx)) - 0.9);
      tube(nb, [[gx + 0.45, y, z - 0.25], [gx + 0.45, y, z + 0.25]], 0.28, 10);
    }
    net = nb.build();
  }

  const meshes = { topsides: top.build(), bottom: bot.build(), deck: dk.build(), house: hs.build(), gear: gr.build(), ...(net ? { net } : {}) };
  for (const m of Object.values(meshes)) m.motion = new Float32Array((m.indices.length / 3) * 6);
  return { vessel, ...meshes, lamps };
}

/** Emit a quad (4 points) wound to face `out`. */
function quadFacing(b: MeshBuilder, p: Vec3[], out: Vec3, wear: number): void {
  const [a, c, d] = [p[0]!, p[1]!, p[3]!];
  const e1 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]], e2 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
  const n = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
  if (Math.hypot(n[0]!, n[1]!, n[2]!) < 1e-9) return;
  if (n[0]! * out[0] + n[1]! * out[1] + n[2]! * out[2] < 0) b.quad(p[0]!, p[3]!, p[2]!, p[1]!, wear);
  else b.quad(p[0]!, p[1]!, p[2]!, p[3]!, wear);
}

/** Set every triangle's motion to the rigid body's: world velocity v (of the point `cg` in the hull frame)
 * and spin w, with the hull frame's orientation q (x, y, z, w). Written in the hull frame. */
export function setRigidMotion(mesh: Mesh, cg: ArrayLike<number>, q: ArrayLike<number>, v: ArrayLike<number>, w: ArrayLike<number>): void {
  const M = mesh.motion;
  if (!M) return;
  const vo = rotateInv(q, v), wo = rotateInv(q, w);
  // v(p) = vo + wo x (p - cg) = (vo - wo x cg) + wo x p
  const a = [vo[0]! - (wo[1]! * cg[2]! - wo[2]! * cg[1]!), vo[1]! - (wo[2]! * cg[0]! - wo[0]! * cg[2]!), vo[2]! - (wo[0]! * cg[1]! - wo[1]! * cg[0]!)];
  for (let t = 0; t < M.length; t += 6) M.set([a[0]!, a[1]!, a[2]!, wo[0]!, wo[1]!, wo[2]!], t);
}

/** q^-1 v q: a world vector into the frame q turns to the world. */
export function rotateInv(q: ArrayLike<number>, v: ArrayLike<number>): number[] {
  const [qx, qy, qz, qw] = [-q[0]!, -q[1]!, -q[2]!, q[3]!];
  const [vx, vy, vz] = [v[0]!, v[1]!, v[2]!];
  const tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx);
  return [vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx)];
}
