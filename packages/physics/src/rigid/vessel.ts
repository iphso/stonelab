// A procedural vessel: an invented steel trawler (or any small ship of the same build) as one
// parametric hull that every consumer reads the same way.
//
//   - the hull's half-breadth b(x, y): the shape itself (stations, sections, sheer, stem rake, forefoot,
//     transom), a forecastle and a two-tier deckhouse as boxes on the deck;
//   - a signed distance (TS and WGSL, the same formula) for the liquid solver's moving solids
//     (liquid/bodies.ts) and for contacts;
//   - the hull's skin as triangles (outward wound), for the one-way float (liquid/floating.ts: pressure
//     integrated over it) and as the renderer's hull plating (render geometry/ship.ts adds the rest);
//   - mass properties for a loaded ship: displacement at the design draft, the centre of gravity on the
//     centre of buoyancy's vertical at a chosen metacentric height, and radii of gyration typical of the
//     type (roll 0.40 B, pitch 0.25 L, yaw 0.26 L).
//
// Hull frame: x along the ship (bow at +x, the transom at -length / 2), y up from the keel's baseline,
// z across (starboard +z). The rigid body's frame is the same axes moved to the centre of gravity
// (`cg`): body point = hull point - cg.
import type { Shape } from "./shapes";

export interface VesselSpec {
  /** Length overall (m), beam (m), moulded depth to the main deck at midships (m). */
  length: number;
  beam: number;
  depth: number;
  /** Design draft at midships (m): the ship is loaded to float here in still water. */
  draft: number;
  /** Deck rise (sheer) at the stem and at the transom (m): forward it springs up towards the stem (most of
   * it over the forward third), aft it rises gently. */
  sheerFwd: number;
  sheerAft: number;
  /** Bilge radius at midships (m): how high the bottom's turn runs up the side (a soft, superelliptic turn
   * off the flat of the keel). */
  bilge: number;
  /** Stem rake (m): how far aft the stem's foot is of its head (the stem curves between them). */
  rake: number;
  /** Height above the baseline (m) the stem's curve is laid out to (default: the deck at the stem). Above it
   * the stem stands straight, so the sheer can rise without moving the stem under water. */
  stemHead?: number;
  /** Forefoot and stern rise of the keel line (m). */
  forefoot: number;
  sternRise: number;
  /** Transom width as a share of the beam. */
  transom: number;
  /** Raised forecastle: from this share of the half length forward (0..1 of x / (L/2)), this high (m). */
  forecastle: { from: number; height: number };
  /** Deckhouse tiers: [x0, x1] along the ship (m, hull frame), width (m), height above the deck below it (m). */
  house: { x0: number; x1: number; width: number; height: number }[];
  /** The bulwark round the deck's edge and across the transom: height over the deck and thickness (m),
   * with freeing ports along its foot (length, height, spacing; m) to let green water off. Part of the
   * solid the water meets, so seas shipped over the bow stay on deck and run off through the ports. */
  bulwark?: { height: number; thickness: number; ports?: { length: number; height: number; spacing: number } };
  /** Metacentric height (m) the loading condition gives: sets the centre of gravity's height. */
  gm: number;
  /** Sea water density (kg/m^3). */
  waterDensity: number;
}

/** A 42 m stern trawler: a raised forecastle over the forward half with the wheelhouse on it, the working deck aft. */
export const TRAWLER: VesselSpec = {
  length: 42,
  beam: 9.6,
  depth: 5.0,
  draft: 3.7,
  sheerFwd: 2.6,
  sheerAft: 0.5,
  bilge: 2.4,
  rake: 5.0,
  // (the deck at the stem before the sheer went to 2.6: the stem under water stays where it was)
  stemHead: 9.3,
  forefoot: 2.4,
  sternRise: 1.4,
  transom: 0.78,
  forecastle: { from: 0.22, height: 2.3 },
  house: [
    { x0: 6.0, x1: 14.0, width: 7.6, height: 2.6 },
    { x0: 8.0, x1: 13.0, width: 6.8, height: 2.5 },
  ],
  // (0.3 m: thinner than about two cells and a 6 cells/m sim leaks through it)
  bulwark: { height: 1.05, thickness: 0.3, ports: { length: 1.2, height: 0.3, spacing: 3.6 } },
  gm: 0.85,
  waterDensity: 1025,
};

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

/** The hull's lines: everything is a function of the spec (and written out again in WGSL, vesselWgsl). */
export class Vessel {
  /** Mass (kg), centre of gravity (hull frame), principal moments (kg m^2: roll about x, yaw about y,
   * pitch about z), displaced volume at the design draft (m^3), its centre (hull frame), the
   * waterplane's transverse second moment (m^4). */
  readonly mass: number;
  readonly cg: [number, number, number];
  readonly inertia: [number, number, number];
  readonly displacement: number;
  readonly cb: [number, number, number];
  readonly waterplaneI: number;
  /** Bounds of the hull frame's solid (with the houses). */
  readonly lo: [number, number, number];
  readonly hi: [number, number, number];

  constructor(readonly spec: VesselSpec = TRAWLER) {
    const s = spec;
    this.lo = [-s.length / 2, 0, -s.beam / 2 - 0.5];
    this.hi = [s.length / 2 + 0.5, this.deckAt(s.length / 2) + 0.01 + Math.max(0, ...this.tiers().map((t) => t.top - s.depth)), s.beam / 2 + 0.5];
    // Displacement at the design draft by stations (Simpson-free: fine slices), sections by y.
    const nx = 600, ny = 300;
    const dx = (s.length + 0.5) / nx;
    let vol = 0, mx = 0, my = 0, it = 0;
    for (let i = 0; i < nx; i++) {
      const x = -s.length / 2 + (i + 0.5) * dx;
      const keel = this.keelAt(x);
      const top = s.draft;
      if (top <= keel) continue;
      const dy = (top - keel) / ny;
      let area = 0, ay = 0;
      for (let j = 0; j < ny; j++) {
        const y = keel + (j + 0.5) * dy;
        const w = 2 * this.halfBreadth(x, y);
        area += w * dy;
        ay += w * dy * y;
      }
      vol += area * dx;
      mx += area * dx * x;
      my += ay * dx;
      const bw = this.halfBreadth(x, top);
      it += ((2 / 3) * bw * bw * bw) * dx;
    }
    this.displacement = vol;
    this.cb = [mx / vol, my / vol, 0];
    this.waterplaneI = it;
    this.mass = vol * s.waterDensity;
    // KG = KB + BM - GM
    const kg = this.cb[1] + it / vol - s.gm;
    this.cg = [this.cb[0], kg, 0];
    const m = this.mass;
    this.inertia = [m * (0.4 * s.beam) ** 2, m * (0.26 * s.length) ** 2, m * (0.25 * s.length) ** 2];
  }

  /** Keel line (m above the baseline) at x: the forefoot sweeps up into the stem in a long curve (no corner
   * where they meet), the run aft rises to the transom. */
  keelAt(x: number): number {
    const s = this.spec, u = x / (s.length / 2);
    return s.forefoot * smoothstep(0.45, 1.0, u) ** 2 + s.sternRise * smoothstep(-0.55, -1.0, u) ** 2;
  }

  /** Main deck height at x (the sheer and the forecastle's step). */
  deckAt(x: number): number {
    const s = this.spec, u = x / (s.length / 2);
    return s.depth + s.sheerFwd * Math.max(u, 0) ** 2.5 + s.sheerAft * Math.max(-u, 0) ** 2 + s.forecastle.height * smoothstep(s.forecastle.from - 0.025, s.forecastle.from + 0.025, u);
  }

  /** Half-breadth (m) at (x, y): the plan's taper times the section's shape; 0 outside the hull's lines. */
  halfBreadth(x: number, y: number): number {
    const s = this.spec;
    // The stem curves: raked all the way up to the deck at the stem head, and lower down sweeping aft into
    // the forefoot (shallow at its foot, so the keel runs into it without a corner).
    const keel = this.keelAt(x);
    const h = Math.min(Math.max((y - keel) / Math.max(s.depth - keel, 0.5), 0), 1);
    const stemTop = s.stemHead ?? this.deckAt(s.length / 2);
    const hs = Math.min(Math.max(y / stemTop, 0), 1);
    const u = (x + s.rake * (0.3 * (1 - hs) + 0.7 * (1 - hs) ** 2.6)) / (s.length / 2);
    if (u >= 1 || x < -s.length / 2) return 0;
    // Plan: full amidships, a fine entry forward, easing to the transom's width aft.
    const fwd = u > 0.1 ? 1 - ((u - 0.1) / 0.9) ** 2.1 : 1;
    const aft = u < -0.35 ? 1 - (1 - s.transom) * ((-0.35 - u) / 0.65) ** 1.8 : 1;
    const plan = Math.max(fwd, 0) * aft;
    // Section amidships: the flat of the keel, then a soft turn of bilge (a superellipse, `bilge` metres high,
    // reaching right across) up into the vertical side: no chine anywhere.
    const half = s.beam / 2;
    const ry = s.bilge / Math.max(s.depth - keel, 0.5);
    const yy = Math.min(h / ry, 1);
    const flat = 0.22;
    const roundSec = flat + (1 - flat) * Math.pow(Math.max(1 - (1 - yy) ** 2.3, 0), 1 / 2.3);
    // Forward: a fine V low down, flaring out (concave) as it rises to the deck's edge, over the whole
    // height to the deck (the forecastle too)
    const hd = Math.min(Math.max((y - keel) / Math.max(this.deckAt(x) - keel, 0.5), 0), 1);
    const vSec = Math.min(0.04 + 0.96 * (0.2 * hd + 0.8 * hd ** 2.3), 1);
    const v = smoothstep(0.15, 0.85, u);
    const sec = roundSec * (1 - v) + vSec * v;
    if (y < keel) return 0;
    return half * plan * sec;
  }

  /** The house tiers as boxes (hull frame), each standing on the deck (or the tier) below it. */
  tiers(): { x0: number; x1: number; half: number; bottom: number; top: number }[] {
    const out: { x0: number; x1: number; half: number; bottom: number; top: number }[] = [];
    let base = 0;
    for (const t of this.spec.house) {
      const bottom = base === 0 ? Math.min(this.deckAt(t.x0), this.deckAt(t.x1)) - 0.3 : base;
      const top = (base === 0 ? Math.max(this.deckAt(t.x0), this.deckAt(t.x1)) : base) + t.height;
      out.push({ x0: t.x0, x1: t.x1, half: t.width / 2, bottom, top });
      base = top;
    }
    return out;
  }

  /** Signed distance (a bound: exact in sign, close near the surface) at hull-frame point (x, y, z). */
  sdfHull(x: number, y: number, z: number): number {
    const e = 0.05;
    const b = this.halfBreadth(x, y);
    const bx = (this.halfBreadth(x + e, y) - this.halfBreadth(x - e, y)) / (2 * e);
    const by = (this.halfBreadth(x, y + e) - this.halfBreadth(x, y - e)) / (2 * e);
    const side = (Math.abs(z) - b) / Math.min(Math.sqrt(1 + bx * bx + by * by), 4);
    const k = this.keelAt(x), kx = (this.keelAt(x + e) - this.keelAt(x - e)) / (2 * e);
    const bottom = (k - y) / Math.sqrt(1 + kx * kx);
    const dk = this.deckAt(x), dkx = (this.deckAt(x + e) - this.deckAt(x - e)) / (2 * e);
    const deck = (y - dk) / Math.sqrt(1 + dkx * dkx);
    const stern = -this.spec.length / 2 - x;
    let d = Math.max(side, bottom, deck, stern);
    d = Math.min(d, this.sdfBulwark(x, y, z));
    for (const t of this.tiers()) {
      const q = [Math.abs(x - (t.x0 + t.x1) / 2) - (t.x1 - t.x0) / 2, Math.abs(y - (t.bottom + t.top) / 2) - (t.top - t.bottom) / 2, Math.abs(z) - t.half];
      const out = Math.hypot(Math.max(q[0]!, 0), Math.max(q[1]!, 0), Math.max(q[2]!, 0)) + Math.min(Math.max(q[0]!, q[1]!, q[2]!), 0);
      d = Math.min(d, out);
    }
    return d;
  }

  /** The bulwark's signed distance (a bound) at hull-frame (x, y, z): +inf without one. */
  sdfBulwark(x: number, y: number, z: number): number {
    const bw = this.spec.bulwark;
    if (!bw) return Infinity;
    const x0 = -this.spec.length / 2;
    const dk = this.deckAt(x);
    const hb = this.halfBreadth(x, dk - 0.02);
    // the side walls (ending where the bow narrows to nothing) and the one across the transom
    const sideWall = Math.max(Math.abs(z) - hb, hb - bw.thickness - Math.abs(z), dk - y, y - dk - bw.height, x0 - x, 0.3 - hb);
    const sternWall = Math.max(x0 - x, x - x0 - bw.thickness, dk - y, y - dk - bw.height, Math.abs(z) - hb);
    let d = Math.min(sideWall, sternWall);
    const pt = bw.ports;
    if (pt) {
      // ports: gaps at the wall's foot, every `spacing` from the stern (the side walls only)
      const u = x - x0 - pt.spacing / 2;
      const m = u - pt.spacing * Math.round(u / pt.spacing);
      const port = Math.max(Math.abs(m) - pt.length / 2, y - dk - pt.height, x0 + pt.spacing / 2 - pt.length - x);
      d = Math.min(Math.max(sideWall, -port), sternWall);
    }
    return d;
  }

  /** Signed distance at body-frame point (centre of gravity at the origin). */
  sdf(x: number, y: number, z: number): number {
    return this.sdfHull(x + this.cg[0], y + this.cg[1], z + this.cg[2]);
  }

  /**
   * The hull's skin as triangles in the hull frame, wound outward: both sides (stations x levels), the
   * flat of the bottom, the transom and the main deck (the houses are not part of it: they are dry in
   * all but green water, and the renderer models them itself). `stations` along the ship, `levels`
   * from keel to deck.
   */
  skin(stations = 120, levels = 24): { positions: Float32Array; indices: Uint32Array } {
    const s = this.spec;
    const P: number[] = [];
    const I: number[] = [];
    const x0 = -s.length / 2, x1 = s.length / 2;
    const xs = Array.from({ length: stations + 1 }, (_, i) => x0 + ((x1 - x0) * i) / stations);
    const grid: number[][] = []; // per station, per level: vertex index of the starboard side point
    const vert = (x: number, y: number, z: number) => (P.push(x, y, z), P.length / 3 - 1);
    for (const x of xs) {
      const keel = this.keelAt(x), deck = this.deckAt(x);
      const row: number[] = [];
      for (let j = 0; j <= levels; j++) {
        // levels packed towards the keel (the bilge turns there)
        const t = j / levels;
        const y = keel + (deck - keel) * (1 - Math.cos((t * Math.PI) / 2)) ** 0.85;
        row.push(vert(x, y, this.halfBreadth(x, y)));
      }
      grid.push(row);
    }
    const n = P.length / 3;
    // port side: the mirror image
    for (let i = 0; i < n; i++) P.push(P[3 * i]!, P[3 * i + 1]!, -P[3 * i + 2]!);
    // (the calls below list each triangle clockwise seen from outside; pushed reversed)
    const tri = (a: number, b: number, c: number) => I.push(a, c, b);
    for (let i = 0; i < stations; i++)
      for (let j = 0; j < levels; j++) {
        const a = grid[i]![j]!, b = grid[i + 1]![j]!, c = grid[i + 1]![j + 1]!, d = grid[i]![j + 1]!;
        // starboard (+z) faces out along +z: x forward, y up -> (a, d, c), (a, c, b)
        tri(a, c, b); tri(a, d, c);
        tri(a + n, b + n, c + n); tri(a + n, c + n, d + n);
      }
    // bottom: starboard keel edge to port keel edge, facing down
    for (let i = 0; i < stations; i++) {
      const a = grid[i]![0]!, b = grid[i + 1]![0]!;
      tri(a, b, b + n); tri(a, b + n, a + n);
    }
    // deck: starboard deck edge to port, facing up
    for (let i = 0; i < stations; i++) {
      const a = grid[i]![levels]!, b = grid[i + 1]![levels]!;
      tri(a, a + n, b + n); tri(a, b + n, b);
    }
    // transom (x = x0, facing -x): starboard column to port column
    for (let j = 0; j < levels; j++) {
      const a = grid[0]![j]!, b = grid[0]![j + 1]!;
      tri(a, b + n, b); tri(a, a + n, b + n);
    }
    // Drop the triangles the stem folds to nothing.
    const keep: number[] = [];
    for (let t = 0; t < I.length; t += 3) {
      const [a, b, c] = [I[t]!, I[t + 1]!, I[t + 2]!];
      const e1 = [P[3 * b]! - P[3 * a]!, P[3 * b + 1]! - P[3 * a + 1]!, P[3 * b + 2]! - P[3 * a + 2]!];
      const e2 = [P[3 * c]! - P[3 * a]!, P[3 * c + 1]! - P[3 * a + 1]!, P[3 * c + 2]! - P[3 * a + 2]!];
      const cx = e1[1]! * e2[2]! - e1[2]! * e2[1]!, cy = e1[2]! * e2[0]! - e1[0]! * e2[2]!, cz = e1[0]! * e2[1]! - e1[1]! * e2[0]!;
      if (Math.hypot(cx, cy, cz) > 1e-6) keep.push(a, b, c);
    }
    return { positions: new Float32Array(P), indices: new Uint32Array(keep) };
  }

  /**
   * The vessel as a rigid shape (rigid/shapes.ts) in its body frame: mass properties of the loaded ship
   * (Shape's volume and inertia are per unit density: add it with `density: this.density`), the sdf and
   * surface samples from the skin.
   */
  shape(): Shape {
    const { positions } = this.skin(40, 8);
    const samples: number[] = [];
    for (let i = 0; i < positions.length; i += 3) samples.push(positions[i]! - this.cg[0], positions[i + 1]! - this.cg[1], positions[i + 2]! - this.cg[2], 0);
    let radius = 0;
    for (let i = 0; i < samples.length; i += 4) radius = Math.max(radius, Math.hypot(samples[i]!, samples[i + 1]!, samples[i + 2]!));
    for (const t of this.tiers())
      for (const x of [t.x0, t.x1]) for (const z of [-t.half, t.half]) radius = Math.max(radius, Math.hypot(x - this.cg[0], t.top - this.cg[1], z));
    const vol = this.displacement;
    const rho = this.spec.waterDensity;
    const e = 0.02;
    return {
      kind: "field",
      radius,
      samples: new Float64Array(samples),
      volume: vol,
      inertia: [this.inertia[0] / rho, this.inertia[1] / rho, this.inertia[2] / rho],
      feature: this.spec.beam,
      sdf: (x, y, z, g) => {
        const d = this.sdf(x, y, z);
        let gx = this.sdf(x + e, y, z) - this.sdf(x - e, y, z);
        let gy = this.sdf(x, y + e, z) - this.sdf(x, y - e, z);
        let gz = this.sdf(x, y, z + e) - this.sdf(x, y, z - e);
        const l = Math.hypot(gx, gy, gz) || 1;
        gx /= l; gy /= l; gz /= l;
        g[0] = gx; g[1] = gy; g[2] = gz;
        return d;
      },
    };
  }

  /** Density to add the shape() at (kg/m^3): its mass over its volume. */
  get density(): number {
    return this.spec.waterDensity;
  }

  /** The WGSL statements folding sdfBulwark into \`d\` (at hull-frame \`p\`), as the TS. */
  private bulwarkWgsl(name: string): string {
    const bw = this.spec.bulwark;
    if (!bw) return "";
    const f = (v: number) => {
      const t = `${+v.toPrecision(9)}`;
      return /[.e]/.test(t) ? t : `${t}.0`;
    };
    const x0 = -this.spec.length / 2;
    const pt = bw.ports;
    return `  {
    let bdk = ${name}Deck(p.x);
    let bhb = ${name}Half(p.x, bdk - 0.02);
    let az = abs(p.z);
    let sideWall = max(max(max(az - bhb, bhb - ${f(bw.thickness)} - az), max(bdk - p.y, p.y - bdk - ${f(bw.height)})), max(${f(x0)} - p.x, 0.3 - bhb));
    let sternWall = max(max(${f(x0)} - p.x, p.x - ${f(x0 + bw.thickness)}), max(max(bdk - p.y, p.y - bdk - ${f(bw.height)}), az - bhb));
${pt ? `    let u = p.x - ${f(x0 + pt.spacing / 2)};
    let m = u - ${f(pt.spacing)} * round(u / ${f(pt.spacing)});
    let port = max(max(abs(m) - ${f(pt.length / 2)}, p.y - bdk - ${f(pt.height)}), ${f(x0 + pt.spacing / 2 - pt.length)} - p.x);
    d = min(d, min(max(sideWall, -port), sternWall));` : `    d = min(d, min(sideWall, sternWall));`}
  }`;
  }

  /** WGSL \`fn <name>(p: vec3f) -> f32\`: sdfHull in the body frame (p relative to the centre of gravity),
   * the same formula as the TS. */
  wgsl(name: string): string {
    const s = this.spec;
    const f = (v: number) => {
      const t = `${+v.toPrecision(9)}`;
      return /[.e]/.test(t) ? t : `${t}.0`;
    };
    const tiers = this.tiers();
    return /* wgsl */ `
fn ${name}Smooth(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn ${name}Keel(x: f32) -> f32 {
  let u = x / ${f(s.length / 2)};
  return ${f(s.forefoot)} * pow(${name}Smooth(0.45, 1.0, u), 2.0) + ${f(s.sternRise)} * pow(${name}Smooth(-0.55, -1.0, u), 2.0);
}
fn ${name}Deck(x: f32) -> f32 {
  let u = x / ${f(s.length / 2)};
  return ${f(s.depth)} + ${f(s.sheerFwd)} * pow(max(u, 0.0), 2.5) + ${f(s.sheerAft)} * pow(max(-u, 0.0), 2.0) + ${f(s.forecastle.height)} * ${name}Smooth(${f(s.forecastle.from - 0.025)}, ${f(s.forecastle.from + 0.025)}, u);
}
fn ${name}Half(x: f32, y: f32) -> f32 {
  let keel = ${name}Keel(x);
  let span = max(${f(s.depth)} - keel, 0.5);
  let h = clamp((y - keel) / span, 0.0, 1.0);
  let hs = clamp(y / ${f(s.stemHead ?? this.deckAt(s.length / 2))}, 0.0, 1.0);
  let u = (x + ${f(s.rake)} * (0.3 * (1.0 - hs) + 0.7 * pow(1.0 - hs, 2.6))) / ${f(s.length / 2)};
  if (u >= 1.0 || x < ${f(-s.length / 2)} || y < keel) { return 0.0; }
  var fwd = 1.0;
  if (u > 0.1) { fwd = 1.0 - pow((u - 0.1) / 0.9, 2.1); }
  var aft = 1.0;
  if (u < -0.35) { aft = 1.0 - ${f(1 - s.transom)} * pow((-0.35 - u) / 0.65, 1.8); }
  let plan = max(fwd, 0.0) * aft;
  let ry = ${f(s.bilge)} / span;
  let yy = min(h / ry, 1.0);
  let roundSec = 0.22 + 0.78 * pow(max(1.0 - pow(1.0 - yy, 2.3), 0.0), 1.0 / 2.3);
  let hd = clamp((y - keel) / max(${name}Deck(x) - keel, 0.5), 0.0, 1.0);
  let vSec = min(0.04 + 0.96 * (0.2 * hd + 0.8 * pow(hd, 2.3)), 1.0);
  let v = ${name}Smooth(0.15, 0.85, u);
  let sec = roundSec * (1.0 - v) + vSec * v;
  return ${f(s.beam / 2)} * plan * sec;
}
fn ${name}(pb: vec3f) -> f32 {
  let p = pb + vec3f(${f(this.cg[0])}, ${f(this.cg[1])}, ${f(this.cg[2])});
  let e = 0.05;
  let b = ${name}Half(p.x, p.y);
  let bx = (${name}Half(p.x + e, p.y) - ${name}Half(p.x - e, p.y)) / (2.0 * e);
  let by = (${name}Half(p.x, p.y + e) - ${name}Half(p.x, p.y - e)) / (2.0 * e);
  let side = (abs(p.z) - b) / min(sqrt(1.0 + bx * bx + by * by), 4.0);
  let k = ${name}Keel(p.x);
  let kx = (${name}Keel(p.x + e) - ${name}Keel(p.x - e)) / (2.0 * e);
  let bottom = (k - p.y) / sqrt(1.0 + kx * kx);
  let dk = ${name}Deck(p.x);
  let dkx = (${name}Deck(p.x + e) - ${name}Deck(p.x - e)) / (2.0 * e);
  let deck = (p.y - dk) / sqrt(1.0 + dkx * dkx);
  let stern = ${f(-s.length / 2)} - p.x;
  var d = max(max(side, bottom), max(deck, stern));
${this.bulwarkWgsl(name)}
${tiers
  .map((t) => `  { let q = abs(p - vec3f(${f((t.x0 + t.x1) / 2)}, ${f((t.bottom + t.top) / 2)}, 0.0)) - vec3f(${f((t.x1 - t.x0) / 2)}, ${f((t.top - t.bottom) / 2)}, ${f(t.half)});
    d = min(d, length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0)); }`)
  .join("\n")}
  return d;
}`;
  }
}
