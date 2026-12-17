// Axisymmetric immersion-blanket geometry, the same construction as the OpenMC
// blanket model so the transport can be checked against OpenMC on identical
// geometry:
//   plasma (void) inside a Miller-D first-wall polygon (96 vertices);
//   VV layers are successive offsets of that polygon (fw, vv_in, channel, be, vv_out);
//   a squared FLiBe tank box around the VV, then tank wall, TiH2 shield, coil pack.
//
// Region lookup is point-based (the transport uses delta tracking, so it never
// needs distances to surfaces): VV layers come from a signed distance to the
// first-wall polygon sampled on an (R, Z) grid and bilinearly interpolated, the
// boxes from plain bounds. OpenMC offsets the polygon edge-wise (mitred); at
// 3.75 deg per vertex the mitre differs from a true distance offset by
// d * (1/cos(1.875 deg) - 1) < 6e-4 d, i.e. well under 0.01 mm here.

export interface BlanketParams {
  R0: number; a: number; kappa: number; delta: number;
  fw_cm: number; vv_in_cm: number; channel_cm: number; be_cm: number; vv_out_cm: number;
  blanket_in_cm: number; blanket_out_cm: number; blanket_vert_cm: number;
  tank_cm: number;
  shield_in_cm: number; shield_out_cm: number; shield_vert_cm: number;
  coil_cm: number;
}

/** The default build: our example tokamak (plasma/presets.ts exampleTokamak: R0 4.5 m, a 1.2 m,
 * kappa 1.6, delta 0.4) with an illustrative radial build. Not a design point of any machine. */
export const EXAMPLE_BLANKET: BlanketParams = {
  R0: 450, a: 120, kappa: 1.6, delta: 0.4,
  fw_cm: 1, vv_in_cm: 1.5, channel_cm: 2, be_cm: 1, vv_out_cm: 3,
  blanket_in_cm: 40, blanket_out_cm: 100, blanket_vert_cm: 80,
  tank_cm: 3,
  shield_in_cm: 45, shield_out_cm: 30, shield_vert_cm: 30,
  coil_cm: 60,
};

/** Region ids. Order of the VV layers matches the radial build. */
// "bore" is the void inside the coil annulus (R < coil.rmin): a neutron crossing
// it re-enters the machine on the far side, so it is not an escape.
export const REGIONS = ["plasma", "fw", "vv_in", "channel", "be", "vv_out", "blanket", "tank", "shield", "coil", "bore"] as const;
export type RegionName = (typeof REGIONS)[number];
export const OUTSIDE = -1;
export const PLASMA = 0;
/** The TF peak-fluence tally: the inboard leg's plasma-facing 5 cm, |Z| < 1 m. */
export const TF_FACE_CM = 5;
export const TF_HALF_H_CM = 100;
export const BORE = 10;

interface Box { rmin: number; rmax: number; zmin: number; zmax: number }

export function millerPolygon(R0: number, a: number, kappa: number, delta: number, n: number): Float64Array {
  const pts = new Float64Array(2 * n);
  const sd = Math.asin(delta);
  for (let i = 0; i < n; i++) {
    const t = (2 * Math.PI * i) / n;
    pts[2 * i] = R0 + a * Math.cos(t + sd * Math.sin(t));
    pts[2 * i + 1] = kappa * a * Math.sin(t);
  }
  return pts;
}

export class BlanketGeometry {
  readonly p: BlanketParams;
  readonly poly: Float64Array;
  /** Cumulative outer offsets of the VV layers (cm from the first-wall surface). */
  readonly layerEdges: number[];
  readonly blanket: Box;
  readonly tank: Box;
  readonly shield: Box;
  readonly coil: Box;
  // signed-distance grid
  readonly h: number;
  readonly r0: number;
  readonly z0: number;
  readonly nr: number;
  readonly nz: number;
  readonly sdf: Float32Array;

  constructor(params: Partial<BlanketParams> = {}, gridCm = 1.0) {
    const p = { ...EXAMPLE_BLANKET, ...params };
    this.p = p;
    this.poly = millerPolygon(p.R0, p.a, p.kappa, p.delta, 96);
    const th = [p.fw_cm, p.vv_in_cm, p.channel_cm, p.be_cm, p.vv_out_cm];
    this.layerEdges = [];
    let acc = 0;
    for (const t of th) { acc += t; this.layerEdges.push(acc); }
    const vvTh = acc;
    // tank extents from a 720-point Miller sample, exactly as the OpenMC model builds them
    const fine = millerPolygon(p.R0, p.a, p.kappa, p.delta, 720);
    let rmin = Infinity, rmax = -Infinity, zmax = -Infinity;
    for (let i = 0; i < 720; i++) {
      rmin = Math.min(rmin, fine[2 * i]); rmax = Math.max(rmax, fine[2 * i]); zmax = Math.max(zmax, fine[2 * i + 1]);
    }
    const bRmin = rmin - vvTh - p.blanket_in_cm, bRmax = rmax + vvTh + p.blanket_out_cm;
    const bZ = zmax + vvTh + p.blanket_vert_cm;
    this.blanket = { rmin: bRmin, rmax: bRmax, zmin: -bZ, zmax: bZ };
    const tk = p.tank_cm;
    this.tank = { rmin: bRmin - tk, rmax: bRmax + tk, zmin: -bZ - tk, zmax: bZ + tk };
    this.shield = {
      rmin: this.tank.rmin - p.shield_in_cm, rmax: this.tank.rmax + p.shield_out_cm,
      zmin: this.tank.zmin - p.shield_vert_cm, zmax: this.tank.zmax + p.shield_vert_cm,
    };
    this.coil = {
      rmin: Math.max(1, this.shield.rmin - p.coil_cm), rmax: this.shield.rmax + p.coil_cm,
      zmin: this.shield.zmin - p.coil_cm, zmax: this.shield.zmax + p.coil_cm,
    };
    // SDF grid covers the blanket box (the VV lives inside it)
    this.h = gridCm;
    this.r0 = bRmin - 2 * gridCm;
    this.z0 = -bZ - 2 * gridCm;
    this.nr = Math.ceil((bRmax - bRmin) / gridCm) + 5;
    this.nz = Math.ceil((2 * bZ) / gridCm) + 5;
    this.sdf = new Float32Array(this.nr * this.nz);
    for (let j = 0; j < this.nz; j++) {
      const z = this.z0 + j * gridCm;
      for (let i = 0; i < this.nr; i++) {
        this.sdf[j * this.nr + i] = signedDistance(this.poly, this.r0 + i * gridCm, z);
      }
    }
  }

  /** Signed distance to the first-wall polygon (negative inside the plasma). */
  distance(R: number, Z: number): number {
    const fx = (R - this.r0) / this.h, fz = (Z - this.z0) / this.h;
    const i = Math.floor(fx), j = Math.floor(fz);
    if (i < 0 || j < 0 || i >= this.nr - 1 || j >= this.nz - 1) return signedDistance(this.poly, R, Z);
    const tx = fx - i, tz = fz - j, n = this.nr, s = this.sdf;
    const a = s[j * n + i] + (s[j * n + i + 1] - s[j * n + i]) * tx;
    const b = s[(j + 1) * n + i] + (s[(j + 1) * n + i + 1] - s[(j + 1) * n + i]) * tx;
    return a + (b - a) * tz;
  }

  /** Region id (index into REGIONS) at (R, Z), or OUTSIDE once a neutron has left the
   * coil pack's bounding cylinder for good (R(t) along a line is convex, so leaving
   * through R > rmax or a z face is final). */
  region(R: number, Z: number): number {
    const c = this.coil;
    if (R >= c.rmax || Z < c.zmin || Z >= c.zmax) return OUTSIDE;
    if (R < c.rmin) return BORE;
    if (!inBox(this.shield, R, Z)) return 9;
    if (!inBox(this.tank, R, Z)) return 8;
    if (!inBox(this.blanket, R, Z)) return 7;
    const d = this.distance(R, Z);
    if (d < 0) return PLASMA;
    const e = this.layerEdges;
    for (let k = 0; k < e.length; k++) if (d < e[k]) return 1 + k;
    return 6;
  }

  /** A lower bound on the distance from (R, Z) to the boundary of region `reg` (the region
   * there), in 3-D: every boundary is a surface of revolution, so the meridional distance is
   * the 3-D one; the VV layers come from the 1-Lipschitz first-wall distance (|d - edge|), the
   * boxes from their faces. Shrunk by SAFE_SHRINK and SAFE_MARGIN against the bilinear SDF's
   * slope. The photon transport flies inside this sphere on the region's own cross section
   * (gpu.ts safeDist is the same function). */
  safeDistance(R: number, Z: number, reg: number): number {
    let r: number;
    if (reg === BORE) r = Math.min(this.coil.rmin - R, Z - this.coil.zmin, this.coil.zmax - Z);
    else if (reg === 9) r = Math.min(boxIn(this.coil, R, Z), boxOut(this.shield, R, Z));
    else if (reg === 8) r = Math.min(boxIn(this.shield, R, Z), boxOut(this.tank, R, Z));
    else if (reg === 7) r = Math.min(boxIn(this.tank, R, Z), boxOut(this.blanket, R, Z));
    else r = Math.min(boxIn(this.blanket, R, Z), layerGap(this.distance(R, Z), reg, this.layerEdges));
    return Math.max(0, r * SAFE_SHRINK - SAFE_MARGIN);
  }
}

/** Safe-distance shrink (bilinear SDF slopes reach a few % above 1 on the D's tight ends) and
 * margin, cm. */
export const SAFE_SHRINK = 0.95, SAFE_MARGIN = 0.01;

/** Distance from a first-wall offset d to the edges of layer `reg` (0 = plasma, 1.. = layers
 * bounded by edges[reg - 2], edges[reg - 1], the last one open outward). */
export function layerGap(d: number, reg: number, edges: readonly number[]): number {
  if (reg === 0) return -d;
  const lo = reg === 1 ? 0 : edges[reg - 2]!;
  return reg - 1 < edges.length ? Math.min(d - lo, edges[reg - 1]! - d) : d - lo;
}

function boxIn(b: Box, R: number, Z: number): number {
  return Math.min(R - b.rmin, b.rmax - R, Z - b.zmin, b.zmax - Z);
}

function boxOut(b: Box, R: number, Z: number): number {
  const dx = Math.max(b.rmin - R, R - b.rmax, 0), dz = Math.max(b.zmin - Z, Z - b.zmax, 0);
  return Math.hypot(dx, dz);
}

function inBox(b: Box, R: number, Z: number): boolean {
  return R >= b.rmin && R < b.rmax && Z >= b.zmin && Z < b.zmax;
}

export function signedDistance(poly: Float64Array, R: number, Z: number): number {
  const n = poly.length / 2;
  let best = Infinity;
  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const ax = poly[2 * j], az = poly[2 * j + 1], bx = poly[2 * i], bz = poly[2 * i + 1];
    const ex = bx - ax, ez = bz - az;
    const t = Math.max(0, Math.min(1, ((R - ax) * ex + (Z - az) * ez) / (ex * ex + ez * ez)));
    const dx = R - (ax + t * ex), dz = Z - (az + t * ez);
    best = Math.min(best, dx * dx + dz * dz);
    if ((az > Z) !== (bz > Z) && R < ax + ((Z - az) * ex) / ez) inside = !inside;
  }
  const d = Math.sqrt(best);
  return inside ? -d : d;
}

/** A source of DT-generator neutrons at a point on the raster's axis: angle bins
 * (cosine to a reference axis, uniform within the bin) x group spectra. */
export interface PointSource {
  /** Position on the axis, cm (raster coordinates). */
  z: number;
  /** Reference axis for the polar angle (unit). */
  axis: [number, number, number];
  bins: { muLo: number; muHi: number; strength: number; groupP: number[] }[];
}

/** An axisymmetric geometry given as an (R, Z) raster of region ids about the z axis
 * (the LIBRA crucible stacks): exact for anything built from z-planes and
 * z-cylinders, to within the raster pitch at boundaries. 255 = outside (escape). */
export class RasterGeometry {
  constructor(
    readonly h: number, readonly nr: number, readonly nz: number, readonly z0: number,
    readonly ids: Uint8Array, readonly regionNames: string[], readonly source: PointSource,
  ) {
    if (regionNames.length > 11) throw new Error("RasterGeometry: at most 11 regions");
  }

  region(R: number, Z: number): number {
    const i = Math.floor(R / this.h), fz = (Z - this.z0) / this.h;
    if (fz < 0) return OUTSIDE;
    const j = Math.floor(fz);
    if (i >= this.nr || j >= this.nz) return OUTSIDE;
    const v = this.ids[j * this.nr + i]!;
    return v === 255 ? OUTSIDE : v;
  }
}

/** RasterGeometry for a LIBRA neutpack: its manifest's `libra` block + the raster bytes. */
export function libraGeometry(meta: {
  raster: { h: number; nr: number; nz: number; z0: number }; materials: string[];
  source: { position_rz: [number, number]; axis: [number, number, number]; bins: { mu_lo: number; mu_hi: number; strength: number; group_p: number[] }[] };
}, ids: Uint8Array): RasterGeometry {
  const r = meta.raster;
  return new RasterGeometry(r.h, r.nr, r.nz, r.z0, ids, meta.materials, {
    z: meta.source.position_rz[1], axis: meta.source.axis,
    bins: meta.source.bins.map((b) => ({ muLo: b.mu_lo, muHi: b.mu_hi, strength: b.strength, groupP: b.group_p })),
  });
}
