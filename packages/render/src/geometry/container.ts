// An ISO dry freight container, modelled part by part: corner castings with their apertures (dual
// contoured from a distance field), pressed corner posts, top and bottom side rails, trapezoidal
// corrugated side, end and roof panels, cross members and forklift pockets underneath, and the door
// end: header, sill, two leaves with ribbed panels, four locking bars with cams, keepers, guides,
// handles and retainers, hinges, gaskets and a data plate.
//
// Frame: x along the length (doors at +x), y up, z across; origin at the centre of the footprint on
// the ground. Outer sizes follow ISO 668 (20 ft: 6.058 x 2.438 x 2.591 m; 40 ft 12.192 m; high cube
// 2.896 m). Section sizes are typical of current builds, not one maker's drawings.
//
// `seed` varies the dents and panel bowing, so a yard of containers is not one container repeated.
import { contour } from "./contour.js";
import { MeshBuilder, type Mesh, type Vec3 } from "./mesh.js";
import { box, corrugation, corrugationAt, corrugationCreases, cylinder, prism, sheet, thicken, tube, type Vec2 } from "./primitives.js";
import { decal, iso6346CheckDigit, strokeText, type DecalSurface } from "./text.js";
import { noise3, rng } from "./noise.js";

/** Material ids the container writes (the path tracer's container material reads these). */
export const CONTAINER_MATERIALS = ["paint", "frame", "casting", "hardware", "rubber", "underside", "plate", "marking"] as const;
export const M_PAINT = 0, M_FRAME = 1, M_CASTING = 2, M_HARDWARE = 3, M_RUBBER = 4, M_UNDER = 5, M_PLATE = 6, M_MARK = 7;

export interface ContainerOptions {
  /** 20 or 40 (ft). */
  length?: 20 | 40;
  highCube?: boolean;
  seed?: number;
  /** Dent and bow amplitude scale (0 = factory fresh). */
  damage?: number;
  /** Casting mesh resolution (m). */
  castingStep?: number;
  /** Painted markings: owner code + category (4 letters, ISO 6346), or false for none. The serial
   * comes from the seed; the check digit is computed. */
  owner?: string | false;
}

/** Lay lines of text on a surface: each line at (u, v) of its left end and baseline, cap height h. */
function paintLines(b: MeshBuilder, lines: { text: string; u: number; v: number; h: number }[], surf: DecalSurface, creasesU: number[], creasesV: number[]): void {
  b.part(M_MARK, () => {
    for (const l of lines) {
      const { polys } = strokeText(l.text, l.h);
      decal(b, polys.map((p) => p.map(([u, v]) => [u + l.u, v + l.v] as Vec2)), surf, Math.max(0.02, l.h * 0.25), creasesU, creasesV);
    }
  });
}

/** Point the builder's frame so local x, y, z land on U, V, W at origin o, run f, restore. */
export function framed(b: MeshBuilder, o: Vec3, U: Vec3, V: Vec3, W: Vec3, f: () => void): void {
  b.push();
  b.transform([U[0], V[0], W[0], o[0], U[1], V[1], W[1], o[1], U[2], V[2], W[2], o[2]]);
  f();
  b.pop();
}

/** A chamfered rectangle outline centred on (cx, cy). */
function crect(cx: number, cy: number, w: number, h: number, c: number): Vec2[] {
  const x0 = cx - w / 2, x1 = cx + w / 2, y0 = cy - h / 2, y1 = cy + h / 2;
  return [[x0 + c, y0], [x1 - c, y0], [x1, y0 + c], [x1, y1 - c], [x1 - c, y1], [x0 + c, y1], [x0, y1 - c], [x0, y0 + c]];
}

// ---------------------------------------------------------------------------------------------
// the corner casting: a hollow steel block with an oblong aperture in its top (or bottom), side and end

const CAST: Vec3 = [0.178, 0.118, 0.162];

function castingMesh(step: number): Mesh {
  const hx = CAST[0] / 2, hy = CAST[1] / 2, hz = CAST[2] / 2;
  const sdBox = (x: number, y: number, z: number, bx: number, by: number, bz: number, r: number) => {
    const qx = Math.abs(x) - bx + r, qy = Math.abs(y) - by + r, qz = Math.abs(z) - bz + r;
    const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
    return Math.hypot(ox, oy, oz) + Math.min(Math.max(qx, qy, qz), 0) - r;
  };
  // a slot (stadium) of half length a, radius r in the plane (u, v), depth through d
  const slot = (u: number, v: number, a: number, r: number) => Math.hypot(Math.max(Math.abs(u) - a, 0), v) - r;
  const wall = 0.016;
  // outer faces of this canonical casting: +x (end), +y (top), +z (side)
  const f = (x: number, y: number, z: number) => {
    let d = sdBox(x, y, z, hx, hy, hz, 0.004);
    d = Math.max(d, -sdBox(x, y, z, hx - wall, hy - wall, hz - wall, 0.01)); // hollow
    // top aperture: 124 x 63.5, long along x, offset towards the inside a little
    const top = Math.max(slot(x + 0.005, z + 0.005, 0.03, 0.0318), -(y - (hy - wall - 0.002)));
    // side aperture (+z face): 78 x 63, long along x
    const side = Math.max(slot(x, y, 0.008, 0.0315), -(z - (hz - wall - 0.002)));
    // end aperture (+x face): 78 x 51, long along z
    const end = Math.max(slot(z + 0.01, y, 0.014, 0.0255), -(x - (hx - wall - 0.002)));
    return Math.max(d, -top, -side, -end);
  };
  const c = contour(f, [-hx - 0.01, -hy - 0.01, -hz - 0.01], [hx + 0.01, hy + 0.01, hz + 0.01], step);
  const b = new MeshBuilder();
  b.material = M_CASTING;
  const ids: number[] = [];
  for (let v = 0; v < c.pos.length / 3; v++) {
    const p: Vec3 = [c.pos[3 * v]!, c.pos[3 * v + 1]!, c.pos[3 * v + 2]!];
    // wear on the outer arrises: near two or more outer faces at once
    const nearX = hx - Math.abs(p[0]) < 0.008 ? 1 : 0, nearY = hy - Math.abs(p[1]) < 0.008 ? 1 : 0, nearZ = hz - Math.abs(p[2]) < 0.008 ? 1 : 0;
    ids.push(b.vertex(p, [c.nrm[3 * v]!, c.nrm[3 * v + 1]!, c.nrm[3 * v + 2]!], nearX + nearY + nearZ >= 2 ? 1 : 0.25));
  }
  for (let t = 0; t < c.index.length; t += 3) b.tri(ids[c.index[t]!]!, ids[c.index[t + 1]!]!, ids[c.index[t + 2]!]!);
  const m = b.build();
  // dual contouring's winding: make the triangles face along their vertex normals
  for (let t = 0; t < m.indices.length; t += 3) {
    const i0 = m.indices[t]!, i1 = m.indices[t + 1]!, i2 = m.indices[t + 2]!;
    const P = m.positions, N = m.normals;
    const e1 = [P[3 * i1]! - P[3 * i0]!, P[3 * i1 + 1]! - P[3 * i0 + 1]!, P[3 * i1 + 2]! - P[3 * i0 + 2]!];
    const e2 = [P[3 * i2]! - P[3 * i0]!, P[3 * i2 + 1]! - P[3 * i0 + 1]!, P[3 * i2 + 2]! - P[3 * i0 + 2]!];
    const n = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
    const s = n[0]! * (N[3 * i0]! + N[3 * i1]! + N[3 * i2]!) + n[1]! * (N[3 * i0 + 1]! + N[3 * i1 + 1]! + N[3 * i2 + 1]!) + n[2]! * (N[3 * i0 + 2]! + N[3 * i1 + 2]! + N[3 * i2 + 2]!);
    if (s < 0) { m.indices[t + 1] = i2; m.indices[t + 2] = i1; }
  }
  return m;
}

const castingCache = new Map<number, Mesh>();

// ---------------------------------------------------------------------------------------------

export function shippingContainer(opts: ContainerOptions = {}): Mesh {
  const L = opts.length === 40 ? 12.192 : 6.058;
  const W = 2.438;
  const H = opts.highCube ? 2.896 : 2.591;
  const seed = opts.seed ?? 1;
  const damage = opts.damage ?? 1;
  const rand = rng(seed * 7919 + 13);
  const b = new MeshBuilder();
  const X = L / 2, Z = W / 2;
  const cx = CAST[0], cy = CAST[1], cz = CAST[2];

  // --- corner castings: the canonical one mirrored into each corner
  const step = opts.castingStep ?? 0.006;
  if (!castingCache.has(step)) castingCache.set(step, castingMesh(step));
  const casting = castingCache.get(step)!;
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) for (const top of [true, false]) {
    b.push();
    b.translate(sx * (X - cx / 2), top ? H - cy / 2 : cy / 2, sz * (Z - cz / 2));
    b.scale(sx, top ? 1 : -1, sz);
    b.merge(casting);
    b.pop();
  }

  // --- corner posts (vertical, between the castings)
  const y0 = cy, y1 = H - cy;
  const vertical = (outline: Vec2[], ya: number, yb: number, mat: number, wearBelow = 0.012) => {
    // outline in world (x, z); extrude along +y
    b.part(mat, () => {
      framed(b, [0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], () => prism(b, outline, ya, yb, true, true, wearBelow));
    });
  };
  for (const sz of [-1, 1]) {
    // front: a pressed angle with a return, 150 mm each way
    const front: Vec2[] = [[0.004, 0.155], [0.004, 0.004], [0.13, 0.004], [0.13, 0.04]];
    vertical(thicken(front, -0.008).map(([u, v]) => [-X + u, sz * (Z - v)] as Vec2), y0, y1, M_FRAME);
    // rear: a deep box section the hinges hang on
    vertical(crect(X - 0.006 - 0.06, sz * (Z - 0.004 - 0.056), 0.12, 0.112, 0.006), y0, y1, M_FRAME);
  }

  // --- rails along x: outline in (z, y) world, extruded along x
  const alongX = (outline: Vec2[], xa: number, xb: number, mat: number, wearBelow = 0.012) => {
    b.part(mat, () => framed(b, [0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], () => prism(b, outline, xa, xb, true, true, wearBelow)));
  };
  const alongZ = (outline: Vec2[], za: number, zb: number, mat: number, wearBelow = 0.012) => {
    // outline in (x, y)
    b.part(mat, () => framed(b, [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], () => prism(b, outline, za, zb, true, true, wearBelow)));
  };
  const xa = -X + cx, xb = X - cx;
  for (const sz of [-1, 1]) {
    // top side rail: a 60 x 60 hollow section at the top outer edge
    alongX(crect(sz * (Z - 0.034), H - 0.04, 0.06, 0.06, 0.006), xa, xb, M_FRAME);
    // bottom side rail: a 162 mm channel, web outside, flanges in
    const ch: Vec2[] = [[0.05, 0.012], [0.004, 0.012], [0.004, 0.174], [0.05, 0.174]];
    const out = thicken(ch, 0.007).map(([u, v]) => [sz * (Z - u), v] as Vec2);
    if (opts.length === 40) alongX(out, xa, xb, M_FRAME);
    else {
      // 20 ft: forklift pockets through the bottom rail at x = +-1.025, 360 wide, 102 tall
      const pk = [-1.025, 1.025];
      const pw = 0.36, ph = 0.102;
      // the upper part of the web and the top flange run through
      const upper: Vec2[] = [[0.05, 0.174], [0.004, 0.174], [0.004, 0.012 + ph + 0.012]];
      alongX(thicken(upper, -0.007).map(([u, v]) => [sz * (Z - u), v] as Vec2), xa, xb, M_FRAME);
      const lower: Vec2[] = [[0.05, 0.012], [0.004, 0.012], [0.004, 0.012 + ph + 0.012]];
      const lo = thicken(lower, 0.007).map(([u, v]) => [sz * (Z - u), v] as Vec2);
      let x = xa;
      for (const p of pk) {
        alongX(lo, x, p - pw / 2 - 0.01, M_FRAME);
        x = p + pw / 2 + 0.01;
      }
      alongX(lo, x, xb, M_FRAME);
      // the pockets: a steel tunnel across the base and a reinforcing frame round each mouth
      for (const p of pk) {
        b.part(M_FRAME, () => {
          box(b, [p - pw / 2 - 0.006, 0.012 + ph, -Z + 0.02], [p + pw / 2 + 0.006, 0.012 + ph + 0.006, Z - 0.02], 0.002); // roof
          box(b, [p - pw / 2 - 0.006, 0.012, -Z + 0.02], [p - pw / 2, 0.012 + ph, Z - 0.02], 0.001);
          box(b, [p + pw / 2, 0.012, -Z + 0.02], [p + pw / 2 + 0.006, 0.012 + ph, Z - 0.02], 0.001);
          // mouth frame, proud of the rail
          box(b, [p - pw / 2 - 0.03, 0.012 + ph, sz * (Z - 0.01) - 0.006], [p + pw / 2 + 0.03, 0.012 + ph + 0.025, sz * (Z - 0.01) + 0.006], 0.003);
        });
        b.part(M_UNDER, () => box(b, [p - pw / 2, 0.012, -Z + 0.03], [p + pw / 2, 0.016, Z - 0.03])); // the floor of the pocket (dark)
      }
    }
  }
  // end rails along z: front top and bottom, rear header and sill
  const za = -Z + cz, zb = Z - cz;
  alongZ(crect(-X + 0.05, H - 0.055, 0.1, 0.09, 0.006), za, zb, M_FRAME);
  alongZ(crect(-X + 0.055, 0.012 + 0.08, 0.11, 0.16, 0.006), za, zb, M_FRAME);
  // rear header: a deep box with a lip down over the door tops
  const headerBot = H - 0.21;
  alongZ([[X - 0.004, H - 0.006], [X - 0.15, H - 0.006], [X - 0.15, headerBot + 0.03], [X - 0.06, headerBot + 0.03], [X - 0.06, headerBot], [X - 0.004, headerBot]], za, zb, M_FRAME);
  // rear sill
  const sillTop = 0.19;
  alongZ([[X - 0.004, 0.012], [X - 0.004, sillTop], [X - 0.07, sillTop], [X - 0.07, sillTop - 0.02], [X - 0.16, sillTop - 0.02], [X - 0.16, 0.012]], za, zb, M_FRAME);

  // --- dents and bowing on the panels: a few soft dents plus a low bow, inward
  const dents: { c: Vec3; r: number; d: number }[] = [];
  const nd = Math.round(2 + rand() * 6 * damage);
  for (let i = 0; i < nd; i++) {
    const side = rand() < 0.5 ? -1 : 1;
    dents.push({ c: [(rand() - 0.5) * (L - 0.6), 0.3 + rand() * (H - 0.6), side * Z], r: 0.12 + rand() * 0.45, d: (0.006 + rand() * 0.035) * damage });
  }
  const bowAmp = 0.012 * damage;
  const panelWarp = (outward: Vec3) => (p: Vec3): Vec3 => {
    let s = 0;
    for (const d of dents) {
      if (Math.sign(d.c[2]) !== Math.sign(p[2]) || outward[2] === 0) continue;
      const q = Math.hypot(p[0] - d.c[0], p[1] - d.c[1]) / d.r;
      s += d.d * Math.exp(-q * q * 2);
    }
    s += bowAmp * (0.5 + 0.5 * noise3(seed, p[0] * 0.6, p[1] * 0.6, p[2] * 0.6));
    // fade the deformation out at the frame, where the panel is welded
    const ex = Math.min(1, Math.max(0, (X - Math.abs(p[0]) - 0.15) / 0.4));
    const ey = Math.min(1, Math.max(0, Math.min(p[1] - 0.2, H - 0.1 - p[1]) / 0.4));
    s *= ex * ey;
    return [p[0] - outward[0] * s, p[1] - outward[1] * s, p[2] - outward[2] * s];
  };

  // --- markings: owner code + serial + check digit, size/type code, the weight table on the doors
  const owner = opts.owner === false ? null : (opts.owner ?? "IPHU").toUpperCase().padEnd(4, "U").slice(0, 4);
  const marks = owner ? (() => {
    const serial = String(100000 + Math.floor(rand() * 899999));
    const code = `${owner} ${serial} ${iso6346CheckDigit(owner, serial)}`;
    const type = opts.length === 40 ? (opts.highCube ? "45G1" : "42G1") : opts.highCube ? "25G1" : "22G1";
    const tare = opts.length === 40 ? (opts.highCube ? 3900 : 3750) : 2230;
    const gross = 30480;
    const cap = opts.length === 40 ? (opts.highCube ? [76.4, 2700] : [67.7, 2390]) : [33.2, 1172];
    const kg = (n: number) => n.toLocaleString("en-US");
    const lb = (n: number) => Math.round(n * 2.20462 / 10) * 10;
    const sh = 0.12;
    const side = [
      { text: code, u: 0, v: H - 0.42, h: sh },
      { text: type, u: strokeText(code, sh).width - strokeText(type, sh).width, v: H - 0.42 - 1.8 * sh, h: sh },
    ];
    const table = [
      `MAX.GROSS ${kg(gross)} KG`, `${kg(lb(gross))} LB`,
      `TARE ${kg(tare)} KG`, `${kg(lb(tare))} LB`,
      `PAYLOAD ${kg(gross - tare)} KG`, `${kg(lb(gross - tare))} LB`,
      `CU.CAP. ${cap[0]!.toFixed(1)} CU.M`, `${kg(cap[1]!)} CU.FT`,
    ];
    return { code, type, side, sideWidth: strokeText(code, sh).width, table };
  })() : null;

  // --- side walls: 278 mm pitch trapezoid, 36 deep
  const wallY0 = 0.174, wallY1 = H - 0.07;
  for (const sz of [-1, 1]) {
    const prof = corrugation(xb - xa + 0.1, 0.278, 0.036, 0.072, 0.068, 0.03).map(([u, v]) => [u + xa - 0.05, v] as Vec2);
    b.warp = panelWarp([0, 0, sz]);
    b.part(M_PAINT, () => {
      // local x -> world x, local y (profile v, outward) -> sz z, extrude local z -> world y
      framed(b, [0, 0, sz * (Z - 0.004 - 0.022)], [1, 0, 0], [0, 0, sz], [0, 1, 0], () => {
        sheet(b, prof, wallY0, wallY1, 0, Math.ceil((wallY1 - wallY0) / 0.05));
        if (marks) {
          // the code near the door end, read from outside (u runs along +x on the +z side, -x on -z)
          const x0 = xa - 0.05;
          const corr = (x: number) => corrugationAt(x - x0, 0.278, 0.036, 0.072, 0.068, 0.03);
          const uStart = sz > 0 ? xb - 0.25 - marks.sideWidth : xb - 0.25;
          const surf: DecalSurface = (u, v) => {
            const x = uStart + sz * u;
            const [h, k] = corr(x);
            const l = Math.hypot(k, 1);
            return { p: [x, h, v], n: [-k / l, 1 / l, 0] };
          };
          const creases = corrugationCreases(xb - xa + 0.1, 0.278, 0.036, 0.072, 0.068, 0.03).map((x) => (x + x0 - uStart) * sz);
          paintLines(b, marks.side, surf, creases, []);
        }
      });
    });
    b.warp = null;
  }

  // --- front end wall: vertical corrugation, 45 deep
  {
    const prof = corrugation(zb - za + 0.06, 0.33, 0.045, 0.1, 0.1, 0.07).map(([u, v]) => [u + za - 0.03, v] as Vec2);
    b.part(M_PAINT, () => framed(b, [-X + 0.004 + 0.03, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 1, 0], () => sheet(b, prof, 0.17, H - 0.1)));
  }

  // --- roof: shallow pressed corrugation across, 20 deep
  {
    const prof = corrugation(xb - xa + 0.06, 0.24, 0.02, 0.1, 0.1, 0).map(([u, v]) => [u + xa - 0.03, v] as Vec2);
    b.part(M_PAINT, () => framed(b, [0, H - 0.03, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1], () => sheet(b, prof, -(Z - 0.06), Z - 0.06)));
  }

  // --- underneath: floor underside and cross members every ~0.3 m
  b.part(M_UNDER, () => {
    b.quad([-X + 0.1, 0.165, Z - 0.05], [X - 0.1, 0.165, Z - 0.05], [X - 0.1, 0.165, -Z + 0.05], [-X + 0.1, 0.165, -Z + 0.05]);
    const n = Math.floor((L - 0.4) / 0.3);
    for (let i = 0; i <= n; i++) {
      const x = -X + 0.2 + (i * (L - 0.4)) / n;
      // a channel across: bottom flange and web
      box(b, [x - 0.025, 0.045, -Z + 0.05], [x + 0.025, 0.051, Z - 0.05], 0.001);
      box(b, [x - 0.003, 0.045, -Z + 0.05], [x + 0.003, 0.165, Z - 0.05]);
    }
  });

  // --- the door end
  const opening = { z0: -Z + 0.116, z1: Z - 0.116, y0: sillTop, y1: headerBot };
  const gap = 0.012;
  const doorX = X - 0.095; // the leaves' outer face (the hardware stays inside the ISO length)
  const frameW = 0.05, frameD = 0.045;
  for (const side of [-1, 1]) {
    // leaf from its hinge edge (outer, at |z| = opening edge) to the middle
    const zo = side * (opening.z1); // hinge edge
    const zi = side * (gap / 2); // meeting edge
    const zl = Math.min(zo, zi), zr = Math.max(zo, zi);
    const ly0 = opening.y0 + 0.008, ly1 = opening.y1 - 0.008;
    b.part(M_FRAME, () => {
      // perimeter frame: hollow sections
      box(b, [doorX - frameD, ly0, zl], [doorX, ly0 + frameW, zr], 0.005);
      box(b, [doorX - frameD, ly1 - frameW, zl], [doorX, ly1, zr], 0.005);
      box(b, [doorX - frameD, ly0 + frameW, zl], [doorX, ly1 - frameW, zl + frameW], 0.005);
      box(b, [doorX - frameD, ly0 + frameW, zr - frameW], [doorX, ly1 - frameW, zr], 0.005);
    });
    // the panel: horizontal ribs, recessed in the frame
    {
      const pr = corrugation(ly1 - ly0 - 2 * frameW + 0.02, 0.255, 0.03, 0.09, 0.075, 0.04).map(([u, v]) => [u + ly0 + frameW - 0.01, v] as Vec2);
      b.part(M_PAINT, () => framed(b, [doorX - 0.03, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], () => {
        sheet(b, pr, zl + frameW - 0.01, zr - frameW + 0.01);
        if (marks) {
          // read from behind the container: u runs along -z (the viewer's right), v up
          const y0p = ly0 + frameW - 0.01;
          const corr = (y: number) => corrugationAt(y - y0p, 0.255, 0.03, 0.09, 0.075, 0.04);
          const zStart = side > 0 ? zr - frameW - 0.12 : zr - 0.1;
          const surf: DecalSurface = (u, v) => {
            const [h, k] = corr(v);
            const l = Math.hypot(k, 1);
            return { p: [v, h, zStart - u], n: [-k / l, 1 / l, 0] };
          };
          const creases = corrugationCreases(ly1 - ly0, 0.255, 0.03, 0.09, 0.075, 0.04).map((y) => y + y0p);
          if (side < 0) {
            const h = 0.08;
            paintLines(b, [{ text: marks.code, u: 0, v: ly1 - 0.3, h }, { text: marks.type, u: 0, v: ly1 - 0.3 - 1.8 * h, h }], surf, [], creases);
          } else {
            const h = 0.042;
            paintLines(b, marks.table.map((text, i) => ({ text, u: i % 2 ? 0.2 : 0, v: ly1 - 0.32 - i * 1.75 * h - (i >> 1) * 0.6 * h, h })), surf, [], creases);
          }
        }
      }));
    }
    // gaskets: black rubber round the leaf, seen in the gaps
    b.part(M_RUBBER, () => {
      box(b, [doorX - 0.05, ly0 - 0.008, zl], [doorX - 0.012, ly0, zr], 0.002);
      box(b, [doorX - 0.05, ly1, zl], [doorX - 0.012, ly1 + 0.008, zr], 0.002);
      const ze = side > 0 ? zl : zr; // meeting edge
      box(b, [doorX - 0.05, ly0, ze - 0.006], [doorX - 0.008, ly1, ze + 0.006], 0.002);
      const zh = side > 0 ? zr : zl;
      box(b, [doorX - 0.05, ly0, zh - 0.006], [doorX - 0.012, ly1, zh + 0.006], 0.002);
    });

    // locking bars: two per leaf
    const barR = 0.0135;
    const barX = doorX + 0.03;
    const bars = [0.24, 0.74].map((f) => zo + (zi - zo) * f);
    const by0 = opening.y0 - 0.03, by1 = opening.y1 + 0.03;
    const handleY = 1.1 + rand() * 0.06;
    bars.forEach((bz, bi) => {
      b.part(M_HARDWARE, () => {
        b.push();
        b.translate(barX, 0, bz);
        b.rotate("x", -90); // local z -> world y
        cylinder(b, barR, by0, by1, 14, true);
        b.pop();
        // cams at both ends: lugs on the bar that turn into the keepers
        for (const yy of [by0 + 0.02, by1 - 0.02]) {
          box(b, [barX - 0.012, yy - 0.025, bz - 0.012], [barX + 0.012, yy + 0.025, bz + 0.04], 0.003);
        }
        // guides: U straps riveted to the leaf
        const gy = [ly0 + 0.25, (ly0 + ly1) * 0.36, (ly0 + ly1) * 0.64, ly1 - 0.25];
        for (const yy of gy) {
          box(b, [barX + barR, yy - 0.022, bz - 0.032], [barX + barR + 0.006, yy + 0.022, bz + 0.032], 0.0015);
          for (const s2 of [-1, 1]) {
            box(b, [doorX, yy - 0.022, bz + s2 * 0.026 - 0.003], [barX + barR + 0.006, yy + 0.022, bz + s2 * 0.026 + 0.003], 0.001);
            // flange and two rivet heads
            box(b, [doorX, yy - 0.022, bz + s2 * 0.045 - 0.016], [doorX + 0.005, yy + 0.022, bz + s2 * 0.045 + 0.016], 0.0015);
            for (const ry of [-0.011, 0.011]) {
              b.push();
              b.translate(doorX + 0.005, yy + ry, bz + s2 * 0.048);
              b.rotate("y", 90);
              cylinder(b, 0.006, 0, 0.004, 8, true);
              b.pop();
            }
          }
        }
        // the handle: a hub on the bar and a lever hanging down beside it into a retainer
        const hy = handleY + (bi === 0 ? 0 : 0.02);
        box(b, [barX - 0.022, hy - 0.035, bz - 0.022], [barX + 0.022, hy + 0.035, bz + 0.022], 0.004);
        const toward = bz > 0 ? -1 : 1; // the lever swings towards the leaf's middle
        const lev: Vec3[] = [[barX + 0.03, hy, bz], [barX + 0.04, hy - 0.05, bz + toward * 0.01], [barX + 0.04, hy - 0.4, bz + toward * 0.045], [barX + 0.035, hy - 0.46, bz + toward * 0.05]];
        tube(b, lev, 0.011, 10, true);
        // retainer: a bracket with a hinged catch
        box(b, [doorX, hy - 0.5, bz + toward * 0.05 - 0.03], [barX + 0.05, hy - 0.47, bz + toward * 0.05 + 0.03], 0.003);
        box(b, [barX + 0.038, hy - 0.5, bz + toward * 0.05 - 0.03], [barX + 0.05, hy - 0.41, bz + toward * 0.05 - 0.02], 0.002);
      });
      // keepers on the header and the sill
      b.part(M_HARDWARE, () => {
        box(b, [X - 0.06, by1 - 0.06, bz - 0.045], [barX + 0.035, by1, bz + 0.045], 0.004);
        box(b, [X - 0.07, by0, bz - 0.045], [barX + 0.035, by0 + 0.06, bz + 0.045], 0.004);
      });
    });

    // hinges: four per leaf, a blade on the leaf and a knuckle on the post
    const hys = [ly0 + 0.2, ly0 + (ly1 - ly0) * 0.36, ly0 + (ly1 - ly0) * 0.66, ly1 - 0.2];
    for (const hy of hys) {
      b.part(M_HARDWARE, () => {
        const zk = side * (Z - 0.07); // knuckle over the rear post
        box(b, [doorX, hy - 0.03, Math.min(zk, side * (opening.z1 - 0.12))], [doorX + 0.016, hy + 0.03, Math.max(zk, side * (opening.z1 - 0.12))], 0.003);
        b.push();
        b.translate(doorX + 0.02, hy - 0.05, zk);
        b.rotate("x", -90);
        cylinder(b, 0.022, 0, 0.1, 12, true);
        b.pop();
        // the pin's head and the post lugs
        b.push();
        b.translate(doorX + 0.02, hy + 0.05, zk);
        b.rotate("x", -90);
        cylinder(b, 0.012, 0, 0.012, 10, true);
        b.pop();
        box(b, [X - 0.012, hy - 0.075, zk - 0.025], [doorX + 0.04, hy - 0.052, zk + 0.025], 0.003);
        box(b, [X - 0.012, hy + 0.052, zk - 0.025], [doorX + 0.04, hy + 0.075, zk + 0.025], 0.003);
      });
    }
    // the data plate on the left leaf (seen from behind: side -1)
    if (side < 0) {
      b.part(M_PLATE, () => box(b, [doorX, 1.45, zl + 0.2], [doorX + 0.004, 1.6, zl + 0.45], 0.001));
    }
  }

  return b.build();
}
