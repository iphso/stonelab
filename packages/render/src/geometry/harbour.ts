// Harbour set pieces at real size (metres), for the path tracer's mesh instances (pathtrace/mesh.ts; a scale
// model's set places them with an instance scale): a ship-to-shore gantry crane, low-poly trees and roof clutter. Generic and
// invented: no real crane's drawings or a real place.
//
// Materials are the container family's (container.ts): M_PAINT takes the instance's paint colour, M_FRAME the
// darker steel, M_HARDWARE fittings and glass, M_RUBBER black.
import { MeshBuilder, type Mesh, type Vec3, add, scale, sub, normalize, cross, compose, translation, rotation, scaling } from "./mesh.js";
import { box, cylinder, tube } from "./primitives.js";
import { M_FRAME, M_HARDWARE, M_PAINT, M_RUBBER } from "./container.js";
import { M_BRICK, M_GLASS, M_IRON, M_SASH, M_STONE } from "./building.js";
import { Rng } from "./rng.js";

export interface CraneOptions {
  /** Leg positions along x (seaward leg, landward leg; m) and half the spacing across z of each portal. */
  legX?: [number, number];
  legZ?: number;
  /** Top of the legs (the boom sits on them), m. */
  height?: number;
  /** The boom's ends along x: out over the water (negative) and back over the apron. */
  boom?: [number, number];
}

/** A beam of square section `w` between two points (a tube with 4 sides, turned to sit square). */
function strut(b: MeshBuilder, p: Vec3, q: Vec3, w: number): void {
  tube(b, [p, q], w * 0.7071, 4, true);
}

/** A ship-to-shore gantry crane, its frame at the quay edge on the ground (y up), the boom along x (negative
 * x out over the water), the portals at z = +-legZ. Box-girder legs X-braced along each side, sill and portal
 * beams, a twin-girder boom with lattice diagonals and cross members, an A-frame apex with fore and back
 * stays, the machinery house, the operator's cab and the trolley under the boom. */
export function gantryCrane(opts: CraneOptions = {}): Mesh {
  const [xs, xl] = opts.legX ?? [3, 16];
  const zl = opts.legZ ?? 5;
  const H = opts.height ?? 28;
  const [bx0, bx1] = opts.boom ?? [-27.5, 25];
  const b = new MeshBuilder();
  const leg = 1.5;
  const zb = zl - 0.6;
  b.part(M_PAINT, () => {
    // legs: box girders, a little wider at the foot
    for (const x of [xs, xl]) for (const z of [-zl, zl]) {
      box(b, [x - leg / 2, 1.2, z - leg / 2], [x + leg / 2, H - 2.2, z + leg / 2], 0.05);
      box(b, [x - 0.9, 0, z - 1.6], [x + 0.9, 1.2, z + 1.6], 0.05); // the bogie frame on the rail
    }
    // sill beams (low) and portal beams (high) along x on each side, and across z at the top
    for (const z of [-zl, zl]) {
      box(b, [xs, 6.5, z - 0.5], [xl, 7.7, z + 0.5], 0.04);
      box(b, [xs - leg / 2, H - 4, z - 0.8], [xl + leg / 2, H - 2.2, z + 0.8], 0.05);
      // X bracing between the legs, below the portal beam
      strut(b, [xs, 7.7, z], [xl, H - 4, z], 0.7);
      strut(b, [xl, 7.7, z], [xs, H - 4, z], 0.7);
    }
    for (const x of [xs, xl]) box(b, [x - 0.9, H - 4, -zl - 0.8], [x + 0.9, H - 2.2, zl + 0.8], 0.05);
    // the boom: two box girders, cross members every 4 m and lattice diagonals between them on top

    for (const z of [-zb, zb]) box(b, [bx0, H - 1.8, z - 0.45], [bx1, H, z + 0.45], 0.05);
    for (let x = bx0 + 1; x < bx1 - 1; x += 4) box(b, [x - 0.25, H - 1.6, -zb], [x + 0.25, H - 1.1, zb], 0.02);
    for (let x = bx0 + 1, k = 0; x + 4 < bx1 - 1; x += 4, k++) {
      const [z0, z1] = k % 2 ? [-zb, zb] : [zb, -zb];
      strut(b, [x, H - 0.2, z0], [x + 4, H - 0.2, z1], 0.3);
    }
    // the apex: two posts leaning in over the landward legs, a cap beam, and the stays to both boom ends
    const apex = H + 14;
    for (const z of [-zb, zb]) {
      strut(b, [xl - 2, H, z], [xl + 1, apex, z * 0.8], 1.1);
      strut(b, [xs + 3, H, z], [xl + 1, apex, z * 0.8], 0.8);
      tube(b, [[xl + 1, apex, z * 0.8], [bx0 + 2, H + 0.1, z]], 0.22, 6, true);
      tube(b, [[xl + 1, apex, z * 0.8], [(bx0 + xs) / 2, H + 0.1, z]], 0.18, 6, true);
      tube(b, [[xl + 1, apex, z * 0.8], [bx1 - 1, H + 0.1, z]], 0.22, 6, true);
    }
    box(b, [xl, apex - 0.6, -zb * 0.8 - 0.5], [xl + 2, apex + 0.6, zb * 0.8 + 0.5], 0.05);
    // the machinery house on the back of the boom, and the cab and trolley underneath
    box(b, [xl - 1, H, -zb * 0.7], [xl + 9, H + 2.6, zb * 0.7], 0.08);
  });
  b.part(M_FRAME, () => {
    // the house's roof edge and the boom girders' stiffening ribs (outer faces, every 2 m)
    box(b, [xl - 1.15, H + 2.6, -zb * 0.7 - 0.15], [xl + 9.15, H + 2.8, zb * 0.7 + 0.15], 0.03);
    for (const z of [-zb, zb]) {
      const o = z > 0 ? 1 : -1;
      for (let x = bx0 + 1; x < bx1 - 0.5; x += 2) box(b, [x - 0.08, H - 1.8, z + o * 0.45 - 0.04], [x + 0.08, H, z + o * 0.45 + 0.1]);
    }
    // ladders up the seaward legs (rails and rungs), and a second tier of bracing between the legs across z
    for (const z of [-zl, zl]) {
      const zo = z + (z > 0 ? 1 : -1) * (leg / 2 + 0.35);
      for (const dx of [-0.25, 0.25]) box(b, [xs + dx - 0.03, 1.2, zo - 0.03], [xs + dx + 0.03, H - 2.2, zo + 0.03]);
      for (let y = 1.6; y < H - 2.4; y += 0.6) box(b, [xs - 0.25, y - 0.02, zo - 0.02], [xs + 0.25, y + 0.02, zo + 0.02]);
    }
    for (const x of [xs, xl]) {
      strut(b, [x, 7.7, -zl], [x, H - 4, zl], 0.5);
      strut(b, [x, 7.7, zl], [x, H - 4, -zl], 0.5);
    }
  });
  b.part(M_HARDWARE, () => {
    // louvres along the house's sides
    for (const z of [-zb * 0.7 - 0.02, zb * 0.7 + 0.02]) for (let x = xl; x < xl + 8.5; x += 1.4) box(b, [x, H + 0.6, z - 0.03], [x + 0.9, H + 1.9, z + 0.03]);
  });
  b.part(M_FRAME, () => {
    // the trolley runs on the boom's girders; the cab hangs from it, over the water
    box(b, [-12, H - 3.4, -zl + 1], [-6, H - 2.2, zl - 1], 0.05);
    box(b, [-10.5, H - 6, -1.5], [-7.5, H - 3.4, 1.5], 0.05);
    // walkways and handrails along the boom's outside faces
    for (const z of [-zl - 0.2, zl + 0.2]) box(b, [bx0, H - 2.3, z - 0.4], [bx1, H - 2.15, z + 0.4]);
  });
  b.part(M_HARDWARE, () => {
    // the cab's glazing, and the hoist ropes down to the spreader
    box(b, [-10.6, H - 5.6, -1.4], [-7.4, H - 4.0, 1.4]);
    for (const z of [-0.8, 0.8]) tube(b, [[-9, H - 6, z], [-9, 12, z]], 0.06, 4, false);
    box(b, [-15, 11.2, -1.3], [-3, 12, 1.3], 0.03);
  });
  b.part(M_RUBBER, () => {
    for (const x of [xs, xl]) for (const z of [-zl, zl]) box(b, [x - 0.8, 0, z - 1.5], [x + 0.8, 0.35, z + 1.5], 0.05);
  });
  return b.build();
}

/** A tree grown elsewhere (Loom's forest generator, exported by launch tools/loom-oaks.ts): its height (m), crown
 * radius, coarse wood (foot at the origin, y up) and a fair subset of its leaves' positions. */
export interface TreeProto {
  height: number;
  crown: number;
  wood: { positions: number[]; normals: number[]; indices: number[] };
  leaves: number[];
}

/** Trees, each standing at `at` (m; y its ground) `height` tall. With prototypes: each tree is one of them (by a
 * hash), scaled to its height and turned, its wood as grown and its leaves as small faceted clumps sized so they
 * cover the crown. Without: a low-poly crown of jittered facets on a trunk. One mesh: the instance's paint is the
 * foliage colour; wood is M_FRAME. */
export function trees(list: { at: Vec3; height: number }[], seed = 1, protos?: TreeProto[]): Mesh {
  const rng = new Rng(seed * 977 + 5);
  const b = new MeshBuilder();
  for (const { at: [x, y, z], height: h } of list) {
    if (protos?.length) {
      const pr = protos[Math.floor(rng.next() * protos.length)]!;
      const k = h / pr.height;
      b.push().transform(compose(translation(x, y - 0.3, z), compose(rotation("y", rng.next() * 360), scaling(k, k, k))));
      b.part(M_FRAME, () => b.merge(woodMesh(pr)));
      const n = pr.leaves.length / 3;
      const r = pr.crown * Math.sqrt(5 / n);
      b.part(M_PAINT, () => {
        for (let i = 0; i < n; i++) clump(b, [pr.leaves[3 * i]!, pr.leaves[3 * i + 1]!, pr.leaves[3 * i + 2]!], r * (0.7 + 0.6 * rng.next()), rng);
      });
      b.pop();
      continue;
    }
    const crown = h * (0.28 + 0.1 * rng.next());
    b.part(M_FRAME, () => tube(b, [[x, y - 0.5, z], [x, y + h - crown, z]], Math.max(0.15, h * 0.025), 5, false));
    b.part(M_PAINT, () => blob(b, [x, y + h - crown * 0.9, z], crown, crown * (1.1 + 0.4 * rng.next()), rng));
  }
  return b.build();
}

const woods = new WeakMap<TreeProto, Mesh>();
function woodMesh(pr: TreeProto): Mesh {
  let m = woods.get(pr);
  if (!m) {
    const b = new MeshBuilder();
    const P = pr.wood.positions, N = pr.wood.normals, I = pr.wood.indices;
    for (let v = 0; v < P.length / 3; v++) b.vertex([P[3 * v]!, P[3 * v + 1]!, P[3 * v + 2]!], normalize([N[3 * v]!, N[3 * v + 1]!, N[3 * v + 2]!]));
    for (let t = 0; t < I.length; t += 3) b.tri(I[t]!, I[t + 1]!, I[t + 2]!);
    woods.set(pr, (m = b.build()));
  }
  return m;
}

/** A clump of leaves: an octahedron, jittered and turned, flat-shaded. */
function clump(b: MeshBuilder, c: Vec3, r: number, rng: Rng): void {
  const a = rng.next() * Math.PI;
  const ca = Math.cos(a), sa = Math.sin(a);
  const v: Vec3[] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]].map(([x, y, z]) => {
    const k = r * (0.75 + 0.5 * rng.next());
    return [c[0] + k * (ca * x! - sa * z!), c[1] + k * y! * 0.8, c[2] + k * (sa * x! + ca * z!)];
  });
  for (const [i, j, l] of [[0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0], [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5]]) {
    const p0 = v[i!]!, p1 = v[j!]!, p2 = v[l!]!;
    const n = normalize(cross(sub(p1, p0), sub(p2, p0)));
    b.tri(b.vertex(p0, n), b.vertex(p1, n), b.vertex(p2, n));
  }
}

/** A crown: an icosphere's facets, jittered, radius r across and ry up. */
function blob(b: MeshBuilder, c: Vec3, r: number, ry: number, rng: Rng): void {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts: Vec3[] = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ].map((v) => normalize(v as Vec3));
  let faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  // one subdivision: 80 facets
  const mid = new Map<string, number>();
  const m = (i: number, j: number) => {
    const k = i < j ? `${i},${j}` : `${j},${i}`;
    let v = mid.get(k);
    if (v === undefined) { v = verts.length; verts.push(normalize(scale(add(verts[i]!, verts[j]!), 0.5))); mid.set(k, v); }
    return v;
  };
  faces = faces.flatMap(([a, bb, cc]) => { const ab = m(a!, bb!), bc = m(bb!, cc!), ca = m(cc!, a!); return [[a!, ab, ca], [bb!, bc, ab], [cc!, ca, bc], [ab, bc, ca]]; });
  verts = verts.map((v) => { const k = 0.8 + 0.4 * rng.next(); return [c[0] + v[0] * r * k, c[1] + v[1] * ry * k, c[2] + v[2] * r * k]; });
  // flat-shaded facets (each its own vertices), so the crown reads as clumps of leaves catching the light
  for (const [i, j, k] of faces) {
    const p0 = verts[i!]!, p1 = verts[j!]!, p2 = verts[k!]!;
    const n = normalize(cross(sub(p1, p0), sub(p2, p0)));
    b.tri(b.vertex(p0, n), b.vertex(p1, n), b.vertex(p2, n));
  }
}

/** An upright cylinder (y up) from y0 to y1 at (x, z). */
function post(b: MeshBuilder, x: number, z: number, r: number, y0: number, y1: number, sides = 12): void {
  b.push().transform(compose(translation(x, 0, z), rotation("x", -90)));
  cylinder(b, r, y0, y1, sides);
  b.pop();
}

/** The clutter on a flat roof at height y, over a building's footprint (x 0..W, z -D..0: the brick mill's frame,
 * building.ts), in its materials so it takes the building's weathering: a stair and lift bulkhead, chimney stacks
 * on the party walls, a water tank on legs, air-conditioning units with their fans, vent stacks and a skylight. Kept
 * `margin` m in from the parapet. Generic and procedural. */
export function roofClutter(W: number, D: number, y: number, seed = 1, margin = 1.2): Mesh {
  const rng = new Rng(seed * 131 + 17);
  const b = new MeshBuilder();
  const x0 = margin, x1 = W - margin, z0 = -D + margin, z1 = -margin;
  if (x1 - x0 < 4 || z1 - z0 < 4) return b.build();
  const at = (w: number, d: number): [number, number] => [x0 + w / 2 + rng.next() * Math.max(0, x1 - x0 - w), z0 + d / 2 + rng.next() * Math.max(0, z1 - z0 - d)];
  // the bulkhead over the stairs (and lift), brick with a stone cap and a door
  {
    const [w, d, h] = [3 + 1.5 * rng.next(), 3 + 2 * rng.next(), 2.8 + rng.next()];
    const [cx, cz] = at(w, d);
    b.part(M_BRICK, () => box(b, [cx - w / 2, y, cz - d / 2], [cx + w / 2, y + h, cz + d / 2], 0.02));
    b.part(M_STONE, () => box(b, [cx - w / 2 - 0.1, y + h, cz - d / 2 - 0.1], [cx + w / 2 + 0.1, y + h + 0.25, cz + d / 2 + 0.1], 0.02));
    b.part(M_SASH, () => box(b, [cx - 0.5, y, cz + d / 2 - 0.02], [cx + 0.5, y + 2.1, cz + d / 2 + 0.04]));
  }
  // chimney stacks on the side walls, with pots
  const stacks = 1 + Math.floor(rng.next() * 3);
  for (let i = 0; i < stacks; i++) {
    const side = rng.next() < 0.5 ? 0.6 : W - 0.6;
    const z = z0 + (z1 - z0) * ((i + 0.5 + 0.3 * (rng.next() - 0.5)) / stacks);
    const [w, h] = [0.9 + 0.8 * rng.next(), 1.8 + 1.5 * rng.next()];
    b.part(M_BRICK, () => box(b, [side - 0.45, y - 0.2, z - w / 2], [side + 0.45, y + h, z + w / 2], 0.02));
    b.part(M_STONE, () => box(b, [side - 0.55, y + h, z - w / 2 - 0.1], [side + 0.55, y + h + 0.15, z + w / 2 + 0.1], 0.01));
    const pots = Math.max(1, Math.round(w / 0.45));
    b.part(M_IRON, () => { for (let k = 0; k < pots; k++) post(b, side, z - w / 2 + (k + 0.5) * (w / pots), 0.13, y + h + 0.15, y + h + 0.6, 8); });
  }
  // a water tank on a steel stand: legs, a staved drum and a conical lid
  if (rng.next() < 0.6) {
    const r = 1.3 + 0.9 * rng.next(), legs = 2.2 + 1.2 * rng.next(), h = 2.5 + 1.2 * rng.next();
    const [cx, cz] = at(2 * r + 0.4, 2 * r + 0.4);
    b.part(M_IRON, () => {
      for (const [dx, dz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const) post(b, cx + dx * r * 0.65, cz + dz * r * 0.65, 0.1, y, y + legs, 6);
      box(b, [cx - r * 0.8, y + legs - 0.25, cz - r * 0.8], [cx + r * 0.8, y + legs, cz + r * 0.8]);
    });
    b.part(M_SASH, () => post(b, cx, cz, r, y + legs, y + legs + h, 20));
    b.part(M_IRON, () => {
      // the lid: a low cone of quads
      const n = 20, top: Vec3 = [cx, y + legs + h + r * 0.45, cz];
      for (let i = 0; i < n; i++) {
        const a0 = (2 * Math.PI * i) / n, a1 = (2 * Math.PI * (i + 1)) / n;
        const p0: Vec3 = [cx + 1.05 * r * Math.cos(a0), y + legs + h, cz + 1.05 * r * Math.sin(a0)];
        const p1: Vec3 = [cx + 1.05 * r * Math.cos(a1), y + legs + h, cz + 1.05 * r * Math.sin(a1)];
        const nn = normalize(cross(sub(p1, top), sub(p0, top)));
        b.tri(b.vertex(top, nn), b.vertex(p1, nn), b.vertex(p0, nn));
      }
      // hoops round the drum
      for (let k = 1; k < 4; k++) post(b, cx, cz, r + 0.03, y + legs + (h * k) / 4 - 0.04, y + legs + (h * k) / 4 + 0.04, 20);
    });
  }
  // air-conditioning units in a row, each with a fan on top
  const units = Math.floor(rng.next() * 6);
  if (units) {
    const [ux, uz] = at(units * 1.4, 1.2);
    for (let i = 0; i < units; i++) {
      const x = ux - (units * 1.4) / 2 + 0.7 + 1.4 * i;
      b.part(M_SASH, () => box(b, [x - 0.55, y, uz - 0.45], [x + 0.55, y + 0.9, uz + 0.45], 0.03));
      b.part(M_IRON, () => post(b, x, uz, 0.32, y + 0.9, y + 0.98, 14));
    }
  }
  // vent stacks and a cowl or two
  const vents = 3 + Math.floor(rng.next() * 6);
  for (let i = 0; i < vents; i++) {
    const r = 0.12 + 0.2 * rng.next(), h = 0.5 + 1.2 * rng.next();
    const [x, z] = at(2 * r, 2 * r);
    b.part(M_IRON, () => {
      post(b, x, z, r, y, y + h, 10);
      post(b, x, z, r * 1.6, y + h + 0.08, y + h + 0.18, 10);
    });
  }
  // a skylight: a low curb and glass
  if (rng.next() < 0.5) {
    const [w, d] = [2 + 2 * rng.next(), 1.5 + rng.next()];
    const [cx, cz] = at(w, d);
    b.part(M_STONE, () => box(b, [cx - w / 2, y, cz - d / 2], [cx + w / 2, y + 0.35, cz + d / 2]));
    b.part(M_GLASS, () => box(b, [cx - w / 2 + 0.1, y + 0.35, cz - d / 2 + 0.1], [cx + w / 2 - 0.1, y + 0.45, cz + d / 2 - 0.1]));
  }
  return b.build();
}

/** A parked car at real size (m): 4.5 long on x, 1.8 wide, 1.5 high, its footprint centred on the origin and its
 * tyres on y = 0. A rounded body in the paint, a cabin of dark glass with its roof in the paint, bumpers, wheels
 * and the dark underside. `seed` varies the cabin and the stance a little. */
export function car(seed = 0): Mesh {
  const rng = new Rng(seed * 7919 + 3);
  const b = new MeshBuilder();
  const L = 4.5, Wd = 1.8, back = -1.25 + 0.2 * rng.next(), front = 0.85 + 0.2 * rng.next();
  b.part(M_PAINT, () => {
    box(b, [-L / 2, 0.32, -Wd / 2], [L / 2, 0.92, Wd / 2], 0.14);
    box(b, [back + 0.12, 1.36, -0.7], [front - 0.12, 1.47, 0.7], 0.05); // roof
    // pillars at the cabin's corners
    for (const x of [back + 0.05, front - 0.05]) for (const z of [-0.73, 0.68]) box(b, [x - 0.06, 0.9, z], [x + 0.06, 1.4, z + 0.05]);
  });
  b.part(M_HARDWARE, () => {
    box(b, [back, 0.9, -0.76], [front, 1.38, 0.76], 0.12); // glass
    for (const z of [-0.62, 0.62]) {
      box(b, [L / 2 - 0.04, 0.68, z - 0.18], [L / 2 + 0.01, 0.8, z + 0.18], 0.02); // head lamps
      box(b, [-L / 2 - 0.01, 0.7, z - 0.16], [-L / 2 + 0.04, 0.82, z + 0.16], 0.02); // tail lamps
    }
  });
  b.part(M_FRAME, () => {
    box(b, [L / 2 - 0.12, 0.3, -0.86], [L / 2 + 0.04, 0.5, 0.86], 0.06);
    box(b, [-L / 2 - 0.04, 0.3, -0.86], [-L / 2 + 0.12, 0.5, 0.86], 0.06);
  });
  b.part(M_RUBBER, () => {
    box(b, [-L / 2 + 0.3, 0.18, -0.78], [L / 2 - 0.3, 0.34, 0.78], 0.04); // underside
    for (const x of [-1.42, 1.38]) for (const z of [-0.79, 0.79]) {
      b.push().transform(translation(x, 0.32, 0));
      cylinder(b, 0.32, z - 0.11, z + 0.11, 14);
      b.pop();
    }
  });
  return b.build();
}

/** A harbour light at real size (m): a tapering round tower `height` high from radius `r` at its foot, a gallery
 * with a railing, a glazed lantern and a domed roof; its foot on the origin. Two meshes: what takes the white paint
 * (tower, gallery) and what takes the band colour (the bands, the roof), so they place as two instances. */
export function lighthouse(height = 17, r = 2.5): { white: Mesh; bands: Mesh } {
  const top = r * 0.72;
  const radiusAt = (y: number) => r + (top - r) * (y / height);
  const frustum = (b: MeshBuilder, y0: number, y1: number, grow = 0, sides = 28) => {
    const r0 = radiusAt(y0) + grow, r1 = radiusAt(y1) + grow, slope = (r0 - r1) / (y1 - y0);
    const ring = (y: number, rr: number) => Array.from({ length: sides + 1 }, (_, i) => {
      const a = (2 * Math.PI * i) / sides;
      return b.vertex([rr * Math.cos(a), y, rr * Math.sin(a)], normalize([Math.cos(a), slope, Math.sin(a)]));
    });
    const lo = ring(y0, r0), hi = ring(y1, r1);
    for (let i = 0; i < sides; i++) b.tri(lo[i]!, hi[i + 1]!, lo[i + 1]!).tri(lo[i]!, hi[i]!, hi[i + 1]!);
  };
  const disc = (b: MeshBuilder, y0: number, y1: number, rr: number) => {
    b.push().transform(compose(translation(0, 0, 0), rotation("x", -90)));
    cylinder(b, rr, y0, y1, 28);
    b.pop();
  };
  const white = new MeshBuilder(), bands = new MeshBuilder();
  const band = height / 5;
  white.part(M_PAINT, () => {
    for (let k = 0; k < 5; k += 2) frustum(white, k * band, (k + 1) * band);
    disc(white, height, height + 0.35, top + 1.0); // the gallery floor
    disc(white, height + 2.6, height + 2.8, top * 0.8); // the lantern's ring beam
  });
  white.part(M_FRAME, () => {
    // railing posts and the top rail round the gallery
    for (let i = 0; i < 24; i++) {
      const a = (2 * Math.PI * i) / 24, rr = top + 0.9;
      box(white, [rr * Math.cos(a) - 0.04, height + 0.35, rr * Math.sin(a) - 0.04], [rr * Math.cos(a) + 0.04, height + 1.4, rr * Math.sin(a) + 0.04]);
    }
    white.push().transform(compose(translation(0, height + 1.4, 0), rotation("x", -90)));
    cylinder(white, top + 0.92, -0.05, 0.05, 28, false);
    white.pop();
  });
  white.part(M_HARDWARE, () => disc(white, height + 0.35, height + 2.6, top * 0.75)); // the lantern's glazing
  white.part(M_RUBBER, () => {
    // the door at the foot and a few slit windows up the tower
    box(white, [r - 0.15, 0, -0.5], [r + 0.08, 2.2, 0.5]);
    for (let k = 1; k < 5; k++) { const y = k * band - band / 2, rr = radiusAt(y); box(white, [rr - 0.1, y - 0.5, -0.22], [rr + 0.06, y + 0.5, 0.22]); }
  });
  bands.part(M_PAINT, () => {
    for (let k = 1; k < 5; k += 2) frustum(bands, k * band, (k + 1) * band, 0.005);
    // the roof: a low cone over the lantern, a vent ball on it
    const y0 = height + 2.8, rr = top * 0.85;
    const ring = Array.from({ length: 29 }, (_, i) => { const a = (2 * Math.PI * i) / 28; return bands.vertex([rr * Math.cos(a), y0, rr * Math.sin(a)], normalize([Math.cos(a), 0.8, Math.sin(a)])); });
    const apex = bands.vertex([0, y0 + 1.3, 0], [0, 1, 0]);
    for (let i = 0; i < 28; i++) bands.tri(ring[i]!, apex, ring[i + 1]!);
    disc(bands, y0 + 1.2, y0 + 1.6, 0.3);
  });
  return { white: white.build(), bands: bands.build() };
}
