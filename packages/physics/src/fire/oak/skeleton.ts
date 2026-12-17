// Adapted from Loom (src/tree/skeleton.ts, @ 8c63c48), our procedural world: the oak the fire burns.
// A fork, not a mirror: it stays as is unless the fire needs a different tree. Local edits are marked CRUCIBLE.
// The branch skeleton of the showcase oak: a hand-shaped trunk and scaffold limbs (the part
// that makes an oak read as an oak from far away), then space colonisation (Runions 2007 /
// Pałubicki 2009 style) to fill a lobed, gappy crown with secondary and tertiary branches,
// then pipe-model radii. Units are metres, y is up, the trunk stands on the origin.
import { Rng, fbm3, perlin3 } from "./rng.js"; // CRUCIBLE: .js specifier

export enum Kind /* CRUCIBLE: not const (isolatedModules) */ { Trunk = 0, Scaffold = 1, Colonised = 2, Root = 3 }

export interface Skeleton {
  n: number;
  x: Float64Array; y: Float64Array; z: Float64Array;
  r: Float64Array;
  parent: Int32Array;
  kind: Uint8Array;
  /** Branch order: 0 trunk, +1 for each lateral departure. */
  order: Uint8Array;
  /** Arclength from the trunk base along the main-child chains (bark coordinate). */
  arc: Float64Array;
  /** Bark arclength: arclength in bark cells (integrated with the local cell size), so the
   * bark coordinate never rescales where the radius changes. */
  sarc: Float64Array;
  /** Index of the child that continues this node's chain, or -1. */
  main: Int32Array;
  children: number[][];
  /** Twist rate of the wood grain (radians per metre) per node, inherited along branches. */
  twist: Float64Array;
}

class Builder {
  x: number[] = []; y: number[] = []; z: number[] = []; r: number[] = [];
  parent: number[] = []; kind: number[] = []; order: number[] = [];
  add(x: number, y: number, z: number, parent: number, kind: Kind, order: number, r = 0): number {
    this.x.push(x); this.y.push(y); this.z.push(z); this.r.push(r);
    this.parent.push(parent); this.kind.push(kind); this.order.push(order);
    return this.x.length - 1;
  }
  get n() { return this.x.length; }
}

const STEP = 0.22;

interface LimbSpec {
  az: number; el: number; len: number;
  /** Elevation reached at the end of the limb (oak limbs sag, then turn up). */
  elEnd: number;
  /** How much the limb dips in the middle (radians). */
  sag: number;
  order: number;
  depth: number;
}

/** Grow one scaffold limb as a kinked, wandering polyline; returns node indices. */
function growLimb(b: Builder, rng: Rng, from: number, spec: LimbSpec, out: { tips: number[]; limbs: number[][] }): number[] {
  const nodes: number[] = [];
  let az = spec.az, el = spec.el;
  let kinkAz = 0, kinkEl = 0;
  let nextKink = rng.range(0.8, 1.6);
  const seed = rng.int(1 << 30);
  const steps = Math.max(2, Math.round(spec.len / STEP));
  let prev = from;
  let lastSub = 0;
  let side = rng.next() < 0.5 ? -1 : 1;
  for (let i = 1; i <= steps; i++) {
    const s = i / steps, d = i * STEP;
    // Target elevation: start, dip by `sag` mid-way, rise to elEnd.
    const target = spec.el + (spec.elEnd - spec.el) * s * s - spec.sag * Math.sin(Math.PI * Math.min(1, s * 1.3));
    el += (target - el) * 0.18;
    // Slow wander plus the angular "elbows" of sympodial oak growth.
    az += perlin3(d * 0.35, seed, 0.5, 7) * 0.09;
    el += perlin3(d * 0.35, seed, 3.5, 11) * 0.05;
    if (d >= nextKink) {
      kinkAz = rng.gauss(0.22); kinkEl = rng.gauss(0.12);
      nextKink = d + rng.range(0.7, 1.7) * (spec.depth === 0 ? 1.2 : 0.8);
    }
    az += kinkAz * 0.45; el += kinkEl * 0.45; kinkAz *= 0.55; kinkEl *= 0.55;
    el = Math.max(-0.5, Math.min(1.45, el));
    const ce = Math.cos(el);
    const px = b.x[prev]!, py = b.y[prev]!, pz = b.z[prev]!;
    prev = b.add(px + Math.cos(az) * ce * STEP, py + Math.sin(el) * STEP, pz + Math.sin(az) * ce * STEP, prev, Kind.Scaffold, spec.order);
    nodes.push(prev);
    // Sub-scaffolds: alternate sides, more of them on primary limbs.
    if (spec.depth < 2 && d - lastSub > (spec.depth === 0 ? 1.15 : 1.0) && s > 0.1 && s < 0.88 && rng.next() < 0.3) {
      lastSub = d;
      side = -side;
      const remain = spec.len - d;
      growLimb(b, rng, prev, {
        az: az + side * rng.range(0.45, 1.15),
        el: el + rng.range(0.05, 0.4) - (spec.depth === 0 ? 0 : 0.1),
        elEnd: rng.range(0.1, 0.8),
        sag: rng.range(0, 0.25),
        len: remain * rng.range(0.4, 0.75) + 0.6,
        order: spec.order + 1, depth: spec.depth + 1,
      }, out);
    }
  }
  out.tips.push(prev);
  out.limbs.push(nodes);
  return nodes;
}

/** A lobed crown: a broad, asymmetric dome unioned with noisy ellipsoids hung on the scaffold. */
interface Lobe { cx: number; cy: number; cz: number; rx: number; ry: number; rz: number }
interface Crown { lobes: Lobe[]; cx: number; cz: number; cy: number; rh: number; rv: number; seed: number; base: number }

/** Signed "depth" inside the crown in roughly metres (positive inside). */
function crownDepth(c: Crown, x: number, y: number, z: number): number {
  const dx = x - c.cx, dz = z - c.cz;
  const az = Math.atan2(dz, dx);
  // Azimuth-dependent radius: the outline is lopsided, not a circle.
  const rh = c.rh * (1 + 0.22 * perlin3(Math.cos(az) * 1.3, Math.sin(az) * 1.3, 0.5, c.seed + 3));
  const dy = (y - c.cy) / c.rv;
  const q = Math.hypot(dx / rh, dz / rh, dy);
  let depth = (1 - q) * Math.min(rh, c.rv);
  for (const l of c.lobes) {
    const lx = (x - l.cx) / l.rx, ly = (y - l.cy) / l.ry, lz = (z - l.cz) / l.rz;
    depth = Math.max(depth, (1 - Math.hypot(lx, ly, lz)) * l.ry);
  }
  // Lumpy boundary: clumps of foliage with clefts between them.
  depth += 1.7 * fbm3(x * 0.17, y * 0.17, z * 0.17, 3, c.seed) + 0.7 * fbm3(x * 0.45, y * 0.45, z * 0.45, 2, c.seed + 9);
  // Crown base: nothing much below the lowest limbs, rising toward the centre less than the edge.
  depth = Math.min(depth, (y - c.base) * 1.5);
  return depth;
}

function crownAccept(c: Crown, rng: Rng, x: number, y: number, z: number): boolean {
  const d = crownDepth(c, x, y, z);
  if (d < 0) return false;
  // Foliage lives in an outer shell; interior points are sparse. Deep clefts make negative space.
  const cleft = fbm3(x * 0.42 + 31, y * 0.42, z * 0.42, 2, c.seed + 5);
  if (cleft < -0.3) return false;
  const shell = d < 1.8 ? 1 : Math.exp(-(d - 1.8) * 0.9);
  // Clumps: branches grow into cloud-like masses of foliage with gaps between them, so the
  // crown reads as lit clumps and shadowed hollows instead of a uniform bush.
  const clump = fbm3(x * 0.26 + 11, y * 0.3, z * 0.26, 3, c.seed + 77);
  const dens = Math.min(1, Math.max(0, (clump + 0.18) / 0.32));
  return rng.next() < shell * dens * dens;
}

export function buildSkeleton(seed: number): Skeleton {
  const rng = new Rng(seed);
  const b = new Builder();
  const out = { tips: [] as number[], limbs: [] as number[][] };

  // --- Trunk: short, massive, leaning a little, sinuous; ends in a crotch.
  const leanAz = rng.range(0, Math.PI * 2), lean = 0.06;
  const trunkH = 3.3;
  let prev = b.add(0, 0, 0, -1, Kind.Trunk, 0);
  const trunk: number[] = [prev];
  const tSeed = rng.int(1 << 20);
  for (let y = 0.2; y <= trunkH + 1e-6; y += 0.2) {
    const wob = 0.18 * (y / trunkH);
    const x = Math.cos(leanAz) * lean * y + wob * perlin3(y * 0.4, tSeed, 0, 3);
    const z = Math.sin(leanAz) * lean * y + wob * perlin3(y * 0.4, tSeed, 9, 3);
    prev = b.add(x, y, z, prev, Kind.Trunk, 0);
    trunk.push(prev);
  }
  const crotch = prev;

  // --- Primary limbs. Two low, long, near-horizontal limbs (the signature open-grown oak
  // look), one mid limb, and three co-dominant stems from the crotch. Azimuths are spread
  // irregularly so the crown is asymmetric.
  const baseAz = rng.range(0, Math.PI * 2);
  const at = (h: number) => trunk[Math.min(trunk.length - 1, Math.round(h / 0.2))]!;
  const specs: Array<[number, LimbSpec]> = [
    [at(2.0), { az: baseAz, el: 0.3, elEnd: 0.75, sag: 0.32, len: 10.5, order: 1, depth: 0 }],
    [at(2.4), { az: baseAz + 2.25 + rng.gauss(0.1), el: 0.36, elEnd: 0.8, sag: 0.3, len: 9.5, order: 1, depth: 0 }],
    [at(2.7), { az: baseAz + 3.9 + rng.gauss(0.1), el: 0.5, elEnd: 0.7, sag: 0.22, len: 9.0, order: 1, depth: 0 }],
    [at(3.0), { az: baseAz + 1.2 + rng.gauss(0.1), el: 0.62, elEnd: 0.65, sag: 0.18, len: 8.5, order: 1, depth: 0 }],
    [crotch, { az: baseAz + 0.5, el: 0.95, elEnd: 0.6, sag: 0.12, len: 9.5, order: 1, depth: 0 }],
    [crotch, { az: baseAz + 2.9, el: 1.0, elEnd: 0.65, sag: 0.1, len: 10.0, order: 1, depth: 0 }],
    [crotch, { az: baseAz + 4.9, el: 1.05, elEnd: 0.7, sag: 0.08, len: 9.0, order: 1, depth: 0 }],
    [crotch, { az: baseAz + 1.8, el: 1.25, elEnd: 0.95, sag: 0.05, len: 8.0, order: 1, depth: 0 }],
  ];
  for (const [from, spec] of specs) growLimb(b, rng, from, spec, out);
  const nScaffold = b.n;

  // --- Crown envelope: a dome over the scaffold plus lobes around the outer limb.
  const lobes: Lobe[] = [];
  let sx = 0, sz = 0, maxTipY = 0;
  for (const t of out.tips) { sx += b.x[t]!; sz += b.z[t]!; maxTipY = Math.max(maxTipY, b.y[t]!); }
  for (const limb of out.limbs) {
    for (let k = Math.floor(limb.length * 0.3); k < limb.length; k += 5) {
      const i = limb[k]!;
      const rad = rng.range(1.8, 3.0);
      lobes.push({ cx: b.x[i]!, cy: b.y[i]! + rad * 0.3, cz: b.z[i]!, rx: rad, ry: rad * rng.range(0.6, 0.85), rz: rad });
    }
  }
  const crown: Crown = {
    lobes, cx: sx / out.tips.length * 0.6, cz: sz / out.tips.length * 0.6, cy: 5.2, rh: 10.5, rv: 8.0,
    seed: rng.int(1 << 20), base: 2.4,
  };
  let minX = -16, maxX = 16, minY = 1.5, maxY = maxTipY + 4, minZ = -16, maxZ = 16;
  const mx: number[] = [], my: number[] = [], mz: number[] = [];
  const target = 30000;
  for (let tries = 0; mx.length < target && tries < target * 60; tries++) {
    const x = rng.range(minX, maxX), y = rng.range(minY, maxY), z = rng.range(minZ, maxZ);
    if (crownAccept(crown, rng, x, y, z)) { mx.push(x); my.push(y); mz.push(z); }
  }

  colonise(b, rng, mx, my, mz, nScaffold, out.tips);

  // --- Buttress roots: flare into the ground.
  const nRoots = 7;
  for (let k = 0; k < nRoots; k++) {
    const az = baseAz + (k + rng.range(-0.3, 0.3)) * (Math.PI * 2 / nRoots);
    let rp = trunk[2]!;
    const len = rng.range(1.2, 2.4);
    let el = -0.25;
    for (let d = STEP; d <= len; d += STEP) {
      el -= 0.04;
      const ce = Math.cos(el);
      rp = b.add(b.x[rp]! + Math.cos(az) * ce * STEP, b.y[rp]! + Math.sin(el) * STEP, b.z[rp]! + Math.sin(az) * ce * STEP, rp, Kind.Root, 1);
      b.r[rp] = 0.3 * Math.pow(1 - d / len, 1.5) + 0.04;
    }
  }

  return finish(b, rng);
}

/** Space colonisation from every eligible node toward the attraction points. */
function colonise(b: Builder, rng: Rng, mx: number[], my: number[], mz: number[], _nScaffold: number, /* CRUCIBLE: unused-param rename */ scaffoldTips: number[]): void {
  const RI = 1.25, DK = 0.38, D = STEP;
  const cell = RI;
  const key = (x: number, y: number, z: number) => (Math.floor(x / cell) + 512) + (Math.floor(y / cell) + 512) * 1024 + (Math.floor(z / cell) + 512) * 1048576;
  const grid = new Map<number, number[]>();
  const insert = (i: number) => {
    const k = key(b.x[i]!, b.y[i]!, b.z[i]!);
    let l = grid.get(k);
    if (!l) grid.set(k, (l = []));
    l.push(i);
  };
  // Only scaffold and colonised nodes sprout; not the trunk below the crown.
  const eligible = (i: number) => b.kind[i] !== Kind.Trunk || b.y[i]! > 2.6;
  for (let i = 0; i < b.n; i++) if (eligible(i)) insert(i);
  let alive = mx.map((_, i) => i);
  const sprouted = new Uint16Array(400000);
  const heading = new Map<number, number[]>();
  // A scaffold limb's end is a growing tip too: colonisation continues it along its heading
  // instead of sprouting a lateral that may leave at a right angle.
  const tipOf = new Uint8Array(400000);
  for (const t of scaffoldTips) {
    tipOf[t] = 1;
    const p = b.parent[t]!;
    const hx = b.x[t]! - b.x[p]!, hy = b.y[t]! - b.y[p]!, hz = b.z[t]! - b.z[p]!, hl = Math.hypot(hx, hy, hz) || 1;
    heading.set(t, [hx / hl, hy / hl, hz / hl]);
  }
  // Lineage direction: where a branch system as a whole is heading. It drifts only a little
  // with each lateral generation, and new growth stays within a cone around it, so chains of
  // laterals overtaking their parents (sympodial growth) zigzag instead of spiralling back.
  const lin = new Map<number, number[]>();
  for (let i = 0; i < b.n; i++) {
    const p = b.parent[i]!;
    if (p < 0) { lin.set(i, [0, 1, 0]); continue; }
    const hx = b.x[i]! - b.x[p]!, hy = b.y[i]! - b.y[p]!, hz = b.z[i]! - b.z[p]!, hl = Math.hypot(hx, hy, hz) || 1;
    lin.set(i, [hx / hl, hy / hl, hz / hl]);
  }
  const LIN_CONE = 1.05;
  for (let iter = 0; iter < 140 && alive.length > 0; iter++) {
    const acc = new Map<number, [number, number, number, number]>();
    const keep: number[] = [];
    for (const m of alive) {
      const x = mx[m]!, y = my[m]!, z = mz[m]!;
      let best = -1, bd = RI * RI, killed = false;
      const cx = Math.floor(x / cell), cy = Math.floor(y / cell), cz = Math.floor(z / cell);
      for (let k = -1; k <= 1 && !killed; k++) for (let j = -1; j <= 1 && !killed; j++) for (let i = -1; i <= 1; i++) {
        const l = grid.get((cx + i + 512) + (cy + j + 512) * 1024 + (cz + k + 512) * 1048576);
        if (!l) continue;
        for (const n of l) {
          const dx = x - b.x[n]!, dy = y - b.y[n]!, dz = z - b.z[n]!;
          const d = dx * dx + dy * dy + dz * dz;
          if (d < DK * DK) { killed = true; break; }
          if (d < bd) { bd = d; best = n; }
        }
        if (killed) break;
      }
      if (killed) continue;
      keep.push(m);
      if (best < 0) continue;
      const dx = x - b.x[best]!, dy = y - b.y[best]!, dz = z - b.z[best]!;
      const inv = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz);
      let a = acc.get(best);
      if (!a) acc.set(best, (a = [0, 0, 0, 0]));
      a[0] += dx * inv; a[1] += dy * inv; a[2] += dz * inv; a[3]++;
    }
    alive = keep;
    let grew = 0;
    for (const [n, a] of acc) {
      // Thick wood sprouts rarely (apical control); each node sprouts at most a few times.
      if (sprouted[n]! >= 3) continue;
      if (b.kind[n] !== Kind.Colonised && rng.next() < 0.55) continue;
      let dx = a[0] / a[3], dy = a[1] / a[3], dz = a[2] / a[3];
      dy += 0.1;
      dx += rng.gauss(0.18); dy += rng.gauss(0.12); dz += rng.gauss(0.18);
      const l0 = Math.hypot(dx, dy, dz) || 1;
      dx /= l0; dy /= l0; dz /= l0;
      // A growing tip turns gradually and never strays far from the heading its shoot started
      // with (no hooks or orbits around a lone attraction point). A lateral leaves its parent
      // at no more than ~50 degrees.
      const p = b.parent[n]!;
      const isTip = sprouted[n] === 0 && (b.kind[n] === Kind.Colonised || tipOf[n] === 1);
      if (p >= 0) {
        let px = b.x[n]! - b.x[p]!, py = b.y[n]! - b.y[p]!, pz = b.z[n]! - b.z[p]!;
        const pl = Math.hypot(px, py, pz) || 1;
        px /= pl; py /= pl; pz /= pl;
        [dx, dy, dz] = cone(dx, dy, dz, px, py, pz, isTip ? 0.3 : 0.85);
        // ...and a lateral leaves at 25 degrees at least: a near-parallel sibling runs fused
        // against its parent for metres, reading as one fat creased branch.
        if (!isTip) [dx, dy, dz] = awayFrom(dx, dy, dz, px, py, pz, 0.45, rng);
        const L = lin.get(n)!;
        [dx, dy, dz] = cone(dx, dy, dz, L[0]!, L[1]!, L[2]!, LIN_CONE);
        if (isTip && heading.has(n)) {
          const h = heading.get(n)!;
          if (h[0]! * dx + h[1]! * dy + h[2]! * dz < 0.5) continue;
        }
      }
      // Shoots may droop, but not dive after attraction points far below them (that read as
      // branches turning to head for the ground): compress steep descents softly.
      if (dy < -0.25) {
        const h = Math.hypot(dx, dz);
        if (h < 1e-6) continue;
        const ny = -0.25 + (dy + 0.25) * 0.45;
        const s = Math.sqrt(1 - ny * ny) / h;
        dx *= s; dz *= s; dy = ny;
      }
      const l = Math.hypot(dx, dy, dz) || 1;
      const order = isTip ? b.order[n]! : b.order[n]! + 1;
      const c = b.add(b.x[n]! + dx / l * D, b.y[n]! + dy / l * D, b.z[n]! + dz / l * D, n, Kind.Colonised, order);
      sprouted[n]!++;
      heading.set(c, isTip && heading.has(n) ? heading.get(n)! : [dx / l, dy / l, dz / l]);
      const L = lin.get(n)!;
      if (isTip) lin.set(c, L);
      else {
        const qx = L[0]! * 0.75 + dx / l * 0.25, qy = L[1]! * 0.75 + dy / l * 0.25, qz = L[2]! * 0.75 + dz / l * 0.25, ql = Math.hypot(qx, qy, qz) || 1;
        lin.set(c, [qx / ql, qy / ql, qz / ql]);
      }
      insert(c);
      grew++;
    }
    if (grew === 0) break;
  }
}

/** Direction d (unit) clamped onto the cone of half-angle `ang` around axis a (unit). */
function cone(dx: number, dy: number, dz: number, ax: number, ay: number, az: number, ang: number): [number, number, number] {
  const c = ax * dx + ay * dy + az * dz;
  if (c >= Math.cos(ang)) return [dx, dy, dz];
  let ox = dx - ax * c, oy = dy - ay * c, oz = dz - az * c;
  const ol = Math.hypot(ox, oy, oz);
  if (ol < 1e-6) return [ax, ay, az];
  ox /= ol; oy /= ol; oz /= ol;
  const cs = Math.cos(ang), sn = Math.sin(ang);
  return [ax * cs + ox * sn, ay * cs + oy * sn, az * cs + oz * sn];
}

/** Direction d (unit) pushed out to at least angle `ang` from axis a (unit). */
function awayFrom(dx: number, dy: number, dz: number, ax: number, ay: number, az: number, ang: number, rng: Rng): [number, number, number] {
  const c = ax * dx + ay * dy + az * dz;
  if (c <= Math.cos(ang)) return [dx, dy, dz];
  let ox = dx - ax * c, oy = dy - ay * c, oz = dz - az * c;
  let ol = Math.hypot(ox, oy, oz);
  if (ol < 1e-4) {
    const t = Math.abs(ay) < 0.9 ? [az, 0, -ax] : [0, -az, ay];
    const q = rng.range(0, Math.PI * 2), tl = Math.hypot(t[0]!, t[1]!, t[2]!);
    const ux = t[0]! / tl, uy = t[1]! / tl, uz = t[2]! / tl;
    const vx = ay * uz - az * uy, vy = az * ux - ax * uz, vz = ax * uy - ay * ux;
    ox = ux * Math.cos(q) + vx * Math.sin(q); oy = uy * Math.cos(q) + vy * Math.sin(q); oz = uz * Math.cos(q) + vz * Math.sin(q);
    ol = 1;
  }
  ox /= ol; oy /= ol; oz /= ol;
  const cs = Math.cos(ang), sn = Math.sin(ang);
  return [ax * cs + ox * sn, ay * cs + oy * sn, az * cs + oz * sn];
}

function finish(b: Builder, rng: Rng, pruned = false): Skeleton {
  const n = b.n;
  const sk: Skeleton = {
    n,
    x: Float64Array.from(b.x), y: Float64Array.from(b.y), z: Float64Array.from(b.z),
    r: Float64Array.from(b.r), parent: Int32Array.from(b.parent), kind: Uint8Array.from(b.kind),
    order: Uint8Array.from(b.order), arc: new Float64Array(n), sarc: new Float64Array(n), main: new Int32Array(n).fill(-1),
    children: Array.from({ length: n }, () => []), twist: new Float64Array(n),
  };
  for (let i = 1; i < n; i++) sk.children[sk.parent[i]!]!.push(i);

  // Pipe model radii (children are always created after parents, so a reverse sweep works):
  // r^E = sum of children's r^E, plus a little additive wood per node (secondary thickening).
  // E is solved so the trunk at breast height has the girth of a mature open-grown oak.
  const TIP = 0.0065, TRUNK_R = 0.6;
  let breast = 0;
  while (sk.kind[breast + 1] === Kind.Trunk && sk.y[breast]! < 1.3) breast++;
  const acc = new Float64Array(n);
  const radii = (E: number) => {
    acc.fill(0);
    for (let i = n - 1; i >= 0; i--) {
      if (sk.kind[i] === Kind.Root) continue;
      const r = acc[i] === 0 ? TIP : Math.pow(acc[i]!, 1 / E);
      sk.r[i] = r + 0.00025;
      const p = sk.parent[i]!;
      if (p >= 0) acc[p] = acc[p]! + Math.pow(sk.r[i]!, E);
    }
    return sk.r[breast]!;
  };
  let lo = 1.8, hi = 3.2;
  for (let it = 0; it < 30; it++) { const mid = (lo + hi) / 2; if (radii(mid) > TRUNK_R) lo = mid; else hi = mid; }
  radii((lo + hi) / 2);
  // Prune whisker shoots straight off thick wood (they read as pins stuck in the bark).
  if (!pruned) {
    const dead = new Uint8Array(n);
    for (let i = 1; i < n; i++) {
      const p = sk.parent[i]!;
      if (dead[p]) { dead[i] = 1; continue; }
      if (sk.kind[i] === Kind.Colonised && sk.r[p]! > 0.09 && sk.r[i]! < sk.r[p]! * 0.12) dead[i] = 1;
    }
    const remap = new Int32Array(n).fill(-1);
    const nb = new Builder();
    for (let i = 0; i < n; i++) {
      if (dead[i]) continue;
      remap[i] = nb.add(b.x[i]!, b.y[i]!, b.z[i]!, i === 0 ? -1 : remap[sk.parent[i]!]!, b.kind[i]!, b.order[i]!, b.r[i]!);
    }
    return finish(nb, rng, true);
  }
  // Main child: the thickest; the rest start lateral branches.
  for (let i = 0; i < n; i++) {
    let best = -1, br = -1;
    for (const c of sk.children[i]!) if (sk.kind[c] !== Kind.Root && sk.r[c]! > br) { br = sk.r[c]!; best = c; }
    sk.main[i] = best;
  }

  // The pipe model drops a branch's radius in one step at every fork (a 6 cm step on the
  // trunk). Real wood tapers smoothly through a fork, and a stepped capsule chain carves a
  // crease ring where the wider segment's end sphere meets the narrower cone. Smooth the
  // radius along each main-child chain (neighbours on the same chain only; tips stay put).
  for (let it = 0; it < 12; it++) {
    const nr = Float64Array.from(sk.r);
    for (let i = 0; i < n; i++) {
      if (sk.kind[i] === Kind.Root || sk.r[i]! < 0.015) continue;
      const p = sk.parent[i]!, m = sk.main[i]!;
      if (p < 0 || m < 0 || sk.main[p] !== i) continue;
      nr[i] = 0.5 * sk.r[i]! + 0.25 * (sk.r[p]! + sk.r[m]!);
    }
    sk.r = nr;
  }
  // Smooth the colonised wood (space colonisation zigzags at the step scale).
  for (let it = 0; it < 2; it++) {
    const nx = Float64Array.from(sk.x), ny = Float64Array.from(sk.y), nz = Float64Array.from(sk.z);
    for (let i = 0; i < n; i++) {
      if (sk.kind[i] !== Kind.Colonised) continue;
      const p = sk.parent[i]!, m = sk.main[i]!;
      if (m < 0) continue;
      nx[i] = 0.5 * sk.x[i]! + 0.25 * (sk.x[p]! + sk.x[m]!);
      ny[i] = 0.5 * sk.y[i]! + 0.25 * (sk.y[p]! + sk.y[m]!);
      nz[i] = 0.5 * sk.z[i]! + 0.25 * (sk.z[p]! + sk.z[m]!);
    }
    sk.x = nx; sk.y = ny; sk.z = nz;
  }

  // Crookedness: oak shoots zigzag at bud spacing; offset thin colonised wood by a noise
  // field sampled along each node's arclength (continuous along a branch).
  {
    const arc0 = new Float64Array(n);
    for (let i = 1; i < n; i++) { const p = sk.parent[i]!; arc0[i] = arc0[p]! + 0.22; }
    for (let i = 0; i < n; i++) {
      if (sk.kind[i] !== Kind.Colonised) continue;
      const w = 0.055 * Math.max(0, 1 - sk.r[i]! / 0.08);
      const a = arc0[i]! * 2.2, o = (i % 997) * 0.0;
      sk.x[i] = sk.x[i]! + w * perlin3(a, 0.5 + o, sk.order[i]! * 3.1, 501);
      sk.y[i] = sk.y[i]! + w * 0.6 * perlin3(a, 7.5, sk.order[i]! * 3.1, 502);
      sk.z[i] = sk.z[i]! + w * perlin3(a, 13.5, sk.order[i]! * 3.1, 503);
    }
  }
  // Limit the turn at each node of a branch: growth steering plus the crookedness above can
  // add up to 60 degrees per 22 cm node, which swept as a smooth curve reads as a pigtail.
  // The rest of the branch (with everything on it) is rotated rigidly about the node.
  {
    const MAX = (30 * Math.PI) / 180;
    const sub: number[] = [];
    for (let i = 0; i < n; i++) {
      const p = sk.parent[i]!;
      if (p < 0 || sk.kind[i] === Kind.Root || sk.main[p] !== i) continue;
      const g = sk.parent[p]!;
      if (g < 0) continue;
      const ax = sk.x[p]! - sk.x[g]!, ay = sk.y[p]! - sk.y[g]!, az = sk.z[p]! - sk.z[g]!;
      const bx = sk.x[i]! - sk.x[p]!, by = sk.y[i]! - sk.y[p]!, bz = sk.z[i]! - sk.z[p]!;
      const la = Math.hypot(ax, ay, az), lb = Math.hypot(bx, by, bz);
      if (la < 1e-6 || lb < 1e-6) continue;
      const ang = Math.acos(Math.max(-1, Math.min(1, (ax * bx + ay * by + az * bz) / (la * lb))));
      if (ang <= MAX) continue;
      // Rotation about axis a x b through the node p, by -(ang - MAX) (Rodrigues).
      let kx = ay * bz - az * by, ky = az * bx - ax * bz, kz = ax * by - ay * bx;
      const kl = Math.hypot(kx, ky, kz);
      if (kl < 1e-9) continue;
      kx /= kl; ky /= kl; kz /= kl;
      const th = -(ang - MAX), c = Math.cos(th), sn = Math.sin(th);
      sub.length = 0; sub.push(i);
      for (let q = 0; q < sub.length; q++) for (const ch of sk.children[sub[q]!]!) sub.push(ch);
      const px = sk.x[p]!, py = sk.y[p]!, pz = sk.z[p]!;
      for (const j of sub) {
        const vx = sk.x[j]! - px, vy = sk.y[j]! - py, vz = sk.z[j]! - pz;
        const d = kx * vx + ky * vy + kz * vz;
        const cx = ky * vz - kz * vy, cy = kz * vx - kx * vz, cz = kx * vy - ky * vx;
        sk.x[j] = px + vx * c + cx * sn + kx * d * (1 - c);
        sk.y[j] = py + vy * c + cy * sn + ky * d * (1 - c);
        sk.z[j] = pz + vz * c + cz * sn + kz * d * (1 - c);
      }
    }
  }
  // Arclength along chains and per-branch grain twist.
  for (let i = 0; i < n; i++) {
    const p = sk.parent[i]!;
    if (p < 0) { sk.twist[i] = rng.gauss(0.15); continue; }
    const len = Math.hypot(sk.x[i]! - sk.x[p]!, sk.y[i]! - sk.y[p]!, sk.z[i]! - sk.z[p]!);
    sk.arc[i] = sk.arc[p]! + len;
    sk.sarc[i] = sk.sarc[p]! + len / barkCell(0.5 * (sk.r[i]! + sk.r[p]!));
    sk.twist[i] = sk.main[p] === i ? sk.twist[p]! : rng.gauss(0.25);
  }
  return sk;
}

/** Bark plate scale (metres per Worley cell) by branch radius. */
export function barkCell(r: number): number { return 0.028 + 0.05 * Math.sqrt(Math.max(r, 0)); }
