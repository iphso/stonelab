// Meshes for solids of revolution about the vertical axis. World convention: metres,
// Y up, a meridional point (R, Z) at azimuth phi sits at (R cos phi, Z, R sin phi).
//
// A revolved region is drawn as
//   - its lateral surfaces: every boundary loop swept a full turn (cut-away wedges are
//     clipped per pixel, so moving a cut never rebuilds a mesh), and
//   - a cap: the 2D triangulation of the region, placed on any meridional plane by the
//     renderer, which closes the solid where a wedge cuts it.

import { triangulateStarRegion, type Loop, type Region2D } from "./profile.js";

export interface SurfaceMesh {
  positions: Float32Array; // xyz
  normals: Float32Array; // xyz
  indices: Uint32Array;
}

export interface CapMesh {
  /** Flat [R, Z, ...] in world units. */
  points: Float32Array;
  indices: Uint32Array;
  /** Region boundary as a line list, flat [R, Z, R, Z, ...]. */
  outline: Float32Array;
}

export interface RevolveOptions {
  /** Toroidal segments for a full turn. */
  segments?: number;
  /** Profile turns sharper than this (radians) get split normals (a crisp edge). */
  creaseAngle?: number;
  /** Scale from model units to world units (e.g. 0.01 for cm -> m). */
  scale?: number;
}

/** Profile of one loop: vertices (with normals) and the edges joining them. */
function profile(loop: Loop, outward: boolean, crease: number, scale: number) {
  const n = loop.length / 2;
  const sign = outward ? 1 : -1;
  const en: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const dx = loop[2 * j]! - loop[2 * i]!, dz = loop[2 * j + 1]! - loop[2 * i + 1]!;
    const len = Math.hypot(dx, dz) || 1;
    en.push([(sign * dz) / len, (-sign * dx) / len]);
  }
  const pr: number[] = [], pz: number[] = [], nr: number[] = [], nz: number[] = [];
  // start/end profile-vertex index of each edge
  const startOf: number[] = new Array(n), endOf: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const prev = en[(i - 1 + n) % n]!, next = en[i]!;
    const r = loop[2 * i]! * scale, z = loop[2 * i + 1]! * scale;
    const turn = Math.acos(Math.max(-1, Math.min(1, prev[0] * next[0] + prev[1] * next[1])));
    if (turn > crease) {
      pr.push(r, r); pz.push(z, z);
      nr.push(prev[0], next[0]); nz.push(prev[1], next[1]);
      endOf[(i - 1 + n) % n] = pr.length - 2;
      startOf[i] = pr.length - 1;
    } else {
      const sr = prev[0] + next[0], sz = prev[1] + next[1], l = Math.hypot(sr, sz) || 1;
      pr.push(r); pz.push(z); nr.push(sr / l); nz.push(sz / l);
      endOf[(i - 1 + n) % n] = pr.length - 1;
      startOf[i] = pr.length - 1;
    }
  }
  const edges: [number, number][] = [];
  for (let i = 0; i < n; i++) edges.push([startOf[i]!, endOf[i]!]);
  return { pr, pz, nr, nz, edges };
}

/** Sweeps the region's boundary loops a full turn: the outer loop faces out, holes face
 * into the hole. Triangles are wound counter-clockwise seen from the side the normal
 * points to. */
export function revolveRegion(region: Region2D, options: RevolveOptions = {}): SurfaceMesh {
  const segs = options.segments ?? 256;
  const crease = options.creaseAngle ?? (30 * Math.PI) / 180;
  const scale = options.scale ?? 1;
  const pos: number[] = [], nor: number[] = [], idx: number[] = [];
  const cos: number[] = [], sin: number[] = [];
  for (let j = 0; j <= segs; j++) {
    const phi = (2 * Math.PI * j) / segs;
    cos.push(Math.cos(phi)); sin.push(Math.sin(phi));
  }
  const loops: [Loop, boolean][] = [[region.outer, true], ...region.holes.map((h): [Loop, boolean] => [h, false])];
  for (const [loop, outward] of loops) {
    const p = profile(loop, outward, crease, scale);
    const base = pos.length / 3;
    const m = p.pr.length;
    for (let j = 0; j <= segs; j++) {
      for (let k = 0; k < m; k++) {
        pos.push(p.pr[k]! * cos[j]!, p.pz[k]!, p.pr[k]! * sin[j]!);
        nor.push(p.nr[k]! * cos[j]!, p.nz[k]!, p.nr[k]! * sin[j]!);
      }
    }
    for (const [a, b] of p.edges) {
      for (let j = 0; j < segs; j++) {
        const a0 = base + j * m + a, b0 = base + j * m + b, a1 = a0 + m, b1 = b0 + m;
        pushOriented(idx, pos, nor, a0, b0, a1);
        pushOriented(idx, pos, nor, b0, b1, a1);
      }
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(nor), indices: new Uint32Array(idx) };
}

function pushOriented(idx: number[], pos: number[], nor: number[], a: number, b: number, c: number): void {
  const ax = pos[3 * a]!, ay = pos[3 * a + 1]!, az = pos[3 * a + 2]!;
  const ux = pos[3 * b]! - ax, uy = pos[3 * b + 1]! - ay, uz = pos[3 * b + 2]! - az;
  const vx = pos[3 * c]! - ax, vy = pos[3 * c + 1]! - ay, vz = pos[3 * c + 2]! - az;
  const gx = uy * vz - uz * vy, gy = uz * vx - ux * vz, gz = ux * vy - uy * vx;
  const sx = nor[3 * a]! + nor[3 * b]! + nor[3 * c]!, sy = nor[3 * a + 1]! + nor[3 * b + 1]! + nor[3 * c + 1]!, sz = nor[3 * a + 2]! + nor[3 * b + 2]! + nor[3 * c + 2]!;
  if (gx * sx + gy * sy + gz * sz >= 0) idx.push(a, b, c);
  else idx.push(a, c, b);
}

/** The region's cross-section, triangulated about a centre it is star-shaped around. */
export function capRegion(region: Region2D, center: readonly [number, number], options: { scale?: number; minSegments?: number } = {}): CapMesh {
  const scale = options.scale ?? 1;
  const tri = triangulateStarRegion(region, center[0], center[1], options.minSegments ?? 64);
  const outline: number[] = [];
  for (const loop of [region.outer, ...region.holes]) {
    const n = loop.length / 2;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      outline.push(loop[2 * i]! * scale, loop[2 * i + 1]! * scale, loop[2 * j]! * scale, loop[2 * j + 1]! * scale);
    }
  }
  return { points: Float32Array.from(tri.points, (v) => v * scale), indices: tri.indices, outline: new Float32Array(outline) };
}
