/**
 * The coarse "tail" of GridPoissonSolver's multigrid hierarchy, run by ONE workgroup.
 *
 * Why: the solve is launch-bound. Every dispatch costs a few microseconds of launch and
 * barrier overhead however little work it does, and the coarse levels do almost none -- on
 * Tide's dam-break grid the three coarsest levels hold 240 cells yet cost ~30 of the ~51
 * dispatches in each V-cycle (16 of them Jacobi sweeps over the 4-cell coarsest grid).
 *
 * How: every level from the first small one down is packed into shared buffers (each vector
 * is all tail levels back to back; `TailLevel` holds the offsets), and a single workgroup of
 * TAIL_WG threads walks the same steps the per-level dispatches would, with a storage
 * barrier between steps instead of a dispatch boundary. The arithmetic is the per-level
 * kernels' arithmetic, step for step (the GPU tests compare against poisson-reference.ts).
 *
 * Two kernels: `tailSetupSource` rebuilds the tail's hierarchy (flags, beta, inverse
 * diagonal) once per solve, `tailVCycleSource` is the V-cycle below the last per-level
 * dispatch. Each fits in 7 storage bindings.
 */
import type { Dims, Periodic } from "./poisson-reference.js";

export const TAIL_WG = 256;

export interface TailLevel {
  dims: Dims;
  numCells: number;
  numFaces: number;
  /** Offset of this level's cells in the packed cell vectors. */
  cellOffset: number;
  /** Offset of this level's faces in the packed beta. */
  faceOffset: number;
  /** Level-local offsets of the v and w faces (u faces start at 0). */
  offV: number;
  offW: number;
}

/** Packs levels back to back: cell and face offsets per level, and the totals. */
export function packTail(dims: Dims[]): { levels: TailLevel[]; totalCells: number; totalFaces: number } {
  let cellOffset = 0;
  let faceOffset = 0;
  const levels = dims.map((d) => {
    const nu = (d[0] + 1) * d[1] * d[2];
    const nv = d[0] * (d[1] + 1) * d[2];
    const nw = d[0] * d[1] * (d[2] + 1);
    const level: TailLevel = { dims: d, numCells: d[0] * d[1] * d[2], numFaces: nu + nv + nw, cellOffset, faceOffset, offV: nu, offW: nu + nv };
    cellOffset += level.numCells;
    faceOffset += level.numFaces;
    return level;
  });
  return { levels, totalCells: cellOffset, totalFaces: faceOffset };
}

/** The level table, dynamically indexed by the kernels' level loops (so the kernel's size
 * doesn't grow with the level count -- a fully unrolled version took the shader compiler
 * over ten seconds on Tide's grid). */
function levelTable(levels: TailLevel[]): string {
  const entries = levels.map((l) => `Lv(vec3i(${l.dims[0]}, ${l.dims[1]}, ${l.dims[2]}), ${l.cellOffset}u, ${l.faceOffset}u, ${l.offV}u, ${l.offW}u, ${l.numCells}u, ${l.numFaces}u)`);
  return `const NUM_LEVELS: u32 = ${levels.length}u;
var<private> LEVELS: array<Lv, ${levels.length}> = array<Lv, ${levels.length}>(
  ${entries.join(",\n  ")}
);`;
}

/** The shared helpers; with periodic axes, cell and face coordinates wrap along them (as
 * poisson.ts's levelWgsl). Without, exactly the original code. */
function common(periodic?: Periodic): string {
  if (!periodic || !periodic.some(Boolean)) return COMMON;
  const per = `vec3<bool>(${periodic.map(String).join(", ")})`;
  return COMMON.replace("fn faceIdx(l: Lv, axis: u32, c: vec3i) -> u32 {", `const PER = ${per};
fn wrapc(l: Lv, c: vec3i) -> vec3i { return select(c, ((c % l.d) + l.d) % l.d, PER); }
fn faceIdx(l: Lv, axis: u32, c0: vec3i) -> u32 {
  let c = wrapc(l, c0);`)
    .replace("return all(c >= vec3i(0)) && all(c < faceDims(l, axis));", "return all((c >= vec3i(0)) | PER) && all((c < faceDims(l, axis)) | PER);")
    .replace("fn inRange(l: Lv, c: vec3i) -> bool {\n  return all(c >= vec3i(0)) && all(c < l.d);", "fn inRange(l: Lv, c: vec3i) -> bool {\n  return all((c >= vec3i(0)) | PER) && all((c < l.d) | PER);")
    .replace("fn cellIdx(l: Lv, c: vec3i) -> u32 {\n  return l.coff", "fn cellIdx(l: Lv, c0: vec3i) -> u32 {\n  let c = wrapc(l, c0);\n  return l.coff");
}

const COMMON = /* wgsl */ `
struct Lv { d: vec3i, coff: u32, foff: u32, offV: u32, offW: u32, numCells: u32, numFaces: u32 };

fn faceDims(l: Lv, axis: u32) -> vec3i {
  var d = l.d;
  d[axis] = d[axis] + 1;
  return d;
}
fn faceIdx(l: Lv, axis: u32, c: vec3i) -> u32 {
  let d = faceDims(l, axis);
  var off = 0u;
  if (axis == 1u) { off = l.offV; } else if (axis == 2u) { off = l.offW; }
  return l.foff + off + u32(c.x + d.x * (c.y + d.y * c.z));
}
fn faceInRange(l: Lv, axis: u32, c: vec3i) -> bool {
  return all(c >= vec3i(0)) && all(c < faceDims(l, axis));
}
fn inRange(l: Lv, c: vec3i) -> bool {
  return all(c >= vec3i(0)) && all(c < l.d);
}
fn cellIdx(l: Lv, c: vec3i) -> u32 {
  return l.coff + u32(c.x + l.d.x * (c.y + l.d.y * c.z));
}
fn coords(l: Lv, i: u32) -> vec3i {
  let d = vec3u(l.d);
  return vec3i(i32(i % d.x), i32((i / d.x) % d.y), i32(i / (d.x * d.y)));
}
fn isUnknown(l: Lv, c: vec3i) -> bool {
  return (flags[cellIdx(l, c)] & 1u) != 0u;
}
`;

export function tailSetupSource(levels: TailLevel[], wg: number = TAIL_WG, periodic?: Periodic): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> flags: array<u32>;
@group(0) @binding(1) var<storage, read_write> beta: array<f32>;
@group(0) @binding(2) var<storage, read_write> invDiag: array<f32>;
${common(periodic)}
${levelTable(levels)}

fn buildInvDiag(t: u32, L: Lv) {
  for (var i = t; i < L.numCells; i = i + ${wg}u) {
    let c = coords(L, i);
    var diag = 0.0;
    for (var n = 0u; n < 6u; n = n + 1u) {
      let axis = n / 2u;
      var fc = c;
      if ((n & 1u) == 1u) { fc[axis] = fc[axis] + 1; }
      diag = diag + beta[faceIdx(L, axis, fc)];
    }
    invDiag[cellIdx(L, c)] = select(0.0, select(0.0, 1.0 / diag, diag > 0.0), isUnknown(L, c));
  }
}

@compute @workgroup_size(${wg})
fn main(@builtin(local_invocation_index) t: u32) {
  buildInvDiag(t, LEVELS[0]);
  storageBarrier();
  for (var l = 1u; l < NUM_LEVELS; l = l + 1u) {
    let F = LEVELS[l - 1u];
    let C = LEVELS[l];
    // Flags: any unknown child. Beta: mean of the (up to) four fine faces tiling each coarse
    // face. Independent of each other, so one step.
    for (var i = t; i < C.numCells; i = i + ${wg}u) {
      let cc = coords(C, i);
      var anyUnknown = 0u;
      for (var n = 0u; n < 8u; n = n + 1u) {
        let fc = 2 * cc + vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
        if (inRange(F, fc)) { anyUnknown = anyUnknown | (flags[cellIdx(F, fc)] & 1u); }
      }
      flags[cellIdx(C, cc)] = anyUnknown;
    }
    for (var i = t; i < C.numFaces; i = i + ${wg}u) {
      var axis = 0u;
      var local = i;
      if (i >= C.offW) { axis = 2u; local = i - C.offW; } else if (i >= C.offV) { axis = 1u; local = i - C.offV; }
      let d = vec3u(faceDims(C, axis));
      let cc = vec3i(i32(local % d.x), i32((local / d.x) % d.y), i32(local / (d.x * d.y)));
      let a1 = (axis + 1u) % 3u;
      let a2 = (axis + 2u) % 3u;
      var sum = 0.0;
      for (var n = 0u; n < 4u; n = n + 1u) {
        var f = 2 * cc;
        f[a1] = f[a1] + i32(n & 1u);
        f[a2] = f[a2] + i32((n >> 1u) & 1u);
        if (faceInRange(F, axis, f)) { sum = sum + beta[faceIdx(F, axis, f)]; }
      }
      beta[C.foff + i] = 0.25 * sum;
    }
    storageBarrier();
    buildInvDiag(t, C);
    storageBarrier();
  }
}`;
}

/** `control`: WGSL defining `fn solveConverged() -> bool` (a uniform condition); the kernel
 * returns at once when it holds. */
export function tailVCycleSource(levels: TailLevel[], omega: number, coarsestSweeps: number, control = "", wg: number = TAIL_WG, periodic?: Periodic): string {
  const w = omega.toFixed(8);
  // Same order as GridPoissonSolver.vCycle's per-level dispatches (and poisson-reference.ts).
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> flags: array<u32>;
@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> invDiag: array<f32>;
@group(0) @binding(3) var<storage, read_write> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> xa: array<f32>;
@group(0) @binding(5) var<storage, read_write> xb: array<f32>;
@group(0) @binding(6) var<storage, read_write> r: array<f32>;
${common(periodic)}
${levelTable(levels)}
${applySource("xa")}
${applySource("xb")}

fn fromZero(t: u32, L: Lv) {
  for (var i = t; i < L.numCells; i = i + ${wg}u) {
    let c = coords(L, i);
    let g = cellIdx(L, c);
    xa[g] = select(0.0, ${w} * invDiag[g] * b[g], isUnknown(L, c));
  }
}
fn smoothAB(t: u32, L: Lv) {
  for (var i = t; i < L.numCells; i = i + ${wg}u) {
    let c = coords(L, i);
    let g = cellIdx(L, c);
    xb[g] = select(0.0, xa[g] + ${w} * invDiag[g] * (b[g] - apply_xa(L, c)), isUnknown(L, c));
  }
}
fn smoothBA(t: u32, L: Lv) {
  for (var i = t; i < L.numCells; i = i + ${wg}u) {
    let c = coords(L, i);
    let g = cellIdx(L, c);
    xa[g] = select(0.0, xb[g] + ${w} * invDiag[g] * (b[g] - apply_xb(L, c)), isUnknown(L, c));
  }
}
fn residual(t: u32, L: Lv) {
  for (var i = t; i < L.numCells; i = i + ${wg}u) {
    let c = coords(L, i);
    let g = cellIdx(L, c);
    r[g] = select(0.0, b[g] - apply_xb(L, c), isUnknown(L, c));
  }
}
fn restrictTo(t: u32, F: Lv, C: Lv) {
  for (var i = t; i < C.numCells; i = i + ${wg}u) {
    let cc = coords(C, i);
    var sum = 0.0;
    for (var n = 0u; n < 8u; n = n + 1u) {
      let fc = 2 * cc + vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
      if (inRange(F, fc) && isUnknown(F, fc)) { sum = sum + r[cellIdx(F, fc)]; }
    }
    b[cellIdx(C, cc)] = 0.5 * sum;
  }
}
fn prolongFrom(t: u32, F: Lv, C: Lv) {
  for (var i = t; i < F.numCells; i = i + ${wg}u) {
    let fc = coords(F, i);
    if (!isUnknown(F, fc)) { continue; }
    let g = cellIdx(F, fc);
    xb[g] = xb[g] + xb[cellIdx(C, fc / 2)];
  }
}

${control}
@compute @workgroup_size(${wg})
fn main(@builtin(local_invocation_index) t: u32) {
${control ? "  if (solveConverged()) { return; }" : ""}
  let last = NUM_LEVELS - 1u;
  for (var l = 0u; l < last; l = l + 1u) {
    fromZero(t, LEVELS[l]);
    storageBarrier();
    smoothAB(t, LEVELS[l]);
    storageBarrier();
    residual(t, LEVELS[l]);
    storageBarrier();
    restrictTo(t, LEVELS[l], LEVELS[l + 1u]);
    storageBarrier();
  }
  // Coarsest: from zero into xa, then an odd number of ping-pong sweeps ends in xb.
  fromZero(t, LEVELS[last]);
  storageBarrier();
  for (var s = 1u; s < ${coarsestSweeps}u; s = s + 1u) {
    if ((s & 1u) == 1u) { smoothAB(t, LEVELS[last]); } else { smoothBA(t, LEVELS[last]); }
    storageBarrier();
  }
  for (var l = last; l > 0u; l = l - 1u) {
    prolongFrom(t, LEVELS[l - 1u], LEVELS[l]);
    storageBarrier();
    smoothBA(t, LEVELS[l - 1u]);
    storageBarrier();
    smoothAB(t, LEVELS[l - 1u]);
    storageBarrier();
  }
}`;
}

function applySource(src: "xa" | "xb"): string {
  return /* wgsl */ `
fn apply_${src}(l: Lv, c: vec3i) -> f32 {
  let xc = ${src}[cellIdx(l, c)];
  var ax = 0.0;
  for (var n = 0u; n < 6u; n = n + 1u) {
    let axis = n / 2u;
    let up = (n & 1u) == 1u;
    var fc = c;
    if (up) { fc[axis] = fc[axis] + 1; }
    let bf = beta[faceIdx(l, axis, fc)];
    if (bf == 0.0) { continue; }
    var nc = c;
    nc[axis] = nc[axis] + select(-1, 1, up);
    var xn = 0.0;
    if (inRange(l, nc) && isUnknown(l, nc)) { xn = ${src}[cellIdx(l, nc)]; }
    ax = ax + bf * (xc - xn);
  }
  return ax;
}`;
}
