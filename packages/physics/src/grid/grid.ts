// A uniform 3D grid with a MAC (staggered) velocity -- the layout every Crucible grid solver
// shares, and the one webgpu-compute-kit's GridPoissonSolver expects for its face
// coefficients: cells i + nx*(j + ny*k); faces packed u, then v, then w, each axis with one
// extra layer along itself ((nx+1)*ny*nz u faces, ...).
//
// Positions in WGSL are in cell units: cell (i,j,k)'s centre is (i+0.5, j+0.5, k+0.5), the u
// face (i,j,k) sits at (i, j+0.5, k+0.5). y is up.

export type Dims = readonly [number, number, number];

export class Grid {
  readonly cells: number;
  /** Face counts per axis, and their offsets in the packed face buffer. */
  readonly faceCounts: readonly [number, number, number];
  readonly faceOffsets: readonly [number, number, number];
  readonly faces: number;

  constructor(
    readonly dims: Dims,
    /** Cell size in metres. */
    readonly dx: number,
  ) {
    const [nx, ny, nz] = dims;
    this.cells = nx * ny * nz;
    this.faceCounts = [(nx + 1) * ny * nz, nx * (ny + 1) * nz, nx * ny * (nz + 1)];
    this.faceOffsets = [0, this.faceCounts[0], this.faceCounts[0] + this.faceCounts[1]];
    this.faces = this.faceCounts[0] + this.faceCounts[1] + this.faceCounts[2];
  }

  /** World-space size of the box (m); its min corner is the origin. */
  get size(): [number, number, number] {
    return [this.dims[0] * this.dx, this.dims[1] * this.dx, this.dims[2] * this.dx];
  }

  cellIndex(i: number, j: number, k: number): number {
    return i + this.dims[0] * (j + this.dims[1] * k);
  }

  faceIndex(axis: 0 | 1 | 2, i: number, j: number, k: number): number {
    const fd = [this.dims[0], this.dims[1], this.dims[2]];
    fd[axis]! += 1;
    return this.faceOffsets[axis] + i + fd[0]! * (j + fd[1]! * k);
  }
}

/**
 * WGSL constants and index helpers for `grid` (no bindings):
 *   NX NY NZ, CELLS, FACE_OFF (vec3u), DIMS (vec3i), DIMS_F (vec3f)
 *   cellIndex(c: vec3i) -> u32, cellCoords(id: u32) -> vec3i, inGrid(c: vec3i) -> bool
 *   faceIndex(axis: u32, f: vec3i) -> u32, faceCoords(id: u32) -> vec4i (xyz, axis in w)
 */
export function gridWgsl(grid: Grid): string {
  const [nx, ny, nz] = grid.dims;
  const [ou, ov, ow] = grid.faceOffsets;
  return /* wgsl */ `
const NX = ${nx}u;
const NY = ${ny}u;
const NZ = ${nz}u;
const CELLS = ${grid.cells}u;
const FACES = ${grid.faces}u;
const DIMS = vec3i(${nx}, ${ny}, ${nz});
const DIMS_F = vec3f(${nx}.0, ${ny}.0, ${nz}.0);
const FACE_OFF = vec3u(${ou}u, ${ov}u, ${ow}u);

fn inGrid(c: vec3i) -> bool { return all(c >= vec3i(0)) && all(c < DIMS); }
fn cellIndex(c: vec3i) -> u32 { return u32(c.x) + NX * (u32(c.y) + NY * u32(c.z)); }
fn cellCoords(id: u32) -> vec3i { return vec3i(i32(id % NX), i32((id / NX) % NY), i32(id / (NX * NY))); }
fn faceDims(axis: u32) -> vec3i { var d = DIMS; d[axis] = d[axis] + 1; return d; }
fn faceIndex(axis: u32, f: vec3i) -> u32 {
  let d = faceDims(axis);
  return FACE_OFF[axis] + u32(f.x) + u32(d.x) * (u32(f.y) + u32(d.y) * u32(f.z));
}
fn faceCoords(id: u32) -> vec4i {
  var axis = 0u;
  if (id >= FACE_OFF.z) { axis = 2u; } else if (id >= FACE_OFF.y) { axis = 1u; }
  let local = id - FACE_OFF[axis];
  let d = vec3u(faceDims(axis));
  return vec4i(i32(local % d.x), i32((local / d.x) % d.y), i32(local / (d.x * d.y)), i32(axis));
}
/** Where face f of an axis sits, in cell units. */
fn facePos(axis: u32, f: vec3i) -> vec3f { var p = vec3f(f) + 0.5; p[axis] = f32(f[axis]); return p; }
`;
}

/**
 * WGSL samplers over a face buffer named `faceBuf` (array<f32>, packed MAC velocity):
 *   faceComponent(axis, p: vec3f) -> f32  trilinear, clamped to the face lattice
 *   velocityAt(p: vec3f) -> vec3f          all three components at p (cell units)
 *   cellVelocity(c: vec3i) -> vec3f        the average of a cell's six faces
 * Needs gridWgsl. Clamping makes the velocity zero-gradient beyond the box.
 */
export function faceSamplerWgsl(faceBuf: string, prefix = ""): string {
  return /* wgsl */ `
fn ${prefix}faceAt(axis: u32, f: vec3i) -> f32 {
  let d = faceDims(axis);
  return ${faceBuf}[faceIndex(axis, clamp(f, vec3i(0), d - 1))];
}
fn ${prefix}faceComponent(axis: u32, p: vec3f) -> f32 {
  var q = p - 0.5;
  q[axis] = p[axis];
  let d = vec3f(faceDims(axis));
  q = clamp(q, vec3f(0.0), d - 1.0);
  let b = vec3i(floor(q));
  let t = q - vec3f(b);
  let c000 = ${prefix}faceAt(axis, b);
  let c100 = ${prefix}faceAt(axis, b + vec3i(1, 0, 0));
  let c010 = ${prefix}faceAt(axis, b + vec3i(0, 1, 0));
  let c110 = ${prefix}faceAt(axis, b + vec3i(1, 1, 0));
  let c001 = ${prefix}faceAt(axis, b + vec3i(0, 0, 1));
  let c101 = ${prefix}faceAt(axis, b + vec3i(1, 0, 1));
  let c011 = ${prefix}faceAt(axis, b + vec3i(0, 1, 1));
  let c111 = ${prefix}faceAt(axis, b + vec3i(1, 1, 1));
  return mix(mix(mix(c000, c100, t.x), mix(c010, c110, t.x), t.y), mix(mix(c001, c101, t.x), mix(c011, c111, t.x), t.y), t.z);
}
/** The min and max of the 8 face values around p (MacCormack's limiter). */
fn ${prefix}faceRange(axis: u32, p: vec3f) -> vec2f {
  var q = p - 0.5;
  q[axis] = p[axis];
  q = clamp(q, vec3f(0.0), vec3f(faceDims(axis)) - 1.0);
  let b = vec3i(floor(q));
  var lo = 1e30;
  var hi = -1e30;
  for (var n = 0; n < 8; n = n + 1) {
    let v = ${prefix}faceAt(axis, b + vec3i(n & 1, (n >> 1) & 1, (n >> 2) & 1));
    lo = min(lo, v);
    hi = max(hi, v);
  }
  return vec2f(lo, hi);
}
fn ${prefix}velocityAt(p: vec3f) -> vec3f {
  return vec3f(${prefix}faceComponent(0u, p), ${prefix}faceComponent(1u, p), ${prefix}faceComponent(2u, p));
}
fn ${prefix}cellVelocity(c: vec3i) -> vec3f {
  return 0.5 * vec3f(
    ${prefix}faceAt(0u, c) + ${prefix}faceAt(0u, c + vec3i(1, 0, 0)),
    ${prefix}faceAt(1u, c) + ${prefix}faceAt(1u, c + vec3i(0, 1, 0)),
    ${prefix}faceAt(2u, c) + ${prefix}faceAt(2u, c + vec3i(0, 0, 1)));
}
`;
}

/**
 * WGSL trilinear sampler over a cell-centred vec4 buffer `buf`. With `harmonicX`, channel x is
 * interpolated as 1/x -- for a gas temperature at constant pressure, where what mixes linearly
 * by volume is density (~1/T): equal volumes of 2000 K and 300 K gas make ~520 K, not 1150 K.
 *   <name>(p: vec3f) -> vec4f       outside the box (more than half a cell) returns `ambient`
 *   <name>Range(p) -> array<vec4f,2> min / max of the 8 cells around p
 * Needs gridWgsl.
 */
export function cellSamplerWgsl(buf: string, name: string, ambient: string, harmonicX = false, closedFloor = false): string {
  // a closed floor is a wall, not an opening: below it the field continues (zero gradient)
  const outside = closedFloor ? "any(p < vec3f(0.0, -1e9, 0.0)) || any(p > DIMS_F)" : "any(p < vec3f(0.0)) || any(p > DIMS_F)";
  const fwd = harmonicX ? "vec4f(1.0 / max(v.x, 1e-6), v.yzw)" : "v";
  const inv = harmonicX ? "vec4f(1.0 / max(r.x, 1e-12), r.yzw)" : "r";
  return /* wgsl */ `
fn ${name}Raw(c: vec3i) -> vec4f { return ${buf}[cellIndex(clamp(c, vec3i(0), DIMS - 1))]; }
fn ${name}At(c: vec3i) -> vec4f { let v = ${name}Raw(c); return ${fwd}; }
fn ${name}(p: vec3f) -> vec4f {
  if (${outside}) { return ${ambient}; }
  let q = clamp(p - 0.5, vec3f(0.0), DIMS_F - 1.0);
  let b = vec3i(floor(q));
  let t = q - vec3f(b);
  let c000 = ${name}At(b);
  let c100 = ${name}At(b + vec3i(1, 0, 0));
  let c010 = ${name}At(b + vec3i(0, 1, 0));
  let c110 = ${name}At(b + vec3i(1, 1, 0));
  let c001 = ${name}At(b + vec3i(0, 0, 1));
  let c101 = ${name}At(b + vec3i(1, 0, 1));
  let c011 = ${name}At(b + vec3i(0, 1, 1));
  let c111 = ${name}At(b + vec3i(1, 1, 1));
  let r = mix(mix(mix(c000, c100, t.x), mix(c010, c110, t.x), t.y), mix(mix(c001, c101, t.x), mix(c011, c111, t.x), t.y), t.z);
  return ${inv};
}
fn ${name}Range(p: vec3f) -> array<vec4f, 2> {
  if (${outside}) { return array<vec4f, 2>(${ambient}, ${ambient}); }
  let b = vec3i(floor(clamp(p - 0.5, vec3f(0.0), DIMS_F - 1.0)));
  var lo = vec4f(1e30);
  var hi = vec4f(-1e30);
  for (var n = 0; n < 8; n = n + 1) {
    let v = ${name}Raw(b + vec3i(n & 1, (n >> 1) & 1, (n >> 2) & 1));
    lo = min(lo, v);
    hi = max(hi, v);
  }
  return array<vec4f, 2>(lo, hi);
}
`;
}
