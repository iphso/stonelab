import { createStorageBuffer, createUniformBuffer } from "./buffers.js";
import type { BindingResource, BoundKernel, PipelineCache } from "./pipeline.js";
import { GpuReduction, type BoundReduction } from "./reduce.js";
import { uniformStruct } from "./uniforms.js";
import { faceCounts, levelDims, RBGS_SWEEPS, SMOOTH_OMEGA, COARSEST_SWEEPS, type Dims } from "./poisson-reference.js";
import { computeDispatchGrid } from "./dispatch.js";
import { packTail, TAIL_WG, tailSetupSource, tailVCycleSource } from "./poisson-tail.js";
import { forEachListedTileWgsl, NO_CELL, SPARSE_GROUPS, TileList, tileDims, tileWgsl } from "./tiles.js";

/** GPU-resident preconditioned conjugate gradient for variable-coefficient Poisson problems on
 * a cell-centred grid -- the pressure solve of a grid fluid solver -- with a geometric
 * multigrid V-cycle as the preconditioner (MGPCG, the approach the ST-FLIP paper takes for
 * two-phase flow) or plain Jacobi.
 *
 * Problem (identical to poisson-reference.ts, which is the unit-tested CPU mirror):
 *   for every unknown cell c:  sum over its faces f of beta_f * (x_c - [nb unknown] x_nb) = b_c
 * - `beta`: one f32 per face, packed MAC-style: u faces ((nx+1)*ny*nz), then v, then w.
 *   beta = 0 closes a face (solid); a face to a non-unknown cell is a Dirichlet boundary (0).
 * - `flags`: one u32 per cell, bit 0 = unknown. Other bits are ignored, so a caller's own
 *   cell-type field can be passed directly.
 * - `rhs` (b) and `x`: one f32 per cell, in separate buffers (see the constructor's check).
 *   `x` is also the initial guess (warm start).
 * With `singular: true` (a sealed domain: no Dirichlet cells), b's mean over unknowns is
 * removed first, in place, so the system is consistent -- and x's too, so a warm start
 * can't drift off along the null space.
 *
 * Everything stays on the GPU: dot products and the convergence test run as reductions into
 * a small scalar buffer that the update kernels read, and the solve freezes itself once r.z
 * has dropped by `relativeRz` -- iterating a fixed count past convergence in float32 would
 * otherwise let round-off regrow the error (measured in Tide: it diverged). */

export type Preconditioner = "multigrid" | "jacobi";

export interface GridPoissonOptions {
  preconditioner?: Preconditioner;
  /** Fixed CG iteration count encoded per solve (converged iterations become no-ops). */
  maxIterations: number;
  /** Stop once r.z <= relativeRz * (initial r.z). Default 1e-10 (residual down ~1e5). */
  relativeRz?: number;
  singular?: boolean;
  label?: string;
  /** Multigrid levels from the first one with at most this many cells down run as one
   * single-workgroup kernel (see poisson-tail.ts) instead of a dispatch per step. Default
   * 1024; 0 disables. Tuned with `npm run bench:poisson -- --compare=tailCells:...` on Tide-sized
   * grids: 256-1024 are ~30% faster than no tail; by 4096 one workgroup is too slow for
   * the level it takes on, and 16384 is 3-4x slower than no tail at all. */
  tailCells?: number;
  /** Threads in the tail's one workgroup (default TAIL_WG = 256, WebGPU's default limit). More
   * hide more latency on the one core it runs on -- needs the device's
   * maxComputeInvocationsPerWorkgroup and maxComputeWorkgroupSizeX raised that far. */
  tailWorkgroupSize?: number;
  /** Which kernel fusions to use: "smooth" and "prolong" (V-cycle steps, see FUSED), "block"
   * (the levels between level 0 and the tail, two dispatches each, see BLOCK), "cg"
   * (the CG loop's dot products and direction update, see CG_FUSED), any comma-separated
   * combination, or "none". Default all three, minus "cg" above CG_FUSION_MAX_CELLS. For A/B
   * tuning; anything else throws. */
  fusion?: string;
  /** The V-cycle's smoother above the tail: damped Jacobi, or red-black Gauss-Seidel on packed
   * coefficients (see RBGS), which needs about half the iterations and is cheaper per
   * iteration. "rbgs" needs the multigrid preconditioner, an even number of cells along every
   * periodic axis (the colouring must match across the wrap) and a 16 bytes/cell binding.
   * Default "rbgs" where those hold, unless `fusion` or `omega` (Jacobi's settings) is given. */
  smoother?: "jacobi" | "rbgs";
  /** Red-black sweeps before and after the coarse correction (default RBGS_SWEEPS). */
  sweeps?: number;
  /** Damped-Jacobi weight of the V-cycle's smoother (default SMOOTH_OMEGA). For A/B tuning. */
  omega?: number;
  /** Damped-Jacobi sweeps on the coarsest multigrid level (even; default COARSEST_SWEEPS).
   * For A/B tuning. */
  coarsestSweeps?: number;
  /** Visit only level 0's active tiles (see SPARSE): each solve first lists the tiles
   * holding an unknown, and every level-0 kernel then loops over that list instead of the
   * whole grid. Worth it when the unknowns fill a small part of the box (a free-surface
   * liquid; not a sealed two-phase domain, where every cell is one). Needs the multigrid
   * preconditioner and implies the "cg" fusion (its dot products come from the tiles).
   * Default false. */
  sparse?: boolean;
  /** Periodic axes [x, y, z] (default none). Along a periodic axis cell 0's lower neighbour is
   * cell n - 1, and the face between them is face 0: `beta` keeps its n + 1 faces per line, and
   * the slot of face n is never read. The multigrid coarsens a periodic axis only while it is
   * even (the hierarchy stops at the first level with an odd periodic side). A system with no
   * Dirichlet face (all Neumann + periodic, e.g. a periodic pipe) is singular: use `singular`.
   * Not with `sparse`. */
  periodic?: readonly [boolean, boolean, boolean];
}

export interface GridPoissonIO {
  beta: BindingResource;
  flags: BindingResource;
  rhs: BindingResource;
  x: BindingResource;
}

/** Slots in `scalars`. ITERATIONS: how many iterations of the last solve did work before it
 * converged (as f32) -- read it back to size the next solve's maxIterations. */
export const POISSON_SCALAR = { RZ0: 0, RZ1: 1, PAP: 2, RZ_INIT: 3, SUM_B: 4, UNKNOWNS: 5, SUM_X: 6, ITERATIONS: 7, CONVERGED: 8, COUNT: 9 } as const;

const WG = 64;

/**
 * Converged spare iterations. A caller keeps a few iterations beyond what the last solve
 * needed encoded, as a margin; once converged, they used to run at full cost (~0.37 ms each
 * at 2.8M cells, 0.085 ms on a 128k-cell two-phase grid). Now the CG loop's r.z finish sets
 * POISSON_SCALAR.CONVERGED, and every kernel of the loop and the V-cycle returns at once
 * while it is set: they read it through `control`, the scalars buffer bound as a uniform at
 * CONTROL_BINDING (workgroup-uniform, so even kernels with barriers can return), or through
 * their own `scalars` binding where they have one (a buffer can't be bound writable and as
 * a uniform in one dispatch). FINISH_SOLVE clears the flag after the loop, so the next
 * solve's setup and first V-cycle run.
 */
const CONTROL_BINDING = 15;
const CONTROL_BYTES = Math.ceil(POISSON_SCALAR.COUNT / 4) * 16;
const CONTROL_WGSL = `struct SolveControl { s: array<vec4f, ${CONTROL_BYTES / 16}> }
@group(0) @binding(${CONTROL_BINDING}) var<uniform> control: SolveControl;
fn solveConverged() -> bool { return control.s[${POISSON_SCALAR.CONVERGED >> 2}u][${POISSON_SCALAR.CONVERGED & 3}u] != 0.0; }`;
const SCALARS_CONVERGED_WGSL = `fn solveConverged() -> bool { return scalars[${POISSON_SCALAR.CONVERGED}u] != 0.0; }`;


const LEVEL = uniformStruct([
  ["dims", "vec3u"],
  ["numCells", "u32"],
  ["offV", "u32"],
  ["offW", "u32"],
  ["numFaces", "u32"],
  // 1 per periodic axis (GridPoissonOptions.periodic), the same on every level.
  ["periodic", "vec3u"],
] as const);

/** Index helpers for a level held in uniform `name`, prefixed `p` (so a kernel can bind a
 * fine and a coarse level side by side). Periodic axes (see GridPoissonOptions.periodic): cell
 * and face coordinates wrap into [0, n) -- face n of such an axis is face 0, and its own slot in
 * the packed layout is never read -- and `InRange` is always true along them; `InBox` is the
 * strict test, for "does this invocation own the cell". With no periodic axis every helper is
 * the plain one (the wrap is a select that doesn't fire). */
function levelWgsl(name: string, p: string): string {
  return `
fn ${p}Wrap(c: vec3i) -> vec3i {
  let d = vec3i(${name}.dims);
  return select(c, ((c % d) + d) % d, ${name}.periodic != vec3u(0u));
}
fn ${p}FaceDims(axis: u32) -> vec3i {
  var d = vec3i(${name}.dims);
  d[axis] = d[axis] + 1;
  return d;
}
fn ${p}FaceIndex(axis: u32, c0: vec3i) -> u32 {
  let c = ${p}Wrap(c0);
  let d = ${p}FaceDims(axis);
  var off = 0u;
  if (axis == 1u) { off = ${name}.offV; } else if (axis == 2u) { off = ${name}.offW; }
  return off + u32(c.x + d.x * (c.y + d.y * c.z));
}
fn ${p}FaceInRange(axis: u32, c: vec3i) -> bool {
  let per = ${name}.periodic != vec3u(0u);
  return all((c >= vec3i(0)) | per) && all((c < ${p}FaceDims(axis)) | per);
}
fn ${p}InBox(c: vec3i) -> bool {
  return all(c >= vec3i(0)) && all(c < vec3i(${name}.dims));
}
fn ${p}InRange(c: vec3i) -> bool {
  let per = ${name}.periodic != vec3u(0u);
  return all((c >= vec3i(0)) | per) && all((c < vec3i(${name}.dims)) | per);
}
fn ${p}CellIndex(c0: vec3i) -> u32 {
  let c = ${p}Wrap(c0);
  let d = vec3i(${name}.dims);
  return u32(c.x + d.x * (c.y + d.y * c.z));
}
fn ${p}CellCoords(i: u32) -> vec3i {
  let d = ${name}.dims;
  return vec3i(i32(i % d.x), i32((i / d.x) % d.y), i32(i / (d.x * d.y)));
}`;
}

const HEADER = `${LEVEL.wgsl("Level")}
const WG: u32 = ${WG}u;
fn linearId(gid: vec3u, nwg: vec3u) -> u32 { return gid.x + gid.y * nwg.x * WG; }
`;

/**
 * Sparse level 0 ("sparse" option), over a TileList (see tiles.ts): each solve lists the
 * tiles holding at least one unknown, and level-0 kernels run as SPARSE_GROUPS persistent
 * workgroups over the list. The dot products then get a fixed SPARSE_GROUPS partials.
 *
 * Cells outside the listed tiles are never touched. Nothing reads them either: every
 * stencil and transfer reads a neighbour or child only if it is an unknown, and unknowns
 * all lie in listed tiles. The one cross-solve hazard is x (the caller's pressure): a tile
 * that drops out of the list would keep its old values, so each solve first zeroes the
 * non-unknowns of the *previous* list's tiles (the first solve's "previous list" is every
 * tile), keeping "x = 0 off the unknowns" true after every solve, as in the dense solve.
 */

/** The partials buffer length: room for whole 4096-float finish trips (the tail stays zero). */
function paddedPartials(count: number): number {
  return Math.ceil(count / 4096) * 4096;
}

/** The tile list lives in the partials buffer, after the partials (whose finish kernels read
 * only that far): the fused CG kernels already bind 8 storage buffers, WebGPU's default
 * per-stage limit, so they read the list through `partials` instead of a binding of its own.
 * (A multiple of 64 floats, so the list's own binding offset is 256-byte aligned.) */
const TILE_LIST_BASE = paddedPartials(SPARSE_GROUPS);


/** How a kernel visits cells: all `bound` of them (a linear dispatch), or level 0's active
 * tiles (dims from uniform `level`, the list bound at `binding` -- or, null, read from the
 * kernel's `partials` at TILE_LIST_BASE). */
type Visit = { tiles: false; bound: string } | { tiles: true; level: string; binding: number | null };

/**
 * A kernel's entry point. `body` handles one cell `id` (it may `return` early); `dot`
 * kernels instead set `contrib` and get their workgroup's sum written to `partials` (see
 * wgPartialWgsl). `preamble` runs once per invocation first (uniform setup, e.g. reading
 * scalars into private vars), `lead` once per dispatch.
 */
interface EntryOptions {
  dot?: boolean;
  /** Return at once after the solve converged (see CONTROL_WGSL): via the `control` uniform,
   * or via the kernel's own `scalars` binding. */
  skip?: "control" | "scalars";
  preamble?: string;
  lead?: string;
}

function entry(visit: Visit, body: string, options: EntryOptions = {}): string {
  const fn = options.dot
    ? `fn visitCell(id: u32) -> f32 {
  var contrib = 0.0;
${body}
  return contrib;
}`
    : `fn visitCell(id: u32) {
${body}
}`;
  const call = options.dot ? "contrib = contrib + visitCell(id);" : "visitCell(id);";
  const skip = options.skip === "control" ? CONTROL_WGSL : options.skip === "scalars" ? SCALARS_CONVERGED_WGSL : "";
  const head = `${fn}
${skip}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
${skip ? "  if (solveConverged()) { return; }" : ""}
${options.preamble ?? ""}
  var contrib = 0.0;`;
  const tail = `${options.dot ? "  writePartial(li, wid, nwg, contrib);" : ""}
}`;
  if (!visit.tiles) {
    return `${head}
  let id = linearId(gid, nwg);
  if (id == 0u) { ${options.lead ?? ""} }
  if (id < ${visit.bound}) { ${call} }
${tail}`;
  }
  const list =
    visit.binding === null
      ? `fn tileListAt(i: u32) -> u32 { return bitcast<u32>(partials[${TILE_LIST_BASE}u + i]); }`
      : `@group(0) @binding(${visit.binding}) var<storage, read> activeTiles: array<u32>;
fn tileListAt(i: u32) -> u32 { return activeTiles[i]; }`;
  return `${list}
${tileWgsl(`${visit.level}.dims`)}
${head}
  if (wid.x == 0u && li == 0u) { ${options.lead ?? ""} }
  ${forEachListedTileWgsl("tileListAt", `    let id = tileCell(tile, li);
    if (id != ${NO_CELL}u) { ${call} }`)}
${tail}`;
}

/** Whether a kernel source binds the dot-product partials (and so reads the tile list there). */
function usesPartials(src: string): boolean {
  return src.includes("fn writePartial");
}

/** The next free binding number after those `src` declares. */
function nextBinding(src: string): number {
  return Math.max(-1, ...[...src.matchAll(/@binding\((\d+)\)/g)].map((m) => Number(m[1])).filter((b) => b !== CONTROL_BINDING)) + 1;
}

/** WGSL `fn apply<p>(c: vec3i, xc: f32) -> f32`: sum_f beta_f (xc - [nb unknown] x_nb) for
 * cell c of level p (bindings `beta` and `flags`), x_nb coming from `value(nb: vec3i)` --
 * a buffer read, or a value the fused kernels compute on the fly. */
function operatorWgsl(p: string, value: string): string {
  return `
fn apply${p}(c: vec3i, xc: f32) -> f32 {
  var ax = 0.0;
  for (var n = 0u; n < 6u; n = n + 1u) {
    let axis = n / 2u;
    let up = (n & 1u) == 1u;
    var fc = c;
    if (up) { fc[axis] = fc[axis] + 1; }
    let bf = beta[${p}FaceIndex(axis, fc)];
    if (bf == 0.0) { continue; }
    var nc = c;
    nc[axis] = nc[axis] + select(-1, 1, up);
    var xn = 0.0;
    if (${p}InRange(nc) && (flags[${p}CellIndex(nc)] & 1u) != 0u) { xn = ${value}(nc); }
    ax = ax + bf * (xc - xn);
  }
  return ax;
}`;
}

/** The operator on xIn at level L's cell id. */
const OPERATOR_WGSL = `
fn xInAt(c: vec3i) -> f32 { return xIn[LCellIndex(c)]; }
${operatorWgsl("L", "xInAt")}
fn applyCell(id: u32) -> f32 { return applyL(LCellCoords(id), xIn[id]); }`;
/** A kernel's source, over every cell of its level (tiles = false) or over level 0's active
 * tiles (tiles = true; see SPARSE). */
type Src = (tiles: boolean) => string;

/** Prefix (header, bindings, helpers) + entry, the tile list bound after the prefix's last
 * binding. */
function kernel(prefix: string, bound: string, level: string, body: string, options: EntryOptions = {}): Src {
  return (tiles) => `${prefix}
${entry(tiles ? { tiles: true, level, binding: usesPartials(prefix) ? null : nextBinding(prefix) } : { tiles: false, bound }, body, options)}`;
}

/** A kernel over level L's cells; `operator` adds applyCell (needs `beta`, `flags`, `xIn`). */
function levelKernel(bindings: string, body: string, options: EntryOptions & { operator?: boolean } = {}): Src {
  return kernel(
    `${HEADER}
@group(0) @binding(0) var<uniform> L: Level;
${bindings}
${levelWgsl("L", "L")}
${options.operator ? OPERATOR_WGSL : ""}`,
    "L.numCells",
    "L",
    body,
    options,
  );
}

const SOURCES = {
  invDiag: levelKernel(
    `@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> invDiag: array<f32>;`,
    `  let c = LCellCoords(id);
  if ((flags[id] & 1u) == 0u) { invDiag[id] = 0.0; return; }
  var diag = 0.0;
  for (var n = 0u; n < 6u; n = n + 1u) {
    let axis = n / 2u;
    var fc = c;
    if ((n & 1u) == 1u) { fc[axis] = fc[axis] + 1; }
    diag = diag + beta[LFaceIndex(axis, fc)];
  }
  invDiag[id] = select(0.0, 1.0 / diag, diag > 0.0);`,
  ),
  applyA: levelKernel(
    `@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read> xIn: array<f32>;
@group(0) @binding(4) var<storage, read_write> outVec: array<f32>;`,
    `  if ((flags[id] & 1u) == 0u) { outVec[id] = 0.0; return; }
  outVec[id] = applyCell(id);`,
    { operator: true, skip: "control" },
  ),
  // Damped Jacobi: x_out = x_in + omega D^-1 (b - A x_in).
  smooth: levelKernel(
    `@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read> invDiag: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read> xIn: array<f32>;
@group(0) @binding(6) var<storage, read_write> xOut: array<f32>;`,
    `  if ((flags[id] & 1u) == 0u) { xOut[id] = 0.0; return; }
  let ax = applyCell(id);
  xOut[id] = xIn[id] + OMEGA * invDiag[id] * (b[id] - ax);`,
    { operator: true, skip: "control" },
  ),
  // The same sweep from x = 0 (no x_in to read).
  smoothFromZero: levelKernel(
    `@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read> invDiag: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> xOut: array<f32>;`,
    `  xOut[id] = select(0.0, OMEGA * invDiag[id] * b[id], (flags[id] & 1u) != 0u);`,
    { skip: "control" },
  ),
  residual: levelKernel(
    `@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> xIn: array<f32>;
@group(0) @binding(5) var<storage, read_write> r: array<f32>;`,
    `  if ((flags[id] & 1u) == 0u) { r[id] = 0.0; return; }
  r[id] = b[id] - applyCell(id);`,
    { operator: true, skip: "control" },
  ),
  // CG setup: zero x off the unknowns, r = b - A x. (A x only reads unknown neighbours, which
  // this dispatch never zeroes.)
  cgInit: levelKernel(
    `@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> xIn: array<f32>;
@group(0) @binding(5) var<storage, read_write> r: array<f32>;`,
    `  if ((flags[id] & 1u) == 0u) { xIn[id] = 0.0; r[id] = 0.0; return; }
  r[id] = b[id] - applyCell(id);`,
    { operator: true },
  ),
  jacobi: levelKernel(
    `@group(0) @binding(1) var<storage, read> invDiag: array<f32>;
@group(0) @binding(2) var<storage, read> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> z: array<f32>;`,
    `  z[id] = invDiag[id] * r[id];`,
    { skip: "control" },
  ),
};

/** v -= (scalars[sumSlot] / unknown count) on unknown cells. */
function removeMeanSource(sumSlot: number): Src {
  return levelKernel(
    `@group(0) @binding(1) var<storage, read> scalars: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;`,
    `  if ((flags[id] & 1u) == 0u) { return; }
  v[id] = v[id] - scalars[${sumSlot}u] / max(scalars[${POISSON_SCALAR.UNKNOWNS}u], 1.0);`,
  );
}

/** d = z, the first search direction; also zeroes the iteration counter. */
const SEED_DIRECTION = levelKernel(
  `@group(0) @binding(1) var<storage, read> z: array<f32>;
@group(0) @binding(2) var<storage, read_write> d: array<f32>;
@group(0) @binding(3) var<storage, read_write> scalars: array<f32>;`,
  `  d[id] = z[id];`,
  { lead: `scalars[${POISSON_SCALAR.ITERATIONS}u] = 0.0;` },
);

function updateXRSource(parity: 0 | 1, relativeRz: string): Src {
  const rz = parity === 0 ? POISSON_SCALAR.RZ0 : POISSON_SCALAR.RZ1;
  return levelKernel(
    `@group(0) @binding(1) var<storage, read_write> scalars: array<f32>;
@group(0) @binding(2) var<storage, read> d: array<f32>;
@group(0) @binding(3) var<storage, read> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> r: array<f32>;
fn cgAlpha() -> f32 {
  let dAd = scalars[${POISSON_SCALAR.PAP}u];
  let rz = scalars[${rz}u];
  let converged = rz <= ${relativeRz} * scalars[${POISSON_SCALAR.RZ_INIT}u];
  return select(0.0, rz / dAd, abs(dAd) > 1e-30 && !converged);
}`,
    `  let alpha = cgAlpha();
  x[id] = x[id] + alpha * d[id];
  r[id] = r[id] - alpha * q[id];`,
    // Count the iterations that did work (one writer; nothing else reads this slot here).
    { lead: `if (cgAlpha() != 0.0) { scalars[${POISSON_SCALAR.ITERATIONS}u] = scalars[${POISSON_SCALAR.ITERATIONS}u] + 1.0; }`, skip: "scalars" },
  );
}

function updateDSource(parity: 0 | 1, relativeRz: string): Src {
  const rzOld = parity === 0 ? POISSON_SCALAR.RZ0 : POISSON_SCALAR.RZ1;
  const rzNew = parity === 0 ? POISSON_SCALAR.RZ1 : POISSON_SCALAR.RZ0;
  return levelKernel(
    `@group(0) @binding(1) var<storage, read> scalars: array<f32>;
@group(0) @binding(2) var<storage, read> z: array<f32>;
@group(0) @binding(3) var<storage, read_write> d: array<f32>;`,
    `  let old = scalars[${rzOld}u];
  let rzNew = scalars[${rzNew}u];
  let beta = select(0.0, rzNew / old, abs(old) > 1e-30);
  let converged = rzNew <= ${relativeRz} * scalars[${POISSON_SCALAR.RZ_INIT}u];
  d[id] = select(z[id] + beta * d[id], 0.0, converged);`,
    { skip: "scalars" },
  );
}

/** Header for a kernel binding a fine level F and the next coarser level C. */
function fineCoarsePrefix(bindings: string): string {
  return `${HEADER}
@group(0) @binding(0) var<uniform> F: Level;
@group(0) @binding(1) var<uniform> C: Level;
${bindings}
${levelWgsl("F", "F")}
${levelWgsl("C", "C")}`;
}

/** Over the fine level's cells (or its active tiles). */
function fineKernel(bindings: string, body: string, options: EntryOptions = {}): Src {
  return kernel(fineCoarsePrefix(bindings), "F.numCells", "F", body, options);
}

/** Over the coarse level's cells or faces (never tiled: tiles are level 0's). */
function coarseKernel(bindings: string, body: string, bound: "C.numCells" | "C.numFaces", options: EntryOptions = {}): string {
  return `${fineCoarsePrefix(bindings)}
${entry({ tiles: false, bound }, body, options)}`;
}

const TRANSFER = {
  coarsenFlags: coarseKernel(
    `@group(0) @binding(2) var<storage, read> fineFlags: array<u32>;
@group(0) @binding(3) var<storage, read_write> coarseFlags: array<u32>;`,
    `  let cc = CCellCoords(id);
  var any = 0u;
  for (var n = 0u; n < 8u; n = n + 1u) {
    let fc = 2 * cc + vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    if (FInBox(fc)) { any = any | (fineFlags[FCellIndex(fc)] & 1u); }
  }
  coarseFlags[id] = any;`,
    "C.numCells",
  ),
  // Mean of the (up to) four fine faces tiling each coarse face.
  coarsenBeta: coarseKernel(
    `@group(0) @binding(2) var<storage, read> fineBeta: array<f32>;
@group(0) @binding(3) var<storage, read_write> coarseBeta: array<f32>;`,
    `  var axis = 0u;
  var local = id;
  if (id >= C.offW) { axis = 2u; local = id - C.offW; } else if (id >= C.offV) { axis = 1u; local = id - C.offV; }
  let d = vec3u(CFaceDims(axis));
  let cc = vec3i(i32(local % d.x), i32((local / d.x) % d.y), i32(local / (d.x * d.y)));
  let a1 = (axis + 1u) % 3u;
  let a2 = (axis + 2u) % 3u;
  var sum = 0.0;
  for (var n = 0u; n < 4u; n = n + 1u) {
    var f = 2 * cc;
    f[a1] = f[a1] + i32(n & 1u);
    f[a2] = f[a2] + i32((n >> 1u) & 1u);
    if (FFaceInRange(axis, f)) { sum = sum + fineBeta[FFaceIndex(axis, f)]; }
  }
  coarseBeta[id] = 0.25 * sum;`,
    "C.numFaces",
  ),
  // b_c = 1/2 * sum of the unknown children's residuals (the dx^2-scaled form's restriction).
  restrict: coarseKernel(
    `@group(0) @binding(2) var<storage, read> fineFlags: array<u32>;
@group(0) @binding(3) var<storage, read> fineR: array<f32>;
@group(0) @binding(4) var<storage, read_write> coarseB: array<f32>;`,
    `  let cc = CCellCoords(id);
  var sum = 0.0;
  for (var n = 0u; n < 8u; n = n + 1u) {
    let fc = 2 * cc + vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    if (FInBox(fc) && (fineFlags[FCellIndex(fc)] & 1u) != 0u) { sum = sum + fineR[FCellIndex(fc)]; }
  }
  coarseB[id] = 0.5 * sum;`,
    "C.numCells",
    { skip: "control" },
  ),
  // Piecewise-constant prolongation, added into the fine solution.
  prolongAdd: fineKernel(
    `@group(0) @binding(2) var<storage, read> fineFlags: array<u32>;
@group(0) @binding(3) var<storage, read> coarseX: array<f32>;
@group(0) @binding(4) var<storage, read_write> fineX: array<f32>;`,
    `  if ((fineFlags[id] & 1u) == 0u) { return; }
  let fc = FCellCoords(id);
  fineX[id] = fineX[id] + coarseX[CCellIndex(fc / 2)];`,
    { skip: "control" },
  ),
};

/** Kernel fusions: each pair of V-cycle steps below is one dispatch, the first step's
 * values recomputed on the fly where the second reads them (the solve is launch-bound, so
 * a few extra reads are cheaper than a dispatch). Same arithmetic as the unfused steps.
 *
 * Measured with `npm run bench:poisson -- --compare=fusion:...` (p10 of interleaved runs,
 * Tide-sized grids): these two together are ~10% faster than no fusion. A third one --
 * residual + restrict, each coarse cell computing its 8 children's residuals -- was 13-15%
 * *slower* despite saving a dispatch per level (an eighth as many threads, each doing 8x
 * the work), so it was removed. */
const FUSED = {
  // smoothFromZero then smooth: x1 = x0 + w D^-1 (b - A x0), with x0 = w D^-1 b.
  // (One level only: layout "auto" drops bindings a kernel never reads, so it must not
  // declare the coarse level's uniform.)
  smoothTwiceFromZero: kernel(
    `${HEADER}
@group(0) @binding(0) var<uniform> F: Level;
${levelWgsl("F", "F")}
@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read> invDiag: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> xOut: array<f32>;
fn firstSweep(c: vec3i) -> f32 {
  let i = FCellIndex(c);
  return OMEGA * invDiag[i] * b[i];
}
${operatorWgsl("F", "firstSweep")}`,
    "F.numCells",
    "F",
    `  if ((flags[id] & 1u) == 0u) { xOut[id] = 0.0; return; }
  let c = FCellCoords(id);
  let x0 = firstSweep(c);
  xOut[id] = x0 + OMEGA * invDiag[id] * (b[id] - applyF(c, x0));`,
    { skip: "control" },
  ),
  // prolongAdd then smooth: the smooth reads the prolonged values x + coarse(x / 2).
  prolongSmooth: fineKernel(
    `@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@group(0) @binding(4) var<storage, read> invDiag: array<f32>;
@group(0) @binding(5) var<storage, read> b: array<f32>;
@group(0) @binding(6) var<storage, read> x: array<f32>;
@group(0) @binding(7) var<storage, read> coarseX: array<f32>;
@group(0) @binding(8) var<storage, read_write> xOut: array<f32>;
fn prolonged(c: vec3i) -> f32 { let w = FWrap(c); return x[FCellIndex(w)] + coarseX[CCellIndex(w / 2)]; }
${operatorWgsl("F", "prolonged")}`,
    `  if ((flags[id] & 1u) == 0u) { xOut[id] = 0.0; return; }
  let c = FCellCoords(id);
  let xc = prolonged(c);
  xOut[id] = xc + OMEGA * invDiag[id] * (b[id] - applyF(c, xc));`,
    { skip: "control" },
  ),
};

/**
 * Block fusion ("block" in GridPoissonOptions.fusion), for the levels between level 0 and the
 * tail: each level's five V-cycle dispatches become two. Those levels are launch-bound (a
 * 45k-cell level's sweep is a few microseconds of work behind a dispatch boundary), so a
 * workgroup recomputing a halo is cheaper than another dispatch. One workgroup owns an 8x8x8
 * block of fine cells (the 4x4x4 coarse cells over it):
 *
 *   - down: the two pre-smooths over the block and a one-cell halo into workgroup memory (the
 *     first sweep is pointwise, recomputed where read, as in smoothTwiceFromZero), then the
 *     residual on the block, then its restriction: smoothTwice + residual + restrict.
 *   - up: the prolonged and smoothed x over the block and halo into workgroup memory, then the
 *     final sweep: prolongSmooth + smooth. It reads xb and so writes xa (other workgroups read
 *     this one's xb as their halo); the level's V-cycle result is then in xa, which the next
 *     finer level's prolongation reads.
 *
 * Same arithmetic, in the same order, as the unfused steps: bit-identical results.
 */
export const BLOCK_COARSE = 4;
const BLOCK_FINE = 2 * BLOCK_COARSE;
const BLOCK_REGION = BLOCK_FINE + 2;
const BLOCK_REGION_CELLS = BLOCK_REGION ** 3;
const BLOCK_WG = 256;

const BLOCK_COMMON = `${HEADER}
@group(0) @binding(0) var<uniform> F: Level;
@group(0) @binding(1) var<uniform> C: Level;
${levelWgsl("F", "F")}
${levelWgsl("C", "C")}
${levelWgsl("F", "S")}
${CONTROL_WGSL}
const REGION: i32 = ${BLOCK_REGION};
var<workgroup> tileX: array<f32, ${BLOCK_REGION_CELLS}>;
fn sharedX(c: vec3i) -> f32 {
  let l = c - blockLow + vec3i(1);
  return tileX[u32(l.x + REGION * (l.y + REGION * l.z))];
}
fn regionCell(i: u32) -> vec3i {
  let r = u32(REGION);
  return blockLow - vec3i(1) + vec3i(i32(i % r), i32((i / r) % r), i32(i / (r * r)));
}
var<private> blockLow: vec3i;
`;

const BLOCK_ENTRY = `@compute @workgroup_size(${BLOCK_WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (solveConverged()) { return; }
  blockLow = vec3i(wid) * ${BLOCK_FINE};`;

const BLOCK = {
  down: `${BLOCK_COMMON}
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@group(0) @binding(4) var<storage, read> invDiag: array<f32>;
@group(0) @binding(5) var<storage, read> b: array<f32>;
@group(0) @binding(6) var<storage, read_write> xOut: array<f32>;
@group(0) @binding(7) var<storage, read_write> coarseB: array<f32>;
var<workgroup> tileR: array<f32, ${BLOCK_FINE ** 3}>;
fn firstSweep(c: vec3i) -> f32 {
  let i = FCellIndex(c);
  return OMEGA * invDiag[i] * b[i];
}
${operatorWgsl("F", "firstSweep")}
${operatorWgsl("S", "sharedX")}
fn unknown(c: vec3i) -> bool { return FInRange(c) && (flags[FCellIndex(c)] & 1u) != 0u; }
${BLOCK_ENTRY}
  // Two sweeps from zero (smoothTwiceFromZero) over the block and its halo.
  for (var i = li; i < ${BLOCK_REGION_CELLS}u; i = i + ${BLOCK_WG}u) {
    let c = regionCell(i);
    var x = 0.0;
    if (unknown(c)) {
      let id = FCellIndex(c);
      let x0 = firstSweep(c);
      x = x0 + OMEGA * invDiag[id] * (b[id] - applyF(c, x0));
    }
    tileX[i] = x;
  }
  workgroupBarrier();
  // The residual on the block (and x written out, as smoothTwiceFromZero does).
  for (var i = li; i < ${BLOCK_FINE ** 3}u; i = i + ${BLOCK_WG}u) {
    let c = blockLow + vec3i(i32(i % ${BLOCK_FINE}u), i32((i / ${BLOCK_FINE}u) % ${BLOCK_FINE}u), i32(i / ${BLOCK_FINE * BLOCK_FINE}u));
    var r = 0.0;
    if (FInBox(c)) {
      let id = FCellIndex(c);
      let x = sharedX(c);
      xOut[id] = x;
      if ((flags[id] & 1u) != 0u) { r = b[id] - applyS(c, x); }
    }
    tileR[i] = r;
  }
  workgroupBarrier();
  // Restriction to the coarse cells over the block.
  if (li < ${BLOCK_COARSE ** 3}u) {
    let lc = vec3i(i32(li % ${BLOCK_COARSE}u), i32((li / ${BLOCK_COARSE}u) % ${BLOCK_COARSE}u), i32(li / ${BLOCK_COARSE * BLOCK_COARSE}u));
    let cc = vec3i(wid) * ${BLOCK_COARSE} + lc;
    if (CInBox(cc)) {
      var sum = 0.0;
      for (var n = 0u; n < 8u; n = n + 1u) {
        let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
        let fc = 2 * cc + o;
        if (unknown(fc)) {
          let lf = 2 * lc + o;
          sum = sum + tileR[u32(lf.x + ${BLOCK_FINE} * (lf.y + ${BLOCK_FINE} * lf.z))];
        }
      }
      coarseB[CCellIndex(cc)] = 0.5 * sum;
    }
  }
}`,
  up: `${BLOCK_COMMON}
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@group(0) @binding(4) var<storage, read> invDiag: array<f32>;
@group(0) @binding(5) var<storage, read> b: array<f32>;
@group(0) @binding(6) var<storage, read> x: array<f32>;
@group(0) @binding(7) var<storage, read> coarseX: array<f32>;
@group(0) @binding(8) var<storage, read_write> xOut: array<f32>;
fn prolonged(c: vec3i) -> f32 { let w = FWrap(c); return x[FCellIndex(w)] + coarseX[CCellIndex(w / 2)]; }
${operatorWgsl("F", "prolonged")}
${operatorWgsl("S", "sharedX")}
${BLOCK_ENTRY}
  // prolongSmooth over the block and its halo.
  for (var i = li; i < ${BLOCK_REGION_CELLS}u; i = i + ${BLOCK_WG}u) {
    let c = regionCell(i);
    var v = 0.0;
    if (FInRange(c)) {
      let id = FCellIndex(c);
      if ((flags[id] & 1u) != 0u) {
        let xc = prolonged(c);
        v = xc + OMEGA * invDiag[id] * (b[id] - applyF(c, xc));
      }
    }
    tileX[i] = v;
  }
  workgroupBarrier();
  // The final sweep on the block.
  for (var i = li; i < ${BLOCK_FINE ** 3}u; i = i + ${BLOCK_WG}u) {
    let c = blockLow + vec3i(i32(i % ${BLOCK_FINE}u), i32((i / ${BLOCK_FINE}u) % ${BLOCK_FINE}u), i32(i / ${BLOCK_FINE * BLOCK_FINE}u));
    if (!FInBox(c)) { continue; }
    let id = FCellIndex(c);
    if ((flags[id] & 1u) == 0u) { xOut[id] = 0.0; continue; }
    let xc = sharedX(c);
    xOut[id] = xc + OMEGA * invDiag[id] * (b[id] - applyS(c, xc));
  }
}`,
};

/**
 * CG-loop fusions ("cg" in GridPoissonOptions.fusion). Unfused, an iteration is A d, a
 * two-dispatch d.q reduction, the x/r update, the preconditioner, a two-dispatch r.z
 * reduction and the d update: 7 dispatches besides the V-cycle, 5 of them full-grid passes.
 * Fused it is 4:
 *   - A d also writes each workgroup's partial sum of d.q, and from the second iteration on
 *     first applies the previous iteration's direction update d = z + beta d itself (at its
 *     own cell and neighbours; d ping-pongs between two buffers so no thread reads a
 *     neighbour's d mid-update). Same arithmetic as applyA and updateD.
 *   - The V-cycle's last level-0 sweep also writes each workgroup's partial sum of r.z (its
 *     right-hand side is r, its output z).
 *   - One single-workgroup dispatch folds each set of partials into its scalar.
 * The dot products are summed in a different order than GpuReduction's (per workgroup, then
 * across), so results match the unfused solve to rounding, not bit for bit.
 *
 * Measured in Tide (`npm run bench:pressure -- --compare=fusion:...`, idle RTX 5000 Ada):
 * 5-6% faster solves at 77k-122k unknowns (~0.4M-cell grids), but 2% slower on an 80 cells/m
 * dam break (1.65M cells): there each fused stencil pass also pays its workgroup reduction
 * tree, which outweighs the ~4 launches an iteration saves. Hence the default only fuses
 * up to CG_FUSION_MAX_CELLS. (Fusing only the dot products, keeping a separate d update, was
 * no better.)
 */
export const CG_FUSION_MAX_CELLS = 1 << 20;

function wgPartialWgsl(binding: number): string {
  return `
@group(0) @binding(${binding}) var<storage, read_write> partials: array<f32>;
var<workgroup> wgSum: array<f32, ${WG}>;
// Every invocation must call this (it has barriers): the workgroup's sum of contrib.
fn writePartial(li: u32, wid: vec3u, nwg: vec3u, contrib: f32) {
  wgSum[li] = contrib;
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    workgroupBarrier();
    if (li < s) { wgSum[li] = wgSum[li] + wgSum[li + s]; }
  }
  if (li == 0u) { partials[wid.x + wid.y * nwg.x] = wgSum[0]; }
}`;
}

const CG_FUSED = {
  /** q = A d and d.q partials. With update: d = z + beta dOld first (updateDSource's arithmetic,
   * with the slots that iteration used), written to dNew. */
  applyADot(update: { parity: 0 | 1; relativeRz: string } | null): Src {
    const bindings = update
      ? [
          "var<storage, read> scalars: array<f32>",
          "var<storage, read> z: array<f32>",
          "var<storage, read> dOld: array<f32>",
          "var<storage, read_write> dNew: array<f32>",
        ]
      : ["var<storage, read> d: array<f32>"];
    const all = ["var<storage, read> beta: array<f32>", "var<storage, read> flags: array<u32>", ...bindings, "var<storage, read_write> q: array<f32>"];
    const rzOld = update?.parity === 0 ? POISSON_SCALAR.RZ0 : POISSON_SCALAR.RZ1;
    const rzNew = update?.parity === 0 ? POISSON_SCALAR.RZ1 : POISSON_SCALAR.RZ0;
    return kernel(
      `${HEADER}
@group(0) @binding(0) var<uniform> L: Level;
${all.map((b, i) => `@group(0) @binding(${i + 1}) ${b};`).join("\n")}
${wgPartialWgsl(all.length + 1)}
${levelWgsl("L", "L")}
${update ? `var<private> cgBeta: f32;
var<private> cgConverged: bool;
fn dAt(i: u32) -> f32 { return select(z[i] + cgBeta * dOld[i], 0.0, cgConverged); }` : "fn dAt(i: u32) -> f32 { return d[i]; }"}
fn dAtCell(c: vec3i) -> f32 { return dAt(LCellIndex(c)); }
${operatorWgsl("L", "dAtCell")}`,
      "L.numCells",
      "L",
      `    let dc = dAt(id);
${update ? "    dNew[id] = dc;" : ""}
    var qv = 0.0;
    if ((flags[id] & 1u) != 0u) { qv = applyL(LCellCoords(id), dc); }
    q[id] = qv;
    contrib = dc * qv;`,
      {
        dot: true,
        skip: update ? "scalars" : "control",
        preamble: update
          ? `  let old = scalars[${rzOld}u];
  let rzNew = scalars[${rzNew}u];
  cgBeta = select(0.0, rzNew / old, abs(old) > 1e-30);
  cgConverged = rzNew <= ${update.relativeRz} * scalars[${POISSON_SCALAR.RZ_INIT}u];`
          : "",
      },
    );
  },
  /** SOURCES.smooth, also writing r.z partials (b is r, xOut is z). */
  smoothDot: kernel(
    `${HEADER}
@group(0) @binding(0) var<uniform> L: Level;
@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read> invDiag: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read> xIn: array<f32>;
@group(0) @binding(6) var<storage, read_write> xOut: array<f32>;
${wgPartialWgsl(7)}
${levelWgsl("L", "L")}
${OPERATOR_WGSL}`,
    "L.numCells",
    "L",
    `  if ((flags[id] & 1u) == 0u) {
    xOut[id] = 0.0;
  } else {
    let ax = applyCell(id);
    let z = xIn[id] + OMEGA * invDiag[id] * (b[id] - ax);
    xOut[id] = z;
    contrib = b[id] * z;
  }`,
    { dot: true, skip: "control" },
  ),
  /** Folds the partials (padded with zeros to a multiple of 4096) into scalars[slot] (one
   * workgroup). Each thread loads 4 vec4s per trip into independent accumulators: a single
   * workgroup is latency-bound, and one scalar load per trip made this fold ~11 us at 26k
   * partials -- enough to cancel the launches the fusion saves. */
  finish(count: number, slot: number, converge?: string): string {
    return `@group(0) @binding(0) var<storage, read> partials: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> scalars: array<f32>;
var<workgroup> sums: array<f32, 256>;
var<workgroup> skip: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  if (li == 0u) { skip = select(0u, 1u, scalars[${POISSON_SCALAR.CONVERGED}u] != 0.0); }
  if (workgroupUniformLoad(&skip) != 0u) { return; }
  var a = vec4f(0.0);
  var b = vec4f(0.0);
  var c = vec4f(0.0);
  var e = vec4f(0.0);
  for (var i = li; i < ${paddedPartials(count) / 4}u; i = i + 1024u) {
    a = a + partials[i];
    b = b + partials[i + 256u];
    c = c + partials[i + 512u];
    e = e + partials[i + 768u];
  }
  let acc = (a + b) + (c + e);
  sums[li] = (acc.x + acc.y) + (acc.z + acc.w);
  for (var s = 128u; s > 0u; s = s >> 1u) {
    workgroupBarrier();
    if (li < s) { sums[li] = sums[li] + sums[li + s]; }
  }
  if (li == 0u) {
    scalars[${slot}u] = sums[0];
${converge ? CONVERGE_WGSL(converge) : ""}
  }
}`;
  },
};

/**
 * Red-black Gauss-Seidel V-cycle ("smoother: rbgs"), on packed coefficients. A setup pass per
 * level folds beta and flags into one vec4f per cell: the couplings to its lower x, y, z
 * neighbours (zero unless both cells are unknowns) and the diagonal (every face's beta, so
 * Dirichlet faces count; zero off the unknowns). The operator is then
 *   (A x)_c = diag_c x_c - sum over the 6 neighbours of coupling * x_nb
 * and never reads flags, faces or box edges: a neighbour index wraps on every axis, which is
 * right on a periodic axis and multiplies a zero coupling on any other.
 *
 * Red cells have (x + y + z) even. The sweeps work in place. With nu = sweeps, the cycle is
 *   pre  (R B)^nu from zero, post (B R)^nu -- the mirror image, so it stays symmetric for CG.
 * Three things are skipped because their result is known:
 *   - the first R from zero is pointwise, so it is fused with the first B (ZERO_RB);
 *   - after a B sweep the residual is zero on every black cell: only red ones restrict;
 *   - the first post sweep (B) overwrites black cells without reading them: only red ones
 *     are prolonged.
 * The tail (poisson-tail.ts) keeps its damped-Jacobi cycle, which is symmetric too.
 */
const PACKED_WGSL = (level: string, x: (i: string) => string): string => `
fn offsum(c: vec3u, i: u32, cf: vec4f) -> f32 {
  let d = ${level}.dims;
  let nxy = d.x * d.y;
  let n = ${level}.numCells;
  let im = select(i - 1u, i + d.x - 1u, c.x == 0u);
  let ip = select(i + 1u, i + 1u - d.x, c.x + 1u == d.x);
  let jm = select(i - d.x, i + nxy - d.x, c.y == 0u);
  let jp = select(i + d.x, i + d.x - nxy, c.y + 1u == d.y);
  let km = select(i - nxy, i + n - nxy, c.z == 0u);
  let kp = select(i + nxy, i + nxy - n, c.z + 1u == d.z);
  return cf.x * ${x("im")} + cf.y * ${x("jm")} + cf.z * ${x("km")}
    + coef[ip].x * ${x("ip")} + coef[jp].y * ${x("jp")} + coef[kp].z * ${x("kp")};
}`;

/** A kernel over one colour of level L: a dense dispatch has one invocation per cell of that
 * colour (rows rounded up), a tiled one skips the other colour. The body sees c, i and cf. */
const HALF_CELLS = "((L.dims.x + 1u) / 2u) * L.dims.y * L.dims.z";
function colorKernel(prefix: string, color: 0 | 1, body: string): Src {
  const load = `  let cf = coef[i];
  if (cf.w <= 0.0) { return; }
${body}`;
  return (tiles) =>
    tiles
      ? kernel(prefix, "", "L", `  let i = id;
  let c = vec3u(LCellCoords(id));
  if (((c.x + c.y + c.z) & 1u) != ${color}u) { return; }
${load}`, { skip: "control" })(true)
      : kernel(prefix, HALF_CELLS, "L", `  let hx = (L.dims.x + 1u) / 2u;
  let row = id / hx;
  var c = vec3u(0u, row % L.dims.y, row / L.dims.y);
  c.x = 2u * (id % hx) + ((c.y + c.z + ${color}u) & 1u);
  if (c.x >= L.dims.x) { return; }
  let i = c.x + L.dims.x * (c.y + L.dims.y * c.z);
${load}`, { skip: "control" })(false);
}

const packedPrefix = (bindings: string[], extra = ""): string => `${HEADER}
@group(0) @binding(0) var<uniform> L: Level;
${bindings.map((b, i) => `@group(0) @binding(${i + 1}) ${b};`).join("\n")}
${levelWgsl("L", "L")}
${extra}`;

const COEF = "var<storage, read> coef: array<vec4f>";
const RBGS = {
  pack: levelKernel(
    `@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> coef: array<vec4f>;`,
    `  if ((flags[id] & 1u) == 0u) { coef[id] = vec4f(0.0); return; }
  let c = LCellCoords(id);
  var cf = vec4f(0.0);
  for (var axis = 0u; axis < 3u; axis = axis + 1u) {
    var up = c;
    up[axis] = up[axis] + 1;
    var low = c;
    low[axis] = low[axis] - 1;
    let bl = beta[LFaceIndex(axis, c)];
    cf.w = cf.w + bl + beta[LFaceIndex(axis, up)];
    if (LInRange(low) && (flags[LCellIndex(low)] & 1u) != 0u) { cf[axis] = bl; }
  }
  coef[id] = cf;`,
  ),
  /** Sparse only, over the previous solve's tiles: a listed cell reads its upper neighbours'
   * couplings, which may lie in a tile no longer listed (and so not repacked). */
  zeroStale: levelKernel(
    `@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read_write> coef: array<vec4f>;`,
    `  if ((flags[id] & 1u) == 0u) { coef[id] = vec4f(0.0); }`,
  ),
  /** R then B from x = 0: red is b / diag, which black recomputes where it reads it. */
  zeroRB: kernel(
    packedPrefix(
      [COEF, "var<storage, read> b: array<f32>", "var<storage, read_write> x: array<f32>"],
      `fn red(i: u32) -> f32 {
  let w = coef[i].w;
  return select(0.0, b[i] / w, w > 0.0);
}
${PACKED_WGSL("L", (i) => `red(${i})`)}`,
    ),
    "L.numCells",
    "L",
    `  let cf = coef[id];
  if (cf.w <= 0.0) { x[id] = 0.0; return; }
  let c = vec3u(LCellCoords(id));
  var v = b[id];
  if (((c.x + c.y + c.z) & 1u) == 1u) { v = v + offsum(c, id, cf); }
  x[id] = v / cf.w;`,
    { skip: "control" },
  ),
  sweep: (color: 0 | 1): Src =>
    colorKernel(
      packedPrefix([COEF, "var<storage, read> b: array<f32>", "var<storage, read_write> x: array<f32>"], PACKED_WGSL("L", (i) => `x[${i}]`)),
      color,
      "  x[i] = (b[i] + offsum(c, i, cf)) / cf.w;",
    ),
  /** The cycle's last sweep (R) on level 0, over every cell, also writing r.z partials. */
  redDot: kernel(
    `${packedPrefix([COEF, "var<storage, read> b: array<f32>", "var<storage, read_write> x: array<f32>"], PACKED_WGSL("L", (i) => `x[${i}]`))}
${wgPartialWgsl(4)}`,
    "L.numCells",
    "L",
    `  let cf = coef[id];
  if (cf.w > 0.0) {
    let c = vec3u(LCellCoords(id));
    var v = 0.0;
    if (((c.x + c.y + c.z) & 1u) == 0u) {
      v = (b[id] + offsum(c, id, cf)) / cf.w;
      x[id] = v;
    } else {
      v = x[id];
    }
    contrib = b[id] * v;
  }`,
    { dot: true, skip: "control" },
  ),
  /** Residual and restriction: b_c = 1/2 * sum of the red children's residuals. */
  restrict: coarseKernel(
    `@group(0) @binding(2) var<storage, read> coef: array<vec4f>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> coarseB: array<f32>;
${PACKED_WGSL("F", (i) => `x[${i}]`)}`,
    `  let cc = CCellCoords(id);
  var sum = 0.0;
  for (var n = 0u; n < 4u; n = n + 1u) {
    // The children with an even coordinate sum: (0,0,0), (1,1,0), (1,0,1), (0,1,1).
    let fc = 2 * cc + vec3i(i32(n == 1u || n == 2u), i32(n == 1u || n == 3u), i32(n >= 2u));
    if (!FInBox(fc)) { continue; }
    let i = FCellIndex(fc);
    let cf = coef[i];
    if (cf.w > 0.0) { sum = sum + b[i] - (cf.w * x[i] - offsum(vec3u(fc), i, cf)); }
  }
  coarseB[id] = 0.5 * sum;`,
    "C.numCells",
    { skip: "control" },
  ),
  prolongRed: colorKernel(
    packedPrefix([COEF, "var<storage, read> coarseX: array<f32>", "var<storage, read_write> x: array<f32>"]),
    0,
    `  let cd = (L.dims + vec3u(1u)) / 2u;
  let p = c / 2u;
  x[i] = x[i] + coarseX[p.x + cd.x * (p.y + cd.y * p.z)];`,
  ),
  /** CG_FUSED.applyADot on the packed coefficients. */
  applyADot(update: { parity: 0 | 1; relativeRz: string } | null): Src {
    const rzOld = update?.parity === 0 ? POISSON_SCALAR.RZ0 : POISSON_SCALAR.RZ1;
    const rzNew = update?.parity === 0 ? POISSON_SCALAR.RZ1 : POISSON_SCALAR.RZ0;
    const bindings = [
      COEF,
      ...(update
        ? ["var<storage, read> scalars: array<f32>", "var<storage, read> z: array<f32>", "var<storage, read> dOld: array<f32>", "var<storage, read_write> dNew: array<f32>"]
        : ["var<storage, read> d: array<f32>"]),
      "var<storage, read_write> q: array<f32>",
    ];
    return kernel(
      `${packedPrefix(
        bindings,
        `${update ? "var<private> cgBeta: f32;\nfn dAt(i: u32) -> f32 { return z[i] + cgBeta * dOld[i]; }" : "fn dAt(i: u32) -> f32 { return d[i]; }"}
${PACKED_WGSL("L", (i) => `dAt(${i})`)}`,
      )}
${wgPartialWgsl(bindings.length + 1)}`,
      "L.numCells",
      "L",
      `  let cf = coef[id];
  if (cf.w <= 0.0) {
${update ? "    dNew[id] = 0.0;" : ""}
    q[id] = 0.0;
  } else {
    let dc = dAt(id);
${update ? "    dNew[id] = dc;" : ""}
    let qv = cf.w * dc - offsum(vec3u(LCellCoords(id)), id, cf);
    q[id] = qv;
    contrib = dc * qv;
  }`,
      {
        dot: true,
        // The loop's r.z finish has flagged convergence before this runs, so the update needs
        // no converged branch of its own.
        skip: update ? "scalars" : "control",
        preamble: update
          ? `  let old = scalars[${rzOld}u];
  cgBeta = select(0.0, scalars[${rzNew}u] / old, abs(old) > 1e-30);`
          : "",
      },
    );
  },
};

/** In the CG loop's r.z finish (li == 0, sums[0] = r.z): flag convergence. */
function CONVERGE_WGSL(relativeRz: string): string {
  return `    if (sums[0] <= ${relativeRz} * scalars[${POISSON_SCALAR.RZ_INIT}u]) { scalars[${POISSON_SCALAR.CONVERGED}u] = 1.0; }`;
}

const FINISH_SOLVE = `@group(0) @binding(0) var<storage, read_write> scalars: array<f32>;
@compute @workgroup_size(1)
fn main() { scalars[${POISSON_SCALAR.CONVERGED}u] = 0.0; }`;

/** TileList mark (see SPARSE): a tile is active if it holds an unknown of level 0. */
const MARK_UNKNOWN_TILES = `${LEVEL.wgsl("Level")}
@group(0) @binding(2) var<uniform> L: Level;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
${tileWgsl("L.dims")}
fn tileActive(t: u32) -> bool {
  for (var k = 0u; k < ${WG}u; k = k + 1u) {
    let id = tileCell(t, k);
    if (id != ${NO_CELL}u && (flags[id] & 1u) != 0u) { return true; }
  }
  return false;
}`;

/** Zeroes x off the unknowns (flags as they are now) in the listed tiles -- run over the
 * previous solve's list, before it is rebuilt (see SPARSE). */
const ZERO_STALE = levelKernel(
  `@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;`,
  `  if ((flags[id] & 1u) == 0u) { x[id] = 0.0; }`,
);

interface LevelBuffers {
  dims: Dims;
  numCells: number;
  numFaces: number;
  uniform: GPUBuffer;
  flags: BindingResource;
  beta: BindingResource;
  invDiag: BindingResource;
  b: BindingResource;
  xa: BindingResource;
  xb: BindingResource;
  /** Residual, restricted to the next level's b. */
  r: BindingResource;
}

/** One level's V-cycle steps -- only those the fusion set and the level's place use. */
interface VCycleKernels {
  fromZero?: BoundKernel;
  smoothAB?: BoundKernel;
  smoothBA?: BoundKernel;
  residual?: BoundKernel;
  restrict?: BoundKernel;
  prolong?: BoundKernel;
  smoothTwice?: BoundKernel;
  prolongSmooth?: BoundKernel;
  /** Red-black cycle (see RBGS). */
  rb?: { zeroRB: BoundKernel; red: BoundKernel; black: BoundKernel; restrict?: BoundKernel; prolongRed?: BoundKernel };
  /** Block fusion (see BLOCK): the down and up halves, and their workgroup grid. */
  down?: BoundKernel;
  up?: BoundKernel;
  blocks?: [number, number, number];
}

/** The CG loop's dot products and direction update: fused into the stencil passes (see
 * CG_FUSED), or as separate kernels and reductions. */
type CgLoop =
  | {
      fused: true;
      /** A d + d.q partials, first iteration and (by parity) with the direction update. */
      applyFirst: BoundKernel;
      applyUpdate: [BoundKernel, BoundKernel];
      /** The last level-0 sweep + r.z partials. */
      smoothDot: BoundKernel;
      finish: { pap: BoundKernel; rz: [BoundKernel, BoundKernel]; rzLoop: [BoundKernel, BoundKernel]; rzInit: BoundKernel };
    }
  | {
      fused: false;
      applyA: BoundKernel;
      updateD: [BoundKernel, BoundKernel];
      rz: [BoundReduction, BoundReduction];
      rzInit: BoundReduction;
      dAd: BoundReduction;
    };

const FUSIONS = new Set(["smooth", "prolong", "cg", "block"]);

function parseFusion(option: string | undefined, numCells: number): Set<string> {
  const spec = option ?? (numCells <= CG_FUSION_MAX_CELLS ? "smooth,prolong,block,cg" : "smooth,prolong,block");
  const names = spec.split(",").map((f) => f.trim()).filter((f) => f && f !== "none");
  const unknown = names.filter((f) => !FUSIONS.has(f));
  if (unknown.length) throw new Error(`GridPoissonSolver: unknown fusion ${unknown.join(", ")} (expected a comma-separated subset of ${[...FUSIONS].join(", ")}, or "none")`);
  return new Set(names);
}

export class GridPoissonSolver {
  readonly dims: Dims;
  readonly numCells: number;
  readonly preconditioner: Preconditioner;
  readonly smoother: "jacobi" | "rbgs";
  /** Fixed per-solve CG iteration count (settable between solves). */
  maxIterations: number;
  /** Diagnostic scalars (see POISSON_SCALAR): r.z at start (RZ_INIT) and in the last two
   * iterations (RZ0/RZ1) -- read these to check convergence. */
  readonly scalars: GPUBuffer;
  /** The CG vectors (residual r, preconditioned residual z, direction d, A d = q) -- for
   * tests and diagnostics. After a solve with maxIterations = 0 from x = 0, z = M b: the
   * preconditioner applied to the right-hand side. (With the "cg" fusion the direction
   * ping-pongs with a private second buffer, so d holds it only after even iteration counts.) */
  readonly vectors: { r: GPUBuffer; z: GPUBuffer; d: GPUBuffer; q: GPUBuffer };

  private readonly pipelines: PipelineCache;
  private readonly levels: LevelBuffers[];
  /** Buffers this solver created (not the caller's io buffers), for destroy(). */
  private readonly owned: GPUBuffer[] = [];
  private readonly reductions: BoundReduction[] = [];

  private readonly totalLevels: number;
  private readonly fusion: Set<string>;
  private readonly coarsestSweeps: number;
  private readonly sweeps: number;
  private readonly tailWorkgroupSize: number;
  /** Index of the first level handled by the tail kernels, or -1. */
  private readonly tailStart: number;
  /** Level 0's active-tile list, and the pass zeroing stale x (null unless "sparse"). */
  private readonly sparse: { tiles: TileList; zeroStale: BoundKernel; zeroStaleCoef: BoundKernel | null } | null;
  /** Clears the convergence flag after the loop (see CONTROL_WGSL). */
  private readonly finishSolve: BoundKernel;
  private readonly k: {
    fineInvDiag: BoundKernel | null;
    /** Packs each red-black level's coefficients (empty for Jacobi). */
    pack: BoundKernel[];
    cgInit: BoundKernel;
    seedDirection: BoundKernel;
    updateXR: [BoundKernel, BoundKernel];
    cg: CgLoop;
    jacobi: BoundKernel | null;
    /** Mean removal (singular systems only): sum b, count unknowns, subtract; sum x, subtract. */
    mean: { sumB: BoundReduction; unknowns: BoundReduction; removeB: BoundKernel; sumX: BoundReduction; removeX: BoundKernel } | null;
    hierarchy: { coarsenFlags: BoundKernel; coarsenBeta: BoundKernel; invDiag: BoundKernel | null }[];
    /** Single-workgroup kernels for the coarse tail (null when there is none). */
    tail: { setup: BoundKernel; vcycle: BoundKernel } | null;
    vcycle: VCycleKernels[];
  };

  constructor(device: GPUDevice, pipelines: PipelineCache, dims: Dims, io: GridPoissonIO, options: GridPoissonOptions) {
    const bufferOf = (r: BindingResource) => ("buffer" in r ? r.buffer : r);
    if (bufferOf(io.rhs) === bufferOf(io.x)) {
      // WebGPU forbids binding one buffer as writable and read-only storage in the same
      // dispatch -- even at disjoint ranges -- and the setup kernel reads rhs while writing x.
      // Without this check it surfaces much later as an opaque "invalid command buffer".
      throw new Error("GridPoissonSolver: rhs and x must be separate GPUBuffers (not sub-ranges of one buffer).");
    }
    this.dims = dims;
    this.pipelines = pipelines;
    this.numCells = dims[0] * dims[1] * dims[2];
    this.preconditioner = options.preconditioner ?? "multigrid";
    this.maxIterations = options.maxIterations;
    const singular = options.singular ?? false;
    this.sweeps = Math.max(1, Math.round(options.sweeps ?? RBGS_SWEEPS));
    const label = options.label ?? "poisson";
    const relativeRz = (options.relativeRz ?? 1e-10).toExponential();
    const own = (b: GPUBuffer) => (this.owned.push(b), b);
    const reduction = (r: BoundReduction) => (this.reductions.push(r), r);
    const cellBuf = (n: number, name: string) => own(createStorageBuffer(device, n * 4, 0, `${label}/${name}`));
    const periodic = options.periodic ?? [false, false, false];
    const anyPeriodic = periodic.some(Boolean);
    const periodicKey = anyPeriodic ? `/per${periodic.map(Number).join("")}` : "";
    const levelUniform = (d: Dims, l: number) => {
      const [nu, nv, nw] = faceCounts(d);
      return own(createUniformBuffer(
        device,
        LEVEL.pack({ dims: d, numCells: d[0] * d[1] * d[2], offV: nu, offW: nu + nv, numFaces: nu + nv + nw, periodic: periodic.map(Number) }),
        `${label}/level${l}`,
      ));
    };

    // Solver-owned CG vectors.
    const r = cellBuf(this.numCells, "r");
    const z = cellBuf(this.numCells, "z");
    const d = cellBuf(this.numCells, "d");
    const q = cellBuf(this.numCells, "q");
    this.vectors = { r, z, d, q };
    // Also bound as a uniform (`control`, see CONTROL_WGSL).
    this.scalars = own(createStorageBuffer(device, CONTROL_BYTES, GPUBufferUsage.UNIFORM, `${label}/scalars`));

    // Level 0 is the caller's grid; the V-cycle's level-0 right-hand side is the CG residual r
    // and its output is z.
    const allDims = this.preconditioner === "multigrid" ? levelDims(dims, anyPeriodic ? periodic : undefined) : [dims];
    this.totalLevels = allDims.length;
    this.fusion = parseFusion(options.fusion, this.numCells);
    this.coarsestSweeps = Math.max(2, 2 * Math.round((options.coarsestSweeps ?? COARSEST_SWEEPS) / 2));
    this.tailWorkgroupSize = options.tailWorkgroupSize ?? TAIL_WG;
    const tailCells = options.tailCells ?? 1024;
    // Never level 0 (findIndex starts the tail at l > 0).
    this.tailStart = this.preconditioner === "multigrid" && tailCells > 0 ? allDims.findIndex((d, l) => l > 0 && d[0] * d[1] * d[2] <= tailCells) : -1;
    const evenWraps = allDims.slice(0, this.tailStart >= 0 ? this.tailStart : undefined).every((d) => d.every((n, a) => !periodic[a] || n % 2 === 0));
    const coefFits = this.numCells * 16 <= Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
    const jacobiOnly = options.fusion !== undefined || options.omega !== undefined;
    this.smoother = options.smoother ?? (allDims.length > 1 && evenWraps && coefFits && !jacobiOnly ? "rbgs" : "jacobi");
    const rbgs = this.smoother === "rbgs";
    // The tail's levels share packed buffers; the first tail level is also bound on its own
    // (as the leading segment of each) by the per-level kernels that restrict into it and
    // prolong out of it.
    const tail = this.tailStart >= 0 ? packTail(allDims.slice(this.tailStart)) : null;
    const packed = tail && {
      flags: cellBuf(tail.totalCells, "tail/flags"),
      beta: own(createStorageBuffer(device, tail.totalFaces * 4, 0, `${label}/tail/beta`)),
      invDiag: cellBuf(tail.totalCells, "tail/invDiag"),
      b: cellBuf(tail.totalCells, "tail/b"),
      xa: cellBuf(tail.totalCells, "tail/xa"),
      xb: cellBuf(tail.totalCells, "tail/xb"),
      r: cellBuf(tail.totalCells, "tail/r"),
    };
    const segment = (buffer: GPUBuffer, count: number): GPUBufferBinding => ({ buffer, offset: 0, size: count * 4 });
    this.levels = allDims.slice(0, this.tailStart >= 0 ? this.tailStart + 1 : undefined).map((ld, l) => {
      const n = ld[0] * ld[1] * ld[2];
      const [nu, nv, nw] = faceCounts(ld);
      const numFaces = nu + nv + nw;
      if (packed && l === this.tailStart) {
        return {
          dims: ld,
          numCells: n,
          numFaces,
          uniform: levelUniform(ld, l),
          flags: segment(packed.flags, n),
          beta: segment(packed.beta, numFaces),
          invDiag: segment(packed.invDiag, n),
          b: segment(packed.b, n),
          xa: segment(packed.xa, n),
          xb: segment(packed.xb, n),
          r: segment(packed.r, n),
        };
      }
      // The red-black cycle is in place and packs its coefficients: no Jacobi scratch.
      const scratch = rbgs ? 1 : n;
      return {
        dims: ld,
        numCells: n,
        numFaces,
        uniform: levelUniform(ld, l),
        flags: l === 0 ? io.flags : cellBuf(n, `flags${l}`),
        beta: l === 0 ? io.beta : own(createStorageBuffer(device, numFaces * 4, 0, `${label}/beta${l}`)),
        invDiag: cellBuf(scratch, `invDiag${l}`),
        b: l === 0 ? r : cellBuf(n, `b${l}`),
        xa: cellBuf(scratch, `xa${l}`),
        xb: l === 0 ? z : cellBuf(n, `xb${l}`),
        r: cellBuf(scratch, `r${l}`),
      };
    });
    const L0 = this.levels[0]!;
    // Levels the red-black cycle runs on: all above the tail, or all when there is none.
    const rbLevels = rbgs ? this.levels.slice(0, this.tailStart >= 0 ? this.tailStart : undefined) : [];
    if (rbgs && this.preconditioner !== "multigrid") throw new Error("GridPoissonSolver: the rbgs smoother needs the multigrid preconditioner.");
    if (rbLevels.some((Lv) => Lv.dims.some((n, a) => periodic[a] && n % 2 === 1))) {
      throw new Error("GridPoissonSolver: the rbgs smoother needs an even number of cells along every periodic axis, on every level above the tail.");
    }
    const coefs = rbLevels.map((Lv, l) => own(createStorageBuffer(device, Lv.numCells * 16, 0, `${label}/coef${l}`)));
    // "cg" fusion needs a multigrid V-cycle with a per-level level 0 (its last sweep writes
    // the r.z partials). Sparse level 0 needs the fusion: its dot products come from the
    // tile loop's partials.
    const cgCapable = this.preconditioner === "multigrid" && this.levels.length > 1;
    if (rbgs && !cgCapable) throw new Error("GridPoissonSolver: the rbgs smoother needs a grid that coarsens at least once.");
    const sparse = options.sparse ?? false;
    if (sparse && anyPeriodic) throw new Error("GridPoissonSolver: sparse does not support periodic axes (its tile list has no wrap).");
    if (sparse && !cgCapable) throw new Error("GridPoissonSolver: sparse needs the multigrid preconditioner with at least two per-level levels.");
    const fuseCg = cgCapable && (rbgs || sparse || this.fusion.has("cg"));
    const numTiles = tileDims(dims).reduce((a, b) => a * b);
    const partialGrid = computeDispatchGrid(Math.ceil(this.numCells / WG))!;
    const partialCount = sparse ? SPARSE_GROUPS : partialGrid.x * partialGrid.y;
    const partials = fuseCg ? cellBuf(sparse ? TILE_LIST_BASE + 1 + numTiles : paddedPartials(partialCount), "partials") : null;

    // Every kernel source sees the smoother weight as the WGSL constant OMEGA.
    const omega = options.omega ?? SMOOTH_OMEGA;
    const control = { buffer: this.scalars, size: CONTROL_BYTES };
    const bind = (key: string, src: string, buffers: BindingResource[]) => {
      const entries: (BindingResource | null)[] = [...buffers];
      if (src.includes("var<uniform> control")) {
        while (entries.length < CONTROL_BINDING) entries.push(null);
        entries[CONTROL_BINDING] = control;
      }
      return pipelines.bind(pipelines.getPipeline(`${label}/${key}/w${omega}`, `const OMEGA: f32 = ${omega.toFixed(8)};\n${src}`), entries, `${label}/${key}`);
    };
    this.finishSolve = bind("finishSolve", FINISH_SOLVE, [this.scalars]);
    // Level 0's kernels visit the active tiles when sparse; every other level's, all cells.
    const activeTiles: BindingResource | null = sparse && partials ? { buffer: partials, offset: TILE_LIST_BASE * 4, size: (1 + numTiles) * 4 } : null;
    const bind0 = (key: string, src: Src, buffers: BindingResource[]) => {
      if (!activeTiles) return bind(key, src(false), buffers);
      const code = src(true);
      return bind(`${key}/tiles`, code, usesPartials(code) ? buffers : [...buffers, activeTiles]);
    };
    const bindAt = (l: number) => (l === 0 ? bind0 : (key: string, src: Src, buffers: BindingResource[]) => bind(key, src(false), buffers));
    if (activeTiles) {
      const tiles = new TileList(device, pipelines, {
        label: `${label}/tiles`,
        numTiles,
        list: activeTiles,
        mark: { key: "unknowns", wgsl: MARK_UNKNOWN_TILES, buffers: [L0.uniform, L0.flags] },
      });
      // The first solve's zeroStale then covers every tile.
      tiles.listAll();
      this.sparse = { tiles, zeroStale: bind0("zeroStale", ZERO_STALE, [L0.uniform, L0.flags, io.x]), zeroStaleCoef: rbgs ? bind0("rbgs/zeroStale", RBGS.zeroStale, [L0.uniform, L0.flags, coefs[0]!]) : null };
    } else {
      this.sparse = null;
    }

    const dot = new GpuReduction(device, pipelines, {
      label: `${label}/dot`,
      inputs: [{ name: "a", type: "f32" }, { name: "b", type: "f32" }],
      map: "a[i] * b[i]",
      combine: "sum",
    });
    const sumMasked = (name: string) =>
      new GpuReduction(device, pipelines, {
        label: `${label}/sum${name}`,
        inputs: [{ name: "v", type: "f32" }, { name: "flags", type: "u32" }],
        map: "select(0.0, v[i], (flags[i] & 1u) != 0u)",
        combine: "sum",
      });
    const d1 = fuseCg ? cellBuf(this.numCells, "d1") : d;
    /** Iteration parity p's search direction (always `d` unfused). */
    const dOf = (p: 0 | 1) => (p === 0 ? d : d1);
    // relativeRz is baked into these kernels' WGSL, so it is part of their keys.
    const rzKey = `rz${relativeRz}`;
    const finish = (name: string, slot: number, converge = false) =>
      bind(
        `cg/finish${partialCount}/${name}${converge ? `/converge/${rzKey}` : ""}`,
        CG_FUSED.finish(partialCount, slot, converge ? relativeRz : undefined),
        [partials!, this.scalars],
      );

    this.k = {
      fineInvDiag: rbgs ? null : bind0("invDiag", SOURCES.invDiag, [L0.uniform, L0.beta, L0.flags, L0.invDiag]),
      pack: rbLevels.map((Lv, l) => bindAt(l)("rbgs/pack", RBGS.pack, [Lv.uniform, Lv.beta, Lv.flags, coefs[l]!])),
      cgInit: bind0("cgInit", SOURCES.cgInit, [L0.uniform, L0.beta, L0.flags, io.rhs, io.x, r]),
      seedDirection: bind0("seedDirection", SEED_DIRECTION, [L0.uniform, z, d, this.scalars]),
      updateXR: [0, 1].map((p) =>
        bind0(`updateXR${p}/${rzKey}`, updateXRSource(p as 0 | 1, relativeRz), [L0.uniform, this.scalars, dOf(p as 0 | 1), q, io.x, r]),
      ) as [BoundKernel, BoundKernel],
      cg: fuseCg
        ? {
            fused: true,
            applyFirst: rbgs
              ? bind0("rbgs/applyADot", RBGS.applyADot(null), [L0.uniform, coefs[0]!, d, q, partials!])
              : bind0("cg/applyADot", CG_FUSED.applyADot(null), [L0.uniform, L0.beta, L0.flags, d, q, partials!]),
            // Iteration parity j applies the update the previous iteration (parity 1 - j)
            // would have: its rz slots, from d(1 - j) into d(j).
            applyUpdate: [0, 1].map((j) =>
              rbgs
                ? bind0(`rbgs/applyADotUpdate${j}`, RBGS.applyADot({ parity: (1 - j) as 0 | 1, relativeRz }), [L0.uniform, coefs[0]!, this.scalars, z, dOf((1 - j) as 0 | 1), dOf(j as 0 | 1), q, partials!])
                : bind0(`cg/applyADotUpdate${j}/${rzKey}`, CG_FUSED.applyADot({ parity: (1 - j) as 0 | 1, relativeRz }), [
                L0.uniform,
                L0.beta,
                L0.flags,
                this.scalars,
                z,
                dOf((1 - j) as 0 | 1),
                dOf(j as 0 | 1),
                q,
                partials!,
              ]),
            ) as [BoundKernel, BoundKernel],
            smoothDot: rbgs ? bind0("rbgs/redDot", RBGS.redDot, [L0.uniform, coefs[0]!, L0.b, L0.xb, partials!]) : bind0("cg/smoothDot", CG_FUSED.smoothDot, [L0.uniform, L0.beta, L0.flags, L0.invDiag, L0.b, L0.xa, L0.xb, partials!]),
            finish: {
              pap: finish("pap", POISSON_SCALAR.PAP),
              rz: [finish("rz0", POISSON_SCALAR.RZ0), finish("rz1", POISSON_SCALAR.RZ1)],
              // In the loop, also testing convergence (see CONVERGE_WGSL).
              rzLoop: [finish("rz0", POISSON_SCALAR.RZ0, true), finish("rz1", POISSON_SCALAR.RZ1, true)],
              rzInit: finish("rzInit", POISSON_SCALAR.RZ_INIT),
            },
          }
        : {
            fused: false,
            applyA: bind0("applyA", SOURCES.applyA, [L0.uniform, L0.beta, L0.flags, d, q]),
            updateD: [0, 1].map((p) => bind0(`updateD${p}/${rzKey}`, updateDSource(p as 0 | 1, relativeRz), [L0.uniform, this.scalars, z, d])) as [BoundKernel, BoundKernel],
            rz: [reduction(dot.bind([r, z], this.numCells, this.scalars, POISSON_SCALAR.RZ0)), reduction(dot.bind([r, z], this.numCells, this.scalars, POISSON_SCALAR.RZ1))],
            rzInit: reduction(dot.bind([r, z], this.numCells, this.scalars, POISSON_SCALAR.RZ_INIT)),
            dAd: reduction(dot.bind([d, q], this.numCells, this.scalars, POISSON_SCALAR.PAP)),
          },
      jacobi: this.preconditioner === "jacobi" ? bind0("jacobi", SOURCES.jacobi, [L0.uniform, L0.invDiag, r, z]) : null,
      mean: singular
        ? {
            sumB: reduction(sumMasked("B").bind([io.rhs, io.flags], this.numCells, this.scalars, POISSON_SCALAR.SUM_B)),
            unknowns: reduction(
              new GpuReduction(device, pipelines, { label: `${label}/unknowns`, inputs: [{ name: "flags", type: "u32" }], map: "f32(flags[i] & 1u)", combine: "sum" }).bind(
                [io.flags],
                this.numCells,
                this.scalars,
                POISSON_SCALAR.UNKNOWNS,
              ),
            ),
            removeB: bind0("removeMeanB", removeMeanSource(POISSON_SCALAR.SUM_B), [L0.uniform, this.scalars, L0.flags, io.rhs]),
            sumX: reduction(sumMasked("X").bind([io.x, io.flags], this.numCells, this.scalars, POISSON_SCALAR.SUM_X)),
            removeX: bind0("removeMeanX", removeMeanSource(POISSON_SCALAR.SUM_X), [L0.uniform, this.scalars, L0.flags, io.x]),
          }
        : null,
      hierarchy: this.levels.slice(1).map((C, i) => {
        const F = this.levels[i]!;
        return {
          coarsenFlags: bind("coarsenFlags", TRANSFER.coarsenFlags, [F.uniform, C.uniform, F.flags, C.flags]),
          coarsenBeta: bind("coarsenBeta", TRANSFER.coarsenBeta, [F.uniform, C.uniform, F.beta, C.beta]),
          // The first tail level's inverse diagonal is built by the tail setup kernel.
          invDiag: rbgs || i + 1 === this.tailStart ? null : bind("invDiag", SOURCES.invDiag(false), [C.uniform, C.beta, C.flags, C.invDiag]),
        };
      }),
      tail:
        tail && packed
          ? {
              setup: bind(`tailSetup/${allDims.slice(this.tailStart).join("|")}/${this.tailWorkgroupSize}${periodicKey}`, tailSetupSource(tail.levels, this.tailWorkgroupSize, periodic), [packed.flags, packed.beta, packed.invDiag]),
              vcycle: bind(
                `tailVCycle/${allDims.slice(this.tailStart).join("|")}/${this.coarsestSweeps}/${this.tailWorkgroupSize}${periodicKey}`,
                tailVCycleSource(tail.levels, omega, this.coarsestSweeps, CONTROL_WGSL, this.tailWorkgroupSize, periodic),
                [packed.flags, packed.beta, packed.invDiag, packed.b, packed.xa, packed.xb, packed.r],
              ),
            }
          : null,
      vcycle: this.levels.map((Lv, l) => {
        const C = this.levels[l + 1];
        const bindL = bindAt(l);
        // The tail runs the first tail level's whole V-cycle; Jacobi runs no V-cycle.
        if (l === this.tailStart || this.preconditioner === "jacobi") return {};
        if (rbgs) {
          const coef = coefs[l]!;
          return {
            rb: {
              zeroRB: bindL("rbgs/zeroRB", RBGS.zeroRB, [Lv.uniform, coef, Lv.b, Lv.xb]),
              red: bindL("rbgs/red", RBGS.sweep(0), [Lv.uniform, coef, Lv.b, Lv.xb]),
              black: bindL("rbgs/black", RBGS.sweep(1), [Lv.uniform, coef, Lv.b, Lv.xb]),
              ...(C && {
                restrict: bind("rbgs/restrict", RBGS.restrict, [Lv.uniform, C.uniform, coef, Lv.b, Lv.xb, C.b]),
                prolongRed: bindL("rbgs/prolongRed", RBGS.prolongRed, [Lv.uniform, coef, C.xb, Lv.xb]),
              }),
            },
          };
        }
        // The coarser level's V-cycle result (see BLOCK: in xa when that level is block-fused).
        const coarseResult = C && this.blockFused(l + 1) ? C.xa : C?.xb;
        if (C && this.blockFused(l)) {
          return {
            down: bind("block/down", BLOCK.down, [Lv.uniform, C.uniform, Lv.beta, Lv.flags, Lv.invDiag, Lv.b, Lv.xb, C.b]),
            up: bind("block/up", BLOCK.up, [Lv.uniform, C.uniform, Lv.beta, Lv.flags, Lv.invDiag, Lv.b, Lv.xb, coarseResult!, Lv.xa]),
            blocks: C.dims.map((d) => Math.ceil(d / BLOCK_COARSE)) as [number, number, number],
          };
        }
        const smoothAB = () => bindL("smooth", SOURCES.smooth, [Lv.uniform, Lv.beta, Lv.flags, Lv.invDiag, Lv.b, Lv.xa, Lv.xb]);
        const smoothBA = () => bindL("smooth", SOURCES.smooth, [Lv.uniform, Lv.beta, Lv.flags, Lv.invDiag, Lv.b, Lv.xb, Lv.xa]);
        const fromZero = () => bindL("smoothFromZero", SOURCES.smoothFromZero, [Lv.uniform, Lv.flags, Lv.invDiag, Lv.b, Lv.xa]);
        if (!C) return { fromZero: fromZero(), smoothAB: smoothAB(), smoothBA: smoothBA() };
        const smoothFused = this.fusion.has("smooth");
        const prolongFused = this.fusion.has("prolong");
        return {
          ...(smoothFused
            ? { smoothTwice: bindL("smoothTwiceFromZero", FUSED.smoothTwiceFromZero, [Lv.uniform, Lv.beta, Lv.flags, Lv.invDiag, Lv.b, Lv.xb]) }
            : { fromZero: fromZero() }),
          residual: bindL("residual", SOURCES.residual, [Lv.uniform, Lv.beta, Lv.flags, Lv.b, Lv.xb, Lv.r]),
          restrict: bind("restrict", TRANSFER.restrict, [Lv.uniform, C.uniform, Lv.flags, Lv.r, C.b]),
          ...(prolongFused
            ? { prolongSmooth: bindL("prolongSmooth", FUSED.prolongSmooth, [Lv.uniform, C.uniform, Lv.beta, Lv.flags, Lv.invDiag, Lv.b, Lv.xb, coarseResult!, Lv.xa]) }
            : { prolong: bindL("prolongAdd", TRANSFER.prolongAdd, [Lv.uniform, C.uniform, Lv.flags, coarseResult!, Lv.xb]), smoothBA: smoothBA() }),
          // The final sweep (level 0's is smoothDot when the CG loop is fused); also the
          // second pre-smooth when unfused.
          ...(l === 0 && fuseCg && smoothFused ? {} : { smoothAB: smoothAB() }),
        };
      }),
    };
  }

  /** Frees the buffers the solver allocated (never the caller's io buffers). */
  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
    for (const r of this.reductions.splice(0)) r.destroy();
    this.sparse?.tiles.destroy();
  }

  /** Number of multigrid levels (1 with the Jacobi preconditioner). */
  get levelCount(): number {
    return this.totalLevels;
  }

  /** A dispatch over `count` cells (or faces), one invocation each. */
  private run(pass: GPUComputePassEncoder, kernel: BoundKernel, count: number): void {
    this.pipelines.runLinear(pass, kernel, count, WG);
  }

  /** A single-workgroup dispatch. */
  private runOnce(pass: GPUComputePassEncoder, kernel: BoundKernel): void {
    this.pipelines.run(pass, kernel, 1);
  }

  /** Dispatches a kernel over level l's cells: all of them, or level 0's active tiles. */
  private runLevel(pass: GPUComputePassEncoder, kernel: BoundKernel | undefined, l: number): void {
    if (!kernel) throw new Error(`GridPoissonSolver: level ${l} kernel not built for this configuration`);
    if (l === 0 && this.sparse) this.pipelines.run(pass, kernel, SPARSE_GROUPS);
    else this.run(pass, kernel, this.levels[l]!.numCells);
  }

  /** Dispatches a red-black kernel over one colour of level l (see colorKernel). */
  private runColor(pass: GPUComputePassEncoder, kernel: BoundKernel, l: number): void {
    if (l === 0 && this.sparse) return this.pipelines.run(pass, kernel, SPARSE_GROUPS);
    const [nx, ny, nz] = this.levels[l]!.dims;
    this.run(pass, kernel, Math.ceil(nx / 2) * ny * nz);
  }

  /** Level l's red-black V-cycle (see RBGS): result in xb. */
  private vCycleRb(pass: GPUComputePassEncoder, l: number, k: NonNullable<VCycleKernels["rb"]>): void {
    const pairs = (count: number) => {
      for (let s = 0; s < count; s++) {
        this.runColor(pass, k.red, l);
        this.runColor(pass, k.black, l);
      }
    };
    this.runLevel(pass, k.zeroRB, l);
    if (!k.restrict || !k.prolongRed) {
      // Coarsest level: (R B)^n (B R)^n, whose two middle B sweeps are one.
      pairs(2 * this.coarsestSweeps - 2);
      this.runColor(pass, k.red, l);
      return;
    }
    pairs(this.sweeps - 1);
    this.run(pass, k.restrict, this.levels[l + 1]!.numCells);
    this.vCycle(pass, l + 1);
    this.runColor(pass, k.prolongRed, l);
    this.runColor(pass, k.black, l);
    pairs(this.sweeps - 1);
    if (l === 0 && this.k.cg.fused) this.runLevel(pass, this.k.cg.smoothDot, 0);
    else this.runColor(pass, k.red, l);
  }

  private precondition(pass: GPUComputePassEncoder): void {
    if (this.k.jacobi) {
      this.runLevel(pass, this.k.jacobi, 0);
      return;
    }
    this.vCycle(pass, 0);
  }

  /** Whether level l's V-cycle runs as the two block-fused dispatches (see BLOCK): a level
   * between level 0 and the tail (or the coarsest level), with the "block" fusion. */
  private blockFused(l: number): boolean {
    const last = this.tailStart >= 0 ? this.tailStart : this.levels.length - 1;
    return this.smoother === "jacobi" && this.fusion.has("block") && this.preconditioner === "multigrid" && l >= 1 && l < last;
  }

  /** Symmetric V-cycle (see poisson-reference.ts vCycle): result in level l's xb (xa when
   * block-fused). */
  private vCycle(pass: GPUComputePassEncoder, l: number): void {
    const k = this.k.vcycle[l]!;
    if (this.k.tail && l === this.tailStart) {
      this.runOnce(pass, this.k.tail.vcycle);
      return;
    }
    if (k.rb) {
      this.vCycleRb(pass, l, k.rb);
      return;
    }
    if (k.down && k.up && k.blocks) {
      this.pipelines.run(pass, k.down, ...k.blocks);
      this.vCycle(pass, l + 1);
      this.pipelines.run(pass, k.up, ...k.blocks);
      return;
    }
    if (l === this.levels.length - 1) {
      // coarsestSweeps is even: from-zero into xa, then an odd number of ping-pong sweeps
      // leaves the result in xb.
      this.runLevel(pass, k.fromZero, l);
      for (let s = 1; s < this.coarsestSweeps; s++) this.runLevel(pass, s % 2 === 1 ? k.smoothAB : k.smoothBA, l);
      return;
    }
    if (k.smoothTwice) {
      this.runLevel(pass, k.smoothTwice, l);
    } else {
      this.runLevel(pass, k.fromZero, l);
      this.runLevel(pass, k.smoothAB, l);
    }
    this.runLevel(pass, k.residual, l);
    this.run(pass, k.restrict!, this.levels[l + 1]!.numCells);
    this.vCycle(pass, l + 1);
    if (k.prolongSmooth) {
      this.runLevel(pass, k.prolongSmooth, l);
    } else {
      this.runLevel(pass, k.prolong, l);
      this.runLevel(pass, k.smoothBA, l);
    }
    this.runLevel(pass, l === 0 && this.k.cg.fused ? this.k.cg.smoothDot : k.smoothAB, l);
  }

  /** Encodes one full solve (hierarchy rebuild from the current beta/flags, mean removal if
   * singular, then maxIterations of preconditioned CG) into `pass`. */
  encode(pass: GPUComputePassEncoder): void {
    if (this.sparse) {
      // Clear x off the unknowns in the last solve's tiles, then list this solve's.
      this.runLevel(pass, this.sparse.zeroStale, 0);
      if (this.sparse.zeroStaleCoef) this.runLevel(pass, this.sparse.zeroStaleCoef, 0);
      this.sparse.tiles.encode(pass);
    }
    if (this.k.fineInvDiag) this.runLevel(pass, this.k.fineInvDiag, 0);
    this.k.hierarchy.forEach((h, i) => {
      const C = this.levels[i + 1]!;
      this.run(pass, h.coarsenFlags, C.numCells);
      this.run(pass, h.coarsenBeta, C.numFaces);
      if (h.invDiag) this.run(pass, h.invDiag, C.numCells);
    });
    this.k.pack.forEach((pack, l) => this.runLevel(pass, pack, l));
    if (this.k.tail) this.runOnce(pass, this.k.tail.setup);
    const mean = this.k.mean;
    if (mean) {
      mean.sumB.encode(pass);
      mean.unknowns.encode(pass);
      this.runLevel(pass, mean.removeB, 0);
      // Re-centre the warm start too. A sealed system fixes the solution only up to a
      // constant, and successive warm-started solves let that constant drift; once it's large,
      // the float32 differences (x_c - x_nb) the whole solve rests on lose their precision
      // (measured in Tide: true residual stuck at 5% while r.z claimed 1e-10 convergence).
      mean.sumX.encode(pass);
      this.runLevel(pass, mean.removeX, 0);
    }
    this.runLevel(pass, this.k.cgInit, 0);
    this.precondition(pass);
    const cg = this.k.cg;
    if (cg.fused) {
      this.runOnce(pass, cg.finish.rz[0]);
      this.runOnce(pass, cg.finish.rzInit);
    } else {
      cg.rz[0].encode(pass);
      cg.rzInit.encode(pass);
    }
    this.runLevel(pass, this.k.seedDirection, 0); // d = z
    for (let it = 0; it < this.maxIterations; it++) this.encodeIteration(pass, it);
    this.runOnce(pass, this.finishSolve);
  }

  /** One CG iteration. Once converged, every step is a no-op (see updateXRSource) -- still
   * dispatched (skipping them via indirect dispatch was measured 60-70% *slower*: Dawn
   * validates every indirect dispatch with an extra hidden pass), but sparse level 0 then
   * visits no tiles (CONVERGE_WGSL). Callers trim maxIterations from the `ITERATIONS` scalar. */
  private encodeIteration(pass: GPUComputePassEncoder, it: number): void {
    const parity = (it % 2) as 0 | 1;
    const cg = this.k.cg;
    if (cg.fused) {
      this.runLevel(pass, it === 0 ? cg.applyFirst : cg.applyUpdate[parity], 0);
      this.runOnce(pass, cg.finish.pap);
      this.runLevel(pass, this.k.updateXR[parity], 0);
      this.precondition(pass);
      this.runOnce(pass, cg.finish.rzLoop[parity === 0 ? 1 : 0]);
      return;
    }
    this.runLevel(pass, cg.applyA, 0);
    cg.dAd.encode(pass);
    this.runLevel(pass, this.k.updateXR[parity], 0);
    this.precondition(pass);
    cg.rz[parity === 0 ? 1 : 0].encode(pass);
    this.runLevel(pass, cg.updateD[parity], 0);
  }
}
