import { Buckets, bucketListWgsl, runIndirect, type BoundKernel, type PipelineCache } from "webgpu-compute-kit";
import { prelude, SAMPLE_WGSL, WG } from "@stonelab/physics/liquid/shaders";
import { TRANSIENT, type FlipSolver } from "@stonelab/physics/liquid/solver";

/**
 * Anisotropic splat kernels (Yu & Turk, "Reconstructing Surfaces of Particle-Based Fluids
 * Using Anisotropic Kernels", 2013): each particle's splat is stretched along the spread of
 * its neighbours and squashed across it, and drawn at a smoothed centre. With round splats a
 * flat surface shows every particle as a bump and a thin sheet breaks into beads; flattened
 * along the sheet, the same particles make a smooth, thin surface, and a jet stays round.
 *
 * Per frame, for every particle:
 *   - where it is drawn: advanced by its time residual so all particles show the same instant
 *     (Algorithm 1 line 33 of the ST-FLIP paper; never written back to the simulation);
 *   - its neighbours within NEIGHBOR_RADIUS cells, found through a counting sort of the
 *     particles by brick of cells (webgpu-compute-kit's Buckets);
 *   - their weighted mean and covariance (weights 1 - (d / r)^3). The covariance's
 *     eigenvectors are the splat's axes, the square roots of its eigenvalues their relative
 *     lengths, clamped to MAX_STRETCH and scaled to keep the splat's volume (so bulk liquid
 *     still sums to the same density). Few neighbours -- spray, a lone drop -- keep round
 *     splats: their covariance is noise;
 *   - the centre moved SMOOTHING of the way to the neighbours' mean (Laplacian smoothing),
 *     which irons out the particles' jitter, except across a wall or solid (the neighbours'
 *     mean lies away from it only because no particles lie beyond).
 *
 * `shapes` holds two vec4u per particle (SHAPE_BYTES): the centre as three f32, then A.xx,
 * A.yy | A.zz, A.xy | A.xz, A.yz | extent.xy | extent.z as pairs of halves (pack2x16float) --
 * where the splat at render-voxel offset d (in splat radii) weighs poly6(sqrt(d^T A d)), and
 * extent is its half-size along each axis in splat radii. The last half is the particle's spray share
 * (AnisotropyOptions.sprayBelow; 0: all liquid). A and extent are of order 1, well
 * inside f16; the centre needs f32 (it is a position, and its x = -1 marks a dead particle).
 */

/** Neighbour search radius, in cells (about 33 neighbours in bulk at 8 particles a cell). */
const NEIGHBOR_RADIUS = 1.0;
/** Longest over shortest splat axis. Yu & Turk clamp the covariance's eigenvalues at 4:1,
 * which is 2:1 in length; much flatter and a splat gets thinner than a render voxel. */
const MAX_STRETCH = 2.0;
/** Spread along an axis relative to the widest at which a splat starts to flatten, and at
 * which it is fully flat. Neighbours on one side of a flat surface spread about half as far
 * across it as along it, and a FLIP particle cloud's random jitter makes the axes of so mild
 * an anisotropy noisy -- flattened along them, a calm surface turns to scales -- so only
 * clearer cases flatten: sheets, jets, ligaments. */
const FLAT_BELOW = 0.3;
const ROUND_ABOVE = 0.6;
/** Neighbour counts over which a splat goes from round to fully anisotropic (as weight sums,
 * about half the count). */
const FEW_NEIGHBORS = 6;
const ENOUGH_NEIGHBORS = 14;
/** Laplacian smoothing of the centres, lambda in Yu & Turk (they use 0.9). */
const SMOOTHING = 0.5;
/** Per renderer, for offline looks: the neighbour radius (cells) and the centres' smoothing (Yu & Turk use 2x
 * the kernel's support and 0.9). A wider neighbourhood joins a thin sheet's particles into one ellipsoid frame
 * (its few-neighbour splats stay round: the beads, the lumpy front of a breaking wave), at about its cube's cost. */
export interface AnisotropyOptions {
  neighborRadius?: number;
  smoothing?: number;
  /** Torn water drawn as spray: a particle whose neighbours' weight sum (as FEW_NEIGHBORS: about half their
   * count, within neighborRadius) is below [0] is all spray, above [1] all liquid, in between a share of each.
   * Its spray share (SPRAY_SHARE in the shapes) is taken out of its splat into the surface and the path tracer
   * draws it in the spray (pathtrace/liquid.ts loneSpray). A FLIP cloud too sparse for the grid to hold as a
   * sheet otherwise draws as beads, each particle its own drop a voxel or two across. Unset: all liquid. */
  sprayBelow?: [number, number];
}
/** The Buckets scan dispatches a workgroup per 256 buckets, one-dimensional: at most 65535. */
const MAX_BUCKETS = 65535 * 256;

/** GPU memory, for estimates: per particle slot, per cell, and the biggest single buffer's
 * share per particle (the shapes). */
/** Bytes per particle of the splat shapes (see the top of the file). */
export const SHAPE_BYTES = 32;
/** Per particle slot: the drawn position and shape live in the solver's transient particle
 * buffer (counted there), the brick lists here. */
export const ANISOTROPY_BYTES = { perParticle: 8, perCell: 8, shapePerParticle: SHAPE_BYTES };

const SHAPE_WGSL = /* wgsl */ `
// Eigen-decomposition of a symmetric 3x3 matrix by cyclic Jacobi rotations: the eigenvectors
// are the columns of the returned basis, the eigenvalues the diagonal of jacobiA.
var<private> jacobiA: mat3x3f;
fn rotate(p: u32, q: u32, v: ptr<function, mat3x3f>) {
  let apq = jacobiA[q][p];
  if (abs(apq) < 1e-12) { return; }
  let theta = (jacobiA[q][q] - jacobiA[p][p]) / (2.0 * apq);
  let t = sign(theta + 1e-30) / (abs(theta) + sqrt(theta * theta + 1.0));
  let c = inverseSqrt(t * t + 1.0);
  let s = t * c;
  var j = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  j[p][p] = c;
  j[q][q] = c;
  j[q][p] = s;
  j[p][q] = -s;
  jacobiA = transpose(j) * jacobiA * j;
  *v = *v * j;
}
fn eigenBasis() -> mat3x3f {
  var v = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  for (var sweep = 0; sweep < 5; sweep = sweep + 1) {
    rotate(0u, 1u, &v);
    rotate(0u, 2u, &v);
    rotate(1u, 2u, &v);
  }
  return v;
}`;

export class Anisotropy {
  /** Where each particle is drawn (vec4: position, 1; x = -1 when dead). In the solver's
   * transient buffer, like `shapes`: both live only inside a render. */
  private readonly drawn: GPUBufferBinding;
  /** The splat shapes, SHAPE_BYTES per particle (see the top of the file). */
  readonly shapes: GPUBufferBinding;
  private readonly buckets: Buckets;
  private readonly place: BoundKernel;
  private readonly shape: BoundKernel;

  constructor(
    device: GPUDevice,
    private readonly pipelines: PipelineCache,
    private readonly solver: FlipSolver,
    options: AnisotropyOptions = {},
  ) {
    const reach = options.neighborRadius ?? NEIGHBOR_RADIUS, smoothing = options.smoothing ?? SMOOTHING;
    const spray = options.sprayBelow;
    if (spray && !(spray[0] >= 0 && spray[1] > spray[0])) throw new Error(`anisotropy: sprayBelow ${JSON.stringify(spray)} is not [low, high]`);
    const g = solver.grid;
    const cfg = solver.shaderConfig;
    const cells = g.nx * g.ny * g.nz;
    // Bricks of 1 cell, or 2 on grids too big for the bucket scan.
    const brick = cells < MAX_BUCKETS ? 1 : 2;
    const bricks = [g.nx, g.ny, g.nz].map((n) => Math.ceil(n / brick)) as [number, number, number];
    const numBricks = bricks[0] * bricks[1] * bricks[2];
    this.drawn = solver.transientRange(TRANSIENT.DRAWN);
    this.shapes = solver.transientRange(TRANSIENT.SHAPES);

    const brickWgsl = /* wgsl */ `
const BRICK: f32 = ${brick}.0;
const BRICKS = vec3i(${bricks.join(", ")});
fn brickOf(p: vec3f) -> vec3i { return clamp(vec3i(floor(p * params.invDx / BRICK)), vec3i(0), BRICKS - vec3i(1)); }
fn brickIndex(b: vec3i) -> u32 { return u32(b.x + BRICKS.x * (b.y + BRICKS.y * b.z)); }`;

    this.buckets = new Buckets(device, pipelines, {
      label: "particle bricks",
      numBuckets: numBricks + 1,
      capacity: solver.capacity,
      key: {
        id: `particle brick ${bricks.join("x")}`,
        wgsl: `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> drawn: array<vec4f>;
${brickWgsl}
fn itemCount() -> u32 { return params.numParticles; }
fn bucketOf(i: u32) -> u32 {
  let p = drawn[i];
  if (p.x < 0.0) { return ${numBricks}u; }
  return brickIndex(brickOf(p.xyz));
}`,
        buffers: [solver.paramsBuffer, this.drawn],
      },
    });

    this.place = pipelines.bind(
      pipelines.getPipeline(
        "draw positions",
        /* wgsl */ `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> gridVel: array<f32>;
@group(0) @binding(3) var<storage, read_write> drawn: array<vec4f>;
${SAMPLE_WGSL}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = linearId(gid, nwg);
  if (id >= params.numParticles) { return; }
  let pos4 = positions[id];
  if (pos4.x < 0.0) {
    drawn[id] = vec4f(-1.0);
    return;
  }
  // Un-jitter: advance by the time residual, so every particle is drawn at the same time.
  let v = sampleVelocity(pos4.xyz, 0u);
  drawn[id] = vec4f(clamp(pos4.xyz + v * pos4.w, vec3f(0.0), params.domain), 1.0);
}`,
      ),
      [solver.paramsBuffer, solver.positions, solver.gridVel, this.drawn],
      "draw positions",
    );

    const nb = solver.nb;
    this.shape = pipelines.bind(
      pipelines.getPipeline(
        `splat shapes ${bricks.join("x")} ${reach} ${smoothing} ${spray?.join(",") ?? "-"}`,
        /* wgsl */ `${prelude(cfg)}
// read_write though only read: drawn and shapes share the transient buffer (TRANSIENT), and
// one buffer may not be bound both read-only and writable in a dispatch.
@group(0) @binding(1) var<storage, read_write> drawn: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> shapes: array<vec4u>;
${bucketListWgsl(3, numBricks + 1)}
${nb ? "@group(0) @binding(7) var<storage, read> virtualCells: array<u32>;" : ""}
${brickWgsl}
${SHAPE_WGSL}

// Narrow band: next to the grid-carried interior the neighbours lie on one side only, as at a
// surface -- but the liquid goes on. Such particles keep round splats where they are.
fn nearInterior(p: vec3f) -> bool {
${
  nb
    ? `  let c = vec3i(floor(p * params.invDx));
  for (var z = -1; z <= 1; z = z + 1) {
    for (var y = -1; y <= 1; y = y + 1) {
      for (var x = -1; x <= 1; x = x + 1) {
        let q = c + vec3i(x, y, z);
        if (cellInRange(q) && virtualCells[cellIndex(q)] != 0u) { return true; }
      }
    }
  }
  return false;`
    : "  return false;"
}
}

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let k = linearId(gid, nwg);
  if (k >= params.numParticles) { return; }
  // In sorted order, so neighbouring invocations read the same bricks.
  let i = bucketItems[k];
  let me = drawn[i];
  if (me.x < 0.0) {
    shapes[2u * i] = vec4u(bitcast<u32>(-1.0));
    return;
  }
  let p = me.xyz;
  let r = ${reach} / params.invDx;
  let invR = 1.0 / r;
  let lo = brickOf(p - vec3f(r));
  let hi = brickOf(p + vec3f(r));
  // Weighted sums of the neighbours' offsets d (in units of r): 1, d, d d^T.
  var wSum = 0.0;
  var m1 = vec3f(0.0);
  var diag = vec3f(0.0);
  var off = vec3f(0.0);
  for (var bz = lo.z; bz <= hi.z; bz = bz + 1) {
    for (var by = lo.y; by <= hi.y; by = by + 1) {
      for (var bx = lo.x; bx <= hi.x; bx = bx + 1) {
        let b = brickIndex(vec3i(bx, by, bz));
        let first = bucketFirst(b);
        let n = bucketCount[b];
        for (var j = 0u; j < n; j = j + 1u) {
          let d = (drawn[bucketItems[first + j]].xyz - p) * invR;
          let d2 = dot(d, d);
          if (d2 >= 1.0) { continue; }
          let w = 1.0 - d2 * sqrt(d2);
          wSum = wSum + w;
          m1 = m1 + w * d;
          diag = diag + w * d * d;
          off = off + w * vec3f(d.x * d.y, d.x * d.z, d.y * d.z);
        }
      }
    }
  }
  var centre = p;
  // torn water's spray share (AnisotropyOptions.sprayBelow): none next to the grid-carried interior
  let sprayShare = ${spray ? `select(1.0 - smoothstep(${spray[0].toFixed(4)}, ${spray[1].toFixed(4)}, wSum), 0.0, nearInterior(p))` : "0.0"};
  var shape = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  var extent = vec3f(1.0);
  // From the weights, not the count: a neighbour crossing the reach changes the count by
  // one at once, but enters or leaves the weight sum smoothly (w = 0 at d = 1). Each weight
  // averages 1/2 over a uniform ball, hence the halves.
  let confidence = smoothstep(${FEW_NEIGHBORS / 2}, ${ENOUGH_NEIGHBORS / 2}, wSum);
  if (confidence > 0.0 && !nearInterior(p)) {
    let mean = m1 / wSum;
    // Laplacian smoothing, eased off across walls and solids: none along a wall's or solid's
    // normal within half a reach of it, all of it from a reach away. (Held off outright
    // within a reach, it made particles crossing that distance jump a third of a reach in a
    // frame -- in a shallow flow over a floor, most of the surface.)
    var shift = ${smoothing} * mean * r * confidence;
    shift = shift * smoothstep(vec3f(0.5 * r), vec3f(r), min(p, params.domain - p));
    let toSolid = sceneSdf(p);
    if (toSolid < r) {
      let n = solidNormal(p);
      shift = shift - n * dot(shift, n) * (1.0 - smoothstep(0.5 * r, r, toSolid));
    }
    centre = p + shift;

    let cd = diag / wSum - mean * mean;
    let co = off / wSum - vec3f(mean.x * mean.y, mean.x * mean.z, mean.y * mean.z);
    jacobiA = mat3x3f(cd.x, co.x, co.y, co.x, cd.y, co.z, co.y, co.z, cd.z);
    let axes = eigenBasis();
    let variance = max(vec3f(jacobiA[0][0], jacobiA[1][1], jacobiA[2][2]), vec3f(1e-8));
    // Axis lengths from the spreads, the shortest at least 1 / MAX_STRETCH of the longest,
    // eased in by confidence and scaled to keep the volume.
    let spread = sqrt(variance);
    let ratio = spread / max(spread.x, max(spread.y, spread.z));
    var len = mix(vec3f(1.0 / ${MAX_STRETCH}), vec3f(1.0), smoothstep(vec3f(${FLAT_BELOW}), vec3f(${ROUND_ABOVE}), ratio));
    len = len / pow(len.x * len.y * len.z, 1.0 / 3.0);
    len = mix(vec3f(1.0), len, confidence);
    len = len / pow(len.x * len.y * len.z, 1.0 / 3.0);
    // A = R diag(1 / len^2) R^T, and the bounding box of its unit ellipsoid.
    let inv2 = 1.0 / (len * len);
    shape = axes * mat3x3f(inv2.x, 0.0, 0.0, 0.0, inv2.y, 0.0, 0.0, 0.0, inv2.z) * transpose(axes);
    let rows = transpose(axes);
    let l2 = len * len;
    extent = sqrt(vec3f(dot(rows[0] * rows[0], l2), dot(rows[1] * rows[1], l2), dot(rows[2] * rows[2], l2)));
  }
  shapes[2u * i] = vec4u(bitcast<vec3u>(centre), pack2x16float(vec2f(shape[0][0], shape[1][1])));
  shapes[2u * i + 1u] = vec4u(
    pack2x16float(vec2f(shape[2][2], shape[0][1])),
    pack2x16float(vec2f(shape[0][2], shape[1][2])),
    pack2x16float(extent.xy),
    pack2x16float(vec2f(extent.z, sprayShare)),
  );
}`,
      ),
      [solver.paramsBuffer, this.drawn, this.shapes, ...this.buckets.lists, ...(nb ? [nb.virtualCells] : [])],
      "splat shapes",
    );
  }

  /** Before the pass that encodes. */
  clear(encoder: GPUCommandEncoder): void {
    this.buckets.clear(encoder);
  }

  encode(pass: GPUComputePassEncoder): void {
    const { nb, numParticles } = this.solver;
    const linear = (kernel: BoundKernel) => (nb ? runIndirect(pass, kernel, nb.args, 0) : this.pipelines.runLinear(pass, kernel, numParticles, WG));
    linear(this.place);
    if (nb) this.buckets.encodeIndirect(pass, nb.args, nb.bucketArgsOffset);
    else this.buckets.encode(pass, numParticles);
    linear(this.shape);
  }

  destroy(): void {
    this.buckets.destroy();
  }
}
