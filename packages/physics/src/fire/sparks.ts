// Sparks and embers: GPU particles thrown off where fuel burns, carried by the gas with drag,
// glowing at their own temperature (the same blackbody table as the flame) and cooling until
// they wink out. (Drawn by @stonelab/render's fire/sparks-draw.ts.)
//
// Per particle (two vec4): position + age, velocity + temperature. A dead particle (cold,
// old, outside the box) respawns with a small probability inside a random burning emitter,
// so the spark rate follows how much fuel the emitters feed. Most of a fire's embers come in
// pops (a log settling, a pocket of sap bursting): a small steady trickle plus occasional
// bursts of a handful, not a constant spray -- that reads as a sparkler.
import type { StagedWrites } from "webgpu-compute-kit";
import { computePipeline } from "../stack/pipelines.js";
import { faceSamplerWgsl, gridWgsl } from "../grid/grid.js";
import { EMITTER_WGSL, PARAMS_WGSL, type FireSolver } from "./solver.js";
import { NOISE_WGSL } from "../grid/noise.js";

export interface SparkSettings {
  /** Steady sparks per second per unit of emitter fuel rate. */
  rate: number;
  /** Pops per second (random), each throwing `popSize` sparks at once with a harder kick. */
  pops: number;
  popSize: number;
  /** Mean temperature at birth (K): ~1100-1300 is an orange ember, 1700+ a white-hot spark. */
  temperature: number;
  /** Streak length as a fraction of a 1/60 s frame (a camera's shutter). */
  streak: number;
  /** Emission brightness of a spark. */
  brightness: number;
  /** Seconds for a spark to cool by 1/e. */
  cooling: number;
  /** Gas drag time constant (s): small = rides the flow, large = ballistic. */
  drag: number;
  /** Fraction of gravity they feel after buoyant drag (embers are light). */
  weight: number;
  /** Streak width in pixels. */
  size: number;
}

export const DEFAULT_SPARKS: SparkSettings = { rate: 0.5, pops: 0.4, popSize: 8, temperature: 1250, streak: 0.5, brightness: 18, cooling: 2.2, drag: 0.1, weight: 0.05, size: 2.8 };

const WG = 64;

export class Sparks {
  readonly settings: SparkSettings = { ...DEFAULT_SPARKS };
  private popPending = 0;
  readonly particles: GPUBuffer;
  private readonly uniform: GPUBuffer;
  private readonly update: GPUComputePipeline;
  private readonly updateGroup: GPUBindGroup;
  private frame = 0;

  constructor(
    readonly device: GPUDevice,
    private readonly solver: FireSolver,
    readonly count = 16384,
  ) {
    const g = solver.grid;
    this.particles = device.createBuffer({ size: count * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: "sparks" });
    this.uniform = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "sparks params" });
    this.reset();
    const code = `${gridWgsl(g)}${PARAMS_WGSL}${NOISE_WGSL}${EMITTER_WGSL}
struct Spark { spawns: f32, cooling: f32, drag: f32, weight: f32, frame: f32, count: f32, totalFuel: f32, pop: f32, temperature: f32, bedWeight: f32, beds: f32, _c: f32, bedRect: array<vec4f, 4>, except: vec4f } // bed rects in cells: min xz, max xz; except: a nested child's (it throws its own)
@group(0) @binding(1) var<storage, read> vel: array<f32>;
@group(0) @binding(2) var<storage, read_write> parts: array<vec4f>;
@group(0) @binding(3) var<uniform> S: Spark;
@group(0) @binding(4) var<storage, read> ground: array<vec4f>;
@group(0) @binding(5) var<storage, read> floorH: array<f32>;
${faceSamplerWgsl("vel")}
// the terrain's height under a point (cells)
fn floorUnder(p: vec3f) -> f32 { let c = vec2i(clamp(p.xz, vec2f(0.0), DIMS_F.xz - 1.0)); return floorH[u32(c.x) + NX * u32(c.y)] * toCellsK(); }
fn toCellsK() -> f32 { return P.a.z; }
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rnd(seed: ptr<function, u32>) -> f32 { *seed = pcg(*seed); return f32(*seed) / 4294967295.0; }
fn insideBall(p: vec3f) -> bool { return P.obstacle.w > 0.0 && distance(p, P.obstacle.xyz) < P.obstacle.w; }
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u32(S.count)) { return; }
  var a = parts[2u * i];
  var b = parts[2u * i + 1u];
  let h = dt();
  var seed = pcg(i * 9781u + u32(S.frame) * 6271u);
  let Ta = ambientT();
  // positions are in cell units, like the solver's; velocities in m/s
  let toCells = P.a.z;
  let dead = b.w < 750.0 || a.w > 5.0 || any(a.xyz < vec3f(0.0)) || any(a.xyz > DIMS_F);
  if (dead) {
    b.w = 0.0;
    let n = u32(P.obstacleVel.w);
    // this step's spawns (steady trickle + any pop), spread over the pool
    let p = S.spawns / S.count;
    var spawnFromBed = false;
    var bedPos = vec3f(0.0);
    if (rnd(&seed) < p && S.beds > 0.5 && rnd(&seed) * (S.totalFuel + S.bedWeight) >= S.totalFuel) {
      // from a fuel bed: a random spot in one of them -- only if it is actually burning there
      let r = S.bedRect[min(u32(rnd(&seed) * S.beds), 3u)];
      let xz = mix(r.xy, r.zw, vec2f(rnd(&seed), rnd(&seed)));
      let col = vec2i(clamp(xz, vec2f(0.0), vec2f(DIMS_F.xz - 1.0)));
      let gd = ground[u32(col.x) + NX * u32(col.y)];
      if (gd.y > 800.0 && gd.z > 0.0) {
        spawnFromBed = true;
        bedPos = vec3f(xz.x, floorH[u32(col.x) + NX * u32(col.y)] * P.a.z + rnd(&seed) * max(P.i.x * P.a.z, 1.0), xz.y);
      }
    }
    // (none where a nested child is: it throws its own)
    let skip = S.except.z > S.except.x && all(bedPos.xz >= S.except.xy) && all(bedPos.xz <= S.except.zw);
    if (spawnFromBed && skip) { spawnFromBed = false; }
    if (spawnFromBed) {
      let u = velocityAt(bedPos);
      let hard = 1.0 + 2.0 * S.pop;
      let kick = ((vec3f(rnd(&seed), rnd(&seed), rnd(&seed)) * 2.0 - 1.0) * vec3f(0.4, 0.25, 0.4) + vec3f(0.0, 0.3 + 0.8 * rnd(&seed), 0.0)) * hard;
      a = vec4f(bedPos, 0.0);
      b = vec4f(u * 0.5 + kick, S.temperature + (rnd(&seed) - 0.5) * 300.0);
    } else if (n > 0u && rnd(&seed) < p * S.totalFuel / max(S.totalFuel + S.bedWeight, 1e-6)) {
      // an emitter, chosen in proportion to its fuel rate
      var pick = rnd(&seed) * S.totalFuel;
      var e = P.emitters[0];
      for (var k = 0u; k < n; k = k + 1u) {
        e = P.emitters[k];
        pick = pick - e.velFuel.w;
        if (pick <= 0.0) { break; }
      }
      var o = vec3f(rnd(&seed), rnd(&seed), rnd(&seed)) * 2.0 - 1.0;
      if (e.misc.y < 0.5) { o = normalize(o + vec3f(1e-4)) * pow(rnd(&seed), 0.33) * e.posR.w * 0.8; } else { o = o * e.ext.xyz; }
      let pos = e.posR.xyz + o;
      if (S.except.z > S.except.x && all(pos.xz >= S.except.xy) && all(pos.xz <= S.except.zw)) { parts[2u * i] = a; parts[2u * i + 1u] = b; return; }
      let u = velocityAt(pos);
      // a trickle ember is lifted gently; a pop throws them
      let hard = 1.0 + 2.0 * S.pop;
      let kick = ((vec3f(rnd(&seed), rnd(&seed), rnd(&seed)) * 2.0 - 1.0) * vec3f(0.4, 0.25, 0.4) + vec3f(0.0, 0.2 + 0.6 * rnd(&seed), 0.0)) * hard;
      a = vec4f(pos, 0.0);
      b = vec4f(u * 0.5 + kick, S.temperature + (rnd(&seed) - 0.5) * 300.0);
    }
    parts[2u * i] = a;
    parts[2u * i + 1u] = b;
    return;
  }
  // drag toward the gas, a little weight, and a jitter that stands in for sub-grid turbulence
  let u = velocityAt(a.xyz);
  let drag = 1.0 - exp(-h / S.drag);
  var v = b.xyz + (u - b.xyz) * drag;
  v.y = v.y - 9.81 * S.weight * h;
  let n = gnoised(a.xyz * 0.25 + vec3f(f32(i) * 0.13, -P.a.w * 2.0, 0.0));
  v = v + n.yzw * 6.0 * h;
  var p = a.xyz + v * h * toCells;
  if (insideBall(p)) {
    let nrm = normalize(p - P.obstacle.xyz);
    p = P.obstacle.xyz + nrm * P.obstacle.w * 1.001;
    v = v - 1.6 * min(dot(v, nrm), 0.0) * nrm;
  }
  let fy = floorUnder(p) + 0.05;
  if (p.y < fy) { p.y = fy; v = vec3f(v.x * 0.5, abs(v.y) * 0.3, v.z * 0.5); }
  // each spark its own size: small ones cool faster; embers flutter as they tumble
  v = v + (vec3f(rnd(&seed), rnd(&seed), rnd(&seed)) - 0.5) * 1.5 * h;
  let life = S.cooling * (0.5 + f32(pcg(i) % 1000u) / 1000.0);
  b = vec4f(v, Ta + (b.w - Ta) * exp(-h / life));
  a = vec4f(p, a.w + h);
  parts[2u * i] = a;
  parts[2u * i + 1u] = b;
}`;
    this.update = computePipeline(device, code, "sparks update");
    this.updateGroup = device.createBindGroup({
      layout: this.update.getBindGroupLayout(0),
      entries: [solver.uniform, solver.buffers.velocity, this.particles, this.uniform, solver.buffers.ground, solver.buffers.floor].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  reset(): void {
    this.device.queue.writeBuffer(this.particles, 0, new Float32Array(this.count * 8));
  }

  /** Advances the sparks by a step (dt) with the solver's velocity, inside `pass` (encode after the
   * solver's step). */
  /** stage then dispatch, the uniform written straight away (a step in its own submit). */
  stepInPass(pass: GPUComputePassEncoder, dt: number): void {
    this.stage(null, dt);
    this.dispatch(pass);
  }

  /** Where a nested child is (world xz, m): no sparks are spawned there (the child throws its own). */
  except: { lo: [number, number]; hi: [number, number] } | null = null;

  /** The step's uniform: recorded as a staged copy on `encoder` (outside any pass) with
   * `staged`, else written now. Then dispatch(pass). */
  stage(encoder: GPUCommandEncoder | null, dt: number, staged?: StagedWrites): void {
    const put = (b: GPUBuffer, data: Float32Array<ArrayBuffer>) => (encoder && staged ? staged.write(encoder, b, 0, data) : this.device.queue.writeBuffer(b, 0, data));
    const s = this.settings;
    const emitterFuel = this.solver.emitters.reduce((sum, e) => sum + Math.max(0, e.fuel), 0);
    // fuel beds count by area: a burning square metre throws embers like ~12 units of emitter
    // fuel (a campfire's worth); spots that aren't burning are rejected on the GPU
    // (rects in the window's cells: beds are in world metres -- in a host far from the origin a bed
    // taken as window-local was kilometres outside the box, and threw no sparks at all)
    const g = this.solver.grid, o = this.solver.origin;
    // (and the beds laid as deposits: a campfire's coals)
    const beds: { center: [number, number]; e: [number, number] }[] = [
      ...this.solver.beds.map((b) => ({ center: b.center, e: b.halfExtents ?? [b.radius ?? 0.3, b.radius ?? 0.3] })),
      ...this.solver.deposits.filter((d) => d.shape === "disc" || d.shape === "box").map((d) => ({ center: [d.center[0], d.center[2]] as [number, number], e: d.halfExtents ?? [d.radius ?? 0.3, d.radius ?? 0.3] })),
    ].slice(0, 4);
    // a host's ground fuel (FireSolverOptions.groundFuel) is a bed under the whole window -- grass, which
    // throws few embers: at a campfire's rate per square metre a 10 m window of burning grass threw
    // hundreds, pale squares at the front (and its pops scaled with it)
    const per: number[] = beds.map(() => 12);
    if (this.solver.groundFuel && beds.length < 4) { beds.push({ center: [o[0] + g.size[0] / 2, o[2] + g.size[2] / 2], e: [g.size[0] / 2, g.size[2] / 2] }); per.push(0.8); }
    const rects = beds.map(({ center: c, e }) => [(c[0] - o[0] - e[0]) / g.dx, (c[1] - o[2] - e[1]) / g.dx, (c[0] - o[0] + e[0]) / g.dx, (c[1] - o[2] + e[1]) / g.dx]);
    const bedWeight = beds.reduce((sum, { e }, i) => sum + 4 * e[0] * e[1] * per[i]!, 0);
    const totalFuel = emitterFuel + bedWeight;
    // a pop is a Poisson event; its sparks go out over two steps so they spread a little
    if (Math.random() < s.pops * dt * Math.min(1, totalFuel / 4)) this.popPending = s.popSize * (0.5 + Math.random());
    const pop = Math.min(this.popPending, s.popSize);
    this.popPending = Math.max(0, this.popPending - pop * 0.5);
    const spawns = s.rate * totalFuel * dt + pop * 0.5;
    const u = new Float32Array(32);
    u.set([spawns, s.cooling, s.drag, s.weight, this.frame++, this.count, emitterFuel, pop > 0 ? 1 : 0, s.temperature, bedWeight, beds.length, 0]);
    rects.forEach((r, i) => u.set(r, 12 + 4 * i));
    const x = this.except;
    if (x) u.set([(x.lo[0] - o[0]) / g.dx, (x.lo[1] - o[2]) / g.dx, (x.hi[0] - o[0]) / g.dx, (x.hi[1] - o[2]) / g.dx], 28);
    put(this.uniform, u);
  }

  dispatch(pass: GPUComputePassEncoder): void {
    pass.setPipeline(this.update);
    pass.setBindGroup(0, this.updateGroup);
    pass.dispatchWorkgroups(Math.ceil(this.count / WG));
  }

  /** step() in its own pass. */
  step(encoder: GPUCommandEncoder, dt: number): void {
    const pass = encoder.beginComputePass({ label: "sparks" });
    this.stepInPass(pass, dt);
    pass.end();
  }

  destroy(): void {
    this.particles.destroy();
    this.uniform.destroy();
  }
}
