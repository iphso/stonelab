// Water spray: droplets as GPU parcels, two-way coupled to the gas.
//
// A parcel stands for N identical droplets of radius r (N fixed at birth, r shrinking as it
// evaporates), so a hose or rain of a few litres a second is ~10^4 particles, not 10^8. Per step:
//   drag     Stokes relaxation toward the gas velocity, tau = rho_w (2r)^2 / (18 mu)
//   heat     Q = h A (T_gas - T_drop) dt over the parcel's total droplet area A, h from the
//            Ranz-Marshall correlation Nu = 2 + 0.6 Re^1/2 Pr^1/3 (k_air / 2r)
//   below 373 K the droplets warm (c_w = 4186 J/kgK); at 373 K the heat evaporates them
//   (L = 2.257 MJ/kg)
//   the gas cell loses exactly Q (as a temperature drop through rho_air c_p dx^3), and gains
//   the evaporated mass as steam plus the volume it takes (~1700x the water's) as a
//   divergence source -- through the solver's exchange buffer
//   hitting the ground: the parcel's water soaks into that column (the solver's wet ground)
// So a litre of water evaporated takes ~2.6 MJ out of the fire, enough to cool ~7 m^3 of
// flame gas to ambient, and the steam it makes displaces the air the fire needs.
import type { StagedWrites } from "webgpu-compute-kit";
import { computePipeline } from "../stack/pipelines.js";
import { activityWgsl } from "../grid/activity.js";
import { faceSamplerWgsl, gridWgsl } from "../grid/grid.js";
import { PARAMS_WGSL, type FireSolver } from "./solver.js";
import { FUEL_DIAMETER_WGSL, WOOD_DENSITY } from "./fuel.js";

export type WaterSourceKind = "nozzle" | "rain" | "ball";

export interface WaterSource {
  kind: WaterSourceKind;
  /** Nozzle tip / rain area centre (top) / ball centre, metres. */
  position: [number, number, number];
  /** Nozzle and ball: velocity of the water (m/s). Rain: ignored (falls at terminal speed). */
  velocity: [number, number, number];
  /** Nozzle: cone half-angle (rad). Rain: half-width of the area (m). Ball: radius (m). */
  spread: number;
  /** kg/s for nozzle and rain; kg once for a ball. */
  flow: number;
  /** Droplet radius (m): ~0.2 mm mist, 0.5 mm spray, 1-2 mm rain or a thrown bucket. */
  dropRadius: number;
}

export interface WaterSettings {
  /** kg of water per parcel (sets how many particles a flow needs). */
  parcelMass: number;
  /** Visual size of a parcel's streak (px). */
  size: number;
  /** How much a parcel covers (0..1). */
  opacity: number;
}

export const DEFAULT_WATER: WaterSettings = { parcelMass: 2e-4, size: 1.6, opacity: 0.55 };

const MAX_SOURCES = 4;
const WG = 64;

export class WaterSpray {
  readonly settings: WaterSettings = { ...DEFAULT_WATER };
  readonly sources: WaterSource[] = [];
  /** Water mass left in balls added since the last step (spawned all at once). */
  private pendingBalls: WaterSource[] = [];
  readonly parcels: GPUBuffer;
  private readonly uniform: GPUBuffer;
  private readonly update: GPUComputePipeline;
  private readonly updateGroup: GPUBindGroup;
  private frame = 0;
  private readonly data = new Float32Array(8 + MAX_SOURCES * 16);

  constructor(
    readonly device: GPUDevice,
    private readonly solver: FireSolver,
    readonly count = 65536,
  ) {
    const g = solver.grid;
    this.parcels = device.createBuffer({ size: count * 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: "water parcels" });
    this.uniform = device.createBuffer({ size: this.data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "water params" });
    this.reset();
    const code = `${gridWgsl(g)}${PARAMS_WGSL}
struct Source { posKind: vec4f, velSpread: vec4f, flow: vec4f, _pad: vec4f } // flow: weight, drop radius, 0, 0
struct Water { spawns: f32, frame: f32, count: f32, parcelMass: f32, totalWeight: f32, sources: f32, ballSpawns: f32, _a: f32, src: array<Source, ${MAX_SOURCES}> }
@group(0) @binding(1) var<storage, read> vel: array<f32>;
@group(0) @binding(2) var<storage, read> q: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> parts: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> exchange: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> wetAdd: array<atomic<i32>>;
@group(0) @binding(6) var<uniform> W: Water;
@group(0) @binding(7) var<storage, read> fuel: array<vec4f>;
@group(0) @binding(8) var<storage, read> fuelX: array<vec4f>;
@group(0) @binding(9) var<storage, read> actv: array<u32>;
@group(0) @binding(10) var<storage, read> flags: array<u32>;
${activityWgsl(g)}
${FUEL_DIAMETER_WGSL}
${faceSamplerWgsl("vel")}
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rnd(seed: ptr<function, u32>) -> f32 { *seed = pcg(*seed); return f32(*seed) / 4294967295.0; }
const RHO_W = 1000.0;
const C_W = 4186.0;
const MU_AIR = 1.8e-5;
const K_AIR = 0.05;
const NU_AIR = 1.0e-4;
fn dropMass(r: f32) -> f32 { return 4.18879 * r * r * r * RHO_W; }
fn inBox(p: vec3f) -> bool { return all(p >= vec3f(0.0)) && all(p < DIMS_F); }

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u32(W.count)) { return; }
  // a = position (m) + age; b = velocity (m/s) + droplet temperature; c = mass, droplets, radius, 0
  var a = parts[3u * i];
  var b = parts[3u * i + 1u];
  var c = parts[3u * i + 2u];
  var seed = pcg(i * 7919u + u32(W.frame) * 104729u);
  let h = dt();
  let dx = P.a.y;
  // a splash (c.w = seconds left): the spray thrown back up where a parcel landed, so the
  // stream's end shows -- drawn only, its water has already soaked in
  if (c.x <= 0.0 && c.w > 0.0) {
    let vs = vec3f(b.x, b.y - 9.81 * h, b.z);
    parts[3u * i] = vec4f(max(a.xyz + vs * h, vec3f(-1e3, 0.0, -1e3)), a.w + h);
    parts[3u * i + 1u] = vec4f(vs, b.w);
    parts[3u * i + 2u] = vec4f(0.0, c.y, c.z, c.w - h);
    return;
  }
  if (c.x <= 0.0) {
    // dead: maybe respawn from a source (flows trickle in; balls arrive all at once)
    let pSpawn = (W.spawns + W.ballSpawns) / W.count;
    if (W.sources < 0.5 || rnd(&seed) >= pSpawn) { return; }
    var pick = rnd(&seed) * W.totalWeight;
    var s = W.src[0];
    for (var k = 0u; k < u32(W.sources); k = k + 1u) {
      s = W.src[k];
      pick = pick - s.flow.x;
      if (pick <= 0.0) { break; }
    }
    let kind = s.posKind.w;
    var pos = s.posKind.xyz;
    var v = s.velSpread.xyz;
    let r = s.flow.y * (0.6 + 0.8 * rnd(&seed));
    if (kind < 0.5) {
      // nozzle: a cone of half-angle spread around the jet, speeds +-15%
      let speed = length(v);
      let dir = v / max(speed, 1e-4);
      let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(dir.y) > 0.9);
      let t1 = normalize(cross(dir, up));
      let t2 = cross(dir, t1);
      let ang = s.velSpread.w * sqrt(rnd(&seed));
      let phi = 6.2831853 * rnd(&seed);
      v = (dir * cos(ang) + (t1 * cos(phi) + t2 * sin(phi)) * sin(ang)) * speed * (0.85 + 0.3 * rnd(&seed));
      pos = pos + v * h * rnd(&seed);
    } else if (kind < 1.5) {
      // rain: anywhere over the area, falling at roughly terminal speed for its size
      pos = pos + vec3f((rnd(&seed) * 2.0 - 1.0) * s.velSpread.w, -rnd(&seed) * 0.3, (rnd(&seed) * 2.0 - 1.0) * s.velSpread.w);
      v = vec3f(0.0, -(2.0 + 4000.0 * r), 0.0) + (vec3f(rnd(&seed), 0.0, rnd(&seed)) - 0.5) * 0.4;
    } else {
      // a ball of water (a thrown bucket): uniform in the sphere
      var o = vec3f(rnd(&seed), rnd(&seed), rnd(&seed)) * 2.0 - 1.0;
      o = normalize(o + vec3f(1e-4)) * pow(rnd(&seed), 0.333) * s.velSpread.w;
      pos = pos + o;
      v = v + o * 1.5;
    }
    let m = W.parcelMass;
    a = vec4f(pos, 0.0);
    b = vec4f(v, 290.0);
    c = vec4f(m, m / dropMass(r), r, 0.0);
    parts[3u * i] = a;
    parts[3u * i + 1u] = b;
    parts[3u * i + 2u] = c;
    return;
  }
  let pc = a.xyz / dx;          // cell units
  let inside = inBox(pc);
  var v = b.xyz;
  var Td = b.w;
  var m = c.x;
  var n = c.y;
  var r = c.z;
  var u = vec3f(0.0);
  var Tg = ambientT();
  var cell = 0u;
  if (inside) {
    u = velocityAt(pc);
    cell = cellIndex(vec3i(floor(pc)));
    Tg = q[cell].x;
  }
  // drag (Stokes, capped for large drops) and gravity
  let tau = clamp(RHO_W * 4.0 * r * r / (18.0 * MU_AIR), 0.02, 3.0);
  v = v + (u - v) * (1.0 - exp(-h / tau));
  v.y = v.y - 9.81 * h;
  // heat from the gas (Ranz-Marshall), never more than would bring the cell to the drops' T
  // (inactive cells are still ambient air: no exchange, so nothing piles up there unseen)
  if (inside && Tg > Td + 0.5 && cellActivity(vec3i(floor(pc))) >= 2u) {
    let re = length(u - v) * 2.0 * r / NU_AIR;
    let hc = K_AIR * (2.0 + 0.6 * sqrt(re) * 0.89) / (2.0 * r);
    let area = n * 12.566 * r * r;
    let cellHeat = airDensity(Tg) * CP_AIR * dx * dx * dx;
    var Q = min(hc * area * (Tg - Td) * h, 0.5 * cellHeat * (Tg - Td));
    // warming to boiling first, then evaporating
    let toBoil = max(373.0 - Td, 0.0) * m * C_W;
    let warm = min(Q, toBoil);
    Td = Td + warm / (m * C_W);
    let evap = min((Q - warm) / LATENT, m);
    Q = warm + evap * LATENT;
    m = m - evap;
    let vol = dx * dx * dx;
    atomicAdd(&exchange[EX_STRIDE * cell], i32(Q / cellHeat * EX_HEAT));
    if (evap > 0.0) {
      atomicAdd(&exchange[EX_STRIDE * cell + 1u], i32(evap / vol * EX_STEAM));
      atomicAdd(&exchange[EX_STRIDE * cell + 2u], i32(min(evap * steamVolume(Tg) / (vol * h), 50.0) * EX_VOLUME));
      r = pow(m / (n * 4.18879 * RHO_W), 0.33333);
    }
  }
  // fuel in the way catches drops: the fraction of them hitting sticks / blades over the path
  // through a cell is 1 - exp(-A/4 |v| dt) (A/4 = projected area per volume of random cylinders).
  // Marched along the step's path a cell at a time: a hose jet moves ~5 cells a step, and checking
  // only where it starts let it pass through logs two or three cells thick to the ground.
  let speed = length(v);
  let subs = clamp(i32(ceil(speed * h / dx)), 1, 8);
  let hs = h / f32(subs);
  for (var k = 0; k < subs && m > 0.0; k = k + 1) {
    let pk = (a.xyz + v * hs * (f32(k) + 0.5)) / dx;
    if (!inBox(pk)) { continue; }
    let ck = cellIndex(vec3i(floor(pk)));
    if (fuel[ck].x <= 0.0) { continue; }
    let d = fuelDiameter(fuelX[ck]);
    let A = min(4.0 * fuel[ck].x / (${WOOD_DENSITY}.0 * max(d, 1e-5)), 2000.0);
    let caught = m * (1.0 - exp(-0.25 * A * speed * hs));
    n = n * (1.0 - caught / m);
    m = m - caught;
    atomicAdd(&exchange[EX_STRIDE * ck + 3u], i32(caught / (dx * dx * dx) * EX_WATER));
  }
  var p = a.xyz + v * h;
  var alive = m > 1e-3 * W.parcelMass;
  var splash = false;
  // the ground: the water soaks in where it lands (inside the box's footprint)
  if (p.y <= 0.0) {
    splash = true;
    let col = vec2i(floor(p.xz / dx));
    if (all(col >= vec2i(0)) && col.x < DIMS.x && col.y < DIMS.z) {
      atomicAdd(&wetAdd[u32(col.x) + NX * u32(col.y)], i32(m / (dx * dx) * EX_WATER));
    }
    alive = false;
  }
  // solids (the ball, scene objects): drops hitting them run off (dropped here)
  let pcn = vec3i(floor(p / dx));
  if (inGrid(pcn) && alive) {
    let k = (flags[cellIndex(pcn)] >> 8u) & 255u;
    if (k != 0u) { alive = false; splash = true; }
    // the terrain: soaks in like the ground
    if (k == 254u) { atomicAdd(&wetAdd[u32(pcn.x) + NX * u32(pcn.z)], i32(m / (dx * dx) * EX_WATER)); }
  }
  // far from the box (the hose is held at the camera, metres outside it), or too old
  let box = DIMS_F * dx;
  if (distance(p, 0.5 * box) > 4.0 * max(box.x, max(box.y, box.z)) || a.w > 8.0) { alive = false; }
  if (!alive) {
    if (splash && m > 0.0 && length(v) > 1.5) {
      // bounced back up a little and scattered, slower the more it soaked into the ground
      let jit = vec3f(rnd(&seed), rnd(&seed), rnd(&seed)) - 0.5;
      let vs = vec3f(v.x * 0.2, abs(v.y) * 0.15 + 0.3, v.z * 0.2) + jit * vec3f(1.5, 0.8, 1.5) * min(length(v), 15.0) * 0.12;
      parts[3u * i] = vec4f(a.xyz, 0.0);
      parts[3u * i + 1u] = vec4f(vs, Td);
      parts[3u * i + 2u] = vec4f(0.0, n, r, 0.18 + 0.12 * rnd(&seed));
      return;
    }
    m = 0.0;
  }
  parts[3u * i] = vec4f(p, a.w + h);
  parts[3u * i + 1u] = vec4f(v, Td);
  parts[3u * i + 2u] = vec4f(m, n, r, 0.0);
}`;
    this.update = computePipeline(device, code, "water update");
    const b = solver.buffers;
    this.updateGroup = device.createBindGroup({
      layout: this.update.getBindGroupLayout(0),
      entries: [solver.uniform, b.velocity, b.q, this.parcels, b.exchange, b.wetAdd, this.uniform, b.fuel, b.fuelX, b.active, b.flags].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  reset(): void {
    this.device.queue.writeBuffer(this.parcels, 0, new Float32Array(this.count * 12));
    this.pendingBalls = [];
  }

  /** Throws a ball of water (kg in `flow`) -- it spawns on the next step. */
  throwBall(ball: WaterSource): void {
    this.pendingBalls.push({ ...ball, kind: "ball" });
  }

  /** Advances the parcels by a step (the solver's dt; `dt` sizes the sources' flow), inside
   * `pass` (encode after the solver's step). */
  /** stage then dispatch, the uniform written straight away (a step in its own submit). */
  stepInPass(pass: GPUComputePassEncoder, dt: number): void {
    this.stage(null, dt);
    this.dispatch(pass);
  }

  /** The step's uniform: recorded as a staged copy on `encoder` (outside any pass) with
   * `staged`, else written now. Then dispatch(pass). */
  stage(encoder: GPUCommandEncoder | null, dt: number, staged?: StagedWrites): void {
    const put = (b: GPUBuffer, data: Float32Array<ArrayBuffer>) => (encoder && staged ? staged.write(encoder, b, 0, data) : this.device.queue.writeBuffer(b, 0, data));
    const d = this.data, s = this.settings;
    const balls = this.pendingBalls.splice(0);
    const live = [...this.sources, ...balls].slice(0, MAX_SOURCES);
    // flows spawn rate * dt parcels; a ball spawns its whole mass now
    let spawns = 0, ballSpawns = 0, total = 0;
    d.fill(0);
    live.forEach((src, k) => {
      const parcels = src.kind === "ball" ? src.flow / s.parcelMass : (src.flow * dt) / s.parcelMass;
      if (src.kind === "ball") ballSpawns += parcels;
      else spawns += parcels;
      total += parcels;
      const o = 8 + k * 16;
      // (sources are in the world; parcels live in the window's coordinates)
      const og = this.solver.origin;
      d.set([src.position[0] - og[0], src.position[1] - og[1], src.position[2] - og[2], src.kind === "nozzle" ? 0 : src.kind === "rain" ? 1 : 2], o);
      d.set([...src.velocity, src.spread], o + 4);
      d.set([parcels, src.dropRadius, 0, 0], o + 8);
    });
    d.set([spawns, this.frame++, this.count, s.parcelMass, Math.max(total, 1e-9), live.length, ballSpawns, 0], 0);
    put(this.uniform, d);
    void dt;
  }

  dispatch(pass: GPUComputePassEncoder): void {
    pass.setPipeline(this.update);
    pass.setBindGroup(0, this.updateGroup);
    pass.dispatchWorkgroups(Math.ceil(this.count / WG));
  }

  /** step() in its own pass. */
  step(encoder: GPUCommandEncoder, dt: number): void {
    const pass = encoder.beginComputePass({ label: "water" });
    this.stepInPass(pass, dt);
    pass.end();
  }

  destroy(): void {
    this.parcels.destroy();
    this.uniform.destroy();
  }
}
