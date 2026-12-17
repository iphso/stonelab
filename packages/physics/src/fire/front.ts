// The ground fire beyond the windows: a grass fire's front as a 2D model on the surface map
// (stack/surface.ts SurfaceMap.front), so a fire bigger than any window keeps spreading -- no
// square cut where a window's budget ends.
//
// Windows (FireSim) mark the texels under them burning or burnt out each step; here, every frame,
// each texel outside the windows with fuel and not yet lit takes its arrival time -- the earliest of
// its lit neighbours' ignition times plus the distance over the rate of spread toward it (a minimal
// travel time front, as FARSITE-style models: how long a texel burns doesn't stop the spread, a
// creeping backing fire keeps creeping) -- lights when that time comes, burns for `residence`
// seconds (writing the surface map's burnt and charred as it goes) and goes out.
// A window laying its ground fuel over burning texels lights it (the solver's deposit): a window
// moved or opened onto the front picks it up.
//
// Rate of spread (m/s), from the texel's fuel load and the wind and slope toward it -- a grass
// fire's McArthur-like shape, matched to what the 3D solver's grass fires do at fine cells (6-13 cm), so
// a window's edge doesn't show (0.7 kg/m^2, 2 m/s breeze, host-fire --map, 60 s: ~44 m^2, head ~0.09 m/s,
// flanks and back ~0.065 alike; an earlier calibration against a coarse 25 cm window ran twice that;
// uphill doubling every ~10 degrees):
//   R = spread * sqrt(load / 0.5) * (1 + windGain * U * max(cos, 0)^1.5) * backing^(max(-cos, 0)) * exp(3.5 * rise / run)
// Wet ground (the map's wet over 0.4: a hose, rain) doesn't light.
//
// The host's fuel and terrain beyond the windows are baked in tiles (16 texels, 8 m) as the front
// nears them: `load` and `height` are called on the CPU, a few tiles a frame.
import { computePipeline } from "../stack/pipelines.js";
import { SURFACE_CELL, SURFACE_TEXELS, type SurfaceMap } from "../stack/surface.js";

const TILE = 16;
const TILES = SURFACE_TEXELS / TILE;
const MAX_RECTS = 8;

export interface FrontOptions {
  /** The host's ground fuel (kg/m^2) at a world point. */
  load: (x: number, z: number) => number;
  /** The ground's height (m) at a world point (slope), if not flat. */
  height?: (x: number, z: number) => number | undefined;
}

/** A window's footprint (world m): the front leaves the texels whose centres are in it to the window. */
export interface FrontRect { lo: [number, number]; hi: [number, number] }

function stepSource(): string {
  return `struct P {
  dt: f32, residence: f32, spread: f32, windGain: f32,
  wind: vec2f, backing: f32, rects: f32,
  now: f32, scale: f32, _b: f32, _c: f32,
  r: array<vec4i, ${MAX_RECTS}>,   // window rects: first texel (mod the map) xz, texels across xz
}
@group(0) @binding(0) var<uniform> U: P;
@group(0) @binding(1) var<storage, read_write> world: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> front: array<vec4f>;
// per tile: burning somewhere in it; then [tiles]: sum of measured / model rates x 1000, [tiles + 1]: their count
@group(0) @binding(3) var<storage, read_write> tiles: array<atomic<u32>>;
const N = ${SURFACE_TEXELS};
fn idx(t: vec2i) -> u32 { let w = ((t % N) + N) % N; return u32(w.x + N * w.y); }
// the model's rate of spread (m/s, unscaled) into a texel f, from a neighbour n at offset d (texels) of it
fn rateFrom(f: vec4f, n: vec4f, d: vec2f) -> f32 {
  let run = length(d) * ${SURFACE_CELL};
  let dir = -d * ${SURFACE_CELL} / run;
  let u = length(U.wind);
  let c = dot(dir, U.wind) / max(u, 1e-6);
  let windF = (1.0 + U.windGain * u * pow(max(c, 0.0), 1.5)) * pow(U.backing, max(-c, 0.0) * min(u, 1.0));
  let slope = clamp((f.y - n.y) / run, -1.0, 1.0);
  return U.spread * sqrt(max(f.x, 0.0) / 0.5) * windF * exp(clamp(3.5 * slope, -2.0, 2.5));
}
fn inWindow(t: vec2i) -> bool {
  for (var i = 0; i < i32(U.rects); i++) {
    let r = U.r[i];
    let d = (((t - r.xy) % N) + N) % N;
    if (all(d < r.zw)) { return true; }
  }
  return false;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= u32(N) || g.y >= u32(N)) { return; }
  let t = vec2i(g.xy);
  let i = idx(t);
  var f = front[i];
  if (f.w > 0.0) { atomicOr(&tiles[(g.x / ${TILE}u) + ${TILES}u * (g.y / ${TILE}u)], 1u); }
  // (a window's burning texels: their ignition time is when the front first sees them)
  if (inWindow(t)) {
    if (f.w > 0.0 && f.z <= 0.0) { f.z = U.now; front[i] = f; }
    // the window's own fire's rate of spread, from its arrival times (across 2 texels each way, all lit by it in
    // the last 20 s), against the model's: what the front's rates are scaled by (fine physics teaching the 2D)
    if (f.z > 0.0 && U.now - f.z < 20.0 && f.x > 0.0) {
      let xa = front[idx(t + vec2i(-2, 0))]; let xb = front[idx(t + vec2i(2, 0))];
      let za = front[idx(t + vec2i(0, -2))]; let zb = front[idx(t + vec2i(0, 2))];
      let mine = inWindow(t + vec2i(-2, 0)) && inWindow(t + vec2i(2, 0)) && inWindow(t + vec2i(0, -2)) && inWindow(t + vec2i(0, 2));
      if (mine && xa.z > 0.0 && xb.z > 0.0 && za.z > 0.0 && zb.z > 0.0) {
        let grad = vec2f(xb.z - xa.z, zb.z - za.z) / (4.0 * ${SURFACE_CELL});
        let g = length(grad);
        if (g > 0.5) {
          // (where it came from, a texel back along the gradient: the model's rate along it)
          let back = -normalize(grad);
          let n = front[idx(t + vec2i(round(-back)))];
          let model = rateFrom(f, n, -back);
          let measured = 1.0 / g;
          if (model > 1e-4) {
            atomicAdd(&tiles[${TILES * TILES}u], u32(clamp(measured / model, 0.1, 10.0) * 1000.0));
            atomicAdd(&tiles[${TILES * TILES + 1}u], 1u);
          }
        }
      }
    }
    return;
  }
  if (f.x <= 0.0 || f.w < 0.0) { return; }
  var m = world[i];
  if (f.w > 0.0) {
    // burning: the fuel goes over the residence time, the ground blackens; then out
    f.w += U.dt;
    // (to 80-92% burnt, as the 3D fire's patchy grass leaves it -- burnt out whole, the ground read as ash, paler
    // than a window's burn beside it)
    let most = 0.8 + 0.12 * fract(sin(dot(vec2f(t), vec2f(12.9898, 78.233))) * 43758.5453);
    m.x = min(most, m.x + most * U.dt / U.residence);
    m.y = 1.0;
    if (f.w >= U.residence) { f.w = -1.0; m.x = max(m.x, most); }
  } else {
    if (m.x >= 0.9 || m.z > 0.4) { return; }
    // (a scheduled ignition: GroundFront.ignite)
    var arrive = select(1e30, f.z, f.z > 0.0);
    // (5 x 5 neighbours: with only the 8 nearest, a minimal-travel-time front grows as an octagon --
    // straight facets on the burn; the knight's moves make it nearly round)
    for (var dz = -2; dz <= 2; dz++) {
      for (var dxi = -2; dxi <= 2; dxi++) {
        if (dxi == 0 && dz == 0) { continue; }
        let n = front[idx(t + vec2i(dxi, dz))];
        // lit (burning or burnt out) with a known ignition time
        if (n.w == 0.0 || n.z <= 0.0) { continue; }
        let d = vec2f(f32(dxi), f32(dz));
        let R = rateFrom(f, n, d) * U.scale;
        arrive = min(arrive, n.z + length(d) * ${SURFACE_CELL} / R);
      }
    }
    if (arrive > U.now) { return; }
    f.z = arrive;
    f.w = max(U.now - arrive, 1e-3);
  }
  front[i] = f;
  world[i] = vec4f(m.xyz, 1.0);
}`;
}

export class GroundFront {
  /** Rate of spread with no wind in 0.5 kg/m^2 of grass (m/s). */
  spread = 0.06;
  /** Head-fire gain per m/s of wind along the spread. */
  windGain = 0.15;
  /** A backing fire's rate against the wind, as a share of the still-air rate. */
  backing = 1;
  /** How long a texel burns (s): a grass bed's flaming residence (Anderson: ~6-7 s for fine grass), a little
   * longer for the embers -- the band a window gated by the front burns (12 s burnt a band twice the fine fire's). */
  residence = 8;
  /** The wind over the ground (m/s, world x, z). */
  wind: [number, number] = [0, 0];
  /** The model's rates are scaled by this, learnt from the windows that resolve their own fire (their measured rate of
   * spread over the model's, averaged as they burn): the front keeps the pace the fine fire sets. */
  scale = 1;
  /** The last measurement: measured / model rate, over how many texels. */
  measured: { ratio: number; texels: number } | null = null;
  /** Tiles baked per frame at most (each calls `load` and `height` 256 times). */
  bakePerFrame = 2;

  private readonly pipeline: GPUComputePipeline;
  private readonly group: GPUBindGroup;
  private readonly uniform: GPUBuffer;
  private readonly tiles: GPUBuffer;
  private readonly readback: GPUBuffer;
  private reading = false;
  private frames = 0;
  /** Which world tile each map tile holds, once baked. */
  private readonly baked = new Map<number, string>();
  private readonly queue: [number, number][] = [];
  private readonly queued = new Set<string>();
  /** Map tiles with a burning texel, from the last read-back: world tile coordinates. */
  private burning: [number, number][] = [];

  constructor(
    private readonly device: GPUDevice,
    private readonly surface: SurfaceMap,
    private readonly options: FrontOptions,
  ) {
    this.pipeline = computePipeline(device, stepSource(), "ground front");
    this.uniform = device.createBuffer({ size: 48 + MAX_RECTS * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "ground front" });
    this.tiles = device.createBuffer({ size: (TILES * TILES + 2) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, label: "ground front tiles" });
    this.readback = device.createBuffer({ size: (TILES * TILES + 2) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: "ground front tiles read" });
    this.group = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [this.uniform, surface.buffer, surface.front, this.tiles].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  /** Lights the front over a disc (world x, z, m) `delay` seconds from now (a fire lit there, a campfire
   * catching the grass under it). Applied once the tiles there are baked. */
  ignite(x: number, z: number, radius: number, delay = 0): void {
    this.ignitions.push({ x, z, radius, at: this.clock + Math.max(delay, 1e-3) });
    this.want([x - radius, z - radius], [x + radius, z + radius], 0);
  }
  private readonly ignitions: { x: number; z: number; radius: number; at: number }[] = [];

  /** Writes the ignitions whose tiles are baked: each texel's ignition time (its z alone). */
  private applyIgnitions(): void {
    for (let k = this.ignitions.length - 1; k >= 0; k--) {
      const g = this.ignitions[k]!, r = g.radius;
      const a = GroundFront.tileOf(g.x - r, g.z - r), b = GroundFront.tileOf(g.x + r, g.z + r);
      let ready = true;
      for (let j = a[1]; j <= b[1] && ready; j++) for (let i = a[0]; i <= b[0]; i++) {
        const slot = (((i % TILES) + TILES) % TILES) + TILES * (((j % TILES) + TILES) % TILES);
        if (this.baked.get(slot) !== `${i},${j}`) { ready = false; break; }
      }
      if (!ready) continue;
      const n = Math.ceil(r / SURFACE_CELL);
      const tx = Math.floor(g.x / SURFACE_CELL), tz = Math.floor(g.z / SURFACE_CELL);
      for (let dz = -n; dz <= n; dz++) for (let dx = -n; dx <= n; dx++) {
        if (Math.hypot(dx, dz) * SURFACE_CELL > r + 0.5 * SURFACE_CELL) continue;
        const i = ((((tx + dx) % SURFACE_TEXELS) + SURFACE_TEXELS) % SURFACE_TEXELS) + SURFACE_TEXELS * ((((tz + dz) % SURFACE_TEXELS) + SURFACE_TEXELS) % SURFACE_TEXELS);
        // (the ignition time; and fuel for it, if the host's map has none there -- what was lit there burns)
        this.device.queue.writeBuffer(this.surface.front, i * 16 + 8, new Float32Array([g.at]));
        this.device.queue.writeBuffer(this.surface.front, i * 16, new Float32Array([Math.max(this.options.load(((tx + dx) + 0.5) * SURFACE_CELL, ((tz + dz) + 0.5) * SURFACE_CELL), 0.3)]));
      }
      this.ignitions.splice(k, 1);
    }
  }

  /** World tiles where the front is burning (as of the last read-back, ~0.5 s old). */
  get burningTiles(): readonly [number, number][] { return this.burning; }
  /** A world tile's centre (m). */
  static tileCentre(t: readonly [number, number]): [number, number] { return [(t[0] + 0.5) * TILE * SURFACE_CELL, (t[1] + 0.5) * TILE * SURFACE_CELL]; }
  /** The world tile a point is in. */
  static tileOf(x: number, z: number): [number, number] { return [Math.floor(x / (TILE * SURFACE_CELL)), Math.floor(z / (TILE * SURFACE_CELL))]; }

  /** The frame's step: `windows` are the footprints of the windows that resolve their own ground (they own
   * their texels); `follow`, those of windows that follow the front (FireSolverOptions.frontGate: their ground is
   * baked first, all of it -- where the front knows nothing they burn as they will). Then around the burning front. */
  encode(encoder: GPUCommandEncoder, dt: number, windows: FrontRect[], follow: FrontRect[] = []): void {
    this.frames++;
    for (const w of [...windows, ...follow]) this.want(w.lo, w.hi, 1);
    for (const t of this.burning) this.want(GroundFront.tileCentre(t), GroundFront.tileCentre(t), 1);
    for (let k = 0; k < this.bakePerFrame && this.queue.length; k++) {
      const t = this.queue.shift()!;
      this.queued.delete(`${t[0]},${t[1]}`);
      this.bake(t);
    }
    if (this.ignitions.length) this.applyIgnitions();
    this.clock += dt;
    const d = new ArrayBuffer(48 + MAX_RECTS * 16);
    const rects = windows.slice(0, MAX_RECTS);
    new Float32Array(d, 0, 10).set([dt, this.residence, this.spread, this.windGain, this.wind[0], this.wind[1], this.backing, rects.length, this.clock, this.scale]);
    const ri = new Int32Array(d, 48, MAX_RECTS * 4);
    rects.forEach((r, i) => {
      // texels whose centres are inside: first = round(lo / cell), last = round(hi / cell) - 1
      const a = [Math.round(r.lo[0] / SURFACE_CELL), Math.round(r.lo[1] / SURFACE_CELL)], b = [Math.round(r.hi[0] / SURFACE_CELL), Math.round(r.hi[1] / SURFACE_CELL)];
      ri.set([((a[0]! % SURFACE_TEXELS) + SURFACE_TEXELS) % SURFACE_TEXELS, ((a[1]! % SURFACE_TEXELS) + SURFACE_TEXELS) % SURFACE_TEXELS, b[0]! - a[0]!, b[1]! - a[1]!], i * 4);
    });
    this.device.queue.writeBuffer(this.uniform, 0, d);
    const readNow = !this.reading && this.frames % 30 === 0;
    if (readNow) encoder.clearBuffer(this.tiles);
    const pass = encoder.beginComputePass({ label: "ground front" });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(SURFACE_TEXELS / 8, SURFACE_TEXELS / 8);
    pass.end();
    if (readNow) {
      encoder.copyBufferToBuffer(this.tiles, 0, this.readback, 0, this.readback.size);
      this.reading = true;
      this.pendingRead = true;
    }
  }

  private pendingRead = false;
  /** The front's clock (s): ignition times are on it (starts at 1: 0 means none). */
  private clock = 1;

  /** After the frame's submit: reads the burning tiles back (when a read was encoded). */
  afterSubmit(): void {
    if (!this.pendingRead) return;
    this.pendingRead = false;
    void this.readback.mapAsync(GPUMapMode.READ).then(() => {
      const flags = new Uint32Array(this.readback.getMappedRange().slice(0));
      this.readback.unmap();
      // map tiles back to world tiles: the one each was baked for (only baked tiles can burn; guessing them as the
      // ones nearest a window put a fire with no window near the world's origin, and re-baking its tile put it out)
      const out: [number, number][] = [];
      for (let j = 0; j < TILES; j++) for (let i = 0; i < TILES; i++) {
        const key = flags[i + TILES * j] ? this.baked.get(i + TILES * j) : undefined;
        if (key) out.push(key.split(",").map(Number) as [number, number]);
      }
      this.burning = out;
      // the windows' measured rates of spread against the model's: the rates follow them (smoothly, within 0.5-2x)
      const n = flags[TILES * TILES + 1]!;
      if (n >= 20) {
        const ratio = flags[TILES * TILES]! / 1000 / n;
        this.scale = Math.min(2, Math.max(0.5, this.scale + 0.15 * (ratio - this.scale)));
        this.measured = { ratio, texels: n };
      }
      this.reading = false;
    }, () => { this.reading = false; });
  }

  /** Queues the tiles over a box (and `ring` tiles around it) that aren't baked for this place yet. */
  private want(lo: readonly [number, number], hi: readonly [number, number], ring: number): void {
    const a = GroundFront.tileOf(lo[0], lo[1]), b = GroundFront.tileOf(hi[0], hi[1]);
    for (let j = a[1] - ring; j <= b[1] + ring; j++) for (let i = a[0] - ring; i <= b[0] + ring; i++) {
      const key = `${i},${j}`, slot = (((i % TILES) + TILES) % TILES) + TILES * (((j % TILES) + TILES) % TILES);
      if (this.baked.get(slot) === key || this.queued.has(key)) continue;
      this.queued.add(key);
      this.queue.push([i, j]);
    }
  }

  /** Writes a tile's fuel and height into the front (a fresh tile: nothing lit). */
  private bake(t: [number, number]): void {
    const slot = [((t[0] % TILES) + TILES) % TILES, ((t[1] % TILES) + TILES) % TILES] as const;
    const row = new Float32Array(TILE * 4);
    for (let j = 0; j < TILE; j++) {
      for (let i = 0; i < TILE; i++) {
        const x = (t[0] * TILE + i + 0.5) * SURFACE_CELL, z = (t[1] * TILE + j + 0.5) * SURFACE_CELL;
        // (-1: known to have no fuel -- 0 is a texel not baked yet, which a window gated by the front burns as it will)
        const load = this.options.load(x, z);
        row.set([load > 0 ? load : -1, this.options.height?.(x, z) ?? 0, 0, 0], i * 4);
      }
      const texel = slot[0] * TILE + SURFACE_TEXELS * (slot[1] * TILE + j);
      this.device.queue.writeBuffer(this.surface.front, texel * 16, row);
    }
    this.baked.set(slot[0] + TILES * slot[1], `${t[0]},${t[1]}`);
  }

  /** Forgets the baked tiles (a new scene; the surface map is cleared with it). */
  reset(): void {
    this.ignitions.length = 0;
    this.baked.clear();
    this.queue.length = 0;
    this.queued.clear();
    this.burning = [];
  }

  destroy(): void {
    this.uniform.destroy();
    this.tiles.destroy();
    if (!this.reading) this.readback.destroy();
  }
}
