// Fire in an unbounded world: a FireSim seen through a window that follows the fire
// (window.ts), scheduled with whatever else shares the frame (stack/scheduler.ts), writing the
// world's surface map (stack/surface.ts). What a host -- the fire app, Loom -- holds.
//
// Window moves run in the background: plan (WindowManager), pre-compile kernels for a size not
// seen before (pipelines.ts prewarm), build the new FireSim and its attachments, wait for a step
// boundary, migrate the state on the GPU, swap. Renderers and anything else built per FireSim
// are attachments: made for every new window (and for the pre-compile, on a stand-in device),
// told about the one they replace (`adopt`, e.g. to keep a look), destroyed with their sim.
//
// Refinement (nest.ts): the window is the coarse level, the truth over the whole fire; where the
// host's eye (`eye`, `pxPerRadian`) would see its cells span more than `refinePx` pixels, a finer
// child window nests inside it, on the part of the fire nearest the eye, its cells halved until
// they don't (down to `finest`, the cells the fire was made at). The child starts from the parent,
// is relaxed to it at its rim and feeds back into it; it moves, refines, coarsens and goes as the
// eye does (with hysteresis), carrying its state across. A window move keeps the child.
//
// The window itself coarsens with distance: where even its cells are well under what the eye resolves at the
// fire, they double (the same footprint, an eighth of the cells: a far fire costs little and keeps burning
// rather than holding still), up to `farthest`; as the eye comes back they halve again (prolonged as a child
// is), down to the cells it had before -- finer than that is the child's.
//
// Shapes: a window's kernels bake in its dims, and a size not seen before compiles ~50 pipelines -- which froze
// the browser's GPU process (async compiles too) for up to a second on every move to a new size. With `shapes`
// every window is one of a few sizes and every child one: they compile once (`warm`, while the host loads) and a
// move only allocates and copies. A follow move then keeps its size and goes only for the fire (smoke beyond the
// box is let go); coarsening and refining pick the smallest size that holds the plan.
import { prewarm } from "../stack/pipelines.js";
import type { Scheduled, Scheduler } from "../stack/scheduler.js";
import { SurfaceMap } from "../stack/surface.js";
import type { Vec3 } from "../stack/sim.js";
import { FireSim } from "./sim.js";
import { Nest } from "./nest.js";
import type { FireSolver, FireSolverOptions } from "./solver.js";
import { ACTIVITY_BLOCK } from "../grid/activity.js";
import { adoptScene, copyOverlap, migrate, prolongWindow, warmPages, WindowManager, type WindowPlan } from "./window.js";

export interface Attachment { destroy(): void }
type Make<A extends Attachment> = (device: GPUDevice, sim: FireSim, prev: A | null) => A;

/** A box of `domain` metres with the cell budget of a res x 1.5 res x res grid: bigger boxes get
 * coarser cells, not more of them. Dims are whole activity blocks (8 cells) so a window can move by
 * blocks. */
export function gridFor(res: number, domain: readonly [number, number, number]): { dims: [number, number, number]; height: number } {
  const budget = res * res * res * 1.5;
  const dx = Math.cbrt((domain[0] * domain[1] * domain[2]) / budget);
  const dims = domain.map((m) => Math.max(8, Math.round(m / dx / 8) * 8)) as [number, number, number];
  return { dims, height: dims[1] * dx };
}

/** The lowest ground under a footprint (corner x, z and size, m), sampled every `step` m. */
export function groundBelow(ground: (x: number, z: number) => number, x0: number, z0: number, sx: number, sz: number, step = 0.25): number {
  let lo = Infinity;
  const nx = Math.max(1, Math.ceil(sx / step)), nz = Math.max(1, Math.ceil(sz / step));
  for (let k = 0; k <= nz; k++) for (let i = 0; i <= nx; i++) lo = Math.min(lo, ground(x0 + (sx * i) / nx, z0 + (sz * k) / nz));
  return lo;
}

/** A window on terrain: its floor moves (whole blocks) to just under the lowest ground of its new
 * footprint, keeping its top where the plan put it -- climbing a hill sheds the cells the hill
 * fills, going down one adds them (within `maxCells`, the top giving way first). */
function followTerrain(plan: WindowPlan, solver: FireSolver, ground: (x: number, z: number) => number, maxCells: number): void {
  const dx = plan.dx ?? solver.grid.dx, step = ACTIVITY_BLOCK * dx, oy = solver.origin[1];
  const lo = groundBelow(ground, plan.origin[0], plan.origin[2], plan.dims[0] * dx, plan.dims[2] * dx, 2 * dx);
  const shift = Math.floor((lo - oy + 1e-4) / step);
  if (shift === 0) return;
  const top = oy + plan.dims[1] * dx, ny = plan.origin[1] + shift * step;
  const q = 2 * ACTIVITY_BLOCK;
  let dims = Math.max(q, Math.ceil((top - ny) / dx / q) * q);
  while (dims > q && plan.dims[0] * dims * plan.dims[2] > maxCells) dims -= q;
  plan.origin = [plan.origin[0], ny, plan.origin[2]];
  plan.dims = [plan.dims[0], dims, plan.dims[2]];
}

export interface FireWorldOptions extends Omit<FireSolverOptions, "origin" | "surface"> {
  scheduler: Scheduler;
  origin?: Vec3;
  /** The world's surface map (default: a new one). */
  surface?: SurfaceMap;
  /** The quality setting, in cells: the scene's box at its resolution. Window budgets scale from it. */
  baseCells: number;
  /** Step size (s); default 1/60. */
  dt?: number;
}

export class FireWorld {
  /** The box follows the fire (window.ts). */
  follow = true;
  /** Hard cap on a window's cells (~6M: ~1.6 GB). */
  maxCells = 6e6;
  /** The coarsest cells (m) the window takes on when the fire outgrows its budget (it doubles its cells
   * rather than cut the fire at its sides: a spreading grass fire burnt a square); 0: never. */
  coarsest = 0.3;
  /** World boxes the window must keep inside (emitters, burning objects): the host's say. */
  keep: () => { lo: Vec3; hi: Vec3 }[] = () => [];
  /** Called when a new FireSim takes over (window move, rebuild), after its attachments are built. */
  onSwap: ((next: FireSim, prev: FireSim) => void) | null = null;
  /** Called before each step's first slice: scripted sources, tools (FireDirector.update). */
  beforeStep: ((solver: FireSolver, dt: number) => void) | null = null;
  readonly windows = new WindowManager();
  readonly entry: Scheduled<FireSim>;
  baseCells: number;
  private readonly makers: { make: Make<Attachment>; live: Map<FireSim, Attachment> }[] = [];
  private generation = 0;
  private job: Promise<void> | null = null;
  private lastCheck = 0;
  private frames = 0;
  private affordAvg = 0;
  /** Timings of the last window move (ms), for debugging. */
  lastMove: { dims: Vec3; check: number; prewarm: number; build: number; migrate: number } | null = null;

  /** Refinement: the host's eye (world m) and its pixels per radian; null: no child. */
  eye: Vec3 | null = null;
  pxPerRadian = 0;
  /** A cell may span this many pixels before the fire nearest the eye refines. */
  refinePx = 3;
  /** The finest cells (m) a child may have (default the cells the fire was made at). */
  finest: number;
  /** A child's cells at most (default 1.5x the quality setting's: the window it nests in is coarse and cheap). */
  childCells: number;
  /** Refinement on. */
  refine = true;
  /** A child's height at most (m): the flames; the plume above is the window's. */
  childHeight = 2.5;
  /** Sim time (s) of the last change to the child (changes are at least `refineCooldown` apart). */
  private childChanged = -Infinity;
  refineCooldown = 2;
  /** The coarsest cells (m) the window takes on for a far eye (each step doubles them); 0: never. */
  farthest = 0;
  /** The window's cells before any coarsening for the eye (it refines back to these at most). */
  private nearDx: number;
  /** The sizes (cells) windows and children take, or null: any size the plans ask for (see the header). */
  shapes: { window: Vec3[]; child: Vec3 } | null = null;

  private constructor(
    readonly device: GPUDevice,
    readonly scheduler: Scheduler,
    readonly surface: SurfaceMap,
    sim: FireSim,
    options: FireWorldOptions,
  ) {
    this.baseCells = options.baseCells;
    this.finest = sim.solver.grid.dx;
    this.nearDx = sim.solver.grid.dx;
    this.childCells = 1.5 * options.baseCells;
    this.entry = scheduler.add(sim, { dt: options.dt ?? 1 / 60, before: (dt) => this.beforeStep?.(this.entry.sim.solver, dt) });
  }

  static async create(device: GPUDevice, options: FireWorldOptions): Promise<FireWorld> {
    const surface = options.surface ?? new SurfaceMap(device);
    const sim = await FireSim.create(device, { ...options, surface });
    return new FireWorld(device, options.scheduler, surface, sim, options);
  }

  get sim(): FireSim { return this.entry.sim; }
  get solver(): FireSolver { return this.entry.sim.solver; }
  /** A window move or rebuild is in flight. */
  get busy(): boolean { return this.job !== null; }

  /** Registers something built per FireSim (a renderer); returns a getter for the current window's,
   * and `.fine()` for its nested child's (null without one). */
  attach<A extends Attachment>(make: Make<A>): (() => A) & { fine: () => A | null } {
    const m = { make: make as unknown as Make<Attachment>, live: new Map<FireSim, Attachment>() };
    const top = make(this.device, this.sim, null);
    m.live.set(this.sim, top);
    const c = this.sim.child;
    if (c) m.live.set(c, make(this.device, c, top as A));
    this.makers.push(m);
    return Object.assign(() => m.live.get(this.sim) as A, { fine: () => { const k = this.sim.child; return k ? ((m.live.get(k) as A | undefined) ?? null) : null; } });
  }

  /** The nested child's box (world m) and the rim it crossfades over (m), or null. */
  get fineBox(): { lo: Vec3; hi: Vec3; feather: number } | null {
    const c = this.sim.child, n = this.sim.nest;
    if (!c || !n) return null;
    const s = c.solver, o = s.origin;
    return { lo: [o[0], o[1], o[2]], hi: [o[0] + s.grid.size[0], o[1] + s.grid.size[1], o[2] + s.grid.size[2]], feather: n.rim * s.grid.dx };
  }

  /** A new scene: forget the ground the fire has left, and any window move in flight. */
  reset(): void {
    this.generation++;
    this.windows.reset();
    this.surface.clear();
  }

  /** A new box (scene with another domain, quality change): a fresh FireSim at the next step boundary. */
  async rebuild(options: Omit<FireSolverOptions, "origin"> & { origin?: Vec3; baseCells?: number }): Promise<void> {
    this.generation++;
    if (this.job) await this.job;
    this.dropChild();
    if (options.baseCells) this.baseCells = options.baseCells;
    this.affordAvg = 0;
    const ground = options.ground ?? this.solver.ground, groundFuel = options.groundFuel ?? this.solver.groundFuel;
    this.nearDx = 0;
    const next = await this.build({ ...options, ...(ground ? { ground } : {}), ...(groundFuel ? { groundFuel } : {}), ...(this.solver.gated && options.frontGate === undefined ? { frontGate: true } : {}) });
    await this.scheduler.boundary(this.entry);
    this.swap(next);
    this.nearDx = next.solver.grid.dx;
  }

  /** Call once per frame after the frame is submitted: starts a window move when the fire nears
   * the window's edge (checked every 30 frames, between steps). */
  update(): void {
    this.frames++;
    const e = this.entry;
    if (!this.follow || e.paused || this.job || e.cursor !== 0 || this.frames - this.lastCheck < 30) return;
    this.lastCheck = this.frames;
    // (a move first; refinement when the window stays: both need the latest fire box)
    this.job = this.followJob()
      .then((moved) => (moved ? true : this.distanceJob()))
      .then((changed) => (changed || !this.refine ? undefined : this.refineJob()))
      .finally(() => (this.job = null));
  }

  private async build(options: FireSolverOptions): Promise<FireSim> {
    const sim = await FireSim.create(this.device, { ...options, surface: this.surface });
    for (const m of this.makers) m.live.set(sim, m.make(this.device, sim, m.live.get(this.sim) ?? null));
    return sim;
  }

  private swap(next: FireSim): void {
    const prev = this.sim;
    // the nested child stays (re-coupled to the new window; its slices make the step longer)
    const child = prev.child;
    if (child) {
      prev.setChild(null);
      // (a window refined to the child's cells: the child has nothing left to add; one coarsened past 4x the child's:
      // the levels too far apart, it goes and refinement plans anew)
      const ratio = next.solver.grid.dx / child.solver.grid.dx;
      if (ratio > 1.01 && ratio < 4.01) next.setChild(child);
      else { this.discard(child); this.childChanged = next.solver.time; }
    }
    this.entry.replace(next);
    for (const m of this.makers) {
      m.live.get(prev)?.destroy();
      m.live.delete(prev);
    }
    this.onSwap?.(next, prev);
    prev.destroy();
  }

  private discard(sim: FireSim): void {
    for (const m of this.makers) {
      m.live.get(sim)?.destroy();
      m.live.delete(sim);
    }
    sim.destroy();
  }

  /** Removes the nested child now (between steps: rebuild, destroy). */
  private dropChild(): void {
    const c = this.sim.child;
    if (!c) return;
    this.sim.setChild(null);
    this.entry.replace(this.sim);
    this.discard(c);
  }

  /** Where the window's ground is burning (its columns with a bed over 700 K; read back, at its own cells):
   * the burning footprint (world xz) and the burning column nearest `eye`, or null. (The window's fire box
   * is in activity blocks, padded a block: at 25 cm cells 2 m out on every side -- a child placed by it
   * covered open grass.) */
  private async burning(eye: Vec3): Promise<{ lo: [number, number]; hi: [number, number]; near: Vec3 } | null> {
    const s = this.solver, [nx, , nz] = s.grid.dims, dx = s.grid.dx, b = s.buffers.ground;
    const rb = this.device.createBuffer({ size: b.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(b, 0, rb, 0, b.size);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const g = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    rb.destroy();
    let lo: [number, number] = [Infinity, Infinity], hi: [number, number] = [-Infinity, -Infinity], near: Vec3 | null = null, best = Infinity;
    for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      const c = 4 * (i + nx * k);
      if (!(g[c + 1]! > 700 && g[c + 2]! > 0)) continue;
      const x = s.origin[0] + (i + 0.5) * dx, z = s.origin[2] + (k + 0.5) * dx, y = s.origin[1] + (s.floorHeights[i + nx * k] ?? 0);
      lo = [Math.min(lo[0], x), Math.min(lo[1], z)];
      hi = [Math.max(hi[0], x), Math.max(hi[1], z)];
      const d = Math.hypot(x - eye[0], y - eye[1], z - eye[2]);
      if (d < best) { best = d; near = [x, y, z]; }
    }
    return near ? { lo, hi, near } : null;
  }

  /** The child the eye wants now: its cells, dims and corner -- "keep" the current one, or null for none. */
  private async planChild(): Promise<{ dx: number; dims: Vec3; origin: Vec3 } | "keep" | null> {
    const s = this.solver, eye = this.eye, fire = this.windows.fire, cur = this.sim.child;
    if (!eye || !(this.pxPerRadian > 0)) return null;
    if (s.time - this.childChanged < this.refineCooldown) return "keep";
    // (the window refines first: a child 8x finer than a window coarsened for a far eye took the window's hot
    // ground-level air in at its rim and burnt stripes of grass along its sides)
    if (this.wantsFiner(this.lastTarget)) return cur ? "keep" : null;
    const burn = await this.burning(eye);
    if (!burn) return cur ? "keep" : null;
    // the fire's point nearest the eye, and the cell size it wants there
    const near = burn.near;
    const dist = Math.max(0.5, Math.hypot(near[0] - eye[0], near[1] - eye[1], near[2] - eye[2]));
    const target = Math.max(this.finest, (dist / this.pxPerRadian) * this.refinePx);
    const dx = s.grid.dx;
    // (hysteresis: a child comes when the window's cells are 1.5x what the eye wants, goes at 1.2x)
    if (dx <= target * (cur ? 1.2 : 1.5)) return null;
    let dc = dx;
    while (dc / 2 >= target * 0.9 && dc / 2 >= this.finest * 0.9) dc /= 2;
    if (dc >= dx) return null;
    const q = ACTIVITY_BLOCK;
    const size = s.grid.size;
    // the box: up to childCells, from the floor to half a metre over the fire, at most 2.5 m -- the flames;
    // the plume above is the window's (its fire box is in its blocks, 1.7 m at 21 cm cells: a child
    // sized to it was a tower 1.7 m across)
    const top = Math.min(s.origin[1] + size[1], (fire?.hi[1] ?? Infinity) + 0.5, s.origin[1] + this.childHeight);
    let ny = Math.min(Math.floor(size[1] / dc / q) * q, Math.max(2 * q, Math.ceil((top - s.origin[1]) / dc / q) * q));
    const across = Math.max(2 * q, Math.floor(Math.sqrt(this.childCells / ny) / q) * q);
    let nx = Math.min(across, Math.floor(size[0] / dc / q) * q), nz = Math.min(across, Math.floor(size[2] / dc / q) * q);
    // (the child's shape when the window holds it: kernels compiled once)
    const cs = this.shapes?.child;
    if (cs && [0, 1, 2].every((t) => cs[t]! * dc <= size[t]! + 1e-6)) [nx, ny, nz] = cs;
    if (nx < 2 * q || nz < 2 * q || ny < 2 * q) return null;
    // over the burning ground: centred on it, but keeping its column nearest the eye well inside (a fire bigger
    // than the child: the part the eye is nearest) -- within the window, its corner on the window's cells
    const corner = (i: 0 | 2, n: number) => {
      const j = i === 0 ? 0 : 1, half = (n * dc) / 2;
      let c = Math.min(Math.max((burn.lo[j]! + burn.hi[j]!) / 2, near[i] - 0.6 * half), near[i] + 0.6 * half);
      c = Math.min(Math.max(c, s.origin[i] + half), s.origin[i] + size[i] - half);
      return s.origin[i] + Math.round((c - half - s.origin[i]) / dx) * dx;
    };
    const plan = { dx: dc, dims: [nx, ny, nz] as Vec3, origin: [corner(0, nx), s.origin[1], corner(2, nz)] as Vec3 };
    if (cur) {
      const c = cur.solver;
      // (the same cells and footprint, its height within a quarter: the fire's top flickers)
      const same = Math.abs(c.grid.dx - dc) < 1e-6 && c.grid.dims[0] === nx && c.grid.dims[2] === nz && Math.abs(c.grid.dims[1] - ny) <= 0.25 * c.grid.dims[1];
      const shift = Math.max(Math.abs(c.origin[0] - plan.origin[0]) / (nx * dc), Math.abs(c.origin[2] - plan.origin[2]) / (nz * dc));
      if (same && shift < 0.25) return "keep";
    }
    return plan;
  }

  /** Adds, moves, refines, coarsens or removes the nested child as planChild says. */
  private async refineJob(): Promise<void> {
    const gen = this.generation, parent = this.sim, e = this.entry, cur = parent.child;
    try {
      const plan = await this.planChild();
      if (plan === "keep" || (!plan && !cur)) return;
      if (!plan) {
        await this.scheduler.boundary(e);
        if (this.sim !== parent || gen !== this.generation) return;
        this.dropChild();
        this.childChanged = parent.solver.time;
        if ((globalThis as { __windowTimings?: boolean }).__windowTimings) console.log("[window] child removed");
        return;
      }
      const s = parent.solver;
      const opts: FireSolverOptions = { dims: plan.dims, height: plan.dims[1] * plan.dx, origin: plan.origin, ...(s.ground ? { ground: s.ground } : {}), ...(s.groundFuel ? { groundFuel: s.groundFuel } : {}) };
      await prewarm(this.device, async (d) => {
        const c = await FireSim.create(d, { ...opts, surface: this.surface });
        for (const m of this.makers) m.make(d, c, null);
      });
      if (this.sim !== parent || gen !== this.generation) return;
      const child = await FireSim.create(this.device, { ...opts, surface: this.surface });
      adoptScene(parent, child);
      for (const m of this.makers) m.live.set(child, m.make(this.device, child, m.live.get(parent) ?? null));
      await this.scheduler.boundary(e);
      if (this.sim !== parent || gen !== this.generation || parent.child !== cur) return this.discard(child);
      // from the parent everywhere, then what the old child had where they overlap
      const enc = this.device.createCommandEncoder({ label: "fire child" });
      parent.setChild(child, enc, true);
      this.device.queue.submit([enc.finish()]);
      if (cur) {
        copyOverlap(this.device, cur, child, "keep");
        this.discard(cur);
      }
      e.replace(parent);
      this.childChanged = s.time;
      if ((globalThis as { __windowTimings?: boolean }).__windowTimings) console.log(`[window] child ${plan.dims.join("x")} at ${(plan.dx * 100).toFixed(1)} cm (window ${(s.grid.dx * 100).toFixed(1)} cm)`);
    } catch (err) {
      console.error("fire refinement failed", err);
    }
  }

  /** Compiles the kernels of every shape (a window of each, and a child, with their attachments) on `device` -- off
   * its queue, so best while the host loads. Scene settings as in `options` (ground, grass, gate change kernels). */
  static async warm(device: GPUDevice, shapes: { window: Vec3[]; child: Vec3 }, options: Omit<FireSolverOptions, "dims" | "height" | "origin">, make: Make<Attachment>[] = []): Promise<void> {
    const surface = new SurfaceMap(device);
    try {
      await prewarm(device, async (d) => {
        const sims: FireSim[] = [];
        for (const [dims, gate] of [...shapes.window.map((w) => [w, options.frontGate] as const), [shapes.child, false] as const]) {
          const sim = await FireSim.create(d, { ...options, dims, height: dims[1] * 0.25, origin: [0, 0, 0], surface, frontGate: !!gate });
          for (const m of make) m(d, sim, null);
          sims.push(sim);
        }
        // (the coupling's kernels bake in both sizes: a child in each window shape, and each shape refined into each)
        for (const p of sims.slice(0, -1)) for (const c of sims) new Nest(d, p.solver, c.solver);
        // and a move's (uniform-sized: one of each): a move with pages out and in, a coarsening, a refinement, a child moved
        const [w, f] = sims, pages = new Map();
        const moved = await FireSim.create(d, { ...options, dims: w!.solver.grid.dims as Vec3, height: w!.solver.grid.size[1], origin: [w!.solver.grid.dx * 8, 0, 0], surface, frontGate: !!options.frontGate });
        await migrate(d, w!, moved, pages);
        pages.set("1,0,0", { fuel: new Float32Array(ACTIVITY_BLOCK ** 3 * 4), fuelX: new Float32Array(ACTIVITY_BLOCK ** 3 * 4) });
        await migrate(d, moved, w!, pages);
        if (f) { await migrate(d, w!, f, pages); await prolongWindow(d, f, w!, pages); }
        copyOverlap(d, sims[sims.length - 1]!, sims[sims.length - 1]!, "keep");
        warmPages(d);
      });
    } finally {
      surface.destroy();
    }
  }

  /** `plan` at one of the window shapes (see `shapes`): for a follow move (`follow`) the current one -- and no move
   * (null) while the current box still holds the fire's footprint -- else (new cells) the smallest that holds the plan's
   * (none: the widest, cut about the plan's middle). Centred on the plan, kept over the fire and within
   * `within` (world x, z: a refined window inside the one it refines). No shapes: the plan as it is. */
  private shaped(plan: WindowPlan, follow: boolean, within?: { lo: [number, number]; hi: [number, number] }): WindowPlan | null {
    const list = this.shapes?.window;
    if (!list?.length) return plan;
    const s = this.solver, cur = s.grid.dims, dx = plan.dx ?? s.grid.dx, q = ACTIVITY_BLOCK, B = q * dx;
    const same = (a: readonly number[], b: readonly number[]) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
    const must = plan.must;
    if (follow && must && !plan.dx && list.some((w) => same(w, cur))) {
      const o = s.origin, size = s.grid.size;
      if (must.lo[0] >= o[0] - 1e-6 && must.lo[1] >= o[2] - 1e-6 && must.hi[0] <= o[0] + size[0] + 1e-6 && must.hi[1] <= o[2] + size[2] + 1e-6) return null;
    }
    const covers = (w: readonly number[]) => w[0]! >= plan.dims[0] && w[2]! >= plan.dims[2];
    const fits = list.filter(covers).sort((a, b) => a[0] * a[1] * a[2] - b[0] * b[1] * b[2]);
    // (a follow move keeps its shape -- the plan's box is the budget's, smoke and all, and switched a window coarsened
    // for a far eye back to the big shape; a fire outgrowing it coarsens, a plan with cells of its own)
    const shape: readonly number[] = follow && !plan.dx && list.some((w) => same(w, cur)) ? cur : fits[0] ?? list.reduce((a, b) => (b[0] * b[2] > a[0] * a[2] ? b : a));
    const origin: Vec3 = [plan.origin[0], plan.origin[1], plan.origin[2]];
    for (const [t, j] of [[0, 0], [2, 1]] as const) {
      const span = shape[t]! * dx;
      let c = plan.origin[t] + (plan.dims[t] * dx) / 2;
      // (the fire inside where it fits: the slack goes to the plan's middle)
      if (must) {
        const ml = must.lo[j], mh = must.hi[j];
        c = mh - ml <= span ? Math.min(Math.max(c, mh - span / 2), ml + span / 2) : (ml + mh) / 2;
      }
      if (within) c = Math.min(Math.max(c, within.lo[j] + span / 2), within.hi[j] - span / 2);
      // (corners on whole blocks, as the planner's are; inside `within` on its cells)
      let lo = Math.round((c - span / 2) / B) * B;
      if (within) lo = Math.min(Math.max(lo, within.lo[j]), within.hi[j] - span);
      origin[t] = lo;
    }
    const out: WindowPlan = { origin, dims: [shape[0]!, shape[1]!, shape[2]!], ...(plan.dx ? { dx: plan.dx } : {}) };
    if (!plan.dx && same(out.dims, cur) && [0, 1, 2].every((t) => Math.abs(out.origin[t]! - s.origin[t]!) < 1e-6)) return null;
    return out;
  }

  /** The solver options for a window at `plan` (the current one's scene settings). */
  private optionsFor(plan: WindowPlan): FireSolverOptions {
    const s = this.solver, dx = plan.dx ?? s.grid.dx;
    return { dims: plan.dims, height: plan.dims[1] * dx, origin: plan.origin, ...(s.ground ? { ground: s.ground } : {}), ...(s.groundFuel ? { groundFuel: s.groundFuel } : {}), ...(s.gated ? { frontGate: true } : {}) };
  }

  /** Where the fire is, for the eye: its burning ground (read back), else its flame-hot blocks -- a box (world m)
   * and the cells (m) the eye resolves at its point nearest the eye (`refinePx` pixels a cell); or null. (A window
   * coarsened for a far eye has no flame-hot blocks: its flames are averaged over cells half a metre and more.) */
  private async eyeFire(): Promise<{ lo: Vec3; hi: Vec3; target: number } | null> {
    const eye = this.eye;
    if (!eye || !(this.pxPerRadian > 0)) return null;
    const burn = await this.burning(eye), f = this.windows.fire, s = this.solver;
    const box = burn ? { lo: [burn.lo[0], s.origin[1], burn.lo[1]] as Vec3, hi: [burn.hi[0], f ? Math.max(f.hi[1], s.origin[1] + 1) : s.origin[1] + 1, burn.hi[1]] as Vec3 } : f;
    if (!box) return null;
    const near = [0, 1, 2].map((i) => Math.min(Math.max(eye[i]!, box.lo[i]!), box.hi[i]!));
    const dist = Math.max(0.5, Math.hypot(near[0]! - eye[0], near[1]! - eye[1], near[2]! - eye[2]));
    return { ...box, target: (dist / this.pxPerRadian) * this.refinePx };
  }

  /** The window was coarsened for the eye and its cells are now over what the eye resolves (1.2 x the target). */
  private wantsFiner(target: number | null): boolean {
    const dx = this.solver.grid.dx;
    return target !== null && this.farthest > 0 && dx > 1.2 * target && dx / 2 >= this.nearDx * (1 - 1e-6);
  }
  /** The last eyeFire target (refinement holds off while the window itself is to refine). */
  private lastTarget: number | null = null;

  /** The window at the cells the eye wants: twice its cells (its footprint, rounded out to the coarser blocks)
   * when even those would be under what the eye resolves at the fire, half (the same footprint, or cropped to the
   * fire) when its cells are over it and it was finer before -- or null. (Hysteresis: coarser at 2 dx <= 0.8 x the
   * target, finer at dx > 1.2 x: a window just coarsened is at 1.25 x or more.) */
  private async planDistance(): Promise<WindowPlan | null> {
    const s = this.solver, dx = s.grid.dx, q = ACTIVITY_BLOCK;
    if (!(this.farthest > 0) || s.time - this.childChanged < this.refineCooldown) return null;
    const fire = await this.eyeFire();
    this.lastTarget = fire?.target ?? null;
    if (!fire || this.solver !== s) return null;
    const target = fire.target, o = s.origin, size = s.grid.size;
    if (2 * dx <= 0.8 * target && 2 * dx <= this.farthest * (1 + 1e-6)) {
      const b = q * 2 * dx;
      const lo = [Math.floor(o[0] / b + 1e-6), Math.floor(o[2] / b + 1e-6)], hi = [Math.ceil((o[0] + size[0]) / b - 1e-6), Math.ceil((o[2] + size[2]) / b - 1e-6)];
      const nx = Math.max(2, hi[0]! - lo[0]!) * q, nz = Math.max(2, hi[1]! - lo[1]!) * q;
      const ny = Math.max(2 * q, Math.ceil(size[1] / (2 * dx) / (2 * q)) * 2 * q);
      // (only where it saves: a small box rounded out to two coarse blocks a side may not)
      if (nx * ny * nz > 0.5 * s.grid.cells) return null;
      return { origin: [lo[0]! * b, o[1], lo[1]! * b], dims: [nx, ny, nz], dx: 2 * dx };
    }
    if (this.wantsFiner(target)) {
      // the same footprint at 8x the cells if the budget holds it; else cropped to the fire (its burning ground, two
      // fine blocks out, its top a little over its flames: the smoke above is let go)
      const h = dx / 2, b = q * h, budget = 0.7 * this.windows.options.budget;
      const dims = s.grid.dims.map((d) => 2 * d) as Vec3;
      if (dims[0] * dims[1] * dims[2] <= budget) return { origin: [o[0], o[1], o[2]], dims, dx: h };
      const lo = [0, 2].map((i) => Math.max(o[i]!, Math.floor(fire.lo[i]! / b) * b - 2 * b));
      const hi = [0, 2].map((i) => Math.min(o[i]! + size[i]!, Math.ceil(fire.hi[i]! / b) * b + 2 * b));
      const nx = Math.round((hi[0]! - lo[0]!) / h), nz = Math.round((hi[1]! - lo[1]!) / h);
      const top = Math.min(o[1] + size[1], fire.hi[1] + 3 * b);
      let ny = Math.max(2 * q, Math.ceil((top - o[1]) / h / (2 * q)) * 2 * q);
      while (ny > 2 * q && nx * ny * nz > budget) ny -= 2 * q;
      if (nx < 2 * q || nz < 2 * q || nx * ny * nz > budget) return null;
      return { origin: [lo[0]!, o[1], lo[1]!], dims: [nx, ny, nz], dx: h };
    }
    return null;
  }

  /** Coarsens or refines the window for the eye (planDistance); true if it changed. */
  private async distanceJob(): Promise<boolean> {
    const gen = this.generation, at = this.sim, e = this.entry;
    const planned = await this.planDistance();
    if (!planned || this.sim !== at) return false;
    // (refined, the new window lies inside this one: prolonged from it)
    const o = at.solver.origin, size = at.solver.grid.size;
    const plan = this.shaped(planned, false, planned.dx! < at.solver.grid.dx ? { lo: [o[0], o[2]], hi: [o[0] + size[0], o[2] + size[2]] } : undefined);
    if (!plan) return false;
    // (coarsening only where it saves: a shape no smaller may not)
    if (plan.dx! > at.solver.grid.dx && plan.dims[0] * plan.dims[1] * plan.dims[2] > 0.5 * at.solver.grid.cells) return false;
    try {
      const opts = this.optionsFor(plan);
      await prewarm(this.device, async (d) => {
        const s = await FireSim.create(d, { ...opts, surface: this.surface });
        for (const m of this.makers) m.make(d, s, null);
      });
      if (this.sim !== at || gen !== this.generation) return true;
      const next = await this.build(opts);
      await this.scheduler.boundary(e);
      if (this.sim !== at || gen !== this.generation) { this.discard(next); return true; }
      e.held = true;
      try {
        if (plan.dx! > at.solver.grid.dx) await migrate(this.device, at, next, this.windows.pages);
        else await prolongWindow(this.device, at, next, this.windows.pages);
      } finally {
        e.held = false;
      }
      if (this.sim !== at || gen !== this.generation) { this.discard(next); return true; }
      this.swap(next);
      this.childChanged = next.solver.time;
      if ((globalThis as { __windowTimings?: boolean }).__windowTimings) console.log(`[window] for the eye: ${plan.dims.join("x")} at ${(plan.dx! * 100).toFixed(1)} cm`);
      return true;
    } catch (err) {
      console.error("window level change failed", err);
      return true;
    }
  }

  private async followJob(): Promise<boolean> {
    const gen = this.generation, at = this.sim, solver = at.solver, e = this.entry;
    try {
      const keep = this.keep();
      for (const o of solver.objects) if (o.mode === "burning") keep.push({ lo: o.position.map((x) => x - o.size / 2) as Vec3, hi: o.position.map((x) => x + o.size / 2) as Vec3 });
      // Room as the GPU affords it: the cells a step can have at the target rate, at what a cell
      // costs now -- for fire at least 2x the quality setting's cells (a fire cut at the window's
      // edge looks worse than a fire running slow) and at most 3x; for its smoke the quality
      // setting's. (A fixed 3x let a campfire's plume take 2.7x the cells of its box, and every
      // frame cost that much more.)
      const base = this.baseCells;
      const perCell = e.stepMs / (solver.grid.cells * Math.max(0.3, solver.activeFraction));
      const can = (0.8 * this.scheduler.budgetMs(e)) / perCell;
      if (perCell > 0) this.affordAvg = this.affordAvg === 0 ? can : 0.7 * this.affordAvg + 0.3 * can;
      // (in quarters of the quality setting: a budget that jitters moves the window for nothing)
      const afford = this.affordAvg > 0 ? Math.round((4 * this.affordAvg) / base) * (base / 4) : base;
      this.windows.options.budget = Math.min(this.maxCells, 3 * base, Math.max(2 * base, afford));
      this.windows.options.smokeBudget = Math.min(this.windows.options.budget, Math.max(base, 0.8 * afford));
      this.windows.options.maxDx = this.coarsest;
      const t0 = performance.now();
      const planned = await this.windows.check(this.device, solver, keep);
      if (!planned) return false;
      const t1 = performance.now();
      if (solver.ground) followTerrain(planned, solver, solver.ground, this.maxCells);
      const plan = this.shaped(planned, true);
      if (!plan) return false;
      if ((globalThis as { __windowTimings?: boolean }).__windowTimings) console.log(`[window] plan ${plan.origin.map((v) => v.toFixed(2))} ${plan.dims}${plan.dx ? ` cells ${(plan.dx * 100).toFixed(1)} cm` : ""}`);
      const opts = this.optionsFor(plan);
      // a size not seen before: compile its kernels off the GPU's queue first (no freeze)
      await prewarm(this.device, async (d) => {
        const s = await FireSim.create(d, { ...opts, surface: this.surface });
        for (const m of this.makers) m.make(d, s, null);
      });
      if (this.sim !== at || gen !== this.generation) return true;
      const t2 = performance.now();
      if ((globalThis as { __windowTimings?: boolean }).__windowTimings) console.log(`[window] prewarmed ${(t2 - t1).toFixed(0)} ms`);
      const next = await this.build(opts);
      const t3 = performance.now();
      if (this.sim !== at || gen !== this.generation) { this.discard(next); return true; }
      // (a step spread over frames finishes first)
      await this.scheduler.boundary(e);
      if (this.sim !== at || gen !== this.generation) { this.discard(next); return true; }
      e.held = true;
      try {
        await migrate(this.device, at, next, this.windows.pages);
      } finally {
        e.held = false;
      }
      if (this.sim !== at || gen !== this.generation) { this.discard(next); return true; }
      this.lastMove = { dims: plan.dims, check: t1 - t0, prewarm: t2 - t1, build: t3 - t2, migrate: performance.now() - t3 };
      // (a window that coarsened for its budget refines for the eye no finer than that -- one already coarsened for
      // the eye keeps what it had: refining back, the budget decides)
      if (plan.dx && solver.grid.dx <= this.nearDx * (1 + 1e-6)) this.nearDx = plan.dx;
      this.swap(next);
      return true;
    } catch (err) {
      console.error("window move failed", err);
      return true;
    }
  }

  destroy(): void {
    this.generation++;
    this.scheduler.remove(this.entry);
    const c = this.sim.child;
    if (c) { this.sim.setChild(null); this.discard(c); }
    this.discard(this.sim);
  }
}
