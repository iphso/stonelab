// Frame pacing for any number of solvers (sim.ts) sharing one GPU and one frame.
//
// Each solver's step is `slices` GPU passes, each timed on the GPU along with the whole frame; a
// frame encodes the slices that fit its budget beside the render, so the frame rate holds when a
// step costs more than a frame can afford. When the GPU is short a simulation runs slower than
// real time instead of the camera stuttering (EmberGen's viewport does the same). Steps keep
// their size: a longer one changes the physics (fire with a 1/30 s step: 17% less heat release,
// 22% slower plume).
//
// Real time drives the steps, not the display: a 144 Hz screen doesn't run things 2.4x fast.
// Without timestamp queries a frame takes whole steps, as many as real time asks (up to one each).
//
// Several solvers split the frame's simulation budget by weight. A solver can be replaced (a
// window move builds a new one) at a step boundary: `boundary` resolves on a frame where its
// step is complete and that frame does not step it, so a migration in between is safe.
import type { Sim } from "./sim.js";

/** The GPU time a frame aims at: 60 fps with room to spare, whatever the display's rate... */
const TARGET_MS = 14;
/** ...and gives up to (~35 fps) rather than let a simulation fall below about half speed. */
const STRETCH_MS = 28;
const MIN_RATE = 0.5;
const RING = 4;
const MAX_QUERIES = 64;

export interface ScheduleOptions {
  /** Step size (s of simulated time). */
  dt: number;
  /** Share of the frame's simulation budget, relative to other entries. */
  weight?: number;
  /** Called before each step's first slice (scripted sources, tools). */
  before?: (dt: number) => void;
  /** Called after each step's last slice is encoded. */
  after?: (dt: number) => void;
}

/** One scheduled solver: its pace and its measured cost. */
export class Scheduled<S extends Sim = Sim> {
  /** GPU ms per slice (moving averages); 0 until measured. */
  sliceMs: number[];
  /** The next slice to encode; 0 between steps. */
  cursor = 0;
  /** The share of the asked-for simulation speed the frames keep up with, averaged. */
  rate = 1;
  /** Steps this frame covered (fractional: slices / slices per step). */
  covered = 0;
  paused = false;
  /** Held by its owner (a window move migrating state): no steps, whatever `paused` says. */
  held = false;
  /** Simulated seconds per wall second. */
  speed = 1;
  debt = 0;
  simAvg = 0;
  owedAvg = 0;
  waiters: (() => void)[] = [];

  constructor(
    public sim: S,
    readonly options: ScheduleOptions,
  ) {
    this.sliceMs = new Array<number>(sim.slices).fill(0);
  }

  /** GPU ms of a whole step (0 until measured). */
  get stepMs(): number { return this.sliceMs.every((m) => m > 0) ? this.sliceMs.reduce((a, b) => a + b, 0) : 0; }

  /** Swaps in a new solver (call at a step boundary, see Scheduler.boundary): no step half done,
   * and its slices cost something else. */
  replace(sim: S): void {
    this.sim = sim;
    this.cursor = 0;
    this.debt = 0;
    this.sliceMs = new Array<number>(sim.slices).fill(0);
  }
}

interface Readback { buffer: GPUBuffer; busy: boolean; slices: [Scheduled, Sim, number][] }

export class Scheduler {
  readonly entries: Scheduled[] = [];
  /** GPU ms of the rest of the frame (render, post). */
  otherMs = 0;
  /** The host's own GPU time per frame (ms), if it measures it (three's timestamp queries): used for the
   * budget instead of otherMs, which is the frame's span minus the sims' -- including the GPU's idle
   * gaps between the host's submits, which on a CPU-bound frame left the sims one step a frame. */
  hostMs: number | null = null;
  /** GPU ms the frame aims at. */
  targetMs = TARGET_MS;
  private readonly timed: boolean;
  private readonly querySet: GPUQuerySet | null = null;
  private readonly resolve: GPUBuffer | null = null;
  private readonly ring: Readback[] = [];
  private current: Readback | null = null;
  private slot = 0;

  constructor(device: GPUDevice) {
    this.timed = device.features.has("timestamp-query");
    if (!this.timed) return;
    this.querySet = device.createQuerySet({ type: "timestamp", count: MAX_QUERIES, label: "scheduler" });
    this.resolve = device.createBuffer({ size: MAX_QUERIES * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, label: "scheduler resolve" });
    for (let i = 0; i < RING; i++) this.ring.push({ buffer: device.createBuffer({ size: MAX_QUERIES * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: "scheduler readback" }), busy: false, slices: [] });
  }

  add<S extends Sim>(sim: S, options: ScheduleOptions): Scheduled<S> {
    const e = new Scheduled(sim, options);
    this.entries.push(e as unknown as Scheduled);
    return e;
  }

  remove(entry: Scheduled<Sim>): void {
    const i = this.entries.indexOf(entry as Scheduled);
    if (i >= 0) this.entries.splice(i, 1);
    for (const r of entry.waiters.splice(0)) r();
  }

  /** What a frame can give one entry's steps at the target rate (ms). */
  budgetMs(entry: Scheduled<Sim>): number {
    const w = this.entries.reduce((s, e) => s + (e.paused ? 0 : (e.options.weight ?? 1)), 0) || 1;
    return Math.max(1, ((this.targetMs - (this.hostMs ?? this.otherMs)) * (entry.options.weight ?? 1)) / w);
  }

  /** Resolves on a frame where `entry`'s step is complete and the frame does not step it. */
  boundary(entry: Scheduled<Sim>): Promise<void> {
    return new Promise((r) => entry.waiters.push(r));
  }

  /** Encodes this frame's simulation: per entry, as much as real time asks (`wall` seconds since
   * the last frame, times its speed) and the frame affords. Call first on the frame's encoder;
   * then render; then `endFrame`, submit, `afterSubmit`. */
  frame(encoder: GPUCommandEncoder, wall: number): void {
    this.current = this.ring.find((r) => !r.busy) ?? null;
    this.slot = 2;
    if (this.current) {
      this.current.slices = [];
      encoder.beginComputePass({ label: "frame start", timestampWrites: { querySet: this.querySet!, beginningOfPassWriteIndex: 0 } }).end();
    }
    for (const e of this.entries) this.advance(encoder, e, wall);
    // staged uniform copies (a step's parameters, recorded in the encoder) upload now: they land
    // before the next submit, which is this encoder's -- hosts may submit it before endFrame
    for (const e of this.entries) e.sim.beforeSubmit?.();
  }

  private advance(encoder: GPUCommandEncoder, e: Scheduled, wall: number): void {
    e.covered = 0;
    // a replacement waiting for a step boundary gets this frame: no step
    if (e.cursor === 0 && e.waiters.length) {
      for (const r of e.waiters.splice(0)) r();
      return;
    }
    if (e.paused || e.held) { e.debt = 0; return; }
    const { dt } = e.options, sim = e.sim, slices = sim.slices;
    const owed = wall * e.speed;
    // (owed time carries over -- a 100 Hz display owes 0.6 of a step a frame -- but no more than
    // a step's worth beyond the next: a GPU that can't keep up slows the simulation down)
    e.debt = Math.min(e.debt + owed, 2 * dt);
    const stretch = Math.min(1, Math.max(0, (MIN_RATE + 0.15 - e.rate) / 0.15));
    const budget = this.budgetMs(e) + stretch * (STRETCH_MS - TARGET_MS);
    let used = 0, n = 0;
    while (n < 2 * slices) {
      if (e.cursor === 0 && e.debt < dt * 0.999) break;
      const cost = e.sliceMs[e.cursor]!;
      if (n > 0 && (!this.timed ? e.cursor === 0 : used + cost > budget)) break;
      if (e.cursor === 0) {
        e.debt -= dt;
        e.options.before?.(dt);
        sim.beginStep(encoder, dt);
      }
      const q = this.current && this.slot + 1 < MAX_QUERIES - 2 ? { querySet: this.querySet!, beginningOfPassWriteIndex: this.slot, endOfPassWriteIndex: this.slot + 1 } : undefined;
      if (q) { this.current!.slices.push([e, sim, e.cursor]); this.slot += 2; }
      sim.encodeSlice(encoder, e.cursor, q);
      used += cost;
      n++;
      e.cursor = (e.cursor + 1) % slices;
      if (e.cursor === 0) e.options.after?.(dt);
    }
    e.covered = n / slices;
    e.simAvg += 0.03 * (e.covered * dt - e.simAvg);
    e.owedAvg += 0.03 * (owed - e.owedAvg);
    e.rate = Math.min(1, e.simAvg / Math.max(e.owedAvg, 1e-9));
  }

  /** Ends the frame's timer. Call last on the frame's encoder, and `afterSubmit` after submitting it. */
  endFrame(encoder: GPUCommandEncoder): void {
    const r = this.current;
    if (!r) return;
    encoder.beginComputePass({ label: "frame end", timestampWrites: { querySet: this.querySet!, endOfPassWriteIndex: 1 } }).end();
    encoder.resolveQuerySet(this.querySet!, 0, this.slot, this.resolve!, 0);
    encoder.copyBufferToBuffer(this.resolve!, 0, r.buffer, 0, this.slot * 8);
  }

  afterSubmit(): void {
    const r = this.current;
    if (!r) return;
    this.current = null;
    r.busy = true;
    void r.buffer.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigInt64Array(r.buffer.getMappedRange().slice(0));
      r.buffer.unmap();
      r.busy = false;
      const ms = (a: number, b: number) => Math.max(0, Number(t[b]! - t[a]!) / 1e6);
      let sim = 0;
      r.slices.forEach(([e, solver, s], i) => {
        const m = ms(2 + 2 * i, 3 + 2 * i);
        sim += m;
        // (a slice measured before its entry swapped solvers is stale)
        if (e.sim !== solver) return;
        e.sliceMs[s] = e.sliceMs[s]! === 0 ? m : e.sliceMs[s]! + 0.2 * (m - e.sliceMs[s]!);
      });
      const other = ms(0, 1) - sim;
      if (other > 0) this.otherMs += 0.2 * (other - this.otherMs);
    }, () => { r.busy = false; });
  }

  destroy(): void {
    this.querySet?.destroy();
    this.resolve?.destroy();
    for (const r of this.ring) r.buffer.destroy();
  }
}
