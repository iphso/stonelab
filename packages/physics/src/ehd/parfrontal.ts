/** Multifrontal LU across workers (frontal.ts has the method).
 *
 * The assembly tree is cut into tasks: subtrees below the cut, each factored
 * whole by one worker, and the single fronts above it, each run by whichever
 * worker is free once its children are done. A task is a contiguous range of
 * the postorder; it gets A's values for its fronts and the contribution blocks
 * of any children factored elsewhere, and returns its packed factors plus the
 * contribution blocks its parents need. Every front is factored by the same
 * kernel (factorNode) on the same inputs in the same order as the serial path,
 * so the factors -- and everything downstream -- are bitwise identical.
 *
 * No shared memory: artifact pages are not cross-origin isolated, so there is
 * no SharedArrayBuffer and blocks move by transfer. That makes the factorization
 * asynchronous (GridSolver.factorAsync). The top fronts are serial whatever the
 * worker count; on the corona Newton system the two largest hold ~20% of the
 * flops. */

import { absMax, asPivotError, type FrontalEngine, FrontalLU, FrontalPivotError, factorNode, gatherValues, getFrontalEngine, type NodeSpec, type Plan } from "./frontal";
import type { CSC } from "./sparse";

/** A Web Worker, or a node worker_threads Worker wrapped to look like one. */
export interface Endpoint {
  postMessage(msg: unknown, transfer?: Transferable[]): void;
  onmessage: ((e: { data: unknown }) => void) | null;
  terminate?(): void;
}

interface Task {
  a: number; b: number;     // postorder range
  ext: number[];            // children (< a) factored by other tasks
  deps: number[];           // tasks producing ext
  exports: number[];        // fronts in a..b whose parent is outside it
  flops: number;
  rank: number;             // flops on the heaviest path from this task to a root (list-scheduling priority)
}

interface Schedule { workers: number; tasks: Task[]; taskOf: Int32Array }

/** Cut the tree for P workers: split the heaviest subtree into its children
 * until none holds more than total / (GRAIN P), then merge runs of adjacent
 * small subtrees (contiguous in postorder) into tasks of up to that size. */
const GRAIN = 8;
function schedule(P: Plan, workers: number): Schedule {
  const nn = P.nn, S = Float64Array.from(P.flops), first = new Int32Array(nn);
  for (let x = 0; x < nn; x++) {
    first[x] = x;
    for (const c of P.specs[x].children) { S[x] += S[c]; first[x] = Math.min(first[x], first[c]); }
  }
  let total = 0;
  for (let x = 0; x < nn; x++) if (P.specs[x].parent < 0) total += S[x];
  const cap = total / (GRAIN * workers);
  const upper = new Uint8Array(nn);
  let frontier: number[] = [];
  for (let x = 0; x < nn; x++) if (P.specs[x].parent < 0) frontier.push(x);
  for (;;) {
    let big = -1;
    for (const x of frontier) if (S[x] > cap && P.specs[x].children.length && (big < 0 || S[x] > S[big])) big = x;
    if (big < 0) break;
    upper[big] = 1;
    frontier = frontier.filter(x => x !== big).concat(P.specs[big].children);
  }
  frontier.sort((x, y) => first[x] - first[y]);
  const tasks: Task[] = [];
  const taskOf = new Int32Array(nn).fill(-1);
  let cur: Task | null = null;
  for (const x of frontier) {
    if (cur && cur.b + 1 === first[x] && cur.flops + S[x] <= cap) { cur.b = x; cur.flops += S[x]; continue; }
    cur = { a: first[x], b: x, ext: [], deps: [], exports: [], flops: S[x], rank: 0 };
    tasks.push(cur);
  }
  for (let x = 0; x < nn; x++) if (upper[x]) tasks.push({ a: x, b: x, ext: [], deps: [], exports: [], flops: P.flops[x], rank: 0 });
  tasks.forEach((t, i) => { for (let x = t.a; x <= t.b; x++) taskOf[x] = i; });
  for (const t of tasks) {
    for (let x = t.a; x <= t.b; x++) {
      const p = P.specs[x].parent;
      if (p > t.b && P.specs[x].m > P.specs[x].k) t.exports.push(x);
      for (const c of P.specs[x].children) if (c < t.a) { t.ext.push(c); if (!t.deps.includes(taskOf[c])) t.deps.push(taskOf[c]); }
    }
  }
  // parents always come later in the postorder, so a pass by descending range end sees them first
  const byEnd = tasks.map((_, i) => i).sort((i, j) => tasks[j].b - tasks[i].b);
  for (const i of byEnd) {
    const t = tasks[i];
    let up = 0;
    for (const x of t.exports) up = Math.max(up, tasks[taskOf[P.specs[x].parent]].rank);
    t.rank = t.flops + up;
  }
  return { workers, tasks, taskOf };
}

// ---- messages
interface PlanMsg { type: "plan"; id: number; specs: NodeSpec[]; entPtr: Int32Array; entOff: Int32Array; fOff: Float64Array; kOff: Int32Array }
interface DropMsg { type: "drop"; id: number }
interface TaskMsg { type: "task"; plan: number; fid: number; task: number; a: number; b: number; tiny: number; vals: Float64Array; ext: [number, Float64Array][]; exports: number[] }
type Reply =
  | { fid: number; task: number; buf: Float64Array; perm: Int32Array; out: [number, Float64Array][] }
  | { fid: number; task: number; error: string; pivot: boolean };

const PLANS_PER_WORKER = 4;

export class FrontalPool {
  private ws: Endpoint[] = [];
  private has: number[][] = [];            // plan ids each worker holds, oldest first
  private schedules = new WeakMap<Plan, Map<number, Schedule>>();   // by worker count
  private fid = 0;
  private handler: ((w: number, r: Reply) => void) | null = null;

  constructor(endpoints: Endpoint[] = []) { this.add(endpoints); }

  get size(): number { return this.ws.length; }

  /** More workers (a pool grows; it never shrinks while in use). */
  add(endpoints: Endpoint[]): void {
    for (const ep of endpoints) {
      const w = this.ws.length;
      this.ws.push(ep); this.has.push([]);
      ep.onmessage = e => this.handler?.(w, e.data as Reply);
    }
  }

  /** Factor A into lu (same result as lu.factor(A, pivTol)); rejects with FrontalPivotError like it.
   * workers: how many of the pool's workers this factorization uses (default all). */
  async factor(lu: FrontalLU, A: CSC, pivTol = 1e-14, workers = this.size): Promise<void> {
    const P = lu.plan(A), nw = Math.max(1, Math.min(workers, this.size));
    let byW = this.schedules.get(P);
    if (!byW) { byW = new Map(); this.schedules.set(P, byW); }
    let S = byW.get(nw);
    if (!S) { S = schedule(P, nw); byW.set(nw, S); }
    lu.beginFactors(A);
    const vals = gatherValues(P, A), tiny = pivTol * absMax(A.val), fid = ++this.fid;
    const { tasks } = S;
    const waiting = tasks.map(t => t.deps.length);
    const contrib = new Map<number, Float64Array>();
    const ready: number[] = [];
    tasks.forEach((_, i) => { if (!waiting[i]) ready.push(i); });
    const idle = Array.from({ length: nw }, (_, w) => w);
    let done = 0, inFlight = 0, failure: Reply | null = null;
    // longest remaining path to the root first
    const pick = () => {
      let best = 0;
      for (let r = 1; r < ready.length; r++) if (tasks[ready[r]].rank > tasks[ready[best]].rank) best = r;
      return ready.splice(best, 1)[0];
    };
    await new Promise<void>((resolve, reject) => {
      const finish = () => {
        if (inFlight) return;
        if (failure) {
          const f = failure as { error: string; pivot: boolean };
          reject(f.pivot ? new FrontalPivotError(f.error) : new Error(f.error));
        } else if (done === tasks.length) resolve();
      };
      const pump = () => {
        while (!failure && idle.length && ready.length) {
          const ti = pick(), t = tasks[ti], w = idle.pop()!;
          this.ensurePlan(w, P);
          const v = vals.slice(P.entPtr[t.a], P.entPtr[t.b + 1]);
          const ext: [number, Float64Array][] = t.ext.map(c => { const C = contrib.get(c)!; contrib.delete(c); return [c, C]; });
          const msg: TaskMsg = { type: "task", plan: P.id, fid, task: ti, a: t.a, b: t.b, tiny, vals: v, ext, exports: t.exports };
          inFlight++;
          this.ws[w].postMessage(msg, [v.buffer, ...ext.map(([, C]) => C.buffer)]);
        }
      };
      this.handler = (w, r) => {
        idle.push(w);
        if (r.fid !== fid) return;            // a straggler from a factorization that already failed
        inFlight--;
        if ("error" in r) { failure = failure ?? r; finish(); return; }
        const t = tasks[r.task];
        lu.setFactors(t.a, t.b, r.buf, 0, r.perm, 0);
        for (const [x, C] of r.out) contrib.set(x, C);
        done++;
        for (const x of t.exports) {
          const pt = S!.taskOf[P.specs[x].parent];
          if (--waiting[pt] === 0) ready.push(pt);
        }
        pump();
        finish();
      };
      pump();
    });
  }

  private ensurePlan(w: number, P: Plan): void {
    const h = this.has[w];
    if (h.includes(P.id)) return;
    if (h.length >= PLANS_PER_WORKER) this.ws[w].postMessage({ type: "drop", id: h.shift()! } satisfies DropMsg);
    h.push(P.id);
    const msg: PlanMsg = { type: "plan", id: P.id, specs: P.specs, entPtr: P.entPtr, entOff: P.entOff, fOff: P.fOff, kOff: P.kOff };
    this.ws[w].postMessage(msg);
  }

  terminate(): void {
    this.handler = null;
    for (const ep of this.ws) ep.terminate?.();
  }
}

/** How parallel a plan's factorization can be: its flops, and the flops on the
 * heaviest leaf-to-root path of the assembly tree (no schedule beats that). */
export function parallelism(P: Plan): { total: number; critical: number } {
  const cp = new Float64Array(P.nn);
  let total = 0, critical = 0;
  for (let x = 0; x < P.nn; x++) {           // assembly postorder: children first
    let c = 0;
    for (const ch of P.specs[x].children) c = Math.max(c, cp[ch]);
    cp[x] = P.flops[x] + c;
    total += P.flops[x];
    if (P.specs[x].parent < 0) critical = Math.max(critical, cp[x]);
  }
  return { total, critical };
}

export interface PoolPolicy {
  /** below this many flops a factorization runs in place (the pool's transfers would eat the gain) */
  minFlops: number;
  /** ... and when even every allowed worker could not beat serial by this factor */
  minSpeedup: number;
  /** use the fewest workers reaching this share of the speedup the maximum would give */
  share: number;
}
/** Set from disc-emitter corona systems (~1e4-1e5 unknowns) on the wasm resident engine (Chrome, 32-core desktop):
 * - minFlops: 5e8 flops is ~50 ms in place; the pool's transfers cost ~5-10 ms per factorization.
 * - minSpeedup: workers must at least halve a factorization. Measured 1.6-1.8x on 4-5 workers there,
 *   which saved only 3-9% of a run (factorization is ~30% of it), so those runs stay in place;
 *   larger systems (the fine preset) can still earn the pool. */
export const DEFAULT_POOL_POLICY: PoolPolicy = { minFlops: 5e8, minSpeedup: 2, share: 0.85 };

/** Workers worth using for P (0 = factor in place): the bound total / max(critical, total / w). */
export function usefulWorkers(P: Plan, maxWorkers: number, policy: PoolPolicy = DEFAULT_POOL_POLICY): number {
  const { total, critical } = parallelism(P);
  if (maxWorkers < 2 || total < policy.minFlops) return 0;
  const ideal = (w: number) => total / Math.max(critical, total / w);
  const best = ideal(maxWorkers);
  if (best < policy.minSpeedup) return 0;
  for (let w = 2; w < maxWorkers; w++) if (ideal(w) >= policy.share * best) return w;
  return maxWorkers;
}

/** A pool that decides per factorization whether workers help, and starts them
 * only when one first does -- never more than that factorization uses.
 *
 * The tree bound (usefulWorkers) picks candidates; measurement decides, like for
 * like. A pattern's first factorization goes to the pool (it may never recur: the
 * corona Newton system's active set walks through several patterns once each).
 * When a pattern recurs, one factorization of it runs in place as the reference;
 * its later pooled timings are compared with that. After JUDGE_SAMPLES of them
 * the ratio decides: below policy.minSpeedup the workers are terminated and
 * everything runs in place from then on.
 *
 * Disc-emitter corona systems in Chrome on a 32-core desktop run at ~10 GFlop/s in
 * place and 17-21 on 4-5 workers. That is about half the tree bound; the rest is
 * transfers. Small systems, and runs that never meet a large one, start no
 * workers at all. Results are bitwise the same either way. */
const JUDGE_SAMPLES = 3;
export class LazyFrontalPool {
  private pool = new FrontalPool();
  private verdict: "pending" | "pool" | "in place" = "pending";
  private seen = new Map<number, { inPlace: number; pooled: number[] }>();   // by plan id; seconds (inPlace < 0: none yet)
  readonly stats = { inPlace: 0, pooled: 0, workersStarted: 0, workersUsed: 0, msInPlace: 0, gflopInPlace: 0, msPooled: 0, gflopPooled: 0,
                     verdict: "pending" as string, measuredSpeedup: 0 };

  constructor(private readonly spawn: () => Endpoint, readonly maxWorkers: number, readonly policy: PoolPolicy = DEFAULT_POOL_POLICY) {}

  get spawned(): number { return this.pool.size; }

  async factor(lu: FrontalLU, A: CSC, pivTol = 1e-14): Promise<void> {
    const P = lu.plan(A), st = this.stats;
    const w = this.verdict === "in place" ? 0 : usefulWorkers(P, this.maxWorkers, this.policy);
    const gf = parallelism(P).total / 1e9, t0 = performance.now();
    const rec = w >= 2 && this.verdict === "pending" ? this.seen.get(P.id) : undefined;
    const reference = !!rec && rec.inPlace < 0 && ![...this.seen.values()].some(r => r.inPlace >= 0);
    if (w < 2 || reference) {
      lu.factor(A, pivTol);
      const sec = (performance.now() - t0) / 1e3;
      st.inPlace++; st.msInPlace += sec * 1e3; st.gflopInPlace += gf;
      if (reference) rec!.inPlace = sec;
      return;
    }
    if (this.pool.size < w) {
      const add = w - this.pool.size;
      this.pool.add(Array.from({ length: add }, () => this.spawn()));
      st.workersStarted += add;
    }
    await this.pool.factor(lu, A, pivTol, w);
    const sec = (performance.now() - t0) / 1e3;
    st.pooled++; st.workersUsed = Math.max(st.workersUsed, w); st.msPooled += sec * 1e3; st.gflopPooled += gf;
    if (this.verdict !== "pending") return;
    if (!rec) { this.seen.set(P.id, { inPlace: -1, pooled: [] }); return; }   // first sight: paid the plan transfer, not a sample
    if (rec.inPlace < 0) return;
    rec.pooled.push(sec);
    if (rec.pooled.length < JUDGE_SAMPLES) return;
    const sorted = [...rec.pooled].sort((x, y) => x - y);
    st.measuredSpeedup = rec.inPlace / sorted[sorted.length >> 1];
    this.verdict = st.measuredSpeedup >= this.policy.minSpeedup ? "pool" : "in place";
    st.verdict = this.verdict;
    if (this.verdict === "in place") this.terminate();
  }

  terminate(): void { this.pool.terminate(); this.pool = new FrontalPool(); }
}

type WorkerPlan = Pick<Plan, "specs" | "entPtr" | "entOff" | "fOff" | "kOff">;

/** The worker side: returns the message handler for one pool worker. */
export function frontalWorker(post: (msg: unknown, transfer: Transferable[]) => void): (data: unknown) => void {
  const plans = new Map<number, WorkerPlan>();
  const engines = new Map<number, FrontalEngine>();     // per plan, when this thread has an engine factory
  return (data: unknown) => {
    const m = data as PlanMsg | DropMsg | TaskMsg;
    if (m.type === "plan") { plans.set(m.id, m); return; }
    if (m.type === "drop") { plans.delete(m.id); engines.get(m.id)?.dispose(); engines.delete(m.id); return; }
    const P = plans.get(m.plan)!;
    const make = getFrontalEngine();
    if (make) {
      try {
        let eng = engines.get(m.plan);
        if (!eng) {
          eng = make({ n: 0, m: P.specs.map(s => s.m), k: P.specs.map(s => s.k), entPtr: P.entPtr, entOff: P.entOff,
                       children: P.specs.map(s => s.children), maps: P.specs.map(s => s.maps) });
          engines.set(m.plan, eng);
        }
        const r = eng.factorRange(m.a, m.b, m.vals, m.tiny, m.ext, m.exports);
        post({ fid: m.fid, task: m.task, ...r }, [r.buf.buffer, r.perm.buffer, ...r.out.map(([, C]) => C.buffer)]);
      } catch (e) {
        const pe = asPivotError(e);
        post({ fid: m.fid, task: m.task, error: pe instanceof Error ? pe.message : String(pe), pivot: pe instanceof FrontalPivotError }, []);
      }
      return;
    }
    try {
      const { a, b } = m, f0 = P.fOff[a], k0 = P.kOff[a], v0 = P.entPtr[a];
      const buf = new Float64Array(P.fOff[b + 1] - f0), perm = new Int32Array(P.kOff[b + 1] - k0);
      const contrib = new Map<number, Float64Array | null>(m.ext);
      for (let x = a; x <= b; x++) {
        const kids = P.specs[x].children.map(c => { const C = contrib.get(c)!; contrib.delete(c); return C; });
        contrib.set(x, factorNode(P, x, m.vals, v0, kids, m.tiny, buf, P.fOff[x] - f0, perm, P.kOff[x] - k0));
      }
      const out: [number, Float64Array][] = m.exports.map(x => [x, contrib.get(x)!]);
      post({ fid: m.fid, task: m.task, buf, perm, out }, [buf.buffer, perm.buffer, ...out.map(([, C]) => C.buffer)]);
    } catch (e) {
      post({ fid: m.fid, task: m.task, error: e instanceof Error ? e.message : String(e), pivot: e instanceof FrontalPivotError }, []);
    }
  };
}
