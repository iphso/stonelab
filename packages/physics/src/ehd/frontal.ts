/** Multifrontal LU on a nested-dissection tree: the fast path for the grid
 * systems the EHD and spray solvers factor (sparse.ts has the context).
 *
 * The dissection of the grid IS the assembly tree: every leaf box and every
 * separator line is a node that owns its cells' unknowns; border unknowns
 * (Kaptsov injections, wall film) form a root above the grid. A node's front
 * is its own unknowns plus the later-eliminated unknowns they are coupled to
 * (directly, or through fill from its subtree). Factoring a node is a dense
 * partial-pivoting LU of its own columns, pivots taken from its own rows; the
 * rest of the front (the Schur complement) is added into its parent. All the
 * arithmetic is dense, row-contiguous loops -- what JavaScript runs fast --
 * instead of Gilbert-Peierls' scalar sparse bookkeeping (8-12x faster on the
 * corona Newton system).
 *
 * Pivoting is restricted to a node's own rows. If a front has no acceptable
 * pivot (a node whose own block is singular), factor() throws FrontalPivotError
 * and the caller falls back to SparseLU, which pivots freely. */

import type { CSC } from "./sparse";

export class FrontalPivotError extends Error {}

interface Node {
  own: Int32Array;          // unknowns this node eliminates (in elimination order)
  children: number[];
  vars: Int32Array;         // front unknowns: own first, then later-eliminated ones by elimination order
}

export class FrontalLU {
  readonly n: number;
  private nodes: Node[] = [];
  private post: number[] = [];       // postorder node indices
  private pos: Int32Array;           // elimination position of each unknown
  private plan_: Plan | null = null;
  // factors of node x (postorder index): its packed U | L21 block in facBuf[x] at facOff[x],
  // its row pivots in permBuf[x] at permOff[x] (one buffer per factored range)
  private facBuf: Float64Array[] = [];
  private facOff: Float64Array = new Float64Array(0);
  private permBuf: Int32Array[] = [];
  private permOff: Int32Array = new Int32Array(0);
  // the resident engine for this pattern (setFrontalEngine), built on first use
  private engine: FrontalEngine | null = null;

  /** Symbolic analysis for matrix pattern A on a grid layout (cellI < 0 = border unknown). */
  constructor(A: CSC, cellI: Int32Array, cellJ: Int32Array, ni: number, nj: number, periodicJ = false, leaf = 12) {
    const n = A.n;
    this.n = n;
    // ---- unknowns by cell
    const head = new Int32Array(ni * nj + 1);
    for (let u = 0; u < n; u++) if (cellI[u] >= 0) head[cellI[u] * nj + cellJ[u] + 1]++;
    for (let c = 0; c < ni * nj; c++) head[c + 1] += head[c];
    const fillp = head.slice(0, ni * nj);
    const byCell = new Int32Array(head[ni * nj]);
    for (let u = 0; u < n; u++) if (cellI[u] >= 0) byCell[fillp[cellI[u] * nj + cellJ[u]]++] = u;
    const boxUnknowns = (i0: number, i1: number, j0: number, j1: number) => {
      const out: number[] = [];
      for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) {
        const c = i * nj + j;
        for (let p = head[c]; p < head[c + 1]; p++) out.push(byCell[p]);
      }
      return out;
    };
    // ---- dissection tree (children before parents in this.nodes is not required; postorder is built below)
    const mk = (own: number[], children: number[]) => {
      this.nodes.push({ own: Int32Array.from(own), children, vars: new Int32Array(0) });
      return this.nodes.length - 1;
    };
    // A box, or (ring = true) a band periodic in j. A band is cut either by one
    // line at constant i (separator nj cells, both halves stay bands) or by two
    // lines at constant j (2 di cells, leaves an ordinary box) -- whichever is
    // shorter; a box is halved across its longer side.
    const nd = (i0: number, i1: number, j0: number, j1: number, ring: boolean): number => {
      const di = i1 - i0, dj = j1 - j0;
      if (di <= 0 || dj <= 0) return -1;
      if (ring && dj > 4) {
        if (dj <= 2 * di && di > 1) {
          const m = (i0 + i1) >> 1;
          const a = nd(i0, m, j0, j1, true), b = nd(m + 1, i1, j0, j1, true);
          return mk(boxUnknowns(m, m + 1, j0, j1), [a, b].filter(x => x >= 0));
        }
        const m = (j0 + j1) >> 1;
        const a = nd(i0, i1, j0 + 1, m, false), b = nd(i0, i1, m + 1, j1, false);
        return mk([...boxUnknowns(i0, i1, m, m + 1), ...boxUnknowns(i0, i1, j0, j0 + 1)], [a, b].filter(x => x >= 0));
      }
      if (di * dj <= leaf || (di <= 2 && dj <= 2)) return mk(boxUnknowns(i0, i1, j0, j1), []);
      let a: number, b: number, sep: number[];
      if (di >= dj) {
        const m = (i0 + i1) >> 1;
        a = nd(i0, m, j0, j1, false); b = nd(m + 1, i1, j0, j1, false); sep = boxUnknowns(m, m + 1, j0, j1);
      } else {
        const m = (j0 + j1) >> 1;
        a = nd(i0, i1, j0, m, false); b = nd(i0, i1, m + 1, j1, false); sep = boxUnknowns(i0, i1, m, m + 1);
      }
      return mk(sep, [a, b].filter(x => x >= 0));
    };
    let root = nd(0, ni, 0, nj, periodicJ);
    const border: number[] = [];
    for (let u = 0; u < n; u++) if (cellI[u] < 0) border.push(u);
    if (border.length) root = mk(border, root >= 0 ? [root] : []);
    // ---- postorder + elimination positions
    const stack: [number, number][] = [[root, 0]];
    while (stack.length) {
      const top = stack[stack.length - 1];
      const nd_ = this.nodes[top[0]];
      if (top[1] < nd_.children.length) stack.push([nd_.children[top[1]++], 0]);
      else { this.post.push(top[0]); stack.pop(); }
    }
    this.pos = new Int32Array(n).fill(-1);
    let p = 0;
    for (const id of this.post) for (const u of this.nodes[id].own) this.pos[u] = p++;
    if (p !== n) throw new Error(`FrontalLU: ${p} of ${n} unknowns placed`);
    // ---- symmetric pattern adjacency (A + A^T)
    const Ap = A.colPtr, Ai = A.rowIdx;
    const deg = new Int32Array(n + 1);
    for (let j = 0; j < n; j++) for (let q = Ap[j]; q < Ap[j + 1]; q++) { const i = Ai[q]; if (i !== j) { deg[i + 1]++; deg[j + 1]++; } }
    for (let i = 0; i < n; i++) deg[i + 1] += deg[i];
    const adj = new Int32Array(deg[n]);
    const at = deg.slice(0, n);
    for (let j = 0; j < n; j++) for (let q = Ap[j]; q < Ap[j + 1]; q++) { const i = Ai[q]; if (i !== j) { adj[at[i]++] = j; adj[at[j]++] = i; } }
    // ---- front structures, bottom-up. The assembly parent of a node is the
    // owner of its earliest-eliminated leftover unknown -- taken from the actual
    // structure, not from the geometric tree, so couplings that skip a cell (a
    // parcel crossing several sublayer cells in one step) still assemble right.
    const owner = new Int32Array(n);
    for (const id of this.post) for (const u of this.nodes[id].own) owner[u] = id;
    const dyn: number[][] = this.nodes.map(() => []);
    const mark = new Int32Array(n).fill(-1);
    for (const id of this.post) {
      const node = this.nodes[id];
      node.children = dyn[id];
      let maxOwn = -1;
      for (const u of node.own) { mark[u] = id; maxOwn = Math.max(maxOwn, this.pos[u]); }
      const ext: number[] = [];
      const take = (v: number) => { if (mark[v] !== id && this.pos[v] > maxOwn) { mark[v] = id; ext.push(v); } };
      for (const u of node.own) for (let q = deg[u]; q < deg[u + 1]; q++) take(adj[q]);
      for (const c of node.children) {
        const cv = this.nodes[c].vars, ck = this.nodes[c].own.length;
        for (let t = ck; t < cv.length; t++) take(cv[t]);
      }
      ext.sort((x, y) => this.pos[x] - this.pos[y]);
      const own = Array.from(node.own).sort((x, y) => this.pos[x] - this.pos[y]);
      node.own = Int32Array.from(own);
      node.vars = Int32Array.from([...own, ...ext]);
      if (ext.length) dyn[owner[ext[0]]].push(id);
    }
  }

  /** Numeric layout of this pattern in postorder: per front its size, assembly
   * offsets for A's entries and its children's contribution maps -- everything
   * factoring a front needs, without the global numbering, so a worker can run
   * the same kernel on any range of the postorder (parfrontal.ts). */
  plan(A: CSC): Plan {
    if (this.plan_) return this.plan_;
    const n = this.n, Ap = A.colPtr, Ai = A.rowIdx, pos = this.pos, nn = this.post.length;
    // number fronts by a postorder of the assembly tree itself (the geometric
    // postorder is a valid elimination order but not one where every assembly
    // subtree is a contiguous range, which the parallel tasks rely on)
    const isChild = new Uint8Array(this.nodes.length);
    for (const nd of this.nodes) for (const c of nd.children) isChild[c] = 1;
    const order: number[] = [];
    for (const r of this.post) {
      if (isChild[r]) continue;
      const stack: [number, number][] = [[r, 0]];
      while (stack.length) {
        const top = stack[stack.length - 1], kids = this.nodes[top[0]].children;
        if (top[1] < kids.length) stack.push([kids[top[1]++], 0]);
        else { order.push(top[0]); stack.pop(); }
      }
    }
    if (order.length !== nn) throw new Error(`FrontalLU.plan: ${order.length} of ${nn} fronts in the assembly tree`);
    const xOf = new Int32Array(this.nodes.length);
    order.forEach((id, x) => { xOf[id] = x; });
    const ownerX = new Int32Array(n);
    for (let x = 0; x < nn; x++) for (const u of this.nodes[order[x]].own) ownerX[u] = x;
    const entPtr = new Int32Array(nn + 1);
    for (let j = 0; j < n; j++) for (let q = Ap[j]; q < Ap[j + 1]; q++) {
      const i = Ai[q];
      entPtr[(pos[i] < pos[j] ? ownerX[i] : ownerX[j]) + 1]++;
    }
    for (let x = 0; x < nn; x++) entPtr[x + 1] += entPtr[x];
    const at = entPtr.slice(0, nn), entQ = new Int32Array(entPtr[nn]), entOff = new Int32Array(entPtr[nn]);
    const local = new Int32Array(n).fill(-1);
    const specs: NodeSpec[] = [], vars: Int32Array[] = [];
    for (let x = 0; x < nn; x++) {
      const node = this.nodes[order[x]];
      vars.push(node.vars);
      specs.push({ m: node.vars.length, k: node.own.length, children: node.children.map(c => xOf[c]), maps: [], parent: -1 });
    }
    for (let j = 0; j < n; j++) for (let q = Ap[j]; q < Ap[j + 1]; q++) {
      const i = Ai[q];
      entQ[at[pos[i] < pos[j] ? ownerX[i] : ownerX[j]]++] = q;
    }
    const colOf = new Int32Array(Ai.length);
    for (let j = 0; j < n; j++) colOf.fill(j, Ap[j], Ap[j + 1]);
    const flops = new Float64Array(nn), fOff = new Float64Array(nn + 1), kOff = new Int32Array(nn + 1);
    for (let x = 0; x < nn; x++) {
      const s = specs[x], v = vars[x], m = s.m, k = s.k;
      for (let t = 0; t < m; t++) local[v[t]] = t;
      for (let t = entPtr[x]; t < entPtr[x + 1]; t++) {
        const q = entQ[t];
        entOff[t] = local[Ai[q]] * m + local[colOf[q]];
      }
      for (const c of s.children) {
        const cv = vars[c], kc = specs[c].k;
        s.maps.push(Int32Array.from(cv.subarray(kc), u => local[u]));
        specs[c].parent = x;
      }
      for (let t = 0; t < m; t++) local[v[t]] = -1;
      for (let p = 0; p < k; p++) flops[x] += 2 * (m - p) * (m - p);
      fOff[x + 1] = fOff[x] + k * (2 * m - k);
      kOff[x + 1] = kOff[x] + k;
    }
    this.plan_ = { id: nextPlanId++, nn, specs, vars, entPtr, entQ, entOff, flops, fOff, kOff };
    return this.plan_;
  }

  /** This pattern's resident engine, when one is installed (null: the TS path). */
  private resident(): FrontalEngine | null {
    if (!engineFactory) return null;
    if (!this.engine) {
      const P = this.plan_!;
      this.engine = engineFactory({
        n: this.n, m: P.specs.map(s => s.m), k: P.specs.map(s => s.k), entPtr: P.entPtr, entOff: P.entOff,
        children: P.specs.map(s => s.children), maps: P.specs.map(s => s.maps), vars: P.vars,
      });
    }
    return this.engine;
  }

  /** A pool factorization starts: setFactors ranges follow, in any order. */
  beginFactors(A: CSC): void { this.plan(A); this.resident()?.beginImport(); }

  /** Free the resident engine's memory (the GridSolver dropped this pattern). */
  dispose(): void { this.engine?.dispose(); this.engine = null; }

  /** Numeric factorization of A (same pattern as at analysis). */
  factor(A: CSC, pivTol = 1e-14): this {
    const P = this.plan(A), nn = P.nn, vals = gatherValues(P, A);
    const tiny = pivTol * absMax(A.val);
    const eng = this.resident();
    if (eng) {
      try { eng.factor(vals, tiny); } catch (e) { throw asPivotError(e); }
      return this;
    }
    const buf = new Float64Array(P.fOff[nn]), perm = new Int32Array(P.kOff[nn]);
    const contrib: (Float64Array | null)[] = new Array(nn).fill(null);
    for (let x = 0; x < nn; x++) {
      const kids = P.specs[x].children.map(c => { const C = contrib[c]; contrib[c] = null; return C; });
      contrib[x] = factorNode(P, x, vals, 0, kids, tiny, buf, P.fOff[x], perm, P.kOff[x]);
    }
    this.setFactors(0, nn - 1, buf, 0, perm, 0);
    return this;
  }

  /** Install the factors of postorder range a..b, packed from P.fOff[a] / P.kOff[a] at buf[bufBase] / perm[permBase]. */
  setFactors(a: number, b: number, buf: Float64Array, bufBase: number, perm: Int32Array, permBase: number): void {
    const P = this.plan_!;
    const eng = this.resident();
    if (eng) { eng.importFactors(a, b, buf, bufBase, perm, permBase); return; }
    if (this.facOff.length !== P.nn) {
      this.facOff = new Float64Array(P.nn); this.permOff = new Int32Array(P.nn);
      this.facBuf = new Array(P.nn); this.permBuf = new Array(P.nn);
    }
    for (let x = a; x <= b; x++) {
      this.facBuf[x] = buf; this.facOff[x] = bufBase + P.fOff[x] - P.fOff[a];
      this.permBuf[x] = perm; this.permOff[x] = permBase + P.kOff[x] - P.kOff[a];
    }
  }

  /** x = A \ b with the current factors. */
  solve(b: Float64Array, out = new Float64Array(this.n)): Float64Array {
    if (this.engine) return this.engine.solve(b, out);
    const P = this.plan_!, nn = P.nn;
    const y = Float64Array.from(b);       // indexed by unknown
    let maxM = 1; for (const s of P.specs) maxM = Math.max(maxM, s.m);
    const buf = new Float64Array(maxM);
    // forward: L y = P b, node by node in postorder
    for (let x = 0; x < nn; x++) {
      const { m, k } = P.specs[x], vars = P.vars[x], F = this.facBuf[x], o = this.facOff[x];
      const perm = this.permBuf[x], po = this.permOff[x], lo = o + k * m;
      for (let t = 0; t < k; t++) buf[t] = y[vars[t]];
      for (let p = 0; p < k; p++) { const ip = perm[po + p]; if (ip !== p) { const t = buf[p]; buf[p] = buf[ip]; buf[ip] = t; } }
      // unit lower solve on the own block (strict lower part stored in U's rows: F[i][s], s < i)
      for (let i = 1; i < k; i++) {
        let s_ = buf[i];
        const ri = o + i * m;
        for (let s = 0; s < i; s++) s_ -= F[ri + s] * buf[s];
        buf[i] = s_;
      }
      for (let t = 0; t < k; t++) y[vars[t]] = buf[t];
      for (let i = k; i < m; i++) {
        const ri = lo + (i - k) * k;
        let s_ = 0;
        for (let s = 0; s < k; s++) s_ += F[ri + s] * buf[s];
        y[vars[i]] -= s_;
      }
    }
    // backward: U x = y, reverse postorder
    for (let x = nn - 1; x >= 0; x--) {
      const { m, k } = P.specs[x], vars = P.vars[x], F = this.facBuf[x], o = this.facOff[x];
      for (let i = k - 1; i >= 0; i--) {
        const ri = o + i * m;
        let s_ = y[vars[i]];
        for (let s = i + 1; s < m; s++) s_ -= F[ri + s] * y[vars[s]];
        y[vars[i]] = s_ / F[ri + i];
      }
    }
    out.set(y);
    return out;
  }
}

let nextPlanId = 1;

/** One front of a plan, in postorder numbering (see FrontalLU.plan). */
export interface NodeSpec {
  m: number; k: number;
  children: number[];       // postorder indices, in assembly order
  maps: Int32Array[];       // per child: its contribution rows/columns -> this front's local index
  parent: number;           // -1 at a root
}

export interface Plan {
  id: number; nn: number;
  specs: NodeSpec[];
  vars: Int32Array[];       // global unknowns of each front (coordinator only)
  entPtr: Int32Array;       // A's entries assembled by front x: entPtr[x] .. entPtr[x+1]
  entQ: Int32Array;         // ... their positions in A.val (coordinator only)
  entOff: Int32Array;       // ... and their offsets in the m x m front
  flops: Float64Array;
  fOff: Float64Array;       // packed U | L21 offsets: front x takes k (2m - k) values
  kOff: Int32Array;         // pivot offsets (= elimination positions)
}

export function gatherValues(P: Plan, A: CSC): Float64Array {
  const v = new Float64Array(P.entQ.length), Ax = A.val, q = P.entQ;
  for (let t = 0; t < q.length; t++) v[t] = Ax[q[t]];
  return v;
}

export function absMax(a: Float64Array): number { let s = 0; for (let q = 0; q < a.length; q++) s = Math.max(s, Math.abs(a[q])); return s; }

/** A replacement for factorNode's arithmetic -- assembly, dense LU of the own
 * columns, packing -- with the same inputs and bitwise-identical results:
 * wasm-compute-kit's FrontFactor (WebAssembly SIMD). Throws an error carrying
 * `column` when an own column has no pivot. Installed per thread (each pool
 * worker installs its own); null = the TS loops below. */
export interface FrontKernel {
  factor(m: number, k: number, entOff: Int32Array, vals: Float64Array, kids: readonly { C: Float64Array; map: Int32Array }[],
         tiny: number, out: Float64Array, o: number, perm: Int32Array, po: number): Float64Array | null;
}
let frontKernel: FrontKernel | null = null;

/** A whole-pattern replacement: the assembly tree resident in another memory
 * (wasm-compute-kit's Multifrontal), factored and solved there, bitwise the TS
 * path's factors and solutions. factor() keeps the factors resident;
 * importFactors() takes ranges factored elsewhere (the pool) -- the TS factor
 * buffers are then never kept; factorRange() is a pool task. */
export interface FrontalEngine {
  factor(vals: Float64Array, tiny: number): void;
  importFactors(a: number, b: number, buf: Float64Array, bufBase: number, perm: Int32Array, permBase: number): void;
  beginImport(): void;
  solve(b: Float64Array, out?: Float64Array): Float64Array;
  factorRange(a: number, b: number, vals: Float64Array, tiny: number, ext: readonly [number, Float64Array][], exports: readonly number[]):
    { buf: Float64Array; perm: Int32Array; out: [number, Float64Array][] };
  dispose(): void;
}
export interface FrontalTreeSpec {
  n: number; m: number[]; k: number[]; entPtr: Int32Array; entOff: Int32Array;
  children: number[][]; maps: Int32Array[][]; vars?: Int32Array[];
}
let engineFactory: ((t: FrontalTreeSpec) => FrontalEngine) | null = null;
/** Install (or with null remove) this thread's engine factory; patterns analysed after this use it. */
export function setFrontalEngine(f: ((t: FrontalTreeSpec) => FrontalEngine) | null): void { engineFactory = f; }
export function getFrontalEngine(): ((t: FrontalTreeSpec) => FrontalEngine) | null { return engineFactory; }

/** An engine's or kernel's no-pivot error (carrying column, and front where known) as FrontalPivotError. */
export function asPivotError(e: unknown, front = -1): unknown {
  if (!(e instanceof Error) || typeof (e as { column?: unknown }).column !== "number") return e;
  const c = e as unknown as { column: number; k: number; front?: number };
  const x = c.front != null && c.front >= 0 ? c.front : front;
  return new FrontalPivotError(`front ${x}: no pivot for own column ${c.column} of ${c.k}`);
}
/** Install (or with null remove) this thread's front kernel. */
export function setFrontKernel(k: FrontKernel | null): void { frontKernel = k; }
export function getFrontKernel(): FrontKernel | null { return frontKernel; }

/** Assemble and factor front x: A's entries (vals[t - v0] for t in entPtr[x]..), then
 * the children's contribution blocks in order; dense LU of the own columns. Writes
 * U | L21 to out at o and the pivots to perm at po; returns the Schur complement
 * (null at a root). The one kernel the serial and the worker paths share, so the
 * two give bitwise identical factors. */
export function factorNode(P: Pick<Plan, "specs" | "entPtr" | "entOff">, x: number, vals: Float64Array, v0: number,
                           kids: (Float64Array | null)[], tiny: number, out: Float64Array, o: number, perm: Int32Array, po: number): Float64Array | null {
  const s = P.specs[x], m = s.m, k = s.k, entOff = P.entOff;
  if (frontKernel) {
    const e0 = P.entPtr[x], e1 = P.entPtr[x + 1];
    try {
      return frontKernel.factor(m, k, entOff.subarray(e0, e1), vals.subarray(e0 - v0, e1 - v0),
        kids.map((C, c) => ({ C: C!, map: s.maps[c] })), tiny, out, o, perm, po);
    } catch (e) {
      throw asPivotError(e, x);
    }
  }
  const F = new Float64Array(m * m);
  for (let t = P.entPtr[x], e = P.entPtr[x + 1]; t < e; t++) F[entOff[t]] += vals[t - v0];
  for (let c = 0; c < kids.length; c++) {
    const C = kids[c]!, map = s.maps[c], mc = map.length;
    for (let r = 0; r < mc; r++) {
      const row = map[r] * m, cr = r * mc;
      for (let q = 0; q < mc; q++) F[row + map[q]] += C[cr + q];
    }
  }
  denseFrontLU(F, m, k, perm.subarray(po, po + k), tiny, x);
  out.set(F.subarray(0, k * m), o);
  const lo = o + k * m;
  for (let i = k; i < m; i++) for (let q = 0; q < k; q++) out[lo + (i - k) * k + q] = F[i * m + q];
  if (m === k) return null;
  const mc = m - k, C = new Float64Array(mc * mc);
  for (let i = 0; i < mc; i++) C.set(F.subarray((i + k) * m + k, (i + k) * m + m), i * mc);
  return C;
}

/** Blocked right-looking LU of the first k columns of the m x m row-major front
 * F, pivots chosen among rows 0..k-1 (LAPACK getrf order: whole rows swapped,
 * so earlier multipliers move with their rows). Panels of NB columns are
 * factored unblocked; the trailing block then takes one rank-NB update, a
 * row-by-row loop over NB cached U rows -- 3-4x the unblocked throughput on
 * fronts of a few hundred. */
const NB = 32;
function denseFrontLU(F: Float64Array, m: number, k: number, perm: Int32Array, tiny: number, id: number): void {
  for (let p0 = 0; p0 < k; p0 += NB) {
    const p1 = Math.min(p0 + NB, k);
    // ---- panel: columns p0..p1-1, all rows p0..m-1, updates confined to the panel
    for (let p = p0; p < p1; p++) {
      let ip = p, amax = Math.abs(F[p * m + p]);
      for (let i = p + 1; i < k; i++) { const v = Math.abs(F[i * m + p]); if (v > amax) { amax = v; ip = i; } }
      if (!(amax > tiny)) throw new FrontalPivotError(`front ${id}: no pivot for own column ${p} of ${k}`);
      perm[p] = ip;
      if (ip !== p) {
        const a = p * m, b = ip * m;
        for (let s = 0; s < m; s++) { const t = F[a + s]; F[a + s] = F[b + s]; F[b + s] = t; }
      }
      const prow = p * m, inv = 1 / F[prow + p];
      for (let i = p + 1; i < m; i++) {
        const ri = i * m, f = (F[ri + p] *= inv);
        if (f === 0) continue;
        for (let s = p + 1; s < p1; s++) F[ri + s] -= f * F[prow + s];
      }
    }
    if (p1 >= m) break;
    // ---- U12 = L11^-1 A12 for the panel rows, columns p1..m-1
    for (let p = p0; p < p1; p++) {
      const rp = p * m;
      for (let t = p0; t < p; t++) {
        const f = F[rp + t];
        if (f === 0) continue;
        const rt = t * m;
        for (let s = p1; s < m; s++) F[rp + s] -= f * F[rt + s];
      }
    }
    // ---- trailing update: rows p1..m-1, columns p1..m-1, rank p1 - p0
    for (let i = p1; i < m; i++) {
      const ri = i * m;
      for (let t = p0; t < p1; t++) {
        const f = F[ri + t];
        if (f === 0) continue;
        const rt = t * m;
        let s = p1;
        for (; s + 3 < m; s += 4) {
          F[ri + s] -= f * F[rt + s];
          F[ri + s + 1] -= f * F[rt + s + 1];
          F[ri + s + 2] -= f * F[rt + s + 2];
          F[ri + s + 3] -= f * F[rt + s + 3];
        }
        for (; s < m; s++) F[ri + s] -= f * F[rt + s];
      }
    }
  }
}
