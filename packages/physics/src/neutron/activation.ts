// Activation, decay heat and a contact (shutdown) gamma dose-rate proxy per region, after
// an operating history, from the blanket transport's per-region coarse-group track length.
//
// Data: activation_sidecar.json (exported from OpenMC), built from one
// OpenMC CE run of the ARC baseline and the ENDF/B-VIII.0 depletion chain
// (chain_endf_b8.0.xml, OpenMC's):
//   - per cell, the depletion chain pruned to nuclides reachable from the initial
//     composition through <= 2 neutron reactions and any number of decays;
//   - per cell and reaction, Gc-group microscopic cross sections (barns) collapsed in that
//     cell's own CE spectrum: sigma_c = sum_{g in c} R_g / sum_{g in c} phi_g, with R_g the
//     directly tallied CE rate for nuclides initially present (self-shielding included) and
//     the infinite-dilution pointwise collapse (OpenMC's MicroXS.from_multigroup_flux) for
//     products. Group 0 = highest energy, as the neutpack;
//   - per cell and nuclide, a contact-dose coefficient (see below).
//
// Region reaction rate per atom = sum_c sigma_c * S * T_c / V, with T_c the region's track
// length in coarse group c per source neutron (the GPU kernel accumulates it like the damage
// responses; transportReference's per-group flux is summed into the coarse groups here), S
// the neutron rate and V the region volume. Inventories then follow dN/dt = A N, A = decay +
// transmutation, solved with CRAM-48 in the incomplete-partial-fraction form OpenMC uses
// (same coefficients, Pusa 2016): one exact matrix exponential per constant-power interval,
// one per cooling interval. The pruned chains have ~10-350 nuclides and the matrix is block
// lower triangular in decay order (cycles only through reactions), so each of the 24 complex
// shifted solves per interval is a forward substitution over the strongly connected
// components: a full history + 9 cooling times for 7 regions is a few ms.
//
// Contact dose (FISPACT-II's semi-infinite-slab surface formula):
//   D [Sv/h] = C * (B/2) * sum_lines (mu_en/rho)_air(E) / (mu/rho)_mat(E) * E[MeV] * S_E,
// C = 5.76e-10 (Sv/h per MeV/kg/s), B = 2, S_E photons per kilogram per second; the sidecar folds everything but the
// inventory into dose_k (MeV/s per atom, attenuation-weighted) per cell and nuclide. It is
// the dose at the surface of a thick slab of that material alone: a proxy for ranking
// regions and cooling times, not a shutdown-dose-rate map of the plant (no geometry, no
// shielding by other components, no streaming).
//
// What the chain does not carry: light-ion products of (n,p)/(n,a)/(n,t) (no H/He/T from
// the reactions -- the blanket's tritium is the tritium module's business), and it has no
// capture branching to isomers except where the chain lists them.

import { BlanketGeometry, REGIONS } from "./geometry.js";
import { damageVolumes, offsetPolygon, revolvedVolume } from "./damage.js";
import type { RegionFill } from "./reference.js";

export const FPY_S = 3.15576e7;
const EV_J = 1.602176634e-19;

// ---- sidecar

interface SidecarJson {
  format_version: number;
  groups: string;
  G: number;
  Gc: number;
  coarse_of_group: number[];
  coarse_edges_eV: number[];
  design: Record<string, unknown>;
  neutrons_per_s: number;
  dose: { C: number; B: number };
  nuclides: { name: string; half_life_s: number | null; decay_energy_eV: number; decay: [number, number][] }[];
  cells: Record<string, {
    material: string; density_g_cm3: number; volume_cm3: number;
    nuclides: number[]; n0: number[];
    reactions: [number, number, string, number[], number[]?][];
    dose_k: number[];
    ce_track: number[]; ce_track_rel_sd: number[];
  }>;
}

export interface ActNuclide {
  name: string;
  /** 1/s; 0 = stable. */
  lambda: number;
  /** Recoverable decay energy per decay, eV (no neutrinos). */
  qEV: number;
  /** Decay daughters: global nuclide index and branching ratio. */
  decay: { to: number; br: number }[];
}

export interface ActReaction {
  /** Local indices (into ActCell.nuclides); `to` = -1 when the product is outside the chain. */
  from: number;
  to: number;
  type: string;
  /** Gc-group microscopic cross section, barns (times the branching ratio of this target). */
  sigma: Float64Array;
  /** Light nuclides also produced (local indices), e.g. H3 from (n,t), He4 from (n,a): what
   * openmc.deplete adds for each reaction (its REACTIONS secondaries table). */
  secondaries: Int32Array;
}

export interface ActCell {
  material: string;
  densityGcm3: number;
  /** The CE run's cell volume (cm3), for regression only: rates use the live geometry. */
  volumeCm3: number;
  /** Global nuclide indices of this cell's pruned chain. */
  nuclides: Int32Array;
  /** Initial atom density per local nuclide, atoms/cm3 (0 for products). */
  n0: Float64Array;
  reactions: ActReaction[];
  /** Contact-dose coefficient per local nuclide: sum over its decay photons of
   * (mu_en/rho)_air / (mu/rho)_mat * E[MeV] * (photons/s per atom). */
  doseK: Float64Array;
  /** The CE run's coarse-group track length per source neutron (cm) and its relative
   * standard deviation: running activation on these reproduces the OpenMC reference. */
  ceTrack: Float64Array;
  ceTrackRelSd: Float64Array;
}

export interface ActivationSidecar {
  G: number;
  Gc: number;
  /** Fine group (pack order, 0 = highest) -> coarse group. */
  coarseOf: Int32Array;
  coarseEdgesEV: number[];
  nuclides: ActNuclide[];
  cells: Map<string, ActCell>;
  doseC: number;
  doseB: number;
  design: Record<string, unknown>;
}

export function parseActivationSidecar(j: SidecarJson): ActivationSidecar {
  if (j.format_version !== 1) throw new Error(`activation sidecar format ${j.format_version}; expected 1`);
  const nuclides: ActNuclide[] = j.nuclides.map((n) => ({
    name: n.name, lambda: n.half_life_s ? Math.LN2 / n.half_life_s : 0, qEV: n.decay_energy_eV,
    decay: n.decay.map(([to, br]) => ({ to, br })),
  }));
  const cells = new Map<string, ActCell>();
  for (const [name, c] of Object.entries(j.cells)) {
    cells.set(name, {
      material: c.material, densityGcm3: c.density_g_cm3, volumeCm3: c.volume_cm3,
      nuclides: Int32Array.from(c.nuclides), n0: Float64Array.from(c.n0),
      reactions: c.reactions.map(([from, to, type, s, sec]) => ({ from, to, type, sigma: Float64Array.from(s), secondaries: Int32Array.from(sec ?? []) })),
      doseK: Float64Array.from(c.dose_k), ceTrack: Float64Array.from(c.ce_track), ceTrackRelSd: Float64Array.from(c.ce_track_rel_sd),
    });
  }
  return {
    G: j.G, Gc: j.Gc, coarseOf: Int32Array.from(j.coarse_of_group), coarseEdgesEV: j.coarse_edges_eV,
    nuclides, cells, doseC: j.dose.C, doseB: j.dose.B, design: j.design,
  };
}

// ---- volumes

/** Exact region volumes (cm3) of every material region: the VV layers as solids of
 * revolution of the mitred offsets, the tank / shield / coil / blanket from the boxes. */
export function activationVolumes(geom: BlanketGeometry): Record<string, number> {
  const vol = damageVolumes(geom);
  const cyl = (b: { rmin: number; rmax: number; zmin: number; zmax: number }) => Math.PI * (b.rmax ** 2 - b.rmin ** 2) * (b.zmax - b.zmin);
  const e = geom.layerEdges;
  vol.blanket = cyl(geom.blanket) - revolvedVolume(offsetPolygon(geom.poly, e[e.length - 1]!));
  vol.shield = cyl(geom.shield) - cyl(geom.tank);
  vol.coil = cyl(geom.coil) - cyl(geom.shield);
  return vol;
}

/** Per-region coarse-group track (cm per source neutron), [REGIONS.length * Gc], from
 * transportReference's per-region group flux (flux[r * G + g]). */
export function activationTrackFromFlux(flux: Float64Array, G: number, side: ActivationSidecar): Float64Array {
  if (G !== side.G) throw new Error(`activation sidecar has ${side.G} groups, flux ${G}`);
  const out = new Float64Array(REGIONS.length * side.Gc);
  for (let r = 0; r < REGIONS.length; r++) {
    for (let g = 0; g < G; g++) out[r * side.Gc + side.coarseOf[g]!] += flux[r * G + g]!;
  }
  return out;
}

/** The CE run's own track, laid out like activationTrackFromFlux (regions the sidecar has). */
export function activationTrackCE(side: ActivationSidecar, fill: RegionFill): Float64Array {
  const out = new Float64Array(REGIONS.length * side.Gc);
  REGIONS.forEach((r, i) => {
    const c = fill[r] ? side.cells.get(fill[r]!) : undefined;
    if (c && fill[r] === r) out.set(c.ceTrack, i * side.Gc);
  });
  return out;
}

// ---- CRAM-48 (incomplete partial fractions; OpenMC's openmc.deplete.cram coefficients)

const C48_THETA_R = [
  -4.465731934165702e+01, -5.284616241568964e+00, -8.867715667624458e+00, +3.493013124279215e+00,
  +1.564102508858634e+01, +1.742097597385893e+01, -2.834466755180654e+01, +1.661569367939544e+01,
  +8.011836167974721e+00, -2.056267541998229e+00, +1.449208170441839e+01, +1.853807176907916e+01,
  +9.932562704505182e+00, -2.244223871767187e+01, +8.590014121680897e-01, -1.286192925744479e+01,
  +1.164596909542055e+01, +1.806076684783089e+01, +5.870672154659249e+00, -3.542938819659747e+01,
  +1.901323489060250e+01, +1.885508331552577e+01, -1.734689708174982e+01, +1.316284237125190e+01,
];
const C48_THETA_I = [
  +6.233225190695437e+01, +4.057499381311059e+01, +4.325515754166724e+01, +3.281615453173585e+01,
  +1.558061616372237e+01, +1.076629305714420e+01, +5.492841024648724e+01, +1.316994930024688e+01,
  +2.780232111309410e+01, +3.794824788914354e+01, +1.799988210051809e+01, +5.974332563100539e+00,
  +2.532823409972962e+01, +5.179633600312162e+01, +3.536456194294350e+01, +4.600304902833652e+01,
  +2.287153304140217e+01, +8.368200580099820e+00, +3.029700159040121e+01, +5.834381701800013e+01,
  +1.194282058271408e+00, +3.583428564427879e+00, +4.883941101108207e+01, +2.042951874827759e+01,
];
const C48_ALPHA_R = [
  +6.387380733878774e+02, +1.909896179065730e+02, +4.236195226571914e+02, +4.645770595258726e+02,
  +7.765163276752432e+02, +1.907115136768522e+03, +2.909892685603256e+03, +1.944772206620450e+02,
  +1.382799786972332e+05, +5.628442079602433e+03, +2.151681283794220e+02, +1.324720240514420e+03,
  +1.617548476343347e+04, +1.112729040439685e+02, +1.074624783191125e+02, +8.835727765158191e+01,
  +9.354078136054179e+01, +9.418142823531574e+01, +1.040012390717851e+02, +6.861882624343235e+01,
  +8.766654491283722e+01, +1.056007619389650e+02, +7.738987569039419e+01, +1.041366366475571e+02,
];
const C48_ALPHA_I = [
  -6.743912502859256e+02, -3.973203432721332e+02, -2.041233768918671e+03, -1.652917287299683e+03,
  -1.783617639907328e+04, -5.887068595142284e+04, -9.953255345514561e+03, -1.427131226068449e+03,
  -3.256885197214938e+06, -2.924284515884309e+04, -1.121774011188224e+03, -6.370088443140973e+04,
  -1.008798413156542e+06, -8.837109731680418e+01, -1.457246116408180e+02, -6.388286188419360e+01,
  -2.195424319460237e+02, -6.719055740098034e+02, -1.693747595553868e+02, -1.177598523430493e+01,
  -4.596464999363902e+03, -1.738294585524067e+03, -4.311715386228984e+01, -2.777743732451969e+02,
];
const C48_ALPHA0 = 2.258038182743983e-47;

/** A sparse transmutation system dN/dt = A N over one cell's pruned chain, ordered so A is
 * block lower triangular (strongly connected components in topological order). */
export class BatemanSystem {
  readonly n: number;
  /** order[k] = local nuclide at position k. */
  readonly order: Int32Array;
  readonly pos: Int32Array;
  /** Block k spans positions blk[k] .. blk[k+1]. */
  private readonly blk: Int32Array;
  private readonly blkOf: Int32Array;
  /** Off-diagonal entries by row (positions): rowPtr, col, and which source they come from. */
  private readonly rowPtr: Int32Array;
  private readonly col: Int32Array;
  private readonly dec: Float64Array; // decay part of A[row, col] (lambda * br)
  /** Reactions feeding A[row, col] (entry q owns gainPtr[q] .. gainPtr[q+1]) and how many
   * of that nuclide each makes (an (n,2a) gives two He4). */
  private readonly gainPtr: Int32Array;
  private readonly gainRx: Int32Array;
  private readonly gainMul: Float64Array;
  private readonly lambda: Float64Array;
  /** Reactions removing each nuclide, as indices into cell.reactions (CSR). */
  private readonly lossPtr: Int32Array;
  private readonly loss: Int32Array;

  /** `decayOnly`: the ordering of the decay graph alone (a DAG, so every block is one
   * nuclide and cooling steps are exact forward substitutions; through the irradiation's
   * reaction cycles, pivoting in a block would leak ~1e-16 of its largest member into
   * physically empty ones). Such a system ignores `rate` in step(). */
  constructor(cell: ActCell, nuclides: ActNuclide[], readonly decayOnly = false) {
    const n = (this.n = cell.nuclides.length);
    const local = new Map<number, number>();
    cell.nuclides.forEach((g, i) => local.set(g, i));
    this.lambda = Float64Array.from(cell.nuclides, (g) => nuclides[g]!.lambda);
    // edges parent -> daughter (local)
    type E = { from: number; to: number; dec: number; rx: number };
    // (a reaction with several products appears once per product, rx >= 0 each time)
    const edges: E[] = [];
    cell.nuclides.forEach((g, i) => {
      for (const d of nuclides[g]!.decay) {
        const t = local.get(d.to);
        if (t !== undefined && d.br > 0) edges.push({ from: i, to: t, dec: this.lambda[i]! * d.br, rx: -1 });
      }
    });
    const lossLists: number[][] = Array.from({ length: n }, () => []);
    cell.reactions.forEach((r, k) => {
      if (decayOnly) return;
      lossLists[r.from]!.push(k);
      if (r.to >= 0 && r.to !== r.from) edges.push({ from: r.from, to: r.to, dec: 0, rx: k });
      for (const t of r.secondaries) if (t !== r.from) edges.push({ from: r.from, to: t, dec: 0, rx: k });
    });
    this.lossPtr = new Int32Array(n + 1);
    for (let i = 0; i < n; i++) this.lossPtr[i + 1] = this.lossPtr[i]! + lossLists[i]!.length;
    this.loss = Int32Array.from(lossLists.flat());
    // Tarjan SCC (iterative); Tarjan emits components in reverse topological order
    const adj: number[][] = Array.from({ length: n }, () => []);
    for (const e of edges) adj[e.from]!.push(e.to);
    const idx = new Int32Array(n).fill(-1), low = new Int32Array(n), onStack = new Uint8Array(n);
    const stack: number[] = [], comps: number[][] = [];
    let counter = 0;
    for (let s = 0; s < n; s++) {
      if (idx[s] !== -1) continue;
      const work: [number, number][] = [[s, 0]];
      idx[s] = low[s] = counter++; stack.push(s); onStack[s] = 1;
      while (work.length) {
        const top = work[work.length - 1]!;
        const [v, k] = top;
        if (k < adj[v]!.length) {
          top[1]++;
          const w = adj[v]![k]!;
          if (idx[w] === -1) {
            idx[w] = low[w] = counter++; stack.push(w); onStack[w] = 1;
            work.push([w, 0]);
          } else if (onStack[w]) low[v] = Math.min(low[v]!, idx[w]!);
        } else {
          work.pop();
          if (work.length) { const u = work[work.length - 1]![0]; low[u] = Math.min(low[u]!, low[v]!); }
          if (low[v] === idx[v]) {
            const comp: number[] = [];
            let w: number;
            do { w = stack.pop()!; onStack[w] = 0; comp.push(w); } while (w !== v);
            comps.push(comp);
          }
        }
      }
    }
    comps.reverse();
    this.order = new Int32Array(n);
    this.pos = new Int32Array(n);
    this.blk = new Int32Array(comps.length + 1);
    this.blkOf = new Int32Array(n);
    let p = 0;
    comps.forEach((c, k) => {
      this.blk[k] = p;
      for (const v of c) { this.order[p] = v; this.pos[v] = p; this.blkOf[p] = k; p++; }
    });
    this.blk[comps.length] = n;
    // rows by position, merging duplicate (row, col) pairs
    const rows: Map<number, { dec: number; rx: number[] }>[] = Array.from({ length: n }, () => new Map());
    for (const e of edges) {
      const r = this.pos[e.to]!, c = this.pos[e.from]!;
      const m = rows[r]!.get(c) ?? { dec: 0, rx: [] };
      m.dec += e.dec;
      if (e.rx >= 0) m.rx.push(e.rx);
      rows[r]!.set(c, m);
    }
    this.rowPtr = new Int32Array(n + 1);
    for (let i = 0; i < n; i++) this.rowPtr[i + 1] = this.rowPtr[i]! + rows[i]!.size;
    const nnz = this.rowPtr[n]!;
    this.col = new Int32Array(nnz); this.dec = new Float64Array(nnz);
    this.gainPtr = new Int32Array(nnz + 1);
    const gRx: number[] = [], gMul: number[] = [];
    let q = 0;
    for (let i = 0; i < n; i++) {
      for (const [c, m] of [...rows[i]!.entries()].sort((a, b) => a[0] - b[0])) {
        this.col[q] = c; this.dec[q] = m.dec;
        const cnt = new Map<number, number>();
        for (const r of m.rx) cnt.set(r, (cnt.get(r) ?? 0) + 1);
        for (const [r, k] of cnt) { gRx.push(r); gMul.push(k); }
        this.gainPtr[++q] = gRx.length;
      }
    }
    this.gainRx = Int32Array.from(gRx);
    this.gainMul = Float64Array.from(gMul);
  }

  get blocks(): number { return this.blk.length - 1; }
  get largestBlock(): number { let m = 0; for (let k = 0; k + 1 < this.blk.length; k++) m = Math.max(m, this.blk[k + 1]! - this.blk[k]!); return m; }

  /** Advances N (local order, atoms) by dt seconds with per-reaction rates (1/s per atom;
   * all zero = pure decay). CRAM-48. */
  step(N: Float64Array, dt: number, rate: Float64Array | null): Float64Array {
    const n = this.n;
    // matrix in position order: off-diagonals a[q], diagonal d[i], all times dt
    const a = new Float64Array(this.col.length), d = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const v = this.order[i]!;
      let l = this.lambda[v]!;
      if (rate) for (let k = this.lossPtr[v]!; k < this.lossPtr[v + 1]!; k++) l += rate[this.loss[k]!]!;
      d[i] = -l * dt;
      for (let q = this.rowPtr[i]!; q < this.rowPtr[i + 1]!; q++) {
        let s = this.dec[q]!;
        if (rate) for (let u = this.gainPtr[q]!; u < this.gainPtr[q + 1]!; u++) s += this.gainMul[u]! * rate[this.gainRx[u]!]!;
        a[q] = s * dt;
      }
    }
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = N[this.order[i]!]!;
    const xr = new Float64Array(n), xi = new Float64Array(n);
    for (let p = 0; p < 24; p++) {
      this.solve(a, d, C48_THETA_R[p]!, C48_THETA_I[p]!, y, xr, xi);
      const ar = C48_ALPHA_R[p]!, ai = C48_ALPHA_I[p]!;
      for (let i = 0; i < n; i++) y[i] += 2 * (ar * xr[i]! - ai * xi[i]!);
    }
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[this.order[i]!] = Math.max(0, y[i]! * C48_ALPHA0);
    return out;
  }

  /** (M - theta I) x = b, M = offdiag a + diag d, block forward substitution. */
  private solve(a: Float64Array, d: Float64Array, tr: number, ti: number, b: Float64Array, xr: Float64Array, xi: Float64Array): void {
    const nb = this.blk.length - 1;
    for (let k = 0; k < nb; k++) {
      const s = this.blk[k]!, e = this.blk[k + 1]!;
      if (e - s === 1) {
        let rr = b[s]!, ri = 0;
        for (let q = this.rowPtr[s]!; q < this.rowPtr[s + 1]!; q++) {
          const c = this.col[q]!;
          rr -= a[q]! * xr[c]!; ri -= a[q]! * xi[c]!;
        }
        const dr = d[s]! - tr, di = -ti, den = dr * dr + di * di;
        xr[s] = (rr * dr + ri * di) / den;
        xi[s] = (ri * dr - rr * di) / den;
        continue;
      }
      // dense block: complex Gaussian elimination with partial pivoting
      const m = e - s;
      const Mr = new Float64Array(m * m), Mi = new Float64Array(m * m), vr = new Float64Array(m), vi = new Float64Array(m);
      for (let i = 0; i < m; i++) {
        const row = s + i;
        Mr[i * m + i] = d[row]! - tr; Mi[i * m + i] = -ti;
        let rr = b[row]!, ri = 0;
        for (let q = this.rowPtr[row]!; q < this.rowPtr[row + 1]!; q++) {
          const c = this.col[q]!;
          if (c >= s && c < e) Mr[i * m + (c - s)] += a[q]!;
          else { rr -= a[q]! * xr[c]!; ri -= a[q]! * xi[c]!; }
        }
        vr[i] = rr; vi[i] = ri;
      }
      for (let c = 0; c < m; c++) {
        let piv = c, best = -1;
        for (let r = c; r < m; r++) { const v = Mr[r * m + c]! ** 2 + Mi[r * m + c]! ** 2; if (v > best) { best = v; piv = r; } }
        if (piv !== c) {
          for (let j = 0; j < m; j++) {
            let t = Mr[c * m + j]!; Mr[c * m + j] = Mr[piv * m + j]!; Mr[piv * m + j] = t;
            t = Mi[c * m + j]!; Mi[c * m + j] = Mi[piv * m + j]!; Mi[piv * m + j] = t;
          }
          let t = vr[c]!; vr[c] = vr[piv]!; vr[piv] = t; t = vi[c]!; vi[c] = vi[piv]!; vi[piv] = t;
        }
        const pr = Mr[c * m + c]!, pi = Mi[c * m + c]!, pd = pr * pr + pi * pi;
        for (let r = c + 1; r < m; r++) {
          const ur = Mr[r * m + c]!, ui = Mi[r * m + c]!;
          if (ur === 0 && ui === 0) continue;
          const fr = (ur * pr + ui * pi) / pd, fi = (ui * pr - ur * pi) / pd;
          for (let j = c; j < m; j++) {
            const cr = Mr[c * m + j]!, ci = Mi[c * m + j]!;
            Mr[r * m + j] -= fr * cr - fi * ci; Mi[r * m + j] -= fr * ci + fi * cr;
          }
          const cr = vr[c]!, ci = vi[c]!;
          vr[r] -= fr * cr - fi * ci; vi[r] -= fr * ci + fi * cr;
        }
      }
      for (let i = m - 1; i >= 0; i--) {
        let rr = vr[i]!, ri = vi[i]!;
        for (let j = i + 1; j < m; j++) {
          const cr = Mr[i * m + j]!, ci = Mi[i * m + j]!, yr = xr[s + j]!, yi = xi[s + j]!;
          rr -= cr * yr - ci * yi; ri -= cr * yi + ci * yr;
        }
        const pr = Mr[i * m + i]!, pi = Mi[i * m + i]!, pd = pr * pr + pi * pi;
        xr[s + i] = (rr * pr + ri * pi) / pd;
        xi[s + i] = (ri * pr - rr * pi) / pd;
      }
    }
  }
}

// ---- the region calculation

export interface IrradiationInterval {
  /** Seconds. */
  durationS: number;
  /** Fraction of the design fusion power (flux scales with it); 0 = a dwell. */
  power: number;
}

export interface ActivationOptions {
  fill?: RegionFill;
  /** Operating history; default one full-power year. */
  history?: IrradiationInterval[];
  /** Cooling times after the end of the history, s, ascending; default 1 s ... 100 y. */
  coolingS?: number[];
  /** Regions to compute; default every region with an activation cell. */
  regions?: string[];
  /** Contributors listed per cooling time and quantity. */
  top?: number;
  /** Nuclides left out of every total (still in `atoms`), e.g. ["H3"] when the bred tritium
   * is extracted from the FLiBe. Default none: H3 from Li-6(n,a) in the FLiBe and Be is
   * counted, as an unprocessed inventory (and as the OpenMC reference does). */
  exclude?: string[];
  /** Per-nuclide contributions below floorRel x the region's value of that quantity at
   * shutdown are dropped (default 1e-12): CRAM-48 leaves ~1e-22-relative round-off atoms in
   * short-lived nuclides that are physically empty, which otherwise read as e.g. a 1e-15 Sv/h
   * "Ta-184" dose after 100 y. */
  floorRel?: number;
}

export const DEFAULT_COOLING_S = [1, 60, 3600, 86400, 604800, 2.62974e6, FPY_S, 10 * FPY_S, 100 * FPY_S];
export const DEFAULT_COOLING_LABELS = ["1 s", "1 min", "1 h", "1 d", "1 wk", "1 mo", "1 y", "10 y", "100 y"];
export const ACTIVATION_REGIONS = ["fw", "vv_in", "channel", "be", "vv_out", "blanket", "tank", "shield", "coil"] as const;

export interface Contributor { nuclide: string; value: number; fraction: number }

export interface RegionActivation {
  volumeCm3: number;
  massKg: number;
  /** One entry per cooling time. */
  activityBq: Float64Array;
  specificActivityBqPerKg: Float64Array;
  decayHeatW: Float64Array;
  /** Contact gamma dose rate at a thick slab of this material, Sv/h (a proxy, see header). */
  contactDoseSvPerH: Float64Array;
  /** H3 activity alone, Bq (whether or not excluded from the totals). */
  tritiumBq: Float64Array;
  /** Top contributors per cooling time. */
  topActivity: Contributor[][];
  topHeat: Contributor[][];
  topDose: Contributor[][];
  /** Atoms per local nuclide at each cooling time (local order: cell.nuclides). */
  atoms: Float64Array[];
  /** At the end of the history (t = 0 of cooling). */
  shutdown: { activityBq: number; decayHeatW: number; contactDoseSvPerH: number };
  chainSize: number;
}

export interface ActivationResult {
  coolingS: number[];
  regions: Record<string, RegionActivation>;
  totals: { activityBq: Float64Array; decayHeatW: Float64Array };
  ms: number;
}

/** Inventories, activity, decay heat and contact dose per region. `track` is the per-region
 * coarse-group track length per source neutron ([REGIONS.length * side.Gc]: GpuTallies.actTrack,
 * activationTrackFromFlux or activationTrackCE); `S` the neutron rate at full power (n/s). */
export function computeActivation(
  side: ActivationSidecar, track: ArrayLike<number>, geom: BlanketGeometry, S: number, opts: ActivationOptions = {},
): ActivationResult {
  const t0 = performance.now();
  const fill = opts.fill ?? Object.fromEntries(ACTIVATION_REGIONS.map((r) => [r, r])) as RegionFill;
  const history = opts.history ?? [{ durationS: FPY_S, power: 1 }];
  const cool = opts.coolingS ?? DEFAULT_COOLING_S;
  const topN = opts.top ?? 5;
  const exclude = new Set(opts.exclude ?? []);
  const vols = activationVolumes(geom);
  const Gc = side.Gc;
  const regions: Record<string, RegionActivation> = {};
  const totA = new Float64Array(cool.length), totH = new Float64Array(cool.length);
  for (const r of opts.regions ?? ACTIVATION_REGIONS) {
    const ri = REGIONS.indexOf(r as (typeof REGIONS)[number]);
    const name = fill[r as keyof RegionFill];
    const cell = name ? side.cells.get(name) : undefined;
    const V = vols[r];
    if (ri < 0 || !cell || !V) continue;
    const sys = new BatemanSystem(cell, side.nuclides);
    const sysDecay = new BatemanSystem(cell, side.nuclides, true);
    // one-group rate per atom per reaction at full power: sum_c sigma_c [cm2] * S * T_c / V
    const phi = new Float64Array(Gc);
    for (let c = 0; c < Gc; c++) phi[c] = (S * track[ri * Gc + c]!) / V;
    const rate = new Float64Array(cell.reactions.length);
    cell.reactions.forEach((rx, k) => {
      let s = 0;
      for (let c = 0; c < Gc; c++) s += rx.sigma[c]! * phi[c]!;
      rate[k] = s * 1e-24;
    });
    let N: Float64Array = Float64Array.from(cell.n0, (x) => x * V);
    for (const h of history) {
      if (h.durationS <= 0) continue;
      N = h.power > 0 ? sys.step(N, h.durationS, rate.map((x) => x * h.power)) : sysDecay.step(N, h.durationS, null);
    }
    const nT = cool.length;
    const out: RegionActivation = {
      volumeCm3: V, massKg: (cell.densityGcm3 * V) / 1000,
      activityBq: new Float64Array(nT), specificActivityBqPerKg: new Float64Array(nT), decayHeatW: new Float64Array(nT),
      contactDoseSvPerH: new Float64Array(nT), tritiumBq: new Float64Array(nT), topActivity: [], topHeat: [], topDose: [], atoms: [],
      shutdown: { activityBq: 0, decayHeatW: 0, contactDoseSvPerH: 0 }, chainSize: sys.n,
    };
    const massKg = (cell.densityGcm3 * V) / 1000;
    // shutdown values set the noise floor
    const floorRel = opts.floorRel ?? 1e-12;
    let A0 = 0, H0 = 0, D0 = 0;
    for (let i = 0; i < sys.n; i++) {
      const nu = side.nuclides[cell.nuclides[i]!]!;
      if (N[i]! <= 0 || exclude.has(nu.name)) continue;
      A0 += nu.lambda * N[i]!; H0 += nu.lambda * N[i]! * nu.qEV * EV_J;
      D0 += (side.doseC * (side.doseB / 2) * cell.doseK[i]! * N[i]!) / massKg;
    }
    const fA = floorRel * A0, fH = floorRel * H0, fD = floorRel * D0;
    out.shutdown = { activityBq: A0, decayHeatW: H0, contactDoseSvPerH: D0 };
    let tPrev = 0;
    cool.forEach((t, k) => {
      if (t > tPrev) N = sysDecay.step(N, t - tPrev, null);
      tPrev = t;
      const a: Contributor[] = [], h: Contributor[] = [], dd: Contributor[] = [];
      let A = 0, H = 0, D = 0;
      for (let i = 0; i < sys.n; i++) {
        const nu = side.nuclides[cell.nuclides[i]!]!;
        if (N[i]! <= 0) continue;
        let act = nu.lambda * N[i]!;
        if (nu.name === "H3") out.tritiumBq[k] = act;
        if (exclude.has(nu.name)) continue;
        let heat = act * nu.qEV * EV_J;
        let dose = (side.doseC * (side.doseB / 2) * cell.doseK[i]! * N[i]!) / massKg;
        if (act < fA) act = 0;
        if (heat < fH) heat = 0;
        if (dose < fD) dose = 0;
        A += act; H += heat; D += dose;
        if (act > 0) a.push({ nuclide: nu.name, value: act, fraction: 0 });
        if (heat > 0) h.push({ nuclide: nu.name, value: heat, fraction: 0 });
        if (dose > 0) dd.push({ nuclide: nu.name, value: dose, fraction: 0 });
      }
      const top = (l: Contributor[], tot: number) => l.sort((x, y) => y.value - x.value).slice(0, topN).map((c) => ({ ...c, fraction: tot > 0 ? c.value / tot : 0 }));
      out.activityBq[k] = A; out.decayHeatW[k] = H; out.contactDoseSvPerH[k] = D;
      out.specificActivityBqPerKg[k] = A / out.massKg;
      out.topActivity.push(top(a, A)); out.topHeat.push(top(h, H)); out.topDose.push(top(dd, D));
      out.atoms.push(N.slice());
      totA[k] += A; totH[k] += H;
    });
    regions[r] = out;
  }
  return { coolingS: cool, regions, totals: { activityBq: totA, decayHeatW: totH }, ms: performance.now() - t0 };
}
