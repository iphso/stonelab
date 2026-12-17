/** Axisymmetric electrostatics on a graded tensor grid with Shortley-Weller
 * conductor boundaries: a line-for-line port of stonelab.ehd's grid, links,
 * AxiElectrostatics and field maps (src/stonelab/ehd.py). See the Python
 * module for the derivations; comments here mark only what the port does
 * differently (array layout: cell (i, j) is index i * nz + j, as numpy's
 * ravel of an (nr, nz) array). */

import { FrontalLU } from "./frontal";
import { type CSC, SparseBuilder } from "./sparse";

export const EPS0 = 8.8541878128e-12;
export const E_CHARGE = 1.602176634e-19;
export const K_BOLTZMANN = 1.380649e-23;

/** `pins`: points that must be faces exactly (an emitter's apex), graded piecewise between them (ehd.graded_faces). */
export function gradedFaces(lo: number, hi: number, finePoints: number[], hFine: number, hCoarse: number, growth = 1.15,
                            pins: number[] = []): Float64Array {
  const pin = pins.filter(p => lo < p && p < hi).sort((a, b) => a - b);
  if (pin.length) {
    const fine = [...finePoints, ...pin], cuts = [lo, ...pin, hi], out: number[] = [];
    for (let k = 0; k + 1 < cuts.length; k++) {
      const a = cuts[k], b = cuts[k + 1];
      const part = gradedFaces(a, b, fine.filter(p => a <= p && p <= b), hFine, hCoarse, growth);
      out.push(...(k ? part.subarray(1) : part));
    }
    return Float64Array.from(out);
  }
  const pts = finePoints.filter(p => lo <= p && p <= hi).sort((a, b) => a - b);
  const target = (x: number) => {
    if (pts.length === 0) return hCoarse;
    let d = Infinity;
    for (const p of pts) d = Math.min(d, Math.abs(p - x));
    return Math.min(hFine + (growth - 1) * d, hCoarse);
  };
  const faces = [lo];
  let x = lo;
  while (x < hi) {
    let h = target(x);
    h = Math.min(h, target(x + h));
    x = Math.min(x + h, hi);
    faces.push(x);
  }
  const n = faces.length;
  if (n > 2 && faces[n - 1] - faces[n - 2] < 0.3 * (faces[n - 2] - faces[n - 3])) faces.splice(n - 2, 1);
  return Float64Array.from(faces);
}

export class AxiGrid {
  readonly rFaces: Float64Array; readonly zFaces: Float64Array; readonly periodicZ: boolean;
  readonly rc: Float64Array; readonly zc: Float64Array; readonly dr: Float64Array; readonly dz: Float64Array;
  readonly nr: number; readonly nz: number; readonly n: number;
  readonly volume: Float64Array;     // (nr * nz)
  readonly ringArea: Float64Array;   // per radial index

  constructor(rFaces: Float64Array, zFaces: Float64Array, periodicZ = false) {
    this.rFaces = rFaces; this.zFaces = zFaces; this.periodicZ = periodicZ;
    this.nr = rFaces.length - 1; this.nz = zFaces.length - 1; this.n = this.nr * this.nz;
    this.rc = new Float64Array(this.nr); this.dr = new Float64Array(this.nr); this.ringArea = new Float64Array(this.nr);
    for (let i = 0; i < this.nr; i++) {
      this.rc[i] = 0.5 * (rFaces[i + 1] + rFaces[i]); this.dr[i] = rFaces[i + 1] - rFaces[i];
      this.ringArea[i] = Math.PI * (rFaces[i + 1] ** 2 - rFaces[i] ** 2);
    }
    this.zc = new Float64Array(this.nz); this.dz = new Float64Array(this.nz);
    for (let j = 0; j < this.nz; j++) { this.zc[j] = 0.5 * (zFaces[j + 1] + zFaces[j]); this.dz[j] = zFaces[j + 1] - zFaces[j]; }
    this.volume = new Float64Array(this.n);
    for (let i = 0; i < this.nr; i++) for (let j = 0; j < this.nz; j++) this.volume[i * this.nz + j] = this.ringArea[i] * this.dz[j];
  }

  /** One unknown per cell, for GridSolver / FrontalLU. */
  cellLayout(): { cellI: Int32Array; cellJ: Int32Array } {
    const cellI = new Int32Array(this.n), cellJ = new Int32Array(this.n);
    for (let c = 0; c < this.n; c++) { cellI[c] = Math.floor(c / this.nz); cellJ[c] = c % this.nz; }
    return { cellI, cellJ };
  }
}

export interface Conductor {
  name: string;
  sdf: (r: number, z: number) => number;   // signed distance, < 0 inside
  potential: number;
  emits: boolean;
  onsetField: number;                      // V/m, Infinity if it never emits
}

export const rodSdf = (radius: number) => (r: number, _z: number) => r - radius;

/** Thin disc on the axis with a fully rounded edge (curvature radius t/2). */
export function discSdf(z0: number, radius: number, thickness: number) {
  const a = thickness / 2, rEnd = radius - a;
  return (r: number, z: number) => Math.hypot(r - Math.min(Math.max(r, 0), rEnd), z - z0) - a;
}

/** Peek's law for a cylindrical conductor, V/m. */
export function peekOnsetField(curvatureRadius: number, relAirDensity = 1): number {
  // `relAirDensity` is StoneLab's (1 at 20 C, 1 atm); Peek's delta is 1 at 25 C (stonelab.ehd.peek_delta)
  const d = relAirDensity * 298.15 / 293.15;
  return 3.1e6 * d * (1 + 0.0308 / Math.sqrt(d * curvatureRadius));
}

/** Every finite-volume link, flattened (see ehd._Links). */
export interface Links {
  p: Int32Array; q: Int32Array; area: Float64Array; dist: Float64Array; axis: Uint8Array;
  cp: Int32Array; carea: Float64Array; cdist: Float64Array; cdir: Int8Array; caxis: Uint8Array; ccond: Int32Array;
  cp2: Int32Array; ch2: Float64Array;
  wp: Int32Array; warea: Float64Array; wdist: Float64Array;
}

function buildLinks(g: AxiGrid, conductors: Conductor[]): { links: Links; solid: Uint8Array; owner: Int32Array } {
  const { nr, nz } = g;
  const sd = new Float64Array(g.n).fill(Infinity), owner = new Int32Array(g.n).fill(-1);
  conductors.forEach((c, k) => {
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
      const v = c.sdf(g.rc[i], g.zc[j]), idx = i * nz + j;
      if (v < sd[idx]) { sd[idx] = v; owner[idx] = k; }
    }
  });
  const solid = new Uint8Array(g.n);
  for (let c = 0; c < g.n; c++) solid[c] = sd[c] < 0 ? 1 : 0;
  const P: number[] = [], Q: number[] = [], A: number[] = [], D: number[] = [], AX: number[] = [];
  const CP: number[] = [], CA: number[] = [], CD: number[] = [], CDIR: number[] = [], CAX: number[] = [], CC: number[] = [], CP2: number[] = [], CH2: number[] = [];
  // one add() call: interior links first, then gas p -> solid q cuts, then gas q -> solid p cuts (numpy's order)
  const add = (ip: number[], jp: number[], iq: number[], jq: number[], area: number[], dist: number[], axis: number) => {
    const m = ip.length;
    for (let t = 0; t < m; t++) {
      const a = ip[t] * nz + jp[t], b = iq[t] * nz + jq[t];
      if (!solid[a] && !solid[b]) { P.push(a); Q.push(b); A.push(area[t]); D.push(dist[t]); AX.push(axis); }
    }
    for (const direction of [1, -1]) {
      for (let t = 0; t < m; t++) {
        const ia = direction > 0 ? ip[t] : iq[t], ja = direction > 0 ? jp[t] : jq[t];
        const ib = direction > 0 ? iq[t] : ip[t], jb = direction > 0 ? jq[t] : jp[t];
        const ca = ia * nz + ja, cb = ib * nz + jb;
        if (solid[ca] || !solid[cb]) continue;
        const sa = sd[ca], sb = sd[cb];
        const theta = Math.min(Math.max(sa / (sa - sb), 0.05), 1.0);
        CP.push(ca); CA.push(area[t]); CD.push(theta * dist[t]); CDIR.push(direction); CAX.push(axis); CC.push(owner[cb]);
        const i2 = ia - (axis === 0 ? direction : 0), j2 = ja - (axis === 1 ? direction : 0);
        let ok = i2 >= 0 && i2 < nr && j2 >= 0 && j2 < nz;
        const i2c = Math.min(Math.max(i2, 0), nr - 1), j2c = Math.min(Math.max(j2, 0), nz - 1);
        ok = ok && !solid[i2c * nz + j2c];
        const posA = axis === 0 ? g.rc[ia] : g.zc[ja], pos2 = axis === 0 ? g.rc[i2c] : g.zc[j2c];
        CP2.push(ok ? i2c * nz + j2c : -1);
        CH2.push(Math.abs(posA - pos2));
      }
    }
  };
  // radial links (i, j) -- (i+1, j) through face r_faces[i+1]
  {
    const ip: number[] = [], jp: number[] = [], iq: number[] = [], jq: number[] = [], ar: number[] = [], di: number[] = [];
    for (let i = 0; i < nr - 1; i++) for (let j = 0; j < nz; j++) {
      ip.push(i); jp.push(j); iq.push(i + 1); jq.push(j);
      ar.push(2 * Math.PI * g.rFaces[i + 1] * g.dz[j]); di.push(g.rc[i + 1] - g.rc[i]);
    }
    add(ip, jp, iq, jq, ar, di, 0);
  }
  // axial links (i, j) -- (i, j+1)
  {
    const ip: number[] = [], jp: number[] = [], iq: number[] = [], jq: number[] = [], ar: number[] = [], di: number[] = [];
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz - 1; j++) {
      ip.push(i); jp.push(j); iq.push(i); jq.push(j + 1);
      ar.push(g.ringArea[i]); di.push(g.zc[j + 1] - g.zc[j]);
    }
    add(ip, jp, iq, jq, ar, di, 1);
  }
  if (g.periodicZ) {
    const ip: number[] = [], jp: number[] = [], iq: number[] = [], jq: number[] = [], ar: number[] = [], di: number[] = [];
    for (let i = 0; i < nr; i++) {
      ip.push(i); jp.push(nz - 1); iq.push(i); jq.push(0);
      ar.push(g.ringArea[i]); di.push(0.5 * (g.dz[nz - 1] + g.dz[0]));
    }
    add(ip, jp, iq, jq, ar, di, 1);
  }
  const WP: number[] = [], WA: number[] = [], WD: number[] = [];
  for (let j = 0; j < nz; j++) {
    const c = (nr - 1) * nz + j;
    if (solid[c]) continue;
    WP.push(c); WA.push(2 * Math.PI * g.rFaces[nr] * g.dz[j]); WD.push(g.rFaces[nr] - g.rc[nr - 1]);
  }
  const links: Links = {
    p: Int32Array.from(P), q: Int32Array.from(Q), area: Float64Array.from(A), dist: Float64Array.from(D), axis: Uint8Array.from(AX),
    cp: Int32Array.from(CP), carea: Float64Array.from(CA), cdist: Float64Array.from(CD), cdir: Int8Array.from(CDIR),
    caxis: Uint8Array.from(CAX), ccond: Int32Array.from(CC), cp2: Int32Array.from(CP2), ch2: Float64Array.from(CH2),
    wp: Int32Array.from(WP), warea: Float64Array.from(WA), wdist: Float64Array.from(WD),
  };
  return { links, solid, owner };
}

/** Poisson operator + boundary data for a fixed grid and conductor set; the
 * matrix is factored once, solve(rho) is one back-substitution. Every link
 * field is affine in phi (E = G phi + e0): the G maps are kept as per-link
 * coefficients so the corona Newton Jacobian can be exact. */
export class AxiElectrostatics {
  readonly g: AxiGrid; readonly conductors: Conductor[];
  readonly links: Links; readonly solid: Uint8Array; readonly owner: Int32Array;
  readonly A: CSC;
  private lu: FrontalLU;
  // geometry per link (ehd._geom)
  readonly rp: Float64Array; readonly rq: Float64Array; readonly dzInt: Float64Array; readonly rf: Float64Array;
  readonly rcp: Float64Array; readonly dzCut: Float64Array; readonly rb: Float64Array; readonly rcp2: Float64Array;
  readonly rw: Float64Array; readonly dzWall: Float64Array;
  // field maps: E_int = cInt (phi_p - phi_q); E_cut = g1 phi_cp + g2 phi_cp2c + eCut0; E_wall = cw phi_wp + eWall0
  readonly cInt: Float64Array; readonly g1: Float64Array; readonly g2: Float64Array; readonly cp2c: Int32Array; readonly cw: Float64Array;
  readonly ac: Float64Array; readonly aw: Float64Array;
  condV: Float64Array; bc: Float64Array; solidV: Float64Array; eCut0: Float64Array; eWall0: Float64Array; wallPotential: number;
  potentialScale = 1;
  private base: { V: Float64Array; bc: Float64Array; sV: Float64Array; ec: Float64Array; ew: Float64Array; wp: number };
  private k0: Float64Array; private cutScale: Float64Array;

  constructor(g: AxiGrid, conductors: Conductor[], wallPotential = 0) {
    this.g = g; this.conductors = conductors;
    const { links: L, solid, owner } = buildLinks(g, conductors);
    this.links = L; this.solid = solid; this.owner = owner;
    const nz = g.nz, nr = g.nr, n = g.n;
    this.condV = Float64Array.from(conductors.map(c => c.potential));
    const m = L.p.length, mc = L.cp.length, mw = L.wp.length;
    const rOf = (idx: number) => g.rc[Math.floor(idx / nz)], dzOf = (idx: number) => g.dz[idx % nz];
    this.rp = new Float64Array(m); this.rq = new Float64Array(m); this.dzInt = new Float64Array(m); this.rf = new Float64Array(m);
    for (let t = 0; t < m; t++) {
      this.rp[t] = rOf(L.p[t]); this.rq[t] = rOf(L.q[t]); this.dzInt[t] = dzOf(L.p[t]);
      this.rf[t] = L.axis[t] === 0 ? g.rFaces[Math.min(Math.floor(L.p[t] / nz) + 1, nr)] : 0;
    }
    this.rcp = new Float64Array(mc); this.dzCut = new Float64Array(mc); this.rb = new Float64Array(mc); this.rcp2 = new Float64Array(mc);
    for (let t = 0; t < mc; t++) {
      this.rcp[t] = rOf(L.cp[t]); this.dzCut[t] = dzOf(L.cp[t]);
      this.rb[t] = Math.max(this.rcp[t] + L.cdir[t] * L.cdist[t], 1e-300);
      this.rcp2[t] = L.cp2[t] >= 0 ? rOf(Math.max(L.cp2[t], 0)) : this.rcp[t];
    }
    this.rw = new Float64Array(mw); this.dzWall = new Float64Array(mw);
    for (let t = 0; t < mw; t++) { this.rw[t] = rOf(L.wp[t]); this.dzWall[t] = dzOf(L.wp[t]); }
    // conductances: log-mean radial, planar axial
    const a = new Float64Array(m);
    for (let t = 0; t < m; t++) a[t] = L.axis[t] === 0
      ? EPS0 * 2 * Math.PI * this.dzInt[t] / Math.log(this.rq[t] / Math.max(this.rp[t], 1e-300))
      : EPS0 * L.area[t] / L.dist[t];
    this.ac = new Float64Array(mc);
    for (let t = 0; t < mc; t++) this.ac[t] = L.caxis[t] === 0
      ? EPS0 * 2 * Math.PI * this.dzCut[t] / Math.abs(Math.log(this.rcp[t] / this.rb[t]))
      : EPS0 * L.carea[t] / L.cdist[t];
    const R = g.rFaces[nr];
    this.aw = new Float64Array(mw);
    for (let t = 0; t < mw; t++) this.aw[t] = EPS0 * 2 * Math.PI * this.dzWall[t] / Math.log(R / this.rw[t]);
    const diag = new Float64Array(n);
    for (let t = 0; t < m; t++) { diag[L.p[t]] += a[t]; diag[L.q[t]] += a[t]; }
    for (let t = 0; t < mc; t++) diag[L.cp[t]] += this.ac[t];
    for (let t = 0; t < mw; t++) diag[L.wp[t]] += this.aw[t];
    for (let c = 0; c < n; c++) if (solid[c]) diag[c] = 1;
    const B = new SparseBuilder(n, n + 2 * m);
    for (let c = 0; c < n; c++) B.add(c, c, diag[c]);
    for (let t = 0; t < m; t++) { B.add(L.p[t], L.q[t], -a[t]); B.add(L.q[t], L.p[t], -a[t]); }
    this.A = B.toCSC();
    const lay = g.cellLayout();
    this.lu = new FrontalLU(this.A, lay.cellI, lay.cellJ, nr, nz, g.periodicZ).factor(this.A);
    this.bc = new Float64Array(n);
    for (let t = 0; t < mc; t++) this.bc[L.cp[t]] += this.ac[t] * this.condV[L.ccond[t]];
    for (let t = 0; t < mw; t++) this.bc[L.wp[t]] += this.aw[t] * wallPotential;
    this.solidV = new Float64Array(n);
    for (let c = 0; c < n; c++) this.solidV[c] = owner[c] >= 0 ? this.condV[owner[c]] : 0;
    this.wallPotential = wallPotential;
    // ---- field maps (ehd._build_field_maps)
    this.cInt = new Float64Array(m);
    for (let t = 0; t < m; t++) this.cInt[t] = L.axis[t] === 0
      ? 1 / (Math.max(this.rf[t], 1e-300) * Math.log(this.rq[t] / Math.max(this.rp[t], 1e-300)))
      : 1 / L.dist[t];
    this.g1 = new Float64Array(mc); this.g2 = new Float64Array(mc); this.cp2c = new Int32Array(mc);
    this.k0 = new Float64Array(mc); this.cutScale = new Float64Array(mc);
    for (let t = 0; t < mc; t++) {
      const radial = L.caxis[t] === 0;
      const x1 = radial ? Math.abs(Math.log(this.rcp[t] / this.rb[t])) : L.cdist[t];
      let x2 = radial ? Math.abs(Math.log(this.rcp2[t] / this.rb[t])) : L.cdist[t] + L.ch2[t];
      const has2 = L.cp2[t] >= 0 && x2 > x1 * (1 + 1e-9);
      if (!has2) x2 = 2 * x1;
      const k0 = has2 ? -1 / x1 - 1 / x2 : -1 / x1;
      const k1 = has2 ? x2 / (x1 * (x2 - x1)) : 1 / x1;
      const k2 = has2 ? -x1 / (x2 * (x2 - x1)) : 0;
      const sc = radial ? 1 / this.rb[t] : 1;
      this.g1[t] = -sc * k1; this.g2[t] = -sc * k2; this.cp2c[t] = Math.max(L.cp2[t], 0);
      this.k0[t] = k0; this.cutScale[t] = sc;
    }
    this.eCut0 = new Float64Array(mc);
    for (let t = 0; t < mc; t++) this.eCut0[t] = -this.cutScale[t] * this.k0[t] * this.condV[L.ccond[t]];
    this.cw = new Float64Array(mw);
    for (let t = 0; t < mw; t++) this.cw[t] = 1 / (R * Math.log(R / this.rw[t]));
    this.eWall0 = new Float64Array(mw);
    for (let t = 0; t < mw; t++) this.eWall0[t] = -this.cw[t] * wallPotential;
    this.base = { V: this.condV.slice(), bc: this.bc.slice(), sV: this.solidV.slice(), ec: this.eCut0.slice(), ew: this.eWall0.slice(), wp: wallPotential };
  }

  /** Scale every electrode (and wall) potential by f -- voltage continuation. */
  setPotentialScale(f: number): void {
    const b = this.base;
    this.condV = b.V.map(v => f * v); this.bc = b.bc.map(v => f * v); this.solidV = b.sV.map(v => f * v);
    this.eCut0 = b.ec.map(v => f * v); this.eWall0 = b.ew.map(v => f * v); this.wallPotential = f * b.wp;
    this.potentialScale = f;
  }

  /** phi for a cell space-charge density rho (C/m^3; solid cells ignored). */
  solve(rho?: Float64Array): Float64Array {
    const b = this.bc.slice(), vol = this.g.volume;
    if (rho) for (let c = 0; c < b.length; c++) b[c] += rho[c] * vol[c];
    for (let c = 0; c < b.length; c++) if (this.solid[c]) b[c] = this.solidV[c];
    return this.lu.solve(b);
  }

  /** Normal field on every link: interior and wall signed along +r/+z, cut links positive into the gas. */
  linkFields(phi: Float64Array): { Eint: Float64Array; Ecut: Float64Array; Ewall: Float64Array } {
    const L = this.links;
    const Eint = new Float64Array(L.p.length), Ecut = new Float64Array(L.cp.length), Ewall = new Float64Array(L.wp.length);
    for (let t = 0; t < Eint.length; t++) Eint[t] = this.cInt[t] * (phi[L.p[t]] - phi[L.q[t]]);
    for (let t = 0; t < Ecut.length; t++) Ecut[t] = this.g1[t] * phi[L.cp[t]] + this.g2[t] * phi[this.cp2c[t]] + this.eCut0[t];
    for (let t = 0; t < Ewall.length; t++) Ewall[t] = this.cw[t] * phi[L.wp[t]] + this.eWall0[t];
    return { Eint, Ecut, Ewall };
  }

  /** (E_r, E_z) at cell centres: average of the face-normal fields on each axis. */
  cellField(phi: Float64Array): { Er: Float64Array; Ez: Float64Array } {
    const L = this.links, n = this.g.n;
    const { Eint, Ecut, Ewall } = this.linkFields(phi);
    const s = [new Float64Array(n), new Float64Array(n)], c = [new Float64Array(n), new Float64Array(n)];
    for (const ax of [0, 1]) {
      const sa = s[ax], ca = c[ax];
      for (let t = 0; t < L.p.length; t++) if (L.axis[t] === ax) { sa[L.p[t]] += Eint[t]; ca[L.p[t]] += 1; }
      for (let t = 0; t < L.p.length; t++) if (L.axis[t] === ax) { sa[L.q[t]] += Eint[t]; ca[L.q[t]] += 1; }
      for (let t = 0; t < L.cp.length; t++) if (L.caxis[t] === ax) { sa[L.cp[t]] += -Ecut[t] * L.cdir[t]; ca[L.cp[t]] += 1; }
    }
    for (let t = 0; t < L.wp.length; t++) { s[0][L.wp[t]] += Ewall[t]; c[0][L.wp[t]] += 1; }
    const Er = new Float64Array(n), Ez = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      if (this.solid[k]) continue;
      Er[k] = s[0][k] / Math.max(c[0][k], 1); Ez[k] = s[1][k] / Math.max(c[1][k], 1);
    }
    return { Er, Ez };
  }
}

/** The exact references the tests use (ehd.coaxial_laplace / coaxial_kaptsov). */
export function coaxialLaplace(r: number, V: number, r0: number, R: number): number {
  return V * Math.log(R / r) / Math.log(R / r0);
}
