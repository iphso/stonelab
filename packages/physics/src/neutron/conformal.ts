// Conformal 3-D blanket geometry: every layer is an offset of one first-wall surface,
// so a stellarator (or any shaped torus) gets the same radial build as the tokamak:
//   plasma | fw | vv_in | channel | be | vv_out | blanket | tank | shield | coil
// with region ids as geometry.ts REGIONS (10 = void inside the build's bounding
// cylinder: a neutron crossing the central hole re-enters on the far side).
//
// The first wall is a stellarator-symmetric Fourier surface (VMEC / ConStellaration
// convention, cylindrical angle phi):
//   R(theta, phi) = sum_{m,n} rc[m][n + N] cos(m theta - n nfp phi)
//   Z(theta, phi) = sum_{m,n} zs[m][n + N] sin(m theta - n nfp phi)
// An axisymmetric surface is the N = 0 case.
//
// Region lookup is a signed distance to that surface, sampled on an (R, Z, phi) grid
// over one half field period and read back trilinearly; the other half-periods follow
// from the symmetries (phi -> phi + 2 pi / nfp; (phi, Z) -> (-phi, -Z)). The grid is
// built on the GPU (sdfKernel): a coarse search over surface samples in a toroidal
// window, then Gauss-Newton on (theta, phi) for the closest point; the sign comes
// from the outward normal there. Layer thicknesses are therefore true normal offsets
// in 3-D, not offsets within a phi = const cut.

import { createStorageBuffer, defineKernel, readBuffers, uniformStruct } from "webgpu-compute-kit";
import { boschHaleDT } from "./reference.js";

export interface FourierSurface {
  /** rc[m][n + N], zs[m][n + N]; m = 0..M-1, n = -N..N. */
  rc: number[][];
  zs: number[][];
  nfp: number;
  /** Magnetic axis R(phi), Z(phi) as rc[n + N] cos(-n nfp phi), zs[n + N] sin(-n nfp phi);
   * default: the boundary's m = 0 terms. */
  axis?: { rc: number[]; zs: number[] };
}

/** Layer thicknesses of the conformal build, cm (the tokamak's VV stack, then the
 * blanket, tank wall, shield and coil, each a uniform offset). */
export interface ConformalLayers {
  fw_cm: number; vv_in_cm: number; channel_cm: number; be_cm: number; vv_out_cm: number;
  blanket_cm: number; tank_cm: number; shield_cm: number; coil_cm: number;
}

/** The example build's layers (geometry.ts EXAMPLE_BLANKET), each a uniform offset. Illustrative. */
export const CONFORMAL_DEFAULTS: ConformalLayers = {
  fw_cm: 1, vv_in_cm: 1.5, channel_cm: 2, be_cm: 1, vv_out_cm: 3,
  blanket_cm: 80, tank_cm: 3, shield_cm: 40, coil_cm: 60,
};

export interface ConformalOptions {
  /** Major radius the surface is scaled to, m (scales rc[0][N] to this). */
  majorRadiusM?: number;
  /** Grid pitch in R and Z, cm, and the toroidal pitch at the outer edge of the build, cm. */
  gridCm?: number;
  phiCm?: number;
}

const TAU = 2 * Math.PI;
/** Shells whose outer offset is within this use Steiner's formula for their volume. */
const STEINER_MAX_CM = 20;

/** R, Z and their theta / phi derivatives at one point (cm). */
export function evalSurface(s: FourierSurface, th: number, ph: number) {
  const M = s.rc.length, N = (s.rc[0]!.length - 1) / 2;
  let R = 0, Z = 0, Rt = 0, Zt = 0, Rp = 0, Zp = 0;
  for (let m = 0; m < M; m++) for (let n = -N; n <= N; n++) {
    const a = s.rc[m]![n + N]!, b = s.zs[m]![n + N]!;
    if (a === 0 && b === 0) continue;
    const arg = m * th - n * s.nfp * ph, c = Math.cos(arg), sn = Math.sin(arg);
    R += a * c; Z += b * sn;
    Rt -= m * a * sn; Zt += m * b * c;
    Rp += n * s.nfp * a * sn; Zp -= n * s.nfp * b * c;
  }
  return { R, Z, Rt, Zt, Rp, Zp };
}

/** The surface scaled so its mean major radius (rc[0][N]) is `R0m` metres, in cm. */
export function scaleSurface(s: FourierSurface, R0m: number): FourierSurface {
  const N = (s.rc[0]!.length - 1) / 2, k = (R0m * 100) / s.rc[0]![N]!;
  return {
    nfp: s.nfp, rc: s.rc.map((r) => r.map((v) => v * k)), zs: s.zs.map((r) => r.map((v) => v * k)),
    axis: s.axis ? { rc: s.axis.rc.map((v) => v * k), zs: s.axis.zs.map((v) => v * k) } : undefined,
  };
}

/** An axisymmetric Miller D as a Fourier surface (cm), sampled at 96 points: lets the
 * conformal path be checked against the tokamak geometry and OpenMC. */
export function millerSurface(R0: number, a: number, kappa: number, delta: number, M = 12): FourierSurface {
  const n = 256, sd = Math.asin(delta), rc: number[][] = [], zs: number[][] = [];
  for (let m = 0; m < M; m++) {
    let cr = 0, cz = 0;
    for (let i = 0; i < n; i++) {
      const t = (TAU * i) / n;
      cr += (R0 + a * Math.cos(t + sd * Math.sin(t))) * Math.cos(m * t);
      cz += kappa * a * Math.sin(t) * Math.sin(m * t);
    }
    rc.push([(m === 0 ? 1 : 2) * cr / n]);
    zs.push([m === 0 ? 0 : (2 * cz) / n]);
  }
  // Miller interior surfaces are the boundary scaled about (R0, 0)
  return { rc, zs, nfp: 1, axis: { rc: [R0], zs: [0] } };
}

export class ConformalGeometry {
  readonly layers: ConformalLayers;
  /** Cumulative outer offsets, cm: fw, vv_in, channel, be, vv_out, blanket, tank, shield, coil. */
  readonly edges: number[];
  readonly surface: FourierSurface;
  readonly nfp: number;
  /** Half field period, rad: the grid's phi extent. */
  readonly halfPeriod: number;
  // grid
  readonly h: number;
  readonly r0: number;
  readonly z0: number;
  readonly nr: number;
  readonly nz: number;
  readonly nphi: number;
  readonly dphi: number;
  /** Bounding cylinder of the whole build (a neutron outside it has left for good). */
  readonly rMax: number;
  readonly zMax: number;
  sdf: Float32Array = new Float32Array(0);
  /** Outward-normal orientation of (X_theta x X_phi): +1 or -1. */
  readonly orient: number;
  /** Surface extents, cm. */
  readonly surfRmin: number;
  readonly surfRmax: number;
  readonly surfZmax: number;

  private constructor(surface: FourierSurface, layers: Partial<ConformalLayers>, opts: ConformalOptions) {
    this.surface = opts.majorRadiusM ? scaleSurface(surface, opts.majorRadiusM) : surface;
    this.layers = { ...CONFORMAL_DEFAULTS, ...layers };
    const L = this.layers;
    const th = [L.fw_cm, L.vv_in_cm, L.channel_cm, L.be_cm, L.vv_out_cm, L.blanket_cm, L.tank_cm, L.shield_cm, L.coil_cm];
    this.edges = [];
    let acc = 0;
    for (const t of th) { acc += t; this.edges.push(acc); }
    this.nfp = this.surface.nfp;
    this.halfPeriod = Math.PI / this.nfp;
    let rmin = Infinity, rmax = -Infinity, zmax = 0;
    for (let i = 0; i < 128; i++) for (let j = 0; j <= 32; j++) {
      const p = evalSurface(this.surface, (TAU * i) / 128, (this.halfPeriod * j) / 32);
      rmin = Math.min(rmin, p.R); rmax = Math.max(rmax, p.R); zmax = Math.max(zmax, Math.abs(p.Z));
    }
    this.surfRmin = rmin; this.surfRmax = rmax; this.surfZmax = zmax;
    const D = acc;
    this.h = opts.gridCm ?? 3;
    this.r0 = Math.max(0, rmin - D - 2 * this.h);
    this.z0 = -(zmax + D + 2 * this.h);
    this.nr = Math.ceil((rmax + D + 2 * this.h - this.r0) / this.h) + 1;
    this.nz = Math.ceil((-2 * this.z0) / this.h) + 1;
    this.rMax = this.r0 + (this.nr - 1) * this.h;
    this.zMax = -this.z0;
    const phiCm = opts.phiCm ?? 8;
    this.nphi = this.surface.rc[0]!.length === 1 ? 1 : Math.max(2, Math.ceil((this.halfPeriod * this.rMax) / phiCm) + 1);
    this.dphi = this.nphi > 1 ? this.halfPeriod / (this.nphi - 1) : 0;
    // outward orientation: at theta = phi = 0 (outboard midplane) X_theta x X_phi has
    // x component -Zt R; flip it so the normal points to +R there
    const p = evalSurface(this.surface, 0, 0);
    this.orient = -p.Zt * p.R > 0 ? 1 : -1;
  }

  static async build(device: GPUDevice, surface: FourierSurface, layers: Partial<ConformalLayers> = {}, opts: ConformalOptions = {}): Promise<ConformalGeometry> {
    const g = new ConformalGeometry(surface, layers, opts);
    g.sdf = await computeSdf(device, g);
    return g;
  }

  /** Signed distance (cm, negative in the plasma) at a Cartesian point, from the grid. */
  distance(x: number, y: number, z: number): number {
    const R = Math.hypot(x, y);
    let ph = Math.atan2(y, x);
    const per = TAU / this.nfp;
    ph -= Math.floor(ph / per) * per;
    let Z = z;
    if (ph > this.halfPeriod) { ph = per - ph; Z = -Z; }
    return this.sample(R, Z, ph);
  }

  /** Trilinear read of the grid at (R, Z, phi in [0, half period]). */
  sample(R: number, Z: number, ph: number): number {
    const fx = (R - this.r0) / this.h, fz = (Z - this.z0) / this.h;
    const i = Math.min(Math.max(Math.floor(fx), 0), this.nr - 2), j = Math.min(Math.max(Math.floor(fz), 0), this.nz - 2);
    const tx = fx - i, tz = fz - j;
    const plane = (k: number) => {
      const o = k * this.nr * this.nz, n = this.nr, s = this.sdf;
      const a = s[o + j * n + i]! + (s[o + j * n + i + 1]! - s[o + j * n + i]!) * tx;
      const b = s[o + (j + 1) * n + i]! + (s[o + (j + 1) * n + i + 1]! - s[o + (j + 1) * n + i]!) * tx;
      return a + (b - a) * tz;
    };
    if (this.nphi === 1) return plane(0);
    const fp = ph / this.dphi, k = Math.min(Math.max(Math.floor(fp), 0), this.nphi - 2), tp = fp - k;
    return plane(k) + (plane(k + 1) - plane(k)) * tp;
  }

  /** Region id (REGIONS order) at a Cartesian point; -1 once outside the bounding cylinder. */
  region(x: number, y: number, z: number): number {
    const R = Math.hypot(x, y);
    if (R >= this.rMax || Math.abs(z) >= this.zMax) return -1;
    if (R < this.r0) return 10;
    const d = this.distance(x, y, z);
    if (d < 0) return 0;
    const e = this.edges;
    for (let k = 0; k < e.length; k++) if (d < e[k]!) return 1 + k;
    return 10;
  }

  /** Region volumes, m^3 (REGIONS names), from the grid with a linear-ramp Heaviside of
   * width h across each offset: exact for a locally planar distance field, so a 1 cm
   * layer on a 3 cm grid comes out right to second order in h / (radius of curvature). */
  volumes(): Record<string, number> {
    const out = this.gridVolumes();
    // thin shells: Steiner. An offset at distance t has area A(t) = A0 + 2 t int H dA +
    // t^2 int K dA, and int K dA = 0 on a torus (Gauss-Bonnet), so a shell [a, b] holds
    // A0 (b - a) + (b^2 - a^2) int H dA exactly while t stays below the smallest concave
    // radius of curvature. The grid's ramp is off by ~1% on a 1 cm layer; this is not.
    const { area, meanCurv } = this.wallIntegrals();
    const names = ["fw", "vv_in", "channel", "be", "vv_out"];
    let a = 0;
    names.forEach((n, i) => {
      const b = this.edges[i]!;
      if (b <= STEINER_MAX_CM) out[n] = (area * (b - a) + (b * b - a * a) * meanCurv) * 1e-6;
      a = b;
    });
    return out;
  }

  private integrals: { area: number; meanCurv: number } | null = null;
  /** First-wall area (cm^2) and integral of its mean curvature (cm), whole torus. */
  wallIntegrals(nt = 256, np = 128): { area: number; meanCurv: number } {
    if (this.integrals) return this.integrals;
    const s = this.surface, dt = TAU / nt, dp = this.halfPeriod / np, e = 1e-4;
    const X = (th: number, ph: number) => { const q = evalSurface(s, th, ph); return [q.R * Math.cos(ph), q.R * Math.sin(ph), q.Z]; };
    const sub = (u: number[], v: number[]) => u.map((x, i) => x - v[i]!);
    const dot = (u: number[], v: number[]) => u[0]! * v[0]! + u[1]! * v[1]! + u[2]! * v[2]!;
    const cross = (u: number[], v: number[]) => [u[1]! * v[2]! - u[2]! * v[1]!, u[2]! * v[0]! - u[0]! * v[2]!, u[0]! * v[1]! - u[1]! * v[0]!];
    let A = 0, Hi = 0;
    for (let i = 0; i < nt; i++) for (let j = 0; j < np; j++) {
      const th = (i + 0.5) * dt, ph = (j + 0.5) * dp;
      const x0 = X(th, ph), xtp = X(th + e, ph), xtm = X(th - e, ph), xpp = X(th, ph + e), xpm = X(th, ph - e);
      const Xt = sub(xtp, xtm).map((v) => v / (2 * e)), Xp = sub(xpp, xpm).map((v) => v / (2 * e));
      const Xtt = xtp.map((v, k) => (v - 2 * x0[k]! + xtm[k]!) / (e * e)), Xpp = xpp.map((v, k) => (v - 2 * x0[k]! + xpm[k]!) / (e * e));
      const Xtp = sub(sub(X(th + e, ph + e), X(th + e, ph - e)), sub(X(th - e, ph + e), X(th - e, ph - e))).map((v) => v / (4 * e * e));
      const nr = cross(Xt, Xp).map((v) => v * this.orient), J = Math.hypot(nr[0]!, nr[1]!, nr[2]!), n = nr.map((v) => v / J);
      const E = dot(Xt, Xt), F = dot(Xt, Xp), G = dot(Xp, Xp);
      // second fundamental form with the outward normal; H > 0 where the offset grows
      const L = -dot(Xtt, n), M = -dot(Xtp, n), N = -dot(Xpp, n);
      const H = (E * N - 2 * F * M + G * L) / (2 * (E * G - F * F));
      A += J * dt * dp; Hi += H * J * dt * dp;
    }
    this.integrals = { area: A * 2 * this.nfp, meanCurv: Hi * 2 * this.nfp };
    return this.integrals;
  }

  /** Region volumes from the grid alone (see volumes()). */
  gridVolumes(): Record<string, number> {
    const names = ["plasma", "fw", "vv_in", "channel", "be", "vv_out", "blanket", "tank", "shield", "coil"];
    const cuts = [0, ...this.edges.slice(0, 9)];
    const acc = new Float64Array(names.length);
    this.forCells((d, dV) => {
      // H_c = share of the cell beyond cut c; plasma = 1 - H_0, shell c = H_{c-1} - H_c
      let prev = 1;
      for (let c = 0; c < cuts.length; c++) {
        const Hc = this.ramp(d, cuts[c]!);
        acc[c] += (prev - Hc) * dV;
        prev = Hc;
      }
    });
    const out: Record<string, number> = {};
    names.forEach((n, c) => { out[n] = acc[c]! * 1e-6; });
    return out;
  }

  /** 1 beyond the offset `c`, 0 inside it, a linear ramp of width h across it. */
  private ramp(d: number, c: number): number { return Math.min(1, Math.max(0, (d - c) / this.h + 0.5)); }

  /** Calls f(distance, cell volume cm^3) for every grid node, the half period's
   * weights carried over the whole torus. */
  private forCells(f: (d: number, dV: number) => void): void {
    const nk = this.nphi;
    for (let k = 0; k < nk; k++) {
      const wk = nk === 1 ? TAU : (k === 0 || k === nk - 1 ? 0.5 : 1) * this.dphi * 2 * this.nfp;
      for (let j = 0; j < this.nz; j++) for (let i = 0; i < this.nr; i++) {
        const R = this.r0 + i * this.h;
        if (R > 0) f(this.sdf[k * this.nr * this.nz + j * this.nr + i]!, wk * R * this.h * this.h);
      }
    }
  }

  /** Volume of the coil layer's plasma-facing `faceCm`, m^3 (the TF fluence tally). */
  coilFaceVolume(faceCm: number): number {
    const a = this.edges[7]!, b = a + faceCm;
    let v = 0;
    this.forCells((d, dV) => { v += (this.ramp(d, a) - this.ramp(d, b)) * dV; });
    return v * 1e-6;
  }

  /** First-wall surface area, m^2. */
  wallArea(): number { return this.wallIntegrals().area * 1e-4; }

}

export interface ConformalSource { x: Float32Array; y: Float32Array; z: Float32Array; cdf: Float32Array }

/** DT source points over one half field period, weighted by n^2 <sigma v> times the
 * volume element, with the profiles of reference.ts plasmaRings (T = 27 (1 - rho^2)^1.5
 * keV, n ~ (1 - rho^2)^0.5). Interior flux surfaces are the boundary scaled toward the
 * magnetic axis (FourierSurface.axis): X(rho) = X_axis + rho s (X_boundary - X_axis), the
 * plasma edge pulled in by s = 1 - 3 cm / (mean minor radius), which for a Miller D is
 * exactly plasmaRings' a - 3 cm. The GPU picks a point, then a random field period and
 * stellarator flip. */
export function conformalSource(g: ConformalGeometry, nRho = 12, nTheta = 48, nPhi = 24): ConformalSource {
  const s = g.surface;
  const ax = s.axis ?? { rc: s.rc[0]!, zs: s.zs[0]! }, NA = (ax.rc.length - 1) / 2;
  const axis = (ph: number) => {
    let R = 0, Z = 0;
    for (let n = -NA; n <= NA; n++) { R += ax.rc[n + NA]! * Math.cos(-n * s.nfp * ph); Z += ax.zs[n + NA]! * Math.sin(-n * s.nfp * ph); }
    return [R, Z] as const;
  };
  let am = 0;
  for (let ip = 0; ip < 8; ip++) for (let it = 0; it < 32; it++) {
    const ph = (ip + 0.5) * g.halfPeriod / 8, b = evalSurface(s, (it + 0.5) * TAU / 32, ph), [Ra, Za] = axis(ph);
    am += Math.hypot(b.R - Ra, b.Z - Za) / 256;
  }
  const sc = 1 - 3 / am;
  const T0 = 27, aT = 1.5, an = 0.5;
  const n = nRho * nTheta * nPhi;
  const x = new Float32Array(n), y = new Float32Array(n), z = new Float32Array(n), w = new Float64Array(n);
  let k = 0;
  const dth = TAU / nTheta, dph = g.halfPeriod / nPhi;
  for (let ip = 0; ip < nPhi; ip++) {
    const ph = (ip + 0.5) * dph, [Ra, Za] = axis(ph);
    for (let it = 0; it < nTheta; it++) {
      const th = (it + 0.5) * dth, b = evalSurface(s, th, ph);
      const dR = b.R - Ra, dZ = b.Z - Za;
      for (let ir = 0; ir < nRho; ir++) {
        const r = (ir + 0.5) / nRho, rr = r * sc;
        const R = Ra + rr * dR, Z = Za + rr * dZ;
        const T = T0 * Math.pow(1 - r * r, aT), dens = Math.pow(1 - r * r, an);
        // volume element of (rho, theta, phi) -> (R, Z, phi): R * |d(R,Z)/d(rho,theta)|
        const Rt = rr * (b.Rt - 0), Zt = rr * (b.Zt - 0);
        const jac = Math.abs(dR * sc * Zt - dZ * sc * Rt) * R;
        x[k] = R * Math.cos(ph); y[k] = R * Math.sin(ph); z[k] = Z;
        w[k] = dens * dens * boschHaleDT(Math.max(T, 0.2)) * jac;
        k++;
      }
    }
  }
  const cdf = new Float32Array(n);
  let acc = 0;
  for (let i = 0; i < n; i++) acc += w[i]!;
  let c = 0;
  for (let i = 0; i < n; i++) { c += w[i]!; cdf[i] = c / acc; }
  cdf[n - 1] = 1;
  return { x, y, z, cdf };
}

// ---------------------------------------------------------------- GPU signed distance

const SDF_PARAMS = uniformStruct([
  ["nr", "u32"], ["nz", "u32"], ["nphi", "u32"], ["nfp", "u32"],
  ["M", "u32"], ["N", "u32"], ["nts", "u32"], ["nps", "u32"],
  ["r0", "f32"], ["z0", "f32"], ["h", "f32"], ["dphi", "f32"],
  ["ps0", "f32"], ["dps", "f32"], ["win", "f32"], ["orient", "f32"],
  ["offset", "u32"], ["count", "u32"], ["padA", "u32"], ["padB", "u32"],
] as never);

const SDF_KERNEL = {
  label: "neutron/conformal-sdf",
  workgroupSize: 64,
  bindings: {
    P: { uniform: SDF_PARAMS, structName: "SdfParams" },
    coef: { storage: "array<f32>" },
    samp: { storage: "array<vec4f>" },
    out: { storage: "array<f32>", access: "read_write" },
  },
  preamble: /* wgsl */ `
struct Surf { X: vec3f, Xt: vec3f, Xp: vec3f, Xtt: vec3f, Xtp: vec3f, Xpp: vec3f }
fn surf(th: f32, ph: f32) -> Surf {
  var R = 0.0; var Z = 0.0; var Rt = 0.0; var Zt = 0.0; var Rp = 0.0; var Zp = 0.0;
  var Rtt = 0.0; var Ztt = 0.0; var Rtp = 0.0; var Ztp = 0.0; var Rpp = 0.0; var Zpp = 0.0;
  let W = 2u * P.N + 1u;
  let fn_ = f32(P.nfp);
  for (var m = 0u; m < P.M; m++) {
    for (var q = 0u; q < W; q++) {
      let a = coef[m * W + q];
      let b = coef[P.M * W + m * W + q];
      let n = f32(i32(q) - i32(P.N));
      let arg = f32(m) * th - n * fn_ * ph;
      let c = cos(arg); let s = sin(arg);
      R += a * c; Z += b * s;
      Rt -= f32(m) * a * s; Zt += f32(m) * b * c;
      Rp += n * fn_ * a * s; Zp -= n * fn_ * b * c;
      let mm = f32(m); let nn = n * fn_;
      Rtt -= mm * mm * a * c; Ztt -= mm * mm * b * s;
      Rtp += mm * nn * a * c; Ztp += mm * nn * b * s;
      Rpp -= nn * nn * a * c; Zpp -= nn * nn * b * s;
    }
  }
  let cp = cos(ph); let sp = sin(ph);
  // Cartesian X = (R cos phi, R sin phi, Z) and its derivatives
  return Surf(
    vec3f(R * cp, R * sp, Z),
    vec3f(Rt * cp, Rt * sp, Zt),
    vec3f(Rp * cp - R * sp, Rp * sp + R * cp, Zp),
    vec3f(Rtt * cp, Rtt * sp, Ztt),
    vec3f(Rtp * cp - Rt * sp, Rtp * sp + Rt * cp, Ztp),
    vec3f((Rpp - R) * cp - 2.0 * Rp * sp, (Rpp - R) * sp + 2.0 * Rp * cp, Zpp));
}
`,
  body: /* wgsl */ `
if (index >= P.count) { return; }
let gi = P.offset + index;
let plane = P.nr * P.nz;
let k = gi / plane;
let rem = gi % plane;
let j = rem / P.nr;
let i = rem % P.nr;
let R = P.r0 + f32(i) * P.h;
let Z = P.z0 + f32(j) * P.h;
let ph = f32(k) * P.dphi;
let p = vec3f(R * cos(ph), R * sin(ph), Z);
// coarse: surface samples whose phi lies within the window around ph
let lo = i32(floor((ph - P.win - P.ps0) / P.dps));
let hi = i32(ceil((ph + P.win - P.ps0) / P.dps));
let a = u32(clamp(lo, 0, i32(P.nps) - 1));
let b = u32(clamp(hi, 0, i32(P.nps) - 1));
var best = 1e30;
var bt = 0.0; var bp = 0.0;
for (var sp = a; sp <= b; sp++) {
  for (var st = 0u; st < P.nts; st++) {
    let q = samp[sp * P.nts + st];
    let d = q.xyz - p;
    let d2 = dot(d, d);
    if (d2 < best) { best = d2; bt = f32(st) * 6.283185307 / f32(P.nts); bp = P.ps0 + f32(sp) * P.dps; }
  }
}
// Newton on (theta, phi) for the closest point (full Hessian: Gauss-Newton alone crawls
// when the distance is comparable to the surface's radius of curvature); Gauss-Newton
// where the Hessian is not positive definite
var th = bt; var pp = bp;
for (var it = 0u; it < 12u; it++) {
  let S = surf(th, pp);
  let r = S.X - p;
  var a11 = dot(S.Xt, S.Xt); var a12 = dot(S.Xt, S.Xp); var a22 = dot(S.Xp, S.Xp);
  let h11 = a11 + dot(r, S.Xtt); let h12 = a12 + dot(r, S.Xtp); let h22 = a22 + dot(r, S.Xpp);
  if (h11 > 0.0 && h11 * h22 - h12 * h12 > 0.0) { a11 = h11; a12 = h12; a22 = h22; }
  let g1 = dot(S.Xt, r); let g2 = dot(S.Xp, r);
  let det = a11 * a22 - a12 * a12;
  if (abs(det) < 1e-20) { break; }
  var dt = -(a22 * g1 - a12 * g2) / det;
  var dp = -(a11 * g2 - a12 * g1) / det;
  // trust region: never jump more than a sample spacing
  dt = clamp(dt, -0.1, 0.1);
  dp = clamp(dp, -P.dps, P.dps);
  th += dt; pp += dp;
}
var S = surf(th, pp);
var r = p - S.X;
// keep the coarse sample if Newton wandered off to a worse point
if (dot(r, r) > best) { S = surf(bt, bp); r = p - S.X; }
let dist = length(r);
let nrm = cross(S.Xt, S.Xp) * P.orient;
out[gi] = select(dist, -dist, dot(r, nrm) < 0.0);
`,
} as const;

async function computeSdf(device: GPUDevice, g: ConformalGeometry): Promise<Float32Array> {
  const s = g.surface, M = s.rc.length, W = s.rc[0]!.length, N = (W - 1) / 2;
  const coef = new Float32Array(2 * M * W);
  s.rc.forEach((r, m) => r.forEach((v, q) => { coef[m * W + q] = v; }));
  s.zs.forEach((r, m) => r.forEach((v, q) => { coef[M * W + m * W + q] = v; }));
  // toroidal window: the build's full depth seen from the innermost surface point
  const D = g.edges[g.edges.length - 1]!;
  const win = g.nphi === 1 ? 0 : Math.min(Math.PI, D / Math.max(g.surfRmin - D, 0.3 * g.surfRmin) + 0.05);
  const nts = 96;
  const dps = g.nphi === 1 ? 1 : Math.min(0.02, g.halfPeriod / 16);
  const ps0 = g.nphi === 1 ? 0 : -win;
  const nps = g.nphi === 1 ? 1 : Math.ceil((g.halfPeriod + 2 * win) / dps) + 1;
  const samp = new Float32Array(nps * nts * 4);
  for (let sp = 0; sp < nps; sp++) for (let st = 0; st < nts; st++) {
    const ph = ps0 + sp * dps, p = evalSurface(s, (TAU * st) / nts, ph), o = (sp * nts + st) * 4;
    samp[o] = p.R * Math.cos(ph); samp[o + 1] = p.R * Math.sin(ph); samp[o + 2] = p.Z;
  }
  const total = g.nr * g.nz * g.nphi;
  const kernel = defineKernel(device, SDF_KERNEL as never);
  const owned: GPUBuffer[] = [];
  const up = (a: Float32Array) => { const b = createStorageBuffer(device, a.byteLength, 0, "conformal"); device.queue.writeBuffer(b, 0, a as Float32Array<ArrayBuffer>); owned.push(b); return b; };
  const coefBuf = up(coef), sampBuf = up(samp);
  const outBuf = createStorageBuffer(device, total * 4, 0, "conformal/sdf");
  owned.push(outBuf);
  const base = { nr: g.nr, nz: g.nz, nphi: g.nphi, nfp: s.nfp, M, N, nts, nps, r0: g.r0, z0: g.z0, h: g.h, dphi: g.dphi, ps0, dps, win, orient: g.orient, offset: 0, count: 0, padA: 0, padB: 0 };
  const uni = kernel.createUniform("P" as never, base as never);
  owned.push(uni);
  const bound = kernel.bind({ P: uni, coef: coefBuf, samp: sampBuf, out: outBuf } as never, "conformal/sdf");
  try {
    const chunk = 1 << 20;
    for (let off = 0; off < total; off += chunk) {
      const n = Math.min(chunk, total - off);
      device.queue.writeBuffer(uni, 0, SDF_PARAMS.pack({ ...base, offset: off, count: n } as never));
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      bound.runLinear(pass, n);
      pass.end();
      device.queue.submit([enc.finish()]);
    }
    const [o] = await readBuffers(device, [{ buffer: outBuf, byteLength: total * 4 }]);
    return new Float32Array(o!);
  } finally {
    for (const b of owned) b.destroy();
  }
}
