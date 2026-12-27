import type { Body } from "../rigid/world";
import type { Vessel } from "../rigid/vessel";
import { rotate } from "../rigid/math";
import type { Swell } from "./swell.js";

/**
 * A hull floating on a water surface it does not change (one-way coupling): the water's pressure
 * integrated over the hull's skin (Vessel.skin) and drag, as forces on a rigid body (rigid/world.ts)
 * each step. The surface is anything that gives heights and the water's velocity: the open sea's swell
 * (Swell), or the simulated surface read back from the solver (a HeightGrid of the rendered surface).
 *
 *   - Pressure: hydrostatic below the local surface, p = rho g (eta(x, z) - y) (Froude-Krylov in the
 *     long-wave limit: the incident wave's pressure taken as the hydrostatic pressure under its own
 *     surface). Each skin triangle is clipped at the surface by its vertices' depths and its pressure
 *     (linear over it) integrated exactly.
 *   - Drag on the wetted skin, by each patch's velocity through the water along its normal: quadratic
 *     (form drag, Cd) for patches moving into the water, plus a linear term standing in for the
 *     energy the hull radiates as waves (`radiation`, m/s: the damping per unit area over rho). With
 *     radiation 3, a 42 m trawler's heave decays at a damping ratio of about 0.2.
 *   - Skin friction along the hull (tangential, Cf on the speed through the water).
 *   - Optionally a propeller's thrust along the ship, and a rudder that holds a heading (a PD torque
 *     about the vertical): a ship keeping head to sea.
 *
 * No added mass and no diffraction: the heave and pitch periods come out somewhat short of a real
 * ship's, and short waves push it harder than they would. Two-way coupling (bodies.ts) has neither
 * shortcut: there the solver's own pressure moves the hull.
 */

export interface WaterSurface {
  /** Surface height (m) at world (x, z) at the current time. */
  height(x: number, z: number): number;
  /** The water's velocity at the surface above (x, z), m/s into out. */
  velocity(x: number, z: number, out: Float64Array): void;
  /** Wavenumber (rad/m) the orbital velocity decays with depth by (e^(k (y - eta))). */
  readonly decay: number;
}

/** Heights and surface velocities on a regular grid (x, z), bilinear between samples. */
export class HeightGrid implements WaterSurface {
  readonly heights: Float32Array;
  readonly velocities: Float32Array;
  constructor(
    readonly origin: [number, number],
    readonly spacing: number,
    readonly nx: number,
    readonly nz: number,
    readonly decay: number,
  ) {
    this.heights = new Float32Array(nx * nz);
    this.velocities = new Float32Array(nx * nz * 3);
  }
  private cell(x: number, z: number): [number, number, number, number] {
    const u = Math.min(Math.max((x - this.origin[0]) / this.spacing, 0), this.nx - 1.0001);
    const v = Math.min(Math.max((z - this.origin[1]) / this.spacing, 0), this.nz - 1.0001);
    const i = Math.floor(u), j = Math.floor(v);
    return [i, j, u - i, v - j];
  }
  height(x: number, z: number): number {
    const [i, j, fx, fz] = this.cell(x, z), h = this.heights, n = this.nx;
    const a = h[j * n + i]!, b = h[j * n + i + 1]!, c = h[(j + 1) * n + i]!, d = h[(j + 1) * n + i + 1]!;
    return (a * (1 - fx) + b * fx) * (1 - fz) + (c * (1 - fx) + d * fx) * fz;
  }
  velocity(x: number, z: number, out: Float64Array): void {
    const [i, j, fx, fz] = this.cell(x, z), V = this.velocities, n = this.nx;
    const w = [(1 - fx) * (1 - fz), fx * (1 - fz), (1 - fx) * fz, fx * fz];
    const ids = [j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1];
    out[0] = out[1] = out[2] = 0;
    for (let k = 0; k < 4; k++) for (let c = 0; c < 3; c++) out[c] = out[c]! + w[k]! * V[3 * ids[k]! + c]!;
  }
  /** Fill from the open sea's swell at time t. */
  sampleSwell(swell: Swell, t: number): void {
    const v = new Float64Array(3);
    for (let j = 0; j < this.nz; j++)
      for (let i = 0; i < this.nx; i++) {
        const x = this.origin[0] + i * this.spacing, z = this.origin[1] + j * this.spacing;
        const h = swell.height(x, z, t);
        this.heights[j * this.nx + i] = h;
        swell.velocity(x, h, z, t, v);
        this.velocities.set(v, 3 * (j * this.nx + i));
      }
  }
}

export interface FloatOptions {
  /** Water density (kg/m^3). Default: the vessel's. */
  density?: number;
  gravity?: number;
  /** Form drag coefficient on patches moving into the water. Default 0.6. */
  cd?: number;
  /** Linear (wave radiation) damping, m/s. Default 3. */
  radiation?: number;
  /** Skin friction coefficient. Default 0.003. */
  cf?: number;
  /** The skin's resolution (Vessel.skin). */
  stations?: number;
  levels?: number;
}

export interface Helm {
  /** Propeller thrust (N) along the ship, at the stern below the waterline. */
  thrust: number;
  /** Heading to hold: the bow's direction in the world xz plane (radians from +x towards +z), or null. */
  heading: number | null;
  /** Rudder gain: torque per radian of heading error (N m), and per rad/s of yaw rate. */
  kp: number;
  kd: number;
}

const _v = new Float64Array(3), _u = new Float64Array(3), _a = new Float64Array(3);

export class FloatingHull {
  /** Skin vertices (body frame) and triangles. */
  private readonly local: Float64Array;
  private readonly world: Float64Array;
  private readonly depth: Float64Array;
  private readonly tris: Uint32Array;
  readonly density: number;
  readonly gravity: number;
  cd: number;
  radiation: number;
  cf: number;
  helm: Helm | null = null;
  /** The last step's totals (world frame, N and N m about the centre of gravity), and the wetted area (m^2). */
  readonly lastForce = new Float64Array(3);
  readonly lastTorque = new Float64Array(3);
  wetted = 0;

  constructor(readonly vessel: Vessel, readonly body: Body, o: FloatOptions = {}) {
    const { positions, indices } = vessel.skin(o.stations, o.levels);
    this.local = new Float64Array(positions.length);
    for (let i = 0; i < positions.length; i += 3) for (let k = 0; k < 3; k++) this.local[i + k] = positions[i + k]! - vessel.cg[k]!;
    this.world = new Float64Array(positions.length);
    this.depth = new Float64Array(positions.length / 3);
    this.tris = indices;
    this.density = o.density ?? vessel.spec.waterDensity;
    this.gravity = o.gravity ?? 9.81;
    this.cd = o.cd ?? 0.6;
    this.radiation = o.radiation ?? 3;
    this.cf = o.cf ?? 0.003;
  }

  /** Every skin vertex in the world, and its depth under `surface` (positive: under water). */
  private place(surface: WaterSurface): void {
    const b = this.body, L = this.local, W = this.world;
    for (let i = 0; i < L.length; i += 3) {
      rotate(b.q, 0, L[i]!, L[i + 1]!, L[i + 2]!, _a);
      W[i] = _a[0]! + b.p[0]!;
      W[i + 1] = _a[1]! + b.p[1]!;
      W[i + 2] = _a[2]! + b.p[2]!;
      this.depth[i / 3] = surface.height(W[i]!, W[i + 2]!) - W[i + 1]!;
    }
  }

  /** Add the water's forces for this step to the body (its force and torque; RigidWorld.step clears them). */
  apply(surface: WaterSurface): void {
    this.place(surface);
    const b = this.body, W = this.world, D = this.depth, T = this.tris;
    const rho = this.density, g = this.gravity;
    let fx = 0, fy = 0, fz = 0, tx = 0, ty = 0, tz = 0, wet = 0;
    const px = b.p[0]!, py = b.p[1]!, pz = b.p[2]!;
    // one patch: corners (world) and depths; adds its pressure and drag
    const patch = (ax: number, ay: number, az: number, da: number, bx: number, by: number, bz: number, db: number, cx: number, cy: number, cz: number, dc: number) => {
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az, e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
      // area vector (outward, |n| = 2 A)
      let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      const n2 = Math.hypot(nx, ny, nz);
      if (n2 < 1e-12) return;
      const A = 0.5 * n2;
      nx /= n2; ny /= n2; nz /= n2;
      const mx = (ax + bx + cx) / 3, my = (ay + by + cy) / 3, mz = (az + bz + cz) / 3;
      // pressure: linear over the patch, so its mean is the corners' mean, and its centre is where the
      // linear weights put it (int p r dA = A/12 (sum p_i r_i + sum p_i sum r_i): with the centroid
      // instead, a wide bottom patch heeled loses the torque of its pressure's slope -- a third of the
      // righting arm)
      const pa = Math.max(da, 0), pb = Math.max(db, 0), pc = Math.max(dc, 0), ps = pa + pb + pc;
      const p = (rho * g * ps) / 3;
      const Px = ps > 0 ? (pa * ax + pb * bx + pc * cx + ps * (ax + bx + cx)) / (4 * ps) : (ax + bx + cx) / 3;
      const Py = ps > 0 ? (pa * ay + pb * by + pc * cy + ps * (ay + by + cy)) / (4 * ps) : (ay + by + cy) / 3;
      const Pz = ps > 0 ? (pa * az + pb * bz + pc * cz + ps * (az + bz + cz)) / (4 * ps) : (az + bz + cz) / 3;
      const Hx = -p * A * nx, Hy = -p * A * ny, Hz = -p * A * nz;
      tx += (Py - py) * Hz - (Pz - pz) * Hy; ty += (Pz - pz) * Hx - (Px - px) * Hz; tz += (Px - px) * Hy - (Py - py) * Hx;
      fx += Hx; fy += Hy; fz += Hz;
      let Fx = 0, Fy = 0, Fz = 0;
      // drag through the water there
      b.velocityAt(mx, my, mz, _v);
      surface.velocity(mx, mz, _u);
      const depth = Math.max((da + db + dc) / 3, 0);
      const fade = Math.exp(-surface.decay * depth);
      const rx = _v[0]! - _u[0]! * fade, ry = _v[1]! - _u[1]! * fade, rz = _v[2]! - _u[2]! * fade;
      const vn = rx * nx + ry * ny + rz * nz;
      const form = vn > 0 ? 0.5 * rho * this.cd * vn * vn : 0;
      const lin = rho * this.radiation * vn;
      Fx -= (form + lin) * A * nx; Fy -= (form + lin) * A * ny; Fz -= (form + lin) * A * nz;
      const tX = rx - vn * nx, tY = ry - vn * ny, tZ = rz - vn * nz;
      const ts = Math.hypot(tX, tY, tZ);
      if (ts > 1e-9) {
        const f = 0.5 * rho * this.cf * ts * A;
        Fx -= f * tX; Fy -= f * tY; Fz -= f * tZ;
      }
      fx += Fx; fy += Fy; fz += Fz;
      const lx = mx - px, ly = my - py, lz = mz - pz;
      tx += ly * Fz - lz * Fy; ty += lz * Fx - lx * Fz; tz += lx * Fy - ly * Fx;
      wet += A;
    };
    const lerp = (i: number, j: number, k: number) => {
      // the point on edge i-j where the depth is 0
      const t = D[i]! / (D[i]! - D[j]!);
      return W[3 * i + k]! + (W[3 * j + k]! - W[3 * i + k]!) * t;
    };
    for (let t = 0; t < T.length; t += 3) {
      const ids = [T[t]!, T[t + 1]!, T[t + 2]!];
      const wetN = ids.reduce((n, i) => n + (D[i]! > 0 ? 1 : 0), 0);
      if (wetN === 0) continue;
      const P = (i: number) => [W[3 * i]!, W[3 * i + 1]!, W[3 * i + 2]!, D[i]!] as const;
      if (wetN === 3) {
        const [a, bb, c] = ids.map(P) as unknown as [readonly number[], readonly number[], readonly number[]];
        patch(a[0]!, a[1]!, a[2]!, a[3]!, bb[0]!, bb[1]!, bb[2]!, bb[3]!, c[0]!, c[1]!, c[2]!, c[3]!);
        continue;
      }
      // rotate so the odd one out comes first, keeping the winding
      let r = 0;
      while (wetN === 1 ? !(D[ids[r]!]! > 0) : D[ids[r]!]! > 0) r++;
      const i0 = ids[r]!, i1 = ids[(r + 1) % 3]!, i2 = ids[(r + 2) % 3]!;
      const q1 = [lerp(i0, i1, 0), lerp(i0, i1, 1), lerp(i0, i1, 2)];
      const q2 = [lerp(i0, i2, 0), lerp(i0, i2, 1), lerp(i0, i2, 2)];
      if (wetN === 1) {
        // i0 under water: the triangle (i0, q1, q2)
        patch(W[3 * i0]!, W[3 * i0 + 1]!, W[3 * i0 + 2]!, D[i0]!, q1[0]!, q1[1]!, q1[2]!, 0, q2[0]!, q2[1]!, q2[2]!, 0);
      } else {
        // i0 dry: the quad (q1, i1, i2, q2)
        patch(q1[0]!, q1[1]!, q1[2]!, 0, W[3 * i1]!, W[3 * i1 + 1]!, W[3 * i1 + 2]!, D[i1]!, W[3 * i2]!, W[3 * i2 + 1]!, W[3 * i2 + 2]!, D[i2]!);
        patch(q1[0]!, q1[1]!, q1[2]!, 0, W[3 * i2]!, W[3 * i2 + 1]!, W[3 * i2 + 2]!, D[i2]!, q2[0]!, q2[1]!, q2[2]!, 0);
      }
    }
    const h = this.helm;
    if (h) {
      // thrust along the bow's direction, at the propeller (aft, under the keel's run)
      rotate(b.q, 0, 1, 0, 0, _a);
      const ax = _a[0]!, ay = _a[1]!, az = _a[2]!;
      const s = this.vessel.spec;
      rotate(b.q, 0, -s.length / 2 + 3 - this.vessel.cg[0], 1.6 - this.vessel.cg[1], 0, _v);
      const Fx = h.thrust * ax, Fy = h.thrust * ay, Fz = h.thrust * az;
      fx += Fx; fy += Fy; fz += Fz;
      tx += _v[1]! * Fz - _v[2]! * Fy; ty += _v[2]! * Fx - _v[0]! * Fz; tz += _v[0]! * Fy - _v[1]! * Fx;
      if (h.heading !== null) {
        let err = h.heading - Math.atan2(az, ax);
        err = Math.atan2(Math.sin(err), Math.cos(err));
        // +y torque turns +x towards -z: heading (from +x towards +z) falls
        ty += -h.kp * err - h.kd * b.w[1]!;
      }
    }
    this.lastForce[0] = fx; this.lastForce[1] = fy; this.lastForce[2] = fz;
    this.lastTorque[0] = tx; this.lastTorque[1] = ty; this.lastTorque[2] = tz;
    this.wetted = wet;
    b.force[0] = b.force[0]! + fx; b.force[1] = b.force[1]! + fy; b.force[2] = b.force[2]! + fz;
    b.torque[0] = b.torque[0]! + tx; b.torque[1] = b.torque[1]! + ty; b.torque[2] = b.torque[2]! + tz;
  }

  /** Roll, pitch and yaw (radians): roll about the ship's length (starboard down +), pitch (bow up +),
   * heading (the bow's direction, from +x towards +z). */
  attitude(): { roll: number; pitch: number; heading: number } {
    const q = this.body.q;
    rotate(q, 0, 1, 0, 0, _a);
    const fx = _a[0]!, fy = _a[1]!, fz = _a[2]!;
    rotate(q, 0, 0, 0, 1, _v);
    const pitch = Math.asin(Math.max(-1, Math.min(1, fy)));
    const heading = Math.atan2(fz, fx);
    // roll: the starboard axis's drop below the horizontal
    const roll = Math.asin(Math.max(-1, Math.min(1, -_v[1]!)));
    return { roll, pitch, heading };
  }
}

