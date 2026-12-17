// The wall film for Solver3D: a 2D (theta, z) surface model on the tube wall, the port of spray_cfd's
// falling film (one film cell per wall cell and z there; here also per azimuth). Per gas step:
//   inputs   accumulated over the step per film cell: deposited liquid (spray parcels hitting the
//            wall, parcels.ts; mist deposition, mist.ts) with its enthalpy, and the gas-side sensible
//            heat and vapour (condensation +) the gas gave the film through its wall faces (the scalar
//            kernel's film-wall terms: the same fluxes, so the exchange is conservative);
//   update   per azimuth, marching down from the top: Gamma_out = Gamma_in + deposits + condensate
//            (quasi-steady), and the film temperature from its energy balance
//            Gamma_out cp T_f = Gamma_in cp T_above + deposited enthalpy + Q_gas + m_v (L0 + cp_v T_g)
//            - U A (T_f - T_amb); a cell with no film is dry (the gas then sees an adiabatic,
//            impermeable wall there);
//   output   per film cell (Gamma_out, T_f, wet, area) for the scalar kernel's wall condition
//            (T = T_f, w = w_sat(T_f) where wet) and the drain at the bottom (collected water).
// Not ported: the film's own conduction resistance (spray_cfd film_resistance) and Ishii-Grolmes
// re-entrainment (diagnostic only there).

import { createStorageBuffer, defineKernel, readBuffers, uniformStruct, type BoundSpecKernel } from "webgpu-compute-kit";
import { MASK, type GridGeom } from "./geometry.js";


export interface FilmConfig {
  /** Overall heat-transfer coefficient from the film to the ambient (W/m^2K) and the ambient (C). */
  wallU?: number;
  Tamb?: number;
  /** Film temperature before any liquid arrives (C). */
  initialT?: number;
  /** Bounds on a wet film's temperature (C): the range of the temperatures it meets (default 0..60). */
  Tlo?: number;
  Thi?: number;
}

export const FILM_ACC = { MASS: 0, ENTHALPY: 1, HEAT: 2, VAPOUR: 3 } as const;

const F_PARAMS = uniformStruct([
  ["ntheta", "u32"],
  ["nz", "u32"],
  ["pad0", "u32"],
  ["pad1", "u32"],
  ["dt", "f32"],
  ["wallU", "f32"],
  ["Tamb", "f32"],
  ["cellArea", "f32"],
  ["Tlo", "f32"],
  ["Thi", "f32"],
  ["pad2", "f32"],
  ["pad3", "f32"],
] as const);

const UPDATE = {
  label: "solver3d/film/update",
  workgroupSize: 64,
  bindings: {
    F: { uniform: F_PARAMS, structName: "FilmParams" },
    acc: { storage: "array<u32>", access: "read_write" },
    film: { storage: "array<vec4f>", access: "read_write" },
    drain: { storage: "array<f32>", access: "read_write" },
  },
  body: /* wgsl */ `
let j = index;
if (j >= F.ntheta) { return; }
var gIn = 0.0;          // kg/s from above
var tAbove = 0.0;
for (var kk = 0u; kk < F.nz; kk++) {
  let k = F.nz - 1u - kk;
  let b = j + F.ntheta * k;
  var a: array<f32, 4>;
  for (var t = 0u; t < 4u; t++) { a[t] = bitcast<f32>(acc[4u * b + t]); acc[4u * b + t] = 0u; }
  let mDep = a[0] / F.dt;                // kg/s deposited
  let hDep = a[1] / F.dt;                // W, their enthalpy (cp T)
  let qGas = a[2] / F.dt;                // W, sensible + the condensate's vapour enthalpy from the gas
  let mVap = a[3] / F.dt;                // kg/s condensed (+) or evaporated (-)
  let f0 = film[b];
  let gOut = max(gIn + mDep + mVap, 0.0);
  var Tf = f0.y;
  var wet = 0.0;
  // A film cell carrying less than ~1e-7 kg/s (a nearly dry patch) is dry: its quasi-steady balance
  // would put a vanishing mass at an unbounded temperature. A wet film's temperature stays between
  // the coldest and warmest of what it exchanges with (its inflow, deposits, the gas, the ambient).
  if (gOut > 1e-7) {
    let ua = F.wallU * F.cellArea;
    Tf = (gIn * 4186.0 * tAbove + hDep + qGas + ua * F.Tamb) / (gOut * 4186.0 + ua);
    Tf = clamp(Tf, F.Tlo, F.Thi);
    wet = 1.0;
  }
  film[b] = vec4f(gOut, Tf, wet, gIn);
  gIn = gOut;
  tAbove = Tf;
}
drain[j] += gIn * F.dt;                  // kg leaving the bottom of this azimuth this step
drain[F.ntheta + j] += gIn * 4186.0 * tAbove * F.dt;`,
} as const;

export class WallFilm {
  readonly ntheta: number;
  readonly nz: number;
  /** Film cell index per grid cell (fluid-centre cells with a scalar wall face), or 0xffffffff. */
  readonly cellFilm: Uint32Array;
  readonly cellFilmBuf: GPUBuffer;
  readonly film: GPUBuffer;
  readonly acc: GPUBuffer;
  readonly drain: GPUBuffer;
  private readonly params: GPUBuffer;
  private readonly update: BoundSpecKernel;
  private readonly owned: GPUBuffer[] = [];

  constructor(
    private readonly device: GPUDevice,
    g: GridGeom,
    mask: Uint32Array,
    radius: number,
    private readonly cfg: FilmConfig,
    dt: number,
    lz: number,
  ) {
    this.ntheta = Math.max(8, Math.round((2 * Math.PI * radius) / g.h));
    this.nz = g.nz;
    const { nx, ny, nz, h, hz, origin } = g;
    const n = nx * ny * nz;
    this.cellFilm = new Uint32Array(n).fill(0xffffffff);
    const at = (i: number, j: number, k: number) => ((i + nx) % nx) + nx * (((j + ny) % ny) + ny * k);
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = at(i, j, k);
      if (!(mask[c]! & MASK.CENTRE)) continue;
      const wall = [at(i - 1, j, k), at(i + 1, j, k), at(i, j - 1, k), at(i, j + 1, k)].some((q) => !(mask[q]! & MASK.CENTRE));
      if (!wall) continue;
      const x = origin[0] + (i + 0.5) * h, y = origin[1] + (j + 0.5) * h;
      const th = (Math.atan2(y, x) + 2 * Math.PI) % (2 * Math.PI);
      this.cellFilm[c] = (Math.floor((th / (2 * Math.PI)) * this.ntheta) % this.ntheta) + this.ntheta * k;
    }
    const buf = (bytes: number, label: string) => {
      const b = createStorageBuffer(device, Math.max(16, bytes), 0, label);
      this.owned.push(b);
      return b;
    };
    const nb = this.ntheta * nz;
    this.cellFilmBuf = buf(4 * n, "film/cell map");
    device.queue.writeBuffer(this.cellFilmBuf, 0, this.cellFilm as Uint32Array<ArrayBuffer>);
    this.film = buf(16 * nb, "film/state");
    const init = new Float32Array(4 * nb);
    for (let b = 0; b < nb; b++) init[4 * b + 1] = cfg.initialT ?? 20;
    device.queue.writeBuffer(this.film, 0, init);
    this.acc = buf(16 * nb, "film/accumulators");
    this.drain = buf(8 * this.ntheta, "film/drain");
    const k = defineKernel(device, UPDATE);
    this.params = k.createUniform("F", { ntheta: this.ntheta, nz, pad0: 0, pad1: 0, dt, wallU: cfg.wallU ?? 0, Tamb: cfg.Tamb ?? 25, cellArea: ((2 * Math.PI * radius) / this.ntheta) * hz, Tlo: cfg.Tlo ?? 0, Thi: cfg.Thi ?? 60, pad2: 0, pad3: 0 });
    this.owned.push(this.params);
    this.update = k.bind({ F: this.params, acc: this.acc, film: this.film, drain: this.drain }, "film/update");
    void lz;
  }

  setDt(dt: number, radius: number, hz: number): void {
    this.device.queue.writeBuffer(this.params, 0, F_PARAMS.pack({ ntheta: this.ntheta, nz: this.nz, pad0: 0, pad1: 0, dt, wallU: this.cfg.wallU ?? 0, Tamb: this.cfg.Tamb ?? 25, cellArea: ((2 * Math.PI * radius) / this.ntheta) * hz, Tlo: this.cfg.Tlo ?? 0, Thi: this.cfg.Thi ?? 60, pad2: 0, pad3: 0 }));
  }

  encode(pass: GPUComputePassEncoder): void {
    this.update.run(pass, Math.ceil(this.ntheta / 64));
  }

  /** Cumulative drain (kg, and its enthalpy J) and the film state per cell. */
  async read(): Promise<{ drainKg: number; drainJ: number; film: Float32Array }> {
    const [d, f] = await readBuffers(this.device, [{ buffer: this.drain, byteLength: this.drain.size }, { buffer: this.film, byteLength: this.film.size }]);
    let kg = 0, J = 0;
    for (let j = 0; j < this.ntheta; j++) {
      kg += d![j]!;
      J += d![this.ntheta + j]!;
    }
    return { drainKg: kg, drainJ: J, film: f! };
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
  }
}
