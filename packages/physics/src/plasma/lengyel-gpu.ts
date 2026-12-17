/** Batched extended Lengyel on the GPU: evaluate thousands of operating points (P_sep, n_sep,
 * I_p, b_div, connection lengths, f_mom, B) in one dispatch -- operating-space maps, design
 * scans and uncertainty sweeps that CFS's workflow samples one point at a time. The machine's
 * fixed shape and the impurity mix are set once per batch object. float64 reference:
 * extendedLengyel (lengyel.ts). */

import { defineKernel, readBuffers, uploadFloat32, createStorageBuffer, type Kernel } from "webgpu-compute-kit";
import { AMU, E_CHARGE, EPS0, K_BOLTZMANN, M_ELECTRON, MU0, meanThermalSpeed } from "./formulary";
import { KALLENBACH_FITS, type ImpurityMix, type LengyelInput } from "./lengyel";
import {
  LENGYEL, LENGYEL_IN_STRIDE, LENGYEL_INPUTS, LENGYEL_OUTPUTS, LENGYEL_OUT_STRIDE, LENGYEL_TABLE_ROWS, LENGYEL_WORKGROUP,
} from "./shaders/lengyel";

export { LENGYEL_INPUTS, LENGYEL_OUTPUTS, LENGYEL_IN_STRIDE, LENGYEL_OUT_STRIDE };

/** The per-batch (fixed) part of a LengyelInput: everything but the per-point columns. */
export type LengyelMachine = Omit<
  LengyelInput,
  | "powerCrossingSeparatrix" | "separatrixElectronDensity" | "plasmaCurrent" | "divertorBroadeningFactor"
  | "parallelConnectionLength" | "parallelConnectionLengthOmpToXpt" | "momentumLossFraction" | "magneticFieldOnAxis"
>;

const LINT_SCALE = 1e22;

/** Pack the impurity curves into the kernel's table (6 rows of N per species). */
export function packLengyelTable(seed: ImpurityMix, fixed?: ImpurityMix): { table: Float32Array; n: number } {
  const curves = [...seed.curves, ...(fixed?.curves ?? [])];
  const n = curves[0].Te.length;
  if (curves.some((c) => c.Te.length !== n)) throw new Error("packLengyelTable: species tables differ in length");
  const table = new Float32Array(curves.length * LENGYEL_TABLE_ROWS * n);
  curves.forEach((c, s) => {
    const base = s * LENGYEL_TABLE_ROWS * n;
    const sp = c.LzSqrtTeSpline, zs = c.chargeSpline;
    for (let i = 0; i < n; i++) {
      table[base + i] = c.Te[i];
      table[base + n + i] = sp.y[i] * LINT_SCALE;
      table[base + 2 * n + i] = sp.s[i] * LINT_SCALE;
      table[base + 3 * n + i] = sp.integral(c.Te[0], c.Te[i]) * LINT_SCALE;
      table[base + 4 * n + i] = zs.y[i];
      table[base + 5 * n + i] = zs.s[i];
    }
  });
  return { table, n };
}

/** Uniform values for a machine (all f32-hostile constants folded in float64 here). */
export function lengyelParams(m: LengyelMachine, nPoints: number, nTable: number) {
  const nSeed = m.seed.curves.length, nFixed = m.fixed?.curves.length ?? 0;
  if (nSeed < 1 || nSeed > 4 || nFixed > 4) throw new Error("lengyel-gpu: 1-4 seed and 0-4 fixed species");
  const mi = m.averageIonMass * AMU;
  const gamma = m.sheathHeatTransmissionFactor ?? 7.5;
  const nuPrefactor = ((4 / 3) * Math.sqrt(2 * Math.PI) * E_CHARGE ** 4) / ((4 * Math.PI * EPS0) ** 2 * Math.sqrt(M_ELECTRON) * E_CHARGE ** 1.5);
  const kT = K_BOLTZMANN * m.wallTemperature;
  const fluxToPa = (2 * 1e20 * 0.25 * meanThermalSpeed(kT, 2 * mi)) / (1e20 * kT);
  const sinTheta = Math.sin(m.targetAngleOfIncidence);
  const w4 = (ws: number[] | undefined) => [0, 1, 2, 3].map((i) => ws?.[i] ?? 0);
  const F = KALLENBACH_FITS;
  return {
    nPoints, nTable, nSeed, nFixed,
    seedW: w4(m.seed.weights), fixedW: w4(m.fixed?.weights),
    majorRadius: m.majorRadius, minorRadius: m.minorRadius,
    arealElongation: m.arealElongation, elongationRatio: m.elongationRatioArealToPsi95, triangularity: m.triangularityPsi95,
    ratioBp: m.ratioOfUpstreamToAveragePoloidalField,
    fShare: (1 - 1 / Math.E) * m.fractionOfPsolToDivertor,
    gamma,
    cDiv: m.conductionPrefactorInDivertor ?? 3.5, cMain: m.conductionPrefactorInMainChamber ?? 3.5, fCond: m.SOLConductionFraction ?? 1,
    nIter: m.iterationsForLengyelModel ?? 5, nAlpha: m.iterationsForAlphat ?? 5,
    cLarmor: Math.sqrt(mi / E_CHARGE),
    cTt: ((8 * mi) / (gamma * gamma * E_CHARGE)) * 1e18,
    cP: 2e20 * E_CHARGE,
    cAlpha: (1.02 * nuPrefactor * 1e20 * (M_ELECTRON / mi)) / Math.sqrt(E_CHARGE / mi) * 2,
    cCs: Math.sqrt((2 * E_CHARGE) / mi),
    cNt: 1e9 / (E_CHARGE * 1e20),
    cPdiv: (1e20 * sinTheta) / fluxToPa,
    sinTheta,
    mu0: MU0,
    fmomA: F.fmom.amplitude, fmomW: F.fmom.width, fmomS: F.fmom.shape,
    fpowA: F.fpow.amplitude, fpowW: F.fpow.width, fpowS: F.fpow.shape,
    fdensA: F.fdens.amplitude, fdensW: F.fdens.width, fdensS: F.fdens.shape,
  };
}

/** One point's input row from a full LengyelInput (units as LENGYEL_INPUTS). */
export function lengyelRow(p: LengyelInput): number[] {
  return [
    p.powerCrossingSeparatrix / 1e6, p.separatrixElectronDensity / 1e20, p.plasmaCurrent / 1e6, p.divertorBroadeningFactor,
    p.parallelConnectionLength, p.parallelConnectionLengthOmpToXpt, p.momentumLossFraction, p.magneticFieldOnAxis,
  ];
}

export class LengyelBatch {
  private readonly kernel: Kernel<typeof LENGYEL.bindings>;
  private readonly tableBuffer: GPUBuffer;
  private readonly nTable: number;

  constructor(private readonly device: GPUDevice, private readonly machine: LengyelMachine) {
    this.kernel = defineKernel(device, LENGYEL);
    const { table, n } = packLengyelTable(machine.seed, machine.fixed);
    this.nTable = n;
    this.tableBuffer = uploadFloat32(device, table, 0, "lengyel/table");
  }

  /** Evaluate `points` (LENGYEL_IN_STRIDE floats each); resolves with LENGYEL_OUT_STRIDE floats each. */
  async run(points: Float32Array): Promise<Float32Array> {
    const n = points.length / LENGYEL_IN_STRIDE;
    if (!Number.isInteger(n) || n < 1) throw new Error("LengyelBatch.run: points length must be a positive multiple of the stride");
    const device = this.device;
    const params = this.kernel.createUniform("params", lengyelParams(this.machine, n, this.nTable));
    const pointsBuf = uploadFloat32(device, points, 0, "lengyel/points");
    const results = createStorageBuffer(device, n * LENGYEL_OUT_STRIDE * 4, GPUBufferUsage.COPY_SRC, "lengyel/results");
    const bound = this.kernel.bind({ params, table: this.tableBuffer, points: pointsBuf, results });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    bound.runLinear(pass, n);
    pass.end();
    device.queue.submit([enc.finish()]);
    const [out] = await readBuffers(device, [{ buffer: results, byteLength: n * LENGYEL_OUT_STRIDE * 4 }]);
    // CFS's convention: c_z <= 0 (no seeding needed / reachable) is masked to NaN.
    for (let i = 0; i < n; i++) {
      const o = i * LENGYEL_OUT_STRIDE;
      if (!(out[o] > 0)) { out[o] = NaN; out[o + 6] = NaN; }
    }
    params.destroy();
    pointsBuf.destroy();
    results.destroy();
    return out;
  }

  destroy(): void {
    this.tableBuffer.destroy();
  }
}

export const LENGYEL_GPU_WORKGROUP = LENGYEL_WORKGROUP;
