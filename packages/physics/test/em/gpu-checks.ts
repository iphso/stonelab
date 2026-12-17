// FdtdSolver on a GPU against yeeStepReference on the CPU. Kept free of any test runner or
// device setup so the same checks run under vitest (gpu/fdtd.test.ts, Dawn in Node) and in a
// browser page.
import type { Dims } from "../../src/grid/grid.js";
import { FdtdSolver } from "../../src/em/solver.js";
import { MU0, murFactor, nodeCount, nodeIndex, yeeCoefficients, yeeState, yeeStepReference, type YeeBoundary } from "../../src/em/yee.js";

export const DIMS: Dims = [9, 6, 7];
export const DX = 0.01;

/** Mixed materials: a dielectric slab, a lossy block and a PEC post, so every coefficient path runs. */
export function materials(dims: Dims = DIMS) {
  const [nx, ny, nz] = dims;
  const permittivity = new Float32Array(nx * ny * nz).fill(1);
  const conductivity = new Float32Array(nx * ny * nz);
  const pec = new Uint8Array(nx * ny * nz);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k);
    if (i < 3) permittivity[c] = 4;
    if (i >= 6 && k >= 4) conductivity[c] = 0.05;
    if (i === 4 && j === 2 && k === 2) pec[c] = 1;
  }
  return { permittivity, conductivity, pec };
}

async function read(device: GPUDevice, buffer: GPUBuffer, bytes: number): Promise<Float32Array> {
  const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return out;
}

function maxDifference(gpu: Float32Array, cpu: Float64Array): { abs: number; scale: number } {
  let abs = 0;
  let scale = 0;
  for (let n = 0; n < cpu.length; n++) {
    abs = Math.max(abs, Math.abs(gpu[n]! - cpu[n]!));
    scale = Math.max(scale, Math.abs(cpu[n]!));
  }
  return { abs, scale };
}

/** A rough initial E on every live edge, stepped `steps` times without a source. */
export async function freeEvolution(device: GPUDevice, steps = 300) {
  const m = materials();
  const solver = new FdtdSolver(device, { dims: DIMS, dx: DX, materials: m });
  const nodes = nodeCount(DIMS);
  const initial = new Float32Array(nodes * 4);
  for (let n = 0; n < nodes; n++) {
    for (let c = 0; c < 3; c++) {
      if (solver.coefficients[n * 8 + 4 + c] !== 0) initial[n * 4 + c] = Math.sin(1.7 * n + 0.9 * c);
    }
  }
  device.queue.writeBuffer(solver.fields.E!.buffer, 0, initial);
  solver.step(steps);
  const gpuE = await read(device, solver.fields.E!.buffer, nodes * 16);
  const gpuH = await read(device, solver.fields.H!.buffer, nodes * 16);

  const state = yeeState(DIMS);
  state.e.set(initial);
  const coefficients = yeeCoefficients(DIMS, DX, solver.dt, m);
  for (let s = 0; s < steps; s++) yeeStepReference(state, coefficients, solver.dt / (MU0 * DX));
  solver.destroy();
  return { e: maxDifference(gpuE, state.e), h: maxDifference(gpuH, state.h) };
}

/** A continuous source ramping in, stepped `steps` times: E, and the running mean of E^2. */
export async function drivenEvolution(device: GPUDevice, steps = 400) {
  const m = materials();
  const node = nodeIndex(DIMS, 5, 3, 3);
  const frequency = 2.2e9;
  const rampPeriods = 3;
  const averagePeriods = 2;
  const solver = new FdtdSolver(device, {
    dims: DIMS,
    dx: DX,
    materials: m,
    averagePeriods,
    source: { node, component: 1, frequency, waveform: "continuous", amplitude: 1, rampPeriods },
  });
  solver.step(steps);
  const nodes = nodeCount(DIMS);
  const gpuE = await read(device, solver.fields.E!.buffer, nodes * 16);
  const gpuMean = await read(device, solver.fields.meanSquare!.buffer, nodes * 16);
  const record = await solver.readProbe();
  const probe = solver.probeEdge;
  const recorded: number[] = [];

  // the CPU twin of the GPU clock: the phase accumulates in f32
  const state = yeeState(DIMS);
  const coefficients = yeeCoefficients(DIMS, DX, solver.dt, m);
  const cyclesPerStep = Math.fround(frequency * solver.dt);
  const stepsPerPeriod = 1 / (frequency * solver.dt);
  const ramp = Math.round(rampPeriods * stepsPerPeriod);
  const average = Math.fround(1 / (averagePeriods * stepsPerPeriod));
  const mean = new Float64Array(nodes * 4);
  let phase = 0;
  for (let s = 0; s < steps; s++) {
    const r = Math.min(Math.max(s / ramp, 0), 1);
    const value = r * r * (3 - 2 * r) * Math.sin(2 * Math.PI * phase);
    yeeStepReference(state, coefficients, solver.dt / (MU0 * DX), { node, component: 1, value });
    for (let n = 0; n < mean.length; n++) mean[n] = mean[n]! + (state.e[n]! * state.e[n]! - mean[n]!) * average;
    recorded.push(state.e[probe.node * 4 + probe.component]!);
    phase = Math.fround(Math.fround(phase + cyclesPerStep) - Math.floor(Math.fround(phase + cyclesPerStep)));
  }
  solver.destroy();
  return {
    e: maxDifference(gpuE, state.e),
    mean: maxDifference(gpuMean, mean),
    // the probe's ring, oldest first, against what the reference saw at that edge every step
    probe: record ? maxDifference(record.samples, Float64Array.from(recorded.slice(record.lastStep + 1 - record.samples.length, record.lastStep + 1))) : null,
    probeSamples: record?.samples.length ?? 0,
  };
}

/** Open boundaries: periodic x and y, absorbing (Mur) z, a dielectric slab, a plane current sheet
 * of E.x ramping in. The whole field after `steps` steps against the reference's. */
export async function openEvolution(device: GPUDevice, steps = 500) {
  const dims: Dims = [3, 3, 120];
  const dx = 1e-3;
  const boundary: YeeBoundary = { x: "periodic", y: "periodic", z: "absorbing" };
  const [nx, ny, nz] = dims;
  const permittivity = new Float32Array(nx * ny * nz).fill(1);
  for (let k = 60; k < 75; k++) for (let c = 0; c < nx * ny; c++) permittivity[c + nx * ny * k] = 4;
  const materials = { permittivity, conductivity: 0 };
  const frequency = 6e9;
  const rampPeriods = 2;
  const solver = new FdtdSolver(device, {
    dims,
    dx,
    materials,
    boundary,
    source: { node: 0, plane: 20, component: 0, frequency, waveform: "continuous", amplitude: 1, rampPeriods },
  });
  solver.step(steps);
  const gpuE = await read(device, solver.fields.E!.buffer, nodeCount(dims) * 16);

  const state = yeeState(dims);
  const coefficients = yeeCoefficients(dims, dx, solver.dt, materials, boundary);
  const mur: [number, number] = [murFactor(dx, solver.dt, 1), murFactor(dx, solver.dt, 1)];
  const cyclesPerStep = Math.fround(frequency * solver.dt);
  const ramp = Math.round(rampPeriods / (frequency * solver.dt));
  let phase = 0;
  for (let s = 0; s < steps; s++) {
    const r = Math.min(Math.max(s / ramp, 0), 1);
    const value = r * r * (3 - 2 * r) * Math.sin(2 * Math.PI * phase);
    yeeStepReference(state, coefficients, solver.dt / (MU0 * dx), { plane: 20, component: 0, value }, boundary, mur);
    phase = Math.fround(Math.fround(phase + cyclesPerStep) - Math.floor(Math.fround(phase + cyclesPerStep)));
  }
  solver.destroy();
  // and the wave really left: by now the face at z = nz has seen it
  const far = Math.abs(state.e[nodeIndex(dims, 1, 1, nz - 2) * 4]!);
  return { e: maxDifference(gpuE, state.e), far };
}
