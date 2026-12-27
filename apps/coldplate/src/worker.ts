// The cold-plate Web Worker: owns the WebGPU device, builds the conjugate problem (a parametric
// parallel-channel plate, or meshes through importPlate) and solves it with solveChtGpu -- the same
// validated solver as validation/coldplate. Posts back design metrics and three plan-view slices.
// Protocol (all requests carry an `id`; progress comes as { id, log }):
//   init                                   -> { adapter }
//   scan  { parts, units, cellSize }       -> { openings, box, cells, leaks }    (openings in mesh units)
//   solve { problem: PlateProblem | ImportProblem, model } -> SolveResult
import { requestComputeDevice } from "webgpu-compute-kit";
import { solveChtGpu, waterConductivity, waterViscosity, type ChtProblem, type ChtOptions } from "@stonelab/physics/coldplate/cht";
import { parallelPlate, plateMetrics, type PlateSpec } from "@stonelab/physics/coldplate/cases/parallelPlate";
import { boxMesh, cylinderMesh, findPlateOpenings, importPlate, importedMetrics, mergeMeshes, type ImportSpec, type MeshPart } from "@stonelab/physics/coldplate/geometry";
import type { Box, Grid3 } from "@stonelab/physics/coldplate/grid";
import { bluffBodies } from "@stonelab/physics/coldplate/resolution";
import { parseMeshFile, writeStl, type Mesh } from "@stonelab/physics/mesh/io";
import { MATERIALS, FLUID, type ImportProblem, type PlateProblem, type SolveResult, type Slice, type Side } from "./types.js";

const water = { name: "water", rho: 998, cp: 4182, k: waterConductivity, mu: waterViscosity };
let device: GPUDevice | null = null;
const post = (m: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

async function gpu(log: (s: string) => void) {
  if (!device) {
    ({ device } = await requestComputeDevice({
      raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"],
      onUncapturedError: (e) => log(`[webgpu] ${e.message}`),
    }));
    device.lost.then((i) => post({ lost: i.message }));
  }
  return device;
}

const meshes = new Map<string, Mesh>();
function parts(ps: ImportProblem["parts"]): MeshPart[] {
  return ps.map((p) => {
    let m = meshes.get(p.key);
    if (!m) { m = parseMeshFile(p.fileName, p.data!); meshes.set(p.key, m); }
    return { name: p.name, mesh: m, material: p.role === "coolant" ? FLUID : p.material };
  });
}
const unitScale = (u: ImportProblem["units"]) => (u === "mm" ? 1e-3 : 1);
const importBase = (q: ImportProblem) => ({
  parts: parts(q.parts), units: q.units, materials: MATERIALS, fluidMaterial: FLUID, coolant: water, Tin: q.Tin + 273.15,
  cellSize: q.cellSize * 1e-3, maxCells: 3e6,
});

function plateSpec(q: PlateProblem): PlateSpec {
  const mm = 1e-3, wall = q.sideWall * mm, hdr = q.header * mm;
  const metal = MATERIALS[q.metal]!;
  const s = q.resolution;
  // Heater footprint centred on the channels' length, across the full width.
  const x0 = (q.ports === "I" ? 0 : wall) + hdr + 0.5 * (q.lCh - q.heaterLength) * mm;
  return {
    nCh: q.nCh, wCh: q.wCh * mm, wFin: q.wFin * mm, hCh: q.hCh * mm, lCh: q.lCh * mm, base: q.base * mm, lid: q.lid * mm, sideWall: wall,
    header: { length: hdr }, endWall: q.ports === "I" ? 0 : wall, ports: q.ports, metal, coolant: water,
    flowRate: (q.lpm * 1e-3) / 60, Tin: q.Tin + 273.15,
    heaters: [{ rect: [x0, x0 + q.heaterLength * mm, 0, 1], power: q.power }],
    cells: { ch: Math.round(6 * s), fin: Math.max(2, Math.round(3 * s)), x: Math.round(60 * s), header: Math.round(10 * s), base: Math.round(6 * s), depth: Math.round(10 * s), lid: Math.round(4 * s) },
  };
}

/** Cell-centred plan view (x, y) at layer k of a cell field; NaN where `keep` is false. */
function planZ(g: Grid3, k: number, f: (c: number, i: number, j: number) => number, keep: (c: number) => boolean): Float32Array {
  const out = new Float32Array(g.nx * g.ny);
  for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) { const c = g.idx(i, j, k); out[i + g.nx * j] = keep(c) ? f(c, i, j) : NaN; }
  return out;
}

function slices(p: ChtProblem, vel: readonly Float64Array[], T: Float64Array, heaterSide: Side, x0: number, x1: number, y0: number, y1: number): Slice[] {
  const g = p.grid, fl = p.fluidMaterial, bg = p.materials.length - 1;
  // Coolant plane: mid-height of the z layers with (nearly) the most coolant cells inside the plate's
  // footprint -- the middle of the channels or the pin bank, not the layer against the floor.
  const count = Array.from({ length: g.nz }, (_, k) => {
    let n = 0;
    for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) if (p.mat[g.idx(i, j, k)] === fl && g.xc[i]! > x0 && g.xc[i]! < x1 && g.yc[j]! > y0 && g.yc[j]! < y1) n++;
    return n;
  });
  const best = Math.max(...count), full = count.flatMap((n, k) => (n >= 0.98 * best ? [k] : []));
  const zMid = 0.5 * (g.zf[full[0]!]! + g.zf[full[full.length - 1]! + 1]!);
  let kc = full[0]!;
  for (const k of full) if (Math.abs(g.zc[k]! - zMid) < Math.abs(g.zc[kc]! - zMid)) kc = k;
  const [u, v, w] = vel as [Float64Array, Float64Array, Float64Array];
  const speed = (c: number, i: number, j: number) => {
    const uc = 0.5 * (u[i + (g.nx + 1) * (j + g.ny * kc)]! + u[i + 1 + (g.nx + 1) * (j + g.ny * kc)]!);
    const vc = 0.5 * (v[i + g.nx * (j + (g.ny + 1) * kc)]! + v[i + g.nx * (j + 1 + (g.ny + 1) * kc)]!);
    const wc = 0.5 * (w[i + g.nx * (j + g.ny * kc)]! + w[i + g.nx * (j + g.ny * (kc + 1))]!);
    void c;
    return Math.hypot(uc, vc, wc);
  };
  const kh = heaterSide === "z+" ? g.nz - 1 : 0;
  const C = (c: number) => T[c]! - 273.15;
  return [
    { name: "Temperature at the heated face", unit: "°C", k: kh, z: g.zc[kh]!, data: planZ(g, kh, C, (c) => p.mat[c] !== bg && p.mat[c] !== fl) },
    { name: "Coolant temperature, channel plane", unit: "°C", k: kc, z: g.zc[kc]!, data: planZ(g, kc, C, (c) => p.mat[c] === fl) },
    { name: "Coolant speed, channel plane", unit: "m/s", k: kc, z: g.zc[kc]!, data: planZ(g, kc, speed, (c) => p.mat[c] === fl) },
  ];
}

/** Example meshes (mm), as if uploaded: the demonstration channel plate of the validation baseline, or a
 *  staggered pin-fin plate (round pins: cut-cell walls). */
function example(name: "channels" | "pins"): { name: string; fileName: string; data: ArrayBuffer; role: "solid" | "coolant"; material: number }[] {
  const stl = (ms: Mesh[]) => writeStl(mergeMeshes(ms)) as ArrayBuffer;
  if (name === "pins") {
    const body = boxMesh([0, 50, 0, 30, 0, 4.5]), lid = boxMesh([0, 50, 0, 30, 4.5, 6]);
    const coolant = [boxMesh([6, 44, 3, 27, 2, 4.5]), boxMesh([0, 6, 12, 18, 2, 4.5]), boxMesh([44, 50, 12, 18, 2, 4.5])];
    const pins: Mesh[] = [];
    for (let r = 0; r < 8; r++) for (let y = r % 2 ? 7 : 5; y <= 25; y += 4) pins.push(cylinderMesh(2, 2, 4.5, 10 + 4 * r + 1, y, 1, 64));
    return [
      { name: "base", fileName: "pin_base.stl", data: stl([body]), role: "solid", material: 0 },
      { name: "coolant", fileName: "pin_coolant.stl", data: stl(coolant), role: "coolant", material: FLUID },
      { name: "pins", fileName: "pin_pins.stl", data: stl(pins), role: "solid", material: 0 },
      { name: "lid", fileName: "pin_lid.stl", data: stl([lid]), role: "solid", material: 0 },
    ];
  }
  // The demonstration plate (validation/coldplate/plate_demo, geometry_import/run_import.ts).
  const spec = plateSpec({ kind: "plate", nCh: 10, wCh: 1, wFin: 1, hCh: 3, lCh: 50, base: 3, lid: 2, sideWall: 3, header: 6, ports: "U", metal: 0, lpm: 0.3, Tin: 25, power: 200, heaterLength: 30, resolution: 1 });
  const ref = parallelPlate(spec), T = 20e-3;
  const PX = 2 * 3e-3 + 2 * 6e-3 + 50e-3, PY = 2 * 3e-3 + 10e-3 + 9e-3;
  const plate: Box = [0, PX, T, T + PY, 0, 8e-3];
  const clip = (b: Box): Box | null => {
    const c: Box = [Math.max(b[0], plate[0]), Math.min(b[1], plate[1]), Math.max(b[2], plate[2]), Math.min(b[3], plate[3]), Math.max(b[4], plate[4]), Math.min(b[5], plate[5])];
    return c[1] > c[0] && c[3] > c[2] && c[5] > c[4] ? c : null;
  };
  const mm = (b: Box): Box => [b[0] * 1e3, b[1] * 1e3, (b[2] - T) * 1e3, (b[3] - T) * 1e3, b[4] * 1e3, b[5] * 1e3];
  const of = (m: number) => stl(ref.boxes.filter((b) => b.material === m).map((b) => clip(b.box)).filter((b): b is Box => !!b).map(mm).map(boxMesh));
  return [
    { name: "body", fileName: "plate_body.stl", data: of(0), role: "solid", material: 0 },
    { name: "coolant", fileName: "plate_coolant.stl", data: of(1), role: "coolant", material: FLUID },
    { name: "lid", fileName: "plate_lid.stl", data: of(2), role: "solid", material: 0 },
  ];
}

function options(model: "laminar" | "sst", log: (s: string) => void): ChtOptions {
  // SST as validated (BASELINE.md): time-stepped k-omega with a URANS average if it never settles.
  return { log, ...(model === "sst" ? { turbulence: { sstDt: 2e-3, sstAverage: 100 } } : {}) };
}

self.onmessage = async (ev: MessageEvent) => {
  const { id, type } = ev.data as { id: number; type: string };
  const log = (s: string) => post({ id, log: s });
  try {
    if (type === "init") {
      const d = await gpu(log);
      post({ id, result: { adapter: "WebGPU", maxBuffer: d.limits.maxStorageBufferBindingSize } });
    } else if (type === "example") {
      const files = example((ev.data as { name: "channels" | "pins" }).name);
      post({ id, result: files }, files.map((f) => f.data));
    } else if (type === "scan") {
      const q = ev.data as ImportProblem & { id: number };
      for (const p of q.parts) if (p.data) meshes.delete(p.key);
      const base = importBase(q);
      const sc = unitScale(q.units);
      const r = findPlateOpenings(base as Omit<ImportSpec, "ports" | "heaters">);
      const g = r.grid;
      post({ id, result: {
        openings: r.openings.map((o) => ({ side: o.side, area: o.area / (sc * sc), centroid: [o.centroid[0] / sc, o.centroid[1] / sc], rect: o.rect.map((x) => x / sc) })),
        box: [g.xf[0]! / sc, g.xf[g.nx]! / sc, g.yf[0]! / sc, g.yf[g.ny]! / sc, g.zf[0]! / sc, g.zf[g.nz]! / sc],
        cells: g.n, leaks: r.leaks,
      } });
    } else if (type === "solve") {
      const { problem: q, model } = ev.data as { problem: PlateProblem | ImportProblem; model: "laminar" | "sst" };
      const t0 = performance.now();
      const d = await gpu(log);
      let res: SolveResult;
      if (q.kind === "plate") {
        const p = parallelPlate(plateSpec(q));
        log(`grid ${p.grid.nx} x ${p.grid.ny} x ${p.grid.nz} = ${p.grid.n} cells`);
        const r = await solveChtGpu(d, p, options(model, log));
        const m = plateMetrics(p, r.flow.vel, r.flow.p, r.T);
        const mean = m.channelFlow.reduce((a, b) => a + b, 0) / m.channelFlow.length;
        const g = p.grid;
        // Plate footprint: everything but the port tubes.
        const xs: [number, number] = [Infinity, -Infinity];
        for (const b of p.boxes) { xs[0] = Math.min(xs[0], b.box[0]); xs[1] = Math.max(xs[1], b.box[1]); }
        res = {
          cells: g.n, seconds: (performance.now() - t0) / 1e3, couplings: r.couplings, unsteady: r.unsteady, closure: r.audit.closure,
          dp: m.dp, heaterMax: m.heaterMax - 273.15, heaterMean: m.heaterMean - 273.15, resistance: m.resistance, outletBulk: m.outletBulk - 273.15,
          power: p.power, flowRate: p.spec.flowRate, channelFlow: m.channelFlow.map((x) => x / mean), maldistribution: m.maldistribution,
          xf: Float64Array.from(g.xf), yf: Float64Array.from(g.yf),
          slices: slices(p, r.flow.vel, r.T, "z-", xs[0]!, xs[1]!, -Infinity, Infinity),
        };
      } else {
        const sc = unitScale(q.units);
        const p = importPlate({
          ...importBase(q),
          ports: q.ports.map((pt) => ({ name: pt.name, side: pt.side, near: pt.near, kind: pt.kind, extend: q.stub * 1e-3, ...(pt.kind === "inlet" ? { flowRate: (pt.lpm! * 1e-3) / 60 } : {}) })),
          heaters: q.heaters.map((h) => ({ side: h.side, rect: h.rect, power: h.power })),
        });
        const g = p.grid;
        log(`grid ${g.nx} x ${g.ny} x ${g.nz} = ${g.n} cells; leaks ${JSON.stringify(p.diagnostics.leaks)}; cut-cell wall links ${p.diagnostics.wallLinks?.cut ?? 0}`);
        const bb = bluffBodies(g, (c) => p.mat[c] === p.fluidMaterial);
        if (bb.count) log(`rounded obstacles: ${bb.count} cross-sections, median ${bb.medianCells.toFixed(1)} cells across`);
        const r = await solveChtGpu(d, p, options(model, log));
        const m = importedMetrics(p, r.flow.vel, r.flow.p, r.T);
        void sc;
        res = {
          cells: g.n, seconds: (performance.now() - t0) / 1e3, couplings: r.couplings, unsteady: r.unsteady, closure: r.audit.closure,
          ...(bb.count ? { bluff: { count: bb.count, medianCells: bb.medianCells } } : {}),
          dp: m.dp, heaterMax: m.heaterMax - 273.15, heaterMean: m.heaterMean - 273.15, resistance: m.resistance, outletBulk: m.outletBulk - 273.15,
          power: p.power, flowRate: p.flowRate,
          xf: Float64Array.from(g.xf), yf: Float64Array.from(g.yf),
          slices: slices(p, r.flow.vel, r.T, q.heaters[0]?.side ?? "z-", p.box[0], p.box[1], p.box[2], p.box[3]),
        };
      }
      post({ id, result: res }, [res.xf.buffer, res.yf.buffer, ...res.slices.map((s) => s.data.buffer)]);
    } else throw new Error(`unknown request ${type}`);
  } catch (e) {
    post({ id, error: e instanceof Error ? `${e.message}` : String(e) });
  }
};
