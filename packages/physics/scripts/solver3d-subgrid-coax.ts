// Sub-grid corona gate (docs/solver3d.md, "EHD as built"): the sub-grid Kaptsov model on an UNRESOLVED wire in a grounded
// tube against the exact coaxial Kaptsov solution (stonelab.ehd.coaxial_kaptsov; coronaRef.ts).
//   vite-node scripts/solver3d-subgrid-coax.ts -- <N> <V/V_on,...> [gpu] [a_mm] [probe_mm] [emitW]
// The wire (a = 0.25 mm default) is a fraction of a cell; its resolved field is calibrated per segment
// against the grid's own Laplace solve and the exact Laplace surface field 1/(a ln(R/a)) per volt, as the
// disc edge is against the axisymmetric solver.
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { coaxialKaptsov, peekOnsetField } from "../src/solver3d/coronaRef.js";
import { buildElectrostatics, rodElectrode, tubeElectrode } from "../src/solver3d/electrostatics.js";
import type { GridGeom } from "../src/solver3d/geometry.js";
import { discEdgeProbes, IonCorona } from "../src/solver3d/ions.js";

const [nArg = "128", vArg = "1.1,1.3,1.6", gpuArg = "1", aArg = "0.25", pArg = "3", wArg = "2"] = process.argv.slice(2);
await selectNvidiaGpu(gpuArg);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => console.log("ERR", e.message) });

const N = Number(nArg);
const R = 0.1, a = Number(aArg) * 1e-3, mu = 2e-4;
const Eon = peekOnsetField(a);
const Von = Eon * a * Math.log(R / a);
const h = (2 * R) / (N - 6);
const nz = 4;
// The axis on a cell centre: a wire thinner than half a cell must cut that cell's six links, or no link
// crosses it at all.
const g: GridGeom = { nx: N, ny: N, nz, h, hz: h, origin: [-(0.5 * N + 0.5) * h, -(0.5 * N + 0.5) * h, 0] };
const sys = buildElectrostatics(g, [rodElectrode(a, 1), tubeElectrode(R, 0)]);
const NSEG = 16;
const segOfAngle = (th: number) => Math.min(NSEG - 1, Math.floor(((th + Math.PI) / (2 * Math.PI)) * NSEG));
// Probes on every z layer (the wire is uniform in z): average the per-layer functionals.
const probeD = Math.max(Number(pArg) * 1e-3, 2 * h);
const probes = new Map<number, { cells: number[]; weights: number[] }>();
for (let k = 0; k < nz; k++) {
  for (const [q, p] of discEdgeProbes(sys, (k + 0.5) * h, a, probeD, segOfAngle)) {
    if (!probes.has(q)) probes.set(q, { cells: [], weights: [] });
    probes.get(q)!.cells.push(...p.cells);
    probes.get(q)!.weights.push(...p.weights.map((w) => w / nz));
  }
}
// Emission volume: gas cells with r < a + w h (all layers).
const emitW = Number(wArg);
const emitCells = new Map<number, { cells: number[]; weights: number[] }>();
for (let k = 0; k < nz; k++) for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
  const x = g.origin[0] + (i + 0.5) * h, y = g.origin[1] + (j + 0.5) * h;
  const r = Math.hypot(x, y);
  const c = i + N * (j + N * k);
  if (r >= a + emitW * h || !sys.gas[c]) continue;
  const q = segOfAngle(Math.atan2(y, x));
  if (!emitCells.has(q)) emitCells.set(q, { cells: [], weights: [] });
  emitCells.get(q)!.cells.push(c);
  emitCells.get(q)!.weights.push(1);
}
const ions = new IonCorona(device, sys, {
  mobility: mu, polarity: 1,
  // E2_MODE=gauss: calibrate on the segment's own charge instead of the probe; emitW 0: inject through the cut links.
  emitters: [{
    electrode: 0, onsetField: Eon, segments: NSEG, segmentOf: (x: number, y: number) => segOfAngle(Math.atan2(y, x)),
    subgrid: { laplaceEdgeField: 1 / (a * Math.log(R / a)), probes, measure: (process.env.E2_MODE ?? "probe") as "probe" | "gauss", emitCells: emitW > 0 ? emitCells : undefined },
  }],
});
const sweeps = Math.ceil(1.5 * (R / h));
const Lz = nz * h;
let first = true;
for (const f of vArg.split(",").map(Number)) {
  const V = f * Von;
  ions.setPotentialScale(V);
  const res = await ions.solve({ sweeps, poissonIters: 40, tol: 2e-4, maxOuter: 4000, warm: !first });
  first = false;
  const ex = coaxialKaptsov(V, a, R, Eon, mu);
  const tube = res.segments.find((s) => s.electrode === 1)!;
  const IL = res.collected[1]! / Lz;
  console.log(JSON.stringify({
    N, h_mm: h * 1e3, a_mm: a * 1e3, cellsAcrossWire: (2 * a) / h, probe_mm: probeD * 1e3, emitW, VoverVon: f, V, converged: res.converged, outer: res.outer, ms: Math.round(res.ms),
    IL, IL_exact: ex.IL, IL_err: IL / ex.IL - 1, wall_err: -tube.field / ex.field(R) - 1,
    balance: res.collected[1]! / res.emitted[0]! - 1,
  }));
}
ions.destroy();
process.exit(0);
