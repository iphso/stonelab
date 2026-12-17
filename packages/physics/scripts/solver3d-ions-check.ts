// Ion transport gates (docs/solver3d.md, "EHD as built"): GPU corona ions with a resolved Kaptsov emitter against the
// exact coaxial corona (stonelab.ehd.coaxial_kaptsov).
//   vite-node scripts/solver3d-ions-check.ts -- coax <N> <V/V_on,...> [sweeps] [poissonIters] [gpu]
//   vite-node scripts/solver3d-ions-check.ts -- settings <N> <V/V_on,...>     (gate 3: iteration settings)
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { coaxialKaptsov, peekOnsetField } from "../src/solver3d/coronaRef.js";
import { buildElectrostatics, rodElectrode, tubeElectrode } from "../src/solver3d/electrostatics.js";
import type { GridGeom } from "../src/solver3d/geometry.js";
import { IonCorona } from "../src/solver3d/ions.js";

const [mode = "coax", nArg = "128", vArg = "1.2,1.5,2", swArg, piArg, gpuArg = "1"] = process.argv.slice(2);
await selectNvidiaGpu(gpuArg);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => console.log("ERR", e.message) });

if (mode === "coax") {
  const N = Number(nArg);
  const R = 0.1, a = 0.005, mu = 2e-4;
  const Eon = peekOnsetField(a);
  const Von = Eon * a * Math.log(R / a);
  const h = (2 * R) / (N - 6);
  const nz = 4;
  const g: GridGeom = { nx: N, ny: N, nz, h, hz: h, origin: [-0.5 * N * h, -0.5 * N * h, 0] };
  const sys = buildElectrostatics(g, [rodElectrode(a, 1), tubeElectrode(R, 0)]);
  const ions = new IonCorona(device, sys, { mobility: mu, polarity: 1, emitters: [{ electrode: 0, onsetField: Eon }] });
  const sweeps = Number(swArg ?? Math.ceil(1.5 * (R / h)));
  const pIters = Number(piArg ?? 40);
  const Lz = nz * h;
  for (const f of vArg.split(",").map(Number)) {
    const V = f * Von;
    ions.setPotentialScale(V);
    const res = await ions.solve({ sweeps, batch: 10, maxOuter: 3000, tol: 2e-4, poissonIters: pIters });
    const ex = coaxialKaptsov(V, a, R, Eon, mu);
    const tube = res.segments.find((s) => s.electrode === 1)!;
    const rod = res.segments.find((s) => s.electrode === 0)!;
    const areaErr = rod.area / (2 * Math.PI * a * Lz) - 1;
    const IL = res.collected[1]! / Lz;
    console.log(JSON.stringify({
      N, h_mm: h * 1e3, cellsAcrossRod: (2 * a) / h, VoverVon: f, V, converged: res.converged, outer: res.outer, ms: Math.round(res.ms), sweeps, pIters,
      IL, IL_exact: ex.IL, IL_err: ex.IL > 0 ? IL / ex.IL - 1 : IL,
      wallField: -tube.field, wallField_exact: ex.field(R), wall_err: -tube.field / ex.field(R) - 1,
      rodRatio: rod.ratio, areaErr, balance: res.emitted[0]! > 0 ? res.collected[1]! / res.emitted[0]! - 1 : 0,
      emitted: res.emitted[0], collected: res.collected,
    }));
  }
  ions.destroy();
} else if (mode === "settings") {
  // Gate 3: the converged current must not depend on the iteration settings (sweeps per outer
  // iteration, MGPCG iterations, tolerance, initial injection) or on a warm restart after a change.
  const N = Number(nArg);
  const R = 0.1, a = 0.005, mu = 2e-4;
  const Eon = peekOnsetField(a);
  const Von = Eon * a * Math.log(R / a);
  const h = (2 * R) / (N - 6);
  const g: GridGeom = { nx: N, ny: N, nz: 4, h, hz: h, origin: [-0.5 * N * h, -0.5 * N * h, 0] };
  const sys = buildElectrostatics(g, [rodElectrode(a, 1), tubeElectrode(R, 0)]);
  const ions = new IonCorona(device, sys, { mobility: mu, polarity: 1, emitters: [{ electrode: 0, onsetField: Eon }] });
  const base = Math.ceil(1.5 * (R / h));
  for (const f of vArg.split(",").map(Number)) {
    const V = f * Von;
    const ex = coaxialKaptsov(V, a, R, Eon, mu).IL * 4 * h;
    const runs: [string, Parameters<IonCorona["solve"]>[0]][] = [
      ["base", { sweeps: base, poissonIters: 40, tol: 2e-4 }],
      ["sweeps/4", { sweeps: Math.ceil(base / 4), poissonIters: 40, tol: 2e-4 }],
      ["sweeps*3", { sweeps: 3 * base, poissonIters: 40, tol: 2e-4 }],
      ["poisson 4 it", { sweeps: base, poissonIters: 4, tol: 2e-4 }],
      ["tol 1e-3", { sweeps: base, poissonIters: 40, tol: 1e-3 }],
      ["tol 5e-5", { sweeps: base, poissonIters: 40, tol: 5e-5 }],
      ["rhoS0 1e-9", { sweeps: base, poissonIters: 40, tol: 2e-4, rhoS0: 1e-9 }],
      ["rhoS0 1e-3", { sweeps: base, poissonIters: 40, tol: 2e-4, rhoS0: 1e-3 }],
    ];
    let I0 = NaN;
    for (const [name, o] of runs) {
      ions.setPotentialScale(V);
      const r = await ions.solve({ ...o, maxOuter: 4000 });
      const I = r.collected[1]!;
      if (name === "base") I0 = I;
      console.log(JSON.stringify({ VoverVon: f, run: name, converged: r.converged, outer: r.outer, ms: Math.round(r.ms), I_vs_base: I / I0 - 1, I_vs_exact: I / ex - 1, balance: r.collected[1]! / r.emitted[0]! - 1 }));
    }
    // warm restart: move to 1.05 V, converge, come back, converge warm (the flow-coupled use: ions
    // re-converged every k flow steps from the previous state)
    ions.setPotentialScale(1.05 * V);
    await ions.solve({ sweeps: base, poissonIters: 40, tol: 2e-4, warm: true, maxOuter: 4000 });
    ions.setPotentialScale(V);
    const w = await ions.solve({ sweeps: base, poissonIters: 40, tol: 2e-4, warm: true, maxOuter: 4000 });
    console.log(JSON.stringify({ VoverVon: f, run: "warm from 1.05V", converged: w.converged, outer: w.outer, ms: Math.round(w.ms), I_vs_base: w.collected[1]! / I0 - 1 }));
  }
  ions.destroy();
}
process.exit(0);
