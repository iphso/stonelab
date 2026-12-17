// The part-scale print thermal solve on a print part: CPU reference (GPU=0) or GPU, timed; REF compares the GPU's
// landing temperatures with a saved CPU run (OUT).
// PART=hook DT=1 [GPU=1] [OUT=cpu.json | REF=cpu.json] npx vitest run scripts/thermal-prof.test.ts
import { it } from "vitest";
import { readFileSync, writeFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { reconstruct } from "@stonelab/physics/manufacturing/fdm/compare";
import { solveThermal } from "@stonelab/physics/manufacturing/fdm/thermal";
import { solveThermalGpu } from "@stonelab/physics/manufacturing/fdm/gpuThermal";
import { PLA_HEAL } from "@stonelab/physics/manufacturing/fdm/weld";
import { PARTS, PROGRAMS, gcode, LAYER } from "../src/break/parts";

it("profiles thermal", async () => {
  const p = PARTS.find((q) => q.id === (process.env.PART ?? "hook"))!, g = PROGRAMS[p.id]![Number(process.env.PROG ?? 0)]!;
  const dt = Number(process.env.DT ?? 1), gpu = process.env.GPU === "1";
  let t = performance.now();
  const r = reconstruct(gcode(p, g), { h: LAYER * 1e-3, material: { name: "PLA", E: 3e9, nu: 0.35, density: 1240 }, beads: { nozzleT: 210 } });
  const { nx, ny, nz } = r.deposit.grid;
  let filled = 0; for (const v of r.deposit.phi) if (v > 1e-6) filled++;
  console.log(`reconstruct ${((performance.now() - t) / 1e3).toFixed(1)} s; grid ${nx}x${ny}x${nz} = ${nx * ny * nz}, filled ${filled}, print ${r.duration.toFixed(0)} s`);
  const o = { material: { k: PLA_HEAL.k, rho: PLA_HEAL.rho, cp: PLA_HEAL.cp, emissivity: PLA_HEAL.emissivity }, Tinf: 25, h: 50, bed: { T: 60, hc: 500 }, dt, tEnd: Math.ceil(r.duration / dt) * dt + dt, ...(process.env.TOL ? { tol: Number(process.env.TOL) } : {}) };
  let th: { T: Float64Array; landing: Float64Array[]; steps: number };
  if (gpu) {
    await selectNvidiaGpu("auto", 2048); await installNodeWebGpu();
    const { device } = await requestComputeDevice({ onUncapturedError: (e) => { console.log(e.message); } });
    for (let rep = 0; rep < Number(process.env.REPS ?? 1); rep++) {
      t = performance.now();
      const s = await solveThermalGpu(device, r.deposit, o);
      console.log(`gpu thermal ${((performance.now() - t) / 1e3).toFixed(2)} s, ${s.steps} steps, rho ${s.rho.toFixed(3)}, ${s.iterations} iterations a step, ${s.dispatches} dispatches`);
      th = s;
    }
  } else {
    t = performance.now();
    th = solveThermal(r.deposit, o);
    console.log(`cpu thermal ${((performance.now() - t) / 1e3).toFixed(1)} s, ${th.steps} steps`);
  }
  const pack = (a: Float64Array) => [...a].map((x) => (Number.isNaN(x) ? null : +x.toFixed(3)));
  if (process.env.OUT) writeFileSync(process.env.OUT, JSON.stringify({ landing: th!.landing.map(pack), T: pack(th!.T) }));
  if (process.env.REF) {
    const ref = JSON.parse(readFileSync(process.env.REF, "utf8")) as { landing: (number | null)[] | (number | null)[][]; T: number[] };
    const L = Array.isArray(ref.landing[0]) ? (ref.landing as (number | null)[][]) : [null, null, ref.landing as (number | null)[]];
    L.forEach((Lr, a) => {
      if (!Lr) return;
      let m = 0, sum = 0, cnt = 0, mism = 0;
      Lr.forEach((v, c) => { const w = th!.landing[a]![c]!; if ((v === null) !== Number.isNaN(w)) { mism++; return; } if (v === null) return; const e = Math.abs(v - w); m = Math.max(m, e); sum += e; cnt++; });
      console.log(`landing axis ${a}: ${cnt} faces, ${mism} present in one only, max |diff| ${m.toFixed(4)} K, mean ${(sum / cnt).toFixed(5)} K`);
    });
    let m = 0; ref.T.forEach((v, c) => { m = Math.max(m, Math.abs(v - th!.T[c]!)); });
    console.log(`final T max |diff| ${m.toFixed(4)} K`);
  }
}, 3600000);
