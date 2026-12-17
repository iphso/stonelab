// Breaks parts with weld strength from the print's thermal history (weld.ts) instead of one number.
// PART=hook PROG=0 NOZZLE=190,210,230 FAN=0,1 SPEED=50 MELT=setpoint,zhang21,badarinath22,hutchinson24 HEAL=pla|hips npx vitest run --config vitest.scripts.config.ts scripts/heal-run.test.ts
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { reconstruct } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakField, breakModel, PLA_BREAK } from "@stonelab/physics/manufacturing/fdm/failure";
import { solveThermalGpu } from "@stonelab/physics/manufacturing/fdm/gpuThermal";
import { healField, HIPS_HEAL, PLA_HEAL } from "@stonelab/physics/manufacturing/fdm/weld";
import { MELT_MODELS } from "@stonelab/physics/manufacturing/fdm/melt";
import { GpuFracture } from "@stonelab/physics/solid/gpuFracture";
import { PARTS, PROGRAMS, gcode, gripFor, padFor, LAYER } from "../src/break/parts";

const list = (k: string, d: string) => (process.env[k] ?? d).split(",").map(Number);
it("heals and breaks", async () => {
  await selectNvidiaGpu("auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { console.log(e.message); } });
  const p = PARTS.find((q) => q.id === (process.env.PART ?? "hook"))!, base = PROGRAMS[p.id]![Number(process.env.PROG ?? 0)]!;
  const Tinf = Number(process.env.TINF ?? 25), dt = Number(process.env.DT ?? 1);
  const breakOnce = async (f: ReturnType<typeof breakField>) => {
    const s = new GpuFracture(device, breakModel(f, gripFor(p, base.pose, f.h[0]), padFor(p, base.pose)), { speed: p.speed, ramp: 0.5, damping: 1 });
    let peak = 0; while (s.travel < p.stop && s.steps < 400000) { for (let i = 0; i < 4; i++) s.step(128); const q = (await s.read())!; peak = Math.max(peak, q.held); if (q.held < 0.2 * peak && s.travel > 1) break; }
    const st = await s.states(); const dam = [0, 0, 0]; for (let e = 0; e < s.nE; e++) for (let d = 0; d < 3; d++) if (st[4 * e + d]! > 3) dam[d]!++;
    s.destroy(); return { peak, dam };
  };
  const H0 = process.env.HEAL === "hips" ? HIPS_HEAL : PLA_HEAL, melts = (process.env.MELT ?? "setpoint").split(","), scale = list("TREF_SCALE", melts.map(() => 1).join(","));
  // TREF_SCALE: t_r,ref per melt model, relative (the calibration absorbs the deposit convention: validation/fdm/coogan_melt_posthoc.py)
  for (const [mi, melt] of melts.entries()) for (const H of [{ ...H0, tRef: H0.tRef * scale[mi]! }]) for (const speed of list("SPEED", "50")) for (const fan of list("FAN", "1")) for (const nozzleT of list("NOZZLE", "210")) {
    const g = { ...base, o: { ...base.o, nozzleT, fan, speed } };
    let t = performance.now();
    const r = reconstruct(gcode(p, g), { h: LAYER * 1e-3, material: { name: "PLA", E: 3e9, nu: 0.35, density: 1240 }, beads: { nozzleT }, melt: MELT_MODELS[melt]! });
    const tRec = (performance.now() - t) / 1e3; t = performance.now();
    const hconv = 10 + 40 * fan; // W/m^2/K: still air, and a part fan at full (assumed, see docs/manufacturing.md)
    const th = await solveThermalGpu(device, r.deposit, { material: { k: H.k, rho: H.rho, cp: H.cp, emissivity: H.emissivity }, Tinf, h: hconv, bed: { T: 60, hc: 500 }, dt, tEnd: Math.ceil(r.duration / dt) * dt + dt });
    const tTh = (performance.now() - t) / 1e3; t = performance.now();
    const tH0 = performance.now();
    const heal = healField(r.deposit, th, H, { h: LAYER * 1e-3, Tinf, hconv });
    const tHeal = (performance.now() - tH0) / 1e3;
    const vals = [...heal.layer].filter((_, c) => r.deposit.phi[c]! > 0 && !Number.isNaN(th.landing[2][c]!));
    const q = (a: number[], f: number) => a.sort((x, y) => x - y)[Math.floor(f * (a.length - 1))]!;
    const fixed = await breakOnce(breakField(r.deposit, { ...PLA_BREAK, weld: 0.6 }, { plane: 2 }));
    const healed = await breakOnce(breakField(r.deposit, { ...PLA_BREAK, weld: 0.9 }, { plane: 2, heal }));
    console.log(`${p.id} | ${g.name} | ${H.name} melt ${melt} nozzle ${nozzleT} (deposit median ${[...r.deposit.T].filter((x) => x > 0).sort((a, b) => a - b)[Math.floor([...r.deposit.T].filter((x) => x > 0).length / 2)]!.toFixed(0)} C) fan ${fan} speed ${speed}: print ${(r.duration / 60).toFixed(1)} min, reconstruct ${tRec.toFixed(1)} s, thermal ${tTh.toFixed(2)} s (${th.steps} steps), healField ${tHeal.toFixed(1)} s, heal+breaks ${((performance.now() - t) / 1e3).toFixed(1)} s
   layer welds: n ${vals.length}, D 5% ${q(vals, 0.05).toFixed(2)} median ${q(vals, 0.5).toFixed(2)} min ${vals.reduce((a, b) => Math.min(a, b), 1).toFixed(2)}; landing T median ${q([...th.landing[2]].filter((x) => !Number.isNaN(x)), 0.5).toFixed(0)} C
   weld 0.6 fixed: ${fixed.peak.toFixed(0)} N (cracked bead/weld/layer ${fixed.dam})   weld 0.9 x healing: ${healed.peak.toFixed(0)} N (${healed.dam})`);
  }
}, 3600000);
