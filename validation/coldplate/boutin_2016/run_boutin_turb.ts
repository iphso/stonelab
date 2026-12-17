// Rung 15: Boutin et al. 2016 at 1.8 L/min (inlet-tube Re 8500). Usage:
//   npx vite-node run_boutin_turb.ts <mode: steady|settle|sst> <scale> [dt]
// steady: laminar steady SIMPLEC; settle: laminar pseudo-transient (implicit Euler steps of dt, then
// steady finish); sst: k-omega SST, SST updates alternating with pseudo-transient flow steps (GPU
// k-omega update; env CPUSST=1 for the CPU one, FORM=omega for the omega-form equation instead of g).
import { readFileSync } from "node:fs";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { boutinCase, channelFractions } from "../../../packages/physics/src/coldplate/cases/boutin2016";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";
import { SstModel } from "../../../packages/physics/src/coldplate/rans";
import { GpuSst } from "../../../packages/physics/src/coldplate/gpuSst";
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const mode = process.argv[2] ?? "sst", scale = Number(process.argv[3] ?? 1), dt = Number(process.argv[4] ?? 2e-4);
const p = boutinCase({ lpm: 1.8, scale, fullDepth: process.env.FULL === "1" });
const flow = new FlowSolver(p);
const t0 = performance.now();
const gs = new GpuSimplec(device, flow, {});
const log = process.env.LOG ? console.log : undefined;
let info = "";
let avgSig: number[] | undefined;
if (mode === "steady") {
  const r = await gs.solve({ tol: 1e-6, maxOuter: 6000, log });
  info = `outer ${r.outer} conv ${r.converged} floor ${r.floor}`;
} else if (mode === "settle") {
  const r = await gs.settle({ dt, change: 1e-5, maxSteps: Number(process.env.STEPS ?? 3000), tol: 1e-6, maxOuter: 3000, log });
  info = `${r.steps} steps, steady finish outer ${r.outer} conv ${r.converged}`;
} else if (mode === "avg") {
  // Laminar, time-accurate: spin up, then average the velocity over Tavg (env SPIN, AVG seconds).
  gs.setDt(dt);
  const nSpin = Math.round(Number(process.env.SPIN ?? 0.3) / dt), nAvg = Math.round(Number(process.env.AVG ?? 0.3) / dt);
  const sum = flow.vel.map((v) => new Float64Array(v.length));
  let ns = 0, unconv = 0;
  const snaps: number[][] = [];
  for (let s = 0; s < nSpin + nAvg; s++) {
    const r = await gs.step({ tol: 1e-5, maxOuter: 40 });
    if (!r.converged) unconv++;
    if (s >= nSpin && (s - nSpin) % 10 === 0) {
      await gs.download();
      flow.vel.forEach((v, a) => { for (let f = 0; f < v.length; f++) sum[a]![f] += v[f]!; });
      ns++;
      if (ns % 10 === 0) snaps.push(channelFractions(p, flow.vel[0]!));
    }
  }
  flow.vel.forEach((v, a) => { for (let f = 0; f < v.length; f++) v[f] = sum[a]![f]! / ns; });
  gs.upload();
  const sd = snaps[0]!.map((_, k) => { const m = snaps.reduce((a, r) => a + r[k]!, 0) / snaps.length; return Math.sqrt(snaps.reduce((a, r) => a + (r[k]! - m) ** 2, 0) / snaps.length); });
  info = `${nSpin}+${nAvg} steps of ${dt} s (${unconv} unconverged), ${ns} samples; snapshot sd ${sd.map((v) => v.toFixed(2)).join(" ")}`;
} else {
  const sst = new SstModel(flow, { intensity: 0.05, katoLaunder: process.env.KL === "1", omegaForm: process.env.FORM === "omega" ? "omega" : "g", ...(process.env.WF === "k" ? { wallFunction: "k" as const } : {}) });
  sst.applyNearWall(); // mu_eff from the initial (inflow) eddy viscosity
  gs.setMu(flow.mu);
  const gsst = process.env.CPUSST === "1" ? null : await GpuSst.create(device, gs, sst);
  const sstUpdate = async () => {
    if (gsst) return gsst.update();
    await gs.download();
    const r = sst.update();
    gs.setMu(flow.mu);
    return r;
  };
  // Pseudo-transient RANS: `every` implicit steps per SST update until nu_t settles, then steady finish.
  gs.setDt(dt);
  const every = Number(process.env.EVERY ?? 5);
  let su = { dNut: Infinity, nutMax: 0 }, n = 0;
  for (; n < Number(process.env.SST ?? 600); n++) {
    for (let s = 0; s < every; s++) await gs.step({ tol: 1e-5, maxOuter: 30 });
    su = await sstUpdate();
    if (n % 25 === 0) console.log(`SST ${n}: nut max ${(su.nutMax / 1.005e-6).toFixed(1)} nu, change ${su.dNut.toExponential(1)}, ${((performance.now() - t0) / 1e3).toFixed(0)} s`);
    if (su.dNut < 1e-4) break;
  }
  const nAvg = Number(process.env.URANS_AVG ?? 0);
  if (nAvg > 0) {
    // URANS: keep time-stepping (dt is physical) and average the split over nAvg more SST updates.
    const acc = new Array(p.channels.length).fill(0), acc2 = new Array(p.channels.length).fill(0);
    for (let m = 0; m < nAvg; m++) {
      for (let s = 0; s < every; s++) await gs.step({ tol: 1e-5, maxOuter: 30 });
      await gs.download();
      const f = channelFractions(p, flow.vel[0]!);
      f.forEach((v, i) => { acc[i] += v; acc2[i] += v * v; });
      su = await sstUpdate();
    }
    avgSig = acc.map((v) => v / nAvg);
    const sd = acc2.map((v, i) => Math.sqrt(Math.max(0, v / nAvg - avgSig![i]! ** 2)));
    info = `${n} SST updates + URANS average over ${nAvg} updates (${(nAvg * every * dt).toFixed(2)} s physical); snapshot sd ${sd.map((v) => v.toFixed(2)).join(" ")}`;
  } else {
    if (gsst) await gsst.download();
    gs.setDt(0);
    const r = await gs.solve({ tol: 1e-6, maxOuter: 3000, log });
    info = `${n} SST updates (change ${su.dNut.toExponential(1)}, nut max ${(su.nutMax / 1.005e-6).toFixed(0)} nu), steady finish outer ${r.outer} conv ${r.converged} floor ${r.floor}`;
  }
}
if (mode !== "avg" && !avgSig) await gs.download();
const sig = avgSig ?? channelFractions(p, flow.vel[0]!);
const data = JSON.parse(readFileSync(new URL("./fig6b.json", import.meta.url), "utf8")) as { piv: number[]; authors_cfd: number[] };
const rms = (a: number[], b: number[]) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]!) ** 2, 0) / a.length);
console.log(`Boutin 1.8 L/min, ${mode}, scale ${scale}: ${p.grid.n} cells; ${info}; ${((performance.now() - t0) / 1e3).toFixed(1)} s`);
console.log(`sigma  ${sig.map((v) => v.toFixed(3)).join(" ")}`);
console.log(`PIV    ${data.piv.map((v) => v.toFixed(3)).join(" ")}`);
console.log(`E      ${sig.map((v, i) => (v - data.piv[i]!).toFixed(3)).join(" ")}`);
console.log(`RMS vs PIV ${rms(sig, data.piv).toFixed(3)} (authors' k-epsilon ${rms(data.authors_cfd, data.piv).toFixed(3)})`);
process.exit(0);
