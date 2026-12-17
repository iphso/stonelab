// Demonstration plate (no reference data): 10 copper channels 1 x 3 x 50 mm, 6 mm headers, 200 W heater,
// Z/U/I ports. Usage: npx vite-node run_plate.ts <Z,U,I> <L/min> [scale]. env TURB=1 for k-omega SST
// (SSTDT, SSTTOL, SSTAVG, MAXSST, WF=0), TOLT, MAXC, TUBE (port stub, m; default 20 mm). A regression baseline for R, dp and maldistribution.
import { solveChtGpu, waterConductivity, waterViscosity } from "../../../packages/physics/src/coldplate/cht";
import { parallelPlate, plateMetrics, type PlateSpec } from "../../../packages/physics/src/coldplate/cases/parallelPlate";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const ports = (process.argv[2] ?? "Z,U,I").split(",") as PlateSpec["ports"][];
const lpm = Number(process.argv[3] ?? 1);
const scale = Number(process.argv[4] ?? 1);
for (const port of ports) {
  const wall = 3e-3;
  const spec: PlateSpec = {
    nCh: 10, wCh: 1e-3, wFin: 1e-3, hCh: 3e-3, lCh: 50e-3, base: 3e-3, lid: 2e-3, sideWall: 3e-3,
    header: { length: 6e-3 }, endWall: wall, ports: port, ...(process.env.TUBE ? { portTube: Number(process.env.TUBE) } : {}),
    metal: { name: "copper", k: 390 }, coolant: { name: "water", rho: 998, cp: 4182, k: waterConductivity, mu: waterViscosity },
    flowRate: (lpm * 1e-3) / 60, Tin: 298.15,
    heaters: [{ rect: [wall + 6e-3 + 10e-3, wall + 6e-3 + 40e-3, 0, 1], power: 200 }],
    cells: { ch: Math.round(6 * scale), fin: Math.round(3 * scale), x: Math.round(60 * scale), header: Math.round(10 * scale), base: Math.round(6 * scale), depth: Math.round(10 * scale), lid: Math.round(4 * scale) },
  };
  const p = parallelPlate(spec);
  const t0 = performance.now();
  const r = await solveChtGpu(device, p, { log: console.log, turbulence: process.env.TURB ? { ...(process.env.SSTDT ? { sstDt: Number(process.env.SSTDT) } : {}), ...(process.env.SSTTOL ? { sstTol: Number(process.env.SSTTOL) } : {}), ...(process.env.WF === "0" ? { wallFunction: false } : {}), ...(process.env.NW === "1" ? { nearWall: true } : {}), ...(process.env.THWF === "0" ? { thermalWallFunction: false } : {}), ...(process.env.MAXSST ? { maxSst: Number(process.env.MAXSST) } : {}), ...(process.env.SSTAVG ? { sstAverage: Number(process.env.SSTAVG) } : {}) } : undefined, ...(process.env.TOLT ? { tolT: Number(process.env.TOLT) } : {}), ...(process.env.MAXC ? { maxCoupling: Number(process.env.MAXC) } : {}) });
  const m = plateMetrics(p, r.flow.vel, r.flow.p, r.T);
  console.log(`${port} ${lpm} L/min, ${p.grid.nx}x${p.grid.ny}x${p.grid.nz} = ${p.grid.n}: ${((performance.now() - t0) / 1e3).toFixed(1)} s, ${r.couplings} couplings; dp ${(m.dp / 1e3).toFixed(2)} kPa; heater max ${(m.heaterMax - 273.15).toFixed(2)} mean ${(m.heaterMean - 273.15).toFixed(2)} C; R ${(m.resistance * 1e3).toFixed(1)} mK/W; outlet ${(m.outletBulk - 273.15).toFixed(2)} C; closure ${r.audit.closure.toExponential(1)}${r.unsteady ? (r.unsteady.fluctuation > 1e-3 ? `; UNSTEADY: time-averaged over ${r.unsteady.steps} steps, fluctuation ${r.unsteady.fluctuation.toExponential(1)} of max |u|` : `; steady state reached by time-stepping (${r.unsteady.steps} steps, fluctuation ${r.unsteady.fluctuation.toExponential(1)})`) : ""}`);
  console.log(`   channel flow / mean: ${m.channelFlow.map((q) => (q / (m.channelFlow.reduce((a, b) => a + b, 0) / m.channelFlow.length)).toFixed(3)).join(" ")}  (spread ${(m.maldistribution * 100).toFixed(1)}%)`);
}
process.exit(0);
