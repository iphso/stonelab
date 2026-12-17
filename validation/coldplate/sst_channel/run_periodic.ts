// The developed SST channel of this rung on ONE periodic streamwise cell (FlowProblem.periodic +
// drive at the bulk mass flow), CPU: the same quantities as run_channel.ts's 240 h developing run
// (607 s on the GPU), against the Python developed 1-D model on the same 60 wall-normal faces.
// Usage: npx vite-node run_periodic.ts [Re] [ny] [beta]   FORM=omega|g (default omega, the Python model's)
//   GPU=1: GPU SIMPLEC + GPU k-omega (gpuSimplec.ts, gpuSst.ts)
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { SstModel } from "../../../packages/physics/src/coldplate/rans";
import { Grid3, axisFaces, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
const Re = Number(process.argv[2] ?? 20000), ny = Number(process.argv[3] ?? 60), beta = Number(process.argv[4] ?? 1.08);
const h = 0.01, U = 1, rho = 1000, nu = (U * 2 * h) / Re, mu = rho * nu, nx = 4;
const grid = new Grid3(axisFaces([{ length: 2 * h, n: nx }]), axisFaces([{ length: h, n: ny, cluster: "start", beta }]), uniformFaces(0, 0.1 * h, 1));
const flow = new FlowSolver({
  grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu,
  boundaries: [{ name: "centre", side: "y+", kind: "symmetry" }, { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
  periodic: [true, false, false], drive: { axis: 0, massFlow: rho * U * h * 0.1 * h },
});
const sst = new SstModel(flow, { intensity: 0.05, length: 0.1 * h, wallFunction: process.env.WF !== "0", omegaForm: (process.env.FORM ?? "omega") === "omega" ? "omega" : "g" });
sst.applyNearWall();
const t0 = performance.now();
let it = 0;
let gpu: { gs: import("../../../packages/physics/src/coldplate/gpuSimplec").GpuSimplec; gsst: import("../../../packages/physics/src/coldplate/gpuSst").GpuSst } | null = null;
if (process.env.GPU === "1") {
  const { requestComputeDevice } = await import("webgpu-compute-kit");
  const { installNodeWebGpu, selectNvidiaGpu } = await import("webgpu-compute-kit/node-gpu");
  const { GpuSimplec } = await import("../../../packages/physics/src/coldplate/gpuSimplec");
  const { GpuSst } = await import("../../../packages/physics/src/coldplate/gpuSst");
  await selectNvidiaGpu("auto", 2048);
  await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
  const gs = new GpuSimplec(device, flow, { alphaU: 0.7 });
  gs.setMu(flow.mu);
  gpu = { gs, gsst: await GpuSst.create(device, gs, sst) };
}
for (; it < 3000; it++) {
  const fr = gpu ? await gpu.gs.solve({ tol: 1e-9, maxOuter: 20, stall: 100000, project: false }) : flow.solve({ tol: 1e-12, maxOuter: 20, alphaU: 0.7 });
  const su = gpu ? await gpu.gsst.update() : sst.update();
  if (gpu && it % 50 === 0) await gpu.gs.download();
  const h0 = fr.history[fr.history.length - 1]!;
  if (it % 50 === 0) console.log(`it ${it}: mass ${h0[0].toExponential(1)} mom ${h0[1].toExponential(1)} nut max/nu ${(su.nutMax / nu).toFixed(1)} d ${su.dNut.toExponential(1)} gradP ${flow.gradP.toFixed(4)}`);
  if (gpu ? su.dNut < 1e-5 && h0[1] < 1e-6 : su.dNut < 1e-7 && h0[1] < 1e-8) break;
}
if (gpu) { await gpu.gsst.download(); await gpu.gs.solve({ tol: 1e-9, maxOuter: 300, stall: 100000 }); }
else flow.solve({ tol: 1e-12, maxOuter: 500, alphaU: 0.7 });
const Cf = (flow.gradP * h) / (0.5 * rho * U * U), CfDean = 0.073 * Re ** -0.25;
const uc = 0.5 * (flow.vel[0]![(nx + 1) * (ny - 1)]! + flow.vel[0]![1 + (nx + 1) * (ny - 1)]!);
const nutc = sst.nut[grid.idx(0, ny - 1, 0)]! / nu;
console.log(JSON.stringify({ Re, ny, beta, form: process.env.FORM ?? "omega", gpu: !!gpu, updates: it, s: +((performance.now() - t0) / 1e3).toFixed(1), Cf: +Cf.toExponential(4), CfPython: 5.408e-3, errPython: +((Cf / 5.408e-3 - 1) * 100).toFixed(2), CfDean: +CfDean.toExponential(4), UcUb: +uc.toFixed(4), nutcNu: +nutc.toFixed(1) }));
