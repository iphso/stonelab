// Sensitivity of TCs and channel pressure drop to channel width, depth and flow rate (Qu & Mudawar 2002).
import { solveChtGpu, sampleCells } from "../../../packages/physics/src/coldplate/cht";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { QM, quMudawarCase } from "../../../packages/physics/src/coldplate/cases/quMudawar2002";
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const scale = Number(process.env.SCALE ?? 1);
const cases = JSON.parse(process.env.CASES ?? "[[226,100],[890,100],[1454,100],[864,200]]") as [number, number][];
const variants: [string, { Wch?: number; Hch?: number; flowScale?: number }][] = JSON.parse(process.env.VARIANTS ?? "null") ?? [
  ["nominal", {}],
  ["Wch+23um", { Wch: QM.Wch * 1.1 }],
  ["Hch+36um", { Hch: QM.Hch * 1.05 }],
  ["Hch+71um", { Hch: QM.Hch * 1.1 }],
  ["Q-4%", { flowScale: 0.96 }],
  ["Q+4%", { flowScale: 1.04 }],
];
for (const [Re, q] of cases)
  for (const [name, geom] of variants) {
    const p = quMudawarCase({ Re, qEff: q, slotTop: 2e-3, scale, geom });
    const t0 = performance.now();
    const r = await solveChtGpu(device, p, { flow: { tol: 1e-7 } });
    const Hw2 = QM.Hw2 + QM.Hch - (geom.Hch ?? QM.Hch);
    const tc = QM.tcX.map((x) => sampleCells(p.grid, r.T, x, p.grid.yf[p.grid.ny]! / 2, QM.tcZ) - 273.15);
    const g = p.grid;
    let a = 0, A = 0;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const c = g.idx(0, j, k); if (p.mat[c] === 1) { a += r.flow.p[c]! * g.dy[j]! * g.dz[k]!; A += g.dy[j]! * g.dz[k]!; } }
    const dp = a / A, kin = 999.1 * p.uIn ** 2; // rho u_in^2 = contraction + expansion with K ~ 1 (paper Eqs. 19-22, plenum velocities neglected)
    console.log(`${Re}/${q} ${name.padEnd(9)} TC ${tc.map((t) => t.toFixed(2)).join(" ")} | dp_ch ${(dp / 1e5).toFixed(4)} dp_ch+rho u^2 ${((dp + kin) / 1e5).toFixed(4)} bar | uIn ${p.uIn.toFixed(3)} Hw2 ${(Hw2 * 1e3).toFixed(3)} | ${((performance.now() - t0) / 1e3).toFixed(0)} s`);
  }
process.exit(0);
