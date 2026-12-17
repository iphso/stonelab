// Rung 13: Qu & Mudawar (2002) heated microchannel heat sink, all six Fig. 7 cases against the
// digitized thermocouples (fig7.json). Usage: npx vite-node run_qm.ts [scale] [slot mm]
// (env CASES='[[226,100],...]' to run a subset). Prints E = S - D per thermocouple and the channel dp.
import { readFileSync } from "node:fs";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { sampleCells, solveChtGpu } from "../../../packages/physics/src/coldplate/cht";
import { QM, quMudawarCase } from "../../../packages/physics/src/coldplate/cases/quMudawar2002";

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const scale = Number(process.argv[2] ?? 1), slot = Number(process.argv[3] ?? 2);
const fig7 = JSON.parse(readFileSync(new URL("./fig7.json", import.meta.url), "utf8")) as { series: { qEff_Wcm2: number; Re: number; T_degC: number[] }[] };
const only = process.env.CASES ? (JSON.parse(process.env.CASES) as [number, number][]) : null;
const rows: string[] = [];
for (const d of fig7.series) {
  if (only && !only.some(([Re, q]) => Re === d.Re && q === d.qEff_Wcm2)) continue;
  const p = quMudawarCase({ Re: d.Re, qEff: d.qEff_Wcm2, slotTop: slot * 1e-3, scale });
  const t0 = performance.now();
  const r = await solveChtGpu(device, p, { flow: { tol: 1e-7 } });
  const tc = QM.tcX.map((x) => sampleCells(p.grid, r.T, x, QM.Ww + QM.Wch / 2, QM.tcZ) - 273.15);
  const g = p.grid;
  let a = 0, A = 0;
  for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const c = g.idx(0, j, k); if (p.mat[c] === 1) { a += r.flow.p[c]! * g.dy[j]! * g.dz[k]!; A += g.dy[j]! * g.dz[k]!; } }
  const E = tc.map((t, i) => t - d.T_degC[i]!);
  const Epct = E.map((e, i) => (100 * e) / (d.T_degC[i]! - 15));
  const row = `${String(d.qEff_Wcm2).padStart(3)} W/cm2 Re ${String(d.Re).padStart(4)} | TC ${tc.map((t) => t.toFixed(2)).join(" ")} | E ${E.map((e) => (e >= 0 ? "+" : "") + e.toFixed(1)).join(" ")} C (${Epct.map((e) => (e >= 0 ? "+" : "") + e.toFixed(0)).join(" ")}% of rise) | dp_ch ${(a / A / 1e5).toFixed(4)} bar | closure ${r.audit.closure.toExponential(1)} | ${g.n} cells ${((performance.now() - t0) / 1e3).toFixed(0)} s`;
  console.log(row);
  rows.push(row);
}
process.exit(0);
