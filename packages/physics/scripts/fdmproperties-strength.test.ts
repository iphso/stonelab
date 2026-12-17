// Strength predictions for the FDMProperties coupons, from G-code, over a ladder of weld strengths.
// Written before any breaking stress was read. GCODE=<dir> OUT=<json> npx vitest run scripts/fdmproperties-strength.test.ts
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { parseGcode } from "../src/manufacturing/fdm/gcode";
import { plan } from "../src/manufacturing/fdm/motion";
import { extractBeads } from "../src/manufacturing/fdm/beads";
import { deposit, gridFor } from "../src/manufacturing/fdm/deposit";
import { breakField, breakModel, type BreakMaterial } from "../src/manufacturing/fdm/failure";
import { GpuFracture } from "../src/solid/gpuFracture";

const CASES = [["A", "0degASTM", 0.4], ["D", "10degASTM", 0.4], ["G", "90degASTM", 0.4], ["N45", "45deg", 0.36], ["N60", "60deg", 0.36], ["N90", "90deg", 0.36]] as const;
const ABS: BreakMaterial = { name: "ABS", E: 2000, nu: 0.35, density: 1.04e-3, strength: 35, Gc: 3, weld: 1, weldGc: 1, shear: 1 / Math.sqrt(3) };
it("predicts", async () => {
  await selectNvidiaGpu("auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const rows = [];
  for (const [id, file, h] of CASES) {
    const g = parseGcode(readFileSync(`${process.env.GCODE}/${file}.gcode`, "utf8")), p = plan(g), b = extractBeads(g, p.timed, p.duration, { filamentDiameter: 1.79, flow: 1.265, nozzleT: 210 }), d = deposit(b, gridFor(b, h * 1e-3), { sub: 4 });
    const peaks: Record<string, number> = {}; let rho = 0, area = 0;
    for (const weld of [0.2, 0.35, 0.5, 0.65, 0.8, 1]) {
      const f = breakField(d, { ...ABS, weld }, { plane: 1 }), ny = f.ny * f.h[1], c = f.origin[1] + ny / 2, H = f.h[1];
      // Central 40 mm, all components held over 2 mm at each end, 3 mm of unbreakable pad.
      const lo = c - 20, hi = c + 20; let x0 = Infinity, x1 = -Infinity, s = 0, n = 0;
      for (let q = 0; q < f.mat.length; q++) { const j = Math.floor(q / f.nx) % f.ny, i = q % f.nx, y = f.origin[1] + H * (j + 0.5); if (y < lo || y > hi) f.mat[q] = -1; else if (f.mat[q]! >= 0) { x0 = Math.min(x0, i); x1 = Math.max(x1, i + 1); if (i > 4 && i < f.nx - 6) { s += f.phi[q]!; n++; } } }
      rho = 1 - s / n; area = (x1 - x0) * f.h[0] * f.nz * f.h[2];
      const m = new GpuFracture(device, breakModel(f, (x) => (x[1] < lo + 2 ? [0, 0, 0] : x[1] > hi - 2 ? [0, 1, 0] : undefined), (x) => x[1] < lo + 3 || x[1] > hi - 3), { speed: 0.2, ramp: 1, damping: 1 });
      let peak = 0; while (m.travel < 3) { for (let k = 0; k < 4; k++) m.step(64); const q = (await m.read())!; peak = Math.max(peak, q.held); if (q.held < 0.3 * peak && m.travel > 0.2) break; }
      peaks[weld] = peak / area; m.destroy();
    }
    rows.push({ id, rho, area, peaks }); console.log(JSON.stringify(rows.at(-1)));
  }
  writeFileSync(process.env.OUT!, JSON.stringify(rows, null, 1));
}, 1800000);
