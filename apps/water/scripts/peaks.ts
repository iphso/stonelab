// npm run peaks [-- dambreak@80:6 pool@96:4 ...] [--gpu=auto]
//
// Peak live particle counts over a run, against what the buffers are sized for: the narrow
// band's particles (vs its seeded count; BAND_HEADROOM) and the white-water ring's live slots
// (vs whitewaterCapacity). Each scene simulated from BENCH_SEED to the given time, sampled
// every 0.1-0.25 s.
import { readBuffers } from "webgpu-compute-kit";
import { advanceTo, BENCH_SEED, createSimulation } from "@stonelab/physics/liquid/setup";
import { estimateParticles } from "@stonelab/physics/liquid/seeding";
import { gridLayout, type SceneKey } from "@stonelab/physics/liquid/scene";
import { narrowBandWidth } from "@stonelab/physics/liquid/solver";
import { nodeDevice } from "./common.js";

const specs = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const device = await nodeDevice();
for (const spec of specs.length ? specs : ["dambreak@48:6", "dambreak@80:6"]) {
  const [name, res, secs] = spec.split(/[@:]/);
  const { scene, solver } = createSimulation(device, name as SceneKey, { res: res ? Number(res) : undefined, seed: BENCH_SEED });
  const grid = gridLayout(scene);
  const band = narrowBandWidth(scene, grid, solver.settings);
  const est = estimateParticles(scene, grid, band);
  const ww = solver.whitewater;
  let peak = 0, peakAt = 0, wwPeak = 0, wwPeakAt = 0;
  for (let t = 0.25; t <= Number(secs ?? 6) + 1e-9; t += 0.25) {
    await advanceTo(device, solver, t);
    await solver.syncParticleCount();
    if (solver.numParticles > peak) [peak, peakAt] = [solver.numParticles, t];
    if (ww) {
      const [pos] = await readBuffers(device, [{ buffer: ww.positions, byteLength: ww.capacity * 16 }]);
      let live = 0;
      for (let i = 3; i < pos!.length; i += 4) if (pos![i]! > 0) live++;
      if (live > wwPeak) [wwPeak, wwPeakAt] = [live, t];
    }
  }
  console.log(
    `${spec}: particles peak ${peak} at ${peakAt} s of capacity ${solver.capacity}` +
      (band > 0 ? ` (band ${band}: ${(peak / est.band).toFixed(2)}x the seeded ${Math.round(est.band)})` : "") +
      (ww ? `; white water peak ${wwPeak} at ${wwPeakAt} s of ring ${ww.capacity} (${((100 * wwPeak) / ww.capacity).toFixed(1)}%)` : ""),
  );
  solver.destroy();
}
process.exit(0);
