// CASE=shelf POSE=z WALLS=2 ANG=45,-45 ROUNDS=8 OUT=dir npx vitest run --root . scripts/design-loop.test.ts
import { writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { breakIt } from "../src/design/evaluate";
import { CASES, grow, topo } from "../src/design/cases";
import { judge, judgeSolid, reinforce, WELDS, type Round } from "../src/design/loop";
import type { Program } from "../src/break/parts";
it("loops", async () => {
  await selectNvidiaGpu("auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const E = process.env, k = CASES.find((c) => c.id === (E.CASE ?? "shelf"))!, pose = (E.POSE ?? "z") as "z", up = pose === "z" ? 2 : 1, prog: Program = { name: "", pose, o: { density: 1, walls: +(E.WALLS ?? 2), skins: 0, angles: (E.ANG ?? "45,-45").split(",").map(Number) } }, grams = 18, tag = E.TAG ?? "loop";
  const g = new GpuTopo(device, 3e-4), t = new TopoOpt(topo(k, { volume: 0.2, up, objective: "stiffness", weld: 0.6 }), g.solve), t0 = performance.now(), say = (r: Round) => console.log(`${k.id}/${tag} round ${r.n}: score ${r.score.toFixed(0)} N (${r.loads.map((v) => v.toFixed(0)).join(" ")}) ${r.mass.toFixed(2)} g iso ${r.iso.toFixed(2)} broke ${r.broken.kind} ${((performance.now() - t0) / 1000).toFixed(0)}s`);
  await grow(t, (E.START ?? "stiffness") as "strength"); t.beta = 4;
  const solid = E.JUDGE === "solid", J = (rho: Float32Array, n: number) => (solid ? judgeSolid(device, k, rho, prog, grams, n) : judge(device, k, rho, prog, grams, n)), first = await J(Float32Array.from(t.forward(t.x).rho), 0); say(first);
  const all = await reinforce(t, first, { rounds: +(E.ROUNDS ?? 8), steps: +(E.STEPS ?? 12), gain: +(E.GAIN ?? 1.5), share: +(E.SHARE ?? 1), judge: J, each: say });
  let best = all.reduce((a, b) => (b.score > a.score ? b : a)); const won = best.n; if (solid) { best = await judge(device, k, best.rho, prog, grams, won); say(best); }
  const fine: number[] = []; for (const w of WELDS) fine.push((await breakIt(device, best.part, prog, best.r!, w, 1)).peak);
  console.log(`${k.id}/${tag} chosen round ${won}: coarse ${best.loads.map((v) => v.toFixed(0)).join(" ")} fine ${fine.map((v) => v.toFixed(0)).join(" ")} mass ${best.mass.toFixed(2)}`);
  writeFileSync(`${E.OUT}/${k.id}-${tag}.f32`, Buffer.from(best.rho.buffer)); writeFileSync(`${E.OUT}/${k.id}-${tag}.json`, JSON.stringify({ won, iso: best.iso, mass: best.mass, program: prog, coarse: best.loads, fine, unsupported: best.r!.unsupported, rounds: all.map((r) => ({ n: r.n, score: r.score, loads: r.loads, mass: r.mass, kind: r.broken.kind })) }));
  all.forEach((r) => writeFileSync(`${E.OUT}/${k.id}-${tag}-r${r.n}.f32`, Buffer.from(r.rho.buffer)));
}, 7200000);
