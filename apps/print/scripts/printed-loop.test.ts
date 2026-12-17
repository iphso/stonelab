// The break loop with the optimizer's crack index on the beads the last print laid (printed.ts), against the same
// loop on assumed beads: restarts 1 and 2 of a finished restarts.test.ts run (same starts, same gain, judged alike).
// PRIOR=restarts-dir IDS=h0,h1 OUT=dir [GPU=0] [ROUNDS=8] npx vitest run --root . scripts/printed-loop.test.ts
//   restart 1  from the better +S start, gain 1.5      restart 2  from the other start, gain 1.5
// Each loop's best round on the fine grid at weld 0.6 gets all six readings. Shapes and crack maps are saved as
// restarts.test.ts saves them (<id>-shapes.f32, <id>-cracks.f32, one per judged row).
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { breakIt, weigh } from "../src/design/evaluate";
import { field, grow, NX, NY, NZ, part, topo } from "../src/design/cases";
import { crackMap, reinforce, WELDS, type Round } from "../src/design/loop";
import { aligned, stressField } from "../src/design/align";
import { printedLaminae } from "../src/design/printed";
import { caseById } from "../src/design/family";
import type { Program } from "../src/break/parts";

type Row = Record<string, any>;
const N = NX * NY * NZ;
it("break loop on the printed beads", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const prior = E.PRIOR!, out = E.OUT!, rounds = +(E.ROUNDS ?? 8), grams = 18, t0 = performance.now();
  for (const id of (E.IDS ?? "h0").split(",")) {
    const k = caseById(id), P: { prior: string; rows: Row[] } = JSON.parse(readFileSync(`${prior}/${id}-family.json`, "utf8")), g = new GpuTopo(device, 3e-4);
    writeFileSync(`${out}/${id}-shapes.f32`, ""); writeFileSync(`${out}/${id}-cracks.f32`, ""); let shapes = 0;
    const rows: Row[] = [], save = () => writeFileSync(`${out}/${id}-family.json`, JSON.stringify({ case: k, prior, rows }));
    const log = (s: string) => console.log(`${id} ${((performance.now() - t0) / 1000).toFixed(0)}s ${s}`);
    const keep = (rho: Float32Array, cracked: Float64Array) => { appendFileSync(`${out}/${id}-shapes.f32`, Buffer.from(rho.buffer, rho.byteOffset, rho.byteLength)); appendFileSync(`${out}/${id}-cracks.f32`, Buffer.from(Float32Array.from(cracked).buffer)); return shapes++; };
    const J = async (rho: Float32Array, p: Program, n: number, extra: Row): Promise<Round> => {
      const F = field(rho), w = weigh((iso) => part(k, F, iso), p, grams, 0.01, 0.53), b = await breakIt(device, w.part, p, w.r, 0.6, 1), { worst: _, xyz: __, ...broken } = b;
      const r: Round = { n, program: p, rho, iso: w.iso, part: w.part, r: w.r, mass: w.r.mass * 1e3, broken, loads: [b.peak], score: b.peak, cracked: crackMap(b, p.pose) };
      rows.push({ arm: "printed", n, plane: 1, program: p.name, score: r.score, mass: r.mass, iso: r.iso, kind: broken.kind, shape: keep(rho, r.cracked), ...extra }); save(); log(`${JSON.stringify(extra)} r${n}: ${r.score.toFixed(0)} N`); return r;
    };
    const S = async (rho: Float32Array, walls: number): Promise<Program> => { const p = aligned(await stressField(k, rho, g.fresh()), walls, [0], "own"); return { ...p, name: `${p.name}, stream`, o: { ...p.o, paths: "stream" } }; };
    const six = async (rho: Float32Array, p: Program, restart: number) => {
      const F = field(rho), w = weigh((iso) => part(k, F, iso), p, grams, 0.01, 0.53), coarse: number[] = [], fine: number[] = [];
      for (const weld of WELDS) { coarse.push((await breakIt(device, w.part, p, w.r, weld, 2)).peak); fine.push((await breakIt(device, w.part, p, w.r, weld, 1)).peak); }
      rows.push({ final: "printed", restart, program: p.name, coarse, fine, mass: w.r.mass * 1e3 }); save(); log(`final restart ${restart}: coarse ${coarse.map((v) => v.toFixed(0)).join(" ")} fine ${fine.map((v) => v.toFixed(0)).join(" ")}`);
    };
    // The starts, grown again exactly as family.test.ts grows them.
    const s0 = new TopoOpt(topo(k, { volume: 0.2, up: -1, objective: "stiffness", weld: 0.6 }), g.solve); await grow(s0, "stiffness"); s0.beta = 4;
    const m0 = new TopoOpt(topo(k, { volume: 0.2, up: 2, objective: "strength", weld: 0.6 }), g.solve); await grow(m0, "strength");
    const start: Record<string, { t: TopoOpt; rho: Float32Array; walls: number; score: number }> = {};
    for (const [name, t] of [["stiff", s0], ["model", m0]] as const) {
      const rho = Float32Array.from(t.forward(t.x).rho), saved = new Float32Array(readFileSync(`${P.prior}/${id}-${name}.f32`).buffer.slice(0));
      let d = 0; for (let c = 0; c < N; c++) d = Math.max(d, Math.abs(rho[c]! - saved[c]!));
      const best = P.rows.filter((r) => r.arm === `${name}+S`).reduce((a, b) => (b.score > a.score ? b : a));
      start[name] = { t, rho, walls: best.walls, score: best.score }; log(`regrown ${name}: max |rho - saved| ${d.toExponential(1)}, start ${best.walls} wall(s)`);
    }
    const better = start.model!.score >= start.stiff!.score ? "model" : "stiff", other = better === "model" ? "stiff" : "model";
    for (const [restart, from, gain] of [[1, better, 1.5], [2, other, 1.5]] as const) {
      const st = start[from]!, t = new TopoOpt(st.t.p, g.solve);
      t.x = st.t.x.slice(); t.beta = st.t.beta; t.weight = st.t.weight.slice(); t.objective = st.t.objective; t.u = st.t.u.slice();
      const extra = { restart, from, gain }, first = await J(st.rho, await S(st.rho, st.walls), 0, extra);
      const all = await reinforce(t, first, { rounds, steps: 12, gain, share: 1, judge: async (rho, n) => J(rho, await S(rho, st.walls), n, extra), printed: (r) => printedLaminae(r.r!, r.program.pose) });
      const best = all.reduce((a, b) => (b.score > a.score ? b : a));
      writeFileSync(`${out}/${id}-printed${restart}.f32`, Buffer.from(best.rho.buffer)); log(`restart ${restart} best ${best.score.toFixed(0)} N`);
      await six(best.rho, best.program, restart);
    }
    g.destroy();
  }
}, 72 * 3600_000);
