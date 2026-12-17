// More break loops per case, on top of a finished family.test.ts run (nothing it measured is measured again).
// PRIOR=dir IDS=h0,h1 OUT=dir [GPU=0] [ROUNDS=8] npx vitest run --root . scripts/restarts.test.ts
//   restart 1  the prior run's loop: from the better +S start, gain 1.5 (rows and finals copied, not re-run)
//   restart 2  from the other start (stiff <-> model), gain 1.5
//   restart 3  from the better start, gain 3
// Each loop keeps its best round on the fine grid at weld 0.6, as before, and that best gets all six readings
// (picking on one reading can pick a shape good at weld 0.6 only: h0's restart 2 was +39 % there, +12.5 % at its lowest).
// The loop+B control is measured for the restart picked by fine 0.6 if it is a new one. Base and the two-phase arms
// are copied from the prior run. The starting shapes are grown again (the loop needs the optimizer's state, not
// only its densities) and checked against the saved ones. Every judge also writes its crack map (<id>-cracks.f32,
// NX*NY*NZ f32 per judged shape, same order as -shapes.f32), for a surrogate later.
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
import { caseById } from "../src/design/family";
import type { Program } from "../src/break/parts";
import { PROGRAMS } from "./coopt-programs";

type Row = Record<string, any>;
const N = NX * NY * NZ;
it("restarts the break loop", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const prior = E.PRIOR!, out = E.OUT!, rounds = +(E.ROUNDS ?? 8), grams = 18, t0 = performance.now();
  for (const id of (E.IDS ?? "h0").split(",")) {
    const k = caseById(id), P: { case: unknown; rows: Row[] } = JSON.parse(readFileSync(`${prior}/${id}-family.json`, "utf8"));
    const old = new Float32Array(readFileSync(`${prior}/${id}-shapes.f32`).buffer.slice(0));
    const g = new GpuTopo(device, 3e-4);
    writeFileSync(`${out}/${id}-shapes.f32`, ""); writeFileSync(`${out}/${id}-cracks.f32`, ""); let shapes = 0;
    const rows: Row[] = [], save = () => writeFileSync(`${out}/${id}-family.json`, JSON.stringify({ case: k, prior, rows }));
    const log = (s: string) => console.log(`${id} ${((performance.now() - t0) / 1000).toFixed(0)}s ${s}`);
    const keep = (rho: Float32Array, cracked: Float64Array | null) => { appendFileSync(`${out}/${id}-shapes.f32`, Buffer.from(rho.buffer, rho.byteOffset, rho.byteLength)); const c = cracked ? Float32Array.from(cracked) : new Float32Array(N).fill(NaN); appendFileSync(`${out}/${id}-cracks.f32`, Buffer.from(c.buffer)); return shapes++; };
    // Copied: every prior row; its shape rides along (no crack map for those).
    for (const r of P.rows) { const q = { ...r, restart: r.arm === "loop" || r.final?.startsWith("loop") ? 1 : undefined, copied: true }; if ("shape" in r) q.shape = keep(old.subarray(N * r.shape, N * (r.shape + 1)), null); rows.push(q); }
    save();
    const J = async (arm: string, rho: Float32Array, p: Program, n: number, extra: Row): Promise<Round> => {
      const F = field(rho), w = weigh((iso) => part(k, F, iso), p, grams, 0.01, 0.53), b = await breakIt(device, w.part, p, w.r, 0.6, 1), { worst: _, xyz: __, ...broken } = b;
      const r: Round = { n, program: p, rho, iso: w.iso, part: w.part, r: w.r, mass: w.r.mass * 1e3, broken, loads: [b.peak], score: b.peak, cracked: crackMap(b, p.pose) };
      rows.push({ arm, n, plane: 1, program: p.name, score: r.score, mass: r.mass, iso: r.iso, kind: broken.kind, shape: keep(rho, r.cracked), ...extra }); save(); log(`${arm} ${JSON.stringify(extra)} r${n}: ${r.score.toFixed(0)} N`); return r;
    };
    const S = async (rho: Float32Array, walls: number): Promise<Program> => { const p = aligned(await stressField(k, rho, g.fresh()), walls, [0], "own"); return { ...p, name: `${p.name}, stream`, o: { ...p.o, paths: "stream" } }; };
    const six = async (arm: string, rho: Float32Array, p: Program, restart: number) => {
      const F = field(rho), w = weigh((iso) => part(k, F, iso), p, grams, 0.01, 0.53), coarse: number[] = [], fine: number[] = [];
      for (const weld of WELDS) { coarse.push((await breakIt(device, w.part, p, w.r, weld, 2)).peak); fine.push((await breakIt(device, w.part, p, w.r, weld, 1)).peak); }
      rows.push({ final: arm, restart, program: p.name, coarse, fine, mass: w.r.mass * 1e3 }); save(); log(`final ${arm} (restart ${restart}): coarse ${coarse.map((v) => v.toFixed(0)).join(" ")} fine ${fine.map((v) => v.toFixed(0)).join(" ")}`);
    };
    // The starts, grown again exactly as family.test.ts grows them.
    const s0 = new TopoOpt(topo(k, { volume: 0.2, up: -1, objective: "stiffness", weld: 0.6 }), g.solve); await grow(s0, "stiffness"); s0.beta = 4;
    const m0 = new TopoOpt(topo(k, { volume: 0.2, up: 2, objective: "strength", weld: 0.6 }), g.solve); await grow(m0, "strength");
    const start: Record<string, { t: TopoOpt; rho: Float32Array; walls: number; score: number }> = {};
    for (const [name, t] of [["stiff", s0], ["model", m0]] as const) {
      const rho = Float32Array.from(t.forward(t.x).rho), saved = new Float32Array(readFileSync(`${prior}/${id}-${name}.f32`).buffer.slice(0));
      let d = 0; for (let c = 0; c < N; c++) d = Math.max(d, Math.abs(rho[c]! - saved[c]!));
      const arms = P.rows.filter((r) => r.arm === `${name}+S`), best = arms.reduce((a, b) => (b.score > a.score ? b : a));
      start[name] = { t, rho, walls: best.walls, score: best.score }; log(`regrown ${name}: max |rho - saved| ${d.toExponential(1)}, start ${best.walls} wall(s), prior ${best.score.toFixed(0)} N`);
    }
    const better = start.model!.score >= start.stiff!.score ? "model" : "stiff", other = better === "model" ? "stiff" : "model";
    const priorLoop = P.rows.filter((r) => r.arm === "loop"), bar = Math.max(...priorLoop.map((r) => r.score));
    let champ: { score: number; rho: Float32Array; p: Program; restart: number } | null = null;
    for (const [restart, from, gain] of [[2, other, 1.5], [3, better, 3]] as const) {
      const st = start[from]!, t = new TopoOpt(st.t.p, g.solve); // a fresh optimizer holding the start's state
      t.x = st.t.x.slice(); t.beta = st.t.beta; t.weight = st.t.weight.slice(); t.objective = st.t.objective; t.u = st.t.u.slice();
      const extra = { restart, from, gain }, first = await J("loop", st.rho, await S(st.rho, st.walls), 0, extra);
      const all = await reinforce(t, first, { rounds, steps: 12, gain, share: 1, judge: async (rho, n) => J("loop", rho, await S(rho, st.walls), n, extra) });
      const best = all.reduce((a, b) => (b.score > a.score ? b : a));
      writeFileSync(`${out}/${id}-loop${restart}.f32`, Buffer.from(best.rho.buffer)); log(`restart ${restart} best ${best.score.toFixed(0)} N (restart 1: ${bar.toFixed(0)} N)`);
      await six("loop", best.rho, best.program, restart);
      if (best.score > bar && (!champ || best.score > champ.score)) champ = { score: best.score, rho: best.rho, p: best.program, restart };
    }
    if (champ) { const Bname = P.rows.find((r) => r.final === "base")!.program; await six("loop+B", champ.rho, PROGRAMS.find((p) => p.name === Bname && p.pose === "z")!, champ.restart); }
    g.destroy();
  }
}, 72 * 3600_000);
