// The two-phase print-aware pipeline over a family of brackets, each scored against its own simplest baseline.
// IDS=0,1,2 or h0,h1 (family.ts numbers, or named cases: bridge,shelf,knock) OUT=dir [GPU=0] [ROUNDS=8] npx vitest run --root . scripts/family.test.ts
//   base     the stiffest shape (plain plastic), printed with the best of 9 flat uniform programs (1/2/4 walls x 3 fills).
//   model    the gradient model that knows the print: crack index in the bead frame, beads along the stress.
//   +S       a shape printed with streamline beads along its own stress (1 or 2 walls, the better kept).
//   loop     from the better +S shape, the break loop with that print, judged on the fine grid at weld 0.6.
// Every candidate is judged on the fine grid (plane 1); the finalists at all three welds, coarse and fine.
import { appendFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { breakIt, weigh } from "../src/design/evaluate";
import { field, grow, part, topo, type Case } from "../src/design/cases";
import { crackMap, reinforce, WELDS, type Round } from "../src/design/loop";
import { aligned, stressField } from "../src/design/align";
import { caseById } from "../src/design/family";
import type { Program } from "../src/break/parts";
import { PROGRAMS } from "./coopt-programs";

const FLAT = PROGRAMS.filter((p) => p.pose === "z");
it("runs the print-aware pipeline over the family", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const out = E.OUT!, rounds = +(E.ROUNDS ?? 8), grams = 18, t0 = performance.now();
  const ids = (E.IDS ?? "0").split(","), cases: Case[] = ids.map(caseById);
  for (const k of cases) {
    const g = new GpuTopo(device, 3e-4); // one per case: a solver keeps the supports it was built for
    writeFileSync(`${out}/${k.id}-shapes.f32`, ""); let shapes = 0; // every judged shape, in row order (row.shape indexes it)
    const rows: Record<string, unknown>[] = [], save = () => writeFileSync(`${out}/${k.id}-family.json`, JSON.stringify({ case: k, rows }));
    const log = (s: string) => console.log(`${k.id} ${((performance.now() - t0) / 1000).toFixed(0)}s ${s}`);
    // One judge: the part weighed to 18 g, broken at weld 0.6 on the fine grid (or coarse, plane 2, for uniform prints).
    const J = async (arm: string, rho: Float32Array, p: Program, n: number, plane = 1, extra: Record<string, unknown> = {}): Promise<Round> => {
      const F = field(rho), w = weigh((iso) => part(k, F, iso), p, grams, 0.01, 0.53), b = await breakIt(device, w.part, p, w.r, 0.6, plane), { worst: _, xyz: __, ...broken } = b;
      const r: Round = { n, program: p, rho, iso: w.iso, part: w.part, r: w.r, mass: w.r.mass * 1e3, broken, loads: [b.peak], score: b.peak, cracked: crackMap(b, p.pose) };
      appendFileSync(`${out}/${k.id}-shapes.f32`, Buffer.from(rho.buffer, rho.byteOffset, rho.byteLength));
      rows.push({ arm, n, plane, program: p.name, score: r.score, mass: r.mass, iso: r.iso, kind: broken.kind, shape: shapes++, ...extra }); save(); log(`${arm} r${n} ${plane === 1 ? "fine" : "coarse"} ${p.name}: ${r.score.toFixed(0)} N`); return r;
    };
    const S = async (rho: Float32Array, walls: number, label: string): Promise<Program> => { const p = aligned(await stressField(k, rho, g.fresh()), walls, [0], label); return { ...p, name: `${p.name}, stream`, o: { ...p.o, paths: "stream" } }; };
    const fresh = (up: -1 | 2, objective: "stiffness" | "strength") => new TopoOpt(topo(k, { volume: 0.2, up, objective, weld: 0.6 }), g.solve);

    // Phase 1: shapes.
    const s0 = fresh(-1, "stiffness"); await grow(s0, "stiffness"); s0.beta = 4; const rho0 = Float32Array.from(s0.forward(s0.x).rho);
    const m0 = fresh(2, "strength"); await grow(m0, "strength"); const rhoM = Float32Array.from(m0.forward(m0.x).rho);
    writeFileSync(`${out}/${k.id}-stiff.f32`, Buffer.from(rho0.buffer)); writeFileSync(`${out}/${k.id}-model.f32`, Buffer.from(rhoM.buffer)); log("grown");
    // Baseline: best uniform flat program on the stiffest shape (uniform prints lose ~1 % coarse -> fine, so coarse ranks them).
    let B = FLAT[0]!, Bs = 0; for (const p of FLAT) { const r = await J("base-scan", rho0, p, 0, 2); if (r.score > Bs) { Bs = r.score; B = p; } }
    // Phase 2: prints.
    const cand: { arm: string; rho: Float32Array; p: Program; t?: TopoOpt }[] = [{ arm: "base", rho: rho0, p: B }, { arm: "model+B", rho: rhoM, p: B }];
    const own: Record<string, { rho: Float32Array; p: Program; t: TopoOpt; r: Round }> = {};
    for (const [name, rho, t] of [["stiff", rho0, s0], ["model", rhoM, m0]] as const) for (const w of [1, 2]) {
      const p = await S(rho, w, "own"), r = await J(`${name}+S`, rho, p, 0, 1, { walls: w });
      if (!own[name] || r.score > own[name]!.r.score) own[name] = { rho, p, t, r };
    }
    for (const name of ["stiff", "model"]) cand.push({ arm: `${name}+S`, rho: own[name]!.rho, p: own[name]!.p });
    const from = own.model!.r.score >= own.stiff!.r.score ? "model" : "stiff", top = own[from]!;
    // Phase 3: the break loop, print re-laid along the current shape's stress each round, judged fine.
    const walls = (top.p.o.walls ?? 1) as number, all = await reinforce(top.t, top.r, { rounds, steps: 12, gain: 1.5, share: 1, judge: async (rho, n) => J("loop", rho, await S(rho, walls, "own"), n, 1, { from }) });
    const best = all.reduce((a, b) => (b.score > a.score ? b : a)); writeFileSync(`${out}/${k.id}-loop.f32`, Buffer.from(best.rho.buffer)); cand.push({ arm: "loop", rho: best.rho, p: best.program }, { arm: "loop+B", rho: best.rho, p: B });
    // Finalists at all three welds, coarse and fine.
    for (const c of cand) {
      const F = field(c.rho), w = weigh((iso) => part(k, F, iso), c.p, grams, 0.01, 0.53), coarse: number[] = [], fine: number[] = [];
      for (const weld of WELDS) { coarse.push((await breakIt(device, w.part, c.p, w.r, weld, 2)).peak); fine.push((await breakIt(device, w.part, c.p, w.r, weld, 1)).peak); }
      rows.push({ final: c.arm, program: c.p.name, coarse, fine, mass: w.r.mass * 1e3 }); save(); log(`final ${c.arm}: coarse ${coarse.map((v) => v.toFixed(0)).join(" ")} fine ${fine.map((v) => v.toFixed(0)).join(" ")}`);
    }
    g.destroy();
  }
}, 48 * 3600_000);
