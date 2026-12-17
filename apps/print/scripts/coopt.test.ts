// Shape then print, or both together? CASE=bridge OUT=dir [GPU=0] [SEEDS=0,1] npx vitest run --root . scripts/coopt.test.ts
// Every shape is printed to the same 18 g and broken at weld 0.4/0.6/0.8 (judge); the budget is printed breaks.
//   seq        the stiffest shape in plain plastic, then the best of 18 print programs for it.
//   solid-seq  the shape loop judged on plain plastic (no print), then the best of 18 programs.
//   model-*    shapes from the gradient model that knows the print frame (flat or standing), best of 18 programs.
//   ps         seq's program fixed, the loop reshapes where the print cracked: 18 rounds.
//   joint      the same loop, but at rounds 4, 8, 12 the current program and the next two on the list are printed
//              and the best kept (the next two come further down seq's ranking each time): 12 rounds, 18 printed breaks, the same as ps.
// After a run every arm's best shape is printed with all 18 programs (rows marked `sweep`), for the shape x
// program interaction and for the surrogate tests (coopt-surrogates.test.ts). The winners are re-broken finer.
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { breakIt } from "../src/design/evaluate";
import { CASES, grow, topo } from "../src/design/cases";
import { judge, judgeSolid, reinforce, WELDS, type Round } from "../src/design/loop";
import type { Program } from "../src/break/parts";
import { PROGRAMS } from "./coopt-programs";

const QUICK = !!process.env.QUICK, PROGS = QUICK ? [PROGRAMS[0]!, PROGRAMS[4]!, PROGRAMS[9]!, PROGRAMS[13]!] : PROGRAMS, RS = QUICK ? [1, 4, 4] : [12, 18, 12];
const rand = (s: number) => () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);

it("co-optimises", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const k = CASES.find((c) => c.id === (E.CASE ?? "bridge"))!, grams = 18, out = E.OUT!, seeds = (E.SEEDS ?? "0,1").split(",").map(Number), t0 = performance.now();
  const file = `${out}/${k.id}-coopt.json`, rows: Record<string, unknown>[] = [];
  const g = new GpuTopo(device, 3e-4), save = () => writeFileSync(file, JSON.stringify(rows)), shape = (id: string, rho: Float32Array) => writeFileSync(`${out}/${k.id}-${id}.f32`, Buffer.from(rho.buffer));
  const done = (arm: string) => rows.some((r) => r.arm === arm && r.end);
  const log = (s: string) => console.log(`${k.id} ${((performance.now() - t0) / 1000).toFixed(0)}s ${s}`);
  let used = 0;
  const J = async (arm: string, rho: Float32Array, p: Program, n: number, extra: Record<string, unknown> = {}): Promise<Round> => {
    const r = await judge(device, k, rho, p, grams, n); used++;
    rows.push({ arm, n, used, program: p.name, pose: p.pose, loads: r.loads, score: r.score, mass: r.mass, iso: r.iso, kind: r.broken.kind, ...extra }); save();
    log(`${arm} #${used} r${n} ${p.name}: ${r.score.toFixed(0)} N (${r.loads.map((v) => v.toFixed(0)).join(" ")})`); return r;
  };
  const scan = async (arm: string, rho: Float32Array, progs: Program[], extra: Record<string, unknown> = {}) => { const o: Round[] = []; for (const p of progs) o.push(await J(arm, rho, p, 0, extra)); return o.sort((a, b) => b.score - a.score); };
  const fresh = (up: -1 | 1 | 2, objective: "stiffness" | "strength") => new TopoOpt(topo(k, { volume: 0.2, up, objective, weld: 0.6 }), g.solve);
  const finish = (arm: string, best: Round, budget: number) => { shape(arm, best.rho); rows.push({ arm, end: true, program: best.program.name, pose: best.program.pose, score: best.score, loads: best.loads, budget, iso: best.iso }); save(); log(`== ${arm}: ${best.score.toFixed(0)} N with ${best.program.name} after ${budget} printed breaks`); };

  // The stiffest shape, the start of every loop.
  const s0 = fresh(-1, "stiffness"); await grow(s0, "stiffness"); s0.beta = 4; const x0 = s0.x.slice(), rho0 = Float32Array.from(s0.forward(s0.x).rho); shape("stiff", rho0); log("grown");
  used = 0; const seq = await scan("seq", rho0, PROGS); if (!done("seq")) finish("seq", seq[0]!, used);
  const order = seq.map((r) => r.program);

  for (const [id, up] of [["model-flat", 2], ["model-standing", 1]] as const) {
    if (done(id)) continue;
    const t = fresh(up, "strength"); await grow(t, "strength"); const rho = Float32Array.from(t.forward(t.x).rho); used = 0; finish(id, (await scan(id, rho, PROGS))[0]!, used);
  }
  if (!done("solid-seq")) {
    const t = fresh(-1, "stiffness"); t.x = x0.slice(); t.beta = 4; let solid = 0;
    const first = await judgeSolid(device, k, rho0, order[0]!, grams, 0);
    const all = await reinforce(t, first, { rounds: RS[0]!, steps: 12, gain: 1.5, share: 1, judge: async (rho, n) => { solid++; const r = await judgeSolid(device, k, rho, order[0]!, grams, n); log(`solid r${n}: ${r.score.toFixed(0)} N`); return r; } });
    const best = all.reduce((a, b) => (b.score > a.score ? b : a)); used = 0; finish("solid-seq", (await scan("solid-seq", best.rho, PROGS, { solidRound: best.n, solidJudged: solid + 1 }))[0]!, used);
  }

  for (const seed of seeds) for (const arm of ["ps", "joint"] as const) {
    const id = `${arm}-${seed}`; if (done(id)) continue;
    const t = fresh(-1, "stiffness"), R = rand(seed + 7); t.x = x0.map((v, c) => (Number.isNaN(t.p.keep[c]!) && seed ? Math.min(1, Math.max(0, v * (1 + 0.1 * (R() - 0.5)))) : v)); t.beta = 4;
    used = PROGS.length; // the sweep of the stiffest shape that chose the starting program is paid for
    let cur = order[0]!, at = 0;
    const first = seed ? await J(id, Float32Array.from(t.forward(t.x).rho), cur, 0) : seq[0]!;
    const judgeOne = async (rho: Float32Array, n: number): Promise<Round> => {
      if (arm === "ps" || n % 4) return J(id, rho, cur, n);
      const others = order.filter((p) => p !== cur), tried: Round[] = [];
      for (const p of [cur, others[at % others.length]!, others[(at + 1) % others.length]!]) tried.push(await J(id, rho, p, n, { rescan: true }));
      at += 2; tried.sort((a, b) => b.score - a.score); cur = tried[0]!.program; return tried[0]!;
    };
    const all = await reinforce(t, first, { rounds: arm === "ps" ? RS[1]! : RS[2]!, steps: 12, gain: 1.5, share: 1, judge: judgeOne });
    finish(id, all.reduce((a, b) => (b.score > a.score ? b : a)), used);
  }

  // Every arm's best shape with every program; then the best (shape, program) of each arm on the finer grid.
  const ends = rows.filter((r) => r.end) as unknown as { arm: string; program: string; score: number; iso: number }[];
  for (const e of ends) {
    if (rows.some((r) => r.sweep === e.arm) || e.arm === "seq" || e.arm.startsWith("model") || e.arm === "solid-seq") continue;
    const b = readFileSync(`${out}/${k.id}-${e.arm}.f32`), rho = new Float32Array(b.buffer, b.byteOffset, b.length / 4); used = 0;
    await scan(`sweep:${e.arm}`, rho, PROGS, { sweep: e.arm });
  }
  for (const e of ends) {
    if (rows.some((r) => r.fine === e.arm)) continue;
    const b = readFileSync(`${out}/${k.id}-${e.arm}.f32`), rho = new Float32Array(b.buffer, b.byteOffset, b.length / 4), p = PROGRAMS.find((q) => q.name === e.program)!;
    const r = await judge(device, k, rho, p, grams, 0), fine: number[] = []; for (const w of WELDS) fine.push((await breakIt(device, r.part, p, r.r!, w, 1)).peak);
    rows.push({ fine: e.arm, program: p.name, coarse: r.loads, loads: fine, mass: r.mass }); save(); log(`fine ${e.arm}: coarse ${r.loads.map((v) => v.toFixed(0)).join(" ")} fine ${fine.map((v) => v.toFixed(0)).join(" ")}`);
  }
  g.destroy();
}, 12 * 3600_000);
