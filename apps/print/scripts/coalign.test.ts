// Shape and print together, when the print varies across the part: infill laid along the stress (align.ts).
// CASE=bridge PREV=<coopt run dir> OUT=dir [GPU=0] [SEEDS=0,1] [QUICK=1] npx vitest run --root . scripts/coalign.test.ts
// The judge in the loops is the print broken at weld 0.6 only (coopt-surrogates: rank correlation 0.94-1.00 with
// the three-weld judge, a third of the cost); the arms' winners are broken at all three welds, coarse and fine.
//   recipe  on the stiffest shape, aligned infill with 1/2/4 walls and 0, ±15, ±30 deg about the stress: the best is R.
//   cross   five shapes (stiffest, gradient model, solid-judged loop, two print-in-the-loop shapes from coopt) x prints:
//           seq's uniform program G, R along each of the five shapes' stress, R along its own stress turned 90 deg.
//           Does a shape want its own field (interaction), or is any stress field as good as another?
//   ps      G fixed, the loop reshapes where the print cracked (coopt's arm, re-run with this judge).
//   ps+R    ps's best shape, then printed along its own stress: shape first, then spatial print.
//   frozen  R along the stiffest shape's stress, fixed; the loop reshapes.
//   joint   the loop reshapes, and every round the print is laid along the current shape's own stress.
// Each loop is 18 rounds from the stiffest shape, one printed break a round.
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { breakIt } from "../src/design/evaluate";
import { CASES, grow, topo } from "../src/design/cases";
import { judge, reinforce, WELDS, type Round } from "../src/design/loop";
import { aligned, stressField, type Field } from "../src/design/align";
import type { Program } from "../src/break/parts";
import { PROGRAMS } from "./coopt-programs";

const QUICK = !!process.env.QUICK, ROUNDS = QUICK ? 3 : 18, W1 = [0.6] as const;
const rand = (s: number) => () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);

it("co-optimises shape and a print that varies across it", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const k = CASES.find((c) => c.id === (E.CASE ?? "bridge"))!, grams = 18, out = E.OUT!, prev = E.PREV!, seeds = (E.SEEDS ?? "0,1").split(",").map(Number), t0 = performance.now();
  const rows: Record<string, unknown>[] = [], g = new GpuTopo(device, 3e-4), save = () => writeFileSync(`${out}/${k.id}-coalign.json`, JSON.stringify(rows));
  const log = (s: string) => console.log(`${k.id} ${((performance.now() - t0) / 1000).toFixed(0)}s ${s}`);
  const J = async (arm: string, rho: Float32Array, p: Program, n: number, extra: Record<string, unknown> = {}): Promise<Round> => {
    const r = await judge(device, k, rho, p, grams, n, W1);
    rows.push({ arm, n, program: p.name, loads: r.loads, score: r.score, mass: r.mass, iso: r.iso, kind: r.broken.kind, ...extra }); save();
    log(`${arm} r${n} ${p.name}: ${r.score.toFixed(0)} N`); return r;
  };
  const f32 = (s: string) => { const b = readFileSync(`${prev}/${k.id}-${s}.f32`); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
  const field = (rho: ArrayLike<number>) => stressField(k, rho, g.solve);
  const seqEnd = (JSON.parse(readFileSync(`${prev}/${k.id}-coopt.json`, "utf8")) as { arm: string; end?: boolean; program: string }[]).find((r) => r.arm === "seq" && r.end)!;
  const G = PROGRAMS.find((p) => p.name === seqEnd.program)!;
  const fresh = () => new TopoOpt(topo(k, { volume: 0.2, up: -1, objective: "stiffness", weld: 0.6 }), g.solve);

  // The stiffest shape, regrown (coopt's start; its densities are needed for the loops, not only its cut).
  const s0 = fresh(); await grow(s0, "stiffness"); s0.beta = 4; const x0 = s0.x.slice(), rho0 = Float32Array.from(s0.forward(s0.x).rho);
  writeFileSync(`${out}/${k.id}-stiff.f32`, Buffer.from(rho0.buffer)); log("grown");
  const F0 = await field(rho0);

  // Recipe.
  const tried = new Map<string, Round>(), once = async (arm: string, shape: string, rho: Float32Array, p: Program, extra: Record<string, unknown> = {}) => {
    // A print already broken is not broken again; its row is repeated under the new label.
    const key = `${shape}|${p.name}`; if (!tried.has(key)) { tried.set(key, await J(arm, rho, p, 0, { shape, ...extra })); return tried.get(key)!; }
    const r = tried.get(key)!; rows.push({ arm, n: 0, program: p.name, loads: r.loads, score: r.score, mass: r.mass, iso: r.iso, shape, ...extra, repeat: true }); save(); return r;
  };
  const recipes = (QUICK ? [2] : [1, 2, 4]).flatMap((w) => (QUICK ? [[0], [30, -30]] : [[0], [15, -15], [30, -30]]).map((o) => ({ w, o })));
  await once("recipe", "stiff", rho0, G);
  let R = recipes[0]!, Rs = 0;
  for (const q of recipes) { const r = await once("recipe", "stiff", rho0, aligned(F0, q.w, q.o, "stiff")); if (r.score > Rs) { Rs = r.score; R = q; } }
  const RP = (f: Field, label: string, turn = 0) => aligned(f, R.w, R.o, label, turn);
  rows.push({ recipe: true, walls: R.w, offs: R.o, G: G.name }); save(); log(`recipe: ${R.w} walls, ${R.o.join("/")}`);

  // Cross.
  const names = QUICK ? ["stiff", "ps-0"] : ["stiff", "model-flat", "solid-seq", "ps-0", "ps-1"], shapes = new Map<string, Float32Array>(), fields = new Map<string, Field>();
  for (const s of names) { const rho = s === "stiff" ? rho0 : f32(s); shapes.set(s, rho); fields.set(s, s === "stiff" ? F0 : await field(rho)); }
  for (const s of names) {
    const rho = shapes.get(s)!; await once("cross", s, rho, G, { print: "G" });
    for (const f of names) await once("cross", s, rho, RP(fields.get(f)!, f), { print: f });
    await once("cross", s, rho, RP(fields.get(s)!, s, 90), { print: "turned" });
  }

  // Loops.
  const finish = (arm: string, best: Round, budget: number) => { writeFileSync(`${out}/${k.id}-${arm}.f32`, Buffer.from(best.rho.buffer)); rows.push({ arm, end: true, program: best.program.name, score: best.score, loads: best.loads, budget, iso: best.iso }); save(); log(`== ${arm}: ${best.score.toFixed(0)} N with ${best.program.name}`); };
  const ends: { arm: string; rho: Float32Array; p: Program }[] = [];
  for (const seed of seeds) for (const arm of ["ps", "frozen", "joint"] as const) {
    const id = `${arm}-${seed}`, t = fresh(), Rn = rand(seed + 7);
    t.x = x0.map((v, c) => (Number.isNaN(t.p.keep[c]!) && seed ? Math.min(1, Math.max(0, v * (1 + 0.1 * (Rn() - 0.5)))) : v)); t.beta = 4;
    const prog = async (rho: Float32Array): Promise<Program> => (arm === "ps" ? G : arm === "frozen" ? RP(F0, "stiff") : RP(await field(rho), "own"));
    const rho1 = Float32Array.from(t.forward(t.x).rho), first = await J(id, rho1, await prog(rho1), 0);
    const all = await reinforce(t, first, { rounds: ROUNDS, steps: 12, gain: 1.5, share: 1, judge: async (rho, n) => J(id, rho, await prog(rho), n) });
    const best = all.reduce((a, b) => (b.score > a.score ? b : a)); finish(id, best, ROUNDS + 1); ends.push({ arm: id, rho: best.rho, p: best.program });
    if (arm === "ps") { const p = RP(await field(best.rho), "own"), r = await J(`ps+R-${seed}`, best.rho, p, 0); finish(`ps+R-${seed}`, r, ROUNDS + 2); ends.push({ arm: `ps+R-${seed}`, rho: best.rho, p }); }
  }
  ends.unshift({ arm: "stiff+G", rho: rho0, p: G }, { arm: "stiff+R", rho: rho0, p: RP(F0, "stiff") });
  if (!QUICK) ends.push({ arm: "model-flat+R", rho: shapes.get("model-flat")!, p: RP(fields.get("model-flat")!, "model-flat") });

  // Winners at all three welds, coarse and fine.
  for (const e of ends) {
    const r = await judge(device, k, e.rho, e.p, grams, 0), fine: number[] = []; for (const w of WELDS) fine.push((await breakIt(device, r.part, e.p, r.r!, w, 1)).peak);
    rows.push({ fine: e.arm, program: e.p.name, coarse: r.loads, loads: fine, mass: r.mass }); save(); log(`fine ${e.arm}: coarse ${r.loads.map((v) => v.toFixed(0)).join(" ")} fine ${fine.map((v) => v.toFixed(0)).join(" ")}`);
  }
  g.destroy();
}, 12 * 3600_000);
