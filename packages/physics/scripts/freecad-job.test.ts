// Not a test: a real CAM program (FreeCAD 26.3 CAM, LinuxCNC post) through the mill evaluator.
//   FC_DIR=dir npx vitest run -c vitest.scripts.config.ts scripts/freecad-job.test.ts   (OUT=dir for the JSON)
// FC_DIR holds all.ngc and part.json written by scripts/freecad/make_part.py (stock box and tools).
// The part is our own design, so the machined height field is compared with its exact nominal top.
import { it } from "vitest";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { parseNc, SMALL_VMC } from "../src/manufacturing/cnc/nc.js";
import { HeightField } from "../src/manufacturing/cnc/stock.js";
import { carbideEndmill, ballEndmill, AL6061, type Endmill } from "../src/manufacturing/cnc/tool.js";
import { mill } from "../src/manufacturing/cnc/mill.js";
import { scheduleFeeds } from "../src/manufacturing/cnc/feeds.js";

/** Exact top of the nominal part (see make_part.py), and which feature the point belongs to. */
export function nominal(x: number, y: number): [number, string] {
  if (x < 0 || x > 80 || y < 0 || y > 60) return [-Infinity, "outside"];
  // A: 30 x 20 pocket at (8, 8), vertical corners R4, floor 12.
  {
    const cx = Math.min(Math.max(x, 12), 34), cy = Math.min(Math.max(y, 12), 24);
    if (x >= 8 && x <= 38 && y >= 8 && y <= 28 && Math.hypot(x - cx, y - cy) <= 4) return [12, "A adaptive pocket"];
  }
  // B: 28 x 22 pocket at (44, 8), floor 14, with a 10 mm island at (58, 19).
  if (x >= 44 && x <= 72 && y >= 8 && y <= 30) return Math.hypot(x - 58, y - 19) <= 5 ? [20, "B island"] : [14, "B pocket"];
  // C: 20 mm bore at (22, 44), floor 8.
  if (Math.hypot(x - 22, y - 44) <= 10) return [8, "C bore"];
  // D: 6 mm 45 deg chamfer on the y = 60 top edge.
  if (y > 54) return [20 - (y - 54), "D chamfer"];
  return [20, "top"];
}

it("FreeCAD job", () => {
  const dir = process.env.FC_DIR;
  if (!dir) throw new Error("FC_DIR not set");
  const text = readFileSync(`${dir}/all.ngc`, "utf8");
  const meta = JSON.parse(readFileSync(`${dir}/part.json`, "utf8"));
  const [x0, y0, z0, x1, y1, z1] = meta.stock as number[];
  const h = Number(process.env.H ?? 0.1);
  const stock = HeightField.block([x0!, y0!, z0!], [x1!, y1!, z1!], h);
  const tools = new Map<number, Endmill>([
    [1, carbideEndmill(10, 3, { fluteLength: 30, stickout: 40 })],
    [2, carbideEndmill(6, 3, { fluteLength: 18, stickout: 30 })],
  ]);
  // Older part.json files list only T1 and T2 (flat); newer ones carry each tool's number and shape.
  for (const t of Object.values(meta.tools ?? {}) as { number?: number; shape?: string; D: number; flutes: number }[])
    if (t.number === 3) tools.set(3, t.shape === "ball" ? ballEndmill(t.D, t.flutes, { fluteLength: 18, stickout: 30 }) : carbideEndmill(t.D, t.flutes, { fluteLength: 18, stickout: 30 }));
  const nc = parseNc(text);
  const t0 = Date.now();
  const lineSec = new Map<number, string>();
  for (const m of nc.moves) lineSec.set((nc.gcode.items[m.item] as { move: { line: number } }).move.line, m.section);
  const r = mill(nc, (t) => tools.get(t) ?? tools.get(1)!, AL6061, stock, SMALL_VMC);
  const secs = (Date.now() - t0) / 1000;
  console.log(`evaluated in ${secs.toFixed(1)} s; ${nc.moves.length} moves; cycle ${r.cycleTime.toFixed(0)} s, cutting ${r.cuttingTime.toFixed(0)} s, removed ${(r.removed / 1000).toFixed(1)} cm3`);
  console.log("warnings:", r.warnings.slice(0, 12));
  const evc = new Map<string, number>();
  for (const e of r.events) evc.set(e.kind, (evc.get(e.kind) ?? 0) + 1);
  console.log("events:", Object.fromEntries(evc));
  for (const s of r.sections) console.log(`${s.section.padEnd(16)} time ${s.time.toFixed(1).padStart(6)} s (FreeCAD ${(meta.ops.find((o: { name: string }) => o.name === s.section)?.cycleTime) ?? "-"})  cut ${s.cuttingTime.toFixed(1).padStart(6)} s  removed ${(s.removed / 1000).toFixed(2).padStart(6)} cm3  Fmax ${s.maxForce.toFixed(0).padStart(5)} N (line ${s.maxLine})  P ${(s.maxPower / 1000).toFixed(2)} kW  defl ${(s.maxDeflection * 1000).toFixed(0)} um  SF ${s.minSafety.toFixed(1)}`);
  for (const t of r.tools) console.log(`T${t.tool} D${t.diameter}: cut ${t.cuttingTime.toFixed(0)} s, Fmax ${t.maxForce.toFixed(0)} N, life ${(100 * t.lifeUsed).toFixed(3)} %`);

  // Machined vs nominal, per feature. Cells within one cell of a feature edge are skipped (aliasing).
  const feat = new Map<string, { n: number; left: number; gouge: number; leftMax: number; gougeMax: number; leftVol: number; where: string[] }>();
  const tol = 0.02;
  for (let j = 0; j < stock.ny; j++) for (let i = 0; i < stock.nx; i++) {
    const x = stock.x0 + (i + 0.5) * h, y = stock.y0 + (j + 0.5) * h;
    const [zn, f] = nominal(x, y);
    let edge = false;
    for (const [dx, dy] of [[h, 0], [-h, 0], [0, h], [0, -h]] as const) if (nominal(x + dx, y + dy)[1] !== f) edge = true;
    if (edge) continue;
    const zm = stock.top[j * stock.nx + i]!;
    const zt = Math.max(zn, stock.bottom);
    const F = feat.get(f) ?? { n: 0, left: 0, gouge: 0, leftMax: 0, gougeMax: 0, leftVol: 0, where: [] as string[] };
    F.n++;
    if (zm > zt + tol) { F.left++; F.leftMax = Math.max(F.leftMax, zm - zt); F.leftVol += (zm - zt) * h * h; }
    if ((zm < zt - tol || zm > zt + 1) && F.where.length < 400) F.where.push(`${zm < zt ? "gouge" : "left"} ${x.toFixed(1)},${y.toFixed(1)} ${(zm - zt).toFixed(2)}`);
    if (zm < zt - tol) { F.gouge++; F.gougeMax = Math.max(F.gougeMax, zt - zm); }
    feat.set(f, F);
  }
  const fit: Record<string, unknown> = {};
  for (const [f, F] of feat) {
    fit[f] = { area: F.n * h * h, leftPct: (100 * F.left) / F.n, leftMax: F.leftMax, leftVol: F.leftVol, gougePct: (100 * F.gouge) / F.n, gougeMax: F.gougeMax };
    console.log(`${f.padEnd(18)} area ${(F.n * h * h).toFixed(0).padStart(5)} mm2  material left on ${((100 * F.left) / F.n).toFixed(1).padStart(5)} % (max ${F.leftMax.toFixed(2)} mm, ${F.leftVol.toFixed(0)} mm3)  gouged ${((100 * F.gouge) / F.n).toFixed(2)} % (max ${F.gougeMax.toFixed(3)} mm)`);
  }

  if (process.env.WHERE) for (const [f, F] of feat) if (F.where.length) console.log(f, F.where.filter((_, i) => i % Math.ceil(F.where.length / 12) === 0).join(" | "));
  // Plunges: where and how deep.
  for (const e of r.events.filter((e) => e.kind === "plunge")) console.log(`plunge line ${e.line} [${lineSec.get(e.line)}]: ${text.split("\n")[e.line - 1]}`);

  // Feed scheduling on the CAM output (F words only), re-evaluated from the rewritten program.
  let sched: unknown = null;
  if (process.env.SCHED) {
    const evaluate = (t: string) => {
      const n2 = parseNc(t), st = HeightField.block([x0!, y0!, z0!], [x1!, y1!, z1!], h);
      const res = mill(n2, (k) => tools.get(k) ?? tools.get(1)!, AL6061, st, SMALL_VMC);
      const m = new Map<number, string>();
      for (const mv of n2.moves) m.set((n2.gcode.items[mv.item] as { move: { line: number } }).move.line, mv.section);
      return { result: res, sectionOf: (l: number) => m.get(l) ?? "" };
    };
    const limits = { force: { FACE: 400, ADAPTIVE: 500, PROFILE: 500, POCKET: 200, HELIX: 200, SURFACE: 80, "*": 400 }, hexMax: 0.1, minFactor: 0.2, maxFactor: 2, feedMax: SMALL_VMC.maxFeed[0] * 60, airFactor: 2 };
    const opt = scheduleFeeds(text, evaluate, limits, 4);
    console.log("scheduled rounds:", opt.rounds.map((q) => `${q.cycleTime.toFixed(0)} s / ${q.maxForce.toFixed(0)} N`).join("  "));
    for (const s of opt.result.sections) console.log(`  ${s.section.padEnd(16)} time ${s.time.toFixed(1).padStart(6)} s  Fmax ${s.maxForce.toFixed(0).padStart(5)} N  defl ${(s.maxDeflection * 1000).toFixed(0)} um`);
    if (process.env.OUT) writeFileSync(`${process.env.OUT}/freecad-scheduled.ngc`, opt.text);
    sched = { limits, rounds: opt.rounds, sections: opt.result.sections, cycleTime: opt.result.cycleTime, maxForce: opt.result.maxForce, events: opt.result.events };
  }

  const out = process.env.OUT;
  if (out) {
    mkdirSync(out, { recursive: true });
    const every = Math.max(1, Math.round(r.samples.length / 40000));
    writeFileSync(`${out}/freecad.json`, JSON.stringify({
      meta, h, evalSeconds: secs, cycleTime: r.cycleTime, cuttingTime: r.cuttingTime, removed: r.removed,
      sections: r.sections, tools: r.tools.map((t) => ({ ...t, wear: Array.from(t.wear) })), events: r.events, warnings: r.warnings, fit,
      stock: { x0: stock.x0, y0: stock.y0, h: stock.h, nx: stock.nx, ny: stock.ny, bottom: stock.bottom, top0: z1 },
      samples: r.samples.filter((_, i) => i % every === 0).map((x) => [+x.t.toFixed(2), +x.x.toFixed(2), +x.y.toFixed(2), +x.z.toFixed(2), Math.round(x.Fpeak), Math.round(x.power), +(x.deflection * 1000).toFixed(1), +x.arc.toFixed(3), +x.ap.toFixed(2), +x.hmax.toFixed(4), x.tool, x.line]),
      sched,
    }));
    // The machined top, downsampled to 0.5 mm, for the page.
    const k = Math.max(1, Math.round(0.5 / h)), nx = Math.floor(stock.nx / k), ny = Math.floor(stock.ny / k);
    // Per block: the machined top, and the machined-minus-design deviation of largest magnitude (cells on a
    // feature edge skipped), so thin gouges survive the downsampling.
    const top: number[] = [], dev: number[] = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      top.push(+stock.top[j * k * stock.nx + i * k]!.toFixed(2));
      let d = 0;
      for (let jj = j * k; jj < (j + 1) * k; jj++) for (let ii = i * k; ii < (i + 1) * k; ii++) {
        const x = stock.x0 + (ii + 0.5) * h, y = stock.y0 + (jj + 0.5) * h, [zn, f] = nominal(x, y);
        if ([[h, 0], [-h, 0], [0, h], [0, -h]].some(([dx, dy]) => nominal(x + dx!, y + dy!)[1] !== f)) continue;
        const e = stock.top[jj * stock.nx + ii]! - Math.max(zn, stock.bottom);
        if (Math.abs(e) > Math.abs(d)) d = e;
      }
      dev.push(+d.toFixed(3));
    }
    writeFileSync(`${out}/freecad-top.json`, JSON.stringify({ x0: stock.x0, y0: stock.y0, h: h * k, nx, ny, top, dev }));
  }
});
