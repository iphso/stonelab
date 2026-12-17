import { attachOrbitControls, configureCanvas, OrbitCamera, requestComputeDevice } from "webgpu-compute-kit";
import { GpuFracture } from "@stonelab/physics/solid/gpuFracture";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { breakModel } from "@stonelab/physics/manufacturing/fdm/failure";
import { AXES, gripFor, padFor, type Part, type Program } from "../break/parts.js";
import { BreakRenderer, type Shown } from "../break/renderer.js";
import { SEG, type FieldMsg } from "../break/protocol.js";
import { CASES, field, grow, H as CELL, inPad, NX, NY, NZ, part, setBox, SIZE, topo, TOP, type Case } from "./cases.js";
import { crackMap } from "./loop.js";
import { fit, openStore, pack, type Run, type Store } from "./store.js";
import { ARROW, MeshRenderer, nozzle, props, pusher, strokes, surface } from "./mesh.js";
import type { ToMain, ToWorker } from "./worker.js";
import BuildWorker from "./worker.ts?worker&inline";
import storedJson from "./stored.json";

interface Held { weld: number; plane: number; peak: number; at: number }
interface Row { design: "stiff" | "solid" | "loop"; prog: string; iso: number; mass: number; unsupported: number; runs: Held[] }
interface Stored { rows: Row[]; won: number; start: string; rounds: { n: number; score: number; loads: number[]; mass: number; rho: string }[]; rho: { stiff: string; solid: string } }
const STORED = storedJson as unknown as Record<string, Stored>;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T, inp = (id: string) => $<HTMLInputElement>(id), sel = (id: string) => $<HTMLSelectElement>(id);
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`), status = (t: string, warn = false) => { $("status").textContent = t; $("status").className = warn ? "warn" : ""; };
const COL = ["var(--s0)", "var(--s1)", "var(--s2)", "var(--s3)"], MARGIN = 1.15, SPEED = 0.5, WELDS = [0.4, 0.6, 0.8];
const prog = (pose: "z" | "y", a: number, walls: number): Program => ({ name: "", pose, o: { density: 1, walls, skins: 0, angles: [a, -a] } });
const UPRIGHT = "y up, 2 walls, ±45", FLAT = "z up, 2 walls, ±45";
/** Each bracket's best flat program, by the 24 tried on its stiffest shape. */
const BESTS: Record<string, { key: string; walls: number; up: string; upWalls: number; upAngle: number }> = { shelf: { key: "z up, 2 walls, ±55", walls: 2, up: UPRIGHT, upWalls: 2, upAngle: 45 }, knock: { key: "z up, 2 walls, ±55", walls: 2, up: UPRIGHT, upWalls: 2, upAngle: 45 }, bridge: { key: "z up, 4 walls, ±55", walls: 4, up: UPRIGHT, upWalls: 2, upAngle: 45 } };
BESTS.own = { ...BESTS.bridge!, key: "", up: "" };
type A3 = [number, number, number];
/** Part axes as shown: on a floor x y z are right, up, toward you; on a wall the wall is on the right and x is up. */
const WORLD = { floor: { to: (p: readonly number[]): A3 => [p[0]!, p[1]!, p[2]!], from: (w: readonly number[]): A3 => [w[0]!, w[1]!, w[2]!] }, wall: { to: (p: readonly number[]): A3 => [-p[1]!, p[0]!, p[2]!], from: (w: readonly number[]): A3 => [w[1]!, -w[0]!, w[2]!] } };
const PRESET: Record<string, A3> = { down: [0, -1, 0], up: [0, 1, 0], left: [-1, 0, 0], right: [1, 0, 0], toward: [0, 0, 1], away: [0, 0, -1] };
/** vp (column major) times the renderer's frame (x, z, -y of the part) shown as `to`, then moved by `t` (part mm). */
const view = (vp: ArrayLike<number>, to: (p: readonly number[]) => A3, t: readonly number[] = [0, 0, 0]): Float32Array => {
  const cols = [to([1, 0, 0]), to([0, 0, 1]), to([0, -1, 0]), to(t)], o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[4 * c + r] = vp[r]! * cols[c]![0] + vp[4 + r]! * cols[c]![1] + vp[8 + r]! * cols[c]![2] + (c === 3 ? vp[12 + r]! : 0);
  return o;
};
async function unpack(s: string): Promise<Float32Array> { const b = Uint8Array.from(atob(s), (c) => c.charCodeAt(0)), o = new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).arrayBuffer()); return Float32Array.from(o, (v) => v / 63); }
interface Slot { title: string; kase: Case; program: Program; ticket: number; rho: Float32Array | null; iso: number | null; shown: Shown | null; field: FieldMsg | null; seg: GPUBuffer | null; n: number; mass: number; minutes: number; log: { x: number; held: number }[]; peak: number; at: number; now: number; broke: boolean; stop: number; done: boolean; error: string; mesh: { b: GPUBuffer; n: number } | null }
const fresh = (title: string, kase: Case, program: Program): Slot => ({ title, kase, program, ticket: 0, rho: null, iso: null, shown: null, field: null, seg: null, n: 0, mass: 0, minutes: 0, log: [], peak: 0, at: 0, now: 0, broke: false, stop: Infinity, done: false, error: "", mesh: null });

async function main() {
  const canvas = $<HTMLCanvasElement>("canvas");
  const gpu = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => status(e.message, true), onLost: () => status("The GPU was reset. Reload the page to continue.", true) }).catch(() => null);
  const info = gpu?.adapter.info as (GPUAdapterInfo & { isFallbackAdapter?: boolean }) | undefined, soft = !!info && (!!info.isFallbackAdapter || /swiftshader|llvmpipe|basic render/i.test(`${info.architecture} ${info.device} ${info.description}`));
  const device = gpu?.device ?? null, target = device ? configureCanvas(device, canvas) : null, R = device && target ? new BreakRenderer(device, target) : null, M = device && target ? new MeshRenderer(device, target) : null;
  /** The asymmetric case is left off: the optimizer abandons one of its mounts. */
  for (const c of CASES) if (STORED[c.id]) sel("case").add(new Option(c.name, c.id));
  let k: Case = CASES[0]!, S: Stored | null = STORED[k.id]!, slots: Slot[] = [], running = false, started = false, dirty = true, inflight = false, steps = 64, ticket = 0, picked = -1, chartDirty = true, scene: { b: GPUBuffer; n: number } | null = null, rig: Part, cols = 1, rows = 1, cur: Case = k, push = true, custom = false, arrow: { b: GPUBuffer; n: number } | null = null, aiming = false, placing = false, hot = false;
  /** The bracket the controls make. */
  let own: Case = { id: "own", name: "Your own", load: "", mounts: [15, 85], pin: [50, 47.5], dir: [0, -1, 0], rest: true, on: "floor", size: [100, 50, 15], grams: 18 };
  sel("case").add(new Option("Your own", "own"));
  const grams = () => k.grams ?? 18, stage = { now: 0, text: ["", "", ""] }, STAGES = ["1  Shape", "2  Print", "3  Break"];
  let print: Shown | null = null, segCpu: Float32Array | null = null, anim = { t0: 0, ms: 0 }, tip0: { b: GPUBuffer; n: number } | null = null, lines: { b: GPUBuffer; n: number } | null = null, store: Store | null = null, saved: Run[] = [], runId = "";
  interface Live { on: boolean; stop: boolean; rounds: { n: number; peak: number; rho: Float32Array; iso: number }[]; grip: TopoOpt | null }
  let live: Live = { on: false, stop: false, rounds: [], grip: null }, waits = new Map<number, (m: ToMain) => void>();
  const cam = new OrbitCamera({ yaw: 0.3, pitch: 0.16, distance: 200, target: [0, 0, 0], fovY: 0.5, near: 1, far: 3000, minDistance: 20, maxDistance: 1200 }), ctl = attachOrbitControls(canvas, cam, { claimPointer: (e) => grab(e) });
  const worker = new BuildWorker(), send = (m: ToWorker) => worker.postMessage(m), weld = () => Number(inp("weld").value);
  if (!R) { $("poster").hidden = false; $("cells").hidden = true; canvas.hidden = true; $("key").hidden = true; for (const id of ["go", "reset", "cut", "cutAt", "colour", "exag", "weld", "live", "force", "feet", "place"]) inp(id).disabled = true; status("This browser has no WebGPU, so nothing can be designed or broken here. The numbers shown are stored results.", true); }

  const row = (design: Row["design"], p: string) => S?.rows.find((r) => r.design === design && r.prog === p);
  const at = (r: Row, w = 0.6, plane = 2) => r.runs.find((q) => q.weld === w && q.plane === plane)!.peak;
  const beats = (a: Row, b: Row) => [2, 1].every((p) => WELDS.every((w) => at(a, w, p) > MARGIN * at(b, w, p)));
  const BEST = () => BESTS[k.id]!, isBest = () => row("loop", BEST().key)!, how = () => (k.on === "floor" ? "standing up" : "up from the wall");
  const dropPrint = () => { if (print) { print.placed.destroy(); print.uni.destroy(); print.puni.destroy(); print = null; } anim.ms = 0; };
  const makeSim = (s: Slot) => {
    if (!device || !R || !s.field || !s.seg) return;
    if (s === slots[2]) dropPrint();
    if (s.shown) R.drop(s.shown, true);
    const f = s.field, sim = new GpuFracture(device, breakModel({ ...f, rho: new Float32Array(0) }, gripFor(rig, s.program.pose, f.h[0]), padFor(rig, s.program.pose)), { speed: rig.speed * SPEED, ramp: 0.5 / SPEED, damping: 1 });
    s.shown = R.show(sim, s.seg, s.n, AXES[s.program.pose]); s.mesh?.b.destroy(); s.mesh = null;
    Object.assign(s, { log: [], peak: 0, at: 0, now: 0, broke: false, stop: Infinity, done: !sim.driven, error: sim.driven ? "" : "No plastic where the force is" }); dirty = chartDirty = true;
  };
  const clear = (s: Slot) => { if (s === slots[2]) dropPrint(); if (s.shown) R!.drop(s.shown, false); else s.seg?.destroy(); s.mesh?.b.destroy(); Object.assign(s, { shown: null, seg: null, field: null, mesh: null, log: [], peak: 0, now: 0, broke: false, done: false, stop: Infinity, error: "" }); };
  const build = (i: number) => { const s = slots[i]!; s.ticket = ++ticket; if (R && s.rho) send({ type: "print", slot: i, ticket: s.ticket, kase: s.kase, rho: s.rho, program: s.program, weld: weld(), iso: s.iso, grams: grams() }); };
  async function load() {
    live.stop = true; live = { on: false, stop: false, rounds: [], grip: null }; for (const s of slots) clear(s); slots = []; lines?.b.destroy(); lines = null; runId = ""; setBox(k.size ?? [100, 50, 15]);
    running = started = false; picked = S ? S.won : -1; cur = k; $("own").hidden = k.id !== "own"; ownUi(); aim(); sel("force").value = "asked"; sel("feet").value = k.rest ? "rest" : "bolt"; setPlacing(false);
    if (!S) {
      slots = [0, 1, 2].map((i) => fresh(["First round, printed " + how(), "First round, printed flat", "Designed here"][i]!, k, prog(i ? "z" : "y", i ? 55 : 45, i ? BEST().walls : 2))); orient(); const pads = new Float32Array(NX * NY * NZ); for (let c = 0; c < pads.length; c++) if (inPad(k, CELL * ((c % NX) + 0.5), CELL * ((Math.floor(c / NX) % NY) + 0.5))) pads[c] = 1;
      for (let i = 0; i < 3; i++) preview(i, pads); cells(); frame(); table(); curves(); rounds(); button(); liveUi(); note(); if (R) status("Set the bracket and its force, then press Design one here."); return;
    }
    const stored = S, up = row("stiff", BEST().up)!, fl = row("stiff", BEST().key)!, lo = isBest(), mine = k;
    slots = [fresh(`Stiffest shape, printed ${how()}`, k, prog("y", BEST().upAngle, BEST().upWalls)), fresh("Stiffest shape, printed its best way", k, prog("z", 55, BEST().walls)), fresh("Designed with printing in the loop", k, prog("z", 55, BEST().walls))];
    slots[0]!.iso = up.iso; slots[1]!.iso = fl.iso; slots[2]!.iso = lo.iso; [up, fl, lo].forEach((r, i) => { slots[i]!.mass = r.mass; });
    orient();
    cells(); frame(); table(); curves(); rounds(); button(); liveUi(); note(); dirty = chartDirty = true;
    if (!R) return;
    status("Slicing and rebuilding each print…");
    const [st, ro] = await Promise.all([unpack(stored.rho.stiff), unpack(stored.rounds[stored.won]!.rho)]); if (mine !== k) return;
    slots[0]!.rho = slots[1]!.rho = st; slots[2]!.rho = ro; preview(0, st, up.iso); preview(1, st, fl.iso); preview(2, ro, lo.iso); for (let i = 0; i < 3; i++) build(i);
  }
  const orient = () => { cam.yaw = k.on === "floor" ? 0.3 : -0.3; cam.pitch = 0.16; };
  const preview = (i: number, rho: ArrayLike<number>, iso = 0.5, tint: ArrayLike<number> | null = null) => { if (!M) return; const s = slots[i]!; if (!s) return; s.mesh?.b.destroy(); s.mesh = M.upload(surface(rho, tint, iso)); dirty = true; };
  const button = () => { inp("go").disabled = !R || (slots.length > 0 && !slots.some((s) => s.rho)); const over = slots.length > 0 && slots.every((s) => s.done); $("go").textContent = running ? "Pause" : over ? "Break again" : "Break them"; };
  worker.onerror = (e) => status(e.message || "The builder could not start in this browser", true);
  worker.onmessage = (ev: MessageEvent<ToMain>) => {
    const m = ev.data, s = slots[m.slot]; if (!s || s.ticket !== m.ticket) return;
    if (m.type === "error") { s.error = m.message; s.done = true; status(m.message, true); waits.get(m.ticket)?.(m); return; }
    if (m.seg && R) { if (m.slot === 2) { dropPrint(); segCpu = m.seg; } if (s.shown) { R.drop(s.shown, true); s.shown = null; } s.seg?.destroy(); s.seg = R.upload(m.seg); s.n = m.n; }
    Object.assign(s, { field: m.field, mass: m.mass, minutes: m.minutes, iso: m.iso }); makeSim(s); cells(); waits.get(m.ticket)?.(m); waits.delete(m.ticket);
    if (live.on) return;
    const ready = slots.every((q) => q.shown); status(ready ? `${slots.reduce((a, q) => a + q.shown!.sim.nE, 0).toLocaleString("en")} elements ready${soft ? ". This is a software GPU: breaking these will take a very long time" : ""}` : "Slicing and rebuilding each print…", soft);
    if (ready && !soft && !started) { started = running = true; button(); }
  };
  const cells = () => {
    const n = Math.max(1, slots.length), A = canvas.clientWidth / Math.max(1, canvas.clientHeight); let bestC = 1, bs = 0; const [w, h] = k.on === "floor" ? [122, 108] : [104, 122];
    for (let c = 1; c <= n; c++) { const r = Math.ceil(n / c), q = Math.min((A / c) / w!, 1 / r / h!); if (q > bs) { bs = q; bestC = c; } }
    cols = bestC; rows = Math.ceil(n / cols); const el = $("cells"); el.style.gridTemplate = `repeat(${rows},1fr) / repeat(${cols},1fr)`;
    el.innerHTML = slots.map((s, i) => live.on ? `<div class="cell${stage.now === i ? " on" : ""}">${STAGES[i]}<small id="g${i}">${esc(stage.text[i]!)}</small><b id="n${i}"></b></div>` : `<div class="cell"><i class="chip" style="background:${COL[i]}"></i>${esc(s.title)}<small>${s.mass ? `${s.mass.toFixed(1)} g${s.minutes ? ` · ${s.minutes.toFixed(0)} min to print` : ""}` : "&nbsp;"}</small><b id="n${i}"></b></div>`).join(""); nums(); dirty = true;
  };
  const nums = () => slots.forEach((s, i) => { const e = document.getElementById(`n${i}`); if (!e) return; if (live.on) { const g = document.getElementById(`g${i}`); if (g) g.textContent = stage.text[i]!; if (i < 2) { e.textContent = ""; return; } s = slots[2]!; } e.className = s.broke ? "broke" : ""; e.textContent = s.error || (s.broke ? `Broke at ${s.peak.toFixed(0)} N` : s.done && s.log.length ? `Held ${s.peak.toFixed(0)} N, did not snap` : s.log.length ? `${Math.max(0, s.now).toFixed(0)} N` : s.shown || !R || live.on || !s.rho ? "" : "Printing…"); });
  const frame = () => { const W = canvas.clientWidth / cols, H = canvas.clientHeight / rows; if (!(W > 0 && H > 0)) return; const fl = k.on === "floor"; cam.target = (fl ? [0, 8, 0] : [-8, -4, 0]) as never; cam.distance = cam.distanceToFrame(fl ? [-56, -9 - Math.max(SIZE[1] / 2, 25), -12] : [-17 - Math.max(SIZE[1] / 2, 25), -62, -12], fl ? [56, 27 + Math.max(SIZE[1] / 2, 25), 12] : [31, 62, 12], W / H, 1.06); cam.home = cam.state(); ctl.sync(); dirty = true; };

  function table() {
    $("tableBox").hidden = !S; if (!S) return;
    const list: { r: Row; name: string; c: number }[] = [];
    const add = (d: Row["design"], p: string, name: string, c: number) => { const r = row(d, p); if (r) list.push({ r, name, c }); };
    add("stiff", BEST().up, `Stiffest shape, printed ${how()}`, 0); add("stiff", FLAT, "Stiffest shape, flat, 2 walls, ±45° infill", -1); add("stiff", BEST().key, `Stiffest shape, flat, ${BEST().walls} walls, ±55° infill (best, or within 2% of it, of 24 flat programs)`, 1); add("solid", BEST().key, "Loop that breaks solid plastic, then printed the same way", -1); add("loop", BEST().key, "Loop that breaks the print", 2);
    list.sort((a, b) => at(b.r) - at(a.r)); const hi = Math.max(...list.flatMap(({ r }) => r.runs.map((q) => q.peak)));
    $("lead").textContent = "Stored runs, 18 g each. Line: weld strength 0.6. Band: every weld strength from 0.4 to 0.8 on both grids." + (custom ? " Under the load they were designed for, not the force set above." : "");
    $("table").innerHTML = list.map(({ r, name, c }, i) => { const v = r.runs.map((q) => q.peak), a = Math.min(...v), b = Math.max(...v), w = list.slice(i + 1).filter((o) => beats(r, o.r)), pc = (x: number) => ((100 * x) / hi).toFixed(1); return `<div class="row"><b style="font-weight:400">${c >= 0 ? `<i class="chip" style="background:${COL[c]}"></i>` : `<i class="chip" style="border:1px solid var(--muted)"></i>`}${esc(name)}</b><span>${at(r).toFixed(0)} N</span><div class="bar"><i style="left:${pc(a)}%;width:${pc(b - a)}%"></i><u style="left:${pc(at(r))}%"></u></div><small>${w.length ? `Ranked above: ${w.map((o) => esc(o.name.toLowerCase())).join("; ")}` : i < list.length - 1 ? "Too close to rank above the next" : ""}</small></div>`; }).join("");
    const up = row("stiff", BEST().up)!, fl = row("stiff", BEST().key)!, so = row("solid", BEST().key)!, lo = isBest(), g = (a: Row, b: Row) => { const q = [2, 1].flatMap((p) => WELDS.map((w) => at(a, w, p) / at(b, w, p))); return [Math.min(...q), Math.max(...q)] as const; }, say = (a: Row, b: Row) => { const [l, h] = g(a, b), f = (x: number) => `${x >= 1 ? "+" : "−"}${Math.abs(100 * (x - 1)).toFixed(0)}%`; return `${f(l)} to ${f(h)}`; };
    $("says").innerHTML = `<p>Same shape, printed the better way: <span style="color:var(--text)">${say(fl, up)}</span>${beats(fl, up) ? "" : ", not called"}.</p><p>The loop's shape over the stiffest shape, both printed the better way: <span style="color:var(--text)">${say(lo, fl)}</span>${beats(lo, fl) ? "" : ". Not above 15% everywhere, so not called"}.</p><p>Breaking the print in the loop instead of solid plastic: <span style="color:var(--text)">${say(lo, so)}</span>${beats(lo, so) ? "" : ". Not called"}.</p><p>Ranges run over weld strengths 0.4 to 0.8 and both grids.</p>`;
  }
  let W = 560; const H = 196, L = 46, B = 24, T = 10, nice = (x: number) => { const p = 10 ** Math.floor(Math.log10(x)); return p * ([1, 2, 2.5, 5, 10].find((q) => q * p >= x) ?? 10); };
  const axes = (x1: number, y1: number, xu: string, X: (v: number) => number, Y: (v: number) => number, dx: number, dy: number) => { let g = ""; for (let v = 0; v <= y1 + 1e-9; v += dy) g += `<line x1="${L}" x2="${W - 8}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)" stroke-width="${v ? 0.6 : 1}"/><text x="${L - 5}" y="${Y(v) + 4}" text-anchor="end">${+v.toFixed(2)}</text>`; for (let v = 0; v <= x1 + 1e-9 && X(v) < W - 70; v += dx) g += `<text x="${X(v)}" y="${H - 8}" text-anchor="middle">${+v.toFixed(2)}</text>`; return g + `<text x="${W - 8}" y="${H - 8}" text-anchor="end">${xu}</text><text x="${L + 4}" y="${T + 2}">N</text>`; };
  let scale = 1;
  function curves() {
    W = Math.max(260, $("curve").clientWidth); $("curveT").textContent = `Load against how far the force has moved. ${custom || !S ? says() : k.load}.`;
    const xs = slots.flatMap((s) => s.log.map((p) => p.x)), x1 = Math.max(1.5, ...xs), pk = Math.max(custom || !S ? 100 : at(isBest()), ...slots.map((s) => s.peak)) * 1.08, dy = nice(pk / 4), y1 = dy * Math.ceil(pk / dy), X = (v: number) => L + ((W - L - 8) * v) / x1, Y = (v: number) => H - B - ((H - B - T) * Math.max(-0.02 * y1, Math.min(v, y1))) / y1; scale = x1;
    let g = axes(x1, y1, "mm moved", X, Y, nice(x1 / 5), dy);
    slots.forEach((s, i) => { if (!s.log.length) return; g += `<polyline fill="none" stroke="${COL[i]}" stroke-width="2" stroke-linejoin="round" points="${s.log.map((p) => `${X(p.x).toFixed(1)},${Y(p.held).toFixed(1)}`).join(" ")}"/>`; if (s.broke) g += `<circle cx="${X(s.at)}" cy="${Y(s.peak)}" r="4" fill="${COL[i]}" stroke="var(--bg)" stroke-width="2"/><text x="${X(s.at) + (X(s.at) > W - 60 ? -7 : 7)}" y="${Y(s.peak) - 4}"${X(s.at) > W - 60 ? ' text-anchor="end"' : ""} style="fill:var(--text)">${s.peak.toFixed(0)}</text>`; });
    if (!xs.length) g += `<text x="${(W + L) / 2}" y="${H / 2}" text-anchor="middle">Press Break them to draw the load curves</text>`;
    $("curve").setAttribute("viewBox", `0 0 ${W} ${H}`); $("curve").innerHTML = g;
  }
  function rounds() {
    W = Math.max(260, $("rounds").clientWidth); const mine = live.on || live.rounds.length > 0 || !S, bare = !S || (mine && custom), pts = mine ? live.rounds.map((r) => ({ n: r.n, y: r.peak })) : S!.rounds.map((r) => ({ n: r.n, y: r.score })), w = live.on || live.rounds.length ? Math.min(0.8, Math.max(0.4, weld())) : 0.6, lerp = (r: Row) => { const a = w <= 0.6 ? 0.4 : 0.6, b = w <= 0.6 ? 0.6 : 0.8, t = (w - a) / 0.2; return mine ? (1 - t) * at(r, a) + t * at(r, b) : Math.cbrt(WELDS.reduce((m, q) => m * at(r, q), 1)); }, base = bare ? 1 : lerp(row("stiff", BEST().key)!), up = bare ? 1 : lerp(row("stiff", BEST().up)!);
    $("roundsT").textContent = mine ? "Your loop, round by round, at the weld strength set above. Click a dot to see that round." : `The stored loop, round by round (mean over weld strengths)${custom ? ", under the load it was designed for" : ""}. Click a dot to print and break that round.`;
    const pk = Math.max(base, ...pts.map((p) => p.y)) * 1.08, dy = nice(pk / 4), y1 = dy * Math.ceil(pk / dy), x1 = Math.max(mine ? 6 : 1, ...pts.map((p) => p.n)), X = (v: number) => L + 10 + ((W - L - 24) * v) / x1, Y = (v: number) => H - B - ((H - B - T) * v) / y1;
    let g = axes(x1, y1, "round", X, Y, Math.max(1, Math.round(x1 / 12)), dy);
    for (const [v, t, c] of (bare ? [] : ([[base, "stiffest shape, its best way", 1], [up, `stiffest shape, ${how()}`, 0]] as [number, string, number][]))) g += `<line x1="${L}" x2="${W - 8}" y1="${Y(v)}" y2="${Y(v)}" stroke="${COL[c]}" stroke-width="1.5" stroke-dasharray="5 4"/><text x="${W - 10}" y="${Y(v) + (c === 1 ? 14 : -5)}" text-anchor="end">${t}</text>`;
    g += `<polyline fill="none" stroke="var(--s2)" stroke-width="1.5" points="${pts.map((p) => `${X(p.n)},${Y(p.y)}`).join(" ")}"/>` + pts.map((p) => `<circle class="dot" data-i="${p.n}" cx="${X(p.n)}" cy="${Y(p.y)}" r="${p.n === picked ? 7 : 5}" fill="var(--s2)" stroke="${p.n === picked ? "var(--text)" : "var(--bg)"}" stroke-width="2"/>`).join("");
    if (mine && !pts.length && live.on) g += `<text x="${(W + L) / 2}" y="${T + 14}" text-anchor="middle">First round on its way</text>`;
    $("rounds").setAttribute("viewBox", `0 0 ${W} ${H}`); $("rounds").innerHTML = g;
  }
  // A jump of a quarter of the peak between two reads is a loose piece kicking its support, not load carried: see kick.
  const tip = (e: PointerEvent, html: string) => { const t = $("tip"); t.hidden = !html; if (!html) return; t.innerHTML = html; t.style.left = `${Math.min(innerWidth - t.offsetWidth - 8, e.clientX + 14)}px`; t.style.top = `${Math.max(4, e.clientY - t.offsetHeight - 10)}px`; };
  $("rounds").addEventListener("pointermove", (e) => { const d = (e.target as Element).closest(".dot") as SVGElement | null; if (!d) return tip(e, ""); const n = Number(d.dataset.i), lr = live.rounds.find((r) => r.n === n), q = S?.rounds[n]; tip(e, lr ? `Round ${n}: ${lr.peak.toFixed(0)} N` : q ? `Round ${n}${n === 0 ? `: the ${S!.start === "strength" ? "shape grown against its own crack estimate" : "stiffest printable shape"}` : ""}<br>${q.loads.map((v, i) => `${v.toFixed(0)} N at weld strength ${WELDS[i]}`).join("<br>")}` : ""); });
  const showRound = async (n: number) => {
    if (!R || live.on) return; const lr = live.rounds.find((r) => r.n === n), kk = k; picked = n; const rho = lr?.rho ?? (await unpack(S!.rounds[n]!.rho)); if (kk !== k || live.on || picked !== n) return;
    const s = slots[2]!; clear(s); s.rho = rho; s.kase = lr ? cur : k; s.title = lr ? `Designed here, round ${n}` : n === S!.won ? "Designed with printing in the loop" : `The loop, round ${n}`; s.iso = lr ? lr.iso : n === S!.won ? isBest().iso : null; s.mass = s.minutes = 0; preview(2, rho, s.iso ?? 0.53); running = started = false; slots.slice(0, 2).forEach(makeSim); build(2); cells(); rounds(); button(); status("Printing that round…");
  };
  $("rounds").addEventListener("click", (e) => { const d = (e.target as Element).closest(".dot") as SVGElement | null; if (d) void showRound(Number(d.dataset.i)); });
  $("curve").addEventListener("pointermove", (e) => { W = Math.max(260, $("curve").clientWidth); const r = $("curve").getBoundingClientRect(), x = ((((e.clientX - r.left) / r.width) * W - L) / (W - L - 8)) * scale; if (x < 0 || !slots.some((s) => s.log.length)) return tip(e, ""); tip(e, `${x.toFixed(2)} mm<br>` + slots.map((s, i) => { const p = s.log.reduce<{ x: number; held: number } | null>((a, q) => (!a || Math.abs(q.x - x) < Math.abs(a.x - x) ? q : a), null); return p && Math.abs(p.x - x) < 0.1 ? `<i class="chip" style="background:${COL[i]}"></i>${p.held.toFixed(0)} N<br>` : ""; }).join("")); });
  for (const id of ["rounds", "curve"]) $(id).addEventListener("pointerleave", (e) => tip(e as PointerEvent, ""));

  const liveUi = () => { $("live").textContent = live.on ? "Stop" : live.rounds.length ? "Design another" : "Design one here"; };
  /** The loop of loop.ts, drawn as it goes; one weld strength, the one set above. */
  async function designHere() {
    if (!device || !R || live.on) return;
    setPlacing(false); lock(true); runId = newId(); stage.now = 0; stage.text = ["", "", ""]; segCpu = null; const me: Live = (live = { on: true, stop: false, rounds: [], grip: null }), s = slots[2]!, kk = k, cc = cur, w = weld(); s.title = "Designed here, with printing in the loop"; s.kase = cc; running = false; started = true; picked = -1; clear(s); s.ticket = ++ticket; s.mass = s.minutes = 0; s.iso = null; liveUi(); key(); cells(); rounds(); button();
    const halt = () => me.stop || live !== me || kk !== k, say = (i: number, x: string) => { if (stage.now !== i) { stage.now = i; stage.text[i] = x; cells(); } stage.text[i] = x; status(`${STAGES[i]!.slice(3)}: ${x}`); nums(); }, paint = async (t: TopoOpt, was: ArrayLike<number> | null, cracked: ArrayLike<number> | null) => {
      preview(0, t.rho, 0.4, was ? Float32Array.from(t.rho, (v, c) => (v - was[c]! > 0.25 ? 2 : 0)) : null);
      if (M) { lines?.b.destroy(); lines = M.upload(strokes(t.rho, SIZE[2], (c) => t.principal(c), was, cracked)); } dirty = true; await new Promise(requestAnimationFrame);
    }, g = new GpuTopo(device, 3e-4), T0 = performance.now();
    try {
      const t = (me.grip = new TopoOpt(topo(cc, { volume: (0.2 * grams() * 75000) / (18 * SIZE[0] * SIZE[1] * SIZE[2]), up: 2, objective: "stiffness", weld: w }), g.solve));
      await grow(t, "stiffness", async (i) => { if (halt()) throw new Error("stopped"); say(0, `growing from nothing, step ${i + 1} of 120`); if (i % 2 === 0) await paint(t, null, null); }); t.beta = 4; await paint(t, null, null);
      let last: Float64Array | null = null, best = { peak: 0, x: t.x.slice(), w: t.weight.slice(), cracked: null as Float64Array | null }, gain = 1.5;
      for (let n = 0; n < 12 && !halt(); n++) {
        if (n > 0) {
          if (n === 1) { t.objective = "strength"; const e = await t.evaluate(); t.objective = "both"; t.mix = { c: e.compliance, p: e.pnorm!, share: 1 }; }
          for (let c = 0; c < t.n; c++) if (t.weight[c]! > 0) t.weight[c] = Math.min(6, t.weight[c]! * (1 + gain * last![c]!));
          const was = Float32Array.from(t.rho); t.sharpen(t.beta); for (let q = 0; q < 12; q++) { if (halt()) throw new Error("stopped"); say(0, `round ${n}: moving plastic to where it cracked`); await t.step(0.05); await paint(t, was, last); }
        }
        const rho = Float32Array.from(t.forward(t.x).rho); s.rho = rho; s.iso = null; say(1, `round ${n}: slicing to ${grams()} g`); const tk = ticket + 1, done = new Promise<ToMain>((r) => waits.set(tk, r)); build(2); const m = await done; if (halt()) throw new Error("stopped"); if (m.type === "error") throw new Error(m.message);
        if (R && s.shown) { const sh = s.shown; print = R.show(sh.sim, sh.seg, sh.n, sh.axes); anim = { t0: performance.now(), ms: 4500 }; while (performance.now() - anim.t0 < anim.ms && !halt()) { say(1, `round ${n}: ${laid()}`); dirty = true; await new Promise((r) => setTimeout(r, 40)); } say(1, `round ${n}: ${s.mass.toFixed(1)} g, ${s.minutes.toFixed(0)} min to print`); anim.ms = 0; }
        if (halt()) throw new Error("stopped"); say(2, `round ${n}: loading it until it breaks`); running = true; button(); while (!s.done && !halt()) await new Promise((r) => setTimeout(r, 60)); running = false; if (halt()) throw new Error("stopped"); while (inflight) await new Promise((r) => setTimeout(r, 20));
        const sim = s.shown!.sim, st = await sim.states(), f = sim.model, worst = new Float32Array(sim.nE), xyz = new Float32Array(3 * sim.nE); for (let e = 0; e < sim.nE; e++) { const c = sim.cell[e]!; worst[e] = Math.max(st[4 * e]!, st[4 * e + 1]!, st[4 * e + 2]!); xyz.set([f.origin[0] + f.h[0] * ((c % f.nx) + 0.5), f.origin[1] + f.h[1] * ((Math.floor(c / f.nx) % f.ny) + 0.5), f.origin[2] + f.h[2] * (Math.floor(c / (f.nx * f.ny)) + 0.5)], 3 * e); }
        last = crackMap({ worst, xyz }, "z"); me.rounds.push({ n, peak: s.peak, rho, iso: s.iso ?? 0.53 }); stage.text[2] = `round ${n}`; picked = n; cells(); rounds(); void save();
        $("liveText").textContent = `Round ${n}: ${s.peak.toFixed(0)} N. Best so far ${Math.max(...me.rounds.map((r) => r.peak)).toFixed(0)} N, ${((performance.now() - T0) / 60000).toFixed(1)} min in. The first round is the stiffest printable shape.`;
        if (s.peak > best.peak) best = { peak: s.peak, x: t.x.slice(), w: t.weight.slice(), cracked: last }; else if (s.peak < 0.9 * best.peak) { t.x = best.x.slice(); t.weight = best.w.slice(); last = best.cracked; gain *= 0.6; }
        await new Promise((r) => setTimeout(r, 900));
      }
      if (!halt()) status(`Loop finished: ${me.rounds.length} rounds in ${((performance.now() - T0) / 60000).toFixed(1)} min. The best of many noisy rounds is partly luck.`);
    } catch (e) { if ((e as Error).message !== "stopped") status((e as Error).message, true); else status("Stopped. Rounds so far are kept on the chart."); }
    if (live === me) void save(true); g.destroy(); me.on = false; running = false; lines?.b.destroy(); lines = null; slots[0]!.mesh?.b.destroy(); slots[0]!.mesh = null; dropPrint(); lock(false); if (live === me) { liveUi(); if (!me.rounds.length) { void load(); } else landed(cc); } key(); return;
  }
  $("live").onclick = () => { if (live.on) { live.stop = true; $("live").textContent = "Stopping…"; } else void designHere(); };
  const key = () => { const c = sel("colour").selectedIndex; if (live.on) { $("key").innerHTML = `<u style="background:#ff9e33;margin-left:0"></u>pulled<u style="background:#4d9efa"></u>pushed<u style="background:#29ad73"></u>plastic added<u style="background:#736685"></u>removed<u style="background:#f5432f"></u>cracked last time<br>Print: ${wheel()}`; return; }
    $("key").innerHTML = c === 0 ? `no load<i></i>at its strength<u style="background:#f5432f"></u>cracked` : c === 1 ? `<u style="background:#faedc7;margin-left:0"></u>bead snapped<u style="background:#d95926"></u>beads pulled apart<u style="background:#3987e5"></u>layers split` : c === 3 ? `The bond closest to breaking. <u style="background:#faedc7"></u>the bead itself<u style="background:#d95926"></u>side by side beads<u style="background:#3987e5"></u>layers. Brighter: closer` : `Beads lie ${wheel()}`; };
  /** Bead directions on the bed, drawn and coloured as the beads are. */
  const wheel = () => [0, 30, 60, 90, 120, 150].map((d) => { const t = d / 180, h = [0.08, 0.4, 0.72].map((o) => Math.round(255 * Math.min(1, 1.1 * (0.56 + 0.32 * Math.cos(2 * Math.PI * (t + o)))))), a = (d * Math.PI) / 180; return `<svg style="display:inline-block;width:20px;height:16px;vertical-align:middle" viewBox="-10 -8 20 16"><line x1="${-7 * Math.cos(a)}" y1="${7 * Math.sin(a)}" x2="${7 * Math.cos(a)}" y2="${-7 * Math.sin(a)}" stroke="rgb(${h})" stroke-width="3.2" stroke-linecap="round"/></svg>`; }).join("");
  const laidN = () => { const n = slots[2]!.n; return Math.max(1, Math.min(n, Math.round((n * (performance.now() - anim.t0)) / Math.max(1, anim.ms)))); };
  const laid = () => { if (!segCpu) return ""; const o = SEG * (laidN() - 1), z = segCpu[o + 2]! + segCpu[o + 7]! / 2, deg = ((Math.round((segCpu[o + 11]! * 180) / Math.PI) % 180) + 180) % 180; return `layer ${Math.max(1, Math.round(z / 0.3))} of ${Math.round(SIZE[2] / 0.3)}, bead at ${deg}°`; };
  const newId = () => crypto.randomUUID() as string, gpuName = () => [info?.vendor, info?.architecture].filter(Boolean).join(" ");
  const put = (r: Run, shapes?: Record<string, string>) => store?.save(r, shapes).catch((e) => { $("savedT").textContent = `Could not save that run (${(e as { code?: string; message?: string }).code ?? (e as Error).message}).`; }) ?? Promise.resolve();
  let lastForce = "", saving: Promise<unknown> = Promise.resolve(); const packed = new Map<string, Record<string, string>>();
  /** After the first round, each better one and the last: closing the page loses little, and the store is not written every 20 s. */
  const save = (end = false) => { if (!store || !live.rounds.length) return; const top = live.rounds.reduce((a, r) => (r.peak > a.peak ? r : a)); if (!end && live.rounds.at(-1) !== top) return; const id = runId, rs = live.rounds.slice(), w = weld(), kase = { ...cur, size: [...SIZE] as unknown as Case["size"], grams: grams() }, base = k.id; saving = saving.then(async () => { const p = packed.get(id) ?? {}; for (const r of rs) p[r.n] ??= await pack(r.rho); packed.set(id, p); const best = rs.reduce((a, r) => (r.peak > a.peak ? r : a)).n; await put({ v: 1, id, kind: "design", at: new Date().toISOString(), base, kase, weld: w, gpu: gpuName(), rounds: rs.map((r) => ({ n: r.n, peak: Math.round(r.peak), iso: r.iso })), peaks: [] }, fit(p, [0, best])); }); };
  /** A force you set, on the shapes shown. The page's own opening run is not kept: it is the same every time. */
  const saveForce = () => { const same = JSON.stringify([k.id, cur, weld(), slots.map((s) => s.title)]); if (same === lastForce) return; lastForce = same; if (!store || live.on || live.rounds.length || !custom || slots.some((s) => !s.log.length)) return; void put({ v: 1, id: newId(), kind: "force", at: new Date().toISOString(), base: k.id, kase: { ...cur, size: [...SIZE] as unknown as Case["size"], grams: grams() }, weld: weld(), gpu: gpuName(), rounds: [], peaks: slots.map((s) => ({ title: s.title, peak: Math.round(s.peak), broke: s.broke })) }); };
  const listRuns = () => {
    const el = $("saved"); el.textContent = ""; if (!saved.length && store) el.append(Object.assign(document.createElement("p"), { textContent: "None yet. Every design, and every force you set, is added here." }));
    for (const r of saved.slice(0, 60)) { const b = document.createElement("button"), best = r.kind === "design" ? Math.max(0, ...r.rounds.map((q) => q.peak)) : 0, name = CASES.find((c) => c.id === r.base)?.name ?? "Your own", line = (t: string) => { const e = document.createElement("small"); e.textContent = t; b.append(e); }; b.className = "run"; b.append(Object.assign(document.createElement("span"), { textContent: r.kind === "design" ? `${name}: designed, ${r.rounds.length} round${r.rounds.length === 1 ? "" : "s"}, best ${best} N` : `${name}: ${r.peaks.map((p) => p.peak).join(" / ")} N` })); line(`${sayOf(r.kase).replace(/^Pushed/, "Force")}, weld ${r.weld.toFixed(2)}, ${r.kase.grams} g · ${new Date(r.at).toLocaleString()}`); b.onclick = () => void openRun(r); el.append(b); if (store?.link) { const c = document.createElement("button"), u = store.link(r.id); c.className = "copy"; c.textContent = "Copy link"; c.onclick = () => void navigator.clipboard.writeText(u).then(() => { c.textContent = "Copied"; }, () => { c.textContent = u; }); el.append(c); } }
  };
  async function openRun(r: Run) {
    if (live.on) return; const shapes = r.kind === "design" ? await store!.shapes(r.id).catch(() => ({}) as Record<string, string>) : {}; if (live.on) return;
    const c = CASES.find((q) => q.id === r.base && STORED[q.id]); if (c) k = c; else { own = { ...r.kase, id: "own", name: "Your own" }; k = own; } S = STORED[k.id] ?? null; sel("case").value = k.id; inp("weld").value = String(r.weld); labels(); await load(); if (live.on) return;
    cur = { ...k, pin: r.kase.pin, dir: r.kase.dir, rest: r.kase.rest }; aim(); sel("force").value = custom ? "dragged" : "asked"; sel("feet").value = cur.rest ? "rest" : "bolt";
    if (r.kind === "force") { apply(); return; }
    const got = (await Promise.all(r.rounds.map(async (q) => ({ ...q, rho: shapes[q.n] ? await unpack(shapes[q.n]!).catch(() => null) : null })))).filter((q): q is typeof q & { rho: Float32Array } => q.rho?.length === NX * NY * NZ);
    if (!got.length) { status("That run's shapes could not be read.", true); return; }
    live = { on: false, stop: false, rounds: got, grip: null }; runId = r.id; landed(cur); $("liveText").textContent = `Saved ${new Date(r.at).toLocaleString()}: best ${Math.max(...got.map((q) => q.peak))} N.`;
  }
  /** A finished or reopened loop: its first round printed two ways beside its best. */
  const landed = (cc: Case) => { liveUi(); if (custom || !S) [0, 1].forEach((i) => { const q = slots[i]!, f = live.rounds[0]!; clear(q); Object.assign(q, { kase: cc, rho: f.rho, iso: null, mass: 0, minutes: 0, title: `First round, printed ${i ? "flat" : how()}`, program: prog(i ? "z" : "y", i ? 55 : 45, i ? BEST().walls : 2) }); preview(i, q.rho!, 0.53); build(i); }); cells(); rounds(); button(); note(); key(); void showRound(live.rounds.reduce((a, r) => (r.peak > a.peak ? r : a)).n); };
  const ownUi = () => { if (k.id !== "own") return; sel("oH").value = String(own.size![1]); sel("oT").value = String(own.size![2]); sel("oOn").value = own.on; inp("oA").value = String(own.mounts[0]); inp("oB").value = String(own.mounts[1]); inp("oG").value = String(own.grams); ownLabels(); };
  const ownLabels = () => { $("oAV").textContent = `${inp("oA").value} mm`; $("oBV").textContent = `${inp("oB").value} mm`; $("oGV").textContent = `${inp("oG").value} g`; };
  const ownSet = () => { if (live.on || k.id !== "own") return; let a = Number(inp("oA").value), b = Number(inp("oB").value); if (b - a < 20) { if (b < 60) b = a + 20; else a = b - 20; } const y = Number(sel("oH").value), top = own.pin[1] === own.size![1] - 2.5; own = { ...own, pin: [cur.pin[0], top && cur.pin[1] === own.pin[1] ? y - 2.5 : Math.min(cur.pin[1], y - 2.5)], dir: cur.dir, rest: cur.rest, size: [100, y, Number(sel("oT").value)] as const, mounts: [a, b], on: sel("oOn").value as "floor", grams: Number(inp("oG").value) }; if (own.on !== k.on) own.dir = WORLD[own.on].from(WORLD[k.on].to(cur.dir)); k = own; void load(); };
  for (const id of ["oH", "oT", "oOn", "oA", "oB", "oG"]) { inp(id).onchange = ownSet; inp(id).oninput = ownLabels; }
  const labels = () => { $("exagV").textContent = `${inp("exag").value}×`; $("weldV").textContent = weld().toFixed(2); };
  /** Direction, place and feet of the force. The shapes shown stay; what they are asked to hold changes. */
  const show = () => WORLD[k.on], moved = () => { const l = Math.hypot(...k.dir), m = Math.hypot(...cur.dir); return cur.rest !== k.rest || cur.pin.some((v, i) => v !== k.pin[i]) || cur.dir.some((v, i) => Math.abs(v / m - k.dir[i]! / l) > 1e-3); };
  const says = () => sayOf(cur, push), sayOf = (cur: Case, push = true) => { const w = WORLD[cur.on].to(cur.dir), l = Math.hypot(...w), [x, y, z] = w.map((v) => v / l) as A3, name = Object.entries(PRESET).find(([, d]) => d[0] * x + d[1] * y + d[2] * z > 0.999)?.[0], words: Record<string, string> = { down: "straight down", up: "straight up", left: "left", right: "right", toward: "toward you", away: "away from you" }, side = Math.abs(z) > 0.02 ? `, ${(Math.abs(Math.asin(z)) * 57.2958).toFixed(0)}° ${z > 0 ? "toward you" : "away from you"}` : ""; return `${push ? "Pushed" : "Pulled"} ${name ? words[name] : `${Math.abs(x) < 0.01 && y < 0 ? "down" : `${(Math.abs(Math.atan2(x, -y)) * 57.2958).toFixed(0)}° ${x >= 0 ? "right" : "left"} of straight down`}${side}`}, ${cur.rest ? "standing on two feet that can turn and slide" : "bolted down"}`; };
  const outward = () => { const d = cur.dir, w = show().to(d), l = Math.hypot(...d); if (Math.abs(w[2]) > 0.8 * l) return w[2] < 0; if (k.on === "floor" && Math.abs(w[1]) > 0.3 * l) return w[1] < 0; const o = [cur.pin[0] - SIZE[0] / 2, cur.pin[1] - SIZE[1] / 2]; return d[0] * o[0]! / SIZE[0] + d[1] * o[1]! / SIZE[1] < -1e-6; };
  const draw = () => { if (M) { arrow?.b.destroy(); arrow = M.upload(pusher(cur, push)); scene?.b.destroy(); scene = M.upload(props(cur)); } dirty = true; };
  const aim = (keep = false) => { if (!keep) push = outward(); custom = moved(); rig = part(cur, () => 0, 0.5); rig.stop = 6; draw(); };
  const note = () => { $("note").textContent = !S && !slots.some((s) => s.rho) ? `${says()}. Nothing designed for this yet.` : custom ? live.rounds.length ? `${says()}. The shapes on show were grown here for this load.` : `${says()}. The shapes were designed for another load; press Design one here to grow one for this.` : `${says()}. This is the load the shapes were designed for.`; };
  const apply = (keep = false) => { if (live.on) return; aim(keep); note(); if (live.rounds.length) { live = { on: false, stop: false, rounds: [], grip: null }; picked = -1; liveUi(); note(); } running = false; for (const s of slots) makeSim(s); if (slots.every((s) => s.shown) && !soft && slots.some((s) => !s.done)) running = started = true; button(); cells(); rounds(); table(); chartDirty = true; };
  const lock = (v: boolean) => { for (const id of ["weld", "case", "force", "feet", "place", "reset", "oH", "oT", "oOn", "oA", "oB", "oG"]) inp(id).disabled = v; };
  const setPlacing = (v: boolean) => { placing = v; $("place").textContent = v ? "Click a part…" : "Move it"; canvas.style.cursor = v ? "crosshair" : ""; };
  /** The view under the pointer, and its ray in part mm. */
  const under = (e: PointerEvent) => { const r = canvas.getBoundingClientRect(), w = r.width / cols, h = r.height / rows, c = Math.floor((e.clientX - r.left) / w), q = Math.floor((e.clientY - r.top) / h), ray = cam.ray((2 * (e.clientX - r.left - c * w)) / w - 1, 1 - (2 * (e.clientY - r.top - q * h)) / h, w / h), f = show().from, o = f(ray.origin).map((v, i) => v + SIZE[i]! / 2); return { i: Math.min(slots.length - 1, c + cols * q), o, d: f(ray.direction), px: (cam.distance * Math.tan(cam.fovY / 2) * 2) / h }; };
  const handle = (): A3 => { const l = Math.hypot(...cur.dir), s = push ? -ARROW + 3 : ARROW - 5; return [cur.pin[0] + (cur.dir[0] * s) / l, cur.pin[1] + (cur.dir[1] * s) / l, SIZE[2] / 2 + (cur.dir[2] * s) / l]; };
  const near = (e: PointerEvent) => { const u = under(e), h = handle(), v = h.map((x, i) => x - u.o[i]!), t = v.reduce((a, x, i) => a + x * u.d[i]!, 0); return Math.hypot(...v.map((x, i) => x - t * u.d[i]!)) < Math.max(5, 14 * u.px); };
  function grab(e: PointerEvent): boolean {
    if (e.button !== 0 || live.on || !slots.length) return false;
    if (placing) {
      const u = under(e), s = slots[u.i]!; if (!s.rho) { const t = (SIZE[2] / 2 - u.o[2]!) / u.d[2]!, g = (v: number, a: number, b: number) => Math.min(b, Math.max(a, Math.round(v / 1.25) * 1.25)); cur = { ...cur, pin: [g(u.o[0]! + t * u.d[0]!, 6.25, SIZE[0] - 6.25), g(u.o[1]! + t * u.d[1]!, 7.5, TOP)] }; setPlacing(false); apply(); if (k.id === "own") ownSet(); return true; } const F = field(s.rho), iso = s.iso ?? 0.53, kk = s.kase;
      for (let t = 20; t < 900; t += 0.4) { const p = u.o.map((v, i) => v + t * u.d[i]!); if (p.some((v, i) => v < 0 || v > SIZE[i]!)) continue; if (inPad(kk, p[0]!, p[1]!) || F(p[0]!, p[1]!, p[2]!) > iso) { const g = (v: number, a: number, b: number) => Math.min(b, Math.max(a, Math.round(v / 1.25) * 1.25)); cur = { ...cur, pin: [g(p[0]!, 6.25, SIZE[0] - 6.25), g(p[1]!, 7.5, TOP)] }; setPlacing(false); apply(); return true; } }
      return true;
    }
    if (!near(e)) return false;
    aiming = true; running = false; button(); for (const s of slots) if (s.log.length) makeSim(s); cells(); return true;
  }
  addEventListener("pointermove", (ev) => {
    const e = ev as PointerEvent;
    if (!aiming) { if (e.target === canvas && !placing && !live.on && slots.length) { const h = near(e); if (h !== hot) { hot = h; canvas.style.cursor = h ? "grab" : ""; } } return; }
    // In the plane through the point of force that faces the viewer; held to 5 degree steps in that plane.
    const u = under(e), n = show().from(cam.basis().forward), c = [cur.pin[0], cur.pin[1], SIZE[2] / 2], t = c.reduce((a, v, i) => a + (v - u.o[i]!) * n[i]!, 0) / u.d.reduce((a, v, i) => a + v * n[i]!, 0), v = show().to(c.map((q, i) => (u.o[i]! + t * u.d[i]! - q) * (push ? -1 : 1))), b = cam.basis(), dot = (a: readonly number[], q: readonly number[]) => a[0]! * q[0]! + a[1]! * q[1]! + a[2]! * q[2]!, st = Math.PI / 36, a = Math.round(Math.atan2(dot(v, b.up), dot(v, b.right)) / st) * st;
    // A view from almost in front means in the part's own plane: only a deliberate orbit swings the force sideways.
    const flat = Math.abs(b.forward[2]) > 0.8, R = flat ? [Math.sign(-b.forward[2]), 0, 0] : b.right, Up = flat ? [0, 1, 0] : b.up;
    cur = { ...cur, dir: show().from([0, 1, 2].map((i) => Math.cos(a) * R[i]! + Math.sin(a) * Up[i]!)) }; aim(true); sel("force").value = custom ? "dragged" : "asked"; note();
  });
  addEventListener("pointerup", () => { if (!aiming) return; aiming = false; apply(true); });
  sel("force").onchange = () => { const v = sel("force").value; if (v === "dragged") return; cur = v === "asked" ? { ...cur, dir: k.dir, pin: k.pin } : { ...cur, dir: show().from(PRESET[v]!) }; apply(); };
  sel("feet").onchange = () => { cur = { ...cur, rest: sel("feet").value === "rest" }; apply(); };
  $("place").onclick = () => { if (live.on) return; if (!placing) { running = false; for (const s of slots) if (s.log.length) makeSim(s); button(); cells(); } setPlacing(!placing); };
  sel("case").onchange = () => { const id = sel("case").value; if (id === "own") { own = { ...own, ...cur, id: "own", name: "Your own", size: [...SIZE] as unknown as Case["size"], grams: grams() }; k = own; } else k = CASES.find((c) => c.id === id)!; S = STORED[k.id] ?? null; void load(); };
  $("go").onclick = () => { if (live.on) return; if (slots.every((s) => s.done)) { for (const s of slots) makeSim(s); running = true; cells(); } else running = !running; started = true; button(); };
  $("reset").onclick = () => { if (live.on) return; running = false; for (const s of slots) makeSim(s); button(); cells(); };
  sel("colour").onchange = () => { key(); dirty = true; }; sel("cut").onchange = inp("cutAt").oninput = () => { dirty = true; }; inp("exag").oninput = () => { labels(); dirty = true; };
  inp("weld").oninput = labels; inp("weld").onchange = () => { running = started = false; slots.forEach((s, i) => { if (!s.field) return build(i); s.ticket = ++ticket; send({ type: "weld", slot: i, ticket: s.ticket, weld: weld() }); }); button(); };
  new ResizeObserver(() => { cells(); frame(); rounds(); chartDirty = true; }).observe(canvas); canvas.addEventListener("pointermove", () => { dirty = true; }); canvas.addEventListener("wheel", () => { dirty = true; });

  const advance = async () => {
    inflight = true; const t0 = performance.now(), act = slots.filter((s, i) => s.shown && !s.done && (!live.on || i === 2)), lo = Math.min(...act.map((s) => s.shown!.sim.travel)), go = act.filter((s) => s.shown!.sim.travel <= lo + 1e-3 || s.shown!.sim.travel < lo * 1.004), sims = go.map((s) => ({ s, sim: s.shown!.sim }));
    for (const { sim } of sims) for (let q = steps; q > 0; q -= 256) sim.step(Math.min(q, 256));
    const rd = await Promise.all(sims.map(({ sim }) => sim.read().catch(() => null)));
    sims.forEach(({ s, sim }, i) => { const r = rd[i]; if (!r || s.shown?.sim !== sim) return; s.now = r.held; const was = s.log.at(-1)?.held ?? 0, kick = r.travel > 0.5 && r.held > was + 0.25 * s.peak; if (!s.broke) s.log.push({ x: r.travel, held: r.held }); if (!s.broke && r.held > s.peak && !kick) { s.peak = r.held; s.at = r.travel; } if (!s.broke && r.travel > 0.15 && r.held < 0.5 * s.peak) { s.broke = true; s.stop = r.travel + (live.on ? 0.04 : 0.1); cells(); } if (r.travel > s.stop || r.travel > rig.stop) { s.done = true; cells(); } });
    const ms = performance.now() - t0; if (ms < 90) steps = Math.min(1024, Math.round(steps * 1.25)); else if (ms > 220) steps = Math.max(32, Math.round(steps * 0.7));
    if (!live.on) { if (slots.every((s) => s.done)) { running = false; button(); saveForce(); status(`${slots.every((s) => s.broke) ? "All three broken" : "Done"}. Load curves and cracks are from this run on your GPU${info?.vendor ? ` (${[info.vendor, info.architecture].filter(Boolean).join(" ")})` : ""}.`); } else status(`Loading: ${lo.toFixed(2)} mm`); }
    dirty = chartDirty = true; inflight = false;
  };
  let last = performance.now(), lastChart = 0;
  const tick = (now: number) => {
    const dt = Math.min(0.1, (now - last) / 1e3); last = now; const was = JSON.stringify(cam.state()); ctl.update(dt); if (JSON.stringify(cam.state()) !== was) dirty = true;
    if (running && !inflight && slots.some((s, i) => s.shown && !s.done && (!live.on || i === 2))) void advance();
    if (dirty && R && M) {
      dirty = false; const ax = Number(sel("cut").value), q = Number(inp("cutAt").value), cut = ax < 0 ? null : { axis: ax, at: ax === 2 ? (1 - q) * SIZE[2] : q * SIZE[ax]!, keep: (ax === 1 ? -1 : 1) as 1 | -1 }, cv = [0, 0, 0, 1]; if (cut) { cv[cut.axis] = cut.keep; cv[3] = cut.keep * (cut.at - SIZE[cut.axis]! / 2); }
      if (print && anim.ms && segCpu && tip0) dirty = true;
      R.draw(live.on ? [null, print, anim.ms ? null : slots[2]!.shown] : slots.map((s) => s.shown), cols, rows, { viewProj: (a: number) => view(cam.viewProj(a) as ArrayLike<number>, show().to) } as unknown as OrbitCamera, { size: SIZE, exaggerate: Number(inp("exag").value), colour: sel("colour").selectedIndex, cut, each: (i) => (live.on && i === 1 ? { exaggerate: 0, colour: 2, whole: true, uncut: true, part: anim.ms ? laidN() / Math.max(1, slots[2]!.n) : 1 } : {}), over: (pass, i, vp) => {
          if (live.on && i === 1) { if (anim.ms && segCpu && tip0) { const o = SEG * (laidN() - 1), ax = AXES[slots[2]!.program.pose], p = [0, 0, 0]; [segCpu[o + 4]! - 60, segCpu[o + 5]! - 60, segCpu[o + 6]! + segCpu[o + 7]! / 2].forEach((v, d) => { p[ax[d]!] = v; }); M.draw(pass, slots.length + i, view(cam.viewProj(canvas.width / cols / (canvas.height / rows)) as ArrayLike<number>, show().to, p), [0, 0, 0, 1], [tip0]); } return; }
          M.draw(pass, i, vp, live.on && i === 0 ? [0, 0, 0, 1] : cv, live.on ? [scene, i === 0 ? slots[0]!.mesh : null, i === 0 ? lines : null] : [scene, slots[i]!.shown ? null : slots[i]!.mesh]);
          const s = slots[live.on ? 2 : i]!, l = Math.hypot(...cur.dir), m = s.shown && (!live.on || i === 2) ? (s.shown.sim.travel * Number(inp("exag").value)) / l : 0; M.draw(pass, slots.length + i, view(cam.viewProj(canvas.width / cols / (canvas.height / rows)) as ArrayLike<number>, show().to, cur.dir.map((x) => x * m)), cv, [arrow]);
        } }); nums();
    }
    if (chartDirty && now - lastChart > 120) { chartDirty = false; lastChart = now; curves(); }
    requestAnimationFrame(tick);
  };
  key(); labels(); if (R) status("Slicing and rebuilding each print…"); if (M) tip0 = M.upload(nozzle([0, 0, 1])); void load(); requestAnimationFrame(tick);
  void openStore().then((s) => { store = s; $("savedT").textContent = s ? s.where : "Not kept: this copy of the page has no store. It keeps runs on claude.ai (signed in) and on iph.so/bracket."; s?.watch((r) => { saved = r; listRuns(); }, (why) => { $("savedT").textContent = why; }); listRuns(); if (s?.linked && R) void s.linked().then((r) => { if (r) void openRun(r); }, () => status("That run could not be found.", true)); });
  (window as unknown as Record<string, unknown>).__design = { get slots() { return slots; }, get cur() { return cur; }, get live() { return live; }, get running() { return running; }, get steps() { return steps; }, soft, cam };
}
main().catch((e) => status((e as Error).message, true));
