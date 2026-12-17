import { attachOrbitControls, configureCanvas, OrbitCamera, requestComputeDevice } from "webgpu-compute-kit";
import { GpuFracture } from "@stonelab/physics/solid/gpuFracture";
import { breakModel } from "@stonelab/physics/manufacturing/fdm/failure";
import { AXES, gripFor, padFor, PARTS, PROGRAMS, type Program } from "./parts.js";
import { BreakRenderer, type Shown } from "./renderer.js";
import type { FieldMsg, ToMain, ToWorker } from "./protocol.js";
import BuildWorker from "./worker.ts?worker&inline";
import programsJson from "./programs.json";
import searchJson from "./search.json";

interface Stored { name: string; pose: Program["pose"]; o: Program["o"]; mass: number; minutes: number; unsupported: number; runs: { weld: number; plane: number; peak: number; at: number; kinetic: number }[] }
const STORED = programsJson as unknown as Record<string, Stored[]>, SEARCH = searchJson as unknown as Stored[];
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T, inp = (id: string) => $<HTMLInputElement>(id), sel = (id: string) => $<HTMLSelectElement>(id);
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`), status = (t: string, warn = false) => { $("status").textContent = t; $("status").className = warn ? "warn" : ""; };
const COL = ["var(--s0)", "var(--s1)", "var(--s2)", "var(--s3)"], MARGIN = 1.15, SPEED = 0.3;
interface Slot { program: Program; ticket: number; shown: Shown | null; field: FieldMsg | null; seg: GPUBuffer | null; n: number; mass: number; minutes: number; unsupported: number; log: { x: number; f: number; held: number }[]; peak: number; at: number; now: number; broke: boolean; stop: number; done: boolean; error: string; quiet: number }
const fresh = (program: Program): Slot => ({ program, ticket: 0, shown: null, field: null, seg: null, n: 0, mass: 0, minutes: 0, unsupported: 0, log: [], peak: 0, at: 0, now: 0, broke: false, stop: Infinity, done: false, error: "", quiet: 0 });

async function main() {
  const canvas = $<HTMLCanvasElement>("canvas");
  const gpu = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => status(e.message, true), onLost: () => status("The GPU was reset. Reload the page to continue.", true) }).catch(() => null);
  const info = gpu?.adapter.info as (GPUAdapterInfo & { isFallbackAdapter?: boolean }) | undefined, soft = !!info && (!!info.isFallbackAdapter || /swiftshader|llvmpipe|basic render/i.test(`${info.architecture} ${info.device} ${info.description}`));
  const device = gpu?.device ?? null, R = device ? new BreakRenderer(device, configureCanvas(device, canvas)) : null;
  for (const p of PARTS) sel("part").add(new Option(p.name, p.id));
  let part = PARTS[0]!, slots: Slot[] = [], running = false, dirty = true, inflight = false, steps = 128, ticket = 0, picked = -1, chartDirty = true;
  const cam = new OrbitCamera({ yaw: part.view.yaw, pitch: part.view.pitch, distance: 150, target: [0, 0, 0], fovY: 0.5, near: 1, far: 2000, minDistance: 15, maxDistance: 900 });
  const ctl = attachOrbitControls(canvas, cam), worker = new BuildWorker(), send = (m: ToWorker) => worker.postMessage(m);
  const weld = () => Number(inp("weld").value);
  if (!R) { $("poster").hidden = false; $("cells").hidden = true; canvas.hidden = true; $("key").hidden = true; for (const id of ["go", "reset", "cut", "cutAt", "colour", "exag", "weld"]) inp(id).disabled = true; status("This browser has no WebGPU, so nothing can break here. Loads below are stored results.", true); }

  const makeSim = (s: Slot) => {
    if (!device || !R || !s.field || !s.seg) return;
    if (s.shown) R.drop(s.shown, true);
    const f = s.field, sim = new GpuFracture(device, breakModel({ ...f, rho: new Float32Array(0) }, gripFor(part, s.program.pose, f.h[0]), padFor(part, s.program.pose)), { speed: part.speed * SPEED, ramp: 0.5 / SPEED, damping: 1 });
    s.shown = R.show(sim, s.seg, s.n, AXES[s.program.pose]);
    Object.assign(s, { log: [], peak: 0, at: 0, now: 0, broke: false, stop: Infinity, done: false, quiet: 0 }); dirty = chartDirty = true;
  };
  const build = (i: number) => { const s = slots[i]!; s.ticket = ++ticket; if (R) send({ type: "build", slot: i, ticket: s.ticket, part: part.id, program: s.program, weld: weld() }); };
  const load = () => {
    for (const s of slots) { if (s.shown) R!.drop(s.shown, false); else s.seg?.destroy(); }
    picked = -1; running = false; slots = PROGRAMS[part.id]!.map((g, i) => ({ ...fresh(g), mass: STORED[part.id]![i]!.mass, minutes: STORED[part.id]![i]!.minutes, unsupported: STORED[part.id]![i]!.unsupported })); slots.forEach((_, i) => build(i));
    cam.yaw = part.view.yaw; cam.pitch = part.view.pitch; frame(); cells(); table(); search(); button(); chartDirty = dirty = true;
    $("curveT").textContent = `Load against pull. ${part.load}.`; $("searchBox").hidden = part.id !== "hook"; $("charts").style.gridTemplateColumns = part.id === "hook" ? "" : "minmax(0,1fr)";
  };
  const restart = () => { running = false; for (const s of slots) makeSim(s); button(); cells(); };
  const button = () => { const over = slots.length > 0 && slots.every((s) => s.done); $("go").textContent = running ? "Pause" : over ? "Pull again" : "Pull"; };
  worker.onerror = (e) => status(e.message || "The builder could not start in this browser", true);
  worker.onmessage = (ev: MessageEvent<ToMain>) => {
    const m = ev.data, s = slots[m.slot]; if (!s || s.ticket !== m.ticket) return;
    if (m.type === "error") { s.error = m.message; s.done = true; status(`${s.program.name}: ${m.message}`, true); return; }
    if (m.seg && R) { if (s.shown) { R.drop(s.shown, true); s.shown = null; } s.seg?.destroy(); s.seg = R.upload(m.seg); s.n = m.n; }
    Object.assign(s, { field: m.field, mass: m.mass, minutes: m.minutes, unsupported: m.unsupported }); makeSim(s); cells(); table();
    const ready = slots.every((q) => q.shown); status(ready ? `${slots.reduce((a, q) => a + q.shown!.sim.nE, 0).toLocaleString("en")} elements ready${soft ? ". This is a software GPU: breaking a hook here will take many minutes" : ""}` : "Slicing and rebuilding each print…", soft);
    if (ready && !soft && !started) { started = true; running = true; button(); }
  };
  let started = false, cols = 1, rows = 1;
  const cells = () => {
    const n = Math.max(1, slots.length), A = canvas.clientWidth / Math.max(1, canvas.clientHeight); let best = 1, bs = 0;
    // Columns that give the part the most room.
    for (let c = 1; c <= n; c++) { const r = Math.ceil(n / c), k = Math.min((A / c) / Math.max(part.size[0] * 1.5, 1), 1 / r / (part.size[2] * 1.25)); if (k > bs) { bs = k; best = c; } }
    cols = best; rows = Math.ceil(n / cols); const el = $("cells"); el.style.gridTemplate = `repeat(${rows},1fr) / repeat(${cols},1fr)`;
    el.innerHTML = slots.map((s, i) => `<div class="cell"><i class="chip" style="background:${COL[i]}"></i>${esc(s.program.name)}<small>${s.mass.toFixed(1)} g · ${s.minutes.toFixed(0)} min${s.unsupported > 0.1 ? ` · ${Math.round(100 * s.unsupported)}% overhangs or bridges` : ""}</small><b id="n${i}"></b></div>`).join(""); nums(); dirty = true;
  };
  const nums = () => slots.forEach((s, i) => { const e = document.getElementById(`n${i}`); if (!e) return; e.className = s.broke ? "broke" : ""; e.textContent = s.error || (s.broke ? `Broke at ${s.peak.toFixed(0)} N` : s.log.length ? `${Math.max(0, s.now).toFixed(0)} N` : s.shown ? "" : R ? "Building…" : ""); });
  const frame = () => { const W = canvas.clientWidth / cols, H = canvas.clientHeight / rows; if (!(W > 0 && H > 0)) return; const e = part.size.map((x) => x / 2); cam.target = [0, 0.07 * part.size[2]!, 0] as never; cam.distance = cam.distanceToFrame([-e[0]!, -e[2]!, -e[1]!], [e[0]!, e[2]!, e[1]!], W / H, 1.32); cam.home = cam.state(); ctl.sync(); dirty = true; };

  const best = (q: Stored) => q.runs.find((r) => r.weld === 0.6 && r.plane === 2)!.peak, others = (q: Stored) => q.runs.filter((r) => r.weld >= 0.4 && r.weld <= 0.8 && r.plane === 2);
  /** a holds more than b at every weld strength tried (0.4 to 0.8, same for both), by more than the grid can move it. */
  const beats = (a: Stored, b: Stored) => [2, 1].every((plane) => { const at = (q: Stored) => q.runs.filter((r) => r.plane === plane && r.weld >= 0.4 && r.weld <= 0.8), B = at(b); return at(a).every((r) => { const o = B.find((q) => q.weld === r.weld); return !o || r.peak > MARGIN * o.peak; }); });
  /** Search results are picked by the same noisy solver that scored them, so a claim needs the finer grid too. */
  const checked = (q: Stored) => [0.4, 0.6, 0.8].every((w) => q.runs.some((r) => r.plane === 1 && r.weld === w));
  function table() {
    const list = STORED[part.id]!.map((q, i) => ({ q, i })); if (picked >= 0) list[3] = { q: SEARCH[picked]!, i: 3 };
    list.sort((a, b) => best(b.q) - best(a.q)); const hi = Math.max(...list.flatMap(({ q }) => others(q).map((r) => r.peak)));
    $("lead").textContent = `Stored runs. Line: weld strength 0.6. Band: 0.4 to 0.8. Two prints are ranked only if one holds 15% more at every weld strength.`;
    $("table").innerHTML = list.map(({ q, i }, k) => { const v = others(q).map((r) => r.peak), a = Math.min(...v), b = Math.max(...v), w = list.slice(k + 1).filter((o) => beats(q, o.q)), s = slots[i]; const pc = (x: number) => ((100 * x) / hi).toFixed(1);
      return `<div class="row"><b style="font-weight:400"><i class="chip" style="background:${COL[i]}"></i>${esc(q.name)}</b><span>${best(q).toFixed(0)} N</span><div class="bar"><i style="left:${pc(a)}%;width:${pc(b - a)}%"></i><u style="left:${pc(best(q))}%"></u></div><small>${q.mass.toFixed(1)} g · ${(best(q) / q.mass).toFixed(0)} N per gram${s?.broke ? ` · just broke at ${s.peak.toFixed(0)} N with weld strength ${weld().toFixed(2)}` : ""}</small><small>${w.length ? `Ranked above: ${w.map((o) => esc(o.q.name)).join("; ")}` : k < list.length - 1 ? "Too close to rank above the next" : ""}</small></div>`; }).join("");
    if (part.id === "hook" && SEARCH.length) {
      const ref = STORED.hook![1]!, c = SEARCH.map((q, i) => ({ q, i })).filter(({ q }) => q.mass <= ref.mass * 1.02 && checked(q) && beats(q, ref)).sort((a, b) => best(b.q) - best(a.q))[0], l = SEARCH.map((q, i) => ({ q, i })).filter(({ q }) => checked(q) && q.runs.every((r) => { const o = ref.runs.find((z) => z.weld === r.weld && z.plane === r.plane); return !o || r.peak >= o.peak; })).sort((a, b) => a.q.mass - b.q.mass)[0];
      const btn = (x: { q: Stored; i: number }) => !R ? "" : `<button data-pick="${x.i}" style="margin:2px 0 8px">Print and break it</button>`;
      $("best").innerHTML = `<h2 style="margin-top:16px">From the search of ${SEARCH.length} prints</h2>` + (c ? `<p>No more plastic than “${esc(ref.name)}” (${ref.mass.toFixed(1)} g) and clearly stronger, on both grids: <span style="color:var(--text)">${esc(c.q.name)}</span>, ${c.q.mass.toFixed(1)} g, ${best(c.q).toFixed(0)} N against ${best(ref).toFixed(0)} N.<br>${btn(c)}</p>` : `<p>None is clearly stronger than “${esc(ref.name)}” for the same plastic or less. Some looked it on the coarse grid and did not hold up on the finer one.</p>`) + (l && l.q.mass < ref.mass ? `<p>Nearest to better: <span style="color:var(--text)">${esc(l.q.name)}</span>, ${l.q.mass.toFixed(2)} g against ${ref.mass.toFixed(2)} g. It holds more at every weld strength on both grids, but by too little to call.<br>${btn(l)}</p>` : "");
    } else $("best").innerHTML = "";
  }
  const pick = (i: number) => { if (!R || part.id !== "hook") return; const q = SEARCH[i]!; picked = i; const s = slots[3]!; s.program = { name: q.name, pose: q.pose, o: q.o }; s.error = ""; s.field = null; if (s.shown) { R.drop(s.shown, true); s.shown = null; } Object.assign(s, { log: [], peak: 0, now: 0, broke: false, done: false, stop: Infinity, mass: q.mass, minutes: q.minutes, unsupported: q.unsupported }); started = false; build(3); slots.forEach((t, k) => { if (k !== 3) makeSim(t); }); running = false; cells(); table(); search(); button(); };
  $("best").addEventListener("click", (e) => { const b = (e.target as HTMLElement).closest("[data-pick]") as HTMLElement | null; if (b) pick(Number(b.dataset.pick)); });

  let W = 560; const H = 196, L = 40, B = 24, T = 10, nice = (x: number) => { const p = 10 ** Math.floor(Math.log10(x)); return p * ([1, 2, 2.5, 5, 10].find((k) => k * p >= x) ?? 10); };
  const axes = (x1: number, y1: number, xu: string, yu: string, X: (v: number) => number, Y: (v: number) => number, dx: number, dy: number, x0 = 0) => { let g = ""; for (let v = 0; v <= y1 + 1e-9; v += dy) g += `<line x1="${L}" x2="${W - 8}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)" stroke-width="${v ? 0.6 : 1}"/><text x="${L - 5}" y="${Y(v) + 4}" text-anchor="end">${+v.toFixed(2)}</text>`; for (let v = x0; X(v) < W - 62; v += dx) g += `<text x="${X(v)}" y="${H - 8}" text-anchor="middle">${+v.toFixed(2)}</text>`; return g + `<text x="${W - 8}" y="${H - 8}" text-anchor="end">${xu}</text><text x="${L + 4}" y="${T + 2}">${yu}</text>`; };
  let curveScale = { x1: 1, y1: 1 };
  function curves() {
    W = Math.max(260, $("curve").clientWidth);
    const xs = slots.flatMap((s) => s.log.map((p) => p.x)), x1 = Math.max(part.id === "hook" ? 2 : 0.8, ...xs), peak = Math.max(...STORED[part.id]!.map(best), ...slots.map((s) => s.peak)) * 1.08, dy = nice(peak / 4), y1 = dy * Math.ceil(peak / dy), X = (v: number) => L + ((W - L - 8) * v) / x1, Y = (v: number) => H - B - ((H - B - T) * Math.max(-0.02 * y1, Math.min(v, y1))) / y1;
    curveScale = { x1, y1 }; let g = axes(x1, y1, "mm pulled", "N", X, Y, nice(x1 / 5), dy);
    slots.forEach((s, i) => { if (!s.log.length) return; g += `<polyline fill="none" stroke="${COL[i]}" stroke-width="2" stroke-linejoin="round" points="${s.log.map((p) => `${X(p.x).toFixed(1)},${Y(p.held).toFixed(1)}`).join(" ")}"/>`; if (s.broke) g += `<circle cx="${X(s.at)}" cy="${Y(s.peak)}" r="4" fill="${COL[i]}" stroke="var(--bg)" stroke-width="2"/><text x="${X(s.at) + 7}" y="${Y(s.peak) - 4}" style="fill:var(--text)">${s.peak.toFixed(0)}</text>`; });
    if (!xs.length) g += `<text x="${(W + L) / 2}" y="${H / 2}" text-anchor="middle">Press Pull to draw the load curves</text>`;
    const svg = $("curve"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = g;
  }
  function search() {
    if (part.id !== "hook" || !SEARCH.length) return;
    W = Math.max(260, $("search").clientWidth);
    const m = SEARCH.map((q) => q.mass), x0 = Math.floor(Math.min(...m)), x1 = Math.ceil(Math.max(...m)), pk = Math.max(...SEARCH.map(best)) * 1.06, dy = nice(pk / 4), y1 = dy * Math.ceil(pk / dy), X = (v: number) => L + 6 + ((W - L - 20) * (v - x0)) / (x1 - x0), Y = (v: number) => H - B - ((H - B - T) * v) / y1;
    const order = SEARCH.map((q, i) => ({ q, i })).sort((a, b) => a.q.mass - b.q.mass), front: typeof order = []; for (const o of order) if (!front.length || best(o.q) > best(front.at(-1)!.q)) front.push(o);
    let g = axes(x1, y1, "grams", "N", X, Y, 1, dy, x0) + `<polyline fill="none" stroke="var(--accent)" stroke-width="1" points="${front.map((o) => `${X(o.q.mass)},${Y(best(o.q))}`).join(" ")}"/>`;
    order.forEach(({ q, i }) => { const st = q.pose === "standing", on = i === picked; g += `<circle class="dot" data-i="${i}" cx="${X(q.mass).toFixed(1)}" cy="${Y(best(q)).toFixed(1)}" r="${on ? 7 : 4.5}" fill="${st ? "var(--bg)" : "var(--accent)"}" stroke="${on ? "var(--text)" : st ? "var(--accent)" : "var(--bg)"}" stroke-width="${on ? 2.5 : 1.5}"/>`; });
    g += `<circle cx="${L + 34}" cy="${T + 6}" r="4.5" fill="var(--accent)"/><text x="${L + 43}" y="${T + 10}">on its side</text><circle cx="${L + 116}" cy="${T + 6}" r="4.5" fill="var(--bg)" stroke="var(--accent)" stroke-width="1.5"/><text x="${L + 125}" y="${T + 10}">standing up</text>${W > 480 ? `<text x="${L + 200}" y="${T + 10}">line: most load for the plastic</text>` : ""}`;
    const svg = $("search"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = g;
  }
  const tip = (e: PointerEvent, html: string) => { const t = $("tip"); t.hidden = !html; if (!html) return; t.innerHTML = html; t.style.left = `${Math.min(innerWidth - t.offsetWidth - 8, e.clientX + 14)}px`; t.style.top = `${Math.max(4, e.clientY - t.offsetHeight - 10)}px`; };
  $("search").addEventListener("pointermove", (e) => { const d = (e.target as Element).closest(".dot") as SVGElement | null; if (!d) return tip(e, ""); const q = SEARCH[Number(d.dataset.i)]!; tip(e, `${esc(q.name)}<br>${q.mass.toFixed(2)} g, ${q.minutes.toFixed(0)} min<br>${best(q).toFixed(0)} N (${Math.min(...others(q).map((r) => r.peak)).toFixed(0)}–${Math.max(...others(q).map((r) => r.peak)).toFixed(0)} N over weld strength)`); });
  $("search").addEventListener("click", (e) => { const d = (e.target as Element).closest(".dot") as SVGElement | null; if (d) pick(Number(d.dataset.i)); });
  $("curve").addEventListener("pointermove", (e) => { W = Math.max(260, $("curve").clientWidth); const r = $("curve").getBoundingClientRect(), x = (((e.clientX - r.left) / r.width) * W - L) / (W - L - 8) * curveScale.x1; if (x < 0 || !slots.some((s) => s.log.length)) return tip(e, ""); tip(e, `${x.toFixed(2)} mm<br>` + slots.map((s, i) => { const p = s.log.reduce<{ x: number; held: number } | null>((a, q) => (!a || Math.abs(q.x - x) < Math.abs(a.x - x) ? q : a), null); return p && Math.abs(p.x - x) < 0.1 ? `<i class="chip" style="background:${COL[i]}"></i>${p.held.toFixed(0)} N<br>` : ""; }).join("")); });
  for (const id of ["search", "curve"]) $(id).addEventListener("pointerleave", (e) => tip(e as PointerEvent, ""));

  const key = () => { const c = sel("colour").selectedIndex; $("key").innerHTML = c === 0 ? `no load<i></i>at its strength<u style="background:#f5432f"></u>cracked` : c === 1 ? `<u style="background:#faedc7;margin-left:0"></u>bead snapped<u style="background:#d95926"></u>beads pulled apart<u style="background:#3987e5"></u>layers split` : "same colour, same bead direction"; };
  const labels = () => { $("exagV").textContent = `${inp("exag").value}×`; $("weldV").textContent = weld().toFixed(2); };
  sel("part").onchange = () => { part = PARTS.find((p) => p.id === sel("part").value)!; started = false; load(); };
  $("go").onclick = () => { if (slots.every((s) => s.done)) { restart(); running = true; } else running = !running; started = true; button(); };
  $("reset").onclick = restart;
  sel("colour").onchange = () => { key(); dirty = true; }; sel("cut").onchange = inp("cutAt").oninput = () => { dirty = true; }; inp("exag").oninput = () => { labels(); dirty = true; };
  inp("weld").oninput = labels; inp("weld").onchange = () => { running = false; started = false; slots.forEach((s, i) => { if (!s.field) return build(i); s.ticket = ++ticket; send({ type: "weld", slot: i, ticket: s.ticket, weld: weld() }); }); button(); };
  new ResizeObserver(() => { cells(); frame(); search(); chartDirty = true; }).observe(canvas); canvas.addEventListener("pointermove", () => { dirty = true; }); canvas.addEventListener("wheel", () => { dirty = true; });

  const advance = async () => {
    inflight = true; const t0 = performance.now(), act = slots.filter((s) => s.shown && !s.done);
    // Keep the prints at the same pull distance; they take slightly different steps.
    const lo = Math.min(...act.map((s) => s.shown!.sim.travel)), go = act.filter((s) => s.shown!.sim.travel <= lo + 1e-3 || s.shown!.sim.travel < lo * 1.004);
    const sims = go.map((s) => ({ s, sim: s.shown!.sim })); for (const { sim } of sims) for (let k = steps; k > 0; k -= 256) sim.step(Math.min(k, 256));
    const rd = await Promise.all(sims.map(({ sim }) => sim.read().catch(() => null)));
    sims.forEach(({ s, sim }, i) => { const r = rd[i]; if (!r || s.shown?.sim !== sim) return; s.now = r.held; if (!s.broke) s.log.push({ x: r.travel, f: r.force, held: r.held }); if (!s.broke && r.held > s.peak) { s.peak = r.held; s.at = r.travel; }
      if (!s.broke && r.travel > 0.15 && r.held < 0.4 * s.peak) { s.broke = true; s.stop = r.travel + (part.id === "hook" ? 0.5 : 0.04); table(); } if (r.travel > s.stop || r.travel > part.stop) s.done = true; });
    const ms = performance.now() - t0; // Most of a short turn is the browser's own latency, which fewer steps do not shorten: grow unless clearly slow.
    if (ms < 90) steps = Math.min(1024, Math.round(steps * 1.25)); else if (ms > 200) steps = Math.max(64, Math.round(steps * 0.7));
    if (slots.every((s) => s.done)) { running = false; button(); status(`All ${slots.length} broken. Load curves and cracks are from this run on your GPU${info?.vendor ? ` (${[info.vendor, info.architecture].filter(Boolean).join(" ")})` : ""}.`); }
    else status(`Pulling: ${lo.toFixed(2)} mm`);
    dirty = chartDirty = true; inflight = false;
  };
  let last = performance.now(), lastChart = 0;
  const tick = (now: number) => {
    const dt = Math.min(0.1, (now - last) / 1e3); last = now; const was = JSON.stringify(cam.state()); ctl.update(dt); if (JSON.stringify(cam.state()) !== was) dirty = true;
    if (running && !inflight && slots.some((s) => s.shown && !s.done)) void advance();
    if (dirty && R && slots.some((s) => s.shown)) {
      dirty = false; const ax = Number(sel("cut").value), at = Number(inp("cutAt").value);
      R.draw(slots.map((s) => s.shown), cols, rows, cam, { size: part.size, exaggerate: Number(inp("exag").value), colour: sel("colour").selectedIndex, cut: ax < 0 ? null : { axis: ax, at: ax === 1 ? (1 - at) * part.size[1] : at * part.size[ax]!, keep: ax === 1 ? -1 : 1 } }); nums();
    }
    if (chartDirty && now - lastChart > 120) { chartDirty = false; lastChart = now; curves(); }
    requestAnimationFrame(tick);
  };
  key(); labels(); if (R) status("Slicing and rebuilding each print…"); load(); requestAnimationFrame(tick);
  (window as unknown as Record<string, unknown>).__break = { get slots() { return slots; }, pick, get running() { return running; }, get steps() { return steps; }, soft, cam };
}
main().catch((e) => status((e as Error).message, true));
