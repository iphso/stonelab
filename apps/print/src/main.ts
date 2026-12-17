import { attachOrbitControls, configureCanvas, OrbitCamera, requestComputeDevice } from "webgpu-compute-kit";
import { verdict, type Kind } from "@stonelab/physics/manufacturing/fdm/compare";
import { BeadRenderer, COLOURS, type View } from "./renderer.js";
import { DESIGN, programs } from "./programs.js";
import { STRIDE, type ToMain } from "./protocol.js";
import SolveWorker from "./worker.ts?worker&inline";
import stored from "./stored.json";

type Res = { scenario: { kappa: number; stretch: number }; stiffness: number };
type Part = Omit<Extract<ToMain, { type: "part" }>, "type" | "seg"> & { name: string; view: View | null; results: Res[]; painted: Float32Array | null; live: number; error?: string };
/** Written by scripts/store.mjs from a full run of this page; tolerances of a live re-solve are reported against it. */
const STORED = stored as unknown as { gpu: string; date: string; parts: Omit<Part, "view" | "results" | "painted" | "live">[]; results: Record<string, Res[][]> };
const BUILTIN = 6;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const sel = (id: string) => $<HTMLSelectElement>(id);
const status = (t: string, warn = false) => { $("status").textContent = t; $("status").className = warn ? "warn" : ""; };
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

async function main() {
  const canvas = $<HTMLCanvasElement>("canvas");
  const R = await requestComputeDevice({ raiseLimits: ["maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => status(e.message, true) }).then(({ device }) => new BeadRenderer(device, configureCanvas(device, canvas)), () => null);
  if (!R) { $("poster").hidden = false; $("cells").hidden = true; canvas.hidden = true; for (const id of ["view", "colour", "deform", "time", "play"]) $<HTMLInputElement>(id).disabled = true; $("key").hidden = true; }
  const cam = new OrbitCamera({ yaw: 0.55, pitch: 0.6, distance: 0.11, target: [0, 0, 0], fovY: 0.6, near: 0.002, far: 4, minDistance: 0.005, maxDistance: 2 }), ctl = attachOrbitControls(canvas, cam);
  const worker = new SolveWorker();
  const names: string[] = [], parts: Part[] = [];
  let gen = 0, dirty = true, playing = false, done = 0, total = 0, ms = 0, framed = false, gpu: Extract<ToMain, { type: "gpu" }> | null = null, all = false;
  const live = () => parts.filter((p) => p !== undefined);

  const kind = () => sel("load").value as Kind, fast = () => !!gpu && gpu.ok && !gpu.soft;
  const keep = (id: number) => (id < BUILTIN && !all ? STORED.results[kind()]?.[id] : undefined);
  const evalNow = () => {
    gen++; done = 0; total = 0; ms = 0;
    const jobs: Record<number, number> = {};
    names.forEach((_, id) => { const n = (jobs[id] = keep(id) ? (fast() ? 1 : 0) : 6); total += n; });
    for (const p of live()) { p.results = keep(p.id)?.slice() ?? []; p.painted = null; p.live = 0; p.error = undefined; }
    if (gpu && total) status(`Solving 0 of ${total}`);
    if (gpu) worker.postMessage({ type: "eval", kind: kind(), gen, jobs });
    table(); dirty = true;
  };
  const add = (name: string, text: string) => { const id = names.length; names.push(name); worker.postMessage({ type: "add", id, text }); };
  for (const p of STORED.parts) parts[p.id] = { ...p, view: null, results: [], painted: null, live: 0 };
  for (const p of programs()) add(p.name, p.text);

  worker.onerror = (e) => status(e.message || "The solver could not start in this browser", true);
  worker.onmessage = (ev: MessageEvent<ToMain>) => {
    const m = ev.data;
    if (m.type === "gpu") { gpu = m; evalNow(); if (!fast()) status(m.ok ? "Software GPU: showing stored results; solving here would take many minutes" : "No WebGPU here: showing stored results", true); }
    else if (m.type === "part") {
      const b = m.box, d = m.id < BUILTIN ? [DESIGN.length, DESIGN.width, DESIGN.height] : [b[3]! - b[0]!, b[4]! - b[1]!, b[5]! - b[2]!];
      const s = new Float32Array(STRIDE), cx = (b[0]! + b[3]!) / 2, cy = (b[1]! + b[4]!) / 2, cz = b[2]! + d[2]! / 2;
      s.set([cx - d[0]! / 2, cy, cz, cx + d[0]! / 2, cy, cz, d[1]!, d[2]!, 0, 1]);
      const { type: _t, seg, ...info } = m;
      parts[m.id] = { ...info, name: names[m.id]!, view: R && { buf: R.upload(seg), design: R.upload(s), n: m.n, box: b, duration: m.duration, range: [0, 1] }, results: keep(m.id)?.slice() ?? [], painted: null, live: 0 };
      cells(); table();
      if (!framed) frame();
    } else if (m.type === "result") {
      const p = parts[m.id]; if (m.gen !== gen || !p) return;
      const was = keep(m.id);
      if (!was) p.results.push(m.k);
      p.live = Math.max(p.live, was ? Math.abs(m.k.stiffness / was[0]!.stiffness - 1) : 0); ms += m.ms; done++;
      if (m.seg && p.view && R) { p.painted = m.seg; p.view.buf = R.upload(m.seg, p.view.buf); }
      status(`Solving ${done} of ${total}`); table();
    } else if (m.type === "done") {
      if (m.gen === gen && total) {
        const off = Math.max(...live().map((p) => p.live));
        status(`Solved ${done} of ${total} here in ${(ms / 1e3).toFixed(0)} s${gpu?.name ? ` (${gpu.name})` : ""}${!all && done ? `; stored values match to ${off < 1e-4 ? "0.01%" : (100 * off).toFixed(2) + "%"}` : ""}`, done < total);
      }
      table();
    }
    else { if (m.id !== undefined && parts[m.id]) parts[m.id]!.error = m.message; status(`${m.id !== undefined ? names[m.id] + ": " : ""}${m.message}`, true); table(); }
    dirty = true;
  };
  $("all").onclick = () => { all = true; evalNow(); };

  let cols = 1, rows = 1;
  const cells = () => {
    const n = live().length, A = canvas.clientWidth / Math.max(1, canvas.clientHeight);
    cols = Math.max(1, Math.min(n, Math.round(Math.sqrt(n * A / 1.7)))); rows = Math.ceil(n / cols);
    const c = $("cells"); c.style.gridTemplate = `repeat(${rows},1fr) / repeat(${cols},1fr)`;
    c.innerHTML = live().map((p) => `<div class="cell">${esc(p.name)}<small>${(p.mass * 1e3).toFixed(2)} g · ${(p.duration / 60).toFixed(1)} min</small></div>`).join(""); dirty = true;
  };
  const frame = () => { const p = live()[0]; if (!p || !canvas.clientWidth) return; const b = p.box, e = [0, 1, 2].map((k) => (b[3 + k]! - b[k]!) / 2); cam.distance = cam.distanceToFrame([-e[0]!, -e[2]!, -e[1]!], [e[0]!, e[2]!, e[1]!], canvas.clientWidth / cols / (canvas.clientHeight / rows), 1.12); cam.home = cam.state(); ctl.sync(); framed = true; dirty = true; };

  const score = (p: Part, k: number) => (sel("rank").value === "km" ? k / (p.mass * 1e3) : k);
  // Programs are comparable when they make the same part; the bounding box is the check available without the model.
  const same = (a: Part, b: Part) => [0, 1, 2].every((k) => { const x = a.box[3 + k]! - a.box[k]!, y = b.box[3 + k]! - b.box[k]!; return Math.abs(x - y) <= 0.05 * Math.max(x, y); });
  function table() {
    const ps = live().filter((p) => p.results.length), unit = sel("rank").value === "km" ? "N/mm per g" : "N/mm";
    const nom = (p: Part) => score(p, p.results[0]!.stiffness) / 1e3, whole = (p: Part) => p.results.length === 6, full = ps.length > 0 && ps.every(whole);
    ps.sort((a, b) => nom(b) - nom(a));
    const hi = Math.max(...ps.flatMap((p) => p.results.map((r) => score(p, r.stiffness) / 1e3)), 1e-30);
    const shown = all ? "Solved on this machine." : `Built-in beams: stored from a full run on ${STORED.gpu}, ${STORED.date}.`;
    $("lead").textContent = full ? shown + " Line: best estimate. Band: the spread over weld quality and thickness." : "Best estimates first; the unknowns are still being solved.";
    let html = "";
    ps.forEach((p, i) => {
      const v = p.results.map((r) => score(p, r.stiffness) / 1e3), a = Math.min(...v), b = Math.max(...v), pct = (x: number) => ((100 * x) / hi).toFixed(1);
      const notes = [p.unsupported > 0.005 ? `${(100 * p.unsupported).toFixed(0)}% of plastic bridges or overhangs` : "", p.dropped > 0.01 ? `${(100 * p.dropped).toFixed(0)}% of plastic too thin for the stiffness grid` : "", ...p.findings.map((f) => `${f.check} ${f.worst.toFixed(1)} past ${f.limit}${f.unit === "-" ? "" : " " + f.unit}`), ...p.warnings.slice(0, 2), p.error ?? ""].filter(Boolean);
      const q = ps[i + 1], per = sel("rank").value === "km";
      const wins = ps.slice(i + 1).filter((o) => whole(p) && whole(o) && same(p, o) && verdict(p.results, o.results, per ? [1 / p.mass, 1 / o.mass] : [1, 1]) > 0).map((o) => o.name);
      html += `<div class="row"><b>${esc(p.name)}</b><span>${Number(nom(p).toPrecision(3)).toLocaleString("en", { maximumSignificantDigits: 3 })} ${unit}</span><div class="bar"><i style="left:${pct(a)}%;width:${pct(b - a)}%"></i><u style="left:${pct(nom(p))}%"></u></div>${notes.length ? `<small>${esc(notes.join(" · "))}</small>` : ""}${wins.length ? `<small class="win">Stiffer in every case than: ${esc(wins.join("; "))}</small>` : ""}</div>`;
      if (q && !same(p, q)) html += `<div class="join no">different shape: not compared</div>`;
      else if (q && whole(p) && whole(q)) { const d = verdict(p.results, q.results, sel("rank").value === "km" ? [1 / p.mass, 1 / q.mass] : [1, 1]); html += `<div class="join ${d ? "" : "no"}">${d ? "stiffer in every case tried" : "order can flip: not called"}</div>`; }
    });
    for (const p of live().filter((p) => !p.results.length && p.error)) html += `<div class="row"><b>${esc(p.name)}</b><small class="warn">${esc(p.error!)}</small></div>`;
    $("table").innerHTML = html;
    if (full) {
      let called = 0, pairs = 0;
      const w = (p: Part) => (sel("rank").value === "km" ? 1 / p.mass : 1);
      for (let i = 0; i < ps.length; i++) for (let j = 0; j < i; j++) { if (!same(ps[i]!, ps[j]!)) continue; pairs++; if (verdict(ps[i]!.results, ps[j]!.results, [w(ps[i]!), w(ps[j]!)])) called++; }
      $("lead").textContent += ` Called: ${called} of ${pairs} pairs with the same outer size.`;
    }
  }

  const ranges = () => {
    const mode = sel("colour").selectedIndex; let hi = 0;
    if (mode >= 3) {
      // 99th percentile over every part, one scale for all: point loads spike at the voxel they sit on.
      const all: number[] = [];
      for (const p of live()) if (p.painted) for (let q = 0; q < p.n; q += 3) { const o = STRIDE * q; all.push(mode === 3 ? p.painted[o + 12]! : mode === 4 ? p.painted[o + 13]! : Math.hypot(p.painted[o + 14]!, p.painted[o + 15]!, p.painted[o + 16]!)); }
      all.sort((a, b) => a - b); hi = all[Math.floor(0.99 * (all.length - 1))] ?? 0;
    }
    const painted = live().some((p) => p.painted);
    for (const p of live()) if (p.view) p.view.range = [0, hi || 1];
    const bar = "linear-gradient(90deg,#33171f,#c49428,#faf2db)";
    $("key").innerHTML = sel("view").value === "design" ? "The shape that was asked for" : mode >= 3 && !painted ? (fast() ? "Stress appears once the first solve finishes" : "Stress needs a solve on this machine: press “Solve all here”") : [
      `First to last deposited<i style="background:${bar}"></i>`, "Bead direction in plane: same colour, same direction", "Slicer feature",
      ...["von Mises stress", "Tension across beads and layers"].map((t) => `${t}, 10 N load<i style="background:${bar}"></i>0 to ${(hi / 1e6).toPrecision(2)} MPa, best estimate`), `Displacement, 10 N load<i style="background:${bar}"></i>0 to ${(hi * 1e3).toPrecision(2)} mm, best estimate`,
    ][mode]!;
  };
  for (const id of ["view", "colour", "rank"]) sel(id).onchange = () => { dirty = true; table(); };
  sel("load").onchange = evalNow; cells(); evalNow();
  $("deform").oninput = $("time").oninput = () => { dirty = true; };
  $("play").onclick = () => { playing = !playing; const t = $<HTMLInputElement>("time"); if (playing && Number(t.value) >= 1) t.value = "0"; $("play").textContent = playing ? "Pause" : "Play"; };
  $<HTMLInputElement>("file").onchange = async (e) => { const i = e.target as HTMLInputElement; for (const f of i.files ?? []) add(f.name, await f.text()); i.value = ""; status("Reading…"); evalNow(); };
  new ResizeObserver(() => { cells(); if (live().length) frame(); }).observe(canvas);
  canvas.addEventListener("pointermove", () => { dirty = true; }); canvas.addEventListener("wheel", () => { dirty = true; });

  let last = performance.now();
  const tick = (now: number) => {
    const dt = Math.min(0.1, (now - last) / 1e3); last = now;
    const T = $<HTMLInputElement>("time"), was = JSON.stringify(cam.state()); ctl.update(dt); if (JSON.stringify(cam.state()) !== was) dirty = true;
    if (playing) { T.value = String(Math.min(1, Number(T.value) + dt / 20)); if (Number(T.value) >= 1) { playing = false; $("play").textContent = "Play"; } dirty = true; }
    if (dirty && R && live().some((p) => p.view)) {
      dirty = false; ranges();
      const f = Number(T.value), n = live().length, ts = live().map((p) => p.duration);
      $("clock").textContent = `${Math.round(100 * f)}% of each print (${(Math.min(...ts) * f / 60).toFixed(1)}–${(Math.max(...ts) * f / 60).toFixed(1)} min)`;
      let umax = 0; for (const p of live()) if (p.painted) for (let q = 0; q < p.n; q++) umax = Math.max(umax, Math.abs(p.painted[STRIDE * q + 16]!), Math.abs(p.painted[STRIDE * q + 14]!));
      const L = live()[0]!.box[3]! - live()[0]!.box[0]!;
      // One exaggeration for all parts, so relative deflection is visible as such.
      R.draw(live().map((p) => p.view!).filter(Boolean), cols, Math.max(1, Math.ceil(n / cols)), cam, { time: f, deform: umax > 0 ? (Number($<HTMLInputElement>("deform").value) * 0.2 * L) / umax : 0, colour: Math.max(0, COLOURS.indexOf(sel("colour").value as never)), view: sel("view").value as "printed" });
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  (window as unknown as Record<string, unknown>).__print = { parts, cam, R, get cols() { return cols; }, get gen() { return gen; }, get left() { return total - done; }, get gpu() { return gpu; } };
}
main().catch((e) => status((e as Error).message, true));
