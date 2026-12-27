import { waterViscosity } from "@stonelab/physics/coldplate/cht";
import { MATERIALS, SOLIDS, FLUID, type ImportPart, type ImportProblem, type Opening, type PlateProblem, type ScanResult, type Side, type SolveResult } from "./types.js";
import { drawField, drawSplit } from "./plot.js";

const $ = <T extends HTMLElement = HTMLInputElement>(id: string) => document.getElementById(id) as T;
const num = (id: string) => Number($(id).value);

// --- worker RPC -------------------------------------------------------------------------------
let worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
let nextId = 1;
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();
const logEl = $<HTMLPreElement>("log");
function wire(w: Worker) {
  w.onmessage = (ev) => {
    const m = ev.data as { id: number; log?: string; result?: unknown; error?: string; lost?: string };
    if (m.lost) { status(`GPU device lost: ${m.lost}`, "err"); return; }
    if (m.log !== undefined) { logEl.textContent += m.log + "\n"; logEl.scrollTop = logEl.scrollHeight; status(m.log.length > 140 ? m.log.slice(0, 140) + "…" : m.log); return; }
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    if (m.error) p.reject(new Error(m.error)); else p.resolve(m.result);
  };
  w.onerror = (e) => status(`worker error: ${e.message}`, "err");
}
wire(worker);
function call<T>(type: string, body: object = {}, transfer: Transferable[] = []): Promise<T> {
  const id = nextId++;
  return new Promise<T>((resolve, reject) => { pending.set(id, { resolve, reject }); worker.postMessage({ id, type, ...body }, transfer); });
}
function status(s: string, cls: "" | "err" | "warn" = "") { const el = $("status"); el.textContent = s; el.className = `status ${cls}`; }

// --- form ------------------------------------------------------------------------------------
for (const i of SOLIDS) $<HTMLSelectElement>("metal").add(new Option(MATERIALS[i]!.name, String(i)));
let mode: "plate" | "import" = "plate";
const tab = (m: typeof mode) => {
  mode = m;
  $("tabPlate").classList.toggle("on", m === "plate"); $("tabImport").classList.toggle("on", m === "import");
  $("plateForm").classList.toggle("hidden", m !== "plate"); $("importForm").classList.toggle("hidden", m !== "import");
};
$("tabPlate").onclick = () => tab("plate");
$("tabImport").onclick = () => tab("import");

let parts: ImportPart[] = [];
let partKey = 0;
let scan: ScanResult | null = null;
function renderParts() {
  const el = $("parts");
  el.innerHTML = "";
  for (const p of parts) {
    const row = document.createElement("div");
    row.className = "part";
    const name = document.createElement("span"); name.textContent = p.name;
    const role = document.createElement("select");
    role.add(new Option("solid", "solid")); role.add(new Option("coolant", "coolant")); role.value = p.role;
    const mat = document.createElement("select");
    for (const i of SOLIDS) mat.add(new Option(MATERIALS[i]!.name, String(i)));
    mat.value = String(p.role === "coolant" ? 0 : p.material); mat.disabled = p.role === "coolant";
    role.onchange = () => { p.role = role.value as ImportPart["role"]; mat.disabled = p.role === "coolant"; invalidateScan(); };
    mat.onchange = () => { p.material = Number(mat.value); };
    row.append(name, role, mat);
    el.append(row);
  }
}
function invalidateScan() { scan = null; $("portsBox").classList.add("hidden"); $("heaterBox").classList.add("hidden"); $("scanInfo").textContent = ""; }
$("files").onchange = async () => {
  const fs = Array.from($("files").files ?? []);
  parts = await Promise.all(fs.map(async (f) => ({ key: `p${partKey++}`, name: f.name.replace(/\.[^.]+$/, ""), fileName: f.name, data: await f.arrayBuffer(), role: /cool|fluid|water|flow/i.test(f.name) ? "coolant" as const : "solid" as const, material: 0 })));
  renderParts(); invalidateScan();
};
async function loadExample(name: "channels" | "pins") {
  const files = await call<{ name: string; fileName: string; data: ArrayBuffer; role: "solid" | "coolant"; material: number }[]>("example", { name });
  parts = files.map((f) => ({ ...f, key: `p${partKey++}`, material: f.role === "coolant" ? 0 : f.material }));
  $<HTMLSelectElement>("units").value = "mm";
  renderParts(); invalidateScan();
  if (name === "pins") { $("cellSize").value = "0.25"; $("lpm").value = "1"; $("hPower").value = "150"; }
  else { $("cellSize").value = "0.5"; $("lpm").value = "0.3"; $("hPower").value = "200"; }
  await doScan();
  // Example ports and heater: first opening on x-/y- as inlet, the next as outlet.
  const sel = Array.from(document.querySelectorAll<HTMLSelectElement>("#openings select"));
  if (sel[0]) sel[0].value = "inlet";
  if (sel[1]) sel[1].value = "outlet";
  if (name === "pins") { $("hx0").value = "10"; $("hx1").value = "40"; $("hy0").value = "5"; $("hy1").value = "25"; }
  else { $("hx0").value = "19"; $("hx1").value = "49"; $("hy0").value = ""; $("hy1").value = ""; }
}
$("exChannels").onclick = () => loadExample("channels").catch((e) => status(e.message, "err"));
$("exPins").onclick = () => loadExample("pins").catch((e) => status(e.message, "err"));

function importBase(): ImportProblem {
  // Mesh bytes go to the worker once (it caches parsed meshes by key).
  return { kind: "import", parts: parts.map(({ data, ...p }) => p), units: $<HTMLSelectElement>("units").value as "mm" | "m", cellSize: num("cellSize"), stub: num("stub"), Tin: num("Tin"), ports: [], heaters: [] };
}
const sideName: Record<Side, string> = { "x-": "x−", "x+": "x+", "y-": "y−", "y+": "y+", "z-": "z−", "z+": "z+" };
const tang: Record<Side, string> = { "x-": "y,z", "x+": "y,z", "y-": "x,z", "y+": "x,z", "z-": "x,y", "z+": "x,y" };
async function doScan() {
  if (!parts.length) throw new Error("add meshes first");
  if (!parts.some((p) => p.role === "coolant")) throw new Error("one part must be the coolant volume");
  status("finding openings…");
  const q = importBase();
  const sent = parts.map((p) => ({ ...p, data: p.data!.slice(0) }));
  scan = await call<ScanResult>("scan", { ...q, parts: sent }, sent.map((p) => p.data));
  const u = q.units;
  $("scanInfo").textContent = `${scan.openings.length} opening(s); ${scan.cells.toLocaleString()} cells${Object.values(scan.leaks).some((x) => x > 0) ? "; WARNING: a mesh is not closed" : ""}`;
  const el = $("openings");
  el.innerHTML = "";
  scan.openings.forEach((o: Opening, i) => {
    const row = document.createElement("div");
    row.className = "op";
    const t = document.createElement("span");
    t.textContent = `${sideName[o.side]} at ${tang[o.side]} = ${o.centroid.map((x) => x.toFixed(1)).join(", ")} ${u}, ${o.area.toFixed(1)} ${u}²`;
    const s = document.createElement("select");
    s.add(new Option("closed", "")); s.add(new Option("inlet", "inlet")); s.add(new Option("outlet", "outlet"));
    s.dataset.i = String(i);
    row.append(t, s);
    el.append(row);
  });
  $("portsBox").classList.remove("hidden"); $("heaterBox").classList.remove("hidden");
  status(scan.openings.length ? "choose an inlet and an outlet" : "no coolant reaches the outside of the parts: no ports possible", scan.openings.length ? "" : "err");
}
$("scan").onclick = () => doScan().catch((e) => status(e.message, "err"));

function importProblem(): ImportProblem {
  if (!scan) throw new Error("find openings first");
  const q = importBase();
  const chosen = Array.from(document.querySelectorAll<HTMLSelectElement>("#openings select")).filter((s) => s.value).map((s) => ({ o: scan!.openings[Number(s.dataset.i)]!, kind: s.value as "inlet" | "outlet" }));
  const inlets = chosen.filter((c) => c.kind === "inlet");
  if (!inlets.length || !chosen.some((c) => c.kind === "outlet")) throw new Error("choose at least one inlet and one outlet");
  const Ain = inlets.reduce((a, c) => a + c.o.area, 0);
  q.ports = chosen.map((c, i) => ({ name: `${c.kind}${i}`, side: c.o.side, near: c.o.centroid, kind: c.kind, ...(c.kind === "inlet" ? { lpm: (num("lpm") * c.o.area) / Ain } : {}) }));
  const r = ["hx0", "hx1", "hy0", "hy1"].map((k) => $(k).value.trim());
  const box = scan.box;
  const rect = r.every((x) => x === "") ? undefined : ([r[0] || box[0], r[1] || box[1], r[2] || box[2], r[3] || box[3]].map(Number) as [number, number, number, number]);
  q.heaters = [{ side: $<HTMLSelectElement>("hSide").value as Side, rect, power: num("hPower") }];
  return q;
}

function plateProblem(): PlateProblem {
  return {
    kind: "plate", nCh: num("nCh"), wCh: num("wCh"), wFin: num("wFin"), hCh: num("hCh"), lCh: num("lCh"), base: num("base"), lid: num("lid"),
    sideWall: num("sideWall"), header: num("header"), ports: $<HTMLSelectElement>("ports").value as PlateProblem["ports"], metal: Number($<HTMLSelectElement>("metal").value),
    lpm: num("lpm"), Tin: num("Tin"), power: num("power"), heaterLength: Math.min(num("heaterLength"), num("lCh")), resolution: num("resolution"),
  };
}

/** Reynolds number of the coolant where it is fastest (channels, or the inlet opening). */
function reynolds(q: PlateProblem | ImportProblem): { Re: number; where: string } {
  const rho = 998, mu = waterViscosity(q.Tin + 273.15), Q = (num("lpm") * 1e-3) / 60;
  if (q.kind === "plate") {
    const w = q.wCh * 1e-3, h = q.hCh * 1e-3, Dh = (2 * w * h) / (w + h), V = Q / (q.nCh * w * h);
    return { Re: (rho * V * Dh) / mu, where: "channels" };
  }
  const sc = q.units === "mm" ? 1e-3 : 1;
  const A = Math.min(...q.ports.filter((p) => p.kind === "inlet").map((p) => scan!.openings.find((o) => o.side === p.side && o.centroid === p.near)!.area)) * sc * sc;
  const Dh = Math.sqrt((4 * A) / Math.PI);
  return { Re: (rho * (Q / A) * Dh) / mu, where: "inlet port" };
}

// --- solve -----------------------------------------------------------------------------------
let running = false;
$("run").onclick = async () => {
  if (running) {
    // Stop: the solver has no cancellation point, so the worker (and its GPU device) is replaced.
    worker.terminate(); for (const p of pending.values()) p.reject(new Error("stopped")); pending.clear();
    worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" }); wire(worker);
    parts.forEach((p) => (p.key = `p${partKey++}`)); // the new worker has no cached meshes
    if (mode === "import" && parts.length) await doScan().catch(() => {});
    return;
  }
  let q: PlateProblem | ImportProblem;
  try {
    q = mode === "plate" ? plateProblem() : importProblem();
  } catch (e) { status((e as Error).message, "err"); return; }
  const { Re, where } = reynolds(q);
  const sel = $<HTMLSelectElement>("model").value;
  const model = sel === "auto" ? (Re > 2300 ? "sst" : "laminar") : (sel as "laminar" | "sst");
  running = true; $("run").textContent = "Stop";
  logEl.textContent = `Re ${Re.toFixed(0)} in the ${where}: ${model === "sst" ? "turbulent (k-ω SST)" : "laminar"}\n`;
  try {
    const res = await call<SolveResult>("solve", { problem: q, model });
    show(res, model, Re, where);
    status(`solved in ${res.seconds.toFixed(1)} s`);
  } catch (e) {
    status((e as Error).message, "err");
  } finally {
    running = false; $("run").textContent = "Solve";
  }
};

function show(r: SolveResult, model: string, Re: number, where: string) {
  $("empty").classList.add("hidden"); $("out").classList.remove("hidden");
  const tile = (k: string, v: string, u: string) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}<span class="u">${u}</span></div></div>`;
  const tiles = [
    tile("Thermal resistance", (r.resistance * 1e3).toFixed(1), "mK/W"),
    tile("Hottest heater point", r.heaterMax.toFixed(1), "°C"),
    tile("Mean heater temperature", r.heaterMean.toFixed(1), "°C"),
    tile("Pressure drop", r.dp >= 1e3 ? (r.dp / 1e3).toFixed(2) : r.dp.toFixed(0), r.dp >= 1e3 ? "kPa" : "Pa"),
    tile("Outlet temperature", r.outletBulk.toFixed(1), "°C"),
  ];
  if (r.maldistribution !== undefined) tiles.push(tile("Channel flow spread", (r.maldistribution * 100).toFixed(1), "%"));
  tiles.push(tile(`Reynolds (${where})`, Re.toFixed(0), model === "sst" ? "SST" : "laminar"));
  tiles.push(tile("Grid", (r.cells / 1e3).toFixed(0) + "k", `cells, ${r.seconds.toFixed(0)} s`));
  $("tiles").innerHTML = tiles.join("");
  const notes: string[] = [];
  if (r.unsteady && r.unsteady.fluctuation > 1e-3) notes.push(`The flow did not settle: outputs are time-averages over ${r.unsteady.steps} steps (fluctuation ${(r.unsteady.fluctuation * 100).toFixed(1)}% of max speed).`);
  // Turbulent separation from round pins moves with wall resolution (TURBULENT_BLUFF_CELLS, resolution.ts):
  // Ames pin fins read -30% / -22% / -11% friction at 16 / 24 / 32 cells across.
  if (model === "sst" && r.bluff && r.bluff.medianCells < 32) {
    const need = (num("cellSize") * r.bluff.medianCells) / 32;
    notes.push(`Round pins are about ${r.bluff.medianCells.toFixed(0)} cells across; turbulent separation needs about 32, so the pressure drop may be low by 10-30%. A cell size near ${need.toPrecision(2)} mm would resolve them.`);
  }
  if (Math.abs(r.closure) > 1e-6) notes.push(`Energy balance closes to ${r.closure.toExponential(1)}.`);
  if (notes.length) status(notes.join(" "), "warn");
  const f = $("fields");
  f.innerHTML = "";
  const cards = r.slices.map((s) => {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<h3>${s.name} <span style="color:var(--ink3);font-weight:400">(z = ${(s.z * 1e3).toFixed(2)} mm)</span></h3><canvas></canvas><div class="tip"></div>`;
    f.append(card);
    return card;
  });
  const sc = $("splitCard");
  sc.classList.toggle("hidden", !r.channelFlow);
  // Draw once every card is laid out, and again whenever the layout changes width.
  redraw = () => {
    r.slices.forEach((s, i) => drawField(cards[i]!.querySelector("canvas")!, cards[i]!.querySelector(".tip")!, r.xf, r.yf, s));
    if (r.channelFlow) drawSplit($<HTMLCanvasElement>("split"), sc.querySelector(".tip")!, r.channelFlow);
  };
  requestAnimationFrame(redraw);
}
let redraw = () => {};
let lastW = 0;
new ResizeObserver(() => { const w = $("fields").clientWidth; if (w !== lastW) { lastW = w; redraw(); } }).observe($("fields"));

call<{ adapter: string }>("init").then(() => ($("gpu").textContent = "WebGPU ready")).catch((e) => {
  $("gpu").textContent = "WebGPU unavailable";
  status(`This page needs WebGPU (Chrome or Edge 113+, Safari 18+): ${e.message}`, "err");
  ($("run") as HTMLButtonElement).disabled = true;
});
void FLUID;
