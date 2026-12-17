import { attachOrbitControls, configureCanvas, OrbitCamera, requestComputeDevice } from "webgpu-compute-kit";
import { loadHeatpack, requireField, type Heatpack } from "@stonelab/physics/heat/heatpack";
import { HeatSolver, type DrivingParams } from "@stonelab/physics/heat/solver";
import { VolumeRenderer, type DisplayRange } from "@stonelab/render/heat/renderer";
import {
  averagePower,
  axisLength,
  cellIndex,
  cellOf,
  drivePower,
  fieldStats,
  formatDuration,
  History,
  hotMaterials,
  ALUMINA_LIKE,
  slice,
  wallMask,
  type Axis,
  type Cell,
  type Drive,
} from "./model.js";
import { SliceView, type Arrows, type Marker } from "./slice-view.js";
import { cellFields } from "@stonelab/physics/em/fields";
import { HistoryChart } from "./history-chart.js";
import { LiveEm, type Polarization, type Resonance, type Spectrum } from "./live-em.js";
import { SpectrumChart, type SpectrumLine } from "./spectrum-chart.js";

// The microwave page: an EM-heated .heatpack (stonelab.export_heatpack --scenario
// microwave_heating) stepped live by HeatSolver. The heat source is either the pack's
// precomputed mode (StoneLab's closed form, or a Meep / openEMS / Palace result) or a live
// FdtdSolver on the same grid, driven by an antenna you place and tune. Read back a few times a
// second for the cross-section, the history and the energy check.

const DEFAULT_PACK = "/microwave_heating.heatpack";
// the scenes this page ships (public/); ?pack=<url> loads any other absorbed-power pack
const SCENES: { pack: string; name: string }[] = [
  { pack: "/microwave_heating.heatpack", name: "PTFE-filled cavity (closed-form TE101)" },
  { pack: "/loaded_block_heating.heatpack", name: "Alumina block (Palace mode 1)" },
];
const SPECTRUM_INTERVAL_MS = 1000;
const READ_INTERVAL_MS = 400;
// Insulated walls conserve heat: stored must equal absorbed. f32 accumulation over thousands of
// steps drifts from exact; past this relative error something is wrong, not rounding.
const BALANCE_TOLERANCE = 1e-3;
const NO_DRIVING: DrivingParams = { amplitude: 0, period: 1 };
const F_MIN = 1.0e9;
const F_MAX = 3.0e9;

type Walls = "insulated" | "cooled";
type RangeMode = "live" | "ambient";
type HeatFrom = "mode" | "live";
type Show = "temperature" | "glow" | "rms" | "instant";
// where a body first glows visibly in the dark (dull red), deg C
const DRAPER_POINT = 525;
type ClickSets = "probe" | "antenna";
type ArrowKind = "none" | "e" | "h";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`microwave.html is missing #${id}`);
  return el as T;
};

function showBanner(message: string, kind: "error" | "warn" = "error"): void {
  const banner = $("banner");
  banner.textContent = message;
  banner.className = `banner ${kind}`;
  banner.hidden = false;
}

const ghz = (f: number) => `${(f / 1e9).toFixed(3)} GHz`;

async function main(): Promise<void> {
  const status = $("status");
  const canvas = $<HTMLCanvasElement>("canvas");
  const requested = new URLSearchParams(location.search).get("pack") ?? DEFAULT_PACK;
  {
    const select = $<HTMLSelectElement>("scene");
    const scenes = SCENES.some((s) => s.pack === requested) ? SCENES : [...SCENES, { pack: requested, name: requested }];
    for (const scene of scenes) {
      const option = document.createElement("option");
      option.value = scene.pack;
      option.textContent = scene.name;
      option.selected = scene.pack === requested;
      select.appendChild(option);
    }
    select.addEventListener("change", () => {
      const url = new URL(location.href);
      url.searchParams.set("pack", select.value);
      location.href = url.toString();
    });
  }

  let device: GPUDevice;
  try {
    ({ device } = await requestComputeDevice());
  } catch (err) {
    showBanner(`WebGPU is not available here (${(err as Error).message}). Use Chrome or Edge 113+, or Safari 26+.`);
    status.textContent = "no WebGPU";
    return;
  }
  void device.lost.then((info) => {
    if (info.reason !== "destroyed") showBanner(`The GPU device was lost (${info.message || info.reason}). Reload the page to start again.`);
  });

  const target = configureCanvas(device, canvas);
  const { context, format } = target;

  // ?pack=<url> loads another absorbed-power pack, e.g. one built from a Meep or Palace mode
  const packUrl = requested;
  status.textContent = `loading ${packUrl}…`;
  let pack: Heatpack;
  try {
    pack = await loadHeatpack(packUrl);
  } catch (err) {
    showBanner(`Could not load ${packUrl}: ${(err as Error).message}`);
    status.textContent = "no heatpack";
    return;
  }
  const reference = pack.manifest.reference;
  if (reference.kind !== "absorbed_power" || !pack.fields.has("source")) {
    showBanner(`${packUrl} is a ${pack.manifest.scenario} pack; this page needs an absorbed-power pack with a source field (stonelab-export-heatpack --scenario microwave_heating).`);
    status.textContent = "wrong heatpack";
    return;
  }
  const { absorbedPower, ambientTemperature, cellVolume } = reference;
  const limits = reference.limits ?? [];
  const { grid, dt } = pack.manifest;
  const cellCount = grid.nx * grid.ny * grid.nz;
  const baseSource = requireField(pack, "source");
  const capacity = requireField(pack, "volumetricHeatCapacity");
  const packFixed = requireField(pack, "fixedMask");
  const active = requireField(pack, "active");
  const material = requireField(pack, "material");
  const walls = wallMask(grid);
  const cooledMask = packFixed.map((v, i) => Math.max(v, walls[i]!));
  const modeUnit = baseSource.map((v) => v / absorbedPower);
  const wattsOf = (unit: Float32Array) => {
    let w = 0;
    for (let i = 0; i < cellCount; i++) w += unit[i]! * capacity[i]! * cellVolume;
    return w;
  };
  if (!(wattsOf(modeUnit) > 0)) {
    showBanner(`${packUrl}'s source absorbs no power.`);
    return;
  }

  const solver = new HeatSolver(device, pack);
  const extent: [number, number, number] = [grid.nx * grid.dx, grid.ny * grid.dy, grid.nz * grid.dz];
  const masks = { active: requireField(pack, "active"), material: requireField(pack, "material") };
  const heatRenderer = new VolumeRenderer(device, context, format, solver, masks, { extent, palette: "heating", outline: true });

  // ---- live EM, when the pack carries its EM materials and the cells are cubic ----
  let live: LiveEm | null = null;
  let liveProblem: string | null = null;
  const permittivity = pack.fields.get("permittivity");
  const lossTangent = pack.fields.get("lossTangent");
  if (!permittivity || !lossTangent) {
    liveProblem = "this pack carries no EM materials (permittivity, lossTangent); re-export it with stonelab-export-heatpack";
  } else {
    liveProblem = LiveEm.unsupported(grid);
    if (!liveProblem) {
      try {
        const f0 = reference.frequency ?? 2.45e9;
        live = new LiveEm(device, grid, permittivity, lossTangent, f0);
        // start on the grid's own resonance nearest the pack's mode, so it rings up
        const nearest = live.resonances(F_MIN, F_MAX).reduce<Resonance | null>((best, r) => (!best || Math.abs(r.frequency - f0) < Math.abs(best.frequency - f0) ? r : best), null);
        if (nearest) live.setFrequency(nearest.frequency);
      } catch (err) {
        liveProblem = `live FDTD failed to start: ${(err as Error).message}`;
        live = null;
      }
    }
  }
  const packModes = reference.modes ?? [];
  // the grid's own resonances for a homogeneous fill; otherwise the modes the pack's solvers found
  const gridResonances = live ? live.resonances(F_MIN, F_MAX) : [];
  const resonances: Resonance[] = gridResonances.length
    ? gridResonances
    : packModes
        .filter((m) => m.solver === packModes[0]!.solver)
        .map((m) => ({ label: `${m.solver} ${m.label}`, frequency: m.frequency, polarization: null }));
  const spectrumLines: SpectrumLine[] = [
    ...packModes.map((m) => ({ frequency: m.frequency, label: `${m.solver} ${m.label}`, source: m.solver })),
    ...gridResonances.map((r) => ({ frequency: r.frequency, label: r.label, source: "grid" })),
  ];
  const spectrumChart = new SpectrumChart($<HTMLCanvasElement>("spectrum"));
  const emRenderer = live ? new VolumeRenderer(device, context, format, live.solver, masks, { extent, palette: "heating", outline: true }) : null;

  const camera = new OrbitCamera();
  const controls = attachOrbitControls(canvas, camera);

  const state = {
    drive: { power: absorbedPower, mode: "continuous", duty: 0.5, period: 120 } as Drive,
    walls: "insulated" as Walls,
    heatFrom: "mode" as HeatFrom,
    show: "temperature" as Show,
    clickSets: "probe" as ClickSets,
    stepsPerFrame: 1,
    playing: true,
    range: "live" as RangeMode,
    outline: true,
    axis: "y" as Axis,
    sliceIndex: Math.floor(grid.ny / 2),
    probe: null as Cell | null,
    peakCell: null as Cell | null,
    // K/s per watt absorbed, per cell, and the watts it carries (1, up to rounding; 0 while a
    // live field has not rung up)
    unit: modeUnit,
    unitWatts: wattsOf(modeUnit),
    // energy put in by the source, and the point the balance is measured from (moved when the
    // walls change, since cooled walls carry heat away)
    absorbed: 0,
    base: { absorbed: 0, stored: 0 },
    rebase: false,
    lastStored: 0,
    lastAbsorbed: 0,
    // the share of the power going in that is still being stored (cooled walls: 0 at steady state)
    storing: NaN,
    low: 0,
    high: 1,
    appliedPower: NaN,
    halted: false,
    fieldRms: null as Float32Array | null,
    peakRms: 0,
    // the glow view's exposure, in stops
    exposureStops: 6,
    arrows: "none" as ArrowKind,
    // E and H at cell centres from the last node read
    cellE: null as Float32Array | null,
    cellH: null as Float32Array | null,
    // material limits passed (names), for the warning
    pastLimits: [] as string[],
    hot: { ...ALUMINA_LIKE },
    hotAtPeak: null as { eps: number; tand: number } | null,
    spectrum: null as Spectrum | null,
  };
  const history = new History(720);
  const scaled = new Float32Array(cellCount);
  const applyPower = (watts: number) => {
    if (watts === state.appliedPower) return;
    for (let i = 0; i < cellCount; i++) scaled[i] = state.unit[i]! * watts;
    solver.setSource(scaled);
    state.appliedPower = watts;
  };
  const setUnit = (unit: Float32Array) => {
    state.unit = unit as Float32Array<ArrayBuffer>;
    state.unitWatts = wattsOf(unit);
    state.appliedPower = NaN;
  };
  applyPower(drivePower(state.drive, 0));

  const sliceView = new SliceView($<HTMLCanvasElement>("slice"), {
    pick: (cell) => {
      if (state.clickSets === "antenna" && live) {
        live.setAntenna(cell);
      } else {
        state.probe = cell;
      }
      renderReadouts();
      renderSlice();
    },
    hover: (cell, value) => {
      const unit = state.show === "temperature" ? "°C" : "V/m rms (antenna scale)";
      $("sliceHover").textContent = cell && value !== null ? `${describeCell(cell)} · ${value.toPrecision(4)} ${unit}` : "hover for a cell's value; click to probe it";
    },
  });
  const chart = new HistoryChart($<HTMLCanvasElement>("chart"));
  let latest: Float32Array | null = null;
  let latestStats: ReturnType<typeof fieldStats> | null = null;

  const mm = (cells: number, spacing: number) => ((cells + 0.5) * spacing * 1000).toFixed(1);
  function describeCell(c: Cell): string {
    return `(${mm(c.x, grid.dx)}, ${mm(c.y, grid.dy)}, ${mm(c.z, grid.dz)}) mm`;
  }

  // ---- stepping ----
  const fieldShown = () => state.show === "rms" || state.show === "instant";
  const emRunning = () => live !== null && (state.heatFrom === "live" || fieldShown());

  function advance(steps: number): void {
    for (let i = 0; i < steps; i++) {
      const watts = drivePower(state.drive, solver.stepIndex * dt);
      applyPower(watts);
      solver.step(1, NO_DRIVING);
      state.absorbed += state.unitWatts * watts * dt;
    }
  }

  function reset(): void {
    solver.reset();
    state.absorbed = 0;
    state.base = { absorbed: 0, stored: 0 };
    state.lastStored = 0;
    state.lastAbsorbed = 0;
    state.storing = NaN;
    state.rebase = false;
    state.halted = false;
    state.pastLimits = [];
    state.appliedPower = NaN;
    applyPower(drivePower(state.drive, 0));
    history.clear();
    $("banner").hidden = true;
    void readBack();
  }

  function setWalls(w: Walls): void {
    state.walls = w;
    solver.setFixedMask(w === "cooled" ? cooledMask : packFixed);
    state.rebase = true;
  }

  function setHeatFrom(from: HeatFrom): void {
    if (from === "live" && !live) return;
    state.heatFrom = from;
    // the precomputed mode is ready now; the live field takes over at the next read-back
    setUnit(from === "mode" ? modeUnit : state.unit);
  }

  function setShow(show: Show): void {
    if ((show === "rms" || show === "instant") && !live) return;
    state.show = show;
    if (live) live.solver.setVolume(show === "instant" ? { mode: "component", component: live.polarization } : { mode: "rms" });
  }

  // ---- reading back ----
  let reading = false;
  async function readBack(): Promise<void> {
    if (reading) return;
    reading = true;
    try {
      const absorbed = state.absorbed;
      const t = solver.stepIndex * dt;
      const power = drivePower(state.drive, Math.max(0, t - dt));
      const [values, field] = await Promise.all([
        solver.readTemperature(),
        live && emRunning() ? live.heatDistribution(capacity, cellVolume) : Promise.resolve(null),
      ]);
      if (field) {
        state.fieldRms = field.rms;
        state.peakRms = field.peakRms;
        if (state.heatFrom === "live") setUnit(field.unitSource);
      }
      if (live && emRunning() && state.arrows !== "none") {
        const nodes = await live.solver.readNodes();
        if (nodes) {
          const f = cellFields([grid.nx, grid.ny, grid.nz], nodes.e, nodes.h);
          state.cellE = f.e;
          state.cellH = f.h;
        }
      }
      const stats = fieldStats(values, ambientTemperature, capacity, cellVolume, active);
      // hot materials: the live field sees the dielectric as it is now
      if (live && state.heatFrom === "live" && state.hot.enabled) {
        const cold = live.coldMaterials;
        const hot = hotMaterials(cold.permittivity, cold.lossTangent, values, ambientTemperature, state.hot, active);
        live.setMaterials(hot.permittivity, hot.lossTangent);
        state.hotAtPeak = { eps: hot.permittivity[stats.peakIndex]!, tand: hot.lossTangent[stats.peakIndex]! };
      }
      latest = values;
      latestStats = stats;
      // material limits: the model keeps heating a solid past them; say so
      const past = limits.filter((l) => {
        for (let i = 0; i < values.length; i++) if (material[i] === l.index && active[i]! > 0.5 && values[i]! > l.celsius) return true;
        return false;
      });
      const names = past.map((l) => `${l.material} ${l.what} at ${l.celsius} °C`);
      if (names.join() !== state.pastLimits.join()) {
        state.pastLimits = names;
        if (names.length) showBanner(`Past a material limit: ${names.join("; ")}. The model keeps treating it as a solid; lower the power, cool the walls, or reset.`, "warn");
        else if (!state.halted) $("banner").hidden = true;
      }
      // an unstable step shows as values that are no longer numbers
      if (stats.nonFinite > 0) {
        state.playing = false;
        state.halted = true;
        showBanner(`The solution went unstable at ${formatDuration(t)} (${stats.nonFinite} cells not finite). Paused; Reset to start again.`);
      }
      if (state.rebase) {
        state.base = { absorbed, stored: stats.heat };
        state.rebase = false;
      }
      state.peakCell = cellOf(grid, stats.peakIndex);
      if (!state.probe) state.probe = state.peakCell;
      state.low = state.range === "live" ? ambientTemperature + stats.low : ambientTemperature;
      state.high = Math.max(state.low + 1, ambientTemperature + stats.peak);
      const probe = values[cellIndex(grid, state.probe)]! - ambientTemperature;
      history.push({ t, peak: stats.peak, mean: stats.mean, probe, absorbed, stored: stats.heat, power });
      const dAbsorbed = absorbed - state.lastAbsorbed;
      if (dAbsorbed > 0) state.storing = (stats.heat - state.lastStored) / dAbsorbed;
      state.lastAbsorbed = absorbed;
      state.lastStored = stats.heat;
      renderReadouts();
      renderSlice();
      chart.draw(history.all, ambientTemperature);
    } catch (err) {
      showBanner(`Reading back failed: ${(err as Error).message}`, "warn");
    } finally {
      reading = false;
    }
  }

  // ---- rendering the panel ----
  function renderSlice(): void {
    const showField = fieldShown() && state.fieldRms;
    const values = showField ? state.fieldRms : latest;
    if (!values) return;
    const s = slice(values, grid, state.axis, state.sliceIndex);
    const spacing = { x: grid.dx, y: grid.dy, z: grid.dz };
    const range = showField ? { low: 0, high: Math.max(state.peakRms, 1e-30) } : { low: state.low, high: state.high };
    const markers: Marker[] = [];
    if (state.peakCell && !showField) markers.push({ cell: state.peakCell, kind: "peak" });
    if (state.probe) markers.push({ cell: state.probe, kind: "probe" });
    if (live && (state.heatFrom === "live" || showField)) markers.push({ cell: live.antenna, kind: "antenna" });
    sliceView.update(s, range, [spacing[s.across], spacing[s.up]], markers, slice(active, grid, state.axis, state.sliceIndex).values, sliceArrows(s.across, s.up));
    const position = (s.index + 0.5) * spacing[state.axis] * 1000;
    $("sliceLabel").textContent = `${state.axis} = ${position.toFixed(1)} mm (cell ${s.index + 1} of ${axisLength(grid, state.axis)})${showField ? " · rms |E|" : ""}`;
  }

  // the chosen vectors' in-plane components on the current plane
  function sliceArrows(across: Axis, up: Axis): Arrows | null {
    const source = state.arrows === "e" ? state.cellE : state.arrows === "h" ? state.cellH : null;
    if (!source || !emRunning()) return null;
    const component = (axis: Axis) => {
      const a = "xyz".indexOf(axis);
      return Float32Array.from({ length: cellCount }, (_, c) => source[c * 3 + a]!);
    };
    return {
      u: slice(component(across), grid, state.axis, state.sliceIndex).values,
      v: slice(component(up), grid, state.axis, state.sliceIndex).values,
      colour: state.arrows === "e" ? "#8ff0b4" : "#c9a4ff",
    };
  }

  function renderReadouts(): void {
    const absorbed = state.lastAbsorbed;
    const stored = state.lastStored;
    const stats = latestStats;
    const t = solver.stepIndex * dt;
    $("time").textContent = formatDuration(t);
    const on = drivePower(state.drive, t) > 0;
    $("magnetron").textContent = on ? "on" : "off";
    $("magnetron").className = `chip ${on ? "hot" : "muted"}`;
    $("heatFromNote").textContent =
      state.heatFrom === "mode"
        ? "The pack's mode: StoneLab's closed-form TE101 loss, or whatever solver result the pack was built from."
        : state.unitWatts > 0
          ? "The live FDTD field's loss, renormalised to the absorbed power every read-back."
          : "Waiting for the live field to ring up: nothing heats until it holds energy.";
    renderEm();
    if (!stats) return;
    $("peak").textContent = `${(ambientTemperature + stats.peak).toFixed(1)} °C`;
    $("peakAt").textContent = state.peakCell ? describeCell(state.peakCell) : "—";
    $("mean").textContent = `${(ambientTemperature + stats.mean).toFixed(1)} °C`;
    if (state.probe && latest) {
      $("probe").textContent = `${latest[cellIndex(grid, state.probe)]!.toFixed(1)} °C`;
      $("probeAt").textContent = describeCell(state.probe);
    }
    $("stored").textContent = `${(stored / 1000).toFixed(2)} kJ`;
    $("absorbed").textContent = `${(absorbed / 1000).toFixed(2)} kJ`;

    const inAbsorbed = absorbed - state.base.absorbed;
    const inStored = stored - state.base.stored;
    const balance = $("balance");
    const flow = $("flow");
    if (state.walls === "insulated") {
      $("balanceLabel").textContent = "Energy balance";
      if (inAbsorbed > 0) {
        const error = Math.abs(inStored - inAbsorbed) / inAbsorbed;
        balance.textContent = `${error.toExponential(1)} off`;
        balance.className = `chip ${error <= BALANCE_TOLERANCE ? "ok" : "warn"}`;
      } else {
        balance.textContent = "nothing absorbed yet";
        balance.className = "chip muted";
      }
      flow.textContent = "insulated: none leaves";
    } else {
      $("balanceLabel").textContent = "Lost through walls";
      balance.textContent = `${((inAbsorbed - inStored) / 1000).toFixed(2)} kJ`;
      balance.className = "chip muted";
      flow.textContent = Number.isFinite(state.storing) ? `storing ${Math.max(0, 100 * state.storing).toFixed(0)}% of the input` : "—";
    }
    const showField = fieldShown();
    $("glowNote").textContent =
      stats.peak + ambientTemperature >= DRAPER_POINT
        ? `the hottest cell, ${(stats.peak + ambientTemperature).toFixed(0)} °C, is past the Draper point (~${DRAPER_POINT} °C): it glows`
        : `the hottest cell is ${(stats.peak + ambientTemperature).toFixed(0)} °C; nothing glows visibly below ~${DRAPER_POINT} °C, so the glow view stays dark until then`;
    $("rampLow").textContent = showField ? (state.show === "instant" ? "−" : "0") : `${state.low.toFixed(0)} °C`;
    $("rampHigh").textContent = showField ? (state.show === "instant" ? "+" : "max |E|") : `${state.high.toFixed(0)} °C`;
    $("ramp").className = state.show === "instant" ? "ramp diverging" : "ramp";
    status.textContent = state.halted ? "halted" : state.playing ? "running" : "paused";
  }

  function renderSpectrum(): void {
    if (!live) return;
    spectrumChart.draw(state.spectrum, spectrumLines, live.frequency, F_MIN, F_MAX);
    const sp = state.spectrum;
    if (!sp || !sp.peaks.length) {
      $("spectrumPeaks").textContent = emRunning() ? "recording the probe…" : "start the live FDTD to record";
      return;
    }
    // each line beside every solver's value for the mode it is nearest (a solver on the same Yee
    // grid agreeing is expected; the converged one is the real check)
    const rows = [...sp.peaks.slice(0, 4)].sort((a, b) => a.frequency - b.frequency).map((p) => {
      const near = packModes.length
        ? packModes.reduce((a, b) => (Math.abs(b.frequency - p.frequency) < Math.abs(a.frequency - p.frequency) ? b : a))
        : null;
      if (!near || Math.abs(p.frequency - near.frequency) > 0.03 * near.frequency) return `${ghz(p.frequency)} · no listed mode`;
      const vs = packModes
        .filter((m) => m.label === near.label)
        .map((m) => `${m.solver} ${((100 * (p.frequency - m.frequency)) / m.frequency).toFixed(2)}%`)
        .join(", ");
      return `${ghz(p.frequency)} · ${near.label}: ${vs}`;
    });
    $("spectrumPeaks").textContent = `${rows.join("\n")}\n(record ${(sp.span * 1e9).toFixed(0)} ns: lines resolve to ~${(1 / sp.span / 1e6).toFixed(0)} MHz)`;
  }

  function renderEm(): void {
    if (!live) {
      $("emStatus").textContent = liveProblem ?? "—";
      return;
    }
    const f = live.frequency;
    $("frequencyValue").textContent = ghz(f);
    const nearest = resonances.reduce<Resonance | null>((best, r) => (!best || Math.abs(r.frequency - f) < Math.abs(best.frequency - f) ? r : best), null);
    $("emTime").textContent = `${(live.solver.time * 1e9).toFixed(1)} ns`;
    $("emSteps").textContent = live.solver.steps.toLocaleString();
    const axis = (p: Polarization | null) => (p === null ? "mixed" : `E.${"xyz"[p]}`);
    $("emNearest").textContent = nearest ? `${nearest.label} (${axis(nearest.polarization)}), ${(((f - nearest.frequency) / nearest.frequency) * 100).toFixed(2)}% off` : "—";
    const mismatch = nearest && nearest.polarization !== null && nearest.polarization !== live.polarization && Math.abs(f - nearest.frequency) < 0.01 * nearest.frequency;
    $("emAntenna").textContent = `${describeCell(live.antenna)} · E.${"xyz"[live.polarization]}`;
    $("emField").textContent = state.peakRms > 0 ? `${state.peakRms.toPrecision(3)} V/m rms per V/m of drive` : "—";
    renderSpectrum();
    const limited = live.budget < live.stepsPerFrame ? ` (GPU keeps up with ${live.budget})` : "";
    $("emSpeedValue").textContent = `${live.stepsPerFrame}${limited} × ${(live.solver.dt * 1e12).toFixed(1)} ps · ${Math.round(1 / (live.frequency * live.solver.dt))}/period`;
    $("hotAtPeak").textContent = state.hot.enabled && state.hotAtPeak && state.heatFrom === "live"
      ? `eps ${state.hotAtPeak.eps.toFixed(3)}, tan d ${state.hotAtPeak.tand.toExponential(2)} at the hottest cell`
      : state.hot.enabled ? "applies while the heat source is Live FDTD" : "off: the dielectric keeps its cold eps and loss";
    $("emStatus").textContent =
      live.problem ??
      (mismatch
        ? `${nearest!.label}'s field is along ${"xyz"[nearest!.polarization!]}: an E.${"xyz"[live.polarization]} antenna barely couples to it. Switch the polarization to ring it up.`
        : emRunning()
          ? "running"
          : "paused (heat from the mode, temperature shown)");
    document.querySelectorAll<HTMLButtonElement>("#resonances button").forEach((chip) => {
      chip.setAttribute("aria-pressed", String(Math.abs(Number(chip.dataset.frequency) - f) < 1e3));
    });
  }

  // ---- controls ----
  {
    const holder = $("resonances");
    for (const r of resonances) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.dataset.frequency = String(r.frequency);
      chip.textContent = `${r.label} ${(r.frequency / 1e9).toFixed(3)}`;
      const others = packModes.filter((m) => Math.abs(m.frequency - r.frequency) < 0.02 * r.frequency).map((m) => `${m.solver} ${ghz(m.frequency)}`);
      chip.title = gridResonances.length
        ? `${r.label}: ${ghz(r.frequency)} on this grid, E ${r.polarization === null ? "in several directions" : `along ${"xyz"[r.polarization]}`}`
        : `${r.label}: ${others.join(", ")}`;
      chip.addEventListener("click", () => {
        live?.setFrequency(r.frequency);
        syncControls();
      });
      holder.appendChild(chip);
    }
    if (!resonances.length) holder.textContent = live ? "no resonances known for this pack" : "";
  }

  function syncControls(): void {
    const pulsed = state.drive.mode === "pulsed";
    $<HTMLInputElement>("duty").disabled = !pulsed;
    $<HTMLInputElement>("period").disabled = !pulsed;
    $("pulseControls").classList.toggle("disabled", !pulsed);
    $("powerValue").textContent = `${state.drive.power.toFixed(1)} W`;
    $("dutyValue").textContent = `${Math.round(state.drive.duty * 100)}%`;
    $("periodValue").textContent = formatDuration(state.drive.period);
    $("averagePower").textContent = `${averagePower(state.drive).toFixed(2)} W average`;
    $("speedValue").textContent = `${state.stepsPerFrame} × ${dt >= 1 ? dt.toFixed(1) : dt.toPrecision(2)} s`;
    $("exposureValue").textContent = `${state.exposureStops >= 0 ? "+" : ""}${state.exposureStops} stops`;
    $("playPause").textContent = state.playing ? "Pause" : "Play";
    const pressed: [string, boolean][] = [
      ["modeContinuous", !pulsed],
      ["modePulsed", pulsed],
      ["wallsInsulated", state.walls === "insulated"],
      ["wallsCooled", state.walls === "cooled"],
      ["heatFromMode", state.heatFrom === "mode"],
      ["heatFromLive", state.heatFrom === "live"],
      ["showTemperature", state.show === "temperature"],
      ["showGlow", state.show === "glow"],
      ["showRms", state.show === "rms"],
      ["showInstant", state.show === "instant"],
      ["rangeLive", state.range === "live"],
      ["rangeAmbient", state.range === "ambient"],
      ["axisX", state.axis === "x"],
      ["axisY", state.axis === "y"],
      ["axisZ", state.axis === "z"],
      ["clickProbe", state.clickSets === "probe"],
      ["arrowsNone", state.arrows === "none"],
      ["arrowsE", state.arrows === "e"],
      ["arrowsH", state.arrows === "h"],
      ["clickAntenna", state.clickSets === "antenna"],
    ];
    if (live) {
      pressed.push(["waveContinuous", live.waveform === "continuous"], ["wavePulse", live.waveform === "pulse"]);
      for (const p of [0, 1, 2] as const) pressed.push([`pol${"XYZ"[p]}`, live.polarization === p]);
    }
    for (const [id, on] of pressed) $(id).setAttribute("aria-pressed", String(on));
    for (const id of ["heatFromLive", "showRms", "showInstant", "clickAntenna", "arrowsE", "arrowsH"]) $<HTMLButtonElement>(id).disabled = !live;
    $("emControls").classList.toggle("disabled", !live);
    $("emControls").querySelectorAll<HTMLInputElement | HTMLButtonElement>("input, button").forEach((el) => (el.disabled = !live));
    $<HTMLButtonElement>("firePulse").disabled = !live || live.waveform !== "pulse";
    if (live) {
      const f = $<HTMLInputElement>("frequency");
      if (document.activeElement !== f) f.value = String(live.frequency / 1e9);
      const limited = live.budget < live.stepsPerFrame ? ` (GPU keeps up with ${live.budget})` : "";
      $("emSpeedValue").textContent = `${live.stepsPerFrame}${limited} × ${(live.solver.dt * 1e12).toFixed(1)} ps · ${Math.round(1 / (live.frequency * live.solver.dt))}/period`;
    }
    $("hotEpsValue").textContent = `${Math.round(state.hot.epsPerKelvin * 1e6)} ppm/K`;
    $("hotLossValue").textContent = `${state.hot.lossDoubling} K`;
    for (const id of ["hotOn", "hotEps", "hotLoss", "ring"]) ($(id) as HTMLInputElement).disabled = !live;
    const sliceInput = $<HTMLInputElement>("sliceIndex");
    sliceInput.max = String(axisLength(grid, state.axis) - 1);
    sliceInput.value = String(state.sliceIndex);
    renderReadouts();
  }

  const slider = (id: string, apply: (v: number) => void) => {
    const input = $<HTMLInputElement>(id);
    input.addEventListener("input", () => {
      const v = Number(input.value);
      if (Number.isFinite(v)) apply(v);
      syncControls();
    });
  };
  slider("power", (v) => (state.drive.power = Math.max(0, v)));
  slider("duty", (v) => (state.drive.duty = Math.min(1, Math.max(0.01, v / 100))));
  slider("period", (v) => (state.drive.period = Math.max(dt, v)));
  slider("speed", (v) => (state.stepsPerFrame = Math.min(24, Math.max(1, Math.round(v)))));
  slider("sliceIndex", (v) => {
    state.sliceIndex = Math.round(v);
    renderSlice();
  });
  slider("frequency", (v) => live?.setFrequency(Math.min(F_MAX, Math.max(F_MIN, v * 1e9))));
  slider("emSpeed", (v) => {
    if (live) live.stepsPerFrame = live.budget = Math.min(2000, Math.max(1, Math.round(v)));
  });
  const button = (id: string, action: () => void) =>
    $(id).addEventListener("click", () => {
      action();
      syncControls();
    });
  button("modeContinuous", () => (state.drive.mode = "continuous"));
  button("modePulsed", () => (state.drive.mode = "pulsed"));
  button("wallsInsulated", () => setWalls("insulated"));
  button("wallsCooled", () => setWalls("cooled"));
  button("heatFromMode", () => setHeatFrom("mode"));
  button("heatFromLive", () => setHeatFrom("live"));
  button("showTemperature", () => setShow("temperature"));
  button("showGlow", () => setShow("glow"));
  slider("exposure", (v) => (state.exposureStops = v));
  button("showRms", () => setShow("rms"));
  button("showInstant", () => setShow("instant"));
  button("rangeLive", () => (state.range = "live"));
  button("rangeAmbient", () => (state.range = "ambient"));
  button("clickProbe", () => (state.clickSets = "probe"));
  button("clickAntenna", () => (state.clickSets = "antenna"));
  button("arrowsNone", () => (state.arrows = "none"));
  button("arrowsE", () => (state.arrows = "e"));
  button("arrowsH", () => (state.arrows = "h"));
  button("waveContinuous", () => live?.setWaveform("continuous"));
  button("wavePulse", () => live?.setWaveform("pulse"));
  button("firePulse", () => live?.firePulse());
  for (const p of [0, 1, 2] as const) {
    button(`pol${"XYZ"[p]}`, () => {
      live?.setPolarization(p as Polarization);
      if (state.show === "instant") setShow("instant");
    });
  }
  button("emReset", () => live?.solver.reset());
  button("ring", () => live?.ring((F_MIN + F_MAX) / 2));
  $<HTMLInputElement>("hotOn").addEventListener("change", (e) => {
    state.hot.enabled = (e.target as HTMLInputElement).checked;
    if (!state.hot.enabled && live) {
      const cold = live.coldMaterials;
      live.setMaterials(cold.permittivity, cold.lossTangent);
      state.hotAtPeak = null;
    }
    syncControls();
  });
  slider("hotEps", (v) => (state.hot.epsPerKelvin = v * 1e-6));
  slider("hotLoss", (v) => (state.hot.lossDoubling = v));
  for (const axis of ["x", "y", "z"] as const) {
    button(`axis${axis.toUpperCase()}`, () => {
      state.axis = axis;
      state.sliceIndex = Math.floor(axisLength(grid, axis) / 2);
      renderSlice();
    });
  }
  button("playPause", () => {
    if (state.halted) return;
    state.playing = !state.playing;
  });
  button("reset", reset);
  button("probePeak", () => {
    state.probe = state.peakCell;
    renderSlice();
  });
  $<HTMLInputElement>("outline").addEventListener("change", (e) => {
    state.outline = (e.target as HTMLInputElement).checked;
    heatRenderer.setStyle({ extent, palette: "heating", outline: state.outline });
  });
  button("download", () => {
    const blob = new Blob([history.toCSV(ambientTemperature)], { type: "text/csv" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `microwave-heating-${Math.round(solver.stepIndex * dt)}s.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });
  window.addEventListener("keydown", (e) => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || e.metaKey || e.ctrlKey) return;
    if (e.key === " ") {
      e.preventDefault();
      if (!state.halted) state.playing = !state.playing;
    } else if (e.key === "r" || e.key === "R") {
      reset();
    } else if (e.key === "[" || e.key === "]") {
      const n = axisLength(grid, state.axis);
      state.sliceIndex = Math.min(n - 1, Math.max(0, state.sliceIndex + (e.key === "]" ? 1 : -1)));
      renderSlice();
    } else if ((e.key === "p" || e.key === "P") && live?.waveform === "pulse") {
      live.firePulse();
    } else {
      return;
    }
    syncControls();
  });

  (window as unknown as Record<string, unknown>).__ember = { device, pack, solver, live, heatRenderer, emRenderer, camera, canvas, state, history };

  target.resize();
  window.addEventListener("resize", () => {
    target.resize();
    renderSlice();
    chart.draw(history.all, ambientTemperature);
  });
  if (liveProblem) $("emStatus").textContent = liveProblem;
  syncControls();
  // start a few minutes in, so the first frame already shows the mode's heating pattern
  advance(Math.round(600 / dt));
  await readBack();

  let lastReadAt = 0;
  let lastSpectrumAt = 0;
  let lastFrameAt = performance.now();
  const frame = (now: number) => {
    controls.update((now - lastFrameAt) / 1000);
    lastFrameAt = now;
    if (state.playing && !document.hidden) {
      if (emRunning()) live!.step();
      advance(state.stepsPerFrame);
    }
    const aspect = canvas.width / canvas.height;
    if (state.show === "glow") {
      // the body's own visible light: blackbody colour and luminance of each cell's temperature
      heatRenderer.setStyle({ extent, palette: "incandescent", outline: state.outline, exposure: 2 ** state.exposureStops, gamma: 0.6, kelvinOffset: 273.15 });
      heatRenderer.render(camera, aspect, { restValue: 0, minValue: 0, maxValue: 1 });
    } else if (state.show === "temperature" || !emRenderer) {
      heatRenderer.setStyle({ extent, palette: "heating", outline: state.outline });
      heatRenderer.render(camera, aspect, { restValue: state.low, minValue: state.low, maxValue: state.high });
    } else {
      const peak = Math.max(state.peakRms, 1e-30);
      // a sinusoid's peak is sqrt(2) times its rms
      const display: DisplayRange = state.show === "rms" ? { restValue: 0, minValue: 0, maxValue: peak } : { restValue: 0, minValue: -Math.SQRT2 * peak, maxValue: Math.SQRT2 * peak };
      // no haze: every cell is active, and a field at rest should read as empty
      emRenderer.setStyle({ extent, palette: state.show === "rms" ? "heating" : "diverging", outline: state.outline, haze: 0 });
      emRenderer.render(camera, aspect, display);
    }
    if (now - lastReadAt > READ_INTERVAL_MS) {
      lastReadAt = now;
      void readBack();
    }
    if (live && emRunning() && now - lastSpectrumAt > SPECTRUM_INTERVAL_MS) {
      lastSpectrumAt = now;
      void live.spectrum(F_MIN, F_MAX).then((sp) => {
        if (sp) state.spectrum = sp;
        renderSpectrum();
      });
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

main().catch((err) => {
  console.error(err);
  try {
    showBanner((err as Error).message);
  } catch {
    // the page itself is broken; the console has it
  }
});
