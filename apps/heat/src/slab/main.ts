import { attachOrbitControls, configureCanvas, OrbitCamera, requestComputeDevice } from "webgpu-compute-kit";
import { FdtdSolver } from "@stonelab/physics/em/solver";
import { frequencyGrid, spectrum } from "@stonelab/physics/em/spectrum";
import { nodeIndex, slabTransmission, type YeeBoundary } from "@stonelab/physics/em/yee";
import { VolumeRenderer } from "@stonelab/render/heat/renderer";
import { drawResponse, drawTrace, type Response } from "./charts.js";
import {
  DX,
  LENGTH,
  MAX_THICKNESS,
  REFLECT_K,
  SLAB_START,
  SOURCE_K,
  TRANSMIT_K,
  reflectionFromEnvelope,
  slabConductivity,
  slabMaterials,
  waveThickness,
  type Slab,
} from "./scene.js";

// A plane wave through a dielectric slab, live: FdtdSolver in a box periodic across the beam
// and absorbing at both ends, against the Airy closed form. One wide solver to watch (continuous
// or pulsed drive, its E along the axis with the standing wave in front of the slab), and four
// narrow ones that measure |T(f)| and |R(f)| with one broadband pulse.

const WIDTH = 20; // cells across the beam (periodic: it is a slice of an infinite plane wave)
const BOUNDARY: YeeBoundary = { x: "periodic", y: "periodic", z: "absorbing" };
const F_MIN = 1e9;
const F_MAX = 11e9;
const MEASURE_STEPS = 6000;
const TRACE_INTERVAL_MS = 150;

const $ = <T extends HTMLElement = HTMLElement>(id: string) => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`slab.html is missing #${id}`);
  return el as T;
};

function showBanner(message: string): void {
  const banner = $("banner");
  banner.textContent = message;
  banner.hidden = false;
}

const ghz = (f: number) => `${(f / 1e9).toFixed(2)} GHz`;

async function main(): Promise<void> {
  const canvas = $<HTMLCanvasElement>("canvas");
  let device: GPUDevice;
  try {
    ({ device } = await requestComputeDevice());
  } catch (err) {
    showBanner(`WebGPU is not available here (${(err as Error).message}). Use Chrome or Edge 113+, or Safari 26+.`);
    return;
  }
  void device.lost.then((info) => {
    if (info.reason !== "destroyed") showBanner(`The GPU device was lost (${info.message || info.reason}). Reload the page.`);
  });
  const target = configureCanvas(device, canvas);

  const state = {
    slab: { permittivity: 4, thickness: 20, lossTangent: 0, lossAt: 5e9 } as Slab,
    frequency: 5e9,
    waveform: "continuous" as "continuous" | "pulse",
    show: "instant" as "instant" | "rms",
    playing: true,
    stepsPerFrame: 60,
    budget: 60,
    inFlight: false,
    response: null as Response | null,
    measuring: 0,
    gamma: null as number | null,
  };

  // ---- the solver to watch ----
  const visual = (() => {
    const m = slabMaterials(state.slab, WIDTH);
    return new FdtdSolver(device, {
      dims: [WIDTH, WIDTH, LENGTH],
      dx: DX,
      materials: m,
      boundary: BOUNDARY,
      averagePeriods: 3,
      probeLength: 1024,
      source: { node: 0, plane: SOURCE_K, component: 0, frequency: state.frequency, waveform: "continuous", rampPeriods: 3 },
    });
  })();
  visual.setVolume({ mode: "component", component: 0 });
  const cells = WIDTH * WIDTH * LENGTH;
  const renderer = new VolumeRenderer(
    device,
    target.context,
    target.format,
    visual,
    { active: new Float32Array(cells).fill(1), material: slabMaterials(state.slab, WIDTH).material },
    { extent: [WIDTH, WIDTH, LENGTH], palette: "diverging", outline: true, haze: 0.012 },
  );
  const camera = new OrbitCamera();
  const controls = attachOrbitControls(canvas, camera);

  function applySlab(): void {
    const m = slabMaterials(state.slab, WIDTH);
    visual.setMaterials(m);
    renderer.setMaterial(m.material);
    state.response = null;
    // measure the new slab straight away
    startMeasurement();
  }

  function applySource(): void {
    visual.setSource({
      node: 0,
      plane: SOURCE_K,
      component: 0,
      frequency: state.frequency,
      waveform: state.waveform,
      rampPeriods: 3,
      pulseWidthPeriods: 1.5,
    });
    visual.setAveragePeriods(3);
  }

  // ---- measuring |T(f)| and |R(f)|: four narrow solvers, one broadband pulse ----
  let measurement: { solvers: FdtdSolver[]; done: number } | null = null;
  function startMeasurement(): void {
    measurement?.solvers.forEach((s) => s.destroy());
    const narrow = (withSlab: boolean, probeK: number) => {
      const solver = new FdtdSolver(device, {
        dims: [2, 2, LENGTH],
        dx: DX,
        materials: slabMaterials(withSlab ? state.slab : null, 2),
        boundary: BOUNDARY,
        probeLength: 8192,
        source: { node: 0, plane: SOURCE_K, component: 0, frequency: 6e9, waveform: "pulse", pulseWidthPeriods: 0.35 },
      });
      solver.setProbe(nodeIndex([2, 2, LENGTH], 0, 0, probeK), 0);
      return solver;
    };
    // free and slab at the transmission probe, free and slab at the reflection probe
    measurement = { solvers: [narrow(false, TRANSMIT_K), narrow(true, TRANSMIT_K), narrow(false, REFLECT_K), narrow(true, REFLECT_K)], done: 0 };
    state.measuring = 0;
    renderPanel();
  }

  async function finishMeasurement(): Promise<void> {
    const m = measurement!;
    measurement = null;
    const records = [];
    for (const s of m.solvers) records.push(await s.readProbe());
    m.solvers.forEach((s) => s.destroy());
    if (records.some((r) => !r)) {
      showBanner("Reading the measurement back failed; measure again.");
      return;
    }
    const [freeT, slabT, freeR, slabR] = records.map((r) => r!.samples);
    const dt = records[0]!.dt;
    const freqs = frequencyGrid(F_MIN, F_MAX, 81);
    // the whole transient is in the record (the ends absorb it): no window
    const sFreeT = spectrum(freeT!, dt, freqs, "none");
    const sSlabT = spectrum(slabT!, dt, freqs, "none");
    const sFreeR = spectrum(freeR!, dt, freqs, "none");
    // what came back from the slab: the slab run minus the free run, in time
    const reflected = slabR!.map((v, i) => v - freeR![i]!);
    const sRefl = spectrum(reflected, dt, freqs, "none");
    let top = 0;
    for (const v of sFreeT) top = Math.max(top, v);
    state.response = {
      frequencies: freqs,
      t: sSlabT.map((v, i) => v / sFreeT[i]!),
      r: sRefl.map((v, i) => v / sFreeR[i]!),
      // only where the pulse carried a fifth of its peak: a ratio of two near-nothings is noise
      valid: Uint8Array.from(sFreeT, (v) => (v > 0.2 * top ? 1 : 0)),
    };
    state.measuring = -1;
    renderPanel();
  }

  // ---- the panel ----
  const airy = (f: number) => slabTransmission(state.slab.permittivity, state.slab.thickness * DX, f, slabConductivity(state.slab));

  function renderPanel(): void {
    const s = state.slab;
    $("epsValue").textContent = s.permittivity.toFixed(1);
    $("thicknessValue").textContent = `${s.thickness.toFixed(1)} mm`;
    $("lossValue").textContent = s.lossTangent === 0 ? "lossless" : `${s.lossTangent.toFixed(3)} at ${ghz(s.lossAt)}`;
    $("frequencyValue").textContent = ghz(state.frequency);
    $("speedValue").textContent = `${state.stepsPerFrame}${state.budget < state.stepsPerFrame ? ` (GPU keeps up with ${state.budget})` : ""}`;
    for (const [id, on] of [
      ["waveContinuous", state.waveform === "continuous"],
      ["wavePulse", state.waveform === "pulse"],
      ["showInstant", state.show === "instant"],
      ["showRms", state.show === "rms"],
    ] as const) $(id).setAttribute("aria-pressed", String(on));
    $<HTMLButtonElement>("firePulse").disabled = state.waveform !== "pulse";
    $("playPause").textContent = state.playing ? "Pause" : "Play";
    const a = airy(state.frequency);
    const lines = [
      `at ${ghz(state.frequency)}: Airy |T| ${a.t.toFixed(3)}, |R| ${a.r.toFixed(3)}`,
      state.gamma !== null && state.waveform === "continuous" ? `standing wave in front of the slab: |R| ${state.gamma.toFixed(3)}` : "",
      `slab: n = ${Math.sqrt(s.permittivity).toFixed(3)}, a wavelength inside is ${(299.792458 / (state.frequency / 1e9) / Math.sqrt(s.permittivity)).toFixed(1)} mm`,
    ];
    $("readout").textContent = lines.filter(Boolean).join("\n");
    const r = state.response;
    if (state.measuring >= 0) {
      $("measureStatus").textContent = `measuring… ${Math.round((100 * state.measuring) / MEASURE_STEPS)}%`;
    } else if (r) {
      let worstT = 0;
      let worstR = 0;
      let lo = Infinity;
      let hi = 0;
      r.frequencies.forEach((f, i) => {
        if (!r.valid[i]) return;
        const ai = airy(f);
        worstT = Math.max(worstT, Math.abs(r.t[i]! - ai.t));
        worstR = Math.max(worstR, Math.abs(r.r[i]! - ai.r));
        lo = Math.min(lo, f);
        hi = Math.max(hi, f);
      });
      $("measureStatus").textContent = `one broadband pulse, ${ghz(lo)}-${ghz(hi)}: |T| within ${worstT.toFixed(3)} of Airy, |R| within ${worstR.toFixed(3)}`;
    } else {
      $("measureStatus").textContent = "slab changed: measure again";
    }
    drawResponse($<HTMLCanvasElement>("response"), airy, r, F_MIN, F_MAX, state.frequency);
  }

  const slider = (id: string, apply: (v: number) => void, event: "input" | "change" = "input") => {
    const input = $<HTMLInputElement>(id);
    input.addEventListener(event, () => {
      const v = Number(input.value);
      if (Number.isFinite(v)) apply(v);
      renderPanel();
    });
  };
  slider("eps", (v) => { state.slab.permittivity = Math.max(1, v); applySlab(); });
  slider("thickness", (v) => { state.slab.thickness = Math.min(MAX_THICKNESS, Math.max(1, v)); applySlab(); });
  slider("loss", (v) => { state.slab.lossTangent = Math.max(0, v); state.slab.lossAt = state.frequency; applySlab(); });
  slider("frequency", (v) => {
    state.frequency = Math.min(F_MAX, Math.max(F_MIN, v * 1e9));
    applySource();
  });
  slider("speed", (v) => { state.stepsPerFrame = state.budget = Math.max(1, Math.round(v)); });
  const button = (id: string, action: () => void) => $(id).addEventListener("click", () => { action(); renderPanel(); });
  button("waveContinuous", () => { state.waveform = "continuous"; applySource(); });
  button("wavePulse", () => { state.waveform = "pulse"; applySource(); });
  button("firePulse", () => visual.restartSource());
  button("showInstant", () => { state.show = "instant"; visual.setVolume({ mode: "component", component: 0 }); });
  button("showRms", () => { state.show = "rms"; visual.setVolume({ mode: "rms" }); });
  button("playPause", () => (state.playing = !state.playing));
  button("clear", () => visual.reset());
  button("measure", startMeasurement);
  const setThickness = (mm: number) => {
    state.slab.thickness = Math.min(MAX_THICKNESS, Math.max(1, mm));
    $<HTMLInputElement>("thickness").value = String(state.slab.thickness);
    applySlab();
  };
  button("halfWave", () => setThickness(waveThickness(state.slab.permittivity, state.frequency, 0.5)));
  button("quarterWave", () => setThickness(waveThickness(state.slab.permittivity, state.frequency, 0.25)));

  // ---- the frame ----
  let reading = false;
  async function readTrace(): Promise<void> {
    if (reading) return;
    reading = true;
    try {
      const instant = await visual.readComponent();
      const rms = await visual.readRms();
      if (!instant || !rms) return;
      // the beam's axis: cell (WIDTH/2, WIDTH/2, k)
      const axisOf = (v: Float32Array) => Float32Array.from({ length: LENGTH }, (_, k) => v[WIDTH / 2 + WIDTH * (WIDTH / 2 + WIDTH * k)]!);
      const e = axisOf(instant);
      const envelope = axisOf(rms);
      state.gamma = reflectionFromEnvelope(envelope, SOURCE_K + 6, SLAB_START - 3);
      peak = Math.max(1e-30, ...envelope);
      drawTrace($<HTMLCanvasElement>("trace"), e, envelope, {
        slab: [SLAB_START, SLAB_START + Math.round(state.slab.thickness)],
        source: SOURCE_K,
        probes: [REFLECT_K, TRANSMIT_K],
      });
    } finally {
      reading = false;
    }
  }

  let peak = 1;
  let lastTrace = 0;
  let lastFrame = performance.now();
  target.resize();
  window.addEventListener("resize", () => target.resize());
  renderPanel();
  startMeasurement();
  const frame = (now: number) => {
    controls.update((now - lastFrame) / 1000);
    lastFrame = now;
    if (state.playing && !document.hidden) {
      // a slow GPU lowers the EM rate, not the frame rate
      if (state.inFlight) {
        state.budget = Math.max(1, Math.floor(state.budget * 0.8));
      } else {
        state.budget = Math.min(state.stepsPerFrame, Math.ceil(state.budget * 1.1) + 1);
        visual.step(state.budget);
        if (measurement) {
          const n = Math.min(1500, MEASURE_STEPS - measurement.done);
          measurement.solvers.forEach((s) => s.step(n));
          measurement.done += n;
          state.measuring = measurement.done;
          if (measurement.done >= MEASURE_STEPS) void finishMeasurement();
        }
        state.inFlight = true;
        void device.queue.onSubmittedWorkDone().then(() => (state.inFlight = false));
      }
    }
    const range = state.show === "instant" ? { restValue: 0, minValue: -Math.SQRT2 * peak, maxValue: Math.SQRT2 * peak } : { restValue: 0, minValue: 0, maxValue: peak };
    renderer.setStyle({ extent: [WIDTH, WIDTH, LENGTH], palette: state.show === "instant" ? "diverging" : "heating", outline: true, haze: 0.012 });
    renderer.render(camera, canvas.width / canvas.height, range);
    if (now - lastTrace > TRACE_INTERVAL_MS) {
      lastTrace = now;
      void readTrace().then(renderPanel);
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  (window as unknown as Record<string, unknown>).__slab = { device, visual, state };
}

main().catch((err) => {
  console.error(err);
  try {
    showBanner((err as Error).message);
  } catch {
    // the page itself is broken; the console has it
  }
});
