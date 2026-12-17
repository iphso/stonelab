import { attachOrbitControls, configureCanvas, OrbitCamera, requestComputeDevice } from "webgpu-compute-kit";
import { loadHeatpack, requireField } from "@stonelab/physics/heat/heatpack";
import { HeatSolver, type DrivingParams } from "@stonelab/physics/heat/solver";
import { VolumeRenderer } from "@stonelab/render/heat/renderer";
import { thermalWaveAnalytical } from "@stonelab/physics/heat/reference";

const STEPS_PER_FRAME = 6;
const VERIFY_INTERVAL_MS = 600;
// stonelab's own test_thermal_wave.py accepts this same bounded discretization
// offset against the closed-form solution (see its module docstring) -- a
// correct live port should stay within it too, not just "look plausible".
const VERIFY_TOLERANCE = 1.5;

async function main(): Promise<void> {
  const statusEl = document.getElementById("status")!;
  const canvas = document.getElementById("canvas") as HTMLCanvasElement;

  let device: GPUDevice;
  try {
    ({ device } = await requestComputeDevice());
  } catch (err) {
    statusEl.innerHTML = `<span class="warn">${(err as Error).message}</span>`;
    return;
  }

  let target: ReturnType<typeof configureCanvas>;
  try {
    target = configureCanvas(device, canvas);
  } catch (err) {
    statusEl.innerHTML = `<span class="warn">${(err as Error).message}</span>`;
    return;
  }
  const { context, format } = target;

  statusEl.textContent = "loading thermal_wave.heatpack…";
  const pack = await loadHeatpack("/thermal_wave.heatpack");

  const solver = new HeatSolver(device, pack);
  const renderer = new VolumeRenderer(device, context, format, solver, {
    active: requireField(pack, "active"),
    material: requireField(pack, "material"),
  });
  const camera = new OrbitCamera();

  (window as unknown as Record<string, unknown>).__ember = { device, pack, solver, renderer, camera, canvas };

  const driving: DrivingParams = {
    amplitude: pack.manifest.driving.amplitude,
    period: pack.manifest.driving.period,
  };
  let playing = true;

  wireControls(driving);
  const controls = attachOrbitControls(canvas, camera);

  const playPauseButton = document.getElementById("playPause") as HTMLButtonElement;
  playPauseButton.addEventListener("click", () => {
    playing = !playing;
    playPauseButton.textContent = playing ? "Pause" : "Play";
  });

  const centerX = Math.floor(pack.manifest.grid.nx / 2);
  const centerY = Math.floor(pack.manifest.grid.ny / 2);
  let lastVerifyAt = 0;

  target.resize();
  window.addEventListener("resize", () => target.resize());

  let lastFrameAt = performance.now();
  function frame(now: number): void {
    controls.update((now - lastFrameAt) / 1000);
    lastFrameAt = now;
    if (playing) {
      solver.step(STEPS_PER_FRAME, driving);
    }

    const amplitude = driving.amplitude;
    renderer.render(camera, canvas.width / canvas.height, {
      restValue: pack.manifest.ambientTemperature,
      minValue: pack.manifest.ambientTemperature - amplitude,
      maxValue: pack.manifest.ambientTemperature + amplitude,
    });

    if (now - lastVerifyAt > VERIFY_INTERVAL_MS) {
      lastVerifyAt = now;
      void verify(solver, driving, pack.manifest.ambientTemperature, centerX, centerY, statusEl);
    }

    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

async function verify(
  solver: HeatSolver,
  driving: DrivingParams,
  ambientTemperature: number,
  centerX: number,
  centerY: number,
  statusEl: HTMLElement,
): Promise<void> {
  const t = solver.stepIndex * solver.dt;
  const full = await solver.readTemperature();
  let maxError = 0;
  const depthsToCheck = Math.min(20, solver.nz);
  for (let z = 0; z < depthsToCheck; z++) {
    const idx = z * solver.ny * solver.nx + centerY * solver.nx + centerX;
    const simulated = full[idx]!;
    const analytical = thermalWaveAnalytical(z, t, {
      ambientTemperature,
      amplitude: driving.amplitude,
      alpha: 1.0,
      period: driving.period,
    });
    maxError = Math.max(maxError, Math.abs(simulated - analytical));
  }
  const withinTolerance = maxError <= VERIFY_TOLERANCE;
  const cls = withinTolerance ? "ok" : "warn";
  statusEl.innerHTML =
    `step ${solver.stepIndex} · t=${t.toFixed(1)}s<br>` +
    `max error vs analytical (first ${depthsToCheck} depths): ` +
    `<span class="${cls}">${maxError.toFixed(3)}</span> (tolerance ${VERIFY_TOLERANCE})`;
}

function wireControls(driving: DrivingParams): void {
  const amplitudeInput = document.getElementById("amplitude") as HTMLInputElement;
  const amplitudeValue = document.getElementById("amplitudeValue")!;
  amplitudeInput.value = String(driving.amplitude);
  amplitudeValue.textContent = driving.amplitude.toFixed(1);
  amplitudeInput.addEventListener("input", () => {
    driving.amplitude = Number(amplitudeInput.value);
    amplitudeValue.textContent = driving.amplitude.toFixed(1);
  });

  const periodInput = document.getElementById("period") as HTMLInputElement;
  const periodValue = document.getElementById("periodValue")!;
  periodInput.value = String(driving.period);
  periodValue.textContent = driving.period.toFixed(0);
  periodInput.addEventListener("input", () => {
    driving.period = Number(periodInput.value);
    periodValue.textContent = driving.period.toFixed(0);
  });

}

main().catch((err) => {
  const statusEl = document.getElementById("status");
  if (statusEl) statusEl.innerHTML = `<span class="warn">${(err as Error).message}</span>`;
  console.error(err);
});
