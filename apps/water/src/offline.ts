import { Mp4Sink } from "@stonelab/render/cinema";
import type { OrbitCamera } from "webgpu-compute-kit";
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import type { Look } from "@stonelab/render/liquid/looks";
import type { Scene } from "@stonelab/physics/liquid/scene";
import type { FlipSolver } from "@stonelab/physics/liquid/solver";

/**
 * Offline rendering: a simulation too big for real time, stepped one video frame at a time
 * however long each takes, drawn at the output size and encoded to MP4 in the browser by
 * @stonelab/render/cinema's Mp4Sink (WebCodecs, muxed by Mediabunny).
 */

export interface RenderSettings {
  /** Output size in pixels. */
  width: number;
  height: number;
  /** Draw at this multiple of the output size and downscale (anti-aliasing): 1 or 2. */
  supersample: number;
  fps: number;
  /** Simulated seconds to render. */
  seconds: number;
  /** Simulated seconds per video second (0.5: slow motion at half speed). */
  speed: number;
  /** Render-grid voxels per simulation cell (see LiquidRendererOptions). */
  renderFactor: number;
  /** Sky, sun, ground and water (looks.ts; default: the studio). */
  look?: Look;
}

export interface RenderProgress {
  frame: number;
  frames: number;
  simTime: number;
  steps: number;
  /** Wall-clock seconds so far. */
  elapsed: number;
}

/** Frames of the video, counting the first (t = 0). */
export function frameCount(settings: RenderSettings): number {
  return Math.max(1, Math.round((settings.seconds / settings.speed) * settings.fps));
}

/**
 * Renders `solver` (fresh, at t = 0) from `camera` into an MP4. `canvas` is drawn into
 * at the supersampled size (show it as a preview). Stops early, keeping what was rendered,
 * once `signal` aborts. Throws if no codec can encode the size. `moveCamera`, when given, is
 * awaited before each frame after the first with the video seconds since the last one.
 */
export async function renderVideo(
  device: GPUDevice,
  scene: Scene,
  solver: FlipSolver,
  camera: OrbitCamera,
  canvas: HTMLCanvasElement,
  settings: RenderSettings,
  onProgress: (p: RenderProgress) => void,
  signal: AbortSignal,
  moveCamera?: (seconds: number) => Promise<void>,
): Promise<Blob> {
  const { width, height, supersample, fps } = settings;
  const sink = await Mp4Sink.open({ width, height, fps, supersample });

  canvas.width = width * supersample;
  canvas.height = height * supersample;
  const format = navigator.gpu.getPreferredCanvasFormat();
  const context = canvas.getContext("webgpu")!;
  context.configure({ device, format, alphaMode: "opaque" });
  const renderer = new LiquidRenderer(device, format, solver, scene.glass, { renderFactor: settings.renderFactor, look: settings.look });
  await renderer.ready;

  const frames = frameCount(settings);
  const started = performance.now();
  let steps = 0;
  try {
    for (let frame = 0; frame < frames && !signal.aborted; frame++) {
      if (frame > 0) {
        steps += await solver.advanceFrameExact(settings.speed / fps);
        await moveCamera?.(1 / fps);
      }
      renderer.render(context, camera, width / height);
      await sink.add(canvas, frame); // same task as the draw (see Mp4Sink.add)
      await device.queue.onSubmittedWorkDone();
      onProgress({ frame: frame + 1, frames, simTime: solver.simTime, steps, elapsed: (performance.now() - started) / 1000 });
    }
  } finally {
    renderer.destroy();
  }
  return sink.finish();
}
