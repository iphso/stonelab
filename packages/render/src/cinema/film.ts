// Rendering a film from a simulation: the timeline gives each frame its camera and parameters, the
// simulation is stepped exactly to that frame's time, and the frame goes to a sink. How fast the
// simulation runs against the film is itself a parameter, `simSpeed` (simulated seconds per film
// second, default 1), so a shot can ramp into slow motion at an impact and back out.
import { Timeline, type CameraValue, type TimelineSpec } from "./timeline.js";

export interface FilmFrame {
  /** Frame index, from 0. */
  index: number;
  /** Film time, seconds. */
  t: number;
  /** Simulated time reached for this frame, seconds. */
  simTime: number;
  camera: CameraValue;
  timeline: Timeline;
}

export interface FilmProgress {
  frame: number;
  frames: number;
  simTime: number;
  /** Wall-clock seconds so far. */
  elapsed: number;
}

export interface FilmOptions {
  timeline: Timeline | TimelineSpec;
  fps: number;
  /** Advance the simulation by `seconds` of simulated time (exactly: the step may be split). */
  advance: (seconds: number) => Promise<void>;
  /** Draw and hand the frame to a sink. */
  frame: (f: FilmFrame) => Promise<void>;
  /** Simulated seconds before the first frame (warm-up: let the fire take hold). */
  preroll?: number;
  onProgress?: (p: FilmProgress) => void;
  signal?: AbortSignal;
  /** Carry on a run from a saved state taken at frame `after` (its simulated time `simTime`, counted as
   * the film's own: preroll included): no preroll, and the first frame is after + 1, its step advanced
   * from the state as it would have been. */
  resume?: { after: number; simTime: number };
}

/** Frames in a film of `duration` seconds at `fps`, counting t = 0. */
export function frameCount(duration: number, fps: number): number {
  return Math.max(1, Math.round(duration * fps));
}

/** Simulated time at film time t: the integral of simSpeed, by the midpoint rule per frame. */
export function simTimeAt(timeline: Timeline, t: number, fps: number): number {
  let sim = 0;
  const n = Math.round(t * fps);
  for (let i = 1; i <= n; i++) sim += timeline.param("simSpeed", (i - 0.5) / fps, 1) / fps;
  return sim;
}

export async function renderFilm(o: FilmOptions): Promise<void> {
  const timeline = o.timeline instanceof Timeline ? o.timeline : new Timeline(o.timeline);
  const frames = frameCount(timeline.duration, o.fps);
  const started = performance.now();
  let simTime = o.resume?.simTime ?? 0;
  // Preroll in one-second chunks, reported as frame 0, so a long warm-up shows progress (and a
  // watchdog can tell a slow preroll from a hung one).
  for (let left = o.resume ? 0 : (o.preroll ?? 0); left > 1e-9 && !o.signal?.aborted; ) {
    const dt = Math.min(1, left);
    await o.advance(dt);
    simTime += dt;
    left -= dt;
    o.onProgress?.({ frame: 0, frames, simTime, elapsed: (performance.now() - started) / 1000 });
  }
  for (let index = o.resume ? o.resume.after + 1 : 0; index < frames && !o.signal?.aborted; index++) {
    const t = index / o.fps;
    if (index > 0) {
      const dt = timeline.param("simSpeed", t - 0.5 / o.fps, 1) / o.fps;
      if (dt > 0) await o.advance(dt);
      simTime += dt;
    }
    await o.frame({ index, t, simTime, camera: timeline.camera(t), timeline });
    o.onProgress?.({ frame: index + 1, frames, simTime, elapsed: (performance.now() - started) / 1000 });
  }
}
