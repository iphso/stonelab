// Flipbook export: the game-engine deliverable EmberGen is used for. Steps the simulation
// forward from where it is, renders the volume alone (renderer.matte: no sky, ground or fuel
// geometry) every `interval` seconds into one tile of a cols x rows atlas, and returns
// PREMULTIPLIED RGBA8: colour = the light the volume sends to the camera (flame emission and
// lit smoke), alpha = how much of what is behind it it blocks. Blend it with (one,
// one-minus-src-alpha): a clean flame adds light with ~0 alpha, smoke darkens and adds a little.
// Straight alpha can't hold a flame (it emits without absorbing).
//
// One exposure for the whole sheet (from the brightest frames), so the frames don't pump
// against each other; tone mapped 1 - exp(-x) per channel and sRGB encoded. Each tile is the
// average of a few renders with different ray-march jitter, which the app's temporal AA
// would otherwise remove.
import type { FireRenderer } from "./renderer.js";
import type { FireSolver } from "@stonelab/physics/fire/solver";
import { TextureReader } from "../cinema/readback.js";

export interface FlipbookOptions {
  cols: number;
  rows: number;
  /** Tile size in pixels. */
  tile: number;
  /** Simulated seconds between frames. */
  interval: number;
  /** The camera to render from. */
  viewProj: Float32Array | number[];
  eye: readonly number[];
  /** Exposure scale on top of the automatic one. */
  exposure?: number;
  /** Renders averaged per tile (jitter). */
  samples?: number;
  onProgress?: (frame: number, frames: number) => void;
}

export interface Flipbook {
  width: number;
  height: number;
  rgba: Uint8Array;
}

const srgb = (x: number) => (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055);

/** `beforeStep`: the host's per-step update (scripted emitters: FireDirector.update). */
export async function captureFlipbook(device: GPUDevice, renderer: FireRenderer, beforeStep: (solver: FireSolver, dt: number) => void, o: FlipbookOptions): Promise<Flipbook> {
  const sim = renderer.sim, solver = sim.solver;
  const { cols, rows, tile } = o;
  const frames = cols * rows, samples = o.samples ?? 4, dt = 1 / 60;
  const target = device.createTexture({ size: [tile, tile], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC, label: "flipbook tile" });
  const reader = new TextureReader(device, tile, tile, "rgba16float");
  const hdr = new Float32Array(frames * tile * tile * 4);
  const view = target.createView();
  renderer.matte = true;
  try {
    for (let f = 0; f < frames; f++) {
      if (f > 0) {
        for (let k = 0; k < Math.max(1, Math.round(o.interval / dt)); k++) {
          const enc = device.createCommandEncoder();
          beforeStep(solver, dt);
          sim.step(enc, dt);
          device.queue.submit([enc.finish()]);
        }
      }
      for (let sIdx = 0; sIdx < samples; sIdx++) {
        const enc = device.createCommandEncoder();
        renderer.encode(enc, view, tile, tile, o.viewProj as Float32Array, o.eye, solver.time);
        device.queue.submit([enc.finish()]);
        const px = await reader.readFloat(target);
        const base = f * tile * tile * 4;
        for (let i = 0; i < px.length; i++) hdr[base + i] = hdr[base + i]! + px[i]! / samples;
      }
      o.onProgress?.(f + 1, frames);
    }
  } finally {
    renderer.matte = false;
    target.destroy();
    reader.destroy();
  }
  // one exposure for the sheet: the 99.5th percentile of the visible pixels' brightest channel -> 0.9
  const lum: number[] = [];
  for (let i = 0; i < hdr.length; i += 4) { const m = Math.max(hdr[i]!, hdr[i + 1]!, hdr[i + 2]!); if (m > 1e-4) lum.push(m); }
  lum.sort((a, b) => a - b);
  const ref = lum.length ? lum[Math.min(lum.length - 1, Math.floor(lum.length * 0.995))]! : 1;
  const k = (2.3 / Math.max(ref, 1e-6)) * (o.exposure ?? 1);
  const width = cols * tile, height = rows * tile;
  const rgba = new Uint8Array(width * height * 4);
  for (let f = 0; f < frames; f++) {
    const ox = (f % cols) * tile, oy = Math.floor(f / cols) * tile;
    for (let y = 0; y < tile; y++) {
      for (let x = 0; x < tile; x++) {
        const i = f * tile * tile * 4 + (y * tile + x) * 4, j = ((oy + y) * width + ox + x) * 4;
        const a = Math.min(1, Math.max(0, hdr[i + 3]!));
        for (let c = 0; c < 3; c++) {
          const v = hdr[i + c]! * k;
          rgba[j + c] = Math.round(255 * srgb(Math.min(1, 1 - Math.exp(-Math.max(v, 0)))));
        }
        rgba[j + 3] = Math.round(255 * a);
      }
    }
  }
  return { width, height, rgba };
}
