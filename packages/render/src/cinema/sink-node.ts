// Video out in Node (Dawn): frames read back with TextureReader (readback.ts) and piped to
// ffmpeg (H.264, yuv420p, faststart), downscaled from the supersampled size with Lanczos; optionally
// a VP9 WebM beside it, encoded from the same raw frames in the same ffmpeg process (never from the
// MP4, which would compress twice). Node only: import from "@stonelab/render/cinema/node".
import { spawn, type ChildProcessByStdio } from "node:child_process";
import type { Writable } from "node:stream";
import { once } from "node:events";
export { TextureReader, halfToFloat } from "./readback.js";
export { logGpuMemory } from "./gpu-memory.js";

export interface FfmpegSinkOptions {
  out: string;
  /** Output size. */
  width: number;
  height: number;
  /** Size of the frames handed to `add` (the supersampled size); default the output size. */
  inputWidth?: number;
  inputHeight?: number;
  fps: number;
  /** x264 CRF: lower is better (18 is visually lossless for most material). */
  crf?: number;
  /** Also write a VP9 WebM beside the MP4. */
  webm?: boolean;
  /** VP9 CRF for the WebM (lower is better); default 24. */
  webmCrf?: number;
  /** Peak bitrate cap in Mbit/s for both files (quality-targeted below it); default none. Fire and
   *  whitewater are noisy enough that an uncapped CRF can run to 40 Mbit/s at 1080p. */
  maxMbps?: number;
}

export class FfmpegSink {
  private readonly ffmpeg: ChildProcessByStdio<Writable, null, null>;

  constructor(private readonly o: FfmpegSinkOptions) {
    const W = o.inputWidth ?? o.width;
    const H = o.inputHeight ?? o.height;
    const scale = ["-vf", `scale=${o.width}:${o.height}:flags=lanczos`];
    const cap = o.maxMbps ? ["-maxrate", `${o.maxMbps}M`, "-bufsize", `${2 * o.maxMbps}M`] : [];
    const mp4 = [...scale, "-c:v", "libx264", "-preset", "slow", "-profile:v", "high", "-crf", String(o.crf ?? 18), ...cap, "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", o.out];
    const webm = o.webm
      ? [...scale, "-c:v", "libvpx-vp9", "-b:v", o.maxMbps ? `${o.maxMbps}M` : "0", "-crf", String(o.webmCrf ?? 24), "-pix_fmt", "yuv420p", "-row-mt", "1", "-deadline", "good", "-cpu-used", "2", "-an", this.webmPath()]
      : [];
    this.ffmpeg = spawn(
      "ffmpeg",
      ["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", `${W}x${H}`, "-r", String(o.fps), "-i", "-", ...mp4, ...webm],
      { stdio: ["pipe", "inherit", "inherit"] },
    );
  }

  private webmPath(): string {
    return this.o.out.replace(/\.mp4$/, "") + ".webm";
  }

  async add(rgba: Uint8Array): Promise<void> {
    if (!this.ffmpeg.stdin.write(rgba)) await once(this.ffmpeg.stdin, "drain");
  }

  /** Closes the stream; resolves with the files written. */
  async finish(): Promise<string[]> {
    this.ffmpeg.stdin.end();
    const [code] = (await once(this.ffmpeg, "close")) as [number];
    if (code !== 0) throw new Error(`ffmpeg exited with ${code}`);
    const files = [this.o.out];
    if (this.o.webm) files.push(this.webmPath());
    return files;
  }
}
export { SimCacheReader, SimCacheWriter, RenderCacheReader, RenderCacheWriter, cacheKind, readStateDir, writeStateDir, type CacheManifest, type RenderCacheManifest } from "./cache-node.js";
