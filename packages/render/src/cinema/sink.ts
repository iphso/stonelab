// Video out in the browser: frames from a canvas, encoded through WebCodecs and muxed into MP4 by
// Mediabunny. Nothing is stored per frame; the encoded video accumulates in memory (tens of MB per
// minute at 1080p). The Node counterpart (Dawn + ffmpeg) is sink-node.ts.
import { BufferTarget, getFirstEncodableVideoCodec, Mp4OutputFormat, Output, QUALITY_VERY_HIGH, VideoSample, VideoSampleSource } from "mediabunny";

/** The video codecs tried, best supported first (all fit in MP4). */
const CODECS = ["avc", "hevc", "vp9", "av1"] as const;

export interface Mp4SinkOptions {
  /** Output size in pixels. */
  width: number;
  height: number;
  fps: number;
  /** The canvas is drawn at this multiple of the output size and downscaled when encoded. */
  supersample?: number;
}

export class Mp4Sink {
  private constructor(
    private readonly output: Output<Mp4OutputFormat, BufferTarget>,
    private readonly source: VideoSampleSource,
    readonly fps: number,
  ) {}

  /** Throws if no codec can encode the size. */
  static async open({ width, height, fps, supersample = 1 }: Mp4SinkOptions): Promise<Mp4Sink> {
    const codec = await getFirstEncodableVideoCodec([...CODECS], { width, height });
    if (!codec) throw new Error(`this browser can't encode ${width}×${height} video (tried ${CODECS.join(", ")})`);
    const output = new Output({ format: new Mp4OutputFormat({ fastStart: "in-memory" }), target: new BufferTarget() });
    const source = new VideoSampleSource({
      codec,
      bitrate: QUALITY_VERY_HIGH,
      keyFrameInterval: 2,
      ...(supersample > 1 ? { transform: { width, height, fit: "fill" } } : {}),
    });
    output.addVideoTrack(source, { frameRate: fps });
    await output.start();
    return new Mp4Sink(output, source, fps);
  }

  /** Adds frame `index` from `canvas`. Call in the same task as the draw: once the canvas presents,
   * its drawing buffer is cleared and a later snapshot reads black. */
  async add(canvas: HTMLCanvasElement | OffscreenCanvas, index: number): Promise<void> {
    const { fps } = this;
    const sample = new VideoSample(new VideoFrame(canvas, { timestamp: Math.round((index * 1e6) / fps) }), { timestamp: index / fps, duration: 1 / fps });
    try {
      await this.source.add(sample);
    } finally {
      sample.close();
    }
  }

  async finish(): Promise<Blob> {
    await this.output.finalize();
    return new Blob([this.output.target.buffer!], { type: "video/mp4" });
  }
}
