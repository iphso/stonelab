// @stonelab/render/cinema: films of simulations, for every app and for three.js reels.
//
//   timeline  shots, camera spline, keyframed params and layer weights (the cinema script format)
//   overlay   title cards, captions, callouts over any renderer (Canvas 2D, design units)
//   film      renderFilm: step the simulation to each frame's time (simSpeed ramps), draw, hand off
//   sink      Mp4Sink: browser canvas -> MP4 (WebCodecs + Mediabunny)
//   readback  TextureReader: a render target -> tightly packed RGBA (stills, pixel checks, Node video)
//   cache     sim caches: a frame's fields brick-sparse, read back and written to GPU buffers
//   render-cache  render caches: only what the path tracer reads (fp16 volume and velocity, visible bricks)
//   node      FfmpegSink: Dawn texture -> ffmpeg; SimCacheWriter / SimCacheReader, RenderCacheWriter / RenderCacheReader ("@stonelab/render/cinema/node")
export * from "./core.js";
export * from "./readback.js";
export * from "./cache.js";
export * from "./render-cache.js";
export * from "./shake.js";
export { Mp4Sink, type Mp4SinkOptions } from "./sink.js";
