// @stonelab/render: rendering for @stonelab/physics -- standalone (the demos) or composited into
// a host renderer's frame.
//
//   host    HostFrame / HostCompositor: rendering inside a host renderer's frame (its colour + depth)
//   post    HDR post: bloom, AgX, auto-exposure; blackbody tables
//   fire    FireRenderer (volume march, fuel, sparks, spray), flipbooks
//   liquid  LiquidRenderer
//   heat    VolumeRenderer
//   cinema  films: timeline (the cinema shot format), renderFilm, MP4 sinks (browser; Node via cinema/node)
export * from "./post/index.js";
export { HostCompositor, type HostFrame, type FrameView } from "./host.js";
