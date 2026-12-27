// Renders a water film to MP4 in Node (Dawn): a scene, a shot list in @stonelab/render/cinema's
// timeline format (the fire app's films/ use the same one), stepped exactly to every frame's time
// and drawn at a size no GPU holds live.
//
//   npm run film -- films/dambreak.json [--out=dambreak.mp4] [--size=1920x1080] [--supersample=2]
//                   [--fps=30] [--detail=<x scene res>] [--crf=18] [--webm] [--webm-crf=24] [--max-mbps=N] [--gpu=auto] [--frames=N]
//                   [--render-factor=2]
//
// Film file: { scene, detail?, narrowBand?, preroll?, look?, spray?, view?, timeline: { fade?, defaults?, shots } }.
//   detail   multiple of the scene's own grid resolution (the app's Detail menu; default 1.5)
//   narrowBand  the narrow band's width in cells (0: full FLIP, a particle in every liquid cell;
//            default: the solver's, 3 on grids of 1M cells or more). --narrow-band=N overrides it.
//   look     a looks.ts key (studio, sunset, ...; default: the scene's own)
//   spray    { mode?: "neural" | "sprites", droplets?, size?, sunBoost? }
// Camera targets are world metres (the tank runs from 0 to its size on each axis). A film without
// camera keys films from the scene's home view; `view` adjusts it: { orbit: degrees per film
// second, zoom: distance multiple, lift: metres added to the target's height }. Timeline params read here, each keyframable per shot:
//   simSpeed  simulated seconds per film second (default 1; 0.25 is quarter-speed slow motion)
//
// Sim caches (@stonelab/render/cinema cache.ts): --cache=<dir> also writes every frame's fields
// there; --from-cache=<dir> renders from such a cache without simulating, so the look, spray,
// camera and size can change and the shot re-render in seconds. --sim-only (with --cache) simulates
// and writes the cache without drawing or encoding anything: no renderer is built, so the GPU holds
// the solver alone (film-scale sims for the path tracer, P-4/V-3). A cache replays only for the scene
// and detail it was made with, and frame times that match (a changed simSpeed needs a new cache).
// --lean leaves the particles' velocities out of the cache (see below).
// --save-state=<dir> writes the solver's whole state there at the end of a sim (FlipSolver.saveState: GPU
// buffers, bodies, the frame it was taken after); --resume-state=<dir> carries a run on from one (no preroll:
// the next frame on), appending to its --cache. A lean cache can't be carried on without one (it has no
// particle velocities): save the state on any film-scale run a longer cut might want. A resumed run is the
// same simulation, not a re-run: no new preroll, no drift from the GPU's run-to-run differences before it.
//
// Path tracing (pathtrace/liquid.ts): --render=pathtrace (or the film's "render": "pathtrace") with
// --spp=N (or pathtrace.samples) renders each frame with the path tracer, tone mapped by HdrPost.
// --denoise runs the trained denoiser (pathtrace/denoise.ts; trained on fire) on its features.
// --stills=20,50 or 0-30 renders just those frames, as PNGs next to --out. The film's "pathtrace"
// object sets LiquidPathTraceSettings; "post" sets exposure, bloom, vignette, grain, contrast, saturation,
// shadowTint (a split tone on the darks) and foreground (a graduated darkening of the frame's lower part).
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { fieldInfo, homeOrbit, impactsFromMotion, orbitOf, readFields, renderFilm, shakeAt, shakeCamera, Timeline, writeFields, type BodyMotion, type HomeView, type ShakeKey, type TimelineSpec } from "@stonelab/render/cinema";
import { FfmpegSink, readStateDir, SimCacheReader, SimCacheWriter, TextureReader, writeStateDir } from "@stonelab/render/cinema/node";
import type { SavedSolverState } from "@stonelab/physics/liquid/solver";
import type { Field } from "@stonelab/physics/stack/sim";
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import { isLookKey, LOOKS, type Look, type LookKey } from "@stonelab/render/liquid/looks";
import { createSimulation, defaultCamera, domainOf } from "@stonelab/physics/liquid/setup";
import { SCENES, type SceneKey } from "@stonelab/physics/liquid/scene";
import { nodeDevice, parseArgs, png } from "./common.js";
import { HdrPost } from "@stonelab/render/post/post";
import { LiquidPathTracer, type LiquidPathTraceSettings } from "@stonelab/render/pathtrace/liquid";
import { FEATURE_CHANNELS } from "@stonelab/render/pathtrace/fire";
import { containerPlacements, DebrisSet, dressingPlacements, ShipSet, type ContainerProp, type Placed, type PointLamp, type ShipLook } from "@stonelab/render/pathtrace/mesh";
import type { TreeProto } from "@stonelab/render/geometry";
import { shipMeshes } from "@stonelab/render/geometry/ship";
import { SIM_PARAMS } from "@stonelab/physics/liquid/params";
import { BODY_VEC4 } from "@stonelab/physics/liquid/bodies";
import { HARBOUR_BOAT } from "@stonelab/physics/liquid/scene";
import { Vessel } from "@stonelab/physics/rigid/vessel";
import { FireDenoiser, type DenoiseFrame, type DenoiseWeights } from "@stonelab/render/pathtrace/denoise";
import { DENOISE_WEIGHTS } from "@stonelab/render/pathtrace/denoise-weights";
import { readBuffers } from "webgpu-compute-kit";

interface FilmFile {
  /** Camera shake (@stonelab/render/cinema shake.ts): keys by hand, or { auto } to key one at each impact of
   * the scene's first body, found in its motion (a cache's bodies.json; see --cache). */
  shake?: ShakeKey[] | { auto: true; threshold?: number; gain?: number; lever?: number; maxAmp?: number };
  scene: string;
  detail?: number;
  narrowBand?: number;
  /** The scene builder's options: a variant of the scene (physics scene.ts, e.g. TsunamiOptions). */
  sceneOptions?: object;
  /** Simulated seconds before the first frame. */
  preroll?: number;
  look?: string;
  /** Fields over the look (looks.ts Look): a sun, sky or haze to try. */
  lookTweak?: Partial<Look>;
  view?: HomeView;
  spray?: { mode?: "neural" | "sprites"; droplets?: number; size?: number; sunBoost?: number };
  /** The surface's splats (anisotropy.ts AnisotropyOptions): neighbour radius (cells) and centre smoothing. */
  surface?: { neighborRadius?: number; smoothing?: number; sprayBelow?: [number, number] };
  timeline: TimelineSpec;
  /** "pathtrace": render frames with the path tracer (pathtrace/liquid.ts) instead of the raymarch. */
  render?: "march" | "pathtrace";
  /** Path tracer settings and samples per pixel; `containers`: shipping containers in the set
   * (pathtrace/mesh.ts ContainerProp, world metres: the tank runs from 0 to its size). */
  pathtrace?: Partial<LiquidPathTraceSettings> & { samples?: number; containers?: ContainerProp[]; /** false: leave the scene's set dressing out */ dressing?: boolean };
  /** Paints and weathering of the scene's ships (its bodies with a vessel: path traced, posed every frame). */
  ship?: ShipLook;
  /** HdrPost on path-traced frames (default exposure: the look's; bloom 0.02; vignette 0.15). */
  post?: { exposure?: number; bloom?: number; vignette?: number; grain?: number; contrast?: number; saturation?: number; shadowTint?: [number, number, number]; foreground?: number };
}

const args = parseArgs();
const path = process.argv.slice(2).find((a) => !a.startsWith("--"));
if (!path) throw new Error("usage: npm run film -- <film.json> [--out=...] [--size=WxH]");
const film = JSON.parse(readFileSync(path, "utf8")) as FilmFile;
if (!(film.scene in SCENES)) throw new Error(`unknown scene ${film.scene} (one of ${Object.keys(SCENES).join(", ")})`);
const sceneKey = film.scene as SceneKey;
const num = (key: string, fallback: number) => (typeof args[key] === "string" ? Number(args[key]) : fallback);
const [width, height] = (typeof args.size === "string" ? args.size : "1920x1080").split("x").map(Number) as [number, number];
const supersample = num("supersample", 2);
const fps = num("fps", 30);
const detail = num("detail", film.detail ?? 1.5);
const out = typeof args.out === "string" ? args.out : basename(path).replace(/\.json$/, "") + ".mp4";
const [W, H] = [width * supersample, height * supersample];
const aspect = width / height;

const timeline = new Timeline(film.timeline);
const device = await nodeDevice();
const res = Math.round(SCENES[sceneKey].build().cellsPerMeter * detail);
const simOnly = !!args["sim-only"];
if (simOnly && typeof args.cache !== "string") throw new Error("--sim-only writes a sim cache: give --cache=<dir>");
const narrowBand = typeof args["narrow-band"] === "string" ? Number(args["narrow-band"]) : film.narrowBand;
// Offline solver (no spare particle room for drops: SolverSettings.offline) for sim-only runs, or
// --offline; a replay builds it as its cache was made (the buffers' sizes must match).
const cacheIn = typeof args["from-cache"] === "string" ? new SimCacheReader(args["from-cache"]) : null;
const offline = cacheIn ? (cacheIn.manifest.meta as { offline?: boolean }).offline === true : simOnly || !!args.offline;
// (a full-FLIP replay starts from blank particles of the cached count: CPU seeding takes minutes at
// 40 M particles, and the cache overwrites it)
const cachedSlots = cacheIn && narrowBand === 0 && offline ? cacheIn.manifest.fields.positions?.count : undefined;
const blank = cachedSlots ? { positions: new Float32Array(cachedSlots * 4), velocities: new Float32Array(cachedSlots * 4) } : undefined;
// A replay never steps the solver: the buffers only its step uses (the P2G accumulators, the pressure
// solve, the face fractions, the narrow band's bookkeeping) are freed once it is built, before the
// renderer takes its share -- about 8 GB of a detail-2 storm sea, which then path traces on a shared card.
const REPLAY_UNUSED = new Set([
  "accum", "valid", "facePhi", "faceBeta", "apertures", "volume correction shift",
  "pressure", "pressure rhs", "pressure/r", "pressure/z", "pressure/d", "pressure/q", "pressure/invDiag0", "pressure/xa0", "pressure/r0", "pressure/d1",
  "nb virtual mass", "nb virtual mass next", "nb near 0", "nb near 1",
]);
const unused: GPUBuffer[] = [];
const createBuffer = device.createBuffer.bind(device);
if (cacheIn && !simOnly) device.createBuffer = (d: GPUBufferDescriptor) => {
  const b = createBuffer(d);
  if (REPLAY_UNUSED.has(d.label ?? "")) unused.push(b);
  return b;
};
const { solver, scene } = createSimulation(device, sceneKey, { res, narrowBand, offline, sceneOptions: film.sceneOptions }, blank);
await solver.syncParticleCount();
device.createBuffer = createBuffer;
await device.queue.onSubmittedWorkDone();
for (const b of unused) b.destroy();
// (Dawn frees a destroyed buffer's memory on a later tick of the queue)
device.queue.submit([device.createCommandEncoder().finish()]);
await device.queue.onSubmittedWorkDone();
const lookKey: LookKey = isLookKey(film.look ?? "") ? (film.look as LookKey) : isLookKey(scene.look) ? scene.look : "studio";
// --render-factor=N: the render grid's cells per sim cell (default 2): 1 takes an eighth of its memory, for a
// big sim on a shared GPU, at a softer surface.
const renderFactor = typeof args["render-factor"] === "string" ? Number(args["render-factor"]) : undefined;
// (the film's lookTweak over the look: its sun, sky, haze and the rest, for trying a light before it goes in looks.ts)
const look: Look = { ...LOOKS[lookKey], ...(film.lookTweak ?? {}) } as Look;
const renderer = simOnly ? null : new LiquidRenderer(device, "rgba8unorm", solver, scene.glass, { look, renderFactor, anisotropy: film.surface });
if (renderer) {
  renderer.sprayMode = film.spray?.mode ?? "neural";
  if (renderer.spraySettings) {
    renderer.spraySettings.droplets = film.spray?.droplets ?? 0.5;
    renderer.spraySettings.size = film.spray?.size ?? 0.5;
    renderer.spraySettings.sunBoost = film.spray?.sunBoost ?? 1;
  }
  await renderer.ready;
}
const camera = defaultCamera(domainOf(solver), scene.view, scene.sea?.roam === true);
const home = { target: [...camera.target] as [number, number, number], yaw: camera.yaw, pitch: camera.pitch, distance: camera.distance };
const target = simOnly ? null : device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
const reader = simOnly ? null : new TextureReader(device, W, H);
const stills = typeof args.stills === "string"
  ? new Set(args.stills.split(",").flatMap((r) => { const [a, b] = r.split("-").map(Number); return b === undefined ? [a!] : Array.from({ length: b - a! + 1 }, (_, i) => a! + i); }))
  : null;
const pathTraced = !simOnly && (typeof args.render === "string" ? args.render : film.render) === "pathtrace";
const tracer = pathTraced && renderer ? new LiquidPathTracer(device, renderer) : null;
const placedStill: Placed[] = [];
const ships: { index: number; set: ShipSet }[] = [];
let debrisSet: DebrisSet | null = null;
let bodyBlock: Float32Array | null = null;
if (tracer && renderer) {
  const errs = await LiquidPathTracer.checkShader(device, renderer);
  if (errs.length) throw new Error(errs.join("\n"));
  const { samples: _s, containers, dressing, ...settings } = film.pathtrace ?? {};
  Object.assign(tracer.settings, settings);
  // the scene's own set dressing (real-size meshes over its solids), unless the film turns it off, and any
  // containers the film adds. --tree-protos=<file>: grown trees for its trees (launch tools/loom-oaks.ts writes one)
  const treeProtos = typeof args["tree-protos"] === "string" ? (JSON.parse(readFileSync(args["tree-protos"], "utf8")) as { protos: TreeProto[] }).protos : undefined;
  const cache = new Map();
  if (scene.dressing && dressing !== false) placedStill.push(...dressingPlacements(scene.dressing, cache, (m) => console.log(m), treeProtos));
  if (containers?.length) placedStill.push(...containerPlacements(containers, cache, (m) => console.log(m)));
  if (placedStill.length) tracer.setMeshes(placedStill);
  scene.bodies?.forEach((b, i) => {
    if (!b.vessel) return;
    const t0 = performance.now();
    const set = new ShipSet(shipMeshes(b.vessel), film.ship);
    console.log(`ship ${b.name}: ${set.parts.reduce((n, p) => n + p.built.mesh.indices.length / 3, 0)} triangles, ${(performance.now() - t0).toFixed(0)} ms`);
    ships.push({ index: i, set });
  });
  // the debris the flood carries, at its bodies' poses every frame (a boat: HARBOUR_BOAT's hull, repainted per boat)
  const debris = dressing !== false ? scene.dressing?.debris : undefined;
  if (debris?.length) {
    const boat = debris.some((d) => d.kind === "boat") ? new ShipSet(shipMeshes(new Vessel(HARBOUR_BOAT))) : null;
    debrisSet = new DebrisSet(debris, scene.dressing!.scale, boat, [0, HARBOUR_BOAT.depth / 2, 0], (m) => console.log(m));
  }
}
const posed = ships.length > 0 || debrisSet !== null;
/** Every frame, the ships at their poses (the bodies' block after the step uniforms: bodies.ts pack). */
function placeShips(block: Float32Array): void {
  if (!tracer || !posed) return;
  const placed: Placed[] = [];
  // (a cache from before the scene had bodies has no block for them: the debris stands where it starts)
  const has = (i: number) => block.length >= (i + 1) * BODY_VEC4 * 4;
  if (debrisSet) placed.push(...debrisSet.place((i) => has(i)
    ? { p: block.subarray(i * BODY_VEC4 * 4, i * BODY_VEC4 * 4 + 3), q: block.subarray(i * BODY_VEC4 * 4 + 4, i * BODY_VEC4 * 4 + 8) }
    : { p: scene.bodies![i]!.position, q: scene.bodies![i]!.rotation ?? [0, 0, 0, 1] }));
  const lamps: PointLamp[] = [];
  for (const { index, set } of ships) {
    const o = index * BODY_VEC4 * 4;
    placed.push(...set.place(block.subarray(o, o + 3), block.subarray(o + 4, o + 8), block.subarray(o + 8, o + 11), block.subarray(o + 12, o + 15)));
    lamps.push(...set.lampsAt(block.subarray(o, o + 3), block.subarray(o + 4, o + 8)));
  }
  tracer.lamps = lamps;
  tracer.setMeshes([...placed, ...placedStill]);
}
const samples = num("spp", film.pathtrace?.samples ?? 64);
const post = tracer ? new HdrPost(device, "rgba8unorm") : null;
post?.resize(W, H);
// --denoise: the trained denoiser on path-traced frames, from their features and both neighbours'
// (each frame is finished once the next is traced; consecutive frames only). --denoise=<weights.ts> tries others.
const denoiseWeights = typeof args.denoise === "string" ? ((await import(args.denoise)) as { DENOISE_WEIGHTS: DenoiseWeights }).DENOISE_WEIGHTS : DENOISE_WEIGHTS;
// --denoise-tile=N: denoise in tiles of N px (with a halo), so a 4K frame's network fits on a shared card
const denoiseTile = typeof args["denoise-tile"] === "string" ? Number(args["denoise-tile"]) : undefined;
const denoiser = tracer && args.denoise ? new FireDenoiser(device, denoiseWeights, W, H, undefined, denoiseTile) : null;
if (denoiser) tracer!.features = true;
const ring = denoiser ? [0, 1, 2].map(() => device.createBuffer({ size: W * H * FEATURE_CHANNELS.length * 4, usage: GPUBufferUsage.STORAGE, label: "denoise frame" })) : [];
const sink = stills || simOnly ? null : new FfmpegSink({ out, width, height, inputWidth: W, inputHeight: H, fps, crf: num("crf", 18), webm: !!args.webm, webmCrf: num("webm-crf", 24), maxMbps: args["max-mbps"] ? num("max-mbps", 0) : undefined });
console.log(
  `${SCENES[sceneKey].label} at ${res} cells/m: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, ${solver.numParticles.toLocaleString()} particles (${solver.nb ? `narrow band ${solver.nb.band}` : "full FLIP"}), ` +
    (simOnly ? `${timeline.duration.toFixed(1)} s film at ${fps} fps, simulated to ${args.cache} only` : `look ${lookKey}; ${timeline.duration.toFixed(1)} s film at ${fps} fps, ${width}x${height} (drawn at ${W}x${H}) -> ${out}`),
);

// Everything LiquidRenderer reads from the solver (renderer.ts, anisotropy.ts, the spray draws); the
// particle tiles and the sea's departure it rebuilds itself. writeFields throws on a field missing.
const g = solver.grid;
const cacheFields: Record<string, Field> = {
  positions: { buffer: solver.positions, layout: "particles", stride: 4, channels: ["position m", ""], count: solver.capacity },
  // (not drawn: for motion blur and surfacing offline)
  velocities: { buffer: solver.velocities, layout: "particles", stride: 4, channels: ["velocity m/s", ""], count: solver.capacity },
  // (the new face velocities only, half the buffer: all a render reads -- the flow, the splats' stretch. Caches
  // made before this hold both halves, and replay so.)
  velocity: { buffer: solver.gridVel, layout: "faces", stride: 1, channels: cacheIn && cacheIn.manifest.fields.velocity?.count === undefined ? ["m/s (new | pre-force)"] : ["m/s (new)"], ...(cacheIn && cacheIn.manifest.fields.velocity?.count === undefined ? {} : { count: g.numFaces }) },
  params: { buffer: solver.paramsBuffer, layout: "faces", stride: 1, channels: ["step uniforms (raw)"] },
  // the narrow band compacts particles on the GPU: the live count and the indirect dispatches the
  // splat sizes itself by (nb.args) are GPU-side, so they come along
  ...(solver.nb ? {
    virtualCells: { buffer: solver.nb.virtualCells, layout: "cell", stride: 1, channels: ["narrow band interior (u32)"], count: g.numCells } as Field,
    nbArgs: { buffer: solver.nb.args, layout: "faces", stride: 1, channels: ["indirect dispatch args (u32, raw)"] } as Field,
    nbCounts: { buffer: solver.nb.counts, layout: "faces", stride: 1, channels: ["narrow band counts (u32, raw)"] } as Field,
  } : {}),
  ...(solver.whitewater ? {
    whitewater: { buffer: solver.whitewater.positions, layout: "particles", stride: 4, channels: ["position m", "life s"], count: solver.whitewater.capacity } as Field,
    whitewaterVelocity: { buffer: solver.whitewater.velocities, layout: "particles", stride: 4, channels: ["velocity m/s", "kind"], count: solver.whitewater.capacity } as Field,
    sprayList: { buffer: solver.whitewater.sprayList, layout: "particles", stride: 1, channels: ["ring slot (u32)"], count: solver.whitewater.capacity } as Field,
    sprayDraw: { buffer: solver.whitewater.sprayDraw, layout: "particles", stride: 4, channels: ["indirect draw args (u32)"], count: 1 } as Field,
  } : {}),
};
// --lean (with --cache): leave the particles' velocities out (the renderer never reads them when
// there is white water: ~45% of a full-FLIP frame). A replay restores the fields its cache holds.
if (args.lean) {
  if (!solver.whitewater) throw new Error("--lean: this scene has no white water, so its spray draws from the particles' velocities");
  delete cacheFields.velocities;
}
if (cacheIn && !("velocities" in cacheIn.manifest.fields)) delete cacheFields.velocities;
// (narrowBand only when set: caches made before it existed keep replaying)
const cacheMeta = { app: "water", scene: sceneKey, res, preroll: film.preroll ?? 0, ...(narrowBand !== undefined ? { narrowBand } : {}), ...(offline ? { offline } : {}), ...(film.sceneOptions ? { sceneOptions: film.sceneOptions } : {}) };
// bodies.json beside a sim cache: the first body's motion per frame (film time, velocity, spin), for the
// camera shake's impacts (FilmFile.shake). Kept through a resumed run (the frames before it stay).
const motion = new Map<number, BodyMotion>();
const motionFile = (dir: string) => join(dir, "bodies.json");
const writeMotion = (dir: string) =>
  writeFileSync(motionFile(dir), JSON.stringify([...motion.entries()].sort((a, b) => a[0] - b[0]).map(([index, m]) => ({ index, ...m }))));
if (typeof args.cache === "string" && args["resume-state"] && existsSync(motionFile(args.cache)))
  for (const m of JSON.parse(readFileSync(motionFile(args.cache), "utf8")) as (BodyMotion & { index: number })[]) motion.set(m.index, m);
// The shake's keys: by hand, or at the impacts in a cache's bodies.json (made from the frames' step uniforms
// when the cache has none: a cache from before it was written; slow, a frame at a time, once)
let shakeKeys: ShakeKey[] = [];
if (Array.isArray(film.shake)) shakeKeys = film.shake;
else if (film.shake?.auto) {
  if (!cacheIn) throw new Error("shake: { auto } reads a cache's body motion: render --from-cache");
  const file = motionFile(cacheIn.dir);
  let frames: (BodyMotion & { index: number })[];
  if (existsSync(file)) frames = JSON.parse(readFileSync(file, "utf8"));
  else {
    console.log(`shake: ${file} missing, reading the body's motion from the cache's frames`);
    frames = [];
    for (const f of cacheIn.manifest.frames) {
      const fr = await cacheIn.frame(f.index, undefined);
      const b = fr.data.params!.subarray(SIM_PARAMS.byteSize / 4);
      frames.push({ index: f.index, t: fr.t, v: [b[8]!, b[9]!, b[10]!], w: [b[12]!, b[13]!, b[14]!] });
    }
    writeFileSync(file, JSON.stringify(frames));
  }
  const { auto: _, ...opts } = film.shake;
  shakeKeys = impactsFromMotion(frames, opts);
  console.log(`shake: ${shakeKeys.length} impacts: ${shakeKeys.map((k) => `${k.at.toFixed(2)} s (${k.amp.toFixed(2)})`).join(", ") || "none"}`);
}
// --resume-state: the saved run's state, into the solver before the first step (see the file comment)
interface StateHeader { film: string; after: number; filmSim: number; solver: Omit<SavedSolverState, "buffers"> }
const resumeDir = typeof args["resume-state"] === "string" ? args["resume-state"] : null;
let resume: { after: number; simTime: number } | undefined;
if (resumeDir) {
  if (cacheIn) throw new Error("--resume-state simulates: not with --from-cache");
  const { header, buffers } = await readStateDir(resumeDir);
  const h = header as StateHeader;
  solver.loadState({ ...h.solver, buffers });
  resume = { after: h.after, simTime: h.filmSim };
  console.log(`resumed from ${resumeDir}: after frame ${h.after} (sim ${h.solver.cpu.simTime.toFixed(2)} s, ${h.solver.cpu.numParticles} particles)`);
}
const cacheOut = typeof args.cache === "string" ? new SimCacheWriter(args.cache, { origin: [0, 0, 0], dx: g.dx, dims: [g.nx, g.ny, g.nz] }, fieldInfo(cacheFields), cacheMeta, { append: !!resumeDir }) : null;
if (cacheIn && JSON.stringify(cacheIn.manifest.meta) !== JSON.stringify(cacheMeta))
  throw new Error(`${cacheIn.dir} was made for ${JSON.stringify(cacheIn.manifest.meta)}, this film needs ${JSON.stringify(cacheMeta)}`);
interface CachedState { simTime: number; numParticles: number; seaOrigin: [number, number]; whitewaterActive: boolean }

const keyed = timeline.shots.some((s) => s.camera?.length);

// A finished frame (in target) out: the film's next frame, or a still.
async function out1(index: number): Promise<void> {
  const pixels = await reader!.read(target!);
  if (stills) {
    const file = out.replace(/\.mp4$/, "") + `-f${index}.png`;
    writeFileSync(file, png(pixels, W, H));
    console.log(`wrote ${file}`);
  } else await sink!.add(pixels);
}
// HdrPost on post.hdrView (a path-traced or denoised frame), then out.
async function finish(index: number): Promise<void> {
  const enc = device.createCommandEncoder();
  post!.encode(enc, target!.createView(), {
    exposure: film.post?.exposure ?? look.exposure,
    autoExposure: false,
    bloom: film.post?.bloom ?? 0.02,
    bloomRadius: 1,
    temporal: 0,
    vignette: film.post?.vignette ?? 0.15,
    grain: film.post?.grain ?? 0,
    contrast: film.post?.contrast ?? 1,
    saturation: film.post?.saturation ?? 1,
    shadowTint: film.post?.shadowTint,
    foreground: film.post?.foreground,
  });
  device.queue.submit([enc.finish()]);
  await out1(index);
}
type Traced = DenoiseFrame & { index: number };
let pending: Traced | null = null;
let older: Traced | null = null;
let traced = 0;
async function finishDenoised(f: Traced, prev: Traced | null, next: Traced | null): Promise<void> {
  const enc = device.createCommandEncoder();
  denoiser!.encode(enc, post!.hdrView, f, prev && prev.index === f.index - 1 ? prev : null, next && next.index === f.index + 1 ? next : null, samples);
  device.queue.submit([enc.finish()]);
  await finish(f.index);
}
let steps = 0;
let cacheBytes = 0;
// the last frame drawn (or cached) and its film sim time, for --save-state
let last: { index: number; filmSim: number } | null = null;
const maxFrames = num("frames", Infinity);
const stop = new AbortController();
// The watchdog: a sim that logs no progress (a preroll second or a frame) for --watchdog minutes (default 20)
// is stopped with an error, not left on a GPU. A runaway particle shrinks the CFL step until a frame never
// finishes (Scene.speedLimit is the backstop); this is the guard on top of it.
let lastProgress = Date.now();
let prerollSteps = 0;
const watchdogMinutes = num("watchdog", 20);
const watchdog = setInterval(() => {
  if (Date.now() - lastProgress < watchdogMinutes * 60e3) return;
  console.error(`watchdog: no progress for ${watchdogMinutes} min (sim time ${solver.simTime.toFixed(2)} s, ${steps} steps, max speed ${solver.maxSpeed.toFixed(1)} m/s): stopping`);
  process.exit(3);
}, 30e3);
watchdog.unref();
// --speed-census: every preroll second, the particles' speeds read back: the fastest, and how many are over
// 20, 30 and 100 m/s (a runaway hunt; it reads every particle, so it is slow)
async function speedCensus() {
  const [v, q] = await readBuffers(device, [{ buffer: solver.velocities, byteLength: solver.capacity * 16 }, { buffer: solver.positions, byteLength: solver.capacity * 16 }]);
  const cap = scene.speedLimit ?? Infinity;
  let max = 0, live = 0, over20 = 0, over30 = 0, atCap = 0, nearBody = 0;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const body = scene.bodies?.[0]?.position;
  for (let i = 0; i < solver.capacity; i++) {
    const s = Math.hypot(v![4 * i]!, v![4 * i + 1]!, v![4 * i + 2]!);
    if (s > 0) live++;
    if (s > max) max = s;
    if (s > 20) over20++;
    if (s >= cap * 0.999) atCap++;
    if (s > 30) {
      over30++;
      for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a]!, q![4 * i + a]!); hi[a] = Math.max(hi[a]!, q![4 * i + a]!); }
    }
    if (s > 20 && body && Math.hypot(q![4 * i]! - body[0]!, q![4 * i + 2]! - body[2]!) < 30) nearBody++;
  }
  const box = over30 ? ` (over 30 in x ${lo[0]!.toFixed(0)}..${hi[0]!.toFixed(0)}, y ${lo[1]!.toFixed(0)}..${hi[1]!.toFixed(0)}, z ${lo[2]!.toFixed(0)}..${hi[2]!.toFixed(0)})` : "";
  console.log(`  speeds at ${solver.simTime.toFixed(1)} s: max ${max.toFixed(1)} m/s; over 20: ${over20} (${nearBody} within 30 m of the ship), over 30: ${over30}${box}${cap < Infinity ? `, at the cap: ${atCap} (${((100 * atCap) / Math.max(live, 1)).toExponential(1)}%)` : ""} of ${live} moving`);
}
await renderFilm({
  timeline,
  fps,
  preroll: film.preroll ?? 0,
  resume,
  signal: stop.signal,
  advance: async (seconds) => {
    if (!cacheIn) steps += await solver.advanceFrameExact(seconds);
  },
  frame: async ({ index, t, simTime: filmSim, camera: c }) => {
    last = { index, filmSim };
    // (a replay of stills reads only the frames it draws: a film-scale frame takes seconds to decode; but every
    // frame before them with a wet history, which marks where the water has been, frame by frame)
    const wetOn = !!tracer && tracer.settings.wetHistory > 0;
    if (cacheIn && stills && !stills.has(index) && !wetOn) {
      if (index >= Math.max(...stills)) stop.abort();
      return;
    }
    if (cacheIn) {
      const cached = await cacheIn.frame(index, stills && !wetOn ? [...stills].filter((s) => s > index).sort((a, b) => a - b)[0] : index + 1);
      if (Math.abs(cached.simTime - filmSim) > 1e-6) throw new Error(`cached frame ${index} is at sim ${cached.simTime} s, this film needs ${filmSim} s: re-simulate (--cache)`);
      // (a cache from before the scene had bodies: its step uniforms end before their block, which starts at rest)
      const cp = cached.data.params;
      if (cp && solver.bodies && cp.byteLength === SIM_PARAMS.byteSize) {
        const full = new Uint8Array(solver.paramsBuffer.size);
        full.set(new Uint8Array(cp.buffer, cp.byteOffset, cp.byteLength));
        const pack = solver.bodies.pack();
        full.set(new Uint8Array(pack.buffer, pack.byteOffset, pack.byteLength), SIM_PARAMS.byteSize);
        cached.data.params = new Float32Array(full.buffer) as typeof cp;
      }
      writeFields(device, cacheFields, cached.data);
      if (posed) bodyBlock = cached.data.params!.slice(SIM_PARAMS.byteSize / 4);
      const st = cached.state as CachedState;
      Object.assign(solver, { simTime: st.simTime, numParticles: st.numParticles, seaOrigin: st.seaOrigin, whitewaterActive: st.whitewaterActive });
    } else if (cacheOut) {
      const state: CachedState = { simTime: solver.simTime, numParticles: solver.numParticles, seaOrigin: [...solver.seaOrigin], whitewaterActive: solver.whitewaterActive };
      const data = await readFields(device, cacheFields);
      cacheBytes += Object.values(data).reduce((n, a) => n + a.byteLength, 0);
      // (handed to the writer threads: the sim goes on while they encode and write it)
      await cacheOut.add({ index, t, simTime: filmSim, state, data });
      if (solver.bodies) {
        const pk = solver.bodies.pack();
        motion.set(index, { t, v: [pk[8]!, pk[9]!, pk[10]!], w: [pk[12]!, pk[13]!, pk[14]!] });
        writeMotion(args.cache as string);
      }
    }
    if (!renderer || !reader || !target) {
      if (index + 1 >= maxFrames) stop.abort();
      return;
    }
    if (wetOn) tracer!.accumulateWet();
    if (stills && !stills.has(index)) {
      if (index >= Math.max(...stills)) stop.abort();
      return;
    }
    Object.assign(camera, keyed ? orbitOf(shakeKeys.length ? shakeCamera(c, shakeAt(t, shakeKeys)) : c) : homeOrbit(home, t, film.view));
    if (posed && !cacheIn) bodyBlock = solver.bodies!.pack();
    if (bodyBlock) placeShips(bodyBlock);
    if (tracer) {
      const p = (name: string, d: number) => timeline.param(name, t, d);
      tracer.settings.aperture = p("aperture", film.pathtrace?.aperture ?? 0);
      tracer.settings.focus = p("focus", film.pathtrace?.focus ?? tracer.settings.focus);
      const t0 = performance.now();
      // (the shutter spans a share of the simulated time to the next frame: slow motion blurs less)
      await tracer.render(post!.hdrView, W, H, camera.viewProj(aspect), camera.eye, samples, index, p("simSpeed", 1) / fps);
      await device.queue.onSubmittedWorkDone();
      const secs = (performance.now() - t0) / 1000;
      if (stills) console.log(`frame ${index}: path traced ${samples} spp at ${W}x${H} in ${secs.toFixed(1)} s`);
      if (denoiser) {
        const slot = ring[traced++ % 3]!;
        const enc = device.createCommandEncoder();
        tracer.encodeFeatures(enc, slot);
        device.queue.submit([enc.finish()]);
        const here: Traced = { features: slot, viewProj: Array.from(camera.viewProj(aspect)), eye: [...camera.eye], simTime: filmSim, index };
        if (pending) await finishDenoised(pending, older, here);
        older = pending;
        pending = here;
      } else await finish(index);
    } else {
      renderer.render({ getCurrentTexture: () => target }, camera, aspect);
      await out1(index);
    }
    if (index + 1 >= maxFrames || (stills && index >= Math.max(...stills))) stop.abort();
  },
  onProgress: ({ frame, frames, elapsed }) => {
    lastProgress = Date.now();
    if (frame === 0) {
      console.log(`preroll ${solver.simTime.toFixed(1)} s  ${elapsed.toFixed(0)} s elapsed  ${steps - prerollSteps} steps  max speed ${solver.maxSpeed.toFixed(1)} m/s`);
      prerollSteps = steps;
      if (args["speed-census"]) void speedCensus();
    }
    else if (frame === 1 || frame % fps === 0 || frame === frames)
      console.log(
        `frame ${frame}/${frames}  t = ${solver.simTime.toFixed(2)} s  ${steps} steps  ${elapsed.toFixed(0)} s elapsed, ~${((elapsed / frame) * (frames - frame)).toFixed(0)} s left` +
          (cacheOut ? `  cache ${(cacheBytes / 1e9).toFixed(2)} GB raw (${(cacheBytes / 1e6 / frame).toFixed(0)} MB/frame)` : ""),
      );
  },
});
if (pending) await finishDenoised(pending, older, null);
await cacheOut?.close();
// (set in renderFilm's callback: TypeScript's narrowing doesn't see it)
const lastFrame = last as { index: number; filmSim: number } | null;
if (typeof args["save-state"] === "string" && !cacheIn && lastFrame) {
  const dir = args["save-state"];
  const { buffers, ...rest } = await solver.saveState();
  const header: StateHeader = { film: basename(path), after: lastFrame.index, filmSim: lastFrame.filmSim, solver: rest };
  const bytes = await writeStateDir(dir, header, buffers);
  console.log(`saved state after frame ${lastFrame.index} to ${dir}: ${(bytes / 1e9).toFixed(2)} GB`);
}
if (sink) for (const file of await sink.finish()) console.log(`wrote ${file}`);
if (solver.bodies?.limitSteps && !cacheIn) console.log(`bodies: limits clamped ${solver.bodies.limitHits} of ${solver.bodies.limitSteps} body-steps (${((100 * solver.bodies.limitHits) / solver.bodies.limitSteps).toFixed(3)}%)`);
if (cacheOut) {
  const onDisk = readdirSync(args.cache as string).reduce((n, f) => n + statSync(join(args.cache as string, f)).size, 0);
  console.log(`cache ${args.cache}: ${(onDisk / 1e9).toFixed(2)} GB on disk (${(cacheBytes / 1e9).toFixed(2)} GB raw)`);
}
reader?.destroy();
renderer?.destroy();
solver.destroy();
device.destroy();
process.exit(0);
