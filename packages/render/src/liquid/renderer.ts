import {
  createStorageBuffer,
  ReadbackPool,
  type Ray,
  createUniformBuffer,
  invert,
  PassSequence,
  PipelineCache,
  type BoundKernel,
  type OrbitCamera,
  type TimestampProfiler,
  type Mat4,
} from "webgpu-compute-kit";
import { fieldFormat, type FieldFormat, flowSource, seaEdgeSource, type SeaEdgeColumn, FOAM_SCALE, foamSplatSource, interiorFillSource, occupancySource, PICK, pickSource, raymarchSource, RENDER_PARAMS, SEA_SUN_REACH, resolveSource, splatSource, spraySource, tiledSplatSource, VIEW } from "./render-shaders.js";
import { PARTICLES_PER_CELL, solidOf } from "@stonelab/physics/liquid/scene";
import type { FlipSolver } from "@stonelab/physics/liquid/solver";
import { WG } from "@stonelab/physics/liquid/shaders";
import type { GlassShape } from "@stonelab/physics/liquid/scene";
import { SunLight } from "./sunlight.js";
import { Anisotropy, type AnisotropyOptions } from "./anisotropy.js";
import { LOOKS, type Look } from "./looks.js";
import { preethamSky } from "./sky.js";
import { oceanOf, OceanSurface, wrapOrigin, type Ocean } from "@stonelab/physics/liquid/ocean";
import { seaSides } from "@stonelab/physics/liquid/sea";
import { Upscaler } from "./upscale.js";
import { Wakes } from "@stonelab/physics/liquid/wakes";
import { NeuralSpray, type SpraySettings } from "./neural-spray.js";

/** Render-grid voxels per simulation cell along each axis (the paper reconstructs its render
 * surface on a grid at twice the simulation resolution, Sec. 4 "Rendering"). Offline renders
 * can go finer (LiquidRendererOptions.renderFactor). */
export const RENDER_FACTOR = 2;
/** Splat radius in render voxels at RENDER_FACTOR; it keeps its world size at other factors. */
const SPLAT_RADIUS = 2.0;
/** Fixed-point scale for the splat accumulator (native u32 atomicAdd, much cheaper than a
 * CAS loop; density is non-negative and bounded, so fixed point is safe here). */
const SPLAT_SCALE = 4096;
/** White-water particles per voxel that read as fully white (field.g = 1). */
const FOAM_FULL = 1;
/** Spray droplets' world radius, in simulation cells. */
const SPRAY_RADIUS = 0.22;
const DEPTH_FORMAT: GPUTextureFormat = "depth32float";
/** Render voxels a slab's density and foam hold beyond the x range it resolves (see FieldSlab): the
 * resolve's blur reads 2 past it, and a foam particle depositing into it (up to 7 voxels from its
 * centre) reads the density 2 around that centre. */
const SLAB_APRON = 12;

/** A slab of the render field along x, built in one pass (encodeFields): a field whose density would
 * not fit one storage buffer binding (2 GB on the RTX cards here: at render factor 2, a grid of more
 * than 67 M cells) is splatted and resolved slab by slab through one slab-sized density buffer and one
 * foam buffer, every particle splatted once per slab. With one slab, the whole field at once. */
interface FieldSlab {
  /** Render voxels x it resolves into the field, [x0, x1), and holds in its buffers, [hold0, hold1). */
  x0: number;
  x1: number;
  hold0: number;
  hold1: number;
  params: GPUBuffer;
  splat: BoundKernel;
  interiorFill: BoundKernel | null;
  foamSplat: BoundKernel | null;
  resolve: BoundKernel;
}

/** Slabs along x for a field of `dims` voxels whose buffers may hold at most `maxVoxels` each: the
 * fewest that fit, cut on 8-voxel block columns (the resolve's blocks). */
export function fieldSlabs(dims: readonly [number, number, number], maxVoxels: number): { x0: number; x1: number; hold0: number; hold1: number }[] {
  const [nx, ny, nz] = dims;
  if (nx * ny * nz <= maxVoxels) return [{ x0: 0, x1: nx, hold0: 0, hold1: nx }];
  const width = Math.floor((Math.floor(maxVoxels / (ny * nz)) - 2 * SLAB_APRON) / 8) * 8;
  if (width < 8) throw new Error(`fieldSlabs: a ${ny} x ${nz} voxel cross-section leaves no room for a slab in ${maxVoxels} voxels`);
  const count = Math.ceil(nx / width);
  // (as even as 8-voxel columns allow)
  const each = Math.ceil(Math.ceil(nx / count) / 8) * 8;
  const out = [];
  for (let x0 = 0; x0 < nx; x0 += each) {
    const x1 = Math.min(nx, x0 + each);
    out.push({ x0, x1, hold0: Math.max(0, x0 - SLAB_APRON), hold1: Math.min(nx, x1 + SLAB_APRON) });
  }
  return out;
}

/** Time constant (simulated s) of the low-pass on the open sea's edge offset (seaEdgeSource). */
const SEA_EDGE_TAU = 0.25;


/** Packs glass outlines as vec4 pairs for the raymarcher's `glass` buffer:
 * box: (min, 0), (max, 0); cylinder along y: (cx, y0, cz, 1), (radius, y1, 0, 0). */
export function packGlass(shapes: readonly GlassShape[]): Float32Array {
  const out = new Float32Array(Math.max(1, shapes.length) * 8);
  shapes.forEach((g, i) => {
    const o = i * 8;
    if (g.kind === "box") {
      out.set([...g.min, 0, ...g.max, 0], o);
    } else {
      out.set([g.center[0], g.y0, g.center[1], 1, g.radius, g.y1, 0, 0], o);
    }
  });
  return out;
}

/** Iso level of the normalized density field that counts as the liquid surface. */
const ISO = 0.5;

export interface PickHit {
  point: [number, number, number];
  kind: "liquid" | "floor";
}

/** A glow drawn on the liquid surface around `position` (interaction feedback). */
export interface Highlight {
  position: readonly [number, number, number];
  radius: number;
  /** 0 = off, 1 = full. */
  glow: number;
}

/** The spray sprites' colour: white under the look's light, relative to the studio's (white),
 * part way only (spray is bright, and tone mapping keeps it near white anyway). */
function sprayTint(look: Look): [number, number, number] {
  const studio = LOOKS.studio.ambient[0] + 0.7;
  return [0, 1, 2].map((a) => Math.min(1, 0.98 * (0.4 + (0.6 * (look.ambient[a]! + 0.7 * look.sunColor[a]!)) / studio))) as [number, number, number];
}

/** The VIEW fields of the look's daylight sky (zeros and skyModel 0 for a gradient sky). */
function skyUniforms(look: Look) {
  const sky = look.sky ? preethamSky(look.sun, look.sky.turbidity, look.sky.brightness) : null;
  const zero: [number, number, number] = [0, 0, 0];
  // (a gradient sky's cloud deck rides in the daylight sky's unused fields: skyModel 2, skyA its
  // cover, darkness and billow size, skyB its gap and glow)
  if (!sky && look.clouds) {
    const c = look.clouds;
    return { skyModel: 2, skyA: [c.cover, c.darkness, c.scale] as [number, number, number], skyB: [c.gap ?? 0, c.glow ?? 0, 0] as [number, number, number], skyC: [c.scud ?? 0, c.scudDrift?.[0] ?? 0, c.scudDrift?.[1] ?? 0] as [number, number, number], skyD: zero, skyE: zero, skyZenith: zero, skyScale: 0 };
  }
  return {
    skyModel: sky ? 1 : 0,
    skyA: sky?.A ?? zero,
    skyB: sky?.B ?? zero,
    skyC: sky?.C ?? zero,
    skyD: sky?.D ?? zero,
    skyE: sky?.E ?? zero,
    skyZenith: sky?.zenith ?? zero,
    skyScale: sky?.scale ?? 0,
  };
}

const NO_HIGHLIGHT: Highlight = { position: [0, 0, 0], radius: 1, glow: 0 };

export interface LiquidRendererOptions {
  /** Render-grid voxels per simulation cell (default RENDER_FACTOR). Finer grids give a
   * smoother surface at (factor / 2)^3 times the memory; anything but the default splats
   * per particle rather than per tile (the tiled splat's workgroup memory is sized for 2). */
  renderFactor?: number;
  /** Sky, sun, ground and water (looks.ts; default: the studio). */
  look?: Look;
  /** The splats' anisotropy (anisotropy.ts; default: its own). */
  anisotropy?: AnisotropyOptions;
  /** The most render voxels the field's density and foam buffers hold (FieldSlab; default: what one
   * storage buffer binding takes). Fewer build the field in more slabs: less memory, a splat per slab. */
  slabVoxels?: number;
}

/** Builds the liquid surface from the solver's particles each frame and raymarches it. */
export class LiquidRenderer {
  readonly renderDims: [number, number, number];
  private readonly device: GPUDevice;
  private readonly pipelines: PipelineCache;
  private readonly density: GPUBuffer;
  private readonly field: GPUTexture;
  /** The field's texel format (see FieldFormat). */
  readonly fieldFormat: FieldFormat;
  /** Each particle's splat: where, and its ellipsoid. */
  private readonly anisotropy: Anisotropy;
  /** Whether the splats carry spray shares (AnisotropyOptions.sprayBelow). */
  private readonly sprayShares: boolean;
  /** The field's slabs (FieldSlab), each with its kernels: the splat, per particle (atomic) or, with the
   * solver's ParticleTiles, per tile; the narrow band's grid-carried virtual region as full liquid (it has
   * no particles); the white water's foam; and the resolve into the field. */
  private readonly slabs: FieldSlab[];
  private readonly tiledSplat: boolean;
  private readonly blockCount: number;
  private readonly blocks: GPUBuffer;
  private readonly occupancy: GPUBuffer;
  private readonly dilate: BoundKernel;
  /** White water (when the solver has it): the foam accumulator (one slab's), and whether it is splatted. */
  private readonly foam: GPUBuffer | null;
  private readonly foamSplat: boolean;
  /** The flow at cell centres for the foam's lace (flowSource), and its kernel (white water only). */
  private readonly flow: GPUTexture;
  private readonly flowKernel: BoundKernel | null;
  /** White water in the air, drawn as sprites after the raymarch (spraySource). */
  private spray: { pipeline: GPURenderPipeline; bindGroup: GPUBindGroup; draw: GPUBuffer } | null = null;
  /** The same spray drawn by a learned model (neural-spray.ts), when sprayMode is "neural". */
  private neural: NeuralSpray | null = null;
  /** How the spray is drawn: Tide's sprites, or the neural model. Changeable between frames. */
  sprayMode: "sprites" | "neural" = "sprites";
  /** The neural spray's look (neural-spray.ts SpraySettings), when there is white water. */
  get spraySettings(): SpraySettings | null {
    return this.neural?.settings ?? null;
  }
  /** The raymarch's depth target, (re)made at the size of whatever it draws into. */
  private depth: GPUTexture | null = null;
  /** The raymarch and spray pipelines, compiled asynchronously (see `ready`). */
  private renderPipeline: GPURenderPipeline | null = null;
  /** Resolves once the render pipelines are compiled; render() draws nothing before then. */
  readonly ready: Promise<void>;
  private readonly viewBuffer: GPUBuffer;
  private readonly viewScratch = new ArrayBuffer(VIEW.byteSize);
  private bindGroup: GPUBindGroup | null = null;
  private readonly sampler: GPUSampler;
  private look: Look;
  private readonly voxel: number;
  private readonly domain: [number, number, number];
  private readonly pickKernel: BoundKernel;
  private readonly glassBuffer: GPUBuffer;
  private readonly glassCount: number;
  private readonly pickParams: GPUBuffer;
  private readonly pickResult: GPUBuffer;
  private readonly readback: ReadbackPool;
  private readonly renderParams: GPUBuffer;
  /** Fraction of the output's size the scene is drawn at (1: directly; below: offscreen, then
   * upscaled -- see upscale.ts). Changeable between frames. */
  resolutionScale = 1;
  /** How much the simulated water shows over the open sea, 0..1 (a roaming tank fades out to
   * move and in once settled: main.ts). Its water sets the wakes' only as far as it shows. */
  tankPresence = 1;
  private readonly upscaler: Upscaler;
  /** The sides the open sea lies beyond (sea.ts seaSides). */
  private readonly seaSides: number;
  /** The open sea's edge level (seaEdgeSource), and its kernel (scenes with a sea). */
  private readonly seaEdge: GPUBuffer;
  private seaEdgeKernel: BoundKernel | null = null;
  private readonly seaEdgeParams: GPUBuffer;
  /** Simulated time the edge offset was last filtered at. */
  private seaEdgeTime = 0;
  /** Caustics and shadows on the floor (sunlight.ts). */
  sun: SunLight;
  /** The open sea's VIEW fields (sea.ts). */
  private readonly seaUniforms: { seaOn: number; seaLevel: number };
  /** The open sea's waves (ocean.ts), and its detail synthesized each frame; null without. */
  readonly ocean: Ocean | null;
  private readonly oceanSurface: OceanSurface | null;
  /** What has happened to the open sea, carried out across it (wakes.ts): scenes whose tank roams. */
  readonly wakes: Wakes | null = null;

  constructor(
    device: GPUDevice,
    format: GPUTextureFormat,
    private readonly solver: FlipSolver,
    /** Default: the tank's own box. An empty list: no glass at all (an open scene). */
    glassShapes?: readonly GlassShape[],
    options: LiquidRendererOptions = {},
  ) {
    const factor = options.renderFactor ?? RENDER_FACTOR;
    const radius = (SPLAT_RADIUS * factor) / RENDER_FACTOR;
    this.device = device;
    this.pipelines = new PipelineCache(device);
    this.fieldFormat = fieldFormat(device);
    this.upscaler = new Upscaler(device, format);
    const g = solver.grid;
    this.renderDims = [g.nx * factor, g.ny * factor, g.nz * factor];
    this.voxel = g.dx / factor;
    this.domain = [g.nx * g.dx, g.ny * g.dx, g.nz * g.dx];
    const slabs = fieldSlabs(this.renderDims, Math.min(options.slabVoxels ?? Infinity, Math.floor(device.limits.maxStorageBufferBindingSize / 4)));
    // (the density and foam buffers: the widest slab's voxels)
    const voxelCount = Math.max(...slabs.map((s) => s.hold1 - s.hold0)) * this.renderDims[1] * this.renderDims[2];

    this.density = createStorageBuffer(device, voxelCount * 4, 0, "splat density");
    this.field = device.createTexture({
      label: "liquid field",
      dimension: "3d",
      size: this.renderDims,
      format: this.fieldFormat,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });

    // Expected splat sum in bulk liquid: particle density per voxel times the integral of
    // the radial poly6 splat, 4*pi*R^3 * 16/315.
    const particlesPerVoxel = PARTICLES_PER_CELL / factor ** 3;
    const fullDensity = particlesPerVoxel * 4 * Math.PI * radius ** 3 * (16 / 315);
    const paramsFor = (slab: [number, number, number, number]) =>
      createUniformBuffer(
        device,
        RENDER_PARAMS.pack({
          dims: this.renderDims,
          voxel: this.voxel,
          radius,
          invFullDensity: 1 / fullDensity,
          scale: SPLAT_SCALE,
          // Foam reads 1 at FOAM_FULL white-water particles per voxel at the default factor (per
          // volume: finer voxels hold fewer each).
          foamNorm: (factor / RENDER_FACTOR) ** 3 / (FOAM_SCALE * FOAM_FULL),
          slab,
        }),
        "render params",
      );
    // (the whole field's: the occupancy's, and the only slab's when there is one)
    this.renderParams = paramsFor([0, this.renderDims[0], 0, 0]);

    const pc = this.pipelines;
    this.anisotropy = new Anisotropy(device, pc, solver, options.anisotropy);
    this.sprayShares = !!options.anisotropy?.sprayBelow;
    const tiles = solver.particleTiles;
    this.tiledSplat = tiles !== null && factor === RENDER_FACTOR;
    const whitewater = solver.whitewater;
    this.foam = whitewater ? createStorageBuffer(device, voxelCount * 4, 0, "foam") : null;
    this.foamSplat = whitewater !== null;
    // Which 8x8x4-voxel blocks of the field hold anything (resolveSource), dilated for the
    // marches' empty-space skipping (occupancySource).
    this.blockCount = Math.ceil(this.renderDims[0] / 8) * Math.ceil(this.renderDims[1] / 8) * Math.ceil(this.renderDims[2] / 4);
    this.blocks = createStorageBuffer(device, this.blockCount * 4, 0, "field blocks");
    this.occupancy = createStorageBuffer(device, this.blockCount * 4, 0, "field occupancy");
    const fieldView = this.field.createView();
    this.slabs = slabs.map((s) => {
      const params = slabs.length === 1 ? this.renderParams : paramsFor([s.hold0, s.hold1, s.x0 / 8, 0]);
      const splatBuffers = [solver.paramsBuffer, params, this.anisotropy.shapes, this.density];
      return {
        ...s,
        params,
        splat:
          tiles && this.tiledSplat
            ? pc.bind(pc.getPipeline("tiled splat", tiledSplatSource(solver.shaderConfig, tiles.numTiles, factor, radius)), [...splatBuffers, ...tiles.lists], "tiled splat")
            : pc.bind(pc.getPipeline("splat", splatSource(solver.shaderConfig)), splatBuffers, "splat"),
        interiorFill: solver.nb
          ? pc.bind(
              pc.getPipeline("interior fill", interiorFillSource(solver.shaderConfig, factor, Math.round(fullDensity * SPLAT_SCALE))),
              [solver.paramsBuffer, params, solver.nb.virtualCells, this.density],
              "interior fill",
            )
          : null,
        foamSplat:
          whitewater && this.foam
            ? pc.bind(pc.getPipeline(`foam splat ${whitewater.capacity}`, foamSplatSource(whitewater.capacity)), [params, whitewater.positions, whitewater.velocities, this.foam, this.density], "foam splat")
            : null,
        resolve: pc.bind(
          pc.getPipeline(`resolve${this.foam ? " + foam" : ""} ${this.fieldFormat}`, resolveSource(this.foam !== null, this.fieldFormat)),
          [params, this.density, fieldView, this.blocks, ...(this.foam ? [this.foam] : [])],
          "resolve",
        ),
      };
    });
    this.flow = device.createTexture({
      label: "flow",
      dimension: "3d",
      size: [g.nx, g.ny, g.nz],
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.flowKernel = this.foamSplat
      ? pc.bind(pc.getPipeline("flow", flowSource(solver.shaderConfig)), [solver.paramsBuffer, solver.gridVel, this.flow.createView()], "flow")
      : null;
    this.dilate = pc.bind(pc.getPipeline("occupancy", occupancySource()), [this.renderParams, this.blocks, this.occupancy], "occupancy");

    const solids = solidOf(solver.scene);
    const sea = solver.scene.sea;
    this.seaUniforms = { seaOn: sea ? 1 : 0, seaLevel: sea?.level ?? 0 };
    // The same ocean as the solver's (solver.ts), from the same scene and cell size.
    this.ocean = sea ? oceanOf(sea, solver.scene.gravity, solver.grid.dx) : null;
    this.oceanSurface = this.ocean ? new OceanSurface(device, pc, this.ocean, this.domain, seaSides(sea)) : null;
    // The simulated water's level at its edge with the open sea, for the seam (seaEdgeSource):
    // along each sea side, eight columns three voxels in from it, across its middle half.
    this.seaEdge = createStorageBuffer(device, 16, 0, "sea edge");
    this.seaEdgeParams = createUniformBuffer(device, new ArrayBuffer(16), "sea edge params");
    this.seaSides = seaSides(sea);
    if (sea) {
      const columns: SeaEdgeColumn[] = [];
      const [rx, , rz] = this.renderDims;
      const along = (i: number, n: number) => Math.round(n * (0.25 + (0.5 * i) / 7));
      const spots: [number, number][] = [];
      for (let i = 0; i < 8; i++) {
        if (this.seaSides & 1) spots.push([3, along(i, rz)]);
        if (this.seaSides & 8) spots.push([rx - 4, along(i, rz)]);
        if (this.seaSides & 4) spots.push([along(i, rx), 3]);
        if (this.seaSides & 32) spots.push([along(i, rx), rz - 4]);
      }
      for (const [x, z] of spots) {
        // The floor under the column: the highest point inside a solid below the sea level.
        let floor = 0;
        if (solids) {
          const p = (y: number): [number, number, number] => [(x + 0.5) * this.voxel, y, (z + 0.5) * this.voxel];
          for (let y = sea.level; y > 0; y -= this.voxel / 4) {
            if (solids.sdf(p(y)) < 0) {
              floor = y;
              break;
            }
          }
        }
        columns.push({ x, z, floor });
      }
      this.seaEdgeKernel = pc.bind(pc.getPipeline("sea edge", seaEdgeSource(columns, this.renderDims[1], this.voxel, this.ocean, sea.level)), [this.field.createView(), this.seaEdge, this.seaEdgeParams], "sea edge");
    }
    if (sea?.roam && sea.waves) {
      this.wakes = new Wakes(device, pc, {
        h0: g.dx,
        gravity: solver.scene.gravity,
        ocean: this.ocean,
        seaSides: this.seaSides,
        domain: this.domain,
        // (the narrowest side's: a zone's water is forced towards the sea's, so it hands over smoothly)
        zone: sea.waves.zoneSides ? Math.min(...sea.waves.zoneSides) : sea.waves.zone,
        level: sea.level,
        field: this.field,
        seaEdge: this.seaEdge,
        departure: solver.seaDeparture,
      });
    }
    // Compiled asynchronously: a big scene's raymarch takes seconds to compile, and compiled
    // synchronously it blocks the browser's GPU thread for all that time -- long enough, in
    // Chrome, for its watchdog to kill the GPU process (every WebGPU page goes white).
    const module = device.createShaderModule({ label: "raymarch", code: raymarchSource(solids, this.ocean, this.oceanSurface?.mapRect ?? null, this.seaSides, sea?.bed === false, this.wakes !== null) });
    const raymarch = device.createRenderPipelineAsync({
      label: "raymarch",
      layout: "auto",
      vertex: { module, entryPoint: "vertexMain" },
      fragment: { module, entryPoint: "fragmentMain", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
      // Writes the liquid surface's depth, for the spray sprites.
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "always" },
    });
    const shapes: GlassShape[] = glassShapes ? [...glassShapes] : [{ kind: "box", min: [0, 0, 0], max: this.domain }];
    this.glassCount = shapes.length;
    this.glassBuffer = createStorageBuffer(device, Math.max(1, shapes.length) * 32, 0, "glass");
    device.queue.writeBuffer(this.glassBuffer, 0, packGlass(shapes) as unknown as Float32Array<ArrayBuffer>);
    const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.sampler = sampler;
    this.look = options.look ?? LOOKS.studio;
    this.sun = this.makeSun();
    this.viewBuffer = createUniformBuffer(device, this.viewScratch, "view");
    let spray: Promise<GPURenderPipeline> | null = null;
    // Two-fluid scenes have no white water: their spray is the dispersed water itself.
    const liquidSpray = whitewater ? null : solver.liquidSpray;
    if (whitewater || liquidSpray) {
      const sprayModule = device.createShaderModule({ label: "spray", code: spraySource(liquidSpray ? "liquid" : "whitewater") });
      spray = device.createRenderPipelineAsync({
        label: "spray",
        layout: "auto",
        vertex: { module: sprayModule, entryPoint: "vertexMain" },
        fragment: {
          module: sprayModule,
          entryPoint: "fragmentMain",
          // Premultiplied alpha over the raymarched image.
          targets: [{ format, blend: { color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" } } }],
        },
        primitive: { topology: "triangle-list" },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "less" },
      });
    }
    if (whitewater) {
      this.neural = new NeuralSpray(device, format, this.viewBuffer, this.viewScratch, whitewater, this.field, sampler);
    }
    this.ready = Promise.all([raymarch, spray, this.probeTransientDepth(), this.upscaler.ready, this.neural?.ready]).then(([ray, sprayPipeline]) => {
      this.renderPipeline = ray;
      this.bindGroup = this.makeBindGroup();
      const source = whitewater
        ? { positions: whitewater.positions, velocities: whitewater.velocities, list: whitewater.sprayList, draw: whitewater.sprayDraw }
        : liquidSpray
          ? { positions: solver.positions, velocities: solver.velocities, list: liquidSpray.list, draw: liquidSpray.draw }
          : null;
      if (sprayPipeline && source) {
        const bindGroup = device.createBindGroup({
          layout: sprayPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.viewBuffer } },
            { binding: 1, resource: { buffer: source.positions } },
            { binding: 2, resource: { buffer: source.velocities } },
            { binding: 3, resource: { buffer: source.list } },
            { binding: 4, resource: this.field.createView() },
            { binding: 5, resource: this.sampler },
          ],
        });
        this.spray = { pipeline: sprayPipeline, bindGroup, draw: source.draw };
      }
    });

    this.pickParams = createUniformBuffer(device, new ArrayBuffer(PICK.byteSize), "pick params");
    this.pickResult = createStorageBuffer(device, 16, 0, "pick result");
    this.readback = new ReadbackPool(device, "pick readback");
    this.pickKernel = pc.bind(pc.getPipeline("pick", pickSource()), [this.pickParams, this.field.createView(), sampler, this.pickResult, this.occupancy], "pick");
  }

  private makeSun(): SunLight {
    return new SunLight(this.device, this.pipelines, this.field, this.sampler, this.occupancy, this.seaEdge, {
      domain: this.domain,
      voxel: this.voxel,
      iso: ISO,
      sunDirection: this.look.sun,
      absorption: this.look.absorption,
      solids: solidOf(this.solver.scene),
      sea: this.oceanSurface ? ([1, 8, 4, 32].map((bit) => (this.seaSides & bit ? SEA_SUN_REACH : 0)) as [number, number, number, number]) : undefined,
      seaSides: this.seaSides,
      ocean: this.oceanSurface
        ? { ocean: this.oceanSurface.ocean, swellMap: this.oceanSurface.swellMap, rect: this.oceanSurface.mapRect, detail: this.oceanSurface.texture, sampler: this.oceanSurface.sampler }
        : null,
    });
  }

  private makeBindGroup(): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.renderPipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.viewBuffer } },
        { binding: 1, resource: this.field.createView() },
        { binding: 2, resource: this.sampler },
        { binding: 3, resource: { buffer: this.glassBuffer } },
        { binding: 4, resource: this.sun.texture.createView() },
        { binding: 5, resource: { buffer: this.occupancy } },
        { binding: 6, resource: this.flow.createView() },
        { binding: 7, resource: { buffer: this.seaEdge } },
        ...(this.oceanSurface
          ? [
              { binding: 8, resource: this.oceanSurface.texture.createView({ dimension: "2d-array" }) },
              { binding: 9, resource: this.oceanSurface.sampler },
              { binding: 10, resource: this.oceanSurface.swellMap.createView() },
            ]
          : []),
        ...(this.wakes
          ? [
              { binding: 11, resource: this.wakes.texture.createView({ dimension: "2d-array" }) },
              { binding: 12, resource: this.wakes.sampler },
              { binding: 13, resource: { buffer: this.wakes.view } },
            ]
          : []),
      ],
    });
  }

  /** Switches the look. The sun pass is rebuilt for its sun (the floor it can shade moves
   * with the shadow), which costs a few buffers, not a recompile. */
  setLook(look: Look): void {
    if (look === this.look) return;
    this.look = look;
    this.sun.destroy();
    this.sun = this.makeSun();
    if (this.renderPipeline) this.bindGroup = this.makeBindGroup();
  }

  /** The rendered liquid's surface height over each column of the render field (m above the
   * floor: the integral of smoothstep(0.25, 0.75, density) up the column, as the wakes'
   * forcing measures it), x fastest (a measuring aid: one GPU round trip). */
  async surfaceHeights(): Promise<{ heights: Float32Array; nx: number; nz: number; voxel: number }> {
    const [nx, ny, nz] = this.renderDims;
    const out = this.device.createBuffer({ size: nx * nz * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const staging = this.device.createBuffer({ size: nx * nz * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const source = /* wgsl */ `
@group(0) @binding(0) var field: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> heights: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= ${nx}u || gid.y >= ${nz}u) { return; }
  var column = 0.0;
  for (var y = 0; y < ${ny}; y = y + 1) { column = column + smoothstep(0.25, 0.75, textureLoad(field, vec3i(i32(gid.x), y, i32(gid.y)), 0).r); }
  heights[gid.x + ${nx}u * gid.y] = column * ${this.voxel};
}`;
    const pc = this.pipelines;
    const kernel = pc.bind(pc.getPipeline(`surface heights ${nx}x${nz}`, source), [this.field.createView(), out], "surface heights");
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pc.run(pass, kernel, Math.ceil(nx / 8), Math.ceil(nz / 8));
    pass.end();
    encoder.copyBufferToBuffer(out, 0, staging, 0, nx * nz * 4);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const heights = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    out.destroy();
    return { heights, nx, nz, voxel: this.voxel };
  }

  /** Frees the renderer's GPU memory (benchmarks build many sizes in one process). */
  destroy(): void {
    for (const b of [this.density, this.blocks, this.occupancy, this.renderParams, this.viewBuffer, this.glassBuffer, this.pickParams, this.pickResult]) b.destroy();
    for (const slab of this.slabs) if (slab.params !== this.renderParams) slab.params.destroy();
    this.foam?.destroy();
    this.depth?.destroy();
    this.neural?.destroy();
    this.upscaler.destroy();
    this.seaEdge.destroy();
    this.seaEdgeParams.destroy();
    this.oceanSurface?.destroy();
    this.wakes?.destroy();
    this.field.destroy();
    this.flow.destroy();
    this.readback.destroy();
    this.sun.destroy();
    this.anisotropy.destroy();
  }

  /** What the ray first meets, against the most recently rendered liquid surface: the
   * liquid, the tank floor, or nothing. Resolves a frame or two later (one GPU round trip). */
  async pick(ray: Ray): Promise<PickHit | null> {
    this.device.queue.writeBuffer(
      this.pickParams,
      0,
      PICK.pack({ origin: ray.origin, iso: ISO, direction: ray.direction, voxel: this.voxel, domain: this.domain }),
    );
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.pipelines.run(pass, this.pickKernel, 1);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    const [r] = await this.readback.read([{ buffer: this.pickResult, byteLength: 16 }]);
    const kind = r![3]!;
    if (kind === 0) return null;
    return { point: [r![0]!, r![1]!, r![2]!], kind: kind === 1 ? "liquid" : "floor" };
  }

  /** The depth target for a frame drawn into `color`: made again when its size changes. */
  private depthTarget(color: GPUTexture, sampled = false): GPUTexture {
    // The neural spray reads the depth in a later pass: stored and sampled (so not transient).
    const usage = sampled ? GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING : this.depthUsage;
    if (!this.depth || this.depth.width !== color.width || this.depth.height !== color.height || this.depth.usage !== usage) {
      this.depth?.destroy();
      this.depth = this.device.createTexture({ label: "depth", size: [color.width, color.height], format: DEPTH_FORMAT, usage });
    }
    return this.depth;
  }

  /** The depth target's usage: transient where the browser has TRANSIENT_ATTACHMENT (Chrome
   * 146+). It is cleared and discarded within the one render pass, so a tile-based (mobile) GPU
   * can keep it in tile memory and never allocate or write it back. */
  private depthUsage: number = GPUTextureUsage.RENDER_ATTACHMENT;

  /** Turns the transient depth target on if this browser accepts one (checked once, before
   * the first frame, so a rejection never reaches a render pass). */
  private async probeTransientDepth(): Promise<void> {
    const transient = (GPUTextureUsage as unknown as { TRANSIENT_ATTACHMENT?: number }).TRANSIENT_ATTACHMENT;
    if (!transient) return;
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | transient;
    this.device.pushErrorScope("validation");
    this.device.createTexture({ label: "transient probe", size: [1, 1], format: DEPTH_FORMAT, usage }).destroy();
    if (!(await this.device.popErrorScope())) this.depthUsage = usage;
  }

  /** This frame's view (VIEW) and every pass before the draw: the open sea, the splat, the resolve, the
   * sea's edge, the wakes and the sun pass. */
  private encodeFields(
    encoder: GPUCommandEncoder,
    viewProj: Mat4,
    inv: Mat4,
    eye: readonly number[],
    viewport: [number, number],
    highlight: Highlight,
    profiler?: TimestampProfiler,
  ): void {
    const { toSun, floorMin, floorDims, floorTexel } = this.sun.layout;
    const look = this.look;
    VIEW.packInto(this.viewScratch, {
      invViewProj: inv,
      cameraPos: eye as [number, number, number],
      iso: ISO,
      domain: this.domain,
      voxel: this.voxel,
      lightDir: toSun,
      whitewater: this.foamSplat && this.solver.whitewaterActive ? 1 : 0,
      hand: highlight.position,
      handRadius: highlight.radius,
      handGlow: highlight.glow,
      glassCount: this.glassCount,
      viewProj,
      viewport,
      sprayRadius: SPRAY_RADIUS * this.solver.grid.dx,
      floorMin,
      floorSize: [floorDims[0] * floorTexel, floorDims[1] * floorTexel],
      sunColor: look.sunColor,
      sunGlow: look.sunGlow,
      zenith: look.zenith,
      glassBright: look.glass,
      horizon: look.horizon,
      fog: look.fog,
      below: look.below,
      floorKind: look.floor,
      ambient: look.ambient,
      exposure: look.exposure,
      floorA: look.floorA,
      floorB: look.floorB,
      groundA: look.groundA,
      groundB: look.groundB,
      absorption: look.absorption,
      deep: look.deep,
      sprayTint: sprayTint(look),
      ...skyUniforms(look),
      ...this.seaUniforms,
      time: this.solver.simTime,
      seaOrigin: wrapOrigin(this.solver.seaOrigin),
      tankPresence: this.tankPresence,
    });
    this.device.queue.writeBuffer(this.viewBuffer, 0, this.viewScratch);
    {
      // The waves as they are now (ocean.ts swellRamp), for the sun pass and the detail.
      const t = this.solver.simTime;
      const r = this.ocean ? Math.min(Math.max(t / this.ocean.ramp, 0), 1) : 0;
      const ramp = r * r * (3 - 2 * r);
      const origin = wrapOrigin(this.solver.seaOrigin);
      this.sun.setSea(this.device.queue, { on: this.seaUniforms.seaOn, level: this.seaUniforms.seaLevel, ramp, time: t, origin });
      this.oceanSurface?.setTime(t, ramp, origin);
      if (this.wakes) {
        this.wakes.presence = this.tankPresence;
        this.wakes.update(t, this.solver.seaOrigin, origin, ramp);
      }
    }
    if (this.seaEdgeKernel) {
      // The time, and how much of this frame's measurement to take: e^(-dt / SEA_EDGE_TAU) of
      // the old value stays.
      const t = this.solver.simTime;
      const dt = Math.max(t - this.seaEdgeTime, 0);
      this.seaEdgeTime = t;
      this.device.queue.writeBuffer(this.seaEdgeParams, 0, new Float32Array([t, 1 - Math.exp(-dt / SEA_EDGE_TAU), ...wrapOrigin(this.solver.seaOrigin)]));
    }

    this.sun.clear(encoder);
    const tiles = this.tiledSplat ? this.solver.particleTiles : null;
    tiles?.clear(encoder);
    this.anisotropy.clear(encoder);
    let seq = new PassSequence(encoder, profiler);
    // The open sea first: the sun pass and the raymarch read it.
    if (this.oceanSurface) seq.section("ocean", (pass) => this.oceanSurface!.encode(pass));
    seq.section("splat shapes", (pass) => this.anisotropy.encode(pass));
    const whitewater = this.solver.whitewater;
    const foamLive = this.foamSplat && whitewater !== null && this.solver.whitewaterActive;
    if (tiles || foamLive) {
      seq.section("splat setup", (pass) => {
        // Re-bucketed from the positions drawn: the last step's buckets predate its advection.
        if (tiles) tiles.encode(pass, this.solver.numParticles);
        if (foamLive) {
          const g = this.solver.grid;
          this.pipelines.run(pass, this.flowKernel!, Math.ceil(g.nx / 4), Math.ceil(g.ny / 4), Math.ceil(g.nz / 4));
        }
      });
    }
    const [, dy, dz] = this.renderDims;
    for (const slab of this.slabs) {
      // (buffer clears between compute passes)
      seq.end();
      seq = new PassSequence(encoder, profiler);
      encoder.clearBuffer(this.density);
      if (this.foam) encoder.clearBuffer(this.foam);
      seq.section("splat", (pass) => {
        if (tiles) tiles.dispatchTiles(pass, slab.splat);
        else this.pipelines.runLinear(pass, slab.splat, this.solver.numParticles, WG);
        if (slab.interiorFill) this.pipelines.runLinear(pass, slab.interiorFill, (slab.hold1 - slab.hold0) * dy * dz, WG);
        if (foamLive && slab.foamSplat) this.pipelines.runLinear(pass, slab.foamSplat, whitewater!.capacity, WG);
      });
      seq.section("smooth + resolve", (pass) => this.pipelines.run(pass, slab.resolve, Math.ceil((slab.x1 - slab.x0) / 8), Math.ceil(dy / 8), Math.ceil(dz / 4)));
    }
    seq.section("occupancy", (pass) => {
      this.pipelines.runLinear(pass, this.dilate, this.blockCount, WG);
      if (this.seaEdgeKernel) this.pipelines.run(pass, this.seaEdgeKernel, 1);
    });
    // After the field and the sea's edge: the tank's water sets the wakes in its middle.
    if (this.wakes) seq.section("wakes", (pass) => this.wakes!.encode(pass));
    this.sun.encode(seq);
    seq.end();
  }

  /** For the path tracer (pathtrace/liquid.ts): this frame's field, sun pass, sea and VIEW, as render()
   * would make them for a `width` x `height` frame, without drawing; plus the flow at cell centres (its
   * motion blur), which render() makes only for white water. */
  preparePathTrace(encoder: GPUCommandEncoder, viewProj: Mat4, eye: readonly number[], width: number, height: number): void {
    const inv = invert(viewProj);
    if (!inv) throw new Error("preparePathTrace: singular view-projection");
    this.encodeFields(encoder, viewProj, inv, eye, [width, height], NO_HIGHLIGHT);
    if (!this.pathFlow) {
      const pc = this.pipelines;
      this.pathFlow = this.flowKernel ?? pc.bind(pc.getPipeline("flow", flowSource(this.solver.shaderConfig)), [this.solver.paramsBuffer, this.solver.gridVel, this.flow.createView()], "flow");
    }
    const g = this.solver.grid;
    const pass = encoder.beginComputePass({ label: "path trace flow" });
    this.pipelines.run(pass, this.pathFlow, Math.ceil(g.nx / 4), Math.ceil(g.ny / 4), Math.ceil(g.nz / 4));
    pass.end();
  }
  private pathFlow: BoundKernel | null = null;

  /** What the path tracer binds and compiles against (raymarchLibrary's bindings 0-13 and arguments). */
  pathTraceInputs() {
    const sea = this.solver.scene.sea;
    return {
      view: this.viewBuffer,
      field: this.field,
      sampler: this.sampler,
      glass: this.glassBuffer,
      floorLight: this.sun.texture,
      occupancy: this.occupancy,
      flow: this.flow,
      seaEdge: this.seaEdge,
      ocean: this.oceanSurface ? { detail: this.oceanSurface.texture, sampler: this.oceanSurface.sampler, swellMap: this.oceanSurface.swellMap } : null,
      wakes: this.wakes ? { texture: this.wakes.texture, sampler: this.wakes.sampler, view: this.wakes.view } : null,
      library: [solidOf(this.solver.scene), this.ocean, this.oceanSurface?.mapRect ?? null, this.seaSides, sea?.bed === false, this.wakes !== null] as const,
      look: this.look,
      voxel: this.voxel,
      domain: this.domain,
      renderDims: this.renderDims,
      /** The white water's particles (null: the scene has none), and whether they are live this frame. */
      whitewater: this.solver.whitewater,
      whitewaterActive: this.solver.whitewaterActive,
      /** The simulation particles' splat shapes (anisotropy.ts), for torn water drawn as spray. */
      particles: {
        params: this.solver.paramsBuffer,
        positions: this.solver.positions,
        virtualCells: this.solver.nb?.virtualCells ?? null,
        shapes: this.anisotropy.shapes,
        capacity: this.solver.capacity,
        config: this.solver.shaderConfig,
        sprayShares: this.sprayShares,
        grid: { nx: this.solver.grid.nx, ny: this.solver.grid.ny, nz: this.solver.grid.nz, dx: this.solver.grid.dx },
      },
    };
  }

  render(
    /** A canvas context, or anything else that hands out the texture to draw into. */
    context: Pick<GPUCanvasContext, "getCurrentTexture">,
    camera: OrbitCamera,
    aspect: number,
    highlight: Highlight = NO_HIGHLIGHT,
    profiler?: TimestampProfiler,
  ): void {
    // Still compiling (see ready): nothing to draw with yet.
    if (!this.renderPipeline) return;
    const viewProj = camera.viewProj(aspect);
    // Before taking the canvas's texture: taken and not drawn, it would show a blank frame.
    const inv = invert(viewProj);
    if (!inv) return;
    const output = context.getCurrentTexture();
    // Below full resolution: draw offscreen, then upscale onto the output (upscale.ts).
    const colorTexture = this.resolutionScale < 0.999 ? this.upscaler.targetFor(output.width, output.height, this.resolutionScale) : output;
    const encoder = this.device.createCommandEncoder();
    this.encodeFields(encoder, viewProj, inv, camera.eye, [colorTexture.width, colorTexture.height], highlight, profiler);

    const neural = this.sprayMode === "neural" && this.neural !== null && this.solver.whitewaterActive;
    const depth = this.depthTarget(colorTexture, neural);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: colorTexture.createView(), loadOp: "clear", clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: "store" }],
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: neural ? "store" : "discard" },
      timestampWrites: profiler?.timestampWrites("raymarch"),
    });
    pass.setPipeline(this.renderPipeline!);
    pass.setBindGroup(0, this.bindGroup!);
    pass.draw(3);
    if (this.spray && (this.solver.whitewaterActive || this.solver.liquidSpray) && !neural) {
      pass.setPipeline(this.spray.pipeline);
      pass.setBindGroup(0, this.spray.bindGroup);
      pass.drawIndirect(this.spray.draw, 0);
    }
    pass.end();
    if (neural) this.neural!.encode(encoder, colorTexture, depth, profiler);
    if (colorTexture !== output) this.upscaler.encode(encoder, output);
    profiler?.resolve(encoder);
    this.device.queue.submit([encoder.finish()]);
  }
}
