import { unitCubeVertices, uniformStruct, uploadFloat32, type OrbitCamera } from "webgpu-compute-kit";
import { blackbodyLut } from "../post/blackbody.js";
import volumeSource from "./shaders/volume.wgsl?raw";

/** What the renderer draws: a cell-centred f32 volume, (z, y, x) row-major, read where it is
 * now. HeatSolver (temperature) and FdtdSolver (its field volume) both are one. */
export interface VolumeSource {
  readonly currentBuffer: GPUBuffer;
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
}

const STEP_COUNT = 96;

/** volume.wgsl's `struct Uniforms`, in declaration order (its trailing _pad fields
 * are covered by the layout's own 16-byte rounding). */
const UNIFORMS = uniformStruct([
  ["viewProj", "mat4x4f"],
  ["cameraPos", "vec3f"],
  ["stepCount", "f32"],
  ["gridDims", "vec3f"],
  ["restValue", "f32"],
  ["minValue", "f32"],
  ["maxValue", "f32"],
  ["palette", "f32"],
  ["extent", "vec3f"],
  ["haze", "f32"],
  ["exposure", "f32"],
  ["gamma", "f32"],
  ["kelvinOffset", "f32"],
] as const);

export interface DisplayRange {
  restValue: number;
  minValue: number;
  maxValue: number;
}

/** How a scene is drawn; the defaults are the thermal-wave look (a unit cube, diverging colours). */
export interface VolumeStyle {
  /** The grid's physical size (any unit), drawn at its true proportions, largest side 1. */
  extent?: readonly [number, number, number];
  /** "diverging" for a field that swings about ambient; "heating" for one-sided heating, ambient
   * clear; "incandescent" for the visible glow of the body's own thermal emission (values are
   * temperatures: blackbody colour and luminance, black below ~800 K, as to the eye). */
  palette?: "diverging" | "heating" | "incandescent";
  /** incandescent: brightness scale, and the exponent applied to luminance (1 physical; below
   * 1 compresses the ~10^4 between a dull red and a white heat into what a display shows) */
  exposure?: number;
  gamma?: number;
  /** incandescent: added to a value to make it Kelvin (273.15 for temperatures in deg C) */
  kelvinOffset?: number;
  /** Draw the box's edges (a cavity's walls). */
  outline?: boolean;
  /** Diverging palette: opacity per sample at rest, default 0.04 (0 for a volume active everywhere). */
  haze?: number;
}

// The 12 edges of the unit cube, as a line list.
const CUBE_EDGES = new Float32Array(
  [
    [0, 0, 0, 1, 0, 0], [0, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1], [0, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0], [0, 0, 1, 0, 1, 1], [1, 0, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 1], [1, 0, 0, 1, 0, 1], [0, 1, 0, 0, 1, 1], [1, 1, 0, 1, 1, 1],
  ].flat(),
);

/** Raymarches the live temperature buffer directly -- no CPU round-trip, no
 * separate WebGL2 canvas: the same GPUDevice that runs HeatSolver's compute
 * pass also renders it, so a rendered frame is always the *current* GPU state,
 * not a value copied back to JS first. */
export class VolumeRenderer {
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly pipeline: GPURenderPipeline;
  private readonly vertexBuffer: GPUBuffer;
  private readonly uniformBuffer: GPUBuffer;
  private readonly activeBuffer: GPUBuffer;
  private readonly materialBuffer: GPUBuffer;
  private readonly solver: VolumeSource;
  private readonly module: GPUShaderModule;
  private readonly format: GPUTextureFormat;
  private extent: [number, number, number] = [1, 1, 1];
  private palette = 0;
  private showOutline = false;
  private haze = 0.04;
  private exposure = 1;
  private gamma = 0.6;
  private kelvinOffset = 273.15;
  private readonly blackbodyBuffer: GPUBuffer;
  private outline: { pipeline: GPURenderPipeline; vertices: GPUBuffer; bindGroup: GPUBindGroup } | null = null;
  private readonly uniformScratch = new ArrayBuffer(UNIFORMS.byteSize);
  private bindGroup: GPUBindGroup;
  private boundTemperatureBuffer: GPUBuffer | null = null;

  constructor(
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    solver: VolumeSource,
    fields: { active: Float32Array; material: Float32Array },
    style: VolumeStyle = {},
  ) {
    this.device = device;
    this.context = context;
    this.solver = solver;
    this.format = format;

    const module = device.createShaderModule({ code: volumeSource });
    this.module = module;
    this.pipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module,
        entryPoint: "vertexMain",
        buffers: [
          {
            arrayStride: 12,
            attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
          },
        ],
      },
      fragment: {
        module,
        entryPoint: "fragmentMain",
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list", cullMode: "back" },
    });

    const cubeVertices = unitCubeVertices();
    this.vertexBuffer = device.createBuffer({
      size: cubeVertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    // See webgpu-compute-kit/src/buffers.ts's uploadFloat32 for the same cast and why:
    // @webgpu/types' BufferSource is still pinned to ArrayBufferView<ArrayBuffer>, while
    // TS 5.7+ made typed arrays generic over ArrayBufferLike by default.
    device.queue.writeBuffer(this.vertexBuffer, 0, cubeVertices as unknown as Float32Array<ArrayBuffer>);

    this.uniformBuffer = device.createBuffer({
      size: UNIFORMS.byteSize,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.activeBuffer = uploadFloat32(device, fields.active);
    this.materialBuffer = uploadFloat32(device, fields.material);
    this.blackbodyBuffer = uploadFloat32(device, blackbodyLut({ minKelvin: 600, maxKelvin: 6000, size: 256 }).data);

    this.bindGroup = this.buildBindGroup();
    this.setStyle(style);
  }

  /** New per-cell material ids (same size): e.g. a slab that changed thickness. */
  setMaterial(material: Float32Array): void {
    // (the same cast as the vertex buffer's: @webgpu/types' BufferSource vs TS 5.7 typed arrays)
    this.device.queue.writeBuffer(this.materialBuffer, 0, material as unknown as Float32Array<ArrayBuffer>);
  }

  /** Changes how the volume is drawn, from the next frame. Fields left out keep their defaults
   * (unit cube, diverging palette, no outline), not their previous values. */
  setStyle(style: VolumeStyle): void {
    const [ex, ey, ez] = style.extent ?? [1, 1, 1];
    if (!(ex > 0 && ey > 0 && ez > 0)) throw new Error(`extent must be positive, got ${ex}, ${ey}, ${ez}`);
    const largest = Math.max(ex, ey, ez);
    this.extent = [ex / largest, ey / largest, ez / largest];
    this.palette = style.palette === "incandescent" ? 2 : style.palette === "heating" ? 1 : 0;
    this.exposure = style.exposure ?? 1;
    this.gamma = style.gamma ?? 0.6;
    this.kelvinOffset = style.kelvinOffset ?? 273.15;
    this.showOutline = style.outline ?? false;
    this.haze = Math.min(Math.max(style.haze ?? 0.04, 0), 1);
    if (this.showOutline && !this.outline) this.outline = this.buildOutline(this.module, this.format);
  }

  private buildOutline(module: GPUShaderModule, format: GPUTextureFormat) {
    const pipeline = this.device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module,
        entryPoint: "outlineVertex",
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
      },
      fragment: {
        module,
        entryPoint: "outlineFragment",
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
            },
          },
        ],
      },
      primitive: { topology: "line-list" },
    });
    const vertices = this.device.createBuffer({
      size: CUBE_EDGES.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    // (the same cast as the cube's vertex buffer above)
    this.device.queue.writeBuffer(vertices, 0, CUBE_EDGES as unknown as Float32Array<ArrayBuffer>);
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });
    return { pipeline, vertices, bindGroup };
  }

  private buildBindGroup(): GPUBindGroup {
    this.boundTemperatureBuffer = this.solver.currentBuffer;
    return this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.boundTemperatureBuffer } },
        { binding: 2, resource: { buffer: this.activeBuffer } },
        { binding: 3, resource: { buffer: this.materialBuffer } },
        { binding: 4, resource: { buffer: this.blackbodyBuffer } },
      ],
    });
  }

  render(camera: OrbitCamera, aspect: number, display: DisplayRange): void {
    // The solver ping-pongs which GPUBuffer holds "current" state every substep
    // -- the bind group must point at whichever one that is *right now*, so
    // rebuild it whenever it's changed since the last frame (cheap: one small
    // object, not a reallocation of any buffer).
    if (this.solver.currentBuffer !== this.boundTemperatureBuffer) {
      this.bindGroup = this.buildBindGroup();
    }

    UNIFORMS.packInto(this.uniformScratch, {
      viewProj: camera.viewProj(aspect),
      cameraPos: camera.eye,
      stepCount: STEP_COUNT,
      gridDims: [this.solver.nx, this.solver.ny, this.solver.nz],
      restValue: display.restValue,
      minValue: display.minValue,
      maxValue: display.maxValue,
      palette: this.palette,
      extent: this.extent,
      haze: this.haze,
      exposure: this.exposure,
      gamma: this.gamma,
      kelvinOffset: this.kelvinOffset,
    });
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformScratch);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: "clear",
          clearValue: { r: 0.03, g: 0.03, b: 0.045, a: 1 },
          storeOp: "store",
        },
      ],
    });
    // the edges first: the volume composites over them, so the far ones sit behind the glow
    if (this.showOutline && this.outline) {
      pass.setPipeline(this.outline.pipeline);
      pass.setVertexBuffer(0, this.outline.vertices);
      pass.setBindGroup(0, this.outline.bindGroup);
      pass.draw(CUBE_EDGES.length / 3);
    }
    pass.setPipeline(this.pipeline);
    pass.setVertexBuffer(0, this.vertexBuffer);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(36);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
