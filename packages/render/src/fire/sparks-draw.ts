// Sparks (physics fire/sparks.ts) drawn as velocity-aligned streaks -- a spark's real look on
// camera is its motion blur -- added into the HDR image after the volume.
import { renderPipeline } from "@stonelab/physics/stack/pipelines";
import type { Sparks } from "@stonelab/physics/fire/sparks";
import { LUT_WGSL, VIEW_WGSL } from "./renderer.js";

export class SparksDraw {
  private readonly code: string;
  private readonly groups = new Map<GPURenderPipeline, GPUBindGroup>();

  constructor(
    private readonly device: GPUDevice,
    private readonly sparks: Sparks,
  ) {
    const drawCode = `${VIEW_WGSL}${LUT_WGSL}
struct Draw { viewProj: mat4x4f, size: vec4f } // px width, brightness, dx, streak seconds
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<uniform> lutInfo: Lut;
@group(0) @binding(2) var<storage, read> lut: array<vec4f>;
@group(0) @binding(3) var<storage, read> parts: array<vec4f>;
@group(0) @binding(4) var<uniform> D: Draw;
struct Out { @builtin(position) pos: vec4f, @location(0) color: vec3f, @location(1) across: f32, @location(2) world: vec3f }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Out {
  var o: Out;
  let a = parts[2u * ii];
  let b = parts[2u * ii + 1u];
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  if (b.w < 760.0) { return o; }
  let head = a.xyz * D.size.z + V.origin.xyz;
  let tail = head - b.xyz * D.size.w;
  let c0 = D.viewProj * vec4f(head, 1.0);
  let c1 = D.viewProj * vec4f(tail, 1.0);
  if (c0.w <= 0.01 || c1.w <= 0.01) { return o; }
  let res = V.res.xy;
  let s0 = c0.xy / c0.w * res * 0.5;
  var s1 = c1.xy / c1.w * res * 0.5;
  var dir = s0 - s1;
  var len = length(dir);
  if (len < 0.5) { s1 = s0 - vec2f(0.0, 0.5); dir = vec2f(0.0, 0.5); len = 0.5; }
  let t = dir / len;
  let nrm = vec2f(-t.y, t.x) * D.size.x * 0.5;
  // two triangles along the streak
  let corner = array<vec2f, 6>(vec2f(0, -1), vec2f(1, -1), vec2f(1, 1), vec2f(0, -1), vec2f(1, 1), vec2f(0, 1))[vi];
  let along = mix(s1 - t * D.size.x * 0.5, s0 + t * D.size.x * 0.5, corner.x);
  let sp = along + nrm * corner.y;
  let w = mix(c1.w, c0.w, corner.x);
  let z = mix(c1.z / c1.w, c0.z / c0.w, corner.x);
  o.pos = vec4f(sp / res * 2.0 * w, z * w, w);
  // radiance spread over the streak: a fast spark is dimmer per pixel, not brighter overall
  // embers twinkle as they tumble (a hash per spark and per 1/12 s, smoothly blended)
  let tw = a.w * 9.0 + f32(ii % 97u) * 0.37;
  let h0 = fract(sin(floor(tw) * 12.9898 + f32(ii) * 0.0137) * 43758.5);
  let h1 = fract(sin((floor(tw) + 1.0) * 12.9898 + f32(ii) * 0.0137) * 43758.5);
  let twinkle = 0.45 + 0.55 * mix(h0, h1, smoothstep(0.0, 1.0, fract(tw)));
  // fade in over the first few frames so they don't pop into existence
  let born = smoothstep(0.0, 0.12, a.w);
  o.color = blackbody(b.w) * D.size.y * V.emit.x * twinkle * born / (1.0 + len / max(D.size.x, 0.5));
  o.across = corner.y;
  o.world = mix(tail, head, corner.x);
  return o;
}
@fragment fn fs(in: Out) -> @location(0) vec4f {
  let f = 1.0 - in.across * in.across;
  // hidden behind the ball? (the only opaque thing in the box besides the ground)
  if (V.obstacle.w > 0.0) {
    let d = in.world - V.eye.xyz;
    let len = length(d);
    let rd = d / len;
    let oc = V.eye.xyz - V.obstacle.xyz;
    let b = dot(oc, rd);
    let h = b * b - (dot(oc, oc) - V.obstacle.w * V.obstacle.w);
    if (h > 0.0 && -b - sqrt(h) < len && -b - sqrt(h) > 0.0) { discard; }
  }
  return vec4f(in.color * f, 0.0);
}`;
    this.code = drawCode;
  }

  /** The pipeline for a pass without depth, or with a read-only depth32float attachment that
   * the streaks are tested against (`compare`: "less" or, reversed-Z, "greater"). */
  private pipeline(compare: GPUCompareFunction | null): GPURenderPipeline {
    const code = this.code, device = this.device;
    return renderPipeline(device, `${code}|${compare ?? "none"}`, () => {
      const module = device.createShaderModule({ code, label: "sparks draw" });
      return device.createRenderPipeline({
        label: "sparks draw",
        layout: "auto",
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: [{ format: "rgba16float", blend: { color: { srcFactor: "one", dstFactor: "one" }, alpha: { srcFactor: "one", dstFactor: "one" } } }] },
        ...(compare ? { depthStencil: { format: "depth32float" as const, depthWriteEnabled: false, depthCompare: compare } } : {}),
        primitive: { topology: "triangle-list" },
      });
    });
  }

  /** Draws into the render pass; the renderer passes its shared bindings, and the depth compare
   * when the pass has a depth attachment (a host's scene, resolved). */
  encodeDraw(pass: GPURenderPassEncoder, shared: { view: GPUBuffer; lutInfo: GPUBuffer; lut: GPUBuffer; draw: GPUBuffer }, compare: GPUCompareFunction | null = null): void {
    if (this.sparks.settings.brightness <= 0) return;
    const pipeline = this.pipeline(compare);
    let group = this.groups.get(pipeline);
    if (!group) this.groups.set(pipeline, (group = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ buffer: shared.view }, { buffer: shared.lutInfo }, { buffer: shared.lut }, { buffer: this.sparks.particles }, { buffer: shared.draw }].map((resource, binding) => ({ binding, resource })),
    })));
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(6, this.sparks.count);
  }

}
