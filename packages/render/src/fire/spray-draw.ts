// Water spray parcels (physics fire/water.ts) drawn as streaks lit by the fire's light, the sky
// and the sun, blended over the HDR image after the volume.
import { renderPipeline } from "@stonelab/physics/stack/pipelines";
import type { WaterSpray } from "@stonelab/physics/fire/water";
import { VIEW_WGSL } from "./renderer.js";

export class SprayDraw {
  private readonly code: string;
  private readonly groups = new Map<GPURenderPipeline, GPUBindGroup>();

  constructor(
    private readonly device: GPUDevice,
    private readonly spray: WaterSpray,
  ) {
    const drawCode = `${VIEW_WGSL}
struct Draw { viewProj: mat4x4f, size: vec4f } // px width, opacity, 0, streak seconds
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> parts: array<vec4f>;
@group(0) @binding(2) var<uniform> D: Draw;
@group(0) @binding(3) var fluenceTex: texture_3d<f32>;
@group(0) @binding(4) var samp: sampler;
struct Out { @builtin(position) pos: vec4f, @location(0) color: vec4f, @location(1) across: f32 }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Out {
  var o: Out;
  let a = parts[3u * ii];
  let b = parts[3u * ii + 1u];
  let c = parts[3u * ii + 2u];
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let splash = c.x <= 0.0 && c.w > 0.0;
  if (c.x <= 0.0 && !splash) { return o; }
  let head = a.xyz + V.origin.xyz;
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
  // perspective: drops near the camera (the hose's own spray) are bigger on screen
  let width = D.size.x * clamp(3.0 / c0.w, 1.0, 5.0);
  let nrm = vec2f(-t.y, t.x) * width * 0.5;
  let corner = array<vec2f, 6>(vec2f(0, -1), vec2f(1, -1), vec2f(1, 1), vec2f(0, -1), vec2f(1, 1), vec2f(0, 1))[vi];
  let along = mix(s1 - t * width * 0.5, s0 + t * width * 0.5, corner.x);
  let sp = along + nrm * corner.y;
  let w = mix(c1.w, c0.w, corner.x);
  let z = mix(c1.z / c1.w, c0.z / c0.w, corner.x);
  o.pos = vec4f(sp / res * 2.0 * w, z * w, w);
  // water lit by what is around it: the fire's light (fluence / 4 pi), the sky, the sun;
  // a drop scatters most of what hits it, slightly blue
  let uvw = clamp((head - V.origin.xyz) / V.boxSize.xyz, vec3f(0.0), vec3f(1.0));
  let fire = textureSampleLevel(fluenceTex, samp, uvw, 0.0).rgb * 0.0796 * V.smoke.z;
  let light = fire + (V.skyZenith.rgb + V.skyHorizon.rgb) * 0.8 + V.sunColor.rgb * V.sunDir.w * 0.4;
  // thinner where it evaporated
  var cover = D.size.y * clamp(c.z / 2e-4, 0.25, 1.0) / (1.0 + 0.5 * len / max(width, 0.5));
  // the jet near the nozzle is still one stream (spread hasn't opened it up yet): denser
  cover = cover * (1.0 + 1.5 * exp(-a.w / 0.12));
  if (splash) { cover = D.size.y * 1.6 * smoothstep(0.0, 0.12, c.w); }
  o.color = vec4f(light * vec3f(0.85, 0.92, 1.0), cover);
  o.across = corner.y;
  return o;
}
@fragment fn fs(in: Out) -> @location(0) vec4f {
  let f = (1.0 - in.across * in.across) * in.color.a;
  return vec4f(in.color.rgb * f, f);
}`;
    this.code = drawCode;
  }

  /** The pipeline for a pass without depth, or with a read-only depth32float attachment that
   * the streaks are tested against (`compare`: "less" or, reversed-Z, "greater"). */
  private pipeline(compare: GPUCompareFunction | null): GPURenderPipeline {
    const code = this.code, device = this.device;
    return renderPipeline(device, `${code}|${compare ?? "none"}`, () => {
      const module = device.createShaderModule({ code, label: "water draw" });
      return device.createRenderPipeline({
        label: "water draw",
        layout: "auto",
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: [{ format: "rgba16float", blend: { color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" } } }] },
        ...(compare ? { depthStencil: { format: "depth32float" as const, depthWriteEnabled: false, depthCompare: compare } } : {}),
        primitive: { topology: "triangle-list" },
      });
    });
  }

  /** Draws into the render pass; the renderer passes its shared bindings, and the depth compare
   * when the pass has a depth attachment (a host's scene, resolved). */
  encodeDraw(pass: GPURenderPassEncoder, shared: { view: GPUBuffer; draw: GPUBuffer; fluence: GPUTextureView; sampler: GPUSampler }, compare: GPUCompareFunction | null = null): void {
    const pipeline = this.pipeline(compare);
    let group = this.groups.get(pipeline);
    if (!group) this.groups.set(pipeline, (group = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ buffer: shared.view }, { buffer: this.spray.parcels }, { buffer: shared.draw }, shared.fluence, shared.sampler].map((resource, binding) => ({ binding, resource })),
    })));
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(6, this.spray.count);
  }

}
