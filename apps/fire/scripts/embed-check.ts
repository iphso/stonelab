// Renders a fire into a stand-in host's frame (@stonelab/render host.ts), as Loom will: the host
// draws its scene (sky colour, a ground quad, a wall in front of half the fire) into MSAA HDR
// colour + reversed-Z depth; the fire is composited over it, cut by that depth.
//   npm run embed-check -- [--scene=campfire] [--seconds=4] [--samples=4] [--out=snapshots/embed.png]
import { writeFileSync, mkdirSync } from "node:fs";
import { HostCompositor, type HostFrame } from "@stonelab/render/host";
import { applyScene, cameraFor, createFire, FireDirector } from "../src/setup.js";
import { isSceneKey, SCENES, type Scene } from "../src/scenes.js";
import { nodeDevice, parseArgs, png } from "./common.js";
import { TextureReader } from "@stonelab/render/cinema";

const args = parseArgs();
const key = typeof args.scene === "string" ? args.scene : "campfire";
if (!isSceneKey(key)) throw new Error(`unknown scene ${key}`);
const W = 960, H = 600, samples = Number(args.samples ?? 4);
const device = await nodeDevice();
const { sim, solver, renderer } = await createFire(device, Number(args.res ?? 64), (SCENES[key] as Scene).domain);
const director = new FireDirector();
director.load(solver, applyScene(renderer, key));
const camera = cameraFor(solver.grid.size);
// reversed-Z (three's reversedDepthBuffer): depth' = 1 - depth, i.e. clip z' = w - z
const vp = Float32Array.from(camera.viewProj(W / H));
for (let c = 0; c < 4; c++) vp[c * 4 + 2] = vp[c * 4 + 3]! - vp[c * 4 + 2]!;

const color = device.createTexture({ size: [W, H], format: "rgba16float", sampleCount: samples, usage: GPUTextureUsage.RENDER_ATTACHMENT });
const resolved = device.createTexture({ size: [W, H], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
const depth = device.createTexture({ size: [W, H], format: "depth32float", sampleCount: samples, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
// the host's scene: a ground quad and a wall standing in front of the fire's left half
const s = solver.grid.size, cx = s[0] / 2, cz = s[2] / 2, e = camera.eye;
const toEye = [e[0] - cx, 0, e[2] - cz], n = Math.hypot(toEye[0]!, toEye[2]!), fx = toEye[0]! / n, fz = toEye[2]! / n;
const wc = [cx + fx * 0.6, cz + fz * 0.6], side = [-fz, fx];
const quad = (a: number[], b: number[], c: number[], d: number[], rgb: number[]) => [a, b, c, a, c, d].flatMap((p) => [...p, ...rgb]);
const verts = new Float32Array([
  ...quad([cx - 30, 0, cz - 30], [cx + 30, 0, cz - 30], [cx + 30, 0, cz + 30], [cx - 30, 0, cz + 30], [0.08, 0.06, 0.04]),
  ...quad([wc[0]!, 0, wc[1]!], [wc[0]! + side[0]! * 0.8, 0, wc[1]! + side[1]! * 0.8], [wc[0]! + side[0]! * 0.8, 1.2, wc[1]! + side[1]! * 0.8], [wc[0]!, 1.2, wc[1]!], [0.05, 0.12, 0.04]),
]);
const vbuf = device.createBuffer({ size: verts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
device.queue.writeBuffer(vbuf, 0, verts);
const ubuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
device.queue.writeBuffer(ubuf, 0, vp);
const code = `@group(0) @binding(0) var<uniform> M: mat4x4f;
struct O { @builtin(position) p: vec4f, @location(0) c: vec3f }
@vertex fn vs(@location(0) p: vec3f, @location(1) c: vec3f) -> O { return O(M * vec4f(p, 1.0), c); }
@fragment fn fs(i: O) -> @location(0) vec4f { return vec4f(i.c, 1.0); }`;
const mod = device.createShaderModule({ code });
const scenePipe = device.createRenderPipeline({
  layout: "auto",
  vertex: { module: mod, entryPoint: "vs", buffers: [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }] }] },
  fragment: { module: mod, entryPoint: "fs", targets: [{ format: "rgba16float" }] },
  depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "greater" },
  multisample: { count: samples },
  primitive: { topology: "triangle-list" },
});
const sceneGroup = device.createBindGroup({ layout: scenePipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ubuf } }] });
const compositor = new HostCompositor(device);

const dt = 1 / 60, seconds = Number(args.seconds ?? 4);
for (let t = 0; t < seconds; t += dt) {
  const enc = device.createCommandEncoder();
  director.update(solver, dt);
  sim.step(enc, dt);
  device.queue.submit([enc.finish()]);
}
const enc = device.createCommandEncoder();
const host: HostFrame = { viewProj: vp, eye: camera.eye as [number, number, number], time: seconds, color: color.createView(), colorFormat: "rgba16float", depth: depth.createView(), depthFormat: "depth32float", sampleCount: samples, reversedZ: true, width: W, height: H };
const rp = enc.beginRenderPass({ colorAttachments: [{ view: host.color, loadOp: "clear", clearValue: [0.25, 0.32, 0.45, 1], storeOp: "store" }], depthStencilAttachment: { view: host.depth, depthLoadOp: "clear", depthClearValue: 0, depthStoreOp: "store" } });
rp.setPipeline(scenePipe);
rp.setBindGroup(0, sceneGroup);
rp.setVertexBuffer(0, vbuf);
rp.draw(12);
rp.end();
renderer.encodeInto(enc, host, compositor, Number(args.scale ?? 0.5));
// resolve for readback
enc.beginRenderPass({ colorAttachments: [{ view: host.color, ...(samples > 1 ? { resolveTarget: resolved.createView() } : {}), loadOp: "load", storeOp: "store" }] }).end();
device.queue.submit([enc.finish()]);
const hdr = await new TextureReader(device, W, H, "rgba16float").readFloat(samples > 1 ? resolved : color);
const out = new Uint8Array(W * H * 4);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 4; c++) {
  const v = c === 3 ? 1 : hdr[(y * W + x) * 4 + c]!;
  const tm = 1 - Math.exp(-v * 1.2);
  out[(y * W + x) * 4 + c] = Math.round(255 * (c === 3 ? 1 : tm <= 0.0031308 ? 12.92 * tm : 1.055 * tm ** (1 / 2.4) - 0.055));
}
mkdirSync("snapshots", { recursive: true });
const file = typeof args.out === "string" ? args.out : "snapshots/embed.png";
writeFileSync(file, png(out, W, H));
console.log(`wrote ${file}`);
process.exit(0);
