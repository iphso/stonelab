import { beforeAll, describe, expect, it } from "vitest";
import { Buckets, bucketListModule, bucketListWgsl, BUCKETS_ITEM_WORKGROUP } from "../../src/buckets.js";
import { defineKernel } from "../../src/kernel.js";
import { INDIRECT_ARGS_BYTES, linearIndirectArgsSource } from "../../src/indirect.js";
import { createStorageBuffer, readBuffers } from "../../src/buffers.js";
import { requestComputeDevice } from "../../src/device.js";
import { PipelineCache } from "../../src/pipeline.js";
import { seededRandom } from "../../src/poisson-reference.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

/** Buckets `keys` on the GPU; returns each bucket's sorted items (via bucketListWgsl, one
 * workgroup per bucket copying its items out), and the raw count list. */
async function bucketOnGpu(keys: Uint32Array, numBuckets: number, live: number, indirect = false, viaModule = false, sorted = false) {
  const pc = new PipelineCache(device);
  const keyBuf = createStorageBuffer(device, keys.byteLength);
  device.queue.writeBuffer(keyBuf, 0, keys as Uint32Array<ArrayBuffer>);
  const buckets = new Buckets(device, pc, {
    label: "test",
    numBuckets,
    capacity: keys.length,
    sorted,
    key: {
      id: "keys",
      wgsl: `@group(0) @binding(0) var<storage, read> keys: array<u32>;
fn itemCount() -> u32 { return ${live}u; }
fn bucketOf(i: u32) -> u32 { return keys[i]; }`,
      buffers: [keyBuf],
    },
  });
  // Each bucket's workgroup writes (bucket, item) pairs at its own slots of `out`.
  const out = createStorageBuffer(device, keys.length * 8);
  const copyBody = `let b = wid.x + wid.y * nwg.x;
let n = bucketWorkgroupBegin(b, li);
if (n == 0u) { return; }
for (var k = li; k < n; k = k + 64u) {
  out[bucketBase + k] = vec2u(b, bucketItems[bucketBase + k]);
}`;
  const copy = viaModule
    ? defineKernel(device, {
        label: "copy",
        workgroupSize: 64,
        uses: [bucketListModule(numBuckets)],
        bindings: { out: { storage: "array<vec2u>", access: "read_write" } },
        body: copyBody,
      }).bind({ out, ...buckets.listResources })
    : pc.bind(
    pc.getPipeline(
      "copy",
      `@group(0) @binding(0) var<storage, read_write> out: array<vec2u>;
${bucketListWgsl(1, numBuckets)}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wid.x + wid.y * nwg.x;
  let n = bucketWorkgroupBegin(b, li);
  if (n == 0u) { return; }
  for (var k = li; k < n; k = k + 64u) {
    out[bucketBase + k] = vec2u(b, bucketItems[bucketBase + k]);
  }
}`,
    ),
    [out, ...buckets.lists],
  );
  // Indirect: the item count (all keys) only on the GPU.
  const counts = createStorageBuffer(device, 16);
  device.queue.writeBuffer(counts, 0, new Uint32Array([keys.length, 0, 0, 0]));
  const args = createStorageBuffer(device, INDIRECT_ARGS_BYTES, GPUBufferUsage.INDIRECT);
  const argsKernel = pc.bind(pc.getPipeline("args", linearIndirectArgsSource({ workgroupSizes: [BUCKETS_ITEM_WORKGROUP] })), [counts, args]);
  const encoder = device.createCommandEncoder();
  buckets.clear(encoder);
  const pass = encoder.beginComputePass();
  if (indirect) {
    pc.run(pass, argsKernel, 1);
    buckets.encodeIndirect(pass, args);
  } else {
    buckets.encode(pass, keys.length);
  }
  buckets.dispatchBuckets(pass, copy);
  pass.end();
  device.queue.submit([encoder.finish()]);
  const [pairs] = await readBuffers(device, [{ buffer: out, byteLength: live * 8 }], "u32");
  buckets.destroy();
  for (const b of [keyBuf, out, counts, args]) b.destroy();
  return pairs as Uint32Array;
}

describe("Buckets on the GPU", () => {
  it.each([
    { name: "random keys", numBuckets: 1000, n: 50_000, runs: false },
    { name: "long runs of one key (the aggregated count path)", numBuckets: 300, n: 70_000, runs: true },
    { name: "more buckets than one scan block level", numBuckets: 70_000, n: 40_000, runs: false },
    { name: "item count from the GPU (indirect)", numBuckets: 500, n: 30_000, runs: false, indirect: true },
    { name: "read through bucketListModule (defineKernel)", numBuckets: 1000, n: 50_000, runs: false, viaModule: true },
    { name: "sorted within buckets (staged in workgroup memory)", numBuckets: 1000, n: 50_000, runs: false, sorted: true },
    { name: "sorted within buckets (buckets beyond the staged size)", numBuckets: 10, n: 30_000, runs: false, sorted: true },
    { name: "sorted, indirect", numBuckets: 500, n: 30_000, runs: false, indirect: true, sorted: true },
  ])("groups every live item under its key: $name", async ({ numBuckets, n, runs, indirect, viaModule, sorted }) => {
    const rand = seededRandom(7);
    const keys = Uint32Array.from({ length: n }, (_, i) => (runs ? Math.floor((i / n) * numBuckets) : Math.floor(rand() * numBuckets)));
    const live = n - 17; // the tail past itemCount() stays out
    const pairs = await bucketOnGpu(keys, numBuckets, live, indirect, viaModule, sorted);
    const seen = new Uint8Array(n);
    const bad = { order: 0, key: 0, dead: 0, repeat: 0, unsorted: 0 };
    let lastBucket = 0;
    let lastItem = 0;
    for (let s = 0; s < live; s++) {
      const b = pairs[2 * s]!;
      const item = pairs[2 * s + 1]!;
      if (b < lastBucket) bad.order++; // buckets come in ascending order
      if (sorted && b === lastBucket && s > 0 && item < lastItem) bad.unsorted++; // and, sorted, items within one too
      lastBucket = b;
      lastItem = item;
      if (keys[item] !== b) bad.key++;
      if (item >= live) bad.dead++;
      if (seen[item]) bad.repeat++;
      seen[item] = 1;
    }
    expect(bad).toEqual({ order: 0, key: 0, dead: 0, repeat: 0, unsorted: 0 });
  });
});
