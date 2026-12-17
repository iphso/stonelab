/** A minimal fake GPUDevice for exercising structural logic (buffer-pool reuse,
 * generation-slot gating, pipeline caching, kernel layouts, dispatch/bind-group wiring,
 * profiler bookkeeping) without a real GPU. It doesn't compute anything -- readback
 * buffers are zero-filled -- so it can't verify numeric correctness; run verifyKernel on a
 * real device for that (Dawn in Node: `webgpu-compute-kit/node-gpu`).
 *
 * Published as `webgpu-compute-kit/testing` so consumers don't each keep a copy. Install
 * the WebGPU constants first in plain Node: `installWebGpuConstants()`. */
export interface MockDispatch {
  gridX: number;
  gridY: number;
  gridZ: number;
  /** The buffers bound at group 0 when this dispatch was encoded, in binding order. */
  buffers: object[];
}

export interface MockGpu {
  device: GPUDevice;
  dispatches: MockDispatch[];
  destroyedBuffers: Set<object>;
  createdBuffers: Set<{ usage: number }>;
  /** Every createBindGroup's entries, in order. */
  bindGroupsCreated: unknown[][];
  /** Every createComputePipeline descriptor, in order. */
  pipelinesCreated: unknown[];
  /** Every queue.writeBuffer, with a copy of the data written. */
  writtenBuffers: { buffer: object; offset: number; data: ArrayBuffer }[];
  submitCount: number;
}

export function createMockDevice(options: { timestampQuery?: boolean } = {}): MockGpu {
  const dispatches: MockDispatch[] = [];
  const destroyedBuffers = new Set<object>();
  const createdBuffers = new Set<{ usage: number }>();
  const pipelinesCreated: unknown[] = [];
  const bindGroupsCreated: unknown[][] = [];
  const writtenBuffers: MockGpu["writtenBuffers"] = [];
  let submitCount = 0;

  function fakeBuffer(size: number, usage = 0) {
    const buffer = {
      label: "",
      size,
      usage,
      mapAsync: async () => {},
      getMappedRange: (_offset = 0, length: number = size) => new ArrayBuffer(length),
      unmap: () => {},
      destroy: () => {
        destroyedBuffers.add(buffer);
      },
    };
    createdBuffers.add(buffer);
    return buffer;
  }

  function fakePass() {
    let buffers: object[] = [];
    return {
      setPipeline: () => {},
      setBindGroup: (index: number, group: { buffers?: object[] }) => {
        if (index === 0) buffers = group?.buffers ?? [];
      },
      dispatchWorkgroups: (gridX: number, gridY = 1, gridZ = 1) => {
        dispatches.push({ gridX, gridY, gridZ, buffers });
      },
      end: () => {},
    };
  }

  const device = {
    features: { has: (name: string) => (options.timestampQuery ?? false) && name === "timestamp-query" },
    limits: { minStorageBufferOffsetAlignment: 256, minUniformBufferOffsetAlignment: 256 },
    createBuffer: ({ size, usage = 0 }: { size: number; usage?: number }) => fakeBuffer(size, usage),
    createShaderModule: ({ code }: { code?: string } = {}) => ({ code, getCompilationInfo: async () => ({ messages: [] }) }),
    createComputePipeline: (descriptor: unknown = {}) => {
      pipelinesCreated.push(descriptor);
      return { getBindGroupLayout: () => ({}) };
    },
    createBindGroupLayout: (descriptor: unknown) => ({ descriptor }),
    createPipelineLayout: (descriptor: unknown) => ({ descriptor }),
    pushErrorScope: () => {},
    popErrorScope: async () => null,
    createQuerySet: () => ({ destroy: () => {} }),
    // Binding a buffer that's already been .destroy()'d is exactly the real WebGPU
    // "[Buffer] used in submit while destroyed" failure -- surface it as a hard error so
    // a test can assert against it.
    createBindGroup: ({ entries }: { entries?: Array<{ resource?: { buffer?: object } }> } = {}) => {
      bindGroupsCreated.push(entries ?? []);
      const buffers: object[] = [];
      for (const e of entries ?? []) {
        const buf = e?.resource?.buffer;
        if (!buf) continue;
        if (destroyedBuffers.has(buf)) {
          throw new Error("mock-gpu: bind group references a destroyed buffer (use-after-destroy)");
        }
        buffers.push(buf);
      }
      return { buffers };
    },
    createCommandEncoder: () => ({
      beginComputePass: () => fakePass(),
      copyBufferToBuffer: () => {},
      resolveQuerySet: () => {},
      finish: () => ({}),
    }),
    queue: {
      // Real writeBuffer takes an ArrayBuffer or any view over one; keep a fresh copy either
      // way so a test can inspect it with a plain DataView.
      writeBuffer: (buffer: object, offset: number, data: ArrayBuffer | ArrayBufferView) => {
        const copy = ArrayBuffer.isView(data)
          ? (data.buffer as ArrayBuffer).slice(data.byteOffset, data.byteOffset + data.byteLength)
          : data.slice(0);
        writtenBuffers.push({ buffer, offset, data: copy });
      },
      submit: () => {
        submitCount++;
      },
      onSubmittedWorkDone: async () => {},
    },
  };

  return {
    device: device as unknown as GPUDevice,
    dispatches,
    destroyedBuffers,
    createdBuffers,
    pipelinesCreated,
    bindGroupsCreated,
    writtenBuffers,
    get submitCount() {
      return submitCount;
    },
  } as MockGpu;
}

/** The WebGPU flag constants (GPUBufferUsage, GPUMapMode, GPUShaderStage) that plain Node
 * lacks, so code under test can build usages and layouts against the mock. Leaves any
 * already installed (e.g. by Dawn) alone. */
export function installWebGpuConstants(): void {
  const g = globalThis as Record<string, unknown>;
  g.GPUBufferUsage ??= {
    MAP_READ: 0x0001,
    MAP_WRITE: 0x0002,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    INDEX: 0x0010,
    VERTEX: 0x0020,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
    INDIRECT: 0x0100,
    QUERY_RESOLVE: 0x0200,
  };
  g.GPUMapMode ??= { READ: 0x0001, WRITE: 0x0002 };
  g.GPUShaderStage ??= { VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 };
}
