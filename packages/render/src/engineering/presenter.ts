// Where a frame ends up: the WebGPU canvas (normal), or -- in capture mode -- an
// off-screen texture read back into a 2D canvas each frame. Headless Chrome on
// SwiftShader cannot create a WebGPU canvas swap chain ("Could not find
// SharedImageBackingFactory ... WebgpuSwapChainTexture", then the device is
// destroyed), so automated screenshots of any viewer use capture mode instead of a
// visible browser window.

import { configureCanvas } from "webgpu-compute-kit";

export interface Presenter {
  readonly format: GPUTextureFormat;
  readonly capture: boolean;
  /** Matches the backing size to CSS size x DPR; true if it changed. */
  resize(): boolean;
  /** The view to render this frame's final colour into. */
  currentView(): GPUTextureView;
  /** Call after recording the frame (capture mode copies it out), before submit.
   * False if this frame will not reach the screen (a readback is still in flight):
   * an on-demand renderer should then draw again next frame. */
  finish(enc: GPUCommandEncoder): boolean;
  /** Call after submit (capture mode maps and blits; one readback in flight). */
  afterSubmit(): void;
  /** Call on frames that render nothing: keeps a pending readback moving (headless Chrome
   * only resolves mapAsync while the queue sees work). */
  idle(): void;
}

export function createPresenter(device: GPUDevice, canvas: HTMLCanvasElement, options: { capture?: boolean; maxDevicePixelRatio?: number } = {}): Presenter {
  const maxDpr = options.maxDevicePixelRatio ?? 2;
  if (!options.capture) {
    const t = configureCanvas(device, canvas, { maxDevicePixelRatio: maxDpr });
    return {
      format: t.format, capture: false,
      resize: () => t.resize(),
      currentView: () => t.context.getCurrentTexture().createView(),
      finish: () => true,
      afterSubmit: () => {},
      idle: () => {},
    };
  }
  const ctx2d = canvas.getContext("2d")!;
  const format: GPUTextureFormat = "rgba8unorm";
  let tex: GPUTexture | null = null;
  let buf: GPUBuffer | null = null;
  let bpr = 0;
  let busy = false;
  let copied = false;
  const alloc = () => {
    tex?.destroy();
    buf?.destroy();
    tex = device.createTexture({ size: [canvas.width, canvas.height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    bpr = Math.ceil((canvas.width * 4) / 256) * 256;
    buf = device.createBuffer({ size: bpr * canvas.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  };
  return {
    format, capture: true,
    resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
      const w = Math.max(1, Math.floor(canvas.clientWidth * dpr)), h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      if (tex && canvas.width === w && canvas.height === h) return false;
      if (busy) return false; // the buffer is mapped; resize next frame
      canvas.width = w;
      canvas.height = h;
      alloc();
      return true;
    },
    currentView: () => tex!.createView(),
    finish(enc) {
      copied = false;
      if (busy || !tex || !buf) return false;
      enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: bpr }, [tex.width, tex.height]);
      copied = true;
      return true;
    },
    idle() {
      if (busy) device.queue.submit([device.createCommandEncoder().finish()]);
    },
    afterSubmit() {
      if (!copied || !buf || !tex) return;
      busy = true;
      const b = buf, w = tex.width, h = tex.height, stride = bpr;
      void b.mapAsync(GPUMapMode.READ).then(() => {
        const src = new Uint8Array(b.getMappedRange());
        const img = ctx2d.createImageData(w, h);
        for (let y = 0; y < h; y++) img.data.set(src.subarray(y * stride, y * stride + w * 4), y * w * 4);
        b.unmap();
        ctx2d.putImageData(img, 0, 0);
        busy = false;
      }, () => (busy = false));
    },
  };
}
