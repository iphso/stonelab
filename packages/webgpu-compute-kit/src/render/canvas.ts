export interface CanvasTarget {
  context: GPUCanvasContext;
  format: GPUTextureFormat;
  canvas: HTMLCanvasElement;
  /** Matches the canvas's backing size to its CSS size times devicePixelRatio (capped at
   * `maxDevicePixelRatio`). Returns true if the size changed -- callers holding
   * size-dependent resources (depth textures, offscreen targets) rebuild them then. */
  resize(): boolean;
  get aspect(): number;
}

/** getContext("webgpu") + configure + a DPR-aware resize, which every project here
 * (Ember, kuma-bart's player, physicsDemo, horde-testbed) hand-rolled separately. */
export function configureCanvas(
  device: GPUDevice,
  canvas: HTMLCanvasElement,
  options: { alphaMode?: GPUCanvasAlphaMode; maxDevicePixelRatio?: number; format?: GPUTextureFormat } = {},
): CanvasTarget {
  const context = canvas.getContext("webgpu");
  if (!context) throw new Error('canvas.getContext("webgpu") returned null');
  const format = options.format ?? navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: options.alphaMode ?? "opaque" });
  const maxDpr = options.maxDevicePixelRatio ?? 2;

  return {
    context,
    format,
    canvas,
    resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
      const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
      const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width === width && canvas.height === height) return false;
      canvas.width = width;
      canvas.height = height;
      return true;
    },
    get aspect() {
      return canvas.width / Math.max(1, canvas.height);
    },
  };
}
