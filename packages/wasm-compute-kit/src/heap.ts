/** Linear memory from the TS side: allocations (the module's own allocator)
 * and typed views that survive memory growth -- a grow detaches every view
 * made before it, so views are always taken fresh from the Heap after the
 * last call that may allocate. */

import type { Kernels } from "./loader";

export class Heap {
  private readonly k: Kernels;
  private buf: ArrayBuffer | null = null;
  private f64_ = new Float64Array(0);
  private i32_ = new Int32Array(0);

  constructor(k: Kernels) { this.k = k; }

  /** Float64 view of all of memory (index = byte offset / 8). */
  get f64(): Float64Array { this.refresh(); return this.f64_; }
  /** Int32 view of all of memory (index = byte offset / 4). */
  get i32(): Int32Array { this.refresh(); return this.i32_; }

  private refresh(): void {
    const b = this.k.exports.memory.buffer;
    if (b !== this.buf) { this.buf = b; this.f64_ = new Float64Array(b); this.i32_ = new Int32Array(b); }
  }

  alloc(bytes: number, align = 16): number {
    const p = this.k.exports.wck_alloc(bytes, align);
    if (!p) throw new Error(`wasm-compute-kit: out of memory allocating ${bytes} bytes`);
    return p;
  }
  free(ptr: number, bytes: number, align = 16): void { this.k.exports.wck_free(ptr, bytes, align); }
}

/** A growable scratch block carved into named regions per call -- one
 * allocation reused across calls (factoring thousands of fronts allocates once). */
export class Scratch {
  private readonly heap: Heap;
  private ptr = 0;
  private cap = 0;
  private used = 0;

  constructor(heap: Heap) { this.heap = heap; }

  /** Start a layout needing up to `bytes` in total; grows (reallocates) if needed. Invalidates earlier regions. */
  begin(bytes: number): void {
    bytes = (bytes + 15) & ~15;               // take() rounds every region up to 16
    if (bytes > this.cap) {
      if (this.cap) this.heap.free(this.ptr, this.cap);
      this.cap = Math.max(bytes, Math.ceil(this.cap * 1.5), 1 << 16);
      this.ptr = this.heap.alloc(this.cap);
    }
    this.used = 0;
  }
  /** Next region of `bytes` (16-byte aligned) within the current layout. */
  take(bytes: number): number {
    const p = this.ptr + this.used;
    this.used += (bytes + 15) & ~15;
    if (this.used > this.cap) throw new Error("wasm-compute-kit: Scratch.take past begin()'s size");
    return p;
  }
  /** Bytes a layout of these region sizes needs. */
  static size(...bytes: number[]): number { return bytes.reduce((s, b) => s + ((b + 15) & ~15), 0); }
}
