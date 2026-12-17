/** Instantiating the kernel module. One instance per thread (worker), cached:
 * every worker of a pool loads its own -- linear memory is never shared (pages
 * that are not cross-origin isolated have no SharedArrayBuffer).
 *
 * loadKernelsSync() compiles on the calling thread: fine in workers and Node,
 * refused by Chrome on a page's main thread for modules over 8 MB (this one is
 * ~30 kB, but prefer loadKernels() on a main thread anyway). */

import { KERNELS_WASM_BASE64, KERNELS_WASM_SHA } from "./kernels.wasm";

export const KERNELS_ABI = 12;

export interface KernelExports {
  memory: WebAssembly.Memory;
  wck_abi(): number;
  wck_alloc(size: number, align: number): number;
  wck_free(ptr: number, size: number, align: number): void;
  wck_lu_front(f: number, m: number, k: number, perm: number, tiny: number): number;
  wck_scatter_add(f: number, off: number, v: number, n: number): void;
  wck_extend_add(f: number, m: number, c: number, map: number, mc: number): void;
  wck_front_pack(f: number, m: number, k: number, out: number, schur: number): void;
  wck_mf_new(nn: number, n: number, m: number, k: number, entPtr: number, entOff: number, childPtr: number, child: number,
             mapPtr: number, maps: number, varPtr: number, vars: number): number;
  wck_mf_free(h: number): void;
  wck_mf_factor_size(h: number): number;
  wck_mf_perm_size(h: number): number;
  wck_mf_f_off(h: number, x: number): number;
  wck_mf_k_off(h: number, x: number): number;
  wck_mf_fail_col(h: number): number;
  wck_mf_factor_range(h: number, a: number, b: number, vals: number, tiny: number, buf: number, perm: number): number;
  wck_mf_put_contrib(h: number, x: number, c: number, len: number): void;
  wck_mf_contrib_len(h: number, x: number): number;
  wck_mf_take_contrib(h: number, x: number, out: number): void;
  wck_mf_clear(h: number): void;
  wck_mf_solve(h: number, buf: number, perm: number, y: number): void;
  wck_mf_n(h: number): number;
}

export interface Kernels {
  readonly exports: KernelExports;
  readonly sha: string;
}

let cached: Kernels | null = null;
let module_: WebAssembly.Module | null = null;

function bytes(): Uint8Array {
  if (typeof atob === "function") {
    const s = atob(KERNELS_WASM_BASE64), b = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
    return b;
  }
  return new Uint8Array((globalThis as any).Buffer.from(KERNELS_WASM_BASE64, "base64"));
}

/** Does this engine run the kernels (WebAssembly with simd128)? */
export function kernelsSupported(): boolean {
  try { return typeof WebAssembly === "object" && WebAssembly.validate(bytes() as BufferSource); } catch { return false; }
}

function wrap(inst: WebAssembly.Instance): Kernels {
  const ex = inst.exports as unknown as KernelExports;
  const abi = ex.wck_abi();
  if (abi !== KERNELS_ABI) throw new Error(`wasm-compute-kit: kernel ABI ${abi}, loader expects ${KERNELS_ABI} (rebuild: scripts/build.sh)`);
  return { exports: ex, sha: KERNELS_WASM_SHA };
}

/** The kernels, compiled and instantiated synchronously (workers, Node). */
export function loadKernelsSync(): Kernels {
  if (cached) return cached;
  module_ ??= new WebAssembly.Module(bytes() as BufferSource);
  cached = wrap(new WebAssembly.Instance(module_, {}));
  return cached;
}

/** The kernels, compiled off-thread where the engine can. */
export async function loadKernels(): Promise<Kernels> {
  if (cached) return cached;
  module_ ??= await WebAssembly.compile(bytes() as BufferSource);
  cached ??= wrap(await WebAssembly.instantiate(module_, {}));
  return cached;
}
