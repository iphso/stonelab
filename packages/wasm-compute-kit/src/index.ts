/** wasm-compute-kit: CPU kernels in WebAssembly (SIMD) for the work WebGPU is the
 * wrong tool for -- direct sparse factorizations, small dense blocks, branchy
 * per-particle loops -- with the same contract as webgpu-compute-kit's kernels:
 * each one verified against a plain-TS reference, here bitwise. */
export { type KernelExports, type Kernels, KERNELS_ABI, kernelsSupported, loadKernels, loadKernelsSync } from "./loader";
export { Heap, Scratch } from "./heap";
export { type FrontChild, FrontFactor, NoPivotError } from "./frontal";
export { type FrontalTree, Multifrontal } from "./multifrontal";
export { frontFactorReference, LU_NB, luFrontReference } from "./reference";
export { KERNELS_WASM_SHA } from "./kernels.wasm";
