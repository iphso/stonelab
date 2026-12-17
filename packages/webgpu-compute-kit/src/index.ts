export {
  requestComputeDevice,
  isLikelyLowMemoryDevice,
  type ComputeDevice,
  type RequestComputeDeviceOptions,
  type RaisableLimit,
} from "./device.js";
export {
  createStorageBuffer,
  createUniformBuffer,
  uploadBufferSlice,
  uploadFloat32,
  uploadTyped,
  zeroBuffer,
  readBuffers,
  type BufferRead,
  type ReadFormat,
} from "./buffers.js";
export { ReadbackPool, StagedWrites } from "./staging.js";
export { Fft2D, fftSource, type FftOptions } from "./fft.js";
export { computeDispatchGrid, MAX_WORKGROUPS_PER_DIMENSION } from "./dispatch.js";
export {
  DEFAULT_BUFFER_POOL_DEPTH,
  DEFAULT_POOL_SIZE_THRESHOLD,
  createBufferPoolState,
  acquireGenerationSlot,
  releaseGenerationSlot,
  BufferPool,
  type BufferPoolState,
  type BufferPoolOptions,
} from "./pool.js";
export { PipelineCache, compilationErrors, type BindingResource, type KernelResource, type BoundKernel } from "./pipeline.js";
export {
  TimestampProfiler,
  PassSequence,
  groupByLabel,
  type PassSequenceTiming,
  type LabeledTiming,
  type GroupedTiming,
} from "./profiler.js";
export { uniformStruct, type UniformFieldType, type UniformStructLayout, type UniformValue } from "./uniforms.js";
export {
  GpuReduction,
  BoundReduction,
  reducePartialSource,
  reduceFinishSource,
  reduceGroupCount,
  REDUCE_WORKGROUP_SIZE,
  REDUCE_MAX_PARTIALS,
  type ReductionSpec,
  type ReduceCombine,
} from "./reduce.js";
export { atomicAddF32, HASH_WGSL } from "./wgsl.js";
export {
  GpuDigest,
  BoundDigest,
  digestBuffer,
  digestHost,
  digestHex,
  digestEquals,
  digestWord,
  digestCombine,
  digestPartialsHost,
  digestGroupCount,
  digestPartialSpec,
  digestFinishSpec,
  digestModule,
  pcgHash,
  DIGEST_WGSL,
  DIGEST_WORKGROUP_SIZE,
  DIGEST_MAX_PARTIALS,
  type Digest,
} from "./digest.js";
export {
  GpuFixedSum,
  BoundFixedSum,
  toFixed,
  fromFixed,
  roundHalfEven,
  defaultClampAbs,
  fixedCapacity,
  fixedPointWgsl,
  fixedPointModule,
  atomicAddFixed,
  fixedSumPartialSpec,
  fixedSumFinishSpec,
  fixedSumPartialSource,
  fixedSumGroupCount,
  fixedSumHost,
  fixedSumPartialsHost,
  FIXED_SUM_WORKGROUP_SIZE,
  FIXED_SUM_MAX_PARTIALS,
  type FixedPointOptions,
  type FixedSumSpec,
  type FixedSumInputs,
  type FixedSumPartialBindings,
} from "./fixed.js";
export {
  qlinearSpec,
  qconv2dSpec,
  qlutSpec,
  qlinearHost,
  qconv2dHost,
  quantModule,
  INT64_WGSL,
  INT8_PACK_WGSL,
  QLINEAR_PARAMS,
  QCONV_PARAMS,
  INT8_MIN,
  INT8_MAX,
  roundHalfAway,
  packInt8,
  unpackInt8,
  packRows,
  unpackRows,
  packActivationsNCHW,
  unpackActivationsNCHW,
  packConvWeights,
  quantizeWeightsPerChannel,
  calibrateActivationScale,
  quantizeActivations,
  dequantize,
  quantizeMultiplier,
  requantizeHost,
  requantParams,
  quantizeBias,
  activationLut,
  silu,
  siluLut,
  type QuantizedWeights,
  type Requant,
  type QuantKernelOptions,
  type QConvOptions,
  type QLinearHostInputs,
  type QConv2dHostInputs,
} from "./quant.js";
export { loadZipPack, float32FromBytes, PackError, type ZipPack, type PackSource } from "./pack.js";
export { perspective, lookAt, multiply, invert, type Mat4 } from "./render/mat4.js";
export {
  OrbitCamera,
  attachOrbitControls,
  capturePointer,
  type Vec3,
  type Ray,
  type CameraState,
  type OrbitControls,
  type OrbitControlsOptions,
} from "./render/camera.js";
export { configureCanvas, type CanvasTarget } from "./render/canvas.js";
export { unitCubeVertices } from "./render/geometry.js";
export {
  GridPoissonSolver,
  POISSON_SCALAR,
  CG_FUSION_MAX_CELLS,
  type GridPoissonOptions,
  type GridPoissonIO,
  type Preconditioner,
} from "./poisson.js";
export * as poissonReference from "./poisson-reference.js";
export { measureGpu, measureGpuSamples, measureGpuPaired, type MeasureGpuOptions, type MeasureGpuPairedOptions } from "./bench.js";
export {
  summarize,
  quantile,
  compareToBaseline,
  formatComparison,
  pairedRatio,
  formatPairedRatio,
  type PairedRatio,
  type PairedRatioOptions,
  type SampleStats,
  type ComparisonRow,
  type ComparisonStatus,
  type CompareOptions,
} from "./bench-stats.js";
export {
  PoissonBenchCase,
  benchmarkPoisson,
  type PoissonProblem,
  type PoissonBenchOptions,
  type PoissonBenchResult,
} from "./poisson-bench.js";
export { workgroupScanWgsl, blockScanSource } from "./scan.js";
export { Buckets, bucketListWgsl, bucketListModule, sortedPass, BUCKETS_ITEM_WORKGROUP, BUCKETS_SORT_STAGED, type BucketsOptions } from "./buckets.js";
export { linearIndirectArgsSource, runIndirect, INDIRECT_ARGS_BYTES } from "./indirect.js";
export {
  TileList,
  tileDims,
  tileWgsl,
  forEachListedTileWgsl,
  SPARSE_TILE,
  SPARSE_GROUPS,
  NO_CELL,
  type TileShape,
  type TileListOptions,
} from "./tiles.js";
export {
  defineKernel,
  kernelWgsl,
  kernelModule,
  Kernel,
  type KernelSpec,
  type BindingSpec,
  type BindingSpecs,
  type StorageBindingSpec,
  type UniformBindingSpec,
  type StorageAccess,
  type BoundSpecKernel,
  type KernelModule,
  type ModuleBindings,
} from "./kernel.js";
export {
  verifyKernel,
  randomFloat32,
  randomUint32,
  seededRandom,
  expectKernel,
  compareArrays,
  ulpDistance,
  type VerifyKernelOptions,
  type VerifyReport,
  type OutputReport,
  type Mismatch,
  type Tolerance,
  type HostArray,
  type HostBindings,
  type InputsFor,
  type Dispatch,
} from "./verify.js";
