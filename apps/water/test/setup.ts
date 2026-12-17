// Plain Node has no WebGPU globals (GPUBufferUsage, GPUMapMode, GPUShaderStage): the solvers
// reference them directly, as WebGPU code normally does.
import { installWebGpuConstants } from "webgpu-compute-kit/testing";

installWebGpuConstants();
