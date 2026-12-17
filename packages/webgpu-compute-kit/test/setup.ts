// Plain Node has no WebGPU globals; the production code references the browser-global
// GPUBufferUsage/GPUMapMode/GPUShaderStage enums directly, so unit tests need them.
import { installWebGpuConstants } from "../src/testing.js";

installWebGpuConstants();
