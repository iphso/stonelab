// The kit's mock GPUDevice (webgpu-compute-kit/testing): it supports defineKernel's explicit
// layouts and error scopes, and records each dispatch's bound buffers and every writeBuffer.
export { createMockDevice, type MockGpu } from "webgpu-compute-kit/testing";
