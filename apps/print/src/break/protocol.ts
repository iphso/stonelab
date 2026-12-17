import type { OrthoBreak } from "@stonelab/physics/solid/gpuFracture";
import type { Program } from "./parts.js";
export interface FieldMsg { nx: number; ny: number; nz: number; h: [number, number, number]; origin: [number, number, number]; mat: Int32Array; angle: Float32Array; phi: Float32Array; palette: OrthoBreak[]; density: number }
/** seg: vec4 p0 w, p1 h, r0 angle, r1 element; mm on the bed; r are offsets from the element's centre. */
export const SEG = 16;
export type ToWorker = { type: "build"; slot: number; ticket: number; part: string; program: Program; weld: number } | { type: "weld"; slot: number; ticket: number; weld: number };
export type ToMain = { type: "built"; slot: number; ticket: number; field: FieldMsg; seg: Float32Array | null; n: number; mass: number; minutes: number; unsupported: number } | { type: "error"; slot: number; ticket: number; message: string };
