/// <reference lib="webworker" />
import type { Reconstruction } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakField } from "@stonelab/physics/manufacturing/fdm/failure";
import type { Program } from "../break/parts.js";
import { SEG, type FieldMsg } from "../break/protocol.js";
import { segments } from "../break/segments.js";
import { field, part, setBox, type Case } from "./cases.js";
import { PLA_DESIGN, printed, weigh } from "./evaluate.js";
export type ToWorker = { type: "print"; slot: number; ticket: number; kase: Case; rho: Float32Array; program: Program; weld: number; /** fixed level, else found for `grams` */ iso: number | null; grams: number } | { type: "weld"; slot: number; ticket: number; weld: number };
export type ToMain = { type: "built"; slot: number; ticket: number; field: FieldMsg; seg: Float32Array | null; n: number; iso: number; mass: number; minutes: number; unsupported: number } | { type: "error"; slot: number; ticket: number; message: string };
const post = (m: ToMain, t: Transferable[] = []) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m, t), slots: { r: Reconstruction; iso: number }[] = [];
self.onmessage = (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  try {
    if (m.type === "print") { setBox(m.kase.size ?? [100, 50, 15]); const k = m.kase, F = field(m.rho), make = (iso: number) => part(k, F, iso); if (m.iso !== null) slots[m.slot] = { r: printed(make(m.iso), m.program), iso: m.iso }; else { const w = weigh(make, m.program, m.grams, 0.01, 0.53); slots[m.slot] = { r: w.r, iso: w.iso }; } }
    const { r, iso } = slots[m.slot]!, f = breakField(r.deposit, { ...PLA_DESIGN, weld: m.weld }), seg = m.type === "print" ? segments(r, f) : null, { rho: _, ...fm } = f;
    post({ type: "built", slot: m.slot, ticket: m.ticket, field: fm, seg, n: seg ? seg.length / SEG : 0, iso, mass: r.mass * 1e3, minutes: r.duration / 60, unsupported: r.unsupported }, [f.mat.buffer, f.angle.buffer, f.phi.buffer, ...(seg ? [seg.buffer] : [])] as Transferable[]);
  } catch (e) { post({ type: "error", slot: m.slot, ticket: m.ticket, message: (e as Error).message }); }
};
