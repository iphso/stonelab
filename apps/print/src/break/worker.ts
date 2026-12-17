/// <reference lib="webworker" />
import { reconstruct, type Reconstruction } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakField, PLA_BREAK } from "@stonelab/physics/manufacturing/fdm/failure";
import { gcode, LAYER, PARTS } from "./parts.js";
import { segments } from "./segments.js";
import { SEG, type ToMain, type ToWorker } from "./protocol.js";
const post = (m: ToMain, t: Transferable[] = []) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m, t);
const slots: Reconstruction[] = [];
self.onmessage = (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  try {
    if (m.type === "build") slots[m.slot] = reconstruct(gcode(PARTS.find((p) => p.id === m.part)!, m.program), { h: LAYER * 1e-3, material: { name: "PLA", E: 3e9, nu: 0.35, density: 1240 } });
    const r = slots[m.slot]!, f = breakField(r.deposit, { ...PLA_BREAK, weld: m.weld }), seg = m.type === "build" ? segments(r, f) : null;
    const { rho: _, ...field } = f;
    post({ type: "built", slot: m.slot, ticket: m.ticket, field, seg, n: seg ? seg.length / SEG : 0, mass: r.mass * 1e3, minutes: r.duration / 60, unsupported: r.unsupported }, [f.mat.buffer, f.angle.buffer, f.phi.buffer, ...(seg ? [seg.buffer] : [])] as Transferable[]);
  } catch (e) { post({ type: "error", slot: m.slot, ticket: m.ticket, message: (e as Error).message }); }
};
