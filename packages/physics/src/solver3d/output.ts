// Run outputs in a layout the Python run store can ingest with numpy alone:
//
//   <run>/config.json    the fully resolved config (every default filled in) + solver/version info
//   <run>/outputs.json   scalar outputs (validation metrics, timings, memory) and small series
//   <run>/fields.npz     arrays, numpy.load-able: coordinates and fields (see `fieldArrays`)
//
// fields.npz is a plain (stored, uncompressed) zip of .npy v1.0 files, little-endian float32 or
// uint32, C order, named in the run store's 3D convention (docs/runstore.md): grid/cart/{x,y,z,xf,
// yf,zf}, state/* with shape (nz, ny, nx) -- index [k, j, i] -- and stats/* with shape (ny, nx) on
// grid/plane/{x,y}; outputs.json's fieldManifest gives each field's grid and location (run.ts).
// Both encoders are pure (no fs), so the browser can offer the same files for download.

import { zipSync } from "fflate";

type Arr = Float32Array | Uint32Array | Float64Array;

function npyDescr(a: Arr): string {
  if (a instanceof Float32Array) return "<f4";
  if (a instanceof Float64Array) return "<f8";
  return "<u4";
}

/** One .npy v1.0 file. */
export function encodeNpy(a: Arr, shape: readonly number[]): Uint8Array {
  const count = shape.reduce((p, s) => p * s, 1);
  if (count !== a.length) throw new Error(`encodeNpy: shape ${shape} holds ${count} values, the array ${a.length}`);
  const shp = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(", ")})`;
  let header = `{'descr': '${npyDescr(a)}', 'fortran_order': False, 'shape': ${shp}, }`;
  const pre = 10;
  const total = Math.ceil((pre + header.length + 1) / 64) * 64;
  header = header.padEnd(total - pre - 1, " ") + "\n";
  const out = new Uint8Array(total + a.byteLength);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0);
  const hl = header.length;
  out[8] = hl & 0xff;
  out[9] = hl >> 8;
  for (let i = 0; i < hl; i++) out[pre + i] = header.charCodeAt(i);
  out.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), total);
  return out;
}

export interface NpzEntry {
  data: Arr;
  shape: readonly number[];
}

export function encodeNpz(entries: Record<string, NpzEntry>): Uint8Array {
  const files: Record<string, [Uint8Array, { level: 0 }]> = {};
  for (const [name, e] of Object.entries(entries)) files[`${name}.npy`] = [encodeNpy(e.data, e.shape), { level: 0 }];
  return zipSync(files);
}
