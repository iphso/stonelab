import { unzipSync } from "fflate";

/** A zip "pack": `manifest.json` plus arbitrary named binary entries. kuma's `.iph`,
 * StoneLab's `.heatpack`, and physicsDemo's iph loader all implemented this same
 * fetch -> unzip -> parse-manifest -> check-format sequence separately; format-specific
 * interpretation of the entries stays with each caller. */
export interface ZipPack<M> {
  manifest: M;
  files: Record<string, Uint8Array>;
}

export class PackError extends Error {}

export type PackSource = string | Response | ArrayBuffer | Uint8Array;

async function toBytes(source: PackSource, what: string): Promise<Uint8Array> {
  if (typeof source === "string") {
    const res = await fetch(source);
    if (!res.ok) throw new PackError(`Failed to fetch ${what} from "${source}": ${res.status} ${res.statusText}`);
    return new Uint8Array(await res.arrayBuffer());
  }
  if (source instanceof Response) {
    if (!source.ok) throw new PackError(`Failed to fetch ${what}: ${source.status} ${source.statusText}`);
    return new Uint8Array(await source.arrayBuffer());
  }
  return source instanceof Uint8Array ? source : new Uint8Array(source);
}

/** Fetches (if given a URL) and unzips a pack, parses `manifest.json`, and -- when
 * `expectedFormat` is given -- checks the manifest's `format` field against it. */
export async function loadZipPack<M extends { format?: string }>(
  source: PackSource,
  options: { expectedFormat?: string; what?: string } = {},
): Promise<ZipPack<M>> {
  const what = options.what ?? "pack";
  const bytes = await toBytes(source, what);
  let files: Record<string, Uint8Array>;
  try {
    files = unzipSync(bytes);
  } catch (err) {
    throw new PackError(`Failed to unzip ${what}: ${(err as Error).message}`);
  }
  const manifestBytes = files["manifest.json"];
  if (!manifestBytes) throw new PackError(`${what} is missing "manifest.json"`);
  const manifest = JSON.parse(new TextDecoder().decode(manifestBytes)) as M;
  if (options.expectedFormat !== undefined && manifest.format !== options.expectedFormat) {
    throw new PackError(`Unrecognized ${what} format "${manifest.format}" (expected "${options.expectedFormat}")`);
  }
  return { manifest, files };
}

/** Copies raw little-endian f32 bytes into a fresh, 4-byte-aligned Float32Array. fflate's
 * output entries are views into a shared decode buffer at arbitrary offsets, so aliasing
 * them directly as Float32Array throws (or, worse, reads misaligned garbage). */
export function float32FromBytes(raw: Uint8Array): Float32Array {
  if (raw.byteLength % 4 !== 0) throw new PackError(`f32 entry has ${raw.byteLength} bytes, not a multiple of 4`);
  const floats = new Float32Array(raw.byteLength / 4);
  new Uint8Array(floats.buffer).set(raw);
  return floats;
}
