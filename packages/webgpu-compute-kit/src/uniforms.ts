/** WGSL-layout-aware uniform struct packing.
 *
 * Every consumer of this package used to hand-pack its uniform structs: kuma-bart with a
 * flat-u32 `packParams` (correct only because its structs never mix alignments), Ember with
 * hard-coded DataView byte offsets and a float-index table in a comment. Both are one field
 * reorder away from a silent layout mismatch -- WGSL doesn't validate the bytes it's given,
 * a wrong offset just reads the wrong number. This module computes offsets from the same
 * rules the WGSL spec uses (https://www.w3.org/TR/WGSL/#alignment-and-size), so a struct is
 * declared once, in declaration order, and packing can't drift from it.
 *
 * Supported member types are the ones uniform structs in practice use: 4-byte scalars,
 * vec2/3/4 of those, and mat4x4<f32>. Arrays are deliberately unsupported -- in the uniform
 * address space their element stride must be a multiple of 16, which is its own foot-gun
 * (an `array<f32, N>` uniform is invalid WGSL); put array data in a storage buffer. */

export type ScalarType = "f32" | "u32" | "i32";
export type UniformFieldType =
  | ScalarType
  | "vec2f" | "vec2u" | "vec2i"
  | "vec3f" | "vec3u" | "vec3i"
  | "vec4f" | "vec4u" | "vec4i"
  | "mat4x4f";

interface TypeInfo {
  align: number;
  size: number;
  components: number;
  scalar: ScalarType;
}

const TYPE_INFO: Record<UniformFieldType, TypeInfo> = {
  f32: { align: 4, size: 4, components: 1, scalar: "f32" },
  u32: { align: 4, size: 4, components: 1, scalar: "u32" },
  i32: { align: 4, size: 4, components: 1, scalar: "i32" },
  vec2f: { align: 8, size: 8, components: 2, scalar: "f32" },
  vec2u: { align: 8, size: 8, components: 2, scalar: "u32" },
  vec2i: { align: 8, size: 8, components: 2, scalar: "i32" },
  // vec3 is the classic trap: 16-byte aligned but only 12 bytes wide, so a following
  // 4-byte scalar packs into its trailing slot rather than starting a new 16-byte row.
  vec3f: { align: 16, size: 12, components: 3, scalar: "f32" },
  vec3u: { align: 16, size: 12, components: 3, scalar: "u32" },
  vec3i: { align: 16, size: 12, components: 3, scalar: "i32" },
  vec4f: { align: 16, size: 16, components: 4, scalar: "f32" },
  vec4u: { align: 16, size: 16, components: 4, scalar: "u32" },
  vec4i: { align: 16, size: 16, components: 4, scalar: "i32" },
  mat4x4f: { align: 16, size: 64, components: 16, scalar: "f32" },
};

export type UniformValue = number | ArrayLike<number>;

export interface UniformStructLayout<K extends string> {
  /** Total byte size, rounded up to a multiple of 16 (uniform bindings must be; it's also
   * the struct's own alignment whenever it has any vec3/vec4/mat member). */
  readonly byteSize: number;
  readonly offsets: Readonly<Record<K, number>>;
  /** Packs `values` into a fresh ArrayBuffer. Every declared field must be present --
   * a missing one throws, rather than silently writing 0 (or NaN, which is what
   * `setFloat32(offset, undefined)` produces: a real kuma-bart bug, see its ops/norm.ts). */
  pack(values: Readonly<Record<K, UniformValue>>): ArrayBuffer;
  /** Like `pack`, but writes into a caller-owned buffer (e.g. reused every frame). */
  packInto(target: ArrayBuffer, values: Readonly<Record<K, UniformValue>>): void;
  /** The fields, in declaration order. */
  readonly fields: readonly (readonly [K, UniformFieldType])[];
  /** Every field zero (vectors and matrices as zero arrays): a base to spread overrides onto,
   * e.g. a test's `{ ...PARAMS.zeroValues(), dims: [8, 8, 8] }`. */
  zeroValues(): Record<K, UniformValue>;
  /** The matching WGSL `struct` declaration, generated from the same field list -- prepend
   * it to a shader instead of hand-writing the struct, so the TS packing and the WGSL
   * layout have one source of truth. (`vec3f`, `mat4x4f`, ... are WGSL's predeclared
   * type aliases, so the names carry over verbatim.) */
  wgsl(structName: string): string;
}

function roundUp(value: number, multiple: number): number {
  return Math.ceil(value / multiple) * multiple;
}

/** Declares a uniform struct as an ordered list of `[name, type]` pairs, matching the WGSL
 * `struct` declaration order exactly. */
export function uniformStruct<K extends string>(
  fields: readonly (readonly [K, UniformFieldType])[],
): UniformStructLayout<K> {
  const offsets = {} as Record<K, number>;
  let cursor = 0;
  let structAlign = 4;
  for (const [name, type] of fields) {
    if (name in offsets) throw new Error(`uniformStruct: duplicate field "${name}"`);
    const info = TYPE_INFO[type];
    cursor = roundUp(cursor, info.align);
    offsets[name] = cursor;
    cursor += info.size;
    structAlign = Math.max(structAlign, info.align);
  }
  const byteSize = Math.max(16, roundUp(roundUp(cursor, structAlign), 16));

  function packInto(target: ArrayBuffer, values: Readonly<Record<K, UniformValue>>): void {
    if (target.byteLength < byteSize) {
      throw new Error(`uniformStruct: target is ${target.byteLength} bytes, struct needs ${byteSize}`);
    }
    const view = new DataView(target);
    for (const [name, type] of fields) {
      const value = values[name];
      if (value === undefined) throw new Error(`uniformStruct: missing value for field "${name}"`);
      const info = TYPE_INFO[type];
      const components: ArrayLike<number> = typeof value === "number" ? [value] : value;
      if (components.length !== info.components) {
        throw new Error(
          `uniformStruct: field "${name}" (${type}) needs ${info.components} component(s), got ${components.length}`,
        );
      }
      const base = offsets[name];
      for (let c = 0; c < info.components; c++) {
        const x = components[c]!;
        if (!Number.isFinite(x) && info.scalar !== "f32") {
          throw new Error(`uniformStruct: field "${name}" has non-finite integer value ${x}`);
        }
        const at = base + c * 4;
        if (info.scalar === "f32") view.setFloat32(at, x, true);
        else if (info.scalar === "u32") view.setUint32(at, x, true);
        else view.setInt32(at, x, true);
      }
    }
  }

  return {
    byteSize,
    offsets,
    pack(values) {
      const buffer = new ArrayBuffer(byteSize);
      packInto(buffer, values);
      return buffer;
    },
    packInto,
    fields,
    zeroValues() {
      const values = {} as Record<K, UniformValue>;
      for (const [name, type] of fields) values[name] = TYPE_INFO[type].components === 1 ? 0 : new Array<number>(TYPE_INFO[type].components).fill(0);
      return values;
    },
    wgsl(structName) {
      return `struct ${structName} {\n${fields.map(([name, type]) => `  ${name}: ${type},`).join("\n")}\n}\n`;
    },
  };
}
