// Triangle-mesh file readers shared by the solvers: OBJ, STL (binary or ASCII) and binary glTF.
// Positions are returned as written in the file (no unit conversion, no recentring).

export interface Mesh {
  positions: Float32Array;
  indices: Uint32Array;
}

/** Wavefront OBJ: v and f lines (polygons fanned, negative indices, v/vt/vn forms). */
export function parseObj(text: string): Mesh {
  const pos: number[] = [], idx: number[] = [];
  for (const line of text.split("\n")) {
    const t = line.trim().split(/\s+/);
    if (t[0] === "v") pos.push(Number(t[1]), Number(t[2]), Number(t[3]));
    else if (t[0] === "f") {
      const vs = t.slice(1).map((s) => { const i = parseInt(s.split("/")[0]!, 10); return i < 0 ? pos.length / 3 + i : i - 1; });
      for (let k = 1; k + 1 < vs.length; k++) idx.push(vs[0]!, vs[k]!, vs[k + 1]!);
    }
  }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx) };
}

/** STL, binary or ASCII (vertices not shared). */
export function parseStl(buf: ArrayBuffer): Mesh {
  const dv = new DataView(buf);
  const n = buf.byteLength >= 84 ? dv.getUint32(80, true) : 0;
  if (buf.byteLength === 84 + n * 50) {
    const pos = new Float32Array(n * 9);
    for (let t = 0; t < n; t++) for (let k = 0; k < 9; k++) pos[t * 9 + k] = dv.getFloat32(84 + t * 50 + 12 + k * 4, true);
    return { positions: pos, indices: Uint32Array.from({ length: n * 3 }, (_, i) => i) };
  }
  const pos: number[] = [];
  for (const m of new TextDecoder().decode(buf).matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/g)) pos.push(Number(m[1]), Number(m[2]), Number(m[3]));
  return { positions: new Float32Array(pos), indices: Uint32Array.from({ length: pos.length / 3 }, (_, i) => i) };
}

/** Binary glTF: every mesh primitive's POSITION + indices, with node transforms applied. */
export function parseGlb(buf: ArrayBuffer): Mesh {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error("not a GLB file");
  const jsonLen = dv.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
  const binStart = 20 + jsonLen + 8;
  const accessor = (i: number): { data: Float32Array | Uint32Array; comps: number } => {
    const a = json.accessors[i], v = json.bufferViews[a.bufferView];
    const comps = ({ SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 } as Record<string, number>)[a.type]!;
    const off = binStart + (v.byteOffset ?? 0) + (a.byteOffset ?? 0), stride = v.byteStride ?? 0;
    const count = a.count * comps;
    const read = (k: number): number => {
      const e = Math.floor(k / comps), c = k % comps;
      if (a.componentType === 5126) return dv.getFloat32(off + e * (stride || comps * 4) + c * 4, true);
      if (a.componentType === 5125) return dv.getUint32(off + e * (stride || comps * 4) + c * 4, true);
      if (a.componentType === 5123) return dv.getUint16(off + e * (stride || comps * 2) + c * 2, true);
      return dv.getUint8(off + e * (stride || comps) + c);
    };
    const out = a.componentType === 5126 ? new Float32Array(count) : new Uint32Array(count);
    for (let k = 0; k < count; k++) out[k] = read(k);
    return { data: out, comps };
  };
  const pos: number[] = [], idx: number[] = [];
  const mul = (a: number[], b: number[]) => { const o = new Array(16).fill(0); for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r]! * b[c * 4 + k]!; return o; };
  const local = (n: { matrix?: number[]; translation?: number[]; rotation?: number[]; scale?: number[] }) => {
    if (n.matrix) return n.matrix;
    const [x, y, z, w] = n.rotation ?? [0, 0, 0, 1], [sx, sy, sz] = n.scale ?? [1, 1, 1], t = n.translation ?? [0, 0, 0];
    return [
      (1 - 2 * (y! * y! + z! * z!)) * sx!, 2 * (x! * y! + z! * w!) * sx!, 2 * (x! * z! - y! * w!) * sx!, 0,
      2 * (x! * y! - z! * w!) * sy!, (1 - 2 * (x! * x! + z! * z!)) * sy!, 2 * (y! * z! + x! * w!) * sy!, 0,
      2 * (x! * z! + y! * w!) * sz!, 2 * (y! * z! - x! * w!) * sz!, (1 - 2 * (x! * x! + y! * y!)) * sz!, 0,
      t[0]!, t[1]!, t[2]!, 1,
    ];
  };
  const visit = (ni: number, parent: number[]) => {
    const node = json.nodes[ni], m = mul(parent, local(node));
    if (node.mesh !== undefined) {
      for (const prim of json.meshes[node.mesh].primitives) {
        if ((prim.mode ?? 4) !== 4 || prim.attributes.POSITION === undefined) continue;
        const p = accessor(prim.attributes.POSITION).data, base = pos.length / 3;
        for (let i = 0; i < p.length; i += 3) {
          for (let r = 0; r < 3; r++) pos.push(m[r]! * p[i]! + m[4 + r]! * p[i + 1]! + m[8 + r]! * p[i + 2]! + m[12 + r]!);
        }
        if (prim.indices !== undefined) for (const i of accessor(prim.indices).data) idx.push(base + i);
        else for (let i = 0; i < p.length / 3; i++) idx.push(base + i);
      }
    }
    for (const c of node.children ?? []) visit(c, m);
  };
  const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const roots: number[] = json.scenes?.[json.scene ?? 0]?.nodes ?? json.nodes.map((_: unknown, i: number) => i);
  for (const r of roots) visit(r, I);
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx) };
}

export function parseMeshFile(name: string, buf: ArrayBuffer): Mesh {
  const ext = name.toLowerCase().split(".").pop();
  if (ext === "obj") return parseObj(new TextDecoder().decode(buf));
  if (ext === "stl") return parseStl(buf);
  if (ext === "glb") return parseGlb(buf);
  throw new Error(`unsupported mesh format .${ext} (OBJ, STL, GLB)`);
}

/** Binary STL of a mesh (normals written as zero; readers recompute them from the winding). */
export function writeStl(m: Mesh): ArrayBuffer {
  const nt = m.indices.length / 3, buf = new ArrayBuffer(84 + 50 * nt), dv = new DataView(buf);
  dv.setUint32(80, nt, true);
  for (let t = 0; t < nt; t++)
    for (let v = 0; v < 3; v++) for (let a = 0; a < 3; a++) dv.setFloat32(84 + 50 * t + 12 + 12 * v + 4 * a, m.positions[3 * m.indices[3 * t + v]! + a]!, true);
  return buf;
}
