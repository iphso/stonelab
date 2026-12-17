/** A unit cube ([0,1]^3), as 12 non-indexed triangles (36 vertices, position
 * only). Each face's 4 corners are generated from a normal and two tangent axes
 * `u`, `v` chosen so `u x v == normal` -- that cross-product relationship is what
 * guarantees every face winds counter-clockwise *as seen from outside* the cube,
 * which is what makes `cullMode: "back"` (renderer.ts) keep exactly the
 * camera-facing faces (the volume raymarch's ray entry points) regardless of
 * which face that happens to be for a given camera position. */
export function unitCubeVertices(): Float32Array {
  type Vec3 = readonly [number, number, number];
  const faces: { normal: Vec3; u: Vec3; v: Vec3 }[] = [
    { normal: [1, 0, 0], u: [0, 1, 0], v: [0, 0, 1] },
    { normal: [-1, 0, 0], u: [0, 0, 1], v: [0, 1, 0] },
    { normal: [0, 1, 0], u: [0, 0, 1], v: [1, 0, 0] },
    { normal: [0, -1, 0], u: [1, 0, 0], v: [0, 0, 1] },
    { normal: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0] },
    { normal: [0, 0, -1], u: [0, 1, 0], v: [1, 0, 0] },
  ];

  const out: number[] = [];
  for (const { normal, u, v } of faces) {
    const center: Vec3 = [0.5 + 0.5 * normal[0], 0.5 + 0.5 * normal[1], 0.5 + 0.5 * normal[2]];
    const corner = (su: number, sv: number): Vec3 => [
      center[0] + 0.5 * su * u[0] + 0.5 * sv * v[0],
      center[1] + 0.5 * su * u[1] + 0.5 * sv * v[1],
      center[2] + 0.5 * su * u[2] + 0.5 * sv * v[2],
    ];
    const p0 = corner(-1, -1);
    const p1 = corner(1, -1);
    const p2 = corner(1, 1);
    const p3 = corner(-1, 1);
    out.push(...p0, ...p1, ...p2, ...p0, ...p2, ...p3);
  }
  return new Float32Array(out);
}
