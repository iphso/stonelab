// Volume raymarch over the live temperature buffer -- ports the "disturbance
// from ambient" color-blend idea from StoneLab's WebGL2 viewer (heat3d_volume.py,
// see the vertex shader documented in CLAUDE_CONTEXT.md): ambient sits at
// `restValue`, wherever that falls in [minValue, maxValue]; a sample's opacity
// and color-blend fraction are driven by how far it's *displaced from ambient*,
// not by its raw value -- so a field that oscillates symmetrically around
// ambient (like this one) reads as "nothing happening" at rest instead of a
// misleading mid-palette tint.
//
// Ray entry points come from rasterizing the box's own near (camera-facing)
// faces (see geometry.ts + renderer.ts's `cullMode: "back"`) -- objectPos is the
// interpolated position where the ray enters the volume, so this shader only
// needs to march *forward* until it exits the box, not reconstruct a ray from
// screen space.
//
// The box is the unit cube scaled to `extent` (the grid's physical proportions,
// largest side 1) about its centre (0.5, 0.5, 0.5); extent (1, 1, 1) is the cube.
//
// `palette` 0 is the diverging look above (cold blue, hot yellow, ambient faintly visible:
// `haze` is the opacity per sample at rest), for fields that swing both ways. 2 is
// incandescence: what the eye would see of a hot body's own thermal emission -- the value is a
// temperature (+ kelvinOffset to make it Kelvin), its colour and luminance come from Planck's
// law through the CIE observer (post/blackbody.ts's table), scaled by `exposure` and compressed
// by `gamma` (1 is physical). Below ~800 K it is black, as it is to the eye. 1 is for one-sided heating with
// ambient everywhere: a blackbody-like ramp, and ambient fully clear, so a volume
// that is active in every cell (a microwave cavity) shows its hot core instead of
// a fog of ambient samples.

struct Uniforms {
  viewProj: mat4x4<f32>,
  cameraPos: vec3<f32>,
  stepCount: f32,
  gridDims: vec3<f32>,
  restValue: f32,
  minValue: f32,
  maxValue: f32,
  palette: f32,
  extent: vec3<f32>,
  haze: f32,
  exposure: f32,
  gamma: f32,
  kelvinOffset: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> temperature: array<f32>;
// "active" is a reserved WGSL keyword -- can't be used as an identifier.
@group(0) @binding(2) var<storage, read> activeMask: array<f32>;
@group(0) @binding(3) var<storage, read> material: array<f32>;
// blackbodyLut(): 256 entries over 600..6000 K, rgb chromaticity (max 1) + log2 luminance vs 1500 K
@group(0) @binding(4) var<storage, read> blackbody: array<vec4<f32>>;

struct VertexOutput {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) objectPos: vec3<f32>,
};

fn boxLo() -> vec3<f32> {
  return vec3<f32>(0.5) - 0.5 * uniforms.extent;
}

fn boxPoint(unitPos: vec3<f32>) -> vec3<f32> {
  return boxLo() + unitPos * uniforms.extent;
}

@vertex
fn vertexMain(@location(0) position: vec3<f32>) -> VertexOutput {
  var out: VertexOutput;
  let p = boxPoint(position);
  out.clipPosition = uniforms.viewProj * vec4<f32>(p, 1.0);
  out.objectPos = p;
  return out;
}

// The box's 12 edges (renderer.ts's outline, a line-list over the same unit-cube corners).
@vertex
fn outlineVertex(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
  return uniforms.viewProj * vec4<f32>(boxPoint(position), 1.0);
}

@fragment
fn outlineFragment() -> @location(0) vec4<f32> {
  return vec4<f32>(0.62, 0.64, 0.70, 1.0) * 0.45;
}

// p in box space -> the cell it falls in
fn sampleIndex(p: vec3<f32>) -> u32 {
  let q = (p - boxLo()) / uniforms.extent;
  let gx = min(u32(max(q.x, 0.0) * uniforms.gridDims.x), u32(uniforms.gridDims.x) - 1u);
  let gy = min(u32(max(q.y, 0.0) * uniforms.gridDims.y), u32(uniforms.gridDims.y) - 1u);
  let gz = min(u32(max(q.z, 0.0) * uniforms.gridDims.z), u32(uniforms.gridDims.z) - 1u);
  return gz * u32(uniforms.gridDims.y) * u32(uniforms.gridDims.x) + gy * u32(uniforms.gridDims.x) + gx;
}

fn materialColor(id: f32) -> vec3<f32> {
  if (id < 0.5) {
    return vec3<f32>(0.10, 0.10, 0.13);
  }
  return vec3<f32>(0.55, 0.36, 0.22);
}

fn heatRamp(h: f32) -> vec3<f32> {
  let cold = vec3<f32>(0.20, 0.40, 0.95);
  let hot = vec3<f32>(1.0, 0.85, 0.25);
  return mix(cold, hot, clamp(h, 0.0, 1.0));
}

// Linear radiance (rgb) of a blackbody at `kelvin`, exposed: rgb * 2^(log2 Y * gamma) * exposure.
fn incandescence(kelvin: f32) -> vec3<f32> {
  let u = clamp((kelvin - 600.0) / (6000.0 - 600.0), 0.0, 1.0) * 255.0;
  let i = u32(floor(u));
  let a = blackbody[i];
  let b = blackbody[min(i + 1u, 255u)];
  let e = mix(a, b, fract(u));
  // below the table, luminance falls off far faster than anything a display shows
  let below = select(1.0, 0.0, kelvin < 600.0);
  return e.rgb * exp2(e.a * uniforms.gamma) * uniforms.exposure * below;
}

// Dull red through orange to near-white, roughly a glowing body's colours.
fn heatingRamp(h: f32) -> vec3<f32> {
  let x = clamp(h, 0.0, 1.0);
  let red = vec3<f32>(0.45, 0.04, 0.02);
  let orange = vec3<f32>(0.98, 0.38, 0.06);
  let yellow = vec3<f32>(1.0, 0.82, 0.30);
  let white = vec3<f32>(1.0, 0.97, 0.88);
  if (x < 0.4) {
    return mix(red, orange, x / 0.4);
  }
  if (x < 0.8) {
    return mix(orange, yellow, (x - 0.4) / 0.4);
  }
  return mix(yellow, white, (x - 0.8) / 0.2);
}

@fragment
fn fragmentMain(in: VertexOutput) -> @location(0) vec4<f32> {
  let dir = normalize(in.objectPos - uniforms.cameraPos);
  let invDir = 1.0 / dir;
  let lo = boxLo();
  let hi = lo + uniforms.extent;
  let t0 = (lo - in.objectPos) * invDir;
  let t1 = (hi - in.objectPos) * invDir;
  let tExit = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));

  let steps = max(1, i32(uniforms.stepCount));
  let dt = max(tExit, 0.0) / f32(steps);
  let denom = max(uniforms.maxValue - uniforms.minValue, 1e-6);
  let restHeat = clamp((uniforms.restValue - uniforms.minValue) / denom, 0.0, 1.0);
  let restSpan = max(max(restHeat, 1.0 - restHeat), 1e-6);

  var color = vec3<f32>(0.0);
  var alphaAcc = 0.0;
  var t = 0.0;
  for (var i = 0; i < steps; i = i + 1) {
    if (alphaAcc >= 0.98) {
      break;
    }
    let p = in.objectPos + dir * t;
    t = t + dt;
    if (any(p < lo) || any(p > hi)) {
      continue;
    }
    let idx = sampleIndex(p);
    if (activeMask[idx] <= 0.5) {
      continue;
    }
    let value = temperature[idx];
    let heat = clamp((value - uniforms.minValue) / denom, 0.0, 1.0);
    let disturbance = clamp(abs(heat - restHeat) / restSpan, 0.0, 1.0);
    var sampleColor: vec3<f32>;
    var sampleAlpha: f32;
    if (uniforms.palette > 1.5) {
      // emission only (a hot dielectric is close to transparent to its own glow at these
      // depths): each sample adds the light its stretch of path gives off
      color = color + incandescence(value + uniforms.kelvinOffset) * dt;
      continue;
    }
    if (uniforms.palette > 0.5) {
      sampleColor = heatingRamp(disturbance);
      sampleAlpha = 0.22 * disturbance * disturbance * (1.0 - alphaAcc);
    } else {
      sampleColor = mix(materialColor(material[idx]), heatRamp(heat), smoothstep(0.05, 0.85, disturbance));
      sampleAlpha = mix(uniforms.haze, 0.5, disturbance) * (1.0 - alphaAcc);
    }
    color = color + sampleColor * sampleAlpha;
    alphaAcc = alphaAcc + sampleAlpha;
  }

  if (uniforms.palette > 1.5) {
    // the glow covers the background in proportion to how bright it is
    alphaAcc = clamp(dot(color, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    color = min(color, vec3<f32>(1.0));
  }
  if (alphaAcc < 0.01) {
    discard;
  }
  return vec4<f32>(color, alphaAcc);
}
