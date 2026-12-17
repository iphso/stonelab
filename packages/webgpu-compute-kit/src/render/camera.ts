import { lookAt, multiply, perspective, type Mat4 } from "./mat4.js";

export type Vec3 = [number, number, number];

function sub(a: readonly number[], b: readonly number[]): Vec3 {
  return [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
}
function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function normalize(a: Vec3): Vec3 {
  const len = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / len, a[1] / len, a[2] / len];
}

export interface CameraState {
  yaw: number;
  pitch: number;
  distance: number;
  target: Vec3;
}

export interface Ray {
  origin: Vec3;
  direction: Vec3;
}

/** A yaw/pitch/distance orbit camera around a target -- the parameterization StoneLab's
 * WebGL2 viewer and Ember both settled on. `fovY`/`near`/`far` are configurable for
 * scenes that aren't a unit cube; `minPitch`/`maxPitch` bound how far it can tip (e.g. keep
 * it above a ground plane). */
export class OrbitCamera {
  yaw: number;
  pitch: number;
  distance: number;
  target: Vec3;
  fovY: number;
  near: number;
  far: number;
  minDistance: number;
  maxDistance: number;
  minPitch: number;
  maxPitch: number;
  /** The state `reset()` returns to: the constructor's, unless overwritten. */
  home: CameraState;

  constructor(
    options: {
      yaw?: number;
      pitch?: number;
      distance?: number;
      target?: readonly [number, number, number];
      fovY?: number;
      near?: number;
      far?: number;
      minDistance?: number;
      maxDistance?: number;
      minPitch?: number;
      maxPitch?: number;
    } = {},
  ) {
    this.yaw = options.yaw ?? 0.9;
    this.pitch = options.pitch ?? 0.5;
    this.distance = options.distance ?? 2.2;
    this.target = [...(options.target ?? [0.5, 0.5, 0.5])] as Vec3;
    this.fovY = options.fovY ?? (45 * Math.PI) / 180;
    this.near = options.near ?? 0.05;
    this.far = options.far ?? 20;
    this.minDistance = options.minDistance ?? 0.3;
    this.maxDistance = options.maxDistance ?? 10;
    this.minPitch = options.minPitch ?? -1.5;
    this.maxPitch = options.maxPitch ?? 1.5;
    this.home = this.state();
  }

  state(): CameraState {
    return { yaw: this.yaw, pitch: this.pitch, distance: this.distance, target: [...this.target] as Vec3 };
  }

  setState(state: CameraState): void {
    this.yaw = state.yaw;
    this.pitch = state.pitch;
    this.distance = state.distance;
    this.target = [...state.target] as Vec3;
  }

  reset(): void {
    this.setState(this.home);
  }

  get eye(): Vec3 {
    const clampedPitch = Math.max(this.minPitch, Math.min(this.maxPitch, this.pitch));
    const x = this.target[0] + this.distance * Math.cos(clampedPitch) * Math.sin(this.yaw);
    const y = this.target[1] + this.distance * Math.sin(clampedPitch);
    const z = this.target[2] + this.distance * Math.cos(clampedPitch) * Math.cos(this.yaw);
    return [x, y, z];
  }

  /** Unit forward/right/up vectors of the current view. */
  basis(): { forward: Vec3; right: Vec3; up: Vec3 } {
    const forward = normalize(sub(this.target, this.eye));
    const right = normalize(cross(forward, [0, 1, 0]));
    return { forward, right, up: cross(right, forward) };
  }

  view(): Mat4 {
    return lookAt(this.eye, this.target, [0, 1, 0]);
  }

  projection(aspect: number): Mat4 {
    return perspective(this.fovY, aspect, this.near, this.far);
  }

  viewProj(aspect: number): Mat4 {
    return multiply(this.projection(aspect), this.view());
  }

  /** The distance at which the whole box [min, max] is in view from the current target, yaw
   * and pitch (`aspect`: width / height), with `margin` times the room it strictly needs
   * (1.1: a tenth to spare). Per corner, in the view basis: a point at (x, y) across and f
   * along the view from the target sits at depth f + distance, and is in frame once
   * |x| <= tan(fovX / 2) * depth and |y| <= tan(fovY / 2) * depth. */
  distanceToFrame(min: readonly [number, number, number], max: readonly [number, number, number], aspect: number, margin = 1): number {
    const { forward, right, up } = this.basis();
    const tanY = Math.tan(this.fovY / 2) / margin;
    const tanX = tanY * aspect;
    let distance = 0;
    for (let n = 0; n < 8; n++) {
      const c: Vec3 = sub([n & 1 ? max[0] : min[0], n & 2 ? max[1] : min[1], n & 4 ? max[2] : min[2]], this.target);
      const f = c[0] * forward[0] + c[1] * forward[1] + c[2] * forward[2];
      const x = c[0] * right[0] + c[1] * right[1] + c[2] * right[2];
      const y = c[0] * up[0] + c[1] * up[1] + c[2] * up[2];
      distance = Math.max(distance, Math.abs(x) / tanX - f, Math.abs(y) / tanY - f, this.near - f);
    }
    return distance;
  }

  /** World-space ray through normalized device coordinates (x, y in [-1, 1], y up) --
   * for picking what's under the cursor. */
  ray(ndcX: number, ndcY: number, aspect: number): Ray {
    const { forward, right, up } = this.basis();
    const tanHalf = Math.tan(this.fovY / 2);
    const sx = ndcX * tanHalf * aspect;
    const sy = ndcY * tanHalf;
    return {
      origin: this.eye,
      direction: normalize([
        forward[0] + sx * right[0] + sy * up[0],
        forward[1] + sx * right[1] + sy * up[1],
        forward[2] + sx * right[2] + sy * up[2],
      ]),
    };
  }

  orbit(deltaYaw: number, deltaPitch: number): void {
    this.yaw += deltaYaw;
    this.pitch = Math.max(this.minPitch, Math.min(this.maxPitch, this.pitch + deltaPitch));
  }

  zoom(factor: number): void {
    this.distance = Math.max(this.minDistance, Math.min(this.maxDistance, this.distance * factor));
  }

  /** Moves the target (and so the camera) within the view plane, in world units. */
  pan(dxWorld: number, dyWorld: number): void {
    const { right, up } = this.basis();
    for (let i = 0; i < 3; i++) this.target[i] = this.target[i]! + right[i]! * dxWorld + up[i]! * dyWorld;
  }
}

export interface OrbitControlsOptions {
  /** Radians per CSS pixel of drag. */
  rotateSpeed?: number;
  /** Zoom factor exponent per wheel delta unit. */
  zoomSpeed?: number;
  /** Inertia decay rate (1/s) after a drag is released; 0 disables inertia. */
  damping?: number;
  /** Return true to let the app handle this pointer-down itself (e.g. dragging an object in
   * the scene) -- the controls then ignore that pointer until it's released. */
  claimPointer?: (event: PointerEvent) => boolean;
  /** Zoom on the mouse wheel (default true). False leaves wheel events to the page: a viewer
   * embedded in a scrolling page, where a wheel over it should scroll on past. */
  wheel?: boolean;
  /** The element's CSS touch-action (default "none": every touch is the controls'). "pan-y"
   * leaves vertical one-finger swipes to the page's scrolling, for an embedded viewer. */
  touchAction?: string;
}

export interface OrbitControls {
  /** Advance inertia and smoothed zoom; call once per frame with the frame's duration. */
  update(dtSeconds: number): void;
  /** Stop any motion and return the camera to its `home` state. */
  reset(): void;
  /** Adopt the camera as it is now, after something else moved it (an automatic camera):
   * stops any motion, and zooming continues from the current distance. */
  sync(): void;
  dispose(): void;
}

/** Orbit / pan / zoom for an OrbitCamera, shared by every viewer here:
 * - left-drag orbits; right-drag, middle-drag or shift+drag pans;
 * - wheel zooms smoothly; two-finger touch pinches to zoom and drags to pan;
 * - releasing a drag keeps a little momentum, decaying at `damping`.
 * Replaces the bare orbit/zoom handlers Ember and StoneLab's viewer each wired by hand. */
/** Best-effort pointer capture: throws for a pointer the browser no longer considers active
 * (released mid-dispatch, or synthetic), and a drag should still work without it. */
export function capturePointer(element: Element, pointerId: number): void {
  try {
    element.setPointerCapture(pointerId);
  } catch {
    // Not capturable -- move events still arrive while the pointer stays over the element.
  }
}

export function attachOrbitControls(element: HTMLElement, camera: OrbitCamera, options: OrbitControlsOptions = {}): OrbitControls {
  const rotateSpeed = options.rotateSpeed ?? 0.006;
  const zoomSpeed = options.zoomSpeed ?? 0.0015;
  const damping = options.damping ?? 6;

  type Mode = "orbit" | "pan";
  const pointers = new Map<number, { x: number; y: number }>();
  const claimed = new Set<number>();
  let mode: Mode = "orbit";
  let lastMoveTime = 0;
  // Velocities in radians/s (orbit) and world units/s (pan), for inertia.
  let yawVel = 0;
  let pitchVel = 0;
  let panVel: [number, number] = [0, 0];
  let targetDistance = camera.distance;

  // Inertia never spins faster than this (rad/s) or pans faster than a screen-height per second.
  const MAX_ORBIT_SPEED = 3;
  const maxPanSpeed = () => 2 * camera.distance * Math.tan(camera.fovY / 2);
  const clamp = (v: number, cap: number) => Math.max(-cap, Math.min(cap, v));

  // One CSS pixel of pan moves the target by the world size a pixel covers at the target.
  const worldPerPixel = () => (2 * camera.distance * Math.tan(camera.fovY / 2)) / Math.max(1, element.clientHeight);

  const centroid = () => {
    let x = 0;
    let y = 0;
    for (const p of pointers.values()) {
      x += p.x;
      y += p.y;
    }
    return { x: x / pointers.size, y: y / pointers.size };
  };
  const spread = () => {
    const [a, b] = [...pointers.values()];
    return a && b ? Math.hypot(a.x - b.x, a.y - b.y) : 0;
  };

  const down = (e: PointerEvent) => {
    if (options.claimPointer?.(e)) {
      claimed.add(e.pointerId);
      return;
    }
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    capturePointer(element, e.pointerId);
    mode = e.button === 1 || e.button === 2 || e.shiftKey || pointers.size >= 2 ? "pan" : "orbit";
    yawVel = pitchVel = 0;
    panVel = [0, 0];
    lastMoveTime = performance.now();
    element.style.cursor = mode === "pan" ? "move" : "grabbing";
  };

  const move = (e: PointerEvent) => {
    const previous = pointers.get(e.pointerId);
    if (!previous) return;
    const before = centroid();
    const pinchBefore = pointers.size >= 2 ? spread() : 0;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const after = centroid();
    const dx = after.x - before.x;
    const dy = after.y - before.y;
    const now = performance.now();
    const dt = Math.max((now - lastMoveTime) / 1000, 1 / 240);
    lastMoveTime = now;

    if (pointers.size >= 2) {
      const pinchAfter = spread();
      if (pinchBefore > 0 && pinchAfter > 0) {
        targetDistance = Math.max(camera.minDistance, Math.min(camera.maxDistance, targetDistance * (pinchBefore / pinchAfter)));
      }
    }
    // Release velocity is a smoothed, capped estimate: a single coarse or fast pointer event
    // (dt of a few ms) would otherwise read as a huge speed and fling the camera across the
    // scene on release.
    const blend = 0.35;
    const vdt = Math.max(dt, 1 / 60);
    if (mode === "pan") {
      const k = worldPerPixel();
      camera.pan(-dx * k, dy * k);
      const cap = maxPanSpeed();
      panVel = [
        clamp(panVel[0] + ((-dx * k) / vdt - panVel[0]) * blend, cap),
        clamp(panVel[1] + ((dy * k) / vdt - panVel[1]) * blend, cap),
      ];
    } else {
      camera.orbit(-dx * rotateSpeed, dy * rotateSpeed);
      yawVel = clamp(yawVel + ((-dx * rotateSpeed) / vdt - yawVel) * blend, MAX_ORBIT_SPEED);
      pitchVel = clamp(pitchVel + ((dy * rotateSpeed) / vdt - pitchVel) * blend, MAX_ORBIT_SPEED);
    }
  };

  const up = (e: PointerEvent) => {
    if (claimed.delete(e.pointerId)) return;
    if (!pointers.delete(e.pointerId)) return;
    if (element.hasPointerCapture(e.pointerId)) element.releasePointerCapture(e.pointerId);
    // A drag that stopped moving before release shouldn't fling.
    if (performance.now() - lastMoveTime > 80) {
      yawVel = pitchVel = 0;
      panVel = [0, 0];
    }
    if (pointers.size === 0) element.style.cursor = "grab";
    else if (pointers.size === 1) mode = "orbit";
  };

  const wheel = (e: WheelEvent) => {
    e.preventDefault();
    // Normalize line/page wheel modes to pixels.
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
    targetDistance = Math.max(camera.minDistance, Math.min(camera.maxDistance, targetDistance * Math.exp(delta * zoomSpeed)));
  };

  const contextMenu = (e: Event) => e.preventDefault();

  element.style.cursor = "grab";
  element.style.touchAction = options.touchAction ?? "none";
  element.addEventListener("pointerdown", down);
  element.addEventListener("pointermove", move);
  element.addEventListener("pointerup", up);
  element.addEventListener("pointercancel", up);
  if (options.wheel !== false) element.addEventListener("wheel", wheel, { passive: false });
  element.addEventListener("contextmenu", contextMenu);

  return {
    update(dtSeconds: number) {
      const dt = Math.min(Math.max(dtSeconds, 0), 0.1);
      // Smoothed zoom: close a fixed fraction of the remaining (log) distance per frame.
      const zoomBlend = 1 - Math.exp(-dt * 14);
      camera.distance = Math.exp(Math.log(camera.distance) + (Math.log(targetDistance) - Math.log(camera.distance)) * zoomBlend);
      if (pointers.size > 0 || damping <= 0) return;
      if (yawVel !== 0 || pitchVel !== 0) camera.orbit(yawVel * dt, pitchVel * dt);
      if (panVel[0] !== 0 || panVel[1] !== 0) camera.pan(panVel[0] * dt, panVel[1] * dt);
      const decay = Math.exp(-dt * damping);
      yawVel *= decay;
      pitchVel *= decay;
      panVel = [panVel[0] * decay, panVel[1] * decay];
      if (Math.abs(yawVel) + Math.abs(pitchVel) < 1e-3) yawVel = pitchVel = 0;
      if (Math.hypot(panVel[0], panVel[1]) < 1e-4) panVel = [0, 0];
    },
    sync() {
      yawVel = pitchVel = 0;
      panVel = [0, 0];
      targetDistance = camera.distance;
    },
    reset() {
      yawVel = pitchVel = 0;
      panVel = [0, 0];
      camera.reset();
      targetDistance = camera.distance;
    },
    dispose() {
      element.removeEventListener("pointerdown", down);
      element.removeEventListener("pointermove", move);
      element.removeEventListener("pointerup", up);
      element.removeEventListener("pointercancel", up);
      element.removeEventListener("wheel", wheel);
      element.removeEventListener("contextmenu", contextMenu);
    },
  };
}
