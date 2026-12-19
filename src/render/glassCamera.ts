import {
  add3, cloneCameraPose, computeCameraBasis, orbitCameraByCssDelta, scale3, sub3,
  zoomPerspectiveDistance, type CameraPose, type ViewportMetrics,
} from './camera';

type Point = { clientX: number; clientY: number; shiftKey?: boolean };
type GestureHooks = {
  metrics(): ViewportMetrics | undefined;
  invalidate(): void;
  hover(point: Point | null): void;
  pick(point: Point): void;
  drag?(active: boolean): void;
  allowShiftPick?: boolean;
};

/** The host owns the RAF. Advance in seconds, invalidate again only while moving. */
export class GlassCameraController {
  private current: CameraPose;
  private goal: CameraPose;
  private velocity = new Float64Array(7);
  private omega = 26;
  private active = false;
  /** Optional angle-aware framing. Manual zoom and screen offsets are relative to the fit. */
  fitOrbit?: (azimuth: number, elevation: number) => CameraPose;

  constructor(initial: CameraPose, private reduced = false) {
    this.current = cloneCameraPose(initial);
    this.goal = cloneCameraPose(initial);
  }

  get pose(): CameraPose { return this.current; }
  get destination(): CameraPose { return this.goal; }
  get moving(): boolean { return this.active; }

  setReducedMotion(value: boolean): void {
    this.reduced = value;
    if (value) this.snap(this.goal);
  }

  snap(pose: CameraPose): void {
    this.current = cloneCameraPose(pose);
    this.goal = cloneCameraPose(pose);
    this.velocity.fill(0);
    this.active = false;
  }

  private aim(goal: CameraPose, omega = 28): void {
    if (this.reduced) return this.snap(goal);
    this.goal = goal;
    this.omega = omega;
    this.active = true;
  }

  preset(pose: CameraPose): void {
    this.velocity.fill(0);
    const a = this.current.azimuthDeg;
    const turns = Math.round((a - pose.azimuthDeg) / 360);
    const next: CameraPose = { ...cloneCameraPose(pose), azimuthDeg: pose.azimuthDeg + 360 * turns };
    const c = this.current;
    if (
      Math.abs(c.azimuthDeg - next.azimuthDeg) <= 1e-5 &&
      Math.abs(c.elevationDeg - next.elevationDeg) <= 1e-5 &&
      Math.abs(c.distance - next.distance) <= 1e-5 &&
      Math.abs(c.fovDeg - next.fovDeg) <= 1e-5 &&
      Math.hypot(c.target[0] - next.target[0], c.target[1] - next.target[1], c.target[2] - next.target[2]) <= 1e-5
    ) {
      return this.snap(next);
    }
    this.aim(next, 16);
  }

  orbit(dx: number, dy: number): void {
    const next = orbitCameraByCssDelta(this.goal, dx, dy);
    if (!this.fitOrbit) return this.aim(next);
    const before = this.fitOrbit(this.goal.azimuthDeg, this.goal.elevationDeg);
    const after = this.fitOrbit(next.azimuthDeg, next.elevationDeg);
    this.aim({
      ...zoomPerspectiveDistance(next, after.distance / before.distance),
      target: add3(next.target, sub3(after.target, before.target)),
    });
  }

  pan(dx: number, dy: number, metrics: ViewportMetrics): void {
    this.translate(-dx, dy, metrics, this.goal);
  }

  // Preserve the world point on the target plane under the cursor. For a pinch,
  // carry that point to the *new* midpoint, even if both fingers moved together.
  zoom(factor: number, metrics: ViewportMetrics, from: Point, to = from): void {
    this.zoomFrom(this.goal, factor, metrics, from, to);
  }

  private zoomFrom(origin: CameraPose, factor: number, metrics: ViewportMetrics, from: Point, to: Point): void {
    if (!Number.isFinite(factor) || factor <= 0) return;
    const next = zoomPerspectiveDistance(origin, factor);
    const ratio = next.distance / origin.distance;
    const cx = metrics.hostOriginX + metrics.innerWidth / 2;
    const cy = metrics.hostOriginY + metrics.insetTop + metrics.innerHeight / 2;
    this.translate(
      from.clientX - cx - ratio * (to.clientX - cx),
      cy - from.clientY - ratio * (cy - to.clientY),
      metrics, next, origin,
    );
  }

  private translate(x: number, y: number, metrics: ViewportMetrics, next: CameraPose, origin = this.goal): void {
    const { distance, fovDeg, azimuthDeg, elevationDeg, target } = origin;
    const unit = 2 * distance * Math.tan(fovDeg * Math.PI / 360) / metrics.innerHeight;
    const { right, up } = computeCameraBasis(azimuthDeg, elevationDeg);
    this.aim({ ...next, target: add3(target, add3(scale3(right, x * unit), scale3(up, y * unit))) });
  }

  advance(seconds: number): boolean {
    if (!this.active) return false;
    const dt = Math.max(0, seconds);
    const decay = Math.exp(-this.omega * dt);
    let atRest = true;
    // Exact solution to x'' + 2ωx' + ω²x = 0. No frame-rate-dependent lerp,
    // and no integration overshoot after a throttled or backgrounded frame.
    const step = (i: number, x: number, target: number) => {
      const displacement = x - target;
      const c = this.velocity[i] + this.omega * displacement;
      const offset = (displacement + dt * c) * decay;
      const v = (this.velocity[i] - this.omega * dt * c) * decay;
      this.velocity[i] = v;
      if (Math.abs(offset) > 0.0001 || Math.abs(v) > 0.002) atRest = false;
      return target + offset;
    };
    const p = this.current, q = this.goal;
    this.current = {
      target: [step(0, p.target[0], q.target[0]), step(1, p.target[1], q.target[1]), step(2, p.target[2], q.target[2])],
      distance: step(3, p.distance, q.distance),
      azimuthDeg: step(4, p.azimuthDeg, q.azimuthDeg),
      elevationDeg: step(5, p.elevationDeg, q.elevationDeg),
      fovDeg: step(6, p.fovDeg, q.fovDeg),
    };
    if (atRest) this.snap(this.goal);
    return this.active;
  }

  bind(canvas: HTMLCanvasElement, hooks: GestureHooks): () => void {
    const pointers = new Map<number, PointerEvent>();
    let start: PointerEvent | null = null;
    let dragged = false;
    let draggingActive = false;
    const setDragging = (active: boolean) => {
      if (draggingActive === active) return;
      draggingActive = active;
      hooks.drag?.(active);
    };
    const midpoint = () => {
      const [a, b] = pointers.values();
      return {
        clientX: (a.clientX + b.clientX) / 2, clientY: (a.clientY + b.clientY) / 2,
        span: Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)),
      };
    };
    // Pointer events arrive one finger at a time. Anchor both pan and scale to
    // the start of the gesture so a reversed pinch also undoes a clamped zoom.
    const beginPinch = () => pointers.size === 2 ? { ...midpoint(), pose: this.goal } : null;
    let pinch: ReturnType<typeof beginPinch> = null;
    const onPointerDown = (e: PointerEvent) => {
      if (e.button !== undefined && e.button !== 0 && e.button !== 1 && e.button !== 2) return;
      pointers.set(e.pointerId, e);
      pinch = beginPinch();
      start = pointers.size === 1 ? e : null;
      dragged = false;
      if (pinch) {
        setDragging(true);
        hooks.hover(null);
      }
      if (typeof canvas.setPointerCapture === 'function' && (canvas.hasPointerCapture?.(e.pointerId) || e.isTrusted)) {
        try { canvas.setPointerCapture(e.pointerId); } catch {}
      }
    };
    const onPointerMove = (e: PointerEvent) => {
      const last = pointers.get(e.pointerId);
      if (!last) {
        if (!pointers.size && e.pointerType !== 'touch') hooks.hover(e);
        return;
      }
      pointers.set(e.pointerId, e);
      const metrics = hooks.metrics();
      if (!metrics) return;
      if (pinch) {
        const after = midpoint();
        this.zoomFrom(pinch.pose, pinch.span / after.span, metrics, pinch, after);
      } else if (start) {
        const dx = e.clientX - last.clientX, dy = e.clientY - last.clientY;
        dragged ||= Math.hypot(e.clientX - start.clientX, e.clientY - start.clientY) >= 4;
        if (dragged) {
          setDragging(true);
          hooks.hover(null);
        }
        if (start.button === 1 || start.button === 2 || start.shiftKey) this.pan(dx, dy, metrics);
        else this.orbit(dx, dy);
      } else return;
      hooks.invalidate();
    };
    const end = (e: PointerEvent) => {
      if (!pointers.delete(e.pointerId)) return;
      pinch = beginPinch();
      if (!pointers.size) setDragging(false);
      if (
        start &&
        !dragged &&
        (!start.shiftKey || hooks.allowShiftPick) &&
        (start.button === 0 || start.button === undefined) &&
        e.type === 'pointerup'
      ) {
        hooks.pick(e);
      }
      start = null; // Suppress a stray drag/pick when a pinch ends one finger at a time.
    };
    const onPointerLeave = () => hooks.hover(null);
    const onContextMenu = (e: Event) => e.preventDefault();
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const metrics = hooks.metrics();
      if (!metrics) return;
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? metrics.innerHeight : 1;
      this.zoom(Math.exp(e.deltaY * unit * 0.0012), metrics, e);
      hooks.hover(null);
      hooks.invalidate();
    };
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);
    canvas.addEventListener('lostpointercapture', end);
    canvas.addEventListener('pointerleave', onPointerLeave);
    canvas.addEventListener('contextmenu', onContextMenu);
    canvas.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      setDragging(false);
      pointers.clear();
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', end);
      canvas.removeEventListener('pointercancel', end);
      canvas.removeEventListener('lostpointercapture', end);
      canvas.removeEventListener('pointerleave', onPointerLeave);
      canvas.removeEventListener('contextmenu', onContextMenu);
      canvas.removeEventListener('wheel', onWheel);
    };
  }
}
