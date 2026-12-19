import { describe, expect, it } from 'vitest';
import { buildCameraSnapshot, makeViewportMetrics, projectWorldToClientCss, type CameraPose } from '../src/render/camera';
import { GlassCameraController } from '../src/render/glassCamera';

const pose: CameraPose = { target: [0, 0, 0], azimuthDeg: 0, elevationDeg: 0, distance: 18, fovDeg: 36 };
const metrics = makeViewportMetrics(20, 10, 980, 680, 2, 64, 20);
const project = (p: CameraPose) => projectWorldToClientCss([3, -2, 0],
  buildCameraSnapshot(p, { min: [-4, -4, -4], max: [4, 4, 4] }, metrics));

describe('glass camera', () => {
  it('settles orbit, pan and dolly to the exact preset with no residual frames', () => {
    const c = new GlassCameraController(pose);
    c.orbit(-120, 45);
    c.pan(12, -43, metrics);
    c.zoom(0.65, metrics, { clientX: 250, clientY: 300 });
    expect(c.moving).toBe(true);
    expect(c.pose).toEqual(pose);
    let frame = 0;
    while (frame++ < 90 && c.advance(1 / 60)) { /* host RAF */ }
    expect(frame).toBeLessThan(60);
    expect(c.pose).toEqual(c.destination);
    expect(c.advance(1)).toBe(false);
    c.preset(pose);
    c.advance(2);
    expect(c.pose).toEqual(pose);
    expect(c.moving).toBe(false);
  });

  it('uses the short arc and converges independently of refresh rate', () => {
    const at = (hz: number) => {
      const c = new GlassCameraController({ ...pose, azimuthDeg: 355 });
      c.preset({ ...pose, azimuthDeg: 5 });
      for (let i = 0; i < hz / 10; i++) c.advance(1 / hz);
      return c.pose.azimuthDeg;
    };
    expect(at(60)).toBeGreaterThan(355);
    expect(at(120)).toBeCloseTo(at(60), 10);
  });

  it('keeps the focus point under the cursor and reverses a translating pinch', () => {
    const c = new GlassCameraController(pose, true);
    const p = project(pose), a = { clientX: p.x, clientY: p.y };
    const b = { clientX: p.x - 25, clientY: p.y + 40 };
    c.zoom(0.5, metrics, a);
    expect(project(c.pose).x).toBeCloseTo(a.clientX, 4);
    c.zoom(0.8, metrics, a, b);
    expect(project(c.pose).x).toBeCloseTo(b.clientX, 4);
    expect(project(c.pose).y).toBeCloseTo(b.clientY, 4);
    c.zoom(1.25, metrics, b, a);
    c.zoom(2, metrics, a);
    expect(c.pose.distance).toBe(18);
    expect(Math.hypot(...c.pose.target)).toBeCloseTo(0, 10);
    expect(c.moving).toBe(false);
  });

  it('snaps immediately if reduced motion is requested during a flight', () => {
    const c = new GlassCameraController(pose);
    c.orbit(42, -20);
    c.advance(1 / 60);
    c.setReducedMotion(true);
    expect(c.moving).toBe(false);
    expect(c.pose).toEqual(c.destination);
    c.preset(pose);
    expect(c.pose).toEqual(pose);
    expect(c.moving).toBe(false);
  });

  it('restores the original framing after a two-finger gesture hits the zoom limit', () => {
    const c = new GlassCameraController(pose, true);
    const canvas = new EventTarget() as HTMLCanvasElement;
    canvas.hasPointerCapture = () => false;
    const unbind = c.bind(canvas, {
      metrics: () => metrics, invalidate() {}, hover() {},
      pick() { throw new Error('Unexpected tap after pinch'); },
    });
    const send = (type: string, pointerId: number, clientX: number) => {
      canvas.dispatchEvent(Object.assign(new Event(type), { pointerId, clientX, clientY: 280, button: 0 }));
    };
    send('pointerdown', 1, 430);
    send('pointerdown', 2, 480);
    send('pointermove', 1, 50);
    send('pointermove', 2, 920);
    expect(c.pose.distance).toBeLessThan(pose.distance);
    send('pointermove', 1, 430);
    send('pointermove', 2, 480);
    send('pointerup', 2, 480);
    send('pointerup', 1, 430);
    expect(c.pose).toEqual(pose);
    expect(c.moving).toBe(false);
    unbind();
  });

  it('fast-snaps zero-delta presets, tracks drag state, and supports optional shift-pick + explicit unbind', () => {
    const c = new GlassCameraController(pose);
    c.preset(pose);
    expect(c.moving).toBe(false);

    const listeners = new Map<string, Set<EventListener>>();
    const canvas = {
      addEventListener(type: string, fn: EventListener) {
        let s = listeners.get(type);
        if (!s) { s = new Set(); listeners.set(type, s); }
        s.add(fn);
      },
      removeEventListener(type: string, fn: EventListener) {
        listeners.get(type)?.delete(fn);
      },
    } as unknown as HTMLCanvasElement;
    const emit = (type: string, ev: Record<string, unknown>) => {
      for (const fn of Array.from(listeners.get(type) ?? [])) fn({ type, preventDefault() {}, ...ev } as unknown as Event);
    };

    const drags: boolean[] = [];
    const picks: Array<{ shiftKey?: boolean }> = [];
    const unbind = c.bind(canvas, {
      metrics: () => metrics,
      invalidate() {},
      hover() {},
      pick(pt) { picks.push({ shiftKey: pt.shiftKey }); },
      drag(active) { drags.push(active); },
      allowShiftPick: true,
    });

    // Shift-click without dragging invokes pick when allowShiftPick is true
    emit('pointerdown', { pointerId: 1, clientX: 200, clientY: 200, button: 0, shiftKey: true });
    emit('pointerup', { pointerId: 1, clientX: 200, clientY: 200, button: 0, shiftKey: true });
    expect(picks).toEqual([{ shiftKey: true }]);
    expect(drags).toEqual([]);

    // Drag toggles drag(true) -> drag(false) and suppresses pick
    emit('pointerdown', { pointerId: 2, clientX: 200, clientY: 200, button: 0 });
    emit('pointermove', { pointerId: 2, clientX: 220, clientY: 200, button: 0 });
    emit('pointerup', { pointerId: 2, clientX: 220, clientY: 200, button: 0 });
    expect(drags).toEqual([true, false]);
    expect(picks).toHaveLength(1);

    unbind();
    expect([...listeners.values()].every(s => s.size === 0)).toBe(true);
  });
});
