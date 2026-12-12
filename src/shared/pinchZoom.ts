interface CanvasGestures {
  onPointerDown(event: PointerEvent): void;
  onPointerMove(event: PointerEvent): void;
  onPointerUp(event: PointerEvent): void;
  cancelDrag(): void;
  zoom(distanceFactor: number): void;
}

/**
 * Route a canvas gesture to either the existing orbit/pan/pick handlers or zoom.
 * After a pinch, wait for all fingers to lift before accepting another drag.
 * Otherwise the last finger can jump the camera or pick a sheet on release.
 */
export function bindCanvasGestures(canvas: HTMLCanvasElement, handlers: CanvasGestures): () => void {
  const touches = new Map<number, PointerEvent>();
  let pinching = false;

  function span(): number {
    const [a, b] = touches.values();
    return Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
  }

  function down(event: PointerEvent): void {
    if (event.pointerType === 'touch') {
      touches.set(event.pointerId, event);
      if (touches.size === 2 && !pinching) {
        handlers.cancelDrag();
        pinching = true;
      }
    }
    if (!pinching) handlers.onPointerDown(event);
    // Keep both touches on the canvas even when they move onto a dock.
    // The browser releases capture on pointerup/cancel.
    try {
      canvas.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic pointer events have no active capture target.
    }
  }

  function move(event: PointerEvent): void {
    if (touches.has(event.pointerId)) {
      const before = touches.size === 2 ? span() : 0;
      touches.set(event.pointerId, event);
      if (before > 0) handlers.zoom(before / span());
    }
    if (!pinching) handlers.onPointerMove(event);
  }

  function end(event: PointerEvent): void {
    // A normal release is also followed by lostpointercapture.
    if (event.pointerType === 'touch' && !touches.delete(event.pointerId)) return;
    if (pinching) {
      pinching = touches.size > 0;
    } else if (event.type === 'pointerup') {
      handlers.onPointerUp(event);
    } else {
      handlers.cancelDrag();
    }
  }

  canvas.addEventListener('pointerdown', down);
  canvas.addEventListener('pointermove', move);
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);
  canvas.addEventListener('lostpointercapture', end);
  return () => {
    canvas.removeEventListener('pointerdown', down);
    canvas.removeEventListener('pointermove', move);
    canvas.removeEventListener('pointerup', end);
    canvas.removeEventListener('pointercancel', end);
    canvas.removeEventListener('lostpointercapture', end);
    touches.clear();
  };
}
