/**
 * Lightweight Pooled 3D Landmark & Pick Overlay (`src/tt209m/app/spatialOverlay.ts`).
 *
 * Projects `LandmarkAnchor` positions into CSS coordinates using `projectWorldToHostCss`
 * from `src/render/camera.ts` with non-overlapping collision clamping.
 */

import { aabbCorners, projectWorldToHostCss, type CameraSnapshot } from '../../render/camera';
import type { PickHit } from '../../render/pick';
import { pickPopoverPlacement, type OverlayRect } from '../../shared/overlayLayout';
import type { Tt209mSpatialScene } from '../scene/types';
import { sanitizeUiText } from '../types';

export interface Tt209mSpatialOverlayHandle {
  readonly root: HTMLElement;
  update(opts: {
    readonly visible: boolean;
    readonly scene: Tt209mSpatialScene | null;
    readonly snapshot: CameraSnapshot | null;
    readonly hoverHit: PickHit | null;
  }): void;
  destroy(): void;
}

const MAX_LANDMARK_PILLS = 8;

export function createTt209mSpatialOverlay(host: HTMLElement): Tt209mSpatialOverlayHandle {
  const root = document.createElement('div');
  root.className = 'tt209m-overlay';
  root.setAttribute('aria-hidden', 'true');

  const pills: {
    readonly el: HTMLDivElement;
    readonly titleEl: HTMLDivElement;
    readonly subEl: HTMLDivElement;
  }[] = [];

  for (let i = 0; i < MAX_LANDMARK_PILLS; i++) {
    const el = document.createElement('div');
    el.className = 'tt209m-landmark-pill';
    el.hidden = true;
    const titleEl = document.createElement('div');
    titleEl.className = 'tt209m-landmark-title';
    const subEl = document.createElement('div');
    subEl.className = 'tt209m-landmark-sub';
    el.append(titleEl, subEl);
    root.appendChild(el);
    pills.push({ el, titleEl, subEl });
  }

  const hoverEl = document.createElement('div');
  hoverEl.className = 'tt209m-hover-pill';
  hoverEl.hidden = true;
  root.appendChild(hoverEl);

  host.appendChild(root);

  return {
    root,
    update({ visible, scene, snapshot, hoverHit }) {
      root.hidden = !visible || !scene || !snapshot;
      if (root.hidden || !scene || !snapshot) {
        for (const p of pills) p.el.hidden = true;
        hoverEl.hidden = true;
        return;
      }

      const w = snapshot.metrics.hostWidth;
      const h = snapshot.metrics.hostHeight;
      const pending: { el: HTMLElement; x: number; y: number }[] = [];

      for (let i = 0; i < pills.length; i++) {
        const pill = pills[i]!;
        const lm = scene.landmarks[i];
        if (!lm) {
          pill.el.hidden = true;
          continue;
        }
        const proj = projectWorldToHostCss(lm.world, snapshot);
        if (!proj.visible || proj.x < 0 || proj.x > w || proj.y < 0 || proj.y > h) {
          pill.el.hidden = true;
          continue;
        }
        pill.titleEl.textContent = sanitizeUiText(lm.label);
        pill.subEl.textContent = lm.sublabel ? sanitizeUiText(lm.sublabel) : '';
        pill.el.dataset.tone = lm.tone ?? 'default';
        const isDetail = lm.tier === 'detail';
        pill.el.dataset.tier = isDetail ? 'detail' : 'primary';

        pill.el.hidden = false;
        pending.push({ el: pill.el, x: proj.x, y: proj.y });
      }

      const hit = hoverHit && projectWorldToHostCss(hoverHit.point, snapshot);
      hoverEl.hidden = !hit?.visible;
      if (hoverHit && hit?.visible) {
        hoverEl.textContent = sanitizeUiText(
          hoverHit.semanticTag ?? hoverHit.partId ?? `Slot ${hoverHit.bayId}`,
        );
        pending.unshift({ el: hoverEl, x: hit.x, y: hit.y });
      }

      // Measure in one batch. Arm labels can wrap to different heights at the same zoom.
      const measured = pending.map(({ el, x, y }) => ({
        el, anchorX: x, anchorY: y, width: el.offsetWidth, height: el.offsetHeight,
      }));
      const occupied: OverlayRect[] = [];
      const hostRect = host.getBoundingClientRect();
      for (const panel of host.querySelectorAll('.tt209m-telemetry-card, .tt209m-mobile-tel-toggle')) {
        // A collapsed Stats card keeps layout for measuring its natural
        // height, but its hidden rectangle must not block a real pick.
        if (getComputedStyle(panel).visibility === 'hidden') continue;
        const r = panel.getBoundingClientRect();
        if (r.width > 0) occupied.push({
          x0: r.left - hostRect.left, y0: r.top - hostRect.top, x1: r.right - hostRect.left, y1: r.bottom - hostRect.top,
        });
      }
      const corners = aabbCorners(scene.bounds)
        .map(point => projectWorldToHostCss(point, snapshot))
        .filter(p => p.visible && Number.isFinite(p.x) && Number.isFinite(p.y));
      const stage = corners.length ? {
        x0: Math.max(0, Math.min(...corners.map(p => p.x))),
        x1: Math.min(w, Math.max(...corners.map(p => p.x))),
        y0: Math.max(0, Math.min(...corners.map(p => p.y))),
        y1: Math.min(h, Math.max(...corners.map(p => p.y))),
      } : { x0: 0, x1: w, y0: h / 2, y1: h / 2 };
      for (const { el, anchorX, anchorY, width, height } of measured) {
        const minY = 8;
        const maxY = h - 8;
        const collides = (x: number, y: number): boolean =>
          occupied.some((r) =>
            x < r.x1 + 4 && x + width > r.x0 - 4 && y < r.y1 + 4 && y + height > r.y0 - 4,
          );
        let x = Math.round(Math.max(8, Math.min(w - width - 8, anchorX - width / 2)));
        const below = el.dataset.tier === 'detail';
        let y = Math.round(below ? anchorY + 22 : anchorY - height - 32);
        y = Math.max(minY, Math.min(maxY - height, y));
        // In portrait use the clear space above/below the scene. Keep the outer
        // tower labels on their respective sides, even with long arm names.
        const portrait = w < h && el !== hoverEl;
        if (portrait) {
          if (anchorX < w * 0.4) x = 8;
          if (anchorX > w * 0.6) x = w - width - 8;

          y = Math.round(below ? stage.y1 + 10 : stage.y0 - height - 10);
        }
        if (below && collides(x, y)) {
          const openX = occupied.map(r => Math.round(r.x1 + 12)).find(left =>
            left + width < w - 8 && !collides(left, y));
          if (openX !== undefined) x = openX;
        }
        if (el === hoverEl || collides(x, y) || y < minY || y + height > maxY) {
          const placement = pickPopoverPlacement({
            anchorX, anchorY, width, height, hostWidth: w, minY, maxY, occupied,
            targetSheetRect: portrait ? stage : null,
          });
          x = Math.round(placement.x);
          y = Math.round(placement.y);
        }
        if (portrait && collides(x, y)) {
          const rows = occupied.flatMap((r) => [r.y0 - height - 6, r.y1 + 6]);
          const freeRow = rows
            .filter((top) => top >= minY && top + height <= maxY)
            .filter((top) => top + height < stage.y0 || top > stage.y1)
            .sort((a, b) => Math.abs(a - y) - Math.abs(b - y))
            .find((top) => !collides(x, top));
          if (freeRow !== undefined) y = freeRow;
        }
        if (el === hoverEl && collides(x, y)) {
          const xs = [8, w - width - 8, ...occupied.flatMap(r => [r.x1 + 6, r.x0 - width - 6])];
          const ys = [minY, maxY - height, ...occupied.flatMap(r => [r.y1 + 6, r.y0 - height - 6])];
          const free = ys.flatMap(top => xs.map(left => ({ top, left }))).find(({ top, left }) =>
            top >= minY && top + height <= maxY && left >= 8 && left + width <= w - 8 && !collides(left, top));
          if (free) { x = free.left; y = free.top; }
        }
        // The shared placement ranks candidates by overlap cost. In crowded scenes
        // omit a lower priority label instead of painting over another.
        if (height > maxY - minY || collides(x, y)) {
          el.hidden = true;
          continue;
        }
        occupied.push({ x0: x, y0: y, x1: x + width, y1: y + height });
        el.style.left = `${x}px`;
        el.style.top = `${y}px`;
      }
    },
    destroy() {
      if (root.parentNode) root.parentNode.removeChild(root);
    },
  };
}
