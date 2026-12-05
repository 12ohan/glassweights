/**
 * Lightweight Pooled 3D Landmark & Pick Overlay (`src/tt209m/app/spatialOverlay.ts`).
 *
 * Projects `LandmarkAnchor` positions into CSS coordinates using `projectWorldToHostCss`
 * from `src/render/camera.ts` with non-overlapping collision clamping.
 */

import { projectWorldToHostCss, type CameraSnapshot } from '../../render/camera';
import type { PickHit } from '../../render/pick';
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
      const placedBoxes: { x0: number; y0: number; x1: number; y1: number }[] = [];

      for (let i = 0; i < pills.length; i++) {
        const pill = pills[i]!;
        const lm = scene.landmarks[i];
        if (!lm) {
          pill.el.hidden = true;
          continue;
        }
        const proj = projectWorldToHostCss(lm.world, snapshot);
        if (!proj.visible) {
          pill.el.hidden = true;
          continue;
        }
        pill.titleEl.textContent = sanitizeUiText(lm.label);
        pill.subEl.textContent = lm.sublabel ? sanitizeUiText(lm.sublabel) : '';
        pill.el.dataset.tone = lm.tone ?? 'default';
        const isDetail = lm.tier === 'detail';
        pill.el.dataset.tier = isDetail ? 'detail' : 'primary';

        const estW = isDetail ? 104 : 210;
        const estH = isDetail ? 32 : 40;
        const topMargin = 10;
        const bottomMargin = isDetail ? 18 : 74;
        let x = Math.max(12, Math.min(w - estW - 12, proj.x - estW * 0.5));
        let y = Math.max(topMargin, Math.min(h - estH - bottomMargin, proj.y - estH - 6));

        for (const box of placedBoxes) {
          if (x < box.x1 && x + estW > box.x0 && y < box.y1 && y + estH > box.y0) {
            y = Math.max(topMargin, box.y0 - estH - 6);
          }
        }
        placedBoxes.push({ x0: x, y0: y, x1: x + estW, y1: y + estH });

        pill.el.style.left = `${Math.round(x)}px`;
        pill.el.style.top = `${Math.round(y)}px`;
        pill.el.hidden = false;
      }

      if (hoverHit) {
        const projHit = projectWorldToHostCss(hoverHit.point, snapshot);
        if (projHit.visible) {
          hoverEl.textContent = sanitizeUiText(
            hoverHit.semanticTag ?? hoverHit.partId ?? `Slot ${hoverHit.bayId}`,
          );
          hoverEl.style.left = `${Math.round(Math.max(12, Math.min(w - 180, projHit.x + 10)))}px`;
          hoverEl.style.top = `${Math.round(Math.max(54, Math.min(h - 90, projHit.y - 16)))}px`;
          hoverEl.hidden = false;
        } else {
          hoverEl.hidden = true;
        }
      } else {
        hoverEl.hidden = true;
      }
    },
    destroy() {
      if (root.parentNode) root.parentNode.removeChild(root);
    },
  };
}
