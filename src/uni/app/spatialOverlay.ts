/**
 * Pooled DOM + SVG 3D-to-2D Projected Drafting-Table Overlay (`src/uni/app/spatialOverlay.ts`)
 *
 * Pre-allocates fixed DOM/SVG pools once in the constructor (ZERO per-frame
 * `document.createElement` or `document.createElementNS` calls during `update()`!):
 *   - Anchor / landmark pills pool
 *   - Caliper label pool + pointer-events-none SVG leader/caliper stroke layer
 *   - Callout / hover badge pill for active `hoveredCell` / `selectedPartId`
 *   - Strictly bounded cell-number node pool (`poolSize <= 64`, enforced via
 *     `UNI_MAX_OVERLAY_CELL_NUM_NODES`)
 *
 * Strictly isolated from `src/ui/controls.ts` and `src/ui/overlay.ts` (D4).
 * Uses the shared projection and overlay layout math.
 */

import { aabbCorners, add3, scale3, projectWorldToHostCss, type CameraSnapshot } from '../../render/camera';
import type { LandmarkAnchor } from '../../render/primitives';
import { buildElbowLeaderPath, pickPopoverPlacement } from '../../shared/overlayLayout';
import { parseUniKeyWindowTag } from '../scene/provenance';
import type { UniOverlayAnchor, UniPickIdentity, UniSpatialScene } from '../scene/types';
import type {
  UniOverlayRect,
  UniSpatialOverlayOptions,
  UniSpatialOverlayUpdateInput,
} from './types';

export const UNI_MAX_OVERLAY_CELL_NUM_NODES = 64 as const;

const PILL_POOL_CAPACITY = 64;
const CALIPER_POOL_CAPACITY = 16;
const SVG_NS = 'http://www.w3.org/2000/svg';

/**
 * Clamp requested overlay cell-number node count strictly into
 * `[0, Math.min(UNI_MAX_OVERLAY_CELL_NUM_NODES, maxNodes ?? UNI_MAX_OVERLAY_CELL_NUM_NODES)]`.
 */
export function computeOverlayCellNumBudget(
  requestedCount: number,
  maxNodes?: number,
): number {
  const cap =
    maxNodes === undefined || !Number.isFinite(maxNodes)
      ? UNI_MAX_OVERLAY_CELL_NUM_NODES
      : Math.max(0, Math.min(UNI_MAX_OVERLAY_CELL_NUM_NODES, Math.trunc(maxNodes)));
  if (!Number.isFinite(requestedCount)) return 0;
  return Math.max(0, Math.min(cap, Math.trunc(requestedCount)));
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function overlapsAny(
  rects: readonly UniOverlayRect[],
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  pad = 3,
): boolean {
  for (let i = 0; i < rects.length; i++) {
    const r = rects[i]!;
    if (x0 < r.x1 + pad && x1 + pad > r.x0 && y0 < r.y1 + pad && y1 + pad > r.y0) {
      return true;
    }
  }
  return false;
}

function estimateTextWidth(text: string, pxPerChar = 6.0): number {
  return Math.ceil(text.length * pxPerChar);
}

function compactMacroLabel(anchor: UniOverlayAnchor): string {
  switch (anchor.id) {
    case 'anchor-u-tower': return 'U · Understand';
    case 'anchor-g-tower': return 'G · Generate';
    case 'anchor-joint-band': return '18 joint layers';
    case 'anchor-split-divider': return 'L17 | L18 split';
    case 'anchor-d5-comparison': return anchor.badge?.split(' · ')[0] ?? anchor.label;
    default: return anchor.label;
  }
}

function tokenizeOverlayLabel(text: string): readonly string[] {
  const cleaned = text.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  if (!cleaned) return [];
  return cleaned.split(/\s+/).filter((tok) => tok.length >= 2);
}

function areOverlayLabelsRedundant(a: string, b: string): boolean {
  const normA = a.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  const normB = b.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  if (!normA || !normB) return false;
  if (normA === normB) return true;
  if (normA.length >= 14 && normB.includes(normA)) return true;
  if (normB.length >= 14 && normA.includes(normB)) return true;

  const toksA = tokenizeOverlayLabel(normA);
  const toksB = tokenizeOverlayLabel(normB);
  const minLen = Math.min(toksA.length, toksB.length);
  if (minLen < 3) return false;
  const setB = new Set(toksB);
  let shared = 0;
  for (let i = 0; i < toksA.length; i++) {
    if (setB.has(toksA[i]!)) shared += 1;
  }
  return shared >= 3 && shared / minLen >= 0.7;
}

function pointInsideRects(
  rects: readonly UniOverlayRect[],
  x: number,
  y: number,
  pad = 4,
): boolean {
  for (let i = 0; i < rects.length; i++) {
    const r = rects[i]!;
    if (x >= r.x0 - pad && x <= r.x1 + pad && y >= r.y0 - pad && y <= r.y1 + pad) {
      return true;
    }
  }
  return false;
}

function formatCalloutLines(
  hoveredCell: UniPickIdentity | null | undefined,
  selectedPartId: string | null | undefined,
): { title: string; detail: string; partId: string | null } | null {
  if (hoveredCell) {
    const parts: string[] = [];
    if (hoveredCell.layerIndex !== null) parts.push(`L${hoveredCell.layerIndex}`);
    if (hoveredCell.branch !== null) parts.push(hoveredCell.branch.toUpperCase());
    if (hoveredCell.qHeadIndex !== null) parts.push(`Q${hoveredCell.qHeadIndex}`);
    if (hoveredCell.kvHeadIndex !== null) parts.push(`KV${hoveredCell.kvHeadIndex}`);
    if (hoveredCell.cfgBatchRow !== null) parts.push(`CFG${hoveredCell.cfgBatchRow}`);
    if (hoveredCell.rotaryPlane !== null) parts.push(`P${hoveredCell.rotaryPlane}`);
    if (hoveredCell.treeDepth !== null) parts.push(`D${hoveredCell.treeDepth}`);
    if (hoveredCell.row !== null && hoveredCell.col !== null) {
      parts.push(`[${hoveredCell.row},${hoveredCell.col}]`);
    } else if (hoveredCell.tokenIndex !== null) {
      parts.push(`t${hoveredCell.tokenIndex}`);
    }
    if (hoveredCell.keyIndex != null) {
      parts.push(`k${hoveredCell.keyIndex}`);
    }
    const keyWin = parseUniKeyWindowTag(hoveredCell.semanticTag);
    if (keyWin?.isWindowed) {
      parts.push(keyWin.label);
    }
    const title = hoveredCell.tensorKey ?? hoveredCell.partId ?? hoveredCell.viewMode;
    const detail = parts.length > 0 ? parts.join(' · ') : (hoveredCell.semanticTag ?? '');
    return {
      title,
      detail,
      partId: hoveredCell.partId ?? selectedPartId ?? null,
    };
  }
  if (selectedPartId) {
    return {
      title: selectedPartId,
      detail: 'Selected',
      partId: selectedPartId,
    };
  }
  return null;
}

function findCalloutWorldPos(
  scene: UniSpatialScene,
  partId: string | null,
): readonly [number, number, number] | null {
  if (partId) {
    for (let i = 0; i < scene.landmarks.length; i++) {
      const lm = scene.landmarks[i]!;
      if (lm.partId === partId || lm.id === partId) {
        return lm.world;
      }
    }
    for (let i = 0; i < scene.pickBoxes.length; i++) {
      const pb = scene.pickBoxes[i]!;
      if (pb.partId === partId) {
        return [
          (pb.min[0] + pb.max[0]) * 0.5,
          (pb.min[1] + pb.max[1]) * 0.5,
          (pb.min[2] + pb.max[2]) * 0.5,
        ];
      }
    }
  }
  if (scene.overlayAnchors.length > 0) {
    return scene.overlayAnchors[0]!.worldPos;
  }
  return null;
}

/**
 * Pooled DOM + SVG 3D-to-2D overlay mounted inside `host`.
 * Zero per-frame element creation during `update()`.
 */
export class UniSpatialOverlay {
  private readonly host: HTMLElement;
  private readonly root: HTMLDivElement;
  private readonly svg: SVGSVGElement;
  private readonly labelLayer: HTMLDivElement;

  private readonly leaderPath: SVGPathElement;
  private readonly caliperPath: SVGPathElement;
  private readonly calloutLeaderPath: SVGPathElement;
  private readonly calloutAnchorDot: SVGCircleElement;

  private readonly pillPool: HTMLDivElement[] = [];
  private readonly caliperLabelPool: HTMLDivElement[] = [];
  private readonly cellNumPool: HTMLDivElement[] = [];

  private readonly calloutPill: HTMLDivElement;
  private readonly calloutTitleEl: HTMLSpanElement;
  private readonly calloutDetailEl: HTMLSpanElement;

  private activeCellNumNodeCount = 0;
  private disposed = false;

  constructor(host: HTMLElement, options?: UniSpatialOverlayOptions) {
    this.host = host;

    this.root = document.createElement('div');
    this.root.className = 'uni-ov-root';
    this.root.dataset.testid = 'uni-spatial-overlay';
    this.root.style.pointerEvents = 'none';

    this.svg = document.createElementNS(SVG_NS, 'svg');
    this.svg.setAttribute('class', 'uni-ov-svg');
    this.svg.setAttribute('aria-hidden', 'true');
    this.svg.style.pointerEvents = 'none';

    this.leaderPath = document.createElementNS(SVG_NS, 'path');
    this.leaderPath.setAttribute('class', 'uni-ov-leader-line');

    this.caliperPath = document.createElementNS(SVG_NS, 'path');
    this.caliperPath.setAttribute('class', 'uni-ov-caliper-line');

    this.calloutLeaderPath = document.createElementNS(SVG_NS, 'path');
    this.calloutLeaderPath.setAttribute('class', 'uni-ov-callout-leader');

    this.calloutAnchorDot = document.createElementNS(SVG_NS, 'circle');
    this.calloutAnchorDot.setAttribute('class', 'uni-ov-callout-dot');
    this.calloutAnchorDot.setAttribute('r', '3.2');
    this.calloutAnchorDot.style.display = 'none';

    this.svg.append(
      this.leaderPath,
      this.caliperPath,
      this.calloutLeaderPath,
      this.calloutAnchorDot,
    );

    this.labelLayer = document.createElement('div');
    this.labelLayer.className = 'uni-ov-labels';
    this.labelLayer.style.pointerEvents = 'none';

    for (let i = 0; i < PILL_POOL_CAPACITY; i++) {
      const pill = document.createElement('div');
      pill.className = 'uni-ov-pill';
      pill.style.display = 'none';
      this.labelLayer.appendChild(pill);
      this.pillPool.push(pill);
    }

    for (let i = 0; i < CALIPER_POOL_CAPACITY; i++) {
      const cal = document.createElement('div');
      cal.className = 'uni-ov-caliper-label';
      cal.style.display = 'none';
      this.labelLayer.appendChild(cal);
      this.caliperLabelPool.push(cal);
    }

    const cellNumCapacity = computeOverlayCellNumBudget(
      UNI_MAX_OVERLAY_CELL_NUM_NODES,
      options?.maxCellNumNodes,
    );
    for (let i = 0; i < cellNumCapacity; i++) {
      const cellEl = document.createElement('div');
      cellEl.className = 'uni-ov-cell-num';
      cellEl.style.display = 'none';
      this.labelLayer.appendChild(cellEl);
      this.cellNumPool.push(cellEl);
    }

    this.calloutPill = document.createElement('div');
    this.calloutPill.className = 'uni-ov-callout';
    this.calloutPill.dataset.testid = 'uni-ov-callout';
    this.calloutPill.style.display = 'none';

    this.calloutTitleEl = document.createElement('span');
    this.calloutTitleEl.className = 'uni-ov-callout-title';
    this.calloutDetailEl = document.createElement('span');
    this.calloutDetailEl.className = 'uni-ov-callout-detail';
    this.calloutPill.append(this.calloutTitleEl, this.calloutDetailEl);
    this.labelLayer.appendChild(this.calloutPill);

    this.root.append(this.svg, this.labelLayer);
    this.host.appendChild(this.root);
  }

  getActiveCellNumNodeCount(): number {
    return this.activeCellNumNodeCount;
  }

  getCellNumPoolCapacity(): number {
    return this.cellNumPool.length;
  }

  hideAll(): void {
    this.activeCellNumNodeCount = 0;

    for (let i = 0; i < this.pillPool.length; i++) {
      const el = this.pillPool[i]!;
      el.style.display = 'none';
      el.className = 'uni-ov-pill';
    }
    for (let i = 0; i < this.caliperLabelPool.length; i++) {
      const el = this.caliperLabelPool[i]!;
      el.style.display = 'none';
    }
    for (let i = 0; i < this.cellNumPool.length; i++) {
      const el = this.cellNumPool[i]!;
      el.style.display = 'none';
      el.className = 'uni-ov-cell-num';
    }

    this.calloutPill.style.display = 'none';
    this.leaderPath.setAttribute('d', '');
    this.caliperPath.setAttribute('d', '');
    this.calloutLeaderPath.setAttribute('d', '');
    this.calloutAnchorDot.style.display = 'none';
  }

  update(input: UniSpatialOverlayUpdateInput): void {
    if (this.disposed) return;
    this.hideAll();

    const { scene, snapshot } = input;
    const { hostWidth, hostHeight } = snapshot.metrics;
    this.svg.setAttribute('viewBox', `0 0 ${hostWidth} ${hostHeight}`);

    const minY = Math.max(8, input.topInsetPx ?? 12);
    const maxY = Math.max(minY + 48, hostHeight - Math.max(10, input.bottomInsetPx ?? 16));
    const hudAvoidRects: UniOverlayRect[] = [];
    const occupied: UniOverlayRect[] = [];
    if (input.avoidRects) {
      for (let i = 0; i < input.avoidRects.length; i++) {
        const r = input.avoidRects[i]!;
        hudAvoidRects.push(r);
        occupied.push(r);
      }
    }

    const leaderSegs: string[] = [];
    const caliperSegs: string[] = [];
    const activePart = input.hoveredCell?.partId ?? input.selectedPartId ?? null;

    // Pre-scan visible anchor horizontal span so side-flanked labels clear central 3D RG32F plates
    let projMinX = hostWidth;
    let projMaxX = 0;
    let projMinY = hostHeight;
    let projMaxY = 0;
    let projCount = 0;
    for (let i = 0; i < scene.landmarks.length; i++) {
      const p = projectWorldToHostCss(scene.landmarks[i]!.world, snapshot);
      if (p.visible && p.x >= 0 && p.x <= hostWidth && p.y >= minY - 24 && p.y <= maxY + 24) {
        if (p.x < projMinX) projMinX = p.x;
        if (p.x > projMaxX) projMaxX = p.x;
        if (p.y < projMinY) projMinY = p.y;
        if (p.y > projMaxY) projMaxY = p.y;
        projCount += 1;
      }
    }
    for (let i = 0; i < scene.overlayAnchors.length; i++) {
      const w = scene.overlayAnchors[i]!.worldPos;
      const p = projectWorldToHostCss([w[0], w[1], w[2]], snapshot);
      if (p.visible && p.x >= 0 && p.x <= hostWidth && p.y >= minY - 24 && p.y <= maxY + 24) {
        if (p.x < projMinX) projMinX = p.x;
        if (p.x > projMaxX) projMaxX = p.x;
        if (p.y < projMinY) projMinY = p.y;
        if (p.y > projMaxY) projMaxY = p.y;
        projCount += 1;
      }
    }
    const sceneMidX = projCount > 0 ? (projMinX + projMaxX) * 0.5 : hostWidth * 0.5;
    const plateHalfClearance = projCount > 0 ? clamp((projMaxX - projMinX) * 0.24, 34, 96) : 52;

    // Reserve the projected spine, including the outer edges of the bookends.
    // The same rectangle guides leader placement and blocks caliper text.
    const towerRect = scene.viewMode === 'macro' && projCount > 0
      ? { x0: projMinX - 43, y0: projMinY - 10, x1: projMaxX + 43, y1: projMaxY + 12 }
      : null;

    // Keep the projected PCA sphere and scalar plates free of captions while
    // orbiting. The sky above the sphere remains available for the schedule.
    const cloud = scene.glass?.cloud;
    const cloudTop = cloud ? add3(cloud.center, scale3(snapshot.basis.up, cloud.radius)) : null;
    let cloudRect: UniOverlayRect | null = null;
    if (cloud && cloudTop && scene.glass) {
      const p = projectWorldToHostCss(cloud.center, snapshot);
      const radius = p.y - projectWorldToHostCss(cloudTop, snapshot).y;
      cloudRect = { x0: p.x - radius, x1: p.x + radius, y0: p.y - radius, y1: p.y + radius };
      occupied.push(cloudRect);
      for (const slab of scene.glass.slabs) {
        const c = projectWorldToHostCss(slab.center, snapshot);
        const [w, h, depth] = slab.extent;
        const sx = snapshot.basis.right, sy = snapshot.basis.up;
        const dx = radius / cloud.radius * (Math.abs(sx[0]) * w + Math.abs(sx[2]) * depth) * 0.5;
        const dy = radius / cloud.radius *
          (Math.abs(sy[0]) * w + Math.abs(sy[1]) * h + Math.abs(sy[2]) * depth) * 0.5;
        occupied.push({ x0: c.x - dx, x1: c.x + dx, y0: c.y - dy, y1: c.y + dy });
      }
    }

    // The joint attention sheets span the width of the stage. Their anchors
    // describe one edge only, so project the full board before placing labels.
    let jointBoard: UniOverlayRect | null = null;
    if (scene.viewMode === 'joint_attn') {
      const corners = aabbCorners(scene.fitBounds).map(p => projectWorldToHostCss(p, snapshot));
      const xs = corners.map(p => p.x);
      const ys = corners.map(p => p.y);
      const y0 = Math.min(...ys), y1 = Math.max(...ys);
      // Return to local annotations when zoomed in past the exterior rows.
      if (corners.every(p => p.visible) && y1 - y0 < maxY - minY - 100) {
        jointBoard = { x0: Math.min(...xs), x1: Math.max(...xs), y0, y1 };
      }
    }
    const sheetRect = !towerRect && !cloud && hostWidth < 600 && projCount > 0
      ? { x0: projMinX - 12, y0: projMinY - 18, x1: projMaxX + 12, y1: projMaxY + 18 }
      : null;
    const sceneRect = towerRect ?? jointBoard ?? sheetRect;

    // Place the live callout first so lower-priority labels yield to it.
    const callout = formatCalloutLines(input.hoveredCell, input.selectedPartId);
    if (callout) {
      const isHoverActive = Boolean(input.hoveredCell);
      const worldTarget = findCalloutWorldPos(scene, callout.partId);
      const pt = worldTarget
        ? projectWorldToHostCss([worldTarget[0], worldTarget[1], worldTarget[2]], snapshot)
        : null;
      const titleW = estimateTextWidth(callout.title, 6.6);
      const detailW = estimateTextWidth(callout.detail, 6.0);
      const cardW = clamp(Math.max(titleW, detailW) + 22, 132, Math.max(160, hostWidth - 24));
      const cardH = callout.detail ? 44 : 28;

      const anchorX = pt && pt.visible ? clamp(pt.x, 12, hostWidth - 12) : hostWidth - 24;
      const anchorY = pt && pt.visible ? clamp(pt.y, minY, maxY) : minY + 12;

      const anchorHiddenByHud =
        !isHoverActive && pt && pt.visible && pointInsideRects(hudAvoidRects, anchorX, anchorY, 4);
      if (!anchorHiddenByHud) {
        const { x: cx, y: cy } = pickPopoverPlacement({
          anchorX, anchorY, width: cardW, height: cardH, hostWidth, minY, maxY,
          avoidRects: occupied, targetSheetRect: sceneRect ?? cloudRect,
        });
        if (isHoverActive || !overlapsAny(occupied, cx, cy, cx + cardW, cy + cardH)) {
          this.calloutTitleEl.textContent = callout.title;
          this.calloutDetailEl.textContent = callout.detail;
          this.calloutDetailEl.style.display = callout.detail ? 'inline' : 'none';
          this.calloutPill.style.display = 'flex';
          this.calloutPill.style.transform = `translate3d(${Math.round(cx)}px, ${Math.round(cy)}px, 0)`;

          const calloutRect: UniOverlayRect = { x0: cx, y0: cy, x1: cx + cardW, y1: cy + cardH };
          occupied.push(calloutRect);

          if (pt && pt.visible) {
            const seg = buildElbowLeaderPath(anchorX, anchorY, calloutRect);
            if (seg) this.calloutLeaderPath.setAttribute('d', seg);
            this.calloutAnchorDot.setAttribute('cx', anchorX.toFixed(1));
            this.calloutAnchorDot.setAttribute('cy', anchorY.toFixed(1));
            this.calloutAnchorDot.style.display = 'inline';
          }
        }
      }
    }

    if (sceneRect) occupied.push(sceneRect);

    const placedLabels: { readonly label: string; readonly ax: number; readonly ay: number }[] = [];
    let pillCursor = 0;
    let sideToggle = 0;

    const placePill = (
      label: string,
      sublabel: string | undefined,
      worldPos: readonly [number, number, number],
      toneClass: string,
      align: LandmarkAnchor['align'] | undefined,
      isActive: boolean,
      badge?: string,
      preferSideFlank = false,
    ): void => {
      if (pillCursor >= this.pillPool.length) return;
      const pt = projectWorldToHostCss([worldPos[0], worldPos[1], worldPos[2]], snapshot);
      if (!pt.visible || pt.x < -30 || pt.x > hostWidth + 30 || pt.y < minY - 24 || pt.y > maxY + 24) {
        return;
      }

      const display = badge ? `${label} · ${badge}` : label;

      // Joint landmarks are distinct tensors even when their head and shape
      // tokens match (e.g. Scores and Softmax). Only deduplicate extra anchors.
      if (!isActive && (!jointBoard || preferSideFlank)) {
        for (let i = 0; i < placedLabels.length; i++) {
          const prev = placedLabels[i]!;
          if (
            Math.hypot(pt.x - prev.ax, pt.y - prev.ay) <= 150 &&
            areOverlayLabelsRedundant(display, prev.label)
          ) {
            return;
          }
        }
      }

      const w = estimateTextWidth(display, 6.1) + 16;
      if (w > hostWidth - 16) return;
      const h = 18;
      const gap = 10;

      const maxX = Math.max(8, hostWidth - w - 8);
      const maxTopY = Math.max(minY, maxY - h);

      // Determine side preference for flanking away from central 3D tensor plates
      let flankLeft = pt.x < sceneMidX - 10;
      if (Math.abs(pt.x - sceneMidX) <= 10) {
        flankLeft = sideToggle % 2 === 0;
        sideToggle += 1;
      }

      const nearLeftX = clamp(pt.x - w - plateHalfClearance, 8, maxX);
      const nearRightX = clamp(pt.x + plateHalfClearance, 8, maxX);

      let idealX = pt.x - w * 0.5;
      let idealY = pt.y - h - gap;
      if (towerRect && hostWidth < 600) {
        // Towers fill the phone horizontally. Put their names over the
        // corresponding bookends and the execution summary below.
        const top = worldPos[1] >= 0;
        idealX = hostWidth * (flankLeft ? 0.26 : 0.74) - w * 0.5;
        idealY = top ? towerRect.y0 - h - gap : towerRect.y1 + gap;
      } else if (towerRect) {
        // Keep leaders on the same side as their projected tower. If several
        // bookends share a row, stack captions before trying the opposite side.
        idealX = flankLeft ? towerRect.x0 - w - gap : towerRect.x1 + gap;
        idealY = pt.y - h * 0.5;
        for (const dy of [0, -24, 24, -48, 48]) {
          const y = idealY + dy;
          if (y < minY || y > maxTopY || overlapsAny(occupied, idealX, y, idealX + w, y + h)) continue;
          idealY = y;
          break;
        }
      } else if (jointBoard) {
        // Keep each leader vertical. Falling back to the opposite corner
        // would draw long diagonals through unrelated operations after orbit.
        const middle = projectWorldToHostCss([worldPos[0], 0, 0], snapshot);
        const below = pt.y > middle.y;
        idealY = below ? jointBoard.y1 + gap : jointBoard.y0 - h - gap;
        idealX = clamp(idealX, 8, maxX);
        if (overlapsAny(occupied, idealX, idealY, idealX + w, idealY + h)) {
          idealY += (below ? 1 : -1) * (h + 5);
        }
      } else if (sheetRect) {
        idealY = preferSideFlank ? sheetRect.y1 + gap : sheetRect.y0 - h - gap;
      } else if (preferSideFlank && !isActive) {
        idealX = flankLeft ? nearLeftX : nearRightX;
        idealY = pt.y - h * 0.5;
      } else if (align === 'left') {
        idealX = pt.x - w - gap;
        idealY = pt.y - h * 0.5;
      } else if (align === 'right') {
        idealX = pt.x + gap;
        idealY = pt.y - h * 0.5;
      } else if (align === 'bottom') {
        idealX = pt.x - w * 0.5;
        idealY = pt.y + gap;
      }

      let lx = clamp(idealX, 8, maxX);
      let ly = clamp(idealY, minY, maxTopY);

      if (overlapsAny(occupied, lx, ly, lx + w, ly + h)) {
        if (jointBoard) return;
        const candidate = pickPopoverPlacement({
          anchorX: pt.x, anchorY: pt.y, width: w, height: h,
          hostWidth, minY, maxY, occupied, targetSheetRect: sceneRect,
        });
        lx = candidate.x;
        ly = candidate.y;
        if (overlapsAny(occupied, lx, ly, lx + w, ly + h)) return;
        if (towerRect && Math.abs(ly - pt.y) > 100) return;
      }

      const el = this.pillPool[pillCursor++]!;
      el.className = `uni-ov-pill ${toneClass}${isActive ? ' is-active' : ''}`;
      el.textContent = display;
      el.title = sublabel ? `${display} — ${sublabel}` : display;
      el.style.display = 'inline-flex';
      el.style.transform = `translate3d(${Math.round(lx)}px, ${Math.round(ly)}px, 0)`;

      const rect: UniOverlayRect = { x0: lx, y0: ly, x1: lx + w, y1: ly + h };
      occupied.push(rect);
      placedLabels.push({ label: display, ax: pt.x, ay: pt.y });

      const seg = buildElbowLeaderPath(clamp(pt.x, 4, hostWidth - 4), clamp(pt.y, minY, maxY), rect);
      if (seg) leaderSegs.push(seg);
    };

    // 1. Project scene landmarks (primary first)
    const priority = (lm: LandmarkAnchor) => {
      if (lm.partId && lm.partId === activePart) return 3;
      if (jointBoard && (lm.partId === 'scores_selected' || lm.partId === 'softmax_selected')) return 2;
      return lm.tier === 'detail' ? 0 : 1;
    };
    const landmarks = [...scene.landmarks].sort((a, b) => priority(b) - priority(a));
    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i]!;
      const isAct = Boolean(lm.partId && lm.partId === activePart);
      if (jointBoard && lm.tier === 'detail' && !isAct) continue;
      if (towerRect && hostWidth < 600 && !isAct) {
        // Narrow stages have room for the shorter, color-coded anchors below.
        continue;
      }
      const toneClass = lm.tone ? `uni-ov-tone--${lm.tone}` : 'uni-ov-tone--default';
      const world = lm.id === 'lm_codebook_pca_cloud' && cloudTop ? cloudTop : lm.world;
      placePill(lm.label, lm.sublabel, world, toneClass, lm.align, isAct);
    }

    // 2. Project scene overlayAnchors (side-flanked so central RG32F heatmaps stay clearly readable)
    for (let i = 0; !cloud && i < scene.overlayAnchors.length; i++) {
      const anchor: UniOverlayAnchor = scene.overlayAnchors[i]!;
      const isAct = anchor.id === activePart;
      if (towerRect && hostWidth >= 600 && !isAct && anchor.id !== 'anchor-joint-band') {
        // The primary tower, split and D5 landmarks already describe these anchors.
        continue;
      }
      const toneClass = anchor.tone ? `uni-ov-tone--${anchor.tone}` : 'uni-ov-tone--default';
      const compact = towerRect && hostWidth < 600;
      if (compact && anchor.id !== 'anchor-u-tower' && anchor.id !== 'anchor-g-tower'
          && anchor.id !== 'anchor-d5-comparison') continue;
      placePill(
        compact ? compactMacroLabel(anchor) : anchor.label,
        anchor.sublabel,
        anchor.worldPos,
        toneClass,
        'top',
        isAct,
        compact ? undefined : anchor.badge,
        true,
      );
    }

    // 3. Project dimension calipers
    let caliperCursor = 0;
    for (let i = 0; i < scene.calipers.length; i++) {
      const cal = scene.calipers[i]!;
      if (cloud && !cal.partIds?.includes(activePart ?? '')) continue;
      const pa = projectWorldToHostCss(cal.aWorld, snapshot);
      const pb = projectWorldToHostCss(cal.bWorld, snapshot);
      if (!pa.visible || !pb.visible) continue;
      if (Math.hypot(pb.x - pa.x, pb.y - pa.y) < (cal.minPixels ?? 48)) continue;

      const off = cal.offsetPx ?? 8;
      const ax = clamp(pa.x, 8, hostWidth - 8);
      const ay = clamp(pa.y + off, minY, maxY);
      const bx = clamp(pb.x, 8, hostWidth - 8);
      const by = clamp(pb.y + off, minY, maxY);

      caliperSegs.push(
        `M${ax.toFixed(1)},${(ay - 3).toFixed(1)}L${ax.toFixed(1)},${(ay + 3).toFixed(1)}` +
          `M${ax.toFixed(1)},${ay.toFixed(1)}L${bx.toFixed(1)},${by.toFixed(1)}` +
          `M${bx.toFixed(1)},${(by - 3).toFixed(1)}L${bx.toFixed(1)},${(by + 3).toFixed(1)}`,
      );

      if (caliperCursor < this.caliperLabelPool.length) {
        const w = estimateTextWidth(cal.label, 6.0) + 12;
        const h = 16;
        const mx = clamp((ax + bx) * 0.5 - w * 0.5, 8, Math.max(8, hostWidth - w - 8));
        const my = clamp((ay + by) * 0.5 + 4, minY, Math.max(minY, maxY - h));
        if (!overlapsAny(occupied, mx, my, mx + w, my + h)) {
          const calEl = this.caliperLabelPool[caliperCursor++]!;
          calEl.textContent = cal.label;
          calEl.style.display = 'inline-flex';
          calEl.style.transform = `translate3d(${Math.round(mx)}px, ${Math.round(my)}px, 0)`;
          occupied.push({ x0: mx, y0: my, x1: mx + w, y1: my + h });
        }
      }
    }

    if (sceneRect) occupied.splice(occupied.indexOf(sceneRect), 1);

    // 4. Project bounded cell-number / KV-tick readout nodes (strictly <= 64)
    const maxBudget = computeOverlayCellNumBudget(
      scene.kvDepthTicks.length,
      this.cellNumPool.length,
    );
    let cellNumCursor = 0;
    for (let i = 0; i < scene.kvDepthTicks.length && cellNumCursor < maxBudget; i++) {
      const tick = scene.kvDepthTicks[i]!;
      const pt = projectWorldToHostCss(tick.world, snapshot);
      if (!pt.visible || pt.x < 8 || pt.x > hostWidth - 20 || pt.y < minY || pt.y > maxY) {
        continue;
      }
      const isBoundary = tick.token === 16;
      const text = isBoundary ? 'p=16·L4' : `${tick.token}`;
      const w = estimateTextWidth(text, 6.0) + 8;
      const h = 14;
      const lx = clamp(pt.x + 3, 8, Math.max(8, hostWidth - w - 8));
      // At overview scale the numbers would completely cover the KV slots.
      const ly = clamp(pt.y + (jointBoard ? 6 : -h * 0.5), minY, Math.max(minY, maxY - h));
      if (overlapsAny(occupied, lx, ly, lx + w, ly + h)) {
        continue;
      }
      const cellEl = this.cellNumPool[cellNumCursor++]!;
      cellEl.textContent = text;
      cellEl.className = isBoundary ? 'uni-ov-cell-num is-boundary' : 'uni-ov-cell-num';
      cellEl.style.display = 'inline-flex';
      cellEl.style.transform = `translate3d(${Math.round(lx)}px, ${Math.round(ly)}px, 0)`;
      occupied.push({ x0: lx, y0: ly, x1: lx + w, y1: ly + h });
    }
    this.activeCellNumNodeCount = cellNumCursor;

    this.leaderPath.setAttribute('d', leaderSegs.join(''));
    this.caliperPath.setAttribute('d', caliperSegs.join(''));
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.hideAll();
    if (this.root.parentNode === this.host) {
      this.host.removeChild(this.root);
    }
  }
}

export type { CameraSnapshot };
