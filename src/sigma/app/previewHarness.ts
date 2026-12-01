/**
 * Standalone Dev WebGL2 Preview Harness for NVIDIA Nemotron-Labs-Sigma (3B / 8B)
 * (`src/sigma/app/previewHarness.ts`).
 *
 * Renders all 4 True-3D Hero Views (`macro`, `representation`, `steering`, `formation`)
 * live in Playwright Chromium WebGL2 for Qualitative Visual Acceptance Gate 1
 * (`SIGMA0_ARCHITECTURE_AUDIT.md` §11.1, §13.3) with ZERO edits to `vite.config.ts`,
 * `src/render/*`, `src/shared/*`, `src/scene/*`, or any sibling 5-way MPA file.
 *
 * Architectural Guarantees:
 *   - 5 unchanged frozen `src/render/*` passes (`RenderDevice`, `SolidsPass`, `LinesPass`,
 *     `RibbonsPass`, `FlatFlowRibbonsPass`, `SheetsPass`) with `#F7F8FA` clear color
 *     `(0.9686, 0.9725, 0.9804, 1.0)` and content-addressed `RG32F` atlas upload.
 *   - Camera fitted cleanly from `scene.cameraPreset` via `fitOpBoundsCamera` +
 *     `buildCameraSnapshot`, with live `scene.sortTranslucentForCamera(snapshot.eye)` before
 *     uploading `FlatFlowRibbonsPass` so translucent cones, shells & braids render cleanly
 *     back-to-front with zero z-fighting.
 *   - Strict idle-RAF discipline (`rafActive === false` at rest once settled).
 *   - Pixel-accurate 2D greedy bounding-box overlap rejection for projected 3D landmark pills
 *     (zero pill-to-pill overlap, zero HUD overlap, zero viewport clipping).
 *   - Zero literal `Infinity`, `∞`, `NaN`, or `undefined` anywhere in rendered DOM text.
 *
 * 100% clean-room original TypeScript — zero runtime deps, zero sibling imports.
 */

import {
  buildCameraSnapshot,
  fitOpBoundsCamera,
  makeViewportMetrics,
  MAX_CAMERA_DISTANCE,
  MIN_CAMERA_DISTANCE,
  orbitCameraByCssDelta,
  panCameraByCssDelta,
  projectWorldToHostCss,
  zoomPerspectiveDistance,
  type CameraPose,
  type CameraSnapshot,
  type ViewportMetrics,
} from '../../render/camera';
import { RenderDevice } from '../../render/device';
import { LinesPass } from '../../render/lines';
import type { LandmarkAnchor, Vec3 } from '../../render/primitives';
import { FlatFlowRibbonsPass, RibbonsPass } from '../../render/ribbons';
import { SheetsPass } from '../../render/sheets';
import { SolidsPass } from '../../render/solids';
import { buildSigmaSpatialScene } from '../scene';
import {
  findForbiddenSigmaString,
  formatSigmaFixed,
  SIGMA_COLOR_HEX,
} from '../scene/provenance';
import {
  DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS,
  DEFAULT_SIGMA_MACRO_SCENE_OPTIONS,
  DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS,
  DEFAULT_SIGMA_STEERING_SCENE_OPTIONS,
  SIGMA_SPATIAL_3D_VIEW_IDS,
  type SigmaFormationZAxisMode,
  type SigmaRepresentationStage,
  type SigmaSpatial3DViewId,
  type SigmaSpatialScene,
  type SigmaSteeringSubtab,
} from '../scene/types';
import { createSigmaSession, type SigmaSession } from '../session';
import { SIGMA_BOS_TOKEN_ID } from '../spec';
import type { SigmaModelScale, SigmaTrajectorySource } from '../types';

// ============================================================================
// CONSTANTS & TYPES
// ============================================================================

/** Exact `#F7F8FA` editorial drafting-table clear color (`247/255, 248/255, 250/255, 1.0`). */
const CLEAR_RGBA = Object.freeze([0.9686, 0.9725, 0.9804, 1.0] as const);

/** Short deterministic prompt (`<s> the model stream latent sphere`) for live trajectories. */
const PREVIEW_PROMPT_TOKENS: readonly number[] = Object.freeze([
  SIGMA_BOS_TOKEN_ID,
  6,  // 'the'
  64, // 'model'
  67, // 'stream'
  70, // 'latent'
  75, // 'sphere'
]);

const VIEW_TABS: readonly {
  readonly id: SigmaSpatial3DViewId;
  readonly num: string;
  readonly label: string;
}[] = Object.freeze([
  { id: 'macro', num: '1', label: 'Macro' },
  { id: 'representation', num: '2', label: 'Representation' },
  { id: 'steering', num: '3', label: 'Steering' },
  { id: 'formation', num: '4', label: 'Formation' },
]);

const LANDMARK_GUTTER_PX = 6;
const VIEWPORT_MARGIN_X = 12;
const VIEWPORT_MARGIN_Y = 10;

interface ScreenRect {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

interface SoftKeepOutZone {
  readonly rect: ScreenRect;
  readonly weight: number;
}

interface LeaderSegment {
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
}

interface PillCandidate {
  readonly x: number;
  readonly y: number;
  readonly alignPenalty: number;
}

interface PreviewInternalState {
  viewId: SigmaSpatial3DViewId;
  scale: SigmaModelScale;
  pruneLayerNL: boolean;
  disableOutputPrior: boolean;
  representationStage: SigmaRepresentationStage;
  representationA11: boolean;
  steeringSubtab: SigmaSteeringSubtab;
  steeringW: number;
  steeringTau: number;
  formationAxis: SigmaFormationZAxisMode;
  formationStrideS: number;
  formationSource: SigmaTrajectorySource;
}

export interface SigmaPreviewStateSnapshot {
  readonly viewId: SigmaSpatial3DViewId;
  readonly scale: SigmaModelScale;
  readonly pruneLayerNL: boolean;
  readonly disableOutputPrior: boolean;
  readonly representationStage: SigmaRepresentationStage;
  readonly representationA11: boolean;
  readonly steeringSubtab: SigmaSteeringSubtab;
  readonly steeringW: number;
  readonly steeringTau: number;
  readonly formationAxis: SigmaFormationZAxisMode;
  readonly formationStrideS: number;
  readonly formationSource: SigmaTrajectorySource;
  readonly rafActive: boolean;
  readonly glErrorCount: number;
  readonly atlasWidth: number;
  readonly atlasHeight: number;
  readonly atlasByteLength: number;
  readonly atlasUploadCount: number;
  readonly atlasContentKey: string;
  readonly solidCount: number;
  readonly lineCount: number;
  readonly ribbonCount: number;
  readonly sheetCount: number;
  readonly flatFlowTriangleCount: number;
  readonly landmarkTotal: number;
  readonly landmarkVisibleCount: number;
  readonly provenanceBadges: readonly string[];
  readonly forbiddenStringCount: number;
  readonly cameraPose: {
    readonly target: readonly [number, number, number];
    readonly azimuthDeg: number;
    readonly elevationDeg: number;
    readonly distance: number;
    readonly fovDeg: number;
  } | null;
}

export interface SigmaPreviewDebugHandle {
  setView(viewId: SigmaSpatial3DViewId): SigmaPreviewStateSnapshot;
  setScale(scale: SigmaModelScale): SigmaPreviewStateSnapshot;
  setRepresentationStage(stage: SigmaRepresentationStage): SigmaPreviewStateSnapshot;
  setRepresentationA11(on: boolean): SigmaPreviewStateSnapshot;
  setSteeringSubtab(subtab: SigmaSteeringSubtab): SigmaPreviewStateSnapshot;
  setFormationAxis(axis: SigmaFormationZAxisMode): SigmaPreviewStateSnapshot;
  getGlErrorCount(): number;
  isRafActive(): boolean;
  getState(): SigmaPreviewStateSnapshot;
  waitSettled(): Promise<void>;
  setMacroPruneLayerNL(pruned: boolean): SigmaPreviewStateSnapshot;
  setSteeringParams(w: number, tau: number): SigmaPreviewStateSnapshot;
  setFormationStride(strideS: number): SigmaPreviewStateSnapshot;
  setFormationSource(source: SigmaTrajectorySource): SigmaPreviewStateSnapshot;
  resetCamera(): SigmaPreviewStateSnapshot;
}

declare global {
  interface Window {
    __sigmaPreviewDebug?: SigmaPreviewDebugHandle;
  }
}

interface GlPassesBundle {
  readonly device: RenderDevice;
  readonly solids: SolidsPass;
  readonly lines: LinesPass;
  readonly ribbons: RibbonsPass;
  readonly flatFlow: FlatFlowRibbonsPass;
  readonly sheets: SheetsPass;
}

interface PooledLandmarkNode {
  readonly root: HTMLDivElement;
  readonly labelEl: HTMLSpanElement;
  readonly sublabelEl: HTMLSpanElement;
  measuredWidth: number;
  measuredHeight: number;
  lastTextKey: string;
}

// ============================================================================
// CLEAN-STRING GUARD & GEOMETRY HELPERS
// ============================================================================

/** Defensively guarantee ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` enter the DOM. */
function sanitizeUiText(raw: string): string {
  if (findForbiddenSigmaString(raw) === null) {
    return raw;
  }
  return raw
    .replace(/Infinity/gi, 'unbounded')
    .replace(/∞/g, 'unbounded')
    .replace(/\bNaN\b/g, 'n/a')
    .replace(/\bundefined\b/g, 'n/a');
}

function rectsOverlap(a: ScreenRect, b: ScreenRect, pad: number): boolean {
  return !(
    a.x1 + pad <= b.x0 ||
    b.x1 + pad <= a.x0 ||
    a.y1 + pad <= b.y0 ||
    b.y1 + pad <= a.y0
  );
}

function rectWithinBounds(
  r: ScreenRect,
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
): boolean {
  return r.x0 >= minX && r.y0 >= minY && r.x1 <= maxX && r.y1 <= maxY;
}

function rectOverlapArea(a: ScreenRect, b: ScreenRect): number {
  const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
  if (ox <= 0) return 0;
  const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
  if (oy <= 0) return 0;
  return ox * oy;
}

function orient2D(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

function segmentsIntersect(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  dx: number,
  dy: number,
): boolean {
  const d1 = orient2D(ax, ay, bx, by, cx, cy);
  const d2 = orient2D(ax, ay, bx, by, dx, dy);
  const d3 = orient2D(cx, cy, dx, dy, ax, ay);
  const d4 = orient2D(cx, cy, dx, dy, bx, by);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

function segmentIntersectsRect(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  r: ScreenRect,
): boolean {
  const minX = Math.min(x1, x2);
  const maxX = Math.max(x1, x2);
  const minY = Math.min(y1, y2);
  const maxY = Math.max(y1, y2);
  if (maxX < r.x0 || minX > r.x1 || maxY < r.y0 || minY > r.y1) {
    return false;
  }
  if (
    (x1 >= r.x0 && x1 <= r.x1 && y1 >= r.y0 && y1 <= r.y1) ||
    (x2 >= r.x0 && x2 <= r.x1 && y2 >= r.y0 && y2 <= r.y1)
  ) {
    return true;
  }
  return (
    segmentsIntersect(x1, y1, x2, y2, r.x0, r.y0, r.x1, r.y0) ||
    segmentsIntersect(x1, y1, x2, y2, r.x1, r.y0, r.x1, r.y1) ||
    segmentsIntersect(x1, y1, x2, y2, r.x1, r.y1, r.x0, r.y1) ||
    segmentsIntersect(x1, y1, x2, y2, r.x0, r.y1, r.x0, r.y0)
  );
}

function projectWorldAabbToScreenRect(
  min: Vec3,
  max: Vec3,
  snapshot: CameraSnapshot,
  padPx: number,
): ScreenRect | null {
  let sx0 = Number.POSITIVE_INFINITY;
  let sy0 = Number.POSITIVE_INFINITY;
  let sx1 = Number.NEGATIVE_INFINITY;
  let sy1 = Number.NEGATIVE_INFINITY;
  let visibleCount = 0;

  for (let ix = 0; ix <= 1; ix += 1) {
    const x = ix === 0 ? min[0] : max[0];
    for (let iy = 0; iy <= 1; iy += 1) {
      const y = iy === 0 ? min[1] : max[1];
      for (let iz = 0; iz <= 1; iz += 1) {
        const z = iz === 0 ? min[2] : max[2];
        const p = projectWorldToHostCss([x, y, z], snapshot);
        if (p.visible && Number.isFinite(p.x) && Number.isFinite(p.y)) {
          if (p.x < sx0) sx0 = p.x;
          if (p.y < sy0) sy0 = p.y;
          if (p.x > sx1) sx1 = p.x;
          if (p.y > sy1) sy1 = p.y;
          visibleCount += 1;
        }
      }
    }
  }
  if (visibleCount === 0) return null;
  return {
    x0: sx0 - padPx,
    y0: sy0 - padPx,
    x1: sx1 + padPx,
    y1: sy1 + padPx,
  };
}

function dist3(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function makeEl<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = sanitizeUiText(text);
  return node;
}

function makeSvgEl<K extends keyof SVGElementTagNameMap>(tag: K): SVGElementTagNameMap[K] {
  return document.createElementNS('http://www.w3.org/2000/svg', tag);
}

function isValidViewId(value: string): value is SigmaSpatial3DViewId {
  return (SIGMA_SPATIAL_3D_VIEW_IDS as readonly string[]).includes(value);
}

function landmarkToneStroke(tone: LandmarkAnchor['tone']): string {
  if (tone === 'gold') return SIGMA_COLOR_HEX.ochreWeir;
  if (tone === 'cyan') return SIGMA_COLOR_HEX.tealPrunedLive;
  if (tone === 'muted') return SIGMA_COLOR_HEX.otherMassSlate;
  return SIGMA_COLOR_HEX.stream1Cobalt;
}

// ============================================================================
// MAIN STANDALONE PREVIEW HARNESS
// ============================================================================

export function mountSigmaPreviewHarness(host: HTMLElement): SigmaPreviewDebugHandle {
  host.innerHTML = '';

  // 1. Live SigmaSession: prefilled + stepped once in Mode A (CFG w=2.0, ST tau=0.75)
  //    so all 4 Hero 3D Views have real non-trivial trajectories, logits, cones, and braids.
  const session: SigmaSession = createSigmaSession({
    modelScale: '3b',
    mode: 'A',
    promptTokenIds: PREVIEW_PROMPT_TOKENS,
  });
  session.stepModeA({
    numSteps: 4,
    guidanceScale: DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.w,
    scoreTemp: DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.tau,
    sampler: 'U2_ddim',
    commitStride: DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.commitStrideS,
  });

  const state: PreviewInternalState = {
    viewId: 'macro',
    scale: '3b',
    pruneLayerNL: session.getActiveBranch().policy.pruneLayerNL,
    disableOutputPrior: session.getActiveBranch().policy.disableOutputPrior,
    representationStage: DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.stage,
    representationA11: false,
    steeringSubtab: DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.subtab,
    steeringW: DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.w,
    steeringTau: DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.tau,
    formationAxis: DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.zAxisMode,
    formationStrideS: DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.commitStrideS,
    formationSource: DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.source,
  };

  // 2. DOM Shell: Full-viewport Canvas + SVG Leaders + Landmark Layer + Frosted Top Bar + Telemetry Pill
  const canvas = makeEl('canvas', 'sigma-preview-canvas');
  canvas.dataset.testid = 'sigma-preview-canvas';
  canvas.setAttribute('aria-label', 'NVIDIA Nemotron-Labs-Sigma 3D WebGL2 preview stage');
  host.appendChild(canvas);

  const fallbackEl = makeEl('div', 'sigma-preview-fallback');
  fallbackEl.dataset.testid = 'sigma-preview-fallback';
  fallbackEl.hidden = true;
  host.appendChild(fallbackEl);

  const leaderSvg = makeSvgEl('svg');
  leaderSvg.setAttribute('class', 'sigma-leader-svg');
  leaderSvg.setAttribute('aria-hidden', 'true');
  host.appendChild(leaderSvg);

  const landmarksLayer = makeEl('div', 'sigma-landmarks-layer');
  landmarksLayer.dataset.testid = 'sigma-preview-landmarks';
  host.appendChild(landmarksLayer);

  const topbar = makeEl('header', 'sigma-preview-topbar');
  topbar.dataset.testid = 'sigma-preview-topbar';

  const topbarLeft = makeEl('div', 'sigma-topbar-left');
  topbarLeft.appendChild(makeEl('span', 'sigma-brand-chip', 'SIGMA 3D'));

  const tabsContainer = makeEl('div', 'sigma-view-tabs');
  tabsContainer.setAttribute('role', 'tablist');
  tabsContainer.setAttribute('aria-label', 'Sigma 3D spatial hero views');

  const tabButtons = new Map<SigmaSpatial3DViewId, HTMLButtonElement>();
  for (let i = 0; i < VIEW_TABS.length; i += 1) {
    const tab = VIEW_TABS[i]!;
    const btn = makeEl('button', 'sigma-view-tab');
    btn.type = 'button';
    btn.setAttribute('role', 'tab');
    btn.dataset.viewId = tab.id;
    btn.dataset.testid = `sigma-preview-tab-${tab.id}`;
    btn.append(
      makeEl('span', 'sigma-view-tab-num', tab.num),
      makeEl('span', undefined, tab.label),
    );
    btn.addEventListener('click', () => {
      setViewInternal(tab.id);
    });
    tabButtons.set(tab.id, btn);
    tabsContainer.appendChild(btn);
  }
  topbarLeft.appendChild(tabsContainer);

  const topbarControls = makeEl('div', 'sigma-topbar-controls');
  topbarControls.dataset.testid = 'sigma-preview-controls';

  topbar.append(topbarLeft, topbarControls);
  host.appendChild(topbar);

  const telemetryPill = makeEl('aside', 'sigma-preview-telemetry');
  telemetryPill.dataset.testid = 'sigma-preview-telemetry';
  const badgesRow = makeEl('div', 'sigma-badges-row');
  const metricsRow = makeEl('div', 'sigma-metrics-row');
  telemetryPill.append(badgesRow, metricsRow);
  host.appendChild(telemetryPill);

  const cameraHint = makeEl(
    'div',
    'sigma-camera-hint',
    'Drag: orbit · Shift+Drag: pan · Scroll: zoom · Dbl-click: reset',
  );
  host.appendChild(cameraHint);

  // 3. WebGL2 5-Pass Initialization & Error Accounting
  let glBundle: GlPassesBundle | null = null;
  let glErrorCount = 0;
  let lastAtlasContentKey: string | null = null;
  let atlasUploadCount = 0;
  let lastSortedEye: Vec3 | null = null;
  let sceneDirtyForGl = true;

  function drainGlErrors(): void {
    if (!glBundle || glBundle.device.isLost) return;
    const gl = glBundle.device.gl;
    for (let guard = 0; guard < 16; guard += 1) {
      const err = gl.getError();
      if (err === gl.NO_ERROR) break;
      glErrorCount += 1;
    }
  }

  function initWebGl(): void {
    try {
      const device = new RenderDevice(canvas);
      const gl = device.gl;
      glBundle = {
        device,
        solids: new SolidsPass(gl),
        lines: new LinesPass(gl),
        ribbons: new RibbonsPass(gl),
        flatFlow: new FlatFlowRibbonsPass(gl),
        sheets: new SheetsPass(gl),
      };
      fallbackEl.hidden = true;
      drainGlErrors();
    } catch (err) {
      glBundle = null;
      fallbackEl.hidden = false;
      fallbackEl.textContent = sanitizeUiText(
        err instanceof Error
          ? `WebGL2 context unavailable: ${err.message}`
          : 'WebGL2 context unavailable.',
      );
    }
  }

  initWebGl();

  canvas.addEventListener('webglcontextlost', (ev) => {
    ev.preventDefault();
    if (glBundle) {
      glBundle.device.markLost(true);
    }
    fallbackEl.hidden = false;
    fallbackEl.textContent = 'WebGL2 context lost — awaiting restoration.';
  });

  canvas.addEventListener('webglcontextrestored', () => {
    if (!glBundle) {
      initWebGl();
    } else {
      glBundle.device.markLost(false);
      glBundle.solids.init();
      glBundle.lines.init();
      glBundle.ribbons.init();
      glBundle.flatFlow.init();
      glBundle.sheets.init();
      lastAtlasContentKey = null;
      lastSortedEye = null;
      sceneDirtyForGl = true;
      fallbackEl.hidden = true;
      drainGlErrors();
    }
    requestRender();
  });

  // 4. Scene Building via the Unified Validated 4-View Spatial Dispatcher
  function buildCurrentScene(): SigmaSpatialScene {
    switch (state.viewId) {
      case 'macro': {
        const defaultFocus = state.scale === '8b' ? 17 : DEFAULT_SIGMA_MACRO_SCENE_OPTIONS.focusLayerIndex;
        return buildSigmaSpatialScene('macro', session, {
          focusLayerIndex: defaultFocus,
          ablateLayerIndex: state.pruneLayerNL ? (state.scale === '8b' ? 34 : 26) : null,
          openingBeatMorph: 1.0,
        });
      }
      case 'representation':
        return buildSigmaSpatialScene('representation', session, {
          stage: state.representationStage,
          basisMode: DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.basisMode,
          showA11Proof: state.representationA11,
          a11ScaleC: state.representationA11 ? 2.5 : 1.0,
          progressiveK: DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.progressiveK,
          topKFocus: DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.topKFocus,
        });
      case 'steering':
        return buildSigmaSpatialScene('steering', session, {
          subtab: state.steeringSubtab,
          w: state.steeringW,
          tau: state.steeringTau,
          samplerKind: DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.samplerKind,
        });
      case 'formation':
        return buildSigmaSpatialScene('formation', session, {
          zAxisMode: state.formationAxis,
          commitStrideS: state.formationStrideS,
          source: state.formationSource,
          topKBraids: DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.topKBraids,
        });
    }
  }

  let currentScene: SigmaSpatialScene = buildCurrentScene();
  let cameraPose: CameraPose | null = null;
  let cameraSnapshot: CameraSnapshot | null = null;
  let visibleLandmarkCount = 0;

  // 5. Camera Fitting & Viewport Metrics
  function readViewportMetrics(): ViewportMetrics {
    const rect = host.getBoundingClientRect();
    const w = Math.max(320, rect.width || host.clientWidth || window.innerWidth || 1280);
    const h = Math.max(240, rect.height || host.clientHeight || window.innerHeight || 800);
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    return makeViewportMetrics(rect.left, rect.top, w, h, dpr, 0, 0);
  }

  function fitCameraToScenePreset(scene: SigmaSpatialScene): CameraPose {
    const metrics = readViewportMetrics();
    const preset = scene.cameraPreset;
    const fitted = fitOpBoundsCamera(preset.bounds, metrics, {
      azimuthDeg: preset.azimuthDeg,
      elevationDeg: preset.elevationDeg,
      topInsetPx: 62,
      bottomInsetPx: 116,
      leftInsetPx: 20,
      rightInsetPx: 20,
      fillFraction: 0.85,
    });
    const distScale =
      Number.isFinite(preset.distanceScale) && preset.distanceScale > 0
        ? preset.distanceScale
        : 1.0;
    const scaledDistance = Math.max(
      MIN_CAMERA_DISTANCE,
      Math.min(MAX_CAMERA_DISTANCE, fitted.distance * distScale),
    );
    const offset = preset.targetOffset;
    const target: Vec3 = offset
      ? [
          fitted.target[0] + offset[0],
          fitted.target[1] + offset[1],
          fitted.target[2] + offset[2],
        ]
      : fitted.target;
    return {
      target,
      azimuthDeg: fitted.azimuthDeg,
      elevationDeg: fitted.elevationDeg,
      distance: scaledDistance,
      fovDeg: fitted.fovDeg,
    };
  }

  // 6. Pooled Projected Landmarks + Strict 2D Greedy Bounding-Box Overlap Rejection
  const landmarkPool: PooledLandmarkNode[] = [];

  function ensureLandmarkPoolSize(count: number): void {
    while (landmarkPool.length < count) {
      const root = makeEl('div', 'sigma-lm-pill');
      root.hidden = true;
      const labelEl = makeEl('span', 'sigma-lm-label');
      const sublabelEl = makeEl('span', 'sigma-lm-sublabel');
      root.append(labelEl, sublabelEl);
      landmarksLayer.appendChild(root);
      landmarkPool.push({
        root,
        labelEl,
        sublabelEl,
        measuredWidth: 0,
        measuredHeight: 0,
        lastTextKey: '',
      });
    }
  }

  function syncLandmarkContents(landmarks: readonly LandmarkAnchor[]): void {
    ensureLandmarkPoolSize(landmarks.length);
    const sizeBucket = (host.clientWidth || window.innerWidth || 1280) <= 1120 ? 'compact' : 'wide';
    for (let i = 0; i < landmarks.length; i += 1) {
      const lm = landmarks[i]!;
      const node = landmarkPool[i]!;
      const safeLabel = sanitizeUiText(lm.label);
      const safeSub = lm.sublabel !== undefined ? sanitizeUiText(lm.sublabel) : '';
      const textKey = `${sizeBucket}\n${safeLabel}\n${safeSub}\n${lm.tone ?? 'default'}`;

      if (node.lastTextKey !== textKey || node.measuredWidth <= 0) {
        node.labelEl.textContent = safeLabel;
        if (safeSub.length > 0) {
          node.sublabelEl.textContent = safeSub;
          node.sublabelEl.hidden = false;
        } else {
          node.sublabelEl.textContent = '';
          node.sublabelEl.hidden = true;
        }
        node.root.dataset.tone = lm.tone ?? 'default';
        node.root.dataset.landmarkId = lm.id;

        // Measure pixel-exact bounding box offscreen without flickering
        node.root.style.visibility = 'hidden';
        node.root.style.transform = 'translate3d(-9999px, -9999px, 0px)';
        node.root.hidden = false;
        node.measuredWidth = Math.max(48, Math.ceil(node.root.offsetWidth));
        node.measuredHeight = Math.max(22, Math.ceil(node.root.offsetHeight));
        node.root.hidden = true;
        node.root.style.visibility = '';
        node.lastTextKey = textKey;
      }
    }
    for (let i = landmarks.length; i < landmarkPool.length; i += 1) {
      landmarkPool[i]!.root.hidden = true;
      landmarkPool[i]!.root.style.transform = 'translate3d(-9999px, -9999px, 0px)';
    }
  }

  function collectHudAvoidRects(metrics: ViewportMetrics): ScreenRect[] {
    const rects: ScreenRect[] = [];
    const ox = metrics.hostOriginX;
    const oy = metrics.hostOriginY;

    const pushEl = (node: HTMLElement): void => {
      if (node.hidden) return;
      const r = node.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      rects.push({
        x0: r.left - ox - 4,
        y0: r.top - oy - 4,
        x1: r.right - ox + 4,
        y1: r.bottom - oy + 4,
      });
    };

    pushEl(topbar);
    pushEl(telemetryPill);
    pushEl(cameraHint);
    return rects;
  }

  function collectHeroKeepOutZones(
    scene: SigmaSpatialScene,
    snapshot: CameraSnapshot,
  ): SoftKeepOutZone[] {
    const zones: SoftKeepOutZone[] = [];
    const addBox = (min: Vec3, max: Vec3, padPx: number, weight: number): void => {
      const rect = projectWorldAabbToScreenRect(min, max, snapshot, padPx);
      if (rect !== null) {
        zones.push({ rect, weight });
      }
    };

    if (scene.viewData.kind === 'representation') {
      if (scene.viewData.stage === 'geometry') {
        // Protect the entire S^15 unit sphere + interior B^3 anchors from pill occlusion
        addBox([-2.45, 0.15, -2.45], [2.45, 4.95, 2.45], 10, 140);
        // Protect the front A-04 16D norm strip + 3 vertical norm gauge bars
        addBox([-3.15, 0.0, 2.75], [3.75, 0.95, 4.35], 8, 90);
        // Gentle preference to clear the outer Zone 1 ambient shell (R=1.65) when margin permits
        addBox([-3.88, -1.33, -3.88], [3.88, 6.43, 3.88], 4, 1.8);
      } else if (scene.viewData.stage === 'unfold') {
        // Protect left RG32F 1x16 strips & Q_3^T basis matrix
        addBox([-6.1, 0.0, -1.55], [-1.3, 0.72, 3.55], 8, 95);
        // Protect right orthonormal projection sphere
        addBox([1.1, 0.35, -1.95], [5.45, 4.65, 1.95], 8, 110);
        // Protect front-right A-04 norm & rho_3 bars
        addBox([0.15, 0.0, 2.2], [4.55, 0.65, 3.3], 8, 95);
      }
    } else if (scene.viewData.kind === 'steering') {
      // Protect center S^15 sphere tightly and orange Reachable Affine Steering Cone separately
      addBox([-1.65, 0.95, -1.65], [1.65, 4.15, 1.65], 8, 140);
      addBox([0.6, 2.1, -0.75], [3.9, 3.85, 0.75], 6, 120);
      // Protect left emerald siphon bay + A-17 4-bar deck
      addBox([-5.4, 0.95, -1.4], [-3.7, 3.4, 0.1], 8, 85);
      // Protect front A-15 3-plate + e_hat output RG32F deck
      addBox([-4.2, 0.0, 2.55], [4.55, 0.55, 4.55], 8, 115);
      // Protect right A-41 CRN sampler sphere & plinth (shifted right for cone clearance)
      addBox([5.15, 0.0, -2.0], [7.95, 3.52, 0.8], 6, 85);
    } else if (scene.viewData.kind === 'formation') {
      // Gently clear the central spacetime track lanes, braids & left floor elevation sheet
      addBox([-4.5, 0.05, -2.9], [4.5, 3.55, 2.9], 4, 18);
      addBox([-7.6, 0.0, -3.0], [-4.9, 0.3, 3.0], 4, 35);
    } else if (scene.viewData.kind === 'macro') {
      // Keep pills cleanly outside the central weight-tied spine & upper feedback ribbons
      addBox([-2.2, 0.3, -1.8], [2.4, 13.4, 1.8], 6, 45);
      addBox([4.6, 1.0, -2.8], [7.2, 12.8, 3.0], 4, 22);
    }

    return zones;
  }

  function buildCandidatePillPositions(
    px: number,
    py: number,
    w: number,
    h: number,
    align: LandmarkAnchor['align'],
  ): readonly PillCandidate[] {
    const out: PillCandidate[] = [];
    const primaryDir: 'top' | 'bottom' | 'left' | 'right' =
      align === 'left' || align === 'right' || align === 'bottom' ? align : 'top';
    const dirOrder: readonly ('top' | 'bottom' | 'left' | 'right')[] =
      primaryDir === 'left'
        ? ['left', 'top', 'bottom', 'right']
        : primaryDir === 'right'
          ? ['right', 'top', 'bottom', 'left']
          : primaryDir === 'bottom'
            ? ['bottom', 'left', 'right', 'top']
            : ['top', 'left', 'right', 'bottom'];

    const primaryDists = [14, 28, 46, 68, 94, 124, 158, 196, 238] as const;
    const primaryCross = [0, -22, 22, -48, 48, -78, 78, -112, 112, -156, 156, -204, 204] as const;
    const secondaryDists = [18, 44, 78, 118, 162, 210] as const;
    const secondaryCross = [0, -34, 34, -72, 72, -120, 120] as const;

    for (let dIdx = 0; dIdx < dirOrder.length; dIdx += 1) {
      const dir = dirOrder[dIdx]!;
      const isPrimary = dIdx === 0;
      const dists = isPrimary ? primaryDists : secondaryDists;
      const crossOffsets = isPrimary ? primaryCross : secondaryCross;
      const basePenalty = isPrimary ? 0 : dIdx === 3 ? 260 : 150;

      for (let i = 0; i < dists.length; i += 1) {
        const dist = dists[i]!;
        for (let j = 0; j < crossOffsets.length; j += 1) {
          const cross = crossOffsets[j]!;
          let x: number;
          let y: number;
          if (dir === 'left') {
            x = px - w - dist;
            y = py - h * 0.5 + cross;
          } else if (dir === 'right') {
            x = px + dist;
            y = py - h * 0.5 + cross;
          } else if (dir === 'bottom') {
            x = px - w * 0.5 + cross;
            y = py + dist;
          } else {
            x = px - w * 0.5 + cross;
            y = py - h - dist;
          }
          const crossPenalty = Math.abs(cross) <= 24 ? 0 : Math.abs(cross) * 0.35;
          out.push({ x, y, alignPenalty: basePenalty + crossPenalty });
        }
      }
    }

    return out;
  }

  function updateLandmarksOverlay(scene: SigmaSpatialScene, snapshot: CameraSnapshot): void {
    const landmarks = scene.landmarks;
    const metrics = snapshot.metrics;
    const avoidRects = collectHudAvoidRects(metrics);
    const keepOutZones = collectHeroKeepOutZones(scene, snapshot);
    const placedRects: ScreenRect[] = [];
    const placedLeaders: LeaderSegment[] = [];

    leaderSvg.setAttribute('viewBox', `0 0 ${metrics.hostWidth} ${metrics.hostHeight}`);
    leaderSvg.innerHTML = '';

    interface ProjectedLandmarkItem {
      readonly idx: number;
      readonly lm: LandmarkAnchor;
      readonly px: number;
      readonly py: number;
      readonly ndcZ: number;
      readonly priority: number;
    }

    const candidates: ProjectedLandmarkItem[] = [];
    for (let i = 0; i < landmarks.length; i += 1) {
      const lm = landmarks[i]!;
      const node = landmarkPool[i]!;
      node.root.hidden = true;

      const proj = projectWorldToHostCss(lm.world, snapshot);
      if (
        !proj.visible ||
        !Number.isFinite(proj.x) ||
        !Number.isFinite(proj.y) ||
        proj.x < -24 ||
        proj.x > metrics.hostWidth + 24 ||
        proj.y < -24 ||
        proj.y > metrics.hostHeight + 24
      ) {
        continue;
      }

      candidates.push({
        idx: i,
        lm,
        px: proj.x,
        py: proj.y,
        ndcZ: proj.ndcZ,
        priority: lm.tier === 'detail' ? 1 : 0,
      });
    }

    // Greedy priority: primary landmarks first, then foreground-closest (smaller ndcZ), then index.
    candidates.sort((a, b) => {
      if (a.priority !== b.priority) return a.priority - b.priority;
      if (Math.abs(a.ndcZ - b.ndcZ) > 1e-4) return a.ndcZ - b.ndcZ;
      return a.idx - b.idx;
    });

    const minX = VIEWPORT_MARGIN_X;
    const minY = VIEWPORT_MARGIN_Y;
    const maxX = metrics.hostWidth - VIEWPORT_MARGIN_X;
    const maxY = metrics.hostHeight - VIEWPORT_MARGIN_Y;

    let visibleCount = 0;

    for (let c = 0; c < candidates.length; c += 1) {
      const item = candidates[c]!;
      const node = landmarkPool[item.idx]!;
      const w = node.measuredWidth;
      const h = node.measuredHeight;
      const offsets = buildCandidatePillPositions(item.px, item.py, w, h, item.lm.align);

      let chosen: ScreenRect | null = null;
      let bestCost = Number.POSITIVE_INFINITY;
      let chosenNearX = item.px;
      let chosenNearY = item.py;

      for (let k = 0; k < offsets.length; k += 1) {
        const pos = offsets[k]!;
        const x0 = Math.round(pos.x);
        const y0 = Math.round(pos.y);
        const rect: ScreenRect = { x0, y0, x1: x0 + w, y1: y0 + h };

        if (!rectWithinBounds(rect, minX, minY, maxX, maxY)) {
          continue;
        }

        let collides = false;
        for (let a = 0; a < avoidRects.length; a += 1) {
          if (rectsOverlap(rect, avoidRects[a]!, LANDMARK_GUTTER_PX)) {
            collides = true;
            break;
          }
        }
        if (collides) continue;

        for (let p = 0; p < placedRects.length; p += 1) {
          if (rectsOverlap(rect, placedRects[p]!, LANDMARK_GUTTER_PX)) {
            collides = true;
            break;
          }
        }
        if (collides) continue;

        const nearX = Math.max(rect.x0, Math.min(rect.x1, item.px));
        const nearY = Math.max(rect.y0, Math.min(rect.y1, item.py));
        const leaderDist = Math.hypot(nearX - item.px, nearY - item.py);

        let cost = pos.alignPenalty + leaderDist * 0.45;
        for (let z = 0; z < keepOutZones.length; z += 1) {
          const ko = keepOutZones[z]!;
          const overlap = rectOverlapArea(rect, ko.rect);
          if (overlap > 0) {
            cost += overlap * ko.weight;
          }
        }

        for (let s = 0; s < placedLeaders.length; s += 1) {
          const seg = placedLeaders[s]!;
          if (segmentIntersectsRect(seg.x1, seg.y1, seg.x2, seg.y2, rect)) {
            cost += 14_000;
          }
        }

        if (leaderDist > 4) {
          for (let p = 0; p < placedRects.length; p += 1) {
            if (segmentIntersectsRect(item.px, item.py, nearX, nearY, placedRects[p]!)) {
              cost += 14_000;
            }
          }
          for (let s = 0; s < placedLeaders.length; s += 1) {
            const seg = placedLeaders[s]!;
            if (segmentsIntersect(item.px, item.py, nearX, nearY, seg.x1, seg.y1, seg.x2, seg.y2)) {
              cost += 9_000;
            }
          }
        }

        if (cost < bestCost) {
          bestCost = cost;
          chosen = rect;
          chosenNearX = nearX;
          chosenNearY = nearY;
          // Fast early-out if zero hero/crossing penalty at tight distance
          if (cost < 18) {
            break;
          }
        }
      }

      if (chosen === null) {
        node.root.hidden = true;
        continue;
      }

      placedRects.push(chosen);
      node.root.style.transform = `translate3d(${chosen.x0}px, ${chosen.y0}px, 0px)`;
      node.root.hidden = false;
      visibleCount += 1;

      // Crisp SVG anchor dot + leader segment if projected anchor lies inside canvas
      if (
        item.px >= 4 &&
        item.px <= metrics.hostWidth - 4 &&
        item.py >= 4 &&
        item.py <= metrics.hostHeight - 4
      ) {
        const stroke = landmarkToneStroke(item.lm.tone);
        const leaderDist = Math.hypot(chosenNearX - item.px, chosenNearY - item.py);

        if (leaderDist > 4) {
          const line = makeSvgEl('line');
          line.setAttribute('x1', item.px.toFixed(1));
          line.setAttribute('y1', item.py.toFixed(1));
          line.setAttribute('x2', chosenNearX.toFixed(1));
          line.setAttribute('y2', chosenNearY.toFixed(1));
          line.setAttribute('stroke', stroke);
          line.setAttribute('stroke-opacity', '0.56');
          line.setAttribute('stroke-width', '1.15');
          leaderSvg.appendChild(line);
          placedLeaders.push({
            x1: item.px,
            y1: item.py,
            x2: chosenNearX,
            y2: chosenNearY,
          });
        }

        const dot = makeSvgEl('circle');
        dot.setAttribute('cx', item.px.toFixed(1));
        dot.setAttribute('cy', item.py.toFixed(1));
        dot.setAttribute('r', '2.7');
        dot.setAttribute('fill', stroke);
        dot.setAttribute('fill-opacity', '0.88');
        dot.setAttribute('stroke', '#FFFFFF');
        dot.setAttribute('stroke-width', '1');
        leaderSvg.appendChild(dot);
      }
    }

    visibleLandmarkCount = visibleCount;
  }

  // 7. Top-Bar Active Controls (`<= 3` primary controls per view) & Bottom-Left Telemetry Pill
  function makeSegmentedControl<T extends string>(
    labelText: string,
    choices: readonly { readonly id: T; readonly label: string }[],
    activeId: T,
    testIdPrefix: string,
    onSelect: (id: T) => void,
  ): HTMLElement {
    const group = makeEl('div', 'sigma-ctrl-group');
    group.appendChild(makeEl('span', 'sigma-ctrl-label', labelText));
    const seg = makeEl('div', 'sigma-seg');
    for (let i = 0; i < choices.length; i += 1) {
      const ch = choices[i]!;
      const btn = makeEl('button', 'sigma-seg-btn', ch.label);
      btn.type = 'button';
      btn.dataset.testid = `${testIdPrefix}-${ch.id}`;
      btn.classList.toggle('is-active', ch.id === activeId);
      btn.setAttribute('aria-pressed', ch.id === activeId ? 'true' : 'false');
      btn.addEventListener('click', () => onSelect(ch.id));
      seg.appendChild(btn);
    }
    group.appendChild(seg);
    return group;
  }

  function makeRangeControl(
    labelText: string,
    min: number,
    max: number,
    step: number,
    value: number,
    digits: number,
    testId: string,
    onInput: (nextVal: number) => void,
  ): HTMLElement {
    const group = makeEl('div', 'sigma-ctrl-group');
    group.appendChild(makeEl('span', 'sigma-ctrl-label', labelText));
    const wrap = makeEl('div', 'sigma-slider-wrap');
    const input = makeEl('input', 'sigma-slider');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(value);
    input.dataset.testid = testId;
    const valEl = makeEl('span', 'sigma-slider-val', formatSigmaFixed(value, digits));
    input.addEventListener('input', () => {
      const parsed = Number.parseFloat(input.value);
      if (Number.isFinite(parsed)) {
        valEl.textContent = sanitizeUiText(formatSigmaFixed(parsed, digits));
        onInput(parsed);
      }
    });
    wrap.append(input, valEl);
    group.appendChild(wrap);
    return group;
  }

  function renderTopBarControls(): void {
    // Sync active view tab state
    for (const [id, btn] of tabButtons.entries()) {
      const active = id === state.viewId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
      btn.tabIndex = active ? 0 : -1;
    }

    // Strictly <= 3 primary controls for the active view
    topbarControls.innerHTML = '';

    if (state.viewId === 'macro') {
      topbarControls.append(
        makeSegmentedControl<SigmaModelScale>(
          'Scale',
          [
            { id: '3b', label: '3B (26L)' },
            { id: '8b', label: '8B (34L)' },
          ],
          state.scale,
          'sigma-ctrl-scale',
          (nextScale) => setScaleInternal(nextScale),
        ),
        makeSegmentedControl<'pruned' | 'eager'>(
          'Layer-N',
          [
            { id: 'pruned', label: 'Pruned' },
            { id: 'eager', label: 'HF Eager' },
          ],
          state.pruneLayerNL ? 'pruned' : 'eager',
          'sigma-ctrl-layern',
          (choice) => setMacroPruneLayerNLInternal(choice === 'pruned'),
        ),
      );
      const resetBtn = makeEl('button', 'sigma-action-btn', 'Reset Cam');
      resetBtn.type = 'button';
      resetBtn.dataset.testid = 'sigma-ctrl-reset-cam';
      resetBtn.addEventListener('click', () => resetCameraInternal());
      topbarControls.appendChild(resetBtn);
      return;
    }

    if (state.viewId === 'representation') {
      topbarControls.append(
        makeSegmentedControl<SigmaRepresentationStage>(
          'Stage',
          [
            { id: 'readout', label: 'Readout' },
            { id: 'unfold', label: 'Unfold' },
            { id: 'geometry', label: 'Geometry' },
          ],
          state.representationStage,
          'sigma-ctrl-stage',
          (stage) => setRepresentationStageInternal(stage),
        ),
        makeSegmentedControl<'off' | 'on'>(
          'A-11',
          [
            { id: 'off', label: 'Off' },
            { id: 'on', label: 'Proof' },
          ],
          state.representationA11 ? 'on' : 'off',
          'sigma-ctrl-a11',
          (choice) => setRepresentationA11Internal(choice === 'on'),
        ),
        makeSegmentedControl<'on' | 'off'>(
          'Prior',
          [
            { id: 'on', label: 'ON' },
            { id: 'off', label: 'OFF' },
          ],
          state.disableOutputPrior ? 'off' : 'on',
          'sigma-ctrl-prior',
          (choice) => setDisableOutputPriorInternal(choice === 'off'),
        ),
      );
      return;
    }

    if (state.viewId === 'steering') {
      topbarControls.append(
        makeSegmentedControl<SigmaSteeringSubtab>(
          'Subtab',
          [
            { id: 'cfg', label: 'CFG' },
            { id: 'score_temp', label: 'ST' },
            { id: 'self_cond', label: 'SC' },
            { id: 'sampler', label: 'Sampler' },
          ],
          state.steeringSubtab,
          'sigma-ctrl-subtab',
          (subtab) => setSteeringSubtabInternal(subtab),
        ),
        makeRangeControl('w', 1.0, 4.0, 0.25, state.steeringW, 2, 'sigma-ctrl-w', (nextW) => {
          setSteeringParamsInternal(nextW, state.steeringTau);
        }),
        makeRangeControl('tau', 0.25, 1.0, 0.05, state.steeringTau, 2, 'sigma-ctrl-tau', (nextTau) => {
          setSteeringParamsInternal(state.steeringW, nextTau);
        }),
      );
      return;
    }

    // View 4: Formation
    topbarControls.append(
      makeSegmentedControl<SigmaFormationZAxisMode>(
        'Axis',
        [
          { id: 'trajectory', label: 'Trajectory' },
          { id: 'stability', label: 'Stability' },
        ],
        state.formationAxis,
        'sigma-ctrl-axis',
        (axis) => setFormationAxisInternal(axis),
      ),
      makeSegmentedControl<'2' | '4' | '6' | '8'>(
        'Stride S',
        [
          { id: '2', label: '2' },
          { id: '4', label: '4' },
          { id: '6', label: '6' },
          { id: '8', label: '8' },
        ],
        String(state.formationStrideS) as '2' | '4' | '6' | '8',
        'sigma-ctrl-stride',
        (val) => setFormationStrideInternal(Number.parseInt(val, 10)),
      ),
      makeSegmentedControl<SigmaTrajectorySource>(
        'Source',
        [
          { id: 'ExactMiniature', label: 'Exact Mini' },
          { id: 'AnalyticPosterior', label: 'A-77' },
        ],
        state.formationSource,
        'sigma-ctrl-source',
        (src) => setFormationSourceInternal(src),
      ),
    );
  }

  function renderTelemetryPill(scene: SigmaSpatialScene): void {
    badgesRow.innerHTML = '';
    const badges = scene.provenanceBadges;
    const maxBadges = Math.min(badges.length, 5);
    for (let i = 0; i < maxBadges; i += 1) {
      const b = badges[i]!;
      const chip = makeEl('span', 'sigma-badge', b.label);
      chip.dataset.tone = b.tone;
      if (b.detail) {
        chip.title = sanitizeUiText(b.detail);
      }
      badgesRow.appendChild(chip);
    }

    metricsRow.innerHTML = '';
    const summary = scene.summaryMetrics;
    const maxMetrics = Math.min(summary.length, 4);
    for (let i = 0; i < maxMetrics; i += 1) {
      const m = summary[i]!;
      const item = makeEl('span', 'sigma-metric-item');
      item.append(
        makeEl('span', 'sigma-metric-key', `${m.label}:`),
        makeEl('span', 'sigma-metric-val', m.value),
      );
      metricsRow.appendChild(item);
    }

    const atlasItem = makeEl('span', 'sigma-metric-item');
    atlasItem.append(
      makeEl('span', 'sigma-metric-key', 'Atlas:'),
      makeEl(
        'span',
        'sigma-metric-val',
        `${scene.atlas.width}x${scene.atlas.height} RG32F (${Math.round(scene.atlas.data.byteLength / 1024)} KiB)`,
      ),
    );
    metricsRow.appendChild(atlasItem);
  }

  // 8. WebGL2 Upload + 5-Pass Draw + Back-to-Front Translucent Sorting
  function uploadSceneAndDraw(snapshot: CameraSnapshot, metrics: ViewportMetrics): void {
    if (!glBundle || glBundle.device.isLost) return;
    const { device, solids, lines, ribbons, flatFlow, sheets } = glBundle;
    const gl = device.gl;
    const scene = currentScene;

    if (sceneDirtyForGl) {
      solids.upload(scene.solids, scene.solidCount);
      lines.upload(scene.lines, scene.lineCount);
      ribbons.upload(scene.ribbons, scene.ribbonCount);
      sheets.upload(scene.sheets, scene.sheetCount, scene.sheetBasis, scene.sheetReveal);

      if (scene.atlasContentKey !== lastAtlasContentKey) {
        sheets.uploadValueAtlas(scene.atlas.width, scene.atlas.height, scene.atlas.data);
        lastAtlasContentKey = scene.atlasContentKey;
        atlasUploadCount += 1;
      }

      const sortedFlow = scene.sortTranslucentForCamera
        ? scene.sortTranslucentForCamera(snapshot.eye)
        : { vertices: scene.flatFlowVertices, indices: scene.flatFlowIndices };
      flatFlow.upload(sortedFlow.vertices, sortedFlow.indices);
      lastSortedEye = [snapshot.eye[0], snapshot.eye[1], snapshot.eye[2]];
      sceneDirtyForGl = false;
      drainGlErrors();
    } else if (
      scene.sortTranslucentForCamera !== undefined &&
      (lastSortedEye === null || dist3(snapshot.eye, lastSortedEye) > 1e-3)
    ) {
      const sortedFlow = scene.sortTranslucentForCamera(snapshot.eye);
      flatFlow.upload(sortedFlow.vertices, sortedFlow.indices);
      lastSortedEye = [snapshot.eye[0], snapshot.eye[1], snapshot.eye[2]];
      drainGlErrors();
    }

    const fb = device.ensureSize(metrics);
    device.beginFrame(fb);
    // Exact #F7F8FA editorial clear color (0.9686, 0.9725, 0.9804, 1.0)
    gl.clearColor(CLEAR_RGBA[0], CLEAR_RGBA[1], CLEAR_RGBA[2], CLEAR_RGBA[3]);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 5-pass draw order: opaque solids & RG32F sheets -> lines -> 3D arrows -> back-to-front translucent flow
    solids.draw(snapshot.viewProj);
    sheets.draw(snapshot.viewProj);
    lines.draw(snapshot.viewProj, fb.vpWidth, fb.vpHeight, metrics.dpr, snapshot.eye);
    ribbons.draw(snapshot.viewProj);
    flatFlow.draw(snapshot.viewProj, -1);

    device.endFrame(fb);
    drainGlErrors();
  }

  function renderFrameNow(): void {
    const metrics = readViewportMetrics();
    if (cameraPose === null) {
      cameraPose = fitCameraToScenePreset(currentScene);
    }
    const snapshot = buildCameraSnapshot(cameraPose, currentScene.bounds, metrics);
    cameraSnapshot = snapshot;

    uploadSceneAndDraw(snapshot, metrics);
    updateLandmarksOverlay(currentScene, snapshot);
  }

  // 9. Strict Idle-RAF Scheduler (`rafActive === false` at rest)
  let rafActive = false;
  let rafHandle: number | null = null;
  let pendingFrame = false;
  let hasRenderedOnce = false;
  const settledResolvers: Array<() => void> = [];

  function flushSettledWaiters(): void {
    while (settledResolvers.length > 0) {
      const resolve = settledResolvers.shift();
      if (resolve) resolve();
    }
  }

  function onRafTick(): void {
    rafHandle = null;
    pendingFrame = false;
    renderFrameNow();
    hasRenderedOnce = true;

    if (pendingFrame) {
      rafActive = true;
      rafHandle = requestAnimationFrame(onRafTick);
    } else {
      rafActive = false;
      flushSettledWaiters();
    }
  }

  function requestRender(): void {
    pendingFrame = true;
    if (rafHandle === null) {
      rafActive = true;
      rafHandle = requestAnimationFrame(onRafTick);
    }
  }

  // 10. Scene Rebuild & State Mutations
  function rebuildScene(refitCamera: boolean): void {
    currentScene = buildCurrentScene();
    sceneDirtyForGl = true;
    lastSortedEye = null;
    renderTopBarControls();
    renderTelemetryPill(currentScene);
    syncLandmarkContents(currentScene.landmarks);
    if (refitCamera || cameraPose === null) {
      cameraPose = fitCameraToScenePreset(currentScene);
    }
    requestRender();
  }

  function setViewInternal(viewId: SigmaSpatial3DViewId): SigmaPreviewStateSnapshot {
    if (!isValidViewId(viewId)) {
      return getStateSnapshot();
    }
    const changed = state.viewId !== viewId;
    state.viewId = viewId;
    rebuildScene(changed || cameraPose === null);
    return getStateSnapshot();
  }

  function setScaleInternal(scale: SigmaModelScale): SigmaPreviewStateSnapshot {
    if (scale !== '3b' && scale !== '8b') {
      return getStateSnapshot();
    }
    if (state.scale !== scale) {
      session.requestConfigSwitch({ modelScale: scale }, 'deterministic_replay');
      state.scale = scale;
      rebuildScene(state.viewId === 'macro');
    } else {
      requestRender();
    }
    return getStateSnapshot();
  }

  function setMacroPruneLayerNLInternal(pruned: boolean): SigmaPreviewStateSnapshot {
    if (state.pruneLayerNL !== pruned) {
      session.requestConfigSwitch(
        { policy: { pruneLayerNL: pruned } },
        'deterministic_replay',
      );
      state.pruneLayerNL = pruned;
      rebuildScene(false);
    }
    return getStateSnapshot();
  }

  function setDisableOutputPriorInternal(disablePrior: boolean): SigmaPreviewStateSnapshot {
    if (state.disableOutputPrior !== disablePrior) {
      session.requestConfigSwitch(
        { disableOutputPrior: disablePrior },
        'deterministic_replay',
      );
      state.disableOutputPrior = disablePrior;
      rebuildScene(false);
    }
    return getStateSnapshot();
  }

  function setRepresentationStageInternal(
    stage: SigmaRepresentationStage,
  ): SigmaPreviewStateSnapshot {
    if (stage !== 'readout' && stage !== 'unfold' && stage !== 'geometry') {
      return getStateSnapshot();
    }
    const switchedView = state.viewId !== 'representation';
    const stageChanged = state.representationStage !== stage;
    state.viewId = 'representation';
    state.representationStage = stage;
    rebuildScene(switchedView || stageChanged);
    return getStateSnapshot();
  }

  function setRepresentationA11Internal(on: boolean): SigmaPreviewStateSnapshot {
    const switchedView = state.viewId !== 'representation';
    const flagChanged = state.representationA11 !== Boolean(on);
    state.viewId = 'representation';
    state.representationA11 = Boolean(on);
    if (switchedView || flagChanged) {
      rebuildScene(switchedView);
    } else {
      requestRender();
    }
    return getStateSnapshot();
  }

  function setSteeringSubtabInternal(subtab: SigmaSteeringSubtab): SigmaPreviewStateSnapshot {
    if (
      subtab !== 'cfg' &&
      subtab !== 'score_temp' &&
      subtab !== 'self_cond' &&
      subtab !== 'sampler'
    ) {
      return getStateSnapshot();
    }
    const switchedView = state.viewId !== 'steering';
    const subtabChanged = state.steeringSubtab !== subtab;
    state.viewId = 'steering';
    state.steeringSubtab = subtab;
    rebuildScene(switchedView || subtabChanged);
    return getStateSnapshot();
  }

  function setSteeringParamsInternal(w: number, tau: number): SigmaPreviewStateSnapshot {
    const safeW = Number.isFinite(w) ? Math.max(1.0, Math.min(4.0, w)) : state.steeringW;
    const safeTau = Number.isFinite(tau) ? Math.max(0.25, Math.min(1.0, tau)) : state.steeringTau;
    state.steeringW = safeW;
    state.steeringTau = safeTau;
    if (state.viewId === 'steering') {
      rebuildScene(false);
    }
    return getStateSnapshot();
  }

  function setFormationAxisInternal(axis: SigmaFormationZAxisMode): SigmaPreviewStateSnapshot {
    if (axis !== 'trajectory' && axis !== 'stability') {
      return getStateSnapshot();
    }
    const switchedView = state.viewId !== 'formation';
    state.viewId = 'formation';
    state.formationAxis = axis;
    // True Z-data-buffer swap: preserve cameraPose when already in View 4 (NEVER rotate camera!).
    rebuildScene(switchedView);
    return getStateSnapshot();
  }

  function setFormationStrideInternal(strideS: number): SigmaPreviewStateSnapshot {
    const clamped = Number.isFinite(strideS) ? Math.max(1, Math.min(8, Math.trunc(strideS))) : 4;
    const switchedView = state.viewId !== 'formation';
    state.viewId = 'formation';
    state.formationStrideS = clamped;
    rebuildScene(switchedView);
    return getStateSnapshot();
  }

  function setFormationSourceInternal(source: SigmaTrajectorySource): SigmaPreviewStateSnapshot {
    if (source !== 'ExactMiniature' && source !== 'AnalyticPosterior') {
      return getStateSnapshot();
    }
    const switchedView = state.viewId !== 'formation';
    state.viewId = 'formation';
    state.formationSource = source;
    rebuildScene(switchedView);
    return getStateSnapshot();
  }

  function resetCameraInternal(): SigmaPreviewStateSnapshot {
    cameraPose = fitCameraToScenePreset(currentScene);
    requestRender();
    return getStateSnapshot();
  }

  // 11. Pointer Orbit / Pan / Zoom & Resize Listeners
  let activePointerId: number | null = null;
  let lastPointerX = 0;
  let lastPointerY = 0;
  let isPanGesture = false;

  canvas.addEventListener('pointerdown', (ev) => {
    if (ev.button !== 0 && ev.button !== 2) return;
    activePointerId = ev.pointerId;
    lastPointerX = ev.clientX;
    lastPointerY = ev.clientY;
    isPanGesture = ev.button === 2 || ev.shiftKey;
    canvas.classList.add('is-dragging');
    try {
      canvas.setPointerCapture(ev.pointerId);
    } catch {
      // Ignore synthetic pointer events without active capture
    }
  });

  canvas.addEventListener('pointermove', (ev) => {
    if (activePointerId !== ev.pointerId || cameraPose === null) return;
    const dx = ev.clientX - lastPointerX;
    const dy = ev.clientY - lastPointerY;
    lastPointerX = ev.clientX;
    lastPointerY = ev.clientY;
    if (dx === 0 && dy === 0) return;

    if (isPanGesture && cameraSnapshot !== null) {
      cameraPose = panCameraByCssDelta(cameraPose, cameraSnapshot, dx, dy);
    } else {
      cameraPose = orbitCameraByCssDelta(cameraPose, dx, dy);
    }
    requestRender();
  });

  const endPointerDrag = (ev: PointerEvent): void => {
    if (activePointerId !== ev.pointerId) return;
    activePointerId = null;
    isPanGesture = false;
    canvas.classList.remove('is-dragging');
    try {
      canvas.releasePointerCapture(ev.pointerId);
    } catch {
      // Ignore release on non-captured synthetic pointer
    }
  };

  canvas.addEventListener('pointerup', endPointerDrag);
  canvas.addEventListener('pointercancel', endPointerDrag);
  canvas.addEventListener('contextmenu', (ev) => ev.preventDefault());
  canvas.addEventListener('dblclick', () => {
    resetCameraInternal();
  });

  canvas.addEventListener(
    'wheel',
    (ev) => {
      if (cameraPose === null) return;
      ev.preventDefault();
      const factor = ev.deltaY > 0 ? 1.09 : 1 / 1.09;
      cameraPose = zoomPerspectiveDistance(cameraPose, factor);
      requestRender();
    },
    { passive: false },
  );

  window.addEventListener('resize', () => {
    syncLandmarkContents(currentScene.landmarks);
    cameraPose = fitCameraToScenePreset(currentScene);
    requestRender();
  });

  window.addEventListener('keydown', (ev) => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const target = ev.target as HTMLElement | null;
    if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
    if (ev.key === '1') setViewInternal('macro');
    else if (ev.key === '2') setViewInternal('representation');
    else if (ev.key === '3') setViewInternal('steering');
    else if (ev.key === '4') setViewInternal('formation');
    else if (ev.key === 'r' || ev.key === 'R') resetCameraInternal();
  });

  // 12. State Snapshot & Debug Handle (`window.__sigmaPreviewDebug`)
  function countForbiddenDomStrings(): number {
    const text = host.innerText || host.textContent || '';
    return findForbiddenSigmaString(text) === null ? 0 : 1;
  }

  function getStateSnapshot(): SigmaPreviewStateSnapshot {
    const scene = currentScene;
    return {
      viewId: state.viewId,
      scale: state.scale,
      pruneLayerNL: state.pruneLayerNL,
      disableOutputPrior: state.disableOutputPrior,
      representationStage: state.representationStage,
      representationA11: state.representationA11,
      steeringSubtab: state.steeringSubtab,
      steeringW: state.steeringW,
      steeringTau: state.steeringTau,
      formationAxis: state.formationAxis,
      formationStrideS: state.formationStrideS,
      formationSource: state.formationSource,
      rafActive,
      glErrorCount,
      atlasWidth: scene.atlas.width,
      atlasHeight: scene.atlas.height,
      atlasByteLength: scene.atlas.data.byteLength,
      atlasUploadCount,
      atlasContentKey: scene.atlasContentKey,
      solidCount: scene.solidCount,
      lineCount: scene.lineCount,
      ribbonCount: scene.ribbonCount,
      sheetCount: scene.sheetCount,
      flatFlowTriangleCount: Math.floor(scene.flatFlowIndices.length / 3),
      landmarkTotal: scene.landmarks.length,
      landmarkVisibleCount: visibleLandmarkCount,
      provenanceBadges: scene.provenanceBadges.map((b) => sanitizeUiText(b.label)),
      forbiddenStringCount: countForbiddenDomStrings(),
      cameraPose:
        cameraPose === null
          ? null
          : {
              target: [cameraPose.target[0], cameraPose.target[1], cameraPose.target[2]],
              azimuthDeg: cameraPose.azimuthDeg,
              elevationDeg: cameraPose.elevationDeg,
              distance: cameraPose.distance,
              fovDeg: cameraPose.fovDeg,
            },
    };
  }

  function waitSettled(): Promise<void> {
    if (hasRenderedOnce && !rafActive && !pendingFrame) {
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      settledResolvers.push(resolve);
      if (!rafActive && !hasRenderedOnce) {
        requestRender();
      }
    });
  }

  const debugHandle: SigmaPreviewDebugHandle = {
    setView: setViewInternal,
    setScale: setScaleInternal,
    setRepresentationStage: setRepresentationStageInternal,
    setRepresentationA11: setRepresentationA11Internal,
    setSteeringSubtab: setSteeringSubtabInternal,
    setFormationAxis: setFormationAxisInternal,
    getGlErrorCount: () => glErrorCount,
    isRafActive: () => rafActive,
    getState: getStateSnapshot,
    waitSettled,
    setMacroPruneLayerNL: setMacroPruneLayerNLInternal,
    setSteeringParams: setSteeringParamsInternal,
    setFormationStride: setFormationStrideInternal,
    setFormationSource: setFormationSourceInternal,
    resetCamera: resetCameraInternal,
  };

  if (typeof window !== 'undefined') {
    window.__sigmaPreviewDebug = debugHandle;
  }

  // Initial synchronous UI sync + single idle-RAF initial WebGL2 frame
  renderTopBarControls();
  renderTelemetryPill(currentScene);
  syncLandmarkContents(currentScene.landmarks);
  cameraPose = fitCameraToScenePreset(currentScene);
  requestRender();

  return debugHandle;
}

// Auto-mount when loaded directly by `src/sigma/app/preview.html`
if (typeof document !== 'undefined') {
  const rootEl = document.getElementById('sigma-preview-root');
  if (rootEl !== null) {
    mountSigmaPreviewHarness(rootEl);
  }
}
