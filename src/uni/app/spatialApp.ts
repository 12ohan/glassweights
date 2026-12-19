/**
 * Interactive WebGL2 Spatial App Shell for Nemotron-Labs-Diffusion-Uni
 * (`src/uni/app/spatialApp.ts`)
 *
 * Hosts studio glass, scalar/mask plates and directional guides across all 7 NLD-Uni views.
 *   - Pure Node-testable `createIdleRafScheduler` (strict idle-RAF gating: `rafActive === false` at rest)
 *   - Pure Node-testable `createAtlasUploadTracker` (content-addressed `RG32F` dedup)
 *   - Dedicated 2D `<canvas>` RGB inset panel (`pixelCanvas.ts`, D4)
 *   - Pooled 3D-to-2D overlay (`spatialOverlay.ts`, `<= 64` cell-number node cap)
 *   - Accessible timeline & Elastic-MoT dock (`timelineDock.ts`)
 *   - Collapsible 3-tab inspector drawer (`Inspect` | `Architecture` | `Ledger U1–U30`)
 *   - 28-beat isolated Guided Pedagogical Tour HUD (`createUniGuidedTour`)
 *   - `window.__uniSpatialDebug` E2E & diagnostic handle (`UniSpatialDebugHandle`)
 *
 * Strictly ZERO imports from `src/ui/controls.ts` (D4), `src/twotower/`, or `src/diffusion/`.
 * Strictly ZERO `Math.random()`.
 */

import { fitBallTree } from '../scene/glass';
import { GlassCameraController } from '../../render/glassCamera';
import { GlassSlabPass, StudioFloorPass } from '../../render/glassPasses';
import type { CameraPose } from '../../render/camera';
import {
  buildCameraSnapshot,
  projectWorldToClientCss,
  fitOpBoundsCamera,
  makeViewportMetrics,
  type CameraSnapshot,
  type ViewportMetrics,
} from '../../render/camera';
import { localToWorldOnFrame } from '../../render/sheetFrame';
import { RenderDevice } from '../../render/device';
import { LinesPass } from '../../render/lines';
import { clientPointToRay, pickMacroBay } from '../../render/pick';
import { FlatFlowRibbonsPass, RibbonsPass } from '../../render/ribbons';
import { SheetsPass } from '../../render/sheets';
import { SolidsPass } from '../../render/solids';
import {
  buildUniElasticD5Comparison,
  buildUniViewArchReadouts,
} from '../archReadouts';
import { createDefaultUniRuntimeBundle } from '../imageSampler';
import { analyzePrimeDepthFloorMismatch } from '../tree';
import { buildUniSpatialScene } from '../scene/index';
import { parseUniKeyWindowTag, pickHitToUniCell } from '../scene/provenance';
import {
  DEFAULT_UNI_SPATIAL_FOCUS_STATE,
  UNI_SPATIAL_VIEW_MODES,
  type UniOpdBayFocus,
  type UniPickIdentity,
  type UniRefinementStepPreset,
  type UniSpatialFocusState,
  type UniSpatialScene,
  type UniSpatialViewMode,
} from '../scene/types';
import { UniSession } from '../session';
import {
  formatSiIecBytes,
  UNI_CANONICAL_REFS,
  UNI_CONTEXT_TIERS,
  UNI_MIXED_COUNTS,
  searchUniLedger,
} from '../spec';
import type { UniFreeExploreRestoreState, UniTourState } from '../story/types';
import { createUniGuidedTour } from '../story/walkthrough';
import type {
  UniEditGuidanceMode,
  UniElasticPrefillMode,
  UniExecutionViewId,
  UniGainPresetId,
  UniScenePresetId,
  UniSessionTaskMode,
} from '../types';
import {
  handleUniTablistKeydown,
  shouldDeferGlobalShortcut,
  syncRovingTabindex,
} from './a11yHelpers';
import { mountModelSwitcher } from '../../shared/modelSwitcher';
import {
  advanceTimelineCursor,
  LOOP_END_DWELL_MS,
  readViewQueryParams,
  resolvePlayStartIndex,
  syncViewQueryParams,
  watchDevicePixelRatio,
} from '../../shared/playback';
import { createUniPixelCanvasPanel } from './pixelCanvas';
import { UniSpatialOverlay } from './spatialOverlay';
import {
  buildUniTimelineDockState,
  createUniTimelineDock,
  taskChoiceToSessionTaskMode,
} from './timelineDock';
import type {
  UniDockTaskChoice,
  UniInspectorTabId,
  UniOverlayRect,
  UniSpatialDebugHandle,
  UniSpatialDebugSnapshot,
} from './types';

// ============================================================================
// PURE NODE-TESTABLE STATE MACHINES (IDLE-RAF & RG32F ATLAS UPLOAD DEDUP)
// ============================================================================

export interface UniIdleRafSchedulerOptions {
  readonly onFrame: (nowMs: number, dtMs: number) => void;
  readonly requestFrameFn?: (callback: (nowMs: number) => void) => number;
  readonly cancelFrameFn?: (handle: number) => void;
}

export interface UniIdleRafScheduler {
  isActive(): boolean;
  getContinuousReasons(): readonly string[];
  requestFrame(): void;
  setContinuousReason(reason: string, active: boolean): void;
  dispose(): void;
}

/**
 * Strict idle-RAF scheduler guaranteeing `isActive() === false` at rest:
 * wakes only on `requestFrame()` or active `setContinuousReason(reason, true)`
 * (e.g., playback or camera fly), and immediately halts once settled.
 */
export function createIdleRafScheduler(
  options: UniIdleRafSchedulerOptions,
): UniIdleRafScheduler {
  const reqFn =
    options.requestFrameFn ??
    ((cb: (nowMs: number) => void) =>
      typeof requestAnimationFrame === 'function'
        ? requestAnimationFrame(cb)
        : (setTimeout(() => cb(Date.now()), 16) as unknown as number));

  const cancelFn =
    options.cancelFrameFn ??
    ((handle: number) => {
      if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(handle);
      } else {
        clearTimeout(handle);
      }
    });

  let rafActive = false;
  let rafHandle: number | null = null;
  let pendingOneShot = false;
  let lastTimestampMs: number | null = null;
  let disposed = false;
  const continuousReasons = new Set<string>();

  const scheduleNext = (): void => {
    if (disposed || rafHandle !== null) return;
    rafActive = true;
    rafHandle = reqFn(onTick);
  };

  const onTick = (nowMs: number): void => {
    rafHandle = null;
    if (disposed) {
      rafActive = false;
      lastTimestampMs = null;
      return;
    }

    pendingOneShot = false;
    const dtMs =
      lastTimestampMs === null ? 0 : Math.max(0, Math.min(100, nowMs - lastTimestampMs));
    lastTimestampMs = nowMs;

    options.onFrame(nowMs, dtMs);

    if (!disposed && (pendingOneShot || continuousReasons.size > 0)) {
      scheduleNext();
    } else {
      rafActive = false;
      lastTimestampMs = null;
    }
  };

  return {
    isActive(): boolean {
      return rafActive;
    },
    getContinuousReasons(): readonly string[] {
      return Array.from(continuousReasons);
    },
    requestFrame(): void {
      if (disposed) return;
      pendingOneShot = true;
      scheduleNext();
    },
    setContinuousReason(reason: string, active: boolean): void {
      if (disposed) return;
      if (active) {
        continuousReasons.add(reason);
        scheduleNext();
      } else {
        continuousReasons.delete(reason);
        if (continuousReasons.size === 0 && !pendingOneShot && rafHandle !== null) {
          cancelFn(rafHandle);
          rafHandle = null;
          rafActive = false;
          lastTimestampMs = null;
        }
      }
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      continuousReasons.clear();
      pendingOneShot = false;
      if (rafHandle !== null) {
        cancelFn(rafHandle);
        rafHandle = null;
      }
      rafActive = false;
      lastTimestampMs = null;
    },
  };
}

export interface UniAtlasUploadTracker {
  getLastAtlasKey(): string | null;
  getUploadCount(): number;
  shouldUpload(atlasKey: string | null): boolean;
  reset(): void;
}

/**
 * Pure content-addressed `RG32F` GPU texture upload deduplicator:
 * increments `atlasUploadCount` and returns `true` ONLY when `atlasKey !== null`
 * and `atlasKey !== lastAtlasKey`. Revisiting an identical `atlasKey` or passing
 * `null` (e.g., View 1 Macro) triggers `0` redundant uploads.
 */
export function createAtlasUploadTracker(): UniAtlasUploadTracker {
  let lastAtlasKey: string | null = null;
  let atlasUploadCount = 0;

  return {
    getLastAtlasKey(): string | null {
      return lastAtlasKey;
    },
    getUploadCount(): number {
      return atlasUploadCount;
    },
    shouldUpload(atlasKey: string | null): boolean {
      if (atlasKey === null) {
        return false;
      }
      if (atlasKey === lastAtlasKey) {
        return false;
      }
      lastAtlasKey = atlasKey;
      atlasUploadCount += 1;
      return true;
    },
    reset(): void {
      lastAtlasKey = null;
    },
  };
}

export interface UniTimelinePlaybackControllerOptions {
  readonly stepIntervalMs?: number;
  readonly endDwellMs?: number;
  readonly getCursor: () => { readonly index: number; readonly length: number } | null;
  readonly onSetIndex: (index: number) => void;
  readonly onStateChange: () => void;
}

export interface UniTimelinePlaybackController {
  isPlaying(): boolean;
  isLooping(): boolean;
  getNextDelayMs(): number;
  setLooping(loop: boolean): void;
  toggleLoop(): boolean;
  togglePlay(): boolean;
  stop(): void;
  tick(dtMs: number): boolean;
}

/**
 * Pure Node-testable timeline playback state machine built on `src/shared/playback.ts`:
 *   - Auto-rewinds from the final step (`curIdx >= length - 1`) back to index `0` (`Step 1/N`) on Play.
 *   - Stops on the exact tick landing on `length - 1` when `loop` is OFF (zero dead trailing tick).
 *   - Dwells `LOOP_END_DWELL_MS` (`1500 ms`) on the final step before wrapping to `0` when opt-in `Loop` is ON.
 */
export function createUniTimelinePlaybackController(
  options: UniTimelinePlaybackControllerOptions,
): UniTimelinePlaybackController {
  const stepIntervalMs = options.stepIntervalMs ?? PLAYBACK_STEP_INTERVAL_MS;
  const endDwellMs = options.endDwellMs ?? LOOP_END_DWELL_MS;

  let playing = false;
  let looping = false;
  let accumMs = 0;
  let nextDelayMs = stepIntervalMs;

  function stop(): void {
    if (!playing) return;
    playing = false;
    accumMs = 0;
    nextDelayMs = stepIntervalMs;
    options.onStateChange();
  }

  return {
    isPlaying(): boolean {
      return playing;
    },
    isLooping(): boolean {
      return looping;
    },
    getNextDelayMs(): number {
      return nextDelayMs;
    },
    setLooping(loop: boolean): void {
      if (looping === loop) return;
      looping = loop;
      if (!looping && playing) {
        const cur = options.getCursor();
        if (cur && cur.length > 0 && cur.index >= cur.length - 1) {
          stop();
          return;
        }
      }
      options.onStateChange();
    },
    toggleLoop(): boolean {
      const next = !looping;
      looping = next;
      if (!looping && playing) {
        const cur = options.getCursor();
        if (cur && cur.length > 0 && cur.index >= cur.length - 1) {
          stop();
          return looping;
        }
      }
      options.onStateChange();
      return looping;
    },
    togglePlay(): boolean {
      if (playing) {
        stop();
        return false;
      }
      const cur = options.getCursor();
      if (!cur || cur.length <= 1) {
        return false;
      }
      const maxIndex = cur.length - 1;
      const startIndex = resolvePlayStartIndex(cur.index, maxIndex);
      playing = true;
      accumMs = 0;
      nextDelayMs = stepIntervalMs;
      if (startIndex !== cur.index) {
        options.onSetIndex(startIndex);
      }
      options.onStateChange();
      return true;
    },
    stop,
    tick(dtMs: number): boolean {
      if (!playing) return false;
      accumMs += Math.max(0, dtMs);
      if (accumMs < nextDelayMs) return false;
      accumMs = 0;

      const cur = options.getCursor();
      if (!cur || cur.length <= 1) {
        stop();
        return false;
      }
      const maxIndex = cur.length - 1;
      const step = advanceTimelineCursor(cur.index, maxIndex, looping);

      if (step.wrapped) {
        nextDelayMs = stepIntervalMs;
        options.onSetIndex(step.nextIndex);
        options.onStateChange();
        return true;
      }

      if (step.shouldStop) {
        playing = false;
        accumMs = 0;
        nextDelayMs = stepIntervalMs;
        if (step.nextIndex !== cur.index) {
          options.onSetIndex(step.nextIndex);
        }
        options.onStateChange();
        return true;
      }

      nextDelayMs = step.reachedEnd && looping ? endDwellMs : stepIntervalMs;
      options.onSetIndex(step.nextIndex);
      options.onStateChange();
      return true;
    },
  };
}

export interface UniBallTreeStagePlayerOptions {
  readonly stepIntervalMs?: number;
  readonly getState: () => { readonly stageIndex: number; readonly maxStage: number };
  readonly onSetStage: (stageIndex: number) => void;
  readonly onStateChange: () => void;
}

export interface UniBallTreeStagePlayer {
  isPlaying(): boolean;
  toggle(): boolean;
  stop(): void;
  tick(dtMs: number): boolean;
}

/**
 * Pure Node-testable stage-play state machine for View 4 (`ball_tree`):
 * loops `stageIndex ∈ [-1 .. refinementSteps]` with `0 B` extra session RAM,
 * auto-rewinding from the final stage back to `-1` when Play is pressed.
 */
export function createUniBallTreeStagePlayer(
  options: UniBallTreeStagePlayerOptions,
): UniBallTreeStagePlayer {
  const stepIntervalMs = options.stepIntervalMs ?? BALL_TREE_STAGE_INTERVAL_MS;
  let playing = false;
  let accumMs = 0;

  function stop(): void {
    if (!playing) return;
    playing = false;
    accumMs = 0;
    options.onStateChange();
  }

  return {
    isPlaying(): boolean {
      return playing;
    },
    toggle(): boolean {
      if (playing) {
        stop();
        return false;
      }
      const { stageIndex, maxStage } = options.getState();
      playing = true;
      accumMs = 0;
      if (stageIndex >= maxStage) {
        options.onSetStage(-1);
      }
      options.onStateChange();
      return true;
    },
    stop,
    tick(dtMs: number): boolean {
      if (!playing) return false;
      accumMs += Math.max(0, dtMs);
      if (accumMs < stepIntervalMs) return false;
      accumMs = 0;
      const { stageIndex, maxStage } = options.getState();
      const nextStage = stageIndex >= maxStage ? -1 : stageIndex + 1;
      options.onSetStage(nextStage);
      return true;
    },
  };
}

const REFINEMENT_4X6_PLATES: ReadonlySet<string> = new Set([
  'vq_code_stage',
  'vq_paper_age',
  'vq_tree_level',
  'vq_mask_noise',
  'vq_stratified_order',
  'vq_unmask_rank',
]);

const REFINEMENT_24_ROW_PLATES: ReadonlySet<string> = new Set([
  'vq_tree_embeddings',
  'cfg_branch_0_logits',
  'cfg_branch_1_logits',
  'cfg_branch_2_logits',
  'cfg_guided_logits',
]);

/**
 * Pure helper mapping a View 5 (`refinement`) `UniPickIdentity` hit into a marked `4×6` grid
 * cell index (`0..23`):
 *   - `4×6` spatial plates (`vq_code_stage`, `vq_paper_age`, `vq_tree_level`, `vq_mask_noise`,
 *     `vq_stratified_order`, `vq_unmask_rank`) -> `row * 6 + col` (`0..23`)
 *   - `4×4` content-only `stratified_order` plate -> `row * 6 + col` (content cols `0..3`)
 *   - `24×*` row-indexed plates (`vq_tree_embeddings`, `cfg_*_logits`) -> `row` (`0..23`)
 */
export function resolveRefinementGridCellFromPick(picked: UniPickIdentity): number | null {
  const key = picked.tensorKey ?? picked.partId ?? '';

  if (REFINEMENT_4X6_PLATES.has(key)) {
    if (
      picked.row !== null &&
      picked.col !== null &&
      picked.row >= 0 &&
      picked.row < 4 &&
      picked.col >= 0 &&
      picked.col < 6
    ) {
      return picked.row * 6 + picked.col;
    }
    return null;
  }

  if (key === 'stratified_order') {
    if (
      picked.row !== null &&
      picked.col !== null &&
      picked.row >= 0 &&
      picked.row < 4 &&
      picked.col >= 0 &&
      picked.col < 4
    ) {
      return picked.row * 6 + picked.col;
    }
    return null;
  }

  if (REFINEMENT_24_ROW_PLATES.has(key)) {
    if (picked.row !== null && picked.row >= 0 && picked.row < 24) {
      return picked.row;
    }
    if (picked.tokenIndex !== null && picked.tokenIndex >= 0 && picked.tokenIndex < 24) {
      return picked.tokenIndex;
    }
    return null;
  }

  if (picked.tokenIndex !== null && picked.tokenIndex >= 0 && picked.tokenIndex < 24) {
    return picked.tokenIndex;
  }
  return null;
}

// ============================================================================
// APP CONSTANTS & DOM HELPERS
// ============================================================================

const PLAYBACK_STEP_INTERVAL_MS = 850;
const STREAM_STEP_INTERVAL_MS = 160;
const BALL_TREE_STAGE_INTERVAL_MS = 550;
const LAYER_PRESETS: readonly number[] = [0, 17, 18, 33];
const ACTIVATION_STEP_PRESETS: readonly (4 | 8 | 16)[] = [4, 8, 16];
const REFINEMENT_STEP_PRESETS: readonly UniRefinementStepPreset[] = [1, 2, 4, 8, 16, 24];
const TEXT_HORIZON_PRESETS: readonly number[] = [8, 24, 30, 40];
const EXECUTION_VIEW_CHOICES: readonly {
  readonly id: UniExecutionViewId;
  readonly label: string;
}[] = [
  { id: 'text_understanding', label: 'Text (34U)' },
  { id: 'visual_understanding', label: 'VLM (34U)' },
  { id: 'object_grounding', label: 'Ground (34U)' },
  { id: 'text_to_image', label: 'T2I (18U+34G)' },
  { id: 'image_edit', label: 'Edit (18U+34G)' },
  { id: 'interleaved_mixed', label: 'Mixed (U7)' },
];
const SCENE_PRESET_CHOICES: readonly {
  readonly id: UniScenePresetId;
  readonly label: string;
}[] = [
  { id: 'sunlit_cat_16x16', label: 'Sunlit Cat (16×16)' },
  { id: 'harbor_panorama_16x8', label: 'Harbor Panorama (16×8)' },
  { id: 'geometric_blocks_16x16', label: 'Geometric Blocks (16×16)' },
];
const INSPECTOR_TABS: readonly {
  readonly id: UniInspectorTabId;
  readonly label: string;
}[] = [
  { id: 'inspect', label: 'Inspect' },
  { id: 'architecture', label: 'Architecture' },
  { id: 'ledger', label: 'Ledger U1–U30' },
];

type LedgerFilterCategory =
  | 'all'
  | 'browser_guard'
  | 'architecture_elastic'
  | 'diffusion_tree'
  | 'multimodal_codec'
  | 'training_serving'
  | 'provenance_license';

const LEDGER_FILTERS: readonly {
  readonly id: LedgerFilterCategory;
  readonly label: string;
}[] = [
  { id: 'all', label: 'All (35)' },
  { id: 'diffusion_tree', label: 'Diffusion/tree' },
  { id: 'browser_guard', label: 'Guards' },
  { id: 'architecture_elastic', label: 'Elastic' },
  { id: 'multimodal_codec', label: 'Multimodal' },
  { id: 'training_serving', label: 'Train/OPD' },
  { id: 'provenance_license', label: 'Provenance' },
];

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function addKvRow(grid: HTMLElement, key: string, value: string): void {
  grid.append(el('span', 'uni-kv-key', key), el('span', 'uni-kv-val', value));
}

function formatCompactCount(n: number): string {
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(2)}K`;
  return String(n);
}

// ============================================================================
// MAIN WEBGL2 SPATIAL APPLICATION SHELL
// ============================================================================

export interface UniSpatialAppInstance {
  getDebugSnapshot(): UniSpatialDebugSnapshot;
  getDebugHandle(): UniSpatialDebugHandle;
  dispose(): void;
}

interface GlPassesBundle {
  readonly device: RenderDevice;
  glass: GlassSlabPass;
  floor: StudioFloorPass;
  readonly solids: SolidsPass;
  readonly lines: LinesPass;
  readonly ribbons: RibbonsPass;
  readonly flatFlow: FlatFlowRibbonsPass;
  readonly sheets: SheetsPass;
}

export function createUniSpatialApp(root: HTMLElement): UniSpatialAppInstance {
  root.innerHTML = '';

  const bundle = createDefaultUniRuntimeBundle();
  const freeSession = new UniSession(bundle);
  const initialBranch = freeSession.startBranch({
    taskMode: 'text_to_image',
    label: 'T2I · Elastic-Pruned',
    prefillMode: 'elastic_pruned',
    gainPresetId: 'mini_default',
    activationSteps: 4,
    refinementSteps: 4,
  });
  freeSession.runBranchToCompletion(initialBranch.branchId, 4);

  const tour = createUniGuidedTour(bundle);
  const atlasTracker = createAtlasUploadTracker();

  let disposed = false;
  let viewMode: UniSpatialViewMode = 'macro';
  const initialQuery = readViewQueryParams();
  if (
    initialQuery.view &&
    UNI_SPATIAL_VIEW_MODES.some((v) => v.id === initialQuery.view)
  ) {
    viewMode = initialQuery.view as UniSpatialViewMode;
  }
  const bootedBranch = freeSession.getBranch(initialBranch.branchId);
  if (
    initialQuery.step !== null &&
    bootedBranch &&
    bootedBranch.recordIds.length > 0
  ) {
    const clampedStep = Math.max(
      0,
      Math.min(bootedBranch.recordIds.length - 1, initialQuery.step),
    );
    freeSession.setActiveRecord(bootedBranch.recordIds[clampedStep]!);
  }

  let inspectorTab: UniInspectorTabId = 'inspect';
  const narrowScreen = window.matchMedia('(max-width: 899px)');
  let inspectorCollapsed = narrowScreen.matches;
  let ledgerFilter: LedgerFilterCategory = 'all';
  let ledgerQuery = '';
  let isStreamingRun = false;
  let streamAccumMs = 0;
  let glErrorCount = 0;
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');

  let focus: UniSpatialFocusState = {
    ...DEFAULT_UNI_SPATIAL_FOCUS_STATE,
    executionViewId: 'text_to_image',
    prefillMode: 'elastic_pruned',
    selectedLayerIndex: 17,
    jointLayerIndex: 17,
    batchRow: 1,
    cfgBranchRow: 1,
  };
  let preferredGenPrefillMode: UniElasticPrefillMode = 'elastic_pruned';

  let hoveredCell: UniPickIdentity | null = null;
  let selectedCell: UniPickIdentity | null = null;
  let selectedPartId: string | null = null;

  let currentScene: UniSpatialScene = buildUniSpatialScene(viewMode, freeSession, focus);
  let cameraSnapshot: CameraSnapshot | null = null;
  let sceneDirtyForGl = true;

  // --------------------------------------------------------------------------
  // DOM SKELETON
  // --------------------------------------------------------------------------

  const shell = el('div', 'uni-app-shell');
  shell.dataset.testid = 'uni-app-shell';

  // Top Header Bar
  const topbar = el('header', 'uni-topbar');
  const brand = el('div', 'uni-brand');
  brand.append(
    el('span', 'uni-brand-mark', 'NLD-UNI'),
    el('h1', 'uni-brand-title', 'Nemotron-Labs-Diffusion-Uni'),
    el('span', 'uni-brand-sub', '18.27B Elastic-MoT · 34L (18J + 16S)'),
  );

  const viewTablist = el('div', 'uni-view-tablist');
  viewTablist.setAttribute('role', 'tablist');
  viewTablist.setAttribute('aria-label', 'NLD-Uni spatial views');

  const viewTabButtons: HTMLButtonElement[] = [];
  for (let i = 0; i < UNI_SPATIAL_VIEW_MODES.length; i++) {
    const desc = UNI_SPATIAL_VIEW_MODES[i]!;
    const btn = el('button', 'uni-view-tab');
    btn.type = 'button';
    btn.setAttribute('role', 'tab');
    btn.id = `uni-view-${desc.id}`;
    btn.setAttribute('aria-controls', 'uni-stage-panel');
    btn.dataset.viewMode = desc.id;
    btn.dataset.testid = `uni-view-tab-${desc.id}`;
    btn.title = `${desc.viewNumber}. ${desc.label} — ${desc.description}`;
    btn.append(
      el('span', 'uni-view-tab-num', String(desc.viewNumber)),
      el('span', undefined, desc.shortLabel),
    );
    btn.addEventListener('click', () => {
      if (tour.isActive()) {
        exitTourInternal(false);
      }
      setViewInternal(desc.id, true);
    });
    btn.addEventListener('keydown', (ev) => {
      const curIdx = UNI_SPATIAL_VIEW_MODES.findIndex((v) => v.id === viewMode);
      handleUniTablistKeydown(ev, viewTabButtons, curIdx >= 0 ? curIdx : 0, (nextIdx) => {
        if (tour.isActive()) {
          exitTourInternal(false);
        }
        setViewInternal(UNI_SPATIAL_VIEW_MODES[nextIdx]!.id, true);
      });
    });
    viewTabButtons.push(btn);
    viewTablist.appendChild(btn);
  }
  syncRovingTabindex(viewTabButtons, 0);

  const topActions = el('div', 'uni-topbar-actions');

  const tourLaunchBtn = el('button', 'uni-action-btn uni-action-btn--tour', 'Guided Tour (28)');
  tourLaunchBtn.type = 'button';
  tourLaunchBtn.dataset.testid = 'uni-tour-launch-btn';
  tourLaunchBtn.addEventListener('click', () => {
    if (tour.isActive()) {
      exitTourInternal(true);
    } else {
      startTourInternal(0);
    }
  });

  const resetCamBtn = el('button', 'uni-action-btn', 'Reset View');
  resetCamBtn.type = 'button';
  resetCamBtn.dataset.testid = 'uni-reset-camera-btn';
  resetCamBtn.addEventListener('click', () => {
    flyToCurrentScenePreset(true);
  });

  const inspectorToggleBtn = el('button', 'uni-action-btn', 'Hide Inspector');
  inspectorToggleBtn.type = 'button';
  inspectorToggleBtn.dataset.testid = 'uni-inspector-toggle-btn';
  inspectorToggleBtn.setAttribute('aria-controls', 'uni-inspector-drawer');
  inspectorToggleBtn.addEventListener('click', () => {
    toggleInspectorCollapsed();
  });

  const baseUrl = (import.meta.env.BASE_URL || '../').replace(/\/?$/, '/');

  topActions.append(
    tourLaunchBtn,
    resetCamBtn,
    inspectorToggleBtn,
  );
  const modelSwitcher = mountModelSwitcher(topActions, {
    activeId: 'uni',
    baseUrl,
    theme: 'light',
  });
  topbar.append(brand, viewTablist, topActions);

  // Main Workspace
  const workspace = el('div', 'uni-workspace');
  const stageColumn = el('div', 'uni-stage-column');
  stageColumn.id = 'uni-stage-panel';
  stageColumn.tabIndex = 0;
  stageColumn.setAttribute('role', 'tabpanel');
  const status = el('div', 'uni-live-status');
  status.setAttribute('role', 'status');
  status.setAttribute('aria-atomic', 'true');
  stageColumn.appendChild(status);
  const viewportHost = el('div', 'uni-viewport-host');
  viewportHost.dataset.testid = 'uni-viewport-host';

  const canvas = el('canvas', 'uni-webgl-canvas');
  canvas.dataset.testid = 'uni-webgl-canvas';
  canvas.setAttribute('aria-label', 'Interactive 3D NLD-Uni WebGL2 drafting stage');
  viewportHost.appendChild(canvas);

  const glFallback = el('div', 'uni-webgl-fallback');
  glFallback.dataset.testid = 'uni-webgl-fallback';
  glFallback.hidden = true;
  glFallback.setAttribute('role', 'alert');
  viewportHost.appendChild(glFallback);

  // Floating Stage Title & Provenance Badges HUD
  const stageHud = el('div', 'uni-stage-hud');
  const stageHudRow = el('div', 'uni-stage-hud-row');
  const stageTitleCard = el('details', 'uni-stage-title-card');
  const stageSummary = el('summary', 'uni-stage-summary');
  const stageNoteCount = el('span', 'uni-stage-note-count');
  const stageTitleEl = el('h2', 'uni-stage-title');
  const compactTitle = el('span', 'uni-compact-title');
  const stageSubtitleEl = el('p', 'uni-stage-subtitle');
  const stageBadgesEl = el('div', 'uni-badge-strip');
  stageSummary.append(stageTitleEl, compactTitle, stageNoteCount);
  stageTitleCard.append(stageSummary, stageSubtitleEl, stageBadgesEl);
  stageTitleCard.addEventListener('toggle', () => scheduler.requestFrame());
  stageSummary.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && stageTitleCard.open) {
      ev.stopPropagation();
      stageTitleCard.open = false;
    }
  });

  const opdReadOnlyBanner = el(
    'div',
    'uni-opd-readonly-banner',
    'READ-ONLY · NO GRADIENTS · FORWARD REFERENCE ONLY',
  );
  opdReadOnlyBanner.dataset.testid = 'uni-opd-readonly-banner';
  opdReadOnlyBanner.hidden = true;

  stageHudRow.append(stageTitleCard, opdReadOnlyBanner);
  stageHud.appendChild(stageHudRow);
  viewportHost.appendChild(stageHud);

  // Pooled 3D-to-2D Overlay
  const overlay = new UniSpatialOverlay(viewportHost);

  // Dedicated 2D RGB Inset Strip Host (D4)
  const rgbInsetHost = el('div', 'uni-rgb-inset-host');
  rgbInsetHost.dataset.testid = 'uni-rgb-inset-host';
  viewportHost.appendChild(rgbInsetHost);
  const pixelPanel = createUniPixelCanvasPanel(rgbInsetHost);

  // 28-Beat Guided Tour HUD Card (non-modal region anchored top-right)
  const tourHud = el('aside', 'uni-tour-hud');
  tourHud.dataset.testid = 'uni-tour-hud';
  tourHud.setAttribute('role', 'region');
  tourHud.setAttribute('aria-label', 'Guided Pedagogical Tour');
  tourHud.tabIndex = -1;
  tourHud.hidden = true;

  const tourActsRow = el('div', 'uni-tour-acts');
  const tourActButtons: HTMLButtonElement[] = [];
  for (let i = 0; i < tour.acts.length; i++) {
    const act = tour.acts[i]!;
    const btn = el('button', 'uni-tour-act-btn', `Act ${act.actNumber}: ${act.shortTitle}`);
    btn.type = 'button';
    btn.dataset.testid = `uni-tour-act-${act.id}`;
    btn.addEventListener('click', () => {
      goToTourBeatInternal(act.startBeatIndex);
    });
    tourActButtons.push(btn);
    tourActsRow.appendChild(btn);
  }

  const tourHeader = el('div', 'uni-tour-header');
  const tourBeatCounter = el('span', 'uni-tour-beat-counter', 'Beat 1 / 28');
  const tourExitBtn = el('button', 'uni-action-btn', 'Exit Tour');
  tourExitBtn.type = 'button';
  tourExitBtn.dataset.testid = 'uni-tour-exit-btn';
  tourExitBtn.addEventListener('click', () => exitTourInternal(true));
  tourHeader.append(tourBeatCounter, tourExitBtn);

  const tourTitleEl = el('h2', 'uni-tour-title');
  const tourTakeawayEl = el('p', 'uni-tour-takeaway');
  const tourNarrativeEl = el('p', 'uni-tour-narrative');
  const tourEquationEl = el('div', 'uni-tour-equation');

  const tourFooter = el('div', 'uni-tour-footer');
  const tourRefsEl = el('div', 'uni-tour-refs');
  const tourNavEl = el('div', 'uni-tour-nav');
  const tourPrevBtn = el('button', 'uni-action-btn', '← Prev');
  tourPrevBtn.type = 'button';
  tourPrevBtn.dataset.testid = 'uni-tour-prev-btn';
  tourPrevBtn.addEventListener('click', () => {
    const st = tour.getState();
    goToTourBeatInternal(Math.max(0, st.beatIndex - 1));
  });
  const tourNextBtn = el('button', 'uni-action-btn uni-action-btn--tour', 'Next →');
  tourNextBtn.type = 'button';
  tourNextBtn.dataset.testid = 'uni-tour-next-btn';
  tourNextBtn.addEventListener('click', () => {
    const st = tour.getState();
    if (st.beatIndex >= st.beatCount - 1) {
      exitTourInternal(true);
    } else {
      goToTourBeatInternal(st.beatIndex + 1);
    }
  });
  tourNavEl.append(tourPrevBtn, tourNextBtn);
  tourFooter.append(tourRefsEl, tourNavEl);

  tourHud.append(
    tourActsRow,
    tourHeader,
    tourTitleEl,
    tourTakeawayEl,
    tourNarrativeEl,
    tourEquationEl,
    tourFooter,
  );
  viewportHost.appendChild(tourHud);

  // Bottom Timeline Dock Host
  const dockHost = el('div', 'uni-dock-host');
  const timelineDock = createUniTimelineDock(dockHost, {
    onStepBack: () => stepCursorBy(-1),
    onStepForward: () => stepCursorBy(1),
    onScrubIndex: (idx) => scrubToRecordIndex(idx),
    onTogglePlay: () => togglePlayback(),
    onToggleLoop: () => toggleLoop(),
    onToggleStreamRun: () => toggleStreamRun(),
    onExecuteNextStep: () => executeNextStep(),
    onSelectTaskChoice: (choice) => selectDockTaskChoice(choice),
    onSelectPrefillMode: (mode) => setPrefillModeInternal(mode),
    onForkBranch: () => forkCurrentBranch(),
    onSwitchBranch: (branchId) => switchToBranch(branchId),
  });

  const stage = el('div', 'uni-stage-main');
  const panels = el('div', 'uni-stage-panels');
  panels.append(tourHud, rgbInsetHost);
  stage.append(viewportHost, panels);
  stageColumn.append(stage, dockHost);

  // Collapsible Right 3-Tab Inspector Drawer
  const inspectorDrawer = el('aside', 'uni-inspector-drawer');
  inspectorDrawer.id = 'uni-inspector-drawer';
  inspectorDrawer.dataset.testid = 'uni-inspector-drawer';
  inspectorDrawer.setAttribute('aria-label', 'NLD-Uni architectural inspector');

  const inspectorTablist = el('div', 'uni-inspector-tablist');
  inspectorTablist.setAttribute('role', 'tablist');
  inspectorTablist.setAttribute('aria-label', 'Inspector panels');

  const inspectorTabButtons: HTMLButtonElement[] = [];
  for (let i = 0; i < INSPECTOR_TABS.length; i++) {
    const tab = INSPECTOR_TABS[i]!;
    const btn = el('button', 'uni-inspector-tab', tab.label);
    btn.type = 'button';
    btn.setAttribute('role', 'tab');
    btn.id = `uni-tab-${tab.id}`;
    btn.setAttribute('aria-controls', 'uni-inspector-panel');
    btn.dataset.testid = `uni-inspector-tab-${tab.id}`;
    btn.addEventListener('click', () => {
      inspectorTab = tab.id;
      syncInspectorTabs();
      renderInspectorBody();
    });
    btn.addEventListener('keydown', (ev) => {
      const curIdx = INSPECTOR_TABS.findIndex((t) => t.id === inspectorTab);
      handleUniTablistKeydown(ev, inspectorTabButtons, curIdx >= 0 ? curIdx : 0, (nextIdx) => {
        inspectorTab = INSPECTOR_TABS[nextIdx]!.id;
        syncInspectorTabs();
        renderInspectorBody();
      });
    });
    inspectorTabButtons.push(btn);
    inspectorTablist.appendChild(btn);
  }
  syncRovingTabindex(inspectorTabButtons, 0);

  const inspectorBody = el('div', 'uni-inspector-body');
  inspectorBody.id = 'uni-inspector-panel';
  inspectorBody.tabIndex = 0;
  inspectorBody.setAttribute('role', 'tabpanel');
  inspectorBody.dataset.testid = 'uni-inspector-body';

  inspectorDrawer.append(inspectorTablist, inspectorBody);
  workspace.append(stageColumn, inspectorDrawer);
  shell.append(topbar, workspace);
  root.appendChild(shell);

  // --------------------------------------------------------------------------
  // WEBGL2 PASS INITIALIZATION & CONTEXT LOSS RESILIENCE
  // --------------------------------------------------------------------------

  let glBundle: GlPassesBundle | null = null;

  function drainGlErrors(): void {
    if (!glBundle || glBundle.device.isLost) return;
    const gl = glBundle.device.gl;
    for (let guard = 0; guard < 16; guard++) {
      const err = gl.getError();
      if (err === gl.NO_ERROR) break;
      glErrorCount += 1;
    }
  }

  type Owner = { dispose(): void };
  let gpuOwners: Owner[] = [];
  function releaseGpu(): void {
    glBundle = null;
    for (const owner of gpuOwners.reverse()) owner.dispose();
    gpuOwners = [];
  }

  function initWebGl(restoring = false): boolean {
    // Publish only a complete set. Phase 0A constructors clean up their own
    // partial allocations; the owner rolls back earlier successful passes.
    const claim = <T extends Owner>(resource: T): T => {
      gpuOwners.push(resource);
      return resource;
    };
    try {
      const device = claim(new RenderDevice(canvas));
      const gl = device.gl;
      glBundle = {
        device,
        glass: claim(new GlassSlabPass(gl)),
        floor: claim(new StudioFloorPass(gl)),
        solids: claim(new SolidsPass(gl)),
        lines: claim(new LinesPass(gl)),
        ribbons: claim(new RibbonsPass(gl)),
        flatFlow: claim(new FlatFlowRibbonsPass(gl)),
        sheets: claim(new SheetsPass(gl)),
      };
      atlasTracker.reset();
      sceneDirtyForGl = true;
      glFallback.hidden = true;
      drainGlErrors();
      return true;
    } catch (err) {
      releaseGpu();
      glFallback.hidden = false;
      const reason = err instanceof Error ? err.message : 'resource allocation failed';
      glFallback.textContent = `WebGL2 ${restoring ? 'restore failed' : 'unavailable'}: ${reason}. The inspector and RGB previews remain available.`;
      return false;
    }
  }

  initWebGl();

  const onContextLost = (ev: Event): void => {
    ev.preventDefault();
    glBundle?.device.markLost(true);
    releaseGpu();
    stopAllPlayback();
    camera.snap(camera.pose);
    lastCameraFrameMs = null;
    glFallback.hidden = false;
    glFallback.textContent = 'WebGL2 context lost — waiting for GPU restoration…';
  };

  const onContextRestored = (): void => {
    if (disposed || glBundle) return;
    if (initWebGl(true)) scheduler.requestFrame();
  };

  canvas.addEventListener('webglcontextlost', onContextLost);
  canvas.addEventListener('webglcontextrestored', onContextRestored);

  // --------------------------------------------------------------------------
  // VIEWPORT METRICS, CAMERA FITTING & RENDER PIPELINE
  // --------------------------------------------------------------------------

  function readViewportMetrics(): ViewportMetrics {
    const rect = canvas.getBoundingClientRect();
    const { width: w, height: h } = rect;
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    return makeViewportMetrics(rect.left, rect.top, w, h, dpr, 0, 0);
  }

  const separatePanels = window.matchMedia('(max-height: 650px), (max-width: 899px)');
  function computePresetPose(
    metrics = readViewportMetrics(),
    azimuthDeg = currentScene.glass?.cloud && metrics.innerWidth < 600 ? 81 : currentScene.cameraPreset.azimuthDeg,
    elevationDeg = currentScene.glass?.cloud && metrics.innerWidth < 600 ? 49 : currentScene.cameraPreset.elevationDeg,
  ): CameraPose {
    const studio = currentScene.glass;
    if (studio?.cloud) {
      return fitBallTree(studio.cloud, studio.slabs, metrics, azimuthDeg, elevationDeg, tour.isActive());
    }
    const shortStage = metrics.innerHeight < 360;
    const overlayTour = tour.isActive() && !separatePanels.matches;
    const overlayRgb = currentScene.rgbPreviews.length > 0 && !separatePanels.matches;
    return fitOpBoundsCamera(currentScene.cameraPreset.fitBounds, metrics, {
      azimuthDeg,
      elevationDeg,
      topInsetPx: shortStage ? Math.min(48, metrics.innerHeight / 5) : overlayTour ? 116 : studio && metrics.innerWidth < 600 ? 88 : 56,
      bottomInsetPx: shortStage ? 8 : overlayRgb ? 180 : studio ? 18 : 40,
      fillFraction: studio ? 0.97 : 0.82,
      fovDeg: studio ? 26 : undefined,
    });
  }

  const camera = new GlassCameraController(computePresetPose(), motion.matches);
  camera.fitOrbit = (azimuth, elevation) => computePresetPose(readViewportMetrics(), azimuth, elevation);

  function flyToCurrentScenePreset(animate: boolean): void {
    const target = computePresetPose();
    lastCameraFrameMs = null;
    if (animate) camera.preset(target);
    else camera.snap(target);
    if (camera.moving) scheduler.requestFrame();
    else renderFrameNow();
  }

  function uploadSceneToGpuIfNeeded(): void {
    if (!glBundle || glBundle.device.isLost || !sceneDirtyForGl) return;
    const scene = currentScene;

    if (scene.glass) {
      glBundle.glass.uploadSlabs(scene.glass.slabs, scene.glass.manifolds);
    } else {
      glBundle.solids.upload(scene.solidData, scene.solidCount);
      glBundle.sheets.upload(
        scene.sheetData,
        scene.sheetCount,
        scene.sheetBasisData,
        scene.sheetRevealData,
      );
    }
    glBundle.lines.upload(scene.lineData, scene.lineCount);
    glBundle.ribbons.upload(scene.ribbonData, scene.ribbonCount);
    glBundle.flatFlow.upload(scene.flowVertices, scene.flowIndices);

    if (scene.valueAtlas && atlasTracker.shouldUpload(scene.atlasKey)) {
      const { width, height, data } = scene.valueAtlas;
      if (scene.glass) glBundle.glass.uploadValueAtlas(scene.valueAtlas);
      else glBundle.sheets.uploadValueAtlas(width, height, data);
    }

    sceneDirtyForGl = false;
    drainGlErrors();
  }

  function computeOverlayAvoidRects(metrics: ViewportMetrics): UniOverlayRect[] {
    const avoid: UniOverlayRect[] = [];
    const hostX = metrics.hostOriginX;
    const hostY = metrics.hostOriginY;

    const addElementRect = (node: HTMLElement | null): void => {
      if (!node || node.hidden) return;
      const r = node.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0 || r.left >= hostX + metrics.hostWidth || r.top >= hostY + metrics.hostHeight) return;
      avoid.push({
        x0: r.left - hostX,
        y0: r.top - hostY,
        x1: r.right - hostX,
        y1: r.bottom - hostY,
      });
    };

    addElementRect(stageTitleCard);
    if (!opdReadOnlyBanner.hidden) addElementRect(opdReadOnlyBanner);
    if (currentScene.rgbPreviews.length > 0) addElementRect(rgbInsetHost);
    if (!tourHud.hidden) addElementRect(tourHud);
    return avoid;
  }

  function renderFrameNow(): void {
    if (disposed || !canvas.clientWidth || !canvas.clientHeight) return;
    const metrics = readViewportMetrics();
    const snapshot = buildCameraSnapshot(camera.pose, currentScene.fitBounds, metrics);
    cameraSnapshot = snapshot;

    if (glBundle && !glBundle.device.isLost) {
      uploadSceneToGpuIfNeeded();
      const fb = glBundle.device.ensureSize(metrics);
      glBundle.device.beginFrame(fb);
      if (currentScene.glass) {
        glBundle.floor.draw(snapshot, currentScene.glass.floor);
        glBundle.glass.draw(snapshot);
      } else {
        glBundle.solids.draw(snapshot.viewProj);
        glBundle.sheets.draw(snapshot.viewProj);
      }
      glBundle.lines.draw(snapshot.viewProj, fb.vpWidth, fb.vpHeight, metrics.dpr, snapshot.eye);
      glBundle.ribbons.draw(snapshot.viewProj);
      glBundle.flatFlow.draw(snapshot.viewProj, -1);
      glBundle.device.endFrame(fb);
      drainGlErrors();
    }

    overlay.update({
      scene: currentScene,
      snapshot,
      hoveredCell,
      selectedPartId,
      topInsetPx: 52,
      bottomInsetPx: separatePanels.matches ? 8 : currentScene.rgbPreviews.length > 0 ? 156 : 18,
      avoidRects: computeOverlayAvoidRects(metrics),
    });
  }

  // --------------------------------------------------------------------------
  // IDLE-RAF SCHEDULER
  // --------------------------------------------------------------------------

  let lastCameraFrameMs: number | null = null;
  let lastPlaybackFrameMs: number | null = null;
  const scheduler = createIdleRafScheduler({
    onFrame: (nowMs, dtMs) => {
      // Playback caps long frames. The analytic camera spring can integrate
      // the entire interval, even when a software renderer throttles RAF.
      const seconds = lastCameraFrameMs === null ? 1 / 60 : (nowMs - lastCameraFrameMs) / 1000;
      if (camera.advance(seconds)) {
        lastCameraFrameMs = nowMs;
        scheduler.requestFrame();
      } else {
        lastCameraFrameMs = null;
      }

      const rawWallDtMs =
        lastPlaybackFrameMs === null ? dtMs : Math.max(dtMs, nowMs - lastPlaybackFrameMs);

      if (timelinePlayer.isPlaying()) {
        if (locked()) {
          timelinePlayer.stop();
        } else {
          timelinePlayer.tick(Math.min(rawWallDtMs, PLAYBACK_STEP_INTERVAL_MS));
        }
      }

      if (isStreamingRun) {
        if (locked()) {
          stopStreamingRun();
        } else {
          streamAccumMs += Math.min(rawWallDtMs, STREAM_STEP_INTERVAL_MS);
          if (streamAccumMs >= STREAM_STEP_INTERVAL_MS) {
            streamAccumMs = 0;
            advanceStreamStep();
          }
        }
      }

      if (ballTreeStagePlayer.isPlaying()) {
        if (tour.isActive() || viewMode !== 'ball_tree') {
          ballTreeStagePlayer.stop();
        } else {
          ballTreeStagePlayer.tick(Math.min(rawWallDtMs, BALL_TREE_STAGE_INTERVAL_MS));
        }
      }

      const stillDiscretePlaying =
        timelinePlayer.isPlaying() || isStreamingRun || ballTreeStagePlayer.isPlaying();
      lastPlaybackFrameMs = stillDiscretePlaying ? nowMs : null;

      renderFrameNow();
    },
  });

  const timelinePlayer = createUniTimelinePlaybackController({
    stepIntervalMs: PLAYBACK_STEP_INTERVAL_MS,
    endDwellMs: LOOP_END_DWELL_MS,
    getCursor: () => {
      const sess = getActiveSession();
      const branchId = sess.getActiveBranchId();
      const branch = branchId ? sess.getBranch(branchId) : undefined;
      if (!branch || branch.recordIds.length === 0) return null;
      const curId = sess.getActiveRecordId();
      const curIdx = curId ? branch.recordIds.indexOf(curId) : branch.recordIds.length - 1;
      return {
        index: curIdx >= 0 ? curIdx : branch.recordIds.length - 1,
        length: branch.recordIds.length,
      };
    },
    onSetIndex: (nextIdx) => {
      const sess = getActiveSession();
      const branchId = sess.getActiveBranchId();
      const branch = branchId ? sess.getBranch(branchId) : undefined;
      const targetId = branch?.recordIds[nextIdx];
      if (!targetId) return;
      sess.setActiveRecord(targetId);
      syncUrlQueryParams();
      rebuildSceneAndRefresh();
    },
    onStateChange: () => {
      scheduler.setContinuousReason('playback', timelinePlayer.isPlaying());
      refreshDock();
    },
  });

  const ballTreeStagePlayer = createUniBallTreeStagePlayer({
    stepIntervalMs: BALL_TREE_STAGE_INTERVAL_MS,
    getState: () => ({
      stageIndex: focus.stageIndex,
      maxStage: focus.refinementSteps,
    }),
    onSetStage: (nextStage) => {
      focus = { ...focus, stageIndex: nextStage };
      rebuildSceneAndRefresh({ preserveViewControlsDom: true });
    },
    onStateChange: () => {
      scheduler.setContinuousReason('ball_tree_stage', ballTreeStagePlayer.isPlaying());
      syncViewControlsInPlace?.();
    },
  });

  // --------------------------------------------------------------------------
  // SESSION & SCENE SYNCHRONIZATION
  // --------------------------------------------------------------------------

  function getActiveSession(): UniSession {
    return tour.isActive() ? tour.tourSession : freeSession;
  }

  function getActiveTaskMode(): UniSessionTaskMode {
    const sess = getActiveSession();
    const branchId = sess.getActiveBranchId();
    const branch = branchId ? sess.getBranch(branchId) : undefined;
    return branch?.taskMode ?? 'text_to_image';
  }

  function refreshRgbInset(): void {
    if (currentScene.rgbPreviews.length === 0) {
      pixelPanel.clear();
      return;
    }
    pixelPanel.renderDescriptors(currentScene.rgbPreviews, {
      scale: 8,
      showPaddingLock: viewMode === 'output_edit' ? focus.showPaddingLockOverlay : true,
      showGroundingBoxes: true,
    });
  }

  function refreshStageHud(): void {
    if (stageTitleEl.textContent !== currentScene.title) stageTitleCard.open = false;
    stageTitleEl.textContent = currentScene.title;
    const brief = currentScene.title.replace(/^View [0-9]+ · /, '').split(' (')[0]!;
    compactTitle.textContent = brief.length > 38
      ? UNI_SPATIAL_VIEW_MODES.find((v) => v.id === viewMode)?.shortLabel ?? brief
      : brief;
    stageNoteCount.textContent = `${currentScene.provenanceBadges.length} notes`;
    stageSubtitleEl.textContent = currentScene.subtitle;

    stageBadgesEl.innerHTML = '';
    for (let i = 0; i < currentScene.provenanceBadges.length; i++) {
      const b = currentScene.provenanceBadges[i]!;
      stageBadgesEl.appendChild(el('span', `uni-badge uni-badge--${b.tone}`, b.label));
    }

    const isOpd = currentScene.viewMode === 'opd_readonly';
    opdReadOnlyBanner.hidden = !isOpd;
    tourHud.classList.toggle('has-opd-banner', isOpd);
    const tourActiveNow = tour.isActive();
    stageTitleCard.classList.toggle('is-tour-active', tourActiveNow);
    rgbInsetHost.classList.toggle('is-tour-active', tourActiveNow);
  }

  function syncTopViewTabs(): void {
    stageColumn.setAttribute('aria-labelledby', `uni-view-${viewMode}`);
    const label = tour.isActive() ? `Beat ${tour.getState().beatIndex + 1}: ${currentScene.title}` : currentScene.title;
    if (status.textContent !== label) status.textContent = label;
    const idx = UNI_SPATIAL_VIEW_MODES.findIndex((v) => v.id === viewMode);
    syncRovingTabindex(viewTabButtons, idx >= 0 ? idx : 0);
    for (let i = 0; i < viewTabButtons.length; i++) {
      viewTabButtons[i]!.classList.toggle('is-active', i === idx);
    }
    tourLaunchBtn.classList.toggle('is-active', tour.isActive());
    tourLaunchBtn.textContent = tour.isActive() ? 'Exit Tour' : 'Guided Tour (28)';
  }

  function syncInspectorTabs(): void {
    inspectorBody.setAttribute('aria-labelledby', `uni-tab-${inspectorTab}`);
    const idx = INSPECTOR_TABS.findIndex((t) => t.id === inspectorTab);
    syncRovingTabindex(inspectorTabButtons, idx >= 0 ? idx : 0);
    for (let i = 0; i < inspectorTabButtons.length; i++) {
      inspectorTabButtons[i]!.classList.toggle('is-active', i === idx);
    }
  }

  const exhaustedBranchIds = new Set<string>();

  function refreshDock(): void {
    const sess = getActiveSession();
    const activeBranchId = sess.getActiveBranchId();
    const dockState = buildUniTimelineDockState(sess, {
      isPlaying: timelinePlayer.isPlaying(),
      isLooping: timelinePlayer.isLooping(),
      isStreaming: isStreamingRun,
      readOnly: viewMode === 'opd_readonly',
      tourActive: tour.isActive(),
      ...(activeBranchId && exhaustedBranchIds.has(activeBranchId)
        ? { branchFinished: true }
        : {}),
    });
    timelineDock.update(dockState);
  }

  function syncUrlQueryParams(): void {
    if (tour.isActive()) return;
    const branchId = freeSession.getActiveBranchId();
    const branch = branchId ? freeSession.getBranch(branchId) : undefined;
    const curId = freeSession.getActiveRecordId();
    const curIdx = branch && curId ? branch.recordIds.indexOf(curId) : -1;
    syncViewQueryParams(viewMode, curIdx >= 0 ? curIdx : undefined);
  }

  // The initial scene is already mounted before the first rebuild. Seed its
  // identity here, or a first click would invalidate its own selection.
  function pickScope(): string {
    return [viewMode, freeSession.getActiveRecordId(), focus.batchRow, focus.jointLayerIndex].join(':');
  }
  let lastPickScope = pickScope();
  function rebuildSceneAndRefresh(opts?: {
    readonly refitCamera?: boolean;
    readonly animateCamera?: boolean;
    readonly syncRender?: boolean;
    readonly preserveViewControlsDom?: boolean;
  }): void {
    const activeSess = getActiveSession();
    if (tour.isActive()) {
      const tourState = tour.getState();
      viewMode = tourState.currentBeat.viewMode;
      focus = tourState.focus;
      selectedPartId = tourState.currentBeat.highlightPartId ?? null;
      currentScene = tour.buildBeatScene(tourState.beatIndex);
    } else {
      const activeRecId = activeSess.getActiveRecordId();
      const activeRec = activeRecId ? activeSess.getRecord(activeRecId) : undefined;
      const activeBranchId = activeSess.getActiveBranchId();
      const activeBranch = activeBranchId ? activeSess.getBranch(activeBranchId) : undefined;
      const scope = pickScope();
      if (scope !== lastPickScope) {
        hoveredCell = selectedCell = null;
        selectedPartId = null;
        lastPickScope = scope;
      }
      const clampedRow = Math.max(
        0,
        Math.min((activeBranch?.cfgBatchSize ?? 1) - 1, focus.batchRow),
      );
      const clampedCfgRow = Math.max(
        0,
        Math.min((activeBranch?.cfgBatchSize ?? 1) - 1, focus.cfgBranchRow),
      );
      const nextFocus: UniSpatialFocusState = {
        ...focus,
        prefillMode: activeRec?.prefillMode ?? activeBranch?.prefillMode ?? focus.prefillMode,
        batchRow: clampedRow,
        cfgBranchRow: clampedCfgRow,
        hoveredPartId: selectedPartId,
        hoveredCell,
        ...(activeRecId !== null ? { recordId: activeRecId } : {}),
      };
      focus = nextFocus;
      currentScene = buildUniSpatialScene(viewMode, activeSess, focus);
    }

    sceneDirtyForGl = true;
    syncTopViewTabs();
    refreshStageHud();
    refreshRgbInset();
    refreshDock();
    renderInspectorBody({
      preserveViewControlsDom: opts?.preserveViewControlsDom === true,
    });

    if (opts?.refitCamera) {
      flyToCurrentScenePreset(opts.animateCamera === true);
    } else if (opts?.syncRender) {
      renderFrameNow();
    } else {
      scheduler.requestFrame();
    }
  }

  // --------------------------------------------------------------------------
  // VIEW, TASK, D5 PREFILL & TRAJECTORY ACTIONS
  // --------------------------------------------------------------------------

  function locked(): boolean { return tour.isActive() || viewMode === 'opd_readonly'; }

  function setViewInternal(nextView: UniSpatialViewMode, animateCamera: boolean): void {
    stopAllPlayback();
    viewMode = nextView;
    hoveredCell = null;
    selectedCell = null;
    selectedPartId = null;
    syncUrlQueryParams();
    rebuildSceneAndRefresh({
      refitCamera: true,
      animateCamera,
      syncRender: !animateCamera,
    });
  }

  function ensureFreeBranchForTask(
    taskMode: UniSessionTaskMode,
    prefillMode: UniElasticPrefillMode,
  ): void {
    const isGenTask = taskMode === 'text_to_image' || taskMode === 'image_edit';
    const existing = [...freeSession.getAllBranches()].reverse()
      .find((b) => b.taskMode === taskMode && (!isGenTask || b.prefillMode === prefillMode));
    if (existing && existing.recordIds.length > 0) {
      freeSession.setActiveRecord(existing.recordIds[existing.recordIds.length - 1]!);
      return;
    }

    const isEdit = taskMode === 'image_edit';
    const branch = freeSession.startBranch({
      taskMode,
      prefillMode,
      gainPresetId: focus.gainPresetId ?? 'mini_default',
      ...(isEdit
        ? {
            scenePresetId: 'harbor_panorama_16x8',
            guidanceMode: focus.editGuidanceMode ?? 'legacy',
            lockSourcePaddingVq: true,
            cropToSource: true,
          }
        : taskMode === 'visual_understanding' || taskMode === 'object_grounding'
          ? { scenePresetId: 'sunlit_cat_16x16' }
          : {}),
      activationSteps: 4,
      refinementSteps: 4,
    });
    const maxInitSteps =
      taskMode === 'object_grounding' ? 2 : taskMode === 'text_to_image' || isEdit ? 4 : 3;
    freeSession.runBranchToCompletion(branch.branchId, maxInitSteps);
  }

  function setTaskModeInternal(taskMode: UniSessionTaskMode, syncRender = false): void {
    if (!tour.isActive() && locked()) return;
    stopAllPlayback();
    if (tour.isActive()) {
      exitTourInternal(false);
    }
    ensureFreeBranchForTask(taskMode, preferredGenPrefillMode);
    const activeBranch = freeSession.getActiveBranchId()
      ? freeSession.getBranch(freeSession.getActiveBranchId()!)
      : undefined;
    const highestRow = Math.max(0, (activeBranch?.cfgBatchSize ?? 1) - 1);
    const nextScenePresetId: UniScenePresetId =
      activeBranch?.scenePresetId ??
      (taskMode === 'image_edit' ? 'harbor_panorama_16x8' : 'sunlit_cat_16x16');
    focus = {
      ...focus,
      executionViewId: taskMode,
      prefillMode: activeBranch?.prefillMode ?? 'hf_faithful',
      editGuidanceMode: activeBranch?.guidanceMode ?? focus.editGuidanceMode,
      batchRow: highestRow,
      cfgBranchRow: highestRow,
      scenePresetId: nextScenePresetId,
    };
    hoveredCell = null;
    selectedCell = null;
    selectedPartId = null;
    syncUrlQueryParams();
    rebuildSceneAndRefresh({ refitCamera: false, syncRender });
  }

  function selectDockTaskChoice(choice: UniDockTaskChoice): void {
    setTaskModeInternal(taskChoiceToSessionTaskMode(choice), false);
  }

  function compareGeneration(change: {prefillMode?: UniElasticPrefillMode; guidanceMode?: UniEditGuidanceMode}, syncRender = false): void {
    if (locked()) return;
    const id = freeSession.getActiveBranchId();
    const current = id && freeSession.getBranch(id);
    if (!current || !current.schedule || (change.guidanceMode && current.taskMode !== 'image_edit')) return;
    if (change.prefillMode === current.prefillMode || change.guidanceMode && change.guidanceMode === current.guidanceMode) return;
    const next = freeSession.compareGeneration(change);
    if (next.taskMode === 'text_to_image' || next.taskMode === 'image_edit') {
      preferredGenPrefillMode = next.prefillMode;
    }
    stopAllPlayback();
    focus = { ...focus, prefillMode: next.prefillMode,
      editGuidanceMode: next.guidanceMode ?? focus.editGuidanceMode };
    selectedCell = hoveredCell = null;
    syncUrlQueryParams();
    rebuildSceneAndRefresh({refitCamera: false, syncRender});
  }

  function setPrefillModeInternal(mode: UniElasticPrefillMode, syncRender = false): void {
    compareGeneration({prefillMode: mode}, syncRender);
  }

  function stepCursorBy(delta: number): void {
    if (locked()) return;
    stopAllPlayback();
    const sess = getActiveSession();
    const branchId = sess.getActiveBranchId();
    const branch = branchId ? sess.getBranch(branchId) : undefined;
    if (!branch || branch.recordIds.length === 0) return;
    const curId = sess.getActiveRecordId();
    const curIdx = curId ? branch.recordIds.indexOf(curId) : branch.recordIds.length - 1;
    const nextIdx = Math.max(0, Math.min(branch.recordIds.length - 1, curIdx + delta));
    const targetId = branch.recordIds[nextIdx];
    if (targetId && targetId !== curId) {
      sess.setActiveRecord(targetId);
      syncUrlQueryParams();
      rebuildSceneAndRefresh();
    }
  }

  function scrubToRecordIndex(indexInBranch: number): void {
    if (locked()) return;
    stopAllPlayback();
    const sess = getActiveSession();
    const branchId = sess.getActiveBranchId();
    const branch = branchId ? sess.getBranch(branchId) : undefined;
    if (!branch || branch.recordIds.length === 0) return;
    const clamped = Math.max(0, Math.min(branch.recordIds.length - 1, Math.trunc(indexInBranch)));
    const targetId = branch.recordIds[clamped];
    if (targetId) {
      sess.setActiveRecord(targetId);
      syncUrlQueryParams();
      rebuildSceneAndRefresh();
    }
  }

  function executeNextStep(): void {
    if (locked()) return;
    stopAllPlayback();
    const activeBranchId = freeSession.getActiveBranchId();
    const rec = freeSession.stepBranch();
    if (rec) {
      if (activeBranchId) exhaustedBranchIds.delete(activeBranchId);
      syncUrlQueryParams();
      rebuildSceneAndRefresh();
    } else {
      if (activeBranchId) exhaustedBranchIds.add(activeBranchId);
      refreshDock();
    }
  }

  function forkCurrentBranch(): void {
    if (locked()) return;
    stopAllPlayback();
    const activeRecId = freeSession.getActiveRecordId();
    if (!activeRecId || !freeSession.canFork(activeRecId)) return;
    const forked = freeSession.forkBranch(activeRecId, {
      prefillMode: focus.prefillMode,
    });
    freeSession.stepBranch(forked.branchId);
    syncUrlQueryParams();
    rebuildSceneAndRefresh();
  }

  function switchToBranch(branchId: string): void {
    if (locked()) return;
    stopAllPlayback();
    const branch = freeSession.getBranch(branchId);
    if (!branch) return;
    if (branch.recordIds.length === 0 && (!branch.forkRecordId || !freeSession.getRecord(branch.forkRecordId))) return;
    freeSession.activateBranch(branchId);
    const nextScenePresetId: UniScenePresetId =
      branch.scenePresetId ??
      (branch.taskMode === 'image_edit' ? 'harbor_panorama_16x8' : 'sunlit_cat_16x16');
    if (branch.taskMode === 'text_to_image' || branch.taskMode === 'image_edit') {
      preferredGenPrefillMode = branch.prefillMode;
    }
    focus = {
      ...focus,
      executionViewId: branch.taskMode,
      editGuidanceMode: branch.guidanceMode ?? focus.editGuidanceMode,
      prefillMode: branch.prefillMode,
      refinementSteps: branch.refinementSteps,
      stageIndex: Math.min(branch.refinementSteps, focus.stageIndex),
      batchRow: Math.max(0, branch.cfgBatchSize - 1),
      cfgBranchRow: Math.max(0, branch.cfgBatchSize - 1),
      scenePresetId: nextScenePresetId,
    };
    syncUrlQueryParams();
    rebuildSceneAndRefresh();
  }

  function stopStreamingRun(): void {
    if (!isStreamingRun) return;
    isStreamingRun = false;
    streamAccumMs = 0;
    scheduler.setContinuousReason('stream_run', false);
    refreshDock();
  }

  function startStreamingRun(): void {
    if (locked()) return;
    timelinePlayer.stop();
    ballTreeStagePlayer.stop();
    const branchId = freeSession.getActiveBranchId();
    if (!branchId || freeSession.isBranchFinished(branchId)) {
      stopStreamingRun();
      return;
    }
    isStreamingRun = true;
    // Run the first streamed step on the very next animation frame without freezing click handling.
    streamAccumMs = STREAM_STEP_INTERVAL_MS;
    scheduler.setContinuousReason('stream_run', true);
    refreshDock();
  }

  function toggleStreamRun(): void {
    if (locked()) return;
    if (isStreamingRun) {
      stopStreamingRun();
      return;
    }
    startStreamingRun();
  }

  function advanceStreamStep(): void {
    if (!isStreamingRun || locked()) {
      stopStreamingRun();
      return;
    }
    const activeBranchId = freeSession.getActiveBranchId();
    if (!activeBranchId || freeSession.isBranchFinished(activeBranchId)) {
      if (activeBranchId) exhaustedBranchIds.add(activeBranchId);
      stopStreamingRun();
      return;
    }
    // Strictly 1 step/round per tick — zero synchronous multi-step main-thread freeze.
    const rec = freeSession.stepBranch(activeBranchId);
    if (!rec) {
      exhaustedBranchIds.add(activeBranchId);
      stopStreamingRun();
      return;
    }
    exhaustedBranchIds.delete(activeBranchId);
    if (freeSession.isBranchFinished(activeBranchId)) {
      exhaustedBranchIds.add(activeBranchId);
      isStreamingRun = false;
      streamAccumMs = 0;
      scheduler.setContinuousReason('stream_run', false);
    }
    syncUrlQueryParams();
    rebuildSceneAndRefresh({ preserveViewControlsDom: true });
  }

  function stopAllPlayback(): void {
    timelinePlayer.stop();
    stopStreamingRun();
    ballTreeStagePlayer.stop();
  }

  function togglePlayback(): void {
    if (locked()) return;
    if (timelinePlayer.isPlaying()) {
      timelinePlayer.stop();
      return;
    }
    stopStreamingRun();
    ballTreeStagePlayer.stop();
    const sess = getActiveSession();
    const branchId = sess.getActiveBranchId();
    const branch = branchId ? sess.getBranch(branchId) : undefined;
    if (!branch) return;
    if (branch.recordIds.length <= 1) {
      if (!freeSession.isBranchFinished(branch.branchId)) {
        startStreamingRun();
      }
      return;
    }
    timelinePlayer.togglePlay();
  }

  function toggleLoop(): void {
    if (locked()) return;
    timelinePlayer.toggleLoop();
  }

  function startTextHorizonBranch(
    taskMode: 'text_understanding' | 'visual_understanding',
    maxNewTokens: number,
  ): void {
    if (locked()) return;
    stopAllPlayback();
    const branch = freeSession.startBranch({
      taskMode,
      label: `${taskMode === 'visual_understanding' ? 'VLM' : 'Text'} · ${maxNewTokens} tok`,
      prefillMode: 'hf_faithful',
      gainPresetId: focus.gainPresetId ?? 'mini_default',
      ...(taskMode === 'visual_understanding'
        ? { scenePresetId: focus.scenePresetId ?? 'sunlit_cat_16x16' }
        : {}),
      blockLength: 4,
      stepsPerBlock: 4,
      maxNewTokens,
    });
    exhaustedBranchIds.delete(branch.branchId);
    focus = {
      ...focus,
      executionViewId: taskMode,
      prefillMode: 'hf_faithful',
      batchRow: 0,
      cfgBranchRow: 0,
    };
    syncUrlQueryParams();
    rebuildSceneAndRefresh({ preserveViewControlsDom: true });
    startStreamingRun();
  }

  function startImageScheduleBranch(
    taskMode: 'text_to_image' | 'image_edit',
    activationSteps: 4 | 8 | 16,
    refinementSteps: UniRefinementStepPreset,
  ): void {
    if (locked()) return;
    stopAllPlayback();
    const isEdit = taskMode === 'image_edit';
    const totalRounds = activationSteps + refinementSteps - 1;
    const branch = freeSession.startBranch({
      taskMode,
      label: `${isEdit ? 'Edit' : 'T2I'} · A${activationSteps}/N${refinementSteps} (${totalRounds}r)`,
      prefillMode: preferredGenPrefillMode,
      gainPresetId: focus.gainPresetId ?? 'mini_default',
      ...(isEdit
        ? {
            scenePresetId: focus.scenePresetId ?? 'harbor_panorama_16x8',
            guidanceMode: focus.editGuidanceMode ?? 'legacy',
            lockSourcePaddingVq: true,
            cropToSource: true,
          }
        : {}),
      activationSteps,
      refinementSteps,
    });
    exhaustedBranchIds.delete(branch.branchId);
    const highestRow = Math.max(0, branch.cfgBatchSize - 1);
    focus = {
      ...focus,
      executionViewId: taskMode,
      prefillMode: branch.prefillMode,
      refinementSteps,
      stageIndex: Math.min(refinementSteps, focus.stageIndex),
      batchRow: highestRow,
      cfgBranchRow: highestRow,
    };
    syncUrlQueryParams();
    rebuildSceneAndRefresh({ preserveViewControlsDom: true });
    startStreamingRun();
  }

  // --------------------------------------------------------------------------
  // 28-BEAT GUIDED TOUR HUD INTEGRATION (ISOLATED PRIVATE SESSION)
  // --------------------------------------------------------------------------

  function updateTourHudDom(state: UniTourState): void {
    tourHud.hidden = !state.active;
    if (!state.active) return;

    const beat = state.currentBeat;
    tourBeatCounter.textContent = `Act ${beat.actNumber} · Beat ${beat.index + 1} / ${state.beatCount}`;
    tourTitleEl.textContent = beat.title;
    tourTakeawayEl.textContent = beat.takeaway;
    tourNarrativeEl.textContent = beat.narrative;

    if (beat.equation) {
      tourEquationEl.hidden = false;
      tourEquationEl.textContent = beat.equation;
    } else {
      tourEquationEl.hidden = true;
      tourEquationEl.textContent = '';
    }

    for (let i = 0; i < tourActButtons.length; i++) {
      tourActButtons[i]!.classList.toggle('is-active', i === state.actIndex);
    }

    tourRefsEl.innerHTML = '';
    for (let i = 0; i < beat.ledgerRefs.length; i++) {
      const refId = beat.ledgerRefs[i]!;
      const chip = el('button', 'uni-tour-ref-chip', refId);
      chip.type = 'button';
      chip.title = `Inspect ${refId} in Ledger`;
      chip.addEventListener('click', () => {
        if (inspectorCollapsed) toggleInspectorCollapsed();
        inspectorTab = 'ledger';
        ledgerFilter = 'all';
        ledgerQuery = refId;
        syncInspectorTabs();
        renderInspectorBody();
        inspectorBody.scrollTop = 0;
      });
      tourRefsEl.appendChild(chip);
    }

    tourPrevBtn.disabled = state.beatIndex <= 0;
    tourNextBtn.textContent =
      state.beatIndex >= state.beatCount - 1 ? 'Finish Tour' : 'Next →';
  }

  function startTourInternal(beatIndex = 0, syncRender = false): void {
    if (tour.isActive()) {
      goToTourBeatInternal(beatIndex, syncRender);
      return;
    }
    stopAllPlayback();
    if (narrowScreen.matches && !inspectorCollapsed) {
      applyInspectorCollapsedDom(true);
    }
    const restore: UniFreeExploreRestoreState = {
      viewMode,
      focus: { ...focus },
      activeBranchId: freeSession.getActiveBranchId(),
      activeRecordId: freeSession.getActiveRecordId(),
    };
    const state = tour.start(restore, beatIndex);
    hoveredCell = null;
    selectedCell = null;
    updateTourHudDom(state);
    rebuildSceneAndRefresh({
      refitCamera: true,
      animateCamera: !syncRender,
      syncRender,
    });
  }

  function goToTourBeatInternal(beatIndex: number, syncRender = false): void {
    if (!tour.isActive()) {
      startTourInternal(beatIndex, syncRender);
      return;
    }
    const state = tour.goToBeat(beatIndex);
    hoveredCell = null;
    selectedCell = null;
    updateTourHudDom(state);
    rebuildSceneAndRefresh({
      refitCamera: true,
      animateCamera: !syncRender,
      syncRender,
    });
  }

  function exitTourInternal(restoreFreeExplore: boolean, syncRender = false): void {
    if (!tour.isActive()) return;
    const focusWasInTour =
      typeof document !== 'undefined' &&
      document.activeElement !== null &&
      tourHud.contains(document.activeElement);
    const restored = tour.exit();
    tourHud.hidden = true;
    tourHud.classList.remove('has-opd-banner');
    stageTitleCard.classList.remove('is-tour-active');
    rgbInsetHost.classList.remove('is-tour-active');
    if (focusWasInTour && typeof tourLaunchBtn.focus === 'function') {
      tourLaunchBtn.focus();
    }
    hoveredCell = null;
    selectedCell = null;
    selectedPartId = null;

    lastCameraFrameMs = null;
    camera.snap(camera.pose);
    if (restored) {
      // Free session is isolated. Reselecting the parent's record here would
      // silently steal a detached continuation from its child.
      viewMode = restored.viewMode;
      focus = { ...restored.focus };
    }
    if (restoreFreeExplore && restored) {
      rebuildSceneAndRefresh({
        refitCamera: true,
        animateCamera: !syncRender,
        syncRender,
      });
    } else {
      syncTopViewTabs();
      refreshDock();
    }
  }

  // --------------------------------------------------------------------------
  // COLLAPSIBLE 3-TAB INSPECTOR DRAWER RENDERING
  // --------------------------------------------------------------------------

  function toggleInspectorCollapsed(): void {
    applyInspectorCollapsedDom(!inspectorCollapsed);
    scheduler.requestFrame();
  }

  function applyInspectorCollapsedDom(collapsed: boolean): void {
    const focusWasInside =
      collapsed &&
      typeof document !== 'undefined' &&
      document.activeElement !== null &&
      inspectorDrawer.contains(document.activeElement);
    inspectorCollapsed = collapsed;
    inspectorDrawer.inert = inspectorCollapsed;
    if (inspectorCollapsed) {
      inspectorDrawer.setAttribute('aria-hidden', 'true');
    } else {
      inspectorDrawer.removeAttribute('aria-hidden');
    }
    inspectorDrawer.classList.toggle('is-collapsed', inspectorCollapsed);
    inspectorToggleBtn.textContent = inspectorCollapsed ? 'Show Inspector' : 'Hide Inspector';
    inspectorToggleBtn.setAttribute('aria-expanded', inspectorCollapsed ? 'false' : 'true');
    if (focusWasInside && typeof inspectorToggleBtn.focus === 'function') {
      inspectorToggleBtn.focus();
    }
  }

  function renderViewControlsSection(container: HTMLElement, cfgSize: number): () => void {
    const session = getActiveSession();
    const task = session.getBranch(session.getActiveBranchId() ?? '')?.taskMode;
    const tourLocked = tour.isActive();
    const sec = el('section', 'uni-inspector-section');
    sec.appendChild(
      el('h3', 'uni-section-heading', `View Controls · ${currentScene.viewMode.replace('_', ' ')}`),
    );

    if (tourLocked) {
      const lockNote = el(
        'p',
        'uni-tour-lock-note',
        'Guided Tour Active — Exit Tour to customize',
      );
      lockNote.dataset.testid = 'uni-tour-lock-note';
      sec.appendChild(lockNote);
    }

    const syncFns: (() => void)[] = [];
    const syncSliderValue = (slider: HTMLInputElement, nextVal: string): void => {
      if (typeof document !== 'undefined' && document.activeElement === slider) return;
      if (slider.value !== nextVal) slider.value = nextVal;
    };

    if (viewMode === 'macro' || viewMode === 'joint_attn') {
      // Live D5 Prefill Mode Toggle
      const d5Row = el('div', 'uni-control-row');
      d5Row.appendChild(el('div', 'uni-control-label', 'D5 Elastic Prefill Mode'));
      const d5Chips = el('div', 'uni-chip-group');

      const hfBtn = el('button', 'uni-chip-btn uni-chip-btn--amber', 'HF-Faithful (34L U)');
      hfBtn.type = 'button';
      hfBtn.dataset.testid = 'uni-inspector-d5-hf';
      hfBtn.disabled = tourLocked;
      hfBtn.addEventListener('click', () => {
        if (tour.isActive()) return;
        setPrefillModeInternal('hf_faithful');
      });

      const uOnlyTask = task !== undefined && task !== 'text_to_image' && task !== 'image_edit';
      const prunedBtn = el('button', 'uni-chip-btn uni-chip-btn--teal', 'Elastic-Pruned (18L U)');
      prunedBtn.type = 'button';
      prunedBtn.dataset.testid = 'uni-inspector-d5-pruned';
      prunedBtn.disabled = tourLocked || uOnlyTask;
      prunedBtn.title = uOnlyTask
        ? 'U-only tasks execute all 34 understanding layers (HF-Faithful); Elastic-Pruned applies only to T2I and Edit'
        : 'Elastic-Pruned 18L U prefill';
      prunedBtn.addEventListener('click', () => {
        if (tour.isActive() || uOnlyTask) return;
        setPrefillModeInternal('elastic_pruned');
      });

      syncFns.push(() => {
        hfBtn.classList.toggle('is-active', focus.prefillMode === 'hf_faithful');
        prunedBtn.classList.toggle('is-active', focus.prefillMode === 'elastic_pruned');
      });

      d5Chips.append(hfBtn, prunedBtn);
      d5Row.appendChild(d5Chips);
      if (uOnlyTask) {
        const uOnlyNote = el(
          'p',
          'uni-note-text',
          'U-only task executes all 34 layers (HF-Faithful); Elastic-Pruned applies to T2I and Edit.',
        );
        uOnlyNote.dataset.testid = 'uni-inspector-d5-uonly-note';
        d5Row.appendChild(uOnlyNote);
      }
      sec.appendChild(d5Row);

      // Layer Presets (L0, L17, L18, L33) + 0..33 Slider (stable DOM node preserved mid-drag)
      const getActiveLayer = (): number =>
        viewMode === 'macro' ? (focus.selectedLayerIndex ?? 17) : focus.jointLayerIndex;
      const layerRow = el('div', 'uni-control-row');
      const layerLbl = el('div', 'uni-control-label');
      const layerValEl = el('span', 'uni-control-value');
      layerLbl.append(el('span', undefined, 'Layer Index (0..33)'), layerValEl);

      const presetChips = el('div', 'uni-chip-group');
      const presetBtns: { readonly preset: number; readonly btn: HTMLButtonElement }[] = [];
      for (const preset of LAYER_PRESETS) {
        const b = el('button', 'uni-chip-btn', `L${preset}`);
        b.type = 'button';
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          focus =
            viewMode === 'macro'
              ? { ...focus, selectedLayerIndex: preset }
              : { ...focus, jointLayerIndex: preset };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        });
        presetBtns.push({ preset, btn: b });
        presetChips.appendChild(b);
      }

      const slider = el('input', 'uni-range-input');
      slider.type = 'range';
      slider.min = '0';
      slider.max = '33';
      slider.disabled = tourLocked;
      slider.dataset.testid = 'uni-layer-slider';
      slider.setAttribute('aria-label', 'Select transformer layer index');
      const syncLayerControl = (): void => {
        const activeLayer = getActiveLayer();
        layerValEl.textContent = `L${activeLayer} · ${activeLayer < 18 ? 'Joint' : 'Split U⊥G'}`;
        for (const item of presetBtns) {
          item.btn.classList.toggle('is-active', activeLayer === item.preset);
        }
        syncSliderValue(slider, String(activeLayer));
      };
      slider.addEventListener('input', () => {
        if (tour.isActive()) return;
        const val = Number.parseInt(slider.value, 10);
        if (!Number.isFinite(val)) return;
        focus =
          viewMode === 'macro'
            ? { ...focus, selectedLayerIndex: val }
            : { ...focus, jointLayerIndex: val };
        syncLayerControl();
        rebuildSceneAndRefresh({ preserveViewControlsDom: true });
      });
      syncFns.push(syncLayerControl);
      layerRow.append(layerLbl, presetChips, slider);
      sec.appendChild(layerRow);
    }

    if (viewMode === 'macro') {
      const execRow = el('div', 'uni-control-row');
      execRow.appendChild(el('div', 'uni-control-label', 'Execution View (Tower Dimming)'));
      const chips = el('div', 'uni-chip-group');
      const execBtns: { readonly id: UniExecutionViewId; readonly btn: HTMLButtonElement }[] = [];
      for (const choice of EXECUTION_VIEW_CHOICES) {
        const b = el('button', 'uni-chip-btn', choice.label);
        b.type = 'button';
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          focus = { ...focus, executionViewId: choice.id };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        });
        execBtns.push({ id: choice.id, btn: b });
        chips.appendChild(b);
      }
      syncFns.push(() => {
        const curExec = focus.executionViewId ?? currentScene.executionViewId;
        for (const item of execBtns) {
          item.btn.classList.toggle('is-active', curExec === item.id);
        }
      });
      execRow.appendChild(chips);
      sec.appendChild(execRow);
    }

    if (viewMode === 'visual_input') {
      const presetRow = el('div', 'uni-control-row');
      presetRow.appendChild(el('div', 'uni-control-label', 'Procedural RGB Scene Preset'));
      const chips = el('div', 'uni-chip-group');
      const presetBtns: { readonly id: UniScenePresetId; readonly btn: HTMLButtonElement }[] = [];
      for (const p of SCENE_PRESET_CHOICES) {
        const b = el('button', 'uni-chip-btn', p.label);
        b.type = 'button';
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          focus = { ...focus, scenePresetId: p.id };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        });
        presetBtns.push({ id: p.id, btn: b });
        chips.appendChild(b);
      }
      syncFns.push(() => {
        const curPreset = focus.scenePresetId ?? 'sunlit_cat_16x16';
        for (const item of presetBtns) {
          item.btn.classList.toggle('is-active', curPreset === item.id);
        }
      });
      presetRow.appendChild(chips);
      sec.appendChild(presetRow);

      const gainRow = el('div', 'uni-control-row');
      gainRow.appendChild(el('div', 'uni-control-label', 'D3 Multimodal Gain Preset'));
      const gChips = el('div', 'uni-chip-group');
      const gainBtns: { readonly id: UniGainPresetId; readonly btn: HTMLButtonElement }[] = [];
      for (const g of [
        { id: 'mini_default' as const, label: 'Mini Default (0.25)' },
        { id: 'prod_exact' as const, label: 'Prod-Exact (0.01)' },
      ]) {
        const b = el('button', 'uni-chip-btn uni-chip-btn--teal', g.label);
        b.type = 'button';
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          focus = { ...focus, gainPresetId: g.id };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        });
        gainBtns.push({ id: g.id, btn: b });
        gChips.appendChild(b);
      }
      syncFns.push(() => {
        const curGain: UniGainPresetId = focus.gainPresetId ?? 'mini_default';
        for (const item of gainBtns) {
          item.btn.classList.toggle('is-active', curGain === item.id);
        }
      });
      gainRow.appendChild(gChips);
      sec.appendChild(gainRow);

      const discDisabled = tourLocked || task === 'image_edit';
      const discLabel = el(
        'label',
        `uni-checkbox-label${discDisabled ? ' is-disabled' : ''}`,
      );
      discLabel.title = task === 'image_edit'
        ? 'Image Editing requires the Emu3 IBQ + Packed Codec (G) stream for source VQ tokens'
        : 'Toggle Emu3 IBQ + Packed Codec (G) stream';
      const discCb = el('input');
      discCb.type = 'checkbox';
      discCb.dataset.testid = 'uni-visual-discrete-toggle';
      discCb.disabled = discDisabled;
      discCb.addEventListener('change', () => {
        if (tour.isActive()) return;
        focus = { ...focus, includeDiscreteStream: discCb.checked };
        rebuildSceneAndRefresh({ preserveViewControlsDom: true });
      });
      syncFns.push(() => {
        discCb.checked = task === 'image_edit' || focus.includeDiscreteStream === true;
      });
      discLabel.append(discCb, document.createTextNode(task === 'image_edit' ? 'G stream required for Edit' : 'Show Emu3 IBQ + Packed Codec Stream (G)'));
      sec.appendChild(discLabel);
    }

    if (viewMode === 'joint_attn') {
      const activeSessForCfg = getActiveSession();
      const activeBranchForCfg = activeSessForCfg.getActiveBranchId()
        ? activeSessForCfg.getBranch(activeSessForCfg.getActiveBranchId()!)
        : undefined;
      const cfgRow = el('div', 'uni-control-row');
      cfgRow.appendChild(el('div', 'uni-control-label', `CFG Batch Row (B_cfg = ${cfgSize})`));
      const cfgChips = el('div', 'uni-chip-group');
      const cfgBtns: { readonly row: number; readonly btn: HTMLButtonElement }[] = [];
      for (let r = 0; r < cfgSize; r++) {
        const label =
          cfgSize === 3
            ? r === 0
              ? 'Row 0 (Uncond)'
              : r === 1
                ? (activeBranchForCfg?.guidanceMode === 'ip2p' ? 'Row 1 (Image-Only)' : 'Row 1 (VQ-Drop)')
                : 'Row 2 (Full)'
            : cfgSize === 2
              ? r === 0
                ? 'Row 0 (Uncond)'
                : 'Row 1 (Cond)'
              : 'Row 0';
        const b = el('button', 'uni-chip-btn', label);
        b.type = 'button';
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          focus = { ...focus, batchRow: r };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        });
        cfgBtns.push({ row: r, btn: b });
        cfgChips.appendChild(b);
      }
      syncFns.push(() => {
        for (const item of cfgBtns) {
          item.btn.classList.toggle('is-active', focus.batchRow === item.row);
        }
      });
      cfgRow.appendChild(cfgChips);
      sec.appendChild(cfgRow);

      const qRow = el('div', 'uni-control-row');
      const qLbl = el('div', 'uni-control-label');
      const qValEl = el('span', 'uni-control-value');
      qLbl.append(el('span', undefined, 'Focused Q Head (4:1 GQA)'), qValEl);
      const qChips = el('div', 'uni-chip-group');
      const qBtns: { readonly head: number; readonly btn: HTMLButtonElement }[] = [];
      for (let h = 0; h < 8; h++) {
        const b = el('button', 'uni-chip-btn uni-chip-btn--teal', `Q${h}`);
        b.type = 'button';
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          focus = { ...focus, selectedQHead: h };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        });
        qBtns.push({ head: h, btn: b });
        qChips.appendChild(b);
      }
      syncFns.push(() => {
        qValEl.textContent = `Q${focus.selectedQHead} → KV${Math.floor(focus.selectedQHead / 4)}`;
        for (const item of qBtns) {
          item.btn.classList.toggle('is-active', focus.selectedQHead === item.head);
        }
      });
      qRow.append(qLbl, qChips);
      sec.appendChild(qRow);
    }

    if (viewMode === 'ball_tree') {
      const codeRow = el('div', 'uni-control-row');
      const codeLbl = el('div', 'uni-control-label');
      const codeValEl = el('span', 'uni-control-value');
      codeLbl.append(el('span', undefined, 'Selected VQ Code (0..255)'), codeValEl);
      const codeSlider = el('input', 'uni-range-input');
      codeSlider.type = 'range';
      codeSlider.min = '0';
      codeSlider.max = '255';
      codeSlider.disabled = tourLocked;
      codeSlider.dataset.testid = 'uni-code-slider';
      codeSlider.setAttribute('aria-label', 'Selected VQ codebook ID');
      const syncCodeControl = (): void => {
        codeValEl.textContent = `#${focus.selectedCodeId}`;
        syncSliderValue(codeSlider, String(focus.selectedCodeId));
      };
      codeSlider.addEventListener('input', () => {
        if (tour.isActive()) return;
        const val = Number.parseInt(codeSlider.value, 10);
        ballTreeStagePlayer.stop();
        if (Number.isFinite(val)) {
          focus = { ...focus, selectedCodeId: val };
          syncCodeControl();
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        }
      });
      syncFns.push(syncCodeControl);
      codeRow.append(codeLbl, codeSlider);
      sec.appendChild(codeRow);

      const nRow = el('div', 'uni-control-row');
      nRow.appendChild(el('div', 'uni-control-label', 'Refinement Steps N (N=1 ≡ Binary MDM)'));
      const nChips = el('div', 'uni-chip-group');
      const nBtns: { readonly n: UniRefinementStepPreset; readonly btn: HTMLButtonElement }[] = [];
      for (const n of REFINEMENT_STEP_PRESETS) {
        const b = el('button', 'uni-chip-btn uni-chip-btn--teal', `N = ${n}`);
        b.type = 'button';
        b.dataset.testid = `uni-ball-tree-n-${n}`;
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          ballTreeStagePlayer.stop();
          const clampedStage = Math.min(n, focus.stageIndex);
          focus = { ...focus, refinementSteps: n, stageIndex: clampedStage };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        });
        nBtns.push({ n, btn: b });
        nChips.appendChild(b);
      }
      nRow.appendChild(nChips);
      sec.appendChild(nRow);

      const stageRow = el('div', 'uni-control-row');
      const stageLbl = el('div', 'uni-control-label');
      const stageValEl = el('span', 'uni-control-value');
      stageLbl.append(el('span', undefined, 'Active Stage (-1..N)'), stageValEl);
      const stageControlsWrap = el('div', 'uni-stage-slider-row');
      const stagePlayBtn = el('button', 'uni-chip-btn uni-chip-btn--teal uni-stage-play-btn', '▶ Play');
      stagePlayBtn.type = 'button';
      stagePlayBtn.dataset.testid = 'uni-ball-tree-stage-play';
      stagePlayBtn.setAttribute('aria-label', 'Play or pause Ball-Tree stage progression');
      stagePlayBtn.disabled = tourLocked;
      stagePlayBtn.addEventListener('click', () => {
        if (tour.isActive()) return;
        timelinePlayer.stop();
        stopStreamingRun();
        ballTreeStagePlayer.toggle();
      });
      const stageSlider = el('input', 'uni-range-input');
      stageSlider.type = 'range';
      stageSlider.min = '-1';
      stageSlider.max = String(focus.refinementSteps);
      stageSlider.disabled = tourLocked;
      stageSlider.dataset.testid = 'uni-stage-slider';
      stageSlider.setAttribute('aria-label', 'Ball-tree stage index');
      const syncStageControl = (): void => {
        for (const item of nBtns) {
          item.btn.classList.toggle('is-active', focus.refinementSteps === item.n);
        }
        stageSlider.max = String(focus.refinementSteps);
        stageValEl.textContent = `stage = ${focus.stageIndex}`;
        syncSliderValue(stageSlider, String(focus.stageIndex));
        const playingStage = ballTreeStagePlayer.isPlaying();
        stagePlayBtn.textContent = playingStage ? '⏸ Pause' : '▶ Play';
        stagePlayBtn.classList.toggle('is-active', playingStage);
        stagePlayBtn.setAttribute('aria-pressed', playingStage ? 'true' : 'false');
      };
      stageSlider.addEventListener('input', () => {
        if (tour.isActive()) return;
        const val = Number.parseInt(stageSlider.value, 10);
        ballTreeStagePlayer.stop();
        if (Number.isFinite(val)) {
          focus = { ...focus, stageIndex: val };
          syncStageControl();
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        }
      });
      syncFns.push(syncStageControl);
      stageControlsWrap.append(stagePlayBtn, stageSlider);
      stageRow.append(stageLbl, stageControlsWrap);
      sec.appendChild(stageRow);

      const u26Label = el(
        'label',
        `uni-checkbox-label${tourLocked ? ' is-disabled' : ''}`,
      );
      const u26Cb = el('input');
      u26Cb.type = 'checkbox';
      u26Cb.disabled = tourLocked;
      u26Cb.addEventListener('change', () => {
        if (tour.isActive()) return;
        focus = { ...focus, showProductionD17Comparison: u26Cb.checked };
        rebuildSceneAndRefresh({ preserveViewControlsDom: true });
      });
      syncFns.push(() => {
        u26Cb.checked = focus.showProductionD17Comparison;
      });
      u26Label.append(
        u26Cb,
        document.createTextNode('Highlight U26 Production D=17 Floor-Rounding Mismatch'),
      );
      sec.appendChild(u26Label);
    }

    if (viewMode === 'refinement') {
      const stratLabel = el(
        'label',
        `uni-checkbox-label${tourLocked ? ' is-disabled' : ''}`,
      );
      const stratCb = el('input');
      stratCb.type = 'checkbox';
      stratCb.disabled = tourLocked;
      stratCb.addEventListener('change', () => {
        if (tour.isActive()) return;
        focus = { ...focus, showStratifiedOrder: stratCb.checked };
        rebuildSceneAndRefresh({ preserveViewControlsDom: true });
      });
      syncFns.push(() => {
        stratCb.checked = focus.showStratifiedOrder;
      });
      stratLabel.append(
        stratCb,
        document.createTextNode('Show stratified_random(4, 42) Quadtree Order'),
      );
      sec.appendChild(stratLabel);

      const cellRow = el('div', 'uni-control-row');
      const cellLbl = el('div', 'uni-control-label');
      const cellValEl = el('span', 'uni-control-value');
      cellLbl.append(el('span', undefined, 'Marked 4×6 Grid Cell (0..23)'), cellValEl);
      const cellSlider = el('input', 'uni-range-input');
      cellSlider.type = 'range';
      cellSlider.min = '0';
      cellSlider.max = '23';
      cellSlider.disabled = tourLocked;
      cellSlider.dataset.testid = 'uni-grid-cell-slider';
      cellSlider.setAttribute('aria-label', 'Select marked 4x6 grid cell');
      const syncCellControl = (): void => {
        const curCell = focus.selectedGridCell ?? 0;
        cellValEl.textContent = `#${curCell}`;
        syncSliderValue(cellSlider, String(curCell));
      };
      cellSlider.addEventListener('input', () => {
        if (tour.isActive()) return;
        const val = Number.parseInt(cellSlider.value, 10);
        if (Number.isFinite(val)) {
          focus = { ...focus, selectedGridCell: val };
          syncCellControl();
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        }
      });
      syncFns.push(syncCellControl);
      cellRow.append(cellLbl, cellSlider);
      sec.appendChild(cellRow);
    }

    if (viewMode === 'output_edit' && task === 'image_edit') {
      const modeRow = el('div', 'uni-control-row');
      modeRow.appendChild(el('div', 'uni-control-label', 'Dual-CFG Edit Guidance Mode (U16)'));
      const mChips = el('div', 'uni-chip-group');
      const modeBtns: { readonly mode: UniEditGuidanceMode; readonly btn: HTMLButtonElement }[] = [];
      for (const m of ['legacy', 'independent', 'ip2p'] as const) {
        const b = el('button', 'uni-chip-btn uni-chip-btn--teal', m);
        b.type = 'button';
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          compareGeneration({guidanceMode: m});
        });
        modeBtns.push({ mode: m, btn: b });
        mChips.appendChild(b);
      }
      syncFns.push(() => {
        const curMode: UniEditGuidanceMode = focus.editGuidanceMode ?? 'legacy';
        for (const item of modeBtns) {
          item.btn.classList.toggle('is-active', curMode === item.mode);
        }
      });
      modeRow.appendChild(mChips);
      sec.appendChild(modeRow);

      const cropLabel = el(
        'label',
        `uni-checkbox-label${tourLocked ? ' is-disabled' : ''}`,
      );
      const cropCb = el('input');
      cropCb.type = 'checkbox';
      cropCb.disabled = tourLocked;
      cropCb.addEventListener('change', () => {
        if (tour.isActive()) return;
        focus = { ...focus, cropToSource: cropCb.checked };
        rebuildSceneAndRefresh({ preserveViewControlsDom: true });
      });
      syncFns.push(() => {
        cropCb.checked = focus.cropToSource;
      });
      cropLabel.append(cropCb, document.createTextNode('Crop Decoded 16×16 Back to Native Source'));
      sec.appendChild(cropLabel);

      const lockLabel = el(
        'label',
        `uni-checkbox-label${tourLocked ? ' is-disabled' : ''}`,
      );
      const lockCb = el('input');
      lockCb.type = 'checkbox';
      lockCb.disabled = tourLocked;
      lockCb.addEventListener('change', () => {
        if (tour.isActive()) return;
        focus = { ...focus, showPaddingLockOverlay: lockCb.checked };
        rebuildSceneAndRefresh({ preserveViewControlsDom: true });
      });
      syncFns.push(() => {
        lockCb.checked = focus.showPaddingLockOverlay;
      });
      lockLabel.append(
        lockCb,
        document.createTextNode('Show U18 lock_source_padding_vq Hatch Overlay'),
      );
      sec.appendChild(lockLabel);
    }

    if (viewMode === 'opd_readonly') {
      sec.classList.add('uni-inspector-section--readonly');
      const bayRow = el('div', 'uni-control-row');
      bayRow.appendChild(el('div', 'uni-control-label', 'OPD Read-Only Bay Focus'));
      const bChips = el('div', 'uni-chip-group');
      const bayBtns: { readonly id: UniOpdBayFocus; readonly btn: HTMLButtonElement }[] = [];
      for (const bay of [
        { id: 'both' as UniOpdBayFocus, label: 'Both Bays' },
        { id: 'understanding' as UniOpdBayFocus, label: 'Understanding (U)' },
        { id: 'editing' as UniOpdBayFocus, label: 'Flow Editing (G)' },
      ]) {
        const b = el('button', 'uni-chip-btn', bay.label);
        b.type = 'button';
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          focus = { ...focus, opdSelectedBay: bay.id };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        });
        bayBtns.push({ id: bay.id, btn: b });
        bChips.appendChild(b);
      }
      syncFns.push(() => {
        for (const item of bayBtns) {
          item.btn.classList.toggle('is-active', focus.opdSelectedBay === item.id);
        }
      });
      bayRow.appendChild(bChips);
      sec.appendChild(bayRow);

      const rRow = el('div', 'uni-control-row');
      const rLbl = el('div', 'uni-control-label');
      const rValEl = el('span', 'uni-control-value');
      rLbl.append(el('span', undefined, 'Flow Noising Ratio r'), rValEl);
      const rSlider = el('input', 'uni-range-input');
      rSlider.type = 'range';
      rSlider.min = '0.5';
      rSlider.max = '0.95';
      rSlider.step = '0.05';
      rSlider.disabled = tourLocked;
      rSlider.dataset.testid = 'uni-opd-r-slider';
      rSlider.setAttribute('aria-label', 'Continuous-flow OPD noising ratio r');
      const syncRControl = (): void => {
        rValEl.textContent = focus.opdR.toFixed(2);
        syncSliderValue(rSlider, String(focus.opdR));
      };
      rSlider.addEventListener('input', () => {
        if (tour.isActive()) return;
        const val = Number.parseFloat(rSlider.value);
        if (Number.isFinite(val)) {
          focus = { ...focus, opdR: val };
          syncRControl();
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        }
      });
      syncFns.push(syncRControl);
      rRow.append(rLbl, rSlider);
      sec.appendChild(rRow);

      const stepsRow = el('div', 'uni-control-row');
      const stepsLbl = el('div', 'uni-control-label');
      const stepsValEl = el('span', 'uni-control-value');
      stepsLbl.append(el('span', undefined, 'ODE Schedule Steps (8..40)'), stepsValEl);
      const stepsSlider = el('input', 'uni-range-input');
      stepsSlider.type = 'range';
      stepsSlider.min = '8';
      stepsSlider.max = '40';
      stepsSlider.step = '4';
      stepsSlider.disabled = tourLocked;
      stepsSlider.dataset.testid = 'uni-opd-steps-slider';
      stepsSlider.setAttribute('aria-label', 'Continuous-flow OPD ODE schedule steps');
      const syncStepsControl = (): void => {
        stepsValEl.textContent = `${focus.opdSteps} steps`;
        syncSliderValue(stepsSlider, String(focus.opdSteps));
      };
      stepsSlider.addEventListener('input', () => {
        if (tour.isActive()) return;
        const val = Number.parseInt(stepsSlider.value, 10);
        if (Number.isFinite(val)) {
          focus = { ...focus, opdSteps: val };
          syncStepsControl();
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        }
      });
      syncFns.push(syncStepsControl);
      stepsRow.append(stepsLbl, stepsSlider);
      sec.appendChild(stepsRow);
    }

    // Axis A: Text/VLM 30–40 token horizon presets (streaming 1 step/tick, kvCapacity = 64)
    if (
      (task === 'text_understanding' || task === 'visual_understanding') &&
      viewMode !== 'ball_tree' &&
      viewMode !== 'opd_readonly'
    ) {
      const hRow = el('div', 'uni-control-row');
      const hLbl = el('div', 'uni-control-label');
      const hValEl = el('span', 'uni-control-value');
      hLbl.append(el('span', undefined, 'Text DLM Horizon (stream 1/tick)'), hValEl);
      const hChips = el('div', 'uni-chip-group');
      const hBtns: { readonly tokens: number; readonly btn: HTMLButtonElement }[] = [];
      for (const tokens of TEXT_HORIZON_PRESETS) {
        const b = el('button', 'uni-chip-btn', `${tokens} tok`);
        b.type = 'button';
        b.dataset.testid = `uni-text-horizon-${tokens}`;
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          startTextHorizonBranch(task, tokens);
        });
        hBtns.push({ tokens, btn: b });
        hChips.appendChild(b);
      }
      syncFns.push(() => {
        const activeSess = getActiveSession();
        const curBranch = activeSess.getActiveBranchId()
          ? activeSess.getBranch(activeSess.getActiveBranchId()!)
          : undefined;
        const activeHorizon = curBranch?.maxNewTokens ?? 8;
        const kvUsed = curBranch?.prefixCache.seqLen ?? 0;
        hValEl.textContent = `${activeHorizon} tok · KV ${kvUsed}/64`;
        for (const item of hBtns) {
          item.btn.classList.toggle('is-active', activeHorizon === item.tokens);
        }
      });
      hRow.append(hLbl, hChips);
      sec.appendChild(hRow);
    }

    // Axis A: T2I / Image Edit progressive diffusion schedule presets (up to 16 + 24 - 1 = 39 rounds, 1 round/tick)
    if (
      (task === 'text_to_image' || task === 'image_edit') &&
      (viewMode === 'macro' ||
        viewMode === 'joint_attn' ||
        viewMode === 'refinement' ||
        viewMode === 'output_edit')
    ) {
      const schedRow = el('div', 'uni-control-row');
      const schedLbl = el('div', 'uni-control-label');
      const schedValEl = el('span', 'uni-control-value');
      schedLbl.append(el('span', undefined, 'Diffusion Schedule (stream 1/tick)'), schedValEl);

      const actChips = el('div', 'uni-chip-group');
      const actBtns: { readonly a: 4 | 8 | 16; readonly btn: HTMLButtonElement }[] = [];
      for (const a of ACTIVATION_STEP_PRESETS) {
        const b = el('button', 'uni-chip-btn', `A=${a}`);
        b.type = 'button';
        b.dataset.testid = `uni-sched-act-${a}`;
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          const activeSess = getActiveSession();
          const curBranch = activeSess.getActiveBranchId()
            ? activeSess.getBranch(activeSess.getActiveBranchId()!)
            : undefined;
          const curN = curBranch?.refinementSteps ?? 4;
          startImageScheduleBranch(task, a, curN);
        });
        actBtns.push({ a, btn: b });
        actChips.appendChild(b);
      }

      const refChips = el('div', 'uni-chip-group');
      const refBtns: { readonly n: UniRefinementStepPreset; readonly btn: HTMLButtonElement }[] = [];
      for (const n of REFINEMENT_STEP_PRESETS) {
        const b = el('button', 'uni-chip-btn uni-chip-btn--teal', `N=${n}`);
        b.type = 'button';
        b.dataset.testid = `uni-sched-ref-${n}`;
        b.disabled = tourLocked;
        b.addEventListener('click', () => {
          if (tour.isActive()) return;
          const activeSess = getActiveSession();
          const curBranch = activeSess.getActiveBranchId()
            ? activeSess.getBranch(activeSess.getActiveBranchId()!)
            : undefined;
          const curA = curBranch?.activationSteps ?? 4;
          startImageScheduleBranch(task, curA, n);
        });
        refBtns.push({ n, btn: b });
        refChips.appendChild(b);
      }

      syncFns.push(() => {
        const activeSess = getActiveSession();
        const curBranch = activeSess.getActiveBranchId()
          ? activeSess.getBranch(activeSess.getActiveBranchId()!)
          : undefined;
        const curA = curBranch?.activationSteps ?? 4;
        const curN = curBranch?.refinementSteps ?? 4;
        schedValEl.textContent = `A${curA}+N${curN}−1 = ${curA + curN - 1}r`;
        for (const item of actBtns) {
          item.btn.classList.toggle('is-active', curA === item.a);
        }
        for (const item of refBtns) {
          item.btn.classList.toggle('is-active', curN === item.n);
        }
      });

      schedRow.append(schedLbl, actChips, refChips);
      sec.appendChild(schedRow);
    }

    container.appendChild(sec);
    const syncAll = (): void => {
      for (let i = 0; i < syncFns.length; i++) {
        syncFns[i]!();
      }
    };
    syncAll();
    return syncAll;
  }

  function renderCellInspectSection(container: HTMLElement): void {
    const sec = el('section', 'uni-inspector-section');
    sec.appendChild(el('h3', 'uni-section-heading', 'Ray-Pick Cell & Tensor Inspector'));
    const cell = hoveredCell ?? selectedCell;
    if (!cell) {
      sec.appendChild(
        el(
          'p',
          'uni-note-text',
          'Hover or click any 3D tensor slab, attention plate, codebook node, or ball-membership row to inspect exact layer, branch, GQA head, rotary plane, or tree depth.',
        ),
      );
      container.appendChild(sec);
      return;
    }

    const grid = el('div', 'uni-kv-grid');
    if (cell.partId) addKvRow(grid, 'Part', cell.partId);
    if (cell.tensorKey) addKvRow(grid, 'Tensor', cell.tensorKey);
    if (cell.branch) addKvRow(grid, 'Tower Branch', cell.branch.toUpperCase());
    if (cell.layerIndex !== null) {
      addKvRow(
        grid,
        'Layer',
        `L${cell.layerIndex} (${cell.isSplitLayer ? 'Split U⊥G' : 'Joint'})`,
      );
    }
    if (cell.qHeadIndex !== null) addKvRow(grid, 'Q Head', `Q${cell.qHeadIndex}`);
    if (cell.kvHeadIndex !== null) addKvRow(grid, 'KV Head', `KV${cell.kvHeadIndex}`);
    if (cell.cfgBatchRow !== null) addKvRow(grid, 'CFG Row', `B[${cell.cfgBatchRow}]`);
    if (cell.rotaryPlane !== null) addKvRow(grid, 'YaRN Plane', `Plane ${cell.rotaryPlane} / 3`);

    // Explicit `ball_membership` per-row depth awareness (rows 0..8 map to tree depths 0..8)
    if (cell.tensorKey === 'ball_membership' && cell.row !== null) {
      if (cell.row >= 0 && cell.row <= 8) {
        const ballSize = 1 << (8 - cell.row);
        addKvRow(grid, 'Ball Depth (row)', `Depth ${cell.row} / 8 (|N| = ${ballSize} codes)`);
      } else {
        addKvRow(grid, 'Membership Row', `Row ${cell.row} (funnel / proximity / U26 strip)`);
      }
    } else if (cell.treeDepth !== null) {
      addKvRow(grid, 'Tree Depth', `Depth ${cell.treeDepth} / 8`);
    }

    if (cell.row !== null && cell.col !== null) {
      addKvRow(grid, 'Cell [row, col]', `[${cell.row}, ${cell.col}]`);
    } else if (cell.tokenIndex !== null) {
      addKvRow(grid, 'Token / Code', `#${cell.tokenIndex}`);
    }
    if (cell.keyIndex != null) {
      const keyWin = parseUniKeyWindowTag(cell.semanticTag);
      addKvRow(
        grid,
        'Key',
        keyWin?.isWindowed ? `${cell.keyIndex} (${keyWin.label})` : String(cell.keyIndex),
      );
    }
    if (cell.absPosition !== null) addKvRow(grid, 'Abs Pos', String(cell.absPosition));
    if (cell.semanticTag) addKvRow(grid, 'Semantic Tag', cell.semanticTag);

    sec.appendChild(grid);
    container.appendChild(sec);
  }

  function renderViewDiagnosticsSection(container: HTMLElement): void {
    // View 4: U26 Production D=17 vs Mini D=8 Floor-Rounding Mismatch Panel
    if (viewMode === 'ball_tree' && currentScene.u26Mismatch) {
      const report = currentScene.u26Mismatch;
      const sec = el(
        'section',
        `uni-inspector-section${report.hasMismatch ? ' uni-inspector-section--amber' : ''}`,
      );
      sec.dataset.testid = 'uni-u26-mismatch-panel';
      const miniReport = analyzePrimeDepthFloorMismatch(
        getActiveSession().bundle.tree.depth,
        report.refinementSteps,
      );
      sec.appendChild(
        el(
          'h3',
          'uni-section-heading',
          `U26 Prime-Depth D=${report.treeDepth} Floor-Rounding Mismatch (Mini D=8: ${miniReport.mismatchedStageCount} drift)`,
        ),
      );
      sec.appendChild(
        el(
          'p',
          'uni-note-text',
          report.hasMismatch
            ? `${report.mismatchedStageCount}/${report.totalInternalStages} internal stages diverge at N=${report.refinementSteps}: inference samples 2× wider subtrees than training.`
            : `N=${report.refinementSteps} has 0 internal stages (reduces directly to binary MDM).`,
        ),
      );

      if (report.rows.length > 0) {
        const table = el('table', 'uni-data-table');
        const thead = el('thead');
        const hr = el('tr');
        for (const h of ['Stage', 'Train L', 'Infer L', 'Train |N|', 'Infer |N|', 'Ratio']) {
          hr.appendChild(el('th', undefined, h));
        }
        thead.appendChild(hr);
        const tbody = el('tbody');
        for (const row of report.rows) {
          const tr = el('tr', row.levelDelta !== 0 ? 'is-mismatch' : undefined);
          tr.append(
            el('td', undefined, String(row.stageIndex)),
            el('td', undefined, String(row.trainLevel)),
            el('td', undefined, String(row.inferLevel)),
            el('td', undefined, String(row.trainBallSize)),
            el('td', undefined, String(row.inferBallSize)),
            el('td', undefined, `${row.ballSizeRatio}×`),
          );
          tbody.appendChild(tr);
        }
        table.append(thead, tbody);
        sec.appendChild(table);
      }
      container.appendChild(sec);
    }

    // View 7: Read-Only OPD & U28 Diagnostics
    if (viewMode === 'opd_readonly' && currentScene.opdReadOnly) {
      const opd = currentScene.opdReadOnly;
      const sec = el('section', 'uni-inspector-section uni-inspector-section--readonly');
      sec.dataset.testid = 'uni-opd-diagnostics-panel';
      sec.appendChild(el('h3', 'uni-section-heading', `${opd.badgeLabel} · Live Readouts`));

      const grid = el('div', 'uni-kv-grid');
      addKvRow(grid, 'Gradients', String(opd.hasGradients));
      addKvRow(
        grid,
        'Understanding OPD',
        `total=${opd.understandingOpd.totalUnderstandingOpdLoss.toFixed(4)} (AR=${opd.understandingOpd.arOpdLoss.toFixed(4)}, Self=${opd.understandingOpd.selfConsistencyLoss.toFixed(4)})`,
      );
      addKvRow(
        grid,
        '129-Bucket tail_kl',
        `${opd.understandingOpd.arTailKl.bucketCount} buckets · targetTail=${opd.understandingOpd.arTailKl.pTargetTailMass.toFixed(4)}`,
      );
      addKvRow(
        grid,
        'Flow matched_sigmas',
        `${opd.flowEditingOpd.matchedSigmas.sigmaStart.toFixed(2)} → ${opd.flowEditingOpd.matchedSigmas.sigmaEnd.toFixed(2)} (mu=${opd.flowEditingOpd.matchedSigmas.mu.toFixed(3)}, ${opd.flowEditingOpd.matchedSigmas.sampleCount} samples)`,
      );
      addKvRow(
        grid,
        'Flow Hybrid CE',
        `total=${opd.flowEditingOpd.totalEditingOpdLoss.toFixed(4)} (exact=${opd.flowEditingOpd.exactCe.toFixed(4)} + 0.2·grp=${opd.flowEditingOpd.groupedCe.toFixed(4)})`,
      );
      sec.appendChild(grid);

      const u28 = opd.u28Diagnostics;
      const u28Sec = el('section', 'uni-inspector-section uni-inspector-section--amber');
      u28Sec.appendChild(
        el('h3', 'uni-section-heading', 'U28 Verified Reference-Trainer Bugs (minimal_training/)'),
      );
      const u28Grid = el('div', 'uni-kv-grid');
      addKvRow(
        u28Grid,
        '1. SFT Double-Norm',
        `${u28.sftDoubleNorm.expectedInflationFactor.toFixed(3)}× avg / ${u28.sftDoubleNorm.peakSpikeAtTMin.toFixed(0)}× peak @ t=${u28.sftDoubleNorm.tMin}`,
      );
      addKvRow(
        u28Grid,
        '2. <|im_end|> Leak',
        `id=${u28.accidentalImEndSupervision.eosTokenId} (${u28.accidentalImEndSupervision.affectedTurns})`,
      );
      addKvRow(
        u28Grid,
        '3. <LOC_*> Tail Leak',
        `${u28.opdLocTailLeak.leakedTailDenom.toLocaleString('en-US')} vs ${u28.opdLocTailLeak.trueTeacherTailDenom.toLocaleString('en-US')} (${u28.opdLocTailLeak.locExtensionTokens} loc tokens)`,
      );
      u28Sec.appendChild(u28Grid);
      container.append(sec, u28Sec);
    }

    // D5 Summary Card (Views 1 & 3)
    if ((viewMode === 'macro' || viewMode === 'joint_attn') && currentScene.d5Comparison) {
      const d5 = currentScene.d5Comparison;
      const isWaste = focus.prefillMode === 'hf_faithful' && d5.wastedPrefixKvFraction > 0;
      const sec = el(
        'section',
        `uni-inspector-section${isWaste ? ' uni-inspector-section--amber' : ''}`,
      );
      sec.appendChild(el('h3', 'uni-section-heading', 'D5 Elastic Prefill Telemetry'));
      const grid = el('div', 'uni-kv-grid');
      addKvRow(grid, 'Mode', focus.prefillMode);
      addKvRow(
        grid,
        'U Layers Executed',
        focus.prefillMode === 'elastic_pruned'
          ? `${d5.elasticUDepth} / 34`
          : `${d5.hfFaithfulLayersExecuted} / 34`,
      );
      addKvRow(
        grid,
        'Wasted Prefix KV',
        isWaste
          ? `${(d5.wastedPrefixKvFraction * 100).toFixed(1)}% (${formatSiIecBytes(d5.prodSavedPrefixKvBytes)})`
          : d5.wastedPrefixKvFraction > 0
            ? `0.0% (saves ${(d5.wastedPrefixKvFraction * 100).toFixed(1)}% vs HF)`
            : '0.0%',
      );
      addKvRow(
        grid,
        'Prod Prefix KV',
        formatSiIecBytes(
          focus.prefillMode === 'elastic_pruned'
            ? d5.prodElasticPrunedPrefixKvBytes
            : d5.prodHfFaithfulPrefixKvBytes,
        ),
      );
      addKvRow(grid, 'Stage-2 Parity', `${d5.stage2UlpDiff === null ? 'Not measured' : d5.stage2UlpDiff + ' ULP'}`);
      sec.appendChild(grid);
      container.appendChild(sec);
    }
  }

  function renderArchitectureTab(container: HTMLElement): void {
    const readouts = buildUniViewArchReadouts();
    const activeViewId = currentScene.executionViewId;

    const viewsSec = el('section', 'uni-inspector-section');
    viewsSec.appendChild(el('h3', 'uni-section-heading', '6 Execution Views (Active vs Eager HF)'));

    const table = el('table', 'uni-data-table');
    const thead = el('thead');
    const hr = el('tr');
    for (const h of ['View', 'Active', 'Eager HF', 'KV/tok', 'Mini']) {
      hr.appendChild(el('th', undefined, h));
    }
    thead.appendChild(hr);
    const tbody = el('tbody');
    for (const r of readouts) {
      const tr = el('tr', r.viewId === activeViewId ? 'is-highlight' : undefined);
      tr.append(
        el('td', undefined, r.label),
        el('td', undefined, formatCompactCount(r.prodActiveParams)),
        el('td', undefined, formatCompactCount(r.prodEagerHfParams)),
        el('td', undefined, `${(r.prodKvBytesPerTokenBf16 / 1024).toFixed(0)} KiB`),
        el('td', undefined, formatCompactCount(r.miniActiveFloats)),
      );
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    viewsSec.append(table, el('p', 'uni-note-text', UNI_MIXED_COUNTS));
    container.appendChild(viewsSec);

    // Live D5 comparison
    const sess = getActiveSession();
    const branch = sess.getActiveBranchId() ? sess.getBranch(sess.getActiveBranchId()!) : undefined;
    const prefixLen = Math.max(1, branch?.prefixCache.seqLen ?? 16);
    const d5 = buildUniElasticD5Comparison(activeViewId, prefixLen, branch?.prefixCache);
    const d5Sec = el('section', 'uni-inspector-section');
    d5Sec.appendChild(el('h3', 'uni-section-heading', `D5 KV Footprint (${prefixLen} prefix tok)`));
    const d5Grid = el('div', 'uni-kv-grid');
    addKvRow(d5Grid, 'HF-Faithful (Prod estimate)', formatSiIecBytes(d5.prodHfFaithfulPrefixKvBytes));
    addKvRow(d5Grid, 'Elastic-Pruned (Prod estimate)', formatSiIecBytes(d5.prodElasticPrunedPrefixKvBytes));
    addKvRow(
      d5Grid,
      'Saved Prefix KV',
      `${formatSiIecBytes(d5.prodSavedPrefixKvBytes)} (${(d5.wastedPrefixKvFraction * 100).toFixed(1)}%)`,
    );
    addKvRow(d5Grid, 'Live Mini FP32', formatSiIecBytes(d5.measuredPrefixBytes ?? d5.miniElasticPrunedPrefixKvBytes));
    d5Sec.appendChild(d5Grid);
    container.appendChild(d5Sec);

    // 4-Tier Context Honesty Table (U3)
    const ctxSec = el('section', 'uni-inspector-section');
    ctxSec.appendChild(el('h3', 'uni-section-heading', '4-Tier Context Honesty (U3)'));
    const ctxGrid = el('div', 'uni-kv-grid');
    for (const tier of UNI_CONTEXT_TIERS) {
      addKvRow(ctxGrid, `T${tier.tier} · ${tier.tokens.toLocaleString('en-US')}`, tier.label);
    }
    ctxSec.appendChild(ctxGrid);
    container.appendChild(ctxSec);

    // Canonical Provenance
    const refSec = el('section', 'uni-inspector-section');
    refSec.appendChild(el('h3', 'uni-section-heading', 'Canonical Provenance (U1 / U2)'));
    const refGrid = el('div', 'uni-kv-grid');
    addKvRow(refGrid, 'Paper', `${UNI_CANONICAL_REFS.primaryPaper.id} (${UNI_CANONICAL_REFS.primaryPaper.license})`);
    addKvRow(refGrid, 'Checkpoint', `${UNI_CANONICAL_REFS.checkpoint.repoId} @ ${UNI_CANONICAL_REFS.checkpoint.commit.slice(0, 10)}`);
    addKvRow(refGrid, 'Repository', `${UNI_CANONICAL_REFS.githubRepo.repoId} @ ${UNI_CANONICAL_REFS.githubRepo.commit.slice(0, 10)}`);
    refSec.appendChild(refGrid);
    container.appendChild(refSec);
  }

  function renderLedgerTab(container: HTMLElement): void {
    const filterSec = el('section', 'uni-inspector-section');
    filterSec.appendChild(el('h3', 'uni-section-heading', 'Discrepancies U1–U30 · design D1–D5'));

    const search = el('input', 'uni-ledger-search');
    search.type = 'search';
    search.setAttribute('aria-label', 'Search ledger by reference or keyword');
    search.placeholder = 'Filter by ID (U6, U18, U26) or keyword…';
    search.value = ledgerQuery;
    search.dataset.testid = 'uni-ledger-search';
    search.addEventListener('input', () => {
      ledgerQuery = search.value;
      renderLedgerCards(listWrap);
    });

    const filterRow = el('div', 'uni-chip-group');
    for (const f of LEDGER_FILTERS) {
      const btn = el('button', 'uni-chip-btn', f.label);
      btn.type = 'button';
      btn.classList.toggle('is-active', ledgerFilter === f.id);
      btn.addEventListener('click', () => {
        ledgerFilter = f.id;
        renderInspectorBody();
      });
      filterRow.appendChild(btn);
    }

    filterSec.append(search, filterRow);
    container.appendChild(filterSec);

    const listWrap = el('div', 'uni-ledger-list');
    renderLedgerCards(listWrap);
    container.appendChild(listWrap);
  }

  function renderLedgerCards(listWrap: HTMLElement): void {
    listWrap.innerHTML = '';
    const q = ledgerQuery.trim().toLowerCase();
    const activeTourRefs = new Set<string>(
      tour.isActive() ? tour.getState().currentBeat.ledgerRefs : [],
    );

    for (const entry of searchUniLedger(q)) {
      if (ledgerFilter === 'browser_guard' && !entry.isBrowserGuard) continue;
      if (
        ledgerFilter !== 'all' &&
        ledgerFilter !== 'browser_guard' &&
        entry.category !== ledgerFilter
      ) {
        continue;
      }
      const card = el(
        'article',
        `uni-ledger-card${activeTourRefs.has(entry.id) ? ' is-referenced' : ''}`,
      );
      card.dataset.testid = `uni-ledger-card-${entry.id}`;

      const head = el('div', 'uni-ledger-card-head');
      head.appendChild(el('span', 'uni-ledger-id', entry.id));
      if (entry.isBrowserGuard) {
        head.appendChild(el('span', 'uni-ledger-badge--guard', 'BROWSER GUARD'));
      }
      head.appendChild(el('span', 'uni-ledger-topic', entry.topic));

      card.append(
        head,
        el('div', 'uni-ledger-detail', `Claim: ${entry.paperOrConfigClaim}`),
        el('div', 'uni-ledger-detail', `Verified: ${entry.verifiedGroundTruth}`),
        el('div', 'uni-ledger-detail', `Resolution: ${entry.browserResolution}`),
      );
      listWrap.appendChild(card);
    }
    if (!listWrap.childElementCount) {
      const empty = el('p', 'uni-note-text', 'No matching ledger entries. Try another term or category.');
      empty.dataset.testid = 'uni-ledger-empty';
      empty.setAttribute('role', 'status');
      listWrap.appendChild(empty);
    }
  }

  let mountedInspectorTab: UniInspectorTabId | null = null;
  let mountedControlsKey: string | null = null;
  let viewControlsSlot: HTMLElement | null = null;
  let cellInspectSlot: HTMLElement | null = null;
  let diagnosticsSlot: HTMLElement | null = null;
  let syncViewControlsInPlace: (() => void) | null = null;

  function renderCellInspectOnly(): void {
    if (inspectorTab !== 'inspect' || !cellInspectSlot) return;
    cellInspectSlot.innerHTML = '';
    renderCellInspectSection(cellInspectSlot);
  }

  function renderInspectorBody(opts?: { readonly preserveViewControlsDom?: boolean }): void {
    if (inspectorTab === 'inspect') {
      if (
        mountedInspectorTab !== 'inspect' ||
        !viewControlsSlot ||
        !cellInspectSlot ||
        !diagnosticsSlot
      ) {
        inspectorBody.innerHTML = '';
        viewControlsSlot = el('div', 'uni-inspector-slot');
        viewControlsSlot.dataset.testid = 'uni-inspector-controls-slot';
        cellInspectSlot = el('div', 'uni-inspector-slot');
        cellInspectSlot.dataset.testid = 'uni-inspector-cell-slot';
        diagnosticsSlot = el('div', 'uni-inspector-slot');
        diagnosticsSlot.dataset.testid = 'uni-inspector-diagnostics-slot';
        inspectorBody.append(viewControlsSlot, cellInspectSlot, diagnosticsSlot);
        mountedInspectorTab = 'inspect';
        mountedControlsKey = null;
        syncViewControlsInPlace = null;
      }

      const activeSess = getActiveSession();
      const activeBranch = activeSess.getActiveBranchId()
        ? activeSess.getBranch(activeSess.getActiveBranchId()!)
        : undefined;
      const cfgSize = activeBranch?.cfgBatchSize ?? 1;
      const nextControlsKey = `${activeBranch?.taskMode}|${activeBranch?.guidanceMode ?? ''}|${viewMode}|${tour.isActive() ? '1' : '0'}|${cfgSize}`;

      if (!opts?.preserveViewControlsDom && mountedControlsKey !== nextControlsKey) {
        viewControlsSlot.innerHTML = '';
        syncViewControlsInPlace = renderViewControlsSection(viewControlsSlot, cfgSize);
        mountedControlsKey = nextControlsKey;
      } else if (syncViewControlsInPlace) {
        syncViewControlsInPlace();
      }

      cellInspectSlot.innerHTML = '';
      renderCellInspectSection(cellInspectSlot);

      diagnosticsSlot.innerHTML = '';
      renderViewDiagnosticsSection(diagnosticsSlot);
      return;
    }

    mountedInspectorTab = inspectorTab;
    mountedControlsKey = null;
    viewControlsSlot = null;
    cellInspectSlot = null;
    diagnosticsSlot = null;
    syncViewControlsInPlace = null;

    inspectorBody.innerHTML = '';
    if (inspectorTab === 'architecture') {
      renderArchitectureTab(inspectorBody);
    } else {
      renderLedgerTab(inspectorBody);
    }
  }

  // --------------------------------------------------------------------------
  // POINTER ORBIT / PAN / ZOOM & RAY-PICKING
  // --------------------------------------------------------------------------

  function pickAtClientPoint(clientX: number, clientY: number): UniPickIdentity | null {
    if (!cameraSnapshot || currentScene.pickBoxes.length === 0) return null;
    const ray = clientPointToRay(clientX, clientY, cameraSnapshot);
    const hit = pickMacroBay(ray, currentScene.pickBoxes, []);
    return pickHitToUniCell(hit, currentScene.viewMode);
  }

  type Point = { clientX: number; clientY: number };

  function hoverAt(point: Point | null): void {
    const nextHover = point ? pickAtClientPoint(point.clientX, point.clientY) : null;
    const prevKey = hoveredCell
      ? `${hoveredCell.partId}:${hoveredCell.tensorKey}:${hoveredCell.row}:${hoveredCell.col}`
      : 'none';
    const nextKey = nextHover
      ? `${nextHover.partId}:${nextHover.tensorKey}:${nextHover.row}:${nextHover.col}`
      : 'none';
    if (prevKey !== nextKey) {
      hoveredCell = nextHover;
      if (inspectorTab === 'inspect') {
        renderCellInspectOnly();
      }
      scheduler.requestFrame();
    }
  }

  function selectAt(point: Point): void {
    const picked = pickAtClientPoint(point.clientX, point.clientY);
    if (picked) {
      stopAllPlayback();
    }
    hoveredCell = null;
    selectedCell = picked;
    selectedPartId = picked?.partId ?? null;

    if (picked && !tour.isActive()) {
      if (viewMode === 'macro' && picked.layerIndex !== null) {
        focus = { ...focus, selectedLayerIndex: picked.layerIndex };
        rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        return;
      }
      if (viewMode === 'joint_attn' && picked.qHeadIndex !== null) {
        focus = { ...focus, selectedQHead: picked.qHeadIndex, ...(picked.tokenIndex != null ? { selectedTokenRow: picked.row ?? 0 } : {}) };
        rebuildSceneAndRefresh({ preserveViewControlsDom: true });
        return;
      }
      if (viewMode === 'ball_tree') {
        if (picked.tensorKey === 'codebook_pca_node' && picked.tokenIndex !== null) {
          focus = { ...focus, selectedCodeId: picked.tokenIndex };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
          return;
        }
        if (picked.tensorKey === 'tree_depth_ring' && picked.treeDepth !== null) {
          // Depths outside the refinement schedule remain inspectable.
          const stageIndex = picked.treeDepth * focus.refinementSteps / getActiveSession().bundle.tree.depth;
          if (Number.isInteger(stageIndex)) {
            focus = { ...focus, stageIndex };
            rebuildSceneAndRefresh({ preserveViewControlsDom: true });
            return;
          }
        }
        if (picked.tensorKey === 'ball_membership' && picked.row !== null && picked.row <= 8) {
          if (inspectorTab === 'inspect') renderCellInspectOnly();
          scheduler.requestFrame();
          return;
        }
      }
      if (viewMode === 'refinement') {
        const mappedCell = resolveRefinementGridCellFromPick(picked);
        if (mappedCell !== null) {
          focus = { ...focus, selectedGridCell: mappedCell };
          rebuildSceneAndRefresh({ preserveViewControlsDom: true });
          return;
        }
      }
    }

    if (inspectorTab === 'inspect') {
      renderCellInspectOnly();
    }
    scheduler.requestFrame();
  }

  const unbindGestures = camera.bind(canvas, {
    metrics: readViewportMetrics,
    invalidate: () => scheduler.requestFrame(),
    hover: hoverAt,
    pick: selectAt,
  });

  const onMotionChange = () => {
    camera.setReducedMotion(motion.matches);
    scheduler.requestFrame();
  };
  motion.addEventListener?.('change', onMotionChange);

  // --------------------------------------------------------------------------
  // GLOBAL KEYBOARD SHORTCUTS & RESIZE OBSERVER
  // --------------------------------------------------------------------------

  const onWindowKeydown = (ev: KeyboardEvent): void => {
    if (ev.defaultPrevented || ev.ctrlKey || ev.metaKey || ev.altKey || ev.isComposing) return;
    const target = ev.target instanceof Element ? ev.target : null;
    if (target?.closest('[role=dialog], [role=menu], [role=tablist], [contenteditable]') ||
        document.querySelector('[aria-modal=true]:not([hidden]), dialog[open]')) return;
    if (shouldDeferGlobalShortcut(ev.target as HTMLElement | null)) return;

    if (tour.isActive()) {
      if (ev.key === 'ArrowRight') {
        ev.preventDefault();
        const st = tour.getState();
        if (st.beatIndex < st.beatCount - 1) {
          goToTourBeatInternal(st.beatIndex + 1);
        }
        return;
      }
      if (ev.key === 'ArrowLeft') {
        ev.preventDefault();
        const st = tour.getState();
        if (st.beatIndex > 0) {
          goToTourBeatInternal(st.beatIndex - 1);
        }
        return;
      }
      if (ev.key === 'Escape') {
        ev.preventDefault();
        exitTourInternal(true);
        return;
      }
    }

    if (ev.key >= '1' && ev.key <= '7') {
      const idx = Number.parseInt(ev.key, 10) - 1;
      const targetView = UNI_SPATIAL_VIEW_MODES[idx];
      if (targetView) {
        ev.preventDefault();
        if (tour.isActive()) exitTourInternal(false);
        setViewInternal(targetView.id, true);
      }
      return;
    }

    if (ev.key === 'r' || ev.key === 'R') {
      ev.preventDefault();
      flyToCurrentScenePreset(true);
    } else if (ev.key === 't' || ev.key === 'T') {
      ev.preventDefault();
      if (tour.isActive()) exitTourInternal(true);
      else startTourInternal(0);
    } else if (ev.key === 'i' || ev.key === 'I') {
      ev.preventDefault();
      toggleInspectorCollapsed();
    }
  };

  if (typeof window !== 'undefined') {
    window.addEventListener('keydown', onWindowKeydown);
  }

  const onBreakpointChange = (): void => {
    applyInspectorCollapsedDom(narrowScreen.matches);
    scheduler.requestFrame();
  };
  narrowScreen.addEventListener?.('change', onBreakpointChange);

  const stopDprWatch = watchDevicePixelRatio(() => {
    if (!disposed) {
      scheduler.requestFrame();
    }
  });

  let resizeObserver: ResizeObserver | null = null;
  if (typeof ResizeObserver === 'function') {
    resizeObserver = new ResizeObserver(() => {
      // Keep the user's orbit and relative zoom when the inspector changes the stage width.
      if (!canvas.clientWidth || !canvas.clientHeight) return;
      const old = cameraSnapshot?.metrics;
      const next = readViewportMetrics();
      if (old && (old.hostWidth !== next.hostWidth || old.hostHeight !== next.hostHeight)) {
        const goal = camera.destination;
        const before = computePresetPose(old, goal.azimuthDeg, goal.elevationDeg);
        const after = computePresetPose(next, goal.azimuthDeg, goal.elevationDeg);
        camera.snap({
          ...goal, distance: goal.distance * after.distance / before.distance,
          target: [
            goal.target[0] + after.target[0] - before.target[0],
            goal.target[1] + after.target[1] - before.target[1],
            goal.target[2] + after.target[2] - before.target[2],
          ],
        });
      }
      scheduler.requestFrame();
    });
    resizeObserver.observe(canvas);
  }

  // --------------------------------------------------------------------------
  // DEBUG SNAPSHOT & `window.__uniSpatialDebug` E2E HANDLE
  // --------------------------------------------------------------------------

  function getDebugSnapshot(): UniSpatialDebugSnapshot {
    const sess = getActiveSession();
    const audit = sess.auditMemory();
    const tourState = tour.getState();
    return Object.freeze({
      viewMode: currentScene.viewMode,
      executionViewId: currentScene.executionViewId,
      taskMode: getActiveTaskMode(),
      prefillMode: focus.prefillMode,
      rafActive: scheduler.isActive(),
      glErrorCount,
      atlasKey: currentScene.atlasKey,
      atlasUploadCount: atlasTracker.getUploadCount(),
      rgbPreviewCount: currentScene.rgbPreviews.length,
      overlayCellNumNodes: overlay.getActiveCellNumNodeCount(),
      activeRecordId: sess.getActiveRecordId(),
      branchCount: audit.branchCount,
      tourActive: tourState.active,
      tourBeatIndex: tourState.beatIndex,
      tourBeatCount: tourState.beatCount,
      memoryAudit: audit,
    });
  }

  const debugHandle: UniSpatialDebugHandle = {
    get viewMode() {
      return getDebugSnapshot().viewMode;
    },
    get executionViewId() {
      return getDebugSnapshot().executionViewId;
    },
    get taskMode() {
      return getDebugSnapshot().taskMode;
    },
    get prefillMode() {
      return getDebugSnapshot().prefillMode;
    },
    get rafActive() {
      return getDebugSnapshot().rafActive;
    },
    get glErrorCount() {
      return getDebugSnapshot().glErrorCount;
    },
    get atlasKey() {
      return getDebugSnapshot().atlasKey;
    },
    get atlasUploadCount() {
      return getDebugSnapshot().atlasUploadCount;
    },
    get rgbPreviewCount() {
      return getDebugSnapshot().rgbPreviewCount;
    },
    get overlayCellNumNodes() {
      return getDebugSnapshot().overlayCellNumNodes;
    },
    get activeRecordId() {
      return getDebugSnapshot().activeRecordId;
    },
    get branchCount() {
      return getDebugSnapshot().branchCount;
    },
    get tourActive() {
      return getDebugSnapshot().tourActive;
    },
    get tourBeatIndex() {
      return getDebugSnapshot().tourBeatIndex;
    },
    get tourBeatCount() {
      return getDebugSnapshot().tourBeatCount;
    },
    get memoryAudit() {
      return getDebugSnapshot().memoryAudit;
    },
    continuationKey: () => freeSession.continuationKey(),
    projectCell(partId: string, row = 0, fractionX = 0.5) {
      const b = currentScene.pickBoxes.find(item => item.partId === partId);
      if (!cameraSnapshot || !b) return null;
      const point = b.frame
        ? localToWorldOnFrame(b.frame, fractionX - 0.5, 0.5, (row + 0.5) / (b.gridRows ?? 1) - 0.5)
        : [(b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, b.max[2]] as [number, number, number];
      const {x, y} = projectWorldToClientCss(point, cameraSnapshot);
      return {x, y};
    },
    getSnapshot(): UniSpatialDebugSnapshot {
      return getDebugSnapshot();
    },
    setView(nextView: UniSpatialViewMode): UniSpatialDebugSnapshot {
      if (tour.isActive()) {
        exitTourInternal(false, true);
      }
      setViewInternal(nextView, false);
      return getDebugSnapshot();
    },
    setTaskMode(taskMode: UniSessionTaskMode): UniSpatialDebugSnapshot {
      setTaskModeInternal(taskMode, true);
      return getDebugSnapshot();
    },
    setPrefillMode(mode: UniElasticPrefillMode): UniSpatialDebugSnapshot {
      setPrefillModeInternal(mode, true);
      return getDebugSnapshot();
    },
    startTour(beatIndex = 0): UniSpatialDebugSnapshot {
      startTourInternal(beatIndex, true);
      return getDebugSnapshot();
    },
    goToBeat(beatIndex: number): UniSpatialDebugSnapshot {
      goToTourBeatInternal(beatIndex, true);
      return getDebugSnapshot();
    },
    exitTour(): UniSpatialDebugSnapshot {
      exitTourInternal(true, true);
      return getDebugSnapshot();
    },
  };

  if (typeof window !== 'undefined') {
    (window as unknown as { __uniSpatialDebug?: UniSpatialDebugHandle }).__uniSpatialDebug =
      debugHandle;
  }

  // Initial synchronous layout, upload, draw & idle settle (`rafActive === false` at rest!)
  applyInspectorCollapsedDom(inspectorCollapsed);
  syncTopViewTabs();
  syncInspectorTabs();
  refreshStageHud();
  refreshRgbInset();
  refreshDock();
  renderInspectorBody();
  camera.snap(computePresetPose());
  renderFrameNow();

  // --------------------------------------------------------------------------
  // CLEAN DISPOSAL
  // --------------------------------------------------------------------------

  function dispose(): void {
    if (disposed) return;
    disposed = true;
    stopAllPlayback();
    stopDprWatch();
    narrowScreen.removeEventListener?.('change', onBreakpointChange);
    scheduler.dispose();
    if (resizeObserver) {
      resizeObserver.disconnect();
      resizeObserver = null;
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('keydown', onWindowKeydown);
      const win = window as unknown as { __uniSpatialDebug?: UniSpatialDebugHandle };
      if (win.__uniSpatialDebug === debugHandle) {
        delete win.__uniSpatialDebug;
      }
    }
    canvas.removeEventListener('webglcontextlost', onContextLost);
    canvas.removeEventListener('webglcontextrestored', onContextRestored);
    unbindGestures();
    motion.removeEventListener?.('change', onMotionChange);

    overlay.dispose();
    pixelPanel.dispose();
    timelineDock.dispose();
    modelSwitcher.destroy();

    releaseGpu();

    if (shell.parentNode === root) {
      root.removeChild(shell);
    }
  }

  return {
    getDebugSnapshot,
    getDebugHandle: () => debugHandle,
    dispose,
  };
}
