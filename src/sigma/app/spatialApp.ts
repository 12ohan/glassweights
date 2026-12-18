/**
 * Full 7-View `Hybrid C+` Browser App Shell for NVIDIA Nemotron-Labs-Sigma (3B / 8B)
 * (`src/sigma/app/spatialApp.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§9.2, §11.1, §11.2, §13.2, §13.3).
 *
 * Architecture:
 *   - 4 True-3D WebGL2 Hero Stages (Views 1–4) using the optional glass manifold pass plus the five shared
 *     passes (`RenderDevice`, `SolidsPass`, `LinesPass`, `RibbonsPass`, `FlatFlowRibbonsPass`,
 *     `SheetsPass`) on Sigma's `#F7F8FA` editorial drafting-table canvas:
 *       1. `macro`          — 26L/34L Focus-Stack spine, Layer-0 Cast Weir, Layer-N_L Click Ablation
 *       2. `representation` — 3-Stage `A-05` Morph (`Readout -> Unfold -> Geometry`) + `A-06` Dual-Path Drag
 *       3. `steering`       — Reachable Affine Steering Cone + Paired 2D Side Rail (`A-16` Disk & `A-37` Quadrant)
 *       4. `formation`      — Piecewise-Linear Spacetime, True Z-Buffer Swap & `A-45` Doomed-Slot Lookahead Drag
 *   - 3 Native-2D Editorial Instruments (Views 5–7) with WebGL2 `<canvas>` hidden and RAF immediately
 *     halted (`rafActive === false`, `atlasByteLength === 0`):
 *       5. `masks`          — L-Shaped Dual-Stream Mask Atlas (`M1-M5`, `M3-alt`) & Commit-Stride Ribbon
 *       6. `spec_kv`        — Mode C Draft-and-Verify Transaction, Pending Bonus Shuttle & `< 1 ms` `A-54` Scissor
 *       7. `mode_d`         — Cooperative `4L`-Chunk `<= 8 ms`/Slice `FP64` Mode D NELBO Calorimeter & Rooflines
 *   - Persistent `A-72` 3-Clock Timeline Dock & `A-73` CoW Branch Switcher (`timelineDock.ts`).
 *   - Closed-by-default Tier-1 Core Slim Research Drawer (`researchDrawer.ts`) with strict separation
 *     between calm slate/teal Lawful Probes and crimson Fault Lab, plus pluggable `SIGMA6` hooks
 *     (`registerGuidedTourController`, `registerDrawerPolishRenderer`).
 *   - Pure Node-testable exports: `createIdleRafScheduler`, `createAtlasUploadTracker`,
 *     `buildSigmaSwitcherEntries`.
 *   - Complete `window.__sigmaSpatialDebug` (`SigmaSpatialDebugHandle`) with top-level `get rafActive()`.
 *
 * 100% clean-room original TypeScript — zero runtime npm deps, zero ambient RNG,
 * zero sibling-app imports, zero edits to `src/render/*`, `src/shared/*`, or `src/scene/*`,
 * and zero forbidden `Infinity`, `∞`, `NaN`, or `undefined` strings anywhere in DOM output.
 */

import { bindCanvasGestures } from '../../shared/pinchZoom';
import {
  buildCameraSnapshot,
  cloneCameraPose,
  projectWorldToClientCss,
  fitOpBoundsCamera,
  interpolateCameraPose,
  makeViewportMetrics,
  MAX_CAMERA_DISTANCE,
  MIN_CAMERA_DISTANCE,
  orbitCameraByCssDelta,
  panCameraByCssDelta,
  zoomPerspectiveDistance,
  type CameraPose,
  type CameraSnapshot,
  type ViewportMetrics,
} from '../../render/camera';
import { GlassManifoldPass, StudioFloorPass } from '../../render/glassPasses';
import { RenderDevice } from '../../render/device';
import { LinesPass } from '../../render/lines';
import { clientPointToRay, pickMacroBay } from '../../render/pick';
import type { Vec3 } from '../../render/primitives';
import { FlatFlowRibbonsPass, RibbonsPass } from '../../render/ribbons';
import { SheetsPass } from '../../render/sheets';
import { SolidsPass } from '../../render/solids';
import {
  handleTablistKeydown,
  isEditableShortcutTarget,
  isReducedMotionPreferred,
  shouldDeferActivationKey,
  syncRovingTabindex,
} from '../../shared/a11y';
import {
  MODEL_REGISTRY,
  type ModelEntryMeta,
} from '../../shared/modelRegistry';
import { mountModelSwitcher, type ModelSwitcherHandle } from '../../shared/modelSwitcher';
import type { OverlayRect } from '../../shared/overlayLayout';
import {
  advanceTimelineCursor,
  LOOP_END_DWELL_MS,
  readViewQueryParams,
  resolvePlayStartIndex,
  syncViewQueryParams,
  watchDevicePixelRatio,
} from '../../shared/playback';
import type { SigmaA68RegKind } from '../fixtures';
import type { SigmaModeACooperativeProgress } from '../forward';
import type { SigmaModeCDrafterMode, SigmaModeCSchedule } from '../modeC';
import {
  rankModeDCandidatesCooperative,
  reconstructModeDDiffDrawState,
  runModeDReplicateSE,
  type SigmaModeDCandidateInput,
  type SigmaModeDDrawOrderInvarianceResult,
  type SigmaModeDRankCandidateEx,
  type SigmaModeDReplicateSEResult,
  type SigmaModeDResultEx,
} from '../modeD';
import { macroClickAction } from '../scene/macroScene';
import { buildSigmaSpatialScene } from '../scene';
import {
  findForbiddenSigmaString,
  formatSigmaFixed,
  pickHitToSigmaCell,
} from '../scene/provenance';
import {
  DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS,
  DEFAULT_SIGMA_MACRO_SCENE_OPTIONS,
  DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS,
  isSigmaNative2DView,
  isSigmaSpatial3DView,
  SIGMA_VIEW_DESCRIPTORS,
  type SigmaFormationZAxisMode,
  type SigmaPickIdentity,
  type SigmaRepresentationStage,
  type SigmaSpatial3DViewId,
  type SigmaSpatialScene,
  type SigmaSteeringSubtab,
  type SigmaViewId,
} from '../scene/types';
import {
  createSigmaSession,
  MAX_SIGMA_BRANCHES,
  snapshotSigmaPrefix,
  type SigmaBranchState,
  type SigmaConfigSwitchChange,
  type SigmaConfigSwitchResolution,
  type SigmaFaultBreakerId,
  type SigmaFaultComparisonResult,
  type SigmaSession,
} from '../session';
import { decodeSigmaTokens, SIGMA_BOS_TOKEN_ID } from '../spec';
import {
  buildSigmaAppStatePatchFromBeat,
  captureSigmaFreeExploreRestoreState,
  createSigmaGuidedTour,
} from '../story/guidedTour';
import {
  SIGMA_TOUR_ACTS,
  SIGMA_TOUR_TOTAL_BEATS,
  type SigmaFreeExploreRestoreState,
  type SigmaGuidedTourController,
  type SigmaTourActId,
  type SigmaTourRuntimeState,
} from '../story/types';
import type {
  SigmaBasisMode,
  SigmaExecutionPolicy,
  SigmaLedgerGroup,
  SigmaMaskKind,
  SigmaMode,
  SigmaModeDProgress,
  SigmaModelScale,
  SigmaProjectionBasis3D,
  SigmaSamplerKind,
  SigmaSchedulePresetId,
  SigmaSteeringInversionResult,
  SigmaTimeGridKind,
  SigmaTrajectorySource,
} from '../types';
import {
  extractSteeringDisk2DContext,
  extractUnitPowerQuadrant2DContext,
  formatModeDProgressStatusText,
  renderMasksStrideView2D,
  renderModeDRooflinesView2D,
  renderSpecKvView2D,
  renderView3SteeringDisk2D,
  renderView3UnitPowerQuadrant2D,
  type SigmaCharts2DRenderHandle,
} from './charts2d';
import {
  createSigmaResearchDrawer,
  type SigmaDrawerPolishRendererFn,
  type SigmaResearchDrawerHandleEx,
} from './researchDrawer';
import {
  createSigmaSpatialOverlay,
  type SigmaSpatialOverlayHandleEx,
} from './spatialOverlay';
import {
  buildTimelineDockStateFromSession,
  computeBranchMaxStep,
  sigmaAtCapacity,
  createSigmaTimelineDock,
  type SigmaTimelineDockHandleEx,
} from './timelineDock';
import {
  createDefaultSigmaAppState,
  SIGMA_APP_THEME,
  SIGMA_STANDALONE_MODEL_META,
  type SigmaAppMountOptions,
  type SigmaAppState,
  type SigmaAtlasUploadTracker,
  type SigmaDrawerPolishPlugin,
  type SigmaDrawerTabId,
  type SigmaGuidedTourHook,
  type SigmaIdleRafScheduler,
  type SigmaIdleRafSchedulerOptions,
  type SigmaLawfulProbeId,
  type SigmaMasksLayerMode,
  type SigmaModeANumStepsPreset,
  type SigmaModeDAsyncRunOutcome,
  type SigmaModeDAsyncRunRequest,
  type SigmaModeDCandidateLen,
  type SigmaModeDKappaFb,
  type SigmaModeDScaleMode,
  type SigmaSpatialAppHandle,
  type SigmaSpatialDebugHandle,
  type SigmaSpatialDebugSnapshot,
  type SigmaSteeringCrnStepsPreset,
  type SigmaTourBeatSnapshot,
} from './types';

// ============================================================================
// 1. PURE NODE-TESTABLE EXPORTS (IDLE-RAF, ATLAS TRACKER, MODEL SWITCHER)
// ============================================================================

export interface SigmaIdleRafSchedulerEx extends SigmaIdleRafScheduler {
  /** Immediately cancels any pending frame & continuous reasons (`isActive() === false`). */
  stop(): void;
}

/**
 * Pure Node-testable strict idle-RAF scheduler guaranteeing `isActive() === false` at rest
 * and immediately cancelling queued frames on settle or when switching to Native-2D Views 5–7.
 */
export function createIdleRafScheduler(
  options: SigmaIdleRafSchedulerOptions,
): SigmaIdleRafSchedulerEx {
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

  const cancelQueued = (): void => {
    if (rafHandle !== null) {
      cancelFn(rafHandle);
      rafHandle = null;
    }
    rafActive = false;
    lastTimestampMs = null;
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

    try {
      options.onFrame(nowMs, dtMs);
    } finally {
      if (!disposed && (pendingOneShot || continuousReasons.size > 0)) {
        scheduleNext();
      } else {
        rafActive = false;
        lastTimestampMs = null;
      }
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
          cancelQueued();
        }
      }
    },
    stop(): void {
      continuousReasons.clear();
      pendingOneShot = false;
      cancelQueued();
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      continuousReasons.clear();
      pendingOneShot = false;
      cancelQueued();
    },
  };
}

export interface SigmaAtlasUploadStats {
  readonly uploadCount: number;
  readonly skipCount: number;
  readonly lastKey: string | null;
}

export interface SigmaAtlasUploadTrackerEx extends SigmaAtlasUploadTracker {
  recordUpload(atlasKey: string | null): void;
  getStats(): SigmaAtlasUploadStats;
}

/**
 * Pure Node-testable dual-hash content-addressed `RG32F` GPU texture upload deduplicator:
 * - `shouldUpload(key)` returns `true` and records `lastKey` + increments `uploadCount` ONLY when
 *   `key !== null && key !== lastKey`.
 * - Repeated identical keys return `false` and increment `skipCount` (`0` redundant uploads on orbit/hover).
 * - `recordUpload(key)` is idempotent for keys already recorded by `shouldUpload(key)`.
 * - `reset()` clears `lastKey` (preserving cumulative counts) on WebGL2 context loss/restore.
 */
export function createAtlasUploadTracker(): SigmaAtlasUploadTrackerEx {
  let lastKey: string | null = null;
  let uploadCount = 0;
  let skipCount = 0;

  return {
    getLastAtlasKey(): string | null {
      return lastKey;
    },
    getUploadCount(): number {
      return uploadCount;
    },
    getSkipCount(): number {
      return skipCount;
    },
    shouldUpload(atlasKey: string | null): boolean {
      if (atlasKey === null) {
        return false;
      }
      if (atlasKey === lastKey) {
        skipCount += 1;
        return false;
      }
      lastKey = atlasKey;
      uploadCount += 1;
      return true;
    },
    recordUpload(atlasKey: string | null): void {
      if (atlasKey === null || atlasKey === lastKey) {
        return;
      }
      lastKey = atlasKey;
      uploadCount += 1;
    },
    getStats(): SigmaAtlasUploadStats {
      return Object.freeze({
        uploadCount,
        skipCount,
        lastKey,
      });
    },
    reset(): void {
      lastKey = null;
    },
  };
}

/**
 * Model-switcher registry adapter: returns `MODEL_REGISTRY` directly once `'sigma'` is registered
 * (zero duplicates), and appends `SIGMA_STANDALONE_MODEL_META` without mutating the input array
 * if a custom registry without `'sigma'` is passed.
 */
export function buildSigmaSwitcherEntries(
  basePathOrRegistry?: string | readonly ModelEntryMeta[],
): readonly ModelEntryMeta[] {
  const registry: readonly ModelEntryMeta[] = Array.isArray(basePathOrRegistry)
    ? basePathOrRegistry
    : MODEL_REGISTRY;
  for (let i = 0; i < registry.length; i += 1) {
    if (registry[i]!.id === 'sigma') {
      return registry;
    }
  }
  return Object.freeze([
    ...registry,
    SIGMA_STANDALONE_MODEL_META,
  ]);
}

/**
 * Pure Node-testable re-decoder for surviving pinned picks across same-view scene rebuilds:
 *   - Uses the pickBox AABB center `[(min+max)*0.5]` when `!box.frame` (never drifting to `[0, 0, 0]`).
 *   - Uses `box.frame.center` for framed non-cell picks.
 *   - Prefers `decoded.popover.world` for sheet-cell hits (`row !== null && col !== null`) so cell
 *     pins stay anchored to the exact `(row, col)` cell center instead of jumping to `box.frame.center`.
 */
export function redecodeSigmaSurvivingPick(
  prev: SigmaPickIdentity | null,
  scene: SigmaSpatialScene,
): SigmaPickIdentity | null {
  if (!prev || prev.viewId !== scene.viewId || !prev.partId) return null;
  const wantsCell = prev.row != null || prev.col != null;
  const box =
    (wantsCell
      ? scene.pickBoxes.find((b) => b.partId === prev.partId && b.frame !== undefined)
      : undefined) ?? scene.pickBoxes.find((b) => b.partId === prev.partId);
  const meta = scene.pickMetaByPartId[prev.partId];
  if (!box || !meta) return null;
  if (prev.row != null && (box.gridRows === undefined || prev.row >= box.gridRows)) return null;
  if (prev.col != null && (box.gridCols === undefined || prev.col >= box.gridCols)) return null;
  const fallbackPoint: Vec3 = box.frame
    ? [box.frame.center[0], box.frame.center[1], box.frame.center[2]]
    : [
        (box.min[0] + box.max[0]) * 0.5,
        (box.min[1] + box.max[1]) * 0.5,
        (box.min[2] + box.max[2]) * 0.5,
      ];
  const decoded = pickHitToSigmaCell(
    {
      bayId: box.bayId,
      partId: box.partId,
      semanticTag: box.semanticTag,
      towerRole: box.towerRole,
      tokenIndex: box.tokenIndex,
      tapIndex: box.tapIndex,
      groupIndex: box.groupIndex,
      stateTokenIndex: box.stateTokenIndex,
      hitRow: prev.row ?? undefined,
      hitCol: prev.col ?? undefined,
      point: fallbackPoint,
      t: 0,
      isFascia: false,
    },
    scene,
  );
  if (!decoded) return null;
  if (decoded.row !== null && decoded.col !== null && decoded.popover?.world) {
    return Object.freeze({
      ...decoded,
      worldPoint: decoded.popover.world,
    });
  }
  return decoded;
}

// ============================================================================
// 2. EXTENDED SHELL & DEBUG HANDLE CONTRACTS (`SIGMA5` + `SIGMA6` PLUG-IN HOOKS)
// ============================================================================

export interface SigmaAppShellOptions extends Omit<SigmaAppMountOptions, 'host'> {
  /** Optional click callback for the header Tour button when no `SigmaGuidedTourHook` is attached. */
  readonly onStartTour?: () => void;
}

export interface SigmaSpatialDebugHandleEx extends SigmaSpatialDebugHandle {
  setSteeringParams(w: number, tau: number): SigmaSpatialDebugSnapshot;
  setSteeringCrnSteps(steps: SigmaSteeringCrnStepsPreset): SigmaSpatialDebugSnapshot;
  setModeANumSteps(numSteps: SigmaModeANumStepsPreset): SigmaSpatialDebugSnapshot;
  stepModeACooperativeAsync(opts?: {
    readonly sliceBudgetMs?: number;
    readonly yieldTurn?: () => Promise<void>;
  }): Promise<{ readonly cancelled: boolean; readonly maxSliceMs: number; readonly yieldCount: number; readonly snapshot: SigmaSpatialDebugSnapshot }>;
  cancelModeA(): SigmaSpatialDebugSnapshot;
  togglePlayback(): SigmaSpatialDebugSnapshot;
  setPlaybackLoop(loop: boolean): SigmaSpatialDebugSnapshot;
  setDrawerTab(tab: SigmaDrawerTabId): SigmaSpatialDebugSnapshot;
  setRepresentationA11(on: boolean): SigmaSpatialDebugSnapshot;
  setFormationStride(strideS: number): SigmaSpatialDebugSnapshot;
  setFormationSource(source: SigmaTrajectorySource): SigmaSpatialDebugSnapshot;
  resetCamera(): SigmaSpatialDebugSnapshot;
  getCamera(): CameraPose | null;
  projectPoint(p: Vec3): ReturnType<typeof projectWorldToClientCss> | null;
  waitSettled(): Promise<void>;
  getSession(): SigmaSession;
  getState(): SigmaAppState;
  registerGuidedTourController(hook: SigmaGuidedTourHook | null): void;
  registerDrawerPolishRenderer(
    pluginOrFn: SigmaDrawerPolishPlugin | SigmaDrawerPolishRendererFn | null,
  ): void;
}

export interface SigmaSpatialAppHandleEx extends SigmaSpatialAppHandle {
  readonly root: HTMLElement;
  dispose(): void;
  getDebugHandle(): SigmaSpatialDebugHandleEx;
  getSession(): SigmaSession;
  registerGuidedTourController(hook: SigmaGuidedTourHook | null): void;
  registerDrawerPolishRenderer(
    pluginOrFn: SigmaDrawerPolishPlugin | SigmaDrawerPolishRendererFn | null,
  ): void;
}

// ============================================================================
// 3. CONSTANTS, CLEAN-STRING GUARD & INTERNAL TYPES
// ============================================================================

/** Exact `#F7F8FA` editorial drafting-table clear color (`247/255, 248/255, 250/255, 1.0`). */
const CLEAR_RGBA = Object.freeze([0.9686, 0.9725, 0.9804, 1.0] as const);

/** Deterministic clean prompt (`<s> the model stream latent sphere`). */
const DEFAULT_PROMPT_TOKENS: readonly number[] = Object.freeze([
  SIGMA_BOS_TOKEN_ID,
  6,  // 'the'
  64, // 'model'
  67, // 'stream'
  70, // 'latent'
  75, // 'sphere'
]);

const DEFAULT_MODED_BASE_TOKENS: readonly number[] = Object.freeze([
  64, 65, 67, 68, 70, 71, 75, 76,
]);

const CAMERA_FLY_DURATION_MS = 280;
const PLAYBACK_STEP_INTERVAL_MS = 650;
const PICK_CLICK_DRAG_THRESHOLD_PX = 5;

const VIEW_TAB_LABELS: Readonly<Record<SigmaViewId, string>> = Object.freeze({
  macro: 'Macro',
  representation: 'Repr',
  steering: 'Steering',
  formation: 'Formation',
  masks: 'Masks',
  spec_kv: 'Spec & KV',
  mode_d: 'Mode D',
});

interface GlPassesBundle {
  readonly device: RenderDevice;
  readonly solids: SolidsPass;
  readonly lines: LinesPass;
  readonly ribbons: RibbonsPass;
  glass?: GlassManifoldPass;
  floor?: StudioFloorPass;
  readonly flatFlow: FlatFlowRibbonsPass;
  readonly sheets: SheetsPass;
}

interface CameraFlyState {
  readonly from: CameraPose;
  readonly to: CameraPose;
  elapsedMs: number;
  readonly durationMs: number;
}

interface SegmentedGroupHandle<T extends string> {
  readonly root: HTMLDivElement;
  readonly buttons: ReadonlyMap<T, HTMLButtonElement>;
  syncActive(activeId: T, disabled?: boolean): void;
}

interface InPlaceRangeHandle {
  readonly root: HTMLDivElement;
  readonly input: HTMLInputElement;
  readonly valueEl: HTMLSpanElement;
  isDragging(): boolean;
  syncValue(value: number, formattedText: string, disabled?: boolean): void;
  destroy(): void;
}

/** Guarantee ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` ever enter DOM text. */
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

function makeEl<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = sanitizeUiText(text);
  return el;
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function dist3(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function pickIdentityKey(pick: SigmaPickIdentity | null): string {
  if (!pick) return '';
  return `${pick.viewId}|${pick.role}|${pick.partId ?? ''}|${pick.row ?? ''}|${pick.col ?? ''}|${pick.layerIndex ?? ''}|${pick.slotIndex ?? ''}`;
}

function normalizePolishRenderer(
  pluginOrFn: SigmaDrawerPolishPlugin | SigmaDrawerPolishRendererFn | null,
): SigmaDrawerPolishPlugin | null {
  if (!pluginOrFn) return null;
  if (typeof pluginOrFn === 'function') {
    let mountedHost: HTMLElement | null = null;
    return {
      unlockedInMilestone: 'SIGMA6',
      itemIds: Object.freeze([]),
      mount(host, ctx) {
        mountedHost = host;
        pluginOrFn(host, ctx);
      },
      update(ctx) {
        if (mountedHost) pluginOrFn(mountedHost, ctx);
      },
      destroy() {
        if (mountedHost) mountedHost.innerHTML = '';
        mountedHost = null;
      },
    };
  }
  return pluginOrFn;
}

function buildModeDCandidateTokens(lCand: SigmaModeDCandidateLen): number[] {
  const out: number[] = [];
  for (let i = 0; i < lCand; i += 1) {
    out.push(DEFAULT_MODED_BASE_TOKENS[i % DEFAULT_MODED_BASE_TOKENS.length]!);
  }
  return out;
}

function buildModeDRankCandidateInputs(lCand: SigmaModeDCandidateLen): readonly SigmaModeDCandidateInput[] {
  const baseA = [64, 67, 70, 75, 78, 82]; // 6 tok (!= L')
  const baseB = buildModeDCandidateTokens(lCand);
  const baseC = [6, 64, 67, 70, 75, 78, 82, 84, 88, 91, 95, 98]; // 12 tok (!= L')
  const defs = [
    { id: 'cand_short_6', label: "Candidate A (6 tok != L')", ids: baseA },
    { id: 'cand_active', label: `Candidate B (L_cand=${lCand})`, ids: baseB },
    { id: 'cand_long_12', label: "Candidate C (12 tok != L')", ids: baseC },
  ];
  return defs.map((d) => {
    const text = sanitizeUiText(decodeSigmaTokens(d.ids).join(' '));
    return Object.freeze({
      id: d.id,
      label: d.label,
      tokenIds: Int32Array.from(d.ids),
      text,
      charLength: Math.max(1, text.length),
    });
  });
}

function buildDeterministicLatentPerturbation(
  amplitude: number,
  basis?: SigmaProjectionBasis3D | null,
): Float64Array {
  const out = new Float64Array(16);
  if (Math.abs(amplitude) <= 1e-6) return out;
  if (basis && basis.q1.length === 16) {
    for (let i = 0; i < 16; i += 1) {
      out[i] = basis.q1[i]! * amplitude;
    }
    return out;
  }
  const norm = Math.sqrt(16);
  for (let i = 0; i < 16; i += 1) {
    out[i] = ((i % 2 === 0 ? 1 : -1) / norm) * amplitude;
  }
  return out;
}

function makeSegmentedControl<T extends string>(
  labelText: string,
  choices: readonly { readonly id: T; readonly label: string }[],
  testIdPrefix: string,
  onSelect: (nextId: T) => void,
): SegmentedGroupHandle<T> {
  const root = makeEl('div', 'sigma-ctrl-group');
  root.appendChild(makeEl('span', 'sigma-ctrl-label', labelText));
  const seg = makeEl('div', 'sigma-seg');
  const buttons = new Map<T, HTMLButtonElement>();
  for (let i = 0; i < choices.length; i += 1) {
    const ch = choices[i]!;
    const btn = makeEl('button', 'sigma-seg-btn', ch.label);
    btn.type = 'button';
    btn.dataset.testid = `${testIdPrefix}-${ch.id}`;
    btn.setAttribute('aria-pressed', 'false');
    btn.addEventListener('click', () => {
      if (btn.disabled) return;
      onSelect(ch.id);
    });
    buttons.set(ch.id, btn);
    seg.appendChild(btn);
  }
  root.appendChild(seg);
  return {
    root,
    buttons,
    syncActive(activeId: T, disabled = false): void {
      for (const [id, btn] of buttons.entries()) {
        const active = id === activeId;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-pressed', active ? 'true' : 'false');
        btn.disabled = disabled;
      }
    },
  };
}

function makeInPlaceRangeControl(
  labelText: string,
  min: number,
  max: number,
  step: number,
  initialValue: number,
  initialFormatted: string,
  testId: string,
  valTestId: string,
  ariaLabel: string,
  onInput: (nextVal: number, isPointerDragging: boolean) => void,
  onReleaseCallback?: () => void,
): InPlaceRangeHandle {
  const root = makeEl('div', 'sigma-ctrl-group');
  root.appendChild(makeEl('span', 'sigma-ctrl-label', labelText));
  const wrap = makeEl('div', 'sigma-slider-wrap');
  const input = makeEl('input', 'sigma-slider');
  input.type = 'range';
  input.min = String(min);
  input.max = String(max);
  input.step = String(step);
  input.value = String(initialValue);
  input.dataset.testid = testId;
  input.setAttribute('aria-label', sanitizeUiText(ariaLabel));

  const valueEl = makeEl('span', 'sigma-slider-val', initialFormatted);
  valueEl.dataset.testid = valTestId;

  let dragging = false;
  const onPointerDown = (): void => {
    dragging = true;
  };
  const onRelease = (): void => {
    const wasDragging = dragging;
    dragging = false;
    if (wasDragging && onReleaseCallback) {
      onReleaseCallback();
    }
  };
  const onInputEvent = (): void => {
    if (input.disabled) return;
    const parsed = Number.parseFloat(input.value);
    if (Number.isFinite(parsed)) {
      onInput(parsed, dragging);
    }
  };

  input.addEventListener('pointerdown', onPointerDown);
  input.addEventListener('input', onInputEvent);
  input.addEventListener('change', onRelease);
  input.addEventListener('blur', onRelease);
  if (typeof window !== 'undefined') {
    window.addEventListener('pointerup', onRelease);
    window.addEventListener('pointercancel', onRelease);
  }

  wrap.append(input, valueEl);
  root.appendChild(wrap);

  return {
    root,
    input,
    valueEl,
    isDragging: () => dragging,
    syncValue(value: number, formattedText: string, disabled = false): void {
      if (!dragging) {
        const strVal = String(value);
        if (input.value !== strVal) {
          input.value = strVal;
        }
      }
      const safe = sanitizeUiText(formattedText);
      if (valueEl.textContent !== safe) {
        valueEl.textContent = safe;
      }
      input.disabled = disabled;
      input.setAttribute('aria-valuetext', safe);
    },
    destroy(): void {
      input.removeEventListener('pointerdown', onPointerDown);
      input.removeEventListener('input', onInputEvent);
      input.removeEventListener('change', onRelease);
      input.removeEventListener('blur', onRelease);
      if (typeof window !== 'undefined') {
        window.removeEventListener('pointerup', onRelease);
        window.removeEventListener('pointercancel', onRelease);
      }
    },
  };
}

// ============================================================================
// 4. MAIN 7-VIEW HYBRID C+ CONTROLLER (`createSigmaSpatialApp`)
// ============================================================================

export function createSigmaSpatialApp(
  host: HTMLElement,
  options?: SigmaAppShellOptions,
): SigmaSpatialAppHandleEx;
export function createSigmaSpatialApp(
  options: SigmaAppMountOptions & { readonly onStartTour?: () => void },
): SigmaSpatialAppHandleEx;
export function createSigmaSpatialApp(
  hostOrOptions: HTMLElement | (SigmaAppMountOptions & { readonly onStartTour?: () => void }),
  maybeOptions?: SigmaAppShellOptions,
): SigmaSpatialAppHandleEx {
  const isElement =
    typeof HTMLElement !== 'undefined'
      ? hostOrOptions instanceof HTMLElement
      : typeof (hostOrOptions as HTMLElement).appendChild === 'function';

  const host: HTMLElement = isElement
    ? (hostOrOptions as HTMLElement)
    : (hostOrOptions as SigmaAppMountOptions).host;
  const opts: SigmaAppShellOptions = isElement
    ? maybeOptions ?? {}
    : (hostOrOptions as SigmaAppMountOptions & { readonly onStartTour?: () => void });

  host.innerHTML = '';

  const baseUrl = (opts.baseUrl ?? '/').replace(/\/?$/, '/');
  const bootQueryParams = readViewQueryParams();
  const queryView: SigmaViewId | null =
    bootQueryParams.view !== null &&
    SIGMA_VIEW_DESCRIPTORS.some((d) => d.id === bootQueryParams.view)
      ? (bootQueryParams.view as SigmaViewId)
      : null;
  const initialView: SigmaViewId = opts.initialView ?? queryView ?? 'macro';
  const initialScale: SigmaModelScale = opts.initialScale ?? '3b';
  const initialMode: SigmaMode = opts.initialMode ?? 'A';

  // --------------------------------------------------------------------------
  // 4.1 Live SigmaSession: Prefilled & Stepped Once in Initial Mode
  // --------------------------------------------------------------------------
  const session: SigmaSession = createSigmaSession({
    modelScale: initialScale,
    mode: initialMode,
    promptTokenIds: DEFAULT_PROMPT_TOKENS,
  });

  // Mode A / A' interactive denoising step preset (`4` default for instant boot; `> 8` uses cooperative `4L` chunks).
  let modeANumSteps: SigmaModeANumStepsPreset = 4;
  let modeANumStepsExplicit = false;
  let modeARunning = false;
  let modeAProgress: SigmaModeACooperativeProgress | null = null;
  let modeARequestGenId = 0;

  function stepBranchOnceForMode(branch: SigmaBranchState, st: SigmaAppState): void {
    if (branch.mode === 'A') {
      session.stepModeA({
        branchId: branch.branchId,
        numSteps: modeANumSteps,
        guidanceScale: st.steeringW,
        scoreTemp: st.steeringTau,
        sampler: st.steeringSampler === 'U1_ddpm' ? 'U1_ddpm' : 'U2_ddim',
        commitStride: st.commitStrideS,
      });
    } else if (branch.mode === 'A_prime') {
      const explicitPhases =
        modeANumStepsExplicit && branch.policy.hfRevision !== 'december'
          ? modeANumSteps
          : undefined;
      session.stepModeAPrime({
        branchId: branch.branchId,
        ...(explicitPhases !== undefined ? { numPhases: explicitPhases } : {}),
        // Leave NFE to the checkpoint when unspecified so policy replay can resolve a new native grid.
        commitStride: st.commitStrideS,
      });
    } else if (branch.mode === 'B') {
      session.stepModeB({ branchId: branch.branchId });
    } else if (branch.mode === 'C') {
      session.stepModeC({
        branchId: branch.branchId,
        schedule: branch.policy.modeCSchedule,
        drafterMode: branch.policy.modeCDrafter,
      });
    }
  }

  let state: SigmaAppState = Object.freeze({
    ...createDefaultSigmaAppState(session.activeBranchId),
    activeView: initialView,
    modelScale: initialScale,
    mode: initialMode,
    policy: session.getActiveBranch().policy,
    modeDRequestGenId: session.currentRequestGenId(),
  });

  stepBranchOnceForMode(session.getActiveBranch(), state);

  // Extended interactive controller state (kept out of frozen SigmaAppState)
  let destroyed = false;
  let macroFocusLayerIndex =
    initialScale === '8b' ? 17 : DEFAULT_SIGMA_MACRO_SCENE_OPTIONS.focusLayerIndex;
  let macroAblateLayerIndex: number | null = null;
  let macroOpeningBeatMorph = DEFAULT_SIGMA_MACRO_SCENE_OPTIONS.openingBeatMorph;
  let macroShowXRayTint = false;

  let a06DragAmount = 0;
  let lockedRepresentationBasis: SigmaProjectionBasis3D | null = null;
  let representationSlotIndex: number | undefined = undefined;
  let steeringTimeGrid: SigmaTimeGridKind = 'G2_uniform_gamma';
  let steeringCrnSteps: SigmaSteeringCrnStepsPreset = 6;
  let steeringLastInversion: SigmaSteeringInversionResult | null = null;
  let pendingSteeringDragRebuild = false;
  let pendingSteeringSliderRebuild = false;
  let pendingA06SliderRebuild = false;
  let pendingA45SliderRebuild = false;
  let lastView3QuadKey: string | null = null;
  let a45DragAmount = 0;
  let formationShowParadigmCompare = false;

  let masksInspectedHead = 0;
  let masksSelectedCell: { readonly row: number; readonly col: number } | null = null;
  let specKvForcedScissorA: number | null = null;

  let modeDProgress: SigmaModeDProgress | null = null;
  let drilldown: {
    owner: SigmaBranchState; revision: SigmaBranchState["revision"]; candidateId: string;
    draw: ReturnType<typeof reconstructModeDDiffDrawState>;
  } | null = null;
  let modeDLastResult: SigmaModeDResultEx | null = null;
  let modeDReplicateResult: SigmaModeDReplicateSEResult | null = null;
  let modeDShuffleResult: SigmaModeDDrawOrderInvarianceResult | null = null;
  let modeDRankedCandidates: readonly SigmaModeDRankCandidateEx[] | null = null;
  let modeDSelectedCandidateId = 'cand_active';
  let modeDSelectedCandidateTokens: readonly number[] | null = null;
  let modeDRooflineMetric: 'bytes' | 'flops' | 'calls' = 'bytes';

  let drawerLedgerFilter: SigmaLedgerGroup | 'all' = 'all';
  let drawerActiveProbe: SigmaLawfulProbeId = 'precision_stratigraphy';
  let drawerActiveFaultId: SigmaFaultBreakerId | null = null;
  let faultOwner: { branch: SigmaBranchState; revision?: number } | null = null;
  let drawerFaultComparison: SigmaFaultComparisonResult | null = null;
  let drawerSchedulePresetId: SigmaSchedulePresetId =
    initialScale === '8b' ? 'ms_susreg_8b' : 'ms_susreg_3b';
  let drawerPolishUnlocked = true;

  let pendingMidSessionSwitch: SigmaConfigSwitchChange | null = null;
  let midSessionGuardNotice: string | null = null;

  const tourController: SigmaGuidedTourController = createSigmaGuidedTour({
    sceneDispatcher: buildSigmaSpatialScene,
  });
  let activeTourRuntime: SigmaTourRuntimeState | null = null;
  let customTourHook: SigmaGuidedTourHook | null = opts.tourHook ?? null;

  interface FreeExploreTransientRestore {
    readonly cameraPose: CameraPose | null;
    readonly lockedRepresentationBasis: SigmaProjectionBasis3D | null;
    readonly steeringLastInversion: SigmaSteeringInversionResult | null;
    readonly modeDLastResult: SigmaModeDResultEx | null;
    readonly modeDReplicateResult: SigmaModeDReplicateSEResult | null;
    readonly modeDShuffleResult: SigmaModeDDrawOrderInvarianceResult | null;
    readonly modeDRankedCandidates: readonly SigmaModeDRankCandidateEx[] | null;
    readonly hoverPick: SigmaPickIdentity | null;
    readonly selectedPick: SigmaPickIdentity | null;
  }
  let savedFreeExploreTransient: FreeExploreTransientRestore | null = null;

  function getActiveSession(): SigmaSession {
    if (state.tourActive && activeTourRuntime?.tourSession) {
      return activeTourRuntime.tourSession;
    }
    return session;
  }

  let isPlaying = false;
  let playbackLoop = false;
  let playbackAccumMs = 0;
  let playbackDwellActive = false;
  let playback2DTimer: ReturnType<typeof setTimeout> | null = null;
  let activeCameraFly: CameraFlyState | null = null;

  // --------------------------------------------------------------------------
  // 4.2 DOM Shell Construction (Header + Workspace + 3D/2D Stages + Dock + Drawer)
  // --------------------------------------------------------------------------
  const shell = makeEl('div', 'sigma-app-shell');
  shell.dataset.testid = 'sigma-app-shell';
  shell.dataset.theme = SIGMA_APP_THEME;
  shell.dataset.activeView = state.activeView;
  shell.dataset.viewKind = isSigmaSpatial3DView(state.activeView) ? '3d' : '2d';

  // ---- Top Editorial Header Bar ----
  const topbar = makeEl('header', 'sigma-topbar');
  topbar.dataset.testid = 'sigma-topbar';

  const topbarMain = makeEl('div', 'sigma-topbar-main');

  const topbarLeft = makeEl('div', 'sigma-topbar-left');
  const brandWrap = makeEl('div', 'sigma-brand');
  brandWrap.append(
    makeEl('span', 'sigma-brand-mark', 'SIGMA'),
    makeEl('span', 'sigma-brand-sub', '3B/8B'),
  );
  const switcherHost = makeEl('div', 'sigma-switcher-host');
  const switcherHandle: ModelSwitcherHandle = mountModelSwitcher(switcherHost, {
    activeId: 'sigma',
    baseUrl,
    theme: 'light',
    entries: buildSigmaSwitcherEntries(),
  });
  topbarLeft.append(brandWrap, switcherHost);

  // 7-View Navigation Tablist (`src/shared/a11y.ts` roving tabindex)
  const viewTablist = makeEl('div', 'sigma-view-tablist');
  viewTablist.setAttribute('role', 'tablist');
  viewTablist.setAttribute('aria-label', 'Sigma 7-View Hybrid C+ Navigation');
  viewTablist.dataset.testid = 'sigma-view-tablist';

  const viewTabButtons: HTMLButtonElement[] = [];
  const viewTabById = new Map<SigmaViewId, HTMLButtonElement>();
  for (let i = 0; i < SIGMA_VIEW_DESCRIPTORS.length; i += 1) {
    const desc = SIGMA_VIEW_DESCRIPTORS[i]!;
    if (i === 4) {
      const divider = makeEl('span', 'sigma-view-tablist-sep');
      divider.setAttribute('aria-hidden', 'true');
      viewTablist.appendChild(divider);
    }
    const btn = makeEl('button', 'sigma-view-tab');
    btn.type = 'button';
    btn.setAttribute('role', 'tab');
    btn.id = `sigma-view-tab-${desc.id}`;
    btn.dataset.viewId = desc.id;
    btn.dataset.viewKind = desc.kind;
    btn.dataset.testid = `sigma-view-tab-${desc.id}`;
    btn.title = sanitizeUiText(`${desc.viewNumber}. ${desc.label} (${desc.kind.toUpperCase()})`);
    btn.append(
      makeEl('span', 'sigma-view-tab-num', String(desc.viewNumber)),
      makeEl('span', 'sigma-view-tab-lbl', VIEW_TAB_LABELS[desc.id]),
    );
    if (desc.kind === '2d') {
      btn.appendChild(makeEl('span', 'sigma-view-tab-tag', '2D'));
    }
    btn.addEventListener('click', () => {
      if (state.tourActive) return;
      setViewInternal(desc.id);
    });
    viewTabButtons.push(btn);
    viewTabById.set(desc.id, btn);
    viewTablist.appendChild(btn);
  }

  const onViewTablistKeydown = (ev: KeyboardEvent): void => {
    if (state.tourActive) return;
    handleTablistKeydown(viewTabButtons, ev, (tab) => {
      const id = tab.dataset.viewId as SigmaViewId | undefined;
      if (id) setViewInternal(id);
    });
  };
  viewTablist.addEventListener('keydown', onViewTablistKeydown);

  // Header Right Actions (Research Drawer Toggle + Tour Hook Button)
  const topbarActions = makeEl('div', 'sigma-topbar-actions');

  const drawerToggleBtn = makeEl('button', 'sigma-header-btn sigma-header-btn--drawer', 'Research Drawer');
  drawerToggleBtn.type = 'button';
  drawerToggleBtn.dataset.testid = 'sigma-drawer-toggle-btn';
  drawerToggleBtn.setAttribute('aria-expanded', 'false');
  drawerToggleBtn.setAttribute('aria-controls', 'sigma-research-drawer');
  drawerToggleBtn.title = 'Toggle Slim Research Drawer (Ledger, Lawful Probes, Fault Lab, Training, Polish)';

  const tourBtn = makeEl('button', 'sigma-header-btn sigma-header-btn--tour', 'Guided Tour');
  tourBtn.type = 'button';
  tourBtn.dataset.testid = 'sigma-tour-btn';
  tourBtn.setAttribute('aria-pressed', 'false');
  tourBtn.title = 'A-76 20-Beat Guided Tour (5 Acts, isolated session, restores Free-Explore on exit)';

  topbarActions.append(drawerToggleBtn, tourBtn);
  topbarMain.append(topbarLeft, viewTablist, topbarActions);

  // ---- Header Sub-Strip: Strictly <= 3 Primary Controls Per View (In-Place Identity!) ----
  const controlsBar = makeEl('div', 'sigma-controls-bar');
  controlsBar.dataset.testid = 'sigma-controls-bar';

  const controlsSlot = makeEl('div', 'sigma-controls-primary');
  controlsSlot.dataset.testid = 'sigma-primary-controls';

  const controlsRight = makeEl('div', 'sigma-controls-meta');
  const ctrlModeANumSteps = makeSegmentedControl<'4' | '8' | '16' | '32' | '40'>(
    'Steps',
    [
      { id: '4', label: '4' },
      { id: '8', label: '8' },
      { id: '16', label: '16' },
      { id: '32', label: '32' },
      { id: '40', label: '40' },
    ],
    'sigma-ctrl-num-steps',
    (val) => setModeANumStepsInternal(Number.parseInt(val, 10) as SigmaModeANumStepsPreset),
  );
  ctrlModeANumSteps.root.classList.add('sigma-ctrl-group--steps');
  ctrlModeANumSteps.root.dataset.testid = 'sigma-ctrl-num-steps';

  const modeAProgressWrap = makeEl('div', 'sigma-modea-progress-pill');
  modeAProgressWrap.dataset.testid = 'sigma-modea-progress-pill';
  modeAProgressWrap.hidden = true;
  const modeAProgressText = makeEl('span', 'sigma-modea-progress-text', '4L 0/40');
  modeAProgressText.dataset.testid = 'sigma-modea-progress';
  const modeACancelBtn = makeEl('button', 'sigma-modea-cancel-btn', 'Cancel');
  modeACancelBtn.type = 'button';
  modeACancelBtn.dataset.testid = 'sigma-modea-cancel-btn';
  modeACancelBtn.setAttribute('aria-label', 'Cancel cooperative denoising step');
  modeAProgressWrap.append(modeAProgressText, modeACancelBtn);

  const activeViewMetaEl = makeEl('span', 'sigma-view-meta-pill', '3D WebGL2 · 128x128 RG32F');
  activeViewMetaEl.dataset.testid = 'sigma-view-meta-pill';
  const resetCamBtn = makeEl('button', 'sigma-action-btn', 'Reset Cam');
  resetCamBtn.type = 'button';
  resetCamBtn.dataset.testid = 'sigma-reset-cam-btn';
  resetCamBtn.title = 'Reset 3D perspective camera (R or double-click)';
  controlsRight.append(ctrlModeANumSteps.root, modeAProgressWrap, activeViewMetaEl, resetCamBtn);

  // Pre-build persistent per-view control panels so NO `<input>` is EVER recreated mid-drag!
  const rangeHandlesToCleanup: InPlaceRangeHandle[] = [];

  // View 1: Macro (`Scale | Mode | Layer-N_L`)
  const panelCtrlMacro = makeEl('div', 'sigma-view-ctrl-group');
  panelCtrlMacro.dataset.viewControls = 'macro';
  const ctrlMacroScale = makeSegmentedControl<SigmaModelScale>(
    'Scale',
    [
      { id: '3b', label: '3B (26L)' },
      { id: '8b', label: '8B (34L)' },
    ],
    'sigma-ctrl-scale',
    (nextScale) => setScaleInternal(nextScale),
  );
  const ctrlMacroMode = makeSegmentedControl<SigmaMode>(
    'Mode',
    [
      { id: 'A', label: 'A' },
      { id: 'A_prime', label: "A'" },
      { id: 'B', label: 'B' },
      { id: 'C', label: 'C' },
      { id: 'D', label: 'D' },
    ],
    'sigma-ctrl-mode',
    (nextMode) => setModeInternal(nextMode),
  );
  const ctrlMacroLayerN = makeSegmentedControl<'pruned' | 'eager'>(
    'Layer-N_L',
    [
      { id: 'pruned', label: 'Pruned' },
      { id: 'eager', label: 'HF Eager' },
    ],
    'sigma-ctrl-layern',
    (choice) => setPruneLayerNLInternal(choice === 'pruned'),
  );
  panelCtrlMacro.append(ctrlMacroScale.root, ctrlMacroMode.root, ctrlMacroLayerN.root);

  // View 2: Representation (`Stage | Output Prior | Basis`)
  const panelCtrlRepr = makeEl('div', 'sigma-view-ctrl-group');
  panelCtrlRepr.dataset.viewControls = 'representation';
  const ctrlReprStage = makeSegmentedControl<SigmaRepresentationStage>(
    'Stage',
    [
      { id: 'readout', label: '1 Readout' },
      { id: 'unfold', label: '2 Unfold' },
      { id: 'geometry', label: '3 Geometry' },
    ],
    'sigma-ctrl-stage',
    (stage) => setRepresentationStageInternal(stage),
  );
  const ctrlReprPrior = makeSegmentedControl<'on' | 'off'>(
    'Output Prior',
    [
      { id: 'on', label: 'ON' },
      { id: 'off', label: 'OFF' },
    ],
    'sigma-ctrl-prior',
    (choice) => setDisableOutputPriorInternal(choice === 'off'),
  );
  const ctrlReprBasis = makeSegmentedControl<SigmaBasisMode>(
    'Basis',
    [
      { id: 'trajectory', label: 'Traj' },
      { id: 'steering', label: 'Steer' },
      { id: 'vocab_svd', label: 'SVD' },
    ],
    'sigma-ctrl-basis',
    (basis) => setRepresentationBasisInternal(basis),
  );
  panelCtrlRepr.append(ctrlReprStage.root, ctrlReprPrior.root, ctrlReprBasis.root);

  // View 3: Steering (`Subtab | w (CFG) | tau (Score Temp)`)
  const panelCtrlSteering = makeEl('div', 'sigma-view-ctrl-group');
  panelCtrlSteering.dataset.viewControls = 'steering';
  const ctrlSteeringSubtab = makeSegmentedControl<SigmaSteeringSubtab>(
    'Subtab',
    [
      { id: 'cfg', label: 'CFG' },
      { id: 'score_temp', label: 'ST' },
      { id: 'self_cond', label: 'SC' },
      { id: 'sampler', label: 'Sampler' },
    ],
    'sigma-ctrl-subtab',
    (subtab) => setSteeringSubtabInternal(subtab),
  );
  const ctrlSteeringW = makeInPlaceRangeControl(
    'w (CFG)',
    1.0,
    4.0,
    0.05,
    state.steeringW,
    formatSigmaFixed(state.steeringW, 2),
    'sigma-ctrl-w',
    'sigma-ctrl-w-val',
    'CFG guidance scale w',
    (nextW, isDragging) => setSteeringParamsInternal(nextW, state.steeringTau, false, isDragging),
    () => flushPendingSliderRebuilds(true),
  );
  const ctrlSteeringTau = makeInPlaceRangeControl(
    'tau (ST)',
    0.25,
    1.0,
    0.01,
    state.steeringTau,
    formatSigmaFixed(state.steeringTau, 2),
    'sigma-ctrl-tau',
    'sigma-ctrl-tau-val',
    'Score temperature tau',
    (nextTau, isDragging) => setSteeringParamsInternal(state.steeringW, nextTau, false, isDragging),
    () => flushPendingSliderRebuilds(true),
  );
  rangeHandlesToCleanup.push(ctrlSteeringW, ctrlSteeringTau);
  panelCtrlSteering.append(ctrlSteeringSubtab.root, ctrlSteeringW.root, ctrlSteeringTau.root);

  // View 4: Formation (`Axis | Stride S | Source`)
  const panelCtrlFormation = makeEl('div', 'sigma-view-ctrl-group');
  panelCtrlFormation.dataset.viewControls = 'formation';
  const ctrlFormationAxis = makeSegmentedControl<SigmaFormationZAxisMode>(
    'Axis',
    [
      { id: 'trajectory', label: 'Trajectory' },
      { id: 'stability', label: 'Stability' },
    ],
    'sigma-ctrl-axis',
    (axis) => setFormationAxisInternal(axis),
  );
  const ctrlFormationStride = makeInPlaceRangeControl(
    'Stride S',
    1,
    8,
    1,
    state.commitStrideS,
    `S=${state.commitStrideS}`,
    'sigma-ctrl-stride',
    'sigma-ctrl-stride-val',
    'Commit stride S',
    (val) => setCommitStrideInternal(Math.round(val)),
  );
  rangeHandlesToCleanup.push(ctrlFormationStride);
  const ctrlFormationSource = makeSegmentedControl<SigmaTrajectorySource>(
    'Source',
    [
      { id: 'ExactMiniature', label: 'Exact Mini' },
      { id: 'AnalyticPosterior', label: 'A-77 Analytic' },
    ],
    'sigma-ctrl-source',
    (src) => setFormationSourceInternal(src),
  );
  panelCtrlFormation.append(
    ctrlFormationAxis.root,
    ctrlFormationStride.root,
    ctrlFormationSource.root,
  );

  // View 5: Masks (`Mask | Layer | Stride S`)
  const panelCtrlMasks = makeEl('div', 'sigma-view-ctrl-group');
  panelCtrlMasks.dataset.viewControls = 'masks';
  const ctrlMasksKind = makeSegmentedControl<SigmaMaskKind>(
    'Mask',
    [
      { id: 'M1', label: 'M1' },
      { id: 'M2', label: 'M2' },
      { id: 'M3', label: 'M3' },
      { id: 'M3_alt', label: 'M3-alt' },
      { id: 'M4', label: 'M4' },
      { id: 'M5', label: 'M5' },
      { id: 'M_III_A', label: 'M_III_A' },
    ],
    'sigma-ctrl-mask',
    (kind) => setMasksKindInternal(kind),
  );
  const ctrlMasksLayer = makeSegmentedControl<SigmaMasksLayerMode>(
    'Layer',
    [
      { id: 'focus', label: 'L* Focus' },
      { id: 'layer_nl_pruned', label: 'L_N Pruned' },
      { id: 'layer_nl_eager', label: 'L_N Eager' },
    ],
    'sigma-ctrl-mask-layer',
    (lm) => setMasksLayerModeInternal(lm),
  );
  const ctrlMasksStride = makeInPlaceRangeControl(
    'Stride S',
    1,
    8,
    1,
    state.commitStrideS,
    `S=${state.commitStrideS}`,
    'sigma-ctrl-mask-stride',
    'sigma-ctrl-mask-stride-val',
    'Masks commit stride S',
    (val) => setCommitStrideInternal(Math.round(val)),
  );
  rangeHandlesToCleanup.push(ctrlMasksStride);
  panelCtrlMasks.append(ctrlMasksKind.root, ctrlMasksLayer.root, ctrlMasksStride.root);

  // View 6: Spec & KV (`Schedule | Drafter | Scissor a`)
  const panelCtrlSpecKv = makeEl('div', 'sigma-view-ctrl-group');
  panelCtrlSpecKv.dataset.viewControls = 'spec_kv';
  const ctrlSpecSchedule = makeSegmentedControl<SigmaModeCSchedule>(
    'Schedule',
    [
      { id: 'III-A', label: 'III-A (Lazy)' },
      { id: 'III-B', label: 'III-B (Lazy)' },
      { id: 'hf_eager', label: 'HF Eager (k=0)' },
    ],
    'sigma-ctrl-spec-sched',
    (sch) => setSpecScheduleInternal(sch),
  );
  const ctrlSpecDrafter = makeSegmentedControl<SigmaModeCDrafterMode>(
    'Drafter',
    [
      { id: 'paper_lora', label: 'Paper LoRA' },
      { id: 'hf_zero_lora', label: 'HF Zero-LoRA' },
    ],
    'sigma-ctrl-spec-drafter',
    (dr) => setSpecDrafterInternal(dr),
  );
  const ctrlSpecScissor = makeInPlaceRangeControl(
    'Scissor a',
    0,
    8,
    1,
    4,
    'auto',
    'sigma-ctrl-spec-scissor',
    'sigma-ctrl-spec-scissor-val',
    'Mode C mismatch scissor position a',
    (val) => {
      specKvForcedScissorA = Math.max(0, Math.min(8, Math.round(val)));
      ctrlSpecScissor.syncValue(specKvForcedScissorA, `a=${specKvForcedScissorA}`);
      if (state.activeView === 'spec_kv') {
        renderActive2DView();
      }
    },
  );
  rangeHandlesToCleanup.push(ctrlSpecScissor);
  panelCtrlSpecKv.append(ctrlSpecSchedule.root, ctrlSpecDrafter.root, ctrlSpecScissor.root);

  // View 7: Mode D (`Candidate L_cand | SC Passes kappa_fb | Scale`)
  const panelCtrlModeD = makeEl('div', 'sigma-view-ctrl-group');
  panelCtrlModeD.dataset.viewControls = 'mode_d';
  const ctrlModeDLCand = makeSegmentedControl<'8' | '16' | '32'>(
    'Candidate L_cand',
    [
      { id: '8', label: '8 tok' },
      { id: '16', label: '16 tok' },
      { id: '32', label: '32 tok' },
    ],
    'sigma-ctrl-moded-lcand',
    (val) => setModeDLCandInternal(Number.parseInt(val, 10) as SigmaModeDCandidateLen),
  );
  const ctrlModeDKappa = makeSegmentedControl<'2' | '1'>(
    'SC Passes',
    [
      { id: '2', label: 'k_fb=2 (264)' },
      { id: '1', label: 'k_fb=1 (128)' },
    ],
    'sigma-ctrl-moded-kappa',
    (val) => setModeDKappaFbInternal(Number.parseInt(val, 10) as SigmaModeDKappaFb),
  );
  const ctrlModeDScale = makeSegmentedControl<SigmaModeDScaleMode>(
    'Scale',
    [
      { id: 'mini', label: 'Mini' },
      { id: 'prod_65k', label: 'Prod 65k Mirror' },
    ],
    'sigma-ctrl-moded-scale',
    (sm) => setModeDScaleInternal(sm),
  );
  panelCtrlModeD.append(ctrlModeDLCand.root, ctrlModeDKappa.root, ctrlModeDScale.root);

  const viewControlPanels: Readonly<Record<SigmaViewId, HTMLDivElement>> = {
    macro: panelCtrlMacro,
    representation: panelCtrlRepr,
    steering: panelCtrlSteering,
    formation: panelCtrlFormation,
    masks: panelCtrlMasks,
    spec_kv: panelCtrlSpecKv,
    mode_d: panelCtrlModeD,
  };

  for (const panel of Object.values(viewControlPanels)) {
    panel.hidden = true;
    controlsSlot.appendChild(panel);
  }
  controlsBar.append(controlsSlot, controlsRight);
  topbar.append(topbarMain, controlsBar);

  // ---- Workspace: Stage Column (3D + 2D + Bottom Dock) + Research Drawer ----
  const workspace = makeEl('div', 'sigma-workspace');
  workspace.dataset.testid = 'sigma-workspace';

  const stageColumn = makeEl('div', 'sigma-stage-column');

  const stageArea = makeEl('div', 'sigma-stage-area');
  stageArea.dataset.testid = 'sigma-stage-area';

  // ---- 3D Stage (Views 1–4) + Optional View 3 Paired 2D Side Rail ----
  const stage3dRow = makeEl('div', 'sigma-3d-row');
  stage3dRow.dataset.testid = 'sigma-3d-stage';

  const stage3dViewport = makeEl('div', 'sigma-3d-viewport');
  stage3dViewport.dataset.testid = 'sigma-3d-viewport';

  const canvas = makeEl('canvas', 'sigma-webgl-canvas');
  canvas.dataset.testid = 'sigma-webgl-canvas';
  canvas.setAttribute('aria-label', 'NVIDIA Nemotron-Labs-Sigma 3D WebGL2 spatial architecture stage');
  stage3dViewport.appendChild(canvas);

  const glFallbackEl = makeEl('div', 'sigma-webgl-fallback');
  glFallbackEl.dataset.testid = 'sigma-webgl-fallback';
  glFallbackEl.hidden = true;
  stage3dViewport.appendChild(glFallbackEl);

  const spatialOverlay: SigmaSpatialOverlayHandleEx = createSigmaSpatialOverlay(stage3dViewport, {
    showTelemetryCard: true,
    onTelemetryToggle: updateOverlayOnly,
  });

  // Compact view-specific stage interactive pills (bottom-right above camera hint; in-place identity!)
  const stageInteractiveStrip = makeEl('div', 'sigma-stage-action-strip');
  stageInteractiveStrip.dataset.testid = 'sigma-stage-action-strip';
  stageInteractiveStrip.hidden = true;

  // View 1 Ablation Quick Bar (`A-25`) + 1-Click `A-61` X-Ray Precision Tint Toggle
  const macroAblationBar = makeEl('div', 'sigma-stage-pill-row');
  macroAblationBar.hidden = true;
  const btnMacroAblateNL = makeEl('button', 'sigma-stage-pill-btn', 'Zero-Out Layer N_L (A-25)');
  btnMacroAblateNL.type = 'button';
  btnMacroAblateNL.dataset.testid = 'sigma-macro-ablate-btn';
  const btnMacroAblatePrev = makeEl('button', 'sigma-stage-pill-btn', 'Test L_{N-1}');
  btnMacroAblatePrev.type = 'button';
  btnMacroAblatePrev.dataset.testid = 'sigma-macro-ablate-prev-btn';
  const btnMacroXRay = makeEl('button', 'sigma-stage-pill-btn', 'X-Ray Tint (A-61)');
  btnMacroXRay.type = 'button';
  btnMacroXRay.dataset.testid = 'sigma-macro-xray-btn';
  btnMacroXRay.setAttribute('aria-pressed', 'false');
  btnMacroXRay.title =
    'Toggle A-61 1-click FP64/FP32/BF16 precision tint overlay on View 1 Macro spine & KV slab';
  macroAblationBar.append(btnMacroAblateNL, btnMacroAblatePrev, btnMacroXRay);

  // View 2 Stage-1 `A-11` / Stage-3 `A-06` Dual-Path Drag + `A-68` Reg
  const reprInteractiveBar = makeEl('div', 'sigma-stage-pill-row');
  reprInteractiveBar.hidden = true;
  const btnReprA11 = makeEl('button', 'sigma-stage-pill-btn', 'A-11 Scaling Proof');
  btnReprA11.type = 'button';
  btnReprA11.dataset.testid = 'sigma-ctrl-a11-toggle';
  const ctrlA06Drag = makeInPlaceRangeControl(
    'A-06 Drag dz',
    -1.0,
    1.0,
    0.05,
    0,
    '0.00',
    'sigma-ctrl-a06-drag',
    'sigma-ctrl-a06-drag-val',
    'A-06 dual-path 16D latent drag perturbation',
    (val, isDragging) => {
      applyA06DualPathDrag(val, isDragging);
    },
    () => flushPendingSliderRebuilds(true),
  );
  rangeHandlesToCleanup.push(ctrlA06Drag);
  const btnA06Reset = makeEl('button', 'sigma-stage-pill-btn', 'Reset');
  btnA06Reset.type = 'button';
  btnA06Reset.dataset.testid = 'sigma-a06-reset-btn';
  const btnA68Reg = makeEl('button', 'sigma-stage-pill-btn', 'A-68: MS-SUSReg');
  btnA68Reg.type = 'button';
  btnA68Reg.dataset.testid = 'sigma-a68-reg-btn';
  reprInteractiveBar.append(btnReprA11, ctrlA06Drag.root, btnA06Reset, btnA68Reg);

  // View 4 `A-45` Doomed-Slot Lookahead Drag + `A-44` Paradigm Toggle
  const formationInteractiveBar = makeEl('div', 'sigma-stage-pill-row');
  formationInteractiveBar.hidden = true;
  const ctrlA45Drag = makeInPlaceRangeControl(
    'A-45 Slot',
    -1.0,
    1.0,
    0.05,
    0,
    '0.00',
    'sigma-ctrl-a45-drag',
    'sigma-ctrl-a45-drag-val',
    'A-45 doomed trailing-slot lookahead drag perturbation',
    (val, isDragging) => {
      applyA45DoomedSlotDrag(val, isDragging);
    },
    () => flushPendingSliderRebuilds(true),
  );
  rangeHandlesToCleanup.push(ctrlA45Drag);
  const btnA45Reset = makeEl('button', 'sigma-stage-pill-btn', 'Reset');
  btnA45Reset.type = 'button';
  btnA45Reset.dataset.testid = 'sigma-a45-reset-btn';
  const btnA44Compare = makeEl('button', 'sigma-stage-pill-btn', 'A-44 3-Paradigm');
  btnA44Compare.type = 'button';
  btnA44Compare.dataset.testid = 'sigma-a44-compare-btn';
  formationInteractiveBar.append(ctrlA45Drag.root, btnA45Reset, btnA44Compare);

  stageInteractiveStrip.append(macroAblationBar, reprInteractiveBar, formationInteractiveBar);

  const cameraHintEl = makeEl(
    'div',
    'sigma-camera-hint',
    'Drag: orbit · Shift+Drag: pan · Scroll: zoom · Dbl-click: reset',
  );
  cameraHintEl.dataset.testid = 'sigma-camera-hint';
  stage3dViewport.appendChild(cameraHintEl);

  // View 3 Paired Compact 2D Side Rail (`A-16` Coplanar Disk + `A-37` Unit-Power Quadrant)
  const view3Rail = makeEl('aside', 'sigma-view3-rail');
  view3Rail.dataset.testid = 'sigma-view3-rail';
  view3Rail.setAttribute('aria-label', 'View 3 paired 2D steering disk and unit-power quadrant');
  view3Rail.hidden = true;

  const view3SamplerRow = makeEl('div', 'sigma-view3-sampler-bar');
  const ctrlView3Sampler = makeSegmentedControl<SigmaSamplerKind>(
    'Sampler',
    [
      { id: 'U1_ddpm', label: 'U1 DDPM' },
      { id: 'U2_ddim', label: 'U2 DDIM' },
      { id: 'U3_phased_dmd', label: 'U3 DMD' },
    ],
    'sigma-ctrl-sampler',
    (sampler) => setSteeringSamplerInternal(sampler),
  );
  const ctrlView3CrnSteps = makeSegmentedControl<'6' | '16' | '32'>(
    'CRN Steps',
    [
      { id: '6', label: '6' },
      { id: '16', label: '16' },
      { id: '32', label: '32' },
    ],
    'sigma-ctrl-crn-steps',
    (val) => setSteeringCrnStepsInternal(Number.parseInt(val, 10) as SigmaSteeringCrnStepsPreset),
  );
  ctrlView3CrnSteps.root.dataset.testid = 'sigma-ctrl-crn-steps';
  view3SamplerRow.append(ctrlView3Sampler.root, ctrlView3CrnSteps.root);

  const view3DiskHost = makeEl('div', 'sigma-view3-panel-slot');
  view3DiskHost.dataset.testid = 'sigma-view3-a16-host';
  const view3QuadHost = makeEl('div', 'sigma-view3-panel-slot');
  view3QuadHost.dataset.testid = 'sigma-view3-a37-host';
  view3Rail.append(view3SamplerRow, view3DiskHost, view3QuadHost);

  stage3dRow.append(stage3dViewport, stageInteractiveStrip, view3Rail);

  // ---- Native-2D Stage (Views 5–7; WebGL2 hidden & RAF idle) ----
  const stage2dHost = makeEl('div', 'sigma-2d-stage');
  stage2dHost.dataset.testid = 'sigma-2d-stage';
  stage2dHost.hidden = true;

  stageArea.append(stage3dRow, stage2dHost);

  // ---- Compact Bottom-Above-Dock `A-76` 20-Beat Guided Tour Banner ----
  const tourBanner = makeEl('section', 'sigma-tour-banner');
  tourBanner.dataset.testid = 'sigma-tour-banner';
  tourBanner.setAttribute('role', 'region');
  tourBanner.setAttribute('aria-label', 'A-76 20-Beat Guided Tour');
  tourBanner.hidden = true;

  const tourProgressTrack = makeEl('div', 'sigma-tour-progress');
  const tourProgressFill = makeEl('div', 'sigma-tour-progress-fill');
  tourProgressFill.style.width = '5%';
  tourProgressTrack.appendChild(tourProgressFill);

  const tourInner = makeEl('div', 'sigma-tour-inner');

  const tourHeader = makeEl('div', 'sigma-tour-header');
  const tourMeta = makeEl('div', 'sigma-tour-meta');
  const tourBeatPill = makeEl('span', 'sigma-tour-beat-pill', 'Beat 1 / 20');
  tourBeatPill.dataset.testid = 'sigma-tour-beat-counter';
  const tourActTitleEl = makeEl('span', 'sigma-tour-act-title', SIGMA_TOUR_ACTS[0]!.title);
  tourActTitleEl.dataset.testid = 'sigma-tour-act-title';
  tourMeta.append(tourBeatPill, tourActTitleEl);

  const tourActsBar = makeEl('div', 'sigma-tour-acts');
  tourActsBar.setAttribute('role', 'group');
  tourActsBar.setAttribute('aria-label', 'Guided Tour Acts');
  tourActsBar.dataset.testid = 'sigma-tour-acts';
  const tourActButtons = new Map<SigmaTourActId, HTMLButtonElement>();
  const tourActRemovers: Array<() => void> = [];
  for (let i = 0; i < SIGMA_TOUR_ACTS.length; i += 1) {
    const act = SIGMA_TOUR_ACTS[i]!;
    const actBtn = makeEl('button', 'sigma-tour-act-btn', act.shortTitle);
    actBtn.type = 'button';
    actBtn.dataset.actId = act.id;
    actBtn.dataset.testid = `sigma-tour-act-${act.id}`;
    actBtn.title = sanitizeUiText(`${act.title} (Beats ${act.firstBeatIndex + 1}-${act.lastBeatIndex + 1})`);
    actBtn.setAttribute('aria-pressed', 'false');
    const onActClick = (): void => {
      goToTourActInternal(act.id);
    };
    actBtn.addEventListener('click', onActClick);
    tourActRemovers.push(() => actBtn.removeEventListener('click', onActClick));
    tourActButtons.set(act.id, actBtn);
    tourActsBar.appendChild(actBtn);
  }

  const tourNav = makeEl('div', 'sigma-tour-nav');
  const tourPrevBtn = makeEl('button', 'sigma-tour-nav-btn', 'Prev');
  tourPrevBtn.type = 'button';
  tourPrevBtn.dataset.testid = 'sigma-tour-prev-btn';
  tourPrevBtn.setAttribute('aria-label', 'Previous tour beat');

  const tourNextBtn = makeEl('button', 'sigma-tour-nav-btn sigma-tour-nav-btn--primary', 'Next');
  tourNextBtn.type = 'button';
  tourNextBtn.dataset.testid = 'sigma-tour-next-btn';
  tourNextBtn.setAttribute('aria-label', 'Next tour beat');

  const tourExitBtn = makeEl('button', 'sigma-tour-nav-btn sigma-tour-nav-btn--exit', 'Exit Tour');
  tourExitBtn.type = 'button';
  tourExitBtn.dataset.testid = 'sigma-tour-exit-btn';
  tourExitBtn.setAttribute('aria-label', 'Exit Guided Tour and restore Free-Explore');

  tourNav.append(tourPrevBtn, tourNextBtn, tourExitBtn);
  tourHeader.append(tourMeta, tourActsBar, tourNav);

  const tourBody = makeEl('div', 'sigma-tour-body');
  const tourCopy = makeEl('div', 'sigma-tour-copy');
  const tourHeadline = makeEl('div', 'sigma-tour-headline');
  const tourTitleEl = makeEl('h3', 'sigma-tour-title', '');
  tourTitleEl.dataset.testid = 'sigma-tour-title';
  const tourFocusBadgeEl = makeEl('span', 'sigma-tour-focus-badge', '');
  tourFocusBadgeEl.dataset.testid = 'sigma-tour-focus-badge';
  tourHeadline.append(tourTitleEl, tourFocusBadgeEl);

  const tourNarrationEl = makeEl('p', 'sigma-tour-narration', '');
  tourNarrationEl.dataset.testid = 'sigma-tour-narration';
  tourCopy.append(tourHeadline, tourNarrationEl);

  const tourTakeawayBox = makeEl('div', 'sigma-tour-takeaway');
  const tourTakeawayLabel = makeEl('span', 'sigma-tour-takeaway-label', 'Key Takeaway');
  const tourTakeawayTextEl = makeEl('p', 'sigma-tour-takeaway-text', '');
  tourTakeawayTextEl.dataset.testid = 'sigma-tour-takeaway';
  const tourHandoffChipEl = makeEl('div', 'sigma-tour-handoff-chip', '');
  tourHandoffChipEl.dataset.testid = 'sigma-tour-handoff-chip';
  tourHandoffChipEl.hidden = true;
  tourTakeawayBox.append(tourTakeawayLabel, tourTakeawayTextEl, tourHandoffChipEl);

  tourBody.append(tourCopy, tourTakeawayBox);
  tourInner.append(tourHeader, tourBody);
  tourBanner.append(tourProgressTrack, tourInner);

  // ---- Bottom 3-Clock Timeline Dock Host (`A-72` + `A-73`) ----
  const dockHost = makeEl('div', 'sigma-dock-host');
  stageColumn.append(stageArea, tourBanner, dockHost);

  workspace.appendChild(stageColumn);
  shell.append(topbar, workspace);
  host.appendChild(shell);

  // --------------------------------------------------------------------------
  // 4.3 WebGL2 5-Pass Engine & Dual-Hash Atlas Upload Tracker
  // --------------------------------------------------------------------------
  let glBundle: GlPassesBundle | null = null;
  let glErrorCount = 0;
  let sceneDirtyForGl = true;
  let lastSortedEye: Vec3 | null = null;
  let hasRendered3DFrame = false;
  let currentScene3D: SigmaSpatialScene | null = null;
  let cameraPose: CameraPose | null = null;
  let cameraSnapshot: CameraSnapshot | null = null;

  const atlasTracker = createAtlasUploadTracker();
  const settledWaiters: Array<() => void> = [];

  let active2DHandle: SigmaCharts2DRenderHandle | null = null;
  let activeView3DiskHandle: SigmaCharts2DRenderHandle | null = null;
  let activeView3QuadHandle: SigmaCharts2DRenderHandle | null = null;

  function flushSettledWaiters(): void {
    while (settledWaiters.length > 0) {
      const resolve = settledWaiters.shift();
      if (resolve) resolve();
    }
  }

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
      glFallbackEl.hidden = true;
      drainGlErrors();
    } catch (err) {
      glBundle = null;
      glFallbackEl.hidden = false;
      glFallbackEl.textContent = sanitizeUiText(
        err instanceof Error
          ? `WebGL2 context unavailable: ${err.message}`
          : 'WebGL2 context unavailable.',
      );
    }
  }

  initWebGl();

  const onContextLost = (ev: Event): void => {
    ev.preventDefault();
    stopPlayback(true);
    cancelCameraFlight();
    scheduler.stop();
    if (glBundle) {
      delete glBundle.glass;
      delete glBundle.floor;
      glBundle.device.markLost(true);
    }
    atlasTracker.reset();
    glFallbackEl.hidden = false;
    glFallbackEl.textContent = 'WebGL2 context lost — awaiting restoration.';
  };

  const onContextRestored = (): void => {
    if (!glBundle) {
      initWebGl();
    } else {
      delete glBundle.glass;
      delete glBundle.floor;
      glBundle.device.markLost(false);
      glBundle.solids.init();
      glBundle.lines.init();
      glBundle.ribbons.init();
      glBundle.flatFlow.init();
      glBundle.sheets.init();
      atlasTracker.reset();
      lastSortedEye = null;
      sceneDirtyForGl = true;
      glFallbackEl.hidden = true;
      drainGlErrors();
    }
    if (isSigmaSpatial3DView(state.activeView)) {
      scheduler.requestFrame();
    }
  };

  canvas.addEventListener('webglcontextlost', onContextLost);
  canvas.addEventListener('webglcontextrestored', onContextRestored);

  // --------------------------------------------------------------------------
  // 4.4 Idle-RAF Scheduler (`rafActive === false` at rest & on Views 5–7)
  // --------------------------------------------------------------------------
  const scheduler = createIdleRafScheduler({
    onFrame(_nowMs, dtMs) {
      if (destroyed || !isSigmaSpatial3DView(state.activeView)) {
        scheduler.stop();
        flushSettledWaiters();
        return;
      }

      // Advance optional camera fly interpolation
      if (activeCameraFly !== null) {
        activeCameraFly.elapsedMs += dtMs;
        const tRaw =
          activeCameraFly.durationMs > 0
            ? Math.min(1, activeCameraFly.elapsedMs / activeCameraFly.durationMs)
            : 1;
        const smoothT = tRaw * tRaw * (3 - 2 * tRaw);
        cameraPose = interpolateCameraPose(activeCameraFly.from, activeCameraFly.to, smoothT);
        if (tRaw >= 1) {
          cameraPose = cloneCameraPose(activeCameraFly.to);
          cancelCameraFlight();
        }
      }

      // Advance optional continuous playback stepping
      if (isPlaying && !state.tourActive && !state.modeDRunning && !modeARunning) {
        playbackAccumMs += dtMs;
        const intervalMs = playbackDwellActive ? LOOP_END_DWELL_MS : PLAYBACK_STEP_INTERVAL_MS;
        if (playbackAccumMs >= intervalMs) {
          playbackAccumMs = 0;
          tickPlaybackStep(true);
        }
      }

      // Flush at most one coalesced View 3 A-16 disk drag or pointer range slider scene rebuild per animation frame
      if (pendingSteeringDragRebuild) {
        pendingSteeringDragRebuild = false;
        flushSteeringDragRebuild();
      }
      flushPendingSliderRebuilds(false);

      render3DFrameNow();
      hasRendered3DFrame = true;

      if (!scheduler.isActive() || scheduler.getContinuousReasons().length === 0) {
        // Resolve settled waiters on next microtask once scheduler settles to idle
        Promise.resolve().then(() => {
          if (!scheduler.isActive()) {
            flushSettledWaiters();
          }
        });
      }
    },
  });

  // --------------------------------------------------------------------------
  // 4.5 Timeline Dock (`A-72`/`A-73`) & Slim Research Drawer (`Tier 1 + SIGMA6`)
  // --------------------------------------------------------------------------
  const dockHandle: SigmaTimelineDockHandleEx = createSigmaTimelineDock(dockHost, {
    onScrubWindow(winIdx) {
      scrubWindowInternal(winIdx);
    },
    onScrubStep(stepIdx) {
      scrubStepInternal(stepIdx);
    },
    onStepBack() {
      stepBackInternal();
    },
    onStepForward() {
      stepForwardInternal();
    },
    onTogglePlay() {
      togglePlaybackInternal();
    },
    onToggleLoop(nextLoop) {
      setPlaybackLoopInternal(nextLoop);
    },
    onForkBranch(label) {
      forkActiveBranchInternal(label);
    },
    onSwitchBranch(branchId) {
      switchBranchInternal(branchId);
    },
    onEvictBranch(branchId) {
      evictBranchInternal(branchId);
    },
    onResetSession() {
      resetSessionInternal();
    },
    onResolveMidSessionSwitch(resolution) {
      resolvePendingMidSessionSwitch(resolution);
    },
    onDismissMidSessionSwitch() {
      pendingMidSessionSwitch = null;
      midSessionGuardNotice = null;
      syncDock();
    },
  });

  const drawerHandle: SigmaResearchDrawerHandleEx = createSigmaResearchDrawer(
    stageArea,
    {
      onToggleOpen(open) {
        openDrawerInternal(open);
      },
      onSelectTab(tab) {
        setDrawerTabInternal(tab);
      },
      onFilterLedgerGroup(group) {
        drawerLedgerFilter = group;
        syncDrawer();
      },
      onSelectLawfulProbe(probeId) {
        drawerActiveProbe = probeId;
        syncDrawer();
      },
      onRunFaultBreaker(faultId, comparison) {
        if (state.tourActive) return;
        const comp = comparison ?? getActiveSession().runFaultBreakerComparison(faultId);
        drawerActiveFaultId = faultId;
        const branch = session.getActiveBranch();
        faultOwner = { branch, revision: branch.revision };
        drawerFaultComparison = comp;
        syncDrawer();
      },
      onClearFaultComparison() {
        if (state.tourActive) return;
        drawerActiveFaultId = null;
        drawerFaultComparison = null;
        faultOwner = null;
        syncDrawer();
      },
      onSelectExecutionPreset(_preset, policy) {
        if (state.tourActive) return;
        applyPolicySwitchInternal(policy);
      },
      onSelectSchedulePreset(presetId) {
        drawerSchedulePresetId = presetId;
        syncDrawer();
      },
      onToggleXRayPrecisionTint(enabled) {
        if (state.tourActive) return;
        setXRayPrecisionTintInternal(Boolean(enabled));
      },
    },
    {
      getSession: () => getActiveSession(),
      triggerElement: drawerToggleBtn,
      polishPlugin: opts.polishPlugin,
      getActiveScene: () => currentScene3D,
    },
  );

  drawerHandle.root.id = 'sigma-research-drawer';

  // --------------------------------------------------------------------------
  // 4.6 Camera & Viewport Metrics Helpers
  // --------------------------------------------------------------------------
  function read3DViewportMetrics(): ViewportMetrics {
    const rect = stage3dViewport.getBoundingClientRect();
    const w = rect.width > 0 ? rect.width : stage3dViewport.clientWidth || host.clientWidth || 1280;
    const h = rect.height > 0 ? rect.height : stage3dViewport.clientHeight || host.clientHeight || 760;
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    return makeViewportMetrics(rect.left, rect.top, w, h, dpr, 0, 0);
  }

  function fitCameraToScenePreset(scene: SigmaSpatialScene): CameraPose {
    const metrics = read3DViewportMetrics();
    const preset = scene.cameraPreset;
    const fitted = fitOpBoundsCamera(preset.bounds, metrics, {
      azimuthDeg: preset.azimuthDeg,
      elevationDeg: preset.elevationDeg,
      topInsetPx: Math.min(14, metrics.innerHeight * 0.03),
      bottomInsetPx: Math.min(88, metrics.innerHeight * 0.15),
      leftInsetPx: Math.min(18, metrics.innerWidth * 0.04),
      rightInsetPx: Math.min(18, metrics.innerWidth * 0.04),
      fillFraction: 0.84,
    });
    const distScale =
      Number.isFinite(preset.distanceScale) && preset.distanceScale > 0
        ? preset.distanceScale
        : 1.0;
    const scaledDistance = clamp(fitted.distance * distScale, MIN_CAMERA_DISTANCE, MAX_CAMERA_DISTANCE);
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

  function cancelCameraFlight(): void {
    activeCameraFly = null;
    scheduler.setContinuousReason('camera_fly', false);
  }

  function isCameraPoseApproxEqual(a: CameraPose, b: CameraPose, eps = 1e-5): boolean {
    return (
      Math.abs(a.azimuthDeg - b.azimuthDeg) <= eps &&
      Math.abs(a.elevationDeg - b.elevationDeg) <= eps &&
      Math.abs(a.distance - b.distance) <= eps &&
      Math.abs(a.fovDeg - b.fovDeg) <= eps &&
      Math.abs(a.target[0] - b.target[0]) <= eps &&
      Math.abs(a.target[1] - b.target[1]) <= eps &&
      Math.abs(a.target[2] - b.target[2]) <= eps
    );
  }

  function flyCameraToPose(targetPose: CameraPose): void {
    if (cameraPose !== null && isCameraPoseApproxEqual(cameraPose, targetPose)) {
      cancelCameraFlight();
      return;
    }
    if (cameraPose === null || isReducedMotionPreferred()) {
      cancelCameraFlight();
      cameraPose = cloneCameraPose(targetPose);
      scheduler.requestFrame();
      return;
    }
    activeCameraFly = {
      from: cloneCameraPose(cameraPose),
      to: cloneCameraPose(targetPose),
      elapsedMs: 0,
      durationMs: CAMERA_FLY_DURATION_MS,
    };
    scheduler.setContinuousReason('camera_fly', true);
  }

  function collectOverlayAvoidRects(metrics: ViewportMetrics): OverlayRect[] {
    const rects: OverlayRect[] = [];
    const ox = metrics.hostOriginX;
    const oy = metrics.hostOriginY;

    const pushElementRect = (el: HTMLElement | null): void => {
      if (!el || el.hidden) return;
      const r = el.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      rects.push({
        x0: r.left - ox,
        y0: r.top - oy,
        x1: r.right - ox,
        y1: r.bottom - oy,
      });
    };

    pushElementRect(stageInteractiveStrip);
    pushElementRect(cameraHintEl);
    const drawerRect = drawerHandle.getBoundingRect(ox, oy);
    if (drawerRect) {
      rects.push(drawerRect);
    }
    return rects;
  }

  // --------------------------------------------------------------------------
  // 4.7 3D Scene Building, 5-Pass Draw & View 3 Paired 2D Rail
  // --------------------------------------------------------------------------
  function buildActive3DScene(): SigmaSpatialScene {
    const viewId = state.activeView as SigmaSpatial3DViewId;
    const activeSession = inspectionSession();
    const branch = activeSession.getActiveBranch();
    const numLayers = activeSession.getWeightsForScale(branch.modelScale).config.numHiddenLayers;

    switch (viewId) {
      case 'macro': {
        const clampedFocus = Math.max(1, Math.min(numLayers - 2, Math.trunc(macroFocusLayerIndex)));
        const clampedAblate =
          macroAblateLayerIndex !== null
            ? Math.max(1, Math.min(numLayers, Math.trunc(macroAblateLayerIndex)))
            : null;
        return buildSigmaSpatialScene('macro', activeSession, {
          focusLayerIndex: clampedFocus,
          ablateLayerIndex: clampedAblate,
          openingBeatMorph: macroOpeningBeatMorph,
          showXRayPrecisionTint: macroShowXRayTint,
          branchId: branch.branchId,
        });
      }
      case 'representation': {
        const owner = session.getActiveBranch();
        if (drilldown && (drilldown.owner !== owner || drilldown.revision !== owner.revision)) drilldown = null;
        const activeDraw = state.tourActive ? null : drilldown;
        const hasDrag = Math.abs(a06DragAmount) > 1e-4;
        const dragDeltaZ = hasDrag
          ? buildDeterministicLatentPerturbation(a06DragAmount * 0.65, lockedRepresentationBasis)
          : undefined;
        return buildSigmaSpatialScene('representation', activeSession, {
          stage: state.representationStage,
          modeDDraw: activeDraw?.draw, candidateId: activeDraw?.candidateId,
          inspectionStep: branch.lastCoord.stepIndex,
          basisMode: state.representationBasisMode,
          ...(representationSlotIndex !== undefined ? { slotIndex: representationSlotIndex } : {}),
          ...(hasDrag && lockedRepresentationBasis !== null
            ? { lockedBasis: lockedRepresentationBasis }
            : {}),
          ...(dragDeltaZ !== undefined ? { dragDeltaZ } : {}),
          showA11Proof: state.representationShowA11,
          a11ScaleC: state.representationShowA11 ? 2.5 : 1.0,
          progressiveK: DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.progressiveK,
          a68RegKind: state.representationA68Reg,
          topKFocus: DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.topKFocus,
          branchId: branch.branchId,
        });
      }
      case 'steering':
        return buildSigmaSpatialScene('steering', activeSession, {
          subtab: state.steeringSubtab,
          w: state.steeringW,
          tau: state.steeringTau,
          samplerKind: state.steeringSampler,
          crnSamplerSteps: steeringCrnSteps,
          branchId: branch.branchId,
        });
      case 'formation': {
        const cfg = activeSession.getWeightsForScale(branch.modelScale).config;
        const hasDoomedSlots = state.commitStrideS < cfg.blockSize;
        const hasDrag = hasDoomedSlots && Math.abs(a45DragAmount) > 1e-4;
        const doomedSlot = Math.min(cfg.blockSize - 1, Math.max(0, state.commitStrideS));
        const dragDeltaZ = hasDrag
          ? buildDeterministicLatentPerturbation(a45DragAmount * 0.75, null)
          : undefined;
        return buildSigmaSpatialScene('formation', activeSession, {
          zAxisMode: state.formationAxis,
          commitStrideS: state.commitStrideS,
          source: state.formationSource,
          draggedSlotIndex: hasDrag ? doomedSlot : null,
          ...(dragDeltaZ !== undefined ? { dragDeltaZ } : {}),
          showParadigmCompare: formationShowParadigmCompare,
          topKBraids: DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.topKBraids,
          branchId: branch.branchId,
        });
      }
    }
  }

  function destroyView3SidePanels(): void {
    pendingSteeringDragRebuild = false;
    lastView3QuadKey = null;
    if (activeView3DiskHandle) {
      activeView3DiskHandle.destroy();
      activeView3DiskHandle = null;
    }
    if (activeView3QuadHandle) {
      activeView3QuadHandle.destroy();
      activeView3QuadHandle = null;
    }
  }

  function buildView3QuadKey(
    weightHash: string,
    quadCtx: ReturnType<typeof extractUnitPowerQuadrant2DContext>,
    grid: SigmaTimeGridKind,
    tourActive: boolean,
  ): string {
    return [
      weightHash,
      quadCtx.modelScale ?? state.modelScale,
      quadCtx.samplerKind,
      grid,
      quadCtx.steps ?? 8,
      quadCtx.gammaBounds[0],
      quadCtx.gammaBounds[1],
      quadCtx.gammaT,
      quadCtx.gammaS,
      quadCtx.scoreTemp.toFixed(6),
      quadCtx.latentDim ?? 16,
      tourActive ? '1' : '0',
    ].join('|');
  }

  function flushSteeringDragRebuild(): void {
    if (destroyed || state.activeView !== 'steering') return;
    const prevSelected = state.selectedPick;
    lastHoverKey = '';
    canvas.style.cursor = '';
    currentScene3D = buildActive3DScene();
    const nextSelected = redecodeSurvivingPick(prevSelected, currentScene3D);
    if (state.hoverPick !== null || nextSelected !== state.selectedPick) {
      state = Object.freeze({ ...state, hoverPick: null, selectedPick: nextSelected });
    }
    sceneDirtyForGl = true;
    lastSortedEye = null;
    renderView3PairedPanels(true);
    ctrlSteeringW.syncValue(state.steeringW, formatSigmaFixed(state.steeringW, 2), state.tourActive);
    ctrlSteeringTau.syncValue(state.steeringTau, formatSigmaFixed(state.steeringTau, 2), state.tourActive);
    if (state.drawerOpen && state.drawerTab === 'polish') {
      syncDrawer();
    }
  }

  function finishSteeringDiskDrag(): void {
    if (destroyed || state.activeView !== 'steering') {
      pendingSteeringDragRebuild = false;
      return;
    }
    if (pendingSteeringDragRebuild) {
      pendingSteeringDragRebuild = false;
      flushSteeringDragRebuild();
      scheduler.requestFrame();
    }
    if (state.drawerOpen) {
      syncDrawer();
    }
  }

  function flushPendingSliderRebuilds(requestFollowupFrame: boolean): void {
    if (destroyed) {
      pendingSteeringSliderRebuild = false;
      pendingA06SliderRebuild = false;
      pendingA45SliderRebuild = false;
      return;
    }
    let rebuilt = false;
    if (pendingSteeringSliderRebuild) {
      pendingSteeringSliderRebuild = false;
      if (state.activeView === 'steering') {
        const prevSelected = state.selectedPick;
        lastHoverKey = '';
        canvas.style.cursor = '';
        currentScene3D = buildActive3DScene();
        const nextSelected = redecodeSurvivingPick(prevSelected, currentScene3D);
        if (state.hoverPick !== null || nextSelected !== state.selectedPick) {
          state = Object.freeze({ ...state, hoverPick: null, selectedPick: nextSelected });
        }
        sceneDirtyForGl = true;
        lastSortedEye = null;
        renderView3PairedPanels(false);
        syncHeaderControlsInPlace();
        syncDock();
        if (state.drawerOpen) {
          syncDrawer();
        }
        rebuilt = true;
      }
    }
    if (pendingA06SliderRebuild) {
      pendingA06SliderRebuild = false;
      if (state.activeView === 'representation') {
        const prevSelected = state.selectedPick;
        lastHoverKey = '';
        canvas.style.cursor = '';
        currentScene3D = buildActive3DScene();
        const nextSelected = redecodeSurvivingPick(prevSelected, currentScene3D);
        if (state.hoverPick !== null || nextSelected !== state.selectedPick) {
          state = Object.freeze({ ...state, hoverPick: null, selectedPick: nextSelected });
        }
        sceneDirtyForGl = true;
        lastSortedEye = null;
        if (
          currentScene3D.viewData.kind === 'representation' &&
          Math.abs(a06DragAmount) <= 1e-4
        ) {
          lockedRepresentationBasis = currentScene3D.viewData.basis;
        }
        syncHeaderControlsInPlace();
        syncStageInteractiveStrip();
        syncDock();
        if (state.drawerOpen) {
          syncDrawer();
        }
        rebuilt = true;
      }
    }
    if (pendingA45SliderRebuild) {
      pendingA45SliderRebuild = false;
      if (state.activeView === 'formation') {
        const prevSelected = state.selectedPick;
        lastHoverKey = '';
        canvas.style.cursor = '';
        currentScene3D = buildActive3DScene();
        const nextSelected = redecodeSurvivingPick(prevSelected, currentScene3D);
        if (state.hoverPick !== null || nextSelected !== state.selectedPick) {
          state = Object.freeze({ ...state, hoverPick: null, selectedPick: nextSelected });
        }
        sceneDirtyForGl = true;
        lastSortedEye = null;
        syncHeaderControlsInPlace();
        syncStageInteractiveStrip();
        syncDock();
        if (state.drawerOpen) {
          syncDrawer();
        }
        rebuilt = true;
      }
    }
    if (rebuilt && requestFollowupFrame) {
      scheduler.requestFrame();
    }
  }

  function renderView3PairedPanels(skipDiskWhileDragging = false): void {
    if (state.activeView !== 'steering' || !currentScene3D || currentScene3D.viewData.kind !== 'steering') {
      view3Rail.hidden = true;
      destroyView3SidePanels();
      return;
    }
    view3Rail.hidden = false;
    ctrlView3Sampler.syncActive(state.steeringSampler, state.tourActive);
    ctrlView3CrnSteps.syncActive(
      String(steeringCrnSteps) as '6' | '16' | '32',
      state.tourActive,
    );

    if (!skipDiskWhileDragging) {
      const diskCtx = extractSteeringDisk2DContext(currentScene3D);
      if (diskCtx) {
        activeView3DiskHandle = renderView3SteeringDisk2D(
          view3DiskHost,
          { ...diskCtx, readOnly: state.tourActive, lastInversion: steeringLastInversion },
          {
            onSteeringDrag(nextW, nextTau, inv) {
              if (state.tourActive) return;
              steeringLastInversion = inv;
              setSteeringParamsInternal(nextW, nextTau, true);
            },
            onSteeringDragEnd() {
              finishSteeringDiskDrag();
            },
            onBoundaryClampNotice(notice) {
              if (state.tourActive) return;
              if (notice === null) {
                steeringLastInversion = null;
              }
            },
          },
        );
      }
    }

    const activeSession = getActiveSession();
    const activeBranch = activeSession.getActiveBranch();
    const activeWeights = activeSession.getWeightsForScale(activeBranch.modelScale);
    const quadCtx = extractUnitPowerQuadrant2DContext(activeSession, state, currentScene3D);
    const nextQuadKey = buildView3QuadKey(
      activeWeights.weightHash,
      quadCtx,
      steeringTimeGrid,
      state.tourActive,
    );
    if (activeView3QuadHandle === null || lastView3QuadKey !== nextQuadKey) {
      lastView3QuadKey = nextQuadKey;
      activeView3QuadHandle = renderView3UnitPowerQuadrant2D(
        view3QuadHost,
        { ...quadCtx, readOnly: state.tourActive, timeGridKind: steeringTimeGrid },
        {
          onSelectTimeGrid(grid) {
            if (state.tourActive) return;
            steeringTimeGrid = grid;
            lastView3QuadKey = buildView3QuadKey(
              activeWeights.weightHash,
              quadCtx,
              steeringTimeGrid,
              state.tourActive,
            );
          },
          onSelectSampler(sampler) {
            if (state.tourActive) return;
            setSteeringSamplerInternal(sampler);
          },
        },
      );
    }
  }

  function uploadAndDraw3DScene(snapshot: CameraSnapshot, metrics: ViewportMetrics): void {
    if (!glBundle || glBundle.device.isLost || !currentScene3D) return;
    const { device, solids, lines, ribbons, flatFlow, sheets } = glBundle;
    const gl = device.gl;
    const scene = currentScene3D;

    if (sceneDirtyForGl) {
      if (scene.glass?.length) {
        glBundle.glass ??= new GlassManifoldPass(gl);
        glBundle.glass.upload(scene.glass);
      }
      solids.upload(scene.solids, scene.solidCount);
      lines.upload(scene.lines, scene.lineCount);
      ribbons.upload(scene.ribbons, scene.ribbonCount);
      sheets.upload(scene.sheets, scene.sheetCount, scene.sheetBasis, scene.sheetReveal);

      const atlasKey = scene.atlas.data.byteLength > 0
        ? [scene.atlasContentKey, scene.coord.windowIndex, scene.coord.stepIndex].join(':') : null;
      if (atlasTracker.shouldUpload(atlasKey)) {
        sheets.uploadValueAtlas(scene.atlas.width, scene.atlas.height, scene.atlas.data);
        atlasTracker.recordUpload(atlasKey);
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
    device.beginFrame(fb, CLEAR_RGBA);

    // Opaque surfaces write depth after the floor. The glass respects those writes.
    if (scene.floor) {
      glBundle.floor ??= new StudioFloorPass(gl);
      glBundle.floor.draw(snapshot, scene.floor);
    }
    solids.draw(snapshot.viewProj);
    sheets.draw(snapshot.viewProj);
    lines.draw(snapshot.viewProj, fb.vpWidth, fb.vpHeight, metrics.dpr, snapshot.eye);
    ribbons.draw(snapshot.viewProj);
    flatFlow.draw(snapshot.viewProj, -1);
    if (scene.glass?.length) glBundle.glass?.draw(snapshot);

    device.endFrame(fb);
    drainGlErrors();
  }

  function updateOverlayOnly(): void {
    if (!currentScene3D || !cameraSnapshot) return;
    const avoidRects = collectOverlayAvoidRects(cameraSnapshot.metrics);
    spatialOverlay.update({
      scene: currentScene3D,
      snapshot: cameraSnapshot,
      hoveredPick: state.hoverPick,
      selectedPick: state.selectedPick,
      topInsetPx: 10,
      bottomInsetPx: 12,
      avoidRects,
      showCellNumbers: true,
    });
  }

  function render3DFrameNow(): void {
    if (!currentScene3D || !isSigmaSpatial3DView(state.activeView)) return;
    const metrics = read3DViewportMetrics();
    if (cameraPose === null) {
      cameraPose = fitCameraToScenePreset(currentScene3D);
    }
    const snapshot = buildCameraSnapshot(cameraPose, currentScene3D.bounds, metrics);
    cameraSnapshot = snapshot;

    uploadAndDraw3DScene(snapshot, metrics);
    updateOverlayOnly();
  }

  let lastHoverKey = '';
  function clearScenePicks(): void {
    lastHoverKey = '';
    canvas.style.cursor = '';
    if (state.hoverPick || state.selectedPick) {
      state = Object.freeze({ ...state, hoverPick: null, selectedPick: null });
    }
  }

  function redecodeSurvivingPick(
    prev: SigmaPickIdentity | null,
    scene: SigmaSpatialScene,
  ): SigmaPickIdentity | null {
    return redecodeSigmaSurvivingPick(prev, scene);
  }

  function rebuild3DView(
    refitCamera: boolean,
    skipView3DiskWhileDragging = false,
    precomputedScene?: SigmaSpatialScene | null,
    requestNextFrame = true,
  ): void {
    if (!isSigmaSpatial3DView(state.activeView)) return;
    pendingSteeringDragRebuild = false;
    pendingSteeringSliderRebuild = false;
    pendingA06SliderRebuild = false;
    pendingA45SliderRebuild = false;
    stage2dHost.hidden = true;
    stage3dRow.hidden = false;

    if (active2DHandle) {
      active2DHandle.destroy();
      active2DHandle = null;
    }

    // Show View 3 right rail BEFORE measuring viewport so camera centers cleanly inside left 3D stage!
    view3Rail.hidden = state.activeView !== 'steering';

    const prevSelected = state.selectedPick;
    lastHoverKey = '';
    canvas.style.cursor = '';
    currentScene3D = precomputedScene ?? buildActive3DScene();
    const nextSelected = redecodeSurvivingPick(prevSelected, currentScene3D);
    if (state.hoverPick !== null || nextSelected !== state.selectedPick) {
      state = Object.freeze({ ...state, hoverPick: null, selectedPick: nextSelected });
    }
    sceneDirtyForGl = true;
    lastSortedEye = null;

    if (
      currentScene3D.viewData.kind === 'representation' &&
      Math.abs(a06DragAmount) <= 1e-4
    ) {
      lockedRepresentationBasis = currentScene3D.viewData.basis;
    }

    if (refitCamera || cameraPose === null) {
      cancelCameraFlight();
      cameraPose = fitCameraToScenePreset(currentScene3D);
    }

    renderView3PairedPanels(skipView3DiskWhileDragging);
    syncHeaderControlsInPlace();
    syncStageInteractiveStrip();
    syncTourBanner();
    syncDock();
    syncDrawer();
    if (requestNextFrame) {
      scheduler.requestFrame();
    }
  }

  // --------------------------------------------------------------------------
  // 4.8 Native-2D Views 5–7 Mounting (Immediately Stops WebGL2 RAF!)
  // --------------------------------------------------------------------------
  function renderActive2DView(): void {
    if (destroyed) return;
    if (!isSigmaNative2DView(state.activeView)) return;
    pendingSteeringDragRebuild = false;
    pendingSteeringSliderRebuild = false;
    pendingA06SliderRebuild = false;
    pendingA45SliderRebuild = false;
    const live = getActiveSession().getActiveBranch();
    const liveCursor = cursor(live);
    const inspectHistory =
      !state.tourActive &&
      ((state.activeView === 'spec_kv' &&
        (live.mode === 'C' || live.mode === 'A' || live.mode === 'A_prime') &&
        liveCursor.window < live.windowIndex) ||
        state.activeView === 'masks');
    const activeSession = inspectHistory ? inspectionSession() : getActiveSession();

    // Immediately halt WebGL2 RAF, hide 3D stage, clear 3D overlay, and release active 3D scene pointer
    // (Note: 2D history replay runs on `playback2DTimer`, NEVER waking WebGL2 RAF!)
    cancelCameraFlight();
    scheduler.stop();
    destroyView3SidePanels();
    spatialOverlay.clear();
    stage3dRow.hidden = true;
    view3Rail.hidden = true;
    stage2dHost.hidden = false;
    clearScenePicks();
    currentScene3D = null;
    cameraSnapshot = null;

    if (active2DHandle) {
      active2DHandle.destroy();
      active2DHandle = null;
    }

    if (state.activeView === 'masks') {
      active2DHandle = renderMasksStrideView2D(
        stage2dHost,
        {
          session: activeSession,
          state,
          inspectedHeadIndex: masksInspectedHead,
          selectedCell: masksSelectedCell,
          showAttentionWeights: true,
        },
        {
          onSelectMask(maskKind) {
            if (state.tourActive) return;
            setMasksKindInternal(maskKind);
          },
          onSelectLayerMode(layerMode) {
            if (state.tourActive) return;
            setMasksLayerModeInternal(layerMode);
          },
          onChangeStrideS(strideS) {
            if (state.tourActive) return;
            setCommitStrideInternal(strideS);
          },
          onSelectHead(headIndex) {
            if (state.tourActive) return;
            masksInspectedHead = headIndex;
            renderActive2DView();
          },
          onSelectCell(cell) {
            if (state.tourActive) return;
            masksSelectedCell = cell;
          },
        },
      );
    } else if (state.activeView === 'spec_kv') {
      active2DHandle = renderSpecKvView2D(
        stage2dHost,
        {
          session: activeSession,
          state,
          forcedScissorA: specKvForcedScissorA,
          bHistBytes: state.specKvBHistBytes,
        },
        {
          onSelectSchedule(schedule) {
            if (state.tourActive) return;
            setSpecScheduleInternal(schedule);
          },
          onSelectDrafter(drafter) {
            if (state.tourActive) return;
            setSpecDrafterInternal(drafter);
          },
          onChangeScissorA(nextA) {
            if (state.tourActive) return;
            specKvForcedScissorA = nextA;
            if (nextA !== null) {
              ctrlSpecScissor.syncValue(nextA, `a=${nextA}`, state.tourActive);
            } else {
              ctrlSpecScissor.syncValue(4, 'auto', state.tourActive);
            }
          },
          onChangeBHistBytes(bHist) {
            if (state.tourActive) return;
            state = Object.freeze({ ...state, specKvBHistBytes: bHist });
            syncHeaderControlsInPlace();
          },
          onRunNewRound() {
            if (state.tourActive) return;
            stopPlayback(false);
            cancelModeAInternal(false);
            cancelModeDInternal(false);
            const branch = session.getActiveBranch();
            if (sigmaAtCapacity(branch)) return;
            try {
              session.stepModeC({
                branchId: branch.branchId,
                schedule: state.policy.modeCSchedule,
                drafterMode: state.policy.modeCDrafter,
              });
            } catch (error) {
              if (!handleExecutionBoundary(error)) throw error;
              return;
            }
            syncStateFromActiveBranch();
            specKvForcedScissorA = null;
            clearModeDCachedUiResults();
            renderActive2DView();
            syncDock();
            syncDrawer();
            syncUrlFromState();
          },
        },
      );
    } else if (state.activeView === 'mode_d') {
      const branch = activeSession.getActiveBranch();
      if (!state.tourActive && scoreOwner &&
          (scoreOwner.branch !== branch || scoreOwner.revision !== branch.revision)) clearModeDCachedUiResults();
      const modeDResultToShow: SigmaModeDResultEx | null =
        state.tourActive && activeTourRuntime?.lastModeDResult
          ? (activeTourRuntime.lastModeDResult as SigmaModeDResultEx)
          : resolveActiveModeDResultForBranch(branch);
      active2DHandle = renderModeDRooflinesView2D(
        stage2dHost,
        {
          session: activeSession,
          state,
          progress: state.tourActive ? null : modeDProgress,
          result: modeDResultToShow,
          replicateResult: state.tourActive ? null : modeDReplicateResult,
          shuffleResult: state.tourActive ? null : modeDShuffleResult,
          rankedCandidates: state.tourActive ? null : modeDRankedCandidates,
          selectedCandidateId: modeDSelectedCandidateId,
          rooflineMetric: modeDRooflineMetric,
        },
        {
          onSourceChanged() {
            if (state.tourActive) return;
            stopPlayback(false);
            cancelModeAInternal(false);
            cancelModeDInternal(false);
            clearModeDCachedUiResults();
            syncStateFromActiveBranch();
            renderActive2DView();
            syncUrlFromState();
          },
          onRunModeD(req) {
            if (state.tourActive) return;
            void runModeDAsyncInternal({
              lCand: req?.lCand ?? state.modeDLCand,
              kappaFb: req?.kappaFb ?? state.modeDKappaFb,
              candidateTokenIds: req?.candidateTokenIds,
            });
          },
          onCancelModeD() {
            if (state.tourActive) return;
            cancelModeDInternal(true);
          },
          onRunReplicateSE(replicates) {
            if (state.tourActive) return;
            void runModeDAsyncInternal({
              lCand: state.modeDLCand,
              kappaFb: state.modeDKappaFb,
              candidateTokenIds: modeDSelectedCandidateTokens ?? undefined,
              numReplicates: replicates ?? 4,
            });
          },
          onRunDrawOrderShuffle(shuffleRes) {
            if (state.tourActive) return;
            const branch = session.getActiveBranch();
            if (resolveActiveModeDResultForBranch(branch)?.diffDraws.length) {
              scoreOwner = { branch, revision: branch.revision };
              modeDShuffleResult = shuffleRes;
            }
          },
          onSelectCandidateLen(lCand) {
            if (state.tourActive) return;
            setModeDLCandInternal(lCand);
          },
          onSelectKappaFb(kappaFb) {
            if (state.tourActive) return;
            setModeDKappaFbInternal(kappaFb);
          },
          onSelectScaleMode(scaleMode) {
            if (state.tourActive) return;
            setModeDScaleInternal(scaleMode);
          },
          onSelectRooflineMetric(metric) {
            if (state.tourActive) return;
            modeDRooflineMetric = metric;
          },
          onSelectCandidate(candId, tokenIds) {
            if (state.tourActive) return;
            stopPlayback(false);
            cancelModeAInternal(false);
            cancelModeDInternal(false);
            modeDSelectedCandidateId = candId;
            modeDSelectedCandidateTokens = [...tokenIds];
            clearModeDCachedUiResults();
            if (state.activeView === 'mode_d') {
              renderActive2DView();
            }
          },
          onRunCandidateRanker() {
            if (state.tourActive) return;
            void runModeDRankerAsyncInternal();
          },
          onDrilldownToSphere(candId, drawIndex, slot) {
            if (state.tourActive || state.modeDRunning) return;
            const owner = session.getActiveBranch();
            const preset = buildModeDRankCandidateInputs(state.modeDLCand).find(c => c.id === candId);
            if (!preset || (scoreOwner && (owner !== scoreOwner.branch || owner.revision !== scoreOwner.revision))) return;
            const ranked = modeDRankedCandidates?.find(c => c.id === candId);
            const result = ranked?.result ?? (candId === modeDSelectedCandidateId ? resolveActiveModeDResultForBranch(owner) : null);
            if (!result || !isModeDResultValidForActiveSelection(result, owner, preset.tokenIds) ||
                !Number.isInteger(drawIndex) || drawIndex < 0 || drawIndex >= result.kDiff ||
                !Number.isInteger(slot) || slot < 0 || slot >= result.candidateTokenIds.length) return;
            const weights = session.getWeightsForScale(owner.modelScale);
            const draw = reconstructModeDDiffDrawState({ ...result.drawInputs, weights }, drawIndex);
            drilldown = {owner, revision: owner.revision, candidateId: candId, draw};
            representationSlotIndex = slot;
            setRepresentationStageInternal('geometry');
          },
        },
      );
    }

    syncHeaderControlsInPlace();
    syncTourBanner();
    syncDock();
    syncDrawer();
    flushSettledWaiters();
  }

  // --------------------------------------------------------------------------
  // 4.9 Cooperative Mode D Async Runner & Monotonic `requestGenId` Cancellation
  // --------------------------------------------------------------------------
  let scoreOwner: { branch: SigmaBranchState; revision: number | undefined } | null = null;

  function clearModeDCachedUiResults(): void {
    scoreOwner = null;
    drilldown = null;
    modeDLastResult = null;
    modeDReplicateResult = null;
    modeDShuffleResult = null;
    modeDRankedCandidates = null;
  }

  function getExpectedActiveModeDCandidateTokens(): readonly number[] {
    if (modeDSelectedCandidateTokens !== null) {
      return modeDSelectedCandidateTokens;
    }
    return buildModeDCandidateTokens(state.modeDLCand);
  }

  function isModeDResultValidForActiveSelection(
    res: SigmaModeDResultEx | null | undefined,
    branch: SigmaBranchState,
    expectedTokens: ArrayLike<number> = getExpectedActiveModeDCandidateTokens(),
  ): res is SigmaModeDResultEx {
    if (!res || res.cancelled) return false;
    if (res.scale !== branch.modelScale) return false;
    if (res.kappaFb !== state.modeDKappaFb) return false;
    if (res.outputPriorEnabled !== !branch.policy.disableOutputPrior) return false;
    if (res.candidateTokenIds.length !== expectedTokens.length) return false;
    for (let i = 0; i < expectedTokens.length; i += 1) {
      if (res.candidateTokenIds[i] !== expectedTokens[i]) return false;
    }
    const prefix = res.drawInputs?.promptTokenIds;
    if (!prefix || res.weightHash !== session.getWeightsForScale(branch.modelScale).weightHash ||
        branch.committedTokens.length !== prefix.length ||
        branch.committedTokens.some((t,i) => prefix[i] !== t)) return false;
    return true;
  }

  function resolveActiveModeDResultForBranch(branch: SigmaBranchState): SigmaModeDResultEx | null {
    if (isModeDResultValidForActiveSelection(modeDLastResult, branch)) {
      return modeDLastResult;
    }
    if (isModeDResultValidForActiveSelection(branch.lastModeDResult, branch)) {
      return branch.lastModeDResult;
    }
    return null;
  }

  function cancelModeDInternal(rerenderView7: boolean): number {
    const wasRunning = state.modeDRunning;
    const hasStaleCancelBtn =
      state.activeView === 'mode_d' &&
      stage2dHost.querySelector('[data-testid="sigma-moded-cancel-btn"]') !== null;
    const nextGenId = session.cancelActiveRequests();
    modeDProgress = null;
    state = Object.freeze({
      ...state,
      modeDRunning: false,
      modeDRequestGenId: nextGenId,
    });
    if (rerenderView7 && state.activeView === 'mode_d' && (wasRunning || hasStaleCancelBtn)) {
      renderActive2DView();
    } else if (wasRunning) {
      syncDock();
    }
    return nextGenId;
  }

  function updateModeDProgressDomInPlace(progress: SigmaModeDProgress): void {
    if (state.activeView !== 'mode_d') return;
    const pct = Math.max(2, Math.min(100, Math.round(progress.fraction * 100)));
    const fill = stage2dHost.querySelector<HTMLElement>('.sigma-c2d-progress-fill');
    if (fill) {
      fill.style.width = `${pct}%`;
    }
    const pctEl = stage2dHost.querySelector<HTMLElement>('[data-role="moded-progress-pct"]');
    if (pctEl) {
      pctEl.textContent = `${pct}%`;
    }
    const statusEl = stage2dHost.querySelector<HTMLElement>('[data-role="moded-progress-status"]');
    if (statusEl) {
      statusEl.textContent = formatModeDProgressStatusText(progress);
    }
  }

  async function runModeDAsyncInternal(
    request?: SigmaModeDAsyncRunRequest,
  ): Promise<SigmaModeDAsyncRunOutcome> {
    stopPlayback(false);
    cancelModeAInternal(false);
    const lCand: SigmaModeDCandidateLen = request?.lCand ?? state.modeDLCand;
    const kappaFb: SigmaModeDKappaFb = request?.kappaFb ?? state.modeDKappaFb;
    const owner = session.getActiveBranch();
    const revision = owner.revision;
    const base = session.createCancellationToken();
    const token = { requestGenId: base.requestGenId, isCancelled: () =>
      destroyed || base.isCancelled() || owner !== session.getActiveBranch() || revision !== owner.revision };

    const myGenId = token.requestGenId;

    const candidateTokenIds =
      request?.candidateTokenIds !== undefined
        ? Int32Array.from(request.candidateTokenIds)
        : request?.lCand !== undefined && request.lCand !== state.modeDLCand
          ? Int32Array.from(buildModeDCandidateTokens(lCand))
          : modeDSelectedCandidateTokens !== null
            ? Int32Array.from(modeDSelectedCandidateTokens)
            : Int32Array.from(buildModeDCandidateTokens(lCand));

    if (request?.candidateTokenIds === undefined && request?.lCand !== undefined && request.lCand !== state.modeDLCand) {
      modeDSelectedCandidateId = 'cand_active';
    }
    modeDSelectedCandidateTokens = Array.from(candidateTokenIds);
    clearModeDCachedUiResults();
    modeDShuffleResult = null;
    modeDProgress = null;
    state = Object.freeze({
      ...state,
      modeDLCand: lCand,
      modeDKappaFb: kappaFb,
      modeDRunning: true,
      modeDRequestGenId: myGenId,
    });

    if (state.activeView === 'mode_d') {
      renderActive2DView();
    } else {
      syncHeaderControlsInPlace();
      syncDock();
    }

    const sliceBudgetMs = request?.sliceBudgetMs ?? 8;

    try {
      if (request?.numReplicates !== undefined && request.numReplicates > 1) {
        const branch = session.getActiveBranch();
        const weights = session.getWeightsForScale(branch.modelScale);
        const repRes = await runModeDReplicateSE(
          {
            ...snapshotSigmaPrefix(branch, weights),
            candidateTokenIds,
            kappaFb,
            policy: branch.policy,
            seed: request.seed ?? branch.crnSeed,
            sliceBudgetMs,
            cancellation: token,
            requestGenId: myGenId,
          },
          request.numReplicates,
          (p) => {
            if (destroyed || token.isCancelled() || myGenId !== session.currentRequestGenId()) {
              return;
            }
            modeDProgress = p;
            updateModeDProgressDomInPlace(p);
          },
        );

        if (
          destroyed ||
          repRes.cancelled ||
          token.isCancelled() ||
          myGenId !== session.currentRequestGenId()
        ) {
          if (!destroyed && state.modeDRequestGenId === myGenId) {
            modeDProgress = null;
            state = Object.freeze({ ...state, modeDRunning: false });
            if (state.activeView === 'mode_d') renderActive2DView();
          }
          return Object.freeze({
            requestGenId: myGenId,
            cancelled: true,
            result: null,
            snapshot: getSnapshot(),
          });
        }

        scoreOwner = { branch: owner, revision };
        modeDReplicateResult = repRes;
        modeDLastResult = repRes.pooledResult ?? repRes.replicateResults[0] ?? modeDLastResult;
        modeDProgress = null;
        state = Object.freeze({
          ...state,
          modeDRunning: false,
          modeDRequestGenId: myGenId,
        });
        if (state.activeView === 'mode_d') {
          renderActive2DView();
        } else {
          syncDock();
          syncDrawer();
        }
        return Object.freeze({
          requestGenId: myGenId,
          cancelled: false,
          result: modeDLastResult,
          snapshot: getSnapshot(),
        });
      }

      const output = await session.runModeDCooperativeOnBranch({
        candidateTokenIds,
        kappaFb,
        seed: request?.seed,
        drawOrderPermutation: request?.drawOrderPermutation,
        sliceBudgetMs,
        cancellation: token,
        onProgress(p) {
          if (destroyed || base.isCancelled() || myGenId !== session.currentRequestGenId()) {
            return;
          }
          modeDProgress = p;
          updateModeDProgressDomInPlace(p);
        },
      });

      // Guard #6: ZERO stale UI or state writes if cancelled or superseded by newer genId!
      if (
        destroyed ||
        output.cancelled ||
        base.isCancelled() ||
        myGenId !== session.currentRequestGenId()
      ) {
        if (!destroyed && state.modeDRequestGenId === myGenId) {
          modeDProgress = null;
          state = Object.freeze({ ...state, modeDRunning: false });
          if (state.activeView === 'mode_d') renderActive2DView();
        }
        return Object.freeze({
          requestGenId: myGenId,
          cancelled: true,
          result: null,
          snapshot: getSnapshot(),
        });
      }

      scoreOwner = { branch: owner, revision: owner.revision };
      modeDLastResult = output.result;
      modeDProgress = null;
      state = Object.freeze({
        ...state,
        mode: session.getActiveBranch().mode,
        modeDRunning: false,
        modeDRequestGenId: myGenId,
      });
      if (state.activeView === 'mode_d') {
        renderActive2DView();
      } else {
        syncHeaderControlsInPlace();
        syncDock();
        syncDrawer();
      }
      return Object.freeze({
        requestGenId: myGenId,
        cancelled: false,
        result: output.result,
        snapshot: getSnapshot(),
      });
    } catch {
      if (!destroyed && state.modeDRequestGenId === myGenId) {
        modeDProgress = null;
        state = Object.freeze({ ...state, modeDRunning: false });
        if (state.activeView === 'mode_d') renderActive2DView();
      }
      return Object.freeze({
        requestGenId: myGenId,
        cancelled: true,
        result: null,
        snapshot: getSnapshot(),
      });
    }
  }

  async function runModeDRankerAsyncInternal(): Promise<void> {
    stopPlayback(false);
    cancelModeAInternal(false);
    const owner = session.getActiveBranch();
    const revision = owner.revision;
    const base = session.createCancellationToken();
    const token = { requestGenId: base.requestGenId, isCancelled: () =>
      destroyed || base.isCancelled() || owner !== session.getActiveBranch() || revision !== owner.revision };

    const myGenId = token.requestGenId;
    const branch = session.getActiveBranch();
    const weights = session.getWeightsForScale(branch.modelScale);
    const candidates = buildModeDRankCandidateInputs(state.modeDLCand);

    modeDProgress = null;
    state = Object.freeze({
      ...state,
      modeDRunning: true,
      modeDRequestGenId: myGenId,
    });
    if (state.activeView === 'mode_d') renderActive2DView();

    try {
      const rankRes = await rankModeDCandidatesCooperative(
        candidates,
        {
          ...snapshotSigmaPrefix(branch, weights),
          kappaFb: state.modeDKappaFb,
          policy: branch.policy,
          seed: branch.crnSeed,
          sliceBudgetMs: 8,
          cancellation: token,
          requestGenId: myGenId,
        },
        (p) => {
          if (destroyed || token.isCancelled() || myGenId !== session.currentRequestGenId()) return;
          modeDProgress = p;
          updateModeDProgressDomInPlace(p);
        },
      );

      if (
        destroyed ||
        rankRes.cancelled ||
        token.isCancelled() ||
        myGenId !== session.currentRequestGenId()
      ) {
        if (!destroyed && state.modeDRequestGenId === myGenId) {
          modeDProgress = null;
          state = Object.freeze({ ...state, modeDRunning: false });
          if (state.activeView === 'mode_d') renderActive2DView();
        }
        return;
      }

      scoreOwner = { branch: owner, revision };
      modeDRankedCandidates = rankRes.candidates;
      modeDProgress = null;
      state = Object.freeze({
        ...state,
        modeDRunning: false,
        modeDRequestGenId: myGenId,
      });
      if (state.activeView === 'mode_d') {
        renderActive2DView();
      } else {
        syncDock();
      }
    } catch {
      if (!destroyed && state.modeDRequestGenId === myGenId) {
        modeDProgress = null;
        state = Object.freeze({ ...state, modeDRunning: false });
        if (state.activeView === 'mode_d') {
          renderActive2DView();
        } else {
          syncDock();
        }
      }
    }
  }

  // --------------------------------------------------------------------------
  // 4.10 In-Place Chrome Synchronizers (Header, Stage Strip, Dock, Drawer)
  // --------------------------------------------------------------------------
  function syncHeaderControlsInPlace(): void {
    shell.dataset.activeView = state.activeView;
    shell.dataset.viewKind = isSigmaSpatial3DView(state.activeView) ? '3d' : '2d';
    shell.classList.toggle('has-drawer-open', state.drawerOpen);
    shell.classList.toggle('is-tour-active', state.tourActive);

    // Sync 7-view tablist roving tabindex (`src/shared/a11y.ts`)
    const activeIdx = SIGMA_VIEW_DESCRIPTORS.findIndex((d) => d.id === state.activeView);
    syncRovingTabindex(viewTabButtons, activeIdx >= 0 ? activeIdx : 0);
    for (const [id, btn] of viewTabById.entries()) {
      btn.classList.toggle('is-active', id === state.activeView);
    }

    // Show ONLY the active view's persistent control group
    for (const [id, panel] of Object.entries(viewControlPanels) as [SigmaViewId, HTMLDivElement][]) {
      panel.hidden = id !== state.activeView;
    }

    const locked = state.tourActive;

    // Update all persistent controls in-place (ZERO DOM recreation!)
    ctrlMacroScale.syncActive(state.modelScale, locked);
    ctrlMacroMode.syncActive(state.mode, locked);
    ctrlMacroLayerN.syncActive(state.policy.pruneLayerNL ? 'pruned' : 'eager', locked);

    ctrlReprStage.syncActive(state.representationStage, locked);
    ctrlReprPrior.syncActive(state.policy.disableOutputPrior ? 'off' : 'on', locked);
    ctrlReprBasis.syncActive(state.representationBasisMode, locked);

    ctrlSteeringSubtab.syncActive(state.steeringSubtab, locked);
    ctrlSteeringW.syncValue(state.steeringW, formatSigmaFixed(state.steeringW, 2), locked);
    ctrlSteeringTau.syncValue(state.steeringTau, formatSigmaFixed(state.steeringTau, 2), locked);

    ctrlFormationAxis.syncActive(state.formationAxis, locked);
    ctrlFormationStride.syncValue(state.commitStrideS, `S=${state.commitStrideS}`, locked);
    ctrlFormationSource.syncActive(state.formationSource, locked);

    ctrlMasksKind.syncActive(state.masksKind, locked);
    ctrlMasksLayer.syncActive(state.masksLayerMode, locked);
    ctrlMasksStride.syncValue(state.commitStrideS, `S=${state.commitStrideS}`, locked);

    ctrlSpecSchedule.syncActive(state.policy.modeCSchedule, locked);
    ctrlSpecDrafter.syncActive(state.policy.modeCDrafter, locked);
    ctrlSpecScissor.syncValue(
      specKvForcedScissorA ?? 4,
      specKvForcedScissorA !== null ? `a=${specKvForcedScissorA}` : 'auto',
      locked,
    );

    ctrlModeDLCand.syncActive(String(state.modeDLCand) as '8' | '16' | '32', locked);
    ctrlModeDKappa.syncActive(String(state.modeDKappaFb) as '2' | '1', locked);
    ctrlModeDScale.syncActive(state.modeDScale, locked);

    // Header right buttons & active view meta pill
    drawerToggleBtn.classList.toggle('is-active', state.drawerOpen);
    drawerToggleBtn.setAttribute('aria-expanded', state.drawerOpen ? 'true' : 'false');

    tourBtn.classList.toggle('is-active', state.tourActive);
    tourBtn.setAttribute('aria-pressed', state.tourActive ? 'true' : 'false');
    tourBtn.textContent = state.tourActive
      ? sanitizeUiText(`Exit Tour (${state.tourBeatIndex + 1}/${SIGMA_TOUR_TOTAL_BEATS})`)
      : 'Guided Tour';

    const desc = SIGMA_VIEW_DESCRIPTORS[activeIdx >= 0 ? activeIdx : 0]!;
    resetCamBtn.hidden = desc.kind !== '3d';
    const showModeASteps = state.mode === 'A' || state.mode === 'A_prime';
    ctrlModeANumSteps.root.hidden = !showModeASteps;
    const lockSteps =
      locked ||
      state.modeDRunning ||
      modeARunning ||
      (state.mode === 'A_prime' && state.policy.hfRevision === 'december');
    ctrlModeANumSteps.syncActive(
      String(modeANumSteps) as '4' | '8' | '16' | '32' | '40',
      lockSteps,
    );
    modeAProgressWrap.hidden = !modeARunning;
    if (modeARunning && modeAProgress) {
      const pct = Math.max(0, Math.min(100, Math.round(modeAProgress.fraction * 100)));
      modeAProgressText.textContent = sanitizeUiText(
        `4L ${modeAProgress.completedSteps}/${modeAProgress.totalSteps} (${pct}%)`,
      );
    }
    const metaText =
      desc.kind === '3d'
        ? `3D WebGL2 · ${desc.atlasWidth}x${desc.atlasHeight} RG32F (${Math.round(desc.atlasBudgetBytes / 1024)} KiB)`
        : 'Native 2D · WebGL2 Idle (0 B Atlas)';
    if (activeViewMetaEl.textContent !== metaText) {
      activeViewMetaEl.textContent = metaText;
    }
  }

  function syncTourBanner(): void {
    if (!state.tourActive) {
      tourBanner.hidden = true;
      return;
    }
    tourBanner.hidden = false;

    if (activeTourRuntime !== null) {
      const beat = activeTourRuntime.currentBeat;
      const pct = Math.max(
        5,
        Math.min(100, ((activeTourRuntime.beatIndex + 1) / SIGMA_TOUR_TOTAL_BEATS) * 100),
      );
      tourProgressFill.style.width = `${pct.toFixed(1)}%`;
      tourBeatPill.textContent = sanitizeUiText(`Beat ${beat.beatNumber} / ${SIGMA_TOUR_TOTAL_BEATS}`);
      tourActTitleEl.textContent = sanitizeUiText(beat.actTitle);
      tourTitleEl.textContent = sanitizeUiText(beat.title);
      tourFocusBadgeEl.textContent = sanitizeUiText(beat.focusBadge);
      tourFocusBadgeEl.hidden = beat.focusBadge.length === 0;
      tourNarrationEl.textContent = sanitizeUiText(beat.narration);
      tourTakeawayTextEl.textContent = sanitizeUiText(beat.keyTakeaway);

      const hasHandoff =
        (beat.handoffFromView4 === true || beat.beatNumber >= 19) &&
        activeTourRuntime.handoffCandidateIds !== null &&
        activeTourRuntime.handoffCandidateIds.length > 0;
      if (hasHandoff && activeTourRuntime.handoffCandidateIds) {
        const tokenPreview = (activeTourRuntime.handoffCandidateTokens ?? []).join(' ');
        const nelboSuffix = activeTourRuntime.lastModeDResult
          ? ` · FP64 NELBO ${formatSigmaFixed(activeTourRuntime.lastModeDResult.nelbo, 4)}`
          : '';
        tourHandoffChipEl.textContent = sanitizeUiText(
          `V4 -> V7 Handoff [${activeTourRuntime.handoffCandidateIds.join(',')}] (${tokenPreview})${nelboSuffix}`,
        );
        tourHandoffChipEl.hidden = false;
      } else {
        tourHandoffChipEl.hidden = true;
      }

      for (const [actId, btn] of tourActButtons.entries()) {
        const active = actId === beat.actId;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      }
      tourPrevBtn.disabled = activeTourRuntime.beatIndex <= 0;
      tourNextBtn.disabled = activeTourRuntime.beatIndex >= SIGMA_TOUR_TOTAL_BEATS - 1;
      return;
    }

    if (customTourHook !== null) {
      const snap = customTourHook.getCurrentBeat();
      if (snap) {
        const total = Math.max(1, snap.totalBeats || SIGMA_TOUR_TOTAL_BEATS);
        const pct = Math.max(5, Math.min(100, ((snap.beatIndex + 1) / total) * 100));
        tourProgressFill.style.width = `${pct.toFixed(1)}%`;
        tourBeatPill.textContent = sanitizeUiText(`Beat ${snap.beatIndex + 1} / ${total}`);
        const actDesc = SIGMA_TOUR_ACTS[snap.actIndex] ?? SIGMA_TOUR_ACTS[0]!;
        tourActTitleEl.textContent = sanitizeUiText(actDesc.title);
        tourTitleEl.textContent = sanitizeUiText(snap.title);
        tourFocusBadgeEl.hidden = true;
        tourNarrationEl.textContent = sanitizeUiText(snap.summary);
        tourTakeawayTextEl.textContent = sanitizeUiText(snap.summary);
        tourHandoffChipEl.hidden = true;
        for (const [actId, btn] of tourActButtons.entries()) {
          const active = actId === actDesc.id;
          btn.classList.toggle('is-active', active);
          btn.setAttribute('aria-pressed', active ? 'true' : 'false');
        }
        tourPrevBtn.disabled = snap.beatIndex <= 0;
        tourNextBtn.disabled = snap.beatIndex >= total - 1;
      }
    }
  }

  function syncStageInteractiveStrip(): void {
    const is3D = isSigmaSpatial3DView(state.activeView);
    if (!is3D) {
      stageInteractiveStrip.hidden = true;
      return;
    }

    const activeSession = getActiveSession();
    const numLayers = activeSession.getWeightsForScale(state.modelScale).config.numHiddenLayers;

    const showMacro = state.activeView === 'macro';
    const showRepr = state.activeView === 'representation';
    const showFormation = state.activeView === 'formation';

    macroAblationBar.hidden = !showMacro;
    reprInteractiveBar.hidden = !showRepr;
    formationInteractiveBar.hidden = !showFormation;
    stageInteractiveStrip.hidden = !(showMacro || showRepr || showFormation);

    if (showMacro) {
      const nlAblated = macroAblateLayerIndex === numLayers;
      const prevAblated = macroAblateLayerIndex === numLayers - 1;
      btnMacroAblateNL.disabled = state.tourActive;
      btnMacroAblateNL.classList.toggle('is-active', nlAblated);
      btnMacroAblateNL.setAttribute('aria-pressed', nlAblated ? 'true' : 'false');
      btnMacroAblateNL.textContent = sanitizeUiText(
        nlAblated ? `L${numLayers} Zeroed (0.000000)` : `Zero-Out L${numLayers} (A-25)`,
      );
      btnMacroAblatePrev.disabled = state.tourActive;
      btnMacroAblatePrev.classList.toggle('is-active', prevAblated);
      btnMacroAblatePrev.setAttribute('aria-pressed', prevAblated ? 'true' : 'false');
      btnMacroAblatePrev.textContent = sanitizeUiText(
        prevAblated ? `L${numLayers - 1} Ablated (Corrupted)` : `Test L${numLayers - 1}`,
      );
      btnMacroXRay.disabled = state.tourActive;
      btnMacroXRay.classList.toggle('is-active', macroShowXRayTint);
      btnMacroXRay.setAttribute('aria-pressed', macroShowXRayTint ? 'true' : 'false');
      btnMacroXRay.textContent = sanitizeUiText(
        macroShowXRayTint ? 'X-Ray: ON (A-61)' : 'X-Ray Tint (A-61)',
      );
    }

    if (showRepr) {
      const isReadout = state.representationStage === 'readout';
      const isGeometry = state.representationStage === 'geometry';
      btnReprA11.hidden = !isReadout;
      btnReprA11.disabled = state.tourActive;
      btnReprA11.classList.toggle('is-active', state.representationShowA11);
      btnReprA11.setAttribute('aria-pressed', state.representationShowA11 ? 'true' : 'false');

      ctrlA06Drag.root.hidden = !isGeometry;
      btnA06Reset.hidden = !isGeometry || Math.abs(a06DragAmount) <= 1e-4;
      btnA06Reset.disabled = state.tourActive;
      btnA68Reg.hidden = !isGeometry;
      btnA68Reg.disabled = state.tourActive;
      ctrlA06Drag.syncValue(a06DragAmount, formatSigmaFixed(a06DragAmount, 2), state.tourActive);
      btnA68Reg.textContent =
        state.representationA68Reg === 'ms_susreg'
          ? 'A-68: MS-SUSReg'
          : state.representationA68Reg === 'susreg'
            ? 'A-68: SUSReg'
            : 'A-68: Zero-Reg';
      stageInteractiveStrip.hidden = !isReadout && !isGeometry;
    }

    if (showFormation) {
      const blockSize = activeSession.getWeightsForScale(state.modelScale).config.blockSize;
      const noDoomedSlots = state.commitStrideS >= blockSize;
      ctrlA45Drag.syncValue(
        noDoomedSlots ? 0 : a45DragAmount,
        noDoomedSlots ? "S=L' (none)" : formatSigmaFixed(a45DragAmount, 2),
        state.tourActive || noDoomedSlots,
      );
      btnA45Reset.hidden = noDoomedSlots || Math.abs(a45DragAmount) <= 1e-4;
      btnA45Reset.disabled = state.tourActive;
      btnA44Compare.disabled = state.tourActive;
      btnA44Compare.classList.toggle('is-active', formationShowParadigmCompare);
      btnA44Compare.setAttribute('aria-pressed', formationShowParadigmCompare ? 'true' : 'false');
    }
  }

  // The cursor stores no model buffers. Older windows are reconstructed on
  // demand from value-only replay records in a detached miniature session.
  type Cursor = { revision?: number; window: number; step: number };
  const cursors = new WeakMap<SigmaBranchState, Cursor>();
  function cursor(b: SigmaBranchState): Cursor {
    const saved = cursors.get(b);
    return saved && saved.revision === b.revision ? saved
      : { revision: b.revision, window: b.windowIndex, step: computeBranchMaxStep(b) };
  }

  function inspectionSession(): SigmaSession {
    if (state.tourActive) return getActiveSession();
    const b = session.getActiveBranch();
    const c = cursor(b);
    const earlier = b.mode === 'B' ? c.step < computeBranchMaxStep(b)
      : b.mode !== 'D' && c.window < b.windowIndex;
    let view: SigmaSession;
    if (earlier) {
      view = createSigmaSession({ weights: session.weights, initialBranchId: b.branchId,
        modelScale: b.modelScale, mode: b.mode, crnSeed: b.crnSeed, policy: b.policy,
        promptTokenIds: b.promptTokenIds, kvCapacity: b.kvCache.capacity });
      for (const action of b.replayLog) {
        const at = view.getActiveBranch();
        if (b.mode === 'B') {
          if (action.kind === 'modeB' && (at.lastModeBTrace?.steps.length ?? 0) >= c.step) break;
        } else if (at.windowIndex >= c.window) {
          break;
        }
        if (action.kind === 'modeA') view.stepModeA(action.opts);
        if (action.kind === 'modeAPrime') view.stepModeAPrime(action.opts);
        if (action.kind === 'modeB') view.stepModeB(action.opts);
        if (action.kind === 'modeC') view.stepModeC(action.opts);
      }
    } else {
      view = Object.assign(Object.create(Object.getPrototypeOf(session)), session, {
        branches: new Map([[b.branchId, { ...b }]]),
      });
    }
    const inspected = view.getActiveBranch();
    if (earlier && b.mode === 'B') {
      inspected.mode = 'B';
    }
    const t = inspected.lastModeATrace;
    const maxForInspected = b.mode === 'B' ? computeBranchMaxStep(b) : computeBranchMaxStep(inspected);
    const step = Math.min(c.step, maxForInspected);
    const gamma = inspected.mode === 'D' ? inspected.lastModeDResult?.diffDraws[step]?.gamma
      : inspected.mode === 'B' ? 0.0
      : inspected.mode === 'A' || inspected.mode === 'A_prime' ? t?.steps[step]?.gammaT ?? t?.terminalGamma
      : inspected.lastCoord.gamma;
    inspected.stepIndex = step;
    inspected.lastCoord = {
      ...inspected.lastCoord,
      mode: inspected.mode,
      stepIndex: step,
      gamma: gamma ?? inspected.lastCoord.gamma,
    };
    return view;
  }

  function syncDock(): void {
    const activeSession = getActiveSession();
    const dockState = buildTimelineDockStateFromSession(activeSession, {
      tourActive: state.tourActive,
      modeDRunning: state.modeDRunning,
      isPlaying,
      loop: playbackLoop,
      steppingRunning: modeARunning,
      midSessionGuardNotice,
      extraMemoryBuffers: currentScene3D ? [currentScene3D.atlas.data] : undefined,
    });
    if (state.tourActive) { dockHandle.update(dockState); return; }
    const live = activeSession.getActiveBranch();
    const b = inspectionSession().getActiveBranch();
    const max = live.mode === 'B' || live.mode === 'C' ? computeBranchMaxStep(live) : computeBranchMaxStep(b);
    dockHandle.update({ ...dockState, stepIndex: b.stepIndex, gamma: b.lastCoord.gamma,
      windowIndex: b.windowIndex, maxStepIndex: max,
      terminal: !!b.lastModeATrace && (b.mode === 'A' || b.mode === 'A_prime') && b.stepIndex === max,
      committedLen: b.kvCache.committedLen, kvMaterializedLen: b.kvCache.materializedLen,
      kPend: b.committedTokens.length - b.kvCache.materializedLen,
    });
  }

  function syncUrlFromState(): void {
    if (destroyed || state.tourActive) return;
    const b = session.getActiveBranch();
    const c = cursor(b);
    syncViewQueryParams(state.activeView, c.step);
  }

  function stopPlayback(syncUi = true): void {
    const wasPlaying = isPlaying;
    isPlaying = false;
    playbackAccumMs = 0;
    playbackDwellActive = false;
    if (playback2DTimer !== null) {
      clearTimeout(playback2DTimer);
      playback2DTimer = null;
    }
    scheduler.setContinuousReason('playback', false);
    if (syncUi && wasPlaying && !destroyed) {
      syncDock();
    }
  }

  function updateModeAProgressDomInPlace(progress: SigmaModeACooperativeProgress): void {
    modeAProgress = progress;
    if (!modeARunning) return;
    modeAProgressWrap.hidden = false;
    const pct = Math.max(0, Math.min(100, Math.round(progress.fraction * 100)));
    modeAProgressText.textContent = sanitizeUiText(
      `4L ${progress.completedSteps}/${progress.totalSteps} (${pct}%)`,
    );
  }

  function cancelModeAInternal(syncUi: boolean): number {
    const wasRunning = modeARunning;
    const nextGenId = wasRunning ? session.cancelActiveRequests() : session.currentRequestGenId();
    modeARunning = false;
    modeAProgress = null;
    modeAProgressWrap.hidden = true;
    if (wasRunning) {
      state = Object.freeze({ ...state, modeDRequestGenId: nextGenId });
    }
    if (syncUi && wasRunning && !destroyed) {
      syncHeaderControlsInPlace();
      syncDock();
    }
    return nextGenId;
  }

  async function runModeACooperativeInternal(opts?: {
    readonly sliceBudgetMs?: number;
    readonly yieldTurn?: () => Promise<void>;
  }): Promise<{
    readonly cancelled: boolean;
    readonly maxSliceMs: number;
    readonly yieldCount: number;
    readonly snapshot: SigmaSpatialDebugSnapshot;
  }> {
    if (destroyed || state.tourActive || state.modeDRunning) {
      return Object.freeze({ cancelled: true, maxSliceMs: 0, yieldCount: 0, snapshot: getSnapshot() });
    }
    stopPlayback(false);
    const active = session.getActiveBranch();
    if (sigmaAtCapacity(active)) {
      return Object.freeze({ cancelled: true, maxSliceMs: 0, yieldCount: 0, snapshot: getSnapshot() });
    }
    if (active.mode !== 'A' && active.mode !== 'A_prime') {
      return Object.freeze({ cancelled: true, maxSliceMs: 0, yieldCount: 0, snapshot: getSnapshot() });
    }

    const owner = active;
    const revision = owner.revision;
    const base = session.createCancellationToken();
    const myGenId = base.requestGenId;
    const token = {
      requestGenId: myGenId,
      isCancelled: () =>
        destroyed ||
        state.tourActive ||
        base.isCancelled() ||
        owner !== session.getActiveBranch() ||
        revision !== owner.revision,
    };

    modeARunning = true;
    modeARequestGenId = myGenId;
    modeAProgress = {
      mode: active.mode,
      completedSteps: 0,
      totalSteps: modeANumSteps,
      completedChunks: 0,
      totalChunks: 1,
      fraction: 0,
      requestGenId: myGenId,
      maxSliceMs: 0,
    };
    state = Object.freeze({ ...state, modeDRequestGenId: myGenId });
    syncHeaderControlsInPlace();
    syncDock();

    try {
      const sliceBudgetMs = opts?.sliceBudgetMs ?? 8;
      const onProgress = (p: SigmaModeACooperativeProgress): void => {
        if (destroyed || token.isCancelled() || modeARequestGenId !== myGenId) return;
        updateModeAProgressDomInPlace(p);
      };

      const outcome =
        active.mode === 'A'
          ? await session.stepModeACooperative({
              branchId: active.branchId,
              numSteps: modeANumSteps,
              guidanceScale: state.steeringW,
              scoreTemp: state.steeringTau,
              sampler: state.steeringSampler === 'U1_ddpm' ? 'U1_ddpm' : 'U2_ddim',
              commitStride: state.commitStrideS,
              sliceBudgetMs,
              yieldTurn: opts?.yieldTurn,
              cancellation: token,
              onProgress,
            })
          : await session.stepModeAPrimeCooperative({
              branchId: active.branchId,
              ...(modeANumStepsExplicit && active.policy.hfRevision !== 'december'
                ? { numPhases: modeANumSteps }
                : {}),
              commitStride: state.commitStrideS,
              sliceBudgetMs,
              yieldTurn: opts?.yieldTurn,
              cancellation: token,
              onProgress,
            });

      if (destroyed || outcome.cancelled || modeARequestGenId !== myGenId) {
        if (!destroyed && modeARequestGenId === myGenId) {
          modeARunning = false;
          modeAProgress = null;
          modeAProgressWrap.hidden = true;
          syncHeaderControlsInPlace();
          syncDock();
        }
        return Object.freeze({
          cancelled: true,
          maxSliceMs: outcome.maxSliceMs,
          yieldCount: outcome.yieldCount,
          snapshot: getSnapshot(),
        });
      }

      modeARunning = false;
      modeAProgress = null;
      modeAProgressWrap.hidden = true;
      clearModeDCachedUiResults();
      syncStateFromActiveBranch();
      refreshActiveView(false);
      syncUrlFromState();
      return Object.freeze({
        cancelled: false,
        maxSliceMs: outcome.maxSliceMs,
        yieldCount: outcome.yieldCount,
        snapshot: getSnapshot(),
      });
    } catch (error) {
      if (!destroyed && modeARequestGenId === myGenId) {
        modeARunning = false;
        modeAProgress = null;
        modeAProgressWrap.hidden = true;
        if (!handleExecutionBoundary(error)) {
          syncHeaderControlsInPlace();
          syncDock();
          throw error;
        }
        syncHeaderControlsInPlace();
      }
      return Object.freeze({
        cancelled: true,
        maxSliceMs: 0,
        yieldCount: 0,
        snapshot: getSnapshot(),
      });
    }
  }

  function setModeANumStepsInternal(numSteps: SigmaModeANumStepsPreset): SigmaSpatialDebugSnapshot {
    if (destroyed || state.tourActive) return getSnapshot();
    if (numSteps !== 4 && numSteps !== 8 && numSteps !== 16 && numSteps !== 32 && numSteps !== 40) {
      return getSnapshot();
    }
    modeANumSteps = numSteps;
    modeANumStepsExplicit = true;
    syncHeaderControlsInPlace();
    return getSnapshot();
  }

  function setSteeringCrnStepsInternal(
    steps: SigmaSteeringCrnStepsPreset,
  ): SigmaSpatialDebugSnapshot {
    if (destroyed || state.tourActive) return getSnapshot();
    if (steps !== 6 && steps !== 16 && steps !== 32) return getSnapshot();
    if (steeringCrnSteps === steps) {
      if (state.activeView === 'steering') {
        ctrlView3CrnSteps.syncActive(String(steeringCrnSteps) as '6' | '16' | '32', state.tourActive);
      }
      return getSnapshot();
    }
    steeringCrnSteps = steps;
    if (state.activeView === 'steering') {
      rebuild3DView(false);
    } else {
      syncHeaderControlsInPlace();
    }
    return getSnapshot();
  }

  function syncDrawer(): void {
    const activeSession = getActiveSession();
    const branch = activeSession.getActiveBranch();
    if (!state.tourActive && faultOwner &&
        (faultOwner.branch !== branch || faultOwner.revision !== branch.revision)) {
      drawerActiveFaultId = null;
      drawerFaultComparison = null;
      faultOwner = null;
    }
    const activeCoord =
      state.tourActive && activeTourRuntime?.activeCoord
        ? activeTourRuntime.activeCoord
        : inspectionSession().getActiveBranch().lastCoord;
    drawerHandle.update({
      open: state.drawerOpen,
      activeTab: state.drawerTab,
      ledgerGroupFilter: drawerLedgerFilter,
      activeLawfulProbe: drawerActiveProbe,
      activeFaultId: state.tourActive ? null : drawerActiveFaultId,
      lastInvariantReport: branch.lastInvariantReport ?? null,
      polishUnlocked: drawerPolishUnlocked,
      appState: state,
      coord: activeCoord,
      activeSchedulePresetId: drawerSchedulePresetId,
      activeFaultComparison: state.tourActive ? null : drawerFaultComparison,
      activeScene: currentScene3D,
      macroShowXRayTint,
    });
  }

  function setXRayPrecisionTintInternal(enabled: boolean): void {
    if (state.tourActive) return;
    const next = Boolean(enabled);
    if (macroShowXRayTint === next) return;
    macroShowXRayTint = next;
    if (state.activeView === 'macro') {
      rebuild3DView(false);
    } else {
      syncStageInteractiveStrip();
      syncDrawer();
    }
  }

  function refreshActiveView(refitCamera: boolean, requestNextFrame = true): void {
    if (isSigmaSpatial3DView(state.activeView)) {
      rebuild3DView(refitCamera, false, undefined, requestNextFrame);
    } else {
      renderActive2DView();
    }
  }

  // --------------------------------------------------------------------------
  // 4.11 State Mutation Handlers (All Cancel In-Flight Mode D Cleanly!)
  // --------------------------------------------------------------------------
  function syncStateFromActiveBranch(): void {
    const branch = session.getActiveBranch();
    state = Object.freeze({
      ...state,
      modelScale: branch.modelScale,
      mode: branch.mode,
      policy: branch.policy,
      activeBranchId: branch.branchId,
      modeDRequestGenId: session.currentRequestGenId(),
    });
    drawerSchedulePresetId = branch.modelScale === '8b' ? 'ms_susreg_8b' : 'ms_susreg_3b';
  }

  function setViewInternal(viewId: SigmaViewId): SigmaSpatialDebugSnapshot {
    if (destroyed) return getSnapshot();
    const valid = SIGMA_VIEW_DESCRIPTORS.some((d) => d.id === viewId);
    if (!valid) return getSnapshot();

    const changed = state.activeView !== viewId;
    if (!state.tourActive && viewId !== 'representation' && drilldown) {
      drilldown = null;
      representationSlotIndex = 0;
    }
    if (changed) {
      stopPlayback(false);
      if (modeARunning) cancelModeAInternal(false);
      if (state.modeDRunning) cancelModeDInternal(false);
    }

    state = Object.freeze({
      ...state,
      activeView: viewId,
      hoverPick: null,
      selectedPick: changed ? null : state.selectedPick,
    });

    if (isSigmaSpatial3DView(viewId)) {
      rebuild3DView(changed || cameraPose === null);
    } else {
      renderActive2DView();
    }
    syncUrlFromState();
    return getSnapshot();
  }

  function shouldStepModeACoop(branch: SigmaBranchState): boolean {
    return (
      (branch.mode === 'A' && modeANumSteps > 8) ||
      (branch.mode === 'A_prime' &&
        branch.policy.hfRevision !== 'december' &&
        modeANumStepsExplicit &&
        modeANumSteps > 8)
    );
  }

  function setScaleInternal(
    scale: SigmaModelScale,
    resolution?: SigmaConfigSwitchResolution,
  ): SigmaSpatialDebugSnapshot {
    if (destroyed || (scale !== '3b' && scale !== '8b')) return getSnapshot();
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    if (state.modelScale !== scale) {
      const activeBranch = session.getActiveBranch();
      const effectiveRes: SigmaConfigSwitchResolution =
        resolution ??
        (activeBranch.isFaultBranch
          ? 'clean_reset'
          : session.listBranches().length < MAX_SIGMA_BRANCHES
            ? 'cow_fork'
            : 'deterministic_replay');
      const nextBranch = session.requestConfigSwitch(
        { modelScale: scale },
        effectiveRes,
        { replaceOldestDerived: true, activate: true },
      );
      const shouldStepCoop =
        (effectiveRes === 'cow_fork' || effectiveRes === 'clean_reset') &&
        shouldStepModeACoop(nextBranch);
      if ((effectiveRes === 'cow_fork' || effectiveRes === 'clean_reset') && !shouldStepCoop) {
        stepBranchOnceForMode(nextBranch, state);
      }
      macroFocusLayerIndex = scale === '8b' ? 17 : 13;
      macroAblateLayerIndex = null;
      lockedRepresentationBasis = null;
      representationSlotIndex = undefined;
      a06DragAmount = 0;
      a45DragAmount = 0;
      specKvForcedScissorA = null;
      clearModeDCachedUiResults();
      cancelCameraFlight();
      syncStateFromActiveBranch();
      refreshActiveView(state.activeView === 'macro');
      syncUrlFromState();
      if (shouldStepCoop) {
        void runModeACooperativeInternal();
      }
    } else {
      syncHeaderControlsInPlace();
    }
    return getSnapshot();
  }

  function setModeInternal(
    mode: SigmaMode,
    resolution?: SigmaConfigSwitchResolution,
  ): SigmaSpatialDebugSnapshot {
    if (destroyed) return getSnapshot();
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    if (state.mode !== mode) {
      const activeBranch = session.getActiveBranch();
      const effectiveRes: SigmaConfigSwitchResolution =
        resolution ??
        (activeBranch.isFaultBranch
          ? 'clean_reset'
          : session.listBranches().length < MAX_SIGMA_BRANCHES
            ? 'cow_fork'
            : 'clean_reset');
      const nextBranch = session.requestConfigSwitch(
        { mode },
        effectiveRes,
        { replaceOldestDerived: true, activate: true },
      );
      const shouldStepCoop = mode !== 'D' && shouldStepModeACoop(nextBranch);
      if (mode !== 'D' && !shouldStepCoop) {
        stepBranchOnceForMode(nextBranch, state);
      }
      clearModeDCachedUiResults();
      cancelCameraFlight();
      syncStateFromActiveBranch();
      refreshActiveView(false);
      syncUrlFromState();
      if (shouldStepCoop) {
        void runModeACooperativeInternal();
      }
    }
    return getSnapshot();
  }

  function applyPolicySwitchInternal(policyPatch: Partial<SigmaExecutionPolicy>): void {
    if (state.tourActive) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    session.requestConfigSwitch({ policy: policyPatch }, 'deterministic_replay');
    clearModeDCachedUiResults();
    syncStateFromActiveBranch();
    refreshActiveView(false);
    syncUrlFromState();
  }

  function setPruneLayerNLInternal(pruned: boolean): void {
    if (state.tourActive) return;
    if (state.policy.pruneLayerNL === pruned) return;
    applyPolicySwitchInternal({ pruneLayerNL: pruned });
  }

  function setDisableOutputPriorInternal(disableOutputPrior: boolean): void {
    if (state.tourActive) return;
    if (state.policy.disableOutputPrior === disableOutputPrior) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    session.requestConfigSwitch({ disableOutputPrior }, 'deterministic_replay');
    clearModeDCachedUiResults();
    syncStateFromActiveBranch();
    refreshActiveView(false);
    syncUrlFromState();
  }

  function setRepresentationStageInternal(
    stage: SigmaRepresentationStage,
  ): SigmaSpatialDebugSnapshot {
    if (stage !== 'readout' && stage !== 'unfold' && stage !== 'geometry') return getSnapshot();
    const switchedView = state.activeView !== 'representation';
    if (switchedView) {
      stopPlayback(false);
      if (modeARunning) cancelModeAInternal(false);
    }
    if (state.modeDRunning) cancelModeDInternal(false);
    const stageChanged = state.representationStage !== stage;
    a06DragAmount = 0;
    lockedRepresentationBasis = null;
    state = Object.freeze({
      ...state,
      activeView: 'representation',
      representationStage: stage,
      hoverPick: null,
      selectedPick: switchedView || stageChanged ? null : state.selectedPick,
    });
    rebuild3DView(switchedView || stageChanged);
    if (switchedView) syncUrlFromState();
    return getSnapshot();
  }

  function setRepresentationBasisInternal(basisMode: SigmaBasisMode): void {
    if (state.representationBasisMode === basisMode) return;
    lockedRepresentationBasis = null;
    a06DragAmount = 0;
    state = Object.freeze({ ...state, representationBasisMode: basisMode });
    if (state.activeView === 'representation') {
      rebuild3DView(false);
    } else {
      syncHeaderControlsInPlace();
    }
  }

  function setRepresentationA11Internal(on: boolean): SigmaSpatialDebugSnapshot {
    if (state.modeDRunning) cancelModeDInternal(false);
    const switchedView = state.activeView !== 'representation';
    state = Object.freeze({
      ...state,
      activeView: 'representation',
      representationStage: switchedView ? 'readout' : state.representationStage,
      representationShowA11: Boolean(on),
    });
    rebuild3DView(switchedView);
    return getSnapshot();
  }

  function applyA06DualPathDrag(amount: number, coalesceToRaf = false): void {
    a06DragAmount = clamp(amount, -1.0, 1.0);
    if (
      Math.abs(a06DragAmount) > 1e-4 &&
      lockedRepresentationBasis === null &&
      currentScene3D?.viewData.kind === 'representation'
    ) {
      lockedRepresentationBasis = currentScene3D.viewData.basis;
    } else if (Math.abs(a06DragAmount) <= 1e-4) {
      lockedRepresentationBasis = null;
    }
    if (state.activeView === 'representation') {
      if (coalesceToRaf) {
        ctrlA06Drag.syncValue(a06DragAmount, formatSigmaFixed(a06DragAmount, 2), state.tourActive);
        pendingA06SliderRebuild = true;
        scheduler.requestFrame();
      } else {
        pendingA06SliderRebuild = false;
        rebuild3DView(false);
      }
    }
  }

  function setSteeringSubtabInternal(subtab: SigmaSteeringSubtab): SigmaSpatialDebugSnapshot {
    if (subtab !== 'cfg' && subtab !== 'score_temp' && subtab !== 'self_cond' && subtab !== 'sampler') {
      return getSnapshot();
    }
    const switchedView = state.activeView !== 'steering';
    if (switchedView) {
      stopPlayback(false);
      if (modeARunning) cancelModeAInternal(false);
    }
    if (state.modeDRunning) cancelModeDInternal(false);
    const subtabChanged = state.steeringSubtab !== subtab;
    state = Object.freeze({
      ...state,
      activeView: 'steering',
      steeringSubtab: subtab,
      hoverPick: null,
    });
    rebuild3DView(switchedView || subtabChanged);
    if (switchedView) syncUrlFromState();
    return getSnapshot();
  }

  function setSteeringParamsInternal(
    w: number,
    tau: number,
    skipDiskWhileDragging = false,
    coalesceSliderToRaf = false,
  ): SigmaSpatialDebugSnapshot {
    const safeW = clamp(w, 1.0, 4.0);
    const safeTau = clamp(tau, 0.25, 1.0);
    const paramsChanged =
      Math.abs(safeW - state.steeringW) > 1e-6 || Math.abs(safeTau - state.steeringTau) > 1e-6;
    const clearedInversion = !skipDiskWhileDragging && steeringLastInversion !== null;
    if (!paramsChanged && !clearedInversion) {
      return getSnapshot();
    }
    if (!skipDiskWhileDragging) {
      steeringLastInversion = null;
    }
    state = Object.freeze({
      ...state,
      steeringW: safeW,
      steeringTau: safeTau,
    });
    if (state.activeView === 'steering') {
      if (skipDiskWhileDragging) {
        ctrlSteeringW.syncValue(safeW, formatSigmaFixed(safeW, 2), state.tourActive);
        ctrlSteeringTau.syncValue(safeTau, formatSigmaFixed(safeTau, 2), state.tourActive);
        pendingSteeringDragRebuild = true;
        scheduler.requestFrame();
      } else if (coalesceSliderToRaf) {
        ctrlSteeringW.syncValue(safeW, formatSigmaFixed(safeW, 2), state.tourActive);
        ctrlSteeringTau.syncValue(safeTau, formatSigmaFixed(safeTau, 2), state.tourActive);
        pendingSteeringSliderRebuild = true;
        scheduler.requestFrame();
      } else {
        pendingSteeringDragRebuild = false;
        pendingSteeringSliderRebuild = false;
        rebuild3DView(false, false);
      }
    } else {
      syncHeaderControlsInPlace();
    }
    return getSnapshot();
  }

  function setSteeringSamplerInternal(sampler: SigmaSamplerKind): void {
    if (state.steeringSampler === sampler) return;
    state = Object.freeze({ ...state, steeringSampler: sampler });
    if (state.activeView === 'steering') {
      rebuild3DView(false);
    } else {
      syncHeaderControlsInPlace();
    }
  }

  function setFormationAxisInternal(axis: SigmaFormationZAxisMode): SigmaSpatialDebugSnapshot {
    if (axis !== 'trajectory' && axis !== 'stability') return getSnapshot();
    const switchedView = state.activeView !== 'formation';
    if (switchedView) {
      stopPlayback(false);
      if (modeARunning) cancelModeAInternal(false);
    }
    if (state.modeDRunning) cancelModeDInternal(false);
    state = Object.freeze({
      ...state,
      activeView: 'formation',
      formationAxis: axis,
    });
    // True Z-data-buffer swap: NEVER rotate or refit camera when already on View 4!
    rebuild3DView(switchedView);
    if (switchedView) syncUrlFromState();
    return getSnapshot();
  }

  function setCommitStrideInternal(strideS: number): SigmaSpatialDebugSnapshot {
    const clamped = Math.max(1, Math.min(8, Math.trunc(strideS)));
    if (state.commitStrideS === clamped) return getSnapshot();
    const blockSize = session.getWeightsForScale(state.modelScale).config.blockSize;
    if (clamped >= blockSize) {
      a45DragAmount = 0;
    }
    state = Object.freeze({ ...state, commitStrideS: clamped });
    if (state.activeView === 'formation') {
      rebuild3DView(false);
    } else if (state.activeView === 'masks') {
      renderActive2DView();
    } else {
      syncHeaderControlsInPlace();
    }
    return getSnapshot();
  }

  function setFormationSourceInternal(source: SigmaTrajectorySource): SigmaSpatialDebugSnapshot {
    if (source !== 'ExactMiniature' && source !== 'AnalyticPosterior') return getSnapshot();
    const switchedView = state.activeView !== 'formation';
    if (switchedView) {
      stopPlayback(false);
      if (modeARunning) cancelModeAInternal(false);
    }
    if (state.modeDRunning) cancelModeDInternal(false);
    state = Object.freeze({
      ...state,
      activeView: 'formation',
      formationSource: source,
    });
    rebuild3DView(switchedView);
    if (switchedView) syncUrlFromState();
    return getSnapshot();
  }

  function applyA45DoomedSlotDrag(amount: number, coalesceToRaf = false): void {
    a45DragAmount = clamp(amount, -1.0, 1.0);
    if (state.activeView === 'formation') {
      if (coalesceToRaf) {
        ctrlA45Drag.syncValue(a45DragAmount, formatSigmaFixed(a45DragAmount, 2), state.tourActive);
        pendingA45SliderRebuild = true;
        scheduler.requestFrame();
      } else {
        pendingA45SliderRebuild = false;
        rebuild3DView(false);
      }
    }
  }

  function setMasksKindInternal(maskKind: SigmaMaskKind): void {
    state = Object.freeze({ ...state, masksKind: maskKind });
    masksSelectedCell = null;
    if (state.activeView === 'masks') {
      renderActive2DView();
    } else {
      syncHeaderControlsInPlace();
    }
  }

  function setMasksLayerModeInternal(layerMode: SigmaMasksLayerMode): void {
    state = Object.freeze({ ...state, masksLayerMode: layerMode });
    if (state.activeView === 'masks') {
      renderActive2DView();
    } else {
      syncHeaderControlsInPlace();
    }
  }

  function setSpecScheduleInternal(schedule: SigmaModeCSchedule): void {
    if (state.tourActive) return;
    if (state.policy.modeCSchedule === schedule) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    session.requestConfigSwitch({ modeCSchedule: schedule }, 'deterministic_replay');
    specKvForcedScissorA = null;
    clearModeDCachedUiResults();
    syncStateFromActiveBranch();
    if (state.activeView === 'spec_kv') {
      renderActive2DView();
    } else {
      syncHeaderControlsInPlace();
      syncDock();
      syncDrawer();
    }
    syncUrlFromState();
  }

  function setSpecDrafterInternal(drafter: SigmaModeCDrafterMode): void {
    if (state.tourActive) return;
    if (state.policy.modeCDrafter === drafter) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    session.requestConfigSwitch({ modeCDrafter: drafter }, 'deterministic_replay');
    specKvForcedScissorA = null;
    clearModeDCachedUiResults();
    syncStateFromActiveBranch();
    if (state.activeView === 'spec_kv') {
      renderActive2DView();
    } else {
      syncHeaderControlsInPlace();
      syncDock();
      syncDrawer();
    }
    syncUrlFromState();
  }

  function setModeDLCandInternal(lCand: SigmaModeDCandidateLen): void {
    if (lCand !== 8 && lCand !== 16 && lCand !== 32) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    modeDSelectedCandidateId = 'cand_active';
    modeDSelectedCandidateTokens = buildModeDCandidateTokens(lCand);
    clearModeDCachedUiResults();
    state = Object.freeze({ ...state, modeDLCand: lCand });
    if (state.activeView === 'mode_d') {
      renderActive2DView();
    } else {
      syncHeaderControlsInPlace();
    }
  }

  function setModeDKappaFbInternal(kappaFb: SigmaModeDKappaFb): void {
    if (kappaFb !== 1 && kappaFb !== 2) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    clearModeDCachedUiResults();
    state = Object.freeze({ ...state, modeDKappaFb: kappaFb });
    if (state.activeView === 'mode_d') {
      renderActive2DView();
    } else {
      syncHeaderControlsInPlace();
    }
  }

  function setModeDScaleInternal(scaleMode: SigmaModeDScaleMode): void {
    state = Object.freeze({ ...state, modeDScale: scaleMode });
    if (state.activeView === 'mode_d') {
      renderActive2DView();
    } else {
      syncHeaderControlsInPlace();
    }
  }

  function openDrawerInternal(
    open?: boolean,
    tab?: SigmaDrawerTabId,
  ): SigmaSpatialDebugSnapshot {
    const nextOpen = open !== undefined ? Boolean(open) : !state.drawerOpen;
    const nextTab = tab ?? state.drawerTab;
    state = Object.freeze({
      ...state,
      drawerOpen: nextOpen,
      drawerTab: nextTab,
    });
    syncHeaderControlsInPlace();
    syncDrawer();
    if (isSigmaSpatial3DView(state.activeView)) {
      updateOverlayOnly();
    }
    return getSnapshot();
  }

  function setDrawerTabInternal(tab: SigmaDrawerTabId): SigmaSpatialDebugSnapshot {
    state = Object.freeze({
      ...state,
      drawerTab: tab,
    });
    syncDrawer();
    return getSnapshot();
  }

  // --------------------------------------------------------------------------
  // 4.12 3-Clock Timeline & CoW Branch Operations
  // --------------------------------------------------------------------------
  function inspect(window: number, step: number, fromAnimationFrame = false): void {
    const b = session.getActiveBranch();
    cursors.set(b, { revision: b.revision, window, step });
    refreshActiveView(false, !fromAnimationFrame);
    syncUrlFromState();
  }

  function scrubWindowInternal(winIdx: number): void {
    if (state.tourActive || state.modeDRunning || modeARunning) return;
    stopPlayback(false);
    const b = session.getActiveBranch();
    if (b.mode === 'D' || b.mode === 'B') return;
    const safeWin = Number.isFinite(winIdx) ? Math.trunc(winIdx) : 0;
    const w = Math.max(0, Math.min(safeWin, b.windowIndex));
    inspect(w, b.mode === 'C' ? w : 0);
  }

  function scrubStepInternal(stepIdx: number): void {
    if (state.tourActive || state.modeDRunning || modeARunning) return;
    stopPlayback(false);
    const b = session.getActiveBranch();
    const max = b.mode === 'B' || b.mode === 'C' ? computeBranchMaxStep(b)
      : computeBranchMaxStep(inspectionSession().getActiveBranch());
    const safeStep = Number.isFinite(stepIdx) ? Math.trunc(stepIdx) : 0;
    const step = Math.max(0, Math.min(safeStep, max));
    inspect(b.mode === 'C' ? step : cursor(b).window, step);
  }

  function stepBackInternal(): void {
    if (state.tourActive || state.modeDRunning || modeARunning) return;
    stopPlayback(false);
    const b = session.getActiveBranch();
    const c = cursor(b);
    if (c.step > 0) inspect(b.mode === 'C' ? c.step - 1 : c.window, c.step - 1);
    else if (c.window && (b.mode === 'A' || b.mode === 'A_prime')) {
      cursors.set(b, { ...c, window: c.window - 1 });
      inspect(c.window - 1, computeBranchMaxStep(inspectionSession().getActiveBranch()));
    }
  }

  function advanceInspection(): boolean {
    const b = session.getActiveBranch();
    const c = cursor(b);
    const max = b.mode === 'B' || b.mode === 'C' ? computeBranchMaxStep(b)
      : computeBranchMaxStep(inspectionSession().getActiveBranch());
    if (c.step < max) inspect(b.mode === 'C' ? c.step + 1 : c.window, c.step + 1);
    else if (c.window < b.windowIndex && b.mode !== 'D' && b.mode !== 'B') {
      const nextWin = c.window + 1;
      inspect(nextWin, b.mode === 'C' ? nextWin : 0);
    } else return false;
    return true;
  }

  function hasPlayableBranchHistory(b: SigmaBranchState): boolean {
    if (b.mode === 'B' || b.mode === 'D') return computeBranchMaxStep(b) > 0;
    if (b.mode === 'C') return b.windowIndex > 0;
    return b.windowIndex >= 1 && (b.windowIndex > 1 || computeBranchMaxStep(b) > 0);
  }

  function schedule2DPlaybackTick(): void {
    if (playback2DTimer !== null) {
      clearTimeout(playback2DTimer);
      playback2DTimer = null;
    }
    if (
      destroyed ||
      !isPlaying ||
      state.tourActive ||
      state.modeDRunning ||
      modeARunning ||
      !isSigmaNative2DView(state.activeView)
    ) {
      return;
    }
    const delayMs = playbackDwellActive ? LOOP_END_DWELL_MS : PLAYBACK_STEP_INTERVAL_MS;
    playback2DTimer = setTimeout(() => {
      playback2DTimer = null;
      if (
        destroyed ||
        !isPlaying ||
        state.tourActive ||
        state.modeDRunning ||
        modeARunning ||
        !isSigmaNative2DView(state.activeView)
      ) {
        return;
      }
      tickPlaybackStep();
      if (isPlaying && isSigmaNative2DView(state.activeView)) {
        schedule2DPlaybackTick();
      }
    }, delayMs);
  }

  function tickPlaybackStep(fromAnimationFrame = false): void {
    if (destroyed || !isPlaying || state.tourActive || state.modeDRunning || modeARunning) {
      stopPlayback(true);
      return;
    }
    const b = session.getActiveBranch();
    if (!hasPlayableBranchHistory(b)) {
      stopPlayback(true);
      return;
    }
    const c = cursor(b);

    // End-of-trajectory loop dwell elapsed -> wrap back to start via advanceTimelineCursor
    if (playbackDwellActive) {
      playbackDwellActive = false;
      if (!playbackLoop) {
        stopPlayback(true);
        return;
      }
      const wrapRes = advanceTimelineCursor(1, 1, true);
      if (b.mode === 'A' || b.mode === 'A_prime') {
        inspect(b.windowIndex >= 1 ? 1 : 0, wrapRes.nextIndex, fromAnimationFrame);
      } else if (b.mode === 'C') {
        inspect(wrapRes.nextIndex, wrapRes.nextIndex, fromAnimationFrame);
      } else {
        inspect(b.windowIndex, wrapRes.nextIndex, fromAnimationFrame);
      }
      return;
    }

    if (b.mode === 'B' || b.mode === 'D') {
      const max = computeBranchMaxStep(b);
      const res = advanceTimelineCursor(c.step, max, playbackLoop);
      inspect(b.windowIndex, res.nextIndex, fromAnimationFrame);
      if (res.shouldStop) {
        stopPlayback(true);
      } else if (res.reachedEnd && playbackLoop) {
        playbackDwellActive = true;
      }
      return;
    }

    if (b.mode === 'C') {
      const max = b.windowIndex;
      const res = advanceTimelineCursor(c.window, max, playbackLoop);
      inspect(res.nextIndex, res.nextIndex, fromAnimationFrame);
      if (res.shouldStop) {
        stopPlayback(true);
      } else if (res.reachedEnd && playbackLoop) {
        playbackDwellActive = true;
      }
      return;
    }

    // Mode A / A'
    if (c.window < b.windowIndex) {
      const curWinMax = computeBranchMaxStep(inspectionSession().getActiveBranch());
      if (c.step < curWinMax) {
        inspect(c.window, c.step + 1, fromAnimationFrame);
        return;
      }
      const nextWin = c.window + 1;
      inspect(nextWin, 0, fromAnimationFrame);
      if (nextWin >= b.windowIndex && computeBranchMaxStep(b) <= 0) {
        if (playbackLoop) {
          playbackDwellActive = true;
        } else {
          stopPlayback(true);
        }
      }
      return;
    }

    // In tip window (`c.window >= b.windowIndex`)
    const tipMax = computeBranchMaxStep(b);
    const res = advanceTimelineCursor(c.step, tipMax, playbackLoop);
    if (res.wrapped) {
      inspect(b.windowIndex >= 1 ? 1 : 0, res.nextIndex, fromAnimationFrame);
    } else {
      inspect(b.windowIndex, res.nextIndex, fromAnimationFrame);
      if (res.shouldStop) {
        stopPlayback(true);
      } else if (res.reachedEnd && playbackLoop) {
        playbackDwellActive = true;
      }
    }
  }

  function handleExecutionBoundary(error: unknown): boolean {
    if (!(error instanceof RangeError) || !/budget|capacity|full/.test(error.message)) return false;
    stopPlayback(false);
    midSessionGuardNotice = error.message + ' Inspect history or reset.';
    syncDock();
    return true;
  }

  function stepForwardInternal(): void {
    if (state.tourActive || state.modeDRunning || modeARunning) return;
    stopPlayback(false);
    if (advanceInspection()) return;
    const active = session.getActiveBranch();
    if (sigmaAtCapacity(active)) return;
    if (active.mode === 'D') { void runModeDAsyncInternal(); return; }
    if (shouldStepModeACoop(active)) {
      void runModeACooperativeInternal();
      return;
    }
    try { stepBranchOnceForMode(active, state); }
    catch (error) {
      if (!handleExecutionBoundary(error)) throw error;
      return;
    }
    clearModeDCachedUiResults();
    syncStateFromActiveBranch();
    refreshActiveView(false);
    syncUrlFromState();
  }

  function togglePlaybackInternal(): SigmaSpatialDebugSnapshot {
    if (destroyed || state.tourActive || state.modeDRunning) return getSnapshot();
    if (modeARunning) {
      cancelModeAInternal(true);
      return getSnapshot();
    }
    if (isPlaying) {
      stopPlayback(true);
      return getSnapshot();
    }
    const b = session.getActiveBranch();
    if (!hasPlayableBranchHistory(b)) {
      return getSnapshot();
    }
    const c = cursor(b);
    // Auto-rewind to start of recorded trajectory when paused at the branch tip (BUG-2a/2b).
    if (b.mode === 'B' || b.mode === 'D') {
      const startStep = resolvePlayStartIndex(c.step, computeBranchMaxStep(b));
      if (startStep !== c.step) {
        inspect(b.windowIndex, startStep);
      }
    } else if (b.mode === 'C') {
      const startWin = resolvePlayStartIndex(c.window, b.windowIndex);
      if (startWin !== c.window) {
        inspect(startWin, startWin);
      }
    } else {
      const tipMax = computeBranchMaxStep(b);
      if (c.window >= b.windowIndex && c.step >= tipMax) {
        const startStep = resolvePlayStartIndex(c.step, tipMax);
        const startWin = b.windowIndex >= 1 ? 1 : 0;
        inspect(startWin, startStep);
      }
    }

    isPlaying = true;
    playbackAccumMs = 0;
    playbackDwellActive = false;
    if (isSigmaSpatial3DView(state.activeView)) {
      scheduler.setContinuousReason('playback', true);
    } else {
      // Native-2D Views 5–7 replay recorded history via lightweight timer (ZERO WebGL2 RAF wake, ZERO window mutation).
      schedule2DPlaybackTick();
    }
    syncDock();
    return getSnapshot();
  }

  function setPlaybackLoopInternal(nextLoop: boolean): SigmaSpatialDebugSnapshot {
    if (destroyed || state.tourActive) return getSnapshot();
    playbackLoop = Boolean(nextLoop);
    if (!playbackLoop && playbackDwellActive) {
      stopPlayback(false);
    }
    syncDock();
    return getSnapshot();
  }

  function forkActiveBranchInternal(label?: string): void {
    if (state.tourActive) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    const branches = session.listBranches();
    if (branches.length >= MAX_SIGMA_BRANCHES) return;
    const active = session.getActiveBranch();
    session.forkBranch(active.branchId, label ?? `Fork ${branches.length}`, { activate: true });
    syncStateFromActiveBranch();
    refreshActiveView(false);
    syncUrlFromState();
  }

  function switchBranchInternal(branchId: string): void {
    if (state.tourActive) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    session.setActiveBranch(branchId);
    lockedRepresentationBasis = null;
    representationSlotIndex = undefined;
    a06DragAmount = 0;
    a45DragAmount = 0;
    specKvForcedScissorA = null;
    clearModeDCachedUiResults();
    syncStateFromActiveBranch();
    refreshActiveView(state.activeView === 'macro');
    syncUrlFromState();
  }

  function evictBranchInternal(branchId: string): void {
    if (state.tourActive) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    session.evictBranch(branchId);
    clearModeDCachedUiResults();
    syncStateFromActiveBranch();
    refreshActiveView(false);
    syncUrlFromState();
  }

  function resetSessionInternal(): void {
    if (state.tourActive) return;
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    const nextBranch = session.requestConfigSwitch(
      { modelScale: state.modelScale, mode: state.mode, policy: state.policy },
      'clean_reset',
    );
    const shouldStepCoop = nextBranch.mode !== 'D' && shouldStepModeACoop(nextBranch);
    if (nextBranch.mode !== 'D' && !shouldStepCoop) {
      stepBranchOnceForMode(nextBranch, state);
    }
    macroAblateLayerIndex = null;
    a06DragAmount = 0;
    a45DragAmount = 0;
    lockedRepresentationBasis = null;
    representationSlotIndex = undefined;
    specKvForcedScissorA = null;
    clearModeDCachedUiResults();
    syncStateFromActiveBranch();
    refreshActiveView(true);
    syncUrlFromState();
    if (shouldStepCoop) {
      void runModeACooperativeInternal();
    }
  }

  function resolvePendingMidSessionSwitch(resolution: SigmaConfigSwitchResolution): void {
    if (state.tourActive) return;
    const change = pendingMidSessionSwitch;
    pendingMidSessionSwitch = null;
    midSessionGuardNotice = null;
    if (!change) {
      syncDock();
      return;
    }
    stopPlayback(false);
    cancelModeAInternal(false);
    cancelModeDInternal(false);
    const nextBranch = session.requestConfigSwitch(change, resolution, {
      replaceOldestDerived: true,
      activate: true,
    });
    const shouldStepCoop =
      (resolution === 'cow_fork' || resolution === 'clean_reset') &&
      nextBranch.mode !== 'D' &&
      shouldStepModeACoop(nextBranch);
    if ((resolution === 'cow_fork' || resolution === 'clean_reset') && nextBranch.mode !== 'D' && !shouldStepCoop) {
      stepBranchOnceForMode(nextBranch, state);
    }
    clearModeDCachedUiResults();
    syncStateFromActiveBranch();
    refreshActiveView(false);
    syncUrlFromState();
    if (shouldStepCoop) {
      void runModeACooperativeInternal();
    }
  }

  // --------------------------------------------------------------------------
  // 4.13 `A-76` 20-Beat Guided Tour Controller & Tier-2 Drawer Polish Hooks
  // --------------------------------------------------------------------------
  function captureFullFreeExploreSnapshot(): SigmaFreeExploreRestoreState {
    const base = captureSigmaFreeExploreRestoreState(state, session);
    return {
      ...base,
      macroFocusLayerIndex,
      macroAblateLayerIndex,
      macroOpeningBeatMorph,
      extraUiState: {
        macroShowXRayTint,
        a06DragAmount,
        representationSlotIndex: representationSlotIndex ?? null,
        steeringTimeGrid,
        steeringCrnSteps,
        modeANumSteps,
        modeANumStepsExplicit,
        a45DragAmount,
        formationShowParadigmCompare,
        masksInspectedHead,
        masksSelectedCell,
        specKvForcedScissorA,
        modeDSelectedCandidateId,
        modeDSelectedCandidateTokens: modeDSelectedCandidateTokens
          ? [...modeDSelectedCandidateTokens]
          : null,
        modeDRooflineMetric,
        drawerSchedulePresetId,
      },
    };
  }

  function captureFreeExploreTransient(): FreeExploreTransientRestore {
    return {
      cameraPose: cameraPose ? cloneCameraPose(cameraPose) : null,
      lockedRepresentationBasis,
      steeringLastInversion,
      modeDLastResult,
      modeDReplicateResult,
      modeDShuffleResult,
      modeDRankedCandidates,
      hoverPick: state.hoverPick,
      selectedPick: state.selectedPick,
    };
  }

  function applyTourRuntimeState(runtimeState: SigmaTourRuntimeState): void {
    activeTourRuntime = runtimeState;
    const beat = runtimeState.currentBeat;
    const tourSession = runtimeState.tourSession;
    const prevView = state.activeView;
    const prevScale = state.modelScale;
    const prevStage = state.representationStage;
    const prevSubtab = state.steeringSubtab;
    const beatPatch = buildSigmaAppStatePatchFromBeat(beat);
    const beatOpts = beat.sceneOptions;
    const activeTourBranch = tourSession?.getActiveBranch();

    // Sync view-specific extended UI mirrors from the canonical beat options
    if (beat.viewId === 'macro') {
      macroOpeningBeatMorph =
        beatOpts.openingBeatMorph ?? DEFAULT_SIGMA_MACRO_SCENE_OPTIONS.openingBeatMorph;
      macroFocusLayerIndex =
        beatOpts.focusLayerIndex ??
        (beat.scale === '8b' ? 17 : DEFAULT_SIGMA_MACRO_SCENE_OPTIONS.focusLayerIndex);
      macroAblateLayerIndex =
        beatOpts.ablateLayerIndex !== undefined ? beatOpts.ablateLayerIndex : null;
      macroShowXRayTint = Boolean(
        beatOpts.showXRayPrecisionTint ?? DEFAULT_SIGMA_MACRO_SCENE_OPTIONS.showXRayPrecisionTint,
      );
    } else if (beat.viewId === 'representation') {
      representationSlotIndex = beatOpts.slotIndex;
      lockedRepresentationBasis = null;
      a06DragAmount =
        beatOpts.dragDeltaZ && beatOpts.dragDeltaZ.length > 0 ? beatOpts.dragDeltaZ[0]! : 0;
    } else if (beat.viewId === 'steering') {
      steeringTimeGrid = 'G2_uniform_gamma';
      steeringCrnSteps = 6;
      steeringLastInversion = null;
    } else if (beat.viewId === 'formation') {
      formationShowParadigmCompare = Boolean(beatOpts.showParadigmCompare);
      a45DragAmount =
        beatOpts.dragDeltaZ && beatOpts.dragDeltaZ.length > 0 ? beatOpts.dragDeltaZ[0]! : 0;
    } else if (beat.viewId === 'masks') {
      masksInspectedHead = 0;
      masksSelectedCell = null;
    } else if (beat.viewId === 'spec_kv') {
      specKvForcedScissorA =
        beatOpts.specKvForcedScissorA !== undefined ? beatOpts.specKvForcedScissorA : null;
    } else if (beat.viewId === 'mode_d') {
      modeDRooflineMetric = beat.beatIndex === 19 ? 'flops' : 'bytes';
      if (runtimeState.handoffCandidateIds && runtimeState.handoffCandidateIds.length > 0) {
        modeDSelectedCandidateId = 'tour_v4_handoff';
        modeDSelectedCandidateTokens = [...runtimeState.handoffCandidateIds];
      }
      modeDLastResult = (runtimeState.lastModeDResult as SigmaModeDResultEx | null) ?? null;
      modeDProgress = null;
      modeDReplicateResult = null;
      modeDShuffleResult = null;
      modeDRankedCandidates = null;
    }

    const basePolicy = activeTourBranch?.policy ?? state.policy;
    const effectivePolicy: SigmaExecutionPolicy = Object.freeze({
      ...basePolicy,
      ...(beatOpts.pruneLayerNL !== undefined ? { pruneLayerNL: beatOpts.pruneLayerNL } : {}),
      ...(beatOpts.disableOutputPrior !== undefined
        ? { disableOutputPrior: beatOpts.disableOutputPrior }
        : {}),
      ...(beatOpts.terminalMapBypass !== undefined
        ? { terminalMapBypass: beatOpts.terminalMapBypass }
        : {}),
      ...(beatOpts.modeCSchedule !== undefined ? { modeCSchedule: beatOpts.modeCSchedule } : {}),
      ...(beatOpts.modeCDrafter !== undefined ? { modeCDrafter: beatOpts.modeCDrafter } : {}),
      ...(beatOpts.dmdVariant !== undefined ? { dmdVariant: beatOpts.dmdVariant } : {}),
    });

    drawerSchedulePresetId = beat.scale === '8b' ? 'ms_susreg_8b' : 'ms_susreg_3b';

    state = Object.freeze({
      ...state,
      ...beatPatch,
      activeView: beat.viewId,
      modelScale: beat.scale,
      mode: beat.mode,
      policy: effectivePolicy,
      activeBranchId: activeTourBranch?.branchId ?? state.activeBranchId,
      tourActive: true,
      tourBeatIndex: runtimeState.beatIndex,
      modeDRunning: false,
      hoverPick: null,
      selectedPick: null,
    });

    // Render Tour Banner BEFORE measuring viewport height for 3D camera fit
    syncTourBanner();

    if (isSigmaSpatial3DView(beat.viewId)) {
      const shouldRefit =
        prevView !== beat.viewId ||
        prevScale !== beat.scale ||
        (beat.viewId === 'representation' && prevStage !== state.representationStage) ||
        (beat.viewId === 'steering' && prevSubtab !== state.steeringSubtab) ||
        cameraPose === null;

      let beatScene = runtimeState.lastScene;
      if (
        beat.viewId === 'macro' &&
        tourSession !== null &&
        beatScene !== null &&
        beatScene.viewData.kind === 'macro' &&
        beatScene.viewData.showXRayPrecisionTint !== macroShowXRayTint
      ) {
        beatScene = buildSigmaSpatialScene('macro', tourSession, {
          branchId: activeTourBranch?.branchId,
          focusLayerIndex: macroFocusLayerIndex,
          ablateLayerIndex: macroAblateLayerIndex,
          openingBeatMorph: macroOpeningBeatMorph,
          showXRayPrecisionTint: macroShowXRayTint,
        });
      }
      rebuild3DView(shouldRefit, false, beatScene);
    } else {
      renderActive2DView();
    }
  }

  function restoreFreeExploreAfterTourExit(restored: SigmaFreeExploreRestoreState | null): void {
    cancelCameraFlight();
    activeTourRuntime = null;
    const transient = savedFreeExploreTransient;
    savedFreeExploreTransient = null;

    if (restored !== null) {
      if (restored.macroFocusLayerIndex !== undefined) {
        macroFocusLayerIndex = restored.macroFocusLayerIndex;
      }
      if (restored.macroAblateLayerIndex !== undefined) {
        macroAblateLayerIndex = restored.macroAblateLayerIndex;
      }
      if (restored.macroOpeningBeatMorph !== undefined) {
        macroOpeningBeatMorph = restored.macroOpeningBeatMorph;
      }

      const extra = (restored.extraUiState ?? {}) as Record<string, unknown>;
      if (typeof extra.macroShowXRayTint === 'boolean') {
        macroShowXRayTint = extra.macroShowXRayTint;
      }
      if (typeof extra.a06DragAmount === 'number') {
        a06DragAmount = extra.a06DragAmount;
      }
      if (extra.representationSlotIndex === null) {
        representationSlotIndex = undefined;
      } else if (typeof extra.representationSlotIndex === 'number') {
        representationSlotIndex = extra.representationSlotIndex;
      }
      if (
        extra.steeringTimeGrid === 'G1_uniform_t' ||
        extra.steeringTimeGrid === 'G2_uniform_gamma' ||
        extra.steeringTimeGrid === 'G3_edm_sigma'
      ) {
        steeringTimeGrid = extra.steeringTimeGrid;
      }
      if (
        extra.steeringCrnSteps === 6 ||
        extra.steeringCrnSteps === 16 ||
        extra.steeringCrnSteps === 32
      ) {
        steeringCrnSteps = extra.steeringCrnSteps;
      }
      if (
        extra.modeANumSteps === 4 ||
        extra.modeANumSteps === 8 ||
        extra.modeANumSteps === 16 ||
        extra.modeANumSteps === 32 ||
        extra.modeANumSteps === 40
      ) {
        modeANumSteps = extra.modeANumSteps;
      }
      if (typeof extra.modeANumStepsExplicit === 'boolean') {
        modeANumStepsExplicit = extra.modeANumStepsExplicit;
      }
      if (typeof extra.a45DragAmount === 'number') {
        a45DragAmount = extra.a45DragAmount;
      }
      if (typeof extra.formationShowParadigmCompare === 'boolean') {
        formationShowParadigmCompare = extra.formationShowParadigmCompare;
      }
      if (typeof extra.masksInspectedHead === 'number') {
        masksInspectedHead = extra.masksInspectedHead;
      }
      if (extra.masksSelectedCell === null) {
        masksSelectedCell = null;
      } else if (
        typeof extra.masksSelectedCell === 'object' &&
        extra.masksSelectedCell !== null &&
        typeof (extra.masksSelectedCell as { row?: unknown }).row === 'number' &&
        typeof (extra.masksSelectedCell as { col?: unknown }).col === 'number'
      ) {
        masksSelectedCell = {
          row: (extra.masksSelectedCell as { row: number }).row,
          col: (extra.masksSelectedCell as { col: number }).col,
        };
      }
      if (extra.specKvForcedScissorA === null || typeof extra.specKvForcedScissorA === 'number') {
        specKvForcedScissorA = extra.specKvForcedScissorA;
      }
      if (typeof extra.modeDSelectedCandidateId === 'string') {
        modeDSelectedCandidateId = extra.modeDSelectedCandidateId;
      }
      if (extra.modeDSelectedCandidateTokens === null) {
        modeDSelectedCandidateTokens = null;
      } else if (Array.isArray(extra.modeDSelectedCandidateTokens)) {
        modeDSelectedCandidateTokens = extra.modeDSelectedCandidateTokens.filter(
          (v): v is number => typeof v === 'number',
        );
      }
      if (
        extra.modeDRooflineMetric === 'bytes' ||
        extra.modeDRooflineMetric === 'flops' ||
        extra.modeDRooflineMetric === 'calls'
      ) {
        modeDRooflineMetric = extra.modeDRooflineMetric;
      }
      if (
        extra.drawerSchedulePresetId === 'ms_susreg_3b' ||
        extra.drawerSchedulePresetId === 'ms_susreg_8b' ||
        extra.drawerSchedulePresetId === 'sigma_unreg_3b' ||
        extra.drawerSchedulePresetId === 'hf_bug_a_fallback'
      ) {
        drawerSchedulePresetId = extra.drawerSchedulePresetId;
      }
    }

    if (transient) {
      cameraPose = transient.cameraPose ? cloneCameraPose(transient.cameraPose) : null;
      lockedRepresentationBasis = transient.lockedRepresentationBasis;
      steeringLastInversion = transient.steeringLastInversion;
      modeDLastResult = transient.modeDLastResult;
      modeDReplicateResult = transient.modeDReplicateResult;
      modeDShuffleResult = transient.modeDShuffleResult;
      modeDRankedCandidates = transient.modeDRankedCandidates;
    }

    const branch = session.getActiveBranch();
    state = Object.freeze({
      ...state,
      activeView: restored?.activeView ?? state.activeView,
      modelScale: restored?.modelScale ?? branch.modelScale,
      mode: restored?.mode ?? branch.mode,
      policy: restored?.policy ?? branch.policy,
      activeBranchId: restored?.activeBranchId ?? branch.branchId,
      representationStage: restored?.representationStage ?? state.representationStage,
      representationBasisMode: restored?.representationBasisMode ?? state.representationBasisMode,
      representationShowA11: restored?.representationShowA11 ?? state.representationShowA11,
      representationA68Reg: restored?.representationA68Reg ?? state.representationA68Reg,
      steeringSubtab: restored?.steeringSubtab ?? state.steeringSubtab,
      steeringW: restored?.steeringW ?? state.steeringW,
      steeringTau: restored?.steeringTau ?? state.steeringTau,
      steeringSampler: restored?.steeringSampler ?? state.steeringSampler,
      formationAxis: restored?.formationAxis ?? state.formationAxis,
      commitStrideS: restored?.commitStrideS ?? state.commitStrideS,
      formationSource: restored?.formationSource ?? state.formationSource,
      masksKind: restored?.masksKind ?? state.masksKind,
      masksLayerMode: restored?.masksLayerMode ?? state.masksLayerMode,
      specKvBHistBytes: restored?.specKvBHistBytes ?? state.specKvBHistBytes,
      modeDLCand: restored?.modeDLCand ?? state.modeDLCand,
      modeDKappaFb: restored?.modeDKappaFb ?? state.modeDKappaFb,
      modeDScale: restored?.modeDScale ?? state.modeDScale,
      drawerOpen: restored?.drawerOpen ?? state.drawerOpen,
      drawerTab: restored?.drawerTab ?? state.drawerTab,
      tourActive: false,
      tourBeatIndex: 0,
      modeDRunning: false,
      modeDRequestGenId: session.currentRequestGenId(),
      hoverPick: transient?.hoverPick ?? null,
      selectedPick: transient?.selectedPick ?? null,
    });

    // Hide Tour Banner BEFORE refreshing view so viewport height restores cleanly
    syncTourBanner();
    refreshActiveView(cameraPose === null);
    syncUrlFromState();
  }

  function applyTourBeatSnapshot(beat: SigmaTourBeatSnapshot): void {
    const patch = beat.statePatch ?? {};
    const prevView = state.activeView;
    state = Object.freeze({
      ...state,
      ...patch,
      activeView: beat.targetView,
      tourActive: true,
      tourBeatIndex: beat.beatIndex,
    });

    syncTourBanner();

    if (isSigmaSpatial3DView(state.activeView)) {
      rebuild3DView(prevView !== state.activeView && !beat.cameraPose);
      if (beat.cameraPose) {
        flyCameraToPose(beat.cameraPose);
      }
    } else {
      renderActive2DView();
    }
  }

  function startTourInternal(beatIndex = 0): SigmaSpatialDebugSnapshot {
    if (destroyed) return getSnapshot();
    stopPlayback(false);
    if (modeARunning) {
      cancelModeAInternal(false);
    }
    if (state.modeDRunning) {
      cancelModeDInternal(false);
    }

    if (customTourHook) {
      const beat = customTourHook.start(beatIndex);
      applyTourBeatSnapshot(beat);
      return getSnapshot();
    }

    if (state.tourActive && tourController.getState().active) {
      const nextRuntime = tourController.goToBeat(beatIndex);
      applyTourRuntimeState(nextRuntime);
      return getSnapshot();
    }

    const freeExploreSnap = captureFullFreeExploreSnapshot();
    savedFreeExploreTransient = captureFreeExploreTransient();
    const runtimeState = tourController.start(freeExploreSnap, beatIndex);
    applyTourRuntimeState(runtimeState);
    if (opts.onStartTour) {
      opts.onStartTour();
    }
    return getSnapshot();
  }

  function goToTourBeatInternal(beatIndex: number): SigmaSpatialDebugSnapshot {
    if (destroyed) return getSnapshot();
    if (customTourHook) {
      stopPlayback(false);
      if (modeARunning) {
        cancelModeAInternal(false);
      }
      if (state.modeDRunning) {
        cancelModeDInternal(false);
      }
      const beat = customTourHook.goToBeat(beatIndex);
      applyTourBeatSnapshot(beat);
      return getSnapshot();
    }
    if (!state.tourActive || !tourController.getState().active) {
      return startTourInternal(beatIndex);
    }
    const runtimeState = tourController.goToBeat(beatIndex);
    applyTourRuntimeState(runtimeState);
    return getSnapshot();
  }

  function nextTourBeatInternal(): SigmaSpatialDebugSnapshot {
    if (destroyed || !state.tourActive) return getSnapshot();
    if (customTourHook) {
      applyTourBeatSnapshot(customTourHook.nextBeat());
      return getSnapshot();
    }
    const runtimeState = tourController.nextBeat();
    applyTourRuntimeState(runtimeState);
    return getSnapshot();
  }

  function prevTourBeatInternal(): SigmaSpatialDebugSnapshot {
    if (destroyed || !state.tourActive) return getSnapshot();
    if (customTourHook) {
      applyTourBeatSnapshot(customTourHook.prevBeat());
      return getSnapshot();
    }
    const runtimeState = tourController.prevBeat();
    applyTourRuntimeState(runtimeState);
    return getSnapshot();
  }

  function goToTourActInternal(actId: SigmaTourActId): SigmaSpatialDebugSnapshot {
    if (destroyed) return getSnapshot();
    if (customTourHook) {
      stopPlayback(false);
      if (modeARunning) {
        cancelModeAInternal(false);
      }
      if (state.modeDRunning) {
        cancelModeDInternal(false);
      }
      const act = SIGMA_TOUR_ACTS.find((a) => a.id === actId) ?? SIGMA_TOUR_ACTS[0]!;
      applyTourBeatSnapshot(customTourHook.goToBeat(act.firstBeatIndex));
      return getSnapshot();
    }
    if (!state.tourActive || !tourController.getState().active) {
      const act = SIGMA_TOUR_ACTS.find((a) => a.id === actId) ?? SIGMA_TOUR_ACTS[0]!;
      return startTourInternal(act.firstBeatIndex);
    }
    const runtimeState = tourController.goToAct(actId);
    applyTourRuntimeState(runtimeState);
    return getSnapshot();
  }

  function exitTourInternal(): SigmaSpatialDebugSnapshot {
    if (destroyed) return getSnapshot();
    if (customTourHook) {
      if (!state.tourActive && !customTourHook.isActive()) {
        return getSnapshot();
      }
      cancelCameraFlight();
      if (customTourHook.isActive()) {
        customTourHook.exit();
      }
      activeTourRuntime = null;
      state = Object.freeze({
        ...state,
        tourActive: false,
        tourBeatIndex: 0,
      });
      syncTourBanner();
      syncStateFromActiveBranch();
      refreshActiveView(false);
      return getSnapshot();
    }
    if (!state.tourActive && !tourController.getState().active) {
      return getSnapshot();
    }
    const restored = tourController.exit();
    restoreFreeExploreAfterTourExit(restored);
    return getSnapshot();
  }

  function registerGuidedTourController(hook: SigmaGuidedTourHook | null): void {
    customTourHook = hook;
    syncHeaderControlsInPlace();
    syncTourBanner();
  }

  function registerDrawerPolishRenderer(
    pluginOrFn: SigmaDrawerPolishPlugin | SigmaDrawerPolishRendererFn | null,
  ): void {
    const normalized = normalizePolishRenderer(pluginOrFn);
    if (normalized) {
      drawerPolishUnlocked = true;
      drawerHandle.registerPolishPlugin(normalized);
    } else {
      drawerPolishUnlocked = false;
      drawerHandle.registerPolishPlugin(null);
    }
    syncDrawer();
  }

  // --------------------------------------------------------------------------
  // 4.14 Pointer Orbit / Pan / Zoom / Hover-Pick / Click-Ablation & Keyboard
  // --------------------------------------------------------------------------
  let activePointerId: number | null = null;
  let pointerDownX = 0;
  let pointerDownY = 0;
  let lastPointerX = 0;
  let lastPointerY = 0;
  let totalDragDistPx = 0;
  let isPanGesture = false;

  function performRaycastPick(clientX: number, clientY: number): SigmaPickIdentity | null {
    if (!currentScene3D || !cameraSnapshot) return null;
    const ray = clientPointToRay(clientX, clientY, cameraSnapshot);
    const hit = pickMacroBay(ray, currentScene3D.pickBoxes, []);
    return pickHitToSigmaCell(hit, currentScene3D);
  }

  const onCanvasPointerDown = (ev: PointerEvent): void => {
    if (!isSigmaSpatial3DView(state.activeView)) return;
    if (ev.button !== 0 && ev.button !== 2) return;
    activePointerId = ev.pointerId;
    pointerDownX = ev.clientX;
    pointerDownY = ev.clientY;
    lastPointerX = ev.clientX;
    lastPointerY = ev.clientY;
    totalDragDistPx = 0;
    isPanGesture = ev.button === 2 || ev.shiftKey;
    cancelCameraFlight();
    canvas.classList.add('is-dragging');
  };

  const onCanvasPointerMove = (ev: PointerEvent): void => {
    if (!isSigmaSpatial3DView(state.activeView)) return;

    if (activePointerId === ev.pointerId && cameraPose !== null) {
      const dx = ev.clientX - lastPointerX;
      const dy = ev.clientY - lastPointerY;
      lastPointerX = ev.clientX;
      lastPointerY = ev.clientY;
      totalDragDistPx += Math.hypot(dx, dy);
      if (dx === 0 && dy === 0) return;

      if (isPanGesture && cameraSnapshot !== null) {
        cameraPose = panCameraByCssDelta(cameraPose, cameraSnapshot, dx, dy);
      } else {
        cameraPose = orbitCameraByCssDelta(cameraPose, dx, dy);
      }
      scheduler.requestFrame();
      return;
    }

    // Hover picking (pure overlay update — ZERO scene rebuilds, ZERO atlas uploads!)
    if (activePointerId === null && cameraSnapshot !== null && currentScene3D !== null) {
      const picked = performRaycastPick(ev.clientX, ev.clientY);
      const nextKey = pickIdentityKey(picked);
      if (nextKey !== lastHoverKey) {
        lastHoverKey = nextKey;
        state = Object.freeze({ ...state, hoverPick: picked });
        canvas.style.cursor = picked ? 'pointer' : '';
        updateOverlayOnly();
      }
    }
  };

  const onCanvasPointerUp = (ev: PointerEvent): void => {
    if (activePointerId !== ev.pointerId) return;
    const wasClick =
      totalDragDistPx <= PICK_CLICK_DRAG_THRESHOLD_PX &&
      Math.hypot(ev.clientX - pointerDownX, ev.clientY - pointerDownY) <= PICK_CLICK_DRAG_THRESHOLD_PX;
    activePointerId = null;
    isPanGesture = false;
    canvas.classList.remove('is-dragging');

    if (wasClick && ev.button === 0 && isSigmaSpatial3DView(state.activeView)) {
      const picked = performRaycastPick(ev.clientX, ev.clientY);
      state = Object.freeze({ ...state, selectedPick: picked });

      if (!state.tourActive && picked && state.activeView === 'macro') {
        const numLayers = session.getWeightsForScale(state.modelScale).config.numHiddenLayers;
        const action = macroClickAction(picked.partId, picked.role, picked.layerIndex, numLayers, ev.shiftKey);
        if (action) {
          if ('ablate' in action) {
            macroAblateLayerIndex = macroAblateLayerIndex === action.ablate ? null : action.ablate;
          } else {
            macroFocusLayerIndex = action.focus;
          }
          rebuild3DView(false);
          return;
        }
      } else if (
        !state.tourActive &&
        picked &&
        state.activeView === 'representation' &&
        state.representationStage === 'readout' &&
        picked.role === 'a11_curve'
      ) {
        setRepresentationA11Internal(!state.representationShowA11);
        return;
      }

      updateOverlayOnly();
    }
  };

  const onCanvasPointerLeave = (): void => {
    if (activePointerId !== null) return;
    if (state.hoverPick !== null) {
      lastHoverKey = '';
      state = Object.freeze({ ...state, hoverPick: null });
      canvas.style.cursor = '';
      updateOverlayOnly();
    }
  };

  const zoom = (factor: number): void => {
    if (!isSigmaSpatial3DView(state.activeView) || cameraPose === null) return;
    cancelCameraFlight();
    cameraPose = zoomPerspectiveDistance(cameraPose, factor);
    scheduler.requestFrame();
  };

  const onCanvasWheel = (ev: WheelEvent): void => {
    ev.preventDefault();
    zoom(ev.deltaY > 0 ? 1.09 : 1 / 1.09);
  };

  const onCanvasDblClick = (): void => {
    if (isSigmaSpatial3DView(state.activeView)) {
      resetCameraInternal();
    }
  };

  const onCanvasContextMenu = (ev: MouseEvent): void => {
    ev.preventDefault();
  };

  function resetCameraInternal(): SigmaSpatialDebugSnapshot {
    if (isSigmaSpatial3DView(state.activeView) && currentScene3D) {
      flyCameraToPose(fitCameraToScenePreset(currentScene3D));
    }
    return getSnapshot();
  }

  // View 3 `A-16` disk drag lifecycle is finalized via `onSteeringDragEnd` after final sample flush.

  // Header & stage strip button events
  const onDrawerToggleClick = (): void => {
    openDrawerInternal(!state.drawerOpen);
  };
  const onTourBtnClick = (): void => {
    if (state.tourActive) {
      exitTourInternal();
    } else {
      startTourInternal(0);
    }
  };
  const onResetCamClick = (): void => {
    resetCameraInternal();
  };
  const onModeACancelClick = (): void => {
    cancelModeAInternal(true);
  };
  const onMacroAblateNLClick = (): void => {
    if (state.tourActive) return;
    const numLayers = session.getWeightsForScale(state.modelScale).config.numHiddenLayers;
    macroAblateLayerIndex = macroAblateLayerIndex === numLayers ? null : numLayers;
    rebuild3DView(false);
  };
  const onMacroAblatePrevClick = (): void => {
    if (state.tourActive) return;
    const numLayers = session.getWeightsForScale(state.modelScale).config.numHiddenLayers;
    const prev = Math.max(1, numLayers - 1);
    macroAblateLayerIndex = macroAblateLayerIndex === prev ? null : prev;
    rebuild3DView(false);
  };
  const onMacroXRayClick = (): void => {
    if (state.tourActive) return;
    setXRayPrecisionTintInternal(!macroShowXRayTint);
  };
  const onTourPrevClick = (): void => {
    prevTourBeatInternal();
  };
  const onTourNextClick = (): void => {
    nextTourBeatInternal();
  };
  const onTourExitClick = (): void => {
    exitTourInternal();
  };
  const onReprA11Click = (): void => {
    if (state.tourActive) return;
    setRepresentationA11Internal(!state.representationShowA11);
  };
  const onA06ResetClick = (): void => {
    if (state.tourActive) return;
    applyA06DualPathDrag(0);
  };
  const onA68RegClick = (): void => {
    if (state.tourActive) return;
    const nextReg: SigmaA68RegKind =
      state.representationA68Reg === 'ms_susreg'
        ? 'susreg'
        : state.representationA68Reg === 'susreg'
          ? 'zero_reg'
          : 'ms_susreg';
    state = Object.freeze({ ...state, representationA68Reg: nextReg });
    if (state.activeView === 'representation') {
      rebuild3DView(false);
    }
  };
  const onA45ResetClick = (): void => {
    if (state.tourActive) return;
    applyA45DoomedSlotDrag(0);
  };
  const onA44CompareClick = (): void => {
    if (state.tourActive) return;
    formationShowParadigmCompare = !formationShowParadigmCompare;
    if (state.activeView === 'formation') {
      rebuild3DView(false);
    }
  };

  drawerToggleBtn.addEventListener('click', onDrawerToggleClick);
  tourBtn.addEventListener('click', onTourBtnClick);
  resetCamBtn.addEventListener('click', onResetCamClick);
  modeACancelBtn.addEventListener('click', onModeACancelClick);
  btnMacroAblateNL.addEventListener('click', onMacroAblateNLClick);
  btnMacroAblatePrev.addEventListener('click', onMacroAblatePrevClick);
  btnMacroXRay.addEventListener('click', onMacroXRayClick);
  tourPrevBtn.addEventListener('click', onTourPrevClick);
  tourNextBtn.addEventListener('click', onTourNextClick);
  tourExitBtn.addEventListener('click', onTourExitClick);
  btnReprA11.addEventListener('click', onReprA11Click);
  btnA06Reset.addEventListener('click', onA06ResetClick);
  btnA68Reg.addEventListener('click', onA68RegClick);
  btnA45Reset.addEventListener('click', onA45ResetClick);
  btnA44Compare.addEventListener('click', onA44CompareClick);

  const unbindGestures = bindCanvasGestures(canvas, {
    onPointerDown: onCanvasPointerDown,
    onPointerMove: onCanvasPointerMove,
    onPointerUp: onCanvasPointerUp,
    cancelDrag() {
      activePointerId = null;
      canvas.classList.remove('is-dragging');
    },
    zoom,
  });
  canvas.addEventListener('pointerleave', onCanvasPointerLeave);
  canvas.addEventListener('wheel', onCanvasWheel, { passive: false });
  canvas.addEventListener('dblclick', onCanvasDblClick);
  canvas.addEventListener('contextmenu', onCanvasContextMenu);

  const onWindowResize = (): void => {
    if (destroyed) return;
    if (isSigmaSpatial3DView(state.activeView) && currentScene3D) {
      cancelCameraFlight();
      cameraPose = fitCameraToScenePreset(currentScene3D);
      scheduler.requestFrame();
    }
  };

  function isNodeInsideAncestor(node: unknown, ancestor: HTMLElement): boolean {
    if (!node || typeof node !== 'object') return false;
    if (node === ancestor) return true;
    if (typeof ancestor.contains === 'function') {
      try {
        if (ancestor.contains(node as Node)) return true;
      } catch {
        // Fallback for mock DOM harnesses
      }
    }
    let cur =
      (node as { parentElement?: unknown; parentNode?: unknown }).parentElement ??
      (node as { parentNode?: unknown }).parentNode ??
      null;
    let guard = 0;
    while (cur && guard < 64) {
      if (cur === ancestor) return true;
      cur =
        (cur as { parentElement?: unknown; parentNode?: unknown }).parentElement ??
        (cur as { parentNode?: unknown }).parentNode ??
        null;
      guard += 1;
    }
    return false;
  }

  function resolveEscapeFocusElement(target: EventTarget | null): HTMLElement | null {
    const activeEl =
      typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null;
    if (
      target &&
      typeof target === 'object' &&
      typeof (target as unknown as { tagName?: unknown }).tagName === 'string'
    ) {
      const tag = ((target as unknown as { tagName: string }).tagName || '').toUpperCase();
      if (tag !== 'BODY' && tag !== 'HTML') {
        return target as unknown as HTMLElement;
      }
    }
    if (activeEl && typeof activeEl.tagName === 'string') {
      const tag = activeEl.tagName.toUpperCase();
      if (tag !== 'BODY' && tag !== 'HTML') {
        return activeEl;
      }
    }
    return null;
  }

  function isTourEscapeControlFocused(target: EventTarget | null): boolean {
    if (state.drawerOpen || state.selectedPick !== null) {
      return true;
    }
    const focusedEl = resolveEscapeFocusElement(target);
    if (!focusedEl) return false;
    if (isNodeInsideAncestor(focusedEl, tourBanner) || focusedEl === tourBtn) {
      return false;
    }
    if (isEditableShortcutTarget(focusedEl as Parameters<typeof isEditableShortcutTarget>[0])) {
      return true;
    }
    const tag = (focusedEl.tagName ?? '').toUpperCase();
    const role = typeof focusedEl.getAttribute === 'function' ? focusedEl.getAttribute('role') : null;
    const isInteractiveTag =
      tag === 'BUTTON' ||
      tag === 'A' ||
      tag === 'INPUT' ||
      tag === 'SELECT' ||
      tag === 'TEXTAREA' ||
      role === 'button' ||
      role === 'tab' ||
      role === 'slider' ||
      role === 'dialog';
    if (!isInteractiveTag) return false;
    return (
      isNodeInsideAncestor(focusedEl, controlsBar) ||
      isNodeInsideAncestor(focusedEl, stageInteractiveStrip) ||
      isNodeInsideAncestor(focusedEl, view3Rail) ||
      isNodeInsideAncestor(focusedEl, dockHost) ||
      isNodeInsideAncestor(focusedEl, drawerHandle.root) ||
      isNodeInsideAncestor(focusedEl, stage2dHost)
    );
  }

  const onWindowKeydown = (ev: KeyboardEvent): void => {
    if (destroyed || ev.ctrlKey || ev.metaKey || ev.altKey) return;

    if (ev.key === 'Escape') {
      if (state.tourActive) {
        const controlFocused = isTourEscapeControlFocused(ev.target);
        if (customTourHook) {
          if (state.drawerOpen) {
            ev.preventDefault();
            openDrawerInternal(false);
            return;
          }
          if (state.selectedPick !== null) {
            ev.preventDefault();
            state = Object.freeze({ ...state, selectedPick: null });
            updateOverlayOnly();
            return;
          }
          if (controlFocused) {
            ev.preventDefault();
            const el = resolveEscapeFocusElement(ev.target);
            if (el && typeof el.blur === 'function') el.blur();
            return;
          }
          if (customTourHook.handleEscape?.()) {
            ev.preventDefault();
            return;
          }
          ev.preventDefault();
          exitTourInternal();
          return;
        }

        if (controlFocused) {
          const action = tourController.handleEscapeKey(true);
          if (action === 'deferred') {
            ev.preventDefault();
            if (state.drawerOpen) {
              openDrawerInternal(false);
            } else if (state.selectedPick !== null) {
              state = Object.freeze({ ...state, selectedPick: null });
              updateOverlayOnly();
            } else {
              const el = resolveEscapeFocusElement(ev.target);
              if (el && typeof el.blur === 'function') el.blur();
            }
            return;
          }
        } else {
          const restoreSnap = tourController.getState().freeExploreSnapshot;
          const action = tourController.handleEscapeKey(false);
          if (action === 'exited') {
            ev.preventDefault();
            restoreFreeExploreAfterTourExit(restoreSnap);
            return;
          }
        }
      }

      if (state.drawerOpen) {
        openDrawerInternal(false);
        return;
      }
      if (state.selectedPick !== null) {
        state = Object.freeze({ ...state, selectedPick: null });
        updateOverlayOnly();
      }
      return;
    }

    if (
      isEditableShortcutTarget(ev.target as Parameters<typeof isEditableShortcutTarget>[0]) ||
      shouldDeferActivationKey(ev.key, ev.target)
    ) {
      return;
    }

    if (state.tourActive) {
      if (ev.key === 'ArrowRight') {
        ev.preventDefault();
        nextTourBeatInternal();
        return;
      }
      if (ev.key === 'ArrowLeft') {
        ev.preventDefault();
        prevTourBeatInternal();
        return;
      }
    }

    if (ev.key >= '1' && ev.key <= '7') {
      if (state.tourActive) return;
      const idx = Number.parseInt(ev.key, 10) - 1;
      const desc = SIGMA_VIEW_DESCRIPTORS[idx];
      if (desc) {
        setViewInternal(desc.id);
      }
      return;
    }

    if ((ev.key === 'r' || ev.key === 'R') && isSigmaSpatial3DView(state.activeView)) {
      resetCameraInternal();
      return;
    }

    if (ev.key === 'i' || ev.key === 'I') {
      openDrawerInternal(!state.drawerOpen);
    }
  };

  if (typeof window !== 'undefined') {
    window.addEventListener('resize', onWindowResize);
    window.addEventListener('keydown', onWindowKeydown);
  }
  const disposeDprWatch = watchDevicePixelRatio(() => {
    if (destroyed) return;
    if (isSigmaSpatial3DView(state.activeView) && currentScene3D) {
      scheduler.requestFrame();
    }
  });

  // --------------------------------------------------------------------------
  // 4.15 Complete `window.__sigmaSpatialDebug` E2E & Telemetry Contract
  // --------------------------------------------------------------------------
  function getSnapshot(): SigmaSpatialDebugSnapshot {
    const activeSession = getActiveSession();
    const branch = activeSession.getActiveBranch();
    if (!state.tourActive && faultOwner &&
        (faultOwner.branch !== branch || faultOwner.revision !== branch.revision)) {
      drawerActiveFaultId = null;
      drawerFaultComparison = null;
      faultOwner = null;
    }
    const activeCoord =
      state.tourActive && activeTourRuntime?.activeCoord
        ? activeTourRuntime.activeCoord
        : drilldown && currentScene3D?.viewId === 'representation' ? currentScene3D.coord
        : inspectionSession().getActiveBranch().lastCoord;
    const is3D = isSigmaSpatial3DView(state.activeView);
    const atlasByteLength =
      is3D && currentScene3D !== null ? currentScene3D.atlas.data.byteLength : 0;
    const atlasStats = atlasTracker.getStats();
    const memAudit = activeSession.auditMemory(
      currentScene3D ? [currentScene3D.atlas.data] : undefined,
    );
    const overlayStats = spatialOverlay.getStats();

    return Object.freeze({
      viewId: state.activeView,
      viewKind: is3D ? '3d' : '2d',
      modelScale: state.modelScale,
      mode: state.mode,
      glErrorCount,
      rafActive: scheduler.isActive(),
      atlasByteLength,
      atlasUploadCount: atlasStats.uploadCount,
      atlasSkipCount: atlasStats.skipCount,
      memoryTotalBytes: memAudit.totalBytes,
      memoryWithin12MiB: memAudit.within12MiBCeiling,
      branchCount: activeSession.listBranches().length,
      modeDRequestGenId: activeSession.currentRequestGenId(),
      modeDRunning: state.modeDRunning,
      drawerOpen: state.drawerOpen,
      tourActive: state.tourActive,
      tourBeatIndex: state.tourBeatIndex,
      coord: activeCoord,
      atlasKey: is3D && currentScene3D !== null ? currentScene3D.atlasContentKey : null,
      overlayCellNumNodes: overlayStats.renderedCellNumNodes,
      drawerTab: state.drawerTab,
      activeBranchId: branch.branchId,
      memoryAudit: memAudit,
      isPlaying,
      playbackLoop,
      modeANumSteps,
      modeARunning,
      steeringCrnSteps,
    });
  }

  function waitSettled(): Promise<void> {
    if (destroyed) return Promise.resolve();
    if (!isSigmaSpatial3DView(state.activeView)) {
      return Promise.resolve();
    }
    if (hasRendered3DFrame && !scheduler.isActive()) {
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      settledWaiters.push(resolve);
      if (!scheduler.isActive() && !hasRendered3DFrame) {
        scheduler.requestFrame();
      }
    });
  }

  const debugHandle: SigmaSpatialDebugHandleEx = {
    get rafActive(): boolean {
      return scheduler.isActive();
    },
    getSnapshot,
    setView: setViewInternal,
    setScale: setScaleInternal,
    setMode: setModeInternal,
    setRepresentationStage: setRepresentationStageInternal,
    setRepresentationA11: setRepresentationA11Internal,
    setSteeringSubtab: setSteeringSubtabInternal,
    setSteeringParams: (w: number, tau: number) => setSteeringParamsInternal(w, tau, false),
    setSteeringCrnSteps: setSteeringCrnStepsInternal,
    setModeANumSteps: setModeANumStepsInternal,
    stepModeACooperativeAsync: runModeACooperativeInternal,
    cancelModeA: () => {
      cancelModeAInternal(true);
      return getSnapshot();
    },
    togglePlayback: togglePlaybackInternal,
    setPlaybackLoop: setPlaybackLoopInternal,
    setFormationAxis: setFormationAxisInternal,
    setFormationStride: setCommitStrideInternal,
    setFormationSource: setFormationSourceInternal,
    openDrawer: openDrawerInternal,
    setDrawerTab: setDrawerTabInternal,
    runModeDAsync: runModeDAsyncInternal,
    cancelModeD: () => {
      cancelModeDInternal(true);
      return getSnapshot();
    },
    startTour: startTourInternal,
    goToTourBeat: goToTourBeatInternal,
    exitTour: exitTourInternal,
    resetCamera: resetCameraInternal,
    getCamera: () => cameraPose ? cloneCameraPose(cameraPose) : null,
    projectPoint: p => cameraSnapshot ? projectWorldToClientCss(p, cameraSnapshot) : null,
    waitSettled,
    getActiveScene: () => (isSigmaSpatial3DView(state.activeView) ? currentScene3D : null),
    getSession: () => session,
    getState: () => state,
    registerGuidedTourController,
    registerDrawerPolishRenderer,
  };

  if (opts.attachDebugHandle !== false && typeof window !== 'undefined') {
    window.__sigmaSpatialDebug = debugHandle;
  }

  // --------------------------------------------------------------------------
  // 4.16 Cleanup / Disposal
  // --------------------------------------------------------------------------
  function destroy(): void {
    if (destroyed) return;
    destroyed = true;
    stopPlayback(false);
    modeARunning = false;
    modeAProgress = null;
    disposeDprWatch();
    if (tourController.getState().active) {
      tourController.exit();
    }
    activeTourRuntime = null;
    savedFreeExploreTransient = null;
    session.cancelActiveRequests();
    scheduler.dispose();
    destroyView3SidePanels();
    if (active2DHandle) {
      active2DHandle.destroy();
      active2DHandle = null;
    }
    for (let i = 0; i < rangeHandlesToCleanup.length; i += 1) {
      rangeHandlesToCleanup[i]!.destroy();
    }
    for (let i = 0; i < tourActRemovers.length; i += 1) {
      tourActRemovers[i]!();
    }
    viewTablist.removeEventListener('keydown', onViewTablistKeydown);
    pendingSteeringDragRebuild = false;
    pendingSteeringSliderRebuild = false;
    pendingA06SliderRebuild = false;
    pendingA45SliderRebuild = false;
    drawerToggleBtn.removeEventListener('click', onDrawerToggleClick);
    tourBtn.removeEventListener('click', onTourBtnClick);
    resetCamBtn.removeEventListener('click', onResetCamClick);
    modeACancelBtn.removeEventListener('click', onModeACancelClick);
    btnMacroAblateNL.removeEventListener('click', onMacroAblateNLClick);
    btnMacroAblatePrev.removeEventListener('click', onMacroAblatePrevClick);
    btnMacroXRay.removeEventListener('click', onMacroXRayClick);
    tourPrevBtn.removeEventListener('click', onTourPrevClick);
    tourNextBtn.removeEventListener('click', onTourNextClick);
    tourExitBtn.removeEventListener('click', onTourExitClick);
    btnReprA11.removeEventListener('click', onReprA11Click);
    btnA06Reset.removeEventListener('click', onA06ResetClick);
    btnA68Reg.removeEventListener('click', onA68RegClick);
    btnA45Reset.removeEventListener('click', onA45ResetClick);
    btnA44Compare.removeEventListener('click', onA44CompareClick);
    canvas.removeEventListener('webglcontextlost', onContextLost);
    canvas.removeEventListener('webglcontextrestored', onContextRestored);
    unbindGestures();
    canvas.removeEventListener('pointerleave', onCanvasPointerLeave);
    canvas.removeEventListener('wheel', onCanvasWheel);
    canvas.removeEventListener('dblclick', onCanvasDblClick);
    canvas.removeEventListener('contextmenu', onCanvasContextMenu);
    if (typeof window !== 'undefined') {
      window.removeEventListener('resize', onWindowResize);
      window.removeEventListener('keydown', onWindowKeydown);
      if (window.__sigmaSpatialDebug === debugHandle) {
        delete window.__sigmaSpatialDebug;
      }
    }
    switcherHandle.destroy();
    spatialOverlay.dispose();
    dockHandle.destroy();
    drawerHandle.destroy();
    if (glBundle) {
      glBundle.solids.dispose();
      glBundle.lines.dispose();
      glBundle.ribbons.dispose();
      glBundle.glass?.dispose();
      glBundle.floor?.dispose();
      glBundle.flatFlow.dispose();
      glBundle.sheets.dispose();
      glBundle.device.dispose();
      glBundle = null;
    }
    flushSettledWaiters();
    shell.remove();
  }

  // --------------------------------------------------------------------------
  // 4.17 Initial Render on Landing View (Honoring `?view=...&step=...` Deep Links)
  // --------------------------------------------------------------------------
  if (bootQueryParams.step !== null) {
    const bootBranch = session.getActiveBranch();
    const maxBootStep = computeBranchMaxStep(bootBranch);
    const clampedStep = Math.max(0, Math.min(bootQueryParams.step, maxBootStep));
    cursors.set(bootBranch, {
      revision: bootBranch.revision,
      window: bootBranch.mode === 'C' ? clampedStep : bootBranch.windowIndex,
      step: clampedStep,
    });
  }
  if (isSigmaSpatial3DView(state.activeView)) {
    rebuild3DView(true);
  } else {
    renderActive2DView();
  }

  return {
    root: shell,
    destroy,
    dispose: destroy,
    getState: () => state,
    getDebugHandle: () => debugHandle,
    getSession: () => session,
    registerGuidedTourController,
    registerDrawerPolishRenderer,
  };
}
