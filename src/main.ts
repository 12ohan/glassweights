import './ui/theme.css';
import { bindCanvasGestures } from './shared/pinchZoom';

import { NEMOTRON_SPEC, type BayDescriptor, type PrecisionMode } from './model/spec';
type BayKind = BayDescriptor['kind'];
import {
  CAMERA_FLY_DURATION_MS,
  cloneCameraPose,
  createInitialState,
  DEFAULT_FOV_DEG,
  DEFAULT_TOKENS,
  MACRO_DEFAULT_AZIMUTH_DEG,
  MACRO_DEFAULT_ELEVATION_DEG,
  MAX_TOKENS,
  MIN_TOKENS,
  type ArDecodeHorizon,
  type CameraPose,
  type ExecutionMode,
  type GqaViewAngle,
  type SceneState,
  type SpineWaveMode,
  type TocSectionId,
  type ViewMode,
} from './model/state';
import {
  buildCameraSnapshot,
  fitOpBoundsCamera,
  fitPerspectiveToBounds,
  interpolateCameraPose,
  makeViewportMetrics,
  orbitCameraByCssDelta,
  panCameraByCssDelta,
  zoomPerspectiveDistance,
  type AABB,
  type CameraSnapshot,
  type ViewportMetrics,
} from './render/camera';
import {
  GQA_STEPPER_STEPS,
  inferGqaCellHead,
  stepperCellForState,
  type GqaCellRef,
} from './math/gqaSim';
import {
  createDefaultHybridModel,
  defaultTokenIdsForLength,
  getOrRunHybridExecution,
  HybridExecutionCache,
  type HybridExecutionResult,
} from './math/hybridFlow';
import {
  getActiveDecodeBranch,
  getActiveDecodeStep,
  type HybridDecodeSession,
} from './math/incrementalDecode';
import {
  advanceBookendPlayback,
  advanceSpineWavePlayback,
  applyDecodeActionToActiveSession,
  AR_PLAY_TICK_MS,
  createDualDecodeSessionStore,
  createIdleSpineWaveState,
  ensureTourArDecodeSession,
  gqaAccumTermBucket,
  gqaStepPlayDurationSec,
  mambaAccumTermBucket,
  mambaStepPlayDurationSec,
  moeAccumTermBucket,
  moeStepPlayDurationSec,
  parseNanoViewQuery,
  resetTourOnlyDecodeSession,
  resolveActiveDecodeSession,
  resolveGqaAccumTermProgress,
  resolveMambaAccumTermProgress,
  resolveMoeAccumTermProgress,
  sliceGqaSimTailWindow,
  sliceMambaSimTailWindow,
  sliceMoeSimTailWindow,
  startSpineWavePlayback,
  toggleSpineWavePlaybackPause,
  type DecodeSessionAction,
  type DualDecodeSessionStore,
  type SpineWavePlaybackState,
} from './model/rcPlayback';
import { syncViewQueryParams, watchDevicePixelRatio } from './shared/playback';
import {
  inferMambaCellHead,
  MAMBA_STEPPER_STEPS,
  type MambaCellRef,
} from './math/mambaSim';
import {
  advanceMambaTemporalPlaybackTick,
  remapMambaCellToken,
  resolveActiveMambaStateToken,
  resolveEffectiveMambaCell,
  resolveMambaHoverDuringPlayback,
} from './model/mambaPlayback';
import {
  inferMoeCellExpert,
  MOE_STEPPER_STEPS,
  type MoeCellRef,
} from './math/moeSim';
import {
  advanceMoeTokenCycleTick,
  remapMoeCellToken,
  resolveActiveMoeFocusToken,
  resolveEffectiveMoeCell,
  resolveMoeHoverDuringCycling,
  stepMoeFocusToken,
} from './model/moePlayback';
import { RenderDevice } from './render/device';
import { LinesPass } from './render/lines';
import {
  clientPointToRay,
  pickMacroBay,
  type PickHit,
} from './render/pick';
import {
  pickHitToGqaCell,
  pickHitToMambaCell,
  pickHitToMoeCell,
} from './scene/hybridPick';
import { mountModelSwitcher } from './shared/modelSwitcher';
import { FlatFlowRibbonsPass, RibbonsPass } from './render/ribbons';
import { SheetsPass } from './render/sheets';
import { SolidsPass } from './render/solids';
import {
  buildEmbeddingCutaway,
  buildGqaCutaway,
  buildMambaCutaway,
  buildMoECutaway,
  buildOutputCutaway,
  EMBEDDING_STEPPER_STEPS,
  fitSpatialEmbeddingCamera,
  fitSpatialGqaCamera,
  fitSpatialMambaCamera,
  fitSpatialMoeCamera,
  fitSpatialOutputCamera,
  OUTPUT_STEPPER_STEPS,
  parseMambaHeadPartId,
  parseMoeExpertPartId,
  parseOutputCandidatePartId,
  parseQueryHeadPartId,
  pickHitToEmbeddingCell,
  pickHitToOutputCell,
  type CutawaySceneGeometry,
  type EmbeddingCellRef,
  type OutputCellRef,
} from './scene/cutaways';
import {
  boundsForBay,
  boundsForSection,
  buildMacroSpine,
  SPINE_STAGE_BAYS_END,
  SPINE_STAGE_EMBED_END,
  SPINE_STAGE_NORM_END,
  TOWER_FIT_BOUNDS,
  type MacroSceneGeometry,
} from './scene/spine';
import {
  MacroControls,
  hasCutaway,
  queryControlsElements,
  shouldDeferGlobalShortcut,
  type CrossBayNeighbor,
} from './ui/controls';
export { shouldDeferGlobalShortcut };
import { MemoryScalingDrawer } from './ui/memoryChart';
import { MacroOverlay } from './ui/overlay';
import {
  getWalkthroughBeat,
  nextBeatIndex,
  prevBeatIndex,
  WALKTHROUGH_BEAT_COUNT,
} from './story/walkthrough';

const DRAG_THRESHOLD_PX = 5;

function measureHostMetrics(host: HTMLElement): ViewportMetrics | null {
  const rect = host.getBoundingClientRect();
  if (rect.width < 1 || rect.height < 1) return null;
  return makeViewportMetrics(
    rect.left,
    rect.top,
    rect.width,
    rect.height,
    window.devicePixelRatio || 1,
  );
}

function showFallbackCard(
  el: HTMLElement,
  heading: string,
  detail: string,
  onOpenMemoryChart: () => void,
  canRetry: boolean,
): void {
  el.innerHTML = '';

  const card = document.createElement('div');
  card.className = 'webgl-fallback-card';

  const title = document.createElement('h2');
  title.className = 'webgl-fallback-title';
  title.textContent = heading;

  const body = document.createElement('p');
  body.className = 'webgl-fallback-body';
  body.textContent = detail;

  const summary = document.createElement('div');
  summary.className = 'webgl-fallback-summary';
  summary.textContent =
    'Nemotron 3 Nano 30B-A3B · 52 layers (23 Mamba-2 · 23 MoE 128+1 · 6 GQA) · 3.2B active / 31.6B total · 47.1 MiB fixed SSM + 6 KiB/tok BF16 KV';

  const actions = document.createElement('div');
  actions.className = 'webgl-fallback-actions';

  const chartBtn = document.createElement('button');
  chartBtn.type = 'button';
  chartBtn.className = 'ed-cta-btn';
  chartBtn.textContent = 'Open Memory Scaling (1 → 1M) ↗';
  chartBtn.addEventListener('click', onOpenMemoryChart);
  actions.appendChild(chartBtn);

  if (canRetry) {
    const reloadBtn = document.createElement('button');
    reloadBtn.type = 'button';
    reloadBtn.className = 'ed-cta-btn ed-cta-secondary';
    reloadBtn.textContent = 'Reload Page';
    reloadBtn.addEventListener('click', () => window.location.reload());
    actions.appendChild(reloadBtn);
  }

  card.append(title, body, summary, actions);
  el.appendChild(card);
  el.hidden = false;
}

function hideFallbackMessage(el: HTMLElement): void {
  el.hidden = true;
}

function cameraPoseForSection(
  section: TocSectionId,
  metrics: ViewportMetrics,
): CameraPose {
  const bounds = boundsForSection(section);
  switch (section) {
    case 'overview':
      return fitPerspectiveToBounds(
        bounds,
        MACRO_DEFAULT_AZIMUTH_DEG,
        MACRO_DEFAULT_ELEVATION_DEG,
        metrics.innerWidth,
        metrics.innerHeight,
        DEFAULT_FOV_DEG,
        0.84,
      );
    case 'embedding':
      return fitPerspectiveToBounds(
        bounds, 26, 18, metrics.innerWidth, metrics.innerHeight, DEFAULT_FOV_DEG, 0.78,
      );
    case 'mamba':
      return fitPerspectiveToBounds(
        bounds, 22, 16, metrics.innerWidth, metrics.innerHeight, DEFAULT_FOV_DEG, 0.76,
      );
    case 'moe':
      return fitPerspectiveToBounds(
        bounds, 24, 24, metrics.innerWidth, metrics.innerHeight, DEFAULT_FOV_DEG, 0.78,
      );
    case 'gqa':
      // Part A #1: Clean 3/4 front-left perspective angle matching MoE (02) & Feeder+Attn (42-43)
      return fitPerspectiveToBounds(
        bounds, 24, 24, metrics.innerWidth, metrics.innerHeight, DEFAULT_FOV_DEG, 0.78,
      );
    case 'kv_fp8':
      return fitPerspectiveToBounds(
        bounds, 30, 20, metrics.innerWidth, metrics.innerHeight, DEFAULT_FOV_DEG, 0.80,
      );
    case 'output':
      return fitPerspectiveToBounds(
        bounds, 26, 16, metrics.innerWidth, metrics.innerHeight, DEFAULT_FOV_DEG, 0.78,
      );
  }
}

function sameCell<T extends object>(a: T | null, b: T | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  const ra = a as Record<string, unknown>;
  const rb = b as Record<string, unknown>;
  for (const k of Object.keys(ra)) {
    if (ra[k] !== rb[k]) return false;
  }
  return Object.keys(ra).length === Object.keys(rb).length;
}

type CutawayWithOpFocusBounds = CutawaySceneGeometry & {
  readonly opFocusBounds?: Readonly<Record<number, AABB>>;
};

function resolveOpFocusBounds(
  scene: CutawaySceneGeometry | null,
  stepIndex: number,
): AABB | null {
  if (!scene) return null;
  const withOp = scene as CutawayWithOpFocusBounds;
  const opBounds = withOp.opFocusBounds?.[stepIndex];
  return opBounds ?? scene.fitBounds;
}

function cameraPoseForOpStep(
  _mode: Exclude<ViewMode, 'tower'>,
  opBounds: AABB,
  metrics: ViewportMetrics,
  sheetViewAngle: GqaViewAngle,
  insets: { readonly topInsetPx: number; readonly bottomInsetPx: number; readonly stacked: boolean },
): CameraPose {
  const isStackedNarrow = insets.stacked || metrics.innerWidth < 760;
  let azimuthDeg: number;
  let elevationDeg: number;
  if (sheetViewAngle === 'near_plan') {
    azimuthDeg = 1.5;
    elevationDeg = 78;
  } else {
    azimuthDeg = isStackedNarrow ? 17 : 20;
    elevationDeg = isStackedNarrow ? 25 : 23.5;
  }
  return fitOpBoundsCamera(opBounds, metrics, {
    azimuthDeg,
    elevationDeg,
    fovDeg: DEFAULT_FOV_DEG,
    ...insets,
    fillFraction: 0.80,
    isNarrow: isStackedNarrow,
  });
}

function cameraPoseForCutaway(
  mode: Exclude<ViewMode, 'tower'>,
  bounds: AABB,
  metrics: ViewportMetrics,
  sheetViewAngle: GqaViewAngle,
  insets: { readonly topInsetPx: number; readonly bottomInsetPx: number; readonly stacked: boolean },
): CameraPose {
  const isStackedNarrow = insets.stacked || metrics.innerWidth < 760;

  const options = { ...insets, isNarrow: isStackedNarrow };
  // Spatial Increment 1, 2 & V4: 3D multi-plane tensor cutaways with exact projective framing
  // centered in the unobstructed canvas band.
  if (mode === 'cutaway_embedding') {
    return fitSpatialEmbeddingCamera(metrics, bounds, options);
  }
  if (mode === 'cutaway_output') {
    return fitSpatialOutputCamera(metrics, bounds, options);
  }
  if (mode === 'cutaway_gqa' && sheetViewAngle === 'three_quarter') {
    return fitSpatialGqaCamera(bounds, metrics, options);
  }
  if (mode === 'cutaway_mamba' && sheetViewAngle === 'three_quarter') {
    return fitSpatialMambaCamera(bounds, metrics, options);
  }
  if (mode === 'cutaway_moe' && sheetViewAngle === 'three_quarter') {
    return fitSpatialMoeCamera(bounds, metrics, options);
  }

  // Preserved Near-Plan View for GQA, and existing XZ drafting-table schematics for Mamba-2 & MoE.
  if (sheetViewAngle === 'near_plan') {
    const pose = fitPerspectiveToBounds(
      bounds,
      1.5,
      78,
      metrics.innerWidth,
      metrics.innerHeight,
      DEFAULT_FOV_DEG,
      isStackedNarrow ? 0.78 : 0.77,
    );
    return {
      ...pose,
      target: [pose.target[0], pose.target[1], pose.target[2] + (isStackedNarrow ? 0.1 : 0.75)],
    };
  }
  const pose = fitPerspectiveToBounds(
    bounds,
    9,
    50,
    metrics.innerWidth,
    metrics.innerHeight,
    DEFAULT_FOV_DEG,
    isStackedNarrow ? 0.80 : 0.87,
  );
  return {
    ...pose,
    target: [pose.target[0], pose.target[1], pose.target[2] + (isStackedNarrow ? 0.1 : 0.55)],
  };
}

interface FlyAnimation {
  readonly from: CameraPose;
  readonly to: CameraPose;
  readonly startMs: number;
  readonly durationMs: number;
}

export type CutawayPulseGateState = Pick<
  SceneState,
  | 'mode'
  | 'reducedMotion'
  | 'gqaStepperActive'
  | 'gqaStepperPlaying'
  | 'mambaStepperActive'
  | 'mambaStepperPlaying'
  | 'moeStepperActive'
  | 'moeStepperPlaying'
  | 'mambaTemporalPlaying'
  | 'moeTokenCycling'
> & {
  readonly bookendStepperPlaying?: boolean;
  readonly arDecodePlaying?: boolean;
};

/**
 * PR-11 idle RAF gate for cutaway dataflow pulse ribbons:
 * continuous pulse animation runs ONLY while a cutaway playback loop is actively playing
 * (never for static pinned cells, steady hover, or paused steppers).
 */
export function shouldAnimateCutawayPulse(state: CutawayPulseGateState): boolean {
  if (state.reducedMotion) return false;
  if (state.mode === 'cutaway_embedding' || state.mode === 'cutaway_output') {
    return Boolean(state.bookendStepperPlaying);
  }
  if (state.mode === 'cutaway_gqa') {
    return state.gqaStepperActive && state.gqaStepperPlaying;
  }
  if (state.mode === 'cutaway_mamba') {
    return (
      (state.mambaStepperActive && state.mambaStepperPlaying) ||
      state.mambaTemporalPlaying
    );
  }
  if (state.mode === 'cutaway_moe') {
    return (
      (state.moeStepperActive && state.moeStepperPlaying) ||
      state.moeTokenCycling
    );
  }
  return false;
}

export interface RafContinuationInput {
  readonly state: CutawayPulseGateState;
  readonly flyAnimActive: boolean;
  readonly spineWaveActive: boolean;
  readonly spineWavePaused: boolean;
  readonly contextLost?: boolean;
}

/**
 * PR-11/PR-10 global continuous-RAF predicate: true ONLY when camera fly, active Tower
 * spine replay, or active cutaway / AR playback is genuinely advancing frames (and WebGL is live).
 */
export function shouldContinueRafLoop(input: RafContinuationInput): boolean {
  if (input.contextLost) return false;
  if (input.flyAnimActive) return true;
  if (input.state.arDecodePlaying && !input.state.reducedMotion) return true;
  if (
    input.state.mode === 'tower' &&
    input.spineWaveActive &&
    !input.spineWavePaused &&
    !input.state.reducedMotion
  ) {
    return true;
  }
  return shouldAnimateCutawayPulse(input.state);
}

export interface ValueAtlasKeyInput {
  readonly mode: ViewMode;
  readonly bayId: number;
  readonly executionMode: ExecutionMode;
  readonly executionId: string;
  readonly tokenCount: number;
  readonly precision?: PrecisionMode;
  readonly gqaGroup0Head: number;
  readonly gqaGroup1Head: number;
  readonly mambaActiveHead: number;
  readonly mambaStateToken: number;
  readonly moeFocusToken: number;
  readonly moeFocusExpert: number;
  readonly outputFocusToken: number;
  readonly stepperActive?: boolean;
  readonly stepperStep?: number;
  readonly stepperTermBucket?: number;
  readonly reducedMotion?: boolean;
  readonly atlasWidth: number;
  readonly atlasHeight: number;
  readonly atlasByteLength: number;
}

/**
 * PR-12 deterministic RG32F value-atlas cache key covering every input that affects atlas texels
 * or mask bits while remaining invariant across cell-hover moves within the same head/expert/token.
 */
export function computeValueAtlasContentKey(input: ValueAtlasKeyInput): string {
  const modeSpecific =
    input.mode === 'cutaway_gqa'
      ? `g0=${input.gqaGroup0Head}:g1=${input.gqaGroup1Head}`
      : input.mode === 'cutaway_mamba'
        ? `mh=${input.mambaActiveHead}:mt=${input.mambaStateToken}`
        : input.mode === 'cutaway_moe'
          ? `et=${input.moeFocusToken}:ee=${input.moeFocusExpert}`
          : input.mode === 'cutaway_output'
            ? `ot=${input.outputFocusToken}`
            : 'emb';
  return [
    input.mode,
    input.bayId,
    input.executionMode,
    input.executionId,
    input.tokenCount,
    modeSpecific,
    `${input.atlasWidth}x${input.atlasHeight}:${input.atlasByteLength}`,
  ].join('|');
}

/**
 * PR-14 discrete Tower spine-wave geometry key: changes only on stage/bay transitions
 * (Embedding -> Bays 01..52 -> Final RMSNorm -> Output -> idle; ~55 transitions total
 * across a 330-frame 5.5s instructional replay).
 */
export function computeSpineWaveGeometryKey(
  progress: number | null,
  mode: SpineWaveMode,
  bayCount = NEMOTRON_SPEC.bays.length,
): string {
  if (progress === null || !Number.isFinite(progress)) {
    return 'idle';
  }
  const p = Math.max(0, Math.min(1, progress));
  if (p < SPINE_STAGE_EMBED_END) {
    return `${mode}:embedding:none`;
  }
  if (p >= SPINE_STAGE_NORM_END) {
    return `${mode}:output:none`;
  }
  if (p >= SPINE_STAGE_BAYS_END) {
    return `${mode}:final_norm:none`;
  }
  const span = SPINE_STAGE_BAYS_END - SPINE_STAGE_EMBED_END;
  const bayIdx = Math.min(
    bayCount - 1,
    Math.max(0, Math.floor(((p - SPINE_STAGE_EMBED_END) / span) * bayCount)),
  );
  return `${mode}:bay:${bayIdx + 1}`;
}

function boot(): void {
  const host = document.getElementById('stage-host');
  const canvas = document.getElementById('gl-canvas') as HTMLCanvasElement | null;
  const overlaySvg = document.getElementById('overlay-svg') as SVGSVGElement | null;
  const overlayLabels = document.getElementById('overlay-labels') as HTMLDivElement | null;
  const fallbackEl = document.getElementById('webgl-fallback');
  const memoryChartHost = document.getElementById('memory-chart-drawer');

  if (!host || !canvas || !overlaySvg || !overlayLabels || !fallbackEl || !memoryChartHost) {
    throw new Error('Required stage DOM elements are missing');
  }

  const switcherSlot = document.getElementById('model-switcher-slot');
  if (switcherSlot) {
    mountModelSwitcher(switcherSlot, {
      activeId: 'nano',
      baseUrl: import.meta.env?.BASE_URL ?? '/',
      theme: 'dark',
    });
  }

  const initialMetrics =
    measureHostMetrics(host) ?? makeViewportMetrics(0, 0, 960, 700, window.devicePixelRatio || 1);
  const initialPose = cameraPoseForSection('overview', initialMetrics);
  const reducedMotionMq = window.matchMedia?.('(prefers-reduced-motion: reduce)') ?? null;
  const reducedMotion = reducedMotionMq?.matches ?? false;
  const state: SceneState = createInitialState(initialPose, reducedMotion);

  let currentMetrics: ViewportMetrics = initialMetrics;
  let currentTowerScene: MacroSceneGeometry | null = null;
  let currentCutawayScene: CutawaySceneGeometry | null = null;
  let currentSnapshot: CameraSnapshot | null = null;
  let geometryDirty = true;
  let pendingRafId: number | null = null;
  let pendingHoverRafId: number | null = null;
  let latestHoverClientX = 0;
  let latestHoverClientY = 0;
  // The packed arrays are immutable. Hold just the current texture's backing words.
  let resident: { key: string; width: number; words: Uint32Array } | null = null;
  let lastOverlayRenderKey = '';
  let lastChromeKey = '';
  let sceneBuildVersion = 0;
  let lastSpineWaveGeoKey = 'idle';
  let flyAnim: FlyAnimation | null = null;
  let lastStepperTickMs: number | null = null;
  let lastBookendTickMs: number | null = null;
  let lastArPlayTickMs: number | null = null;
  let lastMambaTemporalTickMs: number | null = null;
  let lastMoeCycleTickMs: number | null = null;
  const bootQuery = parseNanoViewQuery();
  let urlSyncEnabled = bootQuery.view !== null || bootQuery.step !== null;
  let lastStepperCellKey = '';
  let manualCameraOverride = false;
  let lastAutoFollowedStepKey = '';
  type TriCutawayMode = 'cutaway_gqa' | 'cutaway_mamba' | 'cutaway_moe';
  const savedViewPoses: Record<TriCutawayMode, Record<GqaViewAngle, CameraPose | null>> = {
    cutaway_gqa: { three_quarter: null, near_plan: null },
    cutaway_mamba: { three_quarter: null, near_plan: null },
    cutaway_moe: { three_quarter: null, near_plan: null },
  };
  const clearSavedViewPoses = () => {
    for (const k of ['cutaway_gqa', 'cutaway_mamba', 'cutaway_moe'] as const) {
      savedViewPoses[k].three_quarter = savedViewPoses[k].near_plan = null;
    }
  };
  const triMeta = (mode: ViewMode) =>
    mode === 'cutaway_mamba'
      ? ({
          mode: 'cutaway_mamba',
          viewKey: 'mambaViewAngle',
          activeKey: 'mambaStepperActive',
          playKey: 'mambaStepperPlaying',
          stepKey: 'mambaStepperStep',
          subKey: 'mambaStepperSubProgress',
          termKey: 'mambaAccumTermProgress',
          len: MAMBA_STEPPER_STEPS.length,
          clearCells: () => { state.mambaSelectedCell = state.mambaHoveredCell = null; },
        } as const)
      : mode === 'cutaway_moe'
        ? ({
            mode: 'cutaway_moe',
            viewKey: 'moeViewAngle',
            activeKey: 'moeStepperActive',
            playKey: 'moeStepperPlaying',
            stepKey: 'moeStepperStep',
            subKey: 'moeStepperSubProgress',
            termKey: 'moeAccumTermProgress',
            len: MOE_STEPPER_STEPS.length,
            clearCells: () => { state.moeSelectedCell = state.moeHoveredCell = null; },
          } as const)
        : ({
            mode: 'cutaway_gqa',
            viewKey: 'gqaViewAngle',
            activeKey: 'gqaStepperActive',
            playKey: 'gqaStepperPlaying',
            stepKey: 'gqaStepperStep',
            subKey: 'gqaStepperSubProgress',
            termKey: 'gqaAccumTermProgress',
            len: GQA_STEPPER_STEPS.length,
            clearCells: () => { state.gqaSelectedCell = state.gqaHoveredCell = null; },
          } as const);
  const clearCutawayCells = (includeSelected = true) => {
    state.gqaHoveredCell = state.mambaHoveredCell = state.moeHoveredCell = null;
    embeddingHoveredCell = outputHoveredCell = null;
    if (includeSelected) {
      state.gqaSelectedCell = state.mambaSelectedCell = state.moeSelectedCell = null;
      state.embeddingActiveCell = state.outputActiveCell = null;
    }
  };
  const clearTriSteppers = (resetStep = false) => {
    state.gqaStepperActive = state.gqaStepperPlaying = false;
    state.mambaStepperActive = state.mambaStepperPlaying = state.mambaTemporalPlaying = false;
    state.moeStepperActive = state.moeStepperPlaying = state.moeTokenCycling = false;
    state.gqaAccumTermProgress = state.mambaAccumTermProgress = state.moeAccumTermProgress = 1;
    if (resetStep) {
      state.gqaStepperStep = state.mambaStepperStep = state.moeStepperStep = 0;
      state.gqaStepperSubProgress = state.mambaStepperSubProgress = state.moeStepperSubProgress = 0;
    }
  };
  let embeddingHoveredCell: EmbeddingCellRef | null = null;
  let outputHoveredCell: OutputCellRef | null = null;
  const bookend = (count: number) => ({ count, step: null as number | null, progress: 0 });
  const embed = bookend(EMBEDDING_STEPPER_STEPS.length);
  const output = bookend(OUTPUT_STEPPER_STEPS.length);
  const activeBookend = () => state.mode === 'cutaway_embedding' ? embed
    : state.mode === 'cutaway_output' ? output : null;
  const clearBookends = () => {
    embed.step = output.step = null;
    embed.progress = output.progress = 0;
    state.bookendStepperPlaying = false;
    lastBookendTickMs = null;
  };
  let spineWaveClock: SpineWavePlaybackState = createIdleSpineWaveState('fast');
  let spineWaveLastTickMs: number | null = null;

  const cancelPendingHover = () => {
    if (pendingHoverRafId !== null) {
      window.cancelAnimationFrame(pendingHoverRafId);
      pendingHoverRafId = null;
    }
  };

  const invalidateOverlay = () => {
    lastOverlayRenderKey = '';
  };

  const applySpineWaveStateToScene = (wave: SpineWavePlaybackState) => {
    spineWaveClock = wave;
    state.spineWaveProgress = wave.progress;
    state.spineWaveMode = wave.mode;
    state.spineWavePaused = wave.paused;
  };

  const clearSpineWave = (keepMode = true) => {
    spineWaveLastTickMs = null;
    lastSpineWaveGeoKey = 'idle';
    applySpineWaveStateToScene(createIdleSpineWaveState(keepMode ? state.spineWaveMode : 'fast'));
  };

  let device: RenderDevice | null = null;
  let solidsPass: SolidsPass | null = null;
  let sheetsPass: SheetsPass | null = null;
  let linesPass: LinesPass | null = null;
  let ribbonsPass: RibbonsPass | null = null;
  let flatFlowPass: FlatFlowRibbonsPass | null = null;

  const toggleDialog = (key: 'shortcutsOpen' | 'memoryChartOpen') => {
    const open = !state[key];
    // Close first so the next focus trap inherits the original opener.
    if (state.shortcutsOpen || state.memoryChartOpen) {
      state.shortcutsOpen = state.memoryChartOpen = false;
      syncUi();
    }
    if (open) {
      state[key] = true;
      syncUi();
    }
  };
  const openMemoryChartFromFallback = () => toggleDialog('memoryChartOpen');

  const buildPasses = (gl: WebGL2RenderingContext) => {
    const passes: { dispose(): void }[] = [];
    const keep = <T extends { dispose(): void }>(pass: T): T => {
      passes.push(pass);
      return pass;
    };
    try {
      [solidsPass, sheetsPass, linesPass, ribbonsPass, flatFlowPass] = [
        keep(new SolidsPass(gl)), keep(new SheetsPass(gl)), keep(new LinesPass(gl)),
        keep(new RibbonsPass(gl)), keep(new FlatFlowRibbonsPass(gl)),
      ];
    } catch (error) {
      for (const pass of passes) pass.dispose();
      throw error;
    }
  };

  try {
    device = new RenderDevice(canvas);
    buildPasses(device.gl);
  } catch (err) {
    device?.dispose();
    device = null;
    const detail = err instanceof Error ? err.message : 'WebGL2 unavailable';
    showFallbackCard(
      fallbackEl,
      '3D WebGL2 Canvas Unavailable',
      `Your browser could not initialize a WebGL2 context (${detail}). The 22-beat architectural walkthrough, token scrubber, precision toggle, and interactive 1 → 1M memory scaling chart remain fully available.`,
      openMemoryChartFromFallback,
      true,
    );
  }

  const overlay = new MacroOverlay(overlaySvg, overlayLabels);
  const controlEls = queryControlsElements();

  const measureInsets = () => {
    const stage = host.getBoundingClientRect();
    const bar = controlEls.floatingToolbar.getBoundingClientRect();
    const dock = controlEls.gqaMathDock.getBoundingClientRect();
    return {
      stacked: bar.bottom <= stage.top,
      topInsetPx: bar.bottom > stage.top ? bar.bottom - stage.top + 8 : 12,
      bottomInsetPx: dock.height && dock.top < stage.bottom ? stage.bottom - dock.top + 8 : 12,
    };
  };

  const cancelFly = () => {
    flyAnim = null;
  };

  /** Non-destructive tour exploration marker (V5 Audit S4): never destroys tourActive. */
  const markTourExploring = (): boolean => {
    if (state.tourActive && !state.tourExploring) {
      state.tourExploring = true;
      return true;
    }
    return false;
  };

  const markManualCameraControl = () => {
    cancelFly();
    const enteredExploring = markTourExploring();
    if (!manualCameraOverride || enteredExploring) {
      manualCameraOverride = true;
      syncUi();
    }
  };

  const flyToPose = (targetPose: CameraPose) => {
    if (state.reducedMotion) {
      flyAnim = null;
      state.camera = cloneCameraPose(targetPose);
      scheduleDraw();
      return;
    }
    flyAnim = {
      from: cloneCameraPose(state.camera),
      to: cloneCameraPose(targetPose),
      startMs: performance.now(),
      durationMs: CAMERA_FLY_DURATION_MS,
    };
    scheduleDraw();
  };

  let queryHead = 0;
  const selectQueryHead = (head: number) => {
    if (!Number.isInteger(head) || head < 0 || head > 31) return;
    queryHead = head;
    if (head < 16) state.gqaActiveGroup0Head = head;
    else state.gqaActiveGroup1Head = head;
  };

  const applyHeadSelectionToGroupHeads = (partId: string | null) => {
    const gqaHead = parseQueryHeadPartId(partId);
    if (gqaHead !== null) {
      selectQueryHead(gqaHead);
      return;
    }
    const mambaHead = parseMambaHeadPartId(partId);
    if (mambaHead !== null) {
      state.mambaActiveHead = mambaHead;
      return;
    }
    const moeExp = parseMoeExpertPartId(partId);
    if (moeExp !== null) {
      state.moeActiveExpert = moeExp;
    }
  };

  const activeViewAngleForMode = (mode: Exclude<ViewMode, 'tower'>): GqaViewAngle =>
    mode === 'cutaway_embedding' || mode === 'cutaway_output'
      ? 'three_quarter'
      : mode === 'cutaway_mamba'
        ? state.mambaViewAngle
        : mode === 'cutaway_moe'
          ? state.moeViewAngle
          : state.gqaViewAngle;

  // Single authoritative unified 52-layer miniature model + bounded execution cache + isolated Tour/Free-Explore AR sessions
  const hybridModel = createDefaultHybridModel();
  const hybridCache = new HybridExecutionCache(16);
  let decodeSessions: DualDecodeSessionStore = createDualDecodeSessionStore(
    hybridModel,
    state.precision,
  );

  const activeDecodeSession = (): HybridDecodeSession => {
    const resolved = resolveActiveDecodeSession(
      decodeSessions,
      state.tourActive,
      state.tourBeat,
      hybridModel,
      state.precision,
    );
    decodeSessions = resolved.store;
    return resolved.session;
  };

  const activeDecodeSessionOrNull = (): HybridDecodeSession | null =>
    state.executionMode === 'ar_decode' ? activeDecodeSession() : null;

  // Sessions are immutable snapshots. Navigation (even between branches
  // sharing a step), reset and decode all replace the identity.
  let staged: { source: HybridDecodeSession; id: number } | null = null;
  const candidate = (session: HybridDecodeSession | null) => {
    if (staged && staged.source !== session) staged = null;
    return staged?.id ?? null;
  };
  const fullExecution = () => state.executionMode === 'ar_decode' ? null : activeHybridExecution();
  const activeHybridExecution = (): HybridExecutionResult =>
    getOrRunHybridExecution(hybridModel, hybridCache, {
      tokenIds: defaultTokenIdsForLength(state.tokens),
    });

  const activeCutawayTokens = (): number =>
    state.executionMode === 'ar_decode'
      ? getActiveDecodeStep(activeDecodeSession()).tokens
      : state.tokens;

  const activeMambaSim = () =>
    sliceMambaSimTailWindow(
      state.executionMode === 'ar_decode'
        ? getActiveDecodeStep(activeDecodeSession()).getMambaTrace(state.mambaBayId)
        : activeHybridExecution().getMambaTrace(state.mambaBayId),
    );

  const activeMoeSim = () =>
    sliceMoeSimTailWindow(
      state.executionMode === 'ar_decode'
        ? getActiveDecodeStep(activeDecodeSession()).getMoeTrace(state.moeBayId)
        : activeHybridExecution().getMoeTrace(state.moeBayId),
    );

  const activeGqaSim = () =>
    sliceGqaSimTailWindow(
      state.executionMode === 'ar_decode'
        ? getActiveDecodeStep(activeDecodeSession()).getGqaTrace(state.gqaBayId)
        : activeHybridExecution().getGqaTrace(state.gqaBayId),
    );

  const activeMoeFocusToken = (): number =>
    resolveActiveMoeFocusToken(state.moeFocusToken, activeCutawayTokens());

  const activeMoeFocusExpert = (sim = activeMoeSim(), tok = activeMoeFocusToken()): number => {
    if (state.moeActiveExpert !== null) {
      return Math.max(0, Math.min(sim.nRoutedExperts - 1, state.moeActiveExpert));
    }
    return sim.topk_indices[tok * sim.topK];
  };


  const resolveActiveGqaCell = (): GqaCellRef | null => {
    if (state.mode !== 'cutaway_gqa') return null;
    if (state.gqaHoveredCell) return state.gqaHoveredCell;
    if (state.gqaSelectedCell) return state.gqaSelectedCell;
    if (state.gqaStepperActive) {
      const sim = activeGqaSim();
      return stepperCellForState(
        sim,
        queryHead,
        state.gqaStepperStep,
        state.gqaStepperSubProgress,
      );
    }
    return null;
  };

  const activeMambaStateToken = (): number =>
    resolveActiveMambaStateToken(state.mambaStateToken, activeCutawayTokens());

  const resolveActiveMambaCell = (): MambaCellRef | null => {
    if (state.mode !== 'cutaway_mamba') return null;
    const sim = activeMambaSim();
    return resolveEffectiveMambaCell({
      sim,
      tokens: sim.tokens,
      activeHead: state.mambaActiveHead,
      mambaStateToken: state.mambaStateToken,
      mambaTemporalPlaying: state.mambaTemporalPlaying,
      mambaHoveredCell: state.mambaHoveredCell,
      mambaSelectedCell: state.mambaSelectedCell,
      mambaStepperActive: state.mambaStepperActive,
      mambaStepperStep: state.mambaStepperStep,
      mambaStepperSubProgress: state.mambaStepperSubProgress,
    });
  };

  const resolveActiveMoeCell = (): MoeCellRef | null => {
    if (state.mode !== 'cutaway_moe') return null;
    const sim = activeMoeSim();
    return resolveEffectiveMoeCell({
      sim,
      moeFocusToken: state.moeFocusToken,
      moeActiveExpert: state.moeActiveExpert,
      moeTokenCycling: state.moeTokenCycling,
      moeHoveredCell: state.moeHoveredCell,
      moeSelectedCell: state.moeSelectedCell,
      moeStepperActive: state.moeStepperActive,
      moeStepperStep: state.moeStepperStep,
      moeStepperSubProgress: state.moeStepperSubProgress,
    });
  };

  const activeEmbeddingPayload = () => {
    if (state.executionMode === 'ar_decode') {
      const step = getActiveDecodeStep(activeDecodeSession());
      return {
        embedding: { X: step.X_embed },
        tokenIds: step.newTokenIds,
        tokenLabels: step.newTokenLabels,
        startTokenOffset: step.prefixTokens,
      };
    }
    const exec = activeHybridExecution();
    return {
      embedding: { X: exec.X_embed },
      tokenIds: exec.tokenIds,
      tokenLabels: exec.tokenLabels,
      startTokenOffset: 0,
    };
  };

  const activeOutputPayload = () => {
    if (state.executionMode === 'ar_decode') {
      const step = getActiveDecodeStep(activeDecodeSession());
      return {
        residualIn: step.residualStreams[step.residualStreams.length - 1],
        finalNorm: step.finalNorm,
        lmHead: step.lmHead,
        tokenLabels: step.newTokenLabels,
        startTokenOffset: step.prefixTokens,
        isArDecode: true,
      };
    }
    const exec = activeHybridExecution();
    return {
      residualIn: exec.residualStreams[exec.residualStreams.length - 1],
      finalNorm: exec.finalNorm,
      lmHead: exec.lmHead,
      tokenLabels: exec.tokenLabels,
      startTokenOffset: 0,
      isArDecode: false,
    };
  };

  const clampedEmbeddingFocusToken = (tokenCount: number): number =>
    Math.max(0, Math.min(Math.max(0, tokenCount - 1), state.embeddingFocusToken));

  const clampedOutputFocusToken = (tokenCount: number): number =>
    Math.max(0, Math.min(Math.max(0, tokenCount - 1), state.outputFocusToken));

  const buildActiveCutaway = (): CutawaySceneGeometry | null => {
    const common = {
      precision: state.precision,
      selectedPart: state.selectedPart,
      hoveredPart: state.hoveredPart,
    };
    if (state.mode === 'cutaway_embedding') {
      const payload = activeEmbeddingPayload();
      return buildEmbeddingCutaway({
        ...common,
        model: hybridModel,
        embedding: payload.embedding,
        tokenIds: payload.tokenIds,
        tokenLabels: payload.tokenLabels,
        startTokenOffset: payload.startTokenOffset,
        focusToken: clampedEmbeddingFocusToken(payload.tokenIds.length),
        activeCell: embeddingHoveredCell ?? state.embeddingActiveCell,
      });
    }
    if (state.mode === 'cutaway_output') {
      const payload = activeOutputPayload();
      return buildOutputCutaway({
        ...common,
        model: hybridModel,
        residualIn: payload.residualIn,
        finalNorm: payload.finalNorm,
        lmHead: payload.lmHead,
        tokenLabels: payload.tokenLabels,
        startTokenOffset: payload.startTokenOffset,
        focusToken: clampedOutputFocusToken(payload.tokenLabels.length),
        activeCell: outputHoveredCell ?? state.outputActiveCell,
        isArDecode: payload.isArDecode,
        metadata: { candidateMode: payload.isArDecode && state.tokens < activeDecodeSession().maxTokens ? 'stage' : 'inspect' },
        selectedCandidateTokenId: candidate(activeDecodeSessionOrNull()),
      });
    }
    if (state.mode === 'cutaway_mamba') {
      const sim = activeMambaSim();
      const termProgress = resolveMambaAccumTermProgress(
        sim, state.mambaStepperStep, state.mambaStepperSubProgress, state.mambaStepperActive,
        state.reducedMotion, state.mambaHoveredCell !== null || state.mambaSelectedCell !== null, state.mambaStateToken,
      );
      state.mambaAccumTermProgress = termProgress;
      return buildMambaCutaway({
        ...common,
        bayId: state.mambaBayId,
        tokens: sim.tokens,
        activeHead: state.mambaActiveHead,
        activeCell: resolveActiveMambaCell(),
        stepperStep: state.mambaStepperActive ? state.mambaStepperStep : null,
        stepperActive: state.mambaStepperActive,
        stepperSubProgress: state.mambaStepperSubProgress,
        termProgress,
        reducedMotion: state.reducedMotion,
        viewAngle: state.mambaViewAngle,
        stateTokenIndex: state.mambaStateToken,
        simOverride: sim,
      });
    }
    if (state.mode === 'cutaway_moe') {
      const sim = activeMoeSim();
      const termProgress = resolveMoeAccumTermProgress(
        sim, state.moeStepperStep, state.moeStepperSubProgress, state.moeStepperActive,
        state.reducedMotion, state.moeHoveredCell !== null || state.moeSelectedCell !== null,
      );
      state.moeAccumTermProgress = termProgress;
      return buildMoECutaway({
        ...common,
        bayId: state.moeBayId,
        tokens: sim.tokens,
        focusToken: activeMoeFocusToken(),
        activeExpert: state.moeActiveExpert ?? undefined,
        activeCell: resolveActiveMoeCell(),
        stepperStep: state.moeStepperActive ? state.moeStepperStep : null,
        stepperActive: state.moeStepperActive,
        stepperSubProgress: state.moeStepperSubProgress,
        termProgress,
        reducedMotion: state.reducedMotion,
        viewAngle: state.moeViewAngle,
        simOverride: sim,
      });
    }
    if (state.mode === 'cutaway_gqa') {
      const sim = activeGqaSim();
      const termProgress = resolveGqaAccumTermProgress(
        sim, state.gqaStepperStep, state.gqaStepperSubProgress, state.gqaStepperActive,
        state.reducedMotion, state.gqaHoveredCell !== null || state.gqaSelectedCell !== null,
      );
      state.gqaAccumTermProgress = termProgress;
      return buildGqaCutaway({
        ...common,
        bayId: state.gqaBayId,
        tokens: sim.tokens,
        activeGroup0Head: state.gqaActiveGroup0Head,
        activeGroup1Head: state.gqaActiveGroup1Head,
        activeCell: resolveActiveGqaCell(),
        stepperStep: state.gqaStepperActive ? state.gqaStepperStep : null,
        stepperActive: state.gqaStepperActive,
        stepperPulsePhase: state.gqaStepperSubProgress,
        termProgress,
        reducedMotion: state.reducedMotion,
        viewAngle: state.gqaViewAngle,
        simOverride: sim,
      });
    }
    return null;
  };

  const currentExecutionIdentity = (): string =>
    state.executionMode === 'ar_decode'
      ? getActiveDecodeStep(activeDecodeSession()).stepExecutionId
      : activeHybridExecution().executionId;

  const currentAtlasKeyForCutaway = (cutaway: CutawaySceneGeometry): string => {
    const atlas = cutaway.valueAtlas;
    if (!atlas) return '';
    const tokenCount = activeCutawayTokens();
    const inspected = cutaway.outputFormula?.cell;
    return computeValueAtlasContentKey({
      mode: state.mode,
      bayId: cutaway.bayId,
      executionMode: state.executionMode,
      executionId: currentExecutionIdentity(),
      tokenCount,
      gqaGroup0Head: cutaway.gqaStats?.activeGroup0Head ?? state.gqaActiveGroup0Head,
      gqaGroup1Head: cutaway.gqaStats?.activeGroup1Head ?? state.gqaActiveGroup1Head,
      mambaActiveHead: cutaway.mambaStats?.activeHead ?? state.mambaActiveHead,
      mambaStateToken: cutaway.mambaStats?.stateTokenIndex ?? activeMambaStateToken(),
      moeFocusToken: cutaway.moeStats?.focusToken ?? activeMoeFocusToken(),
      moeFocusExpert:
        cutaway.moeStats?.focusExpert ??
        (state.mode === 'cutaway_moe' ? activeMoeFocusExpert(cutaway.moeSim ?? activeMoeSim()) : 0),
      outputFocusToken: inspected?.tensor === 'logits' || inspected?.tensor === 'probs'
        ? inspected.tokenIndex ?? 0 : clampedOutputFocusToken(tokenCount),
      atlasWidth: atlas.width,
      atlasHeight: atlas.height,
      atlasByteLength: atlas.data.byteLength,
    });
  };

  const rebuildSceneIfNeeded = () => {
    if (!geometryDirty && ((state.mode === 'tower' && currentTowerScene) || (state.mode !== 'tower' && currentCutawayScene))) {
      return;
    }
    if (state.mode === 'tower') {
      currentTowerScene = buildMacroSpine({
        spec: NEMOTRON_SPEC,
        tokens: state.tokens,
        precision: state.precision,
        selectedBay: state.selectedBay,
        hoveredBay: state.hoveredBay,
        propagationWave:
          state.spineWaveProgress !== null
            ? {
                progress: state.spineWaveProgress,
                mode: state.spineWaveMode,
              }
            : null,
      });
      currentCutawayScene = null;
      sceneBuildVersion++;
      if (device && !device.isLost && solidsPass && linesPass && ribbonsPass) {
        solidsPass.upload(currentTowerScene.solidData, currentTowerScene.solidCount);
        linesPass.upload(currentTowerScene.lineData, currentTowerScene.lineCount);
        ribbonsPass.upload(currentTowerScene.ribbonData, currentTowerScene.ribbonCount);
      }
    } else {
      currentCutawayScene = buildActiveCutaway();
      sceneBuildVersion++;
      if (
        currentCutawayScene &&
        device &&
        !device.isLost &&
        solidsPass &&
        sheetsPass &&
        linesPass &&
        ribbonsPass &&
        flatFlowPass
      ) {
        if (currentCutawayScene.sheetData && currentCutawayScene.sheetCount && currentCutawayScene.sheetCount > 0) {
          if (currentCutawayScene.valueAtlas) {
            const key = currentAtlasKeyForCutaway(currentCutawayScene);
            if (key !== resident?.key) {
              const { width, height, data } = currentCutawayScene.valueAtlas;
              const words = new Uint32Array(data.buffer, data.byteOffset, data.length);
              // Distinct selections can resolve to identical values. Compare exact
              // RG32F bits (including masks and signed zeros) for matching shapes.
              const prev = resident?.words;
              if (width !== resident?.width || prev?.length !== words.length ||
                  words.some((word, i) => word !== prev[i])) {
                sheetsPass.uploadValueAtlas(width, height, data);
              }
              resident = { key, width, words };
            }
          }
          sheetsPass.upload(
            currentCutawayScene.sheetData,
            currentCutawayScene.sheetCount,
            currentCutawayScene.sheetBasisData,
            currentCutawayScene.sheetRevealData,
          );
          linesPass.upload(currentCutawayScene.lineData, currentCutawayScene.lineCount);
          flatFlowPass.upload(
            currentCutawayScene.flowVertices ?? new Float32Array(0),
            currentCutawayScene.flowIndices ?? new Uint32Array(0),
          );
        } else {
          solidsPass.upload(currentCutawayScene.solidData, currentCutawayScene.solidCount);
          linesPass.upload(currentCutawayScene.lineData, currentCutawayScene.lineCount);
          ribbonsPass.upload(currentCutawayScene.ribbonData, currentCutawayScene.ribbonCount);
        }
      }
    }
    geometryDirty = false;
  };

  const startSpineWave = (mode: SpineWaveMode = 'fast') => {
    if (state.mode !== 'tower') return;
    const started = startSpineWavePlayback(mode, state.reducedMotion);
    applySpineWaveStateToScene(started);
    lastSpineWaveGeoKey = computeSpineWaveGeometryKey(started.progress, started.mode);
    spineWaveLastTickMs = state.reducedMotion ? null : performance.now();
    geometryDirty = true;
    rebuildSceneIfNeeded();
    syncUi();
    scheduleDraw();
  };

  const syncUi = () => {
    const session = activeDecodeSessionOrNull();
    controls.sync(
      state,
      currentCutawayScene,
      manualCameraOverride,
      fullExecution(),
      session,
      candidate(session),
      activeBookend(),
    );
    memoryDrawer.sync(state.memoryChartOpen, state.precision, state.memoryProbeTokens);
    invalidateOverlay();
  };

  const getActiveCutawayStepper = (): { active: boolean; playing: boolean; step: number } | null => {
    const stage = activeBookend();
    if (stage) {
      return {
        active: stage.step !== null || state.bookendStepperPlaying,
        playing: state.bookendStepperPlaying,
        step: stage.step ?? 0,
      };
    }
    if (state.mode === 'tower') return null;
    const m = triMeta(state.mode);
    return { active: state[m.activeKey], playing: state[m.playKey], step: state[m.stepKey] };
  };

  const syncUrlFromState = (enable = false) => {
    if (enable) urlSyncEnabled = true;
    if (!urlSyncEnabled) return;
    const stepParam =
      state.mode !== 'tower'
        ? (() => {
            const st = getActiveCutawayStepper();
            return st?.active ? st.step : null;
          })()
        : state.executionMode === 'ar_decode'
          ? activeDecodeSession().activeStepIndex
          : null;
    syncViewQueryParams(state.mode, stepParam);
  };

  const focusCameraOnActiveOpStep = (force = false) => {
    if (state.mode === 'tower' || !currentCutawayScene) return;
    if (!state.stepperAutoFollow) return;
    if (manualCameraOverride && !force) return;
    const stepper = getActiveCutawayStepper();
    if (!stepper || !stepper.active) return;

    const viewAngle = activeViewAngleForMode(state.mode);
    const stepKey = `${state.mode}:${viewAngle}:${stepper.step}`;
    if (!force && stepKey === lastAutoFollowedStepKey) return;

    const opBounds = resolveOpFocusBounds(currentCutawayScene, stepper.step);
    if (!opBounds) return;
    lastAutoFollowedStepKey = stepKey;
    flyToPose(
      cameraPoseForOpStep(
        state.mode,
        opBounds,
        currentMetrics,
        viewAngle,
        measureInsets(),
      ),
    );
  };

  const setBookendStageCell = (clamped: number) => {
    if (state.mode === 'cutaway_embedding') {
      const payload = activeEmbeddingPayload();
      const tok = clampedEmbeddingFocusToken(payload.tokenIds.length);
      const vid = payload.tokenIds[tok] ?? 0;
      embeddingHoveredCell = null;
      state.embeddingActiveCell =
        clamped === 0
          ? { tensor: 'token_strip', row: tok, col: 0, tokenIndex: tok, vocabId: vid }
          : clamped === 1
            ? { tensor: 'w_embed', row: vid, col: 0, tokenIndex: tok, vocabId: vid }
            : { tensor: 'x_embed', row: 0, col: tok, tokenIndex: tok, vocabId: vid };
    } else {
      const payload = activeOutputPayload();
      const tok = clampedOutputFocusToken(payload.tokenLabels.length);
      const topCand = payload.lmHead.topKByToken[tok]?.[0]?.tokenId ?? 0;
      outputHoveredCell = null;
      state.outputActiveCell =
        clamped === 0
          ? { tensor: 'residual_in', row: tok, col: 0, tokenIndex: tok }
          : clamped === 1
            ? { tensor: 'final_norm', row: tok, col: 0, tokenIndex: tok }
            : clamped === 2
              ? { tensor: 'w_lm_head', row: topCand, col: 0, vocabId: topCand }
              : clamped === 3
                ? { tensor: 'logits', row: topCand, col: 0, tokenIndex: tok, vocabId: topCand }
                : { tensor: 'probs', row: topCand, col: 0, tokenIndex: tok, vocabId: topCand };
    }
  };

  const applyBookendStepFocus = (step: number, progress?: number, tour = false) => {
    const stage = activeBookend();
    if (!stage) return;
    state.bookendStepperPlaying = false;
    lastBookendTickMs = null;
    const clamped = Math.max(0, Math.min(stage.count - 1, step));
    stage.progress = progress ?? clamped / stage.count;
    if (progress !== undefined && stage.step === clamped) {
      syncUi();
      return;
    }
    stage.step = clamped;
    setBookendStageCell(clamped);
    if (!tour) {
      manualCameraOverride = false;
      markDirtyAndSchedule(true);
      focusCameraOnActiveOpStep(true);
      syncUrlFromState(true);
    }
  };

  const moveBookend = (delta: number) => {
    const stage = activeBookend();
    if (!stage) return false;
    const current = stage.step ?? (delta > 0 ? -1 : 0);
    applyBookendStepFocus((current + delta + stage.count) % stage.count);
    return true;
  };

  const toggleCutawayStepperPlay = (fromTourBar = false) => {
    if (state.mode === 'tower') return;
    if (!fromTourBar) markTourExploring();

    const stage = activeBookend();
    if (stage) {
      if (state.reducedMotion) {
        moveBookend(1);
        return;
      }
      if (state.bookendStepperPlaying) {
        state.bookendStepperPlaying = false;
        lastBookendTickMs = null;
        syncUi();
      } else {
        if (stage.step === null) {
          stage.step = 0;
          stage.progress = 0;
          setBookendStageCell(0);
          geometryDirty = true;
        } else if (stage.progress >= 0.999) {
          stage.progress = stage.step / stage.count;
        }
        state.bookendStepperPlaying = true;
        lastBookendTickMs = null;
        rebuildSceneIfNeeded();
        syncUi();
        focusCameraOnActiveOpStep(false);
        scheduleDraw();
      }
      return;
    }

    const m = triMeta(state.mode);
    m.clearCells();
    if (state.mode === 'cutaway_mamba') {
      state.mambaTemporalPlaying = false;
      lastMambaTemporalTickMs = null;
    } else if (state.mode === 'cutaway_moe') {
      state.moeTokenCycling = false;
      lastMoeCycleTickMs = null;
    }
    if (state.reducedMotion) {
      state[m.activeKey] = true;
      state[m.playKey] = false;
      state[m.stepKey] = (state[m.stepKey] + 1) % m.len;
      state[m.subKey] = 0;
      manualCameraOverride = false;
      markDirtyAndSchedule(true);
      focusCameraOnActiveOpStep(true);
      return;
    }
    if (state[m.activeKey] && state[m.playKey]) {
      state[m.playKey] = false;
      lastStepperTickMs = null;
      syncUi();
    } else {
      state[m.activeKey] = true;
      state[m.playKey] = true;
      lastStepperTickMs = null;
      markDirtyAndSchedule(true);
      focusCameraOnActiveOpStep(false);
    }
  };

  const markDirtyAndSchedule = (rebuildGeometry: boolean) => {
    if (rebuildGeometry) {
      geometryDirty = true;
      rebuildSceneIfNeeded();
    }
    syncUi();
    scheduleDraw();
  };

  const flyCameraForBeat = (beatIndex: number) => {
    const beat = getWalkthroughBeat(beatIndex);
    manualCameraOverride = false;
    lastAutoFollowedStepKey = '';
    if (beat.mode === 'tower') {
      flyToPose(cameraPoseForSection(beat.section, currentMetrics));
      return;
    }
    if (!currentCutawayScene) return;
    if (beat.mode === 'cutaway_embedding' || beat.mode === 'cutaway_output') {
      if (beat.stepperStep !== undefined && beat.stepperStep > 0) {
        const opBounds = resolveOpFocusBounds(currentCutawayScene, beat.stepperStep);
        if (opBounds) {
          flyToPose(
            cameraPoseForOpStep(
              beat.mode,
              opBounds,
              currentMetrics,
              'three_quarter',
              measureInsets(),
            ),
          );
          return;
        }
      }
      flyToPose(
        cameraPoseForCutaway(
          beat.mode,
          currentCutawayScene.fitBounds,
          currentMetrics,
          'three_quarter',
          measureInsets(),
        ),
      );
      return;
    }
    if (beat.stepperStep !== undefined && state.stepperAutoFollow) {
      focusCameraOnActiveOpStep(true);
      return;
    }
    flyToPose(
      cameraPoseForCutaway(
        beat.mode,
        currentCutawayScene.fitBounds,
        currentMetrics,
        activeViewAngleForMode(beat.mode),
        measureInsets(),
      ),
    );
  };

  let savedSection = state.section;
  let savedBay = state.selectedBay;
  const saveMacro = () => {
    savedSection = state.section;
    savedBay = state.selectedBay;
    state.savedMacroCamera = cloneCameraPose(state.camera);
  };

  const stopPlayback = () => {
    cancelFly();
    cancelPendingHover();
    state.gqaStepperPlaying = state.mambaStepperPlaying = state.moeStepperPlaying = false;
    state.mambaTemporalPlaying = state.moeTokenCycling = false;
    state.bookendStepperPlaying = state.arDecodePlaying = false;
    lastStepperTickMs = lastBookendTickMs = lastArPlayTickMs = lastMambaTemporalTickMs = lastMoeCycleTickMs = spineWaveLastTickMs = null;
    lastStepperCellKey = lastAutoFollowedStepKey = '';
  };

  const applyTourBeat = (beatIndex: number) => {
    const beat = getWalkthroughBeat(beatIndex);
    if (state.mode === 'tower' && beat.mode !== 'tower') {
      saveMacro();
    }

    stopPlayback();
    staged = null;
    state.tourActive = true;
    state.tourBeat = beat.index;
    state.tourChapter = beat.chapterIndex;
    state.tourExploring = false;
    state.precision = beat.precision;
    state.section = beat.section;
    state.selectedBay = beat.selectedBay;
    state.hoveredBay = null;
    state.selectedPart = null;
    state.hoveredPart = null;

    // Clear stale pinned/hovered cells & playback timers before staging the new beat
    clearCutawayCells(true);
    clearTriSteppers(false);
    clearBookends();
    clearSpineWave(false);

    if (beat.mambaBayId) state.mambaBayId = beat.mambaBayId;
    if (beat.moeBayId) state.moeBayId = beat.moeBayId;
    if (beat.gqaBayId) state.gqaBayId = beat.gqaBayId;
    selectQueryHead(beat.gqaHead ?? 0);

    state.executionMode = beat.executionMode;
    if (
      beat.executionMode === 'ar_decode' ||
      beat.arAction === 'step_once_with_wave' ||
      beat.arAction === 'inspect_cached_gqa' ||
      beat.arAction === 'invite_branch_and_chart'
    ) {
      decodeSessions = ensureTourArDecodeSession(decodeSessions, hybridModel, beat.precision);
      const activeStep = getActiveDecodeStep(decodeSessions.tour!);
      state.tokens = activeStep.totalTokens;
      state.embeddingFocusToken = Math.max(0, activeStep.tokens - 1);
      state.outputFocusToken = Math.max(0, activeStep.tokens - 1);
    } else {
      state.tokens = beat.tokens;
      state.embeddingFocusToken = Math.max(0, state.tokens - 1);
      state.outputFocusToken = Math.max(0, state.tokens - 1);
    }

    state.mambaStateToken = null;
    state.moeFocusToken = null;
    state.moeActiveExpert = null;
    state.mode = beat.mode;

    if (beat.stepperStep !== undefined) {
      if (activeBookend()) {
        applyBookendStepFocus(beat.stepperStep, undefined, true);
      } else if (beat.mode !== 'tower') {
        const m = triMeta(beat.mode);
        state[m.activeKey] = true;
        state[m.stepKey] = beat.stepperStep;
        state[m.subKey] = 0;
        state[m.playKey] = Boolean(beat.stepperAutoPlay && !state.reducedMotion);
      }
    }

    geometryDirty = true;
    rebuildSceneIfNeeded();
    manualCameraOverride = false;
    lastAutoFollowedStepKey = '';
    syncUi();
    syncUrlFromState(true);

    flyCameraForBeat(beat.index);

    if (beat.arAction === 'step_once_with_wave' && state.mode === 'tower') {
      startSpineWave('instructional');
    } else {
      scheduleDraw();
    }
  };

  const exitTourToFreeExplore = () => {
    if (!state.tourActive && !state.tourExploring) return;
    stopPlayback();
    clearSpineWave(false);
    staged = null;
    state.tourActive = false;
    state.tourExploring = false;
    if (state.executionMode === 'ar_decode') {
      const activeStep = getActiveDecodeStep(activeDecodeSession());
      state.tokens = activeStep.totalTokens;
      state.embeddingFocusToken = Math.max(0, activeStep.tokens - 1);
      state.outputFocusToken = Math.max(0, activeStep.tokens - 1);
      state.mambaStateToken = state.moeFocusToken = state.moeActiveExpert = null;
      clearCutawayCells(true);
    }
    markDirtyAndSchedule(true);
  };

  const selectMode = (nextMode: ViewMode, customPose?: CameraPose, keepTour = false) => {
    if (!keepTour) markTourExploring();
    if (state.mode === 'tower' && nextMode !== 'tower') {
      saveMacro();
    } else if (state.mode === 'cutaway_embedding' && nextMode !== 'cutaway_embedding' && manualCameraOverride) {
      state.savedEmbedPose = cloneCameraPose(state.camera);
    } else if (state.mode === 'cutaway_output' && nextMode !== 'cutaway_output' && manualCameraOverride) {
      state.savedOutputPose = cloneCameraPose(state.camera);
    }

    const modeChanged = state.mode !== nextMode;
    state.mode = nextMode;
    state.hoveredBay = state.hoveredPart = null;
    clearCutawayCells(modeChanged);
    if (modeChanged) {
      staged = null;
      state.selectedPart = null;
      clearBookends();
      state.arDecodePlaying = false;
      lastArPlayTickMs = null;
      if (nextMode !== 'tower') {
        clearSpineWave(true);
      }
      if (nextMode !== 'cutaway_gqa') {
        state.gqaStepperPlaying = false;
      }
      if (nextMode !== 'cutaway_mamba') {
        state.mambaStepperPlaying = false;
        state.mambaTemporalPlaying = false;
        lastMambaTemporalTickMs = null;
      }
      if (nextMode !== 'cutaway_moe') {
        state.moeStepperPlaying = false;
        state.moeTokenCycling = false;
        lastMoeCycleTickMs = null;
      }
      lastStepperTickMs = null;
      lastStepperCellKey = '';
    }
    if (nextMode === 'tower' && modeChanged && !customPose) {
      state.section = savedSection;
      state.selectedBay = savedBay;
    }
    if (nextMode === 'cutaway_embedding') state.section = 'embedding';
    else if (nextMode === 'cutaway_mamba') state.section = 'mamba';
    else if (nextMode === 'cutaway_moe') state.section = 'moe';
    else if (nextMode === 'cutaway_gqa') state.section = 'gqa';
    else if (nextMode === 'cutaway_output') state.section = 'output';

    manualCameraOverride = false;
    lastAutoFollowedStepKey = '';
    geometryDirty = true;
    rebuildSceneIfNeeded();
    syncUi();
    syncUrlFromState(true);

    if (customPose) {
      flyToPose(customPose);
    } else if (nextMode === 'tower') {
      flyToPose(state.savedMacroCamera);
    } else if (nextMode === 'cutaway_embedding' && state.savedEmbedPose) {
      flyToPose(cloneCameraPose(state.savedEmbedPose));
    } else if (nextMode === 'cutaway_output' && state.savedOutputPose) {
      flyToPose(cloneCameraPose(state.savedOutputPose));
    } else if (currentCutawayScene) {
      const stepper = getActiveCutawayStepper();
      if (stepper?.active && state.stepperAutoFollow) {
        focusCameraOnActiveOpStep(true);
      } else {
        flyToPose(
          cameraPoseForCutaway(
            nextMode,
            currentCutawayScene.fitBounds,
            currentMetrics,
            activeViewAngleForMode(nextMode),
            measureInsets(),
          ),
        );
      }
    }

    scheduleDraw();
  };

  const selectSection = (section: TocSectionId) => {
    markTourExploring();
    // If already in a cutaway and user clicks any cutaway section in TOC, switch cutaways cleanly!
    if (state.mode !== 'tower') {
      if (section === 'embedding') {
        selectMode('cutaway_embedding');
        return;
      }
      if (section === 'mamba') {
        selectMode('cutaway_mamba');
        return;
      }
      if (section === 'moe') {
        selectMode('cutaway_moe');
        return;
      }
      if (section === 'gqa') {
        selectMode('cutaway_gqa');
        return;
      }
      if (section === 'output') {
        selectMode('cutaway_output');
        return;
      }
    }

    state.section = section;
    if (section === 'mamba') state.selectedBay = 1;
    else if (section === 'moe') state.selectedBay = 2;
    else if (section === 'gqa') state.selectedBay = 6;
    else if (section === 'kv_fp8') state.selectedBay = 42;
    else if (section === 'overview' || section === 'embedding' || section === 'output') {
      state.selectedBay = null;
    }
    state.hoveredBay = null;
    state.selectedPart = null;
    state.hoveredPart = null;

    const targetPose = cameraPoseForSection(section, currentMetrics);
    if (state.mode !== 'tower') {
      selectMode('tower', targetPose);
      return;
    }
    flyToPose(targetPose);
    markDirtyAndSchedule(true);
  };

  const inspectInternals = (kind: BayKind, bayId?: number) => {
    if (bayId !== undefined && !hasCutaway(bayId)) return;
    if (kind === 'M') {
      state.mambaBayId = bayId === 42 ? 42 : 1;
      selectMode('cutaway_mamba');
    } else if (kind === 'E') {
      state.moeBayId = bayId === 52 ? 52 : 2;
      selectMode('cutaway_moe');
    } else {
      state.gqaBayId = bayId === 43 ? 43 : 6;
      selectMode('cutaway_gqa');
    }
  };

  const zoomToBay = (bayId: number) => {
    const bayBounds = boundsForBay(bayId);
    const bay = NEMOTRON_SPEC.bays[bayId - 1];
    const az = bay?.kind === '*' ? 24 : 26;
    const el = bay?.kind === '*' || bay?.kind === 'E' ? 24 : 18;
    const targetPose = fitPerspectiveToBounds(
      bayBounds,
      az,
      el,
      currentMetrics.innerWidth,
      currentMetrics.innerHeight,
      DEFAULT_FOV_DEG,
      0.78,
    );
    flyToPose(targetPose);
  };

  const fitActiveView = () => {
    manualCameraOverride = false;
    lastAutoFollowedStepKey = '';
    if (state.mode === 'tower') {
      state.section = 'overview';
      flyToPose(cameraPoseForSection('overview', currentMetrics));
      syncUi();
    } else if (currentCutawayScene) {
      if (state.mode === 'cutaway_embedding') state.savedEmbedPose = null;
      else if (state.mode === 'cutaway_output') state.savedOutputPose = null;
      else {
        const m = triMeta(state.mode);
        savedViewPoses[m.mode][state[m.viewKey]] = null;
      }
      flyToPose(
        cameraPoseForCutaway(
          state.mode,
          currentCutawayScene.fitBounds,
          currentMetrics,
          activeViewAngleForMode(state.mode),
          measureInsets(),
        ),
      );
      syncUi();
    }
  };

  const resetAll = () => {
    savedSection = 'overview';
    savedBay = null;
    state.savedMacroCamera = cameraPoseForSection(savedSection, currentMetrics);
    state.executionMode = 'full_sequence';
    state.arDecodeHorizon = 16;
    state.arDecodePlaying = false;
    lastArPlayTickMs = null;
    decodeSessions = createDualDecodeSessionStore(hybridModel, 'bf16');
    state.tokens = DEFAULT_TOKENS;
    state.precision = 'bf16';
    state.selectedBay = state.hoveredBay = state.selectedPart = state.hoveredPart = null;
    state.mambaActiveHead = 0;
    state.mambaStateToken = state.moeFocusToken = state.moeActiveExpert = null;
    selectQueryHead(0);
    state.gqaActiveGroup1Head = 16;
    clearCutawayCells(true);
    clearTriSteppers(true);
    state.embeddingFocusToken = state.outputFocusToken = DEFAULT_TOKENS - 1;
    clearBookends();
    clearSpineWave(false);
    state.savedEmbedPose = state.savedOutputPose = null;
    state.tourExploring = false;
    state.stepperAutoFollow = true;
    manualCameraOverride = false;
    lastAutoFollowedStepKey = lastStepperCellKey = '';
    lastStepperTickMs = lastMambaTemporalTickMs = lastMoeCycleTickMs = null;
    clearSavedViewPoses();

    if (state.mode === 'tower') {
      state.section = 'overview';
      flyToPose(cameraPoseForSection('overview', currentMetrics));
      markDirtyAndSchedule(true);
    } else {
      geometryDirty = true;
      rebuildSceneIfNeeded();
      syncUi();
      if (currentCutawayScene) {
        flyToPose(
          cameraPoseForCutaway(
            state.mode,
            currentCutawayScene.fitBounds,
            currentMetrics,
            activeViewAngleForMode(state.mode),
            measureInsets(),
          ),
        );
      }
      scheduleDraw();
    }
  };

  const stepBay = (delta: -1 | 1) => {
    if (state.mode !== 'tower') return;
    markTourExploring();
    if (state.selectedBay === null) {
      state.selectedBay = delta > 0 ? 1 : 52;
    } else {
      state.selectedBay = Math.max(1, Math.min(52, state.selectedBay + delta));
    }
    state.hoveredBay = null;
    markDirtyAndSchedule(true);
  };

  const memoryDrawer = new MemoryScalingDrawer(NEMOTRON_SPEC, memoryChartHost, {
    onClose: () => {
      state.memoryChartOpen = false;
      syncUi();
    },
    onPrecisionChange: (mode: PrecisionMode) => {
      if (mode === state.precision) return;
      state.precision = mode;
      markDirtyAndSchedule(true);
    },
    onProbeTokensChange: (tokens: number) => {
      state.memoryProbeTokens = tokens;
      memoryDrawer.sync(state.memoryChartOpen, state.precision, tokens);
    },
  });

  const applyActiveDecodeAction = (
    action: DecodeSessionAction,
    triggerFastWave = false,
    fromAutoPlay = false,
  ) => {
    if (!fromAutoPlay) {
      markTourExploring();
      state.arDecodePlaying = false;
      lastArPlayTickMs = null;
    }
    staged = null;
    clearBookends();
    state.selectedPart = state.hoveredPart = null;
    const result = applyDecodeActionToActiveSession(
      decodeSessions,
      state.tourActive,
      state.tourBeat,
      hybridModel,
      state.precision,
      action,
    );
    decodeSessions = result.store;
    const activeStep = getActiveDecodeStep(result.session);
    state.tokens = activeStep.totalTokens;
    state.arDecodeHorizon = (result.session.maxTokens === 32 || result.session.maxTokens === 40
      ? result.session.maxTokens
      : 16);
    state.embeddingFocusToken = Math.max(0, activeStep.tokens - 1);
    state.outputFocusToken = Math.max(0, activeStep.tokens - 1);
    state.mambaStateToken = state.moeFocusToken = state.moeActiveExpert = null;
    state.mambaTemporalPlaying = state.moeTokenCycling = false;
    clearCutawayCells(true);
    if (action.type === 'reset') {
      clearSpineWave(true);
    }
    if (triggerFastWave && state.mode === 'tower') {
      startSpineWave('fast');
    } else if (!fromAutoPlay) {
      markDirtyAndSchedule(true);
    }
    syncUrlFromState(!fromAutoPlay);
  };

  const stepArDecodeOneTick = (fromAutoPlay = true) => {
    const session = activeDecodeSession();
    const branch = getActiveDecodeBranch(session);
    const active = getActiveDecodeStep(session);
    if (session.activeStepIndex < branch.steps.length - 1) {
      applyActiveDecodeAction({ type: 'nav_step', stepIndex: session.activeStepIndex + 1 }, false, fromAutoPlay);
    } else if (active.totalTokens < session.maxTokens) {
      applyActiveDecodeAction({ type: 'step_greedy' }, false, fromAutoPlay);
    }
    const afterSession = activeDecodeSession();
    const afterBranch = getActiveDecodeBranch(afterSession);
    const afterStep = getActiveDecodeStep(afterSession);
    if (
      afterStep.totalTokens >= afterSession.maxTokens &&
      afterSession.activeStepIndex >= afterBranch.steps.length - 1
    ) {
      state.arDecodePlaying = false;
      lastArPlayTickMs = null;
    }
  };

  const clearInspection = () => {
    const hadStepper =
      state.gqaStepperActive ||
      state.mambaStepperActive ||
      state.moeStepperActive ||
      activeBookend()?.step != null;
    clearCutawayCells(true);
    clearTriSteppers(false);
    clearBookends();
    lastStepperTickMs = lastMambaTemporalTickMs = lastMoeCycleTickMs = null;
    lastStepperCellKey = lastAutoFollowedStepKey = '';
    manualCameraOverride = false;
    markDirtyAndSchedule(true);
    syncUrlFromState(false);
    if (state.mode !== 'tower' && (hadStepper || state.stepperAutoFollow)) {
      fitActiveView();
    }
  };

  const selectCutawayViewAngle = (mode: TriCutawayMode, view: GqaViewAngle) => {
    markTourExploring();
    const m = triMeta(mode);
    if (state[m.viewKey] === view && state.mode === mode) return;
    if (state.mode === mode && !state[m.activeKey] && !flyAnim && manualCameraOverride) {
      savedViewPoses[mode][state[m.viewKey]] = cloneCameraPose(state.camera);
    }
    state[m.viewKey] = view;
    lastAutoFollowedStepKey = '';
    if (state.mode === mode) {
      geometryDirty = true;
      rebuildSceneIfNeeded();
      syncUi();
      if (currentCutawayScene) {
        if (state[m.activeKey] && state.stepperAutoFollow && !manualCameraOverride) {
          focusCameraOnActiveOpStep(true);
        } else {
          const savedPose = savedViewPoses[mode][view];
          flyToPose(
            savedPose !== null
              ? cloneCameraPose(savedPose)
              : cameraPoseForCutaway(mode, currentCutawayScene.fitBounds, currentMetrics, view, measureInsets()),
          );
        }
      }
    } else {
      syncUi();
    }
    scheduleDraw();
  };

  const applyTriStepAction = (kind: 'prev' | 'next' | 'select' | 'scrub', value = 0) => {
    markTourExploring();
    lastStepperTickMs = null;
    lastStepperCellKey = '';
    if (kind !== 'scrub') manualCameraOverride = false;
    if (kind === 'prev' && moveBookend(-1)) return;
    if (kind === 'next' && moveBookend(1)) return;
    if (kind === 'select' && activeBookend()) {
      applyBookendStepFocus(value);
      return;
    }
    if (kind === 'scrub') {
      const clamped = Math.max(0, Math.min(1, value));
      const stage = activeBookend();
      if (stage) {
        applyBookendStepFocus(Math.floor(clamped * stage.count), clamped);
        return;
      }
      const m = triMeta(state.mode);
      m.clearCells();
      state[m.activeKey] = true;
      state[m.playKey] = false;
      state[m.subKey] = clamped;
      markDirtyAndSchedule(true);
      return;
    }
    const m = triMeta(state.mode);
    m.clearCells();
    state[m.playKey] = false;
    state[m.stepKey] =
      kind === 'select'
        ? Math.max(0, Math.min(m.len - 1, value))
        : kind === 'prev'
          ? state[m.activeKey]
            ? (state[m.stepKey] - 1 + m.len) % m.len
            : m.len - 1
          : state[m.activeKey]
            ? (state[m.stepKey] + 1) % m.len
            : 0;
    state[m.activeKey] = true;
    state[m.subKey] = 0;
    markDirtyAndSchedule(true);
    syncUrlFromState(true);
    focusCameraOnActiveOpStep(true);
  };

  const controls = new MacroControls(
    NEMOTRON_SPEC,
    {
      ...controlEls,
      spineWaveHud:
        controlEls.spineWaveHud ??
        (document.getElementById('spine-wave-hud') as HTMLDivElement | null),
    },
    {
    onSelectMode: (mode) => selectMode(mode),
    onSelectSection: selectSection,
    onSelectMambaBay: (bayId) => {
      markTourExploring();
      if (state.mambaBayId === bayId && state.mode === 'cutaway_mamba') return;
      state.mambaBayId = bayId;
      state.selectedPart = null;
      state.hoveredPart = null;
      state.mambaSelectedCell = null;
      state.mambaHoveredCell = null;
      markDirtyAndSchedule(true);
    },
    onSelectMambaView: (view: GqaViewAngle) => selectCutawayViewAngle('cutaway_mamba', view),
    onSelectMambaStateToken: (tokenIdx: number | null) => {
      markTourExploring();
      state.mambaTemporalPlaying = false;
      lastMambaTemporalTickMs = null;
      state.mambaHoveredCell = null;
      state.hoveredPart = null;
      const cutT = activeCutawayTokens();
      state.mambaStateToken =
        tokenIdx === null ? null : Math.max(0, Math.min(cutT - 1, tokenIdx));
      if (state.mambaSelectedCell !== null) {
        state.mambaSelectedCell = remapMambaCellToken(
          state.mambaSelectedCell,
          activeMambaStateToken(),
          cutT,
        );
      }
      markDirtyAndSchedule(true);
    },
    onStepMambaStateToken: (delta: -1 | 1) => {
      markTourExploring();
      state.mambaTemporalPlaying = false;
      lastMambaTemporalTickMs = null;
      state.mambaHoveredCell = null;
      state.hoveredPart = null;
      const cutT = activeCutawayTokens();
      const cur = activeMambaStateToken();
      const next = (cur + delta + cutT) % cutT;
      state.mambaStateToken = next;
      if (state.mambaSelectedCell !== null) {
        state.mambaSelectedCell = remapMambaCellToken(state.mambaSelectedCell, next, cutT);
      }
      markDirtyAndSchedule(true);
    },
    onToggleMambaTemporalPlay: () => {
      markTourExploring();
      state.mambaHoveredCell = null;
      state.hoveredPart = null;
      const cutT = activeCutawayTokens();
      if (state.reducedMotion) {
        const next = (activeMambaStateToken() + 1) % cutT;
        state.mambaStateToken = next;
        state.mambaTemporalPlaying = false;
        lastMambaTemporalTickMs = null;
        if (state.mambaSelectedCell !== null) {
          state.mambaSelectedCell = remapMambaCellToken(state.mambaSelectedCell, next, cutT);
        }
        markDirtyAndSchedule(true);
        return;
      }
      if (state.mambaTemporalPlaying) {
        state.mambaTemporalPlaying = false;
        lastMambaTemporalTickMs = null;
        syncUi();
        return;
      }
      state.mambaStepperPlaying = false;
      lastStepperTickMs = null;
      const cur = activeMambaStateToken();
      // When starting playback from latest token (or unpinned), begin cleanly from t = 0 so
      // users watch Conv1D zero-padding fill in and H_{t-1} -> H_t build up in place.
      const startTok = state.mambaStateToken === null || cur >= cutT - 1 ? 0 : cur;
      state.mambaStateToken = startTok;
      if (state.mambaSelectedCell !== null) {
        state.mambaSelectedCell = remapMambaCellToken(state.mambaSelectedCell, startTok, cutT);
      }
      state.mambaTemporalPlaying = true;
      lastMambaTemporalTickMs = null;
      markDirtyAndSchedule(true);
    },
    onSelectMoeBay: (bayId) => {
      markTourExploring();
      if (state.moeBayId === bayId && state.mode === 'cutaway_moe') return;
      state.moeBayId = bayId;
      state.selectedPart = null;
      state.hoveredPart = null;
      state.moeSelectedCell = null;
      state.moeHoveredCell = null;
      markDirtyAndSchedule(true);
    },
    onSelectMoeView: (view: GqaViewAngle) => selectCutawayViewAngle('cutaway_moe', view),
    onSelectMoeFocusToken: (tokenIdx: number) => {
      markTourExploring();
      state.moeTokenCycling = false;
      lastMoeCycleTickMs = null;
      const clamped = Math.max(0, Math.min(activeCutawayTokens() - 1, tokenIdx));
      state.moeFocusToken = clamped;
      state.moeActiveExpert = null; // follow rank-0 active expert for newly selected token
      state.moeSelectedCell = null;
      state.moeHoveredCell = null;
      state.selectedPart = null;
      state.hoveredPart = null;
      markDirtyAndSchedule(true);
    },
    onStepMoeFocusToken: (delta: -1 | 1) => {
      markTourExploring();
      state.moeTokenCycling = false;
      lastMoeCycleTickMs = null;
      const sim = currentCutawayScene?.moeSim ?? activeMoeSim();
      const stepped = stepMoeFocusToken(state.moeFocusToken, delta, sim, state.moeSelectedCell);
      state.moeFocusToken = stepped.nextToken;
      state.moeActiveExpert = null;
      state.moeSelectedCell = stepped.nextSelectedCell;
      state.moeHoveredCell = null;
      state.hoveredPart = null;
      if (state.moeSelectedCell === null && state.selectedPart?.startsWith('moe-expert-')) {
        state.selectedPart = null;
      }
      markDirtyAndSchedule(true);
    },
    onToggleMoeTokenCycle: () => {
      markTourExploring();
      state.moeHoveredCell = null;
      state.hoveredPart = null;
      if (state.reducedMotion) {
        const sim = currentCutawayScene?.moeSim ?? activeMoeSim();
        const stepped = stepMoeFocusToken(state.moeFocusToken, 1, sim, state.moeSelectedCell);
        state.moeStepperPlaying = false;
        lastStepperTickMs = null;
        state.moeFocusToken = stepped.nextToken;
        state.moeActiveExpert = null;
        state.moeSelectedCell = stepped.nextSelectedCell;
        if (state.moeSelectedCell === null && state.selectedPart?.startsWith('moe-expert-')) {
          state.selectedPart = null;
        }
        state.moeTokenCycling = false;
        lastMoeCycleTickMs = null;
        markDirtyAndSchedule(true);
        return;
      }
      if (state.moeTokenCycling) {
        state.moeTokenCycling = false;
        lastMoeCycleTickMs = null;
        syncUi();
        return;
      }
      state.moeStepperPlaying = false;
      lastStepperTickMs = null;
      const cur = activeMoeFocusToken();
      const startTok = state.moeFocusToken === null || cur >= activeCutawayTokens() - 1 ? 0 : cur;
      state.moeFocusToken = startTok;
      state.moeActiveExpert = null;
      if (state.moeSelectedCell !== null) {
        const sim = currentCutawayScene?.moeSim ?? activeMoeSim();
        state.moeSelectedCell = remapMoeCellToken(state.moeSelectedCell, startTok, sim);
      } else if (state.selectedPart?.startsWith('moe-expert-')) {
        state.selectedPart = null;
      }
      state.moeTokenCycling = true;
      lastMoeCycleTickMs = null;
      markDirtyAndSchedule(true);
    },
    onSelectMoeExpert: (expertId: number) => {
      markTourExploring();
      state.moeTokenCycling = false;
      lastMoeCycleTickMs = null;
      const clamped = Math.max(0, Math.min(127, expertId));
      const tok = activeMoeFocusToken();
      state.moeActiveExpert = clamped;
      state.selectedPart = `moe-expert-${clamped}`;
      state.hoveredPart = null;
      state.moeStepperPlaying = false;
      state.moeStepperActive = false;
      state.moeSelectedCell = {
        tensor: 'router_bank',
        row: Math.floor(clamped / 16),
        col: clamped % 16,
        tokenIndex: tok,
        expertId: clamped,
      };
      state.moeHoveredCell = null;
      markDirtyAndSchedule(true);
    },
    onSelectGqaBay: (bayId) => {
      markTourExploring();
      if (state.gqaBayId === bayId && state.mode === 'cutaway_gqa') return;
      state.gqaBayId = bayId;
      state.selectedPart = null;
      state.hoveredPart = null;
      state.gqaSelectedCell = null;
      state.gqaHoveredCell = null;
      markDirtyAndSchedule(true);
    },
    onSelectGqaView: (view: GqaViewAngle) => selectCutawayViewAngle('cutaway_gqa', view),
    onSelectPart: (partId: string | null) => {
      markTourExploring();
      state.selectedPart = partId;
      state.hoveredPart = null;
      applyHeadSelectionToGroupHeads(partId);
      if (partId === null) {
        state.gqaSelectedCell = null;
        state.mambaSelectedCell = null;
        state.moeSelectedCell = null;
        state.embeddingActiveCell = null;
        state.outputActiveCell = null;
      } else if (parseQueryHeadPartId(partId) !== null && state.gqaSelectedCell) {
        // Clear stale cell from a different head so the newly selected head's live Scores/Softmax stay in sync
        state.gqaSelectedCell = null;
      } else if (parseMambaHeadPartId(partId) !== null && state.mambaSelectedCell) {
        state.mambaSelectedCell = null;
      } else if (parseMoeExpertPartId(partId) !== null && state.moeSelectedCell) {
        state.moeSelectedCell = null;
      }
      markDirtyAndSchedule(true);
    },
    onInspectInternals: inspectInternals,
    onTokensChange: (nextTokens) => {
      const clamped = Math.max(MIN_TOKENS, Math.min(MAX_TOKENS, nextTokens));
      if (clamped === state.tokens) return;
      markTourExploring();
      state.tokens = clamped;
      if (state.embeddingFocusToken >= clamped) {
        state.embeddingFocusToken = clamped - 1;
      }
      if (state.outputFocusToken >= clamped) {
        state.outputFocusToken = clamped - 1;
      }
      if (state.embeddingActiveCell && (state.embeddingActiveCell.tokenIndex ?? 0) >= clamped) {
        state.embeddingActiveCell = null;
      }
      if (state.outputActiveCell && (state.outputActiveCell.tokenIndex ?? 0) >= clamped) {
        state.outputActiveCell = null;
      }
      if (state.mambaStateToken !== null && state.mambaStateToken >= clamped) {
        state.mambaStateToken = clamped - 1;
      }
      if (state.mambaSelectedCell && (state.mambaSelectedCell.tokenIndex ?? 0) >= clamped) {
        state.mambaSelectedCell = null;
      }
      if (state.moeFocusToken !== null && state.moeFocusToken >= clamped) {
        state.moeFocusToken = clamped - 1;
        state.moeActiveExpert = null;
      }
      if (state.moeSelectedCell && (state.moeSelectedCell.tokenIndex ?? 0) >= clamped) {
        state.moeSelectedCell = null;
      }
      markDirtyAndSchedule(true);
    },
    onPrecisionChange: (mode: PrecisionMode) => {
      if (mode === state.precision) return;
      markTourExploring();
      state.precision = mode;
      markDirtyAndSchedule(true);
    },
    onFitAll: fitActiveView,
    onZoomSelectedBay: () => {
      if (state.mode === 'tower' && state.selectedBay !== null) {
        zoomToBay(state.selectedBay);
      }
    },
    onReset: resetAll,
    onStepBay: stepBay,
    onClearSelection: () => {
      state.selectedBay = null;
      state.hoveredBay = null;
      state.selectedPart = null;
      state.hoveredPart = null;
      state.gqaSelectedCell = null;
      state.gqaHoveredCell = null;
      state.mambaSelectedCell = null;
      state.mambaHoveredCell = null;
      state.moeSelectedCell = null;
      state.moeHoveredCell = null;
      state.embeddingActiveCell = null;
      state.outputActiveCell = null;
      embeddingHoveredCell = null;
      outputHoveredCell = null;
      markDirtyAndSchedule(true);
    },
    onTourToggle: () => {
      if (state.tourActive) {
        exitTourToFreeExplore();
      } else {
        applyTourBeat(state.tourBeat);
      }
    },
    onTourPrev: () => {
      const prev = prevBeatIndex(state.tourBeat);
      if (prev !== null) applyTourBeat(prev);
    },
    onTourNext: () => {
      const next = nextBeatIndex(state.tourBeat);
      if (next !== null) applyTourBeat(next);
    },
    onTourBeatPrev: () => {
      const prev = prevBeatIndex(state.tourBeat);
      if (prev !== null) applyTourBeat(prev);
    },
    onTourBeatNext: () => {
      const next = nextBeatIndex(state.tourBeat);
      if (next !== null) applyTourBeat(next);
    },
    onTourJumpBeat: (beatIndex: number) => applyTourBeat(beatIndex),
    onTourResumeBeat: () => applyTourBeat(state.tourBeat),
    onTourRefitBeat: () => {
      if (!state.tourActive) {
        fitActiveView();
        return;
      }
      const beat = getWalkthroughBeat(state.tourBeat);
      if (state.mode !== beat.mode) {
        applyTourBeat(state.tourBeat);
        return;
      }
      flyCameraForBeat(state.tourBeat);
      syncUi();
      scheduleDraw();
    },
    onTourToggleBeatPlay: () => toggleCutawayStepperPlay(true),
    onTourRestart: () => {
      decodeSessions = resetTourOnlyDecodeSession(decodeSessions);
      applyTourBeat(0);
    },
    onTourExit: exitTourToFreeExplore,
    onSelectEmbeddingToken: (tokenIdx: number) => {
      markTourExploring();
      const payload = activeEmbeddingPayload();
      const clamped = Math.max(0, Math.min(payload.tokenIds.length - 1, tokenIdx));
      clearBookends();
      state.embeddingFocusToken = clamped;
      embeddingHoveredCell = null;
      state.embeddingActiveCell = {
        tensor: 'x_embed',
        row: 0,
        col: clamped,
        tokenIndex: clamped,
        vocabId: payload.tokenIds[clamped],
      };
      markDirtyAndSchedule(true);
    },
    onSelectOutputToken: (tokenIdx: number) => {
      markTourExploring();
      const payload = activeOutputPayload();
      const clamped = Math.max(0, Math.min(payload.tokenLabels.length - 1, tokenIdx));
      staged = null;
      clearBookends();
      state.outputFocusToken = clamped;
      outputHoveredCell = null;
      const topCand = payload.lmHead.topKByToken[clamped]?.[0]?.tokenId ?? 0;
      state.outputActiveCell = {
        tensor: 'probs',
        row: topCand,
        col: 0,
        tokenIndex: clamped,
        vocabId: topCand,
      };
      markDirtyAndSchedule(true);
    },
    onNavigateAdjacentBay: (neighbor: CrossBayNeighbor) => {
      if (neighbor.kind === 'embedding' || neighbor.kind === 'output') selectMode(neighbor.mode);
      else inspectInternals(neighbor.kind, neighbor.bayId);
    },
    onReplaySpineWave: () => {
      if (state.mode !== 'tower') {
        selectMode('tower', cameraPoseForSection('overview', currentMetrics), true);
      }
      startSpineWave('fast');
    },
    onReplaySpineWaveMode: (mode: SpineWaveMode) => {
      if (state.mode !== 'tower') {
        selectMode('tower', cameraPoseForSection('overview', currentMetrics), true);
      }
      startSpineWave(mode);
    },
    onToggleSpineWavePause: () => {
      if (state.mode !== 'tower' || spineWaveClock.mode !== 'instructional' || spineWaveClock.progress === null || state.reducedMotion) return;
      const toggled = toggleSpineWavePlaybackPause(spineWaveClock, state.reducedMotion);
      applySpineWaveStateToScene(toggled);
      spineWaveLastTickMs = toggled.paused ? null : performance.now();
      controls.syncSpineWaveHud(state, fullExecution(), activeDecodeSessionOrNull());
      scheduleDraw();
    },
    onDismissSpineWaveHud: () => {
      if (spineWaveClock.progress === null && state.spineWaveProgress === null) return;
      clearSpineWave(true);
      markDirtyAndSchedule(true);
    },
    onToggleMemoryChart: openMemoryChartFromFallback,
    onToggleShortcuts: () => toggleDialog('shortcutsOpen'),
    onCloseShortcuts: () => {
      if (!state.shortcutsOpen) return;
      state.shortcutsOpen = false;
      syncUi();
    },
    onGqaStepPrev: () => applyTriStepAction('prev'),
    onGqaStepNext: () => applyTriStepAction('next'),
    onGqaStepTogglePlay: () => toggleCutawayStepperPlay(false),
    onGqaStepSelect: (step: number) => applyTriStepAction('select', step),
    onGqaStepScrub: (progress01: number) => applyTriStepAction('scrub', progress01),
    onGqaClearCell: clearInspection,
    onToggleAutoFollow: () => {
      const stepper = getActiveCutawayStepper();
      if (stepper?.active && state.stepperAutoFollow && manualCameraOverride) {
        manualCameraOverride = false;
        lastAutoFollowedStepKey = '';
        syncUi();
        focusCameraOnActiveOpStep(true);
        scheduleDraw();
        return;
      }
      state.stepperAutoFollow = !state.stepperAutoFollow;
      manualCameraOverride = false;
      lastAutoFollowedStepKey = '';
      syncUi();
      if (state.stepperAutoFollow && stepper?.active) {
        focusCameraOnActiveOpStep(true);
        scheduleDraw();
      }
    },
    onSelectExecutionMode: (mode: ExecutionMode) => {
      if (mode === state.executionMode) return;
      markTourExploring();
      clearBookends();
      state.arDecodePlaying = false;
      lastArPlayTickMs = null;
      state.executionMode = mode;
      state.selectedPart = state.hoveredPart = null;
      state.mambaStateToken = state.moeFocusToken = state.moeActiveExpert = null;
      state.mambaTemporalPlaying = state.moeTokenCycling = false;
      clearCutawayCells(true);
      lastMambaTemporalTickMs = lastMoeCycleTickMs = null;
      if (mode === 'ar_decode') {
        const session = activeDecodeSession();
        const activeStep = getActiveDecodeStep(session);
        state.tokens = activeStep.totalTokens;
        state.arDecodeHorizon = (session.maxTokens === 32 || session.maxTokens === 40 ? session.maxTokens : 16);
        state.embeddingFocusToken = Math.max(0, activeStep.tokens - 1);
        state.outputFocusToken = Math.max(0, activeStep.tokens - 1);
      } else {
        state.tokens = Math.max(MIN_TOKENS, Math.min(MAX_TOKENS, state.tokens));
        state.embeddingFocusToken = Math.max(0, state.tokens - 1);
        state.outputFocusToken = Math.max(0, state.tokens - 1);
      }
      markDirtyAndSchedule(true);
    },
    onStageCandidate: (id, source) => {
      if (source !== activeDecodeSessionOrNull()) return;
      state.outputFocusToken = getActiveDecodeStep(source).tokens - 1;
      staged = { id, source };
      state.outputActiveCell = outputHoveredCell = state.selectedPart = null;
      markDirtyAndSchedule(true);
    },
    onDecodeStepToken: (tokenId, source) => {
      if (source === activeDecodeSessionOrNull() &&
          tokenId === (candidate(source) ?? getActiveDecodeStep(source).greedyNextToken.tokenId)) {
        applyActiveDecodeAction({ type: 'step_token', tokenId }, true);
      }
    },
    onDecodeStepGreedy: () => applyActiveDecodeAction({ type: 'step_greedy' }, true),
    onDecodeNavStep: (stepIndex: number) =>
      applyActiveDecodeAction({ type: 'nav_step', stepIndex }, false),
    onDecodeSwitchBranch: (branchId: string) =>
      applyActiveDecodeAction({ type: 'switch_branch', branchId }, false),
    onDecodeReset: () => applyActiveDecodeAction({ type: 'reset' }, false),
    onToggleArDecodePlay: () => {
      if (state.executionMode !== 'ar_decode') return;
      markTourExploring();
      const session = activeDecodeSession();
      const branch = getActiveDecodeBranch(session);
      const active = getActiveDecodeStep(session);
      const atTip = active.totalTokens >= session.maxTokens && session.activeStepIndex >= branch.steps.length - 1;
      if (state.reducedMotion) {
        state.arDecodePlaying = false;
        lastArPlayTickMs = null;
        if (atTip) applyActiveDecodeAction({ type: 'nav_step', stepIndex: 0 }, false, false);
        else stepArDecodeOneTick(false);
        return;
      }
      if (state.arDecodePlaying) {
        state.arDecodePlaying = false;
        lastArPlayTickMs = null;
        syncUi();
        return;
      }
      state.bookendStepperPlaying = false;
      lastBookendTickMs = null;
      if (atTip) applyActiveDecodeAction({ type: 'nav_step', stepIndex: 0 }, false, true);
      state.arDecodePlaying = true;
      lastArPlayTickMs = null;
      markDirtyAndSchedule(true);
    },
    onSelectArDecodeHorizon: (horizon: ArDecodeHorizon) => {
      state.arDecodeHorizon = horizon;
      applyActiveDecodeAction({ type: 'set_horizon', maxTokens: horizon }, false);
    },
  });

  const drawFrame = (nowMs: number) => {
    pendingRafId = null;

    const measured = measureHostMetrics(host);
    if (!measured) return;
    currentMetrics = measured;

    const canAnimate = device !== null && !device.isLost;
    let continueAnimating = false;
    let stepperChangedUi = false;
    let stepperStageAdvanced = false;
    let stepperProgressToSync: number | null = null;
    let spineWaveHudDirty = false;

    if (canAnimate) {
      if (flyAnim) {
        const elapsed = nowMs - flyAnim.startMs;
        const t = Math.max(0, Math.min(1, elapsed / flyAnim.durationMs));
        state.camera = interpolateCameraPose(flyAnim.from, flyAnim.to, t);
        if (t >= 1) {
          flyAnim = null;
        } else {
          continueAnimating = true;
        }
      }

      // Continuous Bookend Stepper playback (Embedding 4-stage & Output 6-stage, ~1100 ms/stage — BUG-3)
      const activeBk = activeBookend();
      if (activeBk && state.bookendStepperPlaying && !state.reducedMotion) {
        const dtMs = lastBookendTickMs === null ? 0 : Math.max(0, Math.min(100, nowMs - lastBookendTickMs));
        lastBookendTickMs = nowMs;
        const nextBk = advanceBookendPlayback(activeBk.step ?? 0, activeBk.progress, activeBk.count, dtMs);
        activeBk.progress = nextBk.progress;
        if (nextBk.stageChanged || activeBk.step === null) {
          activeBk.step = nextBk.step;
          setBookendStageCell(nextBk.step);
          geometryDirty = true;
          stepperChangedUi = true;
          stepperStageAdvanced = true;
        } else {
          stepperProgressToSync = activeBk.progress;
        }
        continueAnimating = true;
      } else {
        lastBookendTickMs = null;
      }

      // Non-blocking AR Decode playback (~450 ms/step, auto-pauses at horizon)
      if (state.executionMode === 'ar_decode' && state.arDecodePlaying && !state.reducedMotion) {
        if (lastArPlayTickMs === null) {
          lastArPlayTickMs = nowMs;
        } else if (nowMs - lastArPlayTickMs >= AR_PLAY_TICK_MS) {
          lastArPlayTickMs = nowMs;
          stepArDecodeOneTick(true);
          geometryDirty = true;
          stepperChangedUi = true;
        }
        if (state.arDecodePlaying) continueAnimating = true;
      } else {
        lastArPlayTickMs = null;
      }

      // Live Math Stepper playback loop (GQA, Mamba-2 & MoE cutaways, paced ~400 ms/term, respects reducedMotion)
      const triMode =
        state.mode === 'cutaway_gqa' || state.mode === 'cutaway_mamba' || state.mode === 'cutaway_moe'
          ? triMeta(state.mode)
          : null;
      if (triMode && state[triMode.activeKey] && state[triMode.playKey] && !state.reducedMotion) {
        const dtSec =
          lastStepperTickMs === null ? 0 : Math.max(0, Math.min(0.1, (nowMs - lastStepperTickMs) / 1000));
        lastStepperTickMs = nowMs;
        const stepIdx = state[triMode.stepKey];
        let durationSec: number;
        let termP: number;
        let termBucket: number;
        let key: string;
        if (triMode.mode === 'cutaway_gqa') {
          const sim = activeGqaSim();
          durationSec = gqaStepPlayDurationSec(sim, stepIdx);
          const nextP = state.gqaStepperSubProgress + dtSec / durationSec;
          if (nextP >= 1) {
            state.gqaStepperSubProgress = nextP % 1;
            state.gqaStepperStep = (stepIdx + 1) % triMode.len;
            stepperStageAdvanced = true;
          } else {
            state.gqaStepperSubProgress = nextP;
          }
          termP = resolveGqaAccumTermProgress(sim, state.gqaStepperStep, state.gqaStepperSubProgress, true, false, state.gqaHoveredCell !== null || state.gqaSelectedCell !== null);
          termBucket = gqaAccumTermBucket(sim, state.gqaStepperStep, termP);
          const cell = resolveActiveGqaCell();
          key = cell ? `gqa:${state.gqaStepperStep}:${cell.tensor}:${cell.row}:${cell.col}:${cell.headIndex ?? -1}:t${termBucket}` : '';
        } else if (triMode.mode === 'cutaway_mamba') {
          const sim = activeMambaSim();
          durationSec = mambaStepPlayDurationSec(sim, stepIdx, state.mambaStateToken);
          const nextP = state.mambaStepperSubProgress + dtSec / durationSec;
          if (nextP >= 1) {
            state.mambaStepperSubProgress = nextP % 1;
            state.mambaStepperStep = (stepIdx + 1) % triMode.len;
            stepperStageAdvanced = true;
          } else {
            state.mambaStepperSubProgress = nextP;
          }
          termP = resolveMambaAccumTermProgress(sim, state.mambaStepperStep, state.mambaStepperSubProgress, true, false, state.mambaHoveredCell !== null || state.mambaSelectedCell !== null, state.mambaStateToken);
          termBucket = mambaAccumTermBucket(sim, state.mambaStepperStep, termP);
          const cell = resolveActiveMambaCell();
          key = cell ? `mamba:${state.mambaStepperStep}:${cell.tensor}:${cell.row}:${cell.col}:${cell.headIndex ?? -1}:t${termBucket}` : '';
        } else {
          const sim = activeMoeSim();
          durationSec = moeStepPlayDurationSec(sim, stepIdx);
          const nextP = state.moeStepperSubProgress + dtSec / durationSec;
          if (nextP >= 1) {
            state.moeStepperSubProgress = nextP % 1;
            state.moeStepperStep = (stepIdx + 1) % triMode.len;
            stepperStageAdvanced = true;
          } else {
            state.moeStepperSubProgress = nextP;
          }
          termP = resolveMoeAccumTermProgress(sim, state.moeStepperStep, state.moeStepperSubProgress, true, false, state.moeHoveredCell !== null || state.moeSelectedCell !== null);
          termBucket = moeAccumTermBucket(sim, state.moeStepperStep, termP);
          const cell = resolveActiveMoeCell();
          key = cell ? `moe:${state.moeStepperStep}:${cell.tensor}:${cell.row}:${cell.col}:${cell.expertId ?? -1}:t${termBucket}` : '';
        }
        state[triMode.termKey] = termP;
        if (key !== lastStepperCellKey || stepperStageAdvanced) {
          lastStepperCellKey = key;
          geometryDirty = true;
          stepperChangedUi = true;
        } else {
          stepperProgressToSync = state[triMode.subKey];
        }
        continueAnimating = true;
      } else {
        lastStepperTickMs = null;
      }

      // Mamba-2 temporal recurrence playback loop (~950 ms per token t = 0 -> T-1, respects reducedMotion)
      if (
        state.mode === 'cutaway_mamba' &&
        state.mambaTemporalPlaying &&
        !state.reducedMotion
      ) {
        if (lastMambaTemporalTickMs === null) {
          lastMambaTemporalTickMs = nowMs;
        } else if (nowMs - lastMambaTemporalTickMs >= 950) {
          lastMambaTemporalTickMs = nowMs;
          const tick = advanceMambaTemporalPlaybackTick(
            state.mambaStateToken,
            activeCutawayTokens(),
            state.mambaSelectedCell,
            state.mambaHoveredCell,
          );
          state.mambaStateToken = tick.nextToken;
          state.mambaSelectedCell = tick.nextSelectedCell;
          state.mambaHoveredCell = tick.nextHoveredCell;
          geometryDirty = true;
          stepperChangedUi = true;
        }
        continueAnimating = true;
      } else {
        lastMambaTemporalTickMs = null;
      }

      // MoE per-token routing cycle loop (~1100 ms per token t = 0 -> T-1, respects reducedMotion)
      if (
        state.mode === 'cutaway_moe' &&
        state.moeTokenCycling &&
        !state.reducedMotion
      ) {
        if (lastMoeCycleTickMs === null) {
          lastMoeCycleTickMs = nowMs;
        } else if (nowMs - lastMoeCycleTickMs >= 1100) {
          lastMoeCycleTickMs = nowMs;
          const sim = currentCutawayScene?.moeSim ?? activeMoeSim();
          const tick = advanceMoeTokenCycleTick(
            state.moeFocusToken,
            sim,
            state.moeSelectedCell,
            state.moeHoveredCell,
          );
          state.moeFocusToken = tick.nextToken;
          state.moeActiveExpert = null;
          state.moeSelectedCell = tick.nextSelectedCell;
          state.moeHoveredCell = tick.nextHoveredCell;
          geometryDirty = true;
          stepperChangedUi = true;
        }
        continueAnimating = true;
      } else {
        lastMoeCycleTickMs = null;
      }

      // RC3 52-Layer Spine Propagation Wave (Fast 0.9s vs Slow Instructional 5.5s, Pause/Resume & static reducedMotion summary)
      if (spineWaveClock.progress !== null) {
        if (state.mode !== 'tower') {
          clearSpineWave(true);
          geometryDirty = true;
          stepperChangedUi = true;
        } else if (state.reducedMotion) {
          spineWaveLastTickMs = null;
          if (state.spineWaveProgress !== 1.0) {
            const settled = startSpineWavePlayback(state.spineWaveMode, true);
            applySpineWaveStateToScene(settled);
            lastSpineWaveGeoKey = computeSpineWaveGeometryKey(settled.progress, settled.mode);
            geometryDirty = true;
            spineWaveHudDirty = true;
          }
        } else if (spineWaveClock.paused) {
          spineWaveLastTickMs = null;
        } else {
          const dtMs =
            spineWaveLastTickMs === null
              ? 0
              : Math.max(0, Math.min(100, nowMs - spineWaveLastTickMs));
          spineWaveLastTickMs = nowMs;
          const stepped = advanceSpineWavePlayback(spineWaveClock, dtMs, false);
          applySpineWaveStateToScene(stepped.next);
          const nextWaveGeoKey = computeSpineWaveGeometryKey(
            stepped.next.progress,
            stepped.next.mode,
          );
          if (nextWaveGeoKey !== lastSpineWaveGeoKey) {
            lastSpineWaveGeoKey = nextWaveGeoKey;
            geometryDirty = true;
          }
          if (stepped.finished) {
            spineWaveLastTickMs = null;
            lastSpineWaveGeoKey = 'idle';
            geometryDirty = true;
            stepperChangedUi = true;
          } else if (stepped.animating) {
            spineWaveHudDirty = true;
            continueAnimating = true;
          }
        }
      } else {
        spineWaveLastTickMs = null;
      }
    } else {
      lastStepperTickMs = lastBookendTickMs = lastArPlayTickMs = lastMambaTemporalTickMs = lastMoeCycleTickMs = spineWaveLastTickMs = null;
    }

    rebuildSceneIfNeeded();
    if (stepperChangedUi) {
      syncUi();
    } else {
      if (stepperProgressToSync !== null) {
        controls.syncStepperProgressOnly(stepperProgressToSync);
      }
      if (spineWaveHudDirty) {
        controls.syncSpineWaveHud(state, fullExecution(), activeDecodeSessionOrNull());
      }
    }
    if (stepperStageAdvanced && state.stepperAutoFollow && !manualCameraOverride && canAnimate) {
      focusCameraOnActiveOpStep(false);
    }

    const activeBounds =
      state.mode === 'tower'
        ? currentTowerScene!.fitBounds
        : currentCutawayScene!.fitBounds;

    currentSnapshot = buildCameraSnapshot(state.camera, activeBounds, currentMetrics);

    if (
      canAnimate &&
      solidsPass &&
      sheetsPass &&
      linesPass &&
      ribbonsPass &&
      flatFlowPass
    ) {
      const fb = device!.ensureSize(currentMetrics);
      device!.beginFrame(fb);
      const useSheetPipeline =
        state.mode !== 'tower' &&
        currentCutawayScene !== null &&
        Boolean(currentCutawayScene.sheetCount && currentCutawayScene.sheetCount > 0);

      if (useSheetPipeline) {
        sheetsPass.draw(currentSnapshot.viewProj);
        linesPass.draw(
          currentSnapshot.viewProj,
          fb.vpWidth,
          fb.vpHeight,
          currentMetrics.dpr,
          currentSnapshot.eye,
        );
        const hasActivePulseRibbon = shouldAnimateCutawayPulse(state);
        const pulseTime = hasActivePulseRibbon ? nowMs * 0.001 : -1;
        flatFlowPass.draw(currentSnapshot.viewProj, pulseTime);
        if (hasActivePulseRibbon) {
          continueAnimating = true;
        }
      } else {
        solidsPass.draw(currentSnapshot.viewProj);
        linesPass.draw(
          currentSnapshot.viewProj,
          fb.vpWidth,
          fb.vpHeight,
          currentMetrics.dpr,
          currentSnapshot.eye,
        );
        ribbonsPass.draw(currentSnapshot.viewProj);
      }
      device!.endFrame(fb);
    }

    // Synchronous black-pill DOM/SVG overlay projection (skipped when camera, metrics, chrome, and scene are unchanged — PR-11)
    const cam = state.camera;
    const overlayKey =
      `${state.mode}|v${sceneBuildVersion}|${currentMetrics.hostWidth.toFixed(1)}x${currentMetrics.hostHeight.toFixed(1)}@${currentMetrics.dpr.toFixed(2)}|` +
      `${cam.target[0].toFixed(4)},${cam.target[1].toFixed(4)},${cam.target[2].toFixed(4)},${cam.distance.toFixed(4)},${cam.azimuthDeg.toFixed(3)},${cam.elevationDeg.toFixed(3)},${cam.fovDeg.toFixed(2)}|` +
      `${state.section}|${state.selectedBay ?? ''}|${state.hoveredBay ?? ''}|${state.selectedPart ?? ''}|${state.hoveredPart ?? ''}|t${state.tokens}|${lastChromeKey}`;

    if (overlayKey !== lastOverlayRenderKey) {
      lastOverlayRenderKey = overlayKey;
      if (state.mode === 'tower' && currentTowerScene) {
        overlay.update({
          spec: NEMOTRON_SPEC,
          scene: currentTowerScene,
          topInsetPx: measureInsets().topInsetPx,
          snapshot: currentSnapshot,
          section: state.section,
          tokens: state.tokens,
          selectedBay: state.selectedBay,
          hoveredBay: state.hoveredBay,
        });
      } else if (state.mode !== 'tower' && currentCutawayScene) {
        const { topInsetPx, bottomInsetPx } = measureInsets();
        overlay.updateCutaway({
          scene: currentCutawayScene,
          snapshot: currentSnapshot,
          tokens: state.tokens,
          selectedPart: state.selectedPart,
          hoveredPart: state.hoveredPart,
          topInsetPx,
          bottomInsetPx,
          activeOpPartIds: currentCutawayScene.activeOpPartIds ?? null,
          cellPopover: currentCutawayScene.cellPopover ?? null,
          activeCellGrids: currentCutawayScene.activeCellGrids ?? null,
        });
      }
    }

    if (continueAnimating && canAnimate) {
      scheduleDraw();
    }
  };

  const scheduleDraw = () => {
    if (pendingRafId !== null) return;
    pendingRafId = window.requestAnimationFrame(drawFrame);
  };

  const drawNow = () => {
    if (pendingRafId !== null) {
      window.cancelAnimationFrame(pendingRafId);
      pendingRafId = null;
    }
    drawFrame(performance.now());
  };

  // --- ResizeObserver & DPR watcher ---
  let lastHostW = currentMetrics.hostWidth;
  let lastHostH = currentMetrics.hostHeight;
  let lastDpr = currentMetrics.dpr;

  const handleResizeOrDpr = () => {
    const next = measureHostMetrics(host);
    if (!next) return;
    if (
      Math.abs(next.hostWidth - lastHostW) < 0.5 &&
      Math.abs(next.hostHeight - lastHostH) < 0.5 &&
      Math.abs(next.dpr - lastDpr) < 1e-3
    ) {
      return;
    }
    invalidateOverlay();
    currentMetrics = next;
    lastHostW = next.hostWidth;
    lastHostH = next.hostHeight;
    lastDpr = next.dpr;
    if (state.mode === 'tower' && state.section === 'overview' && !flyAnim && state.selectedBay === null) {
      state.camera = cameraPoseForSection('overview', next);
    } else if (state.mode !== 'tower' && currentCutawayScene && !manualCameraOverride) {
      flyAnim = null;
      clearSavedViewPoses();
      state.savedEmbedPose = state.savedOutputPose = null;
      const stepper = getActiveCutawayStepper();
      const insets = measureInsets();
      if (stepper?.active && state.stepperAutoFollow) {
        const opBounds = resolveOpFocusBounds(currentCutawayScene, stepper.step);
        state.camera = cameraPoseForOpStep(
          state.mode,
          opBounds ?? currentCutawayScene.fitBounds,
          next,
          activeViewAngleForMode(state.mode),
          insets,
        );
      } else {
        state.camera = cameraPoseForCutaway(
          state.mode,
          currentCutawayScene.fitBounds,
          next,
          activeViewAngleForMode(state.mode),
          insets,
        );
      }
    }
    drawNow();
  };

  const resizeObserver = new ResizeObserver(() => handleResizeOrDpr());
  resizeObserver.observe(host);

  // Dynamically re-measure cutaway insets whenever Math Dock (wrapped formulas) or floating toolbar resizes
  const chromeResizeObserver = new ResizeObserver(() => {
    const insets = measureInsets();
    const key = `${insets.topInsetPx}:${insets.bottomInsetPx}:${insets.stacked}`;
    if (key === lastChromeKey) return;
    lastChromeKey = key;
    invalidateOverlay();
    scheduleDraw();
  });
  chromeResizeObserver.observe(controlEls.gqaMathDock);
  chromeResizeObserver.observe(controlEls.floatingToolbar);

  watchDevicePixelRatio(handleResizeOrDpr);

  // Live prefers-reduced-motion subscription (PR-18)
  const handleReducedMotionChange = (matches: boolean) => {
    if (state.reducedMotion === matches) return;
    state.reducedMotion = matches;
    if (matches) {
      if (flyAnim) {
        state.camera = cloneCameraPose(flyAnim.to);
        flyAnim = null;
      }
      state.gqaStepperPlaying = state.mambaStepperPlaying = state.moeStepperPlaying = false;
      state.mambaTemporalPlaying = state.moeTokenCycling = false;
      state.bookendStepperPlaying = state.arDecodePlaying = false;
      state.gqaAccumTermProgress = state.mambaAccumTermProgress = state.moeAccumTermProgress = 1;
      lastStepperTickMs = lastBookendTickMs = lastArPlayTickMs = lastMambaTemporalTickMs = lastMoeCycleTickMs = null;
      if (spineWaveClock.progress !== null) {
        spineWaveLastTickMs = null;
        const settled = startSpineWavePlayback(state.spineWaveMode, true);
        applySpineWaveStateToScene(settled);
        lastSpineWaveGeoKey = computeSpineWaveGeometryKey(settled.progress, settled.mode);
      }
    }
    geometryDirty = true;
    rebuildSceneIfNeeded();
    syncUi();
    scheduleDraw();
  };
  if (reducedMotionMq) {
    const onMotionChange = (ev: MediaQueryListEvent) => handleReducedMotionChange(ev.matches);
    if (typeof reducedMotionMq.addEventListener === 'function') {
      reducedMotionMq.addEventListener('change', onMotionChange);
    } else if (typeof reducedMotionMq.addListener === 'function') {
      reducedMotionMq.addListener(onMotionChange);
    }
  }

  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      overlay.clearMetricCache();
      lastOverlayRenderKey = '';
      scheduleDraw();
    });
  }

  // --- WebGL Context Lost / Restored (PR-10) ---
  canvas.addEventListener('webglcontextlost', (ev) => {
    ev.preventDefault();
    // Keep the wave's play/pause intent. The first restored frame starts with dt=0.
    stopPlayback();
    if (pendingRafId !== null) {
      window.cancelAnimationFrame(pendingRafId);
      pendingRafId = null;
    }
    resident = null;
    lastOverlayRenderKey = '';
    if (device) device.markLost(true);
    syncUi();
    showFallbackCard(
      fallbackEl,
      'WebGL2 Context Lost',
      'Waiting for the browser to restore the graphics context. The guided walkthrough, sidebar controls, and interactive 1 → 1M memory chart remain active.',
      openMemoryChartFromFallback,
      true,
    );
  });

  canvas.addEventListener('webglcontextrestored', () => {
    if (!device) return;
    try {
      buildPasses(device.gl);
      resident = null;
      lastOverlayRenderKey = '';
      device.markLost(false);
      hideFallbackMessage(fallbackEl);
      geometryDirty = true;
      rebuildSceneIfNeeded();
      syncUi();
      drawNow();
    } catch {
      device.markLost(true);
      resident = null;
      showFallbackCard(
        fallbackEl,
        'WebGL2 Context Recovery Failed',
        'The 3D graphics context could not be restored. Sidebar controls, guided tour text, and the 1 → 1M memory chart remain active.',
        openMemoryChartFromFallback,
        true,
      );
    }
  });

  // --- Free 3D Perspective Orbit, Pan, Zoom & Ray Picking ---
  canvas.addEventListener('contextmenu', (ev) => ev.preventDefault());

  let primaryPointerId: number | null = null;
  let dragMode: 'orbit' | 'pan' = 'orbit';
  let downX = 0;
  let downY = 0;
  let lastX = 0;
  let lastY = 0;
  let isDragging = false;
  let pendingSelectionCancelled = false;

  const pickAtClient = (clientX: number, clientY: number): PickHit | null => {
    const rect = host.getBoundingClientRect();
    const liveMetrics = makeViewportMetrics(
      rect.left,
      rect.top,
      rect.width,
      rect.height,
      window.devicePixelRatio || 1,
    );
    if (state.mode === 'tower') {
      if (!currentTowerScene) return null;
      const snap = buildCameraSnapshot(state.camera, currentTowerScene.fitBounds, liveMetrics);
      const ray = clientPointToRay(clientX, clientY, snap);
      return pickMacroBay(ray, currentTowerScene.solidPickBoxes, currentTowerScene.fasciaPickBoxes);
    }
    if (!currentCutawayScene) return null;
    const snap = buildCameraSnapshot(state.camera, currentCutawayScene.fitBounds, liveMetrics);
    const ray = clientPointToRay(clientX, clientY, snap);
    return pickMacroBay(ray, currentCutawayScene.solidPickBoxes, []);
  };

  const onPointerDown = (ev: PointerEvent) => {
    cancelPendingHover();
    primaryPointerId = ev.pointerId;
    dragMode = ev.button === 2 || ev.button === 1 || ev.shiftKey ? 'pan' : 'orbit';
    downX = lastX = ev.clientX;
    downY = lastY = ev.clientY;
    isDragging = false;
    pendingSelectionCancelled = ev.button !== 0;
  };

  const processHoverAt = (clientX: number, clientY: number) => {
    const hit = pickAtClient(clientX, clientY);
    canvas.style.cursor = hit !== null ? 'pointer' : '';
    if (state.mode === 'tower') {
      const hitBay = hit ? hit.bayId : null;
      if (hitBay !== state.hoveredBay) {
        state.hoveredBay = hitBay;
        markDirtyAndSchedule(true);
      }
    } else if (state.mode === 'cutaway_embedding') {
      const payload = activeEmbeddingPayload();
      const hitPart = hit?.partId ?? null;
      const hitCell = hit ? pickHitToEmbeddingCell(hit, payload.tokenIds) : null;
      if (hitPart !== state.hoveredPart || !sameCell(hitCell, embeddingHoveredCell)) {
        state.hoveredPart = hitPart;
        embeddingHoveredCell = hitCell;
        markDirtyAndSchedule(true);
      }
    } else if (state.mode === 'cutaway_output') {
      const payload = activeOutputPayload();
      const focusTok = clampedOutputFocusToken(payload.tokenLabels.length);
      const hitPart = hit?.partId ?? null;
      const hitCell = hit ? pickHitToOutputCell(hit, focusTok) : null;
      if (hitPart !== state.hoveredPart || !sameCell(hitCell, outputHoveredCell)) {
        state.hoveredPart = hitPart;
        outputHoveredCell = hitCell;
        markDirtyAndSchedule(true);
      }
    } else if (state.mode === 'cutaway_gqa') {
      const hitPart =
        hit?.headIndex !== undefined ? `q-head-${hit.headIndex}` : hit?.partId ?? null;
      const hitCell = hit
        ? pickHitToGqaCell(hit, state.gqaActiveGroup0Head, state.gqaActiveGroup1Head)
        : null;
      if (hitPart !== state.hoveredPart || !sameCell(hitCell, state.gqaHoveredCell)) {
        state.hoveredPart = hitPart;
        state.gqaHoveredCell = hitCell;
        markDirtyAndSchedule(true);
      }
    } else if (state.mode === 'cutaway_mamba') {
      const hitPart =
        hit?.partId === 'ssm-state'
          ? 'ssm-state'
          : hit?.headIndex !== undefined && hit.tensorKey === 'x'
            ? `mamba-head-${hit.headIndex}`
            : hit?.partId ?? null;
      const cutT = activeCutawayTokens();
      const rawHitCell = hit
        ? pickHitToMambaCell(hit, state.mambaActiveHead, cutT)
        : null;
      const resolvedHover = resolveMambaHoverDuringPlayback(
        rawHitCell,
        state.mambaTemporalPlaying,
        activeMambaStateToken(),
        cutT,
      );
      const hitCell = resolvedHover.hoveredCell;
      const pausePlayback = resolvedHover.shouldPauseTemporalPlayback;
      if (
        pausePlayback ||
        hitPart !== state.hoveredPart ||
        !sameCell(hitCell, state.mambaHoveredCell)
      ) {
        if (pausePlayback) {
          state.mambaTemporalPlaying = false;
          lastMambaTemporalTickMs = null;
        }
        state.hoveredPart = hitPart;
        state.mambaHoveredCell = hitCell;
        markDirtyAndSchedule(true);
      }
    } else if (state.mode === 'cutaway_moe') {
      const sim = currentCutawayScene?.moeSim ?? activeMoeSim();
      const tok = activeMoeFocusToken();
      const exp = activeMoeFocusExpert(sim, tok);
      const pickTok =
        hit?.tokenIndex !== undefined
          ? Math.max(0, Math.min(sim.tokens - 1, hit.tokenIndex))
          : tok;
      const topkSlice = sim.topk_indices.subarray(pickTok * sim.topK, (pickTok + 1) * sim.topK);
      const rawHitCell = hit ? pickHitToMoeCell(hit, tok, exp, topkSlice) : null;
      const resolvedHover = resolveMoeHoverDuringCycling(
        rawHitCell,
        state.moeTokenCycling,
        tok,
        sim,
      );
      const hitCell = resolvedHover.hoveredCell;
      const pauseCycling = resolvedHover.shouldPauseTokenCycling;
      const hitPart =
        (hit?.tensorKey === 'router_bank' || hit?.partId === 'routed-branch') &&
        hit.headIndex !== undefined
          ? `moe-expert-${hit.headIndex}`
          : hit?.partId ?? null;
      if (
        pauseCycling ||
        hitPart !== state.hoveredPart ||
        !sameCell(hitCell, state.moeHoveredCell)
      ) {
        if (pauseCycling) {
          state.moeTokenCycling = false;
          lastMoeCycleTickMs = null;
        }
        state.hoveredPart = hitPart;
        state.moeHoveredCell = hitCell;
        markDirtyAndSchedule(true);
      }
    } else {
      const hitPart = hit?.partId ?? null;
      if (hitPart !== state.hoveredPart) {
        state.hoveredPart = hitPart;
        markDirtyAndSchedule(true);
      }
    }
  };

  const onPointerMove = (ev: PointerEvent) => {
    if (primaryPointerId === ev.pointerId) {
      cancelPendingHover();
      const totalDist = Math.hypot(ev.clientX - downX, ev.clientY - downY);
      if (!isDragging && totalDist >= DRAG_THRESHOLD_PX) {
        isDragging = true;
        canvas.style.cursor = 'grabbing';
        markManualCameraControl();
      }
      if (isDragging && currentSnapshot) {
        const dx = ev.clientX - lastX;
        const dy = ev.clientY - lastY;
        lastX = ev.clientX;
        lastY = ev.clientY;
        if (dragMode === 'pan' || ev.shiftKey) {
          state.camera = panCameraByCssDelta(state.camera, currentSnapshot, dx, dy);
        } else {
          state.camera = orbitCameraByCssDelta(state.camera, dx, dy);
        }
        scheduleDraw();
      }
      return;
    }

    if (primaryPointerId === null && ev.pointerType !== 'touch') {
      latestHoverClientX = ev.clientX;
      latestHoverClientY = ev.clientY;
      if (pendingHoverRafId === null) {
        pendingHoverRafId = window.requestAnimationFrame(() => {
          pendingHoverRafId = null;
          if (primaryPointerId !== null || isDragging) return;
          processHoverAt(latestHoverClientX, latestHoverClientY);
        });
      }
    }
  };

  const onPointerUp = (ev: PointerEvent) => {
    if (primaryPointerId !== ev.pointerId) return;
    if (!isDragging && !pendingSelectionCancelled) {
      const hit = pickAtClient(ev.clientX, ev.clientY);
      if (state.mode === 'tower') {
        const hitBay = hit ? hit.bayId : null;
        if (hitBay !== null) markTourExploring();
        state.selectedBay = hitBay;
        state.hoveredBay = hitBay;
      } else if (state.mode === 'cutaway_embedding') {
        const payload = activeEmbeddingPayload();
        const hitPart = hit?.partId ?? null;
        clearBookends();
        const hitCell = hit ? pickHitToEmbeddingCell(hit, payload.tokenIds) : null;
        if (hitPart !== null || hitCell !== null) markTourExploring();
        if (hitCell?.tokenIndex !== undefined) {
          state.embeddingFocusToken = Math.max(0, Math.min(payload.tokenIds.length - 1, hitCell.tokenIndex));
        }
        state.selectedPart = hitPart;
        state.hoveredPart = hitPart;
        state.embeddingActiveCell = hitCell;
        embeddingHoveredCell = hitCell;
      } else if (state.mode === 'cutaway_output') {
        const payload = activeOutputPayload();
        const focusTok = clampedOutputFocusToken(payload.tokenLabels.length);
        const candId = parseOutputCandidatePartId(hit?.partId);
        const source = activeDecodeSessionOrNull();
        if (source && candId !== null && focusTok === payload.tokenLabels.length - 1 && state.tokens < source.maxTokens) {
          staged = { source, id: candId };
        }
        const hitPart = hit?.partId ?? null;
        clearBookends();
        const hitCell = hit ? pickHitToOutputCell(hit, focusTok) : null;
        if (hitPart !== null || hitCell !== null) markTourExploring();
        if (hitCell?.tokenIndex !== undefined) {
          if (focusTok !== hitCell.tokenIndex) staged = null;
          state.outputFocusToken = Math.max(0, Math.min(payload.tokenLabels.length - 1, hitCell.tokenIndex));
        }
        state.selectedPart = hitPart;
        state.hoveredPart = hitPart;
        state.outputActiveCell = hitCell;
        outputHoveredCell = hitCell;
      } else if (state.mode === 'cutaway_gqa') {
        const hitPart =
          hit?.headIndex !== undefined ? `q-head-${hit.headIndex}` : hit?.partId ?? null;
        if (hitPart !== null) markTourExploring();
        applyHeadSelectionToGroupHeads(hitPart);
        const hitCell = hit
          ? pickHitToGqaCell(hit, state.gqaActiveGroup0Head, state.gqaActiveGroup1Head)
          : null;
        // Part 0 #1: Synchronize displayed KV group head to clicked cell's owning head (e.g. V_out/Concat Q19)
        const cellHead = inferGqaCellHead(hitCell);
        if (cellHead !== null) {
          selectQueryHead(cellHead);
        }
        state.selectedPart = hitPart;
        state.hoveredPart = hitPart;
        state.gqaSelectedCell = hitCell;
        state.gqaHoveredCell = hitCell;
        if (hitCell !== null) {
          state.gqaStepperPlaying = false;
          state.gqaStepperActive = false;
          lastStepperTickMs = null;
        }
      } else if (state.mode === 'cutaway_mamba') {
        const hitPart =
          hit?.partId === 'ssm-state' && hit.headIndex !== undefined
            ? `mamba-head-${hit.headIndex}`
            : hit?.headIndex !== undefined && hit.tensorKey === 'x'
              ? `mamba-head-${hit.headIndex}`
              : hit?.partId ?? null;
        if (hitPart !== null) markTourExploring();
        applyHeadSelectionToGroupHeads(hitPart);
        const hitCell = hit
          ? pickHitToMambaCell(hit, state.mambaActiveHead, activeCutawayTokens())
          : null;
        const cellHead = inferMambaCellHead(hitCell);
        if (cellHead !== null) {
          state.mambaActiveHead = cellHead;
        } else if (hit?.headIndex !== undefined) {
          state.mambaActiveHead = hit.headIndex;
        }
        state.selectedPart = hitPart;
        state.hoveredPart = hitPart;
        state.mambaSelectedCell = hitCell;
        state.mambaHoveredCell = hitCell;
        if (hitCell !== null) {
          state.mambaStepperPlaying = false;
          state.mambaStepperActive = false;
          state.mambaTemporalPlaying = false;
          lastStepperTickMs = null;
          lastMambaTemporalTickMs = null;
        }
      } else if (state.mode === 'cutaway_moe') {
        const sim = currentCutawayScene?.moeSim ?? activeMoeSim();
        const tok = activeMoeFocusToken();
        const exp = activeMoeFocusExpert(sim, tok);
        const pickTok =
          hit?.tokenIndex !== undefined
            ? Math.max(0, Math.min(sim.tokens - 1, hit.tokenIndex))
            : tok;
        const topkSlice = sim.topk_indices.subarray(pickTok * sim.topK, (pickTok + 1) * sim.topK);
        const hitCell = hit ? pickHitToMoeCell(hit, tok, exp, topkSlice) : null;
        const hitPart =
          (hit?.tensorKey === 'router_bank' || hit?.partId === 'routed-branch') &&
          hit.headIndex !== undefined
            ? `moe-expert-${hit.headIndex}`
            : hit?.partId ?? null;
        if (hitPart !== null) markTourExploring();
        const cellExp = inferMoeCellExpert(hitCell, sim, exp);
        if (cellExp !== null) {
          state.moeActiveExpert = cellExp;
        } else if (hit?.headIndex !== undefined) {
          state.moeActiveExpert = hit.headIndex;
        }
        if (hitCell?.tokenIndex !== undefined) {
          state.moeFocusToken = Math.max(0, Math.min(sim.tokens - 1, hitCell.tokenIndex));
        }
        state.selectedPart = hitPart;
        state.hoveredPart = hitPart;
        state.moeSelectedCell = hitCell;
        state.moeHoveredCell = hitCell;
        if (hitCell !== null || hitPart !== null) {
          state.moeTokenCycling = false;
          lastMoeCycleTickMs = null;
        }
        if (hitCell !== null) {
          state.moeStepperPlaying = false;
          state.moeStepperActive = false;
          lastStepperTickMs = null;
        }
      } else {
        const hitPart = hit?.partId ?? null;
        if (hitPart !== null) markTourExploring();
        state.selectedPart = hitPart;
        state.hoveredPart = hitPart;
      }
      markDirtyAndSchedule(true);
    }

    primaryPointerId = null;
    isDragging = false;
    canvas.style.cursor = '';
  };

  canvas.addEventListener('dblclick', (ev) => {
    if (state.mode !== 'tower') return;
    const hit = pickAtClient(ev.clientX, ev.clientY);
    if (hit) {
      markTourExploring();
      state.selectedBay = hit.bayId;
      state.hoveredBay = hit.bayId;
      zoomToBay(hit.bayId);
      markDirtyAndSchedule(true);
    }
  });

  const clearHover = () => {
    cancelPendingHover();
    canvas.style.cursor = '';
    if (
      state.hoveredBay !== null ||
      state.hoveredPart !== null ||
      state.gqaHoveredCell !== null ||
      state.mambaHoveredCell !== null ||
      state.moeHoveredCell !== null ||
      embeddingHoveredCell !== null ||
      outputHoveredCell !== null
    ) {
      state.hoveredBay = state.hoveredPart = null;
      clearCutawayCells(false);
      markDirtyAndSchedule(true);
    }
  };
  canvas.addEventListener('pointerleave', clearHover);
  bindCanvasGestures(canvas, {
    onPointerDown, onPointerMove, onPointerUp,
    cancelDrag() {
      if (primaryPointerId === null) return;
      primaryPointerId = null;
      pendingSelectionCancelled = true;
      isDragging = false;
      clearHover();
    },
    zoom(scale) {
      markManualCameraControl();
      state.camera = zoomPerspectiveDistance(state.camera, scale);
      scheduleDraw();
    },
  });
  window.addEventListener('pagehide', cancelPendingHover);

  canvas.addEventListener(
    'wheel',
    (ev) => {
      ev.preventDefault();
      markManualCameraControl();
      let deltaPx = ev.deltaY;
      if (ev.deltaMode === WheelEvent.DOM_DELTA_LINE) deltaPx *= 16;
      else if (ev.deltaMode === WheelEvent.DOM_DELTA_PAGE) deltaPx *= currentMetrics.innerHeight;
      const scale = Math.exp(0.0012 * deltaPx);
      state.camera = zoomPerspectiveDistance(state.camera, scale);
      scheduleDraw();
    },
    { passive: false },
  );

  // Keyboard shortcuts (ignored when focus is inside an input/textarea/select,
  // and deferred on Space/Enter for focused interactive controls — RB-3)
  window.addEventListener('keydown', (ev) => {
    const target = ev.target as HTMLElement | null;
    const key = ev.key;
    if (key === 'Escape' && (state.shortcutsOpen || state.memoryChartOpen)) {
      ev.preventDefault();
      toggleDialog(state.shortcutsOpen ? 'shortcutsOpen' : 'memoryChartOpen');
      return;
    }
    if (
      target &&
      (target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'SELECT' ||
        target.isContentEditable)
    ) {
      return;
    }
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (shouldDeferGlobalShortcut(key, target)) return;

    if (key === '?' || key.toLowerCase() === 'm') {
      ev.preventDefault();
      toggleDialog(key === '?' ? 'shortcutsOpen' : 'memoryChartOpen');
      return;
    }
    if (state.shortcutsOpen || state.memoryChartOpen) return;

    if (key === ' ') {
      if (state.tourActive) {
        ev.preventDefault();
        const targetBeat = ev.shiftKey
          ? prevBeatIndex(state.tourBeat)
          : nextBeatIndex(state.tourBeat);
        if (targetBeat !== null) applyTourBeat(targetBeat);
        return;
      }
      if (
        state.mode === 'cutaway_gqa' ||
        state.mode === 'cutaway_mamba' ||
        state.mode === 'cutaway_moe' ||
        state.mode === 'cutaway_embedding' ||
        state.mode === 'cutaway_output'
      ) {
        ev.preventDefault();
        toggleCutawayStepperPlay(false);
        return;
      }
    }

    if (key === 'Escape') {
      if (controls.closeFormulaNotePopover()) {
        ev.preventDefault();
      } else if (
        state.gqaSelectedCell !== null ||
        state.gqaStepperActive ||
        state.mambaSelectedCell !== null ||
        state.mambaStepperActive ||
        state.mambaTemporalPlaying ||
        state.moeSelectedCell !== null ||
        state.moeStepperActive ||
        state.moeTokenCycling ||
        state.embeddingActiveCell !== null ||
        state.outputActiveCell !== null ||
        activeBookend()?.step != null
      ) {
        ev.preventDefault();
        clearInspection();
      } else if (state.mode === 'tower' && state.spineWaveProgress !== null) {
        ev.preventDefault();
        clearSpineWave(true);
        markDirtyAndSchedule(true);
      } else if (state.selectedPart !== null || state.hoveredPart !== null) {
        ev.preventDefault();
        state.selectedPart = null;
        state.hoveredPart = null;
        markDirtyAndSchedule(true);
      } else if (state.mode !== 'tower') {
        ev.preventDefault();
        selectMode('tower');
      } else if (state.selectedBay !== null || state.hoveredBay !== null) {
        ev.preventDefault();
        state.selectedBay = null;
        state.hoveredBay = null;
        markDirtyAndSchedule(true);
      }
      return;
    }

    const modeKeyMap: readonly ViewMode[] = [
      'tower', 'cutaway_mamba', 'cutaway_moe', 'cutaway_gqa', 'cutaway_embedding', 'cutaway_output',
    ];
    const modeIdx = key.length === 1 ? key.charCodeAt(0) - 49 : -1;
    if (modeIdx >= 0 && modeIdx < modeKeyMap.length) {
      ev.preventDefault();
      selectMode(modeKeyMap[modeIdx]);
      return;
    }
    if (key === 'p' || key === 'P') {
      ev.preventDefault();
      markTourExploring();
      state.precision = state.precision === 'bf16' ? 'fp8_selective' : 'bf16';
      markDirtyAndSchedule(true);
      return;
    }
    if (key === 'r' || key === 'R') {
      ev.preventDefault();
      resetAll();
      return;
    }

    if (key === 'ArrowRight') {
      if (state.tourActive) {
        ev.preventDefault();
        const next = nextBeatIndex(state.tourBeat);
        if (next !== null) applyTourBeat(next);
      } else if (state.mode === 'tower') {
        ev.preventDefault();
        stepBay(1);
      }
      return;
    }

    if (key === 'ArrowLeft') {
      if (state.tourActive) {
        ev.preventDefault();
        const prev = prevBeatIndex(state.tourBeat);
        if (prev !== null) applyTourBeat(prev);
      } else if (state.mode === 'tower') {
        ev.preventDefault();
        stepBay(-1);
      }
      return;
    }

    if (state.mode === 'tower' && !state.tourActive) {
      if (key === 'ArrowDown') {
        ev.preventDefault();
        stepBay(1);
      } else if (key === 'ArrowUp') {
        ev.preventDefault();
        stepBay(-1);
      } else if (key === 'Enter' && state.selectedBay !== null) {
        ev.preventDefault();
        zoomToBay(state.selectedBay);
      }
    }
  });

  void TOWER_FIT_BOUNDS;

  if (bootQuery.view !== null) {
    if (bootQuery.view === 'tower') {
      if (bootQuery.step !== null) {
        applyTourBeat(Math.min(WALKTHROUGH_BEAT_COUNT - 1, bootQuery.step));
      } else {
        rebuildSceneIfNeeded();
        syncUi();
        syncUrlFromState(true);
        drawNow();
      }
    } else {
      state.tourActive = false;
      state.mode = bootQuery.view;
      state.section =
        bootQuery.view === 'cutaway_embedding'
          ? 'embedding'
          : bootQuery.view === 'cutaway_mamba'
            ? 'mamba'
            : bootQuery.view === 'cutaway_moe'
              ? 'moe'
              : bootQuery.view === 'cutaway_gqa'
                ? 'gqa'
                : 'output';
      if (bootQuery.step !== null) {
        if (activeBookend()) {
          applyBookendStepFocus(bootQuery.step, undefined, true);
        } else if (bootQuery.view === 'cutaway_mamba') {
          state.mambaStepperActive = true;
          state.mambaStepperStep = Math.min(MAMBA_STEPPER_STEPS.length - 1, bootQuery.step);
        } else if (bootQuery.view === 'cutaway_moe') {
          state.moeStepperActive = true;
          state.moeStepperStep = Math.min(MOE_STEPPER_STEPS.length - 1, bootQuery.step);
        } else if (bootQuery.view === 'cutaway_gqa') {
          state.gqaStepperActive = true;
          state.gqaStepperStep = Math.min(GQA_STEPPER_STEPS.length - 1, bootQuery.step);
        }
      }
      rebuildSceneIfNeeded();
      syncUi();
      const bootCutaway = currentCutawayScene as CutawaySceneGeometry | null;
      if (bootCutaway) {
        const stepper = getActiveCutawayStepper();
        const opBounds = stepper?.active ? resolveOpFocusBounds(bootCutaway, stepper.step) : null;
        state.camera = opBounds
          ? cameraPoseForOpStep(bootQuery.view, opBounds, currentMetrics, activeViewAngleForMode(bootQuery.view), measureInsets())
          : cameraPoseForCutaway(bootQuery.view, bootCutaway.fitBounds, currentMetrics, activeViewAngleForMode(bootQuery.view), measureInsets());
      }
      syncUrlFromState(true);
      drawNow();
    }
  } else {
    rebuildSceneIfNeeded();
    syncUi();
    drawNow();
  }
}

if (typeof document !== 'undefined' && document.getElementById('stage-host')) {
  boot();
}
