import { boundedIndex, positiveInt } from '../math/cacheContracts';
import { readoutCells } from './mambaPlayback';
import type { GqaSimResult } from '../math/gqaSim';
import type { HybridModelParameters } from '../math/hybridFlow';
import {
  createDecodeSession,
  getActiveDecodeBranch,
  getActiveDecodeStep,
  navigateDecodeSession,
  resizeDecodeSessionHorizon,
  stepDecodeSession,
  stepDecodeSessionGreedy,
  switchDecodeSessionBranch,
  type HybridDecodeSession,
} from '../math/incrementalDecode';
import {
  readMambaConvTapValue,
  runMambaSim,
  type MambaSimResult,
} from '../math/mambaSim';
import { runMoeSim, type MoeSimResult } from '../math/moeSim';
import { MOE_STEP3_SUM_SPLIT, MOE_STEP5_RESIDUAL_SPLIT } from './moePlayback';
export { resolveMoeStepperCellForAccum } from './moePlayback';
import { readViewQueryParams } from '../shared/playback';
import {
  getWalkthroughBeat,
  TOUR_PREFILL_TOKEN_IDS,
  TOUR_PREFILL_TOKENS,
} from '../story/walkthrough';
import type { PrecisionMode } from './spec';
import type { ArDecodeHorizon, SpineWaveMode, ViewMode } from './state';

// ============================================================================
// RC1 · SUB-CELL FOCUSED ACCUMULATION & PLAYBACK PACING
// ============================================================================

/** Progress values at or above this threshold settle cleanly to completed (`1.0`). */
export const ACCUM_SETTLE_THRESHOLD = 0.999;

/** Target pacing (~400 ms per operand term) during cutaway Math Stepper Play. */
const PLAY_MS_PER_ACCUM_TERM = 400;

/** Default stage sweep duration (ms) for non-accumulating cutaway Math Stepper stages. */
const PLAY_BASE_STEP_DURATION_MS = 2200;

/**
 * Extract the sub-cell fractional progress `∈ [0, 0.998]` within a uniform cell sweep
 * of `cellCount` cells for `subProgress ∈ [0, ACCUM_SETTLE_THRESHOLD)`.
 * Returns `1` (settled) once `subProgress >= ACCUM_SETTLE_THRESHOLD`.
 */
export function computeSubCellFraction(subProgress: number, cellCount: number): number {
  if (!Number.isFinite(subProgress) || subProgress >= ACCUM_SETTLE_THRESHOLD) {
    return 1;
  }
  const safeCells = positiveInt(cellCount, 'cellCount');
  const p = Math.max(0, Math.min(0.9999, subProgress));
  const scaled = p * safeCells;
  const frac = scaled - Math.floor(scaled);
  return Math.max(0, Math.min(0.998, frac));
}

/**
 * Resolve GQA sub-cell `termProgress ∈ [0, 1]`.
 * Forces `1` (unrestricted inspection) whenever `!stepperActive`, `reducedMotion`,
 * `hasDirectCellOverride` (hover/pinned cell), non-accumulating steps, or settled `subProgress >= 0.999`.
 */
export function resolveGqaAccumTermProgress(
  sim: GqaSimResult,
  stepperStep: number,
  subProgress: number,
  stepperActive: boolean,
  reducedMotion: boolean,
  hasDirectCellOverride: boolean,
): number {
  if (!stepperActive || reducedMotion || hasDirectCellOverride) return 1;
  if (!Number.isFinite(subProgress) || subProgress >= ACCUM_SETTLE_THRESHOLD) return 1;

  const step = boundedIndex(stepperStep, 6);
  if (step === 2) {
    // 3. QK^T/sqrt(d): sweeps K = sim.keyTokens cells along latest query row
    return computeSubCellFraction(subProgress, sim.keyTokens);
  }
  if (step === 4) {
    // 5. Weighted V: sweeps dHead = 4 channels in V_out bank
    return computeSubCellFraction(subProgress, sim.dHead);
  }
  return 1;
}

/**
 * Resolve Mamba-2 sub-cell `termProgress ∈ [0, 1]`.
 * Matches `mambaStepperCellForState` cell partitioning on Step 3 (Conv1D), Step 4 (SSM Update),
 * and Step 5 (Readout + D). Forces `1` for unrestricted hover/click or `reducedMotion`.
 */
export function resolveMambaAccumTermProgress(
  sim: MambaSimResult,
  stepperStep: number,
  subProgress: number,
  stepperActive: boolean,
  reducedMotion: boolean,
  hasDirectCellOverride: boolean,
  pin: number | null = null,
): number {
  if (!stepperActive || reducedMotion || hasDirectCellOverride) return 1;
  if (!Number.isFinite(subProgress) || subProgress >= ACCUM_SETTLE_THRESHOLD) return 1;

  const step = boundedIndex(stepperStep, 6);
  const p01 = Math.max(0, Math.min(0.9999, subProgress));
  if (step === 2) {
    // 3. Causal Conv1D: [0, 0.45) sweeps convKernel slots; [0.45, 1) sweeps dHead post-SiLU x channels
    if (p01 < 0.45) {
      return computeSubCellFraction(p01 / 0.45, sim.convKernel);
    }
    return computeSubCellFraction((p01 - 0.45) / 0.55, sim.dHead);
  }
  if (step === 3) {
    // 4. SSM Update: sweeps dHead * dState cells of H_t
    return computeSubCellFraction(p01, sim.dHead * sim.dState);
  }
  if (step === 4) {
    // 5. Readout + D: sweeps y cells along max(tokens, dHead)
    return computeSubCellFraction(p01, readoutCells(sim, pin));
  }
  return 1;
}

/**
 * Resolve MoE sub-cell `termProgress ∈ [0, 1]`.
 * Supports Step 3 (`Top-6 ×2.5` 6-term unbiased σ denominator), Step 4 (`routed_sum` 6 branches),
 * and Step 6 (`moe_out` 6 branches + shared). Forces `1` when idle, hovered/pinned, or `reducedMotion`.
 */
export function resolveMoeAccumTermProgress(
  sim: MoeSimResult,
  stepperStep: number,
  subProgress: number,
  stepperActive: boolean,
  reducedMotion: boolean,
  hasDirectCellOverride: boolean,
): number {
  if (!stepperActive || reducedMotion || hasDirectCellOverride) return 1;
  if (!Number.isFinite(subProgress) || subProgress >= ACCUM_SETTLE_THRESHOLD) return 1;

  const step = boundedIndex(stepperStep, 6);
  const p = Math.max(0, Math.min(0.9999, subProgress));
  if (step === 2) {
    // 3. Top-6 (×2.5): sweeps topK = 6 slots
    return computeSubCellFraction(p, sim.topK);
  }
  if (step === 3 && p >= MOE_STEP3_SUM_SPLIT) {
    const localP = (p - MOE_STEP3_SUM_SPLIT) / (1 - MOE_STEP3_SUM_SPLIT);
    return computeSubCellFraction(localP, sim.d);
  }
  if (step === 5 && p < MOE_STEP5_RESIDUAL_SPLIT) {
    const localP = p / MOE_STEP5_RESIDUAL_SPLIT;
    return computeSubCellFraction(localP, sim.d);
  }
  return 1;
}

/** Play duration (seconds) for one GQA stepper stage, paced ~400 ms per operand term. */
export function gqaStepPlayDurationSec(sim: GqaSimResult, stepperStep: number): number {
  const secPerTerm = PLAY_MS_PER_ACCUM_TERM / 1000;
  const step = boundedIndex(stepperStep, 6);
  if (step === 2) {
    return Math.max(PLAY_BASE_STEP_DURATION_MS / 1000, sim.keyTokens * sim.dHead * secPerTerm);
  }
  if (step === 4) {
    return Math.max(PLAY_BASE_STEP_DURATION_MS / 1000, sim.dHead * sim.keyTokens * secPerTerm);
  }
  return PLAY_BASE_STEP_DURATION_MS / 1000;
}

/** Play duration (seconds) for one Mamba-2 stepper stage, paced ~400 ms per operand term. */
export function mambaStepPlayDurationSec(sim: MambaSimResult, stepperStep: number, pin: number | null = null): number {
  const secPerTerm = PLAY_MS_PER_ACCUM_TERM / 1000;
  const step = boundedIndex(stepperStep, 6);
  if (step === 2) {
    return Math.max(
      PLAY_BASE_STEP_DURATION_MS / 1000,
      (sim.convKernel + sim.dHead) * sim.convKernel * secPerTerm,
    );
  }
  if (step === 3) {
    return Math.max(
      PLAY_BASE_STEP_DURATION_MS / 1000,
      sim.dHead * sim.dState * 2 * secPerTerm,
    );
  }
  if (step === 4) {
    return Math.max(
      PLAY_BASE_STEP_DURATION_MS / 1000,
      readoutCells(sim, pin) * (sim.dState + 1) * secPerTerm,
    );
  }
  return PLAY_BASE_STEP_DURATION_MS / 1000;
}

/** Play duration (seconds) for one MoE stepper stage, paced ~400 ms per operand term. */
export function moeStepPlayDurationSec(sim: MoeSimResult, stepperStep: number): number {
  const secPerTerm = PLAY_MS_PER_ACCUM_TERM / 1000;
  const step = boundedIndex(stepperStep, 6);
  if (step === 2) {
    return Math.max(PLAY_BASE_STEP_DURATION_MS / 1000, sim.topK * sim.topK * secPerTerm);
  }
  if (step === 3) {
    return Math.max(
      PLAY_BASE_STEP_DURATION_MS / 1000,
      (sim.d * sim.topK * secPerTerm) / (1 - MOE_STEP3_SUM_SPLIT),
    );
  }
  if (step === 5) {
    return Math.max(
      PLAY_BASE_STEP_DURATION_MS / 1000,
      (sim.d * sim.topK * secPerTerm) / MOE_STEP5_RESIDUAL_SPLIT,
    );
  }
  return PLAY_BASE_STEP_DURATION_MS / 1000;
}

/** Discrete operand-term index bucket used to trigger dirty geometry rebuilds on term ticks. */
export function gqaAccumTermBucket(
  sim: GqaSimResult,
  stepperStep: number,
  termProgress: number,
): number {
  if (!Number.isFinite(termProgress) || termProgress >= ACCUM_SETTLE_THRESHOLD) return -1;
  const step = boundedIndex(stepperStep, 6);
  const totalTerms = step === 2 ? sim.dHead : step === 4 ? sim.keyTokens : 0;
  if (totalTerms <= 1) return -1;
  return Math.min(totalTerms - 1, Math.floor(Math.max(0, termProgress) * totalTerms));
}

export function mambaAccumTermBucket(
  sim: MambaSimResult,
  stepperStep: number,
  termProgress: number,
): number {
  if (!Number.isFinite(termProgress) || termProgress >= ACCUM_SETTLE_THRESHOLD) return -1;
  const step = boundedIndex(stepperStep, 6);
  const totalTerms = step === 2 ? sim.convKernel : step === 3 ? 2 : step === 4 ? sim.dState + 1 : 0;
  if (totalTerms <= 1) return -1;
  return Math.min(totalTerms - 1, Math.floor(Math.max(0, termProgress) * totalTerms));
}

export function moeAccumTermBucket(
  sim: MoeSimResult,
  stepperStep: number,
  termProgress: number,
): number {
  if (!Number.isFinite(termProgress) || termProgress >= ACCUM_SETTLE_THRESHOLD) return -1;
  const step = boundedIndex(stepperStep, 6);
  const totalTerms = step === 2 || step === 3 || step === 5 ? sim.topK : 0;
  if (totalTerms <= 1) return -1;
  return Math.min(totalTerms - 1, Math.floor(Math.max(0, termProgress) * totalTerms));
}

// ============================================================================
// RC2 · ISOLATED TOUR VS. FREE-EXPLORE AR DECODE SESSION STORE
// ============================================================================

const FREE_EXPLORE_DEFAULT_PROMPT_IDS: readonly number[] = Object.freeze([0, 1, 2, 3]);

export interface DualDecodeSessionStore {
  readonly freeExplore: HybridDecodeSession | null;
  readonly tour: HybridDecodeSession | null;
}

export type DecodeSessionAction =
  | { readonly type: 'step_token'; readonly tokenId: number }
  | { readonly type: 'step_greedy' }
  | { readonly type: 'nav_step'; readonly stepIndex: number }
  | { readonly type: 'switch_branch'; readonly branchId: string }
  | { readonly type: 'set_horizon'; readonly maxTokens: ArDecodeHorizon }
  | { readonly type: 'reset' };

/** True when the Guided Tour is currently positioned on an Act III AR Decode beat (`7.2`–`7.4`). */
export function isTourArDecodeContext(tourActive: boolean, tourBeat: number): boolean {
  return tourActive && getWalkthroughBeat(tourBeat).executionMode === 'ar_decode';
}

export function createDualDecodeSessionStore(
  _model?: HybridModelParameters,
  _precision: PrecisionMode = 'bf16',
): DualDecodeSessionStore {
  return { freeExplore: null, tour: null };
}

/**
 * Idempotently ensure the canonical Guided Tour AR session is seeded with
 * `TOUR_PREFILL_TOKEN_IDS = [0..7]` and has at least one cached AR decode step (`8P + 1S = 9`),
 * preserving `freeExplore` untouched.
 */
export function ensureTourArDecodeSession(
  store: DualDecodeSessionStore,
  model: HybridModelParameters,
  precision: PrecisionMode = 'fp8_selective',
): DualDecodeSessionStore {
  let tour = store.tour;
  if (!tour) {
    const prefill = createDecodeSession(model, {
      promptTokenIds: TOUR_PREFILL_TOKEN_IDS,
      precisionMetadata: precision,
    });
    tour = stepDecodeSessionGreedy(prefill);
    return { freeExplore: store.freeExplore, tour };
  }

  const activeStep = getActiveDecodeStep(tour);
  if (activeStep.totalTokens <= TOUR_PREFILL_TOKENS) {
    const branch = getActiveDecodeBranch(tour);
    if (branch.steps.length > 1) {
      tour = navigateDecodeSession(tour, 1);
    } else {
      tour = stepDecodeSessionGreedy(tour);
    }
    return { freeExplore: store.freeExplore, tour };
  }

  return store;
}

/**
 * Return the active AR decode session (`tour` during Act III AR beats; `freeExplore` everywhere else).
 */
export function resolveActiveDecodeSession(
  store: DualDecodeSessionStore,
  tourActive: boolean,
  tourBeat: number,
  model: HybridModelParameters,
  precision: PrecisionMode = 'fp8_selective',
): {
  readonly store: DualDecodeSessionStore;
  readonly session: HybridDecodeSession;
  readonly isTour: boolean;
} {
  if (isTourArDecodeContext(tourActive, tourBeat)) {
    const ensured = store.tour ? store : ensureTourArDecodeSession(store, model, precision);
    return {
      store: ensured,
      session: ensured.tour!,
      isTour: true,
    };
  }
  if (store.freeExplore) {
    return { store, session: store.freeExplore, isTour: false };
  }
  const freeExplore = createDecodeSession(model, {
    promptTokenIds: FREE_EXPLORE_DEFAULT_PROMPT_IDS,
    precisionMetadata: precision,
  });
  return {
    store: { freeExplore, tour: store.tour },
    session: freeExplore,
    isTour: false,
  };
}

/**
 * Apply an interactive AR decode mutation strictly to the active session (`tour` inside Act III
 * AR beats, `freeExplore` everywhere else), guaranteeing zero cross-session bleed.
 */
export function applyDecodeActionToActiveSession(
  store: DualDecodeSessionStore,
  tourActive: boolean,
  tourBeat: number,
  model: HybridModelParameters,
  precision: PrecisionMode,
  action: DecodeSessionAction,
): {
  readonly store: DualDecodeSessionStore;
  readonly session: HybridDecodeSession;
  readonly isTour: boolean;
} {
  const resolved = resolveActiveDecodeSession(store, tourActive, tourBeat, model, precision);
  let nextSession = resolved.session;

  switch (action.type) {
    case 'step_token':
      nextSession = stepDecodeSession(nextSession, action.tokenId);
      break;
    case 'step_greedy':
      nextSession = stepDecodeSessionGreedy(nextSession);
      break;
    case 'nav_step':
      nextSession = navigateDecodeSession(nextSession, action.stepIndex);
      break;
    case 'switch_branch':
      nextSession = switchDecodeSessionBranch(nextSession, action.branchId);
      break;
    case 'set_horizon':
      nextSession = resizeDecodeSessionHorizon(nextSession, action.maxTokens);
      break;
    case 'reset':
      nextSession = createDecodeSession(model, {
        promptTokenIds: resolved.isTour
          ? TOUR_PREFILL_TOKEN_IDS
          : FREE_EXPLORE_DEFAULT_PROMPT_IDS,
        maxTokens: nextSession.maxTokens,
        precisionMetadata: precision,
      });
      break;
  }

  const nextStore: DualDecodeSessionStore = resolved.isTour
    ? { freeExplore: resolved.store.freeExplore, tour: nextSession }
    : { freeExplore: nextSession, tour: resolved.store.tour };

  return {
    store: nextStore,
    session: nextSession,
    isTour: resolved.isTour,
  };
}

/** Reset ONLY `tour` (e.g. Guided Tour Restart) while preserving `freeExplore` completely intact. */
export function resetTourOnlyDecodeSession(
  store: DualDecodeSessionStore,
): DualDecodeSessionStore {
  return {
    freeExplore: store.freeExplore,
    tour: null,
  };
}

// ============================================================================
// RC3 · FAST (0.9s) & INSTRUCTIONAL (5.5s) SPINE REPLAY CLOCK
// ============================================================================

export const SPINE_WAVE_FAST_DURATION_MS = 900;
export const SPINE_WAVE_INSTRUCTIONAL_DURATION_MS = 5500;

export function spineWaveDurationMs(mode: SpineWaveMode): number {
  return mode === 'instructional'
    ? SPINE_WAVE_INSTRUCTIONAL_DURATION_MS
    : SPINE_WAVE_FAST_DURATION_MS;
}

export interface SpineWavePlaybackState {
  readonly progress: number | null;
  readonly mode: SpineWaveMode;
  readonly paused: boolean;
  readonly elapsedMs: number;
}

export function createIdleSpineWaveState(mode: SpineWaveMode = 'fast'): SpineWavePlaybackState {
  return {
    progress: null,
    mode,
    paused: false,
    elapsedMs: 0,
  };
}

/**
 * Start a Tower spine propagation replay in `'fast'` (900 ms) or `'instructional'` (5500 ms) mode.
 * Under `reducedMotion`, settles immediately to a dismissible static summary at `progress = 1.0`.
 */
export function startSpineWavePlayback(
  mode: SpineWaveMode,
  reducedMotion: boolean,
): SpineWavePlaybackState {
  if (reducedMotion) {
    return {
      progress: 1.0,
      mode,
      paused: false,
      elapsedMs: spineWaveDurationMs(mode),
    };
  }
  return {
    progress: 0,
    mode,
    paused: false,
    elapsedMs: 0,
  };
}

export function toggleSpineWavePlaybackPause(
  wave: SpineWavePlaybackState,
  reducedMotion: boolean,
): SpineWavePlaybackState {
  if (reducedMotion || wave.mode !== 'instructional' || wave.progress === null) return wave;
  return {
    ...wave,
    paused: !wave.paused,
  };
}

export function advanceSpineWavePlayback(
  wave: SpineWavePlaybackState,
  dtMs: number,
  reducedMotion: boolean,
): {
  readonly next: SpineWavePlaybackState;
  readonly finished: boolean;
  readonly animating: boolean;
} {
  if (wave.progress === null) {
    return { next: wave, finished: false, animating: false };
  }
  if (reducedMotion) {
    return {
      next: { ...wave, progress: 1.0, paused: false },
      finished: false,
      animating: false,
    };
  }
  if (wave.paused) {
    return { next: wave, finished: false, animating: false };
  }

  const duration = spineWaveDurationMs(wave.mode);
  const clampedDt = Number.isFinite(dtMs) ? Math.max(0, Math.min(100, dtMs)) : 0;
  const elapsedMs = (Number.isFinite(wave.elapsedMs) ? Math.max(0, wave.elapsedMs) : 0) + clampedDt;
  const progress = Math.max(0, Math.min(1, elapsedMs / duration));
  if (progress >= 1) {
    return {
      next: createIdleSpineWaveState(wave.mode),
      finished: true,
      animating: false,
    };
  }
  return {
    next: {
      progress,
      mode: wave.mode,
      paused: false,
      elapsedMs,
    },
    finished: false,
    animating: true,
  };
}

// ============================================================================
// BOOKEND CONTINUOUS PLAYBACK (BUG-3), AXIS B MICRO-REVEAL & URL DEEP-LINKING
// ============================================================================

export const BOOKEND_STAGE_DURATION_MS = 1100;
export const AR_PLAY_TICK_MS = 450;
export const MICRO_SUBSTEPS_PER_STAGE = 6;
export const CUTAWAY_MAX_WINDOW = 16;

const VALID_NANO_VIEWS = new Set<ViewMode>([
  'tower',
  'cutaway_embedding',
  'cutaway_mamba',
  'cutaway_moe',
  'cutaway_gqa',
  'cutaway_output',
]);

/** Parse Nano `?view=&step=` URL params safely; returns `view: null` when absent or invalid. */
export function parseNanoViewQuery(search?: string): {
  readonly view: ViewMode | null;
  readonly step: number | null;
} {
  const { view, step } = readViewQueryParams(search);
  return {
    view: view && VALID_NANO_VIEWS.has(view as ViewMode) ? (view as ViewMode) : null,
    step,
  };
}

/** Advance continuous Embedding (4-stage) or Output (6-stage) bookend playback (~1100 ms/stage). */
export function advanceBookendPlayback(
  currentStep: number,
  currentProgress: number,
  stageCount: number,
  dtMs: number,
): {
  readonly step: number;
  readonly progress: number;
  readonly stageChanged: boolean;
  readonly wrapped: boolean;
} {
  const count = Math.max(1, Math.trunc(stageCount));
  const clampedStep = Math.max(0, Math.min(count - 1, Math.trunc(currentStep)));
  const safeProg = Number.isFinite(currentProgress) ? Math.max(0, Math.min(1, currentProgress)) : clampedStep / count;
  const dt = Number.isFinite(dtMs) ? Math.max(0, Math.min(100, dtMs)) : 0;
  const rawNext = safeProg + dt / (count * BOOKEND_STAGE_DURATION_MS);
  const wrapped = rawNext >= 1;
  const nextProgress = wrapped ? rawNext % 1 : rawNext;
  const nextStep = Math.min(count - 1, Math.floor(nextProgress * count));
  return {
    step: nextStep,
    progress: nextProgress,
    stageChanged: nextStep !== clampedStep || wrapped,
    wrapped,
  };
}

/** Compute Axis B fine micro-reveal sub-step readout (`Sub 1/24..24/24` or `Sub 1/36..36/36`). */
export function computeMicroRevealReadout(
  stageCount: number,
  stageIndex: number,
  progress01: number,
  isGlobalProgress: boolean,
): {
  readonly subIndex: number;
  readonly totalSubs: number;
  readonly stageNumber: number;
  readonly subInStage: number;
  readonly label: string;
  readonly ariaText: string;
} {
  const stages = Math.max(1, Math.trunc(stageCount));
  const totalSubs = stages * MICRO_SUBSTEPS_PER_STAGE;
  const p = Number.isFinite(progress01) ? Math.max(0, Math.min(1, progress01)) : 0;
  const pSafe = Math.min(0.999999, p);
  let subIndex: number;
  let stageIdx: number;
  let subInStage: number;
  if (isGlobalProgress) {
    subIndex = Math.min(totalSubs, Math.max(1, Math.floor(pSafe * totalSubs) + 1));
    stageIdx = Math.floor((subIndex - 1) / MICRO_SUBSTEPS_PER_STAGE);
    subInStage = ((subIndex - 1) % MICRO_SUBSTEPS_PER_STAGE) + 1;
  } else {
    stageIdx = Math.max(0, Math.min(stages - 1, Math.trunc(stageIndex)));
    subInStage = Math.min(MICRO_SUBSTEPS_PER_STAGE, Math.floor(pSafe * MICRO_SUBSTEPS_PER_STAGE) + 1);
    subIndex = stageIdx * MICRO_SUBSTEPS_PER_STAGE + subInStage;
  }
  return {
    subIndex,
    totalSubs,
    stageNumber: stageIdx + 1,
    subInStage,
    label: `Sub ${subIndex}/${totalSubs}`,
    ariaText: `Step ${stageIdx + 1}/${stages} · sub ${subInStage}/${MICRO_SUBSTEPS_PER_STAGE} (${subIndex}/${totalSubs})`,
  };
}

// ============================================================================
// AXIS A · TAIL-ALIGNED 16-TOKEN CUTAWAY INSPECTION WINDOWS (T > 16)
// ============================================================================

function sliceColsF32(
  src: Float32Array,
  rows: number,
  totalCols: number,
  start: number,
  len: number,
): Float32Array {
  const out = new Float32Array(rows * len);
  for (let r = 0; r < rows; r++) {
    out.set(src.subarray(r * totalCols + start, r * totalCols + start + len), r * len);
  }
  return out;
}

/**
 * Slice a `GqaSimResult` to a tail-aligned `<= 16`-token inspection window so the `128×64`
 * RG32F GQA atlas never throws or overflows at AR decode lengths `T = 17..48`, preserving
 * exact full-context `Scores`, `Softmax`, `K`, `V`, and `Y` values verbatim.
 */
export function sliceGqaSimTailWindow(
  sim: GqaSimResult,
  maxWindow = CUTAWAY_MAX_WINDOW,
): GqaSimResult {
  if (sim.tokens <= maxWindow && sim.keyTokens <= maxWindow) return sim;
  const winT = Math.min(sim.tokens, maxWindow);
  const qStart = sim.tokens - winT;
  const winK = Math.min(sim.keyTokens, maxWindow);
  const kStart = sim.keyTokens - winK;
  const kvRows = sim.nKv * sim.dHead;
  const Scores = new Float32Array(sim.nQ * winT * winK);
  const Softmax = new Float32Array(sim.nQ * winT * winK);
  for (let h = 0; h < sim.nQ; h++) {
    for (let q = 0; q < winT; q++) {
      const sOff = (h * sim.tokens + qStart + q) * sim.keyTokens + kStart;
      const dOff = (h * winT + q) * winK;
      Scores.set(sim.Scores.subarray(sOff, sOff + winK), dOff);
      Softmax.set(sim.Softmax.subarray(sOff, sOff + winK), dOff);
    }
  }
  const sameQ = winT === sim.tokens;
  const qCol = (a: Float32Array, rows: number) =>
    sameQ ? a : sliceColsF32(a, rows, sim.tokens, qStart, winT);
  return {
    ...sim,
    tokens: winT,
    prefixTokens: Math.max(0, winK - winT),
    keyTokens: winK,
    startTokenOffset: sim.startTokenOffset + qStart,
    tokenIds: sameQ ? sim.tokenIds : sim.tokenIds.slice(qStart, qStart + winT),
    tokenLabels: sameQ ? sim.tokenLabels : sim.tokenLabels.slice(qStart, qStart + winT),
    keyTokenIds: sim.keyTokenIds.slice(kStart, kStart + winK),
    keyTokenLabels: sim.keyTokenLabels.slice(kStart, kStart + winK),
    X: qCol(sim.X, sim.d),
    X_mod: sim.X_mod ? qCol(sim.X_mod, sim.d) : undefined,
    X_norm: qCol(sim.X_norm, sim.d),
    rms: sameQ ? sim.rms : sim.rms.slice(qStart, qStart + winT),
    U: qCol(sim.U, sim.d),
    Q: qCol(sim.Q, sim.qConcatDim),
    K: sliceColsF32(sim.K, kvRows, sim.keyTokens, kStart, winK),
    V: sliceColsF32(sim.V, kvRows, sim.keyTokens, kStart, winK),
    Scores,
    Softmax,
    V_out: qCol(sim.V_out, sim.qConcatDim),
    Concat: qCol(sim.Concat, sim.qConcatDim),
    Attn_out: qCol(sim.Attn_out, sim.d),
    Y: qCol(sim.Y, sim.d),
  };
}

/**
 * Slice a `MambaSimResult` with `tokens > 16` to a tail-aligned 16-token window carrying exact
 * `initialConvState` and `initialSsmState` at `start - 1` so the `256×64` RG32F atlas never overwrites rows.
 */
export function sliceMambaSimTailWindow(
  sim: MambaSimResult,
  maxWindow = CUTAWAY_MAX_WINDOW,
): MambaSimResult {
  if (sim.tokens <= maxWindow) return sim;
  const start = sim.tokens - maxWindow;
  const stateStride = sim.nHeads * sim.dHead * sim.dState;
  const initialConvState = new Float32Array(sim.convDim * sim.convKernel);
  for (let c = 0; c < sim.convDim; c++) {
    for (let s = 0; s < sim.convKernel; s++) {
      initialConvState[c * sim.convKernel + s] = readMambaConvTapValue(sim, c, start - 1, s).value;
    }
  }
  return runMambaSim(maxWindow, {
    ...sim,
    X: sliceColsF32(sim.X, sim.d, sim.tokens, start, maxWindow),
    tokenIds: sim.tokenIds.slice(start, start + maxWindow),
    tokenLabels: sim.tokenLabels.slice(start, start + maxWindow),
    initialConvState,
    initialSsmState: sim.H_history.slice((start - 1) * stateStride, start * stateStride),
    startTokenOffset: sim.startTokenOffset + start,
  });
}

/**
 * Slice a `MoeSimResult` with `tokens > 16` to a tail-aligned 16-token window so the `128×160`
 * RG32F MoE atlas never overwrites rows beyond `y = 0..15`.
 */
export function sliceMoeSimTailWindow(
  sim: MoeSimResult,
  maxWindow = CUTAWAY_MAX_WINDOW,
): MoeSimResult {
  if (sim.tokens <= maxWindow) return sim;
  const start = sim.tokens - maxWindow;
  return runMoeSim(maxWindow, {
    ...sim,
    X: sliceColsF32(sim.X, sim.d, sim.tokens, start, maxWindow),
    rmsNormEps: sim.eps,
    tokenIds: sim.tokenIds.slice(start, start + maxWindow),
    tokenLabels: sim.tokenLabels.slice(start, start + maxWindow),
    startTokenOffset: sim.startTokenOffset + start,
  });
}
