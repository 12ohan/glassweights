/**
 * Pure Headless Playback, Cutaway 36-Sub-Step Micro-Reveal, SwiGLU Reveal &
 * URL Deep-Link Controllers (`src/diffusion/app/playbackController.ts`)
 *
 * Strictly zero DOM dependencies — all controllers accept injectable timer
 * hooks so Node-only Vitest suites can deterministically verify exact tick
 * timing, zero-dead-tick stops, 1500 ms loop dwell, 1-step-per-tick live
 * streaming, 36-sub-step cutaway playback, SwiGLU 100% -> 0% rewind, and
 * `?view=&step=` deep-link parsing/syncing.
 */

import {
  advanceTimelineCursor,
  LOOP_END_DWELL_MS,
  readViewQueryParams,
  resolvePlayStartIndex,
  syncViewQueryParams,
} from '../../shared/playback';
import {
  computeSubStepPhaseProgress,
  DIFFUSION_MICRO_SUBSTEP_COUNT,
  getPhaseSubStepRange,
  mapSubStepToPhase,
} from '../scene/provenance';
import {
  DIFFUSION_SPATIAL_VIEW_MODES,
  type DiffusionSpatialViewMode,
} from '../scene/types';
import type { DiffusionExplorerMaskMode } from '../types';

export {
  computeSubStepPhaseProgress,
  DIFFUSION_MICRO_SUBSTEP_COUNT,
  getPhaseSubStepRange,
  LOOP_END_DWELL_MS,
  mapSubStepToPhase,
};

export const DIFFUSION_TIMELINE_TICK_MS = 600 as const;
export const DIFFUSION_STEPPER_TICK_MS = 180 as const;
export const DIFFUSION_SWIGLU_REVEAL_CYCLE_MS = 3200 as const;

export type TimerHandle = ReturnType<typeof setTimeout>;

export interface PlaybackTimerApi {
  setTimeout(cb: () => void, ms: number): TimerHandle;
  clearTimeout(id: TimerHandle): void;
}

const DEFAULT_TIMER_API: PlaybackTimerApi = {
  setTimeout: (cb, ms) => globalThis.setTimeout(cb, ms),
  clearTimeout: (id) => globalThis.clearTimeout(id),
};

// ============================================================================
// 1. TIMELINE PLAY / REPLAY / PAUSE + OPT-IN LOOP + 1-STEP STREAMING
// ============================================================================

export type TimelinePlaybackMode = 'idle' | 'replay' | 'stream';
export type TimelinePlayButtonKind = 'play' | 'replay' | 'pause';

export interface TimelinePlaybackState {
  readonly playing: boolean;
  readonly loop: boolean;
  readonly mode: TimelinePlaybackMode;
  readonly dwellingAtEnd: boolean;
}

export interface TimelineBranchSnapshot {
  readonly recordCount: number;
  readonly activeIndex: number;
  readonly isTerminal: boolean;
  readonly isReadOnly: boolean;
}

export interface TimelinePlaybackHost {
  getBranchSnapshot(): TimelineBranchSnapshot;
  seekToIndex(index: number): void;
  /** Execute exactly 1 live generation step. Returns true if a new record was committed. */
  executeLiveStep(): boolean;
  onStateChange(state: TimelinePlaybackState): void;
}

export interface TimelinePlaybackController {
  getState(): TimelinePlaybackState;
  isPlaying(): boolean;
  isLoopEnabled(): boolean;
  play(): void;
  pause(): void;
  togglePlay(): void;
  setLoop(enabled: boolean): void;
  toggleLoop(): void;
  dispose(): void;
}

export function resolveTimelinePlayButtonKind(
  playing: boolean,
  recordCount: number,
  activeIndex: number,
): TimelinePlayButtonKind {
  if (playing) return 'pause';
  if (recordCount > 1 && activeIndex >= recordCount - 1) return 'replay';
  return 'play';
}

export function formatTimelinePlayButtonLabel(kind: TimelinePlayButtonKind): string {
  switch (kind) {
    case 'pause':
      return '⏸ Pause';
    case 'replay':
      return '▶ Replay';
    case 'play':
      return '▶ Play';
  }
}

export function createTimelinePlaybackController(
  host: TimelinePlaybackHost,
  options?: {
    readonly tickMs?: number;
    readonly streamTickMs?: number;
    readonly dwellMs?: number;
    readonly timers?: PlaybackTimerApi;
  },
): TimelinePlaybackController {
  const tickMs = options?.tickMs ?? DIFFUSION_TIMELINE_TICK_MS;
  const streamTickMs = options?.streamTickMs ?? tickMs;
  const dwellMs = options?.dwellMs ?? LOOP_END_DWELL_MS;
  const timers = options?.timers ?? DEFAULT_TIMER_API;

  let playing = false;
  let loop = false; // Opt-in: default OFF
  let mode: TimelinePlaybackMode = 'idle';
  let dwellingAtEnd = false;
  let timerId: TimerHandle | null = null;
  let disposed = false;

  function snapshotState(): TimelinePlaybackState {
    return Object.freeze({ playing, loop, mode, dwellingAtEnd });
  }

  function clearPendingTimer(): void {
    if (timerId !== null) {
      timers.clearTimeout(timerId);
      timerId = null;
    }
  }

  function emit(): void {
    if (!disposed) {
      host.onStateChange(snapshotState());
    }
  }

  function stopInternal(notify = true): void {
    const wasActive = playing || mode !== 'idle' || dwellingAtEnd;
    clearPendingTimer();
    playing = false;
    mode = 'idle';
    dwellingAtEnd = false;
    if (notify && wasActive) {
      emit();
    }
  }

  function scheduleReplayTick(delayMs: number): void {
    clearPendingTimer();
    if (!playing || disposed) return;
    timerId = timers.setTimeout(() => {
      timerId = null;
      if (!playing || disposed) return;
      const snap = host.getBranchSnapshot();
      if (snap.isReadOnly || snap.recordCount <= 1) {
        stopInternal(true);
        return;
      }
      const maxIndex = snap.recordCount - 1;
      const adv = advanceTimelineCursor(snap.activeIndex, maxIndex, loop);
      if (adv.nextIndex !== snap.activeIndex) {
        host.seekToIndex(adv.nextIndex);
      }
      if (!playing || disposed) return;
      if (adv.shouldStop) {
        // Exact stop on the tick landing at the final record (zero dead tick).
        stopInternal(true);
        return;
      }
      if (adv.reachedEnd && loop) {
        dwellingAtEnd = true;
        emit();
        scheduleReplayTick(dwellMs);
        return;
      }
      if (dwellingAtEnd) {
        dwellingAtEnd = false;
        emit();
      }
      scheduleReplayTick(tickMs);
    }, delayMs);
  }

  function scheduleStreamTick(delayMs: number): void {
    clearPendingTimer();
    if (!playing || disposed) return;
    timerId = timers.setTimeout(() => {
      timerId = null;
      if (!playing || disposed) return;
      const before = host.getBranchSnapshot();
      if (before.isReadOnly || before.isTerminal) {
        stopInternal(true);
        return;
      }
      const stepped = host.executeLiveStep();
      if (!playing || disposed) return;
      const after = host.getBranchSnapshot();
      if (!stepped || after.isTerminal) {
        if (loop && after.recordCount > 1) {
          mode = 'replay';
          dwellingAtEnd = true;
          emit();
          scheduleReplayTick(dwellMs);
        } else {
          // Exact stop on the tick reaching horizon / EOS / capacity / guard.
          stopInternal(true);
        }
        return;
      }
      scheduleStreamTick(streamTickMs);
    }, delayMs);
  }

  function play(): void {
    if (disposed || playing) return;
    const snap = host.getBranchSnapshot();
    if (snap.isReadOnly) return;

    if (snap.recordCount <= 1) {
      if (snap.isTerminal) return;
      playing = true;
      mode = 'stream';
      dwellingAtEnd = false;
      emit();
      scheduleStreamTick(streamTickMs);
      return;
    }

    const maxIndex = snap.recordCount - 1;
    const startIndex = resolvePlayStartIndex(snap.activeIndex, maxIndex);
    playing = true;
    mode = 'replay';
    dwellingAtEnd = false;
    if (startIndex !== snap.activeIndex) {
      host.seekToIndex(startIndex);
    }
    if (!playing || disposed) return;
    emit();
    scheduleReplayTick(tickMs);
  }

  function pause(): void {
    stopInternal(true);
  }

  function togglePlay(): void {
    if (playing) pause();
    else play();
  }

  function setLoop(enabled: boolean): void {
    if (disposed) return;
    const next = Boolean(enabled);
    if (loop === next) return;
    loop = next;
    // Turning Loop OFF while dwelling at the end stops cleanly with zero dead tick.
    if (!loop && playing && dwellingAtEnd) {
      stopInternal(true);
      return;
    }
    emit();
  }

  function toggleLoop(): void {
    setLoop(!loop);
  }

  function dispose(): void {
    if (disposed) return;
    disposed = true;
    clearPendingTimer();
    playing = false;
    mode = 'idle';
    dwellingAtEnd = false;
  }

  return {
    getState: snapshotState,
    isPlaying: () => playing,
    isLoopEnabled: () => loop,
    play,
    pause,
    togglePlay,
    setLoop,
    toggleLoop,
    dispose,
  };
}

// ============================================================================
// 2. CUTAWAY 36-SUB-STEP MICRO-REVEAL PLAYBACK CONTROLLER
// ============================================================================

export function formatSubStepLabel(subStep: number): string {
  const clamped = Math.max(0, Math.min(DIFFUSION_MICRO_SUBSTEP_COUNT - 1, Math.trunc(subStep)));
  return `Sub ${clamped + 1}/${DIFFUSION_MICRO_SUBSTEP_COUNT}`;
}

export interface CutawayStepperPlaybackHost {
  getSubStep(): number;
  getPhaseCount(): number;
  setSubStep(subStep: number, phaseIndex: number): void;
  onPlayingChange(playing: boolean): void;
}

export interface CutawayStepperPlaybackController {
  isPlaying(): boolean;
  play(): void;
  pause(): void;
  toggle(): void;
  dispose(): void;
}

export function createCutawayStepperPlaybackController(
  host: CutawayStepperPlaybackHost,
  options?: {
    readonly tickMs?: number;
    readonly timers?: PlaybackTimerApi;
  },
): CutawayStepperPlaybackController {
  const tickMs = options?.tickMs ?? DIFFUSION_STEPPER_TICK_MS;
  const timers = options?.timers ?? DEFAULT_TIMER_API;

  let playing = false;
  let timerId: TimerHandle | null = null;
  let disposed = false;

  function clearPending(): void {
    if (timerId !== null) {
      timers.clearTimeout(timerId);
      timerId = null;
    }
  }

  function scheduleNext(): void {
    clearPending();
    if (!playing || disposed) return;
    timerId = timers.setTimeout(() => {
      timerId = null;
      if (!playing || disposed) return;
      const phaseCount = host.getPhaseCount();
      if (phaseCount <= 0) {
        pause();
        return;
      }
      const nextSub = (host.getSubStep() + 1) % DIFFUSION_MICRO_SUBSTEP_COUNT;
      host.setSubStep(nextSub, mapSubStepToPhase(nextSub, phaseCount));
      if (playing && !disposed) {
        scheduleNext();
      }
    }, tickMs);
  }

  function play(): void {
    if (disposed || playing) return;
    const phaseCount = host.getPhaseCount();
    if (phaseCount <= 0) return;
    playing = true;
    const cur = host.getSubStep();
    const startSub = cur >= DIFFUSION_MICRO_SUBSTEP_COUNT - 1 ? 0 : Math.max(0, cur);
    host.setSubStep(startSub, mapSubStepToPhase(startSub, phaseCount));
    host.onPlayingChange(true);
    scheduleNext();
  }

  function pause(): void {
    const wasPlaying = playing;
    clearPending();
    playing = false;
    if (wasPlaying && !disposed) {
      host.onPlayingChange(false);
    }
  }

  function toggle(): void {
    if (playing) pause();
    else play();
  }

  function dispose(): void {
    if (disposed) return;
    disposed = true;
    clearPending();
    playing = false;
  }

  return {
    isPlaying: () => playing,
    play,
    pause,
    toggle,
    dispose,
  };
}

// ============================================================================
// 3. SWIGLU ACCUMULATION REVEAL PLAYBACK HELPERS
// ============================================================================

/** When pressing Play at 100%, immediately rewind to 0% before animating 0% -> 100%. */
export function resolveSwigluRevealPlayStart(currentReveal: number): number {
  if (!Number.isFinite(currentReveal) || currentReveal < 0 || currentReveal >= 0.999) {
    return 0;
  }
  return currentReveal;
}

/** Advance SwiGLU reveal smoothly over `dtMs` with clean `100% -> 0%` loop wrap. */
export function advanceSwigluReveal(
  currentReveal: number,
  dtMs: number,
  cycleMs: number = DIFFUSION_SWIGLU_REVEAL_CYCLE_MS,
): number {
  const cur = Number.isFinite(currentReveal) ? Math.max(0, Math.min(1, currentReveal)) : 0;
  if (cur >= 1) return 0;
  const safeDt = Number.isFinite(dtMs) && dtMs > 0 ? Math.min(dtMs, 150) : 0;
  const safeCycle = Number.isFinite(cycleMs) && cycleMs > 0 ? cycleMs : DIFFUSION_SWIGLU_REVEAL_CYCLE_MS;
  return Math.min(1, cur + safeDt / safeCycle);
}

// ============================================================================
// 4. URL DEEP-LINKING (`?view=...&step=...`)
// ============================================================================

const VALID_VIEW_IDS: ReadonlySet<string> = new Set(
  DIFFUSION_SPATIAL_VIEW_MODES.map((d) => d.id),
);

const MASK_TAB_IDS: readonly DiffusionExplorerMaskMode[] = Object.freeze([
  'joint_training',
  'ar_causal',
  'block_bidir',
  'causal_commit_verify',
  'vlm_quadratic_ss',
]);

const VIEW_STEP_COUNTS: Readonly<Record<DiffusionSpatialViewMode, number>> = Object.freeze({
  macro: 0,
  gqa_rope: 6,
  swiglu: 6,
  mask_explorer: 5,
  spec_verify: 4,
  embedding: 3,
  output: 4,
});

export interface ParsedDiffusionViewQuery {
  readonly viewMode: DiffusionSpatialViewMode | null;
  readonly stepperStep: number | null;
  readonly maskTab: DiffusionExplorerMaskMode | null;
}

export function parseDiffusionViewQuery(search?: string): ParsedDiffusionViewQuery {
  const raw = readViewQueryParams(search);
  const viewMode: DiffusionSpatialViewMode | null =
    raw.view && VALID_VIEW_IDS.has(raw.view) ? (raw.view as DiffusionSpatialViewMode) : null;
  if (!viewMode || raw.step === null) {
    return { viewMode, stepperStep: null, maskTab: null };
  }
  const stepCount = VIEW_STEP_COUNTS[viewMode];
  if (stepCount <= 0) {
    return { viewMode, stepperStep: null, maskTab: null };
  }
  const clamped = Math.max(0, Math.min(stepCount - 1, raw.step));
  if (viewMode === 'mask_explorer') {
    return {
      viewMode,
      stepperStep: clamped,
      maskTab: MASK_TAB_IDS[clamped] ?? 'joint_training',
    };
  }
  return { viewMode, stepperStep: clamped, maskTab: null };
}

export function syncDiffusionViewQuery(
  viewMode: DiffusionSpatialViewMode,
  activeStepperStep: number,
  selectedMaskTab: DiffusionExplorerMaskMode,
): void {
  if (viewMode === 'macro') {
    syncViewQueryParams(viewMode, null);
    return;
  }
  if (viewMode === 'mask_explorer') {
    const tabIdx = MASK_TAB_IDS.indexOf(selectedMaskTab);
    syncViewQueryParams(viewMode, tabIdx >= 0 ? tabIdx : 0);
    return;
  }
  const maxStep = Math.max(0, VIEW_STEP_COUNTS[viewMode] - 1);
  const clampedStep = Math.max(0, Math.min(maxStep, Math.trunc(activeStepperStep)));
  syncViewQueryParams(viewMode, clampedStep);
}
