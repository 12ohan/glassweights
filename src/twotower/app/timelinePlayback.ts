/**
 * TwoTower Timeline Playback Controller, URL Deep-Linking & 36-Sub-Step Scrubber Helpers
 * (`src/twotower/app/timelinePlayback.ts`)
 *
 * Pure TypeScript + shared `src/shared/playback.ts` primitives (zero WebGL2 dependency;
 * fully testable under Vitest fake timers and Node/jsdom).
 */

import {
  advanceTimelineCursor,
  LOOP_END_DWELL_MS,
  readViewQueryParams,
  resolvePlayStartIndex,
  syncViewQueryParams,
} from '../../shared/playback';
import type { TwoTowerSpatialViewMode } from '../scene/provenance';
import {
  getActiveBranch,
  getSessionCapabilities,
  navigateTwoTowerSession,
  stepTwoTowerSessionNext,
  type TwoTowerSession,
} from '../session';

export const TIMELINE_PLAY_TICK_MS = 650 as const;
export const STEPPER_OP_COUNT = 6 as const;
export const STEPPER_SUBTERM_COUNT = 6 as const;
export const STEPPER_TOTAL_SUBSTEPS = STEPPER_OP_COUNT * STEPPER_SUBTERM_COUNT; // 36

export { LOOP_END_DWELL_MS, readViewQueryParams, syncViewQueryParams };

// ============================================================================
// 1. URL DEEP-LINKING (`?view=&step=`)
// ============================================================================

const VIEW_QUERY_ALIASES: Readonly<Record<string, TwoTowerSpatialViewMode>> = Object.freeze({
  macro: 'macro',
  paired_gqa: 'paired_gqa',
  gqa: 'paired_gqa',
  paired_mamba: 'paired_mamba',
  mamba: 'paired_mamba',
  timestep: 'timestep',
  time: 'timestep',
  moe: 'moe',
  embedding: 'embedding',
  embed: 'embedding',
  output: 'output',
  out: 'output',
});

/** Parse a `?view=` query value into a valid `TwoTowerSpatialViewMode` (or `null` when absent/unknown). */
export function parseTwoTowerViewParam(rawView: string | null): TwoTowerSpatialViewMode | null {
  if (!rawView) return null;
  const key = rawView.trim().toLowerCase();
  return VIEW_QUERY_ALIASES[key] ?? null;
}

export interface TwoTowerBootQueryResolution {
  readonly viewMode: TwoTowerSpatialViewMode | null;
  readonly step: number | null;
  readonly hadQueryParams: boolean;
}

/** Read `?view=` and optional `?step=` from `search` (or `window.location.search`). */
export function readTwoTowerBootQueryParams(search?: string): TwoTowerBootQueryResolution {
  const { view, step } = readViewQueryParams(search);
  const viewMode = parseTwoTowerViewParam(view);
  return Object.freeze({
    viewMode,
    step,
    hadQueryParams: viewMode !== null || step !== null,
  });
}

/**
 * Advance or seek a freshly booted TwoTower session to an optional `?step=N` target safely.
 * Never throws if `targetStep` exceeds branch horizon or capacity — clamps cleanly to the
 * last reachable record.
 */
export function applyBootStepToTwoTowerSession(
  initialSession: TwoTowerSession,
  targetStep: number | null,
  maxBootAdvanceSteps = 64,
): TwoTowerSession {
  if (targetStep === null || !Number.isInteger(targetStep) || targetStep <= 0) {
    return initialSession;
  }
  const cappedTarget = Math.min(
    targetStep,
    initialSession.bounds.maxRecords - 1,
    Math.max(0, maxBootAdvanceSteps),
  );
  let cur = initialSession;
  let branch = getActiveBranch(cur);

  while (branch.records.length - 1 < cappedTarget) {
    const caps = getSessionCapabilities(cur);
    if (!caps.canStepNext) break;
    try {
      cur = stepTwoTowerSessionNext(cur);
      branch = getActiveBranch(cur);
    } catch {
      break;
    }
  }

  const finalIdx = Math.min(cappedTarget, branch.records.length - 1);
  if (branch.cursorIndex !== finalIdx) {
    cur = navigateTwoTowerSession(cur, finalIdx);
  }
  return cur;
}

/** Sync `?view=&step=` cleanly to the URL bar when not locked by an active Guided Tour. */
export function syncTwoTowerUrlParams(
  viewMode: TwoTowerSpatialViewMode,
  cursorIndex: number,
  tourActive = false,
): void {
  if (tourActive) return;
  syncViewQueryParams(viewMode, cursorIndex);
}

// ============================================================================
// 2. 36-SUB-STEP CUTAWAY MICRO-REVEAL SCRUBBER (O(1) DOM, 0 B RAM)
// ============================================================================

export interface DecodedStepperSubStep {
  /** Zero-based sub-step index `0..35`. */
  readonly subStepIndex: number;
  /** Zero-based op step `0..5`. */
  readonly opStep: number;
  /** Zero-based sub-bucket `0..5` inside `opStep`. */
  readonly subBucket: number;
  /** Cell progress within the op (`0..5/6`). */
  readonly stepProgress: number;
  /** Sub-term accumulation progress (`1/6..6/6 = 1.0`). */
  readonly termProgress: number;
  /** Compact UI readout `Sub 1/36..Sub 36/36`. */
  readonly label: string;
}

/** Decode a single integer `0..35` into `(opStep 0..5, stepProgress, termProgress, label)`. */
export function decodeStepperSubStep(subStepIndex: number): DecodedStepperSubStep {
  const safe = Number.isFinite(subStepIndex)
    ? Math.max(0, Math.min(STEPPER_TOTAL_SUBSTEPS - 1, Math.round(subStepIndex)))
    : 0;
  const opStep = Math.floor(safe / STEPPER_SUBTERM_COUNT);
  const subBucket = safe % STEPPER_SUBTERM_COUNT;
  return Object.freeze({
    subStepIndex: safe,
    opStep,
    subBucket,
    stepProgress: subBucket / STEPPER_SUBTERM_COUNT,
    termProgress: (subBucket + 1) / STEPPER_SUBTERM_COUNT,
    label: `Sub ${safe + 1}/${STEPPER_TOTAL_SUBSTEPS}`,
  });
}

/** Encode `(opStep, termProgress)` back to `0..35`, or `null` when op-stepper is Off. */
export function encodeStepperSubStep(
  opStep: number | null,
  termProgress: number,
): number | null {
  if (opStep === null || !Number.isFinite(opStep)) return null;
  const clampedStep = Math.max(0, Math.min(STEPPER_OP_COUNT - 1, Math.round(opStep)));
  const safeTerm = Number.isFinite(termProgress) ? Math.max(0, Math.min(1, termProgress)) : 1;
  const subBucket = Math.max(
    0,
    Math.min(STEPPER_SUBTERM_COUNT - 1, Math.round(safeTerm * STEPPER_SUBTERM_COUNT) - 1),
  );
  return clampedStep * STEPPER_SUBTERM_COUNT + subBucket;
}

/** Format the compact scrubber readout (`Sub 1/36..Sub 36/36`, or `Sub —/36` when Off). */
export function formatStepperSubStepReadout(
  opStep: number | null,
  termProgress: number,
): string {
  const idx = encodeStepperSubStep(opStep, termProgress);
  return idx === null ? `Sub —/${STEPPER_TOTAL_SUBSTEPS}` : `Sub ${idx + 1}/${STEPPER_TOTAL_SUBSTEPS}`;
}

// ============================================================================
// 3. TIMELINE PLAY / REPLAY / PAUSE + OPT-IN LOOP + LIVE STREAMING PLAYER
// ============================================================================

export type TimelinePlayButtonLabel = '▶ Play' | '▶ Replay' | '⏸ Pause';
export type TimelinePlaybackMode = 'idle' | 'replay_history' | 'stream_live';

/** Compute canonical Play / Replay / Pause label from playing state & branch cursor. */
export function getTimelinePlayButtonLabel(
  isPlaying: boolean,
  cursorIndex: number,
  recordCount: number,
): TimelinePlayButtonLabel {
  if (isPlaying) return '⏸ Pause';
  if (recordCount > 1 && cursorIndex >= recordCount - 1) return '▶ Replay';
  return '▶ Play';
}

export interface TwoTowerTimelinePlayerOptions {
  readonly getSession: () => TwoTowerSession;
  readonly isBlocked?: () => boolean;
  readonly onNavigate: (cursorIndex: number) => void;
  readonly onStepLive: () => TwoTowerSession | null;
  readonly onStateChange: () => void;
  readonly tickMs?: number;
  readonly dwellMs?: number;
}

export interface TwoTowerTimelinePlayer {
  play(): boolean;
  pause(): void;
  togglePlay(): boolean;
  setLoop(on: boolean): void;
  toggleLoop(): boolean;
  isPlaying(): boolean;
  isLooping(): boolean;
  isDwellingAtEnd(): boolean;
  getMode(): TimelinePlaybackMode;
  canPlay(): boolean;
  getPlayButtonLabel(): TimelinePlayButtonLabel;
  dispose(): void;
}

/**
 * Create the non-blocking Timeline playback controller for TwoTower:
 *   - Multi-record branch (`records.length > 1`): auto-rewinds to `#0` via `resolvePlayStartIndex`
 *     when pressed at end, advances 1 record per tick (`~650 ms`), stops cleanly on the exact tick
 *     landing on the last record via `advanceTimelineCursor` (zero dead tick), and wraps after
 *     `LOOP_END_DWELL_MS = 1500 ms` dwell ONLY when opt-in `Loop` is ON.
 *   - Single-record branch (`records.length === 1`, Prefill `#0`): streams 1 live forward step
 *     (`stepTwoTowerSessionNext`) per tick non-blockingly up to the branch horizon / EOS / pause.
 */
export function createTwoTowerTimelinePlayer(
  options: TwoTowerTimelinePlayerOptions,
): TwoTowerTimelinePlayer {
  const tickMs = options.tickMs ?? TIMELINE_PLAY_TICK_MS;
  const dwellMs = options.dwellMs ?? LOOP_END_DWELL_MS;
  const isBlocked = options.isBlocked ?? (() => false);

  let playing = false;
  let loop = false; // Opt-in, default OFF
  let mode: TimelinePlaybackMode = 'idle';
  let dwellingAtEnd = false;
  let disposed = false;
  let timerId: ReturnType<typeof setTimeout> | null = null;

  function clearTimer(): void {
    if (timerId !== null) {
      clearTimeout(timerId);
      timerId = null;
    }
  }

  function scheduleNext(delayMs: number): void {
    clearTimer();
    if (disposed || !playing) return;
    timerId = setTimeout(onTick, delayMs);
  }

  function stopInternal(notify = true): void {
    clearTimer();
    const changed = playing || mode !== 'idle' || dwellingAtEnd;
    playing = false;
    mode = 'idle';
    dwellingAtEnd = false;
    if (notify && changed && !disposed) {
      options.onStateChange();
    }
  }

  function onTick(): void {
    timerId = null;
    if (disposed || !playing || isBlocked()) {
      stopInternal(true);
      return;
    }

    if (mode === 'replay_history') {
      const branch = getActiveBranch(options.getSession());
      const maxIndex = branch.records.length - 1;
      if (maxIndex <= 0) {
        stopInternal(true);
        return;
      }

      const stepRes = advanceTimelineCursor(branch.cursorIndex, maxIndex, loop);
      dwellingAtEnd = false;

      if (stepRes.wrapped) {
        options.onNavigate(0);
        if (!playing || disposed) return;
        scheduleNext(tickMs);
        options.onStateChange();
        return;
      }

      if (stepRes.nextIndex !== branch.cursorIndex) {
        options.onNavigate(stepRes.nextIndex);
      }
      if (!playing || disposed) return;

      if (stepRes.shouldStop) {
        // Exact stop on the tick landing on the last record (zero dead tick!)
        stopInternal(true);
        return;
      }

      if (stepRes.reachedEnd && loop) {
        dwellingAtEnd = true;
        scheduleNext(dwellMs);
        options.onStateChange();
        return;
      }

      scheduleNext(tickMs);
      options.onStateChange();
      return;
    }

    if (mode === 'stream_live') {
      const curSession = options.getSession();
      const caps = getSessionCapabilities(curSession);
      if (!caps.canStepNext) {
        stopInternal(true);
        return;
      }

      const nextSession = options.onStepLive();
      if (!nextSession || !playing || disposed) {
        stopInternal(true);
        return;
      }

      const nextCaps = getSessionCapabilities(nextSession);
      const nextBranch = getActiveBranch(nextSession);

      if (!nextCaps.canStepNext) {
        if (loop && nextBranch.records.length > 1) {
          mode = 'replay_history';
          dwellingAtEnd = true;
          scheduleNext(dwellMs);
          options.onStateChange();
          return;
        }
        // Exact stop on the tick reaching capacity / EOS horizon
        stopInternal(true);
        return;
      }

      scheduleNext(tickMs);
      options.onStateChange();
    }
  }

  function canPlay(): boolean {
    if (disposed || isBlocked()) return false;
    if (playing) return true;
    const session = options.getSession();
    const branch = getActiveBranch(session);
    if (branch.records.length > 1) return true;
    return getSessionCapabilities(session).canStepNext;
  }

  function play(): boolean {
    if (disposed || playing || isBlocked()) return false;
    const session = options.getSession();
    const branch = getActiveBranch(session);

    if (branch.records.length > 1) {
      const maxIndex = branch.records.length - 1;
      const startIndex = resolvePlayStartIndex(branch.cursorIndex, maxIndex);
      playing = true;
      mode = 'replay_history';
      dwellingAtEnd = false;
      if (startIndex !== branch.cursorIndex) {
        options.onNavigate(startIndex);
      }
      if (!playing || disposed) return false;
      scheduleNext(tickMs);
      options.onStateChange();
      return true;
    }

    if (!getSessionCapabilities(session).canStepNext) {
      return false;
    }
    playing = true;
    mode = 'stream_live';
    dwellingAtEnd = false;
    scheduleNext(tickMs);
    options.onStateChange();
    return true;
  }

  function pause(): void {
    stopInternal(true);
  }

  function togglePlay(): boolean {
    if (playing) {
      pause();
      return false;
    }
    return play();
  }

  function setLoop(on: boolean): void {
    const nextLoop = Boolean(on);
    if (loop === nextLoop) return;
    loop = nextLoop;
    if (!loop && playing && dwellingAtEnd) {
      stopInternal(true);
      return;
    }
    if (!disposed) {
      options.onStateChange();
    }
  }

  function toggleLoop(): boolean {
    setLoop(!loop);
    return loop;
  }

  function getPlayButtonLabel(): TimelinePlayButtonLabel {
    const branch = getActiveBranch(options.getSession());
    return getTimelinePlayButtonLabel(playing, branch.cursorIndex, branch.records.length);
  }

  function dispose(): void {
    disposed = true;
    stopInternal(false);
  }

  return {
    play,
    pause,
    togglePlay,
    setLoop,
    toggleLoop,
    isPlaying: () => playing,
    isLooping: () => loop,
    isDwellingAtEnd: () => dwellingAtEnd,
    getMode: () => mode,
    canPlay,
    getPlayButtonLabel,
    dispose,
  };
}
