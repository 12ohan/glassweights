/**
 * Discrete Timeline Playback Controller for Small TwoTower 209M
 * (`src/tt209m/app/timelinePlayback.ts`).
 *
 * Wraps `src/shared/playback.ts` (`LOOP_END_DWELL_MS`, `resolvePlayStartIndex`,
 * `advanceTimelineCursor`) with deterministic timer lifecycle, exact arrival stop
 * (zero dead tick when `!loop`), opt-in looping with 1500 ms end dwell, and clean
 * disposal. Strictly zero DOM, zero WebGL, zero `Math.random()`.
 */

import {
  advanceTimelineCursor,
  LOOP_END_DWELL_MS,
  resolvePlayStartIndex,
} from '../../shared/playback';

export type Tt209mPlayButtonLabel = '▶ Play' | '▶ Replay' | '⏸ Pause';

export interface Tt209mTimelinePlayerOptions {
  readonly stepIntervalMs: number;
  readonly getIndex: () => number;
  readonly getMaxIndex: () => number;
  readonly setIndex: (nextIndex: number) => void;
  readonly onStateChange?: () => void;
  readonly canPlay?: () => boolean;
  readonly setTimeoutFn?: (cb: () => void, ms: number) => ReturnType<typeof setTimeout>;
  readonly clearTimeoutFn?: (id: ReturnType<typeof setTimeout>) => void;
}

export interface Tt209mTimelinePlayer {
  isPlaying(): boolean;
  isLooping(): boolean;
  getButtonLabel(): Tt209mPlayButtonLabel;
  play(): boolean;
  pause(opts?: { readonly silent?: boolean }): boolean;
  togglePlay(): boolean;
  setLoop(enabled: boolean): void;
  toggleLoop(): boolean;
  dispose(): void;
}

export function formatPlayButtonLabel(
  playing: boolean,
  curIndex: number,
  maxIndex: number,
): Tt209mPlayButtonLabel {
  if (playing) return '⏸ Pause';
  if (Number.isFinite(maxIndex) && maxIndex > 0 && curIndex >= maxIndex) {
    return '▶ Replay';
  }
  return '▶ Play';
}

export function createTt209mTimelinePlayer(
  opts: Tt209mTimelinePlayerOptions,
): Tt209mTimelinePlayer {
  const stepMs =
    Number.isFinite(opts.stepIntervalMs) && opts.stepIntervalMs > 0
      ? Math.trunc(opts.stepIntervalMs)
      : 600;
  const setTimer = opts.setTimeoutFn ?? ((cb: () => void, ms: number) => setTimeout(cb, ms));
  const clearTimer =
    opts.clearTimeoutFn ?? ((id: ReturnType<typeof setTimeout>) => clearTimeout(id));

  let playing = false;
  let loop = false; // Opt-in: always OFF by default
  let disposed = false;
  let timerId: ReturnType<typeof setTimeout> | null = null;

  const cancelPending = (): void => {
    if (timerId !== null) {
      clearTimer(timerId);
      timerId = null;
    }
  };

  const schedule = (delayMs: number): void => {
    cancelPending();
    if (disposed || !playing) return;
    timerId = setTimer(onTick, delayMs);
  };

  const onTick = (): void => {
    timerId = null;
    if (disposed || !playing) return;
    if (opts.canPlay && !opts.canPlay()) {
      playing = false;
      opts.onStateChange?.();
      return;
    }
    const maxIndex = opts.getMaxIndex();
    const curIndex = opts.getIndex();
    const result = advanceTimelineCursor(curIndex, maxIndex, loop);
    opts.setIndex(result.nextIndex);

    if (result.shouldStop) {
      playing = false;
      cancelPending();
      opts.onStateChange?.();
      return;
    }

    opts.onStateChange?.();
    if (playing && !disposed) {
      const nextDelay = result.reachedEnd && loop ? LOOP_END_DWELL_MS : stepMs;
      schedule(nextDelay);
    }
  };

  const play = (): boolean => {
    if (disposed || playing) return false;
    if (opts.canPlay && !opts.canPlay()) return false;
    const maxIndex = opts.getMaxIndex();
    if (!Number.isFinite(maxIndex) || maxIndex <= 0) return false;

    const curIndex = opts.getIndex();
    const startIndex = resolvePlayStartIndex(curIndex, maxIndex);
    playing = true;
    if (startIndex !== curIndex) {
      opts.setIndex(startIndex);
    }
    opts.onStateChange?.();
    if (playing && !disposed) {
      schedule(stepMs);
    }
    return true;
  };

  const pause = (pauseOpts?: { readonly silent?: boolean }): boolean => {
    cancelPending();
    if (!playing) return false;
    playing = false;
    if (!pauseOpts?.silent) {
      opts.onStateChange?.();
    }
    return true;
  };

  const setLoop = (enabled: boolean): void => {
    if (disposed) return;
    const next = Boolean(enabled);
    if (loop === next) return;
    loop = next;
    // If loop is turned OFF while dwelling at the end frame, stop immediately.
    if (playing && !loop && opts.getIndex() >= opts.getMaxIndex()) {
      cancelPending();
      playing = false;
    }
    opts.onStateChange?.();
  };

  return {
    isPlaying: () => playing,
    isLooping: () => loop,
    getButtonLabel: () => formatPlayButtonLabel(playing, opts.getIndex(), opts.getMaxIndex()),
    play,
    pause,
    togglePlay: () => {
      if (playing) {
        pause();
        return false;
      }
      return play();
    },
    setLoop,
    toggleLoop: () => {
      setLoop(!loop);
      return loop;
    },
    dispose: () => {
      disposed = true;
      cancelPending();
      playing = false;
    },
  };
}
