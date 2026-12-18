/**
 * Shared Playback, URL View-Query & DPR-Watch Helpers (`src/shared/playback.ts`)
 *
 * Strictly zero dependencies and SSR/jsdom-safe — reusable across all MPA visualizers.
 */

export const LOOP_END_DWELL_MS = 1500;

export interface TimelineAdvanceResult {
  nextIndex: number;
  reachedEnd: boolean;
  shouldStop: boolean;
  wrapped: boolean;
}

/** Resolve starting timeline index on Play press (auto-rewinds to 0 when at or beyond end). */
export function resolvePlayStartIndex(curIndex: number, maxIndex: number): number {
  if (!Number.isFinite(maxIndex) || maxIndex <= 0) return 0;
  const max = Math.trunc(maxIndex);
  if (max <= 0 || !Number.isFinite(curIndex) || curIndex < 0 || curIndex >= max) return 0;
  return Math.trunc(curIndex) || 0;
}

/** Advance a discrete timeline cursor by one tick with exact non-loop stop and loop wrap semantics. */
export function advanceTimelineCursor(
  curIndex: number,
  maxIndex: number,
  loop: boolean,
): TimelineAdvanceResult {
  const max = Number.isFinite(maxIndex) ? Math.trunc(maxIndex) : 0;
  if (max <= 0) {
    return { nextIndex: 0, reachedEnd: true, shouldStop: true, wrapped: false };
  }
  const cur = !Number.isFinite(curIndex) || curIndex < 0 ? 0 : Math.trunc(curIndex);
  if (cur >= max) {
    return loop
      ? { nextIndex: 0, reachedEnd: false, shouldStop: false, wrapped: true }
      : { nextIndex: max, reachedEnd: true, shouldStop: true, wrapped: false };
  }
  const nextIndex = cur + 1;
  const reachedEnd = nextIndex >= max;
  return { nextIndex, reachedEnd, shouldStop: reachedEnd && !loop, wrapped: false };
}

/** Parse `?view=...&step=...` safely (returns non-negative safe integer for `step`). */
export function readViewQueryParams(search?: string): { view: string | null; step: number | null } {
  const raw =
    search !== undefined
      ? search
      : typeof window !== 'undefined' && window.location
        ? window.location.search
        : '';
  const params = new URLSearchParams(raw);
  const rawView = params.get('view')?.trim();
  const view = rawView ? rawView : null;

  let step: number | null = null;
  const rawStep = params.get('step')?.trim();
  if (rawStep && /^\d+$/.test(rawStep)) {
    const parsed = Number(rawStep);
    if (Number.isSafeInteger(parsed)) step = parsed;
  }
  return { view, step };
}

/**
 * Update `?view=` and optional `&step=` via `window.history.replaceState` without
 * clobbering unrelated query parameters or hash; no-op when unchanged or non-browser.
 */
export function syncViewQueryParams(view: string, step?: number | null): void {
  if (typeof window === 'undefined' || !window.location || !window.history?.replaceState) return;
  const params = new URLSearchParams(window.location.search);
  const trimmedView = view.trim();
  if (trimmedView) params.set('view', trimmedView);
  else params.delete('view');

  if (typeof step === 'number' && Number.isFinite(step) && step >= 0) {
    const intStep = Math.trunc(step);
    if (Number.isSafeInteger(intStep)) params.set('step', String(intStep));
    else params.delete('step');
  } else {
    params.delete('step');
  }

  const qs = params.toString();
  const nextSearch = qs ? `?${qs}` : '';
  if (nextSearch === window.location.search) return;
  const nextUrl = `${window.location.pathname}${nextSearch}${window.location.hash}`;
  try {
    window.history.replaceState(window.history.state, '', nextUrl);
  } catch {
    // Ignore restricted origins (e.g. opaque/sandboxed frames).
  }
}

/**
 * Subscribe to live `devicePixelRatio` changes via `window.matchMedia('(resolution: <dpr>dppx)')`,
 * re-subscribing after every DPR transition. Returns an idempotent dispose function.
 */
export function watchDevicePixelRatio(onChange: () => void): () => void {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return () => {};
  }
  let mql: MediaQueryList | null = null;
  let disposed = false;

  const detach = () => {
    if (!mql) return;
    if (typeof mql.removeEventListener === 'function') {
      mql.removeEventListener('change', handleChange);
    } else if (typeof mql.removeListener === 'function') {
      mql.removeListener(handleChange);
    }
    mql = null;
  };

  const subscribe = () => {
    detach();
    if (disposed) return;
    const dpr =
      Number.isFinite(window.devicePixelRatio) && window.devicePixelRatio > 0
        ? window.devicePixelRatio
        : 1;
    const next = window.matchMedia(`(resolution: ${dpr}dppx)`);
    if (!next) return;
    mql = next;
    if (typeof mql.addEventListener === 'function') {
      mql.addEventListener('change', handleChange);
    } else if (typeof mql.addListener === 'function') {
      mql.addListener(handleChange);
    }
  };

  const handleChange = () => {
    if (disposed) return;
    subscribe();
    onChange();
  };

  subscribe();

  return () => {
    disposed = true;
    detach();
  };
}
