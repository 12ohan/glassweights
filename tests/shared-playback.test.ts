import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  advanceTimelineCursor,
  LOOP_END_DWELL_MS,
  readViewQueryParams,
  resolvePlayStartIndex,
  syncViewQueryParams,
  watchDevicePixelRatio,
} from '../src/shared/playback';

describe('src/shared/playback', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('exports LOOP_END_DWELL_MS = 1500', () => {
    expect(LOOP_END_DWELL_MS).toBe(1500);
  });

  describe('resolvePlayStartIndex', () => {
    it('preserves valid in-range integer indices and truncates fractional mid-range indices', () => {
      expect(resolvePlayStartIndex(0, 5)).toBe(0);
      expect(resolvePlayStartIndex(2, 5)).toBe(2);
      expect(resolvePlayStartIndex(4, 5)).toBe(4);
      expect(resolvePlayStartIndex(2.9, 5)).toBe(2);
    });

    it('auto-rewinds to 0 when at or beyond maxIndex', () => {
      expect(resolvePlayStartIndex(5, 5)).toBe(0);
      expect(resolvePlayStartIndex(9, 5)).toBe(0);
      expect(resolvePlayStartIndex(1, 1)).toBe(0);
    });

    it('handles negative, -0, and non-finite curIndex or maxIndex safely', () => {
      expect(Object.is(resolvePlayStartIndex(-0, 5), 0)).toBe(true);
      expect(resolvePlayStartIndex(-1, 5)).toBe(0);
      expect(resolvePlayStartIndex(Number.NaN, 5)).toBe(0);
      expect(resolvePlayStartIndex(Number.POSITIVE_INFINITY, 5)).toBe(0);
      expect(resolvePlayStartIndex(Number.NEGATIVE_INFINITY, 5)).toBe(0);
      expect(resolvePlayStartIndex(2, 0)).toBe(0);
      expect(resolvePlayStartIndex(2, -3)).toBe(0);
      expect(resolvePlayStartIndex(0.2, 0.5)).toBe(0);
      expect(resolvePlayStartIndex(2, Number.NaN)).toBe(0);
      expect(resolvePlayStartIndex(2, Number.POSITIVE_INFINITY)).toBe(0);
    });
  });

  describe('advanceTimelineCursor', () => {
    it('advances linearly and stops on the exact tick landing on maxIndex when !loop', () => {
      expect(advanceTimelineCursor(0, 3, false)).toEqual({
        nextIndex: 1,
        reachedEnd: false,
        shouldStop: false,
        wrapped: false,
      });
      expect(advanceTimelineCursor(1, 3, false)).toEqual({
        nextIndex: 2,
        reachedEnd: false,
        shouldStop: false,
        wrapped: false,
      });
      expect(advanceTimelineCursor(2, 3, false)).toEqual({
        nextIndex: 3,
        reachedEnd: true,
        shouldStop: true,
        wrapped: false,
      });
      // Already at or beyond end stays stopped at maxIndex
      expect(advanceTimelineCursor(3, 3, false)).toEqual({
        nextIndex: 3,
        reachedEnd: true,
        shouldStop: true,
        wrapped: false,
      });
      expect(advanceTimelineCursor(7, 3, false)).toEqual({
        nextIndex: 3,
        reachedEnd: true,
        shouldStop: true,
        wrapped: false,
      });
    });

    it('signals reachedEnd without stopping on maxIndex and wraps to 0 on the next tick when loop is true', () => {
      expect(advanceTimelineCursor(1, 3, true)).toEqual({
        nextIndex: 2,
        reachedEnd: false,
        shouldStop: false,
        wrapped: false,
      });
      expect(advanceTimelineCursor(2, 3, true)).toEqual({
        nextIndex: 3,
        reachedEnd: true,
        shouldStop: false,
        wrapped: false,
      });
      expect(advanceTimelineCursor(3, 3, true)).toEqual({
        nextIndex: 0,
        reachedEnd: false,
        shouldStop: false,
        wrapped: true,
      });
      expect(advanceTimelineCursor(9, 3, true)).toEqual({
        nextIndex: 0,
        reachedEnd: false,
        shouldStop: false,
        wrapped: true,
      });
    });

    it('handles single-frame (maxIndex <= 0) and non-finite/negative cursors safely', () => {
      for (const maxIndex of [0, -2, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(advanceTimelineCursor(0, maxIndex, false)).toEqual({
          nextIndex: 0,
          reachedEnd: true,
          shouldStop: true,
          wrapped: false,
        });
        expect(advanceTimelineCursor(0, maxIndex, true)).toEqual({
          nextIndex: 0,
          reachedEnd: true,
          shouldStop: true,
          wrapped: false,
        });
      }
      expect(advanceTimelineCursor(Number.NaN, 4, false)).toEqual({
        nextIndex: 1,
        reachedEnd: false,
        shouldStop: false,
        wrapped: false,
      });
      expect(advanceTimelineCursor(-3, 4, false)).toEqual({
        nextIndex: 1,
        reachedEnd: false,
        shouldStop: false,
        wrapped: false,
      });
      expect(advanceTimelineCursor(1.8, 2, false)).toEqual({
        nextIndex: 2,
        reachedEnd: true,
        shouldStop: true,
        wrapped: false,
      });
    });
  });

  describe('readViewQueryParams', () => {
    it('parses valid view and non-negative integer step with or without leading ?', () => {
      expect(readViewQueryParams('?view=gqa&step=4')).toEqual({ view: 'gqa', step: 4 });
      expect(readViewQueryParams('view=macro&step=0')).toEqual({ view: 'macro', step: 0 });
      expect(readViewQueryParams('?foo=bar&view=moe&step=12&baz=1')).toEqual({ view: 'moe', step: 12 });
      expect(readViewQueryParams('?view=%20mamba%20')).toEqual({ view: 'mamba', step: null });
    });

    it('rejects negative, fractional, non-numeric, empty, or unsafe step values', () => {
      expect(readViewQueryParams('?view=gqa&step=-1')).toEqual({ view: 'gqa', step: null });
      expect(readViewQueryParams('?view=gqa&step=1.5')).toEqual({ view: 'gqa', step: null });
      expect(readViewQueryParams('?view=gqa&step=3px')).toEqual({ view: 'gqa', step: null });
      expect(readViewQueryParams('?view=gqa&step=NaN')).toEqual({ view: 'gqa', step: null });
      expect(readViewQueryParams('?view=gqa&step=Infinity')).toEqual({ view: 'gqa', step: null });
      expect(readViewQueryParams('?view=gqa&step=')).toEqual({ view: 'gqa', step: null });
      expect(readViewQueryParams('?view=gqa&step=999999999999999999999999')).toEqual({ view: 'gqa', step: null });
      expect(readViewQueryParams('?view=%20%20&step=2')).toEqual({ view: null, step: 2 });
      expect(readViewQueryParams('')).toEqual({ view: null, step: null });
    });

    it('defaults to window.location.search in browsers and returns nulls in SSR', () => {
      vi.stubGlobal('window', undefined);
      expect(readViewQueryParams()).toEqual({ view: null, step: null });

      vi.stubGlobal('window', { location: { search: '?view=steering&step=7' } });
      expect(readViewQueryParams()).toEqual({ view: 'steering', step: 7 });
    });
  });

  describe('syncViewQueryParams', () => {
    function makeBrowserStub(initialSearch: string, hash = '#panel', pathname = '/sigma/') {
      const location = { pathname, search: initialSearch, hash };
      const state = { marker: 42 };
      const replaceState = vi.fn((_s: unknown, _t: string, url: string) => {
        const qIdx = url.indexOf('?');
        const hIdx = url.indexOf('#');
        location.search =
          qIdx === -1 ? '' : hIdx === -1 ? url.slice(qIdx) : url.slice(qIdx, hIdx);
        location.hash = hIdx === -1 ? '' : url.slice(hIdx);
      });
      const history = { state, replaceState };
      vi.stubGlobal('window', { location, history });
      return { location, history, replaceState, state };
    }

    it('updates view and step without clobbering unrelated params, hash, or history.state', () => {
      const { replaceState, state } = makeBrowserStub('?foo=bar&debug=1', '#inspect', '/dory/');
      syncViewQueryParams('hypersphere', 3);
      expect(replaceState).toHaveBeenCalledTimes(1);
      expect(replaceState).toHaveBeenCalledWith(state, '', '/dory/?foo=bar&debug=1&view=hypersphere&step=3#inspect');

      // Calling again with identical values is a no-op
      syncViewQueryParams('hypersphere', 3);
      expect(replaceState).toHaveBeenCalledTimes(1);

      // Clearing step removes only step and preserves view + unrelated params + hash
      syncViewQueryParams('hypersphere', null);
      expect(replaceState).toHaveBeenCalledTimes(2);
      expect(replaceState).toHaveBeenLastCalledWith(state, '', '/dory/?foo=bar&debug=1&view=hypersphere#inspect');

      // Non-finite or negative steps also omit step cleanly
      syncViewQueryParams('macro', Number.NaN);
      expect(replaceState).toHaveBeenLastCalledWith(state, '', '/dory/?foo=bar&debug=1&view=macro#inspect');
      syncViewQueryParams('macro', -2);
      expect(replaceState).toHaveBeenCalledTimes(3); // unchanged -> no-op
    });

    it('is a safe no-op in non-browser environments or when replaceState throws', () => {
      vi.stubGlobal('window', undefined);
      expect(() => syncViewQueryParams('macro', 0)).not.toThrow();

      vi.stubGlobal('window', {
        location: { pathname: '/', search: '', hash: '' },
        history: {
          state: null,
          replaceState: () => {
            throw new Error('SecurityError');
          },
        },
      });
      expect(() => syncViewQueryParams('macro', 1)).not.toThrow();
    });
  });

  describe('watchDevicePixelRatio', () => {
    it('tracks live DPR changes, re-subscribes on each transition, and disposes cleanly', () => {
      const queries: string[] = [];
      const listeners = new Map<string, Set<() => void>>();
      const win = {
        devicePixelRatio: 1,
        matchMedia: vi.fn((query: string) => {
          queries.push(query);
          const set = new Set<() => void>();
          listeners.set(query, set);
          return {
            media: query,
            matches: true,
            addEventListener: (_evt: string, fn: () => void) => set.add(fn),
            removeEventListener: (_evt: string, fn: () => void) => set.delete(fn),
          };
        }),
      };
      vi.stubGlobal('window', win);

      const onChange = vi.fn();
      const dispose = watchDevicePixelRatio(onChange);
      expect(queries).toEqual(['(resolution: 1dppx)']);
      expect(listeners.get('(resolution: 1dppx)')!.size).toBe(1);

      // Simulate move from 1x display to 2x Retina display
      win.devicePixelRatio = 2;
      for (const fn of [...listeners.get('(resolution: 1dppx)')!]) fn();
      expect(onChange).toHaveBeenCalledTimes(1);
      expect(listeners.get('(resolution: 1dppx)')!.size).toBe(0);
      expect(queries).toEqual(['(resolution: 1dppx)', '(resolution: 2dppx)']);
      expect(listeners.get('(resolution: 2dppx)')!.size).toBe(1);

      // Second transition 2x -> 1.5x
      win.devicePixelRatio = 1.5;
      for (const fn of [...listeners.get('(resolution: 2dppx)')!]) fn();
      expect(onChange).toHaveBeenCalledTimes(2);
      expect(listeners.get('(resolution: 2dppx)')!.size).toBe(0);
      expect(queries).toEqual(['(resolution: 1dppx)', '(resolution: 2dppx)', '(resolution: 1.5dppx)']);
      expect(listeners.get('(resolution: 1.5dppx)')!.size).toBe(1);

      // Dispose detaches cleanly and is idempotent
      dispose();
      dispose();
      expect(listeners.get('(resolution: 1.5dppx)')!.size).toBe(0);
    });

    it('supports legacy addListener/removeListener and is safe when matchMedia is unavailable', () => {
      vi.stubGlobal('window', undefined);
      expect(() => watchDevicePixelRatio(() => {})()).not.toThrow();

      vi.stubGlobal('window', { devicePixelRatio: 2 });
      expect(() => watchDevicePixelRatio(() => {})()).not.toThrow();

      const legacySet = new Set<() => void>();
      vi.stubGlobal('window', {
        devicePixelRatio: 2,
        matchMedia: () => ({
          addListener: (fn: () => void) => legacySet.add(fn),
          removeListener: (fn: () => void) => legacySet.delete(fn),
        }),
      });
      const onChange = vi.fn();
      const dispose = watchDevicePixelRatio(onChange);
      expect(legacySet.size).toBe(1);
      for (const fn of [...legacySet]) fn();
      expect(onChange).toHaveBeenCalledTimes(1);
      dispose();
      expect(legacySet.size).toBe(0);
    });
  });
});
