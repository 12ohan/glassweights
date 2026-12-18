import { afterEach, describe, expect, it, vi } from 'vitest';
import { LOOP_END_DWELL_MS } from '../src/shared/playback';
import {
  createTt209mSpatialApp,
  resolveTt209mInitialQueryState,
} from '../src/tt209m/app/spatialApp';
import { createTt209mTimelinePlayer } from '../src/tt209m/app/timelinePlayback';
import { loadTt209mTraces } from '../src/tt209m/dataLoader';
import { runMiniTrajectoryForArm } from '../src/tt209m/miniEngine';

// ============================================================================
// Lightweight HTML-Aware DOM + Window Harness for Real App Integration in Node
// ============================================================================

type EvListener = (ev: FakeEvent) => void;

class FakeEvent {
  readonly type: string;
  target: FakeElement | null = null;
  currentTarget: FakeElement | null = null;
  defaultPrevented = false;
  bubbles: boolean;
  cancelable: boolean;
  key?: string;

  constructor(type: string, init: { bubbles?: boolean; cancelable?: boolean; key?: string } = {}) {
    this.type = type;
    this.bubbles = init.bubbles ?? true;
    this.cancelable = init.cancelable ?? true;
    this.key = init.key;
  }

  preventDefault(): void {
    if (this.cancelable) this.defaultPrevented = true;
  }

  stopPropagation(): void {}
}

function camelFromDataAttr(name: string): string {
  return name.slice(5).replace(/-([a-z])/g, (_, ch: string) => ch.toUpperCase());
}

function dataAttrFromCamel(prop: string): string {
  return 'data-' + prop.replace(/[A-Z]/g, (ch) => '-' + ch.toLowerCase());
}

function unescapeAttr(v: string): string {
  return v
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&amp;/g, '&');
}

class FakeElement {
  readonly tagName: string;
  id = '';
  title = '';
  type = '';
  href = '';
  value = '';
  min = '';
  max = '';
  hidden = false;
  disabled = false;
  tabIndex = -1;
  scrollHeight = 120;
  scrollTop = 0;
  clientWidth = 600;
  clientHeight = 400;
  offsetWidth = 100;
  offsetHeight = 24;
  parentNode: FakeElement | null = null;
  readonly children: FakeElement[] = [];
  readonly childNodes: Array<FakeElement | string> = [];
  readonly style: Record<string, string> = {};
  readonly attrs = new Map<string, string>();
  readonly listeners = new Map<string, EvListener[]>();
  readonly options: FakeElement[] = [];
  private readonly _classes = new Set<string>();
  onscroll: (() => void) | null = null;

  readonly dataset: Record<string, string>;

  readonly classList = {
    add: (...names: string[]) => {
      for (const n of names) if (n) this._classes.add(n);
    },
    remove: (...names: string[]) => {
      for (const n of names) this._classes.delete(n);
    },
    contains: (name: string) => this._classes.has(name),
    toggle: (name: string, force?: boolean) => {
      if (force === undefined) {
        if (this._classes.has(name)) {
          this._classes.delete(name);
          return false;
        }
        this._classes.add(name);
        return true;
      }
      if (force) this._classes.add(name);
      else this._classes.delete(name);
      return force;
    },
  };

  constructor(tag: string) {
    this.tagName = tag.toUpperCase();
    this.dataset = new Proxy<Record<string, string>>(
      {},
      {
        get: (_target, prop: string) => {
          const val = this.attrs.get(dataAttrFromCamel(prop));
          return val;
        },
        set: (_target, prop: string, val: string) => {
          this.attrs.set(dataAttrFromCamel(prop), String(val));
          return true;
        },
      },
    );
  }

  get className(): string {
    return [...this._classes].join(' ');
  }

  set className(val: string) {
    this._classes.clear();
    for (const part of String(val).split(/\s+/)) {
      if (part) this._classes.add(part);
    }
  }

  get parentElement(): FakeElement | null {
    return this.parentNode;
  }

  get textContent(): string {
    return this.childNodes
      .map((n) => (typeof n === 'string' ? n : n.textContent))
      .join('');
  }

  set textContent(v: string) {
    this.children.length = 0;
    this.childNodes.length = 0;
    const str = String(v ?? '');
    if (str.length > 0) this.childNodes.push(str);
  }

  get innerHTML(): string {
    return this.textContent;
  }

  set innerHTML(html: string) {
    this.children.length = 0;
    this.childNodes.length = 0;
    parseHtmlInto(this, html);
  }

  insertAdjacentHTML(position: 'afterbegin' | 'beforeend', html: string): void {
    const frag = new FakeElement('div');
    parseHtmlInto(frag, html);
    if (position === 'afterbegin') {
      for (let i = frag.children.length - 1; i >= 0; i--) {
        const child = frag.children[i]!;
        child.parentNode = this;
        this.children.unshift(child);
        this.childNodes.unshift(child);
      }
    } else {
      for (const child of frag.children) {
        this.appendChild(child);
      }
    }
  }

  appendChild(child: FakeElement): FakeElement {
    if (child.parentNode) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    this.children.push(child);
    this.childNodes.push(child);
    return child;
  }

  appendText(text: string): void {
    if (text) this.childNodes.push(text);
  }

  append(...nodes: FakeElement[]): void {
    for (const n of nodes) this.appendChild(n);
  }

  removeChild(child: FakeElement): FakeElement {
    const idx = this.children.indexOf(child);
    if (idx >= 0) this.children.splice(idx, 1);
    const nIdx = this.childNodes.indexOf(child);
    if (nIdx >= 0) this.childNodes.splice(nIdx, 1);
    child.parentNode = null;
    return child;
  }

  remove(): void {
    if (this.parentNode) this.parentNode.removeChild(this);
  }

  add(opt: FakeElement): void {
    this.options.push(opt);
    this.appendChild(opt);
  }

  setAttribute(k: string, v: string): void {
    const key = k.toLowerCase();
    const val = String(v);
    this.attrs.set(key, val);
    if (key === 'id') this.id = val;
    else if (key === 'class') this.className = val;
    else if (key === 'value') this.value = val;
    else if (key === 'min') this.min = val;
    else if (key === 'max') this.max = val;
    else if (key === 'type') this.type = val;
    else if (key === 'disabled') this.disabled = true;
    else if (key === 'hidden') this.hidden = true;
  }

  getAttribute(k: string): string | null {
    return this.attrs.get(k.toLowerCase()) ?? null;
  }

  addEventListener(type: string, fn: EvListener): void {
    const arr = this.listeners.get(type) ?? [];
    arr.push(fn);
    this.listeners.set(type, arr);
  }

  removeEventListener(type: string, fn: EvListener): void {
    const arr = this.listeners.get(type);
    if (!arr) return;
    const idx = arr.indexOf(fn);
    if (idx >= 0) arr.splice(idx, 1);
  }

  dispatchEvent(ev: FakeEvent): boolean {
    if (!ev.target) ev.target = this;
    let cur: FakeElement | null = this;
    while (cur) {
      ev.currentTarget = cur;
      const list = cur.listeners.get(ev.type);
      if (list) {
        for (const fn of [...list]) fn(ev);
      }
      if (!ev.bubbles) break;
      cur = cur.parentNode;
    }
    return !ev.defaultPrevented;
  }

  click(): void {
    if (this.disabled) return;
    this.dispatchEvent(new FakeEvent('click', { bubbles: true, cancelable: true }));
  }

  contains(other: unknown): boolean {
    if (other === this) return true;
    for (const c of this.children) {
      if (c.contains(other)) return true;
    }
    return false;
  }

  focus(): void {
    (globalThis as unknown as { document: { activeElement: unknown } }).document.activeElement = this;
  }

  getBoundingClientRect() {
    return { x: 0, y: 0, left: 0, top: 0, right: 1000, bottom: 700, width: 1000, height: 700 };
  }

  getContext(): null {
    return null;
  }

  hasPointerCapture(): boolean {
    return false;
  }

  releasePointerCapture(): void {}

  matches(selector: string): boolean {
    for (const part of selector.split(',').map((s) => s.trim())) {
      if (matchesSimpleSelector(this, part)) return true;
    }
    return false;
  }

  closest<T extends FakeElement = FakeElement>(selector: string): T | null {
    let cur: FakeElement | null = this;
    while (cur) {
      if (cur.matches(selector)) return cur as T;
      cur = cur.parentNode;
    }
    return null;
  }

  querySelectorAll<T extends FakeElement = FakeElement>(selector: string): T[] {
    const out: T[] = [];
    const walk = (node: FakeElement): void => {
      for (const child of node.children) {
        if (child.matches(selector)) out.push(child as T);
        walk(child);
      }
    };
    walk(this);
    return out;
  }

  querySelector<T extends FakeElement = FakeElement>(selector: string): T | null {
    return this.querySelectorAll<T>(selector)[0] ?? null;
  }
}

function matchesSimpleSelector(el: FakeElement, sel: string): boolean {
  if (!sel) return false;
  // Support basic tag, .class, [attr], [attr="val"] combinations
  let rest = sel;
  const tagMatch = /^([a-zA-Z0-9_-]+)/.exec(rest);
  if (tagMatch) {
    if (el.tagName !== tagMatch[1]!.toUpperCase()) return false;
    rest = rest.slice(tagMatch[0].length);
  }
  while (rest.length > 0) {
    if (rest[0] === '.') {
      const m = /^\.([a-zA-Z0-9_-]+)/.exec(rest);
      if (!m || !el.classList.contains(m[1]!)) return false;
      rest = rest.slice(m[0].length);
    } else if (rest[0] === '[') {
      const m = /^\[([a-zA-Z0-9_-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\]]*)))?\]/.exec(rest);
      if (!m) return false;
      const attrName = m[1]!.toLowerCase();
      const expected = m[2] ?? m[3] ?? m[4];
      const actual = el.getAttribute(attrName);
      if (expected === undefined) {
        if (actual === null) return false;
      } else if (actual !== expected) {
        return false;
      }
      rest = rest.slice(m[0].length);
    } else {
      return false;
    }
  }
  return true;
}

const VOID_TAGS = new Set(['input', 'br', 'hr', 'img', 'meta', 'link']);

function parseHtmlInto(root: FakeElement, html: string): void {
  const stack: FakeElement[] = [root];
  const tokenRe = /<(\/?)([a-zA-Z0-9-]+)([^>]*?)(\/?)>|([^<]+)/g;
  let match: RegExpExecArray | null;
  while ((match = tokenRe.exec(html)) !== null) {
    if (match[5] !== undefined) {
      const text = unescapeAttr(match[5]);
      if (text.trim().length > 0) {
        stack[stack.length - 1]!.appendText(text);
      }
      continue;
    }
    const isClose = match[1] === '/';
    const tag = match[2]!.toLowerCase();
    const attrSrc = match[3] ?? '';
    const isSelfClosing = match[4] === '/' || VOID_TAGS.has(tag);

    if (isClose) {
      for (let i = stack.length - 1; i >= 1; i--) {
        if (stack[i]!.tagName === tag.toUpperCase()) {
          stack.length = i;
          break;
        }
      }
      continue;
    }

    const el = new FakeElement(tag);
    const attrRe = /([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
    let am: RegExpExecArray | null;
    while ((am = attrRe.exec(attrSrc)) !== null) {
      const name = am[1]!.toLowerCase();
      const val = unescapeAttr(am[2] ?? am[3] ?? am[4] ?? '');
      el.setAttribute(name, val);
      if (name.startsWith('data-')) {
        el.dataset[camelFromDataAttr(name)] = val;
      }
    }
    stack[stack.length - 1]!.appendChild(el);
    if (!isSelfClosing) {
      stack.push(el);
    }
  }
}

interface BrowserHarness {
  readonly host: FakeElement;
  readonly location: { pathname: string; search: string; hash: string };
  readonly replaceState: ReturnType<typeof vi.fn>;
  readonly dprListeners: Map<string, Set<() => void>>;
  readonly setDpr: (nextDpr: number) => void;
  readonly triggerDprChange: (nextDpr: number) => void;
  readonly rafCount: () => number;
  readonly cleanup: () => void;
}

function installBrowserHarness(initialSearch = '', initialDpr = 1): BrowserHarness {
  const prevWin = (globalThis as Record<string, unknown>).window;
  const prevDoc = (globalThis as Record<string, unknown>).document;
  const prevEl = (globalThis as Record<string, unknown>).HTMLElement;
  const prevElem = (globalThis as Record<string, unknown>).Element;
  const prevBtn = (globalThis as Record<string, unknown>).HTMLButtonElement;
  const prevOpt = (globalThis as Record<string, unknown>).Option;
  const prevRo = (globalThis as Record<string, unknown>).ResizeObserver;
  const prevCss = (globalThis as Record<string, unknown>).CSS;
  const prevRaf = (globalThis as Record<string, unknown>).requestAnimationFrame;
  const prevCancelRaf = (globalThis as Record<string, unknown>).cancelAnimationFrame;

  const body = new FakeElement('body');
  const host = new FakeElement('div');
  body.appendChild(host);

  const location = { pathname: '/tt209m/', search: initialSearch, hash: '' };
  const historyState = { origin: 'test' };
  const replaceState = vi.fn((_s: unknown, _t: string, url: string) => {
    const qIdx = url.indexOf('?');
    const hIdx = url.indexOf('#');
    location.search = qIdx === -1 ? '' : hIdx === -1 ? url.slice(qIdx) : url.slice(qIdx, hIdx);
    location.hash = hIdx === -1 ? '' : url.slice(hIdx);
  });

  const dprListeners = new Map<string, Set<() => void>>();
  const winListeners = new Map<string, Set<EvListener>>();
  let currentDpr = initialDpr;
  let rafCalls = 0;

  const win = {
    location,
    history: { state: historyState, replaceState },
    get devicePixelRatio() {
      return currentDpr;
    },
    innerWidth: 1440,
    innerHeight: 900,
    matchMedia: vi.fn((query: string) => {
      const set = dprListeners.get(query) ?? new Set<() => void>();
      dprListeners.set(query, set);
      return {
        media: query,
        matches: false,
        addEventListener: (_evt: string, fn: () => void) => set.add(fn),
        removeEventListener: (_evt: string, fn: () => void) => set.delete(fn),
      };
    }),
    addEventListener: (type: string, fn: EvListener) => {
      const set = winListeners.get(type) ?? new Set<EvListener>();
      set.add(fn);
      winListeners.set(type, set);
    },
    removeEventListener: (type: string, fn: EvListener) => {
      winListeners.get(type)?.delete(fn);
    },
  };

  const doc = {
    body,
    activeElement: null as unknown,
    createElement: (tag: string) => new FakeElement(tag),
    querySelector: (sel: string) => body.querySelector(sel),
    querySelectorAll: (sel: string) => body.querySelectorAll(sel),
    elementFromPoint: () => null,
    addEventListener: () => {},
    removeEventListener: () => {},
  };

  class FakeOption extends FakeElement {
    constructor(text?: string, value?: string) {
      super('option');
      this.textContent = text ?? '';
      this.value = value ?? text ?? '';
    }
  }

  class FakeResizeObserver {
    observe(): void {}
    disconnect(): void {}
  }

  (globalThis as Record<string, unknown>).window = win;
  (globalThis as Record<string, unknown>).document = doc;
  (globalThis as Record<string, unknown>).HTMLElement = FakeElement;
  (globalThis as Record<string, unknown>).Element = FakeElement;
  (globalThis as Record<string, unknown>).HTMLButtonElement = FakeElement;
  (globalThis as Record<string, unknown>).Option = FakeOption;
  (globalThis as Record<string, unknown>).ResizeObserver = FakeResizeObserver;
  (globalThis as Record<string, unknown>).CSS = { escape: (s: string) => s };
  (globalThis as Record<string, unknown>).requestAnimationFrame = (cb: () => void) => {
    rafCalls += 1;
    return setTimeout(cb, 16) as unknown as number;
  };
  (globalThis as Record<string, unknown>).cancelAnimationFrame = (id: number) => {
    clearTimeout(id as unknown as ReturnType<typeof setTimeout>);
  };

  return {
    host,
    location,
    replaceState,
    dprListeners,
    setDpr: (nextDpr: number) => {
      currentDpr = nextDpr;
    },
    triggerDprChange: (nextDpr: number) => {
      const prevQuery = `(resolution: ${currentDpr}dppx)`;
      currentDpr = nextDpr;
      const listeners = [...(dprListeners.get(prevQuery) ?? [])];
      for (const fn of listeners) fn();
    },
    rafCount: () => rafCalls,
    cleanup: () => {
      (globalThis as Record<string, unknown>).window = prevWin;
      (globalThis as Record<string, unknown>).document = prevDoc;
      (globalThis as Record<string, unknown>).HTMLElement = prevEl;
      (globalThis as Record<string, unknown>).Element = prevElem;
      (globalThis as Record<string, unknown>).HTMLButtonElement = prevBtn;
      (globalThis as Record<string, unknown>).Option = prevOpt;
      (globalThis as Record<string, unknown>).ResizeObserver = prevRo;
      (globalThis as Record<string, unknown>).CSS = prevCss;
      (globalThis as Record<string, unknown>).requestAnimationFrame = prevRaf;
      (globalThis as Record<string, unknown>).cancelAnimationFrame = prevCancelRaf;
    },
  };
}

// ============================================================================
// 1. PURE TIMELINE PLAYER & QUERY PARAM UNIT TESTS
// ============================================================================

describe('TT209M Timeline Playback Controller & URL Query Params', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('implements exact-arrival stop (zero dead tick), auto-rewind on Replay, opt-in Loop with 1500 ms dwell, and mid-dwell loop-off', () => {
    vi.useFakeTimers();
    let idx = 13;
    const changes: Array<{ idx: number; playing: boolean; label: string }> = [];

    const player = createTt209mTimelinePlayer({
      stepIntervalMs: 650,
      getIndex: () => idx,
      getMaxIndex: () => 15,
      setIndex: (next) => {
        idx = next;
      },
      onStateChange: () => {
        changes.push({ idx, playing: player.isPlaying(), label: player.getButtonLabel() });
      },
    });

    expect(player.isLooping()).toBe(false);
    expect(player.isPlaying()).toBe(false);
    expect(player.getButtonLabel()).toBe('▶ Play');

    // Play 13 -> 14 -> 15 (exact stop on 15, zero dead tick!)
    expect(player.play()).toBe(true);
    expect(player.isPlaying()).toBe(true);
    expect(player.getButtonLabel()).toBe('⏸ Pause');

    vi.advanceTimersByTime(650);
    expect(idx).toBe(14);
    expect(player.isPlaying()).toBe(true);

    vi.advanceTimersByTime(650);
    expect(idx).toBe(15);
    expect(player.isPlaying()).toBe(false);
    expect(player.getButtonLabel()).toBe('▶ Replay');
    expect(vi.getTimerCount()).toBe(0); // Zero dead tick!

    // Pressing Play at max (15) auto-rewinds 15 -> 0 immediately
    expect(player.play()).toBe(true);
    expect(idx).toBe(0);
    expect(player.isPlaying()).toBe(true);
    expect(player.getButtonLabel()).toBe('⏸ Pause');

    // Advance 1 step to 1, then enable opt-in Loop and jump to 14
    vi.advanceTimersByTime(650);
    expect(idx).toBe(1);
    expect(player.toggleLoop()).toBe(true);
    expect(player.isLooping()).toBe(true);

    idx = 14;
    vi.advanceTimersByTime(650);
    expect(idx).toBe(15);
    expect(player.isPlaying()).toBe(true);

    // Must dwell at 15 for full LOOP_END_DWELL_MS (1500 ms) before wrapping
    vi.advanceTimersByTime(LOOP_END_DWELL_MS - 1);
    expect(idx).toBe(15);
    vi.advanceTimersByTime(1);
    expect(idx).toBe(0);
    expect(player.isPlaying()).toBe(true);

    // Turning loop OFF while dwelling at 15 immediately stops playback
    idx = 14;
    vi.advanceTimersByTime(650);
    expect(idx).toBe(15);
    expect(player.isPlaying()).toBe(true);
    player.setLoop(false);
    expect(player.isPlaying()).toBe(false);
    expect(vi.getTimerCount()).toBe(0);

    player.dispose();
  });

  it('plays through real 40-step Live Mini trajectory and stops cleanly at step 39', () => {
    vi.useFakeTimers();
    const traj = runMiniTrajectoryForArm('arm3_dilution', 40, 9002);
    let stepIdx = 0;
    const player = createTt209mTimelinePlayer({
      stepIntervalMs: 320,
      getIndex: () => stepIdx,
      getMaxIndex: () => traj.steps.length - 1,
      setIndex: (next) => {
        stepIdx = next;
      },
    });

    player.play();
    for (let s = 1; s < 40; s++) {
      vi.advanceTimersByTime(320);
      expect(stepIdx).toBe(s);
    }
    expect(stepIdx).toBe(39);
    expect(player.isPlaying()).toBe(false);
    expect(player.getButtonLabel()).toBe('▶ Replay');
    expect(vi.getTimerCount()).toBe(0);

    // Replay rewinds 39 -> 0
    player.togglePlay();
    expect(stepIdx).toBe(0);
    expect(player.isPlaying()).toBe(true);
    player.dispose();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('parses and clamps ?view=&step= safely via resolveTt209mInitialQueryState', () => {
    expect(resolveTt209mInitialQueryState({}, '')).toEqual({
      viewId: 'macro',
      hadQuery: false,
    });
    expect(resolveTt209mInitialQueryState({}, '?view=repair&step=7')).toEqual({
      viewId: 'repair',
      e3aStep: 7,
      hadQuery: true,
    });
    expect(resolveTt209mInitialQueryState({}, '?view=samplers&step=12')).toEqual({
      viewId: 'samplers',
      samplerBlockIdx: 12,
      hadQuery: true,
    });
    // Clamps out-of-range steps cleanly to max 15
    expect(resolveTt209mInitialQueryState({}, '?view=repair&step=99')).toEqual({
      viewId: 'repair',
      e3aStep: 15,
      hadQuery: true,
    });
    // Ignores unknown views and non-integer steps
    expect(resolveTt209mInitialQueryState({}, '?view=unknown&step=abc')).toEqual({
      viewId: 'macro',
      hadQuery: true,
    });
    // Explicit mount option takes precedence over URL view
    expect(
      resolveTt209mInitialQueryState({ initialView: 'samplers' }, '?view=repair&step=9'),
    ).toEqual({
      viewId: 'samplers',
      samplerBlockIdx: 9,
      hadQuery: true,
    });
  });
});

// ============================================================================
// 2. FULL SPATIAL APP + DRAWER WIRING (PLAYBACK, LIVE MINI, DPR, DEEP-LINK)
// ============================================================================

describe('TT209M SpatialApp Playback, Live Mini Sandbox, DPR Watch & Deep-Linking Integration', () => {
  let harness: BrowserHarness | null = null;

  afterEach(() => {
    vi.useRealTimers();
    harness?.cleanup();
    harness = null;
  });

  it('boots from ?view=repair&step=14, plays View 5 & View 6 with exact-stop/rewind/loop/auto-pause, and syncs URL', async () => {
    await loadTt209mTraces(); // Pre-warm dynamic import cache before fake timers
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.useFakeTimers();
    harness = installBrowserHarness('?view=repair&step=14', 1);
    const app = createTt209mSpatialApp(harness.host as unknown as HTMLElement);
    try {
      // Flush cached traces.json promise
      await Promise.resolve();
      await Promise.resolve();

      expect(app.getSnapshot().viewId).toBe('repair');
      expect(app.getSnapshot().tracesLoaded).toBe(true);
      expect(app.getSnapshot().memoryTotalBytes).toBe(0); // Lazy boot preserved!
      expect(harness.location.search).toBe('?view=repair&step=14');

      const getBtn = (tid: string) =>
        harness!.host.querySelector(`[data-testid="${tid}"]`)!;

      // View 5: Play 14 -> 15 (exact stop, zero dead tick, Replay label)
      const e3aPlay = getBtn('tt209m-ctrl-e3a-play');
      const e3aLoop = getBtn('tt209m-ctrl-e3a-loop');
      const e3aSlider = getBtn('tt209m-ctrl-e3a-step');
      expect(e3aPlay.disabled).toBe(false);
      expect(e3aLoop.getAttribute('aria-pressed')).toBe('false');
      expect(e3aPlay.textContent).toBe('▶ Play');

      e3aPlay.click();
      expect(e3aPlay.textContent).toBe('⏸ Pause');
      vi.advanceTimersByTime(650);
      expect(e3aSlider.value).toBe('15');
      expect(harness.location.search).toBe('?view=repair&step=15');
      expect(e3aPlay.textContent).toBe('▶ Replay');
      expect(e3aPlay.getAttribute('aria-pressed')).toBe('false');

      // View 5: Pressing Replay auto-rewinds 15 -> 0
      e3aPlay.click();
      expect(e3aSlider.value).toBe('0');
      expect(harness.location.search).toBe('?view=repair&step=0');
      expect(e3aPlay.textContent).toBe('⏸ Pause');

      // View 5: Manual slider scrub auto-pauses playback
      e3aSlider.value = '6';
      e3aSlider.dispatchEvent(new FakeEvent('input', { bubbles: true }));
      expect(e3aPlay.textContent).toBe('▶ Play');
      expect(harness.location.search).toBe('?view=repair&step=6');

      // View 5: Opt-in Loop plays 14 -> 15 -> 1500 ms dwell -> 0
      e3aSlider.value = '14';
      e3aSlider.dispatchEvent(new FakeEvent('input', { bubbles: true }));
      e3aLoop.click();
      expect(e3aLoop.getAttribute('aria-pressed')).toBe('true');
      e3aPlay.click();
      vi.advanceTimersByTime(650);
      expect(e3aSlider.value).toBe('15');
      vi.advanceTimersByTime(LOOP_END_DWELL_MS - 1);
      expect(e3aSlider.value).toBe('15');
      vi.advanceTimersByTime(1);
      expect(e3aSlider.value).toBe('0');

      // Auto-pause on view switch to View 6 (Samplers)
      app.setView('samplers');
      expect(app.getSnapshot().viewId).toBe('samplers');
      expect(harness.location.search).toBe('?view=samplers&step=0');

      // View 6: Play -> scrub auto-pause -> tour entry auto-pause -> webglcontextlost auto-pause
      const smpPlay = getBtn('tt209m-ctrl-smp-play');
      const smpLoop = getBtn('tt209m-ctrl-smp-loop');
      const smpSlider = getBtn('tt209m-ctrl-smp-block');
      expect(smpLoop.getAttribute('aria-pressed')).toBe('false');
      expect(smpPlay.textContent).toBe('▶ Play');

      smpPlay.click();
      expect(smpPlay.textContent).toBe('⏸ Pause');
      vi.advanceTimersByTime(650);
      expect(smpSlider.value).toBe('1');
      expect(harness.location.search).toBe('?view=samplers&step=1');

      // Manual scrub auto-pauses View 6
      smpSlider.value = '14';
      smpSlider.dispatchEvent(new FakeEvent('input', { bubbles: true }));
      expect(smpPlay.textContent).toBe('▶ Play');
      expect(harness.location.search).toBe('?view=samplers&step=14');

      // Exact stop on 15 when !loop
      smpPlay.click();
      vi.advanceTimersByTime(650);
      expect(smpSlider.value).toBe('15');
      expect(smpPlay.textContent).toBe('▶ Replay');

      // Replay rewinds 15 -> 0, then webglcontextlost auto-pauses
      smpPlay.click();
      expect(smpSlider.value).toBe('0');
      expect(smpPlay.textContent).toBe('⏸ Pause');
      const canvas = getBtn('tt209m-webgl-canvas');
      canvas.dispatchEvent(new FakeEvent('webglcontextlost', { bubbles: false, cancelable: true }));
      expect(smpPlay.textContent).toBe('▶ Play');

      // Start playing again on View 6 after context restored -> tour entry auto-pauses
      canvas.dispatchEvent(new FakeEvent('webglcontextrestored', { bubbles: false }));
      getBtn('tt209m-ctrl-smp-play').click();
      expect(getBtn('tt209m-ctrl-smp-play').textContent).toBe('⏸ Pause');
      getBtn('tt209m-tour-toggle').click();
      expect(app.getSnapshot().tourActive).toBe(true);
      // Advance timers — View 6 playback must NOT resume or mutate tour state
      vi.advanceTimersByTime(5000);
      expect(app.getSnapshot().tourBeatIndex).toBe(0);
    } finally {
      app.destroy();
    }
  });

  it('runs Live Mini 32 & 40 step trajectories in the Research Drawer with playback and cleans up watchDevicePixelRatio on destroy', async () => {
    await loadTt209mTraces();
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.useFakeTimers();
    harness = installBrowserHarness('', 1);
    const app = createTt209mSpatialApp(harness.host as unknown as HTMLElement);
    try {
      await Promise.resolve();
      await Promise.resolve();

      // 1. Live DPR listener subscribed at 1dppx and re-subscribes on DPR transition
      expect(harness.dprListeners.get('(resolution: 1dppx)')?.size).toBe(1);
      harness.triggerDprChange(2);
      expect(harness.dprListeners.get('(resolution: 1dppx)')?.size).toBe(0);
      expect(harness.dprListeners.get('(resolution: 2dppx)')?.size).toBe(1);

      // 2. Lazy boot preserved: 0 B until Mini Sim T3 tab is opened
      expect(app.getSnapshot().memoryTotalBytes).toBe(0);
      const getBtn = (tid: string) =>
        harness!.host.querySelector(`[data-testid="${tid}"]`)!;

      getBtn('tt209m-drawer-toggle').click();
      getBtn('tt209m-drawer-tab-sim').click();
      expect(app.getSnapshot().memoryTotalBytes).toBe(960);
      expect(getBtn('tt209m-mini-steps-4').getAttribute('aria-pressed')).toBe('true');

      // 3. Select 32 steps, then 40 steps -> real multi-block trajectories, << 12 MiB
      getBtn('tt209m-mini-steps-32').click();
      expect(getBtn('tt209m-mini-trajectory-readout').textContent).toContain('Denoises: 32');
      expect(getBtn('tt209m-mini-trajectory-readout').textContent).toContain('Tower A commits: 7');

      getBtn('tt209m-mini-steps-40').click();
      expect(getBtn('tt209m-mini-trajectory-readout').textContent).toContain('Denoises: 40');
      expect(getBtn('tt209m-mini-trajectory-readout').textContent).toContain('Tower A commits: 9');
      expect(app.getSnapshot().memoryTotalBytes).toBeLessThan(4 * 1024);
      expect(app.getSnapshot().memoryWithin12MiB).toBe(true);

      // 4. Play trajectory from 0 -> advances -> scrub auto-pauses
      const miniPlay = getBtn('tt209m-mini-play');
      const miniSlider = getBtn('tt209m-mini-step-slider');
      expect(miniPlay.textContent).toBe('▶ Play');
      miniPlay.click();
      expect(miniPlay.textContent).toBe('⏸ Pause');
      vi.advanceTimersByTime(320 * 3);
      expect(miniSlider.value).toBe('3');
      expect(getBtn('tt209m-mini-trajectory-readout').textContent).toContain('B0');

      // Advance into block 1 (step 4)
      vi.advanceTimersByTime(320);
      expect(miniSlider.value).toBe('4');
      expect(getBtn('tt209m-mini-trajectory-readout').textContent).toContain('B1');

      // Manual scrubber drag auto-pauses
      miniSlider.value = '38';
      miniSlider.dispatchEvent(new FakeEvent('input', { bubbles: true }));
      expect(miniPlay.textContent).toBe('▶ Play');

      // Play 38 -> 39 stops on exact arrival with ▶ Replay
      miniPlay.click();
      vi.advanceTimersByTime(320);
      expect(miniSlider.value).toBe('39');
      expect(miniPlay.textContent).toBe('▶ Replay');

      // Switching top-bar arm + running MBE clears trajectory -> cursor MUST reset to 0 (1/40) and ▶ Play (not stale 40/40 ▶ Replay)
      getBtn('tt209m-arm-btn-arm1_rope').click();
      getBtn('tt209m-mini-run-mbe').click();
      expect(getBtn('tt209m-mini-step-slider').value).toBe('0');
      expect(getBtn('tt209m-mini-play').textContent).toBe('▶ Play');

      // Re-run 40-step trajectory, jump to 39, then Replay rewinds 39 -> 0, and destroy cleans up BOTH timers AND watchDevicePixelRatio!
      getBtn('tt209m-mini-steps-40').click();
      const s2 = getBtn('tt209m-mini-step-slider');
      s2.value = '39';
      s2.dispatchEvent(new FakeEvent('input', { bubbles: true }));
      expect(getBtn('tt209m-mini-play').textContent).toBe('▶ Replay');
      getBtn('tt209m-mini-play').click();
      expect(getBtn('tt209m-mini-step-slider').value).toBe('0');
    } finally {
      app.destroy();
    }
    expect(harness.dprListeners.get('(resolution: 2dppx)')?.size).toBe(0);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('disables View 6 playback & block slider while traces are pending/unavailable and enables once loaded', async () => {
    await loadTt209mTraces();
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.useFakeTimers();
    harness = installBrowserHarness('?view=samplers&step=3', 1);
    const app = createTt209mSpatialApp(harness.host as unknown as HTMLElement);
    try {
      const getBtn = (tid: string) =>
        harness!.host.querySelector(`[data-testid="${tid}"]`)!;

      // Immediately after boot (before traces promise resolves): traces === null -> controls disabled
      expect(app.getSnapshot().tracesLoaded).toBe(false);
      expect(getBtn('tt209m-ctrl-smp-play').disabled).toBe(true);
      expect(getBtn('tt209m-ctrl-smp-loop').disabled).toBe(true);
      expect(getBtn('tt209m-ctrl-smp-block').disabled).toBe(true);

      // Once traces settle -> controls enable cleanly
      await Promise.resolve();
      await Promise.resolve();
      expect(app.getSnapshot().tracesLoaded).toBe(true);
      expect(getBtn('tt209m-ctrl-smp-play').disabled).toBe(false);
      expect(getBtn('tt209m-ctrl-smp-loop').disabled).toBe(false);
      expect(getBtn('tt209m-ctrl-smp-block').disabled).toBe(false);
      expect(getBtn('tt209m-ctrl-smp-block').value).toBe('3');
    } finally {
      app.destroy();
    }
  });
});
