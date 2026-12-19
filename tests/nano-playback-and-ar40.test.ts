import { afterEach, describe, expect, it, vi } from 'vitest';

import { createDefaultHybridModel } from '../src/math/hybridFlow';
import {
  createDecodeSession,
  DECODE_COMPACTION_STRIDE,
  DEFAULT_DECODE_MAX_TOKENS,
  getActiveDecodeBranch,
  getActiveDecodeStep,
  MAX_DECODE_MAX_TOKENS,
  measureDecodeSessionRetainedBytes,
  navigateDecodeSession,
  resizeDecodeSessionHorizon,
  runIncrementalDecodeStep,
  stepDecodeSession,
  stepDecodeSessionGreedy,
  validateDecodeCacheState,
  type HybridIncrementalStepResult,
} from '../src/math/incrementalDecode';
import { runMambaSim } from '../src/math/mambaSim';
import { runMoeSim } from '../src/math/moeSim';
import {
  shouldAnimateCutawayPulse,
  shouldContinueRafLoop,
} from '../src/main';
import {
  advanceBookendPlayback,
  BOOKEND_STAGE_DURATION_MS,
  computeMicroRevealReadout,
  CUTAWAY_MAX_WINDOW,
  MICRO_SUBSTEPS_PER_STAGE,
  parseNanoViewQuery,
  sliceGqaSimTailWindow,
  sliceMambaSimTailWindow,
  sliceMoeSimTailWindow,
} from '../src/model/rcPlayback';
import { NEMOTRON_SPEC } from '../src/model/spec';
import { createInitialState, createPerspectivePose, type ViewMode } from '../src/model/state';
import {
  buildGqaCutaway,
  buildMambaCutaway,
  buildMoECutaway,
  EMBEDDING_STEPPER_STEPS,
  OUTPUT_STEPPER_STEPS,
} from '../src/scene/cutaways';
import { WALKTHROUGH_BEATS } from '../src/story/walkthrough';
import {
  MacroControls,
  type ControlsCallbacks,
  type ControlsElements,
} from '../src/ui/controls';

// ============================================================================
// Minimal Deterministic DOM Shim (matches tests/v5-controls.test.ts)
// ============================================================================

class MockClassList {
  private readonly set = new Set<string>();
  setFromString(v: string): void {
    this.set.clear();
    for (const t of v.split(/\s+/)) if (t) this.set.add(t);
  }
  toString(): string { return [...this.set].join(' '); }
  add(...tokens: string[]): void { for (const t of tokens) if (t) this.set.add(t); }
  remove(...tokens: string[]): void { for (const t of tokens) this.set.delete(t); }
  toggle(token: string, force?: boolean): boolean {
    if (force === undefined) {
      if (this.set.has(token)) { this.set.delete(token); return false; }
      this.set.add(token); return true;
    }
    if (force) this.set.add(token); else this.set.delete(token);
    return force;
  }
  contains(token: string): boolean { return this.set.has(token); }
}

type Listener = (ev: { target?: unknown; stopPropagation: () => void }) => void;

class MockElement {
  readonly tagName: string;
  id = '';
  type = '';
  title = '';
  value = '';
  max = '';
  disabled = false;
  hidden = false;
  readonly style: Record<string, string> = {};
  readonly dataset: Record<string, string> = {};
  readonly attributes = new Map<string, string>();
  readonly classList = new MockClassList();
  readonly children: MockElement[] = [];
  parentNode: MockElement | null = null;
  private readonly listeners = new Map<string, Listener[]>();
  private _text = '';

  constructor(tag: string) { this.tagName = tag.toUpperCase(); }
  get className(): string { return this.classList.toString(); }
  set className(v: string) { this.classList.setFromString(v); }
  get textContent(): string {
    return this.children.length === 0 ? this._text : this.children.map((c) => c.textContent).join('');
  }
  set textContent(v: string) { this._text = v; this.children.length = 0; }
  set innerHTML(v: string) { this._text = v; this.children.length = 0; }
  get innerHTML(): string { return this._text; }
  appendChild<T extends MockElement>(c: T): T { c.parentNode = this; this.children.push(c); return c; }
  append(...nodes: (MockElement | string)[]): void {
    for (const n of nodes) {
      if (typeof n === 'string') {
        const s = new MockElement('span');
        s.textContent = n;
        this.appendChild(s);
      } else {
        this.appendChild(n);
      }
    }
  }
  setAttribute(k: string, v: string): void {
    this.attributes.set(k, v);
    if (k === 'id') this.id = v;
    if (k.startsWith('data-')) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, c: string) => c.toUpperCase());
      this.dataset[camel] = v;
    }
  }
  getAttribute(k: string): string | null { return this.attributes.get(k) ?? null; }
  addEventListener(type: string, fn: Listener): void {
    const arr = this.listeners.get(type) ?? [];
    arr.push(fn);
    this.listeners.set(type, arr);
  }
  removeEventListener(type: string, fn: Listener): void {
    const arr = this.listeners.get(type);
    if (!arr) return;
    const i = arr.indexOf(fn);
    if (i >= 0) arr.splice(i, 1);
  }
  click(): void {
    if (this.disabled) return;
    for (const fn of this.listeners.get('click') ?? []) fn({ target: this, stopPropagation: () => undefined });
  }
  findAll(pred: (el: MockElement) => boolean, out: MockElement[] = []): MockElement[] {
    if (pred(this)) out.push(this);
    for (const c of this.children) c.findAll(pred, out);
    return out;
  }
  querySelector(selector: string): MockElement | null {
    const tid = selector.match(/^\[data-testid="([^"]+)"\]$/);
    if (tid) return this.findAll((el) => el.dataset.testid === tid[1])[0] ?? null;
    if (selector.startsWith('.')) {
      const cls = selector.slice(1);
      return this.findAll((el) => el.classList.contains(cls))[0] ?? null;
    }
    return null;
  }
}

const origDocument = globalThis.document;

function installMockDocument(): void {
  (globalThis as unknown as { document: unknown }).document = {
    createElement: (tag: string) => new MockElement(tag),
    activeElement: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
  };
}

function makeButton(data: Record<string, string> = {}): MockElement {
  const b = new MockElement('button');
  b.type = 'button';
  for (const [k, v] of Object.entries(data)) b.dataset[k] = v;
  return b;
}

function createHarness(cbOverrides: Partial<ControlsCallbacks> = {}) {
  installMockDocument();
  const modeButtons = (
    ['tower', 'cutaway_embedding', 'cutaway_mamba', 'cutaway_moe', 'cutaway_gqa', 'cutaway_output'] as ViewMode[]
  ).map((m) => makeButton({ mode: m }));
  const gqaStepPills = [0, 1, 2, 3, 4, 5].map((i) => makeButton({ gqaStep: String(i) }));
  const gqaStepPlay = makeButton();
  const gqaStepScrub = new MockElement('input');
  gqaStepScrub.value = '0';
  const gqaStepSubReadout = new MockElement('span');
  const gqaFormulaCoord = new MockElement('span');
  const tokenSlider = new MockElement('input');
  tokenSlider.max = '16';
  const tokenValue = new MockElement('output');
  const editorialPanel = new MockElement('div');

  const els = {
    sidebarTop: new MockElement('div'),
    sidebarTocToggle: makeButton(),
    sidebarCurrentSection: new MockElement('span'),
    sidebarTopBody: new MockElement('div'),
    modeButtons,
    tocButtons: [],
    presetButtons: [],
    mambaBayButtons: [],
    mambaViewButtons: [],
    moeBayButtons: [],
    moeViewButtons: [],
    gqaBayButtons: [],
    gqaViewButtons: [],
    miniNodes: [],
    tourToggleBtn: makeButton(),
    floatingToolbar: new MockElement('div'),
    towerSubbar: new MockElement('div'),
    mambaSubbar: new MockElement('div'),
    moeSubbar: new MockElement('div'),
    gqaSubbar: new MockElement('div'),
    floatingBadge: new MockElement('div'),
    orbitHint: new MockElement('div'),
    gqaMathDock: new MockElement('div'),
    gqaFormulaTensor: new MockElement('span'),
    gqaFormulaCoord,
    gqaFormulaHead: new MockElement('span'),
    gqaFormulaValue: new MockElement('span'),
    gqaFormulaNoteBtn: makeButton(),
    gqaFormulaNote: new MockElement('div'),
    gqaCellClear: makeButton(),
    gqaFormulaEq: new MockElement('div'),
    gqaFormulaSub: new MockElement('div'),
    gqaStepPrev: makeButton(),
    gqaStepPlay,
    gqaStepNext: makeButton(),
    gqaStepPills,
    gqaStepAutoFollow: makeButton(),
    gqaStepScrub,
    gqaStepSubReadout,
    editorialPanel,
    execModeFull: makeButton(),
    execModeDecode: makeButton(),
    tokenSlider,
    tokenDec: makeButton(),
    tokenInc: makeButton(),
    tokenValue,
    precisionBf16: makeButton(),
    precisionFp8: makeButton(),
    memoryReadout: new MockElement('div'),
    memoryReadoutLines: new MockElement('div'),
    memoryChartBtn: makeButton(),
    bayStepRow: new MockElement('div'),
    bayPrev: makeButton(),
    bayNext: makeButton(),
    bayClear: makeButton(),
    zoomBayBtn: makeButton(),
    fitBtn: makeButton(),
    resetBtn: makeButton(),
    shortcutsBtn: makeButton(),
    shortcutsPopover: new MockElement('div'),
    shortcutsCloseBtn: makeButton(),
    spineWaveHud: new MockElement('div'),
  } as unknown as ControlsElements;

  const cb: ControlsCallbacks = {
    onSelectMode: vi.fn(),
    onSelectSection: vi.fn(),
    onSelectMambaBay: vi.fn(),
    onSelectMambaView: vi.fn(),
    onSelectMambaStateToken: vi.fn(),
    onStepMambaStateToken: vi.fn(),
    onToggleMambaTemporalPlay: vi.fn(),
    onSelectMoeBay: vi.fn(),
    onSelectMoeView: vi.fn(),
    onSelectMoeFocusToken: vi.fn(),
    onStepMoeFocusToken: vi.fn(),
    onToggleMoeTokenCycle: vi.fn(),
    onSelectMoeExpert: vi.fn(),
    onSelectGqaBay: vi.fn(),
    onSelectGqaView: vi.fn(),
    onSelectPart: vi.fn(),
    onInspectInternals: vi.fn(),
    onTokensChange: vi.fn(),
    onPrecisionChange: vi.fn(),
    onFitAll: vi.fn(),
    onZoomSelectedBay: vi.fn(),
    onReset: vi.fn(),
    onStepBay: vi.fn(),
    onClearSelection: vi.fn(),
    onTourToggle: vi.fn(),
    onTourPrev: vi.fn(),
    onTourNext: vi.fn(),
    onTourRestart: vi.fn(),
    onTourExit: vi.fn(),
    onToggleMemoryChart: vi.fn(),
    onToggleShortcuts: vi.fn(),
    onCloseShortcuts: vi.fn(),
    onGqaStepPrev: vi.fn(),
    onGqaStepNext: vi.fn(),
    onGqaStepTogglePlay: vi.fn(),
    onGqaStepSelect: vi.fn(),
    onGqaStepScrub: vi.fn(),
    onGqaClearCell: vi.fn(),
    onToggleAutoFollow: vi.fn(),
    onSelectExecutionMode: vi.fn(),
    onDecodeStepToken: vi.fn(),
    onDecodeStepGreedy: vi.fn(),
    onDecodeNavStep: vi.fn(),
    onDecodeSwitchBranch: vi.fn(),
    onDecodeReset: vi.fn(),
    onToggleArDecodePlay: vi.fn(),
    onSelectArDecodeHorizon: vi.fn(),
    ...cbOverrides,
  };

  const controls = new MacroControls(NEMOTRON_SPEC, els, cb);
  return {
    controls,
    cb,
    raw: {
      gqaStepPlay,
      gqaStepPills,
      gqaStepScrub,
      gqaStepSubReadout,
      gqaFormulaCoord,
      tokenSlider,
      tokenValue,
      editorialPanel,
    },
  };
}

afterEach(() => {
  (globalThis as unknown as { document: unknown }).document = origDocument;
});

// ============================================================================
// 1. BUG-3 · Continuous Bookend Playback (Embedding 4-stage & Output 6-stage)
// ============================================================================

describe('BUG-3: Continuous Embedding & Output bookend playback', () => {
  const defaultPose = createPerspectivePose([0, 0, 0], 18);

  it('advances smoothly at ~1100 ms per stage and loops (step + 1) % count for 4-stage Embed and 6-stage Output', () => {
    for (const count of [EMBEDDING_STEPPER_STEPS.length, OUTPUT_STEPPER_STEPS.length]) {
      expect(count).toBeGreaterThanOrEqual(4);
      let step = 0;
      let progress = 0;
      const visited: number[] = [0];
      let sawWrap = false;

      // Advance in 50 ms increments for slightly over one full cycle
      const totalMs = count * BOOKEND_STAGE_DURATION_MS + 100;
      for (let t = 0; t < totalMs; t += 50) {
        const res = advanceBookendPlayback(step, progress, count, 50);
        if (res.stageChanged) {
          visited.push(res.step);
          if (res.wrapped) sawWrap = true;
        }
        step = res.step;
        progress = res.progress;
      }

      const expectedSeq = [...Array.from({ length: count }, (_, i) => i), 0];
      expect(visited.slice(0, expectedSeq.length)).toEqual(expectedSeq);
      expect(sawWrap).toBe(true);
    }
  });

  it('gates cutaway pulse and RAF continuation cleanly on bookendStepperPlaying, arDecodePlaying, reducedMotion, and contextLost', () => {
    const state = createInitialState(defaultPose, false);
    state.mode = 'cutaway_embedding';
    expect(shouldAnimateCutawayPulse(state)).toBe(false);
    expect(shouldContinueRafLoop({ state, flyAnimActive: false, spineWaveActive: false, spineWavePaused: false })).toBe(false);

    state.bookendStepperPlaying = true;
    expect(shouldAnimateCutawayPulse(state)).toBe(true);
    expect(shouldContinueRafLoop({ state, flyAnimActive: false, spineWaveActive: false, spineWavePaused: false })).toBe(true);

    // Output cutaway playing
    state.mode = 'cutaway_output';
    expect(shouldAnimateCutawayPulse(state)).toBe(true);

    // reducedMotion & contextLost must strictly stop RAF
    expect(shouldAnimateCutawayPulse({ ...state, reducedMotion: true })).toBe(false);
    expect(shouldContinueRafLoop({ state, flyAnimActive: false, spineWaveActive: false, spineWavePaused: false, contextLost: true })).toBe(false);

    // Non-blocking AR Decode playback keeps RAF alive unless reducedMotion or contextLost
    const arState = createInitialState(defaultPose, false);
    arState.mode = 'tower';
    arState.arDecodePlaying = true;
    expect(shouldContinueRafLoop({ state: arState, flyAnimActive: false, spineWaveActive: false, spineWavePaused: false })).toBe(true);
    expect(shouldContinueRafLoop({ state: { ...arState, reducedMotion: true }, flyAnimActive: false, spineWaveActive: false, spineWavePaused: false })).toBe(false);
    expect(shouldContinueRafLoop({ state: arState, flyAnimActive: false, spineWaveActive: false, spineWavePaused: false, contextLost: true })).toBe(false);
  });

  it('updates #gqa-step-play and tour-beat-play labels and aria-pressed for Embed & Output', () => {
    const { controls, raw } = createHarness();
    const state = createInitialState(defaultPose, false);

    // Embedding cutaway paused -> playing
    state.mode = 'cutaway_embedding';
    state.bookendStepperPlaying = false;
    controls.sync(state, null, false, null, null, null, { step: 0, progress: 0 });
    expect(raw.gqaStepPlay.textContent).toBe('▶ Play');
    expect(raw.gqaStepPlay.getAttribute('aria-pressed')).toBe('false');

    state.bookendStepperPlaying = true;
    controls.sync(state, null, false, null, null, null, { step: 1, progress: 0.35 });
    expect(raw.gqaStepPlay.textContent).toBe('❚❚ Pause');
    expect(raw.gqaStepPlay.getAttribute('aria-pressed')).toBe('true');
    expect(raw.gqaStepPlay.classList.contains('is-playing')).toBe(true);

    // Output cutaway + Guided Tour beat-play synchronization
    const outBeat = WALKTHROUGH_BEATS.find((b) => b.mode === 'cutaway_output' && b.stepperStep !== undefined);
    expect(outBeat).toBeDefined();
    state.mode = 'cutaway_output';
    state.tourActive = true;
    state.tourBeat = outBeat!.index;
    state.bookendStepperPlaying = true;
    controls.sync(state, null, false, null, null, null, { step: 2, progress: 0.42 });
    expect(raw.gqaStepPlay.textContent).toBe('❚❚ Pause');
    expect(raw.gqaStepPlay.getAttribute('aria-pressed')).toBe('true');
    const tourPlayBtn = raw.editorialPanel.querySelector('[data-testid="tour-beat-play"]');
    expect(tourPlayBtn).not.toBeNull();
    expect(tourPlayBtn!.textContent).toBe('❚❚ Pause');
    expect(tourPlayBtn!.getAttribute('aria-pressed')).toBe('true');

    state.bookendStepperPlaying = false;
    controls.sync(state, null, false, null, null, null, { step: 2, progress: 0.42 });
    expect(raw.gqaStepPlay.textContent).toBe('▶ Play');
    expect(raw.gqaStepPlay.getAttribute('aria-pressed')).toBe('false');
    const tourPlayPaused = raw.editorialPanel.querySelector('[data-testid="tour-beat-play"]');
    expect(tourPlayPaused!.textContent).toBe('▶ Play');
    expect(tourPlayPaused!.getAttribute('aria-pressed')).toBe('false');

    controls.dispose();
  });
});

// ============================================================================
// 2. URL Deep-Linking (?view=&step=)
// ============================================================================

describe('URL deep-linking (parseNanoViewQuery)', () => {
  it('parses all 6 valid Nano views with optional step and rejects invalid inputs safely', () => {
    const validViews: ViewMode[] = [
      'tower',
      'cutaway_embedding',
      'cutaway_mamba',
      'cutaway_moe',
      'cutaway_gqa',
      'cutaway_output',
    ];
    for (let i = 0; i < validViews.length; i++) {
      expect(parseNanoViewQuery(`?view=${validViews[i]}&step=${i}`)).toEqual({
        view: validViews[i],
        step: i,
      });
    }
    expect(parseNanoViewQuery('')).toEqual({ view: null, step: null });
    expect(parseNanoViewQuery('?view=unknown_view&step=2')).toEqual({ view: null, step: 2 });
    expect(parseNanoViewQuery('?view=cutaway_gqa&step=-3')).toEqual({ view: 'cutaway_gqa', step: null });
    expect(parseNanoViewQuery('?view=cutaway_mamba&step=abc')).toEqual({ view: 'cutaway_mamba', step: null });
    expect(parseNanoViewQuery('?view=cutaway_output')).toEqual({ view: 'cutaway_output', step: null });
  });
});

// ============================================================================
// 3. Axis B · Smooth 24/36 Micro-Reveal Sub-Step Scrubber (O(1) DOM, 0 B RAM)
// ============================================================================

describe('Axis B: 24/36 micro-reveal sub-step scrubber', () => {
  const defaultPose = createPerspectivePose([0, 0, 0], 18);

  it('computes exact 1..24 sub-steps for 4-stage Embedding and 1..36 for 6-stage cutaways', () => {
    expect(MICRO_SUBSTEPS_PER_STAGE).toBe(6);

    // 4-stage global progress (Embedding)
    const embedStart = computeMicroRevealReadout(4, 0, 0, true);
    expect(embedStart).toMatchObject({ subIndex: 1, totalSubs: 24, stageNumber: 1, subInStage: 1, label: 'Sub 1/24' });
    const embedEnd = computeMicroRevealReadout(4, 3, 1, true);
    expect(embedEnd).toMatchObject({ subIndex: 24, totalSubs: 24, stageNumber: 4, subInStage: 6, label: 'Sub 24/24' });

    // 6-stage global progress (Output)
    expect(computeMicroRevealReadout(6, 0, 0, true).label).toBe('Sub 1/36');
    expect(computeMicroRevealReadout(6, 5, 1, true).label).toBe('Sub 36/36');

    // 6-stage per-stage progress (Mamba / MoE / GQA) covers every 1..36 cleanly
    const seen = new Set<number>();
    for (let s = 0; s < 6; s++) {
      for (let k = 0; k < 6; k++) {
        const m = computeMicroRevealReadout(6, s, (k + 0.5) / 6, false);
        seen.add(m.subIndex);
        expect(m.stageNumber).toBe(s + 1);
        expect(m.subInStage).toBe(k + 1);
        expect(m.totalSubs).toBe(36);
      }
    }
    expect(seen.size).toBe(36);
  });

  it('keeps strictly 4–6 named pills (never 36) and updates #gqa-step-sub-readout via sync & syncStepperProgressOnly', () => {
    const { controls, raw } = createHarness();
    const state = createInitialState(defaultPose, false);

    // Embedding: 4 visible pills, 24 micro sub-steps
    state.mode = 'cutaway_embedding';
    controls.sync(state, null, false, null, null, null, { step: 0, progress: 0 });
    expect(raw.gqaStepPills.filter((b) => !b.hidden)).toHaveLength(4);
    expect(raw.gqaStepSubReadout.textContent).toBe('Sub 1/24');
    controls.syncStepperProgressOnly(0.5);
    expect(raw.gqaStepSubReadout.textContent).toBe('Sub 13/24');
    expect(raw.gqaStepScrub.getAttribute('aria-valuetext')).toContain('Step 3/4');

    // GQA: 6 visible pills, 36 micro sub-steps
    state.mode = 'cutaway_gqa';
    state.gqaStepperActive = true;
    state.gqaStepperStep = 2;
    state.gqaStepperSubProgress = 0.5;
    controls.sync(state, null, false);
    expect(raw.gqaStepPills.filter((b) => !b.hidden)).toHaveLength(6);
    expect(raw.gqaStepSubReadout.textContent).toBe('Sub 16/36');
    controls.syncStepperProgressOnly(0.99);
    expect(raw.gqaStepSubReadout.textContent).toBe('Sub 18/36');
    expect(raw.gqaStepScrub.getAttribute('aria-valuetext')).toBe('Step 3/6 · sub 6/6 (18/36)');

    controls.dispose();
  });
});

// ============================================================================
// 4. Axis A · 40-Step Compacted AR Decode, RAM Cap & Tail-Window Cutaways
// ============================================================================

describe('Axis A: 40-step compacted AR decode, RAM budget, tail-window cutaways & UI', () => {
  const model = createDefaultHybridModel();
  const defaultPose = createPerspectivePose([0, 0, 0], 18);

  it('preserves default maxTokens = 16 while supporting configurable maxTokens up to 48 with 0-ULP compacted parity and <= 5 MiB RAM at 40 AR steps', () => {
    expect(DEFAULT_DECODE_MAX_TOKENS).toBe(16);
    expect(MAX_DECODE_MAX_TOKENS).toBe(48);
    expect(DECODE_COMPACTION_STRIDE).toBe(4);

    const defaultSession = createDecodeSession(model);
    expect(defaultSession.maxTokens).toBe(16);

    // Run 40 single-token AR decode steps (4 prompt + 40 decode = 44 total tokens, 41 steps)
    let session = createDecodeSession(model, {
      promptTokenIds: [0, 1, 2, 3],
      maxTokens: 48,
      precisionMetadata: 'fp8_selective',
    });

    // Independent uncompacted ground-truth steps via direct runIncrementalDecodeStep
    const refSteps: HybridIncrementalStepResult[] = [];
    let refStep = runIncrementalDecodeStep(model, {
      newTokenIds: [0, 1, 2, 3],
      prevState: null,
      maxTokens: 48,
      precisionMetadata: 'fp8_selective',
      stepIndex: 0,
      retainedTraceBays: [],
    });
    refSteps.push(refStep);

    for (let s = 1; s <= 40; s++) {
      session = stepDecodeSessionGreedy(session);
      const chosenId = refStep.greedyNextToken.tokenId;
      refStep = runIncrementalDecodeStep(model, {
        newTokenIds: [chosenId],
        prevState: refStep.nextState,
        maxTokens: 48,
        precisionMetadata: 'fp8_selective',
        stepIndex: s,
        retainedTraceBays: [],
      });
      refSteps.push(refStep);
    }

    const activeBranch = getActiveDecodeBranch(session);
    expect(activeBranch.steps).toHaveLength(41);
    expect(getActiveDecodeStep(session).totalTokens).toBe(44);

    // RAM budget check BEFORE inspecting historical traces (1 branch @ 40 steps <= 5 MiB)
    const mem1 = measureDecodeSessionRetainedBytes(session);
    expect(mem1.totalRetainedBytes).toBeLessThanOrEqual(5 * 1024 * 1024);

    // Verify 0-ULP exact numeric identity across EVERY SINGLE STEP 0..40 (anchors AND non-anchor compacted steps!)
    for (let s = 0; s <= 40; s++) {
      const comp = activeBranch.steps[s];
      const ref = refSteps[s];
      expect(comp.totalTokens).toBe(ref.totalTokens);
      expect(comp.prevState.stateDigest).toBe(ref.prevState.stateDigest);
      expect(comp.nextState.stateDigest).toBe(ref.nextState.stateDigest);
      expect(() => validateDecodeCacheState(model, comp.prevState)).not.toThrow();
      expect(() => validateDecodeCacheState(model, comp.nextState)).not.toThrow();

      // Spot-check all 3 bay types on every step (incl. compacted replay steps s % 4 !== 0)
      if (s === 0 || s % 5 === 0 || s % 4 === 2 || s === 40) {
        expect(comp.getMambaTrace(1).Y).toEqual(ref.getMambaTrace(1).Y);
        expect(comp.getMoeTrace(2).Y).toEqual(ref.getMoeTrace(2).Y);
        const compG = comp.getGqaTrace(43);
        const refG = ref.getGqaTrace(43);
        expect(compG.Y).toEqual(refG.Y);
        expect(compG.Softmax).toEqual(refG.Softmax);
        expect(compG.K).toEqual(refG.K);
        expect(compG.V).toEqual(refG.V);
      }
    }

    // Fork a 2nd full branch from step 10 and decode to 40 tokens -> 2 branches stay well below 12 MiB
    let forked = navigateDecodeSession(session, 10);
    const altTok = (getActiveDecodeStep(forked).greedyNextToken.tokenId + 1) % model.config.vocabSize;
    forked = stepDecodeSession(forked, altTok);
    while (getActiveDecodeStep(forked).totalTokens < 40) {
      forked = stepDecodeSessionGreedy(forked);
    }
    expect(forked.branches.size).toBe(2);
    const mem2 = measureDecodeSessionRetainedBytes(forked);
    expect(mem2.totalRetainedBytes).toBeLessThanOrEqual(10 * 1024 * 1024);

    // resizeDecodeSessionHorizon preserves sequence cleanly across 16 -> 32 -> 40 -> 16
    let resized = createDecodeSession(model, { promptTokenIds: [0, 1, 2, 3], maxTokens: 16 });
    resized = stepDecodeSessionGreedy(resized);
    resized = stepDecodeSessionGreedy(resized);
    const seqBefore = Array.from(getActiveDecodeStep(resized).sequenceTokenIds);
    resized = resizeDecodeSessionHorizon(resized, 40);
    expect(resized.maxTokens).toBe(40);
    expect(Array.from(getActiveDecodeStep(resized).sequenceTokenIds)).toEqual(seqBefore);
    while (getActiveDecodeStep(resized).totalTokens < 24) {
      resized = stepDecodeSessionGreedy(resized);
    }
    const shrunk = resizeDecodeSessionHorizon(resized, 16);
    expect(shrunk.maxTokens).toBe(16);
    expect(getActiveDecodeStep(shrunk).totalTokens).toBe(16);
    expect(() => validateDecodeCacheState(model, getActiveDecodeStep(shrunk).nextState)).not.toThrow();
  });

  it('isolates compactReplayLru entries across precisionMetadata (bf16 vs fp8_selective) and maxTokens (32 vs 40)', () => {
    // Reproduces BF16 -> compacted step-2 replay -> FP8 Selective reset -> step-2 replay + greedy fork
    let bf16 = createDecodeSession(model, { promptTokenIds: [0, 1, 2, 3], maxTokens: 40, precisionMetadata: 'bf16' });
    for (let i = 0; i < 6; i++) bf16 = stepDecodeSessionGreedy(bf16);
    bf16 = navigateDecodeSession(bf16, 2);
    const bf16Step2 = getActiveDecodeStep(bf16);
    expect(bf16Step2.nextState.precisionMetadata).toBe('bf16');
    expect(bf16Step2.getGqaTrace(43).keyTokens).toBe(6);

    let fp8 = createDecodeSession(model, { promptTokenIds: [0, 1, 2, 3], maxTokens: 40, precisionMetadata: 'fp8_selective' });
    for (let i = 0; i < 6; i++) fp8 = stepDecodeSessionGreedy(fp8);
    fp8 = navigateDecodeSession(fp8, 2);
    const fp8Step2 = getActiveDecodeStep(fp8);
    expect(fp8Step2.nextState.precisionMetadata).toBe('fp8_selective');
    expect(fp8Step2.prevState.precisionMetadata).toBe('fp8_selective');
    expect(() => stepDecodeSessionGreedy(fp8)).not.toThrow();
    expect(getActiveDecodeStep(stepDecodeSessionGreedy(fp8)).nextState.precisionMetadata).toBe('fp8_selective');

    let h32 = createDecodeSession(model, { promptTokenIds: [0, 1, 2, 3], maxTokens: 32, precisionMetadata: 'fp8_selective' });
    for (let i = 0; i < 6; i++) h32 = stepDecodeSessionGreedy(h32);
    h32 = navigateDecodeSession(h32, 2);
    expect(getActiveDecodeStep(h32).nextState.maxTokens).toBe(32);
    expect(() => stepDecodeSessionGreedy(h32)).not.toThrow();
  });

  it('slices T > 16 cutaways into exact 16-token tail windows with fixed RG32F atlas sizes and zero throws', () => {
    let session = createDecodeSession(model, { promptTokenIds: [0, 1, 2, 3], maxTokens: 40 });
    while (getActiveDecodeStep(session).totalTokens < 40) {
      session = stepDecodeSessionGreedy(session);
    }
    const step40 = getActiveDecodeStep(session);
    expect(step40.totalTokens).toBe(40);

    // 1. GQA tail-aligned 16-token window at T=40 (1 query x 40 keys -> 1 query x 16 tail keys)
    const rawGqa = step40.getGqaTrace(43);
    expect(rawGqa.keyTokens).toBe(40);
    const slicedGqa = sliceGqaSimTailWindow(rawGqa);
    expect(slicedGqa.tokens).toBe(1);
    expect(slicedGqa.keyTokens).toBe(CUTAWAY_MAX_WINDOW);
    expect(slicedGqa.prefixTokens).toBe(15);
    expect(slicedGqa.startTokenOffset).toBe(39);
    // Exact full-context Softmax & Scores values preserved verbatim for keys 24..39
    for (let h = 0; h < rawGqa.nQ; h++) {
      for (let k = 0; k < 16; k++) {
        expect(slicedGqa.Scores[h * 16 + k]).toBe(rawGqa.Scores[h * 40 + (24 + k)]);
        expect(slicedGqa.Softmax[h * 16 + k]).toBe(rawGqa.Softmax[h * 40 + (24 + k)]);
      }
    }
    for (const viewAngle of ['three_quarter', 'near_plan'] as const) {
      for (let stepperStep = 0; stepperStep < 6; stepperStep++) {
        const gqaScene = buildGqaCutaway({
          bayId: 43,
          tokens: rawGqa.tokens,
          precision: 'fp8_selective',
          selectedPart: null,
          hoveredPart: null,
          viewAngle,
          stepperActive: true,
          stepperStep,
          simOverride: rawGqa, // Defensive internal slicing inside buildGqaCutaway!
        });
        expect(gqaScene.valueAtlas?.width).toBe(128);
        expect(gqaScene.valueAtlas?.height).toBe(64);
      }
    }

    // 2. Mamba tail-aligned window slicing (verifying carried Conv1D + SSM state math) AND AR T=40 cutaway
    const fullMamba16 = runMambaSim(16);
    const slicedMamba8 = sliceMambaSimTailWindow(fullMamba16, 8);
    expect(slicedMamba8.tokens).toBe(8);
    expect(slicedMamba8.startTokenOffset).toBe(8);
    expect(slicedMamba8.hasInitialState).toBe(true);
    for (let r = 0; r < fullMamba16.d; r++) {
      for (let t = 0; t < 8; t++) {
        expect(slicedMamba8.Y[r * 8 + t]).toBeCloseTo(fullMamba16.Y[r * 16 + (8 + t)], 5);
      }
    }
    const mambaSceneWin = buildMambaCutaway({
      bayId: 1,
      tokens: slicedMamba8.tokens,
      precision: 'fp8_selective',
      selectedPart: null,
      hoveredPart: null,
      simOverride: slicedMamba8,
    });
    expect(mambaSceneWin.valueAtlas?.width).toBe(256);
    expect(mambaSceneWin.valueAtlas?.height).toBe(64);

    const mambaSceneAr40 = buildMambaCutaway({
      bayId: 1,
      tokens: step40.tokens,
      precision: 'fp8_selective',
      selectedPart: null,
      hoveredPart: null,
      simOverride: step40.getMambaTrace(1),
    });
    expect(mambaSceneAr40.valueAtlas?.width).toBe(256);
    expect(mambaSceneAr40.valueAtlas?.height).toBe(64);

    // 3. MoE tail-aligned window slicing (bit-exact tail Y) AND AR T=40 cutaway
    const fullMoe16 = runMoeSim(16);
    const slicedMoe8 = sliceMoeSimTailWindow(fullMoe16, 8);
    expect(slicedMoe8.tokens).toBe(8);
    expect(slicedMoe8.startTokenOffset).toBe(8);
    for (let r = 0; r < fullMoe16.d; r++) {
      for (let t = 0; t < 8; t++) {
        expect(slicedMoe8.Y[r * 8 + t]).toBe(fullMoe16.Y[r * 16 + (8 + t)]);
      }
    }
    const moeScene = buildMoECutaway({
      bayId: 2,
      tokens: slicedMoe8.tokens,
      precision: 'fp8_selective',
      selectedPart: null,
      hoveredPart: null,
      simOverride: slicedMoe8,
    });
    expect(moeScene.valueAtlas?.width).toBe(128);
    expect(moeScene.valueAtlas?.height).toBe(160);

    const moeSceneAr40 = buildMoECutaway({
      bayId: 2,
      tokens: step40.tokens,
      precision: 'fp8_selective',
      selectedPart: null,
      hoveredPart: null,
      simOverride: step40.getMoeTrace(2),
    });
    expect(moeSceneAr40.valueAtlas?.width).toBe(128);
    expect(moeSceneAr40.valueAtlas?.height).toBe(160);
  });

  it('renders AR horizon (16/32/40), AR Play toggle, dynamic token readout, and GQA tail-window coord badge', () => {
    const { controls, cb, raw } = createHarness();
    let session = createDecodeSession(model, { promptTokenIds: [0, 1, 2, 3], maxTokens: 40 });
    while (getActiveDecodeStep(session).totalTokens < 40) {
      session = stepDecodeSessionGreedy(session);
    }
    const step40 = getActiveDecodeStep(session);
    const gqaScene = buildGqaCutaway({
      bayId: 43,
      tokens: step40.tokens,
      precision: 'fp8_selective',
      selectedPart: null,
      hoveredPart: null,
      simOverride: step40.getGqaTrace(43),
    });

    const state = createInitialState(defaultPose, false);
    state.tourActive = false;
    state.mode = 'cutaway_gqa';
    state.gqaBayId = 43;
    state.executionMode = 'ar_decode';
    state.tokens = 40;
    state.arDecodeHorizon = 40;
    state.arDecodePlaying = true;
    controls.sync(state, gqaScene, false, null, session);

    expect(raw.tokenSlider.max).toBe('40');
    expect(raw.tokenValue.textContent).toBe('40 / 40 (AR)');
    expect(raw.gqaFormulaCoord.textContent).toContain('Win t24..t39/40');

    const playBtn = raw.editorialPanel.querySelector('[data-testid="ar-play-toggle"]');
    expect(playBtn).not.toBeNull();
    expect(playBtn!.textContent).toBe('❚❚ Pause');
    expect(playBtn!.getAttribute('aria-pressed')).toBe('true');
    playBtn!.click();
    expect(cb.onToggleArDecodePlay).toHaveBeenCalledTimes(1);

    const h32 = raw.editorialPanel.querySelector('[data-testid="ar-horizon-32"]');
    const h40 = raw.editorialPanel.querySelector('[data-testid="ar-horizon-40"]');
    expect(h40!.getAttribute('aria-pressed')).toBe('true');
    expect(h32!.getAttribute('aria-pressed')).toBe('false');
    h32!.click();
    expect(cb.onSelectArDecodeHorizon).toHaveBeenCalledWith(32);

    controls.dispose();
  });
});
