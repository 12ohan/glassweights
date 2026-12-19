import { formatMemoryReadout, memoryFor } from '../model/memory';
import {
  bayKindLabel,
  bodyPrecision,
  conv1dPrecision,
  formatBayId,
  formatBracketCaption,
  kvCachePrecision,
  NEMOTRON_SPEC,
  PARAMETER_CAPTION,
  ssmStateDtype,
  type BayDescriptor,
  type NemotronSpec,
  type PrecisionMode,
} from '../model/spec';

type BayKind = BayDescriptor['kind'];
import {
  MAX_TOKENS,
  MIN_TOKENS,
  type ArDecodeHorizon,
  type ExecutionMode,
  type GqaViewAngle,
  type SceneState,
  type SpineWaveMode,
  type TocSectionId,
  type ViewMode,
} from '../model/state';
import { fmtSigned } from '../shared/format';
import { formatEpsLabel, GQA_STEPPER_STEPS } from '../math/gqaSim';
import type { HybridExecutionResult } from '../math/hybridFlow';
import {
  getActiveDecodeBranch,
  getActiveDecodeStep,
  type HybridDecodeSession,
  type HybridIncrementalStepResult,
} from '../math/incrementalDecode';
import { MAMBA_STEPPER_STEPS } from '../math/mambaSim';
import {
  formatExpertId,
  MOE_SIM_CONFIG,
  MOE_STEPPER_STEPS,
  type MoeCellRef,
} from '../math/moeSim';
import {
  computeMicroRevealReadout,
  computeSubCellFraction,
  moeAccumTermBucket,
  resolveMoeAccumTermProgress,
  resolveMoeStepperCellForAccum,
} from '../model/rcPlayback';
import { computeMoeFocusedAccumulation } from '../scene/accumulation';
import {
  EMBEDDING_STEPPER_STEPS,
  formatMambaHeadId,
  formatQueryHeadId,
  mambaGroupForHead,
  OUTPUT_STEPPER_STEPS,
  parseMambaHeadPartId,
  parseQueryHeadPartId,
  type CutawayPartInfo,
  type CutawaySceneGeometry,
} from '../scene/cutaways';
import { computeMoeSheetReveal } from '../scene/moeSpatial';
import { describeSpineWaveStage, macroWeightPrecision } from '../scene/spine';
import {
  beatsForChapter,
  getWalkthroughBeat,
  getWalkthroughChapter,
  resolveBeatDisplayCopy,
  WALKTHROUGH_BEAT_COUNT,
  WALKTHROUGH_BEATS,
  type LiveDecodeBeatSummary,
} from '../story/walkthrough';

import {
  handleRadioGroupKeydown,
  syncRadioGroup,
  FOCUSABLE_SELECTOR,
  getFocusableElements,
  handleModalTabTrap,
  handleTablistKeydown,
  INTERACTIVE_ACTIVATION_SELECTOR,
  restoreFocusIfConnected,
  shouldDeferActivationKey as shouldDeferGlobalShortcut,
} from '../shared/a11y';
export {
  FOCUSABLE_SELECTOR,
  getFocusableElements,
  handleModalTabTrap,
  handleTablistKeydown,
  INTERACTIVE_ACTIVATION_SELECTOR,
  restoreFocusIfConnected,
  shouldDeferGlobalShortcut,
};

// Coalesce range events, retaining the user's value across intervening UI syncs.
export function bindRange(input: HTMLInputElement, apply: (value: number) => void, cleanup: (() => void)[]) {
  let frame: number | undefined;
  let value: number;
  const flush = () => {
    if (frame === undefined) return;
    cancelAnimationFrame(frame);
    frame = undefined;
    if (Number.isFinite(value)) apply(value);
  };
  const queue = () => {
    value = Number(input.value);
    frame ??= requestAnimationFrame(flush);
  };
  input.addEventListener('input', queue);
  input.addEventListener('change', flush);
  input.addEventListener('pointerup', flush);
  cleanup.push(() => {
    if (frame !== undefined) cancelAnimationFrame(frame);
    input.removeEventListener('input', queue);
    input.removeEventListener('change', flush);
    input.removeEventListener('pointerup', flush);
  });
}

export function bindRadios<T>(buttons: HTMLButtonElement[], values: T[], select: (value: T) => void, cleanup: (() => void)[]) {
  const key = (ev: KeyboardEvent) => handleRadioGroupKeydown(buttons, ev, (_, i) => select(values[i]));
  buttons.forEach((button, i) => {
    const click = () => select(values[i]);
    button.addEventListener('click', click);
    button.addEventListener('keydown', key);
    cleanup.push(() => {
      button.removeEventListener('click', click);
      button.removeEventListener('keydown', key);
    });
  });
  return (value: T) => {
    syncRadioGroup(buttons, values.indexOf(value));
    buttons.forEach((button, i) => button.classList.toggle('is-active', values[i] === value));
  };
}

export type CrossBayNodeKind = 'embedding' | 'output' | BayKind;

export interface CrossBayNeighbor {
  readonly kind: CrossBayNodeKind;
  /** 0 for Embedding, 1..52 for tower bays, 53 for Output LM Head. */
  readonly bayId: number;
  readonly mode: Exclude<ViewMode, 'tower'>;
  /** Concise label for clickable breadcrumb buttons, e.g. "Embed X₀", "Bay 01 M", "Bay 02 MoE". */
  readonly shortLabel: string;
  /** Full descriptive label for active breadcrumb pill & tooltip, e.g. "Bay 01 Mamba-2". */
  readonly label: string;
}

type Stream = HybridExecutionResult | HybridIncrementalStepResult;

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  cls = '',
  text?: string,
  testId?: string,
): HTMLElementTagNameMap[K] {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  if (testId) n.dataset.testid = testId;
  return n;
}

function mkBtn(
  cls: string,
  text: string,
  onClick: (ev: MouseEvent) => void,
  testId?: string,
  title?: string,
  disabled?: boolean,
): HTMLButtonElement {
  const b = el('button', cls, text, testId);
  b.type = 'button';
  if (title) b.title = title;
  if (disabled) b.disabled = true;
  b.addEventListener('click', onClick);
  return b;
}

function mkSpecs(items: readonly string[]): HTMLUListElement {
  const ul = el('ul', 'ed-specs');
  for (const item of items) ul.appendChild(el('li', '', item));
  return ul;
}

function mkHeader(titleText: string, badgeText: string, badgeCls = 'ed-badge', headerCls = 'ed-header'): HTMLDivElement {
  const h = el('div', headerCls);
  h.append(el('h2', 'ed-title', titleText), el('span', badgeCls, badgeText));
  return h;
}

function buildEmbedVecGrid(X_embed: Float32Array, d: number, T: number, tok: number): { grid: HTMLDivElement; rms: number } {
  const grid = el('div', 'ed-flow-vec-grid');
  let sumSq = 0;
  for (let ch = 0; ch < d; ch++) {
    const v = X_embed[ch * T + tok];
    sumSq += v * v;
    const cell = el('div', 'ed-flow-vec-cell');
    cell.append(el('span', 'ed-flow-vec-idx', `c${ch}`), el('span', 'ed-flow-vec-val', fmtSigned(v, 2)));
    grid.appendChild(cell);
  }
  return { grid, rms: Math.sqrt(sumSq / d) };
}

function setPressed(n: Element, v: boolean): void {
  n.setAttribute('aria-pressed', String(v));
}

function mkToggle(
  cls: string,
  text: string,
  onClick: (ev: MouseEvent) => void,
  pressed: boolean,
  data?: readonly [string, string],
  testId?: string,
  title?: string,
  disabled?: boolean,
): HTMLButtonElement {
  const b = mkBtn(cls, text, onClick, testId, title, disabled);
  if (data) b.dataset[data[0]] = data[1];
  setPressed(b, pressed);
  return b;
}

function buildProbBar(prob: number, maxProb: number): HTMLDivElement {
  const track = el('div', 'ed-flow-pred-track');
  const bar = el('div', 'ed-flow-pred-bar');
  bar.style.width = `${Math.max(4, Math.min(100, (prob / maxProb) * 100)).toFixed(1)}%`;
  track.appendChild(bar);
  return track;
}

function buildTop5PredList(
  preds: readonly { readonly tokenId: number; readonly label: string; readonly logit: number; readonly prob: number }[],
  probDigits: number,
  testId?: string,
): HTMLDivElement {
  const maxProb = Math.max(0.05, preds[0]?.prob ?? 0.25);
  const list = el('div', 'ed-flow-pred-list', undefined, testId);
  for (const pred of preds) {
    const row = el('div', 'ed-flow-pred-row');
    const word = el('span', 'ed-flow-pred-word', pred.label);
    word.title = `vocab #${pred.tokenId}: ${pred.label}`;
    row.append(
      word,
      buildProbBar(pred.prob, maxProb),
      el('span', 'ed-flow-pred-logit', fmtSigned(pred.logit, 2)),
      el('span', 'ed-flow-pred-prob', `${(pred.prob * 100).toFixed(probDigits)}%`),
    );
    list.appendChild(row);
  }
  return list;
}

function streamTokens(stream: Stream) {
  return 'newTokenLabels' in stream
    ? { ids: stream.newTokenIds, labels: stream.newTokenLabels, offset: stream.prefixTokens }
    : { ids: stream.tokenIds, labels: stream.tokenLabels, offset: 0 };
}

export function hasCutaway(id: number) {
  return [0, 1, 2, 6, 42, 43, 52, 53].includes(id);
}

export interface CrossBayNeighbors {
  readonly prev: CrossBayNeighbor | null;
  readonly current: CrossBayNeighbor;
  readonly next: CrossBayNeighbor | null;
}

function makeEmbeddingCrossBayNode(): CrossBayNeighbor {
  return {
    kind: 'embedding',
    bayId: 0,
    mode: 'cutaway_embedding',
    shortLabel: 'Embed X₀',
    label: 'Embed X₀',
  };
}

function makeOutputCrossBayNode(totalBays: number): CrossBayNeighbor {
  return {
    kind: 'output',
    bayId: totalBays + 1,
    mode: 'cutaway_output',
    shortLabel: 'Output',
    label: 'Output LM Head',
  };
}

function makeBayCrossBayNode(bay: BayDescriptor): CrossBayNeighbor {
  const idStr = formatBayId(bay.id);
  const mode: Exclude<ViewMode, 'tower'> =
    bay.kind === 'M' ? 'cutaway_mamba' : bay.kind === 'E' ? 'cutaway_moe' : 'cutaway_gqa';
  const shortKind = bay.kind === 'M' ? 'M' : bay.kind === 'E' ? 'MoE' : 'GQA';
  const fullKind = bay.kind === 'M' ? 'Mamba-2' : bay.kind === 'E' ? 'MoE' : 'GQA';
  return {
    kind: bay.kind,
    bayId: bay.id,
    mode,
    shortLabel: `Bay ${idStr} ${shortKind}`,
    label: `Bay ${idStr} ${fullKind}`,
  };
}

/**
 * Resolve upstream (prev), current, and downstream (next) architectural stages for any cutaway
 * mode and bay ID along the 52-layer Nemotron 3 Nano spine (Embed X₀ → Bay 01..52 → Output LM Head).
 */
export function buildCrossBayNeighbors(
  mode: ViewMode,
  bayId?: number,
  spec: NemotronSpec = NEMOTRON_SPEC,
): CrossBayNeighbors | null {
  const totalBays = spec.bays.length;
  if (totalBays === 0) return null;

  const fallbackBay: Partial<Record<ViewMode, number>> = {
    cutaway_embedding: 0,
    cutaway_mamba: 1,
    cutaway_moe: 2,
    cutaway_gqa: 6,
    cutaway_output: totalBays + 1,
  };
  const raw =
    mode === 'cutaway_embedding' || mode === 'cutaway_output'
      ? fallbackBay[mode]
      : bayId !== undefined && Number.isFinite(bayId)
        ? Math.trunc(bayId)
        : fallbackBay[mode];
  if (raw === undefined) return null;
  if (raw === 0) {
    return { prev: null, current: makeEmbeddingCrossBayNode(), next: makeBayCrossBayNode(spec.bays[0]) };
  }
  if (raw > totalBays) {
    return { prev: makeBayCrossBayNode(spec.bays[totalBays - 1]), current: makeOutputCrossBayNode(totalBays), next: null };
  }
  const id = Math.max(1, Math.min(totalBays, raw));
  const currentBay = spec.bays[id - 1];
  if (!currentBay) return null;
  return {
    prev: id === 1 ? makeEmbeddingCrossBayNode() : makeBayCrossBayNode(spec.bays[id - 2]),
    current: makeBayCrossBayNode(currentBay),
    next: id === totalBays ? makeOutputCrossBayNode(totalBays) : makeBayCrossBayNode(spec.bays[id]),
  };
}

export interface ControlsCallbacks {
  onSelectMode: (mode: ViewMode) => void;
  onSelectSection: (section: TocSectionId) => void;
  onSelectMambaBay: (bayId: 1 | 42) => void;
  onSelectMambaView: (view: GqaViewAngle) => void;
  onSelectMambaStateToken: (tokenIdx: number | null) => void;
  onStepMambaStateToken: (delta: -1 | 1) => void;
  onToggleMambaTemporalPlay: () => void;
  onSelectMoeBay: (bayId: 2 | 52) => void;
  onSelectMoeView: (view: GqaViewAngle) => void;
  onSelectMoeFocusToken: (tokenIdx: number) => void;
  onStepMoeFocusToken: (delta: -1 | 1) => void;
  onToggleMoeTokenCycle: () => void;
  onSelectMoeExpert: (expertId: number) => void;
  onSelectGqaBay: (bayId: 6 | 43) => void;
  onSelectGqaView: (view: GqaViewAngle) => void;
  onSelectPart: (partId: string | null) => void;
  onInspectInternals: (kind: BayKind, bayId?: number) => void;
  onTokensChange: (tokens: number) => void;
  onPrecisionChange: (mode: PrecisionMode) => void;
  onFitAll: () => void;
  onZoomSelectedBay: () => void;
  onReset: () => void;
  onStepBay: (delta: -1 | 1) => void;
  onClearSelection: () => void;
  onTourToggle: () => void;
  onTourPrev: () => void;
  onTourNext: () => void;
  onTourRestart: () => void;
  onTourExit: () => void;
  onToggleMemoryChart: () => void;
  onToggleShortcuts: () => void;
  onCloseShortcuts: () => void;
  onGqaStepPrev: () => void;
  onGqaStepNext: () => void;
  onGqaStepTogglePlay: () => void;
  onGqaStepSelect: (step: number) => void;
  onGqaStepScrub: (progress01: number) => void;
  onGqaClearCell: () => void;
  onToggleAutoFollow: () => void;
  onSelectExecutionMode: (mode: ExecutionMode) => void;
  onStageCandidate?: (tokenId: number, source: HybridDecodeSession) => void;
  onDecodeStepToken: (tokenId: number, source: HybridDecodeSession) => void;
  onDecodeStepGreedy: () => void;
  onDecodeNavStep: (stepIndex: number) => void;
  onDecodeSwitchBranch: (branchId: string) => void;
  onDecodeReset: () => void;
  onToggleArDecodePlay?: () => void;
  onSelectArDecodeHorizon?: (horizon: ArDecodeHorizon) => void;
  // V4 / V5 Optional Callbacks (backward-compatible prior to Wave 3 main.ts wiring)
  onTourBeatPrev?: () => void;
  onTourBeatNext?: () => void;
  onTourJumpBeat?: (beatIndex: number) => void;
  onTourResumeBeat?: () => void;
  onTourRefitBeat?: () => void;
  onTourToggleBeatPlay?: () => void;
  onSelectEmbeddingToken?: (tokenIdx: number) => void;
  onSelectOutputToken?: (tokenIdx: number) => void;
  onNavigateAdjacentBay?: (neighbor: CrossBayNeighbor) => void;
  onReplaySpineWave?: () => void;
  // RC3 Optional Spine Replay Mode / HUD Callbacks (backward-compatible)
  readonly onReplaySpineWaveMode?: (mode: SpineWaveMode) => void;
  readonly onToggleSpineWavePause?: () => void;
  readonly onDismissSpineWaveHud?: () => void;
}

export type UiCallbacks = ControlsCallbacks;

interface SectionCopy {
  readonly title: string;
  readonly badge: string;
  readonly body: string;
  readonly specs: readonly string[];
  readonly inspectKind?: BayKind;
}

// Pinned safetensors headers, including correction biases and quantization
// scales. These decimal payload sizes are independent of sequence state.
const checkpointBytes = {
  bf77c3174f68ad409e1c2aa60daeb46e32d1c606: 63_155_892_352,
  '9bee19446c0dfd01f356e10979d225b2a6621944': 32_679_949_312,
} as const;
const SHARED_EXPERT_NOTE =
  'Shared expert width 3,712 (= 2 × 1,856 in NVIDIA paper, fused in checkpoint)';

const SECTION_SHORT_LABELS: Record<TocSectionId, string> = {
  overview: 'Overview',
  embedding: 'Embedding',
  mamba: 'Mamba-2 (×23)',
  moe: 'MoE 128+1 (×23)',
  gqa: 'GQA Attention (×6)',
  kv_fp8: 'KV Cache & FP8',
  output: 'Output',
};

const COMPACT_VIEWPORT_HEIGHT_PX = 840;

const SECTION_COPY: Record<TocSectionId, SectionCopy> = {
  overview: {
    title: '52-Layer Hybrid Architecture',
    badge: '23 Mamba-2 · 23 MoE · 6 GQA',
    body:
      'Nemotron 3 Nano replaces most quadratic attention blocks with linear-time Mamba-2 state-space layers and sparse Mixture-of-Experts banks. Only six bays (06, 13, 20, 27, 34, 43) accumulate K/V token history, while a continuous 2,688-channel emerald residual stream carries hidden state top to bottom.',
    specs: [
      PARAMETER_CAPTION,
      'Figure 2 layout: 01–35 [M·E·M·E·M·*·E] ×5 · 36–41 [M·E] ×3 · 42–44 [M·*·E] ×1 · 45–52 [M·E] ×4',
      'Pre-RMSNorm · NoPE (no rotary position embedding) · Untied 131,072-token output head',
    ],
  },
  embedding: {
    title: 'Token Embedding Matrix',
    badge: '131,072 × 2,688',
    body:
      'Each input token ID looks up one 2,688-dimensional row from the embedding table and injects it directly into the emerald residual stream on the right. Because embeddings are untied from the final LM head, input and output projections maintain independent parameters.',
    specs: [
      'Vocab size: 131,072 · Hidden width: 2,688 · Tie word embeddings: false',
      PARAMETER_CAPTION,
    ],
  },
  mamba: {
    title: 'Mamba-2 Recurrent Layers',
    badge: '23 bays · Fixed-size state',
    body:
      'Each Mamba-2 layer updates a four-slot causal Conv1D buffer and a square cyan-speckled state-space register in place. Scrubbing the token count shifts the register cell pattern without growing memory — all 23 Mamba-2 layers together stay fixed at 47.1 MiB.',
    specs: [
      'SSM state: 64 heads × 64 channels × 128 state values (FP32 storage)',
      'Conv1D state: 6,144 channels × 4 slots (always BF16 even in FP8 Selective)',
      'Output projection: 4,096 → 2,688 after gated RMSNorm',
    ],
    inspectKind: 'M',
  },
  moe: {
    title: 'Mixture of Experts (128 + 1)',
    badge: '23 bays · 6 routed + 1 shared',
    body:
      'A 128-score sigmoid router activates exactly six routed experts per token in parallel (amber-lit tiles, width 1,856, non-gated ReLU²), leaving 122 experts idle (95.3% skipped). Beside the bank sits one always-active parallel shared expert.',
    specs: [
      'Routed experts: 6 active of 128 · width 2,688 → 1,856 → 2,688 (non-gated ReLU²)',
      SHARED_EXPERT_NOTE,
      '1.30B params/layer × 23 = 29.8B (~94% of 31.6B weights) · 0 B token cache',
    ],
    inspectKind: 'E',
  },
  gqa: {
    title: 'Grouped-Query Attention',
    badge: '6 bays · 06, 13, 20, 27, 34, 43',
    body:
      'Only six layers use full attention, standing out along the tower with periwinkle Q/K/V projection plates and two paired emerald/cyan KV-cache tracks extending forward. Thirty-two query heads share just two KV heads (16 query heads per KV pair) with NoPE.',
    specs: [
      'Q projection: 32 heads × 128 = 4,096 · K & V projections: 2 heads × 128 = 256 each',
      'Logical KV payload: +6 KiB/token in BF16 · +3 KiB/token in FP8 Selective',
      '52-layer pure GQA reference would cost +52 KiB/token (BF16) or +26 KiB/token (FP8)',
    ],
    inspectKind: '*',
  },
  kv_fp8: {
    title: 'KV Cache & FP8 Selective Mode',
    badge: 'NVIDIA §4.2 · 12 BF16 / 40 FP8',
    body:
      'Toggle FP8 Selective below to see NVIDIA’s sensitivity boundary pop: the 40 quantized layers fade to frosted slate, while the six GQA bays (06, 13, 20, 27, 34, 43) and their six immediately preceding Mamba-2 feeders (05, 12, 19, 26, 33, 42) stay vivid BF16 with warm gold borders.',
    specs: [
      'All 23 Mamba Conv1D strips remain BF16; all 23 SSM registers remain FP32 (47.1 MiB fixed)',
      'All 6 GQA KV caches switch to FP8 even beside BF16 attention bodies (+3 KiB/token)',
      'Crossover vs 52-layer GQA reference: 1,048 tokens (BF16) · 2,096 tokens (FP8)',
    ],
    inspectKind: '*',
  },
  output: {
    title: 'Final RMSNorm & Untied LM Head',
    badge: '2,688 → 131,072 logits',
    body:
      'After Bay 52 (MoE), the emerald residual stream passes through a final amber RMSNorm wafer and an untied periwinkle projection plate that maps the 2,688-channel vector into 131,072 vocabulary logits.',
    specs: [
      'Final RMSNorm (2,688) → Untied LM Head (2,688 × 131,072) → Output Logits',
      PARAMETER_CAPTION,
    ],
  },
};

export interface ControlsElements {
  sidebarTop: HTMLElement;
  sidebarTopBody: HTMLDivElement;
  sidebarTocToggle: HTMLButtonElement;
  sidebarCurrentSection: HTMLSpanElement;
  modeButtons: HTMLButtonElement[];
  tocButtons: HTMLButtonElement[];
  presetButtons: HTMLButtonElement[];
  mambaBayButtons: HTMLButtonElement[];
  mambaViewButtons: HTMLButtonElement[];
  moeBayButtons: HTMLButtonElement[];
  moeViewButtons: HTMLButtonElement[];
  gqaBayButtons: HTMLButtonElement[];
  gqaViewButtons: HTMLButtonElement[];
  miniNodes: SVGGElement[];
  tourToggleBtn: HTMLButtonElement;
  floatingToolbar: HTMLDivElement;
  towerSubbar: HTMLDivElement;
  mambaSubbar: HTMLDivElement;
  moeSubbar: HTMLDivElement;
  gqaSubbar: HTMLDivElement;
  floatingBadge: HTMLDivElement;
  orbitHint: HTMLDivElement;
  gqaMathDock: HTMLElement;
  gqaFormulaTensor: HTMLSpanElement;
  gqaFormulaCoord: HTMLSpanElement;
  gqaFormulaHead: HTMLSpanElement;
  gqaFormulaValue: HTMLSpanElement;
  gqaFormulaNoteBtn: HTMLButtonElement;
  gqaFormulaNote: HTMLDivElement;
  gqaCellClear: HTMLButtonElement;
  gqaFormulaEq: HTMLDivElement;
  gqaFormulaSub: HTMLDivElement;
  gqaStepPrev: HTMLButtonElement;
  gqaStepPlay: HTMLButtonElement;
  gqaStepNext: HTMLButtonElement;
  gqaStepPills: HTMLButtonElement[];
  gqaStepPillsList?: HTMLElement | null;
  gqaStepAutoFollow: HTMLButtonElement;
  gqaStepScrub: HTMLInputElement;
  gqaStepSubReadout?: HTMLSpanElement | null;
  editorialPanel: HTMLDivElement;
  execModeFull: HTMLButtonElement;
  execModeDecode: HTMLButtonElement;
  tokenSlider: HTMLInputElement;
  tokenDec: HTMLButtonElement;
  tokenInc: HTMLButtonElement;
  tokenValue: HTMLOutputElement;
  precisionBf16: HTMLButtonElement;
  precisionFp8: HTMLButtonElement;
  memoryReadout: HTMLDivElement;
  memoryReadoutLines: HTMLDivElement;
  memoryChartBtn: HTMLButtonElement;
  bayStepRow: HTMLDivElement;
  bayPrev: HTMLButtonElement;
  bayNext: HTMLButtonElement;
  bayClear: HTMLButtonElement;
  zoomBayBtn: HTMLButtonElement;
  fitBtn: HTMLButtonElement;
  resetBtn: HTMLButtonElement;
  shortcutsBtn: HTMLButtonElement;
  shortcutsPopover: HTMLDivElement;
  shortcutsCloseBtn: HTMLButtonElement;
  spineWaveHud?: HTMLDivElement | null;
}

export function queryControlsElements(): ControlsElements {
  const get = (id: string) => {
    const node = document.getElementById(id);
    if (!node) throw new Error(`Missing required DOM element #${id}`);
    return node;
  };
  const all = (sel: string) => Array.from(document.querySelectorAll(sel));
  const ids = {
    sidebarTop: 'sidebar-top',
    sidebarTopBody: 'sidebar-top-body',
    sidebarTocToggle: 'sidebar-toc-toggle',
    sidebarCurrentSection: 'sidebar-current-section',
    tourToggleBtn: 'tour-toggle-btn',
    floatingToolbar: 'floating-toolbar',
    towerSubbar: 'tower-subbar',
    mambaSubbar: 'mamba-subbar',
    moeSubbar: 'moe-subbar',
    gqaSubbar: 'gqa-subbar',
    floatingBadge: 'floating-badge',
    orbitHint: 'orbit-hint',
    gqaMathDock: 'gqa-math-dock',
    gqaFormulaTensor: 'gqa-formula-tensor',
    gqaFormulaCoord: 'gqa-formula-coord',
    gqaFormulaHead: 'gqa-formula-head',
    gqaFormulaValue: 'gqa-formula-value',
    gqaFormulaNoteBtn: 'gqa-formula-note-btn',
    gqaFormulaNote: 'gqa-formula-note',
    gqaCellClear: 'gqa-cell-clear',
    gqaFormulaEq: 'gqa-formula-eq',
    gqaFormulaSub: 'gqa-formula-sub',
    gqaStepPrev: 'gqa-step-prev',
    gqaStepPlay: 'gqa-step-play',
    gqaStepNext: 'gqa-step-next',
    gqaStepAutoFollow: 'gqa-step-autofollow',
    gqaStepScrub: 'gqa-step-scrub',
    editorialPanel: 'editorial-panel',
    execModeFull: 'exec-mode-full',
    execModeDecode: 'exec-mode-decode',
    tokenSlider: 'token-slider',
    tokenDec: 'token-dec',
    tokenInc: 'token-inc',
    tokenValue: 'token-value',
    precisionBf16: 'precision-bf16',
    precisionFp8: 'precision-fp8',
    memoryReadout: 'memory-readout',
    memoryReadoutLines: 'memory-readout-lines',
    memoryChartBtn: 'memory-chart-btn',
    bayStepRow: 'bay-step-row',
    bayPrev: 'bay-prev',
    bayNext: 'bay-next',
    bayClear: 'bay-clear',
    zoomBayBtn: 'zoom-bay-btn',
    fitBtn: 'fit-btn',
    resetBtn: 'reset-btn',
    shortcutsBtn: 'shortcuts-btn',
    shortcutsPopover: 'shortcuts-popover',
    shortcutsCloseBtn: 'shortcuts-close',
  };
  const out: Record<string, unknown> = {};
  for (const [k, id] of Object.entries(ids)) out[k] = get(id);
  for (const [k, sel] of [
    ['modeButtons', '.mode-btn[data-mode]'],
    ['tocButtons', '.toc-btn[data-section]'],
    ['presetButtons', '.pill-btn[data-preset]'],
    ['mambaBayButtons', '[data-mamba-bay]'],
    ['mambaViewButtons', '[data-mamba-view]'],
    ['moeBayButtons', '[data-moe-bay]'],
    ['moeViewButtons', '[data-moe-view]'],
    ['gqaBayButtons', '[data-gqa-bay]'],
    ['gqaViewButtons', '[data-gqa-view]'],
    ['miniNodes', '.mini-node[data-mini-section]'],
    ['gqaStepPills', '[data-gqa-step]'],
  ]) out[k] = all(sel);
  out.gqaStepPillsList = document.getElementById('gqa-step-pills');
  out.gqaStepSubReadout = document.getElementById('gqa-step-sub-readout');
  out.spineWaveHud = document.getElementById('spine-wave-hud');
  return out as unknown as ControlsElements;
}

/**
 * Build the sidebar editorial panel cache key. Includes effective cutaway token, head, and expert
 * from `activeCutaway` so hovering or clicking across different tokens/heads within the same tensor
 * or part always refreshes the sidebar Recurrence controls, head grid, and `partCatalog` specs.
 */
interface MoeSidebarWeightReveal {
  readonly masked: boolean;
  readonly activeSlot: number;
  readonly isActiveSlotFinal: boolean;
  readonly termBucket: number;
}

function resolveMoeSidebarWeightReveal(
  state: SceneState,
  cutaway: CutawaySceneGeometry | null,
): MoeSidebarWeightReveal {
  const sim = cutaway?.moeSim ?? null;
  const topK = sim?.topK ?? MOE_SIM_CONFIG.topK;
  const revealMaskActive =
    state.moeStepperActive && !state.reducedMotion && state.moeStepperStep <= 2;

  if (!revealMaskActive) {
    return { masked: false, activeSlot: topK, isActiveSlotFinal: true, termBucket: -1 };
  }

  if (state.moeStepperStep < 2) {
    return { masked: true, activeSlot: -1, isActiveSlotFinal: false, termBucket: -1 };
  }

  const hasDirectCellOverride =
    state.moeHoveredCell !== null || state.moeSelectedCell !== null;

  if (!sim) {
    const clampedP = Math.max(0, Math.min(0.9999, state.moeStepperSubProgress));
    const activeSlot = Math.min(topK - 1, Math.floor(clampedP * topK));
    const settled =
      hasDirectCellOverride ||
      !Number.isFinite(state.moeStepperSubProgress) ||
      state.moeStepperSubProgress >= 0.999;
    const termP = settled ? 1 : computeSubCellFraction(clampedP, topK);
    const termBucket =
      termP >= 0.999 ? -1 : Math.min(topK - 1, Math.floor(Math.max(0, termP) * topK));
    const isActiveSlotFinal = termBucket < 0 || termBucket === topK - 1;
    return { masked: true, activeSlot, isActiveSlotFinal, termBucket };
  }

  const focusTok = Math.min(
    sim.tokens - 1,
    cutaway?.moeStats?.focusToken ?? Math.max(0, sim.tokens - 1),
  );
  const focusExp =
    cutaway?.moeStats?.focusExpert ??
    cutaway?.moeStats?.activeExpertIds[0] ??
    sim.topk_indices[focusTok * sim.topK];

  const activeRankMap = new Map<number, number>();
  for (let j = 0; j < sim.topK; j++) {
    activeRankMap.set(sim.topk_indices[focusTok * sim.topK + j], j);
  }

  const cutawayFormulaCell: MoeCellRef | null =
    cutaway?.kind === 'cutaway_moe' &&
    cutaway.activeFormula &&
    'cell' in cutaway.activeFormula
      ? ((cutaway.activeFormula as { readonly cell?: MoeCellRef }).cell ?? null)
      : null;
  const activeCell: MoeCellRef =
    cutawayFormulaCell ??
    resolveMoeStepperCellForAccum(sim, 2, state.moeStepperSubProgress, focusTok, focusExp);

  const [, colFrontier] = computeMoeSheetReveal(
    {
      enabled: true,
      step: 2,
      activeCell,
      focusToken: focusTok,
      focusExpert: focusExp,
      activeRankMap,
      sim,
      pulsePhase: 0,
    },
    'topk_weights',
  );
  const activeSlot = Math.max(0, Math.min(sim.topK - 1, Math.round(colFrontier)));

  let accum = cutaway?.focusedAccumulation ?? null;
  const cutawayHasSettledTopkReveal =
    cutaway?.kind === 'cutaway_moe' &&
    cutaway.sheetRevealData !== undefined &&
    cutawayFormulaCell?.tensor === 'topk_weights' &&
    cutaway.focusedAccumulation === null;

  if (!accum && !cutawayHasSettledTopkReveal) {
    const termP = resolveMoeAccumTermProgress(
      sim,
      2,
      state.moeStepperSubProgress,
      true,
      false,
      hasDirectCellOverride,
    );
    accum = computeMoeFocusedAccumulation(sim, activeCell, 2, termP, focusTok, focusExp);
  }

  const isActiveSlotFinal = accum ? accum.isFinal : true;
  const termBucket = accum ? accum.currentTermIndex : -1;
  return { masked: true, activeSlot, isActiveSlotFinal, termBucket };
}

export function computeEditorialCacheKey(
  state: SceneState,
  activeCutaway: CutawaySceneGeometry | null,
  activeExecution: HybridExecutionResult | null = null,
  boundaryInspectToken: number | null = null,
  decodeSession: HybridDecodeSession | null = null,
  selectedCandidateTokenId: number | null = null,
): string {
  const isTower = state.mode === 'tower';
  const activeBayId = isTower ? state.hoveredBay ?? state.selectedBay : null;
  const activePart = !isTower ? state.hoveredPart ?? state.selectedPart : null;
  const effMambaHead = activeCutaway?.mambaStats?.activeHead ?? state.mambaActiveHead;
  const effMambaTok =
    activeCutaway?.mambaStats?.stateTokenIndex ?? state.mambaStateToken ?? 'last';
  const effMoeTok = activeCutaway?.moeStats?.focusToken ?? state.moeFocusToken ?? 'last';
  const effMoeExp = activeCutaway?.moeStats?.focusExpert ?? state.moeActiveExpert ?? 'top0';
  const effGqaG0 = activeCutaway?.gqaStats?.activeGroup0Head ?? state.gqaActiveGroup0Head;
  const effGqaG1 = activeCutaway?.gqaStats?.activeGroup1Head ?? state.gqaActiveGroup1Head;
  const execKey = activeExecution ? activeExecution.executionId : 'standalone';
  const decodeKey = decodeSession
    ? (() => {
        const activeBranch = getActiveDecodeBranch(decodeSession);
        const activeStep = getActiveDecodeStep(decodeSession);
        return `${decodeSession.activeBranchId}:${decodeSession.activeStepIndex}/${activeBranch.steps.length}:${decodeSession.maxTokens}:${state.arDecodePlaying ? 'arp1' : 'arp0'}:${decodeSession.branches.size}:${activeStep.stepExecutionId}:${activeStep.provenance.nextStateDigest}:cand${selectedCandidateTokenId ?? 'g'}`;
      })()
    : 'full';
  const boundTok =
    isTower || state.mode === 'cutaway_embedding' || state.mode === 'cutaway_output'
      ? (boundaryInspectToken ?? 'last')
      : 'na';
  const tourKey = state.tourActive
    ? `tour:${state.tourChapter}:b${state.tourBeat}:${state.tourExploring ? 'exp' : 'guided'}`
    : 'free';
  const waveKey = `${state.spineWaveMode}:${state.spineWaveProgress !== null ? 'wave' : 'idle'}`;
  const stepPlayKey =
    state.mode === 'cutaway_mamba'
      ? (state.mambaStepperPlaying ? 'sp1' : 'sp0')
      : state.mode === 'cutaway_moe'
        ? (state.moeStepperPlaying ? 'sp1' : 'sp0')
        : state.mode === 'cutaway_gqa'
          ? (state.gqaStepperPlaying ? 'sp1' : 'sp0')
          : state.mode === 'cutaway_embedding' || state.mode === 'cutaway_output'
            ? (state.bookendStepperPlaying ? 'sp1' : 'sp0')
            : 'sp0';
  const moeRevealKey =
    state.mode === 'cutaway_moe'
      ? (() => {
          const rev = resolveMoeSidebarWeightReveal(state, activeCutaway);
          if (!rev.masked) {
            return `mr0:a${state.moeStepperActive ? 1 : 0}:s${state.moeStepperStep}:rm${state.reducedMotion ? 1 : 0}`;
          }
          if (state.moeStepperStep < 2) {
            return `mr1:s${state.moeStepperStep}:rm0`;
          }
          const topK = activeCutaway?.moeSim?.topK ?? MOE_SIM_CONFIG.topK;
          const clampedP = Math.max(0, Math.min(0.9999, state.moeStepperSubProgress));
          const stateSlot = Math.min(topK - 1, Math.floor(clampedP * topK));
          const stateBucket = activeCutaway?.moeSim
            ? moeAccumTermBucket(
                activeCutaway.moeSim,
                2,
                resolveMoeAccumTermProgress(
                  activeCutaway.moeSim,
                  2,
                  state.moeStepperSubProgress,
                  true,
                  false,
                  state.moeHoveredCell !== null || state.moeSelectedCell !== null,
                ),
              )
            : state.moeStepperSubProgress >= 0.999
              ? -1
              : Math.min(
                  topK - 1,
                  Math.floor(Math.max(0, computeSubCellFraction(clampedP, topK)) * topK),
                );
          return `mr1:s2:sl${rev.activeSlot}:f${rev.isActiveSlotFinal ? 1 : 0}:b${rev.termBucket}:ps${stateSlot}:pb${stateBucket}`;
        })()
      : 'mrna';
  return `${state.executionMode}:${decodeKey}:${tourKey}:${waveKey}:${stepPlayKey}:${moeRevealKey}:${execKey}:${boundTok}:${state.mode}:et${state.embeddingFocusToken}:ot${state.outputFocusToken}:${state.mambaBayId}:${effMambaHead}:${effMambaTok}:${state.mambaStateToken ?? 'last'}:${state.mambaTemporalPlaying ? 'tplay' : 'tpause'}:${state.moeBayId}:${effMoeTok}:${effMoeExp}:${state.moeTokenCycling ? 'mplay' : 'mpause'}:${state.gqaBayId}:${effGqaG0}:${effGqaG1}:${activeCutaway?.gqaStats?.selectedQueryHead}:${state.section}:${activeBayId ?? 'none'}:${state.selectedBay ?? 'none'}:${activePart ?? 'none'}:${state.selectedPart ?? 'none'}:${state.precision}:${state.tokens}`;
}

interface SpineWaveHudNodes {
  readonly dot: HTMLSpanElement;
  readonly title: HTMLSpanElement;
  readonly rms: HTMLSpanElement;
  readonly pauseBtn: HTMLButtonElement;
  readonly closeBtn: HTMLButtonElement;
  readonly detail: HTMLDivElement;
  readonly fill: HTMLDivElement;
  readonly disclaimer: HTMLSpanElement;
  readonly pct: HTMLSpanElement;
}

const SPINE_WAVE_STAGE_CLASSES: readonly string[] = [
  'is-embedding',
  'is-mamba',
  'is-moe',
  'is-gqa',
  'is-final_norm',
  'is-final-norm',
  'is-output',
];

export class MacroControls {
  private readonly spec: NemotronSpec;
  private readonly els: ControlsElements;
  private readonly cb: ControlsCallbacks;
  private syncExecution!: (mode: ExecutionMode) => void;
  private syncPrecision!: (mode: PrecisionMode) => void;
  private readonly cleanupFns: (() => void)[] = [];

  private lastReadoutKey = '';
  private lastEditorialKey = '';
  private boundaryInspectToken: number | null = null;
  private bookend: { step: number | null; progress: number } | null = null;
  private selectedCandidateTokenId: number | null = null;
  private tocCompactUserOverride: boolean | null = null;
  private isSidebarTopCompact = false;
  private lastSyncedState: SceneState | null = null;
  private lastSyncedCutaway: CutawaySceneGeometry | null = null;
  private lastSyncedExecution: HybridExecutionResult | null = null;
  private lastSyncedDecodeSession: HybridDecodeSession | null = null;
  private spineWaveHudNodes: SpineWaveHudNodes | null = null;
  private wasShortcutsOpen = false;
  private shortcutsPreviouslyFocused: HTMLElement | null = null;
  private lastStepperProgressPct = '';

  constructor(spec: NemotronSpec, els: ControlsElements, cb: ControlsCallbacks) {
    this.spec = spec;
    this.els = els;
    this.cb = cb;
    this.bindEvents();
    this.applySidebarCompactState('full_sequence');
  }

  private on<K extends keyof HTMLElementEventMap>(
    el: Element,
    type: K,
    handler: (ev: HTMLElementEventMap[K]) => void,
  ): void {
    el.addEventListener(type, handler as EventListener);
    this.cleanupFns.push(() => el.removeEventListener(type, handler as EventListener));
  }

  private computeDesiredCompact(executionMode: ExecutionMode): boolean {
    if (this.tocCompactUserOverride !== null) {
      return this.tocCompactUserOverride;
    }
    const viewportH = typeof window !== 'undefined' ? window.innerHeight : 900;
    return viewportH <= COMPACT_VIEWPORT_HEIGHT_PX || executionMode === 'ar_decode';
  }

  private applySidebarCompactState(executionMode: ExecutionMode): void {
    const compact = this.computeDesiredCompact(executionMode);
    this.isSidebarTopCompact = compact;
    this.els.sidebarTop.classList.toggle('is-compact', compact);
    this.els.sidebarTopBody.hidden = compact;
    this.els.sidebarTocToggle.setAttribute('aria-expanded', String(!compact));
  }

  private bindEvents(): void {
    this.on(this.els.sidebarTocToggle, 'click', () => {
      this.tocCompactUserOverride = !this.isSidebarTopCompact;
      this.applySidebarCompactState(this.lastSyncedState?.executionMode ?? 'full_sequence');
    });

    if (typeof window !== 'undefined') {
      const onResize = () => {
        if (this.tocCompactUserOverride === null) {
          this.applySidebarCompactState(this.lastSyncedState?.executionMode ?? 'full_sequence');
        }
      };
      window.addEventListener('resize', onResize);
      this.cleanupFns.push(() => window.removeEventListener('resize', onResize));
    }

    const bindTablist = (
      btns: HTMLButtonElement[],
      container: HTMLElement | null | undefined,
      onSelect: (tab: HTMLButtonElement, idx: number) => void,
    ) => {
      const host = container ?? btns[0]?.parentElement ?? (btns[0]?.parentNode as HTMLElement | null) ?? null;
      const onKey = (ev: KeyboardEvent) => handleTablistKeydown(btns, ev, onSelect);
      if (host) this.on(host, 'keydown', onKey);
      else for (const btn of btns) this.on(btn, 'keydown', onKey);
    };

    const activateModeBtn = (btn: HTMLButtonElement) => {
      const m = btn.dataset.mode ?? btn.dataset.view;
      if (
        m === 'tower' || m === 'cutaway_embedding' || m === 'cutaway_mamba' ||
        m === 'cutaway_moe' || m === 'cutaway_gqa' || m === 'cutaway_output'
      ) {
        this.cb.onSelectMode(m);
      }
    };
    for (const btn of this.els.modeButtons) {
      this.on(btn, 'click', () => activateModeBtn(btn));
    }
    bindTablist(this.els.modeButtons, null, (tab) => activateModeBtn(tab));

    const bindSectionBtns = (nodes: readonly Element[], key: 'section' | 'preset' | 'miniSection') => {
      for (const node of nodes) {
        this.on(node, 'click', () => {
          const sec = (node as HTMLElement).dataset[key] as TocSectionId | undefined;
          if (sec) this.cb.onSelectSection(sec);
        });
      }
    };
    const bindBayBtns = <T extends number>(
      btns: readonly HTMLButtonElement[],
      key: 'mambaBay' | 'moeBay' | 'gqaBay',
      valid: readonly [T, T],
      cb: (id: T) => void,
    ) => {
      for (const btn of btns) {
        this.on(btn, 'click', () => {
          const id = Number.parseInt(btn.dataset[key] ?? String(valid[0]), 10);
          if (id === valid[0] || id === valid[1]) cb(id as T);
        });
      }
    };
    const bindViewBtns = (
      btns: readonly HTMLButtonElement[],
      key: 'mambaView' | 'moeView' | 'gqaView',
      cb: (v: GqaViewAngle) => void,
    ) => {
      for (const btn of btns) {
        this.on(btn, 'click', () => {
          const v = btn.dataset[key] as GqaViewAngle | undefined;
          if (v === 'three_quarter' || v === 'near_plan') cb(v);
        });
      }
    };
    bindSectionBtns(this.els.tocButtons, 'section');
    bindSectionBtns(this.els.presetButtons, 'preset');
    bindSectionBtns(this.els.miniNodes, 'miniSection');
    bindBayBtns(this.els.mambaBayButtons, 'mambaBay', [1, 42], (id) => this.cb.onSelectMambaBay(id));
    bindViewBtns(this.els.mambaViewButtons, 'mambaView', (v) => this.cb.onSelectMambaView(v));
    bindBayBtns(this.els.moeBayButtons, 'moeBay', [2, 52], (id) => this.cb.onSelectMoeBay(id));
    bindViewBtns(this.els.moeViewButtons, 'moeView', (v) => this.cb.onSelectMoeView(v));
    bindBayBtns(this.els.gqaBayButtons, 'gqaBay', [6, 43], (id) => this.cb.onSelectGqaBay(id));
    bindViewBtns(this.els.gqaViewButtons, 'gqaView', (v) => this.cb.onSelectGqaView(v));

    this.on(this.els.tokenSlider, 'input', () => {
      const val = Number.parseInt(this.els.tokenSlider.value, 10);
      if (Number.isFinite(val)) {
        this.cb.onTokensChange(Math.max(MIN_TOKENS, Math.min(MAX_TOKENS, val)));
      }
    });

    this.on(this.els.tokenDec, 'click', () => {
      const cur = Number.parseInt(this.els.tokenSlider.value, 10) || 8;
      this.cb.onTokensChange(Math.max(MIN_TOKENS, cur - 1));
    });

    this.on(this.els.tokenInc, 'click', () => {
      const cur = Number.parseInt(this.els.tokenSlider.value, 10) || 8;
      this.cb.onTokensChange(Math.min(MAX_TOKENS, cur + 1));
    });

    this.syncExecution = bindRadios([this.els.execModeFull, this.els.execModeDecode],
      ['full_sequence', 'ar_decode'], this.cb.onSelectExecutionMode, this.cleanupFns);
    this.syncPrecision = bindRadios([this.els.precisionBf16, this.els.precisionFp8],
      ['bf16', 'fp8_selective'], this.cb.onPrecisionChange, this.cleanupFns);

    this.on(this.els.fitBtn, 'click', () => this.cb.onFitAll());
    this.on(this.els.zoomBayBtn, 'click', () => this.cb.onZoomSelectedBay());
    this.on(this.els.resetBtn, 'click', () => this.cb.onReset());

    this.on(this.els.bayPrev, 'click', () => this.cb.onStepBay(-1));
    this.on(this.els.bayNext, 'click', () => this.cb.onStepBay(1));
    this.on(this.els.bayClear, 'click', () => this.cb.onClearSelection());

    this.on(this.els.tourToggleBtn, 'click', () => this.cb.onTourToggle());
    this.on(this.els.memoryChartBtn, 'click', () => this.cb.onToggleMemoryChart());
    this.on(this.els.shortcutsBtn, 'click', () => this.cb.onToggleShortcuts());
    this.on(this.els.shortcutsCloseBtn, 'click', () => this.cb.onCloseShortcuts());

    this.on(this.els.gqaStepPrev, 'click', () => this.cb.onGqaStepPrev());
    this.on(this.els.gqaStepPlay, 'click', () => this.cb.onGqaStepTogglePlay());
    this.on(this.els.gqaStepNext, 'click', () => this.cb.onGqaStepNext());
    this.on(this.els.gqaStepAutoFollow, 'click', () => this.cb.onToggleAutoFollow());
    this.on(this.els.gqaCellClear, 'click', () => this.cb.onGqaClearCell());
    this.on(this.els.gqaFormulaNoteBtn, 'click', (ev) => {
      ev.stopPropagation();
      const willOpen = this.els.gqaFormulaNote.hidden;
      this.els.gqaFormulaNote.hidden = !willOpen;
      this.els.gqaFormulaNoteBtn.setAttribute('aria-expanded', String(willOpen));
      this.els.gqaFormulaNoteBtn.classList.toggle('is-open', willOpen);
    });
    const onDocPointerDown = (ev: PointerEvent) => {
      const tgt = ev.target as Node | null;
      if (!this.els.gqaFormulaNote.hidden) {
        const insideNote =
          tgt &&
          (this.els.gqaFormulaNote.contains(tgt) || this.els.gqaFormulaNoteBtn.contains(tgt));
        if (!insideNote) {
          this.closeFormulaNotePopover();
        }
      }
      if (!this.els.shortcutsPopover.hidden) {
        const insideShortcuts =
          tgt &&
          (this.els.shortcutsPopover.contains(tgt) || this.els.shortcutsBtn.contains(tgt));
        if (!insideShortcuts) {
          this.cb.onCloseShortcuts();
        }
      }
    };
    document.addEventListener('pointerdown', onDocPointerDown);
    this.cleanupFns.push(() => document.removeEventListener('pointerdown', onDocPointerDown));

    this.on(this.els.shortcutsPopover, 'keydown', (ev) => {
      if (this.els.shortcutsPopover.hidden) return;
      handleModalTabTrap(this.els.shortcutsPopover, ev);
    });
    const onDocShortcutsKeydown = (ev: KeyboardEvent) => {
      if (!this.wasShortcutsOpen || this.els.shortcutsPopover.hidden || ev.defaultPrevented) return;
      handleModalTabTrap(this.els.shortcutsPopover, ev);
    };
    document.addEventListener('keydown', onDocShortcutsKeydown);
    this.cleanupFns.push(() => document.removeEventListener('keydown', onDocShortcutsKeydown));

    for (const btn of this.els.gqaStepPills) {
      this.on(btn, 'click', () => {
        const step = Number.parseInt(btn.dataset.gqaStep ?? '0', 10);
        if (Number.isFinite(step)) this.cb.onGqaStepSelect(step);
      });
    }
    bindTablist(this.els.gqaStepPills, this.els.gqaStepPillsList, (tab, tabIdx) => {
      const step = Number.parseInt(tab.dataset.gqaStep ?? String(tabIdx), 10);
      if (Number.isFinite(step)) this.cb.onGqaStepSelect(step);
    });
    bindRange(this.els.gqaStepScrub, value => this.cb.onGqaStepScrub(value / 100), this.cleanupFns);
  }

  closeFormulaNotePopover(): boolean {
    if (this.els.gqaFormulaNote.hidden) return false;
    this.els.gqaFormulaNote.hidden = true;
    this.els.gqaFormulaNoteBtn.setAttribute('aria-expanded', 'false');
    this.els.gqaFormulaNoteBtn.classList.remove('is-open');
    return true;
  }

  sync(
    state: SceneState,
    activeCutaway: CutawaySceneGeometry | null = null,
    autoFollowManualPaused = false,
    activeExecution: HybridExecutionResult | null = null,
    decodeSession: HybridDecodeSession | null = null,
    candidate: number | null = null,
    bookend: MacroControls['bookend'] = null,
  ): void {
    this.bookend = bookend;
    if (this.lastSyncedDecodeSession !== decodeSession) {
      this.boundaryInspectToken = null;
      this.lastEditorialKey = '';
    }
    this.lastSyncedState = state;
    this.selectedCandidateTokenId = candidate;
    this.lastSyncedCutaway = activeCutaway;
    this.lastSyncedExecution = activeExecution;
    this.lastSyncedDecodeSession = decodeSession;
    if (this.boundaryInspectToken !== null && this.boundaryInspectToken >= state.tokens) {
      this.boundaryInspectToken = state.tokens - 1;
    }
    // Active View Mode Switcher (all 6 ViewModes: tower + 5 cutaways)
    for (const btn of this.els.modeButtons) {
      const btnMode = btn.dataset.mode ?? btn.dataset.view;
      const isAct = btnMode === state.mode;
      btn.classList.toggle('is-active', isAct);
      btn.setAttribute('aria-selected', String(isAct));
      btn.setAttribute('tabindex', isAct ? '0' : '-1');
    }

    // Contextual sub-bars
    this.els.towerSubbar.hidden = state.mode !== 'tower';
    this.els.mambaSubbar.hidden = state.mode !== 'cutaway_mamba';
    this.els.moeSubbar.hidden = state.mode !== 'cutaway_moe';
    this.els.gqaSubbar.hidden = state.mode !== 'cutaway_gqa';

    // Mamba, MoE & GQA representative bay & camera view toggles
    for (const [btns, attr, val] of [
      [this.els.mambaBayButtons, 'mambaBay', String(state.mambaBayId)],
      [this.els.mambaViewButtons, 'mambaView', state.mambaViewAngle],
      [this.els.moeBayButtons, 'moeBay', String(state.moeBayId)],
      [this.els.moeViewButtons, 'moeView', state.moeViewAngle],
      [this.els.gqaBayButtons, 'gqaBay', String(state.gqaBayId)],
      [this.els.gqaViewButtons, 'gqaView', state.gqaViewAngle],
    ] as const) {
      for (const btn of btns) btn.classList.toggle('is-active', btn.dataset[attr] === val);
    }

    // Floating corner badge & orbit hint (hidden when shared live Math Dock occupies bottom)
    const usesLiveMathDock = state.mode !== 'tower';
    this.els.floatingBadge.hidden = usesLiveMathDock;
    this.els.orbitHint.hidden = usesLiveMathDock;
    this.els.gqaMathDock.hidden = !usesLiveMathDock;

    if (!usesLiveMathDock) {
      this.closeFormulaNotePopover();
      setPressed(this.els.gqaStepPlay, false);
    } else {
      this.syncMathDock(state, activeCutaway, autoFollowManualPaused, decodeSession, activeExecution);
    }

    this.els.floatingBadge.textContent =
      state.mode === 'tower'
        ? 'Nemotron 3 Nano 30B-A3B · 3.2B active'
        : state.mode === 'cutaway_embedding'
          ? 'Cutaway: Embedding (NoPE) · 131,072 × 2,688 Untied'
          : state.mode === 'cutaway_mamba'
            ? state.mambaBayId === 42
              ? 'Cutaway: Mamba-2 · Bay 42 Feeder (BF16 §4.2)'
              : 'Cutaway: Mamba-2 · Bay 01 (47.1 MiB fixed state)'
            : state.mode === 'cutaway_moe'
              ? state.moeBayId === 52
                ? 'Cutaway: MoE 128+1 · Bay 52 Final MoE (6 Active + Shared 3,712)'
                : 'Cutaway: MoE 128+1 · Bay 02 (6 Active + Shared 3,712)'
              : state.mode === 'cutaway_output'
                ? 'Cutaway: Output & Untied LM Head · 2,688 → 131,072'
                : `Cutaway: GQA Attention · Bay ${formatBayId(state.gqaBayId)} (32Q / 2KV, NoPE)`;

    // Sync active TOC & mini-diagram highlight
    const effectiveSection = (
      state.mode.startsWith('cutaway_') ? state.mode.slice(8) : state.section
    ) as TocSectionId;

    for (const btn of this.els.tocButtons) {
      btn.classList.toggle('is-active', btn.dataset.section === effectiveSection);
    }
    this.els.sidebarCurrentSection.textContent = SECTION_SHORT_LABELS[effectiveSection];
    this.applySidebarCompactState(state.executionMode);
    for (const btn of this.els.presetButtons) {
      btn.classList.toggle('is-active', btn.dataset.preset === state.section);
    }
    for (const node of this.els.miniNodes) {
      node.classList.toggle('is-active', node.dataset.miniSection === effectiveSection);
    }

    // Execution mode toggle (Full Sequence vs Cached Incremental AR Decode)
    const isArDecode = state.executionMode === 'ar_decode';
    this.syncExecution(state.executionMode);

    // Scrubber & precision (scrubber follows active decode sequence length in AR Decode mode)
    const maxTok = isArDecode && decodeSession ? decodeSession.maxTokens : MAX_TOKENS;
    const maxTokStr = String(maxTok);
    if (this.els.tokenSlider.max !== maxTokStr) {
      this.els.tokenSlider.max = maxTokStr;
    }
    const tokenStr = String(state.tokens);
    if (this.els.tokenSlider.value !== tokenStr) {
      this.els.tokenSlider.value = tokenStr;
    }
    this.els.tokenValue.textContent = isArDecode
      ? `${state.tokens} / ${maxTok} (AR)`
      : `${state.tokens} / ${MAX_TOKENS}`;
    this.els.tokenSlider.disabled = isArDecode;
    this.els.tokenDec.disabled = isArDecode || state.tokens <= MIN_TOKENS;
    this.els.tokenInc.disabled = isArDecode || state.tokens >= MAX_TOKENS;

    this.syncPrecision(state.precision);

    // Zoom bay button (hidden when disabled or no bay selected) & bay stepping row (Tower only)
    const isTower = state.mode === 'tower';
    const hasPinnedBay = isTower && state.selectedBay !== null;

    this.els.zoomBayBtn.hidden = !hasPinnedBay;
    this.els.zoomBayBtn.disabled = !hasPinnedBay;
    this.els.zoomBayBtn.textContent = hasPinnedBay
      ? `Zoom Bay ${formatBayId(state.selectedBay!)}`
      : 'Zoom Bay';

    this.els.bayPrev.hidden = !isTower;
    this.els.bayNext.hidden = !isTower;
    this.els.bayClear.hidden = !hasPinnedBay;
    this.els.bayClear.textContent = 'Clear';
    this.els.bayStepRow.hidden = !isTower;

    // Guided Tour header toggle button (V5 22-beat readout)
    const activeBeat = getWalkthroughBeat(state.tourBeat);
    this.els.tourToggleBtn.classList.toggle('is-active', state.tourActive);
    this.els.tourToggleBtn.textContent = state.tourActive
      ? `Beat ${activeBeat.id} · ${activeBeat.index + 1}/${WALKTHROUGH_BEAT_COUNT}`
      : 'Guided Tour';
    this.els.tourToggleBtn.title = state.tourActive
      ? `Guided Tour · Beat ${activeBeat.id} (Tour ${activeBeat.index + 1}/${WALKTHROUGH_BEAT_COUNT}) — click to toggle`
      : 'Start 22-beat guided walkthrough';

    // Memory Scaling chart trigger highlight (Beat 7.4 + active open state)
    const highlightChartBtn =
      state.tourActive && Boolean(activeBeat.highlightMemoryChart) && !state.memoryChartOpen;
    this.els.memoryChartBtn.classList.toggle('is-open', state.memoryChartOpen);
    this.els.memoryChartBtn.classList.toggle('is-highlighted', highlightChartBtn);
    this.els.memoryChartBtn.setAttribute('aria-expanded', String(state.memoryChartOpen));

    // Shortcuts popover (focus capture on open, focus restore on close — PR-17)
    const wasShortcutsOpen = this.wasShortcutsOpen;
    this.wasShortcutsOpen = state.shortcutsOpen;
    this.els.shortcutsBtn.classList.toggle('is-active', state.shortcutsOpen);
    this.els.shortcutsBtn.setAttribute('aria-expanded', String(state.shortcutsOpen));
    this.els.shortcutsPopover.hidden = !state.shortcutsOpen;
    if (state.shortcutsOpen && !wasShortcutsOpen) {
      const active =
        typeof document !== 'undefined'
          ? (document.activeElement as HTMLElement | null)
          : null;
      this.shortcutsPreviouslyFocused =
        active && typeof active.focus === 'function' ? active : null;
      if (typeof this.els.shortcutsCloseBtn.focus === 'function') {
        this.els.shortcutsCloseBtn.focus();
      }
    } else if (!state.shortcutsOpen && wasShortcutsOpen) {
      const prev = this.shortcutsPreviouslyFocused;
      this.shortcutsPreviouslyFocused = null;
      restoreFocusIfConnected(prev);
    }

    // Memory readout (with Part A #4 static weights vs dynamic sequence cache clarification!)
    const readoutKey = `${state.tokens}:${state.precision}`;
    if (readoutKey !== this.lastReadoutKey) {
      this.lastReadoutKey = readoutKey;
      const mem = memoryFor(this.spec, state.tokens, state.precision);
      const fmt = formatMemoryReadout(mem);
      const revision = state.precision === 'bf16'
        ? 'bf77c3174f68ad409e1c2aa60daeb46e32d1c606' : '9bee19446c0dfd01f356e10979d225b2a6621944';
      const bytes = checkpointBytes[revision];
      const gate = macroWeightPrecision(this.spec.bays[1], state.precision).router.toUpperCase();

      const e = this.els;
      this.els.memoryReadoutLines.innerHTML = '';
      const rows = [
        { text: fmt.mambaText, cls: 'readout-line readout-fixed' },
        { text: fmt.kvText, cls: 'readout-line readout-kv' },
        { text: fmt.referenceText, cls: 'readout-line readout-ref' },
        {
          text: `Weights · ${state.precision === 'bf16' ? 'BF16' : 'FP8 Selective'} · ${(bytes / 1e9).toFixed(2)} GB`,
          cls: 'readout-line readout-weights',
          title: `Tensor payload ${bytes} B (${revision}) · pre-norm BF16 · gate ${gate} · excludes sequence state`,
        },
      ];
      for (const r of rows) {
        const div = el('div', r.cls, r.text);
        if (r.title) div.title = r.title;
        e.memoryReadoutLines.appendChild(div);
      }
    }

    // Middle editorial panel
    const activeBayId = isTower ? state.hoveredBay ?? state.selectedBay : null;
    const activePart = !isTower ? state.hoveredPart ?? state.selectedPart : null;
    const editorialKey = computeEditorialCacheKey(
      state,
      activeCutaway,
      activeExecution,
      this.boundaryInspectToken,
      decodeSession,
      this.selectedCandidateTokenId,
    );

    if (editorialKey !== this.lastEditorialKey) {
      this.lastEditorialKey = editorialKey;
      const panel = this.els.editorialPanel;
      const focused = document.activeElement as HTMLElement | null;
      const restore = focused && panel.classList.contains('is-tour-mode') && panel.contains?.(focused);
      if (state.tourActive) {
        this.renderWalkthroughPanel(state, activeCutaway, activeExecution, decodeSession);
      } else if (isTower) {
        this.renderTowerEditorial(
          state.section,
          activeBayId,
          state.selectedBay !== null,
          state.precision,
          state.tokens,
          activeExecution,
          decodeSession,
          state.spineWaveMode,
        );
      } else {
        this.renderCutawayEditorial(state, activePart, activeCutaway, activeExecution, decodeSession);
      }
      if (restore) {
        const { testid, tourBeat } = focused.dataset;
        const selector = testid ? `[data-testid="${testid}"]` : tourBeat ? `[data-tour-beat="${tourBeat}"]` : '#' + focused.id;
        const target = state.tourActive && selector !== '#' && panel.querySelector<HTMLButtonElement>(selector);
        const fallback = panel.querySelector<HTMLElement>('.tour-arrow-btn:enabled') ?? this.els.tourToggleBtn;
        (target && !target.disabled ? target : fallback).focus();
      }
    }

    // Keep live in-canvas Tower spine replay HUD synced smoothly (also callable directly during RAF)
    this.syncSpineWaveHud(state, activeExecution, decodeSession);

    // Keep inline beat playback progress bar smooth without rebuilding the editorial DOM
    if (state.tourActive && typeof this.els.editorialPanel.querySelector === 'function') {
      const beatFill = this.els.editorialPanel.querySelector<HTMLElement>('.tour-beat-fill');
      if (beatFill) {
        const sub = this.activeCutawayStepperSubProgress(state, activeBeat);
        const pct = `${Math.round(Math.max(0, Math.min(1, sub)) * 100)}%`;
        beatFill.style.width = pct;
        this.lastStepperProgressPct = pct;
      }
    }
  }

  private syncMicroScrubber(
    stageCount: number,
    stageIdx: number,
    progress01: number,
    isGlobal: boolean,
  ): void {
    const micro = computeMicroRevealReadout(stageCount, stageIdx, progress01, isGlobal);
    this.els.gqaStepScrub.setAttribute('aria-valuetext', micro.ariaText);
    if (this.els.gqaStepSubReadout && this.els.gqaStepSubReadout.textContent !== micro.label) {
      this.els.gqaStepSubReadout.textContent = micro.label;
      this.els.gqaStepSubReadout.title = micro.ariaText;
    }
  }

  /**
   * Lightweight 60fps stepper progress updater (PR-13): updates ONLY the scrubber input value
   * and inline tour beat progress bar without running full DOM sync or editorial rebuilds.
   */
  syncStepperProgressOnly(progress01: number): void {
    const clamped = Number.isFinite(progress01) ? Math.max(0, Math.min(1, progress01)) : 0;
    const pctNum = String(Math.round(clamped * 100));
    if (this.els.gqaStepScrub.value !== pctNum) {
      this.els.gqaStepScrub.value = pctNum;
    }
    const st = this.lastSyncedState;
    if (st && st.mode !== 'tower') {
      const isBookend = st.mode === 'cutaway_embedding' || st.mode === 'cutaway_output';
      const stageCount = st.mode === 'cutaway_embedding' ? EMBEDDING_STEPPER_STEPS.length : 6;
      const stageIdx = isBookend
        ? (this.bookend?.step ?? 0)
        : st.mode === 'cutaway_mamba'
          ? st.mambaStepperStep
          : st.mode === 'cutaway_moe'
            ? st.moeStepperStep
            : st.gqaStepperStep;
      this.syncMicroScrubber(stageCount, stageIdx, clamped, isBookend);
    }
    const pctWidth = `${pctNum}%`;
    if (pctWidth !== this.lastStepperProgressPct) {
      this.lastStepperProgressPct = pctWidth;
      if (
        st?.tourActive &&
        typeof this.els.editorialPanel.querySelector === 'function'
      ) {
        const beatFill = this.els.editorialPanel.querySelector<HTMLElement>('.tour-beat-fill');
        if (beatFill && beatFill.style.width !== pctWidth) {
          beatFill.style.width = pctWidth;
        }
      }
    }
  }

  private ensureSpineWaveHudNodes(hud: HTMLDivElement): SpineWaveHudNodes {
    if (this.spineWaveHudNodes) return this.spineWaveHudNodes;
    hud.innerHTML = '';

    const head = el('div', 'spine-wave-hud-head');
    const dot = el('span', 'spine-wave-hud-dot', undefined, 'spine-wave-hud-dot');
    dot.setAttribute('aria-hidden', 'true');
    const title = el('span', 'spine-wave-hud-title', undefined, 'spine-wave-hud-title');
    const rms = el('span', 'spine-wave-hud-rms', undefined, 'spine-wave-hud-rms');
    rms.hidden = true;

    const actions = el('div', 'spine-wave-hud-actions');
    const pauseBtn = el('button', 'spine-wave-hud-btn', undefined, 'spine-wave-hud-pause');
    pauseBtn.type = 'button';
    pauseBtn.hidden = true;
    this.on(pauseBtn, 'click', () => this.cb.onToggleSpineWavePause?.());

    const closeBtn = el('button', 'spine-wave-hud-btn', '×', 'spine-wave-hud-close');
    closeBtn.type = 'button';
    closeBtn.setAttribute('aria-label', 'Close spine replay HUD');
    closeBtn.title = 'Dismiss replay HUD and settle propagation wave';
    this.on(closeBtn, 'click', () => this.cb.onDismissSpineWaveHud?.());

    actions.append(pauseBtn, closeBtn);
    head.append(dot, title, rms, actions);

    const detail = el('div', 'spine-wave-hud-detail', undefined, 'spine-wave-hud-detail');
    const track = el('div', 'spine-wave-hud-track');
    const fill = el('div', 'spine-wave-hud-fill', undefined, 'spine-wave-hud-fill');
    track.appendChild(fill);

    const foot = el('div', 'spine-wave-hud-foot');
    const disclaimer = el('span', 'spine-wave-hud-disclaimer', undefined, 'spine-wave-hud-disclaimer');
    const pct = el('span', 'spine-wave-hud-pct', undefined, 'spine-wave-hud-pct');
    foot.append(disclaimer, pct);
    hud.append(head, detail, track, foot);

    this.spineWaveHudNodes = { dot, title, rms, pauseBtn, closeBtn, detail, fill, disclaimer, pct };
    return this.spineWaveHudNodes;
  }

  /**
   * Update the floating in-canvas `.spine-wave-hud` directly (also callable from `main.ts`
   * during RAF animation frames without rebuilding the sidebar editorial DOM).
   */
  syncSpineWaveHud(
    state: SceneState,
    activeExecution: HybridExecutionResult | null = this.lastSyncedExecution,
    decodeSession: HybridDecodeSession | null = this.lastSyncedDecodeSession,
  ): void {
    const hud = this.els.spineWaveHud;
    if (!hud) return;

    const waveProgress = state.spineWaveProgress;
    if (state.mode !== 'tower' || waveProgress === null || !Number.isFinite(waveProgress)) {
      hud.hidden = true;
      return;
    }

    const activeStep = decodeSession ? getActiveDecodeStep(decodeSession) : null;
    const baySummaries = activeStep?.baySummaries ?? activeExecution?.baySummaries ?? null;
    const activeTokIdx = activeStep
      ? Math.max(0, activeStep.tokens - 1)
      : activeExecution
        ? Math.max(0, activeExecution.tokens - 1)
        : Math.max(0, state.tokens - 1);

    const stage = describeSpineWaveStage(
      waveProgress,
      this.spec,
      state.precision,
      baySummaries,
      activeTokIdx,
    );
    const nodes = this.ensureSpineWaveHudNodes(hud);

    const stageClass = `is-${stage.stageKind}`;
    for (const cls of SPINE_WAVE_STAGE_CLASSES) {
      hud.classList.remove(cls);
      nodes.dot.classList.remove(cls);
    }
    hud.classList.add(stageClass);
    nodes.dot.classList.add(stageClass);
    if (stage.stageKind === 'final_norm') {
      hud.classList.add('is-final-norm');
      nodes.dot.classList.add('is-final-norm');
    }
    hud.dataset.stageKind = stage.stageKind;
    hud.classList.toggle('is-paused', state.spineWavePaused);
    hud.classList.toggle('is-reduced-motion', state.reducedMotion);

    nodes.title.textContent = stage.title;
    nodes.detail.textContent = stage.actionDetail;
    if (stage.rmsText) {
      nodes.rms.textContent = stage.rmsText;
      nodes.rms.hidden = false;
    } else {
      nodes.rms.textContent = '';
      nodes.rms.hidden = true;
    }

    nodes.fill.style.width = `${stage.progressPct}%`;
    nodes.pct.textContent = `${stage.progressPct}%`;
    nodes.disclaimer.textContent = state.reducedMotion
      ? `${stage.disclaimer} · Static replay summary (reduced motion)`
      : stage.disclaimer;

    const showPause = state.spineWaveMode === 'instructional' && !state.reducedMotion;
    nodes.pauseBtn.hidden = !showPause;
    nodes.pauseBtn.textContent = showPause ? (state.spineWavePaused ? '▶ Resume' : '❚❚ Pause') : '';
    nodes.pauseBtn.classList.toggle('is-active', showPause && state.spineWavePaused);
    setPressed(nodes.pauseBtn, showPause && state.spineWavePaused);
    if (showPause) {
      nodes.pauseBtn.title = state.spineWavePaused
        ? 'Resume slow instructional replay'
        : 'Pause slow instructional replay';
    }

    hud.hidden = false;
  }

  private activeCutawayStepperPlaying(state: SceneState): boolean {
    if (state.mode === 'cutaway_embedding' || state.mode === 'cutaway_output') {
      return Boolean(state.bookendStepperPlaying);
    }
    if (state.mode === 'cutaway_mamba') {
      return state.mambaStepperActive && state.mambaStepperPlaying;
    }
    if (state.mode === 'cutaway_moe') {
      return state.moeStepperActive && state.moeStepperPlaying;
    }
    if (state.mode === 'cutaway_gqa') {
      return state.gqaStepperActive && state.gqaStepperPlaying;
    }
    return false;
  }

  private activeCutawayStepperSubProgress(
    state: SceneState,
    beat = getWalkthroughBeat(state.tourBeat),
  ): number {
    if ((state.mode === 'cutaway_embedding' || state.mode === 'cutaway_output') && this.bookend && (this.bookend.step !== null || state.bookendStepperPlaying)) {
      return this.bookend.progress;
    }
    if (state.mode === 'cutaway_mamba' && state.mambaStepperActive) {
      return state.mambaStepperSubProgress;
    }
    if (state.mode === 'cutaway_moe' && state.moeStepperActive) {
      return state.moeStepperSubProgress;
    }
    if (state.mode === 'cutaway_gqa' && state.gqaStepperActive) {
      return state.gqaStepperSubProgress;
    }
    return beat.chapterBeatCount > 0 ? beat.beatInChapter / beat.chapterBeatCount : 0;
  }

  private syncMathDock(
    state: SceneState,
    cutaway: CutawaySceneGeometry | null,
    autoFollowManualPaused: boolean,
    decodeSession: HybridDecodeSession | null = null,
    activeExecution: HybridExecutionResult | null = null,
  ): void {
    const e = this.els;
    const isEmbed = state.mode === 'cutaway_embedding';
    const isOutput = state.mode === 'cutaway_output';
    const isMamba = state.mode === 'cutaway_mamba';
    const isMoe = state.mode === 'cutaway_moe';
    const isBookend = isEmbed || isOutput;
    const bookendStep = this.bookend?.step ?? null;
    const [formula, isPinnedCell, steps, stepperActive, stepperPlaying, stepperStep, stepperSub] =
      isEmbed
        ? [cutaway?.embeddingFormula ?? cutaway?.activeFormula ?? null, state.embeddingActiveCell !== null, EMBEDDING_STEPPER_STEPS, bookendStep !== null || Boolean(state.bookendStepperPlaying), Boolean(state.bookendStepperPlaying), bookendStep ?? 0, this.bookend?.progress ?? 0]
        : isOutput
          ? [cutaway?.outputFormula ?? cutaway?.activeFormula ?? null, state.outputActiveCell !== null, OUTPUT_STEPPER_STEPS, bookendStep !== null || Boolean(state.bookendStepperPlaying), Boolean(state.bookendStepperPlaying), bookendStep ?? 0, this.bookend?.progress ?? 0]
          : isMamba
            ? [cutaway?.activeFormula ?? null, state.mambaSelectedCell !== null, MAMBA_STEPPER_STEPS, state.mambaStepperActive, state.mambaStepperPlaying, state.mambaStepperStep, state.mambaStepperSubProgress]
            : isMoe
              ? [cutaway?.activeFormula ?? null, state.moeSelectedCell !== null, MOE_STEPPER_STEPS, state.moeStepperActive, state.moeStepperPlaying, state.moeStepperStep, state.moeStepperSubProgress]
              : [cutaway?.activeFormula ?? null, state.gqaSelectedCell !== null, GQA_STEPPER_STEPS, state.gqaStepperActive, state.gqaStepperPlaying, state.gqaStepperStep, state.gqaStepperSubProgress];
    const activeDecodeStep = decodeSession ? getActiveDecodeStep(decodeSession) : null;

    // Update honest miniature simulator disclaimer note inside accessible popover & tooltip
    const gqaEpsLabel = formatEpsLabel(cutaway?.gqaSim?.rmsEps ?? 1e-5);
    const activeBayForTrace = isMamba ? state.mambaBayId : isMoe ? state.moeBayId : state.gqaBayId;
    const traceOriginTag =
      activeDecodeStep && !isEmbed && !isOutput
        ? activeDecodeStep.getLayerTraceOrigin(activeBayForTrace) === 'reconstructed_from_checkpoint'
          ? ' · Reconstructed from checkpoint'
          : ' · Computed this step'
        : '';
    const modePrefix = activeDecodeStep
      ? `Cached AR ${activeDecodeStep.provenance.stepKind} (${activeDecodeStep.provenance.branchId}, pos ${activeDecodeStep.provenance.tokenRange[0]}..${activeDecodeStep.provenance.tokenRange[1]}${traceOriginTag})`
      : 'Unified 52-layer miniature';
    const noteText = isEmbed
      ? `${modePrefix} Embedding sim (d=8, V=32, untied W_embed ≠ W_lm_head, NoPE; synthetic Float32, rounded) · 131,072 × 2,688 = production metadata`
      : isOutput
        ? `${modePrefix} Output & Untied LM Head sim (d=8, V=32, ε=1e−5, untied W_lm_head ≠ W_embed; synthetic Float32, rounded) · 2,688 → 131,072 = production metadata`
        : isMamba
          ? `${modePrefix} Mamba-2 sim (d=8, 16H/8G, dₕ=4, dₛ=4, ε=1e−5; synthetic Float32, rounded) · BF16/FP8 = production metadata`
          : isMoe
            ? `${modePrefix} MoE sim (d=8, 128E top-6, d_exp=4, d_shared=8, ×2.5, ε=1e−5; synthetic Float32, rounded) · BF16/FP8/FP32 = production metadata`
            : `${modePrefix} GQA sim (d=8, 32Q/2KV, dₕ=4, NoPE, ε=${gqaEpsLabel}; synthetic Float32, rounded) · BF16/FP8 = production metadata`;
    e.gqaFormulaNote.textContent = noteText;
    e.gqaFormulaNoteBtn.title = noteText;

    const accum = cutaway?.focusedAccumulation;
    const setFormula = (t: string, c: string, eq: string, sub: string) => {
      e.gqaFormulaTensor.textContent = t;
      e.gqaFormulaCoord.textContent = c;
      e.gqaFormulaEq.textContent = eq;
      e.gqaFormulaSub.textContent = sub;
    };

    if (formula) {
      e.gqaFormulaValue.hidden = false;
      e.gqaCellClear.hidden = !isPinnedCell;
      if (accum?.active) {
        e.gqaFormulaHead.textContent = accum.badgeText;
        e.gqaFormulaHead.hidden = false;
        e.gqaFormulaHead.classList.add('is-accumulating');
        e.gqaFormulaValue.textContent = accum.valueBadgeText;
        e.gqaFormulaValue.classList.remove('is-masked');
        e.gqaFormulaValue.classList.add('is-accumulating');
        setFormula(formula.tensorLabel, formula.coordLabel, accum.partialEquation, accum.partialSubEquation);
      } else {
        e.gqaFormulaHead.classList.remove('is-accumulating');
        e.gqaFormulaHead.textContent = formula.headBadge ?? '';
        e.gqaFormulaHead.hidden = !formula.headBadge;
        e.gqaFormulaValue.textContent = formula.isMasked ? formula.valueText : `= ${formula.valueText}`;
        e.gqaFormulaValue.classList.toggle('is-masked', formula.isMasked);
        e.gqaFormulaValue.classList.remove('is-accumulating');
        setFormula(formula.tensorLabel, formula.coordLabel, formula.equation, formula.subEquation);
      }
    } else {
      // Idle state: keep head badge and numeric value badge completely empty & hidden (Part 0 #2)
      e.gqaFormulaHead.textContent = e.gqaFormulaValue.textContent = '';
      e.gqaFormulaHead.classList.remove('is-accumulating');
      e.gqaFormulaValue.classList.remove('is-masked', 'is-accumulating');
      e.gqaFormulaHead.hidden = e.gqaFormulaValue.hidden = e.gqaCellClear.hidden = true;

      if (isEmbed || isOutput) {
        const tokLabels = activeDecodeStep?.newTokenLabels ?? activeExecution?.tokenLabels ?? [];
        const totalT = tokLabels.length || state.tokens;
        const localTok = Math.max(0, Math.min(totalT - 1, isEmbed ? state.embeddingFocusToken : state.outputFocusToken));
        const absTok = (activeDecodeStep?.prefixTokens ?? 0) + localTok;
        const tokLbl = tokLabels[localTok] ?? `t${absTok}`;
        setFormula(
          isEmbed ? 'Miniature Embedding (NoPE)' : 'Miniature Output & Untied LM Head',
          isEmbed
            ? `Focus: t${absTok} "${tokLbl}" · Untied 32×8 mini (131K×2,688 prod)`
            : `Focus: t${absTok} "${tokLbl}" · ε=1e−5 · V=32 mini (131K prod)`,
          isEmbed
            ? 'X₀[:, t] = W_embed[tokenId(t), :] — direct row lookup with zero positional embeddings (NoPE).'
            : 'Bay 52 Y → Final RMSNorm (ε=1e−5) → Untied W_lm_head (≠ W_embed) → Logits → Softmax → Top-5 Next Tokens.',
          isEmbed
            ? 'Hover or click any cell in Input Tokens, W_embed, or X₀ to trace bit-exact hand-off into Bay 01 Mamba-2.'
            : 'Hover or click any cell in Bay 52 Y, Final Norm, W_lm_head, Logits, or Probs to inspect next-token probabilities.',
        );
      } else if (isMamba) {
        const sim = cutaway?.mambaSim;
        const simT = sim?.tokens ?? state.tokens;
        const activeH = cutaway?.mambaStats?.activeHead ?? state.mambaActiveHead;
        const activeT = Math.min(simT - 1, cutaway?.mambaStats?.stateTokenIndex ?? state.mambaStateToken ?? Math.max(0, simT - 1));
        const absT = (sim?.startTokenOffset ?? 0) + activeT;
        const tokLbl = sim?.tokenLabels[activeT] ?? `t${absT}`;
        const zeroPads = Math.max(0, 3 - activeT - (sim?.initialConvHistory ?? 0));
        const tokPreview = sim?.tokenLabels ? sim.tokenLabels.map((tok, i) => `${(sim.startTokenOffset ?? 0) + i}:"${tok}"`).join(' ') : '';
        setFormula(
          `Miniature Mamba-2 · Bay ${formatBayId(state.mambaBayId)}`,
          `Active: ${formatMambaHeadId(activeH)} (G${mambaGroupForHead(activeH)}) · t${absT} "${tokLbl}"`,
          sim?.hasInitialState
            ? `Cached AR step at t${absT} "${tokLbl}": carried Hₜ₋₁ & 4-tap Conv1D update in place inside fixed 69 KiB mini / 47.1 MiB prod state.`
            : zeroPads > 0
              ? `Recurrence at t${absT} "${tokLbl}": Conv1D left-pads ${zeroPads} tap${zeroPads === 1 ? '' : 's'} with 0; Hₜ updates in place inside fixed 47.1 MiB state.`
              : 'Hover or click any matrix cell for rounded numerical explanations, step Recurrence t in the sidebar, or press Play.',
          tokPreview
            ? sim?.hasInitialState
              ? `Incremental step token (S=${simT}, carried prefix P=${sim.startTokenOffset}): ${tokPreview}`
              : `Educational token labels (T=${simT}): ${tokPreview}`
            : '',
        );
      } else if (isMoe) {
        const sim = cutaway?.moeSim;
        const simT = sim?.tokens ?? state.tokens;
        const fTok = Math.min(simT - 1, cutaway?.moeStats?.focusToken ?? Math.max(0, simT - 1));
        const absTok = (sim?.startTokenOffset ?? 0) + fTok;
        const fExp = cutaway?.moeStats?.focusExpert ?? cutaway?.moeStats?.activeExpertIds[0] ?? 0;
        const tokLabel = sim?.tokenLabels[fTok] ?? `t${absTok}`;
        const topList = cutaway?.moeStats?.activeExpertIds?.map(formatExpertId).join(', ') ?? '';
        setFormula(
          `Miniature MoE 128+1 · Bay ${formatBayId(state.moeBayId)}`,
          `Focus: t${absTok} "${tokLabel}" · ${formatExpertId(fExp)}`,
          'Hover or click any router tile, Top-6 slot, routed ReLU² cell, or 2× shared cell, or press Play to step through parallel MoE.',
          topList ? `Top-6 active for t${absTok} "${tokLabel}": ${topList} (122 idle = 0 contrib) · 0 B token cache` : '',
        );
      } else {
        const sim = cutaway?.gqaSim;
        const g0 = formatQueryHeadId(cutaway?.gqaStats?.activeGroup0Head ?? state.gqaActiveGroup0Head);
        const g1 = formatQueryHeadId(cutaway?.gqaStats?.activeGroup1Head ?? state.gqaActiveGroup1Head);
        const winNote =
          activeDecodeStep && activeDecodeStep.totalTokens > 16
            ? ` · Win t${activeDecodeStep.totalTokens - 16}..t${activeDecodeStep.totalTokens - 1}/${activeDecodeStep.totalTokens}`
            : '';
        const kBase = sim ? Math.max(0, sim.startTokenOffset - sim.prefixTokens) : 0;
        const tokPreview = sim?.keyTokenLabels
          ? sim.keyTokenLabels
              .map((tok, i) => (sim.prefixTokens > 0 && i >= sim.prefixTokens ? `[new ${kBase + i}:"${tok}"]` : `${kBase + i}:"${tok}"`))
              .join(' ')
          : '';
        setFormula(
          `Miniature GQA · Bay ${formatBayId(state.gqaBayId)}`,
          sim && sim.prefixTokens > 0
            ? `Rect [${sim.tokens}×${sim.keyTokens}]${winNote} · ${g0}→KV₀ · ${g1}→KV₁`
            : `Displayed: ${g0}→KV₀ · ${g1}→KV₁`,
          sim && sim.prefixTokens > 0
            ? `Cached AR step: ${sim.tokens} query row attends ${sim.prefixTokens} reused prefix KV slots + ${sim.tokens} new KV slot (no prefix recompute).`
            : 'Hover or click any matrix cell for rounded numerical explanations, or press Play to step through causal attention.',
          tokPreview
            ? sim && sim.prefixTokens > 0
              ? `KV context (${sim.prefixTokens} cached + ${sim.tokens} new): ${tokPreview}`
              : `Educational token labels (T=${state.tokens}): ${tokPreview}`
            : '',
        );
      }
    }

    const playing = stepperActive && stepperPlaying;
    e.gqaStepPlay.textContent = playing ? '❚❚ Pause' : '▶ Play';
    e.gqaStepPlay.classList.toggle('is-playing', playing);
    setPressed(e.gqaStepPlay, playing);

    const autoFollowOn = state.stepperAutoFollow;
    const showManualPaused = autoFollowOn && stepperActive && autoFollowManualPaused;
    e.gqaStepAutoFollow.classList.toggle('is-active', autoFollowOn && !showManualPaused);
    e.gqaStepAutoFollow.classList.toggle('is-paused', showManualPaused);
    setPressed(e.gqaStepAutoFollow, autoFollowOn && !showManualPaused);
    e.gqaStepAutoFollow.title = showManualPaused
      ? 'Manual camera active — click to resume Auto-Follow on current math operation'
      : autoFollowOn
        ? 'Auto-Follow ON: camera smoothly focuses each math step (manual orbit/pan/zoom always overrides)'
        : 'Auto-Follow OFF: click to automatically focus camera on each math step';

    const rovingActiveIdx =
      stepperActive && steps[stepperStep] !== undefined ? stepperStep : 0;
    for (let i = 0; i < e.gqaStepPills.length; i++) {
      const btn = e.gqaStepPills[i];
      const stepDef = steps[i];
      const isAct = Boolean(stepDef) && stepperActive && i === stepperStep;
      btn.hidden = !stepDef;
      if (stepDef) {
        btn.textContent = stepDef.shortLabel;
        btn.title = stepDef.summary;
      }
      btn.classList.toggle('is-active', isAct);
      btn.setAttribute('aria-selected', String(isAct));
      btn.setAttribute('tabindex', stepDef && i === rovingActiveIdx ? '0' : '-1');
    }

    const pct = String(Math.round(stepperSub * 100));
    if (e.gqaStepScrub.value !== pct) e.gqaStepScrub.value = pct;
    this.syncMicroScrubber(steps.length, stepperStep, stepperSub, isBookend);
  }

  private renderWalkthroughPanel(
    state: SceneState,
    cutaway: CutawaySceneGeometry | null = null,
    activeExecution: HybridExecutionResult | null = null,
    decodeSession: HybridDecodeSession | null = null,
  ): void {
    const beat = getWalkthroughBeat(state.tourBeat);
    const chapter = getWalkthroughChapter(beat.chapterIndex);
    const chapterBeats = beatsForChapter(beat.chapterIndex);
    const actRoman = beat.act === 1 ? 'Act I' : beat.act === 2 ? 'Act II' : 'Act III';

    const panel = this.els.editorialPanel;
    panel.classList.add('is-tour-mode');
    panel.innerHTML = '';
    this.lastStepperProgressPct = '';

    // 1. Top < Act I/II/III · Beat X.Y (N / 22) > navigation bar
    const stepPrev = () => (this.cb.onTourBeatPrev ? this.cb.onTourBeatPrev() : this.cb.onTourPrev());
    const stepNext = () => (this.cb.onTourBeatNext ? this.cb.onTourBeatNext() : this.cb.onTourNext());
    const navBar = el('div', 'tour-nav-bar');
    const prevBtn = mkBtn('tour-arrow-btn', '‹', stepPrev, 'tour-beat-prev', undefined, beat.index <= 0);
    prevBtn.setAttribute('aria-label', 'Previous beat');

    const counter = el(
      'span',
      'tour-counter',
      `${actRoman} · Beat ${beat.id} (${beat.index + 1} / ${WALKTHROUGH_BEAT_COUNT})`,
      'tour-chapter-counter',
    );
    counter.dataset.beatId = beat.id;
    counter.title = `${beat.actLabel} · ${chapter.shortTitle}`;

    const nextBtn = mkBtn('tour-arrow-btn', '›', stepNext, 'tour-beat-next', undefined, beat.index >= WALKTHROUGH_BEAT_COUNT - 1);
    nextBtn.setAttribute('aria-label', 'Next beat');
    navBar.append(prevBtn, counter, nextBtn);

    // Concise chapter subtitle (Act/Beat already shown in .toc-tour-btn and .tour-nav-bar — PR-3)
    const subRow = el('div', 'ed-sub', chapter.shortTitle, 'tour-chapter-subtitle');

    // 2. Non-destructive "Exploring freely · Resume Beat X.Y" pill (keeps narrative intact!)
    let exploringPill: HTMLDivElement | null = null;
    if (state.tourExploring) {
      exploringPill = el('div', 'tour-exploring-pill', undefined, 'tour-exploring-pill');
      const resumeBtn = mkBtn(
        'tour-exploring-resume',
        `Resume Beat ${beat.id}`,
        (ev) => {
          ev.stopPropagation();
          this.cb.onTourResumeBeat?.();
        },
        'tour-resume-beat',
        `Restore camera and stage focus to Beat ${beat.id} (${beat.title})`,
      );
      exploringPill.addEventListener('click', () => this.cb.onTourResumeBeat?.());
      exploringPill.append(el('span', '', 'Exploring freely'), resumeBtn);
    }

    // 3. Body row: slim left 22-beat progress rail + scrollable narrative column
    const bodyRow = el('div', 'tour-body-row');

    const progressRail = el('div', 'tour-progress-rail', undefined, 'tour-progress-rail');
    progressRail.setAttribute('role', 'navigation');
    progressRail.setAttribute('aria-label', '22-beat guided walkthrough progress');

    const railFill = el('div', 'tour-progress-rail-fill');
    const fillPct = WALKTHROUGH_BEAT_COUNT > 1 ? (beat.index / (WALKTHROUGH_BEAT_COUNT - 1)) * 100 : 100;
    railFill.style.height = `${fillPct.toFixed(1)}%`;
    progressRail.appendChild(railFill);

    for (let i = 0; i < WALKTHROUGH_BEAT_COUNT; i++) {
      const b = WALKTHROUGH_BEATS[i];
      const topPct = WALKTHROUGH_BEAT_COUNT > 1 ? (i / (WALKTHROUGH_BEAT_COUNT - 1)) * 100 : 0;
      const isCur = i === beat.index;
      const pip = mkBtn(
        isCur ? 'tour-progress-rail-dot' : 'tour-progress-rail-pip',
        '',
        () => this.cb.onTourJumpBeat?.(i),
        undefined,
        `Beat ${b.id} (${i + 1}/${WALKTHROUGH_BEAT_COUNT}) · ${b.title}`,
      );
      pip.dataset.tourBeat = String(i);
      pip.setAttribute('aria-label', `Jump to Beat ${b.id}: ${b.title}`);
      pip.style.top = `${topPct.toFixed(2)}%`;
      if (isCur) {
        pip.setAttribute('aria-current', 'step');
      } else {
        pip.appendChild(el('span', i < beat.index ? 'tour-pip-dot is-done' : 'tour-pip-dot'));
      }
      progressRail.appendChild(pip);
    }

    const liveDecodeSummary: LiveDecodeBeatSummary | null =
      beat.executionMode === 'ar_decode' && decodeSession
        ? (() => {
            const branch = getActiveDecodeBranch(decodeSession);
            const step = getActiveDecodeStep(decodeSession);
            const lastPos = Math.max(0, step.totalTokens - 1);
            return {
              stepIndex: decodeSession.activeStepIndex,
              totalSteps: branch.steps.length,
              branchId: decodeSession.activeBranchId,
              prefixTokens: step.prefixTokens,
              newTokens: step.tokens,
              totalTokens: step.totalTokens,
              lastTokenPos: lastPos,
              lastTokenLabel:
                step.sequenceTokenLabels[lastPos] ??
                step.newTokenLabels[step.newTokenLabels.length - 1] ??
                `t${lastPos}`,
              greedyNextLabel: step.greedyNextToken.label,
            };
          })()
        : null;
    const displayCopy = resolveBeatDisplayCopy(beat, liveDecodeSummary, state.precision);

    const scrollBody = el('div', 'tour-scroll-body');
    scrollBody.appendChild(
      mkHeader(
        `${beat.id} ${beat.title}`,
        displayCopy.badge,
        state.precision === 'fp8_selective' ? 'ed-badge ed-badge-gold' : 'ed-badge',
        'ed-header tour-ed-header',
      ),
    );

    // 4. Inline Beat Playback Strip on cutaway beats with stepperStep / stepperAutoPlay
    if (beat.mode !== 'tower' && (beat.stepperStep !== undefined || beat.stepperAutoPlay)) {
      const beatBar = el('div', 'tour-beat-bar', undefined, 'tour-beat-bar');
      const refitBtn = mkBtn(
        'tour-beat-btn',
        '↓ Refit',
        () => (this.cb.onTourRefitBeat ? this.cb.onTourRefitBeat() : this.cb.onFitAll()),
        'tour-beat-refit',
        `Refit camera onto Beat ${beat.id}'s active stage`,
      );
      const isPlaying = this.activeCutawayStepperPlaying(state);
      const playBtn = mkToggle(
        isPlaying ? 'tour-beat-btn is-playing' : 'tour-beat-btn',
        isPlaying ? '❚❚ Pause' : '▶ Play',
        () => (this.cb.onTourToggleBeatPlay ? this.cb.onTourToggleBeatPlay() : this.cb.onGqaStepTogglePlay()),
        isPlaying,
        undefined,
        'tour-beat-play',
        isPlaying ? 'Pause beat stepper animation' : 'Play beat stepper animation',
      );

      const beatTrack = el('div', 'tour-beat-track');
      const beatFill = el('div', 'tour-beat-fill');
      const initSub = this.activeCutawayStepperSubProgress(state, beat);
      beatFill.style.width = `${Math.round(Math.max(0, Math.min(1, initSub)) * 100)}%`;
      beatTrack.appendChild(beatFill);

      const dotsWrap = el('div', 'tour-beat-dots');
      dotsWrap.setAttribute('aria-label', 'Chapter beats');
      for (const chBeat of chapterBeats) {
        const dot = mkBtn(
          chBeat.index === beat.index
            ? 'tour-beat-dot is-active'
            : chBeat.index < beat.index
              ? 'tour-beat-dot is-done'
              : 'tour-beat-dot',
          '',
          () => this.cb.onTourJumpBeat?.(chBeat.index),
          undefined,
          `Beat ${chBeat.id}: ${chBeat.title}`,
        );
        dot.dataset.tourBeat = String(chBeat.index);
        dot.setAttribute('aria-label', `Beat ${chBeat.id}: ${chBeat.title}`);
        dotsWrap.appendChild(dot);
      }
      beatBar.append(refitBtn, playBtn, beatTrack, dotsWrap);
      scrollBody.appendChild(beatBar);
    }

    for (const para of displayCopy.paragraphs) scrollBody.appendChild(el('p', 'ed-body', para));
    scrollBody.appendChild(mkSpecs(displayCopy.takeaways));

    // 5. Embedded live AR Decode controls inside Act III (Beats 7.2–7.4) without exiting tour
    if (beat.executionMode === 'ar_decode' && decodeSession) {
      const arCard = this.buildArDecodeSessionCard(decodeSession, state.precision, state.mode, state.spineWaveMode);
      arCard.style.marginTop = '7px';
      scrollBody.appendChild(arCard);
    }

    // 6. Interactive Space cue hint
    if (beat.interactivePrompt) {
      scrollBody.appendChild(el('div', 'tour-space-hint is-inline', beat.interactivePrompt, 'tour-space-hint'));
    }

    bodyRow.append(progressRail, scrollBody);

    // 7. Bottom Continue -> / Exit Tour bar (always pinned visible!)
    const actions = el('div', 'ed-actions tour-actions');
    const isLast = beat.index >= WALKTHROUGH_BEAT_COUNT - 1;
    if (!isLast) {
      const contBtn = mkBtn('ed-cta-btn tour-continue-btn', 'Continue →', stepNext);
      contBtn.id = 'tour-continue-btn';
      actions.appendChild(contBtn);
    } else {
      const chartBtn = mkBtn('ed-cta-btn tour-continue-btn', 'Memory Scaling 1 → 1M ↗', () =>
        this.cb.onToggleMemoryChart(),
      );
      chartBtn.id = 'tour-chart-btn';
      actions.append(
        chartBtn,
        mkBtn('ed-cta-btn ed-cta-secondary', 'Restart', () => this.cb.onTourRestart()),
      );
    }
    const exitBtn = mkBtn('ed-cta-btn ed-cta-secondary', isLast ? 'Free Explore' : 'Exit Tour', () =>
      this.cb.onTourExit(),
    );
    exitBtn.id = 'tour-exit-btn';
    actions.appendChild(exitBtn);

    const breadcrumb =
      state.mode !== 'tower'
        ? this.buildCrossBayBreadcrumb(state, cutaway, activeExecution, decodeSession)
        : null;

    panel.append(navBar, subRow);
    if (breadcrumb) panel.appendChild(breadcrumb);
    if (exploringPill) panel.appendChild(exploringPill);
    panel.append(bodyRow, actions);
  }

  private setBoundaryInspectToken(tok: number): void {
    this.boundaryInspectToken = tok;
    if (this.lastSyncedState) {
      this.sync(
        this.lastSyncedState,
        this.lastSyncedCutaway,
        false,
        this.lastSyncedExecution,
        this.lastSyncedDecodeSession,
        this.selectedCandidateTokenId,
        this.bookend,
      );
    }
  }


  /**
   * Lightweight interactive Cached Incremental AR Decode session panel (Gate B).
   * Explicitly separates next-token prediction selection from inserting & executing the next step,
   * contrasts growing GQA KV vs. fixed Mamba state vs. stateless MoE, and carries synthetic disclaimers.
   */
  private buildArDecodeSessionCard(
    session: HybridDecodeSession,
    precision: PrecisionMode,
    mode: ViewMode,
    spineWaveMode: SpineWaveMode = this.lastSyncedState?.spineWaveMode ?? 'fast',
  ): HTMLDivElement {
    const branch = getActiveDecodeBranch(session);
    const step = getActiveDecodeStep(session);
    const prov = step.provenance;
    const acct = step.cacheAccounting;
    const isFp8 = precision === 'fp8_selective';
    const isHistoricalStep = session.activeStepIndex < branch.steps.length - 1;
    const canStepMore = step.totalTokens < session.maxTokens;

    const card = el('div', 'ar-decode-card', undefined, 'ar-decode-panel');

    // 1. Header with step kind, provenance & branch tag
    const head = el('div', 'ar-decode-head');
    const rangeStr =
      prov.tokenRange[0] === prov.tokenRange[1]
        ? `t${prov.tokenRange[0]}`
        : `t${prov.tokenRange[0]}..t${prov.tokenRange[1]}`;
    const branchPill = el('span', 'ed-flow-tag ar-branch-tag', prov.branchId);
    branchPill.title = `Step ID: ${prov.stepExecutionId}\nState digest: ${prov.nextStateDigest}`;
    head.append(
      el('span', 'ar-decode-title', `AR Decode · Step ${session.activeStepIndex + 1}/${branch.steps.length} (${prov.stepKind} ${rangeStr})`),
      branchPill,
    );
    card.appendChild(head);

    // Optional branch switcher when the user has forked alternative continuations
    if (session.branches.size > 1) {
      const brRow = el('div', 'ar-branch-strip', undefined, 'ar-branch-strip');
      brRow.appendChild(el('span', 'ar-mini-label', 'Branches:'));
      for (const [brId, brObj] of session.branches.entries()) {
        const tipStep = brObj.steps[brObj.steps.length - 1];
        const tipWord = tipStep.newTokenLabels[tipStep.newTokenLabels.length - 1] ?? '';
        const btn = mkBtn(
          `ed-flow-tok-btn${brId === session.activeBranchId ? ' is-active' : ''}`,
          `${brId} (${brObj.steps.length}s · "${tipWord}")`,
          () => this.cb.onDecodeSwitchBranch(brId),
        );
        btn.dataset.decodeBranch = brId;
        brRow.appendChild(btn);
      }
      card.appendChild(brRow);
    }

    // 2. Cumulative sequence strip distinguishing cached prefix vs newly processed token(s)
    const seqStrip = el('div', 'ar-seq-strip', undefined, 'ar-seq-strip');
    for (let i = 0; i < step.sequenceTokenLabels.length; i++) {
      const isNew = i >= step.prefixTokens;
      const chip = el('span', isNew ? 'ar-seq-chip is-new' : 'ar-seq-chip is-cached', `t${i} ${step.sequenceTokenLabels[i]}`);
      chip.title = isNew
        ? `Processed in this step (${prov.stepKind}) · vocab #${step.sequenceTokenIds[i]}`
        : `Reused from cached prefix (0 KV recompute) · vocab #${step.sequenceTokenIds[i]}`;
      seqStrip.appendChild(chip);
    }
    card.appendChild(seqStrip);

    // 3. 3-Kind Cache State Comparison (Growing GQA KV vs Fixed Mamba vs Stateless MoE)
    const cacheGrid = el('div', 'ar-cache-grid', undefined, 'ar-cache-grid');
    const makeCacheCell = (label: string, val: string, sub: string, cls: string, tooltip: string) => {
      const c = el('div', `ar-cache-cell ${cls}`);
      c.title = tooltip;
      c.append(el('span', 'ar-cache-k', label), el('span', 'ar-cache-v', val), el('span', 'ar-cache-s', sub));
      return c;
    };
    cacheGrid.append(
      makeCacheCell(
        'GQA KV (×6)',
        `${step.totalTokens}/${session.maxTokens} · ${(acct.gqaPopulatedBytes / 1024).toFixed(2)} KiB`,
        `prod +${isFp8 ? '3' : '6'} KiB/t`,
        'is-gqa',
        `Grows +${acct.bytesPerTokenGqaPopulated} B/token in mini sim · Production: +${isFp8 ? '3' : '6'} KiB/token (${isFp8 ? 'FP8' : 'BF16'})`,
      ),
      makeCacheCell(
        'Mamba (×23)',
        `FIXED ${(acct.mambaFixedBytes / 1024).toFixed(0)} KiB`,
        'prod 47.1 MiB',
        'is-mamba',
        'All 23 Mamba-2 bays update in place — 69 KiB miniature / 47.1 MiB production fixed from 1 to 1M tokens',
      ),
      makeCacheCell(
        'MoE (×23)',
        '0 B cache',
        'stateless',
        'is-moe',
        'All 23 MoE 128+1 bays are strictly per-token stateless (0 B dynamic sequence cache)',
      ),
    );
    card.appendChild(cacheGrid);

    // 4. History Navigation & Reset
    const navRow = el('div', 'ar-nav-row');
    const snapKiB = (acct.totalAllocatedBytes / 1024).toFixed(0);
    const snapInfo = el('span', 'ar-snap-meta', `${snapKiB} KiB snap · ${step.prefixTokens}P+${step.tokens}S`);
    snapInfo.title = `Allocated miniature snapshot: ${acct.totalAllocatedBytes.toLocaleString()} B (${snapKiB} KiB) · ${step.prefixTokens} reused prefix + ${step.tokens} new`;
    navRow.append(
      mkBtn('mtemp-btn', '◀ Prev', () => this.cb.onDecodeNavStep(session.activeStepIndex - 1), 'ar-step-prev', undefined, session.activeStepIndex <= 0),
      mkBtn('mtemp-btn', 'Next ▶', () => this.cb.onDecodeNavStep(session.activeStepIndex + 1), 'ar-step-next', undefined, session.activeStepIndex >= branch.steps.length - 1),
      mkBtn('mtemp-btn ar-reset-btn', 'Reset', () => this.cb.onDecodeReset(), 'ar-decode-reset', `Reset to ${session.initialPromptTokenIds.length}-token prefill`),
      snapInfo,
    );
    card.appendChild(navRow);

    // 4b. Non-blocking AR Play / Pause + Horizon Selector (16 / 32 / 40)
    const arPlaying = Boolean(this.lastSyncedState?.arDecodePlaying);
    const playRow = el('div', 'ar-play-row');
    const arPlayBtn = mkToggle(
      `mtemp-btn mtemp-play-btn${arPlaying ? ' is-playing' : ''}`,
      arPlaying ? '❚❚ Pause' : '▶ Play',
      () => this.cb.onToggleArDecodePlay?.(),
      arPlaying,
      undefined,
      'ar-play-toggle',
      arPlaying ? 'Pause non-blocking AR decode playback' : 'Stream 1 AR decode step per tick (~450 ms); auto-rewinds at horizon',
    );
    const horizonGroup = el('div', 'ar-horizon-group');
    horizonGroup.setAttribute('role', 'group');
    horizonGroup.setAttribute('aria-label', 'AR decode token horizon');
    horizonGroup.appendChild(el('span', 'ar-mini-label', 'Max:'));
    for (const h of [16, 32, 40] as const) {
      const isAct = session.maxTokens === h;
      horizonGroup.appendChild(
        mkToggle(
          `ed-flow-tok-btn ar-horizon-btn${isAct ? ' is-active' : ''}`,
          String(h),
          () => this.cb.onSelectArDecodeHorizon?.(h),
          isAct,
          ['arHorizon', String(h)],
          `ar-horizon-${h}`,
          `Set AR decode horizon to ${h} tokens`,
        ),
      );
    }
    playRow.append(arPlayBtn, horizonGroup);
    card.appendChild(playRow);

    // 5. Next-Token Prediction (Explicitly Separated from Subsequent Insertion & Processing!)
    const preds = step.predictedNextTokens;
    const stagedPred = preds.find((p) => p.tokenId === this.selectedCandidateTokenId) ?? preds[0];
    const maxProb = Math.max(0.05, preds[0]?.prob ?? 0.25);

    card.appendChild(el('div', 'ar-pred-head', `Predicted Next Token at t${step.totalTokens} (Not Yet Inserted):`));
    const candList = el('div', 'ar-cand-list', undefined, 'ar-cand-list');
    for (let i = 0; i < preds.length; i++) {
      const pred = preds[i];
      const isSelected = pred.tokenId === stagedPred.tokenId;
      const row = mkToggle(
        `ar-cand-row${isSelected ? ' is-selected' : ''}`,
        '',
        () => this.cb.onStageCandidate?.(pred.tokenId, session),
        isSelected,
        ['decodeCandidate', String(pred.tokenId)],
        undefined,
        `Select synthetic candidate "${pred.label}" (vocab #${pred.tokenId}) for insertion`,
        !canStepMore,
      );
      row.append(
        el('span', i === 0 ? 'ar-cand-rank is-greedy' : 'ar-cand-rank', i === 0 ? '★1' : `#${i + 1}`),
        el('span', 'ed-flow-pred-word', pred.label),
        buildProbBar(pred.prob, maxProb),
        el('span', 'ed-flow-pred-prob', `${(pred.prob * 100).toFixed(1)}%`),
      );
      candList.appendChild(row);
    }
    card.appendChild(candList);

    // Explicit Separate Insertion & Execution Buttons
    const actRow = el('div', 'ar-actions-row');
    actRow.append(
      mkBtn(
        'ed-cta-btn ar-insert-btn',
        !canStepMore
          ? `Max ${session.maxTokens} tokens reached`
          : isHistoricalStep
            ? `⑂ Branch & Step "${stagedPred.label}" →`
            : `+ Insert & Step "${stagedPred.label}" →`,
        () => this.cb.onDecodeStepToken(stagedPred.tokenId, session),
        'ar-insert-selected',
        isHistoricalStep
          ? `Fork a new branch from step ${session.activeStepIndex + 1} with "${stagedPred.label}" (preserves prior branch)`
          : `Insert "${stagedPred.label}" at position t${step.totalTokens} and run 1 cached incremental step`,
        !canStepMore,
      ),
      mkBtn(
        'ed-cta-btn ed-cta-secondary ar-greedy-btn',
        `Greedy "${step.greedyNextToken.label}"`,
        () => this.cb.onDecodeStepGreedy(),
        'ar-step-greedy',
        `Insert & process Greedy argmax candidate "${step.greedyNextToken.label}"`,
        !canStepMore,
      ),
    );
    card.appendChild(actRow);

    // Fast vs. Slow Instructional Spine Replay controls + cutaway links when viewing the 52-Layer Tower
    if (mode === 'tower') {
      const waveControls = el('div', 'ar-wave-controls', undefined, 'ar-wave-controls');
      waveControls.append(
        mkToggle(
          `ed-flow-tok-btn ar-wave-speed-btn${spineWaveMode === 'fast' ? ' is-active' : ''}`,
          '⟳ Fast Wave (0.9s)',
          () => (this.cb.onReplaySpineWaveMode ? this.cb.onReplaySpineWaveMode('fast') : this.cb.onReplaySpineWave?.()),
          spineWaveMode === 'fast',
          undefined,
          'ar-replay-wave',
          'Replay the 52-layer forward propagation wave at fast macro pace (~0.9s educational replay)',
        ),
        mkToggle(
          `ed-flow-tok-btn ar-wave-speed-btn${spineWaveMode === 'instructional' ? ' is-active' : ''}`,
          '▶ Slow Replay (5.5s)',
          () => this.cb.onReplaySpineWaveMode?.('instructional'),
          spineWaveMode === 'instructional',
          undefined,
          'ar-replay-wave-slow',
          'Replay the 52-layer forward propagation wave at slow instructional pace (~5.5s educational replay with live stage HUD)',
        ),
        el('span', 'ar-wave-controls-label', 'Educational replay (not measured runtime)', 'ar-wave-disclaimer'),
      );
      card.appendChild(waveControls);

      const cutRow = el('div', 'ar-cutaway-links');
      cutRow.append(
        mkBtn('ed-flow-tok-btn', `GQA Bay 43 [${step.tokens}×${step.totalTokens}]`, () => this.cb.onInspectInternals('*', 43), 'ar-inspect-gqa'),
        mkBtn('ed-flow-tok-btn', 'Mamba Bay 01 (Hₜ)', () => this.cb.onInspectInternals('M', 1), 'ar-inspect-mamba'),
        mkBtn('ed-flow-tok-btn', 'MoE Bay 02 (0 B)', () => this.cb.onInspectInternals('E', 2), 'ar-inspect-moe'),
      );
      card.appendChild(cutRow);
    }

    card.appendChild(
      el(
        'div',
        'ed-flow-note ar-disclaimer',
        'Synthetic miniature AR output (d=8, V=32, Float32) · Not 31.6B checkpoint text. Timing/sizes reflect miniature demo, not production throughput.',
      ),
    );
    return card;
  }

  private buildFlowCard(
    cardId: string,
    title: string,
    tag: string,
    labels: readonly string[],
    offset: number,
    tok: number,
    onTok: (i: number) => void,
    bodyNodes: readonly HTMLElement[],
    note: string,
    stripId?: string,
    tokAttr?: string,
    noteId?: string,
    cta?: readonly [string, string, () => void],
  ): HTMLDivElement {
    const card = el('div', 'ed-flow-card', undefined, cardId);
    const head = el('div', 'ed-flow-head');
    head.append(el('span', 'ed-flow-title', title), el('span', 'ed-flow-tag', tag));
    const tokStrip = el('div', 'ed-flow-tok-strip', undefined, stripId);
    for (let i = 0; i < labels.length; i++) {
      const cls = `ed-flow-tok-btn${i === tok ? ' is-active' : ''}`;
      const lbl = tokAttr ? `t${offset + i} ${labels[i] ?? ''}`.trim() : `t${offset + i} ${labels[i]}`;
      tokStrip.appendChild(
        tokAttr
          ? mkToggle(cls, lbl, () => onTok(i), i === tok, [tokAttr, String(i)])
          : mkBtn(cls, lbl, () => onTok(i)),
      );
    }
    card.append(head, tokStrip, ...bodyNodes, el('div', 'ed-flow-note', note, noteId));
    if (cta) {
      const actions = el('div', 'ed-actions');
      actions.appendChild(mkBtn(cta[0], cta[1], cta[2]));
      card.appendChild(actions);
    }
    return card;
  }

  private buildNumericalCard(exec: Stream, embedding: boolean): HTMLDivElement {
    const T = exec.tokens;
    const { ids, labels, offset } = streamTokens(exec);
    const tok = Math.min(T - 1, this.boundaryInspectToken ?? T - 1);
    const position = `t${offset + tok} "${labels[tok]}"`;
    const onTok = (i: number) => this.setBoundaryInspectToken(i);
    if (embedding) {
      const { grid, rms } = buildEmbedVecGrid(exec.X_embed, exec.d, T, tok);
      return this.buildFlowCard(
        'embedding-flow-card',
        `Live Mini Embedding · ${position} (id ${ids[tok]})`,
        'NoPE · X₀',
        labels, offset, tok, onTok,
        [grid, el('div', 'ed-flow-meta', `RMS(X₀[:, t${offset + tok}]) = ${rms.toFixed(3)} · → Bay 01 Mamba-2 Input X (bit-exact)`)],
        'Synthetic Float32 mini (d=8, V=32, untied W_embed ≠ W_lm_head). Order enters via Bay 01 Mamba-2.',
        undefined, undefined, undefined,
        ['ed-cta-btn', 'Inspect Bay 01 Mamba-2 →', () => this.cb.onInspectInternals('M', 1)],
      );
    }
    return this.buildFlowCard(
      'output-flow-card',
      `Final RMSNorm & LM Head · ${position}`,
      `ε=${formatEpsLabel(exec.finalNorm.eps)}`,
      labels, offset, tok, onTok,
      [
        el('div', 'ed-flow-meta', `← Bay 52 Final MoE Y (bit-exact) · rms_final = ${exec.finalNorm.rms[tok].toFixed(6)} · Top-5 Next Tokens:`),
        buildTop5PredList(exec.lmHead.topKByToken[tok], 2),
      ],
      'Synthetic V=32 mini vocab & untied W_lm_head (Float32) — educational demo, not 31.6B checkpoint logits.',
      undefined, undefined, undefined,
      ['ed-cta-btn ed-cta-secondary', 'Inspect Bay 52 Final MoE →', () => this.cb.onInspectInternals('E', 52)],
    );
  }

  private renderTowerEditorial(
    section: TocSectionId,
    bayId: number | null,
    isPinned: boolean,
    precision: PrecisionMode,
    tokens: number,
    activeExecution: HybridExecutionResult | null = null,
    decodeSession: HybridDecodeSession | null = null,
    spineWaveMode: SpineWaveMode = 'fast',
  ): void {
    const panel = this.els.editorialPanel;
    panel.classList.remove('is-tour-mode');
    panel.innerHTML = '';

    if (decodeSession) {
      panel.appendChild(
        this.buildArDecodeSessionCard(decodeSession, precision, 'tower', spineWaveMode),
      );
    }

    const stream = decodeSession ? getActiveDecodeStep(decodeSession) : activeExecution;
    if (bayId !== null) {
      const bay = this.spec.bays[bayId - 1];
      if (bay) {
        const bracket = this.spec.brackets[bay.bracket];
        const computePrec = bodyPrecision(bay, precision);
        const computeLine =
          precision === 'bf16'
            ? 'Compute: BF16 weights & activations'
            : computePrec === 'bf16'
              ? 'Compute: BF16 preserved (sensitive bay in FP8 Selective)'
              : 'FP8 projections · BF16 pre-norm';

        let storageLine: string;
        let narrative: string;
        const extraSpecs: string[] = [];

        if (bay.kind === 'M') {
          const ssm = ssmStateDtype(bay)!.toUpperCase();
          const conv = conv1dPrecision(bay, precision)!.toUpperCase();
          storageLine = `Memory: SSM ${ssm} (64×64×128) · Conv1D ${conv} (6,144×4) — fixed`;
          narrative = bay.feeder
            ? `Bay ${formatBayId(bay.id)} is a Mamba-2 feeder immediately preceding GQA attention bay ${formatBayId(bay.id + 1)}. NVIDIA §4.2 retains BF16 compute here to protect attention input fidelity, while its cyan SSM register updates in place.`
            : `Bay ${formatBayId(bay.id)} runs a linear-time Mamba-2 state-space update. Its four-slot Conv1D strip stays BF16 in all modes, and its cyan-speckled FP32 state matrix updates in place without growing with sequence length.`;
        } else if (bay.kind === '*') {
          const kvPrec = kvCachePrecision(bay, precision)!;
          const perLayerTotalKiB = ((kvPrec === 'fp8' ? 512 : 1024) * tokens) / 1024;
          const perLayerSlope = kvPrec === 'fp8' ? '+0.5 KiB/token' : '+1 KiB/token';
          storageLine = `KV Cache: ${kvPrec.toUpperCase()} (${perLayerTotalKiB} KiB at T=${tokens}, ${perLayerSlope})`;
          narrative = `Bay ${formatBayId(bay.id)} is one of six Grouped-Query Attention layers (32Q / 2KV, NoPE). In FP8 Selective mode, the attention body stays BF16 while its KV cache switches to FP8.`;
        } else {
          storageLine = 'Memory: 0 B token history (stateless MoE layer)';
          narrative = `Bay ${formatBayId(bay.id)} routes each token through a 128-score sigmoid gate to activate six routed experts (width 1,856, non-gated ReLU²) in parallel alongside one always-active shared expert.`;
          const gate = macroWeightPrecision(bay, precision).router;
          extraSpecs.push(`Router gate weights: ${gate.toUpperCase()}`, SHARED_EXPERT_NOTE);
        }

        if (stream) {
          const sum = stream.baySummaries[bay.id - 1];
          const j = stream.tokens - 1;
          const { labels, offset } = streamTokens(stream);
          extraSpecs.push(
            `Unified mini stream (t${offset + j} "${labels[j]}"): RMS ${sum.rmsIn[j].toFixed(3)} → Δ ${sum.rmsDelta[j].toFixed(3)} → ${sum.rmsOut[j].toFixed(3)}`,
          );
        }

        const actions = el('div', 'ed-actions');
        if (hasCutaway(bay.id)) {
          actions.appendChild(
            mkBtn('ed-cta-btn', 'Inspect Internals →', () => this.cb.onInspectInternals(bay.kind, bay.id), 'inspect-internals-btn'),
          );
        }
        panel.append(
          mkHeader(`Bay ${formatBayId(bay.id)} / 52 · ${bay.kind} ${bayKindLabel(bay.kind)}`, isPinned ? 'Pinned' : 'Hover', 'ed-badge ed-badge-active'),
          el('div', 'ed-sub', formatBracketCaption(bracket)),
          el('p', 'ed-body', narrative),
          mkSpecs([computeLine, storageLine, ...extraSpecs, PARAMETER_CAPTION]),
          actions,
        );
        return;
      }
    }

    const copy = SECTION_COPY[section];
    panel.append(mkHeader(copy.title, copy.badge), el('p', 'ed-body', copy.body));
    if (stream && (section === 'embedding' || section === 'output')) {
      panel.appendChild(this.buildNumericalCard(stream, section === 'embedding'));
    }
    panel.appendChild(mkSpecs(copy.specs));

    if (copy.inspectKind) {
      const actions = el('div', 'ed-actions');
      actions.appendChild(mkBtn('ed-cta-btn', 'Inspect Internals →', () => this.cb.onInspectInternals(copy.inspectKind!)));
      panel.appendChild(actions);
    }
  }

  private navigateToCrossBayNeighbor(neighbor: CrossBayNeighbor): void {
    if (this.cb.onNavigateAdjacentBay) {
      this.cb.onNavigateAdjacentBay(neighbor);
      return;
    }
    if (neighbor.kind === 'embedding') {
      this.cb.onSelectMode('cutaway_embedding');
    } else if (neighbor.kind === 'output') {
      this.cb.onSelectMode('cutaway_output');
    } else {
      this.cb.onInspectInternals(neighbor.kind, neighbor.bayId);
    }
  }

  /**
   * Build the clickable V4 cross-bay continuity breadcrumb bar derived from live
   * `activeExecution.baySummaries` / `activeDecodeStep.baySummaries`.
   */
  private buildCrossBayBreadcrumb(
    state: SceneState,
    cutaway: CutawaySceneGeometry | null,
    activeExecution: HybridExecutionResult | null,
    decodeSession: HybridDecodeSession | null,
  ): HTMLElement | null {
    const activeBayId =
      state.mode === 'cutaway_embedding'
        ? 0
        : state.mode === 'cutaway_output'
          ? this.spec.bays.length + 1
          : state.mode === 'cutaway_mamba'
            ? state.mambaBayId
            : state.mode === 'cutaway_moe'
              ? state.moeBayId
              : state.mode === 'cutaway_gqa'
                ? state.gqaBayId
                : undefined;

    const neighbors = buildCrossBayNeighbors(state.mode, activeBayId, this.spec);
    if (!neighbors) return null;

    const activeDecodeStep = decodeSession ? getActiveDecodeStep(decodeSession) : null;
    const summaries = activeDecodeStep?.baySummaries ?? activeExecution?.baySummaries ?? null;
    const finalNormRms = activeDecodeStep?.finalNorm.rms ?? activeExecution?.finalNorm.rms ?? null;
    const summaryTokens = activeDecodeStep?.tokens ?? activeExecution?.tokens ?? state.tokens;

    const rawTok =
      state.mode === 'cutaway_embedding'
        ? state.embeddingFocusToken
        : state.mode === 'cutaway_output'
          ? state.outputFocusToken
          : state.mode === 'cutaway_mamba'
            ? (cutaway?.mambaStats?.stateTokenIndex ?? state.mambaStateToken ?? summaryTokens - 1)
            : state.mode === 'cutaway_moe'
              ? (cutaway?.moeStats?.focusToken ?? state.moeFocusToken ?? summaryTokens - 1)
              : summaryTokens - 1;
    const focusTok = Math.max(0, Math.min(Math.max(0, summaryTokens - 1), rawTok));

    const rmsForNode = (node: CrossBayNeighbor): number | null => {
      if (!summaries || summaries.length === 0) return null;
      if (node.kind === 'embedding') {
        const val = summaries[0]?.rmsIn[focusTok];
        return val !== undefined && Number.isFinite(val) ? val : null;
      }
      if (node.kind === 'output') {
        const val = finalNormRms?.[focusTok] ?? summaries[summaries.length - 1]?.rmsOut[focusTok];
        return val !== undefined && Number.isFinite(val) ? val : null;
      }
      const sum = summaries[node.bayId - 1];
      const val = sum?.rmsOut[focusTok];
      return val !== undefined && Number.isFinite(val) ? val : null;
    };

    const fmtRmsSuffix = (node: CrossBayNeighbor): string => {
      const rms = rmsForNode(node);
      return rms !== null ? ` (${rms.toFixed(2)})` : '';
    };

    const nav = el('nav', 'cutaway-breadcrumb', undefined, 'cutaway-breadcrumb');
    nav.setAttribute('aria-label', 'Cross-bay continuity');

    const appendNeighbor = (node: CrossBayNeighbor, dir: 'prev' | 'next') => {
      const label = node.shortLabel + fmtRmsSuffix(node);
      if (!hasCutaway(node.bayId)) {
        nav.appendChild(el('span', '', label));
        return;
      }
      const btn = mkBtn(
        'cutaway-breadcrumb-btn',
        dir === 'prev' ? '← ' + label : label + ' →',
        () => this.navigateToCrossBayNeighbor(node),
        undefined,
        node.label,
      );
      btn.dataset.breadcrumbDir = dir;
      btn.dataset.breadcrumbBay = String(node.bayId);
      nav.appendChild(btn);
    };
    if (neighbors.prev) appendNeighbor(neighbors.prev, 'prev');

    const currSpan = el('span', 'cutaway-breadcrumb-current', neighbors.current.label, 'cutaway-breadcrumb-current');
    const currRms = rmsForNode(neighbors.current);
    if (currRms !== null) currSpan.title = `${neighbors.current.label} · stream RMS = ${currRms.toFixed(3)}`;
    nav.appendChild(currSpan);

    if (neighbors.next) appendNeighbor(neighbors.next, 'next');
    return nav;
  }

  /** Interactive token chips & live X₀ RMS readout inside dedicated Embedding Cutaway panel. */
  private buildEmbeddingCutawayInspector(
    state: SceneState,
    activeExecution: HybridExecutionResult | null,
    decodeSession: HybridDecodeSession | null,
  ): HTMLDivElement | null {
    const step = decodeSession ? getActiveDecodeStep(decodeSession) : null;
    const T = step?.tokens ?? activeExecution?.tokens ?? 0;
    const d = step?.d ?? activeExecution?.d ?? 8;
    const X_embed = step?.X_embed ?? activeExecution?.X_embed ?? null;
    const tokenIds = step?.newTokenIds ?? activeExecution?.tokenIds ?? null;
    const tokenLabels = step?.newTokenLabels ?? activeExecution?.tokenLabels ?? null;
    const startOffset = step?.prefixTokens ?? 0;
    if (!X_embed || !tokenIds || !tokenLabels || T <= 0) return null;
    const tok = Math.max(0, Math.min(T - 1, this.cb.onSelectEmbeddingToken ? state.embeddingFocusToken : (this.boundaryInspectToken ?? state.embeddingFocusToken)));
    const absTok = startOffset + tok;
    const { grid, rms } = buildEmbedVecGrid(X_embed, d, T, tok);
    return this.buildFlowCard(
      'embedding-cutaway-inspector',
      `Active Token · t${absTok} "${tokenLabels[tok] ?? `t${absTok}`}" (id ${tokenIds[tok]})`,
      'NoPE · X₀',
      tokenLabels.slice(0, T), startOffset, tok,
      (i) => (this.cb.onSelectEmbeddingToken ? this.cb.onSelectEmbeddingToken(i) : this.setBoundaryInspectToken(i)),
      [grid, el('div', 'ed-flow-meta', `RMS(X₀[:, t${absTok}]) = ${rms.toFixed(3)} · → Bay 01 Mamba-2 Input X (bit-exact)`, 'embedding-rms-readout')],
      'Synthetic Float32 mini (d=8, V=32, untied W_embed ≠ W_lm_head). Zero positional embeddings (NoPE); order enters in Bay 01 Mamba-2.',
      'embedding-token-strip', 'embeddingToken',
    );
  }

  /** Interactive token selector & live Top-5 next-token bars inside dedicated Output Cutaway panel. */
  private buildOutputCutawayInspector(
    state: SceneState,
    activeExecution: HybridExecutionResult | null,
    decodeSession: HybridDecodeSession | null,
  ): HTMLDivElement | null {
    const step = decodeSession ? getActiveDecodeStep(decodeSession) : null;
    const T = step?.tokens ?? activeExecution?.tokens ?? 0;
    const fn = step?.finalNorm ?? activeExecution?.finalNorm ?? null;
    const lmHead = step?.lmHead ?? activeExecution?.lmHead ?? null;
    const tokenLabels = step?.newTokenLabels ?? activeExecution?.tokenLabels ?? null;
    const startOffset = step?.prefixTokens ?? 0;
    if (!fn || !lmHead || !tokenLabels || T <= 0) return null;
    const tok = Math.max(0, Math.min(T - 1, this.cb.onSelectOutputToken ? state.outputFocusToken : (this.boundaryInspectToken ?? state.outputFocusToken)));
    const absTok = startOffset + tok;
    return this.buildFlowCard(
      'output-cutaway-inspector',
      `Final RMSNorm & LM Head · t${absTok} "${tokenLabels[tok] ?? `t${absTok}`}"`,
      `ε=${formatEpsLabel(fn.eps)}`,
      tokenLabels.slice(0, T), startOffset, tok,
      (i) => (this.cb.onSelectOutputToken ? this.cb.onSelectOutputToken(i) : this.setBoundaryInspectToken(i)),
      [
        el('div', 'ed-flow-meta', `← Bay 52 Final MoE Y (bit-exact) · rms_final = ${fn.rms[tok].toFixed(3)} · Top-5 Next Tokens:`),
        buildTop5PredList(lmHead.topKByToken[tok] ?? [], 1, 'output-top5-bars'),
      ],
      'Synthetic miniature demo (d=8, V=32, untied W_lm_head, Float32) — educational next-token probabilities, not 31.6B checkpoint logits.',
      'output-token-strip', 'outputToken', 'output-synthetic-disclaimer',
    );
  }

  private renderCutawayEditorial(
    state: SceneState,
    activePart: string | null,
    cutaway: CutawaySceneGeometry | null,
    activeExecution: HybridExecutionResult | null = null,
    decodeSession: HybridDecodeSession | null = null,
  ): void {
    const panel = this.els.editorialPanel;
    panel.classList.remove('is-tour-mode');
    panel.innerHTML = '';

    // 0. Clickable Cross-Bay Continuity Breadcrumb at top of every cutaway panel
    const breadcrumb = this.buildCrossBayBreadcrumb(
      state,
      cutaway,
      activeExecution,
      decodeSession,
    );
    if (breadcrumb) {
      panel.appendChild(breadcrumb);
    }

    if (decodeSession) {
      panel.appendChild(
        this.buildArDecodeSessionCard(decodeSession, state.precision, state.mode, state.spineWaveMode),
      );
    }

    // 1. If user clicked/hovered a specific tensor slab inside the cutaway, show its details!
    const partInfo: CutawayPartInfo | undefined =
      activePart && cutaway ? cutaway.partCatalog[activePart] : undefined;

    const makeCutawayActions = (includeClear: boolean, backLabel: string): HTMLDivElement => {
      const actions = el('div', 'ed-actions');
      if (includeClear && state.selectedPart !== null) {
        actions.appendChild(mkBtn('ed-cta-btn ed-cta-secondary', 'All Layer Internals', () => this.cb.onClearSelection()));
      }
      if (state.mode === 'cutaway_embedding') {
        actions.appendChild(mkBtn('ed-cta-btn', '→ Bay 01 Mamba-2', () => this.cb.onInspectInternals('M', 1), 'embed-cta-bay01'));
      } else if (state.mode === 'cutaway_output') {
        actions.appendChild(mkBtn('ed-cta-btn', '← Bay 52 Final MoE', () => this.cb.onInspectInternals('E', 52), 'output-cta-bay52'));
      }
      actions.appendChild(mkBtn('ed-cta-btn ed-cta-secondary', backLabel, () => this.cb.onSelectMode('tower')));
      return actions;
    };

    if (partInfo) {
      panel.append(mkHeader(partInfo.title, partInfo.badge, 'ed-badge ed-badge-active'), el('p', 'ed-body', partInfo.summary), mkSpecs(partInfo.specs));
      if (state.mode === 'cutaway_embedding') {
        const embCard = this.buildEmbeddingCutawayInspector(state, activeExecution, decodeSession);
        if (embCard) panel.appendChild(embCard);
      } else if (state.mode === 'cutaway_output' && !decodeSession) {
        const outCard = this.buildOutputCutawayInspector(state, activeExecution, decodeSession);
        if (outCard) panel.appendChild(outCard);
      } else if (state.mode === 'cutaway_gqa') {
        panel.appendChild(this.buildGqaHeadSelector(state.selectedPart, cutaway?.gqaStats?.selectedQueryHead ?? parseQueryHeadPartId(state.hoveredPart)));
      } else if (state.mode === 'cutaway_mamba') {
        const effHead = cutaway?.mambaStats?.activeHead ?? state.mambaActiveHead;
        panel.append(
          this.buildMambaTemporalControls(state, cutaway),
          this.buildMambaHeadSelector(effHead, state.selectedPart, state.hoveredPart),
        );
      } else if (state.mode === 'cutaway_moe') {
        panel.appendChild(this.buildMoeInspectorControls(state, cutaway));
      }
      panel.appendChild(makeCutawayActions(true, '← 52-Layer Tower'));
      return;
    }

    // 2. Otherwise show the rich Cutaway Overview card
    const isFp8 = state.precision === 'fp8_selective';
    let titleText = '';
    let badgeText = '';
    let goldBadge = false;
    let bodyText = '';
    let specs: string[] = [];

    if (state.mode === 'cutaway_embedding') {
      titleText = 'Embedding Cutaway (NoPE)';
      badgeText = '131,072 × 2,688 · Untied';
      bodyText =
        'Untied token lookup gathers one 2,688-channel row of W_embed per token ID directly into X₀ with zero matrix multiply. Nemotron 3 Nano uses NoPE — no positional embeddings are added here; causal order arrives downstream in Bay 01 Mamba-2.';
      specs = [
        'Untied table: 131,072 vocab × 2,688 hidden (~352M params · tie_word_embeddings: false)',
        'Absent positional embeddings (NoPE): zero W_pos or RoPE — clean extrapolation toward 1M context',
        'Bit-exact hand-off: Embedding output X₀ feeds directly onto the emerald spine into Bay 01 Mamba-2',
      ];
    } else if (state.mode === 'cutaway_output') {
      titleText = 'Output & Untied LM Head';
      badgeText = '2,688 → 131,072 · ε=1e−5';
      goldBadge = isFp8;
      bodyText =
        'After Bay 52 Final MoE, the emerald residual stream Y passes through Final RMSNorm (ε = 1e−5) and an independent untied LM Head (W_lm_head ≠ W_embed) to emit 131,072 vocabulary logits and next-token probabilities.';
      specs = [
        'Bay 52 MoE Y → Final RMSNorm (2,688, ε=1e−5) → Untied W_lm_head (2,688 × 131,072)',
        'Untied output projection (~352M params) decouples next-token logits from input token embeddings',
        'Synthetic miniature readout (d=8, V=32, Float32) demonstrates exact math — not 31.6B checkpoint logits',
      ];
    } else if (state.mode === 'cutaway_mamba') {
      const isFeeder = state.mambaBayId === 42;
      titleText = isFeeder ? 'Mamba-2 Cutaway · Bay 42 (Feeder)' : 'Mamba-2 Cutaway · Bay 01';
      badgeText = isFeeder && isFp8 ? 'BF16 Preserved §4.2' : '47.1 MiB Fixed';
      goldBadge = isFeeder && isFp8;
      bodyText = isFeeder
        ? 'Feeder before Bay 43 GQA — preserved in BF16 (§4.2). Deterministic miniature sim (d=8, 16H/8G, dₕ=4, dₛ=4; Float32, rounded): sequence decks grow with T while Conv1D & Hₜ stay fixed.'
        : 'Deterministic miniature Mamba-2 sim (d=8, 16H/8G, dₕ=4, dₛ=4; Float32, rounded). Sequence decks grow with T while the 4-tap Conv1D buffer and Hₜ₋₁ ⇄ Hₜ pedestal stay fixed.';
      specs = [
        ...(activeExecution || decodeSession
          ? [
              isFeeder
                ? 'Unified 52-layer stream: Residual Y feeds Bay 43 GQA Input X bit-exact'
                : 'Unified 52-layer stream: Input X = Untied Embedding X₀ (NoPE) · Residual Y → Bay 02 MoE X',
            ]
          : []),
        'Persistent storage (23 bays): 46.0 MiB SSM (FP32) + ~1.08 MiB Conv1D (BF16) ≈ 47.1 MiB fixed · H_history is browser-only playback',
        isFeeder
          ? 'Bay 42 Feeder metadata (§4.2): W_in, W_out, Conv1D preserved in BF16 (gold rim); live sim runs Float32'
          : `Bay 01 metadata (§4.2): W_in & W_out ${isFp8 ? 'FP8' : 'BF16'} · Conv1D ALWAYS BF16 · SSM FP32 (live sim runs Float32)`,
        'Gate FIRST (y·SiLU(z)) → 8-Group RMSNorm (ε=1e−5, norm_before_gate=False) · Select H00–H15 below.',
      ];
    } else if (state.mode === 'cutaway_moe') {
      const fTok = cutaway?.moeStats?.focusToken ?? Math.max(0, state.tokens - 1);
      const absFTok = fTok + (cutaway?.moeSim?.startTokenOffset ?? 0);
      const tokLabel = cutaway?.moeSim?.tokenLabels[fTok] ?? `t${absFTok}`;
      titleText = state.moeBayId === 52 ? 'MoE 128+1 Cutaway · Bay 52 (Final)' : 'MoE 128+1 Cutaway · Bay 02';
      badgeText = isFp8 ? 'FP8 Experts · FP32 Router' : `6 / 128 Active · t${absFTok}`;
      goldBadge = isFp8;
      bodyText =
        `Runs a deterministic miniature MoE simulator (d=8, 128 routed top-6, d_exp=4, d_shared=8 = 2×, ×2.5; Float32 storage, rounded outputs). For token t${absFTok} "${tokLabel}", RMSNorm forks in parallel into the sparse 128-expert bank (non-gated ReLU², no gate_proj) and the always-on 2× shared expert.`;
      specs = [
        ...(activeExecution || decodeSession
          ? [
              state.moeBayId === 52
                ? 'Unified 52-layer stream: Final Residual Y → Final RMSNorm (ε=1e−5) → Untied LM Head'
                : 'Unified 52-layer stream: Input X = Bay 01 Mamba-2 Residual Y bit-exact',
            ]
          : []),
        'Router: sigmoid(W_router·U) + e_score_correction_bias selects Top-6; unbiased σ gathers weights → norm × 2.5 (Router stays FP32 in FP8 Selective)',
        SHARED_EXPERT_NOTE + ' (added unscaled at 1.0× alongside Top-6 routed sum)',
        '1.30B params/layer × 23 = 29.8B (~94% of 31.6B weights) · 0 B dynamic token cache (strictly per-token independent)',
      ];
    } else {
      const perBayKiB = ((isFp8 ? 512 : 1024) * state.tokens) / 1024;
      const gqaEps = formatEpsLabel(cutaway?.gqaSim?.rmsEps ?? 1e-5);
      titleText = `GQA Cutaway · Bay ${formatBayId(state.gqaBayId)}`;
      badgeText = isFp8 ? 'BF16 Compute · FP8 KV' : '32Q / 2KV · NoPE';
      goldBadge = isFp8;
      bodyText =
        `Thirty-two query heads (Group 0: Q00–Q15 → KV₀; Group 1: Q16–Q31 → KV₁) drive a deterministic miniature simulator with Float32 tensor storage and rounded outputs (d=8, dₕ=4, NoPE, ε=${gqaEps}). Hover or click any cell for rounded numerical explanations.`;
      specs = [
        ...(activeExecution || decodeSession
          ? [
              state.gqaBayId === 43
                ? `Unified 52-layer stream: Input X = Bay 42 Mamba-2 Feeder Residual Y bit-exact (ε=${gqaEps})`
                : `Unified 52-layer stream: Input X = Bay 05 Mamba-2 Feeder Residual Y bit-exact (ε=${gqaEps})`,
            ]
          : []),
        `Shared KV cache: 2 KV heads × ${state.tokens} tokens = ${perBayKiB} KiB (${isFp8 ? '+0.5 KiB/tok FP8 storage' : '+1 KiB/tok BF16 storage'})`,
        isFp8
          ? 'Production precision metadata (§4.2): Q/K/V/O compute BF16; KV storage FP8 (miniature sim uses Float32 storage)'
          : 'Production precision metadata: BF16 weights/KV (toggle FP8 Selective for §4.2; miniature sim uses Float32 storage)',
        'Click any Q00–Q31 head below to switch its group’s live Scores & Softmax textures.',
      ];
    }

    const header = mkHeader(titleText, badgeText, goldBadge ? 'ed-badge ed-badge-gold' : 'ed-badge');
    const p = el('p', 'ed-body', bodyText);
    const list = mkSpecs(specs);
    const actions = makeCutawayActions(false, '← Back to 52-Layer Tower');

    if (state.mode === 'cutaway_embedding') {
      panel.append(header, p);
      const embCard = this.buildEmbeddingCutawayInspector(state, activeExecution, decodeSession);
      if (embCard) panel.appendChild(embCard);
      panel.appendChild(list);
    } else if (state.mode === 'cutaway_output') {
      panel.append(header, p);
      if (state.executionMode !== 'ar_decode' || !decodeSession) {
        const outCard = this.buildOutputCutawayInspector(state, activeExecution, decodeSession);
        if (outCard) panel.appendChild(outCard);
      }
      panel.appendChild(list);
    } else if (state.mode === 'cutaway_moe') {
      panel.append(header, p, this.buildMoeInspectorControls(state, cutaway), list);
    } else if (state.mode === 'cutaway_mamba') {
      const effHead = cutaway?.mambaStats?.activeHead ?? state.mambaActiveHead;
      panel.append(
        header,
        p,
        this.buildMambaTemporalControls(state, cutaway),
        this.buildMambaHeadSelector(effHead, state.selectedPart, state.hoveredPart),
        list,
      );
    } else {
      panel.append(header, p, list);
      if (state.mode === 'cutaway_gqa') {
        panel.appendChild(this.buildGqaHeadSelector(state.selectedPart, cutaway?.gqaStats?.selectedQueryHead ?? parseQueryHeadPartId(state.hoveredPart)));
      }
    }
    panel.appendChild(actions);
  }

  /** Compact Focused Token (t0..t_{T-1}) & Top-6 Winning Expert selector inside MoE inspector. */
  private buildMoeInspectorControls(
    state: SceneState,
    cutaway: CutawaySceneGeometry | null,
  ): HTMLDivElement {
    const wrap = el('div', 'qhead-selector', undefined, 'moe-inspector-controls');
    const sim = cutaway?.moeSim ?? null;
    const simTokens = sim?.tokens ?? state.tokens;
    const focusTok = Math.min(simTokens - 1, cutaway?.moeStats?.focusToken ?? Math.max(0, simTokens - 1));
    const absFocusTok = (sim?.startTokenOffset ?? 0) + focusTok;
    const focusExp = cutaway?.moeStats?.focusExpert ?? cutaway?.moeStats?.activeExpertIds[0] ?? 0;

    const tokTop = el('div', 'qhead-top-row');
    tokTop.appendChild(el('span', 'qhead-heading', `Focused Token: t${absFocusTok} "${sim?.tokenLabels[focusTok] ?? `t${absFocusTok}`}" (${focusTok + 1}/${simTokens})`));
    wrap.appendChild(tokTop);

    const cycleRow = el('div', 'mtemp-controls-row');
    cycleRow.append(
      mkBtn('mtemp-btn', '◀', () => this.cb.onStepMoeFocusToken(-1), 'moe-t-prev', 'Previous token (t − 1)', simTokens <= 1),
      mkToggle(
        `mtemp-btn mtemp-play-btn${state.moeTokenCycling ? ' is-playing' : ''}`,
        state.moeTokenCycling ? '❚❚ Pause t' : '▶ Cycle t',
        () => this.cb.onToggleMoeTokenCycle(),
        state.moeTokenCycling,
        undefined,
        'moe-t-cycle',
        'Cycle tokens t = 0 → T−1 to watch Top-6 active experts switch independently (0 B cache)',
        simTokens <= 1,
      ),
      mkBtn('mtemp-btn', '▶', () => this.cb.onStepMoeFocusToken(1), 'moe-t-next', 'Next token (t + 1)', simTokens <= 1),
    );
    wrap.appendChild(cycleRow);

    const tokGrid = el('div', 'moe-token-grid');
    for (let t = 0; t < simTokens; t++) {
      const absT = (sim?.startTokenOffset ?? 0) + t;
      const lbl = sim?.tokenLabels[t] ?? '';
      const isSel = t === focusTok;
      tokGrid.appendChild(
        mkToggle(`moe-tok-btn${isSel ? ' is-selected' : ''}`, `t${absT} ${lbl}`, () => this.cb.onSelectMoeFocusToken(t), isSel, ['moeToken', String(t)], undefined, `Inspect routing for token t${absT} "${lbl}"`),
      );
    }
    wrap.appendChild(tokGrid);

    if (sim) {
      wrap.appendChild(el('div', 'qhead-group-label', `Top-6 Active Experts for t${absFocusTok} (×2.5 scaled, click to inspect):`));
      const weightReveal = resolveMoeSidebarWeightReveal(state, cutaway);
      const expGrid = el('div', 'moe-topk-grid');
      for (let j = 0; j < sim.topK; j++) {
        const eid = sim.topk_indices[focusTok * sim.topK + j];
        const w = sim.topk_weights[focusTok * sim.topK + j];
        const weightText = !weightReveal.masked
          ? w.toFixed(2)
          : state.moeStepperStep < 2 || j > weightReveal.activeSlot
            ? '—'
            : j < weightReveal.activeSlot || weightReveal.isActiveSlotFinal
              ? w.toFixed(2)
              : '…';
        const isSel = eid === focusExp;
        const btn = mkToggle(`moe-exp-btn${isSel ? ' is-selected' : ''}`, '', () => this.cb.onSelectMoeExpert(eid), isSel, ['moeExpert', String(eid)]);
        btn.innerHTML = `<span>${formatExpertId(eid)}</span><span class="moe-exp-w">${weightText}</span>`;
        expGrid.appendChild(btn);
      }
      wrap.appendChild(expGrid);
    }
    return wrap;
  }

  /** Interactive Q00..Q31 head selector grouped into 16:1 KV banks inside GQA inspector. */
  private buildGqaHeadSelector(selectedPart: string | null, head: number | null): HTMLDivElement {
    const wrap = el('div', 'qhead-selector', undefined, 'gqa-head-selector');
    const activeHead = head ?? parseQueryHeadPartId(selectedPart);
    const pinnedHead = parseQueryHeadPartId(selectedPart);
    const topRow = el('div', 'qhead-top-row');
    topRow.appendChild(
      el('span', 'qhead-heading', activeHead !== null ? `Query Head ${formatQueryHeadId(activeHead)} → KV${activeHead < 16 ? 0 : 1}` : 'Select Query Head (Q00–Q31)'),
    );
    if (pinnedHead !== null) topRow.appendChild(mkBtn('qhead-clear-btn', 'All 32', () => this.cb.onSelectPart(null)));
    wrap.appendChild(topRow);

    for (const grp of [
      { title: 'Group 0 → KV₀ (Q00–Q15)', start: 0, end: 15 },
      { title: 'Group 1 → KV₁ (Q16–Q31)', start: 16, end: 31 },
    ]) {
      const grpEl = el('div', 'qhead-group');
      const grid = el('div', 'qhead-grid');
      for (let i = grp.start; i <= grp.end; i++) {
        const isSel = pinnedHead === i;
        grid.appendChild(
          mkToggle(`qhead-btn${isSel ? ' is-selected' : ''}${activeHead === i ? ' is-active' : ''}`, formatQueryHeadId(i), () => this.cb.onSelectPart(isSel ? null : `q-head-${i}`), isSel, ['qhead', String(i)]),
        );
      }
      grpEl.append(el('div', 'qhead-group-label', grp.title), grid);
      wrap.appendChild(grpEl);
    }
    return wrap;
  }

  /** Compact Recurrence Time (t = 0..T-1) playback & zero-padding control inside Mamba-2 inspector. */
  private buildMambaTemporalControls(
    state: SceneState,
    cutaway: CutawaySceneGeometry | null,
  ): HTMLDivElement {
    const wrap = el('div', 'qhead-selector mamba-temporal-box', undefined, 'mamba-temporal-controls');
    const sim = cutaway?.mambaSim ?? null;
    const simTokens = sim?.tokens ?? state.tokens;
    const tok = Math.max(0, Math.min(simTokens - 1, cutaway?.mambaStats?.stateTokenIndex ?? state.mambaStateToken ?? simTokens - 1));
    const absTok = (sim?.startTokenOffset ?? 0) + tok;
    const zeroPads = Math.max(0, 3 - tok - (sim?.initialConvHistory ?? 0));

    const topRow = el('div', 'qhead-top-row');
    const padPill = el(
      'span',
      zeroPads > 0 ? 'mtemp-pad-pill is-padded' : 'mtemp-pad-pill',
      zeroPads > 0 ? `${zeroPads} zero-pad` : sim?.hasInitialState ? 'carried 4-tap' : 'full 4-tap',
    );
    padPill.title =
      zeroPads > 0
        ? `Causal Conv1D left-pads ${zeroPads} slot${zeroPads === 1 ? '' : 's'} with 0 at t=${absTok}`
        : sim?.hasInitialState
          ? '3 taps carried from prior Conv1D boundary state + 1 newly computed tap'
          : 'All 4 causal Conv1D taps hold live token inputs (t−3..t)';
    topRow.append(
      el('span', 'qhead-heading', `Recurrence t${absTok} "${sim?.tokenLabels[tok] ?? `t${absTok}`}" (${tok + 1}/${simTokens})`),
      padPill,
    );
    wrap.appendChild(topRow);

    const ctrlRow = el('div', 'mtemp-controls-row');
    ctrlRow.append(
      mkBtn('mtemp-btn', '◀', () => this.cb.onStepMambaStateToken(-1), 'mamba-t-prev', 'Previous recurrence token (t − 1)', simTokens <= 1),
      mkToggle(
        `mtemp-btn mtemp-play-btn${state.mambaTemporalPlaying ? ' is-playing' : ''}`,
        state.mambaTemporalPlaying ? '❚❚ Pause t' : '▶ Step t',
        () => this.cb.onToggleMambaTemporalPlay(),
        state.mambaTemporalPlaying,
        undefined,
        'mamba-t-play',
        'Play token recurrence t = 0 → T−1 to watch Conv1D shift & Hₜ overwrite in place',
        simTokens <= 1,
      ),
      mkBtn('mtemp-btn', '▶', () => this.cb.onStepMambaStateToken(1), 'mamba-t-next', 'Next recurrence token (t + 1)', simTokens <= 1),
    );
    if (state.mambaStateToken !== null) {
      ctrlRow.appendChild(
        mkBtn('qhead-clear-btn', 'Latest', () => this.cb.onSelectMambaStateToken(null), 'mamba-t-latest', 'Follow latest sequence token (T − 1)'),
      );
    }
    wrap.appendChild(ctrlRow);

    const tokGrid = el('div', 'mtemp-token-grid');
    for (let t = 0; t < simTokens; t++) {
      const absT = (sim?.startTokenOffset ?? 0) + t;
      const isSel = t === tok;
      tokGrid.appendChild(
        mkToggle(`mtemp-tok-btn${isSel ? ' is-selected' : ''}`, `t${absT}`, () => this.cb.onSelectMambaStateToken(t), isSel, ['mambaToken', String(t)], undefined, `Inspect recurrence at t${absT} "${sim?.tokenLabels[t] ?? ''}"`),
      );
    }
    wrap.append(tokGrid, el('div', 'mtemp-note', 'Browser-only H_history playback · Prod keeps 1 fixed buffer (47.1 MiB)'));
    return wrap;
  }

  /** Interactive H00..H15 head selector grouped into 8 B/C groups (G0..G7, 2 mini heads/group). */
  private buildMambaHeadSelector(
    activeMambaHead: number,
    selectedPart: string | null,
    hoveredPart: string | null,
  ): HTMLDivElement {
    const wrap = el('div', 'qhead-selector', undefined, 'mamba-head-selector');
    const activeHead = parseMambaHeadPartId(hoveredPart ?? selectedPart) ?? activeMambaHead;
    const pinnedHead = parseMambaHeadPartId(selectedPart);

    const topRow = el('div', 'qhead-top-row');
    topRow.appendChild(el('span', 'qhead-heading', `SSM Head ${formatMambaHeadId(activeHead)} · Group G${mambaGroupForHead(activeHead)} (16 mini / 64 prod)`));
    if (pinnedHead !== null) topRow.appendChild(mkBtn('qhead-clear-btn', 'Clear', () => this.cb.onSelectPart(null)));
    wrap.appendChild(topRow);

    const groupsGrid = el('div', 'mhead-groups-grid');
    for (let g = 0; g < 8; g++) {
      const pair = el('div', 'mhead-pair');
      const row = el('div', 'mhead-pair-row');
      for (let local = 0; local < 2; local++) {
        const h = g * 2 + local;
        const isSel = pinnedHead === h || (pinnedHead === null && activeMambaHead === h);
        row.appendChild(
          mkToggle(`qhead-btn${isSel ? ' is-selected' : ''}${activeHead === h ? ' is-active' : ''}`, formatMambaHeadId(h), () => this.cb.onSelectPart(pinnedHead === h ? null : `mamba-head-${h}`), isSel, ['mhead', String(h)]),
        );
      }
      pair.append(el('div', 'mhead-pair-label', `G${g}`), row);
      groupsGrid.appendChild(pair);
    }
    wrap.appendChild(groupsGrid);
    return wrap;
  }

  dispose(): void {
    for (const fn of this.cleanupFns) fn();
    this.cleanupFns.length = 0;
  }
}

export type ControlsUI = MacroControls;
