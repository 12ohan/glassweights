import {
  formatBytesAdaptive,
  formatMiB,
  formatTokenCount,
  logPositionFromTokens,
  MAX_SCALING_TOKENS,
  memoryCrossovers,
  memoryFor,
  tokensFromLogPosition,
} from '../model/memory';
import type { NemotronSpec, PrecisionMode } from '../model/spec';
import { bindRadios, bindRange, el, handleModalTabTrap, restoreFocusIfConnected } from './controls';

export interface MemoryChartCallbacks {
  onClose: () => void;
  onPrecisionChange: (mode: PrecisionMode) => void;
  onProbeTokensChange: (tokens: number) => void;
}

const SVG_NS = 'http://www.w3.org/2000/svg';
const MONO_FONT = 'ui-monospace, SFMono-Regular, Menlo, monospace';
const QUICK_JUMPS: readonly { label: string; tokens: number }[] = [
  { label: '1K', tokens: 1024 },
  { label: '8K', tokens: 8192 },
  { label: '32K', tokens: 32_768 },
  { label: '128K', tokens: 131_072 },
  { label: '256K', tokens: 262_144 },
  { label: '1M', tokens: MAX_SCALING_TOKENS },
];

const VB_W = 680;
const VB_H = 310;
const PAD_L = 68;
const PAD_R = 152;
const PAD_T = 24;
const PAD_B = 36;
const PLOT_W = VB_W - PAD_L - PAD_R;
const PLOT_H = VB_H - PAD_T - PAD_B;

const MIN_Y_BYTES = 16 * 1024; // 16 KiB
const MAX_Y_BYTES = 80 * 1024 * 1024 * 1024; // 80 GiB
const LOG_MAX_T = Math.log(MAX_SCALING_TOKENS);
const LOG_MIN_Y = Math.log(MIN_Y_BYTES);
const LOG_SPAN_Y = Math.log(MAX_Y_BYTES) - LOG_MIN_Y;

function mapX(tokens: number): number {
  const clamped = Math.max(1, Math.min(MAX_SCALING_TOKENS, tokens));
  return PAD_L + (Math.log(clamped) / LOG_MAX_T) * PLOT_W;
}

function mapY(bytes: number): number {
  const clamped = Math.max(MIN_Y_BYTES, Math.min(MAX_Y_BYTES, bytes));
  const norm = (Math.log(clamped) - LOG_MIN_Y) / LOG_SPAN_Y;
  return PAD_T + (1 - norm) * PLOT_H;
}

function svgEl<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number> = {},
  text?: string,
): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text !== undefined) el.textContent = text;
  return el;
}

/**
 * Zero-dependency inline SVG log-log Memory Scaling (1 -> 1M tokens) chart drawer
 * driven directly by src/model/memory.ts.
 */
export class MemoryScalingDrawer {
  private readonly spec: NemotronSpec;
  private readonly host: HTMLElement;
  private readonly cb: MemoryChartCallbacks;
  private readonly syncPrecision: (mode: PrecisionMode) => void;
  private readonly cleanupFns: (() => void)[] = [];

  private readonly card: HTMLElement;
  private readonly precisionBf16Btn: HTMLButtonElement;
  private readonly precisionFp8Btn: HTMLButtonElement;
  private readonly closeBtn: HTMLButtonElement;
  private readonly chartHost: HTMLDivElement;
  private readonly probeSlider: HTMLInputElement;
  private readonly probeOutput: HTMLOutputElement;
  private readonly jumpButtons: HTMLButtonElement[] = [];
  private readonly statsGrid: HTMLDivElement;

  private lastPrecision?: PrecisionMode;
  private lastTokens = 0;
  private probeLine!: SVGLineElement;
  private probeDots!: SVGCircleElement[];
  private isOpen = false;
  private previouslyFocused: HTMLElement | null = null;

  constructor(spec: NemotronSpec, host: HTMLElement, cb: MemoryChartCallbacks) {
    this.spec = spec;
    this.host = host;
    this.cb = cb;

    this.host.innerHTML = '';

    const backdrop = el('div', 'mem-drawer-backdrop');
    this.on(backdrop, 'click', () => this.cb.onClose());

    const card = el('section', 'mem-drawer-card');
    card.setAttribute('role', 'dialog');
    card.setAttribute('aria-modal', 'true');
    card.setAttribute('aria-labelledby', 'mem-drawer-title');
    card.tabIndex = -1;
    this.card = card;
    this.on(this.card, 'keydown', (ev) => {
      if (this.isOpen) handleModalTabTrap(this.card, ev);
    });
    if (typeof document !== 'undefined') {
      const onDocKeydown = (ev: KeyboardEvent) => {
        if (this.isOpen && !ev.defaultPrevented) handleModalTabTrap(this.card, ev);
      };
      document.addEventListener('keydown', onDocKeydown);
      this.cleanupFns.push(() => document.removeEventListener('keydown', onDocKeydown));
    }

    const header = el('div', 'mem-drawer-header');
    const titleWrap = el('div', 'mem-drawer-title-wrap');
    const title = el('h2', 'mem-drawer-title', 'Sequence State Memory Scaling (1 → 1M Tokens)');
    title.id = 'mem-drawer-title';
    titleWrap.append(
      title,
      el('p', 'mem-drawer-subtitle', 'Log-log comparison of Nemotron 3 Nano (47.1 MiB Mamba-2 fixed + 6 GQA KV layers) vs. a 52-layer pure GQA Transformer.'),
    );

    const headerActions = el('div', 'mem-drawer-actions');
    const seg = el('div', 'segmented-control mem-drawer-seg');
    seg.setAttribute('role', 'radiogroup');
    seg.setAttribute('aria-label', 'Chart precision mode');

    const mkRadio = (label: string) => {
      const b = el('button', 'seg-btn', label);
      b.type = 'button';
      b.setAttribute('role', 'radio');
      return b;
    };
    this.precisionBf16Btn = mkRadio('BF16');
    this.precisionFp8Btn = mkRadio('FP8 Selective');
    this.syncPrecision = bindRadios([this.precisionBf16Btn, this.precisionFp8Btn],
      ['bf16', 'fp8_selective'], this.cb.onPrecisionChange, this.cleanupFns);
    seg.append(this.precisionBf16Btn, this.precisionFp8Btn);

    this.closeBtn = el('button', 'mem-close-btn', '×');
    this.closeBtn.type = 'button';
    this.closeBtn.setAttribute('aria-label', 'Close Memory Scaling chart');
    this.on(this.closeBtn, 'click', () => this.cb.onClose());

    headerActions.append(seg, this.closeBtn);
    header.append(titleWrap, headerActions);

    this.chartHost = el('div', 'mem-chart-svg-wrap');

    const probeBox = el('div', 'mem-probe-box');
    const probeTop = el('div', 'mem-probe-top');
    const probeLabel = el('label', 'mem-probe-label', 'Context length probe (log scale)');
    probeLabel.htmlFor = 'mem-probe-slider';
    this.probeOutput = el('output', 'mem-probe-output');
    this.probeOutput.setAttribute('for', 'mem-probe-slider');
    probeTop.append(probeLabel, this.probeOutput);

    this.probeSlider = el('input', 'mem-probe-slider');
    this.probeSlider.id = 'mem-probe-slider';
    this.probeSlider.type = 'range';
    this.probeSlider.min = '0';
    this.probeSlider.max = '1000';
    this.probeSlider.step = '1';
    this.probeSlider.setAttribute('aria-label', 'Context length from 1 to 1,048,576 tokens');
    bindRange(this.probeSlider, value => this.cb.onProbeTokensChange(tokensFromLogPosition(value / 1000)), this.cleanupFns);

    const jumpRow = el('div', 'mem-jump-row');
    jumpRow.appendChild(el('span', 'mem-jump-label', 'Quick jump:'));
    for (const j of QUICK_JUMPS) {
      const btn = el('button', 'mem-jump-btn', j.label);
      btn.type = 'button';
      btn.dataset.tokens = String(j.tokens);
      this.on(btn, 'click', () => this.cb.onProbeTokensChange(j.tokens));
      this.jumpButtons.push(btn);
      jumpRow.appendChild(btn);
    }

    this.statsGrid = el('div', 'mem-stats-grid', undefined, 'memory-probe-stats');
    probeBox.append(probeTop, this.probeSlider, jumpRow, this.statsGrid);

    const footnote = el('footer', 'mem-footnote');
    footnote.innerHTML =
      '<strong>Benchmark context</strong> (NVIDIA Technical Report, <a href="https://arxiv.org/abs/2512.20848" target="_blank" rel="noopener noreferrer">arXiv:2512.20848v1</a>): ' +
      'RULER-100 @ 1M = <strong>86.34</strong> (reasoning-off, Table 3); up to <strong>3.3× throughput</strong> vs. Qwen3-30B-A3B-Thinking &amp; <strong>2.2×</strong> vs. GPT-OSS-20B on a single H200 at 8K input / 16K output (Figure 1, noting cross-model precision differences across published baselines).';

    card.append(header, this.chartHost, probeBox, footnote);
    this.host.append(backdrop, card);
  }

  private on<K extends keyof HTMLElementEventMap>(
    el: Element,
    type: K,
    handler: (ev: HTMLElementEventMap[K]) => void,
  ): void {
    el.addEventListener(type, handler as EventListener);
    this.cleanupFns.push(() => el.removeEventListener(type, handler as EventListener));
  }

  sync(open: boolean, precision: PrecisionMode, probeTokens: number): void {
    const wasOpen = this.isOpen;
    this.isOpen = open;
    this.host.hidden = !open;
    if (!open) {
      if (wasOpen) {
        const prev = this.previouslyFocused;
        this.previouslyFocused = null;
        restoreFocusIfConnected(prev);
      }
      return;
    }

    if (!wasOpen) {
      const active =
        typeof document !== 'undefined'
          ? (document.activeElement as HTMLElement | null)
          : null;
      this.previouslyFocused = active && typeof active.focus === 'function' ? active : null;
    }

    const clampedTokens = Number.isFinite(probeTokens)
      ? Math.max(1, Math.min(MAX_SCALING_TOKENS, Math.round(probeTokens))) : 1;
    // Model and viewBox are fixed per drawer. CSS scales the entire SVG on resize.
    const redraw = precision !== this.lastPrecision;
    if (redraw) {
      this.lastPrecision = precision;
      this.syncPrecision(precision);
      this.renderSvg(precision);
    }
    if (redraw || clampedTokens !== this.lastTokens) {
      this.lastTokens = clampedTokens;

      const sliderPos = String(Math.round(logPositionFromTokens(clampedTokens) * 1000));
      if (this.probeSlider.value !== sliderPos) {
        this.probeSlider.value = sliderPos;
      }
      this.probeOutput.textContent = `${formatTokenCount(clampedTokens)} tokens`;

      for (const btn of this.jumpButtons) {
        btn.classList.toggle('is-active', Number(btn.dataset.tokens) === clampedTokens);
      }

      this.renderProbeStats(precision, clampedTokens);
    }

    if (!wasOpen && typeof this.closeBtn.focus === 'function') {
      this.closeBtn.focus();
    }
  }

  private renderSvg(precision: PrecisionMode): void {
    const cross = memoryCrossovers(this.spec, precision);
    const isFp8 = precision === 'fp8_selective';

    const f = (n: number) => n.toFixed(1);
    const ln = (x1: number, y1: number, x2: number, y2: number, extra: Record<string, string | number>) =>
      svgEl('line', { x1: f(x1), y1: f(y1), x2: f(x2), y2: f(y2), ...extra });
    const txt = (x: number, y: number, s: string, extra: Record<string, string | number>) =>
      svgEl('text', { x: f(x), y: f(y), ...extra }, s);

    const svg = svgEl('svg', {
      viewBox: `0 0 ${VB_W} ${VB_H}`,
      class: 'mem-svg',
      role: 'img',
      'aria-label': `Log-log memory scaling chart from 1 to 1M tokens in ${isFp8 ? 'FP8 Selective' : 'BF16'} mode`,
    });

    svg.appendChild(svgEl('rect', { x: PAD_L, y: PAD_T, width: PLOT_W, height: PLOT_H, fill: '#FAFBFC', stroke: '#DFE4EC', 'stroke-width': 1 }));

    const xTicks: readonly [number, string][] = [
      [1, '1'], [10, '10'], [100, '100'], [1024, '1K'], [8192, '8K'],
      [32_768, '32K'], [131_072, '128K'], [MAX_SCALING_TOKENS, '1M'],
    ];
    for (const [tokens, label] of xTicks) {
      const x = mapX(tokens);
      svg.append(
        ln(x, PAD_T, x, PAD_T + PLOT_H, { stroke: tokens === MAX_SCALING_TOKENS ? '#CBD5E1' : '#E8EDF5', 'stroke-width': 1 }),
        txt(x, PAD_T + PLOT_H + 16, label, { 'text-anchor': 'middle', fill: '#475569', 'font-size': 10, 'font-family': MONO_FONT }),
      );
    }

    svg.appendChild(txt(PAD_L + PLOT_W * 0.5, VB_H - 4, 'Cached sequence length (tokens, log scale)', { 'text-anchor': 'middle', fill: '#64748B', 'font-size': 10, 'font-weight': 600 }));

    const yTicks: readonly [number, string, boolean?][] = [
      [32 * 1024, '32 KiB'], [256 * 1024, '256 KiB'], [4 * 1024 * 1024, '4 MiB'],
      [cross.at1M.fixedMambaBytes, '47.1 MiB', true],
      [512 * 1024 * 1024, '512 MiB'], [4 * 1024 * 1024 * 1024, '4 GiB'], [64 * 1024 * 1024 * 1024, '64 GiB'],
    ];
    for (const [bytes, label, isMambaBase] of yTicks) {
      const y = mapY(bytes);
      svg.append(
        ln(PAD_L, y, PAD_L + PLOT_W, y, {
          stroke: isMambaBase ? '#38BDF8' : '#E8EDF5',
          'stroke-width': isMambaBase ? 1.2 : 1,
          'stroke-dasharray': isMambaBase ? '4 3' : 'none',
        }),
        txt(PAD_L - 8, y + 3.5, label, {
          'text-anchor': 'end', fill: isMambaBase ? '#0284C7' : '#475569',
          'font-size': 10, 'font-weight': isMambaBase ? 700 : 500, 'font-family': MONO_FONT,
        }),
      );
    }

    // Build smooth sample curves (96 log-spaced points + exact milestone tokens)
    const sampleSet = new Set<number>([1, cross.beatsGqaTokens, cross.kvExceedsMambaTokens, MAX_SCALING_TOKENS]);
    for (let i = 0; i <= 96; i++) sampleSet.add(tokensFromLogPosition(i / 96));
    const sampleTokens = Array.from(sampleSet).sort((a, b) => a - b);

    const gqaPts: string[] = [];
    const nemotronPts: string[] = [];
    const savingsUpper: string[] = [];
    const savingsLower: string[] = [];

    for (const t of sampleTokens) {
      const m = memoryFor(this.spec, t, precision);
      const x = f(mapX(t));
      const yGqa = f(mapY(m.referenceBytes));
      const yNem = f(mapY(m.hybridTotalBytes));
      gqaPts.push(`${x},${yGqa}`);
      nemotronPts.push(`${x},${yNem}`);
      if (t >= cross.beatsGqaTokens) {
        savingsUpper.push(`${x},${yGqa}`);
        savingsLower.unshift(`${x},${yNem}`);
      }
    }

    if (savingsUpper.length > 1) {
      svg.appendChild(svgEl('polygon', { points: [...savingsUpper, ...savingsLower].join(' '), fill: 'rgba(22, 163, 74, 0.10)' }));
    }
    svg.append(
      svgEl('polyline', { points: gqaPts.join(' '), fill: 'none', stroke: '#64748B', 'stroke-width': 2.1, 'stroke-dasharray': '6 4' }),
      svgEl('polyline', { points: nemotronPts.join(' '), fill: 'none', stroke: '#1B2340', 'stroke-width': 2.6 }),
      txt(PAD_L + 8, mapY(cross.at1M.fixedMambaBytes) - 7, 'Mamba-2 fixed floor (47.1 MiB · 23 bays)', { fill: '#0284C7', 'font-size': 9.5, 'font-weight': 600 }),
    );

    const addMilestone = (
      x: number, y: number, x2: number, y2: number,
      tagX: number, tagY: number, tagW: number,
      stroke: string, titleFill: string, title: string, subtitle: string,
    ) => {
      svg.append(
        ln(x, y, x2, y2, { stroke, 'stroke-width': 1.1 }),
        svgEl('circle', { cx: f(x), cy: f(y), r: 4.5, fill: stroke, stroke: '#FFFFFF', 'stroke-width': 1.6 }),
        svgEl('rect', { x: f(tagX), y: f(tagY), width: tagW, height: 28, rx: 4, fill: '#FFFFFF', stroke, 'stroke-width': 1 }),
        txt(tagX + 6, tagY + 12, title, { fill: titleFill, 'font-size': 9.2, 'font-weight': 700 }),
        txt(tagX + 6, tagY + 23, subtitle, { fill: '#1E2430', 'font-size': 9.2, 'font-family': MONO_FONT }),
      );
    };
    const bx = mapX(cross.beatsGqaTokens);
    const by = mapY(memoryFor(this.spec, cross.beatsGqaTokens, precision).hybridTotalBytes);
    addMilestone(bx, by, bx - 16, by - 28, Math.max(PAD_L + 4, bx - 134), by - 50, 128, '#16A34A', '#15803D', 'Beats 52-layer GQA', `${cross.beatsGqaTokens.toLocaleString('en-US')} tokens`);

    const kx = mapX(cross.kvExceedsMambaTokens);
    const ky = mapY(memoryFor(this.spec, cross.kvExceedsMambaTokens, precision).hybridTotalBytes);
    addMilestone(kx, ky, kx + 12, ky + 32, Math.min(PAD_L + PLOT_W - 134, kx + 4), ky + 32, 132, '#D97706', '#B45309', 'KV > Mamba fixed', `${cross.kvExceedsMambaTokens.toLocaleString('en-US')} tokens`);

    const endX = mapX(MAX_SCALING_TOKENS);
    const endYGqa = mapY(cross.at1M.referenceBytes);
    const endYNem = mapY(cross.at1M.hybridTotalBytes);
    const addEndTag = (y: number, r: number, fill: string, labelFill: string, top: string, val: string) => {
      svg.append(
        svgEl('circle', { cx: f(endX), cy: f(y), r, fill, stroke: '#FFFFFF', 'stroke-width': 1.5 }),
        txt(endX + 10, y - 2, top, { fill: labelFill, 'font-size': 9.5, 'font-weight': 700 }),
        txt(endX + 10, y + 10, val, { fill: labelFill, 'font-size': 10.5, 'font-weight': 700, 'font-family': MONO_FONT }),
      );
    };
    addEndTag(endYGqa, 4, '#64748B', '#475569', '52-Layer GQA @ 1M', formatBytesAdaptive(cross.at1M.referenceBytes));
    addEndTag(endYNem, 4.5, '#1B2340', '#1B2340', 'Nemotron 3 Nano @ 1M', `${formatBytesAdaptive(cross.at1M.hybridTotalBytes)} (~${cross.savingsRatioAt1M.toFixed(1)}× less)`);
    svg.appendChild(ln(endX + 4, endYGqa + 6, endX + 4, endYNem - 6, { stroke: '#16A34A', 'stroke-width': 2 }));

    this.probeLine = svgEl('line', { y1: PAD_T, y2: PAD_T + PLOT_H, stroke: '#E04F33', 'stroke-width': 1.3, 'stroke-dasharray': '3 2' });
    this.probeDots = [
      svgEl('circle', { r: 4, fill: '#64748B', stroke: '#E04F33', 'stroke-width': 1.5 }),
      svgEl('circle', { r: 5, fill: '#E04F33', stroke: '#FFFFFF', 'stroke-width': 1.8 }),
    ];
    svg.append(this.probeLine, ...this.probeDots);

    const legX = PAD_L + 10;
    const legY = PAD_T + 14;
    svg.append(
      ln(legX, legY, legX + 18, legY, { stroke: '#1B2340', 'stroke-width': 2.6 }),
      txt(legX + 24, legY + 3.5, `Nemotron 3 Nano (${isFp8 ? 'FP8 KV +3 KiB/tok' : 'BF16 KV +6 KiB/tok'})`, { fill: '#1E2430', 'font-size': 10, 'font-weight': 600 }),
      ln(legX, legY + 15, legX + 18, legY + 15, { stroke: '#64748B', 'stroke-width': 2, 'stroke-dasharray': '5 3' }),
      txt(legX + 24, legY + 18.5, `52-Layer GQA Ref (${isFp8 ? '+26 KiB/tok' : '+52 KiB/tok'})`, { fill: '#475569', 'font-size': 10, 'font-weight': 500 }),
    );

    this.chartHost.innerHTML = '';
    this.chartHost.appendChild(svg);
  }

  private renderProbeStats(precision: PrecisionMode, probeTokens: number): void {
    const m = memoryFor(this.spec, probeTokens, precision);
    const x = mapX(probeTokens).toFixed(1);
    this.probeLine.setAttribute('x1', x);
    this.probeLine.setAttribute('x2', x);
    this.probeDots.forEach((dot, i) => {
      dot.setAttribute('cx', x);
      dot.setAttribute('cy', mapY(i ? m.hybridTotalBytes : m.referenceBytes).toFixed(1));
    });
    const ratio = m.referenceBytes / m.hybridTotalBytes;
    const savingsText =
      ratio >= 1
        ? `${ratio.toFixed(2)}× smaller`
        : `${(m.hybridTotalBytes / m.referenceBytes).toFixed(1)}× fixed base`;

    const cards: readonly { label: string; value: string; bytes: string; tone?: string }[] = [
      {
        label: 'Mamba-2 fixed (23 bays)',
        value: formatMiB(m.fixedMambaBytes, 1),
        bytes: `${m.fixedMambaBytes.toLocaleString('en-US')} B`,
        tone: 'cyan',
      },
      {
        label: `6 GQA KV (${precision === 'fp8_selective' ? 'FP8' : 'BF16'})`,
        value: formatBytesAdaptive(m.kvBytes),
        bytes: `${m.kvBytes.toLocaleString('en-US')} B`,
      },
      {
        label: 'Nemotron 3 Nano total',
        value: formatBytesAdaptive(m.hybridTotalBytes),
        bytes: `${m.hybridTotalBytes.toLocaleString('en-US')} B`,
        tone: 'navy',
      },
      {
        label: '52-layer GQA ref',
        value: formatBytesAdaptive(m.referenceBytes),
        bytes: `${savingsText}`,
      },
    ];

    cards.forEach((c, i) => {
      let box = this.statsGrid.children[i];
      if (!box) {
        box = this.statsGrid.appendChild(document.createElement('div'));
        box.className = `mem-stat-cell${c.tone ? ` is-${c.tone}` : ''}`;
        for (const name of ['label', 'value', 'sub']) {
          box.appendChild(document.createElement('div')).className = 'mem-stat-' + name;
        }
      }
      [c.label, c.value, c.bytes].forEach((text, j) => {
        const el = box.children[j];
        if (el.textContent !== text) el.textContent = text;
      });
    });
  }

  dispose(): void {
    for (const fn of this.cleanupFns) fn();
    this.cleanupFns.length = 0;
  }
}
