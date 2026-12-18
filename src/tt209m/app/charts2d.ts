/**
 * Native-2D Editorial Instruments (Views 5, 6, 7) for Small TwoTower 209M
 * (`src/tt209m/app/charts2d.ts`).
 *
 * View 5 `repair`     — E3a Suffix Reversal, T=16 Unmasking & E3b Mini-CRB
 * View 6 `samplers`   — 256-Tok Static T=16, S2D2 (Min-H < 4.0 Canary) & EDLM k=8
 * View 7 `scoreboard` — Stage D 4+2 Matrix, 64-pt Curves, EXPLORATORY WSD & T1 0 B-Diff
 *
 * Zero forbidden UI tokens (`Infinity`, `∞`, `NaN`, `undefined`), zero `Math.random()`.
 */

import type { MiniSamplerRunResult } from '../miniEngine';
import { toCoreArm as toCoreArmId, type Tt209mSessionState } from '../session';
import {
  ALL_ARM_IDS,
  CORE_ARM_IDS,
  escapeHtml,
  formatRollbackDrift,
  formatSafeFixed,
  type Tt209mArmId,
  type Tt209mSpecBundle,
  type Tt209mTracesBundle,
} from '../types';

// Keep the stored numeric precision in the accessible name. The chart itself
// uses rounded labels to fit small screens. One tab stop per series.
function metric(index: number, ...lines: string[]): string {
  return `tabindex="${index === 0 ? 0 : -1}" data-metric aria-keyshortcuts="Enter" aria-label="${escapeHtml(lines.join('\n'))}"`;
}

function sampleBands(left: number, right: number, top: number, bottom: number, labels: string[][]): string {
  const dx = (right - left) / Math.max(1, labels.length - 1);
  return labels.map((lines, i) =>
    `<rect ${metric(i, ...lines)} x="${left + (i - 0.5) * dx}" y="${top}" width="${dx}" height="${bottom - top}" fill="transparent" />`
  ).join('');
}

function attachMetrics(host: HTMLElement, root: HTMLElement): () => void {
  const tip = document.createElement('div');
  tip.className = 'tt209m-metric-tip';
  tip.setAttribute('role', 'tooltip');
  tip.hidden = true;
  document.body.append(tip);
  tip.tabIndex = -1;
  let expanded = false;
  let source: HTMLElement | SVGElement | null = null;
  const hide = () => {
    expanded = false;
    tip.hidden = true;
    tip.classList.remove('is-expanded');
  };
  function escape(event: KeyboardEvent) {
    if (event.key !== 'Escape' || tip.hidden) return;
    event.stopPropagation();
    event.preventDefault();
    if (expanded) source?.focus({ preventScroll: true });
    hide();
  }
  window.addEventListener('keydown', escape, true);
  window.addEventListener('resize', hide);
  const target = (e: Event) => e.target instanceof Element
    ? e.target.closest<HTMLElement | SVGElement>('[data-metric]') : null;
  function show(e: Event) {
    const mark = target(e);
    if (!mark) return hide();
    if (expanded) return;
    source = mark;
    const rect = mark.getBoundingClientRect();
    const drawer = host.parentElement?.querySelector('.tt209m-drawer:not([hidden])')?.getBoundingClientRect();
    const gap = 8;
    const limit = drawer ? drawer.left : innerWidth;
    if (limit < 120 || document.querySelector('[data-testid="model-switcher-trigger"][aria-expanded="true"]')) return hide();
    const top = Math.max(gap, host.getBoundingClientRect().top);
    const bottom = Math.min(innerHeight - gap, host.getBoundingClientRect().bottom);
    tip.style.maxWidth = Math.min(410, limit - gap * 2) + 'px';
    tip.style.maxHeight = Math.max(36, bottom - top) + 'px';
    tip.textContent = mark.getAttribute('aria-label');
    tip.hidden = false;
    tip.scrollTop = 0;
    const x = e instanceof PointerEvent ? e.clientX : rect.left + rect.width / 2;
    const y = rect.top - tip.offsetHeight > top + gap ? rect.top - tip.offsetHeight - gap : rect.bottom + gap;
    tip.style.left = Math.max(gap, Math.min(limit - tip.offsetWidth - gap, x - tip.offsetWidth / 2)) + 'px';
    tip.style.top = Math.max(top, Math.min(bottom - tip.offsetHeight, y)) + 'px';
  }
  const leave = () => { if (!expanded) hide(); };
  tip.addEventListener('focusout', hide);
  root.addEventListener('pointerover', show);
  root.addEventListener('pointerleave', leave);
  root.addEventListener('focusin', show);
  root.addEventListener('focusout', leave);
  host.onscroll = hide;
  root.addEventListener('scroll', hide, true);
  root.addEventListener('keydown', e => {
    if (e.key === 'Escape' && !tip.hidden) {
      e.stopPropagation();
      return hide();
    }
    const mark = target(e);
    if (e.key === 'Enter' && mark) {
      e.preventDefault();
      show(e);
      if (!tip.hidden) {
        expanded = true;
        tip.classList.add('is-expanded');
        tip.focus({ preventScroll: true });
      }
      return;
    }
    const direction = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
    if (!direction || !mark?.parentElement) return;
    e.stopPropagation();
    const series = Array.from(mark.parentElement.querySelectorAll<HTMLElement | SVGElement>('[data-metric]'));
    const next = series[series.indexOf(mark) + direction];
    if (next) {
      e.preventDefault();
      mark.tabIndex = -1;
      next.tabIndex = 0;
      next.focus();
    }
  });
  return () => {
    window.removeEventListener('keydown', escape, true);
    window.removeEventListener('resize', hide);
    host.onscroll = null;
    tip.remove();
  };
}

function spellToken(text: string) {
  return text.trim() ? JSON.stringify(text) : Array.from(text).map(c =>
    c === ' ' ? '[space]' : c === '\n' ? '[newline]' : c === '\t' ? '[tab]' : JSON.stringify(c)).join(' ');
}

function visibleArmsForState(state: Tt209mSessionState): readonly Tt209mArmId[] {
  return state.showBonusArms ? ALL_ARM_IDS : CORE_ARM_IDS;
}

// ============================================================================
// VIEW 5: BIDIRECTIONAL REPAIR (E3a REVERSAL + T=16 UNMASKING + E3b MINI-CRB)
// ============================================================================

export function entropyStatus(value?: number): 'PASS' | 'CANARY' | null {
  return value == null || !Number.isFinite(value) ? null : value < 4 ? 'CANARY' : 'PASS';
}

function replayNotice(error?: string | null) {
  return error ? `<details class="tt209m-warning"><summary>Trace Load Warning · Retry in controls or reload</summary>${escapeHtml(error)}</details>` : '';
}

export function buildRepairViewHtml(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
  tracesError?: string | null,
): { readonly html: string; readonly auditText: string } {
  const armIds = visibleArmsForState(state);
  const armMeta = spec.architectureSpec.arms;
  const activeArm = state.activeArmId;

  // 1. E3a 6-Arm Bidirectional Gain SVG (bar chart with generous spacing for full labels)
  const barW = 72;
  const gap = 46;
  const svgW = Math.max(660, 72 + armIds.length * (barW + gap));
  const svgH = 210;
  const baseLineY = 140;
  const barsSvg: string[] = [];

  armIds.forEach((id, idx) => {
    const p3 = spec.stageDScoreboard.arms[id].phase3;
    const gain = p3.e3a_reversal.bidir_gain_over_ar_pp;
    const x = 52 + idx * (barW + gap);
    const barH = Math.min(108, Math.max(8, Math.abs(gain) * 3.4));
    const y = baseLineY - barH;
    const fill = id === activeArm ? '#1A8A7A' : id === 'arm1_rope' ? '#3861BD' : '#64748B';
    barsSvg.push(
      `<rect ${metric(idx, armMeta[id].shortLabel, `Causal A · ${p3.e3a_reversal.tower_a_causal_acc}`,
          `Bidirectional B · ${p3.e3a_reversal.tower_b_acc}`, `Gain · ${gain} pp`)} x="${x}" y="${y.toFixed(1)}" width="${barW}" height="${barH.toFixed(1)}" rx="4" fill="${fill}" opacity="${id === activeArm ? '1' : '0.78'}" />`,
      `<text x="${x + barW / 2}" y="${(y - 6).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">+${gain.toFixed(1)} pp</text>`,
      `<text x="${x + barW / 2}" y="${baseLineY + 16}" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">${escapeHtml(armMeta[id].shortLabel)}</text>`,
      `<text x="${x + barW / 2}" y="${baseLineY + 30}" text-anchor="middle" font-size="9.5" fill="#475569">B ${(p3.e3a_reversal.tower_b_acc * 100).toFixed(1)}% vs A ${(p3.e3a_reversal.tower_a_causal_acc * 100).toFixed(1)}%</text>`,
    );
  });

  const e3aMarginSvg = `<svg data-testid="tt209m-e3a-margins-svg" viewBox="0 0 ${svgW} ${svgH}" width="100%" height="210" role="group" aria-label="E3a Bidirectional Reversal Gain over Causal Tower A">
    <line x1="28" y1="${baseLineY}" x2="${svgW - 18}" y2="${baseLineY}" stroke="#CBD5E1" stroke-width="1.5" />
    ${barsSvg.join('')}
  </svg>`;

  // 2. Iterative T=16 Unmasking Step & Entropy Curve (honest per-item handling; never silently swap #100 -> #0)
  const e3aItems = traces?.diffusionRepairTrace.e3a.items ?? [];
  const item = e3aItems[state.e3aItemIdx];
  const armE3a = item?.byArm[activeArm];
  const iter = armE3a?.iterativeUnmasking ?? null;
  const steps = iter?.steps ?? [];
  const stepIdx = Math.min(state.e3aStep, Math.max(0, steps.length - 1));
  const curStep = steps[stepIdx];

  const curveW = 560;
  const curveH = 155;
  let unmaskSvg = '';
  let unmaskSub = '';
  let tokenGridHtml = '';

  if (steps.length > 0 && curStep) {
    const ptsMean: string[] = [];
    const ptsMin: string[] = [];
    const maxH = Math.max(7.5, ...steps.map((s) => s.meanEntropy));
    steps.forEach((s, idx) => {
      const px = 38 + (idx / Math.max(1, steps.length - 1)) * (curveW - 60);
      const pyMean = curveH - 28 - (s.meanEntropy / maxH) * (curveH - 60);
      const pyMin = curveH - 28 - (s.minEntropy / maxH) * (curveH - 60);
      ptsMean.push(`${px.toFixed(1)},${pyMean.toFixed(1)}`);
      ptsMin.push(`${px.toFixed(1)},${pyMin.toFixed(1)}`);
    });
    const activeStepX =
      steps.length > 1 ? 38 + (stepIdx / (steps.length - 1)) * (curveW - 60) : 38;
    unmaskSvg = `<svg data-testid="tt209m-e3a-unmask-svg" viewBox="0 0 ${curveW} ${curveH}" width="100%" height="155" role="group" aria-label="T=16 Iterative Unmasking Entropy Trajectory">
      <line x1="38" y1="${curveH - 28}" x2="${curveW - 22}" y2="${curveH - 28}" stroke="#CBD5E1" stroke-width="1.2" />
      <line x1="${activeStepX.toFixed(1)}" y1="32" x2="${activeStepX.toFixed(1)}" y2="${curveH - 28}" stroke="#D97706" stroke-width="1.5" stroke-dasharray="4 3" />
      <polyline fill="none" stroke="#3861BD" stroke-width="2.2" points="${ptsMean.join(' ')}" />
      <polyline fill="none" stroke="#1A8A7A" stroke-width="2.0" points="${ptsMin.join(' ')}" />
      <text x="42" y="18" font-size="10.5" font-weight="600" fill="#3861BD">Mean H(p_B)</text>
      <text x="132" y="18" font-size="10.5" font-weight="600" fill="#1A8A7A">Min H(p_B) (argmin pick)</text>
      <text x="${curveW - 24}" y="${curveH - 10}" text-anchor="end" font-size="10" fill="#475569">Item #${item.itemIndex} · Step ${stepIdx + 1} / ${steps.length}</text>
      ${sampleBands(38, curveW - 22, 32, curveH - 28, steps.map((s, i) => [
        `${armMeta[activeArm].shortLabel} · Step ${i + 1}`, `Mean H · ${s.meanEntropy}`, `Min H · ${s.minEntropy}`
      ]))}
    </svg>`;
    unmaskSub = `Item #${item.itemIndex} · Step ${stepIdx + 1}: unmasked ${curStep.unmaskedSlots.join(', ') || 'none'} · mean H = ${formatSafeFixed(curStep.meanEntropy, 3)} nats`;
    tokenGridHtml = curStep.slotTokenIds
      .map((tid, slot) => {
        const isMask = tid === 50257;
        const isNew = curStep.unmaskedSlots.includes(slot);
        const tokStr = iter?.tokenTextVocab[String(tid)] ?? (isMask ? '[MASK]' : `#${tid}`);
        // Only the newly sampled slot has a recorded rank-1 token.
        const rank = isNew ? curStep.pickedTop3TokenIds[0] : null;
        const prediction = rank == null ? '' :
          `Sampled #${tid} · top-1 before update #${rank} · p ${curStep.pickedTop3Probs[0]}`;
        return `<div class="tt209m-slot-pill ${isMask ? 'is-masked' : isNew ? 'is-new' : 'is-unmasked'}">
          <span class="tt209m-slot-idx">s${slot}</span>
          <span class="tt209m-slot-tok">${escapeHtml(spellToken(tokStr))}</span>
          ${prediction ? `<span class="tt209m-slot-prob">${prediction}</span>` : ''}
        </div>`;
      })
      .join('');
  } else if (item && armE3a) {
    // Item #100 (paired_tag) has single-pass predictions (no T=16 iterative trajectory)
    const top5 = armE3a.top5Predictions.slice(0, 5);
    const maxP = Math.max(0.05, ...top5.map((p) => p.prob));
    const topBars = top5
      .map((pred, idx) => {
        const bw = 72;
        const x = 44 + idx * 96;
        const bh = Math.max(8, (pred.prob / maxP) * 86);
        const y = 122 - bh;
        return `<rect ${metric(idx, `${armMeta[activeArm].shortLabel} · #${pred.tokenId} ${spellToken(pred.text)}`,
          `Probability · ${pred.prob}`, `Log probability · ${pred.logProb}`)} x="${x}" y="${y.toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="4" fill="${idx === 0 ? '#1A8A7A' : '#3861BD'}" />
          <text x="${x + bw / 2}" y="${(y - 5).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="#0F172A">${(pred.prob * 100).toFixed(1)}%</text>
          <text x="${x + bw / 2}" y="138" text-anchor="middle" font-size="9.5" fill="#334155">${escapeHtml(pred.text.trim() || spellToken(pred.text))}</text>`;
      })
      .join('');
    unmaskSvg = `<svg data-testid="tt209m-e3a-unmask-svg" viewBox="0 0 ${curveW} ${curveH}" width="100%" height="155" role="group" aria-label="Single-Pass Item Top-5 Predictions">
      <line x1="34" y1="122" x2="${curveW - 22}" y2="122" stroke="#CBD5E1" stroke-width="1.2" />
      <text x="38" y="18" font-size="10.5" font-weight="600" fill="#475569">Item #${item.itemIndex} (${escapeHtml(item.category)}) · Single-Pass Top-5 Probs (no T=16 trajectory recorded)</text>
      ${topBars}
    </svg>`;
    unmaskSub = `Item #${item.itemIndex} (${escapeHtml(item.category)}) has single-pass predictions — select Fact Reversal (#0) for T=16 step replay`;
    tokenGridHtml = `<div class="tt209m-empty-note">Single-pass Tower B margin: ${formatSafeFixed(armE3a.towerBMarginNats, 3)} nats (${armE3a.towerBCorrect ? 'correct' : 'incorrect'}) vs Causal Tower A: ${formatSafeFixed(armE3a.towerACausalMarginNats, 3)} nats (${armE3a.towerACausalCorrect ? 'correct' : 'incorrect'}).</div>`;
  } else {
    const loadMsg = tracesError ? 'Replay unavailable' : traces ? 'Missing replay' : 'Replay pending';
    unmaskSvg = `<svg data-testid="tt209m-e3a-unmask-svg" viewBox="0 0 ${curveW} ${curveH}" width="100%" height="155" role="group" aria-label="${loadMsg}">
      <rect x="24" y="20" width="${curveW - 48}" height="${curveH - 40}" rx="6" fill="#F8FAFC" stroke="#CBD5E1" />
      <line x1="38" y1="${curveH - 36}" x2="${curveW - 38}" y2="${curveH - 36}" stroke="#E2E8F0" stroke-width="1.2" />
      <text x="${curveW / 2}" y="${curveH / 2}" text-anchor="middle" font-size="11" fill="${tracesError ? '#B45309' : '#64748B'}">${loadMsg}</text>
      <text x="${curveW / 2}" y="${curveH / 2 + 18}" text-anchor="middle" font-size="9.5" fill="#94A3B8">No synthetic fallback plotted</text>
    </svg>`;
    unmaskSub = loadMsg;
    tokenGridHtml = `<div class="tt209m-empty-note">${loadMsg}</div>`;
  }

  // 3. E3b Mini-CRB-Text 16-slot Localization & Repair SVG
  const e3b = traces?.diffusionRepairTrace.e3b.byArm[activeArm];
  const crbW = 560;
  const crbH = 165;
  const corruptIdx = e3b?.corruptSlotIndex;
  const localizedIdx = e3b?.localizedSlot;
  let e3bSvg = '';
  if (e3b) {
    const crbBars: string[] = [];
    e3b.pass1SlotConf.forEach((c, i) => {
      const bw = 24;
      const x = 32 + i * 32;
      const h = Math.max(6, c * 105);
      const y = 130 - h;
      const fill = i === corruptIdx ? '#DC2626' : i === localizedIdx ? '#D97706' : '#3861BD';
      crbBars.push(
        `<rect ${metric(i, `${armMeta[activeArm].shortLabel} · s${i}`, `Confidence · ${c}`,
          `Entropy · ${e3b.pass1SlotEntropy[i]}`)} x="${x}" y="${y.toFixed(1)}" width="${bw}" height="${h.toFixed(1)}" rx="3" fill="${fill}" />`,
        `<text x="${x + bw / 2}" y="146" text-anchor="middle" font-size="9.5" fill="#334155">s${i}</text>`,
      );
    });
    e3bSvg = `<svg data-testid="tt209m-e3b-crb-svg" viewBox="0 0 ${crbW} ${crbH}" width="100%" height="165" role="group" aria-label="E3b Mini-CRB-Text Pass 1 Confidence and Slot Localization">
      <line x1="24" y1="130" x2="${crbW - 14}" y2="130" stroke="#CBD5E1" stroke-width="1.2" />
      ${crbBars.join('')}
    </svg>`;
  } else {
    const e3bMsg = tracesError ? 'Replay unavailable' : traces ? 'Missing replay' : 'Replay pending';
    e3bSvg = `<svg data-testid="tt209m-e3b-crb-svg" viewBox="0 0 ${crbW} ${crbH}" width="100%" height="165" role="group" aria-label="${e3bMsg}">
      <rect x="24" y="20" width="${crbW - 48}" height="${crbH - 40}" rx="6" fill="#F8FAFC" stroke="#CBD5E1" />
      <line x1="38" y1="128" x2="${crbW - 38}" y2="128" stroke="#E2E8F0" stroke-width="1.2" />
      <text x="${crbW / 2}" y="78" text-anchor="middle" font-size="11" fill="${tracesError ? '#B45309' : '#64748B'}">${e3bMsg}</text>
      <text x="${crbW / 2}" y="96" text-anchor="middle" font-size="9.5" fill="#94A3B8">No synthetic fallback plotted</text>
    </svg>`;
  }

  const p3Active = spec.stageDScoreboard.arms[activeArm].phase3;
  const e3aKpiFallback = tracesError
    ? 'Replay unavailable'
    : traces
      ? 'Missing replay'
      : 'Replay pending';
  const html = `
    <div class="tt209m-2d-grid">
      <section class="tt209m-card tt209m-card-wide">
        <div class="tt209m-card-head">
          <div>
            <h3>E3a Suffix-Forced Reversal · Bidirectional Tower B vs Causal Tower A</h3>
            <p class="tt209m-card-sub">Stage D 400-pair suite${item && armE3a ? ` + real trace item #${item.itemIndex} (${escapeHtml(item.category)})` : ''}</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t4">Stage D aggregate</span>
        </div>
        ${replayNotice(tracesError)}${e3aMarginSvg}
        <div class="tt209m-kpi-row">
          <div class="tt209m-kpi"><span>Active Arm Bidir Margin</span><strong>${armE3a ? formatSafeFixed(armE3a.towerBMarginNats, 3) + ' nats' : e3aKpiFallback}</strong></div>
          <div class="tt209m-kpi"><span>Causal Tower A Margin</span><strong>${armE3a ? formatSafeFixed(armE3a.towerACausalMarginNats, 3) + ' nats' : e3aKpiFallback}</strong></div>
          <div class="tt209m-kpi"><span>Stage D Reversal Acc</span><strong>${(p3Active.e3a_reversal.tower_b_acc * 100).toFixed(1)}% (+${p3Active.e3a_reversal.bidir_gain_over_ar_pp.toFixed(1)} pp)</strong></div>
        </div>
      </section>

      <section class="tt209m-card">
        <div class="tt209m-card-head">
          <div>
            <h3>${iter ? 'T=16 Iterative Unmasking (argmin H, temp=0.9)' : armE3a ? `Item #${item.itemIndex} Single-Pass Predictions` : 'E3a replay'}</h3>
            <p class="tt209m-card-sub">${unmaskSub}</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t4">${iter ? 'T4 REPLAY' : armE3a ? 'T4 SINGLE-PASS' : unmaskSub}</span>
        </div>
        ${unmaskSvg}
        <div class="tt209m-slot-grid">${tokenGridHtml}</div>
      </section>

      <section class="tt209m-card">
        <div class="tt209m-card-head">
          <div>
            <h3>E3b Mini-CRB-Text (Plausible Corruption Repair)</h3>
            <p class="tt209m-card-sub">${
              e3b
                ? `Corrupt slot s${corruptIdx}: "${escapeHtml(e3b.corruptedTokenText)}" -> localized s${localizedIdx} -> repaired "${escapeHtml(e3b.repairedTokenText)}" (orig "${escapeHtml(e3b.originalTokenText)}")`
                : tracesError ? 'Replay unavailable' : traces ? 'Missing replay' : 'Replay pending'
            }</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t4">AUROC ${(p3Active.e3b_mini_crb.detection_auroc * 100).toFixed(1)}%</span>
        </div>
        ${e3bSvg}
        <div class="tt209m-kpi-row">
          <div class="tt209m-kpi"><span>Hit@1 Localization</span><strong>${(p3Active.e3b_mini_crb.hit_at_1 * 100).toFixed(1)}%</strong></div>
          <div class="tt209m-kpi"><span>Exact Repair T=1</span><strong>${(p3Active.e3b_mini_crb.exact_repair_t1 * 100).toFixed(1)}%</strong></div>
          <div class="tt209m-kpi"><span>Clean-Corrupt Gap</span><strong>${formatSafeFixed(p3Active.e3b_mini_crb.confidence_gap, 4)}</strong></div>
        </div>
      </section>
    </div>
  `;

  return { html, auditText: html.replace(/<[^>]+>/g, ' ') };
}

// ============================================================================
// VIEW 6: INFERENCE SUPERPOWERS (256-TOK STATIC vs S2D2 CANARY vs EDLM k=8)
// ============================================================================

export function buildSamplersViewHtml(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
  liveMiniSampler?: MiniSamplerRunResult | null,
  tracesError?: string | null,
): { readonly html: string; readonly auditText: string } {
  const activeArm = state.activeArmId;
  const armMeta = spec.architectureSpec.arms[activeArm];
  const decoders = spec.stageDScoreboard.arms[activeArm].phase25.decoders;
  const traceSamplers = traces?.samplerTrace.byArm[activeArm]?.samplers;

  const cardsHtml = (['static_t16', 's2d2_reject_only', 'edlm_k8'] as const)
    .map((sk) => {
      const stageD = decoders[sk];
      const run = traceSamplers?.[sk];
      const status = (label: string, min?: number) => {
        const result = entropyStatus(min);
        if (!result) return `<span>${label} ${label === 'Aggregate' || tracesError ? 'unavailable' : traces ? 'missing' : 'pending'}</span>`;
        return `<span class="tt209m-canary-pill ${result === 'PASS' ? 'is-safe' : 'is-tripped'}">${label} ${result} min H=${min} bits</span>`;
      };
      const isSelected = state.samplerKind === sk;
      return `
        <div class="tt209m-sampler-kpi ${isSelected ? 'is-selected' : ''}" data-testid="tt209m-sampler-card-${sk}">
          <div class="tt209m-sampler-title">
            <strong>${escapeHtml(run?.samplerLabel ?? sk)}</strong>
          </div>
          <div class="tt209m-sampler-scope-row">
            <span class="tt209m-scope-tag">Stage D E4 aggregate</span>
            ${status('Aggregate', stageD?.chunk_256_entropy_min_bits)}
            <span>OLMo GenPPL: <b>${stageD ? formatSafeFixed(stageD.olmo_cross_family_genppl, 2) : '—'}</b></span>
            <span>D-4: <b>${stageD ? formatSafeFixed(stageD.distinct_4gram, 3) : '—'}</b></span>
          </div>
          <div class="tt209m-sampler-scope-row">
            <span class="tt209m-scope-tag is-replay">1-document, 256-token replay</span>
            ${status('Replay', run?.minTokenEntropyH)}
            <span>NFE: <b>${run?.totalNfe ?? '—'}</b></span>
            <span>D-4: <b>${run ? formatSafeFixed(run.distinct4gram, 3) : '—'}</b></span>
            <span>${
              sk === 'edlm_k8'
                ? `ESS: <b>${run?.meanEss == null ? '—' : formatSafeFixed(run.meanEss, 3)}</b>`
                : sk === 's2d2_reject_only'
                  ? `Accept: <b>${run?.acceptRate == null ? '—' : (run.acceptRate * 100).toFixed(1) + '%'}</b>`
                  : '16 steps/blk'
            }</span>
          </div>
        </div>
      `;
    })
    .join('');

  // Block-0 & 16-block Entropy / ESS SVG
  const activeRun = traceSamplers?.[state.samplerKind];
  const blockSums = activeRun?.blockSummaries ?? [];
  const drafts = traceSamplers?.edlm_k8?.block0Drafts ?? [];
  const svgW = 620;
  const svgH = 190;
  const svgShapes: string[] = [];

  if (state.samplerKind === 'edlm_k8' && drafts.length > 0) {
    const maxW = Math.max(0.1, ...drafts.map((d) => d.importanceWeight));
    drafts.forEach((d, idx) => {
      const x = 44 + idx * 68;
      const h = Math.max(6, (d.importanceWeight / maxW) * 108);
      const y = 142 - h;
      const fill = d.selected ? '#1A8A7A' : '#3861BD';
      svgShapes.push(
        `<rect ${metric(idx, `${armMeta.shortLabel} · Draft ${d.draftIndex}`, `Weight · ${d.importanceWeight}`,
          `log P(A) · ${d.logPa}`, `log P(B) · ${d.logPb}`)} x="${x}" y="${y.toFixed(1)}" width="44" height="${h.toFixed(1)}" rx="4" fill="${fill}" opacity="${d.selected ? '1' : '0.72'}" />`,
        `<text x="${x + 22}" y="${(y - 6).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="#0F172A">w=${formatSafeFixed(d.importanceWeight, 3)}</text>`,
        `<text x="${x + 22}" y="158" text-anchor="middle" font-size="10" fill="#334155">Draft ${d.draftIndex}${d.selected ? ' *' : ''}</text>`,
        `<text x="${x + 22}" y="172" text-anchor="middle" font-size="9" fill="#64748B">logPa ${d.logPa.toFixed(1)}</text>`,
      );
    });
  } else if (blockSums.length > 0) {
    for (let i = 0; i < blockSums.length; i++) {
      const bs = blockSums[i]!;
      const ent = bs.meanEntropy;
      const x = 30 + i * 35;
      const h = Math.max(6, Math.min(110, ent * 15));
      const y = 142 - h;
      const isSel = i === state.samplerBlockIdx;
      const fill = isSel ? '#D97706' : bs.rejectedCount > 0 ? '#DC2626' : '#3861BD';
      svgShapes.push(
        `<rect ${metric(i, `${armMeta.shortLabel} · Block ${bs.blockIndex}`, `Mean H · ${ent}`, `Min H · ${bs.minEntropy}`,
          `Accepted · ${bs.acceptedCount}   Rejected · ${bs.rejectedCount}`)} x="${x}" y="${y.toFixed(1)}" width="24" height="${h.toFixed(1)}" rx="3" fill="${fill}" />`,
        `<text x="${x + 12}" y="158" text-anchor="middle" font-size="9.5" fill="#334155">B${i}</text>`,
      );
    }
  } else {
    const smpMsg = tracesError ? 'Replay unavailable' : traces ? 'Missing replay' : 'Replay pending';
    svgShapes.push(
      `<rect x="28" y="24" width="${svgW - 56}" height="114" rx="6" fill="#F8FAFC" stroke="#CBD5E1" />`,
      `<text x="${svgW / 2}" y="76" text-anchor="middle" font-size="11" fill="${tracesError ? '#B45309' : '#64748B'}">${smpMsg}</text>`,
      `<text x="${svgW / 2}" y="94" text-anchor="middle" font-size="9.5" fill="#94A3B8">No synthetic fallback plotted</text>`,
    );
  }

  const block0Svg = `<svg data-testid="tt209m-samplers-block0-svg" viewBox="0 0 ${svgW} ${svgH}" width="100%" height="190" role="group" aria-label="Sampler Block-0 Drafts and Per-Block Telemetry">
    <line x1="24" y1="142" x2="${svgW - 18}" y2="142" stroke="#CBD5E1" stroke-width="1.2" />
    ${svgShapes.join('')}
  </svg>`;

  const selBlockSummary = blockSums[state.samplerBlockIdx];
  const promptPreview = traces?.samplerTrace.promptTokenTexts.slice(-18).join('') ?? '—';
  const genText = activeRun?.generatedText ?? (tracesError ? 'Replay unavailable' : traces ? 'Missing replay' : 'Replay pending');

  const expectedCoreArm = toCoreArmId(activeArm);
  const miniMatchesActiveArm = liveMiniSampler != null && liveMiniSampler.armId === expectedCoreArm &&
    liveMiniSampler.samplerKind === state.samplerKind;
  const miniBlockHtml = miniMatchesActiveArm
    ? `<div class="tt209m-mini-callout" data-testid="tt209m-mini-sampler-callout">
        <span class="tt209m-badge tt209m-badge-t3">T3 LIVE MINI SAMPLER</span>
        <span>${escapeHtml(liveMiniSampler.armId)}${
          activeArm !== expectedCoreArm ? ` (core mini regime for ${escapeHtml(activeArm)})` : ''
        } · ${escapeHtml(liveMiniSampler.samplerKind)}: tokens [${liveMiniSampler.tokens.join(', ')}], NFE=${liveMiniSampler.nfe}${liveMiniSampler.samplerKind === 'edlm_k8' ? ` batch-equivalent (${liveMiniSampler.denoiseCalls ?? 32} denoises + 1 scoring batch; ${liveMiniSampler.towerACalls ?? 8} serial Tower A calls)` : ''}, ESS=${formatSafeFixed(liveMiniSampler.ess, 3)}</span>
      </div>`
    : `<div class="tt209m-mini-callout is-idle" data-testid="tt209m-mini-sampler-callout">
        <span class="tt209m-badge tt209m-badge-t3">T3 MINI READY</span>
        <span>Click "Run T3 Mini Sampler" to execute in-browser ${escapeHtml(state.samplerKind)} for ${escapeHtml(expectedCoreArm)}.</span>
      </div>`;

  const html = `
    <div class="tt209m-2d-grid">
      <section class="tt209m-card tt209m-card-wide">
        <div class="tt209m-card-head">
          <div>
            <h3>256-Token FineWeb-Edu Inference Superpowers · ${escapeHtml(armMeta.displayName)}</h3>
            <p class="tt209m-card-sub">Stage D E4 aggregate min H &lt; 4.0 bits repetition canary flags S2D2 reject_only across 5/6 arms; EDLM k=8 clears &gt;= 4.0 on Core Arms 1–3 (4.31–4.78 bits) but still dips &lt; 4.0 on Case B (1.31), Arm 2 Opt2C (3.19), and Arm 3 B=32 (3.66).</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t4">Stage D E4 aggregate${activeRun ? ' + T4 replay' : ''}</span>
        </div>
        ${replayNotice(tracesError)}<div class="tt209m-sampler-cards">${cardsHtml}</div>
        ${miniBlockHtml}
      </section>

      <section class="tt209m-card">
        <div class="tt209m-card-head">
          <div>
            <h3>${state.samplerKind === 'edlm_k8' ? 'Block-0 EDLM k=8 Residual Importance Weights' : `16-Block Telemetry (Block ${state.samplerBlockIdx} active)`}</h3>
            <p class="tt209m-card-sub">${
              selBlockSummary
                ? `Block ${selBlockSummary.blockIndex}: NFE=${selBlockSummary.nfeCount}, accepted=${selBlockSummary.acceptedCount}, rejected=${selBlockSummary.rejectedCount}, meanH=${formatSafeFixed(selBlockSummary.meanEntropy, 3)}${selBlockSummary.ess == null ? '' : `, ESS=${selBlockSummary.ess}`}`
                : 'Block-level NFE, accept/reject, and entropy summary'
            }</p>
          </div>
        </div>
        ${block0Svg}
      </section>

      <section class="tt209m-card">
        <div class="tt209m-card-head">
          <div>
            <h3>256-Token Continuation Replay (${escapeHtml(state.samplerKind)})</h3>
            <p class="tt209m-card-sub">Prompt tail: "${escapeHtml(promptPreview)}"</p>
          </div>
        </div>
        <pre class="tt209m-gen-text">${escapeHtml(genText)}</pre>
      </section>
    </div>
  `;

  return { html, auditText: html.replace(/<[^>]+>/g, ' ') };
}

// ============================================================================
// VIEW 7: STAGE D SCOREBOARD, 64-PT CURVES, EXPLORATORY WSD & T1 0 B-DIFF AUDIT
// ============================================================================

export function buildScoreboardViewHtml(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
): { readonly html: string; readonly auditText: string } {
  const armIds = visibleArmsForState(state);
  const armMeta = spec.architectureSpec.arms;

  const rowsHtml = armIds
    .map((id) => {
      const p3 = spec.stageDScoreboard.arms[id].phase3;
      const p25 = spec.stageDScoreboard.arms[id].phase25;
      const mbeMap = p25.e3c_mbe_boundary_repair;
      const tiledMbe = mbeMap.mbe_tiled_slot_tau050;
      const zeroRightMbe = mbeMap.mbe_zero_right_slot_tau050;
      const native33Mbe = mbeMap.mbe_native33_slot_tau050;
      const fmtPp = (v: number): string => `${v >= 0 ? '+' : ''}${v.toFixed(1)} pp`;
      let mbeCellHtml = 'none';
      if (native33Mbe) {
        mbeCellHtml = `${fmtPp(native33Mbe.net_repair_pp)} <span class="tt209m-tbl-sub">(33-slot)</span>`;
      } else if (tiledMbe && zeroRightMbe) {
        mbeCellHtml = `${fmtPp(tiledMbe.net_repair_pp)} <span class="tt209m-tbl-sub">(tiled)</span><br/><span class="tt209m-tbl-sub">${fmtPp(zeroRightMbe.net_repair_pp)} (zero_right)</span>`;
      } else if (tiledMbe) {
        const tag = id === 'arm1_rope' ? 'RoPE' : 'tiled';
        mbeCellHtml = `${fmtPp(tiledMbe.net_repair_pp)} <span class="tt209m-tbl-sub">(${tag})</span>`;
      } else {
        const firstKey = Object.keys(mbeMap)[0];
        if (firstKey && mbeMap[firstKey]) {
          mbeCellHtml = fmtPp(mbeMap[firstKey]!.net_repair_pp);
        }
      }
      const edlm = p25.decoders.edlm_k8;
      const s2d2 = p25.decoders.s2d2_reject_only;
      const isActive = id === state.activeArmId;
      return `
        <tr ${metric(armIds.indexOf(id), armMeta[id].shortLabel,
          `Contiguous NLL · ${p3.e1b_contiguous.nll_mean_4bin}`,
          `Spliced NLL · ${p3.e1b_spliced_4x256.nll_mean_4bin}`,
          `Needle margin · ${p3.e2a_single_needle.spliced_4x240.margin_mean_nats} nats`,
          `Reversal · ${p3.e3a_reversal.tower_b_acc}`, `AUROC · ${p3.e3b_mini_crb.detection_auroc}`,
          ...Object.entries(mbeMap).map(([key, m]) => `${key} · ${m.net_repair_pp} pp`),
          `EDLM GenPPL · ${edlm?.olmo_cross_family_genppl ?? 'none'}`,
          `S2D2 min H · ${s2d2?.chunk_256_entropy_min_bits ?? 'none'}`)} class="${isActive ? 'is-active-row' : ''}">
          <td><strong>${escapeHtml(armMeta[id].shortLabel)}</strong><br/><span class="tt209m-tbl-sub">${escapeHtml(armMeta[id].tier)}</span></td>
          <td>${formatSafeFixed(p3.e1b_contiguous.nll_mean_4bin, 3)}</td>
          <td>${formatSafeFixed(p3.e1b_spliced_4x256.nll_mean_4bin, 3)}</td>
          <td>${formatSafeFixed(p3.e2a_single_needle.spliced_4x240.margin_mean_nats, 2)}</td>
          <td>${(p3.e3a_reversal.tower_b_acc * 100).toFixed(1)}% (+${p3.e3a_reversal.bidir_gain_over_ar_pp.toFixed(1)})</td>
          <td>${(p3.e3b_mini_crb.detection_auroc * 100).toFixed(1)}%</td>
          <td>${mbeCellHtml}</td>
          <td>${edlm ? formatSafeFixed(edlm.olmo_cross_family_genppl, 2) : 'none'} / ${s2d2 ? formatSafeFixed(s2d2.chunk_256_entropy_min_bits, 2) : 'none'}</td>
        </tr>
      `;
    })
    .join('');

  // Training curves SVG (64-pt loss, dedicated top legend band + full unclipped Y-axis with ticks)
  const tcW = 560;
  const tcH = 222;
  const plotLeft = 48;
  const plotRight = tcW - 18;
  const plotTop = 44;
  const plotBottom = 194;
  const curveColors: Record<string, string> = {
    arm1_rope: '#3861BD',
    arm2_nope: '#64748B',
    arm3_dilution: '#1A8A7A',
    case_b: '#D97706',
    arm2_nope_option2c: '#7C3AED',
    arm3_b32_mbe: '#0284C7',
  };
  let maxObservedLoss = 8.5;
  for (const id of armIds) {
    const curve = spec.stageDScoreboard.trainingCurves[id];
    if (!curve) continue;
    for (const v of curve.loss) {
      if (v > maxObservedLoss) maxObservedLoss = v;
    }
  }
  const yMin = 3.5;
  const yMax = Math.ceil(maxObservedLoss);
  const yTicks = [4, 6, 8, 10, 12, 14].filter((t) => t <= yMax);
  const gridSvg = yTicks
    .map((tick) => {
      const y = plotBottom - ((tick - yMin) / (yMax - yMin)) * (plotBottom - plotTop);
      return `<line x1="${plotLeft}" y1="${y.toFixed(1)}" x2="${plotRight}" y2="${y.toFixed(1)}" stroke="#E2E8F0" stroke-width="1" />
        <text x="${plotLeft - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="9" fill="#64748B">${tick}</text>`;
    })
    .join('');

  let maxTokM = 500;
  for (const id of armIds) {
    const curve = spec.stageDScoreboard.trainingCurves[id];
    if (!curve) continue;
    for (const tok of curve.denTokensM) {
      if (tok > maxTokM) maxTokM = tok;
    }
  }
  const xMaxM = maxTokM > 500 ? Math.max(660, Math.ceil(maxTokM / 10) * 10) : 500;
  const xForTok = (tokM: number): number =>
    plotLeft + (Math.max(0, Math.min(xMaxM, tokM)) / xMaxM) * (plotRight - plotLeft);
  const xTicksM = xMaxM > 500 ? [0, 250, 500, 650] : [0, 250, 500];
  const xGridSvg = xTicksM
    .map((tokM) => {
      const x = xForTok(tokM);
      const anchor = tokM === 0 ? 'start' : tokM === xMaxM ? 'end' : 'middle';
      const rule = tokM > 0
        ? `<line x1="${x.toFixed(1)}" y1="${plotTop}" x2="${x.toFixed(1)}" y2="${plotBottom}" stroke="${tokM === 500 && xMaxM > 500 ? '#94A3B8' : '#F1F5F9'}" stroke-width="1"${tokM === 500 && xMaxM > 500 ? ' stroke-dasharray="3 3"' : ''} />`
        : '';
      return `${rule}<text x="${x.toFixed(1)}" y="${tcH - 8}" text-anchor="${anchor}" font-size="9" fill="#64748B">${tokM}M</text>`;
    })
    .join('');

  const polylines: string[] = [];
  const legendItems: string[] = [];
  armIds.forEach((id, idx) => {
    const curve = spec.stageDScoreboard.trainingCurves[id];
    if (!curve) return;
    const pts = curve.loss.map((loss, i) => {
      const tokM = curve.denTokensM[i] ?? 0;
      const x = xForTok(tokM);
      const clampedLoss = Math.max(yMin, Math.min(yMax, loss));
      const y = plotBottom - ((clampedLoss - yMin) / (yMax - yMin)) * (plotBottom - plotTop);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const col = curveColors[id] ?? '#3861BD';
    polylines.push(
      `<polyline data-arm-id="${escapeHtml(id)}" fill="none" stroke="${col}" stroke-width="${id === state.activeArmId ? 2.4 : 1.4}" opacity="${id === state.activeArmId ? '1' : '0.72'}" points="${pts.join(' ')}" />`,
    );
    legendItems.push(
      `<text x="${plotLeft + (idx % 3) * 166}" y="${14 + Math.floor(idx / 3) * 14}" font-size="9.5" font-weight="700" fill="${col}">■ ${escapeHtml(armMeta[id].shortLabel)}</text>`,
    );
  });

  // 64 equal denoiser-token bins across [0, xMaxM]. Each bin only reports arms
  // that actually recorded samples inside that token window (never inferring early MBE or post-475M Case B).
  const nTokenBins = 64;
  const binSpanM = xMaxM / nTokenBins;
  const binWidthPx = (plotRight - plotLeft) / nTokenBins;
  const tokenBandsSvg = Array.from({ length: nTokenBins }, (_, b) => {
    const binLo = b * binSpanM;
    const binHi = (b + 1) * binSpanM;
    const lines = [`Denoiser tokens ${binLo.toFixed(0)}–${binHi.toFixed(0)}M · Step / tokens / loss`];
    for (const id of armIds) {
      const curve = spec.stageDScoreboard.trainingCurves[id];
      if (!curve || curve.denTokensM.length === 0) continue;
      const firstTok = curve.denTokensM[0]!;
      const lastTok = curve.denTokensM[curve.denTokensM.length - 1]!;
      if (binHi < firstTok || binLo > lastTok) continue;
      let chosen = -1;
      for (let i = 0; i < curve.denTokensM.length; i++) {
        const tok = curve.denTokensM[i]!;
        if (tok >= binLo && (tok < binHi || (b === nTokenBins - 1 && tok <= binHi))) {
          chosen = i;
          break;
        }
      }
      if (chosen < 0) {
        const center = (binLo + binHi) * 0.5;
        let bestDist = Infinity;
        for (let i = 0; i < curve.denTokensM.length; i++) {
          const d = Math.abs(curve.denTokensM[i]! - center);
          if (d < bestDist) {
            bestDist = d;
            chosen = i;
          }
        }
      }
      if (chosen >= 0) {
        lines.push(`${armMeta[id].shortLabel} · ${curve.steps[chosen]} / ${curve.denTokensM[chosen]}M / ${curve.loss[chosen]}`);
      }
    }
    const bx = plotLeft + b * binWidthPx;
    return `<rect ${metric(b, ...lines)} x="${bx.toFixed(1)}" y="${plotTop}" width="${binWidthPx.toFixed(2)}" height="${plotBottom - plotTop}" fill="transparent" />`;
  }).join('');
  const curvesSvg = `<svg data-testid="tt209m-training-curves-svg" viewBox="0 0 ${tcW} ${tcH}" width="100%" height="222" role="group" aria-label="Stage 1 64-Point Training Loss Curves by Denoiser Tokens">
    ${legendItems.join('')}
    ${gridSvg}
    ${xGridSvg}
    <line x1="${plotLeft}" y1="${plotTop}" x2="${plotLeft}" y2="${plotBottom}" stroke="#CBD5E1" stroke-width="1.2" />
    <line x1="${plotLeft}" y1="${plotBottom}" x2="${plotRight}" y2="${plotBottom}" stroke="#CBD5E1" stroke-width="1.2" />
    ${polylines.join('')}
    ${tokenBandsSvg}
    <text x="${plotRight}" y="${plotTop - 4}" text-anchor="end" font-size="8.5" fill="#64748B">Denoiser tokens (M)</text>
  </svg>`;

  // EXPLORATORY WSD 1B-3B SVG & rows
  const wsdList = spec.stageDScoreboard.scalingScoutSummary;
  const wsdW = 540;
  const wsdH = 165;
  const wsdPtsNll = wsdList.map((m, idx) => {
    const x = 44 + (idx / Math.max(1, wsdList.length - 1)) * (wsdW - 88);
    const y = wsdH - 32 - ((m.e1bSplicedNll - 3.4) / (4.2 - 3.4)) * (wsdH - 56);
    return `${x.toFixed(1)},${Math.max(18, Math.min(wsdH - 32, y)).toFixed(1)}`;
  });
  const wsdSvg = `<svg data-testid="tt209m-wsd-scaling-svg" viewBox="0 0 ${wsdW} ${wsdH}" width="100%" height="165" role="group" aria-label="EXPLORATORY Arm 1 WSD 1B-3B Scaling Scout">
    <text x="44" y="13" fill="#3861bd" font-size="10">Spliced NLL (nats)</text>
    <text x="${wsdW - 44}" y="13" text-anchor="end" font-size="10" fill="#475569">Training tokens (steps)</text>
    <line x1="36" x2="36" y1="24" y2="${wsdH - 32}" stroke="#94A3B8" />
    ${[3.4, 3.8, 4.2].map(tick => {
      const y = wsdH - 32 - ((tick - 3.4) / 0.8) * (wsdH - 56);
      return `<text x="30" y="${y + 3}" text-anchor="end" font-size="9" fill="#475569">${tick}</text>
        <line x1="32" x2="${wsdW - 24}" y1="${y}" y2="${y}" stroke="#e2e8f0" />`;
    }).join('')}
    <line x1="36" y1="${wsdH - 32}" x2="${wsdW - 24}" y2="${wsdH - 32}" stroke="#CBD5E1" stroke-width="1.2" />
    <polyline fill="none" stroke="#3861BD" stroke-width="2.4" points="${wsdPtsNll.join(' ')}" />
    ${wsdList
      .map((m, idx) => {
        const x = 44 + (idx / Math.max(1, wsdList.length - 1)) * (wsdW - 88);
        const y = wsdH - 32 - ((m.e1bSplicedNll - 3.4) / (4.2 - 3.4)) * (wsdH - 56);
        const cy = Math.max(18, Math.min(wsdH - 32, y));
        return `<circle ${metric(idx, `${m.milestone} · Step ${m.steps}`, `Spliced NLL · ${m.e1bSplicedNll}`,
          `Contiguous NLL · ${m.e1bContigNll}`, `Reversal · ${m.e3aReversalAcc}`)} cx="${x.toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="#1A8A7A" />
          <text x="${x.toFixed(1)}" y="${(cy - 8).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0F172A">${m.e1bSplicedNll.toFixed(3)}</text>
          <text x="${x.toFixed(1)}" y="${wsdH - 12}" text-anchor="middle" font-size="10" fill="#334155">${escapeHtml(m.milestone)} (${m.steps})</text>`;
      })
      .join('')}
  </svg>`;

  const wsdRows = wsdList
    .map(
      (m) => `<tr>
        <td><span class="tt209m-badge tt209m-badge-exp">${escapeHtml(m.epistemicTag)}</span> ${escapeHtml(m.milestone)}</td>
        <td>${m.steps.toLocaleString('en-US')}</td>
        <td>${formatSafeFixed(m.e1bContigNll, 3)} / ${formatSafeFixed(m.e1bSplicedNll, 3)}</td>
        <td>${(m.e3aReversalAcc * 100).toFixed(1)}%</td>
        <td>${(m.e3aIterStaticAcc * 100).toFixed(1)}%</td>
        <td>${formatSafeFixed(m.edlmK8OlmoGenPpl, 2)}</td>
      </tr>`,
    )
    .join('');

  // T1 0 B-diff Safetensors Audit Table
  const allCkpts = [...spec.checkpoints.towerABackbones, ...spec.checkpoints.towerBArms];
  const ckptRows = allCkpts
    .map(
      (c) => `<tr>
        <td><strong>${escapeHtml(c.id)}</strong><br/><span class="tt209m-tbl-sub">${escapeHtml(c.role)}</span></td>
        <td>${c.tensorCount} / ${c.exactParams.toLocaleString('en-US')}</td>
        <td>${c.headerTotalBytes.toLocaleString('en-US')} + ${c.payloadBytes.toLocaleString('en-US')}</td>
        <td><b>${c.diffBytes} B</b></td>
        <td class="tt209m-mono">${escapeHtml(c.safetensorsSha256Prefix)}${
          c.upstreamSourcePtSha256 ? `<br/><span class="tt209m-tbl-sub">pt: ${escapeHtml(c.upstreamSourcePtSha256.slice(0, 12))}</span>` : ''
        }</td>
      </tr>`,
    )
    .join('');

  const proof = spec.zeroWeightRedistributionProof;
  const refRollbackErr =
    spec.stageDScoreboard.arms.arm3_dilution.phase3.cache_firewall?.mbe_rollback_max_committed_err ??
    spec.stageDScoreboard.arms[state.activeArmId].phase3.cache_firewall
      ?.mbe_rollback_max_committed_err ??
    0;

  const html = `
    <div class="tt209m-2d-grid">
      <section class="tt209m-card tt209m-card-wide">
        <div class="tt209m-card-head">
          <div>
            <h3>Stage D 4+2 Arm Comparative Scoreboard (nominal 500M; Case B 475,004,928 tokens; B32 +~150M)</h3>
            <p class="tt209m-card-sub">2×2 Factorization (Option 2C vs Dilution) + Case B Bridge + 33-Slot MBE Rescue</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t4">T4 STAGE D VERIFIED</span>
        </div>
        <div class="tt209m-table-wrap">
          <table class="tt209m-table">
            <thead>
              <tr>
                <th>Arm</th>
                <th>E1b Contig</th>
                <th>E1b Spliced</th>
                <th>E2a Margin</th>
                <th>E3a Bidir (+Gain)</th>
                <th>E3b AUROC</th>
                <th>MBE tau=0.50</th>
                <th>EDLM PPL / S2D2 minH</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </section>

      <section class="tt209m-card">
        <div class="tt209m-card-head">
          <div>
            <h3>Stage 1 Training Loss Trajectories (64-pt Downsampled)</h3>
            <p class="tt209m-card-sub">Recorded denoiser token counts (Case B ends 475M; B=32 MBE continues 500M–650M)</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t4">T4 CURVES</span>
        </div>
        ${curvesSvg}
      </section>

      <section class="tt209m-card">
        <div class="tt209m-card-head">
          <div>
            <h3>Arm 1 WSD 1B–3B Scaling Scout (Tag-Isolated)</h3>
            <p class="tt209m-card-sub">${escapeHtml(spec.stageDScoreboard.scalingScoutNote)}</p>
          </div>
          <span class="tt209m-badge tt209m-badge-exp">EXPLORATORY</span>
        </div>
        ${wsdSvg}
        <div class="tt209m-table-wrap">
          <table class="tt209m-table tt209m-table-compact">
            <thead>
              <tr><th>Milestone</th><th>Steps</th><th>E1b C/S</th><th>E3a Rev</th><th>E3a Iter</th><th>EDLM PPL</th></tr>
            </thead>
            <tbody>${wsdRows}</tbody>
          </table>
        </div>
      </section>

      <section class="tt209m-card tt209m-card-wide">
        <div class="tt209m-card-head">
          <div>
            <h3>T1 0-Byte-Diff Safetensors Audit &amp; Zero-Weight-Redistribution Proof</h3>
            <p class="tt209m-card-sub">${escapeHtml(proof.statement)}</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t1">T1 0 B DIFF · ${proof.exportedParamRatioPct.toFixed(6)}%</span>
        </div>
        <div class="tt209m-kpi-row">
          <div class="tt209m-kpi"><span>Raw Checkpoint Weights</span><strong>${String(proof.rawCheckpointWeightsIncluded)}</strong></div>
          <div class="tt209m-kpi"><span>Learned-parameter telemetry only</span><strong>${proof.exportedScalarTelemetryCount.toLocaleString('en-US')} / ${proof.totalUniqueCheckpointParams.toLocaleString('en-US')}</strong></div>
          <div class="tt209m-kpi"><span>Max Numeric Array</span><strong>${proof.maxNumericArrayLength} &lt;= 4096</strong></div>
          <div class="tt209m-kpi"><span>MBE Exact Rollback Ref</span><strong>${formatRollbackDrift(refRollbackErr)}</strong></div>
        </div>
        <div class="tt209m-table-wrap">
          <table class="tt209m-table tt209m-table-compact">
            <thead>
              <tr><th>Checkpoint</th><th>Tensors / Params</th><th>Header(8+JSON) + Payload</th><th>Diff</th><th>SHA-256 (12-char)</th></tr>
            </thead>
            <tbody>${ckptRows}</tbody>
          </table>
        </div>
      </section>
    </div>
  `;

  return { html, auditText: html.replace(/<[^>]+>/g, ' ') };
}

export function renderTt209mNative2DView(
  host: HTMLElement,
  viewId: 'repair' | 'samplers' | 'scoreboard',
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
  liveMiniSampler?: MiniSamplerRunResult | null,
  tracesError?: string | null,
): () => void {
  const testId =
    viewId === 'repair'
      ? 'tt209m-view-repair'
      : viewId === 'samplers'
        ? 'tt209m-view-samplers'
        : 'tt209m-view-scoreboard';
  const built =
    viewId === 'repair'
      ? buildRepairViewHtml(spec, state, traces, tracesError)
      : viewId === 'samplers'
        ? buildSamplersViewHtml(spec, state, traces, liveMiniSampler, tracesError)
        : buildScoreboardViewHtml(spec, state);

  host.innerHTML = `<div class="tt209m-2d-container" data-testid="${testId}">${built.html}</div>`;
  return attachMetrics(host, host.querySelector<HTMLElement>('.tt209m-2d-container')!);
}

export function collectCharts2DTextAudit(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
): string[] {
  return [
    buildRepairViewHtml(spec, state, traces).auditText,
    buildSamplersViewHtml(spec, state, traces).auditText,
    buildScoreboardViewHtml(spec, state).auditText,
  ];
}
