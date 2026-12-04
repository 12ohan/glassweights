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
import type { Tt209mSessionState } from '../session';
import {
  ALL_ARM_IDS,
  CORE_ARM_IDS,
  formatRollbackDrift,
  formatSafeFixed,
  sanitizeUiText,
  type Tt209mArmId,
  type Tt209mSpecBundle,
  type Tt209mTracesBundle,
} from '../types';

function escapeHtml(text: string): string {
  return sanitizeUiText(text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function visibleArmsForState(state: Tt209mSessionState): readonly Tt209mArmId[] {
  return state.showBonusArms ? ALL_ARM_IDS : CORE_ARM_IDS;
}

// ============================================================================
// VIEW 5: BIDIRECTIONAL REPAIR (E3a REVERSAL + T=16 UNMASKING + E3b MINI-CRB)
// ============================================================================

export function buildRepairViewHtml(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
): { readonly html: string; readonly auditText: string } {
  const armIds = visibleArmsForState(state);
  const armMeta = spec.architectureSpec.arms;
  const activeArm = state.activeArmId;

  // 1. E3a 6-Arm Bidirectional Gain SVG (bar chart)
  const barW = 68;
  const gap = 22;
  const svgW = Math.max(540, 60 + armIds.length * (barW + gap));
  const svgH = 210;
  const baseLineY = 140;
  const barsSvg: string[] = [];

  armIds.forEach((id, idx) => {
    const p3 = spec.stageDScoreboard.arms[id].phase3;
    const gain = p3.e3a_reversal.bidir_gain_over_ar_pp;
    const x = 44 + idx * (barW + gap);
    const barH = Math.min(108, Math.max(8, Math.abs(gain) * 3.4));
    const y = baseLineY - barH;
    const fill = id === activeArm ? '#1A8A7A' : id === 'arm1_rope' ? '#3861BD' : '#64748B';
    barsSvg.push(
      `<rect x="${x}" y="${y.toFixed(1)}" width="${barW}" height="${barH.toFixed(1)}" rx="4" fill="${fill}" opacity="${id === activeArm ? '1' : '0.78'}" />`,
      `<text x="${x + barW / 2}" y="${(y - 6).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">+${gain.toFixed(1)} pp</text>`,
      `<text x="${x + barW / 2}" y="${baseLineY + 16}" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">${escapeHtml(armMeta[id].shortLabel)}</text>`,
      `<text x="${x + barW / 2}" y="${baseLineY + 30}" text-anchor="middle" font-size="9.5" fill="#475569">B ${(p3.e3a_reversal.tower_b_acc * 100).toFixed(1)}% vs A ${(p3.e3a_reversal.tower_a_causal_acc * 100).toFixed(1)}%</text>`,
    );
  });

  const e3aMarginSvg = `<svg data-testid="tt209m-e3a-margins-svg" viewBox="0 0 ${svgW} ${svgH}" width="100%" height="210" role="img" aria-label="E3a Bidirectional Reversal Gain over Causal Tower A">
    <line x1="28" y1="${baseLineY}" x2="${svgW - 18}" y2="${baseLineY}" stroke="#CBD5E1" stroke-width="1.5" />
    ${barsSvg.join('')}
  </svg>`;

  // 2. Iterative T=16 Unmasking Step & Entropy Curve
  const e3aItems = traces?.diffusionRepairTrace.e3a.items ?? [];
  const item = e3aItems[state.e3aItemIdx] ?? e3aItems[0];
  const armE3a = item?.byArm[activeArm];
  const iter = item?.byArm[activeArm]?.iterativeUnmasking ?? e3aItems[0]?.byArm[activeArm]?.iterativeUnmasking;
  const steps = iter?.steps ?? [];
  const stepIdx = Math.min(state.e3aStep, Math.max(0, steps.length - 1));
  const curStep = steps[stepIdx];

  const curveW = 560;
  const curveH = 155;
  const ptsMean: string[] = [];
  const ptsMin: string[] = [];
  if (steps.length > 0) {
    const maxH = Math.max(7.5, ...steps.map((s) => s.meanEntropy));
    steps.forEach((s, idx) => {
      const px = 38 + (idx / Math.max(1, steps.length - 1)) * (curveW - 60);
      const pyMean = curveH - 28 - (s.meanEntropy / maxH) * (curveH - 48);
      const pyMin = curveH - 28 - (s.minEntropy / maxH) * (curveH - 48);
      ptsMean.push(`${px.toFixed(1)},${pyMean.toFixed(1)}`);
      ptsMin.push(`${px.toFixed(1)},${pyMin.toFixed(1)}`);
    });
  } else {
    ptsMean.push('38,40', '520,115');
    ptsMin.push('38,70', '520,125');
  }
  const activeStepX =
    steps.length > 1 ? 38 + (stepIdx / (steps.length - 1)) * (curveW - 60) : 38;

  const unmaskSvg = `<svg data-testid="tt209m-e3a-unmask-svg" viewBox="0 0 ${curveW} ${curveH}" width="100%" height="155" role="img" aria-label="T=16 Iterative Unmasking Entropy Trajectory">
    <line x1="38" y1="${curveH - 28}" x2="${curveW - 22}" y2="${curveH - 28}" stroke="#CBD5E1" stroke-width="1.2" />
    <line x1="${activeStepX.toFixed(1)}" y1="12" x2="${activeStepX.toFixed(1)}" y2="${curveH - 28}" stroke="#D97706" stroke-width="1.5" stroke-dasharray="4 3" />
    <polyline fill="none" stroke="#3861BD" stroke-width="2.2" points="${ptsMean.join(' ')}" />
    <polyline fill="none" stroke="#1A8A7A" stroke-width="2.0" points="${ptsMin.join(' ')}" />
    <text x="42" y="18" font-size="10.5" font-weight="600" fill="#3861BD">Mean H(p_B)</text>
    <text x="132" y="18" font-size="10.5" font-weight="600" fill="#1A8A7A">Min H(p_B) (argmin pick)</text>
    <text x="${curveW - 24}" y="${curveH - 10}" text-anchor="end" font-size="10" fill="#475569">Step ${stepIdx + 1} / ${Math.max(1, steps.length)}</text>
  </svg>`;

  const tokenGridHtml = curStep
    ? curStep.slotTokenIds
        .map((tid, slot) => {
          const isMask = tid === 50257;
          const isNew = curStep.unmaskedSlots.includes(slot);
          const tokStr = iter?.tokenTextVocab[String(tid)] ?? (isMask ? '[MASK]' : `#${tid}`);
          const prob = curStep.slotTop1Prob[slot] ?? 0;
          return `<div class="tt209m-slot-pill ${isMask ? 'is-masked' : isNew ? 'is-new' : 'is-unmasked'}">
            <span class="tt209m-slot-idx">s${slot}</span>
            <span class="tt209m-slot-tok">${escapeHtml(tokStr)}</span>
            <span class="tt209m-slot-prob">${(prob * 100).toFixed(1)}%</span>
          </div>`;
        })
        .join('')
    : '<div class="tt209m-empty-note">Loading E3a T=16 trace trajectory...</div>';

  // 3. E3b Mini-CRB 16-slot Localization & Repair SVG
  const e3b = traces?.diffusionRepairTrace.e3b.byArm[activeArm];
  const crbW = 560;
  const crbH = 165;
  const crbBars: string[] = [];
  const confs = e3b?.pass1SlotConf ?? Array.from({ length: 16 }, (_, i) => (i === 4 ? 0.14 : 0.92));
  const corruptIdx = e3b?.corruptSlotIndex ?? 4;
  const localizedIdx = e3b?.localizedSlot ?? 4;
  confs.forEach((c, i) => {
    const bw = 24;
    const x = 32 + i * 32;
    const h = Math.max(6, c * 105);
    const y = 130 - h;
    const fill = i === corruptIdx ? '#DC2626' : i === localizedIdx ? '#D97706' : '#3861BD';
    crbBars.push(
      `<rect x="${x}" y="${y.toFixed(1)}" width="${bw}" height="${h.toFixed(1)}" rx="3" fill="${fill}" />`,
      `<text x="${x + bw / 2}" y="146" text-anchor="middle" font-size="9.5" fill="#334155">s${i}</text>`,
    );
  });

  const e3bSvg = `<svg data-testid="tt209m-e3b-crb-svg" viewBox="0 0 ${crbW} ${crbH}" width="100%" height="165" role="img" aria-label="E3b Mini-CRB Pass 1 Confidence & Slot Localization">
    <line x1="24" y1="130" x2="${crbW - 14}" y2="130" stroke="#CBD5E1" stroke-width="1.2" />
    ${crbBars.join('')}
  </svg>`;

  const p3Active = spec.stageDScoreboard.arms[activeArm].phase3;
  const html = `
    <div class="tt209m-2d-grid">
      <section class="tt209m-card tt209m-card-wide">
        <div class="tt209m-card-head">
          <div>
            <h3>E3a Suffix-Forced Reversal · Bidirectional Tower B vs Causal Tower A</h3>
            <p class="tt209m-card-sub">Stage D 400-pair suite + real trace item ${item?.itemIndex ?? 0} (${escapeHtml(item?.category ?? 'fact_reversal')})</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t4">T4 MEASURED-EMPIRICAL</span>
        </div>
        ${e3aMarginSvg}
        <div class="tt209m-kpi-row">
          <div class="tt209m-kpi"><span>Active Arm Bidir Margin</span><strong>${formatSafeFixed(armE3a?.towerBMarginNats ?? p3Active.e3a_reversal.tower_b_margin_nats, 3)} nats</strong></div>
          <div class="tt209m-kpi"><span>Causal Tower A Margin</span><strong>${formatSafeFixed(armE3a?.towerACausalMarginNats ?? 0, 3)} nats</strong></div>
          <div class="tt209m-kpi"><span>Stage D Reversal Acc</span><strong>${(p3Active.e3a_reversal.tower_b_acc * 100).toFixed(1)}% (+${p3Active.e3a_reversal.bidir_gain_over_ar_pp.toFixed(1)} pp)</strong></div>
        </div>
      </section>

      <section class="tt209m-card">
        <div class="tt209m-card-head">
          <div>
            <h3>T=16 Iterative Unmasking (argmin H, temp=0.9)</h3>
            <p class="tt209m-card-sub">Step ${stepIdx + 1}: unmasked ${curStep?.unmaskedSlots.join(', ') ?? 'none'} · mean H = ${formatSafeFixed(curStep?.meanEntropy ?? 0, 3)} nats</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t4">T4 REPLAY</span>
        </div>
        ${unmaskSvg}
        <div class="tt209m-slot-grid">${tokenGridHtml}</div>
      </section>

      <section class="tt209m-card">
        <div class="tt209m-card-head">
          <div>
            <h3>E3b Mini-CRB 2-Pass Detection & Repair</h3>
            <p class="tt209m-card-sub">Corrupt slot s${corruptIdx}: "${escapeHtml(e3b?.corruptedTokenText ?? 'corrupt')}" -> localized s${localizedIdx} -> repaired "${escapeHtml(e3b?.repairedTokenText ?? 'clean')}" (orig "${escapeHtml(e3b?.originalTokenText ?? 'clean')}")</p>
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
): { readonly html: string; readonly auditText: string } {
  const activeArm = state.activeArmId;
  const armMeta = spec.architectureSpec.arms[activeArm];
  const decoders = spec.stageDScoreboard.arms[activeArm].phase25.decoders;
  const traceSamplers = traces?.samplerTrace.byArm[activeArm]?.samplers;

  const cardsHtml = (['static_t16', 's2d2_reject_only', 'edlm_k8'] as const)
    .map((sk) => {
      const stageD = decoders[sk];
      const run = traceSamplers?.[sk];
      const corpusMinH = stageD?.chunk_256_entropy_min_bits ?? run?.minTokenEntropyH ?? 0;
      const replayMinH = run?.minTokenEntropyH ?? corpusMinH;
      const canaryTripped = corpusMinH < 4.0 || replayMinH < 4.0;
      const minH = Math.min(corpusMinH, replayMinH);
      const isSelected = state.samplerKind === sk;
      return `
        <div class="tt209m-sampler-kpi ${isSelected ? 'is-selected' : ''}" data-testid="tt209m-sampler-card-${sk}">
          <div class="tt209m-sampler-title">
            <strong>${escapeHtml(run?.samplerLabel ?? sk)}</strong>
            <span class="tt209m-canary-pill ${canaryTripped ? 'is-tripped' : 'is-safe'}">
              ${canaryTripped ? `CANARY min H=${formatSafeFixed(minH, 3)} &lt; 4.0` : `PASS min H=${formatSafeFixed(minH, 3)} bits`}
            </span>
          </div>
          <div class="tt209m-sampler-stats">
            <span>OLMo GenPPL: <b>${formatSafeFixed(stageD?.olmo_cross_family_genppl ?? 0, 2)}</b></span>
            <span>Distinct-4: <b>${formatSafeFixed(run?.distinct4gram ?? stageD?.distinct_4gram ?? 0, 3)}</b></span>
            <span>NFE: <b>${run?.totalNfe ?? 256}</b></span>
            <span>${
              sk === 'edlm_k8'
                ? `Mean ESS: <b>${formatSafeFixed(run?.meanEss ?? stageD?.edlm_mean_ess ?? 1.0, 3)}</b>`
                : sk === 's2d2_reject_only'
                  ? `Accept: <b>${((run?.acceptRate ?? stageD?.s2d2_accept_rate ?? 0) * 100).toFixed(1)}%</b>`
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
  const drafts = traceSamplers?.edlm_k8.block0Drafts ?? [];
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
        `<rect x="${x}" y="${y.toFixed(1)}" width="44" height="${h.toFixed(1)}" rx="4" fill="${fill}" opacity="${d.selected ? '1' : '0.72'}" />`,
        `<text x="${x + 22}" y="${(y - 6).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="#0F172A">w=${formatSafeFixed(d.importanceWeight, 3)}</text>`,
        `<text x="${x + 22}" y="158" text-anchor="middle" font-size="10" fill="#334155">Draft ${d.draftIndex}${d.selected ? ' *' : ''}</text>`,
        `<text x="${x + 22}" y="172" text-anchor="middle" font-size="9" fill="#64748B">logPa ${d.logPa.toFixed(1)}</text>`,
      );
    });
  } else {
    const nBars = Math.max(1, blockSums.length || 16);
    for (let i = 0; i < nBars; i++) {
      const bs = blockSums[i];
      const ent = bs?.meanEntropy ?? 4.5;
      const x = 30 + i * 35;
      const h = Math.max(6, Math.min(110, ent * 15));
      const y = 142 - h;
      const isSel = i === state.samplerBlockIdx;
      const fill = isSel ? '#D97706' : bs && bs.rejectedCount > 0 ? '#DC2626' : '#3861BD';
      svgShapes.push(
        `<rect x="${x}" y="${y.toFixed(1)}" width="24" height="${h.toFixed(1)}" rx="3" fill="${fill}" />`,
        `<text x="${x + 12}" y="158" text-anchor="middle" font-size="9.5" fill="#334155">B${i}</text>`,
      );
    }
  }

  const block0Svg = `<svg data-testid="tt209m-samplers-block0-svg" viewBox="0 0 ${svgW} ${svgH}" width="100%" height="190" role="img" aria-label="Sampler Block-0 Drafts & Per-Block Telemetry">
    <line x1="24" y1="142" x2="${svgW - 18}" y2="142" stroke="#CBD5E1" stroke-width="1.2" />
    ${svgShapes.join('')}
  </svg>`;

  const selBlockSummary = blockSums[state.samplerBlockIdx];
  const promptPreview = traces ? traces.samplerTrace.promptTokenTexts.slice(-18).join('') : 'Prompt loading...';
  const genText = activeRun ? activeRun.generatedText : 'Loading 256-token continuation replay...';

  const miniBlockHtml = liveMiniSampler
    ? `<div class="tt209m-mini-callout">
        <span class="tt209m-badge tt209m-badge-t3">T3 LIVE MINI SAMPLER</span>
        <span>${escapeHtml(liveMiniSampler.armId)} · ${escapeHtml(liveMiniSampler.samplerKind)}: tokens [${liveMiniSampler.tokens.join(', ')}], NFE=${liveMiniSampler.nfe}, ESS=${formatSafeFixed(liveMiniSampler.ess, 3)}</span>
      </div>`
    : '';

  const html = `
    <div class="tt209m-2d-grid">
      <section class="tt209m-card tt209m-card-wide">
        <div class="tt209m-card-head">
          <div>
            <h3>256-Token FineWeb-Edu Inference Superpowers · ${escapeHtml(armMeta.displayName)}</h3>
            <p class="tt209m-card-sub">Rolling min H &lt; 4.0 bits repetition canary separates degenerate S2D2 greedy collapse from unbiased EDLM k=8</p>
          </div>
          <span class="tt209m-badge tt209m-badge-t4">T4 REPLAY + STAGE D</span>
        </div>
        <div class="tt209m-sampler-cards">${cardsHtml}</div>
        ${miniBlockHtml}
      </section>

      <section class="tt209m-card">
        <div class="tt209m-card-head">
          <div>
            <h3>${state.samplerKind === 'edlm_k8' ? 'Block-0 EDLM k=8 Residual Importance Weights' : `16-Block Telemetry (Block ${state.samplerBlockIdx} active)`}</h3>
            <p class="tt209m-card-sub">${
              selBlockSummary
                ? `Block ${selBlockSummary.blockIndex}: NFE=${selBlockSummary.nfeCount}, accepted=${selBlockSummary.acceptedCount}, rejected=${selBlockSummary.rejectedCount}, meanH=${formatSafeFixed(selBlockSummary.meanEntropy, 3)}`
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
      const mbeKey = Object.keys(p25.e3c_mbe_boundary_repair).find((k) => k.includes('tau050')) ??
        Object.keys(p25.e3c_mbe_boundary_repair)[0]!;
      const mbe = p25.e3c_mbe_boundary_repair[mbeKey];
      const edlm = p25.decoders.edlm_k8;
      const s2d2 = p25.decoders.s2d2_reject_only;
      const isActive = id === state.activeArmId;
      return `
        <tr class="${isActive ? 'is-active-row' : ''}">
          <td><strong>${escapeHtml(armMeta[id].shortLabel)}</strong><br/><span class="tt209m-tbl-sub">${escapeHtml(armMeta[id].tier)}</span></td>
          <td>${formatSafeFixed(p3.e1b_contiguous.nll_mean_4bin, 3)}</td>
          <td>${formatSafeFixed(p3.e1b_spliced_4x256.nll_mean_4bin, 3)}</td>
          <td>${formatSafeFixed(p3.e2a_single_needle.spliced_4x240.margin_mean_nats, 2)}</td>
          <td>${(p3.e3a_reversal.tower_b_acc * 100).toFixed(1)}% (+${p3.e3a_reversal.bidir_gain_over_ar_pp.toFixed(1)})</td>
          <td>${(p3.e3b_mini_crb.detection_auroc * 100).toFixed(1)}%</td>
          <td>${mbe ? `${mbe.net_repair_pp >= 0 ? '+' : ''}${mbe.net_repair_pp.toFixed(1)} pp` : 'none'}</td>
          <td>${edlm ? formatSafeFixed(edlm.olmo_cross_family_genppl, 2) : 'none'} / ${s2d2 ? formatSafeFixed(s2d2.chunk_256_entropy_min_bits, 2) : 'none'}</td>
        </tr>
      `;
    })
    .join('');

  // Training curves SVG (64-pt loss)
  const tcW = 560;
  const tcH = 185;
  const curveColors: Record<string, string> = {
    arm1_rope: '#3861BD',
    arm2_nope: '#64748B',
    arm3_dilution: '#1A8A7A',
    case_b: '#D97706',
    arm2_nope_option2c: '#7C3AED',
    arm3_b32_mbe: '#0284C7',
  };
  const polylines: string[] = [];
  const legendItems: string[] = [];
  armIds.forEach((id, idx) => {
    const curve = spec.stageDScoreboard.trainingCurves[id];
    if (!curve) return;
    const pts = curve.loss.map((loss, i) => {
      const x = 40 + (i / Math.max(1, curve.loss.length - 1)) * (tcW - 60);
      const clampedLoss = Math.max(3.8, Math.min(8.5, loss));
      const y = tcH - 28 - ((clampedLoss - 3.8) / (8.5 - 3.8)) * (tcH - 48);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const col = curveColors[id] ?? '#3861BD';
    polylines.push(
      `<polyline fill="none" stroke="${col}" stroke-width="${id === state.activeArmId ? 2.6 : 1.5}" opacity="${id === state.activeArmId ? '1' : '0.68'}" points="${pts.join(' ')}" />`,
    );
    legendItems.push(
      `<text x="${44 + (idx % 3) * 165}" y="${15 + Math.floor(idx / 3) * 14}" font-size="9.5" font-weight="700" fill="${col}">■ ${escapeHtml(armMeta[id].shortLabel)}</text>`,
    );
  });

  const curvesSvg = `<svg data-testid="tt209m-training-curves-svg" viewBox="0 0 ${tcW} ${tcH}" width="100%" height="185" role="img" aria-label="Stage 1 64-Point Training Loss Curves">
    <line x1="40" y1="${tcH - 28}" x2="${tcW - 20}" y2="${tcH - 28}" stroke="#CBD5E1" stroke-width="1.2" />
    ${polylines.join('')}
    ${legendItems.join('')}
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
  const wsdSvg = `<svg data-testid="tt209m-wsd-scaling-svg" viewBox="0 0 ${wsdW} ${wsdH}" width="100%" height="165" role="img" aria-label="EXPLORATORY Arm 1 WSD 1B-3B Scaling Scout">
    <line x1="36" y1="${wsdH - 32}" x2="${wsdW - 24}" y2="${wsdH - 32}" stroke="#CBD5E1" stroke-width="1.2" />
    <polyline fill="none" stroke="#3861BD" stroke-width="2.4" points="${wsdPtsNll.join(' ')}" />
    ${wsdList
      .map((m, idx) => {
        const x = 44 + (idx / Math.max(1, wsdList.length - 1)) * (wsdW - 88);
        const y = wsdH - 32 - ((m.e1bSplicedNll - 3.4) / (4.2 - 3.4)) * (wsdH - 56);
        const cy = Math.max(18, Math.min(wsdH - 32, y));
        return `<circle cx="${x.toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="#1A8A7A" />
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

  const html = `
    <div class="tt209m-2d-grid">
      <section class="tt209m-card tt209m-card-wide">
        <div class="tt209m-card-head">
          <div>
            <h3>Stage D 4+2 Arm Comparative Scoreboard (500M Tokens)</h3>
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
            <p class="tt209m-card-sub">Cached HF training JSONL trajectories across all visible arms</p>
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
          <div class="tt209m-kpi"><span>Exported Diagnostic Scalars</span><strong>${proof.exportedScalarTelemetryCount.toLocaleString('en-US')} / ${proof.totalUniqueCheckpointParams.toLocaleString('en-US')}</strong></div>
          <div class="tt209m-kpi"><span>Max Numeric Array</span><strong>${proof.maxNumericArrayLength} &lt;= 4096</strong></div>
          <div class="tt209m-kpi"><span>MBE Exact Rollback Ref</span><strong>${formatRollbackDrift(3.814697265625e-6)}</strong></div>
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
): void {
  const testId =
    viewId === 'repair'
      ? 'tt209m-view-repair'
      : viewId === 'samplers'
        ? 'tt209m-view-samplers'
        : 'tt209m-view-scoreboard';
  const built =
    viewId === 'repair'
      ? buildRepairViewHtml(spec, state, traces)
      : viewId === 'samplers'
        ? buildSamplersViewHtml(spec, state, traces, liveMiniSampler)
        : buildScoreboardViewHtml(spec, state);

  host.innerHTML = `<div class="tt209m-2d-container" data-testid="${testId}">${built.html}</div>`;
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
