/**
 * Closed-by-Default Slim Research Drawer (`Inspect`, `Ledger TT1–TT20`, `Mini Sim T3`)
 * (`src/tt209m/app/researchDrawer.ts`).
 */

import { handleTablistKeydown, syncRovingTabindex } from '../../shared/a11y';
import { unpackFlatTensor2D } from '../dataLoader';
import {
  TT209M_MINI_DEFAULT_STEPS,
  TT209M_MINI_STEP_PRESETS,
  type MiniTrajectoryRunResult,
  type Tt209mMiniStepPreset,
} from '../miniEngine';
import { toCoreArm, TT209M_SESSION_RAM_CAP_BYTES, type TwoTower209mSession } from '../session';
import {
  CORE_ARM_IDS,
  ALL_ARM_IDS,
  TT209M_MINI_CONFIG,
  type Tt209mFindingEntry,
  type Tt209mSpecBundle,
  escapeHtml,
  formatRollbackDrift,
  formatSafeFixed,
  type Tt209mCoreArmId,
  type Tt209mTracesBundle,
} from '../types';
import { createTt209mTimelinePlayer } from './timelinePlayback';
import type { Tt209mDrawerTabId } from './types';

// Derive corrections without altering the immutable exporter record.
export function ledgerCopy(spec: Tt209mSpecBundle, e: Tt209mFindingEntry) {
  const { id, summary } = e;
  let title = e.title;
  let text = summary;
  if (id === 'TT10') {
    const runs = ALL_ARM_IDS.map(arm => spec.stageDScoreboard.arms[arm].phase25.decoders);
    const range = (key: string) => {
      const values = runs.map(run => run[key].olmo_cross_family_genppl);
      return `${Math.min(...values)}–${Math.max(...values)}`;
    };
    title = 'EDLM k=8 lowers GenPPL but does not always clear the diversity canary';
    const flags = runs.flatMap((run, i) => {
      const min = run.edlm_k8.chunk_256_entropy_min_bits;
      return min < 4 ? [`${spec.architectureSpec.arms[ALL_ARM_IDS[i]].shortLabel}: ${min}`] : [];
    });
    text = `OLMo GenPPL: static ${range('static_t16')} → EDLM ${range('edlm_k8')}. EDLM minima below 4 bits: ${flags.join(', ')}.`;
  } else if (id === 'TT11') {
    text = summary.replace('3B WSD scout', 'exploratory 3B WSD scout');
  } else if (id === 'TT15') {
    title = 'Cross-tower drift vs BF16 rounding floor';
    const values = ALL_ARM_IDS.map(arm =>
      spec.learnedParameters.byArm[arm].crossTowerDivergence.vsTowerA.submoduleMeans.attn_o.relL2);
    text = `Measured BF16 rel-L2 floor ${spec.learnedParameters.bf16QuantizationFloorRelL2}; attn_o vs Tower A: ${Math.min(...values)}–${Math.max(...values)} (24-layer means).`;
  }
  return { headline: `${title} · ${e.evidenceAxes.scope}`, text };
}

function ledgerBadgeClass(primaryTag: string): string {
  if (primaryTag === 'DIRECTLY-INSPECTED') return 'tt209m-badge-t1';
  if (primaryTag === 'VERIFIED-CONTRACT') return 'tt209m-badge-t2';
  if (primaryTag === 'EXPLORATORY') return 'tt209m-badge-exp';
  return 'tt209m-badge-t4';
}

interface DrawerState {
  ledgerFilter: string;
  miniArm: Tt209mCoreArmId | null;
  miniSteps?: Tt209mMiniStepPreset;
  miniStepIdx?: number;
}

export interface Tt209mResearchDrawerHandle {
  snapshot(): DrawerState;
  restore(state: DrawerState, nextTab: Tt209mDrawerTabId, nextOpen: boolean): void;
  readonly root: HTMLElement;
  isOpen(): boolean;
  getTab(): Tt209mDrawerTabId;
  setOpen(open: boolean): void;
  setTab(tab: Tt209mDrawerTabId): void;
  pausePlayback(): void;
  update(traces: Tt209mTracesBundle | null, tracesError?: string | null): void;
  destroy(): void;
}

export function createTt209mResearchDrawer(
  host: HTMLElement,
  session: TwoTower209mSession,
  callbacks: {
    readonly onStateChanged: () => void;
    readonly retainedLogitBytes: () => number;
    readonly onCloseRequested: () => void;
  },
): Tt209mResearchDrawerHandle {
  let open = false;
  let tab: Tt209mDrawerTabId = 'inspect';
  let ledgerFilter = 'all';
  let latestTraces: Tt209mTracesBundle | null = null;
  let latestTracesError: string | null = null;
  let drawerMiniArmOverride: Tt209mCoreArmId | null = null;
  let lastSyncedActiveArm = session.getState().activeArmId;
  let miniTargetSteps: Tt209mMiniStepPreset = TT209M_MINI_DEFAULT_STEPS;
  let miniStepIdx = 0;

  const normalizeStepPreset = (raw: number | undefined): Tt209mMiniStepPreset => {
    for (const preset of TT209M_MINI_STEP_PRESETS) {
      if (preset === raw) return preset;
    }
    return TT209M_MINI_DEFAULT_STEPS;
  };

  const resolveArmOverride = (): Tt209mCoreArmId | undefined => {
    const curStateArm = session.getState().activeArmId;
    if (curStateArm !== lastSyncedActiveArm) {
      lastSyncedActiveArm = curStateArm;
      drawerMiniArmOverride = null;
    }
    return drawerMiniArmOverride ?? undefined;
  };

  const getMatchingTrajectory = (activeArmId: Tt209mCoreArmId): MiniTrajectoryRunResult | null => {
    const traj = session.peekMiniTrajectory();
    if (!traj || traj.armId !== activeArmId) return null;
    return traj;
  };

  const renderTrajectoryReadoutHtml = (
    traj: MiniTrajectoryRunResult | null,
    stepIdx: number,
  ): string => {
    if (!traj || traj.steps.length === 0) {
      return `<div class="tt209m-mini-traj-empty">Ready (${miniTargetSteps} steps default · press ▶ Play or pick 4 / 16 / 32 / 40 to execute real multi-block miniature TwoTower denoising).</div>`;
    }
    const clampedIdx = Math.max(0, Math.min(traj.steps.length - 1, stepIdx));
    const frame = traj.steps[clampedIdx]!;
    const pillsHtml = frame.blockTokens
      .map((tid, slot) => {
        const isMask = tid === TT209M_MINI_CONFIG.maskId;
        const isNew = slot === frame.unmaskedSlot;
        return `<span class="tt209m-mini-slot-pill ${isMask ? 'is-masked' : isNew ? 'is-new' : 'is-unmasked'}">s${slot}:${isMask ? '[M]' : `#${tid}`}</span>`;
      })
      .join('');
    return `
      <div class="tt209m-mini-traj-line">
        <b>B${frame.blockIndex}</b> (cache ${frame.cacheLen} tok${frame.blockCommitted ? ' · committed' : ''}) · s${frame.unmaskedSlot} → <b>#${frame.sampledTokenId}</b> (p=${formatSafeFixed(frame.sampledProb, 3)}) · H=${formatSafeFixed(frame.meanEntropy, 3)} / min ${formatSafeFixed(frame.minEntropy, 3)} nats
      </div>
      <div class="tt209m-mini-slot-row">${pillsHtml}</div>
      <div class="tt209m-mini-traj-meta">Denoises: ${traj.denoiseCalls} · Tower A commits: ${traj.towerACommitCalls} · Final cache: ${traj.finalCacheLen} tok · Buffer: ${(traj.byteLength / 1024).toFixed(2)} KiB</div>
    `;
  };

  const updateMiniTrajectoryDom = (): void => {
    if (!open || tab !== 'sim') return;
    const activeMeta = session.peekBranchMeta();
    const activeArmId = activeMeta?.armId ?? toCoreArm(session.getState().activeArmId);
    const traj = getMatchingTrajectory(activeArmId);
    const totalSteps = traj ? traj.steps.length : miniTargetSteps;
    const maxIdx = Math.max(0, totalSteps - 1);
    miniStepIdx = traj ? Math.max(0, Math.min(maxIdx, miniStepIdx)) : 0;

    const playBtn = body.querySelector<HTMLButtonElement>('[data-testid="tt209m-mini-play"]');
    const loopBtn = body.querySelector<HTMLButtonElement>('[data-testid="tt209m-mini-loop"]');
    const slider = body.querySelector<HTMLInputElement>('[data-testid="tt209m-mini-step-slider"]');
    const stepLbl = body.querySelector<HTMLElement>('[data-mini-step-label]');
    const readout = body.querySelector<HTMLElement>('[data-testid="tt209m-mini-trajectory-readout"]');

    if (!playBtn || !loopBtn || !slider || !stepLbl || !readout) {
      render();
      return;
    }

    const playing = miniPlayer.isPlaying();
    const looping = miniPlayer.isLooping();
    playBtn.textContent = miniPlayer.getButtonLabel();
    playBtn.classList.toggle('is-active', playing);
    playBtn.setAttribute('aria-pressed', String(playing));

    loopBtn.classList.toggle('is-active', looping);
    loopBtn.setAttribute('aria-pressed', String(looping));

    slider.max = String(maxIdx);
    slider.value = String(miniStepIdx);
    stepLbl.textContent = `${miniStepIdx + 1}/${totalSteps}`;
    readout.innerHTML = renderTrajectoryReadoutHtml(traj, miniStepIdx);
  };

  const miniPlayer = createTt209mTimelinePlayer({
    stepIntervalMs: 320,
    getIndex: () => miniStepIdx,
    getMaxIndex: () => {
      const traj = session.peekMiniTrajectory();
      return traj ? Math.max(0, traj.steps.length - 1) : Math.max(0, miniTargetSteps - 1);
    },
    setIndex: (nextIdx) => {
      miniStepIdx = nextIdx;
    },
    canPlay: () => open && tab === 'sim' && session.peekMiniTrajectory() !== null,
    onStateChange: () => {
      updateMiniTrajectoryDom();
    },
  });

  const root = document.createElement('aside');
  root.className = 'tt209m-drawer';
  root.dataset.testid = 'tt209m-drawer';
  root.setAttribute('aria-label', 'Small TwoTower Research Drawer');
  root.hidden = true;
  host.appendChild(root);

  root.innerHTML = `
    <div class="tt209m-drawer-header">
      <div class="tt209m-drawer-tabs" role="tablist" aria-label="Research">
        ${['inspect', 'ledger', 'sim'].map((key, i) => `<button type="button" role="tab" id="tt209m-tab-${key}"
          aria-controls="tt209m-research-panel" data-testid="tt209m-drawer-tab-${key}"
          data-drawer-tab="${key}">${['Inspect &amp; Gate 0', 'Ledger (TT1–TT20)', 'Mini Sim (T3)'][i]}</button>`).join('')}
      </div>
      <button type="button" class="tt209m-drawer-close" data-testid="tt209m-drawer-close" aria-label="Close research drawer">×</button>
    </div>
    <div class="tt209m-drawer-body" id="tt209m-research-panel" role="tabpanel" tabindex="0"></div>`;
  const body = root.querySelector<HTMLElement>('[role=tabpanel]')!;
  const tabs = Array.from(root.querySelectorAll<HTMLButtonElement>('[data-drawer-tab]'));
  const onKey = (ev: KeyboardEvent) => handleTablistKeydown(tabs, ev, button => button.click());
  root.addEventListener('keydown', onKey);

  const render = (): void => {
    root.hidden = !open;
    if (!open) return;
    const spec = session.getSpec();
    const state = session.getState();
    const audit = session.assertTt209mInvariants(latestTraces);
    const trackedBytes = audit.memoryBytes + callbacks.retainedLogitBytes();
    const armSpec = spec.architectureSpec.arms[state.activeArmId];
    const learned = spec.learnedParameters.byArm[state.activeArmId];

    let bodyHtml = '';

    if (tab === 'inspect') {
      const div =
        state.activeArmId === 'case_b' &&
        state.divergenceRef === 'vsTowerBInit' &&
        learned.crossTowerDivergence.vsTowerBInit
          ? learned.crossTowerDivergence.vsTowerBInit
          : learned.crossTowerDivergence.vsTowerA;
      const gate0Rows = latestTraces
        ? latestTraces.gate0ParityProof.armsVerified
            .map((id) => {
              const g = latestTraces!.gate0ParityProof.byArm[id];
              return `<tr>
                <td><strong>${escapeHtml(id)}</strong></td>
                <td>${g.max_kv_diff.toFixed(1)}</td>
                <td>${g.max_logit_diff.toFixed(1)}</td>
                <td>${formatSafeFixed(g.max_y_shadow_diff, 6)} / ${formatSafeFixed(g.max_y_shadow_sum_diff, 6)}</td>
                <td>${formatRollbackDrift(g.mbe_rollback_max_committed_err)}</td>
                <td><b>${g.passed ? 'PASS' : 'FAIL'}</b></td>
              </tr>`;
            })
            .join('')
        : latestTracesError
          ? `<tr><td colspan="6"><details class="tt209m-warning"><summary>Replay unavailable · retry in controls</summary>${escapeHtml(latestTracesError)}</details></td></tr>`
          : '<tr><td colspan="6">Loading traces.json Gate 0 proof...</td></tr>';

      const relL2 = unpackFlatTensor2D(div.relativeL2Delta);
      const subs = spec.learnedParameters.layerSubmodules;
      const idxLn2 = subs.indexOf('ln_2');
      const idxAttnV = subs.indexOf('attn_v');
      const idxAttnO = subs.indexOf('attn_o');
      const rowOff = Math.max(0, Math.min(relL2.rows - 1, state.selectedLayer)) * relL2.cols;
      const ln2Layer = idxLn2 >= 0 ? (relL2.data[rowOff + idxLn2] ?? 0) : 0;
      const attnVLayer = idxAttnV >= 0 ? (relL2.data[rowOff + idxAttnV] ?? 0) : 0;
      const attnOLayer = idxAttnO >= 0 ? (relL2.data[rowOff + idxAttnO] ?? 0) : 0;

      bodyHtml = `
        <div class="tt209m-drawer-section">
          <h4>assertTt209mInvariants() Audit</h4>
          <div class="tt209m-audit-strip ${audit.ok ? 'is-pass' : 'is-fail'}" data-testid="tt209m-invariant-strip">
            <span>Status: <b>${!audit.ok ? 'FAIL' : audit.tracesVerified ? 'PASS' : 'Spec only'}</b></span>
            <span>0B Diff: <b>${String(audit.allZeroByteDiff)}</b></span>
            <span>Learned telemetry: <b>${audit.exportedParamRatioPct.toFixed(6)}%</b></span>
            <span>Ledger: <b>${audit.ledgerCount}/20</b></span>
            <span>Tracked logits: <b>${(trackedBytes / 1024).toFixed(2)} KiB</b></span>
          </div>
        </div>

        <div class="tt209m-drawer-section">
          <h4>Active Arm Layer L${state.selectedLayer} Telemetry (${escapeHtml(armSpec.shortLabel)})</h4>
          <p class="tt209m-drawer-note" data-testid="tt209m-drawer-layer-telemetry">Divergence ref: <b>${escapeHtml(div.referenceBackboneId)}</b> · <b>L${state.selectedLayer}</b> rel-L2: ln_2=${(ln2Layer * 100).toFixed(2)}%, attn_v=${(attnVLayer * 100).toFixed(2)}%, attn_o=${(attnOLayer * 100).toFixed(2)}% (24L mean: ln_2=${((div.submoduleMeans.ln_2?.relL2 ?? 0) * 100).toFixed(2)}%, attn_v=${((div.submoduleMeans.attn_v?.relL2 ?? 0) * 100).toFixed(2)}%, attn_o=${((div.submoduleMeans.attn_o?.relL2 ?? 0) * 100).toFixed(2)}%)</p>
        </div>

        <div class="tt209m-drawer-section">
          <h4>Gate 0 Bit-Exact Shadow-Observer Parity</h4>
          <p class="tt209m-drawer-note">Gate 0E (&lt;= 3e-2) compares FP32 shadow vs BF16 fused SDPA per SDPA operator (&lt;= 0.015625 across all 6 arms). On split-softmax Case B, BF16 sum bf16(y_self + y_cross) shows a 0.03125 half-ULP tie at L18 while both individual branches match &lt;= 0.015625 and max_logit_diff == 0.0.</p>
          <div class="tt209m-table-wrap">
            <table class="tt209m-table tt209m-table-compact">
              <thead>
                <tr><th>Arm</th><th>KV</th><th>Logit</th><th>Y (SDPA/Sum)</th><th>MBE Rollback</th><th>Gate 0</th></tr>
              </thead>
              <tbody>${gate0Rows}</tbody>
            </table>
          </div>
        </div>
      `;
    } else if (tab === 'ledger') {
      const groups = ['all', ...Array.from(new Set(spec.findingsLedger.entries.map((e) => e.group)))];
      const chips = groups
        .map(
          (g) => `<button type="button" class="tt209m-chip ${ledgerFilter === g ? 'is-active' : ''}" data-ledger-filter="${escapeHtml(g)}">${escapeHtml(g)}</button>`,
        )
        .join('');
      const entries = spec.findingsLedger.entries.filter(
        (e) => ledgerFilter === 'all' || e.group === ledgerFilter,
      );
      const cards = entries
        .map(
          (e) => `<article class="tt209m-ledger-card" data-testid="tt209m-ledger-${escapeHtml(e.id)}">
            <div class="tt209m-ledger-head">
              <strong>${escapeHtml(e.id)} · ${escapeHtml(ledgerCopy(spec, e).headline)}</strong>
              <span class="tt209m-badge ${ledgerBadgeClass(e.primaryTag)}">${escapeHtml(e.primaryTag)}</span>
            </div>
            <p>${escapeHtml(ledgerCopy(spec, e).text)}</p>
            <div class="tt209m-ledger-meta">${escapeHtml(e.evidenceAxes.origin)} · ${escapeHtml(e.evidenceAxes.verificationMethod)} · ${escapeHtml(e.sourceCitation)}</div>
          </article>`,
        )
        .join('');
      bodyHtml = `
        <div class="tt209m-drawer-section">
          <div class="tt209m-chip-row">${chips}</div>
          <div class="tt209m-ledger-list">${cards}</div>
        </div>
      `;
    } else {
      // Tab 3: T3 Miniature Live Sim
      const activeBranch = session.getActiveBranch();
      const branches = session.getBranches();
      const branchBtns = branches
        .map(
          (br) => `<button type="button" class="tt209m-chip ${br.id === activeBranch.id ? 'is-active' : ''}" data-branch-id="${escapeHtml(br.id)}">${escapeHtml(br.label)}</button>`,
        )
        .join('');
      const armBtns = CORE_ARM_IDS.map(
        (id) => `<button type="button" class="tt209m-chip ${activeBranch.armId === id ? 'is-active' : ''}" data-mini-arm="${id}">${id}</button>`,
      ).join('');
      const traj = activeBranch.trajectory && activeBranch.trajectory.armId === activeBranch.armId
        ? activeBranch.trajectory
        : null;
      const totalSteps = traj ? traj.steps.length : miniTargetSteps;
      const maxIdx = Math.max(0, totalSteps - 1);
      miniStepIdx = traj ? Math.max(0, Math.min(maxIdx, miniStepIdx)) : 0;
      const stepBtns = TT209M_MINI_STEP_PRESETS.map(
        (n) => `<button type="button" class="tt209m-chip ${miniTargetSteps === n ? 'is-active' : ''}" data-testid="tt209m-mini-steps-${n}" data-mini-steps="${n}" aria-pressed="${miniTargetSteps === n}">${n}</button>`,
      ).join('');
      const playLabel = miniPlayer.getButtonLabel();
      const playing = miniPlayer.isPlaying();
      const looping = miniPlayer.isLooping();

      bodyHtml = `
        <div class="tt209m-drawer-section">
          <div class="tt209m-card-head">
            <h4>T3 Miniature 2-Layer FP32 Dual-Tower Workbench</h4>
            <span class="tt209m-badge tt209m-badge-t3">T3 LIVE MINI SIM</span>
          </div>
          <p class="tt209m-drawer-note">Runs real clean-room TypeScript forward passes (d=16, 4H, 2L, B=4, r=4, V=64) in-browser with at most three active branches and a separate tour snapshot.</p>
          <div class="tt209m-chip-row">${armBtns}</div>
          <div class="tt209m-btn-row">
            <button type="button" class="tt209m-btn" data-testid="tt209m-mini-run-forward" data-mini-action="forward">Run Mini Forward</button>
            <button type="button" class="tt209m-btn" data-testid="tt209m-mini-run-mbe" data-mini-action="mbe">Test MBE Rollback</button>
            <button type="button" class="tt209m-btn" data-testid="tt209m-mini-run-edlm" data-mini-action="edlm">Run EDLM k=8</button>
            <button type="button" class="tt209m-btn" data-testid="tt209m-mini-fork" data-mini-action="fork">Fork Branch (${branches.length}/3)</button>
          </div>
          <div class="tt209m-mini-traj-card">
            <div class="tt209m-mini-traj-head">
              <span>Live Trajectory Steps</span>
              <div class="tt209m-chip-row tt209m-mini-steps-row">${stepBtns}</div>
            </div>
            <div class="tt209m-mini-traj-controls">
              <button type="button" class="tt209m-btn ${playing ? 'is-active' : ''}" data-testid="tt209m-mini-play" data-mini-action="togglePlay" aria-pressed="${playing}">${playLabel}</button>
              <button type="button" class="tt209m-btn ${looping ? 'is-active' : ''}" data-testid="tt209m-mini-loop" data-mini-action="toggleLoop" aria-pressed="${looping}">Loop</button>
              <label class="tt209m-dock-field tt209m-mini-scrubber">
                <span>Step <b data-mini-step-label>${miniStepIdx + 1}/${totalSteps}</b></span>
                <input type="range" min="0" max="${maxIdx}" value="${miniStepIdx}" data-testid="tt209m-mini-step-slider" data-mini-range="step" />
              </label>
            </div>
            <div class="tt209m-mini-traj-readout" data-testid="tt209m-mini-trajectory-readout">${renderTrajectoryReadoutHtml(traj, miniStepIdx)}</div>
          </div>
          <div class="tt209m-chip-row">${branchBtns}</div>
          <div class="tt209m-mini-results" data-testid="tt209m-mini-results">
            <div><b>Active Mini Arm:</b> <span class="tt209m-mono">${escapeHtml(activeBranch.armId)}</span></div>
            <div><b>Weights Digest:</b> <span class="tt209m-mono">${escapeHtml(activeBranch.weightsSha256.slice(0, 16))}</span></div>
            <div><b>Slot-0 Top-5 IDs:</b> [${activeBranch.lastTop5Indices.join(', ')}]</div>
            <div><b>Slot-0 Top-5 Logits:</b> [${activeBranch.lastTop5Logits.map((v) => formatSafeFixed(v, 4)).join(', ')}]</div>
            <div><b>Read-only Cache SHA-1 Invariant:</b> ${String(activeBranch.mbeRollback.firewallSha1Invariant)}</div>
            <div><b>MBE Exact Rollback Err:</b> ${formatRollbackDrift(activeBranch.mbeRollback.maxCommittedErr)} vs Naive ${formatSafeFixed(activeBranch.mbeRollback.naiveTruncationCommittedErr, 4)}</div>
            <div><b>Mini Sampler (${escapeHtml(activeBranch.samplerRun.samplerKind)}):</b> tokens=[${activeBranch.samplerRun.tokens.join(', ')}], NFE=${activeBranch.samplerRun.nfe}${activeBranch.samplerRun.samplerKind === 'edlm_k8' ? ` batch-equivalent (${activeBranch.samplerRun.denoiseCalls ?? 32} denoises + 1 scoring batch; ${activeBranch.samplerRun.towerACalls ?? 8} serial Tower A calls)` : ''}, ESS=${formatSafeFixed(activeBranch.samplerRun.ess, 4)}</div>
            <div><b>Tracked logits:</b> ${(trackedBytes / 1024).toFixed(2)} KiB (within 12 MiB: ${String(trackedBytes <= TT209M_SESSION_RAM_CAP_BYTES)})</div>
          </div>
        </div>
      `;
    }

    const selected = tabs.findIndex(button => button.dataset.drawerTab === tab);
    syncRovingTabindex(tabs, selected);
    const active = document.activeElement;
    const identity = active instanceof HTMLButtonElement && body.contains(active) ? active.dataset : null;
    body.setAttribute('aria-labelledby', tabs[selected].id);
    body.innerHTML = bodyHtml;
    if (identity) {
      const field = ['testid', 'ledgerFilter', 'branchId', 'miniArm', 'miniSteps'].find(key => identity[key]);
      if (field) {
        const match = Array.from(body.querySelectorAll('button')).find(b => b.dataset[field] === identity[field]);
        (match ?? tabs[selected]).focus({ preventScroll: true });
      }
    }
  };

  const onClick = (ev: MouseEvent): void => {
    const target = ev.target as HTMLElement | null;
    if (!target) return;
    const closeBtn = target.closest('[data-drawer-close], .tt209m-drawer-close');
    if (closeBtn) {
      callbacks.onCloseRequested();
      return;
    }
    const tabBtn = target.closest<HTMLElement>('[data-drawer-tab]');
    if (tabBtn) {
      const nextTab = (tabBtn.dataset.drawerTab as Tt209mDrawerTabId) ?? 'inspect';
      if (nextTab !== tab) miniPlayer.pause({ silent: true });
      tab = nextTab;
      render();
      callbacks.onStateChanged();
      return;
    }
    const filterBtn = target.closest<HTMLElement>('[data-ledger-filter]');
    if (filterBtn) {
      ledgerFilter = filterBtn.dataset.ledgerFilter ?? 'all';
      render();
      return;
    }
    const miniStepsBtn = target.closest<HTMLElement>('[data-mini-steps]');
    if (miniStepsBtn) {
      miniPlayer.pause({ silent: true });
      miniTargetSteps = normalizeStepPreset(Number(miniStepsBtn.dataset.miniSteps));
      miniStepIdx = 0;
      session.runMiniTrajectory(miniTargetSteps, resolveArmOverride());
      render();
      callbacks.onStateChanged();
      return;
    }
    const miniArmBtn = target.closest<HTMLElement>('[data-mini-arm]');
    if (miniArmBtn) {
      miniPlayer.pause({ silent: true });
      const arm = miniArmBtn.dataset.miniArm as Tt209mCoreArmId;
      drawerMiniArmOverride = arm;
      lastSyncedActiveArm = session.getState().activeArmId;
      miniStepIdx = 0;
      session.runMiniForward(arm);
      render();
      callbacks.onStateChanged();
      return;
    }
    const branchBtn = target.closest<HTMLElement>('[data-branch-id]');
    if (branchBtn && branchBtn.dataset.branchId) {
      miniPlayer.pause({ silent: true });
      session.switchMiniBranch(branchBtn.dataset.branchId);
      const activeBr = session.getActiveBranch();
      drawerMiniArmOverride = activeBr.armId;
      lastSyncedActiveArm = session.getState().activeArmId;
      if (activeBr.trajectory) {
        miniTargetSteps = normalizeStepPreset(activeBr.trajectory.totalSteps);
      }
      miniStepIdx = 0;
      render();
      callbacks.onStateChanged();
      return;
    }
    const actionBtn = target.closest<HTMLElement>('[data-mini-action]');
    if (actionBtn) {
      const armArg = resolveArmOverride();
      const action = actionBtn.dataset.miniAction;
      if (action === 'togglePlay') {
        if (miniPlayer.isPlaying()) {
          miniPlayer.pause();
        } else {
          const targetArm = armArg ?? toCoreArm(session.getState().activeArmId);
          const curTraj = session.peekMiniTrajectory();
          if (!curTraj || curTraj.armId !== targetArm || curTraj.totalSteps !== miniTargetSteps) {
            session.runMiniTrajectory(miniTargetSteps, armArg);
            miniStepIdx = 0;
            render();
            callbacks.onStateChanged();
          }
          miniPlayer.play();
        }
        return;
      }
      if (action === 'toggleLoop') {
        miniPlayer.toggleLoop();
        return;
      }
      miniPlayer.pause({ silent: true });
      if (action === 'forward') {
        miniStepIdx = 0;
        session.runMiniForward(armArg);
      } else if (action === 'mbe') {
        session.runMiniMbeCheck(armArg);
        if (!session.peekMiniTrajectory()) miniStepIdx = 0;
      } else if (action === 'edlm') {
        session.runMiniSampler('edlm_k8', armArg);
        if (!session.peekMiniTrajectory()) miniStepIdx = 0;
      } else if (action === 'fork') {
        miniStepIdx = 0;
        session.forkMiniBranch();
      }
      render();
      callbacks.onStateChanged();
    }
  };

  const onInput = (ev: Event): void => {
    const target = ev.target as HTMLInputElement | null;
    if (!target || target.dataset.miniRange !== 'step') return;
    miniPlayer.pause({ silent: true });
    const nextIdx = Number(target.value);
    const armArg = resolveArmOverride();
    const targetArm = armArg ?? toCoreArm(session.getState().activeArmId);
    let curTraj = session.peekMiniTrajectory();
    if (!curTraj || curTraj.armId !== targetArm || curTraj.totalSteps !== miniTargetSteps) {
      curTraj = session.runMiniTrajectory(miniTargetSteps, armArg);
      miniStepIdx = Math.max(0, Math.min(curTraj.steps.length - 1, Math.trunc(nextIdx) || 0));
      render();
      callbacks.onStateChanged();
      return;
    }
    miniStepIdx = Math.max(0, Math.min(curTraj.steps.length - 1, Math.trunc(nextIdx) || 0));
    updateMiniTrajectoryDom();
  };

  root.addEventListener('click', onClick);
  root.addEventListener('input', onInput);
  root.addEventListener('change', onInput);

  return {
    root,
    snapshot: () => ({
      ledgerFilter,
      miniArm: drawerMiniArmOverride,
      miniSteps: miniTargetSteps,
      miniStepIdx,
    }),
    restore(state, nextTab, nextOpen) {
      miniPlayer.pause({ silent: true });
      ledgerFilter = state.ledgerFilter;
      drawerMiniArmOverride = state.miniArm;
      miniTargetSteps = normalizeStepPreset(state.miniSteps);
      miniStepIdx = typeof state.miniStepIdx === 'number' && Number.isFinite(state.miniStepIdx)
        ? Math.max(0, Math.trunc(state.miniStepIdx))
        : 0;
      lastSyncedActiveArm = session.getState().activeArmId;
      tab = nextTab;
      open = nextOpen;
      render();
    },
    isOpen: () => open,
    getTab: () => tab,
    setOpen(nextOpen) {
      if (open !== nextOpen) {
        if (!nextOpen) miniPlayer.pause({ silent: true });
        open = nextOpen;
        render();
      }
    },
    setTab(nextTab) {
      if (tab !== nextTab) miniPlayer.pause({ silent: true });
      tab = nextTab;
      if (open) render();
    },
    pausePlayback() {
      miniPlayer.pause();
    },
    update(traces, tracesError = null) {
      latestTraces = traces;
      latestTracesError = tracesError;
      const curStateArm = session.getState().activeArmId;
      if (curStateArm !== lastSyncedActiveArm) {
        lastSyncedActiveArm = curStateArm;
        drawerMiniArmOverride = null;
        miniPlayer.pause({ silent: true });
      }
      if (open) render();
    },
    destroy() {
      miniPlayer.dispose();
      root.removeEventListener('click', onClick);
      root.removeEventListener('input', onInput);
      root.removeEventListener('change', onInput);
      root.removeEventListener('keydown', onKey);
      if (root.parentNode) root.parentNode.removeChild(root);
    },
  };
}
