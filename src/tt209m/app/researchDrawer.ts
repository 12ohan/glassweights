/**
 * Closed-by-Default Slim Research Drawer (`Inspect`, `Ledger TT1–TT20`, `Mini Sim T3`)
 * (`src/tt209m/app/researchDrawer.ts`).
 */

import { unpackFlatTensor2D } from '../dataLoader';
import type { TwoTower209mSession } from '../session';
import {
  CORE_ARM_IDS,
  escapeHtml,
  formatRollbackDrift,
  formatSafeFixed,
  type Tt209mCoreArmId,
  type Tt209mTracesBundle,
} from '../types';
import type { Tt209mDrawerTabId } from './types';

function ledgerBadgeClass(primaryTag: string): string {
  if (primaryTag === 'DIRECTLY-INSPECTED') return 'tt209m-badge-t1';
  if (primaryTag === 'VERIFIED-CONTRACT') return 'tt209m-badge-t2';
  if (primaryTag === 'EXPLORATORY') return 'tt209m-badge-exp';
  return 'tt209m-badge-t4';
}

export interface Tt209mResearchDrawerHandle {
  readonly root: HTMLElement;
  isOpen(): boolean;
  getTab(): Tt209mDrawerTabId;
  setOpen(open: boolean): void;
  setTab(tab: Tt209mDrawerTabId): void;
  update(traces: Tt209mTracesBundle | null, tracesError?: string | null): void;
  destroy(): void;
}

export function createTt209mResearchDrawer(
  host: HTMLElement,
  session: TwoTower209mSession,
  callbacks: {
    readonly onStateChanged: () => void;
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

  const root = document.createElement('aside');
  root.className = 'tt209m-drawer';
  root.dataset.testid = 'tt209m-drawer';
  root.setAttribute('aria-label', 'Small TwoTower Research Drawer');
  root.hidden = true;
  host.appendChild(root);

  const render = (): void => {
    root.hidden = !open;
    if (!open) {
      root.innerHTML = '';
      return;
    }

    const spec = session.getSpec();
    const state = session.getState();
    const audit = session.assertTt209mInvariants(latestTraces);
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
          ? `<tr><td colspan="6">Trace Load Warning: ${escapeHtml(latestTracesError)}</td></tr>`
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
            <span>Status: <b>${audit.ok ? 'PASS' : 'FAIL'}</b></span>
            <span>0B Diff: <b>${String(audit.allZeroByteDiff)}</b></span>
            <span>Scalars: <b>${audit.exportedParamRatioPct.toFixed(6)}%</b></span>
            <span>Ledger: <b>${audit.ledgerCount}/20</b></span>
            <span>RAM: <b>${(audit.memoryBytes / 1024).toFixed(2)} KiB</b></span>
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
              <strong>${escapeHtml(e.id)} · ${escapeHtml(e.title)}</strong>
              <span class="tt209m-badge ${ledgerBadgeClass(e.primaryTag)}">${escapeHtml(e.primaryTag)}</span>
            </div>
            <p>${escapeHtml(e.summary)}</p>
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

      bodyHtml = `
        <div class="tt209m-drawer-section">
          <div class="tt209m-card-head">
            <h4>T3 Miniature 2-Layer FP32 Dual-Tower Workbench</h4>
            <span class="tt209m-badge tt209m-badge-t3">T3 LIVE MINI SIM</span>
          </div>
          <p class="tt209m-drawer-note">Runs real clean-room TypeScript forward passes (d=16, 4H, 2L, B=4, r=4, V=64) in-browser with bounded CoW branches (&lt;= 12 MiB).</p>
          <div class="tt209m-chip-row">${armBtns}</div>
          <div class="tt209m-btn-row">
            <button type="button" class="tt209m-btn" data-testid="tt209m-mini-run-forward" data-mini-action="forward">Run Mini Forward</button>
            <button type="button" class="tt209m-btn" data-testid="tt209m-mini-run-mbe" data-mini-action="mbe">Test MBE Rollback</button>
            <button type="button" class="tt209m-btn" data-testid="tt209m-mini-run-edlm" data-mini-action="edlm">Run EDLM k=8</button>
            <button type="button" class="tt209m-btn" data-testid="tt209m-mini-fork" data-mini-action="fork">Fork Branch (${branches.length}/3)</button>
          </div>
          <div class="tt209m-chip-row">${branchBtns}</div>
          <div class="tt209m-mini-results" data-testid="tt209m-mini-results">
            <div><b>Active Mini Arm:</b> <span class="tt209m-mono">${escapeHtml(activeBranch.armId)}</span></div>
            <div><b>Weights Digest:</b> <span class="tt209m-mono">${escapeHtml(activeBranch.weightsSha256.slice(0, 16))}</span></div>
            <div><b>Slot-0 Top-5 IDs:</b> [${activeBranch.lastTop5Indices.join(', ')}]</div>
            <div><b>Slot-0 Top-5 Logits:</b> [${activeBranch.lastTop5Logits.map((v) => formatSafeFixed(v, 4)).join(', ')}]</div>
            <div><b>MBE Cache SHA-1 Invariant:</b> ${String(activeBranch.mbeRollback.firewallSha1Invariant)}</div>
            <div><b>MBE Exact Rollback Err:</b> ${formatRollbackDrift(activeBranch.mbeRollback.maxCommittedErr)} vs Naive ${formatSafeFixed(activeBranch.mbeRollback.naiveTruncationCommittedErr, 4)}</div>
            <div><b>Mini Sampler (${escapeHtml(activeBranch.samplerRun.samplerKind)}):</b> tokens=[${activeBranch.samplerRun.tokens.join(', ')}], NFE=${activeBranch.samplerRun.nfe}, ESS=${formatSafeFixed(activeBranch.samplerRun.ess, 4)}</div>
            <div><b>Workspace Memory:</b> ${(audit.memoryBytes / 1024).toFixed(2)} KiB (within 12 MiB: ${String(audit.memoryWithin12MiB)})</div>
          </div>
        </div>
      `;
    }

    root.innerHTML = `
      <div class="tt209m-drawer-header">
        <div class="tt209m-drawer-tabs" role="tablist">
          <button type="button" role="tab" aria-selected="${tab === 'inspect'}" data-testid="tt209m-drawer-tab-inspect" data-drawer-tab="inspect">Inspect &amp; Gate 0</button>
          <button type="button" role="tab" aria-selected="${tab === 'ledger'}" data-testid="tt209m-drawer-tab-ledger" data-drawer-tab="ledger">Ledger (TT1–TT20)</button>
          <button type="button" role="tab" aria-selected="${tab === 'sim'}" data-testid="tt209m-drawer-tab-sim" data-drawer-tab="sim">Mini Sim (T3)</button>
        </div>
        <button type="button" class="tt209m-drawer-close" data-testid="tt209m-drawer-close" aria-label="Close research drawer">×</button>
      </div>
      <div class="tt209m-drawer-body">${bodyHtml}</div>
    `;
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
      tab = (tabBtn.dataset.drawerTab as Tt209mDrawerTabId) ?? 'inspect';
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
    const miniArmBtn = target.closest<HTMLElement>('[data-mini-arm]');
    if (miniArmBtn) {
      const arm = miniArmBtn.dataset.miniArm as Tt209mCoreArmId;
      drawerMiniArmOverride = arm;
      lastSyncedActiveArm = session.getState().activeArmId;
      session.runMiniForward(arm);
      render();
      callbacks.onStateChanged();
      return;
    }
    const branchBtn = target.closest<HTMLElement>('[data-branch-id]');
    if (branchBtn && branchBtn.dataset.branchId) {
      session.switchMiniBranch(branchBtn.dataset.branchId);
      drawerMiniArmOverride = session.getActiveBranch().armId;
      lastSyncedActiveArm = session.getState().activeArmId;
      render();
      callbacks.onStateChanged();
      return;
    }
    const actionBtn = target.closest<HTMLElement>('[data-mini-action]');
    if (actionBtn) {
      const curStateArm = session.getState().activeArmId;
      if (curStateArm !== lastSyncedActiveArm) {
        lastSyncedActiveArm = curStateArm;
        drawerMiniArmOverride = null;
      }
      const armArg = drawerMiniArmOverride ?? undefined;
      const action = actionBtn.dataset.miniAction;
      if (action === 'forward') session.runMiniForward(armArg);
      else if (action === 'mbe') session.runMiniMbeCheck(armArg);
      else if (action === 'edlm') session.runMiniSampler('edlm_k8', armArg);
      else if (action === 'fork') session.forkMiniBranch();
      render();
      callbacks.onStateChanged();
    }
  };

  root.addEventListener('click', onClick);

  return {
    root,
    isOpen: () => open,
    getTab: () => tab,
    setOpen(nextOpen) {
      if (open !== nextOpen) {
        open = nextOpen;
        render();
      }
    },
    setTab(nextTab) {
      tab = nextTab;
      if (open) render();
    },
    update(traces, tracesError = null) {
      latestTraces = traces;
      latestTracesError = tracesError;
      const curStateArm = session.getState().activeArmId;
      if (curStateArm !== lastSyncedActiveArm) {
        lastSyncedActiveArm = curStateArm;
        drawerMiniArmOverride = null;
      }
      if (open) render();
    },
    destroy() {
      root.removeEventListener('click', onClick);
      if (root.parentNode) root.parentNode.removeChild(root);
    },
  };
}
