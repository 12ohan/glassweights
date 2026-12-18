/**
 * Minimalist `A-72` 3-Clock Timeline Dock & `A-73` CoW Branch / Mid-Session Switch Guard
 * (`src/sigma/app/timelineDock.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§5.4, §11.2, §12, §13.3).
 *
 * Architectural Guarantees:
 *   - Compact bottom-center single-row bar (`<= 48px` height) with zero 3D hero occlusion.
 *   - Scrubs all 3 Sigma clocks in-place without EVER destroying active `<input>` nodes mid-drag:
 *       1. Window / Mode C Round index (`windowIndex`)
 *       2. Denoising / Mode D MC Step index (`stepIndex`, `gamma`) + Play / Step controls
 *       3. Committed Prefix `T_curr` vs. materialized `T_hist = T_curr - k_pend` (`<= T_max_viz`)
 *   - `A-73` `Fork & Compare` CoW Branch Pill (`<= 3` branches) with immutable provenance tags
 *     and explicit non-destructive Mid-Session Switch Resolution Banner (`CoW Fork | Clean Reset | Replay`).
 *   - Zero literal `Infinity`, `∞`, `NaN`, or `undefined` in any DOM text, tooltip, or ARIA label.
 *
 * 100% clean-room original TypeScript — zero runtime deps, zero sibling imports.
 */

import { formatMiB } from '../../shared/format';
import type { OverlayRect } from '../../shared/overlayLayout';
import { findForbiddenSigmaString, formatSigmaFixed } from '../scene/provenance';
import {
  MAX_SIGMA_BRANCHES,
  SIGMA_T_MAX_VIZ,
  type SigmaBranchState,
  type SigmaConfigSwitchResolution,
  type SigmaSession,
} from '../session';
import type { SigmaMode } from '../types';
import type {
  SigmaClockBranchSummary,
  SigmaTimelineDockCallbacks,
  SigmaTimelineDockHandle,
  SigmaTimelineDockState,
} from './types';

// ============================================================================
// EXTENDED STATE, CALLBACKS & HANDLE CONTRACTS (100% COMPATIBLE WITH `./types`)
// ============================================================================

export interface SigmaTimelineDockStateEx extends SigmaTimelineDockState {
  readonly atCapacity?: boolean;
  readonly terminal?: boolean;
  /** Optional continuous play-loop state indicator for the Play/Replay/Pause action button. */
  readonly isPlaying?: boolean;
  /** Opt-in continuous loop toggle (`default OFF`, `LOOP_END_DWELL_MS` dwell at end before wrap). */
  readonly loop?: boolean;
  /** True while cooperative `4L`-chunk Mode A / A' stepping (`numSteps > 8`) is in flight. */
  readonly steppingRunning?: boolean;
}

export interface SigmaTimelineDockCallbacksEx extends SigmaTimelineDockCallbacks {
  /** Optional Play/Replay/Pause toggle; when omitted, the Play/Step button triggers `onStepForward()`. */
  readonly onTogglePlay?: () => void;
  /** Optional opt-in Loop playback toggle (`default OFF`). */
  readonly onToggleLoop?: (nextLoop: boolean) => void;
  /** Non-destructive resolution handler for the Mid-Session Switch Resolution Banner. */
  readonly onResolveMidSessionSwitch?: (resolution: SigmaConfigSwitchResolution) => void;
  /** Optional dismiss handler when the user closes the Mid-Session Switch Banner without acting. */
  readonly onDismissMidSessionSwitch?: () => void;
}

export interface SigmaTimelineDockHandleEx extends SigmaTimelineDockHandle {
  update(state: SigmaTimelineDockStateEx): void;
  /** Surface an explicit Mid-Session Switch Resolution Banner (`CoW Fork | Clean Reset | Replay`). */
  showMidSessionBanner(
    notice: string,
    onResolve?: (resolution: SigmaConfigSwitchResolution) => void,
  ): void;
  /** Programmatically hide any locally triggered Mid-Session Switch Banner. */
  hideMidSessionBanner(): void;
  /** Measure current dock footprint in viewport coordinates for overlay keep-out avoidance. */
  getBoundingRect(hostOriginX?: number, hostOriginY?: number): OverlayRect | null;
}

export interface SigmaTimelineDockBuildFromSessionOptions {
  readonly tourActive?: boolean;
  readonly modeDRunning?: boolean;
  readonly isPlaying?: boolean;
  readonly loop?: boolean;
  readonly steppingRunning?: boolean;
  readonly midSessionGuardNotice?: string | null;
  readonly maxWindowIndex?: number;
  readonly maxStepIndex?: number;
  readonly extraMemoryBuffers?: unknown;
}

// ============================================================================
// CLEAN-STRING GUARD & PURE HELPERS
// ============================================================================

const MODE_SHORT_LABEL: Readonly<Record<SigmaMode, string>> = Object.freeze({
  A: 'A',
  A_prime: "A'",
  B: 'B',
  C: 'C',
  D: 'D',
});

function sanitizeUiText(raw: string): string {
  if (findForbiddenSigmaString(raw) === null) {
    return raw;
  }
  return raw
    .replace(/Infinity/gi, 'unbounded')
    .replace(/∞/g, 'unbounded')
    .replace(/\bNaN\b/g, 'n/a')
    .replace(/\bundefined\b/g, 'n/a');
}

function clampInt(val: number, lo: number, hi: number): number {
  if (!Number.isFinite(val)) return lo;
  const t = Math.trunc(val);
  if (t < lo) return lo;
  if (t > hi) return hi;
  return t;
}

function makeEl<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = sanitizeUiText(text);
  return node;
}

function formatModeShort(mode: SigmaMode): string {
  return MODE_SHORT_LABEL[mode] ?? 'A';
}

function computeBranchKPend(branch: SigmaBranchState): number {
  return branch.pendingCleanTokenIds.length + Number(branch.pendingBonusTokenId !== null);
}

export function computeBranchMaxStep(branch: SigmaBranchState): number {
  switch (branch.mode) {
    case 'A': case 'A_prime': return branch.lastModeATrace?.steps.length ?? 0; // includes MAP
    case 'D': return Math.max(0, (branch.lastModeDResult?.diffDraws.length ?? 0) - 1);
    case 'B': return branch.lastModeBTrace?.steps.length ?? 0;
    case 'C': return branch.windowIndex;
  }
}

export function sigmaAtCapacity(b: SigmaBranchState): boolean {
  return b.isFaultBranch || (b.mode !== 'D' && b.committedTokens.length >= b.kvCache.capacity &&
    !(b.mode === 'B' && b.pendingBonusTokenId !== null));
}

/**
 * Pure helper projecting a live `SigmaSession` snapshot into `SigmaTimelineDockStateEx`
 * for `spatialApp.ts` and headless unit tests.
 */
export function buildTimelineDockStateFromSession(
  session: SigmaSession,
  opts?: SigmaTimelineDockBuildFromSessionOptions,
): SigmaTimelineDockStateEx {
  const active = session.getActiveBranch();
  const branchList = session.listBranches();
  const memoryAudit = session.auditMemory(opts?.extraMemoryBuffers);

  const branches: SigmaClockBranchSummary[] = branchList.map((b) =>
    Object.freeze({
      branchId: b.branchId,
      label: sanitizeUiText(b.label),
      parentBranchId: b.parentBranchId,
      modelScale: b.modelScale,
      mode: b.mode,
      committedLen: Math.max(b.kvCache.committedLen, b.kvCache.materializedLen),
      kvMaterializedLen: b.kvCache.materializedLen,
      kPend: computeBranchKPend(b),
      windowIndex: Math.max(0, b.windowIndex),
      stepIndex: Math.max(0, b.stepIndex),
      isFaultBranch: b.isFaultBranch,
      activeFaultId: b.activeFaultId,
      isActive: b.branchId === active.branchId,
    }),
  );

  const committedLen = Math.max(active.kvCache.committedLen, active.kvCache.materializedLen);
  const kvMaterializedLen = Math.min(active.kvCache.materializedLen, committedLen);
  const kPend = computeBranchKPend(active);

  const maxWindowIndex = Math.max(
    active.windowIndex,
    opts?.maxWindowIndex ?? active.windowIndex,
  );
  const maxStepIndex = opts?.maxStepIndex ?? computeBranchMaxStep(active);
  const gamma = Number.isFinite(active.lastCoord.gamma)
    ? active.lastCoord.gamma
    : session.getWeightsForScale(active.modelScale).gammaBounds[1];

  return Object.freeze({
    windowIndex: Math.max(0, active.windowIndex),
    maxWindowIndex: Math.max(0, maxWindowIndex),
    stepIndex: maxStepIndex,
    atCapacity: sigmaAtCapacity(active),
    terminal: (active.mode === 'A' || active.mode === 'A_prime') && maxStepIndex > 0,
    maxStepIndex: Math.max(0, maxStepIndex),
    gamma,
    committedLen,
    kvMaterializedLen,
    kPend,
    maxVizContextLen: SIGMA_T_MAX_VIZ,
    modelScale: active.modelScale,
    mode: active.mode,
    activeBranchId: active.branchId,
    maxBranches: MAX_SIGMA_BRANCHES,
    branches: Object.freeze(branches),
    memoryAudit,
    tourActive: opts?.tourActive === true,
    modeDRunning: opts?.modeDRunning === true,
    isPlaying: opts?.isPlaying === true,
    loop: opts?.loop === true,
    steppingRunning: opts?.steppingRunning === true,
    midSessionGuardNotice: opts?.midSessionGuardNotice ?? null,
  });
}

// ============================================================================
// BRANCH PILL POOL SLOT
// ============================================================================

interface BranchPillSlot {
  readonly wrap: HTMLDivElement;
  readonly selectBtn: HTMLButtonElement;
  readonly faultDot: HTMLSpanElement;
  readonly nameEl: HTMLSpanElement;
  readonly metaEl: HTMLSpanElement;
  readonly evictBtn: HTMLButtonElement;
  branchId: string;
}

// ============================================================================
// MAIN FACTORY: `createSigmaTimelineDock`
// ============================================================================

export function createSigmaTimelineDock(
  host: HTMLElement,
  callbacks: SigmaTimelineDockCallbacksEx,
  initialState?: SigmaTimelineDockStateEx,
): SigmaTimelineDockHandleEx {
  const root = makeEl('section', 'sigma-timeline-dock-wrap');
  root.dataset.testid = 'sigma-timeline-dock';
  root.setAttribute('aria-label', 'Sigma 3-Clock Timeline Dock and CoW Branch Switcher');

  // --------------------------------------------------------------------------
  // 1. Non-Destructive Mid-Session Switch Resolution Banner (hidden at rest)
  // --------------------------------------------------------------------------
  const banner = makeEl('div', 'sigma-switch-banner');
  banner.dataset.testid = 'sigma-mid-session-switch-banner';
  banner.setAttribute('role', 'alert');
  banner.setAttribute('aria-live', 'polite');
  banner.hidden = true;

  const bannerIcon = makeEl('span', 'sigma-switch-banner-tag', 'KV GUARD');
  const bannerText = makeEl('span', 'sigma-switch-banner-text', '');
  const bannerActions = makeEl('div', 'sigma-switch-banner-actions');

  const btnResolveFork = makeEl('button', 'sigma-switch-btn sigma-switch-btn--primary', 'CoW Fork');
  btnResolveFork.type = 'button';
  btnResolveFork.dataset.testid = 'sigma-switch-resolve-cow-fork';
  btnResolveFork.dataset.resolution = 'cow_fork';

  const btnResolveReset = makeEl('button', 'sigma-switch-btn', 'Clean Reset');
  btnResolveReset.type = 'button';
  btnResolveReset.dataset.testid = 'sigma-switch-resolve-clean-reset';
  btnResolveReset.dataset.resolution = 'clean_reset';

  const btnResolveReplay = makeEl('button', 'sigma-switch-btn', 'Replay');
  btnResolveReplay.type = 'button';
  btnResolveReplay.dataset.testid = 'sigma-switch-resolve-replay';
  btnResolveReplay.dataset.resolution = 'deterministic_replay';

  const btnDismissBanner = makeEl('button', 'sigma-switch-dismiss', '×');
  btnDismissBanner.type = 'button';
  btnDismissBanner.dataset.testid = 'sigma-switch-dismiss';
  btnDismissBanner.setAttribute('aria-label', 'Dismiss mid-session switch notice');

  bannerActions.append(btnResolveFork, btnResolveReset, btnResolveReplay, btnDismissBanner);
  banner.append(bannerIcon, bannerText, bannerActions);

  // --------------------------------------------------------------------------
  // 2. Main Compact Single-Row Dock (`<= 48px` height)
  // --------------------------------------------------------------------------
  const bar = makeEl('div', 'sigma-timeline-dock');
  bar.setAttribute('role', 'region');
  bar.setAttribute('aria-label', '3-Clock timeline controls and Copy-on-Write branches');

  // ---- Clock 1: Window / Round ----
  const clock1 = makeEl('div', 'sigma-clock-group sigma-clock-window');
  const winLabel = makeEl('span', 'sigma-clock-label', 'Win');
  winLabel.dataset.testid = 'sigma-clock-window-label';
  const winSlider = makeEl('input', 'sigma-dock-slider sigma-dock-slider--win');
  winSlider.type = 'range';
  winSlider.min = '0';
  winSlider.max = '0';
  winSlider.step = '1';
  winSlider.value = '0';
  winSlider.dataset.testid = 'sigma-clock-window-slider';
  winSlider.setAttribute('aria-label', 'Window or speculative round index');
  const winVal = makeEl('span', 'sigma-clock-val', 'W0/0');
  winVal.dataset.testid = 'sigma-clock-window-value';
  clock1.append(winLabel, winSlider, winVal);

  const sep1 = makeEl('span', 'sigma-dock-sep');
  sep1.setAttribute('aria-hidden', 'true');

  // ---- Clock 2: Step + Play / Step Actions ----
  const clock2 = makeEl('div', 'sigma-clock-group sigma-clock-step');
  const transport = makeEl('div', 'sigma-dock-transport');

  const btnStepBack = makeEl('button', 'sigma-dock-btn sigma-dock-btn--icon', '<');
  btnStepBack.type = 'button';
  btnStepBack.dataset.testid = 'sigma-dock-step-back';
  btnStepBack.setAttribute('aria-label', 'Step backward');
  btnStepBack.title = 'Step backward';

  const btnPlayOrStep = makeEl('button', 'sigma-dock-btn sigma-dock-btn--accent', 'Step');
  btnPlayOrStep.type = 'button';
  btnPlayOrStep.dataset.testid = 'sigma-dock-play-step';
  btnPlayOrStep.setAttribute('aria-label', 'Play or advance one step');
  btnPlayOrStep.title = 'Advance or toggle playback';

  const btnStepFwd = makeEl('button', 'sigma-dock-btn sigma-dock-btn--icon', '>');
  btnStepFwd.type = 'button';
  btnStepFwd.dataset.testid = 'sigma-dock-step-forward';
  btnStepFwd.setAttribute('aria-label', 'Step forward');
  btnStepFwd.title = 'Step forward';

  const btnLoop = makeEl('button', 'sigma-dock-btn sigma-dock-btn--loop', 'Loop');
  btnLoop.type = 'button';
  btnLoop.dataset.testid = 'sigma-dock-loop-toggle';
  btnLoop.setAttribute('aria-label', 'Loop playback at end of trajectory');
  btnLoop.setAttribute('aria-pressed', 'false');
  btnLoop.title = 'Opt-in loop playback (1.5s dwell at end before wrap)';
  btnLoop.hidden = !callbacks.onToggleLoop;

  transport.append(btnStepBack, btnPlayOrStep, btnStepFwd, btnLoop);

  const stepLabel = makeEl('span', 'sigma-clock-label', 'Step');
  stepLabel.dataset.testid = 'sigma-clock-step-label';
  const stepSlider = makeEl('input', 'sigma-dock-slider sigma-dock-slider--step');
  stepSlider.type = 'range';
  stepSlider.min = '0';
  stepSlider.max = '0';
  stepSlider.step = '1';
  stepSlider.value = '0';
  stepSlider.dataset.testid = 'sigma-clock-step-slider';
  stepSlider.setAttribute('aria-label', 'Denoising or Monte Carlo step index');
  const stepVal = makeEl('span', 'sigma-clock-val', 'S0/0 · g=0.00');
  stepVal.dataset.testid = 'sigma-clock-step-value';

  clock2.append(transport, stepLabel, stepSlider, stepVal);

  const sep2 = makeEl('span', 'sigma-dock-sep');
  sep2.setAttribute('aria-hidden', 'true');

  // ---- Clock 3: Committed Prefix T_curr (T_hist = T_curr - k_pend) ----
  const clock3 = makeEl('div', 'sigma-clock-group sigma-clock-prefix');
  clock3.dataset.testid = 'sigma-clock-prefix';

  const prefixLabel = makeEl('span', 'sigma-clock-label', 'Prefix');
  const prefixTrack = makeEl('div', 'sigma-prefix-track');
  prefixTrack.setAttribute('aria-hidden', 'true');
  const prefixHistFill = makeEl('div', 'sigma-prefix-hist');
  const prefixPendFill = makeEl('div', 'sigma-prefix-pend');
  prefixTrack.append(prefixHistFill, prefixPendFill);

  const prefixVal = makeEl('span', 'sigma-clock-val sigma-clock-val--prefix', 'T_curr 0 · T_hist 0 / 128');
  prefixVal.dataset.testid = 'sigma-clock-prefix-value';

  clock3.append(prefixLabel, prefixTrack, prefixVal);

  const sep3 = makeEl('span', 'sigma-dock-sep');
  sep3.setAttribute('aria-hidden', 'true');

  // ---- A-73 Fork & Compare CoW Branch Pill (fixed pool <= 3 branches) ----
  const branchGroup = makeEl('div', 'sigma-branch-group');
  branchGroup.dataset.testid = 'sigma-cow-branch-group';

  const branchListEl = makeEl('div', 'sigma-branch-pills');
  branchListEl.setAttribute('role', 'group');
  branchListEl.setAttribute('aria-label', 'Copy-on-Write session branches');

  const branchSlots: BranchPillSlot[] = [];
  for (let i = 0; i < MAX_SIGMA_BRANCHES; i += 1) {
    const wrap = makeEl('div', 'sigma-branch-slot');
    wrap.hidden = true;

    const selectBtn = makeEl('button', 'sigma-branch-pill');
    selectBtn.type = 'button';
    selectBtn.dataset.testid = `sigma-branch-pill-${i}`;

    const faultDot = makeEl('span', 'sigma-branch-fault-dot');
    faultDot.setAttribute('aria-hidden', 'true');
    faultDot.hidden = true;

    const nameEl = makeEl('span', 'sigma-branch-name', '');
    const metaEl = makeEl('span', 'sigma-branch-meta', '');
    selectBtn.append(faultDot, nameEl, metaEl);

    const evictBtn = makeEl('button', 'sigma-branch-evict', '×');
    evictBtn.type = 'button';
    evictBtn.dataset.testid = `sigma-branch-evict-${i}`;
    evictBtn.setAttribute('aria-label', `Evict branch ${i + 1}`);
    evictBtn.hidden = true;

    wrap.append(selectBtn, evictBtn);
    branchListEl.appendChild(wrap);

    const slot: BranchPillSlot = {
      wrap,
      selectBtn,
      faultDot,
      nameEl,
      metaEl,
      evictBtn,
      branchId: '',
    };
    branchSlots.push(slot);
  }

  const btnFork = makeEl('button', 'sigma-dock-btn sigma-dock-btn--fork', 'CoW Fork');
  btnFork.type = 'button';
  btnFork.dataset.testid = 'sigma-dock-fork-btn';
  btnFork.title = 'Create isolated Copy-on-Write CRN branch (max 3)';

  const btnReset = makeEl('button', 'sigma-dock-btn sigma-dock-btn--reset', 'Reset');
  btnReset.type = 'button';
  btnReset.dataset.testid = 'sigma-dock-reset-btn';
  btnReset.title = 'Clean reset active session';

  const ramPill = makeEl('span', 'sigma-dock-ram-pill', '0.0/12 MiB');
  ramPill.dataset.testid = 'sigma-dock-ram-pill';

  branchGroup.append(branchListEl, btnFork, btnReset, ramPill);

  bar.append(clock1, sep1, clock2, sep2, clock3, sep3, branchGroup);
  root.append(banner, bar);
  host.appendChild(root);

  // --------------------------------------------------------------------------
  // 3. Internal Interactive State (Drag Protection & Local Banner Hook)
  // --------------------------------------------------------------------------
  let lastState: SigmaTimelineDockStateEx | null = null;
  let isDraggingWindow = false;
  let isDraggingStep = false;
  let localBannerNotice: string | null = null;
  let localBannerResolver: ((resolution: SigmaConfigSwitchResolution) => void) | null = null;
  let dismissedStateNotice: string | null = null;
  let destroyed = false;

  function renderBanner(): void {
    const stateNotice =
      lastState?.midSessionGuardNotice &&
      lastState.midSessionGuardNotice.trim().length > 0 &&
      lastState.midSessionGuardNotice !== dismissedStateNotice
        ? lastState.midSessionGuardNotice
        : null;
    const activeNotice = localBannerNotice ?? stateNotice;

    if (!activeNotice) {
      banner.hidden = true;
      bannerText.textContent = '';
      return;
    }

    bannerText.textContent = sanitizeUiText(activeNotice);
    const lockMutating = Boolean(lastState?.tourActive || lastState?.modeDRunning);
    const branchCount = lastState?.branches.length ?? 0;
    const maxBranches = lastState?.maxBranches ?? MAX_SIGMA_BRANCHES;
    btnResolveFork.disabled = lockMutating || branchCount >= maxBranches;
    btnResolveReset.disabled = lockMutating;
    btnResolveReplay.disabled = lockMutating;
    banner.hidden = false;
  }

  function handleBannerResolve(resolution: SigmaConfigSwitchResolution): void {
    if (destroyed) return;
    const resolver = localBannerResolver ?? callbacks.onResolveMidSessionSwitch ?? null;
    localBannerNotice = null;
    localBannerResolver = null;
    if (lastState?.midSessionGuardNotice) {
      dismissedStateNotice = lastState.midSessionGuardNotice;
    }
    renderBanner();

    if (resolver) {
      resolver(resolution);
      return;
    }

    // Safe non-destructive fallback if host omitted `onResolveMidSessionSwitch`
    if (resolution === 'cow_fork') {
      callbacks.onForkBranch('Switch Fork');
    } else if (resolution === 'clean_reset') {
      callbacks.onResetSession();
    } else {
      root.dispatchEvent(
        new CustomEvent('sigma:resolve-switch', {
          bubbles: true,
          detail: { resolution },
        }),
      );
    }
  }

  // --------------------------------------------------------------------------
  // 4. Event Listeners (Wired Once — Never Destroyed on Update)
  // --------------------------------------------------------------------------
  const onWinPointerDown = (): void => {
    isDraggingWindow = true;
  };
  const onStepPointerDown = (): void => {
    isDraggingStep = true;
  };
  const onGlobalPointerUp = (): void => {
    if (isDraggingWindow) {
      isDraggingWindow = false;
      if (lastState) syncWindowSliderInPlace(lastState);
    }
    if (isDraggingStep) {
      isDraggingStep = false;
      if (lastState) syncStepSliderInPlace(lastState);
    }
  };

  const onWinInput = (): void => {
    if (destroyed) return;
    const maxW = Math.max(0, lastState?.maxWindowIndex ?? Number.parseInt(winSlider.max, 10) ?? 0);
    const nextIdx = clampInt(Number.parseInt(winSlider.value, 10), 0, maxW);
    const prefix = lastState?.mode === 'C' ? 'R' : 'W';
    winVal.textContent = sanitizeUiText(`${prefix}${nextIdx}/${maxW}`);
    winSlider.setAttribute('aria-valuetext', sanitizeUiText(`${prefix}${nextIdx} of ${maxW}`));
    callbacks.onScrubWindow(nextIdx);
  };

  const onStepInput = (): void => {
    if (destroyed) return;
    const maxS = Math.max(0, lastState?.maxStepIndex ?? Number.parseInt(stepSlider.max, 10) ?? 0);
    const nextIdx = clampInt(Number.parseInt(stepSlider.value, 10), 0, maxS);
    const prefix = lastState?.mode === 'D' ? 'MC' : 'S';
    const gText = lastState ? formatSigmaFixed(lastState.gamma, 2, '0.00') : '0.00';
    stepVal.textContent = sanitizeUiText(`${prefix}${nextIdx}/${maxS} · g=${gText}`);
    stepSlider.setAttribute('aria-valuetext', sanitizeUiText(`${prefix}${nextIdx} of ${maxS}`));
    callbacks.onScrubStep(nextIdx);
  };

  const onStepBackClick = (): void => {
    if (!destroyed) callbacks.onStepBack();
  };
  const onStepFwdClick = (): void => {
    if (!destroyed) callbacks.onStepForward();
  };
  const onPlayOrStepClick = (): void => {
    if (destroyed) return;
    if (callbacks.onTogglePlay) {
      callbacks.onTogglePlay();
    } else {
      callbacks.onStepForward();
    }
  };
  const onLoopClick = (): void => {
    if (destroyed || !callbacks.onToggleLoop) return;
    callbacks.onToggleLoop(!Boolean(lastState?.loop));
  };
  const onForkClick = (): void => {
    if (!destroyed) callbacks.onForkBranch();
  };
  const onResetClick = (): void => {
    if (!destroyed) callbacks.onResetSession();
  };

  const onResolveForkClick = (): void => handleBannerResolve('cow_fork');
  const onResolveResetClick = (): void => handleBannerResolve('clean_reset');
  const onResolveReplayClick = (): void => handleBannerResolve('deterministic_replay');
  const onDismissBannerClick = (): void => {
    localBannerNotice = null;
    localBannerResolver = null;
    if (lastState?.midSessionGuardNotice) {
      dismissedStateNotice = lastState.midSessionGuardNotice;
    }
    renderBanner();
    callbacks.onDismissMidSessionSwitch?.();
  };

  winSlider.addEventListener('pointerdown', onWinPointerDown);
  winSlider.addEventListener('input', onWinInput);
  winSlider.addEventListener('change', onGlobalPointerUp);
  winSlider.addEventListener('blur', onGlobalPointerUp);
  stepSlider.addEventListener('pointerdown', onStepPointerDown);
  stepSlider.addEventListener('input', onStepInput);
  stepSlider.addEventListener('change', onGlobalPointerUp);
  stepSlider.addEventListener('blur', onGlobalPointerUp);
  btnStepBack.addEventListener('click', onStepBackClick);
  btnPlayOrStep.addEventListener('click', onPlayOrStepClick);
  btnStepFwd.addEventListener('click', onStepFwdClick);
  btnLoop.addEventListener('click', onLoopClick);
  btnFork.addEventListener('click', onForkClick);
  btnReset.addEventListener('click', onResetClick);
  btnResolveFork.addEventListener('click', onResolveForkClick);
  btnResolveReset.addEventListener('click', onResolveResetClick);
  btnResolveReplay.addEventListener('click', onResolveReplayClick);
  btnDismissBanner.addEventListener('click', onDismissBannerClick);

  if (typeof window !== 'undefined') {
    window.addEventListener('pointerup', onGlobalPointerUp);
    window.addEventListener('pointercancel', onGlobalPointerUp);
  }

  const branchListeners: Array<() => void> = [];
  for (let i = 0; i < branchSlots.length; i += 1) {
    const slot = branchSlots[i]!;
    const onSelect = (): void => {
      if (!destroyed && slot.branchId.length > 0) {
        callbacks.onSwitchBranch(slot.branchId);
      }
    };
    const onEvict = (ev: MouseEvent): void => {
      ev.stopPropagation();
      if (!destroyed && slot.branchId.length > 0) {
        callbacks.onEvictBranch(slot.branchId);
      }
    };
    slot.selectBtn.addEventListener('click', onSelect);
    slot.evictBtn.addEventListener('click', onEvict);
    branchListeners.push(() => {
      slot.selectBtn.removeEventListener('click', onSelect);
      slot.evictBtn.removeEventListener('click', onEvict);
    });
  }

  // --------------------------------------------------------------------------
  // 5. In-Place Update Logic (Zero `<input>` Recreation)
  // --------------------------------------------------------------------------
  function syncWindowSliderInPlace(state: SigmaTimelineDockStateEx): void {
    const maxW = Math.max(0, clampInt(state.maxWindowIndex, 0, 10_000));
    const curW = clampInt(state.windowIndex, 0, maxW);
    const isSpec = state.mode === 'C';
    const labelStr = isSpec ? 'Rnd' : 'Win';
    const prefix = isSpec ? 'R' : 'W';

    if (winLabel.textContent !== labelStr) {
      winLabel.textContent = labelStr;
    }
    const maxStr = String(maxW);
    if (winSlider.max !== maxStr) {
      winSlider.max = maxStr;
    }
    if (!isDraggingWindow && winSlider.value !== String(curW)) {
      winSlider.value = String(curW);
    }
    winSlider.disabled =
      state.tourActive ||
      state.modeDRunning ||
      Boolean(state.steppingRunning) ||
      state.mode === 'D' ||
      state.mode === 'B' ||
      maxW === 0;
    const text = sanitizeUiText(`${prefix}${curW}/${maxW}`);
    if (winVal.textContent !== text) {
      winVal.textContent = text;
    }
    winSlider.setAttribute('aria-valuetext', sanitizeUiText(`${labelStr} ${curW} of ${maxW}`));
  }

  function syncStepSliderInPlace(state: SigmaTimelineDockStateEx): void {
    const maxS = Math.max(0, clampInt(state.maxStepIndex, 0, 10_000));
    const curS = clampInt(state.stepIndex, 0, maxS);
    const isModeD = state.mode === 'D';
    const labelStr = isModeD ? 'MC' : 'Step';
    const prefix = isModeD ? 'MC' : 'S';

    if (stepLabel.textContent !== labelStr) {
      stepLabel.textContent = labelStr;
    }
    const maxStr = String(maxS);
    if (stepSlider.max !== maxStr) {
      stepSlider.max = maxStr;
    }
    if (!isDraggingStep && stepSlider.value !== String(curS)) {
      stepSlider.value = String(curS);
    }
    const stepping = Boolean(state.steppingRunning);
    stepSlider.disabled = state.tourActive || state.modeDRunning || stepping || maxS === 0;

    const gammaStr = formatSigmaFixed(state.gamma, 2, '0.00');
    const label = isModeD ? 'MC' + (curS + 1) + '/' + (maxS + 1)
      : state.terminal ? 'MAP' : prefix + curS + '/' + maxS;
    const text = sanitizeUiText(label + ' · g=' + gammaStr);
    if (stepVal.textContent !== text) {
      stepVal.textContent = text;
    }
    stepSlider.setAttribute(
      'aria-valuetext',
      sanitizeUiText(`${labelStr} ${isModeD ? curS+1 : curS} of ${isModeD ? maxS+1 : maxS}, gamma ${gammaStr}`),
    );

    const locked = state.tourActive || state.modeDRunning;
    const maxW = Math.max(0, clampInt(state.maxWindowIndex, 0, 10_000));
    const curW = clampInt(state.windowIndex, 0, maxW);
    btnStepBack.disabled =
      locked || stepping || (curS <= 0 && (isModeD || state.mode === 'B' || curW <= 0));
    const full = state.atCapacity && curS === maxS && curW === maxW;
    btnStepFwd.disabled = locked || stepping || Boolean(full);
    btnStepFwd.title = full ? 'Capacity reached. Inspect history or reset to continue.' : 'Step forward';
    btnStepFwd.setAttribute('aria-label', btnStepFwd.title);

    const hasPlayableHistory =
      maxS > 0 ||
      (state.mode === 'C' && maxW > 0) ||
      ((state.mode === 'A' || state.mode === 'A_prime') && maxW > 1);
    const atTip =
      isModeD || state.mode === 'B'
        ? curS >= maxS
        : state.mode === 'C'
          ? curW >= maxW
          : curW >= maxW && curS >= maxS;

    btnPlayOrStep.disabled = callbacks.onTogglePlay
      ? locked || (!stepping && !state.isPlaying && !hasPlayableHistory)
      : locked || stepping || Boolean(full);

    const playLabel = callbacks.onTogglePlay
      ? stepping || state.isPlaying
        ? 'Pause'
        : atTip && hasPlayableHistory
          ? '▶ Replay'
          : '▶ Play'
      : 'Step';
    if (btnPlayOrStep.textContent !== playLabel) {
      btnPlayOrStep.textContent = playLabel;
    }
    const activePlay = Boolean(state.isPlaying || stepping);
    btnPlayOrStep.classList.toggle('is-playing', activePlay);
    btnPlayOrStep.setAttribute('aria-pressed', activePlay ? 'true' : 'false');
    btnPlayOrStep.title = callbacks.onTogglePlay
      ? stepping
        ? 'Cancel cooperative denoising step'
        : state.isPlaying
          ? 'Pause trajectory replay'
          : atTip && hasPlayableHistory
            ? 'Replay recorded trajectory from start'
            : 'Play recorded trajectory forward'
      : 'Advance one step';
    btnPlayOrStep.setAttribute('aria-label', btnPlayOrStep.title);

    if (callbacks.onToggleLoop) {
      const loopOn = Boolean(state.loop);
      btnLoop.hidden = false;
      btnLoop.disabled = locked;
      btnLoop.classList.toggle('is-active', loopOn);
      btnLoop.setAttribute('aria-pressed', loopOn ? 'true' : 'false');
    }
  }

  function syncPrefixInPlace(state: SigmaTimelineDockStateEx): void {
    const maxCtx = Math.max(1, clampInt(state.maxVizContextLen, 1, 65_536));
    const tCurr = Math.max(0, state.committedLen);
    const kPend = state.kPend;
    const tHist = clampInt(
      Math.min(state.kvMaterializedLen, Math.max(0, tCurr - kPend)),
      0,
      tCurr,
    );

    const histPct = Math.min(100, (tHist / maxCtx) * 100);
    const pendPct = Math.min(100 - histPct, (Math.max(0, tCurr - tHist) / maxCtx) * 100);

    prefixHistFill.style.width = `${histPct.toFixed(1)}%`;
    prefixPendFill.style.width = `${pendPct.toFixed(1)}%`;
    prefixPendFill.hidden = pendPct <= 0.01;

    const labelText =
      kPend > 0
        ? `T_curr ${tCurr} · T_hist ${tHist} (k_pend=${kPend})`
        : `T_curr ${tCurr} · T_hist ${tHist} / ${maxCtx}`;
    const safeLabel = sanitizeUiText(labelText + (tCurr > maxCtx ? ' · truncated visual history' : ''));
    if (prefixVal.textContent !== safeLabel) {
      prefixVal.textContent = safeLabel;
    }
    clock3.title = sanitizeUiText(
      `Committed prefix T_curr = ${tCurr}, materialized KV T_hist = T_curr - k_pend = ${tHist} (k_pend = ${kPend}), viz horizon = ${maxCtx}`,
    );
  }

  function syncBranchesInPlace(state: SigmaTimelineDockStateEx): void {
    const branches = state.branches;
    const maxBranches = clampInt(state.maxBranches, 1, MAX_SIGMA_BRANCHES);
    const locked = state.tourActive || state.modeDRunning;

    for (let i = 0; i < branchSlots.length; i += 1) {
      const slot = branchSlots[i]!;
      if (i >= branches.length) {
        slot.wrap.hidden = true;
        slot.branchId = '';
        continue;
      }

      const b = branches[i]!;
      slot.branchId = b.branchId;
      slot.wrap.hidden = false;
      slot.wrap.classList.toggle('is-active', b.isActive);
      slot.wrap.classList.toggle('is-fault', b.isFaultBranch);

      slot.selectBtn.classList.toggle('is-active', b.isActive);
      slot.selectBtn.setAttribute('aria-pressed', b.isActive ? 'true' : 'false');
      slot.selectBtn.disabled = locked;
      slot.selectBtn.dataset.branchId = b.branchId;

      slot.faultDot.hidden = !b.isFaultBranch;
      const safeName = sanitizeUiText(b.label || b.branchId);
      if (slot.nameEl.textContent !== safeName) {
        slot.nameEl.textContent = safeName;
      }
      const metaText = sanitizeUiText(
        `${b.modelScale.toUpperCase()}·${formatModeShort(b.mode)}·T${b.committedLen}`,
      );
      if (slot.metaEl.textContent !== metaText) {
        slot.metaEl.textContent = metaText;
      }
      slot.selectBtn.title = sanitizeUiText(
        `${safeName} (${b.modelScale.toUpperCase()}, Mode ${formatModeShort(b.mode)}, T_curr=${b.committedLen}, T_hist=${b.kvMaterializedLen}, k_pend=${b.kPend})${b.isFaultBranch ? ' · Fault Clone' : ''}`,
      );

      // Protect primary / last remaining branch from eviction
      const canEvict = branches.length > 1 && b.parentBranchId !== null && !locked;
      slot.evictBtn.hidden = !canEvict;
      slot.evictBtn.disabled = !canEvict;
      slot.evictBtn.setAttribute('aria-label', sanitizeUiText(`Evict branch ${safeName}`));
    }

    const atCap = branches.length >= maxBranches;
    btnFork.disabled = locked || Boolean(state.steppingRunning) || atCap;
    const forkText = atCap ? `CoW ${branches.length}/${maxBranches}` : `CoW Fork (${branches.length}/${maxBranches})`;
    if (btnFork.textContent !== forkText) {
      btnFork.textContent = forkText;
    }
    btnReset.disabled = locked;

    // Session RAM audit pill (`<= 12.0 MiB`)
    const totalBytes = Number.isFinite(state.memoryAudit.totalBytes)
      ? Math.max(0, state.memoryAudit.totalBytes)
      : 0;
    const ceilingBytes = Number.isFinite(state.memoryAudit.ceilingBytes)
      ? Math.max(1, state.memoryAudit.ceilingBytes)
      : 12_582_912;
    const mibText = sanitizeUiText(
      `${formatMiB(totalBytes, 1).replace(' MiB', '')}/${formatMiB(ceilingBytes, 0)}`,
    );
    if (ramPill.textContent !== mibText) {
      ramPill.textContent = mibText;
    }
    ramPill.dataset.status = state.memoryAudit.within12MiBCeiling ? 'ok' : 'over';
    ramPill.title = sanitizeUiText(
      `Exact Set<ArrayBufferLike> session RAM: ${formatMiB(totalBytes, 2)} (weights ${formatMiB(state.memoryAudit.weightsBytes, 2)}, KV/branches ${formatMiB(state.memoryAudit.kvAndBranchesBytes, 2)}, ceiling ${formatMiB(ceilingBytes, 1)})`,
    );
  }

  function update(state: SigmaTimelineDockStateEx): void {
    if (destroyed) return;
    if (
      state.midSessionGuardNotice === null ||
      state.midSessionGuardNotice !== dismissedStateNotice
    ) {
      dismissedStateNotice = null;
    }
    lastState = state;
    root.dataset.tourActive = state.tourActive ? 'true' : 'false';
    root.dataset.modeDRunning = state.modeDRunning ? 'true' : 'false';
    syncWindowSliderInPlace(state);
    syncStepSliderInPlace(state);
    syncPrefixInPlace(state);
    syncBranchesInPlace(state);
    renderBanner();
  }

  function showMidSessionBanner(
    notice: string,
    onResolve?: (resolution: SigmaConfigSwitchResolution) => void,
  ): void {
    if (destroyed) return;
    localBannerNotice = sanitizeUiText(notice);
    localBannerResolver = onResolve ?? null;
    renderBanner();
  }

  function hideMidSessionBanner(): void {
    localBannerNotice = null;
    localBannerResolver = null;
    if (lastState?.midSessionGuardNotice) {
      dismissedStateNotice = lastState.midSessionGuardNotice;
    }
    renderBanner();
  }

  function getBoundingRect(hostOriginX = 0, hostOriginY = 0): OverlayRect | null {
    if (destroyed || root.hidden) return null;
    const r = root.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    return {
      x0: r.left - hostOriginX,
      y0: r.top - hostOriginY,
      x1: r.right - hostOriginX,
      y1: r.bottom - hostOriginY,
    };
  }

  function destroy(): void {
    if (destroyed) return;
    destroyed = true;
    winSlider.removeEventListener('pointerdown', onWinPointerDown);
    winSlider.removeEventListener('input', onWinInput);
    winSlider.removeEventListener('change', onGlobalPointerUp);
    winSlider.removeEventListener('blur', onGlobalPointerUp);
    stepSlider.removeEventListener('pointerdown', onStepPointerDown);
    stepSlider.removeEventListener('input', onStepInput);
    stepSlider.removeEventListener('change', onGlobalPointerUp);
    stepSlider.removeEventListener('blur', onGlobalPointerUp);
    btnStepBack.removeEventListener('click', onStepBackClick);
    btnPlayOrStep.removeEventListener('click', onPlayOrStepClick);
    btnStepFwd.removeEventListener('click', onStepFwdClick);
    btnLoop.removeEventListener('click', onLoopClick);
    btnFork.removeEventListener('click', onForkClick);
    btnReset.removeEventListener('click', onResetClick);
    btnResolveFork.removeEventListener('click', onResolveForkClick);
    btnResolveReset.removeEventListener('click', onResolveResetClick);
    btnResolveReplay.removeEventListener('click', onResolveReplayClick);
    btnDismissBanner.removeEventListener('click', onDismissBannerClick);
    if (typeof window !== 'undefined') {
      window.removeEventListener('pointerup', onGlobalPointerUp);
      window.removeEventListener('pointercancel', onGlobalPointerUp);
    }
    for (let i = 0; i < branchListeners.length; i += 1) {
      branchListeners[i]!();
    }
    root.remove();
  }

  if (initialState) {
    update(initialState);
  }

  return {
    root,
    update,
    showMidSessionBanner,
    hideMidSessionBanner,
    getBoundingRect,
    destroy,
  };
}

/** Convenience alias matching `mount*` naming conventions across the app shell. */
export const mountSigmaTimelineDock = createSigmaTimelineDock;
