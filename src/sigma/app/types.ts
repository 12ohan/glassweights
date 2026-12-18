/**
 * Frozen `SIGMA4`–`SIGMA7` Browser App Shell, 3-Clock Timeline Dock, Core & Late-Wave Research Drawer,
 * Cooperative Mode D Async Controller, `A-76` Guided Tour Hooks & `window.__sigmaSpatialDebug`
 * E2E Contracts (`src/sigma/app/types.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§9.2, §11.1, §11.2, §11.3, §13.2, §14).
 *
 * Shared frozen contract enabling strictly disjoint parallel implementation across `SIGMA4`–`SIGMA7`:
 *   - `SIGMA4` Slice 4C: frozen app contracts & standalone 4-view visual-gate preview harness
 *   - `SIGMA5` Slice 5A: `src/sigma/app/charts2d.ts` (Native-2D Views 5–7 + paired `A-16` & `A-37`)
 *   - `SIGMA5` Slice 5B: `src/sigma/app/{timelineDock,researchDrawer,spatialOverlay}.ts` (Tier-1 Core)
 *   - `SIGMA5` Slice 5C: `src/sigma/app/{spatialApp,main}.ts`, `src/sigma/app/spatial.css`
 *   - `SIGMA6` Slice 6A: `src/sigma/story/{types,guidedTour,walkthrough}.ts` (`A-76` 20 isolated beats)
 *   - `SIGMA6` Slice 6B: `src/sigma/app/drawerPolish.ts` (Tier-2 Late-Wave Polish, gated behind Visual Gates)
 *   - `SIGMA7` Slice 7B: 6-way MPA wiring (`src/shared/modelRegistry.ts`, `tests/e2e/helpers.ts`, `sigma-smoke.spec.ts`)
 *
 * Locked Engineering & Scientific Guards:
 *   - `#F7F8FA` light editorial drafting-table theme (`SIGMA_APP_THEME = 'light'`), landing on View 1 `macro` (3D).
 *   - Strict `idle-RAF` lifecycle (`rafActive === false` at rest AND WebGL2 idle on Native-2D Views 5–7).
 *   - Content-addressed `RG32F` GPU texture upload deduplication (`atlasUploadCount` / `atlasSkipCount`).
 *   - Strict separation between Lawful Numerical Probes (`lawful_probes`) and crimson Fault Lab (`fault_lab`),
 *     with Tier-2 Late-Wave Polish (`polish`) cleanly gated until `SIGMA6` Qualitative Visual Acceptance.
 *   - Cooperative `4L`-chunk `<= 8 ms`/slice Mode D async runner with monotonic `requestGenId` cancellation.
 *   - Zero edits to `src/render/*`, `src/shared/*`, or `src/scene/*`; zero sibling-app or Nano-core imports;
 *     zero forbidden non-finite or missing-value tokens in any UI string.
 *
 * 100% clean-room original TypeScript — zero runtime npm deps, zero ambient RNG.
 */

import type { CameraPose, CameraSnapshot } from '../../render/camera';
import type { ModelEntryId, ModelEntryMeta } from '../../shared/modelRegistry';
import type { MAX_OVERLAY_CELL_NUM_NODES, OverlayRect } from '../../shared/overlayLayout';
import type { SigmaA68RegKind } from '../fixtures';
import type {
  SigmaFormationZAxisMode,
  SigmaNative2DViewId,
  SigmaPickIdentity,
  SigmaRepresentationStage,
  SigmaSpatialScene,
  SigmaSteeringSubtab,
  SigmaViewId,
} from '../scene/types';
import type {
  SigmaConfigSwitchResolution,
  SigmaFaultBreakerId,
  SigmaInvariantAuditReport,
  SigmaSessionMemoryAudit,
} from '../session';
import { SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL } from '../spec';
import type {
  SigmaBasisMode,
  SigmaExecutionCoord,
  SigmaExecutionPolicy,
  SigmaKvHistBytes,
  SigmaLedgerGroup,
  SigmaMaskKind,
  SigmaMode,
  SigmaModeDProgress,
  SigmaModeDResult,
  SigmaModelScale,
  SigmaSamplerKind,
  SigmaTrajectorySource,
} from '../types';

// Re-export key domain UI types for concise single-source imports across SIGMA4–SIGMA7
export type { SigmaA68RegKind } from '../fixtures';
export type {
  SigmaFormationZAxisMode,
  SigmaNative2DViewId,
  SigmaPickIdentity,
  SigmaRepresentationStage,
  SigmaSpatial3DViewId,
  SigmaSpatialScene,
  SigmaSteeringSubtab,
  SigmaViewId,
} from '../scene/types';

// ============================================================================
// 1. APP THEME, OVERLAY POOL CAPS & PRE-SIGMA7 STANDALONE SWITCHER METADATA
// ============================================================================

/** Light editorial drafting-table theme & canvas background (`Audit §11.1`, `§13.3`). */
export const SIGMA_APP_THEME = 'light' as const;
export const SIGMA_BG_HEX = '#F7F8FA' as const;

/** Hard DOM pool ceiling for zoom-adaptive on-cell numeric readouts (`src/shared/overlayLayout.ts`). */
export const SIGMA_MAX_OVERLAY_CELL_NUM_NODES: typeof MAX_OVERLAY_CELL_NUM_NODES = 64;

/** Hard DOM pool ceiling for exterior sheet row/column axis header pills. */
export const SIGMA_MAX_OVERLAY_AXIS_HEADER_NODES = 24 as const;

/**
 * Forward-compatible switcher entry ID supporting `SIGMA4`–`SIGMA6` standalone preview
 * before `'sigma'` is appended to `src/shared/modelRegistry.ts` in `SIGMA7`.
 */
export type SigmaModelSwitcherEntryId = ModelEntryId | 'sigma';

/**
 * Standalone Sigma model metadata combining concise app-shell metadata (`label`, `path`, `description`)
 * with full `ModelEntryMeta` fields (`title`, `subtitle`, `pathSuffix`, `testId`) so
 * `mountModelSwitcher` renders valid links and titles prior to `SIGMA7` registration.
 */
export interface SigmaStandaloneModelMeta extends Omit<ModelEntryMeta, 'id' | 'testId'> {
  readonly id: 'sigma';
  readonly label: string;
  readonly shortLabel: string;
  readonly path: string;
  readonly description: string;
  readonly title: string;
  readonly subtitle: string;
  readonly pathSuffix: string;
  readonly testId: 'nav-to-sigma';
}

export const SIGMA_STANDALONE_MODEL_META: SigmaStandaloneModelMeta = Object.freeze({
  id: 'sigma',
  label: 'Sigma 3B/8B',
  shortLabel: 'Sigma',
  path: 'sigma/',
  description: 'Weight-tied dual-stream continuous block-diffusion + causal AR',
  title: 'NVIDIA Nemotron-Labs-Sigma 3B/8B',
  subtitle: '26L/34L Dual-Stream · Continuous Diffusion + AR',
  pathSuffix: 'sigma/',
  testId: 'nav-to-sigma',
});

// ============================================================================
// 2. RESEARCH DRAWER TABS (TIER-1 CORE VS. SIGMA6-GATED TIER-2 POLISH)
// ============================================================================

/** Tier-1 Core v1.0 Slim Research Drawer tabs required for `SIGMA5` release (`Audit §11.2`). */
export type SigmaCoreDrawerTabId =
  | 'ledger'
  | 'lawful_probes'
  | 'fault_lab'
  | 'training_cards';

/**
 * Full Slim Collapsible Research Drawer tab union (`Audit §11.2`, Guard #8):
 *   - `'ledger'`         (Tier 1): `S1–S30` Discrepancy, Paper-vs.-HF Divergence & HF-Bug Ledger.
 *   - `'lawful_probes'`  (Tier 1): Lawful Numerical Probes (`A-62`, `N1–N11`, `A-64`, `A-10`, `A-17`, `A-68`),
 *                                  STRICTLY separated from the crimson Fault Lab.
 *   - `'fault_lab'`      (Tier 1): Crimson Fault Lab — 6 iconic boundary breakers + Healthy Oracle + `assertSpecInvariants()`.
 *   - `'training_cards'` (Tier 1): Strictly read-only `A-69` 5-stage freeze matrix & `A-71` acceptance-supervision card.
 *   - `'polish'`         (Tier 2): Late-Wave Drawer Polish — cleanly gated until `SIGMA6` after Views 1–4 pass
 *                                  Qualitative Visual Acceptance Gates!
 */
export type SigmaDrawerTabId = SigmaCoreDrawerTabId | 'polish';

export type SigmaDrawerTier = 'tier1_core' | 'tier2_polish';

export type SigmaDrawerZone =
  | 'neutral'
  | 'lawful_probe'
  | 'crimson_fault_lab'
  | 'readonly_training'
  | 'late_wave_polish';

export interface SigmaDrawerTabDescriptor {
  readonly id: SigmaDrawerTabId;
  readonly label: string;
  readonly shortLabel: string;
  readonly tier: SigmaDrawerTier;
  readonly zone: SigmaDrawerZone;
  readonly gatedUntilMilestone: 'SIGMA5' | 'SIGMA6';
  readonly badge: string;
  readonly description: string;
}

export const SIGMA_DRAWER_TABS: readonly SigmaDrawerTabDescriptor[] = Object.freeze([
  Object.freeze({
    id: 'ledger',
    label: 'S1-S30 Ledger',
    shortLabel: 'Ledger',
    tier: 'tier1_core',
    zone: 'neutral',
    gatedUntilMilestone: 'SIGMA5',
    badge: 'PAPER VS HF',
    description:
      'S1-S30 discrepancy, Paper-vs.-HF behavioral divergence, HF release packaging bugs (Bug A-G), and open switches.',
  }),
  Object.freeze({
    id: 'lawful_probes',
    label: 'Lawful Probes',
    shortLabel: 'Probes',
    tier: 'tier1_core',
    zone: 'lawful_probe',
    gatedUntilMilestone: 'SIGMA5',
    badge: 'LAWFUL PROBE · NOT FAULT LAB',
    description:
      'Precision stratigraphy, N1-N11 numerical cliffs, A-62 2L GB200-TC BF16 tie-flip, A-64 U-repair, A-10 V=1920 tiling, A-17 table, and A-68 packing.',
  }),
  Object.freeze({
    id: 'fault_lab',
    label: 'Fault Lab',
    shortLabel: 'Faults',
    tier: 'tier1_core',
    zone: 'crimson_fault_lab',
    gatedUntilMilestone: 'SIGMA5',
    badge: 'CRIMSON FAULT LAB · ISOLATED',
    description:
      'Six iconic boundary breakers run on isolated fault clones against a Healthy Oracle with 6-way assertSpecInvariants() auditing.',
  }),
  Object.freeze({
    id: 'training_cards',
    label: 'Training Cards',
    shortLabel: 'Training',
    tier: 'tier1_core',
    zone: 'readonly_training',
    gatedUntilMilestone: 'SIGMA5',
    badge: 'READ-ONLY · NO GRADIENTS',
    description:
      'A-69 5-stage freeze & Draft-Modifier-only Mode B AR lock matrix plus A-71 acceptance-supervision spotlight.',
  }),
  Object.freeze({
    id: 'polish',
    label: 'Tier-2 Polish',
    shortLabel: 'Polish',
    tier: 'tier2_polish',
    zone: 'late_wave_polish',
    gatedUntilMilestone: 'SIGMA6',
    badge: 'SIGMA6 GATED · TIER-2 POLISH',
    description:
      'Late-Wave Drawer Polish (A-38, A-35, A-26/27, A-55, A-39, A-22, A-03, A-61) unlocked strictly after Views 1-4 pass Visual Gates.',
  }),
]);

/** Lawful numerical probe module identifiers inside Tier-1 `'lawful_probes'`. */
export type SigmaLawfulProbeId =
  | 'precision_stratigraphy'
  | 'n1_n11_cliffs'
  | 'a62_bf16_tie_flip'
  | 'a64_u_repair'
  | 'a10_tiled_v1920'
  | 'a17_zero_halving'
  | 'a68_sphere_packing';

/** Ordered Tier-2 Late-Wave Polish item IDs promoted strictly in `SIGMA6` (`Audit §11.2`, `C-7`). */
export type SigmaDrawerPolishItemId =
  | 'a38_sign_flip_plane'
  | 'a35_u_shift_probe'
  | 'a26_a27_phase0_table'
  | 'a55_mode_c_audit'
  | 'a39_alpha_gamma1_gauge'
  | 'a22_layer0_zero_init'
  | 'a03_complement_strip'
  | 'a61_xray_precision_tint';

// ============================================================================
// 3. UNIFIED APP SHELL STATE (`SigmaAppState`) & VIEW-SPECIFIC CONTROL UNIONS
// ============================================================================

/** View 5 (`masks`) layer-focus / Layer-`N_L` pruning display selector. */
export type SigmaMasksLayerMode = 'focus' | 'layer_nl_pruned' | 'layer_nl_eager';

/** Mode A / A' interactive denoising step presets (`4` default for instant cold boot; `> 8` uses `4L` cooperative chunking). */
export type SigmaModeANumStepsPreset = 4 | 8 | 16 | 32 | 40;

/** View 3 (`steering`) CRN sampler trajectory step presets (`6` default; `16 / 32` for extended inspection). */
export type SigmaSteeringCrnStepsPreset = 6 | 16 | 32;

/** Supported Mode D single-block `M5` candidate token lengths (`C-3`: `8` default). */
export type SigmaModeDCandidateLen = 8 | 16 | 32;

/** Mode D self-conditioning pass multiplier (`C-3`: `2` default -> 264 contractions vs. `1` -> 128). */
export type SigmaModeDKappaFb = 1 | 2;

/** View 7 (`mode_d`) roofline & telemetry scale selector (`'mini'` vs. `T <= 65,536` Spec-Scale Mirror). */
export type SigmaModeDScaleMode = 'mini' | 'prod_65k';

/**
 * Canonical unified browser application state for Sigma (`SIGMA4`–`SIGMA7`).
 * Locked defaults:
 *   - `activeView: 'macro'` (View 1 3D landing view)
 *   - `modelScale: '3b'` (`C1`, 26L)
 *   - `mode: 'A'` (continuous blockwise diffusion)
 *   - `policy: SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL` (`C-2`)
 *   - `specKvBHistBytes: 2` (`C-5`, BF16 persistent KV)
 *   - `modeDLCand: 8`, `modeDKappaFb: 2` (`C-3`)
 *   - `drawerOpen: false` (slim drawer closed by default)
 */
export interface SigmaAppState {
  readonly activeView: SigmaViewId;
  readonly modelScale: SigmaModelScale;
  readonly mode: SigmaMode;
  readonly policy: SigmaExecutionPolicy;
  readonly representationStage: SigmaRepresentationStage;
  readonly representationBasisMode: SigmaBasisMode;
  readonly representationShowA11: boolean;
  readonly representationA68Reg: SigmaA68RegKind;
  readonly steeringSubtab: SigmaSteeringSubtab;
  readonly steeringW: number;
  readonly steeringTau: number;
  readonly steeringSampler: SigmaSamplerKind;
  readonly formationAxis: SigmaFormationZAxisMode;
  readonly commitStrideS: number;
  readonly formationSource: SigmaTrajectorySource;
  readonly masksKind: SigmaMaskKind;
  readonly masksLayerMode: SigmaMasksLayerMode;
  readonly specKvBHistBytes: SigmaKvHistBytes;
  readonly modeDLCand: SigmaModeDCandidateLen;
  readonly modeDKappaFb: SigmaModeDKappaFb;
  readonly modeDScale: SigmaModeDScaleMode;
  readonly modeDRunning: boolean;
  readonly modeDRequestGenId: number;
  readonly drawerOpen: boolean;
  readonly drawerTab: SigmaDrawerTabId;
  readonly tourActive: boolean;
  readonly tourBeatIndex: number;
  readonly activeBranchId: string;
  readonly hoverPick: SigmaPickIdentity | null;
  readonly selectedPick: SigmaPickIdentity | null;
}

/** Construct a fresh frozen default `SigmaAppState` satisfying `C-1`–`C-5` & §11.1–§11.2. */
export function createDefaultSigmaAppState(activeBranchId = 'branch_0'): SigmaAppState {
  return Object.freeze({
    activeView: 'macro',
    modelScale: '3b',
    mode: 'A',
    policy: SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
    representationStage: 'readout',
    representationBasisMode: 'trajectory',
    representationShowA11: false,
    representationA68Reg: 'ms_susreg',
    steeringSubtab: 'cfg',
    steeringW: 2.0,
    steeringTau: 0.75,
    steeringSampler: 'U2_ddim',
    formationAxis: 'trajectory',
    commitStrideS: 4,
    formationSource: 'ExactMiniature',
    masksKind: 'M3',
    masksLayerMode: 'layer_nl_pruned',
    specKvBHistBytes: 2,
    modeDLCand: 8,
    modeDKappaFb: 2,
    modeDScale: 'mini',
    modeDRunning: false,
    modeDRequestGenId: 0,
    drawerOpen: false,
    drawerTab: 'ledger',
    tourActive: false,
    tourBeatIndex: 0,
    activeBranchId,
    hoverPick: null,
    selectedPick: null,
  });
}

export const DEFAULT_SIGMA_APP_STATE: SigmaAppState = createDefaultSigmaAppState('branch_0');

// ============================================================================
// 4. IDLE-RAF SCHEDULER & CONTENT-ADDRESSED RG32F ATLAS UPLOAD TRACKER
// ============================================================================

export interface SigmaIdleRafSchedulerOptions {
  readonly onFrame: (nowMs: number, dtMs: number) => void;
  readonly requestFrameFn?: (callback: (nowMs: number) => void) => number;
  readonly cancelFrameFn?: (handle: number) => void;
}

/**
 * Pure Node-testable idle-RAF scheduler guaranteeing `isActive() === false` at rest
 * and immediately halting WebGL2 frames on Native-2D Views 5–7 (`Audit §9.2 #4`).
 */
export interface SigmaIdleRafScheduler {
  isActive(): boolean;
  getContinuousReasons(): readonly string[];
  requestFrame(): void;
  setContinuousReason(reason: string, active: boolean): void;
  dispose(): void;
}

/**
 * Pure Node-testable content-addressed `RG32F` GPU texture upload deduplicator:
 * increments `uploadCount` and returns `true` ONLY when `atlasKey !== null` and
 * `atlasKey !== lastAtlasKey`; otherwise increments `skipCount` on matching keys.
 */
export interface SigmaAtlasUploadTracker {
  getLastAtlasKey(): string | null;
  getUploadCount(): number;
  getSkipCount(): number;
  shouldUpload(atlasKey: string | null): boolean;
  reset(): void;
}

// ============================================================================
// 5. POOLED 3D-TO-2D OVERLAY & NATIVE-2D INSTRUMENT CONTRACTS (SLICE 5A / 5B)
// ============================================================================

/** Screen-space exclusion / occupied rectangle compatible with `src/shared/overlayLayout.ts`. */
export type SigmaOverlayRect = OverlayRect;

export interface SigmaSpatialOverlayOptions {
  /** Hard node cap for on-cell numbers (defaults to `64`, clamped strictly into `[0, 64]`). */
  readonly maxCellNumNodes?: number;
  /** Hard node cap for exterior axis headers (defaults to `24`, clamped strictly into `[0, 24]`). */
  readonly maxAxisHeaderNodes?: number;
  /** Default popover collision footprint width in CSS px (default `296`). */
  readonly popoverWidthPx?: number;
  /** Default popover collision footprint height in CSS px (default `124`). */
  readonly popoverHeightPx?: number;
}

export interface SigmaSpatialOverlayUpdateInput {
  readonly scene: SigmaSpatialScene;
  readonly snapshot: CameraSnapshot;
  readonly hoveredPick?: SigmaPickIdentity | null;
  readonly selectedPick?: SigmaPickIdentity | null;
  readonly topInsetPx?: number;
  readonly bottomInsetPx?: number;
  readonly avoidRects?: readonly SigmaOverlayRect[];
  /** Toggles zoom-adaptive on-cell numbers (default `true`; still capped `<= 64`). */
  readonly showCellNumbers?: boolean;
}

export interface SigmaSpatialOverlayStats {
  readonly renderedCellNumNodes: number;
  readonly renderedAxisHeaderNodes: number;
  readonly renderedAnchorPills: number;
  readonly renderedCalipers: number;
  readonly popoverVisible: boolean;
  readonly poolCellNumCapacity: number;
}

export interface SigmaSpatialOverlayHandle {
  /** Re-projects pooled DOM/SVG overlay nodes with zero `createElement` calls after mount. */
  update(input: SigmaSpatialOverlayUpdateInput): SigmaSpatialOverlayStats;
  getStats(): SigmaSpatialOverlayStats;
  clear(): void;
  dispose(): void;
}

/** Native-2D instrument surface identifiers (Views 5–7 + View 3 paired 2D panels). */
export type SigmaCharts2DSurfaceKind =
  | SigmaNative2DViewId
  | 'steering_coplanar_disk'
  | 'steering_unit_power';

export interface SigmaNative2DViewHandle {
  readonly root: HTMLElement;
  render(state: SigmaAppState, activeScene: SigmaSpatialScene | null): void;
  clear(): void;
  destroy(): void;
}

// ============================================================================
// 6. MINIMALIST 3-CLOCK TIMELINE DOCK (`A-72`) & FORK-AND-COMPARE (`A-73`)
// ============================================================================

export interface SigmaClockBranchSummary {
  readonly branchId: string;
  readonly label: string;
  readonly parentBranchId: string | null;
  readonly modelScale: SigmaModelScale;
  readonly mode: SigmaMode;
  readonly committedLen: number;
  readonly kvMaterializedLen: number;
  readonly kPend: number;
  readonly windowIndex: number;
  readonly stepIndex: number;
  readonly isFaultBranch: boolean;
  readonly activeFaultId: SigmaFaultBreakerId | null;
  readonly isActive: boolean;
}

/**
 * State contract for the persistent 3-Clock Timeline Dock (`A-72`) and `Fork & Compare` (`A-73`):
 *   - Clock 1: Window / Mode C Round index (`windowIndex`)
 *   - Clock 2: Denoising / MC Draw step index (`stepIndex`, `gamma`)
 *   - Clock 3: Committed prefix length `T_curr` vs. materialized `T_hist = T_curr - k_pend`
 */
export interface SigmaTimelineDockState {
  readonly windowIndex: number;
  readonly maxWindowIndex: number;
  readonly stepIndex: number;
  readonly maxStepIndex: number;
  readonly gamma: number;
  readonly committedLen: number;
  readonly kvMaterializedLen: number;
  readonly kPend: number;
  readonly maxVizContextLen: number;
  readonly modelScale: SigmaModelScale;
  readonly mode: SigmaMode;
  readonly activeBranchId: string;
  readonly maxBranches: number;
  readonly branches: readonly SigmaClockBranchSummary[];
  readonly memoryAudit: SigmaSessionMemoryAudit;
  readonly tourActive: boolean;
  readonly modeDRunning: boolean;
  readonly midSessionGuardNotice: string | null;
}

export interface SigmaTimelineDockCallbacks {
  readonly onScrubWindow: (windowIndex: number) => void;
  readonly onScrubStep: (stepIndex: number) => void;
  readonly onStepBack: () => void;
  readonly onStepForward: () => void;
  readonly onForkBranch: (label?: string) => void;
  readonly onSwitchBranch: (branchId: string) => void;
  readonly onEvictBranch: (branchId: string) => void;
  readonly onResetSession: () => void;
}

export interface SigmaTimelineDockHandle {
  readonly root: HTMLElement;
  update(state: SigmaTimelineDockState): void;
  destroy(): void;
}

// ============================================================================
// 7. CORE & LATE-WAVE RESEARCH DRAWER CONTRACTS (`SIGMA5` + `SIGMA6` PLUG-IN)
// ============================================================================

export interface SigmaDrawerPolishContext {
  readonly state: SigmaAppState;
  readonly coord: SigmaExecutionCoord;
  readonly activeScene: SigmaSpatialScene | null;
  readonly onToggleXRayPrecisionTint?: (enabled: boolean) => void;
}

/**
 * Pluggable Tier-2 Late-Wave Drawer Polish renderer registered in `SIGMA6` (`drawerPolish.ts`)
 * ONLY after Views 1–4 pass the `SIGMA4`/`SIGMA5` Qualitative Visual Acceptance Gates (`C-7`).
 */
export interface SigmaDrawerPolishPlugin {
  readonly unlockedInMilestone: 'SIGMA6';
  readonly itemIds: readonly SigmaDrawerPolishItemId[];
  mount(host: HTMLElement, context: SigmaDrawerPolishContext): void;
  update(context: SigmaDrawerPolishContext): void;
  destroy(): void;
}

export interface SigmaResearchDrawerState {
  readonly open: boolean;
  readonly activeTab: SigmaDrawerTabId;
  readonly ledgerGroupFilter: SigmaLedgerGroup | 'all';
  readonly activeLawfulProbe: SigmaLawfulProbeId;
  readonly activeFaultId: SigmaFaultBreakerId | null;
  readonly lastInvariantReport: SigmaInvariantAuditReport | null;
  readonly polishUnlocked: boolean;
  readonly appState: SigmaAppState;
  readonly coord: SigmaExecutionCoord;
}

export interface SigmaResearchDrawerCallbacks {
  readonly onToggleOpen: (open: boolean) => void;
  readonly onSelectTab: (tab: SigmaDrawerTabId) => void;
  readonly onFilterLedgerGroup: (group: SigmaLedgerGroup | 'all') => void;
  readonly onSelectLawfulProbe: (probeId: SigmaLawfulProbeId) => void;
  readonly onRunFaultBreaker: (faultId: SigmaFaultBreakerId) => void;
  readonly onClearFaultComparison: () => void;
  readonly onToggleXRayPrecisionTint?: (enabled: boolean) => void;
}

export interface SigmaResearchDrawerHandle {
  readonly root: HTMLElement;
  update(state: SigmaResearchDrawerState): void;
  registerPolishPlugin(plugin: SigmaDrawerPolishPlugin): void;
  destroy(): void;
}

// ============================================================================
// 8. COOPERATIVE MODE D ASYNC CONTROLLER CONTRACTS (GUARD #6, `<= 8 ms`/SLICE)
// ============================================================================

export interface SigmaModeDAsyncRunRequest {
  readonly lCand?: SigmaModeDCandidateLen;
  readonly kappaFb?: SigmaModeDKappaFb;
  readonly candidateTokenIds?: readonly number[] | Int32Array;
  readonly numReplicates?: number;
  readonly seed?: number;
  readonly drawOrderPermutation?: readonly number[];
  readonly sliceBudgetMs?: number;
}

export interface SigmaModeDAsyncRunOutcome {
  readonly requestGenId: number;
  readonly cancelled: boolean;
  readonly result: SigmaModeDResult | null;
  readonly snapshot: SigmaSpatialDebugSnapshot;
}

export interface SigmaModeDAsyncStatus {
  readonly running: boolean;
  readonly requestGenId: number;
  readonly progress: SigmaModeDProgress | null;
  readonly lastResult: SigmaModeDResult | null;
  readonly lastCancelled: boolean;
  readonly maxSliceMs: number;
}

/**
 * Cooperative `4L`-chunk Mode D async controller enforcing monotonic `requestGenId`
 * cancellation and stale-result suppression across candidate/config/branch switches.
 */
export interface SigmaModeDAsyncController {
  run(request?: SigmaModeDAsyncRunRequest): Promise<SigmaModeDAsyncRunOutcome>;
  cancel(): number;
  getStatus(): SigmaModeDAsyncStatus;
  getRequestGenId(): number;
  isRunning(): boolean;
  dispose(): void;
}

// ============================================================================
// 9. `A-76` GUIDED TOUR HOOKS (`20` ISOLATED BEATS, `5` ACTS — `SIGMA6`)
// ============================================================================

/** Locked beat count for the `A-76` 5-Act Guided Tour (`Audit §11.3`). */
export const SIGMA_TOUR_BEAT_COUNT = 20 as const;

export type SigmaTourActId =
  | 'act1_macro'
  | 'act2_representation'
  | 'act3_steering'
  | 'act4_masks_spec'
  | 'act5_formation_mode_d';

export interface SigmaTourBeatSnapshot {
  readonly beatIndex: number;
  readonly totalBeats: number;
  readonly actId: SigmaTourActId;
  readonly actIndex: number;
  readonly title: string;
  readonly summary: string;
  readonly targetView: SigmaViewId;
  readonly coord: SigmaExecutionCoord | null;
  readonly cameraPose?: CameraPose;
  readonly statePatch?: Partial<SigmaAppState>;
}

/**
 * Pluggable `A-76` Guided Tour hook consumed by `spatialApp.ts` (`SIGMA5`) and backed by the
 * full 20-beat isolated tour controller in `src/sigma/story/guidedTour.ts` (`SIGMA6`).
 * Guarantees byte-for-byte restoration of Free-Explore state on `exit()` and `Escape` deferral.
 */
export interface SigmaGuidedTourHook {
  start(beatIndex?: number): SigmaTourBeatSnapshot;
  goToBeat(beatIndex: number): SigmaTourBeatSnapshot;
  nextBeat(): SigmaTourBeatSnapshot;
  prevBeat(): SigmaTourBeatSnapshot;
  exit(): void;
  isActive(): boolean;
  getBeatIndex(): number;
  getBeatCount(): number;
  getCurrentBeat(): SigmaTourBeatSnapshot | null;
  /** Returns `true` when `Escape` was consumed (e.g. closing an inner popover before exiting tour). */
  handleEscape?(): boolean;
}

// ============================================================================
// 10. `window.__sigmaSpatialDebug` E2E CONTRACT & APP MOUNT HANDLE (`SIGMA4`–`SIGMA7`)
// ============================================================================

/**
 * Clean JSON-serializable state & telemetry snapshot returned by
 * `window.__sigmaSpatialDebug.getSnapshot()`. Directly satisfies `Audit §9.2 #5`
 * (`helpers.ts` `getAppGlErrorCount` / `waitForAppSettled`) and `§13.2` Playwright E2E gates.
 */
export interface SigmaSpatialDebugSnapshot {
  readonly viewId: SigmaViewId;
  readonly viewKind: '3d' | '2d';
  readonly modelScale: SigmaModelScale;
  readonly mode: SigmaMode;
  /** Cumulative WebGL2 `gl.getError()` non-zero error count — MUST be `0`. */
  readonly glErrorCount: number;
  /** Active `requestAnimationFrame` flag — MUST be `false` at rest and on Views 5–7. */
  readonly rafActive: boolean;
  /** Active `RG32F` atlas byte footprint (`0` on Native-2D Views 5–7; `<= 524,288 B` on Views 1–4). */
  readonly atlasByteLength: number;
  /** Cumulative GPU `RG32F` texture upload count (must not grow on identical content keys). */
  readonly atlasUploadCount: number;
  /** Cumulative deduplicated GPU `RG32F` texture upload skip count. */
  readonly atlasSkipCount: number;
  /** Exact `Set<ArrayBufferLike>` session RAM footprint in bytes (`<= 12,582,912 B`). */
  readonly memoryTotalBytes: number;
  /** True iff `memoryTotalBytes <= 12.00 MiB` (`12,582,912 B`). */
  readonly memoryWithin12MiB: boolean;
  /** Active CoW CRN branch count (`1..3`). */
  readonly branchCount: number;
  /** Monotonic cooperative Mode D request generation ID (`Guard #6`). */
  readonly modeDRequestGenId: number;
  /** True while an async cooperative Mode D NELBO run is active. */
  readonly modeDRunning: boolean;
  /** Slim collapsible research drawer open flag (`false` closed by default). */
  readonly drawerOpen: boolean;
  /** Guided tour active flag (`false` in Free-Explore). */
  readonly tourActive: boolean;
  /** Active guided tour beat index (`0..19`). */
  readonly tourBeatIndex: number;
  /** Active immutable 9-axis execution coordinate (`Audit §5.5`). */
  readonly coord: SigmaExecutionCoord;
  /** Optional extended telemetry fields for diagnostics & E2E assertions. */
  readonly atlasKey?: string | null;
  readonly overlayCellNumNodes?: number;
  readonly drawerTab?: SigmaDrawerTabId;
  readonly activeBranchId?: string;
  readonly memoryAudit?: SigmaSessionMemoryAudit;
  readonly isPlaying?: boolean;
  readonly playbackLoop?: boolean;
  readonly modeANumSteps?: SigmaModeANumStepsPreset;
  readonly modeARunning?: boolean;
  readonly steeringCrnSteps?: SigmaSteeringCrnStepsPreset;
}

/**
 * Interactive E2E & diagnostic handle attached to `window.__sigmaSpatialDebug`.
 * Satisfies `SIGMA0_ARCHITECTURE_AUDIT.md` §9.2 `tests/e2e/helpers.ts` contract:
 *   - Top-level `readonly rafActive: boolean` getter (`waitForAppSettled`)
 *   - `getSnapshot(): SigmaSpatialDebugSnapshot` exposing `glErrorCount` (`getAppGlErrorCount`)
 *   - Programmatic view, scale, mode, sub-stage, drawer, Mode D async/cancel, tour & scene controls.
 */
export interface SigmaSpatialDebugHandle {
  /** Top-level live idle-RAF getter required by `tests/e2e/helpers.ts` `waitForAppSettled`. */
  readonly rafActive: boolean;
  getSnapshot(): SigmaSpatialDebugSnapshot;
  setView(viewId: SigmaViewId): SigmaSpatialDebugSnapshot;
  setScale(
    scale: SigmaModelScale,
    resolution?: SigmaConfigSwitchResolution,
  ): SigmaSpatialDebugSnapshot;
  setMode(mode: SigmaMode, resolution?: SigmaConfigSwitchResolution): SigmaSpatialDebugSnapshot;
  setRepresentationStage(stage: SigmaRepresentationStage): SigmaSpatialDebugSnapshot;
  setSteeringSubtab(subtab: SigmaSteeringSubtab): SigmaSpatialDebugSnapshot;
  setFormationAxis(axis: SigmaFormationZAxisMode): SigmaSpatialDebugSnapshot;
  openDrawer(open?: boolean, tab?: SigmaDrawerTabId): SigmaSpatialDebugSnapshot;
  runModeDAsync(options?: SigmaModeDAsyncRunRequest): Promise<SigmaModeDAsyncRunOutcome>;
  cancelModeD(): SigmaSpatialDebugSnapshot;
  startTour(beatIndex?: number): SigmaSpatialDebugSnapshot;
  goToTourBeat(beatIndex: number): SigmaSpatialDebugSnapshot;
  exitTour(): SigmaSpatialDebugSnapshot;
  getActiveScene(): SigmaSpatialScene | null;
}

export interface SigmaAppMountOptions {
  readonly host: HTMLElement;
  /** Normalized Vite `import.meta.env.BASE_URL` (e.g. `'/'` or `'/glassweights/'`). */
  readonly baseUrl?: string;
  readonly initialView?: SigmaViewId;
  readonly initialScale?: SigmaModelScale;
  readonly initialMode?: SigmaMode;
  /** Attach `window.__sigmaSpatialDebug` when `window` is available (default `true`). */
  readonly attachDebugHandle?: boolean;
  /** Optional `SIGMA6` `A-76` Guided Tour hook injected into the app shell. */
  readonly tourHook?: SigmaGuidedTourHook;
  /** Optional `SIGMA6` Tier-2 Late-Wave Drawer Polish plugin (only after Visual Gates pass). */
  readonly polishPlugin?: SigmaDrawerPolishPlugin;
}

export interface SigmaSpatialAppHandle {
  readonly root?: HTMLElement;
  destroy(): void;
  getState(): SigmaAppState;
  getDebugHandle(): SigmaSpatialDebugHandle;
}

declare global {
  interface Window {
    __sigmaSpatialDebug?: SigmaSpatialDebugHandle;
  }
}
