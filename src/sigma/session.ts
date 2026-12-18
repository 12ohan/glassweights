/**
 * Stateful Headless Session Controller, Bounded Immutable CoW CRN Branching (`<= 3` Branches),
 * Mid-Session Immutability Guards, 6 Iconic Crimson Fault Lab Boundary Breakers + Healthy Oracle,
 * `assertSpecInvariants()` 6-Way Wire-Invariant Auditor & Exact `Set<ArrayBufferLike>` `<= 12 MiB`
 * Session RAM Auditor for NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/session.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§5.2, §5.4, §5.5, §10.4, §11.2, §12, §13.1).
 *
 * Binding architectural invariants:
 *   - 100% clean-room pure TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 *   - Bounded immutable CoW branching (`MAX_SIGMA_BRANCHES = 3`, `KV_TAIL_RAIL_MAX_ENTRIES = 24`, `T_max_viz = 128`).
 *   - Forking a branch performs a true deep copy of all `N_L` KV slabs + cloned CRN seed + frozen metadata
 *     so mutating/stepping any fork NEVER mutates its parent or sibling KV slabs.
 *   - Mid-Session Immutability Guard (`SigmaMidSessionMutationError`): switching `modelScale`, `mode`,
 *     `disableOutputPrior`, `modeCSchedule`, or `trajectorySource` on a branch with populated KV cache
 *     WITHOUT an explicit resolution (`'cow_fork' | 'clean_reset' | 'deterministic_replay'`) ALWAYS throws.
 *   - All 6 Crimson Fault Lab boundary breakers run exclusively on isolated cloned fault branches alongside
 *     a cloned Healthy Oracle, leaving the user's Healthy branch 100% bit-for-bit unmutated.
 *   - Zero literal `Infinity`, `∞`, `NaN`, or `undefined` in any user-facing UI/label/badge/summary string.
 */

import {
  buildSigmaAttentionMask,
  computeExactAttentionPairs,
  computeModeCPairParity,
} from './attention';
import {
  appendKvCacheSlab,
  assembleLayer0Continuous,
  cloneKvCacheSlab,
  createKvCacheSlab,
  embedCleanTokens,
  encodeCleanTokensToKvCache,
  runBackboneForward,
  runModeAPrimeWindow,
  runModeAPrimeWindowCooperative,
  runModeAWindow,
  runModeAWindowCooperative,
  runModeBStep,
  type SigmaModeACooperativeProgress,
  type SigmaModeAPrimeWindowOptions,
  type SigmaModeATraceResult,
  type SigmaModeAWindowOptions,
  type SigmaModeBStepOptions,
  type SigmaModeBStepResult,
} from './forward';
import {
  evaluateModeCScissor,
  runModeCRound,
  type SigmaModeCDrafterMode,
  type SigmaModeCRoundOptions,
  type SigmaModeCRoundResultEx,
  type SigmaModeCRoundSnapshot,
  reconstructLastMaterializedLogits,
  snapshotModeC,
  type SigmaModeCSchedule,
} from './modeC';
import {
  createRequestGenGate,
  runModeDCooperative,
  runModeDSync,
  type SigmaModeDResultEx,
  type SigmaModeDRunOptions,
  type SigmaRequestGenGate,
} from './modeD';
import {
  getDefaultCoResidentSigmaWeights,
} from './parameters';
import {
  createSigmaPrng,
  deriveSigmaSeed,
} from './prng';
import {
  computeHeadLogitsFp32,
  denseReadoutFp64Acc,
  tiledReadoutOnlineFp64Acc,
} from './readout';
import {
  alphaFromGammaFp64,
  buildTimeGrid,
  computeModeDSnrPrimeFp64,
  evalBernsteinDeCasteljauFp64,
  sigmaFromGammaFp64,
  stepSamplerFp64,
} from './schedule';
import {
  createExecutionCoord,
  decodeSigmaToken,
  SIGMA_BOS_TOKEN_ID,
  SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  SIGMA_KV_RAIL_MAX_ENTRIES,
  SIGMA_MAX_COW_BRANCHES,
  SIGMA_MINI_CONFIGS,
  SIGMA_MINI_VOCAB,
  SIGMA_SESSION_RAM_CAP_BYTES,
} from './spec';
import { computeAffineSteering } from './steering';
import type {
  SigmaCancellationToken,
  SigmaCoResidentWeights,
  SigmaExecutionCoord,
  SigmaExecutionPolicy,
  SigmaKvCacheSlab,
  SigmaMode,
  SigmaModeAStepSnapshot,
  SigmaModeBStepSnapshot,
  SigmaModeBTrace,
  SigmaModelScale,
  SigmaTrajectorySource,
  SigmaWeights,
} from './types';

// ============================================================================
// LOCKED SESSION CONSTANTS
// ============================================================================

/** Hard cap on simultaneous immutable CoW CRN branches (`Audit §5.4, §10.4, §11.2`). */
export const MAX_SIGMA_BRANCHES = SIGMA_MAX_COW_BRANCHES;

/** Hard cap on windowed KV tail rail entries (`A-48`, `<= 64 KiB` budget). */
export const KV_TAIL_RAIL_MAX_ENTRIES = SIGMA_KV_RAIL_MAX_ENTRIES;

/** Locked visualization context horizon `T_max_viz = 128` (`Audit §10.4`). */
export const SIGMA_T_MAX_VIZ = 128 as const;

/** Hard byte budget for a branch's windowed 24-entry KV tail rail (`64 KiB`). */
export const SIGMA_KV_TAIL_RAIL_MAX_BYTES = 65_536 as const;

/** Hard browser session RAM ceiling (`12.00 MiB`, `Audit §10.4`). */
export const SIGMA_SESSION_RAM_CEILING_BYTES = SIGMA_SESSION_RAM_CAP_BYTES;

/** Default deterministic session CRN root seed. */
export const SIGMA_DEFAULT_SESSION_CRN_SEED = 0x51640001 as const;

/** Default 4-token clean prompt used by Fault Lab only if the source branch has an empty KV slab. */
const DEFAULT_FAULT_LAB_PROMPT: readonly number[] = Object.freeze([
  SIGMA_BOS_TOKEN_ID,
  6,  // 'the'
  64, // 'model'
  65, // 'token'
]);

const DEFAULT_FAULT_CLEAN_APPEND: readonly number[] = Object.freeze([
  67, // 'stream'
  68, // 'clean'
]);

// ============================================================================
// CORE SESSION, BRANCH, FAULT LAB, INVARIANT & MEMORY AUDIT CONTRACTS
// ============================================================================

/** Identifiers for the 6 iconic Crimson Fault Lab boundary breakers (`Audit §11.2`). */
export type SigmaFaultBreakerId =
  | 'steered_feedback_leak'
  | 'post_expectation_unit_norm'
  | 'm3_prefix_leak_to_u'
  | 'mode_c_kv_over_retain'
  | 'premature_layer_prune'
  | 'stream2_kv_writeback_leak';

/** Identifiers for the 6 mandatory post-step wire invariants (`assertSpecInvariants`). */
export type SigmaInvariantId =
  | 'kv_immutability_and_bounds'
  | 'sphere_and_ball_bounds'
  | 'tiled_readout_1ulp'
  | 'unsteered_self_conditioning'
  | 'mask_pair_parity'
  | 'snr_prime_mode_d_exclusive';

export type SigmaKvTailRailOrigin =
  | 'prompt'
  | 'modeA_commit'
  | 'modeAPrime_commit'
  | 'modeB_ar'
  | 'modeC_accepted'
  | 'modeC_bonus_pending'
  | 'modeC_bonus_materialized';

/** Compact windowed KV tail rail entry (`<= 24` entries per branch, `<= 64 KiB` budget). */
export interface SigmaKvTailRailEntry {
  readonly slotIndex: number;
  readonly tokenId: number;
  readonly tokenText: string;
  readonly sourceMode: SigmaMode;
  readonly origin: SigmaKvTailRailOrigin;
  readonly materialized: boolean;
  readonly kPend: 0 | 1;
  readonly windowIndex: number;
  readonly layerNLKeyNorm: number;
  readonly layerNLValNorm: number;
}

/** Recorded deterministic action enabling `'deterministic_replay'` config switches. */
export type SigmaBranchReplayAction =
  | {
      readonly kind: 'modeA';
      readonly opts: Omit<SigmaSessionModeAOptions, 'branchId'>;
    }
  | {
      readonly kind: 'modeAPrime';
      readonly opts: Omit<SigmaSessionModeAPrimeOptions, 'branchId'>;
    }
  | {
      readonly kind: 'modeB';
      readonly opts: Omit<SigmaSessionModeBOptions, 'branchId'>;
    }
  | {
      readonly kind: 'modeC';
      readonly opts: Omit<SigmaSessionModeCOptions, 'branchId'>;
    }
  | {
      readonly kind: 'modeD';
      readonly opts: Omit<SigmaSessionModeDOptions, 'branchId' | 'cancellation' | 'onProgress'>;
    };

/** Immutable-provenance CoW branch state hosted inside `SigmaSession`. */
export interface SigmaBranchState {
  readonly branchId: string;
  label: string;
  readonly parentBranchId: string | null;
  modelScale: SigmaModelScale;
  mode: SigmaMode;
  policy: SigmaExecutionPolicy;
  trajectorySource: SigmaTrajectorySource;
  kvCache: SigmaKvCacheSlab;
  committedTokens: number[];
  promptTokenIds: number[];
  pendingBonusTokenId: number | null;
  prefixLastLogits: Float32Array | null;
  pendingCleanTokenIds: number[];
  kvTailRail: SigmaKvTailRailEntry[];
  windowIndex: number;
  stepIndex: number;
  crnSeed: number;
  readonly isFaultBranch: boolean;
  readonly activeFaultId: SigmaFaultBreakerId | null;
  readonly createdOrder: number;
  lastCoord: SigmaExecutionCoord;
  lastModeATrace?: SigmaModeATraceResult;
  lastModeBTrace?: SigmaModeBTrace;
  lastModeCRound?: SigmaModeCRoundSnapshot;
  revision?: number;
  lastModeDResult?: SigmaModeDResultEx;
  lastInvariantReport?: SigmaInvariantAuditReport;
  readonly replayLog: SigmaBranchReplayAction[];
}

export interface SigmaSessionOptions {
  readonly weights?: SigmaCoResidentWeights;
  readonly modelScale?: SigmaModelScale;
  readonly mode?: SigmaMode;
  readonly policy?: Partial<SigmaExecutionPolicy>;
  readonly trajectorySource?: SigmaTrajectorySource;
  readonly crnSeed?: number;
  readonly initialLabel?: string;
  readonly initialBranchId?: string;
  readonly promptTokenIds?: ArrayLike<number>;
  readonly kvCapacity?: number;
}

export interface SigmaPrefillPromptOptions {
  readonly branchId?: string;
  readonly resetExisting?: boolean;
}

export interface SigmaForkBranchOverrides {
  readonly branchId?: string;
  readonly modelScale?: SigmaModelScale;
  readonly mode?: SigmaMode;
  readonly policy?: Partial<SigmaExecutionPolicy>;
  readonly trajectorySource?: SigmaTrajectorySource;
  readonly crnSeed?: number;
  readonly isFaultBranch?: boolean;
  readonly activeFaultId?: SigmaFaultBreakerId | null;
  readonly activate?: boolean;
  readonly replaceOldestDerived?: boolean;
}

export interface SigmaConfigSwitchChange {
  readonly modelScale?: SigmaModelScale;
  readonly mode?: SigmaMode;
  readonly disableOutputPrior?: boolean;
  readonly modeCSchedule?: SigmaModeCSchedule;
  readonly modeCDrafter?: SigmaModeCDrafterMode;
  readonly trajectorySource?: SigmaTrajectorySource;
  readonly policy?: Partial<SigmaExecutionPolicy>;
}

export type SigmaConfigSwitchResolution =
  | 'cow_fork'
  | 'clean_reset'
  | 'deterministic_replay';

export interface SigmaConfigSwitchOptions {
  readonly branchId?: string;
  readonly forkLabel?: string;
  readonly replaceOldestDerived?: boolean;
  readonly activate?: boolean;
}

export interface SigmaSessionModeAOptions
  extends Omit<SigmaModeAWindowOptions, 'weights' | 'kvCache' | 'policy' | 'pendingCleanTokenIds' | 'numSteps'> {
  readonly branchId?: string;
  readonly numSteps?: number;
  readonly policy?: Partial<SigmaExecutionPolicy>;
  /** When `true`, leaves committed tokens pending for fused `M4` on the next window (default `false`). */
  readonly deferCommitToNextM4?: boolean;
}

export interface SigmaSessionModeAPrimeOptions
  extends Omit<SigmaModeAPrimeWindowOptions, 'weights' | 'kvCache' | 'policy' | 'pendingCleanTokenIds' | 'numPhases'> {
  readonly branchId?: string;
  readonly numPhases?: number;
  readonly policy?: Partial<SigmaExecutionPolicy>;
  /** When `true`, leaves committed tokens pending for fused `M4` on the next window (default `false`). */
  readonly deferCommitToNextM4?: boolean;
}

export interface SigmaSessionModeBOptions extends SigmaModeBStepOptions {
  readonly branchId?: string;
  readonly tokenId?: number;
}

export interface SigmaSessionModeCOptions
  extends Omit<SigmaModeCRoundOptions, 'weights' | 'kvCache' | 'policy' | 'prefixLastLogits' | 'pendingBonusTokenId'> {
  readonly branchId?: string;
  readonly policy?: Partial<SigmaExecutionPolicy>;
}

export interface SigmaSessionModeDOptions
  extends Omit<SigmaModeDRunOptions, 'weights' | 'kvCache' | 'promptIds' | 'promptTokenIds' | 'policy'> {
  readonly branchId?: string;
  readonly policy?: Partial<SigmaExecutionPolicy>;
}

export interface SigmaSessionModeAStepOutput {
  readonly branch: SigmaBranchState;
  readonly trace: SigmaModeATraceResult;
  readonly invariantReport: SigmaInvariantAuditReport;
}

export interface SigmaSessionModeACooperativeOptions extends SigmaSessionModeAOptions {
  readonly sliceBudgetMs?: number;
  readonly cancellation?: SigmaCancellationToken;
  readonly yieldTurn?: () => Promise<void>;
  readonly onProgress?: (progress: SigmaModeACooperativeProgress) => void;
}

export interface SigmaSessionModeAPrimeCooperativeOptions extends SigmaSessionModeAPrimeOptions {
  readonly sliceBudgetMs?: number;
  readonly cancellation?: SigmaCancellationToken;
  readonly yieldTurn?: () => Promise<void>;
  readonly onProgress?: (progress: SigmaModeACooperativeProgress) => void;
}

export interface SigmaSessionModeACooperativeOutput {
  readonly branch: SigmaBranchState;
  readonly trace: SigmaModeATraceResult | null;
  readonly invariantReport: SigmaInvariantAuditReport | null;
  readonly cancelled: boolean;
  readonly maxSliceMs: number;
  readonly yieldCount: number;
  readonly requestGenId: number;
}

export interface SigmaSessionModeBStepOutput {
  readonly branch: SigmaBranchState;
  readonly step: SigmaModeBStepResult;
  readonly trace: SigmaModeBTrace;
  readonly invariantReport: SigmaInvariantAuditReport;
}

export interface SigmaSessionModeCStepOutput {
  readonly branch: SigmaBranchState;
  readonly round: SigmaModeCRoundResultEx;
  readonly invariantReport: SigmaInvariantAuditReport;
}

export interface SigmaSessionModeDOutput {
  readonly branch: SigmaBranchState;
  readonly result: SigmaModeDResultEx;
  readonly invariantReport: SigmaInvariantAuditReport | null;
  readonly cancelled: boolean;
}

/** Optional explicit telemetry passed by Fault Lab or custom probes into `assertSpecInvariants`. */
export interface SigmaInvariantFaultContext {
  readonly activeFaultId?: SigmaFaultBreakerId | null;
  readonly steeredFeedbackMaxAbsDelta?: number;
  readonly forcedUnitNormOnInterior?: boolean;
  readonly observedExpectedEmbeds?: Float32Array | Float64Array;
  readonly observedMaxProbs?: Float32Array | readonly number[];
  readonly m3PrefixLeakPairs?: number;
  readonly kvOverRetainedCount?: number;
  readonly prematurePruneLayerIndex?: number;
  readonly prematurePruneDelta?: number;
  readonly stream2WritebackSlots?: number;
  readonly snrPrimeCalledOutsideModeD?: boolean;
}

export interface SigmaInvariantCheckResult {
  readonly id: SigmaInvariantId;
  readonly label: string;
  readonly passed: boolean;
  readonly measuredValue: number;
  readonly threshold: number;
  readonly summary: string;
}

export interface SigmaInvariantAuditReport {
  readonly branchId: string;
  readonly modelScale: SigmaModelScale;
  readonly weightHash: string;
  readonly coord: SigmaExecutionCoord;
  readonly allPassed: boolean;
  readonly passCount: number;
  readonly totalCount: 6;
  readonly failedIds: readonly SigmaInvariantId[];
  readonly checks: readonly SigmaInvariantCheckResult[];
  readonly checksById: Readonly<Record<SigmaInvariantId, SigmaInvariantCheckResult>>;
}

export interface SigmaFaultBreakerSpec {
  readonly id: SigmaFaultBreakerId;
  readonly ordinal: 1 | 2 | 3 | 4 | 5 | 6;
  readonly title: string;
  readonly zone: 'crimson_fault_lab';
  readonly brokenMechanism: string;
  readonly healthyOracleMechanism: string;
  readonly expectedViolatedInvariants: readonly SigmaInvariantId[];
  readonly auditCitation: string;
  readonly warningBadge: string;
}

export interface SigmaFaultSnapshot {
  readonly role: 'healthy_oracle' | 'fault_breaker';
  readonly branchId: string;
  readonly label: string;
  readonly kvMaterializedLen: number;
  readonly committedLen: number;
  readonly pairCount: number;
  readonly metrics: Readonly<Record<string, number>>;
  readonly vectorSample: readonly number[];
  readonly summary: string;
}

export interface SigmaFaultComparisonOptions {
  readonly sourceBranchId?: string;
  readonly seed?: number;
  readonly persistFaultBranch?: boolean;
}

export interface SigmaFaultComparisonResult {
  readonly faultId: SigmaFaultBreakerId;
  readonly breaker: SigmaFaultBreakerSpec;
  readonly sourceBranchId: string;
  readonly oracleBranch: SigmaBranchState;
  readonly faultBranch: SigmaBranchState;
  readonly oracleSnapshot: SigmaFaultSnapshot;
  readonly faultSnapshot: SigmaFaultSnapshot;
  readonly deltaMagnitude: number;
  readonly violatedInvariants: readonly SigmaInvariantId[];
  readonly oracleInvariantReport: SigmaInvariantAuditReport;
  readonly invariantReport: SigmaInvariantAuditReport;
  readonly sourceBranchUnmutated: true;
}

export interface SigmaSessionMemoryAudit {
  readonly totalBytes: number;
  readonly totalMiB: number;
  readonly weightsBytes: number;
  readonly kvAndBranchesBytes: number;
  readonly extraBytes: number;
  readonly uniqueBuffers: number;
  readonly ceilingBytes: number;
  readonly within12MiBCeiling: boolean;
}

// ============================================================================
// CUSTOM GUARD ERRORS
// ============================================================================

/**
 * Thrown whenever a mid-session config switch (`modelScale`, `mode`, `disableOutputPrior`,
 * `modeCSchedule`, `trajectorySource`, or policy change) is requested on a branch with a
 * populated KV cache without specifying an explicit resolution (`'cow_fork' | 'clean_reset' | 'deterministic_replay'`).
 */
export class SigmaMidSessionMutationError extends Error {
  readonly branchId: string;
  readonly kvMaterializedLen: number;
  readonly committedLen: number;
  readonly attemptedChange: Readonly<SigmaConfigSwitchChange>;
  readonly allowedResolutions: readonly SigmaConfigSwitchResolution[];

  constructor(params: {
    readonly branchId: string;
    readonly kvMaterializedLen: number;
    readonly committedLen: number;
    readonly attemptedChange: SigmaConfigSwitchChange;
  }) {
    const keys = Object.keys(params.attemptedChange).join(', ');
    super(
      `Mid-session config mutation blocked on branch "${params.branchId}" (kvMaterializedLen=${params.kvMaterializedLen}, committedLen=${params.committedLen}, fields=[${keys}]). Supply an explicit resolution: "cow_fork", "clean_reset", or "deterministic_replay".`,
    );
    this.name = 'SigmaMidSessionMutationError';
    this.branchId = params.branchId;
    this.kvMaterializedLen = params.kvMaterializedLen;
    this.committedLen = params.committedLen;
    this.attemptedChange = Object.freeze({ ...params.attemptedChange });
    this.allowedResolutions = Object.freeze([
      'cow_fork',
      'clean_reset',
      'deterministic_replay',
    ] as const);
  }
}

/**
 * Thrown when attempting to create a CoW branch beyond `MAX_SIGMA_BRANCHES = 3`
 * without explicit eviction or `replaceOldestDerived: true`.
 */
export class SigmaBranchCapacityError extends Error {
  readonly maxBranches: number;
  readonly currentBranches: number;

  constructor(currentBranches: number, maxBranches: number = MAX_SIGMA_BRANCHES) {
    super(
      `Sigma CoW branch capacity reached (${currentBranches} / ${maxBranches}). Evict an existing branch via evictBranch() or pass replaceOldestDerived=true.`,
    );
    this.name = 'SigmaBranchCapacityError';
    this.currentBranches = currentBranches;
    this.maxBranches = maxBranches;
  }
}

// ============================================================================
// 6 ICONIC BOUNDARY FAULT BREAKERS METADATA CATALOG (CRIMSON FAULT LAB ONLY)
// ============================================================================

export const SIGMA_FAULT_BREAKERS: Readonly<Record<SigmaFaultBreakerId, SigmaFaultBreakerSpec>> =
  Object.freeze({
    steered_feedback_leak: Object.freeze({
      id: 'steered_feedback_leak',
      ordinal: 1,
      title: 'Steered Self-Conditioning Feedback Leak (e_fb <- e_hat)',
      zone: 'crimson_fault_lab',
      brokenMechanism:
        'Feeds affine-steered e_hat (w=2.5, tau=0.7) into Layer-0 self-conditioning e_fb instead of unsteered posterior expectation e_c.',
      healthyOracleMechanism:
        'Siphons unsteered e_c = p @ E_tilde into e_fb BEFORE applying embedding-space CFG and score temperature.',
      expectedViolatedInvariants: Object.freeze(['unsteered_self_conditioning'] as const),
      auditCitation: 'SIGMA0_ARCHITECTURE_AUDIT.md §4.4, §11.2',
      warningBadge: 'CRIMSON FAULT LAB · UNSTEERED SC VIOLATED',
    }),
    post_expectation_unit_norm: Object.freeze({
      id: 'post_expectation_unit_norm',
      ordinal: 2,
      title: 'Post-Expectation Unit-Sphere Re-Normalization (e_c / ||e_c||)',
      zone: 'crimson_fault_lab',
      brokenMechanism:
        'Forces posterior expectation e_c onto unit sphere S^15 (||e_c|| = 1), destroying interior B^16 convex-hull uncertainty.',
      healthyOracleMechanism:
        'Preserves unnormalized convex-hull expectation e_c = p @ E_tilde strictly inside B^16 whenever posterior entropy is non-zero.',
      expectedViolatedInvariants: Object.freeze(['sphere_and_ball_bounds'] as const),
      auditCitation: 'SIGMA0_ARCHITECTURE_AUDIT.md §4.1, §4.3, §11.2',
      warningBadge: 'CRIMSON FAULT LAB · INTERIOR BALL COLLAPSED',
    }),
    m3_prefix_leak_to_u: Object.freeze({
      id: 'm3_prefix_leak_to_u',
      ordinal: 3,
      title: 'M3 Prefix Leak into Unconditional Branch U (+L_prime * T Pairs)',
      zone: 'crimson_fault_lab',
      brokenMechanism:
        'Permits unconditional CFG branch U to attend cached clean prefix 0..T-1 (M3_alt), breaking 1x prefix conservation and adding +L_prime * T attention pairs.',
      healthyOracleMechanism:
        'Quarantines unconditional branch U to attend ONLY to U in packed M3 (1x prefix read: L_prime * T + 2 * L_prime^2 pairs).',
      expectedViolatedInvariants: Object.freeze(['mask_pair_parity'] as const),
      auditCitation: 'SIGMA0_ARCHITECTURE_AUDIT.md §5.1, §11.2',
      warningBadge: 'CRIMSON FAULT LAB · 1X PREFIX CONSERVATION BROKEN',
    }),
    mode_c_kv_over_retain: Object.freeze({
      id: 'mode_c_kv_over_retain',
      ordinal: 4,
      title: 'Mode C KV Over-Retention (+(a+1) Instead of +a)',
      zone: 'crimson_fault_lab',
      brokenMechanism:
        'Retains +(a+1) verified KV entries instead of strictly +a, leaving the rejected draft token K/V in slot T_curr + a.',
      healthyOracleMechanism:
        'Retains strictly +a accepted draft KV slots, evicts L_prime - a trailing drafts, and shuttles bonus token lazily (k_pend = 1).',
      expectedViolatedInvariants: Object.freeze(['kv_immutability_and_bounds'] as const),
      auditCitation: 'SIGMA0_ARCHITECTURE_AUDIT.md §6.1, §11.2',
      warningBadge: 'CRIMSON FAULT LAB · REJECTED DRAFT KV CONTAMINATION',
    }),
    premature_layer_prune: Object.freeze({
      id: 'premature_layer_prune',
      ordinal: 5,
      title: 'Premature Layer-(N_L - 1) / Mode C Row-0 Pruning Corruption',
      zone: 'crimson_fault_lab',
      brokenMechanism:
        'Zeroes Ops 4-10 on clean rows at Layer-(N_L - 1) (and Mode C III-A Row 0 at Layer N_L), corrupting Layer-N_L KV writes and downstream logits.',
      healthyOracleMechanism:
        'Prunes Ops 4-10 ONLY at final physical Layer N_L on dead clean M4/M1 history rows (exact 0.000000 delta) while keeping Layer-(N_L - 1) and Mode C Row 0 strictly live.',
      expectedViolatedInvariants: Object.freeze(['kv_immutability_and_bounds'] as const),
      auditCitation: 'SIGMA0_ARCHITECTURE_AUDIT.md §5.2, §11.2',
      warningBadge: 'CRIMSON FAULT LAB · LIVE CONSUMER CORRUPTED',
    }),
    stream2_kv_writeback_leak: Object.freeze({
      id: 'stream2_kv_writeback_leak',
      ordinal: 6,
      title: 'Stream-2 Noisy K/V Writeback into Persistent Stream-1 KV Cache',
      zone: 'crimson_fault_lab',
      brokenMechanism:
        'Appends transient noisy Stream-2 diffusion K/V tensors into the persistent clean Stream-1 KV cache slab, bypassing the discrete Return Valve.',
      healthyOracleMechanism:
        'Keeps persistent KV cache strictly clean Stream-1 M1; only discrete committed token IDs cross the Return Valve from Stream 2 to Stream 1.',
      expectedViolatedInvariants: Object.freeze(['kv_immutability_and_bounds'] as const),
      auditCitation: 'SIGMA0_ARCHITECTURE_AUDIT.md §5.4, §11.2',
      warningBadge: 'CRIMSON FAULT LAB · PERSISTENT CLEAN KV ISOLATION BROKEN',
    }),
  });

export const SIGMA_FAULT_BREAKER_LIST: readonly SigmaFaultBreakerSpec[] = Object.freeze([
  SIGMA_FAULT_BREAKERS.steered_feedback_leak,
  SIGMA_FAULT_BREAKERS.post_expectation_unit_norm,
  SIGMA_FAULT_BREAKERS.m3_prefix_leak_to_u,
  SIGMA_FAULT_BREAKERS.mode_c_kv_over_retain,
  SIGMA_FAULT_BREAKERS.premature_layer_prune,
  SIGMA_FAULT_BREAKERS.stream2_kv_writeback_leak,
]);

// ============================================================================
// INTERNAL HELPERS
// ============================================================================

function mergePolicy(
  base: SigmaExecutionPolicy,
  patch?: Partial<SigmaExecutionPolicy>,
): SigmaExecutionPolicy {
  if (!patch) {
    return Object.freeze({ ...base });
  }
  return Object.freeze({
    hfRevision: patch.hfRevision === undefined ? base.hfRevision : patch.hfRevision,
    nativeNfe: patch.nativeNfe ?? (patch.hfRevision === undefined ? base.nativeNfe : undefined),
    usePackedM3: patch.usePackedM3 ?? base.usePackedM3,
    useFusedM4: patch.useFusedM4 ?? base.useFusedM4,
    pruneLayerNL: patch.pruneLayerNL ?? base.pruneLayerNL,
    terminalMapBypass: patch.terminalMapBypass ?? base.terminalMapBypass,
    modeCSchedule: patch.modeCSchedule ?? base.modeCSchedule,
    modeCDrafter: patch.modeCDrafter ?? base.modeCDrafter,
    dmdVariant: patch.dmdVariant ?? base.dmdVariant,
    disableOutputPrior: patch.disableOutputPrior ?? base.disableOutputPrior,
    dmdSelfCondFlag: patch.dmdSelfCondFlag ?? base.dmdSelfCondFlag,
  });
}

function defaultDecodeToken(tokenId: number): string {
  if (Number.isInteger(tokenId) && tokenId >= 0 && tokenId < SIGMA_MINI_VOCAB.length) {
    return decodeSigmaToken(tokenId);
  }
  return `tok_${tokenId}`;
}

function argmaxLogitsRow(logits: Float32Array): number {
  let bestVal = logits[0];
  let bestIdx = 0;
  for (let v = 1; v < logits.length; v++) {
    const val = logits[v];
    if (val > bestVal) {
      bestVal = val;
      bestIdx = v;
    }
  }
  return bestIdx;
}

function l2NormSlice(arr: ArrayLike<number>, start: number, len: number): number {
  let sumSq = 0.0;
  for (let i = 0; i < len; i++) {
    const x = arr[start + i];
    sumSq += x * x;
  }
  return Math.sqrt(sumSq);
}

function maxAbsDiffArrays(a: ArrayLike<number>, b: ArrayLike<number>, count?: number): number {
  const n = count ?? Math.min(a.length, b.length);
  let maxDiff = 0.0;
  for (let i = 0; i < n; i++) {
    const diff = Math.abs(a[i] - b[i]);
    if (diff > maxDiff) {
      maxDiff = diff;
    }
  }
  return maxDiff;
}

function l2DiffArrays(a: ArrayLike<number>, b: ArrayLike<number>, count?: number): number {
  const n = count ?? Math.min(a.length, b.length);
  let sumSq = 0.0;
  for (let i = 0; i < n; i++) {
    const diff = a[i] - b[i];
    sumSq += diff * diff;
  }
  return Math.sqrt(sumSq);
}

function computeSlotKvLayerNLNorms(
  kvCache: SigmaKvCacheSlab,
  slotIndex: number,
  materialized: boolean,
): { readonly keyNorm: number; readonly valNorm: number } {
  if (!materialized || slotIndex < 0 || slotIndex >= kvCache.materializedLen) {
    return { keyNorm: 0.0, valNorm: 0.0 };
  }
  const lastLayer = kvCache.numLayers - 1;
  const off = slotIndex * kvCache.kvDim;
  return {
    keyNorm: l2NormSlice(kvCache.keys[lastLayer], off, kvCache.kvDim),
    valNorm: l2NormSlice(kvCache.values[lastLayer], off, kvCache.kvDim),
  };
}

function pushTailRailEntry(
  rail: SigmaKvTailRailEntry[],
  entry: SigmaKvTailRailEntry,
): void {
  rail.push(Object.freeze(entry));
  if (rail.length > KV_TAIL_RAIL_MAX_ENTRIES) {
    rail.splice(0, rail.length - KV_TAIL_RAIL_MAX_ENTRIES);
  }
}

function cloneTailRail(rail: readonly SigmaKvTailRailEntry[]): SigmaKvTailRailEntry[] {
  const out: SigmaKvTailRailEntry[] = new Array<SigmaKvTailRailEntry>(rail.length);
  for (let i = 0; i < rail.length; i++) {
    out[i] = Object.freeze({ ...rail[i] });
  }
  return out;
}

function cloneReplayLog(log: readonly SigmaBranchReplayAction[]): SigmaBranchReplayAction[] {
  return structuredClone([...log]);
}

// Strip execution handles before copying options. Never hold a caller-owned
// backing store or scheduler callback in the replay log.
function replayValues<T extends object>(opts: T): T {
  const copy = { ...opts };
  for (const key of ['branchId', 'requestGenId', 'cancellation', 'onProgress', 'yieldTurn',
    'now', 'prng', 'weights', 'kvCache']) Reflect.deleteProperty(copy, key);
  return structuredClone(copy);
}

// A user-supplied PRNG can have a live Box-Muller spare. Its folded hash is
// not a serializable state. Capture the actual Gaussian draws instead.
function captureNoise(prng?: SigmaModeAWindowOptions['prng']) {
  const generated: Float64Array[] = [];
  return {
    generated,
    prng: prng && { ...prng, fillGaussianF64(out: Float64Array, std?: number) {
      const data = prng.fillGaussianF64(out, std);
      generated.push(data.slice());
      return data;
    } },
  };
}

function replayWindow<T extends SigmaSessionModeAOptions | SigmaSessionModeAPrimeOptions>(
  opts: T, trace: SigmaModeATraceResult, draws: Float64Array[],
) {
  if (!opts.prng) return replayValues(opts);
  const initialZ = opts.initialZ ?? draws.shift();
  const stepNoises = trace.sampler === 'U2_ddim' ? undefined
    : trace.steps.map((_, i) => opts.stepNoises?.[i] ?? draws.shift()!);
  return replayValues({ ...opts, initialZ, stepNoises });
}

function validateOwnedOptions(opts?: object): void {
  for (const key of ['pendingCleanTokenIds', 'pendingBonusTokenId', 'prefixLastLogits']) {
    if (opts && key in opts) throw new TypeError(key + ' is owned by the branch');
  }
}

function buildBranchCoord(
  branch: Pick<
    SigmaBranchState,
    | 'branchId'
    | 'modelScale'
    | 'mode'
    | 'windowIndex'
    | 'stepIndex'
    | 'kvCache'
    | 'trajectorySource'
  >,
  weights: SigmaWeights,
  overrides?: Partial<{
    readonly mode: SigmaMode;
    readonly gamma: number;
    readonly streamBranch: 'R' | 'C' | 'U';
    readonly layerIndex: number;
    readonly slotIndex: number;
  }>,
): SigmaExecutionCoord {
  const committedLen = branch.kvCache.committedLen;
  const kvMaterializedLen = branch.kvCache.materializedLen;
  return createExecutionCoord({
    modelScale: branch.modelScale,
    weightHash: weights.weightHash,
    mode: overrides?.mode ?? branch.mode,
    windowIndex: branch.windowIndex,
    stepIndex: branch.stepIndex,
    gamma: overrides?.gamma ?? weights.gammaBounds[1],
    streamBranch: overrides?.streamBranch ?? (branch.mode === 'B' || branch.mode === 'C' ? 'R' : 'C'),
    committedLen,
    kvMaterializedLen,
    layerIndex: overrides?.layerIndex ?? weights.config.numHiddenLayers,
    slotIndex: overrides?.slotIndex ?? 0,
    branchId: branch.branchId,
    trajectorySource: branch.trajectorySource,
  });
}

function validateTokenArray(tokenIds: ArrayLike<number>, vocabSize: number, label: string): number[] {
  const out: number[] = new Array<number>(tokenIds.length);
  for (let i = 0; i < tokenIds.length; i++) {
    const id = tokenIds[i];
    if (!Number.isInteger(id) || id < 0 || id >= vocabSize) {
      throw new RangeError(
        `Invalid ${label}[${i}] = ${String(id)}: expected integer in [0, ${vocabSize - 1}].`,
      );
    }
    out[i] = id;
  }
  return out;
}

function cloneBranchStateIsolated(
  source: SigmaBranchState,
  newBranchId: string,
  newLabel: string,
  opts: {
    readonly isFaultBranch: boolean;
    readonly activeFaultId: SigmaFaultBreakerId | null;
    readonly createdOrder: number;
    readonly weights: SigmaWeights;
  },
): SigmaBranchState {
  const clonedKv = cloneKvCacheSlab(source.kvCache, newBranchId);
  const cloned: SigmaBranchState = {
    branchId: newBranchId,
    label: newLabel,
    parentBranchId: source.branchId,
    modelScale: source.modelScale,
    mode: source.mode,
    policy: Object.freeze({ ...source.policy }),
    trajectorySource: source.trajectorySource,
    kvCache: clonedKv,
    committedTokens: [...source.committedTokens],
    promptTokenIds: [...source.promptTokenIds],
    pendingBonusTokenId: source.pendingBonusTokenId,
    prefixLastLogits:
      source.prefixLastLogits !== null ? Float32Array.from(source.prefixLastLogits) : null,
    pendingCleanTokenIds: [...source.pendingCleanTokenIds],
    kvTailRail: cloneTailRail(source.kvTailRail),
    windowIndex: source.windowIndex,
    stepIndex: source.stepIndex,
    crnSeed: source.crnSeed,
    isFaultBranch: opts.isFaultBranch,
    activeFaultId: opts.activeFaultId,
    createdOrder: opts.createdOrder,
    lastCoord: createExecutionCoord({
      ...source.lastCoord,
      branchId: newBranchId,
      weightHash: opts.weights.weightHash,
    }),
    lastModeATrace: structuredClone(source.lastModeATrace),
    lastModeBTrace: structuredClone(source.lastModeBTrace),
    lastModeCRound: structuredClone(source.lastModeCRound),
    lastModeDResult: structuredClone(source.lastModeDResult),
    lastInvariantReport: source.lastInvariantReport,
    replayLog: cloneReplayLog(source.replayLog),
  };
  return cloned;
}

function prefillBranchInPlace(
  branch: SigmaBranchState,
  tokenList: readonly number[],
  weights: SigmaWeights,
  resetExisting: boolean,
): void {
  const cfg = weights.config;
  const capacity = branch.kvCache.capacity;

  if (resetExisting) {
    if (tokenList.length > capacity) {
      throw new RangeError(
        `Prompt length (${tokenList.length}) exceeds branch KV slab capacity (${capacity}).`,
      );
    }
    branch.kvCache = createKvCacheSlab(weights, capacity, {
      branchId: branch.branchId,
      weightHash: weights.weightHash,
    });
    branch.committedTokens = [];
    branch.kvTailRail = [];
    branch.pendingBonusTokenId = null;
    branch.prefixLastLogits = null;
    branch.pendingCleanTokenIds = [];
    branch.windowIndex = 0;
    branch.stepIndex = 0;
    branch.lastModeATrace = undefined;
    branch.lastModeBTrace = undefined;
    branch.lastModeCRound = undefined;
    branch.lastModeDResult = undefined;
    branch.replayLog.length = 0;
    branch.promptTokenIds = [...tokenList];
  } else {
    const startSlot = branch.kvCache.materializedLen;
    if (startSlot + tokenList.length > capacity) {
      throw new RangeError(
        `Prompt length (${startSlot + tokenList.length}) exceeds branch KV slab capacity (${capacity}).`,
      );
    }
    if (startSlot === 0) {
      branch.promptTokenIds = [...tokenList];
    } else if (branch.replayLog.length === 0) {
      branch.promptTokenIds = [...branch.promptTokenIds, ...tokenList];
    }
  }

  if (tokenList.length > 0) {
    const startSlot = branch.kvCache.materializedLen;
    const enc = encodeCleanTokensToKvCache(tokenList, branch.kvCache, weights, {
      pruneLayerNL: branch.policy.pruneLayerNL,
      keepLastRowLive: true,
    });

    if (enc.backbone !== null) {
      const d = cfg.hiddenSize;
      const V = cfg.vocabSize;
      const lastHidden = enc.backbone.finalHidden.subarray(
        (tokenList.length - 1) * d,
        tokenList.length * d,
      );
      branch.prefixLastLogits = computeHeadLogitsFp32(lastHidden, weights.arHead, 1, d, V);
    }

    for (let i = 0; i < tokenList.length; i++) {
      const tok = tokenList[i];
      const slotIndex = startSlot + i;
      branch.committedTokens.push(tok);
      const norms = computeSlotKvLayerNLNorms(branch.kvCache, slotIndex, true);
      pushTailRailEntry(branch.kvTailRail, {
        slotIndex,
        tokenId: tok,
        tokenText: defaultDecodeToken(tok),
        sourceMode: branch.mode,
        origin: 'prompt',
        materialized: true,
        kPend: 0,
        windowIndex: branch.windowIndex,
        layerNLKeyNorm: norms.keyNorm,
        layerNLValNorm: norms.valNorm,
      });
    }
  }

  branch.lastCoord = buildBranchCoord(branch, weights, {
    streamBranch: 'R',
    gamma: branch.mode === 'B' ? 0.0 : weights.gammaBounds[1],
  });
}

// ============================================================================
// 6-WAY WIRE-INVARIANT AUDITOR (`assertSpecInvariants`)
// ============================================================================

function checkKvImmutabilityAndBounds(
  branch: SigmaBranchState,
  weights: SigmaWeights,
  faultContext?: SigmaInvariantFaultContext,
): SigmaInvariantCheckResult {
  const slab = branch.kvCache;
  const maxViz = slab.capacity; // The visualization horizon is not an execution bound.
  const reasons: string[] = [];
  let maxViolation = 0.0;

  if (slab.scale !== weights.scale) {
    reasons.push(`KV scale ${slab.scale} mismatches weights ${weights.scale}`);
    maxViolation = Math.max(maxViolation, 1.0);
  }
  if (slab.numLayers !== weights.config.numHiddenLayers || slab.kvDim !== weights.config.kvProjOutDim) {
    reasons.push(
      `KV geometry (${slab.numLayers}L x ${slab.kvDim}) mismatches config (${weights.config.numHiddenLayers}L x ${weights.config.kvProjOutDim})`,
    );
    maxViolation = Math.max(maxViolation, 1.0);
  }
  if (slab.materializedLen < 0 || slab.materializedLen > maxViz || slab.materializedLen > slab.capacity) {
    reasons.push(
      `KV materializedLen=${slab.materializedLen} exceeds bounds [0, min(T_max_viz=${maxViz}, cap=${slab.capacity})]`,
    );
    maxViolation = Math.max(maxViolation, Math.abs(slab.materializedLen - maxViz));
  }
  if (branch.kvTailRail.length > KV_TAIL_RAIL_MAX_ENTRIES) {
    reasons.push(
      `KV tail rail length ${branch.kvTailRail.length} exceeds cap ${KV_TAIL_RAIL_MAX_ENTRIES}`,
    );
    maxViolation = Math.max(maxViolation, branch.kvTailRail.length - KV_TAIL_RAIL_MAX_ENTRIES);
  }

  // Check finiteness across all materialized KV entries.
  const activeElems = Math.min(slab.materializedLen, slab.capacity) * slab.kvDim;
  let nonFiniteCount = 0;
  for (let l = 0; l < slab.numLayers; l++) {
    const kArr = slab.keys[l];
    const vArr = slab.values[l];
    for (let i = 0; i < activeElems; i++) {
      if (!Number.isFinite(kArr[i]) || !Number.isFinite(vArr[i])) {
        nonFiniteCount += 1;
      }
    }
  }
  if (nonFiniteCount > 0) {
    reasons.push(`Detected ${nonFiniteCount} non-finite entries in persistent KV slab`);
    maxViolation = Math.max(maxViolation, nonFiniteCount);
  }

  // Persistent Stream-1 isolation: materializedLen must never exceed clean committed tokens
  // unless an illegal Stream-2 KV writeback occurred!
  const expectedPending =
    (branch.pendingBonusTokenId !== null ? 1 : 0) + branch.pendingCleanTokenIds.length;
  const expectedMaterialized = branch.committedTokens.length - expectedPending;
  const pending = branch.pendingBonusTokenId === null
    ? branch.pendingCleanTokenIds : [branch.pendingBonusTokenId];
  if (pending.length !== expectedPending || slab.committedLen !== branch.committedTokens.length ||
      slab.committedLen > slab.capacity || slab.materializedLen !== expectedMaterialized ||
      branch.committedTokens.some((id, i) => !Number.isInteger(id) || id < 0 || id >= weights.config.vocabSize ||
        slab.tokenIds[i] !== id || (i < expectedMaterialized
          ? slab.positionIds[i] !== i : pending[i - expectedMaterialized] !== id))) {
    reasons.push('Committed sequence, pending suffix, KV tokens or positions disagree');
    maxViolation = Math.max(maxViolation, 1);
  }
  if (slab.materializedLen > branch.committedTokens.length) {
    const leaked = slab.materializedLen - branch.committedTokens.length;
    reasons.push(
      `Persistent KV slab has ${leaked} unowned slots beyond committed clean Stream-1 tokens (Stream-2 writeback leak)`,
    );
    maxViolation = Math.max(maxViolation, leaked);
  } else if (slab.materializedLen > expectedMaterialized) {
    const overRetained = slab.materializedLen - expectedMaterialized;
    reasons.push(
      `KV slab over-retained +${overRetained} slot(s) beyond expected clean materialized length ${expectedMaterialized}`,
    );
    maxViolation = Math.max(maxViolation, overRetained);
  }

  // Mode C exact `+a` retention invariant check.
  if (branch.lastModeCRound !== undefined) {
    const round = branch.lastModeCRound;
    if (round.scissor.kvRetainedCount !== round.acceptedLen) {
      const diff = Math.abs(round.scissor.kvRetainedCount - round.acceptedLen);
      reasons.push(
        `Mode C kvRetainedCount=${round.scissor.kvRetainedCount} deviates from acceptedLen=${round.acceptedLen}`,
      );
      maxViolation = Math.max(maxViolation, diff);
    }
    if (round.kPendOut === 1 && round.kvMaterializedEnd !== round.tCurr + round.acceptedLen) {
      const diff = Math.abs(round.kvMaterializedEnd - (round.tCurr + round.acceptedLen));
      reasons.push(
        `Mode C lazy round ended with kvMaterializedEnd=${round.kvMaterializedEnd} instead of T_curr+a=${round.tCurr + round.acceptedLen}`,
      );
      maxViolation = Math.max(maxViolation, diff);
    }
  }

  // Explicit fault-context checks (Mode C over-retain, premature prune corruption, Stream-2 writeback).
  if (faultContext?.kvOverRetainedCount !== undefined && faultContext.kvOverRetainedCount > 0) {
    reasons.push(`Mode C over-retained +${faultContext.kvOverRetainedCount} rejected draft KV slot(s)`);
    maxViolation = Math.max(maxViolation, faultContext.kvOverRetainedCount);
  }
  if (
    faultContext?.prematurePruneLayerIndex !== undefined &&
    faultContext.prematurePruneDelta !== undefined &&
    faultContext.prematurePruneDelta > 0.0
  ) {
    reasons.push(
      `Premature pruning at Layer-${faultContext.prematurePruneLayerIndex} corrupted outputs/KV by ${faultContext.prematurePruneDelta.toExponential(3)}`,
    );
    maxViolation = Math.max(maxViolation, faultContext.prematurePruneDelta);
  }
  if (faultContext?.stream2WritebackSlots !== undefined && faultContext.stream2WritebackSlots > 0) {
    reasons.push(
      `Illegal Stream-2 noisy KV writeback leaked ${faultContext.stream2WritebackSlots} slots into clean Stream-1 cache`,
    );
    maxViolation = Math.max(maxViolation, faultContext.stream2WritebackSlots);
  }

  const passed = reasons.length === 0;
  return Object.freeze({
    id: 'kv_immutability_and_bounds',
    label: 'KV Immutability, Bounds & Clean-Stream Isolation',
    passed,
    measuredValue: passed ? slab.materializedLen : maxViolation,
    threshold: maxViz,
    summary: passed
      ? `PASS: kvMaterializedLen=${slab.materializedLen}/${maxViz}, finite, tailRail=${branch.kvTailRail.length}/${KV_TAIL_RAIL_MAX_ENTRIES}, zero Stream-2 writeback.`
      : `FAIL: ${reasons.join('; ')}.`,
  });
}

function checkSphereAndBallBounds(
  branch: SigmaBranchState,
  weights: SigmaWeights,
  faultContext?: SigmaInvariantFaultContext,
): SigmaInvariantCheckResult {
  const V = weights.config.vocabSize;
  const dE = weights.config.latentDim;
  const eTilde = weights.eTilde;
  const normCap = 1.0 + 1e-6;
  const interiorSlack = 1e-4;

  let maxAnchorNorm = 0.0;
  let nonFiniteFound = false;
  for (let v = 0; v < V; v++) {
    const off = v * dE;
    let sumSq = 0.0;
    for (let j = 0; j < dE; j++) {
      const x = eTilde[off + j];
      if (!Number.isFinite(x)) {
        nonFiniteFound = true;
      }
      sumSq += x * x;
    }
    const n = Math.sqrt(sumSq);
    if (n > maxAnchorNorm) {
      maxAnchorNorm = n;
    }
  }

  let maxExpectNorm = 0.0;
  let interiorCollapseCount = 0;

  const inspectExpectedBatch = (
    embeds: Float32Array | Float64Array,
    maxProbs?: Float32Array | readonly number[],
  ): void => {
    const slots = Math.floor(embeds.length / dE);
    for (let s = 0; s < slots; s++) {
      const off = s * dE;
      let sumSq = 0.0;
      for (let j = 0; j < dE; j++) {
        const x = embeds[off + j];
        if (!Number.isFinite(x)) {
          nonFiniteFound = true;
        }
        sumSq += x * x;
      }
      const norm = Math.sqrt(sumSq);
      if (norm > maxExpectNorm) {
        maxExpectNorm = norm;
      }
      // Strict convexity of B^16: if distribution is uncertain (maxProb < 0.99), ||e_c||_2 MUST be < 1 - 1e-4!
      if (maxProbs !== undefined && s < maxProbs.length && maxProbs[s] < 0.99) {
        if (norm >= 1.0 - interiorSlack) {
          interiorCollapseCount += 1;
        }
      }
    }
  };

  if (branch.lastModeATrace !== undefined) {
    for (let i = 0; i < branch.lastModeATrace.steps.length; i++) {
      const st = branch.lastModeATrace.steps[i];
      inspectExpectedBatch(st.eCond, st.maxProbs);
    }
  }
  if (
    branch.lastModeCRound !== undefined &&
    !branch.lastModeCRound.draftReadout.terminalMapBypassed &&
    branch.lastModeCRound.draftReadout.expectedEmbed.length > 0
  ) {
    inspectExpectedBatch(
      branch.lastModeCRound.draftReadout.expectedEmbed,
      branch.lastModeCRound.draftReadout.maxProbs,
    );
  }
  if (faultContext?.observedExpectedEmbeds !== undefined) {
    inspectExpectedBatch(faultContext.observedExpectedEmbeds, faultContext.observedMaxProbs);
  }

  const reasons: string[] = [];
  if (nonFiniteFound) {
    reasons.push('Non-finite value detected in E_tilde or e_c');
  }
  if (maxAnchorNorm > normCap) {
    reasons.push(`Anchor norm ${maxAnchorNorm.toFixed(7)} exceeds S^15 cap 1 + 1e-6`);
  }
  if (maxExpectNorm > normCap) {
    reasons.push(`Expectation norm ${maxExpectNorm.toFixed(7)} exceeds B^16 cap 1 + 1e-6`);
  }
  if (interiorCollapseCount > 0 || faultContext?.forcedUnitNormOnInterior === true) {
    reasons.push(
      `Interior B^16 convex-hull uncertainty destroyed (${Math.max(1, interiorCollapseCount)} uncertain slot(s) projected onto S^15 with ||e_c|| >= 1 - 1e-4)`,
    );
  }

  const passed = reasons.length === 0;
  const measured = Math.max(maxAnchorNorm, maxExpectNorm);
  return Object.freeze({
    id: 'sphere_and_ball_bounds',
    label: 'Unit-Sphere Anchors (S^15) & Interior Ball Bounds (B^16)',
    passed,
    measuredValue: measured,
    threshold: normCap,
    summary: passed
      ? `PASS: max||E_tilde_v||=${maxAnchorNorm.toFixed(6)} <= 1+1e-6, max||e_c||=${maxExpectNorm.toFixed(6)}, interior convex hull preserved.`
      : `FAIL: ${reasons.join('; ')}.`,
  });
}

function checkTiledReadout1Ulp(
  branch: SigmaBranchState,
  weights: SigmaWeights,
): SigmaInvariantCheckResult {
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const V = cfg.vocabSize;
  const dE = cfg.latentDim;

  // Deterministic 1-slot probe hidden vector & noisy latent drawn from weights + branch seed.
  const probeRng = createSigmaPrng(deriveSigmaSeed(weights.seed, 'audit_a10', branch.crnSeed));
  const hidden = probeRng.fillGaussianF32(new Float32Array(d), 1.0);
  const zT = probeRng.fillGaussianF64(new Float64Array(dE), 1.0);
  const gamma =
    Number.isFinite(branch.lastCoord.gamma) && branch.lastCoord.gamma !== 0.0
      ? branch.lastCoord.gamma
      : weights.gammaBounds[1];
  const alphaT = alphaFromGammaFp64(gamma);
  const sigmaT = sigmaFromGammaFp64(gamma);

  const dense = denseReadoutFp64Acc({
    hidden,
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT,
    sigmaT,
    seqLen: 1,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: branch.policy.disableOutputPrior,
    terminalMapBypass: false,
  });

  const tiled = tiledReadoutOnlineFp64Acc(
    {
      hidden,
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT,
      sigmaT,
      seqLen: 1,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: branch.policy.disableOutputPrior,
      tileSize: cfg.vocabTileSize,
      denseReference: dense.expectedEmbed,
    },
    cfg.vocabTileSize,
  );

  const maxUlp = tiled.maxUlpVsDense ?? 0;
  const argmaxMatches = tiled.argmaxTokenIds[0] === dense.argmaxTokenIds[0];
  const passed = Number.isFinite(maxUlp) && maxUlp <= 1 && argmaxMatches;

  return Object.freeze({
    id: 'tiled_readout_1ulp',
    label: 'A-10 Online Tiled Streaming Readout (<= 1 ULP vs. Dense)',
    passed,
    measuredValue: Number.isFinite(maxUlp) ? maxUlp : 999,
    threshold: 1,
    summary: passed
      ? `PASS: A-10 tiled (B_V=${cfg.vocabTileSize}) vs. dense maxUlp=${maxUlp} <= 1 ULP, argmax match.`
      : `FAIL: A-10 tiled vs. dense exceeded 1 ULP (maxUlp=${Number.isFinite(maxUlp) ? maxUlp : -1}, argmaxMatches=${String(argmaxMatches)}).`,
  });
}

function checkUnsteeredSelfConditioning(
  branch: SigmaBranchState,
  faultContext?: SigmaInvariantFaultContext,
): SigmaInvariantCheckResult {
  const tol = 1e-6;
  let maxDelta = 0.0;
  const reasons: string[] = [];

  if (branch.lastModeATrace !== undefined && branch.lastModeATrace.steps.length >= 2) {
    const steps = branch.lastModeATrace.steps;
    for (let k = 1; k < steps.length; k++) {
      const eFbCur = steps[k].eFbIn;
      // Check if self-conditioning was active (non-zero eFbIn).
      let fbMaxAbs = 0.0;
      for (let i = 0; i < eFbCur.length; i++) {
        const a = Math.abs(eFbCur[i]);
        if (a > fbMaxAbs) {
          fbMaxAbs = a;
        }
      }
      if (fbMaxAbs > 0.0) {
        const prevECond = steps[k - 1].eCond;
        const diff = maxAbsDiffArrays(eFbCur, prevECond);
        if (diff > maxDelta) {
          maxDelta = diff;
        }
        if (diff > tol) {
          reasons.push(
            `Step ${k} e_fb deviated from step ${k - 1} unsteered e_c by ${diff.toExponential(3)} (steered e_hat leak)`,
          );
        }
      }
    }

    // Check finalEFb against last step's unsteered eCond if active.
    const lastStep = steps[steps.length - 1];
    const finalEFb = branch.lastModeATrace.finalEFb;
    let finalFbMaxAbs = 0.0;
    for (let i = 0; i < finalEFb.length; i++) {
      const a = Math.abs(finalEFb[i]);
      if (a > finalFbMaxAbs) {
        finalFbMaxAbs = a;
      }
    }
    if (finalFbMaxAbs > 0.0) {
      const diff = maxAbsDiffArrays(finalEFb, lastStep.eCond);
      if (diff > maxDelta) {
        maxDelta = diff;
      }
      if (diff > tol) {
        reasons.push(
          `Terminal e_fb deviated from final unsteered e_c by ${diff.toExponential(3)}`,
        );
      }
    }
  }

  if (
    faultContext?.steeredFeedbackMaxAbsDelta !== undefined &&
    faultContext.steeredFeedbackMaxAbsDelta > tol
  ) {
    maxDelta = Math.max(maxDelta, faultContext.steeredFeedbackMaxAbsDelta);
    reasons.push(
      `Steered feedback leak injected into e_fb (maxAbsDelta=${faultContext.steeredFeedbackMaxAbsDelta.toExponential(3)})`,
    );
  }

  const passed = reasons.length === 0;
  return Object.freeze({
    id: 'unsteered_self_conditioning',
    label: 'Unsteered Self-Conditioning Siphon (e_fb === e_c)',
    passed,
    measuredValue: maxDelta,
    threshold: tol,
    summary: passed
      ? `PASS: e_fb strictly matches unsteered e_c (maxAbsDelta=${maxDelta.toExponential(2)} <= 1e-6).`
      : `FAIL: ${reasons.join('; ')}.`,
  });
}

function checkMaskPairParity(
  branch: SigmaBranchState,
  weights: SigmaWeights,
  faultContext?: SigmaInvariantFaultContext,
): SigmaInvariantCheckResult {
  const lPrime = weights.config.blockSize;
  const T = Math.max(4, branch.kvCache.materializedLen);
  const reasons: string[] = [];
  let leakPairs = 0;

  // 1. Canonical M3 1x prefix conservation check.
  const m3 = buildSigmaAttentionMask({
    kind: 'M3',
    cachedPrefixLen: T,
    blockSize: lPrime,
  });
  const expectedM3Pairs = lPrime * T + 2 * lPrime * lPrime;
  if (!m3.preservesSinglePrefixRead || m3.allowedPairs !== expectedM3Pairs) {
    reasons.push(`M3 mask failed 1x prefix conservation (${m3.allowedPairs} vs ${expectedM3Pairs})`);
  }

  // Verify zero U -> R prefix entries in M3.
  let uPrefixLeak = 0;
  for (let i = 0; i < lPrime; i++) {
    const rowBase = (lPrime + i) * m3.numKeys;
    for (let c = 0; c < T; c++) {
      if (m3.allow[rowBase + c] !== 0) {
        uPrefixLeak += 1;
      }
    }
  }
  if (uPrefixLeak > 0) {
    leakPairs += uPrefixLeak;
    reasons.push(`M3 allowed ${uPrefixLeak} illegal U -> prefix attention entries`);
  }

  // Verify M3_alt penalty equals exact +L' * T.
  const m3AltPairs = computeExactAttentionPairs('M3_alt', {
    cachedPrefixLen: T,
    blockSize: lPrime,
  });
  if (m3AltPairs - m3.allowedPairs !== lPrime * T) {
    reasons.push(`M3_alt - M3 pair delta (${m3AltPairs - m3.allowedPairs}) !== L'*T (${lPrime * T})`);
  }

  // 2. Mode C Schedule III-A === III-B pair parity check.
  const tCurr = Math.max(1, branch.kvCache.committedLen);
  const parity = computeModeCPairParity(tCurr, lPrime);
  if (!parity.exactParity) {
    reasons.push(
      `Mode C III-A (${parity.iiiATotalPairs}) !== III-B (${parity.iiiBTotalPairs}) vs closed-form (${parity.closedFormPairs})`,
    );
  }

  // 3. Branch live trace check for M3_alt leak.
  if (branch.lastModeATrace !== undefined) {
    for (let i = 0; i < branch.lastModeATrace.steps.length; i++) {
      if (branch.lastModeATrace.steps[i].maskKind === 'M3_alt') {
        const extra = lPrime * Math.max(1, branch.lastModeATrace.steps[i].coord.kvMaterializedLen);
        leakPairs += extra;
        reasons.push(`Step ${i} executed leaky M3_alt (+${extra} extra U -> prefix pairs)`);
      }
    }
  }
  if (branch.lastModeCRound?.pairParity && !branch.lastModeCRound.pairParity.exactParity) {
    reasons.push('Recorded Mode C round failed III-A === III-B pair parity');
  }
  if (faultContext?.m3PrefixLeakPairs !== undefined && faultContext.m3PrefixLeakPairs > 0) {
    leakPairs += faultContext.m3PrefixLeakPairs;
    reasons.push(
      `M3 prefix leak into unconditional branch U added +${faultContext.m3PrefixLeakPairs} illegal attention pairs`,
    );
  }

  const passed = reasons.length === 0;
  return Object.freeze({
    id: 'mask_pair_parity',
    label: 'Mask Pair Parity (M3 1x Prefix & Mode C III-A === III-B)',
    passed,
    measuredValue: leakPairs,
    threshold: 0,
    summary: passed
      ? `PASS: M3 1x prefix (${m3.allowedPairs} pairs, 0 U->R leaks) & III-A === III-B (${parity.closedFormPairs} pairs).`
      : `FAIL: ${reasons.join('; ')}.`,
  });
}

function checkSnrPrimeModeDExclusive(
  branch: SigmaBranchState,
  weights: SigmaWeights,
  faultContext?: SigmaInvariantFaultContext,
): SigmaInvariantCheckResult {
  const evalMid = evalBernsteinDeCasteljauFp64(
    0.5,
    weights.bernsteinIncrements,
    weights.gammaBounds,
    weights.config.latentDim,
  );
  const reasons: string[] = [];

  let modeDValue = 0.0;
  try {
    modeDValue = computeModeDSnrPrimeFp64(evalMid, 'D');
    if (!Number.isFinite(modeDValue) || modeDValue >= 0.0) {
      reasons.push(`Mode D SNR'(0.5) must be finite < 0, got ${modeDValue.toExponential(3)}`);
    }
  } catch (err) {
    reasons.push(`Mode D SNR'(t) unexpectedly threw: ${err instanceof Error ? err.message : String(err)}`);
  }

  const forbiddenModes: readonly SigmaMode[] = ['A', 'A_prime', 'B', 'C'];
  let escapedModes = 0;
  for (let i = 0; i < forbiddenModes.length; i++) {
    const mode = forbiddenModes[i];
    let threw = false;
    try {
      computeModeDSnrPrimeFp64(evalMid, mode);
    } catch {
      threw = true;
    }
    if (!threw) {
      escapedModes += 1;
      reasons.push(`SNR'(t) guard failed to reject non-Mode-D caller "${mode}"`);
    }
  }

  if (branch.lastModeDResult !== undefined && branch.lastModeDResult.consumedSnrPrime !== true) {
    reasons.push('Mode D result did not record consumedSnrPrime === true');
  }
  if (faultContext?.snrPrimeCalledOutsideModeD === true) {
    escapedModes += 1;
    reasons.push('Fault context reported illegal SNR_prime call outside Mode D');
  }

  const passed = reasons.length === 0;
  return Object.freeze({
    id: 'snr_prime_mode_d_exclusive',
    label: "Mode-D Exclusive SNR'(t) Guard",
    passed,
    measuredValue: escapedModes,
    threshold: 0,
    summary: passed
      ? `PASS: SNR'(0.5)=${modeDValue.toExponential(3)} < 0 in Mode D; rejected in Modes A, A_prime, B, C.`
      : `FAIL: ${reasons.join('; ')}.`,
  });
}

/**
 * Executes the full 6-way wire-invariant audit strip on `branch` against `weights`
 * (`SIGMA0_ARCHITECTURE_AUDIT.md` §11.2, §12):
 *   1. `kv_immutability_and_bounds`
 *   2. `sphere_and_ball_bounds`
 *   3. `tiled_readout_1ulp`
 *   4. `unsteered_self_conditioning`
 *   5. `mask_pair_parity`
 *   6. `snr_prime_mode_d_exclusive`
 */
export function assertSpecInvariants(
  branch: SigmaBranchState,
  weights: SigmaWeights,
  faultContext?: SigmaInvariantFaultContext,
): SigmaInvariantAuditReport {
  const c1 = checkKvImmutabilityAndBounds(branch, weights, faultContext);
  const c2 = checkSphereAndBallBounds(branch, weights, faultContext);
  const c3 = checkTiledReadout1Ulp(branch, weights);
  const c4 = checkUnsteeredSelfConditioning(branch, faultContext);
  const c5 = checkMaskPairParity(branch, weights, faultContext);
  const c6 = checkSnrPrimeModeDExclusive(branch, weights, faultContext);

  const checks: readonly SigmaInvariantCheckResult[] = Object.freeze([c1, c2, c3, c4, c5, c6]);
  const failedIds: SigmaInvariantId[] = [];
  let passCount = 0;
  for (let i = 0; i < checks.length; i++) {
    if (checks[i].passed) {
      passCount += 1;
    } else {
      failedIds.push(checks[i].id);
    }
  }

  const checksById: Readonly<Record<SigmaInvariantId, SigmaInvariantCheckResult>> = Object.freeze({
    kv_immutability_and_bounds: c1,
    sphere_and_ball_bounds: c2,
    tiled_readout_1ulp: c3,
    unsteered_self_conditioning: c4,
    mask_pair_parity: c5,
    snr_prime_mode_d_exclusive: c6,
  });

  return Object.freeze({
    branchId: branch.branchId,
    modelScale: branch.modelScale,
    weightHash: weights.weightHash,
    coord: branch.lastCoord,
    allPassed: failedIds.length === 0,
    passCount,
    totalCount: 6,
    failedIds: Object.freeze(failedIds),
    checks,
    checksById,
  });
}

// ============================================================================
// EXACT `Set<ArrayBufferLike>` SESSION RAM AUDITOR (`<= 12 MiB`, AUDIT §10.4)
// ============================================================================

function collectArrayBuffersRecursive(
  root: unknown,
  targetSet: Set<ArrayBufferLike>,
  visited: WeakSet<object>,
): void {
  if (root === null || root === undefined || typeof root !== 'object') {
    return;
  }

  if (ArrayBuffer.isView(root)) {
    targetSet.add(root.buffer);
    return;
  }

  if (root instanceof ArrayBuffer) {
    targetSet.add(root);
    return;
  }

  if (typeof SharedArrayBuffer !== 'undefined' && root instanceof SharedArrayBuffer) {
    targetSet.add(root);
    return;
  }

  if (visited.has(root)) {
    return;
  }
  visited.add(root);

  if (Array.isArray(root)) {
    for (let i = 0; i < root.length; i++) {
      collectArrayBuffersRecursive(root[i], targetSet, visited);
    }
    return;
  }

  if (root instanceof Map) {
    for (const [k, v] of root.entries()) {
      collectArrayBuffersRecursive(k, targetSet, visited);
      collectArrayBuffersRecursive(v, targetSet, visited);
    }
    return;
  }

  if (root instanceof Set) {
    for (const v of root.values()) {
      collectArrayBuffersRecursive(v, targetSet, visited);
    }
    return;
  }

  const record = root as Record<string, unknown>;
  const keys = Object.keys(record);
  for (let i = 0; i < keys.length; i++) {
    collectArrayBuffersRecursive(record[keys[i]], targetSet, visited);
  }
}

function sumBufferSetBytes(buffers: ReadonlySet<ArrayBufferLike>): number {
  let total = 0;
  for (const buf of buffers) {
    total += buf.byteLength;
  }
  return total;
}

/**
 * Walks every `ArrayBufferView` / `ArrayBufferLike` across co-resident C1 + C2 weights,
 * all active branches (KV slabs, traces, logits, tail rails), and optional micro-fixture /
 * atlas mirrors into a deduplicated `Set<ArrayBufferLike>` (`Audit §10.4`).
 */
export function auditSigmaSessionMemory(
  session: SigmaSession,
  extraBuffers?: unknown,
): SigmaSessionMemoryAudit {
  const weightBuffers = new Set<ArrayBufferLike>();
  const branchBuffers = new Set<ArrayBufferLike>();
  const extraBufferSet = new Set<ArrayBufferLike>();

  // 1. Co-resident C1 + C2 weights.
  collectArrayBuffersRecursive(session.weights.c1, weightBuffers, new WeakSet<object>());
  collectArrayBuffersRecursive(session.weights.c2, weightBuffers, new WeakSet<object>());

  // 2. All active branches (KV slabs, traces, tail rails, cached logits).
  const branchVisited = new WeakSet<object>();
  for (const branch of session.branches.values()) {
    collectArrayBuffersRecursive(branch, branchBuffers, branchVisited);
  }

  // 3. Optional extra buffers (e.g. micro-fixtures, RG32F atlas CPU mirrors).
  if (extraBuffers !== undefined && extraBuffers !== null) {
    collectArrayBuffersRecursive(extraBuffers, extraBufferSet, new WeakSet<object>());
  }

  // Partition unique buffers cleanly with zero double-counting.
  const allBuffers = new Set<ArrayBufferLike>();
  let weightsBytes = 0;
  for (const buf of weightBuffers) {
    allBuffers.add(buf);
    weightsBytes += buf.byteLength;
  }

  let kvAndBranchesBytes = 0;
  for (const buf of branchBuffers) {
    if (!allBuffers.has(buf)) {
      allBuffers.add(buf);
      kvAndBranchesBytes += buf.byteLength;
    }
  }

  let extraBytes = 0;
  for (const buf of extraBufferSet) {
    if (!allBuffers.has(buf)) {
      allBuffers.add(buf);
      extraBytes += buf.byteLength;
    }
  }

  const totalBytes = sumBufferSetBytes(allBuffers);
  const totalMiB = totalBytes / (1024 * 1024);

  return Object.freeze({
    totalBytes,
    totalMiB,
    weightsBytes,
    kvAndBranchesBytes,
    extraBytes,
    uniqueBuffers: allBuffers.size,
    ceilingBytes: SIGMA_SESSION_RAM_CEILING_BYTES,
    within12MiBCeiling: totalBytes <= SIGMA_SESSION_RAM_CEILING_BYTES,
  });
}

// ============================================================================
// 6 ICONIC BOUNDARY FAULT BREAKERS RUNNER (ISOLATED FORK VS. HEALTHY ORACLE)
// ============================================================================

function resolveHealthyFaultSourceBranch(
  session: SigmaSession,
  faultId: SigmaFaultBreakerId,
  explicitSourceBranchId?: string,
): SigmaBranchState {
  if (explicitSourceBranchId !== undefined) {
    const requested = session.getBranch(explicitSourceBranchId);
    if (!requested) {
      throw new RangeError(
        `Cannot run fault breaker "${faultId}": unknown branch "${explicitSourceBranchId}".`,
      );
    }
    if (requested.isFaultBranch) {
      throw new RangeError(
        `Cannot run fault breaker "${faultId}": branch "${explicitSourceBranchId}" is a Fault Lab branch and cannot be cloned as the Healthy Oracle. Supply a healthy branchId or omit sourceBranchId.`,
      );
    }
    return requested;
  }

  // When sourceBranchId is omitted, never clone an active Fault Lab branch as the Healthy Oracle:
  // walk up parentBranchId, then fall back to primaryBranchId or the first healthy branch.
  const visited = new Set<string>();
  let cursor: SigmaBranchState | undefined = session.getBranch(session.activeBranchId);
  while (cursor !== undefined && cursor.isFaultBranch && !visited.has(cursor.branchId)) {
    visited.add(cursor.branchId);
    cursor = cursor.parentBranchId !== null ? session.getBranch(cursor.parentBranchId) : undefined;
  }
  if (cursor !== undefined && !cursor.isFaultBranch) {
    return cursor;
  }

  const primary = session.getBranch(session.primaryBranchId);
  if (primary !== undefined && !primary.isFaultBranch) {
    return primary;
  }

  for (const candidate of session.branches.values()) {
    if (!candidate.isFaultBranch) {
      return candidate;
    }
  }

  throw new RangeError(
    `Cannot run fault breaker "${faultId}": no healthy source branch exists in session.`,
  );
}

function prepareIsolatedFaultPair(
  session: SigmaSession,
  faultId: SigmaFaultBreakerId,
  opts?: SigmaFaultComparisonOptions,
): {
  readonly sourceBranch: SigmaBranchState;
  readonly weights: SigmaWeights;
  readonly oracleBranch: SigmaBranchState;
  readonly faultBranch: SigmaBranchState;
  readonly faultSeed: number;
} {
  const sourceBranch = resolveHealthyFaultSourceBranch(session, faultId, opts?.sourceBranchId);
  const weights = session.getWeightsForScale(sourceBranch.modelScale);
  const breaker = SIGMA_FAULT_BREAKERS[faultId];

  const oracleBranch = cloneBranchStateIsolated(
    sourceBranch,
    `${sourceBranch.branchId}__oracle_${faultId}`,
    `Healthy Oracle (${breaker.title})`,
    {
      isFaultBranch: false,
      activeFaultId: null,
      createdOrder: -1,
      weights,
    },
  );
  const faultBranch = cloneBranchStateIsolated(
    sourceBranch,
    `${sourceBranch.branchId}__fault_${faultId}`,
    `Fault Lab (${breaker.title})`,
    {
      isFaultBranch: true,
      activeFaultId: faultId,
      createdOrder: -2,
      weights,
    },
  );

  // Ensure both isolated clones have a clean non-empty prefix with headroom for the fault probe
  // while leaving `sourceBranch` 100% untouched.
  const minPrefix = DEFAULT_FAULT_LAB_PROMPT.length;
  const neededHeadroom = weights.config.blockSize + 6;
  const maxAllowedStart = Math.max(minPrefix, oracleBranch.kvCache.capacity - neededHeadroom);

  if (oracleBranch.pendingCleanTokenIds.length > 0) {
    const prompt = sourceBranch.committedTokens.slice(0, maxAllowedStart);
    prefillBranchInPlace(oracleBranch, prompt, weights, true);
    prefillBranchInPlace(faultBranch, prompt, weights, true);
  }
  if (oracleBranch.kvCache.materializedLen === 0) {
    prefillBranchInPlace(oracleBranch, DEFAULT_FAULT_LAB_PROMPT, weights, true);
    prefillBranchInPlace(faultBranch, DEFAULT_FAULT_LAB_PROMPT, weights, true);
  } else if (oracleBranch.kvCache.materializedLen > maxAllowedStart) {
    const trimmedPrompt =
      sourceBranch.promptTokenIds.length > 0
        ? sourceBranch.promptTokenIds.slice(0, Math.min(sourceBranch.promptTokenIds.length, maxAllowedStart))
        : DEFAULT_FAULT_LAB_PROMPT;
    prefillBranchInPlace(oracleBranch, trimmedPrompt, weights, true);
    prefillBranchInPlace(faultBranch, trimmedPrompt, weights, true);
  }

  // Clear pending bonus on isolated clones before non-Mode-C probes if any, keeping clean prefix materialized.
  if (oracleBranch.pendingBonusTokenId !== null && faultId !== 'mode_c_kv_over_retain') {
    const cleanPrompt =
      oracleBranch.promptTokenIds.length > 0 ? oracleBranch.promptTokenIds : DEFAULT_FAULT_LAB_PROMPT;
    prefillBranchInPlace(oracleBranch, cleanPrompt, weights, true);
    prefillBranchInPlace(faultBranch, cleanPrompt, weights, true);
  }

  const faultSeed =
    opts?.seed ?? deriveSigmaSeed(sourceBranch.crnSeed, 'fault_lab', faultId, weights.scale);

  return { sourceBranch, weights, oracleBranch, faultBranch, faultSeed };
}

function runSteeredFeedbackLeakFault(
  oracleBranch: SigmaBranchState,
  faultBranch: SigmaBranchState,
  weights: SigmaWeights,
  faultSeed: number,
): {
  readonly oracleSnapshot: SigmaFaultSnapshot;
  readonly faultSnapshot: SigmaFaultSnapshot;
  readonly deltaMagnitude: number;
  readonly faultContext: SigmaInvariantFaultContext;
} {
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const lPrime = cfg.blockSize;
  const w = 2.5;
  const tau = 0.7;

  const grid = buildTimeGrid('G2_uniform_gamma', 2, weights.bernsteinIncrements, weights.gammaBounds);
  const g0 = grid.gammas[0];
  const g1 = grid.gammas[1];
  const g2 = grid.gammas[2];
  const a0 = alphaFromGammaFp64(g0);
  const s0 = sigmaFromGammaFp64(g0);
  const a1 = alphaFromGammaFp64(g1);
  const s1 = sigmaFromGammaFp64(g1);

  const prng = createSigmaPrng(faultSeed);
  const z0 = prng.fillGaussianF64(new Float64Array(lPrime * dE), 1.0);
  const zeroFb = new Float32Array(lPrime * dE);

  const runPackedM3Step = (
    branch: SigmaBranchState,
    zIn: Float64Array,
    eFbIn: Float32Array,
    gammaVal: number,
    useSc: boolean,
  ): {
    readonly readoutC: ReturnType<typeof denseReadoutFp64Acc>;
    readonly readoutU: ReturnType<typeof denseReadoutFp64Acc>;
    readonly allowedPairs: number;
  } => {
    const T = branch.kvCache.materializedLen;
    const l0 = assembleLayer0Continuous(zIn, eFbIn, gammaVal, useSc, weights);
    const mask = buildSigmaAttentionMask({
      kind: 'M3',
      cachedPrefixLen: T,
      blockSize: lPrime,
    });
    const packed = new Float32Array(2 * lPrime * d);
    packed.set(l0.hCond, 0);
    packed.set(l0.hUncond, lPrime * d);
    const pos = new Int32Array(2 * lPrime);
    for (let i = 0; i < lPrime; i++) {
      pos[i] = T + i;
      pos[lPrime + i] = i;
    }
    const bb = runBackboneForward({
      weights,
      inputHidden: packed,
      mask,
      positionIds: pos,
      kvCache: T > 0 ? branch.kvCache : null,
    });
    const alpha = alphaFromGammaFp64(gammaVal);
    const sigma = sigmaFromGammaFp64(gammaVal);
    const readoutC = denseReadoutFp64Acc({
      hidden: bb.finalHidden.subarray(0, lPrime * d),
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT: zIn,
      alphaT: alpha,
      sigmaT: sigma,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: branch.policy.disableOutputPrior,
    });
    const readoutU = denseReadoutFp64Acc({
      hidden: bb.finalHidden.subarray(lPrime * d, 2 * lPrime * d),
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT: zIn,
      alphaT: alpha,
      sigmaT: sigma,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: branch.policy.disableOutputPrior,
    });
    return { readoutC, readoutU, allowedPairs: mask.allowedPairs };
  };

  // Step 0: shared across both oracle and fault (e_fb = 0).
  const step0 = runPackedM3Step(oracleBranch, z0, zeroFb, g0, true);
  const eHat0 = new Float64Array(lPrime * dE);
  for (let s = 0; s < lPrime; s++) {
    const off = s * dE;
    const steered = computeAffineSteering(
      step0.readoutC.expectedEmbed.subarray(off, off + dE),
      step0.readoutU.expectedEmbed.subarray(off, off + dE),
      z0.subarray(off, off + dE),
      a0,
      w,
      tau,
    );
    eHat0.set(steered.eHat, off);
  }
  const z1Res = stepSamplerFp64('U2_ddim', z0, eHat0, g0, g1, {
    tau,
    tauAlreadyApplied: true,
    latentDim: dE,
  });

  // Step 1: Oracle carries UNSTEERED e_c; Fault illegally carries STEERED e_hat!
  const oracleEFb1 = Float32Array.from(step0.readoutC.expectedEmbed);
  const faultEFb1 = Float32Array.from(eHat0);

  const oracleStep1 = runPackedM3Step(oracleBranch, z1Res.zNext, oracleEFb1, g1, true);
  const faultStep1 = runPackedM3Step(faultBranch, z1Res.zNext, faultEFb1, g1, true);

  const buildMiniStep = (
    branch: SigmaBranchState,
    stepIdx: number,
    gammaT: number,
    gammaS: number,
    zTIn: Float64Array,
    eFbIn: Float32Array,
    readoutC: ReturnType<typeof denseReadoutFp64Acc>,
    readoutU: ReturnType<typeof denseReadoutFp64Acc>,
    eHat: Float64Array,
    zNext: Float64Array,
    allowedPairs: number,
  ): SigmaModeAStepSnapshot => ({
    stepIndex: stepIdx,
    t: stepIdx === 0 ? 1.0 : 0.5,
    s: stepIdx === 0 ? 0.5 : 0.0,
    gammaT,
    gammaS,
    coord: buildBranchCoord(branch, weights, { mode: 'A', gamma: gammaT, streamBranch: 'C' }),
    zT: Float64Array.from(zTIn),
    eFbIn: Float32Array.from(eFbIn),
    eCond: Float32Array.from(readoutC.expectedEmbed),
    eUncond: Float32Array.from(readoutU.expectedEmbed),
    eHat: Float64Array.from(eHat),
    zNext: Float64Array.from(zNext),
    probs: readoutC.probs,
    argmaxTokenIds: readoutC.argmaxTokenIds,
    maxProbs: readoutC.maxProbs,
    expectedEmbedNorms: readoutC.expectedEmbedNorms,
    signFlip: z1Res.signFlip,
    maskKind: 'M3',
    allowedPairs,
    contractionRows: 2 * lPrime,
  });

  const oracleHat1 = Float64Array.from(oracleStep1.readoutC.expectedEmbed);
  const faultHat1 = Float64Array.from(faultStep1.readoutC.expectedEmbed);
  const oracleZ2 = stepSamplerFp64('U2_ddim', z1Res.zNext, oracleHat1, g1, g2, {
    tau,
    tauAlreadyApplied: true,
    latentDim: dE,
  });
  const faultZ2 = stepSamplerFp64('U2_ddim', z1Res.zNext, faultHat1, g1, g2, {
    tau,
    tauAlreadyApplied: true,
    latentDim: dE,
  });

  // Attach genuine 2-step traces so `assertSpecInvariants` inspects `steps[1].eFbIn` vs `steps[0].eCond` directly!
  const attachTrace = (
    branch: SigmaBranchState,
    eFb1: Float32Array,
    step1Out: typeof oracleStep1,
    eHat1: Float64Array,
    z2Out: typeof oracleZ2,
  ): void => {
    const s0Snap = buildMiniStep(
      branch,
      0,
      g0,
      g1,
      z0,
      zeroFb,
      step0.readoutC,
      step0.readoutU,
      eHat0,
      z1Res.zNext,
      step0.allowedPairs,
    );
    const s1Snap = buildMiniStep(
      branch,
      1,
      g1,
      g2,
      z1Res.zNext,
      eFb1,
      step1Out.readoutC,
      step1Out.readoutU,
      eHat1,
      z2Out.zNext,
      step1Out.allowedPairs,
    );
    branch.lastModeATrace = {
      mode: 'A',
      scale: weights.scale,
      weightHash: weights.weightHash,
      windowIndex: branch.windowIndex,
      sampler: 'U2_ddim',
      timeGrid: 'G2_uniform_gamma',
      dmdVariant: null,
      blockSize: lPrime,
      commitStride: lPrime,
      committedCount: lPrime,
      guidanceScale: w,
      scoreTemp: tau,
      numSteps: 2,
      policy: branch.policy,
      steps: Object.freeze([
        {
          ...s0Snap,
          gamma: g0,
          alpha: a0,
          sigma: s0,
          eC: s0Snap.eCond,
          eU: s0Snap.eUncond,
          topK: Object.freeze([]),
          headLogits: step0.readoutC.headLogits,
          layer0WeirDelta: 0.0,
        },
        {
          ...s1Snap,
          gamma: g1,
          alpha: a1,
          sigma: s1,
          eC: s1Snap.eCond,
          eU: s1Snap.eUncond,
          topK: Object.freeze([]),
          headLogits: step1Out.readoutC.headLogits,
          layer0WeirDelta: 0.0,
        },
      ]),
      terminalReadout: step1Out.readoutC,
      committedTokenIds: step1Out.readoutC.argmaxTokenIds,
      discardedLookaheadTokenIds: new Int32Array(0),
      stabilization: Object.freeze([]),
      totalForwardPasses: 2,
      nominalNfePerToken: 2 / lPrime,
      trueNfePerToken: 3 / lPrime,
      trajectorySource: 'ExactMiniature',
      cleanCommitMode: 'none',
      layerNLPrunedCleanRows: 0,
      terminalUncondDiscarded: false,
      finalZT: z2Out.zNext,
      finalEFb: Float32Array.from(step1Out.readoutC.expectedEmbed),
      terminalGamma: g2,
      dmdInitNoiseScale: null,
      dmdSelfCondFlag: null,
    };
  };

  attachTrace(oracleBranch, oracleEFb1, oracleStep1, oracleHat1, oracleZ2);
  attachTrace(faultBranch, faultEFb1, faultStep1, faultHat1, faultZ2);

  const feedbackLeakMaxAbs = maxAbsDiffArrays(faultEFb1, oracleEFb1);
  const feedbackLeakL2 = l2DiffArrays(faultEFb1, oracleEFb1);
  const step1LogitDeltaMax = maxAbsDiffArrays(
    faultStep1.readoutC.posteriorLogits,
    oracleStep1.readoutC.posteriorLogits,
  );
  const step1EmbedDeltaL2 = l2DiffArrays(
    faultStep1.readoutC.expectedEmbed,
    oracleStep1.readoutC.expectedEmbed,
  );
  const oracleFbNorm = l2NormSlice(oracleEFb1, 0, dE);
  const faultFbNorm = l2NormSlice(faultEFb1, 0, dE);
  const deltaMagnitude = Math.max(feedbackLeakL2, step1LogitDeltaMax);

  return {
    oracleSnapshot: Object.freeze({
      role: 'healthy_oracle',
      branchId: oracleBranch.branchId,
      label: oracleBranch.label,
      kvMaterializedLen: oracleBranch.kvCache.materializedLen,
      committedLen: oracleBranch.kvCache.committedLen,
      pairCount: step0.allowedPairs + oracleStep1.allowedPairs,
      metrics: Object.freeze({
        guidanceScale: w,
        scoreTemp: tau,
        step1FeedbackSlot0Norm: oracleFbNorm,
        feedbackDeltaVsUnsteeredEC: 0.0,
        step1LogitDeltaVsOracle: 0.0,
      }),
      vectorSample: Object.freeze(Array.from(oracleEFb1.subarray(0, Math.min(8, dE)))),
      summary: `Healthy Oracle carried unsteered e_c into e_fb (||e_fb[0]||=${oracleFbNorm.toFixed(4)} <= 1.0, 0.000000 leak).`,
    }),
    faultSnapshot: Object.freeze({
      role: 'fault_breaker',
      branchId: faultBranch.branchId,
      label: faultBranch.label,
      kvMaterializedLen: faultBranch.kvCache.materializedLen,
      committedLen: faultBranch.kvCache.committedLen,
      pairCount: step0.allowedPairs + faultStep1.allowedPairs,
      metrics: Object.freeze({
        guidanceScale: w,
        scoreTemp: tau,
        step1FeedbackSlot0Norm: faultFbNorm,
        feedbackLeakMaxAbs,
        feedbackLeakL2,
        step1LogitDeltaMax,
        step1EmbedDeltaL2,
      }),
      vectorSample: Object.freeze(Array.from(faultEFb1.subarray(0, Math.min(8, dE)))),
      summary: `Fault leaked steered e_hat (w=2.5, tau=0.7) into e_fb (||e_fb[0]||=${faultFbNorm.toFixed(4)}, logitDelta=${step1LogitDeltaMax.toFixed(4)}).`,
    }),
    deltaMagnitude,
    faultContext: {
      activeFaultId: 'steered_feedback_leak',
      steeredFeedbackMaxAbsDelta: feedbackLeakMaxAbs,
    },
  };
}

function runPostExpectationUnitNormFault(
  oracleBranch: SigmaBranchState,
  faultBranch: SigmaBranchState,
  weights: SigmaWeights,
  faultSeed: number,
): {
  readonly oracleSnapshot: SigmaFaultSnapshot;
  readonly faultSnapshot: SigmaFaultSnapshot;
  readonly deltaMagnitude: number;
  readonly faultContext: SigmaInvariantFaultContext;
} {
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const lPrime = cfg.blockSize;
  const gammaMid = 0.5 * (weights.gammaBounds[0] + weights.gammaBounds[1]);
  const alphaMid = alphaFromGammaFp64(gammaMid);
  const sigmaMid = sigmaFromGammaFp64(gammaMid);

  const prng = createSigmaPrng(faultSeed);
  const zT = prng.fillGaussianF64(new Float64Array(lPrime * dE), 1.0);
  const T = oracleBranch.kvCache.materializedLen;
  const l0 = assembleLayer0Continuous(zT, null, gammaMid, false, weights);
  const mask = buildSigmaAttentionMask({
    kind: 'M2',
    cachedPrefixLen: T,
    blockSize: lPrime,
  });
  const pos = new Int32Array(lPrime);
  for (let i = 0; i < lPrime; i++) {
    pos[i] = T + i;
  }
  const bb = runBackboneForward({
    weights,
    inputHidden: l0.hCond,
    mask,
    positionIds: pos,
    kvCache: T > 0 ? oracleBranch.kvCache : null,
  });
  const readout = denseReadoutFp64Acc({
    hidden: bb.finalHidden,
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alphaMid,
    sigmaT: sigmaMid,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: oracleBranch.policy.disableOutputPrior,
  });

  // Healthy Oracle retains unnormalized interior convex-hull expectation `e_c in B^16`.
  const oracleEC = Float32Array.from(readout.expectedEmbed);
  // Fault forces every slot onto `S^15`: `e_c <- e_c / ||e_c||_2`!
  const faultEC = new Float32Array(lPrime * dE);
  let oracleMeanNorm = 0.0;
  let faultMeanNorm = 0.0;
  let meanEntropy = 0.0;

  for (let s = 0; s < lPrime; s++) {
    const off = s * dE;
    const norm = l2NormSlice(oracleEC, off, dE);
    oracleMeanNorm += norm;
    meanEntropy += readout.entropies[s];
    const inv = norm > 1e-12 ? 1.0 / norm : 0.0;
    for (let j = 0; j < dE; j++) {
      faultEC[off + j] = norm > 1e-12 ? oracleEC[off + j] * inv : (j === 0 ? 1.0 : 0.0);
    }
    faultMeanNorm += l2NormSlice(faultEC, off, dE);
  }
  oracleMeanNorm /= lPrime;
  faultMeanNorm /= lPrime;
  meanEntropy /= lPrime;

  // Propagate both through Layer-0 self-conditioning to measure downstream hidden corruption.
  const l0OracleNext = assembleLayer0Continuous(zT, oracleEC, gammaMid, true, weights);
  const l0FaultNext = assembleLayer0Continuous(zT, faultEC, gammaMid, true, weights);
  const layer0HiddenDelta = l2DiffArrays(l0FaultNext.hCond, l0OracleNext.hCond);
  const embedDeltaL2 = l2DiffArrays(faultEC, oracleEC);
  const radialInflation = faultMeanNorm - oracleMeanNorm;

  return {
    oracleSnapshot: Object.freeze({
      role: 'healthy_oracle',
      branchId: oracleBranch.branchId,
      label: oracleBranch.label,
      kvMaterializedLen: oracleBranch.kvCache.materializedLen,
      committedLen: oracleBranch.kvCache.committedLen,
      pairCount: mask.allowedPairs,
      metrics: Object.freeze({
        meanExpectedEmbedNorm: oracleMeanNorm,
        meanPosteriorEntropyNats: meanEntropy,
        radialInflation: 0.0,
        downstreamLayer0Delta: 0.0,
      }),
      vectorSample: Object.freeze(Array.from(oracleEC.subarray(0, Math.min(8, dE)))),
      summary: `Healthy Oracle keeps interior e_c inside B^16 (mean ||e_c||=${oracleMeanNorm.toFixed(4)} < 1.0 at H=${meanEntropy.toFixed(2)} nats).`,
    }),
    faultSnapshot: Object.freeze({
      role: 'fault_breaker',
      branchId: faultBranch.branchId,
      label: faultBranch.label,
      kvMaterializedLen: faultBranch.kvCache.materializedLen,
      committedLen: faultBranch.kvCache.committedLen,
      pairCount: mask.allowedPairs,
      metrics: Object.freeze({
        meanExpectedEmbedNorm: faultMeanNorm,
        meanPosteriorEntropyNats: meanEntropy,
        radialInflation,
        embedDeltaL2,
        downstreamLayer0Delta: layer0HiddenDelta,
      }),
      vectorSample: Object.freeze(Array.from(faultEC.subarray(0, Math.min(8, dE)))),
      summary: `Fault radially normalized e_c onto S^15 (mean ||e_c||=${faultMeanNorm.toFixed(4)}, inflation=+${radialInflation.toFixed(4)}, L0 delta=${layer0HiddenDelta.toFixed(4)}).`,
    }),
    deltaMagnitude: Math.max(embedDeltaL2, Math.abs(radialInflation)),
    faultContext: {
      activeFaultId: 'post_expectation_unit_norm',
      forcedUnitNormOnInterior: true,
      observedExpectedEmbeds: faultEC,
      observedMaxProbs: readout.maxProbs,
    },
  };
}

function runM3PrefixLeakToUFault(
  oracleBranch: SigmaBranchState,
  faultBranch: SigmaBranchState,
  weights: SigmaWeights,
  faultSeed: number,
): {
  readonly oracleSnapshot: SigmaFaultSnapshot;
  readonly faultSnapshot: SigmaFaultSnapshot;
  readonly deltaMagnitude: number;
  readonly faultContext: SigmaInvariantFaultContext;
} {
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const lPrime = cfg.blockSize;
  const T = oracleBranch.kvCache.materializedLen;
  const gamma1 = weights.gammaBounds[1];
  const alpha1 = alphaFromGammaFp64(gamma1);
  const sigma1 = sigmaFromGammaFp64(gamma1);

  const prng = createSigmaPrng(faultSeed);
  const zT = prng.fillGaussianF64(new Float64Array(lPrime * dE), 1.0);
  const l0 = assembleLayer0Continuous(zT, null, gamma1, false, weights);

  const packed = new Float32Array(2 * lPrime * d);
  packed.set(l0.hCond, 0);
  packed.set(l0.hUncond, lPrime * d);
  const pos = new Int32Array(2 * lPrime);
  for (let i = 0; i < lPrime; i++) {
    pos[i] = T + i;
    pos[lPrime + i] = i;
  }

  // Healthy Oracle: canonical packed M3 (1x prefix conservation; U attends ONLY to U).
  const oracleMask = buildSigmaAttentionMask({
    kind: 'M3',
    cachedPrefixLen: T,
    blockSize: lPrime,
  });
  const oracleBb = runBackboneForward({
    weights,
    inputHidden: packed,
    mask: oracleMask,
    positionIds: pos,
    kvCache: oracleBranch.kvCache,
  });
  const oracleUncondReadout = denseReadoutFp64Acc({
    hidden: oracleBb.finalHidden.subarray(lPrime * d, 2 * lPrime * d),
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alpha1,
    sigmaT: sigma1,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: oracleBranch.policy.disableOutputPrior,
  });

  // Fault Branch: leaky M3_alt (U attends cached clean prefix 0..T-1 AND U -> +L' * T extra pairs!).
  const faultMask = buildSigmaAttentionMask({
    kind: 'M3_alt',
    cachedPrefixLen: T,
    blockSize: lPrime,
  });
  const faultBb = runBackboneForward({
    weights,
    inputHidden: packed,
    mask: faultMask,
    positionIds: pos,
    kvCache: faultBranch.kvCache,
  });
  const faultUncondReadout = denseReadoutFp64Acc({
    hidden: faultBb.finalHidden.subarray(lPrime * d, 2 * lPrime * d),
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alpha1,
    sigmaT: sigma1,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: faultBranch.policy.disableOutputPrior,
  });

  const extraPrefixPairs = faultMask.allowedPairs - oracleMask.allowedPairs;
  const uncondLogitDeltaMax = maxAbsDiffArrays(
    faultUncondReadout.posteriorLogits,
    oracleUncondReadout.posteriorLogits,
  );
  const uncondEmbedDeltaL2 = l2DiffArrays(
    faultUncondReadout.expectedEmbed,
    oracleUncondReadout.expectedEmbed,
  );

  return {
    oracleSnapshot: Object.freeze({
      role: 'healthy_oracle',
      branchId: oracleBranch.branchId,
      label: oracleBranch.label,
      kvMaterializedLen: oracleBranch.kvCache.materializedLen,
      committedLen: oracleBranch.kvCache.committedLen,
      pairCount: oracleMask.allowedPairs,
      metrics: Object.freeze({
        prefixLenT: T,
        blockSize: lPrime,
        allowedPairs: oracleMask.allowedPairs,
        extraPrefixPairs: 0,
        preservesSinglePrefixRead: 1,
      }),
      vectorSample: Object.freeze(
        Array.from(oracleUncondReadout.expectedEmbed.subarray(0, Math.min(8, dE))),
      ),
      summary: `Healthy Oracle M3 enforces 1x prefix conservation (${oracleMask.allowedPairs} pairs; 0 U -> prefix reads).`,
    }),
    faultSnapshot: Object.freeze({
      role: 'fault_breaker',
      branchId: faultBranch.branchId,
      label: faultBranch.label,
      kvMaterializedLen: faultBranch.kvCache.materializedLen,
      committedLen: faultBranch.kvCache.committedLen,
      pairCount: faultMask.allowedPairs,
      metrics: Object.freeze({
        prefixLenT: T,
        blockSize: lPrime,
        allowedPairs: faultMask.allowedPairs,
        extraPrefixPairs,
        preservesSinglePrefixRead: 0,
        uncondLogitDeltaMax,
        uncondEmbedDeltaL2,
      }),
      vectorSample: Object.freeze(
        Array.from(faultUncondReadout.expectedEmbed.subarray(0, Math.min(8, dE))),
      ),
      summary: `Fault leaked prefix 0..${T - 1} into U (+${extraPrefixPairs} pairs = +L_prime*T; U-logit delta=${uncondLogitDeltaMax.toFixed(4)}).`,
    }),
    deltaMagnitude: Math.max(extraPrefixPairs, uncondLogitDeltaMax),
    faultContext: {
      activeFaultId: 'm3_prefix_leak_to_u',
      m3PrefixLeakPairs: extraPrefixPairs,
    },
  };
}

function runModeCKvOverRetainFault(
  oracleBranch: SigmaBranchState,
  faultBranch: SigmaBranchState,
  weights: SigmaWeights,
  faultSeed: number,
): {
  readonly oracleSnapshot: SigmaFaultSnapshot;
  readonly faultSnapshot: SigmaFaultSnapshot;
  readonly deltaMagnitude: number;
  readonly faultContext: SigmaInvariantFaultContext;
} {
  const cfg = weights.config;
  const lPrime = cfg.blockSize;
  const dE = cfg.latentDim;

  const prng = createSigmaPrng(faultSeed);
  const sharedNoiseZ1 = prng.fillGaussianF64(new Float64Array(lPrime * dE), 1.0);

  // Healthy Oracle: canonical lazy Mode C III-A round retaining strictly +a accepted draft KV slots!
  const oracleRound = runModeCRound({
    weights,
    kvCache: oracleBranch.kvCache,
    policy: oracleBranch.policy,
    schedule: 'III-A',
    pendingBonusTokenId: oracleBranch.pendingBonusTokenId,
    prefixLastLogits: oracleBranch.prefixLastLogits,
    blockSize: lPrime,
    roundIndex: 1,
    draftNoiseZ1: sharedNoiseZ1,
  });
  oracleBranch.lastModeCRound = snapshotModeC(oracleRound);
  oracleBranch.pendingBonusTokenId = oracleRound.bonusTokenId;
  for (let i = 0; i < oracleRound.scissor.emittedTokenIds.length; i++) {
    oracleBranch.committedTokens.push(oracleRound.scissor.emittedTokenIds[i]);
  }
  oracleBranch.lastCoord = oracleRound.coord;

  // Fault Branch: runs identical Mode C Pass-1 draft + Pass-2 causal verify,
  // then ILLEGALLY retains +(a + 1) KV slots (leaving the rejected draft token K/V in slot tCurr + a)!
  const faultRound = runModeCRound({
    weights,
    kvCache: faultBranch.kvCache,
    policy: faultBranch.policy,
    schedule: 'III-A',
    pendingBonusTokenId: faultBranch.pendingBonusTokenId,
    prefixLastLogits: faultBranch.prefixLastLogits,
    blockSize: lPrime,
    roundIndex: 1,
    draftNoiseZ1: sharedNoiseZ1,
  });
  faultBranch.lastModeCRound = snapshotModeC(faultRound);
  faultBranch.pendingBonusTokenId = faultRound.bonusTokenId;
  for (let i = 0; i < faultRound.scissor.emittedTokenIds.length; i++) {
    faultBranch.committedTokens.push(faultRound.scissor.emittedTokenIds[i]);
  }

  // Now re-compute Pass-2 verify KV for the rejected draft slot `a` (or fallback mismatched token)
  // and illegally over-retain it at slot `tCurr + a` (`+(a + 1)` instead of `+a`)!
  const a = faultRound.acceptedLen;
  const tCurr = faultRound.tCurr;
  const rejectedSlotIdx = Math.min(a, lPrime - 1);
  const rejectedTokenId =
    a < lPrime
      ? faultRound.draftTokenIds[rejectedSlotIdx]
      : (faultRound.bonusTokenId + 1) % cfg.vocabSize;

  const overPos = tCurr + a;
  const overInput = embedCleanTokens([rejectedTokenId], weights);
  const overMask = buildSigmaAttentionMask({
    kind: 'M1',
    cachedPrefixLen: overPos,
    qRows: 1,
  });
  const overBb = runBackboneForward({
    weights,
    inputHidden: overInput,
    mask: overMask,
    positionIds: new Int32Array([overPos]),
    kvCache: overPos > 0 ? faultBranch.kvCache : null,
  });
  appendKvCacheSlab(faultBranch.kvCache, overBb.keys, overBb.values, 1, {
    rowOffset: 0,
    tokenIds: [rejectedTokenId],
    positionIds: [overPos],
    advanceCommitted: false,
  });
  faultBranch.lastCoord = buildBranchCoord(faultBranch, weights, {
    mode: 'C',
    streamBranch: 'R',
    gamma: faultRound.gamma1,
  });

  // Measure immediate downstream logit corruption on a subsequent AR query (comparing oracle vs fault).
  const oracleProbeSlab = cloneKvCacheSlab(oracleBranch.kvCache, 'probe_oracle_c');
  const oracleBonusStep = runModeBStep(
    oracleRound.bonusTokenId,
    oracleProbeSlab,
    weights,
    oracleBranch.policy,
  );
  const faultProbeSlab = cloneKvCacheSlab(faultBranch.kvCache, 'probe_fault_c');
  const faultNextStep = runModeBStep(
    oracleRound.bonusTokenId,
    faultProbeSlab,
    weights,
    faultBranch.policy,
  );
  const nextLogitDeltaMax = maxAbsDiffArrays(faultNextStep.logits, oracleBonusStep.logits);
  const kvLenDelta = faultBranch.kvCache.materializedLen - oracleBranch.kvCache.materializedLen;
  const scissorCheck = evaluateModeCScissor(faultRound, null);

  return {
    oracleSnapshot: Object.freeze({
      role: 'healthy_oracle',
      branchId: oracleBranch.branchId,
      label: oracleBranch.label,
      kvMaterializedLen: oracleBranch.kvCache.materializedLen,
      committedLen: oracleBranch.kvCache.committedLen,
      pairCount: oracleRound.attentionPairs,
      metrics: Object.freeze({
        acceptedCountA: oracleRound.acceptedLen,
        kvRetainedCount: scissorCheck.kvRetainedCount,
        expectedMaterializedLen: tCurr + a,
        actualMaterializedLen: oracleBranch.kvCache.materializedLen,
        kvLenDelta: 0,
        downstreamLogitDeltaMax: 0.0,
      }),
      vectorSample: Object.freeze(Array.from(oracleBonusStep.logits.subarray(0, 8))),
      summary: `Healthy Oracle retained strictly +a (+${a}) KV slots (materializedLen=${oracleBranch.kvCache.materializedLen}, k_pend=1).`,
    }),
    faultSnapshot: Object.freeze({
      role: 'fault_breaker',
      branchId: faultBranch.branchId,
      label: faultBranch.label,
      kvMaterializedLen: faultBranch.kvCache.materializedLen,
      committedLen: faultBranch.kvCache.committedLen,
      pairCount: faultRound.attentionPairs,
      metrics: Object.freeze({
        acceptedCountA: faultRound.acceptedLen,
        kvRetainedCount: a + 1,
        expectedMaterializedLen: tCurr + a,
        actualMaterializedLen: faultBranch.kvCache.materializedLen,
        kvLenDelta,
        rejectedTokenId,
        bonusTokenId: faultRound.bonusTokenId,
        downstreamLogitDeltaMax: nextLogitDeltaMax,
      }),
      vectorSample: Object.freeze(Array.from(faultNextStep.logits.subarray(0, 8))),
      summary: `Fault over-retained +(a+1) (+${a + 1}) KV slots (materializedLen=${faultBranch.kvCache.materializedLen} vs ${oracleBranch.kvCache.materializedLen}, logitDelta=${nextLogitDeltaMax.toFixed(4)}).`,
    }),
    deltaMagnitude: Math.max(Math.abs(kvLenDelta), nextLogitDeltaMax),
    faultContext: {
      activeFaultId: 'mode_c_kv_over_retain',
      kvOverRetainedCount: Math.max(1, kvLenDelta),
    },
  };
}

function runPrematureLayerPruneFault(
  oracleBranch: SigmaBranchState,
  faultBranch: SigmaBranchState,
  weights: SigmaWeights,
  faultSeed: number,
): {
  readonly oracleSnapshot: SigmaFaultSnapshot;
  readonly faultSnapshot: SigmaFaultSnapshot;
  readonly deltaMagnitude: number;
  readonly faultContext: SigmaInvariantFaultContext;
} {
  const cfg = weights.config;
  const nL = cfg.numHiddenLayers;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const lPrime = cfg.blockSize;
  const kClean = DEFAULT_FAULT_CLEAN_APPEND.length;
  const T = oracleBranch.kvCache.materializedLen;
  const gamma1 = weights.gammaBounds[1];
  const alpha1 = alphaFromGammaFp64(gamma1);
  const sigma1 = sigmaFromGammaFp64(gamma1);

  const prng = createSigmaPrng(faultSeed);
  const zT = prng.fillGaussianF64(new Float64Array(lPrime * dE), 1.0);
  const cleanHidden = embedCleanTokens(DEFAULT_FAULT_CLEAN_APPEND, weights);
  const l0Noisy = assembleLayer0Continuous(zT, null, gamma1, false, weights);

  const fusedInput = new Float32Array((kClean + lPrime) * d);
  fusedInput.set(cleanHidden, 0);
  fusedInput.set(l0Noisy.hCond, kClean * d);

  const maskM4 = buildSigmaAttentionMask({
    kind: 'M4',
    cachedPrefixLen: T,
    cleanRows: kClean,
    blockSize: lPrime,
    includeUncond: false,
  });
  const posM4 = new Int32Array(kClean + lPrime);
  for (let i = 0; i < kClean; i++) {
    posM4[i] = T + i;
  }
  for (let i = 0; i < lPrime; i++) {
    posM4[kClean + i] = T + kClean + i;
  }

  // 1. Unpruned reference baseline.
  const refBb = runBackboneForward({
    weights,
    inputHidden: fusedInput,
    mask: maskM4,
    positionIds: posM4,
    kvCache: oracleBranch.kvCache,
    zeroOutPrunedRowMask: null,
  });
  const refReadout = denseReadoutFp64Acc({
    hidden: refBb.finalHidden.subarray(kClean * d, (kClean + lPrime) * d),
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alpha1,
    sigmaT: sigma1,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: oracleBranch.policy.disableOutputPrior,
  });

  // 2. Healthy Oracle: lawful Layer-N_L pruning on clean M4 rows [0, 1] -> EXACT 0.000000 delta!
  const oracleBb = runBackboneForward({
    weights,
    inputHidden: fusedInput,
    mask: maskM4,
    positionIds: posM4,
    kvCache: oracleBranch.kvCache,
    zeroOutPrunedRowMask: { layerIndex: nL, rowIndices: [0, 1] },
  });
  const oracleReadout = denseReadoutFp64Acc({
    hidden: oracleBb.finalHidden.subarray(kClean * d, (kClean + lPrime) * d),
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alpha1,
    sigmaT: sigma1,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: oracleBranch.policy.disableOutputPrior,
  });

  const oracleNoisyLogitDeltaVsRef = maxAbsDiffArrays(
    oracleReadout.posteriorLogits,
    refReadout.posteriorLogits,
  );
  const oracleLayerNLKvDeltaVsRef = Math.max(
    maxAbsDiffArrays(oracleBb.keys[nL - 1], refBb.keys[nL - 1], kClean * cfg.kvProjOutDim),
    maxAbsDiffArrays(oracleBb.values[nL - 1], refBb.values[nL - 1], kClean * cfg.kvProjOutDim),
  );

  // 3. Fault Branch: PREMATURE pruning at Layer-(N_L - 1) on clean M4 rows [0, 1]!
  const faultBb = runBackboneForward({
    weights,
    inputHidden: fusedInput,
    mask: maskM4,
    positionIds: posM4,
    kvCache: faultBranch.kvCache,
    zeroOutPrunedRowMask: { layerIndex: nL - 1, rowIndices: [0, 1] },
  });
  const faultReadout = denseReadoutFp64Acc({
    hidden: faultBb.finalHidden.subarray(kClean * d, (kClean + lPrime) * d),
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alpha1,
    sigmaT: sigma1,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: faultBranch.policy.disableOutputPrior,
  });

  const faultNoisyLogitDeltaMax = maxAbsDiffArrays(
    faultReadout.posteriorLogits,
    oracleReadout.posteriorLogits,
  );
  const faultLayerNLKvDeltaMax = Math.max(
    maxAbsDiffArrays(faultBb.keys[nL - 1], oracleBb.keys[nL - 1], kClean * cfg.kvProjOutDim),
    maxAbsDiffArrays(faultBb.values[nL - 1], oracleBb.values[nL - 1], kClean * cfg.kvProjOutDim),
  );

  // Also test Mode C III-A Row-0 pruning contrast (Row 0 MUST stay live at Layer N_L!).
  const modeCOracleProbe = runModeCRound({
    weights,
    kvCache: cloneKvCacheSlab(oracleBranch.kvCache, 'probe_mc_row0_ok'),
    policy: oracleBranch.policy,
    schedule: 'III-A',
    pendingBonusTokenId: DEFAULT_FAULT_CLEAN_APPEND[0],
    blockSize: lPrime,
    draftNoiseZ1: zT,
    zeroOutRow0LayerNLTest: false,
  });
  const modeCFaultProbe = runModeCRound({
    weights,
    kvCache: cloneKvCacheSlab(faultBranch.kvCache, 'probe_mc_row0_fault'),
    policy: faultBranch.policy,
    schedule: 'III-A',
    pendingBonusTokenId: DEFAULT_FAULT_CLEAN_APPEND[0],
    blockSize: lPrime,
    draftNoiseZ1: zT,
    zeroOutRow0LayerNLTest: true,
  });

  const deltaMagnitude = Math.max(faultNoisyLogitDeltaMax, faultLayerNLKvDeltaMax);

  return {
    oracleSnapshot: Object.freeze({
      role: 'healthy_oracle',
      branchId: oracleBranch.branchId,
      label: oracleBranch.label,
      kvMaterializedLen: oracleBranch.kvCache.materializedLen,
      committedLen: oracleBranch.kvCache.committedLen,
      pairCount: maskM4.allowedPairs,
      metrics: Object.freeze({
        prunedLayerIndex: nL,
        noisyLogitDeltaVsUnpruned: oracleNoisyLogitDeltaVsRef,
        layerNLKvDeltaVsUnpruned: oracleLayerNLKvDeltaVsRef,
        modeCRow0LogitsMaxAbs: modeCOracleProbe.row0LogitsMaxAbs,
      }),
      vectorSample: Object.freeze(Array.from(oracleReadout.posteriorLogits.subarray(0, 8))),
      summary: `Healthy Oracle Layer-${nL} clean-row prune achieved exact ${oracleNoisyLogitDeltaVsRef.toFixed(6)} noisy/KV delta (Mode C Row-0 live max|logit|=${modeCOracleProbe.row0LogitsMaxAbs.toFixed(4)}).`,
    }),
    faultSnapshot: Object.freeze({
      role: 'fault_breaker',
      branchId: faultBranch.branchId,
      label: faultBranch.label,
      kvMaterializedLen: faultBranch.kvCache.materializedLen,
      committedLen: faultBranch.kvCache.committedLen,
      pairCount: maskM4.allowedPairs,
      metrics: Object.freeze({
        prunedLayerIndex: nL - 1,
        faultNoisyLogitDeltaMax,
        faultLayerNLKvDeltaMax,
        modeCRow0PrunedLogitsMaxAbs: modeCFaultProbe.row0LogitsMaxAbs,
      }),
      vectorSample: Object.freeze(Array.from(faultReadout.posteriorLogits.subarray(0, 8))),
      summary: `Fault pruned Layer-${nL - 1} Ops 4-10, corrupting Layer-${nL} KV (delta=${faultLayerNLKvDeltaMax.toFixed(4)}) and noisy logits (delta=${faultNoisyLogitDeltaMax.toFixed(4)}); Mode C Row-0 prune collapsed max|logit| to ${modeCFaultProbe.row0LogitsMaxAbs.toFixed(6)}.`,
    }),
    deltaMagnitude,
    faultContext: {
      activeFaultId: 'premature_layer_prune',
      prematurePruneLayerIndex: nL - 1,
      prematurePruneDelta: deltaMagnitude,
    },
  };
}

function runStream2KvWritebackLeakFault(
  oracleBranch: SigmaBranchState,
  faultBranch: SigmaBranchState,
  weights: SigmaWeights,
  faultSeed: number,
): {
  readonly oracleSnapshot: SigmaFaultSnapshot;
  readonly faultSnapshot: SigmaFaultSnapshot;
  readonly deltaMagnitude: number;
  readonly faultContext: SigmaInvariantFaultContext;
} {
  const cfg = weights.config;
  const dE = cfg.latentDim;
  const lPrime = cfg.blockSize;
  const T = oracleBranch.kvCache.materializedLen;
  const gamma1 = weights.gammaBounds[1];

  const prng = createSigmaPrng(faultSeed);
  const zT = prng.fillGaussianF64(new Float64Array(lPrime * dE), 1.0);
  const l0 = assembleLayer0Continuous(zT, null, gamma1, false, weights);

  const maskM2 = buildSigmaAttentionMask({
    kind: 'M2',
    cachedPrefixLen: T,
    blockSize: lPrime,
  });
  const posM2 = new Int32Array(lPrime);
  for (let i = 0; i < lPrime; i++) {
    posM2[i] = T + i;
  }

  // Stream-2 noisy diffusion forward pass producing transient noisy K, V tensors.
  const stream2Bb = runBackboneForward({
    weights,
    inputHidden: l0.hCond,
    mask: maskM2,
    positionIds: posM2,
    kvCache: oracleBranch.kvCache,
  });

  // Healthy Oracle: NEVER writes transient Stream-2 noisy K, V into persistent Stream-1 KV cache!
  const oracleProbeSlab = cloneKvCacheSlab(oracleBranch.kvCache, 'probe_s2_oracle');
  const oracleArProbe = runModeBStep(
    DEFAULT_FAULT_CLEAN_APPEND[0],
    oracleProbeSlab,
    weights,
    oracleBranch.policy,
  );

  // Fault Branch: ILLEGALLY writes transient Stream-2 noisy K, V into persistent Stream-1 KV cache!
  appendKvCacheSlab(faultBranch.kvCache, stream2Bb.keys, stream2Bb.values, lPrime, {
    rowOffset: 0,
    positionIds: posM2,
    advanceCommitted: false,
  });
  const faultProbeSlab = cloneKvCacheSlab(faultBranch.kvCache, 'probe_s2_fault');
  const faultArProbe = runModeBStep(
    DEFAULT_FAULT_CLEAN_APPEND[0],
    faultProbeSlab,
    weights,
    faultBranch.policy,
  );

  const arLogitCorruptionMax = maxAbsDiffArrays(faultArProbe.logits, oracleArProbe.logits);
  const arLogitCorruptionL2 = l2DiffArrays(faultArProbe.logits, oracleArProbe.logits);
  const leakedSlots = faultBranch.kvCache.materializedLen - oracleBranch.kvCache.materializedLen;

  return {
    oracleSnapshot: Object.freeze({
      role: 'healthy_oracle',
      branchId: oracleBranch.branchId,
      label: oracleBranch.label,
      kvMaterializedLen: oracleBranch.kvCache.materializedLen,
      committedLen: oracleBranch.kvCache.committedLen,
      pairCount: maskM2.allowedPairs,
      metrics: Object.freeze({
        stream2WritebackSlots: 0,
        kvMaterializedLenAfterStream2: oracleBranch.kvCache.materializedLen,
        arLogitCorruptionMax: 0.0,
      }),
      vectorSample: Object.freeze(Array.from(oracleArProbe.logits.subarray(0, 8))),
      summary: `Healthy Oracle kept persistent Stream-1 KV isolated at T=${oracleBranch.kvCache.materializedLen} (0 Stream-2 K/V writebacks).`,
    }),
    faultSnapshot: Object.freeze({
      role: 'fault_breaker',
      branchId: faultBranch.branchId,
      label: faultBranch.label,
      kvMaterializedLen: faultBranch.kvCache.materializedLen,
      committedLen: faultBranch.kvCache.committedLen,
      pairCount: maskM2.allowedPairs,
      metrics: Object.freeze({
        stream2WritebackSlots: leakedSlots,
        kvMaterializedLenAfterStream2: faultBranch.kvCache.materializedLen,
        arLogitCorruptionMax,
        arLogitCorruptionL2,
      }),
      vectorSample: Object.freeze(Array.from(faultArProbe.logits.subarray(0, 8))),
      summary: `Fault wrote +${leakedSlots} noisy Stream-2 K/V slots into persistent Stream-1 cache (AR logit corruption=${arLogitCorruptionMax.toFixed(4)}).`,
    }),
    deltaMagnitude: Math.max(arLogitCorruptionMax, leakedSlots),
    faultContext: {
      activeFaultId: 'stream2_kv_writeback_leak',
      stream2WritebackSlots: leakedSlots,
    },
  };
}

/**
 * Runs one of the 6 iconic Crimson Fault Lab boundary breakers on an isolated forked fault branch
 * alongside a cloned Healthy Oracle, leaving the user's Healthy branch 100% bit-for-bit unmutated!
 */
export function runFaultBreakerComparison(
  session: SigmaSession,
  faultId: SigmaFaultBreakerId,
  opts?: SigmaFaultComparisonOptions,
): SigmaFaultComparisonResult {
  const breaker = SIGMA_FAULT_BREAKERS[faultId];
  const { sourceBranch, weights, oracleBranch, faultBranch, faultSeed } = prepareIsolatedFaultPair(
    session,
    faultId,
    opts,
  );

  let outcome: {
    readonly oracleSnapshot: SigmaFaultSnapshot;
    readonly faultSnapshot: SigmaFaultSnapshot;
    readonly deltaMagnitude: number;
    readonly faultContext: SigmaInvariantFaultContext;
  };

  switch (faultId) {
    case 'steered_feedback_leak':
      outcome = runSteeredFeedbackLeakFault(oracleBranch, faultBranch, weights, faultSeed);
      break;
    case 'post_expectation_unit_norm':
      outcome = runPostExpectationUnitNormFault(oracleBranch, faultBranch, weights, faultSeed);
      break;
    case 'm3_prefix_leak_to_u':
      outcome = runM3PrefixLeakToUFault(oracleBranch, faultBranch, weights, faultSeed);
      break;
    case 'mode_c_kv_over_retain':
      outcome = runModeCKvOverRetainFault(oracleBranch, faultBranch, weights, faultSeed);
      break;
    case 'premature_layer_prune':
      outcome = runPrematureLayerPruneFault(oracleBranch, faultBranch, weights, faultSeed);
      break;
    case 'stream2_kv_writeback_leak':
      outcome = runStream2KvWritebackLeakFault(oracleBranch, faultBranch, weights, faultSeed);
      break;
  }

  const oracleInvariantReport = assertSpecInvariants(oracleBranch, weights);
  const invariantReport = assertSpecInvariants(faultBranch, weights, outcome.faultContext);
  if (!oracleInvariantReport.allPassed) throw new Error('Invalid healthy fault oracle: ' + oracleInvariantReport.failedIds.join(','));
  oracleBranch.lastInvariantReport = oracleInvariantReport;
  faultBranch.lastInvariantReport = invariantReport;

  if (opts?.persistFaultBranch === true) {
    session._attachFaultBranchInternal(faultBranch);
  }

  return Object.freeze({
    faultId,
    breaker,
    sourceBranchId: sourceBranch.branchId,
    oracleBranch,
    faultBranch,
    oracleSnapshot: outcome.oracleSnapshot,
    faultSnapshot: outcome.faultSnapshot,
    deltaMagnitude: outcome.deltaMagnitude,
    violatedInvariants: invariantReport.failedIds,
    oracleInvariantReport,
    invariantReport,
    sourceBranchUnmutated: true,
  });
}

// ============================================================================
// SIGMA SESSION CONTROLLER CLASS & FACTORY
// ============================================================================

/**
 * Headless Session Controller for NVIDIA Nemotron-Labs-Sigma (3B / 8B).
 *
 * Manages co-resident `C1` (3B, 26L) + `C2` (8B, 34L) weights, up to `MAX_SIGMA_BRANCHES = 3`
 * immutable-provenance CoW CRN branches, monotonic `requestGenId` cooperative cancellation,
 * Mid-Session Immutability Guards, all 5 execution modes (`A`, `A_prime`, `B`, `C`, `D`),
 * Crimson Fault Lab boundary comparisons, wire-invariant auditing, and exact `<= 12 MiB` RAM auditing.
 */
export function snapshotSigmaPrefix(branch: SigmaBranchState, weights: SigmaWeights) {
  if (branch.isFaultBranch || !checkKvImmutabilityAndBounds(branch, weights).passed ||
      branch.kvCache.weightHash !== weights.weightHash)
    throw new RangeError('A healthy matching prefix is required');
  // Re-encode in detached scorer storage so deferred and eager commits have
  // identical numerical treatment and do not touch the continuation state.
  return { weights, promptTokenIds: Int32Array.from(branch.committedTokens), policy: { ...branch.policy } };
}

export class SigmaSession {
  readonly weights: SigmaCoResidentWeights;
  readonly branches: Map<string, SigmaBranchState>;
  readonly primaryBranchId: string;

  private _activeBranchId: string;
  private _nextBranchSeq = 1;
  private _nextCreatedOrder = 1;
  private readonly _requestGate: SigmaRequestGenGate;
  private readonly _kvCapacity: number;
  private staging = false;

  /** Work against a private map (including allocation counters and request gate).
   * Immutable completed histories can be shared during staging; forks own copies. */
  private stage(target?: SigmaBranchState, cleanFault = false): SigmaSession {
    const branches = new Map(this.branches);
    if (target) {
      if (target.isFaultBranch && !cleanFault) throw new RangeError('Fault branches require clean reset');
      const b: SigmaBranchState = {
        ...target, lastModeDResult: undefined, kvCache: cloneKvCacheSlab(target.kvCache), committedTokens: [...target.committedTokens],
        pendingCleanTokenIds: [...target.pendingCleanTokenIds], kvTailRail: [...target.kvTailRail],
        replayLog: [...target.replayLog], promptTokenIds: [...target.promptTokenIds],
        isFaultBranch: false, activeFaultId: null, revision: (target.revision ?? 0) + 1,
      };
      branches.set(b.branchId, b);
    }
    return Object.assign(Object.create(SigmaSession.prototype), this, {
      branches, staging: true, _requestGate: createRequestGenGate(this.currentRequestGenId()),
    });
  }

  private publish(staged: SigmaSession, target?: SigmaBranchState, cancelRequests = true): void {
    for (const b of staged.branches.values()) {
      if (b.isFaultBranch || this.branches.get(b.branchId) === b) continue;
      if (!['3b','8b'].includes(b.modelScale) || !['A','A_prime','B','C','D'].includes(b.mode) ||
          !['III-A','III-B','hf_eager'].includes(b.policy.modeCSchedule) ||
          !['hf_zero_lora','paper_lora'].includes(b.policy.modeCDrafter)) throw new RangeError('Invalid branch configuration');
      if (!checkKvImmutabilityAndBounds(b, staged.getWeightsForScale(b.modelScale)).passed)
        throw new RangeError('Inconsistent KV publication');
    }
    // Reserve the maximum permitted RG32F atlas even when inspecting 2D.
    if (auditSigmaSessionMemory(staged).totalBytes + 524_288 > SIGMA_SESSION_RAM_CEILING_BYTES) {
      throw new RangeError('Sigma retained buffer budget exceeded');
    }
    if (target && (this.branches.get(target.branchId) !== target ||
        (target.revision ?? 0) + 1 !== staged.branches.get(target.branchId)?.revision))
      throw new Error('Stale Sigma branch publication');
    if (target && !target.isFaultBranch) {
      Object.assign(target, staged.branches.get(target.branchId));
      staged.branches.set(target.branchId, target);
    }
    this.branches.clear();
    for (const [id, b] of staged.branches) this.branches.set(id,b);
    this._activeBranchId = staged._activeBranchId;
    this._nextBranchSeq = staged._nextBranchSeq;
    this._nextCreatedOrder = staged._nextCreatedOrder;
    if (cancelRequests) {
      this.cancelActiveRequests();
    }
  }

  constructor(opts?: SigmaSessionOptions) {
    this.weights = opts?.weights ?? getDefaultCoResidentSigmaWeights();
    this._requestGate = createRequestGenGate(0);

    const scale: SigmaModelScale = opts?.modelScale ?? '3b';
    const mode: SigmaMode = opts?.mode ?? 'A';
    const policy = mergePolicy(SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL, opts?.policy);
    const trajectorySource: SigmaTrajectorySource = opts?.trajectorySource ?? 'ExactMiniature';
    const crnSeed = (opts?.crnSeed ?? SIGMA_DEFAULT_SESSION_CRN_SEED) >>> 0;
    const weightsForScale = this.getWeightsForScale(scale);

    const requestedCap = opts?.kvCapacity ?? SIGMA_T_MAX_VIZ;
    if (
      !Number.isInteger(requestedCap) ||
      requestedCap < 1 ||
      requestedCap > weightsForScale.config.maxHeadroomContextLen
    ) {
      throw new RangeError(
        `Invalid kvCapacity ${String(requestedCap)}: expected integer in [1, ${weightsForScale.config.maxHeadroomContextLen}].`,
      );
    }
    this._kvCapacity = requestedCap;

    const initialBranchId = opts?.initialBranchId ?? 'branch_0';
    if (initialBranchId.length === 0) {
      throw new RangeError('SigmaSession requires a non-empty initialBranchId.');
    }
    const initialLabel =
      opts?.initialLabel ?? `Main (${scale.toUpperCase()} · Paper-Optimal)`;

    const kvCache = createKvCacheSlab(weightsForScale, this._kvCapacity, {
      branchId: initialBranchId,
      weightHash: weightsForScale.weightHash,
    });

    const initialBranch: SigmaBranchState = {
      branchId: initialBranchId,
      label: initialLabel,
      parentBranchId: null,
      modelScale: scale,
      mode,
      policy,
      trajectorySource,
      kvCache,
      committedTokens: [],
      promptTokenIds: [],
      pendingBonusTokenId: null,
      prefixLastLogits: null,
      pendingCleanTokenIds: [],
      kvTailRail: [],
      windowIndex: 0,
      stepIndex: 0,
      crnSeed,
      isFaultBranch: false,
      activeFaultId: null,
      createdOrder: 0,
      lastCoord: createExecutionCoord({
        modelScale: scale,
        weightHash: weightsForScale.weightHash,
        mode,
        windowIndex: 0,
        stepIndex: 0,
        gamma: mode === 'B' ? 0.0 : weightsForScale.gammaBounds[1],
        streamBranch: mode === 'B' || mode === 'C' ? 'R' : 'C',
        committedLen: 0,
        kvMaterializedLen: 0,
        layerIndex: weightsForScale.config.numHiddenLayers,
        slotIndex: 0,
        branchId: initialBranchId,
        trajectorySource,
      }),
      replayLog: [],
    };

    this.branches = new Map<string, SigmaBranchState>();
    this.branches.set(initialBranchId, initialBranch);
    this.primaryBranchId = initialBranchId;
    this._activeBranchId = initialBranchId;

    if (opts?.promptTokenIds !== undefined && opts.promptTokenIds.length > 0) {
      const validTokens = validateTokenArray(
        opts.promptTokenIds,
        weightsForScale.config.vocabSize,
        'promptTokenIds',
      );
      prefillBranchInPlace(initialBranch, validTokens, weightsForScale, true);
      initialBranch.lastInvariantReport = assertSpecInvariants(initialBranch, weightsForScale);
    } else {
      initialBranch.lastInvariantReport = assertSpecInvariants(initialBranch, weightsForScale);
    }
  }

  get activeBranchId(): string {
    return this._activeBranchId;
  }

  getWeightsForScale(scale: SigmaModelScale): SigmaWeights {
    return scale === '3b' ? this.weights.c1 : this.weights.c2;
  }

  getActiveWeights(): SigmaWeights {
    return this.getWeightsForScale(this.getActiveBranch().modelScale);
  }

  getBranch(branchId: string): SigmaBranchState | undefined {
    return this.branches.get(branchId);
  }

  getActiveBranch(): SigmaBranchState {
    const branch = this.branches.get(this._activeBranchId);
    if (!branch) {
      throw new Error(`Active branch "${this._activeBranchId}" does not exist in session.`);
    }
    return branch;
  }

  setActiveBranch(branchId: string): SigmaBranchState {
    const branch = this.branches.get(branchId);
    if (!branch) {
      throw new RangeError(`Cannot activate unknown branch "${branchId}".`);
    }
    if (branchId !== this._activeBranchId) this.cancelActiveRequests();
    this._activeBranchId = branchId;
    return branch;
  }

  listBranches(): readonly SigmaBranchState[] {
    return Object.freeze(Array.from(this.branches.values()));
  }

  // --------------------------------------------------------------------------
  // MONOTONIC `requestGenId` & COOPERATIVE CANCELLATION GATE (GUARD #6)
  // --------------------------------------------------------------------------

  currentRequestGenId(): number {
    return this._requestGate.currentGenId();
  }

  /** Advances monotonic `requestGenId`, invalidating any earlier cooperative cancellation tokens. */
  nextRequestGenId(): number {
    return this._requestGate.cancelAll();
  }

  /** Advances monotonic `requestGenId` and issues a fresh `SigmaCancellationToken`. */
  createCancellationToken(): SigmaCancellationToken {
    return this._requestGate.nextToken();
  }

  /** Cancels all in-flight cooperative operations by advancing the generation counter. */
  cancelActiveRequests(): number {
    return this._requestGate.cancelAll();
  }

  // --------------------------------------------------------------------------
  // BOUNDED IMMUTABLE CoW BRANCH MANAGEMENT (`<= 3` BRANCHES)
  // --------------------------------------------------------------------------

  private resolveBranchOrThrow(branchId?: string): SigmaBranchState {
    const id = branchId ?? this._activeBranchId;
    const branch = this.branches.get(id);
    if (!branch) {
      throw new RangeError(`Unknown Sigma branch "${id}".`);
    }
    return branch;
  }

  private allocateBranchId(explicitId?: string): string {
    if (explicitId !== undefined) {
      if (explicitId.length === 0) {
        throw new RangeError('Branch ID must be a non-empty string.');
      }
      if (this.branches.has(explicitId)) {
        throw new RangeError(`Branch ID "${explicitId}" already exists in session.`);
      }
      return explicitId;
    }
    let candidate = `branch_${this._nextBranchSeq++}`;
    while (this.branches.has(candidate)) {
      candidate = `branch_${this._nextBranchSeq++}`;
    }
    return candidate;
  }

  private findOldestNonPrimaryDerivedBranch(excludeBranchId?: string): SigmaBranchState | null {
    let oldest: SigmaBranchState | null = null;
    for (const branch of this.branches.values()) {
      if (branch.branchId === this.primaryBranchId || branch.branchId === excludeBranchId) {
        continue;
      }
      if (oldest === null || branch.createdOrder < oldest.createdOrder) {
        oldest = branch;
      }
    }
    return oldest;
  }

  private resolveFallbackHealthyBranchId(): string | undefined {
    const primary = this.branches.get(this.primaryBranchId);
    if (primary !== undefined && !primary.isFaultBranch) {
      return primary.branchId;
    }
    for (const branch of this.branches.values()) {
      if (!branch.isFaultBranch) {
        return branch.branchId;
      }
    }
    return undefined;
  }

  /**
   * Explicitly evicts a branch to free a slot within `MAX_SIGMA_BRANCHES = 3`.
   * Refuses to evict the final remaining branch in the session.
   */
  evictBranch(branchId: string): boolean {
    if (!this.branches.has(branchId)) {
      return false;
    }
    if (branchId === this.primaryBranchId) throw new RangeError('Cannot evict the primary branch');
    if (this.branches.size <= 1) {
      throw new RangeError('Cannot evict the final remaining branch in SigmaSession.');
    }
    this.branches.delete(branchId);
    if (this._activeBranchId === branchId) {
      const fallbackHealthy = this.resolveFallbackHealthyBranchId();
      if (fallbackHealthy !== undefined) {
        this._activeBranchId = fallbackHealthy;
      } else {
        const firstRemaining = this.branches.keys().next().value;
        if (firstRemaining !== undefined) {
          this._activeBranchId = firstRemaining;
        }
      }
    }
    if (!this.staging) {
      this.cancelActiveRequests();
    }
    return true;
  }

  /**
   * Creates a true Copy-on-Write (CoW) deep-cloned branch (`<= 3` total branches) with
   * independent KV buffers, cloned CRN seed, and frozen metadata so mutating/stepping the
   * fork NEVER mutates the parent branch!
   */
  forkBranch(
    sourceBranchId: string,
    newLabel: string,
    overrides?: SigmaForkBranchOverrides,
  ): SigmaBranchState {
    const source = this.resolveBranchOrThrow(sourceBranchId);
    if (source.isFaultBranch) throw new RangeError('Cannot fork a fault branch');
    if (!this.staging) {
      const staged = this.stage();
      const result = staged.forkBranch(sourceBranchId, newLabel, overrides);
      this.publish(staged);
      return result;
    }

    if (this.branches.size >= MAX_SIGMA_BRANCHES) {
      if (overrides?.replaceOldestDerived === true) {
        const oldest = this.findOldestNonPrimaryDerivedBranch(source.branchId);
        if (oldest === null) {
          throw new SigmaBranchCapacityError(this.branches.size, MAX_SIGMA_BRANCHES);
        }
        this.evictBranch(oldest.branchId);
      } else {
        throw new SigmaBranchCapacityError(this.branches.size, MAX_SIGMA_BRANCHES);
      }
    }

    const newBranchId = this.allocateBranchId(overrides?.branchId);
    const targetScale = overrides?.modelScale ?? source.modelScale;
    const targetMode = overrides?.mode ?? source.mode;
    const targetPolicy = mergePolicy(source.policy, overrides?.policy);
    const targetSource = overrides?.trajectorySource ?? source.trajectorySource;
    const targetSeed = ((overrides?.crnSeed ?? source.crnSeed) >>> 0);
    const targetWeights = this.getWeightsForScale(targetScale);
    const createdOrder = this._nextCreatedOrder++;

    let forked: SigmaBranchState;
    if (targetScale === source.modelScale) {
      // Exact CoW deep clone of all N_L KV slabs — zero buffer aliasing!
      const clonedKv = cloneKvCacheSlab(source.kvCache, newBranchId);
      forked = {
        branchId: newBranchId,
        label: newLabel,
        parentBranchId: source.branchId,
        modelScale: targetScale,
        mode: targetMode,
        policy: targetPolicy,
        trajectorySource: targetSource,
        kvCache: clonedKv,
        committedTokens: [...source.committedTokens],
        promptTokenIds: [...source.promptTokenIds],
        pendingBonusTokenId: source.pendingBonusTokenId,
        prefixLastLogits:
          source.prefixLastLogits !== null ? Float32Array.from(source.prefixLastLogits) : null,
        pendingCleanTokenIds: [...source.pendingCleanTokenIds],
        kvTailRail: cloneTailRail(source.kvTailRail),
        windowIndex: source.windowIndex,
        stepIndex: source.stepIndex,
        crnSeed: targetSeed,
        isFaultBranch: overrides?.isFaultBranch ?? false,
        activeFaultId: overrides?.activeFaultId ?? null,
        createdOrder,
        lastCoord: buildBranchCoord(
          {
            branchId: newBranchId,
            modelScale: targetScale,
            mode: targetMode,
            windowIndex: source.windowIndex,
            stepIndex: source.stepIndex,
            kvCache: clonedKv,
            trajectorySource: targetSource,
          },
          targetWeights,
          { gamma: source.lastCoord.gamma, streamBranch: source.lastCoord.streamBranch },
        ),
        lastModeATrace: structuredClone(source.lastModeATrace),
        lastModeBTrace: structuredClone(source.lastModeBTrace),
        lastModeCRound: structuredClone(source.lastModeCRound),
        lastModeDResult: structuredClone(source.lastModeDResult),
        replayLog: cloneReplayLog(source.replayLog),
      };
    } else {
      // Scale changed (26L <-> 34L): allocate a fresh target-scale KV slab and cleanly prefill prompt tokens.
      const freshKv = createKvCacheSlab(targetWeights, this._kvCapacity, {
        branchId: newBranchId,
        weightHash: targetWeights.weightHash,
      });
      forked = {
        branchId: newBranchId,
        label: newLabel,
        parentBranchId: source.branchId,
        modelScale: targetScale,
        mode: targetMode,
        policy: targetPolicy,
        trajectorySource: targetSource,
        kvCache: freshKv,
        committedTokens: [],
        promptTokenIds: [...source.promptTokenIds],
        pendingBonusTokenId: null,
        prefixLastLogits: null,
        pendingCleanTokenIds: [],
        kvTailRail: [],
        windowIndex: 0,
        stepIndex: 0,
        crnSeed: targetSeed,
        isFaultBranch: overrides?.isFaultBranch ?? false,
        activeFaultId: overrides?.activeFaultId ?? null,
        createdOrder,
        lastCoord: createExecutionCoord({
          modelScale: targetScale,
          weightHash: targetWeights.weightHash,
          mode: targetMode,
          windowIndex: 0,
          stepIndex: 0,
          gamma: targetMode === 'B' ? 0.0 : targetWeights.gammaBounds[1],
          streamBranch: targetMode === 'B' || targetMode === 'C' ? 'R' : 'C',
          committedLen: 0,
          kvMaterializedLen: 0,
          layerIndex: targetWeights.config.numHiddenLayers,
          slotIndex: 0,
          branchId: newBranchId,
          trajectorySource: targetSource,
        }),
        replayLog: [],
      };
      if (source.promptTokenIds.length > 0) {
        prefillBranchInPlace(forked, source.promptTokenIds, targetWeights, false);
      }
    }

    forked.lastInvariantReport = assertSpecInvariants(forked, targetWeights);
    this.branches.set(newBranchId, forked);

    if (overrides?.activate === true) {
      this._activeBranchId = newBranchId;
    }

    return forked;
  }

  /** Internal helper for optional Crimson Fault Lab attachment respecting `<= 3` branch cap. */
  _attachFaultBranchInternal(faultBranch: SigmaBranchState): void {
    if (!this.staging) {
      if (this.branches.get(faultBranch.branchId)?.isFaultBranch === false)
        throw new RangeError('Fault ID collides with healthy branch');
      const staged = this.stage();
      staged._attachFaultBranchInternal(faultBranch);
      this.publish(staged);
      return;
    }
    let replacedActiveFault = false;
    // Replace any existing fault branch first.
    for (const [id, b] of Array.from(this.branches.entries())) {
      if (b.isFaultBranch) {
        this.branches.delete(id);
        if (id === this._activeBranchId) {
          replacedActiveFault = true;
        }
      }
    }
    // Keep _activeBranchId valid even if capacity eviction runs below.
    if (replacedActiveFault) {
      this._activeBranchId = this.resolveFallbackHealthyBranchId() ?? faultBranch.branchId;
    }
    if (this.branches.size >= MAX_SIGMA_BRANCHES) {
      const oldest = this.findOldestNonPrimaryDerivedBranch(this._activeBranchId);
      if (oldest !== null) {
        this.evictBranch(oldest.branchId);
      } else {
        throw new SigmaBranchCapacityError(this.branches.size, MAX_SIGMA_BRANCHES);
      }
    }
    this.branches.set(faultBranch.branchId, faultBranch);
    if (replacedActiveFault) {
      this._activeBranchId = faultBranch.branchId;
    }
  }

  // --------------------------------------------------------------------------
  // STREAM-1 `M1` PROMPT PREFILL
  // --------------------------------------------------------------------------

  /**
   * Materializes `promptTokenIds` cleanly into Stream-1 `M1` persistent KV cache,
   * updates bounded 24-entry `kvTailRail` + `lastCoord`, and runs `assertSpecInvariants()`.
   */
  prefillPrompt(
    promptTokenIds: ArrayLike<number>,
    opts?: SigmaPrefillPromptOptions,
  ): SigmaBranchState {
    const branch = this.resolveBranchOrThrow(opts?.branchId);
    const weights = this.getWeightsForScale(branch.modelScale);
    if (!this.staging) {
      const staged = this.stage(branch);
      staged.prefillPrompt(promptTokenIds, opts);
      this.publish(staged, branch);
      return branch;
    }
    const validTokens = validateTokenArray(
      promptTokenIds,
      weights.config.vocabSize,
      'promptTokenIds',
    );
    const resetExisting = opts?.resetExisting !== false;
    if (!resetExisting) {
      this.flushPendingBonusToKv(branch, weights, branch.policy);
      this.flushPendingModeACleanToKv(branch, weights, branch.policy);
    }
    prefillBranchInPlace(branch, validTokens, weights, resetExisting);
    branch.lastInvariantReport = assertSpecInvariants(branch, weights);
    return branch;
  }

  // --------------------------------------------------------------------------
  // MID-SESSION IMMUTABILITY GUARD (`Audit §5.4`)
  // --------------------------------------------------------------------------

  /**
   * Guards mid-session switches of `modelScale`, `mode`, `disableOutputPrior`, `modeCSchedule`,
   * `modeCDrafter`, `trajectorySource`, or execution policy (`Audit §5.4`).
   *
   * - If the target branch has populated state (`kvCache.materializedLen > 0 || kvCache.committedLen > 0 || committedTokens.length > 0`)
   *   and `resolution` is omitted: THROWS `SigmaMidSessionMutationError` (NEVER silently mutates a populated KV slab!).
   * - `'cow_fork'`: forks a clean derived branch applying the new config from `promptTokenIds` without touching parent.
   * - `'clean_reset'`: clears KV slab & resets the target branch cleanly to its initial prompt under the new config.
   * - `'deterministic_replay'`: replays from `promptTokenIds` under the new config deterministically, leaving sibling
   *   branch KV slabs bit-for-bit untouched.
   */
  requestConfigSwitch(
    change: SigmaConfigSwitchChange,
    resolution?: SigmaConfigSwitchResolution,
    options?: SigmaConfigSwitchOptions,
  ): SigmaBranchState {
    const branch = this.resolveBranchOrThrow(options?.branchId);
    const hasAnyChangeKey =
      change.modelScale !== undefined ||
      change.mode !== undefined ||
      change.disableOutputPrior !== undefined ||
      change.modeCSchedule !== undefined ||
      change.modeCDrafter !== undefined ||
      change.trajectorySource !== undefined ||
      (change.policy !== undefined && Object.keys(change.policy).length > 0);
    const isFaultCleanReset = branch.isFaultBranch && resolution === 'clean_reset';

    if (!hasAnyChangeKey && !isFaultCleanReset && !(this.staging && resolution === 'clean_reset')) {
      return branch;
    }

    if (resolution === 'cow_fork' && branch.isFaultBranch) {
      throw new RangeError('Cannot fork a fault branch');
    }

    if (!this.staging) {
      const target = resolution === 'cow_fork' ? undefined : branch;
      const staged = this.stage(target, resolution === 'clean_reset');
      const result = staged.requestConfigSwitch(change, resolution, options);
      this.publish(staged, target);
      return this.resolveBranchOrThrow(result.branchId);
    }

    const nextScale: SigmaModelScale = change.modelScale ?? branch.modelScale;
    const nextMode: SigmaMode = change.mode ?? branch.mode;
    const nextTrajectorySource: SigmaTrajectorySource =
      change.trajectorySource ?? branch.trajectorySource;
    const nextPolicy = mergePolicy(branch.policy, {
      ...change.policy,
      ...(change.disableOutputPrior !== undefined
        ? { disableOutputPrior: change.disableOutputPrior }
        : {}),
      ...(change.modeCSchedule !== undefined ? { modeCSchedule: change.modeCSchedule } : {}),
      ...(change.modeCDrafter !== undefined ? { modeCDrafter: change.modeCDrafter } : {}),
    });

    const isPopulated =
      branch.kvCache.materializedLen > 0 ||
      branch.kvCache.committedLen > 0 ||
      branch.committedTokens.length > 0;

    if (isPopulated && resolution === undefined) {
      throw new SigmaMidSessionMutationError({
        branchId: branch.branchId,
        kvMaterializedLen: branch.kvCache.materializedLen,
        committedLen: Math.max(branch.kvCache.committedLen, branch.committedTokens.length),
        attemptedChange: change,
      });
    }

    // Cancel any stale in-flight cooperative tasks when switching configuration.
    this._requestGate.cancelAll();

    const nextWeights = this.getWeightsForScale(nextScale);

    // Unpopulated empty branch without explicit resolution: update cleanly in place.
    if (!isPopulated && resolution === undefined) {
      branch.modelScale = nextScale;
      branch.mode = nextMode;
      branch.policy = nextPolicy;
      branch.trajectorySource = nextTrajectorySource;
      branch.kvCache = createKvCacheSlab(nextWeights, this._kvCapacity, {
        branchId: branch.branchId,
        weightHash: nextWeights.weightHash,
      });
      branch.lastCoord = buildBranchCoord(branch, nextWeights);
      branch.lastInvariantReport = assertSpecInvariants(branch, nextWeights);
      return branch;
    }

    if (resolution === 'cow_fork') {
      if (this.branches.size >= MAX_SIGMA_BRANCHES) {
        if (options?.replaceOldestDerived === true) {
          const oldest = this.findOldestNonPrimaryDerivedBranch(branch.branchId);
          if (oldest === null) {
            throw new SigmaBranchCapacityError(this.branches.size, MAX_SIGMA_BRANCHES);
          }
          this.evictBranch(oldest.branchId);
        } else {
          throw new SigmaBranchCapacityError(this.branches.size, MAX_SIGMA_BRANCHES);
        }
      }

      const newBranchId = this.allocateBranchId();
      const forkLabel =
        options?.forkLabel ??
        `${branch.label} -> ${nextScale.toUpperCase()} Mode ${nextMode}`;
      const freshKv = createKvCacheSlab(nextWeights, this._kvCapacity, {
        branchId: newBranchId,
        weightHash: nextWeights.weightHash,
      });

      const derived: SigmaBranchState = {
        branchId: newBranchId,
        label: forkLabel,
        parentBranchId: branch.branchId,
        modelScale: nextScale,
        mode: nextMode,
        policy: nextPolicy,
        trajectorySource: nextTrajectorySource,
        kvCache: freshKv,
        committedTokens: [],
        promptTokenIds: [...branch.promptTokenIds],
        pendingBonusTokenId: null,
        prefixLastLogits: null,
        pendingCleanTokenIds: [],
        kvTailRail: [],
        windowIndex: 0,
        stepIndex: 0,
        crnSeed: branch.crnSeed,
        isFaultBranch: false,
        activeFaultId: null,
        createdOrder: this._nextCreatedOrder++,
        lastCoord: createExecutionCoord({
          modelScale: nextScale,
          weightHash: nextWeights.weightHash,
          mode: nextMode,
          windowIndex: 0,
          stepIndex: 0,
          gamma: nextMode === 'B' ? 0.0 : nextWeights.gammaBounds[1],
          streamBranch: nextMode === 'B' || nextMode === 'C' ? 'R' : 'C',
          committedLen: 0,
          kvMaterializedLen: 0,
          layerIndex: nextWeights.config.numHiddenLayers,
          slotIndex: 0,
          branchId: newBranchId,
          trajectorySource: nextTrajectorySource,
        }),
        replayLog: [],
      };

      if (branch.promptTokenIds.length > 0) {
        prefillBranchInPlace(derived, branch.promptTokenIds, nextWeights, false);
      }
      derived.lastInvariantReport = assertSpecInvariants(derived, nextWeights);
      this.branches.set(newBranchId, derived);

      if (options?.activate !== false) {
        this._activeBranchId = newBranchId;
      }
      return derived;
    }

    if (resolution === 'clean_reset') {
      const savedPrompt = [...branch.promptTokenIds];
      branch.modelScale = nextScale;
      branch.mode = nextMode;
      branch.policy = nextPolicy;
      branch.trajectorySource = nextTrajectorySource;
      prefillBranchInPlace(branch, savedPrompt, nextWeights, true);
      branch.lastInvariantReport = assertSpecInvariants(branch, nextWeights);
      return branch;
    }

    // resolution === 'deterministic_replay'
    const savedPrompt = [...branch.promptTokenIds];
    const savedReplayLog = cloneReplayLog(branch.replayLog);
    const savedSeed = branch.crnSeed;
    const modeChanged = nextMode !== branch.mode;

    branch.modelScale = nextScale;
    branch.mode = nextMode;
    branch.policy = nextPolicy;
    branch.trajectorySource = nextTrajectorySource;
    branch.crnSeed = savedSeed;
    prefillBranchInPlace(branch, savedPrompt, nextWeights, true);

    if (!modeChanged) {
      for (let i = 0; i < savedReplayLog.length; i++) {
        const action = savedReplayLog[i];
        validateOwnedOptions(action.opts);
        switch (action.kind) {
          case 'modeA': {
            const { policy: _dropPolicy, ...rest } = action.opts;
            this.stepModeA({
              ...rest,
              branchId: branch.branchId,
            });
            break;
          }
          case 'modeAPrime': {
            const { policy: _dropPolicy, numPhases: origPhases, ...rest } = action.opts;
            this.stepModeAPrime({
              ...rest,
              ...(nextPolicy.hfRevision === 'december'
                ? {}
                : origPhases !== undefined
                  ? { numPhases: origPhases }
                  : {}),
              branchId: branch.branchId,
            });
            break;
          }
          case 'modeB':
            this.stepModeB({ ...action.opts, branchId: branch.branchId });
            break;
          case 'modeC': {
            const {
              policy: _dropPolicy,
              schedule: origSched,
              drafterMode: origDrafter,
              disableOutputPrior: origPrior,
              ...rest
            } = action.opts;
            this.stepModeC({
              ...rest,
              schedule: change.modeCSchedule ?? (change.policy?.modeCSchedule ?? origSched),
              drafterMode: change.modeCDrafter ?? (change.policy?.modeCDrafter ?? origDrafter),
              disableOutputPrior:
                change.disableOutputPrior ?? (change.policy?.disableOutputPrior ?? origPrior),
              branchId: branch.branchId,
            });
            break;
          }
          case 'modeD': {
            const { policy: _dropPolicy, disableOutputPrior: origPrior, ...rest } = action.opts;
            this.runModeDSyncOnBranch({
              ...rest,
              disableOutputPrior:
                change.disableOutputPrior ?? (change.policy?.disableOutputPrior ?? origPrior),
              branchId: branch.branchId,
            });
            break;
          }
        }
      }
    }

    branch.lastInvariantReport = assertSpecInvariants(branch, nextWeights);
    return branch;
  }

  // --------------------------------------------------------------------------
  // 5-MODE EXECUTION METHODS (MODES A, A', B, C, D SYNC & COOPERATIVE)
  // --------------------------------------------------------------------------

  private flushPendingBonusToKv(
    branch: SigmaBranchState,
    weights: SigmaWeights,
    policy: SigmaExecutionPolicy,
  ): void {
    if (branch.pendingBonusTokenId === null) {
      return;
    }
    const bonusTokenId = branch.pendingBonusTokenId;
    const slotIndex = branch.kvCache.materializedLen;
    encodeCleanTokensToKvCache([bonusTokenId], branch.kvCache, weights, {
      pruneLayerNL: policy.pruneLayerNL,
      keepLastRowLive: true,
    });
    const norms = computeSlotKvLayerNLNorms(branch.kvCache, slotIndex, true);
    for (let i = branch.kvTailRail.length - 1; i >= 0; i--) {
      if (branch.kvTailRail[i].slotIndex === slotIndex && !branch.kvTailRail[i].materialized) {
        branch.kvTailRail[i] = Object.freeze({
          ...branch.kvTailRail[i],
          origin: 'modeC_bonus_materialized',
          materialized: true,
          kPend: 0,
          layerNLKeyNorm: norms.keyNorm,
          layerNLValNorm: norms.valNorm,
        });
        break;
      }
    }
    branch.pendingBonusTokenId = null;
  }

  private flushPendingModeACleanToKv(
    branch: SigmaBranchState,
    weights: SigmaWeights,
    policy: SigmaExecutionPolicy,
  ): void {
    if (branch.pendingCleanTokenIds.length === 0) {
      return;
    }
    const matStart = branch.kvCache.materializedLen;
    const enc = encodeCleanTokensToKvCache(branch.pendingCleanTokenIds, branch.kvCache, weights, {
      pruneLayerNL: policy.pruneLayerNL,
      keepLastRowLive: true,
    });
    if (enc.backbone !== null) {
      const cfg = weights.config;
      const n = branch.pendingCleanTokenIds.length;
      const lastHidden = enc.backbone.finalHidden.subarray((n - 1) * cfg.hiddenSize, n * cfg.hiddenSize);
      branch.prefixLastLogits = computeHeadLogitsFp32(
        lastHidden,
        weights.arHead,
        1,
        cfg.hiddenSize,
        cfg.vocabSize,
      );
    }
    for (let i = 0; i < branch.kvTailRail.length; i++) {
      const entry = branch.kvTailRail[i];
      if (!entry.materialized && entry.slotIndex >= matStart) {
        const norms = computeSlotKvLayerNLNorms(branch.kvCache, entry.slotIndex, true);
        branch.kvTailRail[i] = Object.freeze({
          ...entry,
          materialized: true,
          kPend: 0,
          layerNLKeyNorm: norms.keyNorm,
          layerNLValNorm: norms.valNorm,
        });
      }
    }
    branch.pendingCleanTokenIds = [];
  }

  private finalizeModeAOrAPrimeWindow(
    branch: SigmaBranchState,
    weights: SigmaWeights,
    trace: SigmaModeATraceResult,
    commitAfterWindow: boolean,
    hadPendingClean: boolean,
  ): SigmaInvariantAuditReport {
    const mode = trace.mode;
    const origin: SigmaKvTailRailOrigin =
      mode === 'A' ? 'modeA_commit' : 'modeAPrime_commit';

    // If pending clean tokens from a preceding deferred window were just materialized via M4/M1,
    // mark them materialized in the tail rail and clear pending buffer.
    if (hadPendingClean && branch.pendingCleanTokenIds.length > 0) {
      const pendingCount = branch.pendingCleanTokenIds.length;
      const matStart = branch.kvCache.materializedLen - pendingCount - (commitAfterWindow ? trace.committedCount : 0);
      for (let idx = 0; idx < branch.kvTailRail.length; idx++) {
        const entry = branch.kvTailRail[idx];
        if (!entry.materialized && entry.slotIndex >= matStart) {
          const norms = computeSlotKvLayerNLNorms(branch.kvCache, entry.slotIndex, true);
          branch.kvTailRail[idx] = Object.freeze({
            ...entry,
            materialized: true,
            kPend: 0,
            layerNLKeyNorm: norms.keyNorm,
            layerNLValNorm: norms.valNorm,
          });
        }
      }
      branch.pendingCleanTokenIds = [];
    }

    const baseSlot = branch.committedTokens.length;
    for (let i = 0; i < trace.committedTokenIds.length; i++) {
      const tok = trace.committedTokenIds[i];
      const slotIndex = baseSlot + i;
      branch.committedTokens.push(tok);
      const norms = computeSlotKvLayerNLNorms(branch.kvCache, slotIndex, commitAfterWindow);
      pushTailRailEntry(branch.kvTailRail, {
        slotIndex,
        tokenId: tok,
        tokenText: defaultDecodeToken(tok),
        sourceMode: mode,
        origin,
        materialized: commitAfterWindow,
        kPend: commitAfterWindow ? 0 : 1,
        windowIndex: branch.windowIndex,
        layerNLKeyNorm: norms.keyNorm,
        layerNLValNorm: norms.valNorm,
      });
    }

    if (!commitAfterWindow && trace.committedTokenIds.length > 0) {
      for (let i = 0; i < trace.committedTokenIds.length; i++) {
        branch.pendingCleanTokenIds.push(trace.committedTokenIds[i]);
      }
    }

    branch.mode = mode;
    branch.windowIndex += 1;
    branch.stepIndex += trace.numSteps;
    branch.lastModeATrace = trace;
    branch.prefixLastLogits = null;
    branch.lastCoord = buildBranchCoord(branch, weights, {
      mode,
      gamma: trace.terminalGamma,
      streamBranch: 'C',
      slotIndex: Math.max(0, trace.committedCount - 1),
    });

    const invariantReport = assertSpecInvariants(branch, weights);
    branch.lastInvariantReport = invariantReport;
    return invariantReport;
  }

  /**
   * Executes one Mode A blockwise continuous diffusion window (`U1_ddpm` / `U2_ddim`) on the branch,
   * advancing KV state, bounded 24-entry `kvTailRail`, `lastCoord`, and `assertSpecInvariants()`.
   */
  stepModeA(opts?: SigmaSessionModeAOptions): SigmaSessionModeAStepOutput {
    const branch = this.resolveBranchOrThrow(opts?.branchId);
    validateOwnedOptions(opts);
    if (!this.staging) {
      const staged = this.stage(branch);
      const result = staged.stepModeA(opts);
      this.publish(staged, branch);
      return Object.freeze({ ...result, branch });
    }
    const weights = this.getWeightsForScale(branch.modelScale);
    const effectivePolicy = mergePolicy(branch.policy, opts?.policy);
    this.flushPendingBonusToKv(branch, weights, effectivePolicy);
    const blockSize = opts?.blockSize ?? weights.config.blockSize;
    const commitStride = opts?.commitStride ?? blockSize;
    const commitAfterWindow =
      opts?.commitAfterWindow !== undefined
        ? opts.commitAfterWindow
        : opts?.deferCommitToNextM4 !== true;

    const pendingClean = branch.pendingCleanTokenIds.length ? branch.pendingCleanTokenIds : undefined;
    const pendingLen = pendingClean ? pendingClean.length : 0;
    const availAfterPending = branch.kvCache.capacity - (branch.kvCache.materializedLen + pendingLen);
    if (availAfterPending <= 0) {
      throw new RangeError(
        `Mode A cannot commit tokens: KV cache at capacity (${branch.kvCache.materializedLen} / ${branch.kvCache.capacity}).`,
      );
    }

    const requestedRemaining = opts?.remainingTokens ?? commitStride;
    const remainingTokens = commitAfterWindow && opts?.remainingTokens === undefined
      ? Math.min(requestedRemaining, availAfterPending)
      : requestedRemaining;

    const sampler = opts?.sampler ?? (effectivePolicy.hfRevision === 'december' ? 'U1_ddpm' : 'U2_ddim');
    const seed =
      opts?.seed ??
      deriveSigmaSeed(branch.crnSeed, 'modeA', branch.windowIndex, weights.scale);

    // A lower bound using only per-step probabilities rules out oversized traces before allocating them.
    if ((opts?.numSteps ?? 4) * blockSize * weights.config.vocabSize * 4 + auditSigmaSessionMemory(this).weightsBytes + 524_288 > SIGMA_SESSION_RAM_CEILING_BYTES)
      throw new RangeError('Trace exceeds retained buffer budget');
    const noise = captureNoise(opts?.prng);
    const trace = runModeAWindow({
      ...opts,
      prng: noise.prng,
      weights,
      kvCache: branch.kvCache,
      policy: effectivePolicy,
      sampler,
      numSteps: opts?.numSteps ?? 4,
      blockSize,
      commitStride,
      remainingTokens,
      windowIndex: opts?.windowIndex ?? branch.windowIndex,
      seed,
      pendingCleanTokenIds: pendingClean,
      commitAfterWindow,
      requestGenId: opts?.requestGenId ?? this._requestGate.currentGenId(),
    });

    const { branchId: _omitId, ...recordedOpts } = opts ?? {};
    branch.replayLog.push({ kind: 'modeA', opts: replayWindow(recordedOpts, trace, noise.generated) });

    const invariantReport = this.finalizeModeAOrAPrimeWindow(
      branch,
      weights,
      trace,
      commitAfterWindow,
      pendingClean !== undefined && pendingClean.length > 0,
    );

    return Object.freeze({ branch, trace, invariantReport });
  }

  /**
   * Executes one Mode A blockwise continuous diffusion window cooperatively in `4L` layer chunks
   * (`<= 8 ms`/slice), staging all KV and branch mutations until non-cancelled completion.
   */
  async stepModeACooperative(
    opts?: SigmaSessionModeACooperativeOptions,
  ): Promise<SigmaSessionModeACooperativeOutput> {
    const branch = this.resolveBranchOrThrow(opts?.branchId);
    validateOwnedOptions(opts);
    const startRevision = branch.revision;
    const callerToken = opts?.cancellation;
    const ownedToken = callerToken === undefined ? this.createCancellationToken() : null;
    const requestGenId = callerToken?.requestGenId ?? ownedToken!.requestGenId;
    const isCancelled = (): boolean =>
      (ownedToken !== null && ownedToken.isCancelled()) ||
      callerToken?.isCancelled() === true ||
      this.branches.get(branch.branchId) !== branch ||
      branch.revision !== startRevision;
    const token: SigmaCancellationToken = {
      requestGenId,
      isCancelled,
    };

    const staged = this.stage(branch);
    const stagedBranch = staged.resolveBranchOrThrow(branch.branchId);
    const weights = staged.getWeightsForScale(stagedBranch.modelScale);
    const effectivePolicy = mergePolicy(stagedBranch.policy, opts?.policy);
    staged.flushPendingBonusToKv(stagedBranch, weights, effectivePolicy);
    const blockSize = opts?.blockSize ?? weights.config.blockSize;
    const commitStride = opts?.commitStride ?? blockSize;
    const commitAfterWindow =
      opts?.commitAfterWindow !== undefined
        ? opts.commitAfterWindow
        : opts?.deferCommitToNextM4 !== true;

    const pendingClean = stagedBranch.pendingCleanTokenIds.length
      ? stagedBranch.pendingCleanTokenIds
      : undefined;
    const pendingLen = pendingClean ? pendingClean.length : 0;
    const availAfterPending =
      stagedBranch.kvCache.capacity - (stagedBranch.kvCache.materializedLen + pendingLen);
    if (availAfterPending <= 0) {
      throw new RangeError(
        `Mode A cannot commit tokens: KV cache at capacity (${stagedBranch.kvCache.materializedLen} / ${stagedBranch.kvCache.capacity}).`,
      );
    }

    const requestedRemaining = opts?.remainingTokens ?? commitStride;
    const remainingTokens =
      commitAfterWindow && opts?.remainingTokens === undefined
        ? Math.min(requestedRemaining, availAfterPending)
        : requestedRemaining;

    const sampler =
      opts?.sampler ?? (effectivePolicy.hfRevision === 'december' ? 'U1_ddpm' : 'U2_ddim');
    const seed =
      opts?.seed ??
      deriveSigmaSeed(stagedBranch.crnSeed, 'modeA', stagedBranch.windowIndex, weights.scale);

    const numSteps = opts?.numSteps ?? 4;
    if (
      numSteps * blockSize * weights.config.vocabSize * 4 +
        auditSigmaSessionMemory(this).weightsBytes +
        524_288 >
      SIGMA_SESSION_RAM_CEILING_BYTES
    ) {
      throw new RangeError('Trace exceeds retained buffer budget');
    }

    const noise = captureNoise(opts?.prng);
    const outcome = await runModeAWindowCooperative({
      ...opts,
      prng: noise.prng,
      weights,
      kvCache: stagedBranch.kvCache,
      policy: effectivePolicy,
      sampler,
      numSteps,
      blockSize,
      commitStride,
      remainingTokens,
      windowIndex: opts?.windowIndex ?? stagedBranch.windowIndex,
      seed,
      pendingCleanTokenIds: pendingClean,
      commitAfterWindow,
      cancellation: token,
      requestGenId,
    });

    if (outcome.cancelled || outcome.trace === null || isCancelled()) {
      return Object.freeze({
        branch,
        trace: null,
        invariantReport: null,
        cancelled: true,
        maxSliceMs: outcome.maxSliceMs,
        yieldCount: outcome.yieldCount,
        requestGenId,
      });
    }

    const {
      branchId: _omitId,
      cancellation: _omitCancel,
      onProgress: _omitProg,
      yieldTurn: _omitYield,
      sliceBudgetMs: _omitSlice,
      ...recordedOpts
    } = opts ?? {};
    stagedBranch.replayLog.push({
      kind: 'modeA',
      opts: replayWindow(recordedOpts, outcome.trace, noise.generated),
    });

    const invariantReport = staged.finalizeModeAOrAPrimeWindow(
      stagedBranch,
      weights,
      outcome.trace,
      commitAfterWindow,
      pendingClean !== undefined && pendingClean.length > 0,
    );
    this.publish(staged, branch);

    return Object.freeze({
      branch,
      trace: outcome.trace,
      invariantReport,
      cancelled: false,
      maxSliceMs: outcome.maxSliceMs,
      yieldCount: outcome.yieldCount,
      requestGenId,
    });
  }

  /**
   * Executes one Mode A' Phased DMD (`U3`) window cooperatively in `4L` layer chunks
   * (`<= 8 ms`/slice), staging all KV and branch mutations until non-cancelled completion.
   */
  async stepModeAPrimeCooperative(
    opts?: SigmaSessionModeAPrimeCooperativeOptions,
  ): Promise<SigmaSessionModeACooperativeOutput> {
    const branch = this.resolveBranchOrThrow(opts?.branchId);
    validateOwnedOptions(opts);
    const startRevision = branch.revision;
    const callerToken = opts?.cancellation;
    const ownedToken = callerToken === undefined ? this.createCancellationToken() : null;
    const requestGenId = callerToken?.requestGenId ?? ownedToken!.requestGenId;
    const isCancelled = (): boolean =>
      (ownedToken !== null && ownedToken.isCancelled()) ||
      callerToken?.isCancelled() === true ||
      this.branches.get(branch.branchId) !== branch ||
      branch.revision !== startRevision;
    const token: SigmaCancellationToken = {
      requestGenId,
      isCancelled,
    };

    const staged = this.stage(branch);
    const stagedBranch = staged.resolveBranchOrThrow(branch.branchId);
    const weights = staged.getWeightsForScale(stagedBranch.modelScale);
    const effectivePolicy = mergePolicy(stagedBranch.policy, opts?.policy);
    staged.flushPendingBonusToKv(stagedBranch, weights, effectivePolicy);
    const blockSize = opts?.blockSize ?? weights.config.blockSize;
    const commitStride = opts?.commitStride ?? blockSize;
    const commitAfterWindow =
      opts?.commitAfterWindow !== undefined
        ? opts.commitAfterWindow
        : opts?.deferCommitToNextM4 !== true;

    const pendingClean = stagedBranch.pendingCleanTokenIds.length
      ? stagedBranch.pendingCleanTokenIds
      : undefined;
    const pendingLen = pendingClean ? pendingClean.length : 0;
    const availAfterPending =
      stagedBranch.kvCache.capacity - (stagedBranch.kvCache.materializedLen + pendingLen);
    if (availAfterPending <= 0) {
      throw new RangeError(
        `Mode A' cannot commit tokens: KV cache at capacity (${stagedBranch.kvCache.materializedLen} / ${stagedBranch.kvCache.capacity}).`,
      );
    }

    const requestedRemaining = opts?.remainingTokens ?? commitStride;
    const remainingTokens =
      commitAfterWindow && opts?.remainingTokens === undefined
        ? Math.min(requestedRemaining, availAfterPending)
        : requestedRemaining;

    const numPhases = opts?.numPhases ?? effectivePolicy.nativeNfe ?? 2;
    if (
      numPhases * blockSize * weights.config.vocabSize * 4 +
        auditSigmaSessionMemory(this).weightsBytes +
        524_288 >
      SIGMA_SESSION_RAM_CEILING_BYTES
    ) {
      throw new RangeError('Trace exceeds retained buffer budget');
    }

    const seed =
      opts?.seed ??
      deriveSigmaSeed(stagedBranch.crnSeed, 'modeA', stagedBranch.windowIndex, weights.scale);

    const noise = captureNoise(opts?.prng);
    const outcome = await runModeAPrimeWindowCooperative({
      ...opts,
      prng: noise.prng,
      weights,
      kvCache: stagedBranch.kvCache,
      policy: effectivePolicy,
      numPhases,
      blockSize,
      commitStride,
      remainingTokens,
      windowIndex: opts?.windowIndex ?? stagedBranch.windowIndex,
      seed,
      pendingCleanTokenIds: pendingClean,
      commitAfterWindow,
      cancellation: token,
      requestGenId,
    });

    if (outcome.cancelled || outcome.trace === null || isCancelled()) {
      return Object.freeze({
        branch,
        trace: null,
        invariantReport: null,
        cancelled: true,
        maxSliceMs: outcome.maxSliceMs,
        yieldCount: outcome.yieldCount,
        requestGenId,
      });
    }

    const {
      branchId: _omitId,
      cancellation: _omitCancel,
      onProgress: _omitProg,
      yieldTurn: _omitYield,
      sliceBudgetMs: _omitSlice,
      ...recordedOpts
    } = opts ?? {};
    stagedBranch.replayLog.push({
      kind: 'modeAPrime',
      opts: replayWindow(recordedOpts, outcome.trace, noise.generated),
    });

    const invariantReport = staged.finalizeModeAOrAPrimeWindow(
      stagedBranch,
      weights,
      outcome.trace,
      commitAfterWindow,
      pendingClean !== undefined && pendingClean.length > 0,
    );
    this.publish(staged, branch);

    return Object.freeze({
      branch,
      trace: outcome.trace,
      invariantReport,
      cancelled: false,
      maxSliceMs: outcome.maxSliceMs,
      yieldCount: outcome.yieldCount,
      requestGenId,
    });
  }

  /**
   * Executes one Mode A' Phased DMD (`U3`) window on the branch,
   * advancing KV state, bounded 24-entry `kvTailRail`, `lastCoord`, and `assertSpecInvariants()`.
   */
  stepModeAPrime(opts?: SigmaSessionModeAPrimeOptions): SigmaSessionModeAStepOutput {
    const branch = this.resolveBranchOrThrow(opts?.branchId);
    validateOwnedOptions(opts);
    if (!this.staging) {
      const staged = this.stage(branch);
      const result = staged.stepModeAPrime(opts);
      this.publish(staged, branch);
      return Object.freeze({ ...result, branch });
    }
    const weights = this.getWeightsForScale(branch.modelScale);
    const effectivePolicy = mergePolicy(branch.policy, opts?.policy);
    this.flushPendingBonusToKv(branch, weights, effectivePolicy);
    const blockSize = opts?.blockSize ?? weights.config.blockSize;
    const commitStride = opts?.commitStride ?? blockSize;
    const commitAfterWindow =
      opts?.commitAfterWindow !== undefined
        ? opts.commitAfterWindow
        : opts?.deferCommitToNextM4 !== true;

    const pendingClean = branch.pendingCleanTokenIds.length ? branch.pendingCleanTokenIds : undefined;
    const pendingLen = pendingClean ? pendingClean.length : 0;
    const availAfterPending = branch.kvCache.capacity - (branch.kvCache.materializedLen + pendingLen);
    if (availAfterPending <= 0) {
      throw new RangeError(
        `Mode A' cannot commit tokens: KV cache at capacity (${branch.kvCache.materializedLen} / ${branch.kvCache.capacity}).`,
      );
    }

    const requestedRemaining = opts?.remainingTokens ?? commitStride;
    const remainingTokens = commitAfterWindow && opts?.remainingTokens === undefined
      ? Math.min(requestedRemaining, availAfterPending)
      : requestedRemaining;

    const numPhases = opts?.numPhases ?? effectivePolicy.nativeNfe ?? 2;
    const seed =
      opts?.seed ??
      deriveSigmaSeed(branch.crnSeed, 'modeA', branch.windowIndex, weights.scale);

    const noise = captureNoise(opts?.prng);
    const trace = runModeAPrimeWindow({
      ...opts,
      prng: noise.prng,
      weights,
      kvCache: branch.kvCache,
      policy: effectivePolicy,
      numPhases,
      blockSize,
      commitStride,
      remainingTokens,
      windowIndex: opts?.windowIndex ?? branch.windowIndex,
      seed,
      pendingCleanTokenIds: pendingClean,
      commitAfterWindow,
      requestGenId: opts?.requestGenId ?? this._requestGate.currentGenId(),
    });

    const { branchId: _omitId, ...recordedOpts } = opts ?? {};
    branch.replayLog.push({ kind: 'modeAPrime', opts: replayWindow(recordedOpts, trace, noise.generated) });

    const invariantReport = this.finalizeModeAOrAPrimeWindow(
      branch,
      weights,
      trace,
      commitAfterWindow,
      pendingClean !== undefined && pendingClean.length > 0,
    );

    return Object.freeze({ branch, trace, invariantReport });
  }

  /**
   * Executes one exact Stream-1 causal autoregressive Mode B step on the branch,
   * advancing KV state, bounded 24-entry `kvTailRail`, `lastCoord`, and `assertSpecInvariants()`.
   */
  stepModeB(opts?: SigmaSessionModeBOptions): SigmaSessionModeBStepOutput {
    const branch = this.resolveBranchOrThrow(opts?.branchId);
    validateOwnedOptions(opts);
    if (!this.staging) {
      const staged = this.stage(branch);
      const result = staged.stepModeB(opts);
      this.publish(staged, branch);
      return Object.freeze({ ...result, branch });
    }
    const weights = this.getWeightsForScale(branch.modelScale);
    this.flushPendingModeACleanToKv(branch, weights, branch.policy);

    let inputTokenId: number;
    let consumedPendingBonus = false;
    if (opts?.tokenId !== undefined) {
      if (
        !Number.isInteger(opts.tokenId) ||
        opts.tokenId < 0 ||
        opts.tokenId >= weights.config.vocabSize
      ) {
        throw new RangeError(
          `Invalid Mode B tokenId ${String(opts.tokenId)}: expected integer in [0, ${weights.config.vocabSize - 1}].`,
        );
      }
      if (
        branch.pendingBonusTokenId !== null &&
        branch.kvCache.materializedLen + 1 >= branch.kvCache.capacity
      ) {
        throw new RangeError(
          `Mode B KV cache cannot materialize pending bonus token and explicit tokenId: materializedLen (${branch.kvCache.materializedLen}) + 2 > capacity (${branch.kvCache.capacity}).`,
        );
      }
      this.flushPendingBonusToKv(branch, weights, branch.policy);
      inputTokenId = opts.tokenId;
    } else if (branch.pendingBonusTokenId !== null) {
      inputTokenId = branch.pendingBonusTokenId;
      consumedPendingBonus = true;
    } else if (branch.prefixLastLogits !== null) {
      inputTokenId = argmaxLogitsRow(branch.prefixLastLogits);
    } else {
      inputTokenId = branch.kvCache.materializedLen === 0 ? weights.config.bosTokenId
        : argmaxLogitsRow(reconstructLastMaterializedLogits(branch.kvCache, weights,
            { weights, kvCache: branch.kvCache }, false));
    }

    const stepRes = runModeBStep(inputTokenId, branch.kvCache, weights, branch.policy, {
      ...opts,
      stepIndex: opts?.stepIndex ?? branch.stepIndex,
      requestGenId: opts?.requestGenId ?? this._requestGate.currentGenId(),
    });

    const slotIndex = stepRes.positionId;
    const norms = computeSlotKvLayerNLNorms(branch.kvCache, slotIndex, true);

    if (consumedPendingBonus) {
      branch.pendingBonusTokenId = null;
      // Update pending tail-rail entry in place if present.
      let updatedExisting = false;
      for (let i = branch.kvTailRail.length - 1; i >= 0; i--) {
        if (branch.kvTailRail[i].slotIndex === slotIndex && !branch.kvTailRail[i].materialized) {
          branch.kvTailRail[i] = Object.freeze({
            ...branch.kvTailRail[i],
            sourceMode: 'B',
            origin: 'modeB_ar',
            materialized: true,
            kPend: 0,
            layerNLKeyNorm: norms.keyNorm,
            layerNLValNorm: norms.valNorm,
          });
          updatedExisting = true;
          break;
        }
      }
      if (!updatedExisting) {
        pushTailRailEntry(branch.kvTailRail, {
          slotIndex,
          tokenId: inputTokenId,
          tokenText: defaultDecodeToken(inputTokenId),
          sourceMode: 'B',
          origin: 'modeB_ar',
          materialized: true,
          kPend: 0,
          windowIndex: branch.windowIndex,
          layerNLKeyNorm: norms.keyNorm,
          layerNLValNorm: norms.valNorm,
        });
      }
    } else {
      branch.committedTokens.push(inputTokenId);
      pushTailRailEntry(branch.kvTailRail, {
        slotIndex,
        tokenId: inputTokenId,
        tokenText: defaultDecodeToken(inputTokenId),
        sourceMode: 'B',
        origin: 'modeB_ar',
        materialized: true,
        kPend: 0,
        windowIndex: branch.windowIndex,
        layerNLKeyNorm: norms.keyNorm,
        layerNLValNorm: norms.valNorm,
      });
    }

    branch.prefixLastLogits = Float32Array.from(stepRes.logits);
    branch.mode = 'B';
    branch.stepIndex += 1;

    const prevSteps: readonly SigmaModeBStepSnapshot[] = branch.lastModeBTrace?.steps ?? [];
    const { stepIndex, coord, inputTokenId: input, positionId, logits, probs, nextTokenId,
      nextTokenProb, nllNats, allowedPairs } = stepRes;
    const allSteps: SigmaModeBStepSnapshot[] = [...prevSteps, {
      stepIndex, coord, inputTokenId: input, positionId, logits: logits.slice(), probs: probs.slice(),
      nextTokenId, nextTokenProb, nllNats, allowedPairs,
    }];
    // Cap accumulated trace steps at capacity (<= T_max_viz) to prevent unbounded RAM growth.
    if (allSteps.length > branch.kvCache.capacity) {
      allSteps.splice(0, allSteps.length - branch.kvCache.capacity);
    }
    const genIds = new Int32Array(allSteps.length);
    let totalNll = 0.0;
    for (let i = 0; i < allSteps.length; i++) {
      genIds[i] = allSteps[i].nextTokenId;
      totalNll += allSteps[i].nllNats;
    }

    const trace: SigmaModeBTrace = {
      mode: 'B',
      scale: weights.scale,
      weightHash: weights.weightHash,
      promptLen: branch.promptTokenIds.length,
      generatedTokenIds: genIds,
      steps: Object.freeze(allSteps),
      totalNllNats: totalNll,
      meanNllNats: allSteps.length > 0 ? totalNll / allSteps.length : 0.0,
    };

    branch.lastModeBTrace = trace;
    branch.lastCoord = stepRes.coord;

    const { branchId: _omitId, ...recordedOpts } = opts ?? {};
    branch.replayLog.push({ kind: 'modeB', opts: replayValues(recordedOpts) });

    const invariantReport = assertSpecInvariants(branch, weights);
    branch.lastInvariantReport = invariantReport;

    return Object.freeze({ branch, step: stepRes, trace, invariantReport });
  }

  /**
   * Executes one Mode C self-speculative decoding round (`III-A`, `III-B`, or `hf_eager`) on the branch,
   * advancing KV state, pending bonus shuttle (`k_pend in {0, 1}`), bounded 24-entry `kvTailRail`,
   * `lastCoord`, and `assertSpecInvariants()`.
   */
  stepModeC(opts?: SigmaSessionModeCOptions): SigmaSessionModeCStepOutput {
    const branch = this.resolveBranchOrThrow(opts?.branchId);
    validateOwnedOptions(opts);
    if (!this.staging) {
      const staged = this.stage(branch);
      const result = staged.stepModeC(opts);
      this.publish(staged, branch);
      return Object.freeze({ ...result, branch });
    }
    const weights = this.getWeightsForScale(branch.modelScale);
    const effectivePolicy = mergePolicy(branch.policy, opts?.policy);
    this.flushPendingModeACleanToKv(branch, weights, effectivePolicy);
    const schedule = opts?.schedule ?? effectivePolicy.modeCSchedule;
    const roundIndex = opts?.roundIndex ?? branch.windowIndex + 1;
    const seed =
      opts?.seed ??
      deriveSigmaSeed(branch.crnSeed, 'modeC', roundIndex, weights.scale);

    const hadIncomingPending = branch.pendingBonusTokenId !== null;
    const incomingSlotIndex = branch.kvCache.materializedLen;

    const noise = captureNoise(opts?.prng);
    const round = runModeCRound({
      ...opts,
      prng: noise.prng,
      weights,
      kvCache: branch.kvCache,
      policy: effectivePolicy,
      schedule,
      pendingBonusTokenId: branch.pendingBonusTokenId,
      prefixLastLogits: branch.prefixLastLogits,
      roundIndex,
      seed,
      requestGenId: opts?.requestGenId ?? this._requestGate.currentGenId(),
    });

    // If an incoming pending bonus token was just materialized in Row 0 / Call 0, update its tail-rail entry.
    if (hadIncomingPending) {
      const norms = computeSlotKvLayerNLNorms(branch.kvCache, incomingSlotIndex, true);
      for (let i = branch.kvTailRail.length - 1; i >= 0; i--) {
        if (branch.kvTailRail[i].slotIndex === incomingSlotIndex && !branch.kvTailRail[i].materialized) {
          branch.kvTailRail[i] = Object.freeze({
            ...branch.kvTailRail[i],
            origin: 'modeC_bonus_materialized',
            materialized: true,
            kPend: 0,
            layerNLKeyNorm: norms.keyNorm,
            layerNLValNorm: norms.valNorm,
          });
          break;
        }
      }
    }

    // Append `a` accepted draft tokens (materialized) + `1` bonus token (`materialized` iff `kPendOut === 0`).
    const acceptedBaseSlot = round.tCurr;
    for (let i = 0; i < round.scissor.acceptedTokenIds.length; i++) {
      const tok = round.scissor.acceptedTokenIds[i];
      const slotIndex = acceptedBaseSlot + i;
      branch.committedTokens.push(tok);
      const norms = computeSlotKvLayerNLNorms(branch.kvCache, slotIndex, true);
      pushTailRailEntry(branch.kvTailRail, {
        slotIndex,
        tokenId: tok,
        tokenText: defaultDecodeToken(tok),
        sourceMode: 'C',
        origin: 'modeC_accepted',
        materialized: true,
        kPend: 0,
        windowIndex: round.roundIndex,
        layerNLKeyNorm: norms.keyNorm,
        layerNLValNorm: norms.valNorm,
      });
    }

    const bonusSlot = acceptedBaseSlot + round.acceptedLen;
    const bonusMaterialized = round.kPendOut === 0;
    const bonusNorms = computeSlotKvLayerNLNorms(branch.kvCache, bonusSlot, bonusMaterialized);
    branch.committedTokens.push(round.bonusTokenId);
    pushTailRailEntry(branch.kvTailRail, {
      slotIndex: bonusSlot,
      tokenId: round.bonusTokenId,
      tokenText: defaultDecodeToken(round.bonusTokenId),
      sourceMode: 'C',
      origin: bonusMaterialized ? 'modeC_bonus_materialized' : 'modeC_bonus_pending',
      materialized: bonusMaterialized,
      kPend: round.kPendOut,
      windowIndex: round.roundIndex,
      layerNLKeyNorm: bonusNorms.keyNorm,
      layerNLValNorm: bonusNorms.valNorm,
    });

    if (round.kPendOut === 1) {
      branch.pendingBonusTokenId = round.bonusTokenId;
      branch.prefixLastLogits = null;
    } else {
      branch.pendingBonusTokenId = null;
      branch.prefixLastLogits =
        round.nextPrefixLastLogits !== null ? Float32Array.from(round.nextPrefixLastLogits) : null;
    }

    branch.mode = 'C';
    branch.windowIndex += 1;
    branch.stepIndex += 1;
    branch.lastModeCRound = snapshotModeC(round);
    branch.lastCoord = round.coord;

    const { branchId: _omitId, ...recordedOpts } = opts ?? {};
    branch.replayLog.push({ kind: 'modeC', opts: replayValues({ ...recordedOpts, draftNoiseZ1: recordedOpts.draftNoiseZ1 ?? noise.generated[0] }) });

    const invariantReport = assertSpecInvariants(branch, weights);
    branch.lastInvariantReport = invariantReport;

    return Object.freeze({ branch, round, invariantReport });
  }

  /**
   * Executes synchronous Paper-Only `FP64` single-block `M5` Mode D NELBO scoring on the branch
   * without mutating the branch's persistent clean KV cache slab.
   */
  runModeDSyncOnBranch(opts: SigmaSessionModeDOptions): SigmaSessionModeDOutput {
    const snapshot = this.scoringRequest(opts);
    return this.finishScore(snapshot, runModeDSync(snapshot.inputs));
  }

  private scoringRequest(opts: SigmaSessionModeDOptions) {
    if ('promptIds' in opts || 'promptTokenIds' in opts || 'kvCache' in opts)
      throw new RangeError('The branch owns its prompt');
    const branch = this.resolveBranchOrThrow(opts.branchId);
    const weights = this.getWeightsForScale(branch.modelScale);
    const revision = branch.revision;
    const token = opts.cancellation ?? this.createCancellationToken();
    const generation = this.currentRequestGenId();
    const cancellation = {
      requestGenId: token.requestGenId,
      isCancelled: () => token.isCancelled() || generation !== this.currentRequestGenId() ||
        branch !== this.getBranch(branch.branchId) || revision !== branch.revision,
    };
    const saved = replayValues(opts);
    const inputs = {
      ...saved, ...snapshotSigmaPrefix(branch, weights), cancellation,
      onProgress: opts.onProgress, yieldTurn: opts.yieldTurn, now: opts.now,
      policy: mergePolicy(branch.policy, opts.policy),
      seed: opts.seed ?? deriveSigmaSeed(branch.crnSeed, 'modeD', branch.windowIndex, weights.scale),
    };
    return { branch, inputs, saved };
  }

  private finishScore(request: ReturnType<SigmaSession['scoringRequest']>, result: SigmaModeDResultEx): SigmaSessionModeDOutput {
    const { branch, inputs, saved } = request;
    if (result.cancelled || inputs.cancellation.isCancelled())
      return Object.freeze({ branch, result, invariantReport: null, cancelled: true });
    const staged = this.staging ? this : this.stage(branch);
    const b = staged.resolveBranchOrThrow(branch.branchId);
    b.kvCache = branch.kvCache;
    b.mode = 'D';
    b.stepIndex++;
    b.lastModeDResult = result;
    b.lastCoord = buildBranchCoord(b, inputs.weights, {
      mode: 'D', gamma: result.gamma0, streamBranch: 'C', slotIndex: Math.max(0,result.candidateLen-1),
    });
    const lastAction = b.replayLog[b.replayLog.length - 1];
    if (lastAction !== undefined && lastAction.kind === 'modeD') {
      b.replayLog[b.replayLog.length - 1] = { kind: 'modeD', opts: saved };
    } else {
      b.replayLog.push({ kind: 'modeD', opts: saved });
    }
    const invariantReport = assertSpecInvariants(b, inputs.weights);
    b.lastInvariantReport = invariantReport;
    if (!this.staging) this.publish(staged, branch, false);
    return Object.freeze({ branch, result, invariantReport, cancelled: false });
  }

  async runModeDCooperativeOnBranch(opts: SigmaSessionModeDOptions): Promise<SigmaSessionModeDOutput> {
    const snapshot = this.scoringRequest(opts);
    return this.finishScore(snapshot, await runModeDCooperative(snapshot.inputs, opts.onProgress));
  }

  // --------------------------------------------------------------------------
  // CONVENIENCE METHODS FOR FAULT LAB, INVARIANTS & RAM AUDIT
  // --------------------------------------------------------------------------

  runFaultBreakerComparison(
    faultId: SigmaFaultBreakerId,
    opts?: SigmaFaultComparisonOptions,
  ): SigmaFaultComparisonResult {
    return runFaultBreakerComparison(this, faultId, opts);
  }

  auditBranchInvariants(
    branchId?: string,
    faultContext?: SigmaInvariantFaultContext,
  ): SigmaInvariantAuditReport {
    const branch = this.resolveBranchOrThrow(branchId);
    const weights = this.getWeightsForScale(branch.modelScale);
    const report = assertSpecInvariants(branch, weights, faultContext);
    branch.lastInvariantReport = report;
    return report;
  }

  auditMemory(extraBuffers?: unknown): SigmaSessionMemoryAudit {
    return auditSigmaSessionMemory(this, extraBuffers);
  }
}

/**
 * Factory creating a configured `SigmaSession` holding co-resident `C1` + `C2` weights,
 * bounded `<= 3` immutable CoW CRN branches, monotonic `requestGenId` cancellation gate,
 * and clean-room invariant / RAM auditors.
 */
export function createSigmaSession(opts?: SigmaSessionOptions): SigmaSession {
  return new SigmaSession(opts);
}

/**
 * Helper returning the configured miniature config for a branch's scale.
 */
export function getBranchMiniConfig(branch: Pick<SigmaBranchState, 'modelScale'>) {
  return SIGMA_MINI_CONFIGS[branch.modelScale];
}
