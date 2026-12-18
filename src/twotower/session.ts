/**
 * Immutable-by-Contract Interactive TwoTower Session State Architecture (`src/twotower/session.ts`)
 *
 * Pure headless session store for Nemotron-Labs-TwoTower providing:
 *   1. Explicit, individually inspectable lifecycle transitions across ALL three execution modes:
 *      - `'context_prefill'` (`runTwoTowerContextPrefillWithTrace`, split `[0..P-2]` + `[P-1]`)
 *      - `'ar_step'` (`runTwoTowerArStep`)
 *      - `'mock_ar_step'` (`runTwoTowerMockArStep`, `KV[:-1]` + `mambaS2`, unmodulated)
 *      - `'diffusion_block_init'` (single shared ~78 KiB `TwoTowerBlockConditioningBase`)
 *      - `'diffusion_refinement'` (individual Denoiser pass `r`, leaving `xt` unchanged)
 *      - `'diffusion_confidence_commit'` (`runConfidenceUnmaskStep` + presentation-safe view +
 *        deterministic keyed variate provenance)
 *      - `'diffusion_block_commit'` (explicit commit from `'completed_uncommitted'` to Context Tower)
 *   2. Full explicit identity taxonomy (`TwoTowerRecordIdentity`) and frozen `configAtStep` on every
 *      record, with strict parameter-change non-retroactivity.
 *   3. Bounded branching history (`maxBranches`, `maxRecords`), backward/forward navigation,
 *      automatic non-destructive branching when stepping from a rewound cursor, active-branch-safe
 *      deletion, and restart.
 *   4. Automatic trace memory hygiene (`retainEagerTracesOnHistory = false` by default) and explicit
 *      `pruneInactiveSessionTraces` with 0-ULP lazy Context & Denoiser reconstruction.
 *   5. Exact deduplicated `Set<ArrayBufferLike>` session memory accounting
 *      (`measureTwoTowerSessionRetainedBytes`).
 *
 * Pure headless TypeScript — zero DOM, WebGL, scene, or render imports; zero `Math.random()`.
 */

import { DEFAULT_RETAINED_TRACE_BAYS } from '../math/hybridFlow';
import {
  buildBlockConditioningBase,
  buildContextConditioningState,
  deriveRefinementConditioningView,
  measureConditioningTypedArrayBytes,
  validateContextSnapshot,
  type TwoTowerBlockConditioningBase,
  type TwoTowerContextConditioningState,
  type TwoTowerContextSnapshot,
} from './contracts';
import {
  TWOTOWER_DEFAULT_BLOCK_SIZE,
  TWOTOWER_DEFAULT_CONFIDENCE_THRESHOLD,
  TWOTOWER_DEFAULT_KV_CAPACITY,
  TWOTOWER_DEFAULT_STEPS_PER_BLOCK,
  TWOTOWER_DEFAULT_TEMPERATURE,
  TWOTOWER_MAX_QUERY_LEN,
  commitTwoTowerBlockToContextWithTrace,
  runTwoTowerArStep,
  runTwoTowerContextPrefillWithTrace,
  runTwoTowerDenoiserPass,
  runTwoTowerMockArStep,
  type TwoTowerContextExecutionResult,
  type TwoTowerDenoiserPassResult,
} from './execution';
import type { TwoTowerModelParameters } from './parameters';
import {
  blockContainsEos,
  buildSamplerStepPresentation,
  deriveRefinementUniformVariates,
  runConfidenceUnmaskStep,
  type ConfidenceUnmaskStepResult,
  type SamplerStepPresentation,
} from './sampler';
import type { TwoTowerExecutionMode } from './spec';

// ============================================================================
// CONSTANTS & DEFAULTS
// ============================================================================

export const DEFAULT_TWOTOWER_SESSION_MAX_BRANCHES = 12 as const;
export const DEFAULT_TWOTOWER_SESSION_MAX_RECORDS = 128 as const;
/** Default byte budget (`3.00 MiB`) for the bounded checkpoint & trace-handle LRU pool. */
export const DEFAULT_TWOTOWER_CHECKPOINT_POOL_MAX_BYTES = 3 * 1024 * 1024;
/** Default stride for retained Context checkpoint anchors along each branch. */
export const DEFAULT_TWOTOWER_CHECKPOINT_STRIDE = 4 as const;
/** Maximum supported browser-simulator KV horizon (`kvCapacity <= 64`). */
export const TWOTOWER_MAX_KV_CAPACITY = 64 as const;
/** Supported UI horizon presets (default stays `24` in `TWOTOWER_MINI_CONFIG`). */
export const TWOTOWER_SUPPORTED_KV_CAPACITIES = Object.freeze([24, 40, 64] as const);
export const DEFAULT_TWOTOWER_SESSION_ID = 'twotower-session-1' as const;
export const DEFAULT_TWOTOWER_SESSION_SAMPLING_SEED = 20260701 as const;
export const DEFAULT_TWOTOWER_PROMPT_TOKENS: readonly number[] = Object.freeze([
  0, 1, 2, 3, 4, 5, 6, 7,
]);

export interface TwoTowerCheckpointPoolStats {
  readonly maxPoolBytes: number;
  readonly usedBytes: number;
  readonly checkpointStride: number;
  readonly residentSnapshotCount: number;
  readonly residentExecutionCount: number;
  readonly residentConditioningBaseCount: number;
  readonly residentDenoiserPassCount: number;
  readonly hitCount: number;
  readonly missCount: number;
  readonly evictionCount: number;
  readonly replayCount: number;
}

// ============================================================================
// PUBLIC TYPES
// ============================================================================

export type TwoTowerSessionTransitionKind =
  | 'context_prefill'
  | 'ar_step'
  | 'mock_ar_step'
  | 'diffusion_block_init'
  | 'diffusion_refinement'
  | 'diffusion_confidence_commit'
  | 'diffusion_block_commit';

export type TwoTowerSessionLifecyclePhase =
  | 'ready'
  | 'block_initialized'
  | 'refinement_denoised'
  | 'block_refining'
  | 'completed_uncommitted'
  | 'eos_terminated'
  | 'capacity_exhausted';

export type TwoTowerActiveBlockStatus =
  | 'initialized'
  | 'awaiting_confidence_commit'
  | 'refining'
  | 'completed_uncommitted';

export type TwoTowerVariateProvenanceMode =
  | 'greedy_none'
  | 'derived_deterministic'
  | 'caller_explicit';

export interface TwoTowerVariateProvenance {
  readonly mode: TwoTowerVariateProvenanceMode;
  readonly samplingSeed: number | null;
  readonly derivationKey: string | null;
  readonly variateDigest: string | null;
  readonly variates: Float32Array | null;
}

export interface TwoTowerSessionConfig {
  readonly mode: TwoTowerExecutionMode;
  readonly blockSize: number;
  readonly stepsPerBlock: number;
  readonly confidenceThreshold: number;
  readonly temperature: number;
  readonly eosTokenIds: readonly number[];
  readonly samplingSeed: number;
}

export interface TwoTowerSessionConfigPatch {
  readonly mode?: TwoTowerExecutionMode;
  readonly blockSize?: number;
  readonly stepsPerBlock?: number;
  readonly confidenceThreshold?: number;
  readonly temperature?: number;
  readonly eosTokenIds?: number | readonly number[];
  readonly samplingSeed?: number;
}

export interface TwoTowerActiveBlockConfig {
  readonly blockId: number;
  readonly blockSize: number;
  readonly stepsPerBlock: number;
}

export interface TwoTowerRecordIdentity {
  readonly modelId: string;
  readonly twoTowerFingerprint: string;
  readonly contextParameterFingerprint: string;
  readonly denoiserParameterFingerprint: string;
  readonly sourceCacheDigest: string;
  readonly sourceSnapshotDigest: string | null;
  readonly resultCacheDigest: string;
  readonly resultSnapshotDigest: string;
  readonly sessionId: string;
  readonly branchId: string;
  readonly recordId: string;
  readonly parentRecordId: string | null;
  readonly recordIndex: number;
  readonly blockId: number | null;
  readonly refinementIndex: number | null;
  readonly absoluteTokenStart: number;
  readonly absoluteTokenRange: readonly [number, number];
}

export type TwoTowerSessionTermination =
  | {
      readonly reason: 'eos';
      readonly mode: TwoTowerExecutionMode;
      readonly committedPrefixLen: number;
      readonly blockId: number | null;
      readonly triggerTokenIds: readonly number[];
    }
  | {
      readonly reason: 'capacity_exhausted';
      readonly committedPrefixLen: number;
      readonly kvCapacity: number;
    };

export interface TwoTowerActiveDiffusionBlock {
  readonly blockId: number;
  readonly status: TwoTowerActiveBlockStatus;
  readonly blockConfig: TwoTowerActiveBlockConfig;
  readonly absoluteTokenStart: number;
  readonly absoluteTokenRange: readonly [number, number];
  /** Single immutable shared conditioning base (~78 KiB) across all refinements of this block. */
  readonly conditioningBase: TwoTowerBlockConditioningBase;
  /** Current noisy/partially-unmasked block token IDs of length `blockConfig.blockSize`. */
  readonly currentTokens: readonly number[];
  readonly currentTokenLabels: readonly string[];
  readonly nMasked: number;
  /** Count of completed `(refinement -> confidence_commit)` pairs for this block. */
  readonly completedRefinements: number;
  /** Pending refinement index when `status === 'awaiting_confidence_commit'`, else `null`. */
  readonly pendingRefinementIndex: number | null;
  readonly pendingConditioning: TwoTowerContextConditioningState | null;
  readonly pendingDenoiserPass: TwoTowerDenoiserPassResult | null;
  readonly latestUnmaskStep: ConfidenceUnmaskStepResult | null;
  readonly latestSamplerPresentation: SamplerStepPresentation | null;
  readonly contextCommitted: false;
  readonly pendingEosInBlock: boolean;
  readonly pendingEosTokenIds: readonly number[];
  readonly nfe: number;
  readonly earlyCompleted: boolean;
}

export interface TwoTowerSessionRecordBase {
  readonly kind: TwoTowerSessionTransitionKind;
  readonly identity: TwoTowerRecordIdentity;
  readonly configAtStep: TwoTowerSessionConfig;
  readonly lifecyclePhase: TwoTowerSessionLifecyclePhase;
  readonly contextSnapshot: TwoTowerContextSnapshot;
  readonly committedPrefixLen: number;
  readonly kvCapacity: number;
  readonly nextBlockId: number;
  readonly activeBlock: TwoTowerActiveDiffusionBlock | null;
  readonly termination: TwoTowerSessionTermination | null;
  readonly contextExecution: TwoTowerContextExecutionResult | null;
  readonly conditioning: TwoTowerContextConditioningState | null;
  readonly denoiserPass: TwoTowerDenoiserPassResult | null;
}

export interface TwoTowerSessionContextPrefillRecord extends TwoTowerSessionRecordBase {
  readonly kind: 'context_prefill';
  readonly activeBlock: null;
  readonly contextExecution: TwoTowerContextExecutionResult;
  readonly conditioning: null;
  readonly denoiserPass: null;
  readonly promptTokenIds: readonly number[];
  readonly promptTokenLabels: readonly string[];
}

export interface TwoTowerSessionArStepRecord extends TwoTowerSessionRecordBase {
  readonly kind: 'ar_step';
  readonly activeBlock: null;
  readonly contextExecution: TwoTowerContextExecutionResult;
  readonly conditioning: null;
  readonly denoiserPass: null;
  readonly selectionLogits: Float32Array;
  readonly selectionProbs: Float32Array;
  readonly selectedTokenId: number;
  readonly selectedTokenLabel: string;
  readonly wasExplicitTokenOverride: boolean;
}

export interface TwoTowerSessionMockArStepRecord extends TwoTowerSessionRecordBase {
  readonly kind: 'mock_ar_step';
  readonly activeBlock: null;
  readonly contextExecution: TwoTowerContextExecutionResult;
  readonly conditioning: TwoTowerContextConditioningState;
  readonly denoiserPass: TwoTowerDenoiserPassResult;
  readonly selectionLogits: Float32Array;
  readonly selectionProbs: Float32Array;
  readonly selectedTokenId: number;
  readonly selectedTokenLabel: string;
  readonly wasExplicitTokenOverride: boolean;
}

export interface TwoTowerSessionDiffusionBlockInitRecord extends TwoTowerSessionRecordBase {
  readonly kind: 'diffusion_block_init';
  readonly activeBlock: TwoTowerActiveDiffusionBlock;
  readonly contextExecution: null;
  readonly conditioning: null;
  readonly denoiserPass: null;
  readonly blockConfig: TwoTowerActiveBlockConfig;
  readonly conditioningBase: TwoTowerBlockConditioningBase;
  readonly initialBlockTokens: readonly number[];
  readonly initialBlockLabels: readonly string[];
}

export interface TwoTowerSessionDiffusionRefinementRecord extends TwoTowerSessionRecordBase {
  readonly kind: 'diffusion_refinement';
  readonly activeBlock: TwoTowerActiveDiffusionBlock;
  readonly contextExecution: null;
  readonly conditioning: TwoTowerContextConditioningState;
  readonly denoiserPass: TwoTowerDenoiserPassResult;
  readonly blockConfig: TwoTowerActiveBlockConfig;
  readonly conditioningBase: TwoTowerBlockConditioningBase;
  readonly refinementIndex: number;
  readonly xtInput: readonly number[];
  readonly xtInputLabels: readonly string[];
  readonly tModel: number;
}

export interface TwoTowerSessionDiffusionConfidenceCommitRecord
  extends TwoTowerSessionRecordBase {
  readonly kind: 'diffusion_confidence_commit';
  readonly activeBlock: TwoTowerActiveDiffusionBlock;
  readonly contextExecution: null;
  readonly conditioning: TwoTowerContextConditioningState;
  readonly denoiserPass: TwoTowerDenoiserPassResult;
  readonly blockConfig: TwoTowerActiveBlockConfig;
  readonly conditioningBase: TwoTowerBlockConditioningBase;
  readonly refinementIndex: number;
  readonly unmaskStep: ConfidenceUnmaskStepResult;
  readonly samplerPresentation: SamplerStepPresentation;
  readonly variateProvenance: TwoTowerVariateProvenance;
}

export interface TwoTowerSessionDiffusionBlockCommitRecord extends TwoTowerSessionRecordBase {
  readonly kind: 'diffusion_block_commit';
  readonly activeBlock: null;
  readonly contextExecution: TwoTowerContextExecutionResult;
  readonly conditioning: null;
  readonly denoiserPass: null;
  readonly blockConfig: TwoTowerActiveBlockConfig;
  readonly committedBlockTokens: readonly number[];
  readonly committedBlockLabels: readonly string[];
  readonly nfe: number;
  readonly earlyCompleted: boolean;
  readonly stoppedByEos: boolean;
}

export type TwoTowerSessionRecord =
  | TwoTowerSessionContextPrefillRecord
  | TwoTowerSessionArStepRecord
  | TwoTowerSessionMockArStepRecord
  | TwoTowerSessionDiffusionBlockInitRecord
  | TwoTowerSessionDiffusionRefinementRecord
  | TwoTowerSessionDiffusionConfidenceCommitRecord
  | TwoTowerSessionDiffusionBlockCommitRecord;

export type TwoTowerContextExecutingRecord =
  | TwoTowerSessionContextPrefillRecord
  | TwoTowerSessionArStepRecord
  | TwoTowerSessionMockArStepRecord
  | TwoTowerSessionDiffusionBlockCommitRecord;

export interface TwoTowerLatestContextExecution {
  readonly record: TwoTowerContextExecutingRecord;
  readonly branchCursorIndex: number;
  readonly execution: TwoTowerContextExecutionResult;
}

export interface TwoTowerSessionBranch {
  readonly branchId: string;
  readonly label: string;
  readonly parentBranchId: string | null;
  readonly forkPointRecordId: string | null;
  readonly forkPointRecordIndex: number | null;
  /** Local address while the fork ancestor is retained. */
  readonly forkPointIndex: number | null;
  readonly createdAtSeq: number;
  readonly lastActiveSeq: number;
  readonly records: readonly TwoTowerSessionRecord[];
  readonly cursorIndex: number;
}

export interface TwoTowerSessionBounds {
  readonly maxBranches: number;
  readonly maxRecords: number;
}

export interface TwoTowerSessionTraceRetention {
  readonly retainedTraceBays: readonly number[];
  readonly maxRetainedTraces: number;
  readonly retainEagerTracesOnHistory: boolean;
}

export interface TwoTowerSession {
  readonly sessionId: string;
  readonly model: TwoTowerModelParameters;
  readonly kvCapacity: number;
  readonly promptTokenIds: readonly number[];
  readonly promptTokenLabels: readonly string[];
  readonly bounds: TwoTowerSessionBounds;
  readonly traceRetention: TwoTowerSessionTraceRetention;
  readonly pendingConfig: TwoTowerSessionConfig;
  readonly branches: readonly TwoTowerSessionBranch[];
  readonly activeBranchId: string;
  readonly nextBranchOrdinal: number;
  readonly mutationSeq: number;
}

export interface TwoTowerSessionCapabilities {
  readonly lifecyclePhase: TwoTowerSessionLifecyclePhase;
  readonly isTerminated: boolean;
  readonly terminationReason: 'eos' | 'capacity_exhausted' | null;
  readonly committedPrefixLen: number;
  readonly kvCapacity: number;
  readonly remainingKvCapacity: number;
  readonly pendingBlockSize: number;
  readonly hasActiveBlock: boolean;
  readonly activeBlockStatus: TwoTowerActiveBlockStatus | null;
  readonly isAtBranchTail: boolean;
  readonly willAutoForkOnMutatingStep: boolean;
  readonly canStepAr: boolean;
  readonly canStepMockAr: boolean;
  readonly canInitDiffusionBlock: boolean;
  readonly canRunDiffusionRefinement: boolean;
  readonly canCommitRefinementConfidence: boolean;
  readonly canCommitActiveBlockToContext: boolean;
  readonly canStepNext: boolean;
  readonly nextTransitionKind: TwoTowerSessionTransitionKind | null;
  readonly canNavigateBack: boolean;
  readonly canNavigateForward: boolean;
  readonly canForkBranch: boolean;
  readonly canDeleteAnyBranch: boolean;
}

export interface TwoTowerSessionMemoryBreakdown {
  /** Total session-owned deduplicated typed-array bytes (excludes read-only `sharedModelWeightBytes`). */
  readonly totalRetainedBytes: number;
  /** Persistent Context snapshots (`ctxState` + `mambaS2` + `arLogits` + `arProbs`). */
  readonly contextSnapshotBytes: number;
  /** Cross-tower read-only conditioning buffers (`TwoTowerBlockConditioningBase` + Mock-AR conditioning). */
  readonly blockConditioningBytes: number;
  /** Context Tower segment trace handles (private checkpoints + retained eager/LRU bay traces). */
  readonly contextTraceBytes: number;
  /** Denoiser Tower pass handles (private checkpoints + deduplicated private conditioning + retained traces). */
  readonly denoiserTraceBytes: number;
  /** Sampler & selection buffers (`unmaskStep`, `variateProvenance`, AR/Mock-AR selection logits/probs). */
  readonly samplerAndSelectionBytes: number;
  /** Shared read-only model weights owned by `session.model` (NEVER duplicated across sessions/branches/records). */
  readonly sharedModelWeightBytes: number;
  /** Combined footprint (`totalRetainedBytes + sharedModelWeightBytes`). */
  readonly totalIncludingModelWeightsBytes: number;
  readonly uniqueRecordCount: number;
  readonly branchCount: number;
  readonly uniqueContextSnapshotCount: number;
  readonly uniqueBlockConditioningCount: number;
}

export interface CreateTwoTowerSessionOptions {
  readonly sessionId?: string;
  readonly promptTokenIds?: readonly number[];
  readonly promptTokenLabels?: readonly string[];
  readonly kvCapacity?: number;
  readonly mode?: TwoTowerExecutionMode;
  readonly blockSize?: number;
  readonly stepsPerBlock?: number;
  readonly confidenceThreshold?: number;
  readonly temperature?: number;
  readonly eosTokenIds?: number | readonly number[];
  readonly samplingSeed?: number;
  readonly maxBranches?: number;
  readonly maxRecords?: number;
  readonly maxCheckpointPoolBytes?: number;
  readonly checkpointStride?: number;
  readonly retainedTraceBays?: readonly number[];
  readonly maxRetainedTraces?: number;
  readonly retainEagerTracesOnHistory?: boolean;
  readonly initialBranchLabel?: string;
}

export interface RestartTwoTowerSessionOptions {
  readonly sessionId?: string;
  readonly promptTokenIds?: readonly number[];
  readonly promptTokenLabels?: readonly string[];
  readonly kvCapacity?: number;
  readonly configPatch?: TwoTowerSessionConfigPatch;
  readonly maxBranches?: number;
  readonly maxRecords?: number;
  readonly maxCheckpointPoolBytes?: number;
  readonly checkpointStride?: number;
  readonly retainedTraceBays?: readonly number[];
  readonly maxRetainedTraces?: number;
  readonly retainEagerTracesOnHistory?: boolean;
  readonly initialBranchLabel?: string;
}

export interface ForkTwoTowerSessionBranchOptions {
  readonly fromCursorIndex?: number;
  readonly label?: string;
  readonly configPatch?: TwoTowerSessionConfigPatch;
  readonly switchToNewBranch?: boolean;
}

export interface StepTwoTowerArOptions {
  readonly nextTokenId?: number;
  readonly nextTokenLabel?: string;
}

export interface StepTwoTowerMockArOptions {
  readonly nextTokenId?: number;
  readonly nextTokenLabel?: string;
}

export interface InitTwoTowerDiffusionBlockOptions {
  readonly blockSize?: number;
  readonly stepsPerBlock?: number;
  readonly initialBlockTokens?: readonly number[];
}

export interface RunTwoTowerDiffusionRefinementOptions {
  readonly tOverride?: number;
}

export interface CommitTwoTowerRefinementConfidenceOptions {
  readonly variateVersion?: 1 | 2;
  readonly confidenceThreshold?: number;
  readonly temperature?: number;
  readonly samplingSeed?: number;
  readonly uniformVariates?: Float32Array | readonly number[];
}

export interface CommitTwoTowerActiveBlockOptions {
  readonly eosTokenIds?: number | readonly number[];
}

// ============================================================================
// INTERNAL PRIVATE ISOLATION & VALIDATION HELPERS
// ============================================================================

interface PrivatePendingRefinementBuffers {
  readonly logits: Float32Array;
  readonly probs: Float32Array;
}

/**
 * Private detached clones of Denoiser pass `logits`/`probs` held ONLY on `awaiting_confidence_commit`
 * active blocks so mutating exposed `record.denoiserPass.logits` before committing confidence cannot
 * corrupt the subsequent `runConfidenceUnmaskStep` or `buildSamplerStepPresentation`.
 */
const privatePendingRefinementCache = new WeakMap<
  TwoTowerActiveDiffusionBlock,
  PrivatePendingRefinementBuffers
>();

// ============================================================================
// BOUNDED CHECKPOINT LRU POOL (`<= 3.00 MiB`) & DETERMINISTIC LAZY REPLAY
// ============================================================================

type RecordReplayRecipe =
  | {
      readonly kind: 'context_prefill';
      readonly promptTokenIds: readonly number[];
      readonly promptTokenLabels: readonly string[];
      readonly kvCapacity: number;
    }
  | {
      readonly kind: 'ar_step';
      readonly selectedTokenId: number;
      readonly selectedTokenLabel: string;
    }
  | {
      readonly kind: 'mock_ar_step';
      readonly selectedTokenId: number;
      readonly selectedTokenLabel: string;
    }
  | {
      readonly kind: 'diffusion_block_init';
      readonly blockId: number;
    }
  | {
      readonly kind: 'diffusion_refinement';
      readonly blockId: number;
      readonly refinementIndex: number;
      readonly xtInput: readonly number[];
      readonly xtInputLabels: readonly string[];
      readonly tOverride: number | undefined;
    }
  | {
      readonly kind: 'diffusion_confidence_commit';
      readonly blockId: number;
      readonly refinementIndex: number;
    }
  | {
      readonly kind: 'diffusion_block_commit';
      readonly blockId: number;
      readonly committedBlockTokens: readonly number[];
      readonly committedBlockLabels: readonly string[];
    };

interface RecordCheckpointSlot {
  readonly pool: SessionCheckpointPool;
  readonly record: TwoTowerSessionRecord;
  readonly recordId: string;
  readonly recordIndex: number;
  readonly branchId: string;
  readonly kind: TwoTowerSessionTransitionKind;
  readonly parentRecord: TwoTowerSessionRecord | null;
  readonly snapshotOwnerRecord: TwoTowerSessionRecord;
  readonly blockInitRecord: TwoTowerSessionRecord | null;
  readonly refinementOwnerRecord: TwoTowerSessionRecord | null;
  readonly expectedSnapshotDigest: string;
  readonly contextOrdinal: number;
  readonly isStrideAnchor: boolean;
  readonly replayRecipe: RecordReplayRecipe;

  contextSnapshot: TwoTowerContextSnapshot | null;
  contextExecution: TwoTowerContextExecutionResult | null;
  conditioningBase: TwoTowerBlockConditioningBase | null;
  conditioning: TwoTowerContextConditioningState | null;
  denoiserPass: TwoTowerDenoiserPassResult | null;
  contextTracesReleasedOrEvicted: boolean;

  snapshotLastUsedSeq: number;
  executionLastUsedSeq: number;
  condBaseLastUsedSeq: number;
  denoiserLastUsedSeq: number;
}

const recordSlots = new WeakMap<TwoTowerSessionRecord, RecordCheckpointSlot>();
const sessionPools = new WeakMap<TwoTowerSession, SessionCheckpointPool>();

function measureSnapshotUniqueBytes(
  seen: Set<ArrayBufferLike>,
  snap: TwoTowerContextSnapshot,
): number {
  let bytes = addUniqueBufferBytes(seen, snap.ctxState.prefixTokenIds);
  for (const m of snap.ctxState.mambaStates.values()) {
    bytes += addUniqueBufferBytes(seen, m.convState) + addUniqueBufferBytes(seen, m.ssmState);
  }
  for (const g of snap.ctxState.gqaCaches.values()) {
    bytes += addUniqueBufferBytes(seen, g.K) + addUniqueBufferBytes(seen, g.V);
  }
  for (const m of snap.mambaS2.values()) {
    bytes += addUniqueBufferBytes(seen, m.convState) + addUniqueBufferBytes(seen, m.ssmState);
  }
  bytes += addUniqueBufferBytes(seen, snap.arLogits) + addUniqueBufferBytes(seen, snap.arProbs);
  return bytes;
}

function measureConditioningUniqueBytes(
  seen: Set<ArrayBufferLike>,
  cond: TwoTowerContextConditioningState,
): number {
  let bytes = 0;
  for (const m of cond.mambaSeedStates.values()) {
    bytes += addUniqueBufferBytes(seen, m.convState) + addUniqueBufferBytes(seen, m.ssmState);
  }
  for (const g of cond.gqaPrefixCaches.values()) {
    bytes += addUniqueBufferBytes(seen, g.K) + addUniqueBufferBytes(seen, g.V);
  }
  return bytes;
}

class SessionCheckpointPool {
  readonly model: TwoTowerModelParameters;
  readonly kvCapacity: number;
  readonly promptTokenIds: readonly number[];
  readonly promptTokenLabels: readonly string[];
  readonly traceRetention: TwoTowerSessionTraceRetention;
  readonly maxPoolBytes: number;
  readonly checkpointStride: number;

  private seq = 0;
  private readonly trackedSlots = new Set<RecordCheckpointSlot>();
  private activeCursorSlot: RecordCheckpointSlot | null = null;
  private rootAnchorSlot: RecordCheckpointSlot | null = null;

  hitCount = 0;
  missCount = 0;
  evictionCount = 0;
  replayCount = 0;

  constructor(params: {
    readonly model: TwoTowerModelParameters;
    readonly kvCapacity: number;
    readonly promptTokenIds: readonly number[];
    readonly promptTokenLabels: readonly string[];
    readonly traceRetention: TwoTowerSessionTraceRetention;
    readonly maxPoolBytes: number;
    readonly checkpointStride: number;
  }) {
    this.model = params.model;
    this.kvCapacity = params.kvCapacity;
    this.promptTokenIds = params.promptTokenIds;
    this.promptTokenLabels = params.promptTokenLabels;
    this.traceRetention = params.traceRetention;
    this.maxPoolBytes = params.maxPoolBytes;
    this.checkpointStride = params.checkpointStride;
  }

  nextSeq(): number {
    this.seq += 1;
    return this.seq;
  }

  registerSlot(slot: RecordCheckpointSlot): void {
    this.trackedSlots.add(slot);
    if (this.rootAnchorSlot === null && slot.kind === 'context_prefill') {
      this.rootAnchorSlot = slot;
    }
  }

  setActiveState(
    activeRecord: TwoTowerSessionRecord,
    liveBranches: readonly TwoTowerSessionBranch[],
  ): void {
    const activeSlot = recordSlots.get(activeRecord) ?? null;
    this.activeCursorSlot = activeSlot;

    const liveSlotSet = new Set<RecordCheckpointSlot>();
    let earliestActiveSnapOwner: RecordCheckpointSlot | null = null;
    for (let i = 0; i < liveBranches.length; i++) {
      const recs = liveBranches[i].records;
      for (let j = 0; j < recs.length; j++) {
        const sl = recordSlots.get(recs[j]);
        if (sl) {
          liveSlotSet.add(sl);
          const snapOwner = recordSlots.get(sl.snapshotOwnerRecord);
          if (snapOwner) liveSlotSet.add(snapOwner);
          if (sl.blockInitRecord) {
            const bInit = recordSlots.get(sl.blockInitRecord);
            if (bInit) liveSlotSet.add(bInit);
          }
          if (sl.refinementOwnerRecord) {
            const rOwner = recordSlots.get(sl.refinementOwnerRecord);
            if (rOwner) liveSlotSet.add(rOwner);
          }
        }
      }
      if (recs.length > 0) {
        const firstOwner = recordSlots.get(
          recordSlots.get(recs[0])?.snapshotOwnerRecord ?? recs[0],
        );
        if (
          firstOwner &&
          (earliestActiveSnapOwner === null ||
            firstOwner.recordIndex < earliestActiveSnapOwner.recordIndex)
        ) {
          earliestActiveSnapOwner = firstOwner;
        }
      }
    }
    if (earliestActiveSnapOwner !== null) {
      this.rootAnchorSlot = earliestActiveSnapOwner;
    }

    // Evict heavy payloads from slots no longer referenced by any live branch (trimmed/deleted)
    for (const sl of Array.from(this.trackedSlots)) {
      if (!liveSlotSet.has(sl)) {
        this.clearSlotHeavyPayloads(sl);
        this.trackedSlots.delete(sl);
      }
    }

    if (activeSlot) {
      const now = this.nextSeq();
      const snapOwner = recordSlots.get(activeSlot.snapshotOwnerRecord);
      if (snapOwner) snapOwner.snapshotLastUsedSeq = now;
      if (activeSlot.contextExecution !== null) activeSlot.executionLastUsedSeq = now;
      if (activeSlot.blockInitRecord) {
        const bInit = recordSlots.get(activeSlot.blockInitRecord);
        if (bInit) bInit.condBaseLastUsedSeq = now;
      }
      const denOwner = activeSlot.refinementOwnerRecord
        ? recordSlots.get(activeSlot.refinementOwnerRecord)
        : activeSlot;
      if (denOwner && denOwner.denoiserPass !== null) denOwner.denoiserLastUsedSeq = now;
    }

    this.enforceBudget();
  }

  private clearSlotHeavyPayloads(sl: RecordCheckpointSlot): void {
    if (sl.contextExecution !== null) {
      sl.contextExecution.releaseEagerTraces();
      sl.contextExecution = null;
      sl.contextTracesReleasedOrEvicted = true;
      this.evictionCount += 1;
    }
    if (sl.denoiserPass !== null) {
      sl.denoiserPass.releaseEagerTraces();
      sl.denoiserPass = null;
      sl.conditioning = null;
      this.evictionCount += 1;
    }
    if (sl.conditioningBase !== null) {
      sl.conditioningBase = null;
      this.evictionCount += 1;
    }
    if (sl.contextSnapshot !== null) {
      sl.contextSnapshot = null;
      this.evictionCount += 1;
    }
  }

  measureUsedBytes(): number {
    const seen = new Set<ArrayBufferLike>();
    const seenPrivateCondMapKeys = new Set<object>();
    let total = 0;

    for (const sl of this.trackedSlots) {
      if (sl.contextSnapshot !== null) {
        total += measureSnapshotUniqueBytes(seen, sl.contextSnapshot);
      }
      if (sl.conditioningBase !== null) {
        total += measureConditioningUniqueBytes(seen, sl.conditioningBase.baseConditioning);
      }
      if (sl.conditioning !== null) {
        total += measureConditioningUniqueBytes(seen, sl.conditioning);
      }
      if (sl.contextExecution !== null) {
        total += sl.contextExecution.retainedTypedArrayBytes();
      }
      if (sl.denoiserPass !== null) {
        let passBytes = sl.denoiserPass.retainedTypedArrayBytes();
        if (sl.conditioning !== null) {
          if (seenPrivateCondMapKeys.has(sl.conditioning.gqaPrefixCaches)) {
            passBytes = Math.max(0, passBytes - measureConditioningTypedArrayBytes(sl.conditioning));
          } else {
            seenPrivateCondMapKeys.add(sl.conditioning.gqaPrefixCaches);
          }
        }
        total += passBytes;
      }
    }

    return total;
  }

  private collectPinnedSlots(extraPinned?: ReadonlySet<RecordCheckpointSlot>): {
    readonly pinnedSnapshot: Set<RecordCheckpointSlot>;
    readonly pinnedExecution: Set<RecordCheckpointSlot>;
    readonly pinnedCondBase: Set<RecordCheckpointSlot>;
    readonly pinnedDenoiser: Set<RecordCheckpointSlot>;
  } {
    const pinnedSnapshot = new Set<RecordCheckpointSlot>();
    const pinnedExecution = new Set<RecordCheckpointSlot>();
    const pinnedCondBase = new Set<RecordCheckpointSlot>();
    const pinnedDenoiser = new Set<RecordCheckpointSlot>();

    const pinRecordSlot = (sl: RecordCheckpointSlot | null | undefined) => {
      if (!sl) return;
      const snapOwner = recordSlots.get(sl.snapshotOwnerRecord);
      if (snapOwner) pinnedSnapshot.add(snapOwner);
      if (sl.contextExecution !== null) pinnedExecution.add(sl);
      if (sl.blockInitRecord) {
        const bInit = recordSlots.get(sl.blockInitRecord);
        if (bInit) pinnedCondBase.add(bInit);
      }
      const denOwner = sl.refinementOwnerRecord
        ? recordSlots.get(sl.refinementOwnerRecord)
        : sl;
      if (denOwner && denOwner.denoiserPass !== null) pinnedDenoiser.add(denOwner);
    };

    pinRecordSlot(this.activeCursorSlot);
    if (extraPinned) {
      for (const sl of extraPinned) {
        pinRecordSlot(sl);
      }
    }
    return { pinnedSnapshot, pinnedExecution, pinnedCondBase, pinnedDenoiser };
  }

  enforceBudget(extraPinned?: ReadonlySet<RecordCheckpointSlot>): void {
    if (this.measureUsedBytes() <= this.maxPoolBytes) return;

    const { pinnedSnapshot, pinnedExecution, pinnedCondBase, pinnedDenoiser } =
      this.collectPinnedSlots(extraPinned);

    // Tier 1: Evict oldest non-pinned Context execution trace handles first (~97-201 KiB each)
    while (this.measureUsedBytes() > this.maxPoolBytes) {
      let victim: RecordCheckpointSlot | null = null;
      for (const sl of this.trackedSlots) {
        if (sl.contextExecution === null || pinnedExecution.has(sl)) continue;
        if (victim === null || sl.executionLastUsedSeq < victim.executionLastUsedSeq) {
          victim = sl;
        }
      }
      if (victim === null) break;
      victim.contextExecution!.releaseEagerTraces();
      victim.contextExecution = null;
      victim.contextTracesReleasedOrEvicted = true;
      this.evictionCount += 1;
    }

    // Tier 2: Evict oldest non-pinned Denoiser passes & conditioning views (~20-115 KiB each)
    while (this.measureUsedBytes() > this.maxPoolBytes) {
      let victim: RecordCheckpointSlot | null = null;
      for (const sl of this.trackedSlots) {
        if (sl.denoiserPass === null || pinnedDenoiser.has(sl)) continue;
        if (victim === null || sl.denoiserLastUsedSeq < victim.denoiserLastUsedSeq) {
          victim = sl;
        }
      }
      if (victim === null) break;
      victim.denoiserPass!.releaseEagerTraces();
      victim.denoiserPass = null;
      victim.conditioning = null;
      this.evictionCount += 1;
    }

    // Tier 3: Evict oldest non-pinned block conditioning bases (~78-95 KiB each)
    while (this.measureUsedBytes() > this.maxPoolBytes) {
      let victim: RecordCheckpointSlot | null = null;
      for (const sl of this.trackedSlots) {
        if (sl.conditioningBase === null || pinnedCondBase.has(sl)) continue;
        if (victim === null || sl.condBaseLastUsedSeq < victim.condBaseLastUsedSeq) {
          victim = sl;
        }
      }
      if (victim === null) break;
      victim.conditioningBase = null;
      this.evictionCount += 1;
    }

    // Tier 4: Evict oldest non-pinned, NON-stride Context snapshots (~151-166 KiB each)
    while (this.measureUsedBytes() > this.maxPoolBytes) {
      let victim: RecordCheckpointSlot | null = null;
      for (const sl of this.trackedSlots) {
        if (
          sl.contextSnapshot === null ||
          sl.isStrideAnchor ||
          sl === this.rootAnchorSlot ||
          pinnedSnapshot.has(sl)
        ) {
          continue;
        }
        if (victim === null || sl.snapshotLastUsedSeq < victim.snapshotLastUsedSeq) {
          victim = sl;
        }
      }
      if (victim === null) break;
      victim.contextSnapshot = null;
      this.evictionCount += 1;
    }

    // Tier 5: Evict oldest non-pinned stride-N anchor snapshots (keeping rootAnchorSlot for last)
    while (this.measureUsedBytes() > this.maxPoolBytes) {
      let victim: RecordCheckpointSlot | null = null;
      for (const sl of this.trackedSlots) {
        if (
          sl.contextSnapshot === null ||
          sl === this.rootAnchorSlot ||
          pinnedSnapshot.has(sl)
        ) {
          continue;
        }
        if (victim === null || sl.snapshotLastUsedSeq < victim.snapshotLastUsedSeq) {
          victim = sl;
        }
      }
      if (victim === null) break;
      victim.contextSnapshot = null;
      this.evictionCount += 1;
    }

    // Tier 6 (extreme pressure): Evict rootAnchorSlot if still over budget & not pinned
    if (
      this.measureUsedBytes() > this.maxPoolBytes &&
      this.rootAnchorSlot !== null &&
      this.rootAnchorSlot.contextSnapshot !== null &&
      !pinnedSnapshot.has(this.rootAnchorSlot)
    ) {
      this.rootAnchorSlot.contextSnapshot = null;
      this.evictionCount += 1;
    }
  }

  private isSnapshotIntactForReplay(sl: RecordCheckpointSlot): boolean {
    if (sl.contextSnapshot === null) return false;
    try {
      validateContextSnapshot(sl.contextSnapshot, this.model.contextModel);
      return sl.contextSnapshot.snapshotDigest === sl.expectedSnapshotDigest;
    } catch {
      return false;
    }
  }

  resolveContextSnapshot(slot: RecordCheckpointSlot): TwoTowerContextSnapshot {
    const owner = recordSlots.get(slot.snapshotOwnerRecord) ?? slot;
    if (owner.contextSnapshot !== null) {
      this.hitCount += 1;
      owner.snapshotLastUsedSeq = this.nextSeq();
      return owner.contextSnapshot;
    }

    this.missCount += 1;
    this.replayCount += 1;

    // Walk backward through Context-producing owners to find the nearest valid resident anchor
    const replayChain: RecordCheckpointSlot[] = [];
    let anchorSnap: TwoTowerContextSnapshot | null = null;
    let cur: RecordCheckpointSlot | null = owner;
    while (cur !== null) {
      if (cur !== owner && this.isSnapshotIntactForReplay(cur)) {
        anchorSnap = cur.contextSnapshot!;
        cur.snapshotLastUsedSeq = this.nextSeq();
        break;
      }
      replayChain.push(cur);
      const prevRec = cur.parentRecord;
      if (prevRec === null) break;
      const prevSlot = recordSlots.get(prevRec);
      if (!prevSlot) break;
      const prevOwner = recordSlots.get(prevSlot.snapshotOwnerRecord) ?? prevSlot;
      if (prevOwner === cur) break;
      cur = prevOwner;
    }

    replayChain.reverse();

    let runningSnap: TwoTowerContextSnapshot | null = anchorSnap;
    for (let i = 0; i < replayChain.length; i++) {
      const stepSlot = replayChain[i];
      const recipe = stepSlot.replayRecipe;
      if (recipe.kind === 'context_prefill') {
        const prefillExec = runTwoTowerContextPrefillWithTrace(
          this.model,
          recipe.promptTokenIds,
          {
            kvCapacity: recipe.kvCapacity,
            promptTokenLabels: recipe.promptTokenLabels,
            branchId: stepSlot.branchId,
            retainedTraceBays: [],
            maxRetainedTraces: this.traceRetention.maxRetainedTraces,
          },
        );
        runningSnap = prefillExec.snapshot;
      } else if (recipe.kind === 'ar_step' || recipe.kind === 'mock_ar_step') {
        if (runningSnap === null) {
          throw new Error(`Missing anchor Context snapshot while replaying ${stepSlot.recordId}`);
        }
        const exec = commitTwoTowerBlockToContextWithTrace(
          this.model,
          runningSnap,
          [recipe.selectedTokenId],
          {
            blockTokenLabels: [recipe.selectedTokenLabel],
            branchId: stepSlot.branchId,
            retainedTraceBays: [],
            maxRetainedTraces: this.traceRetention.maxRetainedTraces,
          },
        );
        runningSnap = exec.snapshot;
      } else if (recipe.kind === 'diffusion_block_commit') {
        if (runningSnap === null) {
          throw new Error(`Missing anchor Context snapshot while replaying ${stepSlot.recordId}`);
        }
        const exec = commitTwoTowerBlockToContextWithTrace(
          this.model,
          runningSnap,
          recipe.committedBlockTokens,
          {
            blockTokenLabels: recipe.committedBlockLabels,
            branchId: stepSlot.branchId,
            retainedTraceBays: [],
            maxRetainedTraces: this.traceRetention.maxRetainedTraces,
          },
        );
        runningSnap = exec.snapshot;
      }
    }

    if (runningSnap === null) {
      throw new Error(`Deterministic replay failed to materialize snapshot for ${owner.recordId}`);
    }

    owner.contextSnapshot = runningSnap;
    owner.snapshotLastUsedSeq = this.nextSeq();
    this.trackedSlots.add(owner);
    this.enforceBudget(new Set([owner]));
    return runningSnap;
  }

  resolveContextExecution(slot: RecordCheckpointSlot): TwoTowerContextExecutionResult {
    if (slot.contextExecution !== null) {
      this.hitCount += 1;
      slot.executionLastUsedSeq = this.nextSeq();
      return slot.contextExecution;
    }

    this.missCount += 1;
    this.replayCount += 1;

    const recipe = slot.replayRecipe;
    let exec: TwoTowerContextExecutionResult;
    if (recipe.kind === 'context_prefill') {
      exec = runTwoTowerContextPrefillWithTrace(this.model, recipe.promptTokenIds, {
        kvCapacity: recipe.kvCapacity,
        promptTokenLabels: recipe.promptTokenLabels,
        branchId: slot.branchId,
        retainedTraceBays: [],
        maxRetainedTraces: this.traceRetention.maxRetainedTraces,
      });
    } else if (recipe.kind === 'ar_step' || recipe.kind === 'mock_ar_step') {
      const parentSlot = slot.parentRecord ? recordSlots.get(slot.parentRecord) : null;
      if (!parentSlot) {
        throw new Error(`Missing parent record for Context execution replay on ${slot.recordId}`);
      }
      const parentSnap = this.resolveContextSnapshot(parentSlot);
      exec = commitTwoTowerBlockToContextWithTrace(
        this.model,
        parentSnap,
        [recipe.selectedTokenId],
        {
          blockTokenLabels: [recipe.selectedTokenLabel],
          branchId: slot.branchId,
          retainedTraceBays: [],
          maxRetainedTraces: this.traceRetention.maxRetainedTraces,
        },
      );
    } else if (recipe.kind === 'diffusion_block_commit') {
      const parentSlot = slot.parentRecord ? recordSlots.get(slot.parentRecord) : null;
      if (!parentSlot) {
        throw new Error(`Missing parent record for block commit replay on ${slot.recordId}`);
      }
      const parentSnap = this.resolveContextSnapshot(parentSlot);
      exec = commitTwoTowerBlockToContextWithTrace(
        this.model,
        parentSnap,
        recipe.committedBlockTokens,
        {
          blockTokenLabels: recipe.committedBlockLabels,
          branchId: slot.branchId,
          retainedTraceBays: [],
          maxRetainedTraces: this.traceRetention.maxRetainedTraces,
        },
      );
    } else {
      throw new TypeError(`Record kind "${slot.kind}" does not own a Context execution`);
    }

    slot.contextExecution = exec;
    slot.executionLastUsedSeq = this.nextSeq();
    if (slot.contextSnapshot === null) {
      slot.contextSnapshot = exec.snapshot;
      slot.snapshotLastUsedSeq = this.nextSeq();
    }
    this.trackedSlots.add(slot);
    this.enforceBudget(new Set([slot]));
    return exec;
  }

  resolveConditioningBase(slot: RecordCheckpointSlot): TwoTowerBlockConditioningBase {
    const owner = slot.blockInitRecord ? recordSlots.get(slot.blockInitRecord) ?? slot : slot;
    if (owner.conditioningBase !== null) {
      this.hitCount += 1;
      owner.condBaseLastUsedSeq = this.nextSeq();
      return owner.conditioningBase;
    }

    this.missCount += 1;
    this.replayCount += 1;
    if (owner.replayRecipe.kind !== 'diffusion_block_init') {
      throw new TypeError(`Cannot rebuild conditioningBase for kind "${owner.kind}"`);
    }
    const snap = this.resolveContextSnapshot(owner);
    const base = buildBlockConditioningBase(this.model, snap, owner.replayRecipe.blockId);
    owner.conditioningBase = base;
    owner.condBaseLastUsedSeq = this.nextSeq();
    this.trackedSlots.add(owner);
    this.enforceBudget(new Set([owner]));
    return base;
  }

  resolveDenoiserEntry(slot: RecordCheckpointSlot): {
    readonly conditioning: TwoTowerContextConditioningState;
    readonly denoiserPass: TwoTowerDenoiserPassResult;
  } {
    const owner = slot.refinementOwnerRecord
      ? recordSlots.get(slot.refinementOwnerRecord) ?? slot
      : slot;
    if (owner.conditioning !== null && owner.denoiserPass !== null) {
      this.hitCount += 1;
      owner.denoiserLastUsedSeq = this.nextSeq();
      return { conditioning: owner.conditioning, denoiserPass: owner.denoiserPass };
    }

    this.missCount += 1;
    this.replayCount += 1;

    const recipe = owner.replayRecipe;
    let conditioning: TwoTowerContextConditioningState;
    let denoiserPass: TwoTowerDenoiserPassResult;

    if (recipe.kind === 'diffusion_refinement') {
      const base = this.resolveConditioningBase(owner);
      conditioning = deriveRefinementConditioningView(base, recipe.refinementIndex);
      denoiserPass = runTwoTowerDenoiserPass(this.model, conditioning, recipe.xtInput, {
        tOverride: recipe.tOverride,
        tokenLabels: recipe.xtInputLabels,
        retainedTraceBays: [],
        maxRetainedTraces: this.traceRetention.maxRetainedTraces,
      });
    } else if (recipe.kind === 'mock_ar_step') {
      const parentSlot = owner.parentRecord ? recordSlots.get(owner.parentRecord) : null;
      if (!parentSlot) {
        throw new Error(`Missing parent record for Mock-AR Denoiser replay on ${owner.recordId}`);
      }
      const parentSnap = this.resolveContextSnapshot(parentSlot);
      conditioning = buildContextConditioningState(this.model, parentSnap, {
        mode: 'mock_ar',
        blockId: 0,
        refinementIndex: 0,
      });
      denoiserPass = runTwoTowerDenoiserPass(this.model, conditioning, [parentSnap.lastTokenId], {
        tokenLabels: [parentSnap.lastTokenLabel],
        retainedTraceBays: [],
        maxRetainedTraces: this.traceRetention.maxRetainedTraces,
      });
    } else {
      throw new TypeError(`Record kind "${owner.kind}" does not own a Denoiser pass`);
    }

    owner.conditioning = conditioning;
    owner.denoiserPass = denoiserPass;
    owner.denoiserLastUsedSeq = this.nextSeq();
    this.trackedSlots.add(owner);
    this.enforceBudget(new Set([owner]));
    return { conditioning, denoiserPass };
  }

  getRevisionCount(): number {
    return this.evictionCount + this.replayCount;
  }

  getStats(): TwoTowerCheckpointPoolStats {
    let residentSnapshotCount = 0;
    let residentExecutionCount = 0;
    let residentConditioningBaseCount = 0;
    let residentDenoiserPassCount = 0;
    for (const sl of this.trackedSlots) {
      if (sl.contextSnapshot !== null) residentSnapshotCount += 1;
      if (sl.contextExecution !== null) residentExecutionCount += 1;
      if (sl.conditioningBase !== null) residentConditioningBaseCount += 1;
      if (sl.denoiserPass !== null) residentDenoiserPassCount += 1;
    }
    return Object.freeze({
      maxPoolBytes: this.maxPoolBytes,
      usedBytes: this.measureUsedBytes(),
      checkpointStride: this.checkpointStride,
      residentSnapshotCount,
      residentExecutionCount,
      residentConditioningBaseCount,
      residentDenoiserPassCount,
      hitCount: this.hitCount,
      missCount: this.missCount,
      evictionCount: this.evictionCount,
      replayCount: this.replayCount,
    });
  }
}

function getOrCreatePoolForSession(session: TwoTowerSession): SessionCheckpointPool {
  const existing = sessionPools.get(session);
  if (existing) return existing;
  const fallback = new SessionCheckpointPool({
    model: session.model,
    kvCapacity: session.kvCapacity,
    promptTokenIds: session.promptTokenIds,
    promptTokenLabels: session.promptTokenLabels,
    traceRetention: session.traceRetention,
    maxPoolBytes: DEFAULT_TWOTOWER_CHECKPOINT_POOL_MAX_BYTES,
    checkpointStride: DEFAULT_TWOTOWER_CHECKPOINT_STRIDE,
  });
  sessionPools.set(session, fallback);
  return fallback;
}

function attachLazyRecordProperties<T extends TwoTowerSessionRecord>(
  recordObj: Record<string, unknown>,
  slot: RecordCheckpointSlot,
  flags: {
    readonly hasContextExecution: boolean;
    readonly hasConditioningBase: boolean;
    readonly hasDenoiserPass: boolean;
  },
): T {
  const descriptors: PropertyDescriptorMap = {
    contextSnapshot: {
      enumerable: true,
      configurable: false,
      get: () => slot.pool.resolveContextSnapshot(slot),
    },
    contextExecution: flags.hasContextExecution
      ? {
          enumerable: true,
          configurable: false,
          get: () => slot.pool.resolveContextExecution(slot),
        }
      : {
          enumerable: true,
          configurable: false,
          value: null,
          writable: false,
        },
    conditioning: flags.hasDenoiserPass
      ? {
          enumerable: true,
          configurable: false,
          get: () => slot.pool.resolveDenoiserEntry(slot).conditioning,
        }
      : {
          enumerable: true,
          configurable: false,
          value: null,
          writable: false,
        },
    denoiserPass: flags.hasDenoiserPass
      ? {
          enumerable: true,
          configurable: false,
          get: () => slot.pool.resolveDenoiserEntry(slot).denoiserPass,
        }
      : {
          enumerable: true,
          configurable: false,
          value: null,
          writable: false,
        },
  };
  if (flags.hasConditioningBase) {
    descriptors.conditioningBase = {
      enumerable: true,
      configurable: false,
      get: () => slot.pool.resolveConditioningBase(slot),
    };
  }
  Object.defineProperties(recordObj, descriptors);
  const frozen = Object.freeze(recordObj) as unknown as T;
  recordSlots.set(frozen, slot);
  slot.pool.registerSlot(slot);
  return frozen;
}

function buildLazyActiveBlock(
  baseFields: Omit<
    TwoTowerActiveDiffusionBlock,
    'conditioningBase' | 'pendingConditioning' | 'pendingDenoiserPass'
  >,
  getOwnerSlot: () => RecordCheckpointSlot,
  hasPendingDenoiser: boolean,
): TwoTowerActiveDiffusionBlock {
  const obj: Record<string, unknown> = { ...baseFields };
  Object.defineProperties(obj, {
    conditioningBase: {
      enumerable: true,
      configurable: false,
      get: () => {
        const sl = getOwnerSlot();
        return sl.pool.resolveConditioningBase(sl);
      },
    },
    pendingConditioning: hasPendingDenoiser
      ? {
          enumerable: true,
          configurable: false,
          get: () => {
            const sl = getOwnerSlot();
            return sl.pool.resolveDenoiserEntry(sl).conditioning;
          },
        }
      : {
          enumerable: true,
          configurable: false,
          value: null,
          writable: false,
        },
    pendingDenoiserPass: hasPendingDenoiser
      ? {
          enumerable: true,
          configurable: false,
          get: () => {
            const sl = getOwnerSlot();
            return sl.pool.resolveDenoiserEntry(sl).denoiserPass;
          },
        }
      : {
          enumerable: true,
          configurable: false,
          value: null,
          writable: false,
        },
  });
  return Object.freeze(obj) as unknown as TwoTowerActiveDiffusionBlock;
}

function getContextOrdinalForRecord(record: TwoTowerSessionRecord): number {
  const sl = recordSlots.get(record);
  return sl ? sl.contextOrdinal : 0;
}

function getSnapshotOwnerForRecord(record: TwoTowerSessionRecord): TwoTowerSessionRecord {
  const sl = recordSlots.get(record);
  return sl ? sl.snapshotOwnerRecord : record;
}

function getBlockInitRecordForRecord(record: TwoTowerSessionRecord): TwoTowerSessionRecord | null {
  const sl = recordSlots.get(record);
  return sl ? sl.blockInitRecord : null;
}

/** Return true if `record`'s Context snapshot is currently resident in memory (does NOT trigger replay). */
export function isRecordContextSnapshotResident(record: TwoTowerSessionRecord): boolean {
  const sl = recordSlots.get(record);
  if (!sl) return true;
  const owner = recordSlots.get(sl.snapshotOwnerRecord);
  return owner ? owner.contextSnapshot !== null : true;
}

/** Return true if any retained Context execution trace has been released or evicted (does NOT trigger replay). */
export function hasReleasedOrEvictedContextTraces(session: TwoTowerSession): boolean {
  for (let i = 0; i < session.branches.length; i++) {
    const recs = session.branches[i].records;
    for (let j = 0; j < recs.length; j++) {
      const rec = recs[j];
      const sl = recordSlots.get(rec);
      if (sl) {
        if (sl.contextTracesReleasedOrEvicted) return true;
        if (sl.contextExecution !== null) {
          for (let s = 0; s < sl.contextExecution.segments.length; s++) {
            if (sl.contextExecution.segments[s].retainedTraceBayIds().length === 0) {
              return true;
            }
          }
        }
      } else {
        const exec = rec.contextExecution;
        if (!exec) continue;
        for (let s = 0; s < exec.segments.length; s++) {
          if (exec.segments[s].retainedTraceBayIds().length === 0) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

/** Return true if a Context-executing record exists at or before the active branch cursor (no replay). */
export function hasContextExecutionAtOrBeforeCursor(session: TwoTowerSession): boolean {
  const branch = getActiveBranch(session);
  for (let idx = branch.cursorIndex; idx >= 0; idx--) {
    const k = branch.records[idx].kind;
    if (
      k === 'context_prefill' ||
      k === 'ar_step' ||
      k === 'mock_ar_step' ||
      k === 'diffusion_block_commit'
    ) {
      return true;
    }
  }
  return false;
}

/** Inspect bounded checkpoint LRU pool utilization, hits, misses, evictions, and replays. */
export function getTwoTowerCheckpointPoolStats(
  session: TwoTowerSession,
): TwoTowerCheckpointPoolStats {
  return getOrCreatePoolForSession(session).getStats();
}

function computeExplicitVariateDigest(variates: Float32Array): string {
  let h1 = 0x811c9dc5 >>> 0;
  let h2 = 0x9e3779b9 >>> 0;
  const f32Buf = new ArrayBuffer(4);
  const f32View = new Float32Array(f32Buf);
  const u32View = new Uint32Array(f32Buf);

  const feedByte = (b: number) => {
    const byte = b & 0xff;
    h1 ^= byte;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= (byte + 0x5a) & 0xff;
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  };
  const feedU32 = (v: number) => {
    const u = v >>> 0;
    feedByte(u);
    feedByte(u >>> 8);
    feedByte(u >>> 16);
    feedByte(u >>> 24);
  };

  // Tag domain "caller_explicit" + length + Float32 bits
  const tag = 'twotower-explicit-variates-v1';
  feedU32(tag.length);
  for (let i = 0; i < tag.length; i++) {
    const c = tag.charCodeAt(i);
    feedByte(c);
    feedByte(c >>> 8);
  }
  feedU32(variates.length);
  for (let i = 0; i < variates.length; i++) {
    f32View[0] = Object.is(variates[i], -0) ? 0 : variates[i];
    feedU32(u32View[0]);
  }
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}

function validateMode(mode: TwoTowerExecutionMode): TwoTowerExecutionMode {
  if (mode !== 'ar' && mode !== 'mock_ar' && mode !== 'mask_diffusion') {
    throw new RangeError(`Unsupported TwoTower execution mode: "${String(mode)}"`);
  }
  return mode;
}

function validateBlockSize(blockSize: number): number {
  if (!Number.isInteger(blockSize) || blockSize < 1 || blockSize > TWOTOWER_MAX_QUERY_LEN) {
    throw new RangeError(
      `blockSize must be an integer in [1..${TWOTOWER_MAX_QUERY_LEN}], received ${blockSize}`,
    );
  }
  return blockSize;
}

function validateStepsPerBlock(stepsPerBlock: number): number {
  if (!Number.isInteger(stepsPerBlock) || stepsPerBlock < 1) {
    throw new RangeError(`stepsPerBlock must be an integer >= 1, received ${stepsPerBlock}`);
  }
  return stepsPerBlock;
}

function validateConfidenceThreshold(confidenceThreshold: number): number {
  if (!Number.isFinite(confidenceThreshold)) {
    throw new RangeError(
      `confidenceThreshold must be finite, received ${confidenceThreshold}`,
    );
  }
  return confidenceThreshold;
}

function validateTemperature(temperature: number): number {
  if (!Number.isFinite(temperature) || temperature < 0 || (temperature > 0 && !Number.isFinite(1 / temperature))) {
    throw new RangeError(`temperature must be finite >= 0, received ${temperature}`);
  }
  return temperature;
}

function validateSamplingSeed(samplingSeed: number): number {
  if (!Number.isInteger(samplingSeed)) {
    throw new RangeError(`samplingSeed must be a finite integer, received ${samplingSeed}`);
  }
  return samplingSeed;
}

function normalizeEosTokenIds(
  eosTokenIds: number | readonly number[],
  vocabSize: number,
): readonly number[] {
  const rawList = typeof eosTokenIds === 'number' ? [eosTokenIds] : eosTokenIds;
  const deduped: number[] = [];
  const seen = new Set<number>();
  for (let i = 0; i < rawList.length; i++) {
    const id = rawList[i];
    if (!Number.isInteger(id) || id < 0 || id >= vocabSize) {
      throw new RangeError(
        `eosTokenIds[${i}] must be an integer in [0, ${vocabSize - 1}], received ${id}`,
      );
    }
    if (!seen.has(id)) {
      seen.add(id);
      deduped.push(id);
    }
  }
  return Object.freeze(deduped);
}

function validateAndMergeConfig(
  base: TwoTowerSessionConfig,
  patch: TwoTowerSessionConfigPatch | undefined,
  vocabSize: number,
): TwoTowerSessionConfig {
  const mode = validateMode(patch?.mode ?? base.mode);
  const blockSize = validateBlockSize(patch?.blockSize ?? base.blockSize);
  const stepsPerBlock = validateStepsPerBlock(patch?.stepsPerBlock ?? base.stepsPerBlock);
  const confidenceThreshold = validateConfidenceThreshold(
    patch?.confidenceThreshold ?? base.confidenceThreshold,
  );
  const temperature = validateTemperature(patch?.temperature ?? base.temperature);
  const eosTokenIds =
    patch?.eosTokenIds !== undefined
      ? normalizeEosTokenIds(patch.eosTokenIds, vocabSize)
      : base.eosTokenIds;
  const samplingSeed = validateSamplingSeed(patch?.samplingSeed ?? base.samplingSeed);

  return Object.freeze({
    mode,
    blockSize,
    stepsPerBlock,
    confidenceThreshold,
    temperature,
    eosTokenIds,
    samplingSeed,
  });
}

function validateTraceRetention(
  model: TwoTowerModelParameters,
  options?: {
    readonly retainedTraceBays?: readonly number[];
    readonly maxRetainedTraces?: number;
    readonly retainEagerTracesOnHistory?: boolean;
  },
  fallback?: TwoTowerSessionTraceRetention,
): TwoTowerSessionTraceRetention {
  const numLayers = model.contextModel.config.pattern.length;
  const rawBays =
    options?.retainedTraceBays ?? fallback?.retainedTraceBays ?? DEFAULT_RETAINED_TRACE_BAYS;
  const bays: number[] = [];
  const seen = new Set<number>();
  for (let i = 0; i < rawBays.length; i++) {
    const bayId = rawBays[i];
    if (!Number.isInteger(bayId) || bayId < 1 || bayId > numLayers) {
      throw new RangeError(
        `retainedTraceBays[${i}] (${bayId}) must be an integer in [1..${numLayers}]`,
      );
    }
    if (!seen.has(bayId)) {
      seen.add(bayId);
      bays.push(bayId);
    }
  }
  const maxRetainedTraces = options?.maxRetainedTraces ?? fallback?.maxRetainedTraces ?? 12;
  if (!Number.isInteger(maxRetainedTraces) || maxRetainedTraces < 0) {
    throw new RangeError(
      `maxRetainedTraces must be an integer >= 0, received ${maxRetainedTraces}`,
    );
  }
  const retainEagerTracesOnHistory =
    options?.retainEagerTracesOnHistory ?? fallback?.retainEagerTracesOnHistory ?? false;

  return Object.freeze({
    retainedTraceBays: Object.freeze(bays),
    maxRetainedTraces,
    retainEagerTracesOnHistory,
  });
}

function validateBounds(
  maxBranches: number,
  maxRecords: number,
): TwoTowerSessionBounds {
  if (!Number.isInteger(maxBranches) || maxBranches < 1) {
    throw new RangeError(`maxBranches must be an integer >= 1, received ${maxBranches}`);
  }
  if (!Number.isInteger(maxRecords) || maxRecords < 1) {
    throw new RangeError(`maxRecords must be an integer >= 1, received ${maxRecords}`);
  }
  return Object.freeze({ maxBranches, maxRecords });
}

function resolveLabelsForTokens(
  tokens: readonly number[],
  vocab: readonly string[],
): readonly string[] {
  const labels = new Array<string>(tokens.length);
  for (let i = 0; i < tokens.length; i++) {
    labels[i] = vocab[tokens[i]] ?? `id:${tokens[i]}`;
  }
  return Object.freeze(labels);
}

function collectMatchingEosTokens(
  tokens: readonly number[],
  eosTokenIds: readonly number[],
): readonly number[] {
  if (eosTokenIds.length === 0) return Object.freeze([]);
  const eosSet = new Set<number>(eosTokenIds);
  const found: number[] = [];
  const seen = new Set<number>();
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (eosSet.has(tok) && !seen.has(tok)) {
      seen.add(tok);
      found.push(tok);
    }
  }
  return Object.freeze(found);
}

function makeRecordId(params: {
  readonly sessionId: string;
  readonly branchId: string;
  readonly recordIndex: number;
  readonly kind: TwoTowerSessionTransitionKind;
  readonly blockId: number | null;
  readonly refinementIndex: number | null;
}): string {
  const blockTag = params.blockId !== null ? `:b${params.blockId}` : '';
  const refTag = params.refinementIndex !== null ? `:r${params.refinementIndex}` : '';
  return `${params.sessionId}:${params.branchId}:rec-${params.recordIndex}:${params.kind}${blockTag}${refTag}`;
}

function buildRecordIdentity(params: {
  readonly model: TwoTowerModelParameters;
  readonly sessionId: string;
  readonly branchId: string;
  readonly parentRecordId: string | null;
  readonly recordIndex: number;
  readonly kind: TwoTowerSessionTransitionKind;
  readonly sourceCacheDigest: string;
  readonly sourceSnapshotDigest: string | null;
  readonly resultSnapshot: TwoTowerContextSnapshot;
  readonly blockId: number | null;
  readonly refinementIndex: number | null;
  readonly absoluteTokenStart: number;
  readonly absoluteTokenRange: readonly [number, number];
}): TwoTowerRecordIdentity {
  const recordId = makeRecordId({
    sessionId: params.sessionId,
    branchId: params.branchId,
    recordIndex: params.recordIndex,
    kind: params.kind,
    blockId: params.blockId,
    refinementIndex: params.refinementIndex,
  });
  return Object.freeze({
    modelId: params.model.modelId,
    twoTowerFingerprint: params.model.twoTowerFingerprint,
    contextParameterFingerprint: params.model.contextModel.parameterFingerprint,
    denoiserParameterFingerprint: params.model.denoiserModel.parameterFingerprint,
    sourceCacheDigest: params.sourceCacheDigest,
    sourceSnapshotDigest: params.sourceSnapshotDigest,
    resultCacheDigest: params.resultSnapshot.ctxState.stateDigest,
    resultSnapshotDigest: params.resultSnapshot.snapshotDigest,
    sessionId: params.sessionId,
    branchId: params.branchId,
    recordId,
    parentRecordId: params.parentRecordId,
    recordIndex: params.recordIndex,
    blockId: params.blockId,
    refinementIndex: params.refinementIndex,
    absoluteTokenStart: params.absoluteTokenStart,
    absoluteTokenRange: Object.freeze([
      params.absoluteTokenRange[0],
      params.absoluteTokenRange[1],
    ] as const),
  });
}

function countUniqueRecords(branches: readonly TwoTowerSessionBranch[]): number {
  const seen = new Set<string>();
  for (let i = 0; i < branches.length; i++) {
    const recs = branches[i].records;
    for (let j = 0; j < recs.length; j++) {
      seen.add(recs[j].identity.recordId);
    }
  }
  return seen.size;
}

function findOldestInactiveBranchIndex(
  branches: readonly TwoTowerSessionBranch[],
  protectedBranchIds: ReadonlySet<string>,
): number {
  let oldestIdx = -1;
  for (let i = 0; i < branches.length; i++) {
    const b = branches[i];
    if (protectedBranchIds.has(b.branchId)) continue;
    if (oldestIdx === -1) {
      oldestIdx = i;
    } else {
      const cur = branches[oldestIdx];
      if (
        b.lastActiveSeq < cur.lastActiveSeq ||
        (b.lastActiveSeq === cur.lastActiveSeq && b.createdAtSeq < cur.createdAtSeq)
      ) {
        oldestIdx = i;
      }
    }
  }
  return oldestIdx;
}

function enforceSessionBounds(params: {
  readonly branches: TwoTowerSessionBranch[];
  readonly activeBranchId: string;
  readonly protectedBranchIds: ReadonlySet<string>;
  readonly bounds: TwoTowerSessionBounds;
}): readonly TwoTowerSessionBranch[] {
  const branches = [...params.branches];
  const { activeBranchId, protectedBranchIds, bounds } = params;

  // 1. Enforce maxBranches by evicting oldest non-protected inactive branches
  while (branches.length > bounds.maxBranches) {
    let evictIdx = findOldestInactiveBranchIndex(branches, protectedBranchIds);
    if (evictIdx === -1) {
      evictIdx = findOldestInactiveBranchIndex(branches, new Set([activeBranchId]));
    }
    if (evictIdx === -1) {
      throw new RangeError(
        `Cannot satisfy maxBranches=${bounds.maxBranches} without evicting active branch "${activeBranchId}"`,
      );
    }
    branches.splice(evictIdx, 1);
  }

  // 2. Enforce maxRecords by evicting oldest inactive branches first
  while (countUniqueRecords(branches) > bounds.maxRecords) {
    const evictIdx = findOldestInactiveBranchIndex(branches, new Set([activeBranchId]));
    if (evictIdx !== -1) {
      branches.splice(evictIdx, 1);
      continue;
    }
    // Only active branch remains: trim oldest leading records while keeping cursor valid
    const activeIdx = branches.findIndex((b) => b.branchId === activeBranchId);
    if (activeIdx === -1) break;
    const active = branches[activeIdx];
    const excess = active.records.length - bounds.maxRecords;
    if (excess <= 0) break;
    const dropCount = Math.min(excess, active.cursorIndex);
    const trimmedRecords = Object.freeze(active.records.slice(dropCount));
    const newCursor = active.cursorIndex - dropCount;
    // If cursor itself was near front and still exceeds maxRecords, trim trailing records beyond cursor
    const finalRecords =
      trimmedRecords.length > bounds.maxRecords
        ? Object.freeze(trimmedRecords.slice(0, bounds.maxRecords))
        : trimmedRecords;
    const forkCursor = finalRecords.findIndex(r => r.identity.recordId === active.forkPointRecordId);
    const finalCursor = Math.min(newCursor, finalRecords.length - 1);
    branches[activeIdx] = Object.freeze({
      ...active,
      records: finalRecords,
      forkPointIndex: forkCursor < 0 ? null : forkCursor,
      cursorIndex: finalCursor,
    });
    break;
  }

  return Object.freeze(branches);
}

function releaseTracesExceptActive(
  branches: readonly TwoTowerSessionBranch[],
  activeRecord: TwoTowerSessionRecord,
): void {
  const activeSlot = recordSlots.get(activeRecord);
  const activeContextExec = activeSlot ? activeSlot.contextExecution : activeRecord.contextExecution;
  const activeDenOwner = activeSlot?.refinementOwnerRecord
    ? recordSlots.get(activeSlot.refinementOwnerRecord)
    : activeSlot;
  const activeDenoiserPass = activeDenOwner
    ? activeDenOwner.denoiserPass
    : activeRecord.denoiserPass;
  const visitedContext = new Set<TwoTowerContextExecutionResult>();
  const visitedDenoiser = new Set<TwoTowerDenoiserPassResult>();

  for (let i = 0; i < branches.length; i++) {
    const recs = branches[i].records;
    for (let j = 0; j < recs.length; j++) {
      const rec = recs[j];
      if (rec === activeRecord) continue;
      const sl = recordSlots.get(rec);
      const ctxExec = sl ? sl.contextExecution : rec.contextExecution;
      if (
        ctxExec !== null &&
        ctxExec !== activeContextExec &&
        !visitedContext.has(ctxExec)
      ) {
        visitedContext.add(ctxExec);
        ctxExec.releaseEagerTraces();
        if (sl) sl.contextTracesReleasedOrEvicted = true;
      }
      const denSlot = sl?.refinementOwnerRecord ? recordSlots.get(sl.refinementOwnerRecord) : sl;
      const denPass = denSlot ? denSlot.denoiserPass : rec.denoiserPass;
      if (
        denPass !== null &&
        denPass !== activeDenoiserPass &&
        !visitedDenoiser.has(denPass)
      ) {
        visitedDenoiser.add(denPass);
        denPass.releaseEagerTraces();
      }
    }
  }
}

interface PreparedBranchTarget {
  readonly targetBranchId: string;
  readonly sourceBranch: TwoTowerSessionBranch;
  readonly sourceRecord: TwoTowerSessionRecord;
  readonly willAutoFork: boolean;
  readonly nextBranchOrdinal: number;
  readonly nextSeq: number;
}

function prepareMutatingTarget(session: TwoTowerSession): PreparedBranchTarget {
  const sourceBranch = getActiveBranch(session);
  const sourceRecord = sourceBranch.records[sourceBranch.cursorIndex];
  const willAutoFork = sourceBranch.cursorIndex < sourceBranch.records.length - 1;
  if (willAutoFork && session.bounds.maxBranches < 2) {
    throw new RangeError(
      `Cannot perform non-destructive step from rewound cursor (${sourceBranch.cursorIndex}/${sourceBranch.records.length - 1}) when maxBranches is ${session.bounds.maxBranches}`,
    );
  }
  const targetBranchId = willAutoFork
    ? `branch-${session.nextBranchOrdinal}`
    : sourceBranch.branchId;
  return {
    targetBranchId,
    sourceBranch,
    sourceRecord,
    willAutoFork,
    nextBranchOrdinal: willAutoFork ? session.nextBranchOrdinal + 1 : session.nextBranchOrdinal,
    nextSeq: session.mutationSeq + 1,
  };
}

function commitAppendedRecord(
  session: TwoTowerSession,
  target: PreparedBranchTarget,
  newRecord: TwoTowerSessionRecord,
): TwoTowerSession {
  const { sourceBranch, targetBranchId, willAutoFork, nextBranchOrdinal, nextSeq } = target;
  let nextBranches: TwoTowerSessionBranch[];
  let protectedIds: Set<string>;

  if (willAutoFork) {
    const forkPrefix = sourceBranch.records.slice(0, sourceBranch.cursorIndex + 1);
    const forkedRecords = Object.freeze([...forkPrefix, newRecord]);
    const forkedBranch: TwoTowerSessionBranch = Object.freeze({
      branchId: targetBranchId,
      label: `Branch ${nextBranchOrdinal - 1} (from ${sourceBranch.branchId}@${target.sourceRecord.identity.recordIndex})`,
      parentBranchId: sourceBranch.branchId,
      forkPointRecordId: target.sourceRecord.identity.recordId,
      forkPointRecordIndex: target.sourceRecord.identity.recordIndex,
      forkPointIndex: sourceBranch.cursorIndex,
      createdAtSeq: nextSeq,
      lastActiveSeq: nextSeq,
      records: forkedRecords,
      cursorIndex: forkedRecords.length - 1,
    });
    nextBranches = [...session.branches, forkedBranch];
    // Protect BOTH the newly created active fork and its source branch during maxBranches eviction
    protectedIds = new Set([targetBranchId, sourceBranch.branchId]);
  } else {
    const updatedRecords = Object.freeze([...sourceBranch.records, newRecord]);
    const updatedBranch: TwoTowerSessionBranch = Object.freeze({
      ...sourceBranch,
      lastActiveSeq: nextSeq,
      records: updatedRecords,
      cursorIndex: updatedRecords.length - 1,
    });
    nextBranches = session.branches.map((b) =>
      b.branchId === sourceBranch.branchId ? updatedBranch : b,
    );
    protectedIds = new Set([targetBranchId]);
  }

  const boundedBranches = enforceSessionBounds({
    branches: nextBranches,
    activeBranchId: targetBranchId,
    protectedBranchIds: protectedIds,
    bounds: session.bounds,
  });

  if (!session.traceRetention.retainEagerTracesOnHistory) {
    releaseTracesExceptActive(boundedBranches, newRecord);
  }

  const pool = getOrCreatePoolForSession(session);
  pool.setActiveState(newRecord, boundedBranches);

  const nextSession: TwoTowerSession = Object.freeze({
    ...session,
    branches: boundedBranches,
    activeBranchId: targetBranchId,
    nextBranchOrdinal,
    mutationSeq: nextSeq,
  });
  sessionPools.set(nextSession, pool);
  return nextSession;
}

// ============================================================================
// QUERY & CAPABILITY HELPERS
// ============================================================================

export function getActiveBranch(session: TwoTowerSession): TwoTowerSessionBranch {
  for (let i = 0; i < session.branches.length; i++) {
    if (session.branches[i].branchId === session.activeBranchId) {
      return session.branches[i];
    }
  }
  throw new RangeError(`Active branch "${session.activeBranchId}" not found in session`);
}

export function getActiveRecord(session: TwoTowerSession): TwoTowerSessionRecord {
  const branch = getActiveBranch(session);
  const record = branch.records[branch.cursorIndex];
  if (!record) {
    throw new RangeError(
      `Invalid cursorIndex ${branch.cursorIndex} on branch "${branch.branchId}" (length ${branch.records.length})`,
    );
  }
  return record;
}

/**
 * Return the most recent Context Tower execution (`context_prefill`, `ar_step`, `mock_ar_step`,
 * or `diffusion_block_commit`) at or before the active branch's cursor so Context trace inspection
 * remains available alongside Denoiser scratchpad inspection at every point in the lifecycle.
 */
export function getLatestContextExecution(
  session: TwoTowerSession,
): TwoTowerLatestContextExecution | null {
  const branch = getActiveBranch(session);
  for (let idx = branch.cursorIndex; idx >= 0; idx--) {
    const rec = branch.records[idx];
    if (
      rec.kind === 'context_prefill' ||
      rec.kind === 'ar_step' ||
      rec.kind === 'mock_ar_step' ||
      rec.kind === 'diffusion_block_commit'
    ) {
      return Object.freeze({
        record: rec,
        branchCursorIndex: idx,
        execution: rec.contextExecution,
      });
    }
  }
  return null;
}

export function getSessionCapabilities(session: TwoTowerSession): TwoTowerSessionCapabilities {
  const branch = getActiveBranch(session);
  const record = branch.records[branch.cursorIndex];
  const activeBlock = record.activeBlock;
  const isTerminated = record.termination !== null;
  const terminationReason = record.termination ? record.termination.reason : null;
  const committedPrefixLen = record.committedPrefixLen;
  const kvCapacity = session.kvCapacity;
  const remainingKvCapacity = kvCapacity - committedPrefixLen;
  const pendingBlockSize = session.pendingConfig.blockSize;
  const hasActiveBlock = activeBlock !== null;
  const activeBlockStatus = activeBlock ? activeBlock.status : null;
  const isAtBranchTail = branch.cursorIndex === branch.records.length - 1;
  const willAutoForkOnMutatingStep = !isAtBranchTail;
  const canMutateCursor = isAtBranchTail || session.bounds.maxBranches >= 2;

  const canStepAr = !isTerminated && !hasActiveBlock && remainingKvCapacity >= 1 && canMutateCursor;
  const canStepMockAr =
    !isTerminated && !hasActiveBlock && remainingKvCapacity >= 1 && canMutateCursor;
  const canInitDiffusionBlock =
    !isTerminated &&
    !hasActiveBlock &&
    remainingKvCapacity >= pendingBlockSize &&
    canMutateCursor;
  const canRunDiffusionRefinement =
    !isTerminated &&
    activeBlock !== null &&
    (activeBlock.status === 'initialized' || activeBlock.status === 'refining') &&
    activeBlock.nMasked > 0 &&
    activeBlock.completedRefinements < activeBlock.blockConfig.stepsPerBlock &&
    canMutateCursor;
  const canCommitRefinementConfidence =
    !isTerminated &&
    activeBlock !== null &&
    activeBlock.status === 'awaiting_confidence_commit' &&
    canMutateCursor;
  const canCommitActiveBlockToContext =
    !isTerminated &&
    activeBlock !== null &&
    activeBlock.status === 'completed_uncommitted' &&
    activeBlock.nMasked === 0 &&
    canMutateCursor;

  let nextTransitionKind: TwoTowerSessionTransitionKind | null = null;
  if (!isTerminated && canMutateCursor) {
    if (hasActiveBlock) {
      if (canRunDiffusionRefinement) {
        nextTransitionKind = 'diffusion_refinement';
      } else if (canCommitRefinementConfidence) {
        nextTransitionKind = 'diffusion_confidence_commit';
      } else if (canCommitActiveBlockToContext) {
        nextTransitionKind = 'diffusion_block_commit';
      }
    } else if (session.pendingConfig.mode === 'ar') {
      nextTransitionKind = canStepAr ? 'ar_step' : null;
    } else if (session.pendingConfig.mode === 'mock_ar') {
      nextTransitionKind = canStepMockAr ? 'mock_ar_step' : null;
    } else {
      nextTransitionKind = canInitDiffusionBlock ? 'diffusion_block_init' : null;
    }
  }

  return Object.freeze({
    lifecyclePhase: record.lifecyclePhase,
    isTerminated,
    terminationReason,
    committedPrefixLen,
    kvCapacity,
    remainingKvCapacity,
    pendingBlockSize,
    hasActiveBlock,
    activeBlockStatus,
    isAtBranchTail,
    willAutoForkOnMutatingStep,
    canStepAr,
    canStepMockAr,
    canInitDiffusionBlock,
    canRunDiffusionRefinement,
    canCommitRefinementConfidence,
    canCommitActiveBlockToContext,
    canStepNext: nextTransitionKind !== null,
    nextTransitionKind,
    canNavigateBack: branch.cursorIndex > 0,
    canNavigateForward: branch.cursorIndex < branch.records.length - 1,
    canForkBranch: session.bounds.maxBranches >= 2,
    canDeleteAnyBranch: session.branches.length > 1,
  });
}

// ============================================================================
// SESSION CREATION, CONFIG UPDATE & RESTART
// ============================================================================

export function createTwoTowerSession(
  model: TwoTowerModelParameters,
  options?: CreateTwoTowerSessionOptions,
): TwoTowerSession {
  const sessionId = options?.sessionId ?? DEFAULT_TWOTOWER_SESSION_ID;
  if (typeof sessionId !== 'string' || sessionId.length === 0) {
    throw new RangeError('sessionId must be a non-empty string');
  }

  const vocabSize = model.contextModel.config.vocabSize;
  const kvCapacity = options?.kvCapacity ?? TWOTOWER_DEFAULT_KV_CAPACITY;
  const promptTokenIds = options?.promptTokenIds ?? DEFAULT_TWOTOWER_PROMPT_TOKENS;
  if (
    !Number.isInteger(kvCapacity) ||
    kvCapacity < promptTokenIds.length ||
    kvCapacity > TWOTOWER_MAX_KV_CAPACITY
  ) {
    throw new RangeError(
      `kvCapacity (${kvCapacity}) must be an integer in [${promptTokenIds.length}..${TWOTOWER_MAX_KV_CAPACITY}]`,
    );
  }
  const maxCheckpointPoolBytes =
    options?.maxCheckpointPoolBytes ?? DEFAULT_TWOTOWER_CHECKPOINT_POOL_MAX_BYTES;
  if (!Number.isInteger(maxCheckpointPoolBytes) || maxCheckpointPoolBytes < 0) {
    throw new RangeError(
      `maxCheckpointPoolBytes must be an integer >= 0, received ${maxCheckpointPoolBytes}`,
    );
  }
  const checkpointStride = options?.checkpointStride ?? DEFAULT_TWOTOWER_CHECKPOINT_STRIDE;
  if (!Number.isInteger(checkpointStride) || checkpointStride < 1) {
    throw new RangeError(
      `checkpointStride must be an integer >= 1, received ${checkpointStride}`,
    );
  }
  const bounds = validateBounds(
    options?.maxBranches ?? DEFAULT_TWOTOWER_SESSION_MAX_BRANCHES,
    options?.maxRecords ?? DEFAULT_TWOTOWER_SESSION_MAX_RECORDS,
  );
  const traceRetention = validateTraceRetention(model, options);

  const defaultConfig: TwoTowerSessionConfig = Object.freeze({
    mode: 'mask_diffusion',
    blockSize: TWOTOWER_DEFAULT_BLOCK_SIZE,
    stepsPerBlock: TWOTOWER_DEFAULT_STEPS_PER_BLOCK,
    confidenceThreshold: TWOTOWER_DEFAULT_CONFIDENCE_THRESHOLD,
    temperature: TWOTOWER_DEFAULT_TEMPERATURE,
    eosTokenIds: Object.freeze([model.eosTokenId]),
    samplingSeed: DEFAULT_TWOTOWER_SESSION_SAMPLING_SEED,
  });
  const pendingConfig = validateAndMergeConfig(
    defaultConfig,
    {
      mode: options?.mode,
      blockSize: options?.blockSize,
      stepsPerBlock: options?.stepsPerBlock,
      confidenceThreshold: options?.confidenceThreshold,
      temperature: options?.temperature,
      eosTokenIds: options?.eosTokenIds,
      samplingSeed: options?.samplingSeed,
    },
    vocabSize,
  );

  const initialBranchId = 'branch-0';
  const prefillExec = runTwoTowerContextPrefillWithTrace(model, promptTokenIds, {
    kvCapacity,
    promptTokenLabels: options?.promptTokenLabels,
    branchId: initialBranchId,
    retainedTraceBays: traceRetention.retainedTraceBays,
    maxRetainedTraces: traceRetention.maxRetainedTraces,
  });

  const snapshot = prefillExec.snapshot;
  const P = snapshot.ctxState.processedTokens;
  const isCapacityExhausted = P >= kvCapacity;
  const termination: TwoTowerSessionTermination | null = isCapacityExhausted
    ? Object.freeze({
        reason: 'capacity_exhausted' as const,
        committedPrefixLen: P,
        kvCapacity,
      })
    : null;
  const lifecyclePhase: TwoTowerSessionLifecyclePhase = isCapacityExhausted
    ? 'capacity_exhausted'
    : 'ready';

  const identity = buildRecordIdentity({
    model,
    sessionId,
    branchId: initialBranchId,
    parentRecordId: null,
    recordIndex: 0,
    kind: 'context_prefill',
    sourceCacheDigest: prefillExec.prevStateDigest,
    sourceSnapshotDigest: null,
    resultSnapshot: snapshot,
    blockId: null,
    refinementIndex: null,
    absoluteTokenStart: 0,
    absoluteTokenRange: [0, P - 1],
  });

  const pool = new SessionCheckpointPool({
    model,
    kvCapacity,
    promptTokenIds: prefillExec.committedTokenIds,
    promptTokenLabels: prefillExec.committedTokenLabels,
    traceRetention,
    maxPoolBytes: maxCheckpointPoolBytes,
    checkpointStride,
  });

  const prefillObj: Record<string, unknown> = {
    kind: 'context_prefill',
    identity,
    configAtStep: pendingConfig,
    lifecyclePhase,
    committedPrefixLen: P,
    kvCapacity,
    nextBlockId: 0,
    activeBlock: null,
    termination,
    promptTokenIds: prefillExec.committedTokenIds,
    promptTokenLabels: prefillExec.committedTokenLabels,
  };
  const prefillRef = prefillObj as unknown as TwoTowerSessionContextPrefillRecord;
  const nowSeq = pool.nextSeq();
  const prefillSlot: RecordCheckpointSlot = {
    pool,
    record: prefillRef,
    recordId: identity.recordId,
    recordIndex: 0,
    branchId: initialBranchId,
    kind: 'context_prefill',
    parentRecord: null,
    snapshotOwnerRecord: prefillRef,
    blockInitRecord: null,
    refinementOwnerRecord: null,
    expectedSnapshotDigest: snapshot.snapshotDigest,
    contextOrdinal: 0,
    isStrideAnchor: true,
    replayRecipe: Object.freeze({
      kind: 'context_prefill' as const,
      promptTokenIds: prefillExec.committedTokenIds,
      promptTokenLabels: prefillExec.committedTokenLabels,
      kvCapacity,
    }),
    contextSnapshot: snapshot,
    contextExecution: prefillExec,
    conditioningBase: null,
    conditioning: null,
    denoiserPass: null,
    contextTracesReleasedOrEvicted: false,
    snapshotLastUsedSeq: nowSeq,
    executionLastUsedSeq: nowSeq,
    condBaseLastUsedSeq: 0,
    denoiserLastUsedSeq: 0,
  };
  const prefillRecord = attachLazyRecordProperties<TwoTowerSessionContextPrefillRecord>(
    prefillObj,
    prefillSlot,
    { hasContextExecution: true, hasConditioningBase: false, hasDenoiserPass: false },
  );

  const branch0: TwoTowerSessionBranch = Object.freeze({
    branchId: initialBranchId,
    label: options?.initialBranchLabel ?? 'Main',
    parentBranchId: null,
    forkPointRecordId: null,
    forkPointRecordIndex: null,
    forkPointIndex: null,
    createdAtSeq: 0,
    lastActiveSeq: 0,
    records: Object.freeze([prefillRecord]),
    cursorIndex: 0,
  });

  const branches = Object.freeze([branch0]);
  pool.setActiveState(prefillRecord, branches);

  const createdSession: TwoTowerSession = Object.freeze({
    sessionId,
    model,
    kvCapacity,
    promptTokenIds: prefillExec.committedTokenIds,
    promptTokenLabels: prefillExec.committedTokenLabels,
    bounds,
    traceRetention,
    pendingConfig,
    branches,
    activeBranchId: initialBranchId,
    nextBranchOrdinal: 1,
    mutationSeq: 0,
  });
  sessionPools.set(createdSession, pool);
  return createdSession;
}

/**
 * Update `session.pendingConfig` cleanly without mutating the prior session, any historical record,
 * or any already-initialized in-flight diffusion block's frozen `blockConfig`.
 */
export function updateTwoTowerSessionConfig(
  session: TwoTowerSession,
  patch: TwoTowerSessionConfigPatch,
): TwoTowerSession {
  const vocabSize = session.model.contextModel.config.vocabSize;
  const nextPendingConfig = validateAndMergeConfig(session.pendingConfig, patch, vocabSize);
  const current = session.pendingConfig;
  if (current.mode === nextPendingConfig.mode && current.blockSize === nextPendingConfig.blockSize &&
      current.stepsPerBlock === nextPendingConfig.stepsPerBlock && current.temperature === nextPendingConfig.temperature &&
      current.confidenceThreshold === nextPendingConfig.confidenceThreshold && current.samplingSeed === nextPendingConfig.samplingSeed &&
      current.eosTokenIds.length === nextPendingConfig.eosTokenIds.length &&
      current.eosTokenIds.every((id, i) => nextPendingConfig.eosTokenIds[i] === id)) return session;
  const pool = getOrCreatePoolForSession(session);
  const nextSession: TwoTowerSession = Object.freeze({
    ...session,
    pendingConfig: nextPendingConfig,
  });
  sessionPools.set(nextSession, pool);
  return nextSession;
}

export function restartTwoTowerSession(
  session: TwoTowerSession,
  options?: RestartTwoTowerSessionOptions,
): TwoTowerSession {
  const vocabSize = session.model.contextModel.config.vocabSize;
  const mergedConfig = validateAndMergeConfig(
    session.pendingConfig,
    options?.configPatch,
    vocabSize,
  );
  const nextPromptIds = options?.promptTokenIds ?? session.promptTokenIds;
  const nextPromptLabels =
    options?.promptTokenLabels !== undefined
      ? options.promptTokenLabels
      : options?.promptTokenIds !== undefined
        ? undefined
        : session.promptTokenLabels;
  const existingPool = sessionPools.get(session);

  return createTwoTowerSession(session.model, {
    sessionId: options?.sessionId ?? session.sessionId,
    promptTokenIds: nextPromptIds,
    promptTokenLabels: nextPromptLabels,
    kvCapacity: options?.kvCapacity ?? session.kvCapacity,
    mode: mergedConfig.mode,
    blockSize: mergedConfig.blockSize,
    stepsPerBlock: mergedConfig.stepsPerBlock,
    confidenceThreshold: mergedConfig.confidenceThreshold,
    temperature: mergedConfig.temperature,
    eosTokenIds: mergedConfig.eosTokenIds,
    samplingSeed: mergedConfig.samplingSeed,
    maxBranches: options?.maxBranches ?? session.bounds.maxBranches,
    maxRecords: options?.maxRecords ?? session.bounds.maxRecords,
    maxCheckpointPoolBytes:
      options?.maxCheckpointPoolBytes ??
      existingPool?.maxPoolBytes ??
      DEFAULT_TWOTOWER_CHECKPOINT_POOL_MAX_BYTES,
    checkpointStride:
      options?.checkpointStride ??
      existingPool?.checkpointStride ??
      DEFAULT_TWOTOWER_CHECKPOINT_STRIDE,
    retainedTraceBays: options?.retainedTraceBays ?? session.traceRetention.retainedTraceBays,
    maxRetainedTraces: options?.maxRetainedTraces ?? session.traceRetention.maxRetainedTraces,
    retainEagerTracesOnHistory:
      options?.retainEagerTracesOnHistory ?? session.traceRetention.retainEagerTracesOnHistory,
    initialBranchLabel: options?.initialBranchLabel,
  });
}

// ============================================================================
// LIFECYCLE TRANSITIONS (AR, MOCK-AR, DIFFUSION INIT / REFINE / COMMIT)
// ============================================================================

export function stepTwoTowerSessionAr(
  session: TwoTowerSession,
  options?: StepTwoTowerArOptions,
): TwoTowerSession {
  const target = prepareMutatingTarget(session);
  const { sourceRecord, targetBranchId } = target;

  if (sourceRecord.termination !== null) {
    throw new RangeError(
      `Cannot run AR step on terminated branch (reason: ${sourceRecord.termination.reason})`,
    );
  }
  if (sourceRecord.activeBlock !== null) {
    throw new RangeError(
      `Cannot run AR step while diffusion block ${sourceRecord.activeBlock.blockId} is active (status: ${sourceRecord.activeBlock.status})`,
    );
  }
  const P = sourceRecord.committedPrefixLen;
  if (P + 1 > session.kvCapacity) {
    throw new RangeError(
      `Cannot run AR step: Context prefix (${P} + 1) exceeds kvCapacity (${session.kvCapacity})`,
    );
  }

  const configAtStep: TwoTowerSessionConfig = Object.freeze({
    ...session.pendingConfig,
    mode: 'ar',
  });

  const sourceSnapshot = sourceRecord.contextSnapshot;
  const arRes = runTwoTowerArStep(session.model, sourceSnapshot, {
    nextTokenId: options?.nextTokenId,
    nextTokenLabel: options?.nextTokenLabel,
    branchId: targetBranchId,
    retainedTraceBays: session.traceRetention.retainedTraceBays,
    maxRetainedTraces: session.traceRetention.maxRetainedTraces,
  });

  const nextP = arRes.nextSnapshot.ctxState.processedTokens;
  const eosHits = collectMatchingEosTokens([arRes.tokenId], configAtStep.eosTokenIds);
  let termination: TwoTowerSessionTermination | null = null;
  let lifecyclePhase: TwoTowerSessionLifecyclePhase = 'ready';

  if (eosHits.length > 0) {
    termination = Object.freeze({
      reason: 'eos' as const,
      mode: 'ar' as const,
      committedPrefixLen: nextP,
      blockId: null,
      triggerTokenIds: eosHits,
    });
    lifecyclePhase = 'eos_terminated';
  } else if (nextP >= session.kvCapacity) {
    termination = Object.freeze({
      reason: 'capacity_exhausted' as const,
      committedPrefixLen: nextP,
      kvCapacity: session.kvCapacity,
    });
    lifecyclePhase = 'capacity_exhausted';
  }

  const identity = buildRecordIdentity({
    model: session.model,
    sessionId: session.sessionId,
    branchId: targetBranchId,
    parentRecordId: sourceRecord.identity.recordId,
    recordIndex: sourceRecord.identity.recordIndex + 1,
    kind: 'ar_step',
    sourceCacheDigest: sourceSnapshot.ctxState.stateDigest,
    sourceSnapshotDigest: sourceSnapshot.snapshotDigest,
    resultSnapshot: arRes.nextSnapshot,
    blockId: null,
    refinementIndex: null,
    absoluteTokenStart: P,
    absoluteTokenRange: [P, P],
  });

  const pool = getOrCreatePoolForSession(session);
  const contextOrdinal = getContextOrdinalForRecord(sourceRecord) + 1;
  const arObj: Record<string, unknown> = {
    kind: 'ar_step',
    identity,
    configAtStep,
    lifecyclePhase,
    committedPrefixLen: nextP,
    kvCapacity: session.kvCapacity,
    nextBlockId: sourceRecord.nextBlockId,
    activeBlock: null,
    termination,
    selectionLogits: arRes.logits,
    selectionProbs: arRes.probs,
    selectedTokenId: arRes.tokenId,
    selectedTokenLabel: arRes.tokenLabel,
    wasExplicitTokenOverride: options?.nextTokenId !== undefined,
  };
  const arRef = arObj as unknown as TwoTowerSessionArStepRecord;
  const nowSeq = pool.nextSeq();
  const arSlot: RecordCheckpointSlot = {
    pool,
    record: arRef,
    recordId: identity.recordId,
    recordIndex: identity.recordIndex,
    branchId: targetBranchId,
    kind: 'ar_step',
    parentRecord: sourceRecord,
    snapshotOwnerRecord: arRef,
    blockInitRecord: null,
    refinementOwnerRecord: null,
    expectedSnapshotDigest: arRes.nextSnapshot.snapshotDigest,
    contextOrdinal,
    isStrideAnchor: contextOrdinal % pool.checkpointStride === 0,
    replayRecipe: Object.freeze({
      kind: 'ar_step' as const,
      selectedTokenId: arRes.tokenId,
      selectedTokenLabel: arRes.tokenLabel,
    }),
    contextSnapshot: arRes.nextSnapshot,
    contextExecution: arRes.contextExecution,
    conditioningBase: null,
    conditioning: null,
    denoiserPass: null,
    contextTracesReleasedOrEvicted: false,
    snapshotLastUsedSeq: nowSeq,
    executionLastUsedSeq: nowSeq,
    condBaseLastUsedSeq: 0,
    denoiserLastUsedSeq: 0,
  };
  const record = attachLazyRecordProperties<TwoTowerSessionArStepRecord>(arObj, arSlot, {
    hasContextExecution: true,
    hasConditioningBase: false,
    hasDenoiserPass: false,
  });

  return commitAppendedRecord(session, target, record);
}

export function stepTwoTowerSessionMockAr(
  session: TwoTowerSession,
  options?: StepTwoTowerMockArOptions,
): TwoTowerSession {
  const target = prepareMutatingTarget(session);
  const { sourceRecord, targetBranchId } = target;

  if (sourceRecord.termination !== null) {
    throw new RangeError(
      `Cannot run Mock-AR step on terminated branch (reason: ${sourceRecord.termination.reason})`,
    );
  }
  if (sourceRecord.activeBlock !== null) {
    throw new RangeError(
      `Cannot run Mock-AR step while diffusion block ${sourceRecord.activeBlock.blockId} is active (status: ${sourceRecord.activeBlock.status})`,
    );
  }
  const P = sourceRecord.committedPrefixLen;
  if (P + 1 > session.kvCapacity) {
    throw new RangeError(
      `Cannot run Mock-AR step: Context prefix (${P} + 1) exceeds kvCapacity (${session.kvCapacity})`,
    );
  }

  const configAtStep: TwoTowerSessionConfig = Object.freeze({
    ...session.pendingConfig,
    mode: 'mock_ar',
  });

  const sourceSnapshot = sourceRecord.contextSnapshot;
  const mockRes = runTwoTowerMockArStep(session.model, sourceSnapshot, {
    nextTokenId: options?.nextTokenId,
    nextTokenLabel: options?.nextTokenLabel,
    branchId: targetBranchId,
    retainedTraceBays: session.traceRetention.retainedTraceBays,
    maxRetainedTraces: session.traceRetention.maxRetainedTraces,
  });

  const nextP = mockRes.nextSnapshot.ctxState.processedTokens;
  const eosHits = collectMatchingEosTokens([mockRes.tokenId], configAtStep.eosTokenIds);
  let termination: TwoTowerSessionTermination | null = null;
  let lifecyclePhase: TwoTowerSessionLifecyclePhase = 'ready';

  if (eosHits.length > 0) {
    termination = Object.freeze({
      reason: 'eos' as const,
      mode: 'mock_ar' as const,
      committedPrefixLen: nextP,
      blockId: null,
      triggerTokenIds: eosHits,
    });
    lifecyclePhase = 'eos_terminated';
  } else if (nextP >= session.kvCapacity) {
    termination = Object.freeze({
      reason: 'capacity_exhausted' as const,
      committedPrefixLen: nextP,
      kvCapacity: session.kvCapacity,
    });
    lifecyclePhase = 'capacity_exhausted';
  }

  const identity = buildRecordIdentity({
    model: session.model,
    sessionId: session.sessionId,
    branchId: targetBranchId,
    parentRecordId: sourceRecord.identity.recordId,
    recordIndex: sourceRecord.identity.recordIndex + 1,
    kind: 'mock_ar_step',
    sourceCacheDigest: sourceSnapshot.ctxState.stateDigest,
    sourceSnapshotDigest: sourceSnapshot.snapshotDigest,
    resultSnapshot: mockRes.nextSnapshot,
    blockId: null,
    refinementIndex: null,
    absoluteTokenStart: P,
    absoluteTokenRange: [P, P],
  });

  const pool = getOrCreatePoolForSession(session);
  const contextOrdinal = getContextOrdinalForRecord(sourceRecord) + 1;
  const mockObj: Record<string, unknown> = {
    kind: 'mock_ar_step',
    identity,
    configAtStep,
    lifecyclePhase,
    committedPrefixLen: nextP,
    kvCapacity: session.kvCapacity,
    nextBlockId: sourceRecord.nextBlockId,
    activeBlock: null,
    termination,
    selectionLogits: new Float32Array(mockRes.denoiserPass.logits),
    selectionProbs: new Float32Array(mockRes.denoiserPass.probs),
    selectedTokenId: mockRes.tokenId,
    selectedTokenLabel: mockRes.tokenLabel,
    wasExplicitTokenOverride: options?.nextTokenId !== undefined,
  };
  const mockRef = mockObj as unknown as TwoTowerSessionMockArStepRecord;
  const nowSeq = pool.nextSeq();
  const mockSlot: RecordCheckpointSlot = {
    pool,
    record: mockRef,
    recordId: identity.recordId,
    recordIndex: identity.recordIndex,
    branchId: targetBranchId,
    kind: 'mock_ar_step',
    parentRecord: sourceRecord,
    snapshotOwnerRecord: mockRef,
    blockInitRecord: null,
    refinementOwnerRecord: null,
    expectedSnapshotDigest: mockRes.nextSnapshot.snapshotDigest,
    contextOrdinal,
    isStrideAnchor: contextOrdinal % pool.checkpointStride === 0,
    replayRecipe: Object.freeze({
      kind: 'mock_ar_step' as const,
      selectedTokenId: mockRes.tokenId,
      selectedTokenLabel: mockRes.tokenLabel,
    }),
    contextSnapshot: mockRes.nextSnapshot,
    contextExecution: mockRes.contextExecution,
    conditioningBase: null,
    conditioning: mockRes.conditioning,
    denoiserPass: mockRes.denoiserPass,
    contextTracesReleasedOrEvicted: false,
    snapshotLastUsedSeq: nowSeq,
    executionLastUsedSeq: nowSeq,
    condBaseLastUsedSeq: 0,
    denoiserLastUsedSeq: nowSeq,
  };
  const record = attachLazyRecordProperties<TwoTowerSessionMockArStepRecord>(mockObj, mockSlot, {
    hasContextExecution: true,
    hasConditioningBase: false,
    hasDenoiserPass: true,
  });

  return commitAppendedRecord(session, target, record);
}

export function initTwoTowerDiffusionBlock(
  session: TwoTowerSession,
  options?: InitTwoTowerDiffusionBlockOptions,
): TwoTowerSession {
  const target = prepareMutatingTarget(session);
  const { sourceRecord, targetBranchId } = target;

  if (sourceRecord.termination !== null) {
    throw new RangeError(
      `Cannot initialize diffusion block on terminated branch (reason: ${sourceRecord.termination.reason})`,
    );
  }
  if (sourceRecord.activeBlock !== null) {
    throw new RangeError(
      `Cannot initialize a new diffusion block while block ${sourceRecord.activeBlock.blockId} is still active (status: ${sourceRecord.activeBlock.status})`,
    );
  }

  const blockSize = validateBlockSize(options?.blockSize ?? session.pendingConfig.blockSize);
  const stepsPerBlock = validateStepsPerBlock(
    options?.stepsPerBlock ?? session.pendingConfig.stepsPerBlock,
  );
  const P = sourceRecord.committedPrefixLen;
  if (P + blockSize > session.kvCapacity) {
    throw new RangeError(
      `Cannot initialize diffusion block: ${P} + ${blockSize} = ${P + blockSize} exceeds kvCapacity (${session.kvCapacity})`,
    );
  }

  const vocabSize = session.model.denoiserModel.config.vocabSize;
  let initialBlockTokens: readonly number[];
  if (options?.initialBlockTokens !== undefined) {
    if (options.initialBlockTokens.length !== blockSize) {
      throw new RangeError(
        `initialBlockTokens length (${options.initialBlockTokens.length}) !== blockSize (${blockSize})`,
      );
    }
    const validated = new Array<number>(blockSize);
    for (let i = 0; i < blockSize; i++) {
      const id = options.initialBlockTokens[i];
      if (!Number.isInteger(id) || id < 0 || id >= vocabSize) {
        throw new RangeError(
          `initialBlockTokens[${i}] must be an integer in [0, ${vocabSize - 1}], received ${id}`,
        );
      }
      validated[i] = id;
    }
    initialBlockTokens = Object.freeze(validated);
  } else {
    initialBlockTokens = Object.freeze(
      new Array<number>(blockSize).fill(session.model.maskTokenId),
    );
  }

  const initialBlockLabels = resolveLabelsForTokens(initialBlockTokens, session.model.vocab);
  let nMasked = 0;
  for (let i = 0; i < blockSize; i++) {
    if (initialBlockTokens[i] === session.model.maskTokenId) nMasked++;
  }

  const blockId = sourceRecord.nextBlockId;
  const blockConfig: TwoTowerActiveBlockConfig = Object.freeze({
    blockId,
    blockSize,
    stepsPerBlock,
  });

  // Allocate the read-only ~78 KiB conditioning payload ONCE for this entire block
  const sourceSnapshot = sourceRecord.contextSnapshot;
  const conditioningBase = buildBlockConditioningBase(
    session.model,
    sourceSnapshot,
    blockId,
  );

  const configAtStep: TwoTowerSessionConfig = Object.freeze({
    ...session.pendingConfig,
    mode: 'mask_diffusion',
    blockSize,
    stepsPerBlock,
  });

  const pendingEosTokenIds = collectMatchingEosTokens(
    initialBlockTokens,
    configAtStep.eosTokenIds,
  );
  const alreadyComplete = nMasked === 0;
  const status: TwoTowerActiveBlockStatus = alreadyComplete
    ? 'completed_uncommitted'
    : 'initialized';
  const lifecyclePhase: TwoTowerSessionLifecyclePhase = alreadyComplete
    ? 'completed_uncommitted'
    : 'block_initialized';

  const absoluteTokenRange = Object.freeze([P, P + blockSize - 1] as const);

  const identity = buildRecordIdentity({
    model: session.model,
    sessionId: session.sessionId,
    branchId: targetBranchId,
    parentRecordId: sourceRecord.identity.recordId,
    recordIndex: sourceRecord.identity.recordIndex + 1,
    kind: 'diffusion_block_init',
    sourceCacheDigest: sourceSnapshot.ctxState.stateDigest,
    sourceSnapshotDigest: sourceSnapshot.snapshotDigest,
    resultSnapshot: sourceSnapshot,
    blockId,
    refinementIndex: null,
    absoluteTokenStart: P,
    absoluteTokenRange,
  });

  const pool = getOrCreatePoolForSession(session);
  let initSlot!: RecordCheckpointSlot;
  const activeBlock = buildLazyActiveBlock(
    {
      blockId,
      status,
      blockConfig,
      absoluteTokenStart: P,
      absoluteTokenRange,
      currentTokens: initialBlockTokens,
      currentTokenLabels: initialBlockLabels,
      nMasked,
      completedRefinements: 0,
      pendingRefinementIndex: null,
      latestUnmaskStep: null,
      latestSamplerPresentation: null,
      contextCommitted: false as const,
      pendingEosInBlock: pendingEosTokenIds.length > 0,
      pendingEosTokenIds,
      nfe: 0,
      earlyCompleted: alreadyComplete,
    },
    () => initSlot,
    false,
  );

  const initObj: Record<string, unknown> = {
    kind: 'diffusion_block_init',
    identity,
    configAtStep,
    lifecyclePhase,
    committedPrefixLen: P,
    kvCapacity: session.kvCapacity,
    nextBlockId: sourceRecord.nextBlockId,
    activeBlock,
    termination: null,
    blockConfig,
    initialBlockTokens,
    initialBlockLabels,
  };
  const initRef = initObj as unknown as TwoTowerSessionDiffusionBlockInitRecord;
  const nowSeq = pool.nextSeq();
  initSlot = {
    pool,
    record: initRef,
    recordId: identity.recordId,
    recordIndex: identity.recordIndex,
    branchId: targetBranchId,
    kind: 'diffusion_block_init',
    parentRecord: sourceRecord,
    snapshotOwnerRecord: getSnapshotOwnerForRecord(sourceRecord),
    blockInitRecord: initRef,
    refinementOwnerRecord: null,
    expectedSnapshotDigest: sourceSnapshot.snapshotDigest,
    contextOrdinal: getContextOrdinalForRecord(sourceRecord),
    isStrideAnchor: false,
    replayRecipe: Object.freeze({
      kind: 'diffusion_block_init' as const,
      blockId,
    }),
    contextSnapshot: null,
    contextExecution: null,
    conditioningBase,
    conditioning: null,
    denoiserPass: null,
    contextTracesReleasedOrEvicted: false,
    snapshotLastUsedSeq: 0,
    executionLastUsedSeq: 0,
    condBaseLastUsedSeq: nowSeq,
    denoiserLastUsedSeq: 0,
  };
  const record = attachLazyRecordProperties<TwoTowerSessionDiffusionBlockInitRecord>(
    initObj,
    initSlot,
    { hasContextExecution: false, hasConditioningBase: true, hasDenoiserPass: false },
  );

  return commitAppendedRecord(session, target, record);
}

export function runTwoTowerDiffusionRefinement(
  session: TwoTowerSession,
  options?: RunTwoTowerDiffusionRefinementOptions,
): TwoTowerSession {
  const target = prepareMutatingTarget(session);
  const { sourceRecord, targetBranchId } = target;

  if (sourceRecord.termination !== null) {
    throw new RangeError(
      `Cannot run diffusion refinement on terminated branch (reason: ${sourceRecord.termination.reason})`,
    );
  }
  const activeBlock = sourceRecord.activeBlock;
  if (activeBlock === null) {
    throw new RangeError(
      'Cannot run diffusion refinement: no active diffusion block (call initTwoTowerDiffusionBlock first)',
    );
  }
  if (activeBlock.status === 'awaiting_confidence_commit') {
    throw new RangeError(
      `Cannot run diffusion refinement: refinement ${activeBlock.pendingRefinementIndex} is awaiting confidence commit`,
    );
  }
  if (activeBlock.status === 'completed_uncommitted' || activeBlock.nMasked === 0) {
    throw new RangeError(
      `Cannot run diffusion refinement: block ${activeBlock.blockId} is already completed and awaiting Context commit`,
    );
  }

  const r = activeBlock.completedRefinements;
  const { blockId, blockSize, stepsPerBlock } = activeBlock.blockConfig;
  if (r >= stepsPerBlock) {
    throw new RangeError(
      `Cannot run diffusion refinement ${r}: exceeds block step budget stepsPerBlock (${stepsPerBlock})`,
    );
  }

  // Share the immutable ~78 KiB conditioning payload via lightweight refinement view
  const sourceSnapshot = sourceRecord.contextSnapshot;
  const conditioning = deriveRefinementConditioningView(activeBlock.conditioningBase, r);
  const denoiserPass = runTwoTowerDenoiserPass(
    session.model,
    conditioning,
    activeBlock.currentTokens,
    {
      tOverride: options?.tOverride,
      tokenLabels: activeBlock.currentTokenLabels,
      retainedTraceBays: session.traceRetention.retainedTraceBays,
      maxRetainedTraces: session.traceRetention.maxRetainedTraces,
    },
  );

  const configAtStep: TwoTowerSessionConfig = Object.freeze({
    ...session.pendingConfig,
    mode: 'mask_diffusion',
    blockSize,
    stepsPerBlock,
  });

  const identity = buildRecordIdentity({
    model: session.model,
    sessionId: session.sessionId,
    branchId: targetBranchId,
    parentRecordId: sourceRecord.identity.recordId,
    recordIndex: sourceRecord.identity.recordIndex + 1,
    kind: 'diffusion_refinement',
    sourceCacheDigest: sourceSnapshot.ctxState.stateDigest,
    sourceSnapshotDigest: sourceSnapshot.snapshotDigest,
    resultSnapshot: sourceSnapshot,
    blockId,
    refinementIndex: r,
    absoluteTokenStart: activeBlock.absoluteTokenStart,
    absoluteTokenRange: activeBlock.absoluteTokenRange,
  });

  const pool = getOrCreatePoolForSession(session);
  let refSlot!: RecordCheckpointSlot;
  // Leave xt unchanged so Denoiser pass is individually inspectable prior to sampler unmasking
  const nextActiveBlock = buildLazyActiveBlock(
    {
      blockId: activeBlock.blockId,
      status: 'awaiting_confidence_commit' as const,
      blockConfig: activeBlock.blockConfig,
      absoluteTokenStart: activeBlock.absoluteTokenStart,
      absoluteTokenRange: activeBlock.absoluteTokenRange,
      currentTokens: activeBlock.currentTokens,
      currentTokenLabels: activeBlock.currentTokenLabels,
      nMasked: activeBlock.nMasked,
      completedRefinements: activeBlock.completedRefinements,
      pendingRefinementIndex: r,
      latestUnmaskStep: activeBlock.latestUnmaskStep,
      latestSamplerPresentation: activeBlock.latestSamplerPresentation,
      contextCommitted: false as const,
      pendingEosInBlock: activeBlock.pendingEosInBlock,
      pendingEosTokenIds: activeBlock.pendingEosTokenIds,
      nfe: activeBlock.nfe + 1,
      earlyCompleted: activeBlock.earlyCompleted,
    },
    () => refSlot,
    true,
  );

  // Isolate pending logits/probs so mutating denoiserPass.logits before confidence commit cannot corrupt sampler
  privatePendingRefinementCache.set(nextActiveBlock, {
    logits: new Float32Array(denoiserPass.logits),
    probs: new Float32Array(denoiserPass.probs),
  });

  const refObj: Record<string, unknown> = {
    kind: 'diffusion_refinement',
    identity,
    configAtStep,
    lifecyclePhase: 'refinement_denoised',
    committedPrefixLen: sourceRecord.committedPrefixLen,
    kvCapacity: session.kvCapacity,
    nextBlockId: sourceRecord.nextBlockId,
    activeBlock: nextActiveBlock,
    termination: null,
    blockConfig: activeBlock.blockConfig,
    refinementIndex: r,
    xtInput: activeBlock.currentTokens,
    xtInputLabels: activeBlock.currentTokenLabels,
    tModel: denoiserPass.tModel ?? activeBlock.nMasked / blockSize,
  };
  const refRef = refObj as unknown as TwoTowerSessionDiffusionRefinementRecord;
  const nowSeq = pool.nextSeq();
  refSlot = {
    pool,
    record: refRef,
    recordId: identity.recordId,
    recordIndex: identity.recordIndex,
    branchId: targetBranchId,
    kind: 'diffusion_refinement',
    parentRecord: sourceRecord,
    snapshotOwnerRecord: getSnapshotOwnerForRecord(sourceRecord),
    blockInitRecord: getBlockInitRecordForRecord(sourceRecord),
    refinementOwnerRecord: null,
    expectedSnapshotDigest: sourceSnapshot.snapshotDigest,
    contextOrdinal: getContextOrdinalForRecord(sourceRecord),
    isStrideAnchor: false,
    replayRecipe: Object.freeze({
      kind: 'diffusion_refinement' as const,
      blockId,
      refinementIndex: r,
      xtInput: activeBlock.currentTokens,
      xtInputLabels: activeBlock.currentTokenLabels,
      tOverride: options?.tOverride,
    }),
    contextSnapshot: null,
    contextExecution: null,
    conditioningBase: null,
    conditioning,
    denoiserPass,
    contextTracesReleasedOrEvicted: false,
    snapshotLastUsedSeq: 0,
    executionLastUsedSeq: 0,
    condBaseLastUsedSeq: 0,
    denoiserLastUsedSeq: nowSeq,
  };
  const record = attachLazyRecordProperties<TwoTowerSessionDiffusionRefinementRecord>(
    refObj,
    refSlot,
    { hasContextExecution: false, hasConditioningBase: true, hasDenoiserPass: true },
  );

  return commitAppendedRecord(session, target, record);
}

/** Pure forecast. The target branch is allocated only by commitAppendedRecord. */
export function planTwoTowerRefinementConfidence(
  session: TwoTowerSession,
  options?: CommitTwoTowerRefinementConfidenceOptions,
) {
  const target = prepareMutatingTarget(session);
  const { sourceRecord, targetBranchId } = target;

  if (sourceRecord.termination !== null) {
    throw new RangeError(
      `Cannot commit refinement confidence on terminated branch (reason: ${sourceRecord.termination.reason})`,
    );
  }
  const activeBlock = sourceRecord.activeBlock;
  if (
    activeBlock === null ||
    activeBlock.status !== 'awaiting_confidence_commit' ||
    activeBlock.pendingRefinementIndex === null ||
    activeBlock.pendingConditioning === null ||
    activeBlock.pendingDenoiserPass === null
  ) {
    throw new RangeError(
      'Cannot commit refinement confidence: no denoised refinement awaiting confidence commit',
    );
  }

  const r = activeBlock.pendingRefinementIndex;
  const { blockId, blockSize, stepsPerBlock } = activeBlock.blockConfig;
  const vocabSize = session.model.denoiserModel.config.vocabSize;

  const confidenceThreshold = validateConfidenceThreshold(
    options?.confidenceThreshold ?? session.pendingConfig.confidenceThreshold,
  );
  const temperature = validateTemperature(
    options?.temperature ?? session.pendingConfig.temperature,
  );
  const samplingSeed = validateSamplingSeed(
    options?.samplingSeed ?? session.pendingConfig.samplingSeed,
  );

  // Resolve deterministic or explicit variate provenance (NEVER Math.random())
  let variateProvenance: TwoTowerVariateProvenance;
  if (temperature <= 0) {
    variateProvenance = Object.freeze({
      mode: 'greedy_none' as const,
      samplingSeed: null,
      derivationKey: null,
      variateDigest: null,
      variates: null,
    });
  } else if (options?.uniformVariates !== undefined) {
    const expectedLen = blockSize * vocabSize;
    if (options.uniformVariates.length !== expectedLen) {
      throw new RangeError(
        `uniformVariates expected length ${expectedLen} (B=${blockSize} * V=${vocabSize}), received ${options.uniformVariates.length}`,
      );
    }
    const clonedVariates = new Float32Array(expectedLen);
    for (let i = 0; i < expectedLen; i++) {
      const u = options.uniformVariates[i];
      if (!Number.isFinite(u) || u < 0 || u >= 1) {
        throw new RangeError(
          `uniformVariates[${i}] must be a finite value in [0, 1), received ${u}`,
        );
      }
      clonedVariates[i] = Math.fround(u) === 1 ? 1 - 2 ** -24 : u;
    }
    variateProvenance = Object.freeze({
      mode: 'caller_explicit' as const,
      samplingSeed: null,
      derivationKey: 'caller_explicit',
      variateDigest: computeExplicitVariateDigest(clonedVariates),
      variates: clonedVariates,
    });
  } else {
    const derived = deriveRefinementUniformVariates({
      version: options?.variateVersion,
      samplingSeed,
      sessionId: session.sessionId,
      branchId: targetBranchId,
      blockId,
      refinementIndex: r,
      blockSize,
      vocabSize,
    });
    variateProvenance = Object.freeze({
      mode: 'derived_deterministic' as const,
      samplingSeed,
      derivationKey: derived.derivationKey,
      variateDigest: derived.variateDigest,
      variates: derived.variates,
    });
  }

  const pendingPass = activeBlock.pendingDenoiserPass;
  const pendingConditioning = activeBlock.pendingConditioning;
  const privateBufs = privatePendingRefinementCache.get(activeBlock);
  const safeLogits = privateBufs ? privateBufs.logits : pendingPass.logits;
  const safeProbs = privateBufs ? privateBufs.probs : pendingPass.probs;

  const unmaskStep = runConfidenceUnmaskStep({
    executedTimestep: pendingPass.tModel ?? undefined,
    xt: activeBlock.currentTokens,
    logits: safeLogits,
    vocabSize,
    maskTokenId: session.model.maskTokenId,
    stepIndex: r,
    stepsPerBlock,
    confidenceThreshold,
    temperature,
    uniformVariates: variateProvenance.variates ?? undefined,
  });

  const samplerPresentation = buildSamplerStepPresentation({
    rawLogits: safeLogits,
    rawProbs: safeProbs,
    unmaskStep,
    vocab: session.model.vocab,
    maskTokenId: session.model.maskTokenId,
    confidenceThreshold,
    temperature,
    absoluteTokenStart: activeBlock.absoluteTokenStart,
  });

  const configAtStep: TwoTowerSessionConfig = Object.freeze({
    ...session.pendingConfig,
    mode: 'mask_diffusion',
    blockSize,
    stepsPerBlock,
    confidenceThreshold,
    temperature,
    samplingSeed,
  });

  const nextTokens = unmaskStep.xtNext;
  const nextLabels = resolveLabelsForTokens(nextTokens, session.model.vocab);
  const pendingEosTokenIds = collectMatchingEosTokens(nextTokens, configAtStep.eosTokenIds);
  return Object.freeze({
    target, sourceRecord, targetBranchId, activeBlock, blockId, r, pendingPass,
    pendingConditioning, unmaskStep, samplerPresentation, variateProvenance,
    configAtStep, nextTokens, nextLabels, pendingEosTokenIds,
  });
}

export function commitTwoTowerRefinementConfidence(
  session: TwoTowerSession,
  options?: CommitTwoTowerRefinementConfidenceOptions,
): TwoTowerSession {
  const {
    target, sourceRecord, targetBranchId, activeBlock, blockId, r,
    unmaskStep, samplerPresentation, variateProvenance,
    configAtStep, nextTokens, nextLabels, pendingEosTokenIds,
  } = planTwoTowerRefinementConfidence(session, options);
  const isComplete = unmaskStep.isBlockComplete;
  const sourceSnapshot = sourceRecord.contextSnapshot;

  const nextStatus: TwoTowerActiveBlockStatus = isComplete
    ? 'completed_uncommitted'
    : 'refining';
  const lifecyclePhase: TwoTowerSessionLifecyclePhase = isComplete
    ? 'completed_uncommitted'
    : 'block_refining';

  const identity = buildRecordIdentity({
    model: session.model,
    sessionId: session.sessionId,
    branchId: targetBranchId,
    parentRecordId: sourceRecord.identity.recordId,
    recordIndex: sourceRecord.identity.recordIndex + 1,
    kind: 'diffusion_confidence_commit',
    sourceCacheDigest: sourceSnapshot.ctxState.stateDigest,
    sourceSnapshotDigest: sourceSnapshot.snapshotDigest,
    resultSnapshot: sourceSnapshot,
    blockId,
    refinementIndex: r,
    absoluteTokenStart: activeBlock.absoluteTokenStart,
    absoluteTokenRange: activeBlock.absoluteTokenRange,
  });

  const pool = getOrCreatePoolForSession(session);
  let confSlot!: RecordCheckpointSlot;
  const nextActiveBlock = buildLazyActiveBlock(
    {
      blockId,
      status: nextStatus,
      blockConfig: activeBlock.blockConfig,
      absoluteTokenStart: activeBlock.absoluteTokenStart,
      absoluteTokenRange: activeBlock.absoluteTokenRange,
      currentTokens: nextTokens,
      currentTokenLabels: nextLabels,
      nMasked: unmaskStep.nMaskedAfter,
      completedRefinements: r + 1,
      pendingRefinementIndex: null,
      latestUnmaskStep: unmaskStep,
      latestSamplerPresentation: samplerPresentation,
      contextCommitted: false as const,
      pendingEosInBlock: pendingEosTokenIds.length > 0,
      pendingEosTokenIds,
      nfe: activeBlock.nfe,
      earlyCompleted: isComplete ? unmaskStep.earlyCompleted : false,
    },
    () => confSlot,
    false,
  );

  const confObj: Record<string, unknown> = {
    kind: 'diffusion_confidence_commit',
    identity,
    configAtStep,
    lifecyclePhase,
    committedPrefixLen: sourceRecord.committedPrefixLen,
    kvCapacity: session.kvCapacity,
    nextBlockId: sourceRecord.nextBlockId,
    activeBlock: nextActiveBlock,
    termination: null,
    blockConfig: activeBlock.blockConfig,
    refinementIndex: r,
    unmaskStep,
    samplerPresentation,
    variateProvenance,
  };
  const confRef = confObj as unknown as TwoTowerSessionDiffusionConfidenceCommitRecord;
  confSlot = {
    pool,
    record: confRef,
    recordId: identity.recordId,
    recordIndex: identity.recordIndex,
    branchId: targetBranchId,
    kind: 'diffusion_confidence_commit',
    parentRecord: sourceRecord,
    snapshotOwnerRecord: getSnapshotOwnerForRecord(sourceRecord),
    blockInitRecord: getBlockInitRecordForRecord(sourceRecord),
    refinementOwnerRecord: sourceRecord,
    expectedSnapshotDigest: sourceSnapshot.snapshotDigest,
    contextOrdinal: getContextOrdinalForRecord(sourceRecord),
    isStrideAnchor: false,
    replayRecipe: Object.freeze({
      kind: 'diffusion_confidence_commit' as const,
      blockId,
      refinementIndex: r,
    }),
    contextSnapshot: null,
    contextExecution: null,
    conditioningBase: null,
    conditioning: null,
    denoiserPass: null,
    contextTracesReleasedOrEvicted: false,
    snapshotLastUsedSeq: 0,
    executionLastUsedSeq: 0,
    condBaseLastUsedSeq: 0,
    denoiserLastUsedSeq: 0,
  };
  const record = attachLazyRecordProperties<TwoTowerSessionDiffusionConfidenceCommitRecord>(
    confObj,
    confSlot,
    { hasContextExecution: false, hasConditioningBase: true, hasDenoiserPass: true },
  );

  return commitAppendedRecord(session, target, record);
}

export function commitTwoTowerActiveBlockToContext(
  session: TwoTowerSession,
  options?: CommitTwoTowerActiveBlockOptions,
): TwoTowerSession {
  const target = prepareMutatingTarget(session);
  const { sourceRecord, targetBranchId } = target;

  if (sourceRecord.termination !== null) {
    throw new RangeError(
      `Cannot commit active diffusion block on terminated branch (reason: ${sourceRecord.termination.reason})`,
    );
  }
  const activeBlock = sourceRecord.activeBlock;
  if (
    activeBlock === null ||
    activeBlock.status !== 'completed_uncommitted' ||
    activeBlock.nMasked !== 0
  ) {
    throw new RangeError(
      `Cannot commit active diffusion block: block must be in "completed_uncommitted" state with 0 masked tokens (current status: ${activeBlock ? activeBlock.status : 'none'})`,
    );
  }

  const vocabSize = session.model.contextModel.config.vocabSize;
  const eosTokenIds =
    options?.eosTokenIds !== undefined
      ? normalizeEosTokenIds(options.eosTokenIds, vocabSize)
      : session.pendingConfig.eosTokenIds;

  const { blockId, blockSize, stepsPerBlock } = activeBlock.blockConfig;
  const configAtStep: TwoTowerSessionConfig = Object.freeze({
    ...session.pendingConfig,
    mode: 'mask_diffusion',
    blockSize,
    stepsPerBlock,
    eosTokenIds,
  });

  const sourceSnapshot = sourceRecord.contextSnapshot;
  const commitExec = commitTwoTowerBlockToContextWithTrace(
    session.model,
    sourceSnapshot,
    activeBlock.currentTokens,
    {
      blockTokenLabels: activeBlock.currentTokenLabels,
      branchId: targetBranchId,
      retainedTraceBays: session.traceRetention.retainedTraceBays,
      maxRetainedTraces: session.traceRetention.maxRetainedTraces,
    },
  );

  const nextSnapshot = commitExec.snapshot;
  const nextP = nextSnapshot.ctxState.processedTokens;
  const eosHits = collectMatchingEosTokens(activeBlock.currentTokens, eosTokenIds);
  const stoppedByEos = blockContainsEos(activeBlock.currentTokens, eosTokenIds);

  let termination: TwoTowerSessionTermination | null = null;
  let lifecyclePhase: TwoTowerSessionLifecyclePhase = 'ready';

  if (stoppedByEos) {
    termination = Object.freeze({
      reason: 'eos' as const,
      mode: 'mask_diffusion' as const,
      committedPrefixLen: nextP,
      blockId,
      triggerTokenIds: eosHits,
    });
    lifecyclePhase = 'eos_terminated';
  } else if (nextP >= session.kvCapacity) {
    termination = Object.freeze({
      reason: 'capacity_exhausted' as const,
      committedPrefixLen: nextP,
      kvCapacity: session.kvCapacity,
    });
    lifecyclePhase = 'capacity_exhausted';
  }

  const identity = buildRecordIdentity({
    model: session.model,
    sessionId: session.sessionId,
    branchId: targetBranchId,
    parentRecordId: sourceRecord.identity.recordId,
    recordIndex: sourceRecord.identity.recordIndex + 1,
    kind: 'diffusion_block_commit',
    sourceCacheDigest: sourceSnapshot.ctxState.stateDigest,
    sourceSnapshotDigest: sourceSnapshot.snapshotDigest,
    resultSnapshot: nextSnapshot,
    blockId,
    refinementIndex: null,
    absoluteTokenStart: activeBlock.absoluteTokenStart,
    absoluteTokenRange: activeBlock.absoluteTokenRange,
  });

  const pool = getOrCreatePoolForSession(session);
  const contextOrdinal = getContextOrdinalForRecord(sourceRecord) + 1;
  const commitObj: Record<string, unknown> = {
    kind: 'diffusion_block_commit',
    identity,
    configAtStep,
    lifecyclePhase,
    committedPrefixLen: nextP,
    kvCapacity: session.kvCapacity,
    nextBlockId: blockId + 1,
    activeBlock: null,
    termination,
    blockConfig: activeBlock.blockConfig,
    committedBlockTokens: activeBlock.currentTokens,
    committedBlockLabels: activeBlock.currentTokenLabels,
    nfe: activeBlock.nfe,
    earlyCompleted: activeBlock.earlyCompleted,
    stoppedByEos,
  };
  const commitRef = commitObj as unknown as TwoTowerSessionDiffusionBlockCommitRecord;
  const nowSeq = pool.nextSeq();
  const commitSlot: RecordCheckpointSlot = {
    pool,
    record: commitRef,
    recordId: identity.recordId,
    recordIndex: identity.recordIndex,
    branchId: targetBranchId,
    kind: 'diffusion_block_commit',
    parentRecord: sourceRecord,
    snapshotOwnerRecord: commitRef,
    blockInitRecord: null,
    refinementOwnerRecord: null,
    expectedSnapshotDigest: nextSnapshot.snapshotDigest,
    contextOrdinal,
    isStrideAnchor: contextOrdinal % pool.checkpointStride === 0,
    replayRecipe: Object.freeze({
      kind: 'diffusion_block_commit' as const,
      blockId,
      committedBlockTokens: activeBlock.currentTokens,
      committedBlockLabels: activeBlock.currentTokenLabels,
    }),
    contextSnapshot: nextSnapshot,
    contextExecution: commitExec,
    conditioningBase: null,
    conditioning: null,
    denoiserPass: null,
    contextTracesReleasedOrEvicted: false,
    snapshotLastUsedSeq: nowSeq,
    executionLastUsedSeq: nowSeq,
    condBaseLastUsedSeq: 0,
    denoiserLastUsedSeq: 0,
  };
  const record = attachLazyRecordProperties<TwoTowerSessionDiffusionBlockCommitRecord>(
    commitObj,
    commitSlot,
    { hasContextExecution: true, hasConditioningBase: false, hasDenoiserPass: false },
  );

  return commitAppendedRecord(session, target, record);
}

/**
 * Execute the single next legal transition determined by `session.pendingConfig.mode` and the
 * active record's `lifecyclePhase`.
 */
export function stepTwoTowerSessionNext(session: TwoTowerSession): TwoTowerSession {
  const caps = getSessionCapabilities(session);
  switch (caps.nextTransitionKind) {
    case 'ar_step':
      return stepTwoTowerSessionAr(session);
    case 'mock_ar_step':
      return stepTwoTowerSessionMockAr(session);
    case 'diffusion_block_init':
      return initTwoTowerDiffusionBlock(session);
    case 'diffusion_refinement':
      return runTwoTowerDiffusionRefinement(session);
    case 'diffusion_confidence_commit':
      return commitTwoTowerRefinementConfidence(session);
    case 'diffusion_block_commit':
      return commitTwoTowerActiveBlockToContext(session);
    default: {
      if (caps.isTerminated) {
        throw new RangeError(
          `Cannot advance terminated session (reason: ${caps.terminationReason})`,
        );
      }
      if (!caps.isAtBranchTail && session.bounds.maxBranches < 2) {
        throw new RangeError(
          `Cannot step from rewound cursor when maxBranches is ${session.bounds.maxBranches}`,
        );
      }
      throw new RangeError(
        `No legal next transition for mode "${session.pendingConfig.mode}" in lifecyclePhase "${caps.lifecyclePhase}" (remainingKvCapacity=${caps.remainingKvCapacity}, pendingBlockSize=${caps.pendingBlockSize})`,
      );
    }
  }
}

// ============================================================================
// NAVIGATION, BRANCHING & TRACE PRUNING
// ============================================================================

export function navigateTwoTowerSession(
  session: TwoTowerSession,
  cursorIndex: number,
): TwoTowerSession {
  const branch = getActiveBranch(session);
  if (!Number.isInteger(cursorIndex) || cursorIndex < 0 || cursorIndex >= branch.records.length) {
    throw new RangeError(
      `cursorIndex (${cursorIndex}) out of bounds [0..${branch.records.length - 1}] for branch "${branch.branchId}"`,
    );
  }
  const nextSeq = session.mutationSeq + 1;
  const updatedBranch: TwoTowerSessionBranch = Object.freeze({
    ...branch,
    cursorIndex,
    lastActiveSeq: nextSeq,
  });
  const nextBranches = Object.freeze(
    session.branches.map((b) => (b.branchId === branch.branchId ? updatedBranch : b)),
  );
  const nextSession: TwoTowerSession = Object.freeze({
    ...session,
    branches: nextBranches,
    mutationSeq: nextSeq,
  });
  const pool = getOrCreatePoolForSession(session);
  sessionPools.set(nextSession, pool);
  pool.setActiveState(updatedBranch.records[cursorIndex], nextBranches);
  return nextSession;
}

export function navigateTwoTowerSessionBack(session: TwoTowerSession): TwoTowerSession {
  const branch = getActiveBranch(session);
  if (branch.cursorIndex <= 0) {
    throw new RangeError(
      `Cannot navigate back from cursorIndex 0 on branch "${branch.branchId}"`,
    );
  }
  return navigateTwoTowerSession(session, branch.cursorIndex - 1);
}

export function navigateTwoTowerSessionForward(session: TwoTowerSession): TwoTowerSession {
  const branch = getActiveBranch(session);
  if (branch.cursorIndex >= branch.records.length - 1) {
    throw new RangeError(
      `Cannot navigate forward past tail cursorIndex ${branch.cursorIndex} on branch "${branch.branchId}"`,
    );
  }
  return navigateTwoTowerSession(session, branch.cursorIndex + 1);
}

export function forkTwoTowerSessionBranch(
  session: TwoTowerSession,
  options?: ForkTwoTowerSessionBranchOptions,
): TwoTowerSession {
  if (session.bounds.maxBranches < 2) {
    throw new RangeError(
      `Cannot fork branch: maxBranches (${session.bounds.maxBranches}) must be >= 2`,
    );
  }
  const sourceBranch = getActiveBranch(session);
  const fromCursorIndex = options?.fromCursorIndex ?? sourceBranch.cursorIndex;
  if (
    !Number.isInteger(fromCursorIndex) ||
    fromCursorIndex < 0 ||
    fromCursorIndex >= sourceBranch.records.length
  ) {
    throw new RangeError(
      `fromCursorIndex (${fromCursorIndex}) out of bounds [0..${sourceBranch.records.length - 1}]`,
    );
  }

  const vocabSize = session.model.contextModel.config.vocabSize;
  const nextPendingConfig =
    options?.configPatch !== undefined
      ? validateAndMergeConfig(session.pendingConfig, options.configPatch, vocabSize)
      : session.pendingConfig;

  const ordinal = session.nextBranchOrdinal;
  const newBranchId = `branch-${ordinal}`;
  const forkRecord = sourceBranch.records[fromCursorIndex];
  const nextSeq = session.mutationSeq + 1;
  const switchToNewBranch = options?.switchToNewBranch !== false;

  const newBranch: TwoTowerSessionBranch = Object.freeze({
    branchId: newBranchId,
    label: options?.label ?? `Branch ${ordinal}`,
    parentBranchId: sourceBranch.branchId,
    forkPointRecordId: forkRecord.identity.recordId,
    forkPointRecordIndex: forkRecord.identity.recordIndex,
    forkPointIndex: fromCursorIndex,
    createdAtSeq: nextSeq,
    lastActiveSeq: nextSeq,
    records: Object.freeze(sourceBranch.records.slice(0, fromCursorIndex + 1)),
    cursorIndex: fromCursorIndex,
  });

  const nextActiveBranchId = switchToNewBranch ? newBranchId : session.activeBranchId;
  const boundedBranches = enforceSessionBounds({
    branches: [...session.branches, newBranch],
    activeBranchId: nextActiveBranchId,
    protectedBranchIds: new Set([newBranchId, sourceBranch.branchId]),
    bounds: session.bounds,
  });

  const nextSession: TwoTowerSession = Object.freeze({
    ...session,
    pendingConfig: nextPendingConfig,
    branches: boundedBranches,
    activeBranchId: nextActiveBranchId,
    nextBranchOrdinal: ordinal + 1,
    mutationSeq: nextSeq,
  });
  const pool = getOrCreatePoolForSession(session);
  sessionPools.set(nextSession, pool);
  const activeNextBranch = boundedBranches.find((b) => b.branchId === nextActiveBranchId);
  if (activeNextBranch) {
    pool.setActiveState(activeNextBranch.records[activeNextBranch.cursorIndex], boundedBranches);
  }
  return nextSession;
}

export function switchTwoTowerSessionBranch(
  session: TwoTowerSession,
  branchId: string,
): TwoTowerSession {
  const target = session.branches.find((b) => b.branchId === branchId);
  if (!target) {
    throw new RangeError(`Cannot switch to unknown branch "${branchId}"`);
  }
  const nextSeq = session.mutationSeq + 1;
  const nextBranches = Object.freeze(
    session.branches.map((b) =>
      b.branchId === branchId ? Object.freeze({ ...b, lastActiveSeq: nextSeq }) : b,
    ),
  );
  const nextSession: TwoTowerSession = Object.freeze({
    ...session,
    branches: nextBranches,
    activeBranchId: branchId,
    mutationSeq: nextSeq,
  });
  const pool = getOrCreatePoolForSession(session);
  sessionPools.set(nextSession, pool);
  pool.setActiveState(target.records[target.cursorIndex], nextBranches);
  return nextSession;
}

export function deleteTwoTowerSessionBranch(
  session: TwoTowerSession,
  branchId: string,
): TwoTowerSession {
  const exists = session.branches.some((b) => b.branchId === branchId);
  if (!exists) {
    throw new RangeError(`Cannot delete unknown branch "${branchId}"`);
  }
  if (branchId === session.activeBranchId) {
    throw new RangeError(`Cannot delete active branch "${branchId}" (switch branches first)`);
  }
  if (session.branches.length <= 1) {
    throw new RangeError('Cannot delete the only remaining branch in a session');
  }
  const nextBranches = Object.freeze(session.branches.filter((b) => b.branchId !== branchId));
  const nextSession: TwoTowerSession = Object.freeze({
    ...session,
    branches: nextBranches,
    mutationSeq: session.mutationSeq + 1,
  });
  const pool = getOrCreatePoolForSession(session);
  sessionPools.set(nextSession, pool);
  pool.setActiveState(getActiveRecord(nextSession), nextBranches);
  return nextSession;
}

/**
 * Release eager and LRU-cached per-bay simulator traces on all non-active historical records
 * across all branches while preserving 0-ULP deterministic lazy reconstruction on demand.
 */
export function pruneInactiveSessionTraces(session: TwoTowerSession): TwoTowerSession {
  const activeRecord = getActiveRecord(session);
  releaseTracesExceptActive(session.branches, activeRecord);
  const nextSession: TwoTowerSession = Object.freeze({
    ...session,
    mutationSeq: session.mutationSeq + 1,
  });
  const pool = getOrCreatePoolForSession(session);
  sessionPools.set(nextSession, pool);
  pool.setActiveState(activeRecord, session.branches);
  return nextSession;
}

// ============================================================================
// EXACT DEDUPLICATED MEMORY ACCOUNTING (`Set<ArrayBufferLike>`)
// ============================================================================

function addUniqueBufferBytes(
  seen: Set<ArrayBufferLike>,
  arr: ArrayBufferView | null | undefined,
): number {
  if (!arr || seen.has(arr.buffer)) return 0;
  seen.add(arr.buffer);
  return arr.buffer.byteLength;
}

export function measureTwoTowerSessionRetainedBytes(
  session: TwoTowerSession,
): TwoTowerSessionMemoryBreakdown {
  const uniqueRecords = new Set<TwoTowerSessionRecord>();
  const uniqueContextSnapshots = new Set<TwoTowerContextSnapshot>();
  const uniqueBlockBases = new Set<TwoTowerBlockConditioningBase>();
  const uniqueConditionings = new Set<TwoTowerContextConditioningState>();
  const uniqueContextExecutions = new Set<TwoTowerContextExecutionResult>();
  const uniqueDenoiserPasses = new Set<TwoTowerDenoiserPassResult>();
  const denoiserPassConditionings = new Map<
    TwoTowerDenoiserPassResult,
    TwoTowerContextConditioningState
  >();

  for (let i = 0; i < session.branches.length; i++) {
    const recs = session.branches[i].records;
    for (let j = 0; j < recs.length; j++) {
      const rec = recs[j];
      if (uniqueRecords.has(rec)) continue;
      uniqueRecords.add(rec);
      const sl = recordSlots.get(rec);
      if (sl) {
        // Inspect ONLY currently resident slot payloads (never trigger lazy checkpoint replay!)
        const snapOwner = recordSlots.get(sl.snapshotOwnerRecord) ?? sl;
        if (snapOwner.contextSnapshot !== null) {
          uniqueContextSnapshots.add(snapOwner.contextSnapshot);
        }
        if (sl.contextExecution !== null) {
          uniqueContextExecutions.add(sl.contextExecution);
        }
        const denOwner = sl.refinementOwnerRecord
          ? recordSlots.get(sl.refinementOwnerRecord) ?? sl
          : sl;
        if (denOwner.conditioning !== null) {
          uniqueConditionings.add(denOwner.conditioning);
        }
        if (denOwner.denoiserPass !== null) {
          uniqueDenoiserPasses.add(denOwner.denoiserPass);
          if (denOwner.conditioning !== null) {
            denoiserPassConditionings.set(denOwner.denoiserPass, denOwner.conditioning);
          }
        }
        if (rec.activeBlock !== null) {
          const bInit = sl.blockInitRecord ? recordSlots.get(sl.blockInitRecord) ?? sl : sl;
          if (bInit.conditioningBase !== null) {
            uniqueBlockBases.add(bInit.conditioningBase);
            uniqueConditionings.add(bInit.conditioningBase.baseConditioning);
          }
        }
      } else {
        uniqueContextSnapshots.add(rec.contextSnapshot);
        if (rec.contextExecution !== null) {
          uniqueContextExecutions.add(rec.contextExecution);
        }
        if (rec.conditioning !== null) {
          uniqueConditionings.add(rec.conditioning);
        }
        if (rec.denoiserPass !== null) {
          uniqueDenoiserPasses.add(rec.denoiserPass);
          if (rec.conditioning !== null) {
            denoiserPassConditionings.set(rec.denoiserPass, rec.conditioning);
          }
        }
        if (rec.activeBlock !== null) {
          uniqueBlockBases.add(rec.activeBlock.conditioningBase);
          uniqueConditionings.add(rec.activeBlock.conditioningBase.baseConditioning);
        }
      }
    }
  }

  const seen = new Set<ArrayBufferLike>();

  // 1. Persistent Context snapshots
  let contextSnapshotBytes = 0;
  for (const snap of uniqueContextSnapshots) {
    contextSnapshotBytes += addUniqueBufferBytes(seen, snap.ctxState.prefixTokenIds);
    for (const m of snap.ctxState.mambaStates.values()) {
      contextSnapshotBytes +=
        addUniqueBufferBytes(seen, m.convState) + addUniqueBufferBytes(seen, m.ssmState);
    }
    for (const g of snap.ctxState.gqaCaches.values()) {
      contextSnapshotBytes +=
        addUniqueBufferBytes(seen, g.K) + addUniqueBufferBytes(seen, g.V);
    }
    for (const m of snap.mambaS2.values()) {
      contextSnapshotBytes +=
        addUniqueBufferBytes(seen, m.convState) + addUniqueBufferBytes(seen, m.ssmState);
    }
    contextSnapshotBytes +=
      addUniqueBufferBytes(seen, snap.arLogits) + addUniqueBufferBytes(seen, snap.arProbs);
  }

  // 2. Cross-tower read-only conditioning buffers (deduplicated across refinement views)
  let blockConditioningBytes = 0;
  for (const cond of uniqueConditionings) {
    for (const m of cond.mambaSeedStates.values()) {
      blockConditioningBytes +=
        addUniqueBufferBytes(seen, m.convState) + addUniqueBufferBytes(seen, m.ssmState);
    }
    for (const g of cond.gqaPrefixCaches.values()) {
      blockConditioningBytes +=
        addUniqueBufferBytes(seen, g.K) + addUniqueBufferBytes(seen, g.V);
    }
  }

  // 3. Context Tower segment trace handles (private clones + retained bay traces)
  let contextTraceBytes = 0;
  for (const exec of uniqueContextExecutions) {
    contextTraceBytes += exec.retainedTypedArrayBytes();
  }

  // 4. Denoiser Tower pass handles (deduplicating execution.ts's shared private conditioning clone
  //    across refinements that share the exact same gqaPrefixCaches Map identity)
  let denoiserTraceBytes = 0;
  const seenPrivateCondMapKeys = new Set<object>();
  for (const pass of uniqueDenoiserPasses) {
    let passBytes = pass.retainedTypedArrayBytes();
    const cond = denoiserPassConditionings.get(pass);
    if (cond !== undefined) {
      if (seenPrivateCondMapKeys.has(cond.gqaPrefixCaches)) {
        passBytes = Math.max(0, passBytes - measureConditioningTypedArrayBytes(cond));
      } else {
        seenPrivateCondMapKeys.add(cond.gqaPrefixCaches);
      }
    }
    denoiserTraceBytes += passBytes;
  }

  // 5. Sampler, variate provenance, and AR/Mock-AR selection buffers
  let samplerAndSelectionBytes = 0;
  for (const rec of uniqueRecords) {
    if (rec.kind === 'ar_step' || rec.kind === 'mock_ar_step') {
      samplerAndSelectionBytes +=
        addUniqueBufferBytes(seen, rec.selectionLogits) +
        addUniqueBufferBytes(seen, rec.selectionProbs);
    } else if (rec.kind === 'diffusion_confidence_commit') {
      samplerAndSelectionBytes +=
        addUniqueBufferBytes(seen, rec.unmaskStep.confidence) +
        addUniqueBufferBytes(seen, rec.unmaskStep.logXTheta) +
        addUniqueBufferBytes(seen, rec.unmaskStep.unscaledProbs) +
        addUniqueBufferBytes(seen, rec.variateProvenance.variates);
    }
    if (rec.activeBlock !== null) {
      const priv = privatePendingRefinementCache.get(rec.activeBlock);
      if (priv) {
        samplerAndSelectionBytes +=
          addUniqueBufferBytes(seen, priv.logits) + addUniqueBufferBytes(seen, priv.probs);
      }
    }
  }

  const totalRetainedBytes =
    contextSnapshotBytes +
    blockConditioningBytes +
    contextTraceBytes +
    denoiserTraceBytes +
    samplerAndSelectionBytes;
  const sharedModelWeightBytes = session.model.retainedWeightBytes();

  return Object.freeze({
    totalRetainedBytes,
    contextSnapshotBytes,
    blockConditioningBytes,
    contextTraceBytes,
    denoiserTraceBytes,
    samplerAndSelectionBytes,
    sharedModelWeightBytes,
    totalIncludingModelWeightsBytes: totalRetainedBytes + sharedModelWeightBytes,
    uniqueRecordCount: uniqueRecords.size,
    branchCount: session.branches.length,
    uniqueContextSnapshotCount: uniqueContextSnapshots.size,
    uniqueBlockConditioningCount: uniqueBlockBases.size,
  });
}

/** Session objects are immutable, but the lazy trace stores they own can change in place. */
export function sessionTraceRevision(session: TwoTowerSession): number {
  let revision = 0;
  const pool = sessionPools.get(session);
  if (pool) {
    revision += pool.getRevisionCount();
  }
  for (const branch of session.branches) {
    for (const record of branch.records) {
      const sl = recordSlots.get(record);
      if (sl) {
        if (sl.contextExecution) {
          for (const segment of sl.contextExecution.segments) revision += segment.retentionRevision();
        }
        const denOwner = sl.refinementOwnerRecord
          ? recordSlots.get(sl.refinementOwnerRecord) ?? sl
          : sl;
        revision += denOwner.denoiserPass?.retentionRevision() ?? 0;
      } else {
        if (record.contextExecution) {
          for (const segment of record.contextExecution.segments) revision += segment.retentionRevision();
        }
        revision += record.denoiserPass?.retentionRevision() ?? 0;
      }
    }
  }
  return revision;
}
