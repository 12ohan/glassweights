/**
 * Mode C — Self-Speculative Decoding (`III-A === III-B` vs. HF Eager, Pass-1 Q/V LoRA + Draft Head,
 * Exact `+a / (L' - a)` Greedy Verification & `A-54` `< 1 ms` Mismatch Scissor)
 * (`src/sigma/modeC.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§5.2, §5.7, §6.1, §8.2, §10.2).
 *
 * Binding architectural invariants:
 *   - 100% clean-room pure TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 *   - 1-step continuous draft at `gamma_1` from `z_1 ~ N(0, I)` (`FP64` CRN PRNG), `e_fb = 0`, `w = 1`, `tau = 1`,
 *     with default-ON `FP32` `Op-LogitPost` active upstream of `argmax`.
 *   - Pass-1-only Q/V LoRA (`r = 2` mini / `128` prod) + dedicated `wOut2Draft` (`paper_lora`) strictly enabled
 *     ONLY on the `L'` noisy draft rows — strictly OFF on Schedule `III-A` Row 0, Schedule `III-B` Call 0,
 *     Pass-2 causal verify, and HF eager bonus commit (`S15`).
 *   - Schedule `III-A` (2 calls, lazy `k_pend = 1`, fused `1 + L'` `M_III_A` + `L'` `M1` verify) matches
 *     Schedule `III-B` (3 calls, decoupled Call 0 `M1` + Call 1 `M2` + Call 2 `M1` verify) bit-for-bit (`0 ULP`)
 *     on `row0Logits`, `draftTokenIds`, `verifyLogits`, `vStarLogits`, accepted count `a`, `bonusTokenId`,
 *     final KV cache, active rows `2 * L' + 1`, and attention pairs `(2 * L' + 1) * T_curr + (3 * L'^2 + L') / 2`.
 *   - HF Eager (`hf_eager`, `k_pend = 0`) eagerly commits `bonusTokenId` in a separate 3rd `_encode_clean(bonus)`
 *     call immediately after verify (`S11`).
 *   - Exact greedy verification retains strictly `+a` accepted draft KV slots (beyond materialized `y_bonus`)
 *     and EVICTS `L' - a` rejected draft KV slots — NEVER `+(a + 1)`!
 *   - On `a = 0`, `bonusTokenId = v_star[0]` originates from Row 0 (`row0Logits`), advancing generation by `+1`
 *     token (`mu = a + 1 = 1`, `AL = a = 0`) via the `$a = 0$` bonus-origin wire.
 *   - Layer-`N_L` is strictly LIVE on Row 0 (`pass1Row0LayerNlLive === true`); optional `zeroOutRow0LayerNLTest`
 *     hook proves Row 0 CANNOT be pruned because `ar_head(h_row0^(N_L))` collapses to exact all-zero logits.
 */

import {
  buildSigmaAttentionMask,
  computeModeCPairParity,
  type SigmaModeCPairParityResult,
} from './attention';
import {
  appendKvCacheSlab,
  cloneKvCacheSlab,
  publishSigmaKv,
  assembleLayer0Continuous,
  embedCleanTokens,
  encodeCleanTokensToKvCache,
  runBackboneForward,
  truncateKvCacheSlab,
  type SigmaBackboneForwardResult,
} from './forward';
import {
  createSigmaPrng,
  deriveSigmaSeed,
} from './prng';
import {
  computeHeadLogitsFp32,
  denseReadoutFp64Acc,
  type SigmaDenseReadoutResult,
} from './readout';
import {
  alphaFromGammaFp64,
  sigmaFromGammaFp64,
} from './schedule';
import {
  createExecutionCoord,
  decodeSigmaToken,
  SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  SIGMA_MINI_CONFIGS,
  SIGMA_MINI_VOCAB,
  SIGMA_PROD_CONFIGS,
} from './spec';
import type {
  SigmaCancellationToken,
  SigmaExecutionCoord,
  SigmaExecutionPolicy,
  SigmaKvCacheSlab,
  SigmaKvHistBytes,
  SigmaMaskKind,
  SigmaModeCRoundResult,
  SigmaModeCScissorResult,
  SigmaModelScale,
  SigmaPrng,
  SigmaRopeTables,
  SigmaWeights,
  SigmaZeroOutPrunedRowMask,
} from './types';

// ============================================================================
// EXPORTED TYPES & INTERFACES
// ============================================================================

export type SigmaModeCSchedule = 'III-A' | 'III-B' | 'hf_eager';
export type SigmaModeCDrafterMode = 'paper_lora' | 'hf_zero_lora';

/** Per-slot status produced by `A-54` Mode C scissor evaluation (`length === L'`). */
export type SigmaModeCSlotStatus =
  | 'accepted'
  | 'first_mismatch'
  | 'evicted_after_mismatch';

/** Telemetry for an individual backbone call inside a Mode C round. */
export interface SigmaModeCCallTelemetry {
  readonly callIndex: number;
  readonly role:
    | 'iii_a_fused_bonus_and_draft'
    | 'iii_b_commit_pending_bonus'
    | 'draft_m2'
    | 'verify_m1'
    | 'hf_eager_commit_bonus';
  readonly maskKind: SigmaMaskKind;
  readonly cachedPrefixLen: number;
  readonly activeRows: number;
  readonly allowedPairs: number;
  readonly drafterLoraActive: boolean;
  readonly row0LayerNlLive: boolean;
}

/** Explicit Paper-Optimal vs. Shipped-HF behavioral divergence metadata (`S11`, `S13`, `S15`, `S27`). */
export interface SigmaModeCDivergenceMetadata {
  readonly scheduleLedgerId: 'S11';
  readonly drafterLedgerId: 'S15';
  readonly readoutBypassLedgerId: 'S13';
  readonly scheduleParityLedgerId: 'S27';
  readonly scheduleMode:
    | 'paper_lazy_fused_III_A'
    | 'paper_lazy_decoupled_III_B'
    | 'hf_eager_commit_bonus';
  readonly drafterPolicy:
    | 'paper_pass1_qv_lora_plus_draft_head'
    | 'hf_zero_lora_diffusion_head';
  readonly eagerBonusCommitted: boolean;
  readonly lazyPendingBonusShuttle: boolean;
  readonly draftHeadName: 'wOut2Draft' | 'diffusionHead';
  readonly pass1LoraActive: boolean;
  readonly pass2VerifyLoraActive: false;
  readonly row0LoraActive: false;
  readonly draftTerminalMapBypassed: boolean;
  readonly preRoundIncomingBonusFlushed: boolean;
  readonly badge: string;
  readonly notes: string;
}

/** Minimal cached input accepted by pure `< 1 ms` `evaluateModeCScissor` (`A-54`). */
export interface SigmaModeCScissorInput {
  /** Cached AR verifier logits `[L' + 1, V]` = `[row0Logits, ...verifyLogits]`. */
  readonly vStarLogits: Float32Array;
  /** Drafted token IDs from Pass 1 (`[L']`). */
  readonly draftTokenIds: Int32Array | readonly number[];
  /** Optional explicit block size `L'` (inferred from `draftTokenIds.length` when omitted). */
  readonly blockSize?: number;
  /** Optional explicit vocab size `V` (inferred from `vStarLogits.length / (L' + 1)` when omitted). */
  readonly vocabSize?: number;
}

/**
 * Extended `A-54` scissor result strictly satisfying `SigmaModeCScissorResult` from `src/sigma/types.ts`
 * while exposing per-slot status (`accepted | first_mismatch | evicted_after_mismatch`),
 * `AL = a`, `mu = a + 1`, and the `$a = 0$` bonus-origin wire indicator.
 */
export interface SigmaModeCScissorResultEx extends SigmaModeCScissorResult {
  /** Alias of `acceptedCount` (`a in 0..L'`). */
  readonly acceptedLen: number;
  /** Alias of `evictedCount` (`L' - a`). */
  readonly evictedLen: number;
  /** Alias of `acceptanceLength` (`AL = a = mu - 1`). */
  readonly alMetric: number;
  /** Alias of `tokensPerRound` (`mu = a + 1`). */
  readonly stepGainMu: number;
  /** True iff `a === 0` (`bonusTokenId` originates from Row 0 `row0Logits`, advancing +1 token with 0 accepted drafts). */
  readonly zeroAcceptBonusWireActive: boolean;
  /** Source of `bonusTokenId`: `'row0'` when `a === 0`, `'verify_row'` when `a >= 1`. */
  readonly bonusOrigin: 'row0' | 'verify_row';
  /** 0-indexed row inside `verifyLogits` (`a - 1`) when `a >= 1`, or `null` when `a === 0`. */
  readonly bonusSourceVerifyRow: number | null;
  /** Per-slot scissor status (`length === L'`): `'accepted' | 'first_mismatch' | 'evicted_after_mismatch'`. */
  readonly slotStatuses: readonly SigmaModeCSlotStatus[];
  /** Natural (unforced) per-slot greedy equality `draftTokenIds[j] === v_star[j]` (`length === L'`). */
  readonly naturalSlotMatched: readonly boolean[];
  /** Natural (unforced) longest greedy accepted prefix length `a_nat in 0..L'`. */
  readonly naturalAcceptedLen: number;
  /** True iff evaluated at an explicit `forcedMismatchIndex !== null`. */
  readonly isForcedScissor: boolean;
  /** Explicit scissor index in `0..L'`, or `null` for natural greedy verification. */
  readonly forcedMismatchIndex: number | null;
  /** Ordered emitted tokens for this round: `[...acceptedTokenIds, bonusTokenId]` (`length === a + 1`). */
  readonly emittedTokenIds: Int32Array;
  /** Exact softmax probability of `bonusTokenId` under `vStarLogits[a]`. */
  readonly bonusTokenProb: number;
  /** Decoded miniature vocabulary label for `bonusTokenId`. */
  readonly bonusTokenText: string;
}

export interface SigmaModeCRoundOptions {
  readonly weights: SigmaWeights;
  readonly kvCache: SigmaKvCacheSlab;
  /** Execution policy (defaults to `SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL`). */
  readonly policy?: SigmaExecutionPolicy;
  /** Explicit schedule override (`'III-A' | 'III-B' | 'hf_eager'`; defaults to `policy.modeCSchedule`). */
  readonly schedule?: SigmaModeCSchedule;
  /** Explicit drafter override (`'paper_lora' | 'hf_zero_lora'`; defaults to `policy.modeCDrafter`). */
  readonly drafterMode?: SigmaModeCDrafterMode;
  /**
   * Incoming pending bonus token ID:
   * - `null` (or omitted): Round 1 (or steady-state `hf_eager` round where prior bonus is already in `kvCache`).
   * - `number`: Round `nu > 1` with unmaterialized pending bonus token (`k_pend = 1` in `III-A` / `III-B`).
   */
  readonly pendingBonusTokenId?: number | null;
  /**
   * Optional cached Stream-1 `ar_head` logits `[V]` from the last materialized clean token
   * (used when `pendingBonusTokenId == null`). When omitted on Round 1 with `kvCache.materializedLen >= 1`,
   * exact `row0Logits` is reconstructed from `kvCache.tokenIds[T_curr - 1]` against `kvCache[0..T_curr-2]`
   * without mutating `kvCache`.
   */
  readonly prefixLastLogits?: Float32Array | null;
  /** Draft block length `L'` (defaults to `weights.config.blockSize = 8`). */
  readonly blockSize?: number;
  /** Round index (`>= 0`; defaults to `1` when `pendingBonusTokenId == null`, else `2`). */
  readonly roundIndex?: number;
  /** Optional explicit log-NSR `gamma_1` override (defaults to `gammaBounds[1]` / `weights.gammaBounds[1]`). */
  readonly gamma1?: number;
  /** Optional explicit `[gamma_0, gamma_1]` override (defaults to `weights.gammaBounds`). */
  readonly gammaBounds?: readonly [number, number];
  /** Override `Op-LogitPost` toggle (`false` = active upstream of `argmax`; defaults to `policy.disableOutputPrior`). */
  readonly disableOutputPrior?: boolean;
  /** Override terminal MAP bypass on Pass-1 draft readout (`true` = skip softmax/pE; defaults to `policy.terminalMapBypass`). */
  readonly terminalMapBypass?: boolean;
  /** Deterministic seed for `FP64` CRN `z_1 ~ N(0, I)` when `draftNoiseZ1` and `prng` are omitted. */
  readonly seed?: number;
  /** Deterministic `SigmaPrng` for `FP64` CRN `z_1 ~ N(0, I)` when `draftNoiseZ1` is omitted. */
  readonly prng?: SigmaPrng;
  /** Optional explicit `FP64` CRN noise tensor `z_1 ~ N(0, I)`: `[L', d_e]` (cloned, never mutated). */
  readonly draftNoiseZ1?: Float64Array | Float32Array;
  /**
   * Optional `A-25` Live Layer-`N_L` Zero-Out Ablation hook on Row 0:
   * zeroes Ops 4–10 on Row 0 at physical layer `N_L`, proving Row 0 CANNOT be pruned
   * because `ar_head(h_row0^(N_L))` collapses to exact all-zero logits (`row0LogitsMaxAbs === 0`).
   */
  readonly zeroOutRow0LayerNLTest?: boolean;
  /** Optional custom DeepSeek-V3 YaRN RoPE tables. */
  readonly ropeTables?: SigmaRopeTables;
  /** Cooperative layer chunk size (defaults to `weights.config.cooperativeChunkLayers = 4`). */
  readonly chunkSize?: number;
  /** Optional query head index (`0..H_q-1`) to capture on Pass 1 (fused/draft). */
  readonly captureHeadIndex?: number;
  /** Optional 1-indexed physical layer (`1..N_L`) for attention capture. */
  readonly captureLayerIndex?: number;
  /** Monotonic request generation ID for cooperative cancellation tracking. */
  readonly requestGenId?: number;
  /** Optional cooperative cancellation token. */
  readonly cancellation?: SigmaCancellationToken;
}

/**
 * Extended Mode C round result strictly satisfying `SigmaModeCRoundResult` from `src/sigma/types.ts`
 * plus cached `vStarLogits`, `row0Logits`, prompt-specified metric aliases, exact pair-parity proof,
 * and Paper-vs.-HF divergence metadata.
 */
export interface SigmaModeCRoundResultEx extends SigmaModeCRoundResult {
  /** Exact `FP64` log-NSR `gamma_1` used for the 1-step continuous draft. */
  readonly gamma1: number;
  /** Stream-1 `ar_head` logits `[V]` verifying `draftTokenIds[0]` (and originating `bonusTokenId` when `a === 0`). */
  readonly row0Logits: Float32Array;
  /** Cached AR verifier logits `[L' + 1, V]` = `[row0Logits, ...verifyLogits]` for `< 1 ms` `A-54` scissor drag. */
  readonly vStarLogits: Float32Array;
  /** Exact verifier greedy targets `[L' + 1]` where `vStarTokenIds[j] = argmax(vStarLogits[j])`. */
  readonly vStarTokenIds: Int32Array;
  /** Detailed `A-54` scissor result (narrowed subtype of `SigmaModeCScissorResult`). */
  readonly scissor: SigmaModeCScissorResultEx;
  /** Detailed Pass-1 draft readout (narrowed subtype of `SigmaReadoutResult`). */
  readonly draftReadout: SigmaDenseReadoutResult;
  /** Next bonus token ID `v_star[a]` (from Row 0 when `a === 0`, from `verifyLogits[a - 1]` when `a >= 1`). */
  readonly bonusTokenId: number;
  /** Accepted draft prefix length `a in 0..L'`. */
  readonly acceptedLen: number;
  /** Evicted trailing draft count `L' - a`. */
  readonly evictedLen: number;
  /** Step gain `mu = a + 1` (emitted tokens per round = `a` drafts + `1` bonus). */
  readonly stepGainMu: number;
  /** Acceptance length metric `AL = a = mu - 1`. */
  readonly alMetric: number;
  /** True iff `a === 0` (`bonusTokenId = v_star[0]` via Row-0 bonus-origin wire). */
  readonly zeroAcceptBonusWireActive: boolean;
  /** Alias of `totalActiveRows` (`2 * L' + 1` on Round `nu > 1` and `hf_eager`; `2 * L'` on lazy Round 1). */
  readonly activeRows: number;
  /** Alias of `totalAttentionPairs`. */
  readonly attentionPairs: number;
  /** Alias of `forwardCallCount` (`2` for `III-A` & lazy Round-1 `III-B`; `3` for Round-`nu>1` `III-B` & `hf_eager`). */
  readonly callCount: 2 | 3;
  /** Materialized KV prefix length before this round (`T_hist`). */
  readonly tHist: number;
  /** Logical committed length before verifying drafts (`T_curr = T_hist + kPendIn`). */
  readonly tCurr: number;
  /** Vocabulary size `V`. */
  readonly vocabSize: number;
  /** Frozen 9-axis execution coordinate (`Audit §5.5`). */
  readonly coord: SigmaExecutionCoord;
  /**
   * Cached Stream-1 `ar_head` logits `[V]` from Call 3 `_encode_clean(bonusTokenId)` in `hf_eager`
   * (ready to feed into the next `hf_eager` round); `null` for lazy `III-A` / `III-B`.
   */
  readonly nextPrefixLastLogits: Float32Array | null;
  /** True iff `opts.zeroOutRow0LayerNLTest === true` was exercised. */
  readonly row0LayerNlPrunedTestActive: boolean;
  /** Exact `max_v |row0Logits[v]|` (`0.0` when `zeroOutRow0LayerNLTest === true`, proving Row 0 corruption!). */
  readonly row0LogitsMaxAbs: number;
  /** Analytical `III-A === III-B` pair-parity proof (`null` if `tCurr < 1`). */
  readonly pairParity: SigmaModeCPairParityResult | null;
  /** Per-call telemetry breakdown (`length === callCount`). */
  readonly callBreakdown: readonly SigmaModeCCallTelemetry[];
  /** Optional pre-round incoming bonus flush call when `hf_eager` received a non-null `pendingBonusTokenId`. */
  readonly preRoundFlushCall: SigmaModeCCallTelemetry | null;
  /** Explicit Paper-vs.-HF divergence metadata (`S11`, `S13`, `S15`, `S27`). */
  readonly divergence: SigmaModeCDivergenceMetadata;
  /** Updated persistent KV cache slab (same instance mutated in place). */
  readonly kvCache: SigmaKvCacheSlab;
}

export interface SigmaModeCPrefillOptions {
  readonly policy?: SigmaExecutionPolicy;
  /**
   * When `true`, encodes `prompt[0..P-2]` with Layer-`N_L` pruning and returns `prompt[P-1]` as
   * `pendingBonusTokenId` (`k_pend = 1`) so even Round 1 executes fused `M_III_A` / decoupled `III-B`.
   * Default `false` (encodes all `P` prompt tokens with `keepLastRowLive: true` and returns `prefixLastLogits`).
   */
  readonly deferLastToken?: boolean;
  readonly ropeTables?: SigmaRopeTables;
  readonly chunkSize?: number;
  readonly requestGenId?: number;
}

export interface SigmaModeCPrefillResult {
  readonly kvCache: SigmaKvCacheSlab;
  readonly promptLen: number;
  readonly materializedLen: number;
  readonly committedLen: number;
  readonly kPend: 0 | 1;
  readonly pendingBonusTokenId: number | null;
  readonly prefixLastLogits: Float32Array | null;
  readonly allowedPairs: number;
  readonly prunedRowCount: number;
}

export interface SigmaModeCSequenceOptions {
  readonly weights: SigmaWeights;
  readonly kvCache: SigmaKvCacheSlab;
  /** Number of consecutive Mode C rounds to execute (`>= 1`). */
  readonly numRounds: number;
  readonly policy?: SigmaExecutionPolicy;
  readonly schedule?: SigmaModeCSchedule;
  readonly drafterMode?: SigmaModeCDrafterMode;
  readonly blockSize?: number;
  readonly initialPendingBonusTokenId?: number | null;
  readonly initialPrefixLastLogits?: Float32Array | null;
  readonly gamma1?: number;
  readonly gammaBounds?: readonly [number, number];
  readonly disableOutputPrior?: boolean;
  readonly terminalMapBypass?: boolean;
  readonly seed?: number;
  readonly prng?: SigmaPrng;
  /** Optional per-round CRN noise buffers (`length >= numRounds`). */
  readonly perRoundNoises?: readonly (Float64Array | Float32Array)[];
  readonly ropeTables?: SigmaRopeTables;
  readonly chunkSize?: number;
  readonly requestGenId?: number;
  readonly cancellation?: SigmaCancellationToken;
}

export interface SigmaModeCSequenceResult {
  readonly scale: SigmaModelScale;
  readonly weightHash: string;
  readonly schedule: SigmaModeCSchedule;
  readonly drafterMode: SigmaModeCDrafterMode;
  readonly blockSize: number;
  readonly rounds: readonly SigmaModeCRoundResultEx[];
  readonly emittedTokenIds: Int32Array;
  readonly totalEmittedTokens: number;
  readonly totalAcceptedDrafts: number;
  readonly totalEvictedDrafts: number;
  readonly meanAlMetric: number;
  readonly meanStepGainMu: number;
  readonly totalForwardCalls: number;
  readonly totalActiveRows: number;
  readonly totalAttentionPairs: number;
  readonly finalPendingBonusTokenId: number | null;
  readonly finalPrefixLastLogits: Float32Array | null;
  readonly kvCache: SigmaKvCacheSlab;
}

/** Analytical `O(T)` persistent KV vs. `O(L')` transient latent comparison (`C-5`, `S24`, Audit §5.4). */
export interface SigmaModeCKvToLatentMetrics {
  readonly scale: SigmaModelScale;
  readonly contextLenT: number;
  readonly blockSize: number;
  readonly bHistBytes: SigmaKvHistBytes;
  /** Production per-token KV-to-latent element ratio `2 * N_L * d_kv / d_e` (`3,328` 3B / `4,352` 8B). */
  readonly prodPerTokenElementRatio: 3328 | 4352;
  /** Miniature per-token KV-to-latent element ratio (`26` C1 / `34` C2). */
  readonly miniPerTokenElementRatio: number;
  /** Production persistent KV bytes `2 * N_L * d_kv * T * b_hist`. */
  readonly prodPersistentKvBytes: number;
  /** Transient `FP32` latent block bytes `L' * d_e * 4`. */
  readonly transientLatentFp32Bytes: number;
  /** Transient `FP64` carried latent block bytes `L' * d_e * 8`. */
  readonly transientLatentFp64Bytes: number;
  /** Production `O(T) / O(L')` byte ratio vs. `FP32` latent block. */
  readonly prodByteRatioVsFp32Latent: number;
  /** Production `O(T) / O(L')` byte ratio vs. `FP64` carried latent block. */
  readonly prodByteRatioVsFp64Latent: number;
}

// ============================================================================
// INTERNAL VALIDATION & NUMERICAL HELPERS
// ============================================================================

function assertNonNegativeInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0) {
    throw new RangeError(`Invalid ${name} ${String(value)}: expected integer >= 0.`);
  }
  return value;
}

function assertPositiveInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 1) {
    throw new RangeError(`Invalid ${name} ${String(value)}: expected integer >= 1.`);
  }
  return value;
}

function assertValidTokenId(tokenId: number, vocabSize: number, name: string): number {
  if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= vocabSize) {
    throw new RangeError(
      `Invalid ${name} ${String(tokenId)}: expected integer in [0, ${vocabSize - 1}].`,
    );
  }
  return tokenId;
}

function validateKvCacheCompat(kvCache: SigmaKvCacheSlab, weights: SigmaWeights): void {
  if (kvCache.scale !== weights.scale) {
    throw new RangeError(
      `KV cache scale "${kvCache.scale}" does not match weights scale "${weights.scale}".`,
    );
  }
  if (kvCache.numLayers !== weights.config.numHiddenLayers) {
    throw new RangeError(
      `KV cache numLayers (${kvCache.numLayers}) does not match weights (${weights.config.numHiddenLayers}).`,
    );
  }
  if (kvCache.kvDim !== weights.config.kvProjOutDim) {
    throw new RangeError(
      `KV cache kvDim (${kvCache.kvDim}) does not match weights (${weights.config.kvProjOutDim}).`,
    );
  }
}

function defaultDecodeToken(tokenId: number): string {
  if (tokenId >= 0 && tokenId < SIGMA_MINI_VOCAB.length) {
    return decodeSigmaToken(tokenId);
  }
  return `tok_${tokenId}`;
}

/**
 * Exact `argmax` over a single logit row using strict `>` (ties break to lowest token ID).
 */
function argmaxRowFp32(logits: Float32Array, rowOffset: number, vocabSize: number): number {
  let bestVal = logits[rowOffset];
  let bestId = 0;
  for (let v = 1; v < vocabSize; v++) {
    const val = logits[rowOffset + v];
    if (val > bestVal) {
      bestVal = val;
      bestId = v;
    }
  }
  return bestId;
}

/**
 * Computes exact FP64 softmax probability of `targetId` under a single logit row.
 */
function computeSingleTokenProbFp64(
  logits: Float32Array,
  rowOffset: number,
  vocabSize: number,
  targetId: number,
): number {
  let maxLogit = logits[rowOffset];
  for (let v = 1; v < vocabSize; v++) {
    const val = logits[rowOffset + v];
    if (val > maxLogit) {
      maxLogit = val;
    }
  }
  let sumExp = 0.0;
  for (let v = 0; v < vocabSize; v++) {
    sumExp += Math.exp(logits[rowOffset + v] - maxLogit);
  }
  return sumExp > 0.0 ? Math.exp(logits[rowOffset + targetId] - maxLogit) / sumExp : 0.0;
}

function computeMaxAbsFp32(arr: Float32Array): number {
  let maxAbs = 0.0;
  for (let i = 0; i < arr.length; i++) {
    const a = Math.abs(arr[i]);
    if (a > maxAbs) {
      maxAbs = a;
    }
  }
  return maxAbs;
}

function buildRowIndexSet(start: number, count: number): ReadonlySet<number> {
  const s = new Set<number>();
  for (let i = 0; i < count; i++) {
    s.add(start + i);
  }
  return s;
}

function resolveDraftNoiseZ1(
  opts: SigmaModeCRoundOptions,
  lPrime: number,
  dE: number,
  roundIndex: number,
): Float64Array {
  const totalLatent = lPrime * dE;
  const z1 = new Float64Array(totalLatent);

  if (opts.draftNoiseZ1 !== undefined) {
    if (opts.draftNoiseZ1.length < totalLatent) {
      throw new RangeError(
        `draftNoiseZ1 buffer too small: expected >= ${totalLatent}, got ${opts.draftNoiseZ1.length}.`,
      );
    }
    for (let i = 0; i < totalLatent; i++) {
      const val = opts.draftNoiseZ1[i];
      if (!Number.isFinite(val)) {
        throw new RangeError(`Non-finite draftNoiseZ1[${i}] = ${String(val)}.`);
      }
      z1[i] = val;
    }
    return z1;
  }

  const prng: SigmaPrng =
    opts.prng ??
    createSigmaPrng(
      deriveSigmaSeed(opts.seed ?? opts.weights.seed, 'modeC', roundIndex, lPrime),
    );
  return prng.fillGaussianF64(z1, 1.0);
}

/**
 * Reconstructs exact Stream-1 `ar_head` logits for the last materialized clean token in `kvCache`
 * (`kvCache.tokenIds[T - 1]` attending `kvCache[0..T-2]` + itself) without mutating `kvCache`.
 */
export function reconstructLastMaterializedLogits(
  kvCache: SigmaKvCacheSlab,
  weights: SigmaWeights,
  opts: SigmaModeCRoundOptions,
  zeroOutRow0LayerNLTest: boolean,
): Float32Array {
  const T = kvCache.materializedLen;
  if (T < 1) {
    throw new RangeError(
      'Mode C Round 1 with pendingBonusTokenId === null requires either prefixLastLogits or kvCache.materializedLen >= 1.',
    );
  }
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const V = cfg.vocabSize;
  const lastIdx = T - 1;
  const lastTokenId = assertValidTokenId(kvCache.tokenIds[lastIdx], V, 'kvCache.tokenIds[last]');
  const lastPos = kvCache.positionIds[lastIdx];

  const inputHidden = embedCleanTokens([lastTokenId], weights);
  const mask = buildSigmaAttentionMask({
    kind: 'M1',
    cachedPrefixLen: lastIdx,
    qRows: 1,
  });
  const posIds = new Int32Array([lastPos]);
  const zeroOutMask: SigmaZeroOutPrunedRowMask | null = zeroOutRow0LayerNLTest
    ? { layerIndex: cfg.numHiddenLayers, rowIndices: [0] }
    : null;

  const bb = runBackboneForward({
    weights,
    inputHidden,
    mask,
    positionIds: posIds,
    kvCache: lastIdx > 0 ? kvCache : null,
    useDrafterLora: false,
    zeroOutPrunedRowMask: zeroOutMask,
    ropeTables: opts.ropeTables,
    chunkSize: opts.chunkSize,
    requestGenId: opts.requestGenId,
    cancellation: opts.cancellation,
  });

  return computeHeadLogitsFp32(bb.finalHidden, weights.arHead, 1, d, V);
}

function buildDivergenceMetadata(params: {
  readonly schedule: SigmaModeCSchedule;
  readonly drafterMode: SigmaModeCDrafterMode;
  readonly terminalMapBypass: boolean;
  readonly preRoundIncomingBonusFlushed: boolean;
}): SigmaModeCDivergenceMetadata {
  const { schedule, drafterMode, terminalMapBypass, preRoundIncomingBonusFlushed } = params;

  const scheduleMode =
    schedule === 'III-A'
      ? 'paper_lazy_fused_III_A'
      : schedule === 'III-B'
        ? 'paper_lazy_decoupled_III_B'
        : 'hf_eager_commit_bonus';

  const drafterPolicy =
    drafterMode === 'paper_lora'
      ? 'paper_pass1_qv_lora_plus_draft_head'
      : 'hf_zero_lora_diffusion_head';

  const scheduleLabel =
    schedule === 'III-A'
      ? 'III-A (2-call lazy k_pend=1)'
      : schedule === 'III-B'
        ? 'III-B (3-call lazy k_pend=1)'
        : 'HF Eager (3-call k_pend=0)';

  const drafterLabel =
    drafterMode === 'paper_lora' ? 'Paper Q,V LoRA + wOut2Draft' : 'HF Zero-LoRA (diffusionHead)';

  const notes =
    schedule === 'hf_eager'
      ? 'November HF modeling_nemotron_labs_sigma.py:914-922 eagerly runs a separate 3rd _encode_clean(bonus) call immediately after verify so k_pend = 0 at every round boundary (S11).'
      : schedule === 'III-A'
        ? 'Paper-optimal lazy Pending Bonus Shuttle (k_pend = 1): Call 1 fuses clean Row 0 (y_bonus, LoRA OFF, Layer-N_L LIVE) + L_prime noisy draft slots in mask M_III_A (2 calls/round, S11/S27).'
        : 'Decoupled lazy Schedule III-B (k_pend = 1): Call 0 M1 (1 row) + Call 1 M2 (L_prime rows) + Call 2 M1 verify (L_prime rows) achieves bit-exact output and pair parity with III-A (S27).';

  return Object.freeze({
    scheduleLedgerId: 'S11',
    drafterLedgerId: 'S15',
    readoutBypassLedgerId: 'S13',
    scheduleParityLedgerId: 'S27',
    scheduleMode,
    drafterPolicy,
    eagerBonusCommitted: schedule === 'hf_eager',
    lazyPendingBonusShuttle: schedule !== 'hf_eager',
    draftHeadName: drafterMode === 'paper_lora' ? 'wOut2Draft' : 'diffusionHead',
    pass1LoraActive: drafterMode === 'paper_lora',
    pass2VerifyLoraActive: false,
    row0LoraActive: false,
    draftTerminalMapBypassed: terminalMapBypass,
    preRoundIncomingBonusFlushed,
    badge: `${scheduleLabel} · ${drafterLabel}`,
    notes,
  });
}

// ============================================================================
// 1. `A-54` PURE `< 1 ms` MODE C MISMATCH SCISSOR EVALUATOR
// ============================================================================

/**
 * Pure `< 1 ms` `A-54` Mode C mismatch scissor evaluation over cached `vStarLogits` (`[L' + 1, V]`)
 * and `draftTokenIds` (`[L']`) with zero backbone forward calls and zero input mutation.
 *
 *   - When `forcedMismatchIndex` is `null` or `undefined`: executes exact natural greedy prefix
 *     verification finding the longest prefix `a in 0..L'` with `draftTokenIds[j] === v_star[j]`.
 *   - When `forcedMismatchIndex` is an integer `a in 0..L'`: places the draggable scissor at `a`
 *     (`a = 0`: 0 accepted, slot 0 `'first_mismatch'`, Row-0 `$a = 0$` bonus-origin wire active;
 *      `a = L'`: all `L'` accepted, 0 evicted, `bonusTokenId = v_star[L']`).
 *
 * Strictly retains `+a` accepted draft KV slots and evicts `L' - a` trailing drafts — NEVER `+(a + 1)`!
 */
export function evaluateModeCScissor(
  roundResult: SigmaModeCScissorInput,
  forcedMismatchIndex?: number | null,
): SigmaModeCScissorResultEx {
  const draftTokenIds = roundResult.draftTokenIds;
  const vStarLogits = roundResult.vStarLogits;
  const lPrime = assertPositiveInt(roundResult.blockSize ?? draftTokenIds.length, 'blockSize');

  if (draftTokenIds.length < lPrime) {
    throw new RangeError(
      `draftTokenIds length (${draftTokenIds.length}) < blockSize (${lPrime}).`,
    );
  }

  const expectedRows = lPrime + 1;
  let vocabSize: number;
  if (roundResult.vocabSize !== undefined) {
    vocabSize = assertPositiveInt(roundResult.vocabSize, 'vocabSize');
  } else {
    if (vStarLogits.length === 0 || vStarLogits.length % expectedRows !== 0) {
      throw new RangeError(
        `vStarLogits length (${vStarLogits.length}) must be a positive multiple of (L' + 1) = ${expectedRows}.`,
      );
    }
    vocabSize = vStarLogits.length / expectedRows;
  }

  const requiredLogitElems = expectedRows * vocabSize;
  if (vStarLogits.length < requiredLogitElems) {
    throw new RangeError(
      `vStarLogits buffer too small: expected >= ${requiredLogitElems}, got ${vStarLogits.length}.`,
    );
  }

  // Exact greedy argmax across all `L' + 1` cached verifier rows (`v_star[0..L']`).
  const verifyArgmaxIds = new Int32Array(expectedRows);
  for (let j = 0; j < expectedRows; j++) {
    verifyArgmaxIds[j] = argmaxRowFp32(vStarLogits, j * vocabSize, vocabSize);
  }

  // Natural per-slot match & longest matching prefix `a_nat in 0..L'`.
  const naturalSlotMatched: boolean[] = new Array<boolean>(lPrime);
  let naturalAcceptedLen = lPrime;
  let foundNaturalMismatch = false;
  for (let j = 0; j < lPrime; j++) {
    const matched = draftTokenIds[j] === verifyArgmaxIds[j];
    naturalSlotMatched[j] = matched;
    if (!foundNaturalMismatch && !matched) {
      naturalAcceptedLen = j;
      foundNaturalMismatch = true;
    }
  }

  // Resolve scissor cut position `a in 0..L'`.
  let acceptedLen: number;
  let isForcedScissor: boolean;
  let resolvedForcedIndex: number | null;
  if (forcedMismatchIndex === null || forcedMismatchIndex === undefined) {
    acceptedLen = naturalAcceptedLen;
    isForcedScissor = false;
    resolvedForcedIndex = null;
  } else {
    if (
      !Number.isInteger(forcedMismatchIndex) ||
      forcedMismatchIndex < 0 ||
      forcedMismatchIndex > lPrime
    ) {
      throw new RangeError(
        `Invalid forcedMismatchIndex ${String(forcedMismatchIndex)}: expected integer in [0, ${lPrime}].`,
      );
    }
    acceptedLen = forcedMismatchIndex;
    isForcedScissor = true;
    resolvedForcedIndex = forcedMismatchIndex;
  }

  const evictedLen = lPrime - acceptedLen;
  const mismatchSlotIndex = acceptedLen < lPrime ? acceptedLen : null;
  const bonusTokenId = verifyArgmaxIds[acceptedLen];
  const bonusTokenProb = computeSingleTokenProbFp64(
    vStarLogits,
    acceptedLen * vocabSize,
    vocabSize,
    bonusTokenId,
  );

  const slotMatched: boolean[] = new Array<boolean>(lPrime);
  const slotStatuses: SigmaModeCSlotStatus[] = new Array<SigmaModeCSlotStatus>(lPrime);
  for (let j = 0; j < lPrime; j++) {
    if (j < acceptedLen) {
      slotMatched[j] = true;
      slotStatuses[j] = 'accepted';
    } else if (j === acceptedLen) {
      slotMatched[j] = false;
      slotStatuses[j] = 'first_mismatch';
    } else {
      slotMatched[j] = false;
      slotStatuses[j] = 'evicted_after_mismatch';
    }
  }

  const acceptedTokenIds = new Int32Array(acceptedLen);
  const emittedTokenIds = new Int32Array(acceptedLen + 1);
  for (let j = 0; j < acceptedLen; j++) {
    const tok = draftTokenIds[j];
    acceptedTokenIds[j] = tok;
    emittedTokenIds[j] = tok;
  }
  emittedTokenIds[acceptedLen] = bonusTokenId;

  const stepGainMu = acceptedLen + 1;
  const zeroAcceptBonusWireActive = acceptedLen === 0;

  return {
    acceptedCount: acceptedLen,
    evictedCount: evictedLen,
    emittedTokensCount: stepGainMu,
    kvRetainedCount: acceptedLen, // Strictly +a (NEVER +(a + 1)!)
    acceptedTokenIds,
    bonusTokenId,
    mismatchSlotIndex,
    verifyArgmaxIds,
    slotMatched: Object.freeze(slotMatched),
    acceptanceLength: acceptedLen,
    tokensPerRound: stepGainMu,
    acceptedLen,
    evictedLen,
    alMetric: acceptedLen,
    stepGainMu,
    zeroAcceptBonusWireActive,
    bonusOrigin: zeroAcceptBonusWireActive ? 'row0' : 'verify_row',
    bonusSourceVerifyRow: zeroAcceptBonusWireActive ? null : acceptedLen - 1,
    slotStatuses: Object.freeze(slotStatuses),
    naturalSlotMatched: Object.freeze(naturalSlotMatched),
    naturalAcceptedLen,
    isForcedScissor,
    forcedMismatchIndex: resolvedForcedIndex,
    emittedTokenIds,
    bonusTokenProb,
    bonusTokenText: defaultDecodeToken(bonusTokenId),
  };
}

// ============================================================================
// 2. MODE C SINGLE-ROUND EXECUTION (`III-A === III-B` vs. `hf_eager`)
// ============================================================================

/**
 * Executes one complete Mode C Self-Speculative Decoding round:
 *   - Supports Round 1 (`pendingBonusTokenId === null`) and Round `nu > 1` (`pendingBonusTokenId !== null`).
 *   - 1-step continuous draft at `gamma_1` from `z_1 ~ N(0, I)` (`FP64` CRN PRNG), `e_fb = 0`, `w = 1`, `tau = 1`,
 *     with `Op-LogitPost` active upstream of `argmax` and optional Pass-1-only Q/V LoRA + `wOut2Draft` (`paper_lora`)
 *     vs. `diffusionHead` only (`hf_zero_lora`).
 *   - Schedule `III-A` (2 calls, lazy `k_pend = 1`) and Schedule `III-B` (3 calls, decoupled) produce bit-exact
 *     outputs, logits, KV caches, active rows (`2 * L' + 1`), and attention pairs
 *     (`(2 * L' + 1) * T_curr + (3 * L'^2 + L') / 2`).
 *   - Schedule `hf_eager` eagerly commits `bonusTokenId` in a 3rd `_encode_clean(bonus)` call (`k_pend = 0`).
 *   - Exact greedy verification retains strictly `+a` accepted draft KV slots and evicts `L' - a` rejected slots.
 */
export function runModeCRound(opts: SigmaModeCRoundOptions): SigmaModeCRoundResultEx {
  const kvCache = cloneKvCacheSlab(opts.kvCache);
  const result = computeModeCRound({ ...opts, kvCache });
  if (opts.cancellation?.isCancelled()) throw new Error('Mode C cancelled before commit');
  publishSigmaKv(opts.kvCache, kvCache);
  return { ...result, kvCache: opts.kvCache };
}

export type SigmaModeCRoundSnapshot = Omit<SigmaModeCRoundResultEx, 'kvCache'>;
export function snapshotModeC({ kvCache: _live, ...record }: SigmaModeCRoundResultEx): SigmaModeCRoundSnapshot {
  return structuredClone(record);
}

function computeModeCRound(opts: SigmaModeCRoundOptions): SigmaModeCRoundResultEx {
  const { weights, kvCache } = opts;
  validateKvCacheCompat(kvCache, weights);

  const cfg = weights.config;
  const nL = cfg.numHiddenLayers;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;

  const policy = opts.policy ?? SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
  const schedule: SigmaModeCSchedule = opts.schedule ?? policy.modeCSchedule;
  const drafterMode: SigmaModeCDrafterMode = opts.drafterMode ?? policy.modeCDrafter;
  const usePaperLora = drafterMode === 'paper_lora';
  const draftHeadWeight = usePaperLora ? weights.drafter.wOut2Draft : weights.diffusionHead;
  const disableOutputPrior = opts.disableOutputPrior ?? policy.disableOutputPrior;
  const terminalMapBypass = opts.terminalMapBypass ?? (policy.hfRevision === 'december' || policy.terminalMapBypass);
  const zeroOutRow0LayerNLTest = opts.zeroOutRow0LayerNLTest === true;

  const lPrime = assertPositiveInt(opts.blockSize ?? cfg.blockSize, 'blockSize');
  const incomingBonusTokenId =
    opts.pendingBonusTokenId === undefined ? null : opts.pendingBonusTokenId;
  if (incomingBonusTokenId !== null) {
    assertValidTokenId(incomingBonusTokenId, V, 'pendingBonusTokenId');
  }

  const roundIndex = assertNonNegativeInt(
    opts.roundIndex ?? (incomingBonusTokenId === null ? 1 : 2),
    'roundIndex',
  );

  const gammaBounds = opts.gammaBounds ?? weights.gammaBounds;
  const gamma1 = opts.gamma1 ?? gammaBounds[1];
  if (!Number.isFinite(gamma1)) {
    throw new RangeError(`Mode C requires finite gamma1, got ${String(gamma1)}.`);
  }
  const alpha1 = alphaFromGammaFp64(gamma1);
  const sigma1 = sigmaFromGammaFp64(gamma1);

  if (opts.prefixLastLogits !== undefined && opts.prefixLastLogits !== null) {
    if (opts.prefixLastLogits.length !== V) {
      throw new RangeError(
        `prefixLastLogits length (${opts.prefixLastLogits.length}) must equal vocabSize (${V}).`,
      );
    }
  }

  // Record start-of-round KV & logical committed state.
  const kvMaterializedStart = kvCache.materializedLen;
  const kPendIn: 0 | 1 = incomingBonusTokenId !== null ? 1 : 0;
  const committedLenStart = kvMaterializedStart + kPendIn; // T_curr

  if (committedLenStart > kvCache.capacity) {
    throw new RangeError(
      `Mode C round start exceeds KV cache capacity: T_curr (${committedLenStart}) > capacity (${kvCache.capacity}).`,
    );
  }

  // 1-step continuous draft noise `z_1 ~ N(0, I)` in `FP64` and Layer-0 assembly (`e_fb = 0`, `w = 1`, `tau = 1`).
  const draftNoiseZ1 = resolveDraftNoiseZ1(opts, lPrime, dE, roundIndex);
  const layer0 = assembleLayer0Continuous(draftNoiseZ1, null, gamma1, false, weights);

  let row0Logits: Float32Array;
  let draftHidden: Float32Array;
  let preRoundFlushCall: SigmaModeCCallTelemetry | null = null;
  const callBreakdown: SigmaModeCCallTelemetry[] = [];
  let totalActiveRows = 0;
  let totalAttentionPairs = 0;

  const row0ZeroOutMask: SigmaZeroOutPrunedRowMask | null = zeroOutRow0LayerNLTest
    ? { layerIndex: nL, rowIndices: [0] }
    : null;
  const pass1Row0LayerNlLive = !zeroOutRow0LayerNLTest;

  // --------------------------------------------------------------------------
  // PASS 0 / PASS 1: MATERIALIZE PENDING BONUS (IF ANY) + 1-STEP DRAFT AT gamma_1
  // --------------------------------------------------------------------------
  if (incomingBonusTokenId !== null && schedule === 'III-A') {
    // Schedule III-A Call 1 (Fused `1 + L'` mask `M_III_A`):
    //   Row 0    = clean `pendingBonusTokenId` (LoRA strictly OFF, Layer-N_L strictly LIVE)
    //   Rows 1..L' = noisy continuous draft slots (optional Pass-1 Q/V LoRA ON)
    const tHist = kvMaterializedStart;
    const tCurr = committedLenStart;
    const numQueries = 1 + lPrime;

    const cleanRow0Hidden = embedCleanTokens([incomingBonusTokenId], weights);
    const fusedInput = new Float32Array(numQueries * d);
    fusedInput.set(cleanRow0Hidden, 0);
    fusedInput.set(layer0.hCond, d);

    const maskFused = buildSigmaAttentionMask({
      kind: 'M_III_A',
      cachedPrefixLen: tHist,
      blockSize: lPrime,
    });

    const posFused = new Int32Array(numQueries);
    posFused[0] = tHist;
    for (let i = 0; i < lPrime; i++) {
      posFused[1 + i] = tCurr + i;
    }

    const draftLoraRows = usePaperLora ? buildRowIndexSet(1, lPrime) : undefined;
    const call1Backbone = runBackboneForward({
      weights,
      inputHidden: fusedInput,
      mask: maskFused,
      positionIds: posFused,
      kvCache: tHist > 0 ? kvCache : null,
      useDrafterLora: usePaperLora,
      loraRowIndices: draftLoraRows,
      zeroOutPrunedRowMask: row0ZeroOutMask,
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      captureHeadIndex: opts.captureHeadIndex,
      captureLayerIndex: opts.captureLayerIndex,
      requestGenId: opts.requestGenId,
      cancellation: opts.cancellation,
    });

    // Materialize Row 0 KV into persistent cache (`T_hist -> T_curr`).
    appendKvCacheSlab(kvCache, call1Backbone.keys, call1Backbone.values, 1, {
      rowOffset: 0,
      tokenIds: [incomingBonusTokenId],
      positionIds: [tHist],
      advanceCommitted: true,
    });

    row0Logits = computeHeadLogitsFp32(
      call1Backbone.finalHidden.subarray(0, d),
      weights.arHead,
      1,
      d,
      V,
    );
    draftHidden = call1Backbone.finalHidden.subarray(d, numQueries * d);

    totalActiveRows += numQueries;
    totalAttentionPairs += maskFused.allowedPairs;
    callBreakdown.push(
      Object.freeze({
        callIndex: 0,
        role: 'iii_a_fused_bonus_and_draft',
        maskKind: 'M_III_A',
        cachedPrefixLen: tHist,
        activeRows: numQueries,
        allowedPairs: maskFused.allowedPairs,
        drafterLoraActive: usePaperLora,
        row0LayerNlLive: pass1Row0LayerNlLive,
      }),
    );
  } else {
    // Either:
    //   (a) Schedule III-B on Round `nu > 1` (`incomingBonusTokenId !== null`): Call 0 `M1` + Call 1 `M2`,
    //   (b) Round 1 (`incomingBonusTokenId === null`) for III-A / III-B / hf_eager: Call 1 `M2`,
    //   (c) Schedule `hf_eager` given a non-null `incomingBonusTokenId`: sync pre-round flush `M1` + Call 1 `M2`.
    const tCurr = committedLenStart;

    if (incomingBonusTokenId !== null) {
      const tHist = kvMaterializedStart;
      const cleanRow0Hidden = embedCleanTokens([incomingBonusTokenId], weights);
      const maskRow0 = buildSigmaAttentionMask({
        kind: 'M1',
        cachedPrefixLen: tHist,
        qRows: 1,
      });
      const posRow0 = new Int32Array([tHist]);

      const call0Backbone = runBackboneForward({
        weights,
        inputHidden: cleanRow0Hidden,
        mask: maskRow0,
        positionIds: posRow0,
        kvCache: tHist > 0 ? kvCache : null,
        useDrafterLora: false,
        zeroOutPrunedRowMask: row0ZeroOutMask,
        ropeTables: opts.ropeTables,
        chunkSize: opts.chunkSize,
        requestGenId: opts.requestGenId,
        cancellation: opts.cancellation,
      });

      appendKvCacheSlab(kvCache, call0Backbone.keys, call0Backbone.values, 1, {
        rowOffset: 0,
        tokenIds: [incomingBonusTokenId],
        positionIds: posRow0,
        advanceCommitted: true,
      });

      row0Logits = computeHeadLogitsFp32(call0Backbone.finalHidden, weights.arHead, 1, d, V);

      const call0Info: SigmaModeCCallTelemetry = Object.freeze({
        callIndex: 0,
        role: 'iii_b_commit_pending_bonus',
        maskKind: 'M1',
        cachedPrefixLen: tHist,
        activeRows: 1,
        allowedPairs: maskRow0.allowedPairs,
        drafterLoraActive: false,
        row0LayerNlLive: pass1Row0LayerNlLive,
      });

      if (schedule === 'III-B') {
        totalActiveRows += 1;
        totalAttentionPairs += maskRow0.allowedPairs;
        callBreakdown.push(call0Info);
      } else {
        // `hf_eager` received an unmaterialized incoming bonus from a lazy boundary; record pre-round sync cleanly.
        preRoundFlushCall = call0Info;
      }
    } else {
      // Round 1 (or steady-state `hf_eager` round): `kPendIn === 0`, prefix is already materialized.
      if (opts.prefixLastLogits !== undefined && opts.prefixLastLogits !== null) {
        row0Logits = zeroOutRow0LayerNLTest
          ? new Float32Array(V)
          : Float32Array.from(opts.prefixLastLogits);
      } else {
        row0Logits = reconstructLastMaterializedLogits(
          kvCache,
          weights,
          opts,
          zeroOutRow0LayerNLTest,
        );
      }
    }

    // Draft pass (`M2`, `L'` rows, optional Pass-1 Q/V LoRA ON).
    const maskDraft = buildSigmaAttentionMask({
      kind: 'M2',
      cachedPrefixLen: tCurr,
      blockSize: lPrime,
    });
    const posDraft = new Int32Array(lPrime);
    for (let i = 0; i < lPrime; i++) {
      posDraft[i] = tCurr + i;
    }

    const draftLoraRows = usePaperLora ? buildRowIndexSet(0, lPrime) : undefined;
    const draftBackbone = runBackboneForward({
      weights,
      inputHidden: layer0.hCond,
      mask: maskDraft,
      positionIds: posDraft,
      kvCache: tCurr > 0 ? kvCache : null,
      useDrafterLora: usePaperLora,
      loraRowIndices: draftLoraRows,
      zeroOutPrunedRowMask: null,
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      captureHeadIndex: opts.captureHeadIndex,
      captureLayerIndex: opts.captureLayerIndex,
      requestGenId: opts.requestGenId,
      cancellation: opts.cancellation,
    });

    draftHidden = draftBackbone.finalHidden;
    totalActiveRows += lPrime;
    totalAttentionPairs += maskDraft.allowedPairs;
    callBreakdown.push(
      Object.freeze({
        callIndex: callBreakdown.length,
        role: 'draft_m2',
        maskKind: 'M2',
        cachedPrefixLen: tCurr,
        activeRows: lPrime,
        allowedPairs: maskDraft.allowedPairs,
        drafterLoraActive: usePaperLora,
        row0LayerNlLive: pass1Row0LayerNlLive,
      }),
    );
  }

  // Pass-1 draft readout (`wOut2Draft` for `paper_lora` vs. `diffusionHead` for `hf_zero_lora`,
  // `Op-LogitPost` active upstream of `argmax`).
  const draftReadout = denseReadoutFp64Acc({
    hidden: draftHidden,
    diffusionHead: draftHeadWeight,
    eTilde: weights.eTilde,
    zT: draftNoiseZ1,
    alphaT: alpha1,
    sigmaT: sigma1,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior,
    terminalMapBypass,
  });
  const draftTokenIds = Int32Array.from(draftReadout.argmaxTokenIds);

  // --------------------------------------------------------------------------
  // PASS 2: CAUSAL `M1` VERIFY OVER `draftTokenIds` (`L'` ROWS, LORA STRICTLY OFF)
  // --------------------------------------------------------------------------
  const tCurr = committedLenStart;
  const verifyInputHidden = embedCleanTokens(draftTokenIds, weights);
  const maskVerify = buildSigmaAttentionMask({
    kind: 'M1',
    cachedPrefixLen: tCurr,
    qRows: lPrime,
  });
  const posVerify = new Int32Array(lPrime);
  for (let i = 0; i < lPrime; i++) {
    posVerify[i] = tCurr + i;
  }

  const verifyBackbone: SigmaBackboneForwardResult = runBackboneForward({
    weights,
    inputHidden: verifyInputHidden,
    mask: maskVerify,
    positionIds: posVerify,
    kvCache: tCurr > 0 ? kvCache : null,
    useDrafterLora: false, // Strictly OFF on Pass-2 verify!
    zeroOutPrunedRowMask: null, // All `L'` rows must remain LIVE for `arHead`!
    ropeTables: opts.ropeTables,
    chunkSize: opts.chunkSize,
    requestGenId: opts.requestGenId,
    cancellation: opts.cancellation,
  });

  const verifyLogits = computeHeadLogitsFp32(verifyBackbone.finalHidden, weights.arHead, lPrime, d, V);
  totalActiveRows += lPrime;
  totalAttentionPairs += maskVerify.allowedPairs;
  callBreakdown.push(
    Object.freeze({
      callIndex: callBreakdown.length,
      role: 'verify_m1',
      maskKind: 'M1',
      cachedPrefixLen: tCurr,
      activeRows: lPrime,
      allowedPairs: maskVerify.allowedPairs,
      drafterLoraActive: false,
      row0LayerNlLive: pass1Row0LayerNlLive,
    }),
  );

  // Assemble cached `vStarLogits [L' + 1, V] = [row0Logits, ...verifyLogits]` and evaluate exact greedy scissor.
  const vStarLogits = new Float32Array((lPrime + 1) * V);
  vStarLogits.set(row0Logits, 0);
  vStarLogits.set(verifyLogits, V);

  const scissor = evaluateModeCScissor(
    {
      vStarLogits,
      draftTokenIds,
      blockSize: lPrime,
      vocabSize: V,
    },
    null,
  );

  const a = scissor.acceptedLen;
  const bonusTokenId = scissor.bonusTokenId;

  // --------------------------------------------------------------------------
  // EXACT `+a` KV RETENTION & `L' - a` EVICTION (NEVER `+(a + 1)`!)
  // --------------------------------------------------------------------------
  if (tCurr + a + 1 > kvCache.capacity) {
    throw new RangeError(
      `Mode C accepted drafts plus bonus exceed KV cache capacity: T_curr (${tCurr}) + a (${a}) + 1 > capacity (${kvCache.capacity}).`,
    );
  }

  if (tCurr + lPrime <= kvCache.capacity) {
    // Materialize verified drafts then explicitly truncate/zero the `L' - a` rejected tail slots.
    appendKvCacheSlab(kvCache, verifyBackbone.keys, verifyBackbone.values, lPrime, {
      rowOffset: 0,
      tokenIds: draftTokenIds,
      positionIds: posVerify,
      advanceCommitted: true,
    });
    truncateKvCacheSlab(kvCache, tCurr + a, {
      committedLen: tCurr + a,
      zeroEvicted: true,
    });
  } else if (a > 0) {
    appendKvCacheSlab(kvCache, verifyBackbone.keys, verifyBackbone.values, a, {
      rowOffset: 0,
      tokenIds: draftTokenIds.subarray(0, a),
      positionIds: posVerify.subarray(0, a),
      advanceCommitted: true,
    });
  }

  // --------------------------------------------------------------------------
  // ROUND BOUNDARY: LAZY `k_pend = 1` (`III-A`/`III-B`) VS. EAGER `k_pend = 0` (`hf_eager`)
  // --------------------------------------------------------------------------
  const committedLenEnd = tCurr + a + 1;
  let kPendOut: 0 | 1;
  let nextPrefixLastLogits: Float32Array | null = null;

  if (schedule === 'hf_eager') {
    // HF Eager Call 3 (`modeling:914-922`): immediately run `_encode_clean(bonusTokenId)` so `k_pend === 0`.
    const bonusPos = tCurr + a;
    if (bonusPos + 1 > kvCache.capacity) {
      throw new RangeError(
        `Mode C hf_eager bonus commit exceeds KV cache capacity: ${bonusPos + 1} > ${kvCache.capacity}.`,
      );
    }

    const bonusHidden = embedCleanTokens([bonusTokenId], weights);
    const maskBonus = buildSigmaAttentionMask({
      kind: 'M1',
      cachedPrefixLen: bonusPos,
      qRows: 1,
    });
    const posBonus = new Int32Array([bonusPos]);

    const bonusBackbone = runBackboneForward({
      weights,
      inputHidden: bonusHidden,
      mask: maskBonus,
      positionIds: posBonus,
      kvCache: bonusPos > 0 ? kvCache : null,
      useDrafterLora: false,
      zeroOutPrunedRowMask: null,
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      requestGenId: opts.requestGenId,
      cancellation: opts.cancellation,
    });

    appendKvCacheSlab(kvCache, bonusBackbone.keys, bonusBackbone.values, 1, {
      rowOffset: 0,
      tokenIds: [bonusTokenId],
      positionIds: posBonus,
      advanceCommitted: true,
    });

    nextPrefixLastLogits = computeHeadLogitsFp32(bonusBackbone.finalHidden, weights.arHead, 1, d, V);
    kPendOut = 0;

    totalActiveRows += 1;
    totalAttentionPairs += maskBonus.allowedPairs;
    callBreakdown.push(
      Object.freeze({
        callIndex: callBreakdown.length,
        role: 'hf_eager_commit_bonus',
        maskKind: 'M1',
        cachedPrefixLen: bonusPos,
        activeRows: 1,
        allowedPairs: maskBonus.allowedPairs,
        drafterLoraActive: false,
        row0LayerNlLive: true,
      }),
    );
  } else {
    // Paper-Optimal lazy `III-A` / `III-B`: retain strictly `+a` materialized KV slots;
    // `bonusTokenId` remains pending (`k_pend = 1`) for the next round's Row 0!
    kPendOut = 1;
    if (tCurr + a < kvCache.capacity) {
      kvCache.tokenIds[tCurr + a] = bonusTokenId;
    }
    kvCache.committedLen = committedLenEnd;
  }

  const kvMaterializedEnd = kvCache.materializedLen;
  const forwardCallCount: 2 | 3 = callBreakdown.length === 3 ? 3 : 2;
  const pairParity = tCurr >= 1 ? computeModeCPairParity(tCurr, lPrime) : null;
  const row0LogitsMaxAbs = computeMaxAbsFp32(row0Logits);

  const divergence = buildDivergenceMetadata({
    schedule,
    drafterMode,
    terminalMapBypass,
    preRoundIncomingBonusFlushed: preRoundFlushCall !== null,
  });

  const coord: SigmaExecutionCoord = createExecutionCoord({
    modelScale: weights.scale,
    weightHash: weights.weightHash,
    mode: 'C',
    windowIndex: roundIndex,
    stepIndex: 0,
    gamma: gamma1,
    streamBranch: 'R',
    committedLen: committedLenEnd,
    kvMaterializedLen: kvMaterializedEnd,
    layerIndex: nL,
    slotIndex: Math.min(a, lPrime - 1),
    branchId: kvCache.branchId,
    trajectorySource: 'ExactMiniature',
  });

  return {
    roundIndex,
    scale: weights.scale,
    weightHash: weights.weightHash,
    schedule,
    drafterMode,
    blockSize: lPrime,
    committedLenStart,
    kvMaterializedStart,
    kPendIn,
    incomingBonusTokenId,
    kPendOut,
    draftNoiseZ1,
    draftReadout,
    draftTokenIds,
    verifyLogits,
    scissor,
    forwardCallCount,
    totalActiveRows,
    totalAttentionPairs,
    pass1Row0LayerNlLive,
    committedLenEnd,
    kvMaterializedEnd,
    gamma1,
    row0Logits,
    vStarLogits,
    vStarTokenIds: scissor.verifyArgmaxIds,
    bonusTokenId,
    acceptedLen: a,
    evictedLen: scissor.evictedLen,
    stepGainMu: scissor.stepGainMu,
    alMetric: scissor.alMetric,
    zeroAcceptBonusWireActive: scissor.zeroAcceptBonusWireActive,
    activeRows: totalActiveRows,
    attentionPairs: totalAttentionPairs,
    callCount: forwardCallCount,
    tHist: kvMaterializedStart,
    tCurr,
    vocabSize: V,
    coord,
    nextPrefixLastLogits,
    row0LayerNlPrunedTestActive: zeroOutRow0LayerNLTest,
    row0LogitsMaxAbs,
    pairParity,
    callBreakdown: Object.freeze(callBreakdown),
    preRoundFlushCall,
    divergence,
    kvCache,
  };
}

// ============================================================================
// 3. PROMPT PREFILL & MULTI-ROUND SEQUENCE HELPERS
// ============================================================================

/**
 * Prefills a prompt into `kvCache` for Mode C self-speculative decoding:
 *   - Default (`deferLastToken = false`): encodes all `P` prompt tokens via causal `M1` with
 *     `keepLastRowLive = true` (pruning Layer-`N_L` on `0..P-2` when `policy.pruneLayerNL === true`)
 *     and returns `prefixLastLogits = arHead(h_{P-1}^{(N_L)})` ready for Round 1 (`k_pend = 0`).
 *   - Lazy mode (`deferLastToken = true`): encodes `0..P-2` into `kvCache` (`pruneLayerNL` active on all
 *     `P - 1` rows) and leaves `prompt[P - 1]` pending (`k_pend = 1`) for immediate fused `M_III_A` / `III-B`.
 */
export function prefillModeCPrompt(
  promptTokenIds: ArrayLike<number>,
  kvCache: SigmaKvCacheSlab,
  weights: SigmaWeights,
  opts?: SigmaModeCPrefillOptions,
): SigmaModeCPrefillResult {
  validateKvCacheCompat(kvCache, weights);
  const promptLen = promptTokenIds.length;
  if (promptLen < 1) {
    throw new RangeError('prefillModeCPrompt requires at least 1 prompt token.');
  }

  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const V = cfg.vocabSize;
  for (let i = 0; i < promptLen; i++) {
    assertValidTokenId(promptTokenIds[i], V, `promptTokenIds[${i}]`);
  }

  const policy = opts?.policy ?? SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
  const deferLastToken = opts?.deferLastToken === true;

  if (deferLastToken) {
    const prefixCount = promptLen - 1;
    let allowedPairs = 0;
    let prunedRowCount = 0;
    if (prefixCount > 0) {
      const prefixSlice = new Int32Array(prefixCount);
      for (let i = 0; i < prefixCount; i++) {
        prefixSlice[i] = promptTokenIds[i];
      }
      const enc = encodeCleanTokensToKvCache(prefixSlice, kvCache, weights, {
        pruneLayerNL: policy.pruneLayerNL,
        keepLastRowLive: false,
        ropeTables: opts?.ropeTables,
        chunkSize: opts?.chunkSize,
        requestGenId: opts?.requestGenId,
      });
      allowedPairs = enc.allowedPairs;
      prunedRowCount = enc.prunedRowCount;
    }

    const pendingBonusTokenId = promptTokenIds[promptLen - 1];
    if (kvCache.materializedLen < kvCache.capacity) {
      kvCache.tokenIds[kvCache.materializedLen] = pendingBonusTokenId;
    }
    kvCache.committedLen = kvCache.materializedLen + 1;

    return {
      kvCache,
      promptLen,
      materializedLen: kvCache.materializedLen,
      committedLen: kvCache.committedLen,
      kPend: 1,
      pendingBonusTokenId,
      prefixLastLogits: null,
      allowedPairs,
      prunedRowCount,
    };
  }

  const enc = encodeCleanTokensToKvCache(promptTokenIds, kvCache, weights, {
    pruneLayerNL: policy.pruneLayerNL,
    keepLastRowLive: true,
    ropeTables: opts?.ropeTables,
    chunkSize: opts?.chunkSize,
    requestGenId: opts?.requestGenId,
  });

  if (enc.backbone === null) {
    throw new Error('Internal error: non-empty prompt prefill returned null backbone result.');
  }

  const lastHidden = enc.backbone.finalHidden.subarray((promptLen - 1) * d, promptLen * d);
  const prefixLastLogits = computeHeadLogitsFp32(lastHidden, weights.arHead, 1, d, V);

  return {
    kvCache,
    promptLen,
    materializedLen: kvCache.materializedLen,
    committedLen: kvCache.committedLen,
    kPend: 0,
    pendingBonusTokenId: null,
    prefixLastLogits,
    allowedPairs: enc.allowedPairs,
    prunedRowCount: enc.prunedRowCount,
  };
}

/**
 * Executes `numRounds` consecutive Mode C rounds, threading `pendingBonusTokenId` (for `III-A`/`III-B`)
 * or `prefixLastLogits` (for `hf_eager`) across round boundaries.
 */
export function runModeCSequence(opts: SigmaModeCSequenceOptions): SigmaModeCSequenceResult {
  const numRounds = assertPositiveInt(opts.numRounds, 'numRounds');
  const policy = opts.policy ?? SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
  const schedule: SigmaModeCSchedule = opts.schedule ?? policy.modeCSchedule;
  const drafterMode: SigmaModeCDrafterMode = opts.drafterMode ?? policy.modeCDrafter;
  const lPrime = assertPositiveInt(opts.blockSize ?? opts.weights.config.blockSize, 'blockSize');

  const rounds: SigmaModeCRoundResultEx[] = new Array<SigmaModeCRoundResultEx>(numRounds);
  const emittedList: number[] = [];

  let curPendingBonus: number | null =
    opts.initialPendingBonusTokenId === undefined ? null : opts.initialPendingBonusTokenId;
  let curPrefixLastLogits: Float32Array | null =
    opts.initialPrefixLastLogits === undefined ? null : opts.initialPrefixLastLogits;

  let totalAcceptedDrafts = 0;
  let totalEvictedDrafts = 0;
  let totalForwardCalls = 0;
  let totalActiveRows = 0;
  let totalAttentionPairs = 0;

  for (let r = 0; r < numRounds; r++) {
    const roundRes = runModeCRound({
      weights: opts.weights,
      kvCache: opts.kvCache,
      policy,
      schedule,
      drafterMode,
      pendingBonusTokenId: curPendingBonus,
      prefixLastLogits: curPrefixLastLogits,
      blockSize: lPrime,
      roundIndex: r + 1,
      gamma1: opts.gamma1,
      gammaBounds: opts.gammaBounds,
      disableOutputPrior: opts.disableOutputPrior,
      terminalMapBypass: opts.terminalMapBypass,
      seed: opts.seed,
      prng: opts.prng,
      draftNoiseZ1: opts.perRoundNoises?.[r],
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      requestGenId: opts.requestGenId,
      cancellation: opts.cancellation,
    });

    rounds[r] = roundRes;
    for (let i = 0; i < roundRes.scissor.emittedTokenIds.length; i++) {
      emittedList.push(roundRes.scissor.emittedTokenIds[i]);
    }

    totalAcceptedDrafts += roundRes.acceptedLen;
    totalEvictedDrafts += roundRes.evictedLen;
    totalForwardCalls += roundRes.callCount;
    totalActiveRows += roundRes.activeRows;
    totalAttentionPairs += roundRes.attentionPairs;

    if (schedule === 'hf_eager') {
      curPendingBonus = null;
      curPrefixLastLogits = roundRes.nextPrefixLastLogits;
    } else {
      curPendingBonus = roundRes.bonusTokenId;
      curPrefixLastLogits = null;
    }
  }

  const totalEmittedTokens = emittedList.length;
  return {
    scale: opts.weights.scale,
    weightHash: opts.weights.weightHash,
    schedule,
    drafterMode,
    blockSize: lPrime,
    rounds: Object.freeze(rounds),
    emittedTokenIds: Int32Array.from(emittedList),
    totalEmittedTokens,
    totalAcceptedDrafts,
    totalEvictedDrafts,
    meanAlMetric: totalAcceptedDrafts / numRounds,
    meanStepGainMu: totalEmittedTokens / numRounds,
    totalForwardCalls,
    totalActiveRows,
    totalAttentionPairs,
    finalPendingBonusTokenId: curPendingBonus,
    finalPrefixLastLogits: curPrefixLastLogits,
    kvCache: opts.kvCache,
  };
}

// ============================================================================
// 4. `O(T)` PERSISTENT KV VS. `O(L')` TRANSIENT LATENT RATIO METRICS (`C-5`, `S24`)
// ============================================================================

/**
 * Computes exact Mode C persistent `O(T)` KV vs. transient `O(L')` latent ratios parameterized
 * by persistent KV byte width `b_hist in {1, 2, 4} B` (`C-5`, `S24`, Audit §5.4):
 *   - Production per-token element ratio: `3,328x` (3B) / `4,352x` (8B).
 *   - Miniature per-token element ratio: `26x` (C1) / `34x` (C2).
 */
export function computeModeCKvToLatentMetrics(
  scale: SigmaModelScale,
  contextLenT: number,
  bHistBytes: SigmaKvHistBytes = 2,
  blockSize?: number,
): SigmaModeCKvToLatentMetrics {
  const T = assertNonNegativeInt(contextLenT, 'contextLenT');
  const prod = SIGMA_PROD_CONFIGS[scale];
  const mini = SIGMA_MINI_CONFIGS[scale];
  const lPrime = assertPositiveInt(blockSize ?? prod.blockSize, 'blockSize');

  const prodKvElemsPerToken = 2 * prod.numHiddenLayers * prod.kvProjOutDim;
  const miniKvElemsPerToken = 2 * mini.numHiddenLayers * mini.kvProjOutDim;
  const prodPersistentKvBytes = prodKvElemsPerToken * T * bHistBytes;
  const transientLatentFp32Bytes = lPrime * prod.latentDim * 4;
  const transientLatentFp64Bytes = lPrime * prod.latentDim * 8;

  return Object.freeze({
    scale,
    contextLenT: T,
    blockSize: lPrime,
    bHistBytes,
    prodPerTokenElementRatio: prod.kvToLatentElementRatio,
    miniPerTokenElementRatio: miniKvElemsPerToken / mini.latentDim,
    prodPersistentKvBytes,
    transientLatentFp32Bytes,
    transientLatentFp64Bytes,
    prodByteRatioVsFp32Latent: prodPersistentKvBytes / transientLatentFp32Bytes,
    prodByteRatioVsFp64Latent: prodPersistentKvBytes / transientLatentFp64Bytes,
  });
}
