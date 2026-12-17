/**
 * Paper-Only `FP64` Single-Block `M5` 3-Term Variational NELBO (Mode D), Cooperative `<= 8 ms`/Slice
 * `4L` Chunk Runner, Monotonic `requestGenId` Cancellation, Honest Uncertainty Estimators (Guard #3),
 * Untied Stream-1 Causal NLL Bipolar `Delta_cross` Comparator (`A-58`), and `A-59` Multi-Candidate
 * Char-Length Ranker (`src/sigma/modeD.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§5.7, §6.2, §10.2, §13.1, §14 `C-3`).
 *
 * Binding invariants:
 *   - 100% clean-room pure TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 *   - Single-block `M5` scoring over arbitrary `L_cand >= 1` (`8 | 16 | 32` or `L_cand != L'`), ZERO `L'`-chunking!
 *   - Guard #2: `K_rec = 8` draws sample `q(z_0 | r) = N(alpha_0 * e_clean, sigma_0^2 * I)` at the
 *     finite learned `gamma_0` endpoint (`sigma_0 = sqrt(sigmoid(gamma_0)) > 0`, NEVER zero-noise!).
 *   - Guard #3: Single-run Welford SE over shared-offset stratified draws is strictly badged
 *     `'i.i.d. diagnostic approximation'`; exact unbiased variance & `replicateSe` require `R >= 2`
 *     independent stratified offsets `u_1 .. u_R ~ Uniform(0, 1)`.
 *   - Guard #6: Every backbone forward runs through `initLayerChunkState` / `stepLayerChunk(..., 4)` /
 *     `finalizeLayerChunkState` from `forward.ts`, yielding cooperatively on elapsed wall time
 *     (`<= sliceBudgetMs`, default `8 ms`) with `requestGenId` cancellation suppressing ALL stale writes
 *     and callbacks. Synchronous `runModeDSync` and cooperative `runModeDCooperative` execute the exact
 *     same `4L` state machine -> guaranteed bit-exact (`0 ULP`) parity!
 *   - Mode-D exclusive `SNR'(t)` guard strictly enforced via `computeModeDSnrPrimeFp64(evalRes, 'D')`.
 *   - Exact contraction & forward-pass counts (`K_diff = 128`, `K_rec = 8`):
 *       - `kappa_fb = 2` (`C-3` default): `256 + 8 = 264` `p @ E_tilde` contractions / `272` backbone passes.
 *       - `kappa_fb = 1`: `128 + 0 = 128` `p @ E_tilde` contractions / `136` backbone passes.
 */

import { buildSigmaAttentionMask } from './attention';
import {
  appendKvCacheSlab,
  assembleLayer0Continuous,
  createKvCacheSlab,
  embedCleanTokens,
  finalizeLayerChunkState,
  initLayerChunkState,
  stepLayerChunk,
  type SigmaBackboneForwardResult,
  type SigmaLayerChunkRunnerState,
} from './forward';
import { createSigmaPrng, deriveSigmaSeed } from './prng';
import {
  computeHeadLogitsFp32,
  denseReadoutFp64Acc,
  type SigmaDenseReadoutResult,
} from './readout';
import {
  alphaFromGammaFp64,
  computeDeltaVarFp64,
  computeModeDSnrPrimeFp64,
  computePriorLossFp64,
  evalBernsteinDeCasteljauFp64,
  evalLegacyMlpScheduleFp64,
  sigmaFromGammaFp64,
} from './schedule';
import { decodeSigmaTokens } from './spec';
import type {
  SigmaCancellationToken,
  SigmaExecutionPolicy,
  SigmaKvCacheSlab,
  SigmaLegacyMlpWeights,
  SigmaMaskMatrix,
  SigmaModeDDiffDrawTelemetry,
  SigmaModeDOptions,
  SigmaModeDProgress,
  SigmaModeDRankCandidate,
  SigmaModeDResult,
  SigmaModelScale,
  SigmaRopeTables,
  SigmaScheduleEval,
  SigmaScheduleKind,
  SigmaWeights,
  SigmaZeroOutPrunedRowMask,
} from './types';

// ============================================================================
// LOCKED MODE D CONSTANTS & GUARD BADGES (`C-3`, GUARDS #2, #3, #6)
// ============================================================================

export const SIGMA_MODE_D_DEFAULT_K_DIFF = 128 as const;
export const SIGMA_MODE_D_DEFAULT_K_REC = 8 as const;
export const SIGMA_MODE_D_DEFAULT_KAPPA_FB = 2 as const;
export const SIGMA_MODE_D_DEFAULT_CANDIDATE_LEN = 8 as const;
export const SIGMA_MODE_D_DEFAULT_SLICE_BUDGET_MS = 8 as const;
export const SIGMA_MODE_D_DEFAULT_CHUNK_LAYERS = 4 as const;
export const SIGMA_MODE_D_DEFAULT_REPLICATES = 4 as const;
export const SIGMA_MODE_D_SHUFFLE_TOLERANCE = 1e-14 as const;

/** Guard #3 mandatory diagnostic label for single-run Welford SE over shared-offset stratified draws. */
export const SIGMA_MODE_D_WELFORD_BADGE = 'i.i.d. diagnostic approximation' as const;

/** Guard #2 mandatory endpoint disclosure label (NEVER zero-noise!). */
export const SIGMA_MODE_D_ENDPOINT_LABEL =
  'minimum-noise t=0 endpoint at finite learned gamma_0 (sigma_0 > 0)' as const;

// ============================================================================
// EXPORTED TYPES, OPTION CONTRACTS & RESULT INTERFACES
// ============================================================================

/** Monotonic generation-ID gate cancelling all prior in-flight cooperative Mode D runs (Guard #6). */
export interface SigmaRequestGenGate {
  /** Current monotonic generation ID. */
  currentGenId(): number;
  /** Advances generation ID (invalidating all earlier tokens) and returns a fresh cancellation token. */
  nextToken(): SigmaCancellationToken;
  /** Advances generation ID without issuing a token, cancelling all active work. */
  cancelAll(): number;
  /** Returns `true` iff `requestGenId` matches the current active generation. */
  isActive(requestGenId: number): boolean;
}

/** Injectable clock & cooperative turn-yielding hooks for deterministic testing & headless CI. */
export interface SigmaModeDSchedulerHooks {
  /** High-resolution monotonic clock in milliseconds (defaults to `performance.now()` or `Date.now()`). */
  readonly now?: () => number;
  /** Cooperative macrotask turn yield (defaults to `setTimeout(resolve, 0)`). */
  readonly yieldTurn?: () => Promise<void>;
}

/** Complete execution options for Mode D (`runModeDSync`, `runModeDCooperative`, `runModeDReplicateSE`). */
export interface SigmaModeDRunOptions extends SigmaModeDOptions, SigmaModeDSchedulerHooks {
  /** Co-resident `C1` (`3b`, 26L) or `C2` (`8b`, 34L) miniature weights. */
  readonly weights: SigmaWeights;
  /**
   * Optional clean prefix token IDs (`promptIds`, length `T_p >= 0`).
   * If `kvCache` is omitted, materialized once into an internal read-only `M1` KV cache.
   */
  readonly promptTokenIds?: Int32Array | readonly number[];
  /** Alias for `promptTokenIds`. */
  readonly promptIds?: Int32Array | readonly number[];
  /**
   * Optional pre-materialized `M1` KV cache slab of the clean prefix (length `T_p`).
   * Strictly read-only — NEVER mutated by Mode D!
   */
  readonly kvCache?: SigmaKvCacheSlab | null;
  /** Optional execution policy (honors `disableOutputPrior` and `pruneLayerNL` on internal prefill). */
  readonly policy?: SigmaExecutionPolicy;
  /** Optional `FP64` schedule endpoint override `[gamma_0, gamma_1]` (defaults to `weights.gammaBounds`). */
  readonly gammaBounds?: readonly [number, number];
  /** Optional Bernstein simplex increments override (defaults to `weights.bernsteinIncrements`). */
  readonly bernsteinIncrements?: Float64Array | readonly number[];
  /** Optional Legacy 1024-MLP schedule weights override (defaults to `weights.legacyMlp`). */
  readonly legacyMlp?: SigmaLegacyMlpWeights;
  /** Optional explicit stratified offset `u in (0, 1)` for deterministic single-run parity tests. */
  readonly stratifiedOffsetU?: number;
  /** Optional explicit `FP64`/`FP32` Gaussian noise buffers for diffusion draws (`length >= kDiff`). */
  readonly diffNoises?: readonly (Float64Array | Float32Array)[];
  /** Optional explicit `FP64`/`FP32` Gaussian noise buffers for reconstruction draws (`length >= kRec`). */
  readonly recNoises?: readonly (Float64Array | Float32Array)[];
  /** Optional custom RoPE tables (defaults to cached DeepSeek-V3 YaRN tables for `weights.config`). */
  readonly ropeTables?: SigmaRopeTables;
  /** Optional explicit `requestGenId` (overridden by `cancellation.requestGenId` when provided). */
  readonly requestGenId?: number;
}

export interface SigmaModeDDiffDrawTelemetryEx extends SigmaModeDDiffDrawTelemetry {
  /** Exact `FP64` signal scale `alpha(gamma_k)` at `t_k`. */
  readonly alpha: number;
  /** Exact `FP64` noise scale `sigma(gamma_k)` at `t_k`. */
  readonly sigma: number;
  /** Per-position diffusion integrand `d_{k,l} = -0.5 * SNR'(t_k) * ||e_pred[l] - e_clean[l]||_2^2`. */
  readonly perTokenIntegrand: Float64Array;
}

export interface SigmaModeDRecDrawTelemetry {
  readonly drawIndex: number;
  readonly gamma0: number;
  readonly alpha0: number;
  readonly sigma0: number;
  readonly ceTotal: number;
  readonly perTokenCe: Float64Array;
}

/**
 * Extended Mode D NELBO result strictly satisfying `SigmaModeDResult` (`src/sigma/types.ts`)
 * while exposing full per-position breakdowns, Guard #2 endpoint label, Guard #3 Welford badge,
 * bipolar `Delta_cross` non-inequality flags (`A-58`), and slice/chunk latency telemetry (Guard #6).
 */
export type SigmaModeDProvenance = Omit<SigmaModeDRunOptions,
  'weights' | 'kvCache' | 'now' | 'yieldTurn' | 'cancellation' | 'onProgress'>;

export interface SigmaModeDResultEx extends SigmaModeDResult {
  /** Detached input values, never callbacks, live slab or co-resident weights. */
  readonly drawInputs: SigmaModeDProvenance;
  /** Exact `FP64` signal scale `alpha_0 = sqrt(sigmoid(-gamma_0))` at finite learned `gamma_0`. */
  readonly alpha0: number;
  /** Guard #2 mandatory endpoint label (NEVER claims zero-noise!). */
  readonly endpointLabel: typeof SIGMA_MODE_D_ENDPOINT_LABEL;
  /** Active schedule parameterization (`'projected_bernstein'` | `'legacy_mlp'`). */
  readonly scheduleKind: SigmaScheduleKind;
  /** Whether `Op-LogitPost` output prior was active during `M5` readouts. */
  readonly outputPriorEnabled: boolean;
  /** Per-position diffusion loss `L_diff_perPos[l]`: `[L_cand]` (`FP64`). */
  readonly lDiffPerPos: Float64Array;
  /** Per-position reconstruction cross-entropy `L_rec_perPos[l]`: `[L_cand]` (`FP64`). */
  readonly lRecPerPos: Float64Array;
  /** Alias of `perTokenNelbo`: `(L_prior / L_cand) + L_rec_perPos[l] + L_diff_perPos[l]`. */
  readonly nelboPerPos: Float64Array;
  /** Alias of `causalNll` (Stream-1 untied `ar_head` exact causal NLL total). */
  readonly causalNllTotal: number;
  /** Alias of `perTokenCausalNll`: `[L_cand]` (`FP64`). */
  readonly causalNllPerPos: Float64Array;
  /** Alias of `perTokenBipolarDelta`: `nelboPerPos[l] - causalNllPerPos[l]` (`A-58`). */
  readonly deltaCrossPerPos: Float64Array;
  /** Total cross-stream gap `nelbo - causalNll` (signed; may be positive or negative!). */
  readonly deltaCrossTotal: number;
  /** True iff at least one position satisfies `deltaCrossPerPos[l] > 0`. */
  readonly hasPositiveDelta: boolean;
  /** Alias of `hasNegativeGapToken`: true iff at least one position satisfies `deltaCrossPerPos[l] < 0`. */
  readonly hasNegativeDelta: boolean;
  /** Structural witness proving Stream-2 `L_var` and untied Stream-1 `-log p_causal` obey NO universal `>=` inequality. */
  readonly isNonInequality: true;
  /** Alias of `welfordSeLabel`: `'i.i.d. diagnostic approximation'` (Guard #3). */
  readonly welfordUncertaintyBadge: typeof SIGMA_MODE_D_WELFORD_BADGE;
  /** Single-run diagnostic SE over the `K_rec` i.i.d. reconstruction endpoint draws. */
  readonly welfordRecSe: number;
  /** Exact `p @ E_tilde` contractions performed during `L_diff` (`kappaFb * kDiff`). */
  readonly diffContractionCount: number;
  /** Exact `p @ E_tilde` contractions performed during `L_rec` (`kappaFb === 2 ? kRec : 0`). */
  readonly recContractionCount: number;
  /** Exact `M5` backbone forward passes performed during `L_diff` (`kappaFb * kDiff`). */
  readonly diffForwardPasses: number;
  /** Exact `M5` backbone forward passes performed during `L_rec` (`kappaFb * kRec`). */
  readonly recForwardPasses: number;
  /** Exact permutation order in which `L_diff` strata were executed and summed. */
  readonly executionOrder: Int32Array;
  readonly diffDraws: readonly SigmaModeDDiffDrawTelemetryEx[];
  readonly recDraws: readonly SigmaModeDRecDrawTelemetry[];
  /** Number of independent replicates pooled into this result (`1` for single run, `R` for replicate run). */
  readonly numReplicates: number;
  /** Per-replicate stratified offsets `u_0 .. u_{R-1}`. */
  readonly replicateOffsetsU: readonly number[];
  /** Unbiased sample variance `s^2` across `R >= 2` replicates (`null` if `R === 1`). */
  readonly replicateSampleVariance: number | null;
  /** Maximum elapsed wall time of any single indivisible `4L` layer chunk (ms). */
  readonly maxChunkMs: number;
  /** Number of cooperative elapsed-time slices executed. */
  readonly sliceCount: number;
  /** Number of cooperative turn yields executed (`0` for synchronous runs). */
  readonly yieldCount: number;
}

/** Result of `verifyDrawOrderShuffleInvariance(drawValues, seed)` (Guard #3). */
export interface SigmaModeDDrawOrderInvarianceResult {
  readonly seed: number;
  readonly count: number;
  readonly permutation: Int32Array;
  readonly originalSum: number;
  readonly shuffledSum: number;
  readonly originalKahanSum: number;
  readonly shuffledKahanSum: number;
  readonly originalMean: number;
  readonly shuffledMean: number;
  readonly originalKahanMean: number;
  readonly shuffledKahanMean: number;
  readonly absDiffStandardSum: number;
  readonly absDiffKahanSum: number;
  readonly absDiffStandardMean: number;
  readonly absDiffKahanMean: number;
  readonly relDiffStandard: number;
  readonly relDiffKahan: number;
  readonly maxNormalizedDiff: number;
  readonly tolerance: number;
  readonly passed: boolean;
}

/** Result of `runModeDReplicateSE` / `runModeDReplicateSESync` (`R` independent stratified offsets, Guard #3). */
export interface SigmaModeDReplicateSEResult {
  readonly scale: SigmaModelScale;
  readonly weightHash: string;
  readonly candidateLen: number;
  readonly promptLen: number;
  readonly kappaFb: 1 | 2;
  readonly kDiff: number;
  readonly kRec: number;
  readonly replicates: number;
  readonly replicateOffsetsU: readonly number[];
  readonly replicateNelbos: readonly number[];
  readonly replicateLDiffs: readonly number[];
  readonly replicateLRecs: readonly number[];
  readonly replicateResults: readonly SigmaModeDResultEx[];
  readonly pooledResult: SigmaModeDResultEx;
  readonly lPrior: number;
  readonly causalNll: number;
  readonly meanNelbo: number;
  readonly meanLDiff: number;
  readonly meanLRec: number;
  /** Exact unbiased sample variance `s^2 = (1 / (R - 1)) * sum_r (Y_r - mean)^2` (`0` if `R < 2`). */
  readonly sampleVariance: number;
  /** Sample standard deviation `sqrt(sampleVariance)` across replicates. */
  readonly sampleStd: number;
  /** Exact unbiased replicate standard error of the pooled mean `sqrt(sampleVariance / R)` (`0` if `R < 2`). */
  readonly replicateSe: number;
  /** `replicateSe` when `R >= 2`, `null` when `R === 1`. */
  readonly replicateSeUnbiased: number | null;
  readonly lDiffSampleVariance: number;
  readonly lDiffReplicateSe: number;
  readonly lRecSampleVariance: number;
  readonly lRecReplicateSe: number;
  readonly cancelled: boolean;
  readonly requestGenId: number;
  readonly maxSliceMs: number;
  readonly maxChunkMs: number;
}

/** Input candidate entry for `A-59` multi-candidate char-length ranking (`L_cand` may differ from `L'`). */
export interface SigmaModeDCandidateInput {
  readonly id?: string;
  readonly label?: string;
  readonly tokenIds: Int32Array | readonly number[];
  readonly text?: string;
  readonly charLength?: number;
}

export interface SigmaModeDRankOptions extends Omit<SigmaModeDRunOptions, 'candidateTokenIds'> {
  /** Ascending ranking key (default `'nelboPerChar'` per `A-59`). */
  readonly rankBy?: 'nelboPerChar' | 'nelboPerToken' | 'nelboTotal';
}

export interface SigmaModeDRankCandidateEx extends SigmaModeDRankCandidate {
  readonly result: SigmaModeDResultEx;
  /** 1-indexed ascending rank (`1` = best / lowest score). */
  readonly rank: number;
  readonly nelboTotal: number;
  readonly nelboPerToken: number;
  readonly causalNllTotal: number;
  readonly causalNllPerToken: number;
  readonly deltaCrossTotal: number;
  /** True when `tokenLength !== weights.config.blockSize` (`L_cand != L'`, proving zero `L'`-chunking). */
  readonly candidateLenDiffersFromBlockSize: boolean;
}

export type SigmaModeDRankSyncResult = readonly SigmaModeDRankCandidateEx[] & {
  readonly cancelled: boolean;
  readonly requestGenId: number;
};

export interface SigmaModeDRankCooperativeResult {
  readonly candidates: readonly SigmaModeDRankCandidateEx[];
  readonly cancelled: boolean;
  readonly requestGenId: number;
  readonly maxSliceMs: number;
}

/** On-demand `A-60` drilldown reconstruction for a single Mode D diffusion draw `(t_k, z_{t_k})`. */
export interface SigmaModeDDrawDrilldownResult {
  readonly finalHidden: Float32Array;
  readonly drawIndex: number;
  readonly replicateIndex: number;
  readonly t: number;
  readonly gamma: number;
  readonly alpha: number;
  readonly sigma: number;
  readonly snrPrime: number;
  readonly eClean: Float64Array;
  readonly zT: Float64Array;
  readonly ePred: Float64Array;
  readonly readoutPass1: SigmaDenseReadoutResult;
  readonly readoutPass2: SigmaDenseReadoutResult | null;
  readonly integrand: number;
  readonly perTokenMse: Float64Array;
  readonly perTokenIntegrand: Float64Array;
}

// ============================================================================
// PURE HELPERS: VALIDATION, CLOCK/YIELD, NEUMAIER-KAHAN SUM & WELFORD STATS
// ============================================================================

function assertPositiveInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 1) {
    throw new RangeError(`Invalid ${name} ${String(value)}: expected integer >= 1.`);
  }
  return value;
}

function assertNonNegativeFinite(value: number, name: string): number {
  if (!Number.isFinite(value) || value < 0.0) {
    throw new RangeError(`Invalid ${name} ${String(value)}: expected finite number >= 0.`);
  }
  return value;
}

function defaultNowMs(): number {
  const perf = (globalThis as { readonly performance?: { now(): number } }).performance;
  if (perf !== undefined && typeof perf.now === 'function') {
    return perf.now();
  }
  return Date.now();
}

function defaultYieldTurn(): Promise<void> {
  const sched = (
    globalThis as { readonly setTimeout?: (cb: () => void, ms: number) => unknown }
  ).setTimeout;
  if (typeof sched === 'function') {
    return new Promise<void>((resolve) => {
      sched(resolve, 0);
    });
  }
  return Promise.resolve();
}

/**
 * Creates a monotonic `requestGenId` cancellation gate (Guard #6).
 * Every call to `nextToken()` or `cancelAll()` immediately invalidates all prior tokens.
 */
export function createRequestGenGate(initialGenId = 0): SigmaRequestGenGate {
  if (!Number.isInteger(initialGenId) || initialGenId < 0) {
    throw new RangeError(
      `Invalid initialGenId ${String(initialGenId)}: expected integer >= 0.`,
    );
  }
  let activeGenId = initialGenId;

  return {
    currentGenId(): number {
      return activeGenId;
    },
    nextToken(): SigmaCancellationToken {
      activeGenId += 1;
      const tokenGenId = activeGenId;
      return Object.freeze({
        requestGenId: tokenGenId,
        isCancelled(): boolean {
          return activeGenId !== tokenGenId;
        },
      });
    },
    cancelAll(): number {
      activeGenId += 1;
      return activeGenId;
    },
    isActive(requestGenId: number): boolean {
      return requestGenId === activeGenId;
    },
  };
}

/**
 * Creates an immutable `SigmaCancellationToken` backed by a caller-supplied predicate.
 */
export function createStaticCancellationToken(
  requestGenId: number,
  isCancelledFn: () => boolean,
): SigmaCancellationToken {
  return Object.freeze({
    requestGenId,
    isCancelled: isCancelledFn,
  });
}

/**
 * Improved Kahan-Babuška (Neumaier) compensated `FP64` summation.
 * Preserves low-order bits regardless of whether small terms precede huge terms or vice versa
 * (crucial when Mode D integrands `d_k` span 4–5 orders of magnitude across `t in (0, 1)`).
 */
export function kahanNeumaierSumFp64(
  values: Float64Array | readonly number[],
  order?: ArrayLike<number>,
): number {
  const n = order !== undefined ? order.length : values.length;
  let sum = 0.0;
  let comp = 0.0;
  for (let i = 0; i < n; i++) {
    const x = order !== undefined ? values[order[i]] : values[i];
    const t = sum + x;
    if (Math.abs(sum) >= Math.abs(x)) {
      comp += (sum - t) + x;
    } else {
      comp += (x - t) + sum;
    }
    sum = t;
  }
  return sum + comp;
}

interface NeumaierAccumulator {
  sum: number;
  comp: number;
}

function createNeumaierAccumulator(): NeumaierAccumulator {
  return { sum: 0.0, comp: 0.0 };
}

function addNeumaier(acc: NeumaierAccumulator, x: number): void {
  const t = acc.sum + x;
  if (Math.abs(acc.sum) >= Math.abs(x)) {
    acc.comp += (acc.sum - t) + x;
  } else {
    acc.comp += (x - t) + acc.sum;
  }
  acc.sum = t;
}

function finalizeNeumaier(acc: NeumaierAccumulator): number {
  return acc.sum + acc.comp;
}

interface WelfordAccumulator {
  count: number;
  mean: number;
  m2: number;
}

function createWelfordAccumulator(): WelfordAccumulator {
  return { count: 0, mean: 0.0, m2: 0.0 };
}

function updateWelford(acc: WelfordAccumulator, x: number): void {
  acc.count += 1;
  const delta = x - acc.mean;
  acc.mean += delta / acc.count;
  const delta2 = x - acc.mean;
  acc.m2 += delta * delta2;
}

function welfordSampleVariance(acc: WelfordAccumulator): number {
  if (acc.count < 2) {
    return 0.0;
  }
  return Math.max(0.0, acc.m2 / (acc.count - 1));
}

function welfordStandardError(acc: WelfordAccumulator): number {
  if (acc.count < 2) {
    return 0.0;
  }
  return Math.sqrt(welfordSampleVariance(acc) / acc.count);
}

function computeCrossEntropyFp64(
  logits: Float32Array,
  targetIds: Int32Array,
  seqLen: number,
  vocabSize: number,
  perTokenOut: Float64Array,
): number {
  let totalCe = 0.0;
  for (let l = 0; l < seqLen; l++) {
    const targetId = targetIds[l];
    const base = l * vocabSize;
    let maxLogit = logits[base];
    let bestIdx = 0;
    for (let v = 1; v < vocabSize; v++) {
      const val = logits[base + v];
      if (val > maxLogit) {
        maxLogit = val;
        bestIdx = v;
      }
    }
    // Exclude the single `bestIdx` (exp(0) === 1) and evaluate `log1p(sumOtherExp)` so high-SNR
    // `gamma_0` endpoints with `sumOtherExp < 2^-53` (e.g. `1e-74` at MS-SUSReg 3B) never
    // collapse to false exact `0.0` via `1.0 + tiny === 1.0`.
    let sumOtherExp = 0.0;
    for (let v = 0; v < vocabSize; v++) {
      if (v === bestIdx) {
        continue;
      }
      sumOtherExp += Math.exp(logits[base + v] - maxLogit);
    }
    const targetGap = targetId === bestIdx ? 0.0 : maxLogit - logits[base + targetId];
    const ce = Math.max(0.0, targetGap + Math.log1p(sumOtherExp));
    perTokenOut[l] = ce;
    totalCe += ce;
  }
  return totalCe;
}

function validateAndCopyTokenIds(
  ids: Int32Array | readonly number[],
  vocabSize: number,
  name: string,
  requireNonEmpty: boolean,
): Int32Array {
  const n = ids.length;
  if (requireNonEmpty && n < 1) {
    throw new RangeError(`${name} must contain at least 1 token.`);
  }
  const out = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const tok = ids[i];
    if (!Number.isInteger(tok) || tok < 0 || tok >= vocabSize) {
      throw new RangeError(
        `Invalid ${name}[${i}] = ${String(tok)}: expected integer in [0, ${vocabSize - 1}].`,
      );
    }
    out[i] = tok;
  }
  return out;
}

function validateDrawOrderPermutation(
  perm: readonly number[] | undefined,
  kDiff: number,
  baseSeed: number,
): Int32Array {
  if (perm === undefined) {
    const order = new Int32Array(kDiff);
    for (let k = 0; k < kDiff; k++) {
      order[k] = k;
    }
    const shufflePrng = createSigmaPrng(deriveSigmaSeed(baseSeed, 'modeD_draw_order', kDiff));
    for (let i = kDiff - 1; i > 0; i--) {
      const j = Math.floor(shufflePrng.nextFloat64() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    return order;
  }
  if (perm.length !== kDiff) {
    throw new RangeError(
      `drawOrderPermutation length (${perm.length}) must equal kDiff (${kDiff}).`,
    );
  }
  const seen = new Uint8Array(kDiff);
  const out = new Int32Array(kDiff);
  for (let i = 0; i < kDiff; i++) {
    const idx = perm[i];
    if (!Number.isInteger(idx) || idx < 0 || idx >= kDiff || seen[idx] !== 0) {
      throw new RangeError(
        `Invalid drawOrderPermutation: must be a bijection of 0..${kDiff - 1} (failed at index ${i}, value ${String(idx)}).`,
      );
    }
    seen[idx] = 1;
    out[i] = idx;
  }
  return out;
}

function validatePromptSources(opts: SigmaModeDRankOptions): void {
  const { promptTokenIds: a, promptIds: b, kvCache: kv } = opts;
  if (a && b && (a.length !== b.length || a.some((id, i) => b[i] !== id))) {
    throw new RangeError('Conflicting prompt aliases');
  }
  if (!kv) return;
  validateKvCacheCompat(kv, opts.weights);
  const ids = a ?? b;
  if (kv.committedLen !== kv.materializedLen || (ids && ids.length !== kv.materializedLen))
    throw new RangeError('Mode D requires a complete prompt matching KV length');
  for (let i = 0; i < kv.materializedLen; i++) {
    if (kv.positionIds[i] !== i || (ids && ids[i] !== kv.tokenIds[i]))
      throw new RangeError('Mode D prompt does not match KV positions or token IDs');
  }
}

function validateKvCacheCompat(kvCache: SigmaKvCacheSlab, weights: SigmaWeights): void {
  if (kvCache.weightHash !== weights.weightHash)
    throw new RangeError('Mode D KV weight hash mismatch');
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

function buildCleanEmbeddingsFp64(
  candidateIds: Int32Array,
  eTilde: Float32Array,
  latentDim: number,
): Float64Array {
  const lCand = candidateIds.length;
  const eClean = new Float64Array(lCand * latentDim);
  for (let l = 0; l < lCand; l++) {
    const srcOff = candidateIds[l] * latentDim;
    const dstOff = l * latentDim;
    for (let j = 0; j < latentDim; j++) {
      eClean[dstOff + j] = eTilde[srcOff + j];
    }
  }
  return eClean;
}

function evalModeDSchedule(
  t: number,
  scheduleKind: SigmaScheduleKind,
  bernsteinIncrements: Float64Array | readonly number[],
  legacyMlp: SigmaLegacyMlpWeights,
  gammaBounds: readonly [number, number],
  latentDim: number,
): SigmaScheduleEval {
  if (scheduleKind === 'projected_bernstein') {
    return evalBernsteinDeCasteljauFp64(t, bernsteinIncrements, gammaBounds, latentDim);
  }
  return evalLegacyMlpScheduleFp64(t, legacyMlp, gammaBounds, latentDim);
}

// ============================================================================
// DRAW-ORDER SHUFFLE INVARIANCE VERIFIER (GUARD #3)
// ============================================================================

/**
 * Permutes `drawValues` with a deterministic seeded Fisher-Yates shuffle (`SigmaPrng`) and
 * re-sums in `FP64` using both standard left-to-right accumulation and Neumaier-Kahan compensated
 * accumulation, verifying `< tolerance` (`1e-14`) normalized invariance (Guard #3).
 */
export function verifyDrawOrderShuffleInvariance(
  drawValues: Float64Array | readonly number[],
  seed = 0x5164d00d,
  tolerance: number = SIGMA_MODE_D_SHUFFLE_TOLERANCE,
): SigmaModeDDrawOrderInvarianceResult {
  if (!Number.isFinite(tolerance) || tolerance <= 0.0) {
    throw new RangeError(`Invalid shuffle tolerance ${String(tolerance)}: expected finite > 0.`);
  }
  const n = drawValues.length;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(drawValues[i])) {
      throw new RangeError(`drawValues[${i}] is non-finite (${String(drawValues[i])}).`);
    }
  }

  const permutation = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    permutation[i] = i;
  }

  // Deterministic seeded Fisher-Yates shuffle via SigmaPrng (zero Math.random).
  const prng = createSigmaPrng(seed);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(prng.nextFloat64() * (i + 1));
    const tmp = permutation[i];
    permutation[i] = permutation[j];
    permutation[j] = tmp;
  }

  let originalSum = 0.0;
  let shuffledSum = 0.0;
  for (let i = 0; i < n; i++) {
    originalSum += drawValues[i];
    shuffledSum += drawValues[permutation[i]];
  }

  const originalKahanSum = kahanNeumaierSumFp64(drawValues);
  const shuffledKahanSum = kahanNeumaierSumFp64(drawValues, permutation);

  const invN = n > 0 ? 1.0 / n : 0.0;
  const originalMean = originalSum * invN;
  const shuffledMean = shuffledSum * invN;
  const originalKahanMean = originalKahanSum * invN;
  const shuffledKahanMean = shuffledKahanSum * invN;

  const absDiffStandardSum = Math.abs(originalSum - shuffledSum);
  const absDiffKahanSum = Math.abs(originalKahanSum - shuffledKahanSum);
  const absDiffStandardMean = Math.abs(originalMean - shuffledMean);
  const absDiffKahanMean = Math.abs(originalKahanMean - shuffledKahanMean);

  const scaleSum = Math.max(1.0, Math.abs(originalKahanSum));
  const relDiffStandard = absDiffStandardSum / scaleSum;
  const relDiffKahan = absDiffKahanSum / scaleSum;
  const maxNormalizedDiff = Math.max(relDiffStandard, relDiffKahan);
  const passed = maxNormalizedDiff < tolerance;

  return Object.freeze({
    seed,
    count: n,
    permutation,
    originalSum,
    shuffledSum,
    originalKahanSum,
    shuffledKahanSum,
    originalMean,
    shuffledMean,
    originalKahanMean,
    shuffledKahanMean,
    absDiffStandardSum,
    absDiffKahanSum,
    absDiffStandardMean,
    absDiffKahanMean,
    relDiffStandard,
    relDiffKahan,
    maxNormalizedDiff,
    tolerance,
    passed,
  });
}

// ============================================================================
// UNIFIED RESUMABLE `4L`-CHUNKED MODE D EXECUTION DRIVER (SYNC == ASYNC 0 ULP)
// ============================================================================

interface ResolvedModeDConfig {
  readonly drawInputs: SigmaModeDProvenance;
  readonly weights: SigmaWeights;
  readonly promptTokenIds: Int32Array | null;
  readonly externalKvCache: SigmaKvCacheSlab | null;
  readonly promptLen: number;
  readonly candidateIds: Int32Array;
  readonly candidateLen: number;
  readonly eClean: Float64Array;
  readonly kappaFb: 1 | 2;
  readonly kDiff: number;
  readonly kRec: number;
  readonly numReplicates: number;
  readonly baseSeed: number;
  readonly drawOrder: Int32Array;
  readonly chunkLayers: number;
  readonly sliceBudgetMs: number;
  readonly scheduleKind: SigmaScheduleKind;
  readonly gammaBounds: readonly [number, number];
  readonly gamma0: number;
  readonly gamma1: number;
  readonly alpha0: number;
  readonly sigma0: number;
  readonly bernsteinIncrements: Float64Array | readonly number[];
  readonly legacyMlp: SigmaLegacyMlpWeights;
  readonly disableOutputPrior: boolean;
  readonly prunePrefillLayerNL: boolean;
  readonly explicitOffsetU: number | undefined;
  readonly diffNoises: readonly (Float64Array | Float32Array)[] | undefined;
  readonly recNoises: readonly (Float64Array | Float32Array)[] | undefined;
  readonly ropeTables: SigmaRopeTables | undefined;
  readonly requestGenId: number;
}

function resolveModeDConfig(
  opts: SigmaModeDRunOptions,
  overrideReplicates?: number,
): ResolvedModeDConfig {
  const { weights } = opts;
  const cfg = weights.config;
  const V = cfg.vocabSize;
  const dE = cfg.latentDim;

  const candidateIds = validateAndCopyTokenIds(
    opts.candidateTokenIds,
    V,
    'candidateTokenIds',
    true,
  );
  const candidateLen = candidateIds.length;

  validatePromptSources(opts);
  const rawPrompt = opts.promptTokenIds ?? opts.promptIds;
  const promptTokenIds =
    rawPrompt !== undefined
      ? validateAndCopyTokenIds(rawPrompt, V, 'promptTokenIds', false)
      : null;

  const externalKvCache = opts.kvCache ? structuredClone(opts.kvCache) : null;
  if (externalKvCache !== null) {
    validateKvCacheCompat(externalKvCache, weights);
    if (promptTokenIds !== null && promptTokenIds.length !== externalKvCache.materializedLen) {
      throw new RangeError(
        `promptTokenIds length (${promptTokenIds.length}) must match kvCache.materializedLen (${externalKvCache.materializedLen}).`,
      );
    }
  }
  const promptLen =
    externalKvCache !== null
      ? externalKvCache.materializedLen
      : promptTokenIds !== null
        ? promptTokenIds.length
        : 0;

  const kappaFb: 1 | 2 = opts.kappaFb ?? SIGMA_MODE_D_DEFAULT_KAPPA_FB;
  if (kappaFb !== 1 && kappaFb !== 2) {
    throw new RangeError(`Invalid kappaFb ${String(kappaFb)}: expected 1 or 2.`);
  }

  const kDiff = assertPositiveInt(opts.kDiff ?? cfg.modeDKDiff, 'kDiff');
  const kRec = assertPositiveInt(opts.kRec ?? cfg.modeDKRec, 'kRec');
  const numReplicates = assertPositiveInt(
    overrideReplicates ?? opts.numReplicates ?? 1,
    'numReplicates',
  );
  const chunkLayers = assertPositiveInt(
    opts.chunkLayers ?? cfg.cooperativeChunkLayers,
    'chunkLayers',
  );
  const sliceBudgetMs = assertNonNegativeFinite(
    opts.sliceBudgetMs ?? cfg.cooperativeSliceBudgetMs,
    'sliceBudgetMs',
  );

  const scheduleKind: SigmaScheduleKind = opts.scheduleKind ?? 'projected_bernstein';
  if (scheduleKind !== 'projected_bernstein' && scheduleKind !== 'legacy_mlp') {
    throw new RangeError(
      `Invalid scheduleKind "${String(scheduleKind)}": expected "projected_bernstein" or "legacy_mlp".`,
    );
  }
  const gammaBounds = opts.gammaBounds ?? weights.gammaBounds;
  const gamma0 = gammaBounds[0];
  const gamma1 = gammaBounds[1];
  if (!Number.isFinite(gamma0) || !Number.isFinite(gamma1) || gamma1 <= gamma0) {
    throw new RangeError(
      `Invalid gammaBounds [${String(gamma0)}, ${String(gamma1)}]: expected finite gamma_1 > gamma_0.`,
    );
  }

  const alpha0 = alphaFromGammaFp64(gamma0);
  const sigma0 = sigmaFromGammaFp64(gamma0);
  if (!(sigma0 > 0.0)) {
    throw new RangeError(
      `Mode D Guard #2 violation: sigma_0 must be strictly positive at finite gamma_0=${gamma0}.`,
    );
  }

  const baseSeed =
    opts.seed ?? deriveSigmaSeed(weights.seed, 'modeD', candidateLen, promptLen);
  const drawOrder = validateDrawOrderPermutation(opts.drawOrderPermutation, kDiff, baseSeed);

  if (opts.stratifiedOffsetU !== undefined) {
    if (
      !Number.isFinite(opts.stratifiedOffsetU) ||
      opts.stratifiedOffsetU <= 0.0 ||
      opts.stratifiedOffsetU >= 1.0
    ) {
      throw new RangeError(
        `Invalid stratifiedOffsetU ${String(opts.stratifiedOffsetU)}: expected finite value strictly in (0, 1).`,
      );
    }
  }

  const totalLatent = candidateLen * dE;
  if (opts.diffNoises !== undefined) {
    if (opts.diffNoises.length < kDiff) {
      throw new RangeError(
        `diffNoises length (${opts.diffNoises.length}) < kDiff (${kDiff}).`,
      );
    }
    for (let k = 0; k < kDiff; k++) {
      if (opts.diffNoises[k].length !== totalLatent) {
        throw new RangeError(
          `diffNoises[${k}] length (${opts.diffNoises[k].length}) !== L_cand * d_e (${totalLatent}).`,
        );
      }
    }
  }
  if (opts.recNoises !== undefined) {
    if (opts.recNoises.length < kRec) {
      throw new RangeError(
        `recNoises length (${opts.recNoises.length}) < kRec (${kRec}).`,
      );
    }
    for (let m = 0; m < kRec; m++) {
      if (opts.recNoises[m].length !== totalLatent) {
        throw new RangeError(
          `recNoises[${m}] length (${opts.recNoises[m].length}) !== L_cand * d_e (${totalLatent}).`,
        );
      }
    }
  }

  const disableOutputPrior =
    opts.disableOutputPrior ?? opts.policy?.disableOutputPrior ?? false;
  const prunePrefillLayerNL = opts.policy?.pruneLayerNL ?? true;
  const requestGenId = opts.cancellation?.requestGenId ?? opts.requestGenId ?? 0;

  const { kvCache: _kv, weights: _weights, onProgress: _progress, now: _now, yieldTurn: _yield,
    cancellation: _cancel, requestGenId: _request, promptIds: _alias, ...inputs } = opts;
  const drawInputs = Object.freeze({
    ...structuredClone(inputs),
    seed: baseSeed,
    // Typed-array views cannot be frozen. Store canonical immutable token IDs
    // even for slab-only callers, independent of the mutable scorer scratch.
    candidateTokenIds: Object.freeze(Array.from(candidateIds)),
    promptTokenIds: Object.freeze(Array.from(
      promptTokenIds ?? externalKvCache?.tokenIds.subarray(0, promptLen) ?? [],
    )),
  });
  return {
    weights, drawInputs,
    promptTokenIds,
    externalKvCache,
    promptLen,
    candidateIds,
    candidateLen,
    eClean: buildCleanEmbeddingsFp64(candidateIds, weights.eTilde, dE),
    kappaFb,
    kDiff,
    kRec,
    numReplicates,
    baseSeed,
    drawOrder,
    chunkLayers,
    sliceBudgetMs,
    scheduleKind,
    gammaBounds,
    gamma0,
    gamma1,
    alpha0,
    sigma0,
    bernsteinIncrements: drawInputs.bernsteinIncrements ?? weights.bernsteinIncrements,
    legacyMlp: drawInputs.legacyMlp ?? weights.legacyMlp,
    disableOutputPrior,
    prunePrefillLayerNL,
    explicitOffsetU: opts.stratifiedOffsetU,
    diffNoises: drawInputs.diffNoises,
    recNoises: drawInputs.recNoises,
    ropeTables: drawInputs.ropeTables,
    requestGenId,
  };
}

interface ReplicateAccumState {
  readonly replicateIndex: number;
  readonly replicateSeed: number;
  readonly offsetU: number;
  readonly diffTotalAcc: NeumaierAccumulator;
  readonly diffPerPosAcc: readonly NeumaierAccumulator[];
  readonly diffWelford: WelfordAccumulator;
  readonly diffDraws: (SigmaModeDDiffDrawTelemetryEx | undefined)[];
  readonly recTotalAcc: NeumaierAccumulator;
  readonly recPerPosAcc: readonly NeumaierAccumulator[];
  readonly recWelford: WelfordAccumulator;
  readonly recDraws: SigmaModeDRecDrawTelemetry[];
  completedDiffDraws: number;
  completedRecDraws: number;
  diffContractions: number;
  recContractions: number;
  diffPasses: number;
  recPasses: number;
}

interface ActiveDiffDrawContext {
  readonly stratumIndex: number;
  readonly evalRes: SigmaScheduleEval;
  readonly snrPrime: number;
  readonly zT: Float64Array;
  passIndex: 1 | 2;
  chunkState: SigmaLayerChunkRunnerState;
}

interface ActiveRecDrawContext {
  readonly drawIndex: number;
  readonly z0: Float64Array;
  passIndex: 1 | 2;
  chunkState: SigmaLayerChunkRunnerState;
}

interface FinalizedReplicateData {
  readonly replicateIndex: number;
  readonly offsetU: number;
  readonly lDiff: number;
  readonly lDiffPerPos: Float64Array;
  readonly lRec: number;
  readonly lRecPerPos: Float64Array;
  readonly nelbo: number;
  readonly nelboPerPos: Float64Array;
  readonly welfordSeIidApprox: number;
  readonly welfordRecSe: number;
  readonly diffContractions: number;
  readonly recContractions: number;
  readonly diffPasses: number;
  readonly recPasses: number;
  readonly diffDraws: readonly SigmaModeDDiffDrawTelemetryEx[];
  readonly recDraws: readonly SigmaModeDRecDrawTelemetry[];
}

function createReplicateAccumState(
  cfg: ResolvedModeDConfig,
  replicateIndex: number,
): ReplicateAccumState {
  const replicateSeed = deriveSigmaSeed(cfg.baseSeed, 'modeD_rep', replicateIndex);
  let offsetU: number;
  if (replicateIndex === 0 && cfg.explicitOffsetU !== undefined) {
    offsetU = cfg.explicitOffsetU;
  } else {
    const offsetPrng = createSigmaPrng(deriveSigmaSeed(replicateSeed, 'offset'));
    offsetU = offsetPrng.nextOpenUnitFloat64();
  }

  const diffPerPosAcc: NeumaierAccumulator[] = new Array<NeumaierAccumulator>(cfg.candidateLen);
  const recPerPosAcc: NeumaierAccumulator[] = new Array<NeumaierAccumulator>(cfg.candidateLen);
  for (let l = 0; l < cfg.candidateLen; l++) {
    diffPerPosAcc[l] = createNeumaierAccumulator();
    recPerPosAcc[l] = createNeumaierAccumulator();
  }

  return {
    replicateIndex,
    replicateSeed,
    offsetU,
    diffTotalAcc: createNeumaierAccumulator(),
    diffPerPosAcc,
    diffWelford: createWelfordAccumulator(),
    diffDraws: new Array<SigmaModeDDiffDrawTelemetryEx | undefined>(cfg.kDiff),
    recTotalAcc: createNeumaierAccumulator(),
    recPerPosAcc,
    recWelford: createWelfordAccumulator(),
    recDraws: new Array<SigmaModeDRecDrawTelemetry>(cfg.kRec),
    completedDiffDraws: 0,
    completedRecDraws: 0,
    diffContractions: 0,
    recContractions: 0,
    diffPasses: 0,
    recPasses: 0,
  };
}

function sampleNoisyLatentFp64(
  eClean: Float64Array,
  alpha: number,
  sigma: number,
  explicitNoise: Float64Array | Float32Array | undefined,
  seed: number,
  epsScratch: Float64Array,
  zOut: Float64Array,
): void {
  const n = eClean.length;
  if (explicitNoise !== undefined) {
    for (let i = 0; i < n; i++) {
      zOut[i] = alpha * eClean[i] + sigma * explicitNoise[i];
    }
    return;
  }
  const prng = createSigmaPrng(seed);
  prng.fillGaussianF64(epsScratch, 1.0);
  for (let i = 0; i < n; i++) {
    zOut[i] = alpha * eClean[i] + sigma * epsScratch[i];
  }
}

type DriverStage = 'prefill' | 'prior' | 'diffusion' | 'reconstruction' | 'causal_nll' | 'done';

/**
 * Single resumable `4L`-chunked state machine driving BOTH `runModeDSync` and `runModeDCooperative`,
 * guaranteeing bit-exact (`0 ULP`) numerical equivalence between sync and cooperative async runs.
 */
class ModeDChunkDriver {
  readonly cfg: ResolvedModeDConfig;
  stage: DriverStage;
  prefixKvCache: SigmaKvCacheSlab | null;
  prefillChunkState: SigmaLayerChunkRunnerState | null = null;
  prefillPosIds: Int32Array | null = null;

  maskM5: SigmaMaskMatrix | null = null;
  candidatePosIds: Int32Array | null = null;

  deltaVarGamma1 = 0.0;
  lPrior = 0.0;

  replicateIdx = 0;
  activeRep: ReplicateAccumState | null = null;
  readonly completedReplicates: FinalizedReplicateData[] = [];

  diffOrderCursor = 0;
  activeDiff: ActiveDiffDrawContext | null = null;

  recCursor = 0;
  activeRec: ActiveRecDrawContext | null = null;

  causalChunkState: SigmaLayerChunkRunnerState | null = null;
  perTokenCausalNll: Float64Array;
  causalNll = 0.0;

  readonly epsScratch: Float64Array;
  readonly zScratch: Float64Array;
  readonly ceScratch: Float64Array;

  readonly totalChunkUnits: number;
  completedChunkUnits = 0;

  constructor(cfg: ResolvedModeDConfig) {
    this.cfg = cfg;
    const totalLatent = cfg.candidateLen * cfg.weights.config.latentDim;
    this.epsScratch = new Float64Array(totalLatent);
    this.zScratch = new Float64Array(totalLatent);
    this.ceScratch = new Float64Array(cfg.candidateLen);
    this.perTokenCausalNll = new Float64Array(cfg.candidateLen);

    const chunksPerPass = Math.ceil(cfg.weights.config.numHiddenLayers / cfg.chunkLayers);
    const needPrefill = cfg.externalKvCache === null && cfg.promptLen > 0;
    const prefillPasses = needPrefill ? 1 : 0;
    const totalM5Passes = cfg.numReplicates * cfg.kappaFb * (cfg.kDiff + cfg.kRec);
    const causalPasses = 1;
    this.totalChunkUnits = Math.max(1, (prefillPasses + totalM5Passes + causalPasses) * chunksPerPass);

    if (cfg.externalKvCache !== null) {
      this.prefixKvCache = cfg.externalKvCache;
      this.stage = 'prior';
    } else if (cfg.promptLen > 0 && cfg.promptTokenIds !== null) {
      this.prefixKvCache = createKvCacheSlab(
        cfg.weights,
        Math.max(cfg.weights.config.maxVizContextLen, cfg.promptLen),
      );
      this.initPrefill();
      this.stage = 'prefill';
    } else {
      this.prefixKvCache = null;
      this.stage = 'prior';
    }
  }

  private initPrefill(): void {
    const { cfg } = this;
    const promptIds = cfg.promptTokenIds as Int32Array;
    const k = promptIds.length;
    const inputHidden = embedCleanTokens(promptIds, cfg.weights);
    const mask = buildSigmaAttentionMask({
      kind: 'M1',
      cachedPrefixLen: 0,
      qRows: k,
    });
    const posIds = new Int32Array(k);
    for (let i = 0; i < k; i++) {
      posIds[i] = i;
    }
    this.prefillPosIds = posIds;

    let zeroOutMask: SigmaZeroOutPrunedRowMask | null = null;
    if (cfg.prunePrefillLayerNL) {
      const rowIndices: number[] = new Array<number>(k);
      for (let i = 0; i < k; i++) {
        rowIndices[i] = i;
      }
      zeroOutMask = {
        layerIndex: cfg.weights.config.numHiddenLayers,
        rowIndices,
      };
    }

    this.prefillChunkState = initLayerChunkState({
      weights: cfg.weights,
      inputHidden,
      mask,
      positionIds: posIds,
      kvCache: null,
      useDrafterLora: false,
      zeroOutPrunedRowMask: zeroOutMask,
      ropeTables: cfg.ropeTables,
      chunkSize: cfg.chunkLayers,
      requestGenId: cfg.requestGenId,
    });
  }

  private ensureM5Setup(): void {
    if (this.maskM5 !== null && this.candidatePosIds !== null) {
      return;
    }
    const { cfg } = this;
    const T = cfg.promptLen;
    this.maskM5 = buildSigmaAttentionMask({
      kind: 'M5',
      cachedPrefixLen: T,
      candidateLen: cfg.candidateLen,
    });
    const posIds = new Int32Array(cfg.candidateLen);
    const startPos =
      T > 0 && this.prefixKvCache !== null ? this.prefixKvCache.positionIds[T - 1] + 1 : 0;
    for (let l = 0; l < cfg.candidateLen; l++) {
      posIds[l] = startPos + l;
    }
    this.candidatePosIds = posIds;
  }

  private startNextDiffDraw(): void {
    const { cfg } = this;
    const rep = this.activeRep as ReplicateAccumState;
    const k = cfg.drawOrder[this.diffOrderCursor];
    const tK = (k + rep.offsetU) / cfg.kDiff;
    const dE = cfg.weights.config.latentDim;

    const evalRes = evalModeDSchedule(
      tK,
      cfg.scheduleKind,
      cfg.bernsteinIncrements,
      cfg.legacyMlp,
      cfg.gammaBounds,
      dE,
    );
    const snrPrime = computeModeDSnrPrimeFp64(evalRes, 'D');
    if (!(snrPrime < 0.0) || !Number.isFinite(snrPrime)) {
      throw new Error(`Invalid Mode D SNR'(t_k) = ${String(snrPrime)} at k=${k}, t=${tK}.`);
    }

    const explicitNoise =
      rep.replicateIndex === 0 && cfg.diffNoises !== undefined ? cfg.diffNoises[k] : undefined;
    const drawSeed = deriveSigmaSeed(rep.replicateSeed, 'diff', k);
    sampleNoisyLatentFp64(
      cfg.eClean,
      evalRes.alpha,
      evalRes.sigma,
      explicitNoise,
      drawSeed,
      this.epsScratch,
      this.zScratch,
    );

    const l0 = assembleLayer0Continuous(
      this.zScratch,
      null,
      evalRes.gamma,
      false,
      cfg.weights,
      { seqLen: cfg.candidateLen, measureWeirDelta: false },
    );

    const chunkState = initLayerChunkState({
      weights: cfg.weights,
      inputHidden: l0.hCond,
      mask: this.maskM5 as SigmaMaskMatrix,
      positionIds: this.candidatePosIds as Int32Array,
      kvCache: this.prefixKvCache,
      useDrafterLora: false,
      ropeTables: cfg.ropeTables,
      chunkSize: cfg.chunkLayers,
      requestGenId: cfg.requestGenId,
    });

    this.activeDiff = {
      stratumIndex: k,
      evalRes,
      snrPrime,
      zT: this.zScratch,
      passIndex: 1,
      chunkState,
    };
  }

  private finishDiffDrawWithPrediction(ePredFp64: Float64Array): void {
    const { cfg } = this;
    const rep = this.activeRep as ReplicateAccumState;
    const diff = this.activeDiff as ActiveDiffDrawContext;
    const lCand = cfg.candidateLen;
    const dE = cfg.weights.config.latentDim;
    const negHalfSnrPrime = -0.5 * diff.snrPrime;

    const perTokenMse = new Float64Array(lCand);
    const perTokenIntegrand = new Float64Array(lCand);
    let drawIntegrand = 0.0;

    for (let l = 0; l < lCand; l++) {
      const base = l * dE;
      let mse = 0.0;
      for (let j = 0; j < dE; j++) {
        const err = ePredFp64[base + j] - cfg.eClean[base + j];
        mse += err * err;
      }
      const dKl = negHalfSnrPrime * mse;
      perTokenMse[l] = mse;
      perTokenIntegrand[l] = dKl;
      addNeumaier(rep.diffPerPosAcc[l], dKl);
      drawIntegrand += dKl;
    }

    addNeumaier(rep.diffTotalAcc, drawIntegrand);
    updateWelford(rep.diffWelford, drawIntegrand);
    rep.completedDiffDraws += 1;

    rep.diffDraws[diff.stratumIndex] = Object.freeze({
      drawIndex: diff.stratumIndex,
      t: diff.evalRes.t,
      gamma: diff.evalRes.gamma,
      alpha: diff.evalRes.alpha,
      sigma: diff.evalRes.sigma,
      snrPrime: diff.snrPrime,
      integrand: drawIntegrand,
      perTokenMse,
      perTokenIntegrand,
    });

    this.activeDiff = null;
    this.diffOrderCursor += 1;
    if (this.diffOrderCursor >= cfg.kDiff) {
      this.stage = 'reconstruction';
      this.recCursor = 0;
    }
  }

  private startNextRecDraw(): void {
    const { cfg } = this;
    const rep = this.activeRep as ReplicateAccumState;
    const m = this.recCursor;

    const explicitNoise =
      rep.replicateIndex === 0 && cfg.recNoises !== undefined ? cfg.recNoises[m] : undefined;
    const recSeed = deriveSigmaSeed(rep.replicateSeed, 'rec', m);
    sampleNoisyLatentFp64(
      cfg.eClean,
      cfg.alpha0,
      cfg.sigma0,
      explicitNoise,
      recSeed,
      this.epsScratch,
      this.zScratch,
    );

    const l0 = assembleLayer0Continuous(
      this.zScratch,
      null,
      cfg.gamma0,
      false,
      cfg.weights,
      { seqLen: cfg.candidateLen, measureWeirDelta: false },
    );

    const chunkState = initLayerChunkState({
      weights: cfg.weights,
      inputHidden: l0.hCond,
      mask: this.maskM5 as SigmaMaskMatrix,
      positionIds: this.candidatePosIds as Int32Array,
      kvCache: this.prefixKvCache,
      useDrafterLora: false,
      ropeTables: cfg.ropeTables,
      chunkSize: cfg.chunkLayers,
      requestGenId: cfg.requestGenId,
    });

    this.activeRec = {
      drawIndex: m,
      z0: this.zScratch,
      passIndex: 1,
      chunkState,
    };
  }

  private finishRecDrawWithLogits(posteriorLogits: Float32Array): void {
    const { cfg } = this;
    const rep = this.activeRep as ReplicateAccumState;
    const rec = this.activeRec as ActiveRecDrawContext;
    const lCand = cfg.candidateLen;
    const V = cfg.weights.config.vocabSize;

    const ceTotal = computeCrossEntropyFp64(
      posteriorLogits,
      cfg.candidateIds,
      lCand,
      V,
      this.ceScratch,
    );
    const perTokenCe = Float64Array.from(this.ceScratch);

    for (let l = 0; l < lCand; l++) {
      addNeumaier(rep.recPerPosAcc[l], perTokenCe[l]);
    }
    addNeumaier(rep.recTotalAcc, ceTotal);
    updateWelford(rep.recWelford, ceTotal);
    rep.completedRecDraws += 1;

    rep.recDraws[rec.drawIndex] = Object.freeze({
      drawIndex: rec.drawIndex,
      gamma0: cfg.gamma0,
      alpha0: cfg.alpha0,
      sigma0: cfg.sigma0,
      ceTotal,
      perTokenCe,
    });

    this.activeRec = null;
    this.recCursor += 1;

    if (this.recCursor >= cfg.kRec) {
      this.finalizeActiveReplicate();
      this.replicateIdx += 1;
      if (this.replicateIdx < cfg.numReplicates) {
        this.activeRep = createReplicateAccumState(cfg, this.replicateIdx);
        this.diffOrderCursor = 0;
        this.recCursor = 0;
        this.stage = 'diffusion';
      } else {
        this.initCausalComparator();
        this.stage = 'causal_nll';
      }
    }
  }

  private finalizeActiveReplicate(): void {
    const { cfg } = this;
    const rep = this.activeRep as ReplicateAccumState;
    const lCand = cfg.candidateLen;
    const invKDiff = 1.0 / cfg.kDiff;
    const invKRec = 1.0 / cfg.kRec;
    const lPriorPerPos = this.lPrior / lCand;

    const lDiff = finalizeNeumaier(rep.diffTotalAcc) * invKDiff;
    const lRec = finalizeNeumaier(rep.recTotalAcc) * invKRec;
    const nelbo = this.lPrior + lRec + lDiff;

    const lDiffPerPos = new Float64Array(lCand);
    const lRecPerPos = new Float64Array(lCand);
    const nelboPerPos = new Float64Array(lCand);
    for (let l = 0; l < lCand; l++) {
      const ld = finalizeNeumaier(rep.diffPerPosAcc[l]) * invKDiff;
      const lr = finalizeNeumaier(rep.recPerPosAcc[l]) * invKRec;
      lDiffPerPos[l] = ld;
      lRecPerPos[l] = lr;
      nelboPerPos[l] = lPriorPerPos + lr + ld;
    }

    const diffDraws: SigmaModeDDiffDrawTelemetryEx[] = new Array<SigmaModeDDiffDrawTelemetryEx>(
      cfg.kDiff,
    );
    for (let k = 0; k < cfg.kDiff; k++) {
      const entry = rep.diffDraws[k];
      if (entry === undefined) {
        throw new Error(`Internal Mode D error: missing telemetry for diff draw ${k}.`);
      }
      diffDraws[k] = entry;
    }

    this.completedReplicates.push({
      replicateIndex: rep.replicateIndex,
      offsetU: rep.offsetU,
      lDiff,
      lDiffPerPos,
      lRec,
      lRecPerPos,
      nelbo,
      nelboPerPos,
      welfordSeIidApprox: welfordStandardError(rep.diffWelford),
      welfordRecSe: welfordStandardError(rep.recWelford),
      diffContractions: rep.diffContractions,
      recContractions: rep.recContractions,
      diffPasses: rep.diffPasses,
      recPasses: rep.recPasses,
      diffDraws: Object.freeze(diffDraws),
      recDraws: Object.freeze(rep.recDraws),
    });
  }

  private initCausalComparator(): void {
    const { cfg } = this;
    const T = cfg.promptLen;
    const lCand = cfg.candidateLen;
    const cachedPrefixLen = T > 0 ? T - 1 : 0;

    // Exact shift-by-1 causal conditioning:
    //   input[0] = prompt[T - 1] (or BOS when T === 0) predicts candidate[0]
    //   input[l] = candidate[l - 1] predicts candidate[l]
    const scoreInputs = new Int32Array(lCand);
    if (T > 0) {
      scoreInputs[0] =
        cfg.promptTokenIds !== null
          ? cfg.promptTokenIds[T - 1]
          : (this.prefixKvCache as SigmaKvCacheSlab).tokenIds[T - 1];
    } else {
      scoreInputs[0] = cfg.weights.config.bosTokenId;
    }
    for (let l = 1; l < lCand; l++) {
      scoreInputs[l] = cfg.candidateIds[l - 1];
    }

    const positionIds = new Int32Array(lCand);
    const startPos =
      T > 0 && this.prefixKvCache !== null ? this.prefixKvCache.positionIds[T - 1] : 0;
    for (let l = 0; l < lCand; l++) {
      positionIds[l] = startPos + l;
    }

    const mask = buildSigmaAttentionMask({
      kind: 'M1',
      cachedPrefixLen,
      qRows: lCand,
    });
    const inputHidden = embedCleanTokens(scoreInputs, cfg.weights);

    // Note: prefixKvCache (materializedLen === T >= cachedPrefixLen === T - 1) is read strictly
    // in slots [0 .. T - 2], matching `scoreCausalNllSequence` bit-for-bit without mutating KV!
    this.causalChunkState = initLayerChunkState({
      weights: cfg.weights,
      inputHidden,
      mask,
      positionIds,
      kvCache: cachedPrefixLen > 0 ? this.prefixKvCache : null,
      useDrafterLora: false,
      ropeTables: cfg.ropeTables,
      chunkSize: cfg.chunkLayers,
      requestGenId: cfg.requestGenId,
    });
  }

  isDone(): boolean {
    return this.stage === 'done';
  }

  /**
   * Advances execution by ONE indivisible `4L` layer chunk (or the O(1) closed-form `'prior'` step).
   * Returns `true` if a phase transition occurred (useful for progress updates).
   */
  stepChunk(): boolean {
    const prevStage = this.stage;
    const { cfg } = this;
    const d = cfg.weights.config.hiddenSize;
    const V = cfg.weights.config.vocabSize;
    const dE = cfg.weights.config.latentDim;

    if (this.stage === 'prefill') {
      const next = stepLayerChunk(
        this.prefillChunkState as SigmaLayerChunkRunnerState,
        cfg.chunkLayers,
      );
      this.prefillChunkState = next;
      this.completedChunkUnits += 1;
      if (next.done) {
        const bb = finalizeLayerChunkState(next);
        appendKvCacheSlab(
          this.prefixKvCache as SigmaKvCacheSlab,
          bb.keys,
          bb.values,
          cfg.promptLen,
          {
            tokenIds: cfg.promptTokenIds as Int32Array,
            positionIds: this.prefillPosIds as Int32Array,
          },
        );
        this.prefillChunkState = null;
        this.stage = 'prior';
      }
      return this.stage !== prevStage;
    }

    if (this.stage === 'prior') {
      this.deltaVarGamma1 = computeDeltaVarFp64(cfg.gamma1);
      this.lPrior = computePriorLossFp64(cfg.candidateLen, dE, cfg.gamma1);
      this.ensureM5Setup();
      this.replicateIdx = 0;
      this.activeRep = createReplicateAccumState(cfg, 0);
      this.diffOrderCursor = 0;
      this.recCursor = 0;
      this.stage = 'diffusion';
      return true;
    }

    if (this.stage === 'diffusion') {
      if (this.activeDiff === null) {
        this.startNextDiffDraw();
      }
      const diff = this.activeDiff as ActiveDiffDrawContext;
      const rep = this.activeRep as ReplicateAccumState;
      diff.chunkState = stepLayerChunk(diff.chunkState, cfg.chunkLayers);
      this.completedChunkUnits += 1;

      if (diff.chunkState.done) {
        const bb: SigmaBackboneForwardResult = finalizeLayerChunkState(diff.chunkState);
        const readout = denseReadoutFp64Acc({
          hidden: bb.finalHidden,
          diffusionHead: cfg.weights.diffusionHead,
          eTilde: cfg.weights.eTilde,
          zT: diff.zT,
          alphaT: diff.evalRes.alpha,
          sigmaT: diff.evalRes.sigma,
          seqLen: cfg.candidateLen,
          hiddenSize: d,
          vocabSize: V,
          latentDim: dE,
          disableOutputPrior: cfg.disableOutputPrior,
          terminalMapBypass: false,
        });
        rep.diffPasses += 1;
        rep.diffContractions += 1;

        if (cfg.kappaFb === 1 || diff.passIndex === 2) {
          this.finishDiffDrawWithPrediction(readout.expectedEmbedFp64);
        } else {
          // Pass 2 (`kappa_fb === 2`): carry unsteered `e_fb1` into Layer-0 `A_c`!
          const l0Pass2 = assembleLayer0Continuous(
            diff.zT,
            readout.expectedEmbed,
            diff.evalRes.gamma,
            true,
            cfg.weights,
            { seqLen: cfg.candidateLen, measureWeirDelta: false },
          );
          diff.passIndex = 2;
          diff.chunkState = initLayerChunkState({
            weights: cfg.weights,
            inputHidden: l0Pass2.hCond,
            mask: this.maskM5 as SigmaMaskMatrix,
            positionIds: this.candidatePosIds as Int32Array,
            kvCache: this.prefixKvCache,
            useDrafterLora: false,
            ropeTables: cfg.ropeTables,
            chunkSize: cfg.chunkLayers,
            requestGenId: cfg.requestGenId,
          });
        }
      }
      return this.stage !== prevStage;
    }

    if (this.stage === 'reconstruction') {
      if (this.activeRec === null) {
        this.startNextRecDraw();
      }
      const rec = this.activeRec as ActiveRecDrawContext;
      const rep = this.activeRep as ReplicateAccumState;
      rec.chunkState = stepLayerChunk(rec.chunkState, cfg.chunkLayers);
      this.completedChunkUnits += 1;

      if (rec.chunkState.done) {
        const bb = finalizeLayerChunkState(rec.chunkState);
        rep.recPasses += 1;

        if (cfg.kappaFb === 1 || rec.passIndex === 2) {
          // Terminal CE logits directly (ZERO `p @ E_tilde` contraction!).
          const readout = denseReadoutFp64Acc({
            hidden: bb.finalHidden,
            diffusionHead: cfg.weights.diffusionHead,
            eTilde: cfg.weights.eTilde,
            zT: rec.z0,
            alphaT: cfg.alpha0,
            sigmaT: cfg.sigma0,
            seqLen: cfg.candidateLen,
            hiddenSize: d,
            vocabSize: V,
            latentDim: dE,
            disableOutputPrior: cfg.disableOutputPrior,
            terminalMapBypass: true,
          });
          this.finishRecDrawWithLogits(readout.posteriorLogits);
        } else {
          // Pass 1 of `kappa_fb === 2`: compute `e_fb1 = p @ E_tilde` (`+1` rec contraction).
          const readout1 = denseReadoutFp64Acc({
            hidden: bb.finalHidden,
            diffusionHead: cfg.weights.diffusionHead,
            eTilde: cfg.weights.eTilde,
            zT: rec.z0,
            alphaT: cfg.alpha0,
            sigmaT: cfg.sigma0,
            seqLen: cfg.candidateLen,
            hiddenSize: d,
            vocabSize: V,
            latentDim: dE,
            disableOutputPrior: cfg.disableOutputPrior,
            terminalMapBypass: false,
          });
          rep.recContractions += 1;

          const l0Pass2 = assembleLayer0Continuous(
            rec.z0,
            readout1.expectedEmbed,
            cfg.gamma0,
            true,
            cfg.weights,
            { seqLen: cfg.candidateLen, measureWeirDelta: false },
          );
          rec.passIndex = 2;
          rec.chunkState = initLayerChunkState({
            weights: cfg.weights,
            inputHidden: l0Pass2.hCond,
            mask: this.maskM5 as SigmaMaskMatrix,
            positionIds: this.candidatePosIds as Int32Array,
            kvCache: this.prefixKvCache,
            useDrafterLora: false,
            ropeTables: cfg.ropeTables,
            chunkSize: cfg.chunkLayers,
            requestGenId: cfg.requestGenId,
          });
        }
      }
      return this.stage !== prevStage;
    }

    if (this.stage === 'causal_nll') {
      const next = stepLayerChunk(
        this.causalChunkState as SigmaLayerChunkRunnerState,
        cfg.chunkLayers,
      );
      this.causalChunkState = next;
      this.completedChunkUnits += 1;

      if (next.done) {
        const bb = finalizeLayerChunkState(next);
        const arLogits = computeHeadLogitsFp32(
          bb.finalHidden,
          cfg.weights.arHead,
          cfg.candidateLen,
          d,
          V,
        );
        this.causalNll = computeCrossEntropyFp64(
          arLogits,
          cfg.candidateIds,
          cfg.candidateLen,
          V,
          this.perTokenCausalNll,
        );
        this.causalChunkState = null;
        this.stage = 'done';
      }
      return this.stage !== prevStage;
    }

    return false;
  }

  getProgress(maxSliceMs: number): SigmaModeDProgress {
    const { cfg } = this;
    const phase: SigmaModeDProgress['phase'] =
      this.stage === 'prefill' ? 'prior' : this.stage;
    const rep = this.activeRep;
    const completedDiffDraws =
      rep !== null ? rep.completedDiffDraws : this.completedReplicates.length > 0 ? cfg.kDiff : 0;
    const completedRecDraws =
      rep !== null ? rep.completedRecDraws : this.completedReplicates.length > 0 ? cfg.kRec : 0;

    const runningLDiff =
      rep !== null && rep.completedDiffDraws > 0
        ? finalizeNeumaier(rep.diffTotalAcc) / rep.completedDiffDraws
        : this.completedReplicates.length > 0
          ? this.completedReplicates[this.completedReplicates.length - 1].lDiff
          : 0.0;

    const runningLRec =
      rep !== null && rep.completedRecDraws > 0
        ? finalizeNeumaier(rep.recTotalAcc) / rep.completedRecDraws
        : this.completedReplicates.length > 0
          ? this.completedReplicates[this.completedReplicates.length - 1].lRec
          : 0.0;

    const fraction =
      this.stage === 'done'
        ? 1.0
        : Math.min(0.999999, this.completedChunkUnits / this.totalChunkUnits);

    return Object.freeze({
      requestGenId: cfg.requestGenId,
      phase,
      replicateIndex: Math.min(this.replicateIdx, cfg.numReplicates - 1),
      numReplicates: cfg.numReplicates,
      completedDiffDraws,
      totalDiffDraws: cfg.kDiff,
      completedRecDraws,
      totalRecDraws: cfg.kRec,
      fraction,
      lPrior: this.lPrior,
      runningLDiff,
      runningLRec,
      maxSliceMs,
    });
  }

  buildReplicateResult(
    rep: FinalizedReplicateData,
    maxSliceMs: number,
    maxChunkMs: number,
    sliceCount: number,
    yieldCount: number,
  ): SigmaModeDResultEx {
    const { cfg } = this;
    const lCand = cfg.candidateLen;
    const perTokenCausalNll = Float64Array.from(this.perTokenCausalNll);
    const perTokenBipolarDelta = new Float64Array(lCand);
    let hasPositiveDelta = false;
    let hasNegativeDelta = false;
    for (let l = 0; l < lCand; l++) {
      const delta = rep.nelboPerPos[l] - perTokenCausalNll[l];
      perTokenBipolarDelta[l] = delta;
      if (delta > 0.0) {
        hasPositiveDelta = true;
      } else if (delta < 0.0) {
        hasNegativeDelta = true;
      }
    }

    const contractionCount = rep.diffContractions + rep.recContractions;
    const totalForwardPasses = rep.diffPasses + rep.recPasses;

    return {
      scale: cfg.weights.scale,
      weightHash: cfg.weights.weightHash,
      drawInputs: cfg.drawInputs,
      candidateTokenIds: Int32Array.from(cfg.candidateIds),
      candidateLen: lCand,
      promptLen: cfg.promptLen,
      kappaFb: cfg.kappaFb,
      kDiff: cfg.kDiff,
      kRec: cfg.kRec,
      gamma0: cfg.gamma0,
      gamma1: cfg.gamma1,
      alpha0: cfg.alpha0,
      sigma0: cfg.sigma0,
      endpointLabel: SIGMA_MODE_D_ENDPOINT_LABEL,
      scheduleKind: cfg.scheduleKind,
      outputPriorEnabled: !cfg.disableOutputPrior,
      lPrior: this.lPrior,
      deltaVarGamma1: this.deltaVarGamma1,
      lDiff: rep.lDiff,
      lRec: rep.lRec,
      lDiffPerPos: rep.lDiffPerPos,
      lRecPerPos: rep.lRecPerPos,
      nelbo: rep.nelbo,
      nelboPerToken: rep.nelbo / lCand,
      perTokenNelbo: rep.nelboPerPos,
      nelboPerPos: rep.nelboPerPos,
      causalNll: this.causalNll,
      causalNllTotal: this.causalNll,
      causalNllPerToken: this.causalNll / lCand,
      perTokenCausalNll,
      causalNllPerPos: perTokenCausalNll,
      perTokenBipolarDelta,
      deltaCrossPerPos: perTokenBipolarDelta,
      deltaCrossTotal: rep.nelbo - this.causalNll,
      hasPositiveDelta,
      hasNegativeGapToken: hasNegativeDelta,
      hasNegativeDelta,
      isNonInequality: true,
      welfordSeIidApprox: rep.welfordSeIidApprox,
      welfordSeLabel: SIGMA_MODE_D_WELFORD_BADGE,
      welfordUncertaintyBadge: SIGMA_MODE_D_WELFORD_BADGE,
      welfordRecSe: rep.welfordRecSe,
      replicateSeUnbiased: null,
      replicateNelbos: Object.freeze([rep.nelbo]),
      replicateOffsetsU: Object.freeze([rep.offsetU]),
      replicateSampleVariance: null,
      numReplicates: 1,
      contractionCount,
      diffContractionCount: rep.diffContractions,
      recContractionCount: rep.recContractions,
      totalForwardPasses,
      diffForwardPasses: rep.diffPasses,
      recForwardPasses: rep.recPasses,
      consumedSnrPrime: true,
      stratifiedOffsetU: rep.offsetU,
      executionOrder: Int32Array.from(cfg.drawOrder),
      diffDraws: rep.diffDraws,
      recDraws: rep.recDraws,
      cancelled: false,
      requestGenId: cfg.requestGenId,
      maxSliceMs,
      maxChunkMs,
      sliceCount,
      yieldCount,
    };
  }

  buildPooledResult(
    maxSliceMs: number,
    maxChunkMs: number,
    sliceCount: number,
    yieldCount: number,
  ): SigmaModeDResultEx {
    const { cfg } = this;
    const R = this.completedReplicates.length;
    if (R === 1) {
      return this.buildReplicateResult(
        this.completedReplicates[0],
        maxSliceMs,
        maxChunkMs,
        sliceCount,
        yieldCount,
      );
    }

    const lCand = cfg.candidateLen;
    const invR = 1.0 / R;
    const nelboWelford = createWelfordAccumulator();
    const lDiffAcc = createNeumaierAccumulator();
    const lRecAcc = createNeumaierAccumulator();
    const lDiffPerPos = new Float64Array(lCand);
    const lRecPerPos = new Float64Array(lCand);
    const nelboPerPos = new Float64Array(lCand);
    const replicateNelbos: number[] = new Array<number>(R);
    const replicateOffsetsU: number[] = new Array<number>(R);

    for (let r = 0; r < R; r++) {
      const rep = this.completedReplicates[r];
      replicateNelbos[r] = rep.nelbo;
      replicateOffsetsU[r] = rep.offsetU;
      updateWelford(nelboWelford, rep.nelbo);
      addNeumaier(lDiffAcc, rep.lDiff);
      addNeumaier(lRecAcc, rep.lRec);
      for (let l = 0; l < lCand; l++) {
        lDiffPerPos[l] += rep.lDiffPerPos[l] * invR;
        lRecPerPos[l] += rep.lRecPerPos[l] * invR;
        nelboPerPos[l] += rep.nelboPerPos[l] * invR;
      }
    }

    const meanLDiff = finalizeNeumaier(lDiffAcc) * invR;
    const meanLRec = finalizeNeumaier(lRecAcc) * invR;
    const meanNelbo = this.lPrior + meanLRec + meanLDiff;
    const sampleVariance = welfordSampleVariance(nelboWelford);
    const replicateSeUnbiased = welfordStandardError(nelboWelford);

    const perTokenCausalNll = Float64Array.from(this.perTokenCausalNll);
    const perTokenBipolarDelta = new Float64Array(lCand);
    let hasPositiveDelta = false;
    let hasNegativeDelta = false;
    for (let l = 0; l < lCand; l++) {
      const delta = nelboPerPos[l] - perTokenCausalNll[l];
      perTokenBipolarDelta[l] = delta;
      if (delta > 0.0) {
        hasPositiveDelta = true;
      } else if (delta < 0.0) {
        hasNegativeDelta = true;
      }
    }

    const rep0 = this.completedReplicates[0];
    const diffContractionCount = R * rep0.diffContractions;
    const recContractionCount = R * rep0.recContractions;
    const diffForwardPasses = R * rep0.diffPasses;
    const recForwardPasses = R * rep0.recPasses;

    return {
      scale: cfg.weights.scale,
      weightHash: cfg.weights.weightHash,
      drawInputs: cfg.drawInputs,
      candidateTokenIds: Int32Array.from(cfg.candidateIds),
      candidateLen: lCand,
      promptLen: cfg.promptLen,
      kappaFb: cfg.kappaFb,
      kDiff: cfg.kDiff,
      kRec: cfg.kRec,
      gamma0: cfg.gamma0,
      gamma1: cfg.gamma1,
      alpha0: cfg.alpha0,
      sigma0: cfg.sigma0,
      endpointLabel: SIGMA_MODE_D_ENDPOINT_LABEL,
      scheduleKind: cfg.scheduleKind,
      outputPriorEnabled: !cfg.disableOutputPrior,
      lPrior: this.lPrior,
      deltaVarGamma1: this.deltaVarGamma1,
      lDiff: meanLDiff,
      lRec: meanLRec,
      lDiffPerPos,
      lRecPerPos,
      nelbo: meanNelbo,
      nelboPerToken: meanNelbo / lCand,
      perTokenNelbo: nelboPerPos,
      nelboPerPos,
      causalNll: this.causalNll,
      causalNllTotal: this.causalNll,
      causalNllPerToken: this.causalNll / lCand,
      perTokenCausalNll,
      causalNllPerPos: perTokenCausalNll,
      perTokenBipolarDelta,
      deltaCrossPerPos: perTokenBipolarDelta,
      deltaCrossTotal: meanNelbo - this.causalNll,
      hasPositiveDelta,
      hasNegativeGapToken: hasNegativeDelta,
      hasNegativeDelta,
      isNonInequality: true,
      welfordSeIidApprox: rep0.welfordSeIidApprox,
      welfordSeLabel: SIGMA_MODE_D_WELFORD_BADGE,
      welfordUncertaintyBadge: SIGMA_MODE_D_WELFORD_BADGE,
      welfordRecSe: rep0.welfordRecSe,
      replicateSeUnbiased,
      replicateNelbos: Object.freeze(replicateNelbos),
      replicateOffsetsU: Object.freeze(replicateOffsetsU),
      replicateSampleVariance: sampleVariance,
      numReplicates: R,
      contractionCount: diffContractionCount + recContractionCount,
      diffContractionCount,
      recContractionCount,
      totalForwardPasses: diffForwardPasses + recForwardPasses,
      diffForwardPasses,
      recForwardPasses,
      consumedSnrPrime: true,
      stratifiedOffsetU: rep0.offsetU,
      executionOrder: Int32Array.from(cfg.drawOrder),
      diffDraws: rep0.diffDraws,
      recDraws: rep0.recDraws,
      cancelled: false,
      requestGenId: cfg.requestGenId,
      maxSliceMs,
      maxChunkMs,
      sliceCount,
      yieldCount,
    };
  }

  buildCancelledResult(
    maxSliceMs: number,
    maxChunkMs: number,
    sliceCount: number,
    yieldCount: number,
  ): SigmaModeDResultEx {
    const { cfg } = this;
    const lCand = cfg.candidateLen;
    const zeros = new Float64Array(lCand);

    return {
      scale: cfg.weights.scale,
      weightHash: cfg.weights.weightHash,
      drawInputs: cfg.drawInputs,
      candidateTokenIds: Int32Array.from(cfg.candidateIds),
      candidateLen: lCand,
      promptLen: cfg.promptLen,
      kappaFb: cfg.kappaFb,
      kDiff: cfg.kDiff,
      kRec: cfg.kRec,
      gamma0: cfg.gamma0,
      gamma1: cfg.gamma1,
      alpha0: cfg.alpha0,
      sigma0: cfg.sigma0,
      endpointLabel: SIGMA_MODE_D_ENDPOINT_LABEL,
      scheduleKind: cfg.scheduleKind,
      outputPriorEnabled: !cfg.disableOutputPrior,
      lPrior: this.lPrior,
      deltaVarGamma1: this.deltaVarGamma1,
      lDiff: 0.0,
      lRec: 0.0,
      lDiffPerPos: zeros,
      lRecPerPos: zeros,
      nelbo: 0.0,
      nelboPerToken: 0.0,
      perTokenNelbo: zeros,
      nelboPerPos: zeros,
      causalNll: 0.0,
      causalNllTotal: 0.0,
      causalNllPerToken: 0.0,
      perTokenCausalNll: zeros,
      causalNllPerPos: zeros,
      perTokenBipolarDelta: zeros,
      deltaCrossPerPos: zeros,
      deltaCrossTotal: 0.0,
      hasPositiveDelta: false,
      hasNegativeGapToken: false,
      hasNegativeDelta: false,
      isNonInequality: true,
      welfordSeIidApprox: 0.0,
      welfordSeLabel: SIGMA_MODE_D_WELFORD_BADGE,
      welfordUncertaintyBadge: SIGMA_MODE_D_WELFORD_BADGE,
      welfordRecSe: 0.0,
      replicateSeUnbiased: null,
      replicateNelbos: Object.freeze([]),
      replicateOffsetsU: Object.freeze([]),
      replicateSampleVariance: null,
      numReplicates: cfg.numReplicates,
      contractionCount: 0,
      diffContractionCount: 0,
      recContractionCount: 0,
      totalForwardPasses: 0,
      diffForwardPasses: 0,
      recForwardPasses: 0,
      consumedSnrPrime: true,
      stratifiedOffsetU: this.activeRep !== null ? this.activeRep.offsetU : 0.0,
      executionOrder: Int32Array.from(cfg.drawOrder),
      diffDraws: Object.freeze([]),
      recDraws: Object.freeze([]),
      cancelled: true,
      requestGenId: cfg.requestGenId,
      maxSliceMs,
      maxChunkMs,
      sliceCount,
      yieldCount,
    };
  }

  buildReplicateSEResult(
    cancelled: boolean,
    maxSliceMs: number,
    maxChunkMs: number,
    sliceCount: number,
    yieldCount: number,
  ): SigmaModeDReplicateSEResult {
    const { cfg } = this;
    if (cancelled) {
      const cancelledPooled = this.buildCancelledResult(
        maxSliceMs,
        maxChunkMs,
        sliceCount,
        yieldCount,
      );
      return Object.freeze({
        scale: cfg.weights.scale,
        weightHash: cfg.weights.weightHash,
        candidateLen: cfg.candidateLen,
        promptLen: cfg.promptLen,
        kappaFb: cfg.kappaFb,
        kDiff: cfg.kDiff,
        kRec: cfg.kRec,
        replicates: cfg.numReplicates,
        replicateOffsetsU: Object.freeze([]),
        replicateNelbos: Object.freeze([]),
        replicateLDiffs: Object.freeze([]),
        replicateLRecs: Object.freeze([]),
        replicateResults: Object.freeze([]),
        pooledResult: cancelledPooled,
        lPrior: this.lPrior,
        causalNll: 0.0,
        meanNelbo: 0.0,
        meanLDiff: 0.0,
        meanLRec: 0.0,
        sampleVariance: 0.0,
        sampleStd: 0.0,
        replicateSe: 0.0,
        replicateSeUnbiased: null,
        lDiffSampleVariance: 0.0,
        lDiffReplicateSe: 0.0,
        lRecSampleVariance: 0.0,
        lRecReplicateSe: 0.0,
        cancelled: true,
        requestGenId: cfg.requestGenId,
        maxSliceMs,
        maxChunkMs,
      });
    }

    const R = this.completedReplicates.length;
    const replicateResults: SigmaModeDResultEx[] = new Array<SigmaModeDResultEx>(R);
    const replicateOffsetsU: number[] = new Array<number>(R);
    const replicateNelbos: number[] = new Array<number>(R);
    const replicateLDiffs: number[] = new Array<number>(R);
    const replicateLRecs: number[] = new Array<number>(R);

    const nelboStats = createWelfordAccumulator();
    const diffStats = createWelfordAccumulator();
    const recStats = createWelfordAccumulator();

    for (let r = 0; r < R; r++) {
      const rep = this.completedReplicates[r];
      replicateResults[r] = this.buildReplicateResult(
        rep,
        maxSliceMs,
        maxChunkMs,
        sliceCount,
        yieldCount,
      );
      replicateOffsetsU[r] = rep.offsetU;
      replicateNelbos[r] = rep.nelbo;
      replicateLDiffs[r] = rep.lDiff;
      replicateLRecs[r] = rep.lRec;
      updateWelford(nelboStats, rep.nelbo);
      updateWelford(diffStats, rep.lDiff);
      updateWelford(recStats, rep.lRec);
    }

    const pooledResult = this.buildPooledResult(
      maxSliceMs,
      maxChunkMs,
      sliceCount,
      yieldCount,
    );
    const sampleVariance = welfordSampleVariance(nelboStats);
    const sampleStd = Math.sqrt(sampleVariance);
    const replicateSe = welfordStandardError(nelboStats);
    const lDiffSampleVariance = welfordSampleVariance(diffStats);
    const lDiffReplicateSe = welfordStandardError(diffStats);
    const lRecSampleVariance = welfordSampleVariance(recStats);
    const lRecReplicateSe = welfordStandardError(recStats);

    return Object.freeze({
      scale: cfg.weights.scale,
      weightHash: cfg.weights.weightHash,
      candidateLen: cfg.candidateLen,
      promptLen: cfg.promptLen,
      kappaFb: cfg.kappaFb,
      kDiff: cfg.kDiff,
      kRec: cfg.kRec,
      replicates: R,
      replicateOffsetsU: Object.freeze(replicateOffsetsU),
      replicateNelbos: Object.freeze(replicateNelbos),
      replicateLDiffs: Object.freeze(replicateLDiffs),
      replicateLRecs: Object.freeze(replicateLRecs),
      replicateResults: Object.freeze(replicateResults),
      pooledResult,
      lPrior: this.lPrior,
      causalNll: this.causalNll,
      meanNelbo: pooledResult.nelbo,
      meanLDiff: pooledResult.lDiff,
      meanLRec: pooledResult.lRec,
      sampleVariance,
      sampleStd,
      replicateSe,
      replicateSeUnbiased: R >= 2 ? replicateSe : null,
      lDiffSampleVariance,
      lDiffReplicateSe,
      lRecSampleVariance,
      lRecReplicateSe,
      cancelled: false,
      requestGenId: cfg.requestGenId,
      maxSliceMs,
      maxChunkMs,
    });
  }
}

// ============================================================================
// CORE EXECUTION RUNNERS (SYNCHRONOUS & COOPERATIVE <= 8 MS/SLICE ASYNC)
// ============================================================================

interface DriverRunOutcome {
  readonly driver: ModeDChunkDriver;
  readonly cancelled: boolean;
  readonly maxSliceMs: number;
  readonly maxChunkMs: number;
  readonly sliceCount: number;
  readonly yieldCount: number;
}

function executeDriverSync(
  cfg: ResolvedModeDConfig,
  cancellation: SigmaCancellationToken | undefined,
  nowFn: () => number,
): DriverRunOutcome {
  const driver = new ModeDChunkDriver(cfg);
  const runStart = nowFn();
  let maxChunkMs = 0.0;

  while (!driver.isDone()) {
    if (cancellation !== undefined && cancellation.isCancelled()) {
      const elapsed = Math.max(0.0, nowFn() - runStart);
      return {
        driver,
        cancelled: true,
        maxSliceMs: elapsed,
        maxChunkMs,
        sliceCount: 1,
        yieldCount: 0,
      };
    }
    const cStart = nowFn();
    driver.stepChunk();
    const cElapsed = Math.max(0.0, nowFn() - cStart);
    if (cElapsed > maxChunkMs) {
      maxChunkMs = cElapsed;
    }
  }

  if (cancellation !== undefined && cancellation.isCancelled()) {
    const elapsed = Math.max(0.0, nowFn() - runStart);
    return {
      driver,
      cancelled: true,
      maxSliceMs: elapsed,
      maxChunkMs,
      sliceCount: 1,
      yieldCount: 0,
    };
  }

  const totalElapsed = Math.max(0.0, nowFn() - runStart);
  return {
    driver,
    cancelled: false,
    maxSliceMs: totalElapsed,
    maxChunkMs,
    sliceCount: 1,
    yieldCount: 0,
  };
}

async function executeDriverCooperative(
  cfg: ResolvedModeDConfig,
  cancellation: SigmaCancellationToken | undefined,
  onProgress: ((progress: SigmaModeDProgress) => void) | undefined,
  nowFn: () => number,
  yieldFn: () => Promise<void>,
): Promise<DriverRunOutcome> {
  const driver = new ModeDChunkDriver(cfg);
  const isCancelled = (): boolean => cancellation !== undefined && cancellation.isCancelled();

  if (isCancelled()) {
    return {
      driver,
      cancelled: true,
      maxSliceMs: 0.0,
      maxChunkMs: 0.0,
      sliceCount: 0,
      yieldCount: 0,
    };
  }

  const budgetMs = cfg.sliceBudgetMs;
  let maxSliceMs = 0.0;
  let maxChunkMs = 0.0;
  let estChunkMs = 0.0;
  let sliceCount = 0;
  let yieldCount = 0;

  let sliceStart = nowFn();
  let chunksInCurrentSlice = 0;
  sliceCount = 1;

  while (!driver.isDone()) {
    if (isCancelled()) {
      const sliceElapsed = Math.max(0.0, nowFn() - sliceStart);
      if (sliceElapsed > maxSliceMs) {
        maxSliceMs = sliceElapsed;
      }
      return {
        driver,
        cancelled: true,
        maxSliceMs,
        maxChunkMs,
        sliceCount,
        yieldCount,
      };
    }

    const chunkStart = nowFn();
    const stageChanged = driver.stepChunk();
    const chunkEnd = nowFn();

    const chunkElapsed = Math.max(0.0, chunkEnd - chunkStart);
    if (chunkElapsed > maxChunkMs) {
      maxChunkMs = chunkElapsed;
    }
    // Conservative headroom estimate (`maxChunkMs` + 10% jitter margin) so the next indivisible
    // `4L` chunk never pushes contiguous slice time above `budgetMs`.
    estChunkMs = Math.max(maxChunkMs * 1.1, estChunkMs * 0.7 + chunkElapsed * 0.3);
    chunksInCurrentSlice += 1;

    const sliceElapsed = Math.max(0.0, chunkEnd - sliceStart);
    if (sliceElapsed > maxSliceMs) {
      maxSliceMs = sliceElapsed;
    }

    if (driver.isDone()) {
      break;
    }

    const shouldYield =
      chunksInCurrentSlice >= 1 &&
      (sliceElapsed >= budgetMs || sliceElapsed + estChunkMs >= budgetMs);

    if (shouldYield) {
      if (onProgress !== undefined && !isCancelled()) {
        onProgress(driver.getProgress(maxSliceMs));
      }
      if (isCancelled()) {
        return {
          driver,
          cancelled: true,
          maxSliceMs,
          maxChunkMs,
          sliceCount,
          yieldCount,
        };
      }
      yieldCount += 1;
      await yieldFn();
      if (isCancelled()) {
        return {
          driver,
          cancelled: true,
          maxSliceMs,
          maxChunkMs,
          sliceCount,
          yieldCount,
        };
      }
      sliceStart = nowFn();
      chunksInCurrentSlice = 0;
      sliceCount += 1;
    } else if (stageChanged && onProgress !== undefined && !isCancelled()) {
      onProgress(driver.getProgress(maxSliceMs));
    }
  }

  if (isCancelled()) {
    return {
      driver,
      cancelled: true,
      maxSliceMs,
      maxChunkMs,
      sliceCount,
      yieldCount,
    };
  }

  if (onProgress !== undefined && !isCancelled()) {
    onProgress(driver.getProgress(maxSliceMs));
  }

  if (isCancelled()) {
    return {
      driver,
      cancelled: true,
      maxSliceMs,
      maxChunkMs,
      sliceCount,
      yieldCount,
    };
  }

  return {
    driver,
    cancelled: false,
    maxSliceMs,
    maxChunkMs,
    sliceCount,
    yieldCount,
  };
}

// ============================================================================
// PUBLIC MODE D APIS
// ============================================================================

/**
 * Synchronous Paper-Only `FP64` Single-Block `M5` 3-Term Variational NELBO (`runModeDSync`).
 *
 * Executes through the exact same `4L` resumable `ModeDChunkDriver` state machine as
 * `runModeDCooperative`, guaranteeing bit-exact (`0 ULP`) numerical parity between sync
 * unit tests / PyTorch parity checks and cooperative async browser runs.
 */
export function runModeDSync(opts: SigmaModeDRunOptions): SigmaModeDResultEx {
  const cfg = resolveModeDConfig(opts);
  const nowFn = opts.now ?? defaultNowMs;
  const outcome = executeDriverSync(cfg, opts.cancellation, nowFn);

  if (outcome.cancelled) {
    return outcome.driver.buildCancelledResult(
      outcome.maxSliceMs,
      outcome.maxChunkMs,
      outcome.sliceCount,
      outcome.yieldCount,
    );
  }
  return outcome.driver.buildPooledResult(
    outcome.maxSliceMs,
    outcome.maxChunkMs,
    outcome.sliceCount,
    outcome.yieldCount,
  );
}

/**
 * Cooperative Elapsed-Time Async Runner (`<= 8 ms`/slice via `4L` chunks + `requestGenId` cancellation,
 * Guard #6).
 *
 * Drives EVERY backbone forward via `initLayerChunkState` / `stepLayerChunk(state, 4)` from
 * `forward.ts`, yielding cooperatively between `4L` chunks so max indivisible compute time stays
 * `<= sliceBudgetMs` (default `8 ms`) even on 2-vCPU CI. Checks `cancellation.isCancelled()`
 * before every `4L` chunk, before every `onProgress` callback, and before resolving — guaranteeing
 * ZERO stale callbacks or writes upon cancellation!
 */
export async function runModeDCooperative(
  opts: SigmaModeDRunOptions,
  onProgress?: (progress: SigmaModeDProgress) => void,
): Promise<SigmaModeDResultEx> {
  const cfg = resolveModeDConfig(opts);
  const nowFn = opts.now ?? defaultNowMs;
  const yieldFn = opts.yieldTurn ?? defaultYieldTurn;
  const progressCb = onProgress ?? opts.onProgress;

  const outcome = await executeDriverCooperative(
    cfg,
    opts.cancellation,
    progressCb,
    nowFn,
    yieldFn,
  );

  if (outcome.cancelled) {
    return outcome.driver.buildCancelledResult(
      outcome.maxSliceMs,
      outcome.maxChunkMs,
      outcome.sliceCount,
      outcome.yieldCount,
    );
  }
  return outcome.driver.buildPooledResult(
    outcome.maxSliceMs,
    outcome.maxChunkMs,
    outcome.sliceCount,
    outcome.yieldCount,
  );
}

/**
 * Synchronous multi-replicate unbiased SE runner (`R` independent stratified offsets `u_1..u_R ~ U(0,1)`,
 * Guard #3). Bit-exact with `runModeDReplicateSE`.
 */
export function runModeDReplicateSESync(
  opts: SigmaModeDRunOptions,
  replicates: number = SIGMA_MODE_D_DEFAULT_REPLICATES,
): SigmaModeDReplicateSEResult {
  const R = assertPositiveInt(replicates, 'replicates');
  const cfg = resolveModeDConfig(opts, R);
  const nowFn = opts.now ?? defaultNowMs;
  const outcome = executeDriverSync(cfg, opts.cancellation, nowFn);
  return outcome.driver.buildReplicateSEResult(
    outcome.cancelled,
    outcome.maxSliceMs,
    outcome.maxChunkMs,
    outcome.sliceCount,
    outcome.yieldCount,
  );
}

/**
 * Cooperative async multi-replicate unbiased SE runner (`runModeDReplicateSE(opts, replicates = 4)`):
 * runs `R = 4` independent stratified offsets `u_1..u_R ~ Uniform(0, 1)` under `<= 8 ms`/slice `4L`
 * cooperative chunking with `requestGenId` cancellation, returning exact unbiased sample variance
 * and `replicateSe` across the `R` independent NELBO estimates (Guard #3 & Guard #6).
 */
export async function runModeDReplicateSE(
  opts: SigmaModeDRunOptions,
  replicates: number = SIGMA_MODE_D_DEFAULT_REPLICATES,
  onProgress?: (progress: SigmaModeDProgress) => void,
): Promise<SigmaModeDReplicateSEResult> {
  const R = assertPositiveInt(replicates, 'replicates');
  const cfg = resolveModeDConfig(opts, R);
  const nowFn = opts.now ?? defaultNowMs;
  const yieldFn = opts.yieldTurn ?? defaultYieldTurn;
  const progressCb = onProgress ?? opts.onProgress;

  const outcome = await executeDriverCooperative(
    cfg,
    opts.cancellation,
    progressCb,
    nowFn,
    yieldFn,
  );
  return outcome.driver.buildReplicateSEResult(
    outcome.cancelled,
    outcome.maxSliceMs,
    outcome.maxChunkMs,
    outcome.sliceCount,
    outcome.yieldCount,
  );
}

// ============================================================================
// `A-59` MULTI-CANDIDATE CHAR-LENGTH RANKER (ARBITRARY `L_cand != L'`)
// ============================================================================

function materializeSharedPromptKvSync(opts: SigmaModeDRankOptions): {
  readonly kvCache: SigmaKvCacheSlab | null;
  readonly promptTokenIds: Int32Array | undefined;
} {
  validatePromptSources(opts);
  const rawPrompt = opts.promptTokenIds ?? opts.promptIds;
  const V = opts.weights.config.vocabSize;
  const promptIds =
    rawPrompt !== undefined
      ? validateAndCopyTokenIds(rawPrompt, V, 'promptTokenIds', false)
      : undefined;

  if (opts.kvCache !== undefined && opts.kvCache !== null) {
    validateKvCacheCompat(opts.kvCache, opts.weights);
    return { kvCache: structuredClone(opts.kvCache), promptTokenIds: promptIds };
  }
  if (promptIds === undefined || promptIds.length === 0) {
    return { kvCache: null, promptTokenIds: promptIds };
  }

  const k = promptIds.length;
  const slab = createKvCacheSlab(
    opts.weights,
    Math.max(opts.weights.config.maxVizContextLen, k),
  );
  const inputHidden = embedCleanTokens(promptIds, opts.weights);
  const mask = buildSigmaAttentionMask({
    kind: 'M1',
    cachedPrefixLen: 0,
    qRows: k,
  });
  const posIds = new Int32Array(k);
  for (let i = 0; i < k; i++) {
    posIds[i] = i;
  }

  const pruneNL = opts.policy?.pruneLayerNL ?? true;
  let zeroOutMask: SigmaZeroOutPrunedRowMask | null = null;
  if (pruneNL) {
    const rowIndices: number[] = new Array<number>(k);
    for (let i = 0; i < k; i++) {
      rowIndices[i] = i;
    }
    zeroOutMask = {
      layerIndex: opts.weights.config.numHiddenLayers,
      rowIndices,
    };
  }

  const chunkSize = opts.chunkLayers ?? opts.weights.config.cooperativeChunkLayers;
  let state = initLayerChunkState({
    weights: opts.weights,
    inputHidden,
    mask,
    positionIds: posIds,
    kvCache: null,
    useDrafterLora: false,
    zeroOutPrunedRowMask: zeroOutMask,
    ropeTables: opts.ropeTables,
    chunkSize,
    requestGenId: opts.cancellation?.requestGenId ?? opts.requestGenId ?? 0,
  });
  while (!state.done) {
    state = stepLayerChunk(state, chunkSize);
  }
  const bb = finalizeLayerChunkState(state);
  appendKvCacheSlab(slab, bb.keys, bb.values, k, {
    tokenIds: promptIds,
    positionIds: posIds,
  });
  return { kvCache: slab, promptTokenIds: promptIds };
}

function buildRankedCandidateEntry(
  input: SigmaModeDCandidateInput,
  originalIndex: number,
  result: SigmaModeDResultEx,
  blockSize: number,
): { readonly entry: Omit<SigmaModeDRankCandidateEx, 'rank'>; readonly originalIndex: number } {
  const tokenIds = Int32Array.from(result.candidateTokenIds);
  const text = input.text ?? decodeSigmaTokens(tokenIds).join(' ');
  const charLength =
    input.charLength !== undefined ? input.charLength : Math.max(1, text.length);
  if (!Number.isFinite(charLength) || charLength <= 0.0) {
    throw new RangeError(
      `Invalid candidate charLength ${String(charLength)} at index ${originalIndex}: expected finite > 0.`,
    );
  }
  const tokenLength = tokenIds.length;
  const nelboTotal = result.nelbo;
  const nelboPerToken = result.nelboPerToken;
  const nelboPerChar = nelboTotal / charLength;
  const causalNllTotal = result.causalNll;
  const causalNllPerToken = result.causalNllPerToken;
  const causalNllPerChar = causalNllTotal / charLength;

  return {
    originalIndex,
    entry: {
      id: input.id ?? `cand_${originalIndex}`,
      label: input.label ?? `Candidate ${originalIndex + 1}`,
      tokenIds,
      text,
      charLength,
      tokenLength,
      result,
      nelboTotal,
      nelboPerToken,
      nelboPerChar,
      causalNllTotal,
      causalNllPerToken,
      causalNllPerChar,
      deltaCrossTotal: result.deltaCrossTotal,
      candidateLenDiffersFromBlockSize: tokenLength !== blockSize,
    },
  };
}

function sortAndFreezeRankedCandidates(
  scored: { readonly entry: Omit<SigmaModeDRankCandidateEx, 'rank'>; readonly originalIndex: number }[],
  rankBy: 'nelboPerChar' | 'nelboPerToken' | 'nelboTotal',
): readonly SigmaModeDRankCandidateEx[] {
  const keyOf = (e: Omit<SigmaModeDRankCandidateEx, 'rank'>): number => {
    if (rankBy === 'nelboTotal') {
      return e.nelboTotal;
    }
    if (rankBy === 'nelboPerToken') {
      return e.nelboPerToken;
    }
    return e.nelboPerChar;
  };

  scored.sort((a, b) => {
    const ka = keyOf(a.entry);
    const kb = keyOf(b.entry);
    if (ka !== kb) {
      return ka - kb;
    }
    if (a.entry.nelboPerToken !== b.entry.nelboPerToken) {
      return a.entry.nelboPerToken - b.entry.nelboPerToken;
    }
    if (a.entry.nelboTotal !== b.entry.nelboTotal) {
      return a.entry.nelboTotal - b.entry.nelboTotal;
    }
    return a.originalIndex - b.originalIndex;
  });

  const ranked: SigmaModeDRankCandidateEx[] = new Array<SigmaModeDRankCandidateEx>(scored.length);
  for (let i = 0; i < scored.length; i++) {
    ranked[i] = Object.freeze({
      ...scored[i].entry,
      rank: i + 1,
    });
  }
  return Object.freeze(ranked);
}

function attachRankSyncMeta(
  candidates: readonly SigmaModeDRankCandidateEx[],
  cancelled: boolean,
  requestGenId: number,
): SigmaModeDRankSyncResult {
  const arr = [...candidates] as SigmaModeDRankCandidateEx[] & {
    cancelled: boolean;
    requestGenId: number;
  };
  Object.defineProperty(arr, 'cancelled', {
    value: cancelled,
    enumerable: false,
    configurable: false,
    writable: false,
  });
  Object.defineProperty(arr, 'requestGenId', {
    value: requestGenId,
    enumerable: false,
    configurable: false,
    writable: false,
  });
  return Object.freeze(arr) as SigmaModeDRankSyncResult;
}

/**
 * Synchronous `A-59` multi-candidate char-length ranker (`rankModeDCandidates`).
 *
 * Scores arbitrarily many candidates (potentially with differing lengths `L_cand != L'`, zero
 * `L'`-chunking) against a shared clean prefix KV cache, computing `nelboTotal`, `nelboPerToken`,
 * and `nelboPerChar = nelboTotal / charLength`, returned sorted ascending!
 *
 * Short-circuits immediately whenever `opts.cancellation?.isCancelled()` or `res.cancelled`
 * triggers, returning an empty frozen array with `.cancelled === true` and `.requestGenId`.
 */
export function rankModeDCandidates(
  candidates: readonly SigmaModeDCandidateInput[],
  opts: SigmaModeDRankOptions,
): SigmaModeDRankSyncResult {
  const requestGenId = opts.cancellation?.requestGenId ?? opts.requestGenId ?? 0;
  const isCancelled = (): boolean =>
    opts.cancellation !== undefined && opts.cancellation.isCancelled();

  if (candidates.length === 0) {
    return attachRankSyncMeta([], isCancelled(), requestGenId);
  }
  if (isCancelled()) {
    return attachRankSyncMeta([], true, requestGenId);
  }

  candidates = structuredClone(candidates);
  const { weights, cancellation, onProgress: progressHook, now, yieldTurn, ...values } = opts;
  opts = { ...structuredClone(values), weights, cancellation, onProgress: progressHook, now, yieldTurn };
  const rankBy = opts.rankBy ?? 'nelboPerChar';
  const blockSize = opts.weights.config.blockSize;
  const { kvCache, promptTokenIds } = materializeSharedPromptKvSync(opts);
  if (isCancelled()) {
    return attachRankSyncMeta([], true, requestGenId);
  }

  const sharedSeed =
    opts.seed ?? deriveSigmaSeed(opts.weights.seed, 'modeD_rank', kvCache?.materializedLen ?? 0);

  const scored: {
    readonly entry: Omit<SigmaModeDRankCandidateEx, 'rank'>;
    readonly originalIndex: number;
  }[] = [];

  for (let i = 0; i < candidates.length; i++) {
    if (isCancelled()) {
      return attachRankSyncMeta([], true, requestGenId);
    }
    const cand = candidates[i];
    const res = runModeDSync({
      ...opts,
      kvCache,
      promptTokenIds,
      candidateTokenIds: cand.tokenIds,
      seed: sharedSeed,
    });
    if (res.cancelled || isCancelled()) {
      return attachRankSyncMeta([], true, requestGenId);
    }
    scored.push(buildRankedCandidateEntry(cand, i, res, blockSize));
  }

  return attachRankSyncMeta(sortAndFreezeRankedCandidates(scored, rankBy), false, requestGenId);
}

/**
 * Cooperative `<= 8 ms`/slice async `A-59` multi-candidate char-length ranker with
 * `requestGenId` cancellation and zero stale callbacks.
 */
export async function rankModeDCandidatesCooperative(
  candidates: readonly SigmaModeDCandidateInput[],
  opts: SigmaModeDRankOptions,
  onProgress?: (
    progress: SigmaModeDProgress & {
      readonly candidateIndex: number;
      readonly candidateCount: number;
    },
  ) => void,
): Promise<SigmaModeDRankCooperativeResult> {
  const requestGenId = opts.cancellation?.requestGenId ?? opts.requestGenId ?? 0;
  const isCancelled = (): boolean =>
    opts.cancellation !== undefined && opts.cancellation.isCancelled();

  if (candidates.length === 0) {
    return Object.freeze({
      candidates: Object.freeze([]),
      cancelled: isCancelled(),
      requestGenId,
      maxSliceMs: 0.0,
    });
  }
  if (isCancelled()) {
    return Object.freeze({
      candidates: Object.freeze([]),
      cancelled: true,
      requestGenId,
      maxSliceMs: 0.0,
    });
  }

  candidates = structuredClone(candidates);
  const { weights, cancellation, onProgress: progressHook, now, yieldTurn, ...values } = opts;
  opts = { ...structuredClone(values), weights, cancellation, onProgress: progressHook, now, yieldTurn };
  const rankBy = opts.rankBy ?? 'nelboPerChar';
  const blockSize = opts.weights.config.blockSize;
  const promptLenHint =
    opts.kvCache?.materializedLen ?? (opts.promptTokenIds ?? opts.promptIds)?.length ?? 0;
  const sharedSeed =
    opts.seed ?? deriveSigmaSeed(opts.weights.seed, 'modeD_rank', promptLenHint);

  const scored: {
    readonly entry: Omit<SigmaModeDRankCandidateEx, 'rank'>;
    readonly originalIndex: number;
  }[] = [];
  let maxSliceMs = 0.0;

  for (let i = 0; i < candidates.length; i++) {
    if (isCancelled()) {
      return Object.freeze({
        candidates: Object.freeze([]),
        cancelled: true,
        requestGenId,
        maxSliceMs,
      });
    }
    const cand = candidates[i];
    const candRes = await runModeDCooperative(
      {
        ...opts,
        candidateTokenIds: cand.tokenIds,
        seed: sharedSeed,
      },
      onProgress !== undefined
        ? (p) => {
            if (!isCancelled()) {
              onProgress(
                Object.freeze({
                  ...p,
                  candidateIndex: i,
                  candidateCount: candidates.length,
                }),
              );
            }
          }
        : undefined,
    );

    if (candRes.maxSliceMs > maxSliceMs) {
      maxSliceMs = candRes.maxSliceMs;
    }
    if (candRes.cancelled || isCancelled()) {
      return Object.freeze({
        candidates: Object.freeze([]),
        cancelled: true,
        requestGenId,
        maxSliceMs,
      });
    }

    scored.push(buildRankedCandidateEntry(cand, i, candRes, blockSize));
  }

  return Object.freeze({
    candidates: sortAndFreezeRankedCandidates(scored, rankBy),
    cancelled: false,
    requestGenId,
    maxSliceMs,
  });
}

// ============================================================================
// `A-60` ON-DEMAND SINGLE-DRAW DRILLDOWN RECONSTRUCTOR (ZERO PERSISTENT RAM)
// ============================================================================

/**
 * Reconstructs the exact `(z_{t_k}, e_clean, e_pred, readout)` tensors for a specific Mode D
 * diffusion stratum `drawIndex` (and optional `replicateIndex`) on demand — supporting View 7 ->
 * View 2 Stage 3/3 `A-60` click-to-sphere drilldown without holding 128 draw tensors in RAM.
 */
export function reconstructModeDDiffDrawState(
  opts: SigmaModeDRunOptions,
  drawIndex: number,
  replicateIndex = 0,
): SigmaModeDDrawDrilldownResult {
  const cfg = resolveModeDConfig(opts, Math.max(1, replicateIndex + 1));
  if (!Number.isInteger(drawIndex) || drawIndex < 0 || drawIndex >= cfg.kDiff) {
    throw new RangeError(
      `Invalid drawIndex ${String(drawIndex)}: expected integer in [0, ${cfg.kDiff - 1}].`,
    );
  }
  if (!Number.isInteger(replicateIndex) || replicateIndex < 0) {
    throw new RangeError(
      `Invalid replicateIndex ${String(replicateIndex)}: expected integer >= 0.`,
    );
  }

  const { kvCache } = materializeSharedPromptKvSync(opts);
  const T = cfg.promptLen;
  const lCand = cfg.candidateLen;
  const d = cfg.weights.config.hiddenSize;
  const V = cfg.weights.config.vocabSize;
  const dE = cfg.weights.config.latentDim;

  const repSeed = deriveSigmaSeed(cfg.baseSeed, 'modeD_rep', replicateIndex);
  const offsetU =
    replicateIndex === 0 && cfg.explicitOffsetU !== undefined
      ? cfg.explicitOffsetU
      : createSigmaPrng(deriveSigmaSeed(repSeed, 'offset')).nextOpenUnitFloat64();

  const tK = (drawIndex + offsetU) / cfg.kDiff;
  const evalRes = evalModeDSchedule(
    tK,
    cfg.scheduleKind,
    cfg.bernsteinIncrements,
    cfg.legacyMlp,
    cfg.gammaBounds,
    dE,
  );
  const snrPrime = computeModeDSnrPrimeFp64(evalRes, 'D');

  const epsScratch = new Float64Array(lCand * dE);
  const zT = new Float64Array(lCand * dE);
  const explicitNoise =
    replicateIndex === 0 && cfg.diffNoises !== undefined ? cfg.diffNoises[drawIndex] : undefined;
  sampleNoisyLatentFp64(
    cfg.eClean,
    evalRes.alpha,
    evalRes.sigma,
    explicitNoise,
    deriveSigmaSeed(repSeed, 'diff', drawIndex),
    epsScratch,
    zT,
  );

  const maskM5 = buildSigmaAttentionMask({
    kind: 'M5',
    cachedPrefixLen: T,
    candidateLen: lCand,
  });
  const posIds = new Int32Array(lCand);
  const startPos = T > 0 && kvCache !== null ? kvCache.positionIds[T - 1] + 1 : 0;
  for (let l = 0; l < lCand; l++) {
    posIds[l] = startPos + l;
  }

  const runM5Pass = (inputHidden: Float32Array): SigmaBackboneForwardResult => {
    let state = initLayerChunkState({
      weights: cfg.weights,
      inputHidden,
      mask: maskM5,
      positionIds: posIds,
      kvCache,
      useDrafterLora: false,
      ropeTables: cfg.ropeTables,
      chunkSize: cfg.chunkLayers,
      requestGenId: cfg.requestGenId,
    });
    while (!state.done) {
      state = stepLayerChunk(state, cfg.chunkLayers);
    }
    return finalizeLayerChunkState(state);
  };

  const l0Pass1 = assembleLayer0Continuous(zT, null, evalRes.gamma, false, cfg.weights, {
    seqLen: lCand,
    measureWeirDelta: false,
  });
  const bb1 = runM5Pass(l0Pass1.hCond);
  const readoutPass1 = denseReadoutFp64Acc({
    hidden: bb1.finalHidden,
    diffusionHead: cfg.weights.diffusionHead,
    eTilde: cfg.weights.eTilde,
    zT,
    alphaT: evalRes.alpha,
    sigmaT: evalRes.sigma,
    seqLen: lCand,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: cfg.disableOutputPrior,
    terminalMapBypass: false,
  });

  let readoutPass2: SigmaDenseReadoutResult | null = null;
  let finalHidden = bb1.finalHidden;
  let ePred = readoutPass1.expectedEmbedFp64;

  if (cfg.kappaFb === 2) {
    const l0Pass2 = assembleLayer0Continuous(
      zT,
      readoutPass1.expectedEmbed,
      evalRes.gamma,
      true,
      cfg.weights,
      { seqLen: lCand, measureWeirDelta: false },
    );
    const bb2 = runM5Pass(l0Pass2.hCond);
    finalHidden = bb2.finalHidden;
    readoutPass2 = denseReadoutFp64Acc({
      hidden: bb2.finalHidden,
      diffusionHead: cfg.weights.diffusionHead,
      eTilde: cfg.weights.eTilde,
      zT,
      alphaT: evalRes.alpha,
      sigmaT: evalRes.sigma,
      seqLen: lCand,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: cfg.disableOutputPrior,
      terminalMapBypass: false,
    });
    ePred = readoutPass2.expectedEmbedFp64;
  }

  const perTokenMse = new Float64Array(lCand);
  const perTokenIntegrand = new Float64Array(lCand);
  const negHalfSnrPrime = -0.5 * snrPrime;
  let integrand = 0.0;
  for (let l = 0; l < lCand; l++) {
    const base = l * dE;
    let mse = 0.0;
    for (let j = 0; j < dE; j++) {
      const err = ePred[base + j] - cfg.eClean[base + j];
      mse += err * err;
    }
    const dKl = negHalfSnrPrime * mse;
    perTokenMse[l] = mse;
    perTokenIntegrand[l] = dKl;
    integrand += dKl;
  }

  return Object.freeze({
    finalHidden,
    drawIndex,
    replicateIndex,
    t: tK,
    gamma: evalRes.gamma,
    alpha: evalRes.alpha,
    sigma: evalRes.sigma,
    snrPrime,
    eClean: Float64Array.from(cfg.eClean),
    zT,
    ePred: Float64Array.from(ePred),
    readoutPass1,
    readoutPass2,
    integrand,
    perTokenMse,
    perTokenIntegrand,
  });
}
