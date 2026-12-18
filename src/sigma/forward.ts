/**
 * Unified 26L/34L Ministral-3 Backbone, Layer-0 `FP32 -> BF16` Cast Weir, Resumable `4L` Chunks,
 * Live Layer-N_L Zero-Out Hook (`A-25`), Persistent `B = 1` KV Cache Slab, Dual-Path `A-06` Drag,
 * Modes B / A / A' (`U1`/`U2`/`U3`), and Post-Hoc `0.9` Stabilization (`arxiv.tex:3439`, Guard #1)
 * (`src/sigma/forward.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§4.2, §5.2, §5.3, §5.4, §5.7, §10.2, §13.1).
 *
 * Binding invariants:
 *   - 100% clean-room pure TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 *   - Resumable `4L` chunked stepping (`initLayerChunkState` -> `stepLayerChunk` -> `finalizeLayerChunkState`)
 *     and synchronous `runBackboneForward` share the exact same chunk loop -> bit-for-bit identical (`0 ULP`).
 *   - Live Layer-N_L Zero-Out Hook keeps Ops 1–3 (`Norm_1`, `W_K`+RoPE, `W_V` -> persistent KV write) LIVE
 *     and strictly zeroes Ops 4–10 (`Q`, attention, `W_O`, residuals, `Norm_2`, SwiGLU, `finalNorm`, heads):
 *     exact `0.000000` delta on noisy outputs & KV cache at `layerIndex === N_L` (`M4`/`M1`), versus immediate
 *     corruption at `layerIndex === N_L - 1` or on Mode C `III-A` Row 0.
 *   - Self-conditioning strictly carries UNSTEERED `e_fb <- e_c` before CFG/ST (never steered!).
 *   - Paper-Optimal vs. HF-Shipped toggles explicitly honored (`M3` packed vs. 2-pass CFG, `M4` fused vs.
 *     separate `_encode_clean()`, Layer-N_L pruning, terminal MAP bypass, `paper_alg3_M` vs. `hf_generate_M_plus_1`).
 */

import {
  buildSigmaAttentionMask,
  runGqaAttention,
} from './attention';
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
  applyLlama4QueryScaleInPlace,
  applySplitHalfRopeInPlace,
  buildSigmaRopeTables,
  createSigmaYarnConfigFromMini,
  f32ToBf16,
} from './rope';
import {
  alphaFromGammaFp64,
  alphaSqFromGammaFp64,
  buildPhasedDmdGrid,
  buildTimeGrid,
  computeSinusoidalGammaFeaturesFp32,
  computeZVarFp64,
  SIGMA_DEFAULT_EDM_RHO,
  sigmaFromGammaFp64,
  sigmaSqFromGammaFp64,
  stepSamplerFp64,
  stepU3PhasedDmdFp64,
} from './schedule';
import {
  createExecutionCoord,
  decodeSigmaToken,
  SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  resolveSigmaDmdSampling,
  SIGMA_MINI_VOCAB,
} from './spec';
import {
  computeAffineSteering,
  computeRetainedEnergyRho3,
  projectTo3D,
} from './steering';
import type {
  SigmaCancellationToken,
  SigmaDmdVariant,
  SigmaDualPathDragPreview,
  SigmaExecutionPolicy,
  SigmaKvCacheSlab,
  SigmaLayerChunkState,
  SigmaMaskKind,
  SigmaMaskMatrix,
  SigmaMiniConfig,
  SigmaModeAStepSnapshot,
  SigmaModeATrace,
  SigmaModeBStepSnapshot,
  SigmaModeBTrace,
  SigmaModelScale,
  SigmaPrng,
  SigmaProjectionBasis3D,
  SigmaRopeTables,
  SigmaStabilizationEntry,
  SigmaTimeGridKind,
  SigmaWeights,
  SigmaZeroOutPrunedRowMask,
} from './types';

// ============================================================================
// EXPORTED OPTION & RESULT INTERFACES
// ============================================================================

export interface SigmaKvCacheCreateOptions {
  readonly weightHash?: string;
  readonly branchId?: string;
}

export interface SigmaKvCacheAppendOptions {
  /** Starting row index inside `kLayers[l]` / `vLayers[l]` (default `0`). */
  readonly rowOffset?: number;
  /** Discrete token IDs corresponding to the appended clean rows (`length >= count`). */
  readonly tokenIds?: ArrayLike<number>;
  /** Explicit RoPE positions corresponding to appended clean rows (defaults to sequential `T_hist + i`). */
  readonly positionIds?: ArrayLike<number>;
  /** Whether to advance `committedLen` to at least `materializedLen` (default `true`). */
  readonly advanceCommitted?: boolean;
}

export interface SigmaKvCacheTruncateOptions {
  /** Optional logical `committedLen` (`>= newLen`; defaults to `newLen`). */
  readonly committedLen?: number;
  /** Zero out evicted tail entries for strict memory hygiene (default `true`). */
  readonly zeroEvicted?: boolean;
}

export interface SigmaLayer0AssemblyOptions {
  /** Compute Layer-0 `FP32 -> BF16` cast weir diagnostic delta (default `true`). */
  readonly measureWeirDelta?: boolean;
  /** Quantize Layer-0 output to IEEE-754 `bfloat16` at Layer-1 entry (default `false` for FP32 parity). */
  readonly applyBf16WeirCast?: boolean;
  /** Explicit sequence length (inferred from `zT.length / d_e` when omitted). */
  readonly seqLen?: number;
}

export interface SigmaLayer0AssemblyResult {
  readonly seqLen: number;
  readonly hiddenSize: number;
  readonly latentDim: number;
  readonly gamma: number;
  readonly alphaSq: number;
  readonly sigmaSq: number;
  /** Exact FP64 `v_z = alpha^2 / d_e + sigma^2`. */
  readonly zVar: number;
  /** Exact FP64 `sqrt(v_z)`. */
  readonly zStd: number;
  /** Variance-rescaled Layer-0 input `x_in = float32(z_t / sqrt(v_z))`: `[seqLen, d_e]`. */
  readonly xIn: Float32Array;
  /** 64D FP32 sinusoidal log-NSR feature `phi(gamma)`: `[d_sin]`. */
  readonly phiGamma: Float32Array;
  /** Unconditional Layer-0 hidden state `h_U^(0) = x_in @ A_z^T + phi(gamma) @ A_t^T`: `[seqLen, d]`. */
  readonly hUncond: Float32Array;
  /** Conditional Layer-0 hidden state `h_C^(0) = h_U^(0) + 1_sc * (sqrt(d_e) * e_fb) @ A_c^T`: `[seqLen, d]`. */
  readonly hCond: Float32Array;
  readonly useSelfCond: boolean;
  /** Maximum `|f32ToBf16(h) - h|` at the Layer-0 `FP32 -> BF16` cast weir. */
  readonly maxAbsWeirDelta: number;
  /** RMS `|f32ToBf16(h) - h|` across Layer-0 outputs. */
  readonly rmsWeirDelta: number;
  readonly weirCastApplied: boolean;
}

export interface SigmaBackboneForwardParams {
  readonly weights: SigmaWeights;
  /** Layer-0 assembled or clean embedded hidden states: `[numQueries, d]` (`FP32`). */
  readonly inputHidden: Float32Array;
  readonly mask: SigmaMaskMatrix;
  /** Absolute RoPE position IDs per active query row: `[numQueries]`. */
  readonly positionIds: Int32Array;
  /** Optional persistent KV cache prefix (`materializedLen >= mask.cachedPrefixLen`). */
  readonly kvCache?: SigmaKvCacheSlab | null;
  /** Optional Pass-1-only Mode C Q/V LoRA enable flag (default `false`). */
  readonly useDrafterLora?: boolean;
  /**
   * Explicit active row indices receiving Q/V LoRA when `useDrafterLora === true`.
   * When omitted and `useDrafterLora === true`, applies strictly to non-`'R'` diffusion rows
   * (automatically excluding Mode C `III-A` clean Row 0).
   */
  readonly loraRowIndices?: ReadonlySet<number>;
  /** Live Zero-Out Ablation hook (`A-25`): zeroes Ops 4–10 on `rowIndices` at 1-indexed `layerIndex`. */
  readonly zeroOutPrunedRowMask?: SigmaZeroOutPrunedRowMask | null;
  /** Optional custom RoPE tables (defaults to cached DeepSeek-V3 YaRN tables for `weights.config`). */
  readonly ropeTables?: SigmaRopeTables;
  /** Optional query head index (`0..H_q-1`) to capture attention weights at `captureLayerIndex`. */
  readonly captureHeadIndex?: number;
  /** Optional 1-indexed physical layer (`1..N_L`) at which to capture `captureHeadIndex` (default `N_L`). */
  readonly captureLayerIndex?: number;
  /** Cooperative chunk size (default `4` layers). */
  readonly chunkSize?: number;
  /** Monotonic request generation ID for cooperative cancellation tracking. */
  readonly requestGenId?: number;
  /** Optional cooperative cancellation token checked before each chunk. */
  readonly cancellation?: SigmaCancellationToken;
}

/**
 * Extended resumable `4L` chunk state carrying typed execution context and reusable scratch buffers
 * while strictly satisfying `SigmaLayerChunkState` from `src/sigma/types.ts`.
 */
export interface SigmaLayerChunkRunnerState extends SigmaLayerChunkState {
  readonly weights: SigmaWeights;
  readonly kvCache: SigmaKvCacheSlab | null;
  readonly ropeTables: SigmaRopeTables;
  readonly useDrafterLora: boolean;
  readonly loraRowIndices: ReadonlySet<number> | null;
  readonly zeroOutPrunedRowMask: SigmaZeroOutPrunedRowMask | null;
  readonly captureHeadIndex: number | undefined;
  readonly captureLayerIndex: number;
  readonly perLayerAllowedPairs: Int32Array;
  readonly inspectedHeadWeights: Float32Array | undefined;
  readonly cancelled: boolean;
  /** Internal reusable per-run scratch buffers (zero per-layer GC churn). */
  readonly _scratch: SigmaLayerChunkScratch;
}

interface SigmaLayerChunkScratch {
  readonly xNorm1: Float32Array;
  readonly xNorm2: Float32Array;
  readonly qBuf: Float32Array;
  readonly attnOutBuf: Float32Array;
  readonly ffnMidBuf: Float32Array;
  readonly loraBuf: Float32Array;
}

export interface SigmaBackboneForwardResult {
  readonly scale: SigmaModelScale;
  readonly weightHash: string;
  readonly numLayers: number;
  readonly numQueries: number;
  readonly hiddenSize: number;
  /** Pre-finalNorm residual hidden state `h^(N_L)` before `encoder.norm`: `[numQueries, d]`. */
  readonly preNormHidden: Float32Array;
  /** Post-finalNorm hidden state `RMSNorm(h^(N_L))`: `[numQueries, d]`. */
  readonly finalHidden: Float32Array;
  /** Per-layer post-RoPE keys `[N_L]` of `[numQueries, d_kv]`. */
  readonly keys: readonly Float32Array[];
  /** Per-layer values `[N_L]` of `[numQueries, d_kv]`. */
  readonly values: readonly Float32Array[];
  /** Per-layer mean row L2 norms `[N_L + 1]` (`0` = L0 front-end, `1..N_L` = physical layers). */
  readonly layerNorms: Float32Array;
  readonly mask: SigmaMaskMatrix;
  readonly positionIds: Int32Array;
  readonly totalAllowedPairs: number;
  readonly perLayerAllowedPairs: Int32Array;
  readonly inspectedHeadWeights?: Float32Array;
  readonly inspectedHeadIndex?: number;
  readonly inspectedLayerIndex?: number;
  readonly zeroOutPrunedRowMask: SigmaZeroOutPrunedRowMask | null;
  readonly usedDrafterLora: boolean;
}

export interface SigmaCleanEncodeOptions {
  /** Prune Layer-N_L Ops 4–10 on committed clean rows (default `false`). */
  readonly pruneLayerNL?: boolean;
  /** Keep the final appended clean row live at Layer N_L (for immediate `ar_head` prediction). */
  readonly keepLastRowLive?: boolean;
  /** Explicit zero-out hook override (takes precedence over `pruneLayerNL`). */
  readonly zeroOutPrunedRowMask?: SigmaZeroOutPrunedRowMask | null;
  readonly ropeTables?: SigmaRopeTables;
  readonly chunkSize?: number;
  readonly captureHeadIndex?: number;
  readonly captureLayerIndex?: number;
  readonly requestGenId?: number;
}

export interface SigmaCleanEncodeResult {
  readonly backbone: SigmaBackboneForwardResult | null;
  readonly kvCache: SigmaKvCacheSlab;
  readonly numTokens: number;
  readonly prunedRowCount: number;
  readonly allowedPairs: number;
}

export interface SigmaDualPathBaseState {
  /** Base noisy continuous state `z_t`: `[seqLen, d_e]` (`FP64` or `FP32`). */
  readonly zT: Float64Array | Float32Array;
  /** Base unsteered self-conditioning feedback `e_fb`: `[seqLen, d_e]` (null/omitted when SC off). */
  readonly eFb?: Float32Array | Float64Array | null;
  /** Whether Layer-0 self-conditioning `A_c` is active (defaults to `eFb != null`). */
  readonly useSelfCond?: boolean;
  /** Exact FP64 log-NSR `gamma(t)` at this denoising step. */
  readonly gamma: number;
  /** Active block length `seqLen` (inferred from `zT.length / d_e` when omitted). */
  readonly seqLen?: number;
  /** Base `diffusion_head` logits `h^(N_L) @ P_z^T`: `[seqLen, V]` (`FP32`). */
  readonly baseHeadLogits: Float32Array;
  /** Official HF flag `replaid_disable_output_prior` (default `false` => `Op-LogitPost` ON). */
  readonly disableOutputPrior?: boolean;
  /** Optional CFG scale `w >= 1` for full re-evaluation (default `1.0`). */
  readonly guidanceScale?: number;
  /** Optional score temperature `tau in (0, 1]` for full re-evaluation (default `1.0`). */
  readonly scoreTemp?: number;
  /** Optional explicit RoPE positions for full re-evaluation (default `T_hist + i`). */
  readonly positionIds?: Int32Array;
  /** Mask topology for full re-evaluation (`'M2'` | `'M3'` | `'M5'`; default `'M2'` or `'M3'` when CFG). */
  readonly maskKind?: 'M2' | 'M3' | 'M5';
  /** Optional custom RoPE tables. */
  readonly ropeTables?: SigmaRopeTables;
}

export interface SigmaDualPathDragPreviewResult extends SigmaDualPathDragPreview {
  /** Optional locked `Q_3` 3D projection of `perturbedZ`. */
  readonly perturbedZ3D?: readonly [number, number, number];
  /** Optional locked `Q_3` 3D projection of `previewExpectedEmbed`. */
  readonly previewExpectedEmbed3D?: readonly [number, number, number];
  /** Live per-vector retained energy `rho_3(perturbedZ)` under `basis3D`. */
  readonly perturbedZRetainedRho3?: number;
  /** Live per-vector retained energy `rho_3(previewExpectedEmbed)` under `basis3D`. */
  readonly previewEmbedRetainedRho3?: number;
  readonly basisLocked: boolean;
}

export interface SigmaDualPathFullEvalResult {
  readonly slotIndex: number;
  readonly gamma: number;
  readonly deltaZ: Float64Array;
  /** Full perturbed noisy block `[seqLen, d_e]`. */
  readonly perturbedZAll: Float64Array;
  readonly layer0: SigmaLayer0AssemblyResult;
  readonly backbone: SigmaBackboneForwardResult;
  readonly readout: SigmaDenseReadoutResult;
  readonly uncondReadout: SigmaDenseReadoutResult | null;
  /** Per-slot `max |headLogits_new - baseHeadLogits|`: `[seqLen]` (proves Path 1 & `A-45` cross-slot coupling). */
  readonly perSlotMaxAbsHeadLogitDelta: Float32Array;
  readonly draggedSlotHeadLogitDelta: number;
  readonly crossSlotMaxHeadLogitDelta: number;
  readonly draggedSlotPriorLogitDelta: number;
  readonly outputPriorEnabled: boolean;
}

export interface SigmaTopKToken {
  readonly tokenId: number;
  readonly tokenText: string;
  readonly prob: number;
}

export interface SigmaModeAStepSnapshotEx extends SigmaModeAStepSnapshot {
  /** Alias of `gammaT` (`FP64` log-NSR at this step). */
  readonly gamma: number;
  /** Exact `FP64` signal scale `alpha(gamma_t)`. */
  readonly alpha: number;
  /** Exact `FP64` noise scale `sigma(gamma_t)`. */
  readonly sigma: number;
  /** Alias of `eCond` (`[L', d_e]`, `FP32`). */
  readonly eC: Float32Array;
  /** Alias of `eUncond` (`[L', d_e]` or `null`). */
  readonly eU: Float32Array | null;
  /** Per-slot Top-K token distribution `[L'][K]`. */
  readonly topK: readonly (readonly SigmaTopKToken[])[];
  /** Conditional `diffusion_head` logits `[L', V]` (enables instant `A-06` dual-path preview). */
  readonly headLogits: Float32Array;
  /** Diagnostic Layer-0 `FP32 -> BF16` cast weir `maxAbsWeirDelta`. */
  readonly layer0WeirDelta: number;
}

export interface SigmaModeATraceResult extends SigmaModeATrace {
  readonly steps: readonly SigmaModeAStepSnapshotEx[];
  readonly cleanCommitMode: 'none' | 'fused_M4' | 'separate_M1';
  readonly layerNLPrunedCleanRows: number;
  readonly terminalUncondDiscarded: boolean;
  /** Final carried `z_t` (`[L', d_e]`, `FP64`) entering terminal readout. */
  readonly finalZT: Float64Array;
  /** Final unsteered `e_fb` (`[L', d_e]`, `FP32`) entering terminal readout. */
  readonly finalEFb: Float32Array;
  /** Terminal log-NSR level (`gamma_0` for Mode A / HF DMD; `bar_gamma_{M-1}` for Paper Alg. 3 DMD). */
  readonly terminalGamma: number;
  /** Mode A' DMD initial noise scale (`sigma(gamma_1)` for Paper Alg. 3, `1.0` for HF, `null` for Mode A). */
  readonly dmdInitNoiseScale: number | null;
  /** Mode A' checkpoint self-conditioning flag `I_fb in {0, 1}` (`null` for Mode A). */
  readonly dmdSelfCondFlag: 0 | 1 | null;
}

export interface SigmaModeAWindowOptions {
  readonly weights: SigmaWeights;
  readonly kvCache: SigmaKvCacheSlab;
  readonly policy?: SigmaExecutionPolicy;
  readonly sampler?: 'U1_ddpm' | 'U2_ddim';
  readonly timeGrid?: SigmaTimeGridKind;
  readonly edmRho?: number;
  readonly gammaBounds?: readonly [number, number];
  /** Number of reverse transitions `N >= 1` (`N + 1` total conditional evaluations incl. terminal MAP). */
  readonly numSteps: number;
  /** Active block length `L'` (default `weights.config.blockSize = 8`). */
  readonly blockSize?: number;
  /** Commit stride `S in [1, L']` (default `L'`). */
  readonly commitStride?: number;
  /** Remaining generation budget `G - |r|` so `k_b = min(S, remainingTokens)` (default `commitStride`). */
  readonly remainingTokens?: number;
  /** Embedding-space CFG scale `w >= 1` (default `1.0`). */
  readonly guidanceScale?: number;
  /** Score temperature `tau in (0, 1]` (default `1.0`). */
  readonly scoreTemp?: number;
  /** Enable Layer-0 unsteered self-conditioning `e_fb <- e_c` (default `true`). */
  readonly useSelfCond?: boolean;
  readonly windowIndex?: number;
  readonly seed?: number;
  readonly prng?: SigmaPrng;
  /** Optional CRN initial noisy block `[L', d_e]`. */
  readonly initialZ?: Float64Array | Float32Array;
  /** Optional per-step CRN Gaussian noise buffers for `U1_ddpm` (`length >= numSteps`). */
  readonly stepNoises?: readonly (Float64Array | Float32Array)[];
  /**
   * Pending clean tokens from the preceding window to commit before/with Step 0:
   * - `policy.useFusedM4 === true`: piggybacked onto Step 0 via mask `M4` (0 extra calls; Layer-N_L pruned if `policy.pruneLayerNL`).
   * - `policy.useFusedM4 === false`: committed via separate `_encode_clean()` `M1` pass before Step 0 (`+1` call).
   */
  readonly pendingCleanTokenIds?: Int32Array | readonly number[];
  /** Immediately commit this window's `committedTokenIds` to `kvCache` via `M1` after terminal MAP (default `false`). */
  readonly commitAfterWindow?: boolean;
  /** Explicit RoPE offset for unconditional branch `U` (default `0`; configurable for `A-35` shift tests). */
  readonly uncondPositionOffset?: number;
  /** Top-K entries captured per slot per step (default `8`). */
  readonly topK?: number;
  readonly ropeTables?: SigmaRopeTables;
  readonly chunkSize?: number;
  readonly requestGenId?: number;
}

export interface SigmaModeAPrimeWindowOptions {
  readonly weights: SigmaWeights;
  readonly kvCache: SigmaKvCacheSlab;
  readonly policy?: SigmaExecutionPolicy;
  /** Override DMD variant (`'paper_alg3_M'` vs. `'hf_generate_M_plus_1'`; defaults to `policy.dmdVariant`). */
  readonly dmdVariant?: SigmaDmdVariant;
  /** Number of distillation phases `M >= 1` (canonically `2 | 4 | 8 | 16`). */
  readonly numPhases?: number;
  /** Checkpoint self-conditioning flag `I_fb in {0, 1}` (defaults to `policy.dmdSelfCondFlag`). */
  readonly dmdSelfCondFlag?: 0 | 1;
  readonly gammaBounds?: readonly [number, number];
  readonly blockSize?: number;
  readonly commitStride?: number;
  readonly remainingTokens?: number;
  /** Native Phased DMD uses `w = 1.0`, `tau = 1.0`; optional overrides allow Bug-B reproduction. */
  readonly guidanceScale?: number;
  readonly scoreTemp?: number;
  readonly windowIndex?: number;
  readonly seed?: number;
  readonly prng?: SigmaPrng;
  readonly initialZ?: Float64Array | Float32Array;
  readonly stepNoises?: readonly (Float64Array | Float32Array)[];
  readonly pendingCleanTokenIds?: Int32Array | readonly number[];
  readonly commitAfterWindow?: boolean;
  readonly uncondPositionOffset?: number;
  readonly topK?: number;
  readonly ropeTables?: SigmaRopeTables;
  readonly chunkSize?: number;
  readonly requestGenId?: number;
}

export interface SigmaModeBStepOptions {
  readonly stepIndex?: number;
  /** Optional ground-truth target next token ID for exact causal NLL `-log p(targetTokenId)`. */
  readonly targetTokenId?: number;
  readonly zeroOutPrunedRowMask?: SigmaZeroOutPrunedRowMask | null;
  readonly ropeTables?: SigmaRopeTables;
  readonly chunkSize?: number;
  readonly captureHeadIndex?: number;
  readonly captureLayerIndex?: number;
  readonly requestGenId?: number;
}

export interface SigmaModeBStepResult extends SigmaModeBStepSnapshot {
  /** Exact Stream-1 causal NLL in nats (`-log p(targetTokenId ?? nextTokenId)`). */
  readonly nllCausal: number;
  /** Predictive entropy `H(p)` in nats. */
  readonly entropy: number;
  /** Updated persistent KV cache slab (same instance mutated in place). */
  readonly kvCache: SigmaKvCacheSlab;
  readonly backbone: SigmaBackboneForwardResult;
}

export interface SigmaCausalNllScoreResult {
  readonly promptLen: number;
  readonly candidateLen: number;
  readonly perTokenCausalNll: Float64Array;
  readonly totalCausalNll: number;
  readonly meanCausalNll: number;
}

export interface SigmaStabilizationOptions {
  /** Stabilization probability threshold (canonical `0.9`, `arxiv.tex:3439`). */
  readonly threshold?: number;
  /** Explicit layout for nested 2D arrays (`'step_major'` = `[step][slot][V]`, `'slot_major'` = `[slot][step][V]`). */
  readonly layout?: 'step_major' | 'slot_major';
  readonly tokenDecoder?: (tokenId: number) => string;
}

// ============================================================================
// INTERNAL VALIDATION, ROPE TABLE CACHE & LINEAR/NORM KERNELS
// ============================================================================

const ROPE_TABLE_CACHE = new WeakMap<SigmaMiniConfig, SigmaRopeTables>();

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

function isSigmaWeights(value: SigmaMiniConfig | SigmaWeights): value is SigmaWeights {
  return 'config' in value && 'weightHash' in value;
}

function defaultDecodeToken(tokenId: number): string {
  if (tokenId >= 0 && tokenId < SIGMA_MINI_VOCAB.length) {
    return decodeSigmaToken(tokenId);
  }
  return `tok_${tokenId}`;
}

/**
 * Returns cached DeepSeek-V3 YaRN RoPE tables for `config` (`maxLen = maxHeadroomContextLen = 256`).
 * Positions `>= tables.maxLen` (e.g. `>= 16384`) are evaluated on the fly in `applySplitHalfRopeInPlace`.
 */
export function getCachedRopeTables(config: SigmaMiniConfig): SigmaRopeTables {
  let tables = ROPE_TABLE_CACHE.get(config);
  if (tables === undefined) {
    tables = buildSigmaRopeTables(
      createSigmaYarnConfigFromMini(config),
      config.maxHeadroomContextLen,
    );
    ROPE_TABLE_CACHE.set(config, tables);
  }
  return tables;
}

/**
 * Computes mean row L2 norm across `numQueries` rows of width `dim`.
 */
function computeMeanRowL2Norm(data: Float32Array, numQueries: number, dim: number): number {
  if (numQueries === 0) {
    return 0.0;
  }
  let sumNorms = 0.0;
  for (let r = 0; r < numQueries; r++) {
    const base = r * dim;
    let sumSq = 0.0;
    for (let j = 0; j < dim; j++) {
      const v = data[base + j];
      sumSq += v * v;
    }
    sumNorms += Math.sqrt(sumSq);
  }
  return sumNorms / numQueries;
}

/**
 * Pre-RMSNorm (`S1` / `S2`): `FP32` `x * rsqrt(mean(x^2) + eps) * weight`.
 */
function rmsNormRowFp32(
  src: Float32Array,
  srcOff: number,
  weight: Float32Array,
  dst: Float32Array,
  dstOff: number,
  dim: number,
  eps: number,
): void {
  let sumSq = 0.0;
  for (let j = 0; j < dim; j++) {
    const v = src[srcOff + j];
    sumSq += v * v;
  }
  const invRms = 1.0 / Math.sqrt(sumSq / dim + eps);
  for (let j = 0; j < dim; j++) {
    dst[dstOff + j] = Math.fround(src[srcOff + j] * invRms * weight[j]);
  }
}

/**
 * Bias-free `FP32` row-vector matrix multiply: `dst[dstOff..dstOff+outDim] = src[srcOff..srcOff+inDim] @ weight^T`.
 */
function linearRowFp32(
  src: Float32Array,
  srcOff: number,
  weight: Float32Array,
  dst: Float32Array,
  dstOff: number,
  inDim: number,
  outDim: number,
): void {
  const inDim4 = inDim & ~3;
  for (let o = 0; o < outDim; o++) {
    const wOff = o * inDim;
    let acc = 0.0;
    let j = 0;
    for (; j < inDim4; j += 4) {
      acc += src[srcOff + j] * weight[wOff + j];
      acc += src[srcOff + j + 1] * weight[wOff + j + 1];
      acc += src[srcOff + j + 2] * weight[wOff + j + 2];
      acc += src[srcOff + j + 3] * weight[wOff + j + 3];
    }
    for (; j < inDim; j++) {
      acc += src[srcOff + j] * weight[wOff + j];
    }
    dst[dstOff + o] = acc;
  }
}

/**
 * Bias-free `FP32` row-vector matrix multiply with residual accumulation:
 * `dst[dstOff + o] = f32(dst[dstOff + o] + f32(dot(src, weight[o])))`.
 */
function linearRowAddResidualFp32(
  src: Float32Array,
  srcOff: number,
  weight: Float32Array,
  dst: Float32Array,
  dstOff: number,
  inDim: number,
  outDim: number,
): void {
  const inDim4 = inDim & ~3;
  for (let o = 0; o < outDim; o++) {
    const wOff = o * inDim;
    let acc = 0.0;
    let j = 0;
    for (; j < inDim4; j += 4) {
      acc += src[srcOff + j] * weight[wOff + j];
      acc += src[srcOff + j + 1] * weight[wOff + j + 1];
      acc += src[srcOff + j + 2] * weight[wOff + j + 2];
      acc += src[srcOff + j + 3] * weight[wOff + j + 3];
    }
    for (; j < inDim; j++) {
      acc += src[srcOff + j] * weight[wOff + j];
    }
    dst[dstOff + o] = dst[dstOff + o] + Math.fround(acc);
  }
}

/**
 * Adds Pass-1-only LoRA update `alphaScale * ((x @ loraA^T) @ loraB^T)` in place onto `dst[dstOff..dstOff+outDim]`.
 */
function addLoraRowInPlaceFp32(
  x: Float32Array,
  xOff: number,
  loraA: Float32Array,
  loraB: Float32Array,
  alphaScale: number,
  inDim: number,
  rank: number,
  outDim: number,
  loraBuf: Float32Array,
  dst: Float32Array,
  dstOff: number,
): void {
  for (let k = 0; k < rank; k++) {
    const aOff = k * inDim;
    let acc = 0.0;
    for (let j = 0; j < inDim; j++) {
      acc += x[xOff + j] * loraA[aOff + j];
    }
    loraBuf[k] = Math.fround(acc);
  }
  for (let o = 0; o < outDim; o++) {
    const bOff = o * rank;
    let acc = 0.0;
    for (let k = 0; k < rank; k++) {
      acc += loraBuf[k] * loraB[bOff + k];
    }
    dst[dstOff + o] = Math.fround(dst[dstOff + o] + Math.fround(alphaScale * acc));
  }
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

function computeSoftmaxProbsFromLogitsFp32(
  logits: Float32Array,
  seqLen: number,
  vocabSize: number,
): Float32Array {
  const probs = new Float32Array(seqLen * vocabSize);
  const expScratch = new Float64Array(vocabSize);
  for (let s = 0; s < seqLen; s++) {
    const base = s * vocabSize;
    let maxVal = logits[base];
    for (let v = 1; v < vocabSize; v++) {
      const val = logits[base + v];
      if (val > maxVal) {
        maxVal = val;
      }
    }
    let sumExp = 0.0;
    for (let v = 0; v < vocabSize; v++) {
      const w = Math.exp(logits[base + v] - maxVal);
      expScratch[v] = w;
      sumExp += w;
    }
    const invSum = 1.0 / sumExp;
    for (let v = 0; v < vocabSize; v++) {
      probs[base + v] = expScratch[v] * invSum;
    }
  }
  return probs;
}

function extractTopKPerSlot(
  probs: Float32Array,
  seqLen: number,
  vocabSize: number,
  topK: number,
): readonly (readonly SigmaTopKToken[])[] {
  const k = Math.min(Math.max(1, topK), vocabSize);
  const perSlot: (readonly SigmaTopKToken[])[] = new Array(seqLen);
  const indices = new Int32Array(vocabSize);

  for (let s = 0; s < seqLen; s++) {
    const base = s * vocabSize;
    // Partial top-K selection (deterministic ascending tokenId tie-breaker).
    const chosen: SigmaTopKToken[] = [];
    for (let v = 0; v < vocabSize; v++) {
      indices[v] = v;
    }
    for (let rank = 0; rank < k; rank++) {
      let bestIdx = rank;
      let bestTok = indices[rank];
      let bestProb = probs[base + bestTok];
      for (let j = rank + 1; j < vocabSize; j++) {
        const candTok = indices[j];
        const candProb = probs[base + candTok];
        if (candProb > bestProb || (candProb === bestProb && candTok < bestTok)) {
          bestIdx = j;
          bestTok = candTok;
          bestProb = candProb;
        }
      }
      if (bestIdx !== rank) {
        const tmp = indices[rank];
        indices[rank] = indices[bestIdx];
        indices[bestIdx] = tmp;
      }
      chosen.push(
        Object.freeze({
          tokenId: bestTok,
          tokenText: defaultDecodeToken(bestTok),
          prob: bestProb,
        }),
      );
    }
    perSlot[s] = Object.freeze(chosen);
  }
  return Object.freeze(perSlot);
}

// ============================================================================
// 1. PERSISTENT `B = 1` KV CACHE SLAB LIFECYCLE (`T_max_viz = 128`)
// ============================================================================

/**
 * Allocates a persistent `B = 1` KV cache slab (`[N_L]` layers of `K` and `V` of size
 * `maxLen * d_kv`, zero sliding-window eviction, initialized to `materializedLen = 0`).
 */
export function createKvCacheSlab(
  configOrWeights: SigmaMiniConfig | SigmaWeights,
  maxLen?: number,
  options?: SigmaKvCacheCreateOptions,
): SigmaKvCacheSlab {
  const config = isSigmaWeights(configOrWeights) ? configOrWeights.config : configOrWeights;
  const capacity = assertPositiveInt(maxLen ?? config.maxVizContextLen, 'maxLen');
  const numLayers = config.numHiddenLayers;
  const kvDim = config.kvProjOutDim;
  const weightHash =
    options?.weightHash ?? (isSigmaWeights(configOrWeights) ? configOrWeights.weightHash : '');
  const branchId = options?.branchId ?? 'main';

  const keys: Float32Array[] = new Array<Float32Array>(numLayers);
  const values: Float32Array[] = new Array<Float32Array>(numLayers);
  for (let l = 0; l < numLayers; l++) {
    keys[l] = new Float32Array(capacity * kvDim);
    values[l] = new Float32Array(capacity * kvDim);
  }

  return {
    scale: config.scale,
    weightHash,
    numLayers,
    kvDim,
    capacity,
    materializedLen: 0,
    committedLen: 0,
    tokenIds: new Int32Array(capacity),
    keys: Object.freeze(keys),
    values: Object.freeze(values),
    positionIds: new Int32Array(capacity),
    branchId,
  };
}

/**
 * True deep copy of a `SigmaKvCacheSlab` for Copy-on-Write (CoW) branching — ZERO buffer aliasing!
 */
export function cloneKvCacheSlab(
  slab: SigmaKvCacheSlab,
  newBranchId?: string,
): SigmaKvCacheSlab {
  const keys: Float32Array[] = new Array<Float32Array>(slab.numLayers);
  const values: Float32Array[] = new Array<Float32Array>(slab.numLayers);
  for (let l = 0; l < slab.numLayers; l++) {
    keys[l] = new Float32Array(slab.keys[l]);
    values[l] = new Float32Array(slab.values[l]);
  }

  return {
    scale: slab.scale,
    weightHash: slab.weightHash,
    numLayers: slab.numLayers,
    kvDim: slab.kvDim,
    capacity: slab.capacity,
    materializedLen: slab.materializedLen,
    committedLen: slab.committedLen,
    tokenIds: new Int32Array(slab.tokenIds),
    keys: Object.freeze(keys),
    values: Object.freeze(values),
    positionIds: new Int32Array(slab.positionIds),
    branchId: newBranchId ?? slab.branchId,
  };
}

/**
 * Appends `count` materialized KV slots from `kLayers` and `vLayers` onto `slab`.
 */
export function appendKvCacheSlab(
  slab: SigmaKvCacheSlab,
  kLayers: readonly (Float32Array | null)[],
  vLayers: readonly (Float32Array | null)[],
  count: number,
  options?: SigmaKvCacheAppendOptions,
): SigmaKvCacheSlab {
  const n = assertNonNegativeInt(count, 'count');
  if (n === 0) {
    return slab;
  }

  const rowOffset = assertNonNegativeInt(options?.rowOffset ?? 0, 'rowOffset');
  const startSlot = slab.materializedLen;
  if (startSlot + n > slab.capacity) {
    throw new RangeError(
      `KV cache slab capacity exceeded: materializedLen (${startSlot}) + count (${n}) > capacity (${slab.capacity}).`,
    );
  }
  if (kLayers.length !== slab.numLayers || vLayers.length !== slab.numLayers) {
    throw new RangeError(
      `KV layer count mismatch: slab has ${slab.numLayers} layers, got K=${kLayers.length}, V=${vLayers.length}.`,
    );
  }

  const kvDim = slab.kvDim;
  const srcStart = rowOffset * kvDim;
  const srcEnd = (rowOffset + n) * kvDim;
  const dstStart = startSlot * kvDim;

  for (let l = 0; l < slab.numLayers; l++) {
    const kSrc = kLayers[l];
    const vSrc = vLayers[l];
    if (kSrc === null || vSrc === null) {
      throw new RangeError(`Cannot append null KV buffer at layer ${l + 1}.`);
    }
    if (kSrc.length < srcEnd || vSrc.length < srcEnd) {
      throw new RangeError(
        `Source KV buffer too small at layer ${l + 1}: expected >= ${srcEnd}, got K=${kSrc.length}, V=${vSrc.length}.`,
      );
    }
    if (!(kSrc instanceof Float32Array) || !(vSrc instanceof Float32Array)) {
      throw new TypeError('KV rows must be Float32Array');
    }
    for (let i = srcStart; i < srcEnd; i++) {
      if (!Number.isFinite(kSrc[i]) || !Number.isFinite(vSrc[i])) throw new RangeError('Non-finite KV row');
    }
  }
  for (const ids of [options?.tokenIds, options?.positionIds]) {
    if (ids === undefined) continue;
    for (let i = 0; i < n; i++) {
      if (!Number.isInteger(ids[i]) || ids[i] < 0) throw new RangeError('Invalid KV token or position IDs');
    }
  }
  for (let l = 0; l < slab.numLayers; l++) {
    const kSrc = kLayers[l]!;
    const vSrc = vLayers[l]!;
    slab.keys[l].set(kSrc.subarray(srcStart, srcEnd), dstStart);
    slab.values[l].set(vSrc.subarray(srcStart, srcEnd), dstStart);
  }

  if (options?.tokenIds !== undefined) {
    if (options.tokenIds.length < n) {
      throw new RangeError(
        `tokenIds length (${options.tokenIds.length}) < append count (${n}).`,
      );
    }
    for (let i = 0; i < n; i++) {
      slab.tokenIds[startSlot + i] = options.tokenIds[i];
    }
  }

  if (options?.positionIds !== undefined) {
    if (options.positionIds.length < n) {
      throw new RangeError(
        `positionIds length (${options.positionIds.length}) < append count (${n}).`,
      );
    }
    for (let i = 0; i < n; i++) {
      slab.positionIds[startSlot + i] = options.positionIds[i];
    }
  } else {
    for (let i = 0; i < n; i++) {
      slab.positionIds[startSlot + i] = startSlot + i;
    }
  }

  slab.materializedLen = startSlot + n;
  if (options?.advanceCommitted !== false) {
    slab.committedLen = Math.max(slab.committedLen, slab.materializedLen);
  }
  return slab;
}

/**
 * Truncates `slab` back to `newLen` materialized KV slots (used by Mode C `L' - a` draft eviction).
 */
export function truncateKvCacheSlab(
  slab: SigmaKvCacheSlab,
  newLen: number,
  options?: SigmaKvCacheTruncateOptions,
): SigmaKvCacheSlab {
  const targetLen = assertNonNegativeInt(newLen, 'newLen');
  if (targetLen > slab.materializedLen) {
    throw new RangeError(
      `Cannot truncate KV cache upward: newLen (${targetLen}) > materializedLen (${slab.materializedLen}).`,
    );
  }

  const nextCommitted =
    options?.committedLen !== undefined
      ? assertNonNegativeInt(options.committedLen, 'committedLen')
      : targetLen;
  if (nextCommitted < targetLen || nextCommitted > slab.capacity) {
    throw new RangeError(
      `Invalid committedLen (${nextCommitted}) after truncate: expected in [${targetLen}, ${slab.capacity}].`,
    );
  }

  const oldLen = slab.materializedLen;
  if (options?.zeroEvicted !== false && targetLen < oldLen) {
    const kvDim = slab.kvDim;
    const clearStart = targetLen * kvDim;
    const clearEnd = oldLen * kvDim;
    for (let l = 0; l < slab.numLayers; l++) {
      slab.keys[l].fill(0, clearStart, clearEnd);
      slab.values[l].fill(0, clearStart, clearEnd);
    }
    slab.positionIds.fill(0, targetLen, oldLen);
    if (nextCommitted < slab.committedLen) {
      slab.tokenIds.fill(0, nextCommitted, slab.committedLen);
    }
  }

  slab.materializedLen = targetLen;
  slab.committedLen = nextCommitted;
  return slab;
}

/**
 * Exact unique backing `ArrayBufferLike` byte footprint of a `SigmaKvCacheSlab`.
 */
export function measureKvCacheSlabBytes(slab: SigmaKvCacheSlab): number {
  const buffers = new Set<ArrayBufferLike>();
  buffers.add(slab.tokenIds.buffer);
  buffers.add(slab.positionIds.buffer);
  for (let l = 0; l < slab.numLayers; l++) {
    buffers.add(slab.keys[l].buffer);
    buffers.add(slab.values[l].buffer);
  }
  let total = 0;
  for (const buf of buffers) {
    total += buf.byteLength;
  }
  return total;
}

// ============================================================================
// 2. LAYER-0 FRONT-END ASSEMBLY (`modeling:471–486`, AUDIT §4.2) & CLEAN EMBED
// ============================================================================

/**
 * Exact Layer-0 continuous front-end assembly (`modeling:471–486`, Audit §4.2):
 *
 *   v_z       = alpha^2 / d_e + sigma^2
 *   x_in      = float32(z_t / sqrt(v_z))
 *   h_U^(0)   = x_in @ A_z^T + phi(gamma) @ A_t^T
 *   h_C^(0)   = h_U^(0) + (useSelfCond ? (sqrt(d_e) * e_fb) @ A_c^T : 0)
 *
 * All three front-end projections execute in `FP32`; records optional `FP32 -> BF16` cast weir
 * diagnostic delta (`maxAbsWeirDelta`, `rmsWeirDelta`) without running SW-BF16 across 34 layers.
 */
export function assembleLayer0Continuous(
  zT: Float64Array | Float32Array,
  eFb: Float32Array | Float64Array | null | undefined,
  gamma: number,
  useSelfCond: boolean,
  weights: SigmaWeights,
  opts?: SigmaLayer0AssemblyOptions,
): SigmaLayer0AssemblyResult {
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const dSin = cfg.sinusoidalDim;
  const mFreq = cfg.sinusoidalFreqCount;

  if (!Number.isFinite(gamma)) {
    throw new RangeError(`assembleLayer0Continuous requires finite gamma, got ${String(gamma)}.`);
  }

  let seqLen: number;
  if (opts?.seqLen !== undefined) {
    seqLen = assertNonNegativeInt(opts.seqLen, 'seqLen');
    if (zT.length < seqLen * dE) {
      throw new RangeError(`zT buffer too small: expected >= ${seqLen * dE}, got ${zT.length}.`);
    }
  } else {
    if (zT.length % dE !== 0) {
      throw new RangeError(`zT length (${zT.length}) must be a multiple of latentDim (${dE}).`);
    }
    seqLen = zT.length / dE;
  }

  const hasEFb = useSelfCond && eFb !== null && eFb !== undefined;
  if (hasEFb && eFb.length < seqLen * dE) {
    throw new RangeError(`eFb buffer too small: expected >= ${seqLen * dE}, got ${eFb.length}.`);
  }

  const alphaSq = alphaSqFromGammaFp64(gamma);
  const sigmaSq = sigmaSqFromGammaFp64(gamma);
  const zVar = computeZVarFp64(gamma, dE);
  const zStd = Math.sqrt(zVar);
  const invZStd = 1.0 / zStd;

  const xIn = new Float32Array(seqLen * dE);
  for (let i = 0; i < seqLen * dE; i++) {
    xIn[i] = Math.fround(zT[i] * invZStd);
  }

  const phiGamma = computeSinusoidalGammaFeaturesFp32(gamma, mFreq);
  const timeProj = new Float32Array(d);
  linearRowFp32(phiGamma, 0, weights.aT, timeProj, 0, dSin, d);

  const hUncond = new Float32Array(seqLen * d);
  const hCond = new Float32Array(seqLen * d);
  const sqrtDe = Math.sqrt(dE);
  const scScaledRow = hasEFb ? new Float32Array(dE) : null;

  for (let s = 0; s < seqLen; s++) {
    const zBase = s * dE;
    const hBase = s * d;
    linearRowFp32(xIn, zBase, weights.aZ, hUncond, hBase, dE, d);
    for (let k = 0; k < d; k++) {
      const hu = Math.fround(hUncond[hBase + k] + timeProj[k]);
      hUncond[hBase + k] = hu;
      hCond[hBase + k] = hu;
    }

    if (hasEFb && scScaledRow !== null) {
      for (let j = 0; j < dE; j++) {
        scScaledRow[j] = Math.fround(sqrtDe * eFb[zBase + j]);
      }
      linearRowAddResidualFp32(scScaledRow, 0, weights.aC, hCond, hBase, dE, d);
    }
  }

  const measureWeirDelta = opts?.measureWeirDelta !== false;
  const applyBf16WeirCast = opts?.applyBf16WeirCast === true;
  let maxAbsWeirDelta = 0.0;
  let sumSqWeirDelta = 0.0;
  const totalElems = seqLen * d;

  if ((measureWeirDelta || applyBf16WeirCast) && totalElems > 0) {
    for (let i = 0; i < totalElems; i++) {
      const hc = hCond[i];
      const hcBf16 = f32ToBf16(hc);
      const diffC = Math.abs(hcBf16 - hc);
      if (diffC > maxAbsWeirDelta) {
        maxAbsWeirDelta = diffC;
      }
      sumSqWeirDelta += diffC * diffC;
      if (applyBf16WeirCast) {
        hCond[i] = hcBf16;
        hUncond[i] = f32ToBf16(hUncond[i]);
      }
    }
  }

  const rmsWeirDelta = totalElems > 0 && measureWeirDelta ? Math.sqrt(sumSqWeirDelta / totalElems) : 0.0;

  return {
    seqLen,
    hiddenSize: d,
    latentDim: dE,
    gamma,
    alphaSq,
    sigmaSq,
    zVar,
    zStd,
    xIn,
    phiGamma,
    hUncond,
    hCond,
    useSelfCond,
    maxAbsWeirDelta,
    rmsWeirDelta,
    weirCastApplied: applyBf16WeirCast,
  };
}

/**
 * Looks up Stream-1 clean token embeddings `U[tokenIds]` (`embedTokens`: `[V, d]`).
 */
export function embedCleanTokens(
  tokenIds: ArrayLike<number>,
  weights: SigmaWeights,
  out?: Float32Array,
): Float32Array {
  const seqLen = tokenIds.length;
  const d = weights.config.hiddenSize;
  const V = weights.config.vocabSize;
  const total = seqLen * d;

  let dst: Float32Array;
  if (out !== undefined) {
    if (out.length < total) {
      throw new RangeError(`embedCleanTokens out buffer too small: expected >= ${total}, got ${out.length}.`);
    }
    dst = out;
  } else {
    dst = new Float32Array(total);
  }

  const table = weights.embedTokens;
  for (let s = 0; s < seqLen; s++) {
    const id = tokenIds[s];
    if (!Number.isInteger(id) || id < 0 || id >= V) {
      throw new RangeError(`Invalid clean token ID ${String(id)} at index ${s}: expected integer in [0, ${V - 1}].`);
    }
    const srcOff = id * d;
    const dstOff = s * d;
    for (let j = 0; j < d; j++) {
      dst[dstOff + j] = table[srcOff + j];
    }
  }

  return dst;
}

// ============================================================================
// 3. UNIFIED 26L/34L MINISTRAL-3 BACKBONE, RESUMABLE `4L` CHUNKS & LAYER-N_L HOOK
// ============================================================================

const EMPTY_F32 = new Float32Array(0);

/**
 * Initializes resumable `4L` layer-chunk execution state for the unified 26L/34L backbone.
 * Clones `params.inputHidden` so the caller's input tensor is never mutated in place.
 */
export function initLayerChunkState(
  params: SigmaBackboneForwardParams,
): SigmaLayerChunkRunnerState {
  const { weights, mask, positionIds } = params;
  const cfg = weights.config;
  const numLayers = cfg.numHiddenLayers;
  const d = cfg.hiddenSize;
  const dQ = cfg.qProjOutDim;
  const dFf = cfg.intermediateSize;
  const qRows = mask.numQueries;

  if (params.inputHidden.length < qRows * d) {
    throw new RangeError(
      `inputHidden buffer too small: expected >= ${qRows * d}, got ${params.inputHidden.length}.`,
    );
  }
  if (positionIds.length < qRows) {
    throw new RangeError(
      `positionIds length (${positionIds.length}) < mask.numQueries (${qRows}).`,
    );
  }

  const kvCache = params.kvCache ?? null;
  if (kvCache !== null) {
    validateKvCacheCompat(kvCache, weights);
    if (kvCache.materializedLen < mask.cachedPrefixLen) {
      throw new RangeError(
        `KV cache materializedLen (${kvCache.materializedLen}) < mask.cachedPrefixLen (${mask.cachedPrefixLen}).`,
      );
    }
  } else if (mask.cachedPrefixLen > 0) {
    throw new RangeError(
      `Mask expects cachedPrefixLen=${mask.cachedPrefixLen} but kvCache is null.`,
    );
  }

  const zeroOut = params.zeroOutPrunedRowMask ?? null;
  if (zeroOut !== null) {
    if (!Number.isInteger(zeroOut.layerIndex) || zeroOut.layerIndex < 1 || zeroOut.layerIndex > numLayers) {
      throw new RangeError(
        `Invalid zeroOutPrunedRowMask.layerIndex (${String(zeroOut.layerIndex)}): expected integer in [1, ${numLayers}].`,
      );
    }
    for (let i = 0; i < zeroOut.rowIndices.length; i++) {
      const r = zeroOut.rowIndices[i];
      if (!Number.isInteger(r) || r < 0 || r >= qRows) {
        throw new RangeError(
          `Invalid zeroOutPrunedRowMask row index ${String(r)}: expected integer in [0, ${qRows - 1}].`,
        );
      }
    }
  }

  const captureLayerIndex = params.captureLayerIndex ?? numLayers;
  if (
    params.captureHeadIndex !== undefined &&
    (!Number.isInteger(captureLayerIndex) || captureLayerIndex < 1 || captureLayerIndex > numLayers)
  ) {
    throw new RangeError(
      `Invalid captureLayerIndex (${String(captureLayerIndex)}): expected integer in [1, ${numLayers}].`,
    );
  }

  // Clone input hidden states & positionIds so caller buffers remain strictly immutable.
  const hidden = new Float32Array(qRows * d);
  hidden.set(params.inputHidden.subarray(0, qRows * d));
  const posCopy = new Int32Array(qRows);
  posCopy.set(positionIds.subarray(0, qRows));

  const pendingKeys: (Float32Array | null)[] = new Array<Float32Array | null>(numLayers).fill(null);
  const pendingValues: (Float32Array | null)[] = new Array<Float32Array | null>(numLayers).fill(null);
  const layerNorms = new Float32Array(numLayers + 1);
  layerNorms[0] = computeMeanRowL2Norm(hidden, qRows, d);

  const useDrafterLora = params.useDrafterLora === true;
  let resolvedLoraRows: ReadonlySet<number> | null = null;
  if (useDrafterLora) {
    if (params.loraRowIndices !== undefined) {
      resolvedLoraRows = new Set<number>(params.loraRowIndices);
    } else {
      const nonCleanRows = new Set<number>();
      for (let r = 0; r < qRows; r++) {
        if (mask.queryRoles[r] !== 'R') {
          nonCleanRows.add(r);
        }
      }
      resolvedLoraRows = nonCleanRows;
    }
  }

  const ropeTables = params.ropeTables ?? getCachedRopeTables(cfg);

  return {
    scale: weights.scale,
    numLayers,
    nextLayerIndex: 1,
    hidden,
    numQueries: qRows,
    hiddenSize: d,
    positionIds: posCopy,
    mask,
    pendingKeys,
    pendingValues,
    layerNorms,
    done: false,
    requestGenId: params.requestGenId ?? 0,
    weights,
    kvCache,
    ropeTables,
    useDrafterLora,
    loraRowIndices: resolvedLoraRows,
    zeroOutPrunedRowMask: zeroOut,
    captureHeadIndex: params.captureHeadIndex,
    captureLayerIndex,
    perLayerAllowedPairs: new Int32Array(numLayers),
    inspectedHeadWeights: undefined,
    cancelled: false,
    _scratch: {
      xNorm1: new Float32Array(qRows * d),
      xNorm2: new Float32Array(qRows * d),
      qBuf: new Float32Array(qRows * dQ),
      attnOutBuf: new Float32Array(qRows * dQ),
      ffnMidBuf: new Float32Array(dFf),
      loraBuf: new Float32Array(weights.drafter.rank),
    },
  };
}

/**
 * Advances a resumable `SigmaLayerChunkRunnerState` by up to `chunkSize` (default `4`) physical
 * transformer layers. Identical bit-for-bit regardless of `chunkSize` (`1`, `4`, `8`, or `N_L`).
 */
export function stepLayerChunk(
  state: SigmaLayerChunkRunnerState,
  chunkSize = 4,
  cancellation?: SigmaCancellationToken,
): SigmaLayerChunkRunnerState {
  const layersToRun = assertPositiveInt(chunkSize, 'chunkSize');
  if (state.done || state.cancelled) {
    return state;
  }
  if (cancellation !== undefined && cancellation.isCancelled()) {
    return {
      ...state,
      cancelled: true,
    };
  }

  const {
    weights,
    kvCache,
    ropeTables,
    hidden,
    numQueries: qRows,
    positionIds,
    mask,
    pendingKeys,
    pendingValues,
    layerNorms,
    perLayerAllowedPairs,
    useDrafterLora,
    loraRowIndices,
    zeroOutPrunedRowMask,
    captureHeadIndex,
    captureLayerIndex,
    _scratch,
  } = state;

  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dQ = cfg.qProjOutDim;
  const dKv = cfg.kvProjOutDim;
  const dFf = cfg.intermediateSize;
  const hQ = cfg.numAttentionHeads;
  const hKv = cfg.numKeyValueHeads;
  const dH = cfg.headDim;
  const eps = cfg.rmsNormEps;
  const llama4Beta = cfg.llama4ScalingBeta;
  const origMaxPos = cfg.originalMaxPositionEmbeddings;
  const cachedPrefixLen = mask.cachedPrefixLen;
  const drafterRank = weights.drafter.rank;
  const drafterAlpha = weights.drafter.alphaScale;

  const { xNorm1, xNorm2, qBuf, attnOutBuf, ffnMidBuf, loraBuf } = _scratch;
  const endLayer = Math.min(state.numLayers, state.nextLayerIndex + layersToRun - 1);
  let capturedWeights = state.inspectedHeadWeights;

  for (let layerIdx = state.nextLayerIndex; layerIdx <= endLayer; layerIdx++) {
    const l0 = layerIdx - 1;
    const layer = weights.layers[l0];
    const {
      norm1,
      norm2,
      wQ,
      wK,
      wV,
      wO,
      wGate,
      wUp,
      wDown,
    } = layer;
    const drafterLayer = useDrafterLora ? weights.drafter.layers[l0] : null;

    // Determine if the live Layer-N_L (or arbitrary layer) zero-out hook targets this layer.
    let zeroOutSet: Set<number> | null = null;
    if (
      zeroOutPrunedRowMask !== null &&
      zeroOutPrunedRowMask.layerIndex === layerIdx &&
      zeroOutPrunedRowMask.rowIndices.length > 0
    ) {
      zeroOutSet = new Set<number>(zeroOutPrunedRowMask.rowIndices);
    }

    const kCur = new Float32Array(qRows * dKv);
    const vCur = new Float32Array(qRows * dKv);

    // Ops 1–4 per query row:
    //   Op 1: Pre-Attention RMSNorm (LIVE for all rows including pruned rows)
    //   Op 2: W_K + Split-Half DeepSeek-V3 YaRN RoPE (LIVE for all rows -> persistent KV)
    //   Op 3: W_V (+ Pass-1 V LoRA on loraRowIndices ONLY) (LIVE for all rows -> persistent KV)
    //   Op 4: W_Q (+ Pass-1 Q LoRA on loraRowIndices ONLY) + RoPE + Llama-4 Q scaling (ZEROED if in zeroOutSet)
    for (let r = 0; r < qRows; r++) {
      const rowHiddenOff = r * d;
      const rowKvOff = r * dKv;
      const rowQOff = r * dQ;
      const pos = positionIds[r];
      const isZeroed = zeroOutSet !== null && zeroOutSet.has(r);
      const applyLora = drafterLayer !== null && loraRowIndices !== null && loraRowIndices.has(r);

      // Op 1: Norm_1
      rmsNormRowFp32(hidden, rowHiddenOff, norm1, xNorm1, rowHiddenOff, d, eps);

      // Op 2: W_K + RoPE
      linearRowFp32(xNorm1, rowHiddenOff, wK, kCur, rowKvOff, d, dKv);
      applySplitHalfRopeInPlace(kCur, hKv, dH, pos, ropeTables, rowKvOff);

      // Op 3: W_V (+ optional Pass-1 V LoRA)
      linearRowFp32(xNorm1, rowHiddenOff, wV, vCur, rowKvOff, d, dKv);
      if (applyLora) {
        addLoraRowInPlaceFp32(
          xNorm1,
          rowHiddenOff,
          drafterLayer.loraV_A,
          drafterLayer.loraV_B,
          drafterAlpha,
          d,
          drafterRank,
          dKv,
          loraBuf,
          vCur,
          rowKvOff,
        );
      }

      // Op 4: W_Q (+ optional Pass-1 Q LoRA) + RoPE + Llama-4 scaling (strictly zeroed when pruned)
      if (isZeroed) {
        qBuf.fill(0, rowQOff, rowQOff + dQ);
      } else {
        linearRowFp32(xNorm1, rowHiddenOff, wQ, qBuf, rowQOff, d, dQ);
        if (applyLora) {
          addLoraRowInPlaceFp32(
            xNorm1,
            rowHiddenOff,
            drafterLayer.loraQ_A,
            drafterLayer.loraQ_B,
            drafterAlpha,
            d,
            drafterRank,
            dQ,
            loraBuf,
            qBuf,
            rowQOff,
          );
        }
        applySplitHalfRopeInPlace(qBuf, hQ, dH, pos, ropeTables, rowQOff);
        if (pos >= origMaxPos) {
          applyLlama4QueryScaleInPlace(qBuf, hQ, dH, pos, llama4Beta, origMaxPos, rowQOff);
        }
      }
    }

    // Store live per-layer K, V regardless of downstream pruning (Ops 2–3 stay LIVE!).
    (pendingKeys as (Float32Array | null)[])[l0] = kCur;
    (pendingValues as (Float32Array | null)[])[l0] = vCur;

    // Op 5: GQA Scaled Dot-Product Attention (pruned query rows skipped & zeroed)
    const kCache = kvCache !== null ? kvCache.keys[l0] : EMPTY_F32;
    const vCache = kvCache !== null ? kvCache.values[l0] : EMPTY_F32;
    const shouldCapture = captureHeadIndex !== undefined && layerIdx === captureLayerIndex;

    const attnRes = runGqaAttention({
      layerIndex: layerIdx,
      q: qBuf,
      kCache,
      vCache,
      kCur,
      vCur,
      mask,
      qRows,
      cachedPrefixLen,
      numQueryHeads: hQ,
      numKvHeads: hKv,
      headDim: dH,
      skipQueryRows: zeroOutSet ?? undefined,
      captureHeadIndex: shouldCapture ? captureHeadIndex : undefined,
      out: attnOutBuf,
    });
    perLayerAllowedPairs[l0] = attnRes.allowedPairs;
    if (shouldCapture && attnRes.inspectedHeadWeights !== undefined) {
      capturedWeights = attnRes.inspectedHeadWeights;
    }

    // Ops 6–8: W_O + Residual 1 -> Norm_2 -> SwiGLU FFN + Residual 2 (strictly zeroed on pruned rows)
    for (let r = 0; r < qRows; r++) {
      const rowHiddenOff = r * d;
      const rowQOff = r * dQ;

      if (zeroOutSet !== null && zeroOutSet.has(r)) {
        // Zero Ops 6–8 residual state on pruned row `r`:
        //   - At `layerIdx === N_L` on clean M4/M1 rows, K^(N_L)/V^(N_L) and all noisy rows have 0.000000 delta,
        //     while Ops 9–10 (`finalNorm` & heads) produce exact 0.0 on row `r` (corrupting Mode C III-A Row 0!).
        //   - At `layerIdx === N_L - 1`, zeroed residual immediately corrupts Layer N_L K/V and downstream rows!
        hidden.fill(0, rowHiddenOff, rowHiddenOff + d);
        continue;
      }

      // Op 6: W_O + Residual 1
      linearRowAddResidualFp32(attnOutBuf, rowQOff, wO, hidden, rowHiddenOff, dQ, d);

      // Op 7: Norm_2 (Pre-FFN RMSNorm)
      rmsNormRowFp32(hidden, rowHiddenOff, norm2, xNorm2, rowHiddenOff, d, eps);

      // Op 8: SwiGLU FFN (`silu(x W_gate^T) * (x W_up^T)`) + W_down + Residual 2
      const d4 = d & ~3;
      for (let m = 0; m < dFf; m++) {
        const wOff = m * d;
        let gateAcc = 0.0;
        let upAcc = 0.0;
        let j = 0;
        for (; j < d4; j += 4) {
          const x0 = xNorm2[rowHiddenOff + j];
          const x1 = xNorm2[rowHiddenOff + j + 1];
          const x2 = xNorm2[rowHiddenOff + j + 2];
          const x3 = xNorm2[rowHiddenOff + j + 3];
          gateAcc += x0 * wGate[wOff + j];
          gateAcc += x1 * wGate[wOff + j + 1];
          gateAcc += x2 * wGate[wOff + j + 2];
          gateAcc += x3 * wGate[wOff + j + 3];
          upAcc += x0 * wUp[wOff + j];
          upAcc += x1 * wUp[wOff + j + 1];
          upAcc += x2 * wUp[wOff + j + 2];
          upAcc += x3 * wUp[wOff + j + 3];
        }
        for (; j < d; j++) {
          const xVal = xNorm2[rowHiddenOff + j];
          gateAcc += xVal * wGate[wOff + j];
          upAcc += xVal * wUp[wOff + j];
        }
        const gateF32 = Math.fround(gateAcc);
        const upF32 = Math.fround(upAcc);
        let sig: number;
        if (gateF32 >= 0.0) {
          sig = 1.0 / (1.0 + Math.exp(-gateF32));
        } else {
          const e = Math.exp(gateF32);
          sig = e / (1.0 + e);
        }
        ffnMidBuf[m] = gateF32 * sig * upF32;
      }

      linearRowAddResidualFp32(ffnMidBuf, 0, wDown, hidden, rowHiddenOff, dFf, d);
    }

    layerNorms[layerIdx] = computeMeanRowL2Norm(hidden, qRows, d);
  }

  const nextLayerIndex = endLayer + 1;
  return {
    ...state,
    nextLayerIndex,
    done: nextLayerIndex > state.numLayers,
    inspectedHeadWeights: capturedWeights,
  };
}

/**
 * Applies terminal RMSNorm (`encoder.norm`, `S2`) once all `N_L` physical layers have completed,
 * returning finalized hidden states, per-layer K/V tensors, and telemetry.
 */
export function finalizeLayerChunkState(
  state: SigmaLayerChunkRunnerState,
): SigmaBackboneForwardResult {
  if (state.cancelled) {
    throw new Error('Cannot finalize a cancelled SigmaLayerChunkRunnerState.');
  }
  if (!state.done) {
    throw new Error(
      `Cannot finalize incomplete SigmaLayerChunkRunnerState: nextLayerIndex=${state.nextLayerIndex} of ${state.numLayers}.`,
    );
  }

  const {
    weights,
    hidden,
    numQueries: qRows,
    hiddenSize: d,
    numLayers,
    pendingKeys,
    pendingValues,
    layerNorms,
    mask,
    positionIds,
    perLayerAllowedPairs,
    inspectedHeadWeights,
    captureHeadIndex,
    captureLayerIndex,
    zeroOutPrunedRowMask,
    useDrafterLora,
  } = state;

  const eps = weights.config.rmsNormEps;
  const finalHidden = new Float32Array(qRows * d);
  const terminalZeroSet =
    zeroOutPrunedRowMask !== null && zeroOutPrunedRowMask.layerIndex === numLayers
      ? new Set<number>(zeroOutPrunedRowMask.rowIndices)
      : null;

  for (let r = 0; r < qRows; r++) {
    const off = r * d;
    if (terminalZeroSet !== null && terminalZeroSet.has(r)) {
      // Op 9 (`finalNorm`) strictly zeroed on Layer-N_L pruned rows.
      finalHidden.fill(0, off, off + d);
    } else {
      rmsNormRowFp32(hidden, off, weights.finalNorm, finalHidden, off, d, eps);
    }
  }

  const keys: Float32Array[] = new Array<Float32Array>(numLayers);
  const values: Float32Array[] = new Array<Float32Array>(numLayers);
  let totalAllowedPairs = 0;
  for (let l = 0; l < numLayers; l++) {
    const k = pendingKeys[l];
    const v = pendingValues[l];
    if (k === null || v === null) {
      throw new Error(`Missing materialized K/V at layer ${l + 1} during finalization.`);
    }
    keys[l] = k;
    values[l] = v;
    totalAllowedPairs += perLayerAllowedPairs[l];
  }

  const baseResult: SigmaBackboneForwardResult = {
    scale: weights.scale,
    weightHash: weights.weightHash,
    numLayers,
    numQueries: qRows,
    hiddenSize: d,
    preNormHidden: Float32Array.from(hidden),
    finalHidden,
    keys: Object.freeze(keys),
    values: Object.freeze(values),
    layerNorms: Float32Array.from(layerNorms),
    mask,
    positionIds: Int32Array.from(positionIds),
    totalAllowedPairs,
    perLayerAllowedPairs: Int32Array.from(perLayerAllowedPairs),
    zeroOutPrunedRowMask,
    usedDrafterLora: useDrafterLora,
  };

  if (inspectedHeadWeights !== undefined && captureHeadIndex !== undefined) {
    return {
      ...baseResult,
      inspectedHeadWeights,
      inspectedHeadIndex: captureHeadIndex,
      inspectedLayerIndex: captureLayerIndex,
    };
  }

  return baseResult;
}

/**
 * Synchronous full backbone forward pass implemented strictly as a thin loop over
 * `stepLayerChunk(..., 4)` so `4L` chunked execution and synchronous forward are **bit-for-bit identical**.
 */
export function runBackboneForward(
  params: SigmaBackboneForwardParams,
): SigmaBackboneForwardResult {
  const chunkSize = params.chunkSize ?? params.weights.config.cooperativeChunkLayers;
  let state = initLayerChunkState(params);
  while (!state.done) {
    state = stepLayerChunk(state, chunkSize, params.cancellation);
    if (state.cancelled) {
      throw new Error(`Backbone forward cancelled (requestGenId=${state.requestGenId}).`);
    }
  }
  return finalizeLayerChunkState(state);
}

/**
 * Encodes clean discrete tokens into the persistent KV cache via Stream-1 causal mask `M1`,
 * optionally pruning Layer-N_L Ops 4–10 on committed history rows (`S12`).
 */
export function encodeCleanTokensToKvCache(
  tokenIds: ArrayLike<number>,
  kvCache: SigmaKvCacheSlab,
  weights: SigmaWeights,
  options?: SigmaCleanEncodeOptions,
): SigmaCleanEncodeResult {
  validateKvCacheCompat(kvCache, weights);
  const k = tokenIds.length;
  if (k === 0) {
    return {
      backbone: null,
      kvCache,
      numTokens: 0,
      prunedRowCount: 0,
      allowedPairs: 0,
    };
  }

  const T = kvCache.materializedLen;
  if (T + k > kvCache.capacity) {
    throw new RangeError(
      `Clean KV encode exceeds slab capacity: T=${T}, k=${k}, capacity=${kvCache.capacity}.`,
    );
  }

  const inputHidden = embedCleanTokens(tokenIds, weights);
  const mask = buildSigmaAttentionMask({
    kind: 'M1',
    cachedPrefixLen: T,
    qRows: k,
  });
  const positionIds = new Int32Array(k);
  for (let i = 0; i < k; i++) {
    positionIds[i] = T + i;
  }

  let zeroOutMask: SigmaZeroOutPrunedRowMask | null = options?.zeroOutPrunedRowMask ?? null;
  if (zeroOutMask === null && options?.pruneLayerNL === true) {
    const pruneEnd = options.keepLastRowLive === true ? k - 1 : k;
    if (pruneEnd > 0) {
      const rowIndices: number[] = new Array<number>(pruneEnd);
      for (let i = 0; i < pruneEnd; i++) {
        rowIndices[i] = i;
      }
      zeroOutMask = {
        layerIndex: weights.config.numHiddenLayers,
        rowIndices,
      };
    }
  }

  const backbone = runBackboneForward({
    weights,
    inputHidden,
    mask,
    positionIds,
    kvCache,
    useDrafterLora: false,
    zeroOutPrunedRowMask: zeroOutMask,
    ropeTables: options?.ropeTables,
    chunkSize: options?.chunkSize,
    captureHeadIndex: options?.captureHeadIndex,
    captureLayerIndex: options?.captureLayerIndex,
    requestGenId: options?.requestGenId,
  });

  appendKvCacheSlab(kvCache, backbone.keys, backbone.values, k, {
    tokenIds,
    positionIds,
  });

  return {
    backbone,
    kvCache,
    numTokens: k,
    prunedRowCount: zeroOutMask ? zeroOutMask.rowIndices.length : 0,
    allowedPairs: mask.allowedPairs,
  };
}

// ============================================================================
// 4. DUAL-PATH `A-06` PERTURBATION (TIER-A `< 1 ms` PREVIEW + FULL BACKBONE EVAL)
// ============================================================================

/**
 * Tier-A `< 1 ms` interactive `A-06` dual-path drag preview (`Audit §4.2`, `§10.2`):
 * Updates BOTH:
 *   1. Layer-0 variance-rescaled residual delta `(x_in(z_t + delta_z) - x_in(z_t)) @ A_z^T`
 *   2. Terminal `Op-LogitPost` matched-filter delta `(alpha_t / sigma_t^2) * delta_z @ E_tilde^T`
 *      -> updated posterior probabilities, unnormalized `e_c`, and argmax token
 * under a strictly locked `Q_3` projection basis (zero basis recomputation during drag!).
 */
export function previewDualPathDrag(
  baseState: SigmaDualPathBaseState,
  slotIndex: number,
  deltaZ: Float64Array | Float32Array | readonly number[],
  weights: SigmaWeights,
  basis3D?: SigmaProjectionBasis3D | null,
): SigmaDualPathDragPreviewResult {
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;

  if (!Number.isFinite(baseState.gamma)) {
    throw new RangeError(`previewDualPathDrag requires finite gamma, got ${String(baseState.gamma)}.`);
  }
  const seqLen =
    baseState.seqLen !== undefined
      ? assertPositiveInt(baseState.seqLen, 'seqLen')
      : Math.floor(baseState.zT.length / dE);
  if (!Number.isInteger(slotIndex) || slotIndex < 0 || slotIndex >= seqLen) {
    throw new RangeError(`Invalid slotIndex ${String(slotIndex)}: expected integer in [0, ${seqLen - 1}].`);
  }
  if (deltaZ.length !== dE) {
    throw new RangeError(`deltaZ length (${deltaZ.length}) must equal latentDim (${dE}).`);
  }
  if (baseState.baseHeadLogits.length < seqLen * V) {
    throw new RangeError(
      `baseHeadLogits buffer too small: expected >= ${seqLen * V}, got ${baseState.baseHeadLogits.length}.`,
    );
  }

  const gamma = baseState.gamma;
  const zBase = slotIndex * dE;
  const deltaZCopy = new Float64Array(dE);
  const perturbedZ = new Float64Array(dE);
  const baseZSlot = new Float64Array(dE);
  for (let j = 0; j < dE; j++) {
    const dz = deltaZ[j];
    if (!Number.isFinite(dz)) {
      throw new RangeError(`Non-finite deltaZ[${j}] = ${String(dz)}.`);
    }
    deltaZCopy[j] = dz;
    baseZSlot[j] = baseState.zT[zBase + j];
    perturbedZ[j] = baseZSlot[j] + dz;
  }

  // Path 1: Exact Layer-0 `z_var` variance-rescaled residual delta `(x_in(z+dz) - x_in(z)) @ A_z^T`.
  const invZStd = 1.0 / Math.sqrt(computeZVarFp64(gamma, dE));
  const deltaXIn = new Float32Array(dE);
  for (let j = 0; j < dE; j++) {
    const xOld = Math.fround(baseZSlot[j] * invZStd);
    const xNew = Math.fround(perturbedZ[j] * invZStd);
    deltaXIn[j] = Math.fround(xNew - xOld);
  }

  const layer0ResidualDelta = new Float32Array(d);
  linearRowFp32(deltaXIn, 0, weights.aZ, layer0ResidualDelta, 0, dE, d);
  let deltaNormSq = 0.0;
  for (let k = 0; k < d; k++) {
    const v = layer0ResidualDelta[k];
    deltaNormSq += v * v;
  }
  const layer0DeltaNorm = Math.sqrt(deltaNormSq);

  // Path 2: Terminal `Op-LogitPost` matched-filter update on slot `slotIndex`.
  const outputPriorEnabled = baseState.disableOutputPrior !== true;
  const logitPriorDelta = new Float32Array(V);
  const postLogits = new Float32Array(V);
  const headOff = slotIndex * V;
  const eTilde = weights.eTilde;

  if (outputPriorEnabled) {
    const alphaT = alphaFromGammaFp64(gamma);
    const sigmaT = sigmaFromGammaFp64(gamma);
    const priorCoeffF32 = Math.fround(alphaT / (sigmaT * sigmaT));
    const oldZF32 = new Float32Array(dE);
    const newZF32 = new Float32Array(dE);
    for (let j = 0; j < dE; j++) {
      oldZF32[j] = Math.fround(baseZSlot[j]);
      newZF32[j] = Math.fround(perturbedZ[j]);
    }
    for (let v = 0; v < V; v++) {
      const eOff = v * dE;
      let dotOld = 0.0;
      let dotNew = 0.0;
      for (let j = 0; j < dE; j++) {
        const eVal = eTilde[eOff + j];
        dotOld += oldZF32[j] * eVal;
        dotNew += newZF32[j] * eVal;
      }
      const priorOld = Math.fround(priorCoeffF32 * dotOld);
      const priorNew = Math.fround(priorCoeffF32 * dotNew);
      logitPriorDelta[v] = Math.fround(priorNew - priorOld);
      postLogits[v] = Math.fround(baseState.baseHeadLogits[headOff + v] + priorNew);
    }
  } else {
    for (let v = 0; v < V; v++) {
      postLogits[v] = baseState.baseHeadLogits[headOff + v];
    }
  }

  // Exact FP64 softmax + unnormalized expectation `e_c = p @ E_tilde` for slot `slotIndex`.
  let maxLogit = postLogits[0];
  let previewArgmaxTokenId = 0;
  for (let v = 1; v < V; v++) {
    const val = postLogits[v];
    if (val > maxLogit) {
      maxLogit = val;
      previewArgmaxTokenId = v;
    }
  }

  const expScratch = new Float64Array(V);
  let sumExp = 0.0;
  for (let v = 0; v < V; v++) {
    const w = Math.exp(postLogits[v] - maxLogit);
    expScratch[v] = w;
    sumExp += w;
  }

  const invSum = 1.0 / sumExp;
  const previewProbs = new Float32Array(V);
  const embedAcc = new Float64Array(dE);
  for (let v = 0; v < V; v++) {
    const p = expScratch[v] * invSum;
    previewProbs[v] = p;
    const eOff = v * dE;
    for (let j = 0; j < dE; j++) {
      embedAcc[j] += p * eTilde[eOff + j];
    }
  }

  const previewExpectedEmbed = new Float32Array(dE);
  for (let j = 0; j < dE; j++) {
    previewExpectedEmbed[j] = embedAcc[j];
  }

  const basePreview: SigmaDualPathDragPreviewResult = {
    slotIndex,
    gamma,
    deltaZ: deltaZCopy,
    perturbedZ,
    layer0ResidualDelta,
    layer0DeltaNorm,
    logitPriorDelta,
    previewProbs,
    previewExpectedEmbed,
    previewArgmaxTokenId,
    outputPriorEnabled,
    basisLocked: basis3D?.locked ?? true,
  };

  if (basis3D !== null && basis3D !== undefined) {
    return {
      ...basePreview,
      perturbedZ3D: projectTo3D(perturbedZ, basis3D),
      previewExpectedEmbed3D: projectTo3D(previewExpectedEmbed, basis3D),
      perturbedZRetainedRho3: computeRetainedEnergyRho3(perturbedZ, basis3D),
      previewEmbedRetainedRho3: computeRetainedEnergyRho3(previewExpectedEmbed, basis3D),
    };
  }

  return basePreview;
}

/**
 * Full debounced/release `A-06` dual-path re-evaluation (`Audit §4.2`):
 * Propagates `deltaZ` on `slotIndex` through **BOTH**:
 *   1. Layer-0 `x_in(z_t + delta_z) @ A_z^T` -> full 26L/34L Ministral-3 backbone (coupling all slots via bidirectional attention, including `A-45` doomed trailing slots!), AND
 *   2. Terminal `Op-LogitPost` matched filter `(alpha_t / sigma_t^2) * (z_t + delta_z) @ E_tilde^T`.
 */
export function evaluateDualPathDragFull(
  baseState: SigmaDualPathBaseState,
  slotIndex: number,
  deltaZ: Float64Array | Float32Array | readonly number[],
  weights: SigmaWeights,
  kvCache: SigmaKvCacheSlab | null,
  policy: SigmaExecutionPolicy = SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
): SigmaDualPathFullEvalResult {
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;

  const seqLen =
    baseState.seqLen !== undefined
      ? assertPositiveInt(baseState.seqLen, 'seqLen')
      : Math.floor(baseState.zT.length / dE);
  if (!Number.isInteger(slotIndex) || slotIndex < 0 || slotIndex >= seqLen) {
    throw new RangeError(`Invalid slotIndex ${String(slotIndex)}: expected integer in [0, ${seqLen - 1}].`);
  }
  if (deltaZ.length !== dE) {
    throw new RangeError(`deltaZ length (${deltaZ.length}) must equal latentDim (${dE}).`);
  }

  const gamma = baseState.gamma;
  const deltaZCopy = new Float64Array(dE);
  const perturbedZAll = new Float64Array(seqLen * dE);
  for (let i = 0; i < seqLen * dE; i++) {
    perturbedZAll[i] = baseState.zT[i];
  }
  const slotOff = slotIndex * dE;
  for (let j = 0; j < dE; j++) {
    const dz = deltaZ[j];
    if (!Number.isFinite(dz)) {
      throw new RangeError(`Non-finite deltaZ[${j}] = ${String(dz)}.`);
    }
    deltaZCopy[j] = dz;
    perturbedZAll[slotOff + j] += dz;
  }

  const useSelfCond = baseState.useSelfCond ?? (baseState.eFb !== null && baseState.eFb !== undefined);
  const layer0 = assembleLayer0Continuous(
    perturbedZAll,
    baseState.eFb ?? null,
    gamma,
    useSelfCond,
    weights,
  );

  const cachedPrefixLen = kvCache !== null ? kvCache.materializedLen : 0;
  const useCfg = (baseState.guidanceScale ?? 1.0) !== 1.0;
  const maskKind =
    baseState.maskKind ?? (useCfg && policy.usePackedM3 ? 'M3' : 'M2');

  let backbone: SigmaBackboneForwardResult;
  let finalHiddenC: Float32Array;
  let finalHiddenU: Float32Array | null = null;

  if (maskKind === 'M3') {
    const mask = buildSigmaAttentionMask({
      kind: 'M3',
      cachedPrefixLen,
      blockSize: seqLen,
    });
    const packedHidden = new Float32Array(2 * seqLen * d);
    packedHidden.set(layer0.hCond, 0);
    packedHidden.set(layer0.hUncond, seqLen * d);
    const posIds = new Int32Array(2 * seqLen);
    for (let i = 0; i < seqLen; i++) {
      posIds[i] = baseState.positionIds ? baseState.positionIds[i] : cachedPrefixLen + i;
      posIds[seqLen + i] = i;
    }
    backbone = runBackboneForward({
      weights,
      inputHidden: packedHidden,
      mask,
      positionIds: posIds,
      kvCache,
      ropeTables: baseState.ropeTables,
    });
    finalHiddenC = backbone.finalHidden.subarray(0, seqLen * d);
    finalHiddenU = backbone.finalHidden.subarray(seqLen * d, 2 * seqLen * d);
  } else {
    const mask =
      maskKind === 'M5'
        ? buildSigmaAttentionMask({ kind: 'M5', cachedPrefixLen, candidateLen: seqLen })
        : buildSigmaAttentionMask({ kind: 'M2', cachedPrefixLen, blockSize: seqLen });
    const posIds = new Int32Array(seqLen);
    for (let i = 0; i < seqLen; i++) {
      posIds[i] = baseState.positionIds ? baseState.positionIds[i] : cachedPrefixLen + i;
    }
    backbone = runBackboneForward({
      weights,
      inputHidden: layer0.hCond,
      mask,
      positionIds: posIds,
      kvCache,
      ropeTables: baseState.ropeTables,
    });
    finalHiddenC = backbone.finalHidden;

    if (useCfg) {
      const maskU = buildSigmaAttentionMask({ kind: 'M2', cachedPrefixLen: 0, blockSize: seqLen });
      const posU = new Int32Array(seqLen);
      for (let i = 0; i < seqLen; i++) {
        posU[i] = i;
      }
      const bbU = runBackboneForward({
        weights,
        inputHidden: layer0.hUncond,
        mask: maskU,
        positionIds: posU,
        kvCache: null,
        ropeTables: baseState.ropeTables,
      });
      finalHiddenU = bbU.finalHidden;
    }
  }

  const disableOutputPrior = policy.disableOutputPrior || baseState.disableOutputPrior === true;
  const alphaT = alphaFromGammaFp64(gamma);
  const sigmaT = sigmaFromGammaFp64(gamma);

  const readout = denseReadoutFp64Acc({
    hidden: finalHiddenC,
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT: perturbedZAll,
    alphaT,
    sigmaT,
    seqLen,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior,
    terminalMapBypass: false,
  });

  const uncondReadout =
    finalHiddenU !== null
      ? denseReadoutFp64Acc({
          hidden: finalHiddenU,
          diffusionHead: weights.diffusionHead,
          eTilde: weights.eTilde,
          zT: perturbedZAll,
          alphaT,
          sigmaT,
          seqLen,
          hiddenSize: d,
          vocabSize: V,
          latentDim: dE,
          disableOutputPrior,
          terminalMapBypass: false,
        })
      : null;

  // Compute Path-1 backbone head-logit deltas across every slot (proving both self & cross-slot A-45 coupling).
  const perSlotMaxAbsHeadLogitDelta = new Float32Array(seqLen);
  let crossSlotMaxHeadLogitDelta = 0.0;
  for (let s = 0; s < seqLen; s++) {
    const off = s * V;
    let maxDiff = 0.0;
    for (let v = 0; v < V; v++) {
      const diff = Math.abs(readout.headLogits[off + v] - baseState.baseHeadLogits[off + v]);
      if (diff > maxDiff) {
        maxDiff = diff;
      }
    }
    perSlotMaxAbsHeadLogitDelta[s] = maxDiff;
    if (s !== slotIndex && maxDiff > crossSlotMaxHeadLogitDelta) {
      crossSlotMaxHeadLogitDelta = maxDiff;
    }
  }

  // Compute Path-2 `Op-LogitPost` prior-logit delta on the dragged slot.
  let draggedSlotPriorLogitDelta = 0.0;
  if (!disableOutputPrior) {
    const priorCoeffF32 = Math.fround(alphaT / (sigmaT * sigmaT));
    const slotBaseZ = new Float32Array(dE);
    for (let j = 0; j < dE; j++) {
      slotBaseZ[j] = Math.fround(baseState.zT[slotOff + j]);
    }
    const priorOff = slotIndex * V;
    for (let v = 0; v < V; v++) {
      const eOff = v * dE;
      let oldDot = 0.0;
      for (let j = 0; j < dE; j++) {
        oldDot += slotBaseZ[j] * weights.eTilde[eOff + j];
      }
      const oldPrior = Math.fround(priorCoeffF32 * oldDot);
      const diff = Math.abs(readout.priorLogits[priorOff + v] - oldPrior);
      if (diff > draggedSlotPriorLogitDelta) {
        draggedSlotPriorLogitDelta = diff;
      }
    }
  }

  return {
    slotIndex,
    gamma,
    deltaZ: deltaZCopy,
    perturbedZAll,
    layer0,
    backbone,
    readout,
    uncondReadout,
    perSlotMaxAbsHeadLogitDelta,
    draggedSlotHeadLogitDelta: perSlotMaxAbsHeadLogitDelta[slotIndex],
    crossSlotMaxHeadLogitDelta,
    draggedSlotPriorLogitDelta,
    outputPriorEnabled: !disableOutputPrior,
  };
}

// ============================================================================
// 5A. MODE B — EXACT STREAM-1 CAUSAL AUTOREGRESSIVE STEP & SEQUENCE
// ============================================================================

/**
 * Executes one exact Stream-1 `M1` causal autoregressive step through untied `ar_head`,
 * updating `kvCache` in place and returning logits, probabilities, exact `nllCausal`, and greedy next token.
 */
export function runModeBStep(
  tokenId: number,
  kvCache: SigmaKvCacheSlab,
  weights: SigmaWeights,
  _policy: SigmaExecutionPolicy = SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  options?: SigmaModeBStepOptions,
): SigmaModeBStepResult {
  validateKvCacheCompat(kvCache, weights);
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const V = cfg.vocabSize;

  if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= V) {
    throw new RangeError(`Invalid Mode B tokenId ${String(tokenId)}: expected integer in [0, ${V - 1}].`);
  }
  const target = options?.targetTokenId;
  if (target !== undefined && (!Number.isInteger(target) || target < 0 || target >= V)) {
    throw new RangeError('Invalid targetTokenId.');
  }
  const pos = kvCache.materializedLen;
  if (pos >= kvCache.capacity) {
    throw new RangeError(`Mode B KV cache full: materializedLen (${pos}) >= capacity (${kvCache.capacity}).`);
  }

  const inputHidden = embedCleanTokens([tokenId], weights);
  const mask = buildSigmaAttentionMask({
    kind: 'M1',
    cachedPrefixLen: pos,
    qRows: 1,
  });
  const positionIds = new Int32Array([pos]);

  const backbone = runBackboneForward({
    weights,
    inputHidden,
    mask,
    positionIds,
    kvCache,
    useDrafterLora: false,
    zeroOutPrunedRowMask: options?.zeroOutPrunedRowMask ?? null,
    ropeTables: options?.ropeTables,
    chunkSize: options?.chunkSize,
    captureHeadIndex: options?.captureHeadIndex,
    captureLayerIndex: options?.captureLayerIndex,
    requestGenId: options?.requestGenId,
  });

  appendKvCacheSlab(kvCache, backbone.keys, backbone.values, 1, {
    tokenIds: [tokenId],
    positionIds,
  });

  const logits = computeHeadLogitsFp32(backbone.finalHidden, weights.arHead, 1, d, V);

  let maxLogit = logits[0];
  let nextTokenId = 0;
  for (let v = 1; v < V; v++) {
    const val = logits[v];
    if (val > maxLogit) {
      maxLogit = val;
      nextTokenId = v;
    }
  }

  const expScratch = new Float64Array(V);
  let sumExp = 0.0;
  for (let v = 0; v < V; v++) {
    const w = Math.exp(logits[v] - maxLogit);
    expScratch[v] = w;
    sumExp += w;
  }

  const invSum = 1.0 / sumExp;
  const logZ = Math.log(sumExp);
  const probs = new Float32Array(V);
  let expectedCenteredLogit = 0.0;
  for (let v = 0; v < V; v++) {
    const p = expScratch[v] * invSum;
    probs[v] = p;
    expectedCenteredLogit += p * (logits[v] - maxLogit);
  }

  const nextTokenProb = probs[nextTokenId];
  const entropy = Math.max(0.0, logZ - expectedCenteredLogit);

  const scoredTokenId = options?.targetTokenId ?? nextTokenId;
  const nllCausal = Math.max(0.0, maxLogit + logZ - logits[scoredTokenId]);
  const stepIndex = options?.stepIndex ?? pos;

  const coord = createExecutionCoord({
    modelScale: weights.scale,
    weightHash: weights.weightHash,
    mode: 'B',
    windowIndex: 0,
    stepIndex,
    gamma: 0.0,
    streamBranch: 'R',
    committedLen: kvCache.committedLen,
    kvMaterializedLen: kvCache.materializedLen,
    layerIndex: cfg.numHiddenLayers,
    slotIndex: 0,
    branchId: kvCache.branchId,
    trajectorySource: 'ExactMiniature',
  });

  return {
    stepIndex,
    coord,
    inputTokenId: tokenId,
    positionId: pos,
    logits,
    probs,
    nextTokenId,
    nextTokenProb,
    nllNats: nllCausal,
    nllCausal,
    entropy,
    allowedPairs: mask.allowedPairs,
    kvCache,
    backbone,
  };
}

/**
 * Generates `numGenerateTokens` greedy tokens in Mode B (Stream-1 causal AR) starting from
 * `promptTokenIds` on a fresh or existing KV cache.
 */
export function runModeBSequence(
  promptTokenIds: ArrayLike<number>,
  numGenerateTokens: number,
  weights: SigmaWeights,
  kvCache?: SigmaKvCacheSlab,
  policy: SigmaExecutionPolicy = SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
): SigmaModeBTrace {
  const promptLen = promptTokenIds.length;
  const genCount = assertNonNegativeInt(numGenerateTokens, 'numGenerateTokens');
  const slab = kvCache ?? createKvCacheSlab(weights);
  validateKvCacheCompat(slab, weights);

  const steps: SigmaModeBStepSnapshot[] = [];
  const generated = new Int32Array(genCount);
  let totalNll = 0.0;

  // Prefill all prompt tokens except the last (or BOS if prompt is empty), then run causal steps.
  let curToken: number;
  if (promptLen === 0) {
    curToken = weights.config.bosTokenId;
  } else {
    if (promptLen > 1) {
      const prefixSlice = new Int32Array(promptLen - 1);
      for (let i = 0; i < promptLen - 1; i++) {
        prefixSlice[i] = promptTokenIds[i];
      }
      encodeCleanTokensToKvCache(prefixSlice, slab, weights, {
        pruneLayerNL: policy.pruneLayerNL,
      });
    }
    curToken = promptTokenIds[promptLen - 1];
  }

  for (let s = 0; s < genCount; s++) {
    const stepRes = runModeBStep(curToken, slab, weights, policy, { stepIndex: s });
    steps.push(stepRes);
    generated[s] = stepRes.nextTokenId;
    totalNll += stepRes.nllCausal;
    curToken = stepRes.nextTokenId;
  }

  return {
    mode: 'B',
    scale: weights.scale,
    weightHash: weights.weightHash,
    promptLen,
    generatedTokenIds: generated,
    steps: Object.freeze(steps),
    totalNllNats: totalNll,
    meanNllNats: genCount > 0 ? totalNll / genCount : 0.0,
  };
}

/**
 * Computes exact Stream-1 causal NLL (`-log p_causal(r_l | p, r_<l)`) for every token `r_l`
 * of `candidateTokenIds` conditioned on `promptTokenIds` (with exact shift-by-1 causal alignment
 * for Mode D `A-58` Dual-Density Non-Inequality comparison).
 */
export function scoreCausalNllSequence(
  promptTokenIds: ArrayLike<number>,
  candidateTokenIds: ArrayLike<number>,
  weights: SigmaWeights,
  policy: SigmaExecutionPolicy = SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
): SigmaCausalNllScoreResult {
  const promptLen = promptTokenIds.length;
  const candidateLen = candidateTokenIds.length;
  const perTokenCausalNll = new Float64Array(candidateLen);
  if (candidateLen === 0) {
    return {
      promptLen,
      candidateLen: 0,
      perTokenCausalNll,
      totalCausalNll: 0.0,
      meanCausalNll: 0.0,
    };
  }

  const totalSlots = Math.max(1, promptLen) + candidateLen;
  const slab = createKvCacheSlab(weights, Math.max(weights.config.maxVizContextLen, totalSlots));

  // Build exact conditioning sequence [p_0, ..., p_{T_p - 1}, r_0, ..., r_{L_cand - 2}]
  // (using BOS when prompt is empty) so token index `T_p - 1 + l` predicts `r_l`.
  const condPrefixLen = promptLen > 0 ? promptLen - 1 : 0;
  if (condPrefixLen > 0) {
    const prefix = new Int32Array(condPrefixLen);
    for (let i = 0; i < condPrefixLen; i++) {
      prefix[i] = promptTokenIds[i];
    }
    encodeCleanTokensToKvCache(prefix, slab, weights, {
      pruneLayerNL: policy.pruneLayerNL,
    });
  }

  const scoreInputs = new Int32Array(candidateLen);
  scoreInputs[0] = promptLen > 0 ? promptTokenIds[promptLen - 1] : weights.config.bosTokenId;
  for (let l = 1; l < candidateLen; l++) {
    scoreInputs[l] = candidateTokenIds[l - 1];
  }

  const T = slab.materializedLen;
  const inputHidden = embedCleanTokens(scoreInputs, weights);
  const mask = buildSigmaAttentionMask({
    kind: 'M1',
    cachedPrefixLen: T,
    qRows: candidateLen,
  });
  const positionIds = new Int32Array(candidateLen);
  for (let l = 0; l < candidateLen; l++) {
    positionIds[l] = T + l;
  }

  const backbone = runBackboneForward({
    weights,
    inputHidden,
    mask,
    positionIds,
    kvCache: slab,
    useDrafterLora: false,
  });

  const d = weights.config.hiddenSize;
  const V = weights.config.vocabSize;
  const logits = computeHeadLogitsFp32(backbone.finalHidden, weights.arHead, candidateLen, d, V);

  let totalCausalNll = 0.0;
  for (let l = 0; l < candidateLen; l++) {
    const targetId = candidateTokenIds[l];
    if (!Number.isInteger(targetId) || targetId < 0 || targetId >= V) {
      throw new RangeError(
        `Invalid candidate token ID ${String(targetId)} at index ${l}: expected integer in [0, ${V - 1}].`,
      );
    }
    const base = l * V;
    let maxLogit = logits[base];
    for (let v = 1; v < V; v++) {
      const val = logits[base + v];
      if (val > maxLogit) {
        maxLogit = val;
      }
    }
    let sumExp = 0.0;
    for (let v = 0; v < V; v++) {
      sumExp += Math.exp(logits[base + v] - maxLogit);
    }
    const nll = Math.max(0.0, maxLogit + Math.log(sumExp) - logits[base + targetId]);
    perTokenCausalNll[l] = nll;
    totalCausalNll += nll;
  }

  return {
    promptLen,
    candidateLen,
    perTokenCausalNll,
    totalCausalNll,
    meanCausalNll: totalCausalNll / candidateLen,
  };
}

// ============================================================================
// 5B. POST-HOC `0.9` STABILIZATION CRITERION (`arxiv.tex:3439`, GUARD #1)
// ============================================================================

/**
 * Exact retrospective `arxiv.tex:3439` Guard #1 stabilization criterion:
 *
 * For each slot `j`, defines stabilization step `k_j*` as the earliest evaluation step `k`
 * such that for ALL subsequent evaluations `k' >= k` through terminal step `N`:
 *   `argmax_v p_{k',j}(v) === finalArgmaxIds[j]` AND `p_{k',j}(finalArgmaxIds[j]) >= 0.9`.
 *
 * Assigns standard ascending lowest-rank competition ranks (`1, 1, 3, ...`) across stabilized
 * slots, and explicitly flags positions with `p_{N,j}(v_j*) < 0.9` (or mismatched terminal argmax)
 * as `neverStabilized: true, stabilizationStep: null, competitionRank: null, badge: 'NEVER >= 0.9'`.
 */
export function computePostHocStabilization(
  stepProbsPerSlot:
    | readonly (Float32Array | Float64Array)[]
    | readonly (readonly (Float32Array | Float64Array)[])[],
  finalArgmaxIds: Int32Array | readonly number[],
  options?: SigmaStabilizationOptions,
): readonly SigmaStabilizationEntry[] {
  const seqLen = finalArgmaxIds.length;
  const threshold = options?.threshold ?? 0.9;
  const tokenDecoder = options?.tokenDecoder ?? defaultDecodeToken;

  if (!Number.isFinite(threshold) || threshold <= 0.0 || threshold > 1.0) {
    throw new RangeError(`Invalid stabilization threshold ${String(threshold)}: expected finite in (0, 1].`);
  }

  if (seqLen === 0) {
    return Object.freeze([]);
  }

  const buildEmptyNeverList = (): readonly SigmaStabilizationEntry[] => {
    const out: SigmaStabilizationEntry[] = new Array<SigmaStabilizationEntry>(seqLen);
    for (let j = 0; j < seqLen; j++) {
      const tokId = finalArgmaxIds[j];
      out[j] = Object.freeze({
        slotIndex: j,
        terminalTokenId: tokId,
        terminalTokenText: tokenDecoder(tokId),
        terminalProb: 0.0,
        stabilizationStep: null,
        competitionRank: null,
        neverStabilized: true,
        badge: 'NEVER >= 0.9',
      });
    }
    return Object.freeze(out);
  };

  if (stepProbsPerSlot.length === 0) {
    return buildEmptyNeverList();
  }

  // Detect whether input is flat `[step]` of `Float32Array(seqLen * V)` or nested 2D `[step][slot][V]` / `[slot][step][V]`.
  const firstEntry = stepProbsPerSlot[0];
  const isNested2D = Array.isArray(firstEntry);

  let numSteps: number;
  let vocabSize: number;
  let getSlotStepProbSlice: (
    stepIdx: number,
    slotIdx: number,
  ) => { readonly arr: Float32Array | Float64Array; readonly offset: number };

  if (isNested2D) {
    const nested = stepProbsPerSlot as readonly (readonly (Float32Array | Float64Array)[])[];
    if (nested[0].length === 0) {
      return buildEmptyNeverList();
    }
    const inferredLayout: 'step_major' | 'slot_major' =
      options?.layout ??
      (nested.length === seqLen && nested[0].length !== seqLen ? 'slot_major' : 'step_major');

    if (inferredLayout === 'slot_major') {
      if (nested.length !== seqLen) {
        throw new RangeError(
          `slot_major stepProbsPerSlot outer length (${nested.length}) must equal finalArgmaxIds.length (${seqLen}).`,
        );
      }
      numSteps = nested[0].length;
      vocabSize = nested[0][0].length;
      getSlotStepProbSlice = (stepIdx, slotIdx) => ({
        arr: nested[slotIdx][stepIdx],
        offset: 0,
      });
    } else {
      numSteps = nested.length;
      if (nested[0].length !== seqLen) {
        throw new RangeError(
          `step_major stepProbsPerSlot slot count (${nested[0].length}) must equal finalArgmaxIds.length (${seqLen}).`,
        );
      }
      vocabSize = nested[0][0].length;
      getSlotStepProbSlice = (stepIdx, slotIdx) => ({
        arr: nested[stepIdx][slotIdx],
        offset: 0,
      });
    }
  } else {
    const flatSteps = stepProbsPerSlot as readonly (Float32Array | Float64Array)[];
    numSteps = flatSteps.length;
    if (flatSteps[0].length === 0 || flatSteps[0].length % seqLen !== 0) {
      throw new RangeError(
        `Flat stepProbsPerSlot[0] length (${flatSteps[0].length}) must be a positive multiple of seqLen (${seqLen}).`,
      );
    }
    vocabSize = flatSteps[0].length / seqLen;
    getSlotStepProbSlice = (stepIdx, slotIdx) => ({
      arr: flatSteps[stepIdx],
      offset: slotIdx * vocabSize,
    });
  }

  if (numSteps === 0 || vocabSize === 0) {
    return buildEmptyNeverList();
  }

  const stabSteps: (number | null)[] = new Array<number | null>(seqLen).fill(null);
  const terminalProbs = new Float64Array(seqLen);

  for (let j = 0; j < seqLen; j++) {
    const vStar = finalArgmaxIds[j];
    if (!Number.isInteger(vStar) || vStar < 0 || vStar >= vocabSize) {
      throw new RangeError(
        `Invalid finalArgmaxIds[${j}] = ${String(vStar)}: expected integer in [0, ${vocabSize - 1}].`,
      );
    }

    const qualifiesAt = (stepIdx: number): { readonly ok: boolean; readonly pStar: number } => {
      const { arr, offset } = getSlotStepProbSlice(stepIdx, j);
      const effectiveThreshold = arr instanceof Float32Array ? Math.fround(threshold) : threshold;
      let bestId = 0;
      let bestProb = arr[offset];
      for (let v = 1; v < vocabSize; v++) {
        const p = arr[offset + v];
        if (p > bestProb) {
          bestProb = p;
          bestId = v;
        }
      }
      const pStar = arr[offset + vStar];
      return {
        ok: bestId === vStar && pStar >= effectiveThreshold,
        pStar,
      };
    };

    const lastCheck = qualifiesAt(numSteps - 1);
    terminalProbs[j] = lastCheck.pStar;

    if (!lastCheck.ok) {
      stabSteps[j] = null;
      continue;
    }

    let earliest = numSteps - 1;
    while (earliest > 0 && qualifiesAt(earliest - 1).ok) {
      earliest--;
    }
    stabSteps[j] = earliest;
  }

  // Standard ascending lowest-rank competition ranking (`1, 1, 3, ...`) across stabilized slots.
  const stabilizedSlots: { readonly slotIndex: number; readonly step: number }[] = [];
  for (let j = 0; j < seqLen; j++) {
    const step = stabSteps[j];
    if (step !== null) {
      stabilizedSlots.push({ slotIndex: j, step });
    }
  }
  stabilizedSlots.sort((a, b) => (a.step !== b.step ? a.step - b.step : a.slotIndex - b.slotIndex));

  const competitionRanks: (number | null)[] = new Array<number | null>(seqLen).fill(null);
  let currentRank = 1;
  for (let idx = 0; idx < stabilizedSlots.length; idx++) {
    if (idx > 0 && stabilizedSlots[idx].step !== stabilizedSlots[idx - 1].step) {
      currentRank = idx + 1;
    }
    competitionRanks[stabilizedSlots[idx].slotIndex] = currentRank;
  }

  const entries: SigmaStabilizationEntry[] = new Array<SigmaStabilizationEntry>(seqLen);
  for (let j = 0; j < seqLen; j++) {
    const tokId = finalArgmaxIds[j];
    const step = stabSteps[j];
    const rank = competitionRanks[j];
    const neverStabilized = step === null || rank === null;
    entries[j] = Object.freeze({
      slotIndex: j,
      terminalTokenId: tokId,
      terminalTokenText: tokenDecoder(tokId),
      terminalProb: terminalProbs[j],
      stabilizationStep: step,
      competitionRank: rank,
      neverStabilized,
      badge: neverStabilized ? 'NEVER >= 0.9' : `#${rank} (step ${step})`,
    });
  }

  return Object.freeze(entries);
}

// ============================================================================
// 5C. INTERNAL CONTINUOUS BLOCK PASS HELPER (SHARED BY MODE A & MODE A')
// ============================================================================

interface ContinuousBlockPassOutcome {
  readonly finalHiddenC: Float32Array;
  readonly finalHiddenU: Float32Array | null;
  readonly maskKind: SigmaMaskKind;
  readonly allowedPairs: number;
  readonly forwardPasses: number;
  readonly prunedCleanRows: number;
  readonly layer0WeirDelta: number;
}

function executeContinuousBlockPass(params: {
  readonly zT: Float64Array;
  readonly eFb: Float32Array;
  readonly gamma: number;
  readonly useSelfCond: boolean;
  readonly useCfg: boolean;
  readonly weights: SigmaWeights;
  readonly kvCache: SigmaKvCacheSlab;
  readonly policy: SigmaExecutionPolicy;
  readonly blockSize: number;
  readonly pendingCleanTokenIds: Int32Array | readonly number[] | null;
  readonly uncondPositionOffset: number;
  readonly ropeTables?: SigmaRopeTables;
  readonly chunkSize?: number;
  readonly requestGenId?: number;
}): ContinuousBlockPassOutcome {
  const {
    zT,
    eFb,
    gamma,
    useSelfCond,
    useCfg,
    weights,
    kvCache,
    policy,
    blockSize: lPrime,
    pendingCleanTokenIds,
    uncondPositionOffset,
    ropeTables,
    chunkSize,
    requestGenId,
  } = params;

  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const nL = cfg.numHiddenLayers;

  const l0 = assembleLayer0Continuous(zT, eFb, gamma, useSelfCond, weights, {
    seqLen: lPrime,
  });

  const kClean = pendingCleanTokenIds !== null ? pendingCleanTokenIds.length : 0;

  // Fused `M4` piggybacked commit + denoise on Step 0 when `kClean > 0 && policy.useFusedM4`.
  if (kClean > 0 && policy.useFusedM4) {
    const tPrev = kvCache.materializedLen;
    if (tPrev + kClean > kvCache.capacity) {
      throw new RangeError(
        `Fused M4 clean append exceeds KV capacity: T_prev=${tPrev}, k=${kClean}, capacity=${kvCache.capacity}.`,
      );
    }
    const includeUncond = useCfg && policy.usePackedM3;
    const mask = buildSigmaAttentionMask({
      kind: 'M4',
      cachedPrefixLen: tPrev,
      cleanRows: kClean,
      blockSize: lPrime,
      includeUncond,
    });

    const cleanHidden = embedCleanTokens(pendingCleanTokenIds as ArrayLike<number>, weights);
    const totalRows = kClean + lPrime + (includeUncond ? lPrime : 0);
    const packedHidden = new Float32Array(totalRows * d);
    packedHidden.set(cleanHidden, 0);
    packedHidden.set(l0.hCond, kClean * d);
    if (includeUncond) {
      packedHidden.set(l0.hUncond, (kClean + lPrime) * d);
    }

    const posIds = new Int32Array(totalRows);
    for (let i = 0; i < kClean; i++) {
      posIds[i] = tPrev + i;
    }
    for (let i = 0; i < lPrime; i++) {
      posIds[kClean + i] = tPrev + kClean + i;
    }
    if (includeUncond) {
      for (let i = 0; i < lPrime; i++) {
        posIds[kClean + lPrime + i] = uncondPositionOffset + i;
      }
    }

    let zeroOutMask: SigmaZeroOutPrunedRowMask | null = null;
    if (policy.pruneLayerNL) {
      const rowIndices: number[] = new Array<number>(kClean);
      for (let i = 0; i < kClean; i++) {
        rowIndices[i] = i;
      }
      zeroOutMask = { layerIndex: nL, rowIndices };
    }

    const bb = runBackboneForward({
      weights,
      inputHidden: packedHidden,
      mask,
      positionIds: posIds,
      kvCache,
      useDrafterLora: false,
      zeroOutPrunedRowMask: zeroOutMask,
      ropeTables,
      chunkSize,
      requestGenId,
    });

    appendKvCacheSlab(kvCache, bb.keys, bb.values, kClean, {
      rowOffset: 0,
      tokenIds: pendingCleanTokenIds as ArrayLike<number>,
      positionIds: posIds.subarray(0, kClean),
    });

    const finalHiddenC = bb.finalHidden.subarray(kClean * d, (kClean + lPrime) * d);
    let finalHiddenU: Float32Array | null = includeUncond
      ? bb.finalHidden.subarray((kClean + lPrime) * d, (kClean + 2 * lPrime) * d)
      : null;
    let forwardPasses = 1;
    let allowedPairs = mask.allowedPairs;

    // If CFG is active with sequential HF 2-pass (`usePackedM3 === false`), run standalone `U`.
    if (useCfg && !includeUncond) {
      const maskU = buildSigmaAttentionMask({
        kind: 'M2',
        cachedPrefixLen: 0,
        blockSize: lPrime,
      });
      const posU = new Int32Array(lPrime);
      for (let i = 0; i < lPrime; i++) {
        posU[i] = uncondPositionOffset + i;
      }
      const bbU = runBackboneForward({
        weights,
        inputHidden: l0.hUncond,
        mask: maskU,
        positionIds: posU,
        kvCache: null,
        useDrafterLora: false,
        ropeTables,
        chunkSize,
        requestGenId,
      });
      finalHiddenU = bbU.finalHidden;
      forwardPasses += 1;
      allowedPairs += maskU.allowedPairs;
    }

    return {
      finalHiddenC,
      finalHiddenU,
      maskKind: 'M4',
      allowedPairs,
      forwardPasses,
      prunedCleanRows: zeroOutMask ? kClean : 0,
      layer0WeirDelta: l0.maxAbsWeirDelta,
    };
  }

  // Packed `M3` CFG (`1x` prefix conservation).
  const T = kvCache.materializedLen;
  if (useCfg && policy.usePackedM3) {
    const mask = buildSigmaAttentionMask({
      kind: 'M3',
      cachedPrefixLen: T,
      blockSize: lPrime,
    });
    const packedHidden = new Float32Array(2 * lPrime * d);
    packedHidden.set(l0.hCond, 0);
    packedHidden.set(l0.hUncond, lPrime * d);

    const posIds = new Int32Array(2 * lPrime);
    for (let i = 0; i < lPrime; i++) {
      posIds[i] = T + i;
      posIds[lPrime + i] = uncondPositionOffset + i;
    }

    const bb = runBackboneForward({
      weights,
      inputHidden: packedHidden,
      mask,
      positionIds: posIds,
      kvCache,
      useDrafterLora: false,
      ropeTables,
      chunkSize,
      requestGenId,
    });

    return {
      finalHiddenC: bb.finalHidden.subarray(0, lPrime * d),
      finalHiddenU: bb.finalHidden.subarray(lPrime * d, 2 * lPrime * d),
      maskKind: 'M3',
      allowedPairs: mask.allowedPairs,
      forwardPasses: 1,
      prunedCleanRows: 0,
      layer0WeirDelta: l0.maxAbsWeirDelta,
    };
  }

  // Unguided `M2` or sequential 2-pass HF CFG (`M2` C + standalone `M2` U).
  const maskC = buildSigmaAttentionMask({
    kind: 'M2',
    cachedPrefixLen: T,
    blockSize: lPrime,
  });
  const posC = new Int32Array(lPrime);
  for (let i = 0; i < lPrime; i++) {
    posC[i] = T + i;
  }

  const bbC = runBackboneForward({
    weights,
    inputHidden: l0.hCond,
    mask: maskC,
    positionIds: posC,
    kvCache,
    useDrafterLora: false,
    ropeTables,
    chunkSize,
    requestGenId,
  });

  if (!useCfg) {
    return {
      finalHiddenC: bbC.finalHidden,
      finalHiddenU: null,
      maskKind: 'M2',
      allowedPairs: maskC.allowedPairs,
      forwardPasses: 1,
      prunedCleanRows: 0,
      layer0WeirDelta: l0.maxAbsWeirDelta,
    };
  }

  const maskU = buildSigmaAttentionMask({
    kind: 'M2',
    cachedPrefixLen: 0,
    blockSize: lPrime,
  });
  const posU = new Int32Array(lPrime);
  for (let i = 0; i < lPrime; i++) {
    posU[i] = uncondPositionOffset + i;
  }

  const bbU = runBackboneForward({
    weights,
    inputHidden: l0.hUncond,
    mask: maskU,
    positionIds: posU,
    kvCache: null,
    useDrafterLora: false,
    ropeTables,
    chunkSize,
    requestGenId,
  });

  return {
    finalHiddenC: bbC.finalHidden,
    finalHiddenU: bbU.finalHidden,
    maskKind: 'M2',
    allowedPairs: maskC.allowedPairs + maskU.allowedPairs,
    forwardPasses: 2,
    prunedCleanRows: 0,
    layer0WeirDelta: l0.maxAbsWeirDelta,
  };
}

function steerBlockFp64(
  eC: Float32Array,
  eU: Float32Array | null,
  zT: Float64Array,
  alphaT: number,
  guidanceScale: number,
  scoreTemp: number,
  blockSize: number,
  latentDim: number,
): Float64Array {
  const eHat = new Float64Array(blockSize * latentDim);
  for (let s = 0; s < blockSize; s++) {
    const off = s * latentDim;
    const eCSlot = eC.subarray(off, off + latentDim);
    const eUSlot = eU !== null ? eU.subarray(off, off + latentDim) : eCSlot;
    const zSlot = zT.subarray(off, off + latentDim);
    const steered = computeAffineSteering(
      eCSlot,
      eUSlot,
      zSlot,
      alphaT,
      guidanceScale,
      scoreTemp,
    );
    eHat.set(steered.eHat, off);
  }
  return eHat;
}

// ============================================================================
// 5D. MODE A — BLOCKWISE CONTINUOUS DIFFUSION (`U1` DDPM / `U2` DDIM)
// ============================================================================

/**
 * Runs a full Mode A blockwise continuous diffusion window (`U1_ddpm` / `U2_ddim`), honoring:
 *   - Packed `M3` (`1x` prefix) vs. HF sequential 2-pass CFG (`policy.usePackedM3`),
 *   - Unsteered self-conditioning `e_fb <- e_c` before CFG / ST (never steered!),
 *   - Terminal MAP bypass (Paper skips `softmax`, `pE`, and `U` on Pass `N+1`; HF Eager runs & discards them),
 *   - Commit stride `S <= L'` + sacrificial lookahead (`k_b = min(S, remainingTokens)`),
 *   - Fused `M4` vs. separate `_encode_clean()` + Layer-N_L pruning toggle,
 *   - Full per-step trajectory trace + post-hoc `0.9` stabilization (`arxiv.tex:3439`).
 */
export function runModeAWindow(opts: SigmaModeAWindowOptions): SigmaModeATraceResult {
  return stagedWindow(opts, computeModeAWindow);
}

/** Complete fallible forward work before copying into the caller's original slab. */
export function publishSigmaKv(dst: SigmaKvCacheSlab, src: SigmaKvCacheSlab): void {
  for (let layer = 0; layer < dst.numLayers; layer++) {
    dst.keys[layer].set(src.keys[layer]);
    dst.values[layer].set(src.values[layer]);
  }
  dst.tokenIds.set(src.tokenIds);
  dst.positionIds.set(src.positionIds);
  dst.materializedLen = src.materializedLen;
  dst.committedLen = src.committedLen;
}

function stagedWindow<T extends SigmaModeAWindowOptions | SigmaModeAPrimeWindowOptions>(
  opts: T, compute: (input: T) => SigmaModeATraceResult,
): SigmaModeATraceResult {
  const kvCache = cloneKvCacheSlab(opts.kvCache);
  const result = compute({ ...opts, kvCache });
  if (!opts.commitAfterWindow) {
    const start = kvCache.materializedLen;
    const end = start + result.committedCount;
    if (end > kvCache.capacity) throw new RangeError('Deferred window exceeds logical capacity');
    kvCache.committedLen = end;
    kvCache.tokenIds.set(result.committedTokenIds, start);
  }
  publishSigmaKv(opts.kvCache, kvCache);
  return result;
}

function computeModeAWindow(opts: SigmaModeAWindowOptions): SigmaModeATraceResult {
  const { weights, kvCache } = opts;
  validateKvCacheCompat(kvCache, weights);

  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const nL = cfg.numHiddenLayers;

  const policy = opts.policy ?? SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
  const sampler: 'U1_ddpm' | 'U2_ddim' = opts.sampler ?? (policy.hfRevision === 'december' ? 'U1_ddpm' : 'U2_ddim');
  const timeGridKind: SigmaTimeGridKind =
    opts.timeGrid ?? (sampler === 'U1_ddpm' && policy.hfRevision !== 'december' ? 'G3_edm_sigma' : 'G2_uniform_gamma');
  const edmRho = opts.edmRho ?? SIGMA_DEFAULT_EDM_RHO;
  const gammaBounds = opts.gammaBounds ?? weights.gammaBounds;
  const numSteps = assertPositiveInt(opts.numSteps, 'numSteps');
  const lPrime = assertPositiveInt(opts.blockSize ?? cfg.blockSize, 'blockSize');
  const commitStride = assertPositiveInt(opts.commitStride ?? lPrime, 'commitStride');
  if (commitStride > lPrime) {
    throw new RangeError(`commitStride (${commitStride}) cannot exceed blockSize (${lPrime}).`);
  }
  const remainingTokens = assertNonNegativeInt(
    opts.remainingTokens ?? commitStride,
    'remainingTokens',
  );
  const guidanceScale = opts.guidanceScale ?? 1.0;
  const scoreTemp = opts.scoreTemp ?? (policy.hfRevision === 'december' ? 0.75 : 1.0);
  if (!Number.isFinite(guidanceScale)) {
    throw new RangeError(`Invalid guidanceScale ${String(guidanceScale)}: expected finite number.`);
  }
  if (!Number.isFinite(scoreTemp) || scoreTemp <= 0.0) {
    throw new RangeError(`Invalid scoreTemp ${String(scoreTemp)}: expected finite > 0.`);
  }

  const useSelfCond = opts.useSelfCond ?? true;
  const windowIndex = assertNonNegativeInt(opts.windowIndex ?? 0, 'windowIndex');
  const uncondPosOffset = assertNonNegativeInt(opts.uncondPositionOffset ??
    (!policy.usePackedM3 ? kvCache.materializedLen + (opts.pendingCleanTokenIds?.length ?? 0) : 0), 'uncondPositionOffset');
  const topKCount = assertPositiveInt(opts.topK ?? 8, 'topK');

  const prng: SigmaPrng =
    opts.prng ??
    createSigmaPrng(
      opts.seed ?? deriveSigmaSeed(weights.seed, 'modeA', sampler, windowIndex),
    );

  const grid = buildTimeGrid(
    timeGridKind,
    numSteps,
    weights.bernsteinIncrements,
    gammaBounds,
    edmRho,
  );

  // Initialize unit-variance FP64 noisy state `z_1 ~ N(0, I)` and zero self-conditioning `e_fb`.
  const totalLatent = lPrime * dE;
  let zT: Float64Array = new Float64Array(totalLatent);
  if (opts.initialZ !== undefined) {
    if (opts.initialZ.length !== totalLatent) {
      throw new RangeError(
        `initialZ length (${opts.initialZ.length}) must equal blockSize * latentDim (${totalLatent}).`,
      );
    }
    for (let i = 0; i < totalLatent; i++) {
      zT[i] = opts.initialZ[i];
    }
  } else {
    prng.fillGaussianF64(zT, 1.0);
  }
  let eFb: Float32Array = new Float32Array(totalLatent);

  const useCfg = guidanceScale !== 1.0;
  let totalForwardPasses = 0;
  let cleanCommitMode: 'none' | 'fused_M4' | 'separate_M1' = 'none';
  let layerNLPrunedCleanRows = 0;

  const pendingClean =
    opts.pendingCleanTokenIds !== undefined && opts.pendingCleanTokenIds.length > 0
      ? opts.pendingCleanTokenIds
      : null;

  // Separate `_encode_clean()` path when `policy.useFusedM4 === false` (`S14`).
  if (pendingClean !== null && !policy.useFusedM4) {
    const cleanRes = encodeCleanTokensToKvCache(pendingClean, kvCache, weights, {
      pruneLayerNL: policy.pruneLayerNL,
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      requestGenId: opts.requestGenId,
    });
    totalForwardPasses += 1;
    cleanCommitMode = 'separate_M1';
    layerNLPrunedCleanRows += cleanRes.prunedRowCount;
  }

  const steps: SigmaModeAStepSnapshotEx[] = new Array<SigmaModeAStepSnapshotEx>(numSteps);

  for (let stepIndex = 0; stepIndex < numSteps; stepIndex++) {
    const gammaT = grid.gammas[stepIndex];
    const gammaS = grid.gammas[stepIndex + 1];
    const tVal = grid.times[stepIndex];
    const sVal = grid.times[stepIndex + 1];
    const alphaT = alphaFromGammaFp64(gammaT);
    const sigmaT = sigmaFromGammaFp64(gammaT);

    const zTIn = Float64Array.from(zT);
    const eFbIn = Float32Array.from(eFb);

    const stepPendingClean = stepIndex === 0 && pendingClean !== null && policy.useFusedM4
      ? pendingClean
      : null;

    const pass = executeContinuousBlockPass({
      zT,
      eFb,
      gamma: gammaT,
      useSelfCond,
      useCfg,
      weights,
      kvCache,
      policy,
      blockSize: lPrime,
      pendingCleanTokenIds: stepPendingClean,
      uncondPositionOffset: uncondPosOffset,
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      requestGenId: opts.requestGenId,
    });

    totalForwardPasses += pass.forwardPasses;
    if (stepPendingClean !== null) {
      cleanCommitMode = 'fused_M4';
      layerNLPrunedCleanRows += pass.prunedCleanRows;
    }

    const readoutC = denseReadoutFp64Acc({
      hidden: pass.finalHiddenC,
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT,
      sigmaT,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: policy.disableOutputPrior,
      terminalMapBypass: false,
    });

    const readoutU =
      pass.finalHiddenU !== null
        ? denseReadoutFp64Acc({
            hidden: pass.finalHiddenU,
            diffusionHead: weights.diffusionHead,
            eTilde: weights.eTilde,
            zT,
            alphaT,
            sigmaT,
            seqLen: lPrime,
            hiddenSize: d,
            vocabSize: V,
            latentDim: dE,
            disableOutputPrior: policy.disableOutputPrior,
            terminalMapBypass: false,
          })
        : null;

    // BINDING INVARIANT: Self-conditioning strictly carries UNSTEERED `e_fb <- e_c` BEFORE CFG / ST!
    eFb = Float32Array.from(readoutC.expectedEmbed);

    const eCond = Float32Array.from(readoutC.expectedEmbed);
    const eUncond = readoutU !== null ? Float32Array.from(readoutU.expectedEmbed) : null;
    const eHat = steerBlockFp64(
      eCond,
      eUncond,
      zT,
      alphaT,
      guidanceScale,
      scoreTemp,
      lPrime,
      dE,
    );

    const stepRes = stepSamplerFp64(sampler, zT, eHat, gammaT, gammaS, {
      tau: scoreTemp,
      tauAlreadyApplied: true,
      latentDim: dE,
      noise: opts.stepNoises?.[stepIndex],
      prng,
    });

    const coord = createExecutionCoord({
      modelScale: weights.scale,
      weightHash: weights.weightHash,
      mode: 'A',
      windowIndex,
      stepIndex,
      gamma: gammaT,
      streamBranch: 'C',
      committedLen: kvCache.committedLen,
      kvMaterializedLen: kvCache.materializedLen,
      layerIndex: nL,
      slotIndex: 0,
      branchId: kvCache.branchId,
      trajectorySource: 'ExactMiniature',
    });

    steps[stepIndex] = {
      stepIndex,
      t: tVal,
      s: sVal,
      gammaT,
      gammaS,
      gamma: gammaT,
      alpha: alphaT,
      sigma: sigmaT,
      coord,
      zT: zTIn,
      eFbIn,
      eCond,
      eC: eCond,
      eUncond,
      eU: eUncond,
      eHat,
      zNext: stepRes.zNext,
      probs: readoutC.probs,
      argmaxTokenIds: readoutC.argmaxTokenIds,
      maxProbs: readoutC.maxProbs,
      expectedEmbedNorms: readoutC.expectedEmbedNorms,
      signFlip: stepRes.signFlip,
      maskKind: pass.maskKind,
      allowedPairs: pass.allowedPairs,
      contractionRows: useCfg ? 2 * lPrime : lPrime,
      topK: extractTopKPerSlot(readoutC.probs, lPrime, V, topKCount),
      headLogits: readoutC.headLogits,
      layer0WeirDelta: pass.layer0WeirDelta,
    };

    zT = stepRes.zNext;
  }

  // Pass N + 1: Terminal MAP Readout at `gamma_0`.
  // Paper-Optimal (`terminalMapBypass === true`): skips `softmax`, `p @ E_tilde`, AND `U` branch (`S13`).
  // HF-Eager (`terminalMapBypass === false`): computes & discards `softmax`, `p @ E_tilde`, AND `U` when `w !== 1`.
  const gamma0 = grid.gammas[numSteps];
  const alpha0 = alphaFromGammaFp64(gamma0);
  const sigma0 = sigmaFromGammaFp64(gamma0);
  const finalZT = Float64Array.from(zT);
  const finalEFb = Float32Array.from(eFb);

  const runTerminalUncond = !policy.terminalMapBypass && useCfg;
  const termPass = executeContinuousBlockPass({
    zT,
    eFb,
    gamma: gamma0,
    useSelfCond,
    useCfg: runTerminalUncond,
    weights,
    kvCache,
    policy,
    blockSize: lPrime,
    pendingCleanTokenIds: null,
    uncondPositionOffset: uncondPosOffset,
    ropeTables: opts.ropeTables,
    chunkSize: opts.chunkSize,
    requestGenId: opts.requestGenId,
  });
  totalForwardPasses += termPass.forwardPasses;

  const terminalReadout = denseReadoutFp64Acc({
    hidden: termPass.finalHiddenC,
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alpha0,
    sigmaT: sigma0,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: policy.disableOutputPrior,
    terminalMapBypass: policy.terminalMapBypass,
  });

  // HF-Eager runs and discards terminal U readout (`S13`).
  if (runTerminalUncond && termPass.finalHiddenU !== null) {
    denseReadoutFp64Acc({
      hidden: termPass.finalHiddenU,
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT: alpha0,
      sigmaT: sigma0,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: policy.disableOutputPrior,
      terminalMapBypass: false,
    });
  }

  // Commit stride `S <= L'` & sacrificial lookahead (`k_b = min(S, remainingTokens)`).
  const committedCount = Math.min(commitStride, remainingTokens, lPrime);
  const committedTokenIds = terminalReadout.argmaxTokenIds.slice(0, committedCount);
  const discardedLookaheadTokenIds = terminalReadout.argmaxTokenIds.slice(committedCount, lPrime);

  if (opts.commitAfterWindow === true && committedCount > 0) {
    const cleanAfter = encodeCleanTokensToKvCache(committedTokenIds, kvCache, weights, {
      pruneLayerNL: policy.pruneLayerNL,
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      requestGenId: opts.requestGenId,
    });
    totalForwardPasses += 1;
    if (cleanCommitMode === 'none') {
      cleanCommitMode = 'separate_M1';
    }
    layerNLPrunedCleanRows += cleanAfter.prunedRowCount;
  }

  // Post-hoc `0.9` stabilization across steps `0..N-1` plus terminal readout `t_N` (Guard #1).
  const allStepProbs: Float32Array[] = new Array<Float32Array>(numSteps + 1);
  for (let i = 0; i < numSteps; i++) {
    allStepProbs[i] = steps[i].probs;
  }
  allStepProbs[numSteps] = terminalReadout.terminalMapBypassed
    ? computeSoftmaxProbsFromLogitsFp32(terminalReadout.posteriorLogits, lPrime, V)
    : terminalReadout.probs;
  const stabilization = computePostHocStabilization(allStepProbs, terminalReadout.argmaxTokenIds);

  return {
    mode: 'A',
    scale: weights.scale,
    weightHash: weights.weightHash,
    windowIndex,
    sampler,
    timeGrid: timeGridKind,
    dmdVariant: null,
    blockSize: lPrime,
    commitStride,
    committedCount,
    guidanceScale,
    scoreTemp,
    numSteps,
    policy,
    steps: Object.freeze(steps),
    terminalReadout,
    committedTokenIds,
    discardedLookaheadTokenIds,
    stabilization,
    totalForwardPasses,
    nominalNfePerToken: committedCount > 0 ? numSteps / committedCount : 0.0,
    trueNfePerToken: committedCount > 0 ? (numSteps + 1) / committedCount : 0.0,
    trajectorySource: 'ExactMiniature',
    cleanCommitMode,
    layerNLPrunedCleanRows,
    terminalUncondDiscarded: runTerminalUncond,
    finalZT,
    finalEFb,
    terminalGamma: gamma0,
    dmdInitNoiseScale: null,
    dmdSelfCondFlag: null,
  };
}

// ============================================================================
// 5E. MODE A' — PHASED DMD (`U3`, PAPER ALG. 3 `M` VS. HF `generate()` `M + 1`)
// ============================================================================

/**
 * Runs a full Mode A' Phased DMD (`U3`) window (`Audit §4.5`, `S10`, `S26`), cleanly supporting:
 *   - `paper_alg3_M`: initializes `z = sigma(gamma_1) * eps`, runs exact `M` passes halting at `bar_gamma_{M-1}`,
 *   - `hf_generate_M_plus_1`: initializes unit-variance `randn`, runs `M + 1` passes to `gamma_0`,
 *   - `dmdSelfCondFlag in {0, 1}` (`1` for multi-step `distill-*-nfe{2,4,8,16}`, `0` for `distill-spec-*`).
 */
export function runModeAPrimeWindow(opts: SigmaModeAPrimeWindowOptions): SigmaModeATraceResult {
  return stagedWindow(opts, computeModeAPrimeWindow);
}

function computeModeAPrimeWindow(
  opts: SigmaModeAPrimeWindowOptions,
): SigmaModeATraceResult {
  const { weights, kvCache } = opts;
  validateKvCacheCompat(kvCache, weights);

  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const nL = cfg.numHiddenLayers;

  const policy = opts.policy ?? SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
  const dmdVariant: SigmaDmdVariant = opts.dmdVariant ?? policy.dmdVariant;
  const sampling = resolveSigmaDmdSampling(weights.scale, policy, weights.gammaBounds, opts.numPhases, opts.gammaBounds);
  const numPhases = assertPositiveInt(sampling.phases, 'numPhases');
  const dmdSelfCondFlag: 0 | 1 = opts.dmdSelfCondFlag ?? policy.dmdSelfCondFlag;
  const useSelfCond = dmdSelfCondFlag === 1;
  const gammaBounds = sampling.bounds;
  const lPrime = assertPositiveInt(opts.blockSize ?? cfg.blockSize, 'blockSize');
  const commitStride = assertPositiveInt(opts.commitStride ?? lPrime, 'commitStride');
  if (commitStride > lPrime) {
    throw new RangeError(`commitStride (${commitStride}) cannot exceed blockSize (${lPrime}).`);
  }
  const remainingTokens = assertNonNegativeInt(
    opts.remainingTokens ?? commitStride,
    'remainingTokens',
  );
  const guidanceScale = opts.guidanceScale ?? 1.0;
  const scoreTemp = opts.scoreTemp ?? 1.0;
  if (!Number.isFinite(guidanceScale)) {
    throw new RangeError(`Invalid guidanceScale ${String(guidanceScale)}: expected finite number.`);
  }
  if (!Number.isFinite(scoreTemp) || scoreTemp <= 0.0) {
    throw new RangeError(`Invalid scoreTemp ${String(scoreTemp)}: expected finite > 0.`);
  }

  const windowIndex = assertNonNegativeInt(opts.windowIndex ?? 0, 'windowIndex');
  const uncondPosOffset = assertNonNegativeInt(opts.uncondPositionOffset ??
    (!policy.usePackedM3 ? kvCache.materializedLen + (opts.pendingCleanTokenIds?.length ?? 0) : 0), 'uncondPositionOffset');
  const topKCount = assertPositiveInt(opts.topK ?? 8, 'topK');

  const prng: SigmaPrng =
    opts.prng ??
    createSigmaPrng(
      opts.seed ?? deriveSigmaSeed(weights.seed, 'modeAPrime', dmdVariant, numPhases, windowIndex),
    );

  const dmdGrid = buildPhasedDmdGrid(numPhases, gammaBounds, dmdVariant);
  const numPasses = dmdGrid.numPasses; // M for paper_alg3_M, M+1 for hf_generate_M_plus_1
  const numTransitions = numPasses - 1;

  // Initialize FP64 noisy state: `sigma(gamma_1) * eps` (Paper Alg. 3) vs. `1.0 * eps` (`randn`, HF).
  const totalLatent = lPrime * dE;
  let zT: Float64Array = new Float64Array(totalLatent);
  if (opts.initialZ !== undefined) {
    if (opts.initialZ.length !== totalLatent) {
      throw new RangeError(
        `initialZ length (${opts.initialZ.length}) must equal blockSize * latentDim (${totalLatent}).`,
      );
    }
    for (let i = 0; i < totalLatent; i++) {
      zT[i] = opts.initialZ[i];
    }
  } else {
    prng.fillGaussianF64(zT, dmdGrid.initNoiseScale);
  }
  let eFb: Float32Array = new Float32Array(totalLatent);

  const useCfg = guidanceScale !== 1.0;
  let totalForwardPasses = 0;
  let cleanCommitMode: 'none' | 'fused_M4' | 'separate_M1' = 'none';
  let layerNLPrunedCleanRows = 0;

  const pendingClean =
    opts.pendingCleanTokenIds !== undefined && opts.pendingCleanTokenIds.length > 0
      ? opts.pendingCleanTokenIds
      : null;

  if (pendingClean !== null && !policy.useFusedM4) {
    const cleanRes = encodeCleanTokensToKvCache(pendingClean, kvCache, weights, {
      pruneLayerNL: policy.pruneLayerNL,
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      requestGenId: opts.requestGenId,
    });
    totalForwardPasses += 1;
    cleanCommitMode = 'separate_M1';
    layerNLPrunedCleanRows += cleanRes.prunedRowCount;
  }

  const steps: SigmaModeAStepSnapshotEx[] = new Array<SigmaModeAStepSnapshotEx>(numTransitions);

  for (let j = 0; j < numTransitions; j++) {
    const gammaT = dmdGrid.passGammas[j];
    const gammaS = dmdGrid.reNoiseTargets[j];
    const tVal = 1.0 - j / numPhases;
    const sVal = 1.0 - (j + 1) / numPhases;
    const alphaT = alphaFromGammaFp64(gammaT);
    const sigmaT = sigmaFromGammaFp64(gammaT);

    const zTIn = Float64Array.from(zT);
    const eFbIn = Float32Array.from(eFb);

    const stepPendingClean = j === 0 && pendingClean !== null && policy.useFusedM4
      ? pendingClean
      : null;

    const pass = executeContinuousBlockPass({
      zT,
      eFb,
      gamma: gammaT,
      useSelfCond,
      useCfg,
      weights,
      kvCache,
      policy,
      blockSize: lPrime,
      pendingCleanTokenIds: stepPendingClean,
      uncondPositionOffset: uncondPosOffset,
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      requestGenId: opts.requestGenId,
    });

    totalForwardPasses += pass.forwardPasses;
    if (stepPendingClean !== null) {
      cleanCommitMode = 'fused_M4';
      layerNLPrunedCleanRows += pass.prunedCleanRows;
    }

    const readoutC = denseReadoutFp64Acc({
      hidden: pass.finalHiddenC,
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT,
      sigmaT,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: policy.disableOutputPrior,
      terminalMapBypass: false,
    });

    const readoutU =
      pass.finalHiddenU !== null
        ? denseReadoutFp64Acc({
            hidden: pass.finalHiddenU,
            diffusionHead: weights.diffusionHead,
            eTilde: weights.eTilde,
            zT,
            alphaT,
            sigmaT,
            seqLen: lPrime,
            hiddenSize: d,
            vocabSize: V,
            latentDim: dE,
            disableOutputPrior: policy.disableOutputPrior,
            terminalMapBypass: false,
          })
        : null;

    // Carry unsteered `e_fb <- e_c` strictly iff `dmdSelfCondFlag === 1`.
    if (useSelfCond) {
      eFb = Float32Array.from(readoutC.expectedEmbed);
    }

    const eCond = Float32Array.from(readoutC.expectedEmbed);
    const eUncond = readoutU !== null ? Float32Array.from(readoutU.expectedEmbed) : null;
    const eHat =
      useCfg || scoreTemp !== 1.0
        ? steerBlockFp64(eCond, eUncond, zT, alphaT, guidanceScale, scoreTemp, lPrime, dE)
        : Float64Array.from(eCond);

    // `U3` stochastic re-noising: `z_s = alpha(gamma_s) * e_hat + sigma(gamma_s) * eps`.
    const stepRes = stepU3PhasedDmdFp64(eHat, gammaT, gammaS, {
      tau: scoreTemp,
      latentDim: dE,
      noise: opts.stepNoises?.[j],
      prng,
    });

    const coord = createExecutionCoord({
      modelScale: weights.scale,
      weightHash: weights.weightHash,
      mode: 'A_prime',
      windowIndex,
      stepIndex: j,
      gamma: gammaT,
      streamBranch: 'C',
      committedLen: kvCache.committedLen,
      kvMaterializedLen: kvCache.materializedLen,
      layerIndex: nL,
      slotIndex: 0,
      branchId: kvCache.branchId,
      trajectorySource: 'ExactMiniature',
    });

    steps[j] = {
      stepIndex: j,
      t: tVal,
      s: sVal,
      gammaT,
      gammaS,
      gamma: gammaT,
      alpha: alphaT,
      sigma: sigmaT,
      coord,
      zT: zTIn,
      eFbIn,
      eCond,
      eC: eCond,
      eUncond,
      eU: eUncond,
      eHat,
      zNext: stepRes.zNext,
      probs: readoutC.probs,
      argmaxTokenIds: readoutC.argmaxTokenIds,
      maxProbs: readoutC.maxProbs,
      expectedEmbedNorms: readoutC.expectedEmbedNorms,
      signFlip: stepRes.signFlip,
      maskKind: pass.maskKind,
      allowedPairs: pass.allowedPairs,
      contractionRows: useCfg ? 2 * lPrime : lPrime,
      topK: extractTopKPerSlot(readoutC.probs, lPrime, V, topKCount),
      headLogits: readoutC.headLogits,
      layer0WeirDelta: pass.layer0WeirDelta,
    };

    zT = stepRes.zNext;
  }

  // Final pass at `dmdGrid.haltsAtGamma` (`bar_gamma_{M-1}` for Paper Alg. 3; `gamma_0` for HF).
  const gammaFinal = dmdGrid.haltsAtGamma;
  const alphaFinal = alphaFromGammaFp64(gammaFinal);
  const sigmaFinal = sigmaFromGammaFp64(gammaFinal);
  const finalZT = Float64Array.from(zT);
  const finalEFb = Float32Array.from(eFb);

  const terminalPendingClean =
    numTransitions === 0 && pendingClean !== null && policy.useFusedM4 ? pendingClean : null;
  const runTerminalUncond = !policy.terminalMapBypass && useCfg;

  const termPass = executeContinuousBlockPass({
    zT,
    eFb,
    gamma: gammaFinal,
    useSelfCond,
    useCfg: runTerminalUncond,
    weights,
    kvCache,
    policy,
    blockSize: lPrime,
    pendingCleanTokenIds: terminalPendingClean,
    uncondPositionOffset: uncondPosOffset,
    ropeTables: opts.ropeTables,
    chunkSize: opts.chunkSize,
    requestGenId: opts.requestGenId,
  });
  totalForwardPasses += termPass.forwardPasses;
  if (terminalPendingClean !== null) {
    cleanCommitMode = 'fused_M4';
    layerNLPrunedCleanRows += termPass.prunedCleanRows;
  }

  const terminalReadout = denseReadoutFp64Acc({
    hidden: termPass.finalHiddenC,
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alphaFinal,
    sigmaT: sigmaFinal,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: policy.disableOutputPrior,
    terminalMapBypass: policy.terminalMapBypass,
  });

  if (runTerminalUncond && termPass.finalHiddenU !== null) {
    denseReadoutFp64Acc({
      hidden: termPass.finalHiddenU,
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT: alphaFinal,
      sigmaT: sigmaFinal,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: policy.disableOutputPrior,
      terminalMapBypass: false,
    });
  }

  const committedCount = Math.min(commitStride, remainingTokens, lPrime);
  const committedTokenIds = terminalReadout.argmaxTokenIds.slice(0, committedCount);
  const discardedLookaheadTokenIds = terminalReadout.argmaxTokenIds.slice(committedCount, lPrime);

  if (opts.commitAfterWindow === true && committedCount > 0) {
    const cleanAfter = encodeCleanTokensToKvCache(committedTokenIds, kvCache, weights, {
      pruneLayerNL: policy.pruneLayerNL,
      ropeTables: opts.ropeTables,
      chunkSize: opts.chunkSize,
      requestGenId: opts.requestGenId,
    });
    totalForwardPasses += 1;
    if (cleanCommitMode === 'none') {
      cleanCommitMode = 'separate_M1';
    }
    layerNLPrunedCleanRows += cleanAfter.prunedRowCount;
  }

  const allStepProbs: Float32Array[] = new Array<Float32Array>(numTransitions + 1);
  for (let i = 0; i < numTransitions; i++) {
    allStepProbs[i] = steps[i].probs;
  }
  allStepProbs[numTransitions] = terminalReadout.terminalMapBypassed
    ? computeSoftmaxProbsFromLogitsFp32(terminalReadout.posteriorLogits, lPrime, V)
    : terminalReadout.probs;
  const stabilization = computePostHocStabilization(allStepProbs, terminalReadout.argmaxTokenIds);

  return {
    mode: 'A_prime',
    scale: weights.scale,
    weightHash: weights.weightHash,
    windowIndex,
    sampler: 'U3_phased_dmd',
    timeGrid: 'G2_uniform_gamma',
    dmdVariant,
    blockSize: lPrime,
    commitStride,
    committedCount,
    guidanceScale,
    scoreTemp,
    numSteps: numTransitions,
    policy,
    steps: Object.freeze(steps),
    terminalReadout,
    committedTokenIds,
    discardedLookaheadTokenIds,
    stabilization,
    totalForwardPasses,
    nominalNfePerToken: committedCount > 0 ? numPhases / committedCount : 0.0,
    trueNfePerToken: committedCount > 0 ? numPasses / committedCount : 0.0,
    trajectorySource: 'ExactMiniature',
    cleanCommitMode,
    layerNLPrunedCleanRows,
    terminalUncondDiscarded: runTerminalUncond,
    finalZT,
    finalEFb,
    terminalGamma: gammaFinal,
    dmdInitNoiseScale: dmdGrid.initNoiseScale,
    dmdSelfCondFlag,
  };
}

// ============================================================================
// 5F. COOPERATIVE `4L`-CHUNK MODE A / A' WINDOW RUNNERS (`<= 8 ms`/SLICE)
// ============================================================================

export interface SigmaModeACooperativeProgress {
  readonly mode: 'A' | 'A_prime';
  readonly completedSteps: number;
  readonly totalSteps: number;
  readonly completedChunks: number;
  readonly totalChunks: number;
  readonly fraction: number;
  readonly requestGenId: number;
  readonly maxSliceMs: number;
}

export interface SigmaModeACooperativeOptions extends SigmaModeAWindowOptions {
  /** Maximum synchronous wall-clock budget per slice before yielding (default `8` ms). */
  readonly sliceBudgetMs?: number;
  readonly cancellation?: SigmaCancellationToken;
  readonly yieldTurn?: () => Promise<void>;
  readonly onProgress?: (progress: SigmaModeACooperativeProgress) => void;
}

export interface SigmaModeAPrimeCooperativeOptions extends SigmaModeAPrimeWindowOptions {
  /** Maximum synchronous wall-clock budget per slice before yielding (default `8` ms). */
  readonly sliceBudgetMs?: number;
  readonly cancellation?: SigmaCancellationToken;
  readonly yieldTurn?: () => Promise<void>;
  readonly onProgress?: (progress: SigmaModeACooperativeProgress) => void;
}

export interface SigmaModeACooperativeOutcome {
  readonly cancelled: boolean;
  readonly trace: SigmaModeATraceResult | null;
  readonly maxSliceMs: number;
  readonly yieldCount: number;
  readonly requestGenId: number;
}

interface ModeACoopContext {
  readonly mode: 'A' | 'A_prime';
  readonly sliceBudgetMs: number;
  readonly cancellation?: SigmaCancellationToken;
  readonly yieldTurn: () => Promise<void>;
  readonly onProgress?: (progress: SigmaModeACooperativeProgress) => void;
  readonly requestGenId: number;
  readonly totalSteps: number;
  readonly totalChunks: number;
  completedSteps: number;
  completedChunks: number;
  sliceStartMs: number;
  maxSliceMs: number;
  yieldCount: number;
}

function nowCoopMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function defaultCoopYieldTurn(): Promise<void> {
  return new Promise<void>((resolve) => {
    setTimeout(resolve, 0);
  });
}

function isCoopCancelled(ctx: ModeACoopContext): boolean {
  return ctx.cancellation?.isCancelled() === true;
}

function emitCoopProgress(ctx: ModeACoopContext, forceFraction?: number): void {
  if (!ctx.onProgress) return;
  const fraction =
    forceFraction !== undefined
      ? forceFraction
      : ctx.totalChunks > 0
        ? Math.min(0.99, ctx.completedChunks / ctx.totalChunks)
        : 0;
  ctx.onProgress(
    Object.freeze({
      mode: ctx.mode,
      completedSteps: ctx.completedSteps,
      totalSteps: ctx.totalSteps,
      completedChunks: ctx.completedChunks,
      totalChunks: ctx.totalChunks,
      fraction,
      requestGenId: ctx.requestGenId,
      maxSliceMs: ctx.maxSliceMs,
    }),
  );
}

async function maybeYieldCoopSlice(ctx: ModeACoopContext): Promise<boolean> {
  if (isCoopCancelled(ctx)) return true;
  const elapsed = nowCoopMs() - ctx.sliceStartMs;
  if (elapsed > ctx.maxSliceMs) ctx.maxSliceMs = elapsed;
  if (elapsed >= ctx.sliceBudgetMs) {
    emitCoopProgress(ctx);
    ctx.yieldCount += 1;
    await ctx.yieldTurn();
    ctx.sliceStartMs = nowCoopMs();
    if (isCoopCancelled(ctx)) return true;
  }
  return false;
}

async function runBackboneForwardCooperative(
  params: SigmaBackboneForwardParams,
  ctx: ModeACoopContext,
): Promise<SigmaBackboneForwardResult | null> {
  if (isCoopCancelled(ctx)) return null;
  const chunkSize = params.chunkSize ?? params.weights.config.cooperativeChunkLayers;
  let state = initLayerChunkState({
    ...params,
    cancellation: ctx.cancellation ?? params.cancellation,
  });
  while (!state.done) {
    if (isCoopCancelled(ctx)) return null;
    state = stepLayerChunk(state, chunkSize, ctx.cancellation ?? params.cancellation);
    if (state.cancelled) return null;
    ctx.completedChunks += 1;
    if (await maybeYieldCoopSlice(ctx)) return null;
  }
  return finalizeLayerChunkState(state);
}

async function encodeCleanTokensToKvCacheCooperative(
  tokenIds: ArrayLike<number>,
  kvCache: SigmaKvCacheSlab,
  weights: SigmaWeights,
  ctx: ModeACoopContext,
  options?: SigmaCleanEncodeOptions,
): Promise<SigmaCleanEncodeResult | null> {
  validateKvCacheCompat(kvCache, weights);
  const k = tokenIds.length;
  if (k === 0) {
    return { backbone: null, kvCache, numTokens: 0, prunedRowCount: 0, allowedPairs: 0 };
  }
  const T = kvCache.materializedLen;
  if (T + k > kvCache.capacity) {
    throw new RangeError(
      `Clean KV encode exceeds slab capacity: T=${T}, k=${k}, capacity=${kvCache.capacity}.`,
    );
  }
  const inputHidden = embedCleanTokens(tokenIds, weights);
  const mask = buildSigmaAttentionMask({ kind: 'M1', cachedPrefixLen: T, qRows: k });
  const positionIds = new Int32Array(k);
  for (let i = 0; i < k; i++) positionIds[i] = T + i;

  let zeroOutMask: SigmaZeroOutPrunedRowMask | null = options?.zeroOutPrunedRowMask ?? null;
  if (zeroOutMask === null && options?.pruneLayerNL === true) {
    const pruneEnd = options.keepLastRowLive === true ? k - 1 : k;
    if (pruneEnd > 0) {
      const rowIndices: number[] = new Array<number>(pruneEnd);
      for (let i = 0; i < pruneEnd; i++) rowIndices[i] = i;
      zeroOutMask = { layerIndex: weights.config.numHiddenLayers, rowIndices };
    }
  }

  const backbone = await runBackboneForwardCooperative(
    {
      weights,
      inputHidden,
      mask,
      positionIds,
      kvCache,
      useDrafterLora: false,
      zeroOutPrunedRowMask: zeroOutMask,
      ropeTables: options?.ropeTables,
      chunkSize: options?.chunkSize,
      captureHeadIndex: options?.captureHeadIndex,
      captureLayerIndex: options?.captureLayerIndex,
      requestGenId: options?.requestGenId,
    },
    ctx,
  );
  if (backbone === null) return null;

  appendKvCacheSlab(kvCache, backbone.keys, backbone.values, k, { tokenIds, positionIds });
  return {
    backbone,
    kvCache,
    numTokens: k,
    prunedRowCount: zeroOutMask ? zeroOutMask.rowIndices.length : 0,
    allowedPairs: mask.allowedPairs,
  };
}

async function executeContinuousBlockPassCooperative(
  params: {
    readonly zT: Float64Array;
    readonly eFb: Float32Array;
    readonly gamma: number;
    readonly useSelfCond: boolean;
    readonly useCfg: boolean;
    readonly weights: SigmaWeights;
    readonly kvCache: SigmaKvCacheSlab;
    readonly policy: SigmaExecutionPolicy;
    readonly blockSize: number;
    readonly pendingCleanTokenIds: ArrayLike<number> | null;
    readonly uncondPositionOffset: number;
    readonly ropeTables?: SigmaRopeTables;
    readonly chunkSize?: number;
    readonly requestGenId?: number;
  },
  ctx: ModeACoopContext,
): Promise<ContinuousBlockPassOutcome | null> {
  const {
    zT,
    eFb,
    gamma,
    useSelfCond,
    useCfg,
    weights,
    kvCache,
    policy,
    blockSize: lPrime,
    pendingCleanTokenIds,
    uncondPositionOffset,
    ropeTables,
    chunkSize,
    requestGenId,
  } = params;

  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const nL = cfg.numHiddenLayers;

  const l0 = assembleLayer0Continuous(zT, eFb, gamma, useSelfCond, weights, { seqLen: lPrime });
  const kClean = pendingCleanTokenIds !== null ? pendingCleanTokenIds.length : 0;

  if (kClean > 0 && policy.useFusedM4) {
    const tPrev = kvCache.materializedLen;
    if (tPrev + kClean > kvCache.capacity) {
      throw new RangeError(
        `Fused M4 clean append exceeds KV capacity: T_prev=${tPrev}, k=${kClean}, capacity=${kvCache.capacity}.`,
      );
    }
    const includeUncond = useCfg && policy.usePackedM3;
    const mask = buildSigmaAttentionMask({
      kind: 'M4',
      cachedPrefixLen: tPrev,
      cleanRows: kClean,
      blockSize: lPrime,
      includeUncond,
    });
    const cleanHidden = embedCleanTokens(pendingCleanTokenIds as ArrayLike<number>, weights);
    const totalRows = kClean + lPrime + (includeUncond ? lPrime : 0);
    const packedHidden = new Float32Array(totalRows * d);
    packedHidden.set(cleanHidden, 0);
    packedHidden.set(l0.hCond, kClean * d);
    if (includeUncond) packedHidden.set(l0.hUncond, (kClean + lPrime) * d);

    const posIds = new Int32Array(totalRows);
    for (let i = 0; i < kClean; i++) posIds[i] = tPrev + i;
    for (let i = 0; i < lPrime; i++) posIds[kClean + i] = tPrev + kClean + i;
    if (includeUncond) {
      for (let i = 0; i < lPrime; i++) posIds[kClean + lPrime + i] = uncondPositionOffset + i;
    }

    let zeroOutMask: SigmaZeroOutPrunedRowMask | null = null;
    if (policy.pruneLayerNL) {
      const rowIndices: number[] = new Array<number>(kClean);
      for (let i = 0; i < kClean; i++) rowIndices[i] = i;
      zeroOutMask = { layerIndex: nL, rowIndices };
    }

    const bb = await runBackboneForwardCooperative(
      {
        weights,
        inputHidden: packedHidden,
        mask,
        positionIds: posIds,
        kvCache,
        useDrafterLora: false,
        zeroOutPrunedRowMask: zeroOutMask,
        ropeTables,
        chunkSize,
        requestGenId,
      },
      ctx,
    );
    if (bb === null) return null;

    appendKvCacheSlab(kvCache, bb.keys, bb.values, kClean, {
      rowOffset: 0,
      tokenIds: pendingCleanTokenIds as ArrayLike<number>,
      positionIds: posIds.subarray(0, kClean),
    });

    const finalHiddenC = bb.finalHidden.subarray(kClean * d, (kClean + lPrime) * d);
    let finalHiddenU: Float32Array | null = includeUncond
      ? bb.finalHidden.subarray((kClean + lPrime) * d, (kClean + 2 * lPrime) * d)
      : null;
    let forwardPasses = 1;
    let allowedPairs = mask.allowedPairs;

    if (useCfg && !includeUncond) {
      const maskU = buildSigmaAttentionMask({ kind: 'M2', cachedPrefixLen: 0, blockSize: lPrime });
      const posU = new Int32Array(lPrime);
      for (let i = 0; i < lPrime; i++) posU[i] = uncondPositionOffset + i;
      const bbU = await runBackboneForwardCooperative(
        {
          weights,
          inputHidden: l0.hUncond,
          mask: maskU,
          positionIds: posU,
          kvCache: null,
          useDrafterLora: false,
          ropeTables,
          chunkSize,
          requestGenId,
        },
        ctx,
      );
      if (bbU === null) return null;
      finalHiddenU = bbU.finalHidden;
      forwardPasses += 1;
      allowedPairs += maskU.allowedPairs;
    }

    return {
      finalHiddenC,
      finalHiddenU,
      maskKind: 'M4',
      allowedPairs,
      forwardPasses,
      prunedCleanRows: zeroOutMask ? kClean : 0,
      layer0WeirDelta: l0.maxAbsWeirDelta,
    };
  }

  const T = kvCache.materializedLen;
  if (useCfg && policy.usePackedM3) {
    const mask = buildSigmaAttentionMask({ kind: 'M3', cachedPrefixLen: T, blockSize: lPrime });
    const packedHidden = new Float32Array(2 * lPrime * d);
    packedHidden.set(l0.hCond, 0);
    packedHidden.set(l0.hUncond, lPrime * d);

    const posIds = new Int32Array(2 * lPrime);
    for (let i = 0; i < lPrime; i++) {
      posIds[i] = T + i;
      posIds[lPrime + i] = uncondPositionOffset + i;
    }

    const bb = await runBackboneForwardCooperative(
      {
        weights,
        inputHidden: packedHidden,
        mask,
        positionIds: posIds,
        kvCache,
        useDrafterLora: false,
        ropeTables,
        chunkSize,
        requestGenId,
      },
      ctx,
    );
    if (bb === null) return null;

    return {
      finalHiddenC: bb.finalHidden.subarray(0, lPrime * d),
      finalHiddenU: bb.finalHidden.subarray(lPrime * d, 2 * lPrime * d),
      maskKind: 'M3',
      allowedPairs: mask.allowedPairs,
      forwardPasses: 1,
      prunedCleanRows: 0,
      layer0WeirDelta: l0.maxAbsWeirDelta,
    };
  }

  const maskC = buildSigmaAttentionMask({ kind: 'M2', cachedPrefixLen: T, blockSize: lPrime });
  const posC = new Int32Array(lPrime);
  for (let i = 0; i < lPrime; i++) posC[i] = T + i;

  const bbC = await runBackboneForwardCooperative(
    {
      weights,
      inputHidden: l0.hCond,
      mask: maskC,
      positionIds: posC,
      kvCache,
      useDrafterLora: false,
      ropeTables,
      chunkSize,
      requestGenId,
    },
    ctx,
  );
  if (bbC === null) return null;

  if (!useCfg) {
    return {
      finalHiddenC: bbC.finalHidden,
      finalHiddenU: null,
      maskKind: 'M2',
      allowedPairs: maskC.allowedPairs,
      forwardPasses: 1,
      prunedCleanRows: 0,
      layer0WeirDelta: l0.maxAbsWeirDelta,
    };
  }

  const maskU = buildSigmaAttentionMask({ kind: 'M2', cachedPrefixLen: 0, blockSize: lPrime });
  const posU = new Int32Array(lPrime);
  for (let i = 0; i < lPrime; i++) posU[i] = uncondPositionOffset + i;

  const bbU = await runBackboneForwardCooperative(
    {
      weights,
      inputHidden: l0.hUncond,
      mask: maskU,
      positionIds: posU,
      kvCache: null,
      useDrafterLora: false,
      ropeTables,
      chunkSize,
      requestGenId,
    },
    ctx,
  );
  if (bbU === null) return null;

  return {
    finalHiddenC: bbC.finalHidden,
    finalHiddenU: bbU.finalHidden,
    maskKind: 'M2',
    allowedPairs: maskC.allowedPairs + maskU.allowedPairs,
    forwardPasses: 2,
    prunedCleanRows: 0,
    layer0WeirDelta: l0.maxAbsWeirDelta,
  };
}

/**
 * Cooperative `4L`-chunk Mode A window runner (`<= 8 ms`/slice) producing **bit-for-bit identical**
 * output to synchronous `runModeAWindow` while never freezing the main thread even on 8B `N = 40`.
 * Stages KV updates on a cloned slab so cancellation leaves the caller's `kvCache` 100% untouched.
 */
export async function runModeAWindowCooperative(
  opts: SigmaModeACooperativeOptions,
): Promise<SigmaModeACooperativeOutcome> {
  const { weights } = opts;
  validateKvCacheCompat(opts.kvCache, weights);

  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const nL = cfg.numHiddenLayers;
  const chunkSize = opts.chunkSize ?? cfg.cooperativeChunkLayers;
  const sliceBudgetMs =
    opts.sliceBudgetMs !== undefined && Number.isFinite(opts.sliceBudgetMs) && opts.sliceBudgetMs > 0
      ? opts.sliceBudgetMs
      : cfg.cooperativeSliceBudgetMs;

  const policy = opts.policy ?? SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
  const sampler: 'U1_ddpm' | 'U2_ddim' = opts.sampler ?? (policy.hfRevision === 'december' ? 'U1_ddpm' : 'U2_ddim');
  const timeGridKind: SigmaTimeGridKind =
    opts.timeGrid ?? (sampler === 'U1_ddpm' && policy.hfRevision !== 'december' ? 'G3_edm_sigma' : 'G2_uniform_gamma');
  const edmRho = opts.edmRho ?? SIGMA_DEFAULT_EDM_RHO;
  const gammaBounds = opts.gammaBounds ?? weights.gammaBounds;
  const numSteps = assertPositiveInt(opts.numSteps, 'numSteps');
  const lPrime = assertPositiveInt(opts.blockSize ?? cfg.blockSize, 'blockSize');
  const commitStride = assertPositiveInt(opts.commitStride ?? lPrime, 'commitStride');
  if (commitStride > lPrime) {
    throw new RangeError(`commitStride (${commitStride}) cannot exceed blockSize (${lPrime}).`);
  }
  const remainingTokens = assertNonNegativeInt(opts.remainingTokens ?? commitStride, 'remainingTokens');
  const guidanceScale = opts.guidanceScale ?? 1.0;
  const scoreTemp = opts.scoreTemp ?? (policy.hfRevision === 'december' ? 0.75 : 1.0);
  if (!Number.isFinite(guidanceScale)) {
    throw new RangeError(`Invalid guidanceScale ${String(guidanceScale)}: expected finite number.`);
  }
  if (!Number.isFinite(scoreTemp) || scoreTemp <= 0.0) {
    throw new RangeError(`Invalid scoreTemp ${String(scoreTemp)}: expected finite > 0.`);
  }

  const useSelfCond = opts.useSelfCond ?? true;
  const windowIndex = assertNonNegativeInt(opts.windowIndex ?? 0, 'windowIndex');
  const uncondPosOffset = assertNonNegativeInt(
    opts.uncondPositionOffset ??
      (!policy.usePackedM3 ? opts.kvCache.materializedLen + (opts.pendingCleanTokenIds?.length ?? 0) : 0),
    'uncondPositionOffset',
  );
  const topKCount = assertPositiveInt(opts.topK ?? 8, 'topK');
  const useCfg = guidanceScale !== 1.0;

  const chunksPerPass = Math.max(1, Math.ceil(nL / Math.max(1, chunkSize)));
  const passesPerStep = useCfg && !policy.usePackedM3 ? 2 : 1;
  const runTerminalUncond = !policy.terminalMapBypass && useCfg;
  const termPasses = runTerminalUncond && !policy.usePackedM3 ? 2 : 1;
  const pendingClean =
    opts.pendingCleanTokenIds !== undefined && opts.pendingCleanTokenIds.length > 0
      ? opts.pendingCleanTokenIds
      : null;
  const extraCleanPasses =
    (pendingClean !== null && !policy.useFusedM4 ? 1 : 0) +
    (opts.commitAfterWindow === true && Math.min(commitStride, remainingTokens, lPrime) > 0 ? 1 : 0);
  const totalChunks = (numSteps * passesPerStep + termPasses + extraCleanPasses) * chunksPerPass;
  const requestGenId = opts.cancellation?.requestGenId ?? opts.requestGenId ?? 0;

  const ctx: ModeACoopContext = {
    mode: 'A',
    sliceBudgetMs,
    cancellation: opts.cancellation,
    yieldTurn: opts.yieldTurn ?? defaultCoopYieldTurn,
    onProgress: opts.onProgress,
    requestGenId,
    totalSteps: numSteps,
    totalChunks,
    completedSteps: 0,
    completedChunks: 0,
    sliceStartMs: nowCoopMs(),
    maxSliceMs: 0,
    yieldCount: 0,
  };

  const cancelledOutcome = (): SigmaModeACooperativeOutcome =>
    Object.freeze({
      cancelled: true,
      trace: null,
      maxSliceMs: ctx.maxSliceMs,
      yieldCount: ctx.yieldCount,
      requestGenId: ctx.requestGenId,
    });

  if (isCoopCancelled(ctx)) return cancelledOutcome();

  const kvCache = cloneKvCacheSlab(opts.kvCache);
  const prng: SigmaPrng =
    opts.prng ??
    createSigmaPrng(opts.seed ?? deriveSigmaSeed(weights.seed, 'modeA', sampler, windowIndex));
  const grid = buildTimeGrid(timeGridKind, numSteps, weights.bernsteinIncrements, gammaBounds, edmRho);

  const totalLatent = lPrime * dE;
  let zT: Float64Array = new Float64Array(totalLatent);
  if (opts.initialZ !== undefined) {
    if (opts.initialZ.length !== totalLatent) {
      throw new RangeError(
        `initialZ length (${opts.initialZ.length}) must equal blockSize * latentDim (${totalLatent}).`,
      );
    }
    for (let i = 0; i < totalLatent; i++) zT[i] = opts.initialZ[i];
  } else {
    prng.fillGaussianF64(zT, 1.0);
  }
  let eFb: Float32Array = new Float32Array(totalLatent);

  let totalForwardPasses = 0;
  let cleanCommitMode: 'none' | 'fused_M4' | 'separate_M1' = 'none';
  let layerNLPrunedCleanRows = 0;

  if (pendingClean !== null && !policy.useFusedM4) {
    const cleanRes = await encodeCleanTokensToKvCacheCooperative(pendingClean, kvCache, weights, ctx, {
      pruneLayerNL: policy.pruneLayerNL,
      ropeTables: opts.ropeTables,
      chunkSize,
      requestGenId,
    });
    if (cleanRes === null) return cancelledOutcome();
    totalForwardPasses += 1;
    cleanCommitMode = 'separate_M1';
    layerNLPrunedCleanRows += cleanRes.prunedRowCount;
  }

  const steps: SigmaModeAStepSnapshotEx[] = new Array<SigmaModeAStepSnapshotEx>(numSteps);
  emitCoopProgress(ctx, 0);

  for (let stepIndex = 0; stepIndex < numSteps; stepIndex++) {
    if (isCoopCancelled(ctx)) return cancelledOutcome();
    const gammaT = grid.gammas[stepIndex];
    const gammaS = grid.gammas[stepIndex + 1];
    const tVal = grid.times[stepIndex];
    const sVal = grid.times[stepIndex + 1];
    const alphaT = alphaFromGammaFp64(gammaT);
    const sigmaT = sigmaFromGammaFp64(gammaT);

    const zTIn = Float64Array.from(zT);
    const eFbIn = Float32Array.from(eFb);
    const stepPendingClean = stepIndex === 0 && pendingClean !== null && policy.useFusedM4 ? pendingClean : null;

    const pass = await executeContinuousBlockPassCooperative(
      {
        zT,
        eFb,
        gamma: gammaT,
        useSelfCond,
        useCfg,
        weights,
        kvCache,
        policy,
        blockSize: lPrime,
        pendingCleanTokenIds: stepPendingClean,
        uncondPositionOffset: uncondPosOffset,
        ropeTables: opts.ropeTables,
        chunkSize,
        requestGenId,
      },
      ctx,
    );
    if (pass === null) return cancelledOutcome();

    totalForwardPasses += pass.forwardPasses;
    if (stepPendingClean !== null) {
      cleanCommitMode = 'fused_M4';
      layerNLPrunedCleanRows += pass.prunedCleanRows;
    }

    const readoutC = denseReadoutFp64Acc({
      hidden: pass.finalHiddenC,
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT,
      sigmaT,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: policy.disableOutputPrior,
      terminalMapBypass: false,
    });

    const readoutU =
      pass.finalHiddenU !== null
        ? denseReadoutFp64Acc({
            hidden: pass.finalHiddenU,
            diffusionHead: weights.diffusionHead,
            eTilde: weights.eTilde,
            zT,
            alphaT,
            sigmaT,
            seqLen: lPrime,
            hiddenSize: d,
            vocabSize: V,
            latentDim: dE,
            disableOutputPrior: policy.disableOutputPrior,
            terminalMapBypass: false,
          })
        : null;

    eFb = Float32Array.from(readoutC.expectedEmbed);
    const eCond = Float32Array.from(readoutC.expectedEmbed);
    const eUncond = readoutU !== null ? Float32Array.from(readoutU.expectedEmbed) : null;
    const eHat = steerBlockFp64(eCond, eUncond, zT, alphaT, guidanceScale, scoreTemp, lPrime, dE);

    const stepRes = stepSamplerFp64(sampler, zT, eHat, gammaT, gammaS, {
      tau: scoreTemp,
      tauAlreadyApplied: true,
      latentDim: dE,
      noise: opts.stepNoises?.[stepIndex],
      prng,
    });

    const coord = createExecutionCoord({
      modelScale: weights.scale,
      weightHash: weights.weightHash,
      mode: 'A',
      windowIndex,
      stepIndex,
      gamma: gammaT,
      streamBranch: 'C',
      committedLen: kvCache.committedLen,
      kvMaterializedLen: kvCache.materializedLen,
      layerIndex: nL,
      slotIndex: 0,
      branchId: kvCache.branchId,
      trajectorySource: 'ExactMiniature',
    });

    steps[stepIndex] = {
      stepIndex,
      t: tVal,
      s: sVal,
      gammaT,
      gammaS,
      gamma: gammaT,
      alpha: alphaT,
      sigma: sigmaT,
      coord,
      zT: zTIn,
      eFbIn,
      eCond,
      eC: eCond,
      eUncond,
      eU: eUncond,
      eHat,
      zNext: stepRes.zNext,
      probs: readoutC.probs,
      argmaxTokenIds: readoutC.argmaxTokenIds,
      maxProbs: readoutC.maxProbs,
      expectedEmbedNorms: readoutC.expectedEmbedNorms,
      signFlip: stepRes.signFlip,
      maskKind: pass.maskKind,
      allowedPairs: pass.allowedPairs,
      contractionRows: useCfg ? 2 * lPrime : lPrime,
      topK: extractTopKPerSlot(readoutC.probs, lPrime, V, topKCount),
      headLogits: readoutC.headLogits,
      layer0WeirDelta: pass.layer0WeirDelta,
    };

    zT = stepRes.zNext;
    ctx.completedSteps = stepIndex + 1;
    if (await maybeYieldCoopSlice(ctx)) return cancelledOutcome();
  }

  const gamma0 = grid.gammas[numSteps];
  const alpha0 = alphaFromGammaFp64(gamma0);
  const sigma0 = sigmaFromGammaFp64(gamma0);
  const finalZT = Float64Array.from(zT);
  const finalEFb = Float32Array.from(eFb);

  const termPass = await executeContinuousBlockPassCooperative(
    {
      zT,
      eFb,
      gamma: gamma0,
      useSelfCond,
      useCfg: runTerminalUncond,
      weights,
      kvCache,
      policy,
      blockSize: lPrime,
      pendingCleanTokenIds: null,
      uncondPositionOffset: uncondPosOffset,
      ropeTables: opts.ropeTables,
      chunkSize,
      requestGenId,
    },
    ctx,
  );
  if (termPass === null) return cancelledOutcome();
  totalForwardPasses += termPass.forwardPasses;

  const terminalReadout = denseReadoutFp64Acc({
    hidden: termPass.finalHiddenC,
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alpha0,
    sigmaT: sigma0,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: policy.disableOutputPrior,
    terminalMapBypass: policy.terminalMapBypass,
  });

  if (runTerminalUncond && termPass.finalHiddenU !== null) {
    denseReadoutFp64Acc({
      hidden: termPass.finalHiddenU,
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT: alpha0,
      sigmaT: sigma0,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: policy.disableOutputPrior,
      terminalMapBypass: false,
    });
  }

  const committedCount = Math.min(commitStride, remainingTokens, lPrime);
  const committedTokenIds = terminalReadout.argmaxTokenIds.slice(0, committedCount);
  const discardedLookaheadTokenIds = terminalReadout.argmaxTokenIds.slice(committedCount, lPrime);

  if (opts.commitAfterWindow === true && committedCount > 0) {
    const cleanAfter = await encodeCleanTokensToKvCacheCooperative(
      committedTokenIds,
      kvCache,
      weights,
      ctx,
      {
        pruneLayerNL: policy.pruneLayerNL,
        ropeTables: opts.ropeTables,
        chunkSize,
        requestGenId,
      },
    );
    if (cleanAfter === null) return cancelledOutcome();
    totalForwardPasses += 1;
    if (cleanCommitMode === 'none') cleanCommitMode = 'separate_M1';
    layerNLPrunedCleanRows += cleanAfter.prunedRowCount;
  }

  if (isCoopCancelled(ctx)) return cancelledOutcome();

  const allStepProbs: Float32Array[] = new Array<Float32Array>(numSteps + 1);
  for (let i = 0; i < numSteps; i++) allStepProbs[i] = steps[i].probs;
  allStepProbs[numSteps] = terminalReadout.terminalMapBypassed
    ? computeSoftmaxProbsFromLogitsFp32(terminalReadout.posteriorLogits, lPrime, V)
    : terminalReadout.probs;
  const stabilization = computePostHocStabilization(allStepProbs, terminalReadout.argmaxTokenIds);

  const trace: SigmaModeATraceResult = {
    mode: 'A',
    scale: weights.scale,
    weightHash: weights.weightHash,
    windowIndex,
    sampler,
    timeGrid: timeGridKind,
    dmdVariant: null,
    blockSize: lPrime,
    commitStride,
    committedCount,
    guidanceScale,
    scoreTemp,
    numSteps,
    policy,
    steps: Object.freeze(steps),
    terminalReadout,
    committedTokenIds,
    discardedLookaheadTokenIds,
    stabilization,
    totalForwardPasses,
    nominalNfePerToken: committedCount > 0 ? numSteps / committedCount : 0.0,
    trueNfePerToken: committedCount > 0 ? (numSteps + 1) / committedCount : 0.0,
    trajectorySource: 'ExactMiniature',
    cleanCommitMode,
    layerNLPrunedCleanRows,
    terminalUncondDiscarded: runTerminalUncond,
    finalZT,
    finalEFb,
    terminalGamma: gamma0,
    dmdInitNoiseScale: null,
    dmdSelfCondFlag: null,
  };

  if (!opts.commitAfterWindow) {
    const start = kvCache.materializedLen;
    const end = start + trace.committedCount;
    if (end > kvCache.capacity) throw new RangeError('Deferred window exceeds logical capacity');
    kvCache.committedLen = end;
    kvCache.tokenIds.set(trace.committedTokenIds, start);
  }
  publishSigmaKv(opts.kvCache, kvCache);

  const finalElapsed = nowCoopMs() - ctx.sliceStartMs;
  if (finalElapsed > ctx.maxSliceMs) ctx.maxSliceMs = finalElapsed;
  emitCoopProgress(ctx, 1);

  return Object.freeze({
    cancelled: false,
    trace,
    maxSliceMs: ctx.maxSliceMs,
    yieldCount: ctx.yieldCount,
    requestGenId: ctx.requestGenId,
  });
}

/**
 * Cooperative `4L`-chunk Mode A' Phased DMD (`U3`) window runner (`<= 8 ms`/slice), bit-for-bit
 * identical to `runModeAPrimeWindow` with staged KV publication and clean cancellation.
 */
export async function runModeAPrimeWindowCooperative(
  opts: SigmaModeAPrimeCooperativeOptions,
): Promise<SigmaModeACooperativeOutcome> {
  const { weights } = opts;
  validateKvCacheCompat(opts.kvCache, weights);

  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const nL = cfg.numHiddenLayers;
  const chunkSize = opts.chunkSize ?? cfg.cooperativeChunkLayers;
  const sliceBudgetMs =
    opts.sliceBudgetMs !== undefined && Number.isFinite(opts.sliceBudgetMs) && opts.sliceBudgetMs > 0
      ? opts.sliceBudgetMs
      : cfg.cooperativeSliceBudgetMs;

  const policy = opts.policy ?? SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
  const dmdVariant: SigmaDmdVariant = opts.dmdVariant ?? policy.dmdVariant;
  const sampling = resolveSigmaDmdSampling(weights.scale, policy, weights.gammaBounds, opts.numPhases, opts.gammaBounds);
  const numPhases = assertPositiveInt(sampling.phases, 'numPhases');
  const dmdSelfCondFlag: 0 | 1 = opts.dmdSelfCondFlag ?? policy.dmdSelfCondFlag;
  const useSelfCond = dmdSelfCondFlag === 1;
  const gammaBounds = sampling.bounds;
  const lPrime = assertPositiveInt(opts.blockSize ?? cfg.blockSize, 'blockSize');
  const commitStride = assertPositiveInt(opts.commitStride ?? lPrime, 'commitStride');
  if (commitStride > lPrime) {
    throw new RangeError(`commitStride (${commitStride}) cannot exceed blockSize (${lPrime}).`);
  }
  const remainingTokens = assertNonNegativeInt(opts.remainingTokens ?? commitStride, 'remainingTokens');
  const guidanceScale = opts.guidanceScale ?? 1.0;
  const scoreTemp = opts.scoreTemp ?? 1.0;
  if (!Number.isFinite(guidanceScale)) {
    throw new RangeError(`Invalid guidanceScale ${String(guidanceScale)}: expected finite number.`);
  }
  if (!Number.isFinite(scoreTemp) || scoreTemp <= 0.0) {
    throw new RangeError(`Invalid scoreTemp ${String(scoreTemp)}: expected finite > 0.`);
  }

  const windowIndex = assertNonNegativeInt(opts.windowIndex ?? 0, 'windowIndex');
  const uncondPosOffset = assertNonNegativeInt(
    opts.uncondPositionOffset ??
      (!policy.usePackedM3 ? opts.kvCache.materializedLen + (opts.pendingCleanTokenIds?.length ?? 0) : 0),
    'uncondPositionOffset',
  );
  const topKCount = assertPositiveInt(opts.topK ?? 8, 'topK');
  const dmdGrid = buildPhasedDmdGrid(numPhases, gammaBounds, dmdVariant);
  const numPasses = dmdGrid.numPasses;
  const numTransitions = numPasses - 1;
  const useCfg = guidanceScale !== 1.0;

  const chunksPerPass = Math.max(1, Math.ceil(nL / Math.max(1, chunkSize)));
  const passesPerStep = useCfg && !policy.usePackedM3 ? 2 : 1;
  const runTerminalUncond = !policy.terminalMapBypass && useCfg;
  const termPasses = runTerminalUncond && !policy.usePackedM3 ? 2 : 1;
  const pendingClean =
    opts.pendingCleanTokenIds !== undefined && opts.pendingCleanTokenIds.length > 0
      ? opts.pendingCleanTokenIds
      : null;
  const extraCleanPasses =
    (pendingClean !== null && !policy.useFusedM4 ? 1 : 0) +
    (opts.commitAfterWindow === true && Math.min(commitStride, remainingTokens, lPrime) > 0 ? 1 : 0);
  const totalChunks = (numTransitions * passesPerStep + termPasses + extraCleanPasses) * chunksPerPass;
  const requestGenId = opts.cancellation?.requestGenId ?? opts.requestGenId ?? 0;

  const ctx: ModeACoopContext = {
    mode: 'A_prime',
    sliceBudgetMs,
    cancellation: opts.cancellation,
    yieldTurn: opts.yieldTurn ?? defaultCoopYieldTurn,
    onProgress: opts.onProgress,
    requestGenId,
    totalSteps: Math.max(1, numTransitions),
    totalChunks,
    completedSteps: 0,
    completedChunks: 0,
    sliceStartMs: nowCoopMs(),
    maxSliceMs: 0,
    yieldCount: 0,
  };

  const cancelledOutcome = (): SigmaModeACooperativeOutcome =>
    Object.freeze({
      cancelled: true,
      trace: null,
      maxSliceMs: ctx.maxSliceMs,
      yieldCount: ctx.yieldCount,
      requestGenId: ctx.requestGenId,
    });

  if (isCoopCancelled(ctx)) return cancelledOutcome();

  const kvCache = cloneKvCacheSlab(opts.kvCache);
  const prng: SigmaPrng =
    opts.prng ??
    createSigmaPrng(opts.seed ?? deriveSigmaSeed(weights.seed, 'modeAPrime', dmdVariant, numPhases, windowIndex));

  const totalLatent = lPrime * dE;
  let zT: Float64Array = new Float64Array(totalLatent);
  if (opts.initialZ !== undefined) {
    if (opts.initialZ.length !== totalLatent) {
      throw new RangeError(
        `initialZ length (${opts.initialZ.length}) must equal blockSize * latentDim (${totalLatent}).`,
      );
    }
    for (let i = 0; i < totalLatent; i++) zT[i] = opts.initialZ[i];
  } else {
    prng.fillGaussianF64(zT, dmdGrid.initNoiseScale);
  }
  let eFb: Float32Array = new Float32Array(totalLatent);

  let totalForwardPasses = 0;
  let cleanCommitMode: 'none' | 'fused_M4' | 'separate_M1' = 'none';
  let layerNLPrunedCleanRows = 0;

  if (pendingClean !== null && !policy.useFusedM4) {
    const cleanRes = await encodeCleanTokensToKvCacheCooperative(pendingClean, kvCache, weights, ctx, {
      pruneLayerNL: policy.pruneLayerNL,
      ropeTables: opts.ropeTables,
      chunkSize,
      requestGenId,
    });
    if (cleanRes === null) return cancelledOutcome();
    totalForwardPasses += 1;
    cleanCommitMode = 'separate_M1';
    layerNLPrunedCleanRows += cleanRes.prunedRowCount;
  }

  const steps: SigmaModeAStepSnapshotEx[] = new Array<SigmaModeAStepSnapshotEx>(numTransitions);
  emitCoopProgress(ctx, 0);

  for (let j = 0; j < numTransitions; j++) {
    if (isCoopCancelled(ctx)) return cancelledOutcome();
    const gammaT = dmdGrid.passGammas[j];
    const gammaS = dmdGrid.reNoiseTargets[j];
    const tVal = 1.0 - j / numPhases;
    const sVal = 1.0 - (j + 1) / numPhases;
    const alphaT = alphaFromGammaFp64(gammaT);
    const sigmaT = sigmaFromGammaFp64(gammaT);

    const zTIn = Float64Array.from(zT);
    const eFbIn = Float32Array.from(eFb);
    const stepPendingClean = j === 0 && pendingClean !== null && policy.useFusedM4 ? pendingClean : null;

    const pass = await executeContinuousBlockPassCooperative(
      {
        zT,
        eFb,
        gamma: gammaT,
        useSelfCond,
        useCfg,
        weights,
        kvCache,
        policy,
        blockSize: lPrime,
        pendingCleanTokenIds: stepPendingClean,
        uncondPositionOffset: uncondPosOffset,
        ropeTables: opts.ropeTables,
        chunkSize,
        requestGenId,
      },
      ctx,
    );
    if (pass === null) return cancelledOutcome();

    totalForwardPasses += pass.forwardPasses;
    if (stepPendingClean !== null) {
      cleanCommitMode = 'fused_M4';
      layerNLPrunedCleanRows += pass.prunedCleanRows;
    }

    const readoutC = denseReadoutFp64Acc({
      hidden: pass.finalHiddenC,
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT,
      sigmaT,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: policy.disableOutputPrior,
      terminalMapBypass: false,
    });

    const readoutU =
      pass.finalHiddenU !== null
        ? denseReadoutFp64Acc({
            hidden: pass.finalHiddenU,
            diffusionHead: weights.diffusionHead,
            eTilde: weights.eTilde,
            zT,
            alphaT,
            sigmaT,
            seqLen: lPrime,
            hiddenSize: d,
            vocabSize: V,
            latentDim: dE,
            disableOutputPrior: policy.disableOutputPrior,
            terminalMapBypass: false,
          })
        : null;

    if (useSelfCond) {
      eFb = Float32Array.from(readoutC.expectedEmbed);
    }
    const eCond = Float32Array.from(readoutC.expectedEmbed);
    const eUncond = readoutU !== null ? Float32Array.from(readoutU.expectedEmbed) : null;
    const eHat =
      useCfg || scoreTemp !== 1.0
        ? steerBlockFp64(eCond, eUncond, zT, alphaT, guidanceScale, scoreTemp, lPrime, dE)
        : Float64Array.from(eCond);

    const stepRes = stepU3PhasedDmdFp64(eHat, gammaT, gammaS, {
      tau: scoreTemp,
      latentDim: dE,
      noise: opts.stepNoises?.[j],
      prng,
    });

    const coord = createExecutionCoord({
      modelScale: weights.scale,
      weightHash: weights.weightHash,
      mode: 'A_prime',
      windowIndex,
      stepIndex: j,
      gamma: gammaT,
      streamBranch: 'C',
      committedLen: kvCache.committedLen,
      kvMaterializedLen: kvCache.materializedLen,
      layerIndex: nL,
      slotIndex: 0,
      branchId: kvCache.branchId,
      trajectorySource: 'ExactMiniature',
    });

    steps[j] = {
      stepIndex: j,
      t: tVal,
      s: sVal,
      gammaT,
      gammaS,
      gamma: gammaT,
      alpha: alphaT,
      sigma: sigmaT,
      coord,
      zT: zTIn,
      eFbIn,
      eCond,
      eC: eCond,
      eUncond,
      eU: eUncond,
      eHat,
      zNext: stepRes.zNext,
      probs: readoutC.probs,
      argmaxTokenIds: readoutC.argmaxTokenIds,
      maxProbs: readoutC.maxProbs,
      expectedEmbedNorms: readoutC.expectedEmbedNorms,
      signFlip: stepRes.signFlip,
      maskKind: pass.maskKind,
      allowedPairs: pass.allowedPairs,
      contractionRows: useCfg ? 2 * lPrime : lPrime,
      topK: extractTopKPerSlot(readoutC.probs, lPrime, V, topKCount),
      headLogits: readoutC.headLogits,
      layer0WeirDelta: pass.layer0WeirDelta,
    };

    zT = stepRes.zNext;
    ctx.completedSteps = j + 1;
    if (await maybeYieldCoopSlice(ctx)) return cancelledOutcome();
  }

  const gammaFinal = dmdGrid.haltsAtGamma;
  const alphaFinal = alphaFromGammaFp64(gammaFinal);
  const sigmaFinal = sigmaFromGammaFp64(gammaFinal);
  const finalZT = Float64Array.from(zT);
  const finalEFb = Float32Array.from(eFb);
  const terminalPendingClean =
    numTransitions === 0 && pendingClean !== null && policy.useFusedM4 ? pendingClean : null;

  const termPass = await executeContinuousBlockPassCooperative(
    {
      zT,
      eFb,
      gamma: gammaFinal,
      useSelfCond,
      useCfg: runTerminalUncond,
      weights,
      kvCache,
      policy,
      blockSize: lPrime,
      pendingCleanTokenIds: terminalPendingClean,
      uncondPositionOffset: uncondPosOffset,
      ropeTables: opts.ropeTables,
      chunkSize,
      requestGenId,
    },
    ctx,
  );
  if (termPass === null) return cancelledOutcome();
  totalForwardPasses += termPass.forwardPasses;
  if (terminalPendingClean !== null) {
    cleanCommitMode = 'fused_M4';
    layerNLPrunedCleanRows += termPass.prunedCleanRows;
  }

  const terminalReadout = denseReadoutFp64Acc({
    hidden: termPass.finalHiddenC,
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT,
    alphaT: alphaFinal,
    sigmaT: sigmaFinal,
    seqLen: lPrime,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior: policy.disableOutputPrior,
    terminalMapBypass: policy.terminalMapBypass,
  });

  if (runTerminalUncond && termPass.finalHiddenU !== null) {
    denseReadoutFp64Acc({
      hidden: termPass.finalHiddenU,
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT: alphaFinal,
      sigmaT: sigmaFinal,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: policy.disableOutputPrior,
      terminalMapBypass: false,
    });
  }

  const committedCount = Math.min(commitStride, remainingTokens, lPrime);
  const committedTokenIds = terminalReadout.argmaxTokenIds.slice(0, committedCount);
  const discardedLookaheadTokenIds = terminalReadout.argmaxTokenIds.slice(committedCount, lPrime);

  if (opts.commitAfterWindow === true && committedCount > 0) {
    const cleanAfter = await encodeCleanTokensToKvCacheCooperative(
      committedTokenIds,
      kvCache,
      weights,
      ctx,
      {
        pruneLayerNL: policy.pruneLayerNL,
        ropeTables: opts.ropeTables,
        chunkSize,
        requestGenId,
      },
    );
    if (cleanAfter === null) return cancelledOutcome();
    totalForwardPasses += 1;
    if (cleanCommitMode === 'none') cleanCommitMode = 'separate_M1';
    layerNLPrunedCleanRows += cleanAfter.prunedRowCount;
  }

  if (isCoopCancelled(ctx)) return cancelledOutcome();

  const allStepProbs: Float32Array[] = new Array<Float32Array>(numTransitions + 1);
  for (let i = 0; i < numTransitions; i++) allStepProbs[i] = steps[i].probs;
  allStepProbs[numTransitions] = terminalReadout.terminalMapBypassed
    ? computeSoftmaxProbsFromLogitsFp32(terminalReadout.posteriorLogits, lPrime, V)
    : terminalReadout.probs;
  const stabilization = computePostHocStabilization(allStepProbs, terminalReadout.argmaxTokenIds);

  const trace: SigmaModeATraceResult = {
    mode: 'A_prime',
    scale: weights.scale,
    weightHash: weights.weightHash,
    windowIndex,
    sampler: 'U3_phased_dmd',
    timeGrid: 'G2_uniform_gamma',
    dmdVariant,
    blockSize: lPrime,
    commitStride,
    committedCount,
    guidanceScale,
    scoreTemp,
    numSteps: numTransitions,
    policy,
    steps: Object.freeze(steps),
    terminalReadout,
    committedTokenIds,
    discardedLookaheadTokenIds,
    stabilization,
    totalForwardPasses,
    nominalNfePerToken: committedCount > 0 ? numPhases / committedCount : 0.0,
    trueNfePerToken: committedCount > 0 ? numPasses / committedCount : 0.0,
    trajectorySource: 'ExactMiniature',
    cleanCommitMode,
    layerNLPrunedCleanRows,
    terminalUncondDiscarded: runTerminalUncond,
    finalZT,
    finalEFb,
    terminalGamma: gammaFinal,
    dmdInitNoiseScale: dmdGrid.initNoiseScale,
    dmdSelfCondFlag,
  };

  if (!opts.commitAfterWindow) {
    const start = kvCache.materializedLen;
    const end = start + trace.committedCount;
    if (end > kvCache.capacity) throw new RangeError('Deferred window exceeds logical capacity');
    kvCache.committedLen = end;
    kvCache.tokenIds.set(trace.committedTokenIds, start);
  }
  publishSigmaKv(opts.kvCache, kvCache);

  const finalElapsed = nowCoopMs() - ctx.sliceStartMs;
  if (finalElapsed > ctx.maxSliceMs) ctx.maxSliceMs = finalElapsed;
  emitCoopProgress(ctx, 1);

  return Object.freeze({
    cancelled: false,
    trace,
    maxSliceMs: ctx.maxSliceMs,
    yieldCount: ctx.yieldCount,
    requestGenId: ctx.requestGenId,
  });
}
