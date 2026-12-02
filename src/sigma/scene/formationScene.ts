/**
 * View 4 (`Formation & Braids`) Headless 3D Spatial Scene Builder for
 * NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/scene/formationScene.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md`
 *   (§5.3, §5.4, §7.2, §10.4, §11.1 View 4, §11.3 Act V, §12, §13.3).
 *
 * True-3D WebGL2 Editorial Drafting-Table Stage (`#F7F8FA`, `128x64` `RG32F` Atlas = `64 KiB`):
 *   1. Orthonormal 3D Spacetime Fabric (`L' <= 12` slots along `X`, denoising steps `0..N` along `Z`,
 *      selected measurement along vertical `Y`), strictly separating all 4 Formation measurements (§5.3):
 *        - `zAxisMode === 'trajectory'`: Strictly linear 1D `FP64` orthonormal projection `q_1^T z_t`
 *          rendered as piecewise-linear segments (`U1`/`U2`) or discrete vertical jump stems (`U3`)
 *          — NEVER cubic splines!
 *        - `zAxisMode === 'stability'`: Performs a TRUE `Y/Z`-data-buffer swap plotting embedding
 *          concentration `||e_c||_2 in [0, 1]` directly in vertex coordinate buffers while keeping
 *          `cameraPreset` 100% identical (NEVER a camera rotation!).
 *        - `A-43` Non-Freezing Posterior Hypothesis Braids: Translucent back-to-front sorted
 *          `FlatFlowRibbonsPass` partitioned alluvial ribbons beneath each slot showing Top-`K`
 *          (`1 <= K <= 4` muted editorial hues) token probabilities + mass-conserving `Other` ribbon
 *          so `sum_{k<=K} p_(k) + p_other === 1.0` at every step (ZERO mid-window hard token freezing!).
 *        - Paper Retrospective `0.9` Stabilization Criterion (`arxiv.tex:3439`, Director Addendum Guard #1):
 *          Computed strictly post-hoc via `computePostHocStabilization(...)` ONLY, surfacing exact
 *          ascending lowest-rank competition ties (`1, 1, 3, ...`) and explicitly marking never-stabilized
 *          slots (`p_final < 0.9`) with the `NEVER >= 0.9` badge (`competitionRank: null`).
 *   2. Commit-Stride Guillotine (`S <= L'`) & `A-45` Doomed Trailing-Slot (`i* >= S`) Lookahead Drag:
 *        - Crisp translucent vertical Guillotine plane cleanly separating committed prefix `0..S-1`
 *          from sacrificial lookahead `S..L'-1`, displaying true NFE/token `(N+1)/S` beside nominal `N/S`.
 *        - When `draggedSlotIndex != null && dragDeltaZ` is active, evaluates real coupled lookahead
 *          perturbation (`ExactMiniature` via `evaluateDualPathDragFull` + `previewDualPathDrag`, or
 *          `AnalyticPosterior` via `perturbA77TrailingSlot`), visualizing cross-slot perturbation deltas
 *          on committed prefix slots `0..S-1` and packing them into the `128x64` `RG32F` atlas.
 *   3. Quarantined `A-77` Analytic Coupled-Factor Posterior (`source: 'ExactMiniature' | 'AnalyticPosterior'`):
 *        - Drives trajectories strictly via `rolloutA77Trajectory` from `fixtures.ts` (ZERO backbone or
 *          `Op-FB` execution), attaches permanent `SIGMA_A77_QUARANTINE_PLAQUE`, and certifies
 *          `zeroScGuaranteed: true` per the Markov-Sufficiency Zero-SC Theorem.
 *   4. Isolated `A-44` 3-Paradigm Comparator (`AR` vs `Discrete Masked` vs `Sigma Continuous`):
 *        - Uses `computeIsolatedMaskedParadigmReference` from `src/sigma/archReadouts.ts` (ZERO
 *          `src/diffusion/` imports!), rendered as a clean low-profile reference rail at the back gallery
 *          edge of the drafting table with live `RG32F` `G in {0.0, 1.0}` `[MASK]` hatching.
 *
 * Locked Engineering & Scientific Guards:
 *   - 100% clean-room pure headless TypeScript: ZERO DOM, WebGL execution, Node built-ins, or `Math.random()`.
 *   - ZERO session or persistent `kvCache` mutation (bit-for-bit read-only scene build).
 *   - Single `128x64` `RG32F` atlas (`65,536 B <= 64 KiB`), `0` collisions, binary `G in {0.0, 1.0}`,
 *     dual-hash `atlasContentKey`, concise non-overlapping landmarks (`<= 7`), and attached
 *     `sortTranslucentForCamera` callback.
 *   - ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` in any landmark, badge, callout, tooltip, or pick string.
 */

import {
  add3,
  normalize3,
  scale3,
  type AABB,
} from '../../render/camera';
import type { PickBox } from '../../render/pick';
import type {
  DimensionCaliper,
  LandmarkAnchor,
  Vec3,
} from '../../render/primitives';
import {
  FRAME_XZ_AXES,
  makeSheetFrame3D,
} from '../../render/sheetFrame';
import type {
  ActiveSheetCellGrid,
  CellPopoverSpec,
} from '../../shared/overlayLayout';
import {
  computeIsolatedMaskedParadigmReference,
  type SigmaIsolatedMaskedParadigmReference,
} from '../archReadouts';
import {
  createA77ChainModel,
  perturbA77TrailingSlot,
  rolloutA77Trajectory,
  type SigmaA77ChainModel,
  type SigmaA77RolloutResult,
  type SigmaA77TrailingPerturbResult,
} from '../fixtures';
import {
  computePostHocStabilization,
  evaluateDualPathDragFull,
  previewDualPathDrag,
  runModeAPrimeWindow,
  runModeAWindow,
  type SigmaModeATraceResult,
} from '../forward';
import { deriveSigmaSeed } from '../prng';
import {
  alphaFromGammaFp64,
  sigmaFromGammaFp64,
} from '../schedule';
import type { SigmaBranchState, SigmaSession } from '../session';
import {
  createExecutionCoord,
  decodeSigmaToken,
  SIGMA_MINI_VOCAB,
} from '../spec';
import {
  computeProjectionBasis3DFp64,
  SIGMA_LATENT_DIM,
} from '../steering';
import type {
  SigmaExecutionPolicy,
  SigmaKvCacheSlab,
  SigmaMode,
  SigmaSamplerKind,
  SigmaStabilizationEntry,
  SigmaTrajectorySource,
  SigmaWeights,
} from '../types';
import {
  buildDefaultSigmaCameraPreset,
  CELL_ACTIVATION_GREEN,
  CELL_EMBED_SLATE,
  CELL_MOE_AMBER,
  CELL_NEUTRAL,
  CELL_SSM_CYAN,
  CELL_WEIGHT_BLUE,
  computeDefaultCameraPosFromPreset,
  encodeSigmaPickMetadata,
  findForbiddenSigmaString,
  formatSigmaFixed,
  formatSigmaSigned,
  LINE_STYLE_ACTIVE,
  LINE_STYLE_BF16_GOLD,
  LINE_STYLE_GUIDE,
  LINE_STYLE_NEUTRAL,
  packSigmaPickBoxFromAabb,
  packSigmaPickBoxFromFrame,
  RIBBON_COLOR_AMBER,
  RIBBON_COLOR_EMERALD,
  RIBBON_KIND_ARROW_NEG_X,
  RIBBON_KIND_ARROW_POS_X,
  SHEET_HL_ACTIVE,
  SHEET_HL_BF16_GOLD,
  SHEET_HL_DIMMED,
  SHEET_HL_NORMAL,
  SHEET_HL_OPERAND_A,
  SHEET_HL_OPERAND_B,
  SHEET_KIND_CAUSAL_SOFTMAX,
  SHEET_KIND_STANDARD,
  SHEET_ROLE_ACTIVATION,
  SHEET_ROLE_NORM,
  SHEET_ROLE_RESIDUAL,
  SHEET_ROLE_SCORES,
  SHEET_ROLE_SOFTMAX,
  SIGMA_A77_QUARANTINE_PLAQUE,
  SIGMA_COLORS,
  SIGMA_PIECEWISE_LINEAR_PLAQUE,
  SIGMA_STABILIZATION_NEVER_BADGE,
  SigmaAtlasPacker,
  SigmaFlatFlowBufferBuilder,
  SigmaLineBufferBuilder,
  SigmaRibbonBufferBuilder,
  SigmaSheetBufferBuilder,
  SigmaSolidBufferBuilder,
  withSigmaAlpha,
} from './provenance';
import {
  DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS,
  type FormationViewTelemetry,
  type SigmaFormationBraidRibbonSummary,
  type SigmaFormationLookaheadDragSummary,
  type SigmaFormationSceneOptions,
  type SigmaFormationZAxisMode,
  type SigmaPickBoxMeta,
  type SigmaPickMetric,
  type SigmaProvenanceBadge,
  type SigmaSpatialScene,
  type SigmaSummaryMetric,
} from './types';

// ============================================================================
// EXPORTED PART IDS, GEOMETRY CONSTANTS & EXTENDED TELEMETRY CONTRACT
// ============================================================================

/** Hard slot display cap for View 4 spacetime clarity (`Audit §11.1 View 4`). */
export const SIGMA_FORMATION_MAX_SLOTS = 12 as const;

/** Hard Top-`K` hypothesis braid cap (`K <= 4` distinct muted editorial hues + `Other`). */
export const SIGMA_FORMATION_MAX_TOP_K = 4 as const;

/** Canonical Part ID prefixes and static IDs for View 4 (`Formation & Braids`) raycast picking. */
export const SIGMA_FORMATION_PART_IDS = Object.freeze({
  floorElevationSheet: 'formation_floor_elevation_sheet',
  guillotine: 'formation_stride_guillotine',
  a45DeltaSheet: 'formation_a45_delta_sheet',
  paradigmRail: 'formation_paradigm_strip',
  paradigmAr: 'formation_paradigm_ar',
  paradigmMasked: 'formation_paradigm_masked',
  paradigmSigma: 'formation_paradigm_sigma',
  slotTrack: (slotIndex: number): string => `formation_track_slot_${slotIndex}`,
  slotBraid: (slotIndex: number): string => `formation_braid_slot_${slotIndex}`,
  slotDragHandle: (slotIndex: number): string => `formation_drag_handle_${slotIndex}`,
  slotStabilization: (slotIndex: number): string => `formation_stab_slot_${slotIndex}`,
} as const);

/**
 * Extended View 4 telemetry contract preserving 100% compatibility with `FormationViewTelemetry`
 * while explicitly certifying the Markov-Sufficiency Zero-SC guarantee when `A-77` is active.
 */
export interface SigmaFormationViewTelemetryEx extends FormationViewTelemetry {
  /**
   * `true` iff `source === 'AnalyticPosterior'` (quarantined `A-77` coupled-factor posterior
   * strictly ignores `Op-FB` self-conditioning and transformer backbone per Markov sufficiency);
   * `false` on `ExactMiniature` (which carries unsteered `Op-FB` self-conditioning).
   */
  readonly zeroScGuaranteed: boolean;
}

/** Crisp muted editorial RGBA hues for Top-4 non-freezing posterior hypothesis braids. */
const BRAID_TOP_K_COLORS = Object.freeze([
  withSigmaAlpha(SIGMA_COLORS.stream1Cobalt, 0.78),
  withSigmaAlpha(SIGMA_COLORS.emeraldSelfCond, 0.72),
  withSigmaAlpha(SIGMA_COLORS.ochreWeir, 0.68),
  withSigmaAlpha(SIGMA_COLORS.violetQuarantine, 0.64),
] as const);

const BRAID_OTHER_COLOR = withSigmaAlpha(SIGMA_COLORS.otherMassSlate, 0.50);

// Drafting-table spatial constants (symmetric, non-overlapping strata, zero z-fighting)
const SLOT_PITCH = 1.25;
const SLOT_LANE_HALF_W = 0.44;
const Z_HALF_SPAN = 3.4;
const Y_FLOOR_SHEET = 0.0;
const Y_BRAID_DECK = 0.14;
const Y_TRACK_FLOOR = 0.68;
const Y_TRACK_CEIL = 3.48;
const Y_TRACK_RANGE = Y_TRACK_CEIL - Y_TRACK_FLOOR;
const Y_TRACK_MID = Y_TRACK_FLOOR + 0.5 * Y_TRACK_RANGE;
const Y_DRAG_HANDLE = Y_TRACK_CEIL + 0.24;
const Z_STAB_APRON = Z_HALF_SPAN + 0.58;
const Z_DELTA_SHEET = Z_HALF_SPAN + 1.38;
const Z_PARADIGM_RAIL = -Z_HALF_SPAN - 1.52;
const ATLAS_MAX_STEPS = 32;

// ============================================================================
// BOUNDED READ-ONLY TRACE & A-77 MODEL CACHES (ZERO SESSION MUTATION)
// ============================================================================

const FALLBACK_TRACE_CACHE_MAX = 8;
const fallbackTraceCache = new Map<string, SigmaModeATraceResult>();

const A77_MODEL_CACHE_MAX = 8;
const a77ModelCache = new Map<string, SigmaA77ChainModel>();

function putBoundedCache<T>(cache: Map<string, T>, key: string, value: T, maxEntries: number): void {
  if (cache.size >= maxEntries && !cache.has(key)) {
    const oldest = cache.keys().next().value;
    if (oldest !== undefined) {
      cache.delete(oldest);
    }
  }
  cache.set(key, value);
}

// ============================================================================
// INTERNAL NUMERIC, SANITIZATION & GEOMETRY HELPERS
// ============================================================================

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clampInt(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  const t = Math.trunc(v);
  return t < lo ? lo : t > hi ? hi : t;
}

function safeTokenLabel(tokenId: number): string {
  const raw =
    Number.isInteger(tokenId) && tokenId >= 0 && tokenId < SIGMA_MINI_VOCAB.length
      ? decodeSigmaToken(tokenId)
      : `tok_${Math.max(0, Math.trunc(tokenId))}`;
  const cleaned = raw.replace(/[\r\n\t]+/g, ' ').trim();
  if (cleaned.length === 0 || findForbiddenSigmaString(cleaned) !== null) {
    return `tok_${Math.max(0, Math.trunc(tokenId))}`;
  }
  return cleaned;
}

function isNonZeroFiniteVector(v: Float64Array | undefined, expectedLen: number): v is Float64Array {
  if (v === undefined || v.length !== expectedLen) return false;
  let sumSq = 0.0;
  for (let i = 0; i < expectedLen; i += 1) {
    const x = v[i]!;
    if (!Number.isFinite(x)) return false;
    sumSq += x * x;
  }
  return sumSq > 1e-18;
}

function l2NormSlice(arr: ArrayLike<number>, offset: number, len: number): number {
  let sumSq = 0.0;
  for (let i = 0; i < len; i += 1) {
    const x = arr[offset + i]!;
    sumSq += x * x;
  }
  return Math.sqrt(sumSq);
}

function computeKvTokenDigest(kvCache: SigmaKvCacheSlab): number {
  const len = Math.max(0, Math.min(kvCache.materializedLen, kvCache.tokenIds.length));
  let h = 0x811c9dc5 >>> 0;
  for (let i = 0; i < len; i += 1) {
    h = Math.imul(h ^ (kvCache.tokenIds[i]! >>> 0), 0x01000193) >>> 0;
  }
  return h;
}

function policyCacheKey(policy: SigmaExecutionPolicy): string {
  return [
    policy.usePackedM3 ? '1' : '0',
    policy.useFusedM4 ? '1' : '0',
    policy.pruneLayerNL ? '1' : '0',
    policy.terminalMapBypass ? '1' : '0',
    policy.disableOutputPrior ? '1' : '0',
    policy.dmdVariant,
    String(policy.dmdSelfCondFlag),
  ].join(':');
}

function makeReadOnlyKvView(
  kvCache: SigmaKvCacheSlab,
  materializedLen?: number,
): SigmaKvCacheSlab {
  const maxMat = clampInt(kvCache.materializedLen, 0, kvCache.capacity);
  const clampedMat =
    materializedLen !== undefined
      ? clampInt(materializedLen, 0, maxMat)
      : maxMat;
  return {
    ...kvCache,
    materializedLen: clampedMat,
    committedLen: Math.max(clampedMat, kvCache.committedLen),
  };
}

function computeSoftmaxAndExpectedEmbedFromLogits(
  posteriorLogits: Float32Array,
  eTilde: Float32Array,
  seqLen: number,
  vocabSize: number,
  latentDim: number,
): {
  readonly probs: Float64Array;
  readonly expectedEmbed: Float64Array;
  readonly expectedEmbedNorms: Float64Array;
  readonly argmaxTokenIds: Int32Array;
  readonly maxProbs: Float64Array;
} {
  const probs = new Float64Array(seqLen * vocabSize);
  const expectedEmbed = new Float64Array(seqLen * latentDim);
  const expectedEmbedNorms = new Float64Array(seqLen);
  const argmaxTokenIds = new Int32Array(seqLen);
  const maxProbs = new Float64Array(seqLen);

  for (let j = 0; j < seqLen; j += 1) {
    const lBase = j * vocabSize;
    let maxLogit = posteriorLogits[lBase]!;
    let bestV = 0;
    for (let v = 1; v < vocabSize; v += 1) {
      const val = posteriorLogits[lBase + v]!;
      if (val > maxLogit) {
        maxLogit = val;
        bestV = v;
      }
    }

    let sumExp = 0.0;
    for (let v = 0; v < vocabSize; v += 1) {
      const w = Math.exp(posteriorLogits[lBase + v]! - maxLogit);
      probs[lBase + v] = w;
      sumExp += w;
    }

    const invSum = sumExp > 0.0 ? 1.0 / sumExp : 1.0 / vocabSize;
    const eBaseOut = j * latentDim;
    for (let v = 0; v < vocabSize; v += 1) {
      const p = probs[lBase + v]! * invSum;
      probs[lBase + v] = p;
      const eOff = v * latentDim;
      for (let d = 0; d < latentDim; d += 1) {
        expectedEmbed[eBaseOut + d] = expectedEmbed[eBaseOut + d]! + p * eTilde[eOff + d]!;
      }
    }

    argmaxTokenIds[j] = bestV;
    maxProbs[j] = probs[lBase + bestV]!;
    expectedEmbedNorms[j] = l2NormSlice(expectedEmbed, eBaseOut, latentDim);
  }

  return {
    probs,
    expectedEmbed,
    expectedEmbedNorms,
    argmaxTokenIds,
    maxProbs,
  };
}

function formatSamplerShort(sampler: SigmaSamplerKind): string {
  switch (sampler) {
    case 'U1_ddpm':
      return 'U1 DDPM';
    case 'U2_ddim':
      return 'U2 DDIM';
    case 'U3_phased_dmd':
      return 'U3 Phased DMD';
  }
}

function slotX(slotIndex: number, blockSize: number): number {
  return (slotIndex - (blockSize - 1) * 0.5) * SLOT_PITCH;
}

function stepZ(stepIndex: number, evalSteps: number): number {
  if (evalSteps <= 1) return 0.0;
  const frac = stepIndex / (evalSteps - 1);
  return -Z_HALF_SPAN + frac * (2.0 * Z_HALF_SPAN);
}

// ============================================================================
// UNIFIED READ-ONLY TRAJECTORY DATA MODEL (EXACT MINIATURE VS. QUARANTINED A-77)
// ============================================================================

interface FormationEvalStepData {
  readonly stepIndex: number;
  readonly gamma: number;
  readonly alpha: number;
  readonly sigma: number;
  /** Latent state `z_t`: `[blockSize * latentDim]` (`FP64`). */
  readonly zT: Float64Array;
  /** Unnormalized posterior expectation `e_c = p @ E_tilde in B^16`: `[blockSize * latentDim]` (`FP64`). */
  readonly expectedEmbed: Float64Array;
  /** Embedding concentration `||e_c||_2 in [0, 1]`: `[blockSize]` (`FP64`). */
  readonly expectedEmbedNorms: Float64Array;
  /** Exact normalized posterior probabilities `[blockSize * vocabSize]` (`FP64`). */
  readonly probs: Float64Array;
  /** Local argmax indices into `probs` (`0..vocabSize-1`, `[blockSize]`). */
  readonly argmaxLocalIds: Int32Array;
  /** Canonical vocabulary token IDs (`[blockSize]`). */
  readonly argmaxCanonicalIds: Int32Array;
  readonly maxProbs: Float64Array;
  /** Conditional `diffusion_head` logits `[blockSize * vocabSize]` (present on `ExactMiniature` steps, `null` on `A-77`). */
  readonly headLogits: Float32Array | null;
  /** Unsteered `e_fb` entering this step (`ExactMiniature` only; `null` on quarantined `A-77`). */
  readonly eFbIn: Float32Array | null;
  /** Pre-commit materialized KV prefix length active when this step was evaluated (`st.coord.kvMaterializedLen`). */
  readonly kvMaterializedLen: number;
}

interface ResolvedFormationTrajectory {
  readonly branch: SigmaBranchState;
  readonly weights: SigmaWeights;
  readonly source: SigmaTrajectorySource;
  readonly zeroScGuaranteed: boolean;
  readonly samplerKind: SigmaSamplerKind;
  readonly renderingGeometry: 'piecewise_linear' | 'jump_stems';
  readonly blockSize: number;
  /** Number of reverse transitions `N` (`evalSteps.length === numSteps + 1`). */
  readonly numSteps: number;
  /** Nominal NFE numerator (`N` for U1/U2 & HF U3; `M = numSteps + 1` for Paper Alg. 3 U3). */
  readonly nominalPassCount: number;
  /** True forward-pass count (`N + 1` for U1/U2 & HF U3; `M = numSteps + 1` for Paper Alg. 3 U3). */
  readonly truePassCount: number;
  readonly vocabSize: number;
  readonly localToCanonicalTokenId: (localId: number) => number;
  readonly localTokenDecoder: (localId: number) => string;
  readonly evalSteps: readonly FormationEvalStepData[];
  readonly guidanceScale: number;
  readonly scoreTemp: number;
  readonly a77Model: SigmaA77ChainModel | null;
  readonly a77Rollout: SigmaA77RolloutResult | null;
  readonly exactTrace: SigmaModeATraceResult | null;
}

function resolveOrRunExactMiniatureTrace(
  branch: SigmaBranchState,
  weights: SigmaWeights,
  commitStrideS: number,
): SigmaModeATraceResult {
  const wantModeAPrime = branch.mode === 'A_prime';
  const existing = branch.lastModeATrace;
  if (
    existing !== undefined &&
    existing.scale === weights.scale &&
    existing.weightHash === weights.weightHash &&
    existing.trajectorySource === 'ExactMiniature' &&
    (!wantModeAPrime || existing.mode === 'A_prime') &&
    (branch.mode !== 'A' || existing.mode === 'A')
  ) {
    return existing;
  }

  const kvView = makeReadOnlyKvView(branch.kvCache);
  const kvDigest = computeKvTokenDigest(kvView);
  const cacheKey = [
    weights.weightHash,
    branch.branchId,
    wantModeAPrime ? 'A_prime' : 'A',
    String(kvView.materializedLen),
    String(kvDigest),
    String(branch.crnSeed >>> 0),
    String(branch.windowIndex),
    policyCacheKey(branch.policy),
  ].join('|');

  const cached = fallbackTraceCache.get(cacheKey);
  if (cached !== undefined) {
    return cached;
  }

  const blockSize = Math.min(SIGMA_FORMATION_MAX_SLOTS, weights.config.blockSize);
  const safeStride = clampInt(commitStrideS, 1, blockSize);
  const seed = deriveSigmaSeed(
    branch.crnSeed,
    'SIGMA_VIEW4_FORMATION_EXACT',
    weights.scale,
    branch.windowIndex,
    wantModeAPrime ? 'A_prime' : 'A',
  );

  let trace: SigmaModeATraceResult;
  if (wantModeAPrime) {
    trace = runModeAPrimeWindow({
      weights,
      kvCache: kvView,
      policy: branch.policy,
      numPhases: 4,
      blockSize,
      commitStride: safeStride,
      windowIndex: branch.windowIndex,
      seed,
      commitAfterWindow: false,
    });
  } else {
    trace = runModeAWindow({
      weights,
      kvCache: kvView,
      policy: branch.policy,
      sampler: 'U2_ddim',
      timeGrid: 'G2_uniform_gamma',
      numSteps: 6,
      blockSize,
      commitStride: safeStride,
      guidanceScale: 1.0,
      scoreTemp: 1.0,
      useSelfCond: true,
      windowIndex: branch.windowIndex,
      seed,
      commitAfterWindow: false,
    });
  }

  putBoundedCache(fallbackTraceCache, cacheKey, trace, FALLBACK_TRACE_CACHE_MAX);
  return trace;
}

function resolveFormationTrajectory(
  session: SigmaSession,
  opts: SigmaFormationSceneOptions,
): ResolvedFormationTrajectory {
  const branch =
    opts.branchId !== undefined
      ? (session.getBranch(opts.branchId) ?? session.getActiveBranch())
      : session.getActiveBranch();
  const weights = session.getWeightsForScale(branch.modelScale);
  const dE = weights.config.latentDim;
  const source: SigmaTrajectorySource = opts.source;

  // ==========================================================================
  // SOURCE A: QUARANTINED `A-77` ANALYTIC COUPLED-FACTOR POSTERIOR
  //   Strictly bypasses transformer backbone & `Op-FB` (`zeroScGuaranteed: true`).
  // ==========================================================================
  if (source === 'AnalyticPosterior') {
    const blockSize = Math.min(SIGMA_FORMATION_MAX_SLOTS, weights.config.blockSize);
    const safeStride = clampInt(opts.commitStrideS, 1, blockSize);
    const samplerKind: SigmaSamplerKind =
      branch.mode === 'A_prime'
        ? 'U3_phased_dmd'
        : (branch.lastModeATrace?.sampler ?? 'U2_ddim');
    const a77Steps =
      samplerKind === 'U3_phased_dmd'
        ? 4
        : clampInt(branch.lastModeATrace?.numSteps ?? 10, 2, 16);

    const a77Seed = deriveSigmaSeed(branch.crnSeed, 'SIGMA_VIEW4_A77_MODEL', weights.scale, blockSize);
    const modelCacheKey = `${weights.weightHash}:${blockSize}:${a77Seed >>> 0}`;
    let a77Model = a77ModelCache.get(modelCacheKey);
    if (a77Model === undefined) {
      a77Model = createA77ChainModel(weights.eTilde, a77Seed, {
        blockSize,
        latentDim: dE,
      });
      putBoundedCache(a77ModelCache, modelCacheKey, a77Model, A77_MODEL_CACHE_MAX);
    }

    const rolloutSeed = deriveSigmaSeed(
      branch.crnSeed,
      'SIGMA_VIEW4_A77_ROLLOUT',
      samplerKind,
      a77Steps,
      branch.windowIndex,
    );

    const rollout = rolloutA77Trajectory(a77Model, {
      sampler: samplerKind,
      timeGrid: 'G2_uniform_gamma',
      steps: a77Steps,
      gammaBounds: weights.gammaBounds,
      bernsteinIncrements: weights.bernsteinIncrements,
      scoreTemp: 1.0,
      blockSize,
      commitStride: safeStride,
      seed: rolloutSeed,
      ignoredSelfCondEfb: null,
    });

    const evalSteps: FormationEvalStepData[] = [];
    for (let k = 0; k < rollout.steps.length; k += 1) {
      const st = rollout.steps[k]!;
      const post = st.posterior;
      evalSteps.push(
        Object.freeze({
          stepIndex: k,
          gamma: st.gammaT,
          alpha: post.alpha,
          sigma: post.sigma,
          zT: st.zT,
          expectedEmbed: post.expectedEmbed,
          expectedEmbedNorms: post.expectedEmbedNorms,
          probs: post.probs,
          argmaxLocalIds: post.argmaxLocalIndices,
          argmaxCanonicalIds: post.argmaxTokenIds,
          maxProbs: post.maxProbs,
          headLogits: null,
          eFbIn: null,
          kvMaterializedLen: branch.kvCache.materializedLen,
        }),
      );
    }

    const termPost = rollout.terminalPosterior;
    evalSteps.push(
      Object.freeze({
        stepIndex: rollout.steps.length,
        gamma: termPost.gamma,
        alpha: termPost.alpha,
        sigma: termPost.sigma,
        zT: rollout.terminalZ,
        expectedEmbed: termPost.expectedEmbed,
        expectedEmbedNorms: termPost.expectedEmbedNorms,
        probs: termPost.probs,
        argmaxLocalIds: termPost.argmaxLocalIndices,
        argmaxCanonicalIds: termPost.argmaxTokenIds,
        maxProbs: termPost.maxProbs,
        headLogits: null,
        eFbIn: null,
        kvMaterializedLen: branch.kvCache.materializedLen,
      }),
    );

    const numTransitions = rollout.steps.length;
    const truePassCount = numTransitions + 1;
    const nominalPassCount = samplerKind === 'U3_phased_dmd' ? truePassCount : numTransitions;

    return {
      branch,
      weights,
      source: 'AnalyticPosterior',
      zeroScGuaranteed: true,
      samplerKind,
      renderingGeometry: samplerKind === 'U3_phased_dmd' ? 'jump_stems' : 'piecewise_linear',
      blockSize,
      numSteps: numTransitions,
      nominalPassCount,
      truePassCount,
      vocabSize: a77Model.vocabSize,
      localToCanonicalTokenId: (localId: number) => a77Model.vocabTokenIds[localId] ?? localId,
      localTokenDecoder: (localId: number) =>
        a77Model.vocabTokenTexts[localId] ?? safeTokenLabel(a77Model.vocabTokenIds[localId] ?? localId),
      evalSteps: Object.freeze(evalSteps),
      guidanceScale: 1.0,
      scoreTemp: rollout.scoreTemp,
      a77Model,
      a77Rollout: rollout,
      exactTrace: null,
    };
  }

  // ==========================================================================
  // SOURCE B: `ExactMiniature` (26L / 34L FULL-DEPTH MINIATURE BACKBONE)
  // ==========================================================================
  const trace = resolveOrRunExactMiniatureTrace(branch, weights, opts.commitStrideS);
  const blockSize = Math.min(SIGMA_FORMATION_MAX_SLOTS, trace.blockSize);
  const vocabSize = weights.config.vocabSize;
  const evalSteps: FormationEvalStepData[] = [];

  for (let k = 0; k < trace.steps.length; k += 1) {
    const st = trace.steps[k]!;
    const zSlice = st.zT.length === blockSize * dE ? st.zT : st.zT.subarray(0, blockSize * dE);
    const eCondF64 = new Float64Array(blockSize * dE);
    for (let i = 0; i < blockSize * dE; i += 1) {
      eCondF64[i] = st.eCond[i]!;
    }
    const ecNormsF64 = new Float64Array(blockSize);
    for (let j = 0; j < blockSize; j += 1) {
      ecNormsF64[j] = st.expectedEmbedNorms[j]!;
    }
    const probsF64 = new Float64Array(blockSize * vocabSize);
    for (let i = 0; i < blockSize * vocabSize; i += 1) {
      probsF64[i] = st.probs[i]!;
    }
    const argmaxSlice = Int32Array.from(st.argmaxTokenIds.subarray(0, blockSize));
    const maxProbsF64 = new Float64Array(blockSize);
    for (let j = 0; j < blockSize; j += 1) {
      maxProbsF64[j] = st.maxProbs[j]!;
    }

    evalSteps.push(
      Object.freeze({
        stepIndex: k,
        gamma: st.gammaT,
        alpha: st.alpha,
        sigma: st.sigma,
        zT: zSlice,
        expectedEmbed: eCondF64,
        expectedEmbedNorms: ecNormsF64,
        probs: probsF64,
        argmaxLocalIds: argmaxSlice,
        argmaxCanonicalIds: argmaxSlice,
        maxProbs: maxProbsF64,
        headLogits: st.headLogits,
        eFbIn: st.eFbIn,
        kvMaterializedLen: st.coord.kvMaterializedLen,
      }),
    );
  }

  // Terminal step `k = N` (computed cleanly even when Paper-Optimal MAP Bypass skipped softmax/pE)
  const term = trace.terminalReadout;
  const termGamma = trace.terminalGamma;
  const termAlpha = alphaFromGammaFp64(termGamma);
  const termSigma = sigmaFromGammaFp64(termGamma);
  const termZT =
    trace.finalZT.length === blockSize * dE
      ? trace.finalZT
      : trace.finalZT.subarray(0, blockSize * dE);

  let termProbsF64: Float64Array;
  let termExpectedEmbedF64: Float64Array;
  let termExpectedNormsF64: Float64Array;
  let termArgmax: Int32Array;
  let termMaxProbsF64: Float64Array;

  if (
    !term.terminalMapBypassed &&
    term.probs.length >= blockSize * vocabSize &&
    term.expectedEmbed.length >= blockSize * dE
  ) {
    termProbsF64 = new Float64Array(blockSize * vocabSize);
    for (let i = 0; i < blockSize * vocabSize; i += 1) {
      termProbsF64[i] = term.probs[i]!;
    }
    termExpectedEmbedF64 = new Float64Array(blockSize * dE);
    for (let i = 0; i < blockSize * dE; i += 1) {
      termExpectedEmbedF64[i] = term.expectedEmbed[i]!;
    }
    termExpectedNormsF64 = new Float64Array(blockSize);
    for (let j = 0; j < blockSize; j += 1) {
      termExpectedNormsF64[j] = term.expectedEmbedNorms[j]!;
    }
    termArgmax = Int32Array.from(term.argmaxTokenIds.subarray(0, blockSize));
    termMaxProbsF64 = new Float64Array(blockSize);
    for (let j = 0; j < blockSize; j += 1) {
      termMaxProbsF64[j] = term.maxProbs[j]!;
    }
  } else {
    const recovered = computeSoftmaxAndExpectedEmbedFromLogits(
      term.posteriorLogits,
      weights.eTilde,
      blockSize,
      vocabSize,
      dE,
    );
    termProbsF64 = recovered.probs;
    termExpectedEmbedF64 = recovered.expectedEmbed;
    termExpectedNormsF64 = recovered.expectedEmbedNorms;
    termArgmax = recovered.argmaxTokenIds;
    termMaxProbsF64 = recovered.maxProbs;
  }

  evalSteps.push(
    Object.freeze({
      stepIndex: trace.steps.length,
      gamma: termGamma,
      alpha: termAlpha,
      sigma: termSigma,
      zT: termZT,
      expectedEmbed: termExpectedEmbedF64,
      expectedEmbedNorms: termExpectedNormsF64,
      probs: termProbsF64,
      argmaxLocalIds: termArgmax,
      argmaxCanonicalIds: termArgmax,
      maxProbs: termMaxProbsF64,
      headLogits: term.headLogits,
      eFbIn: trace.finalEFb,
      kvMaterializedLen:
        trace.steps.length > 0
          ? trace.steps[trace.steps.length - 1]!.coord.kvMaterializedLen
          : branch.kvCache.materializedLen,
    }),
  );

  const numTransitions = trace.steps.length;
  const truePassCount = numTransitions + 1;
  const isPaperAlg3Dmd =
    trace.sampler === 'U3_phased_dmd' && trace.dmdVariant === 'paper_alg3_M';
  const nominalPassCount = isPaperAlg3Dmd ? truePassCount : numTransitions;

  return {
    branch,
    weights,
    source: 'ExactMiniature',
    zeroScGuaranteed: false,
    samplerKind: trace.sampler,
    renderingGeometry: trace.sampler === 'U3_phased_dmd' ? 'jump_stems' : 'piecewise_linear',
    blockSize,
    numSteps: numTransitions,
    nominalPassCount,
    truePassCount,
    vocabSize,
    localToCanonicalTokenId: (localId: number) => localId,
    localTokenDecoder: safeTokenLabel,
    evalSteps: Object.freeze(evalSteps),
    guidanceScale: trace.guidanceScale,
    scoreTemp: trace.scoreTemp,
    a77Model: null,
    a77Rollout: null,
    exactTrace: trace,
  };
}

// ============================================================================
// MEASUREMENT 1 & 2: LINEAR `q_1^T z_t` PROJECTION VS. `||e_c||_2` STABILITY
// ============================================================================

interface FormationMeasurements {
  /** Orthonormal `FP64` leading trajectory axis `q_1` (`||q_1||_2 === 1`). */
  readonly q1Axis: Float64Array;
  /** Row-major `[evalSteps * blockSize]` signed linear projection `q_1^T z_t`. */
  readonly trajProjGrid: Float64Array;
  /** Symmetric positive normalization scale for plotting `q_1^T z_t` cleanly without nonlinear warping. */
  readonly trajProjScale: number;
  /** Row-major `[evalSteps * blockSize]` embedding concentration `||e_c||_2 in [0, 1]`. */
  readonly stabilityGrid: Float64Array;
  /** Row-major `[evalSteps * blockSize]` winning terminal token probability `p_{k,j}(v_j*)`. */
  readonly pStarGrid: Float64Array;
}

function computeFormationMeasurements(
  traj: ResolvedFormationTrajectory,
  stabilization: readonly SigmaStabilizationEntry[],
  terminalLocalArgmax: Int32Array,
): FormationMeasurements {
  const { blockSize, evalSteps, vocabSize } = traj;
  const dE = SIGMA_LATENT_DIM;
  const stepCount = evalSteps.length;

  // Build deterministic FP64 orthonormal Q_3 basis from trajectory vectors across the block.
  const basisSamples: Float64Array[] = [];
  const sampleStride = Math.max(1, Math.floor(stepCount / 4));
  for (let k = 0; k < stepCount; k += sampleStride) {
    const st = evalSteps[k]!;
    for (let j = 0; j < blockSize; j += 1) {
      const zVec = new Float64Array(dE);
      const off = j * dE;
      for (let d = 0; d < dE; d += 1) {
        zVec[d] = st.zT[off + d]!;
      }
      basisSamples.push(zVec);
    }
  }
  const termStep = evalSteps[stepCount - 1]!;
  for (let j = 0; j < blockSize; j += 1) {
    const eVec = new Float64Array(dE);
    const off = j * dE;
    for (let d = 0; d < dE; d += 1) {
      eVec[d] = termStep.expectedEmbed[off + d]!;
    }
    basisSamples.push(eVec);
  }

  const basis = computeProjectionBasis3DFp64('trajectory', basisSamples, undefined, {
    dim: dE,
    locked: false,
  });
  const q1 = basis.q1;

  const trajProjGrid = new Float64Array(stepCount * blockSize);
  const stabilityGrid = new Float64Array(stepCount * blockSize);
  const pStarGrid = new Float64Array(stepCount * blockSize);

  let maxAbsProj = 1.25;
  for (let k = 0; k < stepCount; k += 1) {
    const st = evalSteps[k]!;
    for (let j = 0; j < blockSize; j += 1) {
      const zOff = j * dE;
      let dotQ1 = 0.0;
      for (let d = 0; d < dE; d += 1) {
        dotQ1 += q1[d]! * st.zT[zOff + d]!;
      }
      const cellIdx = k * blockSize + j;
      trajProjGrid[cellIdx] = dotQ1;
      const absP = Math.abs(dotQ1);
      if (absP > maxAbsProj) {
        maxAbsProj = absP;
      }

      const ecNorm = clamp(st.expectedEmbedNorms[j]!, 0.0, 1.0);
      stabilityGrid[cellIdx] = ecNorm;

      const localVStar = terminalLocalArgmax[j]!;
      const pStar =
        localVStar >= 0 && localVStar < vocabSize
          ? clamp(st.probs[j * vocabSize + localVStar]!, 0.0, 1.0)
          : 0.0;
      pStarGrid[cellIdx] = pStar;
    }
  }

  // Silence unused param notice if caller verifies consistency with stabilization length
  void stabilization;

  return {
    q1Axis: q1,
    trajProjGrid,
    trajProjScale: maxAbsProj,
    stabilityGrid,
    pStarGrid,
  };
}

// ============================================================================
// MEASUREMENT 3: `A-43` NON-FREEZING TOP-K + MASS-CONSERVING `Other` BRAIDS
// ============================================================================

interface ComputedBraidSet {
  readonly topK: number;
  readonly perSlot: readonly (readonly SigmaFormationBraidRibbonSummary[])[];
  readonly flat: readonly SigmaFormationBraidRibbonSummary[];
  readonly maxMassConservationError: number;
}

function computeNonFreezingBraids(
  traj: ResolvedFormationTrajectory,
  requestedTopK: number,
): ComputedBraidSet {
  const { blockSize, evalSteps, vocabSize, localToCanonicalTokenId, localTokenDecoder } = traj;
  const stepCount = evalSteps.length;
  const topK = clampInt(requestedTopK, 1, Math.min(SIGMA_FORMATION_MAX_TOP_K, vocabSize));
  const termStep = evalSteps[stepCount - 1]!;

  const perSlot: (readonly SigmaFormationBraidRibbonSummary[])[] = [];
  const flat: SigmaFormationBraidRibbonSummary[] = [];
  let maxMassConservationError = 0.0;

  for (let j = 0; j < blockSize; j += 1) {
    // Rank candidate tokens by blended terminal + peak mid-window probability so genuine
    // mid-window hypothesis competition is visibly braided, while ALWAYS including terminal argmax.
    const termArgmaxLocal = termStep.argmaxLocalIds[j]!;
    const scores = new Float64Array(vocabSize);
    const localIds: number[] = new Array<number>(vocabSize);

    for (let v = 0; v < vocabSize; v += 1) {
      const pTerm = termStep.probs[j * vocabSize + v]!;
      let peakP = pTerm;
      for (let k = 0; k < stepCount - 1; k += 1) {
        const pk = evalSteps[k]!.probs[j * vocabSize + v]!;
        if (pk > peakP) peakP = pk;
      }
      // Guarantee terminal winner ranks #1 while highlighting active contenders in ranks 2..K.
      scores[v] = (v === termArgmaxLocal ? 10.0 : 0.0) + 0.7 * pTerm + 0.3 * peakP;
      localIds[v] = v;
    }

    localIds.sort((a, b) => {
      const diff = scores[b]! - scores[a]!;
      if (Math.abs(diff) > 1e-12) return diff;
      return a - b;
    });

    const chosenLocal = localIds.slice(0, topK);
    const slotRibbons: SigmaFormationBraidRibbonSummary[] = [];
    const perRibbonStepProbs: number[][] = [];
    for (let r = 0; r < topK; r += 1) {
      perRibbonStepProbs.push(new Array<number>(stepCount));
    }
    const otherStepProbs = new Array<number>(stepCount);

    for (let k = 0; k < stepCount; k += 1) {
      const st = evalSteps[k]!;
      const pBase = j * vocabSize;
      let sumTopK = 0.0;
      for (let r = 0; r < topK; r += 1) {
        const rawP = clamp(st.probs[pBase + chosenLocal[r]!]!, 0.0, 1.0);
        perRibbonStepProbs[r]![k] = rawP;
        sumTopK += rawP;
      }
      // Guard FP32 rounding overshoots so Top-K + Other strictly sums to 1.0.
      if (sumTopK > 1.0) {
        const inv = 1.0 / sumTopK;
        sumTopK = 0.0;
        for (let r = 0; r < topK; r += 1) {
          const scaled = perRibbonStepProbs[r]![k]! * inv;
          perRibbonStepProbs[r]![k] = scaled;
          sumTopK += scaled;
        }
      }
      const pOther = Math.max(0.0, 1.0 - sumTopK);
      otherStepProbs[k] = pOther;

      const massErr = Math.abs(sumTopK + pOther - 1.0);
      if (massErr > maxMassConservationError) {
        maxMassConservationError = massErr;
      }
    }

    for (let r = 0; r < topK; r += 1) {
      const localId = chosenLocal[r]!;
      const summary: SigmaFormationBraidRibbonSummary = Object.freeze({
        slotIndex: j,
        rank: r + 1,
        tokenId: localToCanonicalTokenId(localId),
        tokenText: localTokenDecoder(localId),
        isOtherMassRibbon: false,
        stepProbs: Object.freeze(perRibbonStepProbs[r]!),
      });
      slotRibbons.push(summary);
      flat.push(summary);
    }

    const otherRibbon: SigmaFormationBraidRibbonSummary = Object.freeze({
      slotIndex: j,
      rank: topK + 1,
      tokenId: null,
      tokenText: 'Other',
      isOtherMassRibbon: true,
      stepProbs: Object.freeze(otherStepProbs),
    });
    slotRibbons.push(otherRibbon);
    flat.push(otherRibbon);

    perSlot.push(Object.freeze(slotRibbons));
  }

  return {
    topK,
    perSlot: Object.freeze(perSlot),
    flat: Object.freeze(flat),
    maxMassConservationError,
  };
}

// ============================================================================
// `A-45` DOOMED TRAILING-SLOT (`i* >= S`) COUPLED LOOKAHEAD PERTURBATION
// ============================================================================

interface ComputedLookaheadDrag {
  readonly dragStepIndex: number;
  readonly summary: SigmaFormationLookaheadDragSummary;
  readonly perSlotEmbedDelta: Float64Array;
  readonly deltaZNorm: number;
  readonly layer0DeltaNorm: number;
  readonly methodLabel: string;
}

function evaluateFormationLookaheadDrag(
  traj: ResolvedFormationTrajectory,
  commitStrideS: number,
  draggedSlotIndex: number | null | undefined,
  dragDeltaZ: Float64Array | undefined,
): ComputedLookaheadDrag | null {
  if (
    draggedSlotIndex === null ||
    draggedSlotIndex === undefined ||
    !Number.isInteger(draggedSlotIndex) ||
    draggedSlotIndex < 0 ||
    draggedSlotIndex >= traj.blockSize
  ) {
    return null;
  }
  if (!isNonZeroFiniteVector(dragDeltaZ, SIGMA_LATENT_DIM)) {
    return null;
  }

  const dE = SIGMA_LATENT_DIM;
  const { blockSize, vocabSize, evalSteps } = traj;
  // Choose an interior denoising step where bidirectional coupling is maximally active.
  const dragStepIndex =
    evalSteps.length > 2
      ? Math.floor((evalSteps.length - 1) * 0.5)
      : 0;
  const baseStep = evalSteps[dragStepIndex]!;
  const deltaZNorm = l2NormSlice(dragDeltaZ, 0, dE);

  // Path 1: Quarantined `A-77` coupled-factor chain forward-backward lookahead perturbation
  if (traj.source === 'AnalyticPosterior' && traj.a77Model !== null) {
    const res: SigmaA77TrailingPerturbResult = perturbA77TrailingSlot(
      traj.a77Model,
      baseStep.zT,
      baseStep.gamma,
      draggedSlotIndex,
      dragDeltaZ,
      commitStrideS,
    );

    const perSlotProbDelta: number[] = new Array<number>(blockSize);
    const perSlotEmbedDelta = new Float64Array(blockSize);
    let committedArgmaxFlipped = false;

    for (let j = 0; j < blockSize; j += 1) {
      perSlotProbDelta[j] = res.slotProbL1Delta[j]!;
      perSlotEmbedDelta[j] = res.slotEmbedL2Delta[j]!;
      if (j < commitStrideS && res.slotArgmaxChanged[j] === true) {
        committedArgmaxFlipped = true;
      }
    }

    return {
      dragStepIndex,
      summary: Object.freeze({
        draggedSlotIndex,
        isDoomedTrailingSlot: draggedSlotIndex >= commitStrideS,
        maxCommittedSlotProbDelta: res.maxPrefixProbL1Delta,
        maxCommittedSlotEmbedDelta: res.maxPrefixEmbedL2Delta,
        perSlotProbDelta: Object.freeze(perSlotProbDelta),
        committedArgmaxFlipped,
      }),
      perSlotEmbedDelta,
      deltaZNorm,
      layer0DeltaNorm: 0.0,
      methodLabel: 'A-77 Exact Chain BP',
    };
  }

  // Path 2: `ExactMiniature` full bidirectional backbone + `Op-LogitPost` coupled evaluation
  const baseHeadLogits =
    baseStep.headLogits ?? new Float32Array(blockSize * vocabSize);
  const useSelfCond =
    baseStep.eFbIn !== null &&
    (traj.exactTrace?.mode !== 'A_prime' ||
      (traj.exactTrace.dmdSelfCondFlag ?? traj.branch.policy.dmdSelfCondFlag) === 1);
  const dualBaseState = {
    zT: baseStep.zT,
    eFb: baseStep.eFbIn,
    useSelfCond,
    gamma: baseStep.gamma,
    seqLen: blockSize,
    baseHeadLogits,
    disableOutputPrior: traj.branch.policy.disableOutputPrior,
    guidanceScale: traj.guidanceScale,
    scoreTemp: traj.scoreTemp,
  };

  // Run fast Tier-A Layer-0 preview for immediate delta telemetry + full 26L/34L bidirectional pass
  // Rewind read-only KV prefix view strictly to the step's pre-commit `kvMaterializedLen`
  // so RoPE positions `[T_before..T_before+L'-1]` and prefix keys match `baseStep` identically!
  const preview = previewDualPathDrag(dualBaseState, draggedSlotIndex, dragDeltaZ, traj.weights);
  const kvView = makeReadOnlyKvView(traj.branch.kvCache, baseStep.kvMaterializedLen);
  const fullEval = evaluateDualPathDragFull(
    dualBaseState,
    draggedSlotIndex,
    dragDeltaZ,
    traj.weights,
    kvView,
    traj.branch.policy,
  );

  const perSlotProbDelta: number[] = new Array<number>(blockSize);
  const perSlotEmbedDelta = new Float64Array(blockSize);
  let maxCommittedSlotProbDelta = 0.0;
  let maxCommittedSlotEmbedDelta = 0.0;
  let committedArgmaxFlipped = false;

  for (let j = 0; j < blockSize; j += 1) {
    const pBase = j * vocabSize;
    let l1 = 0.0;
    for (let v = 0; v < vocabSize; v += 1) {
      l1 += Math.abs(fullEval.readout.probs[pBase + v]! - baseStep.probs[pBase + v]!);
    }
    perSlotProbDelta[j] = l1;

    const eBase = j * dE;
    let l2Sq = 0.0;
    for (let d = 0; d < dE; d += 1) {
      const diff = fullEval.readout.expectedEmbed[eBase + d]! - baseStep.expectedEmbed[eBase + d]!;
      l2Sq += diff * diff;
    }
    const l2 = Math.sqrt(l2Sq);
    perSlotEmbedDelta[j] = l2;

    if (j < commitStrideS) {
      if (l1 > maxCommittedSlotProbDelta) maxCommittedSlotProbDelta = l1;
      if (l2 > maxCommittedSlotEmbedDelta) maxCommittedSlotEmbedDelta = l2;
      if (fullEval.readout.argmaxTokenIds[j]! !== baseStep.argmaxCanonicalIds[j]!) {
        committedArgmaxFlipped = true;
      }
    }
  }

  return {
    dragStepIndex,
    summary: Object.freeze({
      draggedSlotIndex,
      isDoomedTrailingSlot: draggedSlotIndex >= commitStrideS,
      maxCommittedSlotProbDelta,
      maxCommittedSlotEmbedDelta,
      perSlotProbDelta: Object.freeze(perSlotProbDelta),
      committedArgmaxFlipped,
    }),
    perSlotEmbedDelta,
    deltaZNorm,
    layer0DeltaNorm: preview.layer0DeltaNorm,
    methodLabel: 'Exact Miniature M2/M3 Backbone',
  };
}

// ============================================================================
// ATLAS STEP-ROW RESAMPLING HELPER (GUARANTEES `<= 128x64` FIT FOR ANY `N`)
// ============================================================================

function computeAtlasStepIndices(evalSteps: number): readonly number[] {
  if (evalSteps <= ATLAS_MAX_STEPS) {
    const out: number[] = new Array<number>(evalSteps);
    for (let i = 0; i < evalSteps; i += 1) out[i] = i;
    return out;
  }
  const out: number[] = new Array<number>(ATLAS_MAX_STEPS);
  for (let r = 0; r < ATLAS_MAX_STEPS; r += 1) {
    out[r] = Math.round((r / (ATLAS_MAX_STEPS - 1)) * (evalSteps - 1));
  }
  return out;
}

// ============================================================================
// MAIN HEADLESS SCENE BUILDER: `buildSigmaFormationScene`
// ============================================================================

/**
 * Builds the View 4 (`Formation & Braids`) True-3D WebGL2 spatial scene (`128x64` `RG32F` atlas,
 * `#F7F8FA` light editorial drafting-table aesthetic) strictly separating all 4 Formation
 * measurements (§5.3 + Guard #1), Commit-Stride Guillotine + `A-45` doomed-slot lookahead drag,
 * quarantined `A-77` Analytic Posterior, and isolated `A-44` 3-Paradigm Comparator.
 */
export function buildSigmaFormationScene(
  session: SigmaSession,
  options?: Partial<SigmaFormationSceneOptions>,
): SigmaSpatialScene {
  const activeBranch =
    options?.branchId !== undefined
      ? (session.getBranch(options.branchId) ?? session.getActiveBranch())
      : session.getActiveBranch();

  const resolvedSource: SigmaTrajectorySource =
    options?.source ?? activeBranch.trajectorySource ?? DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.source;
  const zAxisMode: SigmaFormationZAxisMode =
    options?.zAxisMode ?? DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.zAxisMode;
  const showParadigmCompare =
    options?.showParadigmCompare ?? DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.showParadigmCompare ?? false;
  const requestedTopK =
    options?.topKBraids ?? DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.topKBraids ?? 4;

  const initialOpts: SigmaFormationSceneOptions = {
    zAxisMode,
    commitStrideS: options?.commitStrideS ?? DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS.commitStrideS,
    source: resolvedSource,
    draggedSlotIndex: options?.draggedSlotIndex ?? null,
    ...(options?.dragDeltaZ !== undefined ? { dragDeltaZ: options.dragDeltaZ } : {}),
    showParadigmCompare,
    topKBraids: requestedTopK,
    ...(options?.cameraViewDir !== undefined ? { cameraViewDir: options.cameraViewDir } : {}),
    hoveredPartId: options?.hoveredPartId ?? null,
    ...(options?.branchId !== undefined ? { branchId: options.branchId } : {}),
  };

  // 1. Resolve read-only trajectory (ExactMiniature or strictly quarantined A-77 AnalyticPosterior)
  const traj = resolveFormationTrajectory(session, initialOpts);
  const { blockSize, numSteps, evalSteps, samplerKind, renderingGeometry, weights, branch } = traj;
  const stepCount = evalSteps.length;
  const commitStrideS = clampInt(initialOpts.commitStrideS, 1, blockSize);
  const committedSlotCount = commitStrideS;
  const discardedLookaheadCount = blockSize - commitStrideS;
  const nominalNfePerToken = traj.nominalPassCount / commitStrideS;
  const trueNfePerToken = traj.truePassCount / commitStrideS;

  // 2. Paper Retrospective `0.9` Stabilization Criterion (Guard #1 — post-hoc ONLY, 0% mid-window freezing!)
  const allStepProbs: Float64Array[] = evalSteps.map((st) => st.probs);
  const terminalLocalArgmax = evalSteps[stepCount - 1]!.argmaxLocalIds;
  const rawStabilization = computePostHocStabilization(allStepProbs, terminalLocalArgmax, {
    threshold: 0.9,
    tokenDecoder: traj.localTokenDecoder,
  });
  const stabilization: readonly SigmaStabilizationEntry[] = Object.freeze(
    rawStabilization.map((entry) =>
      Object.freeze({
        slotIndex: entry.slotIndex,
        terminalTokenId: traj.localToCanonicalTokenId(entry.terminalTokenId),
        terminalTokenText: entry.terminalTokenText,
        terminalProb: entry.terminalProb,
        stabilizationStep: entry.stabilizationStep,
        competitionRank: entry.competitionRank,
        neverStabilized: entry.neverStabilized,
        badge: entry.neverStabilized ? SIGMA_STABILIZATION_NEVER_BADGE : entry.badge,
      }),
    ),
  );
  let neverStabilizedCount = 0;
  for (let j = 0; j < stabilization.length; j += 1) {
    if (stabilization[j]!.neverStabilized) neverStabilizedCount += 1;
  }

  // 3. Strictly separated Measurements 1 (`q_1^T z_t`), 2 (`||e_c||_2`), and 3 (`A-43` non-freezing braids)
  const measurements = computeFormationMeasurements(traj, stabilization, terminalLocalArgmax);
  const braidSet = computeNonFreezingBraids(traj, requestedTopK);

  // 4. `A-45` Doomed Trailing-Slot Lookahead Perturbation (if active)
  const dragResult = evaluateFormationLookaheadDrag(
    traj,
    commitStrideS,
    initialOpts.draggedSlotIndex,
    initialOpts.dragDeltaZ,
  );
  const dragStepIndex =
    dragResult !== null
      ? dragResult.dragStepIndex
      : stepCount > 2
        ? Math.floor((stepCount - 1) * 0.5)
        : 0;

  // 5. Isolated `A-44` 3-Paradigm Reference (`AR` vs `Discrete Masked` vs `Sigma Continuous`)
  const maskedParadigmRef: SigmaIsolatedMaskedParadigmReference | null = showParadigmCompare
    ? computeIsolatedMaskedParadigmReference(
        blockSize,
        Math.max(1, numSteps),
        deriveSigmaSeed(branch.crnSeed, 'SIGMA_VIEW4_A44_REF', blockSize, Math.max(1, numSteps)),
      )
    : null;

  // 6. Initialize frozen 5-pass WebGL2 builders + strictly `128x64` (`65,536 B`) `RG32F` atlas packer
  const atlasPacker = SigmaAtlasPacker.forView('formation');
  const solids = new SigmaSolidBufferBuilder();
  const lines = new SigmaLineBufferBuilder();
  const ribbons = new SigmaRibbonBufferBuilder();
  const sheets = new SigmaSheetBufferBuilder(atlasPacker);
  const flow = new SigmaFlatFlowBufferBuilder();
  const pickBoxes: PickBox[] = [];
  const pickMetaByPartId: Record<string, SigmaPickBoxMeta> = {};
  const landmarks: LandmarkAnchor[] = [];
  const calipers: DimensionCaliper[] = [];
  const activeCellGrids: ActiveSheetCellGrid[] = [];

  // 7. Pack strictly non-overlapping regions into the `128x64` `RG32F` atlas (`65,536 B <= 64 KiB`)
  const atlasStepIndices = computeAtlasStepIndices(stepCount);
  const atlasRows = atlasStepIndices.length;

  const activeElevValues = new Float32Array(atlasRows * blockSize);
  const trajProjAtlasValues = new Float32Array(atlasRows * blockSize);
  const stabEcAtlasValues = new Float32Array(atlasRows * blockSize);
  const pStarAtlasValues = new Float32Array(atlasRows * blockSize);

  for (let r = 0; r < atlasRows; r += 1) {
    const k = atlasStepIndices[r]!;
    for (let j = 0; j < blockSize; j += 1) {
      const srcIdx = k * blockSize + j;
      const dstIdx = r * blockSize + j;
      const projVal = measurements.trajProjGrid[srcIdx]!;
      const ecVal = measurements.stabilityGrid[srcIdx]!;
      trajProjAtlasValues[dstIdx] = projVal;
      stabEcAtlasValues[dstIdx] = ecVal;
      activeElevValues[dstIdx] = zAxisMode === 'trajectory' ? projVal : ecVal;
      pStarAtlasValues[dstIdx] = measurements.pStarGrid[srcIdx]!;
    }
  }

  const activeElevationSlice = atlasPacker.packScalarGrid(
    'formation_elevation_active',
    blockSize,
    atlasRows,
    activeElevValues,
    null,
    zAxisMode === 'trajectory' ? 0 : 1,
    {
      fixedScale: zAxisMode === 'trajectory' ? 1.0 / measurements.trajProjScale : 1.0,
    },
  );

  // Pack both trajectories explicitly for telemetry inspection & upload-key fidelity
  atlasPacker.packScalarGrid(
    'formation_traj_proj_q1',
    blockSize,
    atlasRows,
    trajProjAtlasValues,
    null,
    0,
    { fixedScale: 1.0 / measurements.trajProjScale },
  );

  atlasPacker.packScalarGrid(
    'formation_stability_ec_norm',
    blockSize,
    atlasRows,
    stabEcAtlasValues,
    null,
    1,
    { fixedScale: 1.0 },
  );

  const braidCols = blockSize * (braidSet.topK + 1);
  const braidAtlasValues = new Float32Array(atlasRows * braidCols);
  for (let r = 0; r < atlasRows; r += 1) {
    const k = atlasStepIndices[r]!;
    for (let j = 0; j < blockSize; j += 1) {
      const slotRibbons = braidSet.perSlot[j]!;
      for (let b = 0; b < slotRibbons.length; b += 1) {
        braidAtlasValues[r * braidCols + j * (braidSet.topK + 1) + b] =
          slotRibbons[b]!.stepProbs[k]!;
      }
    }
  }
  atlasPacker.packScalarGrid(
    'formation_braid_probs',
    braidCols,
    atlasRows,
    braidAtlasValues,
    null,
    1,
    { fixedScale: 1.0 },
  );

  atlasPacker.packScalarGrid(
    'formation_stabilization_pstar',
    blockSize,
    atlasRows,
    pStarAtlasValues,
    null,
    1,
    { fixedScale: 1.0 },
  );

  // Pack `A-45` lookahead perturbation deltas (`L' x 2`: Row 0 = Prob L1 delta, Row 1 = ||delta e_c||_2)
  const dragDeltaValues = new Float32Array(blockSize * 2);
  let maxDragDelta = 0.05;
  if (dragResult !== null) {
    for (let j = 0; j < blockSize; j += 1) {
      const dp = dragResult.summary.perSlotProbDelta[j]!;
      const de = dragResult.perSlotEmbedDelta[j]!;
      dragDeltaValues[j] = dp;
      dragDeltaValues[blockSize + j] = de;
      if (dp > maxDragDelta) maxDragDelta = dp;
      if (de > maxDragDelta) maxDragDelta = de;
    }
  }
  const dragDeltaSlice = atlasPacker.packScalarGrid(
    'formation_a45_drag_delta',
    blockSize,
    2,
    dragDeltaValues,
    null,
    1,
    { fixedScale: 1.0 / maxDragDelta },
  );

  // ==========================================================================
  // 8. ORTHONORMAL 3D SPACETIME FABRIC GEOMETRY (`X` = SLOTS, `Z` = STEPS, `Y` = MODE DATA)
  // ==========================================================================

  const xLeft = slotX(0, blockSize) - SLOT_LANE_HALF_W - 0.32;
  const xRight = slotX(blockSize - 1, blockSize) + SLOT_LANE_HALF_W + 0.32;
  const fabricWidth = xRight - xLeft;
  const fabricDepth = 2.0 * Z_HALF_SPAN;
  const fabricCenterX = 0.5 * (xLeft + xRight);

  // 8a. Left-Wing Live `RG32F` Active-Axis Matrix Sheet (100% unobstructed beside spacetime fabric,
  //     keeping pure `#F7F8FA` drafting paper under the `A-43` braids and reflecting true data swap!)
  const elevSheetW = 2.35;
  const elevSheetD = fabricDepth * 0.84;
  const elevSheetCx = xLeft - 0.85 - 0.5 * elevSheetW;
  const floorFrame = makeSheetFrame3D(
    [elevSheetCx, Y_FLOOR_SHEET + 0.04, 0.0],
    [elevSheetW, 0.04, elevSheetD],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: floorFrame,
    gridCols: blockSize,
    gridRows: atlasRows,
    sheetKind: SHEET_KIND_STANDARD,
    role: zAxisMode === 'trajectory' ? SHEET_ROLE_RESIDUAL : SHEET_ROLE_ACTIVATION,
    highlight:
      initialOpts.hoveredPartId === SIGMA_FORMATION_PART_IDS.floorElevationSheet
        ? SHEET_HL_ACTIVE
        : SHEET_HL_NORMAL,
    slice: activeElevationSlice,
  });
  lines.pushBoxFrameXZ(
    elevSheetCx - 0.5 * elevSheetW - 0.08,
    -0.5 * elevSheetD - 0.08,
    elevSheetCx + 0.5 * elevSheetW + 0.08,
    0.5 * elevSheetD + 0.08,
    Y_FLOOR_SHEET + 0.02,
    0.95,
    LINE_STYLE_GUIDE,
    0.45,
  );

  const floorColLabels = Array.from({ length: blockSize }, (_, j) => `s${j}`);
  const floorRowLabels = atlasStepIndices.map((k) => `k${k}`);
  const floorGrid: ActiveSheetCellGrid = {
    originWorld: [floorFrame.center[0], floorFrame.center[1] + 0.025, floorFrame.center[2]],
    extent: floorFrame.extent,
    axisU: floorFrame.axisU,
    axisN: floorFrame.axisN,
    cols: blockSize,
    rows: atlasRows,
    values: activeElevValues,
    colLabels: floorColLabels,
    rowLabels: floorRowLabels,
    suppressColHeaders: true,
    colDimLabel: 'Slot j',
    rowDimLabel: 'Step k',
    format: zAxisMode === 'trajectory' ? 'signed' : 'prob',
  };
  activeCellGrids.push(floorGrid);

  const floorFields = encodeSigmaPickMetadata({
    viewId: 'formation',
    role: 'formation_track',
    partId: SIGMA_FORMATION_PART_IDS.floorElevationSheet,
    gridCols: blockSize,
    gridRows: atlasRows,
    tensorKey: zAxisMode === 'trajectory' ? 'q1_dot_z_t' : 'norm_e_c',
    weightHash: weights.weightHash,
    trajectorySource: traj.source,
    extraTags: {
      zAxisMode,
      ...(traj.zeroScGuaranteed ? { zeroScGuaranteed: true } : {}),
    },
  });
  pickBoxes.push(packSigmaPickBoxFromFrame(floorFrame, floorFields));
  pickMetaByPartId[SIGMA_FORMATION_PART_IDS.floorElevationSheet] = Object.freeze({
    partId: SIGMA_FORMATION_PART_IDS.floorElevationSheet,
    viewId: 'formation',
    role: 'formation_track',
    layerIndex: null,
    slotIndex: null,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: null,
    semanticTag: floorFields.semanticTag ?? '',
    title:
      zAxisMode === 'trajectory'
        ? 'Spacetime Floor · Linear q_1^T z_t Projection'
        : 'Spacetime Floor · Embedding Concentration ||e_c||_2',
    summary:
      zAxisMode === 'trajectory'
        ? 'Live RG32F heatmap of linear 1D orthonormal projection q_1^T z_t across all slots and steps (zero splines).'
        : 'Live RG32F heatmap of nonlinear embedding concentration ||e_c||_2 in [0, 1] after true Y/Z data-buffer swap (camera locked).',
    badge:
      traj.source === 'AnalyticPosterior'
        ? SIGMA_A77_QUARANTINE_PLAQUE
        : SIGMA_PIECEWISE_LINEAR_PLAQUE,
    metrics: Object.freeze([
      Object.freeze({
        label: 'Vertical Axis',
        value: zAxisMode === 'trajectory' ? 'q_1^T z_t (Linear)' : '||e_c||_2 in [0, 1]',
      }),
      Object.freeze({
        label: 'Swap Mechanism',
        value: 'True Data-Buffer Swap (0 Camera Rotation)',
      }),
      Object.freeze({
        label: 'Grid',
        value: `${blockSize} slots x ${stepCount} eval steps`,
      }),
    ]),
    cellGrid: floorGrid,
    popover: {
      world: [elevSheetCx, Y_FLOOR_SHEET + 0.12, 0.0] as Vec3,
      tensorLabel: zAxisMode === 'trajectory' ? 'q_1^T z_t' : '||e_c||_2',
      coordLabel: `[step 0..${numSteps}, slot 0..${blockSize - 1}]`,
      equation: zAxisMode === 'trajectory' ? 'y = q_1^T z_t' : 'y = ||p @ E_tilde||_2',
      valueText:
        zAxisMode === 'trajectory'
          ? `scale +/-${formatSigmaFixed(measurements.trajProjScale, 2)}`
          : '[0.000, 1.000]',
    },
  });

  // 8b. Architectural Orthonormal Drafting Frame & Reference Elevation Planes
  const frameStyle = traj.source === 'AnalyticPosterior' ? LINE_STYLE_BF16_GOLD : LINE_STYLE_GUIDE;
  lines.pushBoxFrameXZ(xLeft - 0.14, -Z_HALF_SPAN - 0.18, xRight + 0.14, Z_HALF_SPAN + 0.18, Y_FLOOR_SHEET, 1.2, frameStyle, 0.55);

  if (traj.source === 'AnalyticPosterior') {
    // Distinct quarantine dashed perimeter border when A-77 AnalyticPosterior is active
    lines.pushDashedFrameXZ(
      xLeft - 0.34,
      -Z_HALF_SPAN - 0.38,
      xRight + 0.34,
      Z_HALF_SPAN + 0.38,
      Y_FLOOR_SHEET + 0.02,
      LINE_STYLE_ACTIVE,
      0.72,
      0.28,
      0.16,
      1.5,
    );
  }

  // Vertical corner stanchions framing the [Y_TRACK_FLOOR, Y_TRACK_CEIL] measurement volume
  const cornersXZ: readonly (readonly [number, number])[] = [
    [xLeft - 0.14, -Z_HALF_SPAN - 0.18],
    [xRight + 0.14, -Z_HALF_SPAN - 0.18],
    [xLeft - 0.14, Z_HALF_SPAN + 0.18],
    [xRight + 0.14, Z_HALF_SPAN + 0.18],
  ];
  for (let c = 0; c < cornersXZ.length; c += 1) {
    const [cx, cz] = cornersXZ[c]!;
    lines.pushSegment([cx, Y_FLOOR_SHEET, cz], [cx, Y_TRACK_CEIL, cz], 0.9, LINE_STYLE_GUIDE, 0.32);
  }

  // Horizontal elevation reference planes tailored to active `zAxisMode`
  if (zAxisMode === 'trajectory') {
    // Zero-plane `q_1^T z_t = 0` wireframe grid at Y_TRACK_MID
    lines.pushDashedFrameXZ(
      xLeft,
      -Z_HALF_SPAN,
      xRight,
      Z_HALF_SPAN,
      Y_TRACK_MID,
      LINE_STYLE_GUIDE,
      0.42,
      0.24,
      0.18,
      0.95,
    );
    lines.pushBoxFrameXZ(xLeft, -Z_HALF_SPAN, xRight, Z_HALF_SPAN, Y_TRACK_CEIL, 0.7, LINE_STYLE_GUIDE, 0.18);
  } else {
    // Concentration reference planes at `||e_c||_2 = 0.0`, `0.5`, and `1.0` (`S^15` ceiling)
    lines.pushBoxFrameXZ(xLeft, -Z_HALF_SPAN, xRight, Z_HALF_SPAN, Y_TRACK_FLOOR, 0.85, LINE_STYLE_GUIDE, 0.34);
    lines.pushDashedFrameXZ(
      xLeft,
      -Z_HALF_SPAN,
      xRight,
      Z_HALF_SPAN,
      Y_TRACK_MID,
      LINE_STYLE_GUIDE,
      0.42,
      0.22,
      0.18,
      0.9,
    );
    lines.pushBoxFrameXZ(xLeft, -Z_HALF_SPAN, xRight, Z_HALF_SPAN, Y_TRACK_CEIL, 1.15, LINE_STYLE_ACTIVE, 0.44);
  }

  // Subtle step-depth cross-rulers along the braid floor for crisp time-axis reading
  for (let k = 0; k < stepCount; k += 1) {
    const zk = stepZ(k, stepCount);
    const isEnd = k === 0 || k === stepCount - 1;
    lines.pushSegment(
      [xLeft, Y_BRAID_DECK - 0.015, zk],
      [xRight, Y_BRAID_DECK - 0.015, zk],
      isEnd ? 1.05 : 0.65,
      LINE_STYLE_GUIDE,
      isEnd ? 0.38 : 0.18,
    );
  }

  // Helper mapping active `zAxisMode` measurement linearly into world elevation `Y`
  const elevationY = (slotIdx: number, stepIdx: number): number => {
    const idx = stepIdx * blockSize + slotIdx;
    if (zAxisMode === 'trajectory') {
      const projVal = measurements.trajProjGrid[idx]!;
      return Y_TRACK_MID + (projVal / measurements.trajProjScale) * (0.46 * Y_TRACK_RANGE);
    }
    const ecNorm = clamp(measurements.stabilityGrid[idx]!, 0.0, 1.0);
    return Y_TRACK_FLOOR + ecNorm * Y_TRACK_RANGE;
  };

  // ==========================================================================
  // 9. PER-SLOT `A-43` NON-FREEZING BRAIDS, PIECEWISE-LINEAR / `U3` JUMP-STEM TRACKS,
  //    POST-HOC `0.9` STABILIZATION MARKERS & `A-45` DRAG HANDLES
  // ==========================================================================

  const trackPointsBySlot: Vec3[][] = [];

  for (let j = 0; j < blockSize; j += 1) {
    const xj = slotX(j, blockSize);
    const isCommitted = j < commitStrideS;
    const stabEntry = stabilization[j]!;
    const slotRibbons = braidSet.perSlot[j]!;
    const laneOpacityScale = isCommitted ? 1.0 : 0.72;
    const isDraggedSlot = dragResult !== null && dragResult.summary.draggedSlotIndex === j;

    // ------------------------------------------------------------------------
    // 9a. `A-43` Non-Freezing Posterior Hypothesis Braids (`FlatFlowRibbonsPass`)
    //     Partitioned side-by-side within `[xj - SLOT_LANE_HALF_W, xj + SLOT_LANE_HALF_W]`
    //     so `sum_{k<=K} w_k + w_other === 2 * SLOT_LANE_HALF_W` with ZERO z-fighting!
    // ------------------------------------------------------------------------
    const laneLeft = xj - SLOT_LANE_HALF_W;
    const laneWidth = 2.0 * SLOT_LANE_HALF_W;

    if (stepCount >= 2) {
      for (let k = 0; k < stepCount - 1; k += 1) {
        const z0 = stepZ(k, stepCount);
        const z1 = stepZ(k + 1, stepCount);
        let acc0 = 0.0;
        let acc1 = 0.0;

        for (let b = 0; b < slotRibbons.length; b += 1) {
          const rib = slotRibbons[b]!;
          const p0 = rib.stepProbs[k]!;
          const p1 = rib.stepProbs[k + 1]!;
          const x0L = laneLeft + acc0 * laneWidth;
          const x0R = laneLeft + Math.min(1.0, acc0 + p0) * laneWidth;
          const x1L = laneLeft + acc1 * laneWidth;
          const x1R = laneLeft + Math.min(1.0, acc1 + p1) * laneWidth;
          acc0 += p0;
          acc1 += p1;

          const baseColor = rib.isOtherMassRibbon
            ? BRAID_OTHER_COLOR
            : (BRAID_TOP_K_COLORS[b] ?? BRAID_OTHER_COLOR);
          const color = withSigmaAlpha(baseColor, baseColor.a * laneOpacityScale);

          // Skip strictly zero-area slivers while preserving full mass sum across positive ribbons
          if (Math.abs(x0R - x0L) + Math.abs(x1R - x1L) > 1e-4) {
            flow.pushQuad3D(
              [x0L, Y_BRAID_DECK, z0],
              [x0R, Y_BRAID_DECK, z0],
              [x1R, Y_BRAID_DECK, z1],
              [x1L, Y_BRAID_DECK, z1],
              color,
              0,
            );
          }
        }
      }
    } else {
      // Single-step safeguard (`stepCount === 1`)
      const z0 = -0.35;
      const z1 = 0.35;
      let acc = 0.0;
      for (let b = 0; b < slotRibbons.length; b += 1) {
        const rib = slotRibbons[b]!;
        const p0 = rib.stepProbs[0]!;
        const xL = laneLeft + acc * laneWidth;
        const xR = laneLeft + Math.min(1.0, acc + p0) * laneWidth;
        acc += p0;
        const baseColor = rib.isOtherMassRibbon
          ? BRAID_OTHER_COLOR
          : (BRAID_TOP_K_COLORS[b] ?? BRAID_OTHER_COLOR);
        flow.pushQuad3D(
          [xL, Y_BRAID_DECK, z0],
          [xR, Y_BRAID_DECK, z0],
          [xR, Y_BRAID_DECK, z1],
          [xL, Y_BRAID_DECK, z1],
          withSigmaAlpha(baseColor, baseColor.a * laneOpacityScale),
          0,
        );
      }
    }

    // Crisp hairline border framing slot j's braid lane
    lines.pushBoxFrameXZ(
      laneLeft,
      -Z_HALF_SPAN,
      laneLeft + laneWidth,
      Z_HALF_SPAN,
      Y_BRAID_DECK + 0.004,
      isCommitted ? 0.85 : 0.65,
      isCommitted ? LINE_STYLE_NEUTRAL : LINE_STYLE_GUIDE,
      isCommitted ? 0.34 : 0.24,
    );

    // PickBox for slot j's `A-43` braid ribbon lane (`y in [0.10, 0.18]`, zero overlap with tracks!)
    const braidPartId = SIGMA_FORMATION_PART_IDS.slotBraid(j);
    const braidMetrics: SigmaPickMetric[] = [];
    for (let b = 0; b < slotRibbons.length; b += 1) {
      const rib = slotRibbons[b]!;
      const pStart = rib.stepProbs[0]!;
      const pEnd = rib.stepProbs[stepCount - 1]!;
      braidMetrics.push(
        Object.freeze({
          label: rib.isOtherMassRibbon ? 'Other (Residual)' : `Top-${rib.rank} "${rib.tokenText}"`,
          value: `k0 ${formatSigmaFixed(pStart, 3)} -> k${numSteps} ${formatSigmaFixed(pEnd, 3)}`,
        }),
      );
    }
    braidMetrics.push(
      Object.freeze({
        label: 'Mass Sum Conservation',
        value: `1.000000 (err ${formatSigmaFixed(braidSet.maxMassConservationError, 6)})`,
      }),
    );

    const braidFields = encodeSigmaPickMetadata({
      viewId: 'formation',
      role: 'braid_ribbon',
      partId: braidPartId,
      slotIndex: j,
      streamBranch: 'C',
      tokenIndex: stabEntry.terminalTokenId,
      weightHash: weights.weightHash,
      trajectorySource: traj.source,
      extraTags: {
        committed: isCommitted,
        topK: braidSet.topK,
        midWindowFrozen: 0,
      },
    });
    pickBoxes.push(
      packSigmaPickBoxFromAabb(
        xj,
        Y_BRAID_DECK,
        0.0,
        laneWidth,
        0.08,
        fabricDepth,
        braidFields,
      ),
    );
    pickMetaByPartId[braidPartId] = Object.freeze({
      partId: braidPartId,
      viewId: 'formation',
      role: 'braid_ribbon',
      layerIndex: null,
      slotIndex: j,
      streamBranch: 'C',
      tokenIndex: stabEntry.terminalTokenId,
      stepIndex: null,
      semanticTag: braidFields.semanticTag ?? '',
      title: `Slot ${j} · A-43 Non-Freezing Posterior Braid`,
      summary: `Continuous Top-${braidSet.topK} + Other mass-conserving hypothesis braid for ${isCommitted ? 'committed prefix' : 'sacrificial lookahead'} slot ${j} (zero mid-window freezing).`,
      badge: isCommitted ? `COMMITTED PREFIX (0..${commitStrideS - 1})` : `DOOMED LOOKAHEAD (${commitStrideS}..${blockSize - 1})`,
      metrics: Object.freeze(braidMetrics),
    });

    // ------------------------------------------------------------------------
    // 9b. Elevated 3D Spacetime Trajectory Track (`piecewise_linear` vs `jump_stems`)
    //     STRICTLY ZERO CUBIC SPLINES!
    // ------------------------------------------------------------------------
    const pts: Vec3[] = new Array<Vec3>(stepCount);
    let trackMinY = Y_TRACK_CEIL;
    let trackMaxY = Y_TRACK_FLOOR;

    for (let k = 0; k < stepCount; k += 1) {
      const yk = elevationY(j, k);
      const zk = stepZ(k, stepCount);
      pts[k] = [xj, yk, zk];
      if (yk < trackMinY) trackMinY = yk;
      if (yk > trackMaxY) trackMaxY = yk;
    }
    trackPointsBySlot.push(pts);

    const isHoveredTrack = initialOpts.hoveredPartId === SIGMA_FORMATION_PART_IDS.slotTrack(j);
    const trackStyle = isDraggedSlot
      ? LINE_STYLE_ACTIVE
      : isCommitted
        ? zAxisMode === 'stability'
          ? LINE_STYLE_BF16_GOLD
          : LINE_STYLE_ACTIVE
        : LINE_STYLE_NEUTRAL;
    const trackWidth = isHoveredTrack || isDraggedSlot ? 2.6 : isCommitted ? 2.1 : 1.45;
    const trackAlpha = isCommitted ? 0.92 : 0.68;

    if (renderingGeometry === 'jump_stems') {
      // `U3_phased_dmd`: bold vertical jump stems + discrete dashed phase-transition chords
      for (let k = 0; k < stepCount; k += 1) {
        const pt = pts[k]!;
        lines.pushSegment(
          [xj, Y_BRAID_DECK + 0.02, pt[2]],
          pt,
          isCommitted ? 2.0 : 1.35,
          trackStyle,
          trackAlpha,
        );
        if (k < stepCount - 1) {
          lines.pushDashedSegment(
            pt,
            pts[k + 1]!,
            0.18,
            0.14,
            isCommitted ? 1.25 : 0.95,
            LINE_STYLE_GUIDE,
            isCommitted ? 0.62 : 0.42,
          );
        }
      }
    } else {
      // `U1_ddpm` / `U2_ddim`: strictly piecewise-linear polyline segments + faint vertical depth ticks
      lines.pushPolyline3D(pts, trackWidth, trackStyle, trackAlpha, false);
      for (let k = 0; k < stepCount; k += 1) {
        const pt = pts[k]!;
        if (k === 0 || k === stepCount - 1 || k === stabEntry.stabilizationStep) {
          lines.pushSegment(
            [xj, Y_BRAID_DECK + 0.02, pt[2]],
            pt,
            0.75,
            LINE_STYLE_GUIDE,
            0.30,
          );
        }
      }
    }

    // Step vertex node solids along slot j's track
    const nodeFamily = isDraggedSlot
      ? CELL_MOE_AMBER
      : isCommitted
        ? zAxisMode === 'stability'
          ? CELL_ACTIVATION_GREEN
          : CELL_WEIGHT_BLUE
        : CELL_EMBED_SLATE;
    for (let k = 0; k < stepCount; k += 1) {
      const pt = pts[k]!;
      const isStabPin = stabEntry.stabilizationStep === k;
      const isTerminal = k === stepCount - 1;
      const nodeSize = isStabPin ? 0.17 : isTerminal ? 0.14 : renderingGeometry === 'jump_stems' ? 0.13 : 0.085;
      solids.push({
        cx: pt[0],
        cy: pt[1],
        cz: pt[2],
        ex: nodeSize,
        ey: nodeSize,
        ez: nodeSize,
        cellFamily: isStabPin ? CELL_ACTIVATION_GREEN : nodeFamily,
        bayId: j,
        highlight: isStabPin || isDraggedSlot ? 1 : isHoveredTrack ? 1 : 0,
      });
    }

    // Track PickBox (`ex = 0.30`, tight vertical span strictly above braid deck & below drag handle!)
    const trackPartId = SIGMA_FORMATION_PART_IDS.slotTrack(j);
    const trackSpanY = Math.max(0.28, trackMaxY - trackMinY + 0.18);
    const trackCenterY = Math.max(Y_TRACK_FLOOR - 0.12, 0.5 * (trackMinY + trackMaxY));
    const termProjVal = measurements.trajProjGrid[(stepCount - 1) * blockSize + j]!;
    const termEcNorm = measurements.stabilityGrid[(stepCount - 1) * blockSize + j]!;
    const trackFields = encodeSigmaPickMetadata({
      viewId: 'formation',
      role: 'formation_track',
      partId: trackPartId,
      slotIndex: j,
      streamBranch: 'C',
      tokenIndex: stabEntry.terminalTokenId,
      stepIndex: stabEntry.stabilizationStep,
      weightHash: weights.weightHash,
      trajectorySource: traj.source,
      extraTags: {
        zAxisMode,
        geometry: renderingGeometry,
        committed: isCommitted,
      },
    });
    pickBoxes.push(
      packSigmaPickBoxFromAabb(
        xj,
        trackCenterY,
        0.0,
        0.30,
        trackSpanY,
        fabricDepth,
        trackFields,
      ),
    );
    pickMetaByPartId[trackPartId] = Object.freeze({
      partId: trackPartId,
      viewId: 'formation',
      role: 'formation_track',
      layerIndex: null,
      slotIndex: j,
      streamBranch: 'C',
      tokenIndex: stabEntry.terminalTokenId,
      stepIndex: stabEntry.stabilizationStep,
      semanticTag: trackFields.semanticTag ?? '',
      title: `Slot ${j} · "${stabEntry.terminalTokenText}" (${zAxisMode === 'trajectory' ? 'q_1^T z_t' : '||e_c||_2'})`,
      summary: `${renderingGeometry === 'jump_stems' ? 'Discrete U3 Phased DMD jump stems' : 'Piecewise-linear trajectory segments'} (zero cubic splines) for ${isCommitted ? 'committed prefix' : 'doomed lookahead'} slot ${j}.`,
      badge: stabEntry.neverStabilized
        ? SIGMA_STABILIZATION_NEVER_BADGE
        : `Rank #${stabEntry.competitionRank} @ step ${stabEntry.stabilizationStep}`,
      metrics: Object.freeze([
        Object.freeze({
          label: 'Terminal Token',
          value: `"${stabEntry.terminalTokenText}" (id ${stabEntry.terminalTokenId})`,
        }),
        Object.freeze({
          label: 'Terminal p(v*)',
          value: formatSigmaFixed(stabEntry.terminalProb, 4),
        }),
        Object.freeze({
          label: 'Final q_1^T z_t',
          value: formatSigmaSigned(termProjVal, 3),
        }),
        Object.freeze({
          label: 'Final ||e_c||_2',
          value: `${formatSigmaFixed(termEcNorm, 4)} in [0, 1]`,
        }),
        Object.freeze({
          label: 'Post-Hoc p>=0.9',
          value: stabEntry.neverStabilized
            ? SIGMA_STABILIZATION_NEVER_BADGE
            : `Rank #${stabEntry.competitionRank} (k*=${stabEntry.stabilizationStep})`,
        }),
      ]),
    });

    // ------------------------------------------------------------------------
    // 9c. Post-Hoc `0.9` Stabilization Terminal Plinth (Front Apron `z = Z_STAB_APRON`)
    // ------------------------------------------------------------------------
    const stabPlinthH = stabEntry.neverStabilized ? 0.14 : 0.24;
    const stabPlinthY = 0.04 + 0.5 * stabPlinthH;
    solids.push({
      cx: xj,
      cy: stabPlinthY,
      cz: Z_STAB_APRON,
      ex: 0.68,
      ey: stabPlinthH,
      ez: 0.34,
      cellFamily: stabEntry.neverStabilized
        ? isCommitted
          ? CELL_MOE_AMBER
          : CELL_NEUTRAL
        : isCommitted
          ? CELL_ACTIVATION_GREEN
          : CELL_SSM_CYAN,
      bayId: j,
      highlight: initialOpts.hoveredPartId === SIGMA_FORMATION_PART_IDS.slotStabilization(j) ? 1 : 0,
    });
    if (stabEntry.neverStabilized) {
      // Open wireframe cap clearly indicating `NEVER >= 0.9`
      lines.pushBoxFrame(
        [xj, stabPlinthY + 0.12, Z_STAB_APRON],
        [0.70, 0.12, 0.36],
        1.1,
        LINE_STYLE_BF16_GOLD,
        0.72,
      );
    }

    const stabPartId = SIGMA_FORMATION_PART_IDS.slotStabilization(j);
    const stabFields = encodeSigmaPickMetadata({
      viewId: 'formation',
      role: 'formation_track',
      partId: stabPartId,
      slotIndex: j,
      streamBranch: 'C',
      tokenIndex: stabEntry.terminalTokenId,
      stepIndex: stabEntry.stabilizationStep,
      weightHash: weights.weightHash,
      trajectorySource: traj.source,
      extraTags: {
        stabilized: !stabEntry.neverStabilized,
        rank: stabEntry.competitionRank ?? 'none',
      },
    });
    pickBoxes.push(
      packSigmaPickBoxFromAabb(
        xj,
        0.18,
        Z_STAB_APRON,
        0.72,
        0.28,
        0.38,
        stabFields,
      ),
    );
    pickMetaByPartId[stabPartId] = Object.freeze({
      partId: stabPartId,
      viewId: 'formation',
      role: 'formation_track',
      layerIndex: null,
      slotIndex: j,
      streamBranch: 'C',
      tokenIndex: stabEntry.terminalTokenId,
      stepIndex: stabEntry.stabilizationStep,
      semanticTag: stabFields.semanticTag ?? '',
      title: `Slot ${j} · Post-Hoc 0.9 Stabilization`,
      summary: stabEntry.neverStabilized
        ? `Slot ${j} ("${stabEntry.terminalTokenText}") finished at p=${formatSigmaFixed(stabEntry.terminalProb, 3)} < 0.9 and is marked ${SIGMA_STABILIZATION_NEVER_BADGE} (zero fabricated rank).`
        : `Slot ${j} ("${stabEntry.terminalTokenText}") reached retrospective p >= 0.9 at step k*=${stabEntry.stabilizationStep} with competition rank #${stabEntry.competitionRank} (zero mid-window freezing).`,
      badge: stabEntry.neverStabilized
        ? SIGMA_STABILIZATION_NEVER_BADGE
        : `RANK #${stabEntry.competitionRank} (k*=${stabEntry.stabilizationStep})`,
      metrics: Object.freeze([
        Object.freeze({
          label: 'Criterion',
          value: 'Post-hoc p_{k\',j}(v*) >= 0.9 (arxiv.tex:3439)',
        }),
        Object.freeze({
          label: 'Competition Rank',
          value:
            stabEntry.competitionRank !== null
              ? `#${stabEntry.competitionRank}`
              : SIGMA_STABILIZATION_NEVER_BADGE,
        }),
        Object.freeze({
          label: 'Terminal Prob',
          value: formatSigmaFixed(stabEntry.terminalProb, 4),
        }),
      ]),
    });

    // ------------------------------------------------------------------------
    // 9d. Interactive `A-45` Lookahead Drag Handle (Floating cleanly at `Y_DRAG_HANDLE`)
    //     Unobstructed AABB for crisp 3D raycast picking; prominently accented on `j >= S`.
    // ------------------------------------------------------------------------
    const dragAnchorPt = pts[dragStepIndex]!;
    const handlePos: Vec3 = [xj, Y_DRAG_HANDLE, dragAnchorPt[2]];
    lines.pushDashedSegment(
      dragAnchorPt,
      handlePos,
      0.10,
      0.08,
      isDraggedSlot ? 1.8 : !isCommitted ? 1.25 : 0.85,
      isDraggedSlot ? LINE_STYLE_ACTIVE : !isCommitted ? LINE_STYLE_BF16_GOLD : LINE_STYLE_GUIDE,
      isDraggedSlot ? 0.95 : !isCommitted ? 0.72 : 0.40,
    );

    const handleSize = isDraggedSlot ? 0.28 : !isCommitted ? 0.22 : 0.16;
    solids.push({
      cx: handlePos[0],
      cy: handlePos[1],
      cz: handlePos[2],
      ex: handleSize,
      ey: handleSize,
      ez: handleSize,
      cellFamily: isDraggedSlot
        ? CELL_MOE_AMBER
        : !isCommitted
          ? CELL_MOE_AMBER
          : CELL_WEIGHT_BLUE,
      bayId: j,
      highlight:
        isDraggedSlot || initialOpts.hoveredPartId === SIGMA_FORMATION_PART_IDS.slotDragHandle(j)
          ? 1
          : 0,
    });

    const handlePartId = SIGMA_FORMATION_PART_IDS.slotDragHandle(j);
    const handleFields = encodeSigmaPickMetadata({
      viewId: 'formation',
      role: 'formation_track',
      partId: handlePartId,
      slotIndex: j,
      streamBranch: 'C',
      stepIndex: dragStepIndex,
      weightHash: weights.weightHash,
      trajectorySource: traj.source,
      extraTags: {
        draggable: true,
        doomedLookahead: !isCommitted,
        activeDrag: isDraggedSlot,
      },
    });
    pickBoxes.push(
      packSigmaPickBoxFromAabb(
        handlePos[0],
        handlePos[1],
        handlePos[2],
        0.36,
        0.34,
        0.36,
        handleFields,
      ),
    );
    pickMetaByPartId[handlePartId] = Object.freeze({
      partId: handlePartId,
      viewId: 'formation',
      role: 'formation_track',
      layerIndex: null,
      slotIndex: j,
      streamBranch: 'C',
      tokenIndex: stabEntry.terminalTokenId,
      stepIndex: dragStepIndex,
      semanticTag: handleFields.semanticTag ?? '',
      title: !isCommitted
        ? `Slot ${j} · A-45 Doomed Lookahead Drag Handle`
        : `Slot ${j} · Prefix Perturbation Handle`,
      summary: !isCommitted
        ? `Sacrificial lookahead slot ${j} (>= S=${commitStrideS}) is discarded at commit, yet dragging its latent z_t visibly perturbs committed prefix slots 0..${commitStrideS - 1} via coupled attention.`
        : `Committed prefix slot ${j} (< S=${commitStrideS}) perturbation handle at step k=${dragStepIndex}.`,
      badge: !isCommitted ? 'A-45 DOOMED LOOKAHEAD DRAG' : 'COMMITTED PREFIX SLOT',
      metrics: Object.freeze([
        Object.freeze({
          label: 'Role',
          value: !isCommitted ? `Doomed Lookahead (i*=${j} >= S=${commitStrideS})` : `Committed Prefix (j=${j} < S=${commitStrideS})`,
        }),
        Object.freeze({
          label: 'Drag Step',
          value: `k = ${dragStepIndex} (gamma = ${formatSigmaSigned(evalSteps[dragStepIndex]!.gamma, 2)})`,
        }),
        ...(dragResult !== null
          ? [
              Object.freeze({
                label: 'Slot L1 dP',
                value: formatSigmaFixed(dragResult.summary.perSlotProbDelta[j]!, 4),
              }),
              Object.freeze({
                label: 'Slot ||d e_c||_2',
                value: formatSigmaFixed(dragResult.perSlotEmbedDelta[j]!, 4),
              }),
            ]
          : []),
      ]),
    });
  }

  // ==========================================================================
  // 10. COMMIT-STRIDE GUILLOTINE (`S <= L'`) & `A-45` COUPLED PERTURBATION ARCS
  // ==========================================================================

  const isSplitGuillotine = commitStrideS < blockSize;
  const xGuillotine = isSplitGuillotine
    ? 0.5 * (slotX(commitStrideS - 1, blockSize) + slotX(commitStrideS, blockSize))
    : slotX(blockSize - 1, blockSize) + 0.5 * SLOT_PITCH;
  const guillZ0 = -Z_HALF_SPAN - 0.30;
  const guillZ1 = Z_HALF_SPAN + 0.30;
  const guillY0 = Y_FLOOR_SHEET + 0.04;
  const guillY1 = Y_TRACK_CEIL + 0.44;
  const guillColor = withSigmaAlpha(
    isSplitGuillotine ? SIGMA_COLORS.stream2Oxide : SIGMA_COLORS.emeraldSelfCond,
    isSplitGuillotine ? 0.16 : 0.10,
  );

  // Subdivide the translucent Guillotine blade into a 4x2 quad grid so back-to-front sorting
  // cleanly interleaves foreground vs. background tracks across any orbit azimuth!
  const guillDepthSegs = 4;
  const guillHeightSegs = 2;
  for (let iz = 0; iz < guillDepthSegs; iz += 1) {
    const za = guillZ0 + (iz / guillDepthSegs) * (guillZ1 - guillZ0);
    const zb = guillZ0 + ((iz + 1) / guillDepthSegs) * (guillZ1 - guillZ0);
    for (let iy = 0; iy < guillHeightSegs; iy += 1) {
      const ya = guillY0 + (iy / guillHeightSegs) * (guillY1 - guillY0);
      const yb = guillY0 + ((iy + 1) / guillHeightSegs) * (guillY1 - guillY0);
      flow.pushQuad3D(
        [xGuillotine, ya, za],
        [xGuillotine, ya, zb],
        [xGuillotine, yb, zb],
        [xGuillotine, yb, za],
        guillColor,
        1,
      );
    }
  }

  // Crisp perimeter frame + solid top blade rail
  const guillLineStyle = isSplitGuillotine ? LINE_STYLE_ACTIVE : LINE_STYLE_BF16_GOLD;
  lines.pushSegment([xGuillotine, guillY0, guillZ0], [xGuillotine, guillY0, guillZ1], 2.0, guillLineStyle, 0.88);
  lines.pushSegment([xGuillotine, guillY1, guillZ0], [xGuillotine, guillY1, guillZ1], 2.2, guillLineStyle, 0.92);
  lines.pushSegment([xGuillotine, guillY0, guillZ0], [xGuillotine, guillY1, guillZ0], 2.0, guillLineStyle, 0.88);
  lines.pushSegment([xGuillotine, guillY0, guillZ1], [xGuillotine, guillY1, guillZ1], 2.0, guillLineStyle, 0.88);

  solids.push({
    cx: xGuillotine,
    cy: guillY1 + 0.04,
    cz: 0.0,
    ex: 0.10,
    ey: 0.08,
    ez: guillZ1 - guillZ0,
    cellFamily: isSplitGuillotine ? CELL_MOE_AMBER : CELL_ACTIVATION_GREEN,
    bayId: commitStrideS,
    highlight: initialOpts.hoveredPartId === SIGMA_FORMATION_PART_IDS.guillotine ? 1 : 0,
  });

  // Directional commit vs. discard arrows atop the front edge of the Guillotine
  ribbons.push({
    cx: xGuillotine - 0.55,
    cy: guillY1 + 0.04,
    cz: guillZ1 - 0.12,
    ex: 0.65,
    ey: 0.06,
    ez: 0.16,
    kind: RIBBON_KIND_ARROW_NEG_X,
    colorId: RIBBON_COLOR_EMERALD,
    alpha: 0.72,
  });
  if (isSplitGuillotine) {
    ribbons.push({
      cx: xGuillotine + 0.55,
      cy: guillY1 + 0.04,
      cz: guillZ1 - 0.12,
      ex: 0.65,
      ey: 0.06,
      ez: 0.16,
      kind: RIBBON_KIND_ARROW_POS_X,
      colorId: RIBBON_COLOR_AMBER,
      alpha: 0.68,
    });
  }

  const guillFields = encodeSigmaPickMetadata({
    viewId: 'formation',
    role: 'stride_guillotine',
    partId: SIGMA_FORMATION_PART_IDS.guillotine,
    slotIndex: commitStrideS,
    streamBranch: 'C',
    weightHash: weights.weightHash,
    trajectorySource: traj.source,
    extraTags: {
      strideS: commitStrideS,
      blockSize,
      discarded: discardedLookaheadCount,
    },
  });
  pickBoxes.push(
    packSigmaPickBoxFromAabb(
      xGuillotine,
      0.5 * (guillY0 + guillY1),
      0.0,
      0.14,
      guillY1 - guillY0,
      guillZ1 - guillZ0,
      guillFields,
    ),
  );
  pickMetaByPartId[SIGMA_FORMATION_PART_IDS.guillotine] = Object.freeze({
    partId: SIGMA_FORMATION_PART_IDS.guillotine,
    viewId: 'formation',
    role: 'stride_guillotine',
    layerIndex: null,
    slotIndex: commitStrideS,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: null,
    semanticTag: guillFields.semanticTag ?? '',
    title: isSplitGuillotine
      ? `Commit-Stride Guillotine (S = ${commitStrideS} < L' = ${blockSize})`
      : `Full-Block Commit Gate (S = L' = ${blockSize})`,
    summary: isSplitGuillotine
      ? `Commits leading slots 0..${commitStrideS - 1} through the 17-bit discrete Return Valve and discards & re-noises sacrificial lookahead slots ${commitStrideS}..${blockSize - 1}.`
      : `Commits all ${blockSize} slots in the block (zero discarded lookahead slots).`,
    badge: `TRUE NFE/TOK ${formatSigmaFixed(trueNfePerToken, 2)} (NOM ${formatSigmaFixed(nominalNfePerToken, 2)})`,
    metrics: Object.freeze([
      Object.freeze({
        label: 'Commit Stride S',
        value: `${commitStrideS} / ${blockSize}`,
      }),
      Object.freeze({
        label: 'Committed / Discarded',
        value: `${committedSlotCount} commit · ${discardedLookaheadCount} lookahead`,
      }),
      Object.freeze({
        label: 'True NFE / token',
        value: `(${numSteps}+1)/${commitStrideS} = ${formatSigmaFixed(trueNfePerToken, 3)}`,
      }),
      Object.freeze({
        label: 'Nominal NFE / token',
        value: `${traj.nominalPassCount}/${commitStrideS} = ${formatSigmaFixed(nominalNfePerToken, 3)}`,
      }),
    ]),
  });

  // 10b. `A-45` Live Delta Readout Sheet (Front Margin `z = Z_DELTA_SHEET`) + Coupled Bridges
  const deltaFrame = makeSheetFrame3D(
    [fabricCenterX, 0.06, Z_DELTA_SHEET],
    [fabricWidth, 0.04, 0.56],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: deltaFrame,
    gridCols: blockSize,
    gridRows: 2,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_SCORES,
    highlight:
      dragResult !== null
        ? SHEET_HL_BF16_GOLD
        : initialOpts.hoveredPartId === SIGMA_FORMATION_PART_IDS.a45DeltaSheet
          ? SHEET_HL_ACTIVE
          : SHEET_HL_DIMMED,
    slice: dragDeltaSlice,
  });

  const deltaGrid: ActiveSheetCellGrid = {
    originWorld: [deltaFrame.center[0], deltaFrame.center[1] + 0.025, deltaFrame.center[2]],
    extent: deltaFrame.extent,
    axisU: deltaFrame.axisU,
    axisN: deltaFrame.axisN,
    cols: blockSize,
    rows: 2,
    values: dragDeltaValues,
    colLabels: floorColLabels,
    rowLabels: ['dP (L1)', '||d e_c||'],
    suppressRowHeaders: dragResult === null,
    colDimLabel: 'Slot j',
    rowDimLabel: 'A-45 Delta',
    format: 'prob',
  };
  activeCellGrids.push(deltaGrid);

  const deltaFields = encodeSigmaPickMetadata({
    viewId: 'formation',
    role: 'formation_track',
    partId: SIGMA_FORMATION_PART_IDS.a45DeltaSheet,
    slotIndex: dragResult?.summary.draggedSlotIndex ?? null,
    gridCols: blockSize,
    gridRows: 2,
    tensorKey: 'a45_lookahead_delta',
    weightHash: weights.weightHash,
    trajectorySource: traj.source,
    extraTags: {
      dragActive: dragResult !== null,
      doomedDrag: dragResult?.summary.isDoomedTrailingSlot ?? false,
    },
  });
  pickBoxes.push(packSigmaPickBoxFromFrame(deltaFrame, deltaFields));
  pickMetaByPartId[SIGMA_FORMATION_PART_IDS.a45DeltaSheet] = Object.freeze({
    partId: SIGMA_FORMATION_PART_IDS.a45DeltaSheet,
    viewId: 'formation',
    role: 'formation_track',
    layerIndex: null,
    slotIndex: dragResult?.summary.draggedSlotIndex ?? null,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: dragStepIndex,
    semanticTag: deltaFields.semanticTag ?? '',
    title: 'A-45 Sacrificial Lookahead Perturbation Strip',
    summary:
      dragResult !== null
        ? `Dragging slot ${dragResult.summary.draggedSlotIndex} (${dragResult.summary.isDoomedTrailingSlot ? 'doomed >= S' : 'prefix < S'}, ||dz||=${formatSigmaFixed(dragResult.deltaZNorm, 2)}) via ${dragResult.methodLabel} shifts committed prefix slots 0..${commitStrideS - 1} by up to dP=${formatSigmaFixed(dragResult.summary.maxCommittedSlotProbDelta, 4)}.`
        : `Drag any trailing lookahead handle (slot ${commitStrideS}..${blockSize - 1}) to inspect cross-slot bidirectional coupling onto committed slots 0..${commitStrideS - 1}.`,
    badge:
      dragResult !== null
        ? dragResult.summary.isDoomedTrailingSlot
          ? 'DOOMED SLOT COUPLED TO PREFIX'
          : 'SLOT PERTURBATION ACTIVE'
        : 'IDLE · DRAG DOOMED SLOT',
    metrics: Object.freeze([
      Object.freeze({
        label: 'Max Prefix dP (L1)',
        value:
          dragResult !== null
            ? formatSigmaFixed(dragResult.summary.maxCommittedSlotProbDelta, 4)
            : '0.0000',
      }),
      Object.freeze({
        label: 'Max Prefix ||d e_c||_2',
        value:
          dragResult !== null
            ? formatSigmaFixed(dragResult.summary.maxCommittedSlotEmbedDelta, 4)
            : '0.0000',
      }),
      Object.freeze({
        label: 'Prefix Argmax Flip',
        value: dragResult !== null ? (dragResult.summary.committedArgmaxFlipped ? 'YES' : 'NO') : 'NONE',
      }),
    ]),
    cellGrid: deltaGrid,
  });

  if (dragResult !== null) {
    const srcIdx = dragResult.summary.draggedSlotIndex;
    const srcPt = trackPointsBySlot[srcIdx]![dragStepIndex]!;
    const srcHandle: Vec3 = [slotX(srcIdx, blockSize), Y_DRAG_HANDLE, srcPt[2]];

    // Perturbation impulse stem on the dragged slot
    lines.pushSegment(
      srcPt,
      [srcPt[0], Math.min(Y_DRAG_HANDLE - 0.05, srcPt[1] + 0.55), srcPt[2]],
      2.6,
      LINE_STYLE_ACTIVE,
      0.95,
    );

    const maxPrefixDelta = Math.max(1e-6, dragResult.summary.maxCommittedSlotProbDelta);
    for (let j = 0; j < commitStrideS; j += 1) {
      const dp = dragResult.summary.perSlotProbDelta[j]!;
      const rel = clamp(dp / maxPrefixDelta, 0.0, 1.0);
      const dstPt = trackPointsBySlot[j]![dragStepIndex]!;

      // Raised delta indicator pillar on the front apron for every committed slot j < S
      const barH = 0.08 + 0.52 * rel;
      solids.push({
        cx: slotX(j, blockSize),
        cy: 0.08 + 0.5 * barH,
        cz: Z_DELTA_SHEET,
        ex: 0.24,
        ey: barH,
        ez: 0.20,
        cellFamily: CELL_MOE_AMBER,
        bayId: j,
        highlight: 1,
      });

      // Piecewise-linear overhead coupling arc spanning across the Guillotine from i* to j < S
      if (j !== srcIdx && dp > 1e-7) {
        const midX = 0.5 * (srcHandle[0] + dstPt[0]);
        const archY = Y_TRACK_CEIL + 0.54 + 0.14 * (commitStrideS - 1 - j);
        const arcPts: readonly Vec3[] = [
          srcHandle,
          [srcHandle[0] + 0.25 * (dstPt[0] - srcHandle[0]), archY, srcPt[2]],
          [midX, archY + 0.10, srcPt[2]],
          [dstPt[0] + 0.25 * (srcHandle[0] - dstPt[0]), archY, dstPt[2]],
          [dstPt[0], dstPt[1] + 0.14, dstPt[2]],
        ];
        flow.pushRibbonStrip3D(
          arcPts,
          0.032 + 0.03 * rel,
          [0, 0, 1],
          withSigmaAlpha(SIGMA_COLORS.ochreWeir, 0.34 + 0.36 * rel),
          true,
          2,
        );
      }
    }
  }

  // ==========================================================================
  // 11. ISOLATED `A-44` 3-PARADIGM COMPARATOR RAIL (ZERO `src/diffusion/` IMPORTS!)
  // ==========================================================================

  if (showParadigmCompare && maskedParadigmRef !== null) {
    const refStepCount = maskedParadigmRef.steps.length;
    const refAtlasIndices = computeAtlasStepIndices(refStepCount);
    const refRows = refAtlasIndices.length;

    const arValues = new Float32Array(refRows * blockSize);
    const maskedValues = new Float32Array(refRows * blockSize);
    const maskedAllowBits = new Uint8Array(refRows * blockSize);
    const sigmaRefValues = new Float32Array(refRows * blockSize);

    for (let r = 0; r < refRows; r += 1) {
      const kRef = refAtlasIndices[r]!;
      const mStep = maskedParadigmRef.steps[kRef]!;
      const kSigma = Math.min(stepCount - 1, Math.round((kRef / Math.max(1, refStepCount - 1)) * (stepCount - 1)));
      for (let j = 0; j < blockSize; j += 1) {
        const idx = r * blockSize + j;
        // 1. Causal AR: strictly left-to-right hard lock (`j < arLeftToRightLockedCount`)
        arValues[idx] = j < mStep.arLeftToRightLockedCount ? 0.95 : 0.08;
        // 2. Discrete Masked (`A-44`): binary MASKED (G=1.0) vs permanently LOCKED (G=0.0)
        const isMasked = mStep.slotIsMasked[j]!;
        maskedAllowBits[idx] = isMasked ? 0 : 1;
        maskedValues[idx] = isMasked ? 0.0 : mStep.slotConfidence[j]!;
        // 3. Sigma Continuous: smooth non-freezing confidence across all slots
        sigmaRefValues[idx] = measurements.pStarGrid[kSigma * blockSize + j]!;
      }
    }

    const arSlice = atlasPacker.packScalarGrid(
      'formation_paradigm_ar',
      blockSize,
      refRows,
      arValues,
      null,
      1,
      { fixedScale: 1.0 },
    );
    const maskedSlice = atlasPacker.packScalarGrid(
      'formation_paradigm_masked',
      blockSize,
      refRows,
      maskedValues,
      maskedAllowBits,
      1,
      { fixedScale: 1.0, isMaskedSheet: true },
    );
    const sigmaSlice = atlasPacker.packScalarGrid(
      'formation_paradigm_sigma',
      blockSize,
      refRows,
      sigmaRefValues,
      null,
      1,
      { fixedScale: 1.0 },
    );

    const stripGap = 0.42;
    const stripW = (fabricWidth - 2.0 * stripGap) / 3.0;
    const stripD = 1.42;
    const stripY = 0.08;
    const stripZ = Z_PARADIGM_RAIL - 0.15;

    const stripSpecs = [
      {
        partId: SIGMA_FORMATION_PART_IDS.paradigmAr,
        cx: xLeft + 0.5 * stripW,
        slice: arSlice,
        values: arValues,
        maskedBits: undefined as Uint8Array | undefined,
        sheetKind: SHEET_KIND_STANDARD,
        role: SHEET_ROLE_NORM,
        hl: SHEET_HL_OPERAND_A,
        title: 'A-44 Paradigm 1 · Causal AR (Strict Left-to-Right)',
        summary: 'Locks strictly 1 slot per step left-to-right (0..k-1 locked, k..L\'-1 uncomputed).',
        badge: 'SEQUENTIAL AR (M1)',
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.paradigmMasked,
        cx: fabricCenterX,
        slice: maskedSlice,
        values: maskedValues,
        maskedBits: Uint8Array.from(maskedAllowBits, (b) => (b === 0 ? 1 : 0)),
        sheetKind: SHEET_KIND_CAUSAL_SOFTMAX,
        role: SHEET_ROLE_SOFTMAX,
        hl: SHEET_HL_BF16_GOLD,
        title: 'A-44 Paradigm 2 · Discrete Masked (Hard Unmask Lock)',
        summary:
          'Self-contained cosine-quota discrete masked reference (ZERO src/diffusion/ imports): hatched cells are [MASK] (G=1.0), transitioning permanently to hard-locked discrete tokens.',
        badge: maskedParadigmRef.badge,
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.paradigmSigma,
        cx: xRight - 0.5 * stripW,
        slice: sigmaSlice,
        values: sigmaRefValues,
        maskedBits: undefined as Uint8Array | undefined,
        sheetKind: SHEET_KIND_STANDARD,
        role: SHEET_ROLE_ACTIVATION,
        hl: SHEET_HL_OPERAND_B,
        title: 'A-44 Paradigm 3 · Sigma Continuous (Zero Freezing)',
        summary:
          'All L\' slots evolve continuously in R^16 simultaneously with zero mid-window hard token freezing; stabilization is measured strictly post-hoc (p >= 0.9).',
        badge: 'SIGMA CONTINUOUS (0 LOCKS)',
      },
    ] as const;

    const refRowLabels = refAtlasIndices.map((k) => `k${k}`);
    for (let i = 0; i < stripSpecs.length; i += 1) {
      const sp = stripSpecs[i]!;
      const frame = makeSheetFrame3D(
        [sp.cx, stripY, stripZ],
        [stripW, 0.04, stripD],
        FRAME_XZ_AXES.axisU,
        FRAME_XZ_AXES.axisN,
      );
      sheets.push({
        frame,
        gridCols: blockSize,
        gridRows: refRows,
        sheetKind: sp.sheetKind,
        role: sp.role,
        highlight: initialOpts.hoveredPartId === sp.partId ? SHEET_HL_ACTIVE : sp.hl,
        slice: sp.slice,
      });

      const pGrid: ActiveSheetCellGrid = {
        originWorld: [frame.center[0], frame.center[1] + 0.025, frame.center[2]],
        extent: frame.extent,
        axisU: frame.axisU,
        axisN: frame.axisN,
        cols: blockSize,
        rows: refRows,
        values: sp.values,
        ...(sp.maskedBits !== undefined ? { masked: sp.maskedBits } : {}),
        colLabels: floorColLabels,
        rowLabels: refRowLabels,
        colDimLabel: 'Slot j',
        rowDimLabel: 'Step k',
        format: 'prob',
      };
      activeCellGrids.push(pGrid);

      const pFields = encodeSigmaPickMetadata({
        viewId: 'formation',
        role: 'paradigm_strip',
        partId: sp.partId,
        gridCols: blockSize,
        gridRows: refRows,
        tensorKey: sp.partId,
        weightHash: weights.weightHash,
        trajectorySource: traj.source,
        extraTags: {
          paradigm: i === 0 ? 'ar' : i === 1 ? 'masked' : 'sigma',
          selfContainedA44: true,
        },
      });
      pickBoxes.push(packSigmaPickBoxFromFrame(frame, pFields));
      pickMetaByPartId[sp.partId] = Object.freeze({
        partId: sp.partId,
        viewId: 'formation',
        role: 'paradigm_strip',
        layerIndex: null,
        slotIndex: null,
        streamBranch: i === 0 ? 'R' : 'C',
        tokenIndex: null,
        stepIndex: null,
        semanticTag: pFields.semanticTag ?? '',
        title: sp.title,
        summary: sp.summary,
        badge: sp.badge,
        metrics: Object.freeze([
          Object.freeze({
            label: 'Block / Steps',
            value: `L'=${blockSize}, steps=${maskedParadigmRef.numSteps}`,
          }),
          Object.freeze({
            label: 'Isolation',
            value: 'Self-contained (0 src/diffusion/ imports)',
          }),
        ]),
        cellGrid: pGrid,
      });
    }

    // Crisp drafting gallery border around the 3-paradigm comparator bench
    lines.pushBoxFrameXZ(
      xLeft - 0.14,
      stripZ - 0.5 * stripD - 0.14,
      xRight + 0.14,
      stripZ + 0.5 * stripD + 0.14,
      stripY - 0.02,
      1.0,
      LINE_STYLE_GUIDE,
      0.45,
    );
  } else {
    // Compact subtle low-profile `A-44` reference dock rail at the back edge (keeps `paradigm_strip` pickable)
    const railZ = Z_PARADIGM_RAIL + 0.15;
    solids.push({
      cx: fabricCenterX,
      cy: 0.025,
      cz: railZ,
      ex: fabricWidth * 0.68,
      ey: 0.04,
      ez: 0.14,
      cellFamily: CELL_NEUTRAL,
      bayId: 0,
      highlight: initialOpts.hoveredPartId === SIGMA_FORMATION_PART_IDS.paradigmRail ? 1 : 0,
    });
    lines.pushBoxFrameXZ(
      fabricCenterX - fabricWidth * 0.34,
      railZ - 0.08,
      fabricCenterX + fabricWidth * 0.34,
      railZ + 0.08,
      0.05,
      0.75,
      LINE_STYLE_GUIDE,
      0.26,
    );
    const railFields = encodeSigmaPickMetadata({
      viewId: 'formation',
      role: 'paradigm_strip',
      partId: SIGMA_FORMATION_PART_IDS.paradigmRail,
      weightHash: weights.weightHash,
      trajectorySource: traj.source,
      extraTags: {
        expanded: false,
        selfContainedA44: true,
      },
    });
    pickBoxes.push(
      packSigmaPickBoxFromAabb(
        fabricCenterX,
        0.08,
        railZ,
        fabricWidth * 0.72,
        0.18,
        0.34,
        railFields,
      ),
    );
    pickMetaByPartId[SIGMA_FORMATION_PART_IDS.paradigmRail] = Object.freeze({
      partId: SIGMA_FORMATION_PART_IDS.paradigmRail,
      viewId: 'formation',
      role: 'paradigm_strip',
      layerIndex: null,
      slotIndex: null,
      streamBranch: null,
      tokenIndex: null,
      stepIndex: null,
      semanticTag: railFields.semanticTag ?? '',
      title: 'A-44 3-Paradigm Reference Rail (AR · Masked · Sigma)',
      summary:
        'Enable showParadigmCompare to unfold the isolated 3-paradigm comparison bench contrasting sequential AR, discrete [MASK] freezing, and Sigma non-freezing continuous trajectories.',
      badge: 'ISOLATED A-44 (0 SIBLING IMPORTS)',
      metrics: Object.freeze([
        Object.freeze({ label: 'State', value: 'Collapsed Rail' }),
        Object.freeze({ label: 'Sigma Mid-Window Locks', value: '0 (Non-Freezing)' }),
      ]),
    });
  }

  // ==========================================================================
  // 12. CONCISE NON-OVERLAPPING LANDMARKS (`<= 7`) & DIMENSION CALIPERS
  // ==========================================================================

  const stabilizedCount = blockSize - neverStabilizedCount;

  // Landmark 1: Active Vertical Axis & Geometry Honesty
  landmarks.push({
    id: 'formation_lm_axis',
    world: [xLeft - 0.18, Y_TRACK_CEIL + 0.22, 0.0],
    label:
      zAxisMode === 'trajectory'
        ? 'Y: q_1^T z_t (Linear)'
        : 'Y: ||e_c||_2 in [0, 1]',
    sublabel:
      zAxisMode === 'trajectory'
        ? renderingGeometry === 'jump_stems'
          ? 'U3 Jump Stems · 0 Splines'
          : 'Piecewise-Linear · 0 Splines'
        : 'True Z/Y Data-Buffer Swap',
    partId: SIGMA_FORMATION_PART_IDS.floorElevationSheet,
    tone: zAxisMode === 'stability' ? 'cyan' : 'default',
    align: 'left',
    tier: 'primary',
  });

  // Landmark 2: Commit-Stride Guillotine + True vs Nominal NFE/token
  landmarks.push({
    id: 'formation_lm_guillotine',
    world: [xGuillotine, guillY1 + 0.12, Z_HALF_SPAN * 0.35],
    label: isSplitGuillotine
      ? `Guillotine S=${commitStrideS}/${blockSize}`
      : `Commit S=${commitStrideS}/${blockSize}`,
    sublabel: `True ${formatSigmaFixed(trueNfePerToken, 2)} vs Nom ${formatSigmaFixed(nominalNfePerToken, 2)} NFE/tok`,
    partId: SIGMA_FORMATION_PART_IDS.guillotine,
    tone: isSplitGuillotine ? 'gold' : 'cyan',
    align: 'top',
    tier: 'primary',
  });

  // Landmark 3: `A-43` Non-Freezing Hypothesis Braids
  landmarks.push({
    id: 'formation_lm_braids',
    world: [xLeft - 0.12, Y_BRAID_DECK + 0.12, Z_HALF_SPAN * 0.62],
    label: 'A-43 Non-Freezing Braids',
    sublabel: `Top-${braidSet.topK} + Other = 1.00 (0 locks)`,
    partId: SIGMA_FORMATION_PART_IDS.slotBraid(0),
    tone: 'default',
    align: 'left',
    tier: 'primary',
  });

  // Landmark 4: Retrospective `0.9` Stabilization (Guard #1)
  landmarks.push({
    id: 'formation_lm_stabilization',
    world: [fabricCenterX, 0.24, Z_STAB_APRON + 0.35],
    label: 'Post-Hoc p>=0.9 Ranks',
    sublabel:
      neverStabilizedCount > 0
        ? `${stabilizedCount}/${blockSize} stab · ${neverStabilizedCount} ${SIGMA_STABILIZATION_NEVER_BADGE}`
        : `${stabilizedCount}/${blockSize} stabilized (lowest-rank ties)`,
    partId: SIGMA_FORMATION_PART_IDS.slotStabilization(0),
    tone: neverStabilizedCount > 0 ? 'gold' : 'cyan',
    align: 'bottom',
    tier: 'primary',
  });

  // Landmark 5 (conditional): Permanent `A-77` Quarantine Plaque
  if (traj.source === 'AnalyticPosterior') {
    landmarks.push({
      id: 'formation_lm_a77_quarantine',
      world: [fabricCenterX, Y_TRACK_CEIL + 0.52, -Z_HALF_SPAN - 0.15],
      label: 'A-77 Analytic (Zero-SC)',
      sublabel: SIGMA_A77_QUARANTINE_PLAQUE,
      tone: 'gold',
      tier: 'primary',
    });
  }

  // Landmark 6 (conditional): Active `A-45` Doomed-Slot Perturbation Callout
  if (dragResult !== null) {
    const dSlot = dragResult.summary.draggedSlotIndex;
    landmarks.push({
      id: 'formation_lm_a45_drag',
      world: [slotX(dSlot, blockSize), Y_DRAG_HANDLE + 0.48, stepZ(dragStepIndex, stepCount)],
      label: dragResult.summary.isDoomedTrailingSlot
        ? `A-45 Doomed Slot ${dSlot} Drag`
        : `Slot ${dSlot} Drag`,
      sublabel: `Prefix max dP=${formatSigmaFixed(dragResult.summary.maxCommittedSlotProbDelta, 3)}`,
      partId: SIGMA_FORMATION_PART_IDS.slotDragHandle(dSlot),
      tone: 'gold',
      tier: 'primary',
    });
  }

  // Landmark 7 (conditional): Isolated `A-44` 3-Paradigm Comparator
  if (showParadigmCompare) {
    landmarks.push({
      id: 'formation_lm_a44_paradigm',
      world: [xRight - 1.2, 0.56, Z_PARADIGM_RAIL - 0.2],
      label: 'A-44: AR · Masked · Sigma',
      sublabel: 'Isolated Ref (0 sibling imports)',
      partId: SIGMA_FORMATION_PART_IDS.paradigmMasked,
      tone: 'muted',
      tier: 'detail',
    });
  }

  // Dimension Calipers (clean architectural span markers)
  calipers.push({
    id: 'formation_caliper_prefix',
    aWorld: [xLeft, 0.04, Z_DELTA_SHEET + 0.55],
    bWorld: [xGuillotine, 0.04, Z_DELTA_SHEET + 0.55],
    label: `Committed Prefix S=${committedSlotCount}`,
    partIds: [SIGMA_FORMATION_PART_IDS.guillotine],
  });
  if (isSplitGuillotine) {
    calipers.push({
      id: 'formation_caliper_lookahead',
      aWorld: [xGuillotine, 0.04, Z_DELTA_SHEET + 0.55],
      bWorld: [xRight, 0.04, Z_DELTA_SHEET + 0.55],
      label: `Lookahead L'-S=${discardedLookaheadCount}`,
      partIds: [SIGMA_FORMATION_PART_IDS.guillotine],
    });
  }
  calipers.push({
    id: 'formation_caliper_steps',
    aWorld: [xLeft - 0.52, 0.04, -Z_HALF_SPAN],
    bWorld: [xLeft - 0.52, 0.04, Z_HALF_SPAN],
    label: `Steps 0..${numSteps} (${formatSamplerShort(samplerKind)})`,
    partIds: [SIGMA_FORMATION_PART_IDS.floorElevationSheet],
  });

  // ==========================================================================
  // 13. FIXED ENVELOPE BOUNDS & IDENTICAL CAMERA PRESET ACROSS `trajectory <-> stability`
  // ==========================================================================

  // Strictly independent of `zAxisMode` so `Trajectory <-> Stability` NEVER rotates or shifts camera!
  const boundsMin: Vec3 = [
    elevSheetCx - 0.5 * elevSheetW - 0.35,
    -0.18,
    showParadigmCompare ? Z_PARADIGM_RAIL - 1.10 : Z_PARADIGM_RAIL - 0.35,
  ];
  const boundsMax: Vec3 = [
    xRight + 0.65,
    Y_TRACK_CEIL + 0.92,
    Z_DELTA_SHEET + 0.85,
  ];
  const bounds: AABB = Object.freeze({
    min: boundsMin,
    max: boundsMax,
  });

  const cameraPreset = buildDefaultSigmaCameraPreset('formation', bounds, 1.04);
  const defaultCamPos = computeDefaultCameraPosFromPreset(cameraPreset);

  let initialCamPos: Vec3 = defaultCamPos;
  if (
    initialOpts.cameraViewDir !== undefined &&
    Number.isFinite(initialOpts.cameraViewDir[0]) &&
    Number.isFinite(initialOpts.cameraViewDir[1]) &&
    Number.isFinite(initialOpts.cameraViewDir[2]) &&
    Math.hypot(
      initialOpts.cameraViewDir[0],
      initialOpts.cameraViewDir[1],
      initialOpts.cameraViewDir[2],
    ) > 1e-6
  ) {
    const target: Vec3 = [
      0.5 * (bounds.min[0] + bounds.max[0]),
      0.5 * (bounds.min[1] + bounds.max[1]),
      0.5 * (bounds.min[2] + bounds.max[2]),
    ];
    const dist = Math.hypot(
      defaultCamPos[0] - target[0],
      defaultCamPos[1] - target[1],
      defaultCamPos[2] - target[2],
    );
    initialCamPos = add3(target, scale3(normalize3(initialOpts.cameraViewDir), dist));
  }

  const flowMesh = flow.buildForCamera(initialCamPos);
  const sortTranslucentForCamera = flow.createCameraSorter();

  const { solids: solidsBuf, solidCount } = solids.pack();
  const { lines: linesBuf, lineCount } = lines.pack();
  const { ribbons: ribbonsBuf, ribbonCount } = ribbons.pack();
  const {
    sheets: sheetsBuf,
    sheetBasis,
    sheetReveal,
    sheetCount,
    sheetMaskAuditMeta,
  } = sheets.pack();
  const { atlas, atlasAudit, atlasContentKey } = atlasPacker.build();

  // ==========================================================================
  // 14. IMMUTABLE `SigmaExecutionCoord`, PROVENANCE BADGES, METRICS & TELEMETRY
  // ==========================================================================

  const committedLen = Math.max(branch.kvCache.committedLen, branch.kvCache.materializedLen);
  const kvMaterializedLen = Math.min(branch.kvCache.materializedLen, committedLen);
  const coordMode: SigmaMode =
    samplerKind === 'U3_phased_dmd' ? 'A_prime' : branch.mode === 'A_prime' ? 'A_prime' : 'A';
  const terminalStep = evalSteps[stepCount - 1]!;

  const coord = createExecutionCoord({
    modelScale: branch.modelScale,
    weightHash: weights.weightHash,
    mode: coordMode,
    windowIndex: branch.windowIndex,
    stepIndex: numSteps,
    gamma: terminalStep.gamma,
    streamBranch: 'C',
    committedLen,
    kvMaterializedLen,
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: dragResult?.summary.draggedSlotIndex ?? 0,
    branchId: branch.branchId,
    trajectorySource: traj.source,
  });

  const provenanceBadges: SigmaProvenanceBadge[] = [
    Object.freeze({
      id: 'formation_axis_badge',
      label:
        zAxisMode === 'trajectory'
          ? 'Y-Axis: Linear q_1^T z_t (Data Buffer)'
          : 'Y-Axis: ||e_c||_2 Stability (True Data Swap)',
      tone: 'canonical',
      detail: SIGMA_PIECEWISE_LINEAR_PLAQUE,
    }),
    Object.freeze({
      id: 'formation_geometry_badge',
      label:
        renderingGeometry === 'jump_stems'
          ? 'U3 Jump Stems · 0 Splines'
          : `${formatSamplerShort(samplerKind)} Piecewise-Linear · 0 Splines`,
      tone: 'derived',
      detail: 'Strictly piecewise-linear segments (U1/U2) or vertical jump stems (U3) with zero cubic splines.',
    }),
    Object.freeze({
      id: 'formation_stabilization_badge',
      label: `Post-Hoc p>=0.9 · 0 Mid-Window Locks`,
      tone: 'canonical',
      detail: `Retrospective arxiv.tex:3439 criterion (${stabilizedCount}/${blockSize} stabilized, ${neverStabilizedCount} ${SIGMA_STABILIZATION_NEVER_BADGE}).`,
    }),
  ];

  if (traj.source === 'AnalyticPosterior') {
    provenanceBadges.push(
      Object.freeze({
        id: 'formation_a77_quarantine_badge',
        label: SIGMA_A77_QUARANTINE_PLAQUE,
        tone: 'impl_diff',
        detail:
          'A-77 coupled-factor chain posterior is strictly quarantined from Op-FB and the Sigma transformer backbone (zeroScGuaranteed=true per Markov sufficiency).',
      }),
    );
  } else {
    provenanceBadges.push(
      Object.freeze({
        id: 'formation_exact_source_badge',
        label: `Exact Miniature (${weights.config.numHiddenLayers}L ${weights.scale.toUpperCase()})`,
        tone: 'canonical',
        detail: 'Live trajectories computed by the FullDepth-Narrow Sigma transformer backbone.',
      }),
    );
  }

  if (dragResult !== null) {
    provenanceBadges.push(
      Object.freeze({
        id: 'formation_a45_drag_badge',
        label: `A-45 ${dragResult.summary.isDoomedTrailingSlot ? 'Doomed' : 'Prefix'} Slot ${dragResult.summary.draggedSlotIndex} Drag`,
        tone: 'lawful_probe',
        detail: `Max committed prefix shift: dP=${formatSigmaFixed(dragResult.summary.maxCommittedSlotProbDelta, 4)}, ||d e_c||=${formatSigmaFixed(dragResult.summary.maxCommittedSlotEmbedDelta, 4)}.`,
      }),
    );
  }

  if (showParadigmCompare) {
    provenanceBadges.push(
      Object.freeze({
        id: 'formation_a44_badge',
        label: 'A-44 Isolated 3-Paradigm Ref',
        tone: 'readonly',
        detail: 'Self-contained AR vs Discrete Masked vs Sigma comparison (zero src/diffusion/ imports).',
      }),
    );
  }

  const summaryMetrics: SigmaSummaryMetric[] = [
    Object.freeze({
      label: 'Axis',
      value: zAxisMode === 'trajectory' ? 'Trajectory (q_1^T z_t)' : 'Stability (||e_c||_2)',
      tone: zAxisMode === 'stability' ? 'emerald' : 'cobalt',
    }),
    Object.freeze({
      label: 'Commit Stride',
      value: `S=${commitStrideS}/${blockSize} (${discardedLookaheadCount} lookahead)`,
      tone: isSplitGuillotine ? 'oxide' : 'emerald',
    }),
    Object.freeze({
      label: 'NFE / Token',
      value: `True ${formatSigmaFixed(trueNfePerToken, 2)} (Nom ${formatSigmaFixed(nominalNfePerToken, 2)})`,
      tone: 'ochre',
    }),
    Object.freeze({
      label: 'Stabilized (>=0.9)',
      value:
        neverStabilizedCount > 0
          ? `${stabilizedCount}/${blockSize} (${neverStabilizedCount} ${SIGMA_STABILIZATION_NEVER_BADGE})`
          : `${stabilizedCount}/${blockSize} (0 frozen mid-window)`,
      tone: neverStabilizedCount > 0 ? 'ochre' : 'emerald',
    }),
    Object.freeze({
      label: 'Source',
      value:
        traj.source === 'AnalyticPosterior'
          ? 'A-77 Analytic (Zero-SC)'
          : `Exact Mini ${weights.scale.toUpperCase()}`,
      tone: traj.source === 'AnalyticPosterior' ? 'violet' : 'cobalt',
    }),
    Object.freeze({
      label: 'Braid Mass Err',
      value: formatSigmaFixed(braidSet.maxMassConservationError, 6),
    }),
  ];

  let activeCellPopover: CellPopoverSpec | null = null;
  if (initialOpts.hoveredPartId !== null && initialOpts.hoveredPartId !== undefined) {
    const hoveredMeta = pickMetaByPartId[initialOpts.hoveredPartId];
    if (hoveredMeta?.popover !== undefined) {
      activeCellPopover = hoveredMeta.popover;
    }
  }

  const viewData: SigmaFormationViewTelemetryEx = Object.freeze({
    kind: 'formation',
    zAxisMode,
    zAxisSwappedDataBuffer: true,
    renderingGeometry,
    samplerKind,
    source: traj.source,
    quarantinePlaque:
      traj.source === 'AnalyticPosterior' ? SIGMA_A77_QUARANTINE_PLAQUE : null,
    zeroScGuaranteed: traj.zeroScGuaranteed,
    blockSize,
    numSteps,
    commitStrideS,
    committedSlotCount,
    discardedLookaheadCount,
    nominalNfePerToken,
    trueNfePerToken,
    topKBraids: braidSet.topK,
    maxBraidMassConservationError: braidSet.maxMassConservationError,
    midWindowHardFrozenSlots: 0,
    stabilization,
    neverStabilizedCount,
    braids: braidSet.flat,
    lookaheadDrag: dragResult !== null ? dragResult.summary : null,
    showParadigmCompare,
    maskedParadigmRef,
  });

  return Object.freeze({
    viewId: 'formation',
    coord,
    bounds,
    cameraPreset,
    solids: solidsBuf,
    solidCount,
    lines: linesBuf,
    lineCount,
    ribbons: ribbonsBuf,
    ribbonCount,
    flatFlowVertices: flowMesh.vertices,
    flatFlowIndices: flowMesh.indices,
    sheets: sheetsBuf,
    sheetBasis,
    sheetReveal,
    sheetCount,
    sheetMaskAuditMeta,
    atlas,
    atlasAudit,
    atlasContentKey,
    pickBoxes: Object.freeze(pickBoxes),
    pickMetaByPartId: Object.freeze(pickMetaByPartId),
    landmarks: Object.freeze(landmarks),
    calipers: Object.freeze(calipers),
    provenanceBadges: Object.freeze(provenanceBadges),
    summaryMetrics: Object.freeze(summaryMetrics),
    viewData,
    sortTranslucentForCamera,
    ...(activeCellGrids.length > 0 ? { activeCellGrids: Object.freeze(activeCellGrids) } : {}),
    ...(activeCellPopover !== null ? { activeCellPopover } : {}),
  });
}
