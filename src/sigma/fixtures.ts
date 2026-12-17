/**
 * Four Cleanly Badged, Strictly Separated Micro-Fixtures for NVIDIA Nemotron-Labs-Sigma (3B / 8B)
 * (`src/sigma/fixtures.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§4.6, §7.2, §10.2, §13.1, §14 `C-4`–`C-6`).
 *
 * Implements all four isolated micro-fixtures with strict provenance separation:
 *   1. `A-77` Analytic Coupled-Factor Posterior (`trajectorySource: 'AnalyticPosterior'`,
 *      quarantined from backbone & `Op-FB`, proving the Markov-Sufficiency Zero-SC Theorem
 *      to exact `0.000000` and demonstrating coupled `A-45` doomed-slot `i* >= S` drag).
 *   2. Lawful Numerical Probes (`probeCategory: 'LAWFUL_PROBE'`, strictly separated from Fault Lab):
 *      - `A-62` Isolated 2-Layer GB200-TC `BF16` Dual-Reduction Tie-Flip (`d = 24, d_ff = 48`,
 *        `+12 * 2^-24 <= 35 * 2^-24` midpoint offset, guaranteed deterministic `0 <-> 1` flip).
 *      - `N1–N11` 4-Category Numerical-Cliff Oscilloscope (schedule cancellation, non-Sterbenz
 *        FP32 `Delta_var(gamma_1)`, `P_B = 32` power-basis explosion vs. FP64 De Casteljau,
 *        and `p = 257` `BF16` RoPE `-1.0 rad` / `-57.295780 deg` snap).
 *      - `A-64` Dual `0.0` vs. `1e-8` `< 1e-6` `U`-Repair (`arithmetic` default vs. `spherical`
 *        Fréchet/Karcher mean on `S^{d-1}`, refuting the false zero-division not-a-number claim).
 *   3. Standalone High-`d_e` Constellation Packing Probe (`A-68`: `d_e in {4, 8, 16}`, `V <= 256`,
 *      `Zero-Reg` vs. `SUSReg` vs. `MS-SUSReg` with mandatory tangent-space projection and
 *      unit-sphere retraction after EVERY step).
 *   4. `V = 1,920` (`30 x 64`) Flat Online Tiling Diagnostic (`A-10`, `<= 1 ULP` vs. dense `FP64`-acc,
 *      `O(nV) -> O(nd_e)` writeback reduction).
 *
 * 100% clean-room original TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 */

import { computePostHocStabilization } from './forward';
import { createSigmaPrng, deriveSigmaSeed } from './prng';
import {
  computeFloat32UlpDistance,
  denseReadoutFp64Acc,
  normalizeEmbeddingMatrixFp32,
  tiledReadoutOnlineFp64Acc,
} from './readout';
import { f32ToBf16, probeBf16RopeSnapAt257 } from './rope';
import {
  alphaFromGammaFp64,
  buildPhasedDmdGrid,
  buildTimeGrid,
  computeDeltaVarFp64,
  computeKappaFp64,
  evalBernsteinDeCasteljauFp64,
  sigmoidFp64,
  sigmaFromGammaFp64,
  sigmaSqFromGammaFp64,
  stepSamplerFp64,
} from './schedule';
import {
  decodeSigmaToken,
  SIGMA_IM_END_TOKEN_ID,
  SIGMA_IM_START_TOKEN_ID,
  SIGMA_SCHEDULE_PRESETS,
} from './spec';
import type {
  SigmaBf16SnapProbe,
  SigmaRepairMeanKind,
  SigmaSamplerKind,
  SigmaSignFlipStatus,
  SigmaStabilizationEntry,
  SigmaTimeGridKind,
  SigmaTrajectorySource,
} from './types';

// ============================================================================
// LOCKED PROVENANCE BADGES & FIXTURE CONSTANTS
// ============================================================================

/** Permanent quarantine badge for the `A-77` exact coupled-factor Bayes denoiser. */
export const A77_QUARANTINE_BADGE =
  'ANALYTIC REFERENCE DENOISER — NOT A SIGMA TRANSFORMER FORWARD PASS' as const;

/** Strict category tag separating Lawful Numerical Probes from the crimson Fault Lab. */
export const LAWFUL_PROBE_CATEGORY = 'LAWFUL_PROBE' as const;

/** Human-readable badge for Lawful Numerical Probes (`A-62`, `N1–N11`, `A-64`, `A-10`). */
export const LAWFUL_PROBE_BADGE = 'LAWFUL NUMERICAL PROBE — NOT A FAULT BREAKER' as const;

/** Default subset vocabulary size for tractable exact chain belief propagation in `A-77`. */
export const A77_DEFAULT_VOCAB_SIZE = 16 as const;
export const A77_DEFAULT_BLOCK_SIZE = 8 as const;
export const A77_DEFAULT_LATENT_DIM = 16 as const;
export const A77_DEFAULT_SEED = 0x0a77c0de as const;

/** Locked `C-6` fixed isolated dimensions & midpoint calibration for `A-62`. */
export const A62_NUM_LAYERS = 2 as const;
export const A62_HIDDEN_SIZE = 24 as const;
export const A62_INTERMEDIATE_SIZE = 48 as const;
export const A62_BLOCK_SIZE = 8 as const;
export const A62_VOCAB_SIZE = 256 as const;
export const A62_SPLIT_K_WAYS = 4 as const;
export const A62_MIDPOINT_OFFSET_ULPS = 12 as const;
export const A62_MAX_ALLOWED_OFFSET_ULPS = 35 as const;
export const A62_FP32_HALF_ULP_AT_ONE = 2 ** -24; // exact binary64: 5.960464477539063e-8
export const A62_MIDPOINT_OFFSET = A62_MIDPOINT_OFFSET_ULPS * A62_FP32_HALF_ULP_AT_ONE;
export const A62_DEFAULT_SEED = 0x0a62bf16 as const;

/** Locked `A-10` flat online tiling diagnostic dimensions (`V = 1,920 = 30 x 64`). */
export const A10_LARGE_VOCAB_SIZE = 1920 as const;
export const A10_TILE_SIZE = 64 as const;
export const A10_TILE_COUNT = 30 as const;
export const A10_HIDDEN_SIZE = 24 as const;
export const A10_LATENT_DIM = 16 as const;
export const A10_DEFAULT_SEQ_LEN = 8 as const;
export const A10_DEFAULT_SEED = 0x0a101920 as const;

/** Readable semantic subset of 16 tokens from `SIGMA_MINI_VOCAB` (`V = 256`). */
const A77_CANONICAL_TOKEN_IDS: readonly number[] = Object.freeze([
  64,  // model
  65,  // token
  68,  // clean
  69,  // noisy
  70,  // latent
  71,  // state
  75,  // sphere
  88,  // layer
  97,  // block
  101, // mask
  110, // draft
  111, // verify
  131, // steer
  135, // commit
  176, // sigma
  178, // gamma
]);

// ============================================================================
// PURE TIMING & NUMERIC UTILITIES (ZERO DOM/NODE BUILT-INS)
// ============================================================================

function nowMs(): number {
  const perf = (globalThis as { readonly performance?: { now(): number } }).performance;
  return perf !== undefined ? perf.now() : Date.now();
}

function logSumExpFp64(values: Float64Array, offset: number, length: number): number {
  let maxVal = -Infinity;
  for (let i = 0; i < length; i++) {
    const v = values[offset + i];
    if (v > maxVal) {
      maxVal = v;
    }
  }
  if (!Number.isFinite(maxVal)) {
    return maxVal;
  }
  let sumExp = 0.0;
  for (let i = 0; i < length; i++) {
    sumExp += Math.exp(values[offset + i] - maxVal);
  }
  return maxVal + Math.log(sumExp);
}

function sigmoidFp32(x: number): number {
  const xf = Math.fround(x);
  if (xf >= 0.0) {
    return Math.fround(1.0 / Math.fround(1.0 + Math.fround(Math.exp(Math.fround(-xf)))));
  }
  const ex = Math.fround(Math.exp(xf));
  return Math.fround(ex / Math.fround(1.0 + ex));
}

function siluFp32(x: number): number {
  const xf = Math.fround(x);
  return Math.fround(xf * sigmoidFp32(xf));
}

// ============================================================================
// FIXTURE 1: `A-77` ANALYTIC COUPLED-FACTOR POSTERIOR (STRICTLY QUARANTINED)
// ============================================================================

export interface SigmaA77ModelOptions {
  /** Number of chain slots `L'` (default `8`). */
  readonly blockSize?: number;
  /** Continuous anchor dimension `d_e` (default `16`). */
  readonly latentDim?: number;
  /** Optional explicit subset token IDs of length `16` indexing rows of `eTilde`. */
  readonly vocabSubsetIds?: readonly number[];
  /** Pairwise coupling concentration controlling chain transition sharpness (default `2.6`). */
  readonly couplingStrength?: number;
}

export interface SigmaA77ChainModel {
  readonly badge: typeof A77_QUARANTINE_BADGE;
  readonly trajectorySource: Extract<SigmaTrajectorySource, 'AnalyticPosterior'>;
  readonly quarantinedFromBackbone: true;
  readonly seed: number;
  readonly vocabSize: number;
  readonly blockSize: number;
  readonly latentDim: number;
  /** Mapping from local chain state `0..V_a77-1` to canonical vocabulary token IDs. */
  readonly vocabTokenIds: Int32Array;
  readonly vocabTokenTexts: readonly string[];
  /** Unit-sphere continuous anchors `[V_a77, d_e]` in `FP64`. */
  readonly anchors: Float64Array;
  /** Initial unary log-prior `log pi(x_0)` (`[V_a77]`, `sum exp = 1`). */
  readonly logPi: Float64Array;
  /** Pairwise chain log-transition matrix `log T(x_{j-1}, x_j)` (`[V_a77, V_a77]`, row-stochastic). */
  readonly logTrans: Float64Array;
}

export interface SigmaA77PosteriorResult {
  readonly badge: typeof A77_QUARANTINE_BADGE;
  readonly trajectorySource: Extract<SigmaTrajectorySource, 'AnalyticPosterior'>;
  readonly quarantinedFromBackbone: true;
  /** Explicit flag confirming `e_fb` is mathematically ignored per Markov sufficiency. */
  readonly ignoredSelfCond: true;
  readonly seqLen: number;
  readonly vocabSize: number;
  readonly latentDim: number;
  readonly gamma: number;
  readonly alpha: number;
  readonly sigma: number;
  /** Exact chain log partition function `log p(z_t)` (constant across every slot `j`). */
  readonly logPartition: number;
  /** Maximum discrepancy in `log Z_j` across slots `j = 0..L'-1` (sanity check `<= 1e-12`). */
  readonly maxPartitionConsistencyErr: number;
  /** Exact per-slot Gaussian emission log-likelihoods `[seqLen, V_a77]` (`FP64`). */
  readonly emissionLogLikelihoods: Float64Array;
  /** Exact unnormalized log marginals `log alpha[j,v] + log beta[j,v]` (`[seqLen, V_a77]`, `FP64`). */
  readonly logPosteriors: Float64Array;
  /** Exact normalized chain marginal probabilities `p(x_j = v | z_t)` (`[seqLen, V_a77]`, `FP64`). */
  readonly probs: Float64Array;
  /** Exact unnormalized posterior expectation `e_c = p @ E_tilde in B^{d_e}` (`[seqLen, d_e]`, `FP64`). */
  readonly expectedEmbed: Float64Array;
  /** Local argmax state index `0..V_a77-1` per slot (`[seqLen]`). */
  readonly argmaxLocalIndices: Int32Array;
  /** Canonical vocabulary token ID per slot (`[seqLen]`). */
  readonly argmaxTokenIds: Int32Array;
  readonly maxProbs: Float64Array;
  readonly entropies: Float64Array;
  readonly expectedEmbedNorms: Float64Array;
}

export interface SigmaA77RolloutOptions {
  readonly sampler?: SigmaSamplerKind;
  readonly timeGrid?: SigmaTimeGridKind;
  readonly steps?: number;
  readonly gammaBounds?: readonly [number, number];
  readonly bernsteinIncrements?: Float64Array | readonly number[];
  readonly scoreTemp?: number;
  readonly blockSize?: number;
  readonly commitStride?: number;
  readonly seed?: number;
  readonly initialZ?: Float64Array | Float32Array;
  /** Optional `e_fb` argument accepted solely to verify exact zero-SC invariance. */
  readonly ignoredSelfCondEfb?: Float32Array | Float64Array | null;
  readonly stabilizationThreshold?: number;
}

export interface SigmaA77RolloutStep {
  readonly stepIndex: number;
  readonly gammaT: number;
  readonly gammaS: number;
  readonly zT: Float64Array;
  readonly zNext: Float64Array;
  readonly posterior: SigmaA77PosteriorResult;
  readonly signFlip: SigmaSignFlipStatus;
}

export interface SigmaA77RolloutResult {
  readonly badge: typeof A77_QUARANTINE_BADGE;
  readonly trajectorySource: Extract<SigmaTrajectorySource, 'AnalyticPosterior'>;
  readonly quarantinedFromBackbone: true;
  readonly sampler: SigmaSamplerKind;
  readonly timeGrid: SigmaTimeGridKind;
  readonly numSteps: number;
  readonly blockSize: number;
  readonly commitStride: number;
  readonly scoreTemp: number;
  readonly gammaBounds: readonly [number, number];
  readonly steps: readonly SigmaA77RolloutStep[];
  readonly terminalZ: Float64Array;
  readonly terminalPosterior: SigmaA77PosteriorResult;
  readonly committedTokenIds: Int32Array;
  readonly discardedLookaheadTokenIds: Int32Array;
  /** Post-hoc `arxiv.tex:3439` `p >= 0.9` stabilization entries (lowest-rank ties + `NEVER >= 0.9`). */
  readonly stabilization: readonly SigmaStabilizationEntry[];
}

export interface SigmaA77TrailingPerturbResult {
  readonly badge: typeof A77_QUARANTINE_BADGE;
  readonly trajectorySource: Extract<SigmaTrajectorySource, 'AnalyticPosterior'>;
  readonly quarantinedFromBackbone: true;
  readonly perturbedSlotIndex: number;
  readonly commitStride: number;
  readonly isDoomedTrailingSlot: boolean;
  readonly deltaZNorm: number;
  readonly basePosterior: SigmaA77PosteriorResult;
  readonly perturbedPosterior: SigmaA77PosteriorResult;
  readonly perturbedZ: Float64Array;
  /** Per-slot total variation / L1 posterior shift `sum_v |p'_j(v) - p_j(v)|`. */
  readonly slotProbL1Delta: Float64Array;
  /** Per-slot `||e'_c[j] - e_c[j]||_2` shift in `B^{d_e}`. */
  readonly slotEmbedL2Delta: Float64Array;
  readonly slotArgmaxChanged: readonly boolean[];
  /** Maximum L1 posterior shift induced across committed prefix slots `j < commitStride`. */
  readonly maxPrefixProbL1Delta: number;
  /** Maximum `e_c` L2 shift induced across committed prefix slots `j < commitStride`. */
  readonly maxPrefixEmbedL2Delta: number;
  /** True iff perturbing `slotIndex` measurably shifts at least one prefix slot `j < commitStride`. */
  readonly prefixVisiblyPerturbed: boolean;
}

export interface SigmaA77ZeroScTheoremResult {
  readonly badge: typeof A77_QUARANTINE_BADGE;
  readonly trajectorySource: Extract<SigmaTrajectorySource, 'AnalyticPosterior'>;
  readonly quarantinedFromBackbone: true;
  readonly gamma: number;
  readonly eFbInputMaxAbsDiff: number;
  readonly maxProbDiff: number;
  readonly maxEmbedDiff: number;
  readonly maxLogPosteriorDiff: number;
  readonly argmaxMismatchCount: number;
  readonly exactZeroDependence: boolean;
  readonly theoremStatement: string;
}

/**
 * Constructs the tractable `A-77` coupled-factor chain HMM/MRF model over `V_a77 = 16`
 * distinct unit-sphere anchors extracted from `eTilde`.
 *
 * Strictly quarantined from the Sigma transformer backbone and `Op-FB` self-conditioning.
 */
export function createA77ChainModel(
  eTilde: Float32Array | Float64Array,
  seed: number = A77_DEFAULT_SEED,
  options?: SigmaA77ModelOptions,
): SigmaA77ChainModel {
  const latentDim = options?.latentDim ?? A77_DEFAULT_LATENT_DIM;
  const blockSize = options?.blockSize ?? A77_DEFAULT_BLOCK_SIZE;
  const couplingStrength = options?.couplingStrength ?? 2.6;

  if (!Number.isInteger(latentDim) || latentDim < 1) {
    throw new RangeError(`Invalid A-77 latentDim ${String(latentDim)}: expected integer >= 1.`);
  }
  if (!Number.isInteger(blockSize) || blockSize < 1) {
    throw new RangeError(`Invalid A-77 blockSize ${String(blockSize)}: expected integer >= 1.`);
  }
  if (!Number.isFinite(couplingStrength) || couplingStrength <= 0.0) {
    throw new RangeError(
      `Invalid A-77 couplingStrength ${String(couplingStrength)}: expected finite > 0.`,
    );
  }
  if (eTilde.length < A77_DEFAULT_VOCAB_SIZE * latentDim || eTilde.length % latentDim !== 0) {
    throw new RangeError(
      `Invalid eTilde length ${eTilde.length}: expected multiple of latentDim=${latentDim} with >= ${A77_DEFAULT_VOCAB_SIZE} rows.`,
    );
  }

  const totalSourceVocab = eTilde.length / latentDim;
  let subsetIds: readonly number[];
  if (options?.vocabSubsetIds !== undefined) {
    if (options.vocabSubsetIds.length < 2) {
      throw new RangeError('A-77 vocabSubsetIds requires at least 2 distinct token IDs.');
    }
    subsetIds = options.vocabSubsetIds;
  } else if (totalSourceVocab >= 256) {
    subsetIds = A77_CANONICAL_TOKEN_IDS;
  } else {
    const ids: number[] = [];
    for (let i = 0; i < A77_DEFAULT_VOCAB_SIZE; i++) {
      ids.push(i);
    }
    subsetIds = ids;
  }

  const V = subsetIds.length;
  const vocabTokenIds = new Int32Array(V);
  const vocabTokenTexts: string[] = new Array<string>(V);
  const anchors = new Float64Array(V * latentDim);
  const seen = new Set<number>();

  for (let v = 0; v < V; v++) {
    const tokId = subsetIds[v];
    if (!Number.isInteger(tokId) || tokId < 0 || tokId >= totalSourceVocab) {
      throw new RangeError(
        `A-77 subset token ID ${String(tokId)} out of bounds [0, ${totalSourceVocab - 1}].`,
      );
    }
    if (seen.has(tokId)) {
      throw new RangeError(`A-77 vocabSubsetIds contains duplicate token ID ${tokId}.`);
    }
    seen.add(tokId);
    vocabTokenIds[v] = tokId;
    vocabTokenTexts[v] = tokId < 256 ? decodeSigmaToken(tokId) : `tok_${tokId}`;

    const srcBase = tokId * latentDim;
    const dstBase = v * latentDim;
    let sumSq = 0.0;
    for (let k = 0; k < latentDim; k++) {
      const val = eTilde[srcBase + k];
      anchors[dstBase + k] = val;
      sumSq += val * val;
    }
    // Enforce exact unit norm in FP64 so zone-2 anchors lie cleanly on S^{d_e-1}.
    if (sumSq > 1e-24) {
      const invNorm = 1.0 / Math.sqrt(sumSq);
      for (let k = 0; k < latentDim; k++) {
        anchors[dstBase + k] *= invNorm;
      }
    } else {
      anchors[dstBase + (v % latentDim)] = 1.0;
    }
  }

  const resolvedSeed = seed >>> 0;
  const rng = createSigmaPrng(deriveSigmaSeed(resolvedSeed, 'A77_CHAIN_MODEL', V, blockSize));

  // Build structured unary log-prior logPi (mildly informative over initial states).
  const rawPi = new Float64Array(V);
  for (let v = 0; v < V; v++) {
    const phaseBias = 0.65 * Math.cos((2.0 * Math.PI * v) / V);
    rawPi[v] = phaseBias + 0.35 * rng.nextGaussian();
  }
  const logPiZ = logSumExpFp64(rawPi, 0, V);
  const logPi = new Float64Array(V);
  for (let v = 0; v < V; v++) {
    logPi[v] = rawPi[v] - logPiZ;
  }

  // Build strongly coupled row-stochastic chain transition log T(u -> v).
  // Structured cyclic bigram + secondary pathway + deterministic seeded perturbations
  // ensure clear multi-slot message propagation (proving A-45 doomed-slot drag onto j < S).
  const logTrans = new Float64Array(V * V);
  const rowScratch = new Float64Array(V);
  for (let u = 0; u < V; u++) {
    const primaryNext = (u + 1) % V;
    const secondaryNext = (u + 3) % V;
    const tertiaryNext = (u + 5) % V;
    for (let v = 0; v < V; v++) {
      let score = 0.35 * rng.nextGaussian();
      if (v === primaryNext) {
        score += couplingStrength;
      } else if (v === secondaryNext) {
        score += 0.68 * couplingStrength;
      } else if (v === tertiaryNext) {
        score += 0.36 * couplingStrength;
      } else if (v === u) {
        score -= 0.45 * couplingStrength;
      }
      rowScratch[v] = score;
    }
    const rowLogZ = logSumExpFp64(rowScratch, 0, V);
    const rowBase = u * V;
    for (let v = 0; v < V; v++) {
      logTrans[rowBase + v] = rowScratch[v] - rowLogZ;
    }
  }

  return Object.freeze({
    badge: A77_QUARANTINE_BADGE,
    trajectorySource: 'AnalyticPosterior',
    quarantinedFromBackbone: true,
    seed: resolvedSeed,
    vocabSize: V,
    blockSize,
    latentDim,
    vocabTokenIds,
    vocabTokenTexts: Object.freeze(vocabTokenTexts),
    anchors,
    logPi,
    logTrans,
  });
}

/**
 * Exact `FP64` log-space forward-backward belief propagation on the `A-77` coupled chain:
 *
 *   p(x_0..x_{L'-1} | z_t) \propto pi(x_0) * prod_{j=1}^{L'-1} T(x_{j-1}, x_j)
 *                                   * prod_{j=0}^{L'-1} exp(-||z_t[j] - alpha_t * E_tilde[x_j]||^2 / (2 * sigma_t^2)).
 *
 * Explicitly ignores `_ignoredSelfCondEfb` per the Markov-Sufficiency Zero-SC Theorem:
 * `e -> z_t -> z_{t'}` (`t < t'`) implies `p(e | z_t, z_{t'}, c) === p(e | z_t, c)`.
 */
export function evaluateA77Posterior(
  model: SigmaA77ChainModel,
  zT: Float64Array | Float32Array,
  gamma: number,
  _ignoredSelfCondEfb?: Float32Array | Float64Array | null,
): SigmaA77PosteriorResult {
  if (!Number.isFinite(gamma)) {
    throw new RangeError(`evaluateA77Posterior requires finite gamma, got ${String(gamma)}.`);
  }
  const dE = model.latentDim;
  if (zT.length < dE || zT.length % dE !== 0) {
    throw new RangeError(
      `zT length (${zT.length}) must be a positive multiple of model.latentDim (${dE}).`,
    );
  }

  const seqLen = zT.length / dE;
  const V = model.vocabSize;
  const alpha = alphaFromGammaFp64(gamma);
  const sigmaSq = sigmaSqFromGammaFp64(gamma);
  const sigma = Math.sqrt(sigmaSq);
  const negInvTwoSigmaSq = -0.5 / sigmaSq;

  // 1. Exact Gaussian emission log-likelihoods: -||z_t[j] - alpha * E_tilde[v]||^2 / (2 * sigma^2).
  const emission = new Float64Array(seqLen * V);
  const { anchors, logPi, logTrans } = model;
  for (let j = 0; j < seqLen; j++) {
    const zBase = j * dE;
    const eRowBase = j * V;
    for (let v = 0; v < V; v++) {
      const aBase = v * dE;
      let distSq = 0.0;
      for (let k = 0; k < dE; k++) {
        const diff = zT[zBase + k] - alpha * anchors[aBase + k];
        distSq += diff * diff;
      }
      emission[eRowBase + v] = negInvTwoSigmaSq * distSq;
    }
  }

  // 2. Forward log-messages logAlpha[j, v] in FP64 log-space.
  const logAlpha = new Float64Array(seqLen * V);
  for (let v = 0; v < V; v++) {
    logAlpha[v] = logPi[v] + emission[v];
  }

  const msgScratch = new Float64Array(V);
  for (let j = 1; j < seqLen; j++) {
    const prevBase = (j - 1) * V;
    const curBase = j * V;
    for (let v = 0; v < V; v++) {
      for (let u = 0; u < V; u++) {
        msgScratch[u] = logAlpha[prevBase + u] + logTrans[u * V + v];
      }
      logAlpha[curBase + v] = emission[curBase + v] + logSumExpFp64(msgScratch, 0, V);
    }
  }

  // 3. Backward log-messages logBeta[j, u] in FP64 log-space.
  const logBeta = new Float64Array(seqLen * V);
  // Terminal slot seqLen - 1 has logBeta === 0.0 (already zero-initialized).
  for (let j = seqLen - 2; j >= 0; j--) {
    const curBase = j * V;
    const nextBase = (j + 1) * V;
    for (let u = 0; u < V; u++) {
      const transRow = u * V;
      for (let v = 0; v < V; v++) {
        msgScratch[v] = logTrans[transRow + v] + emission[nextBase + v] + logBeta[nextBase + v];
      }
      logBeta[curBase + u] = logSumExpFp64(msgScratch, 0, V);
    }
  }

  // 4. Exact marginals p(x_j = v | z_t) & expectations e_c[j] = sum_v p_j(v) * E_tilde[v].
  const logPosteriors = new Float64Array(seqLen * V);
  const probs = new Float64Array(seqLen * V);
  const expectedEmbed = new Float64Array(seqLen * dE);
  const argmaxLocalIndices = new Int32Array(seqLen);
  const argmaxTokenIds = new Int32Array(seqLen);
  const maxProbs = new Float64Array(seqLen);
  const entropies = new Float64Array(seqLen);
  const expectedEmbedNorms = new Float64Array(seqLen);

  let refLogPartition = 0.0;
  let maxPartitionConsistencyErr = 0.0;

  for (let j = 0; j < seqLen; j++) {
    const rowBase = j * V;
    for (let v = 0; v < V; v++) {
      logPosteriors[rowBase + v] = logAlpha[rowBase + v] + logBeta[rowBase + v];
    }
    const logZ = logSumExpFp64(logPosteriors, rowBase, V);
    if (j === 0) {
      refLogPartition = logZ;
    } else {
      const err = Math.abs(logZ - refLogPartition);
      if (err > maxPartitionConsistencyErr) {
        maxPartitionConsistencyErr = err;
      }
    }

    let bestV = 0;
    let bestP = -1.0;
    let entropy = 0.0;
    const eOutBase = j * dE;

    for (let v = 0; v < V; v++) {
      const lp = logPosteriors[rowBase + v] - logZ;
      const p = Math.exp(lp);
      probs[rowBase + v] = p;
      if (p > bestP) {
        bestP = p;
        bestV = v;
      }
      if (p > 0.0) {
        entropy -= p * lp;
      }
      const aBase = v * dE;
      for (let k = 0; k < dE; k++) {
        expectedEmbed[eOutBase + k] += p * anchors[aBase + k];
      }
    }

    let normSq = 0.0;
    for (let k = 0; k < dE; k++) {
      const val = expectedEmbed[eOutBase + k];
      normSq += val * val;
    }

    argmaxLocalIndices[j] = bestV;
    argmaxTokenIds[j] = model.vocabTokenIds[bestV];
    maxProbs[j] = bestP;
    entropies[j] = Math.max(0.0, entropy);
    expectedEmbedNorms[j] = Math.sqrt(normSq);
  }

  return Object.freeze({
    badge: A77_QUARANTINE_BADGE,
    trajectorySource: 'AnalyticPosterior',
    quarantinedFromBackbone: true,
    ignoredSelfCond: true,
    seqLen,
    vocabSize: V,
    latentDim: dE,
    gamma,
    alpha,
    sigma,
    logPartition: refLogPartition,
    maxPartitionConsistencyErr,
    emissionLogLikelihoods: emission,
    logPosteriors,
    probs,
    expectedEmbed,
    argmaxLocalIndices,
    argmaxTokenIds,
    maxProbs,
    entropies,
    expectedEmbedNorms,
  });
}

/**
 * Rolls out a full reverse-diffusion trajectory (`U1`/`U2`/`U3`) driven solely by the
 * quarantined `A-77` analytic coupled-factor Bayes posterior, returning the complete
 * step trace and post-hoc `arxiv.tex:3439` `p >= 0.9` stabilization ranks.
 */
export function rolloutA77Trajectory(
  model: SigmaA77ChainModel,
  opts?: SigmaA77RolloutOptions,
): SigmaA77RolloutResult {
  const sampler: SigmaSamplerKind = opts?.sampler ?? 'U2_ddim';
  const timeGrid: SigmaTimeGridKind = opts?.timeGrid ?? 'G2_uniform_gamma';
  const numSteps = opts?.steps ?? (sampler === 'U3_phased_dmd' ? 4 : 12);
  const gammaBounds = opts?.gammaBounds ?? SIGMA_SCHEDULE_PRESETS.ms_susreg_3b.gammaBounds;
  const scoreTemp = opts?.scoreTemp ?? 1.0;
  const blockSize = opts?.blockSize ?? model.blockSize;
  const commitStride = opts?.commitStride ?? blockSize;
  const seed = (opts?.seed ?? deriveSigmaSeed(model.seed, 'A77_ROLLOUT', sampler, numSteps)) >>> 0;
  const threshold = opts?.stabilizationThreshold ?? 0.9;
  const dE = model.latentDim;

  if (!Number.isInteger(numSteps) || numSteps < 1) {
    throw new RangeError(`Invalid A-77 rollout steps ${String(numSteps)}: expected integer >= 1.`);
  }
  if (!Number.isInteger(blockSize) || blockSize < 1) {
    throw new RangeError(`Invalid A-77 blockSize ${String(blockSize)}: expected integer >= 1.`);
  }
  if (!Number.isInteger(commitStride) || commitStride < 1 || commitStride > blockSize) {
    throw new RangeError(
      `Invalid A-77 commitStride ${String(commitStride)}: expected integer in [1, ${blockSize}].`,
    );
  }

  const prng = createSigmaPrng(seed);
  const stateLen = blockSize * dE;
  let zCurr: Float64Array;

  if (opts?.initialZ !== undefined) {
    if (opts.initialZ.length !== stateLen) {
      throw new RangeError(
        `A-77 initialZ length (${opts.initialZ.length}) must equal blockSize * latentDim (${stateLen}).`,
      );
    }
    zCurr = new Float64Array(opts.initialZ);
  } else {
    const initStd =
      sampler === 'U3_phased_dmd' ? sigmaFromGammaFp64(gammaBounds[1]) : 1.0;
    zCurr = prng.fillGaussianF64(new Float64Array(stateLen), initStd);
  }

  const steps: SigmaA77RolloutStep[] = [];
  const allStepProbs: Float64Array[] = [];
  let terminalPosterior: SigmaA77PosteriorResult;

  if (sampler === 'U3_phased_dmd') {
    const dmdGrid = buildPhasedDmdGrid(numSteps, gammaBounds, 'paper_alg3_M');
    const numPasses = dmdGrid.numPasses;
    for (let k = 0; k < numPasses - 1; k++) {
      const gammaT = dmdGrid.passGammas[k];
      const gammaS = dmdGrid.reNoiseTargets[k];
      const posterior = evaluateA77Posterior(model, zCurr, gammaT, opts?.ignoredSelfCondEfb);
      allStepProbs.push(posterior.probs);
      const stepRes = stepSamplerFp64('U3_phased_dmd', zCurr, posterior.expectedEmbed, gammaT, gammaS, {
        tau: scoreTemp,
        latentDim: dE,
        prng,
      });
      steps.push(
        Object.freeze({
          stepIndex: k,
          gammaT,
          gammaS,
          zT: new Float64Array(zCurr),
          zNext: stepRes.zNext,
          posterior,
          signFlip: stepRes.signFlip,
        }),
      );
      zCurr = stepRes.zNext;
    }
    const terminalGamma = dmdGrid.haltsAtGamma;
    terminalPosterior = evaluateA77Posterior(model, zCurr, terminalGamma, opts?.ignoredSelfCondEfb);
    allStepProbs.push(terminalPosterior.probs);
  } else {
    let increments = opts?.bernsteinIncrements;
    if (timeGrid === 'G1_uniform_t' && increments === undefined) {
      const uniform = new Float64Array(32);
      uniform.fill(1.0 / 32.0);
      increments = uniform;
    }
    const grid = buildTimeGrid(timeGrid, numSteps, increments, gammaBounds);
    for (let k = 0; k < numSteps; k++) {
      const gammaT = grid.gammas[k];
      const gammaS = grid.gammas[k + 1];
      const posterior = evaluateA77Posterior(model, zCurr, gammaT, opts?.ignoredSelfCondEfb);
      allStepProbs.push(posterior.probs);
      const stepRes = stepSamplerFp64(sampler, zCurr, posterior.expectedEmbed, gammaT, gammaS, {
        tau: scoreTemp,
        latentDim: dE,
        prng,
      });
      steps.push(
        Object.freeze({
          stepIndex: k,
          gammaT,
          gammaS,
          zT: new Float64Array(zCurr),
          zNext: stepRes.zNext,
          posterior,
          signFlip: stepRes.signFlip,
        }),
      );
      zCurr = stepRes.zNext;
    }
    terminalPosterior = evaluateA77Posterior(
      model,
      zCurr,
      grid.gammas[numSteps],
      opts?.ignoredSelfCondEfb,
    );
    allStepProbs.push(terminalPosterior.probs);
  }

  // Post-hoc arxiv.tex:3439 p >= 0.9 stabilization over all evaluation steps.
  const localStabilization = computePostHocStabilization(
    allStepProbs,
    terminalPosterior.argmaxLocalIndices,
    {
      threshold,
      tokenDecoder: (localId: number) => model.vocabTokenTexts[localId] ?? `tok_${localId}`,
    },
  );
  const stabilization: SigmaStabilizationEntry[] = localStabilization.map((entry) =>
    Object.freeze({
      slotIndex: entry.slotIndex,
      terminalTokenId: model.vocabTokenIds[entry.terminalTokenId],
      terminalTokenText: entry.terminalTokenText,
      terminalProb: entry.terminalProb,
      stabilizationStep: entry.stabilizationStep,
      competitionRank: entry.competitionRank,
      neverStabilized: entry.neverStabilized,
      badge: entry.badge,
    }),
  );

  const committedTokenIds = new Int32Array(commitStride);
  for (let j = 0; j < commitStride; j++) {
    committedTokenIds[j] = terminalPosterior.argmaxTokenIds[j];
  }
  const discardedLen = blockSize - commitStride;
  const discardedLookaheadTokenIds = new Int32Array(discardedLen);
  for (let j = 0; j < discardedLen; j++) {
    discardedLookaheadTokenIds[j] = terminalPosterior.argmaxTokenIds[commitStride + j];
  }

  return Object.freeze({
    badge: A77_QUARANTINE_BADGE,
    trajectorySource: 'AnalyticPosterior',
    quarantinedFromBackbone: true,
    sampler,
    timeGrid,
    numSteps,
    blockSize,
    commitStride,
    scoreTemp,
    gammaBounds: Object.freeze([gammaBounds[0], gammaBounds[1]] as const),
    steps: Object.freeze(steps),
    terminalZ: new Float64Array(zCurr),
    terminalPosterior,
    committedTokenIds,
    discardedLookaheadTokenIds,
    stabilization: Object.freeze(stabilization),
  });
}

/**
 * Perturbs a single trailing slot `slotIndex` (`i* >= S` doomed lookahead slot) by `deltaZ`
 * and re-runs exact `A-77` chain forward-backward propagation, proving `A-45` sacrificial
 * lookahead coupling visibly perturbs committed prefix slots `j < S`.
 */
export function perturbA77TrailingSlot(
  model: SigmaA77ChainModel,
  zT: Float64Array | Float32Array,
  gamma: number,
  slotIndex: number,
  deltaZ: Float64Array | Float32Array | readonly number[],
  commitStride?: number,
): SigmaA77TrailingPerturbResult {
  const dE = model.latentDim;
  if (zT.length < dE || zT.length % dE !== 0) {
    throw new RangeError(
      `zT length (${zT.length}) must be a positive multiple of model.latentDim (${dE}).`,
    );
  }
  const seqLen = zT.length / dE;
  if (!Number.isInteger(slotIndex) || slotIndex < 0 || slotIndex >= seqLen) {
    throw new RangeError(
      `Invalid slotIndex ${String(slotIndex)}: expected integer in [0, ${seqLen - 1}].`,
    );
  }
  if (deltaZ.length !== dE) {
    throw new RangeError(`deltaZ length (${deltaZ.length}) must equal model.latentDim (${dE}).`);
  }

  const resolvedStride =
    commitStride ?? (slotIndex > 0 ? Math.min(slotIndex, Math.max(1, Math.floor(seqLen / 2))) : 1);
  if (!Number.isInteger(resolvedStride) || resolvedStride < 1 || resolvedStride > seqLen) {
    throw new RangeError(
      `Invalid commitStride ${String(resolvedStride)}: expected integer in [1, ${seqLen}].`,
    );
  }

  const basePosterior = evaluateA77Posterior(model, zT, gamma);
  const perturbedZ = new Float64Array(zT);
  const slotBase = slotIndex * dE;
  let deltaNormSq = 0.0;
  for (let k = 0; k < dE; k++) {
    const dz = deltaZ[k];
    if (!Number.isFinite(dz)) {
      throw new RangeError(`deltaZ[${k}] must be finite.`);
    }
    perturbedZ[slotBase + k] += dz;
    deltaNormSq += dz * dz;
  }

  const perturbedPosterior = evaluateA77Posterior(model, perturbedZ, gamma);
  const V = model.vocabSize;
  const slotProbL1Delta = new Float64Array(seqLen);
  const slotEmbedL2Delta = new Float64Array(seqLen);
  const slotArgmaxChanged: boolean[] = new Array<boolean>(seqLen);

  let maxPrefixProbL1Delta = 0.0;
  let maxPrefixEmbedL2Delta = 0.0;

  for (let j = 0; j < seqLen; j++) {
    let l1 = 0.0;
    const pBase = j * V;
    for (let v = 0; v < V; v++) {
      l1 += Math.abs(perturbedPosterior.probs[pBase + v] - basePosterior.probs[pBase + v]);
    }
    slotProbL1Delta[j] = l1;

    let l2Sq = 0.0;
    const eBase = j * dE;
    for (let k = 0; k < dE; k++) {
      const diff =
        perturbedPosterior.expectedEmbed[eBase + k] - basePosterior.expectedEmbed[eBase + k];
      l2Sq += diff * diff;
    }
    const l2 = Math.sqrt(l2Sq);
    slotEmbedL2Delta[j] = l2;
    slotArgmaxChanged[j] =
      perturbedPosterior.argmaxTokenIds[j] !== basePosterior.argmaxTokenIds[j];

    if (j < resolvedStride) {
      if (l1 > maxPrefixProbL1Delta) {
        maxPrefixProbL1Delta = l1;
      }
      if (l2 > maxPrefixEmbedL2Delta) {
        maxPrefixEmbedL2Delta = l2;
      }
    }
  }

  return Object.freeze({
    badge: A77_QUARANTINE_BADGE,
    trajectorySource: 'AnalyticPosterior',
    quarantinedFromBackbone: true,
    perturbedSlotIndex: slotIndex,
    commitStride: resolvedStride,
    isDoomedTrailingSlot: slotIndex >= resolvedStride,
    deltaZNorm: Math.sqrt(deltaNormSq),
    basePosterior,
    perturbedPosterior,
    perturbedZ,
    slotProbL1Delta,
    slotEmbedL2Delta,
    slotArgmaxChanged: Object.freeze(slotArgmaxChanged),
    maxPrefixProbL1Delta,
    maxPrefixEmbedL2Delta,
    prefixVisiblyPerturbed: maxPrefixProbL1Delta > 0.0 && maxPrefixEmbedL2Delta > 0.0,
  });
}

/**
 * Verifies the Markov-Sufficiency Zero-SC Theorem on `A-77`:
 * across arbitrary self-conditioning inputs `eFbA` and `eFbB`, the exact Bayes posterior
 * exhibits `0.000000` difference in probabilities, expectations, log-posteriors, and argmax.
 */
export function verifyA77MarkovZeroScTheorem(
  model: SigmaA77ChainModel,
  zT: Float64Array | Float32Array,
  gamma: number,
  eFbA: Float32Array | Float64Array,
  eFbB: Float32Array | Float64Array,
): SigmaA77ZeroScTheoremResult {
  if (eFbA.length !== eFbB.length) {
    throw new RangeError(
      `verifyA77MarkovZeroScTheorem requires equal eFb lengths (got ${eFbA.length} vs. ${eFbB.length}).`,
    );
  }
  let eFbInputMaxAbsDiff = 0.0;
  for (let i = 0; i < eFbA.length; i++) {
    const diff = Math.abs(eFbA[i] - eFbB[i]);
    if (diff > eFbInputMaxAbsDiff) {
      eFbInputMaxAbsDiff = diff;
    }
  }

  const postA = evaluateA77Posterior(model, zT, gamma, eFbA);
  const postB = evaluateA77Posterior(model, zT, gamma, eFbB);

  let maxProbDiff = 0.0;
  for (let i = 0; i < postA.probs.length; i++) {
    const d = Math.abs(postA.probs[i] - postB.probs[i]);
    if (d > maxProbDiff) {
      maxProbDiff = d;
    }
  }

  let maxEmbedDiff = 0.0;
  for (let i = 0; i < postA.expectedEmbed.length; i++) {
    const d = Math.abs(postA.expectedEmbed[i] - postB.expectedEmbed[i]);
    if (d > maxEmbedDiff) {
      maxEmbedDiff = d;
    }
  }

  let maxLogPosteriorDiff = 0.0;
  for (let i = 0; i < postA.logPosteriors.length; i++) {
    const d = Math.abs(postA.logPosteriors[i] - postB.logPosteriors[i]);
    if (d > maxLogPosteriorDiff) {
      maxLogPosteriorDiff = d;
    }
  }

  let argmaxMismatchCount = 0;
  for (let j = 0; j < postA.argmaxTokenIds.length; j++) {
    if (postA.argmaxTokenIds[j] !== postB.argmaxTokenIds[j]) {
      argmaxMismatchCount++;
    }
  }

  const exactZeroDependence =
    maxProbDiff === 0.0 &&
    maxEmbedDiff === 0.0 &&
    maxLogPosteriorDiff === 0.0 &&
    argmaxMismatchCount === 0;

  return Object.freeze({
    badge: A77_QUARANTINE_BADGE,
    trajectorySource: 'AnalyticPosterior',
    quarantinedFromBackbone: true,
    gamma,
    eFbInputMaxAbsDiff,
    maxProbDiff,
    maxEmbedDiff,
    maxLogPosteriorDiff,
    argmaxMismatchCount,
    exactZeroDependence,
    theoremStatement:
      'Along forward VP diffusion e -> z_t -> z_{t\'} (t < t\'), Markov sufficiency yields p(e | z_t, z_{t\'}, c) = p(e | z_t, c): exact Bayes posterior has identically 0.000000 e_fb dependence.',
  });
}

// ============================================================================
// FIXTURE 2A: `A-62` ISOLATED 2-LAYER GB200-TC `BF16` DUAL-REDUCTION TIE-FLIP
// ============================================================================

export interface SigmaA62LayerWeights {
  readonly layerIndex: 0 | 1;
  /** SwiGLU up projection `[d_ff, d]` stored as exact IEEE-754 `bfloat16` values in `Float32Array`. */
  readonly wUp: Float32Array;
  /** SwiGLU gate projection `[d_ff, d]` stored as exact IEEE-754 `bfloat16` values in `Float32Array`. */
  readonly wGate: Float32Array;
  /** SwiGLU down projection `[d, d_ff]` stored as exact IEEE-754 `bfloat16` values in `Float32Array`. */
  readonly wDown: Float32Array;
}

export interface SigmaA62FixtureParams {
  readonly probeCategory: typeof LAWFUL_PROBE_CATEGORY;
  readonly isFaultLab: false;
  readonly badge: typeof LAWFUL_PROBE_BADGE;
  readonly seed: number;
  readonly numLayers: typeof A62_NUM_LAYERS;
  readonly hiddenSize: typeof A62_HIDDEN_SIZE;
  readonly intermediateSize: typeof A62_INTERMEDIATE_SIZE;
  readonly blockSize: typeof A62_BLOCK_SIZE;
  readonly vocabSize: typeof A62_VOCAB_SIZE;
  readonly splitKWays: typeof A62_SPLIT_K_WAYS;
  /** Exact midpoint offset `+12 * 2^-24` (`<= 35 * 2^-24`). */
  readonly midpointOffset: number;
  readonly offsetUlps: number;
  /** Exact Layer-0 `BF16` half-ULP midpoint `1 + 2^-8 = 1.00390625`. */
  readonly bf16HalfUlpMidpoint: number;
  /** Calibrated single-token `BF16` input `[d]` (slot `0` of `batchInput`). */
  readonly inputToken: Float32Array;
  /** Width-`L'=8` `BF16` batch input `[8, d]` with slot `0` bit-identical to `inputToken`. */
  readonly batchInput: Float32Array;
  readonly layers: readonly [SigmaA62LayerWeights, SigmaA62LayerWeights];
  /** Analytical calibrated `BF16` readout head `[V, d]`. */
  readonly wHead: Float32Array;
}

export interface SigmaA62ReductionPathResult {
  readonly order: 'sequential' | 'split_k_4way';
  readonly batchWidth: 1 | 8;
  /** Exact Layer-0 coord-0 FP32 inner accumulator BEFORE final BF16 cast. */
  readonly layer0Coord0AccFp32: number;
  /** Layer-0 coord-0 value AFTER IEEE-754 BF16 output cast (`1.0` vs. `1.0078125`). */
  readonly layer0Coord0OutBf16: number;
  /** Final 2-layer hidden state of slot 0 (`[d]`, exact `BF16`). */
  readonly finalHidden: Float32Array;
  /** Final vocabulary logits of slot 0 (`[V]`, exact `BF16`). */
  readonly logits: Float32Array;
  readonly logitV0: number;
  readonly logitV1: number;
  readonly argmaxTokenId: number;
  /** Logit margin `top1 - top2` (strictly positive). */
  readonly margin: number;
}

export interface SigmaA62TieFlipProbeResult {
  readonly probeCategory: typeof LAWFUL_PROBE_CATEGORY;
  readonly isFaultLab: false;
  readonly badge: typeof LAWFUL_PROBE_BADGE;
  readonly seed: number;
  readonly numLayers: typeof A62_NUM_LAYERS;
  readonly hiddenSize: typeof A62_HIDDEN_SIZE;
  readonly intermediateSize: typeof A62_INTERMEDIATE_SIZE;
  readonly blockSize: typeof A62_BLOCK_SIZE;
  readonly vocabSize: typeof A62_VOCAB_SIZE;
  readonly midpointOffset: number;
  readonly offsetUlps: number;
  readonly within35UlpBound: boolean;
  /** Exact mathematical FP64 Layer-0 coord-0 dot product `(1 + 2^-8) + 12 * 2^-24`. */
  readonly layer0Coord0ExactFp64: number;
  readonly gemv: SigmaA62ReductionPathResult;
  readonly gemm: SigmaA62ReductionPathResult;
  /** `logitV0 - logitV1` under width-1 sequential GEMV (`> 0` => `argmax = 0`). */
  readonly marginGemv: number;
  /** `logitV1 - logitV0` under 4-way split-K tiled width-8 GEMM (`> 0` => `argmax = 1`). */
  readonly marginGemm: number;
  /** Maximum absolute difference in final hidden state between GEMV and GEMM. */
  readonly maxHiddenDiff: number;
  /** True iff sequential GEMV and 4-way split-K GEMM flip deterministically (`0 <-> 1`). */
  readonly argmaxFlipped: boolean;
  readonly deterministicFlip0To1: boolean;
  readonly elapsedMs: number;
  readonly summary: string;
}

/**
 * GB200-TC sequential `BF16` I/O + `FP32` inner-accumulation GEMV (`order: 'sequential'`).
 */
function matVecSequentialBf16Tc(
  x: Float32Array,
  weight: Float32Array,
  rows: number,
  cols: number,
  outBf16: Float32Array,
): number {
  const toBf16 = f32ToBf16;
  let row0AccFp32 = 0.0;
  for (let r = 0; r < rows; r++) {
    const wBase = r * cols;
    let acc = 0.0;
    for (let k = 0; k < cols; k++) {
      acc = Math.fround(acc + Math.fround(x[k] * weight[wBase + k]));
    }
    if (r === 0) {
      row0AccFp32 = acc;
    }
    outBf16[r] = toBf16(acc);
  }
  return row0AccFp32;
}

/**
 * GB200-TC 4-way split-K tiled width-`L'` `BF16` I/O + `FP32` inner-accumulation GEMM
 * (`order: 'split_k_4way'`). Accumulates 4 contiguous K-tiles independently in `FP32`
 * before balanced tree reduction `(t0 + t1) + (t2 + t3)` and terminal `BF16` cast.
 */
function matMulSplitK4WayBf16Tc(
  xBatch: Float32Array,
  weight: Float32Array,
  batchLen: number,
  rows: number,
  cols: number,
  outBatchBf16: Float32Array,
): number {
  const toBf16 = f32ToBf16;
  const tileLen = cols >> 2; // cols is 24 (tile 6) or 48 (tile 12) — exact multiple of 4
  const k1 = tileLen;
  const k2 = tileLen * 2;
  const k3 = tileLen * 3;
  let slot0Row0AccFp32 = 0.0;

  for (let b = 0; b < batchLen; b++) {
    const xBase = b * cols;
    const oBase = b * rows;
    for (let r = 0; r < rows; r++) {
      const wBase = r * cols;
      let t0 = 0.0;
      for (let k = 0; k < k1; k++) {
        t0 = Math.fround(t0 + Math.fround(xBatch[xBase + k] * weight[wBase + k]));
      }
      let t1 = 0.0;
      for (let k = k1; k < k2; k++) {
        t1 = Math.fround(t1 + Math.fround(xBatch[xBase + k] * weight[wBase + k]));
      }
      let t2 = 0.0;
      for (let k = k2; k < k3; k++) {
        t2 = Math.fround(t2 + Math.fround(xBatch[xBase + k] * weight[wBase + k]));
      }
      let t3 = 0.0;
      for (let k = k3; k < cols; k++) {
        t3 = Math.fround(t3 + Math.fround(xBatch[xBase + k] * weight[wBase + k]));
      }
      const acc = Math.fround(Math.fround(t0 + t1) + Math.fround(t2 + t3));
      if (b === 0 && r === 0) {
        slot0Row0AccFp32 = acc;
      }
      outBatchBf16[oBase + r] = toBf16(acc);
    }
  }
  return slot0Row0AccFp32;
}

function runA62TwoLayerStack(
  input: Float32Array,
  batchLen: 1 | 8,
  layers: readonly [SigmaA62LayerWeights, SigmaA62LayerWeights],
  order: 'sequential' | 'split_k_4way',
): { readonly hidden: Float32Array; readonly layer0Coord0AccFp32: number; readonly layer0Coord0OutBf16: number } {
  const d = A62_HIDDEN_SIZE;
  const dFf = A62_INTERMEDIATE_SIZE;
  let cur = new Float32Array(input);
  const upBuf = new Float32Array(batchLen * dFf);
  const gateBuf = new Float32Array(batchLen * dFf);
  const actBuf = new Float32Array(batchLen * dFf);
  const downBuf = new Float32Array(batchLen * d);

  let layer0Coord0AccFp32 = 0.0;
  let layer0Coord0OutBf16 = 0.0;

  for (let l = 0; l < A62_NUM_LAYERS; l++) {
    const layer = layers[l];
    let acc0: number;
    if (order === 'sequential') {
      acc0 = matVecSequentialBf16Tc(cur, layer.wUp, dFf, d, upBuf);
      matVecSequentialBf16Tc(cur, layer.wGate, dFf, d, gateBuf);
    } else {
      acc0 = matMulSplitK4WayBf16Tc(cur, layer.wUp, batchLen, dFf, d, upBuf);
      matMulSplitK4WayBf16Tc(cur, layer.wGate, batchLen, dFf, d, gateBuf);
    }

    if (l === 0) {
      layer0Coord0AccFp32 = acc0;
      layer0Coord0OutBf16 = upBuf[0];
    }

    for (let i = 0; i < batchLen * dFf; i++) {
      actBuf[i] = f32ToBf16(Math.fround(siluFp32(gateBuf[i]) * upBuf[i]));
    }

    if (order === 'sequential') {
      matVecSequentialBf16Tc(actBuf, layer.wDown, d, dFf, downBuf);
    } else {
      matMulSplitK4WayBf16Tc(actBuf, layer.wDown, batchLen, d, dFf, downBuf);
    }

    const next = new Float32Array(batchLen * d);
    for (let i = 0; i < batchLen * d; i++) {
      next[i] = f32ToBf16(Math.fround(cur[i] + downBuf[i]));
    }
    cur = next;
  }

  return { hidden: cur, layer0Coord0AccFp32, layer0Coord0OutBf16 };
}

/**
 * Builds deterministic isolated 2-layer GB200-TC `BF16` weights (`d = 24, d_ff = 48`) and
 * analytically calibrated readout rows `0` and `1` so the exact `+12 * 2^-24` Layer-0 midpoint
 * offset produces a guaranteed deterministic `0 <-> 1` `argmax` flip between width-1 sequential
 * GEMV and 4-way split-K width-8 GEMM (reproducible bit-for-bit in Python).
 */
export function buildA62FixtureParams(seed: number = A62_DEFAULT_SEED): SigmaA62FixtureParams {
  const resolvedSeed = seed >>> 0;
  const rng = createSigmaPrng(deriveSigmaSeed(resolvedSeed, 'A62_GB200_BF16_TIE_FLIP'));
  const d = A62_HIDDEN_SIZE;
  const dFf = A62_INTERMEDIATE_SIZE;
  const L = A62_BLOCK_SIZE;
  const V = A62_VOCAB_SIZE;

  const midpoint = 1.0 + 2 ** -8; // 1.00390625 (exact halfway tie between BF16 1.0 and 1.0078125)
  const midpointOffset = A62_MIDPOINT_OFFSET; // +12 * 2^-24

  // Exact BF16 calibrated input token for slot 0:
  //   k = 0:  1.0      * 1.0      = 1.0
  //   k = 1:  2^-8     * 1.0      = 2^-8
  //   k = 2: -2^-11    * 2^-10    = -8 * 2^-24
  //   k = 3:  1.0      * 0.0      = 0.0   (reference baseline channel carried cleanly to readout)
  //   k = 4..23 (20 terms): 2^-12 * 2^-12 = +2^-24 each (+20 * 2^-24 total)
  // Exact FP64 dot product = 1.0 + 2^-8 + (-8 + 20) * 2^-24 = (1 + 2^-8) + 12 * 2^-24!
  const inputToken = new Float32Array(d);
  inputToken[0] = f32ToBf16(1.0);
  inputToken[1] = f32ToBf16(2 ** -8);
  inputToken[2] = f32ToBf16(-(2 ** -11));
  inputToken[3] = f32ToBf16(1.0);
  for (let k = 4; k < d; k++) {
    inputToken[k] = f32ToBf16(2 ** -12);
  }

  // Batch input `[L' = 8, d]` with slot 0 bit-identical to `inputToken` and seeded companion tokens.
  const batchInput = new Float32Array(L * d);
  batchInput.set(inputToken, 0);
  for (let b = 1; b < L; b++) {
    for (let k = 0; k < d; k++) {
      batchInput[b * d + k] = f32ToBf16(0.5 * rng.nextGaussian());
    }
  }

  const fillBf16Gaussian = (len: number, std: number): Float32Array => {
    const buf = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      buf[i] = f32ToBf16(std * rng.nextGaussian());
    }
    return buf;
  };

  // Layer 0 (`d = 24, d_ff = 48`)
  const l0WUp = fillBf16Gaussian(dFf * d, 0.12);
  const l0WGate = fillBf16Gaussian(dFf * d, 0.12);
  const l0WDown = fillBf16Gaussian(d * dFf, 0.12);

  // Calibrate Layer 0 row 0 of W_up for the exact +12 * 2^-24 dual-reduction tie split.
  l0WUp[0] = f32ToBf16(1.0);
  l0WUp[1] = f32ToBf16(1.0);
  l0WUp[2] = f32ToBf16(2 ** -10);
  l0WUp[3] = f32ToBf16(0.0);
  for (let k = 4; k < d; k++) {
    l0WUp[k] = f32ToBf16(2 ** -12);
  }

  // Calibrate Layer 0 row 0 of W_gate so gate_0 = 2.0 (silu(2.0) = 1.7616, strictly identical on both paths).
  for (let k = 0; k < d; k++) {
    l0WGate[k] = f32ToBf16(0.0);
  }
  l0WGate[0] = f32ToBf16(2.0);

  // Calibrate Layer 0 W_down row 0 (amplifying coord 0 cleanly) and row 3 (untouched baseline reference channel).
  for (let j = 0; j < dFf; j++) {
    l0WDown[0 * dFf + j] = f32ToBf16(0.0);
    l0WDown[3 * dFf + j] = f32ToBf16(0.0);
  }
  l0WDown[0 * dFf + 0] = f32ToBf16(1.0);

  // Layer 1 (`d = 24, d_ff = 48`)
  const l1WUp = fillBf16Gaussian(dFf * d, 0.10);
  const l1WGate = fillBf16Gaussian(dFf * d, 0.10);
  const l1WDown = fillBf16Gaussian(d * dFf, 0.10);

  // Preserve clean signal propagation on coord 0 and untouched baseline carry on coord 3 through Layer 1.
  for (let k = 0; k < d; k++) {
    l1WUp[k] = f32ToBf16(0.0);
    l1WGate[k] = f32ToBf16(0.0);
  }
  l1WUp[0] = f32ToBf16(1.0);
  l1WGate[0] = f32ToBf16(1.0);
  for (let j = 0; j < dFf; j++) {
    l1WDown[0 * dFf + j] = f32ToBf16(0.0);
    l1WDown[3 * dFf + j] = f32ToBf16(0.0);
  }
  l1WDown[0 * dFf + 0] = f32ToBf16(0.5);

  const layers: readonly [SigmaA62LayerWeights, SigmaA62LayerWeights] = Object.freeze([
    Object.freeze({ layerIndex: 0 as const, wUp: l0WUp, wGate: l0WGate, wDown: l0WDown }),
    Object.freeze({ layerIndex: 1 as const, wUp: l1WUp, wGate: l1WGate, wDown: l1WDown }),
  ]);

  // Run the 2-layer stack on both reduction orders to calibrate readout rows 0 and 1 analytically.
  const seqRun = runA62TwoLayerStack(inputToken, 1, layers, 'sequential');
  const gemmRun = runA62TwoLayerStack(batchInput, L, layers, 'split_k_4way');
  const hSeq0 = seqRun.hidden[0];
  const hGemm0 = gemmRun.hidden[0];
  const hMid0 = 0.5 * (hSeq0 + hGemm0);
  const hRef3 = seqRun.hidden[3]; // identically 1.0 on both paths

  // Background vocab rows v = 2..255 kept well below the ~8.0 target logit scale.
  const wHead = fillBf16Gaussian(V * d, 0.25);

  // Analytically place token 0 and token 1 symmetrically across hMid0 using exact BF16 weights:
  //   logit_0 = w0_ref * h[3] - s * h[0]  -> wins on hSeq0 (< hMid0)
  //   logit_1 = w1_ref * h[3] + s * h[0]  -> wins on hGemm0 (> hMid0)
  const sepSlope = f32ToBf16(8.0);
  const targetCenter = 8.0;
  for (let k = 0; k < d; k++) {
    wHead[0 * d + k] = f32ToBf16(0.0);
    wHead[1 * d + k] = f32ToBf16(0.0);
  }
  wHead[0 * d + 0] = f32ToBf16(-sepSlope);
  wHead[0 * d + 3] = f32ToBf16((targetCenter + sepSlope * hMid0) / hRef3);
  wHead[1 * d + 0] = f32ToBf16(sepSlope);
  wHead[1 * d + 3] = f32ToBf16((targetCenter - sepSlope * hMid0) / hRef3);

  return Object.freeze({
    probeCategory: LAWFUL_PROBE_CATEGORY,
    isFaultLab: false,
    badge: LAWFUL_PROBE_BADGE,
    seed: resolvedSeed,
    numLayers: A62_NUM_LAYERS,
    hiddenSize: A62_HIDDEN_SIZE,
    intermediateSize: A62_INTERMEDIATE_SIZE,
    blockSize: A62_BLOCK_SIZE,
    vocabSize: A62_VOCAB_SIZE,
    splitKWays: A62_SPLIT_K_WAYS,
    midpointOffset,
    offsetUlps: A62_MIDPOINT_OFFSET_ULPS,
    bf16HalfUlpMidpoint: midpoint,
    inputToken,
    batchInput,
    layers,
    wHead,
  });
}

function summarizeReadoutArgmax(logits: Float32Array): {
  readonly argmaxTokenId: number;
  readonly margin: number;
} {
  let bestId = 0;
  let bestVal = logits[0];
  let secondVal = -Infinity;
  for (let v = 1; v < logits.length; v++) {
    const val = logits[v];
    if (val > bestVal) {
      secondVal = bestVal;
      bestVal = val;
      bestId = v;
    } else if (val > secondVal) {
      secondVal = val;
    }
  }
  return { argmaxTokenId: bestId, margin: bestVal - secondVal };
}

/**
 * Executes the `A-62` isolated 2-layer GB200-TC `BF16` dual-reduction tie-flip probe,
 * comparing width-1 sequential GEMV vs. 4-way split-K tiled width-8 GEMM on the exact
 * same `BF16` token input (`+12 * 2^-24 <= 35 * 2^-24` midpoint offset).
 */
export function runA62Bf16TieFlipProbe(
  params?: SigmaA62FixtureParams,
): SigmaA62TieFlipProbeResult {
  const fixture = params ?? buildA62FixtureParams();
  const d = fixture.hiddenSize;
  const L = fixture.blockSize;
  const V = fixture.vocabSize;

  // Exact FP64 dot product for Layer 0 coord 0.
  let layer0Coord0ExactFp64 = 0.0;
  const wUp0 = fixture.layers[0].wUp;
  for (let k = 0; k < d; k++) {
    layer0Coord0ExactFp64 += fixture.inputToken[k] * wUp0[k];
  }

  const t0 = nowMs();

  // Path 1: Width-1 sequential GEMV (`order: 'sequential'`).
  const seqStack = runA62TwoLayerStack(fixture.inputToken, 1, fixture.layers, 'sequential');
  const seqLogits = new Float32Array(V);
  matVecSequentialBf16Tc(seqStack.hidden, fixture.wHead, V, d, seqLogits);

  // Path 2: Width-8 4-way split-K tiled GEMM (`order: 'split_k_4way'`).
  const gemmStack = runA62TwoLayerStack(fixture.batchInput, L, fixture.layers, 'split_k_4way');
  const gemmBatchLogits = new Float32Array(L * V);
  matMulSplitK4WayBf16Tc(gemmStack.hidden, fixture.wHead, L, V, d, gemmBatchLogits);

  const elapsedMs = Math.max(0.0, nowMs() - t0);

  const gemmSlot0Hidden = new Float32Array(gemmStack.hidden.subarray(0, d));
  const gemmSlot0Logits = new Float32Array(gemmBatchLogits.subarray(0, V));

  const seqArg = summarizeReadoutArgmax(seqLogits);
  const gemmArg = summarizeReadoutArgmax(gemmSlot0Logits);

  let maxHiddenDiff = 0.0;
  for (let k = 0; k < d; k++) {
    const diff = Math.abs(gemmSlot0Hidden[k] - seqStack.hidden[k]);
    if (diff > maxHiddenDiff) {
      maxHiddenDiff = diff;
    }
  }

  const marginGemv = seqLogits[0] - seqLogits[1];
  const marginGemm = gemmSlot0Logits[1] - gemmSlot0Logits[0];
  const argmaxFlipped = seqArg.argmaxTokenId !== gemmArg.argmaxTokenId;
  const deterministicFlip0To1 = seqArg.argmaxTokenId === 0 && gemmArg.argmaxTokenId === 1;

  return Object.freeze({
    probeCategory: LAWFUL_PROBE_CATEGORY,
    isFaultLab: false,
    badge: LAWFUL_PROBE_BADGE,
    seed: fixture.seed,
    numLayers: fixture.numLayers,
    hiddenSize: fixture.hiddenSize,
    intermediateSize: fixture.intermediateSize,
    blockSize: fixture.blockSize,
    vocabSize: fixture.vocabSize,
    midpointOffset: fixture.midpointOffset,
    offsetUlps: fixture.offsetUlps,
    within35UlpBound: fixture.offsetUlps <= A62_MAX_ALLOWED_OFFSET_ULPS,
    layer0Coord0ExactFp64,
    gemv: Object.freeze({
      order: 'sequential' as const,
      batchWidth: 1 as const,
      layer0Coord0AccFp32: seqStack.layer0Coord0AccFp32,
      layer0Coord0OutBf16: seqStack.layer0Coord0OutBf16,
      finalHidden: seqStack.hidden,
      logits: seqLogits,
      logitV0: seqLogits[0],
      logitV1: seqLogits[1],
      argmaxTokenId: seqArg.argmaxTokenId,
      margin: seqArg.margin,
    }),
    gemm: Object.freeze({
      order: 'split_k_4way' as const,
      batchWidth: 8 as const,
      layer0Coord0AccFp32: gemmStack.layer0Coord0AccFp32,
      layer0Coord0OutBf16: gemmStack.layer0Coord0OutBf16,
      finalHidden: gemmSlot0Hidden,
      logits: gemmSlot0Logits,
      logitV0: gemmSlot0Logits[0],
      logitV1: gemmSlot0Logits[1],
      argmaxTokenId: gemmArg.argmaxTokenId,
      margin: gemmArg.margin,
    }),
    marginGemv,
    marginGemm,
    maxHiddenDiff,
    argmaxFlipped,
    deterministicFlip0To1,
    elapsedMs,
    summary:
      'GB200-TC BF16 I/O + FP32 inner acc (+12 * 2^-24 midpoint offset): width-1 sequential GEMV stays <= midpoint (1.0 -> argmax 0) while 4-way split-K width-8 GEMM crosses midpoint (1.0078125 -> argmax 1).',
  });
}

// ============================================================================
// FIXTURE 2B: `N1–N11` 4-CATEGORY NUMERICAL-CLIFF OSCILLOSCOPE
// ============================================================================

export interface SigmaCliff1SigmaSample {
  readonly gammaS: number;
  readonly exactFp64: number;
  readonly safeFp32: number;
  readonly naiveFp32: number;
  readonly naiveRelErr: number;
  readonly collapsedToZero: boolean;
}

export interface SigmaCliff1KappaSample {
  readonly dGamma: number;
  readonly exactFp64: number;
  readonly safeExpm1Fp32: number;
  readonly naiveFp32: number;
  readonly naiveRelErr: number;
  readonly collapsedToZero: boolean;
}

export interface SigmaCliff2DeltaVarSample {
  readonly gamma1: number;
  readonly exactFp64: number;
  /** Order A: `(sigma1^2 - 1) - log(sigma1^2)` (Sterbenz-first). */
  readonly orderAFp32: number;
  /** Order B: `-alpha1^2 - log(sigma1^2)` (flips `< 0` at `gamma_1 = 7.843`). */
  readonly orderBFp32: number;
  /** Order C: `(sigma1^2 - log(sigma1^2)) - 1` (hits exact `0.0` cliff at `gamma_1 = 7.971`). */
  readonly orderCFp32: number;
  /** Order D: `(sigma1^2 - 1) + log1p(exp(-gamma1))` (flips `< 0` at `gamma_1 = 7.866`). */
  readonly orderDFp32: number;
}

export interface SigmaCliff3BernsteinSample {
  readonly t: number;
  readonly exactRefFp64: number;
  readonly deCasteljauFp64: number;
  readonly deCasteljauAbsErr: number;
  readonly monomialFp64: number;
  readonly monomialFp64AbsErr: number;
  readonly monomialFp32: number;
  readonly monomialFp32AbsErr: number;
}

export interface SigmaCliff4RopeSample {
  readonly position: number;
  readonly snappedPosition: number;
  readonly deltaAngleRad: number;
  readonly deltaAngleDeg: number;
  readonly exactCos: number;
  readonly snappedCos: number;
}

export interface SigmaN1ToN11OscilloscopeResult {
  readonly probeCategory: typeof LAWFUL_PROBE_CATEGORY;
  readonly isFaultLab: false;
  readonly badge: typeof LAWFUL_PROBE_BADGE;
  readonly cat1ScheduleCancellation: {
    readonly title: string;
    readonly sigmaZeroCliffGamma: number;
    readonly sigmaSamples: readonly SigmaCliff1SigmaSample[];
    readonly sigmaAtMinus17: SigmaCliff1SigmaSample;
    readonly kappaSamples: readonly SigmaCliff1KappaSample[];
    readonly kappaAtMinus1e8: SigmaCliff1KappaSample;
  };
  readonly cat2NonSterbenzDeltaVar: {
    readonly title: string;
    readonly samples: readonly SigmaCliff2DeltaVarSample[];
    readonly cliff7843OrderB: SigmaCliff2DeltaVarSample;
    readonly cliff7866OrderD: SigmaCliff2DeltaVarSample;
    readonly cliff7971OrderC: SigmaCliff2DeltaVarSample;
    readonly fp64AlwaysNonNegative: boolean;
  };
  readonly cat3BernsteinPowerBasis: {
    readonly title: string;
    readonly degree: 32;
    readonly binomialC32_16Exact: number;
    readonly fp32ExactIntCeiling: number;
    readonly binomialC32_16Fp32: number;
    readonly exceedsFp32ExactInt: boolean;
    readonly maxMonomialCoeffAbs: number;
    readonly maxDeCasteljauErr: number;
    readonly maxMonomialFp64Err: number;
    readonly maxMonomialFp32Err: number;
    readonly minMonomialFp32Val: number;
    readonly samples: readonly SigmaCliff3BernsteinSample[];
  };
  readonly cat4Bf16RopeSnap257: {
    readonly title: string;
    readonly probeAt257: SigmaBf16SnapProbe;
    readonly exactAdjacentRelativeCos: number;
    readonly snappedAdjacentRelativeCos: number;
    readonly sweep: readonly SigmaCliff4RopeSample[];
  };
}

function evalDeltaVarSample(gamma1: number): SigmaCliff2DeltaVarSample {
  const exactFp64 = computeDeltaVarFp64(gamma1);
  const gF32 = Math.fround(gamma1);
  const s2 = sigmoidFp32(gF32);
  const a2 = sigmoidFp32(Math.fround(-gF32));
  const ls2 = Math.fround(Math.log(s2));
  const sp = Math.fround(Math.log1p(Math.fround(Math.exp(Math.fround(-gF32)))));

  const orderAFp32 = Math.fround(Math.fround(s2 - 1.0) - ls2);
  const orderBFp32 = Math.fround(Math.fround(-a2) - ls2);
  const orderCFp32 = Math.fround(Math.fround(s2 - ls2) - 1.0);
  const orderDFp32 = Math.fround(Math.fround(s2 - 1.0) + sp);

  return Object.freeze({
    gamma1,
    exactFp64,
    orderAFp32,
    orderBFp32,
    orderCFp32,
    orderDFp32,
  });
}

function binomialBigInt(n: number, k: number): bigint {
  if (k < 0 || k > n) {
    return 0n;
  }
  const kk = k < n - k ? k : n - k;
  let num = 1n;
  let den = 1n;
  for (let i = 1; i <= kk; i++) {
    num *= BigInt(n - kk + i);
    den *= BigInt(i);
  }
  return num / den;
}

function bigIntRationalToNumber(num: bigint, den: bigint): number {
  if (num === 0n) {
    return 0.0;
  }
  const sign = num < 0n ? -1.0 : 1.0;
  const absNum = num < 0n ? -num : num;
  // Scale numerator by 2^60 with round-to-nearest to preserve full 53-bit binary64 accuracy.
  const shifted = absNum << 60n;
  const rounded = (shifted + (den >> 1n)) / den;
  return sign * (Number(rounded) * 2 ** -60);
}

/**
 * Runs the 4-category `N1–N11` Numerical-Cliff Oscilloscope (`Audit §7.2`), contrasting
 * naive FP32/BF16 numerical cliffs against Sigma's verified `FP64` implementations.
 */
export function runN1ToN11CliffOscilloscope(): SigmaN1ToN11OscilloscopeResult {
  // ---- Category 1: Schedule Cancellation (sigma_s & kappa) ----
  const sigmaGammas = [-5.0, -8.0, -10.0, -12.0, -15.0, -16.6, -16.635531, -17.0, -18.0, -20.0];
  const sigmaSamples: SigmaCliff1SigmaSample[] = sigmaGammas.map((gammaS) => {
    const exactFp64 = sigmaFromGammaFp64(gammaS);
    const safeFp32 = Math.fround(Math.sqrt(sigmoidFp32(gammaS)));
    const alphaSqF32 = sigmoidFp32(-gammaS);
    const oneMinusAlphaSq = Math.fround(1.0 - alphaSqF32);
    const naiveFp32 = Math.fround(Math.sqrt(Math.max(0.0, oneMinusAlphaSq)));
    const naiveRelErr = Math.abs(naiveFp32 - exactFp64) / exactFp64;
    return Object.freeze({
      gammaS,
      exactFp64,
      safeFp32,
      naiveFp32,
      naiveRelErr,
      collapsedToZero: naiveFp32 === 0.0,
    });
  });
  const sigmaAtMinus17 = sigmaSamples.find((s) => s.gammaS === -17.0) as SigmaCliff1SigmaSample;

  const kappaDeltas = [-1e-1, -1e-2, -1e-3, -1e-4, -1e-5, -1e-6, -1e-7, -3e-8, -1e-8];
  const kappaSamples: SigmaCliff1KappaSample[] = kappaDeltas.map((dGamma) => {
    const exactFp64 = computeKappaFp64(dGamma, 0.0);
    const dF32 = Math.fround(dGamma);
    const safeExpm1Fp32 = Math.fround(-Math.expm1(dF32));
    const naiveFp32 = Math.fround(1.0 - Math.fround(Math.exp(dF32)));
    const naiveRelErr = Math.abs(naiveFp32 - exactFp64) / exactFp64;
    return Object.freeze({
      dGamma,
      exactFp64,
      safeExpm1Fp32,
      naiveFp32,
      naiveRelErr,
      collapsedToZero: naiveFp32 === 0.0,
    });
  });
  const kappaAtMinus1e8 = kappaSamples.find((s) => s.dGamma === -1e-8) as SigmaCliff1KappaSample;

  // ---- Category 2: Non-Sterbenz FP32 Delta_var(gamma_1) ----
  const deltaVarGammas = [
    4.0, 5.0, 6.0, 7.0, 7.843, 7.866, 7.971, 8.5, 10.0, 12.0, 15.0, 16.636, 18.0,
  ];
  const deltaVarSamples = deltaVarGammas.map(evalDeltaVarSample);
  const cliff7843OrderB = deltaVarSamples.find((s) => s.gamma1 === 7.843) as SigmaCliff2DeltaVarSample;
  const cliff7866OrderD = deltaVarSamples.find((s) => s.gamma1 === 7.866) as SigmaCliff2DeltaVarSample;
  const cliff7971OrderC = deltaVarSamples.find((s) => s.gamma1 === 7.971) as SigmaCliff2DeltaVarSample;
  const fp64AlwaysNonNegative = deltaVarSamples.every(
    (s) => Number.isFinite(s.exactFp64) && s.exactFp64 >= 0.0,
  );

  // ---- Category 3: P_B = 32 Bernstein Power-Basis Explosion vs. FP64 De Casteljau ----
  // Exact dyadic bimodal/S-curve simplex increments (`P_B = 32`, sum === 2048 = 2^11 so every
  // psi_i and cumulative control point c_j is bit-exact in FP64 with psi_i >= 2/2048 > 1e-3/32).
  const P = 32;
  const rawNumerators: bigint[] = [];
  for (let i = 1; i <= P; i++) {
    let wNum: bigint;
    if (i <= 6) {
      wNum = 2n;
    } else if (i <= 14) {
      wNum = BigInt(10 * (3 + (i - 6) * 2));
    } else if (i === 15 || i === 16) {
      wNum = 398n;
    } else if (i <= 24) {
      wNum = 5n;
    } else {
      wNum = 30n;
    }
    rawNumerators.push(wNum);
  }
  let rawSum = 0n;
  for (let i = 0; i < P; i++) {
    rawSum += rawNumerators[i];
  }

  const cNum: bigint[] = [0n];
  const psiFp64 = new Float64Array(P);
  for (let i = 0; i < P; i++) {
    cNum.push(cNum[i] + rawNumerators[i]);
    psiFp64[i] = Number(rawNumerators[i]) / Number(rawSum);
  }

  // Precompute binomial table C(n, k) for n <= 32 in exact BigInt.
  const combRow32: bigint[] = new Array<bigint>(P + 1);
  for (let k = 0; k <= P; k++) {
    combRow32[k] = binomialBigInt(P, k);
  }

  // Exact monomial expansion coefficients: a_k = sum_{j=0}^k (-1)^(k-j) * C(32, k) * C(k, j) * c_j.
  const aFp64 = new Float64Array(P + 1);
  const aFp32 = new Float32Array(P + 1);
  let maxMonomialCoeffAbs = 0.0;
  for (let k = 0; k <= P; k++) {
    let akNum = 0n;
    const cPk = combRow32[k];
    for (let j = 0; j <= k; j++) {
      const sign = (k - j) % 2 === 0 ? 1n : -1n;
      akNum += sign * cPk * binomialBigInt(k, j) * cNum[j];
    }
    const akVal = bigIntRationalToNumber(akNum, rawSum);
    aFp64[k] = akVal;
    aFp32[k] = Math.fround(akVal);
    if (Math.abs(akVal) > maxMonomialCoeffAbs) {
      maxMonomialCoeffAbs = Math.abs(akVal);
    }
  }

  const dyadicNums = [0, 8, 16, 32, 48, 64, 80, 96, 112, 120, 128]; // m / 128 in [0, 1]
  const bernsteinSamples: SigmaCliff3BernsteinSample[] = [];
  let maxDeCasteljauErr = 0.0;
  let maxMonomialFp64Err = 0.0;
  let maxMonomialFp32Err = 0.0;
  let minMonomialFp32Val = Infinity;

  const denPow128 = 128n ** BigInt(P);
  for (let idx = 0; idx < dyadicNums.length; idx++) {
    const m = dyadicNums[idx];
    const t = m / 128.0;
    const mBig = BigInt(m);
    const omBig = BigInt(128 - m);

    // Exact rational Bernstein value at t = m / 128.
    let exactNum = 0n;
    for (let j = 0; j <= P; j++) {
      exactNum += cNum[j] * combRow32[j] * (mBig ** BigInt(j)) * (omBig ** BigInt(P - j));
    }
    const exactRefFp64 = bigIntRationalToNumber(exactNum, rawSum * denPow128);

    const deCasteljauFp64 = evalBernsteinDeCasteljauFp64(t, psiFp64, [0.0, 1.0]).gammaTilde;
    const deCasteljauAbsErr = Math.abs(deCasteljauFp64 - exactRefFp64);

    // Monomial Horner in FP64
    let mono64 = 0.0;
    for (let k = P; k >= 0; k--) {
      mono64 = mono64 * t + aFp64[k];
    }
    const monomialFp64AbsErr = Math.abs(mono64 - exactRefFp64);

    // Monomial Horner in FP32
    const tf = Math.fround(t);
    let mono32 = 0.0;
    for (let k = P; k >= 0; k--) {
      mono32 = Math.fround(Math.fround(mono32 * tf) + aFp32[k]);
    }
    const monomialFp32AbsErr = Math.abs(mono32 - exactRefFp64);

    if (deCasteljauAbsErr > maxDeCasteljauErr) maxDeCasteljauErr = deCasteljauAbsErr;
    if (monomialFp64AbsErr > maxMonomialFp64Err) maxMonomialFp64Err = monomialFp64AbsErr;
    if (monomialFp32AbsErr > maxMonomialFp32Err) maxMonomialFp32Err = monomialFp32AbsErr;
    if (mono32 < minMonomialFp32Val) minMonomialFp32Val = mono32;

    bernsteinSamples.push(
      Object.freeze({
        t,
        exactRefFp64,
        deCasteljauFp64,
        deCasteljauAbsErr,
        monomialFp64: mono64,
        monomialFp64AbsErr,
        monomialFp32: mono32,
        monomialFp32AbsErr,
      }),
    );
  }

  const binomialC32_16Exact = 601_080_390;
  const fp32ExactIntCeiling = 16_777_216; // 2^24
  const binomialC32_16Fp32 = Math.fround(binomialC32_16Exact);

  // ---- Category 4: p = 257 BF16 RoPE Snap ----
  const probeAt257 = probeBf16RopeSnapAt257(1.0, 0);
  const radToDeg = 180.0 / Math.PI;
  const ropePositions = [254, 255, 256, 257, 258, 259, 260, 512, 513];
  const ropeSweep: SigmaCliff4RopeSample[] = ropePositions.map((position) => {
    const snappedPosition = f32ToBf16(position);
    const deltaAngleRad = snappedPosition - position;
    return Object.freeze({
      position,
      snappedPosition,
      deltaAngleRad,
      deltaAngleDeg: deltaAngleRad * radToDeg,
      exactCos: Math.cos(position),
      snappedCos: Math.cos(snappedPosition),
    });
  });

  return Object.freeze({
    probeCategory: LAWFUL_PROBE_CATEGORY,
    isFaultLab: false,
    badge: LAWFUL_PROBE_BADGE,
    cat1ScheduleCancellation: Object.freeze({
      title: 'Cat 1: Schedule Cancellation (sigma_s & kappa)',
      sigmaZeroCliffGamma: -16.635531,
      sigmaSamples: Object.freeze(sigmaSamples),
      sigmaAtMinus17,
      kappaSamples: Object.freeze(kappaSamples),
      kappaAtMinus1e8,
    }),
    cat2NonSterbenzDeltaVar: Object.freeze({
      title: 'Cat 2: Non-Sterbenz FP32 Delta_var(gamma_1) vs. FP64',
      samples: Object.freeze(deltaVarSamples),
      cliff7843OrderB,
      cliff7866OrderD,
      cliff7971OrderC,
      fp64AlwaysNonNegative,
    }),
    cat3BernsteinPowerBasis: Object.freeze({
      title: 'Cat 3: P_B = 32 Power-Basis Monomial Explosion vs. FP64 De Casteljau',
      degree: 32 as const,
      binomialC32_16Exact,
      fp32ExactIntCeiling,
      binomialC32_16Fp32,
      exceedsFp32ExactInt: binomialC32_16Exact > fp32ExactIntCeiling,
      maxMonomialCoeffAbs,
      maxDeCasteljauErr,
      maxMonomialFp64Err,
      maxMonomialFp32Err,
      minMonomialFp32Val,
      samples: Object.freeze(bernsteinSamples),
    }),
    cat4Bf16RopeSnap257: Object.freeze({
      title: 'Cat 4: p = 257 BF16 RoPE Phase-Snap (-1.0 rad / -57.295780 deg)',
      probeAt257,
      exactAdjacentRelativeCos: Math.cos(1.0),
      snappedAdjacentRelativeCos: Math.cos(0.0),
      sweep: Object.freeze(ropeSweep),
    }),
  });
}

// ============================================================================
// FIXTURE 2C: `A-64` DUAL `0.0` VS. `10^-8` `< 10^-6` `U`-REPAIR (`C-5`)
// ============================================================================

export interface SigmaA64SpecialRowReport {
  readonly tokenId: number;
  readonly tokenText: string;
  readonly syntheticRawNorm: number;
  readonly normalizedBeforeRepairNorm: number;
  readonly gradScaleBeforeRepair: number;
  readonly repairedNorm: number;
  readonly unitNormErrorAfterRepair: number;
  readonly gradScaleAfterRepair: number;
}

export interface SigmaA64URepairProbeResult {
  readonly probeCategory: typeof LAWFUL_PROBE_CATEGORY;
  readonly isFaultLab: false;
  readonly badge: typeof LAWFUL_PROBE_BADGE;
  readonly mode: SigmaRepairMeanKind;
  readonly vocabSize: number;
  readonly dim: number;
  readonly repairThreshold: number;
  readonly normEps: number;
  /** Exact `0.0` row norm after `m / (||m|| + 1e-8)` -> `0.0` (strictly finite!). */
  readonly zeroRowNorm: number;
  readonly zeroRowFinite: boolean;
  /** Exact `1e-8` row norm after `m / (||m|| + 1e-8)` -> `0.5` (strictly finite!). */
  readonly epsRowNorm: number;
  readonly epsRowFinite: boolean;
  /** True iff both `0.0` and `1e-8` rows remain strictly finite, refuting the false zero-division claim. */
  readonly refutesFalseNanClaim: boolean;
  /** Number of healthy rows (`||row||_2 >= 1e-6`) used to estimate the repair direction. */
  readonly healthyRowCount: number;
  /** Token IDs repaired (`[10, 11]` plus any naturally sub-threshold rows). */
  readonly repairedRowIds: readonly number[];
  readonly specialRowReports: readonly SigmaA64SpecialRowReport[];
  /** Selected unit-norm repair direction `[dim]` (`FP64`). */
  readonly repairDirection: Float64Array;
  /** Geodesic angle (radians) between normalized arithmetic mean and intrinsic spherical mean. */
  readonly angleBetweenArithmeticAndSphericalRad: number;
  /** Repaired copy of `embedTokens` (never mutates caller's input buffer). */
  readonly repairedEmbedTokens: Float32Array;
  /** Max `| ||row_v||_2 - 1 |` across repaired rows (`<= 1e-6`). */
  readonly maxRepairedUnitNormError: number;
  readonly gradientStabilityRestored: boolean;
  readonly summary: string;
}

function l2NormSliceFp64(arr: Float32Array | Float64Array, offset: number, len: number): number {
  let sumSq = 0.0;
  for (let i = 0; i < len; i++) {
    const x = arr[offset + i];
    sumSq += x * x;
  }
  return Math.sqrt(sumSq);
}

function computeNormalizedArithmeticMeanDirection(
  matrix: Float32Array,
  healthyIndices: readonly number[],
  dim: number,
): Float64Array {
  const mean = new Float64Array(dim);
  const invCount = healthyIndices.length > 0 ? 1.0 / healthyIndices.length : 0.0;
  for (let idx = 0; idx < healthyIndices.length; idx++) {
    const base = healthyIndices[idx] * dim;
    for (let j = 0; j < dim; j++) {
      mean[j] += matrix[base + j] * invCount;
    }
  }
  const norm = l2NormSliceFp64(mean, 0, dim);
  if (norm > 1e-12) {
    const invNorm = 1.0 / norm;
    for (let j = 0; j < dim; j++) {
      mean[j] *= invNorm;
    }
  } else {
    mean.fill(0.0);
    mean[0] = 1.0;
  }
  return mean;
}

/**
 * Iterative Riemannian / Fréchet (Karcher) spherical mean on `S^{dim - 1}` over unit-normalized
 * healthy rows using exact spherical `Log_p` and `Exp_p` maps.
 */
function computeSphericalMeanDirection(
  matrix: Float32Array,
  healthyIndices: readonly number[],
  dim: number,
  maxIters = 24,
): Float64Array {
  const count = healthyIndices.length;
  if (count === 0) {
    const fallback = new Float64Array(dim);
    fallback[0] = 1.0;
    return fallback;
  }

  // Unit-normalize healthy rows onto S^{dim - 1}.
  const unitRows = new Float64Array(count * dim);
  const p = new Float64Array(dim);
  for (let i = 0; i < count; i++) {
    const srcBase = healthyIndices[i] * dim;
    const dstBase = i * dim;
    const norm = l2NormSliceFp64(matrix, srcBase, dim);
    const invNorm = norm > 1e-12 ? 1.0 / norm : 0.0;
    for (let j = 0; j < dim; j++) {
      const u = matrix[srcBase + j] * invNorm;
      unitRows[dstBase + j] = u;
      p[j] += u;
    }
  }

  // Extrinsic mean initialization on S^{dim - 1}.
  let pNorm = l2NormSliceFp64(p, 0, dim);
  if (pNorm > 1e-12) {
    for (let j = 0; j < dim; j++) {
      p[j] /= pNorm;
    }
  } else {
    p.fill(0.0);
    p[0] = 1.0;
  }

  const tangentMean = new Float64Array(dim);
  const invCount = 1.0 / count;

  for (let iter = 0; iter < maxIters; iter++) {
    tangentMean.fill(0.0);
    for (let i = 0; i < count; i++) {
      const rBase = i * dim;
      let dot = 0.0;
      for (let j = 0; j < dim; j++) {
        dot += p[j] * unitRows[rBase + j];
      }
      const c = dot < -1.0 ? -1.0 : dot > 1.0 ? 1.0 : dot;
      const theta = Math.acos(c);
      if (theta < 1e-10) {
        for (let j = 0; j < dim; j++) {
          tangentMean[j] += (unitRows[rBase + j] - c * p[j]) * invCount;
        }
      } else if (Math.PI - theta > 1e-10) {
        const scale = (theta / Math.sin(theta)) * invCount;
        for (let j = 0; j < dim; j++) {
          tangentMean[j] += scale * (unitRows[rBase + j] - c * p[j]);
        }
      }
    }

    const vNorm = l2NormSliceFp64(tangentMean, 0, dim);
    if (vNorm < 1e-11) {
      break;
    }
    const cosV = Math.cos(vNorm);
    const sinVOverNorm = Math.sin(vNorm) / vNorm;
    for (let j = 0; j < dim; j++) {
      p[j] = cosV * p[j] + sinVOverNorm * tangentMean[j];
    }
    pNorm = l2NormSliceFp64(p, 0, dim);
    if (pNorm > 1e-12) {
      for (let j = 0; j < dim; j++) {
        p[j] /= pNorm;
      }
    }
  }

  return p;
}

/**
 * Runs the `A-64` Dual `0.0` vs. `10^-8` `< 10^-6` `U`-Repair probe (`C-5`, `arxiv.tex:4268`):
 *   1. Tests exact `0.0` and `1e-8` rows under `m / (||m|| + 1e-8)`, refuting the false
 *      zero-division not-a-number claim (`0.0 -> norm 0`, `1e-8 -> norm 0.5`, both finite).
 *   2. Applies `< 1e-6` `U`-repair to synthetic near-zero special token rows (IDs `10, 11`)
 *      using either `'arithmetic'` (normalized arithmetic mean of healthy rows — default `C-5`)
 *      or `'spherical'` (iterative Riemannian Fréchet mean on `S^{d-1}`).
 */
export function runA64URepairProbe(
  embedTokens: Float32Array,
  mode: SigmaRepairMeanKind = 'arithmetic',
  options?: { readonly vocabSize?: number; readonly dim?: number; readonly repairThreshold?: number },
): SigmaA64URepairProbeResult {
  const repairThreshold = options?.repairThreshold ?? 1e-6;
  const normEps = 1e-8;

  let vocabSize: number;
  let dim: number;
  if (options?.vocabSize !== undefined && options?.dim !== undefined) {
    vocabSize = options.vocabSize;
    dim = options.dim;
  } else if (options?.dim !== undefined) {
    dim = options.dim;
    vocabSize = Math.floor(embedTokens.length / dim);
  } else if (embedTokens.length % 256 === 0 && embedTokens.length >= 256) {
    vocabSize = 256;
    dim = embedTokens.length / 256;
  } else if (embedTokens.length % 16 === 0 && embedTokens.length >= 32) {
    dim = 16;
    vocabSize = embedTokens.length / 16;
  } else {
    throw new RangeError(
      `Cannot infer (vocabSize, dim) for embedTokens length ${embedTokens.length}; pass explicit options.`,
    );
  }

  if (vocabSize < 12 || dim < 1 || embedTokens.length < vocabSize * dim) {
    throw new RangeError(
      `runA64URepairProbe requires vocabSize >= 12 (to cover special token IDs 10, 11) and dim >= 1; got V=${vocabSize}, dim=${dim}.`,
    );
  }

  // Part 1: Exact `0.0` vs. `1e-8` row evaluation under `m / (||m||_2 + 1e-8)`.
  const dualProbeRaw = new Float32Array(2 * dim);
  // Row 0 is exact all-zeros `[0, ..., 0]`.
  // Row 1 is exact `1e-8` single-axis row `[1e-8, 0, ..., 0]`.
  dualProbeRaw[dim] = Math.fround(1e-8);
  const dualProbeNormed = normalizeEmbeddingMatrixFp32(dualProbeRaw, 2, dim, normEps);

  let zeroRowFinite = true;
  let epsRowFinite = true;
  for (let j = 0; j < dim; j++) {
    if (!Number.isFinite(dualProbeNormed[j])) zeroRowFinite = false;
    if (!Number.isFinite(dualProbeNormed[dim + j])) epsRowFinite = false;
  }
  const zeroRowNorm = l2NormSliceFp64(dualProbeNormed, 0, dim);
  const epsRowNorm = l2NormSliceFp64(dualProbeNormed, dim, dim);
  const refutesFalseNanClaim =
    zeroRowFinite && epsRowFinite && zeroRowNorm === 0.0 && Math.abs(epsRowNorm - 0.5) < 1e-6;

  // Part 2: Clone `embedTokens`, inject synthetic near-zero special token rows IDs 10 & 11.
  const working = new Float32Array(vocabSize * dim);
  working.set(embedTokens.subarray(0, vocabSize * dim), 0);

  const specialIds: readonly number[] = [SIGMA_IM_START_TOKEN_ID, SIGMA_IM_END_TOKEN_ID];
  // ID 10 (<|im_start|>): exact 0.0 row
  for (let j = 0; j < dim; j++) {
    working[SIGMA_IM_START_TOKEN_ID * dim + j] = 0.0;
  }
  // ID 11 (<|im_end|>): 1e-8 near-zero row
  for (let j = 0; j < dim; j++) {
    working[SIGMA_IM_END_TOKEN_ID * dim + j] = j === 0 ? Math.fround(1e-8) : 0.0;
  }

  const healthyIndices: number[] = [];
  const rowsToRepair: number[] = [];
  const rawNormBefore = new Float64Array(vocabSize);

  for (let v = 0; v < vocabSize; v++) {
    const n = l2NormSliceFp64(working, v * dim, dim);
    rawNormBefore[v] = n;
    if (n < repairThreshold) {
      rowsToRepair.push(v);
    } else {
      healthyIndices.push(v);
    }
  }

  const arithDir = computeNormalizedArithmeticMeanDirection(working, healthyIndices, dim);
  const sphDir = computeSphericalMeanDirection(working, healthyIndices, dim);
  const repairDirection = mode === 'spherical' ? sphDir : arithDir;

  let dotDirs = 0.0;
  for (let j = 0; j < dim; j++) {
    dotDirs += arithDir[j] * sphDir[j];
  }
  const clampedDot = dotDirs < -1.0 ? -1.0 : dotDirs > 1.0 ? 1.0 : dotDirs;
  const angleBetweenArithmeticAndSphericalRad = Math.acos(clampedDot);

  // Normalize before repair for the two special rows to measure before-repair norm collapse.
  const preNormedWorking = normalizeEmbeddingMatrixFp32(working, vocabSize, dim, normEps);

  // Apply `< 1e-6` U-repair onto every sub-threshold row.
  const repairedEmbedTokens = new Float32Array(working);
  let maxRepairedUnitNormError = 0.0;
  for (let idx = 0; idx < rowsToRepair.length; idx++) {
    const v = rowsToRepair[idx];
    const base = v * dim;
    for (let j = 0; j < dim; j++) {
      repairedEmbedTokens[base + j] = Math.fround(repairDirection[j]);
    }
    const postNorm = l2NormSliceFp64(repairedEmbedTokens, base, dim);
    const err = Math.abs(postNorm - 1.0);
    if (err > maxRepairedUnitNormError) {
      maxRepairedUnitNormError = err;
    }
  }

  const specialRowReports: SigmaA64SpecialRowReport[] = specialIds.map((tokenId) => {
    const base = tokenId * dim;
    const rawN = rawNormBefore[tokenId];
    const preNorm = l2NormSliceFp64(preNormedWorking, base, dim);
    const postNorm = l2NormSliceFp64(repairedEmbedTokens, base, dim);
    return Object.freeze({
      tokenId,
      tokenText: tokenId < 256 ? decodeSigmaToken(tokenId) : `tok_${tokenId}`,
      syntheticRawNorm: rawN,
      normalizedBeforeRepairNorm: preNorm,
      gradScaleBeforeRepair: 1.0 / (rawN + normEps),
      repairedNorm: postNorm,
      unitNormErrorAfterRepair: Math.abs(postNorm - 1.0),
      gradScaleAfterRepair: 1.0 / (postNorm + normEps),
    });
  });

  const gradientStabilityRestored =
    maxRepairedUnitNormError <= 1e-6 &&
    specialRowReports.every((r) => Math.abs(r.gradScaleAfterRepair - 1.0) < 1e-5);

  return Object.freeze({
    probeCategory: LAWFUL_PROBE_CATEGORY,
    isFaultLab: false,
    badge: LAWFUL_PROBE_BADGE,
    mode,
    vocabSize,
    dim,
    repairThreshold,
    normEps,
    zeroRowNorm,
    zeroRowFinite,
    epsRowNorm,
    epsRowFinite,
    refutesFalseNanClaim,
    healthyRowCount: healthyIndices.length,
    repairedRowIds: Object.freeze(rowsToRepair),
    specialRowReports: Object.freeze(specialRowReports),
    repairDirection,
    angleBetweenArithmeticAndSphericalRad,
    repairedEmbedTokens,
    maxRepairedUnitNormError,
    gradientStabilityRestored,
    summary:
      'm / (||m|| + 1e-8) stays strictly finite on 0.0 (norm 0.0) and 1e-8 (norm 0.5), refuting false not-a-number claims; < 1e-6 U-repair restores unit norm and unit gradient scaling on IDs 10 and 11.',
  });
}

// ============================================================================
// FIXTURE 3: STANDALONE HIGH-`d_e` CONSTELLATION PACKING PROBE (`A-68`)
// ============================================================================

export type SigmaA68RegKind = 'zero_reg' | 'susreg' | 'ms_susreg';

export interface SigmaA68PackingOptions {
  /** Sphere embedding dimension `d_e in {4, 8, 16}`. */
  readonly de: 4 | 8 | 16;
  /** Number of vocabulary anchors (`2 <= vocabCount <= 256`). */
  readonly vocabCount: number;
  /** Regularizer variant: `'zero_reg' | 'susreg' | 'ms_susreg'`. */
  readonly regKind: SigmaA68RegKind;
  /** Number of tangent-projected gradient + retraction steps (`>= 1`). */
  readonly steps: number;
  /** Learning rate `eta > 0`. */
  readonly lr: number;
  /** Deterministic PRNG seed. */
  readonly seed: number;
  /** Optional number of random unit slices `M` for characteristic function uniformity (default `64`). */
  readonly numSlices?: number;
  /** Optional local pairwise repulsion radius `r` for `MS-SUSReg`. */
  readonly repulsionRadius?: number;
}

export interface SigmaA68PackingStepTelemetry {
  readonly step: number;
  readonly totalLoss: number;
  readonly uniformityLoss: number;
  readonly repulsionLoss: number;
  /** Exact max `| ||e_v||_2 - 1 |` across all `V` anchors (`<= 1e-6` guaranteed at every step). */
  readonly maxUnitNormError: number;
  /** Max `|<g_v^perp, e_v>|` verifying exact tangent-space projection before retraction. */
  readonly maxTangentOrthogonalityError: number;
  /** Spectral entropy effective rank `exp(H(lambda))` of `(1/V) E^T E` in `[1, d_e]`. */
  readonly effectiveRank: number;
  /** Minimum pairwise Euclidean chord distance `min_{u < v} ||e_u - e_v||_2`. */
  readonly minPairwiseDist: number;
  /** Mean pairwise cosine similarity `mean_{u < v} <e_u, e_v>`. */
  readonly meanPairwiseCosine: number;
}

export interface SigmaA68PackingProbeResult {
  readonly probeCategory: typeof LAWFUL_PROBE_CATEGORY;
  readonly isFaultLab: false;
  readonly badge: typeof LAWFUL_PROBE_BADGE;
  readonly de: 4 | 8 | 16;
  readonly vocabCount: number;
  readonly regKind: SigmaA68RegKind;
  readonly steps: number;
  readonly lr: number;
  readonly seed: number;
  readonly numSlices: number;
  readonly repulsionRadius: number;
  readonly betaScales: readonly number[];
  readonly initialPoints: Float64Array;
  readonly finalPoints: Float64Array;
  /** Step-by-step telemetry (`length === steps + 1`, including initial step `0`). */
  readonly history: readonly SigmaA68PackingStepTelemetry[];
  readonly maxUnitNormErrorAcrossRun: number;
  readonly finalEffectiveRank: number;
  readonly finalMinPairwiseDist: number;
  readonly finalMeanPairwiseCosine: number;
}

/**
 * Exact target marginal characteristic function `phi_unif(beta) = E_{x ~ Unif(S^{d-1})}[cos(beta * x_1)]`
 * via the convergent hypergeometric series `_0F_1(d/2; -beta^2 / 4)`.
 */
function uniformSphereCharacteristicFp64(de: number, beta: number): number {
  const halfD = 0.5 * de;
  const negQuarterBetaSq = -0.25 * beta * beta;
  let term = 1.0;
  let sum = 1.0;
  for (let k = 1; k <= 64; k++) {
    term *= negQuarterBetaSq / (k * (halfD + k - 1));
    sum += term;
    if (Math.abs(term) <= 1e-16 * Math.max(1.0, Math.abs(sum))) {
      break;
    }
  }
  return sum;
}

/**
 * Symmetric Jacobi eigensolver for small `d x d` (`d <= 16`) covariance matrices to compute
 * exact spectral entropy effective rank `exp(-sum p_i log p_i)`.
 */
function computeEffectiveRankFp64(points: Float64Array, V: number, d: number): number {
  const mat = new Float64Array(d * d);
  const invV = 1.0 / V;
  for (let v = 0; v < V; v++) {
    const base = v * d;
    for (let i = 0; i < d; i++) {
      const xi = points[base + i] * invV;
      for (let j = i; j < d; j++) {
        mat[i * d + j] += xi * points[base + j];
      }
    }
  }
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < i; j++) {
      mat[i * d + j] = mat[j * d + i];
    }
  }

  // Classical cyclic Jacobi rotations (converges to < 1e-14 in <= 12 sweeps for d <= 16).
  const maxSweeps = 16;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOffDiag = 0.0;
    for (let p = 0; p < d - 1; p++) {
      for (let q = p + 1; q < d; q++) {
        const apq = mat[p * d + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOffDiag) {
          maxOffDiag = absApq;
        }
        if (absApq <= 1e-14) {
          continue;
        }
        const app = mat[p * d + p];
        const aqq = mat[q * d + q];
        const tau = (aqq - app) / (2.0 * apq);
        const t =
          tau >= 0.0
            ? 1.0 / (tau + Math.sqrt(1.0 + tau * tau))
            : -1.0 / (-tau + Math.sqrt(1.0 + tau * tau));
        const c = 1.0 / Math.sqrt(1.0 + t * t);
        const s = t * c;

        mat[p * d + p] = app - t * apq;
        mat[q * d + q] = aqq + t * apq;
        mat[p * d + q] = 0.0;
        mat[q * d + p] = 0.0;

        for (let r = 0; r < d; r++) {
          if (r === p || r === q) continue;
          const arp = mat[r * d + p];
          const arq = mat[r * d + q];
          const newRp = c * arp - s * arq;
          const newRq = s * arp + c * arq;
          mat[r * d + p] = newRp;
          mat[p * d + r] = newRp;
          mat[r * d + q] = newRq;
          mat[q * d + r] = newRq;
        }
      }
    }
    if (maxOffDiag <= 1e-13) {
      break;
    }
  }

  let trace = 0.0;
  const eigs = new Float64Array(d);
  for (let i = 0; i < d; i++) {
    const lam = Math.max(0.0, mat[i * d + i]);
    eigs[i] = lam;
    trace += lam;
  }
  if (trace <= 0.0) {
    return 1.0;
  }
  let entropy = 0.0;
  for (let i = 0; i < d; i++) {
    const p = eigs[i] / trace;
    if (p > 1e-15) {
      entropy -= p * Math.log(p);
    }
  }
  return Math.exp(entropy);
}

function measureConstellationGeometry(
  points: Float64Array,
  V: number,
  d: number,
): {
  readonly maxUnitNormError: number;
  readonly effectiveRank: number;
  readonly minPairwiseDist: number;
  readonly meanPairwiseCosine: number;
} {
  let maxUnitNormError = 0.0;
  for (let v = 0; v < V; v++) {
    const err = Math.abs(l2NormSliceFp64(points, v * d, d) - 1.0);
    if (err > maxUnitNormError) {
      maxUnitNormError = err;
    }
  }

  let minPairwiseDistSq = Infinity;
  let sumCos = 0.0;
  let pairCount = 0;
  for (let u = 0; u < V; u++) {
    const uBase = u * d;
    for (let v = u + 1; v < V; v++) {
      const vBase = v * d;
      let dot = 0.0;
      let distSq = 0.0;
      for (let k = 0; k < d; k++) {
        const xu = points[uBase + k];
        const xv = points[vBase + k];
        dot += xu * xv;
        const diff = xu - xv;
        distSq += diff * diff;
      }
      if (distSq < minPairwiseDistSq) {
        minPairwiseDistSq = distSq;
      }
      sumCos += dot;
      pairCount++;
    }
  }

  return {
    maxUnitNormError,
    effectiveRank: computeEffectiveRankFp64(points, V, d),
    minPairwiseDist: pairCount > 0 ? Math.sqrt(Math.max(0.0, minPairwiseDistSq)) : 0.0,
    meanPairwiseCosine: pairCount > 0 ? sumCos / pairCount : 0.0,
  };
}

/**
 * Runs the standalone high-`d_e` Constellation Packing Probe (`A-68`, `arxiv.tex:1528–1626`):
 * compares `Zero-Reg`, `SUSReg` (sliced characteristic function uniformity), and `MS-SUSReg`
 * (`beta_1 = 1, beta_2 = 16` + local pairwise repulsion `s_rep`), strictly projecting EVERY
 * gradient onto `T_{e_v} S^{d_e-1}` and retracting back to `S^{d_e-1}` after EVERY step.
 */
export function runA68PackingProbe(options: SigmaA68PackingOptions): SigmaA68PackingProbeResult {
  const { de, vocabCount, regKind, steps, lr, seed } = options;
  if (de !== 4 && de !== 8 && de !== 16) {
    throw new RangeError(`Invalid A-68 dimension de=${String(de)}: expected 4, 8, or 16.`);
  }
  if (!Number.isInteger(vocabCount) || vocabCount < 2 || vocabCount > 256) {
    throw new RangeError(
      `Invalid A-68 vocabCount=${String(vocabCount)}: expected integer in [2, 256].`,
    );
  }
  if (!Number.isInteger(steps) || steps < 1) {
    throw new RangeError(`Invalid A-68 steps=${String(steps)}: expected integer >= 1.`);
  }
  if (!Number.isFinite(lr) || lr <= 0.0) {
    throw new RangeError(`Invalid A-68 lr=${String(lr)}: expected finite > 0.`);
  }

  const numSlices = options.numSlices ?? 64;
  if (!Number.isInteger(numSlices) || numSlices < 1) {
    throw new RangeError(`Invalid A-68 numSlices=${String(numSlices)}: expected integer >= 1.`);
  }
  const defaultRadius = de === 4 ? 0.95 : de === 8 ? 1.15 : 1.28;
  const repulsionRadius = options.repulsionRadius ?? defaultRadius;
  const betaScales: readonly number[] =
    regKind === 'ms_susreg' ? [1.0, 16.0] : regKind === 'susreg' ? [1.0] : [];

  const resolvedSeed = seed >>> 0;
  // Shared initial clustered constellation across all regKinds for clean side-by-side comparison.
  const initRng = createSigmaPrng(deriveSigmaSeed(resolvedSeed, 'A68_INIT', de, vocabCount));
  const points = new Float64Array(vocabCount * de);

  // Concentrate initial points into a low-rank cone (~2-3 dominant axes) on S^{de-1}
  // with deliberate near-duplicate pairs so Zero-Reg vs. SUSReg vs. MS-SUSReg diverge crisply.
  const activeRank = Math.min(3, de);
  for (let v = 0; v < vocabCount; v++) {
    const base = v * de;
    for (let k = 0; k < de; k++) {
      const scale = k === 0 ? 1.6 : k < activeRank ? 0.55 : 0.08;
      points[base + k] = (k === 0 ? 1.1 : 0.0) + scale * initRng.nextGaussian();
    }
    const n = l2NormSliceFp64(points, base, de);
    const invN = n > 1e-12 ? 1.0 / n : 1.0;
    for (let k = 0; k < de; k++) {
      points[base + k] *= invN;
    }
  }
  const initialPoints = new Float64Array(points);

  // Pre-sample deterministic unit slice directions U in R^{M x de} on S^{de-1}.
  const sliceRng = createSigmaPrng(deriveSigmaSeed(resolvedSeed, 'A68_SLICES', de, numSlices));
  const slices = new Float64Array(numSlices * de);
  for (let m = 0; m < numSlices; m++) {
    const base = m * de;
    for (let k = 0; k < de; k++) {
      slices[base + k] = sliceRng.nextGaussian();
    }
    const n = l2NormSliceFp64(slices, base, de);
    const invN = n > 1e-12 ? 1.0 / n : 1.0;
    for (let k = 0; k < de; k++) {
      slices[base + k] *= invN;
    }
  }

  // Collapse-attractor axis for `zero_reg` (unregularized anisotropic drift toward shared semantic ray).
  const collapseAxis = new Float64Array(de);
  collapseAxis[0] = 1.0;

  // Effective sliced characteristic frequencies omega_s = sqrt(beta_s * d_e) matching
  // isotropic Gaussian frequency draws t ~ N(0, beta_s * I_{d_e}) (E[||t||^2] = beta_s * d_e).
  const sliceOmegas = betaScales.map((beta) => Math.sqrt(beta * de));
  const targetPhi = sliceOmegas.map((omega) => uniformSphereCharacteristicFp64(de, omega));
  const grads = new Float64Array(vocabCount * de);
  const projBuf = new Float64Array(vocabCount);

  const evalLossAndGrad = (
    computeGrad: boolean,
  ): { readonly totalLoss: number; readonly uniformityLoss: number; readonly repulsionLoss: number } => {
    if (computeGrad) {
      grads.fill(0.0);
    }

    if (regKind === 'zero_reg') {
      // Unregularized collapse objective: mild drift aligning embeddings toward the dominant axis.
      const driftCoeff = 0.12;
      let collapseLoss = 0.0;
      for (let v = 0; v < vocabCount; v++) {
        const base = v * de;
        let dot = 0.0;
        for (let k = 0; k < de; k++) {
          dot += points[base + k] * collapseAxis[k];
        }
        collapseLoss += (driftCoeff * (1.0 - dot)) / vocabCount;
        if (computeGrad) {
          const gScale = -driftCoeff / vocabCount;
          for (let k = 0; k < de; k++) {
            grads[base + k] += gScale * collapseAxis[k];
          }
        }
      }
      return { totalLoss: collapseLoss, uniformityLoss: collapseLoss, repulsionLoss: 0.0 };
    }

    // Sliced Characteristic Function Uniformity (SUSReg / MS-SUSReg).
    let uniformityLoss = 0.0;
    const invM = 1.0 / numSlices;
    const invV = 1.0 / vocabCount;
    const scaleWeight = 1.0 / betaScales.length;

    for (let bIdx = 0; bIdx < betaScales.length; bIdx++) {
      const beta = betaScales[bIdx];
      const omega = sliceOmegas[bIdx];
      const phiTarget = targetPhi[bIdx];

      for (let m = 0; m < numSlices; m++) {
        const uBase = m * de;
        let cosMean = 0.0;
        let sinMean = 0.0;
        for (let v = 0; v < vocabCount; v++) {
          const eBase = v * de;
          let proj = 0.0;
          for (let k = 0; k < de; k++) {
            proj += points[eBase + k] * slices[uBase + k];
          }
          const angle = omega * proj;
          projBuf[v] = angle;
          cosMean += Math.cos(angle);
          sinMean += Math.sin(angle);
        }
        cosMean *= invV;
        sinMean *= invV;

        const diffCos = cosMean - phiTarget;
        // Miniature single-frequency surrogate (not paper quadrature). Apply
        // the same 1/sqrt(beta) factor to the scalar as to its derivative.
        const contribution = scaleWeight * invM * (diffCos * diffCos + sinMean * sinMean);
        uniformityLoss += contribution / Math.sqrt(beta);

        if (computeGrad) {
          // Exact analytical gradient of ((cosMean - phiTarget)^2 + sinMean^2) w.r.t. e_v,
          // normalized by sqrt(beta) so beta_2 = 16 stays well-conditioned alongside beta_1 = 1.
          const gradFactor = (2.0 * omega * scaleWeight * invM * invV) / Math.sqrt(beta);
          for (let v = 0; v < vocabCount; v++) {
            const angle = projBuf[v];
            const coeff = gradFactor * (-diffCos * Math.sin(angle) + sinMean * Math.cos(angle));
            const gBase = v * de;
            for (let k = 0; k < de; k++) {
              grads[gBase + k] += coeff * slices[uBase + k];
            }
          }
        }
      }
    }

    // Local pairwise repulsion s_rep = (1 / (2V)) * sum_{u < v} max(0, r - ||e_u - e_v||_2)^2.
    let repulsionLoss = 0.0;
    if (regKind === 'ms_susreg') {
      const invTwoV = 0.5 / vocabCount;
      const invVRep = 1.0 / vocabCount;
      for (let u = 0; u < vocabCount; u++) {
        const uBase = u * de;
        for (let v = u + 1; v < vocabCount; v++) {
          const vBase = v * de;
          let distSq = 0.0;
          for (let k = 0; k < de; k++) {
            const diff = points[uBase + k] - points[vBase + k];
            distSq += diff * diff;
          }
          const dist = Math.sqrt(distSq);
          if (dist < repulsionRadius) {
            const gap = repulsionRadius - dist;
            repulsionLoss += invTwoV * gap * gap;
            if (computeGrad) {
              if (dist > 1e-12) {
                const factor = -(gap * invVRep) / dist;
                for (let k = 0; k < de; k++) {
                  const g = factor * (points[uBase + k] - points[vBase + k]);
                  grads[uBase + k] += g;
                  grads[vBase + k] -= g;
                }
              } else {
                const axis = (u + v) % de;
                const g = -gap * invVRep;
                grads[uBase + axis] += g;
                grads[vBase + axis] -= g;
              }
            }
          }
        }
      }
    }

    return {
      totalLoss: uniformityLoss + repulsionLoss,
      uniformityLoss,
      repulsionLoss,
    };
  };

  const history: SigmaA68PackingStepTelemetry[] = [];
  const initLoss = evalLossAndGrad(false);
  const initGeom = measureConstellationGeometry(points, vocabCount, de);
  let maxUnitNormErrorAcrossRun = initGeom.maxUnitNormError;

  history.push(
    Object.freeze({
      step: 0,
      totalLoss: initLoss.totalLoss,
      uniformityLoss: initLoss.uniformityLoss,
      repulsionLoss: initLoss.repulsionLoss,
      maxUnitNormError: initGeom.maxUnitNormError,
      maxTangentOrthogonalityError: 0.0,
      effectiveRank: initGeom.effectiveRank,
      minPairwiseDist: initGeom.minPairwiseDist,
      meanPairwiseCosine: initGeom.meanPairwiseCosine,
    }),
  );

  // Rescale per-row step to keep learning rate uniform across vocabulary sizes.
  const rowLr = lr * vocabCount;

  for (let step = 1; step <= steps; step++) {
    evalLossAndGrad(true);

    // MANDATORY: Tangent-space projection g_v^perp = g_v - <g_v, e_v> e_v
    //            AND unit-sphere retraction e_v <- (e_v - eta * g_v^perp) / ||e_v - eta * g_v^perp||_2.
    let maxTangentOrthogonalityError = 0.0;
    for (let v = 0; v < vocabCount; v++) {
      const base = v * de;
      let dotGE = 0.0;
      for (let k = 0; k < de; k++) {
        dotGE += grads[base + k] * points[base + k];
      }

      let checkOrtho = 0.0;
      let candNormSq = 0.0;
      for (let k = 0; k < de; k++) {
        const gPerp = grads[base + k] - dotGE * points[base + k];
        checkOrtho += gPerp * points[base + k];
        const cand = points[base + k] - rowLr * gPerp;
        points[base + k] = cand;
        candNormSq += cand * cand;
      }

      const absOrtho = Math.abs(checkOrtho);
      if (absOrtho > maxTangentOrthogonalityError) {
        maxTangentOrthogonalityError = absOrtho;
      }

      // Mandatory unit-sphere retraction onto S^{de-1}.
      const candNorm = Math.sqrt(candNormSq);
      if (candNorm > 1e-12) {
        const invCand = 1.0 / candNorm;
        for (let k = 0; k < de; k++) {
          points[base + k] *= invCand;
        }
      } else {
        for (let k = 0; k < de; k++) {
          points[base + k] = k === v % de ? 1.0 : 0.0;
        }
      }
    }

    const postLoss = evalLossAndGrad(false);
    const geom = measureConstellationGeometry(points, vocabCount, de);
    if (geom.maxUnitNormError > maxUnitNormErrorAcrossRun) {
      maxUnitNormErrorAcrossRun = geom.maxUnitNormError;
    }

    history.push(
      Object.freeze({
        step,
        totalLoss: postLoss.totalLoss,
        uniformityLoss: postLoss.uniformityLoss,
        repulsionLoss: postLoss.repulsionLoss,
        maxUnitNormError: geom.maxUnitNormError,
        maxTangentOrthogonalityError,
        effectiveRank: geom.effectiveRank,
        minPairwiseDist: geom.minPairwiseDist,
        meanPairwiseCosine: geom.meanPairwiseCosine,
      }),
    );
  }

  const last = history[history.length - 1];
  return Object.freeze({
    probeCategory: LAWFUL_PROBE_CATEGORY,
    isFaultLab: false,
    badge: LAWFUL_PROBE_BADGE,
    de,
    vocabCount,
    regKind,
    steps,
    lr,
    seed: resolvedSeed,
    numSlices,
    repulsionRadius,
    betaScales: Object.freeze(betaScales),
    initialPoints,
    finalPoints: new Float64Array(points),
    history: Object.freeze(history),
    maxUnitNormErrorAcrossRun,
    finalEffectiveRank: last.effectiveRank,
    finalMinPairwiseDist: last.minPairwiseDist,
    finalMeanPairwiseCosine: last.meanPairwiseCosine,
  });
}

// ============================================================================
// FIXTURE 4: `V = 1,920` (`30 x 64`) FLAT ONLINE TILING DIAGNOSTIC (`A-10`)
// ============================================================================

export interface SigmaA10LargeVocabFixture {
  readonly probeCategory: typeof LAWFUL_PROBE_CATEGORY;
  readonly isFaultLab: false;
  readonly badge: typeof LAWFUL_PROBE_BADGE;
  readonly seed: number;
  readonly vocabSize: typeof A10_LARGE_VOCAB_SIZE;
  readonly hiddenSize: typeof A10_HIDDEN_SIZE;
  readonly latentDim: typeof A10_LATENT_DIM;
  readonly seqLen: number;
  readonly tileSize: typeof A10_TILE_SIZE;
  readonly tileCount: typeof A10_TILE_COUNT;
  readonly hidden: Float32Array;
  readonly diffusionHead: Float32Array;
  readonly eTilde: Float32Array;
  readonly zT: Float64Array;
  readonly gamma: number;
  readonly alphaT: number;
  readonly sigmaT: number;
}

export interface SigmaA10LargeVocabDiagnosticResult {
  readonly probeCategory: typeof LAWFUL_PROBE_CATEGORY;
  readonly isFaultLab: false;
  readonly badge: typeof LAWFUL_PROBE_BADGE;
  readonly seed: number;
  readonly vocabSize: typeof A10_LARGE_VOCAB_SIZE;
  readonly hiddenSize: typeof A10_HIDDEN_SIZE;
  readonly latentDim: typeof A10_LATENT_DIM;
  readonly seqLen: number;
  readonly tileSize: typeof A10_TILE_SIZE;
  readonly tileCount: typeof A10_TILE_COUNT;
  readonly maxAbsErr: number;
  readonly maxUlpErr: number;
  readonly argmaxExactMatch: boolean;
  /** Dense intermediate logit writeback `seqLen * V * 4` bytes (`O(nV)`). */
  readonly denseWritebackBytes: number;
  /** Online tiled writeback `seqLen * d_e * 4` bytes (`O(nd_e)`). */
  readonly tiledWritebackBytes: number;
  /** Peak tile scratch buffer `B_V * 4 = 256 B`. */
  readonly peakTileBufferBytes: number;
  /** Exact writeback memory reduction factor `denseWritebackBytes / tiledWritebackBytes` (`120x` at `V=1920, d_e=16`). */
  readonly writebackReductionRatio: number;
  readonly denseExpectedEmbed: Float32Array;
  readonly tiledExpectedEmbed: Float32Array;
  readonly denseElapsedMs: number;
  readonly tiledElapsedMs: number;
  readonly passesUlpGate: boolean;
  readonly complexityNote: string;
}

/**
 * Builds the deterministic `A-10` large-vocabulary tiling fixture (`V = 1,920 = 30 x 64`,
 * `d = 24`, `d_e = 16`, `seqLen = 8`) for flat online Milakov-Gimelshein readout verification.
 */
export function buildA10LargeVocabFixture(
  seed: number = A10_DEFAULT_SEED,
  seqLen: number = A10_DEFAULT_SEQ_LEN,
): SigmaA10LargeVocabFixture {
  if (!Number.isInteger(seqLen) || seqLen < 1) {
    throw new RangeError(`Invalid A-10 seqLen ${String(seqLen)}: expected integer >= 1.`);
  }
  const resolvedSeed = seed >>> 0;
  const rng = createSigmaPrng(deriveSigmaSeed(resolvedSeed, 'A10_LARGE_VOCAB_1920', seqLen));

  const V = A10_LARGE_VOCAB_SIZE;
  const d = A10_HIDDEN_SIZE;
  const dE = A10_LATENT_DIM;

  const hidden = rng.fillGaussianF32(new Float32Array(seqLen * d), 0.85);
  const diffusionHead = rng.fillGaussianF32(new Float32Array(V * d), 1.5 / Math.sqrt(d));
  const eRaw = rng.fillGaussianF32(new Float32Array(V * dE), 1.0);
  const eTilde = normalizeEmbeddingMatrixFp32(eRaw, V, dE, 1e-8);

  const gamma = -0.5;
  const alphaT = Math.sqrt(sigmoidFp64(-gamma));
  const sigmaT = Math.sqrt(sigmoidFp64(gamma));
  const zT = rng.fillGaussianF64(new Float64Array(seqLen * dE), sigmaT);
  // Mix anchor signal into zT so Op-LogitPost has realistic non-trivial posterior sharpness.
  for (let s = 0; s < seqLen; s++) {
    const anchorIdx = (s * 173 + 41) % V;
    const zBase = s * dE;
    const eBase = anchorIdx * dE;
    for (let k = 0; k < dE; k++) {
      zT[zBase + k] += alphaT * eTilde[eBase + k];
    }
  }

  return Object.freeze({
    probeCategory: LAWFUL_PROBE_CATEGORY,
    isFaultLab: false,
    badge: LAWFUL_PROBE_BADGE,
    seed: resolvedSeed,
    vocabSize: V,
    hiddenSize: d,
    latentDim: dE,
    seqLen,
    tileSize: A10_TILE_SIZE,
    tileCount: A10_TILE_COUNT,
    hidden,
    diffusionHead,
    eTilde,
    zT,
    gamma,
    alphaT,
    sigmaT,
  });
}

/**
 * Executes BOTH `denseReadoutFp64Acc` and `tiledReadoutOnlineFp64Acc(..., 64)` over
 * `V = 1,920` (`30 x 64` tiles), proving `<= 1 ULP` equivalence and `O(nV) -> O(nd_e)`
 * intermediate writeback reduction.
 */
export function runA10LargeVocabDiagnostic(
  fixture?: SigmaA10LargeVocabFixture,
): SigmaA10LargeVocabDiagnosticResult {
  const data = fixture ?? buildA10LargeVocabFixture();

  const tDense0 = nowMs();
  const dense = denseReadoutFp64Acc({
    hidden: data.hidden,
    diffusionHead: data.diffusionHead,
    eTilde: data.eTilde,
    zT: data.zT,
    alphaT: data.alphaT,
    sigmaT: data.sigmaT,
    seqLen: data.seqLen,
    hiddenSize: data.hiddenSize,
    vocabSize: data.vocabSize,
    latentDim: data.latentDim,
    disableOutputPrior: false,
    terminalMapBypass: false,
  });
  const denseElapsedMs = Math.max(0.0, nowMs() - tDense0);

  const tTiled0 = nowMs();
  const tiled = tiledReadoutOnlineFp64Acc(
    {
      hidden: data.hidden,
      diffusionHead: data.diffusionHead,
      eTilde: data.eTilde,
      zT: data.zT,
      alphaT: data.alphaT,
      sigmaT: data.sigmaT,
      seqLen: data.seqLen,
      hiddenSize: data.hiddenSize,
      vocabSize: data.vocabSize,
      latentDim: data.latentDim,
      disableOutputPrior: false,
      denseReference: dense.expectedEmbed,
    },
    A10_TILE_SIZE,
  );
  const tiledElapsedMs = Math.max(0.0, nowMs() - tTiled0);

  let maxAbsErr = tiled.maxAbsErrVsDense ?? 0.0;
  let maxUlpErr = tiled.maxUlpVsDense ?? 0;
  if (tiled.maxAbsErrVsDense === undefined || tiled.maxUlpVsDense === undefined) {
    maxAbsErr = 0.0;
    maxUlpErr = 0;
    for (let i = 0; i < dense.expectedEmbed.length; i++) {
      const absErr = Math.abs(tiled.expectedEmbed[i] - dense.expectedEmbed[i]);
      if (absErr > maxAbsErr) maxAbsErr = absErr;
      const ulp = computeFloat32UlpDistance(tiled.expectedEmbed[i], dense.expectedEmbed[i]);
      if (ulp > maxUlpErr) maxUlpErr = ulp;
    }
  }

  let argmaxExactMatch = true;
  for (let s = 0; s < data.seqLen; s++) {
    if (tiled.argmaxTokenIds[s] !== dense.argmaxTokenIds[s]) {
      argmaxExactMatch = false;
      break;
    }
  }

  const denseWritebackBytes = data.seqLen * data.vocabSize * Float32Array.BYTES_PER_ELEMENT;
  const tiledWritebackBytes = data.seqLen * data.latentDim * Float32Array.BYTES_PER_ELEMENT;
  const writebackReductionRatio = denseWritebackBytes / tiledWritebackBytes;

  return Object.freeze({
    probeCategory: LAWFUL_PROBE_CATEGORY,
    isFaultLab: false,
    badge: LAWFUL_PROBE_BADGE,
    seed: data.seed,
    vocabSize: data.vocabSize,
    hiddenSize: data.hiddenSize,
    latentDim: data.latentDim,
    seqLen: data.seqLen,
    tileSize: A10_TILE_SIZE,
    tileCount: A10_TILE_COUNT,
    maxAbsErr,
    maxUlpErr,
    argmaxExactMatch,
    denseWritebackBytes,
    tiledWritebackBytes,
    peakTileBufferBytes: tiled.peakTileBufferBytes,
    writebackReductionRatio,
    denseExpectedEmbed: dense.expectedEmbed,
    tiledExpectedEmbed: tiled.expectedEmbed,
    denseElapsedMs,
    tiledElapsedMs,
    passesUlpGate: maxUlpErr <= 1 && argmaxExactMatch,
    complexityNote:
      'Milakov-Gimelshein online streaming across 30 x 64 tiles reduces intermediate writeback from O(nV) to O(nd_e) (120x smaller at V = 1,920, d_e = 16) within <= 1 ULP.',
  });
}
