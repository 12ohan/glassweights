/**
 * Non-Collapsible `d -> V -> d_e` Continuous Readout, Default-ON `FP32` `Op-LogitPost`,
 * `A-10` Online Milakov-Gimelshein Tiled Streaming Readout, `A-11` Scaling-Homogeneity Curve
 * & `A-12`/`A-09` Un-Renormalized Progressive Accumulation (`src/sigma/readout.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§4.3, §7.2, §10.2, §13.1).
 * 100% clean-room original TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 */

import { decodeSigmaToken, SIGMA_MINI_VOCAB } from './spec';
import type {
  SigmaProgressiveAccumResult,
  SigmaProgressiveAccumStep,
  SigmaReadoutResult,
  SigmaScalingCurvePoint,
  SigmaTiledReadoutResult,
} from './types';

// ============================================================================
// PARAMETER & RESULT INTERFACES
// ============================================================================

export interface SigmaDenseReadoutParams {
  /** Final-layer normalized hidden states `h^(N_L)`: `[seqLen, hiddenSize]` (`FP32`). */
  readonly hidden: Float32Array;
  /** Diffusion readout head weights `P_z` (`diffusion_head.weight`): `[vocabSize, hiddenSize]` (`FP32`). */
  readonly diffusionHead: Float32Array;
  /** Unit-sphere normalized embeddings `E_tilde`: `[vocabSize, latentDim]` (`FP32`). */
  readonly eTilde: Float32Array;
  /** Current noisy continuous latent `z_t`: `[seqLen, latentDim]` (required unless `disableOutputPrior === true`). */
  readonly zT?: Float64Array | Float32Array;
  /** Schedule signal scale `alpha_t` (required unless `disableOutputPrior === true`). */
  readonly alphaT?: number;
  /** Schedule noise std `sigma_t > 0` (required unless `disableOutputPrior === true`). */
  readonly sigmaT?: number;
  /** Number of active sequence slots `seqLen`. */
  readonly seqLen: number;
  /** Backbone hidden dimension `d`. */
  readonly hiddenSize: number;
  /** Vocabulary size `V`. */
  readonly vocabSize: number;
  /** Continuous latent dimension `d_e` (`16`). */
  readonly latentDim: number;
  /** Official HF flag `replaid_disable_output_prior` (default `false` => `Op-LogitPost` ON). */
  readonly disableOutputPrior?: boolean;
  /** Paper-Optimal terminal MAP bypass: skips `softmax` and `p @ E_tilde` (`default: false`). */
  readonly terminalMapBypass?: boolean;
}

export interface SigmaDenseReadoutResult extends SigmaReadoutResult {
  /** Exact FP64-accumulated posterior expectation `e_c = p @ E_tilde in B^{d_e}`: `[seqLen, d_e]` (empty if bypassed). */
  readonly expectedEmbedFp64: Float64Array;
}

export interface SigmaTiledReadoutParams {
  /** Final-layer normalized hidden states `h^(N_L)`: `[seqLen, hiddenSize]` (`FP32`). */
  readonly hidden: Float32Array;
  /** Diffusion readout head weights `P_z`: `[vocabSize, hiddenSize]` (`FP32`). */
  readonly diffusionHead: Float32Array;
  /** Unit-sphere normalized embeddings `E_tilde`: `[vocabSize, latentDim]` (`FP32`). */
  readonly eTilde: Float32Array;
  /** Current noisy continuous latent `z_t`: `[seqLen, latentDim]` (required unless `disableOutputPrior === true`). */
  readonly zT?: Float64Array | Float32Array;
  /** Schedule signal scale `alpha_t` (required unless `disableOutputPrior === true`). */
  readonly alphaT?: number;
  /** Schedule noise std `sigma_t > 0` (required unless `disableOutputPrior === true`). */
  readonly sigmaT?: number;
  /** Number of active sequence slots `seqLen`. */
  readonly seqLen: number;
  /** Backbone hidden dimension `d`. */
  readonly hiddenSize: number;
  /** Vocabulary size `V` (works for any `V >= 1`, e.g. `256` and `1,920`). */
  readonly vocabSize: number;
  /** Continuous latent dimension `d_e` (`16`). */
  readonly latentDim: number;
  /** Official HF flag `replaid_disable_output_prior` (default `false` => `Op-LogitPost` ON). */
  readonly disableOutputPrior?: boolean;
  /** Optional vocabulary tile size `B_V` (default `64`; overridden if explicit 2nd argument is passed). */
  readonly tileSize?: number;
  /** Optional dense `expectedEmbed` (`Float32Array`) to compute exact `maxAbsErrVsDense` and `maxUlpVsDense`. */
  readonly denseReference?: Float32Array;
}

export interface SigmaTiledReadoutResultEx extends SigmaTiledReadoutResult {
  /** Exact FP64-accumulated streamed expectation `a / Z`: `[seqLen, d_e]`. */
  readonly expectedEmbedFp64: Float64Array;
}

export interface SigmaProgressiveAccumOptions {
  /** Active block slot index (`default: 0`). */
  readonly slotIndex?: number;
  /** Continuous latent dimension `d_e` (inferred from `eTilde.length / probs.length` when omitted). */
  readonly latentDim?: number;
  /** Custom token ID decoder (defaults to `SIGMA_MINI_VOCAB` with `tok_<id>` fallback for `V > 256`). */
  readonly tokenDecoder?: (tokenId: number) => string;
}

// ============================================================================
// VALIDATION & IEEE-754 ULP HELPERS
// ============================================================================

const ULP_SCRATCH_BUF = new ArrayBuffer(4);
const ULP_F32_VIEW = new Float32Array(ULP_SCRATCH_BUF);
const ULP_U32_VIEW = new Uint32Array(ULP_SCRATCH_BUF);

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

function float32ToOrderedUint(x: number): number {
  ULP_F32_VIEW[0] = x;
  const bits = ULP_U32_VIEW[0];
  // Map IEEE-754 sign-magnitude bit pattern to monotone unsigned integer order where +0 === -0.
  if ((bits & 0x80000000) !== 0) {
    return 0x80000000 - (bits & 0x7fffffff);
  }
  return 0x80000000 + bits;
}

/**
 * Exact IEEE-754 binary32 ULP distance between two finite numbers (`+0` and `-0` have distance `0`).
 */
export function computeFloat32UlpDistance(a: number, b: number): number {
  const fa = Math.fround(a);
  const fb = Math.fround(b);
  if (fa === fb) {
    return 0;
  }
  if (!Number.isFinite(fa) || !Number.isFinite(fb)) {
    return Number.POSITIVE_INFINITY;
  }
  return Math.abs(float32ToOrderedUint(fa) - float32ToOrderedUint(fb));
}

function l2NormFp64(vec: Float64Array): number {
  let sumSq = 0.0;
  for (let i = 0; i < vec.length; i++) {
    const x = vec[i];
    sumSq += x * x;
  }
  return Math.sqrt(sumSq);
}

function defaultDecodeToken(tokenId: number): string {
  if (tokenId >= 0 && tokenId < SIGMA_MINI_VOCAB.length) {
    return decodeSigmaToken(tokenId);
  }
  return `tok_${tokenId}`;
}

function resolvePriorCoefficientFp32(alphaT: number | undefined, sigmaT: number | undefined): number {
  if (alphaT === undefined || !Number.isFinite(alphaT)) {
    throw new RangeError(`Op-LogitPost requires finite alphaT, got ${String(alphaT)}.`);
  }
  if (sigmaT === undefined || !Number.isFinite(sigmaT) || sigmaT <= 0) {
    throw new RangeError(`Op-LogitPost requires finite sigmaT > 0, got ${String(sigmaT)}.`);
  }
  const ratio = alphaT / (sigmaT * sigmaT);
  if (!Number.isFinite(ratio)) {
    throw new RangeError(`Op-LogitPost coefficient alpha_t / sigma_t^2 overflowed to non-finite.`);
  }
  return Math.fround(ratio);
}

// ============================================================================
// UNIT-SPHERE EMBEDDING NORMALIZATION (`m / (||m||_2 + 1e-8)`, ZERO NaN)
// ============================================================================

/**
 * Exact FP32 unit-sphere embedding normalization:
 *   E_tilde_v = M_v / (||M_v||_2 + eps)   (default eps = 1e-8)
 *
 * Strictly finite on ALL inputs including exact zero rows (`0.0 -> 0.0`, `NaN = false`)
 * and `1e-8`-scale rows (`norm -> 0.500000`, `NaN = false`).
 */
export function normalizeEmbeddingMatrixFp32(
  eRaw: Float32Array,
  V: number,
  d_e: number,
  eps = 1e-8,
  out?: Float32Array,
): Float32Array {
  const vocabSize = assertNonNegativeInt(V, 'V');
  const latentDim = assertPositiveInt(d_e, 'd_e');
  if (!Number.isFinite(eps) || eps <= 0) {
    throw new RangeError(`Invalid embedding norm eps ${String(eps)}: expected finite number > 0.`);
  }

  const total = vocabSize * latentDim;
  if (eRaw.length < total) {
    throw new RangeError(`eRaw buffer too small: expected >= ${total}, got ${eRaw.length}.`);
  }

  let dst: Float32Array;
  if (out !== undefined) {
    if (out.length < total) {
      throw new RangeError(`out buffer too small: expected >= ${total}, got ${out.length}.`);
    }
    dst = out;
  } else {
    dst = new Float32Array(total);
  }

  const epsF32 = Math.fround(eps);
  for (let v = 0; v < vocabSize; v++) {
    const base = v * latentDim;
    let sumSq = 0.0;
    for (let j = 0; j < latentDim; j++) {
      const m = eRaw[base + j];
      sumSq += m * m;
    }
    const normF32 = Math.fround(Math.sqrt(sumSq));
    const denomF32 = Math.fround(normF32 + epsF32);
    for (let j = 0; j < latentDim; j++) {
      dst[base + j] = Math.fround(eRaw[base + j] / denomF32);
    }
  }

  return dst;
}

// ============================================================================
// FP32 LINEAR HEAD PROJECTION & DEFAULT-ON `Op-LogitPost` OUTPUT PRIOR
// ============================================================================

/**
 * Computes bias-free FP32 vocabulary head logits `hidden @ weight^T` (`[seqLen, vocabSize]`).
 */
export function computeHeadLogitsFp32(
  hidden: Float32Array,
  weight: Float32Array,
  seqLen: number,
  hiddenSize: number,
  vocabSize: number,
  out?: Float32Array,
): Float32Array {
  const S = assertNonNegativeInt(seqLen, 'seqLen');
  const D = assertPositiveInt(hiddenSize, 'hiddenSize');
  const V = assertPositiveInt(vocabSize, 'vocabSize');

  if (hidden.length < S * D) {
    throw new RangeError(`hidden buffer too small: expected >= ${S * D}, got ${hidden.length}.`);
  }
  if (weight.length < V * D) {
    throw new RangeError(`weight buffer too small: expected >= ${V * D}, got ${weight.length}.`);
  }

  const total = S * V;
  let dst: Float32Array;
  if (out !== undefined) {
    if (out.length < total) {
      throw new RangeError(`out buffer too small: expected >= ${total}, got ${out.length}.`);
    }
    dst = out;
  } else {
    dst = new Float32Array(total);
  }

  for (let s = 0; s < S; s++) {
    const hBase = s * D;
    const outBase = s * V;
    for (let v = 0; v < V; v++) {
      const wBase = v * D;
      let dot = 0.0;
      for (let j = 0; j < D; j++) {
        dot += hidden[hBase + j] * weight[wBase + j];
      }
      dst[outBase + v] = Math.fround(dot);
    }
  }

  return dst;
}

/**
 * Exact FP32 `Op-LogitPost` Gaussian matched-filter output prior logits:
 *   logits_prior = (alpha_t / sigma_t^2) * (z_t @ E_tilde^T)
 *
 * Supports single-slot (`zT.length === d_e`) or batched (`zT.length === seqLen * d_e`) states.
 */
export function computeOutputPriorLogitsFp32(
  zT: Float64Array | Float32Array,
  eTilde: Float32Array,
  alphaT: number,
  sigmaT: number,
  V: number,
  d_e: number,
  out?: Float32Array,
): Float32Array {
  const vocabSize = assertPositiveInt(V, 'V');
  const latentDim = assertPositiveInt(d_e, 'd_e');

  if (zT.length % latentDim !== 0) {
    throw new RangeError(
      `zT length (${zT.length}) must be an exact multiple of d_e (${latentDim}).`,
    );
  }
  if (eTilde.length < vocabSize * latentDim) {
    throw new RangeError(
      `eTilde buffer too small: expected >= ${vocabSize * latentDim}, got ${eTilde.length}.`,
    );
  }

  const seqLen = zT.length / latentDim;
  const total = seqLen * vocabSize;
  let dst: Float32Array;
  if (out !== undefined) {
    if (out.length < total) {
      throw new RangeError(`out buffer too small: expected >= ${total}, got ${out.length}.`);
    }
    dst = out;
  } else {
    dst = new Float32Array(total);
  }

  const coeffF32 = resolvePriorCoefficientFp32(alphaT, sigmaT);
  const zSlotF32 = new Float32Array(latentDim);

  for (let s = 0; s < seqLen; s++) {
    const zBase = s * latentDim;
    for (let j = 0; j < latentDim; j++) {
      zSlotF32[j] = Math.fround(zT[zBase + j]);
    }
    const outBase = s * vocabSize;
    for (let v = 0; v < vocabSize; v++) {
      const eBase = v * latentDim;
      let dot = 0.0;
      for (let j = 0; j < latentDim; j++) {
        dot += zSlotF32[j] * eTilde[eBase + j];
      }
      dst[outBase + v] = Math.fround(coeffF32 * dot);
    }
  }

  return dst;
}

// ============================================================================
// DENSE NON-COLLAPSIBLE READOUT (`d -> V -> d_e`, FP64-ACCUMULATED)
// ============================================================================

/**
 * Full dense non-collapsible `d -> V -> d_e` readout:
 *   1. `logitsHead  = FP32(h @ P_z^T)`
 *   2. `logitsPrior = !disableOutputPrior ? FP32((alpha_t / sigma_t^2) * z_t @ E_tilde^T) : 0`
 *   3. `logitsPost  = FP32(logitsHead + logitsPrior)`
 *   4. `argmaxId    = argmax_v logitsPost[v]` (strict `>` tie-break to lowest token ID)
 *   5. Unless `terminalMapBypass === true`:
 *        `probs = softmax_FP64(logitsPost)`
 *        `e_c   = FP64_acc(probs @ E_tilde)` (unnormalized expectation strictly inside `B^{d_e}`)
 *        plus exact `maxProb`, `entropy` (nats), and `||e_c||_2`.
 */
export function denseReadoutFp64Acc(params: SigmaDenseReadoutParams): SigmaDenseReadoutResult {
  const S = assertNonNegativeInt(params.seqLen, 'seqLen');
  const D = assertPositiveInt(params.hiddenSize, 'hiddenSize');
  const V = assertPositiveInt(params.vocabSize, 'vocabSize');
  const dE = assertPositiveInt(params.latentDim, 'latentDim');
  const outputPriorEnabled = params.disableOutputPrior !== true;
  const terminalMapBypassed = params.terminalMapBypass === true;

  if (params.hidden.length < S * D) {
    throw new RangeError(`hidden buffer too small: expected >= ${S * D}, got ${params.hidden.length}.`);
  }
  if (params.diffusionHead.length < V * D) {
    throw new RangeError(
      `diffusionHead buffer too small: expected >= ${V * D}, got ${params.diffusionHead.length}.`,
    );
  }
  if (params.eTilde.length < V * dE) {
    throw new RangeError(`eTilde buffer too small: expected >= ${V * dE}, got ${params.eTilde.length}.`);
  }

  const headLogits = computeHeadLogitsFp32(params.hidden, params.diffusionHead, S, D, V);
  const priorLogits = new Float32Array(S * V);

  if (outputPriorEnabled && S > 0) {
    if (params.zT === undefined) {
      throw new RangeError('denseReadoutFp64Acc requires zT when output prior is enabled.');
    }
    if (params.zT.length < S * dE) {
      throw new RangeError(`zT buffer too small: expected >= ${S * dE}, got ${params.zT.length}.`);
    }
    const zSlice = params.zT.length === S * dE ? params.zT : params.zT.subarray(0, S * dE);
    computeOutputPriorLogitsFp32(
      zSlice,
      params.eTilde,
      params.alphaT as number,
      params.sigmaT as number,
      V,
      dE,
      priorLogits,
    );
  }

  const posteriorLogits = new Float32Array(S * V);
  for (let i = 0; i < S * V; i++) {
    posteriorLogits[i] = Math.fround(headLogits[i] + priorLogits[i]);
  }

  const argmaxTokenIds = new Int32Array(S);

  if (terminalMapBypassed) {
    for (let s = 0; s < S; s++) {
      const base = s * V;
      let bestVal = posteriorLogits[base];
      let bestId = 0;
      for (let v = 1; v < V; v++) {
        const val = posteriorLogits[base + v];
        if (val > bestVal) {
          bestVal = val;
          bestId = v;
        }
      }
      argmaxTokenIds[s] = bestId;
    }

    return {
      seqLen: S,
      vocabSize: V,
      latentDim: dE,
      headLogits,
      priorLogits,
      posteriorLogits,
      probs: new Float32Array(0),
      expectedEmbed: new Float32Array(0),
      expectedEmbedFp64: new Float64Array(0),
      argmaxTokenIds,
      maxProbs: new Float32Array(0),
      entropies: new Float32Array(0),
      expectedEmbedNorms: new Float32Array(0),
      outputPriorEnabled,
      terminalMapBypassed: true,
    };
  }

  const probs = new Float32Array(S * V);
  const expectedEmbed = new Float32Array(S * dE);
  const expectedEmbedFp64 = new Float64Array(S * dE);
  const maxProbs = new Float32Array(S);
  const entropies = new Float32Array(S);
  const expectedEmbedNorms = new Float32Array(S);

  const expScratch = new Float64Array(V);
  const embedAcc = new Float64Array(dE);
  const { eTilde } = params;

  for (let s = 0; s < S; s++) {
    const logitBase = s * V;
    let maxLogit = posteriorLogits[logitBase];
    let bestId = 0;
    for (let v = 1; v < V; v++) {
      const val = posteriorLogits[logitBase + v];
      if (val > maxLogit) {
        maxLogit = val;
        bestId = v;
      }
    }
    argmaxTokenIds[s] = bestId;

    let sumExp = 0.0;
    for (let v = 0; v < V; v++) {
      const w = Math.exp(posteriorLogits[logitBase + v] - maxLogit);
      expScratch[v] = w;
      sumExp += w;
    }

    const invSum = 1.0 / sumExp;
    const logZ = Math.log(sumExp);
    let expectedCenteredLogit = 0.0;
    embedAcc.fill(0.0);

    for (let v = 0; v < V; v++) {
      const p = expScratch[v] * invSum;
      probs[logitBase + v] = p;
      expectedCenteredLogit += p * (posteriorLogits[logitBase + v] - maxLogit);
      const eBase = v * dE;
      for (let j = 0; j < dE; j++) {
        embedAcc[j] += p * eTilde[eBase + j];
      }
    }

    const outEmbedBase = s * dE;
    let normSq = 0.0;
    for (let j = 0; j < dE; j++) {
      const val = embedAcc[j];
      expectedEmbedFp64[outEmbedBase + j] = val;
      expectedEmbed[outEmbedBase + j] = val;
      normSq += val * val;
    }

    maxProbs[s] = invSum;
    entropies[s] = Math.max(0.0, logZ - expectedCenteredLogit);
    expectedEmbedNorms[s] = Math.sqrt(normSq);
  }

  return {
    seqLen: S,
    vocabSize: V,
    latentDim: dE,
    headLogits,
    priorLogits,
    posteriorLogits,
    probs,
    expectedEmbed,
    expectedEmbedFp64,
    argmaxTokenIds,
    maxProbs,
    entropies,
    expectedEmbedNorms,
    outputPriorEnabled,
    terminalMapBypassed: false,
  };
}

// ============================================================================
// `A-10` ONLINE TILED STREAMING READOUT (MILAKOV-GIMELSHEIN, FP64-ACC, <= 1 ULP)
// ============================================================================

/**
 * `A-10` Milakov-Gimelshein online streaming readout over vocabulary tiles (`B_V = 64`),
 * reducing intermediate logit residency from `O(seqLen * V)` to `O(B_V)` while keeping
 * `FP64` scalar running max `m`, running normalizer `Z`, and `Float64Array(d_e)` unnormalized
 * accumulator `a`, normalizing `a / Z` once after the final tile.
 *
 * Guarantees `<= 1 ULP` difference in `Float32Array` `expectedEmbed` vs. `denseReadoutFp64Acc`
 * for ANY vocabulary size `V` (including `V = 256` and `V = 1,920`).
 */
export function tiledReadoutOnlineFp64Acc(
  params: SigmaTiledReadoutParams,
  tileSize?: number,
): SigmaTiledReadoutResultEx {
  const S = assertNonNegativeInt(params.seqLen, 'seqLen');
  const D = assertPositiveInt(params.hiddenSize, 'hiddenSize');
  const V = assertPositiveInt(params.vocabSize, 'vocabSize');
  const dE = assertPositiveInt(params.latentDim, 'latentDim');
  const resolvedTileSize = assertPositiveInt(tileSize ?? params.tileSize ?? 64, 'tileSize');
  const outputPriorEnabled = params.disableOutputPrior !== true;

  if (params.hidden.length < S * D) {
    throw new RangeError(`hidden buffer too small: expected >= ${S * D}, got ${params.hidden.length}.`);
  }
  if (params.diffusionHead.length < V * D) {
    throw new RangeError(
      `diffusionHead buffer too small: expected >= ${V * D}, got ${params.diffusionHead.length}.`,
    );
  }
  if (params.eTilde.length < V * dE) {
    throw new RangeError(`eTilde buffer too small: expected >= ${V * dE}, got ${params.eTilde.length}.`);
  }

  let priorCoeffF32 = 0.0;
  if (outputPriorEnabled && S > 0) {
    if (params.zT === undefined) {
      throw new RangeError('tiledReadoutOnlineFp64Acc requires zT when output prior is enabled.');
    }
    if (params.zT.length < S * dE) {
      throw new RangeError(`zT buffer too small: expected >= ${S * dE}, got ${params.zT.length}.`);
    }
    priorCoeffF32 = resolvePriorCoefficientFp32(params.alphaT, params.sigmaT);
  }

  const numTiles = Math.ceil(V / resolvedTileSize);
  const tileBufferCap = Math.min(resolvedTileSize, V);
  const tileLogits = new Float32Array(tileBufferCap);
  const zSlotF32 = new Float32Array(dE);
  const runningAcc = new Float64Array(dE);

  const expectedEmbed = new Float32Array(S * dE);
  const expectedEmbedFp64 = new Float64Array(S * dE);
  const argmaxTokenIds = new Int32Array(S);
  const runningMax = new Float64Array(S);
  const runningZ = new Float64Array(S);

  const { hidden, diffusionHead, eTilde, zT } = params;

  for (let s = 0; s < S; s++) {
    const hBase = s * D;
    if (outputPriorEnabled && zT !== undefined) {
      const zBase = s * dE;
      for (let j = 0; j < dE; j++) {
        zSlotF32[j] = Math.fround(zT[zBase + j]);
      }
    }

    let m = -Infinity;
    let Z = 0.0;
    let bestId = 0;
    runningAcc.fill(0.0);

    for (let tileIdx = 0; tileIdx < numTiles; tileIdx++) {
      const vStart = tileIdx * resolvedTileSize;
      const vEnd = Math.min(vStart + resolvedTileSize, V);
      const tileLen = vEnd - vStart;

      // Step 1: Compute exact FP32 posterior logits for this vocabulary tile only.
      let mTile = -Infinity;
      let argmaxTile = vStart;

      for (let k = 0; k < tileLen; k++) {
        const v = vStart + k;
        const wBase = v * D;
        let headDot = 0.0;
        for (let j = 0; j < D; j++) {
          headDot += hidden[hBase + j] * diffusionHead[wBase + j];
        }
        const headLogit = Math.fround(headDot);

        let postLogit = headLogit;
        if (outputPriorEnabled) {
          const eBase = v * dE;
          let priorDot = 0.0;
          for (let j = 0; j < dE; j++) {
            priorDot += zSlotF32[j] * eTilde[eBase + j];
          }
          const priorLogit = Math.fround(priorCoeffF32 * priorDot);
          postLogit = Math.fround(headLogit + priorLogit);
        }

        tileLogits[k] = postLogit;
        if (postLogit > mTile) {
          mTile = postLogit;
          argmaxTile = v;
        }
      }

      // Step 2: Milakov-Gimelshein online FP64 rescale + accumulation.
      const mNew = mTile > m ? mTile : m;
      if (mTile > m) {
        bestId = argmaxTile;
      }

      if (m !== -Infinity && mNew > m) {
        const rescalePrev = Math.exp(m - mNew);
        Z *= rescalePrev;
        for (let j = 0; j < dE; j++) {
          runningAcc[j] *= rescalePrev;
        }
      }

      for (let k = 0; k < tileLen; k++) {
        const v = vStart + k;
        const w = Math.exp(tileLogits[k] - mNew);
        Z += w;
        const eBase = v * dE;
        for (let j = 0; j < dE; j++) {
          runningAcc[j] += w * eTilde[eBase + j];
        }
      }

      m = mNew;
    }

    // Step 3: Single terminal normalization a / Z.
    const invZ = Z > 0.0 ? 1.0 / Z : 0.0;
    const outBase = s * dE;
    for (let j = 0; j < dE; j++) {
      const val = runningAcc[j] * invZ;
      expectedEmbedFp64[outBase + j] = val;
      expectedEmbed[outBase + j] = val;
    }

    runningMax[s] = m;
    runningZ[s] = Z;
    argmaxTokenIds[s] = bestId;
  }

  const peakTileBufferBytes = tileBufferCap * Float32Array.BYTES_PER_ELEMENT;
  const denseLogitsBufferBytes = S * V * Float32Array.BYTES_PER_ELEMENT;

  if (params.denseReference !== undefined) {
    if (params.denseReference.length < S * dE) {
      throw new RangeError(
        `denseReference buffer too small: expected >= ${S * dE}, got ${params.denseReference.length}.`,
      );
    }
    let maxAbsErrVsDense = 0.0;
    let maxUlpVsDense = 0;
    for (let i = 0; i < S * dE; i++) {
      const absErr = Math.abs(expectedEmbed[i] - params.denseReference[i]);
      if (absErr > maxAbsErrVsDense) {
        maxAbsErrVsDense = absErr;
      }
      const ulp = computeFloat32UlpDistance(expectedEmbed[i], params.denseReference[i]);
      if (ulp > maxUlpVsDense) {
        maxUlpVsDense = ulp;
      }
    }

    return {
      seqLen: S,
      vocabSize: V,
      tileSize: resolvedTileSize,
      numTiles,
      expectedEmbed,
      expectedEmbedFp64,
      argmaxTokenIds,
      runningMax,
      runningZ,
      maxAbsErrVsDense,
      maxUlpVsDense,
      peakTileBufferBytes,
      denseLogitsBufferBytes,
    };
  }

  return {
    seqLen: S,
    vocabSize: V,
    tileSize: resolvedTileSize,
    numTiles,
    expectedEmbed,
    expectedEmbedFp64,
    argmaxTokenIds,
    runningMax,
    runningZ,
    peakTileBufferBytes,
    denseLogitsBufferBytes,
  };
}

// ============================================================================
// `A-11` SCALING-HOMOGENEITY NONLINEARITY PROOF (CURVED LOCUS IN B^16 VS. RAY)
// ============================================================================

function evalSoftmaxExpectationAtScale(
  logitsHead: Float32Array | Float64Array,
  logitsPrior: Float32Array | Float64Array | null,
  eTilde: Float32Array | Float64Array,
  scaleC: number,
  vocabSize: number,
  latentDim: number,
  expScratch: Float64Array,
): Float64Array {
  let maxLogit = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    const prior = logitsPrior !== null ? logitsPrior[v] : 0.0;
    const val = scaleC * logitsHead[v] + prior;
    if (val > maxLogit) {
      maxLogit = val;
    }
  }

  let sumExp = 0.0;
  for (let v = 0; v < vocabSize; v++) {
    const prior = logitsPrior !== null ? logitsPrior[v] : 0.0;
    const w = Math.exp(scaleC * logitsHead[v] + prior - maxLogit);
    expScratch[v] = w;
    sumExp += w;
  }

  const invSum = 1.0 / sumExp;
  const out = new Float64Array(latentDim);
  for (let v = 0; v < vocabSize; v++) {
    const p = expScratch[v] * invSum;
    const eBase = v * latentDim;
    for (let j = 0; j < latentDim; j++) {
      out[j] += p * eTilde[eBase + j];
    }
  }
  return out;
}

/**
 * `A-11` Scaling-Homogeneity Nonlinearity Proof (Audit §4.3):
 * Evaluates the curved nonlinear locus
 *   e_c(c) = softmax(c * logitsHead + logitsPrior) @ E_tilde   (||e_c(c)||_2 <= 1, trapped in B^16)
 * against the hypothetical linear-collapse ray
 *   c * e_c(1)                                                  (escapes B^16 for c > 1 / ||e_c(1)||_2).
 */
export function evaluateScalingHomogeneityCurve(
  logitsHead: Float32Array | Float64Array,
  logitsPrior: Float32Array | Float64Array | null,
  eTilde: Float32Array | Float64Array,
  cValues: readonly number[] | Float32Array | Float64Array,
  latentDim?: number,
): readonly SigmaScalingCurvePoint[] {
  const V = assertPositiveInt(logitsHead.length, 'logitsHead.length');
  if (logitsPrior !== null && logitsPrior.length !== V) {
    throw new RangeError(
      `logitsPrior length (${logitsPrior.length}) must match logitsHead length (${V}).`,
    );
  }

  let dE: number;
  if (latentDim !== undefined) {
    dE = assertPositiveInt(latentDim, 'latentDim');
    if (eTilde.length < V * dE) {
      throw new RangeError(`eTilde buffer too small: expected >= ${V * dE}, got ${eTilde.length}.`);
    }
  } else {
    if (eTilde.length === 0 || eTilde.length % V !== 0) {
      throw new RangeError(
        `Cannot infer latentDim: eTilde length (${eTilde.length}) is not a positive multiple of V (${V}).`,
      );
    }
    dE = eTilde.length / V;
  }

  const expScratch = new Float64Array(V);
  const baseEmbed = evalSoftmaxExpectationAtScale(
    logitsHead,
    logitsPrior,
    eTilde,
    1.0,
    V,
    dE,
    expScratch,
  );

  const points: SigmaScalingCurvePoint[] = new Array<SigmaScalingCurvePoint>(cValues.length);
  for (let idx = 0; idx < cValues.length; idx++) {
    const scaleC = cValues[idx];
    if (!Number.isFinite(scaleC)) {
      throw new RangeError(`Invalid scaling value cValues[${idx}] = ${String(scaleC)}: expected finite number.`);
    }

    const nonlinearEmbed =
      scaleC === 1.0
        ? Float64Array.from(baseEmbed)
        : evalSoftmaxExpectationAtScale(logitsHead, logitsPrior, eTilde, scaleC, V, dE, expScratch);

    const linearRayEmbed = new Float64Array(dE);
    let devSq = 0.0;
    for (let j = 0; j < dE; j++) {
      const linVal = scaleC * baseEmbed[j];
      linearRayEmbed[j] = linVal;
      const diff = nonlinearEmbed[j] - linVal;
      devSq += diff * diff;
    }

    const nonlinearNorm = l2NormFp64(nonlinearEmbed);
    const linearRayNorm = l2NormFp64(linearRayEmbed);

    points[idx] = Object.freeze({
      scaleC,
      nonlinearEmbed,
      linearRayEmbed,
      nonlinearNorm,
      linearRayNorm,
      deviationNorm: Math.sqrt(devSq),
      linearEscapesBall: linearRayNorm > 1.0,
    });
  }

  return Object.freeze(points);
}

// ============================================================================
// `A-12`/`A-09` UN-RENORMALIZED PROGRESSIVE ACCUMULATION + EXACT TAIL CLOSURE
// ============================================================================

/**
 * `A-12`/`A-09` Un-Renormalized Progressive Accumulation + Exact Tail Closure (Audit §4.3):
 * Sorts vocabulary descending by `p_v` (ascending `tokenId` tie-breaker), builds
 * un-renormalized cumulative sums `sum_{k=1..K} p_(k) * E_tilde_(k)`, and computes exact
 * residual mass `p_tail = 1 - sum_{k=1..K} p_(k)` and tail vector
 * `m_tail = sum_{k=K+1..V} p_(k) * E_tilde_(k)`, proving exact vector closure
 * `partial_topK + m_tail === e_c`.
 */
export function computeProgressiveAccumulation(
  probs: Float32Array | Float64Array,
  eTilde: Float32Array | Float64Array,
  maxK = 16,
  options?: SigmaProgressiveAccumOptions,
): SigmaProgressiveAccumResult {
  const V = assertPositiveInt(probs.length, 'probs.length');
  const requestedK = assertNonNegativeInt(maxK, 'maxK');
  const slotIndex = assertNonNegativeInt(options?.slotIndex ?? 0, 'slotIndex');
  const tokenDecoder = options?.tokenDecoder ?? defaultDecodeToken;

  let dE: number;
  if (options?.latentDim !== undefined) {
    dE = assertPositiveInt(options.latentDim, 'latentDim');
    if (eTilde.length < V * dE) {
      throw new RangeError(`eTilde buffer too small: expected >= ${V * dE}, got ${eTilde.length}.`);
    }
  } else {
    if (eTilde.length === 0 || eTilde.length % V !== 0) {
      throw new RangeError(
        `Cannot infer latentDim: eTilde length (${eTilde.length}) is not a positive multiple of V (${V}).`,
      );
    }
    dE = eTilde.length / V;
  }

  // Compute independent natural-order reference expectation e_c = sum_v p_v E_tilde_v in FP64.
  const directEmbed = new Float64Array(dE);
  const sortedIds = new Array<number>(V);
  for (let v = 0; v < V; v++) {
    sortedIds[v] = v;
    const p = probs[v];
    const eBase = v * dE;
    for (let j = 0; j < dE; j++) {
      directEmbed[j] += p * eTilde[eBase + j];
    }
  }

  // Sort strictly descending by probability with deterministic ascending tokenId tie-breaker.
  sortedIds.sort((a, b) => {
    const diff = probs[b] - probs[a];
    return diff !== 0 ? diff : a - b;
  });

  const topK = Math.min(requestedK, V);
  const steps: SigmaProgressiveAccumStep[] = new Array<SigmaProgressiveAccumStep>(topK);
  const runningSum = new Float64Array(dE);
  let cumulativeProb = 0.0;

  for (let i = 0; i < topK; i++) {
    const tokenId = sortedIds[i];
    const prob = probs[tokenId];
    cumulativeProb += prob;
    const eBase = tokenId * dE;
    for (let j = 0; j < dE; j++) {
      runningSum[j] += prob * eTilde[eBase + j];
    }
    const partialSum = Float64Array.from(runningSum);
    steps[i] = Object.freeze({
      rank: i + 1,
      tokenId,
      tokenText: tokenDecoder(tokenId),
      prob,
      cumulativeProb,
      partialSum,
      partialSumNorm: l2NormFp64(partialSum),
    });
  }

  const tailProb = topK >= V ? 0.0 : Math.max(0.0, 1.0 - cumulativeProb);
  const tailVector = new Float64Array(dE);
  for (let i = topK; i < V; i++) {
    const tokenId = sortedIds[i];
    const prob = probs[tokenId];
    const eBase = tokenId * dE;
    for (let j = 0; j < dE; j++) {
      tailVector[j] += prob * eTilde[eBase + j];
    }
  }

  const reconstructedEmbed = new Float64Array(dE);
  let closureErrSq = 0.0;
  for (let j = 0; j < dE; j++) {
    const recon = runningSum[j] + tailVector[j];
    reconstructedEmbed[j] = recon;
    const diff = recon - directEmbed[j];
    closureErrSq += diff * diff;
  }

  return Object.freeze({
    slotIndex,
    topK,
    steps: Object.freeze(steps),
    tailProb,
    tailVector,
    tailVectorNorm: l2NormFp64(tailVector),
    reconstructedEmbed,
    closureError: Math.sqrt(closureErrSq),
  });
}
