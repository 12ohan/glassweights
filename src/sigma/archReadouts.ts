/**
 * Spec-Scale 3B/8B Formula Engine, Strictly Linear 5-Mode Rooflines (`T <= 65,536`),
 * Read-Only Training Freeze & Acceptance Supervision Cards (`A-69`, `A-71`), and
 * Isolated Discrete-Masked Reference Curve (`A-44`) for NVIDIA Nemotron-Labs-Sigma (3B / 8B)
 * (`src/sigma/archReadouts.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§3.3, §6.3, §7.2, §7.3, §10.3, §11.1).
 *
 * Hard epistemic & isolation locks:
 *   - Production 3B/8B formula metrics & rooflines are permanently badged `SPEC FORMULA · NOT EXECUTED`.
 *   - Training freeze (`A-69`) and acceptance supervision (`A-71`) cards are permanently badged
 *     `READ-ONLY · NO GRADIENTS` (zero gradients, zero optimizer state, zero training loops).
 *   - Exact Mode B AR preservation holds STRICTLY ONLY during Draft-Modifier training — NEVER during
 *     Phased DMD (`49.4 -> 56.1` HumanEval) or Acceptance Training (sign-test `p >= 0.10 / 0.69`).
 *   - `computeIsolatedMaskedParadigmReference` is 100% self-contained with ZERO `src/diffusion/` imports.
 *   - ZERO DOM, WebGL, Node built-ins, ambient RNG, or forbidden literal strings in UI copy.
 *
 * 100% clean-room original TypeScript.
 */

import { createSigmaPrng, deriveSigmaSeed } from './prng';
import { SIGMA_MINI_CONFIGS, SIGMA_PROD_CONFIGS } from './spec';
import type { SigmaKvHistBytes, SigmaMode, SigmaModelScale } from './types';

// ============================================================================
// PERMANENT EPISTEMIC BADGES
// ============================================================================

/** Permanent badge stamped on every production 3B/8B closed-form formula & roofline readout. */
export const SPEC_FORMULA_BADGE = 'SPEC FORMULA · NOT EXECUTED' as const;

/** Permanent badge stamped on strictly read-only training & supervision cards (`A-69`, `A-71`). */
export const READ_ONLY_TRAINING_BADGE = 'READ-ONLY · NO GRADIENTS' as const;

// ============================================================================
// 1. CLOSED-FORM 3B / 8B PRODUCTION SPEC METRICS (`A-21` / `A-67`)
// ============================================================================

export type SigmaLatentCarryBytes = 4 | 8;

export interface SigmaHbmPackedCfgOverheadNote {
  readonly h100TransformerOverheadPct: 1.8;
  readonly h100PerNfeOverheadPct: 4.2;
  readonly browserCpuM3OverM2Range: readonly [1.5, 1.62];
  readonly summary: string;
}

export interface SigmaProdSpecMetrics {
  readonly badge: typeof SPEC_FORMULA_BADGE;
  readonly executedInBrowser: false;
  readonly scale: SigmaModelScale;
  readonly configId: 'C1' | 'C2';
  readonly modelName: string;
  readonly numHiddenLayers: 26 | 34;
  readonly hiddenSize: 3072 | 4096;
  readonly intermediateSize: 9216 | 14336;
  readonly qProjOutDim: 4096;
  readonly kvProjOutDim: 1024;
  readonly vocabSize: 131072;
  readonly latentDim: 16;
  readonly blockSize: 32;
  readonly drafterLoraRank: 128;

  // Exact reconciled parameter counts (`0 B` diff across 42/42 HF shards)
  readonly backboneParams: number;
  /** Backbone linear matrix parameters `N_L * P_layer` (excluding `2*d` RMSNorm weights). */
  readonly backboneLinearParams: number;
  readonly backboneNormParams: number;
  readonly singleVocabMatrixParams: number;
  readonly twoVdParams: number;
  readonly threeVdParams: number;
  readonly auxF32Params: number;
  readonly auxBf16Params: number;
  readonly auxTotalParams: number;
  readonly totalParams2VD: number;
  readonly totalParams3VD: number;
  readonly headlineParams2VDExclAux: number;
  readonly structuralParams3VDExclAux: number;

  // Dual-denominator Aux disclosure (Director Addendum Guard #4)
  readonly auxShareWholeDualHead: number;
  readonly auxShareWholeDualHeadPct: number;
  readonly auxShareVocabPlusAux: number;
  readonly auxShareVocabPlusAuxPct: number;
  readonly diffusionHeadShareWholePct: number;

  // Paper Mode C trained drafter breakdown (`arxiv.tex:4757`)
  readonly drafterLoraParams: number;
  readonly drafterHeadParams: number;
  readonly drafterTotalParams: number;
  readonly drafterHeadShare: number;
  readonly drafterHeadSharePct: number;

  // Geometry & dense-compute ratios
  readonly vocabToHiddenRatio: number;
  readonly latentToHiddenRatio: number;
  readonly sinusoidalToHiddenRatio: number;
  readonly readoutToBackboneFlopRatio: number;
  readonly layerNlDeadDenseFraction: number;
  readonly layerNlDeadDensePct: number;

  // Persistent KV-to-latent element & parameterized byte ratios (`C-5`, `S24`)
  readonly kvElementsPerToken: number;
  readonly latentElementsPerToken: 16;
  readonly kvToLatentElementRatio: 3328 | 4352;
  readonly bHistBytes: SigmaKvHistBytes;
  readonly zBytes: SigmaLatentCarryBytes;
  readonly kvBytesPerToken: number;
  readonly latentBytesPerToken: number;
  readonly kvToLatentByteRatio: number;

  // Exact FLOP coefficients & attention crossovers (`Audit §6.3, §10.3`)
  readonly pLayerLinear: number;
  readonly backboneFlopCoeffCbb: number;
  readonly readoutFlopsPerToken: number;
  readonly pEFlopsPerToken: number;
  readonly attnFlopsPerTokenPerPrefix: number;
  readonly tCrossBackboneOnly: 14208 | 26624;
  readonly tCrossFullDenseHead: number;
  readonly tCrossFullDenseHeadCeil: number;
  readonly tCrossFullDenseHeadPlusPE: number;
  readonly twoTCross: number;
  readonly twoTCrossCeil: number;

  // H100 HBM-bound packed-CFG contrast vs. browser CPU compute-bound execution
  readonly hbmPackedCfgNote: SigmaHbmPackedCfgOverheadNote;
}

const HBM_PACKED_CFG_OVERHEAD_NOTE: SigmaHbmPackedCfgOverheadNote = Object.freeze({
  h100TransformerOverheadPct: 1.8,
  h100PerNfeOverheadPct: 4.2,
  browserCpuM3OverM2Range: Object.freeze([1.5, 1.62] as const),
  summary:
    'Batch-1 HBM-bound serving amortizes weight + 1x prefix KV reads across packed M3 CFG rows (Sigma-unreg-3B, L′=32, BF16, single H100: +1.8% transformer, +4.2% per NFE), whereas browser CPU V8 execution is compute-bound (M3/M2 = 1.50x-1.62x at T_hist = 64, still beating 2.00x via 1x prefix conservation).',
});

/**
 * Computes exact closed-form production `3B` or `8B` architectural metrics, dual-denominator
 * auxiliary shares, Mode C drafter head share, parameterized KV-to-latent byte ratios, and
 * exact attention crossovers (`T_cross,bb`, `T_cross,full`, `2 * T_cross`).
 *
 * Permanently badged `SPEC FORMULA · NOT EXECUTED`.
 */
export function computeProdSpecMetrics(
  scale: SigmaModelScale,
  bHistBytes: SigmaKvHistBytes = 2,
  zBytes: SigmaLatentCarryBytes = 4,
): SigmaProdSpecMetrics {
  if (bHistBytes !== 1 && bHistBytes !== 2 && bHistBytes !== 4) {
    throw new RangeError(`Invalid bHistBytes ${String(bHistBytes)}: expected 1, 2, or 4.`);
  }
  if (zBytes !== 4 && zBytes !== 8) {
    throw new RangeError(`Invalid zBytes ${String(zBytes)}: expected 4 or 8.`);
  }

  const cfg = SIGMA_PROD_CONFIGS[scale];
  const N = cfg.numHiddenLayers;
  const d = cfg.hiddenSize;
  const dQ = cfg.qProjOutDim;
  const dKv = cfg.kvProjOutDim;
  const dFf = cfg.intermediateSize;
  const V = cfg.vocabSize;
  const dE = cfg.latentDim;

  // Per-layer linear matrix count strictly excluding `2 * d` RMSNorm weights.
  const pLayerLinear = 2 * d * dQ + 2 * d * dKv + 3 * d * dFf;
  const backboneLinearParams = N * pLayerLinear;
  const backboneNormParams = N * 2 * d + d;
  const twoVdParams = 2 * V * d;
  const threeVdParams = 3 * V * d;

  const auxShareWholeDualHead = cfg.auxTotalParams / cfg.totalParams3VD;
  const auxShareVocabPlusAux = cfg.auxTotalParams / (threeVdParams + cfg.auxTotalParams);
  const diffusionHeadShareWholePct = (cfg.singleVocabMatrixParams / cfg.totalParams3VD) * 100.0;

  const drafterHeadShare = cfg.drafterHeadParams / cfg.drafterTotalParams;

  const kvElementsPerToken = 2 * N * dKv;
  const kvBytesPerToken = kvElementsPerToken * bHistBytes;
  const latentBytesPerToken = dE * zBytes;
  const kvToLatentByteRatio = kvBytesPerToken / latentBytesPerToken;

  const backboneFlopCoeffCbb = 2 * backboneLinearParams;
  const readoutFlopsPerToken = 2 * d * V;
  const pEFlopsPerToken = 2 * V * dE;
  const attnFlopsPerTokenPerPrefix = 4 * N * dQ;

  const tCrossFullDenseHead = (backboneFlopCoeffCbb + readoutFlopsPerToken) / attnFlopsPerTokenPerPrefix;
  const tCrossFullDenseHeadPlusPE =
    (backboneFlopCoeffCbb + readoutFlopsPerToken + pEFlopsPerToken) / attnFlopsPerTokenPerPrefix;
  const twoTCross = 2.0 * tCrossFullDenseHead;

  return Object.freeze({
    badge: SPEC_FORMULA_BADGE,
    executedInBrowser: false,
    scale,
    configId: cfg.configId,
    modelName: cfg.modelName,
    numHiddenLayers: cfg.numHiddenLayers,
    hiddenSize: cfg.hiddenSize,
    intermediateSize: cfg.intermediateSize,
    qProjOutDim: cfg.qProjOutDim,
    kvProjOutDim: cfg.kvProjOutDim,
    vocabSize: cfg.vocabSize,
    latentDim: cfg.latentDim,
    blockSize: cfg.blockSize,
    drafterLoraRank: cfg.drafterLoraRank,

    backboneParams: cfg.backboneParams,
    backboneLinearParams,
    backboneNormParams,
    singleVocabMatrixParams: cfg.singleVocabMatrixParams,
    twoVdParams,
    threeVdParams,
    auxF32Params: cfg.auxF32Params,
    auxBf16Params: cfg.auxBf16Params,
    auxTotalParams: cfg.auxTotalParams,
    totalParams2VD: cfg.totalParams2VD,
    totalParams3VD: cfg.totalParams3VD,
    headlineParams2VDExclAux: cfg.headlineParams2VDExclAux,
    structuralParams3VDExclAux: cfg.structuralParams3VDExclAux,

    auxShareWholeDualHead,
    auxShareWholeDualHeadPct: auxShareWholeDualHead * 100.0,
    auxShareVocabPlusAux,
    auxShareVocabPlusAuxPct: auxShareVocabPlusAux * 100.0,
    diffusionHeadShareWholePct,

    drafterLoraParams: cfg.drafterLoraParams,
    drafterHeadParams: cfg.drafterHeadParams,
    drafterTotalParams: cfg.drafterTotalParams,
    drafterHeadShare,
    drafterHeadSharePct: drafterHeadShare * 100.0,

    vocabToHiddenRatio: V / d,
    latentToHiddenRatio: dE / d,
    sinusoidalToHiddenRatio: cfg.sinusoidalDim / d,
    readoutToBackboneFlopRatio: readoutFlopsPerToken / backboneFlopCoeffCbb,
    layerNlDeadDenseFraction: cfg.layerNlDeadDenseFraction,
    layerNlDeadDensePct: cfg.layerNlDeadDenseFraction * 100.0,

    kvElementsPerToken,
    latentElementsPerToken: cfg.latentDim,
    kvToLatentElementRatio: cfg.kvToLatentElementRatio,
    bHistBytes,
    zBytes,
    kvBytesPerToken,
    latentBytesPerToken,
    kvToLatentByteRatio,

    pLayerLinear,
    backboneFlopCoeffCbb,
    readoutFlopsPerToken,
    pEFlopsPerToken,
    attnFlopsPerTokenPerPrefix,
    tCrossBackboneOnly: cfg.tCrossBackboneOnly,
    tCrossFullDenseHead,
    tCrossFullDenseHeadCeil: Math.ceil(tCrossFullDenseHead),
    tCrossFullDenseHeadPlusPE,
    twoTCross,
    twoTCrossCeil: Math.ceil(twoTCross),

    hbmPackedCfgNote: HBM_PACKED_CFG_OVERHEAD_NOTE,
  });
}

// ============================================================================
// 2. CONTEXTUAL 5-MODE ROOFLINES (`A-67`, LINEAR CALLS/BYTES VS. FLOPS)
// ============================================================================

export type SigmaRooflineRegime = 'mini' | 'prod_65k';

export interface SigmaFiveModeRooflineOptions {
  readonly scale: SigmaModelScale;
  readonly regime: SigmaRooflineRegime;
  /** Cached clean prefix length `T >= 0` (`<= 65,536` in `prod_65k`). */
  readonly T: number;
  /** Persistent KV byte width `b_hist in {1, 2, 4}` (default `2` B `BF16`). */
  readonly bHistBytes?: SigmaKvHistBytes;
  /** Mode A denoising step count `N` (`N + 1` passes with terminal MAP readout; default `32`). */
  readonly nStepsA?: number;
  /** Mode A' Phased DMD pass count `M` (Paper Alg. 3; default `4`). */
  readonly mStepsAPrime?: number;
  /** Commit stride `S in [1, L']` for Modes A and A' (default `L'`). */
  readonly strideS?: number;
  /** Mode C mean accepted drafts per round `AL = E[a] in [0, L']` (`mu = AL + 1`; default `4.0` prod / `3.0` mini). */
  readonly meanAcceptAL?: number;
  /** Mode D candidate sequence length `L_cand >= 1` (default `L'`). */
  readonly lCand?: number;
  /** Mode D self-conditioning pass multiplier `kappa_fb in {1, 2}` (default `2`). */
  readonly kappaFb?: 1 | 2;
}

export interface SigmaModeRooflineEntry {
  readonly mode: SigmaMode;
  readonly label: string;
  readonly role: 'decode' | 'score';
  /** Forward calls per emitted (or scored) symbol. */
  readonly callsPerSymbol: number;
  /** Active query rows processed per symbol. */
  readonly activeRowsPerSymbol: number;
  /** Attention `(query, key)` pairs per symbol. */
  readonly attentionPairsPerSymbol: number;
  /** Total linear + head + readout + attention FLOPs per symbol (`P_layer` excludes `2*d` norm). */
  readonly flopsPerSymbol: number;
  /** Weight + persistent KV bytes moved from HBM per symbol (`B = 1`). */
  readonly bytesMovedPerSymbol: number;
  /** Weight-only bytes moved per symbol. */
  readonly weightBytesPerSymbol: number;
  /** Persistent KV prefix bytes moved per symbol. */
  readonly kvBytesPerSymbol: number;
  /** Arithmetic intensity `FLOPs / Byte` under batch-1 HBM streaming. */
  readonly arithmeticIntensityFlopsPerByte: number;
  /** Ratio `flopsPerSymbol / modeB.flopsPerSymbol` (strictly `=== 1.0` for Mode B, `> 1.0` for all others). */
  readonly flopsRatioVsModeB: number;
  /** Ratio `bytesMovedPerSymbol / modeB.bytesMovedPerSymbol` (`< 1.0` indicates batch-1 HBM win over Mode B!). */
  readonly bytesRatioVsModeB: number;
  /** Ratio `callsPerSymbol / modeB.callsPerSymbol`. */
  readonly callsRatioVsModeB: number;
}

export interface SigmaFiveModeRooflineResult {
  readonly badge: typeof SPEC_FORMULA_BADGE;
  readonly scale: SigmaModelScale;
  readonly regime: SigmaRooflineRegime;
  readonly T: number;
  readonly bHistBytes: SigmaKvHistBytes;
  readonly blockSize: number;
  readonly strideS: number;
  readonly nStepsA: number;
  readonly mStepsAPrime: number;
  readonly meanAcceptAL: number;
  readonly lCand: number;
  readonly kappaFb: 1 | 2;
  /** Per-layer linear parameter count `P_layer` strictly excluding `2 * d` RMSNorm weights. */
  readonly pLayerExclNorm: number;
  readonly tCrossBackboneOnly: number;
  readonly tCrossFullDenseHead: number;
  readonly twoTCross: number;
  readonly modes: Readonly<Record<SigmaMode, SigmaModeRooflineEntry>>;
  readonly orderedModes: readonly SigmaModeRooflineEntry[];
  /** Mathematical invariant: Mode B is ALWAYS the strict FLOPs/symbol lower floor. */
  readonly modeBIsStrictFlopFloor: boolean;
  /** Lowest weight+KV bytes/symbol decoding mode (`'A_prime'`, `'C'`, or `'B'`). */
  readonly hbmDecodeWinnerMode: 'A' | 'A_prime' | 'B' | 'C';
  readonly hbmModeAPrimeBeatsModeB: boolean;
  readonly hbmModeCBeatsModeB: boolean;
}

export interface SigmaRooflineSweepResult {
  readonly badge: typeof SPEC_FORMULA_BADGE;
  readonly scale: SigmaModelScale;
  readonly regime: SigmaRooflineRegime;
  readonly minT: number;
  readonly maxT: number;
  readonly tCrossBackboneOnly: number;
  readonly tCrossFullDenseHead: number;
  readonly tCrossFullDenseHeadCeil: number;
  readonly twoTCross: number;
  readonly twoTCrossCeil: number;
  /** True iff BOTH `T_cross` and `2 * T_cross` render inside `[minT, maxT]`. */
  readonly bothCrossoversInRange: boolean;
  /** True iff Mode B stays the strict FLOPs/symbol floor across every swept `T`. */
  readonly modeBStrictFloorAcrossSweep: boolean;
  readonly points: readonly SigmaFiveModeRooflineResult[];
}

/**
 * Computes the strictly linear 5-mode Calls/Bytes-vs.-FLOPs roofline comparator (`A-67`)
 * using `P_layer = 2*d*d_q + 2*d*d_kv + 3*d*d_ff` (strictly excluding `2*d` RMSNorm weights).
 *
 * Proves mathematically that **Mode B is ALWAYS the strict FLOPs/symbol lower floor**,
 * while **Mode A' and Mode C win in Calls & Weight+KV Bytes Moved / Symbol** under batch-1 HBM ceilings.
 */
export function computeFiveModeRoofline(
  opts: SigmaFiveModeRooflineOptions,
): SigmaFiveModeRooflineResult {
  const { scale, regime, T } = opts;
  if (!Number.isFinite(T) || T < 0.0) {
    throw new RangeError(`Invalid prefix length T=${String(T)}: expected finite >= 0.`);
  }
  const bHistBytes: SigmaKvHistBytes = opts.bHistBytes ?? 2;
  if (bHistBytes !== 1 && bHistBytes !== 2 && bHistBytes !== 4) {
    throw new RangeError(`Invalid bHistBytes ${String(bHistBytes)}: expected 1, 2, or 4.`);
  }

  const isProd = regime === 'prod_65k';
  const cfg = isProd ? SIGMA_PROD_CONFIGS[scale] : SIGMA_MINI_CONFIGS[scale];
  const N = cfg.numHiddenLayers;
  const d = cfg.hiddenSize;
  const dQ = cfg.qProjOutDim;
  const dKv = cfg.kvProjOutDim;
  const dFf = cfg.intermediateSize;
  const V = cfg.vocabSize;
  const dE = cfg.latentDim;
  const L = cfg.blockSize;
  const weightBytesPerElem = isProd ? 2 : 4; // BF16 on production 3B/8B vs. FP32 on miniature

  const nStepsA = opts.nStepsA ?? 32;
  const mStepsAPrime = opts.mStepsAPrime ?? 4;
  const strideS = opts.strideS ?? L;
  const meanAcceptAL = opts.meanAcceptAL ?? (isProd ? 4.0 : 3.0);
  const lCand = opts.lCand ?? L;
  const kappaFb: 1 | 2 = opts.kappaFb ?? 2;

  if (!Number.isInteger(nStepsA) || nStepsA < 1) {
    throw new RangeError(`Invalid nStepsA ${String(nStepsA)}: expected integer >= 1.`);
  }
  if (!Number.isInteger(mStepsAPrime) || mStepsAPrime < 1) {
    throw new RangeError(`Invalid mStepsAPrime ${String(mStepsAPrime)}: expected integer >= 1.`);
  }
  if (!Number.isInteger(strideS) || strideS < 1 || strideS > L) {
    throw new RangeError(`Invalid strideS ${String(strideS)}: expected integer in [1, ${L}].`);
  }
  if (!Number.isFinite(meanAcceptAL) || meanAcceptAL < 0.0 || meanAcceptAL > L) {
    throw new RangeError(`Invalid meanAcceptAL ${String(meanAcceptAL)}: expected finite in [0, ${L}].`);
  }
  if (!Number.isInteger(lCand) || lCand < 1) {
    throw new RangeError(`Invalid lCand ${String(lCand)}: expected integer >= 1.`);
  }
  if (kappaFb !== 1 && kappaFb !== 2) {
    throw new RangeError(`Invalid kappaFb ${String(kappaFb)}: expected 1 or 2.`);
  }

  // Strictly linear per-layer weight count excluding `2*d` RMSNorm parameters.
  const pLayerExclNorm = 2 * d * dQ + 2 * d * dKv + 3 * d * dFf;
  const pBbLinear = N * pLayerExclNorm;
  const cBb = 2 * pBbLinear;
  const cHead = 2 * d * V;
  const cOpLogitPost = 2 * V * dE;
  const cPE = 2 * V * dE;
  const attnPerPair = 4 * N * dQ;

  const tCrossBackboneOnly = cBb / attnPerPair;
  const tCrossFullDenseHead = (cBb + cHead) / attnPerPair;
  const twoTCross = 2.0 * tCrossFullDenseHead;

  // Per-call batch-1 HBM traffic: backbone linear weights + 1 active vocab head + cached KV prefix.
  const weightBytesPerCall = (pBbLinear + V * d) * weightBytesPerElem;
  const kvBytesPerCall = 2 * N * dKv * T * bHistBytes;
  const bytesPerCall = weightBytesPerCall + kvBytesPerCall;

  // ---- Mode B: Exact Causal AR Decode (Stream 1, M1) — STRICT FLOPs/SYMBOL LOWER FLOOR ----
  const bCalls = 1.0;
  const bRows = 1.0;
  const bPairs = T + 1.0;
  const bFlops = cBb + cHead + attnPerPair * bPairs;
  const bWeightBytes = bCalls * weightBytesPerCall;
  const bKvBytes = bCalls * kvBytesPerCall;
  const bBytes = bCalls * bytesPerCall;

  // ---- Mode A: Blockwise Continuous Diffusion (N steps + 1 terminal MAP pass, fused M4 commit) ----
  const aPasses = nStepsA + 1;
  const aCalls = aPasses / strideS;
  const aRows = (aPasses * L + strideS) / strideS;
  const aPairs =
    (strideS * T + 0.5 * strideS * (strideS + 1) + aPasses * (L * T + L * L)) / strideS;
  // Layer-N_L pruned clean rows skip ar_head; terminal MAP pass skips p@E while keeping Op-LogitPost.
  const aFlops =
    aRows * cBb +
    ((aPasses * L) / strideS) * (cHead + cOpLogitPost) +
    ((nStepsA * L) / strideS) * cPE +
    attnPerPair * aPairs;
  const aWeightBytes = aCalls * weightBytesPerCall;
  const aKvBytes = aCalls * kvBytesPerCall;
  const aBytes = aCalls * bytesPerCall;

  // ---- Mode A': Phased DMD U3 Distilled Continuous Diffusion (Paper Alg. 3 exact M passes) ----
  const apCalls = mStepsAPrime / strideS;
  const apRows = (mStepsAPrime * L + strideS) / strideS;
  const apPairs =
    (strideS * T + 0.5 * strideS * (strideS + 1) + mStepsAPrime * (L * T + L * L)) / strideS;
  const apInteriorSteps = Math.max(0, mStepsAPrime - 1);
  const apFlops =
    apRows * cBb +
    ((mStepsAPrime * L) / strideS) * (cHead + cOpLogitPost) +
    ((apInteriorSteps * L) / strideS) * cPE +
    attnPerPair * apPairs;
  const apWeightBytes = apCalls * weightBytesPerCall;
  const apKvBytes = apCalls * kvBytesPerCall;
  const apBytes = apCalls * bytesPerCall;

  // ---- Mode C: Self-Speculative Decoding (Schedule III-A: 2 calls/round, mu = AL + 1 symbols) ----
  const muC = meanAcceptAL + 1.0;
  const cCalls = 2.0 / muC;
  const cRows = (2 * L + 1) / muC;
  const cPairs = ((2 * L + 1) * T + 0.5 * (3 * L * L + L)) / muC;
  // Pass 1 drafts L' (head + Op-LogitPost, MAP bypass skips p@E) + bonus Row 0 (AR head) + Pass 2 verifies L' (AR head).
  const cFlops =
    cRows * cBb +
    ((2 * L + 1) / muC) * cHead +
    (L / muC) * cOpLogitPost +
    attnPerPair * cPairs;
  const cWeightBytes = cCalls * weightBytesPerCall;
  const cKvBytes = cCalls * kvBytesPerCall;
  const cBytes = cCalls * bytesPerCall;

  // ---- Mode D: Single-Block M5 Variational ELBO (K_diff=128 + K_rec=8, kappa_fb in {1, 2}) ----
  const kDiff = cfg.modeDKDiff; // 128
  const kRec = cfg.modeDKRec;   // 8
  const dTotalPasses = kappaFb * (kDiff + kRec); // 272 (kappa=2) or 136 (kappa=1)
  const dContractionPasses = kappaFb === 2 ? 2 * kDiff + kRec : kDiff; // 264 or 128
  const dCalls = dTotalPasses / lCand;
  const dRows = dTotalPasses; // lCand rows per pass / lCand scored symbols = dTotalPasses
  const dPairs = dTotalPasses * (T + lCand);
  const dFlops =
    dRows * (cBb + cHead + cOpLogitPost) +
    dContractionPasses * cPE +
    attnPerPair * dPairs;
  const dWeightBytes = dCalls * weightBytesPerCall;
  const dKvBytes = dCalls * kvBytesPerCall;
  const dBytes = dCalls * bytesPerCall;

  const makeEntry = (
    mode: SigmaMode,
    label: string,
    role: 'decode' | 'score',
    callsPerSymbol: number,
    activeRowsPerSymbol: number,
    attentionPairsPerSymbol: number,
    flopsPerSymbol: number,
    weightBytesPerSymbol: number,
    kvBytesPerSymbol: number,
    bytesMovedPerSymbol: number,
  ): SigmaModeRooflineEntry =>
    Object.freeze({
      mode,
      label,
      role,
      callsPerSymbol,
      activeRowsPerSymbol,
      attentionPairsPerSymbol,
      flopsPerSymbol,
      bytesMovedPerSymbol,
      weightBytesPerSymbol,
      kvBytesPerSymbol,
      arithmeticIntensityFlopsPerByte: bytesMovedPerSymbol > 0 ? flopsPerSymbol / bytesMovedPerSymbol : 0.0,
      flopsRatioVsModeB: flopsPerSymbol / bFlops,
      bytesRatioVsModeB: bytesMovedPerSymbol / bBytes,
      callsRatioVsModeB: callsPerSymbol / bCalls,
    });

  const entryA = makeEntry(
    'A',
    `Mode A (Diffusion N=${nStepsA}, S=${strideS})`,
    'decode',
    aCalls,
    aRows,
    aPairs,
    aFlops,
    aWeightBytes,
    aKvBytes,
    aBytes,
  );
  const entryAPrime = makeEntry(
    'A_prime',
    `Mode A' (Phased DMD M=${mStepsAPrime}, S=${strideS})`,
    'decode',
    apCalls,
    apRows,
    apPairs,
    apFlops,
    apWeightBytes,
    apKvBytes,
    apBytes,
  );
  const entryB = makeEntry(
    'B',
    'Mode B (Causal AR M1)',
    'decode',
    bCalls,
    bRows,
    bPairs,
    bFlops,
    bWeightBytes,
    bKvBytes,
    bBytes,
  );
  const entryC = makeEntry(
    'C',
    `Mode C (Self-Spec III-A, AL=${meanAcceptAL.toFixed(1)})`,
    'decode',
    cCalls,
    cRows,
    cPairs,
    cFlops,
    cWeightBytes,
    cKvBytes,
    cBytes,
  );
  const entryD = makeEntry(
    'D',
    `Mode D (M5 ELBO, kappa_fb=${kappaFb}, L_cand=${lCand})`,
    'score',
    dCalls,
    dRows,
    dPairs,
    dFlops,
    dWeightBytes,
    dKvBytes,
    dBytes,
  );

  const orderedModes: readonly SigmaModeRooflineEntry[] = Object.freeze([
    entryB,
    entryAPrime,
    entryC,
    entryA,
    entryD,
  ]);

  const modeBIsStrictFlopFloor =
    entryB.flopsPerSymbol < entryA.flopsPerSymbol &&
    entryB.flopsPerSymbol < entryAPrime.flopsPerSymbol &&
    entryB.flopsPerSymbol < entryC.flopsPerSymbol &&
    entryB.flopsPerSymbol < entryD.flopsPerSymbol;

  const decodeCandidates: readonly SigmaModeRooflineEntry[] = [entryA, entryAPrime, entryB, entryC];
  let bestHbm = entryB;
  for (let i = 0; i < decodeCandidates.length; i++) {
    if (decodeCandidates[i].bytesMovedPerSymbol < bestHbm.bytesMovedPerSymbol) {
      bestHbm = decodeCandidates[i];
    }
  }

  return Object.freeze({
    badge: SPEC_FORMULA_BADGE,
    scale,
    regime,
    T,
    bHistBytes,
    blockSize: L,
    strideS,
    nStepsA,
    mStepsAPrime,
    meanAcceptAL,
    lCand,
    kappaFb,
    pLayerExclNorm,
    tCrossBackboneOnly,
    tCrossFullDenseHead,
    twoTCross,
    modes: Object.freeze({
      A: entryA,
      A_prime: entryAPrime,
      B: entryB,
      C: entryC,
      D: entryD,
    }),
    orderedModes,
    modeBIsStrictFlopFloor,
    hbmDecodeWinnerMode: bestHbm.mode as 'A' | 'A_prime' | 'B' | 'C',
    hbmModeAPrimeBeatsModeB:
      entryAPrime.bytesMovedPerSymbol < entryB.bytesMovedPerSymbol &&
      entryAPrime.callsPerSymbol < entryB.callsPerSymbol,
    hbmModeCBeatsModeB:
      entryC.bytesMovedPerSymbol < entryB.bytesMovedPerSymbol &&
      entryC.callsPerSymbol < entryB.callsPerSymbol,
  });
}

/**
 * Sweeps the 5-mode roofline over prefix lengths `T`:
 *   - `'prod_65k'`: `T in [0 .. 65,536]` including exact crossover landmarks `T_cross,bb`,
 *     `ceil(T_cross,full)` (`16,099` 3B / `28,552` 8B), and `ceil(2 * T_cross)` (`32,197` / `57,104`).
 *   - `'mini'`: `T in [0 .. 512]` covering `T_max_viz = 128`, `T_headroom = 256`, and miniature
 *     crossovers (`115 / 230` C1; `212 / 424` C2).
 */
export function buildRooflineSweep(
  scale: SigmaModelScale,
  regime: SigmaRooflineRegime,
  overrides?: Omit<SigmaFiveModeRooflineOptions, 'scale' | 'regime' | 'T'>,
): SigmaRooflineSweepResult {
  const probeZero = computeFiveModeRoofline({ ...overrides, scale, regime, T: 0 });
  const tCrossBb = Math.round(probeZero.tCrossBackboneOnly);
  const tCrossFullCeil = Math.ceil(probeZero.tCrossFullDenseHead);
  const twoTCrossCeil = Math.ceil(probeZero.twoTCross);

  const baseGrid =
    regime === 'prod_65k'
      ? [0, 512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 40960, 49152, 57344, 65536]
      : [0, 16, 32, 64, 96, 128, 192, 256, 320, 384, 448, 512];

  const tSet = new Set<number>(baseGrid);
  tSet.add(tCrossBb);
  tSet.add(tCrossFullCeil);
  tSet.add(twoTCrossCeil);

  const sortedTs = Array.from(tSet).sort((a, b) => a - b);
  const points = sortedTs.map((T) =>
    computeFiveModeRoofline({ ...overrides, scale, regime, T }),
  );

  const minT = sortedTs[0];
  const maxT = sortedTs[sortedTs.length - 1];
  const bothCrossoversInRange =
    probeZero.tCrossFullDenseHead <= maxT && probeZero.twoTCross <= maxT;
  const modeBStrictFloorAcrossSweep = points.every((pt) => pt.modeBIsStrictFlopFloor);

  return Object.freeze({
    badge: SPEC_FORMULA_BADGE,
    scale,
    regime,
    minT,
    maxT,
    tCrossBackboneOnly: probeZero.tCrossBackboneOnly,
    tCrossFullDenseHead: probeZero.tCrossFullDenseHead,
    tCrossFullDenseHeadCeil: tCrossFullCeil,
    twoTCross: probeZero.twoTCross,
    twoTCrossCeil,
    bothCrossoversInRange,
    modeBStrictFloorAcrossSweep,
    points: Object.freeze(points),
  });
}

// ============================================================================
// 3. `A-69` 5-STAGE TRAINING FREEZE & MODE B AR PRESERVATION MATRIX (READ-ONLY)
// ============================================================================

export type SigmaTrainingStageId =
  | 'pretraining'
  | 'sft'
  | 'phased_dmd'
  | 'draft_modifier'
  | 'acceptance_training';

export interface SigmaA69TrainingStageRow {
  readonly id: SigmaTrainingStageId;
  readonly stageIndex: 1 | 2 | 3 | 4 | 5;
  readonly stageName: string;
  readonly objectiveSummary: string;
  readonly trainableParams: readonly string[];
  readonly frozenParams: readonly string[];
  /** Hard factual lock: strictly `true` ONLY for `draft_modifier`! */
  readonly preservesExactModeBAr: boolean;
  readonly arPreservationVerdict: string;
  readonly empiricalEvidenceNote: string;
  readonly citation: string;
}

export interface SigmaA69TrainingFreezeMatrix {
  readonly badge: typeof READ_ONLY_TRAINING_BADGE;
  readonly readOnly: true;
  readonly hasGradients: false;
  readonly hasOptimizerState: false;
  readonly exactModeBArPreservationStageId: 'draft_modifier';
  readonly hardFactualLockSummary: string;
  readonly stages: readonly SigmaA69TrainingStageRow[];
}

export const SIGMA_A69_TRAINING_FREEZE_MATRIX: SigmaA69TrainingFreezeMatrix = Object.freeze({
  badge: READ_ONLY_TRAINING_BADGE,
  readOnly: true,
  hasGradients: false,
  hasOptimizerState: false,
  exactModeBArPreservationStageId: 'draft_modifier',
  hardFactualLockSummary:
    'Exact Mode B AR preservation holds STRICTLY ONLY during Draft-Modifier training (shared backbone & ar_head frozen, draft adapter disabled on verify). It does NOT hold during Phased DMD (3B HumanEval shifts 49.4 -> 56.1) or Acceptance Training (whole shared backbone unfrozen; only sign-test non-significant p >= 0.10 / 0.69).',
  stages: Object.freeze([
    Object.freeze({
      id: 'pretraining',
      stageIndex: 1,
      stageName: 'Pretraining',
      objectiveSummary:
        'Joint dual-stream causal AR (Stream 1) + continuous block diffusion (Stream 2) with MS-SUSReg on S^15 and P_B = 32 monotonic Bernstein schedule.',
      trainableParams: Object.freeze([
        'Shared backbone (26L/34L Ministral-3 layers + final RMSNorm)',
        'embed_tokens (U), ar_head (P_c), diffusion_head (P_z)',
        'Continuous anchors E, Layer-0 projections (A_z, A_c, A_t)',
        'P_B = 32 Bernstein increments & gamma_bounds endpoints',
      ]),
      frozenParams: Object.freeze(['None (full dual-stream optimization)']),
      preservesExactModeBAr: false,
      arPreservationVerdict: 'NOT preserved (base dual-stream pretraining updates all weights).',
      empiricalEvidenceNote:
        'Trains unified 3B/8B weight-tied dual-stream representations from scratch/continual base.',
      citation: 'arxiv.tex:376-484, 1485-1626',
    }),
    Object.freeze({
      id: 'sft',
      stageIndex: 2,
      stageName: 'SFT',
      objectiveSummary:
        'Supervised instruction fine-tuning over 848,087 conversations, ChatML control tokens (IDs 10-17; U-repair on affected 8B initialization only), and YaRN context extension 4,096 -> 8,192 (rho_ext: 0.25 -> 0.50).',
      trainableParams: Object.freeze([
        'Shared backbone (26L/34L)',
        'embed_tokens (U, affected 8B rows only for near-zero repair)',
        'diffusion_head, ar_head, A_z, A_c, A_t',
      ]),
      frozenParams: Object.freeze([
        'E, schedule and endpoints (release removes ar_head after SFT)',
      ]),
      preservesExactModeBAr: false,
      arPreservationVerdict: 'NOT preserved (SFT updates shared backbone and embeddings).',
      empiricalEvidenceNote:
        '848,087 instruction conversations; extends context window from 4,096 to 8,192 via YaRN 0.50.',
      citation: 'arxiv.tex:4262-4302',
    }),
    Object.freeze({
      id: 'phased_dmd',
      stageIndex: 3,
      stageName: 'Phased DMD',
      objectiveSummary:
        'Few-step distribution matching distillation (M in {2, 4, 8, 16} phases) on uniform log-NSR grid for fast Mode A-prime generation.',
      trainableParams: Object.freeze([
        'Shared backbone student (26L/34L)',
        'diffusion_head (P_z), continuous front-end (A_z, A_c, A_t)',
      ]),
      frozenParams: Object.freeze([
        'E, schedule, endpoints, ar_head and teacher reference',
      ]),
      preservesExactModeBAr: false,
      arPreservationVerdict:
        'NOT preserved (modifying shared backbone changes Mode B AR outputs).',
      empiricalEvidenceNote:
        'tab:specdec-undistilled documents clear AR quality shift after DMD, e.g., 3B HumanEval 49.4 -> 56.1.',
      citation: 'arxiv.tex:3500-3820, 4879, 4885',
    }),
    Object.freeze({
      id: 'draft_modifier',
      stageIndex: 4,
      stageName: 'Draft-Modifier',
      objectiveSummary:
        'Trains Pass-1-only Mode C continuous drafter adapter: Q,V LoRA (r = 128) across all N_L layers + dedicated W_out,2^draft head (440.14M 3B / 594.80M 8B; head share 91.48% / 90.26%).',
      trainableParams: Object.freeze([
        'Pass-1-only Q,V LoRA adapters (r = 128, strictly disabled on Pass-2 verify & Row 0)',
        'Dedicated draft readout head W_out,2^draft (V x d)',
      ]),
      frozenParams: Object.freeze([
        'ENTIRE shared backbone (26L/34L + final RMSNorm)',
        'embed_tokens (U), ar_head (P_c), diffusion_head (P_z)',
        'Continuous anchors E, A_z, A_c, A_t, and noise schedule',
      ]),
      preservesExactModeBAr: true,
      arPreservationVerdict:
        'EXACT MODE B AR PRESERVED (strictly the ONLY stage with exact bit-level AR preservation).',
      empiricalEvidenceNote:
        'Shared backbone & ar_head remain 100% frozen and draft adapters are disabled on verify and Mode B.',
      citation: 'arxiv.tex:4752, 4757, 4859-4860',
    }),
    Object.freeze({
      id: 'acceptance_training',
      stageIndex: 5,
      stageName: 'Acceptance Training',
      objectiveSummary:
        'Zero-LoRA end-to-end self-speculative acceptance optimization using LK-hybrid loss over [1..min(a+1, L\')] plus 128-token AR retention KL (powers HF distill-spec-* checkpoints).',
      trainableParams: Object.freeze([
        'Whole shared backbone (26L/34L unfrozen, zero LoRA adapters)',
        'diffusion_head (P_z)',
      ]),
      frozenParams: Object.freeze([
        'E, schedule, endpoints, ar_head; frozen reference AR teacher used solely to compute the 128-token retention KL regularizer',
      ]),
      preservesExactModeBAr: false,
      arPreservationVerdict:
        'NOT exact (whole shared backbone is unfrozen; AR shifts slightly, only sign-test non-significant).',
      empiricalEvidenceNote:
        'tab:specdec-acc reports small AR drift with two-sided sign-test p >= 0.10 / 0.69 — statistically close, NOT exact preservation.',
      citation: 'arxiv.tex:4836-4842, 4890-4999',
    }),
  ]),
});

// ============================================================================
// 4. `A-71` ACCEPTANCE-SUPERVISION SPOTLIGHT CARD (READ-ONLY)
// ============================================================================

export interface SigmaA71AcceptanceSupervisionCard {
  readonly badge: typeof READ_ONLY_TRAINING_BADGE;
  readonly readOnly: true;
  readonly hasGradients: false;
  readonly hasOptimizerState: false;
  readonly title: string;
  readonly supervisionWindowFormula: string;
  readonly lkHybridLossFormula: string;
  readonly tauLK: 3;
  readonly topKPerDistribution: 200;
  readonly tvStopGradientScale: 0.5;
  readonly retentionKlTotalTokens: 128;
  readonly retentionKlDraftTokens: 32;
  readonly retentionKlContextTokens: 96;
  readonly retentionKlFormula: string;
  readonly scopeNote: string;
  readonly citation: string;
}

export interface SigmaA71WindowEvaluation {
  readonly badge: typeof READ_ONLY_TRAINING_BADGE;
  readonly blockSize: number;
  readonly acceptedCount: number;
  /** 1-indexed active supervision upper bound `min(a + 1, L')`. */
  readonly supervisedCount: number;
  /** 1-indexed supervised slot ordinals `[1 .. min(a + 1, L')]`. */
  readonly supervisedSlotsOneBased: readonly number[];
  /** 0-indexed supervised slot indices `[0 .. min(a, L' - 1)]`. */
  readonly supervisedSlotsZeroBased: readonly number[];
  readonly retentionKlContextTokens: 96;
  readonly retentionKlDraftTokens: 32;
  readonly retentionKlTotalTokens: 128;
}

export const SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD: SigmaA71AcceptanceSupervisionCard = Object.freeze({
  badge: READ_ONLY_TRAINING_BADGE,
  readOnly: true,
  hasGradients: false,
  hasOptimizerState: false,
  title: 'A-71 Acceptance-Supervision Spotlight (LK-Hybrid + 128-Token Retention KL)',
  supervisionWindowFormula: 'j in [1 .. min(a + 1, L\')]',
  lkHybridLossFormula:
    'L_acc = λ_DMD L_DMD + λ_LK L_LK + λ̂_ret L_ret. L_LK = E[mean_j(ν_j KL(p_3 || q_3) + (1−ν_j) TV(p_3,q_3) − log q_1(v★))]; ν_j = exp(−0.5 sg(1−TV(p_3,q_3))). p: verifier, q: draft.',
  tauLK: 3,
  topKPerDistribution: 200,
  tvStopGradientScale: 0.5,
  retentionKlTotalTokens: 128,
  retentionKlDraftTokens: 32,
  retentionKlContextTokens: 96,
  retentionKlFormula:
    'L_retain = (1 / 128) * sum_{pos in last 128 (96 context + 32 draft)} KL(p_ref_AR^(pos) || p_curr_AR^(pos))',
  scopeNote:
    'Strictly read-only educational specification of arxiv.tex:4890-4999. Supervises every accepted draft slot plus the first mismatch slot (a + 1, capped at L\') over the union of each distribution’s top 200 (up to 400). Renormalize both at temperature 3 and the draft at temperature 1 on that same union. Use stop-gradient (sg) inside the exponential, paired with 128-token AR retention KL.',
  citation: 'arxiv.tex:4890-4999',
});

/**
 * Pure read-only helper evaluating the active `[1..min(a + 1, L')]` supervision slice and
 * `96 + 32 = 128`-token retention KL window for interactive Drawer inspection (zero gradients).
 */
export function evaluateA71SupervisionWindow(
  acceptedCount: number,
  blockSize = 32,
): SigmaA71WindowEvaluation {
  if (!Number.isInteger(blockSize) || blockSize < 1) {
    throw new RangeError(`Invalid blockSize ${String(blockSize)}: expected integer >= 1.`);
  }
  if (!Number.isInteger(acceptedCount) || acceptedCount < 0 || acceptedCount > blockSize) {
    throw new RangeError(
      `Invalid acceptedCount ${String(acceptedCount)}: expected integer in [0, ${blockSize}].`,
    );
  }
  const supervisedCount = Math.min(acceptedCount + 1, blockSize);
  const oneBased: number[] = [];
  const zeroBased: number[] = [];
  for (let i = 0; i < supervisedCount; i++) {
    oneBased.push(i + 1);
    zeroBased.push(i);
  }
  return Object.freeze({
    badge: READ_ONLY_TRAINING_BADGE,
    blockSize,
    acceptedCount,
    supervisedCount,
    supervisedSlotsOneBased: Object.freeze(oneBased),
    supervisedSlotsZeroBased: Object.freeze(zeroBased),
    retentionKlContextTokens: 96 as const,
    retentionKlDraftTokens: 32 as const,
    retentionKlTotalTokens: 128 as const,
  });
}

// ============================================================================
// 5. ISOLATED DISCRETE-MASKED PARADIGM REFERENCE (`A-44`, ZERO `src/diffusion/` IMPORTS)
// ============================================================================

export type SigmaMaskedSlotState = 'MASKED' | 'LOCKED';

export interface SigmaIsolatedMaskedStep {
  readonly stepIndex: number;
  readonly progress: number;
  /** Fraction of block slots currently in discrete `[MASK]` state (`1.0 -> 0.0`). */
  readonly maskedFraction: number;
  readonly unmaskedCount: number;
  /** Per-slot discrete mask state (`true` = `MASKED`, `false` = hard-locked discrete token). */
  readonly slotIsMasked: readonly boolean[];
  readonly slotStateLabels: readonly SigmaMaskedSlotState[];
  /** Per-slot step-function confidence (`0.0` while `MASKED`, permanently locked `>= 0.92` once unmasked). */
  readonly slotConfidence: Float64Array;
  /** Causal AR reference locked count at this step (`min(L', stepIndex)` strictly left-to-right). */
  readonly arLeftToRightLockedCount: number;
}

export interface SigmaIsolatedMaskedParadigmReference {
  readonly badge: typeof SPEC_FORMULA_BADGE;
  readonly paradigm: 'discrete_masked_reference';
  readonly selfContainedZeroSiblingImports: true;
  readonly blockSize: number;
  readonly numSteps: number;
  readonly seed: number;
  /** Per-slot discrete unmasking step `k_unmask[j] in [1..steps]` (permanent hard lock). */
  readonly slotUnmaskStep: Int32Array;
  /** Ordered slot indices in the order they permanently unmask (non-left-to-right). */
  readonly unmaskOrder: Int32Array;
  /** Step-by-step discrete unmasking curve (`length === steps + 1`, from step `0` all-MASKED to step `steps` all-LOCKED). */
  readonly steps: readonly SigmaIsolatedMaskedStep[];
  readonly isolationNote: string;
}

/**
 * 100% self-contained analytical discrete-masked reference curve for View 4 `A-44`
 * 3-Paradigm Comparator (`Causal AR` vs. `Discrete Masked` vs. `Sigma Continuous Diffusion`).
 *
 * Uses a deterministic cosine unmasking schedule with permanent hard slot locking (`MASKED -> LOCKED`)
 * to contrast directly against Sigma's non-freezing continuous trajectories — with ZERO imports
 * from `src/diffusion/` or any sibling directory.
 */
export function computeIsolatedMaskedParadigmReference(
  LPrime: number,
  steps: number,
  seed = 0x0a44d15c,
): SigmaIsolatedMaskedParadigmReference {
  if (!Number.isInteger(LPrime) || LPrime < 1) {
    throw new RangeError(`Invalid LPrime ${String(LPrime)}: expected integer >= 1.`);
  }
  if (!Number.isInteger(steps) || steps < 1) {
    throw new RangeError(`Invalid steps ${String(steps)}: expected integer >= 1.`);
  }

  const resolvedSeed = seed >>> 0;
  const rng = createSigmaPrng(deriveSigmaSeed(resolvedSeed, 'A44_ISOLATED_MASKED_REF', LPrime, steps));

  // Deterministic confidence-priority permutation (non-left-to-right unmasking order).
  const priorities = new Float64Array(LPrime);
  const orderIndices: number[] = [];
  for (let j = 0; j < LPrime; j++) {
    priorities[j] = rng.nextFloat64();
    orderIndices.push(j);
  }
  orderIndices.sort((a, b) => priorities[b] - priorities[a]);
  const unmaskOrder = Int32Array.from(orderIndices);

  // Per-slot hard-locked confidence once unmasked (deterministic in [0.92, 0.99]).
  const lockedConfPerSlot = new Float64Array(LPrime);
  for (let j = 0; j < LPrime; j++) {
    lockedConfPerSlot[j] = 0.92 + 0.07 * rng.nextFloat64();
  }

  // Cosine unmasking quota: unmasked(k) = round(L' * (1 - cos((pi / 2) * (k / steps)))),
  // guaranteed monotone non-decreasing from 0 at k = 0 to L' at k = steps.
  const quotaPerStep = new Int32Array(steps + 1);
  quotaPerStep[0] = 0;
  for (let k = 1; k < steps; k++) {
    const frac = 1.0 - Math.cos(0.5 * Math.PI * (k / steps));
    const q = Math.round(LPrime * frac);
    quotaPerStep[k] = Math.max(quotaPerStep[k - 1], Math.min(LPrime, q));
  }
  quotaPerStep[steps] = LPrime;

  // Record exact permanent lock step k_unmask[j] in [1..steps] for each slot.
  const slotUnmaskStep = new Int32Array(LPrime);
  let assigned = 0;
  for (let k = 1; k <= steps; k++) {
    const target = quotaPerStep[k];
    while (assigned < target && assigned < LPrime) {
      slotUnmaskStep[unmaskOrder[assigned]] = k;
      assigned++;
    }
  }

  const curve: SigmaIsolatedMaskedStep[] = [];
  for (let k = 0; k <= steps; k++) {
    const slotIsMasked: boolean[] = new Array<boolean>(LPrime);
    const slotStateLabels: SigmaMaskedSlotState[] = new Array<SigmaMaskedSlotState>(LPrime);
    const slotConfidence = new Float64Array(LPrime);
    let unmaskedCount = 0;

    for (let j = 0; j < LPrime; j++) {
      const isMasked = k < slotUnmaskStep[j];
      slotIsMasked[j] = isMasked;
      slotStateLabels[j] = isMasked ? 'MASKED' : 'LOCKED';
      slotConfidence[j] = isMasked ? 0.0 : lockedConfPerSlot[j];
      if (!isMasked) {
        unmaskedCount++;
      }
    }

    curve.push(
      Object.freeze({
        stepIndex: k,
        progress: k / steps,
        maskedFraction: (LPrime - unmaskedCount) / LPrime,
        unmaskedCount,
        slotIsMasked: Object.freeze(slotIsMasked),
        slotStateLabels: Object.freeze(slotStateLabels),
        slotConfidence,
        arLeftToRightLockedCount: Math.min(LPrime, k),
      }),
    );
  }

  return Object.freeze({
    badge: SPEC_FORMULA_BADGE,
    paradigm: 'discrete_masked_reference',
    selfContainedZeroSiblingImports: true,
    blockSize: LPrime,
    numSteps: steps,
    seed: resolvedSeed,
    slotUnmaskStep,
    unmaskOrder,
    steps: Object.freeze(curve),
    isolationNote:
      'Self-contained analytical discrete-masked reference curve (cosine quota, permanent MASKED -> LOCKED transition, zero sibling-directory imports).',
  });
}
