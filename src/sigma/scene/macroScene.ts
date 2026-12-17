/**
 * View 1 (`Macro`) Headless 3D Spatial Scene Builder for NVIDIA Nemotron-Labs-Sigma (3B / 8B)
 * (`src/sigma/scene/macroScene.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md`
 *   (§5.2, §7.1, §10.4, §11.1 View 1, §11.3 Act I, §12, §13.3).
 *
 * Landing True-3D WebGL2 Editorial Drafting-Table Stage (`#F7F8FA`, `128x128` `RG32F` Atlas):
 *   1. Single weight-tied `26L` (3B / C1) <-> `34L` (8B / C2) Focus-Stack spine (NEVER two parallel towers!):
 *      - Expanded architectural bays for Layer 0 Front-End + `FP32 -> BF16` Cast Weir (`0` AdaLN in `L1..L_N`),
 *        Focus Layer `L*` (`13` / `17` default), Penultimate Layer `L_{N-1}`, and Final Layer `L_N` Pruned Cap;
 *      - Pleated middle stacks (`L1..L*-1`, `L*+1..L_{N-2}`) showing exact `26L` vs `34L` depth morph.
 *   2. Fixed-`d_q / d_kv` `3B <-> 8B` Morph (`A-19`):
 *      - Spine residual width (`d = 24 -> 32`, prod `3072 -> 4096`) and SwiGLU FFN width (`d_ff = 72 -> 112`,
 *        prod `9216 -> 14336`) morph proportionally while GQA `Q` (`d_q = 4096`) & `KV` (`d_kv = 1024`) stay
 *        physically locked with dimension calipers.
 *   3. Layer-0 Continuous Front-End & Golden-Amber `FP32 -> BF16` Cast Weir (`0` AdaLN in `L1..L_N`):
 *      - Three converging continuous tributaries: `z_t / sqrt(v_z) * A_z` (oxide-red),
 *        `sqrt(16) * e_fb * A_c` (emerald), and `phi(gamma) * A_t` (`64D` sinusoidal, ochre).
 *   4. Bifurcated Emerald (`e_fb <- e_c`) & Oxide-Red (`z_s`) Feedback Loops + Stream-1 AR Lane & Persistent `O(T)` KV Slab:
 *      - Elevated `FlatFlowRibbonsPass` sweeping return arcs with clean 3D separation, plus Stream-1
 *        `embed_tokens`, persistent `O(T)` clean KV cache monolith, `ar_head`, and 17-bit discrete Return Valve.
 *   5. Detachable Violet `U` Quarantine Lane:
 *      - Rendered when Mode A packed `M3` CFG (`w > 1`) is active, visibly blocked by a dashed quarantine
 *        barrier from the persistent Stream-1 KV slab (`1x` prefix conservation, `+L' * T` pairs saved).
 *   6. Layer-`N_L` Pruned Cap + Live Click-to-Zero-Out Ablation (`A-25`):
 *      - Clearly distinguishes Ops 1–3 (`Norm_1`, `W_K`, `W_V` — teal LIVE) vs Ops 4–10 (`W_Q`..`Head` —
 *        ghosted PRUNED when `policy.pruneLayerNL` is ON, solid amber under HF Eager `_encode_clean()`).
 *      - Executes the LIVE `zeroOutPrunedRowMask` hook from `forward.ts`, writing live `RG32F` delta
 *        heatmaps into the `128x128` atlas and proving exact `0.000000` delta at `N_L` (`94.59% / 96.15%`
 *        dead dense saved) vs non-zero corruption at `N_L - 1`.
 *   7. Compact `< 1%` Aux Strip (`A-21`, Guard #4 Dual-Denominator Disclosure):
 *      - Compares whole-model `Aux` (`0.056%` 3B / `0.028%` 8B) and Vocab+Aux (`0.198%` / `0.154%`) against
 *        `diffusion_head` (`9.50%` / `5.95%`).
 *   8. `A-76` AR-to-Continuous Opening Beat Morph (`openingBeatMorph in [0, 1]`, default `1.0`):
 *      - At `0.0`, highlights causal Stream-1 AR (`embed_tokens -> spine -> ar_head + KV`) with Stream-2
 *        continuous front-end and feedback loops faded out; smoothly morphs to full dual-stream at `1.0`.
 *
 * 100% clean-room pure headless TypeScript:
 *   - ZERO DOM, WebGL execution, Node built-ins, or `Math.random()`.
 *   - ZERO edits to `src/render/*`, `src/shared/*`, or `src/scene/*`; strictly allowed shared imports only.
 *   - ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` in any landmark, badge, callout, tooltip, or pick string.
 */

import { add3, scale3, type AABB } from '../../render/camera';
import type { PickBox } from '../../render/pick';
import type { DimensionCaliper, LandmarkAnchor, Vec3 } from '../../render/primitives';
import {
  FRAME_XY_AXES,
  FRAME_XZ_AXES,
  makeSheetFrame3D,
} from '../../render/sheetFrame';
import type { ActiveSheetCellGrid } from '../../shared/overlayLayout';
import { computeProdSpecMetrics, type SigmaProdSpecMetrics } from '../archReadouts';
import {
  buildSigmaAttentionMask,
  computeExactAttentionPairs,
  computeLayerNLDeadDenseFraction,
} from '../attention';
import {
  assembleLayer0Continuous,
  embedCleanTokens,
  finalizeLayerChunkState,
  initLayerChunkState,
  runBackboneForward,
  stepLayerChunk,
  type SigmaBackboneForwardResult,
  type SigmaLayer0AssemblyResult,
} from '../forward';
import { createSigmaPrng, deriveSigmaSeed } from '../prng';
import { denseReadoutFp64Acc } from '../readout';
import { alphaFromGammaFp64, sigmaFromGammaFp64 } from '../schedule';
import type { SigmaBranchState, SigmaSession } from '../session';
import {
  createExecutionCoord,
  SIGMA_DUAL_SCALE_RATIOS,
  SIGMA_LAYER_NL_OPERATORS,
} from '../spec';
import type {
  SigmaMaskKind,
  SigmaModelScale,
  SigmaWeights,
  SigmaZeroOutPrunedRowMask,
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
  computeSigmaBoundsFromPoints,
  encodeSigmaPickMetadata,
  formatSigmaFixed,
  LINE_STYLE_ACTIVE,
  LINE_STYLE_BF16_GOLD,
  LINE_STYLE_GUIDE,
  LINE_STYLE_NEUTRAL,
  packSigmaPickBoxFromAabb,
  packSigmaPickBoxFromFrame,
  RIBBON_COLOR_AMBER,
  RIBBON_COLOR_CYAN,
  RIBBON_COLOR_EMERALD,
  RIBBON_COLOR_PERIWINKLE,
  RIBBON_KIND_ARROW_NEG_X,
  RIBBON_KIND_ARROW_POS_X,
  RIBBON_KIND_ARROW_POS_Y,
  RIBBON_KIND_BOX,
  SHEET_HL_ACTIVE,
  SHEET_HL_BF16_GOLD,
  SHEET_HL_DIMMED,
  SHEET_HL_NORMAL,
  SHEET_HL_OPERAND_A,
  SHEET_HL_OPERAND_B,
  SHEET_HL_PATHWAY,
  SHEET_KIND_GHOST_RAIL,
  SHEET_KIND_STANDARD,
  SHEET_ROLE_ACTIVATION,
  SHEET_ROLE_KV_K,
  SHEET_ROLE_NORM,
  SHEET_ROLE_RESIDUAL,
  SHEET_ROLE_WEIGHT,
  SIGMA_COLORS,
  SIGMA_DUAL_SCALE_DISCLOSURE,
  SIGMA_NO_ADALN_PLAQUE,
  SigmaAtlasPacker,
  SigmaFlatFlowBufferBuilder,
  SigmaLineBufferBuilder,
  SigmaRibbonBufferBuilder,
  SigmaSheetBufferBuilder,
  SigmaSolidBufferBuilder,
  validateSigmaSceneGeometry,
  withSigmaAlpha,
} from './provenance';
import type {
  MacroViewTelemetry,
  SigmaMacroAblationReadout,
  SigmaMacroAuxStripMetrics,
  SigmaMacroSceneOptions,
  SigmaPickBoxMeta,
  SigmaProvenanceBadge,
  SigmaSpatialScene,
  SigmaSummaryMetric,
} from './types';

// ============================================================================
// CANONICAL PART IDS & STRUCTURAL CONSTANTS
// ============================================================================

export const SIGMA_MACRO_PART_IDS = Object.freeze({
  layer0Weir: 'macro_layer0_weir',
  tributaryZ: 'macro_l0_tributary_z',
  tributaryEFb: 'macro_l0_tributary_efb',
  tributaryTime: 'macro_l0_tributary_time',
  stream1Embed: 'macro_stream1_embed',
  focusLayer: 'macro_focus_layer',
  layerNMinus1: 'macro_layer_n_minus_1',
  layerNLCap: 'macro_layer_nl_cap',
  pleatLower: 'macro_pleat_lower',
  pleatUpper: 'macro_pleat_upper',
  kvSlab: 'macro_kv_slab',
  feedbackEmerald: 'macro_feedback_emerald',
  feedbackOxide: 'macro_feedback_oxide',
  uQuarantineLane: 'macro_u_quarantine_lane',
  auxStrip: 'macro_aux_strip',
  arHead: 'macro_ar_head',
  diffusionHead: 'macro_diffusion_head',
} as const);

/** Two deterministic clean rows used in the live `M4` Layer-`N_L` zero-out ablation probe (`A-25`). */
const MACRO_PROBE_CLEAN_TOKENS: readonly [number, number] = Object.freeze([67, 68]); // 'stream', 'clean'

/** Locked physical width of GQA `Q` & `KV` sub-blocks across BOTH 3B & 8B (`A-19`). */
const FIXED_Q_BLOCK_WIDTH = 4.2;
const FIXED_KV_BLOCK_WIDTH = 1.05; // Exact 4:1 GQA ratio (4096 : 1024)

// ============================================================================
// INTERNAL MATH & LIVE PROBE HELPERS
// ============================================================================

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  return clamp(v, 0, 1);
}

function smoothstep01(t: number): number {
  const x = clamp01(t);
  return x * x * (3 - 2 * x);
}

function maxAbsDiffRange(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  offset: number,
  length: number,
): number {
  let maxDiff = 0.0;
  for (let i = 0; i < length; i += 1) {
    const d = Math.abs(a[offset + i]! - b[offset + i]!);
    if (d > maxDiff) {
      maxDiff = d;
    }
  }
  return maxDiff;
}

function l2NormSlice(arr: ArrayLike<number>, offset: number, length: number): number {
  let sumSq = 0.0;
  for (let i = 0; i < length; i += 1) {
    const v = arr[offset + i]!;
    sumSq += v * v;
  }
  return Math.sqrt(sumSq);
}

interface MacroLiveProbeResult {
  readonly layer0: SigmaLayer0AssemblyResult;
  readonly refBackbone: SigmaBackboneForwardResult;
  readonly ablatedBackbone: SigmaBackboneForwardResult | null;
  readonly focusHiddenNoisy: Float32Array;
  readonly penultHiddenNoisy: Float32Array;
  readonly uLaneHidden: Float32Array;
  readonly noisyDeltaGrid: Float32Array;
  readonly eFbScaled: Float32Array;
  readonly gamma: number;
  readonly guidanceScaleEff: number;
  readonly kClean: number;
  readonly blockSize: number;
  readonly ablation: SigmaMacroAblationReadout;
}

function resolveBranchForMacro(
  session: SigmaSession,
  branchId?: string,
): SigmaBranchState {
  if (branchId !== undefined) {
    const found = session.getBranch(branchId);
    if (!found) {
      throw new RangeError(`Unknown Sigma branch "${branchId}" in buildSigmaMacroScene.`);
    }
    return found;
  }
  return session.getActiveBranch();
}

function resolveActiveMaskKind(
  branch: SigmaBranchState,
  showUQuarantineLane: boolean,
): SigmaMaskKind {
  switch (branch.mode) {
    case 'B':
      return 'M1';
    case 'C':
      return branch.policy.modeCSchedule === 'III-A' ? 'M_III_A' : 'M2';
    case 'D':
      return 'M5';
    case 'A_prime':
    case 'A': {
      const trace = branch.lastModeATrace;
      if (trace) {
        const snapshot = trace.steps[branch.lastCoord.stepIndex];
        return snapshot?.maskKind ?? 'M2'; // terminal conditional MAP, not the last transition
      }
      if (showUQuarantineLane) {
        return branch.policy.useFusedM4 && branch.pendingCleanTokenIds.length > 0 ? 'M4' : 'M3';
      }
      return branch.policy.useFusedM4 && branch.pendingCleanTokenIds.length > 0 ? 'M4' : 'M2';
    }
  }
}

/**
 * Executes a 100% read-only live forward probe through `assembleLayer0Continuous` and the
 * unified 26L/34L backbone (snapping `L*` and `L_{N-1}` via resumable `stepLayerChunk`),
 * plus the live `zeroOutPrunedRowMask` ablation hook (`A-25`) on clean `M4` rows `[0, 1]`.
 *
 * Guarantees:
 *   - NEVER mutates `branch.kvCache` or `weights`.
 *   - When `ablateLayerIndex === N_L`, proves exact `0.000000` delta on both noisy-block
 *     readout logits/expectations and all `N_L` layers of clean-row persistent KV!
 *   - When `ablateLayerIndex < N_L` (e.g. `N_L - 1`), measures the true non-zero corruption
 *     delta on Layer-`N_L` KV writes and noisy-block readout outputs!
 */
function runMacroLiveProbe(
  branch: SigmaBranchState,
  weights: SigmaWeights,
  focusLayerIndex: number,
  resolvedAblateLayer: number | null,
  includeUncondInProbe: boolean,
): MacroLiveProbeResult {
  const cfg = weights.config;
  const numLayers = cfg.numHiddenLayers;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const lPrime = cfg.blockSize;
  const kClean = MACRO_PROBE_CLEAN_TOKENS.length;
  const cachedPrefixLen = branch.kvCache.materializedLen;

  // 1. Source live z_t, unsteered e_fb, and gamma from active trace or deterministic CRN probe.
  let zT: Float64Array;
  let eFb: Float32Array;
  let gamma: number;
  let guidanceScaleEff = includeUncondInProbe ? 2.0 : 1.0;

  const trace = branch.mode === 'A' || branch.mode === 'A_prime' ? branch.lastModeATrace : undefined;
  if (trace && trace.steps.length > 0) {
    const snap = trace.steps[branch.lastCoord.stepIndex];
    zT = Float64Array.from((snap?.zT ?? trace.finalZT).subarray(0, lPrime * dE));
    eFb = Float32Array.from((snap?.eFbIn ?? trace.finalEFb).subarray(0, lPrime * dE));
    gamma = snap?.gammaT ?? trace.terminalGamma;
    guidanceScaleEff = trace.guidanceScale;
  } else {
    const prng = createSigmaPrng(
      deriveSigmaSeed(branch.crnSeed, 'macro_live_probe', branch.modelScale, branch.mode),
    );
    zT = prng.fillGaussianF64(new Float64Array(lPrime * dE), 1.0);
    // Construct honest interior B^16 convex combination of E_tilde anchors for unsteered e_fb.
    eFb = new Float32Array(lPrime * dE);
    for (let s = 0; s < lPrime; s += 1) {
      const tokA = (64 + s * 5) % V;
      const tokB = (88 + s * 7) % V;
      const wA = 0.62;
      const wB = 0.38;
      for (let j = 0; j < dE; j += 1) {
        eFb[s * dE + j] =
          wA * weights.eTilde[tokA * dE + j]! + wB * weights.eTilde[tokB * dE + j]!;
      }
    }
    gamma =
      branch.mode === 'B'
        ? 0.5 * (weights.gammaBounds[0] + weights.gammaBounds[1])
        : Number.isFinite(branch.lastCoord.gamma)
          ? branch.lastCoord.gamma
          : weights.gammaBounds[1];
  }

  const sqrtDe = Math.sqrt(dE);
  const eFbScaled = new Float32Array(lPrime * dE);
  for (let i = 0; i < lPrime * dE; i += 1) {
    eFbScaled[i] = Math.fround(sqrtDe * eFb[i]!);
  }

  // 2. Live Layer-0 continuous front-end assembly (`z_var`, `A_z`, `A_c`, `A_t`, `FP32 -> BF16` weir).
  const layer0 = assembleLayer0Continuous(zT, eFb, gamma, true, weights, {
    measureWeirDelta: true,
    applyBf16WeirCast: false,
    seqLen: lPrime,
  });

  // 3. Build fused M4 clean-append + noisy-block [+ optional packed U] input tensor.
  const cleanHidden = embedCleanTokens(MACRO_PROBE_CLEAN_TOKENS, weights);
  const qRows = kClean + lPrime + (includeUncondInProbe ? lPrime : 0);
  const fusedInput = new Float32Array(qRows * d);
  fusedInput.set(cleanHidden, 0);
  fusedInput.set(layer0.hCond, kClean * d);
  if (includeUncondInProbe) {
    fusedInput.set(layer0.hUncond, (kClean + lPrime) * d);
  }

  const maskM4 = buildSigmaAttentionMask({
    kind: 'M4',
    cachedPrefixLen,
    cleanRows: kClean,
    blockSize: lPrime,
    includeUncond: includeUncondInProbe,
  });

  const posIds = new Int32Array(qRows);
  for (let i = 0; i < kClean; i += 1) {
    posIds[i] = cachedPrefixLen + i;
  }
  for (let i = 0; i < lPrime; i += 1) {
    posIds[kClean + i] = cachedPrefixLen + kClean + i;
  }
  if (includeUncondInProbe) {
    for (let i = 0; i < lPrime; i += 1) {
      posIds[kClean + lPrime + i] = i;
    }
  }

  const kvReadOnly = cachedPrefixLen > 0 ? branch.kvCache : null;

  // 4. Reference unpruned pass via resumable chunk stepper (bit-exact with runBackboneForward)
  //    capturing exact hidden snapshots at focusLayerIndex and L_{N-1}.
  let chunkState = initLayerChunkState({
    weights,
    inputHidden: fusedInput,
    mask: maskM4,
    positionIds: posIds,
    kvCache: kvReadOnly,
    zeroOutPrunedRowMask: null,
  });

  const focusHiddenAll = new Float32Array(qRows * d);
  const penultHiddenAll = new Float32Array(qRows * d);

  while (!chunkState.done) {
    const nextL = chunkState.nextLayerIndex;
    let nearestTarget: number = numLayers;
    if (focusLayerIndex >= nextL && focusLayerIndex < nearestTarget) {
      nearestTarget = focusLayerIndex;
    }
    if (numLayers - 1 >= nextL && numLayers - 1 < nearestTarget) {
      nearestTarget = numLayers - 1;
    }
    const step = Math.max(1, Math.min(4, nearestTarget - nextL + 1));
    chunkState = stepLayerChunk(chunkState, step);
    const finishedLayer = chunkState.nextLayerIndex - 1;
    if (finishedLayer === focusLayerIndex) {
      focusHiddenAll.set(chunkState.hidden);
    }
    if (finishedLayer === numLayers - 1) {
      penultHiddenAll.set(chunkState.hidden);
    }
  }
  const refBackbone = finalizeLayerChunkState(chunkState);

  const focusHiddenNoisy = Float32Array.from(
    focusHiddenAll.subarray(kClean * d, (kClean + lPrime) * d),
  );
  const penultHiddenNoisy = Float32Array.from(
    penultHiddenAll.subarray(kClean * d, (kClean + lPrime) * d),
  );
  const uLaneHidden = includeUncondInProbe
    ? Float32Array.from(
        refBackbone.finalHidden.subarray((kClean + lPrime) * d, (kClean + 2 * lPrime) * d),
      )
    : Float32Array.from(layer0.hUncond);

  // 5. Execute LIVE Layer-N_L / arbitrary-layer Zero-Out Ablation hook (`A-25`).
  const deadDense = computeLayerNLDeadDenseFraction({
    hiddenSize: cfg.hiddenSize,
    intermediateSize: cfg.intermediateSize,
    qProjOutDim: cfg.qProjOutDim,
    kvProjOutDim: cfg.kvProjOutDim,
    vocabSize: cfg.vocabSize,
  });

  const noisyDeltaGrid = new Float32Array(lPrime * d);
  let ablatedBackbone: SigmaBackboneForwardResult | null = null;
  let maxOutputDelta = 0.0;
  let maxKvDelta = 0.0;

  if (resolvedAblateLayer !== null) {
    const zeroOutMask: SigmaZeroOutPrunedRowMask = {
      layerIndex: resolvedAblateLayer,
      rowIndices: [0, 1],
    };
    ablatedBackbone = runBackboneForward({
      weights,
      inputHidden: fusedInput,
      mask: maskM4,
      positionIds: posIds,
      kvCache: kvReadOnly,
      zeroOutPrunedRowMask: zeroOutMask,
    });

    // Compare noisy-block final hidden states element-wise for the RG32F delta heatmap.
    const noisyOff = kClean * d;
    const noisyLen = lPrime * d;
    for (let i = 0; i < noisyLen; i += 1) {
      const diff = Math.abs(
        ablatedBackbone.finalHidden[noisyOff + i]! - refBackbone.finalHidden[noisyOff + i]!,
      );
      noisyDeltaGrid[i] = diff;
      if (diff > maxOutputDelta) {
        maxOutputDelta = diff;
      }
    }

    // Compare full non-collapsible readout logits & expected embeddings on noisy block.
    const alphaT = alphaFromGammaFp64(gamma);
    const sigmaT = sigmaFromGammaFp64(gamma);
    const refReadout = denseReadoutFp64Acc({
      hidden: refBackbone.finalHidden.subarray(noisyOff, noisyOff + noisyLen),
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT,
      sigmaT,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: branch.policy.disableOutputPrior,
    });
    const ablReadout = denseReadoutFp64Acc({
      hidden: ablatedBackbone.finalHidden.subarray(noisyOff, noisyOff + noisyLen),
      diffusionHead: weights.diffusionHead,
      eTilde: weights.eTilde,
      zT,
      alphaT,
      sigmaT,
      seqLen: lPrime,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: branch.policy.disableOutputPrior,
    });

    const logitDelta = maxAbsDiffRange(
      ablReadout.posteriorLogits,
      refReadout.posteriorLogits,
      0,
      refReadout.posteriorLogits.length,
    );
    const embedDelta = maxAbsDiffRange(
      ablReadout.expectedEmbed,
      refReadout.expectedEmbed,
      0,
      refReadout.expectedEmbed.length,
    );
    maxOutputDelta = Math.max(maxOutputDelta, logitDelta, embedDelta);

    // Compare persistent KV writes across ALL N_L layers on clean rows [0, 1].
    const cleanKvLen = kClean * cfg.kvProjOutDim;
    for (let l = 0; l < numLayers; l += 1) {
      const kDiff = maxAbsDiffRange(ablatedBackbone.keys[l]!, refBackbone.keys[l]!, 0, cleanKvLen);
      const vDiff = maxAbsDiffRange(
        ablatedBackbone.values[l]!,
        refBackbone.values[l]!,
        0,
        cleanKvLen,
      );
      if (kDiff > maxKvDelta) maxKvDelta = kDiff;
      if (vDiff > maxKvDelta) maxKvDelta = vDiff;
    }
  }

  const isLosslessLayerNL =
    resolvedAblateLayer === numLayers && maxOutputDelta === 0.0 && maxKvDelta === 0.0;

  let statusLabel: string;
  if (resolvedAblateLayer === null) {
    statusLabel = branch.policy.pruneLayerNL
      ? `Pruned Cap ready (click L${numLayers} or L${numLayers - 1} to run live zero-out)`
      : `HF Eager _encode_clean(): all 10 ops run on L${numLayers} (${formatSigmaFixed(deadDense.percent, 2)}% dead dense wasted)`;
  } else if (isLosslessLayerNL) {
    statusLabel = `L${numLayers} Zero-Out LOSSLESS: 0.000000 output & KV delta (${deadDense.numerator}/${deadDense.denominator} = ${formatSigmaFixed(deadDense.percent, 2)}% dead dense saved)`;
  } else {
    statusLabel = `PREMATURE L${resolvedAblateLayer} Zero-Out CORRUPTED: output delta ${formatSigmaFixed(maxOutputDelta, 4)}, KV delta ${formatSigmaFixed(maxKvDelta, 4)}`;
  }

  const ablation: SigmaMacroAblationReadout = Object.freeze({
    ablatedLayerIndex: resolvedAblateLayer,
    isLosslessLayerNL,
    maxOutputDelta,
    maxKvDelta,
    deadDenseFraction: deadDense.fraction,
    operatorRows: SIGMA_LAYER_NL_OPERATORS,
    statusLabel,
  });

  return {
    layer0,
    refBackbone,
    ablatedBackbone,
    focusHiddenNoisy,
    penultHiddenNoisy,
    uLaneHidden,
    noisyDeltaGrid,
    eFbScaled,
    gamma,
    guidanceScaleEff,
    kClean,
    blockSize: lPrime,
    ablation,
  };
}

function buildAuxStripMetrics(
  scale: SigmaModelScale,
  prodMetrics: SigmaProdSpecMetrics,
): SigmaMacroAuxStripMetrics {
  const wholeRow = SIGMA_DUAL_SCALE_RATIOS.find((r) => r.id === 'aux_share_whole_model');
  const vocabRow = SIGMA_DUAL_SCALE_RATIOS.find((r) => r.id === 'aux_share_vocab_aux');
  const miniAuxWholePct =
    (scale === '3b' ? (wholeRow?.miniC1Numeric ?? 0.03052) : (wholeRow?.miniC2Numeric ?? 0.0148)) *
    100.0;
  const miniAuxVocabPlusAuxPct =
    (scale === '3b' ? (vocabRow?.miniC1Numeric ?? 0.2587) : (vocabRow?.miniC2Numeric ?? 0.2266)) *
    100.0;

  return Object.freeze({
    prodAuxWholePct: prodMetrics.auxShareWholeDualHeadPct,
    prodAuxVocabPlusAuxPct: prodMetrics.auxShareVocabPlusAuxPct,
    miniAuxWholePct,
    miniAuxVocabPlusAuxPct,
    prodDiffusionHeadWholePct: prodMetrics.diffusionHeadShareWholePct,
    dualScaleDisclosure: SIGMA_DUAL_SCALE_DISCLOSURE,
  });
}

/** Smooth 3D cubic-like piecewise polyline waypoints (strictly piecewise-linear segments). */
function samplePolylineArc(
  points: readonly Vec3[],
  subdivsPerSpan = 6,
): Vec3[] {
  if (points.length <= 2) return [...points];
  const out: Vec3[] = [];
  // Corner-chamfered piecewise-linear editorial drafting arc (zero cubic overshoot).
  for (let i = 0; i < points.length - 1; i += 1) {
    const a = points[i]!;
    const b = points[i + 1]!;
    const n = Math.max(1, subdivsPerSpan);
    for (let k = 0; k < n; k += 1) {
      const t = k / n;
      out.push([
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
      ]);
    }
  }
  out.push(points[points.length - 1]!);
  return out;
}

// ============================================================================
// MAIN VIEW 1 (`MACRO`) 3D SCENE BUILDER
// ============================================================================

/**
 * Builds the headless 5-pass WebGL2 spatial scene for **View 1 `Macro`**
 * (Landing View, `128x128` `RG32F` atlas, `#F7F8FA` light editorial drafting table).
 */
export function buildSigmaMacroScene(
  session: SigmaSession,
  options?: Partial<SigmaMacroSceneOptions>,
): SigmaSpatialScene {
  const branch = resolveBranchForMacro(session, options?.branchId);
  const scale: SigmaModelScale = branch.modelScale;
  const weights = session.getWeightsForScale(scale);
  const cfg = weights.config;
  const prodMetrics = computeProdSpecMetrics(scale);
  const numLayers = cfg.numHiddenLayers; // 26 | 34
  const dMini = cfg.hiddenSize; // 24 | 32
  const lPrime = cfg.blockSize; // 8

  // 1. Resolve options cleanly with strict bounds clamping.
  const defaultFocusLayer = numLayers === 34 ? 17 : 13;
  const focusLayerIndex = Math.trunc(
    clamp(options?.focusLayerIndex ?? defaultFocusLayer, 1, numLayers - 2),
  );

  const resolvedAblateLayer: number | null =
    options?.ablateLayerIndex === undefined
      ? branch.policy.pruneLayerNL
        ? numLayers
        : null
      : options.ablateLayerIndex === null
        ? null
        : Math.trunc(clamp(options.ablateLayerIndex, 1, numLayers));

  const openingBeatMorph = clamp01(options?.openingBeatMorph ?? 1.0);
  const contAlpha = smoothstep01(openingBeatMorph);
  const showXRayPrecisionTint = options?.showXRayPrecisionTint === true;
  const hoveredPartId = options?.hoveredPartId ?? null;

  // Determine CFG violet U quarantine lane & continuous feedback visibility.
  const modeHasContinuous =
    branch.mode === 'A' || branch.mode === 'A_prime' || branch.mode === 'D';
  const traceCfgActive =
    branch.lastModeATrace !== undefined
      ? branch.lastModeATrace.guidanceScale > 1.0
      : branch.mode === 'A' && branch.policy.usePackedM3;
  const showUQuarantineLane =
    branch.mode === 'A' &&
    branch.policy.usePackedM3 &&
    traceCfgActive &&
    contAlpha > 0.08;
  const showFeedbackLoops = modeHasContinuous && contAlpha > 0.08;
  const activeMaskKind = resolveActiveMaskKind(branch, showUQuarantineLane);

  // 2. Run live forward + Layer-N_L zero-out ablation probe (read-only on session!).
  const probe = runMacroLiveProbe(
    branch,
    weights,
    focusLayerIndex,
    resolvedAblateLayer,
    showUQuarantineLane,
  );
  const auxStrip = buildAuxStripMetrics(scale, prodMetrics);

  // 3. Allocate 5 frozen pass builders + 128x128 RG32F atlas packer.
  const atlasPacker = SigmaAtlasPacker.forView('macro');
  const solids = new SigmaSolidBufferBuilder();
  const lines = new SigmaLineBufferBuilder();
  const ribbons = new SigmaRibbonBufferBuilder();
  const sheets = new SigmaSheetBufferBuilder(atlasPacker);
  const flow = new SigmaFlatFlowBufferBuilder();

  const pickBoxes: PickBox[] = [];
  const pickMetaByPartId: Record<string, SigmaPickBoxMeta> = {};
  const activeCellGrids: ActiveSheetCellGrid[] = [];
  const boundsPoints: Vec3[] = [];

  const registerBoundsBox = (cx: number, cy: number, cz: number, ex: number, ey: number, ez: number): void => {
    const hx = ex * 0.5;
    const hy = ey * 0.5;
    const hz = ez * 0.5;
    boundsPoints.push([cx - hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz + hz]);
  };

  const registerPickMeta = (meta: SigmaPickBoxMeta): void => {
    pickMetaByPartId[meta.partId] = Object.freeze(meta);
  };

  // 4. Pack live RG32F sheets into the single 128x128 atlas (`131,072 B`, 0 collisions).
  const sliceL0XIn = atlasPacker.packScalarGrid(
    'macro_l0_xin',
    cfg.latentDim,
    lPrime,
    probe.layer0.xIn,
    null,
    0,
    { layerIndex: 0 },
  );
  const sliceL0EFb = atlasPacker.packScalarGrid(
    'macro_l0_efb',
    cfg.latentDim,
    lPrime,
    probe.eFbScaled,
    null,
    0,
    { layerIndex: 0 },
  );
  const sliceL0Phi = atlasPacker.packScalarGrid(
    'macro_l0_phi',
    16,
    4,
    probe.layer0.phiGamma,
    null,
    0,
    { layerIndex: 0 },
  );
  const sliceL0Weir = atlasPacker.packScalarGrid(
    'macro_l0_weir',
    dMini,
    lPrime,
    probe.layer0.hCond,
    null,
    0,
    { layerIndex: 0 },
  );
  const sliceFocusAct = atlasPacker.packScalarGrid(
    'macro_focus_act',
    dMini,
    lPrime,
    probe.focusHiddenNoisy,
    null,
    0,
    { layerIndex: focusLayerIndex },
  );
  const penultValues =
    resolvedAblateLayer === numLayers - 1 ? probe.noisyDeltaGrid : probe.penultHiddenNoisy;
  const slicePenultAct = atlasPacker.packScalarGrid(
    'macro_penult_act',
    dMini,
    lPrime,
    penultValues,
    null,
    resolvedAblateLayer === numLayers - 1 ? 1 : 0,
    { layerIndex: numLayers - 1 },
  );

  // Per-layer spine profile (4 x numLayers): ref norms, ablated norms, norm deltas, liveness.
  const spineProfileVals = new Float32Array(4 * numLayers);
  let maxLayerNorm = 1e-4;
  for (let l = 1; l <= numLayers; l += 1) {
    const n = probe.refBackbone.layerNorms[l]!;
    if (n > maxLayerNorm) maxLayerNorm = n;
  }
  for (let l = 0; l < numLayers; l += 1) {
    const refN = probe.refBackbone.layerNorms[l + 1]!;
    const ablN = probe.ablatedBackbone ? probe.ablatedBackbone.layerNorms[l + 1]! : refN;
    spineProfileVals[l] = refN / maxLayerNorm;
    spineProfileVals[numLayers + l] = ablN / maxLayerNorm;
    spineProfileVals[2 * numLayers + l] = Math.min(1.0, Math.abs(ablN - refN) / maxLayerNorm);
    const isPrunedTop = l === numLayers - 1 && (branch.policy.pruneLayerNL || resolvedAblateLayer === numLayers);
    spineProfileVals[3 * numLayers + l] = isPrunedTop ? 0.3 : 1.0;
  }
  const sliceSpineNorms = atlasPacker.packScalarGrid(
    'macro_spine_norms',
    numLayers,
    4,
    spineProfileVals,
    null,
    1,
  );

  // Layer-N_L 10-operator liveness & live ablation heatmap (`10 cols x 4 rows`, binary G mask!).
  const layerNlOpVals = new Float32Array(10 * 4);
  const layerNlOpMask = new Uint8Array(10 * 4);
  const capPrunedVisual = branch.policy.pruneLayerNL || resolvedAblateLayer === numLayers;
  const opDenseWeights = [0.05, 0.24, 0.24, 0.82, 0.65, 0.82, 0.05, 1.0, 0.05, 0.92];
  for (let op = 0; op < 10; op += 1) {
    const isLive = op < 3;
    const isVisible = isLive || !capPrunedVisual;
    const wWeight = opDenseWeights[op]!;
    const deltaHeat =
      resolvedAblateLayer !== null && !probe.ablation.isLosslessLayerNL
        ? Math.min(1.0, Math.max(0.25, probe.ablation.maxOutputDelta + probe.ablation.maxKvDelta))
        : 0.0;
    // Row 0: liveness status; Row 1: dense FLOP intensity; Row 2: Mode C Row-0 liveness; Row 3: live zero-out delta
    layerNlOpVals[0 * 10 + op] = isLive ? 0.92 : capPrunedVisual ? 0.0 : 0.68;
    layerNlOpVals[1 * 10 + op] = wWeight;
    layerNlOpVals[2 * 10 + op] = 0.88; // All 10 ops live on Mode C III-A Row 0!
    layerNlOpVals[3 * 10 + op] = deltaHeat;

    layerNlOpMask[0 * 10 + op] = isVisible ? 1 : 0;
    layerNlOpMask[1 * 10 + op] = isVisible ? 1 : 0;
    layerNlOpMask[2 * 10 + op] = 1;
    layerNlOpMask[3 * 10 + op] = 1;
  }
  const sliceLayerNlOps = atlasPacker.packScalarGrid(
    'macro_layer_nl_ops',
    10,
    4,
    layerNlOpVals,
    layerNlOpMask,
    1,
    { layerIndex: numLayers, isMaskedSheet: true },
  );

  // Live ablation delta sheet (`dMini x lPrime`): strictly 0.000000 at N_L vs non-zero at N_L - 1!
  const sliceAblationDelta = atlasPacker.packScalarGrid(
    'macro_ablation_delta',
    dMini,
    lPrime,
    probe.noisyDeltaGrid,
    null,
    1,
    { fixedScale: probe.ablation.maxOutputDelta > 1e-6 ? 1.0 / probe.ablation.maxOutputDelta : 1.0 },
  );

  // Persistent O(T) KV cache slab (`16 cols x numLayers rows`, binary G mask for unmaterialized slots).
  const kvGridCols = 16;
  const kvVals = new Float32Array(numLayers * kvGridCols);
  const kvMask = new Uint8Array(numLayers * kvGridCols);
  const kvMatLen = branch.kvCache.materializedLen;
  const kvStartSlot = Math.max(0, kvMatLen - kvGridCols);
  let maxKvNorm = 0.25;
  for (let l = 0; l < numLayers; l += 1) {
    const kLayer = branch.kvCache.keys[l]!;
    const vLayer = branch.kvCache.values[l]!;
    for (let c = 0; c < kvGridCols; c += 1) {
      const slot = kvStartSlot + c;
      // The sheet's +V axis points down. L1 is at the foot of the tower.
      const idx = (numLayers - 1 - l) * kvGridCols + c;
      if (slot < kvMatLen) {
        const off = slot * cfg.kvProjOutDim;
        const kn = l2NormSlice(kLayer, off, cfg.kvProjOutDim);
        const vn = l2NormSlice(vLayer, off, cfg.kvProjOutDim);
        const norm = 0.5 * (kn + vn);
        kvVals[idx] = norm;
        kvMask[idx] = 1;
        if (norm > maxKvNorm) maxKvNorm = norm;
      } else if (kvMatLen === 0 && c < 2) {
        // Fresh session preview: show the 2 live clean probe rows so the KV sheet is immediately informative.
        const off = c * cfg.kvProjOutDim;
        const kn = l2NormSlice(probe.refBackbone.keys[l]!, off, cfg.kvProjOutDim);
        const vn = l2NormSlice(probe.refBackbone.values[l]!, off, cfg.kvProjOutDim);
        const norm = 0.5 * (kn + vn);
        kvVals[idx] = norm;
        kvMask[idx] = 1;
        if (norm > maxKvNorm) maxKvNorm = norm;
      } else {
        kvVals[idx] = 0.0;
        kvMask[idx] = 0;
      }
    }
  }
  for (let i = 0; i < kvVals.length; i += 1) {
    if (kvMask[i] === 1) {
      kvVals[i] = kvVals[i]! / maxKvNorm;
    }
  }
  const sliceKvSlab = atlasPacker.packScalarGrid(
    'macro_kv_slab',
    kvGridCols,
    numLayers,
    kvVals,
    kvMask,
    1,
    { isMaskedSheet: true },
  );

  // `< 1%` Aux strip sheet (`12 x 4`): compares Aux whole, Aux vocab+aux, and diffusion_head shares.
  const auxVals = new Float32Array(12 * 4);
  const headNormDenom = Math.max(10.0, auxStrip.prodDiffusionHeadWholePct);
  for (let c = 0; c < 12; c += 1) {
    // Columns 0..3: Aux whole; 4..7: Aux vocab+aux; 8..11: diffusion_head
    const colFrac = c < 4
      ? auxStrip.prodAuxWholePct / headNormDenom
      : c < 8
        ? auxStrip.prodAuxVocabPlusAuxPct / headNormDenom
        : auxStrip.prodDiffusionHeadWholePct / headNormDenom;
    for (let r = 0; r < 4; r += 1) {
      auxVals[r * 12 + c] = clamp01(colFrac * (r === 0 ? 1.0 : 0.88));
    }
  }
  const sliceAuxStrip = atlasPacker.packScalarGrid('macro_aux_strip', 12, 4, auxVals, null, 1);

  // Detachable Violet U lane live activation sheet (`dMini x lPrime`).
  const sliceULane = atlasPacker.packScalarGrid(
    'macro_u_lane',
    dMini,
    lPrime,
    probe.uLaneHidden,
    null,
    0,
  );

  // 5. Physical dimensions for `3B <-> 8B` fixed-`d_q/d_kv` morph (`A-19`).
  //    3B: d=3072 -> spineW = 3.15 (narrower than fixed d_q=4096 -> 4.20!)
  //    8B: d=4096 -> spineW = 4.20 (flush with fixed d_q=4096 -> 4.20!)
  const spineW = scale === '3b' ? 3.15 : 4.2;
  const ffnW = scale === '3b' ? 3.6 : 5.6; // Exact 14/9 = 1.556x SwiGLU morph!
  const spineDepth = 1.85;

  // 6. Drafting table floor grid (`y = -0.35`) with clean zone frames.
  const floorY = -0.35;
  lines.pushBoxFrameXZ(-8.2, -3.6, 8.2, 5.1, floorY, 1.0, LINE_STYLE_GUIDE, 0.34);
  lines.pushDashedFrameXZ(-7.4, -2.5, -4.4, 1.4, floorY + 0.01, LINE_STYLE_GUIDE, 0.36, 0.28, 0.16, 0.85);
  lines.pushDashedFrameXZ(-3.1, -1.6, 3.1, 1.6, floorY + 0.01, LINE_STYLE_NEUTRAL, 0.32, 0.24, 0.14, 0.85);
  if (contAlpha > 0.08) {
    lines.pushDashedFrameXZ(-3.2, 2.3, 3.2, 4.9, floorY + 0.01, LINE_STYLE_BF16_GOLD, 0.42 * contAlpha, 0.22, 0.14, 0.9);
  }
  registerBoundsBox(0, floorY, 0.75, 16.4, 0.1, 8.7);

  // 7. Determine expanded layers & vertical elevation map for all `1..N_L` layers.
  const expandedSet = new Set<number>([focusLayerIndex, numLayers - 1, numLayers]);
  if (resolvedAblateLayer !== null) {
    expandedSet.add(resolvedAblateLayer);
  }
  const expandedLayerIndices = Array.from(expandedSet).sort((a, b) => a - b);
  const pleatedLayerCount = numLayers - expandedLayerIndices.length;

  // Compute exact vertical Y center of every physical layer `1..N_L`.
  const layerCenterY = new Float64Array(numLayers + 1);
  const layerHeightY = new Float64Array(numLayers + 1);
  let yCursor = 1.45;
  for (let l = 1; l <= numLayers; l += 1) {
    const isExpanded = expandedSet.has(l);
    if (l === numLayers) {
      yCursor += 0.28;
      layerHeightY[l] = 1.75;
      layerCenterY[l] = yCursor + layerHeightY[l]! * 0.5;
      yCursor += layerHeightY[l]! + 0.24;
    } else if (l === focusLayerIndex) {
      yCursor += 0.26;
      layerHeightY[l] = 1.62;
      layerCenterY[l] = yCursor + layerHeightY[l]! * 0.5;
      yCursor += layerHeightY[l]! + 0.26;
    } else if (l === numLayers - 1 || isExpanded) {
      yCursor += 0.22;
      layerHeightY[l] = 1.05;
      layerCenterY[l] = yCursor + layerHeightY[l]! * 0.5;
      yCursor += layerHeightY[l]! + 0.22;
    } else {
      layerHeightY[l] = 0.13;
      layerCenterY[l] = yCursor + layerHeightY[l]! * 0.5;
      yCursor += 0.23;
    }
  }
  const topSpineY = yCursor;
  const focusY = layerCenterY[focusLayerIndex]!;
  const penultY = layerCenterY[numLayers - 1]!;
  const layerNLY = layerCenterY[numLayers]!;

  // 8. Layer-0 Continuous Front-End & Golden-Amber `FP32 -> BF16` Cast Weir (`y = 0.85`).
  const weirY = 0.85;
  const weirW = spineW + 0.55;
  const weirH = 0.26;
  const weirD = 2.25;

  if (contAlpha > 0.02) {
    const weirHovered = hoveredPartId === SIGMA_MACRO_PART_IDS.layer0Weir;
    solids.push({
      cx: 0,
      cy: weirY,
      cz: 0,
      ex: weirW,
      ey: weirH,
      ez: weirD,
      cellFamily: CELL_MOE_AMBER,
      fp8: 0,
      phase: 0.2,
      bayId: 0,
      cellScale: 0.24,
      highlight: weirHovered ? 1 : 2,
    });
    lines.pushBoxFrame(
      [0, weirY, 0],
      [weirW + 0.04, weirH + 0.04, weirD + 0.04],
      weirHovered ? 1.8 : 1.35,
      LINE_STYLE_BF16_GOLD,
      0.88 * contAlpha,
    );
    flow.pushBoxSurface3D(
      [0, weirY + weirH * 0.5 + 0.03, 0],
      [weirW + 0.14, 0.05, weirD + 0.14],
      withSigmaAlpha(SIGMA_COLORS.ochreWeir, 0.34 * contAlpha),
      2,
    );

    const weirSheetFrame = makeSheetFrame3D(
      [0, weirY + weirH * 0.5 + 0.09, 0],
      [weirW - 0.18, 0.06, weirD - 0.24],
      FRAME_XZ_AXES.axisU,
      FRAME_XZ_AXES.axisN,
    );
    sheets.push({
      frame: weirSheetFrame,
      gridCols: dMini,
      gridRows: lPrime,
      sheetKind: SHEET_KIND_STANDARD,
      role: SHEET_ROLE_NORM,
      highlight: weirHovered ? SHEET_HL_ACTIVE : SHEET_HL_BF16_GOLD,
      slice: sliceL0Weir,
    });

    const weirGrid: ActiveSheetCellGrid = {
      originWorld: weirSheetFrame.center,
      extent: weirSheetFrame.extent,
      axisU: weirSheetFrame.axisU,
      axisN: weirSheetFrame.axisN,
      cols: dMini,
      rows: lPrime,
      values: probe.layer0.hCond,
      format: 'signed',
      colDimLabel: `d=${dMini}`,
      rowDimLabel: `L'=${lPrime}`,
    };
    activeCellGrids.push(weirGrid);

    const weirPickFields = encodeSigmaPickMetadata({
      viewId: 'macro',
      role: 'layer0_weir',
      partId: SIGMA_MACRO_PART_IDS.layer0Weir,
      bayId: 0,
      layerIndex: 0,
      streamBranch: 'C',
      gridCols: dMini,
      gridRows: lPrime,
      tensorKey: 'layer0.h_cond_weir',
      weightHash: weights.weightHash,
      trajectorySource: branch.trajectorySource,
      extraTags: { adaln: 0, weir: 'fp32_to_bf16' },
    });
    pickBoxes.push(packSigmaPickBoxFromFrame(weirSheetFrame, weirPickFields));
    registerPickMeta({
      partId: SIGMA_MACRO_PART_IDS.layer0Weir,
      viewId: 'macro',
      role: 'layer0_weir',
      layerIndex: 0,
      slotIndex: null,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: branch.stepIndex,
      semanticTag: weirPickFields.semanticTag ?? 'view=macro;role=layer0_weir',
      title: 'Layer-0 Continuous Front-End & FP32 -> BF16 Cast Weir',
      summary:
        'All three continuous conditioning projections (A_z, A_c, A_t) execute in FP32 at Layer 0 and cross a single FP32 -> BF16 cast weir before Layer 1. Layers 1..N_L have strictly 0 AdaLN modulators.',
      badge: SIGMA_NO_ADALN_PLAQUE,
      metrics: Object.freeze([
        { label: 'gamma(t)', value: formatSigmaFixed(probe.gamma, 4) },
        { label: 'z_var = a^2/16 + s^2', value: formatSigmaFixed(probe.layer0.zVar, 4) },
        { label: 'max |FP32 - BF16| weir', value: formatSigmaFixed(probe.layer0.maxAbsWeirDelta, 5) },
        { label: 'AdaLN layers (L1..L_N)', value: '0 (Layer-0-only conditioning)' },
        { label: 'HF Safetensors split', value: '3 F32 (E, sched, bounds) + 3 BF16 (A_z, A_c, A_t)' },
      ]),
      cellGrid: weirGrid,
    });
    registerBoundsBox(0, weirY, 0, weirW + 0.2, weirH + 0.3, weirD + 0.2);

    // Three converging continuous tributaries in front of Layer 0 (`z = +3.85..+4.10`):
    const tributaries: readonly {
      readonly partId: string;
      readonly x: number;
      readonly z: number;
      readonly w: number;
      readonly dExt: number;
      readonly color: typeof SIGMA_COLORS.stream2Oxide;
      readonly slice: typeof sliceL0XIn;
      readonly cols: number;
      readonly rows: number;
      readonly values: Float32Array;
      readonly roleSheet: number;
      readonly hl: number;
      readonly title: string;
      readonly summary: string;
      readonly eqLabel: string;
    }[] = [
      {
        partId: SIGMA_MACRO_PART_IDS.tributaryZ,
        x: -2.05,
        z: 3.85,
        w: 1.75,
        dExt: 1.05,
        color: SIGMA_COLORS.stream2Oxide,
        slice: sliceL0XIn,
        cols: cfg.latentDim,
        rows: lPrime,
        values: probe.layer0.xIn,
        roleSheet: SHEET_ROLE_ACTIVATION,
        hl: SHEET_HL_ACTIVE,
        title: 'Noisy Latent Tributary: (z_t / sqrt(v_z)) @ A_z^T',
        summary:
          'Variance-rescaled FP32 noisy latent x_in = z_t / sqrt(alpha^2/16 + sigma^2) projected by A_z into Layer 0.',
        eqLabel: 'z_t / sqrt(v_z) * A_z',
      },
      {
        partId: SIGMA_MACRO_PART_IDS.tributaryEFb,
        x: 0.0,
        z: 4.15,
        w: 1.75,
        dExt: 1.05,
        color: SIGMA_COLORS.emeraldSelfCond,
        slice: sliceL0EFb,
        cols: cfg.latentDim,
        rows: lPrime,
        values: probe.eFbScaled,
        roleSheet: SHEET_ROLE_RESIDUAL,
        hl: SHEET_HL_OPERAND_B,
        title: 'Self-Conditioning Tributary: (sqrt(16) * e_fb) @ A_c^T',
        summary:
          'Unsteered posterior expectation e_fb <- e_c (siphoned BEFORE CFG and Score Temperature) scaled by sqrt(16) = 4.0 and projected by A_c.',
        eqLabel: 'sqrt(16) * e_fb * A_c',
      },
      {
        partId: SIGMA_MACRO_PART_IDS.tributaryTime,
        x: 2.05,
        z: 3.85,
        w: 1.75,
        dExt: 1.05,
        color: SIGMA_COLORS.ochreWeir,
        slice: sliceL0Phi,
        cols: 16,
        rows: 4,
        values: probe.layer0.phiGamma,
        roleSheet: SHEET_ROLE_NORM,
        hl: SHEET_HL_BF16_GOLD,
        title: 'Log-NSR Sinusoidal Tributary: phi(gamma) @ A_t^T (64D)',
        summary:
          'Exact 64D (32 log-spaced frequencies) FP32 sinusoidal encoding of gamma(t) injected strictly at Layer 0 — zero per-layer AdaLN.',
        eqLabel: 'phi(gamma) [64D] * A_t',
      },
    ];

    for (let i = 0; i < tributaries.length; i += 1) {
      const trib = tributaries[i]!;
      const hovered = hoveredPartId === trib.partId;
      const frame = makeSheetFrame3D(
        [trib.x, 0.24, trib.z],
        [trib.w, 0.07, trib.dExt],
        FRAME_XZ_AXES.axisU,
        FRAME_XZ_AXES.axisN,
      );
      sheets.push({
        frame,
        gridCols: trib.cols,
        gridRows: trib.rows,
        sheetKind: SHEET_KIND_STANDARD,
        role: trib.roleSheet,
        highlight: hovered ? SHEET_HL_ACTIVE : contAlpha < 0.45 ? SHEET_HL_DIMMED : trib.hl,
        slice: trib.slice,
      });
      flow.pushBoxSurface3D(
        [trib.x, 0.14, trib.z],
        [trib.w + 0.08, 0.09, trib.dExt + 0.08],
        withSigmaAlpha(trib.color, 0.36 * contAlpha),
        1,
      );
      lines.pushBoxFrame(
        [trib.x, 0.2, trib.z],
        [trib.w + 0.08, 0.18, trib.dExt + 0.08],
        hovered ? 1.5 : 0.95,
        LINE_STYLE_NEUTRAL,
        0.52 * contAlpha,
      );

      // Converging flat flow ribbon from each tributary plate up into the Layer-0 Cast Weir!
      const feedWaypoints = samplePolylineArc(
        [
          [trib.x, 0.24, trib.z - trib.dExt * 0.5 - 0.04],
          [trib.x * 0.52, 0.46, 2.35],
          [trib.x * 0.28, weirY - 0.04, weirD * 0.5 + 0.04],
        ],
        4,
      );
      flow.pushRibbonStrip3D(
        feedWaypoints,
        0.16,
        [0, 1, 0],
        withSigmaAlpha(trib.color, 0.78 * contAlpha),
        true,
        3,
      );

      const tribPick = encodeSigmaPickMetadata({
        viewId: 'macro',
        role: 'layer0_weir',
        partId: trib.partId,
        bayId: 0,
        layerIndex: 0,
        streamBranch: 'C',
        gridCols: trib.cols,
        gridRows: trib.rows,
        tensorKey: trib.partId,
        weightHash: weights.weightHash,
        trajectorySource: branch.trajectorySource,
      });
      pickBoxes.push(packSigmaPickBoxFromFrame(frame, tribPick));
      registerPickMeta({
        partId: trib.partId,
        viewId: 'macro',
        role: 'layer0_weir',
        layerIndex: 0,
        slotIndex: null,
        streamBranch: 'C',
        tokenIndex: null,
        stepIndex: branch.stepIndex,
        semanticTag: tribPick.semanticTag ?? `view=macro;role=layer0_weir`,
        title: trib.title,
        summary: trib.summary,
        badge: 'FP32 Layer-0 Front-End',
        metrics: Object.freeze([
          { label: 'Formula', value: trib.eqLabel },
          { label: 'Grid', value: `${trib.rows} x ${trib.cols}` },
          { label: 'z_var', value: formatSigmaFixed(probe.layer0.zVar, 4) },
        ]),
        cellGrid: {
          originWorld: frame.center,
          extent: frame.extent,
          axisU: frame.axisU,
          axisN: frame.axisN,
          cols: trib.cols,
          rows: trib.rows,
          values: trib.values,
          format: 'signed',
          colDimLabel: `dim=${trib.cols}`,
          rowDimLabel: `rows=${trib.rows}`,
        },
      });
      registerBoundsBox(trib.x, 0.24, trib.z, trib.w + 0.2, 0.4, trib.dExt + 0.2);
    }
  } else {
    // At openingBeatMorph === 0.0 (Beat 1 pure AR): subtle ghost base pad for the spine.
    solids.push({
      cx: 0,
      cy: weirY,
      cz: 0,
      ex: spineW,
      ey: 0.16,
      ez: spineDepth,
      cellFamily: CELL_EMBED_SLATE,
      fp8: 1,
      bayId: 0,
      cellScale: 0.26,
      highlight: 0,
    });
  }

  // 9. Single Weight-Tied `26L` / `34L` Focus-Stack Spine (`L1..L_N`, NEVER two parallel towers!).
  const spineFp8Flag = showXRayPrecisionTint ? 1 : 0;

  let lowerPleatMinY = 1e9;
  let lowerPleatMaxY = -1e9;
  let upperPleatMinY = 1e9;
  let upperPleatMaxY = -1e9;

  for (let l = 1; l <= numLayers; l += 1) {
    const cy = layerCenterY[l]!;
    const hy = layerHeightY[l]!;
    const normRatio = clamp(probe.refBackbone.layerNorms[l]! / maxLayerNorm, 0.25, 1.0);

    if (l === focusLayerIndex && l !== numLayers && l !== numLayers - 1) {
      // === EXPANDED FOCUS LAYER `L*` (Fixed-`d_q/d_kv` GQA + Morphing `d`/`d_ff` + Live RG32F Sheet) ===
      const hovered = hoveredPartId === SIGMA_MACRO_PART_IDS.focusLayer;
      const isAblatedHere = resolvedAblateLayer === l;

      // (a) Residual Spine Frame & Base Slab (`spineW` = 3.15 in 3B, 4.20 in 8B)
      solids.push({
        cx: 0,
        cy: cy - hy * 0.38,
        cz: 0,
        ex: spineW,
        ey: 0.14,
        ez: spineDepth + 0.25,
        cellFamily: CELL_EMBED_SLATE,
        fp8: spineFp8Flag,
        phase: l * 0.17,
        bayId: l,
        cellScale: 0.22,
        highlight: hovered ? 1 : 0,
      });

      // (b) FIXED-WIDTH GQA Attention Sub-block (`d_q = 4096` locked `4.20` + `d_kv = 1024` locked `1.05`!)
      const gqaY = cy - hy * 0.08;
      solids.push({
        cx: 0,
        cy: gqaY,
        cz: -0.18,
        ex: FIXED_Q_BLOCK_WIDTH,
        ey: 0.28,
        ez: 0.92,
        cellFamily: CELL_WEIGHT_BLUE,
        fp8: spineFp8Flag,
        phase: l * 0.23,
        bayId: l,
        cellScale: 0.22,
        highlight: hovered ? 1 : 0,
      });
      // Locked KV 4:1 GQA strip (`1.05` width) seated crisply on the -X side facing the KV Cache Slab!
      solids.push({
        cx: -FIXED_Q_BLOCK_WIDTH * 0.5 + FIXED_KV_BLOCK_WIDTH * 0.5,
        cy: gqaY,
        cz: -0.82,
        ex: FIXED_KV_BLOCK_WIDTH,
        ey: 0.26,
        ez: 0.34,
        cellFamily: CELL_SSM_CYAN,
        fp8: 0,
        phase: l * 0.31,
        bayId: l,
        cellScale: 0.18,
        highlight: hovered ? 1 : 0,
      });
      lines.pushBoxFrame(
        [0, gqaY, -0.18],
        [FIXED_Q_BLOCK_WIDTH + 0.04, 0.31, 0.96],
        1.15,
        LINE_STYLE_ACTIVE,
        0.55,
      );

      // (c) Morphing SwiGLU FFN Sub-block (`ffnW` = 3.60 in 3B -> 5.60 in 8B!)
      const ffnY = cy + hy * 0.30;
      solids.push({
        cx: 0,
        cy: ffnY,
        cz: -0.12,
        ex: ffnW,
        ey: 0.28,
        ez: 1.05,
        cellFamily: CELL_ACTIVATION_GREEN,
        fp8: spineFp8Flag,
        phase: l * 0.41,
        bayId: l,
        cellScale: 0.24,
        highlight: hovered ? 1 : 0,
      });
      lines.pushBoxFrame(
        [0, ffnY, -0.12],
        [ffnW + 0.04, 0.31, 1.09],
        1.05,
        LINE_STYLE_NEUTRAL,
        0.58,
      );

      // (d) Live RG32F Activation Sheet hovering on the front `+Z` face of Focus Layer `L*`!
      const focusSheetFrame = makeSheetFrame3D(
        [0, cy, spineDepth * 0.5 + 0.42],
        [spineW + 0.25, 0.06, 1.24],
        FRAME_XY_AXES.axisU,
        FRAME_XY_AXES.axisN,
      );
      sheets.push({
        frame: focusSheetFrame,
        gridCols: dMini,
        gridRows: lPrime,
        sheetKind: SHEET_KIND_STANDARD,
        role: SHEET_ROLE_ACTIVATION,
        highlight: hovered ? SHEET_HL_ACTIVE : SHEET_HL_PATHWAY,
        slice: sliceFocusAct,
      });

      // Architectural outer bay bracket framing Focus Layer `L*`
      const focusBayW = Math.max(spineW, FIXED_Q_BLOCK_WIDTH, ffnW) + 0.32;
      if (isAblatedHere) {
        flow.pushBoxSurface3D(
          [0, cy, 0],
          [focusBayW, hy + 0.04, spineDepth + 0.6],
          withSigmaAlpha(SIGMA_COLORS.crimsonFault, 0.24),
          4,
        );
      }
      lines.pushBoxFrame(
        [0, cy, 0],
        [focusBayW, hy + 0.08, spineDepth + 0.96],
        hovered || isAblatedHere ? 1.65 : 1.1,
        hovered || isAblatedHere ? LINE_STYLE_ACTIVE : LINE_STYLE_GUIDE,
        hovered || isAblatedHere ? 0.85 : 0.48,
      );

      const focusGrid: ActiveSheetCellGrid = {
        originWorld: focusSheetFrame.center,
        extent: focusSheetFrame.extent,
        axisU: focusSheetFrame.axisU,
        axisN: focusSheetFrame.axisN,
        cols: dMini,
        rows: lPrime,
        values: probe.focusHiddenNoisy,
        format: 'signed',
        colDimLabel: `d=${dMini}`,
        rowDimLabel: `L'=${lPrime}`,
      };
      activeCellGrids.push(focusGrid);

      const focusPick = encodeSigmaPickMetadata({
        viewId: 'macro',
        role: 'spine_layer',
        partId: SIGMA_MACRO_PART_IDS.focusLayer,
        bayId: l,
        layerIndex: l,
        streamBranch: branch.mode === 'B' ? 'R' : 'C',
        gridCols: dMini,
        gridRows: lPrime,
        tensorKey: `backbone.layer_${l}.hidden`,
        weightHash: weights.weightHash,
        trajectorySource: branch.trajectorySource,
        extraTags: { adaln: 0, fixed_dq: 4096, fixed_dkv: 1024 },
      });
      pickBoxes.push(packSigmaPickBoxFromFrame(focusSheetFrame, focusPick));
      const { gridCols: _fc, gridRows: _fr, ...focusBodyPick } = focusPick;
      const focusBodyMinZ = -(spineDepth * 0.5 + 0.36);
      const focusBodyMaxZ = focusSheetFrame.center[2] - 0.12;
      pickBoxes.push(
        packSigmaPickBoxFromAabb(
          0,
          cy,
          0.5 * (focusBodyMinZ + focusBodyMaxZ),
          focusBayW,
          hy * 0.86,
          Math.max(0.2, focusBodyMaxZ - focusBodyMinZ),
          focusBodyPick,
        ),
      );
      registerPickMeta({
        partId: SIGMA_MACRO_PART_IDS.focusLayer,
        viewId: 'macro',
        role: 'spine_layer',
        layerIndex: l,
        slotIndex: null,
        streamBranch: branch.mode === 'B' ? 'R' : 'C',
        tokenIndex: null,
        stepIndex: branch.stepIndex,
        semanticTag: focusPick.semanticTag ?? `view=macro;role=spine_layer;layer=${l}`,
        title: `Focus Layer L${l} / ${numLayers} (Weight-Tied Dual-Stream Block)`,
        summary:
          'Single shared Ministral-3 transformer layer serving Stream-1 causal AR and Stream-2 continuous diffusion with zero per-layer AdaLN. GQA Q/KV widths stay fixed at d_q=4096 / d_kv=1024 while d and d_ff morph across 3B <-> 8B.',
        badge: `${scale.toUpperCase()} · L${l}/${numLayers} · 0 AdaLN`,
        metrics: Object.freeze([
          { label: 'Hidden d (Prod / Mini)', value: `${prodMetrics.hiddenSize} / ${dMini}` },
          { label: 'SwiGLU d_ff (Prod / Mini)', value: `${prodMetrics.intermediateSize} / ${cfg.intermediateSize}` },
          { label: 'Fixed GQA d_q / d_kv', value: '4,096 / 1,024 (4:1, locked 3B=8B)' },
          { label: 'Live mean ||h^(L*)||_2', value: formatSigmaFixed(probe.refBackbone.layerNorms[l]!, 4) },
        ]),
        cellGrid: focusGrid,
      });

      // Live KV pipe connecting Focus Layer `L*` to the Persistent KV Slab on `-X`!
      flow.pushRibbonStrip3D(
        [
          [-FIXED_Q_BLOCK_WIDTH * 0.5, gqaY, -0.82],
          [-5.12, gqaY, -1.25],
        ],
        0.09,
        [0, 1, 0],
        withSigmaAlpha(SIGMA_COLORS.tealPrunedLive, 0.65),
        true,
        2,
      );
      registerBoundsBox(0, cy, 0, focusBayW, hy + 0.1, spineDepth + 1.0);
    } else if (l === numLayers - 1) {
      // === EXPANDED PENULTIMATE LAYER `L_{N-1}` (ALL 10 OPS LIVE — CLICK TO TEST PREMATURE CORRUPTION!) ===
      const hovered = hoveredPartId === SIGMA_MACRO_PART_IDS.layerNMinus1;
      const isAblatedHere = resolvedAblateLayer === l;

      solids.push({
        cx: 0,
        cy,
        cz: 0,
        ex: spineW + 0.15,
        ey: 0.42,
        ez: spineDepth + 0.18,
        cellFamily: isAblatedHere ? CELL_MOE_AMBER : CELL_WEIGHT_BLUE,
        fp8: isAblatedHere ? 0 : spineFp8Flag,
        phase: l * 0.19,
        bayId: l,
        cellScale: 0.22,
        highlight: hovered || isAblatedHere ? 1 : 0,
      });
      lines.pushBoxFrame(
        [0, cy, 0],
        [spineW + 0.25, hy * 0.72, spineDepth + 0.3],
        isAblatedHere || hovered ? 1.7 : 1.05,
        isAblatedHere ? LINE_STYLE_ACTIVE : LINE_STYLE_NEUTRAL,
        isAblatedHere ? 0.92 : 0.62,
      );

      if (isAblatedHere) {
        flow.pushBoxSurface3D(
          [0, cy, 0],
          [spineW + 0.34, 0.54, spineDepth + 0.36],
          withSigmaAlpha(SIGMA_COLORS.crimsonFault, 0.34),
          4,
        );
        // Upward crimson corruption beam from L_{N-1} into Layer-N_L Ops 1-3 (W_K / W_V)
        flow.pushRibbonStrip3D(
          [
            [-spineW * 0.28, penultY + 0.26, 0.2],
            [-spineW * 0.28, layerNLY - 0.52, 0.2],
          ],
          0.16,
          [0, 0, 1],
          withSigmaAlpha(SIGMA_COLORS.crimsonFault, 0.88),
          true,
          5,
        );
      }

      const penultSheetFrame = makeSheetFrame3D(
        [0, cy, spineDepth * 0.5 + 0.22],
        [spineW + 0.1, 0.06, 0.68],
        FRAME_XY_AXES.axisU,
        FRAME_XY_AXES.axisN,
      );
      sheets.push({
        frame: penultSheetFrame,
        gridCols: dMini,
        gridRows: lPrime,
        sheetKind: SHEET_KIND_STANDARD,
        role: isAblatedHere ? SHEET_ROLE_NORM : SHEET_ROLE_WEIGHT,
        highlight: isAblatedHere ? SHEET_HL_ACTIVE : hovered ? SHEET_HL_PATHWAY : SHEET_HL_NORMAL,
        slice: slicePenultAct,
      });

      // Live KV pipe from L_{N-1} to KV Slab
      flow.pushRibbonStrip3D(
        [
          [-spineW * 0.5 - 0.08, cy, -0.55],
          [-5.12, cy, -1.25],
        ],
        0.09,
        [0, 1, 0],
        withSigmaAlpha(isAblatedHere ? SIGMA_COLORS.crimsonFault : SIGMA_COLORS.tealPrunedLive, 0.72),
        true,
        2,
      );

      const penultPick = encodeSigmaPickMetadata({
        viewId: 'macro',
        role: 'spine_layer',
        partId: SIGMA_MACRO_PART_IDS.layerNMinus1,
        bayId: l,
        layerIndex: l,
        streamBranch: 'R',
        gridCols: dMini,
        gridRows: lPrime,
        tensorKey: `backbone.layer_${l}.penultimate`,
        weightHash: weights.weightHash,
        trajectorySource: branch.trajectorySource,
        extraTags: { clickable_ablation: true, is_penultimate: true },
      });
      pickBoxes.push(packSigmaPickBoxFromFrame(penultSheetFrame, penultPick));
      const { gridCols: _pc, gridRows: _pr, ...penultBodyPick } = penultPick;
      const penultBodyMinZ = -(spineDepth * 0.5 + 0.09);
      const penultBodyMaxZ = penultSheetFrame.center[2] - 0.08;
      pickBoxes.push(
        packSigmaPickBoxFromAabb(
          0,
          cy,
          0.5 * (penultBodyMinZ + penultBodyMaxZ),
          spineW + 0.15,
          0.44,
          Math.max(0.2, penultBodyMaxZ - penultBodyMinZ),
          penultBodyPick,
        ),
      );
      registerPickMeta({
        partId: SIGMA_MACRO_PART_IDS.layerNMinus1,
        viewId: 'macro',
        role: 'spine_layer',
        layerIndex: l,
        slotIndex: null,
        streamBranch: 'R',
        tokenIndex: null,
        stepIndex: branch.stepIndex,
        semanticTag: penultPick.semanticTag ?? `view=macro;role=spine_layer;layer=${l}`,
        title: `Penultimate Layer L${l} (ALL 10 Ops Required Live)`,
        cellGrid: {
          originWorld: penultSheetFrame.center,
          extent: penultSheetFrame.extent,
          axisU: penultSheetFrame.axisU,
          axisN: penultSheetFrame.axisN,
          cols: dMini,
          rows: lPrime,
          values: penultValues,
          format: isAblatedHere ? 'prob' : 'signed',
          colDimLabel: `d=${dMini}`,
          rowDimLabel: `L'=${lPrime}`,
        },
        summary: isAblatedHere
          ? `Premature zero-out at Layer L${l} corrupted Layer-L${numLayers} KV writes and noisy readout outputs because h_R^(L${l}) feeds K^(L${numLayers}) and V^(L${numLayers}).`
          : `Click to run live premature zero-out ablation at Layer L${l} and contrast non-zero corruption against lossless Layer-L${numLayers} pruning.`,
        badge: isAblatedHere ? 'PREMATURE PRUNE CORRUPTION' : `L${l} · ALL 10 OPS LIVE`,
        metrics: Object.freeze([
          { label: 'Live mean ||h^(L_{N-1})||_2', value: formatSigmaFixed(probe.refBackbone.layerNorms[l]!, 4) },
          {
            label: 'Ablation Output Delta',
            value: isAblatedHere ? formatSigmaFixed(probe.ablation.maxOutputDelta, 6) : 'Click to test',
          },
          {
            label: 'Ablation KV Delta',
            value: isAblatedHere ? formatSigmaFixed(probe.ablation.maxKvDelta, 6) : 'Click to test',
          },
        ]),
      });
      registerBoundsBox(0, cy, 0, spineW + 0.4, hy, spineDepth + 0.5);
    } else if (l === numLayers) {
      // === FINAL LAYER `L_N` PRUNED CAP + LIVE ZERO-OUT ABLATION (`A-25`) ===
      const hovered = hoveredPartId === SIGMA_MACRO_PART_IDS.layerNLCap;
      const capW = Math.max(spineW + 0.65, FIXED_Q_BLOCK_WIDTH + 0.2);
      const capD = spineDepth + 0.35;
      const opSpan = capW / 10;
      const opStartX = -capW * 0.5 + opSpan * 0.5;

      // Render all 10 Layer-N_L operators cleanly left-to-right across the cap!
      // Ops 1–3 (`Norm_1`, `W_K`, `W_V`): solid crisp teal LIVE!
      // Ops 4–10 (`W_Q`..`Head`): ghosted/pruned translucent slate when pruned, solid amber when HF Eager!
      for (let op = 0; op < 10; op += 1) {
        const ox = opStartX + op * opSpan;
        const isLiveOp = op < 3;
        const ribW = opSpan * 0.84;

        if (isLiveOp) {
          // Ops 1–3: Teal LIVE solid ribs + emerald-teal cap face
          solids.push({
            cx: ox,
            cy: cy - 0.14,
            cz: 0,
            ex: ribW,
            ey: 0.72,
            ez: capD * 0.86,
            cellFamily: CELL_SSM_CYAN,
            fp8: 0,
            phase: op * 0.33,
            bayId: numLayers,
            cellScale: 0.16,
            highlight: hovered ? 1 : 0,
          });
          flow.pushBoxSurface3D(
            [ox, cy - 0.14, 0],
            [ribW + 0.02, 0.74, capD * 0.88],
            withSigmaAlpha(SIGMA_COLORS.tealPrunedLive, 0.24),
            3,
          );
          lines.pushBoxFrame(
            [ox, cy - 0.14, 0],
            [ribW + 0.02, 0.74, capD * 0.88],
            1.15,
            LINE_STYLE_NEUTRAL,
            0.78,
          );
        } else if (capPrunedVisual) {
          // Ops 4–10 PRUNED (Paper-Optimal): crisp ghosted translucent slate ribs + hatched ghost sheet!
          flow.pushBoxSurface3D(
            [ox, cy - 0.14, 0],
            [ribW, 0.62, capD * 0.78],
            withSigmaAlpha(SIGMA_COLORS.prunedDeadSlate, 0.42),
            2,
          );
          // Dashed wireframe outline around pruned ops to show dead compute skipped cleanly
          lines.pushDashedSegment(
            [ox - ribW * 0.5, cy + 0.18, capD * 0.4],
            [ox + ribW * 0.5, cy - 0.44, capD * 0.4],
            0.14,
            0.1,
            0.9,
            LINE_STYLE_GUIDE,
            0.55,
          );
          lines.pushBoxFrame(
            [ox, cy - 0.14, 0],
            [ribW, 0.62, capD * 0.78],
            0.85,
            LINE_STYLE_GUIDE,
            0.46,
          );
        } else {
          // Ops 4–10 UNPRUNED (HF Eager `_encode_clean()`): solid warm amber redundant compute!
          solids.push({
            cx: ox,
            cy: cy - 0.14,
            cz: 0,
            ex: ribW,
            ey: 0.72,
            ez: capD * 0.86,
            cellFamily: CELL_MOE_AMBER,
            fp8: 0,
            phase: op * 0.29,
            bayId: numLayers,
            cellScale: 0.18,
            highlight: hovered ? 1 : 2,
          });
          lines.pushBoxFrame(
            [ox, cy - 0.14, 0],
            [ribW + 0.02, 0.74, capD * 0.88],
            1.15,
            LINE_STYLE_BF16_GOLD,
            0.82,
          );
        }
      }

      // Ghosted hatched rail backing the pruned Ops 4–10 zone when pruned
      if (capPrunedVisual) {
        const ghostW = opSpan * 7;
        const ghostX = opStartX + 6 * opSpan; // Center of ops 3..9
        const ghostFrame = makeSheetFrame3D(
          [ghostX, cy + 0.24, 0],
          [ghostW - 0.08, 0.05, capD * 0.8],
          FRAME_XZ_AXES.axisU,
          FRAME_XZ_AXES.axisN,
        );
        sheets.push({
          frame: ghostFrame,
          gridCols: 7,
          gridRows: 2,
          sheetKind: SHEET_KIND_GHOST_RAIL,
          role: SHEET_ROLE_NORM,
          highlight: SHEET_HL_DIMMED,
        });
      }

      // Live RG32F 10-Op Liveness & Delta Sheet mounted cleanly on front `+Z` face of Layer-N_L Cap!
      const capSheetFrame = makeSheetFrame3D(
        [0, cy - 0.14, capD * 0.5 + 0.16],
        [capW, 0.06, 0.76],
        FRAME_XY_AXES.axisU,
        FRAME_XY_AXES.axisN,
      );
      sheets.push({
        frame: capSheetFrame,
        gridCols: 10,
        gridRows: 4,
        sheetKind: SHEET_KIND_STANDARD,
        role: SHEET_ROLE_KV_K,
        highlight: hovered
          ? SHEET_HL_ACTIVE
          : probe.ablation.ablatedLayerIndex !== null && !probe.ablation.isLosslessLayerNL
            ? SHEET_HL_ACTIVE
            : SHEET_HL_OPERAND_B,
        slice: sliceLayerNlOps,
      });

      // Live RG32F Ablation Delta Sheet mounted cleanly on top `+Y` deck of Layer-N_L Cap!
      const deltaDeckFrame = makeSheetFrame3D(
        [0, cy + 0.44, 0],
        [capW * 0.88, 0.06, capD * 0.72],
        FRAME_XZ_AXES.axisU,
        FRAME_XZ_AXES.axisN,
      );
      sheets.push({
        frame: deltaDeckFrame,
        gridCols: dMini,
        gridRows: lPrime,
        sheetKind: SHEET_KIND_STANDARD,
        role: SHEET_ROLE_ACTIVATION,
        highlight:
          probe.ablation.ablatedLayerIndex !== null && !probe.ablation.isLosslessLayerNL
            ? SHEET_HL_ACTIVE
            : SHEET_HL_NORMAL,
        slice: sliceAblationDelta,
      });

      // Strong teal pipe from Ops 1–3 (`W_K`, `W_V`) to top of Persistent KV Slab!
      flow.pushRibbonStrip3D(
        [
          [-capW * 0.5, cy - 0.14, -0.35],
          [-5.12, cy - 0.14, -1.25],
        ],
        0.13,
        [0, 1, 0],
        withSigmaAlpha(SIGMA_COLORS.tealPrunedLive, 0.88),
        true,
        4,
      );

      // Outer cap framing outline
      lines.pushBoxFrame(
        [0, cy + 0.02, 0],
        [capW + 0.18, hy * 0.82, capD + 0.42],
        hovered ? 1.85 : 1.3,
        probe.ablation.isLosslessLayerNL
          ? LINE_STYLE_ACTIVE
          : capPrunedVisual
            ? LINE_STYLE_NEUTRAL
            : LINE_STYLE_BF16_GOLD,
        0.78,
      );

      const capGrid: ActiveSheetCellGrid = {
        originWorld: capSheetFrame.center,
        extent: capSheetFrame.extent,
        axisU: capSheetFrame.axisU,
        axisN: capSheetFrame.axisN,
        cols: 10,
        rows: 4,
        values: layerNlOpVals,
        masked: Uint8Array.from(layerNlOpMask, (m) => (m === 0 ? 1 : 0)),
        format: 'prob',
        colLabels: ['N1', 'WK', 'WV', 'WQ', 'At', 'WO', 'N2', 'FF', 'Nf', 'Hd'],
        rowLabels: ['M4', 'Wt', 'C0', 'dA'],
        colDimLabel: 'Ops 1..10',
        rowDimLabel: 'L_N Cap',
      };
      activeCellGrids.push(capGrid);

      const capPick = encodeSigmaPickMetadata({
        viewId: 'macro',
        role: 'layer_nl_cap',
        partId: SIGMA_MACRO_PART_IDS.layerNLCap,
        bayId: numLayers,
        layerIndex: numLayers,
        streamBranch: 'R',
        gridCols: 10,
        gridRows: 4,
        tensorKey: `backbone.layer_${numLayers}.pruned_cap`,
        weightHash: weights.weightHash,
        trajectorySource: branch.trajectorySource,
        extraTags: {
          clickable_ablation: true,
          pruned: capPrunedVisual,
          lossless: probe.ablation.isLosslessLayerNL,
        },
      });
      pickBoxes.push(packSigmaPickBoxFromFrame(capSheetFrame, capPick));
      const { gridCols: _cc, gridRows: _cr, ...capBodyPick } = capPick;
      const capBodyMinZ = -capD * 0.45;
      const capBodyMaxZ = capSheetFrame.center[2] - 0.08;
      pickBoxes.push(
        packSigmaPickBoxFromAabb(
          0,
          cy - 0.01,
          0.5 * (capBodyMinZ + capBodyMaxZ),
          capW,
          0.98,
          Math.max(0.2, capBodyMaxZ - capBodyMinZ),
          capBodyPick,
        ),
      );
      registerPickMeta({
        partId: SIGMA_MACRO_PART_IDS.layerNLCap,
        viewId: 'macro',
        role: 'layer_nl_cap',
        layerIndex: numLayers,
        slotIndex: null,
        streamBranch: 'R',
        tokenIndex: null,
        stepIndex: branch.stepIndex,
        semanticTag: capPick.semanticTag ?? `view=macro;role=layer_nl_cap;layer=${numLayers}`,
        title: `Layer-L${numLayers} Pruned Cap — Live Zero-Out Ablation (A-25)`,
        summary:
          'Fixed two-token M4 ablation probe, not historical execution. On clean M4/M1 history rows at final Layer N_L, only Ops 1–3 (Norm_1, W_K+RoPE, W_V -> KV write) have downstream consumers; Ops 4–10 (W_Q..Head) yield exact 0.000000 delta when zeroed. (Note: Mode C III-A Row 0 keeps all 10 ops live for ar_head.)',
        badge: probe.ablation.isLosslessLayerNL
          ? `LOSSLESS 0.000000 DELTA · ${formatSigmaFixed(probe.ablation.deadDenseFraction * 100, 2)}% SAVED`
          : branch.policy.pruneLayerNL
            ? 'PAPER-OPTIMAL PRUNED'
            : 'HF EAGER _encode_clean()',
        metrics: Object.freeze([
          { label: 'Live Ops (M4 / M1)', value: 'Ops 1–3 (Norm_1, W_K, W_V)' },
          { label: 'Prunable Ops (M4 / M1)', value: 'Ops 4–10 (W_Q, Attn, W_O, N2, SwiGLU, Nf, Head)' },
          {
            label: 'Dead Dense Saved',
            value:
              scale === '3b'
                ? '35 / 37 = 94.59%'
                : '25 / 26 = 96.15%',
          },
          { label: 'Measured Output Delta', value: formatSigmaFixed(probe.ablation.maxOutputDelta, 6) },
          { label: 'Measured KV Delta', value: formatSigmaFixed(probe.ablation.maxKvDelta, 6) },
          { label: 'Status', value: probe.ablation.statusLabel },
        ]),
        cellGrid: capGrid,
      });
      registerBoundsBox(0, cy, 0, capW + 0.3, hy + 0.2, capD + 0.5);
    } else if (expandedSet.has(l)) {
      // Any other explicitly ablated intermediate layer gets an expanded highlighted slab
      const isAblatedHere = resolvedAblateLayer === l;
      solids.push({
        cx: 0,
        cy,
        cz: 0,
        ex: spineW + 0.18,
        ey: 0.44,
        ez: spineDepth + 0.16,
        cellFamily: isAblatedHere ? CELL_MOE_AMBER : CELL_WEIGHT_BLUE,
        fp8: 0,
        phase: l * 0.13,
        bayId: l,
        cellScale: 0.22,
        highlight: 1,
      });
      if (isAblatedHere) {
        flow.pushBoxSurface3D(
          [0, cy, 0],
          [spineW + 0.32, 0.54, spineDepth + 0.3],
          withSigmaAlpha(SIGMA_COLORS.crimsonFault, 0.32),
          4,
        );
      }
      lines.pushBoxFrame(
        [0, cy, 0],
        [spineW + 0.24, 0.52, spineDepth + 0.24],
        1.5,
        LINE_STYLE_ACTIVE,
        0.85,
      );
    } else {
      // === PLEATED MIDDLE STACK LOUVER (`L1..L*-1` and `L*+1..L_{N-2}`) ===
      solids.push({
        cx: 0,
        cy,
        cz: 0,
        ex: spineW,
        ey: hy,
        ez: spineDepth * 0.88,
        cellFamily: CELL_NEUTRAL,
        fp8: spineFp8Flag,
        phase: l * 0.11,
        bayId: l,
        cellScale: 0.28,
        highlight: 0,
      });
      // Subtle live-norm hairline on front edge of every single pleated louver
      const normBarW = spineW * (0.36 + 0.56 * normRatio);
      lines.pushSegment(
        [-normBarW * 0.5, cy, spineDepth * 0.45 + 0.03],
        [normBarW * 0.5, cy, spineDepth * 0.45 + 0.03],
        1.05,
        l % 4 === 0 ? LINE_STYLE_NEUTRAL : LINE_STYLE_GUIDE,
        l % 4 === 0 ? 0.55 : 0.36,
      );
      if (l < focusLayerIndex) {
        lowerPleatMinY = Math.min(lowerPleatMinY, cy - hy * 0.5);
        lowerPleatMaxY = Math.max(lowerPleatMaxY, cy + hy * 0.5);
      } else {
        upperPleatMinY = Math.min(upperPleatMinY, cy - hy * 0.5);
        upperPleatMaxY = Math.max(upperPleatMaxY, cy + hy * 0.5);
      }
    }
  }

  // Spine vertical norm-profile strip mounted quietly on the `+X` flank of the spine
  // axisU = +Y (vertical col axis = numLayers), axisN = +X (thin normal), axisV = -Z (4 metric rows)
  const spineMidY = 0.5 * (layerCenterY[1]! + layerNLY);
  const maxSpineHalfW = Math.max(spineW, FIXED_Q_BLOCK_WIDTH, ffnW) * 0.5;
  const spineNormStripFrame = makeSheetFrame3D(
    [maxSpineHalfW + 0.32, spineMidY, -0.78],
    [Math.max(4.0, (layerNLY - layerCenterY[1]!) * 0.82), 0.05, 0.34],
    [0, 1, 0],
    [1, 0, 0],
  );
  sheets.push({
    frame: spineNormStripFrame,
    gridCols: numLayers,
    gridRows: 4,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_RESIDUAL,
    highlight: SHEET_HL_NORMAL,
    slice: sliceSpineNorms,
  });

  // Register pick boxes for lower & upper pleated stacks when present
  if (lowerPleatMaxY > lowerPleatMinY) {
    const cy = 0.5 * (lowerPleatMinY + lowerPleatMaxY);
    const ey = Math.max(0.4, lowerPleatMaxY - lowerPleatMinY);
    const f = encodeSigmaPickMetadata({
      viewId: 'macro',
      role: 'spine_layer',
      partId: SIGMA_MACRO_PART_IDS.pleatLower,
      bayId: Math.max(1, Math.floor(focusLayerIndex * 0.5)),
      layerIndex: Math.max(1, Math.floor(focusLayerIndex * 0.5)),
      streamBranch: branch.mode === 'B' ? 'R' : 'C',
      weightHash: weights.weightHash,
      trajectorySource: branch.trajectorySource,
    });
    pickBoxes.push(packSigmaPickBoxFromAabb(0, cy, 0, spineW, ey, spineDepth * 0.9, f));
    registerPickMeta({
      partId: SIGMA_MACRO_PART_IDS.pleatLower,
      viewId: 'macro',
      role: 'spine_layer',
      layerIndex: Math.max(1, Math.floor(focusLayerIndex * 0.5)),
      slotIndex: null,
      streamBranch: branch.mode === 'B' ? 'R' : 'C',
      tokenIndex: null,
      stepIndex: branch.stepIndex,
      semanticTag: f.semanticTag ?? 'view=macro;role=spine_layer',
      title: `Pleated Spine Stack (L1..L${Math.max(1, focusLayerIndex - 1)})`,
      summary: `Weight-tied Ministral-3 layers with strictly 0 AdaLN conditioning. FullDepth-Narrow executes all ${numLayers} physical layers live in browser.`,
      badge: `${numLayers}L FullDepth-Narrow`,
      metrics: Object.freeze([
        { label: 'Total Layers', value: `${numLayers}L (${scale.toUpperCase()})` },
        { label: 'Pleated Louvers', value: `${pleatedLayerCount} compressed + ${expandedLayerIndices.length} expanded` },
        { label: 'AdaLN Modulators', value: '0' },
      ]),
    });
  }
  if (upperPleatMaxY > upperPleatMinY) {
    const cy = 0.5 * (upperPleatMinY + upperPleatMaxY);
    const ey = Math.max(0.4, upperPleatMaxY - upperPleatMinY);
    const midLayer = Math.min(numLayers - 2, Math.floor((focusLayerIndex + numLayers - 1) * 0.5));
    const f = encodeSigmaPickMetadata({
      viewId: 'macro',
      role: 'spine_layer',
      partId: SIGMA_MACRO_PART_IDS.pleatUpper,
      bayId: midLayer,
      layerIndex: midLayer,
      streamBranch: branch.mode === 'B' ? 'R' : 'C',
      weightHash: weights.weightHash,
      trajectorySource: branch.trajectorySource,
    });
    pickBoxes.push(packSigmaPickBoxFromAabb(0, cy, 0, spineW, ey, spineDepth * 0.9, f));
    registerPickMeta({
      partId: SIGMA_MACRO_PART_IDS.pleatUpper,
      viewId: 'macro',
      role: 'spine_layer',
      layerIndex: midLayer,
      slotIndex: null,
      streamBranch: branch.mode === 'B' ? 'R' : 'C',
      tokenIndex: null,
      stepIndex: branch.stepIndex,
      semanticTag: f.semanticTag ?? 'view=macro;role=spine_layer',
      title: `Pleated Spine Stack (L${focusLayerIndex + 1}..L${numLayers - 2})`,
      summary: `Upper weight-tied layers preserving identical d_q=4096 / d_kv=1024 GQA heads while residual width scales from 3B (3072) to 8B (4096).`,
      badge: `${numLayers}L FullDepth-Narrow`,
      metrics: Object.freeze([
        { label: 'Total Layers', value: `${numLayers}L (${scale.toUpperCase()})` },
        { label: 'AdaLN Modulators', value: '0' },
      ]),
    });
  }

  // Vertical spine directional flow guide arrows (`RibbonsPass`) showing upward residual flow
  ribbons.push({
    cx: 0,
    cy: weirY + 0.35,
    cz: spineDepth * 0.5 + 0.08,
    ex: 0.34,
    ey: 0.38,
    ez: 0.08,
    kind: RIBBON_KIND_ARROW_POS_Y,
    colorId: contAlpha > 0.35 ? RIBBON_COLOR_AMBER : RIBBON_COLOR_PERIWINKLE,
    alpha: 0.52,
  });

  // 10. Dual-Head Untied Readout Crown above Layer `N_L` (`ar_head` left, `diffusion_head` right).
  const readoutY = topSpineY + 0.65;

  // Stream-1 `ar_head` (`P_c`, untied `[V, d]`) — always prominent at `openingBeatMorph = 0.0` and Modes B/C!
  const arAlpha = branch.mode === 'B' || branch.mode === 'C' || openingBeatMorph < 0.5 ? 0.92 : 0.62;
  const arHeadX = -1.55;
  solids.push({
    cx: arHeadX,
    cy: readoutY,
    cz: -0.25,
    ex: 1.85,
    ey: 0.42,
    ez: 1.25,
    cellFamily: CELL_WEIGHT_BLUE,
    fp8: 0,
    phase: 0.7,
    bayId: numLayers + 1,
    cellScale: 0.2,
    highlight: hoveredPartId === SIGMA_MACRO_PART_IDS.arHead || openingBeatMorph < 0.35 ? 1 : 0,
  });
  flow.pushBoxSurface3D(
    [arHeadX, readoutY, -0.25],
    [1.92, 0.46, 1.32],
    withSigmaAlpha(SIGMA_COLORS.stream1Cobalt, 0.28 * arAlpha),
    3,
  );
  lines.pushBoxFrame(
    [arHeadX, readoutY, -0.25],
    [1.92, 0.46, 1.32],
    1.15,
    LINE_STYLE_NEUTRAL,
    0.72 * arAlpha,
  );
  flow.pushRibbonStrip3D(
    [
      [-0.85, layerNLY + 0.46, -0.25],
      [arHeadX, readoutY - 0.24, -0.25],
    ],
    0.12,
    [0, 0, 1],
    withSigmaAlpha(SIGMA_COLORS.stream1Cobalt, 0.8 * arAlpha),
    true,
    3,
  );

  const arHeadPick = encodeSigmaPickMetadata({
    viewId: 'macro',
    role: 'readout_head',
    partId: SIGMA_MACRO_PART_IDS.arHead,
    bayId: numLayers + 1,
    layerIndex: numLayers,
    streamBranch: 'R',
    tensorKey: 'ar_head.weight',
    weightHash: weights.weightHash,
    trajectorySource: branch.trajectorySource,
  });
  pickBoxes.push(packSigmaPickBoxFromAabb(arHeadX, readoutY, -0.25, 1.92, 0.48, 1.34, arHeadPick));
  registerPickMeta({
    partId: SIGMA_MACRO_PART_IDS.arHead,
    viewId: 'macro',
    role: 'readout_head',
    layerIndex: numLayers,
    slotIndex: null,
    streamBranch: 'R',
    tokenIndex: null,
    stepIndex: branch.stepIndex,
    semanticTag: arHeadPick.semanticTag ?? 'view=macro;role=readout_head',
    title: 'Stream-1 Untied ar_head (P_c)',
    summary:
      'Untied causal autoregressive vocabulary projection [V, d] shared across Modes B & C (present in 3VD checkpoints; stripped on HF 2VD base/instruct checkpoints).',
    badge: 'Stream 1 · Causal AR (M1)',
    metrics: Object.freeze([
      { label: 'Shape (Prod / Mini)', value: `[131,072, ${prodMetrics.hiddenSize}] / [256, ${dMini}]` },
      { label: 'Tied Embeddings', value: 'false (3VD untied)' },
    ]),
  });

  // Stream-2 `diffusion_head` (`P_z -> Op-LogitPost -> p @ E_tilde`) — scales cleanly with `contAlpha`!
  const diffHeadX = 1.45;
  if (contAlpha > 0.05) {
    solids.push({
      cx: diffHeadX,
      cy: readoutY,
      cz: 0.35,
      ex: 2.05,
      ey: 0.44,
      ez: 1.32,
      cellFamily: CELL_ACTIVATION_GREEN,
      fp8: 0,
      phase: 0.9,
      bayId: numLayers + 2,
      cellScale: 0.2,
      highlight: hoveredPartId === SIGMA_MACRO_PART_IDS.diffusionHead ? 1 : 0,
    });
    flow.pushBoxSurface3D(
      [diffHeadX, readoutY, 0.35],
      [2.12, 0.48, 1.38],
      withSigmaAlpha(SIGMA_COLORS.stream2Oxide, 0.26 * contAlpha),
      3,
    );
    lines.pushBoxFrame(
      [diffHeadX, readoutY, 0.35],
      [2.12, 0.48, 1.38],
      1.25,
      LINE_STYLE_ACTIVE,
      0.72 * contAlpha,
    );
    flow.pushRibbonStrip3D(
      [
        [0.85, layerNLY + 0.46, 0.35],
        [diffHeadX, readoutY - 0.24, 0.35],
      ],
      0.13,
      [0, 0, 1],
      withSigmaAlpha(SIGMA_COLORS.stream2Oxide, 0.8 * contAlpha),
      true,
      3,
    );

    const diffHeadPick = encodeSigmaPickMetadata({
      viewId: 'macro',
      role: 'readout_head',
      partId: SIGMA_MACRO_PART_IDS.diffusionHead,
      bayId: numLayers + 2,
      layerIndex: numLayers,
      streamBranch: 'C',
      tensorKey: 'diffusion_head.weight',
      weightHash: weights.weightHash,
      trajectorySource: branch.trajectorySource,
    });
    pickBoxes.push(
      packSigmaPickBoxFromAabb(diffHeadX, readoutY, 0.35, 2.12, 0.5, 1.4, diffHeadPick),
    );
    registerPickMeta({
      partId: SIGMA_MACRO_PART_IDS.diffusionHead,
      viewId: 'macro',
      role: 'readout_head',
      layerIndex: numLayers,
      slotIndex: null,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: branch.stepIndex,
      semanticTag: diffHeadPick.semanticTag ?? 'view=macro;role=readout_head',
      title: 'Stream-2 Untied diffusion_head (P_z) -> Op-LogitPost -> p @ E_tilde',
      summary:
        'Non-collapsible d -> V -> d_e readout head. Computes FP32 Op-LogitPost matched-filter logits upstream of softmax, siphons unsteered e_fb <- e_c, and emits discrete 17-bit tokens across the Return Valve.',
      badge: `Stream 2 · ${formatSigmaFixed(auxStrip.prodDiffusionHeadWholePct, 2)}% of 3VD`,
      metrics: Object.freeze([
        { label: 'Shape (Prod / Mini)', value: `[131,072, ${prodMetrics.hiddenSize}] / [256, ${dMini}]` },
        { label: 'Op-LogitPost Prior', value: branch.policy.disableOutputPrior ? 'OFF (ablated)' : 'ON (FP32 default)' },
        { label: 'Terminal MAP Bypass', value: branch.policy.terminalMapBypass ? 'ON (skip pE & U)' : 'OFF (HF eager)' },
      ]),
    });
  }
  registerBoundsBox(0, readoutY + 0.3, 0, 5.4, 0.9, 2.2);

  // 11. Left Wing: Stream-1 `embed_tokens` Pedestal + Persistent `O(T)` Clean KV Cache Monolith.
  const embedX = -5.45;
  const embedY = 0.42;
  const embedZ = 0.72;
  const embedHovered = hoveredPartId === SIGMA_MACRO_PART_IDS.stream1Embed;
  solids.push({
    cx: embedX,
    cy: embedY,
    cz: embedZ,
    ex: 1.85,
    ey: 0.52,
    ez: 1.55,
    cellFamily: CELL_EMBED_SLATE,
    fp8: 0,
    phase: 0.4,
    bayId: 0,
    cellScale: 0.22,
    highlight: embedHovered || openingBeatMorph < 0.35 ? 1 : 0,
  });
  flow.pushBoxSurface3D(
    [embedX, embedY, embedZ],
    [1.92, 0.56, 1.62],
    withSigmaAlpha(SIGMA_COLORS.stream1Cobalt, 0.28),
    2,
  );
  lines.pushBoxFrame(
    [embedX, embedY, embedZ],
    [1.92, 0.56, 1.62],
    embedHovered ? 1.6 : 1.05,
    LINE_STYLE_NEUTRAL,
    0.72,
  );
  // Crisp Stream-1 cobalt ribbon bypassing the continuous Cast Weir straight into Layer 1!
  flow.pushRibbonStrip3D(
    samplePolylineArc(
      [
        [embedX + 0.98, embedY + 0.1, embedZ],
        [-3.25, 1.15, 0.52],
        [-spineW * 0.5 - 0.04, layerCenterY[1]!, 0.2],
      ],
      4,
    ),
    0.15,
    [0, 1, 0],
    withSigmaAlpha(SIGMA_COLORS.stream1Cobalt, openingBeatMorph < 0.5 ? 0.92 : 0.76),
    true,
    3,
  );
  ribbons.push({
    cx: -3.45,
    cy: 1.15,
    cz: 0.52,
    ex: 0.36,
    ey: 0.12,
    ez: 0.34,
    kind: RIBBON_KIND_ARROW_POS_X,
    colorId: RIBBON_COLOR_PERIWINKLE,
    alpha: 0.44,
  });

  const embedPick = encodeSigmaPickMetadata({
    viewId: 'macro',
    role: 'spine_layer',
    partId: SIGMA_MACRO_PART_IDS.stream1Embed,
    bayId: 0,
    layerIndex: 0,
    streamBranch: 'R',
    tensorKey: 'encoder.embed_tokens.weight',
    weightHash: weights.weightHash,
    trajectorySource: branch.trajectorySource,
  });
  pickBoxes.push(packSigmaPickBoxFromAabb(embedX, embedY, embedZ, 1.94, 0.58, 1.64, embedPick));
  registerPickMeta({
    partId: SIGMA_MACRO_PART_IDS.stream1Embed,
    viewId: 'macro',
    role: 'spine_layer',
    layerIndex: 0,
    slotIndex: null,
    streamBranch: 'R',
    tokenIndex: null,
    stepIndex: branch.stepIndex,
    semanticTag: embedPick.semanticTag ?? 'view=macro;role=spine_layer',
    title: 'Stream-1 Clean Discrete embed_tokens (U)',
    summary:
      'Discrete clean token embedding table entering the shared backbone directly at Layer 1 (bypassing the continuous Layer-0 z_var / FP32->BF16 Cast Weir).',
    badge: 'Stream 1 · Clean Discrete AR',
    metrics: Object.freeze([
      { label: 'Shape (Prod / Mini)', value: `[131,072, ${prodMetrics.hiddenSize}] / [256, ${dMini}]` },
      { label: 'Opening Beat Morph', value: formatSigmaFixed(openingBeatMorph, 2) },
    ]),
  });

  // Persistent O(T) Clean KV Cache Monolith (`x = -5.95, z = -1.25`)
  const kvX = -5.95;
  const kvZ = -1.25;
  const kvW = 1.65;
  const kvH = Math.max(8.5, layerNLY - layerCenterY[1]! + 1.2);
  const kvMidY = 0.5 * (layerCenterY[1]! + layerNLY);
  const kvD = 1.55;
  const kvHovered = hoveredPartId === SIGMA_MACRO_PART_IDS.kvSlab;

  solids.push({
    cx: kvX,
    cy: kvMidY,
    cz: kvZ,
    ex: kvW,
    ey: kvH,
    ez: kvD,
    cellFamily: CELL_SSM_CYAN,
    fp8: showXRayPrecisionTint ? 1 : 0,
    phase: 0.35,
    bayId: 0,
    cellScale: 0.26,
    highlight: kvHovered ? 1 : 0,
  });
  lines.pushBoxFrame(
    [kvX, kvMidY, kvZ],
    [kvW + 0.08, kvH + 0.08, kvD + 0.08],
    kvHovered ? 1.7 : 1.1,
    LINE_STYLE_NEUTRAL,
    0.72,
  );

  // Live RG32F KV Cache heatmap sheet on front `+Z` face of KV Monolith
  const kvSheetFrame = makeSheetFrame3D(
    [kvX, kvMidY, kvZ + kvD * 0.5 + 0.08],
    [kvW - 0.14, 0.06, kvH - 0.34],
    FRAME_XY_AXES.axisU,
    FRAME_XY_AXES.axisN,
  );
  sheets.push({
    frame: kvSheetFrame,
    gridCols: kvGridCols,
    gridRows: numLayers,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_KV_K,
    highlight: kvHovered ? SHEET_HL_ACTIVE : SHEET_HL_OPERAND_B,
    slice: sliceKvSlab,
  });

  // 17-bit Discrete Return Valve ribbon crossing from Stream-2 readout back left to Stream-1 KV!
  if (contAlpha > 0.12) {
    flow.pushRibbonStrip3D(
      samplePolylineArc(
        [
          [diffHeadX - 0.4, readoutY + 0.34, 0.0],
          [-2.2, readoutY + 0.72, -0.75],
          [kvX + 0.2, readoutY + 0.12, kvZ],
        ],
        5,
      ),
      0.11,
      [0, 0, 1],
      withSigmaAlpha(SIGMA_COLORS.stream1Cobalt, 0.74 * contAlpha),
      true,
      4,
    );
    ribbons.push({
      cx: -2.2,
      cy: readoutY + 0.72,
      cz: -0.75,
      ex: 0.38,
      ey: 0.12,
      ez: 0.32,
      kind: RIBBON_KIND_ARROW_NEG_X,
      colorId: RIBBON_COLOR_CYAN,
      alpha: 0.42 * contAlpha,
    });
  }

  const kvPick = encodeSigmaPickMetadata({
    viewId: 'macro',
    role: 'kv_slab',
    partId: SIGMA_MACRO_PART_IDS.kvSlab,
    bayId: 0,
    layerIndex: null,
    streamBranch: 'R',
    gridCols: kvGridCols,
    gridRows: numLayers,
    tensorKey: 'kv_cache.stream1_clean',
    weightHash: weights.weightHash,
    trajectorySource: branch.trajectorySource,
    extraTags: { clean_only: true, sliding_window: false },
  });
  pickBoxes.push(packSigmaPickBoxFromFrame(kvSheetFrame, kvPick));
  registerPickMeta({
    partId: SIGMA_MACRO_PART_IDS.kvSlab,
    viewId: 'macro',
    role: 'kv_slab',
    layerIndex: null,
    slotIndex: null,
    streamBranch: 'R',
    tokenIndex: null,
    stepIndex: branch.stepIndex,
    semanticTag: kvPick.semanticTag ?? 'view=macro;role=kv_slab',
    title: 'Persistent O(T) Clean Stream-1 KV Cache Slab',
    summary:
      'Strictly clean Stream-1 M1 KV storage (zero sliding-window eviction, zero Stream-2 noisy KV writebacks). Only 17-bit discrete token IDs cross the Return Valve from Stream 2 to Stream 1.',
    badge: `T_hist = ${branch.kvCache.materializedLen} / ${branch.kvCache.capacity}`,
    metrics: Object.freeze([
      { label: 'Materialized / Committed', value: `${branch.kvCache.materializedLen} / ${branch.kvCache.committedLen} slots` },
      { label: 'Layers x d_kv (Prod)', value: `${numLayers}L x 1,024 (8 KV heads)` },
      { label: 'KV-to-Latent Element Ratio', value: `${prodMetrics.kvToLatentElementRatio.toLocaleString('en-US')}x (3B=3328x, 8B=4352x)` },
      { label: 'Stream-2 Noisy KV Writes', value: '0 (strictly isolated)' },
    ]),
    cellGrid: {
      originWorld: kvSheetFrame.center,
      extent: kvSheetFrame.extent,
      axisU: kvSheetFrame.axisU,
      axisN: kvSheetFrame.axisN,
      cols: kvGridCols,
      rows: numLayers,
      rowLabels: Array.from({ length: numLayers }, (_, r) => 'L' + (numLayers - r)),
      colLabels: Array.from({ length: kvGridCols }, (_, c) => 'T' + (kvStartSlot + c)),
      values: kvVals,
      masked: Uint8Array.from(kvMask, (m) => (m === 0 ? 1 : 0)),
      format: 'prob',
      colDimLabel: 'T slots',
      rowDimLabel: `${numLayers}L`,
    },
  });
  registerBoundsBox(kvX, kvMidY, kvZ, kvW + 0.3, kvH + 0.4, kvD + 0.4);

  // 12. Compact `< 1%` Aux Strip (`A-21`) on Front-Left Pedestal (`x = -5.95, z = +3.35`).
  const auxX = -5.95;
  const auxZ = 3.35;
  const auxHovered = hoveredPartId === SIGMA_MACRO_PART_IDS.auxStrip;

  // Pedestal base
  solids.push({
    cx: auxX,
    cy: -0.1,
    cz: auxZ,
    ex: 2.95,
    ey: 0.2,
    ez: 1.45,
    cellFamily: CELL_NEUTRAL,
    fp8: 1,
    bayId: 0,
    cellScale: 0.28,
    highlight: auxHovered ? 1 : 0,
  });
  // Three comparative architectural pillars:
  //   Bar 1: Prod Whole-Model Aux (0.056% / 0.028%) -> razor-thin ochre sliver
  //   Bar 2: Prod Vocab+Aux Group (0.198% / 0.154%) -> thin teal sliver
  //   Bar 3: Prod diffusion_head (9.50% / 5.95%) -> tall oxide-slate column!
  const headBarH = scale === '3b' ? 1.65 : 1.15;
  solids.push({
    cx: auxX - 0.92,
    cy: 0.05,
    cz: auxZ - 0.12,
    ex: 0.56,
    ey: 0.08,
    ez: 0.52,
    cellFamily: CELL_MOE_AMBER,
    bayId: 0,
    cellScale: 0.14,
    highlight: 2,
  });
  solids.push({
    cx: auxX - 0.08,
    cy: 0.1,
    cz: auxZ - 0.12,
    ex: 0.56,
    ey: 0.18,
    ez: 0.52,
    cellFamily: CELL_SSM_CYAN,
    bayId: 0,
    cellScale: 0.14,
    highlight: 0,
  });
  solids.push({
    cx: auxX + 0.84,
    cy: headBarH * 0.5,
    cz: auxZ - 0.12,
    ex: 0.72,
    ey: headBarH,
    ez: 0.58,
    cellFamily: CELL_WEIGHT_BLUE,
    bayId: 0,
    cellScale: 0.18,
    highlight: auxHovered ? 1 : 0,
  });
  flow.pushBoxSurface3D(
    [auxX + 0.84, headBarH * 0.5, auxZ - 0.12],
    [0.76, headBarH + 0.04, 0.62],
    withSigmaAlpha(SIGMA_COLORS.stream2Oxide, 0.28),
    2,
  );
  lines.pushBoxFrame(
    [auxX, 0.75, auxZ],
    [3.04, 1.9, 1.54],
    auxHovered ? 1.55 : 0.9,
    LINE_STYLE_GUIDE,
    auxHovered ? 0.82 : 0.45,
  );

  // Live RG32F Aux Strip comparison sheet mounted along the front apron of the pedestal
  const auxSheetFrame = makeSheetFrame3D(
    [auxX, 0.05, auxZ + 0.44],
    [2.72, 0.06, 0.44],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: auxSheetFrame,
    gridCols: 12,
    gridRows: 4,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_NORM,
    highlight: auxHovered ? SHEET_HL_ACTIVE : SHEET_HL_NORMAL,
    slice: sliceAuxStrip,
  });

  const auxPick = encodeSigmaPickMetadata({
    viewId: 'macro',
    role: 'aux_strip',
    partId: SIGMA_MACRO_PART_IDS.auxStrip,
    bayId: 0,
    layerIndex: 0,
    streamBranch: 'C',
    gridCols: 12,
    gridRows: 4,
    tensorKey: 'aux.parameter_share_strip',
    weightHash: weights.weightHash,
    trajectorySource: branch.trajectorySource,
  });
  pickBoxes.push(packSigmaPickBoxFromFrame(auxSheetFrame, auxPick));
  registerPickMeta({
    partId: SIGMA_MACRO_PART_IDS.auxStrip,
    viewId: 'macro',
    role: 'aux_strip',
    layerIndex: 0,
    slotIndex: null,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: branch.stepIndex,
    semanticTag: auxPick.semanticTag ?? 'view=macro;role=aux_strip',
    title: 'Compact < 1% Aux Strip vs. diffusion_head (A-21 · Guard #4)',
    summary:
      'Continuous diffusion auxiliary parameters (E, schedule, bounds, A_z, A_c, A_t) represent strictly < 0.06% of whole 3VD production weights — separated cleanly from the untied diffusion_head (9.50% / 5.95%).',
    badge: 'SPEC FORMULA · DUAL DENOMINATOR',
    cellGrid: {
      originWorld: auxSheetFrame.center, extent: auxSheetFrame.extent,
      axisU: auxSheetFrame.axisU, axisN: auxSheetFrame.axisN,
      cols: 12, rows: 4, values: auxVals, format: 'prob',
      colDimLabel: 'components', rowDimLabel: 'share',
    },
    metrics: Object.freeze([
      {
        label: `Prod ${scale.toUpperCase()} Aux (Whole 3VD)`,
        value: `${formatSigmaFixed(auxStrip.prodAuxWholePct, 3)}% (${prodMetrics.auxTotalParams.toLocaleString('en-US')} params)`,
      },
      {
        label: `Prod ${scale.toUpperCase()} Aux (Vocab+Aux)`,
        value: `${formatSigmaFixed(auxStrip.prodAuxVocabPlusAuxPct, 3)}%`,
      },
      {
        label: `Prod ${scale.toUpperCase()} diffusion_head`,
        value: `${formatSigmaFixed(auxStrip.prodDiffusionHeadWholePct, 2)}% (${prodMetrics.singleVocabMatrixParams.toLocaleString('en-US')} params)`,
      },
      {
        label: `Mini ${cfg.configId} Aux (Whole / V+A)`,
        value: `${formatSigmaFixed(auxStrip.miniAuxWholePct, 2)}% / ${formatSigmaFixed(auxStrip.miniAuxVocabPlusAuxPct, 2)}%`,
      },
      { label: 'Dual-Scale Disclosure', value: auxStrip.dualScaleDisclosure },
    ]),
  });
  registerBoundsBox(auxX, 0.75, auxZ, 3.1, 2.0, 1.6);

  // 13. Right Wing: Bifurcated Emerald (`e_fb <- e_c`) & Oxide-Red (`z_s`) Feedback Loops!
  if (showFeedbackLoops) {
    const emeraldHovered = hoveredPartId === SIGMA_MACRO_PART_IDS.feedbackEmerald;
    const oxideHovered = hoveredPartId === SIGMA_MACRO_PART_IDS.feedbackOxide;

    // Inner-Right Emerald Arc: unsteered `e_fb <- e_c` from `p @ E_tilde` straight back to Layer 0 `A_c`!
    const emeraldPts = samplePolylineArc(
      [
        [diffHeadX + 1.02, readoutY - 0.05, 0.65],
        [4.85, readoutY - 0.15, 1.45],
        [5.35, layerNLY - 1.2, 1.55],
        [5.35, focusY, 1.55],
        [5.15, 1.65, 1.85],
        [3.45, 0.52, 3.55],
        [0.88, 0.34, 4.15],
      ],
      4,
    );
    flow.pushRibbonStrip3D(
      emeraldPts,
      emeraldHovered ? 0.22 : 0.17,
      [0, 0, 1],
      withSigmaAlpha(SIGMA_COLORS.emeraldSelfCond, (emeraldHovered ? 0.94 : 0.82) * contAlpha),
      true,
      5,
    );
    lines.pushPolyline3D(
      emeraldPts,
      emeraldHovered ? 1.5 : 0.95,
      LINE_STYLE_GUIDE,
      0.48 * contAlpha,
    );
    ribbons.push({
      cx: 5.35,
      cy: focusY,
      cz: 1.55,
      ex: 0.22,
      ey: 0.42,
      ez: 0.22,
      kind: RIBBON_KIND_BOX,
      colorId: RIBBON_COLOR_EMERALD,
      alpha: 0.32 * contAlpha,
    });

    const emPick = encodeSigmaPickMetadata({
      viewId: 'macro',
      role: 'feedback_loop',
      partId: SIGMA_MACRO_PART_IDS.feedbackEmerald,
      bayId: 0,
      layerIndex: 0,
      streamBranch: 'C',
      tensorKey: 'feedback.e_fb_unsteered',
      weightHash: weights.weightHash,
      trajectorySource: branch.trajectorySource,
      extraTags: { unsteered: true, loop: 'emerald_self_cond' },
    });
    pickBoxes.push(
      packSigmaPickBoxFromAabb(5.35, spineMidY, 1.55, 0.95, Math.max(4.0, readoutY - 1.0), 0.95, emPick),
    );
    registerPickMeta({
      partId: SIGMA_MACRO_PART_IDS.feedbackEmerald,
      viewId: 'macro',
      role: 'feedback_loop',
      layerIndex: 0,
      slotIndex: null,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: branch.stepIndex,
      semanticTag: emPick.semanticTag ?? 'view=macro;role=feedback_loop',
      title: 'Emerald Self-Conditioning Loop: e_fb <- e_c (Unsteered)',
      summary:
        'Siphons the unsteered conditional posterior expectation e_c = p @ E_tilde BEFORE CFG and Score Temperature, routing it cleanly back into Layer 0 (sqrt(16) * e_fb @ A_c^T).',
      badge: 'UNSTEERED SELF-COND (e_fb === e_c)',
      metrics: Object.freeze([
        { label: 'Target Input', value: 'Layer-0 A_c (sqrt(16) * e_fb)' },
        { label: 'Steered Leak Guard', value: '0.000000 (siphoned before CFG/ST)' },
        { label: 'Interior Norm ||e_c||_2', value: '<= 1.0 (convex hull B^16)' },
      ]),
    });

    // Outer-Right Oxide-Red Arc: stepped `FP64` `z_s` carried latent returning to Layer 0 `A_z`!
    const oxidePts = samplePolylineArc(
      [
        [diffHeadX + 1.05, readoutY + 0.24, 0.95],
        [6.15, readoutY + 0.28, 2.15],
        [6.85, layerNLY - 0.8, 2.45],
        [6.85, focusY, 2.45],
        [6.55, 1.25, 3.15],
        [3.95, 0.36, 4.72],
        [-2.05, 0.34, 4.72],
        [-2.05, 0.32, 4.38],
      ],
      4,
    );
    flow.pushRibbonStrip3D(
      oxidePts,
      oxideHovered ? 0.22 : 0.17,
      [0, 0, 1],
      withSigmaAlpha(SIGMA_COLORS.stream2Oxide, (oxideHovered ? 0.94 : 0.82) * contAlpha),
      true,
      6,
    );
    lines.pushPolyline3D(
      oxidePts,
      oxideHovered ? 1.55 : 0.95,
      showXRayPrecisionTint ? LINE_STYLE_BF16_GOLD : LINE_STYLE_ACTIVE,
      0.52 * contAlpha,
    );

    const oxPick = encodeSigmaPickMetadata({
      viewId: 'macro',
      role: 'feedback_loop',
      partId: SIGMA_MACRO_PART_IDS.feedbackOxide,
      bayId: 0,
      layerIndex: 0,
      streamBranch: 'C',
      tensorKey: 'feedback.z_s_fp64_carry',
      weightHash: weights.weightHash,
      trajectorySource: branch.trajectorySource,
      extraTags: { precision: 'fp64', loop: 'oxide_z_step' },
    });
    pickBoxes.push(
      packSigmaPickBoxFromAabb(6.85, spineMidY, 2.45, 0.95, Math.max(4.0, readoutY - 1.0), 0.95, oxPick),
    );
    registerPickMeta({
      partId: SIGMA_MACRO_PART_IDS.feedbackOxide,
      viewId: 'macro',
      role: 'feedback_loop',
      layerIndex: 0,
      slotIndex: null,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: branch.stepIndex,
      semanticTag: oxPick.semanticTag ?? 'view=macro;role=feedback_loop',
      title: 'Oxide-Red Stepped Latent Loop: Carried FP64 z_s -> Layer-0 A_z',
      summary:
        'Carries the stepped noisy continuous latent z_s in FP64 (U1 DDPM / U2 DDIM / U3 Phased DMD) back to Layer-0 variance rescaling z_s / sqrt(v_z).',
      badge: 'FP64 CARRIED LATENT',
      metrics: Object.freeze([
        { label: 'Precision', value: 'FP64 carry -> FP32 z_var rescaling' },
        { label: 'Latent Dimension', value: 'd_e = 16 (ambient R^16)' },
        { label: 'Current gamma(t)', value: formatSigmaFixed(probe.gamma, 4) },
      ]),
    });

    registerBoundsBox(6.1, spineMidY, 2.0, 2.2, readoutY + 0.4, 3.6);
  }

  // 14. Detachable Violet `U` Quarantine Lane (`showUQuarantineLane === true`, Mode A packed `M3` CFG `w > 1`)!
  if (showUQuarantineLane) {
    const uX = 5.65;
    const uZ = -2.25;
    const uW = 1.65;
    const uD = 1.35;
    const uMinY = weirY;
    const uMaxY = layerNLY + 0.35;
    const uH = Math.max(6.0, uMaxY - uMinY);
    const uMidY = 0.5 * (uMinY + uMaxY);
    const uHovered = hoveredPartId === SIGMA_MACRO_PART_IDS.uQuarantineLane;

    // Translucent violet architectural quarantine column
    flow.pushBoxSurface3D(
      [uX, uMidY, uZ],
      [uW, uH, uD],
      withSigmaAlpha(SIGMA_COLORS.violetQuarantine, (uHovered ? 0.34 : 0.22) * contAlpha),
      3,
    );
    lines.pushBoxFrame(
      [uX, uMidY, uZ],
      [uW + 0.04, uH + 0.04, uD + 0.04],
      uHovered ? 1.7 : 1.15,
      LINE_STYLE_ACTIVE,
      0.66 * contAlpha,
    );
    // Violet anchor caps at Layer 0 (h_U^(0)) and Layer N_L (e_U readout)
    solids.push({
      cx: uX,
      cy: uMinY + 0.16,
      cz: uZ,
      ex: uW * 0.92,
      ey: 0.26,
      ez: uD * 0.92,
      cellFamily: CELL_WEIGHT_BLUE,
      bayId: 0,
      cellScale: 0.2,
      highlight: uHovered ? 1 : 0,
    });
    solids.push({
      cx: uX,
      cy: uMaxY - 0.16,
      cz: uZ,
      ex: uW * 0.92,
      ey: 0.26,
      ez: uD * 0.92,
      cellFamily: CELL_WEIGHT_BLUE,
      bayId: numLayers,
      cellScale: 0.2,
      highlight: uHovered ? 1 : 0,
    });

    // Live RG32F `U`-branch activation sheet mounted on the front face of the Violet U Lane!
    const uSheetFrame = makeSheetFrame3D(
      [uX, focusY, uZ + uD * 0.5 + 0.1],
      [uW - 0.12, 0.06, 2.25],
      FRAME_XY_AXES.axisU,
      FRAME_XY_AXES.axisN,
    );
    sheets.push({
      frame: uSheetFrame,
      gridCols: dMini,
      gridRows: lPrime,
      sheetKind: SHEET_KIND_STANDARD,
      role: SHEET_ROLE_WEIGHT,
      highlight: uHovered ? SHEET_HL_ACTIVE : SHEET_HL_OPERAND_A,
      slice: sliceULane,
    });

    // Dashed Quarantine Barrier Wall physically blocking U from reaching Stream-1 KV Slab (`1x` prefix conservation)!
    const barrierX = 3.85;
    const barrierMinZ = -3.15;
    const barrierMaxZ = -1.25;
    flow.pushQuad3D(
      [barrierX, uMinY, barrierMinZ],
      [barrierX, uMinY, barrierMaxZ],
      [barrierX, uMaxY, barrierMaxZ],
      [barrierX, uMaxY, barrierMinZ],
      withSigmaAlpha(SIGMA_COLORS.violetQuarantine, 0.11 * contAlpha),
      2,
    );
    const barrierPosts = 5;
    for (let i = 0; i < barrierPosts; i += 1) {
      const bz = barrierMinZ + ((barrierMaxZ - barrierMinZ) * i) / (barrierPosts - 1);
      lines.pushDashedSegment(
        [barrierX, uMinY, bz],
        [barrierX, uMaxY, bz],
        0.38,
        0.26,
        1.25,
        LINE_STYLE_ACTIVE,
        0.65 * contAlpha,
      );
    }
    // Horizontal cross-bars on quarantine wall
    const barrierBars = 4;
    for (let j = 0; j < barrierBars; j += 1) {
      const by = uMinY + ((uMaxY - uMinY) * j) / (barrierBars - 1);
      lines.pushDashedSegment(
        [barrierX, by, barrierMinZ],
        [barrierX, by, barrierMaxZ],
        0.24,
        0.18,
        1.1,
        LINE_STYLE_ACTIVE,
        0.58 * contAlpha,
      );
    }

    // Exact M3 vs M3_alt pair savings telemetry
    const tRef = Math.max(4, branch.kvCache.materializedLen);
    const m3Pairs = computeExactAttentionPairs('M3', { cachedPrefixLen: tRef, blockSize: lPrime });
    const m3AltPairs = computeExactAttentionPairs('M3_alt', { cachedPrefixLen: tRef, blockSize: lPrime });
    const savedPairs = m3AltPairs - m3Pairs;

    const uPick = encodeSigmaPickMetadata({
      viewId: 'macro',
      role: 'u_quarantine_lane',
      partId: SIGMA_MACRO_PART_IDS.uQuarantineLane,
      bayId: 0,
      layerIndex: null,
      streamBranch: 'U',
      gridCols: dMini,
      gridRows: lPrime,
      tensorKey: 'cfg.uncond_u_quarantine',
      weightHash: weights.weightHash,
      trajectorySource: branch.trajectorySource,
      extraTags: { prefix_conservation: '1x', mask: 'M3' },
    });
    pickBoxes.push(packSigmaPickBoxFromFrame(uSheetFrame, uPick));
    registerPickMeta({
      partId: SIGMA_MACRO_PART_IDS.uQuarantineLane,
      viewId: 'macro',
      role: 'u_quarantine_lane',
      layerIndex: null,
      slotIndex: null,
      streamBranch: 'U',
      tokenIndex: null,
      stepIndex: branch.stepIndex,
      semanticTag: uPick.semanticTag ?? 'view=macro;role=u_quarantine_lane;branch=U',
      title: 'Detachable Violet U Quarantine Lane (Packed M3 CFG)',
      summary:
        'Unconditional CFG branch U runs in parallel inside packed M3 while strictly quarantined from the cached Stream-1 KV prefix (0 prefix reads -> 1x prefix conservation, saving L\' * T pairs vs. M3-alt).',
      badge: `1x PREFIX CONSERVATION · w=${formatSigmaFixed(probe.guidanceScaleEff, 2)}`,
      metrics: Object.freeze([
        { label: 'Mask Topology', value: 'Packed M3 (U attends ONLY to U)' },
        { label: `M3 Pairs (T=${tRef}, L'=${lPrime})`, value: `${m3Pairs} (vs. M3-alt ${m3AltPairs})` },
        { label: 'Prefix Pairs Saved', value: `+${savedPairs} (= L' * T)` },
        { label: 'Prefix KV Reads by U', value: '0 (quarantined)' },
      ]),
      cellGrid: {
        originWorld: uSheetFrame.center,
        extent: uSheetFrame.extent,
        axisU: uSheetFrame.axisU,
        axisN: uSheetFrame.axisN,
        cols: dMini,
        rows: lPrime,
        values: probe.uLaneHidden,
        format: 'signed',
        colDimLabel: `d=${dMini}`,
        rowDimLabel: `L'=${lPrime}`,
      },
    });
    registerBoundsBox(uX, uMidY, uZ, uW + 0.4, uH + 0.4, uD + 0.4);
  }

  // 15. Finalize 128x128 RG32F atlas, world AABB, camera preset, and back-to-front translucent sort!
  const { atlas, atlasAudit, atlasContentKey } = atlasPacker.build();
  const bounds: AABB = computeSigmaBoundsFromPoints(boundsPoints, 0.55);
  const cameraPreset = buildDefaultSigmaCameraPreset('macro', bounds, 0.92);

  let initialCamPos: Vec3;
  if (options?.cameraViewDir !== undefined) {
    const center: Vec3 = [
      (bounds.min[0] + bounds.max[0]) * 0.5,
      (bounds.min[1] + bounds.max[1]) * 0.5,
      (bounds.min[2] + bounds.max[2]) * 0.5,
    ];
    const diag = Math.hypot(
      bounds.max[0] - bounds.min[0],
      bounds.max[1] - bounds.min[1],
      bounds.max[2] - bounds.min[2],
    );
    initialCamPos = add3(center, scale3(options.cameraViewDir, Math.max(6.0, diag * 1.45)));
  } else {
    initialCamPos = computeDefaultCameraPosFromPreset(cameraPreset);
  }

  const initialFlowMesh = flow.buildForCamera(initialCamPos);
  const sortTranslucentForCamera = flow.createCameraSorter();

  // 16. Concise, non-overlapping 3D landmarks (`<= 7` anchors — clean at 1440x900 & 1024x800!).
  const landmarks: LandmarkAnchor[] = [
    {
      id: 'lm_macro_l0_weir',
      label: openingBeatMorph < 0.25 ? 'Stream-1 AR Entry' : 'L0 FP32->BF16 Weir',
      sublabel: openingBeatMorph < 0.25 ? 'Discrete embed_tokens' : `0 AdaLN in L1..L${numLayers}`,
      world: [0, 0.68, contAlpha > 0.2 ? 2.55 : 1.25],
      bayId: 0,
      partId: SIGMA_MACRO_PART_IDS.layer0Weir,
      tone: 'gold',
      align: 'bottom',
      tier: 'primary',
    },
    {
      id: 'lm_macro_spine_focus',
      label: `Weight-Tied ${numLayers}L Spine · L${focusLayerIndex}`,
      sublabel: `d=${prodMetrics.hiddenSize} (mini ${dMini}) · d_q=4096 fixed`,
      world: [Math.max(spineW, ffnW) * 0.5 + 0.35, focusY, 0.2],
      bayId: focusLayerIndex,
      partId: SIGMA_MACRO_PART_IDS.focusLayer,
      tone: 'default',
      align: 'right',
      tier: 'primary',
    },
    {
      id: 'lm_macro_layer_nl',
      label: capPrunedVisual
        ? `L${numLayers} Pruned Cap`
        : `L${numLayers} HF Eager Cap`,
      sublabel:
        resolvedAblateLayer !== null && !probe.ablation.isLosslessLayerNL
          ? `L${resolvedAblateLayer} corrupt delta ${formatSigmaFixed(probe.ablation.maxOutputDelta, 3)}`
          : `Ops 1-3 LIVE · ${formatSigmaFixed(probe.ablation.deadDenseFraction * 100, 2)}% dead saved`,
      world: [0, layerNLY + 1.12, 0],
      bayId: numLayers,
      partId: SIGMA_MACRO_PART_IDS.layerNLCap,
      tone: 'cyan',
      align: 'top',
      tier: 'primary',
    },
    {
      id: 'lm_macro_kv_slab',
      label: 'Stream-1 O(T) KV Slab',
      sublabel: `Clean M1 only · T=${branch.kvCache.materializedLen}/${branch.kvCache.capacity}`,
      world: [kvX - 0.55, kvMidY + 1.1, kvZ],
      bayId: 0,
      partId: SIGMA_MACRO_PART_IDS.kvSlab,
      tone: 'cyan',
      align: 'left',
      tier: 'primary',
    },
    {
      id: 'lm_macro_aux_strip',
      label: `<1% Aux vs ${formatSigmaFixed(auxStrip.prodDiffusionHeadWholePct, 2)}% Head`,
      sublabel: `${formatSigmaFixed(auxStrip.prodAuxWholePct, 3)}% whole · ${formatSigmaFixed(auxStrip.prodAuxVocabPlusAuxPct, 3)}% v+a`,
      world: [auxX, 1.95, auxZ],
      bayId: 0,
      partId: SIGMA_MACRO_PART_IDS.auxStrip,
      tone: 'muted',
      align: 'left',
      tier: 'detail',
    },
  ];

  if (showFeedbackLoops) {
    landmarks.push({
      id: 'lm_macro_feedback_loops',
      label: 'e_fb <- e_c & z_s Loops',
      sublabel: 'Emerald unsteered SC · Oxide FP64 z_s',
      world: [6.85, focusY + 1.15, 2.45],
      bayId: 0,
      partId: SIGMA_MACRO_PART_IDS.feedbackEmerald,
      tone: 'default',
      align: 'right',
      tier: 'primary',
    });
  }

  if (showUQuarantineLane) {
    landmarks.push({
      id: 'lm_macro_u_quarantine',
      label: 'Violet U Quarantine (M3)',
      sublabel: '0 prefix reads · 1x KV conservation',
      world: [6.45, layerNLY - 0.45, -2.25],
      bayId: 0,
      partId: SIGMA_MACRO_PART_IDS.uQuarantineLane,
      tone: 'default',
      align: 'right',
      tier: 'detail',
    });
  }

  // 17. Dimension Calipers proving fixed-`d_q/d_kv` `3B <-> 8B` morph (`A-19`) & `26L <-> 34L` depth!
  const calipers: DimensionCaliper[] = [
    {
      id: 'cal_macro_hidden_d',
      aWorld: [-spineW * 0.5, focusY - 0.85, spineDepth * 0.5 + 0.52],
      bWorld: [spineW * 0.5, focusY - 0.85, spineDepth * 0.5 + 0.52],
      label: `d = ${prodMetrics.hiddenSize.toLocaleString('en-US')} (mini ${dMini})`,
      partIds: [SIGMA_MACRO_PART_IDS.focusLayer],
      offsetPx: 14,
    },
    {
      id: 'cal_macro_fixed_dq',
      aWorld: [-FIXED_Q_BLOCK_WIDTH * 0.5, focusY + 0.85, -0.68],
      bWorld: [FIXED_Q_BLOCK_WIDTH * 0.5, focusY + 0.85, -0.68],
      label: 'd_q = 4,096 FIXED · d_kv = 1,024 (4:1)',
      partIds: [SIGMA_MACRO_PART_IDS.focusLayer],
      offsetPx: 14,
    },
    {
      id: 'cal_macro_spine_depth',
      aWorld: [-maxSpineHalfW - 0.55, layerCenterY[1]!, 0.6],
      bWorld: [-maxSpineHalfW - 0.55, layerNLY + 0.45, 0.6],
      label: `${numLayers}L (${scale.toUpperCase()} / ${cfg.configId}) · 0 AdaLN`,
      partIds: [SIGMA_MACRO_PART_IDS.focusLayer, SIGMA_MACRO_PART_IDS.layerNLCap],
      offsetPx: 12,
    },
  ];

  // 18. Editorial provenance badges & concise top summary metrics.
  const provenanceBadges: SigmaProvenanceBadge[] = [
    {
      id: 'badge_macro_scale',
      label: `FullDepth-Narrow ${cfg.configId} (${numLayers}L d=${dMini}) · Prod ${scale.toUpperCase()} Spec`,
      tone: 'canonical',
      detail: auxStrip.dualScaleDisclosure,
    },
    {
      id: 'badge_macro_policy',
      label: branch.policy.pruneLayerNL
        ? 'Paper-Optimal (M3/M4/L_N Pruned)'
        : 'HF-Shipped Eager (_encode_clean)',
      tone: branch.policy.pruneLayerNL ? 'canonical' : 'impl_diff',
      ledgerId: 'S12',
    },
    {
      id: 'badge_macro_weir',
      label: 'Layer-0 FP32->BF16 Cast Weir · 0 AdaLN',
      tone: 'derived',
      ledgerId: 'S21',
    },
  ];
  if (resolvedAblateLayer !== null) {
    provenanceBadges.push({
      id: 'badge_macro_ablation',
      label: probe.ablation.isLosslessLayerNL
        ? `A-25 L${numLayers} Zero-Out: 0.000000 Delta (${formatSigmaFixed(probe.ablation.deadDenseFraction * 100, 2)}% Saved)`
        : `A-25 Premature L${resolvedAblateLayer} Ablation: Corrupted`,
      tone: probe.ablation.isLosslessLayerNL ? 'canonical' : 'fault_lab',
      detail: probe.ablation.statusLabel,
    });
  }

  const summaryMetrics: SigmaSummaryMetric[] = [
    {
      label: 'Weight-Tied Spine',
      value: `${numLayers}L · d=${prodMetrics.hiddenSize} (mini ${dMini}) · 0 AdaLN`,
    },
    {
      label: 'Locked GQA',
      value: 'd_q=4,096 · d_kv=1,024 (4:1)',
    },
    {
      label: 'Layer-N_L Cap',
      value:
        resolvedAblateLayer === null
          ? branch.policy.pruneLayerNL
            ? `${formatSigmaFixed(probe.ablation.deadDenseFraction * 100, 2)}% dead prunable`
            : 'HF Eager (unpruned)'
          : probe.ablation.isLosslessLayerNL
            ? `0.000000 delta · ${formatSigmaFixed(probe.ablation.deadDenseFraction * 100, 2)}% saved`
            : `L${resolvedAblateLayer} delta ${formatSigmaFixed(probe.ablation.maxOutputDelta, 4)}`,
      tone:
        resolvedAblateLayer !== null && !probe.ablation.isLosslessLayerNL ? 'fault' : 'canonical',
    },
    {
      label: 'Aux vs Head',
      value: `${formatSigmaFixed(auxStrip.prodAuxWholePct, 3)}% whole (${formatSigmaFixed(auxStrip.prodAuxVocabPlusAuxPct, 3)}% v+a) vs ${formatSigmaFixed(auxStrip.prodDiffusionHeadWholePct, 2)}% head`,
    },
  ];

  // 19. Build MacroViewTelemetry & frozen execution coord.
  const perLayerResidualNorms = Object.freeze(
    Array.from(probe.refBackbone.layerNorms.subarray(1, numLayers + 1)),
  );
  const viewData: MacroViewTelemetry = Object.freeze({
    kind: 'macro',
    scale,
    mode: branch.mode,
    numLayers,
    hiddenSizeMini: dMini,
    hiddenSizeProd: prodMetrics.hiddenSize,
    qProjDimMini: cfg.qProjOutDim,
    kvProjDimMini: cfg.kvProjOutDim,
    qProjDimProd: prodMetrics.qProjOutDim,
    kvProjDimProd: prodMetrics.kvProjOutDim,
    adaLnLayers: 0,
    focusLayerIndex,
    expandedLayerIndices: Object.freeze(expandedLayerIndices),
    pleatedLayerCount,
    openingBeatMorph,
    showUQuarantineLane,
    showFeedbackLoops,
    pruneLayerNL: branch.policy.pruneLayerNL,
    showXRayPrecisionTint,
    activeMaskKind,
    committedLen: branch.kvCache.committedLen,
    kvMaterializedLen: branch.kvCache.materializedLen,
    layer0ZVar: probe.layer0.zVar,
    layer0Gamma: probe.gamma,
    perLayerResidualNorms,
    ablation: probe.ablation,
    auxStrip,
    policy: branch.policy,
  });

  const coord = createExecutionCoord({
    modelScale: scale,
    weightHash: weights.weightHash,
    mode: branch.mode,
    windowIndex: branch.windowIndex,
    stepIndex: branch.lastCoord.stepIndex,
    gamma: probe.gamma,
    streamBranch: branch.mode === 'B' || branch.mode === 'C' ? 'R' : 'C',
    committedLen: branch.kvCache.committedLen,
    kvMaterializedLen: branch.kvCache.materializedLen,
    layerIndex: focusLayerIndex,
    slotIndex: 0,
    branchId: branch.branchId,
    trajectorySource: branch.trajectorySource,
  });

  // 20. Pack all 5 frozen WebGL2 passes & run mandatory headless geometry/atlas/string validation.
  const packedSolids = solids.pack();
  const packedLines = lines.pack();
  const packedRibbons = ribbons.pack();
  const packedSheets = sheets.pack();

  const scene: SigmaSpatialScene = Object.freeze({
    viewId: 'macro',
    coord,
    bounds,
    cameraPreset,
    solids: packedSolids.solids,
    solidCount: packedSolids.solidCount,
    lines: packedLines.lines,
    lineCount: packedLines.lineCount,
    ribbons: packedRibbons.ribbons,
    ribbonCount: packedRibbons.ribbonCount,
    flatFlowVertices: initialFlowMesh.vertices,
    flatFlowIndices: initialFlowMesh.indices,
    sheets: packedSheets.sheets,
    sheetBasis: packedSheets.sheetBasis,
    sheetReveal: packedSheets.sheetReveal,
    sheetCount: packedSheets.sheetCount,
    sheetMaskAuditMeta: packedSheets.sheetMaskAuditMeta,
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
    activeCellGrids: Object.freeze(activeCellGrids),
    activeCellPopover: null,
  });

  const validation = validateSigmaSceneGeometry(scene);
  if (!validation.ok) {
    throw new Error(
      `buildSigmaMacroScene failed headless validation: ${validation.errors.join('; ')}`,
    );
  }

  return scene;
}

/** Dedicated bays have their own actions, even when they share the spine role. */
export function macroClickAction(
  id: string | undefined, role: string, layer: number | null, layers: number, shift: boolean,
): { ablate: number } | { focus: number } | null {
  if (id === SIGMA_MACRO_PART_IDS.layerNMinus1) return { ablate: layers - 1 };
  if (role === 'layer_nl_cap') return { ablate: layers };
  if (role !== 'spine_layer' || layer === null || layer < 1 || layer > layers - 2) return null;
  return shift ? { ablate: layer } : { focus: layer };
}
