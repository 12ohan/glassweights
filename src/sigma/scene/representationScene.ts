/**
 * View 2 `Representation` — Single-Canvas 3-Stage `A-05` Morph 3D Scene Builder
 * (`src/sigma/scene/representationScene.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md`
 * (§4.1, §4.2, §4.3, §4.6, §10.4, §11.1 View 2, §11.3 Act II, §12, §13.3).
 *
 * Strictly ONE stage visible cleanly at a time (ZERO side-by-side overcrowding):
 *   1. Stage 1/3 (`readout`) — Exploded Non-Collapsible `d -> V -> d_e` Hourglass:
 *        - Plinth A: `h^(N_L)` `[1 x d]` `RG32F` hidden-state sheet.
 *        - Plinth B: `diffusion_head` logits `h P_z^T` + default-ON `FP32` `Op-LogitPost`
 *          matched-filter prior `(alpha/sigma^2) z_t E_tilde^T` (clearly hatched/bypassed when
 *          `policy.disableOutputPrior === true`, active upstream of terminal `argmax` when ON).
 *        - Terminal MAP Bypass Shutter: architectural gate between posterior logits and
 *          `softmax -> pE`, labeled `Paper-Optimal MAP Bypass` vs.
 *          `HF Eager (computes & discards softmax@E + U)`.
 *        - Plinth C: `V = 256` discrete vertical sparse probability spikes/needles (`A-08`,
 *          ZERO smooth unimodal bell curve).
 *        - Plinth D: `p @ E_tilde` unnormalized expectation `e_c in conv(S^15) subset B^16`,
 *          `A-12`/`A-09` un-renormalized progressive Top-K accumulation polyline + dashed exact
 *          residual tail closure vector `+ m_tail` (`Other`, `p_tail = 1 - sum_{k<=K} p_(k)`),
 *          and optional 1-click `A-11` scaling-homogeneity proof showing curved `e_c(c)` strictly
 *          trapped in `B^16` beside straight linear ray `c * e_c(1)` punching OUT of `B^16`.
 *   2. Stage 2/3 (`unfold`) — Live `A-05` `1 x 16` Tensor-to-Geometry Morph:
 *        - Smoothly interpolates (`unfoldT in [0, 1]`, default `0.55`) the 16 coordinates of `e_c`
 *          and `z_t` from crisp `1 x 16` `RG32F` flat tensor strips into 3D orthonormal coordinates
 *          `Q_3^T x` inside the translucent projection frame.
 *        - Displays live per-vector retained energy `rho_3(e_c)` and `rho_3(z_t)` explicitly
 *          computed via `computeRetainedEnergyRho3(x, basis)` beside isotropic reference
 *          `3/16 = 18.75%` (NEVER hardcodes `81.25%` loss onto selected vectors).
 *        - Displays `FP64` `Q_3` orthonormal axes (`q_1, q_2, q_3`) and `A-04` full-16D norm strip.
 *   3. Stage 3/3 (`geometry`) — 3-Zone Concentric Hypersphere (`A-01`, `A-02`, `A-04`, `A-06`, `A-68`):
 *        - Zone 1 (Ambient `R^16`): Outer dashed ring (`R = 1.65`), noisy state `z_t` (`Q_3^T z_t`)
 *          in oxide-red with split projected RMS noise shell `sigma_step * sqrt(3)` (NEVER
 *          `sqrt(d_e)`-inflated).
 *        - Zone 2 (Unit Sphere `S^15`): Translucent unit shell (`R = 1.0`, gentle alpha `0.06-0.14`)
 *          + strictly honest interior `B^3` projected anchors `Q_3^T E_tilde_v` (`Top-K <= 12`,
 *          ZERO radial `S^2` re-normalization).
 *        - RMS Projected Radius Reference Ring (`R = sqrt(3/16) = 0.4330`): labeled strictly
 *          `RMS projected radius sqrt(3/16) = 0.4330 — NOT arithmetic mean`.
 *        - Zone 3 (Expectation Hull `conv(S^15) subset B^16`): Emerald `e_c = Q_3^T (p E_tilde)`
 *          strictly inside `B^3`, subtle weighted tethers to Top-K anchors + `+ m_tail` closure.
 *        - Interactive `A-06` Dual-Path Drag Preview under locked `Q_3` basis (`previewDualPathDrag`).
 *        - `A-68` On-Sphere Tangent Repulsion (`zero_reg | susreg | ms_susreg`) via
 *          `runA68PackingProbe` showing tangent vectors `g_v^perp` and retracted unit-sphere
 *          positions (`maxUnitNormError <= 1e-6`).
 *        - `A-04` Full-16D Norm Strip beneath the sphere.
 *
 * Locked Engineering & Scientific Guards:
 *   - 100% clean-room pure headless TypeScript: ZERO DOM, WebGL execution, Node built-ins, or `Math.random()`.
 *   - Single `128x128` `RG32F` atlas (`131,072 B <= 128 KiB`, `0` collisions, binary `G in {0.0, 1.0}`).
 *   - ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` in any landmark, badge, callout, tooltip, or pick string.
 *   - Allowed shared imports ONLY: `../../render/*`, `../../scene/atlasPacker`, `../../shared/overlayLayout`,
 *     `../../shared/format`, and `../...`.
 */

import { GLASS, type GlassManifold, type StudioFloor } from '../../render/glassPasses';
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
  type SheetFrame3D,
} from '../../render/sheetFrame';
import type {
  ActiveSheetCellGrid,
  CellPopoverSpec,
} from '../../shared/overlayLayout';
import { buildSigmaAttentionMask } from '../attention';
import {
  runA68PackingProbe,
  type SigmaA68PackingProbeResult,
  type SigmaA68RegKind,
} from '../fixtures';
import {
  assembleLayer0Continuous,
  previewDualPathDrag,
  runBackboneForward,
  type SigmaDualPathDragPreviewResult,
} from '../forward';
import { createSigmaPrng, deriveSigmaSeed } from '../prng';
import {
  computeHeadLogitsFp32,
  computeOutputPriorLogitsFp32,
  computeProgressiveAccumulation,
  evaluateScalingHomogeneityCurve,
} from '../readout';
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
  computeRetainedEnergyRho3,
  ISOTROPIC_RHO3_REF,
  projectTo3D,
  RMS_PROJECTED_RADIUS_16D,
  SIGMA_LATENT_DIM,
} from '../steering';
import type {
  SigmaBasisMode,
  SigmaKvCacheSlab,
  SigmaProgressiveAccumResult,
  SigmaProjectionBasis3D,
  SigmaScalingCurvePoint,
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
  computeSigmaBoundsFromPoints,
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
  RIBBON_COLOR_PERIWINKLE,
  RIBBON_KIND_ARROW_POS_X,
  SHEET_HL_ACTIVE,
  SHEET_HL_BF16_GOLD,
  SHEET_HL_DIMMED,
  SHEET_HL_NORMAL,
  SHEET_HL_OPERAND_A,
  SHEET_HL_OPERAND_B,
  SHEET_HL_PATHWAY,
  SHEET_KIND_STANDARD,
  SHEET_ROLE_ACTIVATION,
  SHEET_ROLE_NORM,
  SHEET_ROLE_RESIDUAL,
  SHEET_ROLE_SCORES,
  SHEET_ROLE_SOFTMAX,
  SHEET_ROLE_WEIGHT,
  SIGMA_COLORS,
  SIGMA_RMS_PROJECTED_RADIUS_LABEL,
  SIGMA_ZERO_S2_RENORM_PLAQUE,
  SigmaAtlasPacker,
  SigmaFlatFlowBufferBuilder,
  SigmaLineBufferBuilder,
  SigmaRibbonBufferBuilder,
  SigmaSheetBufferBuilder,
  SigmaSolidBufferBuilder,
  withSigmaAlpha,
} from './provenance';
import {
  DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS,
  type RepresentationViewTelemetry,
  type SigmaPickBoxMeta,
  type SigmaProjectedVectorReadout,
  type SigmaProvenanceBadge,
  type SigmaRepresentationA68Summary,
  type SigmaRepresentationSceneOptions,
  type SigmaRepresentationStage,
  type SigmaSpatialScene,
  type SigmaSummaryMetric,
} from './types';

// ============================================================================
// FROZEN GEOMETRIC & EDITORIAL CONSTANTS FOR VIEW 2 `REPRESENTATION`
// ============================================================================

/** Default continuous `A-05` morph position when Stage 2 (`unfold`) is selected without override. */
export const SIGMA_REPR_DEFAULT_UNFOLD_T = 0.55 as const;

/** Stage 3 (`geometry`) ambient `R^16` outer dashed reference radius in normalized units. */
export const SIGMA_REPR_AMBIENT_RING_RADIUS = 1.65 as const;

/** Stage 3 (`geometry`) world-unit radius of the unit sphere `S^15` (`R = 1.0`). */
export const SIGMA_REPR_SPHERE_WORLD_SCALE = 2.15 as const;

/** Stage 3 (`geometry`) world center of the 3-zone concentric hypersphere. */
export const SIGMA_REPR_SPHERE_ORIGIN: Vec3 = Object.freeze([0.0, 2.35, 0.0]);

/** Stage 2 (`unfold`) world center and radius of the translucent orthonormal projection frame. */
const UNFOLD_FRAME_ORIGIN: Vec3 = Object.freeze([2.35, 2.2, 0.0]);
const UNFOLD_FRAME_SCALE = 1.9;

/** Stage 1 (`readout`) Plinth D mini-sphere showcase center and unit radius. */
const READOUT_MINI_BALL_ORIGIN: Vec3 = Object.freeze([6.9, 1.85, -0.35]);
const READOUT_MINI_BALL_SCALE = 1.18;

/** Canonical `A-11` scaling-homogeneity grid (`c >= 0`) spanning `c = 0` to `c = 6`. */
const BASE_A11_SCALE_GRID: readonly number[] = Object.freeze([
  0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.75, 3.5, 4.5, 6.0,
]);

/** Maximum optical-focus anchors plotted inside `B^3` (`Audit §4.1, §11.1`). */
const MAX_TOP_K_FOCUS = 12;

/** Maximum `A-68` probe vectors overlaid on Stage 3 sphere so shells remain airy and legible. */
const A68_PROBE_VOCAB_COUNT = 24;
const A68_PROBE_MAX_OVERLAY_ARROWS = 8;
const A68_PROBE_CACHE_MAX_ENTRIES = 6;

const a68ProbeCache = new Map<string, SigmaA68PackingProbeResult>();

function getCachedA68PackingProbe(
  regKind: SigmaA68RegKind,
  steps: number,
  seed: number,
): SigmaA68PackingProbeResult {
  const key = `${regKind}:${steps}:${seed >>> 0}`;
  const cached = a68ProbeCache.get(key);
  if (cached !== undefined) {
    return cached;
  }
  const result = runA68PackingProbe({
    de: SIGMA_LATENT_DIM,
    vocabCount: A68_PROBE_VOCAB_COUNT,
    regKind,
    steps,
    lr: 0.16,
    seed,
    numSlices: 32,
  });
  if (a68ProbeCache.size >= A68_PROBE_CACHE_MAX_ENTRIES) {
    const oldestKey = a68ProbeCache.keys().next().value;
    if (oldestKey !== undefined) {
      a68ProbeCache.delete(oldestKey);
    }
  }
  a68ProbeCache.set(key, result);
  return result;
}

// ============================================================================
// INTERNAL MATH & SANITIZATION HELPERS
// ============================================================================

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

function l2NormArray(arr: ArrayLike<number>, start = 0, len = arr.length - start): number {
  let sumSq = 0.0;
  for (let i = 0; i < len; i += 1) {
    const x = arr[start + i]!;
    sumSq += x * x;
  }
  return Math.sqrt(sumSq);
}

function formatPct(fraction: number, digits = 1): string {
  if (!Number.isFinite(fraction)) return '0.0%';
  return `${formatSigmaFixed(fraction * 100.0, digits)}%`;
}

function formatSmallScientific(val: number): string {
  if (!Number.isFinite(val)) return '0.00e+0';
  if (val === 0) return '0.00e+0';
  const abs = Math.abs(val);
  if (abs >= 1e-3 && abs < 1e4) {
    return formatSigmaFixed(val, 4);
  }
  const exp = Math.floor(Math.log10(abs));
  const mant = val / Math.pow(10, exp);
  const expSign = exp >= 0 ? '+' : '-';
  return `${formatSigmaFixed(mant, 2)}e${expSign}${Math.abs(exp)}`;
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

function formatRegKindLabel(regKind: SigmaA68RegKind): string {
  switch (regKind) {
    case 'zero_reg':
      return 'Zero-Reg';
    case 'susreg':
      return 'SUSReg';
    case 'ms_susreg':
      return 'MS-SUSReg';
  }
}

function formatBasisModeLabel(mode: SigmaBasisMode): string {
  switch (mode) {
    case 'trajectory':
      return 'Trajectory';
    case 'steering':
      return 'Steering';
    case 'vocab_svd':
      return 'Vocab SVD';
  }
}

function toWorldOnSphere(origin: Vec3, scale: number, p3d: Vec3): Vec3 {
  return [
    origin[0] + p3d[0] * scale,
    origin[1] + p3d[1] * scale,
    origin[2] + p3d[2] * scale,
  ];
}

function buildA11Grid(requestedC: number, baseNorm: number): readonly number[] {
  const safeC = Number.isFinite(requestedC) ? clamp(requestedC, 0.0, 24.0) : 1.0;
  const values = [...BASE_A11_SCALE_GRID];
  // Guarantee the linear-collapse ray `c * e_c(1)` visibly punches out of the unit ball `||x||_2 = 1`
  // even when high posterior entropy puts `||e_c(1)||_2` well inside `B^16`.
  if (Number.isFinite(baseNorm) && baseNorm > 1e-3) {
    const escapeC = 1.0 / baseNorm;
    const targetTopC = Math.min(24.0, Math.max(6.0, Math.ceil(escapeC * 1.55)));
    if (targetTopC > 6.0) {
      const midTop = 0.5 * (6.0 + targetTopC);
      values.push(midTop, targetTopC);
    }
  }
  let hasClose = false;
  for (let i = 0; i < values.length; i += 1) {
    if (Math.abs(values[i]! - safeC) < 1e-3) {
      hasClose = true;
      break;
    }
  }
  if (!hasClose) {
    values.push(safeC);
  }
  values.sort((a, b) => a - b);
  return values;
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

// ============================================================================
// READ-ONLY LIVE STATE EXTRACTION (ZERO SESSION / BRANCH MUTATION)
// ============================================================================

interface ResolvedRepresentationState {
  readonly branch: SigmaBranchState;
  readonly weights: SigmaWeights;
  readonly blockSize: number;
  readonly slotIndex: number;
  readonly stepIndex: number;
  readonly gamma: number;
  readonly alpha: number;
  readonly sigma: number;
  readonly stepNoiseStd: number;
  readonly noiseShellLabel: string;
  readonly outputPriorEnabled: boolean;
  readonly terminalMapBypassed: boolean;
  readonly zTAll: Float64Array;
  readonly eFbAll: Float32Array;
  readonly headLogitsAll: Float32Array;
  /** Hidden state `h^(N_L)` `[1 x d]` for active `slotIndex` (always finite). */
  readonly hiddenSlot: Float32Array;
  readonly zTSlot: Float64Array;
  readonly headLogitsSlot: Float32Array;
  /** Counterfactual matched-filter prior `(alpha/sigma^2) z_t E_tilde^T` (`[V]`). */
  readonly rawPriorLogitsSlot: Float32Array;
  /** Active prior contribution (`rawPriorLogitsSlot` when ON, all-zero when disabled). */
  readonly activePriorLogitsSlot: Float32Array;
  readonly posteriorLogitsSlot: Float32Array;
  readonly probsSlot: Float32Array;
  readonly expectedEmbedSlot: Float64Array;
  readonly uncondEmbedSlot: Float64Array;
  readonly argmaxTokenId: number;
  readonly argmaxTokenText: string;
  readonly argmaxProb: number;
  readonly entropyNats: number;
  readonly headLogitNorm: number;
  readonly priorLogitNorm: number;
  readonly expectedEmbed16dNorm: number;
  readonly zt16dNorm: number;
  readonly trajectoryVectors: readonly Float64Array[];
  readonly steeringVectors: readonly Float64Array[];
}

function makeReadOnlyKvView(kvCache: SigmaKvCacheSlab, materializedLen: number): SigmaKvCacheSlab {
  const clampedMat = clamp(Math.trunc(materializedLen), 0, kvCache.materializedLen);
  return {
    ...kvCache,
    materializedLen: clampedMat,
    committedLen: Math.max(clampedMat, kvCache.committedLen),
  };
}

function computeSlotPosteriorReadout(
  headLogitsSlot: Float32Array,
  zTSlot: Float64Array,
  eTilde: Float32Array,
  alpha: number,
  sigma: number,
  vocabSize: number,
  latentDim: number,
  outputPriorEnabled: boolean,
): {
  readonly rawPriorLogitsSlot: Float32Array;
  readonly activePriorLogitsSlot: Float32Array;
  readonly posteriorLogitsSlot: Float32Array;
  readonly probsSlot: Float32Array;
  readonly expectedEmbedSlot: Float64Array;
  readonly argmaxTokenId: number;
  readonly argmaxProb: number;
  readonly entropyNats: number;
} {
  const rawPriorLogitsSlot = computeOutputPriorLogitsFp32(
    zTSlot,
    eTilde,
    alpha,
    sigma,
    vocabSize,
    latentDim,
  );
  const activePriorLogitsSlot = outputPriorEnabled
    ? rawPriorLogitsSlot
    : new Float32Array(vocabSize);

  const posteriorLogitsSlot = new Float32Array(vocabSize);
  let maxLogit = -Infinity;
  let argmaxTokenId = 0;
  for (let v = 0; v < vocabSize; v += 1) {
    const val = Math.fround(headLogitsSlot[v]! + activePriorLogitsSlot[v]!);
    posteriorLogitsSlot[v] = val;
    if (val > maxLogit) {
      maxLogit = val;
      argmaxTokenId = v;
    }
  }

  const expScratch = new Float64Array(vocabSize);
  let sumExp = 0.0;
  for (let v = 0; v < vocabSize; v += 1) {
    const w = Math.exp(posteriorLogitsSlot[v]! - maxLogit);
    expScratch[v] = w;
    sumExp += w;
  }

  const invSum = sumExp > 0.0 ? 1.0 / sumExp : 1.0 / vocabSize;
  const logZ = sumExp > 0.0 ? Math.log(sumExp) : Math.log(vocabSize);
  const probsSlot = new Float32Array(vocabSize);
  const expectedEmbedSlot = new Float64Array(latentDim);
  let expectedCentered = 0.0;

  for (let v = 0; v < vocabSize; v += 1) {
    const p = expScratch[v]! * invSum;
    probsSlot[v] = p;
    expectedCentered += p * (posteriorLogitsSlot[v]! - maxLogit);
    const eBase = v * latentDim;
    for (let j = 0; j < latentDim; j += 1) {
      expectedEmbedSlot[j] = expectedEmbedSlot[j]! + p * eTilde[eBase + j]!;
    }
  }

  return {
    rawPriorLogitsSlot,
    activePriorLogitsSlot,
    posteriorLogitsSlot,
    probsSlot,
    expectedEmbedSlot,
    argmaxTokenId,
    argmaxProb: invSum,
    entropyNats: Math.max(0.0, logZ - expectedCentered),
  };
}

function resolveRepresentationState(
  session: SigmaSession,
  opts: SigmaRepresentationSceneOptions,
  needHiddenSlot: boolean,
): ResolvedRepresentationState {
  const branch =
    opts.branchId !== undefined
      ? (session.getBranch(opts.branchId) ?? session.getActiveBranch())
      : session.getActiveBranch();
  const weights = session.getWeightsForScale(branch.modelScale);
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const outputPriorEnabled = !branch.policy.disableOutputPrior;
  const draw = opts.modeDDraw;
  const terminalMapBypassed = !draw && branch.policy.terminalMapBypass;
  const trace = draw ? undefined : branch.lastModeATrace;

  if (draw || (trace !== undefined && trace.steps.length > 0)) {
    const blockSize = draw ? draw.zT.length / dE : trace!.blockSize;
    const slotIndex = clamp(Math.trunc(opts.slotIndex ?? 0), 0, blockSize - 1);
    const stepIndex = draw?.drawIndex ?? clamp(
      opts.inspectionStep ?? Math.min(branch.lastCoord.stepIndex, trace!.steps.length - 1),
      0, trace!.steps.length,
    );
    const step = trace?.steps[stepIndex];
    const gamma = draw?.gamma ?? step?.gammaT ?? trace!.terminalGamma;
    const alpha = draw?.alpha ?? step?.alpha ?? alphaFromGammaFp64(gamma);
    const sigma = draw?.sigma ?? step?.sigma ?? sigmaFromGammaFp64(gamma);
    const noiseStd = step?.signFlip.noiseStd ?? 0;
    const stepNoiseStd = noiseStd > 1e-5 ? noiseStd : sigma;
    const noiseShellLabel = noiseStd > 1e-5 ? 'Reverse-step sigma_step * sqrt(3)' : 'VP state sigma_t * sqrt(3)';
    const zTAll = draw?.zT ?? step?.zT ?? trace!.finalZT;
    const eFbAll = draw ? (draw.readoutPass2 ? draw.readoutPass1.expectedEmbed : new Float32Array(blockSize*dE))
      : step?.eFbIn ?? trace!.finalEFb;
    const headLogitsAll = draw ? (draw.readoutPass2 ?? draw.readoutPass1).headLogits
      : step?.headLogits ?? trace!.terminalReadout.headLogits;

    const zTSlot = new Float64Array(dE);
    const zOff = slotIndex * dE;
    for (let j = 0; j < dE; j += 1) {
      zTSlot[j] = zTAll[zOff + j]!;
    }

    const headLogitsSlot = new Float32Array(V);
    const hOff = slotIndex * V;
    for (let v = 0; v < V; v += 1) {
      headLogitsSlot[v] = headLogitsAll[hOff + v]!;
    }

    // Recompute exact slot hidden state `h^(N_L)` ONLY when Stage 1 (`readout`) needs Plinth A,
    // keeping Stage 3 (`geometry`) `A-06` pointermove drag strictly Tier-A (`< 1 ms`).
    let hiddenSlot = new Float32Array(d);
    if (draw) {
      hiddenSlot.set(draw.finalHidden.subarray(slotIndex*d, (slotIndex+1)*d));
    } else if (needHiddenSlot) {
      const prefixLen = Math.min((step ?? trace!.steps.at(-1)!).coord.kvMaterializedLen, branch.kvCache.materializedLen);
      const kvView = makeReadOnlyKvView(branch.kvCache, prefixLen);
      const hasSc = l2NormArray(eFbAll, 0, blockSize * dE) > 1e-8;
      const l0 = assembleLayer0Continuous(
        zTAll,
        hasSc ? eFbAll : null,
        gamma,
        hasSc,
        weights,
        { seqLen: blockSize, measureWeirDelta: false },
      );
      const posIds = new Int32Array(blockSize);
      for (let i = 0; i < blockSize; i += 1) {
        posIds[i] = prefixLen + i;
      }
      const mask = buildSigmaAttentionMask({
        kind: 'M2',
        cachedPrefixLen: prefixLen,
        blockSize,
      });
      const bb = runBackboneForward({
        weights,
        inputHidden: l0.hCond,
        mask,
        positionIds: posIds,
        kvCache: kvView,
      });
      hiddenSlot = Float32Array.from(bb.finalHidden.subarray(slotIndex * d, (slotIndex + 1) * d));
    }

    const readout = computeSlotPosteriorReadout(
      headLogitsSlot,
      zTSlot,
      weights.eTilde,
      alpha,
      sigma,
      V,
      dE,
      outputPriorEnabled,
    );

    const uncondEmbedSlot = new Float64Array(dE);
    if (step && step.eU !== null && step.eU.length >= (slotIndex + 1) * dE) {
      for (let j = 0; j < dE; j += 1) {
        uncondEmbedSlot[j] = step.eU[zOff + j]!;
      }
    } else {
      // Synthesize deterministic reference unconditional direction from prior-only readout when CFG is off.
      const priorOnly = computeSlotPosteriorReadout(
        new Float32Array(V),
        zTSlot,
        weights.eTilde,
        alpha,
        sigma,
        V,
        dE,
        true,
      );
      uncondEmbedSlot.set(priorOnly.expectedEmbedSlot);
    }

    if (draw) readout.expectedEmbedSlot.set(draw.ePred.subarray(zOff, zOff+dE));

    // Build trajectory & steering vectors in FP64 for `Q_3` basis construction.
    const trajectoryVectors: Float64Array[] = [
      Float64Array.from(readout.expectedEmbedSlot),
      Float64Array.from(zTSlot),
    ];
    for (let sIdx = 0; trace && sIdx < trace.steps.length; sIdx += 1) {
      const st = trace.steps[sIdx]!;
      if (sIdx === stepIndex) continue;
      const vecZ = new Float64Array(dE);
      const vecE = new Float64Array(dE);
      for (let j = 0; j < dE; j += 1) {
        vecZ[j] = st.zT[zOff + j]!;
        vecE[j] = st.eC[zOff + j]!;
      }
      trajectoryVectors.push(vecZ, vecE);
    }

    const rayU = new Float64Array(dE);
    const rayV = new Float64Array(dE);
    const invAlpha = alpha > 1e-6 ? 1.0 / alpha : 1.0;
    for (let j = 0; j < dE; j += 1) {
      rayU[j] = readout.expectedEmbedSlot[j]! - uncondEmbedSlot[j]!;
      rayV[j] = readout.expectedEmbedSlot[j]! - zTSlot[j]! * invAlpha;
    }
    const steeringVectors: Float64Array[] = [
      rayU,
      rayV,
      Float64Array.from(readout.expectedEmbedSlot),
      Float64Array.from(zTSlot),
    ];

    return {
      branch,
      weights,
      blockSize,
      slotIndex,
      stepIndex,
      gamma,
      alpha,
      sigma,
      stepNoiseStd,
      noiseShellLabel,
      outputPriorEnabled,
      terminalMapBypassed,
      zTAll,
      eFbAll,
      headLogitsAll,
      hiddenSlot,
      zTSlot,
      headLogitsSlot,
      rawPriorLogitsSlot: readout.rawPriorLogitsSlot,
      activePriorLogitsSlot: readout.activePriorLogitsSlot,
      posteriorLogitsSlot: readout.posteriorLogitsSlot,
      probsSlot: readout.probsSlot,
      expectedEmbedSlot: readout.expectedEmbedSlot,
      uncondEmbedSlot,
      argmaxTokenId: readout.argmaxTokenId,
      argmaxTokenText: safeTokenLabel(readout.argmaxTokenId),
      argmaxProb: readout.argmaxProb,
      entropyNats: readout.entropyNats,
      headLogitNorm: l2NormArray(headLogitsSlot),
      priorLogitNorm: outputPriorEnabled ? l2NormArray(readout.activePriorLogitsSlot) : 0.0,
      expectedEmbed16dNorm: l2NormArray(readout.expectedEmbedSlot),
      zt16dNorm: l2NormArray(zTSlot),
      trajectoryVectors,
      steeringVectors,
    };
  }

  // Fallback when session has no `lastModeATrace` yet: deterministic, strictly read-only
  // single-step continuous evaluation on the active weights & KV cache (ZERO session mutation).
  const blockSize = cfg.blockSize;
  const slotIndex = clamp(Math.trunc(opts.slotIndex ?? 0), 0, Math.max(0, blockSize - 1));
  const gammaMin = weights.gammaBounds[0];
  const gammaMax = weights.gammaBounds[1];
  const gamma = clamp(-1.25, gammaMin + 1.0, gammaMax - 1.0);
  const alpha = alphaFromGammaFp64(gamma);
  const sigma = sigmaFromGammaFp64(gamma);

  const prng = createSigmaPrng(
    deriveSigmaSeed(branch.crnSeed, 'SIGMA_VIEW2_LIVE_SNAPSHOT', weights.scale, branch.windowIndex),
  );
  const zTAll = new Float64Array(blockSize * dE);
  const zPrevSlot = new Float64Array(dE);
  const eFbAll = new Float32Array(blockSize * dE);

  const seedTokens = [64, 75, 176, 70, 68, 131, 101, 135];
  const gammaPrev = Math.min(gammaMax - 0.3, gamma + 2.2);
  const alphaPrev = alphaFromGammaFp64(gammaPrev);
  const sigmaPrev = sigmaFromGammaFp64(gammaPrev);

  for (let s = 0; s < blockSize; s += 1) {
    const tokId = seedTokens[s % seedTokens.length]! % V;
    const eBase = tokId * dE;
    const zBase = s * dE;
    for (let j = 0; j < dE; j += 1) {
      const eps = prng.nextGaussian();
      const anchor = weights.eTilde[eBase + j]!;
      zTAll[zBase + j] = alpha * anchor + sigma * eps;
      eFbAll[zBase + j] = Math.fround(0.42 * anchor);
      if (s === slotIndex) {
        zPrevSlot[j] = alphaPrev * anchor + sigmaPrev * (0.7 * eps + 0.714 * prng.nextGaussian());
      }
    }
  }

  const prefixLen = branch.kvCache.materializedLen;
  const l0 = assembleLayer0Continuous(zTAll, eFbAll, gamma, true, weights, {
    seqLen: blockSize,
    measureWeirDelta: false,
  });
  const posIds = new Int32Array(blockSize);
  for (let i = 0; i < blockSize; i += 1) {
    posIds[i] = prefixLen + i;
  }
  const mask = buildSigmaAttentionMask({
    kind: 'M2',
    cachedPrefixLen: prefixLen,
    blockSize,
  });
  const bb = runBackboneForward({
    weights,
    inputHidden: l0.hCond,
    mask,
    positionIds: posIds,
    kvCache: prefixLen > 0 ? branch.kvCache : null,
  });
  const headLogitsAll = computeHeadLogitsFp32(bb.finalHidden, weights.diffusionHead, blockSize, d, V);
  const hiddenSlot = Float32Array.from(bb.finalHidden.subarray(slotIndex * d, (slotIndex + 1) * d));

  const zTSlot = new Float64Array(dE);
  const zOff = slotIndex * dE;
  for (let j = 0; j < dE; j += 1) {
    zTSlot[j] = zTAll[zOff + j]!;
  }
  const headLogitsSlot = new Float32Array(V);
  const hOff = slotIndex * V;
  for (let v = 0; v < V; v += 1) {
    headLogitsSlot[v] = headLogitsAll[hOff + v]!;
  }

  const readout = computeSlotPosteriorReadout(
    headLogitsSlot,
    zTSlot,
    weights.eTilde,
    alpha,
    sigma,
    V,
    dE,
    outputPriorEnabled,
  );

  // Compute an unconditional reference expectation for `'steering'` basis mode.
  const priorOnly = computeSlotPosteriorReadout(
    new Float32Array(V),
    zTSlot,
    weights.eTilde,
    alpha,
    sigma,
    V,
    dE,
    true,
  );
  const uncondEmbedSlot = Float64Array.from(priorOnly.expectedEmbedSlot);

  const rayU = new Float64Array(dE);
  const rayV = new Float64Array(dE);
  const invAlpha = alpha > 1e-6 ? 1.0 / alpha : 1.0;
  for (let j = 0; j < dE; j += 1) {
    rayU[j] = readout.expectedEmbedSlot[j]! - uncondEmbedSlot[j]!;
    rayV[j] = readout.expectedEmbedSlot[j]! - zTSlot[j]! * invAlpha;
  }

  return {
    branch,
    weights,
    blockSize,
    slotIndex,
    stepIndex: 0,
    gamma,
    alpha,
    sigma,
    stepNoiseStd: sigma,
    noiseShellLabel: 'VP state sigma_t * sqrt(3)',
    outputPriorEnabled,
    terminalMapBypassed,
    zTAll,
    eFbAll,
    headLogitsAll,
    hiddenSlot,
    zTSlot,
    headLogitsSlot,
    rawPriorLogitsSlot: readout.rawPriorLogitsSlot,
    activePriorLogitsSlot: readout.activePriorLogitsSlot,
    posteriorLogitsSlot: readout.posteriorLogitsSlot,
    probsSlot: readout.probsSlot,
    expectedEmbedSlot: readout.expectedEmbedSlot,
    uncondEmbedSlot,
    argmaxTokenId: readout.argmaxTokenId,
    argmaxTokenText: safeTokenLabel(readout.argmaxTokenId),
    argmaxProb: readout.argmaxProb,
    entropyNats: readout.entropyNats,
    headLogitNorm: l2NormArray(headLogitsSlot),
    priorLogitNorm: outputPriorEnabled ? l2NormArray(readout.activePriorLogitsSlot) : 0.0,
    expectedEmbed16dNorm: l2NormArray(readout.expectedEmbedSlot),
    zt16dNorm: l2NormArray(zTSlot),
    trajectoryVectors: [
      Float64Array.from(readout.expectedEmbedSlot),
      Float64Array.from(zTSlot),
      zPrevSlot,
    ],
    steeringVectors: [
      rayU,
      rayV,
      Float64Array.from(readout.expectedEmbedSlot),
      Float64Array.from(zTSlot),
    ],
  };
}

// ============================================================================
// SHARED STAGE ACCUMULATOR CONTEXT
// ============================================================================

interface StageBuildContext {
  readonly state: ResolvedRepresentationState;
  readonly opts: SigmaRepresentationSceneOptions;
  readonly unfoldT: number;
  readonly basis: SigmaProjectionBasis3D;
  readonly topKFocus: number;
  readonly progressiveAccum: SigmaProgressiveAccumResult;
  readonly a11Curve: readonly SigmaScalingCurvePoint[];
  readonly a11ScaleC: number;
  readonly a11Enabled: boolean;
  readonly projectedAnchors: readonly SigmaProjectedVectorReadout[];
  readonly projectedEc: SigmaProjectedVectorReadout;
  readonly projectedZt: SigmaProjectedVectorReadout;
  readonly dragPreview: SigmaDualPathDragPreviewResult | null;
  readonly a68Probe: SigmaA68PackingProbeResult | null;
  readonly a68Summary: SigmaRepresentationA68Summary | null;
  readonly atlasPacker: SigmaAtlasPacker;
  readonly solids: SigmaSolidBufferBuilder;
  readonly lines: SigmaLineBufferBuilder;
  readonly ribbons: SigmaRibbonBufferBuilder;
  readonly sheets: SigmaSheetBufferBuilder;
  readonly flow: SigmaFlatFlowBufferBuilder;
  readonly glass: GlassManifold[];
  readonly contacts: StudioFloor['contacts'][number][];
  readonly pickBoxes: PickBox[];
  readonly pickMetaByPartId: Record<string, SigmaPickBoxMeta>;
  readonly landmarks: LandmarkAnchor[];
  readonly calipers: DimensionCaliper[];
  readonly activeCellGrids: ActiveSheetCellGrid[];
  readonly boundPoints: Vec3[];
}

function addBoundBox(boundPoints: Vec3[], cx: number, cy: number, cz: number, ex: number, ey: number, ez: number): void {
  const hx = ex * 0.5;
  const hy = ey * 0.5;
  const hz = ez * 0.5;
  boundPoints.push([cx - hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz + hz]);
}

function registerPickBoxWithMeta(
  ctx: StageBuildContext,
  box: PickBox,
  meta: SigmaPickBoxMeta,
): void {
  ctx.pickBoxes.push(box);
  ctx.pickMetaByPartId[meta.partId] = meta;
}

function makeSheetCellGrid(
  frame: SheetFrame3D,
  cols: number,
  rows: number,
  values: Float32Array,
  format: 'signed' | 'prob',
  colDimLabel: string,
  rowDimLabel: string,
  colLabels?: readonly string[],
  rowLabels?: readonly string[],
  masked?: Uint8Array,
): ActiveSheetCellGrid {
  return {
    originWorld: frame.center,
    extent: frame.extent,
    axisU: frame.axisU,
    axisN: frame.axisN,
    cols,
    rows,
    values,
    format,
    colDimLabel,
    rowDimLabel,
    ...(colLabels !== undefined ? { colLabels } : {}),
    ...(rowLabels !== undefined ? { rowLabels } : {}),
    ...(masked !== undefined ? { masked } : {}),
  };
}

function pushDashedRing3D(
  lines: SigmaLineBufferBuilder,
  center: Vec3,
  axisU: Vec3,
  axisV: Vec3,
  radius: number,
  dashes = 36,
  cssWidth = 1.0,
  style = LINE_STYLE_GUIDE,
  alpha = 0.52,
): void {
  if (!Number.isFinite(radius) || radius <= 0) return;
  const count = Math.max(8, Math.trunc(dashes));
  const u = normalize3(axisU);
  const v = normalize3(axisV);
  const arcStep = (Math.PI * 2) / count;
  const dashArc = arcStep * 0.56;
  for (let i = 0; i < count; i += 1) {
    const t0 = i * arcStep;
    const t1 = t0 + dashArc;
    const a: Vec3 = [
      center[0] + radius * (Math.cos(t0) * u[0] + Math.sin(t0) * v[0]),
      center[1] + radius * (Math.cos(t0) * u[1] + Math.sin(t0) * v[1]),
      center[2] + radius * (Math.cos(t0) * u[2] + Math.sin(t0) * v[2]),
    ];
    const b: Vec3 = [
      center[0] + radius * (Math.cos(t1) * u[0] + Math.sin(t1) * v[0]),
      center[1] + radius * (Math.cos(t1) * u[1] + Math.sin(t1) * v[1]),
      center[2] + radius * (Math.cos(t1) * u[2] + Math.sin(t1) * v[2]),
    ];
    lines.pushSegment(a, b, cssWidth, style, alpha);
  }
}

// ============================================================================
// STAGE 1/3 — `readout` (EXPLODED NON-COLLAPSIBLE d -> V -> d_e HOURGLASS)
// ============================================================================

function buildReadoutStage(ctx: StageBuildContext): void {
  const {
    state,
    opts,
    basis,
    progressiveAccum,
    a11Curve,
    a11Enabled,
    a11ScaleC,
    atlasPacker,
    solids,
    lines,
    ribbons,
    sheets,
    flow,
    glass,
    landmarks,
    calipers,
    activeCellGrids,
    boundPoints,
  } = ctx;
  const { weights } = state;
  const d = weights.config.hiddenSize;
  const V = weights.config.vocabSize;
  const dE = weights.config.latentDim;
  const hovered = opts.hoveredPartId ?? null;

  // Drafting-table baseline frame (subtle slate outline on #F7F8FA)
  lines.pushDashedFrameXZ(-9.2, -2.55, 9.4, 2.55, 0.0, LINE_STYLE_GUIDE, 0.34, 0.28, 0.18, 0.85);
  addBoundBox(boundPoints, 0.1, 1.9, 0.0, 18.8, 4.1, 5.4);

  // -------------------------------------------------------------------------
  // PLINTH A: Final-layer normalized hidden state h^(N_L) [1 x d]
  // -------------------------------------------------------------------------
  const plinthACenter: Vec3 = [-7.35, 0.08, 0.0];
  const plinthAExt: Vec3 = [2.75, 0.16, 2.15];
  ctx.contacts.push([plinthACenter[0], plinthACenter[2], plinthAExt[0], plinthAExt[2]]);
  solids.push({
    cx: plinthACenter[0],
    cy: plinthACenter[1],
    cz: plinthACenter[2],
    ex: plinthAExt[0],
    ey: plinthAExt[1],
    ez: plinthAExt[2],
    cellFamily: CELL_NEUTRAL,
    bayId: 0,
    highlight: hovered === 'repr_plinth_a_hidden' ? 1 : 0,
  });
  lines.pushBoxFrame(plinthACenter, plinthAExt, 1.0, LINE_STYLE_NEUTRAL, 0.55);

  const hiddenSlice = atlasPacker.packScalarGrid(
    'readout_hidden_h',
    d,
    1,
    state.hiddenSlot,
    null,
    0,
    { slotIndex: state.slotIndex, layerIndex: weights.config.numHiddenLayers },
  );
  const hiddenFrame = makeSheetFrame3D(
    [-7.35, 0.22, 0.0],
    [2.35, 0.06, 0.62],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: hiddenFrame,
    gridCols: d,
    gridRows: 1,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_ACTIVATION,
    highlight: hovered === 'repr_plinth_a_hidden' ? SHEET_HL_ACTIVE : SHEET_HL_OPERAND_A,
    slice: hiddenSlice,
  });

  const hiddenNorm = l2NormArray(state.hiddenSlot);
  const hiddenColLabels = Array.from({ length: d }, (_, i) => `d${i}`);
  const hiddenCellGrid = makeSheetCellGrid(
    hiddenFrame,
    d,
    1,
    state.hiddenSlot,
    'signed',
    `d = ${d}`,
    `slot ${state.slotIndex}`,
    hiddenColLabels,
    [`h^(L${weights.config.numHiddenLayers})`],
  );
  activeCellGrids.push(hiddenCellGrid);

  const hiddenPickFields = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'readout_head',
    partId: 'repr_plinth_a_hidden',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    gridCols: d,
    gridRows: 1,
    tensorKey: 'h_final_norm',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(ctx, packSigmaPickBoxFromFrame(hiddenFrame, hiddenPickFields), {
    partId: 'repr_plinth_a_hidden',
    viewId: 'representation',
    role: 'readout_head',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: state.stepIndex,
    semanticTag: hiddenPickFields.semanticTag ?? 'view=representation;role=readout_head',
    title: `Plinth A: h^(N_L) [1 x ${d}]`,
    summary: `Final-layer RMSNorm hidden state entering untied diffusion_head P_z (${d} -> V=${V}).`,
    badge: `L${weights.config.numHiddenLayers} FP32`,
    metrics: [
      { label: 'Shape', value: `[1 x ${d}] (${state.branch.modelScale.toUpperCase()})` },
      { label: '||h^(N_L)||_2', value: formatSigmaFixed(hiddenNorm, 4) },
      { label: 'Projection', value: `P_z: [${V} x ${d}] (bias-free)` },
    ],
    cellGrid: hiddenCellGrid,
  });

  // Flow arrow Plinth A -> Plinth B (`h P_z^T`)
  ribbons.push({
    cx: -5.52,
    cy: 0.24,
    cz: -0.78,
    ex: 0.72,
    ey: 0.08,
    ez: 0.22,
    kind: RIBBON_KIND_ARROW_POS_X,
    colorId: RIBBON_COLOR_PERIWINKLE,
    alpha: 0.44,
  });

  // -------------------------------------------------------------------------
  // PLINTH B: `diffusion_head` logits + Default-ON FP32 `Op-LogitPost` (A-13)
  // -------------------------------------------------------------------------
  const plinthBCenter: Vec3 = [-3.4, 0.08, 0.0];
  const plinthBExt: Vec3 = [3.2, 0.16, 3.85];
  ctx.contacts.push([plinthBCenter[0], plinthBCenter[2], plinthBExt[0], plinthBExt[2]]);
  solids.push({
    cx: plinthBCenter[0],
    cy: plinthBCenter[1],
    cz: plinthBCenter[2],
    ex: plinthBExt[0],
    ey: plinthBExt[1],
    ez: plinthBExt[2],
    cellFamily: CELL_NEUTRAL,
    bayId: 1,
  });
  lines.pushBoxFrame(plinthBCenter, plinthBExt, 1.0, LINE_STYLE_NEUTRAL, 0.55);

  // Back plate (Z = -0.88): head logits h P_z^T reshaped as 16 x 16 (= 256)
  const headLogitsSlice = atlasPacker.packScalarGrid(
    'readout_head_logits',
    16,
    16,
    state.headLogitsSlot,
    null,
    0,
    { slotIndex: state.slotIndex },
  );
  const headFrame = makeSheetFrame3D(
    [-3.4, 0.22, -0.88],
    [2.65, 0.06, 1.48],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: headFrame,
    gridCols: 16,
    gridRows: 16,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_SCORES,
    highlight: hovered === 'repr_plinth_b_head_logits' ? SHEET_HL_ACTIVE : SHEET_HL_NORMAL,
    slice: headLogitsSlice,
  });

  const headPickFields = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'readout_head',
    partId: 'repr_plinth_b_head_logits',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    gridCols: 16,
    gridRows: 16,
    tensorKey: 'diffusion_head_logits',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  const headCellGrid = makeSheetCellGrid(
    headFrame,
    16,
    16,
    state.headLogitsSlot,
    'signed',
    'v mod 16',
    'floor(v/16)',
  );
  registerPickBoxWithMeta(ctx, packSigmaPickBoxFromFrame(headFrame, headPickFields), {
    partId: 'repr_plinth_b_head_logits',
    viewId: 'representation',
    role: 'readout_head',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: state.stepIndex,
    semanticTag: headPickFields.semanticTag ?? 'view=representation;role=readout_head',
    title: 'Plinth B1: diffusion_head Logits (h P_z^T)',
    summary: `Raw FP32 vocabulary logits before Op-LogitPost addition (V=${V} laid out as 16x16).`,
    badge: 'FP32 Head',
    metrics: [
      { label: '||h P_z^T||_2', value: formatSigmaFixed(state.headLogitNorm, 4) },
      { label: 'Argmax (post)', value: `"${state.argmaxTokenText}" (#${state.argmaxTokenId})` },
      { label: 'Vocab V', value: `${V}` },
    ],
    cellGrid: headCellGrid,
  });

  // Front plate (Z = +0.92): Default-ON FP32 Op-LogitPost matched-filter prior (alpha/sigma^2) z_t E_tilde^T
  // When `disableOutputPrior === true`, mask all cells with binary G = 1.0 -> crisp drafting hatch + dimmed bypass!
  const priorMaskBits = state.outputPriorEnabled ? null : new Uint8Array(V); // all 0 -> G = 1.0 hatched
  const priorSlice = atlasPacker.packScalarGrid(
    'readout_prior_logits',
    16,
    16,
    state.outputPriorEnabled ? state.rawPriorLogitsSlot : new Float32Array(V),
    priorMaskBits,
    0,
    { slotIndex: state.slotIndex, isMaskedSheet: false },
  );
  const priorFrame = makeSheetFrame3D(
    [-3.4, 0.22, 0.92],
    [2.65, 0.06, 1.48],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: priorFrame,
    gridCols: 16,
    gridRows: 16,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_NORM,
    highlight:
      hovered === 'repr_plinth_b_logit_post'
        ? SHEET_HL_ACTIVE
        : state.outputPriorEnabled
          ? SHEET_HL_BF16_GOLD
          : SHEET_HL_DIMMED,
    slice: priorSlice,
  });

  if (state.outputPriorEnabled) {
    lines.pushBoxFrameXZ(-4.78, 0.14, -2.02, 1.7, 0.26, 1.3, LINE_STYLE_BF16_GOLD, 0.78);
    // Combiner rails merging head + Op-LogitPost upstream of MAP shutter
    lines.pushSegment([-2.04, 0.28, -0.88], [-1.35, 0.28, 0.0], 1.5, LINE_STYLE_ACTIVE, 0.78);
    lines.pushSegment([-2.04, 0.28, 0.92], [-1.35, 0.28, 0.0], 1.5, LINE_STYLE_BF16_GOLD, 0.84);
  } else {
    lines.pushDashedFrameXZ(-4.78, 0.14, -2.02, 1.7, 0.26, LINE_STYLE_GUIDE, 0.55, 0.18, 0.12, 1.0);
    // Only head logits flow forward when prior is disabled
    lines.pushSegment([-2.04, 0.28, -0.88], [-1.35, 0.28, 0.0], 1.5, LINE_STYLE_ACTIVE, 0.78);
    lines.pushDashedSegment([-2.04, 0.28, 0.92], [-1.35, 0.28, 0.0], 0.14, 0.12, 0.9, LINE_STYLE_GUIDE, 0.42);
  }

  const priorGain = state.alpha / Math.max(1e-12, state.sigma * state.sigma);
  const rawPriorNorm = l2NormArray(state.rawPriorLogitsSlot);
  const priorCellGrid = makeSheetCellGrid(
    priorFrame,
    16,
    16,
    state.outputPriorEnabled ? state.rawPriorLogitsSlot : new Float32Array(V),
    'signed',
    'v mod 16',
    'floor(v/16)',
    undefined,
    undefined,
    state.outputPriorEnabled ? undefined : new Uint8Array(V).fill(1),
  );
  const priorPickFields = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'logit_post',
    partId: 'repr_plinth_b_logit_post',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    gridCols: 16,
    gridRows: 16,
    tensorKey: 'op_logit_post_prior',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
    extraTags: { priorOn: state.outputPriorEnabled },
  });
  registerPickBoxWithMeta(ctx, packSigmaPickBoxFromFrame(priorFrame, priorPickFields), {
    partId: 'repr_plinth_b_logit_post',
    viewId: 'representation',
    role: 'logit_post',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: state.stepIndex,
    semanticTag: priorPickFields.semanticTag ?? 'view=representation;role=logit_post',
    title: state.outputPriorEnabled
      ? 'Plinth B2: Op-LogitPost Prior ON (FP32)'
      : 'Plinth B2: Op-LogitPost Prior DISABLED (Bypassed)',
    summary: state.outputPriorEnabled
      ? 'Active FP32 Gaussian matched filter (alpha/sigma^2) z_t E_tilde^T added upstream of terminal MAP argmax.'
      : 'replaid_disable_output_prior=true: matched-filter prior bypassed; readout uses raw diffusion_head logits only.',
    badge: state.outputPriorEnabled ? 'S5 Default ON' : 'S5 Ablated OFF',
    metrics: [
      { label: 'Status', value: state.outputPriorEnabled ? 'ON (Upstream of argmax)' : 'OFF (Bypassed)' },
      { label: 'Gain alpha/sigma^2', value: formatSigmaFixed(priorGain, 3) },
      { label: 'Active ||prior||_2', value: formatSigmaFixed(state.priorLogitNorm, 4) },
      { label: 'Matched-Filter ||raw||_2', value: formatSigmaFixed(rawPriorNorm, 4) },
    ],
    cellGrid: priorCellGrid,
  });

  // -------------------------------------------------------------------------
  // TERMINAL MAP BYPASS SHUTTER (`X = -0.82`)
  // -------------------------------------------------------------------------
  const shutterX = -0.82;
  // Architectural twin gate pillars
  solids.push({
    cx: shutterX,
    cy: 1.05,
    cz: -1.65,
    ex: 0.14,
    ey: 2.1,
    ez: 0.14,
    cellFamily: CELL_EMBED_SLATE,
    bayId: 2,
    highlight: hovered === 'repr_terminal_map_shutter' ? 1 : 0,
  });
  solids.push({
    cx: shutterX,
    cy: 1.05,
    cz: 1.65,
    ex: 0.14,
    ey: 2.1,
    ez: 0.14,
    cellFamily: CELL_EMBED_SLATE,
    bayId: 2,
    highlight: hovered === 'repr_terminal_map_shutter' ? 1 : 0,
  });
  // Overhead lintel beam
  solids.push({
    cx: shutterX,
    cy: 2.12,
    cz: 0.0,
    ex: 0.18,
    ey: 0.12,
    ez: 3.44,
    cellFamily: state.terminalMapBypassed ? CELL_SSM_CYAN : CELL_MOE_AMBER,
    bayId: 2,
    highlight: hovered === 'repr_terminal_map_shutter' ? 1 : 0,
  });

  // Translucent shutter louver: lowered when Paper-Optimal MAP Bypass is active, raised when HF Eager
  const louverY = state.terminalMapBypassed ? 0.96 : 1.72;
  const louverH = state.terminalMapBypassed ? 1.62 : 0.56;
  const louverColor = state.terminalMapBypassed
    ? withSigmaAlpha(SIGMA_COLORS.tealPrunedLive, 0.24)
    : withSigmaAlpha(SIGMA_COLORS.violetQuarantine, 0.18);
  flow.pushBoxSurface3D([shutterX, louverY, 0.0], [0.1, louverH, 3.12], louverColor, 4);
  lines.pushBoxFrame([shutterX, louverY, 0.0], [0.11, louverH, 3.12], 1.1, LINE_STYLE_NEUTRAL, 0.6);

  if (state.terminalMapBypassed) {
    // Upper bypass arch routing terminal logits directly to discrete argmax without softmax@E + U
    const bypassArch: Vec3[] = [
      [-1.35, 0.3, 0.0],
      [-1.35, 2.38, 0.0],
      [0.12, 2.38, 0.0],
      [0.12, 0.34, 0.0],
    ];
    lines.pushPolyline3D(bypassArch, 1.6, LINE_STYLE_BF16_GOLD, 0.85);
    flow.pushRibbonStrip3D(
      bypassArch,
      0.045,
      [0, 0, 1],
      withSigmaAlpha(SIGMA_COLORS.tealPrunedLive, 0.72),
      true,
      5,
    );
  } else {
    // Open bridge arrow through the raised shutter for HF Eager
    ribbons.push({
      cx: shutterX,
      cy: 0.26,
      cz: 0.0,
      ex: 0.92,
      ey: 0.08,
      ez: 0.24,
      kind: RIBBON_KIND_ARROW_POS_X,
      colorId: RIBBON_COLOR_AMBER,
      alpha: 0.48,
    });
  }

  const shutterLabel = state.terminalMapBypassed
    ? 'Paper-Optimal MAP Bypass'
    : 'HF Eager (computes & discards softmax@E + U)';
  const shutterPickFields = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'map_shutter',
    partId: 'repr_terminal_map_shutter',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tensorKey: 'terminal_map_shutter',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
    extraTags: { bypassed: state.terminalMapBypassed },
  });
  registerPickBoxWithMeta(
    ctx,
    packSigmaPickBoxFromAabb(shutterX, 1.1, 0.0, 0.45, 2.25, 3.45, shutterPickFields),
    {
      partId: 'repr_terminal_map_shutter',
      viewId: 'representation',
      role: 'map_shutter',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      tokenIndex: state.argmaxTokenId,
      stepIndex: state.stepIndex,
      semanticTag: shutterPickFields.semanticTag ?? 'view=representation;role=map_shutter',
      title: `Terminal MAP Shutter: ${shutterLabel}`,
      summary: state.terminalMapBypassed
        ? 'Paper-Optimal policy takes argmax directly on posterior logits (after Op-LogitPost) at terminal step, skipping softmax, p@E_tilde, and U-branch.'
        : 'HF Eager policy executes full softmax, p@E_tilde, and U-branch on the terminal step and immediately discards them after argmax.',
      badge: state.terminalMapBypassed ? 'S13 Paper Optimal' : 'S13 HF Eager',
      metrics: [
        { label: 'Policy Mode', value: shutterLabel },
        { label: 'Op-LogitPost', value: state.outputPriorEnabled ? 'Upstream ON' : 'Upstream OFF' },
        { label: 'MAP Argmax', value: `"${state.argmaxTokenText}" (#${state.argmaxTokenId})` },
      ],
    },
  );

  // -------------------------------------------------------------------------
  // PLINTH C: V = 256 Sparse Discrete Probability Spikes (`A-08`, ZERO bell curve!)
  // -------------------------------------------------------------------------
  const plinthCCenter: Vec3 = [2.25, 0.08, 0.0];
  const plinthCExt: Vec3 = [4.0, 0.16, 3.85];
  ctx.contacts.push([plinthCCenter[0], plinthCCenter[2], plinthCExt[0], plinthCExt[2]]);
  solids.push({
    cx: plinthCCenter[0],
    cy: plinthCCenter[1],
    cz: plinthCCenter[2],
    ex: plinthCExt[0],
    ey: plinthCExt[1],
    ez: plinthCExt[2],
    cellFamily: CELL_NEUTRAL,
    bayId: 3,
  });
  lines.pushBoxFrame(plinthCCenter, plinthCExt, 1.0, LINE_STYLE_NEUTRAL, 0.55);

  const probsSlice = atlasPacker.packScalarGrid(
    'readout_probs_grid',
    16,
    16,
    state.probsSlot,
    null,
    1,
    { slotIndex: state.slotIndex, fixedScale: 1.0 / Math.max(0.05, state.argmaxProb) },
  );
  const probsFrame = makeSheetFrame3D(
    [2.25, 0.2, 0.0],
    [3.4, 0.05, 3.4],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: probsFrame,
    gridCols: 16,
    gridRows: 16,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_SOFTMAX,
    highlight: SHEET_HL_NORMAL,
    slice: probsSlice,
  });

  // Identify Top-K highlighted spikes (`K <= 12`) from deterministic descending probability order
  const topSpikeByToken = new Map<number, { readonly rank: number; readonly prob: number }>();
  const sortedVocab = Array.from({ length: V }, (_, v) => v).sort((a, b) => {
    const diff = state.probsSlot[b]! - state.probsSlot[a]!;
    return diff !== 0 ? diff : a - b;
  });
  const spikeCap = Math.min(ctx.topKFocus, V);
  for (let rank = 0; rank < spikeCap; rank += 1) {
    const tokId = sortedVocab[rank]!;
    topSpikeByToken.set(tokId, { rank: rank + 1, prob: state.probsSlot[tokId]! });
  }

  const maxSpikeHeight = 2.05;
  const probScale = maxSpikeHeight / Math.max(0.08, state.argmaxProb);
  const [spanX, , spanZ] = probsFrame.extent;
  const spikeBaseY = 0.23;

  // Render ALL 256 discrete vocabulary probabilities as crisp discrete vertical needles/bars (ZERO smooth curve!)
  for (let v = 0; v < V; v += 1) {
    const col = v & 15;
    const row = v >> 4;
    const sx = probsFrame.center[0] + (col - 7.5) * spanX / 16;
    const sz = probsFrame.center[2] + (row - 7.5) * spanZ / 16;
    const p = state.probsSlot[v]!;
    const h = Math.max(0.03, Math.min(maxSpikeHeight, p * probScale));
    const topInfo = topSpikeByToken.get(v);

    if (topInfo !== undefined) {
      const partId = `repr_prob_spike_${v}`;
      const isArgmax = topInfo.rank === 1;
      const barW = isArgmax ? 0.14 : 0.105;
      solids.push({
        cx: sx,
        cy: spikeBaseY + h * 0.5,
        cz: sz,
        ex: barW,
        ey: h,
        ez: barW,
        cellFamily: isArgmax ? CELL_ACTIVATION_GREEN : CELL_WEIGHT_BLUE,
        bayId: 3,
        highlight: hovered === partId || isArgmax ? 1 : 0,
      });

      const tokText = safeTokenLabel(v);
      const spikeFields = encodeSigmaPickMetadata({
        viewId: 'representation',
        role: 'prob_spike',
        partId,
        slotIndex: state.slotIndex,
        streamBranch: 'C',
        tokenIndex: v,
        stepIndex: state.stepIndex,
        tensorKey: 'softmax_prob_spike',
        weightHash: weights.weightHash,
        trajectorySource: state.branch.trajectorySource,
        extraTags: { rank: topInfo.rank },
      });
      registerPickBoxWithMeta(
        ctx,
        packSigmaPickBoxFromAabb(sx, spikeBaseY + h * 0.5, sz, 0.18, Math.max(0.18, h), 0.18, spikeFields),
        {
          partId,
          viewId: 'representation',
          role: 'prob_spike',
          layerIndex: weights.config.numHiddenLayers,
          slotIndex: state.slotIndex,
          streamBranch: 'C',
          tokenIndex: v,
          stepIndex: state.stepIndex,
          semanticTag: spikeFields.semanticTag ?? 'view=representation;role=prob_spike',
          title: `Token #${v} "${tokText}" (Rank ${topInfo.rank})`,
          summary: `Discrete vocabulary probability spike p_${v} from softmax(head + Op-LogitPost) over V=${V}.`,
          badge: isArgmax ? 'Top-1 Argmax' : `Top-${topInfo.rank} Spike`,
          metrics: [
            { label: 'p_v', value: formatSigmaFixed(p, 5) },
            { label: 'Head Logit', value: formatSigmaSigned(state.headLogitsSlot[v]!, 3) },
            {
              label: 'Prior Logit',
              value: state.outputPriorEnabled
                ? formatSigmaSigned(state.activePriorLogitsSlot[v]!, 3)
                : '0.000 (OFF)',
            },
            { label: 'Posterior Logit', value: formatSigmaSigned(state.posteriorLogitsSlot[v]!, 3) },
          ],
        },
      );
    } else {
      // Discrete background needle stem for all remaining vocabulary indices
      lines.pushSegment(
        [sx, spikeBaseY, sz],
        [sx, spikeBaseY + h, sz],
        0.9,
        LINE_STYLE_GUIDE,
        0.46,
      );
    }
  }

  // Flow arrow Plinth C -> Plinth D (`p @ E_tilde`)
  ribbons.push({
    cx: 4.62,
    cy: 0.26,
    cz: 0.0,
    ex: 0.68,
    ey: 0.08,
    ez: 0.24,
    kind: RIBBON_KIND_ARROW_POS_X,
    colorId: RIBBON_COLOR_EMERALD,
    alpha: 0.52,
  });

  // -------------------------------------------------------------------------
  // PLINTH D: `e_c = p @ E_tilde in conv(S^15) subset B^16`, `A-12`/`A-09` & `A-11`
  // -------------------------------------------------------------------------
  const plinthDCenter: Vec3 = [6.9, 0.08, 0.0];
  const plinthDExt: Vec3 = [3.85, 0.16, 4.1];
  ctx.contacts.push([plinthDCenter[0], plinthDCenter[2], plinthDExt[0], plinthDExt[2]]);
  solids.push({
    cx: plinthDCenter[0],
    cy: plinthDCenter[1],
    cz: plinthDCenter[2],
    ex: plinthDExt[0],
    ey: plinthDExt[1],
    ez: plinthDExt[2],
    cellFamily: CELL_NEUTRAL,
    bayId: 4,
  });
  lines.pushBoxFrame(plinthDCenter, plinthDExt, 1.0, LINE_STYLE_NEUTRAL, 0.55);

  // Front strip on Plinth D: 1 x 16 RG32F sheet for e_c
  const ecF32 = new Float32Array(dE);
  for (let j = 0; j < dE; j += 1) {
    ecF32[j] = state.expectedEmbedSlot[j]!;
  }
  const ecSlice = atlasPacker.packScalarGrid('readout_ec_vec', dE, 1, ecF32, null, 0, {
    slotIndex: state.slotIndex,
  });
  const ecStripFrame = makeSheetFrame3D(
    [6.9, 0.22, 1.52],
    [3.2, 0.06, 0.52],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: ecStripFrame,
    gridCols: dE,
    gridRows: 1,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_RESIDUAL,
    highlight: hovered === 'repr_plinth_d_ec_strip' ? SHEET_HL_ACTIVE : SHEET_HL_PATHWAY,
    slice: ecSlice,
  });
  const ecStripGrid = makeSheetCellGrid(
    ecStripFrame,
    dE,
    1,
    ecF32,
    'signed',
    'd_e = 16',
    'e_c',
    Array.from({ length: dE }, (_, j) => `e${j}`),
    ['e_c'],
  );
  activeCellGrids.push(ecStripGrid);

  const ecStripFields = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'sphere_ec',
    partId: 'repr_plinth_d_ec_strip',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    gridCols: dE,
    gridRows: 1,
    tensorKey: 'expected_embed_ec',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(ctx, packSigmaPickBoxFromFrame(ecStripFrame, ecStripFields), {
    partId: 'repr_plinth_d_ec_strip',
    viewId: 'representation',
    role: 'sphere_ec',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: state.argmaxTokenId,
    stepIndex: state.stepIndex,
    semanticTag: ecStripFields.semanticTag ?? 'view=representation;role=sphere_ec',
    title: 'Plinth D: e_c = p @ E_tilde [1 x 16]',
    summary: 'Unnormalized posterior expectation strictly inside convex hull conv(S^15) subset B^16.',
    badge: '||e_c||_2 <= 1',
    metrics: [
      { label: '||e_c||_2 (16D)', value: formatSigmaFixed(state.expectedEmbed16dNorm, 4) },
      { label: 'Entropy H(p)', value: `${formatSigmaFixed(state.entropyNats, 3)} nats` },
      { label: 'rho_3(e_c)', value: `${formatPct(ctx.projectedEc.retainedEnergyRho3)} (ref 18.75%)` },
    ],
    cellGrid: ecStripGrid,
  });

  // Pack compact A-11 norms comparison table into the 128x128 RG32F atlas (nonlinear vs linear ray norms)
  const a11NormGrid = new Float32Array(a11Curve.length * 2);
  for (let i = 0; i < a11Curve.length; i += 1) {
    a11NormGrid[i] = a11Curve[i]!.nonlinearNorm;
    a11NormGrid[a11Curve.length + i] = Math.min(3.5, a11Curve[i]!.linearRayNorm);
  }
  atlasPacker.packScalarGrid('readout_a11_norms', a11Curve.length, 2, a11NormGrid, null, 1, {
    slotIndex: state.slotIndex,
    fixedScale: 0.5,
  });

  // Mini unit-ball showcase floating above Plinth D
  const ballOrigin = READOUT_MINI_BALL_ORIGIN;
  const ballScale = READOUT_MINI_BALL_SCALE;
  glass.push({ kind: 'sphere', center: ballOrigin, radius: ballScale, tint: GLASS.ice,
    signal: ctx.projectedEc.retainedEnergyRho3, radial: 0.44, opacity: 0.26 });

  // `A-12` / `A-09` Un-Renormalized Progressive Top-K Accumulation polyline + dashed `+ m_tail` closure
  const accumPts: Vec3[] = [ballOrigin];
  for (let i = 0; i < progressiveAccum.steps.length; i += 1) {
    const step = progressiveAccum.steps[i]!;
    const p3 = projectTo3D(step.partialSum, basis);
    const wPt = toWorldOnSphere(ballOrigin, ballScale, p3);
    accumPts.push(wPt);
    solids.push({
      cx: wPt[0],
      cy: wPt[1],
      cz: wPt[2],
      ex: 0.08,
      ey: 0.08,
      ez: 0.08,
      cellFamily: CELL_WEIGHT_BLUE,
      bayId: 4,
      highlight: hovered === 'repr_a12_progressive_accum' ? 1 : 0,
    });
  }
  glass.push({ kind: 'tube', points: accumPts, radius: 0.025, tint: GLASS.sapphire,
    signal: ctx.projectedEc.retainedEnergyRho3, opacity: 0.96 });

  // Dashed exact residual tail closure vector `+ m_tail` from partial_topK -> exact e_c
  const lastPartialWorld = accumPts[accumPts.length - 1]!;
  const ecBallWorld = toWorldOnSphere(ballOrigin, ballScale, ctx.projectedEc.projected3D);
  lines.pushDashedSegment(lastPartialWorld, ecBallWorld, 0.09, 0.06, 1.5, LINE_STYLE_BF16_GOLD, 0.9);
  glass.push({ kind: 'tube', points: [lastPartialWorld, ecBallWorld], radius: 0.023, tint: GLASS.amber,
    arrow: true, signal: ctx.projectedEc.retainedEnergyRho3, opacity: 0.96 });

  // Exact final e_c marker inside the Plinth D unit ball
  solids.push({
    cx: ecBallWorld[0],
    cy: ecBallWorld[1],
    cz: ecBallWorld[2],
    ex: 0.14,
    ey: 0.14,
    ez: 0.14,
    cellFamily: CELL_ACTIVATION_GREEN,
    bayId: 4,
    highlight: 1,
  });

  const a12PickFields = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'a12_accum',
    partId: 'repr_a12_progressive_accum',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tensorKey: 'a12_progressive_accum',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
    extraTags: { topK: progressiveAccum.topK },
  });
  registerPickBoxWithMeta(
    ctx,
    packSigmaPickBoxFromAabb(
      ballOrigin[0],
      ballOrigin[1],
      ballOrigin[2],
      ballScale * 1.9,
      ballScale * 1.9,
      ballScale * 1.9,
      a12PickFields,
    ),
    {
      partId: 'repr_a12_progressive_accum',
      viewId: 'representation',
      role: 'a12_accum',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      tokenIndex: state.argmaxTokenId,
      stepIndex: state.stepIndex,
      semanticTag: a12PickFields.semanticTag ?? 'view=representation;role=a12_accum',
      title: `A-12 Progressive Top-${progressiveAccum.topK} + Tail Closure (+m_tail)`,
      summary:
        'Un-renormalized cumulative sum sum_{k<=K} p_(k) E_tilde_(k) closed by dashed residual tail vector +m_tail (Other mass) to exact e_c.',
      badge: `p_tail = ${formatSigmaFixed(progressiveAccum.tailProb, 3)}`,
      metrics: [
        { label: 'Top-K Mass', value: formatSigmaFixed(1.0 - progressiveAccum.tailProb, 4) },
        { label: 'Other p_tail', value: formatSigmaFixed(progressiveAccum.tailProb, 4) },
        { label: '||m_tail||_2', value: formatSigmaFixed(progressiveAccum.tailVectorNorm, 4) },
        { label: 'Closure Err', value: formatSmallScientific(progressiveAccum.closureError) },
      ],
    },
  );

  // Optional 1-click `A-11` Scaling-Homogeneity Nonlinearity Proof
  if (a11Enabled && a11Curve.length >= 2) {
    const nonlinearPts: Vec3[] = [];
    const linearPts: Vec3[] = [];
    let maxLinearNorm = 0.0;
    let maxNonlinearNorm = 0.0;
    let selectedPt = a11Curve[0]!;
    let bestCDiff = Infinity;

    for (let i = 0; i < a11Curve.length; i += 1) {
      const pt = a11Curve[i]!;
      const n3 = projectTo3D(pt.nonlinearEmbed, basis);
      const l3 = projectTo3D(pt.linearRayEmbed, basis);
      // Cap ray visualization length cleanly so the scene stays nicely framed while punching clearly outside R=1
      const l3Norm = Math.hypot(l3[0], l3[1], l3[2]);
      const cappedL3: Vec3 =
        l3Norm > 2.15
          ? [(l3[0] / l3Norm) * 2.15, (l3[1] / l3Norm) * 2.15, (l3[2] / l3Norm) * 2.15]
          : l3;
      nonlinearPts.push(toWorldOnSphere(ballOrigin, ballScale, n3));
      linearPts.push(toWorldOnSphere(ballOrigin, ballScale, cappedL3));

      if (pt.linearRayNorm > maxLinearNorm) maxLinearNorm = pt.linearRayNorm;
      if (pt.nonlinearNorm > maxNonlinearNorm) maxNonlinearNorm = pt.nonlinearNorm;
      const cDiff = Math.abs(pt.scaleC - a11ScaleC);
      if (cDiff < bestCDiff) {
        bestCDiff = cDiff;
        selectedPt = pt;
      }
    }

    // Curved nonlinear locus e_c(c) strictly inside B^16 (emerald ribbon + crisp polyline)
    glass.push({ kind: 'tube', points: nonlinearPts, radius: 0.038, tint: GLASS.teal,
      arrow: true, signal: ctx.projectedEc.retainedEnergyRho3, opacity: 0.96 });

    // Straight linear-collapse ray c * e_c(1) punching straight OUT of unit sphere boundary (oxide red)
    const rayStart = linearPts[0]!;
    const rayEnd = linearPts[linearPts.length - 1]!;
    lines.pushDashedSegment(rayStart, rayEnd, 0.11, 0.06, 1.8, LINE_STYLE_BF16_GOLD, 0.92);
    glass.push({ kind: 'tube', points: [rayStart, rayEnd], radius: 0.031, tint: GLASS.coral,
      arrow: true, signal: ctx.projectedEc.retainedEnergyRho3, opacity: 0.96 });

    // Puncture marker at exact unit-sphere exit (`||c * e_c(1)|| = 1`) and outer ray escape tip
    const rayDir = [
      rayEnd[0] - rayStart[0],
      rayEnd[1] - rayStart[1],
      rayEnd[2] - rayStart[2],
    ];
    const rayLen = Math.hypot(rayDir[0]!, rayDir[1]!, rayDir[2]!);
    if (rayLen > ballScale) {
      const exitFrac = ballScale / rayLen;
      const punctureWorld: Vec3 = [
        rayStart[0] + rayDir[0]! * exitFrac,
        rayStart[1] + rayDir[1]! * exitFrac,
        rayStart[2] + rayDir[2]! * exitFrac,
      ];
      lines.pushRing3D(punctureWorld, [1, 0, 0], [0, 1, 0], 0.12, 20, 1.5, LINE_STYLE_BF16_GOLD, 0.92);
    }
    solids.push({
      cx: rayEnd[0],
      cy: rayEnd[1],
      cz: rayEnd[2],
      ex: 0.14,
      ey: 0.14,
      ez: 0.14,
      cellFamily: CELL_MOE_AMBER,
      bayId: 4,
      highlight: 1,
    });
    boundPoints.push(rayEnd);

    const a11Fields = encodeSigmaPickMetadata({
      viewId: 'representation',
      role: 'a11_curve',
      partId: 'repr_a11_scaling_proof',
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      tensorKey: 'a11_scaling_homogeneity',
      weightHash: weights.weightHash,
      trajectorySource: state.branch.trajectorySource,
      extraTags: { scaleC: Number(formatSigmaFixed(selectedPt.scaleC, 2)) },
    });
    const midRay = lerpVec3(rayStart, rayEnd, 0.72);
    registerPickBoxWithMeta(
      ctx,
      packSigmaPickBoxFromAabb(midRay[0], midRay[1], midRay[2], 0.9, 0.9, 0.9, a11Fields),
      {
        partId: 'repr_a11_scaling_proof',
        viewId: 'representation',
        role: 'a11_curve',
        layerIndex: weights.config.numHiddenLayers,
        slotIndex: state.slotIndex,
        streamBranch: 'C',
        tokenIndex: state.argmaxTokenId,
        stepIndex: state.stepIndex,
        semanticTag: a11Fields.semanticTag ?? 'view=representation;role=a11_curve',
        title: 'A-11 Scaling-Homogeneity Nonlinearity Proof',
        summary:
          'Curved locus e_c(c) = softmax(c*head + prior) @ E_tilde remains strictly trapped inside B^16 (||e_c(c)|| <= 1), while linear ray c*e_c(1) punches straight out of the unit sphere.',
        badge: 'Non-Collapsible d->V->d_e',
        metrics: [
          { label: `||e_c(c=${formatSigmaFixed(selectedPt.scaleC, 2)})||_2`, value: formatSigmaFixed(selectedPt.nonlinearNorm, 4) },
          { label: 'Max ||e_c(c)||_2', value: `${formatSigmaFixed(maxNonlinearNorm, 4)} (<= 1.0)` },
          { label: 'Max ||c*e_c(1)||_2', value: `${formatSigmaFixed(maxLinearNorm, 3)} (> 1 escape)` },
          { label: 'Deviation ||e_c - c*e_1||', value: formatSigmaFixed(selectedPt.deviationNorm, 4) },
        ],
      },
    );
  }

  // Stage 1 Landmarks (<= 8, clean spacing across X/Y/Z)
  landmarks.push(
    {
      id: 'repr_lm_plinth_a',
      label: `Plinth A: h^(N_L) [1x${d}]`,
      sublabel: `||h||=${formatSigmaFixed(hiddenNorm, 2)} · L${weights.config.numHiddenLayers}`,
      world: [-7.35, 0.35, -1.25],
      partId: 'repr_plinth_a_hidden',
      tone: 'default',
      align: 'top',
      tier: 'primary',
    },
    {
      id: 'repr_lm_plinth_b',
      label: 'Plinth B: Head + Op-LogitPost',
      sublabel: state.outputPriorEnabled
        ? `Prior ON · ||prior||=${formatSigmaFixed(state.priorLogitNorm, 2)}`
        : 'Prior OFF (Head Only)',
      world: [-3.4, 0.28, -1.78],
      partId: 'repr_plinth_b_logit_post',
      tone: state.outputPriorEnabled ? 'gold' : 'muted',
      align: 'top',
      tier: 'primary',
    },
    {
      id: 'repr_lm_shutter',
      label: state.terminalMapBypassed ? 'Paper-Optimal MAP Bypass' : 'HF Eager Readout',
      sublabel: state.terminalMapBypassed
        ? 'Skips softmax@E + U at terminal argmax'
        : 'Computes & discards softmax@E + U',
      world: [shutterX, 2.38, 0.0],
      partId: 'repr_terminal_map_shutter',
      tone: state.terminalMapBypassed ? 'cyan' : 'gold',
      align: 'top',
      tier: 'primary',
    },
    {
      id: 'repr_lm_plinth_c',
      label: `Plinth C: V=${V} Sparse Spikes`,
      sublabel: `top-1 "${state.argmaxTokenText}" p=${formatSigmaFixed(state.argmaxProb, 3)}`,
      world: [2.25, 2.35, -1.75],
      partId: `repr_prob_spike_${state.argmaxTokenId}`,
      tone: 'default',
      align: 'top',
      tier: 'primary',
    },
    {
      id: 'repr_lm_plinth_d',
      label: 'Plinth D: e_c in conv(S^15)',
      sublabel: `||e_c||_2=${formatSigmaFixed(state.expectedEmbed16dNorm, 3)} <= 1`,
      world: [6.9, 3.25, -0.35],
      partId: 'repr_plinth_d_ec_strip',
      tone: 'cyan',
      align: 'top',
      tier: 'primary',
    },
    {
      id: 'repr_lm_a12',
      label: `A-12 Top-${progressiveAccum.topK} + m_tail`,
      sublabel: `Other p_tail=${formatSigmaFixed(progressiveAccum.tailProb, 3)}`,
      world: [7.8, 0.55, 1.85],
      partId: 'repr_a12_progressive_accum',
      tone: 'default',
      align: 'right',
      tier: 'detail',
    },
  );
  if (a11Enabled) {
    landmarks.push({
      id: 'repr_lm_a11',
      label: 'A-11 Nonlinear Locus vs Ray',
      sublabel: 'e_c(c) trapped in B^16 vs ray > 1',
      world: [8.45, 2.55, -1.75],
      partId: 'repr_a11_scaling_proof',
      tone: 'gold',
      tier: 'primary',
    });
  }

  calipers.push(
    {
      id: 'repr_cal_hourglass_dv',
      aWorld: [-7.35, 0.1, -2.35],
      bWorld: [2.25, 0.1, -2.35],
      label: `d=${d} -> V=${V} (Non-Collapsible)`,
      partIds: ['repr_plinth_a_hidden', 'repr_plinth_b_head_logits'],
    },
    {
      id: 'repr_cal_hourglass_vde',
      aWorld: [2.25, 0.1, 2.35],
      bWorld: [6.9, 0.1, 2.35],
      label: `V=${V} -> d_e=${dE} (e_c = p E_tilde)`,
      partIds: ['repr_plinth_d_ec_strip'],
    },
  );
}

// ============================================================================
// STAGE 2/3 — `unfold` (LIVE A-05 1x16 TENSOR-TO-GEOMETRY MORPH)
// ============================================================================

function buildUnfoldStage(ctx: StageBuildContext): void {
  const {
    state,
    opts,
    unfoldT,
    basis,
    projectedEc,
    projectedZt,
    atlasPacker,
    solids,
    lines,
    sheets,
    flow,
    glass,
    landmarks,
    calipers,
    activeCellGrids,
    boundPoints,
  } = ctx;
  const { weights } = state;
  const dE = weights.config.latentDim;
  const hovered = opts.hoveredPartId ?? null;
  const ease = unfoldT * unfoldT * (3.0 - 2.0 * unfoldT);

  // Clean drafting-table floor frame
  lines.pushDashedFrameXZ(-7.2, -2.8, 5.8, 3.6, 0.0, LINE_STYLE_GUIDE, 0.34, 0.28, 0.18, 0.85);
  addBoundBox(boundPoints, -0.7, 2.1, 0.4, 13.4, 4.6, 6.8);

  // -------------------------------------------------------------------------
  // LEFT DOCK: Crisp 1 x 16 RG32F Flat Tensor Strips (`e_c` and `z_t`) + `Q_3^T`
  // -------------------------------------------------------------------------
  const stripCenterX = -4.2;
  const stripLenX = 4.4;
  const ecF32 = new Float32Array(dE);
  const ztF32 = new Float32Array(dE);
  for (let j = 0; j < dE; j += 1) {
    ecF32[j] = state.expectedEmbedSlot[j]!;
    ztF32[j] = state.zTSlot[j]!;
  }

  // Elevated strip deck
  solids.push({
    cx: stripCenterX,
    cy: 0.08,
    cz: 0.0,
    ex: stripLenX + 0.5,
    ey: 0.16,
    ez: 3.1,
    cellFamily: CELL_NEUTRAL,
    bayId: 0,
  });
  lines.pushBoxFrame([stripCenterX, 0.08, 0.0], [stripLenX + 0.5, 0.16, 3.1], 1.0, LINE_STYLE_NEUTRAL, 0.52);

  const dimLabels = Array.from({ length: dE }, (_, j) => `d${j}`);

  // `e_c` [1 x 16] flat tensor strip
  const ecStripSlice = atlasPacker.packScalarGrid('unfold_ec_strip', dE, 1, ecF32, null, 0, {
    slotIndex: state.slotIndex,
  });
  const ecStripFrame = makeSheetFrame3D(
    [stripCenterX, 0.22, -0.78],
    [stripLenX, 0.06, 0.62],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: ecStripFrame,
    gridCols: dE,
    gridRows: 1,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_RESIDUAL,
    highlight: hovered === 'repr_unfold_ec_strip' ? SHEET_HL_ACTIVE : SHEET_HL_PATHWAY,
    slice: ecStripSlice,
  });
  const ecGrid = makeSheetCellGrid(
    ecStripFrame,
    dE,
    1,
    ecF32,
    'signed',
    'd_e = 16',
    'e_c',
    dimLabels,
    ['e_c'],
  );
  activeCellGrids.push(ecGrid);

  const ecStripPick = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'unfold_vector',
    partId: 'repr_unfold_ec_strip',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    gridCols: dE,
    gridRows: 1,
    tensorKey: 'unfold_ec_1x16',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(ctx, packSigmaPickBoxFromFrame(ecStripFrame, ecStripPick), {
    partId: 'repr_unfold_ec_strip',
    viewId: 'representation',
    role: 'unfold_vector',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: state.argmaxTokenId,
    stepIndex: state.stepIndex,
    semanticTag: ecStripPick.semanticTag ?? 'view=representation;role=unfold_vector',
    title: 'e_c [1 x 16] Flat Tensor Strip',
    summary: `Unfolding 16 coordinates of e_c via FP64 Q_3^T (unfoldT = ${formatSigmaFixed(unfoldT, 2)}).`,
    badge: `rho_3 = ${formatPct(projectedEc.retainedEnergyRho3)}`,
    metrics: [
      { label: '||e_c||_2 (16D)', value: formatSigmaFixed(projectedEc.exact16dNorm, 4) },
      { label: '||Q_3^T e_c||_2 (3D)', value: formatSigmaFixed(projectedEc.projected3dNorm, 4) },
      { label: 'Live rho_3(e_c)', value: `${formatPct(projectedEc.retainedEnergyRho3)} vs 18.75% ref` },
    ],
    cellGrid: ecGrid,
  });

  // `z_t` [1 x 16] flat tensor strip
  const ztStripSlice = atlasPacker.packScalarGrid('unfold_zt_strip', dE, 1, ztF32, null, 0, {
    slotIndex: state.slotIndex,
  });
  const ztStripFrame = makeSheetFrame3D(
    [stripCenterX, 0.22, 0.78],
    [stripLenX, 0.06, 0.62],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: ztStripFrame,
    gridCols: dE,
    gridRows: 1,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_SCORES,
    highlight: hovered === 'repr_unfold_zt_strip' ? SHEET_HL_ACTIVE : SHEET_HL_OPERAND_B,
    slice: ztStripSlice,
  });
  const ztGrid = makeSheetCellGrid(
    ztStripFrame,
    dE,
    1,
    ztF32,
    'signed',
    'd_e = 16',
    'z_t',
    dimLabels,
    ['z_t'],
  );
  activeCellGrids.push(ztGrid);

  const ztStripPick = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'unfold_vector',
    partId: 'repr_unfold_zt_strip',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    gridCols: dE,
    gridRows: 1,
    tensorKey: 'unfold_zt_1x16',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(ctx, packSigmaPickBoxFromFrame(ztStripFrame, ztStripPick), {
    partId: 'repr_unfold_zt_strip',
    viewId: 'representation',
    role: 'unfold_vector',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: state.stepIndex,
    semanticTag: ztStripPick.semanticTag ?? 'view=representation;role=unfold_vector',
    title: 'z_t [1 x 16] Noisy Ambient Tensor Strip',
    summary: `Unfolding 16 ambient coordinates of z_t via FP64 Q_3^T (unfoldT = ${formatSigmaFixed(unfoldT, 2)}).`,
    badge: `rho_3 = ${formatPct(projectedZt.retainedEnergyRho3)}`,
    metrics: [
      { label: '||z_t||_2 (16D)', value: formatSigmaFixed(projectedZt.exact16dNorm, 4) },
      { label: '||Q_3^T z_t||_2 (3D)', value: formatSigmaFixed(projectedZt.projected3dNorm, 4) },
      { label: 'Live rho_3(z_t)', value: `${formatPct(projectedZt.retainedEnergyRho3)} vs 18.75% ref` },
    ],
    cellGrid: ztGrid,
  });

  // `FP64 Q_3^T` [3 x 16] orthonormal projection matrix plate below strips
  const q3Mat = new Float32Array(3 * dE);
  for (let j = 0; j < dE; j += 1) {
    q3Mat[j] = basis.q1[j]!;
    q3Mat[dE + j] = basis.q2[j]!;
    q3Mat[2 * dE + j] = basis.q3[j]!;
  }
  const q3Slice = atlasPacker.packScalarGrid('unfold_q3_matrix', dE, 3, q3Mat, null, 0, {
    slotIndex: state.slotIndex,
  });
  const q3Frame = makeSheetFrame3D(
    [stripCenterX, 0.14, 2.48],
    [stripLenX, 0.05, 0.96],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: q3Frame,
    gridCols: dE,
    gridRows: 3,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_WEIGHT,
    highlight: hovered === 'repr_unfold_q3_matrix' ? SHEET_HL_ACTIVE : SHEET_HL_NORMAL,
    slice: q3Slice,
  });
  const q3Pick = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'unfold_vector',
    partId: 'repr_unfold_q3_matrix',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    gridCols: dE,
    gridRows: 3,
    tensorKey: 'fp64_q3_basis',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
    extraTags: { basisMode: basis.mode, locked: basis.locked },
  });
  registerPickBoxWithMeta(ctx, packSigmaPickBoxFromFrame(q3Frame, q3Pick), {
    partId: 'repr_unfold_q3_matrix',
    viewId: 'representation',
    role: 'unfold_vector',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: state.stepIndex,
    semanticTag: q3Pick.semanticTag ?? 'view=representation;role=unfold_vector',
    title: `FP64 Orthonormal Basis Q_3^T [3 x ${dE}] (${formatBasisModeLabel(basis.mode)})`,
    summary:
      'Linear orthonormal FP64 projection matrix Q_3^T Q_3 = I_3 mapping R^16 -> R^3 with zero radial S^2 re-normalization.',
    badge: basis.locked ? 'Locked Q_3' : formatBasisModeLabel(basis.mode),
    metrics: [
      { label: 'Basis Mode', value: formatBasisModeLabel(basis.mode) },
      { label: 'Input Rank', value: `${basis.inputRank} / 3 (completed to 3)` },
      { label: 'Isotropic Ref', value: `3/16 = ${formatPct(ISOTROPIC_RHO3_REF, 2)}` },
      { label: 'RMS Radius Ref', value: formatSigmaFixed(RMS_PROJECTED_RADIUS_16D, 4) },
    ],
  });

  // -------------------------------------------------------------------------
  // RIGHT FRAME: Translucent Orthonormal Projection Frame (`q_1, q_2, q_3`)
  // -------------------------------------------------------------------------
  const frameOrigin = UNFOLD_FRAME_ORIGIN;
  const frameScale = UNFOLD_FRAME_SCALE;
  ctx.contacts.push([stripCenterX, 0, stripLenX + 0.5, 3.1], [frameOrigin[0], frameOrigin[2], 0, 0]);
  glass.push({ kind: 'sphere', center: frameOrigin, radius: frameScale, tint: GLASS.ice,
    signal: projectedEc.retainedEnergyRho3, radial: 0.46, opacity: lerp(0.12, 0.32, ease) });
  // RMS projected radius reference ring (`sqrt(3/16) = 0.4330`)
  lines.pushRing3D(
    frameOrigin,
    [1, 0, 0],
    [0, 0, 1],
    RMS_PROJECTED_RADIUS_16D * frameScale,
    40,
    1.15,
    LINE_STYLE_BF16_GOLD,
    0.7,
  );

  // Three crisp orthonormal FP64 basis axes q_1, q_2, q_3
  const axisLen = frameScale * 1.28;
  const q1End: Vec3 = [frameOrigin[0] + axisLen, frameOrigin[1], frameOrigin[2]];
  const q2End: Vec3 = [frameOrigin[0], frameOrigin[1] + axisLen, frameOrigin[2]];
  const q3End: Vec3 = [frameOrigin[0], frameOrigin[1], frameOrigin[2] + axisLen];

  lines.pushSegment([frameOrigin[0] - frameScale, frameOrigin[1], frameOrigin[2]], q1End, 1.4, LINE_STYLE_NEUTRAL, 0.72);
  lines.pushSegment([frameOrigin[0], frameOrigin[1] - frameScale, frameOrigin[2]], q2End, 1.4, LINE_STYLE_NEUTRAL, 0.72);
  lines.pushSegment([frameOrigin[0], frameOrigin[1], frameOrigin[2] - frameScale], q3End, 1.4, LINE_STYLE_NEUTRAL, 0.72);

  flow.pushRibbonStrip3D([frameOrigin, q1End], 0.032, [0, 1, 0], withSigmaAlpha(SIGMA_COLORS.stream1Cobalt, 0.82), true, 3);
  flow.pushRibbonStrip3D([frameOrigin, q2End], 0.032, [0, 0, 1], withSigmaAlpha(SIGMA_COLORS.emeraldSelfCond, 0.82), true, 3);
  flow.pushRibbonStrip3D([frameOrigin, q3End], 0.032, [0, 1, 0], withSigmaAlpha(SIGMA_COLORS.ochreWeir, 0.82), true, 3);

  // Target 3D projected positions inside the projection frame
  const ecTargetWorld = toWorldOnSphere(frameOrigin, frameScale, projectedEc.projected3D);
  const ztTargetWorld = toWorldOnSphere(frameOrigin, frameScale, projectedZt.projected3D);

  // Live 16-coordinate morph particles flying from `1 x 16` strips -> `Q_3^T x`
  const cellPitch = stripLenX / dE;
  let topMorphWorld: Vec3 = [-0.45, 1.85, -0.25];
  let topMorphY = Number.NEGATIVE_INFINITY;
  for (let j = 0; j < dE; j += 1) {
    const cellX = stripCenterX - stripLenX * 0.5 + (j + 0.5) * cellPitch;
    const ecStart: Vec3 = [cellX, 0.28, -0.78];
    const ztStart: Vec3 = [cellX, 0.28, 0.78];

    // Intermediate Q_3 fan-in staging waypoint proportional to coordinate contribution
    const ecMid: Vec3 = [
      -0.45 + 0.12 * basis.q1[j]! * state.expectedEmbedSlot[j]!,
      1.35 + (j - 7.5) * 0.08 + 0.45 * basis.q2[j]!,
      -0.55 + 0.45 * basis.q3[j]!,
    ];
    const ztMid: Vec3 = [
      -0.45 + 0.12 * basis.q1[j]! * state.zTSlot[j]!,
      1.15 + (j - 7.5) * 0.08 + 0.45 * basis.q2[j]!,
      0.55 + 0.45 * basis.q3[j]!,
    ];

    // Piecewise-linear 2-segment morph interpolation (`unfoldT in [0, 1]`)
    const ecCur =
      ease <= 0.5
        ? lerpVec3(ecStart, ecMid, ease * 2.0)
        : lerpVec3(ecMid, ecTargetWorld, (ease - 0.5) * 2.0);
    const ztCur =
      ease <= 0.5
        ? lerpVec3(ztStart, ztMid, ease * 2.0)
        : lerpVec3(ztMid, ztTargetWorld, (ease - 0.5) * 2.0);

    const ecMag = Math.min(1.0, Math.abs(state.expectedEmbedSlot[j]!) * 2.4);
    const ztMag = Math.min(1.0, Math.abs(state.zTSlot[j]!) * 0.9);
    const ecCube = lerp(0.065, 0.12, ecMag);
    const ztCube = lerp(0.065, 0.12, ztMag);

    if (ecCur[1] + ecCube * 0.5 > topMorphY) {
      topMorphY = ecCur[1] + ecCube * 0.5;
      topMorphWorld = [ecCur[0], topMorphY, ecCur[2]];
    }
    if (ztCur[1] + ztCube * 0.5 > topMorphY) {
      topMorphY = ztCur[1] + ztCube * 0.5;
      topMorphWorld = [ztCur[0], topMorphY, ztCur[2]];
    }

    solids.push({
      cx: ecCur[0],
      cy: ecCur[1],
      cz: ecCur[2],
      ex: ecCube,
      ey: ecCube,
      ez: ecCube,
      cellFamily: CELL_ACTIVATION_GREEN,
      bayId: 1,
      highlight: 0,
    });
    solids.push({
      cx: ztCur[0],
      cy: ztCur[1],
      cz: ztCur[2],
      ex: ztCube,
      ey: ztCube,
      ez: ztCube,
      cellFamily: CELL_MOE_AMBER,
      bayId: 1,
      highlight: 0,
    });

    // Subtle piecewise-linear projection threads from strip cell -> particle -> 3D tip
    lines.pushSegment(ecStart, ecCur, 0.8, LINE_STYLE_GUIDE, 0.34);
    lines.pushSegment(ecCur, ecTargetWorld, 0.85, LINE_STYLE_ACTIVE, 0.28 + 0.34 * ease);
    lines.pushSegment(ztStart, ztCur, 0.8, LINE_STYLE_GUIDE, 0.32);
    lines.pushSegment(ztCur, ztTargetWorld, 0.85, LINE_STYLE_BF16_GOLD, 0.26 + 0.32 * ease);
  }

  // Emerging 3D vectors inside the projection frame (`Q_3^T e_c` emerald, `Q_3^T z_t` oxide-red)
  glass.push({ kind: 'tube', points: [frameOrigin, ecTargetWorld], radius: 0.034, tint: GLASS.teal,
    arrow: true, signal: projectedEc.retainedEnergyRho3, opacity: lerp(0.45, 0.96, ease) });
  solids.push({
    cx: ecTargetWorld[0],
    cy: ecTargetWorld[1],
    cz: ecTargetWorld[2],
    ex: 0.17,
    ey: 0.17,
    ez: 0.17,
    cellFamily: CELL_ACTIVATION_GREEN,
    bayId: 2,
    highlight: hovered === 'repr_unfold_ec_3d' ? 1 : 0,
  });

  glass.push({ kind: 'tube', points: [frameOrigin, ztTargetWorld], radius: 0.034, tint: GLASS.coral,
    arrow: true, signal: projectedZt.retainedEnergyRho3, opacity: lerp(0.45, 0.96, ease) });
  solids.push({
    cx: ztTargetWorld[0],
    cy: ztTargetWorld[1],
    cz: ztTargetWorld[2],
    ex: 0.17,
    ey: 0.17,
    ez: 0.17,
    cellFamily: CELL_MOE_AMBER,
    bayId: 2,
    highlight: hovered === 'repr_unfold_zt_3d' ? 1 : 0,
  });

  const ec3dPick = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'sphere_ec',
    partId: 'repr_unfold_ec_3d',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: state.argmaxTokenId,
    stepIndex: state.stepIndex,
    tensorKey: 'projected_ec_3d',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(
    ctx,
    packSigmaPickBoxFromAabb(ecTargetWorld[0], ecTargetWorld[1], ecTargetWorld[2], 0.42, 0.42, 0.42, ec3dPick),
    {
      partId: 'repr_unfold_ec_3d',
      viewId: 'representation',
      role: 'sphere_ec',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      tokenIndex: state.argmaxTokenId,
      stepIndex: state.stepIndex,
      semanticTag: ec3dPick.semanticTag ?? 'view=representation;role=sphere_ec',
      title: 'Q_3^T e_c (Projected Expectation in B^3)',
      summary: `Live retained energy rho_3(e_c) = ${formatPct(projectedEc.retainedEnergyRho3)} vs isotropic 16D ref 18.75% (3/16).`,
      badge: `rho_3 = ${formatPct(projectedEc.retainedEnergyRho3)}`,
      metrics: [
        { label: 'Live rho_3(e_c)', value: formatPct(projectedEc.retainedEnergyRho3, 2) },
        { label: 'Isotropic Ref 3/16', value: formatPct(ISOTROPIC_RHO3_REF, 2) },
        { label: '||e_c||_2 (16D)', value: formatSigmaFixed(projectedEc.exact16dNorm, 4) },
        { label: '||Q_3^T e_c||_2 (3D)', value: formatSigmaFixed(projectedEc.projected3dNorm, 4) },
      ],
    },
  );

  const zt3dPick = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'sphere_zt',
    partId: 'repr_unfold_zt_3d',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: 'projected_zt_3d',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(
    ctx,
    packSigmaPickBoxFromAabb(ztTargetWorld[0], ztTargetWorld[1], ztTargetWorld[2], 0.42, 0.42, 0.42, zt3dPick),
    {
      partId: 'repr_unfold_zt_3d',
      viewId: 'representation',
      role: 'sphere_zt',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: zt3dPick.semanticTag ?? 'view=representation;role=sphere_zt',
      title: 'Q_3^T z_t (Projected Ambient State)',
      summary: `Live retained energy rho_3(z_t) = ${formatPct(projectedZt.retainedEnergyRho3)} vs isotropic 16D ref 18.75% (3/16).`,
      badge: `rho_3 = ${formatPct(projectedZt.retainedEnergyRho3)}`,
      metrics: [
        { label: 'Live rho_3(z_t)', value: formatPct(projectedZt.retainedEnergyRho3, 2) },
        { label: 'Isotropic Ref 3/16', value: formatPct(ISOTROPIC_RHO3_REF, 2) },
        { label: '||z_t||_2 (16D)', value: formatSigmaFixed(projectedZt.exact16dNorm, 4) },
        { label: '||Q_3^T z_t||_2 (3D)', value: formatSigmaFixed(projectedZt.projected3dNorm, 4) },
      ],
    },
  );

  // -------------------------------------------------------------------------
  // FRONT RIGHT RAIL: `A-04` Full-16D Norm & Live `rho_3(x)` Gauge Strip
  // -------------------------------------------------------------------------
  const a04Center: Vec3 = [2.35, 0.14, 2.75];
  const a04Vals = new Float32Array(dE * 2);
  for (let j = 0; j < dE; j += 1) {
    a04Vals[j] = Math.abs(state.zTSlot[j]!);
    a04Vals[dE + j] = Math.abs(state.expectedEmbedSlot[j]!);
  }
  const a04Slice = atlasPacker.packScalarGrid('unfold_a04_norm_strip', dE, 2, a04Vals, null, 1, {
    slotIndex: state.slotIndex,
  });
  const a04Frame = makeSheetFrame3D(
    a04Center,
    [4.2, 0.05, 0.85],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: a04Frame,
    gridCols: dE,
    gridRows: 2,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_NORM,
    highlight: hovered === 'repr_unfold_a04_strip' ? SHEET_HL_ACTIVE : SHEET_HL_NORMAL,
    slice: a04Slice,
  });

  // Live `rho_3(e_c)` vs `rho_3(z_t)` vs `18.75%` isotropic reference bars on the A-04 rail
  const barMaxW = 3.6;
  const barBaseX = a04Center[0] - barMaxW * 0.5;
  const ecRhoW = Math.max(0.08, projectedEc.retainedEnergyRho3 * barMaxW);
  const ztRhoW = Math.max(0.08, projectedZt.retainedEnergyRho3 * barMaxW);
  const isoX = barBaseX + ISOTROPIC_RHO3_REF * barMaxW;

  solids.push({
    cx: barBaseX + ecRhoW * 0.5,
    cy: 0.28,
    cz: a04Center[2] - 0.18,
    ex: ecRhoW,
    ey: 0.1,
    ez: 0.16,
    cellFamily: CELL_ACTIVATION_GREEN,
    bayId: 3,
  });
  solids.push({
    cx: barBaseX + ztRhoW * 0.5,
    cy: 0.28,
    cz: a04Center[2] + 0.18,
    ex: ztRhoW,
    ey: 0.1,
    ez: 0.16,
    cellFamily: CELL_MOE_AMBER,
    bayId: 3,
  });
  // Isotropic 18.75% (3/16) reference tick line cutting across both bars
  lines.pushSegment(
    [isoX, 0.2, a04Center[2] - 0.42],
    [isoX, 0.52, a04Center[2] - 0.42],
    1.5,
    LINE_STYLE_BF16_GOLD,
    0.88,
  );
  lines.pushSegment(
    [isoX, 0.4, a04Center[2] - 0.42],
    [isoX, 0.4, a04Center[2] + 0.42],
    1.5,
    LINE_STYLE_BF16_GOLD,
    0.88,
  );

  const a04Pick = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'unfold_vector',
    partId: 'repr_unfold_a04_strip',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    gridCols: dE,
    gridRows: 2,
    tensorKey: 'a04_full_16d_norms',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(ctx, packSigmaPickBoxFromFrame(a04Frame, a04Pick), {
    partId: 'repr_unfold_a04_strip',
    viewId: 'representation',
    role: 'unfold_vector',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: state.stepIndex,
    semanticTag: a04Pick.semanticTag ?? 'view=representation;role=unfold_vector',
    title: 'A-04 Full-16D Norm & Live rho_3 Strip',
    summary:
      'True 16D norms and live per-vector retained energy rho_3(x) = ||Q_3^T x||^2 / ||x||^2 compared beside isotropic 3/16 = 18.75% reference.',
    badge: 'Live rho_3 vs 18.75%',
    metrics: [
      { label: 'rho_3(e_c)', value: formatPct(projectedEc.retainedEnergyRho3, 2) },
      { label: 'rho_3(z_t)', value: formatPct(projectedZt.retainedEnergyRho3, 2) },
      { label: 'Isotropic Ref (3/16)', value: formatPct(ISOTROPIC_RHO3_REF, 2) },
      { label: '||z_t||_2 / ||e_c||_2', value: `${formatSigmaFixed(state.zt16dNorm, 3)} / ${formatSigmaFixed(state.expectedEmbed16dNorm, 3)}` },
    ],
  });

  // Stage 2 Landmarks (7 <= 8 — perimeter-aligned so 1x16 strips, Q_3^T & A-04 bars stay unobstructed)
  landmarks.push(
    {
      id: 'repr_lm_unfold_ec_strip',
      label: 'e_c [1x16] RG32F Strip',
      sublabel: `||e_c||_2=${formatSigmaFixed(state.expectedEmbed16dNorm, 3)} (16D)`,
      world: [stripCenterX - stripLenX * 0.42, 0.36, -0.78],
      partId: 'repr_unfold_ec_strip',
      tone: 'cyan',
      align: 'left',
      tier: 'primary',
    },
    {
      id: 'repr_lm_unfold_zt_strip',
      label: 'z_t [1x16] RG32F Strip',
      sublabel: `||z_t||_2=${formatSigmaFixed(state.zt16dNorm, 3)} (16D)`,
      world: [stripCenterX - stripLenX * 0.46, 0.34, 0.78],
      partId: 'repr_unfold_zt_strip',
      tone: 'gold',
      align: 'left',
      tier: 'primary',
    },
    {
      id: 'repr_lm_unfold_q3',
      label: `FP64 Q_3^T (${formatBasisModeLabel(basis.mode)})`,
      sublabel: 'Orthonormal q_1, q_2, q_3 (0 S^2 re-norm)',
      world: [stripCenterX - 0.2, 0.22, 3.28],
      partId: 'repr_unfold_q3_matrix',
      tone: 'default',
      align: 'bottom',
      tier: 'detail',
    },
    {
      id: 'repr_lm_unfold_morph',
      label: `A-05 Morph (t=${formatSigmaFixed(unfoldT, 2)})`,
      sublabel: '1x16 coordinates -> Q_3^T x',
      world: topMorphWorld,
      tone: 'default',
      align: 'top',
      tier: 'primary',
    },
    {
      id: 'repr_lm_unfold_ec_3d',
      label: `Q_3^T e_c · rho_3=${formatPct(projectedEc.retainedEnergyRho3)}`,
      sublabel: 'vs 18.75% isotropic ref (3/16)',
      world: [ecTargetWorld[0] + 0.08, ecTargetWorld[1] + 0.12, ecTargetWorld[2] + 0.05],
      partId: 'repr_unfold_ec_3d',
      tone: 'cyan',
      align: 'right',
      tier: 'primary',
    },
    {
      id: 'repr_lm_unfold_zt_3d',
      label: `Q_3^T z_t · rho_3=${formatPct(projectedZt.retainedEnergyRho3)}`,
      sublabel: 'vs 18.75% isotropic ref (3/16)',
      world: [ztTargetWorld[0] + 0.12, ztTargetWorld[1] + 0.28, ztTargetWorld[2] - 0.1],
      partId: 'repr_unfold_zt_3d',
      tone: 'gold',
      align: 'right',
      tier: 'primary',
    },
    {
      id: 'repr_lm_unfold_a04',
      label: 'A-04 Full-16D Norms & rho_3',
      sublabel: 'Isotropic 3/16 = 18.75% marker',
      world: [a04Center[0], 0.22, a04Center[2] + 0.45],
      partId: 'repr_unfold_a04_strip',
      tone: 'default',
      align: 'bottom',
      tier: 'detail',
    },
  );

  calipers.push({
    id: 'repr_cal_unfold_span',
    aWorld: [-4.2, 0.1, -2.3],
    bWorld: [2.35, 0.1, -2.3],
    label: `A-05 Unfold: R^16 -> Q_3^T R^3 (t=${formatSigmaFixed(unfoldT, 2)})`,
    partIds: ['repr_unfold_ec_strip', 'repr_unfold_ec_3d'],
  });
}

// ============================================================================
// STAGE 3/3 — `geometry` (3-ZONE CONCENTRIC HYPERSPHERE A-01/02/04/06/68)
// ============================================================================

function buildGeometryStage(ctx: StageBuildContext): void {
  const {
    state,
    opts,
    basis,
    projectedAnchors,
    projectedEc,
    projectedZt,
    progressiveAccum,
    dragPreview,
    a68Probe,
    a68Summary,
    atlasPacker,
    solids,
    lines,
    sheets,
    flow,
    glass,
    landmarks,
    calipers,
    activeCellGrids,
    boundPoints,
  } = ctx;
  const { weights } = state;
  const dE = weights.config.latentDim;
  const hovered = opts.hoveredPartId ?? null;

  const origin = SIGMA_REPR_SPHERE_ORIGIN;
  const S = SIGMA_REPR_SPHERE_WORLD_SCALE;
  const ambientR = SIGMA_REPR_AMBIENT_RING_RADIUS * S;
  const rmsR = RMS_PROJECTED_RADIUS_16D * S;

  // Drafting-table floor outline under the concentric hypersphere
  lines.pushDashedFrameXZ(-4.2, -4.0, 4.2, 4.4, 0.0, LINE_STYLE_GUIDE, 0.32, 0.28, 0.18, 0.85);
  addBoundBox(boundPoints, origin[0], origin[1], origin[2], ambientR * 2.15, ambientR * 1.9, ambientR * 2.15);

  // -------------------------------------------------------------------------
  // ZONE 1: Ambient R^16 Outer Reference Shell (`R = 1.65`) + Noisy `z_t`
  // -------------------------------------------------------------------------
  flow.pushSphereShell3D(
    origin,
    ambientR,
    withSigmaAlpha(SIGMA_COLORS.ambientShell, 0.075),
    12,
    24,
    0,
  );
  pushDashedRing3D(lines, origin, [1, 0, 0], [0, 0, 1], ambientR, 48, 1.35, LINE_STYLE_NEUTRAL, 0.64);
  pushDashedRing3D(lines, origin, [1, 0, 0], [0, 1, 0], ambientR, 40, 1.1, LINE_STYLE_NEUTRAL, 0.44);

  // The 3D section of the unit ball is a reference. Projected anchors retain
  // their actual lengths, including those well inside its surface.
  glass.push({ kind: 'sphere', center: origin, radius: S, tint: GLASS.ice,
    signal: projectedEc.retainedEnergyRho3, radial: 0.54, opacity: 0.3 });

  // Subtle orthonormal Q_3 axes inside unit sphere
  lines.pushSegment([origin[0] - S * 1.08, origin[1], origin[2]], [origin[0] + S * 1.08, origin[1], origin[2]], 0.9, LINE_STYLE_GUIDE, 0.42);
  lines.pushSegment([origin[0], origin[1] - S * 1.08, origin[2]], [origin[0], origin[1] + S * 1.08, origin[2]], 0.9, LINE_STYLE_GUIDE, 0.42);
  lines.pushSegment([origin[0], origin[1], origin[2] - S * 1.08], [origin[0], origin[1], origin[2] + S * 1.08], 0.9, LINE_STYLE_GUIDE, 0.42);

  // RMS Projected Radius Reference Ring (`R = sqrt(3/16) = 0.4330` — NEVER arithmetic expected radius!)
  glass.push({ kind: 'tube', closed: true, radius: 0.018, tint: GLASS.amber,
    signal: RMS_PROJECTED_RADIUS_16D, opacity: 0.94,
    points: Array.from({ length: 96 }, (_, i): Vec3 => {
      const angle = i * Math.PI / 48;
      return [origin[0] + rmsR * Math.cos(angle), origin[1], origin[2] + rmsR * Math.sin(angle)];
    }) });

  // Zone 3: the measured full-space norm of the unnormalized expectation.
  const ecBallRadius = Math.min(1, state.expectedEmbed16dNorm) * S;
  if (ecBallRadius > 1e-6) glass.push({ kind: 'sphere', center: origin, radius: ecBallRadius,
    tint: GLASS.teal, signal: state.expectedEmbed16dNorm, radial: 0.78, opacity: 0.25 });

  // -------------------------------------------------------------------------
  // ZONE 2 ANCHORS: Strictly Honest Interior B^3 Projected Anchors `Q_3^T E_tilde_v`
  // (ZERO radial S^2 re-normalization! Top-K <= 12 optical focus)
  // -------------------------------------------------------------------------
  const ecWorld = toWorldOnSphere(origin, S, projectedEc.projected3D);
  const topKAnchorData = new Float32Array(projectedAnchors.length * dE);

  for (let i = 0; i < projectedAnchors.length; i += 1) {
    const anchor = projectedAnchors[i]!;
    const tokId = anchor.tokenId ?? i;
    const prob = anchor.prob ?? 0;
    const isArgmax = i === 0;
    const partId = `repr_sphere_anchor_${i}`;

    // Copy true 16D unit-sphere anchor into atlas slice
    const eBase = tokId * dE;
    for (let j = 0; j < dE; j += 1) {
      topKAnchorData[i * dE + j] = weights.eTilde[eBase + j]!;
    }

    // Strictly linear projection Q_3^T E_tilde_v (||projected3D|| <= 1.0, NEVER radially pushed to S^2!)
    const aWorld = toWorldOnSphere(origin, S, anchor.projected3D);
    const size = lerp(0.095, 0.155, Math.min(1.0, prob * 3.5));

    glass.push({ kind: 'sphere', center: aWorld, radius: size * 0.62, signal: prob,
      tint: hovered === partId ? GLASS.coral : isArgmax ? GLASS.teal : GLASS.sapphire, opacity: 1 });

    // Subtle vertical depth drop-line to equatorial plane `Y = origin[1]` for spatial legibility
    lines.pushSegment(aWorld, [aWorld[0], origin[1], aWorld[2]], 0.75, LINE_STYLE_GUIDE, 0.28);

    // Subtle probability-weighted tether connecting Top-K anchor to emerald expectation `e_c`
    const tetherAlpha = clamp(0.18 + prob * 1.4, 0.18, 0.78);
    lines.pushSegment(ecWorld, aWorld, isArgmax ? 1.35 : 0.95, LINE_STYLE_ACTIVE, tetherAlpha);

    const anchorPick = encodeSigmaPickMetadata({
      viewId: 'representation',
      role: 'sphere_anchor',
      partId,
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      tokenIndex: tokId,
      stepIndex: state.stepIndex,
      tensorKey: 'projected_unit_anchor',
      weightHash: weights.weightHash,
      trajectorySource: state.branch.trajectorySource,
      extraTags: { rank: i + 1 },
    });
    registerPickBoxWithMeta(
      ctx,
      packSigmaPickBoxFromAabb(aWorld[0], aWorld[1], aWorld[2], 0.28, 0.28, 0.28, anchorPick),
      {
        partId,
        viewId: 'representation',
        role: 'sphere_anchor',
        layerIndex: weights.config.numHiddenLayers,
        slotIndex: state.slotIndex,
        streamBranch: 'C',
        tokenIndex: tokId,
        stepIndex: state.stepIndex,
        semanticTag: anchorPick.semanticTag ?? 'view=representation;role=sphere_anchor',
        title: `Anchor #${tokId} "${anchor.label}" (Rank ${i + 1})`,
        summary:
          'Strictly linear FP64 Q_3^T E_tilde_v projection inside B^3 (ZERO radial S^2 re-normalization).',
        badge: isArgmax ? 'Top-1 Anchor (B^3)' : `Top-${i + 1} Anchor (B^3)`,
        metrics: [
          { label: 'p_v', value: formatSigmaFixed(prob, 4) },
          { label: '16D ||E_tilde||_2', value: formatSigmaFixed(anchor.exact16dNorm, 4) },
          { label: '3D ||Q_3^T E_tilde||_2', value: `${formatSigmaFixed(anchor.projected3dNorm, 4)} (<= 1)` },
          { label: 'Live rho_3', value: `${formatPct(anchor.retainedEnergyRho3)} (ref 18.75%)` },
        ],
      },
    );
  }

  if (projectedAnchors.length > 0) {
    atlasPacker.packScalarGrid(
      'geom_topk_anchors',
      dE,
      projectedAnchors.length,
      topKAnchorData,
      null,
      0,
      { slotIndex: state.slotIndex },
    );
  }

  // -------------------------------------------------------------------------
  // ZONE 3 VECTOR: Emerald `e_c = Q_3^T (p E_tilde)` + `+ m_tail` Closure Arrow
  // -------------------------------------------------------------------------
  glass.push({ kind: 'tube', points: [origin, ecWorld], radius: 0.038, tint: GLASS.teal,
    arrow: true, signal: projectedEc.retainedEnergyRho3, opacity: 0.96 });
  glass.push({
    kind: 'sphere', center: ecWorld, radius: 0.108,
    signal: projectedEc.retainedEnergyRho3, opacity: 1,
    tint: hovered === 'repr_sphere_ec' ? GLASS.amber : GLASS.teal,
  });

  // `+ m_tail` residual closure arrow from Top-K partial sum -> exact `e_c`
  if (progressiveAccum.steps.length > 0) {
    const partialSum = progressiveAccum.steps[progressiveAccum.steps.length - 1]!.partialSum;
    const partialWorld = toWorldOnSphere(origin, S, projectTo3D(partialSum, basis));
    lines.pushDashedSegment(partialWorld, ecWorld, 0.09, 0.06, 1.4, LINE_STYLE_BF16_GOLD, 0.88);
    glass.push({ kind: 'tube', points: [partialWorld, ecWorld], radius: 0.021, tint: GLASS.amber,
      arrow: true, signal: projectedEc.retainedEnergyRho3, opacity: 0.96 });
  }

  const ecSpherePick = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'sphere_ec',
    partId: 'repr_sphere_ec',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: state.argmaxTokenId,
    stepIndex: state.stepIndex,
    tensorKey: 'sphere_expected_ec',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(
    ctx,
    packSigmaPickBoxFromAabb(ecWorld[0], ecWorld[1], ecWorld[2], 0.42, 0.42, 0.42, ecSpherePick),
    {
      partId: 'repr_sphere_ec',
      viewId: 'representation',
      role: 'sphere_ec',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      tokenIndex: state.argmaxTokenId,
      stepIndex: state.stepIndex,
      semanticTag: ecSpherePick.semanticTag ?? 'view=representation;role=sphere_ec',
      title: 'Zone 3: Unnormalized Expectation e_c = Q_3^T (p E_tilde)',
      summary:
        'Unnormalized convex-hull posterior expectation strictly inside B^16 (never radially re-normalized onto S^15).',
      badge: `||e_c|| = ${formatSigmaFixed(state.expectedEmbed16dNorm, 3)}`,
      metrics: [
        { label: '16D ||e_c||_2', value: formatSigmaFixed(projectedEc.exact16dNorm, 4) },
        { label: '3D ||Q_3^T e_c||_2', value: formatSigmaFixed(projectedEc.projected3dNorm, 4) },
        { label: 'Live rho_3(e_c)', value: `${formatPct(projectedEc.retainedEnergyRho3)} (ref 18.75%)` },
        { label: 'Tail p_tail / ||m_tail||', value: `${formatSigmaFixed(progressiveAccum.tailProb, 3)} / ${formatSigmaFixed(progressiveAccum.tailVectorNorm, 3)}` },
      ],
    },
  );

  // -------------------------------------------------------------------------
  // ZONE 1 VECTOR: Oxide-Red Noisy State `z_t` + Split Projected RMS Noise Shell `sigma_step * sqrt(3)`
  // (NEVER `sqrt(d_e)`-inflated!)
  // -------------------------------------------------------------------------
  const ztWorld = toWorldOnSphere(origin, S, projectedZt.projected3D);
  boundPoints.push(ztWorld);
  glass.push({ kind: 'tube', points: [origin, ztWorld], radius: 0.035, tint: GLASS.coral,
    arrow: true, signal: projectedZt.retainedEnergyRho3, opacity: 0.96 });
  glass.push({
    kind: 'sphere', center: ztWorld, radius: 0.108,
    signal: projectedZt.retainedEnergyRho3, opacity: 1,
    tint: hovered === 'repr_sphere_zt' ? GLASS.amber : GLASS.coral,
  });

  // Split projected RMS noise shell: EXACT `sigma_step * sqrt(3)` (NEVER `sigma_step * sqrt(16)`!)
  const projectedNoiseRms = state.stepNoiseStd * Math.sqrt(3.0);
  const noiseShellWorldRadius = Math.max(0.08, projectedNoiseRms * S);
  flow.pushSphereShell3D(
    ztWorld,
    noiseShellWorldRadius,
    withSigmaAlpha(SIGMA_COLORS.stream2Oxide, 0.07),
    10,
    20,
    2,
  );
  pushDashedRing3D(lines, ztWorld, [1, 0, 0], [0, 0, 1], noiseShellWorldRadius, 32, 1.0, LINE_STYLE_ACTIVE, 0.56);
  addBoundBox(
    boundPoints,
    ztWorld[0],
    ztWorld[1],
    ztWorld[2],
    noiseShellWorldRadius * 2.0,
    noiseShellWorldRadius * 2.0,
    noiseShellWorldRadius * 2.0,
  );

  const ztSpherePick = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'sphere_zt',
    partId: 'repr_sphere_zt',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: 'sphere_noisy_zt',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(
    ctx,
    packSigmaPickBoxFromAabb(ztWorld[0], ztWorld[1], ztWorld[2], 0.44, 0.44, 0.44, ztSpherePick),
    {
      partId: 'repr_sphere_zt',
      viewId: 'representation',
      role: 'sphere_zt',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: ztSpherePick.semanticTag ?? 'view=representation;role=sphere_zt',
      title: 'Zone 1: Ambient Noisy State z_t = Q_3^T z_t',
      summary: `${state.noiseShellLabel} rendered at exact split projected RMS ${formatSigmaFixed(projectedNoiseRms, 3)} (NEVER sqrt(16)-inflated).`,
      badge: `sigma*sqrt(3)=${formatSigmaFixed(projectedNoiseRms, 3)}`,
      metrics: [
        { label: '16D ||z_t||_2', value: formatSigmaFixed(projectedZt.exact16dNorm, 4) },
        { label: '3D ||Q_3^T z_t||_2', value: formatSigmaFixed(projectedZt.projected3dNorm, 4) },
        { label: 'Live rho_3(z_t)', value: `${formatPct(projectedZt.retainedEnergyRho3)} (ref 18.75%)` },
        { label: 'Projected RMS Noise', value: `${formatSigmaFixed(projectedNoiseRms, 4)} (sqrt(3) split)` },
      ],
    },
  );

  // -------------------------------------------------------------------------
  // INTERACTIVE `A-06` DUAL-PATH DRAG PREVIEW (UNDER LOCKED Q_3 BASIS)
  // -------------------------------------------------------------------------
  let dragEcWorldForLandmark: Vec3 | null = null;
  if (dragPreview !== null) {
    const dragZt3D = dragPreview.perturbedZ3D ?? projectTo3D(dragPreview.perturbedZ, basis);
    const dragEc3D =
      dragPreview.previewExpectedEmbed3D ?? projectTo3D(dragPreview.previewExpectedEmbed, basis);
    const dragZtWorld = toWorldOnSphere(origin, S, dragZt3D);
    const dragEcWorld = toWorldOnSphere(origin, S, dragEc3D);
    dragEcWorldForLandmark = dragEcWorld;
    boundPoints.push(dragZtWorld, dragEcWorld);

    const priorDeltaNorm = l2NormArray(dragPreview.logitPriorDelta);
    const dragTokText = safeTokenLabel(dragPreview.previewArgmaxTokenId);

    // Dragged ghost `z_t + deltaZ`
    lines.pushDashedSegment(ztWorld, dragZtWorld, 0.1, 0.06, 1.7, LINE_STYLE_BF16_GOLD, 0.92);
    flow.pushRibbonStrip3D(
      [ztWorld, dragZtWorld],
      0.036,
      [0, 1, 0],
      withSigmaAlpha(SIGMA_COLORS.ochreWeir, 0.85),
      true,
      6,
    );
    solids.push({
      cx: dragZtWorld[0],
      cy: dragZtWorld[1],
      cz: dragZtWorld[2],
      ex: 0.16,
      ey: 0.16,
      ez: 0.16,
      cellFamily: CELL_MOE_AMBER,
      bayId: 3,
      highlight: 1,
    });

    // Perturbed emerald response `e_c'`
    lines.pushSegment(ecWorld, dragEcWorld, 1.8, LINE_STYLE_ACTIVE, 0.94);
    flow.pushRibbonStrip3D(
      [ecWorld, dragEcWorld],
      0.04,
      [0, 1, 0],
      withSigmaAlpha(SIGMA_COLORS.tealPrunedLive, 0.9),
      true,
      6,
    );
    solids.push({
      cx: dragEcWorld[0],
      cy: dragEcWorld[1],
      cz: dragEcWorld[2],
      ex: 0.16,
      ey: 0.16,
      ez: 0.16,
      cellFamily: CELL_ACTIVATION_GREEN,
      bayId: 3,
      highlight: 1,
    });

    const dragZtPick = encodeSigmaPickMetadata({
      viewId: 'representation',
      role: 'sphere_zt',
      partId: 'repr_drag_zt_ghost',
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      stepIndex: state.stepIndex,
      tensorKey: 'a06_drag_zt_ghost',
      weightHash: weights.weightHash,
      trajectorySource: state.branch.trajectorySource,
      extraTags: { basisLocked: dragPreview.basisLocked },
    });
    registerPickBoxWithMeta(
      ctx,
      packSigmaPickBoxFromAabb(dragZtWorld[0], dragZtWorld[1], dragZtWorld[2], 0.36, 0.36, 0.36, dragZtPick),
      {
        partId: 'repr_drag_zt_ghost',
        viewId: 'representation',
        role: 'sphere_zt',
        layerIndex: 0,
        slotIndex: state.slotIndex,
        streamBranch: 'C',
        tokenIndex: dragPreview.previewArgmaxTokenId,
        stepIndex: state.stepIndex,
        semanticTag: dragZtPick.semanticTag ?? 'view=representation;role=sphere_zt',
        title: 'A-06 Dragged Ghost z_t + delta_z (Locked Q_3)',
        summary:
          'Dual-path perturbation updating BOTH Layer-0 variance-rescaled x_in @ A_z^T AND terminal Op-LogitPost matched filter.',
        badge: 'A-06 Tier-A Preview',
        metrics: [
          { label: '||delta_z||_2', value: formatSigmaFixed(l2NormArray(dragPreview.deltaZ), 4) },
          { label: 'L0 ||delta h^(0)||_2', value: formatSigmaFixed(dragPreview.layer0DeltaNorm, 4) },
          { label: 'Op-LogitPost ||delta l||_2', value: formatSigmaFixed(priorDeltaNorm, 4) },
          { label: 'Preview Argmax', value: `"${dragTokText}" (#${dragPreview.previewArgmaxTokenId})` },
        ],
      },
    );

    const dragEcPick = encodeSigmaPickMetadata({
      viewId: 'representation',
      role: 'sphere_ec',
      partId: 'repr_drag_ec_ghost',
      slotIndex: state.slotIndex,
      streamBranch: 'C',
      tokenIndex: dragPreview.previewArgmaxTokenId,
      stepIndex: state.stepIndex,
      tensorKey: 'a06_drag_ec_response',
      weightHash: weights.weightHash,
      trajectorySource: state.branch.trajectorySource,
    });
    registerPickBoxWithMeta(
      ctx,
      packSigmaPickBoxFromAabb(dragEcWorld[0], dragEcWorld[1], dragEcWorld[2], 0.36, 0.36, 0.36, dragEcPick),
      {
        partId: 'repr_drag_ec_ghost',
        viewId: 'representation',
        role: 'sphere_ec',
        layerIndex: weights.config.numHiddenLayers,
        slotIndex: state.slotIndex,
        streamBranch: 'C',
        tokenIndex: dragPreview.previewArgmaxTokenId,
        stepIndex: state.stepIndex,
        semanticTag: dragEcPick.semanticTag ?? 'view=representation;role=sphere_ec',
        title: "A-06 Perturbed Response e_c' (Dual-Path)",
        summary: `Updated unnormalized expectation in B^16 responding to delta_z under locked Q_3 basis.`,
        badge: `rho_3(e_c') = ${formatPct(dragPreview.previewEmbedRetainedRho3 ?? computeRetainedEnergyRho3(dragPreview.previewExpectedEmbed, basis))}`,
        metrics: [
          { label: "||e_c'||_2 (16D)", value: formatSigmaFixed(l2NormArray(dragPreview.previewExpectedEmbed), 4) },
          { label: 'L0 ||delta h^(0)||_2', value: formatSigmaFixed(dragPreview.layer0DeltaNorm, 4) },
          { label: 'Op-LogitPost ||delta l||_2', value: formatSigmaFixed(priorDeltaNorm, 4) },
          { label: 'Preview Argmax', value: `"${dragTokText}"` },
        ],
      },
    );
  }

  // -------------------------------------------------------------------------
  // `A-68` ON-SPHERE TANGENT REPULSION OVERLAY (TANGENT PROJ + S^15 RETRACTION)
  // -------------------------------------------------------------------------
  if (a68Probe !== null && a68Summary !== null) {
    const overlayCount = Math.min(A68_PROBE_MAX_OVERLAY_ARROWS, a68Probe.vocabCount);
    const a68AtlasData = new Float32Array(Math.min(16, a68Probe.vocabCount) * dE);
    for (let i = 0; i < Math.min(16, a68Probe.vocabCount) * dE; i += 1) {
      a68AtlasData[i] = a68Probe.finalPoints[i]!;
    }
    atlasPacker.packScalarGrid(
      'geom_a68_constellation',
      dE,
      Math.min(16, a68Probe.vocabCount),
      a68AtlasData,
      null,
      0,
      { slotIndex: state.slotIndex },
    );

    const arrowColor =
      a68Summary.regKind === 'ms_susreg'
        ? withSigmaAlpha(SIGMA_COLORS.tealPrunedLive, 0.84)
        : a68Summary.regKind === 'susreg'
          ? withSigmaAlpha(SIGMA_COLORS.stream1Cobalt, 0.82)
          : withSigmaAlpha(SIGMA_COLORS.ochreWeir, 0.82);

    const eInit = new Float64Array(dE);
    const eFinal = new Float64Array(dE);
    const tangentTip = new Float64Array(dE);

    for (let k = 0; k < overlayCount; k += 1) {
      const base = k * dE;
      let dot = 0.0;
      for (let j = 0; j < dE; j += 1) {
        const x0 = a68Probe.initialPoints[base + j]!;
        const x1 = a68Probe.finalPoints[base + j]!;
        eInit[j] = x0;
        eFinal[j] = x1;
        dot += (x1 - x0) * x0;
      }
      // Exact tangent projection `g_v^perp = d - <d, e_v> e_v` in T_{e_v} S^15
      for (let j = 0; j < dE; j += 1) {
        const dPerp = (eFinal[j]! - eInit[j]!) - dot * eInit[j]!;
        tangentTip[j] = eInit[j]! + dPerp;
      }

      // Strictly linear Q_3 projections (ZERO radial S^2 re-normalization!)
      const pInitW = toWorldOnSphere(origin, S, projectTo3D(eInit, basis));
      const pTanW = toWorldOnSphere(origin, S, projectTo3D(tangentTip, basis));
      const pFinalW = toWorldOnSphere(origin, S, projectTo3D(eFinal, basis));

      // Tangent repulsion vector `g_v^perp` (solid ribbon arrow) + dashed retraction onto S^15
      flow.pushRibbonStrip3D([pInitW, pTanW], 0.024, [0, 1, 0], arrowColor, true, 4);
      lines.pushDashedSegment(pTanW, pFinalW, 0.06, 0.04, 1.0, LINE_STYLE_GUIDE, 0.62);

      // Retracted unit-sphere anchor dot (strictly inside B^3 under Q_3)
      const partId = `repr_a68_repulsion_${k}`;
      solids.push({
        cx: pFinalW[0],
        cy: pFinalW[1],
        cz: pFinalW[2],
        ex: 0.085,
        ey: 0.085,
        ez: 0.085,
        cellFamily: a68Summary.regKind === 'zero_reg' ? CELL_MOE_AMBER : CELL_SSM_CYAN,
        bayId: 4,
        highlight: hovered === partId ? 1 : 0,
      });

      const repPick = encodeSigmaPickMetadata({
        viewId: 'representation',
        role: 'repulsion_arrow',
        partId,
        slotIndex: state.slotIndex,
        streamBranch: 'C',
        tokenIndex: k,
        stepIndex: a68Summary.steps,
        tensorKey: 'a68_tangent_repulsion',
        weightHash: weights.weightHash,
        trajectorySource: state.branch.trajectorySource,
        extraTags: { regKind: a68Summary.regKind },
      });
      const midPt = lerpVec3(pInitW, pFinalW, 0.5);
      registerPickBoxWithMeta(
        ctx,
        packSigmaPickBoxFromAabb(midPt[0], midPt[1], midPt[2], 0.24, 0.24, 0.24, repPick),
        {
          partId,
          viewId: 'representation',
          role: 'repulsion_arrow',
          layerIndex: null,
          slotIndex: state.slotIndex,
          streamBranch: 'C',
          tokenIndex: k,
          stepIndex: a68Summary.steps,
          semanticTag: repPick.semanticTag ?? 'view=representation;role=repulsion_arrow',
          title: `A-68 ${formatRegKindLabel(a68Summary.regKind)} Tangent Repulsion #${k}`,
          summary:
            'Gradient projected onto tangent space T_{e_v} S^15 followed by mandatory unit-sphere retraction after every step.',
          badge: `norm err ${formatSmallScientific(a68Summary.maxUnitNormError)} <= 1e-6`,
          metrics: [
            { label: 'Regularizer', value: formatRegKindLabel(a68Summary.regKind) },
            { label: 'Max | ||e|| - 1 |', value: formatSmallScientific(a68Summary.maxUnitNormError) },
            { label: 'Effective Rank', value: `${formatSigmaFixed(a68Summary.effectiveRank, 2)} / 16` },
            { label: 'Min Chord / Mean Cos', value: `${formatSigmaFixed(a68Summary.minPairwiseDist, 3)} / ${formatSigmaSigned(a68Summary.meanPairwiseCosine, 3)}` },
          ],
        },
      );
    }
  }

  // -------------------------------------------------------------------------
  // `A-04` FULL-16D NORM STRIP RAIL BENEATH THE SPHERE (`Y = 0.14, Z = +3.55`)
  // -------------------------------------------------------------------------
  const railCenter: Vec3 = [0.0, 0.14, 3.55];
  ctx.contacts.push([origin[0], origin[2], 0, 0], [railCenter[0], railCenter[2], 5.5, 1.05]);
  const top1TokId = projectedAnchors[0]?.tokenId ?? state.argmaxTokenId;
  const top1AnchorNorm = l2NormArray(weights.eTilde, top1TokId * dE, dE);

  const a04Matrix = new Float32Array(3 * dE);
  for (let j = 0; j < dE; j += 1) {
    a04Matrix[j] = state.zTSlot[j]!;
    a04Matrix[dE + j] = state.expectedEmbedSlot[j]!;
    a04Matrix[2 * dE + j] = weights.eTilde[top1TokId * dE + j]!;
  }
  const a04Slice = atlasPacker.packScalarGrid('geom_a04_16d_vectors', dE, 3, a04Matrix, null, 0, {
    slotIndex: state.slotIndex,
  });
  const a04Frame = makeSheetFrame3D(
    railCenter,
    [5.6, 0.06, 1.15],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: a04Frame,
    gridCols: dE,
    gridRows: 3,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_NORM,
    highlight: hovered === 'repr_a04_norm_strip' ? SHEET_HL_ACTIVE : SHEET_HL_NORMAL,
    slice: a04Slice,
  });
  const a04Grid = makeSheetCellGrid(
    a04Frame,
    dE,
    3,
    a04Matrix,
    'signed',
    'd_e = 16',
    '16D vectors',
    Array.from({ length: dE }, (_, j) => `d${j}`),
    ['z_t', 'e_c', 'E_tilde_1'],
  );
  activeCellGrids.push(a04Grid);

  // Subtle side plinth holding the A-04 rail + 16D norm gauge bars (`||z_t||`, `||e_c||`, `||E_tilde|| = 1`)
  solids.push({
    cx: railCenter[0],
    cy: 0.06,
    cz: railCenter[2],
    ex: 6.1,
    ey: 0.12,
    ez: 1.5,
    cellFamily: CELL_NEUTRAL,
    bayId: 5,
  });
  lines.pushBoxFrame([railCenter[0], 0.06, railCenter[2]], [6.1, 0.12, 1.5], 0.95, LINE_STYLE_NEUTRAL, 0.5);

  const normGaugeOriginX = railCenter[0] + 3.45;
  const normBarScale = 0.52;
  const ztBarH = clamp(state.zt16dNorm * normBarScale, 0.08, 2.2);
  const ecBarH = clamp(state.expectedEmbed16dNorm * normBarScale, 0.06, normBarScale);
  const anchorBarH = clamp(top1AnchorNorm * normBarScale, 0.08, normBarScale);
  solids.push({
    cx: normGaugeOriginX,
    cy: 0.12 + ztBarH * 0.5,
    cz: railCenter[2] - 0.36,
    ex: 0.22,
    ey: ztBarH,
    ez: 0.22,
    cellFamily: CELL_MOE_AMBER,
    bayId: 5,
  });
  solids.push({
    cx: normGaugeOriginX,
    cy: 0.12 + ecBarH * 0.5,
    cz: railCenter[2],
    ex: 0.22,
    ey: ecBarH,
    ez: 0.22,
    cellFamily: CELL_ACTIVATION_GREEN,
    bayId: 5,
  });
  solids.push({
    cx: normGaugeOriginX,
    cy: 0.12 + anchorBarH * 0.5,
    cz: railCenter[2] + 0.36,
    ex: 0.22,
    ey: anchorBarH,
    ez: 0.22,
    cellFamily: CELL_WEIGHT_BLUE,
    bayId: 5,
  });
  // Unit-norm `||x||_2 = 1.000` horizontal reference datum line across the 3 gauge bars
  lines.pushSegment(
    [normGaugeOriginX - 0.25, 0.12 + normBarScale, railCenter[2] - 0.55],
    [normGaugeOriginX - 0.25, 0.12 + normBarScale, railCenter[2] + 0.55],
    1.25,
    LINE_STYLE_BF16_GOLD,
    0.8,
  );
  boundPoints.push([normGaugeOriginX + 0.25, 0.12 + ztBarH, railCenter[2] + 0.55]);

  const a04Pick = encodeSigmaPickMetadata({
    viewId: 'representation',
    role: 'unfold_vector',
    partId: 'repr_a04_norm_strip',
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    gridCols: dE,
    gridRows: 3,
    tensorKey: 'a04_full_16d_norm_rail',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPickBoxWithMeta(ctx, packSigmaPickBoxFromFrame(a04Frame, a04Pick), {
    partId: 'repr_a04_norm_strip',
    viewId: 'representation',
    role: 'unfold_vector',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    streamBranch: 'C',
    tokenIndex: top1TokId,
    stepIndex: state.stepIndex,
    semanticTag: a04Pick.semanticTag ?? 'view=representation;role=unfold_vector',
    title: 'A-04 Full-16D Norm & Live rho_3 Rail',
    summary:
      'True 16D norms alongside live per-vector retained energy rho_3(x) and 18.75% isotropic reference (3/16).',
    badge: `||E_tilde|| = ${formatSigmaFixed(top1AnchorNorm, 3)}`,
    metrics: [
      { label: '||z_t||_2 (16D)', value: formatSigmaFixed(state.zt16dNorm, 4) },
      { label: '||e_c||_2 (16D)', value: formatSigmaFixed(state.expectedEmbed16dNorm, 4) },
      { label: '||E_tilde_v||_2 (16D)', value: formatSigmaFixed(top1AnchorNorm, 4) },
      { label: 'rho_3(z_t) / rho_3(e_c)', value: `${formatPct(projectedZt.retainedEnergyRho3)} / ${formatPct(projectedEc.retainedEnergyRho3)}` },
    ],
    cellGrid: a04Grid,
  });

  // Stage 3 Landmarks (7/7 visible with explicit perimeter align hints fanned cleanly outside the sphere)
  landmarks.push(
    {
      id: 'repr_lm_zone2_sphere',
      label: 'Zone 2: Unit Sphere S^15 (R=1.0)',
      sublabel: `Top-${projectedAnchors.length} linear B^3 anchors · 0 S^2 re-norm`,
      world: [-S * 0.88, origin[1] + S * 0.56, 0.0],
      partId: projectedAnchors.length > 0 ? 'repr_sphere_anchor_0' : undefined,
      tone: 'default',
      align: 'left',
      tier: 'primary',
    },
    {
      id: 'repr_lm_zone1_ambient',
      label: 'Zone 1: Ambient R^16 (R=1.65)',
      sublabel: `Noise shell sigma*sqrt(3)=${formatSigmaFixed(projectedNoiseRms, 2)}`,
      world: [ambientR * 0.68, origin[1] + ambientR * 0.62, -0.45],
      partId: 'repr_sphere_zt',
      tone: 'gold',
      align: 'right',
      tier: 'primary',
    },
    {
      id: 'repr_lm_zone3_ec',
      label: 'Zone 3: e_c in B^16',
      sublabel: `||e_c||=${formatSigmaFixed(state.expectedEmbed16dNorm, 3)} · rho_3=${formatPct(projectedEc.retainedEnergyRho3)}`,
      world: [ecWorld[0], ecWorld[1], ecWorld[2]],
      partId: 'repr_sphere_ec',
      tone: 'cyan',
      align: 'right',
      tier: 'primary',
    },
    {
      id: 'repr_lm_zt',
      label: 'Noisy z_t (Ambient)',
      sublabel: `||z_t||=${formatSigmaFixed(state.zt16dNorm, 2)} · rho_3=${formatPct(projectedZt.retainedEnergyRho3)}`,
      world: [ztWorld[0], ztWorld[1], ztWorld[2]],
      partId: 'repr_sphere_zt',
      tone: 'gold',
      align: 'right',
      tier: 'primary',
    },
    {
      id: 'repr_lm_rms_ring',
      label: 'RMS projected radius sqrt(3/16) = 0.4330',
      sublabel: 'NOT arith mean · iso 3/16 = 18.75%',
      world: [origin[0] - rmsR * 0.9, origin[1], origin[2] + rmsR * 0.44],
      tone: 'gold',
      align: 'left',
      tier: 'primary',
    },
    {
      id: 'repr_lm_a04_rail',
      label: 'A-04 Full-16D Norm Strip',
      sublabel: `||E_tilde||=${formatSigmaFixed(top1AnchorNorm, 3)} · ref 18.75%`,
      world: [railCenter[0], 0.16, railCenter[2] + 0.78],
      partId: 'repr_a04_norm_strip',
      tone: 'default',
      align: 'bottom',
      tier: 'detail',
    },
  );

  if (a68Summary !== null) {
    landmarks.push({
      id: 'repr_lm_a68',
      label: `A-68 ${formatRegKindLabel(a68Summary.regKind)} Repulsion`,
      sublabel: `err=${formatSmallScientific(a68Summary.maxUnitNormError)} · r_eff=${formatSigmaFixed(a68Summary.effectiveRank, 1)}`,
      world: [-S * 0.86, origin[1] - S * 0.62, 0.82],
      partId: 'repr_a68_repulsion_0',
      tone: 'cyan',
      align: 'left',
      tier: 'detail',
    });
  }

  if (dragPreview !== null && dragEcWorldForLandmark !== null) {
    const priorDeltaNorm = l2NormArray(dragPreview.logitPriorDelta);
    landmarks.push({
      id: 'repr_lm_a06_drag',
      label: 'A-06 Dual-Path Drag (Locked Q_3)',
      sublabel: `L0 d=${formatSigmaFixed(dragPreview.layer0DeltaNorm, 3)} · prior d=${formatSigmaFixed(priorDeltaNorm, 3)}`,
      world: [
        dragEcWorldForLandmark[0] + 0.3,
        dragEcWorldForLandmark[1] + 0.6,
        dragEcWorldForLandmark[2] + 0.25,
      ],
      partId: 'repr_drag_ec_ghost',
      tone: 'gold',
      align: 'top',
      tier: 'primary',
    });
  }

  calipers.push(
    {
      id: 'repr_cal_unit_radius',
      aWorld: origin,
      bWorld: [origin[0] + S, origin[1], origin[2]],
      label: 'Unit Sphere S^15 (R = 1.000)',
      partIds: ['repr_sphere_ec'],
    },
    {
      id: 'repr_cal_rms_radius',
      aWorld: origin,
      bWorld: [origin[0], origin[1], origin[2] + rmsR],
      label: 'RMS projected radius sqrt(3/16) = 0.4330',
      partIds: ['repr_sphere_ec'],
    },
  );
}

// ============================================================================
// PUBLIC SCENE BUILDER ENTRYPOINT (`buildSigmaRepresentationScene`)
// ============================================================================

/**
 * Build View 2 `Representation` (`128x128` `RG32F` atlas, `#F7F8FA` light editorial drafting table),
 * strictly rendering ONE stage at a time across the 3-stage `A-05` morph:
 *   - `'readout'`  — Exploded `d -> V -> d_e` hourglass, `Op-LogitPost`, MAP Shutter, `A-08`, `A-12`/`A-09`, `A-11`
 *   - `'unfold'`   — Live `A-05` `1 x 16` tensor-to-geometry morph + live `rho_3(x)` vs `18.75%` ref
 *   - `'geometry'` — 3-Zone Concentric Hypersphere (`B^3` honest anchors, `A-06` drag, `A-68` repulsion, `A-04` rail)
 */
export function buildSigmaRepresentationScene(
  session: SigmaSession,
  opts?: Partial<SigmaRepresentationSceneOptions>,
): SigmaSpatialScene {
  const stage: SigmaRepresentationStage =
    opts?.stage ?? DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.stage;
  const basisMode: SigmaBasisMode =
    opts?.basisMode ?? DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.basisMode;
  const defaultUnfoldForStage =
    stage === 'readout' ? 0.0 : stage === 'unfold' ? SIGMA_REPR_DEFAULT_UNFOLD_T : 1.0;
  const unfoldT =
    opts?.unfoldT !== undefined && Number.isFinite(opts.unfoldT)
      ? clamp(opts.unfoldT, 0.0, 1.0)
      : defaultUnfoldForStage;
  const topKFocus = clamp(
    Math.trunc(opts?.topKFocus ?? DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.topKFocus ?? MAX_TOP_K_FOCUS),
    1,
    MAX_TOP_K_FOCUS,
  );
  const progressiveK = clamp(
    Math.trunc(opts?.progressiveK ?? DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.progressiveK ?? 6),
    1,
    MAX_TOP_K_FOCUS,
  );
  const a11Enabled = opts?.showA11Proof ?? DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.showA11Proof ?? false;
  const a11ScaleC =
    opts?.a11ScaleC !== undefined && Number.isFinite(opts.a11ScaleC)
      ? clamp(opts.a11ScaleC, 0.0, 12.0)
      : (DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.a11ScaleC ?? 1.0);
  const a68Steps = clamp(
    Math.trunc(opts?.a68Steps ?? DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.a68Steps ?? 12),
    1,
    48,
  );

  const resolvedOpts: SigmaRepresentationSceneOptions = {
    stage,
    unfoldT,
    basisMode,
    modeDDraw: opts?.modeDDraw, candidateId: opts?.candidateId, inspectionStep: opts?.inspectionStep,
    ...(opts?.lockedBasis !== undefined ? { lockedBasis: opts.lockedBasis } : {}),
    slotIndex: opts?.slotIndex ?? DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.slotIndex ?? 0,
    showA11Proof: a11Enabled,
    a11ScaleC,
    progressiveK,
    ...(opts?.dragDeltaZ !== undefined ? { dragDeltaZ: opts.dragDeltaZ } : {}),
    ...(opts?.a68RegKind !== undefined ? { a68RegKind: opts.a68RegKind } : {}),
    a68Steps,
    topKFocus,
    ...(opts?.cameraViewDir !== undefined ? { cameraViewDir: opts.cameraViewDir } : {}),
    hoveredPartId: opts?.hoveredPartId ?? null,
    ...(opts?.branchId !== undefined ? { branchId: opts.branchId } : {}),
  };

  // Resolve live state (read-only: zero session/branch mutation)
  const state = resolveRepresentationState(session, resolvedOpts, stage === 'readout');
  const { weights } = state;
  const dE = weights.config.latentDim;

  // Compute or honor locked `FP64` orthonormal `Q_3` projection basis
  const hasDrag = isNonZeroFiniteVector(resolvedOpts.dragDeltaZ, dE);
  let basis: SigmaProjectionBasis3D;
  if (resolvedOpts.lockedBasis !== undefined) {
    basis = hasDrag && !resolvedOpts.lockedBasis.locked
      ? Object.freeze({ ...resolvedOpts.lockedBasis, locked: true })
      : resolvedOpts.lockedBasis;
  } else {
    const basisSourceVecs =
      basisMode === 'steering' ? state.steeringVectors : state.trajectoryVectors;
    basis = computeProjectionBasis3DFp64(
      basisMode,
      basisSourceVecs,
      basisMode === 'vocab_svd' ? weights.eTilde : undefined,
      { dim: dE, locked: hasDrag },
    );
  }

  // Strictly linear `Q_3` projections + live per-vector retained energy `rho_3(x)` (ZERO radial S^2 re-norm!)
  const ecProj3 = projectTo3D(state.expectedEmbedSlot, basis);
  const ztProj3 = projectTo3D(state.zTSlot, basis);
  const ecRho3 = computeRetainedEnergyRho3(state.expectedEmbedSlot, basis);
  const ztRho3 = computeRetainedEnergyRho3(state.zTSlot, basis);

  const projectedEc: SigmaProjectedVectorReadout = Object.freeze({
    id: 'ec_expected',
    label: 'e_c = p @ E_tilde',
    zone: 'expectation_ball_b16',
    projected3D: ecProj3,
    exact16dNorm: state.expectedEmbed16dNorm,
    projected3dNorm: Math.hypot(ecProj3[0], ecProj3[1], ecProj3[2]),
    retainedEnergyRho3: ecRho3,
    tokenId: state.argmaxTokenId,
    prob: state.argmaxProb,
  });

  const projectedZt: SigmaProjectedVectorReadout = Object.freeze({
    id: 'zt_noisy',
    label: 'z_t (Ambient)',
    zone: 'ambient_r16',
    projected3D: ztProj3,
    exact16dNorm: state.zt16dNorm,
    projected3dNorm: Math.hypot(ztProj3[0], ztProj3[1], ztProj3[2]),
    retainedEnergyRho3: ztRho3,
  });

  // `A-12`/`A-09` progressive accumulation + Top-K honest B^3 anchors (strictly linear `Q_3^T E_tilde_v`)
  const progressiveAccum = computeProgressiveAccumulation(
    state.probsSlot,
    weights.eTilde,
    progressiveK,
    { slotIndex: state.slotIndex, latentDim: dE, tokenDecoder: safeTokenLabel },
  );

  const anchorRankAccum =
    topKFocus <= progressiveAccum.topK
      ? progressiveAccum
      : computeProgressiveAccumulation(state.probsSlot, weights.eTilde, topKFocus, {
          slotIndex: state.slotIndex,
          latentDim: dE,
          tokenDecoder: safeTokenLabel,
        });

  const projectedAnchors: SigmaProjectedVectorReadout[] = [];
  const anchorRowScratch = new Float64Array(dE);
  const anchorCount = Math.min(topKFocus, anchorRankAccum.steps.length);
  for (let i = 0; i < anchorCount; i += 1) {
    const step = anchorRankAccum.steps[i]!;
    const eBase = step.tokenId * dE;
    for (let j = 0; j < dE; j += 1) {
      anchorRowScratch[j] = weights.eTilde[eBase + j]!;
    }
    const p3 = projectTo3D(anchorRowScratch, basis);
    const exact16d = l2NormArray(anchorRowScratch);
    projectedAnchors.push(
      Object.freeze({
        id: `anchor_${step.tokenId}`,
        label: safeTokenLabel(step.tokenId),
        zone: 'unit_sphere_s15',
        projected3D: p3,
        exact16dNorm: exact16d,
        projected3dNorm: Math.hypot(p3[0], p3[1], p3[2]),
        retainedEnergyRho3: computeRetainedEnergyRho3(anchorRowScratch, basis),
        tokenId: step.tokenId,
        prob: step.prob,
      }),
    );
  }

  // `A-11` Scaling-Homogeneity Nonlinearity Curve (`e_c(c)` vs linear ray `c * e_c(1)`)
  const a11Grid = buildA11Grid(a11ScaleC, state.expectedEmbed16dNorm);
  const a11Curve = evaluateScalingHomogeneityCurve(
    state.headLogitsSlot,
    state.outputPriorEnabled ? state.rawPriorLogitsSlot : null,
    weights.eTilde,
    a11Grid,
    dE,
  );

  // `A-06` Dual-Path Drag Preview (when `dragDeltaZ` is finite and non-zero)
  let dragPreview: SigmaDualPathDragPreviewResult | null = null;
  if (hasDrag && resolvedOpts.dragDeltaZ !== undefined) {
    dragPreview = previewDualPathDrag(
      {
        zT: state.zTAll,
        eFb: state.eFbAll,
        gamma: state.gamma,
        seqLen: state.blockSize,
        baseHeadLogits: state.headLogitsAll,
        disableOutputPrior: state.branch.policy.disableOutputPrior,
      },
      state.slotIndex,
      resolvedOpts.dragDeltaZ,
      weights,
      basis,
    );
  }

  // `A-68` On-Sphere Tangent Repulsion Probe (active in Stage 3 or when explicitly requested)
  const shouldRunA68 = stage === 'geometry' || resolvedOpts.a68RegKind !== undefined;
  let a68Probe: SigmaA68PackingProbeResult | null = null;
  let a68Summary: SigmaRepresentationA68Summary | null = null;
  if (shouldRunA68) {
    const regKind: SigmaA68RegKind =
      resolvedOpts.a68RegKind ?? DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS.a68RegKind ?? 'ms_susreg';
    a68Probe = getCachedA68PackingProbe(
      regKind,
      a68Steps,
      deriveSigmaSeed(state.branch.crnSeed, 'SIGMA_VIEW2_A68', weights.scale),
    );
    a68Summary = Object.freeze({
      regKind: a68Probe.regKind,
      steps: a68Probe.steps,
      maxUnitNormError: a68Probe.maxUnitNormErrorAcrossRun,
      effectiveRank: a68Probe.finalEffectiveRank,
      minPairwiseDist: a68Probe.finalMinPairwiseDist,
      meanPairwiseCosine: a68Probe.finalMeanPairwiseCosine,
    });
  }

  // Initialize frozen 5-pass builders + strictly `128x128` (`131,072 B`) `RG32F` atlas packer
  const atlasPacker = SigmaAtlasPacker.forView('representation');
  const solids = new SigmaSolidBufferBuilder();
  const lines = new SigmaLineBufferBuilder();
  const ribbons = new SigmaRibbonBufferBuilder();
  const sheets = new SigmaSheetBufferBuilder(atlasPacker);
  const flow = new SigmaFlatFlowBufferBuilder();
  const glass: GlassManifold[] = [];

  const ctx: StageBuildContext = {
    state,
    opts: resolvedOpts,
    unfoldT,
    basis,
    topKFocus,
    progressiveAccum,
    a11Curve,
    a11ScaleC,
    a11Enabled,
    projectedAnchors: Object.freeze(projectedAnchors),
    projectedEc,
    projectedZt,
    dragPreview,
    a68Probe,
    a68Summary,
    atlasPacker,
    solids,
    lines,
    ribbons,
    sheets,
    flow,
    glass,
    contacts: [],
    pickBoxes: [],
    pickMetaByPartId: {},
    landmarks: [],
    calipers: [],
    activeCellGrids: [],
    boundPoints: [],
  };

  // Strictly ONE stage visible cleanly at a time!
  switch (stage) {
    case 'readout':
      buildReadoutStage(ctx);
      break;
    case 'unfold':
      buildUnfoldStage(ctx);
      break;
    case 'geometry':
      buildGeometryStage(ctx);
      break;
  }

  // Finalize geometry bounds, camera preset, and back-to-front translucent depth sorting
  const bounds: AABB = computeSigmaBoundsFromPoints(ctx.boundPoints, 0.45);
  const stageDistanceScale = stage === 'readout' ? 0.89 : stage === 'unfold' ? 0.86 : 0.74;
  const cameraPreset = buildDefaultSigmaCameraPreset('representation', bounds, stageDistanceScale);
  const defaultCamPos = computeDefaultCameraPosFromPreset(cameraPreset);

  let initialCamPos: Vec3 = defaultCamPos;
  if (
    resolvedOpts.cameraViewDir !== undefined &&
    Number.isFinite(resolvedOpts.cameraViewDir[0]) &&
    Number.isFinite(resolvedOpts.cameraViewDir[1]) &&
    Number.isFinite(resolvedOpts.cameraViewDir[2]) &&
    Math.hypot(
      resolvedOpts.cameraViewDir[0],
      resolvedOpts.cameraViewDir[1],
      resolvedOpts.cameraViewDir[2],
    ) > 1e-6
  ) {
    const target: Vec3 = [
      (bounds.min[0] + bounds.max[0]) * 0.5,
      (bounds.min[1] + bounds.max[1]) * 0.5,
      (bounds.min[2] + bounds.max[2]) * 0.5,
    ];
    const dist = Math.hypot(
      defaultCamPos[0] - target[0],
      defaultCamPos[1] - target[1],
      defaultCamPos[2] - target[2],
    );
    const dir = normalize3(resolvedOpts.cameraViewDir);
    initialCamPos = add3(target, scale3(dir, dist));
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

  // Build immutable 9-axis `SigmaExecutionCoord`
  const committedLen = Math.max(
    state.branch.kvCache.committedLen,
    state.branch.kvCache.materializedLen,
  );
  const kvMaterializedLen = Math.min(state.branch.kvCache.materializedLen, committedLen);
  const coord = createExecutionCoord({
    modelScale: state.branch.modelScale,
    weightHash: weights.weightHash,
    mode: resolvedOpts.modeDDraw ? 'D' : state.branch.mode,
    windowIndex: state.branch.windowIndex,
    stepIndex: state.stepIndex,
    gamma: state.gamma,
    streamBranch: 'C',
    committedLen,
    kvMaterializedLen,
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: state.slotIndex,
    branchId: state.branch.branchId,
    trajectorySource: state.branch.trajectorySource,
  });

  // Provenance badges & concise top-strip summary metrics (zero forbidden strings!)
  const stageBadgeLabel =
    stage === 'readout'
      ? 'Stage 1/3 · Readout Hourglass'
      : stage === 'unfold'
        ? `Stage 2/3 · A-05 Unfold (t=${formatSigmaFixed(unfoldT, 2)})`
        : 'Stage 3/3 · 3-Zone 16D Sphere';

  const provenanceBadges: SigmaProvenanceBadge[] = [
    Object.freeze({
      id: 'repr_stage_badge',
      label: resolvedOpts.modeDDraw
        ? `A-60 · ${resolvedOpts.candidateId} · Draw ${state.stepIndex+1} · Token ${state.slotIndex+1}`
        : stageBadgeLabel,
      tone: 'canonical',
      detail: 'Single-canvas 3-stage A-05 morph on #F7F8FA drafting table (zero side-by-side overcrowding).',
    }),
    Object.freeze({
      id: 'repr_prior_badge',
      label: state.outputPriorEnabled
        ? 'Op-LogitPost ON (FP32 Prior)'
        : 'Op-LogitPost OFF (Head Only)',
      tone: state.outputPriorEnabled ? 'canonical' : 'impl_diff',
      ledgerId: 'S5',
      detail: state.outputPriorEnabled
        ? 'Default-ON FP32 Gaussian matched filter (alpha/sigma^2) z_t E_tilde^T upstream of terminal MAP argmax.'
        : 'replaid_disable_output_prior=true ablates the Gaussian matched-filter prior.',
    }),
    Object.freeze({
      id: 'repr_shutter_badge',
      label: state.terminalMapBypassed
        ? 'Paper-Optimal MAP Bypass'
        : 'HF Eager (discards softmax@E + U)',
      tone: state.terminalMapBypassed ? 'canonical' : 'impl_diff',
      ledgerId: 'S13',
      detail: state.terminalMapBypassed
        ? 'Takes terminal argmax directly from posterior logits without redundant softmax, pE, or U-branch.'
        : 'Shipped HF generate() computes full softmax@E and U-branch on terminal step before discarding.',
    }),
    Object.freeze({
      id: 'repr_q3_honesty_badge',
      label: `FP64 Q_3 (${formatBasisModeLabel(basis.mode)}) · 0 S^2 Re-Norm`,
      tone: 'derived',
      detail: `${SIGMA_ZERO_S2_RENORM_PLAQUE}; ${SIGMA_RMS_PROJECTED_RADIUS_LABEL}`,
    }),
  ];

  if (a68Summary !== null) {
    provenanceBadges.push(
      Object.freeze({
        id: 'repr_a68_badge',
        label: `A-68 ${formatRegKindLabel(a68Summary.regKind)} · err ${formatSmallScientific(a68Summary.maxUnitNormError)}`,
        tone: 'lawful_probe',
        detail: 'Tangent-projected repulsion on T_{e_v} S^15 with mandatory unit-sphere retraction after every step.',
      }),
    );
  }

  if (dragPreview !== null) {
    provenanceBadges.push(
      Object.freeze({
        id: 'repr_a06_badge',
        label: 'A-06 Dual-Path Preview (Locked Q_3)',
        tone: 'derived',
        detail: `L0 ||delta h^(0)||_2 = ${formatSigmaFixed(dragPreview.layer0DeltaNorm, 4)}, Op-LogitPost ||delta l||_2 = ${formatSigmaFixed(l2NormArray(dragPreview.logitPriorDelta), 4)}.`,
      }),
    );
  }

  const summaryMetrics: SigmaSummaryMetric[] = [
    Object.freeze({
      label: 'Stage',
      value:
        stage === 'readout'
          ? '1/3 Readout'
          : stage === 'unfold'
            ? `2/3 Unfold (${formatSigmaFixed(unfoldT, 2)})`
            : '3/3 Geometry',
    }),
    Object.freeze({
      label: 'Argmax',
      value: `"${state.argmaxTokenText}" (${formatSigmaFixed(state.argmaxProb, 3)})`,
    }),
    Object.freeze({
      label: '||e_c||_2 (16D)',
      value: `${formatSigmaFixed(state.expectedEmbed16dNorm, 3)} <= 1`,
      tone: 'emerald',
    }),
    Object.freeze({
      label: 'rho_3(e_c)',
      value: `${formatPct(ecRho3)} (ref 18.75%)`,
      tone: 'cobalt',
    }),
    Object.freeze({
      label: 'rho_3(z_t)',
      value: `${formatPct(ztRho3)} (ref 18.75%)`,
      tone: 'oxide',
    }),
    Object.freeze({
      label: 'Op-LogitPost',
      value: state.outputPriorEnabled
        ? `ON (||prior||=${formatSigmaFixed(state.priorLogitNorm, 2)})`
        : 'OFF (0.00)',
      tone: state.outputPriorEnabled ? 'ochre' : 'muted',
    }),
  ];

  // Optional active hovered cell popover for hovered part
  let activeCellPopover: CellPopoverSpec | null = null;
  if (resolvedOpts.hoveredPartId !== null && resolvedOpts.hoveredPartId !== undefined) {
    const hoveredMeta = ctx.pickMetaByPartId[resolvedOpts.hoveredPartId];
    if (hoveredMeta?.popover !== undefined) {
      activeCellPopover = hoveredMeta.popover;
    }
  }

  const viewData: RepresentationViewTelemetry = Object.freeze({
    kind: 'representation',
    stage,
    unfoldT,
    slotIndex: state.slotIndex,
    gamma: state.gamma,
    alpha: state.alpha,
    sigma: state.sigma,
    outputPriorEnabled: state.outputPriorEnabled,
    terminalMapBypassed: state.terminalMapBypassed,
    basis,
    isotropicRho3Ref: ISOTROPIC_RHO3_REF,
    rmsProjectedRadiusLabel: SIGMA_RMS_PROJECTED_RADIUS_LABEL,
    zeroRadialS2Renorm: true,
    topKFocus,
    argmaxTokenId: state.argmaxTokenId,
    argmaxTokenText: state.argmaxTokenText,
    argmaxProb: state.argmaxProb,
    entropyNats: state.entropyNats,
    headLogitNorm: state.headLogitNorm,
    priorLogitNorm: state.priorLogitNorm,
    expectedEmbed16dNorm: state.expectedEmbed16dNorm,
    zt16dNorm: state.zt16dNorm,
    ecRetainedEnergyRho3: ecRho3,
    ztRetainedEnergyRho3: ztRho3,
    projectedAnchors: ctx.projectedAnchors,
    projectedEc,
    projectedZt,
    a11Enabled,
    a11ScaleC,
    a11Curve,
    progressiveAccum,
    dragPreview,
    a68Summary,
  });

  return Object.freeze({
    viewId: 'representation',
    coord,
    bounds,
    cameraPreset,
    solids: solidsBuf,
    solidCount,
    lines: linesBuf,
    lineCount,
    ribbons: ribbonsBuf,
    ribbonCount,
    glass,
    floor: { y: -0.035, contacts: ctx.contacts },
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
    pickBoxes: Object.freeze(ctx.pickBoxes),
    pickMetaByPartId: Object.freeze(ctx.pickMetaByPartId),
    landmarks: Object.freeze(ctx.landmarks),
    calipers: Object.freeze(ctx.calipers),
    provenanceBadges: Object.freeze(provenanceBadges),
    summaryMetrics: Object.freeze(summaryMetrics),
    viewData,
    sortTranslucentForCamera,
    ...(ctx.activeCellGrids.length > 0
      ? { activeCellGrids: Object.freeze(ctx.activeCellGrids) }
      : {}),
    ...(activeCellPopover !== null ? { activeCellPopover } : {}),
  });
}
