/**
 * View 3 `Steering & Samplers` — 4-Subtab Editorial Lab 3D Scene Builder
 * (`src/sigma/scene/steeringScene.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md`
 *   (§4.4, §4.5, §10.4, §11.1 View 3, §11.3 Act III, §12, §13.3).
 *
 * True-3D WebGL2 Editorial Drafting-Table Stage (`#F7F8FA`, `128x64` `RG32F` Atlas = `64 KiB`):
 *   1. Four Subtabs (`cfg | score_temp | self_cond | sampler`) sharing continuous spatial landmarks:
 *      - `cfg`: Highlights CFG ray `u = e_c - e_u`, Reachable Affine Steering Cone rooted at `e_c`
 *        clipped at `R_clip = 2.5` (unbounded mathematical cone vs. bounded UI `(w, tau)` slider box),
 *        exact 2D coplanar section circle `B^16 cap P_i` (`r_sec`), and `A-15` `e_c`/`e_u` plates.
 *      - `score_temp`: Highlights Score-Temp ray `v = e_c - z_t / alpha_t`, exact ray-sphere exit
 *        marker `s_max(d)` where the cone escapes `B^16`, live ambient `||e_hat(w, tau)||_2` readout,
 *        and dual `U1/U2` sign-flip threshold telemetry (`U1: tau < kappa`, `U2: tau < eta`).
 *      - `self_cond`: Highlights the elevated emerald `e_fb <- e_c` siphon capturing unsteered `e_c`
 *        STRICTLY BEFORE CFG/ST (`e_fb === e_c`, NEVER `e_hat`), exclusion barrier from `e_hat`,
 *        and `A-17` zero-halving contraction-row counts (`L'`, `2L'`, `2L'`, `3L'`).
 *      - `sampler`: Highlights the `A-41` CRN `U1 / U2 / U3` 3D Trajectory Comparator from the exact
 *        same `z_1` seed projected linearly via `FP64` `Q_3` — strictly piecewise-linear segments
 *        (`U1` DDPM / `U2` DDIM) and discrete jump stems (`U3` Phased DMD Paper Alg. 3 `M` vs. HF `M+1`),
 *        NEVER cubic splines.
 *   2. Director Addendum Guard #5 Degenerate-Rank Gate (`2 | 1 | 0`):
 *      - Runs `analyzeSteeringConeAndDisk2D(...)` exposing exact `rank`, `kappa_2(B)`, and `canInvert2D`.
 *      - When `rank < 2` or ill-conditioned, cleanly degrades to a 1D active ray (`rank = 1`) or
 *        fixed-point halo (`rank = 0`) without crashing or fabricating a 2D cone fan.
 *   3. `A-15` 3-Plate (+ `e_hat`) `RG32F` Assembly:
 *      - Cleanly elevated horizontal `1 x 16` `RG32F` plates (`e_c`, `e_u`, `z_t / alpha_t`, `e_hat`)
 *        packed into the `128x64` (`65,536 B`) atlas with `0` collisions and binary `G in {0.0, 1.0}`.
 *
 * Locked Engineering & Scientific Guards:
 *   - 100% clean-room pure headless TypeScript: ZERO DOM, WebGL execution, Node built-ins, or `Math.random()`.
 *   - ZERO edits to `src/render/*`, `src/shared/*`, or `src/scene/*`; strictly allowed shared imports only.
 *   - ZERO session or KV cache mutation (strictly read-only views).
 *   - ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` in any landmark, badge, callout, tooltip, or pick string.
 *   - NEVER calls the cone a "reflex cone" and NEVER claims it is universally exterior to `B^16`.
 */

import {
  add3,
  dot3,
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
  FRAME_XY_AXES,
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
  assembleLayer0Continuous,
  runBackboneForward,
  runModeAPrimeWindow,
  runModeAWindow,
  type SigmaModeATraceResult,
} from '../forward';
import { createSigmaPrng, deriveSigmaSeed } from '../prng';
import { denseReadoutFp64Acc } from '../readout';
import {
  alphaFromGammaFp64,
  buildPhasedDmdGrid,
  buildTimeGrid,
  checkSignFlip,
  sigmaFromGammaFp64,
} from '../schedule';
import type { SigmaBranchState, SigmaSession } from '../session';
import {
  createExecutionCoord,
  SIGMA_STEERING_CLIP_RADIUS,
} from '../spec';
import {
  analyzeSteeringConeAndDisk2D,
  computeAffineSteering,
  computeProjectionBasis3DFp64,
  computeRetainedEnergyRho3,
  getA17SoftmaxRowCount,
  projectTo3D,
  RMS_PROJECTED_RADIUS_16D,
  SIGMA_LATENT_DIM,
  type SigmaSteeringConeAndDiskAnalysis,
} from '../steering';
import type {
  SigmaDmdVariant,
  SigmaKvCacheSlab,
  SigmaProjectionBasis3D,
  SigmaSamplerKind,
  SigmaTimeGridKind,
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
  RIBBON_COLOR_CYAN,
  RIBBON_COLOR_EMERALD,
  RIBBON_COLOR_PERIWINKLE,
  RIBBON_KIND_ARROW_NEG_X,
  RIBBON_KIND_ARROW_POS_X,
  RIBBON_KIND_BOX,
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
  SHEET_ROLE_WEIGHT,
  SIGMA_COLORS,
  SIGMA_PIECEWISE_LINEAR_PLAQUE,
  SIGMA_RMS_PROJECTED_RADIUS_LABEL,
  SIGMA_STEERING_CONE_LABEL,
  SigmaAtlasPacker,
  SigmaFlatFlowBufferBuilder,
  SigmaLineBufferBuilder,
  SigmaRibbonBufferBuilder,
  SigmaSheetBufferBuilder,
  SigmaSolidBufferBuilder,
  withSigmaAlpha,
} from './provenance';
import {
  DEFAULT_SIGMA_STEERING_SCENE_OPTIONS,
  type SigmaPickBoxMeta,
  type SigmaProvenanceBadge,
  type SigmaSamplerTrackSummary,
  type SigmaSpatialScene,
  type SigmaSteeringSceneOptions,
  type SigmaSteeringSubtab,
  type SigmaSummaryMetric,
  type SteeringViewTelemetry,
} from './types';

// ============================================================================
// FROZEN GEOMETRIC, PART-ID & EDITORIAL CONSTANTS FOR VIEW 3 `STEERING`
// ============================================================================

/** Canonical pickable part IDs for View 3 `Steering & Samplers`. */
export const SIGMA_STEERING_PART_IDS = Object.freeze({
  cone: 'steering_cone',
  coneBoundedBox: 'steering_cone_bounded',
  sphereUnit: 'steering_unit_sphere',
  pointEc: 'steering_ec',
  pointEu: 'steering_eu',
  pointZOverAlpha: 'steering_z_over_alpha',
  pointEHat: 'steering_ehat',
  exitMarker: 'steering_sphere_exit',
  siphonEFb: 'steering_efb_siphon',
  a17Plinth: 'steering_a17_rows',
  plateEc: 'steering_a15_plate_ec',
  plateEu: 'steering_a15_plate_eu',
  plateZOverAlpha: 'steering_a15_plate_z_alpha',
  plateEHat: 'steering_a15_plate_ehat',
  trackU1: 'steering_track_u1',
  trackU2: 'steering_track_u2',
  trackU3: 'steering_track_u3',
} as const);

/** Default finite 3D cone clipping shell radius (`R_clip = 2.5`). */
export const SIGMA_STEERING_DEFAULT_R_CLIP = SIGMA_STEERING_CLIP_RADIUS;

/** World-space center of the primary 3D unit sphere & steering cone stage. */
export const SIGMA_STEERING_SPHERE_ORIGIN: Vec3 = Object.freeze([0.0, 2.55, 0.0]);

/** World-unit radius of the unit sphere `S^15` (`R = 1.0`). */
export const SIGMA_STEERING_WORLD_SCALE = 1.55 as const;

/** World-space origin & scale of the dedicated right-wing `A-41` CRN sampler stage. */
const SAMPLER_STAGE_ORIGIN: Vec3 = Object.freeze([6.55, 2.4, -0.65]);
const SAMPLER_STAGE_SCALE = 1.05;

/** World-space destination of the elevated emerald `e_fb <- e_c` siphon bay. */
const SIPHON_BAY_CENTER: Vec3 = Object.freeze([-4.65, 3.15, -0.65]);

/** Number of reverse transitions for `U1`/`U2` and distillation phases `M` for `U3` in CRN `A-41`. */
const CRN_SAMPLER_STEPS = 6;
const CRN_DMD_PHASES = 4;

/** Bounded LRU cache for read-only CRN `U1 / U2 / U3` comparator trajectories (`< 150 KiB`). */
const MAX_CRN_CACHE_ENTRIES = 8;

interface CachedCrnBundle {
  readonly blockSize: number;
  readonly timeGrid: SigmaTimeGridKind;
  readonly dmdVariant: SigmaDmdVariant;
  readonly traceU1: SigmaModeATraceResult;
  readonly traceU2: SigmaModeATraceResult;
  readonly traceU3: SigmaModeATraceResult;
  readonly dmdNumPasses: number;
  readonly dmdPassGammas: Float64Array;
}

const crnComparatorCache = new Map<string, CachedCrnBundle>();

// ============================================================================
// PURE FP64 / VEC3 / FORMATTING HELPERS (ZERO FORBIDDEN STRINGS)
// ============================================================================

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function l2NormArray(arr: ArrayLike<number>, start = 0, len = arr.length - start): number {
  let sumSq = 0.0;
  for (let i = 0; i < len; i += 1) {
    const x = arr[start + i]!;
    sumSq += x * x;
  }
  return Math.sqrt(sumSq);
}

function sanitizeUiText(text: string, fallback: string): string {
  const trimmed = text.replace(/[\r\n\t]+/g, ' ').trim();
  if (trimmed.length === 0 || findForbiddenSigmaString(trimmed) !== null) {
    return fallback;
  }
  return trimmed;
}

function formatPct(fraction: number, digits = 1): string {
  if (!Number.isFinite(fraction)) return '0.0%';
  return `${formatSigmaFixed(fraction * 100.0, digits)}%`;
}

function formatKappa(kappa: number | null): string {
  if (kappa === null || !Number.isFinite(kappa)) {
    return 'singular (1D fallback)';
  }
  if (kappa >= 1e3) {
    const exp = Math.floor(Math.log10(kappa));
    const mant = kappa / Math.pow(10, exp);
    return `${formatSigmaFixed(mant, 2)}e+${exp}`;
  }
  return formatSigmaFixed(kappa, 2);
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

function formatDmdVariantShort(variant: SigmaDmdVariant): string {
  return variant === 'paper_alg3_M'
    ? `Paper Alg. 3 (M=${CRN_DMD_PHASES})`
    : `HF generate (M+1=${CRN_DMD_PHASES + 1})`;
}

function formatTimeGridLabel(grid: SigmaTimeGridKind): string {
  switch (grid) {
    case 'G1_uniform_t':
      return 'G1 uniform-t';
    case 'G2_uniform_gamma':
      return 'G2 uniform-gamma';
    case 'G3_edm_sigma':
      return 'G3 EDM sigma';
  }
}

function formatSubtabLabel(subtab: SigmaSteeringSubtab): string {
  switch (subtab) {
    case 'cfg':
      return 'CFG';
    case 'score_temp':
      return 'Score Temp';
    case 'self_cond':
      return 'Self-Cond';
    case 'sampler':
      return 'Sampler';
  }
}

function toWorldOnSphere(origin: Vec3, scale: number, p3d: readonly [number, number, number]): Vec3 {
  return [
    origin[0] + p3d[0] * scale,
    origin[1] + p3d[1] * scale,
    origin[2] + p3d[2] * scale,
  ];
}

/**
 * Exact cancellation-free ray-sphere intersection in 3D: given `apex` with `||apex|| < radius`
 * and non-zero direction `dir`, returns the unique `s > 0` where `||apex + s * dir||_2 === radius`.
 */
function clipRayToBall3D(
  apex: readonly [number, number, number],
  dir: readonly [number, number, number],
  radius: number,
): Vec3 {
  const dirLen = Math.hypot(dir[0], dir[1], dir[2]);
  if (dirLen <= 1e-10 || !Number.isFinite(radius) || radius <= 0) {
    return [apex[0], apex[1], apex[2]];
  }
  const ux = dir[0] / dirLen;
  const uy = dir[1] / dirLen;
  const uz = dir[2] / dirLen;

  const apexSq = apex[0] * apex[0] + apex[1] * apex[1] + apex[2] * apex[2];
  const rSq = radius * radius;
  const gap = rSq - apexSq;
  if (gap <= 0) {
    const aLen = Math.sqrt(apexSq);
    const scale = aLen > 1e-10 ? radius / aLen : 0;
    return [apex[0] * scale, apex[1] * scale, apex[2] * scale];
  }
  const b = apex[0] * ux + apex[1] * uy + apex[2] * uz;
  const disc = Math.sqrt(b * b + gap);
  const s = b <= 0 ? -b + disc : gap / (b + disc);
  return [apex[0] + s * ux, apex[1] + s * uy, apex[2] + s * uz];
}

/**
 * Keeps `target` untouched if `||target||_2 <= radius`; otherwise clips along the ray
 * `apex -> target` onto the exact sphere `||x||_2 = radius`.
 */
function clipPointRadiallyFromApex3D(
  apex: readonly [number, number, number],
  target: readonly [number, number, number],
  radius: number,
): { readonly point: Vec3; readonly wasClipped: boolean } {
  const norm = Math.hypot(target[0], target[1], target[2]);
  if (norm <= radius + 1e-9) {
    return {
      point: [target[0], target[1], target[2]],
      wasClipped: false,
    };
  }
  const dir: readonly [number, number, number] = [
    target[0] - apex[0],
    target[1] - apex[1],
    target[2] - apex[2],
  ];
  const dLen = Math.hypot(dir[0], dir[1], dir[2]);
  if (dLen <= 1e-10) {
    const scale = radius / norm;
    return {
      point: [target[0] * scale, target[1] * scale, target[2] * scale],
      wasClipped: true,
    };
  }
  return {
    point: clipRayToBall3D(apex, dir, radius),
    wasClipped: true,
  };
}

/** Clamp a 3D point radially toward origin strictly inside `radius` for track framing. */
function clampNorm3D(
  p: readonly [number, number, number],
  maxRadius: number,
): { readonly point: Vec3; readonly wasClipped: boolean } {
  const norm = Math.hypot(p[0], p[1], p[2]);
  if (norm <= maxRadius || norm <= 1e-10) {
    return { point: [p[0], p[1], p[2]], wasClipped: false };
  }
  const scale = maxRadius / norm;
  return {
    point: [p[0] * scale, p[1] * scale, p[2] * scale],
    wasClipped: true,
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
  alpha = 0.45,
): void {
  if (!Number.isFinite(radius) || radius <= 0) return;
  const count = Math.max(6, Math.trunc(dashes));
  const uLen = Math.hypot(axisU[0], axisU[1], axisU[2]);
  const u: Vec3 = uLen > 1e-8 ? [axisU[0] / uLen, axisU[1] / uLen, axisU[2] / uLen] : [1, 0, 0];
  const proj = dot3(axisV, u);
  const vRaw: Vec3 = [axisV[0] - proj * u[0], axisV[1] - proj * u[1], axisV[2] - proj * u[2]];
  const vLen = Math.hypot(vRaw[0], vRaw[1], vRaw[2]);
  const v: Vec3 = vLen > 1e-8 ? [vRaw[0] / vLen, vRaw[1] / vLen, vRaw[2] / vLen] : [0, 0, 1];

  const step = (Math.PI * 2) / count;
  const arc = step * 0.54;
  for (let i = 0; i < count; i += 1) {
    const t0 = i * step;
    const t1 = t0 + arc;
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

function addBoundBox(
  boundPoints: Vec3[],
  cx: number,
  cy: number,
  cz: number,
  ex: number,
  ey: number,
  ez: number,
): void {
  const hx = ex * 0.5;
  const hy = ey * 0.5;
  const hz = ez * 0.5;
  boundPoints.push([cx - hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz + hz]);
}

function makeSheetCellGrid(
  frame: SheetFrame3D,
  cols: number,
  rows: number,
  values: Float32Array,
  format: 'signed' | 'prob',
  colDimLabel: string,
  rowDimLabel: string,
  colLabels: readonly string[],
  rowLabels: readonly string[],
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
    colLabels: [...colLabels],
    rowLabels: [...rowLabels],
  };
}

function makeReadOnlyKvView(kvCache: SigmaKvCacheSlab, materializedLen: number): SigmaKvCacheSlab {
  const clampedMat = clamp(Math.trunc(materializedLen), 0, kvCache.materializedLen);
  return {
    ...kvCache,
    materializedLen: clampedMat,
    committedLen: Math.max(clampedMat, kvCache.committedLen),
  };
}

function computeKvTokenDigest(kvCache: SigmaKvCacheSlab, len: number): number {
  const clamped = Math.max(0, Math.min(len, kvCache.tokenIds.length));
  let h = 0x811c9dc5 >>> 0;
  for (let i = 0; i < clamped; i += 1) {
    h = Math.imul(h ^ (kvCache.tokenIds[i]! >>> 0), 0x01000193) >>> 0;
  }
  return h;
}

// ============================================================================
// READ-ONLY LIVE STATE EXTRACTION (ZERO SESSION / BRANCH / KV MUTATION)
// ============================================================================

interface ResolvedSteeringState {
  readonly branch: SigmaBranchState;
  readonly weights: SigmaWeights;
  readonly blockSize: number;
  readonly slotIndex: number;
  readonly stepIndex: number;
  readonly timeGrid: SigmaTimeGridKind;
  readonly gammaT: number;
  readonly gammaS: number;
  readonly alphaT: number;
  readonly sigmaT: number;
  readonly eCondSlot: Float64Array;
  readonly eUncondSlot: Float64Array;
  readonly zTSlot: Float64Array;
  readonly eFbInSlot: Float64Array;
  readonly selfCondActive: boolean;
  readonly uncondSourceNote: string;
}

/**
 * Evaluates the genuine read-only unconditional Sigma branch (`U`: `cachedPrefixLen = 0`,
 * `kvCache = null`, `e_fb = 0`, `M2` self-attention) on `zTAll` at log-NSR `gammaT`.
 */
function runReadOnlyUncondExpectedEmbed(
  zTAll: Float64Array,
  gammaT: number,
  alphaT: number,
  sigmaT: number,
  blockSize: number,
  weights: SigmaWeights,
  disableOutputPrior: boolean,
): Float32Array {
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;

  const l0 = assembleLayer0Continuous(zTAll, null, gammaT, false, weights, {
    seqLen: blockSize,
    measureWeirDelta: false,
  });
  const maskU = buildSigmaAttentionMask({
    kind: 'M2',
    cachedPrefixLen: 0,
    blockSize,
  });
  const posU = new Int32Array(blockSize);
  for (let i = 0; i < blockSize; i += 1) {
    posU[i] = i;
  }
  const bbU = runBackboneForward({
    weights,
    inputHidden: l0.hUncond,
    mask: maskU,
    positionIds: posU,
    kvCache: null,
  });
  const readoutU = denseReadoutFp64Acc({
    hidden: bbU.finalHidden,
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT: zTAll,
    alphaT,
    sigmaT,
    seqLen: blockSize,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior,
    terminalMapBypass: false,
  });
  return readoutU.expectedEmbed;
}

function resolveSteeringState(
  session: SigmaSession,
  opts: SigmaSteeringSceneOptions,
): ResolvedSteeringState {
  const branch =
    opts.branchId !== undefined
      ? (session.getBranch(opts.branchId) ?? session.getActiveBranch())
      : session.getActiveBranch();
  const weights = session.getWeightsForScale(branch.modelScale);
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const V = cfg.vocabSize;
  const disableOutputPrior = branch.policy.disableOutputPrior;

  const trace = branch.lastModeATrace;
  if (
    trace !== undefined &&
    trace.steps.length > 0 &&
    trace.scale === weights.scale &&
    trace.weightHash === weights.weightHash
  ) {
    const blockSize = trace.blockSize;
    const slotIndex = clamp(Math.trunc(opts.slotIndex ?? 0), 0, Math.max(0, blockSize - 1));
    const stepIndex =
      branch.lastCoord.stepIndex >= 0 && branch.lastCoord.stepIndex < trace.steps.length
        ? branch.lastCoord.stepIndex
        : trace.steps.length - 1;
    const step = trace.steps[stepIndex]!;
    const gammaT = step.gammaT;
    const gammaS = step.gammaS < gammaT ? step.gammaS : gammaT - 1.0;
    const alphaT = step.alpha;
    const sigmaT = step.sigma;
    const zOff = slotIndex * dE;

    const eCondSlot = new Float64Array(dE);
    const zTSlot = new Float64Array(dE);
    const eFbInSlot = new Float64Array(dE);
    for (let j = 0; j < dE; j += 1) {
      eCondSlot[j] = step.eC[zOff + j]!;
      zTSlot[j] = step.zT[zOff + j]!;
      eFbInSlot[j] = step.eFbIn[zOff + j]!;
    }

    const eUncondSlot = new Float64Array(dE);
    let uncondSourceNote: string;
    if (step.eU !== null && step.eU.length >= zOff + dE) {
      for (let j = 0; j < dE; j += 1) {
        eUncondSlot[j] = step.eU[zOff + j]!;
      }
      uncondSourceNote = 'Captured live U-branch expectation from active Mode A trace';
    } else {
      const eUAll = runReadOnlyUncondExpectedEmbed(
        step.zT,
        gammaT,
        alphaT,
        sigmaT,
        blockSize,
        weights,
        disableOutputPrior,
      );
      for (let j = 0; j < dE; j += 1) {
        eUncondSlot[j] = eUAll[zOff + j]!;
      }
      uncondSourceNote = 'Exact read-only U-branch forward (kv=null, e_fb=0) for active z_t';
    }

    const selfCondActive = l2NormArray(eFbInSlot) > 1e-8;
    return {
      branch,
      weights,
      blockSize,
      slotIndex,
      stepIndex,
      timeGrid: trace.timeGrid,
      gammaT,
      gammaS,
      alphaT,
      sigmaT,
      eCondSlot,
      eUncondSlot,
      zTSlot,
      eFbInSlot,
      selfCondActive,
      uncondSourceNote,
    };
  }

  // Fallback when session has no `lastModeATrace` yet: deterministic, strictly read-only
  // mid-trajectory continuous step on the active weights & KV cache (ZERO session mutation).
  const blockSize = cfg.blockSize;
  const slotIndex = clamp(Math.trunc(opts.slotIndex ?? 0), 0, Math.max(0, blockSize - 1));
  const timeGrid: SigmaTimeGridKind = 'G2_uniform_gamma';
  const grid = buildTimeGrid(
    timeGrid,
    CRN_SAMPLER_STEPS,
    weights.bernsteinIncrements,
    weights.gammaBounds,
  );
  // Mid-step index 3 -> 4 has moderate alpha_t (~0.65-0.9) and clear dual U1/U2 sign-flip gap.
  const midIdx = Math.min(3, CRN_SAMPLER_STEPS - 1);
  const gammaT = grid.gammas[midIdx]!;
  const gammaS = grid.gammas[midIdx + 1]!;
  const alphaT = alphaFromGammaFp64(gammaT);
  const sigmaT = sigmaFromGammaFp64(gammaT);

  const prng = createSigmaPrng(
    deriveSigmaSeed(branch.crnSeed, 'SIGMA_VIEW3_LIVE_SNAPSHOT', weights.scale, branch.windowIndex),
  );
  const zTAll = new Float64Array(blockSize * dE);
  const eFbAll = new Float32Array(blockSize * dE);
  const seedTokens = [64, 75, 176, 70, 68, 131, 101, 135];

  for (let s = 0; s < blockSize; s += 1) {
    const tokId = seedTokens[s % seedTokens.length]! % V;
    const eBase = tokId * dE;
    const zBase = s * dE;
    for (let j = 0; j < dE; j += 1) {
      const eps = prng.nextGaussian();
      const anchor = weights.eTilde[eBase + j]!;
      zTAll[zBase + j] = alphaT * anchor + sigmaT * eps;
      eFbAll[zBase + j] = Math.fround(0.45 * anchor);
    }
  }

  const prefixLen = branch.kvCache.materializedLen;
  const l0 = assembleLayer0Continuous(zTAll, eFbAll, gammaT, true, weights, {
    seqLen: blockSize,
    measureWeirDelta: false,
  });
  const posC = new Int32Array(blockSize);
  for (let i = 0; i < blockSize; i += 1) {
    posC[i] = prefixLen + i;
  }
  const maskC = buildSigmaAttentionMask({
    kind: 'M2',
    cachedPrefixLen: prefixLen,
    blockSize,
  });
  const bbC = runBackboneForward({
    weights,
    inputHidden: l0.hCond,
    mask: maskC,
    positionIds: posC,
    kvCache: prefixLen > 0 ? makeReadOnlyKvView(branch.kvCache, prefixLen) : null,
  });
  const readoutC = denseReadoutFp64Acc({
    hidden: bbC.finalHidden,
    diffusionHead: weights.diffusionHead,
    eTilde: weights.eTilde,
    zT: zTAll,
    alphaT,
    sigmaT,
    seqLen: blockSize,
    hiddenSize: d,
    vocabSize: V,
    latentDim: dE,
    disableOutputPrior,
    terminalMapBypass: false,
  });

  const eUAll = runReadOnlyUncondExpectedEmbed(
    zTAll,
    gammaT,
    alphaT,
    sigmaT,
    blockSize,
    weights,
    disableOutputPrior,
  );

  const zOff = slotIndex * dE;
  const eCondSlot = new Float64Array(dE);
  const eUncondSlot = new Float64Array(dE);
  const zTSlot = new Float64Array(dE);
  const eFbInSlot = new Float64Array(dE);
  for (let j = 0; j < dE; j += 1) {
    eCondSlot[j] = readoutC.expectedEmbed[zOff + j]!;
    eUncondSlot[j] = eUAll[zOff + j]!;
    zTSlot[j] = zTAll[zOff + j]!;
    eFbInSlot[j] = eFbAll[zOff + j]!;
  }

  return {
    branch,
    weights,
    blockSize,
    slotIndex,
    stepIndex: midIdx,
    timeGrid,
    gammaT,
    gammaS,
    alphaT,
    sigmaT,
    eCondSlot,
    eUncondSlot,
    zTSlot,
    eFbInSlot,
    selfCondActive: true,
    uncondSourceNote: 'Exact read-only U-branch forward (kv=null, e_fb=0) on deterministic snapshot',
  };
}

// ============================================================================
// CACHED `A-41` CRN `U1 / U2 / U3` TRAJECTORY COMPARATOR (EXACT BACKBONE)
// ============================================================================

interface CrnTrajectoryVisualData {
  readonly tracks: readonly SigmaSamplerTrackSummary[];
  readonly u1Raw16D: readonly Float64Array[];
  readonly u2Raw16D: readonly Float64Array[];
  readonly u3Raw16D: readonly Float64Array[];
  /** For `U3` jump stems: per-transition clean prediction `e_hat_j` projected via `Q_3`. */
  readonly u3JumpPreds3D: readonly Vec3[];
  /** Per-step sign-flip flags for `U1` and `U2` transitions. */
  readonly u1StepFlipped: readonly boolean[];
  readonly u2StepFlipped: readonly boolean[];
}

function getOrRunCrnBundle(
  state: ResolvedSteeringState,
  w: number,
  tau: number,
  dmdVariant: SigmaDmdVariant,
): CachedCrnBundle {
  const { branch, weights, blockSize, timeGrid } = state;
  const prefixLen = branch.kvCache.materializedLen;
  const kvDigest = computeKvTokenDigest(branch.kvCache, prefixLen);
  const cacheKey = [
    weights.weightHash,
    branch.branchId,
    prefixLen,
    kvDigest,
    branch.windowIndex,
    branch.crnSeed >>> 0,
    blockSize,
    timeGrid,
    dmdVariant,
    branch.policy.disableOutputPrior ? '1' : '0',
    branch.policy.usePackedM3 ? '1' : '0',
    branch.policy.dmdSelfCondFlag,
    String(w),
    String(tau),
  ].join('|');

  const cached = crnComparatorCache.get(cacheKey);
  if (cached !== undefined) {
    return cached;
  }

  const dE = weights.config.latentDim;
  const totalLatent = blockSize * dE;
  const kvView = makeReadOnlyKvView(branch.kvCache, prefixLen);

  // Common Random Numbers (CRN): exact same Gaussian `z_1` seed and per-step noise tape across U1/U2/U3!
  const prng = createSigmaPrng(
    deriveSigmaSeed(branch.crnSeed, 'SIGMA_VIEW3_A41_CRN', weights.scale, branch.windowIndex),
  );
  const epsInit = new Float64Array(totalLatent);
  prng.fillGaussianF64(epsInit, 1.0);

  const stepNoises: Float64Array[] = new Array<Float64Array>(CRN_SAMPLER_STEPS);
  for (let i = 0; i < CRN_SAMPLER_STEPS; i += 1) {
    const buf = new Float64Array(totalLatent);
    prng.fillGaussianF64(buf, 1.0);
    stepNoises[i] = buf;
  }

  const traceU1 = runModeAWindow({
    weights,
    kvCache: kvView,
    policy: branch.policy,
    sampler: 'U1_ddpm',
    timeGrid,
    numSteps: CRN_SAMPLER_STEPS,
    blockSize,
    commitStride: blockSize,
    guidanceScale: w,
    scoreTemp: tau,
    useSelfCond: true,
    windowIndex: branch.windowIndex,
    initialZ: epsInit,
    stepNoises,
    commitAfterWindow: false,
    topK: 4,
  });

  const traceU2 = runModeAWindow({
    weights,
    kvCache: kvView,
    policy: branch.policy,
    sampler: 'U2_ddim',
    timeGrid,
    numSteps: CRN_SAMPLER_STEPS,
    blockSize,
    commitStride: blockSize,
    guidanceScale: w,
    scoreTemp: tau,
    useSelfCond: true,
    windowIndex: branch.windowIndex,
    initialZ: epsInit,
    commitAfterWindow: false,
    topK: 4,
  });

  const dmdGrid = buildPhasedDmdGrid(CRN_DMD_PHASES, weights.gammaBounds, dmdVariant);
  const zInitDmd = new Float64Array(totalLatent);
  for (let i = 0; i < totalLatent; i += 1) {
    zInitDmd[i] = epsInit[i]! * dmdGrid.initNoiseScale;
  }

  const traceU3 = runModeAPrimeWindow({
    weights,
    kvCache: kvView,
    policy: branch.policy,
    dmdVariant,
    numPhases: CRN_DMD_PHASES,
    blockSize,
    commitStride: blockSize,
    guidanceScale: 1.0,
    scoreTemp: 1.0,
    windowIndex: branch.windowIndex,
    initialZ: zInitDmd,
    stepNoises,
    commitAfterWindow: false,
    topK: 4,
  });

  const bundle: CachedCrnBundle = {
    blockSize,
    timeGrid,
    dmdVariant,
    traceU1,
    traceU2,
    traceU3,
    dmdNumPasses: dmdGrid.numPasses,
    dmdPassGammas: dmdGrid.passGammas,
  };

  if (crnComparatorCache.size >= MAX_CRN_CACHE_ENTRIES) {
    const oldestKey = crnComparatorCache.keys().next().value;
    if (oldestKey !== undefined) {
      crnComparatorCache.delete(oldestKey);
    }
  }
  crnComparatorCache.set(cacheKey, bundle);
  return bundle;
}

function extractSlotVec16(buf: Float64Array | Float32Array, slotIndex: number, dE: number): Float64Array {
  const out = new Float64Array(dE);
  const off = slotIndex * dE;
  for (let j = 0; j < dE; j += 1) {
    out[j] = buf[off + j]!;
  }
  return out;
}

function buildCrnTrajectoryVisualData(
  state: ResolvedSteeringState,
  w: number,
  tau: number,
  dmdVariant: SigmaDmdVariant,
  basis: SigmaProjectionBasis3D,
): CrnTrajectoryVisualData {
  const bundle = getOrRunCrnBundle(state, w, tau, dmdVariant);
  const dE = state.weights.config.latentDim;
  const slotIndex = clamp(state.slotIndex, 0, Math.max(0, bundle.blockSize - 1));

  const extractLinearTrack = (
    sampler: 'U1_ddpm' | 'U2_ddim',
    trace: SigmaModeATraceResult,
    label: string,
  ): {
    readonly summary: SigmaSamplerTrackSummary;
    readonly raw16D: Float64Array[];
    readonly stepFlipped: boolean[];
  } => {
    const raw16D: Float64Array[] = [];
    const points3D: Vec3[] = [];
    const stepGammas: number[] = [];
    const stepFlipped: boolean[] = [];

    let hasSignFlipStep = false;

    for (let i = 0; i < trace.steps.length; i += 1) {
      const st = trace.steps[i]!;
      const zSlot = extractSlotVec16(st.zT, slotIndex, dE);
      raw16D.push(zSlot);
      const p3 = projectTo3D(zSlot, basis);
      points3D.push([p3[0], p3[1], p3[2]]);
      stepGammas.push(st.gammaT);
      stepFlipped.push(st.signFlip.isSignFlipped);
      if (st.signFlip.isSignFlipped) {
        hasSignFlipStep = true;
      }
    }

    // Append final carried state `z_0` at `terminalGamma`
    const finalSlot = extractSlotVec16(trace.finalZT, slotIndex, dE);
    raw16D.push(finalSlot);
    const pFinal = projectTo3D(finalSlot, basis);
    points3D.push([pFinal[0], pFinal[1], pFinal[2]]);
    stepGammas.push(trace.terminalGamma);

    // Exact dual sign-flip status at the active `(gammaS, gammaT, tau)` pair
    const activeSignFlip = checkSignFlip(sampler, state.gammaS, state.gammaT, tau);
    if (activeSignFlip.isSignFlipped) {
      hasSignFlipStep = true;
    }

    const summary: SigmaSamplerTrackSummary = Object.freeze({
      sampler,
      label,
      dmdVariant: null,
      stepCount: trace.steps.length,
      points3D: Object.freeze(points3D),
      stepGammas: Object.freeze(stepGammas),
      signFlip: activeSignFlip,
      finalZtNorm: l2NormArray(finalSlot),
      hasSignFlipStep,
    });
    return { summary, raw16D, stepFlipped };
  };

  const u1 = extractLinearTrack('U1_ddpm', bundle.traceU1, 'U1 DDPM (Ancestral Piecewise-Linear)');
  const u2 = extractLinearTrack('U2_ddim', bundle.traceU2, 'U2 DDIM (Deterministic Piecewise-Linear)');

  // `U3` Phased DMD (`M` Paper Alg. 3 vs `M+1` HF generate) — discrete jump stems!
  const u3Raw16D: Float64Array[] = [];
  const u3Points3D: Vec3[] = [];
  const u3Gammas: number[] = [];
  const u3JumpPreds3D: Vec3[] = [];

  for (let j = 0; j < bundle.traceU3.steps.length; j += 1) {
    const st = bundle.traceU3.steps[j]!;
    const zSlot = extractSlotVec16(st.zT, slotIndex, dE);
    u3Raw16D.push(zSlot);
    const pz = projectTo3D(zSlot, basis);
    u3Points3D.push([pz[0], pz[1], pz[2]]);
    u3Gammas.push(st.gammaT);

    const ePredSlot = extractSlotVec16(st.eHat, slotIndex, dE);
    const pe = projectTo3D(ePredSlot, basis);
    u3JumpPreds3D.push([pe[0], pe[1], pe[2]]);
  }

  const u3FinalSlot = extractSlotVec16(bundle.traceU3.finalZT, slotIndex, dE);
  u3Raw16D.push(u3FinalSlot);
  const pU3Final = projectTo3D(u3FinalSlot, basis);
  u3Points3D.push([pU3Final[0], pU3Final[1], pU3Final[2]]);
  u3Gammas.push(bundle.traceU3.terminalGamma);

  const u3SignFlip = checkSignFlip('U3_phased_dmd', state.gammaS, state.gammaT, tau);
  const u3Label =
    dmdVariant === 'paper_alg3_M'
      ? `U3 Phased DMD · Paper Alg. 3 (M=${CRN_DMD_PHASES} Jump Stems)`
      : `U3 Phased DMD · HF generate (M+1=${CRN_DMD_PHASES + 1} Jump Stems)`;

  const u3Summary: SigmaSamplerTrackSummary = Object.freeze({
    sampler: 'U3_phased_dmd',
    label: u3Label,
    dmdVariant,
    stepCount: bundle.dmdNumPasses,
    points3D: Object.freeze(u3Points3D),
    stepGammas: Object.freeze(u3Gammas),
    signFlip: u3SignFlip,
    finalZtNorm: l2NormArray(u3FinalSlot),
    hasSignFlipStep: false,
  });

  return {
    tracks: Object.freeze([u1.summary, u2.summary, u3Summary]),
    u1Raw16D: u1.raw16D,
    u2Raw16D: u2.raw16D,
    u3Raw16D,
    u3JumpPreds3D,
    u1StepFlipped: u1.stepFlipped,
    u2StepFlipped: u2.stepFlipped,
  };
}

// ============================================================================
// PUBLIC SCENE BUILDER ENTRYPOINT (`buildSigmaSteeringScene`)
// ============================================================================

/**
 * Build View 3 `Steering & Samplers` (`128x64` `RG32F` Atlas = `64 KiB`, `#F7F8FA` Light Editorial)
 * across all 4 subtabs (`cfg | score_temp | self_cond | sampler`) with:
 *   - `A-14` Reachable Affine Steering Cone rooted at `e_c in B^16`, clipped at `R_clip = 2.5`,
 *     separating unbounded mathematical cone from bounded UI `(w, tau)` slider box and
 *     enforcing Guard #5 rank `2 | 1 | 0` + `kappa_2(B)` + 1D fallback;
 *   - Elevated emerald `e_fb <- e_c` siphon BEFORE CFG/ST + `A-17` zero-halving row counts;
 *   - `A-15` 3-plate (+ `e_hat`) `1 x 16` `RG32F` assembly;
 *   - `A-41` CRN `U1 / U2 / U3` 3D trajectory comparator (strictly piecewise-linear / jump stems)
 *     + exact dual `U1/U2` sign-flip threshold status.
 */
export function buildSigmaSteeringScene(
  session: SigmaSession,
  opts?: Partial<SigmaSteeringSceneOptions>,
): SigmaSpatialScene {
  const subtab: SigmaSteeringSubtab =
    opts?.subtab ?? DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.subtab;
  const rawW = opts?.w ?? DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.w;
  const rawTau = opts?.tau ?? DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.tau;
  const rawWMax = opts?.wMax ?? DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.wMax ?? 4.0;
  const rawTauMin = opts?.tauMin ?? DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.tauMin ?? 0.25;
  const rawRClip = opts?.rClip ?? DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.rClip ?? SIGMA_STEERING_DEFAULT_R_CLIP;

  const w = Number.isFinite(rawW) ? Math.max(1.0, rawW) : DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.w;
  const tau = Number.isFinite(rawTau)
    ? clamp(rawTau, 0.05, 1.0)
    : DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.tau;
  const wMax = Number.isFinite(rawWMax) ? Math.max(1.0, rawWMax) : 4.0;
  const tauMin = Number.isFinite(rawTauMin) ? clamp(rawTauMin, 0.05, 1.0) : 0.25;
  const rClip = Number.isFinite(rawRClip) ? Math.max(1.15, rawRClip) : SIGMA_STEERING_DEFAULT_R_CLIP;

  const samplerKind: SigmaSamplerKind =
    opts?.samplerKind ?? DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.samplerKind;

  const previewBranch =
    opts?.branchId !== undefined
      ? (session.getBranch(opts.branchId) ?? session.getActiveBranch())
      : session.getActiveBranch();
  const dmdVariant: SigmaDmdVariant =
    opts?.dmdVariant ??
    previewBranch.policy.dmdVariant ??
    DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.dmdVariant ??
    'paper_alg3_M';

  const resolvedOpts: SigmaSteeringSceneOptions = {
    subtab,
    w,
    tau,
    wMax,
    tauMin,
    rClip,
    samplerKind,
    dmdVariant,
    slotIndex: opts?.slotIndex ?? DEFAULT_SIGMA_STEERING_SCENE_OPTIONS.slotIndex ?? 0,
    ...(opts?.cameraViewDir !== undefined ? { cameraViewDir: opts.cameraViewDir } : {}),
    hoveredPartId: opts?.hoveredPartId ?? null,
    ...(opts?.branchId !== undefined ? { branchId: opts.branchId } : {}),
  };

  // 1. Resolve live read-only state (ZERO mutation to session/branch/KV)
  const state = resolveSteeringState(session, resolvedOpts);
  const { weights, blockSize, slotIndex } = state;
  const dE = weights.config.latentDim;
  const hovered = resolvedOpts.hoveredPartId ?? null;

  // 2. Exact FP64 Reachable Affine Steering Cone + 2D Coplanar Section Disk + Guard #5 Rank Gate
  const analysis: SigmaSteeringConeAndDiskAnalysis = analyzeSteeringConeAndDisk2D(
    state.eCondSlot,
    state.eUncondSlot,
    state.zTSlot,
    state.alphaT,
    wMax,
    tauMin,
    rClip,
    w,
    tau,
  );
  const { cone, disk } = analysis;

  // 3. Strictly orthonormal FP64 `Q_3` projection basis aligned to steering plane `span(u, v)` + `c_perp`
  const basisSourceVecs: Float64Array[] = [];
  if (cone.normU > 1e-12) basisSourceVecs.push(cone.rayU);
  if (cone.normV > 1e-12) basisSourceVecs.push(cone.rayV);
  basisSourceVecs.push(cone.eCond, cone.zOverAlpha);
  const basis = computeProjectionBasis3DFp64('steering', basisSourceVecs, weights.eTilde, {
    dim: SIGMA_LATENT_DIM,
  });

  // 4. Exact dual sign-flip threshold status & CRN `A-41` `U1 / U2 / U3` trajectories
  const activeSignFlip = checkSignFlip(samplerKind, state.gammaS, state.gammaT, tau);
  const crnData = buildCrnTrajectoryVisualData(state, w, tau, dmdVariant, basis);
  const trackU1 = crnData.tracks[0]!;
  const trackU2 = crnData.tracks[1]!;
  const trackU3 = crnData.tracks[2]!;

  // 5. Exact `A-17` zero-halving contraction-row counts for active `blockSize`
  const a17RowsUnguided = getA17SoftmaxRowCount(blockSize, {
    contractId: 'unguided_or_st',
    selfCondActive: true,
  });
  const a17RowsEmbCfgSc = getA17SoftmaxRowCount(blockSize, {
    contractId: 'emb_cfg_with_st',
    selfCondActive: true,
  });
  const a17RowsPrenormLcfgNoSc = getA17SoftmaxRowCount(blockSize, {
    contractId: 'prenorm_lcfg',
    selfCondActive: false,
  });
  const a17RowsPrenormLcfgSc = getA17SoftmaxRowCount(blockSize, {
    contractId: 'prenorm_lcfg',
    selfCondActive: true,
  });
  const a17RowsPrenormLtSc = getA17SoftmaxRowCount(blockSize, {
    contractId: 'prenorm_lt',
    selfCondActive: true,
  });
  const a17RowsPrenormLtEmbCfgSc = getA17SoftmaxRowCount(blockSize, {
    contractId: 'prenorm_lt_with_emb_cfg',
    selfCondActive: true,
  });

  // 6. Initialize 5 frozen pass builders + strictly `128x64` (`65,536 B`) `RG32F` atlas packer
  const atlasPacker = SigmaAtlasPacker.forView('steering');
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
  const boundPoints: Vec3[] = [];

  const registerPick = (box: PickBox, meta: SigmaPickBoxMeta): void => {
    pickBoxes.push(box);
    pickMetaByPartId[meta.partId] = meta;
  };

  // Subtab emphasis weights (keeps spatial landmarks continuous while foregrounding active subtab)
  const isCfgFocus = subtab === 'cfg';
  const isStFocus = subtab === 'score_temp';
  const isScFocus = subtab === 'self_cond';
  const isSamplerFocus = subtab === 'sampler';
  const coneEmphasis = isCfgFocus || isStFocus ? 1.0 : isScFocus ? 0.48 : 0.36;
  const siphonEmphasis = isScFocus ? 1.0 : 0.62;
  const samplerEmphasis = isSamplerFocus ? 1.0 : 0.44;

  // Drafting-table architectural ground frame (`#F7F8FA` stage discipline)
  lines.pushDashedFrameXZ(-5.6, -3.2, 8.2, 4.9, 0.0, LINE_STYLE_GUIDE, 0.28, 0.32, 0.2, 0.85);
  boundPoints.push([-5.2, 0.0, -2.6], [8.0, 4.4, 4.6]);

  // ============================================================================
  // ZONE A — UNIT SPHERE `S^15`, RMS RING, `R_clip = 2.5` & `A-14` STEERING CONE
  // ============================================================================
  const origin = SIGMA_STEERING_SPHERE_ORIGIN;
  const S = SIGMA_STEERING_WORLD_SCALE;
  const rmsR = RMS_PROJECTED_RADIUS_16D * S;
  const clipWorldR = rClip * S;

  // Translucent Unit Sphere `S^15` (`R = 1.0`, gentle editorial alpha `0.09`, back-to-front sorted)
  flow.pushSphereShell3D(
    origin,
    S,
    withSigmaAlpha(SIGMA_COLORS.unitSphereShell, isSamplerFocus ? 0.07 : 0.095),
    14,
    28,
    1,
  );
  // Clean equatorial & meridian wireframes on `S^15`
  lines.pushRing3D(origin, [1, 0, 0], [0, 0, 1], S, 56, 1.15, LINE_STYLE_NEUTRAL, 0.56);
  lines.pushRing3D(origin, [1, 0, 0], [0, 1, 0], S, 56, 0.9, LINE_STYLE_GUIDE, 0.38);
  lines.pushRing3D(origin, [0, 0, 1], [0, 1, 0], S, 56, 0.85, LINE_STYLE_GUIDE, 0.3);

  // Subtle orthonormal `Q_3` axes inside the sphere
  lines.pushSegment([origin[0] - S * 1.1, origin[1], origin[2]], [origin[0] + S * 1.1, origin[1], origin[2]], 0.85, LINE_STYLE_GUIDE, 0.36);
  lines.pushSegment([origin[0], origin[1] - S * 1.1, origin[2]], [origin[0], origin[1] + S * 1.1, origin[2]], 0.85, LINE_STYLE_GUIDE, 0.36);
  lines.pushSegment([origin[0], origin[1], origin[2] - S * 1.1], [origin[0], origin[1], origin[2] + S * 1.1], 0.85, LINE_STYLE_GUIDE, 0.36);

  // RMS Projected Radius Reference Ring (`sqrt(3/16) = 0.4330` — NEVER arithmetic mean!)
  lines.pushRing3D(origin, [1, 0, 0], [0, 0, 1], rmsR, 44, 1.35, LINE_STYLE_BF16_GOLD, 0.78);
  pushDashedRing3D(lines, origin, [1, 0, 0], [0, 1, 0], rmsR, 28, 0.9, LINE_STYLE_BF16_GOLD, 0.44);

  // Outer finite clipping shell `R_clip = 2.5` (airy dashed rings — zero muddy outer sphere!)
  pushDashedRing3D(lines, origin, [1, 0, 0], [0, 0, 1], clipWorldR, 56, 0.95, LINE_STYLE_GUIDE, 0.38);
  pushDashedRing3D(lines, origin, [1, 0, 0], [0, 1, 0], clipWorldR, 48, 0.9, LINE_STYLE_GUIDE, 0.3);

  // Pickable unit sphere shell anchor
  const spherePick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'sphere_anchor',
    partId: SIGMA_STEERING_PART_IDS.sphereUnit,
    slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: 'unit_sphere_s15',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPick(
    packSigmaPickBoxFromAabb(origin[0], origin[1] - S * 0.92, origin[2], 0.52, 0.28, 0.52, spherePick),
    {
      partId: SIGMA_STEERING_PART_IDS.sphereUnit,
      viewId: 'steering',
      role: 'sphere_anchor',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: spherePick.semanticTag ?? 'view=steering;role=sphere_anchor',
      title: 'Unit Sphere S^15 (R = 1.0) & RMS Projected Radius Ring',
      summary: `${SIGMA_RMS_PROJECTED_RADIUS_LABEL}. Outer dashed clipping shell marks R_clip = ${formatSigmaFixed(rClip, 2)}.`,
      badge: `r_sec = ${formatSigmaFixed(disk.rSec, 3)}`,
      metrics: [
        { label: 'Unit Sphere Radius', value: '1.000 (S^15 boundary)' },
        { label: 'RMS Projected Radius', value: '0.4330 (sqrt(3/16), NOT arithmetic mean)' },
        { label: '2D Section Disk r_sec', value: `${formatSigmaFixed(disk.rSec, 4)} (d_perp = ${formatSigmaFixed(disk.dPerp, 4)})` },
        { label: 'Cone Clip Radius R_clip', value: formatSigmaFixed(rClip, 2) },
      ],
    },
  );

  // Linear `FP64` `Q_3` projections of `e_c`, `e_u`, `z_t / alpha_t`, `e_hat` (ZERO radial S^2 re-norm!)
  const ec3D = projectTo3D(cone.eCond, basis);
  const eu3D = projectTo3D(cone.eUncond, basis);
  const zAlpha3DRaw = projectTo3D(cone.zOverAlpha, basis);
  const eHat3DRaw = projectTo3D(cone.eHat, basis);

  const zAlphaClipped = clipPointRadiallyFromApex3D(ec3D, zAlpha3DRaw, rClip);
  const eHatClipped = clipPointRadiallyFromApex3D(ec3D, eHat3DRaw, rClip);

  const ecWorld = toWorldOnSphere(origin, S, ec3D);
  const euWorld = toWorldOnSphere(origin, S, eu3D);
  const zAlphaWorld = toWorldOnSphere(origin, S, zAlphaClipped.point);
  const eHatWorld = toWorldOnSphere(origin, S, eHatClipped.point);

  const ecRho3 = computeRetainedEnergyRho3(cone.eCond, basis);
  const eHatRho3 = computeRetainedEnergyRho3(cone.eHat, basis);
  const zAlphaNorm16 = l2NormArray(cone.zOverAlpha);
  const euNorm16 = l2NormArray(cone.eUncond);

  // Build `A-14` Reachable Affine Steering Cone according to Guard #5 Rank (`2 | 1 | 0`)
  const coneCenterPts: Vec3[] = [ecWorld, eHatWorld];
  let boundedCornerWorld: Vec3 | null = null;
  if (analysis.rank === 2 && analysis.canInvert2D) {
    // 2D Coplanar Section Circle `B^16 cap P_i` in the exact `q_1-q_2` slice at `q_3 = ec3D[2]`
    const sectionCenterWorld: Vec3 = [origin[0], origin[1], origin[2] + ec3D[2] * S];
    if (disk.rSec > 1e-3) {
      lines.pushRing3D(
        sectionCenterWorld,
        [1, 0, 0],
        [0, 1, 0],
        disk.rSec * S,
        48,
        1.25,
        LINE_STYLE_ACTIVE,
        0.62 * coneEmphasis,
      );
      flow.pushDisk3D(
        sectionCenterWorld,
        [1, 0, 0],
        [0, 1, 0],
        disk.rSec * S,
        36,
        withSigmaAlpha(SIGMA_COLORS.expectationBallShell, 0.075 * coneEmphasis),
        2,
      );
    }

    // Outer Translucent Unbounded Mathematical Cone (`w >= 1, tau in (0, 1]`, clipped cleanly at `R_clip`)
    const u3D = projectTo3D(cone.rayU, basis);
    const v3D = projectTo3D(cone.rayV, basis);
    const u3Norm = Math.hypot(u3D[0], u3D[1], u3D[2]);
    const v3Norm = Math.hypot(v3D[0], v3D[1], v3D[2]);
    const uUnit3: readonly [number, number, number] =
      u3Norm > 1e-10 ? [u3D[0] / u3Norm, u3D[1] / u3Norm, u3D[2] / u3Norm] : [1, 0, 0];
    const vUnit3: readonly [number, number, number] =
      v3Norm > 1e-10 ? [v3D[0] / v3Norm, v3D[1] / v3Norm, v3D[2] / v3Norm] : [0, 1, 0];

    const fanSteps = 18;
    const outerRimWorld: Vec3[] = [];
    for (let i = 0; i <= fanSteps; i += 1) {
      const frac = i / fanSteps;
      const dir: readonly [number, number, number] = [
        (1.0 - frac) * uUnit3[0] + frac * vUnit3[0],
        (1.0 - frac) * uUnit3[1] + frac * vUnit3[1],
        (1.0 - frac) * uUnit3[2] + frac * vUnit3[2],
      ];
      const rim3 = clipRayToBall3D(ec3D, dir, rClip);
      const rimW = toWorldOnSphere(origin, S, rim3);
      outerRimWorld.push(rimW);
      if (i === 0 || i === fanSteps || i === Math.floor(fanSteps / 2)) {
        coneCenterPts.push(rimW);
      }
    }

    // Push unbounded mathematical cone fan via `FlatFlowRibbonsPass` (`pushConeFan3D`)
    flow.pushConeFan3D(
      ecWorld,
      outerRimWorld,
      withSigmaAlpha(SIGMA_COLORS.steeringConeFill, 0.28 * coneEmphasis),
      3,
      false,
    );

    // Outer mathematical cone ray borders (CFG ray `u` & Score-Temp ray `v`) + clip arc
    lines.pushSegment(
      ecWorld,
      outerRimWorld[0]!,
      isCfgFocus ? 2.3 : 1.55,
      LINE_STYLE_ACTIVE,
      0.94 * coneEmphasis,
    );
    lines.pushSegment(
      ecWorld,
      outerRimWorld[outerRimWorld.length - 1]!,
      isStFocus ? 2.3 : 1.55,
      LINE_STYLE_BF16_GOLD,
      0.94 * coneEmphasis,
    );
    for (let i = 0; i < outerRimWorld.length - 1; i += 2) {
      lines.pushSegment(
        outerRimWorld[i]!,
        outerRimWorld[i + 1]!,
        1.45,
        LINE_STYLE_BF16_GOLD,
        0.78 * coneEmphasis,
      );
    }

    // Distinct Inner Bounded UI Slider Box (`w in [1, w_max], tau in [tau_min, 1]`)
    const boundedRimWorld: Vec3[] = [];
    const edgeSamples = 8;
    // Edge 1: `w = w_max`, `tau` sweeping `1.0 -> tau_min`
    for (let i = 0; i <= edgeSamples; i += 1) {
      const t = i / edgeSamples;
      const tauSample = 1.0 + (tauMin - 1.0) * t;
      const steered = computeAffineSteering(
        cone.eCond,
        cone.eUncond,
        state.zTSlot,
        state.alphaT,
        wMax,
        tauSample,
      );
      const p3 = projectTo3D(steered.eHat, basis);
      const clipped = clipPointRadiallyFromApex3D(ec3D, p3, rClip);
      const wPt = toWorldOnSphere(origin, S, clipped.point);
      boundedRimWorld.push(wPt);
      if (i === edgeSamples) {
        boundedCornerWorld = wPt;
      }
    }
    // Edge 2: `tau = tau_min`, `w` sweeping `w_max -> 1.0`
    for (let i = 1; i <= edgeSamples; i += 1) {
      const t = i / edgeSamples;
      const wSample = wMax + (1.0 - wMax) * t;
      const steered = computeAffineSteering(
        cone.eCond,
        cone.eUncond,
        state.zTSlot,
        state.alphaT,
        wSample,
        tauMin,
      );
      const p3 = projectTo3D(steered.eHat, basis);
      const clipped = clipPointRadiallyFromApex3D(ec3D, p3, rClip);
      boundedRimWorld.push(toWorldOnSphere(origin, S, clipped.point));
    }

    // Distinct inner translucent wedge + crisp gold wire perimeter for UI-bounded box
    flow.pushConeFan3D(
      ecWorld,
      boundedRimWorld,
      withSigmaAlpha(SIGMA_COLORS.steeringBoundedFill, 0.36 * coneEmphasis),
      4,
      false,
    );
    const boundedOutline: Vec3[] = [ecWorld, ...boundedRimWorld];
    lines.pushPolyline3D(
      boundedOutline,
      2.0,
      LINE_STYLE_BF16_GOLD,
      0.96 * coneEmphasis,
      true,
    );

    if (boundedCornerWorld !== null) {
      const boundedPick = encodeSigmaPickMetadata({
        viewId: 'steering',
        role: 'steering_cone',
        partId: SIGMA_STEERING_PART_IDS.coneBoundedBox,
        slotIndex,
        streamBranch: 'C',
        stepIndex: state.stepIndex,
        tensorKey: 'steering_ui_bounded_box',
        weightHash: weights.weightHash,
        trajectorySource: state.branch.trajectorySource,
      });
      registerPick(
        packSigmaPickBoxFromAabb(
          boundedCornerWorld[0],
          boundedCornerWorld[1],
          boundedCornerWorld[2],
          0.32,
          0.32,
          0.32,
          boundedPick,
        ),
        {
          partId: SIGMA_STEERING_PART_IDS.coneBoundedBox,
          viewId: 'steering',
          role: 'steering_cone',
          layerIndex: weights.config.numHiddenLayers,
          slotIndex,
          streamBranch: 'C',
          tokenIndex: null,
          stepIndex: state.stepIndex,
          semanticTag: boundedPick.semanticTag ?? 'view=steering;role=steering_cone',
          title: 'Bounded UI Slider Box (w_max, tau_min Corner)',
          summary:
            'Finite UI-reachable slider region w in [1, w_max], tau in [tau_min, 1] distinguished from the unbounded mathematical cone (w >= 1, tau in (0, 1]).',
          badge: `w<=${formatSigmaFixed(wMax, 1)}, tau>=${formatSigmaFixed(tauMin, 2)}`,
          metrics: [
            { label: 'Max Guidance w_max', value: formatSigmaFixed(wMax, 2) },
            { label: 'Min Score Temp tau_min', value: formatSigmaFixed(tauMin, 3) },
            { label: 'Max (lambda_u, lambda_v)', value: `(${formatSigmaFixed((wMax - 1) / tauMin, 2)}, ${formatSigmaFixed(1 / tauMin - 1, 2)})` },
          ],
        },
      );
    }
  } else if (analysis.rank === 1) {
    // Guard #5 Rank-1 Fallback: strictly 1D active ray (or both opposing rays when u, v are antiparallel collinear)
    const uActive = cone.normU > 1e-7;
    const vActive = cone.normV > 1e-7;
    let uvDot = 0;
    if (uActive && vActive) {
      for (let j = 0; j < dE; j += 1) {
        uvDot += cone.rayU[j]! * cone.rayV[j]!;
      }
    }
    const isAntiparallel = uActive && vActive && uvDot < 0;
    const primaryDir16 = cone.normU >= cone.normV ? cone.rayU : cone.rayV;
    const primaryDir3 = projectTo3D(primaryDir16, basis);
    const rayEnd3 = clipRayToBall3D(ec3D, primaryDir3, rClip);
    const rayEndWorld = toWorldOnSphere(origin, S, rayEnd3);
    coneCenterPts.push(rayEndWorld);

    flow.pushRibbonStrip3D(
      [ecWorld, rayEndWorld],
      0.055,
      [0, 1, 0],
      withSigmaAlpha(SIGMA_COLORS.ochreWeir, 0.86 * coneEmphasis),
      true,
      4,
    );
    lines.pushSegment(ecWorld, rayEndWorld, 2.0, LINE_STYLE_BF16_GOLD, 0.92 * coneEmphasis);

    if (isAntiparallel) {
      const oppDir16 = cone.normU >= cone.normV ? cone.rayV : cone.rayU;
      const oppDir3 = projectTo3D(oppDir16, basis);
      const oppEnd3 = clipRayToBall3D(ec3D, oppDir3, rClip);
      const oppEndWorld = toWorldOnSphere(origin, S, oppEnd3);
      coneCenterPts.push(oppEndWorld);

      flow.pushRibbonStrip3D(
        [ecWorld, oppEndWorld],
        0.055,
        [0, 1, 0],
        withSigmaAlpha(SIGMA_COLORS.ochreWeir, 0.86 * coneEmphasis),
        true,
        4,
      );
      lines.pushSegment(ecWorld, oppEndWorld, 2.0, LINE_STYLE_BF16_GOLD, 0.92 * coneEmphasis);
    }
  } else {
    // Guard #5 Rank-0 Fallback: fixed-point halo strictly at `e_c`
    lines.pushRing3D(ecWorld, [1, 0, 0], [0, 1, 0], 0.24, 24, 1.5, LINE_STYLE_BF16_GOLD, 0.88);
  }

  // Exact Ray-Sphere Exit Marker `s_max(d)` along active steering displacement `d = e_hat - e_c`
  let exitWorld: Vec3 | null = null;
  if (cone.sphereExitParam !== null && Number.isFinite(cone.sphereExitParam) && cone.sphereExitParam >= 0) {
    const sMax = cone.sphereExitParam;
    const exit16 = new Float64Array(dE);
    for (let j = 0; j < dE; j += 1) {
      exit16[j] = cone.eCond[j]! + sMax * (cone.eHat[j]! - cone.eCond[j]!);
    }
    const exit3D = projectTo3D(exit16, basis);
    exitWorld = toWorldOnSphere(origin, S, exit3D);
    boundPoints.push(exitWorld);

    // Distinct interior segment `e_c -> x_exit` vs. exterior overshoot segment `x_exit -> e_hat`
    if (cone.escapesUnitBall) {
      lines.pushSegment(ecWorld, exitWorld, 1.7, LINE_STYLE_ACTIVE, 0.88);
      flow.pushRibbonStrip3D(
        [exitWorld, eHatWorld],
        0.044,
        [0, 1, 0],
        withSigmaAlpha(SIGMA_COLORS.stream2Oxide, 0.92),
        true,
        6,
      );
    } else {
      flow.pushRibbonStrip3D(
        [ecWorld, eHatWorld],
        0.044,
        [0, 1, 0],
        withSigmaAlpha(SIGMA_COLORS.emeraldSelfCond, 0.9),
        true,
        6,
      );
      lines.pushDashedSegment(eHatWorld, exitWorld, 0.08, 0.06, 1.25, LINE_STYLE_BF16_GOLD, 0.78);
    }

    // Crisp gold exit marker ring & diamond solid on the exact `S^15` crossing point
    solids.push({
      cx: exitWorld[0],
      cy: exitWorld[1],
      cz: exitWorld[2],
      ex: 0.14,
      ey: 0.14,
      ez: 0.14,
      cellFamily: CELL_MOE_AMBER,
      bayId: 2,
      highlight: hovered === SIGMA_STEERING_PART_IDS.exitMarker ? 1 : 0,
    });
    lines.pushRing3D(exitWorld, [1, 0, 0], [0, 1, 0], 0.18, 24, 1.4, LINE_STYLE_BF16_GOLD, 0.9);

    const exitPick = encodeSigmaPickMetadata({
      viewId: 'steering',
      role: 'steering_cone',
      partId: SIGMA_STEERING_PART_IDS.exitMarker,
      slotIndex,
      streamBranch: 'C',
      stepIndex: state.stepIndex,
      tensorKey: 'steering_sphere_exit',
      weightHash: weights.weightHash,
      trajectorySource: state.branch.trajectorySource,
    });
    registerPick(
      packSigmaPickBoxFromAabb(exitWorld[0], exitWorld[1], exitWorld[2], 0.34, 0.34, 0.34, exitPick),
      {
        partId: SIGMA_STEERING_PART_IDS.exitMarker,
        viewId: 'steering',
        role: 'steering_cone',
        layerIndex: weights.config.numHiddenLayers,
        slotIndex,
        streamBranch: 'C',
        tokenIndex: null,
        stepIndex: state.stepIndex,
        semanticTag: exitPick.semanticTag ?? 'view=steering;role=steering_cone',
        title: 'Exact Ray-Sphere Exit Marker s_max(d)',
        summary:
          'Exact unit-sphere crossing along e_c + s * (e_hat - e_c) proving the Reachable Affine Steering Cone intersects and can escape B^16.',
        badge: `s_max = ${formatSigmaFixed(sMax, 3)}`,
        metrics: [
          { label: 'Exit Parameter s_max(d)', value: formatSigmaFixed(sMax, 4) },
          { label: '16D ||x_exit||_2', value: formatSigmaFixed(l2NormArray(exit16), 4) },
          { label: '16D ||e_hat(w, tau)||_2', value: formatSigmaFixed(cone.normEHat, 4) },
          { label: 'Ball Status', value: cone.escapesUnitBall ? 'Escaped B^16 (||e_hat|| > 1)' : 'Inside B^16 (||e_hat|| <= 1)' },
        ],
      },
    );
  } else if (Math.hypot(eHatWorld[0] - ecWorld[0], eHatWorld[1] - ecWorld[1], eHatWorld[2] - ecWorld[2]) > 1e-4) {
    flow.pushRibbonStrip3D(
      [ecWorld, eHatWorld],
      0.044,
      [0, 1, 0],
      withSigmaAlpha(SIGMA_COLORS.stream2Oxide, 0.9),
      true,
      6,
    );
  }

  // Cone plane PickBox: thin oriented SheetFrame3D (`thickness = 0.06`) in the `q_1-q_2` XY plane
  // so clicking the open cone body picks `steering_cone` without ever occluding `e_c`, `e_hat`, or `exitMarker`!
  const coneBounds = computeSigmaBoundsFromPoints(coneCenterPts, 0.08);
  const coneCenter: Vec3 = [
    (coneBounds.min[0] + coneBounds.max[0]) * 0.5,
    (coneBounds.min[1] + coneBounds.max[1]) * 0.5,
    ecWorld[2],
  ];
  const coneExtentX = Math.max(0.45, coneBounds.max[0] - coneBounds.min[0]);
  const coneExtentY = Math.max(0.45, coneBounds.max[1] - coneBounds.min[1]);
  const coneFrame = makeSheetFrame3D(
    coneCenter,
    [coneExtentX, 0.06, coneExtentY],
    FRAME_XY_AXES.axisU,
    FRAME_XY_AXES.axisN,
  );
  const conePick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'steering_cone',
    partId: SIGMA_STEERING_PART_IDS.cone,
    slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: 'reachable_affine_steering_cone',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
    extraTags: { rank: analysis.rank, invertible2d: analysis.canInvert2D },
  });
  registerPick(
    packSigmaPickBoxFromFrame(coneFrame, conePick),
    {
      partId: SIGMA_STEERING_PART_IDS.cone,
      viewId: 'steering',
      role: 'steering_cone',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: conePick.semanticTag ?? 'view=steering;role=steering_cone',
      title: SIGMA_STEERING_CONE_LABEL,
      summary: sanitizeUiText(
        analysis.diagnosticReason ??
          'Commutative affine steering cone e_c + lambda_u * u + lambda_v * v (w >= 1, tau in (0, 1]) clipped at R_clip = 2.5 with distinct bounded UI slider box.',
        'Reachable Affine Steering Cone rooted at e_c in B^16.',
      ),
      badge: sanitizeUiText(cone.rankStatusBadge, `Rank ${analysis.rank}`),
      metrics: [
        { label: 'Guard #5 Rank / Invertible', value: `Rank ${analysis.rank} (${analysis.canInvert2D ? '2D invertible' : '1D/fixed fallback'})` },
        { label: 'Condition kappa_2(B)', value: formatKappa(analysis.conditionNumber) },
        { label: 'UI Bounds [w, tau]', value: `w in [1, ${formatSigmaFixed(wMax, 1)}], tau in [${formatSigmaFixed(tauMin, 2)}, 1]` },
        { label: 'Ambient ||e_hat||_2', value: `${formatSigmaFixed(cone.normEHat, 4)} (R_clip = ${formatSigmaFixed(rClip, 1)})` },
      ],
    },
  );

  // ============================================================================
  // ANCHOR MARKERS: `e_c` (EMERALD), `e_u` (VIOLET), `z_t / alpha_t` (OXIDE), `e_hat`
  // ============================================================================

  // 1. Unnormalized Conditional Expectation Apex `e_c in B^16` (Emerald)
  solids.push({
    cx: ecWorld[0],
    cy: ecWorld[1],
    cz: ecWorld[2],
    ex: 0.21,
    ey: 0.21,
    ez: 0.21,
    cellFamily: CELL_ACTIVATION_GREEN,
    bayId: 1,
    highlight: hovered === SIGMA_STEERING_PART_IDS.pointEc || isScFocus ? 1 : 0,
  });
  flow.pushRibbonStrip3D(
    [origin, ecWorld],
    0.036,
    [0, 1, 0],
    withSigmaAlpha(SIGMA_COLORS.emeraldSelfCond, 0.86),
    true,
    5,
  );
  const ecPick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'sphere_ec',
    partId: SIGMA_STEERING_PART_IDS.pointEc,
    slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: 'steering_ec_apex',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPick(
    packSigmaPickBoxFromAabb(ecWorld[0], ecWorld[1], ecWorld[2], 0.42, 0.42, 0.42, ecPick),
    {
      partId: SIGMA_STEERING_PART_IDS.pointEc,
      viewId: 'steering',
      role: 'sphere_ec',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: ecPick.semanticTag ?? 'view=steering;role=sphere_ec',
      title: 'Cone Apex: Unsteered Conditional Expectation e_c in B^16',
      summary:
        'Unnormalized convex-hull expectation e_c = p @ E_tilde serving simultaneously as steering cone apex AND unsteered self-conditioning source e_fb <- e_c.',
      badge: `||e_c|| = ${formatSigmaFixed(cone.normECond, 3)} <= 1`,
      metrics: [
        { label: '16D ||e_c||_2', value: formatSigmaFixed(cone.normECond, 4) },
        { label: 'Live rho_3(e_c)', value: `${formatPct(ecRho3)} (ref 18.75%)` },
        { label: 'CFG Ray ||u||_2', value: formatSigmaFixed(cone.normU, 4) },
        { label: 'ST Ray ||v||_2', value: formatSigmaFixed(cone.normV, 4) },
      ],
    },
  );

  // 2. Unconditional Expectation `e_u in B^16` (Violet quarantine branch)
  solids.push({
    cx: euWorld[0],
    cy: euWorld[1],
    cz: euWorld[2],
    ex: 0.17,
    ey: 0.17,
    ez: 0.17,
    cellFamily: CELL_WEIGHT_BLUE,
    bayId: 1,
    highlight: hovered === SIGMA_STEERING_PART_IDS.pointEu || isCfgFocus ? 1 : 0,
  });
  flow.pushRibbonStrip3D(
    [euWorld, ecWorld],
    0.032,
    [0, 1, 0],
    withSigmaAlpha(SIGMA_COLORS.violetQuarantine, isCfgFocus ? 0.9 : 0.56),
    true,
    5,
  );
  lines.pushDashedSegment(origin, euWorld, 0.08, 0.06, 0.95, LINE_STYLE_GUIDE, 0.45);
  const euPick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'u_quarantine_lane',
    partId: SIGMA_STEERING_PART_IDS.pointEu,
    slotIndex,
    streamBranch: 'U',
    stepIndex: state.stepIndex,
    tensorKey: 'steering_eu_uncond',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPick(
    packSigmaPickBoxFromAabb(euWorld[0], euWorld[1], euWorld[2], 0.36, 0.36, 0.36, euPick),
    {
      partId: SIGMA_STEERING_PART_IDS.pointEu,
      viewId: 'steering',
      role: 'u_quarantine_lane',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex,
      streamBranch: 'U',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: euPick.semanticTag ?? 'view=steering;role=u_quarantine_lane',
      title: 'Unconditional Expectation e_u (Quarantined U-Branch)',
      summary: `${state.uncondSourceNote}. Defines CFG ray u = e_c - e_u pushing away from unconditioned prior.`,
      badge: `||u|| = ${formatSigmaFixed(cone.normU, 3)}`,
      metrics: [
        { label: '16D ||e_u||_2', value: formatSigmaFixed(euNorm16, 4) },
        { label: 'Ray ||u = e_c - e_u||_2', value: formatSigmaFixed(cone.normU, 4) },
        { label: 'CFG Weight (1 - w)/tau', value: formatSigmaSigned((1.0 - w) / tau, 3) },
        { label: 'Prefix Isolation', value: 'M3 1x prefix read (U sees U only)' },
      ],
    },
  );

  // 3. Rescaled Noisy State `z_t / alpha_t` (Oxide-Red)
  solids.push({
    cx: zAlphaWorld[0],
    cy: zAlphaWorld[1],
    cz: zAlphaWorld[2],
    ex: 0.18,
    ey: 0.18,
    ez: 0.18,
    cellFamily: CELL_MOE_AMBER,
    bayId: 1,
    highlight: hovered === SIGMA_STEERING_PART_IDS.pointZOverAlpha || isStFocus ? 1 : 0,
  });
  flow.pushRibbonStrip3D(
    [zAlphaWorld, ecWorld],
    0.032,
    [0, 1, 0],
    withSigmaAlpha(SIGMA_COLORS.stream2Oxide, isStFocus ? 0.9 : 0.56),
    true,
    5,
  );
  const zAlphaPick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'sphere_zt',
    partId: SIGMA_STEERING_PART_IDS.pointZOverAlpha,
    slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: 'steering_z_over_alpha',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPick(
    packSigmaPickBoxFromAabb(zAlphaWorld[0], zAlphaWorld[1], zAlphaWorld[2], 0.38, 0.38, 0.38, zAlphaPick),
    {
      partId: SIGMA_STEERING_PART_IDS.pointZOverAlpha,
      viewId: 'steering',
      role: 'sphere_zt',
      layerIndex: 0,
      slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: zAlphaPick.semanticTag ?? 'view=steering;role=sphere_zt',
      title: 'Rescaled Noisy State z_t / alpha_t (Score-Temp Anchor)',
      summary:
        'Ambient noisy state divided by alpha_t. Defines Score-Temperature ray v = e_c - z_t / alpha_t with affine weight (1 - 1/tau).',
      badge: zAlphaClipped.wasClipped ? `Clipped @ R=${formatSigmaFixed(rClip, 1)}` : `||z/a|| = ${formatSigmaFixed(zAlphaNorm16, 2)}`,
      metrics: [
        { label: '16D ||z_t / alpha_t||_2', value: formatSigmaFixed(zAlphaNorm16, 4) },
        { label: 'alpha_t / sigma_t', value: `${formatSigmaFixed(state.alphaT, 4)} / ${formatSigmaFixed(state.sigmaT, 4)}` },
        { label: 'Ray ||v = e_c - z/a||_2', value: formatSigmaFixed(cone.normV, 4) },
        { label: 'ST Weight (1 - 1/tau)', value: formatSigmaSigned(1.0 - 1.0 / tau, 3) },
      ],
    },
  );

  // 4. Live Steered Target `e_hat(w, tau)` (High-Contrast Active Beacon)
  solids.push({
    cx: eHatWorld[0],
    cy: eHatWorld[1],
    cz: eHatWorld[2],
    ex: 0.22,
    ey: 0.22,
    ez: 0.22,
    cellFamily: cone.escapesUnitBall ? CELL_MOE_AMBER : CELL_SSM_CYAN,
    bayId: 2,
    highlight: hovered === SIGMA_STEERING_PART_IDS.pointEHat || isCfgFocus || isStFocus ? 1 : 0,
  });
  lines.pushRing3D(eHatWorld, [1, 0, 0], [0, 1, 0], 0.24, 28, 1.5, LINE_STYLE_ACTIVE, 0.9);
  boundPoints.push(eHatWorld, zAlphaWorld, ecWorld, euWorld);

  const eHatPick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'steering_cone',
    partId: SIGMA_STEERING_PART_IDS.pointEHat,
    slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: 'steering_ehat_target',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPick(
    packSigmaPickBoxFromAabb(eHatWorld[0], eHatWorld[1], eHatWorld[2], 0.44, 0.44, 0.44, eHatPick),
    {
      partId: SIGMA_STEERING_PART_IDS.pointEHat,
      viewId: 'steering',
      role: 'steering_cone',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: eHatPick.semanticTag ?? 'view=steering;role=steering_cone',
      title: `Steered Target e_hat(w=${formatSigmaFixed(w, 2)}, tau=${formatSigmaFixed(tau, 2)})`,
      summary:
        'Commutative affine combination e_hat = (w/tau)*e_c + ((1-w)/tau)*e_u + (1 - 1/tau)*(z_t/alpha_t). NEVER fed back into Layer-0 e_fb!',
      badge: `16D ||e_hat|| = ${formatSigmaFixed(cone.normEHat, 3)}`,
      metrics: [
        { label: 'Ambient 16D ||e_hat||_2', value: formatSigmaFixed(cone.normEHat, 4) },
        { label: 'Cone (lambda_u, lambda_v)', value: `(${formatSigmaFixed(cone.lambdaU, 3)}, ${formatSigmaFixed(cone.lambdaV, 3)})` },
        { label: 'Live rho_3(e_hat)', value: `${formatPct(eHatRho3)} (ref 18.75%)` },
        { label: '3D Display Clip', value: eHatClipped.wasClipped ? `Clipped to R_clip=${formatSigmaFixed(rClip, 1)}` : 'Unclipped inside R_clip' },
      ],
    },
  );

  // ============================================================================
  // ZONE B — ELEVATED EMERALD `e_fb <- e_c` SIPHON & `A-17` ZERO-HALVING BAY
  // ============================================================================
  const siphonLiftPt: Vec3 = [ecWorld[0] - 0.75, Math.max(ecWorld[1] + 1.05, 3.65), ecWorld[2] - 0.25];
  const siphonMidPt: Vec3 = [-2.65, 3.75, -0.55];
  const siphonEntryPt: Vec3 = [SIPHON_BAY_CENTER[0] + 0.65, SIPHON_BAY_CENTER[1] + 0.28, SIPHON_BAY_CENTER[2]];
  const siphonPath: Vec3[] = [ecWorld, siphonLiftPt, siphonMidPt, siphonEntryPt];

  // Elevated piecewise-linear emerald siphon ribbon leaving UNSTEERED `e_c` BEFORE CFG/ST!
  flow.pushRibbonStrip3D(
    siphonPath,
    isScFocus ? 0.082 : 0.056,
    [0, 0, 1],
    withSigmaAlpha(SIGMA_COLORS.emeraldSelfCond, 0.92 * siphonEmphasis),
    true,
    7,
  );
  lines.pushPolyline3D(siphonPath, isScFocus ? 1.85 : 1.15, LINE_STYLE_ACTIVE, 0.82 * siphonEmphasis);

  // Companion `RibbonsPass` emerald direction arrow right at the siphon receiver
  ribbons.push({
    cx: SIPHON_BAY_CENTER[0] + 0.95,
    cy: SIPHON_BAY_CENTER[1] + 0.28,
    cz: SIPHON_BAY_CENTER[2],
    ex: 0.48,
    ey: 0.14,
    ez: 0.18,
    kind: RIBBON_KIND_ARROW_NEG_X,
    colorId: RIBBON_COLOR_EMERALD,
    alpha: 0.72 * siphonEmphasis,
  });

  // Self-conditioning receiver bay plinth (`e_fb(t+1) === e_c(t)`)
  solids.push({
    cx: SIPHON_BAY_CENTER[0],
    cy: SIPHON_BAY_CENTER[1],
    cz: SIPHON_BAY_CENTER[2],
    ex: 1.15,
    ey: 0.42,
    ez: 0.95,
    cellFamily: CELL_ACTIVATION_GREEN,
    bayId: 3,
    highlight: hovered === SIGMA_STEERING_PART_IDS.siphonEFb || isScFocus ? 1 : 0,
  });
  lines.pushBoxFrame(
    SIPHON_BAY_CENTER,
    [1.15, 0.42, 0.95],
    isScFocus ? 1.5 : 1.0,
    LINE_STYLE_ACTIVE,
    0.85 * siphonEmphasis,
  );

  // Dashed exclusion barrier proving `e_hat(w, tau)` is NEVER siphoned into `e_fb`
  const barrierTop: Vec3 = [SIPHON_BAY_CENTER[0] + 0.72, SIPHON_BAY_CENTER[1] - 0.15, SIPHON_BAY_CENTER[2] + 0.62];
  const barrierBot: Vec3 = [SIPHON_BAY_CENTER[0] + 0.72, SIPHON_BAY_CENTER[1] - 0.85, SIPHON_BAY_CENTER[2] + 0.62];
  lines.pushDashedSegment(
    eHatWorld,
    barrierTop,
    0.1,
    0.09,
    isScFocus ? 1.35 : 0.85,
    LINE_STYLE_GUIDE,
    isScFocus ? 0.62 : 0.24,
  );
  lines.pushSegment(barrierTop, barrierBot, isScFocus ? 1.8 : 1.0, LINE_STYLE_BF16_GOLD, 0.8 * siphonEmphasis);
  addBoundBox(boundPoints, SIPHON_BAY_CENTER[0], SIPHON_BAY_CENTER[1], SIPHON_BAY_CENTER[2], 1.4, 1.6, 1.3);

  const siphonPick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'feedback_loop',
    partId: SIGMA_STEERING_PART_IDS.siphonEFb,
    slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: 'unsteered_efb_siphon',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
    extraTags: {
      unsteered: true,
      a17LcfgScRows: a17RowsPrenormLcfgSc,
      a17LtScRows: a17RowsPrenormLtSc,
    },
  });
  registerPick(
    packSigmaPickBoxFromAabb(
      SIPHON_BAY_CENTER[0],
      SIPHON_BAY_CENTER[1],
      SIPHON_BAY_CENTER[2],
      1.45,
      0.78,
      1.15,
      siphonPick,
    ),
    {
      partId: SIGMA_STEERING_PART_IDS.siphonEFb,
      viewId: 'steering',
      role: 'feedback_loop',
      layerIndex: 0,
      slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: siphonPick.semanticTag ?? 'view=steering;role=feedback_loop',
      title: 'Emerald e_fb <- e_c Siphon (Strictly Unsteered)',
      summary:
        'Siphons unsteered conditional expectation e_c BEFORE CFG and Score Temperature so e_fb === e_c (NEVER e_hat). Enforces A-17 zero contraction-row halving.',
      badge: `e_fb === e_c · A-17 0-Halving (${a17RowsPrenormLcfgSc} rows)`,
      metrics: [
        { label: 'Unsteered Invariant', value: 'e_fb === e_c (delta 0.000000; NEVER e_hat)' },
        { label: 'A-17 Emb-CFG + SC', value: `2*L' = ${a17RowsEmbCfgSc} softmax+pE rows` },
        { label: 'A-17 Pre-norm LCFG + SC', value: `2*L' = ${a17RowsPrenormLcfgSc} rows (ZERO halving vs ${a17RowsPrenormLcfgNoSc} w/o SC)` },
        { label: 'A-17 Pre-norm LT + SC', value: `2*L' = ${a17RowsPrenormLtSc} (DOUBLED vs ST ${a17RowsUnguided}); +EmbCFG = ${a17RowsPrenormLtEmbCfgSc}` },
      ],
    },
  );

  // Compact `A-17` Zero-Halving Contraction-Row Bar Deck directly beneath the siphon bay
  const a17BaseY = 1.15;
  const a17Center: Vec3 = [SIPHON_BAY_CENTER[0], a17BaseY, SIPHON_BAY_CENTER[2]];
  // Subtle vertical tie-in guides linking the emerald siphon bay directly to the A-17 bar deck beneath it
  lines.pushDashedSegment(
    [SIPHON_BAY_CENTER[0] - 0.45, SIPHON_BAY_CENTER[1] - 0.22, SIPHON_BAY_CENTER[2]],
    [a17Center[0] - 0.45, a17BaseY + 0.25, a17Center[2]],
    0.09,
    0.07,
    1.0,
    LINE_STYLE_GUIDE,
    0.58 * siphonEmphasis,
  );
  lines.pushDashedSegment(
    [SIPHON_BAY_CENTER[0] + 0.45, SIPHON_BAY_CENTER[1] - 0.22, SIPHON_BAY_CENTER[2]],
    [a17Center[0] + 0.45, a17BaseY + 0.25, a17Center[2]],
    0.09,
    0.07,
    1.0,
    LINE_STYLE_GUIDE,
    0.58 * siphonEmphasis,
  );
  solids.push({
    cx: a17Center[0],
    cy: a17BaseY - 0.08,
    cz: a17Center[2],
    ex: 1.55,
    ey: 0.12,
    ez: 0.9,
    cellFamily: CELL_NEUTRAL,
    bayId: 3,
  });
  lines.pushBoxFrame(
    [a17Center[0], a17BaseY - 0.08, a17Center[2]],
    [1.55, 0.12, 0.9],
    0.9,
    LINE_STYLE_NEUTRAL,
    0.55 * siphonEmphasis,
  );
  const a17Bars: readonly { readonly rows: number; readonly family: number; readonly dx: number }[] = [
    { rows: a17RowsUnguided, family: CELL_ACTIVATION_GREEN, dx: -0.52 },
    { rows: a17RowsEmbCfgSc, family: CELL_SSM_CYAN, dx: -0.18 },
    { rows: a17RowsPrenormLcfgSc, family: CELL_WEIGHT_BLUE, dx: 0.18 },
    { rows: a17RowsPrenormLtEmbCfgSc, family: CELL_MOE_AMBER, dx: 0.52 },
  ];
  const barUnitH = 0.26;
  for (let i = 0; i < a17Bars.length; i += 1) {
    const bar = a17Bars[i]!;
    const mult = bar.rows / Math.max(1, blockSize);
    const h = clamp(mult * barUnitH, 0.14, 1.05);
    solids.push({
      cx: a17Center[0] + bar.dx,
      cy: a17BaseY + h * 0.5,
      cz: a17Center[2],
      ex: 0.24,
      ey: h,
      ez: 0.34,
      cellFamily: bar.family,
      bayId: 3,
      highlight: hovered === SIGMA_STEERING_PART_IDS.a17Plinth || isScFocus ? 1 : 0,
    });
  }
  const a17Pick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'feedback_loop',
    partId: SIGMA_STEERING_PART_IDS.a17Plinth,
    slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: 'a17_zero_halving_rows',
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPick(
    packSigmaPickBoxFromAabb(a17Center[0], a17BaseY + 0.35, a17Center[2], 1.6, 0.95, 0.95, a17Pick),
    {
      partId: SIGMA_STEERING_PART_IDS.a17Plinth,
      viewId: 'steering',
      role: 'feedback_loop',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: a17Pick.semanticTag ?? 'view=steering;role=feedback_loop',
      title: `A-17 Zero Contraction-Row Halving Deck (L' = ${blockSize})`,
      summary:
        'Nonlinear softmax prevents halving pre-norm LCFG under active unsteered e_fb <- e_c (still 2*L rows), and pre-norm LT doubles L to 2*L (3*L with Emb-CFG).',
      badge: `L'=${blockSize} | 2L'=${a17RowsPrenormLcfgSc} | 3L'=${a17RowsPrenormLtEmbCfgSc}`,
      metrics: [
        { label: 'Unguided / ST + SC', value: `${a17RowsUnguided} rows (1x L')` },
        { label: 'Emb-CFG +/- ST + SC', value: `${a17RowsEmbCfgSc} rows (2x L', reuses e_c)` },
        { label: 'Pre-norm LCFG + SC', value: `${a17RowsPrenormLcfgSc} rows (2x L' — ZERO halving)` },
        { label: 'Pre-norm LT + Emb-CFG + SC', value: `${a17RowsPrenormLtEmbCfgSc} rows (3x L'; LT+LCFG uncomposed)` },
      ],
    },
  );

  // ============================================================================
  // ZONE C — `A-15` 3-PLATE (+ `e_hat`) `1 x 16` `RG32F` ASSEMBLY (FRONT DECK)
  // ============================================================================
  const colLabels16 = Array.from({ length: dE }, (_, j) => `d${j}`);
  const ecF32 = Float32Array.from(cone.eCond);
  const euF32 = Float32Array.from(cone.eUncond);
  const zAlphaF32 = Float32Array.from(cone.zOverAlpha);
  const eHatF32 = Float32Array.from(cone.eHat);

  const sliceEc = atlasPacker.packScalarGrid('a15_plate_ec', dE, 1, ecF32, null, 0, { slotIndex });
  const sliceEu = atlasPacker.packScalarGrid('a15_plate_eu', dE, 1, euF32, null, 0, { slotIndex });
  const sliceZAlpha = atlasPacker.packScalarGrid('a15_plate_z_alpha', dE, 1, zAlphaF32, null, 0, {
    slotIndex,
  });
  const sliceEHat = atlasPacker.packScalarGrid('a15_plate_ehat', dE, 1, eHatF32, null, 0, {
    slotIndex,
  });

  // Pack structured telemetry slices into the `128x64` atlas (`0` collisions, binary `G in {0.0, 1.0}`)
  const coneTelemetryData = new Float32Array(dE * 4);
  for (let j = 0; j < dE; j += 1) {
    coneTelemetryData[j] = cone.eCond[j]!;
    coneTelemetryData[dE + j] = cone.rayU[j]!;
    coneTelemetryData[2 * dE + j] = cone.rayV[j]!;
    coneTelemetryData[3 * dE + j] = cone.eHat[j]!;
  }
  atlasPacker.packScalarGrid('a14_cone_vectors', dE, 4, coneTelemetryData, null, 0, { slotIndex });

  const a17TableData = new Float32Array([
    a17RowsUnguided, a17RowsUnguided,
    a17RowsEmbCfgSc, a17RowsEmbCfgSc,
    a17RowsPrenormLcfgNoSc, a17RowsPrenormLcfgSc,
    blockSize, a17RowsPrenormLtSc,
    a17RowsEmbCfgSc, a17RowsPrenormLtEmbCfgSc,
  ]);
  atlasPacker.packScalarGrid('a17_row_counts', 2, 5, a17TableData, null, 1, {
    fixedScale: 1.0 / Math.max(1, a17RowsPrenormLtEmbCfgSc),
    slotIndex,
  });

  // Pack `A-41` CRN trajectory vectors (`U1`, `U2`, `U3`) into the `128x64` atlas
  const packTrackAtlas = (regionId: string, vecs: readonly Float64Array[]): void => {
    const rows = Math.max(1, vecs.length);
    const data = new Float32Array(rows * dE);
    for (let r = 0; r < vecs.length; r += 1) {
      const v = vecs[r]!;
      for (let j = 0; j < dE; j += 1) {
        data[r * dE + j] = v[j]!;
      }
    }
    atlasPacker.packScalarGrid(regionId, dE, rows, data, null, 0, { slotIndex });
  };
  packTrackAtlas('a41_crn_u1_track', crnData.u1Raw16D);
  packTrackAtlas('a41_crn_u2_track', crnData.u2Raw16D);
  packTrackAtlas('a41_crn_u3_track', crnData.u3Raw16D);

  // Subtle elevated architectural plinths for `A-15` 3-Plate Assembly (`Y = 0.24`, `Z ~ 3.55`)
  const plateY = 0.24;
  const inputX = -2.05;
  const outputX = 2.45;
  const plateExtent: Vec3 = [3.65, 0.06, 0.42];
  const plateZRows = [2.95, 3.55, 4.15] as const;

  solids.push({
    cx: inputX,
    cy: 0.1,
    cz: 3.55,
    ex: 4.05,
    ey: 0.16,
    ez: 1.85,
    cellFamily: CELL_NEUTRAL,
    bayId: 4,
  });
  lines.pushBoxFrame([inputX, 0.1, 3.55], [4.05, 0.16, 1.85], 0.9, LINE_STYLE_NEUTRAL, 0.45);

  solids.push({
    cx: outputX,
    cy: 0.1,
    cz: 3.55,
    ex: 4.05,
    ey: 0.16,
    ez: 0.88,
    cellFamily: CELL_EMBED_SLATE,
    bayId: 4,
  });
  lines.pushBoxFrame([outputX, 0.1, 3.55], [4.05, 0.16, 0.88], 1.05, LINE_STYLE_ACTIVE, 0.6);

  const plateDefs = [
    {
      partId: SIGMA_STEERING_PART_IDS.plateEc,
      z: plateZRows[0],
      values: ecF32,
      slice: sliceEc,
      role: SHEET_ROLE_ACTIVATION,
      highlight:
        hovered === SIGMA_STEERING_PART_IDS.plateEc
          ? SHEET_HL_ACTIVE
          : isScFocus || isCfgFocus
            ? SHEET_HL_OPERAND_A
            : SHEET_HL_NORMAL,
      rowLabel: 'e_c',
      title: 'A-15 Plate 1/3: Conditional Expectation e_c [1 x 16]',
      summary: `Unsteered posterior expectation weighted by w/tau = ${formatSigmaSigned(w / tau, 3)} in affine steering.`,
      badge: `w/tau = ${formatSigmaSigned(w / tau, 2)}`,
      coeff: w / tau,
      norm: cone.normECond,
      branch: 'C' as const,
      ribbonColor: SIGMA_COLORS.emeraldSelfCond,
    },
    {
      partId: SIGMA_STEERING_PART_IDS.plateEu,
      z: plateZRows[1],
      values: euF32,
      slice: sliceEu,
      role: SHEET_ROLE_WEIGHT,
      highlight:
        hovered === SIGMA_STEERING_PART_IDS.plateEu
          ? SHEET_HL_ACTIVE
          : isCfgFocus
            ? SHEET_HL_OPERAND_B
            : SHEET_HL_NORMAL,
      rowLabel: 'e_u',
      title: 'A-15 Plate 2/3: Unconditional Expectation e_u [1 x 16]',
      summary: `Quarantined U-branch expectation weighted by (1 - w)/tau = ${formatSigmaSigned((1.0 - w) / tau, 3)}.`,
      badge: `(1-w)/tau = ${formatSigmaSigned((1.0 - w) / tau, 2)}`,
      coeff: (1.0 - w) / tau,
      norm: euNorm16,
      branch: 'U' as const,
      ribbonColor: SIGMA_COLORS.violetQuarantine,
    },
    {
      partId: SIGMA_STEERING_PART_IDS.plateZOverAlpha,
      z: plateZRows[2],
      values: zAlphaF32,
      slice: sliceZAlpha,
      role: SHEET_ROLE_RESIDUAL,
      highlight:
        hovered === SIGMA_STEERING_PART_IDS.plateZOverAlpha
          ? SHEET_HL_ACTIVE
          : isStFocus
            ? SHEET_HL_BF16_GOLD
            : SHEET_HL_NORMAL,
      rowLabel: 'z_t/a_t',
      title: 'A-15 Plate 3/3: Rescaled Noisy State z_t / alpha_t [1 x 16]',
      summary: `Ambient noisy anchor weighted by (1 - 1/tau) = ${formatSigmaSigned(1.0 - 1.0 / tau, 3)}.`,
      badge: `1-1/tau = ${formatSigmaSigned(1.0 - 1.0 / tau, 2)}`,
      coeff: 1.0 - 1.0 / tau,
      norm: zAlphaNorm16,
      branch: 'C' as const,
      ribbonColor: SIGMA_COLORS.stream2Oxide,
    },
  ] as const;

  for (let i = 0; i < plateDefs.length; i += 1) {
    const p = plateDefs[i]!;
    const frame = makeSheetFrame3D(
      [inputX, plateY, p.z],
      plateExtent,
      FRAME_XZ_AXES.axisU,
      FRAME_XZ_AXES.axisN,
    );
    sheets.push({
      frame,
      gridCols: dE,
      gridRows: 1,
      sheetKind: SHEET_KIND_STANDARD,
      role: p.role,
      highlight: p.highlight,
      slice: p.slice,
    });
    const grid = makeSheetCellGrid(
      frame,
      dE,
      1,
      p.values,
      'signed',
      'd_e = 16',
      p.rowLabel,
      colLabels16,
      [p.rowLabel],
    );
    activeCellGrids.push(grid);

    // Converging affine flow strip from each input plate -> steered `e_hat` plate
    const startPt: Vec3 = [inputX + plateExtent[0] * 0.5 + 0.08, plateY, p.z];
    const midPt: Vec3 = [0.2, plateY + 0.02, 3.55 + (p.z - 3.55) * 0.35];
    const endPt: Vec3 = [outputX - plateExtent[0] * 0.5 - 0.1, plateY + 0.02, 3.55 + (i - 1) * 0.12];
    flow.pushRibbonStrip3D(
      [startPt, midPt, endPt],
      0.036,
      [0, 1, 0],
      withSigmaAlpha(p.ribbonColor, 0.78),
      true,
      4,
    );

    const pPick = encodeSigmaPickMetadata({
      viewId: 'steering',
      role: 'steering_plate',
      partId: p.partId,
      slotIndex,
      streamBranch: p.branch,
      stepIndex: state.stepIndex,
      gridCols: dE,
      gridRows: 1,
      tensorKey: p.partId,
      weightHash: weights.weightHash,
      trajectorySource: state.branch.trajectorySource,
    });
    registerPick(packSigmaPickBoxFromFrame(frame, pPick), {
      partId: p.partId,
      viewId: 'steering',
      role: 'steering_plate',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex,
      streamBranch: p.branch,
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: pPick.semanticTag ?? 'view=steering;role=steering_plate',
      title: p.title,
      summary: p.summary,
      badge: p.badge,
      metrics: [
        { label: 'Shape', value: `1 x ${dE} (RG32F)` },
        { label: '16D L2 Norm', value: formatSigmaFixed(p.norm, 4) },
        { label: 'Affine Weight', value: formatSigmaSigned(p.coeff, 4) },
      ],
      cellGrid: grid,
    });
  }

  // Output plate: `e_hat(w, tau)` (`1 x 16` `RG32F` sheet)
  const eHatFrame = makeSheetFrame3D(
    [outputX, plateY + 0.02, 3.55],
    [3.65, 0.06, 0.48],
    FRAME_XZ_AXES.axisU,
    FRAME_XZ_AXES.axisN,
  );
  sheets.push({
    frame: eHatFrame,
    gridCols: dE,
    gridRows: 1,
    sheetKind: SHEET_KIND_STANDARD,
    role: SHEET_ROLE_NORM,
    highlight:
      hovered === SIGMA_STEERING_PART_IDS.plateEHat
        ? SHEET_HL_ACTIVE
        : isCfgFocus || isStFocus
          ? SHEET_HL_PATHWAY
          : SHEET_HL_DIMMED,
    slice: sliceEHat,
  });
  const eHatGrid = makeSheetCellGrid(
    eHatFrame,
    dE,
    1,
    eHatF32,
    'signed',
    'd_e = 16',
    'e_hat',
    colLabels16,
    ['e_hat'],
  );
  activeCellGrids.push(eHatGrid);

  ribbons.push({
    cx: 0.22,
    cy: plateY + 0.06,
    cz: 3.55,
    ex: 0.52,
    ey: 0.08,
    ez: 0.16,
    kind: RIBBON_KIND_ARROW_POS_X,
    colorId: RIBBON_COLOR_AMBER,
    alpha: 0.7,
  });

  const eHatPlatePick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'steering_plate',
    partId: SIGMA_STEERING_PART_IDS.plateEHat,
    slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    gridCols: dE,
    gridRows: 1,
    tensorKey: SIGMA_STEERING_PART_IDS.plateEHat,
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
  });
  registerPick(packSigmaPickBoxFromFrame(eHatFrame, eHatPlatePick), {
    partId: SIGMA_STEERING_PART_IDS.plateEHat,
    viewId: 'steering',
    role: 'steering_plate',
    layerIndex: weights.config.numHiddenLayers,
    slotIndex,
    streamBranch: 'C',
    tokenIndex: null,
    stepIndex: state.stepIndex,
    semanticTag: eHatPlatePick.semanticTag ?? 'view=steering;role=steering_plate',
    title: 'A-15 Output Plate: Steered Target e_hat(w, tau) [1 x 16]',
    summary:
      'Exact commutative affine sum (w/tau)*e_c + ((1-w)/tau)*e_u + (1 - 1/tau)*(z_t/alpha_t). Passed to reverse sampler (NEVER to Layer-0 e_fb).',
    badge: `||e_hat|| = ${formatSigmaFixed(cone.normEHat, 3)}`,
    metrics: [
      { label: 'Shape', value: `1 x ${dE} (RG32F)` },
      { label: '16D ||e_hat||_2', value: formatSigmaFixed(cone.normEHat, 4) },
      { label: '(w, tau)', value: `(${formatSigmaFixed(w, 2)}, ${formatSigmaFixed(tau, 2)})` },
      { label: 'Sum of Weights', value: '1.0000 (exact affine)' },
    ],
    cellGrid: eHatGrid,
  });

  // ============================================================================
  // ZONE D — `A-41` CRN `U1 / U2 / U3` 3D TRAJECTORY COMPARATOR (RIGHT WING)
  // STRICTLY PIECEWISE-LINEAR (`U1`/`U2`) & DISCRETE JUMP STEMS (`U3`) — ZERO SPLINES!
  // ============================================================================
  const trackClipR = 1.65;
  const toSamplerWorld = (p3: readonly [number, number, number]): Vec3 => {
    const c = clampNorm3D(p3, trackClipR);
    return toWorldOnSphere(SAMPLER_STAGE_ORIGIN, SAMPLER_STAGE_SCALE, c.point);
  };

  // Airy reference unit sphere (`R = 1.0`) & subtle drafting base for `A-41` comparator stage
  flow.pushSphereShell3D(
    SAMPLER_STAGE_ORIGIN,
    SAMPLER_STAGE_SCALE,
    withSigmaAlpha(SIGMA_COLORS.ambientShell, isSamplerFocus ? 0.085 : 0.045),
    10,
    20,
    0,
  );
  lines.pushRing3D(
    SAMPLER_STAGE_ORIGIN,
    [1, 0, 0],
    [0, 0, 1],
    SAMPLER_STAGE_SCALE,
    40,
    isSamplerFocus ? 1.1 : 0.85,
    LINE_STYLE_NEUTRAL,
    0.55 * samplerEmphasis,
  );
  pushDashedRing3D(
    lines,
    SAMPLER_STAGE_ORIGIN,
    [1, 0, 0],
    [0, 1, 0],
    SAMPLER_STAGE_SCALE,
    28,
    0.85,
    LINE_STYLE_GUIDE,
    0.34 * samplerEmphasis,
  );
  lines.pushRing3D(
    SAMPLER_STAGE_ORIGIN,
    [1, 0, 0],
    [0, 0, 1],
    RMS_PROJECTED_RADIUS_16D * SAMPLER_STAGE_SCALE,
    32,
    1.0,
    LINE_STYLE_BF16_GOLD,
    0.5 * samplerEmphasis,
  );

  // Subtle plinth pad below the `A-41` comparator + vertical tie-in axis from sphere to legend pad
  solids.push({
    cx: SAMPLER_STAGE_ORIGIN[0],
    cy: 0.08,
    cz: SAMPLER_STAGE_ORIGIN[2],
    ex: 2.55,
    ey: 0.12,
    ez: 2.35,
    cellFamily: CELL_NEUTRAL,
    bayId: 5,
  });
  lines.pushBoxFrame(
    [SAMPLER_STAGE_ORIGIN[0], 0.08, SAMPLER_STAGE_ORIGIN[2]],
    [2.55, 0.12, 2.35],
    0.95,
    LINE_STYLE_NEUTRAL,
    0.52 * samplerEmphasis,
  );
  lines.pushDashedSegment(
    [SAMPLER_STAGE_ORIGIN[0], SAMPLER_STAGE_ORIGIN[1] - SAMPLER_STAGE_SCALE, SAMPLER_STAGE_ORIGIN[2]],
    [SAMPLER_STAGE_ORIGIN[0], 0.16, SAMPLER_STAGE_ORIGIN[2]],
    0.08,
    0.06,
    0.95,
    LINE_STYLE_GUIDE,
    0.52 * samplerEmphasis,
  );

  // Helper to build piecewise-linear `U1` / `U2` track
  const emitPiecewiseTrack = (
    track: SigmaSamplerTrackSummary,
    stepFlipped: readonly boolean[],
    partId: string,
    isActive: boolean,
    color: typeof SIGMA_COLORS.stream1Cobalt,
    cellFamily: number,
    ribbonColorId: number,
  ): void => {
    const ptsW = track.points3D.map((p) => toSamplerWorld(p));
    const alpha = (isActive ? 0.94 : 0.56) * samplerEmphasis;
    const width = isActive && isSamplerFocus ? 0.044 : 0.028;

    // Strictly piecewise-linear consecutive segments (ZERO cubic splines!)
    lines.pushPolyline3D(
      ptsW,
      isActive && isSamplerFocus ? 1.85 : 1.15,
      isActive ? LINE_STYLE_ACTIVE : LINE_STYLE_GUIDE,
      alpha,
      false,
    );
    for (let i = 0; i < ptsW.length - 1; i += 1) {
      const segFlipped = stepFlipped[i] === true;
      const segColor = segFlipped
        ? withSigmaAlpha(SIGMA_COLORS.crimsonFault, Math.min(0.96, alpha + 0.12))
        : withSigmaAlpha(color, alpha);
      flow.pushRibbonStrip3D([ptsW[i]!, ptsW[i + 1]!], width, [0, 1, 0], segColor, i === ptsW.length - 2, 5);
    }

    // Crisp vertex beads at every discrete timestep `z_k`
    for (let i = 0; i < ptsW.length; i += 1) {
      const pt = ptsW[i]!;
      const isEndpoint = i === 0 || i === ptsW.length - 1;
      const sz = isEndpoint ? (isActive ? 0.125 : 0.095) : (isActive ? 0.08 : 0.06);
      solids.push({
        cx: pt[0],
        cy: pt[1],
        cz: pt[2],
        ex: sz,
        ey: sz,
        ez: sz,
        cellFamily: i === 0 ? CELL_EMBED_SLATE : cellFamily,
        bayId: 5,
        highlight: hovered === partId || (isActive && isEndpoint && isSamplerFocus) ? 1 : 0,
      });
    }

    // Active sampler mirror overlay inside main sphere when `sampler` subtab is focused
    if (isActive && isSamplerFocus && track.points3D.length >= 2) {
      const mainPts = track.points3D.map((p) => toWorldOnSphere(origin, S, clampNorm3D(p, rClip).point));
      lines.pushPolyline3D(mainPts, 1.5, LINE_STYLE_ACTIVE, 0.72, false);
    }

    // Legend indicator box on comparator plinth
    const legIdx = track.sampler === 'U1_ddpm' ? -0.78 : 0.0;
    ribbons.push({
      cx: SAMPLER_STAGE_ORIGIN[0] + legIdx,
      cy: 0.22,
      cz: SAMPLER_STAGE_ORIGIN[2] + 0.92,
      ex: 0.42,
      ey: 0.08,
      ez: 0.14,
      kind: RIBBON_KIND_BOX,
      colorId: ribbonColorId,
      alpha: isActive ? 0.88 : 0.45,
    });

    const trackBounds = computeSigmaBoundsFromPoints(ptsW, 0.2);
    const trackPick = encodeSigmaPickMetadata({
      viewId: 'steering',
      role: 'sampler_track',
      partId,
      slotIndex,
      streamBranch: 'C',
      stepIndex: state.stepIndex,
      tensorKey: partId,
      weightHash: weights.weightHash,
      trajectorySource: state.branch.trajectorySource,
      extraTags: { sampler: track.sampler, signFlip: track.signFlip.isSignFlipped },
    });
    const threshSymbol = track.sampler === 'U1_ddpm' ? 'kappa' : 'eta';
    registerPick(
      {
        ...trackPick,
        min: trackBounds.min,
        max: trackBounds.max,
      },
      {
        partId,
        viewId: 'steering',
        role: 'sampler_track',
        layerIndex: weights.config.numHiddenLayers,
        slotIndex,
        streamBranch: 'C',
        tokenIndex: null,
        stepIndex: state.stepIndex,
        semanticTag: trackPick.semanticTag ?? 'view=steering;role=sampler_track',
        title: track.label,
        summary: `${SIGMA_PIECEWISE_LINEAR_PLAQUE}. Shared CRN z_1 seed (${formatTimeGridLabel(state.timeGrid)}).`,
        badge: track.signFlip.isSignFlipped
          ? `Sign Flip c_z < 0 (tau < ${threshSymbol})`
          : `c_z >= 0 (tau >= ${threshSymbol})`,
        metrics: [
          { label: 'Transitions', value: `${track.stepCount} piecewise-linear steps` },
          { label: `Threshold ${threshSymbol}`, value: formatSigmaFixed(track.signFlip.thresholdTau, 4) },
          { label: 'Coeff c_z / c_e', value: `${formatSigmaSigned(track.signFlip.coeffZ, 3)} / ${formatSigmaSigned(track.signFlip.coeffE, 3)}` },
          { label: 'Final 16D ||z_0||_2', value: formatSigmaFixed(track.finalZtNorm, 4) },
        ],
      },
    );
  };

  emitPiecewiseTrack(
    trackU1,
    crnData.u1StepFlipped,
    SIGMA_STEERING_PART_IDS.trackU1,
    samplerKind === 'U1_ddpm',
    SIGMA_COLORS.ochreWeir,
    CELL_MOE_AMBER,
    RIBBON_COLOR_AMBER,
  );
  emitPiecewiseTrack(
    trackU2,
    crnData.u2StepFlipped,
    SIGMA_STEERING_PART_IDS.trackU2,
    samplerKind === 'U2_ddim',
    SIGMA_COLORS.stream1Cobalt,
    CELL_SSM_CYAN,
    RIBBON_COLOR_CYAN,
  );

  // `U3` Phased DMD: Strictly DISCRETE JUMP STEMS (`z_j -> e_hat_j` solid + `e_hat_j -> z_{j+1}` dashed re-noise!)
  const u3Active = samplerKind === 'U3_phased_dmd';
  const u3Alpha = (u3Active ? 0.94 : 0.56) * samplerEmphasis;
  const u3PtsW = trackU3.points3D.map((p) => toSamplerWorld(p));
  const u3PredsW = crnData.u3JumpPreds3D.map((p) => toSamplerWorld(p));
  const u3BoundPts: Vec3[] = [...u3PtsW, ...u3PredsW];

  for (let j = 0; j < u3PredsW.length; j += 1) {
    const zCur = u3PtsW[j]!;
    const ePred = u3PredsW[j]!;
    const zNext = u3PtsW[j + 1]!;

    // 1. Clean prediction jump stem (`z_j -> e_hat_j` into `B^3`)
    flow.pushRibbonStrip3D(
      [zCur, ePred],
      u3Active && isSamplerFocus ? 0.042 : 0.026,
      [0, 1, 0],
      withSigmaAlpha(SIGMA_COLORS.violetQuarantine, u3Alpha),
      true,
      6,
    );
    // 2. Stochastic fresh re-noising jump stem (`e_hat_j -> alpha_s * e_hat_j + sigma_s * eps`)
    lines.pushDashedSegment(
      ePred,
      zNext,
      0.08,
      0.06,
      u3Active && isSamplerFocus ? 1.55 : 1.0,
      LINE_STYLE_BF16_GOLD,
      u3Alpha * 0.9,
    );

    // Marker at clean prediction landing `e_hat_j`
    solids.push({
      cx: ePred[0],
      cy: ePred[1],
      cz: ePred[2],
      ex: 0.08,
      ey: 0.08,
      ez: 0.08,
      cellFamily: CELL_ACTIVATION_GREEN,
      bayId: 5,
      highlight: hovered === SIGMA_STEERING_PART_IDS.trackU3 || (u3Active && isSamplerFocus) ? 1 : 0,
    });
  }

  for (let j = 0; j < u3PtsW.length; j += 1) {
    const pt = u3PtsW[j]!;
    const isTerminal = j === u3PtsW.length - 1;
    const sz = isTerminal ? (u3Active ? 0.14 : 0.1) : 0.09;
    solids.push({
      cx: pt[0],
      cy: pt[1],
      cz: pt[2],
      ex: sz,
      ey: sz,
      ez: sz,
      cellFamily: CELL_WEIGHT_BLUE,
      bayId: 5,
      highlight: hovered === SIGMA_STEERING_PART_IDS.trackU3 || (u3Active && isTerminal && isSamplerFocus) ? 1 : 0,
    });
  }

  // Active U3 jump-stem mirror inside main sphere when `sampler` subtab is focused
  if (u3Active && isSamplerFocus) {
    for (let j = 0; j < crnData.u3JumpPreds3D.length; j += 1) {
      const zCurM = toWorldOnSphere(origin, S, clampNorm3D(trackU3.points3D[j]!, rClip).point);
      const ePredM = toWorldOnSphere(origin, S, clampNorm3D(crnData.u3JumpPreds3D[j]!, rClip).point);
      const zNextM = toWorldOnSphere(origin, S, clampNorm3D(trackU3.points3D[j + 1]!, rClip).point);
      lines.pushSegment(zCurM, ePredM, 1.5, LINE_STYLE_ACTIVE, 0.72);
      lines.pushDashedSegment(ePredM, zNextM, 0.09, 0.06, 1.15, LINE_STYLE_BF16_GOLD, 0.65);
    }
  }

  ribbons.push({
    cx: SAMPLER_STAGE_ORIGIN[0] + 0.78,
    cy: 0.22,
    cz: SAMPLER_STAGE_ORIGIN[2] + 0.92,
    ex: 0.42,
    ey: 0.08,
    ez: 0.14,
    kind: RIBBON_KIND_BOX,
    colorId: RIBBON_COLOR_PERIWINKLE,
    alpha: u3Active ? 0.88 : 0.45,
  });

  const u3Bounds = computeSigmaBoundsFromPoints(u3BoundPts, 0.22);
  const u3Pick = encodeSigmaPickMetadata({
    viewId: 'steering',
    role: 'sampler_track',
    partId: SIGMA_STEERING_PART_IDS.trackU3,
    slotIndex,
    streamBranch: 'C',
    stepIndex: state.stepIndex,
    tensorKey: SIGMA_STEERING_PART_IDS.trackU3,
    weightHash: weights.weightHash,
    trajectorySource: state.branch.trajectorySource,
    extraTags: { sampler: 'U3_phased_dmd', dmdVariant },
  });
  registerPick(
    {
      ...u3Pick,
      min: u3Bounds.min,
      max: u3Bounds.max,
    },
    {
      partId: SIGMA_STEERING_PART_IDS.trackU3,
      viewId: 'steering',
      role: 'sampler_track',
      layerIndex: weights.config.numHiddenLayers,
      slotIndex,
      streamBranch: 'C',
      tokenIndex: null,
      stepIndex: state.stepIndex,
      semanticTag: u3Pick.semanticTag ?? 'view=steering;role=sampler_track',
      title: trackU3.label,
      summary:
        dmdVariant === 'paper_alg3_M'
          ? 'Paper Alg. 3 initializes sigma(gamma_1)*eps and halts after exact M passes at bar_gamma_{M-1} via fresh re-noise jump stems (c_z = 0, never sign-flips).'
          : 'HF generate() initializes unit randn and runs M+1 passes to gamma_0 via fresh re-noise jump stems (c_z = 0, never sign-flips).',
      badge: `${formatDmdVariantShort(dmdVariant)} · c_z = 0`,
      metrics: [
        { label: 'Variant / Passes', value: `${formatDmdVariantShort(dmdVariant)}` },
        { label: 'Jump Stems', value: `${crnData.u3JumpPreds3D.length} pred + re-noise jumps (ZERO splines)` },
        { label: 'Sign Flip Status', value: 'Never flips (c_z = 0.000)' },
        { label: 'Halts at gamma', value: formatSigmaFixed(trackU3.stepGammas[trackU3.stepGammas.length - 1] ?? 0, 3) },
      ],
    },
  );

  // ============================================================================
  // LANDMARKS (`<= 7` AIRY, WELL-SPACED ANCHORS) & DIMENSION CALIPERS
  // ============================================================================
  const signFlipThreshLabel =
    samplerKind === 'U1_ddpm'
      ? `kappa=${formatSigmaFixed(activeSignFlip.thresholdTau, 3)}`
      : samplerKind === 'U2_ddim'
        ? `eta=${formatSigmaFixed(activeSignFlip.thresholdTau, 3)}`
        : 'c_z=0 (no flip)';

  const coneTitleLandmark =
    analysis.rank === 2
      ? 'Reachable Affine Steering Cone'
      : analysis.rank === 1
        ? '1D Steering Ray Fallback (Rank 1)'
        : 'Fixed Point e_c (Rank 0)';

  landmarks.push(
    {
      id: 'steering_lm_cone',
      label: coneTitleLandmark,
      sublabel: `w=${formatSigmaFixed(w, 2)}, tau=${formatSigmaFixed(tau, 2)} · ||e_hat||=${formatSigmaFixed(cone.normEHat, 3)} ${cone.escapesUnitBall ? '(>1 ext)' : '(in B^16)'}`,
      world:
        analysis.rank === 2
          ? [coneCenter[0], Math.max(coneCenter[1], origin[1] + 0.45), coneCenter[2]]
          : [Math.max(eHatWorld[0] + 0.15, origin[0] + 0.85), Math.max(eHatWorld[1] + 0.12, origin[1] + 0.45), eHatWorld[2]],
      partId: SIGMA_STEERING_PART_IDS.cone,
      tone: cone.escapesUnitBall ? 'gold' : 'cyan',
      align: 'top',
      tier: 'primary',
    },
    {
      id: 'steering_lm_sphere',
      label: 'S^15 (R=1.0) · RMS 0.4330',
      sublabel: `R_clip=${formatSigmaFixed(rClip, 1)} · Rank ${analysis.rank} (${analysis.canInvert2D ? `kappa_2=${formatKappa(analysis.conditionNumber)}` : 'drag locked'})`,
      world: [-S * 0.72, origin[1] + S * 0.88, -0.25],
      partId: SIGMA_STEERING_PART_IDS.sphereUnit,
      tone: 'default',
      align: 'top',
      tier: 'primary',
    },
    {
      id: 'steering_lm_ec',
      label: 'Apex e_c in B^16',
      sublabel: `||e_c||=${formatSigmaFixed(cone.normECond, 3)} · u=e_c-e_u, v=e_c-z_t/a_t`,
      world: [ecWorld[0], ecWorld[1], ecWorld[2]],
      partId: SIGMA_STEERING_PART_IDS.pointEc,
      tone: 'cyan',
      align: 'left',
      tier: 'primary',
    },
    {
      id: 'steering_lm_siphon',
      label: 'Emerald e_fb <- e_c Siphon',
      sublabel: `Unsteered (NEVER e_hat) · A-17=${a17RowsPrenormLcfgSc} rows`,
      world: [SIPHON_BAY_CENTER[0] - 0.45, SIPHON_BAY_CENTER[1] + 0.25, SIPHON_BAY_CENTER[2]],
      partId: SIGMA_STEERING_PART_IDS.siphonEFb,
      tone: 'cyan',
      align: 'left',
      tier: 'primary',
    },
    {
      id: 'steering_lm_a15',
      label: 'A-15 3-Plate RG32F -> e_hat',
      sublabel: '1x16: e_c, e_u, z_t/a_t -> e_hat(w,tau)',
      world: [outputX - 0.65, 0.16, 4.02],
      partId: SIGMA_STEERING_PART_IDS.plateEHat,
      tone: 'default',
      align: 'bottom',
      tier: 'detail',
    },
    {
      id: 'steering_lm_a41',
      label: 'A-41 CRN Samplers (U1 | U2 | U3)',
      sublabel: `${formatSamplerShort(samplerKind)} · ${activeSignFlip.isSignFlipped ? 'Sign Flip c_z < 0' : 'c_z >= 0'} (${signFlipThreshLabel})`,
      world: [
        SAMPLER_STAGE_ORIGIN[0] + SAMPLER_STAGE_SCALE * 0.62,
        SAMPLER_STAGE_ORIGIN[1] + SAMPLER_STAGE_SCALE * 0.85,
        SAMPLER_STAGE_ORIGIN[2],
      ],
      partId:
        samplerKind === 'U1_ddpm'
          ? SIGMA_STEERING_PART_IDS.trackU1
          : samplerKind === 'U2_ddim'
            ? SIGMA_STEERING_PART_IDS.trackU2
            : SIGMA_STEERING_PART_IDS.trackU3,
      tone: activeSignFlip.isSignFlipped ? 'gold' : 'default',
      align: 'right',
      tier: 'primary',
    },
  );

  // Optional 7th landmark when cone visibly escapes `B^16` in `cfg` or `score_temp` subtab
  if (
    exitWorld !== null &&
    cone.sphereExitParam !== null &&
    cone.escapesUnitBall &&
    (isCfgFocus || isStFocus)
  ) {
    landmarks.push({
      id: 'steering_lm_exit',
      label: `Sphere Exit s_max=${formatSigmaFixed(cone.sphereExitParam, 2)}`,
      sublabel: 'Exact S^15 crossing (||x_exit||=1.000)',
      world: [exitWorld[0], exitWorld[1], exitWorld[2]],
      partId: SIGMA_STEERING_PART_IDS.exitMarker,
      tone: 'gold',
      align: 'top',
      tier: 'primary',
    });
  }

  calipers.push(
    {
      id: 'steering_cal_unit_vs_rclip',
      aWorld: [origin[0], origin[1] - S - 0.18, origin[2]],
      bWorld: [origin[0] + S, origin[1] - S - 0.18, origin[2]],
      label: `Unit S^15 R=1.000 (R_clip=${formatSigmaFixed(rClip, 1)}, RMS=0.4330)`,
      partIds: [SIGMA_STEERING_PART_IDS.sphereUnit, SIGMA_STEERING_PART_IDS.cone],
    },
    {
      id: 'steering_cal_siphon_span',
      aWorld: [SIPHON_BAY_CENTER[0], SIPHON_BAY_CENTER[1] + 0.42, SIPHON_BAY_CENTER[2]],
      bWorld: [ecWorld[0], Math.max(ecWorld[1] + 0.45, SIPHON_BAY_CENTER[1] + 0.42), ecWorld[2]],
      label: `e_fb <- e_c BEFORE CFG/ST (A-17 ${a17RowsPrenormLcfgSc} rows)`,
      partIds: [SIGMA_STEERING_PART_IDS.siphonEFb, SIGMA_STEERING_PART_IDS.pointEc],
    },
  );

  // ============================================================================
  // FINALIZE BOUNDS, CAMERA PRESET, BACK-TO-FRONT SORTER, ATLAS & TELEMETRY
  // ============================================================================
  const bounds: AABB = computeSigmaBoundsFromPoints(boundPoints, 0.42);
  const cameraPreset = buildDefaultSigmaCameraPreset('steering', bounds, 0.93);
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

  const committedLen = Math.max(
    state.branch.kvCache.committedLen,
    state.branch.kvCache.materializedLen,
  );
  const kvMaterializedLen = Math.min(state.branch.kvCache.materializedLen, committedLen);
  const coord = createExecutionCoord({
    modelScale: state.branch.modelScale,
    weightHash: weights.weightHash,
    mode: state.branch.mode,
    windowIndex: state.branch.windowIndex,
    stepIndex: state.stepIndex,
    gamma: state.gammaT,
    streamBranch: 'C',
    committedLen,
    kvMaterializedLen,
    layerIndex: weights.config.numHiddenLayers,
    slotIndex,
    branchId: state.branch.branchId,
    trajectorySource: state.branch.trajectorySource,
  });

  // Provenance badges & concise top-strip summary metrics (ZERO forbidden strings!)
  const provenanceBadges: SigmaProvenanceBadge[] = [
    Object.freeze({
      id: 'steering_subtab_badge',
      label: `Subtab · ${formatSubtabLabel(subtab)}`,
      tone: 'canonical',
      detail: `${SIGMA_STEERING_CONE_LABEL} (clipped at R_clip = ${formatSigmaFixed(rClip, 1)}).`,
    }),
    Object.freeze({
      id: 'steering_rank_badge',
      label: sanitizeUiText(cone.rankStatusBadge, `Rank ${analysis.rank}`),
      tone: analysis.canInvert2D ? 'derived' : 'impl_diff',
      detail: sanitizeUiText(
        analysis.diagnosticReason ??
          `Guard #5 passed: ||u||=${formatSigmaFixed(cone.normU, 3)}, ||v||=${formatSigmaFixed(cone.normV, 3)}, kappa_2=${formatKappa(analysis.conditionNumber)}.`,
        'Guard #5 cone rank gate active.',
      ),
    }),
    Object.freeze({
      id: 'steering_siphon_badge',
      label: `e_fb <- e_c Unsteered · A-17 0-Halving (${a17RowsPrenormLcfgSc} rows)`,
      tone: 'canonical',
      detail: `Unsteered e_c siphoned before CFG/ST (NEVER e_hat). Pre-norm LCFG+SC=${a17RowsPrenormLcfgSc}, LT+SC=${a17RowsPrenormLtSc}, LT+EmbCFG+SC=${a17RowsPrenormLtEmbCfgSc}.`,
    }),
    Object.freeze({
      id: 'steering_dmd_badge',
      label: `U3 ${formatDmdVariantShort(dmdVariant)}`,
      tone: dmdVariant === 'paper_alg3_M' ? 'canonical' : 'impl_diff',
      ledgerId: 'S10',
      detail:
        dmdVariant === 'paper_alg3_M'
          ? 'Paper Alg. 3: M passes initialized at sigma(gamma_1)*eps, halting at bar_gamma_{M-1}.'
          : 'HF generate(): M+1 passes initialized at unit randn, halting at gamma_0.',
    }),
  ];

  if (activeSignFlip.isSignFlipped) {
    provenanceBadges.push(
      Object.freeze({
        id: 'steering_signflip_badge',
        label: `Sign Flip c_z < 0 (${formatSamplerShort(samplerKind)}: tau < ${formatSigmaFixed(activeSignFlip.thresholdTau, 3)})`,
        tone: 'impl_diff',
        detail: `Reverse-step z_t coefficient c_z = ${formatSigmaSigned(activeSignFlip.coeffZ, 3)} < 0 at dGamma = ${formatSigmaSigned(activeSignFlip.deltaGamma, 3)}.`,
      }),
    );
  }

  const rankSummaryDetail = analysis.canInvert2D
    ? `k2=${formatKappa(analysis.conditionNumber)}`
    : analysis.rank === 0
      ? 'fixed point'
      : analysis.rank === 1
        ? '1D fallback'
        : 'drag locked';
  const summaryMetrics: SigmaSummaryMetric[] = [
    Object.freeze({
      label: 'Cone Rank',
      value: `Rank ${analysis.rank} (${rankSummaryDetail})`,
      tone: analysis.canInvert2D ? 'emerald' : 'ochre',
    }),
    Object.freeze({
      label: '||e_hat||_2 (16D)',
      value: `${formatSigmaFixed(cone.normEHat, 3)} ${cone.escapesUnitBall ? '(> 1)' : '(<= 1)'}`,
      tone: cone.escapesUnitBall ? 'oxide' : 'emerald',
    }),
    Object.freeze({
      label: 'e_fb Siphon',
      value: `e_c (${a17RowsPrenormLcfgSc} A-17 rows)`,
      tone: 'emerald',
    }),
    Object.freeze({
      label: 'U1 Flip (kappa)',
      value: `${trackU1.signFlip.isSignFlipped ? 'FLIP' : 'OK'} (${formatSigmaFixed(trackU1.signFlip.thresholdTau, 3)})`,
      tone: trackU1.signFlip.isSignFlipped ? 'oxide' : 'cobalt',
    }),
    Object.freeze({
      label: 'U2 Flip (eta)',
      value: `${trackU2.signFlip.isSignFlipped ? 'FLIP' : 'OK'} (${formatSigmaFixed(trackU2.signFlip.thresholdTau, 3)})`,
      tone: trackU2.signFlip.isSignFlipped ? 'oxide' : 'cobalt',
    }),
    Object.freeze({
      label: 'Sampler',
      value: `${formatSamplerShort(samplerKind)} (${formatTimeGridLabel(state.timeGrid)})`,
    }),
  ];

  let activeCellPopover: CellPopoverSpec | null = null;
  if (hovered !== null) {
    const hoveredMeta = pickMetaByPartId[hovered];
    if (hoveredMeta?.popover !== undefined) {
      activeCellPopover = hoveredMeta.popover;
    }
  }

  const viewData: SteeringViewTelemetry = Object.freeze({
    kind: 'steering',
    subtab,
    slotIndex,
    guidanceScale: w,
    scoreTemp: tau,
    wMax,
    tauMin,
    rClip,
    samplerKind,
    dmdVariant,
    timeGrid: state.timeGrid,
    gammaT: state.gammaT,
    gammaS: state.gammaS,
    steeringConeLabel: SIGMA_STEERING_CONE_LABEL,
    cone,
    coplanarDisk: disk,
    rank: analysis.rank,
    isInvertible2D: analysis.canInvert2D,
    conditionNumber: analysis.conditionNumber,
    unsteeredSelfCondCarried: true,
    signFlip: activeSignFlip,
    basis,
    samplerTracks: crnData.tracks,
  });

  return Object.freeze({
    viewId: 'steering',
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
