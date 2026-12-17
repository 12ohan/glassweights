/**
 * Milestone `SIGMA6` Wave 1 Slice 6B — Tier-2 Late-Wave Research Drawer Polish
 * (`src/sigma/app/drawerPolish.ts`).
 *
 * Unlocked strictly after Visual Gates 1 & 2 PASS per Contract `C-7` (`SIGMA0_ARCHITECTURE_AUDIT.md`
 * §4.1, §4.5, §5.1, §5.2, §5.4, §7.1, §11.2 Tier 2, §12, §14.2 `C-7`).
 *
 * Implements 100% Node-testable pure compute helpers AND crisp light-editorial DOM/SVG renderers
 * for all 8 Tier-2 Late-Wave Drawer Polish instruments in exact §11.2 priority order:
 *   1. `A-38` 2D Dual Sign-Flip `(Delta_gamma, tau)` Plane (`computeA38SignFlipPlaneData` + SVG)
 *   2. `A-35` RoPE `U`-Shift `< 16,384` vs `>= 16,384` & Prefix-Permutation Commutativity Probe (`computeA35UShiftProbe`)
 *   3. `A-26`/`A-27` Phase-0 Prefill & 4-State Compute Table (`computeA26A27ComputeTable`)
 *   4. `A-55` Pass-Conditional Mode C Audit (`computeA55PassConditionalAudit`)
 *   5. `A-39` `alpha_{gamma_1}^2` Endpoint Residual Signal Gauge (`computeA39ResidualSignalGauge`)
 *   6. `A-22` Layer-0 Zero-Init Self-Conditioning Check (`computeA22Layer0ZeroInitCheck`)
 *   7. `A-03` 2D Orthogonal Complement Strip (`computeA03ComplementStrip`, strictly 2D — ZERO twin 3D spheres!)
 *   8. `A-61` 1-Click X-Ray Precision Tint Trigger (`renderA61XRayToggleCard` + `computeA61XRayPrecisionLegend`)
 *
 * Hard Clean-Room & Safety Invariants:
 *   - 100% clean-room original TypeScript — zero runtime browser deps, zero ambient RNG,
 *     zero sibling-app or Nano-core imports, zero edits to shared/render/scene files.
 *   - ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` in any UI copy, SVG text, badge, or DOM string.
 *   - Every emitted CSS class already exists in `src/sigma/app/spatial.css`.
 */

import { computeProdSpecMetrics, SPEC_FORMULA_BADGE } from '../archReadouts';
import {
  buildSigmaAttentionMask,
  computeExactAttentionPairs,
  computeLayerNLDeadDenseFraction,
  computeModeCPairParity,
  runGqaAttention,
  SIGMA_LAYER_NL_OPERATORS,
  type SigmaModeCPairParityResult,
} from '../attention';
import { assembleLayer0Continuous } from '../forward';
import type { SigmaModeCDrafterMode, SigmaModeCSchedule } from '../modeC';
import { getDefaultCoResidentSigmaWeights } from '../parameters';
import { createSigmaPrng, deriveSigmaSeed } from '../prng';
import {
  applyLlama4QueryScaleInPlace,
  applySplitHalfRopeInPlace,
  buildSigmaRopeTables,
  computeLlama4QueryScale,
  createSigmaYarnConfigFromMini,
  SIGMA_LLAMA4_SCALING_BETA,
  SIGMA_ORIGINAL_MAX_POS,
} from '../rope';
import {
  alphaFromGammaFp64,
  alphaSqFromGammaFp64,
  checkSignFlip,
  computeDeltaVarFp64,
  computeEtaFp64,
  computeKappaFp64,
  computePriorLossFp64,
  sigmaFromGammaFp64,
  sigmaSqFromGammaFp64,
} from '../schedule';
import {
  findForbiddenSigmaString,
  formatSigmaFixed,
  formatSigmaSigned,
  SIGMA_COLOR_HEX,
} from '../scene/provenance';
import {
  SIGMA_MINI_CONFIGS,
  SIGMA_PRECISION_STRATIGRAPHY,
  SIGMA_PROD_CONFIGS,
  SIGMA_SCHEDULE_PRESETS,
} from '../spec';
import {
  computeProjectionBasis3DFp64,
  computeRetainedEnergyRho3,
  ISOTROPIC_RHO3_REF,
  projectTo3D,
  RMS_PROJECTED_RADIUS_16D,
  type SigmaVectorLike,
} from '../steering';
import type {
  SigmaBasisMode,
  SigmaMaskKind,
  SigmaModelScale,
  SigmaProjectionBasis3D,
  SigmaSamplerKind,
  SigmaSchedulePresetId,
  SigmaSignFlipStatus,
  SigmaWeights,
} from '../types';
import type {
  SigmaDrawerPolishContext,
  SigmaDrawerPolishItemId,
  SigmaDrawerPolishPlugin,
  SigmaViewId,
} from './types';

// ============================================================================
// ORDERED TIER-2 POLISH CATALOG & CLEAN-STRING UTILITIES
// ============================================================================

/** Canonical §11.2 priority order for all 8 Tier-2 Late-Wave Drawer Polish items (`C-7`). */
export const SIGMA_DRAWER_POLISH_ITEM_ORDER: readonly SigmaDrawerPolishItemId[] = Object.freeze([
  'a38_sign_flip_plane',
  'a35_u_shift_probe',
  'a26_a27_phase0_table',
  'a55_mode_c_audit',
  'a39_alpha_gamma1_gauge',
  'a22_layer0_zero_init',
  'a03_complement_strip',
  'a61_xray_precision_tint',
]);

export interface SigmaDrawerPolishCallbacks {
  readonly onToggleXRayPrecisionTint?: (enabled: boolean) => void;
  /** Optional host-managed `A-61` X-Ray Precision Tint state (keeps off-Macro views synced). */
  readonly xrayEnabled?: boolean;
}

export interface SigmaTier2DrawerPolishHandle {
  readonly root: HTMLElement;
  readonly itemIds: readonly SigmaDrawerPolishItemId[];
  update(ctx: SigmaDrawerPolishContext, callbacks?: SigmaDrawerPolishCallbacks): void;
  destroy(): void;
}

const C4_PRESET_ORDER: readonly SigmaSchedulePresetId[] = Object.freeze([
  'ms_susreg_3b',
  'ms_susreg_8b',
  'sigma_unreg_3b',
  'hf_bug_a_fallback',
]);

const DEFAULT_A35_PROBE_POSITIONS: readonly number[] = Object.freeze([
  0,
  4096,
  16383,
  16384,
  32768,
]);

const FONT_MONO =
  "ui-monospace, 'SFMono-Regular', 'JetBrains Mono', Menlo, Monaco, Consolas, monospace";
const FONT_SANS =
  "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";

function sanitizePolishText(raw: string): string {
  if (findForbiddenSigmaString(raw) === null) {
    return raw;
  }
  return raw
    .replace(/Infinity/gi, 'unbounded')
    .replace(/∞/g, 'unbounded')
    .replace(/\bNaN\b/g, 'not-a-number')
    .replace(/\bundefined\b/g, 'n/a');
}

function escapeXml(raw: string): string {
  return sanitizePolishText(raw)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function formatSciSafe(val: number, digits = 2): string {
  if (!Number.isFinite(val)) return '0-norm / indeterminate';
  if (val === 0) return '0.000000';
  const abs = Math.abs(val);
  if (abs >= 1e-4 && abs < 1e4) {
    return formatSigmaFixed(val, Math.max(digits, 4));
  }
  return sanitizePolishText(val.toExponential(Math.max(1, Math.min(6, Math.trunc(digits)))));
}

function formatFlopsCompact(flops: number): string {
  if (!Number.isFinite(flops) || flops < 0) return 'n/a';
  if (flops >= 1e12) return `${formatSigmaFixed(flops / 1e12, 2)} TF`;
  if (flops >= 1e9) return `${formatSigmaFixed(flops / 1e9, 2)} GF`;
  if (flops >= 1e6) return `${formatSigmaFixed(flops / 1e6, 2)} MF`;
  if (flops >= 1e3) return `${formatSigmaFixed(flops / 1e3, 1)} KF`;
  return `${Math.round(flops)} F`;
}

function formatInt(val: number): string {
  if (!Number.isFinite(val)) return '0';
  return Math.round(val).toLocaleString('en-US');
}

function makeEl<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = sanitizePolishText(text);
  return el;
}

function makeSvgEl<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs?: Readonly<Record<string, string | number>>,
  text?: string,
): SVGElementTagNameMap[K] {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, sanitizePolishText(String(v)));
    }
  }
  if (text !== undefined) {
    el.textContent = sanitizePolishText(text);
  }
  return el;
}

function getCoResidentWeightsForScale(scale: SigmaModelScale): SigmaWeights {
  const co = getDefaultCoResidentSigmaWeights();
  return scale === '8b' ? co.c2 : co.c1;
}

const MAX_POLISH_MEMO_ENTRIES = 64;
function setBoundedMemo<V>(cache: Map<string, V>, key: string, value: V): V {
  if (cache.size >= MAX_POLISH_MEMO_ENTRIES) {
    const oldestKey = cache.keys().next().value;
    if (oldestKey !== undefined) {
      cache.delete(oldestKey);
    }
  }
  cache.set(key, value);
  return value;
}

const a35MemoCache = new Map<string, SigmaA35UShiftProbeResult>();
const a26MemoCache = new Map<string, SigmaA26A27ComputeTableResult>();
const a55MemoCache = new Map<string, SigmaA55PassConditionalAuditResult>();
const a39MemoCache = new Map<string, SigmaA39ResidualSignalGaugeResult>();
const a22MemoCache = new Map<string, SigmaA22Layer0ZeroInitResult>();
const a03FallbackMemoCache = new Map<string, SigmaA03ComplementStripResult>();

function makePolishCardHeader(
  rank: number,
  code: string,
  title: string,
  chipText: string,
  canonicalChip = true,
): HTMLDivElement {
  const head = makeEl('div', 'sigma-drawer-card-head');
  head.append(
    makeEl('span', 'sigma-drawer-card-title', `${rank}. ${code} ${title}`),
    makeEl(
      'span',
      canonicalChip ? 'sigma-drawer-chip sigma-drawer-chip--canonical' : 'sigma-drawer-chip',
      chipText,
    ),
  );
  return head;
}

// ============================================================================
// 1. `A-38` 2D DUAL SIGN-FLIP `(Delta_gamma, tau)` PLANE
// ============================================================================

export type SigmaA38SignFlipRegionId =
  | 'both_stable'
  | 'u1_flips_u2_stable'
  | 'both_flip';

export interface SigmaA38PlaneSample {
  readonly dGamma: number;
  /** Exact `U1` (DDPM) boundary `tau = kappa(dGamma) = -expm1(dGamma)`. */
  readonly u1BoundaryTau: number;
  /** Exact `U2` (DDIM) boundary `tau = eta(dGamma) = -expm1(dGamma / 2)`. */
  readonly u2BoundaryTau: number;
}

export interface SigmaA38RegionDescriptor {
  readonly id: SigmaA38SignFlipRegionId;
  readonly label: string;
  readonly condition: string;
  readonly strokeHex: string;
  readonly fillHex: string;
}

export interface SigmaA38OperatingPoint {
  readonly dGammaCurr: number;
  readonly tauCurr: number;
  readonly clampedDGamma: number;
  readonly clampedTau: number;
  readonly isClampedToDomain: boolean;
  readonly sampler: SigmaSamplerKind;
  readonly u1BoundaryTau: number;
  readonly u2BoundaryTau: number;
  readonly u1Status: SigmaSignFlipStatus;
  readonly u2Status: SigmaSignFlipStatus;
  readonly u1Flips: boolean;
  readonly u2Flips: boolean;
  readonly regionId: SigmaA38SignFlipRegionId;
  readonly regionLabel: string;
}

export interface SigmaA38Ddim32Reference {
  readonly label: string;
  readonly dGamma: number;
  readonly tau: number;
  readonly u1BoundaryTau: number;
  readonly u2BoundaryTau: number;
  readonly citation: string;
}

export interface SigmaA38SignFlipPlaneOptions {
  readonly dGammaMin?: number;
  readonly dGammaMax?: number;
  readonly tauMin?: number;
  readonly tauMax?: number;
  readonly sampleCount?: number;
  readonly dGammaCurr?: number;
  readonly tauCurr?: number;
  readonly sampler?: SigmaSamplerKind;
}

export interface SigmaA38SignFlipPlaneData {
  readonly dGammaMin: number;
  readonly dGammaMax: number;
  readonly tauMin: number;
  readonly tauMax: number;
  readonly samples: readonly SigmaA38PlaneSample[];
  readonly regions: readonly SigmaA38RegionDescriptor[];
  readonly activePoint: SigmaA38OperatingPoint;
  readonly ddim32Reference: SigmaA38Ddim32Reference;
  /** Certifies `0 < eta(dGamma) < kappa(dGamma) < 1` strictly across every sample. */
  readonly strictBoundaryOrderingVerified: boolean;
}

const A38_REGIONS: readonly SigmaA38RegionDescriptor[] = Object.freeze([
  Object.freeze({
    id: 'both_stable',
    label: 'Both Stable',
    condition: 'tau >= -expm1(Delta_gamma)',
    strokeHex: SIGMA_COLOR_HEX.emeraldSelfCond,
    fillHex: '#EAF6F1',
  }),
  Object.freeze({
    id: 'u1_flips_u2_stable',
    label: 'U1 Flips / U2 Stable',
    condition: '-expm1(Delta_gamma / 2) <= tau < -expm1(Delta_gamma)',
    strokeHex: SIGMA_COLOR_HEX.ochreWeir,
    fillHex: '#FDF6EA',
  }),
  Object.freeze({
    id: 'both_flip',
    label: 'Both Flip c_z < 0',
    condition: 'tau < -expm1(Delta_gamma / 2)',
    strokeHex: SIGMA_COLOR_HEX.stream2Oxide,
    fillHex: '#FCEEEC',
  }),
]);

function classifyA38Region(
  u1Flips: boolean,
  u2Flips: boolean,
): { readonly id: SigmaA38SignFlipRegionId; readonly label: string } {
  if (u1Flips && u2Flips) {
    return { id: 'both_flip', label: 'Both Flip c_z < 0' };
  }
  if (u1Flips) {
    return { id: 'u1_flips_u2_stable', label: 'U1 Flips / U2 Stable' };
  }
  return { id: 'both_stable', label: 'Both Stable' };
}

/**
 * Pure Node-testable compute helper for `A-38` 2D Dual Sign-Flip `(Delta_gamma, tau)` Plane.
 * Evaluates exact cancellation-safe `U1` (`tau = -expm1(dGamma)`) and `U2` (`tau = -expm1(dGamma/2)`)
 * sign-flip boundaries across `dGamma in [-4.0, -0.05]`, `tau in [0.05, 1.0]`, and classifies the
 * live active operating point `(dGamma_curr, tau_curr)`.
 */
export function computeA38SignFlipPlaneData(
  options?: SigmaA38SignFlipPlaneOptions,
): SigmaA38SignFlipPlaneData {
  const rawMin = options?.dGammaMin ?? -4.0;
  const rawMax = options?.dGammaMax ?? -0.05;
  const dGammaMin = Number.isFinite(rawMin) ? Math.min(rawMin, -0.06) : -4.0;
  const dGammaMax = Number.isFinite(rawMax) ? Math.min(Math.max(rawMax, dGammaMin + 0.05), -0.001) : -0.05;

  const rawTauMin = options?.tauMin ?? 0.05;
  const rawTauMax = options?.tauMax ?? 1.0;
  const tauMin = Number.isFinite(rawTauMin) ? clamp(rawTauMin, 0.001, 0.95) : 0.05;
  const tauMax = Number.isFinite(rawTauMax) ? clamp(Math.max(rawTauMax, tauMin + 0.05), 0.1, 1.0) : 1.0;

  const sampleCount = Math.max(8, Math.min(256, Math.trunc(options?.sampleCount ?? 80)));

  const default3bBounds = SIGMA_SCHEDULE_PRESETS.ms_susreg_3b.gammaBounds;
  const defaultDGamma = -(default3bBounds[1] - default3bBounds[0]) / 4;
  const rawDGammaCurr = options?.dGammaCurr ?? defaultDGamma;
  const dGammaCurr =
    Number.isFinite(rawDGammaCurr) && rawDGammaCurr < 0 ? rawDGammaCurr : defaultDGamma;
  const rawTauCurr = options?.tauCurr ?? 0.75;
  const tauCurr = Number.isFinite(rawTauCurr) && rawTauCurr > 0 ? rawTauCurr : 0.75;
  const sampler: SigmaSamplerKind = options?.sampler ?? 'U2_ddim';

  const samples: SigmaA38PlaneSample[] = [];
  let strictBoundaryOrderingVerified = true;
  const denom = sampleCount - 1;
  for (let i = 0; i < sampleCount; i += 1) {
    const dGamma = dGammaMin + (i / denom) * (dGammaMax - dGammaMin);
    const u1BoundaryTau = computeKappaFp64(dGamma, 0.0);
    const u2BoundaryTau = computeEtaFp64(dGamma, 0.0);
    if (!(u2BoundaryTau > 0.0 && u2BoundaryTau < u1BoundaryTau && u1BoundaryTau < 1.0)) {
      strictBoundaryOrderingVerified = false;
    }
    samples.push(
      Object.freeze({
        dGamma,
        u1BoundaryTau,
        u2BoundaryTau,
      }),
    );
  }

  const u1Status = checkSignFlip('U1_ddpm', dGammaCurr, 0.0, tauCurr);
  const u2Status = checkSignFlip('U2_ddim', dGammaCurr, 0.0, tauCurr);
  const u1Flips = u1Status.isSignFlipped;
  const u2Flips = u2Status.isSignFlipped;
  const region = classifyA38Region(u1Flips, u2Flips);

  const clampedDGamma = clamp(dGammaCurr, dGammaMin, dGammaMax);
  const clampedTau = clamp(tauCurr, tauMin, tauMax);
  const isClampedToDomain =
    Math.abs(clampedDGamma - dGammaCurr) > 1e-12 || Math.abs(clampedTau - tauCurr) > 1e-12;

  const activePoint: SigmaA38OperatingPoint = Object.freeze({
    dGammaCurr,
    tauCurr,
    clampedDGamma,
    clampedTau,
    isClampedToDomain,
    sampler,
    u1BoundaryTau: u1Status.thresholdTau,
    u2BoundaryTau: u2Status.thresholdTau,
    u1Status,
    u2Status,
    u1Flips,
    u2Flips,
    regionId: region.id,
    regionLabel: region.label,
  });

  // Canonical arxiv.tex:4372-4374 DDIM-32 Sigma-unreg-3B collapse reference:
  // gamma_0 = -8.188, gamma_1 = 5.0 -> dGamma = -13.188 / 32 = -0.412125 -> eta = 0.1862!
  const unreg = SIGMA_SCHEDULE_PRESETS.sigma_unreg_3b;
  const refDGamma = -(unreg.gammaMax - unreg.gammaMin) / 32.0;
  const ddim32Reference: SigmaA38Ddim32Reference = Object.freeze({
    label: 'DDIM-32 Sigma-unreg-3B',
    dGamma: refDGamma,
    tau: 0.2,
    u1BoundaryTau: computeKappaFp64(refDGamma, 0.0),
    u2BoundaryTau: computeEtaFp64(refDGamma, 0.0),
    citation: 'arxiv.tex:4372-4374 (eta = 0.1862)',
  });

  return Object.freeze({
    dGammaMin,
    dGammaMax,
    tauMin,
    tauMax,
    samples: Object.freeze(samples),
    regions: A38_REGIONS,
    activePoint,
    ddim32Reference,
    strictBoundaryOrderingVerified,
  });
}

interface A38SvgGeometry {
  readonly width: number;
  readonly height: number;
  readonly padL: number;
  readonly padR: number;
  readonly padT: number;
  readonly padB: number;
  readonly plotW: number;
  readonly plotH: number;
  readonly polyTop: string;
  readonly polyMid: string;
  readonly polyBot: string;
  readonly lineU1: string;
  readonly lineU2: string;
  readonly activeX: number;
  readonly activeY: number;
  readonly activeColor: string;
  readonly refX: number;
  readonly refY: number;
  readonly mapX: (dg: number) => number;
  readonly mapY: (tau: number) => number;
}

function buildA38SvgGeometry(data: SigmaA38SignFlipPlaneData): A38SvgGeometry {
  const width = 344;
  const height = 196;
  const padL = 42;
  const padR = 14;
  const padT = 14;
  const padB = 30;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const dgSpan = Math.max(1e-9, data.dGammaMax - data.dGammaMin);
  const tauSpan = Math.max(1e-9, data.tauMax - data.tauMin);

  const mapX = (dg: number): number => padL + ((dg - data.dGammaMin) / dgSpan) * plotW;
  const mapY = (tau: number): number => padT + (1.0 - (tau - data.tauMin) / tauSpan) * plotH;

  const u1Pts: string[] = [];
  const u2Pts: string[] = [];
  const u1Rev: string[] = [];
  const u2Rev: string[] = [];

  for (let i = 0; i < data.samples.length; i += 1) {
    const s = data.samples[i]!;
    const x = mapX(s.dGamma).toFixed(1);
    const y1 = mapY(clamp(s.u1BoundaryTau, data.tauMin, data.tauMax)).toFixed(1);
    const y2 = mapY(clamp(s.u2BoundaryTau, data.tauMin, data.tauMax)).toFixed(1);
    u1Pts.push(`${x},${y1}`);
    u2Pts.push(`${x},${y2}`);
  }
  for (let i = data.samples.length - 1; i >= 0; i -= 1) {
    u1Rev.push(u1Pts[i]!);
    u2Rev.push(u2Pts[i]!);
  }

  const xLeft = mapX(data.dGammaMin).toFixed(1);
  const xRight = mapX(data.dGammaMax).toFixed(1);
  const yTop = mapY(data.tauMax).toFixed(1);
  const yBot = mapY(data.tauMin).toFixed(1);

  const polyTop = [`${xLeft},${yTop}`, `${xRight},${yTop}`, ...u1Rev].join(' ');
  const polyMid = [...u1Pts, ...u2Rev].join(' ');
  const polyBot = [...u2Pts, `${xRight},${yBot}`, `${xLeft},${yBot}`].join(' ');

  const activeX = mapX(data.activePoint.clampedDGamma);
  const activeY = mapY(data.activePoint.clampedTau);
  const activeColor =
    data.activePoint.regionId === 'both_flip'
      ? SIGMA_COLOR_HEX.stream2Oxide
      : data.activePoint.regionId === 'u1_flips_u2_stable'
        ? SIGMA_COLOR_HEX.ochreWeir
        : SIGMA_COLOR_HEX.emeraldSelfCond;

  const refX = mapX(clamp(data.ddim32Reference.dGamma, data.dGammaMin, data.dGammaMax));
  const refY = mapY(clamp(data.ddim32Reference.tau, data.tauMin, data.tauMax));

  return {
    width,
    height,
    padL,
    padR,
    padT,
    padB,
    plotW,
    plotH,
    polyTop,
    polyMid,
    polyBot,
    lineU1: u1Pts.join(' '),
    lineU2: u2Pts.join(' '),
    activeX,
    activeY,
    activeColor,
    refX,
    refY,
    mapX,
    mapY,
  };
}

/** Pure Node-testable SVG string renderer for the `A-38` 2D Dual Sign-Flip Plane. */
export function buildA38SignFlipPlaneSvgMarkup(data: SigmaA38SignFlipPlaneData): string {
  const g = buildA38SvgGeometry(data);
  const xTicks = [-4.0, -3.0, -2.0, -1.0, -0.05];
  const yTicks = [0.05, 0.25, 0.5, 0.75, 1.0];

  const gridLines: string[] = [];
  const axisLabels: string[] = [];

  for (const xv of xTicks) {
    const x = g.mapX(xv);
    gridLines.push(
      `<line x1="${x.toFixed(1)}" y1="${g.padT}" x2="${x.toFixed(1)}" y2="${g.padT + g.plotH}" stroke="#E2E8F0" stroke-width="0.8" />`,
    );
    axisLabels.push(
      `<text x="${x.toFixed(1)}" y="${g.padT + g.plotH + 13}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.5" fill="#64748B">${escapeXml(formatSigmaFixed(xv, xv === -0.05 ? 2 : 1))}</text>`,
    );
  }
  for (const yv of yTicks) {
    const y = g.mapY(yv);
    gridLines.push(
      `<line x1="${g.padL}" y1="${y.toFixed(1)}" x2="${g.padL + g.plotW}" y2="${y.toFixed(1)}" stroke="#E2E8F0" stroke-width="0.8" />`,
    );
    axisLabels.push(
      `<text x="${g.padL - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-family="${FONT_MONO}" font-size="8.5" fill="#64748B">${escapeXml(formatSigmaFixed(yv, 2))}</text>`,
    );
  }

  const lblStableX = g.mapX(-0.92).toFixed(1);
  const lblStableY = g.mapY(0.89).toFixed(1);
  const lblMidX = g.mapX(-1.46).toFixed(1);
  const lblMidY1 = (g.mapY(0.64) - 4).toFixed(1);
  const lblMidY2 = (g.mapY(0.64) + 6).toFixed(1);
  const lblFlipX = g.mapX(-2.95).toFixed(1);
  const lblFlipY = g.mapY(0.28).toFixed(1);

  const aria = escapeXml(
    `A-38 2D Dual Sign-Flip Plane: active dGamma=${formatSigmaFixed(data.activePoint.dGammaCurr, 3)}, tau=${formatSigmaFixed(data.activePoint.tauCurr, 3)}, region=${data.activePoint.regionLabel}`,
  );

  return [
    `<svg viewBox="0 0 ${g.width} ${g.height}" class="sigma-drawer-spark-svg" role="img" aria-label="${aria}" data-testid="sigma-polish-a38-svg">`,
    `<rect x="0" y="0" width="${g.width}" height="${g.height}" fill="#FAFBFD" />`,
    `<polygon points="${g.polyTop}" fill="#EAF6F1" data-region="both_stable" />`,
    `<polygon points="${g.polyMid}" fill="#FDF6EA" data-region="u1_flips_u2_stable" />`,
    `<polygon points="${g.polyBot}" fill="#FCEEEC" data-region="both_flip" />`,
    ...gridLines,
    `<rect x="${g.padL}" y="${g.padT}" width="${g.plotW}" height="${g.plotH}" fill="none" stroke="#CBD5E1" stroke-width="1" />`,
    `<polyline points="${g.lineU1}" fill="none" stroke="${SIGMA_COLOR_HEX.stream1Cobalt}" stroke-width="2" stroke-linejoin="round" data-curve="u1_boundary" />`,
    `<polyline points="${g.lineU2}" fill="none" stroke="${SIGMA_COLOR_HEX.stream2Oxide}" stroke-width="2" stroke-dasharray="4 2.5" stroke-linejoin="round" data-curve="u2_boundary" />`,
    `<text x="${lblStableX}" y="${lblStableY}" text-anchor="middle" font-family="${FONT_SANS}" font-size="8.5" font-weight="700" fill="#1F8A65">Both Stable</text>`,
    `<text x="${lblMidX}" y="${lblMidY1}" text-anchor="middle" font-family="${FONT_SANS}" font-size="8" font-weight="700" fill="#92540C">U1 Flips /</text>`,
    `<text x="${lblMidX}" y="${lblMidY2}" text-anchor="middle" font-family="${FONT_SANS}" font-size="8" font-weight="700" fill="#92540C">U2 Stable</text>`,
    `<text x="${lblFlipX}" y="${lblFlipY}" text-anchor="middle" font-family="${FONT_SANS}" font-size="8.5" font-weight="700" fill="#991B1B">Both Flip c_z &lt; 0</text>`,
    `<polygon points="${g.refX.toFixed(1)},${(g.refY - 4).toFixed(1)} ${(g.refX + 4).toFixed(1)},${g.refY.toFixed(1)} ${g.refX.toFixed(1)},${(g.refY + 4).toFixed(1)} ${(g.refX - 4).toFixed(1)},${g.refY.toFixed(1)}" fill="#FFFFFF" stroke="#475569" stroke-width="1.3" data-marker="ddim32_ref" />`,
    `<line x1="${g.activeX.toFixed(1)}" y1="${g.padT}" x2="${g.activeX.toFixed(1)}" y2="${g.padT + g.plotH}" stroke="${g.activeColor}" stroke-width="1" stroke-dasharray="2.5 2.5" opacity="0.7" />`,
    `<line x1="${g.padL}" y1="${g.activeY.toFixed(1)}" x2="${g.padL + g.plotW}" y2="${g.activeY.toFixed(1)}" stroke="${g.activeColor}" stroke-width="1" stroke-dasharray="2.5 2.5" opacity="0.7" />`,
    `<circle cx="${g.activeX.toFixed(1)}" cy="${g.activeY.toFixed(1)}" r="5.5" fill="#FFFFFF" stroke="${g.activeColor}" stroke-width="1.6" data-marker="active_operating_point" />`,
    `<circle cx="${g.activeX.toFixed(1)}" cy="${g.activeY.toFixed(1)}" r="2.7" fill="${g.activeColor}" />`,
    ...axisLabels,
    `<text x="${(g.padL + g.plotW * 0.5).toFixed(1)}" y="${g.height - 4}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="#475569">Delta_gamma = gamma_s - gamma_t</text>`,
    `<text x="11" y="${(g.padT + g.plotH * 0.5).toFixed(1)}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="#475569" transform="rotate(-90 11 ${(g.padT + g.plotH * 0.5).toFixed(1)})">tau</text>`,
    '</svg>',
  ].join('');
}

/** DOM SVG renderer for `A-38` 2D Dual Sign-Flip Plane (compatible with real DOM & Node mock DOM). */
export function renderA38SignFlipPlaneSvg(data: SigmaA38SignFlipPlaneData): SVGSVGElement {
  const g = buildA38SvgGeometry(data);
  const svg = makeSvgEl('svg', {
    viewBox: `0 0 ${g.width} ${g.height}`,
    class: 'sigma-drawer-spark-svg',
    role: 'img',
    'aria-label': `A-38 2D Dual Sign-Flip Plane: active dGamma=${formatSigmaFixed(data.activePoint.dGammaCurr, 3)}, tau=${formatSigmaFixed(data.activePoint.tauCurr, 3)}, region=${data.activePoint.regionLabel}`,
  });
  svg.dataset.testid = 'sigma-polish-a38-svg';

  svg.appendChild(makeSvgEl('rect', { x: 0, y: 0, width: g.width, height: g.height, fill: '#FAFBFD' }));
  svg.appendChild(makeSvgEl('polygon', { points: g.polyTop, fill: '#EAF6F1', 'data-region': 'both_stable' }));
  svg.appendChild(makeSvgEl('polygon', { points: g.polyMid, fill: '#FDF6EA', 'data-region': 'u1_flips_u2_stable' }));
  svg.appendChild(makeSvgEl('polygon', { points: g.polyBot, fill: '#FCEEEC', 'data-region': 'both_flip' }));

  const xTicks = [-4.0, -3.0, -2.0, -1.0, -0.05];
  const yTicks = [0.05, 0.25, 0.5, 0.75, 1.0];

  for (const xv of xTicks) {
    const x = g.mapX(xv).toFixed(1);
    svg.appendChild(
      makeSvgEl('line', {
        x1: x,
        y1: g.padT,
        x2: x,
        y2: g.padT + g.plotH,
        stroke: '#E2E8F0',
        'stroke-width': '0.8',
      }),
    );
  }
  for (const yv of yTicks) {
    const y = g.mapY(yv).toFixed(1);
    svg.appendChild(
      makeSvgEl('line', {
        x1: g.padL,
        y1: y,
        x2: g.padL + g.plotW,
        y2: y,
        stroke: '#E2E8F0',
        'stroke-width': '0.8',
      }),
    );
  }

  svg.appendChild(
    makeSvgEl('rect', {
      x: g.padL,
      y: g.padT,
      width: g.plotW,
      height: g.plotH,
      fill: 'none',
      stroke: '#CBD5E1',
      'stroke-width': '1',
    }),
  );

  svg.appendChild(
    makeSvgEl('polyline', {
      points: g.lineU1,
      fill: 'none',
      stroke: SIGMA_COLOR_HEX.stream1Cobalt,
      'stroke-width': '2',
      'stroke-linejoin': 'round',
      'data-curve': 'u1_boundary',
    }),
  );
  svg.appendChild(
    makeSvgEl('polyline', {
      points: g.lineU2,
      fill: 'none',
      stroke: SIGMA_COLOR_HEX.stream2Oxide,
      'stroke-width': '2',
      'stroke-dasharray': '4 2.5',
      'stroke-linejoin': 'round',
      'data-curve': 'u2_boundary',
    }),
  );

  svg.appendChild(
    makeSvgEl(
      'text',
      {
        x: g.mapX(-0.92).toFixed(1),
        y: g.mapY(0.89).toFixed(1),
        'text-anchor': 'middle',
        'font-family': FONT_SANS,
        'font-size': '8.5',
        'font-weight': '700',
        fill: '#1F8A65',
      },
      'Both Stable',
    ),
  );
  svg.appendChild(
    makeSvgEl(
      'text',
      {
        x: g.mapX(-1.46).toFixed(1),
        y: (g.mapY(0.64) - 4).toFixed(1),
        'text-anchor': 'middle',
        'font-family': FONT_SANS,
        'font-size': '8',
        'font-weight': '700',
        fill: '#92540C',
      },
      'U1 Flips /',
    ),
  );
  svg.appendChild(
    makeSvgEl(
      'text',
      {
        x: g.mapX(-1.46).toFixed(1),
        y: (g.mapY(0.64) + 6).toFixed(1),
        'text-anchor': 'middle',
        'font-family': FONT_SANS,
        'font-size': '8',
        'font-weight': '700',
        fill: '#92540C',
      },
      'U2 Stable',
    ),
  );
  svg.appendChild(
    makeSvgEl(
      'text',
      {
        x: g.mapX(-2.95).toFixed(1),
        y: g.mapY(0.28).toFixed(1),
        'text-anchor': 'middle',
        'font-family': FONT_SANS,
        'font-size': '8.5',
        'font-weight': '700',
        fill: '#991B1B',
      },
      'Both Flip c_z < 0',
    ),
  );

  svg.appendChild(
    makeSvgEl('polygon', {
      points: `${g.refX.toFixed(1)},${(g.refY - 4).toFixed(1)} ${(g.refX + 4).toFixed(1)},${g.refY.toFixed(1)} ${g.refX.toFixed(1)},${(g.refY + 4).toFixed(1)} ${(g.refX - 4).toFixed(1)},${g.refY.toFixed(1)}`,
      fill: '#FFFFFF',
      stroke: '#475569',
      'stroke-width': '1.3',
      'data-marker': 'ddim32_ref',
    }),
  );

  svg.appendChild(
    makeSvgEl('line', {
      x1: g.activeX.toFixed(1),
      y1: g.padT,
      x2: g.activeX.toFixed(1),
      y2: g.padT + g.plotH,
      stroke: g.activeColor,
      'stroke-width': '1',
      'stroke-dasharray': '2.5 2.5',
      opacity: '0.7',
    }),
  );
  svg.appendChild(
    makeSvgEl('line', {
      x1: g.padL,
      y1: g.activeY.toFixed(1),
      x2: g.padL + g.plotW,
      y2: g.activeY.toFixed(1),
      stroke: g.activeColor,
      'stroke-width': '1',
      'stroke-dasharray': '2.5 2.5',
      opacity: '0.7',
    }),
  );
  svg.appendChild(
    makeSvgEl('circle', {
      cx: g.activeX.toFixed(1),
      cy: g.activeY.toFixed(1),
      r: '5.5',
      fill: '#FFFFFF',
      stroke: g.activeColor,
      'stroke-width': '1.6',
      'data-marker': 'active_operating_point',
    }),
  );
  svg.appendChild(
    makeSvgEl('circle', {
      cx: g.activeX.toFixed(1),
      cy: g.activeY.toFixed(1),
      r: '2.7',
      fill: g.activeColor,
    }),
  );

  for (const xv of xTicks) {
    svg.appendChild(
      makeSvgEl(
        'text',
        {
          x: g.mapX(xv).toFixed(1),
          y: g.padT + g.plotH + 13,
          'text-anchor': 'middle',
          'font-family': FONT_MONO,
          'font-size': '8.5',
          fill: '#64748B',
        },
        formatSigmaFixed(xv, xv === -0.05 ? 2 : 1),
      ),
    );
  }
  for (const yv of yTicks) {
    svg.appendChild(
      makeSvgEl(
        'text',
        {
          x: g.padL - 5,
          y: (g.mapY(yv) + 3).toFixed(1),
          'text-anchor': 'end',
          'font-family': FONT_MONO,
          'font-size': '8.5',
          fill: '#64748B',
        },
        formatSigmaFixed(yv, 2),
      ),
    );
  }

  const midY = (g.padT + g.plotH * 0.5).toFixed(1);
  svg.appendChild(
    makeSvgEl(
      'text',
      {
        x: (g.padL + g.plotW * 0.5).toFixed(1),
        y: g.height - 4,
        'text-anchor': 'middle',
        'font-family': FONT_MONO,
        'font-size': '8.5',
        'font-weight': '700',
        fill: '#475569',
      },
      'Delta_gamma = gamma_s - gamma_t',
    ),
  );
  svg.appendChild(
    makeSvgEl(
      'text',
      {
        x: 11,
        y: midY,
        'text-anchor': 'middle',
        'font-family': FONT_MONO,
        'font-size': '8.5',
        'font-weight': '700',
        fill: '#475569',
        transform: `rotate(-90 11 ${midY})`,
      },
      'tau',
    ),
  );

  return svg;
}

export function renderA38SignFlipPlaneCard(data: SigmaA38SignFlipPlaneData): HTMLElement {
  const card = makeEl('article', 'sigma-drawer-card');
  card.dataset.polishItem = 'a38_sign_flip_plane';
  card.dataset.polishRank = '1';
  card.dataset.testid = 'sigma-polish-card-a38';

  card.appendChild(
    makePolishCardHeader(1, 'A-38', '2D Dual Sign-Flip (Delta_gamma, tau) Plane', data.activePoint.regionLabel),
  );

  card.appendChild(renderA38SignFlipPlaneSvg(data));

  const grid = makeEl('div', 'sigma-kv-grid');
  const metrics: readonly [string, string][] = [
    [
      'Active (dGamma, tau)',
      `(${formatSigmaFixed(data.activePoint.dGammaCurr, 3)}, ${formatSigmaFixed(data.activePoint.tauCurr, 2)})`,
    ],
    ['Active Region', data.activePoint.regionLabel],
    [
      'U1 Boundary kappa',
      `${formatSigmaFixed(data.activePoint.u1BoundaryTau, 4)} (${data.activePoint.u1Flips ? 'FLIPS' : 'STABLE'})`,
    ],
    [
      'U2 Boundary eta',
      `${formatSigmaFixed(data.activePoint.u2BoundaryTau, 4)} (${data.activePoint.u2Flips ? 'FLIPS' : 'STABLE'})`,
    ],
  ];
  for (const [k, v] of metrics) {
    const cell = makeEl('div', 'sigma-kv-cell');
    cell.append(makeEl('span', 'sigma-kv-k', k), makeEl('span', 'sigma-kv-v', v));
    grid.appendChild(cell);
  }
  card.appendChild(grid);

  card.appendChild(
    makeEl(
      'p',
      'sigma-drawer-note',
      `Solid Cobalt = U1 kappa(-expm1(dGamma)); Dashed Oxide = U2 eta(-expm1(dGamma/2)); Diamond = ${data.ddim32Reference.label} (${data.ddim32Reference.citation}).`,
    ),
  );

  return card;
}

// ============================================================================
// 2. `A-35` ROPE `U`-SHIFT `< 16,384` VS `>= 16,384` & PREFIX-PERMUTATION PROBE
// ============================================================================

export interface SigmaA35PositionSample {
  readonly pos: number;
  readonly bucket: number;
  readonly llama4QueryScale: number;
  /** Exact scale shift delta `computeLlama4QueryScale(pos) - 1.0` (`0.000000` for `pos < 16384`). */
  readonly shiftDelta: number;
  /** Real `runGqaAttention` max abs output delta of the `U` block shifted to `pos` vs `pos = 0`. */
  readonly uBlockAttnDelta: number;
  readonly invariantRegime: 'invariant_lt_16384' | 'break_ge_16384';
  readonly statusLabel: string;
}

export interface SigmaA35PrefixPermutationCheck {
  readonly cachedPrefixLen: number;
  readonly blockSize: number;
  readonly permutation: readonly number[];
  /** Exact max abs delta from permuting stored KV rows WITHOUT changing RoPE indices (`0.000000`). */
  readonly permutationMaxAbsDelta: number;
  /** True iff `permutationMaxAbsDelta === 0`. */
  readonly exactZeroPermutationDelta: boolean;
  /** Contrast: true RoPE index relocation delta when keys are re-rotated at shifted positions (`> 0`). */
  readonly relocationMaxAbsDelta: number;
  readonly relocationBreaksBakedKv: boolean;
}

export interface SigmaA35UShiftProbeOptions {
  readonly scale?: SigmaModelScale;
  readonly positions?: readonly number[];
  readonly beta?: number;
  readonly origMaxPos?: number;
  readonly prefixLen?: number;
  readonly blockSize?: number;
}

export interface SigmaA35UShiftProbeResult {
  readonly scale: SigmaModelScale;
  readonly beta: number;
  readonly origMaxPos: number;
  readonly positionSamples: readonly SigmaA35PositionSample[];
  /** True iff all `pos < 16384` entries have exact `llama4QueryScale === 1.0` & `shiftDelta === 0.0`. */
  readonly allLt16384ExactUnity: boolean;
  /** True iff all `pos >= 16384` entries have `llama4QueryScale > 1.0` & `shiftDelta > 0.0`. */
  readonly allGe16384BreakInvariance: boolean;
  readonly permutationCheck: SigmaA35PrefixPermutationCheck;
}

function buildNonIdentityPermutation(len: number): readonly number[] {
  if (len <= 1) return Object.freeze([0]);
  if (len === 6) return Object.freeze([4, 1, 5, 0, 3, 2]);
  const out = new Array<number>(len);
  for (let i = 0; i < len; i += 1) {
    out[i] = (len - 1 - i + 1) % len;
  }
  if (len >= 3) {
    const tmp = out[0]!;
    out[0] = out[1]!;
    out[1] = tmp;
  }
  return Object.freeze(out);
}

/**
 * Pure Node-testable compute helper for `A-35` RoPE `U`-Shift `< 16,384` vs `>= 16,384`
 * and Unordered Prefix-Permutation Commutativity Probe (`Audit §5.4`, `modeling:195-198`).
 */
export function computeA35UShiftProbe(
  options?: SigmaA35UShiftProbeOptions,
): SigmaA35UShiftProbeResult {
  const scale: SigmaModelScale = options?.scale ?? '3b';
  const cfg = SIGMA_MINI_CONFIGS[scale];
  const beta = options?.beta ?? SIGMA_LLAMA4_SCALING_BETA;
  const origMaxPos = options?.origMaxPos ?? SIGMA_ORIGINAL_MAX_POS;
  const positions =
    options?.positions && options.positions.length > 0
      ? options.positions
      : DEFAULT_A35_PROBE_POSITIONS;
  const prefixLen = Math.max(2, Math.min(16, Math.trunc(options?.prefixLen ?? 6)));
  const blockSize = Math.max(2, Math.min(8, Math.trunc(options?.blockSize ?? 4)));

  const memoKey = `${scale}|${beta}|${origMaxPos}|${positions.join(',')}|${prefixLen}|${blockSize}`;
  const cached = a35MemoCache.get(memoKey);
  if (cached !== undefined) {
    return cached;
  }

  const hQ = cfg.numAttentionHeads;
  const hKv = cfg.numKeyValueHeads;
  const dH = cfg.headDim;
  const qDim = cfg.qProjOutDim;
  const kvDim = cfg.kvProjOutDim;

  const ropeTables = buildSigmaRopeTables(
    createSigmaYarnConfigFromMini(cfg),
    cfg.maxHeadroomContextLen,
  );
  const prng = createSigmaPrng(deriveSigmaSeed(cfg.defaultSeed, 'a35_u_shift_probe', scale));

  // Part A: U-branch shift invariance across `< 16,384` vs `>= 16,384`.
  const qRawU = new Float32Array(blockSize * qDim);
  const kRawU = new Float32Array(blockSize * kvDim);
  const vRawU = new Float32Array(blockSize * kvDim);
  prng.fillGaussianF32(qRawU, 1.4);
  prng.fillGaussianF32(kRawU, 1.4);
  prng.fillGaussianF32(vRawU, 1.0);

  const uMask = buildSigmaAttentionMask({
    kind: 'M2',
    cachedPrefixLen: 0,
    blockSize,
  });
  const emptyCache = new Float32Array(0);

  const evalUBlockAtAnchor = (anchorPos: number): Float32Array => {
    // Ensure a probe positioned right below `origMaxPos` (e.g. 16383) does not straddle into 16384.
    const startPos =
      anchorPos < origMaxPos && anchorPos + blockSize - 1 >= origMaxPos
        ? Math.max(0, anchorPos - (blockSize - 1))
        : anchorPos;
    const qRot = new Float32Array(qRawU);
    const kRot = new Float32Array(kRawU);
    for (let s = 0; s < blockSize; s += 1) {
      const slotPos = startPos + s;
      applySplitHalfRopeInPlace(qRot, hQ, dH, slotPos, ropeTables, s * qDim);
      applySplitHalfRopeInPlace(kRot, hKv, dH, slotPos, ropeTables, s * kvDim);
      applyLlama4QueryScaleInPlace(qRot, hQ, dH, slotPos, beta, origMaxPos, s * qDim);
    }
    return runGqaAttention({
      q: qRot,
      kCache: emptyCache,
      vCache: emptyCache,
      kCur: kRot,
      vCur: vRawU,
      mask: uMask,
      qRows: blockSize,
      cachedPrefixLen: 0,
      numQueryHeads: hQ,
      numKvHeads: hKv,
      headDim: dH,
    }).output;
  };

  const refOutAt0 = evalUBlockAtAnchor(0);
  const positionSamples: SigmaA35PositionSample[] = [];
  let allLt16384ExactUnity = true;
  let allGe16384BreakInvariance = true;

  for (let i = 0; i < positions.length; i += 1) {
    const pos = Math.max(0, Math.trunc(positions[i]!));
    const bucket = Math.floor(pos / origMaxPos);
    const llama4QueryScale = computeLlama4QueryScale(pos, beta, origMaxPos);
    const shiftDelta = llama4QueryScale - 1.0;
    const shiftedOut = pos === 0 ? refOutAt0 : evalUBlockAtAnchor(pos);
    let uBlockAttnDelta = 0.0;
    for (let j = 0; j < refOutAt0.length; j += 1) {
      const diff = Math.abs(shiftedOut[j]! - refOutAt0[j]!);
      if (diff > uBlockAttnDelta) uBlockAttnDelta = diff;
    }

    const isInvariant = pos < origMaxPos;
    if (isInvariant && (llama4QueryScale !== 1.0 || shiftDelta !== 0.0)) {
      allLt16384ExactUnity = false;
    }
    if (!isInvariant && !(llama4QueryScale > 1.0 && shiftDelta > 0.0)) {
      allGe16384BreakInvariance = false;
    }

    positionSamples.push(
      Object.freeze({
        pos,
        bucket,
        llama4QueryScale,
        shiftDelta,
        uBlockAttnDelta,
        invariantRegime: isInvariant ? 'invariant_lt_16384' : 'break_ge_16384',
        statusLabel: isInvariant ? 'EXACT 1.0 (INVARIANT)' : 'SCALE > 1.0 (BREAK)',
      }),
    );
  }

  // Part B: Real Prefix-Permutation Commutativity Check (unordered prefix sum-commutativity, §5.4).
  const kPrefixRaw = new Float32Array(prefixLen * kvDim);
  const vPrefix = new Float32Array(prefixLen * kvDim);
  prng.fillGaussianF32(kPrefixRaw, 1.2);
  prng.fillGaussianF32(vPrefix, 1.0);

  const kPrefixRot = new Float32Array(kPrefixRaw);
  for (let p = 0; p < prefixLen; p += 1) {
    applySplitHalfRopeInPlace(kPrefixRot, hKv, dH, p, ropeTables, p * kvDim);
  }

  const qCurRot = new Float32Array(qRawU);
  const kCurRot = new Float32Array(kRawU);
  for (let s = 0; s < blockSize; s += 1) {
    const pos = prefixLen + s;
    applySplitHalfRopeInPlace(qCurRot, hQ, dH, pos, ropeTables, s * qDim);
    applySplitHalfRopeInPlace(kCurRot, hKv, dH, pos, ropeTables, s * kvDim);
  }

  const m2Mask = buildSigmaAttentionMask({
    kind: 'M2',
    cachedPrefixLen: prefixLen,
    blockSize,
  });

  const attnOrig = runGqaAttention({
    q: qCurRot,
    kCache: kPrefixRot,
    vCache: vPrefix,
    kCur: kCurRot,
    vCur: vRawU,
    mask: m2Mask,
    qRows: blockSize,
    cachedPrefixLen: prefixLen,
    numQueryHeads: hQ,
    numKvHeads: hKv,
    headDim: dH,
  }).output;

  const permutation = buildNonIdentityPermutation(prefixLen);
  const kPrefixPerm = new Float32Array(prefixLen * kvDim);
  const vPrefixPerm = new Float32Array(prefixLen * kvDim);
  for (let dstRow = 0; dstRow < prefixLen; dstRow += 1) {
    const srcRow = permutation[dstRow]!;
    kPrefixPerm.set(kPrefixRot.subarray(srcRow * kvDim, (srcRow + 1) * kvDim), dstRow * kvDim);
    vPrefixPerm.set(vPrefix.subarray(srcRow * kvDim, (srcRow + 1) * kvDim), dstRow * kvDim);
  }

  const attnPerm = runGqaAttention({
    q: qCurRot,
    kCache: kPrefixPerm,
    vCache: vPrefixPerm,
    kCur: kCurRot,
    vCur: vRawU,
    mask: m2Mask,
    qRows: blockSize,
    cachedPrefixLen: prefixLen,
    numQueryHeads: hQ,
    numKvHeads: hKv,
    headDim: dH,
  }).output;

  let permutationMaxAbsDelta = 0.0;
  for (let i = 0; i < attnOrig.length; i += 1) {
    const diff = Math.abs(attnPerm[i]! - attnOrig[i]!);
    if (diff > permutationMaxAbsDelta) permutationMaxAbsDelta = diff;
  }

  // Contrast: true baked-KV RoPE position relocation (+7 offset on prefix keys) MUST alter attention.
  const kPrefixRelocated = new Float32Array(kPrefixRaw);
  for (let p = 0; p < prefixLen; p += 1) {
    applySplitHalfRopeInPlace(kPrefixRelocated, hKv, dH, p + 7, ropeTables, p * kvDim);
  }
  const attnRelocated = runGqaAttention({
    q: qCurRot,
    kCache: kPrefixRelocated,
    vCache: vPrefix,
    kCur: kCurRot,
    vCur: vRawU,
    mask: m2Mask,
    qRows: blockSize,
    cachedPrefixLen: prefixLen,
    numQueryHeads: hQ,
    numKvHeads: hKv,
    headDim: dH,
  }).output;

  let relocationMaxAbsDelta = 0.0;
  for (let i = 0; i < attnOrig.length; i += 1) {
    const diff = Math.abs(attnRelocated[i]! - attnOrig[i]!);
    if (diff > relocationMaxAbsDelta) relocationMaxAbsDelta = diff;
  }

  const permutationCheck: SigmaA35PrefixPermutationCheck = Object.freeze({
    cachedPrefixLen: prefixLen,
    blockSize,
    permutation,
    permutationMaxAbsDelta,
    exactZeroPermutationDelta: permutationMaxAbsDelta === 0.0,
    relocationMaxAbsDelta,
    relocationBreaksBakedKv: relocationMaxAbsDelta > 1e-4,
  });

  return setBoundedMemo(
    a35MemoCache,
    memoKey,
    Object.freeze({
      scale,
      beta,
      origMaxPos,
      positionSamples: Object.freeze(positionSamples),
      allLt16384ExactUnity,
      allGe16384BreakInvariance,
      permutationCheck,
    }),
  );
}

export function renderA35UShiftProbeCard(res: SigmaA35UShiftProbeResult): HTMLElement {
  const card = makeEl('article', 'sigma-drawer-card');
  card.dataset.polishItem = 'a35_u_shift_probe';
  card.dataset.polishRank = '2';
  card.dataset.testid = 'sigma-polish-card-a35';

  card.appendChild(
    makePolishCardHeader(
      2,
      'A-35',
      'RoPE U-Shift & Prefix Permutation Probe',
      res.permutationCheck.exactZeroPermutationDelta ? 'PERM DELTA = 0.000000' : 'CHECK DELTA',
    ),
  );

  const tableWrap = makeEl('div', 'sigma-table-wrap');
  const table = makeEl('table', 'sigma-drawer-table');
  const thead = makeEl('thead');
  const headRow = makeEl('tr');
  for (const h of ['Pos p', 'Llama-4 Scale', 'Shift Delta', 'Regime']) {
    headRow.appendChild(makeEl('th', undefined, h));
  }
  thead.appendChild(headRow);

  const tbody = makeEl('tbody');
  for (const s of res.positionSamples) {
    const tr = makeEl('tr');
    if (s.invariantRegime === 'break_ge_16384') {
      tr.className = 'is-highlight-row';
    }
    tr.append(
      makeEl('td', 'sigma-td-strong', formatInt(s.pos)),
      makeEl('td', undefined, formatSigmaFixed(s.llama4QueryScale, 6)),
      makeEl('td', undefined, formatSigmaSigned(s.shiftDelta, 6)),
      makeEl('td', 'sigma-td-cite', s.statusLabel),
    );
    tbody.appendChild(tr);
  }
  table.append(thead, tbody);
  tableWrap.appendChild(table);
  card.appendChild(tableWrap);

  const permBox = makeEl('div', 'sigma-probe-refute-box');
  permBox.dataset.testid = 'sigma-polish-a35-perm-proof';
  permBox.textContent = sanitizePolishText(
    `Prefix-Permutation Commutativity (T=${res.permutationCheck.cachedPrefixLen}, perm=[${res.permutationCheck.permutation.join(',')}]): keeping baked RoPE indices yields exact ${formatSigmaFixed(res.permutationCheck.permutationMaxAbsDelta, 6)} attention delta; true +7 RoPE relocation shifts output by ${formatSigmaFixed(res.permutationCheck.relocationMaxAbsDelta, 4)} (Audit §5.4).`,
  );
  card.appendChild(permBox);

  return card;
}

// ============================================================================
// 3. `A-26`/`A-27` PHASE-0 PREFILL & 4-STATE COMPUTE TABLE
// ============================================================================

export type SigmaA26A27ExecutionStateId =
  | 'phase0_prefill_m1'
  | 'unguided_m2'
  | 'packed_cfg_m3'
  | 'fused_commit_m4';

export interface SigmaA26A27StateRow {
  readonly stateId: SigmaA26A27ExecutionStateId;
  readonly label: string;
  readonly maskKind: SigmaMaskKind;
  readonly activeRows: number;
  readonly attentionPairs: number;
  readonly backboneDenseFlopsEager: number;
  readonly backboneDenseFlopsPruned: number;
  readonly headFlops: number;
  readonly totalDenseFlopsEager: number;
  readonly totalDenseFlopsPruned: number;
  readonly attentionFlopsEager: number;
  readonly attentionFlopsPruned: number;
  readonly layerNlDenseSavedFlops: number;
  readonly layerNlAttnSavedFlops: number;
  readonly note: string;
}

export interface SigmaA26A27SpecTable {
  readonly regime: 'mini' | 'prod';
  readonly badge: string;
  readonly scale: SigmaModelScale;
  readonly configLabel: string;
  readonly numLayers: number;
  readonly hiddenSize: number;
  readonly blockSize: number;
  readonly promptLen: number;
  readonly cachedPrefixLen: number;
  readonly commitRows: number;
  readonly layerNlDeadDenseNumerator: number;
  readonly layerNlDeadDenseDenominator: number;
  readonly layerNlDeadDensePct: number;
  readonly m3PrefixPairsSavedVsM3Alt: number;
  readonly rows: readonly SigmaA26A27StateRow[];
}

export interface SigmaA26A27ComputeTableOptions {
  readonly scale?: SigmaModelScale;
  readonly miniPromptLen?: number;
  readonly miniPrefixLen?: number;
  readonly miniCommitRows?: number;
  readonly prodPromptLen?: number;
  readonly prodPrefixLen?: number;
  readonly prodCommitRows?: number;
}

export interface SigmaA26A27ComputeTableResult {
  readonly scale: SigmaModelScale;
  readonly mini: SigmaA26A27SpecTable;
  readonly prod: SigmaA26A27SpecTable;
}

function buildA26A27SpecTable(params: {
  readonly regime: 'mini' | 'prod';
  readonly scale: SigmaModelScale;
  readonly promptLen: number;
  readonly cachedPrefixLen: number;
  readonly commitRows: number;
}): SigmaA26A27SpecTable {
  const { regime, scale, promptLen, cachedPrefixLen, commitRows } = params;
  const cfg = regime === 'prod' ? SIGMA_PROD_CONFIGS[scale] : SIGMA_MINI_CONFIGS[scale];

  const nL = cfg.numHiddenLayers;
  const d = cfg.hiddenSize;
  const dQ = cfg.qProjOutDim;
  const dKv = cfg.kvProjOutDim;
  const dFf = cfg.intermediateSize;
  const vocabSize = cfg.vocabSize;
  const lPrime = cfg.blockSize;

  const dead = computeLayerNLDeadDenseFraction({
    hiddenSize: d,
    intermediateSize: dFf,
    qProjOutDim: dQ,
    kvProjOutDim: dKv,
    vocabSize,
  });

  // Per-row dense projection FLOPs across all N_L layers (`C_bb`, strictly excluding 2*d RMSNorm).
  const cBb = nL * dead.totalDenseFlopsPerRow;
  const headFlopsPerRow = 2 * d * vocabSize;

  // State 1: Phase-0 Prefill (`M1`, causal prompt T_p rows, T_cached = 0).
  const p0Pairs = computeExactAttentionPairs('M1', {
    cachedPrefixLen: 0,
    qRows: promptLen,
  });
  const p0BbEager = promptLen * cBb;
  const p0DenseSaved = promptLen * dead.deadDenseFlopsPerRow;
  const p0BbPruned = p0BbEager - p0DenseSaved;
  const p0AttnEager = 4 * nL * dQ * p0Pairs;
  const p0AttnSaved = 4 * dQ * p0Pairs;
  const p0AttnPruned = p0AttnEager - p0AttnSaved;

  // State 2: Unguided Diffusion (`M2`, L' noisy C rows attending T cached prefix).
  const m2Pairs = computeExactAttentionPairs('M2', {
    cachedPrefixLen,
    blockSize: lPrime,
  });
  const m2Bb = lPrime * cBb;
  const m2Head = lPrime * headFlopsPerRow;
  const m2Attn = 4 * nL * dQ * m2Pairs;

  // State 3: Packed CFG (`M3`, 1x prefix conservation, 2 * L' rows C + U).
  const m3Pairs = computeExactAttentionPairs('M3', {
    cachedPrefixLen,
    blockSize: lPrime,
  });
  const m3AltPairs = computeExactAttentionPairs('M3_alt', {
    cachedPrefixLen,
    blockSize: lPrime,
  });
  const m3PrefixPairsSavedVsM3Alt = m3AltPairs - m3Pairs;
  const m3Bb = 2 * lPrime * cBb;
  const m3Head = 2 * lPrime * headFlopsPerRow;
  const m3Attn = 4 * nL * dQ * m3Pairs;

  // State 4: Fused Commit (`M4`, k clean R rows + L' noisy C rows; Layer-N_L pruned vs eager).
  const m4Pairs = computeExactAttentionPairs('M4', {
    cachedPrefixLen,
    cleanRows: commitRows,
    blockSize: lPrime,
    includeUncond: false,
  });
  const m4CleanRowNLPairs = computeExactAttentionPairs('M1', {
    cachedPrefixLen,
    qRows: commitRows,
  });
  const m4BbEager = (commitRows + lPrime) * cBb;
  const m4DenseSaved = commitRows * dead.deadDenseFlopsPerRow;
  const m4BbPruned = m4BbEager - m4DenseSaved;
  const m4Head = lPrime * headFlopsPerRow;
  const m4AttnEager = 4 * nL * dQ * m4Pairs;
  const m4AttnSaved = 4 * dQ * m4CleanRowNLPairs;
  const m4AttnPruned = m4AttnEager - m4AttnSaved;

  const rows: readonly SigmaA26A27StateRow[] = Object.freeze([
    Object.freeze({
      stateId: 'phase0_prefill_m1',
      label: 'Phase-0 Prefill (M1)',
      maskKind: 'M1',
      activeRows: promptLen,
      attentionPairs: p0Pairs,
      backboneDenseFlopsEager: p0BbEager,
      backboneDenseFlopsPruned: p0BbPruned,
      headFlops: 0,
      totalDenseFlopsEager: p0BbEager,
      totalDenseFlopsPruned: p0BbPruned,
      attentionFlopsEager: p0AttnEager,
      attentionFlopsPruned: p0AttnPruned,
      layerNlDenseSavedFlops: p0DenseSaved,
      layerNlAttnSavedFlops: p0AttnSaved,
      note: `Causal prompt prefill (T_p=${promptLen}); history-only Layer-N_L prune saves ${dead.numerator}/${dead.denominator} (${formatSigmaFixed(dead.percent, 2)}%) clean-row L_N dense FLOPs.`,
    }),
    Object.freeze({
      stateId: 'unguided_m2',
      label: 'Unguided Diffusion (M2)',
      maskKind: 'M2',
      activeRows: lPrime,
      attentionPairs: m2Pairs,
      backboneDenseFlopsEager: m2Bb,
      backboneDenseFlopsPruned: m2Bb,
      headFlops: m2Head,
      totalDenseFlopsEager: m2Bb + m2Head,
      totalDenseFlopsPruned: m2Bb + m2Head,
      attentionFlopsEager: m2Attn,
      attentionFlopsPruned: m2Attn,
      layerNlDenseSavedFlops: 0,
      layerNlAttnSavedFlops: 0,
      note: `w=1 single conditional block (L'=${lPrime}) attending T=${cachedPrefixLen} cached prefix + bidirectional L'^2.`,
    }),
    Object.freeze({
      stateId: 'packed_cfg_m3',
      label: 'Packed CFG (M3 1x Prefix)',
      maskKind: 'M3',
      activeRows: 2 * lPrime,
      attentionPairs: m3Pairs,
      backboneDenseFlopsEager: m3Bb,
      backboneDenseFlopsPruned: m3Bb,
      headFlops: m3Head,
      totalDenseFlopsEager: m3Bb + m3Head,
      totalDenseFlopsPruned: m3Bb + m3Head,
      attentionFlopsEager: m3Attn,
      attentionFlopsPruned: m3Attn,
      layerNlDenseSavedFlops: 0,
      layerNlAttnSavedFlops: 0,
      note: `1x prefix conservation saves -L'*T = -${formatInt(m3PrefixPairsSavedVsM3Alt)} pairs vs M3-alt (U attends only U).`,
    }),
    Object.freeze({
      stateId: 'fused_commit_m4',
      label: 'Fused Commit (M4 L_N Pruned vs Eager)',
      maskKind: 'M4',
      activeRows: commitRows + lPrime,
      attentionPairs: m4Pairs,
      backboneDenseFlopsEager: m4BbEager,
      backboneDenseFlopsPruned: m4BbPruned,
      headFlops: m4Head,
      totalDenseFlopsEager: m4BbEager + m4Head,
      totalDenseFlopsPruned: m4BbPruned + m4Head,
      attentionFlopsEager: m4AttnEager,
      attentionFlopsPruned: m4AttnPruned,
      layerNlDenseSavedFlops: m4DenseSaved,
      layerNlAttnSavedFlops: m4AttnSaved,
      note: `k=${commitRows} clean R + L'=${lPrime} noisy C: pruning Layer-N_L Ops 4-10 saves ${formatFlopsCompact(m4DenseSaved)} dense (${dead.numerator}/${dead.denominator} = ${formatSigmaFixed(dead.percent, 2)}%) + ${formatFlopsCompact(m4AttnSaved)} attn with 0.000000 delta.`,
    }),
  ]);

  return Object.freeze({
    regime,
    badge: regime === 'prod' ? SPEC_FORMULA_BADGE : 'LIVE MINIATURE SPEC',
    scale,
    configLabel:
      regime === 'prod'
        ? `Prod ${scale.toUpperCase()} (${nL}L, d=${d}, L'=${lPrime})`
        : `Mini ${cfg.configId} (${nL}L, d=${d}, L'=${lPrime})`,
    numLayers: nL,
    hiddenSize: d,
    blockSize: lPrime,
    promptLen,
    cachedPrefixLen,
    commitRows,
    layerNlDeadDenseNumerator: dead.numerator,
    layerNlDeadDenseDenominator: dead.denominator,
    layerNlDeadDensePct: dead.percent,
    m3PrefixPairsSavedVsM3Alt,
    rows,
  });
}

/**
 * Pure Node-testable compute helper for `A-26`/`A-27` Phase-0 Prefill & 4-State Compute Table
 * across BOTH miniature (`FullDepth-Narrow`) and production (`3B`/`8B`) specs.
 */
export function computeA26A27ComputeTable(
  options?: SigmaA26A27ComputeTableOptions,
): SigmaA26A27ComputeTableResult {
  const scale: SigmaModelScale = options?.scale ?? '3b';
  const miniCfg = SIGMA_MINI_CONFIGS[scale];
  const prodCfg = SIGMA_PROD_CONFIGS[scale];

  const miniPromptLen = Math.max(1, Math.trunc(options?.miniPromptLen ?? 16));
  const miniPrefixLen = Math.max(0, Math.trunc(options?.miniPrefixLen ?? 32));
  const miniCommitRows = Math.max(1, Math.trunc(options?.miniCommitRows ?? miniCfg.blockSize));

  const prodPromptLen = Math.max(1, Math.trunc(options?.prodPromptLen ?? 512));
  const prodPrefixLen = Math.max(0, Math.trunc(options?.prodPrefixLen ?? 2048));
  const prodCommitRows = Math.max(1, Math.trunc(options?.prodCommitRows ?? prodCfg.blockSize));

  const memoKey = `${scale}|${miniPromptLen}|${miniPrefixLen}|${miniCommitRows}|${prodPromptLen}|${prodPrefixLen}|${prodCommitRows}`;
  const cached = a26MemoCache.get(memoKey);
  if (cached !== undefined) {
    return cached;
  }

  return setBoundedMemo(
    a26MemoCache,
    memoKey,
    Object.freeze({
      scale,
      mini: buildA26A27SpecTable({
        regime: 'mini',
        scale,
        promptLen: miniPromptLen,
        cachedPrefixLen: miniPrefixLen,
        commitRows: miniCommitRows,
      }),
      prod: buildA26A27SpecTable({
        regime: 'prod',
        scale,
        promptLen: prodPromptLen,
        cachedPrefixLen: prodPrefixLen,
        commitRows: prodCommitRows,
      }),
    }),
  );
}

export interface SigmaA26A27CardOptions {
  readonly initialRegime?: 'mini' | 'prod';
  readonly onRegimeChange?: (regime: 'mini' | 'prod') => void;
}

export function renderA26A27ComputeTableCard(
  data: SigmaA26A27ComputeTableResult,
  options?: SigmaA26A27CardOptions,
): HTMLElement {
  const card = makeEl('article', 'sigma-drawer-card');
  card.dataset.polishItem = 'a26_a27_phase0_table';
  card.dataset.polishRank = '3';
  card.dataset.testid = 'sigma-polish-card-a26-a27';

  let activeRegime: 'mini' | 'prod' = options?.initialRegime === 'prod' ? 'prod' : 'mini';

  const head = makePolishCardHeader(
    3,
    'A-26/27',
    'Phase-0 & 4-State Compute Table',
    data.mini.badge,
  );
  const chipEl = head.children[1] as HTMLSpanElement;
  card.appendChild(head);

  const seg = makeEl('div', 'sigma-drawer-seg');
  const btnMini = makeEl('button', 'sigma-drawer-seg-btn is-active', data.mini.configLabel);
  btnMini.type = 'button';
  btnMini.dataset.testid = 'sigma-polish-a26-regime-mini';
  btnMini.setAttribute('aria-pressed', 'true');

  const btnProd = makeEl('button', 'sigma-drawer-seg-btn', data.prod.configLabel);
  btnProd.type = 'button';
  btnProd.dataset.testid = 'sigma-polish-a26-regime-prod';
  btnProd.setAttribute('aria-pressed', 'false');
  seg.append(btnMini, btnProd);
  card.appendChild(seg);

  const tableHost = makeEl('div');
  const noteEl = makeEl('p', 'sigma-drawer-note');
  card.append(tableHost, noteEl);

  const renderTable = (regime: 'mini' | 'prod'): void => {
    activeRegime = regime;
    const spec = regime === 'prod' ? data.prod : data.mini;
    btnMini.classList.toggle('is-active', regime === 'mini');
    btnMini.setAttribute('aria-pressed', regime === 'mini' ? 'true' : 'false');
    btnProd.classList.toggle('is-active', regime === 'prod');
    btnProd.setAttribute('aria-pressed', regime === 'prod' ? 'true' : 'false');
    chipEl.textContent = sanitizePolishText(spec.badge);

    tableHost.innerHTML = '';
    const tableWrap = makeEl('div', 'sigma-table-wrap');
    const table = makeEl('table', 'sigma-drawer-table');
    const thead = makeEl('thead');
    const headRow = makeEl('tr');
    for (const h of ['State', 'Rows', 'Pi_M Pairs', 'Dense FLOPs (Pruned / Eager)']) {
      headRow.appendChild(makeEl('th', undefined, h));
    }
    thead.appendChild(headRow);

    const tbody = makeEl('tbody');
    for (const row of spec.rows) {
      const tr = makeEl('tr');
      if (row.stateId === 'fused_commit_m4') {
        tr.className = 'is-highlight-row';
      }
      const denseText =
        row.layerNlDenseSavedFlops > 0
          ? `${formatFlopsCompact(row.totalDenseFlopsPruned)} / ${formatFlopsCompact(row.totalDenseFlopsEager)}`
          : formatFlopsCompact(row.totalDenseFlopsEager);
      tr.append(
        makeEl('td', 'sigma-td-strong', row.label),
        makeEl('td', undefined, formatInt(row.activeRows)),
        makeEl('td', undefined, formatInt(row.attentionPairs)),
        makeEl('td', 'sigma-td-cite', denseText),
      );
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    tableWrap.appendChild(table);
    tableHost.appendChild(tableWrap);

    const m4Row = spec.rows[3]!;
    noteEl.textContent = sanitizePolishText(
      `T_p=${spec.promptLen}, T=${spec.cachedPrefixLen}, k=${spec.commitRows}, L'=${spec.blockSize}. M3 saves -${formatInt(spec.m3PrefixPairsSavedVsM3Alt)} prefix pairs vs M3-alt. M4 Layer-N_L prune saves ${spec.layerNlDeadDenseNumerator}/${spec.layerNlDeadDenseDenominator} (${formatSigmaFixed(spec.layerNlDeadDensePct, 2)}%) clean-row L_N dense FLOPs (-${formatFlopsCompact(m4Row.layerNlDenseSavedFlops)}).`,
    );
  };

  btnMini.addEventListener('click', () => {
    if (activeRegime !== 'mini') {
      renderTable('mini');
      options?.onRegimeChange?.('mini');
    }
  });
  btnProd.addEventListener('click', () => {
    if (activeRegime !== 'prod') {
      renderTable('prod');
      options?.onRegimeChange?.('prod');
    }
  });

  renderTable(activeRegime);
  return card;
}

// ============================================================================
// 4. `A-55` PASS-CONDITIONAL MODE C AUDIT
// ============================================================================

export type SigmaA55LaneId =
  | 'call1_row0_bonus'
  | 'call1_rows_1_to_lprime_draft'
  | 'call2_rows_0_to_lprime_minus_1_verify';

export interface SigmaA55PassConditionalLane {
  readonly id: SigmaA55LaneId;
  readonly callIndex: 1 | 2 | 3;
  readonly title: string;
  readonly rowRangeLabel: string;
  readonly rowCount: number;
  readonly maskKind: SigmaMaskKind;
  readonly streamBranch: 'R' | 'C';
  readonly inputSpec: string;
  readonly qvLoraActive: boolean;
  readonly qvLoraLabel: string;
  readonly layerNlLive: true;
  readonly layerNlStatusLabel: string;
  readonly readoutHead: string;
  readonly kvLifecycleLabel: string;
  readonly attentionPairs: number;
}

export interface SigmaA55PassConditionalOptions {
  readonly scale?: SigmaModelScale;
  readonly tCurr?: number;
  readonly blockSize?: number;
  readonly drafterMode?: SigmaModeCDrafterMode;
  readonly schedule?: SigmaModeCSchedule;
}

export interface SigmaA55PassConditionalAuditResult {
  readonly scale: SigmaModelScale;
  readonly tCurr: number;
  readonly tHist: number;
  readonly blockSize: number;
  readonly drafterMode: SigmaModeCDrafterMode;
  readonly schedule: SigmaModeCSchedule;
  readonly lanes: readonly [
    SigmaA55PassConditionalLane,
    SigmaA55PassConditionalLane,
    SigmaA55PassConditionalLane,
  ];
  readonly pairParity: SigmaModeCPairParityResult;
  readonly totalActiveRows: number;
  readonly call1PairsMatchParity: boolean;
  readonly call2PairsMatchParity: boolean;
  /** Certifies all 10/10 operators in `SIGMA_LAYER_NL_OPERATORS` stay strictly LIVE on Row 0. */
  readonly row0All10OpsLive: boolean;
  readonly prodDrafterHeadSharePct: number;
  readonly specExtrapBadge: string;
}

/**
 * Pure Node-testable compute helper for `A-55` Pass-Conditional Mode C Audit
 * (`Audit §5.2, §6.1, §8.2 S11/S15/S27`).
 */
export function computeA55PassConditionalAudit(
  options?: SigmaA55PassConditionalOptions,
): SigmaA55PassConditionalAuditResult {
  const scale: SigmaModelScale = options?.scale ?? '3b';
  const miniCfg = SIGMA_MINI_CONFIGS[scale];
  const prodMetrics = computeProdSpecMetrics(scale);

  const blockSize = Math.max(1, Math.trunc(options?.blockSize ?? miniCfg.blockSize));
  const tCurr = Math.max(1, Math.trunc(options?.tCurr ?? 8));
  const tHist = tCurr - 1;
  const drafterMode: SigmaModeCDrafterMode = options?.drafterMode ?? 'paper_lora';
  const schedule: SigmaModeCSchedule = options?.schedule ?? 'III-A';

  const memoKey = `${scale}|${tCurr}|${blockSize}|${drafterMode}|${schedule}`;
  const cached = a55MemoCache.get(memoKey);
  if (cached !== undefined) {
    return cached;
  }

  const pairParity = computeModeCPairParity(tCurr, blockSize);
  const row0All10OpsLive = SIGMA_LAYER_NL_OPERATORS.every((op) => op.statusModeCRow0 === 'LIVE');

  const row0Pairs = tCurr; // attends T_hist + Row 0 = T_curr
  const draftPairs = blockSize * (tCurr + blockSize); // attends T_hist + Row 0 + bidir(1..L')
  const verifyPairs = blockSize * tCurr + (blockSize * (blockSize + 1)) / 2;

  const isPaperLora = drafterMode === 'paper_lora';
  const isHfEager = schedule === 'hf_eager';

  const laneRow0: SigmaA55PassConditionalLane = Object.freeze({
    id: 'call1_row0_bonus',
    callIndex: 1,
    title: isHfEager ? 'Call 1 · Eager Bonus (M1, k_pend=0)' : 'Call 1 · Row 0 (y_bonus)',
    rowRangeLabel: isHfEager ? 'Call 1 (1 clean bonus row)' : 'Row 0 (1 clean row)',
    rowCount: 1,
    maskKind: isHfEager ? 'M1' : 'M_III_A',
    streamBranch: 'R',
    inputSpec: isHfEager
      ? 'Eager standalone clean token y_bonus via M1 (k_pend=0, 3 NFE/round)'
      : 'Clean discrete token y_bonus via embed_tokens U',
    qvLoraActive: false,
    qvLoraLabel: 'LoRA OFF',
    layerNlLive: true,
    layerNlStatusLabel: 'Layer-N_L LIVE (10/10 ops — NOT prunable)',
    readoutHead: isHfEager
      ? 'ar_head (v_star[0] & eager bonus flush)'
      : 'ar_head (v_star[0] & a=0 bonus wire)',
    kvLifecycleLabel: isHfEager
      ? `Eager Call-1 KV write (k_pend=0, T_hist=${tHist} -> T_curr=${tCurr}, 3 NFE/round)`
      : `Materializes +1 pending bonus KV (T_hist=${tHist} -> T_curr=${tCurr})`,
    attentionPairs: row0Pairs,
  });

  const laneDraft: SigmaA55PassConditionalLane = Object.freeze({
    id: 'call1_rows_1_to_lprime_draft',
    callIndex: isHfEager ? 2 : 1,
    title: isHfEager
      ? `Call 2 · Rows 1..${blockSize} (M2 Draft)`
      : `Call 1 · Rows 1..${blockSize} (Draft)`,
    rowRangeLabel: isHfEager
      ? `Call 2 (L'=${blockSize} noisy rows)`
      : `Rows 1..L' (${blockSize} noisy rows)`,
    rowCount: blockSize,
    maskKind: isHfEager ? 'M2' : 'M_III_A',
    streamBranch: 'C',
    inputSpec: isHfEager
      ? '1-step z_1 ~ N(0, I) at gamma_1, e_fb=0, w=1, tau=1 (separate M2 Call 2)'
      : '1-step z_1 ~ N(0, I) at gamma_1, e_fb=0, w=1, tau=1',
    qvLoraActive: isPaperLora,
    qvLoraLabel: isPaperLora ? `Q,V LoRA ON (r=${miniCfg.drafterLoraRank} mini / 128 prod)` : 'HF Zero-LoRA (OFF)',
    layerNlLive: true,
    layerNlStatusLabel: 'Layer-N_L LIVE (10/10 ops)',
    readoutHead: isPaperLora
      ? 'W_out,2^draft (+ Op-LogitPost -> argmax)'
      : 'diffusion_head (+ Op-LogitPost -> argmax)',
    kvLifecycleLabel: 'Transient Stream-2 draft (0 persistent KV writes)',
    attentionPairs: draftPairs,
  });

  const laneVerify: SigmaA55PassConditionalLane = Object.freeze({
    id: 'call2_rows_0_to_lprime_minus_1_verify',
    callIndex: isHfEager ? 3 : 2,
    title: isHfEager
      ? `Call 3 · Rows 0..${blockSize - 1} (M1 Verify)`
      : `Call 2 · Rows 0..${blockSize - 1} (Verify)`,
    rowRangeLabel: isHfEager
      ? `Call 3 (L'=${blockSize} clean rows)`
      : `Rows 0..L'-1 (${blockSize} clean rows)`,
    rowCount: blockSize,
    maskKind: 'M1',
    streamBranch: 'R',
    inputSpec: isHfEager
      ? `M1 causal verify over ${blockSize} drafted IDs (Call 3 of 3 NFE/round)`
      : `M1 causal verify over ${blockSize} drafted IDs`,
    qvLoraActive: false,
    qvLoraLabel: 'LoRA OFF (exact AR verifier)',
    layerNlLive: true,
    layerNlStatusLabel: 'Layer-N_L LIVE (10/10 ops)',
    readoutHead: 'ar_head (v_star[1..L\'])',
    kvLifecycleLabel: isHfEager
      ? "Retains +a accepted / evicts L'-a rejected (eager bonus flushed in Call 1; k_pend=0)"
      : "Retains +a accepted / evicts L'-a rejected (NEVER +(a+1))",
    attentionPairs: verifyPairs,
  });

  const lanes = Object.freeze([laneRow0, laneDraft, laneVerify] as const);

  return setBoundedMemo(
    a55MemoCache,
    memoKey,
    Object.freeze({
      scale,
      tCurr,
      tHist,
      blockSize,
      drafterMode,
      schedule,
      lanes,
      pairParity,
      totalActiveRows: laneRow0.rowCount + laneDraft.rowCount + laneVerify.rowCount,
      call1PairsMatchParity: laneRow0.attentionPairs + laneDraft.attentionPairs === pairParity.iiiACall1Pairs,
      call2PairsMatchParity: laneVerify.attentionPairs === pairParity.iiiACall2Pairs,
      row0All10OpsLive,
      prodDrafterHeadSharePct: prodMetrics.drafterHeadSharePct,
      specExtrapBadge: `SPEC EXTRAP: ${formatSigmaFixed(prodMetrics.drafterHeadSharePct, 2)}% W_out,2^draft`,
    }),
  );
}

export function renderA55PassConditionalAuditCard(
  res: SigmaA55PassConditionalAuditResult,
): HTMLElement {
  const card = makeEl('article', 'sigma-drawer-card');
  card.dataset.polishItem = 'a55_mode_c_audit';
  card.dataset.polishRank = '4';
  card.dataset.testid = 'sigma-polish-card-a55';

  const isHfEager = res.schedule === 'hf_eager';
  card.appendChild(
    makePolishCardHeader(
      4,
      'A-55',
      'Pass-Conditional Mode C Audit',
      isHfEager
        ? 'HF EAGER · 3 NFE (k_pend=0)'
        : res.pairParity.exactParity
          ? 'III-A === III-B PARITY'
          : 'PARITY CHECK',
      !isHfEager,
    ),
  );

  const tableWrap = makeEl('div', 'sigma-table-wrap');
  const table = makeEl('table', 'sigma-drawer-table');
  const thead = makeEl('thead');
  const headRow = makeEl('tr');
  const headers = isHfEager
    ? ['Attribute', 'Call 1 Eager Bonus (M1)', "Call 2 Draft (M2, 1..L')", "Call 3 Verify (M1, 0..L'-1)"]
    : ['Attribute', 'Call 1 Row 0', "Call 1 Rows 1..L'", "Call 2 Rows 0..L'-1"];
  for (const h of headers) {
    headRow.appendChild(makeEl('th', undefined, h));
  }
  thead.appendChild(headRow);

  const [l0, l1, l2] = res.lanes;
  const rows: readonly [string, string, string, string, boolean][] = [
    ['Stream / Mask', `R (${l0.maskKind})`, `C (${l1.maskKind})`, `R (${l2.maskKind})`, false],
    ['Input', isHfEager ? 'y_bonus (eager M1)' : 'y_bonus (clean)', 'z_1 @ gamma_1, e_fb=0', 'Drafted IDs (M1)', false],
    ['Q,V LoRA', l0.qvLoraLabel, l1.qvLoraLabel, l2.qvLoraLabel, true],
    ['Layer-N_L', 'LIVE (ar_head!)', 'LIVE', 'LIVE (ar_head)', true],
    ['Readout Head', 'ar_head', res.drafterMode === 'paper_lora' ? 'W_out,2^draft' : 'diffusion_head', 'ar_head', false],
    ['KV Outcome', isHfEager ? '+1 eager KV (k_pend=0)' : '+1 y_bonus KV', '0 KV write', "+a / L'-a evict", false],
    ['Attn Pairs', formatInt(l0.attentionPairs), formatInt(l1.attentionPairs), formatInt(l2.attentionPairs), false],
  ];

  const tbody = makeEl('tbody');
  for (const [attr, c0, c1, c2, highlight] of rows) {
    const tr = makeEl('tr');
    if (highlight) tr.className = 'is-highlight-row';
    tr.append(
      makeEl('td', 'sigma-td-strong', attr),
      makeEl('td', undefined, c0),
      makeEl('td', undefined, c1),
      makeEl('td', undefined, c2),
    );
    tbody.appendChild(tr);
  }
  table.append(thead, tbody);
  tableWrap.appendChild(table);
  card.appendChild(tableWrap);

  card.appendChild(
    makeEl(
      'p',
      'sigma-drawer-note',
      isHfEager
        ? `HF eager 3-call schedule (T_curr=${res.tCurr}, L'=${res.blockSize}): 3 NFE/round (M1 eager bonus k_pend=0 + M2 draft + M1 verify), ${res.totalActiveRows} active rows (2L'+1), ${formatInt(res.pairParity.iiiATotalPairs)} total pairs (${res.specExtrapBadge}; S11/S15/S27).`
        : `Round work parity (T_curr=${res.tCurr}, L'=${res.blockSize}): ${res.totalActiveRows} active rows (2L'+1), ${formatInt(res.pairParity.iiiATotalPairs)} total pairs (${res.specExtrapBadge}; S11/S15/S27).`,
    ),
  );

  return card;
}

// ============================================================================
// 5. `A-39` `alpha_{gamma_1}^2` ENDPOINT RESIDUAL SIGNAL GAUGE
// ============================================================================

export interface SigmaA39PresetEntry {
  readonly id: SigmaSchedulePresetId;
  readonly shortLabel: string;
  readonly label: string;
  readonly gamma0: number;
  readonly gamma1: number;
  /** Exact `FP64` `alpha_1^2 = sigmoid(-gamma_1)`. */
  readonly alpha1Sq: number;
  /** Exact `FP64` `sigma_1^2 = sigmoid(gamma_1)`. */
  readonly sigma1Sq: number;
  readonly alpha1: number;
  readonly sigma1: number;
  readonly alpha1SqPct: number;
  /** Cancellation-safe `FP64` `Delta_var(gamma_1) >= 0`. */
  readonly deltaVar: number;
  /** Per-token prior KL `0.5 * (d_e * Delta_var(gamma_1) + alpha_1^2)`. */
  readonly lPriorPerToken: number;
  /** Block prior KL `L_cand * lPriorPerToken`. */
  readonly lPriorBlock: number;
  readonly unitPowerErr: number;
  readonly isBugFallback: boolean;
  readonly isActive: boolean;
}

export interface SigmaA39ResidualSignalOptions {
  readonly activeScale?: SigmaModelScale;
  readonly activePresetId?: SigmaSchedulePresetId;
  readonly candidateLen?: number;
  readonly latentDim?: number;
}

export interface SigmaA39ResidualSignalGaugeResult {
  readonly activeScale: SigmaModelScale;
  readonly activePresetId: SigmaSchedulePresetId;
  readonly candidateLen: number;
  readonly latentDim: number;
  readonly presets: readonly SigmaA39PresetEntry[];
  readonly maxAlpha1Sq: number;
  readonly allDeltaVarNonNegative: boolean;
  readonly allLPriorNonNegative: boolean;
  readonly maxUnitPowerErr: number;
}

const C4_SHORT_NAMES: Readonly<Record<SigmaSchedulePresetId, string>> = Object.freeze({
  ms_susreg_3b: 'MS-SUSReg 3B',
  ms_susreg_8b: 'MS-SUSReg 8B',
  sigma_unreg_3b: 'Sigma-unreg-3B',
  hf_bug_a_fallback: 'Nov HF Bug-A',
});

/**
 * Pure Node-testable compute helper for `A-39` `alpha_{gamma_1}^2` Endpoint Residual Signal Gauge
 * evaluating `alpha_1^2`, `sigma_1^2`, cancellation-safe `Delta_var(gamma_1)`, and `L_prior`
 * across all 4 `C-4` schedule presets in `FP64`.
 */
export function computeA39ResidualSignalGauge(
  options?: SigmaA39ResidualSignalOptions,
): SigmaA39ResidualSignalGaugeResult {
  const activeScale: SigmaModelScale = options?.activeScale ?? '3b';
  const activePresetId: SigmaSchedulePresetId =
    options?.activePresetId ?? (activeScale === '8b' ? 'ms_susreg_8b' : 'ms_susreg_3b');
  const candidateLen = Math.max(1, Math.trunc(options?.candidateLen ?? 8));
  const latentDim = Math.max(1, Math.trunc(options?.latentDim ?? 16));

  const memoKey = `${activeScale}|${activePresetId}|${candidateLen}|${latentDim}`;
  const cached = a39MemoCache.get(memoKey);
  if (cached !== undefined) {
    return cached;
  }

  const presets: SigmaA39PresetEntry[] = [];
  let maxAlpha1Sq = 0.0;
  let maxUnitPowerErr = 0.0;
  let allDeltaVarNonNegative = true;
  let allLPriorNonNegative = true;

  for (const id of C4_PRESET_ORDER) {
    const p = SIGMA_SCHEDULE_PRESETS[id];
    const gamma1 = p.gammaMax;
    const alpha1Sq = alphaSqFromGammaFp64(gamma1);
    const sigma1Sq = sigmaSqFromGammaFp64(gamma1);
    const alpha1 = alphaFromGammaFp64(gamma1);
    const sigma1 = sigmaFromGammaFp64(gamma1);
    const deltaVar = computeDeltaVarFp64(gamma1);
    const lPriorPerToken = computePriorLossFp64(1, latentDim, gamma1);
    const lPriorBlock = computePriorLossFp64(candidateLen, latentDim, gamma1);
    const unitPowerErr = Math.abs(alpha1Sq + sigma1Sq - 1.0);

    if (alpha1Sq > maxAlpha1Sq) maxAlpha1Sq = alpha1Sq;
    if (unitPowerErr > maxUnitPowerErr) maxUnitPowerErr = unitPowerErr;
    if (!(deltaVar >= 0.0)) allDeltaVarNonNegative = false;
    if (!(lPriorPerToken >= 0.0 && lPriorBlock >= 0.0)) allLPriorNonNegative = false;

    presets.push(
      Object.freeze({
        id,
        shortLabel: C4_SHORT_NAMES[id],
        label: p.label,
        gamma0: p.gammaMin,
        gamma1,
        alpha1Sq,
        sigma1Sq,
        alpha1,
        sigma1,
        alpha1SqPct: alpha1Sq * 100.0,
        deltaVar,
        lPriorPerToken,
        lPriorBlock,
        unitPowerErr,
        isBugFallback: p.isBugFallback,
        isActive: id === activePresetId,
      }),
    );
  }

  return setBoundedMemo(
    a39MemoCache,
    memoKey,
    Object.freeze({
      activeScale,
      activePresetId,
      candidateLen,
      latentDim,
      presets: Object.freeze(presets),
      maxAlpha1Sq,
      allDeltaVarNonNegative,
      allLPriorNonNegative,
      maxUnitPowerErr,
    }),
  );
}

/** Pure Node-testable SVG string renderer for `A-39` Residual Signal Gauge. */
export function buildA39ResidualSignalGaugeSvgMarkup(
  res: SigmaA39ResidualSignalGaugeResult,
): string {
  const width = 344;
  const rowH = 24;
  const padT = 14;
  const padB = 12;
  const height = padT + res.presets.length * rowH + padB;
  const barX = 110;
  const barMaxW = 148;
  const scaleMax = Math.max(0.01, res.maxAlpha1Sq * 1.15);

  const parts: string[] = [
    `<svg viewBox="0 0 ${width} ${height}" class="sigma-drawer-spark-svg" role="img" aria-label="A-39 alpha_1 squared residual signal gauge across 4 C-4 presets" data-testid="sigma-polish-a39-svg">`,
    `<rect x="0" y="0" width="${width}" height="${height}" fill="#FAFBFD" />`,
  ];

  for (let i = 0; i < res.presets.length; i += 1) {
    const p = res.presets[i]!;
    const y = padT + i * rowH;
    const barW = Math.max(3, (p.alpha1Sq / scaleMax) * barMaxW);
    const fill = p.isBugFallback
      ? SIGMA_COLOR_HEX.ochreWeir
      : p.isActive
        ? SIGMA_COLOR_HEX.stream1Cobalt
        : SIGMA_COLOR_HEX.tealPrunedLive;

    parts.push(
      `<text x="8" y="${y + 13}" font-family="${FONT_SANS}" font-size="9" font-weight="${p.isActive ? '700' : '600'}" fill="${p.isBugFallback ? '#92540C' : '#1E293B'}">${escapeXml(p.shortLabel)}</text>`,
      `<rect x="${barX}" y="${y + 4}" width="${barMaxW}" height="12" rx="3" fill="#E2E8F0" />`,
      `<rect x="${barX}" y="${y + 4}" width="${barW.toFixed(1)}" height="12" rx="3" fill="${fill}" data-preset="${escapeXml(p.id)}" />`,
      `<text x="${barX + barMaxW + 6}" y="${y + 13}" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="#1E293B">${escapeXml(formatSigmaFixed(p.alpha1SqPct, 3))}%</text>`,
    );
  }

  parts.push('</svg>');
  return parts.join('');
}

export function renderA39ResidualSignalGaugeSvg(
  res: SigmaA39ResidualSignalGaugeResult,
): SVGSVGElement {
  const width = 344;
  const rowH = 24;
  const padT = 14;
  const padB = 12;
  const height = padT + res.presets.length * rowH + padB;
  const barX = 110;
  const barMaxW = 148;
  const scaleMax = Math.max(0.01, res.maxAlpha1Sq * 1.15);

  const svg = makeSvgEl('svg', {
    viewBox: `0 0 ${width} ${height}`,
    class: 'sigma-drawer-spark-svg',
    role: 'img',
    'aria-label': 'A-39 alpha_1 squared residual signal gauge across 4 C-4 presets',
  });
  svg.dataset.testid = 'sigma-polish-a39-svg';
  svg.appendChild(makeSvgEl('rect', { x: 0, y: 0, width, height, fill: '#FAFBFD' }));

  for (let i = 0; i < res.presets.length; i += 1) {
    const p = res.presets[i]!;
    const y = padT + i * rowH;
    const barW = Math.max(3, (p.alpha1Sq / scaleMax) * barMaxW);
    const fill = p.isBugFallback
      ? SIGMA_COLOR_HEX.ochreWeir
      : p.isActive
        ? SIGMA_COLOR_HEX.stream1Cobalt
        : SIGMA_COLOR_HEX.tealPrunedLive;

    svg.appendChild(
      makeSvgEl(
        'text',
        {
          x: 8,
          y: y + 13,
          'font-family': FONT_SANS,
          'font-size': '9',
          'font-weight': p.isActive ? '700' : '600',
          fill: p.isBugFallback ? '#92540C' : '#1E293B',
        },
        p.shortLabel,
      ),
    );
    svg.appendChild(
      makeSvgEl('rect', {
        x: barX,
        y: y + 4,
        width: barMaxW,
        height: 12,
        rx: 3,
        fill: '#E2E8F0',
      }),
    );
    svg.appendChild(
      makeSvgEl('rect', {
        x: barX,
        y: y + 4,
        width: barW.toFixed(1),
        height: 12,
        rx: 3,
        fill,
        'data-preset': p.id,
      }),
    );
    svg.appendChild(
      makeSvgEl(
        'text',
        {
          x: barX + barMaxW + 6,
          y: y + 13,
          'font-family': FONT_MONO,
          'font-size': '8.5',
          'font-weight': '700',
          fill: '#1E293B',
        },
        `${formatSigmaFixed(p.alpha1SqPct, 3)}%`,
      ),
    );
  }

  return svg;
}

export function renderA39ResidualSignalGaugeCard(
  res: SigmaA39ResidualSignalGaugeResult,
): HTMLElement {
  const card = makeEl('article', 'sigma-drawer-card');
  card.dataset.polishItem = 'a39_alpha_gamma1_gauge';
  card.dataset.polishRank = '5';
  card.dataset.testid = 'sigma-polish-card-a39';

  card.appendChild(
    makePolishCardHeader(
      5,
      'A-39',
      'alpha_{gamma_1}^2 Endpoint Residual Signal',
      '4 C-4 PRESETS · FP64',
    ),
  );

  card.appendChild(renderA39ResidualSignalGaugeSvg(res));

  const tableWrap = makeEl('div', 'sigma-table-wrap');
  const table = makeEl('table', 'sigma-drawer-table');
  const thead = makeEl('thead');
  const headRow = makeEl('tr');
  for (const h of ['Preset', 'gamma_1', 'alpha_1^2', 'sigma_1^2', 'Delta_var', `L_prior (${res.candidateLen})`]) {
    headRow.appendChild(makeEl('th', undefined, h));
  }
  thead.appendChild(headRow);

  const tbody = makeEl('tbody');
  for (const p of res.presets) {
    const tr = makeEl('tr');
    if (p.isBugFallback) {
      tr.className = 'is-highlight-row';
    }
    tr.append(
      makeEl('td', 'sigma-td-strong', p.shortLabel),
      makeEl('td', undefined, formatSigmaFixed(p.gamma1, 4)),
      makeEl('td', undefined, formatSigmaFixed(p.alpha1Sq, 5)),
      makeEl('td', undefined, formatSigmaFixed(p.sigma1Sq, 5)),
      makeEl('td', 'sigma-td-cite', formatSciSafe(p.deltaVar, 2)),
      makeEl('td', 'sigma-td-cite', formatSigmaFixed(p.lPriorBlock, 5)),
    );
    tbody.appendChild(tr);
  }
  table.append(thead, tbody);
  tableWrap.appendChild(table);
  card.appendChild(tableWrap);

  card.appendChild(
    makeEl(
      'p',
      'sigma-drawer-note',
      `Exact FP64 residual signal alpha_1^2 = sigmoid(-gamma_1) stays non-zero at t=1 (0.67%-0.77% on canonical presets vs 0.25% on HF Bug-A); Delta_var >= 0 across all presets (L_cand=${res.candidateLen}, d_e=${res.latentDim}).`,
    ),
  );

  return card;
}

// ============================================================================
// 6. `A-22` LAYER-0 ZERO-INIT SELF-CONDITIONING CHECK
// ============================================================================

export interface SigmaA22Layer0ZeroInitOptions {
  readonly scale?: SigmaModelScale;
  readonly weights?: SigmaWeights;
  readonly gamma?: number;
  readonly seqLen?: number;
}

export interface SigmaA22Layer0ZeroInitResult {
  readonly scale: SigmaModelScale;
  readonly seqLen: number;
  readonly hiddenSize: number;
  readonly latentDim: number;
  readonly gamma: number;
  readonly zVar: number;
  readonly zStd: number;
  /** Exact `max_i |hCond(useSelfCond=true, e_fb=0) - hCond(useSelfCond=false)|` (`=== 0`). */
  readonly maxAbsDiff: number;
  readonly rmsDiff: number;
  /** Exact `max_i |hCond(e_fb=0) - hUncond|` (`=== 0`). */
  readonly maxAbsCondVsUncond: number;
  /** True iff `maxAbsDiff === 0 && maxAbsCondVsUncond === 0`. */
  readonly exactZeroProven: boolean;
  /** Non-zero contrast delta at Step >= 1 with unit-sphere `e_fb != 0` (`> 0`, proving `A_c` is live!). */
  readonly nonZeroContrastMaxAbsDiff: number;
  readonly acMatrixIsLive: boolean;
  readonly maxAbsWeirDelta: number;
}

/**
 * Pure Node-testable compute helper for `A-22` Layer-0 Zero-Init Self-Conditioning Check.
 * Executes `assembleLayer0Continuous` with `e_fb = 0` (`useSelfCond: true` vs `false`),
 * proving exact `0.000000` `A_c` delta at Step 0 (`maxAbsDiff === 0`) due to bias-free `A_c` (`S3`),
 * contrasted against a live non-zero Step-1 `e_fb` check.
 */
export function computeA22Layer0ZeroInitCheck(
  options?: SigmaA22Layer0ZeroInitOptions,
): SigmaA22Layer0ZeroInitResult {
  const scale: SigmaModelScale = options?.scale ?? '3b';
  const weights = options?.weights ?? getCoResidentWeightsForScale(scale);
  const cfg = weights.config;
  const seqLen = Math.max(1, Math.min(cfg.blockSize, Math.trunc(options?.seqLen ?? cfg.blockSize)));
  const dE = cfg.latentDim;
  const gamma =
    options?.gamma !== undefined && Number.isFinite(options.gamma)
      ? options.gamma
      : weights.gammaBounds[1];

  const memoKey = !options?.weights ? `${scale}|${seqLen}|${gamma}` : null;
  if (memoKey !== null) {
    const cached = a22MemoCache.get(memoKey);
    if (cached !== undefined) {
      return cached;
    }
  }

  const prng = createSigmaPrng(deriveSigmaSeed(weights.seed, 'a22_zero_init_check', scale, seqLen));
  const z0 = new Float64Array(seqLen * dE);
  prng.fillGaussianF64(z0, 1.0);

  const eFbZero = new Float32Array(seqLen * dE);

  const resScTrue = assembleLayer0Continuous(z0, eFbZero, gamma, true, weights);
  const resScFalse = assembleLayer0Continuous(z0, null, gamma, false, weights);

  let maxAbsDiff = 0.0;
  let sumSqDiff = 0.0;
  let maxAbsCondVsUncond = 0.0;
  const n = resScTrue.hCond.length;
  for (let i = 0; i < n; i += 1) {
    const diff = Math.abs(resScTrue.hCond[i]! - resScFalse.hCond[i]!);
    if (diff > maxAbsDiff) maxAbsDiff = diff;
    sumSqDiff += diff * diff;
    const cuDiff = Math.abs(resScTrue.hCond[i]! - resScTrue.hUncond[i]!);
    if (cuDiff > maxAbsCondVsUncond) maxAbsCondVsUncond = cuDiff;
  }
  const rmsDiff = n > 0 ? Math.sqrt(sumSqDiff / n) : 0.0;

  // Contrast check with non-zero unit-sphere feedback e_fb != 0 to confirm A_c is genuinely active.
  const eFbNonZero = new Float32Array(seqLen * dE);
  for (let s = 0; s < seqLen; s += 1) {
    const tokOffset = ((s * 7 + 64) % cfg.vocabSize) * dE;
    eFbNonZero.set(weights.eTilde.subarray(tokOffset, tokOffset + dE), s * dE);
  }
  const resNonZero = assembleLayer0Continuous(z0, eFbNonZero, gamma, true, weights);
  let nonZeroContrastMaxAbsDiff = 0.0;
  for (let i = 0; i < n; i += 1) {
    const diff = Math.abs(resNonZero.hCond[i]! - resScFalse.hCond[i]!);
    if (diff > nonZeroContrastMaxAbsDiff) nonZeroContrastMaxAbsDiff = diff;
  }

  const result = Object.freeze({
    scale: weights.scale,
    seqLen,
    hiddenSize: cfg.hiddenSize,
    latentDim: dE,
    gamma,
    zVar: resScTrue.zVar,
    zStd: resScTrue.zStd,
    maxAbsDiff,
    rmsDiff,
    maxAbsCondVsUncond,
    exactZeroProven: maxAbsDiff === 0.0 && maxAbsCondVsUncond === 0.0,
    nonZeroContrastMaxAbsDiff,
    acMatrixIsLive: nonZeroContrastMaxAbsDiff > 1e-4,
    maxAbsWeirDelta: resScTrue.maxAbsWeirDelta,
  });
  return memoKey !== null ? setBoundedMemo(a22MemoCache, memoKey, result) : result;
}

export function renderA22Layer0ZeroInitCard(res: SigmaA22Layer0ZeroInitResult): HTMLElement {
  const card = makeEl('article', 'sigma-drawer-card');
  card.dataset.polishItem = 'a22_layer0_zero_init';
  card.dataset.polishRank = '6';
  card.dataset.testid = 'sigma-polish-card-a22';

  card.appendChild(
    makePolishCardHeader(
      6,
      'A-22',
      'Layer-0 Zero-Init Self-Conditioning',
      res.exactZeroProven ? 'DELTA = 0.000000' : 'CHECK FAILED',
    ),
  );

  const statusBar = makeEl('div', 'sigma-probe-status-bar');
  const badge = makeEl(
    'span',
    'sigma-invariant-summary-badge',
    res.exactZeroProven ? 'EXACT 0.000000 AT STEP 0' : 'NON-ZERO DELTA',
  );
  badge.dataset.status = res.exactZeroProven ? 'pass' : 'fail';
  statusBar.append(
    badge,
    makeEl(
      'span',
      'sigma-probe-elapsed',
      `Scale ${res.scale.toUpperCase()} · d=${res.hiddenSize} · gamma_1=${formatSigmaFixed(res.gamma, 4)}`,
    ),
  );
  card.appendChild(statusBar);

  const grid = makeEl('div', 'sigma-kv-grid');
  const items: readonly [string, string][] = [
    ['SC=ON vs OFF (e_fb=0)', formatSigmaFixed(res.maxAbsDiff, 6)],
    ['h_C vs h_U (e_fb=0)', formatSigmaFixed(res.maxAbsCondVsUncond, 6)],
    ['Step >= 1 Contrast (e_fb!=0)', formatSigmaFixed(res.nonZeroContrastMaxAbsDiff, 4)],
    ['L0 z_var / Cast Weir', `${formatSigmaFixed(res.zVar, 4)} / ${formatSciSafe(res.maxAbsWeirDelta, 2)}`],
  ];
  for (const [k, v] of items) {
    const cell = makeEl('div', 'sigma-kv-cell');
    cell.append(makeEl('span', 'sigma-kv-k', k), makeEl('span', 'sigma-kv-v', v));
    grid.appendChild(cell);
  }
  card.appendChild(grid);

  card.appendChild(
    makeEl(
      'code',
      'sigma-formula-code',
      'h_C^(0) = x_in @ A_z^T + phi(gamma) @ A_t^T + 1_sc * (sqrt(16) * e_fb) @ A_c^T  (bias=False => 0 at e_fb=0)',
    ),
  );

  return card;
}

// ============================================================================
// 7. `A-03` 2D ORTHOGONAL COMPLEMENT STRIP (STRICTLY 2D — ZERO TWIN 3D SPHERES!)
// ============================================================================

export interface SigmaA03VectorDecomposition {
  readonly id: 'e_c' | 'z_t';
  readonly label: string;
  readonly zoneLabel: string;
  /** Exact full 16D Euclidean norm `||x||_2`. */
  readonly totalNorm16D: number;
  readonly totalNormSq16D: number;
  /** Visible `R^3` projected norm `||Q_3^T x||_2`. */
  readonly projectedNorm3D: number;
  readonly projectedNormSq3D: number;
  /** Orthogonal complement `R^13` norm `||x_perp||_2` (`x_perp = x - Q_3 Q_3^T x`). */
  readonly complementNorm13D: number;
  readonly complementNormSq13D: number;
  /** Retained energy fraction `rho_3(x) = ||Q_3^T x||_2^2 / ||x||_2^2 in [0, 1]`. */
  readonly rho3: number;
  /** Orthogonal complement fraction `1 - rho_3(x) = ||x_perp||_2^2 / ||x||_2^2 in [0, 1]`. */
  readonly complementFrac: number;
  /** Exact `|rho_3(x) + complementFrac - 1|` (`< 1e-12`). */
  readonly fractionSumErr: number;
  /** Exact `|(||Q_3^T x||_2^2 + ||x_perp||_2^2) - ||x||_2^2|`. */
  readonly pythagoreanNormSqErr: number;
  /** True iff `fractionSumErr < 1e-12` (for non-zero vector). */
  readonly pythagoreanVerified: boolean;
}

export interface SigmaA03LiveNormFallback {
  readonly ec16dNorm: number;
  readonly ec3dNorm: number;
  readonly zt16dNorm: number;
  readonly zt3dNorm: number;
  readonly basisMode?: SigmaBasisMode;
}

export interface SigmaA03ComplementStripOptions {
  readonly scale?: SigmaModelScale;
  readonly basisMode?: SigmaBasisMode;
  readonly gamma?: number;
  readonly eC?: SigmaVectorLike;
  readonly zT?: SigmaVectorLike;
  readonly basis?: SigmaProjectionBasis3D;
  readonly liveNormFallback?: SigmaA03LiveNormFallback;
}

export interface SigmaA03ComplementStripResult {
  /** Hard §12 guarantee: strictly 2D orthogonal complement energy strip — ZERO twin 3D spheres. */
  readonly isStrictly2D: true;
  /** True when computed from illustrative sample vectors off Views 2/3 rather than live scene vectors/norms. */
  readonly isIllustrativeFallback: boolean;
  readonly scale: SigmaModelScale;
  readonly basisMode: SigmaBasisMode;
  readonly ec: SigmaA03VectorDecomposition;
  readonly zt: SigmaA03VectorDecomposition;
  readonly isotropicRho3Ref: number;
  readonly isotropicComplementRef: number;
  readonly rmsProjectedRadius: number;
  readonly allIdentitiesVerified: boolean;
}

function decompose16DVectorPythagorean(
  id: 'e_c' | 'z_t',
  label: string,
  zoneLabel: string,
  vec: SigmaVectorLike,
  basis: SigmaProjectionBasis3D,
): SigmaA03VectorDecomposition {
  const dim = basis.dim;
  let totalNormSq16D = 0.0;
  for (let i = 0; i < dim; i += 1) {
    const v = vec[i]!;
    totalNormSq16D += v * v;
  }
  const totalNorm16D = Math.sqrt(totalNormSq16D);

  const [p1, p2, p3] = projectTo3D(vec, basis);
  const projectedNormSq3D = p1 * p1 + p2 * p2 + p3 * p3;
  const projectedNorm3D = Math.sqrt(projectedNormSq3D);

  let complementNormSq13D = 0.0;
  for (let i = 0; i < dim; i += 1) {
    const recon = p1 * basis.q1[i]! + p2 * basis.q2[i]! + p3 * basis.q3[i]!;
    const perp = vec[i]! - recon;
    complementNormSq13D += perp * perp;
  }
  const complementNorm13D = Math.sqrt(complementNormSq13D);

  const rho3 = computeRetainedEnergyRho3(vec, basis);
  const complementFrac = totalNormSq16D > 0.0 ? clamp(complementNormSq13D / totalNormSq16D, 0.0, 1.0) : 0.0;
  const fractionSumErr = totalNormSq16D > 0.0 ? Math.abs(rho3 + complementFrac - 1.0) : 0.0;
  const pythagoreanNormSqErr = Math.abs(projectedNormSq3D + complementNormSq13D - totalNormSq16D);
  const pythagoreanVerified =
    fractionSumErr < 1e-12 && pythagoreanNormSqErr <= 1e-11 * Math.max(1.0, totalNormSq16D);

  return Object.freeze({
    id,
    label,
    zoneLabel,
    totalNorm16D,
    totalNormSq16D,
    projectedNorm3D,
    projectedNormSq3D,
    complementNorm13D,
    complementNormSq13D,
    rho3,
    complementFrac,
    fractionSumErr,
    pythagoreanNormSqErr,
    pythagoreanVerified,
  });
}

function decomposeFromLiveNorms(
  id: 'e_c' | 'z_t',
  label: string,
  zoneLabel: string,
  norm16D: number,
  norm3D: number,
): SigmaA03VectorDecomposition {
  const safe16 = Number.isFinite(norm16D) && norm16D > 0 ? norm16D : 0.0;
  const safe3 = Number.isFinite(norm3D) && norm3D >= 0 ? Math.min(norm3D, safe16) : 0.0;
  const totalNormSq16D = safe16 * safe16;
  const projectedNormSq3D = safe3 * safe3;
  const complementNormSq13D = Math.max(0.0, totalNormSq16D - projectedNormSq3D);
  const complementNorm13D = Math.sqrt(complementNormSq13D);

  const rho3 = totalNormSq16D > 0.0 ? projectedNormSq3D / totalNormSq16D : 0.0;
  const complementFrac = totalNormSq16D > 0.0 ? complementNormSq13D / totalNormSq16D : 0.0;
  const fractionSumErr = totalNormSq16D > 0.0 ? Math.abs(rho3 + complementFrac - 1.0) : 0.0;
  const pythagoreanNormSqErr = Math.abs(projectedNormSq3D + complementNormSq13D - totalNormSq16D);
  const pythagoreanVerified =
    fractionSumErr < 1e-12 && pythagoreanNormSqErr <= 1e-11 * Math.max(1.0, totalNormSq16D);

  return Object.freeze({
    id,
    label,
    zoneLabel,
    totalNorm16D: safe16,
    totalNormSq16D,
    projectedNorm3D: safe3,
    projectedNormSq3D,
    complementNorm13D,
    complementNormSq13D,
    rho3,
    complementFrac,
    fractionSumErr,
    pythagoreanNormSqErr,
    pythagoreanVerified,
  });
}

/**
 * Pure Node-testable compute helper for `A-03` 2D Orthogonal Complement Strip
 * (strictly 2D — ZERO twin 3D spheres!).
 * Decomposes live `e_c` and `z_t` norms via the exact `FP64` Pythagorean identity
 * `||x||_2^2 = ||Q_3^T x||_2^2 + ||x_perp||_2^2`, verifying `|rho_3(x) + (1 - rho_3(x)) - 1| < 1e-12`.
 */
export function computeA03ComplementStrip(
  options?: SigmaA03ComplementStripOptions,
): SigmaA03ComplementStripResult {
  const scale: SigmaModelScale = options?.scale ?? '3b';
  const basisMode: SigmaBasisMode =
    options?.liveNormFallback?.basisMode ?? options?.basisMode ?? 'trajectory';

  if (options?.liveNormFallback && !options.eC && !options.zT) {
    const fb = options.liveNormFallback;
    const ec = decomposeFromLiveNorms('e_c', 'e_c (Expectation)', 'B^16 hull', fb.ec16dNorm, fb.ec3dNorm);
    const zt = decomposeFromLiveNorms('z_t', 'z_t (Noisy Latent)', 'R^16 ambient', fb.zt16dNorm, fb.zt3dNorm);
    return Object.freeze({
      isStrictly2D: true,
      isIllustrativeFallback: false,
      scale,
      basisMode,
      ec,
      zt,
      isotropicRho3Ref: ISOTROPIC_RHO3_REF,
      isotropicComplementRef: 1.0 - ISOTROPIC_RHO3_REF,
      rmsProjectedRadius: RMS_PROJECTED_RADIUS_16D,
      allIdentitiesVerified: ec.pythagoreanVerified && zt.pythagoreanVerified,
    });
  }

  const weights = getCoResidentWeightsForScale(scale);
  const dE = weights.config.latentDim;
  const gamma =
    options?.gamma !== undefined && Number.isFinite(options.gamma)
      ? options.gamma
      : 0.5 * (weights.gammaBounds[0] + weights.gammaBounds[1]);

  const isIllustrativeFallback = !(options?.eC && options?.zT);
  const fallbackMemoKey =
    !options?.eC && !options?.zT && !options?.basis
      ? `${scale}|${basisMode}|${gamma.toFixed(9)}`
      : null;
  if (fallbackMemoKey !== null) {
    const cached = a03FallbackMemoCache.get(fallbackMemoKey);
    if (cached !== undefined) {
      return cached;
    }
  }

  let eC: SigmaVectorLike;
  let zT: SigmaVectorLike;

  if (options?.eC && options?.zT) {
    eC = options.eC;
    zT = options.zT;
  } else {
    const prng = createSigmaPrng(deriveSigmaSeed(weights.seed, 'a03_complement_strip', scale));
    // Construct realistic interior expectation e_c = sum p_k E_tilde_k in conv(S^15) subset B^16.
    const synthEc = new Float64Array(dE);
    const topWeights = [0.42, 0.24, 0.14, 0.09, 0.06, 0.05];
    const tokenIds = [64, 67, 70, 75, 78, 82];
    for (let k = 0; k < topWeights.length; k += 1) {
      const w = topWeights[k]!;
      const off = tokenIds[k]! * dE;
      for (let d = 0; d < dE; d += 1) {
        synthEc[d] = synthEc[d]! + w * weights.eTilde[off + d]!;
      }
    }
    const alpha = alphaFromGammaFp64(gamma);
    const sigma = sigmaFromGammaFp64(gamma);
    const eps = new Float64Array(dE);
    prng.fillGaussianF64(eps, 1.0);
    const synthZt = new Float64Array(dE);
    for (let d = 0; d < dE; d += 1) {
      synthZt[d] = alpha * synthEc[d]! + sigma * eps[d]!;
    }
    eC = options?.eC ?? synthEc;
    zT = options?.zT ?? synthZt;
  }

  let basis: SigmaProjectionBasis3D;
  if (options?.basis) {
    basis = options.basis;
  } else {
    // Seed non-degenerate trajectory/vocab basis so both R^3 and R^13 energy components are visible.
    const prngBasis = createSigmaPrng(deriveSigmaSeed(weights.seed, 'a03_basis_seed', scale));
    const seedV1 = new Float64Array(dE);
    const seedV2 = new Float64Array(dE);
    const seedV3 = new Float64Array(dE);
    prngBasis.fillGaussianF64(seedV1, 1.0);
    prngBasis.fillGaussianF64(seedV2, 1.0);
    prngBasis.fillGaussianF64(seedV3, 1.0);
    for (let d = 0; d < dE; d += 1) {
      seedV1[d] = 0.65 * eC[d]! + 0.35 * seedV1[d]!;
      seedV2[d] = 0.55 * zT[d]! + 0.45 * seedV2[d]!;
    }
    basis = computeProjectionBasis3DFp64(basisMode, [seedV1, seedV2, seedV3], weights.eTilde);
  }

  const ec = decompose16DVectorPythagorean('e_c', 'e_c (Expectation)', 'B^16 hull', eC, basis);
  const zt = decompose16DVectorPythagorean('z_t', 'z_t (Noisy Latent)', 'R^16 ambient', zT, basis);

  const result = Object.freeze({
    isStrictly2D: true as const,
    isIllustrativeFallback,
    scale,
    basisMode: basis.mode,
    ec,
    zt,
    isotropicRho3Ref: ISOTROPIC_RHO3_REF,
    isotropicComplementRef: 1.0 - ISOTROPIC_RHO3_REF,
    rmsProjectedRadius: RMS_PROJECTED_RADIUS_16D,
    allIdentitiesVerified: ec.pythagoreanVerified && zt.pythagoreanVerified,
  });
  return fallbackMemoKey !== null ? setBoundedMemo(a03FallbackMemoCache, fallbackMemoKey, result) : result;
}

/** Pure Node-testable SVG string renderer for `A-03` strictly-2D Orthogonal Complement Strip. */
export function buildA03ComplementStripSvgMarkup(res: SigmaA03ComplementStripResult): string {
  const width = 344;
  const height = 98;
  const barX = 76;
  const barW = 212;
  const refX = barX + res.isotropicRho3Ref * barW;

  const rows: readonly { readonly item: SigmaA03VectorDecomposition; readonly y: number; readonly color: string }[] = [
    { item: res.ec, y: 22, color: SIGMA_COLOR_HEX.emeraldSelfCond },
    { item: res.zt, y: 58, color: SIGMA_COLOR_HEX.stream2Oxide },
  ];

  const parts: string[] = [
    `<svg viewBox="0 0 ${width} ${height}" class="sigma-drawer-spark-svg" role="img" aria-label="A-03 strictly 2D Pythagorean orthogonal complement energy strip for e_c and z_t" data-testid="sigma-polish-a03-svg">`,
    `<rect x="0" y="0" width="${width}" height="${height}" fill="#FAFBFD" />`,
    `<text x="${barX}" y="13" font-family="${FONT_MONO}" font-size="8" font-weight="700" fill="#475569">R^3 rho_3(x)</text>`,
    `<text x="${barX + barW}" y="13" text-anchor="end" font-family="${FONT_MONO}" font-size="8" font-weight="700" fill="#64748B">R^13 Complement (1 - rho_3)</text>`,
  ];

  for (const r of rows) {
    const w3 = clamp(r.item.rho3, 0, 1) * barW;
    const w13 = Math.max(0, barW - w3);
    parts.push(
      `<text x="8" y="${r.y + 12}" font-family="${FONT_MONO}" font-size="9.5" font-weight="700" fill="#1E293B">${escapeXml(r.item.id)}</text>`,
      `<text x="8" y="${r.y + 22}" font-family="${FONT_MONO}" font-size="7.5" fill="#64748B">||x||=${escapeXml(formatSigmaFixed(r.item.totalNorm16D, 3))}</text>`,
      `<rect x="${barX}" y="${r.y + 2}" width="${w3.toFixed(1)}" height="16" fill="${r.color}" data-vector="${r.item.id}" data-subspace="r3" />`,
      `<rect x="${(barX + w3).toFixed(1)}" y="${r.y + 2}" width="${w13.toFixed(1)}" height="16" fill="#CBD5E1" data-vector="${r.item.id}" data-subspace="r13" />`,
      `<rect x="${barX}" y="${r.y + 2}" width="${barW}" height="16" fill="none" stroke="#94A3B8" stroke-width="0.9" />`,
      `<text x="${barX + barW + 6}" y="${r.y + 13}" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="#1E293B">${escapeXml(formatSigmaFixed(r.item.rho3 * 100, 1))}%</text>`,
    );
  }

  parts.push(
    `<line x1="${refX.toFixed(1)}" y1="18" x2="${refX.toFixed(1)}" y2="82" stroke="${SIGMA_COLOR_HEX.stream1Cobalt}" stroke-width="1.2" stroke-dasharray="3 2" />`,
    `<text x="${refX.toFixed(1)}" y="93" text-anchor="middle" font-family="${FONT_MONO}" font-size="7.5" font-weight="700" fill="${SIGMA_COLOR_HEX.stream1Cobalt}">3/16 = 18.75% iso ref</text>`,
    '</svg>',
  );

  return parts.join('');
}

export function renderA03ComplementStripSvg(res: SigmaA03ComplementStripResult): SVGSVGElement {
  const width = 344;
  const height = 98;
  const barX = 76;
  const barW = 212;
  const refX = barX + res.isotropicRho3Ref * barW;

  const svg = makeSvgEl('svg', {
    viewBox: `0 0 ${width} ${height}`,
    class: 'sigma-drawer-spark-svg',
    role: 'img',
    'aria-label': 'A-03 strictly 2D Pythagorean orthogonal complement energy strip for e_c and z_t',
  });
  svg.dataset.testid = 'sigma-polish-a03-svg';
  svg.appendChild(makeSvgEl('rect', { x: 0, y: 0, width, height, fill: '#FAFBFD' }));
  svg.appendChild(
    makeSvgEl(
      'text',
      { x: barX, y: 13, 'font-family': FONT_MONO, 'font-size': '8', 'font-weight': '700', fill: '#475569' },
      'R^3 rho_3(x)',
    ),
  );
  svg.appendChild(
    makeSvgEl(
      'text',
      {
        x: barX + barW,
        y: 13,
        'text-anchor': 'end',
        'font-family': FONT_MONO,
        'font-size': '8',
        'font-weight': '700',
        fill: '#64748B',
      },
      'R^13 Complement (1 - rho_3)',
    ),
  );

  const rows: readonly { readonly item: SigmaA03VectorDecomposition; readonly y: number; readonly color: string }[] = [
    { item: res.ec, y: 22, color: SIGMA_COLOR_HEX.emeraldSelfCond },
    { item: res.zt, y: 58, color: SIGMA_COLOR_HEX.stream2Oxide },
  ];

  for (const r of rows) {
    const w3 = clamp(r.item.rho3, 0, 1) * barW;
    const w13 = Math.max(0, barW - w3);
    svg.appendChild(
      makeSvgEl(
        'text',
        { x: 8, y: r.y + 12, 'font-family': FONT_MONO, 'font-size': '9.5', 'font-weight': '700', fill: '#1E293B' },
        r.item.id,
      ),
    );
    svg.appendChild(
      makeSvgEl(
        'text',
        { x: 8, y: r.y + 22, 'font-family': FONT_MONO, 'font-size': '7.5', fill: '#64748B' },
        `||x||=${formatSigmaFixed(r.item.totalNorm16D, 3)}`,
      ),
    );
    svg.appendChild(
      makeSvgEl('rect', {
        x: barX,
        y: r.y + 2,
        width: w3.toFixed(1),
        height: 16,
        fill: r.color,
        'data-vector': r.item.id,
        'data-subspace': 'r3',
      }),
    );
    svg.appendChild(
      makeSvgEl('rect', {
        x: (barX + w3).toFixed(1),
        y: r.y + 2,
        width: w13.toFixed(1),
        height: 16,
        fill: '#CBD5E1',
        'data-vector': r.item.id,
        'data-subspace': 'r13',
      }),
    );
    svg.appendChild(
      makeSvgEl('rect', {
        x: barX,
        y: r.y + 2,
        width: barW,
        height: 16,
        fill: 'none',
        stroke: '#94A3B8',
        'stroke-width': '0.9',
      }),
    );
    svg.appendChild(
      makeSvgEl(
        'text',
        {
          x: barX + barW + 6,
          y: r.y + 13,
          'font-family': FONT_MONO,
          'font-size': '8.5',
          'font-weight': '700',
          fill: '#1E293B',
        },
        `${formatSigmaFixed(r.item.rho3 * 100, 1)}%`,
      ),
    );
  }

  svg.appendChild(
    makeSvgEl('line', {
      x1: refX.toFixed(1),
      y1: 18,
      x2: refX.toFixed(1),
      y2: 82,
      stroke: SIGMA_COLOR_HEX.stream1Cobalt,
      'stroke-width': '1.2',
      'stroke-dasharray': '3 2',
    }),
  );
  svg.appendChild(
    makeSvgEl(
      'text',
      {
        x: refX.toFixed(1),
        y: 93,
        'text-anchor': 'middle',
        'font-family': FONT_MONO,
        'font-size': '7.5',
        'font-weight': '700',
        fill: SIGMA_COLOR_HEX.stream1Cobalt,
      },
      '3/16 = 18.75% iso ref',
    ),
  );

  return svg;
}

export function renderA03ComplementStripCard(res: SigmaA03ComplementStripResult): HTMLElement {
  const card = makeEl('article', 'sigma-drawer-card');
  card.dataset.polishItem = 'a03_complement_strip';
  card.dataset.polishRank = '7';
  card.dataset.testid = 'sigma-polish-card-a03';

  card.appendChild(
    makePolishCardHeader(
      7,
      'A-03',
      '2D Orthogonal Complement Strip',
      res.isIllustrativeFallback
        ? 'ILLUSTRATIVE · STRICTLY 2D'
        : 'STRICTLY 2D · ZERO TWIN SPHERES',
      !res.isIllustrativeFallback,
    ),
  );

  card.appendChild(renderA03ComplementStripSvg(res));

  const grid = makeEl('div', 'sigma-kv-grid');
  const cells: readonly [string, string][] = [
    [
      'e_c R^3 / R^13',
      `${formatSigmaFixed(res.ec.projectedNorm3D, 3)} / ${formatSigmaFixed(res.ec.complementNorm13D, 3)} (${formatSigmaFixed(res.ec.rho3 * 100, 1)}% / ${formatSigmaFixed(res.ec.complementFrac * 100, 1)}%)`,
    ],
    [
      'z_t R^3 / R^13',
      `${formatSigmaFixed(res.zt.projectedNorm3D, 3)} / ${formatSigmaFixed(res.zt.complementNorm13D, 3)} (${formatSigmaFixed(res.zt.rho3 * 100, 1)}% / ${formatSigmaFixed(res.zt.complementFrac * 100, 1)}%)`,
    ],
    [
      'Pythagorean |rho+c-1|',
      `e_c ${formatSciSafe(res.ec.fractionSumErr, 1)} · z_t ${formatSciSafe(res.zt.fractionSumErr, 1)}`,
    ],
    [
      'RMS Proj Radius Ref',
      `sqrt(3/16) = ${formatSigmaFixed(res.rmsProjectedRadius, 4)} (basis: ${res.basisMode})`,
    ],
  ];
  for (const [k, v] of cells) {
    const cell = makeEl('div', 'sigma-kv-cell');
    cell.append(makeEl('span', 'sigma-kv-k', k), makeEl('span', 'sigma-kv-v', v));
    grid.appendChild(cell);
  }
  card.appendChild(grid);

  card.appendChild(
    makeEl(
      'p',
      'sigma-drawer-note',
      res.isIllustrativeFallback
        ? 'Illustrative sample decomposition (switch to View 2 or 3 for live scene e_c/z_t) verifying exact FP64 Pythagorean identity ||x||_2^2 = ||Q_3^T x||_2^2 + ||x_perp||_2^2 beside 18.75% isotropic reference (zero twin 3D spheres).'
        : 'Exact FP64 Pythagorean identity ||x||_2^2 = ||Q_3^T x||_2^2 + ||x_perp||_2^2 shown live beside 18.75% isotropic reference (never hardcoded 81.25% loss; zero twin 3D spheres).',
    ),
  );

  return card;
}

// ============================================================================
// 8. `A-61` 1-CLICK X-RAY PRECISION TINT TRIGGER
// ============================================================================

export interface SigmaA61PrecisionTierEntry {
  readonly dtype: 'FP64' | 'FP32' | 'BF16';
  readonly accentHex: string;
  readonly bgHex: string;
  readonly scopeSummary: string;
  readonly citation: string;
}

export interface SigmaA61XRayPrecisionLegend {
  readonly enabled: boolean;
  readonly tiers: readonly [
    SigmaA61PrecisionTierEntry,
    SigmaA61PrecisionTierEntry,
    SigmaA61PrecisionTierEntry,
  ];
  readonly hfOnDiskSplitNote: string;
  readonly stratigraphyRowCount: number;
}

export interface SigmaA61XRayToggleCardOptions {
  readonly enabled?: boolean;
  readonly activeView?: SigmaViewId;
  readonly disabled?: boolean;
  readonly onToggleXRayPrecisionTint?: (enabled: boolean) => void;
}

/**
 * Pure Node-testable compute helper returning the authoritative 3-tier precision legend
 * (`FP64`, `FP32`, `BF16`) and HF `3 F32 + 3 BF16` on-disk split note (`Audit §7.1, §8.3 S21`).
 */
export function computeA61XRayPrecisionLegend(enabled = false): SigmaA61XRayPrecisionLegend {
  const tiers = Object.freeze([
    Object.freeze({
      dtype: 'FP64' as const,
      accentHex: SIGMA_COLOR_HEX.tealPrunedLive,
      bgHex: '#EBF7F6',
      scopeSummary:
        'Schedule arithmetic (P_B=32 De Casteljau), carried noisy latent z_t, Delta_var, L_prior, and Mode D NELBO accumulation.',
      citation: 'arxiv.tex:1495; modeling:339, 701-702',
    }),
    Object.freeze({
      dtype: 'FP32' as const,
      accentHex: SIGMA_COLOR_HEX.ochreWeir,
      bgHex: '#FDF6EA',
      scopeSummary:
        'Layer-0 z_var assembly weir (A_z, A_c, A_t upcast via .weight.float()), default-ON Op-LogitPost matched filter, unit-sphere E_tilde (norm + 1e-8), and x_selfcond.',
      citation: 'arxiv.tex:1495; modeling:354, 472-494',
    }),
    Object.freeze({
      dtype: 'BF16' as const,
      accentHex: SIGMA_COLOR_HEX.stream1Cobalt,
      bgHex: '#EBF2F8',
      scopeSummary:
        '26L/34L Ministral-3 backbone GEMMs (W_Q, W_K, W_V, W_O, SwiGLU), untied ar_head & diffusion_head, and persistent KV cache (b_hist=2 B default).',
      citation: 'arxiv.tex:1495; 42/42 safetensors shards',
    }),
  ] as const);

  return Object.freeze({
    enabled: Boolean(enabled),
    tiers,
    hfOnDiskSplitNote:
      'HF 42-shard on-disk split (S21 / Bug E): 3 F32 tensors (E, increment_values, endpoint_values = 2,097,186 params) + 3 BF16 front-end linears (A_z, A_c, A_t upcast at Layer-0 forward; diverges from App. C arxiv.tex:1495). Whole-module .to(bfloat16) silently truncates the 3 F32 tensors.',
    stratigraphyRowCount: SIGMA_PRECISION_STRATIGRAPHY.length,
  });
}

function isPolishContext(
  input: boolean | SigmaDrawerPolishContext | SigmaA61XRayToggleCardOptions | undefined,
): input is SigmaDrawerPolishContext {
  return typeof input === 'object' && input !== null && 'state' in input && 'coord' in input;
}

/**
 * DOM renderer for `A-61` 1-Click X-Ray Precision Tint Trigger (`Audit §7.1, §11.2`).
 * Cleanly invokes `callbacks.onToggleXRayPrecisionTint(enabled)` on click and displays the
 * 3-tier `FP64 / FP32 / BF16` legend + HF `3 F32 + 3 BF16` on-disk split note.
 */
export function renderA61XRayToggleCard(
  input?: boolean | SigmaDrawerPolishContext | SigmaA61XRayToggleCardOptions,
  callbacks?: SigmaDrawerPolishCallbacks,
): HTMLElement {
  let enabled = false;
  let activeView: SigmaViewId | null = null;
  let disabled = false;
  let onToggle: ((nextEnabled: boolean) => void) | undefined = callbacks?.onToggleXRayPrecisionTint;

  if (typeof input === 'boolean') {
    enabled = input;
  } else if (isPolishContext(input)) {
    activeView = input.state.activeView;
    disabled = Boolean(input.state.tourActive);
    const explicitXRay =
      callbacks?.xrayEnabled ??
      (input as SigmaDrawerPolishContext & { readonly macroShowXRayTint?: boolean })
        .macroShowXRayTint;
    if (explicitXRay !== undefined) {
      enabled = Boolean(explicitXRay);
    } else if (input.activeScene?.viewData.kind === 'macro') {
      enabled = input.activeScene.viewData.showXRayPrecisionTint;
    }
    onToggle = callbacks?.onToggleXRayPrecisionTint ?? input.onToggleXRayPrecisionTint;
  } else if (input) {
    enabled = Boolean(input.enabled);
    activeView = input.activeView ?? null;
    disabled = Boolean(input.disabled);
    onToggle = callbacks?.onToggleXRayPrecisionTint ?? input.onToggleXRayPrecisionTint;
  }

  const legend = computeA61XRayPrecisionLegend(enabled);

  const card = makeEl('article', 'sigma-drawer-card');
  card.dataset.polishItem = 'a61_xray_precision_tint';
  card.dataset.polishRank = '8';
  card.dataset.testid = 'sigma-polish-card-a61';

  const head = makePolishCardHeader(
    8,
    'A-61',
    '1-Click X-Ray Precision Tint',
    enabled ? 'X-RAY ON' : 'X-RAY OFF',
  );
  const chipEl = head.children[1] as HTMLSpanElement;
  card.appendChild(head);

  const toggleRow = makeEl('div', 'sigma-probe-status-bar');
  const toggleBtn = makeEl(
    'button',
    enabled ? 'sigma-drawer-btn-primary is-active' : 'sigma-drawer-btn-sm',
    enabled ? 'X-Ray Precision Tint: ON' : 'X-Ray Precision Tint: OFF',
  );
  toggleBtn.type = 'button';
  toggleBtn.disabled = disabled;
  toggleBtn.dataset.testid = 'sigma-polish-a61-toggle';
  toggleBtn.dataset.enabled = enabled ? 'true' : 'false';
  toggleBtn.setAttribute('aria-pressed', enabled ? 'true' : 'false');

  const viewHint = makeEl(
    'span',
    'sigma-probe-elapsed',
    activeView === 'macro'
      ? 'Live on View 1 Macro spine'
      : 'Tints View 1 Macro spine & KV slab',
  );

  const syncToggleUi = (): void => {
    toggleBtn.className = enabled ? 'sigma-drawer-btn-primary is-active' : 'sigma-drawer-btn-sm';
    toggleBtn.textContent = sanitizePolishText(
      enabled ? 'X-Ray Precision Tint: ON' : 'X-Ray Precision Tint: OFF',
    );
    toggleBtn.dataset.enabled = enabled ? 'true' : 'false';
    toggleBtn.setAttribute('aria-pressed', enabled ? 'true' : 'false');
    chipEl.textContent = sanitizePolishText(enabled ? 'X-RAY ON' : 'X-RAY OFF');
  };

  toggleBtn.addEventListener('click', () => {
    if (disabled || toggleBtn.disabled) return;
    enabled = !enabled;
    syncToggleUi();
    onToggle?.(enabled);
  });

  toggleRow.append(toggleBtn, viewHint);
  card.appendChild(toggleRow);

  for (const tier of legend.tiers) {
    const row = makeEl('div', 'sigma-cliff-section');
    row.dataset.precisionTier = tier.dtype;
    row.style.borderLeft = `3px solid ${tier.accentHex}`;
    row.style.background = tier.bgHex;
    row.append(
      makeEl('div', 'sigma-cliff-title', `${tier.dtype} — ${tier.citation}`),
      makeEl('div', 'sigma-cliff-metrics', tier.scopeSummary),
    );
    card.appendChild(row);
  }

  const hfNote = makeEl('div', 'sigma-drawer-warn-amber', legend.hfOnDiskSplitNote);
  hfNote.dataset.testid = 'sigma-polish-a61-hf-note';
  card.appendChild(hfNote);

  return card;
}

// ============================================================================
// MAIN MOUNT (`renderTier2DrawerPolish` + PLUGIN FACTORY)
// ============================================================================

/**
 * Mounts all 8 Tier-2 Late-Wave Drawer Polish instruments in exact §11.2 priority order
 * inside `container` (the Research Drawer's `Polish` tab panel).
 *
 * Compatible with BOTH 3-argument invocation `renderTier2DrawerPolish(container, ctx, callbacks)`
 * AND `SigmaDrawerPolishRendererFn` (`(host, ctx) => void`).
 */
export function renderTier2DrawerPolish(
  container: HTMLElement,
  ctx: SigmaDrawerPolishContext,
  callbacks?: SigmaDrawerPolishCallbacks,
): SigmaTier2DrawerPolishHandle {
  const initialCtxXRay = (ctx as SigmaDrawerPolishContext & { readonly macroShowXRayTint?: boolean })
    .macroShowXRayTint;
  let trackedXRayEnabled =
    callbacks?.xrayEnabled !== undefined
      ? Boolean(callbacks.xrayEnabled)
      : initialCtxXRay !== undefined
        ? Boolean(initialCtxXRay)
        : ctx.activeScene?.viewData.kind === 'macro'
          ? ctx.activeScene.viewData.showXRayPrecisionTint
          : false;
  let trackedA26Regime: 'mini' | 'prod' = 'mini';

  const root = makeEl('div', 'sigma-drawer-panel');
  root.dataset.testid = 'sigma-polish-stack';
  root.dataset.zone = 'late_wave_polish';

  const banner = makeEl('div', 'sigma-lawful-banner');
  banner.dataset.testid = 'sigma-polish-banner';
  banner.append(
    makeEl('span', 'sigma-lawful-pill', 'SIGMA6 TIER-2 POLISH · C-7 UNLOCKED'),
    makeEl(
      'p',
      'sigma-lawful-sub',
      'Eight late-wave editorial diagnostics unlocked after Views 1-4 passed Qualitative Visual Gates 1 & 2 (Audit §11.2).',
    ),
  );
  root.appendChild(banner);

  const mountedCards: (HTMLElement | null)[] = [null, null, null, null, null, null, null, null];
  const mountedCardKeys: (string | null)[] = [null, null, null, null, null, null, null, null];
  let currentToggleCallback: ((enabled: boolean) => void) | undefined =
    callbacks?.onToggleXRayPrecisionTint ?? ctx.onToggleXRayPrecisionTint;
  let lastActiveView: SigmaViewId = ctx.state.activeView;
  let lastTourActive = Boolean(ctx.state.tourActive);

  const renderIntoRoot = (
    nextCtx: SigmaDrawerPolishContext,
    nextCallbacks?: SigmaDrawerPolishCallbacks,
  ): void => {
    const resolvedToggle =
      nextCallbacks?.onToggleXRayPrecisionTint ??
      callbacks?.onToggleXRayPrecisionTint ??
      nextCtx.onToggleXRayPrecisionTint;
    currentToggleCallback = resolvedToggle;

    const explicitXRay =
      nextCallbacks?.xrayEnabled !== undefined
        ? nextCallbacks.xrayEnabled
        : callbacks?.xrayEnabled;

    const scale = nextCtx.state.modelScale;
    const scene = nextCtx.activeScene;
    const bounds = SIGMA_MINI_CONFIGS[scale].defaultGammaBounds;

    // 1. A-38 key
    let dGammaCurr = -(bounds[1] - bounds[0]) / 4.0;
    let tauCurr = nextCtx.state.steeringTau;
    let sampler: SigmaSamplerKind = nextCtx.state.steeringSampler;
    if (scene?.viewData.kind === 'steering') {
      const dg = scene.viewData.gammaS - scene.viewData.gammaT;
      if (Number.isFinite(dg) && dg < 0) {
        dGammaCurr = dg;
      }
      tauCurr = scene.viewData.scoreTemp;
      sampler = scene.viewData.samplerKind;
    }
    const k0 = `a38|${dGammaCurr.toFixed(9)}|${tauCurr.toFixed(9)}|${sampler}`;

    // 2. A-35 key (scale-only)
    const k1 = `a35|${scale}`;

    // 3. A-26/27 key
    const liveMiniPrefix = Math.max(8, nextCtx.coord.kvMaterializedLen || 32);
    const miniCommitRows = Math.max(1, nextCtx.state.commitStrideS);
    const k2 = `a26|${scale}|${liveMiniPrefix}|${miniCommitRows}`;

    // 4. A-55 key
    const tCurr = Math.max(1, nextCtx.coord.committedLen || 8);
    const modeCDrafter = nextCtx.state.policy.modeCDrafter;
    const modeCSchedule = nextCtx.state.policy.modeCSchedule;
    const k3 = `a55|${scale}|${tCurr}|${modeCDrafter}|${modeCSchedule}`;

    // 5. A-39 key
    const candidateLen = nextCtx.state.modeDLCand;
    const k4 = `a39|${scale}|${candidateLen}`;

    // 6. A-22 key (scale-only)
    const k5 = `a22|${scale}`;

    // 7. A-03 key (fast 16D projection or memoized off-view fallback)
    let a03: SigmaA03ComplementStripResult;
    if (scene?.viewData.kind === 'steering') {
      const alphaT = alphaFromGammaFp64(scene.viewData.gammaT);
      const zT = new Float64Array(scene.viewData.cone.zOverAlpha.length);
      for (let i = 0; i < zT.length; i += 1) {
        zT[i] = scene.viewData.cone.zOverAlpha[i]! * alphaT;
      }
      a03 = computeA03ComplementStrip({
        scale,
        basisMode: scene.viewData.basis.mode,
        eC: scene.viewData.cone.eCond,
        zT,
        basis: scene.viewData.basis,
      });
    } else if (scene?.viewData.kind === 'representation') {
      a03 = computeA03ComplementStrip({
        scale,
        liveNormFallback: {
          ec16dNorm: scene.viewData.projectedEc.exact16dNorm,
          ec3dNorm: scene.viewData.projectedEc.projected3dNorm,
          zt16dNorm: scene.viewData.projectedZt.exact16dNorm,
          zt3dNorm: scene.viewData.projectedZt.projected3dNorm,
          basisMode: scene.viewData.basis.mode,
        },
      });
    } else {
      a03 = computeA03ComplementStrip({
        scale,
        basisMode: nextCtx.state.representationBasisMode,
        gamma: Number.isFinite(nextCtx.coord.gamma) ? nextCtx.coord.gamma : undefined,
      });
    }
    const k6 = `a03|${a03.scale}|${a03.basisMode}|${a03.isIllustrativeFallback ? '1' : '0'}|${a03.ec.totalNorm16D.toFixed(9)}|${a03.ec.projectedNorm3D.toFixed(9)}|${a03.zt.totalNorm16D.toFixed(9)}|${a03.zt.projectedNorm3D.toFixed(9)}`;

    // 8. A-61 key
    const ctxXRay = (nextCtx as SigmaDrawerPolishContext & { readonly macroShowXRayTint?: boolean })
      .macroShowXRayTint;
    const resolvedExplicitXRay =
      explicitXRay !== undefined ? explicitXRay : ctxXRay;
    const xrayEnabled =
      resolvedExplicitXRay !== undefined
        ? Boolean(resolvedExplicitXRay)
        : scene?.viewData.kind === 'macro'
          ? scene.viewData.showXRayPrecisionTint
          : trackedXRayEnabled;
    trackedXRayEnabled = xrayEnabled;
    lastActiveView = nextCtx.state.activeView;
    lastTourActive = Boolean(nextCtx.state.tourActive);
    const k7 = `a61|${xrayEnabled ? '1' : '0'}|${lastActiveView}|${lastTourActive ? '1' : '0'}`;

    const nextKeys = [k0, k1, k2, k3, k4, k5, k6, k7] as const;
    const isInitialMount = mountedCards[0] === null;
    let anyChanged = false;
    for (let i = 0; i < 8; i += 1) {
      if (mountedCards[i] === null || mountedCardKeys[i] !== nextKeys[i]) {
        anyChanged = true;
        break;
      }
    }
    if (!anyChanged) {
      return;
    }

    const buildCardAt = (idx: number): HTMLElement => {
      switch (idx) {
        case 0:
          return renderA38SignFlipPlaneCard(
            computeA38SignFlipPlaneData({ dGammaCurr, tauCurr, sampler }),
          );
        case 1:
          return renderA35UShiftProbeCard(computeA35UShiftProbe({ scale }));
        case 2:
          return renderA26A27ComputeTableCard(
            computeA26A27ComputeTable({
              scale,
              miniPrefixLen: liveMiniPrefix,
              miniCommitRows,
            }),
            {
              initialRegime: trackedA26Regime,
              onRegimeChange: (nextRegime) => {
                trackedA26Regime = nextRegime;
              },
            },
          );
        case 3:
          return renderA55PassConditionalAuditCard(
            computeA55PassConditionalAudit({
              scale,
              tCurr,
              drafterMode: modeCDrafter,
              schedule: modeCSchedule,
            }),
          );
        case 4:
          return renderA39ResidualSignalGaugeCard(
            computeA39ResidualSignalGauge({
              activeScale: scale,
              candidateLen,
            }),
          );
        case 5:
          return renderA22Layer0ZeroInitCard(computeA22Layer0ZeroInitCheck({ scale }));
        case 6:
          return renderA03ComplementStripCard(a03);
        default:
          return renderA61XRayToggleCard({
            enabled: trackedXRayEnabled,
            activeView: lastActiveView,
            disabled: lastTourActive,
            onToggleXRayPrecisionTint: (enabled) => {
              trackedXRayEnabled = enabled;
              mountedCardKeys[7] = `a61|${enabled ? '1' : '0'}|${lastActiveView}|${lastTourActive ? '1' : '0'}`;
              currentToggleCallback?.(enabled);
            },
          });
      }
    };

    if (isInitialMount) {
      for (let i = 0; i < 8; i += 1) {
        const card = buildCardAt(i);
        mountedCards[i] = card;
        mountedCardKeys[i] = nextKeys[i]!;
        root.appendChild(card);
      }
      return;
    }

    const canReplaceInPlace = typeof root.replaceChild === 'function';
    for (let i = 0; i < 8; i += 1) {
      if (mountedCardKeys[i] === nextKeys[i] && mountedCards[i] !== null) {
        continue;
      }
      const nextCard = buildCardAt(i);
      const prevCard = mountedCards[i];
      mountedCards[i] = nextCard;
      mountedCardKeys[i] = nextKeys[i]!;
      if (canReplaceInPlace && prevCard !== null) {
        root.replaceChild(nextCard, prevCard);
      }
    }
    if (!canReplaceInPlace) {
      root.innerHTML = '';
      root.appendChild(banner);
      for (let i = 0; i < 8; i += 1) {
        if (mountedCards[i] !== null) {
          root.appendChild(mountedCards[i]!);
        }
      }
    }
  };

  container.innerHTML = '';
  container.appendChild(root);
  renderIntoRoot(ctx, callbacks);

  return {
    root,
    itemIds: SIGMA_DRAWER_POLISH_ITEM_ORDER,
    update(nextCtx: SigmaDrawerPolishContext, nextCallbacks?: SigmaDrawerPolishCallbacks): void {
      renderIntoRoot(nextCtx, nextCallbacks);
    },
    destroy(): void {
      for (let i = 0; i < 8; i += 1) {
        mountedCards[i] = null;
        mountedCardKeys[i] = null;
      }
      root.innerHTML = '';
      root.remove();
    },
  };
}

/**
 * Factory returning a full `SigmaDrawerPolishPlugin` compatible with
 * `researchDrawer.registerPolishPlugin(...)` and `spatialApp.registerDrawerPolishRenderer(...)`.
 */
export function createSigmaDrawerPolishPlugin(
  callbacks?: SigmaDrawerPolishCallbacks,
): SigmaDrawerPolishPlugin {
  let activeHandle: SigmaTier2DrawerPolishHandle | null = null;
  return {
    unlockedInMilestone: 'SIGMA6',
    itemIds: SIGMA_DRAWER_POLISH_ITEM_ORDER,
    mount(host: HTMLElement, context: SigmaDrawerPolishContext): void {
      if (activeHandle) {
        activeHandle.destroy();
      }
      activeHandle = renderTier2DrawerPolish(host, context, callbacks);
    },
    update(context: SigmaDrawerPolishContext): void {
      if (activeHandle) {
        activeHandle.update(context, callbacks);
      }
    },
    destroy(): void {
      if (activeHandle) {
        activeHandle.destroy();
        activeHandle = null;
      }
    },
  };
}

// ============================================================================
// HEADLESS NODE TEXT & INVARIANT AUDIT HELPER
// ============================================================================

export interface SigmaDrawerPolishAuditReport {
  readonly scale: SigmaModelScale;
  readonly itemIds: readonly SigmaDrawerPolishItemId[];
  readonly svgMarkups: readonly string[];
  readonly textSamples: readonly string[];
  readonly forbiddenHits: readonly string[];
  readonly clean: boolean;
}

/**
 * Pure Node-testable audit across all 8 Tier-2 compute helpers and SVG markups,
 * verifying zero forbidden `Infinity`, `∞`, `NaN`, or `undefined` strings without requiring a DOM.
 */
export function collectDrawerPolishTextAudit(
  scale: SigmaModelScale = '3b',
): SigmaDrawerPolishAuditReport {
  const a38 = computeA38SignFlipPlaneData();
  const a35 = computeA35UShiftProbe({ scale });
  const a26 = computeA26A27ComputeTable({ scale });
  const a55 = computeA55PassConditionalAudit({ scale });
  const a39 = computeA39ResidualSignalGauge({ activeScale: scale });
  const a22 = computeA22Layer0ZeroInitCheck({ scale });
  const a03 = computeA03ComplementStrip({ scale });
  const a61 = computeA61XRayPrecisionLegend(false);

  const svgMarkups = Object.freeze([
    buildA38SignFlipPlaneSvgMarkup(a38),
    buildA39ResidualSignalGaugeSvgMarkup(a39),
    buildA03ComplementStripSvgMarkup(a03),
  ]);

  const textSamples: string[] = [
    ...svgMarkups,
    a38.activePoint.regionLabel,
    a38.ddim32Reference.label,
    a38.ddim32Reference.citation,
    ...a38.regions.flatMap((r) => [r.label, r.condition]),
    ...a35.positionSamples.map((s) => `${s.pos} ${s.llama4QueryScale} ${s.statusLabel}`),
    ...a26.mini.rows.flatMap((r) => [r.label, r.note]),
    ...a26.prod.rows.flatMap((r) => [r.label, r.note]),
    a26.mini.badge,
    a26.prod.badge,
    ...a55.lanes.flatMap((l) => [
      l.title,
      l.rowRangeLabel,
      l.inputSpec,
      l.qvLoraLabel,
      l.layerNlStatusLabel,
      l.readoutHead,
      l.kvLifecycleLabel,
    ]),
    a55.specExtrapBadge,
    ...a39.presets.flatMap((p) => [p.shortLabel, p.label]),
    `${a22.maxAbsDiff} ${a22.nonZeroContrastMaxAbsDiff}`,
    a03.ec.label,
    a03.ec.zoneLabel,
    a03.zt.label,
    a03.zt.zoneLabel,
    ...a61.tiers.flatMap((t) => [t.dtype, t.scopeSummary, t.citation]),
    a61.hfOnDiskSplitNote,
  ];

  const forbiddenHits: string[] = [];
  for (let i = 0; i < textSamples.length; i += 1) {
    const sample = textSamples[i]!;
    const hit = findForbiddenSigmaString(sample);
    if (hit !== null) {
      forbiddenHits.push(`sample[${i}] -> ${hit}`);
    }
  }

  return Object.freeze({
    scale,
    itemIds: SIGMA_DRAWER_POLISH_ITEM_ORDER,
    svgMarkups,
    textSamples: Object.freeze(textSamples),
    forbiddenHits: Object.freeze(forbiddenHits),
    clean: forbiddenHits.length === 0,
  });
}
