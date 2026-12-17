/**
 * Headless Spatial Provenance, Causal-Mask Hard Guard, 5-Pass WebGL2 Buffer Builders,
 * Back-to-Front Translucent Flow Sorter, RG32F Atlas Packer/Auditor, Dual-Hash Upload
 * Dedup, Pick Adapter & Exhaustive Scene Validator (`src/sigma/scene/provenance.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§9.2, §10.4, §12, §13.3).
 *
 * Shared SIGMA3 Step-1 foundation consumed across all 4 True-3D `Hybrid C+` scene builders
 * (`macroScene.ts`, `representationScene.ts`, `steeringScene.ts`, `formationScene.ts`) and
 * `spatialApp.ts`:
 *   1. Light Editorial Color Palette (`SIGMA_COLORS`, `#F7F8FA` drafting-table aesthetic).
 *   2. `SigmaCausalMaskError` & `SigmaSheetBufferBuilder` — hard guard preventing the
 *      `src/render/sheets.ts:347-361` geometric `cellCol > cellRow` fallback on any
 *      `sheetKind in {1, 2}` plate without a live registered `RG32F` `G in {0, 1}` region.
 *   3. `SigmaFlatFlowBufferBuilder` — 10-float arbitrary RGBA 3D surfaces
 *      (`[x, y, z, edge=0, along=-1, r, g, b, a, borderAlpha=0]`) with deterministic
 *      back-to-front depth sorting against any `cameraPos: Vec3` (`buildForCamera`).
 *   4. Frozen pass builders: `SigmaSolidBufferBuilder`, `SigmaLineBufferBuilder`
 *      (strictly piecewise-linear segments, NEVER cubic splines), and
 *      `SigmaRibbonBufferBuilder`.
 *   5. `SigmaAtlasPacker`, `auditSigmaAtlasLayout`, and dual 64-bit FNV-1a + Murmur3
 *      `computeSigmaAtlasContentKey(atlas)` for zero-false-positive GPU upload dedup.
 *   6. `encodeSigmaPickMetadata` & `pickHitToSigmaCell` with ZERO edits to `src/render/pick.ts`
 *      (`kvHeadIndex` populated strictly ONLY when `0 | 1`) and exact oriented-frame cell readout.
 *   7. `validateSigmaSceneGeometry` (aliased `validateSigmaSpatialScene`) verifying strict
 *      finiteness, index bounds, causal-mask binding, atlas layout/budget, and zero forbidden
 *      strings (`Infinity`, `∞`, `NaN`, `undefined`).
 *
 * Strictly 100% clean-room headless TypeScript:
 *   - ZERO DOM, WebGL execution, Node built-ins, or `Math.random()`.
 *   - ZERO edits to `src/render/*`, `src/shared/*`, or `src/scene/*`.
 *   - ZERO sibling-app imports (`twotower`, `diffusion`, `uni`, `dory`) or `sheetInspector.ts`.
 */

import {
  add3,
  computeCameraBasis,
  cross3,
  dot3,
  normalize3,
  scale3,
  sub3,
  type AABB,
} from '../../render/camera';
import {
  LINE_INSTANCE_FLOATS,
  LINE_STYLE_ACTIVE,
  LINE_STYLE_BF16_GOLD,
  LINE_STYLE_GUIDE,
  LINE_STYLE_NEUTRAL,
  pushBoxFrameXZ,
  pushDashedFrameXZ,
  pushFreeGuideLine,
} from '../../render/linePacking';
import type { PickBox, PickHit } from '../../render/pick';
import {
  CELL_ACTIVATION_GREEN,
  CELL_EMBED_SLATE,
  CELL_MOE_AMBER,
  CELL_NEUTRAL,
  CELL_SSM_CYAN,
  CELL_WEIGHT_BLUE,
  FACE_NEG_X,
  FACE_NEG_Y,
  FACE_NEG_Z,
  FACE_POS_X,
  FACE_POS_Y,
  FACE_POS_Z,
  RIBBON_COLOR_AMBER,
  RIBBON_COLOR_CYAN,
  RIBBON_COLOR_EMERALD,
  RIBBON_COLOR_PERIWINKLE,
  RIBBON_INSTANCE_FLOATS,
  RIBBON_KIND_ARROW_NEG_X,
  RIBBON_KIND_ARROW_NEG_Y,
  RIBBON_KIND_ARROW_NEG_Z,
  RIBBON_KIND_ARROW_POS_X,
  RIBBON_KIND_ARROW_POS_Y,
  RIBBON_KIND_ARROW_POS_Z,
  RIBBON_KIND_BOX,
  SOLID_INSTANCE_FLOATS,
  type Vec3,
} from '../../render/primitives';
import {
  FLOW_RIBBON_VERTEX_FLOATS,
  type FlowRibbonColor,
} from '../../render/ribbons';
import {
  FRAME_XZ_AXES,
  sheetFrameWorldAabb,
  type SheetFrame3D,
} from '../../render/sheetFrame';
import {
  SHEET_BASIS_FLOATS,
  SHEET_HL_ACTIVE,
  SHEET_HL_BF16_GOLD,
  SHEET_HL_DIMMED,
  SHEET_HL_NORMAL,
  SHEET_HL_OPERAND_A,
  SHEET_HL_OPERAND_B,
  SHEET_HL_PATHWAY,
  SHEET_INSTANCE_FLOATS,
  SHEET_KIND_CAUSAL_SCORES,
  SHEET_KIND_CAUSAL_SOFTMAX,
  SHEET_KIND_GHOST_RAIL,
  SHEET_KIND_STANDARD,
  SHEET_REVEAL_COL_MAJOR,
  SHEET_REVEAL_FLOATS,
  SHEET_REVEAL_NONE,
  SHEET_REVEAL_ROW_MAJOR,
  SHEET_REVEAL_UNCOMPUTED,
  SHEET_ROLE_ACTIVATION,
  SHEET_ROLE_KV_K,
  SHEET_ROLE_KV_V,
  SHEET_ROLE_NEUTRAL,
  SHEET_ROLE_NORM,
  SHEET_ROLE_RESIDUAL,
  SHEET_ROLE_SCORES,
  SHEET_ROLE_SOFTMAX,
  SHEET_ROLE_WEIGHT,
} from '../../render/sheets';
import {
  createRg32fAtlas,
  type AtlasSlice,
  type Rg32fAtlasWriter,
  type Rg32fValueAtlas,
  type TexRect,
} from '../../scene/atlasPacker';
import {
  computeSheetCellWorldPos,
  type ActiveSheetCellGrid,
  type CellPopoverSpec,
} from '../../shared/overlayLayout';
import type { SigmaStreamBranch } from '../types';
import {
  getSigmaViewDescriptor,
  SIGMA_A77_QUARANTINE_PLAQUE,
  SIGMA_DUAL_SCALE_DISCLOSURE,
  SIGMA_LIGHT_EDITORIAL_BG,
  SIGMA_MAX_TOTAL_ATLAS_BYTES,
  SIGMA_MODE_D_PAPER_ONLY_PLAQUE,
  SIGMA_NO_ADALN_PLAQUE,
  SIGMA_PIECEWISE_LINEAR_PLAQUE,
  SIGMA_RG32F_BYTES_PER_TEXEL,
  SIGMA_RMS_PROJECTED_RADIUS_LABEL,
  SIGMA_STABILIZATION_NEVER_BADGE,
  SIGMA_STEERING_CONE_LABEL,
  SIGMA_ZERO_S2_RENORM_PLAQUE,
  type SigmaAtlasLayoutAudit,
  type SigmaAtlasRegionBox,
  type SigmaCameraPreset,
  type SigmaPickBoxMeta,
  type SigmaPickEncodeInput,
  type SigmaPickIdentity,
  type SigmaPickMetric,
  type SigmaPickRole,
  type SigmaSceneValidationOptions,
  type SigmaSceneValidationResult,
  type SigmaSheetMaskAuditEntry,
  type SigmaSpatial3DViewId,
  type SigmaSpatialScene,
  type SigmaTranslucentFlowMesh,
} from './types';

// Re-export frozen shared pass & Sigma editorial plaque constants for scene builders.
export {
  CELL_ACTIVATION_GREEN,
  CELL_EMBED_SLATE,
  CELL_MOE_AMBER,
  CELL_NEUTRAL,
  CELL_SSM_CYAN,
  CELL_WEIGHT_BLUE,
  LINE_STYLE_ACTIVE,
  LINE_STYLE_BF16_GOLD,
  LINE_STYLE_GUIDE,
  LINE_STYLE_NEUTRAL,
  RIBBON_COLOR_AMBER,
  RIBBON_COLOR_CYAN,
  RIBBON_COLOR_EMERALD,
  RIBBON_COLOR_PERIWINKLE,
  RIBBON_KIND_ARROW_NEG_X,
  RIBBON_KIND_ARROW_NEG_Y,
  RIBBON_KIND_ARROW_NEG_Z,
  RIBBON_KIND_ARROW_POS_X,
  RIBBON_KIND_ARROW_POS_Y,
  RIBBON_KIND_ARROW_POS_Z,
  RIBBON_KIND_BOX,
  SHEET_HL_ACTIVE,
  SHEET_HL_BF16_GOLD,
  SHEET_HL_DIMMED,
  SHEET_HL_NORMAL,
  SHEET_HL_OPERAND_A,
  SHEET_HL_OPERAND_B,
  SHEET_HL_PATHWAY,
  SHEET_KIND_CAUSAL_SCORES,
  SHEET_KIND_CAUSAL_SOFTMAX,
  SHEET_KIND_GHOST_RAIL,
  SHEET_KIND_STANDARD,
  SHEET_REVEAL_COL_MAJOR,
  SHEET_REVEAL_NONE,
  SHEET_REVEAL_ROW_MAJOR,
  SHEET_REVEAL_UNCOMPUTED,
  SHEET_ROLE_ACTIVATION,
  SHEET_ROLE_KV_K,
  SHEET_ROLE_KV_V,
  SHEET_ROLE_NEUTRAL,
  SHEET_ROLE_NORM,
  SHEET_ROLE_RESIDUAL,
  SHEET_ROLE_SCORES,
  SHEET_ROLE_SOFTMAX,
  SHEET_ROLE_WEIGHT,
  SIGMA_A77_QUARANTINE_PLAQUE,
  SIGMA_DUAL_SCALE_DISCLOSURE,
  SIGMA_LIGHT_EDITORIAL_BG,
  SIGMA_MODE_D_PAPER_ONLY_PLAQUE,
  SIGMA_NO_ADALN_PLAQUE,
  SIGMA_PIECEWISE_LINEAR_PLAQUE,
  SIGMA_RMS_PROJECTED_RADIUS_LABEL,
  SIGMA_STABILIZATION_NEVER_BADGE,
  SIGMA_STEERING_CONE_LABEL,
  SIGMA_ZERO_S2_RENORM_PLAQUE,
};

// ============================================================================
// 1. LIGHT EDITORIAL COLOR PALETTE (`#F7F8FA` DRAFTING-TABLE AESTHETIC)
// ============================================================================

/** Canonical hex codes for Sigma's muted light editorial palette (`#F7F8FA` canvas). */
export const SIGMA_COLOR_HEX = Object.freeze({
  draftingPaper: '#F7F8FA',
  stream1Cobalt: '#2B5B84',
  stream2Oxide: '#C24135',
  emeraldSelfCond: '#1F8A65',
  violetQuarantine: '#6E4FA3',
  ochreWeir: '#C67D1E',
  slateInk: '#2D3748',
  softGridShell: '#CBD5E1',
  tealPrunedLive: '#0F766E',
  crimsonFault: '#B91C1C',
  otherMassSlate: '#94A3B8',
} as const);

function rgbColor(r255: number, g255: number, b255: number, a: number): FlowRibbonColor {
  return Object.freeze({
    r: r255 / 255,
    g: g255 / 255,
    b: b255 / 255,
    a,
    borderAlpha: 0,
  });
}

/**
 * Clean, muted scientific editorial RGBA constants (`FlowRibbonColor`, `borderAlpha = 0`)
 * calibrated for high figure-ground contrast on Sigma's `#F7F8FA` drafting-table canvas.
 */
export const SIGMA_COLORS = Object.freeze({
  /** Stream-1 clean causal AR path (`#2B5B84`). */
  stream1Cobalt: rgbColor(0x2b, 0x5b, 0x84, 0.84),
  /** Stream-2 continuous diffusion path & active steering vector (`#C24135`). */
  stream2Oxide: rgbColor(0xc2, 0x41, 0x35, 0.84),
  /** Unsteered self-conditioning `e_fb <- e_c` siphon & expectation hull (`#1F8A65`). */
  emeraldSelfCond: rgbColor(0x1f, 0x8a, 0x65, 0.82),
  /** Detachable unconditional CFG `U` quarantine lane (`#6E4FA3`). */
  violetQuarantine: rgbColor(0x6e, 0x4f, 0xa3, 0.8),
  /** Layer-0 `FP32 -> BF16` cast weir & Mode C Pending Bonus Shuttle (`#C67D1E`). */
  ochreWeir: rgbColor(0xc6, 0x7d, 0x1e, 0.84),
  /** Primary editorial drafting ink (`#2D3748`). */
  slateInk: rgbColor(0x2d, 0x37, 0x48, 0.88),
  /** Soft architectural grid & translucent reference shell (`#CBD5E1`). */
  softGridShell: rgbColor(0xcb, 0xd5, 0xe1, 0.28),
  /** Layer-`N_L` Pruned Cap live Ops 1-3 (`#0F766E`). */
  tealPrunedLive: rgbColor(0x0f, 0x76, 0x6e, 0.84),
  /** Muted crimson fault / ablation corruption indicator (`#B91C1C`). */
  crimsonFault: rgbColor(0xb9, 0x1c, 0x1c, 0.86),
  /** Translucent ambient `R^16` outer zone shell (`#CBD5E1` @ 0.14 alpha). */
  ambientShell: rgbColor(0xcb, 0xd5, 0xe1, 0.14),
  /** Translucent unit-sphere `S^15` shell (`#2B5B84` @ 0.16 alpha). */
  unitSphereShell: rgbColor(0x2b, 0x5b, 0x84, 0.16),
  /** Translucent expectation hull `B^16` shell (`#1F8A65` @ 0.18 alpha). */
  expectationBallShell: rgbColor(0x1f, 0x8a, 0x65, 0.18),
  /** Translucent Reachable Affine Steering Cone (`#C24135` @ 0.24 alpha). */
  steeringConeFill: rgbColor(0xc2, 0x41, 0x35, 0.24),
  /** Translucent bounded UI `(w, tau)` slider wedge (`#C67D1E` @ 0.30 alpha). */
  steeringBoundedFill: rgbColor(0xc6, 0x7d, 0x1e, 0.3),
  /** Mass-conserving `Other` braid ribbon (`#94A3B8` @ 0.56 alpha). */
  otherMassSlate: rgbColor(0x94, 0xa3, 0xb8, 0.56),
  /** Pruned dead Ops 4-10 ghostly fill (`#CBD5E1` @ 0.36 alpha). */
  prunedDeadSlate: rgbColor(0xcb, 0xd5, 0xe1, 0.36),
  /** Light editorial canvas paper tone (`#F7F8FA`). */
  draftingPaper: rgbColor(0xf7, 0xf8, 0xfa, 1.0),
});

/** Return an immutable copy of a `FlowRibbonColor` with updated opacity. */
export function withSigmaAlpha(
  color: FlowRibbonColor,
  alpha: number,
  borderAlpha = 0,
): FlowRibbonColor {
  const safeAlpha = Number.isFinite(alpha) ? Math.max(0, Math.min(1, alpha)) : color.a;
  const safeBorder = Number.isFinite(borderAlpha) ? Math.max(0, Math.min(1, borderAlpha)) : 0;
  return Object.freeze({
    r: color.r,
    g: color.g,
    b: color.b,
    a: safeAlpha,
    borderAlpha: safeBorder,
  });
}

// ============================================================================
// 2. CLEAN STRING GUARD & NUMERIC FORMATTING (ZERO `Infinity`/`∞`/`NaN`/`undefined`)
// ============================================================================

const FORBIDDEN_INFINITY_RE = /Infinity/i;
const FORBIDDEN_NAN_RE = /\bNaN\b/;
const FORBIDDEN_UNDEFINED_RE = /\bundefined\b/;

/**
 * Inspect `text` for forbidden UI / scene strings (`Infinity`, `∞`, `NaN`, `undefined`)
 * matching `tests/e2e/helpers.ts:223-239`. Returns the first offending token label or `null`.
 */
export function findForbiddenSigmaString(text: string): string | null {
  if (FORBIDDEN_INFINITY_RE.test(text)) return 'Infinity';
  if (text.includes('∞')) return '∞';
  if (FORBIDDEN_NAN_RE.test(text)) return 'NaN';
  if (FORBIDDEN_UNDEFINED_RE.test(text)) return 'undefined';
  return null;
}

/** Format a finite decimal without ever emitting `Infinity`, `∞`, `NaN`, or `undefined`. */
export function formatSigmaFixed(
  val: number,
  digits = 3,
  nonFiniteFallback = '0-norm / indeterminate',
): string {
  if (!Number.isFinite(val)) return nonFiniteFallback;
  const safeDigits = Math.max(0, Math.min(8, Math.trunc(digits)));
  const clean = Math.abs(val) < 0.5 * Math.pow(10, -safeDigits) ? 0 : val;
  return clean.toFixed(safeDigits);
}

/** Format a signed finite decimal (`+0.123` / `-0.123`) with zero forbidden tokens. */
export function formatSigmaSigned(
  val: number,
  digits = 3,
  nonFiniteFallback = '0-norm / indeterminate',
): string {
  if (!Number.isFinite(val)) return nonFiniteFallback;
  const safeDigits = Math.max(0, Math.min(8, Math.trunc(digits)));
  const clean = Math.abs(val) < 0.5 * Math.pow(10, -safeDigits) ? 0 : val;
  const sign = clean < 0 ? '-' : '+';
  return `${sign}${Math.abs(clean).toFixed(safeDigits)}`;
}

/** Format a cell scalar for Sigma tooltips/popovers (`MASKED` for masked cells — never `∞`). */
export function formatSigmaCellValue(
  val: number,
  format: 'signed' | 'prob' = 'signed',
  isMasked = false,
): string {
  if (isMasked) return 'MASKED';
  if (!Number.isFinite(val)) return '0-norm / indeterminate';
  if (format === 'prob') {
    return formatSigmaFixed(val, 4, 'MASKED');
  }
  return formatSigmaSigned(val, 4, 'MASKED');
}

// ============================================================================
// 3. CAUSAL-MASK HARD GUARD ERROR (`src/render/sheets.ts:347-361`)
// ============================================================================

/**
 * Hard guard error thrown whenever any `SHEET_KIND_CAUSAL_SCORES` (`1`) or
 * `SHEET_KIND_CAUSAL_SOFTMAX` (`2`) sheet is emitted without a valid positive
 * `TexRect` AND a registered `RG32F` atlas region containing strictly binary
 * `G in {0.0, 1.0}` mask texels, preventing the silent geometric `cellCol > cellRow`
 * fallback in `src/render/sheets.ts:347-361`.
 */
export class SigmaCausalMaskError extends Error {
  readonly code = 'SIGMA_MISSING_LIVE_RG32F_MASK' as const;
  readonly sheetKind: number;
  readonly regionId: string;

  constructor(sheetKind: number, message: string, regionId = '') {
    super(message);
    this.name = 'SigmaCausalMaskError';
    this.sheetKind = sheetKind;
    this.regionId = regionId;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

// ============================================================================
// 4. RG32F ATLAS PACKER, LAYOUT AUDITOR & DUAL-HASH CONTENT KEY
// ============================================================================

/** Extended atlas slice carrying its registered `regionId` and integer footprint. */
export interface SigmaAtlasSlice extends AtlasSlice {
  readonly regionId: string;
  readonly x0: number;
  readonly y0: number;
  readonly cols: number;
  readonly rows: number;
  readonly isMaskedSheet: boolean;
}

/** Optional metadata passed to `SigmaAtlasPacker.writeScalarGrid` / `packScalarGrid`. */
export interface SigmaAtlasWriteOptions {
  readonly minFloor?: number;
  readonly fixedScale?: number;
  readonly isMaskedSheet?: boolean;
  readonly layerIndex?: number;
  readonly slotIndex?: number;
}

function rotl32(x: number, bits: number): number {
  return ((x << bits) | (x >>> (32 - bits))) >>> 0;
}

function fmix32(h: number): number {
  let x = h >>> 0;
  x ^= x >>> 16;
  x = Math.imul(x, 0x85ebca6b) >>> 0;
  x ^= x >>> 13;
  x = Math.imul(x, 0xc2b2ae35) >>> 0;
  x ^= x >>> 16;
  return x >>> 0;
}

function toHex8(n: number): string {
  return (n >>> 0).toString(16).padStart(8, '0');
}

/**
 * Deterministic dual 64-bit (128-bit total: 64-bit FNV-1a pair + 64-bit Murmur3-style pair)
 * content hash over `atlas.width`, `atlas.height`, and the raw `Uint32Array` bit-pattern view
 * of `atlas.data` for zero-false-positive WebGL2 `RG32F` texture upload deduplication.
 */
export function computeSigmaAtlasContentKey(atlas: Rg32fValueAtlas): string {
  const width = atlas.width >>> 0;
  const height = atlas.height >>> 0;
  const data = atlas.data;

  // Obtain zero-copy Uint32Array over raw IEEE-754 Float32 bits (fallback copy only if unaligned).
  const words =
    data.byteOffset % 4 === 0
      ? new Uint32Array(data.buffer, data.byteOffset, data.length)
      : new Uint32Array(data.slice().buffer);

  // Dual 64-bit state: (fnvA, fnvB) = 64-bit FNV-1a pair; (murA, murB) = 64-bit Murmur3 pair.
  let fnvA = 0x811c9dc5 >>> 0;
  let fnvB = 0x9e3779b9 >>> 0;
  let murA = 0x243f6a88 >>> 0;
  let murB = 0x85a308d3 >>> 0;

  const mixWord = (w: number, index: number): void => {
    const word = w >>> 0;
    // FNV-1a lane A (16-bit folded steps for strong avalanche across float mantissa/exponent)
    fnvA = Math.imul(fnvA ^ (word & 0xffff), 0x01000193) >>> 0;
    fnvA = Math.imul(fnvA ^ (word >>> 16), 0x01000193) >>> 0;

    // FNV-1a lane B (position-keyed to prevent permutation collisions)
    fnvB = Math.imul(fnvB ^ word ^ Math.imul(index + 1, 0x9e3779b1), 0x01000193) >>> 0;
    fnvB = rotl32(fnvB, 7);

    // Murmur3-style lane A
    let k1 = Math.imul(word, 0xcc9e2d51) >>> 0;
    k1 = rotl32(k1, 15);
    k1 = Math.imul(k1, 0x1b873593) >>> 0;
    murA ^= k1;
    murA = rotl32(murA, 13);
    murA = (Math.imul(murA, 5) + 0xe6546b64) >>> 0;

    // Murmur3-style lane B (independent constants + cross-word index mix)
    let k2 = Math.imul(word ^ ((index * 0x27d4eb2d) >>> 0), 0x239b961b) >>> 0;
    k2 = rotl32(k2, 17);
    k2 = Math.imul(k2, 0xab0e9789) >>> 0;
    murB ^= k2;
    murB = rotl32(murB, 15);
    murB = (Math.imul(murB, 5) + 0x561ccd1b) >>> 0;
  };

  // Domain-separate dimensions and element count before scanning texel words.
  mixWord(width, 0);
  mixWord(height, 1);
  mixWord(words.length >>> 0, 2);

  for (let i = 0; i < words.length; i += 1) {
    mixWord(words[i]!, i + 3);
  }

  // Cross-couple and apply Murmur3 fmix32 finalizer to all 4 32-bit limbs.
  const lenTag = (words.length ^ (width << 16) ^ height) >>> 0;
  const f1 = fmix32(fnvA ^ lenTag);
  const f2 = fmix32(fnvB ^ f1);
  const m1 = fmix32(murA ^ lenTag);
  const m2 = fmix32(murB ^ m1);

  return `sigma-rg32f:${width}x${height}:${toHex8(f1)}${toHex8(f2)}-${toHex8(m1)}${toHex8(m2)}`;
}

function isStrictBinaryMaskChannel(g: number): boolean {
  return g === 0.0 || g === 1.0;
}

/**
 * Exhaustive `RG32F` atlas layout, bounds, texel-overlap & binary `G`-channel auditor.
 * Scans every allocated region and every texel in `atlas.data` to verify:
 *   - `overlapCount === 0` (exact count of texels covered by `>= 2` regions),
 *   - `outOfBoundsCount === 0` (exact count of region texels outside `[0, width) x [0, height)`),
 *   - `invalidMaskChannelCount === 0` (strict `G === 0.0 || G === 1.0` across all texels).
 */
export function auditSigmaAtlasLayout(
  atlas: Rg32fValueAtlas,
  regions: readonly SigmaAtlasRegionBox[],
): SigmaAtlasLayoutAudit {
  const width = Number.isInteger(atlas.width) && atlas.width > 0 ? atlas.width : 0;
  const height = Number.isInteger(atlas.height) && atlas.height > 0 ? atlas.height : 0;
  const texelCount = width * height;
  const byteLength = atlas.data.byteLength;

  const coverage = new Uint16Array(texelCount);
  let outOfBoundsCount = 0;
  const outOfBoundsRegionIds: string[] = [];
  const overlapPairs: (readonly [string, string])[] = [];

  for (let i = 0; i < regions.length; i += 1) {
    const r = regions[i]!;
    const validDims =
      Number.isInteger(r.x0) &&
      Number.isInteger(r.y0) &&
      Number.isInteger(r.cols) &&
      Number.isInteger(r.rows) &&
      r.cols > 0 &&
      r.rows > 0;

    if (!validDims) {
      outOfBoundsCount += 1;
      outOfBoundsRegionIds.push(r.id);
      continue;
    }

    const rEndX = r.x0 + r.cols;
    const rEndY = r.y0 + r.rows;
    const clampedX0 = Math.max(0, Math.min(width, r.x0));
    const clampedY0 = Math.max(0, Math.min(height, r.y0));
    const clampedX1 = Math.max(0, Math.min(width, rEndX));
    const clampedY1 = Math.max(0, Math.min(height, rEndY));

    const totalArea = r.cols * r.rows;
    const inBoundsArea = Math.max(0, clampedX1 - clampedX0) * Math.max(0, clampedY1 - clampedY0);
    const oobTexels = totalArea - inBoundsArea;
    if (oobTexels > 0) {
      outOfBoundsCount += oobTexels;
      outOfBoundsRegionIds.push(r.id);
    }

    for (let y = clampedY0; y < clampedY1; y += 1) {
      const rowOffset = y * width;
      for (let x = clampedX0; x < clampedX1; x += 1) {
        const idx = rowOffset + x;
        if (coverage[idx]! < 0xffff) {
          coverage[idx] = coverage[idx]! + 1;
        }
      }
    }

    for (let j = i + 1; j < regions.length; j += 1) {
      const other = regions[j]!;
      if (other.cols <= 0 || other.rows <= 0) continue;
      const separated =
        rEndX <= other.x0 ||
        other.x0 + other.cols <= r.x0 ||
        rEndY <= other.y0 ||
        other.y0 + other.rows <= r.y0;
      if (!separated) {
        overlapPairs.push(Object.freeze([r.id, other.id] as const));
      }
    }
  }

  let occupiedTexels = 0;
  let overlapCount = 0;
  for (let i = 0; i < texelCount; i += 1) {
    const c = coverage[i]!;
    if (c >= 1) occupiedTexels += 1;
    if (c >= 2) overlapCount += 1;
  }

  let invalidMaskChannelCount = 0;
  const expectedFloats = texelCount * 2;
  const scanTexels = Math.min(texelCount, Math.floor(atlas.data.length / 2));
  for (let i = 0; i < scanTexels; i += 1) {
    const g = atlas.data[i * 2 + 1]!;
    if (!isStrictBinaryMaskChannel(g)) {
      invalidMaskChannelCount += 1;
    }
  }
  if (atlas.data.length !== expectedFloats) {
    invalidMaskChannelCount += Math.abs(texelCount - scanTexels);
  }

  return Object.freeze({
    width,
    height,
    byteLength,
    texelCount,
    occupiedTexels,
    utilization: texelCount > 0 ? occupiedTexels / texelCount : 0,
    overlapCount,
    outOfBoundsCount,
    invalidMaskChannelCount,
    regions: Object.freeze([...regions]),
    ...(overlapPairs.length > 0 ? { overlapPairs: Object.freeze(overlapPairs) } : {}),
    ...(outOfBoundsRegionIds.length > 0
      ? { outOfBoundsRegionIds: Object.freeze(outOfBoundsRegionIds) }
      : {}),
  });
}

function rectsOverlap(
  ax0: number,
  ay0: number,
  acols: number,
  arows: number,
  bx0: number,
  by0: number,
  bcols: number,
  brows: number,
): boolean {
  return !(
    ax0 + acols <= bx0 ||
    bx0 + bcols <= ax0 ||
    ay0 + arows <= by0 ||
    by0 + brows <= ay0
  );
}

/**
 * Deterministic `RG32F` atlas allocator and writer wrapping `createRg32fAtlas(width, height)`
 * for Sigma's fixed `128x128` (`131,072 B`) and `128x64` (`65,536 B`) per-view atlases.
 */
export class SigmaAtlasPacker {
  private readonly writer: Rg32fAtlasWriter;
  readonly expectedBudgetBytes: number;
  private readonly regions: SigmaAtlasRegionBox[] = [];
  private readonly regionById = new Map<string, SigmaAtlasRegionBox>();
  private cursorX = 0;
  private cursorY = 0;
  private shelfHeight = 0;

  constructor(
    readonly width: number,
    readonly height: number,
    expectedBudgetBytes?: number,
  ) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
      throw new RangeError(
        `Invalid Sigma RG32F atlas dimensions ${width}x${height}: expected positive integers.`,
      );
    }
    const byteLength = width * height * SIGMA_RG32F_BYTES_PER_TEXEL;
    const budget = expectedBudgetBytes ?? byteLength;
    if (byteLength > budget || byteLength > SIGMA_MAX_TOTAL_ATLAS_BYTES) {
      throw new RangeError(
        `Sigma RG32F atlas ${width}x${height} (${byteLength} B) exceeds budget (${Math.min(budget, SIGMA_MAX_TOTAL_ATLAS_BYTES)} B).`,
      );
    }
    this.expectedBudgetBytes = budget;
    this.writer = createRg32fAtlas(width, height);
  }

  /** Construct an atlas packer sized strictly to the frozen `SigmaViewDescriptor` budget. */
  static forView(viewId: SigmaSpatial3DViewId): SigmaAtlasPacker {
    const desc = getSigmaViewDescriptor(viewId);
    return new SigmaAtlasPacker(desc.atlasWidth, desc.atlasHeight, desc.atlasBudgetBytes);
  }

  /** Direct read-only access to the underlying packed `Rg32fValueAtlas`. */
  getAtlas(): Rg32fValueAtlas {
    return {
      width: this.writer.width,
      height: this.writer.height,
      data: this.writer.data,
    };
  }

  /** Look up a previously registered atlas region by `regionId`. */
  getRegion(regionId: string): SigmaAtlasRegionBox | undefined {
    return this.regionById.get(regionId);
  }

  /** Compute the exact normalized `TexRect` for a registered `SigmaAtlasRegionBox`. */
  getRegionTexRect(region: SigmaAtlasRegionBox): TexRect {
    return this.writer.makeRect(region.x0, region.y0, region.cols, region.rows);
  }

  /**
   * Write a row-major `[rows, cols]` scalar grid at explicit integer atlas coordinates `(x0, y0)`.
   *
   * Channel contract (`RG32F`):
   *   - `R = value` (or `0.0` when masked / non-finite),
   *   - `G = 0.0` when visible & finite, `G = 1.0` when masked (`maskBits[i] === 0`) or non-finite.
   */
  writeScalarGrid(
    regionId: string,
    x0: number,
    y0: number,
    cols: number,
    rows: number,
    values: ArrayLike<number>,
    maskBits?: ArrayLike<number> | null,
    mode: 0 | 1 = 0,
    options: SigmaAtlasWriteOptions = {},
  ): SigmaAtlasSlice {
    const trimmedId = regionId.trim();
    if (trimmedId.length === 0) {
      throw new RangeError('SigmaAtlasPacker.writeScalarGrid requires a non-empty regionId.');
    }
    if (this.regionById.has(trimmedId)) {
      throw new RangeError(`Duplicate Sigma atlas regionId '${trimmedId}'.`);
    }
    if (
      !Number.isInteger(x0) ||
      !Number.isInteger(y0) ||
      !Number.isInteger(cols) ||
      !Number.isInteger(rows) ||
      cols <= 0 ||
      rows <= 0 ||
      x0 < 0 ||
      y0 < 0 ||
      x0 + cols > this.width ||
      y0 + rows > this.height
    ) {
      throw new RangeError(
        `Atlas region '${trimmedId}' (${x0},${y0} ${cols}x${rows}) is out of bounds for ${this.width}x${this.height} atlas.`,
      );
    }

    for (let i = 0; i < this.regions.length; i += 1) {
      const existing = this.regions[i]!;
      if (rectsOverlap(x0, y0, cols, rows, existing.x0, existing.y0, existing.cols, existing.rows)) {
        throw new RangeError(
          `Atlas region '${trimmedId}' (${x0},${y0} ${cols}x${rows}) overlaps existing region '${existing.id}' (${existing.x0},${existing.y0} ${existing.cols}x${existing.rows}).`,
        );
      }
    }

    const minFloor = options.minFloor ?? 0.25;
    let maxAbs = minFloor;
    const hasMask = maskBits !== undefined && maskBits !== null;

    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        const idx = r * cols + c;
        const val = idx < values.length ? values[idx]! : 0;
        const forceMasked = hasMask
          ? idx < maskBits.length
            ? maskBits[idx]! === 0
            : true
          : false;

        this.writer.setTexel(x0 + c, y0 + r, val, forceMasked);

        if (!forceMasked && Number.isFinite(val)) {
          const mag = Math.abs(val);
          if (mag > maxAbs) {
            maxAbs = mag;
          }
        }
      }
    }

    const region: SigmaAtlasRegionBox = Object.freeze({
      id: trimmedId,
      x0,
      y0,
      cols,
      rows,
      mode,
      isMaskedSheet: options.isMaskedSheet ?? hasMask,
      ...(options.layerIndex !== undefined ? { layerIndex: options.layerIndex } : {}),
      ...(options.slotIndex !== undefined ? { slotIndex: options.slotIndex } : {}),
    });

    this.regions.push(region);
    this.regionById.set(trimmedId, region);

    const scale =
      options.fixedScale !== undefined && Number.isFinite(options.fixedScale) && options.fixedScale > 0
        ? options.fixedScale
        : mode === 1
          ? 1.0
          : 1.0 / maxAbs;

    return Object.freeze({
      regionId: trimmedId,
      x0,
      y0,
      cols,
      rows,
      isMaskedSheet: region.isMaskedSheet,
      rect: this.writer.makeRect(x0, y0, cols, rows),
      scale,
      mode,
    });
  }

  /**
   * Automatic deterministic shelf-packing wrapper over `writeScalarGrid(...)`, skipping over
   * any previously placed manual or shelf regions without overlap.
   */
  packScalarGrid(
    regionId: string,
    cols: number,
    rows: number,
    values: ArrayLike<number>,
    maskBits?: ArrayLike<number> | null,
    mode: 0 | 1 = 0,
    options: SigmaAtlasWriteOptions = {},
  ): SigmaAtlasSlice {
    if (!Number.isInteger(cols) || !Number.isInteger(rows) || cols <= 0 || rows <= 0) {
      throw new RangeError(`Invalid atlas slice '${regionId}' dims ${cols}x${rows}.`);
    }
    if (cols > this.width || rows > this.height) {
      throw new RangeError(
        `Atlas slice '${regionId}' (${cols}x${rows}) exceeds ${this.width}x${this.height} atlas.`,
      );
    }

    const fitsAt = (x: number, y: number): boolean => {
      if (x + cols > this.width || y + rows > this.height) return false;
      for (let i = 0; i < this.regions.length; i += 1) {
        const reg = this.regions[i]!;
        if (rectsOverlap(x, y, cols, rows, reg.x0, reg.y0, reg.cols, reg.rows)) {
          return false;
        }
      }
      return true;
    };

    // Fast path: advance shelf cursor; fall back to deterministic top-to-bottom scan if manual regions intervened.
    let placeX = -1;
    let placeY = -1;
    if (this.cursorX + cols > this.width) {
      this.cursorX = 0;
      this.cursorY += this.shelfHeight;
      this.shelfHeight = 0;
    }
    if (fitsAt(this.cursorX, this.cursorY)) {
      placeX = this.cursorX;
      placeY = this.cursorY;
      this.cursorX += cols;
      if (rows > this.shelfHeight) {
        this.shelfHeight = rows;
      }
    } else {
      outer: for (let y = 0; y <= this.height - rows; y += 1) {
        for (let x = 0; x <= this.width - cols; x += 1) {
          if (fitsAt(x, y)) {
            placeX = x;
            placeY = y;
            break outer;
          }
        }
      }
    }

    if (placeX < 0 || placeY < 0) {
      throw new RangeError(
        `Sigma atlas overflow packing '${regionId}' (${cols}x${rows}) into ${this.width}x${this.height} atlas.`,
      );
    }

    return this.writeScalarGrid(regionId, placeX, placeY, cols, rows, values, maskBits, mode, options);
  }

  /**
   * Verify that `regionId` is registered and every texel in its footprint carries finite `R`
   * and strictly binary `G === 0.0 || G === 1.0`. Returns `null` when valid, or an error string.
   */
  verifyRegionBinaryMask(regionId: string, expectedRect?: TexRect): string | null {
    const region = this.regionById.get(regionId);
    if (region === undefined) {
      return `atlas region '${regionId}' is not registered`;
    }
    if (expectedRect !== undefined) {
      const actual = this.getRegionTexRect(region);
      for (let i = 0; i < 4; i += 1) {
        if (Math.abs(actual[i]! - expectedRect[i]!) > 1e-5) {
          return `TexRect [${expectedRect.join(', ')}] does not match registered region '${regionId}' [${actual.join(', ')}]`;
        }
      }
    }
    const data = this.writer.data;
    const width = this.writer.width;
    for (let y = region.y0; y < region.y0 + region.rows; y += 1) {
      for (let x = region.x0; x < region.x0 + region.cols; x += 1) {
        const idx = (y * width + x) * 2;
        const rVal = data[idx]!;
        const gVal = data[idx + 1]!;
        if (!Number.isFinite(rVal)) {
          return `region '${regionId}' has non-finite R value at texel (${x},${y})`;
        }
        if (!isStrictBinaryMaskChannel(gVal)) {
          return `region '${regionId}' has non-binary G mask value ${String(gVal)} at texel (${x},${y})`;
        }
      }
    }
    return null;
  }

  /**
   * Run exhaustive layout verification on this atlas: checks 0 overlaps, 0 out-of-bounds
   * texels, 0 non-binary `G` texels, and `byteLength <= expectedBudgetBytes`.
   */
  auditLayout(): SigmaAtlasLayoutAudit {
    const atlas = this.getAtlas();
    const audit = auditSigmaAtlasLayout(atlas, this.regions);
    if (audit.byteLength > this.expectedBudgetBytes) {
      throw new RangeError(
        `Sigma RG32F atlas byteLength (${audit.byteLength} B) exceeds expectedBudgetBytes (${this.expectedBudgetBytes} B).`,
      );
    }
    return audit;
  }

  /** Finalize the packed atlas, its audit report, and its dual-hash GPU upload dedup key. */
  build(): {
    readonly atlas: Rg32fValueAtlas;
    readonly atlasAudit: SigmaAtlasLayoutAudit;
    readonly atlasContentKey: string;
  } {
    const atlas = this.getAtlas();
    const atlasAudit = this.auditLayout();
    const atlasContentKey = computeSigmaAtlasContentKey(atlas);
    return {
      atlas,
      atlasAudit,
      atlasContentKey,
    };
  }
}

// ============================================================================
// 5. PASS 4: `SigmaSheetBufferBuilder` WITH HARD `SigmaCausalMaskError` GUARD
// ============================================================================

interface SigmaSheetPushBaseParams {
  readonly gridCols: number;
  readonly gridRows: number;
  readonly sheetKind?: number;
  readonly role?: number;
  readonly fp8?: number;
  readonly highlight?: number;
  readonly seed?: number;
  readonly slice?: SigmaAtlasSlice | AtlasSlice | null;
  readonly texRect?: TexRect;
  readonly regionId?: string;
  readonly valueScale?: number;
  readonly flagMode?: 0 | 1;
  readonly revealMode?: number;
  readonly revealColFrontier?: number;
  readonly revealRowFrontier?: number;
  readonly revealPulsePhase?: number;
  /** Optional override atlas packer for causal-mask verification if not supplied in constructor. */
  readonly atlasPacker?: SigmaAtlasPacker;
}

export type SigmaSheetPushParams =
  | (SigmaSheetPushBaseParams & {
      readonly cx: number;
      readonly cy: number;
      readonly cz: number;
      readonly ex: number;
      readonly ey: number;
      readonly ez: number;
      readonly frame?: SheetFrame3D;
    })
  | (SigmaSheetPushBaseParams & {
      readonly frame: SheetFrame3D;
      readonly cx?: number;
      readonly cy?: number;
      readonly cz?: number;
      readonly ex?: number;
      readonly ey?: number;
      readonly ez?: number;
    });

function isValidLiveTexRect(rect: TexRect): boolean {
  const [u0, v0, uW, vH] = rect;
  return (
    Number.isFinite(u0) &&
    Number.isFinite(v0) &&
    Number.isFinite(uW) &&
    Number.isFinite(vH) &&
    u0 >= 0 &&
    v0 >= 0 &&
    uW > 0 &&
    vH > 0 &&
    u0 + uW <= 1.0 + 1e-5 &&
    v0 + vH <= 1.0 + 1e-5
  );
}

function isSigmaAtlasSlice(slice: SigmaAtlasSlice | AtlasSlice): slice is SigmaAtlasSlice {
  return 'regionId' in slice && typeof slice.regionId === 'string';
}

/**
 * Exact 20-float (`SHEET_INSTANCE_FLOATS`) + 6-float (`SHEET_BASIS_FLOATS`) +
 * 4-float (`SHEET_REVEAL_FLOATS`) builder for frozen `SheetsPass` with HARD causal-mask guard:
 *
 * Whenever `sheetKind === SHEET_KIND_CAUSAL_SCORES` (1) or `SHEET_KIND_CAUSAL_SOFTMAX` (2),
 * `push()` IMMEDIATELY throws `SigmaCausalMaskError` unless `texRect[2] > 0 && texRect[3] > 0`
 * AND `regionId` resolves to a registered atlas region whose live `RG32F` texels satisfy
 * strictly binary `G in {0.0, 1.0}`.
 */
export class SigmaSheetBufferBuilder {
  private readonly inst: number[] = [];
  private readonly basis: number[] = [];
  private readonly reveal: number[] = [];
  private readonly auditMeta: SigmaSheetMaskAuditEntry[] = [];
  private _count = 0;

  constructor(private readonly atlasPacker?: SigmaAtlasPacker) {}

  get count(): number {
    return this._count;
  }

  push(params: SigmaSheetPushParams): void {
    const sheetKind = params.sheetKind ?? SHEET_KIND_STANDARD;
    const rect: TexRect = params.slice
      ? params.slice.rect
      : (params.texRect ?? [0, 0, 0, 0]);
    const regionId =
      params.regionId ??
      (params.slice && isSigmaAtlasSlice(params.slice) ? params.slice.regionId : '');
    const valueScale = params.slice ? params.slice.scale : (params.valueScale ?? 1.0);
    const flagMode = params.slice ? params.slice.mode : (params.flagMode ?? 0);
    const hasLiveTexRect = isValidLiveTexRect(rect);

    if (sheetKind === SHEET_KIND_CAUSAL_SCORES || sheetKind === SHEET_KIND_CAUSAL_SOFTMAX) {
      if (!hasLiveTexRect) {
        throw new SigmaCausalMaskError(
          sheetKind,
          `Causal/score sheet (sheetKind=${sheetKind}) requires a live RG32F TexRect with uWidth > 0 and vHeight > 0 (got [${rect.join(', ')}]).`,
          regionId,
        );
      }
      if (regionId.trim().length === 0) {
        throw new SigmaCausalMaskError(
          sheetKind,
          `Causal/score sheet (sheetKind=${sheetKind}) requires a registered atlas regionId with live binary G-channel mask texels.`,
          regionId,
        );
      }
      const packer = params.atlasPacker ?? this.atlasPacker;
      if (packer === undefined) {
        throw new SigmaCausalMaskError(
          sheetKind,
          `Causal/score sheet (sheetKind=${sheetKind}, regionId='${regionId}') requires a bound SigmaAtlasPacker to verify live binary G-channel mask texels.`,
          regionId,
        );
      }
      const maskErr = packer.verifyRegionBinaryMask(regionId, rect);
      if (maskErr !== null) {
        throw new SigmaCausalMaskError(
          sheetKind,
          `Causal/score sheet (sheetKind=${sheetKind}) failed live RG32F mask verification: ${maskErr}.`,
          regionId,
        );
      }
    }

    const cx = params.frame ? params.frame.center[0] : (params.cx ?? 0);
    const cy = params.frame ? params.frame.center[1] : (params.cy ?? 0);
    const cz = params.frame ? params.frame.center[2] : (params.cz ?? 0);
    const ex = params.frame ? params.frame.extent[0] : (params.ex ?? 1);
    const ey = params.frame ? params.frame.extent[1] : (params.ey ?? 0.06);
    const ez = params.frame ? params.frame.extent[2] : (params.ez ?? 1);

    this.inst.push(
      cx,
      cy,
      cz,
      ex,
      ey,
      ez,
      Math.max(1, params.gridCols),
      Math.max(1, params.gridRows),
      sheetKind,
      params.role ?? SHEET_ROLE_NEUTRAL,
      params.fp8 ?? 0,
      params.highlight ?? SHEET_HL_NORMAL,
      params.seed ?? this._count * 0.37,
      rect[0],
      rect[1],
      rect[2],
      rect[3],
      valueScale,
      flagMode,
      0,
    );

    const u = params.frame ? params.frame.axisU : FRAME_XZ_AXES.axisU;
    const n = params.frame ? params.frame.axisN : FRAME_XZ_AXES.axisN;
    this.basis.push(u[0], u[1], u[2], n[0], n[1], n[2]);

    this.reveal.push(
      params.revealMode ?? SHEET_REVEAL_NONE,
      params.revealColFrontier ?? 0,
      params.revealRowFrontier ?? 0,
      params.revealPulsePhase ?? 0,
    );

    this.auditMeta.push(
      Object.freeze({
        sheetIndex: this._count,
        sheetKind,
        hasLiveTexRect,
        regionId,
      }),
    );

    this._count += 1;
  }

  pack(): {
    readonly sheets: Float32Array;
    readonly sheetBasis: Float32Array;
    readonly sheetReveal: Float32Array;
    readonly sheetCount: number;
    readonly sheetMaskAuditMeta: readonly SigmaSheetMaskAuditEntry[];
  } {
    return {
      sheets: new Float32Array(this.inst),
      sheetBasis: new Float32Array(this.basis),
      sheetReveal: new Float32Array(this.reveal),
      sheetCount: this._count,
      sheetMaskAuditMeta: Object.freeze([...this.auditMeta]),
    };
  }
}

// ============================================================================
// 6. PASS 5: `SigmaFlatFlowBufferBuilder` (10-FLOAT ARBITRARY RGBA + DEPTH SORTER)
// ============================================================================

interface TranslucentPrimitive {
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
  readonly sortPriority: number;
  readonly order: number;
  readonly indices: readonly number[];
}

function orthonormalizePlaneAxes(axisU: Vec3, axisV: Vec3): { readonly u: Vec3; readonly v: Vec3 } {
  const uLen = Math.hypot(axisU[0], axisU[1], axisU[2]);
  const u: Vec3 = uLen > 1e-8 ? [axisU[0] / uLen, axisU[1] / uLen, axisU[2] / uLen] : [1, 0, 0];
  const proj = dot3(axisV, u);
  let vCand: Vec3 = [
    axisV[0] - proj * u[0],
    axisV[1] - proj * u[1],
    axisV[2] - proj * u[2],
  ];
  let vLen = Math.hypot(vCand[0], vCand[1], vCand[2]);
  if (vLen < 1e-8) {
    const fallback: Vec3 = Math.abs(u[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1];
    const fp = dot3(fallback, u);
    vCand = [
      fallback[0] - fp * u[0],
      fallback[1] - fp * u[1],
      fallback[2] - fp * u[2],
    ];
    vLen = Math.hypot(vCand[0], vCand[1], vCand[2]);
  }
  const v: Vec3 = vLen > 1e-8 ? [vCand[0] / vLen, vCand[1] / vLen, vCand[2] / vLen] : [0, 0, 1];
  return { u, v };
}

function sortPrimitivesBackToFront(
  vertices: Float32Array,
  primitives: readonly TranslucentPrimitive[],
  totalIndexCount: number,
  cameraPos: Vec3,
): SigmaTranslucentFlowMesh {
  if (primitives.length === 0 || totalIndexCount === 0) {
    return {
      vertices: vertices.length === 0 ? new Float32Array(0) : vertices,
      indices: new Uint32Array(0),
    };
  }

  const camX = Number.isFinite(cameraPos[0]) ? cameraPos[0] : 0;
  const camY = Number.isFinite(cameraPos[1]) ? cameraPos[1] : 10;
  const camZ = Number.isFinite(cameraPos[2]) ? cameraPos[2] : 20;

  const n = primitives.length;
  const qDists = new Float64Array(n);
  const orderIds = new Int32Array(n);
  for (let i = 0; i < n; i += 1) {
    const p = primitives[i]!;
    const dist = Math.hypot(p.cx - camX, p.cy - camY, p.cz - camZ);
    // Quantize linear Euclidean distance to 1e-6 world-unit grid for a guaranteed strict weak ordering.
    qDists[i] = Math.round(dist * 1e6);
    orderIds[i] = i;
  }

  orderIds.sort((aIdx, bIdx) => {
    const qA = qDists[aIdx]!;
    const qB = qDists[bIdx]!;
    if (qB !== qA) {
      return qB - qA; // Strictly farthest centroid first (back-to-front)
    }
    const primA = primitives[aIdx]!;
    const primB = primitives[bIdx]!;
    if (primA.sortPriority !== primB.sortPriority) {
      return primA.sortPriority - primB.sortPriority; // Lower sortPriority behind, higher in front
    }
    return primA.order - primB.order; // Deterministic insertion order tie-break
  });

  const sortedIndices = new Uint32Array(totalIndexCount);
  let writeOffset = 0;
  for (let i = 0; i < n; i += 1) {
    const prim = primitives[orderIds[i]!]!;
    const inds = prim.indices;
    for (let k = 0; k < inds.length; k += 1) {
      sortedIndices[writeOffset] = inds[k]!;
      writeOffset += 1;
    }
  }

  return {
    vertices,
    indices: sortedIndices,
  };
}

/**
 * 10-float (`FLOW_RIBBON_VERTEX_FLOATS`) arbitrary-RGBA 3D mesh builder for `FlatFlowRibbonsPass`
 * (`[x, y, z, edge=0, along=-1, r, g, b, a, borderAlpha=0]`) with per-primitive 3D centroid
 * tracking and deterministic back-to-front depth sorting against any `cameraPos: Vec3`.
 */
export class SigmaFlatFlowBufferBuilder {
  private readonly verts: number[] = [];
  private readonly primitives: TranslucentPrimitive[] = [];
  private totalIndexCount = 0;
  private cachedVertices: Float32Array | null = null;

  get vertexCount(): number {
    return Math.floor(this.verts.length / FLOW_RIBBON_VERTEX_FLOATS);
  }

  get primitiveCount(): number {
    return this.primitives.length;
  }

  private pushVertex(p: Vec3, color: FlowRibbonColor): number {
    const idx = this.verts.length / FLOW_RIBBON_VERTEX_FLOATS;
    // Exact 10-float layout: edge = 0, along = -1, borderAlpha = 0 -> un-darkened arbitrary RGBA!
    this.verts.push(
      p[0],
      p[1],
      p[2],
      0,
      -1,
      color.r,
      color.g,
      color.b,
      color.a,
      0,
    );
    this.cachedVertices = null;
    return idx;
  }

  /** Push a single 3D triangle with exact centroid tracking for back-to-front sorting. */
  pushTriangle3D(
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    color: FlowRibbonColor,
    sortPriority = 0,
  ): void {
    const i0 = this.pushVertex(p0, color);
    const i1 = this.pushVertex(p1, color);
    const i2 = this.pushVertex(p2, color);
    this.primitives.push({
      cx: (p0[0] + p1[0] + p2[0]) / 3,
      cy: (p0[1] + p1[1] + p2[1]) / 3,
      cz: (p0[2] + p1[2] + p2[2]) / 3,
      sortPriority,
      order: this.primitives.length,
      indices: [i0, i1, i2],
    });
    this.totalIndexCount += 3;
  }

  /** Push a 3D quad (`p0 -> p1 -> p2 -> p3`) triangulated as `(p0, p1, p2)` + `(p0, p2, p3)`. */
  pushQuad3D(
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    color: FlowRibbonColor,
    sortPriority = 0,
  ): void {
    const i0 = this.pushVertex(p0, color);
    const i1 = this.pushVertex(p1, color);
    const i2 = this.pushVertex(p2, color);
    const i3 = this.pushVertex(p3, color);
    this.primitives.push({
      cx: (p0[0] + p1[0] + p2[0] + p3[0]) * 0.25,
      cy: (p0[1] + p1[1] + p2[1] + p3[1]) * 0.25,
      cz: (p0[2] + p1[2] + p2[2] + p3[2]) * 0.25,
      sortPriority,
      order: this.primitives.length,
      indices: [i0, i1, i2, i0, i2, i3],
    });
    this.totalIndexCount += 6;
  }

  /**
   * Push a strictly piecewise-linear 3D ribbon strip along `points` oriented by `normal`
   * (zero cubic splines), with optional crisp flat triangular arrowhead at the final point.
   */
  pushRibbonStrip3D(
    points: readonly Vec3[],
    halfWidth: number,
    normal: Vec3,
    color: FlowRibbonColor,
    withArrowhead = false,
    sortPriority = 0,
  ): void {
    if (points.length < 2 || !Number.isFinite(halfWidth) || halfWidth <= 0) return;

    // Deduplicate consecutive coincident points
    const pts: Vec3[] = [points[0]!];
    for (let i = 1; i < points.length; i += 1) {
      const cur = points[i]!;
      const prev = pts[pts.length - 1]!;
      if (Math.hypot(cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]) > 1e-6) {
        pts.push(cur);
      }
    }
    if (pts.length < 2) return;

    const nLen = Math.hypot(normal[0], normal[1], normal[2]);
    const unitN: Vec3 =
      nLen > 1e-8 ? [normal[0] / nLen, normal[1] / nLen, normal[2] / nLen] : [0, 1, 0];

    const shaft: Vec3[] = pts.map((p) => [p[0], p[1], p[2]]);
    let arrowTip: Vec3 | null = null;
    let arrowBase: Vec3 | null = null;
    let arrowSide: Vec3 | null = null;

    const computeSegSide = (tangent: Vec3): Vec3 => {
      const sideRaw = cross3(tangent, unitN);
      const sLen = Math.hypot(sideRaw[0], sideRaw[1], sideRaw[2]);
      if (sLen > 1e-5) {
        return [sideRaw[0] / sLen, sideRaw[1] / sLen, sideRaw[2] / sLen];
      }
      const alt: Vec3 = Math.abs(tangent[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      return normalize3(cross3(tangent, alt));
    };

    if (withArrowhead) {
      const tip = shaft[shaft.length - 1]!;
      const prev = shaft[shaft.length - 2]!;
      const seg = sub3(tip, prev);
      const segLen = Math.hypot(seg[0], seg[1], seg[2]);
      if (segLen > 1e-5) {
        const tipDir: Vec3 = [seg[0] / segLen, seg[1] / segLen, seg[2] / segLen];
        const arrowLen = Math.min(Math.max(halfWidth * 3.0, 0.14), segLen * 0.45);
        arrowTip = tip;
        arrowBase = sub3(tip, scale3(tipDir, arrowLen));
        arrowSide = computeSegSide(tipDir);
        shaft[shaft.length - 1] = arrowBase;
      }
    }

    const m = shaft.length;
    const segSides: Vec3[] = [];
    for (let k = 0; k < m - 1; k += 1) {
      const seg = sub3(shaft[k + 1]!, shaft[k]!);
      const segLen = Math.hypot(seg[0], seg[1], seg[2]);
      const tangent: Vec3 =
        segLen > 1e-7 ? [seg[0] / segLen, seg[1] / segLen, seg[2] / segLen] : [1, 0, 0];
      segSides.push(computeSegSide(tangent));
    }

    for (let k = 0; k < m - 1; k += 1) {
      const sCur = segSides[k]!;
      let offStart: Vec3 = scale3(sCur, halfWidth);
      let offEnd: Vec3 = scale3(sCur, halfWidth);

      if (k > 0) {
        const sPrev = segSides[k - 1]!;
        if (dot3(sPrev, sCur) > 0.1) {
          const avg = add3(sPrev, sCur);
          const avgLen = Math.hypot(avg[0], avg[1], avg[2]);
          if (avgLen > 1e-5) {
            const miterDir: Vec3 = [avg[0] / avgLen, avg[1] / avgLen, avg[2] / avgLen];
            const cosHalf = dot3(miterDir, sCur);
            const miterScale = cosHalf > 0.35 ? Math.min(1.6, 1.0 / cosHalf) : 1.0;
            offStart = scale3(miterDir, halfWidth * miterScale);
          }
        }
      }

      if (k < m - 2) {
        const sNext = segSides[k + 1]!;
        if (dot3(sCur, sNext) > 0.1) {
          const avg = add3(sCur, sNext);
          const avgLen = Math.hypot(avg[0], avg[1], avg[2]);
          if (avgLen > 1e-5) {
            const miterDir: Vec3 = [avg[0] / avgLen, avg[1] / avgLen, avg[2] / avgLen];
            const cosHalf = dot3(miterDir, sCur);
            const miterScale = cosHalf > 0.35 ? Math.min(1.6, 1.0 / cosHalf) : 1.0;
            offEnd = scale3(miterDir, halfWidth * miterScale);
          }
        }
      }

      const a = shaft[k]!;
      const b = shaft[k + 1]!;
      this.pushQuad3D(
        sub3(a, offStart),
        add3(a, offStart),
        add3(b, offEnd),
        sub3(b, offEnd),
        color,
        sortPriority,
      );
    }

    if (arrowTip !== null && arrowBase !== null && arrowSide !== null) {
      const arrowHalfW = halfWidth * 2.1;
      const baseL = sub3(arrowBase, scale3(arrowSide, arrowHalfW));
      const baseR = add3(arrowBase, scale3(arrowSide, arrowHalfW));
      this.pushTriangle3D(baseL, baseR, arrowTip, color, sortPriority);
    }
  }

  /**
   * Push a translucent concentric 3D sphere shell tessellated into individual per-facet
   * triangles (polar caps) and quads (latitude bands) so front & back hemispheres sort
   * cleanly relative to nested shells and interior `B^3` anchors.
   */
  pushSphereShell3D(
    center: Vec3,
    radius: number,
    color: FlowRibbonColor,
    latSegs = 12,
    lonSegs = 24,
    sortPriority = 0,
  ): void {
    if (!Number.isFinite(radius) || radius <= 0) return;
    const lat = Math.max(3, Math.trunc(latSegs));
    const lon = Math.max(4, Math.trunc(lonSegs));
    const [cx, cy, cz] = center;

    const ringPoint = (i: number, j: number): Vec3 => {
      const phi = (i / lat) * Math.PI;
      const theta = ((j % lon) / lon) * Math.PI * 2;
      const sinPhi = Math.sin(phi);
      return [
        cx + radius * sinPhi * Math.cos(theta),
        cy + radius * Math.cos(phi),
        cz + radius * sinPhi * Math.sin(theta),
      ];
    };

    const northPole: Vec3 = [cx, cy + radius, cz];
    const southPole: Vec3 = [cx, cy - radius, cz];

    for (let i = 0; i < lat; i += 1) {
      for (let j = 0; j < lon; j += 1) {
        if (i === 0) {
          this.pushTriangle3D(
            northPole,
            ringPoint(1, j),
            ringPoint(1, j + 1),
            color,
            sortPriority,
          );
        } else if (i === lat - 1) {
          this.pushTriangle3D(
            ringPoint(lat - 1, j),
            southPole,
            ringPoint(lat - 1, j + 1),
            color,
            sortPriority,
          );
        } else {
          this.pushQuad3D(
            ringPoint(i, j),
            ringPoint(i + 1, j),
            ringPoint(i + 1, j + 1),
            ringPoint(i, j + 1),
            color,
            sortPriority,
          );
        }
      }
    }
  }

  /**
   * Push a translucent triangle fan from `apex` to `rimPoints` (e.g. Reachable Affine
   * Steering Cone rooted at `e_c` clipped at `R_clip = 2.5`). Open fan by default (`closed = false`)
   * for angular wedges; set `closed = true` to wrap the final rim point back to `rimPoints[0]`.
   */
  pushConeFan3D(
    apex: Vec3,
    rimPoints: readonly Vec3[],
    color: FlowRibbonColor,
    sortPriority = 0,
    closed = false,
  ): void {
    const n = rimPoints.length;
    if (n < 2) return;
    for (let i = 0; i < n - 1; i += 1) {
      this.pushTriangle3D(apex, rimPoints[i]!, rimPoints[i + 1]!, color, sortPriority);
    }
    if (closed && n >= 3) {
      this.pushTriangle3D(apex, rimPoints[n - 1]!, rimPoints[0]!, color, sortPriority);
    }
  }

  /**
   * Push a translucent circular 3D disk in the orthonormalized plane spanned by `(axisU, axisV)`
   * centered at `center` with exact radius `radius` and `segments` radial triangles.
   */
  pushDisk3D(
    center: Vec3,
    axisU: Vec3,
    axisV: Vec3,
    radius: number,
    segments: number,
    color: FlowRibbonColor,
    sortPriority = 0,
  ): void {
    if (!Number.isFinite(radius) || radius <= 0) return;
    const segs = Math.max(3, Math.trunc(segments));
    const { u, v } = orthonormalizePlaneAxes(axisU, axisV);

    const rim: Vec3[] = [];
    for (let i = 0; i < segs; i += 1) {
      const theta = (i / segs) * Math.PI * 2;
      const cosT = Math.cos(theta) * radius;
      const sinT = Math.sin(theta) * radius;
      rim.push([
        center[0] + cosT * u[0] + sinT * v[0],
        center[1] + cosT * u[1] + sinT * v[1],
        center[2] + cosT * u[2] + sinT * v[2],
      ]);
    }

    for (let i = 0; i < segs; i += 1) {
      this.pushTriangle3D(center, rim[i]!, rim[(i + 1) % segs]!, color, sortPriority);
    }
  }

  /** Push the 6 translucent faces of an axis-aligned 3D slab with arbitrary editorial RGBA. */
  pushBoxSurface3D(
    center: Vec3,
    extent: Vec3,
    color: FlowRibbonColor,
    sortPriority = 0,
  ): void {
    const hx = extent[0] * 0.5;
    const hy = extent[1] * 0.5;
    const hz = extent[2] * 0.5;
    const x0 = center[0] - hx;
    const x1 = center[0] + hx;
    const y0 = center[1] - hy;
    const y1 = center[1] + hy;
    const z0 = center[2] - hz;
    const z1 = center[2] + hz;

    this.pushQuad3D([x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1], color, sortPriority);
    this.pushQuad3D([x0, y0, z1], [x1, y0, z1], [x1, y0, z0], [x0, y0, z0], color, sortPriority);
    this.pushQuad3D([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], color, sortPriority);
    this.pushQuad3D([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], color, sortPriority);
    this.pushQuad3D([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], color, sortPriority);
    this.pushQuad3D([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], color, sortPriority);
  }

  private getOrBuildVertexBuffer(): Float32Array {
    if (this.cachedVertices === null) {
      this.cachedVertices = new Float32Array(this.verts);
    }
    return this.cachedVertices;
  }

  /**
   * Build `FlatFlowRibbonsPass` vertex & index buffers ordered strictly back-to-front
   * against `cameraPos` (farthest primitive centroid first, tie-broken deterministically
   * by `sortPriority` and insertion order).
   */
  buildForCamera(cameraPos: Vec3): SigmaTranslucentFlowMesh {
    const vertices = this.getOrBuildVertexBuffer();
    return sortPrimitivesBackToFront(vertices, this.primitives, this.totalIndexCount, cameraPos);
  }

  /**
   * Snapshot an immutable camera-resorting closure suitable for attaching directly to
   * `SigmaSpatialScene.sortTranslucentForCamera` so `spatialApp.ts` can resort on camera
   * orbit settle with zero scene rebuilds and zero z-fighting.
   */
  createCameraSorter(): (cameraPos: Vec3) => SigmaTranslucentFlowMesh {
    const frozenVertices = new Float32Array(this.verts);
    const frozenPrimitives: readonly TranslucentPrimitive[] = [...this.primitives];
    const totalIndices = this.totalIndexCount;
    return (cameraPos: Vec3): SigmaTranslucentFlowMesh =>
      sortPrimitivesBackToFront(frozenVertices, frozenPrimitives, totalIndices, cameraPos);
  }
}

// ============================================================================
// 7. REMAINING 3 FROZEN PASS BUILDERS (SOLIDS, LINES, RIBBONS)
// ============================================================================

export interface SigmaSolidPushParams {
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
  readonly ex: number;
  readonly ey: number;
  readonly ez: number;
  readonly cellFamily?: number;
  readonly fp8?: number;
  readonly phase?: number;
  readonly bayId?: number;
  readonly cellScale?: number;
  readonly highlight?: number;
}

/** Pass 1 (`SolidsPass`) buffer builder matching exact 12-float `SOLID_INSTANCE_FLOATS` stride. */
export class SigmaSolidBufferBuilder {
  private readonly out: number[] = [];
  private _count = 0;

  get count(): number {
    return this._count;
  }

  push(params: SigmaSolidPushParams): void {
    this.out.push(
      params.cx,
      params.cy,
      params.cz,
      params.ex,
      params.ey,
      params.ez,
      params.cellFamily ?? CELL_NEUTRAL,
      params.fp8 ?? 0,
      params.phase ?? 0,
      params.bayId ?? 0,
      params.cellScale ?? 1.0,
      params.highlight ?? 0,
    );
    this._count += 1;
  }

  pack(): { readonly solids: Float32Array; readonly solidCount: number } {
    return {
      solids: new Float32Array(this.out),
      solidCount: this._count,
    };
  }
}

/**
 * Pass 2 (`LinesPass`) buffer builder matching exact 18-float `LINE_INSTANCE_FLOATS` stride.
 * All polyline and curve primitives emit strictly piecewise-linear segments (NEVER cubic splines).
 */
export class SigmaLineBufferBuilder {
  private readonly out: number[] = [];

  get count(): number {
    return Math.floor(this.out.length / LINE_INSTANCE_FLOATS);
  }

  /** Push a single 3D free/guide line segment from `a` to `b`. */
  pushSegment(
    a: Vec3,
    b: Vec3,
    cssWidth = 1.0,
    style = LINE_STYLE_GUIDE,
    alpha = 0.6,
  ): void {
    pushFreeGuideLine(this.out, a[0], a[1], a[2], b[0], b[1], b[2], cssWidth, style, alpha);
  }

  /**
   * Push the 12 wireframe edges of a 3D box centered at `center` with full extents `extent`.
   * When `ownerId` is provided (`>= 0`), emits front-face-culled cuboid edges; otherwise emits
   * free guide edges visible from every angle.
   */
  pushBoxFrame(
    center: Vec3,
    extent: Vec3,
    cssWidth = 1.0,
    style = LINE_STYLE_NEUTRAL,
    alpha = 0.7,
    ownerId?: number,
  ): void {
    const [cx, cy, cz] = center;
    const [ex, ey, ez] = extent;
    const hx = ex * 0.5;
    const hy = ey * 0.5;
    const hz = ez * 0.5;
    const x0 = cx - hx;
    const x1 = cx + hx;
    const y0 = cy - hy;
    const y1 = cy + hy;
    const z0 = cz - hz;
    const z1 = cz + hz;

    const emitEdge = (
      ax: number,
      ay: number,
      az: number,
      bx: number,
      by: number,
      bz: number,
      f0: number,
      f1: number,
    ): void => {
      if (ownerId !== undefined && ownerId >= 0) {
        this.out.push(
          ax, ay, az,
          bx, by, bz,
          cssWidth,
          style,
          alpha,
          ownerId,
          f0,
          f1,
          cx, cy, cz,
          ex, ey, ez,
        );
      } else {
        pushFreeGuideLine(this.out, ax, ay, az, bx, by, bz, cssWidth, style, alpha);
      }
    };

    emitEdge(x0, y0, z0, x1, y0, z0, FACE_NEG_Y, FACE_NEG_Z);
    emitEdge(x1, y0, z0, x1, y0, z1, FACE_NEG_Y, FACE_POS_X);
    emitEdge(x1, y0, z1, x0, y0, z1, FACE_NEG_Y, FACE_POS_Z);
    emitEdge(x0, y0, z1, x0, y0, z0, FACE_NEG_Y, FACE_NEG_X);

    emitEdge(x0, y1, z0, x1, y1, z0, FACE_POS_Y, FACE_NEG_Z);
    emitEdge(x1, y1, z0, x1, y1, z1, FACE_POS_Y, FACE_POS_X);
    emitEdge(x1, y1, z1, x0, y1, z1, FACE_POS_Y, FACE_POS_Z);
    emitEdge(x0, y1, z1, x0, y1, z0, FACE_POS_Y, FACE_NEG_X);

    emitEdge(x0, y0, z0, x0, y1, z0, FACE_NEG_X, FACE_NEG_Z);
    emitEdge(x1, y0, z0, x1, y1, z0, FACE_POS_X, FACE_NEG_Z);
    emitEdge(x1, y0, z1, x1, y1, z1, FACE_POS_X, FACE_POS_Z);
    emitEdge(x0, y0, z1, x0, y1, z1, FACE_NEG_X, FACE_POS_Z);
  }

  /** Push a horizontal XZ rectangular drafting frame at elevation `y`. */
  pushBoxFrameXZ(
    x0: number,
    z0: number,
    x1: number,
    z1: number,
    y: number,
    cssWidth = 1.0,
    style = LINE_STYLE_GUIDE,
    alpha = 0.45,
  ): void {
    pushBoxFrameXZ(this.out, x0, z0, x1, z1, y, cssWidth, style, alpha);
  }

  /** Push a dashed horizontal XZ rectangular frame at elevation `y`. */
  pushDashedFrameXZ(
    x0: number,
    z0: number,
    x1: number,
    z1: number,
    y: number,
    style = LINE_STYLE_GUIDE,
    alpha = 0.42,
    dash = 0.22,
    gap = 0.14,
    cssWidth = 0.9,
  ): void {
    pushDashedFrameXZ(this.out, x0, z0, x1, z1, y, style, alpha, dash, gap, cssWidth);
  }

  /** Push a 3D circular ring as `segments` piecewise-linear chords in the plane `(axisU, axisV)`. */
  pushRing3D(
    center: Vec3,
    axisU: Vec3,
    axisV: Vec3,
    radius: number,
    segments = 48,
    cssWidth = 1.0,
    style = LINE_STYLE_GUIDE,
    alpha = 0.55,
  ): void {
    if (!Number.isFinite(radius) || radius <= 0) return;
    const segs = Math.max(3, Math.trunc(segments));
    const { u, v } = orthonormalizePlaneAxes(axisU, axisV);

    const ring: Vec3[] = [];
    for (let i = 0; i < segs; i += 1) {
      const theta = (i / segs) * Math.PI * 2;
      const cosT = Math.cos(theta) * radius;
      const sinT = Math.sin(theta) * radius;
      ring.push([
        center[0] + cosT * u[0] + sinT * v[0],
        center[1] + cosT * u[1] + sinT * v[1],
        center[2] + cosT * u[2] + sinT * v[2],
      ]);
    }

    this.pushPolyline3D(ring, cssWidth, style, alpha, true);
  }

  /** Push a 3D dashed straight line from `a` to `b`. */
  pushDashedSegment(
    a: Vec3,
    b: Vec3,
    dashLen = 0.2,
    gapLen = 0.14,
    cssWidth = 1.0,
    style = LINE_STYLE_GUIDE,
    alpha = 0.55,
  ): void {
    const step = dashLen + gapLen;
    if (!Number.isFinite(dashLen) || !Number.isFinite(gapLen) || dashLen <= 0 || step <= 0) return;
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-6) return;
    const ux = dx / len;
    const uy = dy / len;
    const uz = dz / len;

    for (let d = 0; d < len; d += step) {
      const dEnd = Math.min(len, d + dashLen);
      if (dEnd - d < 1e-5) continue;
      pushFreeGuideLine(
        this.out,
        a[0] + ux * d,
        a[1] + uy * d,
        a[2] + uz * d,
        a[0] + ux * dEnd,
        a[1] + uy * dEnd,
        a[2] + uz * dEnd,
        cssWidth,
        style,
        alpha,
      );
    }
  }

  /**
   * Push a strictly piecewise-linear 3D polyline connecting consecutive points
   * `points[i] -> points[i + 1]` (zero cubic splines!).
   */
  pushPolyline3D(
    points: readonly Vec3[],
    cssWidth = 1.2,
    style = LINE_STYLE_ACTIVE,
    alpha = 0.85,
    closed = false,
  ): void {
    const n = points.length;
    if (n < 2) return;
    for (let i = 0; i < n - 1; i += 1) {
      this.pushSegment(points[i]!, points[i + 1]!, cssWidth, style, alpha);
    }
    if (closed && n >= 3) {
      this.pushSegment(points[n - 1]!, points[0]!, cssWidth, style, alpha);
    }
  }

  pack(): { readonly lines: Float32Array; readonly lineCount: number } {
    return {
      lines: new Float32Array(this.out),
      lineCount: this.count,
    };
  }
}

export interface SigmaRibbonPushParams {
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
  readonly ex: number;
  readonly ey: number;
  readonly ez: number;
  readonly kind?: number;
  readonly colorId?: number;
  readonly alpha?: number;
}

/** Pass 3 (`RibbonsPass`) buffer builder matching exact 12-float `RIBBON_INSTANCE_FLOATS` stride. */
export class SigmaRibbonBufferBuilder {
  private readonly out: number[] = [];
  private _count = 0;

  get count(): number {
    return this._count;
  }

  push(params: SigmaRibbonPushParams): void {
    this.out.push(
      params.cx,
      params.cy,
      params.cz,
      params.ex,
      params.ey,
      params.ez,
      params.kind ?? RIBBON_KIND_BOX,
      params.colorId ?? RIBBON_COLOR_EMERALD,
      params.alpha ?? 0.36,
      0,
      0,
      0,
    );
    this._count += 1;
  }

  pack(): { readonly ribbons: Float32Array; readonly ribbonCount: number } {
    return {
      ribbons: new Float32Array(this.out),
      ribbonCount: this._count,
    };
  }
}

// ============================================================================
// 8. PICK ADAPTER (`encodeSigmaPickMetadata` & `pickHitToSigmaCell`, ZERO `pick.ts` EDITS)
// ============================================================================

/** Frozen `PickBox` metadata fields excluding geometry (`min`, `max`, `frame`). */
export type SigmaPickBoxFields = Omit<PickBox, 'min' | 'max' | 'frame'>;

const VALID_SIGMA_VIEW_IDS = new Set<string>(['macro', 'representation', 'steering', 'formation']);

const VALID_SIGMA_PICK_ROLES = new Set<string>([
  'spine_layer',
  'layer0_weir',
  'layer_nl_cap',
  'u_quarantine_lane',
  'feedback_loop',
  'aux_strip',
  'kv_slab',
  'readout_head',
  'logit_post',
  'prob_spike',
  'map_shutter',
  'a11_curve',
  'a12_accum',
  'unfold_vector',
  'sphere_anchor',
  'sphere_ec',
  'sphere_zt',
  'repulsion_arrow',
  'steering_cone',
  'steering_plate',
  'sampler_track',
  'formation_track',
  'braid_ribbon',
  'stride_guillotine',
  'paradigm_strip',
]);

function parseTagInt(tag: string | undefined, key: string): number | null {
  if (!tag) return null;
  const re = new RegExp(`(?:^|[;\\s])${key}=(-?\\d+)(?:$|[;\\s])`);
  const m = re.exec(tag);
  if (!m) return null;
  const parsed = Number.parseInt(m[1]!, 10);
  return Number.isFinite(parsed) ? parsed : null;
}

function parseTagToken(tag: string | undefined, key: string): string | null {
  if (!tag) return null;
  const re = new RegExp(`(?:^|[;\\s])${key}=([^;\\s]+)`);
  const m = re.exec(tag);
  return m ? m[1]! : null;
}

function parseSigmaViewId(raw: string | null): SigmaSpatial3DViewId | null {
  if (raw !== null && VALID_SIGMA_VIEW_IDS.has(raw)) {
    return raw as SigmaSpatial3DViewId;
  }
  return null;
}

function parseSigmaPickRole(raw: string | null): SigmaPickRole | null {
  if (raw !== null && VALID_SIGMA_PICK_ROLES.has(raw)) {
    return raw as SigmaPickRole;
  }
  return null;
}

function parseSigmaStreamBranch(raw: string | null): SigmaStreamBranch | null {
  if (raw === 'R' || raw === 'C' || raw === 'U') return raw;
  return null;
}

function streamBranchToTowerRole(
  branch: SigmaStreamBranch | null | undefined,
): 'context' | 'denoiser' | 'shared' | undefined {
  if (branch === 'R') return 'context';
  if (branch === 'C') return 'denoiser';
  if (branch === 'U') return 'shared';
  return undefined;
}

function towerRoleToStreamBranch(
  towerRole: 'context' | 'denoiser' | 'shared' | undefined,
): SigmaStreamBranch | null {
  if (towerRole === 'context') return 'R';
  if (towerRole === 'denoiser') return 'C';
  if (towerRole === 'shared') return 'U';
  return null;
}

/**
 * Pack Sigma spatial coordinates (`role`, `layerIndex`, `slotIndex`, `streamBranch`,
 * `tokenIndex`, `stepIndex`, `semanticTag`, `partId`) into untouched `src/render/pick.ts`
 * `PickBox` fields (`kvHeadIndex` populated strictly ONLY when `0 | 1`).
 */
export function encodeSigmaPickMetadata(input: SigmaPickEncodeInput): SigmaPickBoxFields {
  const layerIdx =
    input.layerIndex !== undefined && input.layerIndex !== null && Number.isFinite(input.layerIndex)
      ? Math.trunc(input.layerIndex)
      : null;
  const slotIdx =
    input.slotIndex !== undefined && input.slotIndex !== null && Number.isFinite(input.slotIndex)
      ? Math.trunc(input.slotIndex)
      : null;
  const tokenIdx =
    input.tokenIndex !== undefined && input.tokenIndex !== null && Number.isFinite(input.tokenIndex)
      ? Math.trunc(input.tokenIndex)
      : null;
  const stepIdx =
    input.stepIndex !== undefined && input.stepIndex !== null && Number.isFinite(input.stepIndex)
      ? Math.trunc(input.stepIndex)
      : null;
  const branch = input.streamBranch ?? null;

  const bayId = input.bayId ?? (layerIdx !== null ? layerIdx : 0);
  const towerRole = streamBranchToTowerRole(branch);

  // Strict `src/render/pick.ts:26` narrow-union guard: populate `kvHeadIndex` ONLY when `0 | 1`.
  const kvHeadNarrow: 0 | 1 | undefined =
    input.kvHeadIndex === 0 || input.kvHeadIndex === 1 ? input.kvHeadIndex : undefined;

  const tags: string[] = [`view=${input.viewId}`, `role=${input.role}`];
  if (layerIdx !== null) tags.push(`layer=${layerIdx}`);
  if (slotIdx !== null) tags.push(`slot=${slotIdx}`);
  if (branch !== null) tags.push(`branch=${branch}`);
  if (tokenIdx !== null) tags.push(`token=${tokenIdx}`);
  if (stepIdx !== null) tags.push(`step=${stepIdx}`);
  if (kvHeadNarrow !== undefined) tags.push(`kv=${kvHeadNarrow}`);
  if (input.trajectorySource !== undefined) tags.push(`source=${input.trajectorySource}`);
  if (input.extraTags !== undefined) {
    const keys = Object.keys(input.extraTags).sort();
    for (let i = 0; i < keys.length; i += 1) {
      const k = keys[i]!;
      const rawVal = input.extraTags[k];
      if (rawVal === undefined) continue;
      if (typeof rawVal === 'number' && !Number.isFinite(rawVal)) continue;
      tags.push(`${k}=${String(rawVal)}`);
    }
  }

  return {
    bayId,
    partId: input.partId,
    ...(input.headIndex !== undefined && input.headIndex !== null && Number.isFinite(input.headIndex)
      ? { headIndex: Math.trunc(input.headIndex) }
      : {}),
    ...(kvHeadNarrow !== undefined ? { kvHeadIndex: kvHeadNarrow } : {}),
    ...(slotIdx !== null ? { groupIndex: slotIdx } : {}),
    ...(input.tensorKey !== undefined ? { tensorKey: input.tensorKey } : {}),
    ...(input.gridCols !== undefined ? { gridCols: Math.max(1, Math.trunc(input.gridCols)) } : {}),
    ...(input.gridRows !== undefined ? { gridRows: Math.max(1, Math.trunc(input.gridRows)) } : {}),
    ...(tokenIdx !== null ? { tokenIndex: tokenIdx } : {}),
    ...(stepIdx !== null ? { tapIndex: stepIdx } : {}),
    ...(layerIdx !== null ? { stateTokenIndex: layerIdx } : {}),
    ...(towerRole !== undefined ? { towerRole } : {}),
    ...(input.weightHash !== undefined ? { executionId: input.weightHash } : {}),
    ...(input.trajectorySource !== undefined ? { traceOrigin: input.trajectorySource } : {}),
    semanticTag: tags.join(';'),
  };
}

/** Construct an axis-aligned `PickBox` from center/extent and encoded Sigma pick fields. */
export function packSigmaPickBoxFromAabb(
  cx: number,
  cy: number,
  cz: number,
  ex: number,
  ey: number,
  ez: number,
  fields: SigmaPickBoxFields,
): PickBox {
  const hx = ex * 0.5;
  const hy = ey * 0.5;
  const hz = ez * 0.5;
  return {
    ...fields,
    min: [cx - hx, cy - hy, cz - hz],
    max: [cx + hx, cy + hy, cz + hz],
  };
}

/** Construct an oriented OBB `PickBox` from a `SheetFrame3D` and encoded Sigma pick fields. */
export function packSigmaPickBoxFromFrame(
  frame: SheetFrame3D,
  fields: SigmaPickBoxFields,
): PickBox {
  const aabb = sheetFrameWorldAabb(frame);
  return {
    ...fields,
    min: aabb.min,
    max: aabb.max,
    frame,
  };
}

function isSpatialSceneLike(
  value: Readonly<Record<string, SigmaPickBoxMeta>> | SigmaSpatialScene,
): value is SigmaSpatialScene {
  return 'pickMetaByPartId' in value && typeof value.pickMetaByPartId === 'object' && value.pickMetaByPartId !== null;
}

/**
 * Decode a `PickHit` from untouched `src/render/pick.ts` into a full `SigmaPickIdentity`,
 * resolving rich `metaByPartId` entries and synthesizing exact `(row, col)` cell readouts
 * when hitting an oriented `SheetFrame3D` sheet!
 *
 * Accepts either `metaByPartId` directly or a full `SigmaSpatialScene` (satisfying `SigmaPickDecoder`).
 */
export function pickHitToSigmaCell(
  hit: PickHit | null,
  metaOrScene: Readonly<Record<string, SigmaPickBoxMeta>> | SigmaSpatialScene,
): SigmaPickIdentity | null {
  if (hit === null) return null;

  const isScene = isSpatialSceneLike(metaOrScene);
  const metaByPartId = isScene ? metaOrScene.pickMetaByPartId : metaOrScene;
  const meta: SigmaPickBoxMeta | undefined =
    hit.partId !== undefined ? metaByPartId[hit.partId] : undefined;

  const tag = hit.semanticTag ?? meta?.semanticTag ?? '';
  const viewId: SigmaSpatial3DViewId =
    meta?.viewId ??
    parseSigmaViewId(parseTagToken(tag, 'view')) ??
    (isScene ? metaOrScene.viewId : 'macro');
  const role: SigmaPickRole =
    meta?.role ?? parseSigmaPickRole(parseTagToken(tag, 'role')) ?? 'spine_layer';

  const layerIndex =
    parseTagInt(tag, 'layer') ??
    meta?.layerIndex ??
    (hit.stateTokenIndex !== undefined ? hit.stateTokenIndex : null);
  const slotIndex =
    parseTagInt(tag, 'slot') ??
    meta?.slotIndex ??
    (hit.groupIndex !== undefined ? hit.groupIndex : null);
  const streamBranch =
    parseSigmaStreamBranch(parseTagToken(tag, 'branch')) ??
    meta?.streamBranch ??
    towerRoleToStreamBranch(hit.towerRole);
  const tokenIndex =
    parseTagInt(tag, 'token') ??
    (hit.tokenIndex !== undefined ? hit.tokenIndex : null) ??
    meta?.tokenIndex ??
    null;
  const stepIndex =
    parseTagInt(tag, 'step') ??
    (hit.tapIndex !== undefined ? hit.tapIndex : null) ??
    meta?.stepIndex ??
    null;

  const row = hit.hitRow !== undefined ? hit.hitRow : null;
  const col = hit.hitCol !== undefined ? hit.hitCol : null;

  const metrics: SigmaPickMetric[] = meta ? [...meta.metrics] : [];
  let resolvedCellGrid: ActiveSheetCellGrid | undefined = meta?.cellGrid;
  let resolvedPopover: CellPopoverSpec | undefined = meta?.popover;

  if (row !== null && col !== null) {
    if (
      resolvedCellGrid !== undefined &&
      row >= 0 &&
      row < resolvedCellGrid.rows &&
      col >= 0 &&
      col < resolvedCellGrid.cols
    ) {
      const idx = row * resolvedCellGrid.cols + col;
      const rawVal = idx < resolvedCellGrid.values.length ? resolvedCellGrid.values[idx]! : 0;
      const isMasked =
        resolvedCellGrid.masked !== undefined &&
        idx < resolvedCellGrid.masked.length &&
        resolvedCellGrid.masked[idx]! > 0.5;
      const formattedVal = formatSigmaCellValue(
        rawVal,
        resolvedCellGrid.format ?? 'signed',
        isMasked,
      );
      const rowLabel = resolvedCellGrid.rowLabels?.[row] ?? `r${row}`;
      const colLabel = resolvedCellGrid.colLabels?.[col] ?? `c${col}`;

      metrics.push(
        Object.freeze({
          label: `Cell [${rowLabel}, ${colLabel}]`,
          value: formattedVal,
        }),
      );

      resolvedCellGrid = {
        ...resolvedCellGrid,
        activeRow: row,
        activeCol: col,
      };

      const cellWorld = computeSheetCellWorldPos(resolvedCellGrid, col, row, 0.5);
      resolvedPopover = {
        world: cellWorld,
        tensorLabel: meta?.popover?.tensorLabel ?? meta?.title ?? hit.tensorKey ?? role,
        coordLabel: `[${rowLabel}, ${colLabel}] (r=${row}, c=${col})`,
        ...(meta?.popover?.badge !== undefined
          ? { badge: meta.popover.badge }
          : meta?.badge !== undefined
            ? { badge: meta.badge }
            : {}),
        equation: meta?.popover?.equation ?? `cell(${row}, ${col})`,
        valueText: `= ${formattedVal}`,
        ...(meta?.popover?.operandColors !== undefined
          ? { operandColors: meta.popover.operandColors }
          : {}),
        ...(meta?.popover?.sourceWorlds !== undefined
          ? { sourceWorlds: meta.popover.sourceWorlds }
          : {}),
      };
    } else {
      metrics.push(
        Object.freeze({
          label: 'Cell (row, col)',
          value: `(${row}, ${col})`,
        }),
      );
    }
  }

  const title =
    meta?.title ??
    `${role.replace(/_/g, ' ')}${layerIndex !== null ? ` L${layerIndex}` : ''}${slotIndex !== null ? ` slot ${slotIndex}` : ''}`;
  const summary =
    meta?.summary ??
    (row !== null && col !== null
      ? `Picked ${hit.partId ?? role} at cell (${row}, ${col}).`
      : `Picked ${hit.partId ?? role}.`);

  return Object.freeze({
    viewId,
    role,
    layerIndex,
    slotIndex,
    streamBranch,
    tokenIndex,
    stepIndex,
    semanticTag: tag,
    title,
    summary,
    metrics: Object.freeze(metrics),
    ...(meta?.badge !== undefined ? { badge: meta.badge } : {}),
    ...(hit.partId !== undefined
      ? { partId: hit.partId }
      : meta?.partId !== undefined
        ? { partId: meta.partId }
        : {}),
    row,
    col,
    worldPoint: hit.point,
    ...(resolvedPopover !== undefined ? { popover: resolvedPopover } : {}),
    ...(resolvedCellGrid !== undefined ? { cellGrid: resolvedCellGrid } : {}),
  });
}

// ============================================================================
// 9. WORLD AABB & DEFAULT CAMERA PRESET HELPERS
// ============================================================================

export function computeSigmaBoundsFromPoints(points: readonly Vec3[], pad = 0.5): AABB {
  if (points.length === 0) {
    return {
      min: [-pad, -pad, -pad],
      max: [pad, pad, pad],
    };
  }
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < points.length; i += 1) {
    const p = points[i]!;
    if (p[0] < minX) minX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[2] < minZ) minZ = p[2];
    if (p[0] > maxX) maxX = p[0];
    if (p[1] > maxY) maxY = p[1];
    if (p[2] > maxZ) maxZ = p[2];
  }
  return {
    min: [minX - pad, minY - pad, minZ - pad],
    max: [maxX + pad, maxY + pad, maxZ + pad],
  };
}

export function mergeSigmaAabbs(aabbs: readonly AABB[]): AABB {
  if (aabbs.length === 0) {
    return { min: [-1, -1, -1], max: [1, 1, 1] };
  }
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < aabbs.length; i += 1) {
    const b = aabbs[i]!;
    if (b.min[0] < minX) minX = b.min[0];
    if (b.min[1] < minY) minY = b.min[1];
    if (b.min[2] < minZ) minZ = b.min[2];
    if (b.max[0] > maxX) maxX = b.max[0];
    if (b.max[1] > maxY) maxY = b.max[1];
    if (b.max[2] > maxZ) maxZ = b.max[2];
  }
  return {
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
  };
}

/** Build a view-default `SigmaCameraPreset` aligned to `SIGMA_VIEW_DESCRIPTORS`. */
export function buildDefaultSigmaCameraPreset(
  viewId: SigmaSpatial3DViewId,
  bounds: AABB,
  distanceScale = 1.0,
  targetOffset?: Vec3,
): SigmaCameraPreset {
  const desc = getSigmaViewDescriptor(viewId);
  return Object.freeze({
    azimuthDeg: desc.defaultCameraAzimuthDeg,
    elevationDeg: desc.defaultCameraElevationDeg,
    distanceScale,
    ...(targetOffset !== undefined ? { targetOffset } : {}),
    bounds,
  });
}

/** Derive an initial world camera position from `preset` for initial back-to-front flow sorting. */
export function computeDefaultCameraPosFromPreset(preset: SigmaCameraPreset): Vec3 {
  const basis = computeCameraBasis(preset.azimuthDeg, preset.elevationDeg);
  const b = preset.bounds;
  const cx = (b.min[0] + b.max[0]) * 0.5 + (preset.targetOffset?.[0] ?? 0);
  const cy = (b.min[1] + b.max[1]) * 0.5 + (preset.targetOffset?.[1] ?? 0);
  const cz = (b.min[2] + b.max[2]) * 0.5 + (preset.targetOffset?.[2] ?? 0);
  const diag = Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]);
  const dist = Math.max(4.0, diag * 1.45 * preset.distanceScale);
  return add3([cx, cy, cz], scale3(basis.eyeDir, dist));
}

// ============================================================================
// 10. EXHAUSTIVE HEADLESS SCENE VALIDATOR (`validateSigmaSceneGeometry`)
// ============================================================================

function countNonFiniteArray(
  arr: ArrayLike<number>,
  label: string,
  errors: string[],
): number {
  let bad = 0;
  let firstBadIndex = -1;
  let firstBadValue = 0;
  for (let i = 0; i < arr.length; i += 1) {
    const v = arr[i]!;
    if (!Number.isFinite(v)) {
      if (firstBadIndex < 0) {
        firstBadIndex = i;
        firstBadValue = v;
      }
      bad += 1;
    }
  }
  if (bad > 0) {
    errors.push(
      `Non-finite float (${String(firstBadValue)}) at ${label}[${firstBadIndex}] (${bad} total non-finite)`,
    );
  }
  return bad;
}

function countNonFiniteScalar(val: number | undefined, label: string, errors: string[]): number {
  if (val === undefined) return 0;
  if (!Number.isFinite(val)) {
    errors.push(`Non-finite float (${String(val)}) in ${label}`);
    return 1;
  }
  return 0;
}

function countNonFiniteVec3(v: Vec3, label: string, errors: string[]): number {
  let bad = 0;
  for (let i = 0; i < 3; i += 1) {
    if (!Number.isFinite(v[i]!)) bad += 1;
  }
  if (bad > 0) {
    errors.push(`Non-finite Vec3 in ${label}`);
  }
  return bad;
}

function countNonFiniteGlassManifold(
  item: NonNullable<SigmaSpatialScene['glass']>[number],
  idx: number,
  viewId: string,
  errors: string[],
): number {
  const prefix = `${viewId}.glass[${idx}]`;
  let bad = 0;
  bad += countNonFiniteVec3(item.tint, `${prefix}.tint`, errors);
  bad += countNonFiniteScalar(item.signal, `${prefix}.signal`, errors);
  bad += countNonFiniteScalar(item.opacity, `${prefix}.opacity`, errors);
  bad += countNonFiniteScalar(item.frost, `${prefix}.frost`, errors);
  bad += countNonFiniteScalar(item.radial, `${prefix}.radial`, errors);
  if (item.kind === 'sphere') {
    bad += countNonFiniteVec3(item.center, `${prefix}.center`, errors);
    bad += countNonFiniteScalar(item.radius, `${prefix}.radius`, errors);
  } else if (item.kind === 'tube') {
    bad += countNonFiniteScalar(item.radius, `${prefix}.radius`, errors);
    for (let p = 0; p < item.points.length; p += 1) {
      bad += countNonFiniteVec3(item.points[p]!, `${prefix}.points[${p}]`, errors);
    }
  } else if (item.kind === 'frustum') {
    bad += countNonFiniteVec3(item.start, `${prefix}.start`, errors);
    bad += countNonFiniteVec3(item.end, `${prefix}.end`, errors);
    bad += countNonFiniteScalar(item.radius, `${prefix}.radius`, errors);
    bad += countNonFiniteScalar(item.endRadius, `${prefix}.endRadius`, errors);
  } else if (item.kind === 'sector') {
    bad += countNonFiniteVec3(item.apex, `${prefix}.apex`, errors);
    bad += countNonFiniteScalar(item.thickness, `${prefix}.thickness`, errors);
    for (let r = 0; r < item.rim.length; r += 1) {
      bad += countNonFiniteVec3(item.rim[r]!, `${prefix}.rim[${r}]`, errors);
    }
  } else {
    // Defensively scan runtime slab/bead shapes if attached to scene.glass.
    const extra = item as unknown as Record<string, unknown>;
    if (Array.isArray(extra.center) && extra.center.length === 3) {
      bad += countNonFiniteArray(extra.center as number[], `${prefix}.center`, errors);
    }
    if (Array.isArray(extra.extent) && extra.extent.length === 3) {
      bad += countNonFiniteArray(extra.extent as number[], `${prefix}.extent`, errors);
    }
    if (typeof extra.radius === 'number') {
      bad += countNonFiniteScalar(extra.radius, `${prefix}.radius`, errors);
    }
    if (typeof extra.valueScale === 'number') {
      bad += countNonFiniteScalar(extra.valueScale, `${prefix}.valueScale`, errors);
    }
    if (Array.isArray(extra.texRect)) {
      bad += countNonFiniteArray(extra.texRect as number[], `${prefix}.texRect`, errors);
    }
    if (Array.isArray(extra.reveal)) {
      bad += countNonFiniteArray(extra.reveal as number[], `${prefix}.reveal`, errors);
    }
    if (Array.isArray(extra.axes)) {
      for (let a = 0; a < extra.axes.length; a += 1) {
        const ax = extra.axes[a];
        if (Array.isArray(ax) && ax.length === 3) {
          bad += countNonFiniteArray(ax as number[], `${prefix}.axes[${a}]`, errors);
        }
      }
    }
  }
  return bad;
}

function countNonFiniteStudioFloor(
  floor: NonNullable<SigmaSpatialScene['floor']>,
  viewId: string,
  errors: string[],
): number {
  const prefix = `${viewId}.floor`;
  let bad = 0;
  bad += countNonFiniteScalar(floor.y, `${prefix}.y`, errors);
  bad += countNonFiniteScalar(floor.radius, `${prefix}.radius`, errors);
  bad += countNonFiniteScalar(floor.spacing, `${prefix}.spacing`, errors);
  for (let i = 0; i < floor.contacts.length; i += 1) {
    bad += countNonFiniteArray(floor.contacts[i]!, `${prefix}.contacts[${i}]`, errors);
  }
  return bad;
}

function countNonFiniteAabb(bounds: AABB, label: string, errors: string[]): number {
  let bad = 0;
  for (let axis = 0; axis < 3; axis += 1) {
    const lo = bounds.min[axis]!;
    const hi = bounds.max[axis]!;
    if (!Number.isFinite(lo)) bad += 1;
    if (!Number.isFinite(hi)) bad += 1;
    if (Number.isFinite(lo) && Number.isFinite(hi) && hi < lo) {
      errors.push(`Inverted AABB axis ${axis} in ${label} (${lo} > ${hi})`);
    }
  }
  if (bad > 0) {
    errors.push(`Non-finite AABB coordinates in ${label}`);
  }
  return bad;
}

function verifyAtlasFootprintBinaryG(
  atlas: Rg32fValueAtlas,
  region: SigmaAtlasRegionBox,
): string | null {
  const { width, height, data } = atlas;
  if (width <= 0 || height <= 0 || data.length !== width * height * 2) {
    return `invalid RG32F atlas storage (${width}x${height}, len=${data.length})`;
  }
  if (
    region.x0 < 0 ||
    region.y0 < 0 ||
    region.cols <= 0 ||
    region.rows <= 0 ||
    region.x0 + region.cols > width ||
    region.y0 + region.rows > height
  ) {
    return `region '${region.id}' lies outside ${width}x${height} atlas`;
  }
  for (let y = region.y0; y < region.y0 + region.rows; y += 1) {
    for (let x = region.x0; x < region.x0 + region.cols; x += 1) {
      const idx = (y * width + x) * 2;
      const r = data[idx]!;
      const g = data[idx + 1]!;
      if (!Number.isFinite(r)) {
        return `region '${region.id}' contains non-finite R at (${x},${y})`;
      }
      if (!isStrictBinaryMaskChannel(g)) {
        return `region '${region.id}' contains non-binary G=${String(g)} at (${x},${y})`;
      }
    }
  }
  return null;
}

/**
 * Exhaustive headless scene integrity validator checking:
 *   1. Every float in `solids`, `lines`, `ribbons`, `flatFlowVertices`, `sheets`, `sheetBasis`,
 *      `sheetReveal`, `atlas.data`, `bounds`, `cameraPreset`, `pickBoxes`, `landmarks`,
 *      `calipers`, and optional overlays is strictly finite (`0` NaN/Inf).
 *   2. Exact buffer strides and every `flatFlowIndices[i] < flatFlowVertices.length / 10`.
 *   3. `SigmaCausalMaskError` hard re-check across `sheetMaskAuditMeta` and `sheets` buffer
 *      (throws `SigmaCausalMaskError` when `options.throwOnCausalMaskViolation !== false`).
 *   4. Live re-audit of `atlasAudit` (`overlapCount === 0`, `outOfBoundsCount === 0`,
 *      `invalidMaskChannelCount === 0`, and `atlas.data.byteLength <= viewDesc.atlasBudgetBytes`).
 *   5. Zero literal `Infinity`, `∞`, `NaN`, or `undefined` across all landmarks, calipers,
 *      provenance badges, summary metrics, pick boxes/metadata, and cell popovers/grids.
 */
export function validateSigmaSceneGeometry(
  scene: SigmaSpatialScene,
  options: SigmaSceneValidationOptions = {},
): SigmaSceneValidationResult {
  const throwOnCausalMaskViolation = options.throwOnCausalMaskViolation ?? true;
  const viewDesc = getSigmaViewDescriptor(scene.viewId);
  const maxAtlasBytes = Math.min(
    options.maxAtlasBytes ?? viewDesc.atlasBudgetBytes,
    SIGMA_MAX_TOTAL_ATLAS_BYTES,
  );

  const errors: string[] = [];
  const warnings: string[] = [];
  let nonFiniteFloatCount = 0;
  let forbiddenStringCount = 0;
  let causalMaskViolationCount = 0;

  const checkString = (text: string | undefined | null, path: string): void => {
    if (text === undefined || text === null) return;
    const hit = findForbiddenSigmaString(text);
    if (hit !== null) {
      forbiddenStringCount += 1;
      errors.push(`Forbidden literal '${hit}' in ${path}: "${text}"`);
    }
  };

  // --- 1. Finite float & stride verification across all 5 frozen passes + atlas + bounds ---
  nonFiniteFloatCount += countNonFiniteArray(scene.solids, `${scene.viewId}.solids`, errors);
  nonFiniteFloatCount += countNonFiniteArray(scene.lines, `${scene.viewId}.lines`, errors);
  nonFiniteFloatCount += countNonFiniteArray(scene.ribbons, `${scene.viewId}.ribbons`, errors);
  nonFiniteFloatCount += countNonFiniteArray(
    scene.flatFlowVertices,
    `${scene.viewId}.flatFlowVertices`,
    errors,
  );
  nonFiniteFloatCount += countNonFiniteArray(scene.sheets, `${scene.viewId}.sheets`, errors);
  nonFiniteFloatCount += countNonFiniteArray(scene.sheetBasis, `${scene.viewId}.sheetBasis`, errors);
  nonFiniteFloatCount += countNonFiniteArray(
    scene.sheetReveal,
    `${scene.viewId}.sheetReveal`,
    errors,
  );
  nonFiniteFloatCount += countNonFiniteArray(
    scene.atlas.data,
    `${scene.viewId}.atlas.data`,
    errors,
  );
  nonFiniteFloatCount += countNonFiniteAabb(scene.bounds, `${scene.viewId}.bounds`, errors);
  nonFiniteFloatCount += countNonFiniteAabb(
    scene.cameraPreset.bounds,
    `${scene.viewId}.cameraPreset.bounds`,
    errors,
  );

  if (!Number.isFinite(scene.cameraPreset.azimuthDeg)) {
    nonFiniteFloatCount += 1;
    errors.push(`Non-finite cameraPreset.azimuthDeg in ${scene.viewId}`);
  }
  if (!Number.isFinite(scene.cameraPreset.elevationDeg)) {
    nonFiniteFloatCount += 1;
    errors.push(`Non-finite cameraPreset.elevationDeg in ${scene.viewId}`);
  }
  if (!Number.isFinite(scene.cameraPreset.distanceScale) || scene.cameraPreset.distanceScale <= 0) {
    if (!Number.isFinite(scene.cameraPreset.distanceScale)) nonFiniteFloatCount += 1;
    errors.push(`Invalid cameraPreset.distanceScale in ${scene.viewId}`);
  }
  if (scene.cameraPreset.targetOffset !== undefined) {
    nonFiniteFloatCount += countNonFiniteVec3(
      scene.cameraPreset.targetOffset,
      `${scene.viewId}.cameraPreset.targetOffset`,
      errors,
    );
  }
  if (scene.glass !== undefined) {
    for (let i = 0; i < scene.glass.length; i += 1) {
      nonFiniteFloatCount += countNonFiniteGlassManifold(
        scene.glass[i]!,
        i,
        scene.viewId,
        errors,
      );
    }
  }
  if (scene.floor !== undefined) {
    nonFiniteFloatCount += countNonFiniteStudioFloor(scene.floor, scene.viewId, errors);
  }

  if (scene.solids.length < scene.solidCount * SOLID_INSTANCE_FLOATS) {
    errors.push(`${scene.viewId}.solids shorter than solidCount * ${SOLID_INSTANCE_FLOATS}`);
  }
  if (scene.solids.length % SOLID_INSTANCE_FLOATS !== 0) {
    errors.push(`${scene.viewId}.solids length not divisible by ${SOLID_INSTANCE_FLOATS}`);
  }
  if (scene.lines.length < scene.lineCount * LINE_INSTANCE_FLOATS) {
    errors.push(`${scene.viewId}.lines shorter than lineCount * ${LINE_INSTANCE_FLOATS}`);
  }
  if (scene.lines.length % LINE_INSTANCE_FLOATS !== 0) {
    errors.push(`${scene.viewId}.lines length not divisible by ${LINE_INSTANCE_FLOATS}`);
  }
  if (scene.ribbons.length < scene.ribbonCount * RIBBON_INSTANCE_FLOATS) {
    errors.push(`${scene.viewId}.ribbons shorter than ribbonCount * ${RIBBON_INSTANCE_FLOATS}`);
  }
  if (scene.ribbons.length % RIBBON_INSTANCE_FLOATS !== 0) {
    errors.push(`${scene.viewId}.ribbons length not divisible by ${RIBBON_INSTANCE_FLOATS}`);
  }

  // --- 2. FlatFlow vertex stride & index bounds ---
  if (scene.flatFlowVertices.length % FLOW_RIBBON_VERTEX_FLOATS !== 0) {
    errors.push(
      `${scene.viewId}.flatFlowVertices length (${scene.flatFlowVertices.length}) not divisible by ${FLOW_RIBBON_VERTEX_FLOATS}`,
    );
  }
  const flatFlowVertexCount = Math.floor(scene.flatFlowVertices.length / FLOW_RIBBON_VERTEX_FLOATS);
  if (scene.flatFlowIndices.length % 3 !== 0) {
    errors.push(
      `${scene.viewId}.flatFlowIndices length (${scene.flatFlowIndices.length}) not divisible by 3`,
    );
  }
  for (let i = 0; i < scene.flatFlowIndices.length; i += 1) {
    const idx = scene.flatFlowIndices[i]!;
    if (idx >= flatFlowVertexCount) {
      errors.push(
        `${scene.viewId}.flatFlowIndices[${i}]=${idx} out of bounds for ${flatFlowVertexCount} vertices`,
      );
      break;
    }
  }

  // --- 3. Sheet buffer strides & SigmaCausalMaskError re-check ---
  if (scene.sheets.length < scene.sheetCount * SHEET_INSTANCE_FLOATS) {
    errors.push(`${scene.viewId}.sheets shorter than sheetCount * ${SHEET_INSTANCE_FLOATS}`);
  }
  if (scene.sheets.length % SHEET_INSTANCE_FLOATS !== 0) {
    errors.push(`${scene.viewId}.sheets length not divisible by ${SHEET_INSTANCE_FLOATS}`);
  }
  if (scene.sheetBasis.length < scene.sheetCount * SHEET_BASIS_FLOATS) {
    errors.push(`${scene.viewId}.sheetBasis shorter than sheetCount * ${SHEET_BASIS_FLOATS}`);
  }
  if (scene.sheetReveal.length < scene.sheetCount * SHEET_REVEAL_FLOATS) {
    errors.push(`${scene.viewId}.sheetReveal shorter than sheetCount * ${SHEET_REVEAL_FLOATS}`);
  }
  if (scene.sheetMaskAuditMeta.length !== scene.sheetCount) {
    errors.push(
      `${scene.viewId}.sheetMaskAuditMeta length (${scene.sheetMaskAuditMeta.length}) !== sheetCount (${scene.sheetCount})`,
    );
  }

  const regionById = new Map<string, SigmaAtlasRegionBox>();
  for (let i = 0; i < scene.atlasAudit.regions.length; i += 1) {
    const reg = scene.atlasAudit.regions[i]!;
    regionById.set(reg.id, reg);
  }

  const recordCausalViolation = (sheetKind: number, msg: string, regionId = ''): void => {
    causalMaskViolationCount += 1;
    errors.push(msg);
    if (throwOnCausalMaskViolation) {
      throw new SigmaCausalMaskError(sheetKind, msg, regionId);
    }
  };

  for (let i = 0; i < scene.sheetCount; i += 1) {
    const base = i * SHEET_INSTANCE_FLOATS;
    if (base + SHEET_INSTANCE_FLOATS > scene.sheets.length) break;
    const sheetKind = Math.round(scene.sheets[base + 8]!);
    const rect: TexRect = [
      scene.sheets[base + 13]!,
      scene.sheets[base + 14]!,
      scene.sheets[base + 15]!,
      scene.sheets[base + 16]!,
    ];
    const auditEntry = scene.sheetMaskAuditMeta[i];
    if (auditEntry !== undefined) {
      if (auditEntry.sheetIndex !== i) {
        errors.push(
          `${scene.viewId}.sheetMaskAuditMeta[${i}].sheetIndex (${auditEntry.sheetIndex}) !== ${i}`,
        );
      }
      if (auditEntry.sheetKind !== sheetKind) {
        errors.push(
          `${scene.viewId}.sheetMaskAuditMeta[${i}].sheetKind (${auditEntry.sheetKind}) !== buffer sheetKind (${sheetKind})`,
        );
      }
    }

    if (sheetKind === SHEET_KIND_CAUSAL_SCORES || sheetKind === SHEET_KIND_CAUSAL_SOFTMAX) {
      const regId = auditEntry?.regionId ?? '';
      if (!isValidLiveTexRect(rect)) {
        recordCausalViolation(
          sheetKind,
          `Causal/score sheet ${scene.viewId}.sheets[${i}] (sheetKind=${sheetKind}) lacks valid live RG32F TexRect ([${rect.join(', ')}]).`,
          regId,
        );
        continue;
      }
      if (auditEntry === undefined || !auditEntry.hasLiveTexRect || regId.trim().length === 0) {
        recordCausalViolation(
          sheetKind,
          `Causal/score sheet ${scene.viewId}.sheets[${i}] (sheetKind=${sheetKind}) lacks registered sheetMaskAuditMeta regionId.`,
          regId,
        );
        continue;
      }
      const reg = regionById.get(regId);
      if (reg === undefined) {
        recordCausalViolation(
          sheetKind,
          `Causal/score sheet ${scene.viewId}.sheets[${i}] references unregistered atlas regionId '${regId}'.`,
          regId,
        );
        continue;
      }
      const expectedRect: TexRect = [
        reg.x0 / Math.max(1, scene.atlas.width),
        reg.y0 / Math.max(1, scene.atlas.height),
        reg.cols / Math.max(1, scene.atlas.width),
        reg.rows / Math.max(1, scene.atlas.height),
      ];
      let rectMatches = true;
      for (let k = 0; k < 4; k += 1) {
        if (Math.abs(expectedRect[k]! - rect[k]!) > 1e-5) {
          rectMatches = false;
          break;
        }
      }
      if (!rectMatches) {
        recordCausalViolation(
          sheetKind,
          `Causal/score sheet ${scene.viewId}.sheets[${i}] TexRect [${rect.join(', ')}] does not match atlas region '${regId}' [${expectedRect.join(', ')}].`,
          regId,
        );
        continue;
      }
      const footprintErr = verifyAtlasFootprintBinaryG(scene.atlas, reg);
      if (footprintErr !== null) {
        recordCausalViolation(
          sheetKind,
          `Causal/score sheet ${scene.viewId}.sheets[${i}] failed binary RG32F mask check: ${footprintErr}.`,
          regId,
        );
      }
    }
  }

  for (let i = 0; i < scene.sheetMaskAuditMeta.length; i += 1) {
    const entry = scene.sheetMaskAuditMeta[i]!;
    if (
      (entry.sheetKind === SHEET_KIND_CAUSAL_SCORES ||
        entry.sheetKind === SHEET_KIND_CAUSAL_SOFTMAX) &&
      (!entry.hasLiveTexRect || entry.regionId.trim().length === 0 || !regionById.has(entry.regionId))
    ) {
      if (i >= scene.sheetCount) {
        recordCausalViolation(
          entry.sheetKind,
          `Orphan sheetMaskAuditMeta[${i}] (sheetKind=${entry.sheetKind}) has invalid or unregistered causal mask binding.`,
          entry.regionId,
        );
      }
    }
  }

  // --- 4. Atlas layout, binary G channel & byte-budget re-verification ---
  const expectedAtlasFloats = scene.atlas.width * scene.atlas.height * 2;
  if (scene.atlas.data.length !== expectedAtlasFloats) {
    errors.push(
      `${scene.viewId}.atlas.data length (${scene.atlas.data.length}) !== 2 * ${scene.atlas.width} * ${scene.atlas.height}`,
    );
  }
  if (scene.atlas.data.byteLength > maxAtlasBytes) {
    errors.push(
      `${scene.viewId}.atlas.data.byteLength (${scene.atlas.data.byteLength} B) exceeds view budget (${maxAtlasBytes} B)`,
    );
  }
  if (scene.atlasAudit.overlapCount !== 0) {
    errors.push(
      `${scene.viewId}.atlasAudit.overlapCount (${scene.atlasAudit.overlapCount}) must be 0`,
    );
  }
  if (scene.atlasAudit.outOfBoundsCount !== 0) {
    errors.push(
      `${scene.viewId}.atlasAudit.outOfBoundsCount (${scene.atlasAudit.outOfBoundsCount}) must be 0`,
    );
  }
  if (scene.atlasAudit.invalidMaskChannelCount !== 0) {
    errors.push(
      `${scene.viewId}.atlasAudit.invalidMaskChannelCount (${scene.atlasAudit.invalidMaskChannelCount}) must be 0`,
    );
  }
  if (scene.atlasAudit.byteLength > maxAtlasBytes) {
    errors.push(
      `${scene.viewId}.atlasAudit.byteLength (${scene.atlasAudit.byteLength} B) exceeds budget (${maxAtlasBytes} B)`,
    );
  }

  // Independent live recomputation so stale or forged `atlasAudit` objects cannot bypass checks.
  const liveAudit = auditSigmaAtlasLayout(scene.atlas, scene.atlasAudit.regions);
  if (liveAudit.overlapCount !== 0) {
    errors.push(
      `Live atlas audit detected ${liveAudit.overlapCount} overlapping texels in ${scene.viewId}`,
    );
  }
  if (liveAudit.outOfBoundsCount !== 0) {
    errors.push(
      `Live atlas audit detected ${liveAudit.outOfBoundsCount} out-of-bounds texels in ${scene.viewId}`,
    );
  }
  if (liveAudit.invalidMaskChannelCount !== 0) {
    errors.push(
      `Live atlas audit detected ${liveAudit.invalidMaskChannelCount} non-binary RG32F G-channel texels in ${scene.viewId}`,
    );
  }
  if (scene.atlasAudit.width !== scene.atlas.width || scene.atlasAudit.height !== scene.atlas.height) {
    errors.push(
      `${scene.viewId}.atlasAudit dims (${scene.atlasAudit.width}x${scene.atlasAudit.height}) !== atlas dims (${scene.atlas.width}x${scene.atlas.height})`,
    );
  }

  const expectedKey = computeSigmaAtlasContentKey(scene.atlas);
  if (scene.atlasContentKey.trim().length === 0) {
    errors.push(`${scene.viewId}.atlasContentKey must be a non-empty deterministic content key`);
  } else if (scene.atlasContentKey !== expectedKey) {
    warnings.push(
      `${scene.viewId}.atlasContentKey differs from computed dual-hash key (${expectedKey})`,
    );
  }

  // --- 5. Pick boxes, landmarks, calipers & overlays finiteness + forbidden string checks ---
  for (let i = 0; i < scene.pickBoxes.length; i += 1) {
    const pb = scene.pickBoxes[i]!;
    nonFiniteFloatCount += countNonFiniteAabb(
      { min: pb.min, max: pb.max },
      `${scene.viewId}.pickBoxes[${i}]`,
      errors,
    );
    if (pb.frame !== undefined) {
      nonFiniteFloatCount += countNonFiniteVec3(
        pb.frame.center,
        `${scene.viewId}.pickBoxes[${i}].frame.center`,
        errors,
      );
      nonFiniteFloatCount += countNonFiniteVec3(
        pb.frame.extent,
        `${scene.viewId}.pickBoxes[${i}].frame.extent`,
        errors,
      );
      nonFiniteFloatCount += countNonFiniteVec3(
        pb.frame.axisU,
        `${scene.viewId}.pickBoxes[${i}].frame.axisU`,
        errors,
      );
      nonFiniteFloatCount += countNonFiniteVec3(
        pb.frame.axisN,
        `${scene.viewId}.pickBoxes[${i}].frame.axisN`,
        errors,
      );
      nonFiniteFloatCount += countNonFiniteVec3(
        pb.frame.axisV,
        `${scene.viewId}.pickBoxes[${i}].frame.axisV`,
        errors,
      );
    }
    checkString(pb.partId, `${scene.viewId}.pickBoxes[${i}].partId`);
    checkString(pb.semanticTag, `${scene.viewId}.pickBoxes[${i}].semanticTag`);
    checkString(pb.tensorKey, `${scene.viewId}.pickBoxes[${i}].tensorKey`);
  }

  const metaKeys = Object.keys(scene.pickMetaByPartId);
  for (let i = 0; i < metaKeys.length; i += 1) {
    const key = metaKeys[i]!;
    const meta = scene.pickMetaByPartId[key]!;
    const prefix = `${scene.viewId}.pickMetaByPartId['${key}']`;
    checkString(meta.title, `${prefix}.title`);
    checkString(meta.summary, `${prefix}.summary`);
    checkString(meta.badge, `${prefix}.badge`);
    checkString(meta.semanticTag, `${prefix}.semanticTag`);
    for (let m = 0; m < meta.metrics.length; m += 1) {
      checkString(meta.metrics[m]!.label, `${prefix}.metrics[${m}].label`);
      checkString(meta.metrics[m]!.value, `${prefix}.metrics[${m}].value`);
    }
    if (meta.popover !== undefined) {
      nonFiniteFloatCount += countNonFiniteVec3(meta.popover.world, `${prefix}.popover.world`, errors);
      checkString(meta.popover.tensorLabel, `${prefix}.popover.tensorLabel`);
      checkString(meta.popover.coordLabel, `${prefix}.popover.coordLabel`);
      checkString(meta.popover.badge, `${prefix}.popover.badge`);
      checkString(meta.popover.equation, `${prefix}.popover.equation`);
      checkString(meta.popover.valueText, `${prefix}.popover.valueText`);
    }
    if (meta.cellGrid !== undefined) {
      nonFiniteFloatCount += countNonFiniteVec3(
        meta.cellGrid.originWorld,
        `${prefix}.cellGrid.originWorld`,
        errors,
      );
      nonFiniteFloatCount += countNonFiniteVec3(
        meta.cellGrid.extent,
        `${prefix}.cellGrid.extent`,
        errors,
      );
      nonFiniteFloatCount += countNonFiniteVec3(
        meta.cellGrid.axisU,
        `${prefix}.cellGrid.axisU`,
        errors,
      );
      nonFiniteFloatCount += countNonFiniteVec3(
        meta.cellGrid.axisN,
        `${prefix}.cellGrid.axisN`,
        errors,
      );
      checkString(meta.cellGrid.colDimLabel, `${prefix}.cellGrid.colDimLabel`);
      checkString(meta.cellGrid.rowDimLabel, `${prefix}.cellGrid.rowDimLabel`);
      checkString(meta.cellGrid.activeValueTextOverride, `${prefix}.cellGrid.activeValueTextOverride`);
      if (meta.cellGrid.colLabels) {
        for (let c = 0; c < meta.cellGrid.colLabels.length; c += 1) {
          checkString(meta.cellGrid.colLabels[c], `${prefix}.cellGrid.colLabels[${c}]`);
        }
      }
      if (meta.cellGrid.rowLabels) {
        for (let r = 0; r < meta.cellGrid.rowLabels.length; r += 1) {
          checkString(meta.cellGrid.rowLabels[r], `${prefix}.cellGrid.rowLabels[${r}]`);
        }
      }
    }
  }

  for (let i = 0; i < scene.landmarks.length; i += 1) {
    const lm = scene.landmarks[i]!;
    nonFiniteFloatCount += countNonFiniteVec3(
      lm.world,
      `${scene.viewId}.landmarks[${i}].world`,
      errors,
    );
    checkString(lm.label, `${scene.viewId}.landmarks[${i}].label`);
    checkString(lm.sublabel, `${scene.viewId}.landmarks[${i}].sublabel`);
  }

  for (let i = 0; i < scene.calipers.length; i += 1) {
    const cal = scene.calipers[i]!;
    nonFiniteFloatCount += countNonFiniteVec3(
      cal.aWorld,
      `${scene.viewId}.calipers[${i}].aWorld`,
      errors,
    );
    nonFiniteFloatCount += countNonFiniteVec3(
      cal.bWorld,
      `${scene.viewId}.calipers[${i}].bWorld`,
      errors,
    );
    checkString(cal.label, `${scene.viewId}.calipers[${i}].label`);
  }

  for (let i = 0; i < scene.provenanceBadges.length; i += 1) {
    const b = scene.provenanceBadges[i]!;
    checkString(b.label, `${scene.viewId}.provenanceBadges[${i}].label`);
    checkString(b.detail, `${scene.viewId}.provenanceBadges[${i}].detail`);
  }

  for (let i = 0; i < scene.summaryMetrics.length; i += 1) {
    const sm = scene.summaryMetrics[i]!;
    checkString(sm.label, `${scene.viewId}.summaryMetrics[${i}].label`);
    checkString(sm.value, `${scene.viewId}.summaryMetrics[${i}].value`);
  }

  if (scene.activeCellGrids !== undefined) {
    for (let i = 0; i < scene.activeCellGrids.length; i += 1) {
      const grid = scene.activeCellGrids[i]!;
      const gridPath = `${scene.viewId}.activeCellGrids[${i}]`;
      nonFiniteFloatCount += countNonFiniteVec3(grid.originWorld, `${gridPath}.originWorld`, errors);
      nonFiniteFloatCount += countNonFiniteVec3(grid.extent, `${gridPath}.extent`, errors);
      nonFiniteFloatCount += countNonFiniteVec3(grid.axisU, `${gridPath}.axisU`, errors);
      nonFiniteFloatCount += countNonFiniteVec3(grid.axisN, `${gridPath}.axisN`, errors);
      for (let j = 0; j < grid.values.length; j += 1) {
        const v = grid.values[j]!;
        if (!Number.isFinite(v)) {
          const isExplicitMasked =
            grid.masked !== undefined && j < grid.masked.length && grid.masked[j]! > 0.5;
          if (!isExplicitMasked) {
            nonFiniteFloatCount += 1;
            errors.push(`Non-finite unmasked value in ${gridPath}.values[${j}]`);
            break;
          }
        }
      }
      checkString(grid.colDimLabel, `${gridPath}.colDimLabel`);
      checkString(grid.rowDimLabel, `${gridPath}.rowDimLabel`);
      checkString(grid.activeValueTextOverride, `${gridPath}.activeValueTextOverride`);
      if (grid.colLabels) {
        for (let c = 0; c < grid.colLabels.length; c += 1) {
          checkString(grid.colLabels[c], `${gridPath}.colLabels[${c}]`);
        }
      }
      if (grid.rowLabels) {
        for (let r = 0; r < grid.rowLabels.length; r += 1) {
          checkString(grid.rowLabels[r], `${gridPath}.rowLabels[${r}]`);
        }
      }
    }
  }

  if (scene.activeCellPopover !== undefined && scene.activeCellPopover !== null) {
    const pop = scene.activeCellPopover;
    const popPath = `${scene.viewId}.activeCellPopover`;
    nonFiniteFloatCount += countNonFiniteVec3(pop.world, `${popPath}.world`, errors);
    if (pop.sourceWorlds !== undefined) {
      for (let i = 0; i < pop.sourceWorlds.length; i += 1) {
        nonFiniteFloatCount += countNonFiniteVec3(
          pop.sourceWorlds[i]!.world,
          `${popPath}.sourceWorlds[${i}].world`,
          errors,
        );
      }
    }
    checkString(pop.tensorLabel, `${popPath}.tensorLabel`);
    checkString(pop.coordLabel, `${popPath}.coordLabel`);
    checkString(pop.badge, `${popPath}.badge`);
    checkString(pop.equation, `${popPath}.equation`);
    checkString(pop.valueText, `${popPath}.valueText`);
  }

  return Object.freeze({
    ok: errors.length === 0,
    errors: Object.freeze(errors),
    warnings: Object.freeze(warnings),
    stats: Object.freeze({
      viewId: scene.viewId,
      solidCount: scene.solidCount,
      lineCount: scene.lineCount,
      ribbonCount: scene.ribbonCount,
      sheetCount: scene.sheetCount,
      flatFlowVertexCount,
      flatFlowTriangleCount: Math.floor(scene.flatFlowIndices.length / 3),
      pickBoxCount: scene.pickBoxes.length,
      landmarkCount: scene.landmarks.length,
      caliperCount: scene.calipers.length,
      atlasByteLength: scene.atlas.data.byteLength,
      atlasUtilization: liveAudit.utilization,
      nonFiniteFloatCount,
      forbiddenStringCount,
      causalMaskViolationCount,
    }),
  });
}

/** Alias matching `SigmaSceneValidationOptions` doc reference in `src/sigma/scene/types.ts`. */
export const validateSigmaSpatialScene = validateSigmaSceneGeometry;
