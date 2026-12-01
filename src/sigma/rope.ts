/**
 * Exact IEEE-754 `bfloat16` Rounding, DeepSeek-V3 YaRN RoPE (`S6`), Split-Half Rotation,
 * Llama-4 Query Temperature Scaling, and `p = 257` `BF16` Phase-Snap Probe (`src/sigma/rope.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§3.1, §5.4, §7.2, §8.1 `S6`).
 *
 * Binding invariants:
 *   - Canonical RoPE base `Theta = 1_000_000` (zero `500000` anywhere).
 *   - `S6`: DeepSeek-V3 YaRN frequency ramp uses `effectiveFactor = maxPositionEmbeddings / originalMaxPositionEmbeddings`
 *     (`0.25` base / `0.50` instruct, NOT nominal `factor = 16.0`), while `attentionScaling` passes
 *     `nominalFactor` (`16.0`) to `mscale(nominalFactor, mscale) / mscale(nominalFactor, mscaleAllDim) === 1.0`.
 *   - Split-half rotation on `[x_i, x_{i + headDim / 2}]`.
 *   - Llama-4 query temperature scaling `1 + beta * log(1 + floor(pos / origMaxPos))` is strictly `1.0`
 *     for `pos < 16384` (preserving exact U-branch shift invariance) and `> 1.0` for `pos >= 16384`.
 *   - `f32ToBf16` implements exact IEEE-754 round-to-nearest-even via pure `DataView`/`Uint32` bit ops;
 *     `probeBf16RopeSnapAt257()` verifies `f32ToBf16(257) === 256` and exact `-1.0 rad` (`-57.2957795... deg`) snap.
 *
 * 100% clean-room original TypeScript — zero DOM, WebGL, Node built-ins, or ambient RNG.
 */

import type {
  SigmaBf16SnapProbe,
  SigmaMiniConfig,
  SigmaProductionConfig,
  SigmaRopeTables,
  SigmaYarnConfig,
} from './types';

// ============================================================================
// CONSTANTS & REUSABLE SCRATCH BUFFER FOR BIT-EXACT IEEE-754 BF16 ROUNDING
// ============================================================================

/** Canonical Sigma RoPE base frequency `Theta = 1_000_000`. */
export const SIGMA_ROPE_THETA = 1_000_000 as const;

/** Canonical Llama-4 query temperature scaling coefficient `beta = 0.1`. */
export const SIGMA_LLAMA4_SCALING_BETA = 0.1 as const;

/** Canonical original pretraining context length `16,384` governing Llama-4 bucket threshold. */
export const SIGMA_ORIGINAL_MAX_POS = 16_384 as const;

/** Exact degrees-per-radian conversion factor `180 / pi`. */
const RAD_TO_DEG = 180.0 / Math.PI;

/** Single 4-byte scratch buffer reused by `f32ToBf16` (zero per-call allocations). */
const BF16_SCRATCH_BUFFER = new ArrayBuffer(4);
const BF16_SCRATCH_VIEW = new DataView(BF16_SCRATCH_BUFFER);

// ============================================================================
// EXACT IEEE-754 BFLOAT16 ROUND-TO-NEAREST-EVEN (PURE BIT OPS)
// ============================================================================

/**
 * Converts a finite/infinite/NaN IEEE-754 `float32` value to its exact 16-bit `bfloat16`
 * bit pattern (`uint16`) using IEEE-754 round-to-nearest-even.
 */
export function f32ToBf16Bits(x: number): number {
  BF16_SCRATCH_VIEW.setFloat32(0, x, false);
  const bits = BF16_SCRATCH_VIEW.getUint32(0, false);

  const exp = bits & 0x7f800000;
  if (exp === 0x7f800000) {
    // Infinity or NaN: preserve sign + exponent; quieten NaN payload so it stays NaN.
    if ((bits & 0x007fffff) !== 0) {
      return ((bits >>> 16) | 0x0040) & 0xffff;
    }
    return (bits >>> 16) & 0xffff;
  }

  // Round-to-nearest-even across the dropped lower 16 mantissa bits:
  // add 0x7fff when target LSB is 0 (even), or 0x8000 when target LSB is 1 (odd).
  const lsb = (bits >>> 16) & 1;
  const roundingBias = 0x7fff + lsb;
  const rounded = (bits + roundingBias) >>> 0;
  return (rounded >>> 16) & 0xffff;
}

/**
 * Reconstructs the exact `float32` JS number represented by a 16-bit `bfloat16` bit pattern.
 */
export function bf16BitsToF32(bits16: number): number {
  BF16_SCRATCH_VIEW.setUint32(0, ((bits16 & 0xffff) << 16) >>> 0, false);
  return BF16_SCRATCH_VIEW.getFloat32(0, false);
}

/**
 * Exact IEEE-754 `bfloat16` round-to-nearest-even conversion (`float32 -> bfloat16 -> float32`).
 *
 * Examples:
 *   - `f32ToBf16(257) === 256` (exact halfway tie rounds to even mantissa LSB `0`)
 *   - `f32ToBf16(259) === 260` (exact halfway tie rounds to even mantissa LSB `0`)
 *   - Preserves `-0`, `±Infinity`, `NaN`, and subnormals identically to hardware `bfloat16`.
 */
export function f32ToBf16(x: number): number {
  return bf16BitsToF32(f32ToBf16Bits(x));
}

// ============================================================================
// DEEPSEEK-V3 YARN ROPE FREQUENCY & TABLE BUILDER (`S6`)
// ============================================================================

/**
 * DeepSeek-V3 / YaRN attention temperature factor `mscale(scale, mscale)`.
 * Returns `1.0` when `scale <= 1.0`, else `0.1 * mscale * ln(scale) + 1.0`.
 */
export function yarnGetMscale(scale: number, mscale = 1.0): number {
  if (!Number.isFinite(scale) || !Number.isFinite(mscale)) {
    throw new RangeError(
      `yarnGetMscale requires finite scale (${String(scale)}) and mscale (${String(mscale)}).`,
    );
  }
  if (scale <= 1.0) {
    return 1.0;
  }
  return 0.1 * mscale * Math.log(scale) + 1.0;
}

function yarnFindCorrectionDim(
  numRotations: number,
  headDim: number,
  ropeTheta: number,
  origMaxPos: number,
): number {
  return (
    (headDim * Math.log(origMaxPos / (numRotations * 2.0 * Math.PI))) /
    (2.0 * Math.log(ropeTheta))
  );
}

/**
 * Builds a `SigmaYarnConfig` directly from a miniature `SigmaMiniConfig`.
 */
export function createSigmaYarnConfigFromMini(miniConfig: SigmaMiniConfig): SigmaYarnConfig {
  return Object.freeze({
    ropeTheta: miniConfig.ropeTheta,
    headDim: miniConfig.headDim,
    maxPositionEmbeddings: miniConfig.maxPositionEmbeddings,
    originalMaxPositionEmbeddings: miniConfig.originalMaxPositionEmbeddings,
    nominalFactor: miniConfig.yarnNominalFactor,
    effectiveFactor: miniConfig.maxPositionEmbeddings / miniConfig.originalMaxPositionEmbeddings,
    betaFast: miniConfig.yarnBetaFast,
    betaSlow: miniConfig.yarnBetaSlow,
    mscale: miniConfig.yarnMscale,
    mscaleAllDim: miniConfig.yarnMscaleAllDim,
    llama4ScalingBeta: miniConfig.llama4ScalingBeta,
  });
}

/**
 * Builds a `SigmaYarnConfig` from a production 3B/8B `SigmaProductionConfig` (`'base'` 4096 / `0.25`
 * or `'instruct'` 8192 / `0.50`).
 */
export function createSigmaYarnConfigFromProd(
  prodConfig: SigmaProductionConfig,
  variant: 'base' | 'instruct' = 'base',
): SigmaYarnConfig {
  const maxPos =
    variant === 'instruct'
      ? prodConfig.instructMaxPositionEmbeddings
      : prodConfig.baseMaxPositionEmbeddings;
  return Object.freeze({
    ropeTheta: prodConfig.ropeTheta,
    headDim: prodConfig.headDim,
    maxPositionEmbeddings: maxPos,
    originalMaxPositionEmbeddings: prodConfig.originalMaxPositionEmbeddings,
    nominalFactor: prodConfig.yarnNominalFactor,
    effectiveFactor: maxPos / prodConfig.originalMaxPositionEmbeddings,
    betaFast: prodConfig.yarnBetaFast,
    betaSlow: prodConfig.yarnBetaSlow,
    mscale: prodConfig.yarnMscale,
    mscaleAllDim: prodConfig.yarnMscaleAllDim,
    llama4ScalingBeta: prodConfig.llama4ScalingBeta,
  });
}

/**
 * Builds DeepSeek-V3 YaRN inverse-frequency and precomputed `(cos, sin)` tables (`Audit §8.1 S6`).
 *
 * Captures the exact `S6` split faithfully:
 *   1. Frequency interpolation uses `effectiveFactor = maxPositionEmbeddings / originalMaxPositionEmbeddings`
 *      (`0.25` for base 4096 / 16384; `0.50` for instruct 8192 / 16384) — NEVER `nominalFactor = 16.0`.
 *   2. `attentionScaling` evaluates `yarnGetMscale(nominalFactor, mscale) / yarnGetMscale(nominalFactor, mscaleAllDim)`,
 *      which equals `1.0` identically when `mscale === mscaleAllDim === 1.0`.
 */
export function buildSigmaRopeTables(
  config: SigmaYarnConfig,
  maxLen?: number,
): SigmaRopeTables {
  if (!Number.isInteger(config.headDim) || config.headDim < 2 || config.headDim % 2 !== 0) {
    throw new RangeError(
      `Invalid headDim ${String(config.headDim)}: expected positive even integer.`,
    );
  }
  if (!Number.isFinite(config.ropeTheta) || config.ropeTheta <= 1.0) {
    throw new RangeError(`Invalid ropeTheta ${String(config.ropeTheta)}: expected finite > 1.`);
  }
  if (!Number.isFinite(config.maxPositionEmbeddings) || config.maxPositionEmbeddings <= 0.0) {
    throw new RangeError(
      `Invalid maxPositionEmbeddings ${String(config.maxPositionEmbeddings)}: expected > 0.`,
    );
  }
  if (
    !Number.isFinite(config.originalMaxPositionEmbeddings) ||
    config.originalMaxPositionEmbeddings <= 0.0
  ) {
    throw new RangeError(
      `Invalid originalMaxPositionEmbeddings ${String(config.originalMaxPositionEmbeddings)}: expected > 0.`,
    );
  }
  if (!Number.isFinite(config.betaFast) || config.betaFast <= 0.0) {
    throw new RangeError(`Invalid betaFast ${String(config.betaFast)}: expected > 0.`);
  }
  if (!Number.isFinite(config.betaSlow) || config.betaSlow <= 0.0) {
    throw new RangeError(`Invalid betaSlow ${String(config.betaSlow)}: expected > 0.`);
  }

  const resolvedMaxLen = maxLen ?? config.maxPositionEmbeddings;
  if (!Number.isInteger(resolvedMaxLen) || resolvedMaxLen < 1) {
    throw new RangeError(
      `Invalid RoPE table maxLen ${String(resolvedMaxLen)}: expected integer >= 1.`,
    );
  }

  const halfDim = config.headDim / 2;

  // S6: Effective YaRN ramp factor is strictly `maxPos / origMax` (0.25 base / 0.50 instruct),
  // NOT nominal `rope_scaling.factor = 16.0`.
  const effectiveFactor = config.maxPositionEmbeddings / config.originalMaxPositionEmbeddings;

  // S6: Attention scaling passes `nominalFactor` (16.0) to both mscale calls -> 1.0 when equal.
  const mscaleNum = yarnGetMscale(config.nominalFactor, config.mscale);
  const mscaleDen = yarnGetMscale(config.nominalFactor, config.mscaleAllDim);
  const attentionScaling = mscaleNum / mscaleDen;

  // YaRN frequency ramp bounds (in pair index space).
  const rawLow = yarnFindCorrectionDim(
    config.betaFast,
    config.headDim,
    config.ropeTheta,
    config.originalMaxPositionEmbeddings,
  );
  const rawHigh = yarnFindCorrectionDim(
    config.betaSlow,
    config.headDim,
    config.ropeTheta,
    config.originalMaxPositionEmbeddings,
  );

  const low = Math.max(Math.floor(rawLow), 0);
  const high = Math.min(Math.ceil(rawHigh), config.headDim - 1);
  // Matches `modeling_nemotron_labs_sigma.py:56` unconditionally even when `betaSlow > betaFast` (`high < low`).
  const rampDenom = Math.max(high - low, 0.001);

  const invFreq = new Float64Array(halfDim);
  for (let i = 0; i < halfDim; i++) {
    const baseInvFreq = Math.pow(config.ropeTheta, -(2 * i) / config.headDim);
    const interpInvFreq = baseInvFreq / effectiveFactor;
    const linearRamp = (i - low) / rampDenom;
    const clampedRamp = Math.min(1.0, Math.max(0.0, linearRamp));
    // mask = 1 -> pure extrapolation (high frequencies); mask = 0 -> pure interpolation (low frequencies).
    const extrapMask = 1.0 - clampedRamp;
    invFreq[i] = interpInvFreq * (1.0 - extrapMask) + baseInvFreq * extrapMask;
  }

  const cos = new Float32Array(resolvedMaxLen * halfDim);
  const sin = new Float32Array(resolvedMaxLen * halfDim);
  for (let pos = 0; pos < resolvedMaxLen; pos++) {
    const rowOffset = pos * halfDim;
    for (let i = 0; i < halfDim; i++) {
      const angle = pos * invFreq[i];
      cos[rowOffset + i] = Math.cos(angle) * attentionScaling;
      sin[rowOffset + i] = Math.sin(angle) * attentionScaling;
    }
  }

  const normalizedConfig: SigmaYarnConfig = Object.freeze({
    ropeTheta: config.ropeTheta,
    headDim: config.headDim,
    maxPositionEmbeddings: config.maxPositionEmbeddings,
    originalMaxPositionEmbeddings: config.originalMaxPositionEmbeddings,
    nominalFactor: config.nominalFactor,
    effectiveFactor,
    betaFast: config.betaFast,
    betaSlow: config.betaSlow,
    mscale: config.mscale,
    mscaleAllDim: config.mscaleAllDim,
    llama4ScalingBeta: config.llama4ScalingBeta,
  });

  return Object.freeze({
    config: normalizedConfig,
    maxLen: resolvedMaxLen,
    halfDim,
    invFreq,
    cos,
    sin,
    attentionScaling,
  });
}

// ============================================================================
// SPLIT-HALF ROPE ROTATION (`[x_i, x_{i + headDim / 2}]`)
// ============================================================================

/**
 * Applies split-half rotary position embedding in place across `numHeads` heads of dimension `headDim`
 * starting at `offset` inside `vec`:
 *
 *   x'_i            = x_i * cos_i - x_{i + halfDim} * sin_i
 *   x'_{i + halfDim} = x_{i + halfDim} * cos_i + x_i * sin_i
 *
 * Uses precomputed `(cos, sin)` tables when `pos` is an integer in `[0, tables.maxLen)`, and falls
 * back seamlessly to exact on-the-fly `invFreq` evaluation for positions `>= tables.maxLen`
 * (e.g., probing `pos >= 16384`).
 */
export function applySplitHalfRopeInPlace(
  vec: Float32Array | Float64Array,
  numHeads: number,
  headDim: number,
  pos: number,
  tables: SigmaRopeTables,
  offset = 0,
): void {
  if (!Number.isInteger(numHeads) || numHeads < 1) {
    throw new RangeError(`Invalid numHeads ${String(numHeads)}: expected positive integer.`);
  }
  if (!Number.isInteger(headDim) || headDim < 2 || headDim % 2 !== 0) {
    throw new RangeError(`Invalid headDim ${String(headDim)}: expected positive even integer.`);
  }
  const halfDim = headDim / 2;
  if (halfDim !== tables.halfDim) {
    throw new RangeError(
      `RoPE table halfDim mismatch: headDim=${headDim} (halfDim=${halfDim}) vs tables.halfDim=${tables.halfDim}.`,
    );
  }
  if (!Number.isFinite(pos) || pos < 0.0) {
    throw new RangeError(`Invalid RoPE position ${String(pos)}: expected finite >= 0.`);
  }
  if (!Number.isInteger(offset) || offset < 0 || offset + numHeads * headDim > vec.length) {
    throw new RangeError(
      `RoPE slice out of bounds: offset=${offset}, span=${numHeads * headDim}, vec.length=${vec.length}.`,
    );
  }

  const useTable = Number.isInteger(pos) && pos < tables.maxLen;
  if (useTable) {
    const tableRow = pos * halfDim;
    const cosTable = tables.cos;
    const sinTable = tables.sin;
    for (let h = 0; h < numHeads; h++) {
      const base = offset + h * headDim;
      for (let i = 0; i < halfDim; i++) {
        const x0 = vec[base + i];
        const x1 = vec[base + halfDim + i];
        const c = cosTable[tableRow + i];
        const s = sinTable[tableRow + i];
        vec[base + i] = x0 * c - x1 * s;
        vec[base + halfDim + i] = x1 * c + x0 * s;
      }
    }
    return;
  }

  // Exact on-the-fly evaluation for positions beyond precomputed table length (e.g. pos >= 16384).
  const invFreq = tables.invFreq;
  const scale = tables.attentionScaling;
  for (let i = 0; i < halfDim; i++) {
    const angle = pos * invFreq[i];
    const c = Math.fround(Math.cos(angle) * scale);
    const s = Math.fround(Math.sin(angle) * scale);
    for (let h = 0; h < numHeads; h++) {
      const base = offset + h * headDim;
      const x0 = vec[base + i];
      const x1 = vec[base + halfDim + i];
      vec[base + i] = x0 * c - x1 * s;
      vec[base + halfDim + i] = x1 * c + x0 * s;
    }
  }
}

// ============================================================================
// LLAMA-4 QUERY TEMPERATURE SCALING (`Audit §5.4 & §8.1 S6`)
// ============================================================================

/**
 * Computes Llama-4 query temperature scale at storage position `pos`:
 *
 *   s_q(pos) = 1 + beta * log(1 + floor(pos / origMaxPos))
 *
 * Strictly `1.0` for all `pos < origMaxPos` (`16384`, preserving exact U-branch RoPE shift
 * invariance) and strictly `> 1.0` for `pos >= origMaxPos` (when `beta > 0`).
 */
export function computeLlama4QueryScale(
  pos: number,
  beta: number = SIGMA_LLAMA4_SCALING_BETA,
  origMaxPos: number = SIGMA_ORIGINAL_MAX_POS,
): number {
  if (!Number.isFinite(pos) || pos < 0.0) {
    throw new RangeError(`Invalid position ${String(pos)}: expected finite >= 0.`);
  }
  if (!Number.isFinite(beta)) {
    throw new RangeError(`Invalid Llama-4 scaling beta ${String(beta)}: expected finite number.`);
  }
  if (!Number.isFinite(origMaxPos) || origMaxPos <= 0.0) {
    throw new RangeError(
      `Invalid origMaxPos ${String(origMaxPos)}: expected finite > 0.`,
    );
  }
  const bucket = Math.floor(pos / origMaxPos);
  if (bucket <= 0) {
    return 1.0;
  }
  return 1.0 + beta * Math.log(1.0 + bucket);
}

/**
 * Multiplies a query buffer (`numHeads * headDim` starting at `offset`) in place by
 * `computeLlama4QueryScale(pos, beta, origMaxPos)`, returning the applied scalar factor.
 */
export function applyLlama4QueryScaleInPlace(
  qVec: Float32Array | Float64Array,
  numHeads: number,
  headDim: number,
  pos: number,
  beta: number = SIGMA_LLAMA4_SCALING_BETA,
  origMaxPos: number = SIGMA_ORIGINAL_MAX_POS,
  offset = 0,
): number {
  if (!Number.isInteger(numHeads) || numHeads < 1) {
    throw new RangeError(`Invalid numHeads ${String(numHeads)}: expected positive integer.`);
  }
  if (!Number.isInteger(headDim) || headDim < 1) {
    throw new RangeError(`Invalid headDim ${String(headDim)}: expected positive integer.`);
  }
  const span = numHeads * headDim;
  if (!Number.isInteger(offset) || offset < 0 || offset + span > qVec.length) {
    throw new RangeError(
      `Query slice out of bounds: offset=${offset}, span=${span}, qVec.length=${qVec.length}.`,
    );
  }
  const scale = computeLlama4QueryScale(pos, beta, origMaxPos);
  if (scale !== 1.0) {
    for (let i = 0; i < span; i++) {
      qVec[offset + i] *= scale;
    }
  }
  return scale;
}

// ============================================================================
// `p = 257` BF16 ROPE PHASE-SNAP NUMERICAL CLIFF PROBE (`Audit §7.2`)
// ============================================================================

/**
 * Probes the canonical IEEE-754 `bfloat16` position-index snapping cliff at `p = 257`:
 *   - `f32ToBf16(257) === 256` (tie-to-even drops the odd unit bit once `p > 256`)
 *   - On plane `0` (`omega_0 = 1.0 rad/tok`), the angle drops by exact `-1.0 rad` (`-57.2957795... deg`),
 *     collapsing the relative phase `(257 - 256) * 1.0 = 1.0 rad` (`cos = 0.5403`) to `0.0 rad` (`cos = 1.0`).
 */
export function probeBf16RopeSnapAt257(
  invFreq = 1.0,
  planeIndex = 0,
): SigmaBf16SnapProbe {
  if (!Number.isFinite(invFreq) || invFreq <= 0.0) {
    throw new RangeError(`Invalid invFreq ${String(invFreq)}: expected finite > 0.`);
  }
  if (!Number.isInteger(planeIndex) || planeIndex < 0) {
    throw new RangeError(`Invalid planeIndex ${String(planeIndex)}: expected integer >= 0.`);
  }

  const position = 257;
  const snappedPosition = f32ToBf16(position);
  const exactAngleRad = position * invFreq;
  const snappedAngleRad = snappedPosition * invFreq;
  const deltaAngleRad = snappedAngleRad - exactAngleRad;
  const deltaAngleDeg = deltaAngleRad * RAD_TO_DEG;

  return Object.freeze({
    position,
    snappedPosition,
    planeIndex,
    invFreq,
    exactAngleRad,
    snappedAngleRad,
    deltaAngleRad,
    deltaAngleDeg,
    exactCos: Math.cos(exactAngleRad),
    snappedCos: Math.cos(snappedAngleRad),
    exactSin: Math.sin(exactAngleRad),
    snappedSin: Math.sin(snappedAngleRad),
  });
}
