/**
 * Deterministic Clean-Room PRNG (SplitMix32 + Xoshiro128**) for NVIDIA Nemotron-Labs-Sigma
 * (`src/sigma/prng.ts`).
 *
 * Design Properties:
 *   - ZERO ambient RNG, ZERO DOM/WebGL/Node built-ins, 100% pure TypeScript.
 *   - Bijective 32-bit SplitMix32 seed mixer (`splitMix32`) and domain-separated multi-part
 *     seed derivation (`deriveSigmaSeed`) with endian-independent IEEE-754 number hashing.
 *   - 128-bit Xoshiro128** core generator (`2^128 - 1` period) via exact 32-bit `Math.imul`.
 *   - Exact 53-bit uniform `[0, 1)` (`nextFloat64`), strictly open 52-bit uniform `(0, 1)`
 *     (`nextOpenUnitFloat64` in `[2^-53, 1 - 2^-53]`), FP64 Box-Muller `nextGaussian()`,
 *     and exact non-aliasing `clone()` preserving cached Box-Muller spare state.
 */

import type { SigmaPrng } from './types';

// ============================================================================
// EXACT BINARY64 CONSTANTS & SCRATCH BUFFER FOR ENDIAN-SAFE SEED DERIVATION
// ============================================================================

const TWO_PI = 2.0 * Math.PI;
const POW_2_26 = 67_108_864; // 2^26
const INV_2_POW_53 = 1.0 / 9_007_199_254_740_992; // 2^-53 (exact binary64)
const INV_2_POW_52 = 1.0 / 4_503_599_627_370_496; // 2^-52 (exact binary64)

const GOLDEN_GAMMA_32 = 0x9e3779b9;
const TAG_NUMBER = 0x4e554d31; // 'NUM1'
const TAG_STRING = 0x53545232; // 'STR2'

const SEED_SCRATCH_VIEW = new DataView(new ArrayBuffer(8));

function rotl32(x: number, k: number): number {
  return ((x << k) | (x >>> (32 - k))) >>> 0;
}

// ============================================================================
// SPLITMIX32 & DOMAIN-SEPARATED SEED DERIVATION
// ============================================================================

/**
 * Bijective 32-bit SplitMix32 / avalanche mixer mapping any 32-bit word to `[0, 2^32 - 1]`.
 */
export function splitMix32(seed: number): number {
  let z = ((seed >>> 0) + GOLDEN_GAMMA_32) >>> 0;
  z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
  z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
  return (z ^ (z >>> 16)) >>> 0;
}

/**
 * Derives a deterministic, domain-separated unsigned 32-bit sub-seed from `baseSeed`
 * and an ordered sequence of numeric or string tags (collision-free across tuple boundaries).
 */
export function deriveSigmaSeed(
  baseSeed: number,
  ...parts: readonly (number | string)[]
): number {
  let h = splitMix32((baseSeed >>> 0) ^ Math.imul(parts.length + 1, GOLDEN_GAMMA_32));

  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (typeof part === 'number') {
      const normalized = Object.is(part, -0) ? 0 : part;
      SEED_SCRATCH_VIEW.setFloat64(0, normalized, true);
      const lo = SEED_SCRATCH_VIEW.getUint32(0, true);
      const hi = SEED_SCRATCH_VIEW.getUint32(4, true);
      h = splitMix32(h ^ TAG_NUMBER ^ lo);
      h = splitMix32(h ^ hi ^ Math.imul(i + 1, 0x85ebca6b));
    } else {
      h = splitMix32(h ^ TAG_STRING ^ part.length);
      for (let j = 0; j < part.length; j++) {
        h = splitMix32(h ^ part.charCodeAt(j) ^ Math.imul(j + 1, GOLDEN_GAMMA_32));
      }
    }
  }

  return h >>> 0;
}

// ============================================================================
// XOSHIRO128** IMPLEMENTATION (`SigmaPrng`)
// ============================================================================

function createPrngFromState(
  initS0: number,
  initS1: number,
  initS2: number,
  initS3: number,
  initHasSpare: boolean,
  initSpare: number,
): SigmaPrng {
  let s0 = initS0 >>> 0;
  let s1 = initS1 >>> 0;
  let s2 = initS2 >>> 0;
  let s3 = initS3 >>> 0;
  let hasSpare = initHasSpare;
  let spare = initSpare;

  function nextUint32(): number {
    const result = Math.imul(rotl32(Math.imul(s1, 5) >>> 0, 7), 9) >>> 0;
    const t = (s1 << 9) >>> 0;

    s2 = (s2 ^ s0) >>> 0;
    s3 = (s3 ^ s1) >>> 0;
    s1 = (s1 ^ s2) >>> 0;
    s0 = (s0 ^ s3) >>> 0;
    s2 = (s2 ^ t) >>> 0;
    s3 = rotl32(s3, 11);

    return result;
  }

  function nextFloat64(): number {
    // Exact 53-bit dyadic rational in [0, 1 - 2^-53].
    const hi = nextUint32() >>> 5; // 27 bits
    const lo = nextUint32() >>> 6; // 26 bits
    return (hi * POW_2_26 + lo) * INV_2_POW_53;
  }

  function nextOpenUnitFloat64(): number {
    // Strictly open 52-bit centered sample: (k + 0.5) / 2^52 in [2^-53, 1 - 2^-53].
    const hi = nextUint32() >>> 6; // 26 bits
    const lo = nextUint32() >>> 6; // 26 bits
    return (hi * POW_2_26 + lo + 0.5) * INV_2_POW_52;
  }

  function nextGaussian(): number {
    if (hasSpare) {
      hasSpare = false;
      return spare;
    }
    const u1 = nextOpenUnitFloat64();
    const u2 = nextFloat64();
    const radius = Math.sqrt(-2.0 * Math.log(u1));
    const theta = TWO_PI * u2;
    spare = radius * Math.sin(theta);
    hasSpare = true;
    return radius * Math.cos(theta);
  }

  function fillGaussianF64(out: Float64Array, std = 1.0): Float64Array {
    if (!Number.isFinite(std) || std < 0) {
      throw new RangeError(
        `Invalid Gaussian std ${String(std)}: expected finite non-negative number.`,
      );
    }
    for (let i = 0; i < out.length; i++) {
      const z = nextGaussian();
      out[i] = std === 0 ? 0 : z * std;
    }
    return out;
  }

  function fillGaussianF32(out: Float32Array, std = 1.0): Float32Array {
    if (!Number.isFinite(std) || std < 0) {
      throw new RangeError(
        `Invalid Gaussian std ${String(std)}: expected finite non-negative number.`,
      );
    }
    for (let i = 0; i < out.length; i++) {
      const z = nextGaussian();
      out[i] = std === 0 ? 0 : z * std;
    }
    return out;
  }

  function clone(): SigmaPrng {
    return createPrngFromState(s0, s1, s2, s3, hasSpare, spare);
  }

  function getState(): number {
    const folded =
      (s0 ^
        rotl32(s1, 7) ^
        rotl32(s2, 13) ^
        rotl32(s3, 21) ^
        (hasSpare ? GOLDEN_GAMMA_32 : 0)) >>>
      0;
    return splitMix32(folded);
  }

  return {
    nextUint32,
    nextFloat64,
    nextOpenUnitFloat64,
    nextGaussian,
    fillGaussianF64,
    fillGaussianF32,
    clone,
    getState,
  };
}

/**
 * Instantiates a deterministic Xoshiro128** PRNG seeded via SplitMix32 state expansion.
 */
export function createSigmaPrng(seed: number): SigmaPrng {
  let acc = seed >>> 0;
  acc = (acc + GOLDEN_GAMMA_32) >>> 0;
  let s0 = splitMix32(acc);
  acc = (acc + GOLDEN_GAMMA_32) >>> 0;
  let s1 = splitMix32(acc);
  acc = (acc + GOLDEN_GAMMA_32) >>> 0;
  let s2 = splitMix32(acc);
  acc = (acc + GOLDEN_GAMMA_32) >>> 0;
  let s3 = splitMix32(acc);

  if ((s0 | s1 | s2 | s3) === 0) {
    s0 = GOLDEN_GAMMA_32;
    s1 = 0x85ebca6b;
    s2 = 0xc2b2ae35;
    s3 = 0x27d4eb2f;
  }

  return createPrngFromState(s0, s1, s2, s3, false, 0.0);
}
