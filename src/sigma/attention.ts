/**
 * Dual-Stream Attention Masks (`M1–M5`, `M3_alt`, `M_III_A`), Exact Pair-Count Proofs,
 * GQA Scaled Dot-Product Attention & Layer-N_L Dead-Compute Pruning (`src/sigma/attention.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§5.1, §5.2, §6.1, §10.2).
 * 100% clean-room original TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 */

import { SIGMA_LAYER_NL_OPERATORS } from './spec';
import type {
  SigmaAttentionStepResult,
  SigmaMaskKind,
  SigmaMaskMatrix,
  SigmaStreamBranch,
} from './types';

export { SIGMA_LAYER_NL_OPERATORS };

// ============================================================================
// PARAMETER & RESULT INTERFACES
// ============================================================================

export interface SigmaMaskPairParams {
  /** Cached clean KV prefix length `T` (`T_prev` for M4, `T_p` for M5, `T_hist` for M_III_A). */
  readonly cachedPrefixLen: number;
  /** Active causal clean query rows `qRows` for `M1` (or alias for `M4` clean rows). */
  readonly qRows?: number;
  /** Appended clean rows `k` for `M4` (or alias for `M1` clean rows). */
  readonly cleanRows?: number;
  /** Active diffusion block length `L'` (`M2`, `M3`, `M3_alt`, `M4`, `M_III_A`). */
  readonly blockSize?: number;
  /** Whether `M4` packs unconditional CFG rows `U` (`+L'` rows, `+L'^2` pairs; default `false`). */
  readonly includeUncond?: boolean;
  /** Mode D single-block candidate length `L_cand` (`M5`, zero `L'` chunking). */
  readonly candidateLen?: number;
}

export interface SigmaAttentionMaskSpec extends SigmaMaskPairParams {
  readonly kind: SigmaMaskKind;
}

export interface SigmaModeCPairParityResult {
  /** Logical committed length `T_curr` including the pending bonus token (`T_curr >= 1`). */
  readonly tCurr: number;
  /** Materialized KV length before pending bonus `T_hist = T_curr - 1`. */
  readonly tHist: number;
  /** Diffusion draft block length `L'`. */
  readonly blockSize: number;
  /** Active rows per round (`2 * L' + 1` for both `III-A` and `III-B`). */
  readonly activeRows: number;
  /** Schedule `III-A` Call 1 (`M_III_A`, fused `1 + L'` rows) attention pairs. */
  readonly iiiACall1Pairs: number;
  /** Schedule `III-A` Call 2 (`M1`, `L'` causal verify rows) attention pairs. */
  readonly iiiACall2Pairs: number;
  /** Schedule `III-A` total attention pairs across 2 calls. */
  readonly iiiATotalPairs: number;
  /** Schedule `III-B` Call 0 (`M1`, 1 clean bonus row) attention pairs. */
  readonly iiiBCall0Pairs: number;
  /** Schedule `III-B` Call 1 (`M2`, `L'` draft rows) attention pairs. */
  readonly iiiBCall1Pairs: number;
  /** Schedule `III-B` Call 2 (`M1`, `L'` causal verify rows) attention pairs. */
  readonly iiiBCall2Pairs: number;
  /** Schedule `III-B` total attention pairs across 3 calls. */
  readonly iiiBTotalPairs: number;
  /** Exact closed form `(2 * L' + 1) * T_curr + (3 * L'^2 + L') / 2`. */
  readonly closedFormPairs: number;
  /** True iff `iiiATotalPairs === iiiBTotalPairs === closedFormPairs`. */
  readonly exactParity: boolean;
}

export interface SigmaGqaAttentionParams {
  /** 1-indexed physical transformer layer (`1..N_L`, default `1`). */
  readonly layerIndex?: number;
  /** Pre-rotated (and Llama-4 scaled) queries `[qRows, H_q * d_h]`. */
  readonly q: Float32Array;
  /** Cached prefix keys `[T_hist, H_kv * d_h]` (or KV slab with length `>= T_hist * H_kv * d_h`). */
  readonly kCache: Float32Array;
  /** Cached prefix values `[T_hist, H_kv * d_h]` (or KV slab with length `>= T_hist * H_kv * d_h`). */
  readonly vCache: Float32Array;
  /** Current pre-rotated keys `[qRows, H_kv * d_h]`. */
  readonly kCur: Float32Array;
  /** Current values `[qRows, H_kv * d_h]`. */
  readonly vCur: Float32Array;
  /** Row-major binary allow mask `[qRows, T_hist + qRows]` (`1` = attend, `0` = masked), or `SigmaMaskMatrix`. */
  readonly mask: Uint8Array | SigmaMaskMatrix;
  /** Number of active query rows `qRows`. */
  readonly qRows: number;
  /** Number of cached prefix KV slots `T_hist`. */
  readonly cachedPrefixLen: number;
  /** Query head count `H_q` (`8` mini, `32` prod). */
  readonly numQueryHeads: number;
  /** Key/value head count `H_kv` (`2` mini, `8` prod; must divide `H_q`). */
  readonly numKvHeads: number;
  /** Per-head dimension `d_h` (`4` mini, `128` prod). */
  readonly headDim: number;
  /** Optional query row indices to skip (Layer-N_L dead-compute pruning; output rows remain `0.0`). */
  readonly skipQueryRows?: ReadonlySet<number>;
  /** Optional query head index `0..H_q-1` whose exact attention weights `[qRows, T_hist + qRows]` are captured for View 5. */
  readonly captureHeadIndex?: number;
  /** Optional pre-allocated output buffer `[qRows * H_q * d_h]`. */
  readonly out?: Float32Array;
}

export interface SigmaLayerNLConfigDimensions {
  readonly hiddenSize: number;
  readonly intermediateSize: number;
  readonly qProjOutDim: number;
  readonly kvProjOutDim: number;
  readonly vocabSize?: number;
}

export interface SigmaLayerNLDeadDenseResult {
  /** Exact dead dense projection fraction `(2*d_q + 3*d_ff) / (2*d_q + 2*d_kv + 3*d_ff)`. */
  readonly fraction: number;
  /** Exact dead dense percentage `fraction * 100` (`94.5945...` for 3B, `96.1538...` for 8B). */
  readonly percent: number;
  /** Reduced exact numerator (`35` for 3B/C1, `25` for 8B/C2). */
  readonly numerator: number;
  /** Reduced exact denominator (`37` for 3B/C1, `26` for 8B/C2). */
  readonly denominator: number;
  /** Per-row live Layer-N_L dense FLOPs (`4 * d * d_kv` for `W_K` + `W_V`). */
  readonly liveDenseFlopsPerRow: number;
  /** Per-row dead Layer-N_L dense FLOPs (`2 * d * (2*d_q + 3*d_ff)` for `W_Q`, `W_O`, SwiGLU). */
  readonly deadDenseFlopsPerRow: number;
  /** Per-row total Layer-N_L dense FLOPs (`liveDenseFlopsPerRow + deadDenseFlopsPerRow`). */
  readonly totalDenseFlopsPerRow: number;
  /** Additional dead post-stack head projection FLOPs per row (`2 * d * V`, Op 10; `0` if `vocabSize` omitted). */
  readonly deadHeadFlopsPerRow: number;
  /** Count of LIVE operators in `SIGMA_LAYER_NL_OPERATORS` under fused `M4` / history `M1` (`3`). */
  readonly liveOpCountM4M1: number;
  /** Count of DEAD_PRUNABLE operators in `SIGMA_LAYER_NL_OPERATORS` under fused `M4` / history `M1` (`7`). */
  readonly deadOpCountM4M1: number;
}

// ============================================================================
// VALIDATION & INTEGER HELPERS
// ============================================================================

function assertNonNegativeInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0) {
    throw new RangeError(`Invalid ${name} ${String(value)}: expected integer >= 0.`);
  }
  return value;
}

function assertPositiveInt(value: number | undefined, name: string): number {
  if (value === undefined || !Number.isInteger(value) || value < 1) {
    throw new RangeError(`Invalid ${name} ${String(value)}: expected integer >= 1.`);
  }
  return value;
}

function gcdInt(a: number, b: number): number {
  let x = Math.abs(a);
  let y = Math.abs(b);
  while (y !== 0) {
    const r = x % y;
    x = y;
    y = r;
  }
  return x === 0 ? 1 : x;
}

function fillMaskRange(
  allow: Uint8Array,
  numKeys: number,
  row: number,
  colStart: number,
  colEndExclusive: number,
): number {
  const rowOffset = row * numKeys;
  for (let c = colStart; c < colEndExclusive; c++) {
    allow[rowOffset + c] = 1;
  }
  return colEndExclusive - colStart;
}

// ============================================================================
// EXACT ANALYTICAL ATTENTION PAIR COUNTS (AUDIT §5.1 & §6.1)
// ============================================================================

/**
 * Computes exact analytical allowed `(query, key)` attention pairs `Pi_M` for every
 * Sigma dual-stream mask (`M1`, `M2`, `M3`, `M3_alt`, `M4`, `M5`, `M_III_A`).
 */
export function computeExactAttentionPairs(
  maskKind: SigmaMaskKind,
  params: SigmaMaskPairParams,
): number {
  const T = assertNonNegativeInt(params.cachedPrefixLen, 'cachedPrefixLen');

  switch (maskKind) {
    case 'M1': {
      const q = assertPositiveInt(params.qRows ?? params.cleanRows, 'qRows');
      return q * T + (q * (q + 1)) / 2;
    }
    case 'M2': {
      const lPrime = assertPositiveInt(params.blockSize, 'blockSize');
      return lPrime * T + lPrime * lPrime;
    }
    case 'M3': {
      const lPrime = assertPositiveInt(params.blockSize, 'blockSize');
      // 1x prefix conservation: C attends T + C; U attends ONLY U.
      return lPrime * T + 2 * lPrime * lPrime;
    }
    case 'M3_alt': {
      const lPrime = assertPositiveInt(params.blockSize, 'blockSize');
      // Dual-prefix auto-guidance / un-packed CFG: costs +L'*T extra pairs over M3.
      return 2 * lPrime * T + 2 * lPrime * lPrime;
    }
    case 'M4': {
      const k = assertNonNegativeInt(params.cleanRows ?? params.qRows ?? -1, 'cleanRows');
      const lPrime = assertPositiveInt(params.blockSize, 'blockSize');
      const uncondPairs = params.includeUncond === true ? lPrime * lPrime : 0;
      return k * T + (k * (k + 1)) / 2 + lPrime * (T + k) + lPrime * lPrime + uncondPairs;
    }
    case 'M5': {
      const lCand = assertPositiveInt(params.candidateLen, 'candidateLen');
      return lCand * T + lCand * lCand;
    }
    case 'M_III_A': {
      const lPrime = assertPositiveInt(params.blockSize, 'blockSize');
      // Row 0 (y_bonus) attends T_hist + Row 0; Rows 1..L' attend T_hist + Row 0 + bidir(1..L').
      return (lPrime + 1) * (T + 1) + lPrime * lPrime;
    }
  }
}

/**
 * Proves exact Mode C Round `nu > 1` work parity between Schedule `III-A` (2 calls, lazy `k_pend = 1`)
 * and Schedule `III-B` (3 calls, decoupled Pass 0 + Draft + Verify):
 *   Active Rows     = 2 * L' + 1
 *   Attention Pairs = (2 * L' + 1) * T_curr + (3 * L'^2 + L') / 2
 * where `T_curr = T_hist + 1 >= 1` is the logical committed length including `y_bonus`.
 */
export function computeModeCPairParity(
  tCurr: number,
  lPrime: number,
): SigmaModeCPairParityResult {
  const T = assertPositiveInt(tCurr, 'tCurr');
  const L = assertPositiveInt(lPrime, 'lPrime');
  const tHist = T - 1;

  const iiiACall1Pairs = computeExactAttentionPairs('M_III_A', {
    cachedPrefixLen: tHist,
    blockSize: L,
  });
  const iiiACall2Pairs = computeExactAttentionPairs('M1', {
    cachedPrefixLen: T,
    qRows: L,
  });
  const iiiATotalPairs = iiiACall1Pairs + iiiACall2Pairs;

  const iiiBCall0Pairs = computeExactAttentionPairs('M1', {
    cachedPrefixLen: tHist,
    qRows: 1,
  });
  const iiiBCall1Pairs = computeExactAttentionPairs('M2', {
    cachedPrefixLen: T,
    blockSize: L,
  });
  const iiiBCall2Pairs = computeExactAttentionPairs('M1', {
    cachedPrefixLen: T,
    qRows: L,
  });
  const iiiBTotalPairs = iiiBCall0Pairs + iiiBCall1Pairs + iiiBCall2Pairs;

  const closedFormPairs = (2 * L + 1) * T + (3 * L * L + L) / 2;

  return Object.freeze({
    tCurr: T,
    tHist,
    blockSize: L,
    activeRows: 2 * L + 1,
    iiiACall1Pairs,
    iiiACall2Pairs,
    iiiATotalPairs,
    iiiBCall0Pairs,
    iiiBCall1Pairs,
    iiiBCall2Pairs,
    iiiBTotalPairs,
    closedFormPairs,
    exactParity: iiiATotalPairs === iiiBTotalPairs && iiiATotalPairs === closedFormPairs,
  });
}

// ============================================================================
// EXACT BINARY ATTENTION MASK GENERATOR (`Uint8Array`: 1 = attend, 0 = masked)
// ============================================================================

/**
 * Generates an exact row-major binary `Uint8Array` attention mask (`1` = attend, `0` = masked)
 * for all 7 Sigma dual-stream mask topologies (`M1`, `M2`, `M3`, `M3_alt`, `M4`, `M5`, `M_III_A`).
 */
export function buildSigmaAttentionMask(spec: SigmaAttentionMaskSpec): SigmaMaskMatrix {
  const T = assertNonNegativeInt(spec.cachedPrefixLen, 'cachedPrefixLen');

  let numQueries: number;
  let queryRoles: SigmaStreamBranch[];
  let allow: Uint8Array;
  let countedPairs = 0;
  let preservesSinglePrefixRead = true;

  switch (spec.kind) {
    case 'M1': {
      const q = assertPositiveInt(spec.qRows ?? spec.cleanRows, 'qRows');
      numQueries = q;
      const numKeys = T + numQueries;
      allow = new Uint8Array(numQueries * numKeys);
      queryRoles = new Array<SigmaStreamBranch>(numQueries).fill('R');

      for (let i = 0; i < q; i++) {
        // Attend full cached prefix [0, T) + causal lower triangle [T, T + i].
        countedPairs += fillMaskRange(allow, numKeys, i, 0, T + i + 1);
      }
      break;
    }

    case 'M2': {
      const lPrime = assertPositiveInt(spec.blockSize, 'blockSize');
      numQueries = lPrime;
      const numKeys = T + numQueries;
      allow = new Uint8Array(numQueries * numKeys);
      queryRoles = new Array<SigmaStreamBranch>(numQueries).fill('C');

      for (let i = 0; i < lPrime; i++) {
        // Attend full cached prefix [0, T) + bidirectional block [T, T + L').
        countedPairs += fillMaskRange(allow, numKeys, i, 0, T + lPrime);
      }
      break;
    }

    case 'M3': {
      const lPrime = assertPositiveInt(spec.blockSize, 'blockSize');
      numQueries = 2 * lPrime;
      const numKeys = T + numQueries;
      allow = new Uint8Array(numQueries * numKeys);
      queryRoles = new Array<SigmaStreamBranch>(numQueries);

      for (let i = 0; i < lPrime; i++) {
        queryRoles[i] = 'C';
        // Conditional C attends cached prefix [0, T) + bidirectional C [T, T + L').
        countedPairs += fillMaskRange(allow, numKeys, i, 0, T + lPrime);
      }
      const uColStart = T + lPrime;
      const uColEnd = T + 2 * lPrime;
      for (let i = 0; i < lPrime; i++) {
        const row = lPrime + i;
        queryRoles[row] = 'U';
        // 1x prefix conservation: Unconditional U attends ONLY U (ZERO prefix access!).
        countedPairs += fillMaskRange(allow, numKeys, row, uColStart, uColEnd);
      }
      preservesSinglePrefixRead = true;
      break;
    }

    case 'M3_alt': {
      const lPrime = assertPositiveInt(spec.blockSize, 'blockSize');
      numQueries = 2 * lPrime;
      const numKeys = T + numQueries;
      allow = new Uint8Array(numQueries * numKeys);
      queryRoles = new Array<SigmaStreamBranch>(numQueries);

      for (let i = 0; i < lPrime; i++) {
        queryRoles[i] = 'C';
        countedPairs += fillMaskRange(allow, numKeys, i, 0, T + lPrime);
      }
      const uColStart = T + lPrime;
      const uColEnd = T + 2 * lPrime;
      for (let i = 0; i < lPrime; i++) {
        const row = lPrime + i;
        queryRoles[row] = 'U';
        // Dual-prefix / auto-guidance: U reads cached prefix [0, T) AND bidirectional U.
        countedPairs += fillMaskRange(allow, numKeys, row, 0, T);
        countedPairs += fillMaskRange(allow, numKeys, row, uColStart, uColEnd);
      }
      preservesSinglePrefixRead = false;
      break;
    }

    case 'M4': {
      const k = assertNonNegativeInt(spec.cleanRows ?? spec.qRows ?? -1, 'cleanRows');
      const lPrime = assertPositiveInt(spec.blockSize, 'blockSize');
      const includeUncond = spec.includeUncond === true;
      numQueries = k + lPrime + (includeUncond ? lPrime : 0);
      const numKeys = T + numQueries;
      allow = new Uint8Array(numQueries * numKeys);
      queryRoles = new Array<SigmaStreamBranch>(numQueries);

      // R rows [0, k): attend T_prev + causal(R).
      for (let i = 0; i < k; i++) {
        queryRoles[i] = 'R';
        countedPairs += fillMaskRange(allow, numKeys, i, 0, T + i + 1);
      }
      // C rows [k, k + L'): attend T_prev + R + bidirectional(C).
      const cColEnd = T + k + lPrime;
      for (let i = 0; i < lPrime; i++) {
        const row = k + i;
        queryRoles[row] = 'C';
        countedPairs += fillMaskRange(allow, numKeys, row, 0, cColEnd);
      }
      // Optional U rows [k + L', k + 2*L'): attend ONLY bidirectional(U) (ZERO prefix/R/C access).
      if (includeUncond) {
        const uColStart = cColEnd;
        const uColEnd = cColEnd + lPrime;
        for (let i = 0; i < lPrime; i++) {
          const row = k + lPrime + i;
          queryRoles[row] = 'U';
          countedPairs += fillMaskRange(allow, numKeys, row, uColStart, uColEnd);
        }
      }
      preservesSinglePrefixRead = true;
      break;
    }

    case 'M5': {
      const lCand = assertPositiveInt(spec.candidateLen, 'candidateLen');
      numQueries = lCand;
      const numKeys = T + numQueries;
      allow = new Uint8Array(numQueries * numKeys);
      queryRoles = new Array<SigmaStreamBranch>(numQueries).fill('C');

      for (let i = 0; i < lCand; i++) {
        // Single-block candidate ELBO: causal prompt [0, T_p) + full bidirectional L_cand.
        countedPairs += fillMaskRange(allow, numKeys, i, 0, T + lCand);
      }
      break;
    }

    case 'M_III_A': {
      const lPrime = assertPositiveInt(spec.blockSize, 'blockSize');
      numQueries = 1 + lPrime;
      const numKeys = T + numQueries;
      allow = new Uint8Array(numQueries * numKeys);
      queryRoles = new Array<SigmaStreamBranch>(numQueries);

      // Row 0 (pending bonus token y_bonus): attends T_hist + Row 0 only.
      queryRoles[0] = 'R';
      countedPairs += fillMaskRange(allow, numKeys, 0, 0, T + 1);

      // Rows 1..L' (noisy draft): attend T_hist + Row 0 + bidirectional(1..L').
      for (let i = 0; i < lPrime; i++) {
        const row = 1 + i;
        queryRoles[row] = 'C';
        countedPairs += fillMaskRange(allow, numKeys, row, 0, T + 1 + lPrime);
      }
      break;
    }
  }

  const numKeys = T + numQueries;
  const keyRoles = new Array<SigmaStreamBranch>(numKeys);
  for (let c = 0; c < T; c++) {
    keyRoles[c] = 'R';
  }
  for (let q = 0; q < numQueries; q++) {
    keyRoles[T + q] = queryRoles[q];
  }

  const expectedPairs = computeExactAttentionPairs(spec.kind, spec);
  if (countedPairs !== expectedPairs) {
    throw new Error(
      `Internal mask pair mismatch for ${spec.kind}: counted ${countedPairs}, expected ${expectedPairs}.`,
    );
  }

  return Object.freeze({
    kind: spec.kind,
    numQueries,
    numKeys,
    cachedPrefixLen: T,
    allow,
    queryRoles: Object.freeze(queryRoles),
    keyRoles: Object.freeze(keyRoles),
    allowedPairs: countedPairs,
    preservesSinglePrefixRead,
  });
}

// ============================================================================
// EXACT GQA SCALED DOT-PRODUCT ATTENTION WITH LAYER-N_L ROW PRUNING
// ============================================================================

/**
 * Exact GQA scaled dot-product attention (`scale = 1 / sqrt(d_h)`) operating on:
 *   - pre-rotated `Q [qRows, H_q * d_h]`
 *   - cached prefix `K_cache, V_cache [T_hist, H_kv * d_h]`
 *   - current `K_cur, V_cur [qRows, H_kv * d_h]`
 *   - binary allow mask `[qRows, T_hist + qRows]` (`1` = attend, `0` = masked)
 *
 * Uses FP64 inner dot-product, max-shifted softmax, and value accumulation for high numerical
 * fidelity against PyTorch `scaled_dot_product_attention`, casting final outputs to `Float32Array`.
 *
 * Supports:
 *   - `skipQueryRows`: exact Layer-N_L dead-compute pruning (skipped rows output exact `0.0` and
 *     consume zero attention work).
 *   - `captureHeadIndex`: captures exact `[qRows, T_hist + qRows]` attention probabilities for View 5.
 */
export function runGqaAttention(params: SigmaGqaAttentionParams): SigmaAttentionStepResult {
  const layerIndex = params.layerIndex ?? 1;
  const qRows = assertNonNegativeInt(params.qRows, 'qRows');
  const cachedPrefixLen = assertNonNegativeInt(params.cachedPrefixLen, 'cachedPrefixLen');
  const numQueryHeads = assertPositiveInt(params.numQueryHeads, 'numQueryHeads');
  const numKvHeads = assertPositiveInt(params.numKvHeads, 'numKvHeads');
  const headDim = assertPositiveInt(params.headDim, 'headDim');

  if (numQueryHeads % numKvHeads !== 0) {
    throw new RangeError(
      `Invalid GQA head configuration: numQueryHeads (${numQueryHeads}) must be a multiple of numKvHeads (${numKvHeads}).`,
    );
  }

  const captureHeadIndex = params.captureHeadIndex;
  if (
    captureHeadIndex !== undefined &&
    (!Number.isInteger(captureHeadIndex) || captureHeadIndex < 0 || captureHeadIndex >= numQueryHeads)
  ) {
    throw new RangeError(
      `Invalid captureHeadIndex ${String(captureHeadIndex)}: expected integer in [0, ${numQueryHeads - 1}].`,
    );
  }

  const kvGroupSize = numQueryHeads / numKvHeads;
  const qDim = numQueryHeads * headDim;
  const kvDim = numKvHeads * headDim;
  const totalKeys = cachedPrefixLen + qRows;

  let maskAllow: Uint8Array;
  if (params.mask instanceof Uint8Array) {
    maskAllow = params.mask;
  } else {
    if (
      params.mask.numQueries !== qRows ||
      params.mask.numKeys !== totalKeys ||
      params.mask.cachedPrefixLen !== cachedPrefixLen
    ) {
      throw new RangeError(
        `Mask dimension mismatch: expected (${qRows} x ${totalKeys}, T=${cachedPrefixLen}), got (${params.mask.numQueries} x ${params.mask.numKeys}, T=${params.mask.cachedPrefixLen}).`,
      );
    }
    maskAllow = params.mask.allow;
  }

  if (maskAllow.length < qRows * totalKeys) {
    throw new RangeError(
      `Mask buffer too small: expected at least ${qRows * totalKeys}, got ${maskAllow.length}.`,
    );
  }
  if (params.q.length < qRows * qDim) {
    throw new RangeError(`Q buffer too small: expected >= ${qRows * qDim}, got ${params.q.length}.`);
  }
  if (params.kCur.length < qRows * kvDim || params.vCur.length < qRows * kvDim) {
    throw new RangeError(
      `Current K/V buffers too small: expected >= ${qRows * kvDim}, got K=${params.kCur.length}, V=${params.vCur.length}.`,
    );
  }
  if (params.kCache.length < cachedPrefixLen * kvDim || params.vCache.length < cachedPrefixLen * kvDim) {
    throw new RangeError(
      `Cached K/V buffers too small: expected >= ${cachedPrefixLen * kvDim}, got K=${params.kCache.length}, V=${params.vCache.length}.`,
    );
  }

  const outLen = qRows * qDim;
  let output: Float32Array;
  if (params.out !== undefined) {
    if (params.out.length < outLen) {
      throw new RangeError(`Output buffer too small: expected >= ${outLen}, got ${params.out.length}.`);
    }
    output = params.out;
  } else {
    output = new Float32Array(outLen);
  }

  const inspectedHeadWeights =
    captureHeadIndex !== undefined ? new Float32Array(qRows * totalKeys) : undefined;

  const { q, kCache, vCache, kCur, vCur, skipQueryRows } = params;
  const scale = 1.0 / Math.sqrt(headDim);
  const scores = new Float64Array(totalKeys);
  const expWeights = new Float64Array(totalKeys);
  const valueAcc = new Float64Array(headDim);

  let allowedPairs = 0;

  for (let r = 0; r < qRows; r++) {
    const qRowBase = r * qDim;
    const maskRowBase = r * totalKeys;

    if (skipQueryRows !== undefined && skipQueryRows.has(r)) {
      output.fill(0, qRowBase, qRowBase + qDim);
      continue;
    }

    let rowAllowedCount = 0;
    for (let c = 0; c < totalKeys; c++) {
      if (maskAllow[maskRowBase + c] !== 0) {
        rowAllowedCount++;
      }
    }
    allowedPairs += rowAllowedCount;

    if (rowAllowedCount === 0) {
      output.fill(0, qRowBase, qRowBase + qDim);
      continue;
    }

    for (let h = 0; h < numQueryHeads; h++) {
      const kvh = Math.floor(h / kvGroupSize);
      const qHeadBase = qRowBase + h * headDim;
      const kvHeadOffset = kvh * headDim;

      // Pass 1: scaled dot products over allowed keys + running max in FP64.
      let maxScore = -Infinity;
      for (let c = 0; c < totalKeys; c++) {
        if (maskAllow[maskRowBase + c] === 0) {
          continue;
        }
        let dot = 0.0;
        if (c < cachedPrefixLen) {
          const kOff = c * kvDim + kvHeadOffset;
          for (let d = 0; d < headDim; d++) {
            dot += q[qHeadBase + d] * kCache[kOff + d];
          }
        } else {
          const kOff = (c - cachedPrefixLen) * kvDim + kvHeadOffset;
          for (let d = 0; d < headDim; d++) {
            dot += q[qHeadBase + d] * kCur[kOff + d];
          }
        }
        const scaled = dot * scale;
        scores[c] = scaled;
        if (scaled > maxScore) {
          maxScore = scaled;
        }
      }

      // Pass 2: max-shifted exponentials and normalizer in FP64.
      let sumExp = 0.0;
      for (let c = 0; c < totalKeys; c++) {
        if (maskAllow[maskRowBase + c] === 0) {
          expWeights[c] = 0.0;
          continue;
        }
        const w = Math.exp(scores[c] - maxScore);
        expWeights[c] = w;
        sumExp += w;
      }

      const invSum = sumExp > 0.0 ? 1.0 / sumExp : 0.0;
      valueAcc.fill(0.0);

      // Pass 3: weighted sum over V in FP64 (+ optional View-5 head weight capture).
      const captureThisHead = inspectedHeadWeights !== undefined && captureHeadIndex === h;
      for (let c = 0; c < totalKeys; c++) {
        if (maskAllow[maskRowBase + c] === 0) {
          continue;
        }
        const p = expWeights[c] * invSum;
        if (captureThisHead) {
          inspectedHeadWeights[maskRowBase + c] = p;
        }
        if (c < cachedPrefixLen) {
          const vOff = c * kvDim + kvHeadOffset;
          for (let d = 0; d < headDim; d++) {
            valueAcc[d] += p * vCache[vOff + d];
          }
        } else {
          const vOff = (c - cachedPrefixLen) * kvDim + kvHeadOffset;
          for (let d = 0; d < headDim; d++) {
            valueAcc[d] += p * vCur[vOff + d];
          }
        }
      }

      for (let d = 0; d < headDim; d++) {
        output[qHeadBase + d] = valueAcc[d];
      }
    }
  }

  const keys = kCur.length === qRows * kvDim ? kCur : kCur.subarray(0, qRows * kvDim);
  const values = vCur.length === qRows * kvDim ? vCur : vCur.subarray(0, qRows * kvDim);

  if (inspectedHeadWeights !== undefined && captureHeadIndex !== undefined) {
    return {
      layerIndex,
      output,
      keys,
      values,
      inspectedHeadWeights,
      inspectedHeadIndex: captureHeadIndex,
      allowedPairs,
    };
  }

  return {
    layerIndex,
    output,
    keys,
    values,
    allowedPairs,
  };
}

// ============================================================================
// LAYER-N_L DEAD-COMPUTE FRACTION PROOF (AUDIT §5.2: 35/37 = 94.59%, 25/26 = 96.15%)
// ============================================================================

/**
 * Computes the exact Layer-`N_L` dead dense projection fraction on clean rows `R` under
 * fused `M4` or history-only `M1` (where only `Op-Norm_1`, `W_K`, and `W_V` are live):
 *
 *   deadDenseFraction = (2 * d_q + 3 * d_ff) / (2 * d_q + 2 * d_kv + 3 * d_ff)
 *
 * Proves exact `35 / 37` (`94.5946%`) for 3B / `C1` and `25 / 26` (`96.1538%`) for 8B / `C2`
 * across BOTH production and `FullDepth-Narrow` miniature configs.
 */
export function computeLayerNLDeadDenseFraction(
  config: SigmaLayerNLConfigDimensions,
): SigmaLayerNLDeadDenseResult {
  const d = assertPositiveInt(config.hiddenSize, 'hiddenSize');
  const dFf = assertPositiveInt(config.intermediateSize, 'intermediateSize');
  const dQ = assertPositiveInt(config.qProjOutDim, 'qProjOutDim');
  const dKv = assertPositiveInt(config.kvProjOutDim, 'kvProjOutDim');
  const vocabSize = config.vocabSize !== undefined ? assertPositiveInt(config.vocabSize, 'vocabSize') : 0;

  const rawNum = 2 * dQ + 3 * dFf;
  const rawDen = 2 * dQ + 2 * dKv + 3 * dFf;
  const divisor = gcdInt(rawNum, rawDen);
  const numerator = rawNum / divisor;
  const denominator = rawDen / divisor;
  const fraction = rawNum / rawDen;

  const liveDenseFlopsPerRow = 4 * d * dKv;
  const deadDenseFlopsPerRow = 2 * d * rawNum;
  const totalDenseFlopsPerRow = liveDenseFlopsPerRow + deadDenseFlopsPerRow;
  const deadHeadFlopsPerRow = 2 * d * vocabSize;

  let liveOpCountM4M1 = 0;
  let deadOpCountM4M1 = 0;
  for (let i = 0; i < SIGMA_LAYER_NL_OPERATORS.length; i++) {
    if (SIGMA_LAYER_NL_OPERATORS[i].statusM4HistoryM1 === 'LIVE') {
      liveOpCountM4M1++;
    } else {
      deadOpCountM4M1++;
    }
  }

  return Object.freeze({
    fraction,
    percent: fraction * 100,
    numerator,
    denominator,
    liveDenseFlopsPerRow,
    deadDenseFlopsPerRow,
    totalDenseFlopsPerRow,
    deadHeadFlopsPerRow,
    liveOpCountM4M1,
    deadOpCountM4M1,
  });
}
