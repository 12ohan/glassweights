import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

import * as SigmaBarrel from '../src/sigma/index';
import {
  A10_HIDDEN_SIZE,
  A10_LARGE_VOCAB_SIZE,
  A10_LATENT_DIM,
  A10_TILE_COUNT,
  A10_TILE_SIZE,
  A62_BLOCK_SIZE,
  A62_FP32_HALF_ULP_AT_ONE,
  A62_HIDDEN_SIZE,
  A62_INTERMEDIATE_SIZE,
  A62_MAX_ALLOWED_OFFSET_ULPS,
  A62_MIDPOINT_OFFSET,
  A62_MIDPOINT_OFFSET_ULPS,
  A62_NUM_LAYERS,
  A62_SPLIT_K_WAYS,
  A62_VOCAB_SIZE,
  A77_QUARANTINE_BADGE,
  KV_TAIL_RAIL_MAX_ENTRIES,
  LAWFUL_PROBE_BADGE,
  LAWFUL_PROBE_CATEGORY,
  MAX_SIGMA_BRANCHES,
  READ_ONLY_TRAINING_BADGE,
  SIGMA_A69_TRAINING_FREEZE_MATRIX,
  SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD,
  SIGMA_BOS_TOKEN_ID,
  SIGMA_FAULT_BREAKERS,
  SIGMA_FAULT_BREAKER_LIST,
  SIGMA_IM_END_TOKEN_ID,
  SIGMA_IM_START_TOKEN_ID,
  SIGMA_SESSION_RAM_CEILING_BYTES,
  SIGMA_T_MAX_VIZ,
  SPEC_FORMULA_BADGE,
  SigmaBranchCapacityError,
  SigmaMidSessionMutationError,
  SigmaSession,
  assertSpecInvariants,
  auditSigmaSessionMemory,
  buildA10LargeVocabFixture,
  buildA62FixtureParams,
  buildRooflineSweep,
  computeFiveModeRoofline,
  computeIsolatedMaskedParadigmReference,
  computeProdSpecMetrics,
  createA77ChainModel,
  createSigmaPrng,
  createSigmaSession,
  evaluateA71SupervisionWindow,
  evaluateA77Posterior,
  getBranchMiniConfig,
  getDefaultCoResidentSigmaWeights,
  perturbA77TrailingSlot,
  rolloutA77Trajectory,
  runA10LargeVocabDiagnostic,
  runA62Bf16TieFlipProbe,
  runA64URepairProbe,
  runA68PackingProbe,
  runFaultBreakerComparison,
  runN1ToN11CliffOscilloscope,
  verifyA77MarkovZeroScTheorem,
  type SigmaA68RegKind,
  type SigmaBranchState,
  type SigmaFaultBreakerId,
  type SigmaKvCacheSlab,
  type SigmaKvHistBytes,
  type SigmaModelScale,
  type SigmaRooflineRegime,
} from '../src/sigma/index';

// ============================================================================
// SHARED DETERMINISTIC FIXTURES & BIT-EXACT SNAPSHOT HELPERS
// ============================================================================

const CO_RESIDENT = getDefaultCoResidentSigmaWeights();
const W_C1 = CO_RESIDENT.c1;
const W_C2 = CO_RESIDENT.c2;

const CANONICAL_PROMPT: readonly number[] = [SIGMA_BOS_TOKEN_ID, 6, 64, 65];

interface KvSlabBitSnapshot {
  readonly scale: SigmaModelScale;
  readonly numLayers: number;
  readonly kvDim: number;
  readonly materializedLen: number;
  readonly committedLen: number;
  readonly keyBits: readonly Uint32Array[];
  readonly valBits: readonly Uint32Array[];
}

function snapshotKvSlabBits(slab: SigmaKvCacheSlab): KvSlabBitSnapshot {
  const keyBits: Uint32Array[] = new Array<Uint32Array>(slab.numLayers);
  const valBits: Uint32Array[] = new Array<Uint32Array>(slab.numLayers);
  for (let l = 0; l < slab.numLayers; l++) {
    const kArr = slab.keys[l];
    const vArr = slab.values[l];
    keyBits[l] = new Uint32Array(
      new Uint32Array(kArr.buffer, kArr.byteOffset, kArr.length),
    );
    valBits[l] = new Uint32Array(
      new Uint32Array(vArr.buffer, vArr.byteOffset, vArr.length),
    );
  }
  return {
    scale: slab.scale,
    numLayers: slab.numLayers,
    kvDim: slab.kvDim,
    materializedLen: slab.materializedLen,
    committedLen: slab.committedLen,
    keyBits,
    valBits,
  };
}

function assertKvSlabBitIdentical(
  slab: SigmaKvCacheSlab,
  snap: KvSlabBitSnapshot,
  context: string,
): void {
  expect(slab.scale, `${context}: scale`).toBe(snap.scale);
  expect(slab.numLayers, `${context}: numLayers`).toBe(snap.numLayers);
  expect(slab.kvDim, `${context}: kvDim`).toBe(snap.kvDim);
  expect(slab.materializedLen, `${context}: materializedLen`).toBe(snap.materializedLen);
  expect(slab.committedLen, `${context}: committedLen`).toBe(snap.committedLen);

  for (let l = 0; l < snap.numLayers; l++) {
    const kNow = new Uint32Array(
      slab.keys[l].buffer,
      slab.keys[l].byteOffset,
      slab.keys[l].length,
    );
    const vNow = new Uint32Array(
      slab.values[l].buffer,
      slab.values[l].byteOffset,
      slab.values[l].length,
    );
    const kRef = snap.keyBits[l];
    const vRef = snap.valBits[l];
    expect(kNow.length, `${context}: layer ${l} K length`).toBe(kRef.length);
    expect(vNow.length, `${context}: layer ${l} V length`).toBe(vRef.length);
    for (let i = 0; i < kRef.length; i++) {
      if (kNow[i] !== kRef[i]) {
        throw new Error(
          `${context}: layer ${l} K bit mismatch at index ${i} (${kNow[i]} !== ${kRef[i]})`,
        );
      }
      if (vNow[i] !== vRef[i]) {
        throw new Error(
          `${context}: layer ${l} V bit mismatch at index ${i} (${vNow[i]} !== ${vRef[i]})`,
        );
      }
    }
  }
}

function l2NormSlice(arr: ArrayLike<number>, start: number, len: number): number {
  let sumSq = 0.0;
  for (let i = 0; i < len; i++) {
    const x = arr[start + i];
    sumSq += x * x;
  }
  return Math.sqrt(sumSq);
}

function assertCleanUserFacingString(value: string, context: string): void {
  expect(value, `${context}: must never contain literal "Infinity"`).not.toMatch(/Infinity/i);
  expect(value, `${context}: must never contain literal "∞"`).not.toContain('∞');
  expect(value, `${context}: must never contain literal "NaN"`).not.toMatch(/\bNaN\b/);
  expect(value, `${context}: must never contain literal "undefined"`).not.toMatch(/\bundefined\b/);
}

function collectStringsRecursive(
  value: unknown,
  path: string,
  out: Array<{ readonly path: string; readonly value: string }>,
  visited = new WeakSet<object>(),
): void {
  if (typeof value === 'string') {
    out.push({ path, value });
    return;
  }
  if (value === null || value === undefined || typeof value !== 'object') {
    return;
  }
  if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) {
    return;
  }
  if (visited.has(value)) {
    return;
  }
  visited.add(value);
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      collectStringsRecursive(value[i], `${path}[${i}]`, out, visited);
    }
    return;
  }
  const rec = value as Record<string, unknown>;
  for (const key of Object.keys(rec)) {
    collectStringsRecursive(rec[key], `${path}.${key}`, out, visited);
  }
}

// ============================================================================
// 1. MICRO-FIXTURE 1: A-77 ANALYTIC COUPLED-FACTOR POSTERIOR
// ============================================================================

describe('SIGMA2 Micro-Fixture 1: A-77 Analytic Coupled-Factor Posterior', () => {
  const model = createA77ChainModel(W_C1.eTilde, 0x0a77c0de, {
    blockSize: 8,
    latentDim: 16,
  });

  it('stamps permanent quarantine badge and produces exact normalized FP64 chain posteriors', () => {
    expect(model.badge).toBe(A77_QUARANTINE_BADGE);
    expect(model.badge).toBe(
      'ANALYTIC REFERENCE DENOISER — NOT A SIGMA TRANSFORMER FORWARD PASS',
    );
    expect(model.trajectorySource).toBe('AnalyticPosterior');
    expect(model.quarantinedFromBackbone).toBe(true);
    expect(model.vocabSize).toBe(16);
    expect(model.blockSize).toBe(8);
    expect(model.latentDim).toBe(16);

    // Every chain anchor lies strictly on S^{d_e - 1} in FP64
    for (let v = 0; v < model.vocabSize; v++) {
      const n = l2NormSlice(model.anchors, v * model.latentDim, model.latentDim);
      expect(Math.abs(n - 1.0)).toBeLessThanOrEqual(1e-12);
    }

    const rng = createSigmaPrng(0x77001);
    const zT = rng.fillGaussianF64(new Float64Array(model.blockSize * model.latentDim), 0.75);
    const post = evaluateA77Posterior(model, zT, -0.5);

    expect(post.badge).toBe(A77_QUARANTINE_BADGE);
    expect(post.trajectorySource).toBe('AnalyticPosterior');
    expect(post.quarantinedFromBackbone).toBe(true);
    expect(post.ignoredSelfCond).toBe(true);
    expect(post.maxPartitionConsistencyErr).toBeLessThanOrEqual(1e-12);

    for (let j = 0; j < model.blockSize; j++) {
      let sumP = 0.0;
      for (let v = 0; v < model.vocabSize; v++) {
        const p = post.probs[j * model.vocabSize + v];
        expect(Number.isFinite(p)).toBe(true);
        expect(p).toBeGreaterThanOrEqual(0.0);
        sumP += p;
      }
      expect(Math.abs(sumP - 1.0)).toBeLessThanOrEqual(1e-12);
      expect(post.expectedEmbedNorms[j]).toBeLessThanOrEqual(1.0 + 1e-12);
    }
  });

  it('propagates coupled chain lookahead perturbations from doomed slots (i* >= S) into prefix (j < S)', () => {
    const rng = createSigmaPrng(0x77002);
    const zT = rng.fillGaussianF64(new Float64Array(model.blockSize * model.latentDim), 0.9);
    const commitStride = 4;

    // Perturb doomed trailing slots i* >= S (`4, 5, 6, 7`) with a substantial latent shift
    const deltaZ = new Float64Array(model.latentDim);
    for (let k = 0; k < model.latentDim; k++) {
      deltaZ[k] = 1.6 * model.anchors[7 * model.latentDim + k] - 1.2 * model.anchors[2 * model.latentDim + k];
    }

    for (const doomedSlot of [4, 5, 6, 7]) {
      const res = perturbA77TrailingSlot(model, zT, 0.25, doomedSlot, deltaZ, commitStride);
      expect(res.badge).toBe(A77_QUARANTINE_BADGE);
      expect(res.trajectorySource).toBe('AnalyticPosterior');
      expect(res.quarantinedFromBackbone).toBe(true);
      expect(res.isDoomedTrailingSlot).toBe(true);
      expect(res.commitStride).toBe(commitStride);
      expect(res.deltaZNorm).toBeGreaterThan(0);
      expect(res.prefixVisiblyPerturbed).toBe(true);
      expect(res.maxPrefixProbL1Delta).toBeGreaterThan(0);
      expect(res.maxPrefixEmbedL2Delta).toBeGreaterThan(0);
      // Every prefix slot j < S receives non-zero backward belief message from coupled chain
      expect(res.slotProbL1Delta[commitStride - 1]).toBeGreaterThan(0);
      expect(res.slotEmbedL2Delta[commitStride - 1]).toBeGreaterThan(0);
    }

    // Immediate boundary slot i* = S = 4 imparts sizable measurable drag on slot 3
    const boundaryDrag = perturbA77TrailingSlot(model, zT, 0.25, 4, deltaZ, commitStride);
    expect(boundaryDrag.slotProbL1Delta[3]).toBeGreaterThan(1e-4);
    expect(boundaryDrag.slotEmbedL2Delta[3]).toBeGreaterThan(1e-4);
  });

  it('proves exact 0.000000 Markov-Sufficiency Zero-SC invariance across evaluation and full rollouts', () => {
    const rng = createSigmaPrng(0x77003);
    const stateLen = model.blockSize * model.latentDim;
    const zT = rng.fillGaussianF64(new Float64Array(stateLen), 1.0);
    const eFbZero = new Float32Array(stateLen);
    const eFbWild = rng.fillGaussianF32(new Float32Array(stateLen), 4.5);

    const proof = verifyA77MarkovZeroScTheorem(model, zT, -1.25, eFbZero, eFbWild);
    expect(proof.badge).toBe(A77_QUARANTINE_BADGE);
    expect(proof.trajectorySource).toBe('AnalyticPosterior');
    expect(proof.quarantinedFromBackbone).toBe(true);
    expect(proof.eFbInputMaxAbsDiff).toBeGreaterThan(1.0);
    expect(proof.maxProbDiff).toBe(0);
    expect(proof.maxEmbedDiff).toBe(0);
    expect(proof.maxLogPosteriorDiff).toBe(0);
    expect(proof.argmaxMismatchCount).toBe(0);
    expect(proof.exactZeroDependence).toBe(true);

    // Full rollout across U1_ddpm, U2_ddim, and U3_phased_dmd must also be bit-identical regardless of e_fb
    for (const sampler of ['U1_ddpm', 'U2_ddim', 'U3_phased_dmd'] as const) {
      const steps = sampler === 'U3_phased_dmd' ? 4 : 6;
      const runA = rolloutA77Trajectory(model, {
        sampler,
        steps,
        commitStride: 4,
        seed: 0x777,
        ignoredSelfCondEfb: eFbZero,
      });
      const runB = rolloutA77Trajectory(model, {
        sampler,
        steps,
        commitStride: 4,
        seed: 0x777,
        ignoredSelfCondEfb: eFbWild,
      });

      expect(runA.badge).toBe(A77_QUARANTINE_BADGE);
      expect(runA.trajectorySource).toBe('AnalyticPosterior');
      expect(runA.committedTokenIds).toHaveLength(4);
      expect(runA.discardedLookaheadTokenIds).toHaveLength(4);
      expect(runA.stabilization).toHaveLength(model.blockSize);

      for (let i = 0; i < runA.terminalZ.length; i++) {
        expect(runA.terminalZ[i]).toBe(runB.terminalZ[i]);
      }
      for (let i = 0; i < runA.terminalPosterior.probs.length; i++) {
        expect(runA.terminalPosterior.probs[i]).toBe(runB.terminalPosterior.probs[i]);
      }
      expect(Array.from(runA.committedTokenIds)).toEqual(Array.from(runB.committedTokenIds));
    }
  });
});

// ============================================================================
// 2. MICRO-FIXTURE 2: LAWFUL NUMERICAL PROBES (A-62, N1–N11, A-64)
// ============================================================================

describe('SIGMA2 Micro-Fixture 2A: A-62 Isolated 2-Layer GB200-TC BF16 Tie-Flip', () => {
  it('deterministically flips argmax 0 <-> 1 between sequential GEMV and 4-way split-K GEMM with LAWFUL_PROBE category', () => {
    const params = buildA62FixtureParams();
    expect(params.probeCategory).toBe(LAWFUL_PROBE_CATEGORY);
    expect(params.isFaultLab).toBe(false);
    expect(params.badge).toBe(LAWFUL_PROBE_BADGE);
    expect(params.numLayers).toBe(A62_NUM_LAYERS);
    expect(params.hiddenSize).toBe(A62_HIDDEN_SIZE);
    expect(params.intermediateSize).toBe(A62_INTERMEDIATE_SIZE);
    expect(params.blockSize).toBe(A62_BLOCK_SIZE);
    expect(params.vocabSize).toBe(A62_VOCAB_SIZE);
    expect(params.splitKWays).toBe(A62_SPLIT_K_WAYS);
    expect(params.offsetUlps).toBe(A62_MIDPOINT_OFFSET_ULPS);
    expect(params.offsetUlps).toBeLessThanOrEqual(A62_MAX_ALLOWED_OFFSET_ULPS);
    expect(params.midpointOffset).toBe(A62_MIDPOINT_OFFSET);
    expect(params.midpointOffset).toBe(12 * A62_FP32_HALF_ULP_AT_ONE);

    const res1 = runA62Bf16TieFlipProbe(params);
    const res2 = runA62Bf16TieFlipProbe(params);

    expect(res1.probeCategory).toBe('LAWFUL_PROBE');
    expect(res1.isFaultLab).toBe(false);
    expect(res1.within35UlpBound).toBe(true);
    expect(res1.hiddenSize).toBe(24);
    expect(res1.intermediateSize).toBe(48);
    expect(res1.midpointOffset).toBe(12 * 2 ** -24);
    expect(res1.layer0Coord0ExactFp64).toBe(1.0 + 2 ** -8 + 12 * 2 ** -24);

    // Exact dual-reduction split across BF16 half-ULP midpoint (1.00390625)
    expect(res1.gemv.order).toBe('sequential');
    expect(res1.gemv.batchWidth).toBe(1);
    expect(res1.gemv.layer0Coord0AccFp32).toBeLessThanOrEqual(params.bf16HalfUlpMidpoint);
    expect(res1.gemv.layer0Coord0OutBf16).toBe(1.0);
    expect(res1.gemv.argmaxTokenId).toBe(0);
    expect(res1.marginGemv).toBeGreaterThan(0);

    expect(res1.gemm.order).toBe('split_k_4way');
    expect(res1.gemm.batchWidth).toBe(8);
    expect(res1.gemm.layer0Coord0AccFp32).toBeGreaterThan(params.bf16HalfUlpMidpoint);
    expect(res1.gemm.layer0Coord0OutBf16).toBe(1.0078125);
    expect(res1.gemm.argmaxTokenId).toBe(1);
    expect(res1.marginGemm).toBeGreaterThan(0);

    expect(res1.argmaxFlipped).toBe(true);
    expect(res1.deterministicFlip0To1).toBe(true);
    expect(res1.maxHiddenDiff).toBeGreaterThan(0);

    // Bit-for-bit deterministic repeatability
    expect(res2.gemv.argmaxTokenId).toBe(res1.gemv.argmaxTokenId);
    expect(res2.gemm.argmaxTokenId).toBe(res1.gemm.argmaxTokenId);
    expect(res2.marginGemv).toBe(res1.marginGemv);
    expect(res2.marginGemm).toBe(res1.marginGemm);
    expect(res2.maxHiddenDiff).toBe(res1.maxHiddenDiff);
  });
});

describe('SIGMA2 Micro-Fixture 2B: N1–N11 4-Category Numerical-Cliff Oscilloscope', () => {
  const osc = runN1ToN11CliffOscilloscope();

  it('stamps LAWFUL_PROBE category and is strictly separated from Fault Lab', () => {
    expect(osc.probeCategory).toBe('LAWFUL_PROBE');
    expect(osc.isFaultLab).toBe(false);
    expect(osc.badge).toBe(LAWFUL_PROBE_BADGE);
  });

  it('Cat 1: reproduces FP32 sqrt(1 - alpha^2) == 0 collapse at gamma_s = -17 and kappa collapse at -1e-8', () => {
    const atM17 = osc.cat1ScheduleCancellation.sigmaAtMinus17;
    expect(atM17.gammaS).toBe(-17.0);
    expect(atM17.naiveFp32).toBe(0.0);
    expect(atM17.collapsedToZero).toBe(true);
    expect(atM17.exactFp64).toBeGreaterThan(0.0);
    expect(atM17.safeFp32).toBeGreaterThan(0.0);

    const kAt1e8 = osc.cat1ScheduleCancellation.kappaAtMinus1e8;
    expect(kAt1e8.dGamma).toBe(-1e-8);
    expect(kAt1e8.naiveFp32).toBe(0.0);
    expect(kAt1e8.collapsedToZero).toBe(true);
    expect(kAt1e8.exactFp64).toBeGreaterThan(0.0);
    expect(kAt1e8.safeExpm1Fp32).toBeGreaterThan(0.0);
  });

  it('Cat 2: reproduces FP32 Delta_var negative flips at 7.843 & 7.866 and zero cliff at 7.971 vs FP64 >= 0', () => {
    const cat2 = osc.cat2NonSterbenzDeltaVar;
    expect(cat2.fp64AlwaysNonNegative).toBe(true);

    expect(cat2.cliff7843OrderB.gamma1).toBe(7.843);
    expect(cat2.cliff7843OrderB.orderBFp32).toBeLessThan(0.0);
    expect(cat2.cliff7843OrderB.exactFp64).toBeGreaterThan(0.0);

    expect(cat2.cliff7866OrderD.gamma1).toBe(7.866);
    expect(cat2.cliff7866OrderD.orderDFp32).toBeLessThan(0.0);
    expect(cat2.cliff7866OrderD.exactFp64).toBeGreaterThan(0.0);

    expect(cat2.cliff7971OrderC.gamma1).toBe(7.971);
    expect(cat2.cliff7971OrderC.orderCFp32).toBe(0.0);
    expect(cat2.cliff7971OrderC.exactFp64).toBeGreaterThan(0.0);

    for (const s of cat2.samples) {
      expect(Number.isFinite(s.exactFp64)).toBe(true);
      expect(s.exactFp64).toBeGreaterThanOrEqual(0.0);
    }
  });

  it('Cat 3: reproduces P_B = 32 power-basis explosion vs FP64 De Casteljau <= 1e-14', () => {
    const cat3 = osc.cat3BernsteinPowerBasis;
    expect(cat3.degree).toBe(32);
    expect(cat3.binomialC32_16Exact).toBe(601_080_390);
    expect(cat3.fp32ExactIntCeiling).toBe(16_777_216);
    expect(cat3.exceedsFp32ExactInt).toBe(true);
    expect(cat3.binomialC32_16Fp32).not.toBe(cat3.binomialC32_16Exact);

    // Power-basis monomial coefficients & FP32 evaluation explode catastrophically
    expect(cat3.maxMonomialCoeffAbs).toBeGreaterThan(1e10);
    expect(cat3.maxMonomialFp32Err).toBeGreaterThan(1000);
    expect(cat3.minMonomialFp32Val).toBeLessThan(-1000);
    // Even FP64 monomial Horner loses substantial digits compared to De Casteljau
    expect(cat3.maxMonomialFp64Err).toBeGreaterThan(cat3.maxDeCasteljauErr * 1e6);

    // FP64 De Casteljau stays strictly <= 1e-14 across the entire domain
    expect(cat3.maxDeCasteljauErr).toBeLessThanOrEqual(1e-14);
    for (const s of cat3.samples) {
      expect(s.deCasteljauAbsErr).toBeLessThanOrEqual(1e-14);
    }
  });

  it('Cat 4: reproduces p = 257 BF16 RoPE -57.30° (-1.0 rad) phase snap', () => {
    const cat4 = osc.cat4Bf16RopeSnap257;
    expect(cat4.probeAt257.position).toBe(257);
    expect(cat4.probeAt257.snappedPosition).toBe(256);
    expect(cat4.probeAt257.deltaAngleRad).toBe(-1.0);
    expect(cat4.probeAt257.deltaAngleDeg).toBeCloseTo(-57.29578, 4);
    expect(cat4.probeAt257.deltaAngleDeg).toBeCloseTo(-57.3, 2);
    expect(cat4.exactAdjacentRelativeCos).toBeCloseTo(Math.cos(1.0), 12);
    expect(cat4.snappedAdjacentRelativeCos).toBe(1.0);

    const sweep257 = cat4.sweep.find((s) => s.position === 257);
    expect(sweep257).toBeDefined();
    expect(sweep257?.snappedPosition).toBe(256);
    expect(sweep257?.deltaAngleDeg).toBeCloseTo(-57.3, 2);
  });
});

describe('SIGMA2 Micro-Fixture 2C: A-64 Dual 0.0 vs. 1e-8 < 1e-6 U-Repair', () => {
  it('refutes false 0/0 = non-finite claim and restores IDs 10 & 11 under both arithmetic (C-5 default) and spherical mean', () => {
    const embedCopy = Float32Array.from(W_C1.embedTokens);

    // Default C-5 mode is 'arithmetic'
    const arith = runA64URepairProbe(W_C1.embedTokens);
    const sph = runA64URepairProbe(W_C1.embedTokens, 'spherical');

    // Never mutates caller's embedding matrix
    for (let i = 0; i < embedCopy.length; i++) {
      expect(W_C1.embedTokens[i]).toBe(embedCopy[i]);
    }

    for (const [label, res, expectedMode] of [
      ['arithmetic (C-5 default)', arith, 'arithmetic'],
      ['spherical (Fréchet mean)', sph, 'spherical'],
    ] as const) {
      expect(res.probeCategory, label).toBe('LAWFUL_PROBE');
      expect(res.isFaultLab, label).toBe(false);
      expect(res.mode, label).toBe(expectedMode);

      // Refutes false 0/0 = non-finite claim: 0 row -> norm 0, 1e-8 row -> norm 0.5, both finite!
      expect(res.zeroRowFinite, label).toBe(true);
      expect(res.zeroRowNorm, label).toBe(0.0);
      expect(res.epsRowFinite, label).toBe(true);
      expect(res.epsRowNorm, label).toBeCloseTo(0.5, 6);
      expect(res.refutesFalseNanClaim, label).toBe(true);

      // Restores special token IDs 10 & 11 to unit norm and unit gradient scale
      expect(res.repairedRowIds).toContain(SIGMA_IM_START_TOKEN_ID);
      expect(res.repairedRowIds).toContain(SIGMA_IM_END_TOKEN_ID);
      expect(res.maxRepairedUnitNormError, label).toBeLessThanOrEqual(1e-6);
      expect(res.gradientStabilityRestored, label).toBe(true);

      expect(res.specialRowReports).toHaveLength(2);
      const rep10 = res.specialRowReports.find((r) => r.tokenId === 10);
      const rep11 = res.specialRowReports.find((r) => r.tokenId === 11);
      expect(rep10).toBeDefined();
      expect(rep11).toBeDefined();

      expect(rep10?.syntheticRawNorm).toBe(0.0);
      expect(rep10?.normalizedBeforeRepairNorm).toBe(0.0);
      expect(rep10?.gradScaleBeforeRepair).toBeGreaterThan(1e7);
      expect(rep10?.unitNormErrorAfterRepair).toBeLessThanOrEqual(1e-6);
      expect(rep10?.gradScaleAfterRepair).toBeCloseTo(1.0, 5);

      expect(rep11?.syntheticRawNorm).toBeCloseTo(1e-8, 12);
      expect(rep11?.normalizedBeforeRepairNorm).toBeCloseTo(0.5, 6);
      expect(rep11?.gradScaleBeforeRepair).toBeGreaterThan(1e7);
      expect(rep11?.unitNormErrorAfterRepair).toBeLessThanOrEqual(1e-6);
      expect(rep11?.gradScaleAfterRepair).toBeCloseTo(1.0, 5);

      // Repair direction itself lies cleanly on S^{d-1}
      const dirNorm = l2NormSlice(res.repairDirection, 0, res.dim);
      expect(Math.abs(dirNorm - 1.0)).toBeLessThanOrEqual(1e-12);
      expect(Number.isFinite(res.angleBetweenArithmeticAndSphericalRad)).toBe(true);
      expect(res.angleBetweenArithmeticAndSphericalRad).toBeGreaterThanOrEqual(0.0);
    }
  });
});

// ============================================================================
// 3. MICRO-FIXTURE 3 (A-68 PACKING) & FIXTURE 4 (A-10 V=1,920 TILING)
// ============================================================================

describe('SIGMA2 Micro-Fixture 3: A-68 High-d_e Constellation Packing Probe', () => {
  it('enforces tangent-space projection and unit-sphere retraction | ||e_v|| - 1 | <= 1e-6 at EVERY step across d_e in {4, 8, 16} and all 3 regKinds', () => {
    const dims: readonly (4 | 8 | 16)[] = [4, 8, 16];
    const regKinds: readonly SigmaA68RegKind[] = ['zero_reg', 'susreg', 'ms_susreg'];

    for (const de of dims) {
      const results: Record<SigmaA68RegKind, ReturnType<typeof runA68PackingProbe>> = {
        zero_reg: runA68PackingProbe({
          de,
          vocabCount: 32,
          regKind: 'zero_reg',
          steps: 10,
          lr: 0.08,
          seed: 0x0a680000 + de,
          numSlices: 24,
        }),
        susreg: runA68PackingProbe({
          de,
          vocabCount: 32,
          regKind: 'susreg',
          steps: 10,
          lr: 0.08,
          seed: 0x0a680000 + de,
          numSlices: 24,
        }),
        ms_susreg: runA68PackingProbe({
          de,
          vocabCount: 32,
          regKind: 'ms_susreg',
          steps: 10,
          lr: 0.08,
          seed: 0x0a680000 + de,
          numSlices: 24,
        }),
      };

      for (const regKind of regKinds) {
        const res = results[regKind];
        expect(res.probeCategory).toBe('LAWFUL_PROBE');
        expect(res.isFaultLab).toBe(false);
        expect(res.de).toBe(de);
        expect(res.history).toHaveLength(11);
        expect(res.maxUnitNormErrorAcrossRun).toBeLessThanOrEqual(1e-6);

        // Check beta scales match exact regularization tier
        if (regKind === 'zero_reg') {
          expect(res.betaScales).toEqual([]);
        } else if (regKind === 'susreg') {
          expect(res.betaScales).toEqual([1.0]);
        } else {
          expect(res.betaScales).toEqual([1.0, 16.0]);
        }

        // Verify EVERY step satisfies unit-sphere retraction AND exact tangent projection
        for (const h of res.history) {
          expect(h.maxUnitNormError).toBeLessThanOrEqual(1e-6);
          expect(h.maxTangentOrthogonalityError).toBeLessThanOrEqual(1e-12);
          expect(Number.isFinite(h.totalLoss)).toBe(true);
          expect(h.effectiveRank).toBeGreaterThanOrEqual(1.0 - 1e-9);
          expect(h.effectiveRank).toBeLessThanOrEqual(de + 1e-9);
        }

        // Direct elementwise norm verification on every single final anchor
        for (let v = 0; v < res.vocabCount; v++) {
          const norm = l2NormSlice(res.finalPoints, v * de, de);
          expect(Math.abs(norm - 1.0)).toBeLessThanOrEqual(1e-6);
        }
      }

      // MS-SUSReg expands effective rank and minimum pairwise spacing compared to unregularized Zero-Reg collapse
      expect(results.ms_susreg.finalEffectiveRank).toBeGreaterThan(
        results.zero_reg.finalEffectiveRank,
      );
      expect(results.ms_susreg.finalMinPairwiseDist).toBeGreaterThan(
        results.zero_reg.finalMinPairwiseDist,
      );
      expect(results.susreg.finalEffectiveRank).toBeGreaterThan(
        results.zero_reg.finalEffectiveRank,
      );
    }
  });
});

describe('SIGMA2 Micro-Fixture 4: A-10 V = 1,920 (30 x 64) Flat Online Tiling Diagnostic', () => {
  it('matches dense FP64-acc readout within <= 1 ULP with exact argmax parity and 120x writeback reduction', () => {
    const fixture = buildA10LargeVocabFixture(0x0a101920, 8);
    expect(fixture.probeCategory).toBe('LAWFUL_PROBE');
    expect(fixture.isFaultLab).toBe(false);
    expect(fixture.vocabSize).toBe(A10_LARGE_VOCAB_SIZE);
    expect(fixture.vocabSize).toBe(1920);
    expect(fixture.tileSize).toBe(A10_TILE_SIZE);
    expect(fixture.tileSize).toBe(64);
    expect(fixture.tileCount).toBe(A10_TILE_COUNT);
    expect(fixture.tileCount).toBe(30);
    expect(fixture.hiddenSize).toBe(A10_HIDDEN_SIZE);
    expect(fixture.latentDim).toBe(A10_LATENT_DIM);

    const diag = runA10LargeVocabDiagnostic(fixture);
    expect(diag.probeCategory).toBe('LAWFUL_PROBE');
    expect(diag.isFaultLab).toBe(false);
    expect(diag.maxUlpErr).toBeLessThanOrEqual(1);
    expect(diag.argmaxExactMatch).toBe(true);
    expect(diag.passesUlpGate).toBe(true);
    expect(diag.denseWritebackBytes).toBe(8 * 1920 * 4);
    expect(diag.tiledWritebackBytes).toBe(8 * 16 * 4);
    expect(diag.peakTileBufferBytes).toBe(64 * 4);
    expect(diag.writebackReductionRatio).toBe(120);
  });
});

// ============================================================================
// 4. ARCH READOUTS: SPEC METRICS, A-67 5-MODE ROOFLINE, A-69/A-71, A-44 ISOLATION
// ============================================================================

describe('SIGMA2 ArchReadouts: Production 3B/8B Formulas, A-67 Rooflines, A-69/A-71 Cards & A-44 Isolation', () => {
  it('computes exact dual-denominator Aux shares, Mode C drafter head share, 3328x/4352x KV/latent ratio, and b_hist in {1, 2, 4} B (C-5 default 2 B)', () => {
    const m3Default = computeProdSpecMetrics('3b');
    const m8Default = computeProdSpecMetrics('8b');

    expect(m3Default.badge).toBe(SPEC_FORMULA_BADGE);
    expect(m8Default.badge).toBe(SPEC_FORMULA_BADGE);
    expect(m3Default.executedInBrowser).toBe(false);
    expect(m8Default.executedInBrowser).toBe(false);

    // C-5 default b_hist = 2 B (BF16), zBytes = 4 B (FP32)
    expect(m3Default.bHistBytes).toBe(2);
    expect(m8Default.bHistBytes).toBe(2);
    expect(m3Default.zBytes).toBe(4);
    expect(m8Default.zBytes).toBe(4);

    // Exact reconciled safetensors totals (0 B diff across 42/42 HF shards)
    expect(m3Default.totalParams2VD).toBe(3_834_051_618);
    expect(m3Default.totalParams3VD).toBe(4_236_704_802);
    expect(m3Default.auxTotalParams).toBe(2_392_098);
    expect(m8Default.totalParams2VD).toBe(8_492_044_322);
    expect(m8Default.totalParams3VD).toBe(9_028_915_234);
    expect(m8Default.auxTotalParams).toBe(2_490_402);

    // Exact dual-denominator Aux shares:
    // Whole dual-head: 0.0565% (3B) / 0.0276% (8B)
    // Vocab + Aux:     0.1976% (3B) / 0.1544% (8B)
    expect(m3Default.auxShareWholeDualHeadPct).toBeCloseTo(0.0565, 4);
    expect(m8Default.auxShareWholeDualHeadPct).toBeCloseTo(0.0276, 4);
    expect(m3Default.auxShareVocabPlusAuxPct).toBeCloseTo(0.1976, 4);
    expect(m8Default.auxShareVocabPlusAuxPct).toBeCloseTo(0.1544, 4);
    expect(m3Default.auxShareWholeDualHead).toBeCloseTo(
      m3Default.auxTotalParams / m3Default.totalParams3VD,
      15,
    );
    expect(m3Default.auxShareVocabPlusAux).toBeCloseTo(
      m3Default.auxTotalParams / (m3Default.threeVdParams + m3Default.auxTotalParams),
      15,
    );

    // Mode C drafter head share: 91.48% (3B) / 90.26% (8B)
    expect(m3Default.drafterHeadSharePct).toBeCloseTo(91.48, 2);
    expect(m8Default.drafterHeadSharePct).toBeCloseTo(90.26, 2);

    // Per-token KV/latent element ratios: 3,328x (3B) / 4,352x (8B)
    expect(m3Default.kvToLatentElementRatio).toBe(3328);
    expect(m8Default.kvToLatentElementRatio).toBe(4352);

    // Parameterized b_hist in {1, 2, 4} B scaling (and zBytes = 8 FP64)
    for (const bHist of [1, 2, 4] as readonly SigmaKvHistBytes[]) {
      const m3 = computeProdSpecMetrics('3b', bHist);
      const m8 = computeProdSpecMetrics('8b', bHist);
      expect(m3.bHistBytes).toBe(bHist);
      expect(m8.bHistBytes).toBe(bHist);
      expect(m3.kvBytesPerToken).toBe(m3.kvElementsPerToken * bHist);
      expect(m8.kvBytesPerToken).toBe(m8.kvElementsPerToken * bHist);
      expect(m3.kvToLatentByteRatio).toBe((3328 * bHist) / 4);
      expect(m8.kvToLatentByteRatio).toBe((4352 * bHist) / 4);
    }
    const m3Fp64Z = computeProdSpecMetrics('3b', 2, 8);
    expect(m3Fp64Z.zBytes).toBe(8);
    expect(m3Fp64Z.kvToLatentByteRatio).toBe((3328 * 2) / 8);
    expect(m3Default.hbmPackedCfgNote.h100TransformerOverheadPct).toBe(1.8);
    expect(m3Default.hbmPackedCfgNote.h100PerNfeOverheadPct).toBe(4.2);
    expect(() => computeProdSpecMetrics('3b', 3 as SigmaKvHistBytes)).toThrow(RangeError);

    // Exact crossovers
    expect(m3Default.tCrossBackboneOnly).toBe(14_208);
    expect(m3Default.tCrossFullDenseHeadCeil).toBe(16_099);
    expect(m3Default.twoTCrossCeil).toBe(32_197);
    expect(m8Default.tCrossBackboneOnly).toBe(26_624);
    expect(m8Default.tCrossFullDenseHeadCeil).toBe(28_552);
    expect(m8Default.twoTCrossCeil).toBe(57_104);
  });

  it('proves A-67 5-mode roofline has Mode B as strict FLOPs/symbol lower floor at every T across mini & prod_65k and captures both T_cross and 2*T_cross up to T = 65,536', () => {
    const scales: readonly SigmaModelScale[] = ['3b', '8b'];
    const regimes: readonly SigmaRooflineRegime[] = ['mini', 'prod_65k'];

    for (const scale of scales) {
      for (const regime of regimes) {
        const sweep = buildRooflineSweep(scale, regime);
        expect(sweep.badge).toBe(SPEC_FORMULA_BADGE);
        expect(sweep.bothCrossoversInRange).toBe(true);
        expect(sweep.modeBStrictFloorAcrossSweep).toBe(true);
        expect(sweep.points.length).toBeGreaterThanOrEqual(12);

        for (const pt of sweep.points) {
          expect(pt.modeBIsStrictFlopFloor).toBe(true);
          expect(pt.modes.B.flopsRatioVsModeB).toBe(1.0);
          expect(pt.modes.A.flopsPerSymbol).toBeGreaterThan(pt.modes.B.flopsPerSymbol);
          expect(pt.modes.A_prime.flopsPerSymbol).toBeGreaterThan(pt.modes.B.flopsPerSymbol);
          expect(pt.modes.C.flopsPerSymbol).toBeGreaterThan(pt.modes.B.flopsPerSymbol);
          expect(pt.modes.D.flopsPerSymbol).toBeGreaterThan(pt.modes.B.flopsPerSymbol);
          // Batch-1 HBM ceiling win for Mode A' and Mode C over Mode B under default settings
          expect(pt.hbmModeAPrimeBeatsModeB).toBe(true);
          expect(pt.hbmModeCBeatsModeB).toBe(true);
        }

        if (regime === 'prod_65k') {
          expect(sweep.maxT).toBe(65_536);
          const expectedTCross = scale === '3b' ? 16_099 : 28_552;
          const expectedTwoTCross = scale === '3b' ? 32_197 : 57_104;
          expect(sweep.tCrossFullDenseHeadCeil).toBe(expectedTCross);
          expect(sweep.twoTCrossCeil).toBe(expectedTwoTCross);

          const sweptTs = new Set(sweep.points.map((p) => p.T));
          expect(sweptTs.has(65_536)).toBe(true);
          expect(sweptTs.has(expectedTCross)).toBe(true);
          expect(sweptTs.has(expectedTwoTCross)).toBe(true);
        }
      }
    }

    // Verify b_hist in {1, 2, 4} scales KV bytes strictly linearly at T = 16,384
    const rf1 = computeFiveModeRoofline({ scale: '3b', regime: 'prod_65k', T: 16_384, bHistBytes: 1 });
    const rf2 = computeFiveModeRoofline({ scale: '3b', regime: 'prod_65k', T: 16_384, bHistBytes: 2 });
    const rf4 = computeFiveModeRoofline({ scale: '3b', regime: 'prod_65k', T: 16_384, bHistBytes: 4 });
    expect(rf2.modes.B.kvBytesPerSymbol).toBe(2 * rf1.modes.B.kvBytesPerSymbol);
    expect(rf4.modes.B.kvBytesPerSymbol).toBe(4 * rf1.modes.B.kvBytesPerSymbol);

    // Even at extreme aggressive settings (M = 1, AL = L', kappa_fb = 1), Mode B stays strict FLOP floor
    for (const scale of scales) {
      for (const regime of regimes) {
        const L = regime === 'prod_65k' ? 32 : 8;
        const extreme = computeFiveModeRoofline({
          scale,
          regime,
          T: regime === 'prod_65k' ? 65_536 : 128,
          nStepsA: 1,
          mStepsAPrime: 1,
          strideS: L,
          meanAcceptAL: L,
          kappaFb: 1,
        });
        expect(extreme.modeBIsStrictFlopFloor).toBe(true);
      }
    }
  });

  it('enforces A-69 hard factual lock (ONLY Draft-Modifier preserves Mode B AR identically) and A-71 READ-ONLY · NO GRADIENTS badge', () => {
    expect(SIGMA_A69_TRAINING_FREEZE_MATRIX.badge).toBe(READ_ONLY_TRAINING_BADGE);
    expect(SIGMA_A69_TRAINING_FREEZE_MATRIX.badge).toBe('READ-ONLY · NO GRADIENTS');
    expect(SIGMA_A69_TRAINING_FREEZE_MATRIX.readOnly).toBe(true);
    expect(SIGMA_A69_TRAINING_FREEZE_MATRIX.hasGradients).toBe(false);
    expect(SIGMA_A69_TRAINING_FREEZE_MATRIX.hasOptimizerState).toBe(false);
    expect(SIGMA_A69_TRAINING_FREEZE_MATRIX.exactModeBArPreservationStageId).toBe('draft_modifier');
    expect(SIGMA_A69_TRAINING_FREEZE_MATRIX.stages).toHaveLength(5);

    const preservingStages = SIGMA_A69_TRAINING_FREEZE_MATRIX.stages
      .filter((s) => s.preservesExactModeBAr)
      .map((s) => s.id);
    expect(preservingStages).toEqual(['draft_modifier']);

    const byId = Object.fromEntries(
      SIGMA_A69_TRAINING_FREEZE_MATRIX.stages.map((s) => [s.id, s]),
    );
    expect(byId.pretraining.preservesExactModeBAr).toBe(false);
    expect(byId.sft.preservesExactModeBAr).toBe(false);
    expect(byId.phased_dmd.preservesExactModeBAr).toBe(false);
    expect(byId.draft_modifier.preservesExactModeBAr).toBe(true);
    expect(byId.acceptance_training.preservesExactModeBAr).toBe(false);

    // A-71 Acceptance Supervision Spotlight
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.badge).toBe('READ-ONLY · NO GRADIENTS');
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.readOnly).toBe(true);
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.hasGradients).toBe(false);
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.hasOptimizerState).toBe(false);
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.tauLK).toBe(3);
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.topKPerDistribution).toBe(200);
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.tvStopGradientScale).toBe(0.5);
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.lkHybridLossFormula).toMatch(/exp.*sg.*TV/);
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.lkHybridLossFormula).not.toContain('L_logit');
    for (const stage of [byId.sft, byId.phased_dmd, byId.acceptance_training]) {
      expect(stage.frozenParams.join(' ')).toMatch(/E.*schedule.*endpoints/);
      if (stage !== byId.sft) expect(stage.frozenParams.join(' ')).toContain('ar_head');
    }
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.retentionKlTotalTokens).toBe(128);
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.retentionKlDraftTokens).toBe(32);
    expect(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.retentionKlContextTokens).toBe(96);

    const w0 = evaluateA71SupervisionWindow(0, 32);
    expect(w0.badge).toBe('READ-ONLY · NO GRADIENTS');
    expect(w0.supervisedCount).toBe(1);
    expect(w0.supervisedSlotsOneBased).toEqual([1]);

    const w5 = evaluateA71SupervisionWindow(5, 32);
    expect(w5.supervisedCount).toBe(6);
    expect(w5.supervisedSlotsOneBased).toEqual([1, 2, 3, 4, 5, 6]);

    const wFull = evaluateA71SupervisionWindow(32, 32);
    expect(wFull.supervisedCount).toBe(32);
    expect(wFull.supervisedSlotsOneBased).toHaveLength(32);
  });

  it('computes isolated A-44 discrete-masked reference curve and verifies zero src/diffusion/ or sibling/DOM/Node imports across all src/sigma/*.ts', () => {
    const ref = computeIsolatedMaskedParadigmReference(8, 12, 0x0a44d15c);
    expect(ref.badge).toBe(SPEC_FORMULA_BADGE);
    expect(ref.selfContainedZeroSiblingImports).toBe(true);
    expect(ref.steps).toHaveLength(13);
    expect(ref.steps[0].maskedFraction).toBe(1.0);
    expect(ref.steps[0].slotStateLabels.every((s) => s === 'MASKED')).toBe(true);
    expect(ref.steps[12].maskedFraction).toBe(0.0);
    expect(ref.steps[12].slotStateLabels.every((s) => s === 'LOCKED')).toBe(true);

    // Permanent hard-locking monotonicity: once LOCKED, never reverts to MASKED
    for (let k = 1; k < ref.steps.length; k++) {
      expect(ref.steps[k].unmaskedCount).toBeGreaterThanOrEqual(ref.steps[k - 1].unmaskedCount);
      for (let j = 0; j < ref.blockSize; j++) {
        if (!ref.steps[k - 1].slotIsMasked[j]) {
          expect(ref.steps[k].slotIsMasked[j]).toBe(false);
          expect(ref.steps[k].slotConfidence[j]).toBe(ref.steps[k - 1].slotConfidence[j]);
        }
      }
    }

    // Static isolation scan across ALL files in src/sigma/
    const here = dirname(fileURLToPath(import.meta.url));
    const sigmaDir = resolve(here, '../src/sigma');
    const files = readdirSync(sigmaDir)
      .filter((f) => f.endsWith('.ts'))
      .sort();

    // Includes all 14 SIGMA1 files + 3 SIGMA2 files (archReadouts.ts, fixtures.ts, session.ts)
    expect(files).toContain('archReadouts.ts');
    expect(files).toContain('fixtures.ts');
    expect(files).toContain('session.ts');
    expect(files).toContain('index.ts');

    const forbiddenImportPatterns: readonly [string, RegExp][] = [
      ['sibling diffusion', /from\s+['"][^'"]*(?:\/|^)diffusion(?:\/|['"])/],
      ['sibling twotower', /from\s+['"][^'"]*(?:\/|^)twotower(?:\/|['"])/],
      ['sibling uni', /from\s+['"][^'"]*(?:\/|^)uni(?:\/|['"])/],
      ['sibling dory', /from\s+['"][^'"]*(?:\/|^)dory(?:\/|['"])/],
      ['sheetInspector', /from\s+['"][^'"]*sheetInspector(?:\.[tj]s)?['"]/],
      ['node:* built-in', /from\s+['"]node:/],
      [
        'bare Node built-in',
        /from\s+['"](?:fs|path|crypto|os|child_process|stream|url|buffer|worker_threads|http|https|net|util|events|zlib|process)['"]/,
      ],
      ['relative .js import extension', /from\s+['"]\.\/[^'"]+\.js['"]/],
    ];

    const forbiddenRuntimePatterns: readonly [string, RegExp][] = [
      ['Math.random()', /\bMath\.random\s*\(/],
      ['DOM window', /\bwindow\.[A-Za-z_$]/],
      ['DOM document', /\bdocument\.[A-Za-z_$]/],
      ['WebGL2RenderingContext', /\bWebGL2RenderingContext\b/],
      ['HTMLCanvasElement', /\bHTMLCanvasElement\b/],
    ];

    const stripTsComments = (src: string): string =>
      src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');

    for (const file of files) {
      const rawContent = readFileSync(join(sigmaDir, file), 'utf8');
      const code = stripTsComments(rawContent);
      for (const [label, pattern] of forbiddenImportPatterns) {
        expect(code, `src/sigma/${file} must not contain ${label}`).not.toMatch(pattern);
      }
      for (const [label, pattern] of forbiddenRuntimePatterns) {
        expect(code, `src/sigma/${file} must not reference ${label}`).not.toMatch(pattern);
      }
    }

    // Verify barrel re-exports all SIGMA1 + SIGMA2 symbols cleanly with zero undefined values
    const barrelEntries = Object.entries(SigmaBarrel);
    expect(barrelEntries.length).toBeGreaterThan(120);
    for (const [name, value] of barrelEntries) {
      expect(value, `Barrel export "${name}" must be defined`).toBeDefined();
    }
  });
});

// ============================================================================
// 5. SIGMA SESSION: <= 12.00 MiB RAM BUDGET, CoW FORKING, MID-SESSION GUARDS
// ============================================================================

describe('SIGMA2 SigmaSession: Memory Ceiling (<= 12.00 MiB), CoW Immutability & Mid-Session Guards', () => {
  it('stays strictly <= 12.00 MiB with co-resident C1+C2 weights + 3 worst-case diverged 8B CoW branches + bounded 24-entry KV tail rail + all 4 micro-fixtures', () => {
    const session = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '8b',
      mode: 'B',
      promptTokenIds: CANONICAL_PROMPT,
      kvCapacity: SIGMA_T_MAX_VIZ,
    });

    // Step primary 8B branch beyond 24 tokens so kvTailRail hits and enforces exact 24-entry cap
    for (let i = 0; i < 24; i++) {
      const out = session.stepModeB();
      expect(out.invariantReport.allPassed).toBe(true);
    }
    const primary = session.getActiveBranch();
    expect(primary.committedTokens.length).toBe(28);
    expect(primary.kvTailRail.length).toBe(KV_TAIL_RAIL_MAX_ENTRIES);
    expect(primary.kvTailRail.length).toBe(24);
    expect(getBranchMiniConfig(primary).numHiddenLayers).toBe(34);

    // Fork 2 additional worst-case 8B branches (total = MAX_SIGMA_BRANCHES = 3) and diverge all three
    const b1 = session.forkBranch(primary.branchId, '8B Mode A Diverged', {
      mode: 'A',
      activate: false,
    });
    const b2 = session.forkBranch(primary.branchId, '8B Mode C Diverged', {
      mode: 'C',
      activate: false,
    });
    expect(session.branches.size).toBe(MAX_SIGMA_BRANCHES);
    expect(session.branches.size).toBe(3);

    const aOut = session.stepModeA({ branchId: b1.branchId, numSteps: 4 });
    expect(aOut.invariantReport.allPassed).toBe(true);
    expect(b1.kvTailRail.length).toBe(24);

    const cOut = session.stepModeC({ branchId: b2.branchId });
    expect(cOut.invariantReport.allPassed).toBe(true);
    expect(b2.kvTailRail.length).toBe(24);

    // Also attach a Mode D result on primary branch to include full 5-mode worst-case buffers
    const dOut = session.runModeDSyncOnBranch({
      branchId: primary.branchId,
      candidateTokenIds: [70, 75, 88, 97, 101],
      kDiff: 4,
      kRec: 2,
      kappaFb: 1,
    });
    expect(dOut.cancelled).toBe(false);
    expect(dOut.invariantReport?.allPassed).toBe(true);

    // Instantiate all 4 micro-fixtures and pass them as extraBuffers into the RAM audit
    const a77Model = createA77ChainModel(W_C2.eTilde);
    const a77Rollout = rolloutA77Trajectory(a77Model, { steps: 6 });
    const a62Params = buildA62FixtureParams();
    const a62Probe = runA62Bf16TieFlipProbe(a62Params);
    const cliffOsc = runN1ToN11CliffOscilloscope();
    const a64Probe = runA64URepairProbe(W_C2.embedTokens, 'arithmetic');
    const a68Probe = runA68PackingProbe({
      de: 16,
      vocabCount: 64,
      regKind: 'ms_susreg',
      steps: 4,
      lr: 0.08,
      seed: 123,
    });
    const a10Fixture = buildA10LargeVocabFixture();
    const a10Diag = runA10LargeVocabDiagnostic(a10Fixture);

    // Include the 4 Hybrid C+ RG32F atlas CPU mirrors (384 KiB = 393,216 B, Audit §10.4) alongside all 4 micro-fixtures
    const atlasCpuMirrors = [
      new Float32Array(128 * 128 * 2),
      new Float32Array(128 * 128 * 2),
      new Float32Array(128 * 64 * 2),
      new Float32Array(128 * 64 * 2),
    ];

    const allMicroFixtures = {
      a77Model,
      a77Rollout,
      a62Params,
      a62Probe,
      cliffOsc,
      a64Probe,
      a68Probe,
      a10Fixture,
      a10Diag,
      atlasCpuMirrors,
    };

    const audit = auditSigmaSessionMemory(session, allMicroFixtures);
    const ceiling = 12 * 1024 * 1024;
    expect(audit.ceilingBytes).toBe(SIGMA_SESSION_RAM_CEILING_BYTES);
    expect(audit.ceilingBytes).toBe(ceiling);
    expect(audit.weightsBytes).toBeGreaterThan(0);
    expect(audit.kvAndBranchesBytes).toBeGreaterThan(0);
    expect(audit.extraBytes).toBeGreaterThan(0);
    expect(audit.totalBytes).toBe(
      audit.weightsBytes + audit.kvAndBranchesBytes + audit.extraBytes,
    );
    expect(audit.totalBytes).toBeLessThanOrEqual(ceiling);
    expect(audit.totalMiB).toBeLessThanOrEqual(12.0);
    expect(audit.within12MiBCeiling).toBe(true);

    // Deduplication check: passing the same micro-fixtures twice does not inflate totalBytes
    const dupAudit = session.auditMemory([allMicroFixtures, allMicroFixtures, session.weights]);
    expect(dupAudit.totalBytes).toBe(audit.totalBytes);
    expect(dupAudit.uniqueBuffers).toBe(audit.uniqueBuffers);
  });

  it('preserves parent branch KV slabs bit-for-bit when stepping CoW forked branches and enforces MAX_SIGMA_BRANCHES = 3', () => {
    const session = new SigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: CANONICAL_PROMPT,
    });

    const parent = session.getActiveBranch();
    session.stepModeB({ branchId: parent.branchId });
    session.stepModeA({ branchId: parent.branchId, numSteps: 2 });

    const parentKvSnap = snapshotKvSlabBits(parent.kvCache);
    const parentCommittedSnap = [...parent.committedTokens];
    const parentTailSnap = parent.kvTailRail.map((e) => ({ ...e }));
    const parentStepSnap = parent.stepIndex;
    const parentWindowSnap = parent.windowIndex;

    // Fork child 1 and step aggressively in Mode B, Mode A, Mode A', and Mode C
    const child1 = session.forkBranch(parent.branchId, 'Fork 1');
    session.stepModeB({ branchId: child1.branchId });
    session.stepModeA({ branchId: child1.branchId, numSteps: 2 });
    session.stepModeAPrime({ branchId: child1.branchId, numPhases: 2 });
    session.stepModeC({ branchId: child1.branchId });

    // Parent KV slab across all 26 layers MUST remain 100% bit-for-bit identical!
    assertKvSlabBitIdentical(parent.kvCache, parentKvSnap, 'Parent after child1 steps');
    expect(parent.committedTokens).toEqual(parentCommittedSnap);
    expect(parent.kvTailRail).toEqual(parentTailSnap);
    expect(parent.stepIndex).toBe(parentStepSnap);
    expect(parent.windowIndex).toBe(parentWindowSnap);
    expect(child1.kvCache.materializedLen).toBeGreaterThan(parent.kvCache.materializedLen);

    // Fork child 2 -> now at capacity (3 / 3)
    const child2 = session.forkBranch(parent.branchId, 'Fork 2');
    expect(session.branches.size).toBe(3);

    // 4th branch without replaceOldestDerived throws SigmaBranchCapacityError
    expect(() => session.forkBranch(parent.branchId, 'Overflow Fork')).toThrow(
      SigmaBranchCapacityError,
    );

    // 4th branch WITH replaceOldestDerived: true evicts oldest non-primary derived branch (child1)
    const child3 = session.forkBranch(parent.branchId, 'Replacement Fork', {
      replaceOldestDerived: true,
    });
    expect(session.branches.size).toBe(3);
    expect(session.getBranch(child1.branchId)).toBeUndefined();
    expect(session.getBranch(child2.branchId)).toBeDefined();
    expect(session.getBranch(child3.branchId)).toBeDefined();

    // Evicting explicitly frees slots, while evicting final remaining branch throws
    expect(session.evictBranch(child2.branchId)).toBe(true);
    expect(session.evictBranch(child3.branchId)).toBe(true);
    expect(session.branches.size).toBe(1);
    expect(() => session.evictBranch(parent.branchId)).toThrow(RangeError);
  });

  it('enforces Mid-Session Immutability Guard across all 5 config axes and resolves cleanly via cow_fork, clean_reset, and deterministic_replay', () => {
    const session = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: CANONICAL_PROMPT,
    });

    const main = session.getActiveBranch();
    session.stepModeA({ branchId: main.branchId, numSteps: 2 });
    const mainSnap = snapshotKvSlabBits(main.kvCache);

    // All 5 guarded switches MUST throw SigmaMidSessionMutationError when resolution is omitted
    const guardedSwitches = [
      { label: '3b -> 8b scale switch', change: { modelScale: '8b' as const } },
      { label: 'mode switch A -> B', change: { mode: 'B' as const } },
      { label: 'Op-LogitPost toggle', change: { disableOutputPrior: true } },
      { label: 'Mode C III-A -> III-B switch', change: { modeCSchedule: 'III-B' as const } },
      {
        label: 'ExactMiniature -> AnalyticPosterior switch',
        change: { trajectorySource: 'AnalyticPosterior' as const },
      },
    ];

    for (const { label, change } of guardedSwitches) {
      let caught: unknown = null;
      try {
        session.requestConfigSwitch(change);
      } catch (err) {
        caught = err;
      }
      expect(caught, `${label} must throw SigmaMidSessionMutationError`).toBeInstanceOf(
        SigmaMidSessionMutationError,
      );
      const mutErr = caught as SigmaMidSessionMutationError;
      expect(mutErr.branchId).toBe(main.branchId);
      expect(mutErr.kvMaterializedLen).toBe(mainSnap.materializedLen);
      expect(mutErr.allowedResolutions).toEqual([
        'cow_fork',
        'clean_reset',
        'deterministic_replay',
      ]);
      // Parent branch remains completely unmutated after blocked switch
      assertKvSlabBitIdentical(main.kvCache, mainSnap, `After blocked ${label}`);
    }

    // Resolution 1: 'cow_fork' creates a new 8B branch cleanly while preserving main 3B KV slab bit-for-bit
    const forked8b = session.requestConfigSwitch(
      { modelScale: '8b', disableOutputPrior: true },
      'cow_fork',
      { branchId: main.branchId, forkLabel: '8B Forked NoPrior', activate: true },
    );
    expect(forked8b.branchId).not.toBe(main.branchId);
    expect(forked8b.modelScale).toBe('8b');
    expect(forked8b.policy.disableOutputPrior).toBe(true);
    expect(forked8b.kvCache.numLayers).toBe(34);
    expect(forked8b.kvCache.materializedLen).toBe(CANONICAL_PROMPT.length);
    expect(forked8b.lastInvariantReport?.allPassed).toBe(true);
    assertKvSlabBitIdentical(main.kvCache, mainSnap, 'Parent after cow_fork 3b -> 8b');

    // Verify 8b -> 3b symmetry also throws without resolution on populated 8B branch!
    expect(() =>
      session.requestConfigSwitch({ modelScale: '3b' }, undefined, { branchId: forked8b.branchId }),
    ).toThrow(SigmaMidSessionMutationError);

    // Resolution 2: 'clean_reset' resets forked8b cleanly back to 3B prompt under AnalyticPosterior
    const resetBranch = session.requestConfigSwitch(
      { modelScale: '3b', mode: 'C', modeCSchedule: 'III-B', trajectorySource: 'AnalyticPosterior' },
      'clean_reset',
      { branchId: forked8b.branchId },
    );
    expect(resetBranch.branchId).toBe(forked8b.branchId);
    expect(resetBranch.modelScale).toBe('3b');
    expect(resetBranch.mode).toBe('C');
    expect(resetBranch.policy.modeCSchedule).toBe('III-B');
    expect(resetBranch.trajectorySource).toBe('AnalyticPosterior');
    expect(resetBranch.kvCache.numLayers).toBe(26);
    expect(resetBranch.kvCache.materializedLen).toBe(CANONICAL_PROMPT.length);
    expect(resetBranch.lastInvariantReport?.allPassed).toBe(true);
    assertKvSlabBitIdentical(main.kvCache, mainSnap, 'Sibling main after clean_reset on fork');

    // Resolution 3: 'deterministic_replay' replays recorded Mode A step under toggled Op-LogitPost & 8B scale
    const replayFork = session.forkBranch(main.branchId, 'Replay Target', { activate: true });
    const replayed = session.requestConfigSwitch(
      { modelScale: '8b', disableOutputPrior: true },
      'deterministic_replay',
      { branchId: replayFork.branchId },
    );
    expect(replayed.modelScale).toBe('8b');
    expect(replayed.policy.disableOutputPrior).toBe(true);
    expect(replayed.kvCache.numLayers).toBe(34);
    // Replayed the 1 recorded Mode A window (prompt 4 + 8 committed = 12)
    expect(replayed.kvCache.materializedLen).toBe(CANONICAL_PROMPT.length + W_C2.config.blockSize);
    expect(replayed.lastInvariantReport?.allPassed).toBe(true);
    // Sibling main branch remained 100% untouched bit-for-bit!
    assertKvSlabBitIdentical(main.kvCache, mainSnap, 'Sibling main after deterministic_replay');

    // Also verify deterministic_replay switching Mode C III-A -> III-B replays Mode C round cleanly
    const modeCSession = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'C',
      promptTokenIds: CANONICAL_PROMPT,
    });
    const mcRound1 = modeCSession.stepModeC();
    expect(mcRound1.round.schedule).toBe('III-A');
    const mcReplayed = modeCSession.requestConfigSwitch(
      { modeCSchedule: 'III-B' },
      'deterministic_replay',
    );
    expect(mcReplayed.policy.modeCSchedule).toBe('III-B');
    expect(mcReplayed.lastModeCRound?.schedule).toBe('III-B');
    expect(mcReplayed.lastInvariantReport?.allPassed).toBe(true);

    // Unpopulated empty branch allows in-place config switch without explicit resolution
    const emptySession = createSigmaSession({ weights: CO_RESIDENT, modelScale: '3b', mode: 'A' });
    const switchedEmpty = emptySession.requestConfigSwitch({
      modelScale: '8b',
      mode: 'B',
      disableOutputPrior: true,
    });
    expect(switchedEmpty.modelScale).toBe('8b');
    expect(switchedEmpty.mode).toBe('B');
    expect(switchedEmpty.policy.disableOutputPrior).toBe(true);
    expect(switchedEmpty.kvCache.numLayers).toBe(34);
  });

  it('supports cooperative Mode D cancellation via monotonic requestGenId with zero stale branch writes', async () => {
    const session = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: CANONICAL_PROMPT,
    });
    const branch = session.getActiveBranch();
    const prevMode = branch.mode;
    const prevStepIndex = branch.stepIndex;
    const kvSnap = snapshotKvSlabBits(branch.kvCache);

    const token = session.createCancellationToken();
    const genBefore = session.currentRequestGenId();
    expect(token.requestGenId).toBe(genBefore);

    let progressEvents = 0;
    const out = await session.runModeDCooperativeOnBranch({
      branchId: branch.branchId,
      candidateTokenIds: [70, 75, 88, 97, 101],
      kDiff: 12,
      kRec: 2,
      kappaFb: 1,
      sliceBudgetMs: 0,
      yieldTurn: () => Promise.resolve(),
      cancellation: token,
      onProgress: () => {
        progressEvents += 1;
        if (progressEvents === 1) {
          const nextGen = session.cancelActiveRequests();
          expect(nextGen).toBeGreaterThan(genBefore);
        }
      },
    });

    expect(out.cancelled).toBe(true);
    expect(out.invariantReport).toBeNull();
    // Zero stale writes to branch state, replayLog, or KV cache
    expect(branch.mode).toBe(prevMode);
    expect(branch.stepIndex).toBe(prevStepIndex);
    expect(branch.lastModeDResult).toBeUndefined();
    expect(branch.replayLog).toHaveLength(0);
    assertKvSlabBitIdentical(branch.kvCache, kvSnap, 'Branch after cancelled cooperative Mode D');

    // Completed cooperative Mode D appends to replayLog so deterministic_replay reproduces it cleanly
    const completed = await session.runModeDCooperativeOnBranch({
      branchId: branch.branchId,
      candidateTokenIds: [70, 75, 88, 97, 101],
      kDiff: 4,
      kRec: 2,
      kappaFb: 1,
      sliceBudgetMs: 8,
      yieldTurn: () => Promise.resolve(),
    });
    expect(completed.cancelled).toBe(false);
    expect(completed.invariantReport?.allPassed).toBe(true);
    expect(branch.replayLog).toHaveLength(1);
    expect(branch.replayLog[0].kind).toBe('modeD');

    const replayedD = session.requestConfigSwitch(
      { modelScale: '8b', disableOutputPrior: true },
      'deterministic_replay',
      { branchId: branch.branchId },
    );
    expect(replayedD.modelScale).toBe('8b');
    expect(replayedD.lastModeDResult).toBeDefined();
    expect(replayedD.lastModeDResult?.scale).toBe('8b');
    expect(replayedD.replayLog).toHaveLength(1);
    expect(replayedD.lastInvariantReport?.allPassed).toBe(true);
  });

  it('guards 0-token prompt branches with deferred Mode A commits against unguarded requestConfigSwitch', () => {
    const session = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'A',
    });
    const branch = session.getActiveBranch();
    const deferred = session.stepModeA({
      branchId: branch.branchId,
      numSteps: 2,
      deferCommitToNextM4: true,
    });
    expect(deferred.invariantReport.allPassed).toBe(true);
    expect(branch.kvCache.materializedLen).toBe(0);
    expect(branch.kvCache.committedLen).toBe(branch.committedTokens.length);
    expect(branch.committedTokens.length).toBeGreaterThan(0);
    expect(branch.pendingCleanTokenIds.length).toBe(branch.committedTokens.length);

    let caught: unknown = null;
    try {
      session.requestConfigSwitch({ modelScale: '8b' }, undefined, { branchId: branch.branchId });
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(SigmaMidSessionMutationError);
    expect((caught as SigmaMidSessionMutationError).committedLen).toBe(branch.committedTokens.length);

    // Explicit deterministic_replay and clean_reset resolve the deferred-commit branch cleanly
    const replayed = session.requestConfigSwitch({ modelScale: '8b' }, 'deterministic_replay', {
      branchId: branch.branchId,
    });
    expect(replayed.modelScale).toBe('8b');
    expect(replayed.kvCache.numLayers).toBe(34);
    expect(replayed.committedTokens.length).toBeGreaterThan(0);
    expect(replayed.lastInvariantReport?.allPassed).toBe(true);

    const reset = session.requestConfigSwitch({ modelScale: '3b' }, 'clean_reset', {
      branchId: branch.branchId,
    });
    expect(reset.modelScale).toBe('3b');
    expect(reset.kvCache.numLayers).toBe(26);
    expect(reset.committedTokens).toHaveLength(0);
    expect(reset.pendingCleanTokenIds).toHaveLength(0);
    expect(reset.lastInvariantReport?.allPassed).toBe(true);
  });

  it('flushes pending Mode C bonus token to KV before stepModeB with an explicit tokenId so committedTokens and KV slots stay strictly aligned', () => {
    const session = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'C',
      promptTokenIds: CANONICAL_PROMPT,
    });
    const branch = session.getActiveBranch();

    // Schedule III-A ends with k_pend = 1 (bonus token committed logically, unmaterialized in KV)
    const mcOut = session.stepModeC({ branchId: branch.branchId, schedule: 'III-A' });
    expect(mcOut.round.kPendOut).toBe(1);
    expect(branch.pendingBonusTokenId).not.toBeNull();
    const pendingBonusTok = branch.pendingBonusTokenId as number;
    const matBefore = branch.kvCache.materializedLen;
    expect(branch.committedTokens.length).toBe(matBefore + 1);
    expect(branch.committedTokens[matBefore]).toBe(pendingBonusTok);

    const explicitTokenId = 42;
    const mbOut = session.stepModeB({ branchId: branch.branchId, tokenId: explicitTokenId });
    expect(mbOut.invariantReport.allPassed).toBe(true);
    expect(branch.pendingBonusTokenId).toBeNull();
    expect(branch.kvCache.materializedLen).toBe(matBefore + 2);
    expect(branch.kvCache.committedLen).toBe(matBefore + 2);
    expect(branch.committedTokens.length).toBe(matBefore + 2);
    expect(mbOut.step.positionId).toBe(matBefore + 1);

    // Every materialized KV slot must match committedTokens 1-to-1
    for (let slot = 0; slot < branch.kvCache.materializedLen; slot++) {
      expect(branch.kvCache.tokenIds[slot]).toBe(branch.committedTokens[slot]);
    }
    expect(branch.committedTokens[matBefore]).toBe(pendingBonusTok);
    expect(branch.committedTokens[matBefore + 1]).toBe(explicitTokenId);

    // kvTailRail must have no duplicate slot indices and both bonus + explicit token must be materialized
    const seenSlots = new Set<number>();
    for (const entry of branch.kvTailRail) {
      expect(seenSlots.has(entry.slotIndex)).toBe(false);
      seenSlots.add(entry.slotIndex);
      expect(entry.materialized).toBe(true);
      expect(entry.kPend).toBe(0);
    }
    const bonusRailEntry = branch.kvTailRail.find((e) => e.slotIndex === matBefore);
    const explicitRailEntry = branch.kvTailRail.find((e) => e.slotIndex === matBefore + 1);
    expect(bonusRailEntry?.tokenId).toBe(pendingBonusTok);
    expect(bonusRailEntry?.origin).toBe('modeC_bonus_materialized');
    expect(explicitRailEntry?.tokenId).toBe(explicitTokenId);
    expect(explicitRailEntry?.origin).toBe('modeB_ar');
  });
});

// ============================================================================
// 6. ALL 6 ICONIC CRIMSON FAULT LAB BOUNDARY BREAKERS + HEALTHY ORACLE
// ============================================================================

describe('SIGMA2 Fault Lab: All 6 Boundary Breakers vs. Healthy Oracle & assertSpecInvariants()', () => {
  it('runs every single one of the 6 iconic Fault Lab breakers via auto-fork, leaving Healthy source untouched, triggering expected invariant violation(s), while Healthy Oracle passes all 6/6', () => {
    expect(SIGMA_FAULT_BREAKER_LIST).toHaveLength(6);

    const session = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: CANONICAL_PROMPT,
    });
    const sourceBranch = session.getActiveBranch();
    session.stepModeB({ branchId: sourceBranch.branchId });

    const sourceKvSnap = snapshotKvSlabBits(sourceBranch.kvCache);
    const sourceCommittedSnap = [...sourceBranch.committedTokens];
    const sourceTailSnap = sourceBranch.kvTailRail.map((e) => ({ ...e }));
    const sourceBranchCount = session.branches.size;

    const expectedMapping: Readonly<Record<SigmaFaultBreakerId, readonly string[]>> = {
      steered_feedback_leak: ['unsteered_self_conditioning'],
      post_expectation_unit_norm: ['sphere_and_ball_bounds'],
      m3_prefix_leak_to_u: ['mask_pair_parity'],
      mode_c_kv_over_retain: ['kv_immutability_and_bounds'],
      premature_layer_prune: ['kv_immutability_and_bounds'],
      stream2_kv_writeback_leak: ['kv_immutability_and_bounds'],
    };

    for (const spec of SIGMA_FAULT_BREAKER_LIST) {
      const faultId = spec.id;
      const result = runFaultBreakerComparison(session, faultId);

      // 1. Auto-forked isolated branches, leaving user's Healthy source 100% bit-for-bit untouched
      expect(result.faultId).toBe(faultId);
      expect(result.sourceBranchId).toBe(sourceBranch.branchId);
      expect(result.sourceBranchUnmutated).toBe(true);
      expect(result.oracleBranch.branchId).not.toBe(sourceBranch.branchId);
      expect(result.faultBranch.branchId).not.toBe(sourceBranch.branchId);
      expect(result.oracleBranch.isFaultBranch).toBe(false);
      expect(result.faultBranch.isFaultBranch).toBe(true);
      expect(result.faultBranch.activeFaultId).toBe(faultId);
      expect(session.branches.size).toBe(sourceBranchCount);
      assertKvSlabBitIdentical(sourceBranch.kvCache, sourceKvSnap, `Source branch after ${faultId}`);
      expect(sourceBranch.committedTokens).toEqual(sourceCommittedSnap);
      expect(sourceBranch.kvTailRail).toEqual(sourceTailSnap);

      // 2. Strictly non-zero finite divergence from Healthy Oracle
      expect(Number.isFinite(result.deltaMagnitude), `${faultId} delta finite`).toBe(true);
      expect(result.deltaMagnitude, `${faultId} delta > 0`).toBeGreaterThan(0);

      // 3. Healthy Oracle passes ALL 6/6 wire invariants!
      expect(result.oracleInvariantReport.allPassed, `${faultId} oracle allPassed`).toBe(true);
      expect(result.oracleInvariantReport.passCount, `${faultId} oracle passCount`).toBe(6);
      expect(result.oracleInvariantReport.totalCount).toBe(6);
      expect(result.oracleInvariantReport.failedIds).toEqual([]);

      // 4. Fault branch fails assertSpecInvariants() on EVERY expected invariant!
      expect(result.invariantReport.allPassed, `${faultId} fault must fail`).toBe(false);
      expect(result.violatedInvariants.length).toBeGreaterThanOrEqual(1);
      for (const expectedInv of expectedMapping[faultId]) {
        expect(
          result.violatedInvariants,
          `${faultId} must trigger ${expectedInv}`,
        ).toContain(expectedInv);
      }
      for (const specInv of spec.expectedViolatedInvariants) {
        expect(result.violatedInvariants).toContain(specInv);
      }

      // 5. Mechanism-specific quantitative assertions
      if (faultId === 'm3_prefix_leak_to_u') {
        const T = result.oracleSnapshot.metrics.prefixLenT;
        const lPrime = result.oracleSnapshot.metrics.blockSize;
        expect(result.faultSnapshot.metrics.extraPrefixPairs).toBe(lPrime * T);
        expect(result.oracleSnapshot.metrics.preservesSinglePrefixRead).toBe(1);
        expect(result.faultSnapshot.metrics.preservesSinglePrefixRead).toBe(0);
      } else if (faultId === 'mode_c_kv_over_retain') {
        expect(result.faultSnapshot.metrics.kvLenDelta).toBe(1);
        expect(result.faultSnapshot.kvMaterializedLen).toBe(
          result.oracleSnapshot.kvMaterializedLen + 1,
        );
      } else if (faultId === 'premature_layer_prune') {
        // Lawful Layer-N_L prune has exact 0.000000 delta; premature Layer-(N_L - 1) corrupts!
        expect(result.oracleSnapshot.metrics.noisyLogitDeltaVsUnpruned).toBe(0.0);
        expect(result.oracleSnapshot.metrics.layerNLKvDeltaVsUnpruned).toBe(0.0);
        expect(result.faultSnapshot.metrics.faultNoisyLogitDeltaMax).toBeGreaterThan(0.0);
        expect(result.faultSnapshot.metrics.faultLayerNLKvDeltaMax).toBeGreaterThan(0.0);
      } else if (faultId === 'stream2_kv_writeback_leak') {
        expect(result.oracleSnapshot.metrics.stream2WritebackSlots).toBe(0);
        expect(result.faultSnapshot.metrics.stream2WritebackSlots).toBe(W_C1.config.blockSize);
        expect(result.faultSnapshot.metrics.arLogitCorruptionMax).toBeGreaterThan(0.0);
      } else if (faultId === 'post_expectation_unit_norm') {
        expect(result.oracleSnapshot.metrics.meanExpectedEmbedNorm).toBeLessThan(0.99);
        expect(result.faultSnapshot.metrics.meanExpectedEmbedNorm).toBeCloseTo(1.0, 5);
      } else if (faultId === 'steered_feedback_leak') {
        expect(result.faultSnapshot.metrics.feedbackLeakMaxAbs).toBeGreaterThan(1e-3);
      }
    }

    // Verify optional persistFaultBranch attaches without exceeding MAX_SIGMA_BRANCHES = 3
    const persisted = session.runFaultBreakerComparison('m3_prefix_leak_to_u', {
      persistFaultBranch: true,
    });
    expect(session.branches.size).toBe(2);
    expect(session.getBranch(persisted.faultBranch.branchId)?.isFaultBranch).toBe(true);

    // Cross-check on 8B scale (34L) that Healthy Oracle passes 6/6 and Fault Breaker fails cleanly
    const session8b = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '8b',
      mode: 'A',
      promptTokenIds: CANONICAL_PROMPT,
    });
    const res8b = session8b.runFaultBreakerComparison('premature_layer_prune');
    expect(res8b.oracleInvariantReport.allPassed).toBe(true);
    expect(res8b.invariantReport.allPassed).toBe(false);
    expect(res8b.violatedInvariants).toContain('kv_immutability_and_bounds');
    expect(res8b.oracleSnapshot.metrics.prunedLayerIndex).toBe(34);
    expect(res8b.faultSnapshot.metrics.prunedLayerIndex).toBe(33);

    // Verify assertSpecInvariants directly on healthy branch passes 6/6
    const directAudit = assertSpecInvariants(sourceBranch, W_C1);
    expect(directAudit.allPassed).toBe(true);
    expect(directAudit.passCount).toBe(6);
  });

  it('handles sequential persistFaultBranch switches while viewing an active fault branch without dangling activeBranchId or cloning a fault branch as Healthy Oracle', () => {
    const session = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: CANONICAL_PROMPT,
    });
    const primary = session.getActiveBranch();
    session.stepModeB({ branchId: primary.branchId });
    const primaryKvSnap = snapshotKvSlabBits(primary.kvCache);

    // 1. Persist first fault breaker (mutates faultBranch KV via Stream-2 writeback leak) and activate it
    const f1 = session.runFaultBreakerComparison('stream2_kv_writeback_leak', {
      persistFaultBranch: true,
    });
    expect(f1.oracleInvariantReport.allPassed).toBe(true);
    expect(f1.violatedInvariants).toEqual(['kv_immutability_and_bounds']);
    session.setActiveBranch(f1.faultBranch.branchId);
    expect(session.getActiveBranch().branchId).toBe(f1.faultBranch.branchId);

    // 2. Switch directly to a second persisted fault breaker while viewing f1 (sourceBranchId omitted)
    const f2 = session.runFaultBreakerComparison('m3_prefix_leak_to_u', {
      persistFaultBranch: true,
    });
    expect(f2.sourceBranchId).toBe(session.primaryBranchId);
    expect(f2.oracleBranch.isFaultBranch).toBe(false);
    expect(f2.oracleInvariantReport.allPassed).toBe(true);
    expect(f2.oracleInvariantReport.failedIds).toEqual([]);
    expect(f2.invariantReport.allPassed).toBe(false);
    expect(f2.violatedInvariants).toEqual(['mask_pair_parity']);
    expect(f2.violatedInvariants).not.toContain('kv_immutability_and_bounds');
    // activeBranchId MUST NOT dangle; follows the newly attached fault branch cleanly
    expect(session.getBranch(f1.faultBranch.branchId)).toBeUndefined();
    expect(session.activeBranchId).toBe(f2.faultBranch.branchId);
    expect(session.getActiveBranch()).toBe(f2.faultBranch);
    expect(session.branches.size).toBe(2);

    // 3. Switch to a third persisted fault breaker with explicit primaryBranchId while viewing f2
    const f3 = session.runFaultBreakerComparison('post_expectation_unit_norm', {
      sourceBranchId: session.primaryBranchId,
      persistFaultBranch: true,
    });
    expect(f3.sourceBranchId).toBe(session.primaryBranchId);
    expect(f3.oracleInvariantReport.allPassed).toBe(true);
    expect(f3.violatedInvariants).toEqual(['sphere_and_ball_bounds']);
    expect(session.getBranch(f2.faultBranch.branchId)).toBeUndefined();
    expect(session.getActiveBranch()).toBe(f3.faultBranch);

    // 4. Explicit fault sourceBranchId MUST be rejected rather than cloned as Healthy Oracle
    expect(() =>
      session.runFaultBreakerComparison('m3_prefix_leak_to_u', {
        sourceBranchId: f3.faultBranch.branchId,
      }),
    ).toThrow(RangeError);

    // 5. Healthy derived parent resolution (8B) and fallback to primaryBranchId if derived parent is evicted
    const derived8b = session.forkBranch(primary.branchId, 'Derived 8B Healthy', {
      modelScale: '8b',
      activate: true,
    });
    const fDerived1 = session.runFaultBreakerComparison('stream2_kv_writeback_leak', {
      persistFaultBranch: true,
    });
    expect(fDerived1.sourceBranchId).toBe(derived8b.branchId);
    expect(fDerived1.oracleBranch.modelScale).toBe('8b');
    session.setActiveBranch(fDerived1.faultBranch.branchId);

    const fDerived2 = session.runFaultBreakerComparison('m3_prefix_leak_to_u', {
      persistFaultBranch: true,
    });
    expect(fDerived2.sourceBranchId).toBe(derived8b.branchId);
    expect(fDerived2.oracleBranch.modelScale).toBe('8b');
    expect(fDerived2.oracleInvariantReport.allPassed).toBe(true);
    expect(fDerived2.violatedInvariants).toEqual(['mask_pair_parity']);
    expect(session.getActiveBranch()).toBe(fDerived2.faultBranch);

    // Evict derived8b while viewing fDerived2; next switch must fall back cleanly to primaryBranchId (3B)
    expect(session.evictBranch(derived8b.branchId)).toBe(true);
    expect(session.getActiveBranch()).toBe(fDerived2.faultBranch);
    const fFallback = session.runFaultBreakerComparison('steered_feedback_leak', {
      persistFaultBranch: true,
    });
    expect(fFallback.sourceBranchId).toBe(session.primaryBranchId);
    expect(fFallback.oracleBranch.modelScale).toBe('3b');
    expect(fFallback.oracleInvariantReport.allPassed).toBe(true);
    expect(fFallback.violatedInvariants).toEqual(['unsteered_self_conditioning']);
    expect(session.getActiveBranch()).toBe(fFallback.faultBranch);

    // Primary healthy branch KV slab remained 100% bit-for-bit untouched across every switch
    assertKvSlabBitIdentical(primary.kvCache, primaryKvSnap, 'Primary after sequential Fault Lab switches');
  });
});

// ============================================================================
// 7. CLEAN USER-FACING UI STRING AUDIT (fixtures.ts, archReadouts.ts, session.ts)
// ============================================================================

describe('SIGMA2 Clean User-Facing UI String Check (Zero Infinity / ∞ / NaN / undefined)', () => {
  it('verifies every label, badge, summary, error, and readout string across fixtures, archReadouts, and session is clean', () => {
    const collected: Array<{ readonly path: string; readonly value: string }> = [];

    // 1. Micro-fixtures strings
    const a77Model = createA77ChainModel(W_C1.eTilde);
    const rng = createSigmaPrng(0x9999);
    const zT = rng.fillGaussianF64(new Float64Array(a77Model.blockSize * a77Model.latentDim), 1.0);
    const a77Post = evaluateA77Posterior(a77Model, zT, -0.5);
    const a77Rollout = rolloutA77Trajectory(a77Model, { steps: 4 });
    const a77ZeroSc = verifyA77MarkovZeroScTheorem(
      a77Model,
      zT,
      -0.5,
      new Float32Array(zT.length),
      new Float32Array(zT.length).fill(1.0),
    );
    const a62Probe = runA62Bf16TieFlipProbe();
    const cliffs = runN1ToN11CliffOscilloscope();
    const a64Arith = runA64URepairProbe(W_C1.embedTokens, 'arithmetic');
    const a64Sph = runA64URepairProbe(W_C1.embedTokens, 'spherical');
    const a68 = runA68PackingProbe({
      de: 4,
      vocabCount: 16,
      regKind: 'ms_susreg',
      steps: 2,
      lr: 0.05,
      seed: 1,
    });
    const a10 = runA10LargeVocabDiagnostic();

    collectStringsRecursive(
      {
        A77_QUARANTINE_BADGE,
        LAWFUL_PROBE_BADGE,
        LAWFUL_PROBE_CATEGORY,
        a77Model,
        a77Post,
        a77Rollout,
        a77ZeroSc,
        a62Probe,
        cliffs,
        a64Arith,
        a64Sph,
        a68,
        a10,
      },
      'fixtures',
      collected,
    );

    // 2. archReadouts strings
    const prod3b = computeProdSpecMetrics('3b');
    const prod8b = computeProdSpecMetrics('8b');
    const rf3b = computeFiveModeRoofline({ scale: '3b', regime: 'prod_65k', T: 16_384 });
    const rf8b = computeFiveModeRoofline({ scale: '8b', regime: 'mini', T: 64 });
    const a71Win = evaluateA71SupervisionWindow(4, 32);
    const maskedRef = computeIsolatedMaskedParadigmReference(8, 6);

    collectStringsRecursive(
      {
        SPEC_FORMULA_BADGE,
        READ_ONLY_TRAINING_BADGE,
        prod3b,
        prod8b,
        rf3b,
        rf8b,
        SIGMA_A69_TRAINING_FREEZE_MATRIX,
        SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD,
        a71Win,
        maskedRef,
      },
      'archReadouts',
      collected,
    );

    // 3. session strings (healthy traces, invariant reports, all 6 fault breakers, custom errors)
    const session = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: CANONICAL_PROMPT,
    });
    session.stepModeA({ numSteps: 2 });
    session.stepModeB();
    session.stepModeC();

    const activeBranch: SigmaBranchState = session.getActiveBranch();
    const healthyAudit = session.auditBranchInvariants();
    const faultResults = SIGMA_FAULT_BREAKER_LIST.map((b) =>
      session.runFaultBreakerComparison(b.id),
    );
    const mutErr = new SigmaMidSessionMutationError({
      branchId: activeBranch.branchId,
      kvMaterializedLen: activeBranch.kvCache.materializedLen,
      committedLen: activeBranch.kvCache.committedLen,
      attemptedChange: { modelScale: '8b' },
    });
    const capErr = new SigmaBranchCapacityError(3, 3);

    collectStringsRecursive(
      {
        SIGMA_FAULT_BREAKERS,
        branchLabel: activeBranch.label,
        tailRail: activeBranch.kvTailRail,
        healthyAudit,
        faultResults: faultResults.map((r) => ({
          breaker: r.breaker,
          oracleSnapshot: r.oracleSnapshot,
          faultSnapshot: r.faultSnapshot,
          oracleInvariantReport: r.oracleInvariantReport,
          invariantReport: r.invariantReport,
        })),
        mutErrMessage: mutErr.message,
        capErrMessage: capErr.message,
      },
      'session',
      collected,
    );

    expect(collected.length).toBeGreaterThan(200);
    for (const item of collected) {
      assertCleanUserFacingString(item.value, item.path);
    }

    // 4. Static string-literal audit across fixtures.ts, archReadouts.ts, and session.ts
    // (excluding runtime JS `typeof ... !== 'undefined'` checks and source comments)
    const here = dirname(fileURLToPath(import.meta.url));
    const sigmaDir = resolve(here, '../src/sigma');
    const stripComments = (src: string): string =>
      src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');

    for (const file of ['fixtures.ts', 'archReadouts.ts', 'session.ts']) {
      const code = stripComments(readFileSync(join(sigmaDir, file), 'utf8'));
      const stringLiteralRegex = /(['"`])((?:\\.|(?!\1)[^\\])*)\1/g;
      let match: RegExpExecArray | null = stringLiteralRegex.exec(code);
      while (match !== null) {
        const literal = match[2];
        const matchStart = match.index;
        const prefix = code.slice(Math.max(0, matchStart - 40), matchStart);
        const isTypeofUndefinedGuard = literal === 'undefined' && /typeof\s+[^'"]+$/.test(prefix);
        if (!isTypeofUndefinedGuard) {
          assertCleanUserFacingString(literal, `src/sigma/${file} literal`);
        }
        match = stringLiteralRegex.exec(code);
      }
    }
  });
});

describe('Atomic session publication', () => {
  const promptTokenIds = [10,11,12,13];
  const snapshot = (s: ReturnType<typeof createSigmaSession>) => JSON.stringify(s.getActiveBranch());
  for (const modelScale of ['3b','8b'] as const) {
    it(modelScale + ' admits exact logical capacity, rejects ownership injection and retries once', () => {
      const s = createSigmaSession({ promptTokenIds, modelScale, kvCapacity: 13 });
      s.stepModeA({ numSteps: 1, deferCommitToNextM4: true });
      const before = snapshot(s);
      expect(() => s.stepModeB({ targetTokenId: -1 })).toThrow();
      expect(snapshot(s)).toBe(before);
      for (const bad of [
        () => s.stepModeA({ initialZ: new Float64Array(1) }),
        () => s.stepModeAPrime({ stepNoises: [new Float64Array(1)] }),
        () => s.stepModeA({ pendingCleanTokenIds: [] } as never),
        () => s.stepModeC({ pendingBonusTokenId: null } as never),
        () => s.stepModeA({ deferCommitToNextM4: true }),
      ]) {
        expect(bad).toThrow();
        expect(snapshot(s)).toBe(before);
      }
      expect(s.stepModeB().branch.kvCache.materializedLen).toBe(13);
      const long = createSigmaSession({ modelScale, kvCapacity: 256, promptTokenIds: Array(129).fill(12) });
      expect(long.getActiveBranch().lastInvariantReport?.allPassed).toBe(true);
    });
    it(modelScale + ' reconstructs current continuation and owns B/C history', () => {
      const s = createSigmaSession({ modelScale, promptTokenIds });
      const b = s.getActiveBranch();
      s.stepModeB();
      s.stepModeC({ schedule: 'hf_eager' });
      const next = () => SigmaBarrel.runModeBSequence(b.committedTokens, 1, s.getActiveWeights()).generatedTokenIds[0];
      let expected = next();
      expect(s.stepModeB().step.inputTokenId).toBe(expected);
      s.stepModeA({ numSteps: 1 });
      expected = next();
      expect(s.stepModeB().step.inputTokenId).toBe(expected);
      const child = s.forkBranch(b.branchId,'child');
      expect(child.lastModeBTrace!.steps[0]).not.toHaveProperty('kvCache');
      expect(child.lastModeCRound).not.toHaveProperty('kvCache');
    });
    for (const schedule of ['III-A','III-B','hf_eager'] as const) {
      it(modelScale + ' ' + schedule + ' admits only actual acceptance and cancels without leaking rows', () => {
        const small = createSigmaSession({ modelScale, kvCapacity: 5, promptTokenIds });
        small.stepModeC({ schedule });
        const full = snapshot(small);
        expect(() => small.stepModeC({ schedule })).toThrow();
        expect(snapshot(small)).toBe(full);
        const s = createSigmaSession({ modelScale, promptTokenIds });
        s.stepModeC();
        const before = snapshot(s);
        for (const after of [0, 7, 12]) {
          let calls = 0;
          const cancel = { requestGenId: 7, isCancelled: () => calls++ >= after };
          expect(() => s.stepModeC({ schedule, chunkSize: 1, cancellation: cancel })).toThrow();
          expect(snapshot(s)).toBe(before);
        }
      });
    }
  }
  it('preserves healthy map, replay ownership and the primary at replacement boundaries', () => {
    const s = createSigmaSession({ promptTokenIds });
    const z = Float64Array.from({length:128},(_,i)=>Math.sin(i));
    s.stepModeA({ initialZ:z, numSteps:2 });
    s.stepModeC({ cancellation: s.createCancellationToken() });
    const tokens = [...s.getActiveBranch().committedTokens];
    z.fill(-2);
    expect(s.requestConfigSwitch({mode:'C'},'deterministic_replay').committedTokens).toEqual(tokens);
    const id = 'branch_0__fault_steered_feedback_leak';
    const child = s.forkBranch('branch_0','child',{branchId:id});
    s.forkBranch('branch_0','other');
    const list = s.listBranches();
    expect(() => s.forkBranch('branch_0','invalid',{branchId:'branch_0',replaceOldestDerived:true})).toThrow();
    expect(s.listBranches()).toEqual(list);
    expect(() => s.evictBranch('branch_0')).toThrow();
    expect(() => runFaultBreakerComparison(s,'steered_feedback_leak',{persistFaultBranch:true})).toThrow();
    expect(s.getBranch(id)).toBe(child);
  });
  it('retains no ancestors across 36 replacements and refuses oversized storage before publish', () => {
    for (const modelScale of ['3b','8b'] as const) {
      const s = createSigmaSession({ modelScale, promptTokenIds });
      for (let i=0;i<36;i++) {
        s.stepModeB();
        s.forkBranch(s.activeBranchId,'next',{replaceOldestDerived:true, activate:true});
        expect(SigmaBarrel.auditSigmaSessionMemory(s, new Uint8Array(1024*1024)).within12MiBCeiling).toBe(true);
      }
      const b = s.getActiveBranch();
      expect(() => s.stepModeA({numSteps:512})).toThrow(/budget|ceiling/);
      expect(s.getActiveBranch()).toBe(b);
      expect(b.lastModeATrace).toBeUndefined();
    }
  }, 30000);
});

describe('Mode D logical prefix ownership', () => {
  const score = {candidateTokenIds:[64,67,70], kDiff:4, kRec:2, seed:111};
  for (const mode of ['A','A_prime','C'] as const) {
    it(mode + ' deferred scoring includes the complete sequence and preserves pending work', async () => {
      const init = { promptTokenIds:mode === 'C' ? [10,11,12,13] : [] };
      const deferred = createSigmaSession(init);
      const immediate = createSigmaSession(init);
      for (const s of [immediate, deferred]) {
        const deferCommitToNextM4 = s === deferred;
        if (mode === 'A') s.stepModeA({numSteps:1, deferCommitToNextM4});
        if (mode === 'A_prime') s.stepModeAPrime({deferCommitToNextM4});
        if (mode === 'C') s.stepModeC({schedule:deferCommitToNextM4 ? 'III-A':'hf_eager'});
      }
      const b = deferred.getActiveBranch();
      const before = b.kvCache.materializedLen;
      const full = immediate.runModeDSyncOnBranch(score).result;
      const sync = deferred.runModeDSyncOnBranch(score).result;
      const coop = (await deferred.runModeDCooperativeOnBranch({...score,yieldTurn:async()=>{}})).result;
      expect(sync.promptLen).toBe(b.committedTokens.length);
      expect(sync.nelbo).toBe(full.nelbo);
      expect(coop.causalNll).toBe(full.causalNll);
      expect(b.mode).toBe('D');
      expect(b.kvCache.materializedLen).toBe(before);
    });
  }
  it('cancels on advancement or identity reuse and refuses conflicting prompt sources', async () => {
    for (const reuse of [false,true]) {
      const s = createSigmaSession({promptTokenIds:[7,8]});
      const b = s.forkBranch('branch_0','child',{activate:true});
      expect(() => s.runModeDSyncOnBranch({...score,promptIds:[7,9]} as never)).toThrow();
      expect(() => SigmaBarrel.runModeDSync({...score,weights:s.getActiveWeights(),
        promptIds:[7,9],kvCache:b.kvCache})).toThrow();
      let changed = false;
      const res = await s.runModeDCooperativeOnBranch({...score, sliceBudgetMs:0, yieldTurn:async()=>{},
        onProgress:()=> {
          if (changed) return;
          changed=true;
          if (reuse) {
            s.evictBranch(b.branchId);
            s.forkBranch('branch_0','replacement',{branchId:b.branchId,activate:true});
          } else s.stepModeB();
        }});
      expect(changed).toBe(true);
      expect(res.cancelled).toBe(true);
      expect(b.lastModeDResult).toBeUndefined();
    }
  });
  it('ranks identical candidates on one snapshot while the source grows', async () => {
    const s = createSigmaSession({ promptTokenIds:[7,8] });
    const live = s.getActiveBranch().kvCache;
    const weights = s.getActiveWeights();
    const c = {tokenIds:[6,8],text:'ab',charLength:2};
    const rank = await SigmaBarrel.rankModeDCandidatesCooperative([c,c],
      {...score, kvCache:live,weights,sliceBudgetMs:0,yieldTurn:async()=>{}},()=>{
        if(live.materializedLen===2) SigmaBarrel.runModeBStep(14,live,weights);
      });
    expect(rank.candidates[0].result.promptLen).toBe(2);
    expect(rank.candidates[0].result.nelbo).toBe(rank.candidates[1].result.nelbo);
  });
});

it('requires verifiable KV and copied Mode D identities, not just compatible dimensions', () => {
  const session = createSigmaSession({ promptTokenIds: [11, 22] });
  const weights = session.getActiveWeights();
  const kv = session.getActiveBranch().kvCache;
  const opts = { candidateTokenIds: [32, 33], weights, kDiff: 2, kRec: 1 };
  for (const weightHash of ['', 'different']) {
    expect(() => SigmaBarrel.runModeDSync({ ...opts, kvCache: { ...kv, weightHash } })).toThrow(/weight/i);
  }
  const result = SigmaBarrel.runModeDSync({ ...opts, kvCache: kv });
  expect(Object.isFrozen(result.drawInputs.promptTokenIds)).toBe(true);
  expect(Object.isFrozen(result.drawInputs.candidateTokenIds)).toBe(true);
  expect(result.drawInputs.candidateTokenIds).toEqual(opts.candidateTokenIds);
});

describe('State-Exec hardening regressions (REG01/V28, V18, V44, V04 round-trip)', () => {
  it('SIGMA-REG01/V28: empty clean_reset wipes fault KV cleanly; no-op switch on healthy branch preserves revision, Mode D & genId', () => {
    const sFault = createSigmaSession({ modelScale: '3b', mode: 'A', promptTokenIds: [1, 6, 64, 65] });
    const cleanRef = createSigmaSession({ modelScale: '3b', mode: 'A', promptTokenIds: [1, 6, 64, 65] });
    const comp = sFault.runFaultBreakerComparison('premature_layer_prune', { persistFaultBranch: true });
    const fid = comp.faultBranch.branchId;

    // Empty change `{}` with `clean_reset` on a persisted fault branch MUST wipe corrupted KV before clearing fault flags.
    const reset = sFault.requestConfigSwitch({}, 'clean_reset', { branchId: fid });
    expect(reset.isFaultBranch).toBe(false);
    expect(reset.activeFaultId).toBeNull();
    expect(reset.committedTokens).toEqual([1, 6, 64, 65]);
    expect(assertSpecInvariants(reset, sFault.getActiveWeights()).allPassed).toBe(true);
    const refSlab = cleanRef.getActiveBranch().kvCache;
    for (let l = 0; l < refSlab.numLayers; l++) {
      expect(Array.from(reset.kvCache.keys[l])).toEqual(Array.from(refSlab.keys[l]));
      expect(Array.from(reset.kvCache.values[l])).toEqual(Array.from(refSlab.values[l]));
    }

    // Empty change `{}` on a healthy branch MUST be a pure no-op (zero staging, zero Mode D wipe, zero cancellation).
    const sHealthy = createSigmaSession({ modelScale: '3b', mode: 'A', promptTokenIds: [1, 6, 64, 65] });
    const dOut = sHealthy.runModeDSyncOnBranch({ candidateTokenIds: [64, 67, 70], kDiff: 2, kRec: 1, seed: 42 });
    const b = sHealthy.getActiveBranch();
    const revBefore = b.revision;
    const tok = sHealthy.createCancellationToken();
    const genBefore = sHealthy.currentRequestGenId();
    const returned = sHealthy.requestConfigSwitch({});
    expect(returned).toBe(b);
    expect(b.revision).toBe(revBefore);
    expect(b.lastModeDResult).toBe(dOut.result);
    expect(sHealthy.currentRequestGenId()).toBe(genBefore);
    expect(tok.isCancelled()).toBe(false);
  });

  it('SIGMA-V18: direct createCancellationToken() is cancelled by every branch/KV mutator but not by read-only finishScore', async () => {
    const s = createSigmaSession({ modelScale: '3b', mode: 'A', promptTokenIds: [1, 6, 64, 65] });
    expect(s.currentRequestGenId()).toBe(0);

    const checkMutatorCancels = (mutate: () => void) => {
      const tok = s.createCancellationToken();
      expect(tok.isCancelled()).toBe(false);
      mutate();
      expect(tok.isCancelled()).toBe(true);
    };

    checkMutatorCancels(() => s.stepModeA({ numSteps: 1 }));
    checkMutatorCancels(() => s.stepModeAPrime({ numPhases: 2 }));
    checkMutatorCancels(() => s.stepModeB());
    checkMutatorCancels(() => s.stepModeC({ schedule: 'III-A' }));
    checkMutatorCancels(() => s.prefillPrompt([1, 6, 64, 65], { resetExisting: true }));
    const child = s.forkBranch(s.primaryBranchId, 'Fork1', { activate: true });
    checkMutatorCancels(() => s.forkBranch(s.primaryBranchId, 'Fork2'));
    checkMutatorCancels(() => s.evictBranch(child.branchId));
    checkMutatorCancels(() => s.requestConfigSwitch({ mode: 'B' }, 'clean_reset'));

    // Read-only Mode D completion must NOT cancel its own or sibling read-only generation token.
    const readTok = s.createCancellationToken();
    const genBeforeScore = s.currentRequestGenId();
    const coopOut = await s.runModeDCooperativeOnBranch({
      candidateTokenIds: [64, 67, 70],
      kDiff: 2,
      kRec: 1,
      cancellation: readTok,
      yieldTurn: async () => {},
    });
    expect(coopOut.cancelled).toBe(false);
    expect(s.currentRequestGenId()).toBe(genBeforeScore);
    expect(readTok.isCancelled()).toBe(false);
  });

  it('SIGMA-V44: prefillPrompt(resetExisting=false) appends cleanly & repeated Mode D runs coalesce replayLog', () => {
    // 1. Append onto populated prompt branch without wiping
    const s = createSigmaSession({ modelScale: '3b', mode: 'B', kvCapacity: 12, promptTokenIds: [1, 6, 64, 65, 67] });
    s.prefillPrompt([10, 11], { resetExisting: false });
    const b = s.getActiveBranch();
    expect(b.committedTokens).toEqual([1, 6, 64, 65, 67, 10, 11]);
    expect(b.promptTokenIds).toEqual([1, 6, 64, 65, 67, 10, 11]);
    expect(b.kvCache.materializedLen).toBe(7);
    expect(assertSpecInvariants(b, s.getActiveWeights()).allPassed).toBe(true);

    // Overflow during append rolls back atomically without mutating existing prefix
    expect(() => s.prefillPrompt([12, 13, 14, 15, 16, 17], { resetExisting: false })).toThrow(RangeError);
    expect(b.committedTokens).toEqual([1, 6, 64, 65, 67, 10, 11]);
    expect(b.kvCache.materializedLen).toBe(7);

    // Append onto lazy Mode C branch flushes pending bonus cleanly before appending
    const sLazy = createSigmaSession({ modelScale: '3b', mode: 'C', promptTokenIds: [1, 6, 64, 65] });
    sLazy.stepModeC({ schedule: 'III-A', seed: 1234 });
    const bLazy = sLazy.getActiveBranch();
    const prevTokens = [...bLazy.committedTokens];
    expect(bLazy.pendingBonusTokenId).not.toBeNull();
    sLazy.prefillPrompt([10, 11], { resetExisting: false });
    expect(bLazy.pendingBonusTokenId).toBeNull();
    expect(bLazy.committedTokens).toEqual([...prevTokens, 10, 11]);
    expect(bLazy.kvCache.materializedLen).toBe(prevTokens.length + 2);
    expect(assertSpecInvariants(bLazy, sLazy.getActiveWeights()).allPassed).toBe(true);

    // 2. Repeated read-only Mode D runs coalesce trailing replayLog entry and replay latest candidate
    const sD = createSigmaSession({ modelScale: '3b', mode: 'A', promptTokenIds: [1, 6, 64, 65] });
    sD.stepModeA({ numSteps: 2, seed: 77 });
    for (let i = 0; i < 30; i++) {
      sD.runModeDSyncOnBranch({
        candidateTokenIds: i === 29 ? [70, 71, 75] : [64, 65, 67],
        kDiff: 2,
        kRec: 1,
        seed: 100 + i,
      });
    }
    const bD = sD.getActiveBranch();
    expect(bD.replayLog).toHaveLength(2);
    expect(bD.replayLog[0].kind).toBe('modeA');
    expect(bD.replayLog[1].kind).toBe('modeD');
    const latestNelbo = bD.lastModeDResult!.nelbo;
    const replayed = sD.requestConfigSwitch({ policy: { pruneLayerNL: false } }, 'deterministic_replay');
    expect(replayed.replayLog).toHaveLength(2);
    expect(Array.from(replayed.lastModeDResult!.candidateTokenIds)).toEqual([70, 71, 75]);
    expect(Math.abs(replayed.lastModeDResult!.nelbo - latestNelbo)).toBeLessThan(1e-5);
  });

  it('SIGMA-V04 round-trip: Mode C III-A -> Mode D -> Mode B/C & Mode A deferred -> Mode D -> Mode A/B/C flush pending tokens cleanly', async () => {
    const score = { candidateTokenIds: [64, 67, 70], kDiff: 4, kRec: 2, seed: 515 };

    // Mode C III-A -> Mode D -> Mode B & Mode C
    for (const nextMode of ['B', 'C'] as const) {
      const s = createSigmaSession({ modelScale: '3b', mode: 'C', promptTokenIds: [1, 6, 64, 65] });
      s.stepModeC({ schedule: 'III-A', seed: 1234 });
      const b = s.getActiveBranch();
      const matBefore = b.kvCache.materializedLen;
      const pendBonus = b.pendingBonusTokenId;
      const commBefore = [...b.committedTokens];
      expect(pendBonus).not.toBeNull();

      const dOut = await s.runModeDCooperativeOnBranch({ ...score, yieldTurn: async () => {} });
      expect(dOut.cancelled).toBe(false);
      expect(dOut.result.promptLen).toBe(commBefore.length);
      expect(b.mode).toBe('D');
      expect(b.kvCache.materializedLen).toBe(matBefore);
      expect(b.pendingBonusTokenId).toBe(pendBonus);

      if (nextMode === 'B') {
        const bStep = s.stepModeB();
        expect(bStep.step.inputTokenId).toBe(pendBonus);
        expect(b.pendingBonusTokenId).toBeNull();
        expect(b.committedTokens).toEqual(commBefore);
        expect(b.kvCache.materializedLen).toBe(commBefore.length);
        expect(bStep.invariantReport.allPassed).toBe(true);
      } else {
        const cStep = s.stepModeC({ schedule: 'III-A', seed: 1235 });
        expect(cStep.round.incomingBonusTokenId).toBe(pendBonus);
        expect(cStep.invariantReport.allPassed).toBe(true);
      }
    }

    // Mode A deferred -> Mode D -> Mode A & Mode B & Mode C
    for (const nextMode of ['A', 'B', 'C'] as const) {
      const s = createSigmaSession({ modelScale: '3b', mode: 'A', promptTokenIds: [1, 6, 64, 65] });
      s.stepModeA({ numSteps: 2, seed: 321, deferCommitToNextM4: true });
      const b = s.getActiveBranch();
      const matBefore = b.kvCache.materializedLen;
      const pendClean = [...b.pendingCleanTokenIds];
      const commBefore = [...b.committedTokens];
      expect(pendClean.length).toBeGreaterThan(0);

      const dOut = s.runModeDSyncOnBranch(score);
      expect(dOut.result.promptLen).toBe(commBefore.length);
      expect(b.mode).toBe('D');
      expect(b.kvCache.materializedLen).toBe(matBefore);
      expect(b.pendingCleanTokenIds).toEqual(pendClean);

      if (nextMode === 'A') {
        const aStep = s.stepModeA({ numSteps: 2, seed: 322 });
        expect(b.pendingCleanTokenIds).toEqual([]);
        expect(aStep.invariantReport.allPassed).toBe(true);
      } else if (nextMode === 'B') {
        const bStep = s.stepModeB();
        expect(b.pendingCleanTokenIds).toEqual([]);
        expect(b.kvCache.materializedLen).toBe(commBefore.length + 1);
        expect(bStep.invariantReport.allPassed).toBe(true);
      } else {
        const cStep = s.stepModeC({ schedule: 'III-A', seed: 323 });
        expect(b.pendingCleanTokenIds).toEqual([]);
        expect(cStep.invariantReport.allPassed).toBe(true);
      }
    }
  });

  it('P3-01: rejects requestConfigSwitch(..., cow_fork) from a persisted fault branch consistently with forkBranch()', () => {
    const s = createSigmaSession({ modelScale: '3b', mode: 'A', promptTokenIds: [1, 6, 64, 65] });
    const comp = s.runFaultBreakerComparison('stream2_kv_writeback_leak', { persistFaultBranch: true });
    const fid = comp.faultBranch.branchId;
    const countBefore = s.branches.size;

    expect(() => s.forkBranch(fid, 'bad')).toThrow(RangeError);
    expect(() => s.requestConfigSwitch({ mode: 'B' }, 'cow_fork', { branchId: fid })).toThrow(
      /Cannot fork a fault branch/,
    );
    expect(s.branches.size).toBe(countBefore);
    expect(s.getBranch(fid)?.isFaultBranch).toBe(true);
  });

  it('Axis A cooperative 4L stepModeACooperative matches synchronous stepModeA bit-for-bit at N=40 on 3B & 8B and leaves KV untouched on cancellation', async () => {
    for (const modelScale of ['3b', '8b'] as const) {
      const sSync = createSigmaSession({ modelScale, mode: 'A', promptTokenIds: [1, 6, 64, 65] });
      const sCoop = createSigmaSession({ modelScale, mode: 'A', promptTokenIds: [1, 6, 64, 65] });

      const syncOut = sSync.stepModeA({ numSteps: 40, guidanceScale: 1.5, scoreTemp: 0.85, seed: 777 });
      const progressEvents: number[] = [];
      const coopOut = await sCoop.stepModeACooperative({
        numSteps: 40,
        guidanceScale: 1.5,
        scoreTemp: 0.85,
        seed: 777,
        sliceBudgetMs: 1,
        yieldTurn: async () => {},
        onProgress: (p) => progressEvents.push(p.fraction),
      });

      expect(coopOut.cancelled).toBe(false);
      expect(coopOut.trace).not.toBeNull();
      expect(coopOut.invariantReport?.allPassed).toBe(true);
      expect(coopOut.yieldCount).toBeGreaterThanOrEqual(1);
      expect(progressEvents[progressEvents.length - 1]).toBe(1);
      expect(Array.from(coopOut.trace!.committedTokenIds)).toEqual(
        Array.from(syncOut.trace.committedTokenIds),
      );
      expect(Array.from(coopOut.trace!.finalZT)).toEqual(Array.from(syncOut.trace.finalZT));
      expect(SigmaBarrel.auditSigmaSessionMemory(sCoop).within12MiBCeiling).toBe(true);
      assertKvSlabBitIdentical(
        sCoop.getActiveBranch().kvCache,
        snapshotKvSlabBits(sSync.getActiveBranch().kvCache),
        `coop40:${modelScale}`,
      );
    }

    // Mid-flight cancellation leaves KV and branch state 100% untouched
    const sCancel = createSigmaSession({ modelScale: '3b', mode: 'A', promptTokenIds: [1, 6, 64, 65] });
    const snapBefore = snapshotKvSlabBits(sCancel.getActiveBranch().kvCache);
    const winBefore = sCancel.getActiveBranch().windowIndex;
    const tok = sCancel.createCancellationToken();
    let seenYield = 0;
    const cancelled = await sCancel.stepModeACooperative({
      numSteps: 40,
      sliceBudgetMs: 0.001,
      cancellation: tok,
      yieldTurn: async () => {
        seenYield += 1;
        if (seenYield === 1) sCancel.cancelActiveRequests();
      },
    });
    expect(cancelled.cancelled).toBe(true);
    expect(cancelled.trace).toBeNull();
    expect(sCancel.getActiveBranch().windowIndex).toBe(winBefore);
    assertKvSlabBitIdentical(sCancel.getActiveBranch().kvCache, snapBefore, 'coop40:cancelled');
  }, 30000);

  it('Mode A_prime deterministic_replay into December drops non-native numPhases cleanly and stepModeAPrimeCooperative honors policy nativeNfe', async () => {
    // 1. Stepping Mode A' with explicit numPhases (both sync and cooperative) then switching to December via deterministic_replay must never throw
    const s = createSigmaSession({ modelScale: '3b', mode: 'A_prime', promptTokenIds: [1, 6, 64, 65] });
    s.stepModeAPrime({ numPhases: 4, seed: 314 });
    const coopRes = await s.stepModeAPrimeCooperative({
      numPhases: 16,
      seed: 315,
      sliceBudgetMs: 1,
      yieldTurn: async () => {},
    });
    expect(coopRes.cancelled).toBe(false);
    expect(coopRes.trace?.numSteps).toBe(15); // M = 16 phases -> 15 transitions + 1 terminal pass

    const switched = s.requestConfigSwitch(
      { policy: { hfRevision: 'december', nativeNfe: 2 } },
      'deterministic_replay',
    );
    expect(switched.policy.hfRevision).toBe('december');
    expect(switched.lastModeATrace?.numSteps).toBe(1); // M = 2 native phases -> 1 transition + 1 terminal pass
    expect(switched.windowIndex).toBe(2);

    // 2. Omitting numPhases in stepModeAPrimeCooperative honors effectivePolicy.nativeNfe (e.g., 4) bit-for-bit with sync stepModeAPrime
    const sSync = createSigmaSession({
      modelScale: '3b',
      mode: 'A_prime',
      promptTokenIds: [1, 6, 64, 65],
      policy: { hfRevision: 'december', nativeNfe: 4 },
    });
    const sCoop = createSigmaSession({
      modelScale: '3b',
      mode: 'A_prime',
      promptTokenIds: [1, 6, 64, 65],
      policy: { hfRevision: 'december', nativeNfe: 4 },
    });
    const syncOut = sSync.stepModeAPrime({ seed: 909 });
    const coopOut = await sCoop.stepModeAPrimeCooperative({
      seed: 909,
      sliceBudgetMs: 1,
      yieldTurn: async () => {},
    });
    expect(coopOut.cancelled).toBe(false);
    expect(syncOut.trace.numSteps).toBe(3); // M = 4 native phases -> 3 transitions + 1 terminal pass
    expect(coopOut.trace?.numSteps).toBe(3);
    expect(Array.from(coopOut.trace!.committedTokenIds)).toEqual(
      Array.from(syncOut.trace.committedTokenIds),
    );
    expect(Array.from(coopOut.trace!.finalZT)).toEqual(Array.from(syncOut.trace.finalZT));
  });
});
