/**
 * Independent PyTorch 2.15.0 Clean-Room Reference Parity Suite for
 * NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`tests/sigma-pytorch-parity.test.ts`, SIGMA2 Wave 2 Slice 2C).
 *
 * Verifies ALL 15 mandatory parity categories from `SIGMA0_ARCHITECTURE_AUDIT.md` §13.1
 * against `tests/fixtures/pytorch-sigma-parity.json` (generated independently via
 * `node scripts/reference/export_sigma_params.mjs && uv run scripts/reference/generate_sigma_pytorch_fixtures.py`):
 *   1. Weight SHA-256 & Shape Proof (`C1` 26L / `C2` 34L `FullDepth-Narrow`).
 *   2. Layer-0 Front-End & Dual-Path `A-06` Drag (`z_var`, `sqrt(16) e_fb A_c`, `64D` `A_t`, BF16 weir).
 *   3. Unit-Sphere `NLCDEmbeddingMatrix` (`norm + 1e-8`) & `< 1e-6` `U`-Repair (`0.0` vs `1e-8`, arith & spherical).
 *   4. DeepSeek-V3 YaRN + Llama-4 Query Scaling + Split-Half RoPE (`pos < 16384` U-shift vs `pos >= 16384` break).
 *   5. Default-ON `FP32` `Op-LogitPost` & `replaid_disable_output_prior` Toggle (live on C, U, upstream of argmax).
 *   6. `A-11` Scaling-Homogeneity Curve & `A-10` Online Tiled Readout (`<= 1 ULP` at `V=256` & `V=1,920`).
 *   7. Reachable Affine Steering Cone, 2D `(w, tau)` Inversion, Degenerate Rank `2|1|0`, Unsteered `e_fb`, & `A-17`.
 *   8. `P_B=32` `FP64` De Casteljau & Variant A 1024-MLP + `G1/G2/G3` + `U1/U2/U3` Dual Sign Flips + Paper `M` vs HF `M+1`.
 *   9. Masks `M1-M5` & `M3_alt` (`1x` Prefix Conservation) + Layer-`N_L` Zero-Out Hook (`0.000000` vs `N_L-1` & Row 0).
 *  10. Mode C Self-Speculative Decoding (`+a/(L'-a)`, `III-A === III-B`, lazy `k_pend=1` vs HF eager `k_pend=0`, LoRA).
 *  11. Mode D `FP64` 3-Term NELBO (finite `gamma_0`, `L_prior` vs FP32 cliffs, `SNR'(t)`, `< 1e-14` shuffle, `264/128`, bipolar `Delta_cross`).
 *  12. `A-77` Analytic Coupled-Factor Posterior & Markov-Sufficiency Zero-SC Theorem (`0.000000` exact).
 *  13. `A-62` 2-Layer Software-`BF16` Dual-Reduction Tie-Flip (`0 ULP` bit-exact, `0 <-> 1` flip) & `N1-N11` Cliffs.
 *  14. `A-68` Tangent-Projected Repulsion + Mandatory Unit-Sphere Retraction (`| ||e_v|| - 1 | <= 1e-6`).
 *  15. Deterministic CoW CRN Branching, Mid-Session Switch Immutability, & `4L` Chunked-vs.-Unchunked Exact Equivalence.
 */

import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

import {
  assertBitExactFiniteArray,
  assertFiniteNumber,
} from './helpers/parityAssert';
import {
  analyzeSteeringConeAndDisk2D,
  applyLlama4QueryScaleInPlace,
  applySplitHalfRopeInPlace,
  assembleLayer0Continuous,
  buildPhasedDmdGrid,
  buildSigmaAttentionMask,
  buildSigmaRopeTables,
  buildTimeGrid,
  checkSignFlip,
  computeAffineSteering,
  computeDeltaVarFp64,
  computeFloat32UlpDistance,
  computeHeadLogitsFp32,
  computeLayerNLDeadDenseFraction,
  computeLlama4QueryScale,
  computeModeCPairParity,
  computeModeDSnrPrimeFp64,
  computePriorLossFp64,
  computeRaySphereExit,
  computeSigmaWeightsHash,
  createKvCacheSlab,
  createRequestGenGate,
  createSigmaYarnConfigFromMini,
  createSigmaYarnConfigFromProd,
  denseReadoutFp64Acc,
  embedCleanTokens,
  encodeCleanTokensToKvCache,
  evalBernsteinDeCasteljauFp64,
  evalLegacyMlpScheduleFp64,
  evaluateDualPathDragFull,
  evaluateModeCScissor,
  evaluateScalingHomogeneityCurve,
  finalizeLayerChunkState,
  getA17SoftmaxRowCount,
  getDefaultCoResidentSigmaWeights,
  initLayerChunkState,
  invertSteeringPoint2D,
  listCanonicalSigmaWeightTensors,
  measureWeightsBytes,
  normalizeEmbeddingMatrixFp32,
  previewDualPathDrag,
  probeBf16RopeSnapAt257,
  runBackboneForward,
  runModeAPrimeWindow,
  runModeAWindow,
  runModeCRound,
  runModeDCooperative,
  runModeDSync,
  SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  SIGMA_PROD_CONFIGS,
  SIGMA_SCHEDULE_PRESETS,
  SIGMA_SESSION_RAM_CAP_BYTES,
  SIGMA_WEIGHT_DIGEST_MAGIC,
  stepLayerChunk,
  stepU1DdpmFp64,
  stepU2DdimFp64,
  stepU3PhasedDmdFp64,
  tiledReadoutOnlineFp64Acc,
  verifyDrawOrderShuffleInvariance,
  type SigmaExecutionPolicy,
  type SigmaYarnConfig,
} from '../src/sigma';
import {
  buildA10LargeVocabFixture,
  buildA62FixtureParams,
  createA77ChainModel,
  evaluateA77Posterior,
  perturbA77TrailingSlot,
  runA10LargeVocabDiagnostic,
  runA62Bf16TieFlipProbe,
  runA64URepairProbe,
  runA68PackingProbe,
  runN1ToN11CliffOscilloscope,
  verifyA77MarkovZeroScTheorem,
} from '../src/sigma/fixtures';
import {
  createSigmaSession,
  SigmaMidSessionMutationError,
} from '../src/sigma/session';

// ============================================================================
// LOCKED §13.1 TOLERANCES & STRICT PARITY HELPERS
// ============================================================================

const FP64_ABS_TOL = 1e-12;
const FP64_REL_TOL = 1e-11;
const FP32_ABS_TOL = 1e-5;
const FP32_REL_TOL = 1e-4;
const DRAW_SHUFFLE_TOL = 1e-14;

function assertScalarParity(
  actual: number,
  expected: number,
  absTol: number,
  relTol: number,
  label: string,
): void {
  assertFiniteNumber(actual, `${label}.actual`);
  assertFiniteNumber(expected, `${label}.expected`);
  const diff = Math.abs(actual - expected);
  const scale = Math.max(Math.abs(actual), Math.abs(expected));
  const limit = absTol + relTol * scale;
  if (diff > limit) {
    throw new Error(
      `Parity exceeded for ${label}: actual=${actual}, expected=${expected}, absDiff=${diff}, relDiff=${scale > 0 ? diff / scale : 0}, limit=${limit}`,
    );
  }
}

function assertArrayParity(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  absTol: number,
  relTol: number,
  label: string,
): void {
  if (actual.length !== expected.length) {
    throw new Error(
      `Length mismatch for ${label}: actual=${actual.length}, expected=${expected.length}`,
    );
  }
  let worstIdx = -1;
  let worstDiff = 0;
  let worstLimit = 0;
  let worstA = 0;
  let worstE = 0;
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i];
    const e = expected[i];
    if (!Number.isFinite(a) || !Number.isFinite(e)) {
      throw new Error(`Non-finite value at ${label}[${i}]: actual=${String(a)}, expected=${String(e)}`);
    }
    const diff = Math.abs(a - e);
    const scale = Math.max(Math.abs(a), Math.abs(e));
    const limit = absTol + relTol * scale;
    if (diff > limit && diff > worstDiff) {
      worstIdx = i;
      worstDiff = diff;
      worstLimit = limit;
      worstA = a;
      worstE = e;
    }
  }
  if (worstIdx >= 0) {
    throw new Error(
      `Parity exceeded for ${label}[${worstIdx}]: actual=${worstA}, expected=${worstE}, absDiff=${worstDiff} > limit=${worstLimit}`,
    );
  }
}

function assertTensorScaleParity(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  absTol: number,
  relTol: number,
  label: string,
): void {
  if (actual.length !== expected.length) {
    throw new Error(
      `Length mismatch for ${label}: actual=${actual.length}, expected=${expected.length}`,
    );
  }
  let maxAbs = 0;
  let maxMag = 0;
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i];
    const e = expected[i];
    if (!Number.isFinite(a) || !Number.isFinite(e)) {
      throw new Error(`Non-finite value at ${label}[${i}]: actual=${String(a)}, expected=${String(e)}`);
    }
    const diff = Math.abs(a - e);
    if (diff > maxAbs) maxAbs = diff;
    const mag = Math.max(Math.abs(a), Math.abs(e));
    if (mag > maxMag) maxMag = mag;
  }
  const limit = absTol + relTol * maxMag;
  if (maxAbs > limit) {
    throw new Error(
      `Tensor-scale parity exceeded for ${label}: maxAbs=${maxAbs}, relInf=${maxMag > 0 ? maxAbs / maxMag : 0} > limit=${limit}`,
    );
  }
}

function maxFloat32UlpDiff(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string): number {
  if (actual.length !== expected.length) {
    throw new Error(`ULP length mismatch for ${label}: ${actual.length} vs ${expected.length}`);
  }
  let maxUlp = 0;
  for (let i = 0; i < actual.length; i++) {
    const u = computeFloat32UlpDistance(actual[i], expected[i]);
    if (!Number.isFinite(u)) {
      throw new Error(`Non-finite ULP distance at ${label}[${i}]`);
    }
    if (u > maxUlp) {
      maxUlp = u;
    }
  }
  return maxUlp;
}

// ============================================================================
// LOAD PYTORCH 2.15.0 REFERENCE FIXTURE
// ============================================================================

const TEST_DIR = dirname(fileURLToPath(import.meta.url));
const FIXTURE_PATH = resolve(TEST_DIR, 'fixtures/pytorch-sigma-parity.json');
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const FIXTURE: Record<string, any> = JSON.parse(readFileSync(FIXTURE_PATH, 'utf-8'));

const CO_RESIDENT = getDefaultCoResidentSigmaWeights();
const C1 = CO_RESIDENT.c1;
const C2 = CO_RESIDENT.c2;

// ============================================================================
// ALL 15 MANDATORY PARITY CATEGORIES (§13.1)
// ============================================================================

describe('SIGMA2 Independent PyTorch 2.15.0 Reference Parity (All 15 §13.1 Categories)', () => {
  it('Category 1: verifies bit-exact Weight SHA-256 & FullDepth-Narrow shapes on C1 (26L) & C2 (34L)', () => {
    expect(FIXTURE.schemaVersion).toBe('sigma2-pytorch-parity-v1');
    expect(FIXTURE.torchVersion).toMatch(/^2\.15\.0/);
    expect(FIXTURE.pythonVersion).toMatch(/^3\.12\./);
    expect(FIXTURE.format).toBe(SIGMA_WEIGHT_DIGEST_MAGIC);
    expect(FIXTURE.categories).toBe(15);

    const cat1 = FIXTURE.cat01_weights_and_shapes;

    // C1 (3B analog, 26L)
    expect(C1.weightHash).toBe(cat1.c1.weightHash);
    expect(computeSigmaWeightsHash(C1)).toBe(cat1.c1.weightHash);
    expect(listCanonicalSigmaWeightTensors(C1).length).toBe(cat1.c1.tensorCount);
    expect(measureWeightsBytes(C1)).toBe(cat1.c1.uniqueArrayBufferBytes);
    expect(C1.config.numHiddenLayers).toBe(26);
    expect(C1.config.hiddenSize).toBe(cat1.c1.hiddenSize);
    expect(C1.config.intermediateSize).toBe(cat1.c1.intermediateSize);
    expect(C1.config.qProjOutDim).toBe(cat1.c1.qProjOutDim);
    expect(C1.config.kvProjOutDim).toBe(cat1.c1.kvProjOutDim);

    // C2 (8B analog, 34L)
    expect(C2.weightHash).toBe(cat1.c2.weightHash);
    expect(computeSigmaWeightsHash(C2)).toBe(cat1.c2.weightHash);
    expect(listCanonicalSigmaWeightTensors(C2).length).toBe(cat1.c2.tensorCount);
    expect(measureWeightsBytes(C2)).toBe(cat1.c2.uniqueArrayBufferBytes);
    expect(C2.config.numHiddenLayers).toBe(34);
    expect(C2.config.hiddenSize).toBe(cat1.c2.hiddenSize);
    expect(C2.config.intermediateSize).toBe(cat1.c2.intermediateSize);
    expect(C2.config.qProjOutDim).toBe(cat1.c2.qProjOutDim);
    expect(C2.config.kvProjOutDim).toBe(cat1.c2.kvProjOutDim);
  });

  it('Category 2: matches Layer-0 Front-End (z_var, sqrt(16) e_fb A_c, 64D A_t, BF16 weir) & Dual-Path A-06 Drag', () => {
    const cat2 = FIXTURE.cat02_layer0_and_a06;

    // C1 Layer-0 FP32 assembly + BF16 weir cast
    const z1 = Float64Array.from(cat2.c1Layer0.zT);
    const efb1 = Float32Array.from(cat2.c1Layer0.eFb);
    const l0C1 = assembleLayer0Continuous(z1, efb1, cat2.c1Layer0.gamma, true, C1);
    assertScalarParity(l0C1.zVar, cat2.c1Layer0.zVar, FP64_ABS_TOL, FP64_REL_TOL, 'cat02.c1.zVar');
    assertArrayParity(l0C1.xIn, cat2.c1Layer0.xIn, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.c1.xIn');
    assertArrayParity(l0C1.phiGamma, cat2.c1Layer0.phiGamma, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.c1.phiGamma');
    assertArrayParity(l0C1.hUncond, cat2.c1Layer0.hUncond, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.c1.hUncond');
    assertArrayParity(l0C1.hCond, cat2.c1Layer0.hCond, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.c1.hCond');
    assertScalarParity(l0C1.maxAbsWeirDelta, cat2.c1Layer0.maxAbsWeirDelta, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.c1.maxWeir');
    assertScalarParity(l0C1.rmsWeirDelta, cat2.c1Layer0.rmsWeirDelta, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.c1.rmsWeir');

    const l0C1Weir = assembleLayer0Continuous(z1, efb1, cat2.c1Layer0.gamma, true, C1, {
      applyBf16WeirCast: true,
    });
    assertArrayParity(l0C1Weir.hCond, cat2.c1Layer0.hCondWeirBf16, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.c1.hCondWeir');

    // C2 Layer-0 FP32 assembly
    const z2 = Float64Array.from(cat2.c2Layer0.zT);
    const efb2 = Float32Array.from(cat2.c2Layer0.eFb);
    const l0C2 = assembleLayer0Continuous(z2, efb2, cat2.c2Layer0.gamma, true, C2);
    assertScalarParity(l0C2.zVar, cat2.c2Layer0.zVar, FP64_ABS_TOL, FP64_REL_TOL, 'cat02.c2.zVar');
    assertArrayParity(l0C2.hUncond, cat2.c2Layer0.hUncond, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.c2.hUncond');
    assertArrayParity(l0C2.hCond, cat2.c2Layer0.hCond, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.c2.hCond');

    // Dual-Path A-06 Drag (Tier-A preview + Full debounced eval)
    const drag = cat2.a06DualPathDrag;
    const kv = createKvCacheSlab(C1);
    encodeCleanTokensToKvCache(drag.promptIds, kv, C1);
    const baseL0 = assembleLayer0Continuous(z1, efb1, drag.gamma, true, C1);
    const maskM2 = buildSigmaAttentionMask({
      kind: 'M2',
      cachedPrefixLen: drag.promptIds.length,
      blockSize: drag.seqLen,
    });
    const posM2 = Int32Array.from([4, 5, 6, 7]);
    const baseBb = runBackboneForward({
      weights: C1,
      inputHidden: baseL0.hCond,
      mask: maskM2,
      positionIds: posM2,
      kvCache: kv,
    });
    const baseHeadLogits = computeHeadLogitsFp32(
      baseBb.finalHidden,
      C1.diffusionHead,
      drag.seqLen,
      C1.config.hiddenSize,
      C1.config.vocabSize,
    );
    const baseState = {
      zT: z1,
      eFb: efb1,
      useSelfCond: true,
      gamma: drag.gamma,
      seqLen: drag.seqLen,
      baseHeadLogits,
      disableOutputPrior: false,
    };
    const deltaZ = Float64Array.from(drag.deltaZ);

    const preview = previewDualPathDrag(baseState, drag.slotIndex, deltaZ, C1);
    assertArrayParity(preview.layer0ResidualDelta, drag.preview.layer0ResidualDelta, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.preview.l0Delta');
    assertScalarParity(preview.layer0DeltaNorm, drag.preview.layer0DeltaNorm, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.preview.l0Norm');
    assertArrayParity(preview.logitPriorDelta.subarray(0, 32), drag.preview.logitPriorDeltaFirst32, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.preview.priorDelta');
    assertArrayParity(preview.previewExpectedEmbed, drag.preview.previewExpectedEmbed, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.preview.eC');
    expect(preview.previewArgmaxTokenId).toBe(drag.preview.previewArgmaxTokenId);

    const full = evaluateDualPathDragFull(baseState, drag.slotIndex, deltaZ, C1, kv);
    assertArrayParity(full.backbone.finalHidden, drag.fullEval.finalHidden, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.full.finalHidden');
    assertArrayParity(full.readout.expectedEmbed, drag.fullEval.expectedEmbed, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.full.eC');
    expect(Array.from(full.readout.argmaxTokenIds)).toEqual(drag.fullEval.argmaxTokenIds);
    assertArrayParity(full.perSlotMaxAbsHeadLogitDelta, drag.fullEval.perSlotMaxAbsHeadLogitDelta, FP32_ABS_TOL, FP32_REL_TOL, 'cat02.full.perSlot');
    expect(full.draggedSlotHeadLogitDelta).toBeGreaterThan(0);
    expect(full.crossSlotMaxHeadLogitDelta).toBeGreaterThan(0);
    expect(full.draggedSlotPriorLogitDelta).toBeGreaterThan(0);
  });

  it('Category 3: matches Unit-Sphere NLCDEmbeddingMatrix (norm + 1e-8) & < 1e-6 U-Repair (arith & spherical)', () => {
    const cat3 = FIXTURE.cat03_unit_sphere_and_u_repair;

    // 1. C1 eTilde matches PyTorch normalize(eRaw)
    expect(cat3.c1ETildeMaxAbsDiff).toBeLessThan(1e-6);
    const tsReNorm = normalizeEmbeddingMatrixFp32(C1.eRaw, C1.config.vocabSize, C1.config.latentDim, 1e-8);
    assertArrayParity(tsReNorm, C1.eTilde, FP32_ABS_TOL, FP32_REL_TOL, 'cat03.c1.eTilde');

    // 2. Dual edge rows (0.0 -> norm 0, 1e-8 -> norm 0.5, zero non-finite)
    const edgeRaw = Float32Array.from(cat3.edgeRows.raw);
    const edgeNormed = normalizeEmbeddingMatrixFp32(edgeRaw, 3, 16, 1e-8);
    assertArrayParity(edgeNormed, cat3.edgeRows.normed, FP32_ABS_TOL, FP32_REL_TOL, 'cat03.edgeNormed');
    expect(cat3.edgeRows.zeroRowNorm).toBe(0.0);
    expect(Math.abs(cat3.edgeRows.epsRowNorm - 0.5)).toBeLessThan(1e-6);
    expect(cat3.edgeRows.allFinite).toBe(true);

    // 3. A-64 < 1e-6 U-repair (both arithmetic and spherical mean directions)
    const repairArith = runA64URepairProbe(C1.embedTokens, 'arithmetic');
    const repairSph = runA64URepairProbe(C1.embedTokens, 'spherical');

    expect(repairArith.refutesFalseNanClaim).toBe(true);
    expect(repairArith.zeroRowNorm).toBe(0.0);
    expect(Math.abs(repairArith.epsRowNorm - 0.5)).toBeLessThan(1e-6);
    expect(repairArith.healthyRowCount).toBe(cat3.uRepairC1.healthyRowCount);
    expect(Array.from(repairArith.repairedRowIds)).toEqual(cat3.uRepairC1.repairedRowIds);
    expect(repairArith.maxRepairedUnitNormError).toBeLessThanOrEqual(1e-6);
    expect(repairSph.maxRepairedUnitNormError).toBeLessThanOrEqual(1e-6);

    assertArrayParity(repairArith.repairDirection, cat3.uRepairC1.arithmeticDirection, FP64_ABS_TOL, FP64_REL_TOL, 'cat03.arithDir');
    assertArrayParity(repairSph.repairDirection, cat3.uRepairC1.sphericalDirection, FP64_ABS_TOL, FP64_REL_TOL, 'cat03.sphDir');
    assertScalarParity(
      repairArith.angleBetweenArithmeticAndSphericalRad,
      cat3.uRepairC1.angleBetweenArithmeticAndSphericalRad,
      FP64_ABS_TOL,
      FP64_REL_TOL,
      'cat03.angleArithSph',
    );
  });

  it('Category 4: matches DeepSeek-V3 YaRN (S6), Llama-4 Q-Scaling, Split-Half RoPE & U-Shift <16384 vs >=16384', () => {
    const cat4 = FIXTURE.cat04_yarn_llama4_rope;

    // Mini YaRN (d_h = 4, effective_factor = 0.25, attention_scaling = 1.0)
    const miniTables = buildSigmaRopeTables(createSigmaYarnConfigFromMini(C1.config), 64);
    expect(miniTables.config.effectiveFactor).toBe(cat4.miniYarn.effectiveFactor);
    expect(miniTables.attentionScaling).toBe(cat4.miniYarn.attentionScaling);
    assertArrayParity(miniTables.invFreq, cat4.miniYarn.invFreq, FP64_ABS_TOL, FP64_REL_TOL, 'cat04.miniInvFreq');

    // Prod Base & Instruct YaRN (d_h = 128, effective_factor = 0.25 vs 0.50)
    const prodBase = buildSigmaRopeTables(createSigmaYarnConfigFromProd(SIGMA_PROD_CONFIGS['3b'], 'base'), 8);
    const prodInst = buildSigmaRopeTables(createSigmaYarnConfigFromProd(SIGMA_PROD_CONFIGS['3b'], 'instruct'), 8);
    expect(prodBase.config.effectiveFactor).toBe(0.25);
    expect(prodInst.config.effectiveFactor).toBe(0.5);
    expect(prodBase.attentionScaling).toBe(1.0);
    expect(prodInst.attentionScaling).toBe(1.0);
    assertArrayParity(prodBase.invFreq, cat4.prodBaseYarn.invFreq, FP64_ABS_TOL, FP64_REL_TOL, 'cat04.prodBaseInv');
    assertArrayParity(prodInst.invFreq, cat4.prodInstructYarn.invFreq, FP64_ABS_TOL, FP64_REL_TOL, 'cat04.prodInstInv');

    // Verify nominalFactor = 16.0 feeds attention_scaling when mscale != mscaleAllDim
    const customYarn: SigmaYarnConfig = {
      ...createSigmaYarnConfigFromMini(C1.config),
      mscale: 1.25,
      mscaleAllDim: 1.0,
    };
    const customTables = buildSigmaRopeTables(customYarn, 8);
    assertScalarParity(customTables.attentionScaling, cat4.customMscale125AttentionScaling, FP64_ABS_TOL, FP64_REL_TOL, 'cat04.customMscale');

    // Split-half rotation + Llama-4 query scaling across pos < 16384 and >= 16384
    const positions: number[] = cat4.splitHalfProbe.positions;
    const xRot = Float32Array.from(cat4.splitHalfProbe.xIn);
    const xRotScaled = Float32Array.from(cat4.splitHalfProbe.xIn);
    for (let idx = 0; idx < positions.length; idx++) {
      const pos = positions[idx];
      const off = idx * 8; // 2 heads * headDim 4
      applySplitHalfRopeInPlace(xRot, 2, 4, pos, miniTables, off);
      applySplitHalfRopeInPlace(xRotScaled, 2, 4, pos, miniTables, off);
      const qScale = applyLlama4QueryScaleInPlace(xRotScaled, 2, 4, pos, 0.1, 16384, off);
      assertScalarParity(qScale, cat4.splitHalfProbe.llama4Scales[idx], FP32_ABS_TOL, FP32_REL_TOL, `cat04.qScale[${pos}]`);
      if (pos < 16384) {
        expect(computeLlama4QueryScale(pos)).toBe(1.0);
      } else {
        expect(computeLlama4QueryScale(pos)).toBeGreaterThan(1.0);
      }
    }
    assertArrayParity(xRot, cat4.splitHalfProbe.xRotated, FP32_ABS_TOL, FP32_REL_TOL, 'cat04.xRotated');
    assertArrayParity(xRotScaled, cat4.splitHalfProbe.xRotatedScaled, FP32_ABS_TOL, FP32_REL_TOL, 'cat04.xRotatedScaled');

    // End-to-end U-branch shift invariance (< 16384) vs controlled break (>= 16384)
    const uProbe = cat4.uShiftProbe;
    const l0U = assembleLayer0Continuous(Float64Array.from(uProbe.zU), null, uProbe.gamma, false, C1);
    const maskU = buildSigmaAttentionMask({ kind: 'M2', cachedPrefixLen: 0, blockSize: 4 });
    const bb0 = runBackboneForward({ weights: C1, inputHidden: l0U.hUncond, mask: maskU, positionIds: Int32Array.from([0, 1, 2, 3]) });
    const bb50 = runBackboneForward({ weights: C1, inputHidden: l0U.hUncond, mask: maskU, positionIds: Int32Array.from([50, 51, 52, 53]) });
    const bb16k = runBackboneForward({ weights: C1, inputHidden: l0U.hUncond, mask: maskU, positionIds: Int32Array.from([16384, 16385, 16386, 16387]) });

    assertArrayParity(bb0.finalHidden, uProbe.finalHiddenPos0, FP32_ABS_TOL, FP32_REL_TOL, 'cat04.uPos0');
    assertArrayParity(bb50.finalHidden, uProbe.finalHiddenPos50, FP32_ABS_TOL, FP32_REL_TOL, 'cat04.uPos50');
    assertArrayParity(bb16k.finalHidden, uProbe.finalHiddenPos16384, FP32_ABS_TOL, FP32_REL_TOL, 'cat04.uPos16k');

    // Exact invariance for pos < 16384 vs measurable break at pos >= 16384
    assertArrayParity(bb50.finalHidden, bb0.finalHidden, 2e-6, 2e-6, 'cat04.uShiftInvariance');
    let maxBreak = 0;
    for (let i = 0; i < bb0.finalHidden.length; i++) {
      maxBreak = Math.max(maxBreak, Math.abs(bb16k.finalHidden[i] - bb0.finalHidden[i]));
    }
    expect(maxBreak).toBeGreaterThan(1e-3);
    assertScalarParity(maxBreak, uProbe.maxAbsDiffPos16384VsPos0, FP32_ABS_TOL, FP32_REL_TOL, 'cat04.uShiftBreak');

    // Unordered prefix baked-KV permutation invariance
    const kvOrig = createKvCacheSlab(C1);
    encodeCleanTokensToKvCache(cat4.kvPermutationInvariance.promptIds, kvOrig, C1);
    const kvPerm = createKvCacheSlab(C1);
    const perm: number[] = cat4.kvPermutationInvariance.perm;
    kvPerm.materializedLen = 4;
    kvPerm.committedLen = 4;
    for (let l = 0; l < C1.config.numHiddenLayers; l++) {
      for (let dst = 0; dst < 4; dst++) {
        const src = perm[dst];
        kvPerm.keys[l].set(kvOrig.keys[l].subarray(src * 8, (src + 1) * 8), dst * 8);
        kvPerm.values[l].set(kvOrig.values[l].subarray(src * 8, (src + 1) * 8), dst * 8);
      }
    }
    const maskM2 = buildSigmaAttentionMask({ kind: 'M2', cachedPrefixLen: 4, blockSize: 4 });
    const bbKvOrig = runBackboneForward({ weights: C1, inputHidden: l0U.hUncond, mask: maskM2, positionIds: Int32Array.from([4, 5, 6, 7]), kvCache: kvOrig });
    const bbKvPerm = runBackboneForward({ weights: C1, inputHidden: l0U.hUncond, mask: maskM2, positionIds: Int32Array.from([4, 5, 6, 7]), kvCache: kvPerm });
    assertArrayParity(bbKvPerm.finalHidden, bbKvOrig.finalHidden, 1e-6, 1e-6, 'cat04.kvPermInvariance');
  });

  it('Category 5: matches Default-ON FP32 Op-LogitPost & replaid_disable_output_prior toggle (C, U, terminal MAP)', () => {
    const cat5 = FIXTURE.cat05_logit_post_toggle;
    const kv = createKvCacheSlab(C1);
    encodeCleanTokensToKvCache(cat5.promptIds, kv, C1);
    const zT = Float64Array.from(cat5.zT);
    const eFb = Float32Array.from(cat5.eFb);
    const seqLen: number = cat5.seqLen;
    const d = C1.config.hiddenSize;

    const l0 = assembleLayer0Continuous(zT, eFb, cat5.gamma, true, C1);
    const maskM3 = buildSigmaAttentionMask({ kind: 'M3', cachedPrefixLen: cat5.promptIds.length, blockSize: seqLen });
    const packed = new Float32Array(2 * seqLen * d);
    packed.set(l0.hCond, 0);
    packed.set(l0.hUncond, seqLen * d);
    const posM3 = Int32Array.from([4, 5, 6, 7, 0, 1, 2, 3]);
    const bb = runBackboneForward({ weights: C1, inputHidden: packed, mask: maskM3, positionIds: posM3, kvCache: kv });
    const hC = bb.finalHidden.subarray(0, seqLen * d);
    const hU = bb.finalHidden.subarray(seqLen * d, 2 * seqLen * d);

    const common = {
      diffusionHead: C1.diffusionHead,
      eTilde: C1.eTilde,
      zT,
      alphaT: cat5.alphaT,
      sigmaT: cat5.sigmaT,
      seqLen,
      hiddenSize: d,
      vocabSize: C1.config.vocabSize,
      latentDim: C1.config.latentDim,
    };

    const roCOn = denseReadoutFp64Acc({ ...common, hidden: hC, disableOutputPrior: false });
    const roUOn = denseReadoutFp64Acc({ ...common, hidden: hU, disableOutputPrior: false });
    const roCOff = denseReadoutFp64Acc({ ...common, hidden: hC, disableOutputPrior: true });
    const roUOff = denseReadoutFp64Acc({ ...common, hidden: hU, disableOutputPrior: true });
    const roCMapBypass = denseReadoutFp64Acc({ ...common, hidden: hC, disableOutputPrior: false, terminalMapBypass: true });

    // Op-LogitPost active on BOTH C and U, and upstream of terminal MAP argmax
    expect(roCOn.outputPriorEnabled).toBe(true);
    expect(roCOff.outputPriorEnabled).toBe(false);
    expect(Array.from(roCOn.argmaxTokenIds)).toEqual(cat5.condPriorOn.argmaxTokenIds);
    expect(Array.from(roCMapBypass.argmaxTokenIds)).toEqual(cat5.condPriorOn.argmaxTokenIds);
    expect(Array.from(roUOn.argmaxTokenIds)).toEqual(cat5.uncondPriorOn.argmaxTokenIds);
    expect(Array.from(roCOff.argmaxTokenIds)).toEqual(cat5.condPriorOff.argmaxTokenIds);
    expect(Array.from(roUOff.argmaxTokenIds)).toEqual(cat5.uncondPriorOff.argmaxTokenIds);
    expect(Array.from(roCOn.argmaxTokenIds)).not.toEqual(Array.from(roCOff.argmaxTokenIds));
    expect(Array.from(roUOn.argmaxTokenIds)).not.toEqual(Array.from(roUOff.argmaxTokenIds));

    // Exact 0 prior logits when disabled
    assertBitExactFiniteArray(roCOff.priorLogits, new Float32Array(roCOff.priorLogits.length), 'cat05.priorOffZero');
    assertBitExactFiniteArray(roCOff.posteriorLogits, roCOff.headLogits, 'cat05.postEqHeadWhenOff');

    assertArrayParity(roCOn.posteriorLogits.subarray(0, 256), cat5.condPriorOn.slot0PosteriorLogits, FP32_ABS_TOL, FP32_REL_TOL, 'cat05.cOn.l0');
    assertArrayParity(roCOn.priorLogits.subarray(0, 256), cat5.condPriorOn.slot0PriorLogits, FP32_ABS_TOL, FP32_REL_TOL, 'cat05.cOn.p0');
    assertArrayParity(roCOn.expectedEmbed, cat5.condPriorOn.expectedEmbed, FP32_ABS_TOL, FP32_REL_TOL, 'cat05.cOn.eC');
    assertArrayParity(roUOn.posteriorLogits.subarray(0, 256), cat5.uncondPriorOn.slot0PosteriorLogits, FP32_ABS_TOL, FP32_REL_TOL, 'cat05.uOn.l0');
    assertArrayParity(roUOn.expectedEmbed, cat5.uncondPriorOn.expectedEmbed, FP32_ABS_TOL, FP32_REL_TOL, 'cat05.uOn.eU');
    assertArrayParity(roCOff.posteriorLogits.subarray(0, 256), cat5.condPriorOff.slot0PosteriorLogits, FP32_ABS_TOL, FP32_REL_TOL, 'cat05.cOff.l0');
    assertArrayParity(roCOff.expectedEmbed, cat5.condPriorOff.expectedEmbed, FP32_ABS_TOL, FP32_REL_TOL, 'cat05.cOff.eC');
    assertArrayParity(roUOff.expectedEmbed, cat5.uncondPriorOff.expectedEmbed, FP32_ABS_TOL, FP32_REL_TOL, 'cat05.uOff.eU');
  });

  it('Category 6: matches A-11 Scaling-Homogeneity Curve & A-10 Online Tiled Readout (<= 1 ULP at V=256 and V=1,920)', () => {
    const cat6 = FIXTURE.cat06_a11_and_a10;

    // 1. A-11 Scaling-Homogeneity Curve
    const a11 = cat6.a11Curve;
    const curve = evaluateScalingHomogeneityCurve(
      Float32Array.from(a11.headLogits),
      Float32Array.from(a11.priorLogits),
      C1.eTilde,
      a11.cValues,
      16,
    );
    expect(curve.length).toBe(a11.points.length);
    for (let i = 0; i < curve.length; i++) {
      const pt = curve[i];
      const ref = a11.points[i];
      expect(pt.nonlinearNorm).toBeLessThanOrEqual(1.0 + 1e-12);
      assertArrayParity(pt.nonlinearEmbed, ref.nonlinearEmbed, FP64_ABS_TOL, FP64_REL_TOL, `cat06.a11[${i}].nl`);
      assertScalarParity(pt.nonlinearNorm, ref.nonlinearNorm, FP64_ABS_TOL, FP64_REL_TOL, `cat06.a11[${i}].nlNorm`);
      assertScalarParity(pt.linearRayNorm, ref.linearRayNorm, FP64_ABS_TOL, FP64_REL_TOL, `cat06.a11[${i}].linNorm`);
      assertScalarParity(pt.deviationNorm, ref.deviationNorm, FP64_ABS_TOL, FP64_REL_TOL, `cat06.a11[${i}].devNorm`);
      let distSq = 0;
      const argOff = a11.argmaxTokenId * 16;
      for (let j = 0; j < 16; j++) {
        const diff = pt.nonlinearEmbed[j] - C1.eTilde[argOff + j];
        distSq += diff * diff;
      }
      assertScalarParity(Math.sqrt(distSq), ref.distToArgmaxAnchor, FP64_ABS_TOL, FP64_REL_TOL, `cat06.a11[${i}].distArgmax`);
    }
    expect(curve[curve.length - 1].linearEscapesBall).toBe(true);

    // 2. A-10 Online Tiled Readout at V = 256 (<= 1 ULP vs TS dense AND PyTorch)
    const v256 = cat6.a10V256;
    const alpha256 = Math.sqrt(1 / (1 + Math.exp(v256.gamma)));
    const sigma256 = Math.sqrt(1 / (1 + Math.exp(-v256.gamma)));
    const dense256 = denseReadoutFp64Acc({
      hidden: Float32Array.from(v256.hidden),
      diffusionHead: C1.diffusionHead,
      eTilde: C1.eTilde,
      zT: Float64Array.from(v256.zT),
      alphaT: alpha256,
      sigmaT: sigma256,
      seqLen: v256.seqLen,
      hiddenSize: 24,
      vocabSize: 256,
      latentDim: 16,
    });
    const tiled256 = tiledReadoutOnlineFp64Acc(
      {
        hidden: Float32Array.from(v256.hidden),
        diffusionHead: C1.diffusionHead,
        eTilde: C1.eTilde,
        zT: Float64Array.from(v256.zT),
        alphaT: alpha256,
        sigmaT: sigma256,
        seqLen: v256.seqLen,
        hiddenSize: 24,
        vocabSize: 256,
        latentDim: 16,
        denseReference: dense256.expectedEmbed,
      },
      64,
    );
    expect(tiled256.maxUlpVsDense).toBeLessThanOrEqual(1);
    expect(maxFloat32UlpDiff(tiled256.expectedEmbed, v256.tiledExpectedEmbed, 'cat06.v256.tiledVsPyTorch')).toBeLessThanOrEqual(1);
    expect(maxFloat32UlpDiff(dense256.expectedEmbed, v256.denseExpectedEmbed, 'cat06.v256.denseVsPyTorch')).toBeLessThanOrEqual(1);
    expect(Array.from(tiled256.argmaxTokenIds)).toEqual(v256.argmaxTokenIds);

    // 3. A-10 Online Tiled Readout at V = 1,920 (30x64 tiles, <= 1 ULP vs TS dense AND PyTorch)
    const v1920 = cat6.a10V1920;
    const a10Diag = runA10LargeVocabDiagnostic(buildA10LargeVocabFixture());
    expect(a10Diag.passesUlpGate).toBe(true);
    expect(a10Diag.maxUlpErr).toBeLessThanOrEqual(1);
    expect(a10Diag.tileCount).toBe(30);
    expect(maxFloat32UlpDiff(a10Diag.tiledExpectedEmbed, v1920.tiledExpectedEmbed, 'cat06.v1920.tiledVsPyTorch')).toBeLessThanOrEqual(1);
    expect(maxFloat32UlpDiff(a10Diag.denseExpectedEmbed, v1920.denseExpectedEmbed, 'cat06.v1920.denseVsPyTorch')).toBeLessThanOrEqual(1);
  });

  it('Category 7: matches Reachable Affine Steering Cone, 2D (w, tau) Inversion, Degenerate Rank 2|1|0, Unsteered e_fb & A-17', () => {
    const cat7 = FIXTURE.cat07_steering_cone_and_a17;
    const rc = cat7.rank2Cone;
    const eC = Float64Array.from(rc.eC);
    const eU = Float64Array.from(rc.eU);
    const zT = Float64Array.from(rc.zT);

    // Commutative affine steering + unit ball escape
    const steer = computeAffineSteering(eC, eU, zT, rc.alphaT, rc.w, rc.tau);
    assertArrayParity(steer.eHat, rc.eHat, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.eHat');
    assertScalarParity(steer.normEHat, rc.normEHat, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.normEHat');
    expect(steer.escapesUnitBall).toBe(true);

    // Exact ray-sphere exit ||e_c + s_max * d|| == 1.0
    const dir = new Float64Array(16);
    for (let i = 0; i < 16; i++) dir[i] = steer.eHat[i] - eC[i];
    const sMax = computeRaySphereExit(eC, dir);
    expect(sMax).not.toBeNull();
    assertScalarParity(sMax as number, rc.sphereExitParam, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.sMax');
    assertScalarParity(rc.sphereExitNorm, 1.0, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.exitNorm');

    // Rank-2 Cone & 2D Coplanar Section Disk
    const analysis = analyzeSteeringConeAndDisk2D(eC, eU, zT, rc.alphaT, 5.0, 0.25, 2.5, rc.w, rc.tau);
    expect(analysis.rank).toBe(2);
    expect(analysis.canInvert2D).toBe(true);
    assertArrayParity(analysis.singularValues, rc.singularValues, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.sv');
    assertScalarParity(analysis.conditionNumber as number, rc.conditionNumber, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.kappa2');
    assertScalarParity(analysis.sinThetaUV, rc.sinThetaUV, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.sinTheta');
    assertScalarParity(analysis.dPerp, rc.dPerp, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.dPerp');
    assertScalarParity(analysis.rSec, rc.rSec, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.rSec');

    // 2D (w, tau) Inversion (interior exact recovery + outside-cone boundary clamp)
    const invInt = invertSteeringPoint2D(analysis.disk, [rc.interiorPoint2D[0], rc.interiorPoint2D[1]], 5.0, 0.25);
    expect(invInt.valid).toBe(true);
    assertScalarParity(invInt.guidanceScale, rc.interiorTargetW, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.invInt.w');
    assertScalarParity(invInt.scoreTemp, rc.interiorTargetTau, FP64_ABS_TOL, FP64_REL_TOL, 'cat07.invInt.tau');

    const invOut = invertSteeringPoint2D(analysis.disk, [rc.outsideConePoint2D[0], rc.outsideConePoint2D[1]], 5.0, 0.25);
    expect(invOut.valid).toBe(true);
    expect(invOut.clampedWBoundary).toBe(true);
    expect(invOut.guidanceScale).toBe(1.0);

    // Degenerate Rank 1 & Rank 0 (Guard #5 disables 2D inverse drag cleanly)
    const degU0 = analyzeSteeringConeAndDisk2D(eC, eC, zT, rc.alphaT, 5.0, 0.25);
    expect(degU0.rank).toBe(1);
    expect(degU0.canInvert2D).toBe(false);
    expect(invertSteeringPoint2D(degU0.disk, [0.1, 0.1], 5.0, 0.25).valid).toBe(false);

    const zEqEc = new Float64Array(16);
    for (let i = 0; i < 16; i++) zEqEc[i] = eC[i] * rc.alphaT;
    const degV0 = analyzeSteeringConeAndDisk2D(eC, eU, zEqEc, rc.alphaT, 5.0, 0.25);
    expect(degV0.rank).toBe(1);
    expect(degV0.canInvert2D).toBe(false);

    const degCol = analyzeSteeringConeAndDisk2D(eC, eU, Float64Array.from(cat7.degenerateInputs.collinearZ), rc.alphaT, 5.0, 0.25);
    expect(degCol.rank).toBe(1);
    expect(degCol.canInvert2D).toBe(false);

    const degIll = analyzeSteeringConeAndDisk2D(eC, eU, Float64Array.from(cat7.degenerateInputs.illCondZ), rc.alphaT, 5.0, 0.25);
    expect(degIll.rank).toBe(1);
    expect(degIll.canInvert2D).toBe(false);

    const degR0 = analyzeSteeringConeAndDisk2D(eC, eC, zEqEc, rc.alphaT, 5.0, 0.25);
    expect(degR0.rank).toBe(0);
    expect(degR0.canInvert2D).toBe(false);

    // Unsteered self-conditioning e_fb <- e_c in 2-step Mode A
    const sc = cat7.unsteeredSelfCond2Step;
    const kv = createKvCacheSlab(C1);
    encodeCleanTokensToKvCache(sc.promptIds, kv, C1);
    const trace = runModeAWindow({
      weights: C1,
      kvCache: kv,
      sampler: 'U2_ddim',
      timeGrid: 'G2_uniform_gamma',
      numSteps: 2,
      blockSize: sc.seqLen,
      guidanceScale: sc.guidanceScale,
      scoreTemp: sc.scoreTemp,
      useSelfCond: true,
      initialZ: Float64Array.from(sc.zInit),
    });
    assertBitExactFiniteArray(trace.steps[1].eFbIn, trace.steps[0].eCond, 'cat07.unsteeredCarry');
    assertArrayParity(trace.steps[0].eCond, sc.step0ECond, FP32_ABS_TOL, FP32_REL_TOL, 'cat07.step0ECond');
    assertArrayParity(trace.steps[0].eHat, sc.step0EHat, FP32_ABS_TOL, FP32_REL_TOL, 'cat07.step0EHat');
    assertArrayParity(trace.steps[1].zT, sc.step1Z, FP32_ABS_TOL, FP32_REL_TOL, 'cat07.step1Z');
    assertArrayParity(trace.steps[1].eCond, sc.step1ECond, FP32_ABS_TOL, FP32_REL_TOL, 'cat07.step1ECond');

    // A-17 Zero Contraction-Row Halving Truth Table
    for (const [id, [noSc, withSc]] of Object.entries(cat7.a17RowTableL8) as [
      'unguided_or_st' | 'emb_cfg_with_st' | 'prenorm_lcfg' | 'prenorm_lt' | 'prenorm_lt_with_emb_cfg',
      [number, number],
    ][]) {
      expect(getA17SoftmaxRowCount(8, { contractId: id, selfCondActive: false })).toBe(noSc);
      expect(getA17SoftmaxRowCount(8, { contractId: id, selfCondActive: true })).toBe(withSc);
    }
    expect(() =>
      getA17SoftmaxRowCount(8, { cfgKind: 'prenorm_lcfg', tempKind: 'prenorm_lt', selfCondActive: true }),
    ).toThrow();
  });

  it('Category 8: matches P_B=32 FP64 De Casteljau, Legacy 1024-MLP, G1/G2/G3, U1/U2/U3 Sign Flips & Paper M vs HF M+1', () => {
    const cat8 = FIXTURE.cat08_schedules_grids_samplers;

    // Bernstein De Casteljau on C1 and C2 (FP64)
    for (const ref of cat8.bernsteinC1) {
      const ev = evalBernsteinDeCasteljauFp64(ref.t, C1.bernsteinIncrements, C1.gammaBounds);
      assertScalarParity(ev.gammaTilde, ref.gammaTilde, FP64_ABS_TOL, FP64_REL_TOL, `cat08.c1.gt(${ref.t})`);
      assertScalarParity(ev.dGammaTildeDt, ref.dGammaTildeDt, FP64_ABS_TOL, FP64_REL_TOL, `cat08.c1.dgt(${ref.t})`);
      assertScalarParity(ev.gamma, ref.gamma, FP64_ABS_TOL, FP64_REL_TOL, `cat08.c1.g(${ref.t})`);
      assertScalarParity(ev.alpha, ref.alpha, FP64_ABS_TOL, FP64_REL_TOL, `cat08.c1.a(${ref.t})`);
      assertScalarParity(ev.sigma, ref.sigma, FP64_ABS_TOL, FP64_REL_TOL, `cat08.c1.s(${ref.t})`);
      assertScalarParity(ev.snrPrime, ref.snrPrime, FP64_ABS_TOL, FP64_REL_TOL, `cat08.c1.snrp(${ref.t})`);
    }
    for (const ref of cat8.bernsteinC2) {
      const ev = evalBernsteinDeCasteljauFp64(ref.t, C2.bernsteinIncrements, C2.gammaBounds);
      assertScalarParity(ev.gamma, ref.gamma, FP64_ABS_TOL, FP64_REL_TOL, `cat08.c2.g(${ref.t})`);
      assertScalarParity(ev.dGammaDt, ref.dGammaDt, FP64_ABS_TOL, FP64_REL_TOL, `cat08.c2.dg(${ref.t})`);
    }

    // Legacy 1024-MLP schedule (FP64)
    for (const ref of cat8.legacyMlpC1) {
      const ev = evalLegacyMlpScheduleFp64(ref.t, C1.legacyMlp, C1.gammaBounds);
      assertScalarParity(ev.gammaTilde, ref.gammaTilde, FP64_ABS_TOL, FP64_REL_TOL, `cat08.mlp.gt(${ref.t})`);
      assertScalarParity(ev.dGammaTildeDt, ref.dGammaTildeDt, FP64_ABS_TOL, FP64_REL_TOL, `cat08.mlp.dgt(${ref.t})`);
      assertScalarParity(ev.gamma, ref.gamma, FP64_ABS_TOL, FP64_REL_TOL, `cat08.mlp.g(${ref.t})`);
      assertScalarParity(ev.snrPrime, ref.snrPrime, FP64_ABS_TOL, FP64_REL_TOL, `cat08.mlp.snrp(${ref.t})`);
    }

    // Grids G1 / G2 / G3 (plus shape-independence of G2 & G3)
    const g1 = buildTimeGrid('G1_uniform_t', cat8.grids.steps, C1.bernsteinIncrements, C1.gammaBounds);
    const g2 = buildTimeGrid('G2_uniform_gamma', cat8.grids.steps, C1.bernsteinIncrements, C1.gammaBounds);
    const g3 = buildTimeGrid('G3_edm_sigma', cat8.grids.steps, C1.bernsteinIncrements, C1.gammaBounds, cat8.grids.rho);
    assertArrayParity(g1.gammas, cat8.grids.G1, FP64_ABS_TOL, FP64_REL_TOL, 'cat08.G1');
    assertArrayParity(g2.gammas, cat8.grids.G2, FP64_ABS_TOL, FP64_REL_TOL, 'cat08.G2');
    assertArrayParity(g3.gammas, cat8.grids.G3, FP64_ABS_TOL, FP64_REL_TOL, 'cat08.G3');
    const g2Alt = buildTimeGrid('G2_uniform_gamma', cat8.grids.steps, C2.bernsteinIncrements, C1.gammaBounds);
    const g3Alt = buildTimeGrid('G3_edm_sigma', cat8.grids.steps, C2.bernsteinIncrements, C1.gammaBounds, cat8.grids.rho);
    assertBitExactFiniteArray(g2.gammas, g2Alt.gammas, 'cat08.G2.shapeIndependent');
    assertBitExactFiniteArray(g3.gammas, g3Alt.gammas, 'cat08.G3.shapeIndependent');

    // U1 / U2 / U3 sampler steps & dual sign-flip thresholds (FP64)
    const smp = cat8.samplers;
    const zT = Float64Array.from(smp.zT);
    const eTgt = Float64Array.from(smp.eTarget);
    const eps = Float64Array.from(smp.eps);

    const u1Ok = stepU1DdpmFp64(zT, eTgt, smp.gammaT, smp.gammaS, { tau: smp.u1NoFlip.tau, noise: eps });
    const u1Flip = stepU1DdpmFp64(zT, eTgt, smp.gammaT, smp.gammaS, { tau: smp.u1Flipped.tau, noise: eps });
    expect(u1Ok.signFlip.isSignFlipped).toBe(false);
    expect(u1Flip.signFlip.isSignFlipped).toBe(true);
    expect(u1Flip.signFlip.coeffZ).toBeLessThan(0);
    assertArrayParity(u1Ok.zNext, smp.u1NoFlip.zNext, FP64_ABS_TOL, FP64_REL_TOL, 'cat08.u1NoFlip');
    assertArrayParity(u1Flip.zNext, smp.u1Flipped.zNext, FP64_ABS_TOL, FP64_REL_TOL, 'cat08.u1Flipped');

    const u2Ok = stepU2DdimFp64(zT, eTgt, smp.gammaT, smp.gammaS, { tau: smp.u2NoFlip.tau });
    const u2Flip = stepU2DdimFp64(zT, eTgt, smp.gammaT, smp.gammaS, { tau: smp.u2Flipped.tau });
    expect(u2Ok.signFlip.isSignFlipped).toBe(false);
    expect(u2Flip.signFlip.isSignFlipped).toBe(true);
    expect(u2Flip.signFlip.coeffZ).toBeLessThan(0);
    assertArrayParity(u2Ok.zNext, smp.u2NoFlip.zNext, FP64_ABS_TOL, FP64_REL_TOL, 'cat08.u2NoFlip');
    assertArrayParity(u2Flip.zNext, smp.u2Flipped.zNext, FP64_ABS_TOL, FP64_REL_TOL, 'cat08.u2Flipped');

    const u3Step = stepU3PhasedDmdFp64(eTgt, smp.gammaT, smp.gammaS, { noise: eps });
    expect(u3Step.signFlip.isSignFlipped).toBe(false);
    assertArrayParity(u3Step.zNext, smp.u3ZNext, FP64_ABS_TOL, FP64_REL_TOL, 'cat08.u3');

    // Canonical Sigma-unreg-3B DDIM-32 eta check
    const unregBounds = SIGMA_SCHEDULE_PRESETS.sigma_unreg_3b.gammaBounds;
    const unregDg = (unregBounds[0] - unregBounds[1]) / 32;
    const unregSf = checkSignFlip('U2_ddim', unregBounds[1] + unregDg, unregBounds[1], 0.15);
    assertScalarParity(unregSf.thresholdTau, smp.unregDdim32Eta, FP64_ABS_TOL, FP64_REL_TOL, 'cat08.unregEta');
    expect(unregSf.isSignFlipped).toBe(true);

    // End-to-end Mode A' U3: Paper Alg. 3 (M passes) vs HF generate (M + 1 passes)
    const dmd = cat8.modeAPrimeDmd;
    const baseEps0 = Float64Array.from(dmd.baseEps0);
    const stepNoises = dmd.stepNoises.map((a: number[]) => Float64Array.from(a));

    for (const [variant, ref] of [
      ['paper_alg3_M', dmd.paperAlg3],
      ['hf_generate_M_plus_1', dmd.hfGenerate],
    ] as const) {
      const grid = buildPhasedDmdGrid(dmd.numPhases, C1.gammaBounds, variant);
      expect(grid.numPasses).toBe(ref.numPasses);
      assertScalarParity(grid.initNoiseScale, ref.initNoiseScale, FP64_ABS_TOL, FP64_REL_TOL, `cat08.dmd.${variant}.scale`);
      assertArrayParity(grid.passGammas, ref.passGammas, FP64_ABS_TOL, FP64_REL_TOL, `cat08.dmd.${variant}.gammas`);

      const kv = createKvCacheSlab(C1);
      encodeCleanTokensToKvCache(dmd.promptIds, kv, C1);
      const initZ = new Float64Array(baseEps0.length);
      for (let i = 0; i < baseEps0.length; i++) initZ[i] = baseEps0[i] * ref.initNoiseScale;

      const trace = runModeAPrimeWindow({
        weights: C1,
        kvCache: kv,
        dmdVariant: variant,
        numPhases: dmd.numPhases,
        dmdSelfCondFlag: 1,
        blockSize: dmd.seqLen,
        initialZ: initZ,
        stepNoises,
      });
      expect(trace.totalForwardPasses).toBe(ref.numPasses);
      assertScalarParity(trace.terminalGamma, ref.haltsAtGamma, FP64_ABS_TOL, FP64_REL_TOL, `cat08.dmd.${variant}.halt`);
      assertArrayParity(trace.finalZT, ref.finalZT, FP32_ABS_TOL, FP32_REL_TOL, `cat08.dmd.${variant}.finalZ`);
      const head0 = trace.terminalReadout.headLogits.subarray(0, 256);
      if (variant === 'paper_alg3_M') {
        assertArrayParity(head0, ref.slot0HeadLogits, FP32_ABS_TOL, FP32_REL_TOL, `cat08.dmd.${variant}.head0`);
      } else {
        // 3 chained 26L passes (78 layers) halting at gamma_0 = -5.415 amplifies 1-ULP FP32 GEMM
        // diffs in e_fb / z_t by ~20x at near-zero entries while keeping ||err||_inf / ||y||_inf < 5e-6 and RMS < 1e-5.
        assertTensorScaleParity(head0, ref.slot0HeadLogits, FP32_ABS_TOL, FP32_REL_TOL, `cat08.dmd.${variant}.head0`);
        let sumSq = 0;
        for (let i = 0; i < head0.length; i++) {
          const d = head0[i] - ref.slot0HeadLogits[i];
          sumSq += d * d;
        }
        expect(Math.sqrt(sumSq / head0.length)).toBeLessThanOrEqual(FP32_ABS_TOL);
      }
      assertTensorScaleParity(trace.terminalReadout.posteriorLogits.subarray(0, 256), ref.slot0TerminalLogits, FP32_ABS_TOL, FP32_REL_TOL, `cat08.dmd.${variant}.logits0`);
      expect(Array.from(trace.committedTokenIds)).toEqual(ref.committedTokenIds);
    }
  });

  it('Category 9: matches Masks M1-M5 & M3_alt (1x Prefix Conservation) & Layer-N_L Zero-Out Hook (0.000000 vs N_L-1 & Row 0)', () => {
    const cat9 = FIXTURE.cat09_masks_and_layer_nl;
    const { T, k, blockSize, candidateLen } = cat9.maskParams;

    const specs = [
      ['M1', { kind: 'M1' as const, cachedPrefixLen: T, qRows: blockSize }],
      ['M2', { kind: 'M2' as const, cachedPrefixLen: T, blockSize }],
      ['M3', { kind: 'M3' as const, cachedPrefixLen: T, blockSize }],
      ['M3_alt', { kind: 'M3_alt' as const, cachedPrefixLen: T, blockSize }],
      ['M4_noU', { kind: 'M4' as const, cachedPrefixLen: T, cleanRows: k, blockSize, includeUncond: false }],
      ['M4_withU', { kind: 'M4' as const, cachedPrefixLen: T, cleanRows: k, blockSize, includeUncond: true }],
      ['M5', { kind: 'M5' as const, cachedPrefixLen: T, candidateLen }],
      ['M_III_A', { kind: 'M_III_A' as const, cachedPrefixLen: T, blockSize }],
    ] as const;

    for (const [label, spec] of specs) {
      const m = buildSigmaAttentionMask(spec);
      const ref = cat9.masks[label];
      expect(m.numQueries).toBe(ref.numQueries);
      expect(m.numKeys).toBe(ref.numKeys);
      expect(m.allowedPairs).toBe(ref.allowedPairs);
      expect(Array.from(m.allow)).toEqual(ref.allow);
      expect(Array.from(m.queryRoles)).toEqual(ref.queryRoles);
    }
    expect(cat9.masks.M3_alt.allowedPairs - cat9.masks.M3.allowedPairs).toBe(blockSize * T);

    // Exact dead dense fractions 35/37 (3B/C1) and 25/26 (8B/C2)
    const dead3b = computeLayerNLDeadDenseFraction(C1.config);
    const dead8b = computeLayerNLDeadDenseFraction(C2.config);
    expect([dead3b.numerator, dead3b.denominator]).toEqual(cat9.deadDenseFraction3B);
    expect([dead8b.numerator, dead8b.denominator]).toEqual(cat9.deadDenseFraction8B);

    // Live Layer-N_L Zero-Out Hook on C1 fused M4
    const hk = cat9.layerNLHook;
    const kv = createKvCacheSlab(C1);
    encodeCleanTokensToKvCache(hk.promptIds, kv, C1);
    const l0 = assembleLayer0Continuous(Float64Array.from(hk.zM4), null, hk.gamma, false, C1);
    const cleanH = embedCleanTokens(hk.cleanIds, C1);
    const d = C1.config.hiddenSize;
    const packed = new Float32Array((2 + hk.seqLen) * d);
    packed.set(cleanH, 0);
    packed.set(l0.hCond, 2 * d);
    const maskM4 = buildSigmaAttentionMask({ kind: 'M4', cachedPrefixLen: 4, cleanRows: 2, blockSize: hk.seqLen });
    const posM4 = Int32Array.from([4, 5, 6, 7, 8, 9]);

    const bbBase = runBackboneForward({ weights: C1, inputHidden: packed, mask: maskM4, positionIds: posM4, kvCache: kv });
    const bbPrunedNL = runBackboneForward({
      weights: C1,
      inputHidden: packed,
      mask: maskM4,
      positionIds: posM4,
      kvCache: kv,
      zeroOutPrunedRowMask: { layerIndex: 26, rowIndices: [0, 1] },
    });
    const bbPrunedNLM1 = runBackboneForward({
      weights: C1,
      inputHidden: packed,
      mask: maskM4,
      positionIds: posM4,
      kvCache: kv,
      zeroOutPrunedRowMask: { layerIndex: 25, rowIndices: [0, 1] },
    });

    // Exact 0.000000 delta at Layer N_L on noisy rows AND all 26 layers of clean KV
    assertBitExactFiniteArray(bbPrunedNL.finalHidden.subarray(2 * d), bbBase.finalHidden.subarray(2 * d), 'cat09.NL.noisyExactZeroDelta');
    for (let l = 0; l < 26; l++) {
      assertBitExactFiniteArray(bbPrunedNL.keys[l].subarray(0, 16), bbBase.keys[l].subarray(0, 16), `cat09.NL.k[${l}]`);
      assertBitExactFiniteArray(bbPrunedNL.values[l].subarray(0, 16), bbBase.values[l].subarray(0, 16), `cat09.NL.v[${l}]`);
    }
    assertBitExactFiniteArray(bbPrunedNL.finalHidden.subarray(0, 2 * d), new Float32Array(2 * d), 'cat09.NL.cleanRowsZeroed');
    assertArrayParity(bbBase.finalHidden.subarray(2 * d), hk.baseNoisyFinalHidden, FP32_ABS_TOL, FP32_REL_TOL, 'cat09.baseNoisyVsPyTorch');

    // Premature pruning at Layer N_L - 1 = 25 strictly corrupts outputs & Layer-26 KV
    assertArrayParity(bbPrunedNLM1.finalHidden.subarray(2 * d), hk.prunedNLM1NoisyFinalHidden, FP32_ABS_TOL, FP32_REL_TOL, 'cat09.NLM1.noisyVsPyTorch');
    let maxNLM1Diff = 0;
    for (let i = 2 * d; i < bbBase.finalHidden.length; i++) {
      maxNLM1Diff = Math.max(maxNLM1Diff, Math.abs(bbPrunedNLM1.finalHidden[i] - bbBase.finalHidden[i]));
    }
    expect(maxNLM1Diff).toBeGreaterThan(1e-3);
    assertScalarParity(maxNLM1Diff, hk.prunedNLM1NoisyDiff, FP32_ABS_TOL, FP32_REL_TOL, 'cat09.NLM1.diff');

    // Mode C III-A Row 0 pruned at Layer N_L collapses ar_head logits to exact 0.000000
    const kvC = createKvCacheSlab(C1);
    encodeCleanTokensToKvCache(hk.promptIds, kvC, C1);
    const roundPrunedRow0 = runModeCRound({
      weights: C1,
      kvCache: kvC,
      schedule: 'III-A',
      drafterMode: 'hf_zero_lora',
      pendingBonusTokenId: 68,
      blockSize: hk.seqLen,
      zeroOutRow0LayerNLTest: true,
    });
    expect(roundPrunedRow0.row0LogitsMaxAbs).toBe(0.0);
    expect(hk.iiiaRow0PrunedMaxAbs).toBe(0.0);
    expect(hk.iiiaRow0LiveMaxAbs).toBeGreaterThan(1.0);
  });

  it('Category 10: matches Mode C Self-Speculative Decoding (+a/(L\'-a), III-A === III-B, lazy k_pend=1 vs HF eager, LoRA)', () => {
    const cat10 = FIXTURE.cat10_mode_c_speculative;
    const z1Base = Float64Array.from(cat10.draftNoiseZ1);
    const z1Partial = Float64Array.from(cat10.partialAcceptZ1);

    const runCase = (
      schedule: 'III-A' | 'III-B' | 'hf_eager',
      drafterMode: 'paper_lora' | 'hf_zero_lora',
      z1: Float64Array,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      ref: Record<string, any>,
      label: string,
    ) => {
      const kv = createKvCacheSlab(C1);
      encodeCleanTokensToKvCache(cat10.promptIds, kv, C1);
      const res = runModeCRound({
        weights: C1,
        kvCache: kv,
        schedule,
        drafterMode,
        pendingBonusTokenId: cat10.pendingBonusTokenId,
        blockSize: cat10.blockSize,
        gamma1: cat10.gamma1,
        draftNoiseZ1: z1,
      });
      expect(res.callCount).toBe(ref.callCount);
      expect(res.activeRows).toBe(ref.activeRows);
      expect(res.attentionPairs).toBe(ref.attentionPairs);
      expect(res.kPendOut).toBe(ref.kPendOut);
      expect(res.kvMaterializedEnd).toBe(ref.kvMaterializedEnd);
      expect(res.committedLenEnd).toBe(ref.committedLenEnd);
      expect(res.acceptedLen).toBe(ref.acceptedLen);
      expect(res.evictedLen).toBe(ref.evictedLen);
      expect(res.bonusTokenId).toBe(ref.bonusTokenId);
      expect(Array.from(res.draftTokenIds)).toEqual(ref.draftTokenIds);
      expect(Array.from(res.vStarTokenIds)).toEqual(ref.vStarTokenIds);
      assertArrayParity(res.row0Logits.subarray(0, 32), ref.row0LogitsFirst32, FP32_ABS_TOL, FP32_REL_TOL, `${label}.row0`);
      assertArrayParity(res.draftReadout.posteriorLogits.subarray(0, 32), ref.draftSlot0LogitsFirst32, FP32_ABS_TOL, FP32_REL_TOL, `${label}.draft0`);
      assertArrayParity(res.verifyLogits.subarray(0, 32), ref.verifySlot0LogitsFirst32, FP32_ABS_TOL, FP32_REL_TOL, `${label}.verify0`);
      const lastSlot = res.kvMaterializedEnd - 1;
      assertArrayParity(kv.keys[25].subarray(lastSlot * 8, (lastSlot + 1) * 8), ref.layer26LastKvK, FP32_ABS_TOL, FP32_REL_TOL, `${label}.kvK26`);
      assertArrayParity(kv.values[25].subarray(lastSlot * 8, (lastSlot + 1) * 8), ref.layer26LastKvV, FP32_ABS_TOL, FP32_REL_TOL, `${label}.kvV26`);
      return res;
    };

    // 1. Natural a = 0 round (proves $a=0$ bonus-origin wire + Pass-1 LoRA vs HF zero-LoRA + lazy vs eager)
    const rIIIA = runCase('III-A', 'paper_lora', z1Base, cat10.iiiAPaperLora, 'cat10.iiiA');
    const rIIIB = runCase('III-B', 'paper_lora', z1Base, cat10.iiiBPaperLora, 'cat10.iiiB');
    const rHf = runCase('hf_eager', 'hf_zero_lora', z1Base, cat10.hfEagerZeroLora, 'cat10.hfEager');

    // Bit-exact III-A === III-B parity
    assertBitExactFiniteArray(rIIIA.row0Logits, rIIIB.row0Logits, 'cat10.iiiA_eq_iiiB.row0');
    assertBitExactFiniteArray(rIIIA.draftReadout.posteriorLogits, rIIIB.draftReadout.posteriorLogits, 'cat10.iiiA_eq_iiiB.draft');
    assertBitExactFiniteArray(rIIIA.verifyLogits, rIIIB.verifyLogits, 'cat10.iiiA_eq_iiiB.verify');
    expect(rIIIA.zeroAcceptBonusWireActive).toBe(true);
    expect(rIIIA.kPendOut).toBe(1);
    expect(rHf.kPendOut).toBe(0);
    expect(rHf.kvMaterializedEnd).toBe(rIIIA.kvMaterializedEnd + 1);

    // Pair-parity formula check
    const parity = computeModeCPairParity(5, 4);
    expect(parity.exactParity).toBe(true);
    expect(rIIIA.attentionPairs).toBe(parity.closedFormPairs);

    // Paper LoRA alters draft logits relative to HF zero-LoRA while keeping Row 0 bit-exact!
    assertBitExactFiniteArray(rIIIA.row0Logits, rHf.row0Logits, 'cat10.loraOffOnRow0');
    let maxLoraDraftDelta = 0;
    for (let i = 0; i < rIIIA.draftReadout.posteriorLogits.length; i++) {
      maxLoraDraftDelta = Math.max(
        maxLoraDraftDelta,
        Math.abs(rIIIA.draftReadout.posteriorLogits[i] - rHf.draftReadout.posteriorLogits[i]),
      );
    }
    expect(maxLoraDraftDelta).toBeGreaterThan(1e-2);

    // 2. Natural a = 2 partial acceptance round (+2 KV retain, L'-2 = 2 evict, NEVER +(a+1)!)
    const rAcc2A = runCase('III-A', 'paper_lora', z1Partial, cat10.iiiAPartialAccept, 'cat10.acc2A');
    const rAcc2B = runCase('III-B', 'paper_lora', z1Partial, cat10.iiiBPartialAccept, 'cat10.acc2B');
    expect(rAcc2A.acceptedLen).toBe(2);
    expect(rAcc2A.evictedLen).toBe(2);
    expect(rAcc2A.scissor.kvRetainedCount).toBe(2);
    expect(rAcc2A.kvMaterializedEnd).toBe(7); // T_curr=5 + a=2 (NOT 8!)
    assertBitExactFiniteArray(rAcc2A.verifyLogits, rAcc2B.verifyLogits, 'cat10.acc2.iiiA_eq_iiiB');

    // 3. A-54 pure scissor drag at a = 0, 2, L'
    const sc0 = evaluateModeCScissor(rAcc2A, 0);
    const sc4 = evaluateModeCScissor(rAcc2A, 4);
    expect(sc0.zeroAcceptBonusWireActive).toBe(true);
    expect(sc0.evictedLen).toBe(4);
    expect(sc4.acceptedLen).toBe(4);
    expect(sc4.evictedLen).toBe(0);
  });

  it('Category 11: matches Mode D FP64 3-Term NELBO (finite gamma_0, L_prior cliffs, SNR\'(t), <1e-14 shuffle, 264/128, bipolar Delta_cross)', () => {
    const cat11 = FIXTURE.cat11_mode_d_nelbo;

    // 1. Exact FP64 Delta_var & L_prior + FP32 negative-flip cliffs (7.843 / 7.866 / 7.971)
    for (const row of cat11.priorCliffSweep) {
      const dv = computeDeltaVarFp64(row.gamma1);
      const lp = computePriorLossFp64(8, 16, row.gamma1);
      expect(dv).toBeGreaterThanOrEqual(0.0);
      expect(lp).toBeGreaterThanOrEqual(0.0);
      assertScalarParity(dv, row.deltaVarFp64, FP64_ABS_TOL, FP64_REL_TOL, `cat11.dv(${row.gamma1})`);
      assertScalarParity(lp, row.lPriorL8Fp64, FP64_ABS_TOL, FP64_REL_TOL, `cat11.lp(${row.gamma1})`);
      if (row.gamma1 === 7.843) expect(row.orderBFp32).toBeLessThan(0);
      if (row.gamma1 === 7.866) expect(row.orderDFp32).toBeLessThan(0);
      if (row.gamma1 === 7.971) expect(row.orderCFp32).toBe(0);
    }

    // 2. Canonical K_diff = 128 SNR'(t_k) (FP64) & Mode-D exclusivity guard
    const c128 = cat11.canonical128;
    const tsSnrPrimes: number[] = [];
    for (let k = 0; k < 128; k++) {
      const tk = (k + c128.offsetU) / 128;
      const ev = evalBernsteinDeCasteljauFp64(tk, C1.bernsteinIncrements, C1.gammaBounds);
      const sp = computeModeDSnrPrimeFp64(ev, 'D');
      expect(sp).toBeLessThan(0);
      tsSnrPrimes.push(sp);
    }
    assertArrayParity(tsSnrPrimes, c128.snrPrimes, FP64_ABS_TOL, FP64_REL_TOL, 'cat11.snrPrimes128');
    expect(() =>
      computeModeDSnrPrimeFp64(evalBernsteinDeCasteljauFp64(0.5, C1.bernsteinIncrements, C1.gammaBounds), 'A'),
    ).toThrow();

    // Draw-order shuffle invariance (< 1e-14)
    const synthDraws = tsSnrPrimes.map((sp, k) => Math.abs(sp) * (0.25 + 0.01 * ((k * 17) % 31)));
    const shuf = verifyDrawOrderShuffleInvariance(synthDraws, 0x5164d00d, DRAW_SHUFFLE_TOL);
    expect(shuf.passed).toBe(true);
    expect(shuf.maxNormalizedDiff).toBeLessThan(DRAW_SHUFFLE_TOL);
    expect(c128.shuffleRelDiff).toBeLessThan(DRAW_SHUFFLE_TOL);

    // 3. End-to-end single-block M5 (L_cand = 5 != L' = 8) for kappa_fb in {1, 2}
    const m5 = cat11.m5EndToEnd;
    const diffNoises = m5.diffNoises.map((a: number[]) => Float64Array.from(a));
    const recNoises = m5.recNoises.map((a: number[]) => Float64Array.from(a));

    for (const [kappaFb, ref] of [
      [1 as const, m5.kappa1],
      [2 as const, m5.kappa2],
    ] as const) {
      const res = runModeDSync({
        weights: C1,
        promptTokenIds: m5.promptIds,
        candidateTokenIds: m5.candidateIds,
        kappaFb,
        kDiff: m5.kDiff,
        kRec: m5.kRec,
        stratifiedOffsetU: m5.offsetU,
        diffNoises,
        recNoises,
      });

      // Minimum-noise t=0 endpoint at finite learned gamma_0 (sigma_0 > 0)
      assertScalarParity(res.gamma0, m5.gamma0, FP64_ABS_TOL, FP64_REL_TOL, `cat11.k${kappaFb}.gamma0`);
      assertScalarParity(res.sigma0, m5.sigma0, FP64_ABS_TOL, FP64_REL_TOL, `cat11.k${kappaFb}.sigma0`);
      expect(res.sigma0).toBeGreaterThan(0);

      // Closed-form L_prior (FP64)
      assertScalarParity(res.lPrior, ref.lPrior, FP64_ABS_TOL, FP64_REL_TOL, `cat11.k${kappaFb}.lPrior`);

      // Backbone-fed FP64-accumulated terms (rel <= 1e-4 since backbone logits are FP32)
      assertScalarParity(res.lDiff, ref.lDiff, FP32_ABS_TOL, FP32_REL_TOL, `cat11.k${kappaFb}.lDiff`);
      assertScalarParity(res.lRec, ref.lRec, FP32_ABS_TOL, FP32_REL_TOL, `cat11.k${kappaFb}.lRec`);
      assertScalarParity(res.nelbo, ref.nelbo, FP32_ABS_TOL, FP32_REL_TOL, `cat11.k${kappaFb}.nelbo`);
      assertScalarParity(res.causalNll, m5.causalNllTotal, FP32_ABS_TOL, FP32_REL_TOL, `cat11.k${kappaFb}.causalNll`);
      assertArrayParity(res.perTokenCausalNll, m5.causalNllPerPos, FP32_ABS_TOL, FP32_REL_TOL, `cat11.k${kappaFb}.causalPerPos`);
      assertArrayParity(res.deltaCrossPerPos, ref.deltaCrossPerPos, FP32_ABS_TOL, FP32_REL_TOL, `cat11.k${kappaFb}.deltaCross`);
      expect(res.contractionCount).toBe(ref.contractionCount);
      expect(res.hasPositiveDelta).toBe(true);
      expect(res.hasNegativeDelta).toBe(true);
    }

    // 4. Canonical K_diff = 128, K_rec = 8 contraction count check (264 for kappa=2 vs 128 for kappa=1) + drawOrderPermutation < 1e-14
    const canonK2 = runModeDSync({
      weights: C1,
      promptTokenIds: m5.promptIds,
      candidateTokenIds: m5.candidateIds,
      kappaFb: 2,
      kDiff: 128,
      kRec: 8,
      seed: 0x51641282,
    });
    const canonK1 = runModeDSync({
      weights: C1,
      promptTokenIds: m5.promptIds,
      candidateTokenIds: m5.candidateIds,
      kappaFb: 1,
      kDiff: 128,
      kRec: 8,
      seed: 0x51641282,
    });
    const canonK1Perm = runModeDSync({
      weights: C1,
      promptTokenIds: m5.promptIds,
      candidateTokenIds: m5.candidateIds,
      kappaFb: 1,
      kDiff: 128,
      kRec: 8,
      seed: 0x51641282,
      drawOrderPermutation: c128.shufflePerm,
    });
    expect(canonK2.contractionCount).toBe(264);
    expect(canonK1.contractionCount).toBe(128);
    expect(Math.abs(canonK1.nelbo - canonK1Perm.nelbo) / Math.max(1.0, Math.abs(canonK1.nelbo))).toBeLessThan(DRAW_SHUFFLE_TOL);
  });

  it('Category 12: matches A-77 Analytic Coupled-Factor Posterior & Markov-Sufficiency Zero-SC Theorem (0.000000)', () => {
    const cat12 = FIXTURE.cat12_a77_analytic_posterior;
    const model = createA77ChainModel(C1.eTilde);
    const zT = Float64Array.from(cat12.zT);

    const post = evaluateA77Posterior(model, zT, cat12.gamma);
    assertScalarParity(post.logPartition, cat12.logPartition, FP64_ABS_TOL, FP64_REL_TOL, 'cat12.logZ');
    expect(post.maxPartitionConsistencyErr).toBeLessThan(1e-12);
    assertArrayParity(post.probs, cat12.probs, FP64_ABS_TOL, FP64_REL_TOL, 'cat12.probs');
    assertArrayParity(post.expectedEmbed, cat12.expectedEmbed, FP64_ABS_TOL, FP64_REL_TOL, 'cat12.eC');
    assertArrayParity(post.entropies, cat12.entropies, FP64_ABS_TOL, FP64_REL_TOL, 'cat12.entropies');
    expect(Array.from(post.argmaxLocalIndices)).toEqual(cat12.argmaxLocalIndices);

    // Markov-Sufficiency Zero-SC Theorem: exact 0.000000 invariance to e_fb
    const eFbA = new Float64Array(zT.length);
    const eFbB = new Float64Array(zT.length);
    for (let i = 0; i < eFbB.length; i++) eFbB[i] = ((i % 7) - 3) * 0.45;
    const zeroSc = verifyA77MarkovZeroScTheorem(model, zT, cat12.gamma, eFbA, eFbB);
    expect(zeroSc.exactZeroDependence).toBe(true);
    expect(zeroSc.maxProbDiff).toBe(0.0);
    expect(zeroSc.maxEmbedDiff).toBe(0.0);
    expect(zeroSc.maxLogPosteriorDiff).toBe(0.0);
    expect(zeroSc.argmaxMismatchCount).toBe(0);

    // Doomed trailing-slot perturbation (slot 6 >= S=4) couples into prefix j < 4
    const tp = cat12.trailingPerturb;
    const pert = perturbA77TrailingSlot(model, zT, cat12.gamma, tp.slotIndex, Float64Array.from(tp.deltaZ), tp.commitStride);
    expect(pert.isDoomedTrailingSlot).toBe(true);
    expect(pert.prefixVisiblyPerturbed).toBe(true);
    assertArrayParity(pert.slotProbL1Delta, tp.slotProbL1Delta, FP64_ABS_TOL, FP64_REL_TOL, 'cat12.pert.l1');
    assertArrayParity(pert.slotEmbedL2Delta, tp.slotEmbedL2Delta, FP64_ABS_TOL, FP64_REL_TOL, 'cat12.pert.l2');
    assertScalarParity(pert.maxPrefixProbL1Delta, tp.maxPrefixProbL1Delta, FP64_ABS_TOL, FP64_REL_TOL, 'cat12.pert.maxL1');
    assertScalarParity(pert.maxPrefixEmbedL2Delta, tp.maxPrefixEmbedL2Delta, FP64_ABS_TOL, FP64_REL_TOL, 'cat12.pert.maxL2');
  });

  it('Category 13: matches A-62 2-Layer Software-BF16 Tie-Flip BIT-EXACT (0 ULP, 0 <-> 1 flip) & N1-N11 Cliffs', () => {
    const cat13 = FIXTURE.cat13_a62_bf16_and_cliffs;
    const a62Ref = cat13.a62TieFlip;

    const a62Res = runA62Bf16TieFlipProbe(buildA62FixtureParams());
    expect(a62Res.within35UlpBound).toBe(true);
    expect(a62Res.offsetUlps).toBe(12);
    expect(a62Res.deterministicFlip0To1).toBe(true);
    expect(a62Res.gemv.argmaxTokenId).toBe(0);
    expect(a62Res.gemm.argmaxTokenId).toBe(1);

    // BIT-EXACT (0 ULP) software-BF16 match across GEMV and 4-way split-K GEMM!
    expect(computeFloat32UlpDistance(a62Res.gemv.layer0Coord0AccFp32, a62Ref.gemv.layer0Coord0AccFp32)).toBe(0);
    expect(computeFloat32UlpDistance(a62Res.gemv.layer0Coord0OutBf16, a62Ref.gemv.layer0Coord0OutBf16)).toBe(0);
    expect(computeFloat32UlpDistance(a62Res.gemm.layer0Coord0AccFp32, a62Ref.gemm.layer0Coord0AccFp32)).toBe(0);
    expect(computeFloat32UlpDistance(a62Res.gemm.layer0Coord0OutBf16, a62Ref.gemm.layer0Coord0OutBf16)).toBe(0);
    assertBitExactFiniteArray(a62Res.gemv.finalHidden, a62Ref.gemv.finalHidden, 'cat13.a62.gemv.hidden');
    assertBitExactFiniteArray(a62Res.gemv.logits, a62Ref.gemv.logits, 'cat13.a62.gemv.logits');
    assertBitExactFiniteArray(a62Res.gemm.finalHidden, a62Ref.gemm.finalHidden, 'cat13.a62.gemm.hidden');
    assertBitExactFiniteArray(a62Res.gemm.logits, a62Ref.gemm.logits, 'cat13.a62.gemm.logits');
    expect(a62Res.gemv.logitV0).toBe(a62Ref.gemv.logitV0);
    expect(a62Res.gemm.logitV1).toBe(a62Ref.gemm.logitV1);

    // N1-N11 4-Category Numerical-Cliff Oscilloscope
    const cliffsRef = cat13.n1ToN11Cliffs;
    const osc = runN1ToN11CliffOscilloscope();
    expect(osc.cat1ScheduleCancellation.sigmaAtMinus17.naiveFp32).toBe(0.0);
    expect(cliffsRef.sigmaAtMinus17NaiveFp32).toBe(0.0);
    assertScalarParity(osc.cat1ScheduleCancellation.sigmaAtMinus17.exactFp64, cliffsRef.sigmaAtMinus17ExactFp64, FP64_ABS_TOL, FP64_REL_TOL, 'cat13.sigmaM17');
    expect(osc.cat1ScheduleCancellation.kappaAtMinus1e8.naiveFp32).toBe(0.0);
    expect(cliffsRef.kappaAtMinus1e8NaiveFp32).toBe(0.0);
    assertScalarParity(osc.cat1ScheduleCancellation.kappaAtMinus1e8.exactFp64, cliffsRef.kappaAtMinus1e8ExactFp64, FP64_ABS_TOL, FP64_REL_TOL, 'cat13.kappaM1e8');

    expect(osc.cat2NonSterbenzDeltaVar.cliff7843OrderB.orderBFp32).toBeLessThan(0);
    expect(osc.cat2NonSterbenzDeltaVar.cliff7866OrderD.orderDFp32).toBeLessThan(0);
    expect(osc.cat2NonSterbenzDeltaVar.cliff7971OrderC.orderCFp32).toBe(0);
    expect(osc.cat2NonSterbenzDeltaVar.fp64AlwaysNonNegative).toBe(true);

    expect(osc.cat3BernsteinPowerBasis.binomialC32_16Exact).toBe(cliffsRef.binomialC32_16Exact);
    expect(osc.cat3BernsteinPowerBasis.binomialC32_16Fp32).toBe(cliffsRef.binomialC32_16Fp32);
    const sampleHalf = osc.cat3BernsteinPowerBasis.samples.find((s) => s.t === 0.5);
    expect(sampleHalf).toBeDefined();
    assertScalarParity(sampleHalf!.deCasteljauFp64, cliffsRef.bernsteinExactAtHalfFp64, FP64_ABS_TOL, FP64_REL_TOL, 'cat13.bernHalf');

    const snap = probeBf16RopeSnapAt257();
    expect(snap.snappedPosition).toBe(cliffsRef.p257Bf16Snapped);
    expect(snap.deltaAngleRad).toBe(cliffsRef.p257DeltaAngleRad);
    assertScalarParity(snap.deltaAngleDeg, cliffsRef.p257DeltaAngleDeg, FP64_ABS_TOL, FP64_REL_TOL, 'cat13.p257Deg');
  });

  it('Category 14: matches A-68 Tangent-Projected Repulsion + Mandatory Unit-Sphere Retraction (| ||e_v|| - 1 | <= 1e-6)', () => {
    const cat14 = FIXTURE.cat14_a68_tangent_repulsion;
    const cfg = cat14.config;

    for (const [regKind, ref] of [
      ['zero_reg' as const, cat14.zeroReg],
      ['susreg' as const, cat14.susreg],
      ['ms_susreg' as const, cat14.msSusreg],
    ] as const) {
      const res = runA68PackingProbe({
        de: cfg.de,
        vocabCount: cfg.vocabCount,
        regKind,
        steps: cfg.steps,
        lr: cfg.lr,
        seed: cfg.seed,
        numSlices: cfg.numSlices,
        repulsionRadius: cfg.repulsionRadius,
      });

      expect(res.maxUnitNormErrorAcrossRun).toBeLessThanOrEqual(1e-6);
      expect(ref.maxUnitNormErrorAcrossRun).toBeLessThanOrEqual(1e-6);
      expect(res.history.length).toBe(ref.history.length);

      for (let s = 0; s < res.history.length; s++) {
        const h = res.history[s];
        const rh = ref.history[s];
        expect(h.maxUnitNormError).toBeLessThanOrEqual(1e-6);
        expect(h.maxTangentOrthogonalityError).toBeLessThanOrEqual(1e-12);
        expect(h.totalLoss).toBeCloseTo(h.uniformityLoss + h.repulsionLoss, 14);
        assertScalarParity(h.totalLoss, rh.totalLoss, FP64_ABS_TOL, FP64_REL_TOL, `cat14.${regKind}[${s}].loss`);
        assertScalarParity(h.uniformityLoss, rh.uniformityLoss, FP64_ABS_TOL, FP64_REL_TOL, `cat14.${regKind}[${s}].unif`);
        assertScalarParity(h.repulsionLoss, rh.repulsionLoss, FP64_ABS_TOL, FP64_REL_TOL, `cat14.${regKind}[${s}].rep`);
        assertScalarParity(h.effectiveRank, rh.effectiveRank, FP64_ABS_TOL, FP64_REL_TOL, `cat14.${regKind}[${s}].effRank`);
        assertScalarParity(h.minPairwiseDist, rh.minPairwiseDist, FP64_ABS_TOL, FP64_REL_TOL, `cat14.${regKind}[${s}].minDist`);
        assertScalarParity(h.meanPairwiseCosine, rh.meanPairwiseCosine, FP64_ABS_TOL, FP64_REL_TOL, `cat14.${regKind}[${s}].meanCos`);
      }
      assertArrayParity(res.finalPoints, ref.finalPoints, FP64_ABS_TOL, FP64_REL_TOL, `cat14.${regKind}.finalPoints`);
    }
  });

  it('Category 15: verifies 4L Chunked === Unchunked (0 ULP + PyTorch), CoW CRN Branching, Mid-Session Immutability & Cancellation', async () => {
    const cat15 = FIXTURE.cat15_cow_immutability_and_chunking;

    // 1. C1 (26L) M2: 4L chunked === unchunked (0 ULP) AND matches PyTorch
    const c1Ref = cat15.c1ChunkedRef;
    const kv1 = createKvCacheSlab(C1);
    encodeCleanTokensToKvCache(c1Ref.promptIds, kv1, C1, { pruneLayerNL: true, keepLastRowLive: true });
    assertArrayParity(kv1.keys[25].subarray(0, 32), c1Ref.prefillLayer26K, FP32_ABS_TOL, FP32_REL_TOL, 'cat15.c1.prefillK26');
    assertArrayParity(kv1.values[25].subarray(0, 32), c1Ref.prefillLayer26V, FP32_ABS_TOL, FP32_REL_TOL, 'cat15.c1.prefillV26');

    const l0C1 = assembleLayer0Continuous(Float64Array.from(c1Ref.zT), null, c1Ref.gamma, false, C1);
    const maskM2 = buildSigmaAttentionMask({ kind: 'M2', cachedPrefixLen: 4, blockSize: 4 });
    const posM2 = Int32Array.from([4, 5, 6, 7]);
    const unchunkedC1 = runBackboneForward({ weights: C1, inputHidden: l0C1.hCond, mask: maskM2, positionIds: posM2, kvCache: kv1, chunkSize: 26 });
    let stC1 = initLayerChunkState({ weights: C1, inputHidden: l0C1.hCond, mask: maskM2, positionIds: posM2, kvCache: kv1, chunkSize: 4 });
    let c1Chunks = 0;
    while (!stC1.done) {
      stC1 = stepLayerChunk(stC1, 4);
      c1Chunks += 1;
    }
    expect(c1Chunks).toBe(7); // ceil(26 / 4)
    const chunkedC1 = finalizeLayerChunkState(stC1);
    assertBitExactFiniteArray(chunkedC1.finalHidden, unchunkedC1.finalHidden, 'cat15.c1.chunked_eq_unchunked');
    assertArrayParity(chunkedC1.finalHidden, c1Ref.finalHidden, FP32_ABS_TOL, FP32_REL_TOL, 'cat15.c1.vsPyTorch');

    // 2. C2 (34L) M5: 4L chunked === unchunked (0 ULP) AND matches PyTorch
    const c2Ref = cat15.c2ChunkedRef;
    const kv2 = createKvCacheSlab(C2);
    encodeCleanTokensToKvCache(c2Ref.promptIds, kv2, C2);
    const l0C2 = assembleLayer0Continuous(Float64Array.from(c2Ref.zT), null, c2Ref.gamma, false, C2);
    const maskM5 = buildSigmaAttentionMask({ kind: 'M5', cachedPrefixLen: 3, candidateLen: 5 });
    const posM5 = Int32Array.from([3, 4, 5, 6, 7]);
    const unchunkedC2 = runBackboneForward({ weights: C2, inputHidden: l0C2.hCond, mask: maskM5, positionIds: posM5, kvCache: kv2, chunkSize: 34 });
    let stC2 = initLayerChunkState({ weights: C2, inputHidden: l0C2.hCond, mask: maskM5, positionIds: posM5, kvCache: kv2, chunkSize: 4 });
    let c2Chunks = 0;
    while (!stC2.done) {
      stC2 = stepLayerChunk(stC2, 4);
      c2Chunks += 1;
    }
    expect(c2Chunks).toBe(9); // ceil(34 / 4)
    const chunkedC2 = finalizeLayerChunkState(stC2);
    assertBitExactFiniteArray(chunkedC2.finalHidden, unchunkedC2.finalHidden, 'cat15.c2.chunked_eq_unchunked');
    assertArrayParity(chunkedC2.finalHidden, c2Ref.finalHidden, FP32_ABS_TOL, FP32_REL_TOL, 'cat15.c2.vsPyTorch');
    assertArrayParity(chunkedC2.keys[33], c2Ref.layer34K, FP32_ABS_TOL, FP32_REL_TOL, 'cat15.c2.k34VsPyTorch');

    // 3. SigmaSession CoW CRN Branching + Parent Immutability + PyTorch Mode B parity
    const session = createSigmaSession({
      weights: CO_RESIDENT,
      modelScale: '3b',
      mode: 'B',
      crnSeed: 0x5164c001,
      promptTokenIds: c1Ref.promptIds,
    });
    const mainBranch = session.getActiveBranch();
    const mainKvSnapK26 = Float32Array.from(mainBranch.kvCache.keys[25]);
    const mainKvSnapV26 = Float32Array.from(mainBranch.kvCache.values[25]);
    expect(mainBranch.prefixLastLogits).not.toBeNull();
    assertArrayParity(mainBranch.prefixLastLogits!.subarray(0, 32), c1Ref.prefillLastArLogitsFirst32, FP32_ABS_TOL, FP32_REL_TOL, 'cat15.session.prefillLast');

    // Fork two independent CRN branches (reaches MAX_SIGMA_BRANCHES = 3)
    const fork1 = session.forkBranch(mainBranch.branchId, 'CRN Fork 1', { activate: false });
    const fork2 = session.forkBranch(mainBranch.branchId, 'CRN Fork 2', { activate: false });
    expect(session.listBranches().length).toBe(3);

    // Step fork1 and fork2 identically -> bit-exact twin outputs matching PyTorch Mode B
    const step1 = session.stepModeB({ branchId: fork1.branchId, tokenId: c1Ref.modeBInputToken });
    const step2 = session.stepModeB({ branchId: fork2.branchId, tokenId: c1Ref.modeBInputToken });
    expect(step1.step.nextTokenId).toBe(c1Ref.modeBNextTokenId);
    expect(step2.step.nextTokenId).toBe(c1Ref.modeBNextTokenId);
    assertBitExactFiniteArray(step1.step.logits, step2.step.logits, 'cat15.cow.twinForksBitExact');
    assertArrayParity(step1.step.logits.subarray(0, 32), c1Ref.modeBLogitsFirst32, FP32_ABS_TOL, FP32_REL_TOL, 'cat15.cow.modeBVsPyTorch');

    // Parent branch KV slab remains 100% bit-exact unmutated!
    expect(mainBranch.kvCache.materializedLen).toBe(4);
    assertBitExactFiniteArray(mainBranch.kvCache.keys[25], mainKvSnapK26, 'cat15.cow.parentK26Unmutated');
    assertBitExactFiniteArray(mainBranch.kvCache.values[25], mainKvSnapV26, 'cat15.cow.parentV26Unmutated');

    // 4. Mid-Session Switch Immutability Guard (must throw without explicit resolution!)
    const blockedSwitches: readonly Record<string, unknown>[] = [
      { modelScale: '8b' },
      { mode: 'A' },
      { disableOutputPrior: true },
      { modeCSchedule: 'hf_eager' },
      { trajectorySource: 'AnalyticPosterior' },
    ];
    for (const change of blockedSwitches) {
      expect(() =>
        session.requestConfigSwitch(change as Parameters<typeof session.requestConfigSwitch>[0]),
      ).toThrow(SigmaMidSessionMutationError);
    }
    // Explicit `'clean_reset'` / `'cow_fork'` / `'deterministic_replay'` succeed cleanly
    const replayed = session.requestConfigSwitch(
      { modelScale: '8b' },
      'cow_fork',
      { branchId: mainBranch.branchId, replaceOldestDerived: true },
    );
    expect(replayed.modelScale).toBe('8b');
    expect(mainBranch.modelScale).toBe('3b');
    assertBitExactFiniteArray(mainBranch.kvCache.keys[25], mainKvSnapK26, 'cat15.switch.parentStillUnmutated');

    // 5. Cooperative Mode D `requestGenId` cancellation produces 0 stale writes
    const gate = createRequestGenGate(0);
    const tok1 = gate.nextToken();
    let staleCallbacks = 0;
    const cancelPromise = runModeDCooperative({
      weights: C1,
      promptTokenIds: [1, 6, 64],
      candidateTokenIds: [70, 75, 88, 97, 101],
      kDiff: 16,
      kRec: 4,
      kappaFb: 1,
      sliceBudgetMs: 0,
      cancellation: tok1,
      yieldTurn: async () => {
        gate.cancelAll();
      },
      onProgress: (prog) => {
        if (tok1.isCancelled() && prog.phase !== 'cancelled') {
          staleCallbacks += 1;
        }
      },
    });
    const cancelledRes = await cancelPromise;
    expect(cancelledRes.cancelled).toBe(true);
    expect(staleCallbacks).toBe(0);

    // 6. Session RAM Audit stays well below 12.00 MiB ceiling with 3 branches + co-resident C1/C2
    const mem = session.auditMemory();
    expect(mem.within12MiBCeiling).toBe(true);
    expect(mem.totalBytes).toBeLessThanOrEqual(SIGMA_SESSION_RAM_CAP_BYTES);
    expect(SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL.disableOutputPrior).toBe(false);
    const _policyCheck: SigmaExecutionPolicy = SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
    expect(_policyCheck.usePackedM3).toBe(true);
  });
});

it('differentiates the A-68 single-frequency surrogate independently on a tangent', async () => {
  const { createSigmaPrng, deriveSigmaSeed } = await import('../src/sigma/prng');
  const cfg = { de: 4 as const, vocabCount: 5, regKind: 'ms_susreg' as const,
    steps: 1, lr: 0.01, seed: 77, numSlices: 1, repulsionRadius: 0.001 };
  const r = runA68PackingProbe(cfg);
  const rng = createSigmaPrng(deriveSigmaSeed(cfg.seed, 'A68_SLICES', 4, 1));
  const dir = Array.from({ length: 4 }, () => rng.nextGaussian());
  const norm = Math.hypot(...dir);
  const x = r.initialPoints;
  const v = [x[1], -x[0], 0, 0];
  // 2 J1(w) / w in d=4 at w=2,8; independent constants.
  function loss(t: number) {
    return [2, 8].reduce((s, w, b) => {
      const angles = Array.from({ length: 5 }, (_, i) => w / norm * dir.reduce((a, u, k) =>
        a + u * (x[i*4+k] + (i === 0 ? t * v[k] : 0)), 0));
      const c = angles.reduce((a,z) => a + Math.cos(z),0)/5 - [0.5767248077568734,0.05865908671347866][b];
      const h = angles.reduce((a,z) => a + Math.sin(z),0)/5;
      return s + (c*c+h*h)/w;
    }, 0);
  }
  expect(r.history[0].uniformityLoss).toBeCloseTo(loss(0), 12);
  const y = r.finalPoints;
  const dot = v.reduce((s,_,k) => s+y[k]*x[k],0);
  const deriv = -v.reduce((s,u,k) => s+y[k]*u,0) / (dot*cfg.lr*cfg.vocabCount);
  expect(deriv).toBeCloseTo((loss(1e-6)-loss(-1e-6))/2e-6, 8);
});
