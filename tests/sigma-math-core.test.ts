import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

import * as SigmaBarrel from '../src/sigma/index';
import {
  ISOTROPIC_RHO3_REF,
  RMS_PROJECTED_RADIUS_16D,
  SIGMA_CHECKPOINT_INVENTORY,
  SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  SIGMA_DUAL_SCALE_RATIOS,
  SIGMA_EQUAL_NUMBER_DISAMBIGUATION,
  SIGMA_LAYER_NL_OPERATORS,
  SIGMA_LEDGER_COUNTS,
  SIGMA_LEDGER_ENTRIES,
  SIGMA_LEGACY_MLP_OUTPUT_SCALE,
  SIGMA_MINI_CONFIGS,
  SIGMA_MINI_VOCAB,
  SIGMA_MODE_D_ENDPOINT_LABEL,
  SIGMA_MODE_D_WELFORD_BADGE,
  SIGMA_POLICY_HF_SHIPPED,
  SIGMA_PRECISION_STRATIGRAPHY,
  SIGMA_PROD_CONFIGS,
  SIGMA_SCHEDULE_PRESETS,
  SIGMA_SESSION_RAM_CAP_BYTES,
  alphaFromGammaFp64,
  alphaSqFromGammaFp64,
  analyzeSteeringConeAndDisk2D,
  applyLlama4QueryScaleInPlace,
  applySplitHalfRopeInPlace,
  assembleLayer0Continuous,
  buildCoResidentSigmaWeights,
  buildPhasedDmdGrid,
  buildSigmaA17RowContracts,
  buildSigmaAttentionMask,
  buildSigmaRopeTables,
  buildSigmaWeights,
  buildSinusoidalFrequenciesFp32,
  buildTimeGrid,
  checkSignFlip,
  cloneKvCacheSlab,
  computeAffineSteering,
  computeDeltaVarFp64,
  computeEtaFp64,
  computeExactAttentionPairs,
  computeKappaFp64,
  computeLayerNLDeadDenseFraction,
  computeLlama4QueryScale,
  computeModeCKvToLatentMetrics,
  computeModeCPairParity,
  computeModeDSnrPrimeFp64,
  computePostHocStabilization,
  computePriorLossFp64,
  computeProgressiveAccumulation,
  computeProjectionBasis3DFp64,
  computeRaySphereExit,
  computeRetainedEnergyRho3,
  computeSigmaWeightsHash,
  computeSinusoidalGammaFeaturesFp32,
  createExecutionCoord,
  createKvCacheSlab,
  createRequestGenGate,
  createSigmaPrng,
  createSigmaYarnConfigFromMini,
  createSigmaYarnConfigFromProd,
  decodeSigmaToken,
  decodeSigmaTokens,
  denseReadoutFp64Acc,
  embedCleanTokens,
  encodeCleanTokensToKvCache,
  evalBernsteinDeCasteljauFp64,
  evalLegacyMlpScheduleFp64,
  evaluateDualPathDragFull,
  evaluateModeCScissor,
  evaluateScalingHomogeneityCurve,
  f32ToBf16,
  finalizeLayerChunkState,
  getA17SoftmaxRowCount,
  getDefaultCoResidentSigmaWeights,
  getSigmaLedgerByGroup,
  getSigmaLedgerEntry,
  initLayerChunkState,
  invertSteeringPoint2D,
  listCanonicalSigmaWeightTensors,
  measureWeightsBytes,
  normalizeEmbeddingMatrixFp32,
  prefillModeCPrompt,
  previewDualPathDrag,
  probeBf16RopeSnapAt257,
  projectTo3D,
  rankModeDCandidates,
  reconstructModeDDiffDrawState,
  runBackboneForward,
  runGqaAttention,
  runModeAPrimeWindow,
  runModeAWindow,
  runModeBSequence,
  runModeBStep,
  runModeCRound,
  runModeCSequence,
  runModeDCooperative,
  runModeDReplicateSE,
  runModeDSync,
  scoreCausalNllSequence,
  sha256Hex,
  sigmaFromGammaFp64,
  stepLayerChunk,
  stepU1DdpmFp64,
  stepU2DdimFp64,
  tiledReadoutOnlineFp64Acc,
  verifyDrawOrderShuffleInvariance,
  type SigmaCoplanarDisk2D,
  type SigmaExecutionPolicy,
  type SigmaLedgerId,
  type SigmaLegacyMlpWeights,
  type SigmaModeDProgress,
  type SigmaWeights,
} from '../src/sigma/index';

// ============================================================================
// SHARED DETERMINISTIC FIXTURES & NUMERICAL HELPERS
// ============================================================================

const CO_RESIDENT = getDefaultCoResidentSigmaWeights();
const W_C1: SigmaWeights = CO_RESIDENT.c1;
const W_C2: SigmaWeights = CO_RESIDENT.c2;

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length);
  let maxDiff = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = Math.abs(a[i] - b[i]);
    if (diff > maxDiff) maxDiff = diff;
  }
  return maxDiff;
}

function l2Norm(v: ArrayLike<number>): number {
  let sumSq = 0;
  for (let i = 0; i < v.length; i++) {
    sumSq += v[i] * v[i];
  }
  return Math.sqrt(sumSq);
}

function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let acc = 0;
  for (let i = 0; i < a.length; i++) {
    acc += a[i] * b[i];
  }
  return acc;
}

function assertCleanUserFacingString(value: string, context: string): void {
  expect(value, `${context}: must never contain literal "Infinity"`).not.toMatch(/Infinity/i);
  expect(value, `${context}: must never contain literal "∞"`).not.toContain('∞');
  expect(value, `${context}: must never contain literal "NaN"`).not.toMatch(/\bNaN\b/);
  expect(value, `${context}: must never contain literal "undefined"`).not.toMatch(/\bundefined\b/);
}

function makeSyntheticSimplex(degree: number, tilt: 'front' | 'back'): Float64Array {
  const minFloor = 1e-3 / degree;
  const raw = new Float64Array(degree);
  let rawSum = 0;
  for (let i = 0; i < degree; i++) {
    const u = (i + 0.5) / degree;
    const w = tilt === 'front' ? Math.exp(-5 * u) : Math.exp(-5 * (1 - u));
    raw[i] = w;
    rawSum += w;
  }
  const rem = 1.0 - degree * minFloor;
  const out = new Float64Array(degree);
  let sum = 0;
  for (let i = 0; i < degree; i++) {
    out[i] = minFloor + rem * (raw[i] / rawSum);
    sum += out[i];
  }
  out[0] += 1.0 - sum;
  return out;
}

function makeOneHotProbs(vocabSize: number, entries: readonly (readonly [number, number])[]): Float64Array {
  const probs = new Float64Array(vocabSize);
  let assigned = 0;
  const used = new Set<number>();
  for (const [id, p] of entries) {
    probs[id] = p;
    assigned += p;
    used.add(id);
  }
  const remCount = vocabSize - used.size;
  const remEach = Math.max(0, 1.0 - assigned) / remCount;
  for (let v = 0; v < vocabSize; v++) {
    if (!used.has(v)) {
      probs[v] = remEach;
    }
  }
  return probs;
}

// ============================================================================
// 1. SPEC, LEDGER, VOCABULARY & CO-RESIDENT PARAMETERS
// ============================================================================

describe('SIGMA1 Spec, Ledger, Vocabulary & Co-Resident Weights', () => {
  it('locks FullDepth-Narrow C1 (26L) and C2 (34L) miniature configs and production 3B/8B specs', () => {
    const c1 = SIGMA_MINI_CONFIGS['3b'];
    const c2 = SIGMA_MINI_CONFIGS['8b'];

    expect(c1.configId).toBe('C1');
    expect(c1.profileName).toBe('FullDepth-Narrow');
    expect(c1.numHiddenLayers).toBe(26);
    expect(c1.hiddenSize).toBe(24);
    expect(c1.qProjOutDim).toBe(32);
    expect(c1.kvProjOutDim).toBe(8);
    expect(c1.numAttentionHeads).toBe(8);
    expect(c1.numKeyValueHeads).toBe(2);
    expect(c1.headDim).toBe(4);
    expect(c1.intermediateSize).toBe(72);
    expect(c1.latentDim).toBe(16);
    expect(c1.sinusoidalDim).toBe(64);
    expect(c1.vocabSize).toBe(256);
    expect(c1.blockSize).toBe(8);
    expect(c1.drafterLoraRank).toBe(2);
    expect(c1.bernsteinDegree).toBe(32);
    expect(c1.maxVizContextLen).toBe(128);
    expect(c1.cooperativeChunkLayers).toBe(4);
    expect(c1.ropeTheta).toBe(1_000_000);
    expect(c1.adaLnLayers).toBe(0);
    expect(c1.tieWordEmbeddings).toBe(false);
    expect(c1.bias).toBe(false);

    expect(c2.configId).toBe('C2');
    expect(c2.profileName).toBe('FullDepth-Narrow');
    expect(c2.numHiddenLayers).toBe(34);
    expect(c2.hiddenSize).toBe(32);
    expect(c2.qProjOutDim).toBe(32);
    expect(c2.kvProjOutDim).toBe(8);
    expect(c2.intermediateSize).toBe(112);
    expect(c2.latentDim).toBe(16);
    expect(c2.vocabSize).toBe(256);
    expect(c2.blockSize).toBe(8);
    expect(c2.drafterLoraRank).toBe(2);
    expect(c2.bernsteinDegree).toBe(32);

    // Production 3B / 8B parameter & inventory reconciliation
    expect(SIGMA_PROD_CONFIGS['3b'].totalParams2VD).toBe(3_834_051_618);
    expect(SIGMA_PROD_CONFIGS['3b'].totalParams3VD).toBe(4_236_704_802);
    expect(SIGMA_PROD_CONFIGS['8b'].totalParams2VD).toBe(8_492_044_322);
    expect(SIGMA_PROD_CONFIGS['8b'].totalParams3VD).toBe(9_028_915_234);
    expect(SIGMA_PROD_CONFIGS['3b'].vocabSize).toBe(131_072);
    expect(SIGMA_PROD_CONFIGS['3b'].kvToLatentElementRatio).toBe(3328);
    expect(SIGMA_PROD_CONFIGS['8b'].kvToLatentElementRatio).toBe(4352);

    expect(SIGMA_CHECKPOINT_INVENTORY).toHaveLength(14);
    expect(SIGMA_CHECKPOINT_INVENTORY.filter((c) => !c.includeArHead)).toHaveLength(4);
    expect(SIGMA_CHECKPOINT_INVENTORY.filter((c) => c.includeArHead)).toHaveLength(10);
  });

  it('verifies S1-S30 ledger completeness, App. C 1495 citation, and zero forbidden UI strings', () => {
    expect(SIGMA_LEDGER_ENTRIES).toHaveLength(30);
    expect(SIGMA_LEDGER_COUNTS.total).toBe(30);
    expect(
      SIGMA_LEDGER_COUNTS.resolved_unspecified +
        SIGMA_LEDGER_COUNTS.paper_vs_hf_divergence +
        SIGMA_LEDGER_COUNTS.hf_release_bug +
        SIGMA_LEDGER_COUNTS.open_switch_errata,
    ).toBe(30);

    const uniqueIds = new Set<string>();
    for (let n = 1; n <= 30; n++) {
      const id = `S${n}` as SigmaLedgerId;
      const entry = getSigmaLedgerEntry(id);
      expect(entry.id).toBe(id);
      uniqueIds.add(entry.id);
    }
    expect(uniqueIds.size).toBe(30);
    expect(getSigmaLedgerByGroup('resolved_unspecified')).toHaveLength(9);
    expect(getSigmaLedgerByGroup('paper_vs_hf_divergence')).toHaveLength(7);
    expect(getSigmaLedgerByGroup('hf_release_bug')).toHaveLength(7);
    expect(getSigmaLedgerByGroup('open_switch_errata')).toHaveLength(7);

    // App. C line 1495 citation check (never mis-cited solely as §5.1)
    const s21 = getSigmaLedgerEntry('S21');
    const s30 = getSigmaLedgerEntry('S30');
    expect(s21.texCitation).toContain('1495');
    expect(s30.texCitation).toContain('1495');
    expect(s30.paperBehavior).toContain('Appendix C');
    expect(s30.paperBehavior).toContain('1495');
    expect(SIGMA_PRECISION_STRATIGRAPHY.some((r) => r.citation.includes('1495'))).toBe(true);

    // Strict UI string hygiene across all ledger & spec tables
    for (const entry of SIGMA_LEDGER_ENTRIES) {
      for (const field of [
        entry.title,
        entry.paperBehavior,
        entry.hfBehavior,
        entry.texCitation,
        entry.hfCitation,
        entry.uiBadge,
        entry.impact,
      ]) {
        assertCleanUserFacingString(field, `ledger.${entry.id}`);
      }
    }
    for (const preset of Object.values(SIGMA_SCHEDULE_PRESETS)) {
      assertCleanUserFacingString(preset.label, `preset.${preset.id}.label`);
      assertCleanUserFacingString(preset.provenance, `preset.${preset.id}.provenance`);
    }
    for (const ckpt of SIGMA_CHECKPOINT_INVENTORY) {
      assertCleanUserFacingString(ckpt.shortName, `ckpt.${ckpt.index}.shortName`);
      assertCleanUserFacingString(ckpt.notes, `ckpt.${ckpt.index}.notes`);
    }
    for (const eq of SIGMA_EQUAL_NUMBER_DISAMBIGUATION) {
      assertCleanUserFacingString(eq.disambiguationWarning, `eq.${eq.value}`);
      for (const m of eq.meanings) {
        assertCleanUserFacingString(m.label, `eq.${eq.value}.${m.symbol}`);
        assertCleanUserFacingString(m.context, `eq.${eq.value}.${m.symbol}.ctx`);
      }
    }
    for (const row of SIGMA_PRECISION_STRATIGRAPHY) {
      assertCleanUserFacingString(row.operatorGroup, `strat.${row.id}`);
      assertCleanUserFacingString(row.paperMsSusReg, `strat.${row.id}`);
      assertCleanUserFacingString(row.hfSafetensorsAndModeling, `strat.${row.id}`);
      assertCleanUserFacingString(row.divergenceNote, `strat.${row.id}`);
    }
    for (const row of SIGMA_DUAL_SCALE_RATIOS) {
      assertCleanUserFacingString(row.label, `ratio.${row.id}`);
      assertCleanUserFacingString(row.denominatorNote, `ratio.${row.id}`);
      assertCleanUserFacingString(row.disclosureNote, `ratio.${row.id}`);
    }
    for (const op of SIGMA_LAYER_NL_OPERATORS) {
      assertCleanUserFacingString(op.opName, `layerNL.${op.opIndex}`);
      assertCleanUserFacingString(op.denseCostFormula, `layerNL.${op.opIndex}`);
    }
    for (const row of buildSigmaA17RowContracts(8)) {
      assertCleanUserFacingString(row.label, `a17.${row.id}`);
      assertCleanUserFacingString(row.composabilityNote, `a17.${row.id}`);
    }
  });

  it('validates SIGMA_MINI_VOCAB length 256, special token IDs, uniqueness, and clean strings', () => {
    expect(SIGMA_MINI_VOCAB).toHaveLength(256);
    expect(new Set(SIGMA_MINI_VOCAB).size).toBe(256);
    expect(SIGMA_MINI_VOCAB[0]).toBe('<pad>');
    expect(SIGMA_MINI_VOCAB[1]).toBe('<s>');
    expect(SIGMA_MINI_VOCAB[2]).toBe('</s>');
    expect(SIGMA_MINI_VOCAB[10]).toBe('<|im_start|>');
    expect(SIGMA_MINI_VOCAB[11]).toBe('<|im_end|>');

    for (let i = 0; i < SIGMA_MINI_VOCAB.length; i++) {
      const tok = SIGMA_MINI_VOCAB[i];
      expect(tok.length).toBeGreaterThan(0);
      assertCleanUserFacingString(tok, `vocab[${i}]`);
    }

    expect(decodeSigmaToken(11)).toBe('<|im_end|>');
    expect(decodeSigmaToken(-1)).toBe('<pad>');
    expect(decodeSigmaTokens([1, 6, 64, 2])).toEqual(['<s>', 'the', 'model', '</s>']);
  });

  it('verifies C-4 MS-SUSReg schedule endpoints and dual Aux denominators (Guard #4)', () => {
    const p3b = SIGMA_SCHEDULE_PRESETS.ms_susreg_3b;
    const p8b = SIGMA_SCHEDULE_PRESETS.ms_susreg_8b;
    const pUnreg = SIGMA_SCHEDULE_PRESETS.sigma_unreg_3b;
    const pBugA = SIGMA_SCHEDULE_PRESETS.hf_bug_a_fallback;

    expect(p3b.gammaBounds).toEqual([-5.4150390625, 4.8548903465271]);
    expect(p3b.sigma0).toBeCloseTo(0.0666, 3);
    expect(p3b.isBugFallback).toBe(false);

    expect(p8b.gammaBounds).toEqual([-5.056530952453613, 4.907005786895752]);
    expect(p8b.sigma0).toBeCloseTo(0.0795, 3);
    expect(p8b.isBugFallback).toBe(false);

    expect(pUnreg.gammaBounds).toEqual([-8.188, 5.0]);
    expect(pUnreg.sigma0).toBeCloseTo(0.0167, 3);

    expect(pBugA.gammaBounds).toEqual([-3.0, 6.0]);
    expect(pBugA.sigma0).toBeCloseTo(0.2178, 3);
    expect(pBugA.isBugFallback).toBe(true);

    // Dual Aux denominators: whole-model vs vocab+aux subgroup
    const auxWhole = SIGMA_DUAL_SCALE_RATIOS.find((r) => r.id === 'aux_share_whole_model');
    const auxVocab = SIGMA_DUAL_SCALE_RATIOS.find((r) => r.id === 'aux_share_vocab_aux');
    expect(auxWhole).toBeDefined();
    expect(auxVocab).toBeDefined();

    expect(auxWhole!.prod3bNumeric).toBeCloseTo(2_392_098 / 4_236_704_802, 12);
    expect(auxWhole!.prod8bNumeric).toBeCloseTo(2_490_402 / 9_028_915_234, 12);
    expect(auxVocab!.prod3bNumeric).toBeCloseTo(2_392_098 / (3 * 402_653_184 + 2_392_098), 12);
    expect(auxVocab!.prod8bNumeric).toBeCloseTo(2_490_402 / (3 * 536_870_912 + 2_490_402), 12);
    expect(auxVocab!.prod3bNumeric).toBeGreaterThan(auxWhole!.prod3bNumeric);
    expect(auxVocab!.miniC1Numeric).toBeGreaterThan(auxWhole!.miniC1Numeric);
  });

  it('verifies FIPS 180-4 SHA-256, co-resident C1+C2 weight bit reproducibility, PRNG clone & ExecutionCoord', () => {
    // NIST FIPS 180-4 known-answer vectors
    expect(sha256Hex(new Uint8Array(0))).toBe(
      'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    );
    expect(sha256Hex(new Uint8Array([0x61, 0x62, 0x63]))).toBe(
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    );

    const rebuilt = buildCoResidentSigmaWeights();
    expect(rebuilt.c1.weightHash).toMatch(/^[0-9a-f]{64}$/);
    expect(rebuilt.c2.weightHash).toMatch(/^[0-9a-f]{64}$/);
    expect(rebuilt.c1.weightHash).toBe(W_C1.weightHash);
    expect(rebuilt.c2.weightHash).toBe(W_C2.weightHash);
    expect(rebuilt.c1.weightHash).not.toBe(rebuilt.c2.weightHash);

    // Every canonical tensor buffer matches bit-for-bit across independent rebuilds
    const tA = listCanonicalSigmaWeightTensors(W_C1);
    const tB = listCanonicalSigmaWeightTensors(rebuilt.c1);
    expect(tA.length).toBe(tB.length);
    for (let i = 0; i < tA.length; i++) {
      expect(tA[i].name).toBe(tB[i].name);
      expect(maxAbsDiff(tA[i].data, tB[i].data)).toBe(0);
    }

    // Canonical legacy MLP uses strictly 3 tensors (w1, b1, w2; 3,072 scalars) with no linear skip
    const legacyTensors = tA.filter((t) => t.name.startsWith('legacy_mlp.'));
    expect(legacyTensors.map((t) => t.name)).toEqual([
      'legacy_mlp.w1',
      'legacy_mlp.b1',
      'legacy_mlp.w2',
    ]);
    expect(legacyTensors.every((t) => t.dtype === 'float64')).toBe(true);
    expect(legacyTensors.reduce((acc, t) => acc + t.data.length, 0)).toBe(3072);

    // Mutating a single weight bit alters SHA-256 digest; alternate seed alters digest
    const c1AltSeed = buildSigmaWeights('3b', W_C1.seed + 1);
    expect(c1AltSeed.weightHash).not.toBe(W_C1.weightHash);
    const perturbedEmbed = new Float32Array(W_C1.embedTokens);
    perturbedEmbed[0] += 1e-4;
    const mutatedHash = computeSigmaWeightsHash({ ...W_C1, embedTokens: perturbedEmbed });
    expect(mutatedHash).not.toBe(W_C1.weightHash);
    const perturbedW1 = new Float64Array(W_C1.legacyMlp.w1);
    perturbedW1[0] += 1e-6;
    expect(
      computeSigmaWeightsHash({ ...W_C1, legacyMlp: { ...W_C1.legacyMlp, w1: perturbedW1 } }),
    ).not.toBe(W_C1.weightHash);

    // Combined C1 + C2 static weight bytes fit easily inside 12 MiB cap
    const totalWeightBytes = measureWeightsBytes(W_C1) + measureWeightsBytes(W_C2);
    expect(totalWeightBytes).toBeGreaterThan(2_000_000);
    expect(totalWeightBytes).toBeLessThan(SIGMA_SESSION_RAM_CAP_BYTES / 3);

    // PRNG clone preserves Box-Muller spare state without aliasing
    const rng = createSigmaPrng(123456);
    const firstG = rng.nextGaussian(); // populates internal spare
    expect(Number.isFinite(firstG)).toBe(true);
    const cloned = rng.clone();
    expect(rng.getState()).toBe(cloned.getState());
    for (let i = 0; i < 16; i++) {
      expect(rng.nextGaussian()).toBe(cloned.nextGaussian());
    }

    // Frozen 9-axis ExecutionCoord validation
    const coord = createExecutionCoord({
      modelScale: '3b',
      weightHash: W_C1.weightHash,
      mode: 'A',
      windowIndex: 0,
      stepIndex: 1,
      gamma: -1.5,
      streamBranch: 'C',
      committedLen: 12,
      kvMaterializedLen: 11,
      layerIndex: 26,
      slotIndex: 0,
      branchId: 'main',
      trajectorySource: 'ExactMiniature',
    });
    expect(Object.isFrozen(coord)).toBe(true);
    expect(() =>
      createExecutionCoord({ ...coord, kvMaterializedLen: 13 }),
    ).toThrow(RangeError);
    expect(() =>
      createExecutionCoord({ ...coord, layerIndex: 27 }),
    ).toThrow(RangeError);
  });
});

// ============================================================================
// 2. VP SCHEDULES, TIME GRIDS & SAMPLERS
// ============================================================================

describe('SIGMA1 Schedules, Grids, Sign-Flip Thresholds & Mode-D Exclusive SNR\'(t)', () => {
  it('evaluates FP64 De Casteljau P_B=32 monotonically with exact endpoints and <= 1e-10 derivative error', () => {
    const inc = W_C1.bernsteinIncrements;
    const bounds = W_C1.gammaBounds;
    expect(inc.length).toBe(32);

    const e0 = evalBernsteinDeCasteljauFp64(0.0, inc, bounds);
    const e1 = evalBernsteinDeCasteljauFp64(1.0, inc, bounds);
    expect(e0.gammaTilde).toBe(0.0);
    expect(e0.gamma).toBe(bounds[0]);
    expect(e1.gammaTilde).toBe(1.0);
    expect(e1.gamma).toBe(bounds[1]);

    // Strict monotonicity across 101 points
    let prevTilde = -1;
    let prevGamma = -Infinity;
    for (let i = 0; i <= 100; i++) {
      const t = i / 100;
      const ev = evalBernsteinDeCasteljauFp64(t, inc, bounds);
      expect(ev.gammaTilde).toBeGreaterThan(prevTilde);
      expect(ev.gamma).toBeGreaterThan(prevGamma);
      expect(ev.dGammaTildeDt).toBeGreaterThan(0);
      expect(ev.dGammaDt).toBeGreaterThan(0);
      expect(Math.abs(ev.alphaSq + ev.sigmaSq - 1.0)).toBeLessThan(1e-15);
      prevTilde = ev.gammaTilde;
      prevGamma = ev.gamma;
    }

    // 4th-order central finite-difference derivative checks <= 1e-10
    const h = 2e-4;
    for (const t of [0.05, 0.17, 0.35, 0.5, 0.72, 0.91]) {
      const ev = evalBernsteinDeCasteljauFp64(t, inc, bounds);
      const p1 = evalBernsteinDeCasteljauFp64(t + h, inc, bounds);
      const m1 = evalBernsteinDeCasteljauFp64(t - h, inc, bounds);
      const p2 = evalBernsteinDeCasteljauFp64(t + 2 * h, inc, bounds);
      const m2 = evalBernsteinDeCasteljauFp64(t - 2 * h, inc, bounds);
      const fdTilde = (-p2.gammaTilde + 8 * p1.gammaTilde - 8 * m1.gammaTilde + m2.gammaTilde) / (12 * h);
      const fdGamma = (-p2.gamma + 8 * p1.gamma - 8 * m1.gamma + m2.gamma) / (12 * h);
      expect(Math.abs(ev.dGammaTildeDt - fdTilde)).toBeLessThanOrEqual(1e-10);
      expect(Math.abs(ev.dGammaDt - fdGamma)).toBeLessThanOrEqual(1e-10);
    }

    // Legacy 1024-MLP schedule monotonicity & derivative check
    const m0 = evalLegacyMlpScheduleFp64(0.0, W_C1.legacyMlp, bounds);
    const m1 = evalLegacyMlpScheduleFp64(1.0, W_C1.legacyMlp, bounds);
    expect(m0.gammaTilde).toBe(0.0);
    expect(m1.gammaTilde).toBe(1.0);
    const mMid = evalLegacyMlpScheduleFp64(0.42, W_C1.legacyMlp, bounds);
    const mPlus = evalLegacyMlpScheduleFp64(0.42 + h, W_C1.legacyMlp, bounds);
    const mMinus = evalLegacyMlpScheduleFp64(0.42 - h, W_C1.legacyMlp, bounds);
    const mPlus2 = evalLegacyMlpScheduleFp64(0.42 + 2 * h, W_C1.legacyMlp, bounds);
    const mMinus2 = evalLegacyMlpScheduleFp64(0.42 - 2 * h, W_C1.legacyMlp, bounds);
    const fdMlp = (-mPlus2.gammaTilde + 8 * mPlus.gammaTilde - 8 * mMinus.gammaTilde + mMinus2.gammaTilde) / (12 * h);
    expect(Math.abs(mMid.dGammaTildeDt - fdMlp)).toBeLessThanOrEqual(1e-10);
  });

  it('matches canonical NLCDNoiseSchedule 1024-MLP equations (3,072 scalars, softplus, centered tanh, sech^2, zero linear skip)', () => {
    const bounds = W_C1.gammaBounds;
    expect(SIGMA_LEGACY_MLP_OUTPUT_SCALE).toBe(0.01);
    expect(W_C1.legacyMlp.hiddenDim).toBe(1024);
    expect(W_C1.legacyMlp.w1).toHaveLength(1024);
    expect(W_C1.legacyMlp.b1).toHaveLength(1024);
    expect(W_C1.legacyMlp.w2).toHaveLength(1024);
    // Default initialization spans both negative and positive raw weights to exercise both softplus branches
    expect(Array.from(W_C1.legacyMlp.w1).some((v) => v < 0)).toBe(true);
    expect(Array.from(W_C1.legacyMlp.w1).some((v) => v > 0)).toBe(true);
    expect(Array.from(W_C1.legacyMlp.w2).some((v) => v < 0)).toBe(true);
    expect(Array.from(W_C1.legacyMlp.w2).some((v) => v > 0)).toBe(true);

    // Strict monotonicity across 101 points and 4th-order finite-difference derivative accuracy
    let prevTilde = -1;
    for (let i = 0; i <= 100; i++) {
      const t = i / 100;
      const ev = evalLegacyMlpScheduleFp64(t, W_C1.legacyMlp, bounds);
      expect(ev.gammaTilde).toBeGreaterThan(prevTilde);
      expect(ev.dGammaTildeDt).toBeGreaterThan(0);
      prevTilde = ev.gammaTilde;
    }
    const h = 2e-4;
    for (const t of [0.05, 0.25, 0.5, 0.78, 0.93]) {
      const ev = evalLegacyMlpScheduleFp64(t, W_C1.legacyMlp, bounds);
      const p1 = evalLegacyMlpScheduleFp64(t + h, W_C1.legacyMlp, bounds);
      const m1 = evalLegacyMlpScheduleFp64(t - h, W_C1.legacyMlp, bounds);
      const p2 = evalLegacyMlpScheduleFp64(t + 2 * h, W_C1.legacyMlp, bounds);
      const m2 = evalLegacyMlpScheduleFp64(t - 2 * h, W_C1.legacyMlp, bounds);
      const fd = (-p2.gammaTilde + 8 * p1.gammaTilde - 8 * m1.gammaTilde + m2.gammaTilde) / (12 * h);
      expect(Math.abs(ev.dGammaTildeDt - fd)).toBeLessThanOrEqual(1e-10);
    }

    // Closed-form exact check 1: single unit W1=[0], b1=[0], W2=[0]
    // softplus(0) = ln(2), tanh(0.5*ln(2)) = 1/3 => gamma_tilde(0.5) = 0.5, d(gamma_tilde)/dt(0.5) = 1.5*ln(2)
    const symMlp: SigmaLegacyMlpWeights = {
      hiddenDim: 1,
      w1: new Float64Array([0.0]),
      b1: new Float64Array([0.0]),
      w2: new Float64Array([0.0]),
    };
    const symMid = evalLegacyMlpScheduleFp64(0.5, symMlp, bounds);
    expect(Math.abs(symMid.gammaTilde - 0.5)).toBeLessThan(1e-14);
    expect(Math.abs(symMid.dGammaTildeDt - 1.5 * Math.LN2)).toBeLessThan(1e-14);

    // Closed-form exact check 2: asymmetric multi-unit with negative raw W1/W2 and nonzero b1
    const asymMlp: SigmaLegacyMlpWeights = {
      hiddenDim: 2,
      w1: new Float64Array([-2.0, 1.5]),
      b1: new Float64Array([0.4, -0.7]),
      w2: new Float64Array([-1.5, 2.0]),
    };
    const sp = (x: number): number => Math.log1p(Math.exp(x));
    const evalRefG = (x: number): number => {
      let sum = 0;
      for (let j = 0; j < 2; j++) {
        const w1 = sp(asymMlp.w1[j]);
        const w2 = 0.01 * sp(asymMlp.w2[j]);
        sum += w2 * Math.tanh(w1 * (x - 0.5) + asymMlp.b1[j]);
      }
      return sum;
    };
    const evalRefGPrime = (x: number): number => {
      let sum = 0;
      for (let j = 0; j < 2; j++) {
        const w1 = sp(asymMlp.w1[j]);
        const w2 = 0.01 * sp(asymMlp.w2[j]);
        const c = Math.cosh(w1 * (x - 0.5) + asymMlp.b1[j]);
        sum += (w2 * w1) / (c * c);
      }
      return sum;
    };
    const refDenom = evalRefG(1.0) - evalRefG(0.0);
    for (const t of [0.1, 0.35, 0.5, 0.85]) {
      const ev = evalLegacyMlpScheduleFp64(t, asymMlp, bounds);
      const refGammaTilde = (evalRefG(t) - evalRefG(0.0)) / refDenom;
      const refDeriv = evalRefGPrime(t) / refDenom;
      expect(Math.abs(ev.gammaTilde - refGammaTilde)).toBeLessThan(1e-14);
      expect(Math.abs(ev.dGammaTildeDt - refDeriv)).toBeLessThan(1e-14);
    }

    // Mode D executes cleanly with scheduleKind: 'legacy_mlp'
    const legacyModeD = runModeDSync({
      weights: W_C1,
      promptTokenIds: [1, 6, 64],
      candidateTokenIds: [70, 75, 88, 97],
      scheduleKind: 'legacy_mlp',
      kappaFb: 1,
      kDiff: 4,
      kRec: 2,
      seed: 123,
    });
    expect(legacyModeD.scheduleKind).toBe('legacy_mlp');
    expect(Number.isFinite(legacyModeD.nelbo)).toBe(true);
    expect(legacyModeD.lDiff).toBeGreaterThan(0);
  });

  it('computes direct sigma = sqrt(sigmoid(gamma)) nonzero at gamma=-20 where FP32 sqrt(1-alpha^2) hits 0', () => {
    const gamma = -20.0;
    const directSigma = sigmaFromGammaFp64(gamma);
    const alphaSqF32 = Math.fround(alphaSqFromGammaFp64(gamma));
    const naiveFp32Sigma = Math.sqrt(Math.max(0, 1.0 - alphaSqF32));

    expect(naiveFp32Sigma).toBe(0.0);
    expect(directSigma).toBeGreaterThan(0.0);
    expect(directSigma).toBeCloseTo(Math.exp(-10.0), 10);
    expect(sigmaFromGammaFp64(-40.0)).toBeGreaterThan(0.0);
  });

  it('keeps deltaVarFp64 >= 0 and finite across gamma_1 in [0, 30] including FP32 cliff zone & Taylor switch', () => {
    const probeGammas = [
      0, 0.5, 2, 4.8548903465271, 6, 7.843, 7.866, 7.971, 9.21, 9.21024, 9.21044, 12, 15, 20, 25, 30,
    ];
    for (let g = 0; g <= 30; g += 0.25) {
      probeGammas.push(g);
    }

    for (const g1 of probeGammas) {
      const dv = computeDeltaVarFp64(g1);
      expect(Number.isFinite(dv)).toBe(true);
      expect(dv).toBeGreaterThanOrEqual(0.0);
      const lPrior = computePriorLossFp64(8, 16, g1);
      expect(Number.isFinite(lPrior)).toBe(true);
      expect(lPrior).toBeGreaterThanOrEqual(0.0);
    }

    // Verify smooth continuity across Taylor switch boundary u = 1e-4 (gamma_1 = ln(9999) ~= 9.21024037)
    const gSwitch = Math.log(9999);
    const dvBelow = computeDeltaVarFp64(gSwitch - 1e-6);
    const dvAbove = computeDeltaVarFp64(gSwitch + 1e-6);
    expect(Math.abs(dvBelow - dvAbove) / dvBelow).toBeLessThan(1e-5);
  });

  it('enforces G2 and G3 strict invariance to Bernstein increments while G1 tracks schedule shape', () => {
    const incFront = makeSyntheticSimplex(32, 'front');
    const incBack = makeSyntheticSimplex(32, 'back');
    const bounds = W_C1.gammaBounds;

    const g2Front = buildTimeGrid('G2_uniform_gamma', 16, incFront, bounds);
    const g2Back = buildTimeGrid('G2_uniform_gamma', 16, incBack, bounds);
    const g2Null = buildTimeGrid('G2_uniform_gamma', 16, null, bounds);
    expect(g2Front.dependsOnScheduleShape).toBe(false);
    expect(maxAbsDiff(g2Front.gammas, g2Back.gammas)).toBe(0);
    expect(maxAbsDiff(g2Front.gammas, g2Null.gammas)).toBe(0);

    const g3Front = buildTimeGrid('G3_edm_sigma', 16, incFront, bounds, 7);
    const g3Back = buildTimeGrid('G3_edm_sigma', 16, incBack, bounds, 7);
    const g3Null = buildTimeGrid('G3_edm_sigma', 16, null, bounds, 7);
    expect(g3Front.dependsOnScheduleShape).toBe(false);
    expect(maxAbsDiff(g3Front.gammas, g3Back.gammas)).toBe(0);
    expect(maxAbsDiff(g3Front.gammas, g3Null.gammas)).toBe(0);

    const g1Front = buildTimeGrid('G1_uniform_t', 16, incFront, bounds);
    const g1Back = buildTimeGrid('G1_uniform_t', 16, incBack, bounds);
    expect(g1Front.dependsOnScheduleShape).toBe(true);
    expect(maxAbsDiff(g1Front.gammas, g1Back.gammas)).toBeGreaterThan(1.0);
  });

  it('verifies U1 (tau < kappa) and U2 (tau < eta) dual sign-flip thresholds and U3 Paper (M) vs HF (M+1)', () => {
    const gammaT = 2.0;
    const gammaS = 1.2;
    const kappa = computeKappaFp64(gammaS, gammaT);
    const eta = computeEtaFp64(gammaS, gammaT);

    // U1 DDPM sign-flip boundary at tau = kappa
    const u1Below = checkSignFlip('U1_ddpm', gammaS, gammaT, kappa - 1e-6);
    const u1At = checkSignFlip('U1_ddpm', gammaS, gammaT, kappa);
    const u1Above = checkSignFlip('U1_ddpm', gammaS, gammaT, kappa + 1e-6);
    expect(u1Below.isSignFlipped).toBe(true);
    expect(u1Below.coeffZ).toBeLessThan(0);
    expect(u1At.isSignFlipped).toBe(false);
    expect(Math.abs(u1At.coeffZ)).toBeLessThan(1e-14);
    expect(u1Above.isSignFlipped).toBe(false);
    expect(u1Above.coeffZ).toBeGreaterThan(0);

    // U2 DDIM sign-flip boundary at tau = eta
    const u2Below = checkSignFlip('U2_ddim', gammaS, gammaT, eta - 1e-6);
    const u2At = checkSignFlip('U2_ddim', gammaS, gammaT, eta);
    const u2Above = checkSignFlip('U2_ddim', gammaS, gammaT, eta + 1e-6);
    expect(u2Below.isSignFlipped).toBe(true);
    expect(u2Below.coeffZ).toBeLessThan(0);
    expect(u2At.isSignFlipped).toBe(false);
    expect(Math.abs(u2At.coeffZ)).toBeLessThan(1e-14);
    expect(u2Above.isSignFlipped).toBe(false);
    expect(u2Above.coeffZ).toBeGreaterThan(0);

    // Canonical Sigma-unreg-3B DDIM-32 threshold (~0.1862)
    const unregStepDelta = (-8.188 - 5.0) / 32;
    expect(computeEtaFp64(5.0 + unregStepDelta, 5.0)).toBeCloseTo(0.1862, 3);

    // tauAlreadyApplied equivalence for U1 and U2
    const rng = createSigmaPrng(777);
    const zT = rng.fillGaussianF64(new Float64Array(16));
    const eC = rng.fillGaussianF64(new Float64Array(16), 0.2);
    const eU = rng.fillGaussianF64(new Float64Array(16), 0.2);
    const eps = rng.fillGaussianF64(new Float64Array(16));
    const alphaT = alphaFromGammaFp64(gammaT);
    const w = 2.0;
    const tau = 0.65;
    const eCfgOnly = computeAffineSteering(eC, eU, zT, alphaT, w, 1.0).eHat;
    const eSteered = computeAffineSteering(eC, eU, zT, alphaT, w, tau).eHat;

    const u1Direct = stepU1DdpmFp64(zT, eCfgOnly, gammaT, gammaS, { tau, noise: eps });
    const u1PreSteered = stepU1DdpmFp64(zT, eSteered, gammaT, gammaS, {
      tau,
      tauAlreadyApplied: true,
      noise: eps,
    });
    expect(maxAbsDiff(u1Direct.zNext, u1PreSteered.zNext)).toBeLessThan(1e-13);

    const u2Direct = stepU2DdimFp64(zT, eCfgOnly, gammaT, gammaS, { tau });
    const u2PreSteered = stepU2DdimFp64(zT, eSteered, gammaT, gammaS, {
      tau,
      tauAlreadyApplied: true,
    });
    expect(maxAbsDiff(u2Direct.zNext, u2PreSteered.zNext)).toBeLessThan(1e-13);

    // U3 never sign-flips, and Paper Alg. 3 (M) vs HF generate() (M+1)
    const u3Status = checkSignFlip('U3_phased_dmd', gammaS, gammaT, 0.1);
    expect(u3Status.isSignFlipped).toBe(false);
    expect(u3Status.coeffZ).toBe(0);

    for (const M of [2, 4, 8, 16]) {
      const paperGrid = buildPhasedDmdGrid(M, W_C1.gammaBounds, 'paper_alg3_M');
      const hfGrid = buildPhasedDmdGrid(M, W_C1.gammaBounds, 'hf_generate_M_plus_1');
      expect(paperGrid.numPasses).toBe(M);
      expect(paperGrid.passGammas).toHaveLength(M);
      expect(paperGrid.initNoiseScale).toBeCloseTo(sigmaFromGammaFp64(W_C1.gammaBounds[1]), 14);
      expect(paperGrid.haltsAtGamma).toBeGreaterThan(W_C1.gammaBounds[0]);

      expect(hfGrid.numPasses).toBe(M + 1);
      expect(hfGrid.passGammas).toHaveLength(M + 1);
      expect(hfGrid.initNoiseScale).toBe(1.0);
      expect(hfGrid.haltsAtGamma).toBe(W_C1.gammaBounds[0]);
    }
  });

  it('enforces Mode-D exclusivity on SNR\'(t) < 0 and throws outside Mode D', () => {
    const ev = evalBernsteinDeCasteljauFp64(0.45, W_C1.bernsteinIncrements, W_C1.gammaBounds);
    const snrPrime = computeModeDSnrPrimeFp64(ev, 'D');
    expect(snrPrime).toBeLessThan(0);
    expect(snrPrime).toBeCloseTo(-ev.dGammaDt * Math.exp(-ev.gamma), 14);

    for (const forbiddenMode of ['A', 'A_prime', 'B', 'C'] as const) {
      expect(() => computeModeDSnrPrimeFp64(ev, forbiddenMode)).toThrow(/exclusive to Mode D/i);
    }

    // 64D sinusoidal gamma features unit-circle identity and pure FP32 phase alignment
    const phi = computeSinusoidalGammaFeaturesFp32(-2.3);
    expect(phi).toHaveLength(64);
    for (let k = 0; k < 32; k++) {
      expect(phi[k] * phi[k] + phi[32 + k] * phi[32 + k]).toBeCloseTo(1.0, 5);
    }

    const freqsFp32 = buildSinusoidalFrequenciesFp32(32);
    expect(freqsFp32).toHaveLength(32);
    for (const gamma of [-5.4150390625, 4.8548903465271]) {
      const phiGamma = computeSinusoidalGammaFeaturesFp32(gamma, 32);
      const gammaF32 = Math.fround(gamma);
      for (let k = 0; k < 32; k++) {
        const expectedExp = k === 0 ? -5.0 : k === 31 ? 5.0 : Math.fround(-5.0 + (10.0 * k) / 31);
        const expectedFreq = Math.fround(Math.exp(expectedExp));
        expect(freqsFp32[k]).toBe(expectedFreq);
        const expectedPhase = Math.fround(gammaF32 * expectedFreq);
        expect(phiGamma[k]).toBe(Math.fround(Math.sin(expectedPhase)));
        expect(phiGamma[32 + k]).toBe(Math.fround(Math.cos(expectedPhase)));
      }
    }
    // Verify k=31 at |gamma| ~ 5.4 matches FP32 multiplication rather than FP64 phase (> 2e-5 distinct)
    const g0 = -5.4150390625;
    const phiG0 = computeSinusoidalGammaFeaturesFp32(g0, 32);
    const fp64Sin31 = Math.fround(Math.sin(g0 * Math.exp(5.0)));
    expect(Math.abs(phiG0[31] - fp64Sin31)).toBeGreaterThan(1e-5);
  });
});

// ============================================================================
// 3. ROPE, YARN & LLAMA-4 SCALING
// ============================================================================

describe('SIGMA1 DeepSeek-V3 YaRN RoPE, Llama-4 Query Scaling & p=257 BF16 Snap', () => {
  it('separates YaRN effective_factor = max_pos/orig_max from attention_scaling === 1.0 (S6)', () => {
    const prodBase = createSigmaYarnConfigFromProd(SIGMA_PROD_CONFIGS['3b'], 'base');
    const prodInst = createSigmaYarnConfigFromProd(SIGMA_PROD_CONFIGS['3b'], 'instruct');
    expect(prodBase.ropeTheta).toBe(1_000_000);
    expect(prodBase.effectiveFactor).toBe(0.25);
    expect(prodBase.nominalFactor).toBe(16.0);
    expect(prodInst.effectiveFactor).toBe(0.5);

    const tblBase = buildSigmaRopeTables(prodBase, 32);
    const tblInst = buildSigmaRopeTables(prodInst, 32);
    expect(tblBase.attentionScaling).toBe(1.0);
    expect(tblInst.attentionScaling).toBe(1.0);
    expect(tblBase.halfDim).toBe(64);

    // Verify low-frequency YaRN plane actually used effectiveFactor (0.25 vs 0.50), not nominalFactor (16.0)
    const lastIdx = tblBase.halfDim - 1;
    expect(tblBase.invFreq[lastIdx]).not.toBeCloseTo(tblInst.invFreq[lastIdx], 6);
    const baseTailFreq = Math.pow(1_000_000, -(2 * lastIdx) / 128);
    expect(tblBase.invFreq[lastIdx]).toBeCloseTo(baseTailFreq / 0.25, 12);
    expect(tblInst.invFreq[lastIdx]).toBeCloseTo(baseTailFreq / 0.5, 12);

    // Split-half rotation preserves norm and relative-position dot product
    const miniTables = buildSigmaRopeTables(createSigmaYarnConfigFromMini(W_C1.config), 64);
    const qBase = new Float64Array([0.7, -0.4, 0.9, 0.3]);
    const kBase = new Float64Array([-0.5, 0.8, 0.2, -0.6]);
    const q1 = Float64Array.from(qBase);
    const k1 = Float64Array.from(kBase);
    applySplitHalfRopeInPlace(q1, 1, 4, 17, miniTables);
    applySplitHalfRopeInPlace(k1, 1, 4, 12, miniTables);
    expect(l2Norm(q1)).toBeCloseTo(l2Norm(qBase), 6);

    const q2 = Float64Array.from(qBase);
    const k2 = Float64Array.from(kBase);
    applySplitHalfRopeInPlace(q2, 1, 4, 5, miniTables);
    applySplitHalfRopeInPlace(k2, 1, 4, 0, miniTables);
    expect(dot(q1, k1)).toBeCloseTo(dot(q2, k2), 5);

    // Non-standard YaRN bounds: low === high AND high < low (betaSlow > betaFast) use Math.max(high - low, 0.001)
    for (const [betaFast, betaSlow] of [
      [8.0, 8.0],
      [1.0, 32.0],
    ] as const) {
      const invertedCfg = {
        ...prodBase,
        betaFast,
        betaSlow,
      };
      const invTbl = buildSigmaRopeTables(invertedCfg, 8);
      expect(invTbl.invFreq).toHaveLength(64);
      const rawLow =
        (invertedCfg.headDim *
          Math.log(invertedCfg.originalMaxPositionEmbeddings / (betaFast * 2.0 * Math.PI))) /
        (2.0 * Math.log(invertedCfg.ropeTheta));
      const rawHigh =
        (invertedCfg.headDim *
          Math.log(invertedCfg.originalMaxPositionEmbeddings / (betaSlow * 2.0 * Math.PI))) /
        (2.0 * Math.log(invertedCfg.ropeTheta));
      const low = Math.max(Math.floor(rawLow), 0);
      const high = Math.min(Math.ceil(rawHigh), invertedCfg.headDim - 1);
      if (betaSlow > betaFast) {
        expect(high).toBeLessThan(low);
      }
      const denom = Math.max(high - low, 0.001);
      for (let i = 0; i < invTbl.halfDim; i++) {
        const baseFreq = Math.pow(invertedCfg.ropeTheta, -(2 * i) / invertedCfg.headDim);
        const interpFreq = baseFreq / invertedCfg.effectiveFactor;
        const ramp = Math.min(1.0, Math.max(0.0, (i - low) / denom));
        const expected = interpFreq * ramp + baseFreq * (1.0 - ramp);
        expect(Number.isFinite(invTbl.invFreq[i])).toBe(true);
        expect(Math.abs(invTbl.invFreq[i] - expected)).toBeLessThan(1e-14);
      }
    }
  });

  it('applies Llama-4 query scaling exact 1.0 for pos < 16384 and > 1.0 for pos >= 16384', () => {
    for (const pos of [0, 1, 127, 4096, 8192, 16383]) {
      expect(computeLlama4QueryScale(pos)).toBe(1.0);
    }

    const s16384 = computeLlama4QueryScale(16384);
    const s32768 = computeLlama4QueryScale(32768);
    expect(s16384).toBeCloseTo(1.0 + 0.1 * Math.log(2), 14);
    expect(s16384).toBeGreaterThan(1.0);
    expect(s32768).toBeCloseTo(1.0 + 0.1 * Math.log(3), 14);
    expect(s32768).toBeGreaterThan(s16384);

    const qBelow = new Float32Array([1.5, -2.0, 0.5, 3.0]);
    const orig = Float32Array.from(qBelow);
    expect(applyLlama4QueryScaleInPlace(qBelow, 1, 4, 16383)).toBe(1.0);
    expect(maxAbsDiff(qBelow, orig)).toBe(0);

    const qAt = Float32Array.from(orig);
    const applied = applyLlama4QueryScaleInPlace(qAt, 1, 4, 16384);
    expect(applied).toBe(s16384);
    for (let i = 0; i < qAt.length; i++) {
      expect(qAt[i]).toBeCloseTo(orig[i] * s16384, 5);
    }
  });

  it('reproduces p = 257 IEEE-754 bfloat16 snap of exact -1.0 rad (-57.30 deg)', () => {
    expect(f32ToBf16(256)).toBe(256);
    expect(f32ToBf16(257)).toBe(256);
    expect(f32ToBf16(259)).toBe(260);

    const probe = probeBf16RopeSnapAt257();
    expect(probe.position).toBe(257);
    expect(probe.snappedPosition).toBe(256);
    expect(probe.deltaAngleRad).toBe(-1.0);
    expect(probe.deltaAngleDeg).toBeCloseTo(-57.29577951308232, 8);
    expect(Number(probe.deltaAngleDeg.toFixed(2))).toBe(-57.3);
  });
});

// ============================================================================
// 4. ATTENTION MASKS & LAYER-N_L ZERO-OUT PRUNING
// ============================================================================

describe('SIGMA1 Attention Masks (M1-M5, M3_alt, M_III_A) & Live Layer-N_L Zero-Out Hook', () => {
  it('computes exact Pi_M pair counts across all 7 masks and verifies M3 1x prefix conservation', () => {
    const T = 10;
    const L = 8;
    const k = 3;
    const lCand = 11;

    const specs = [
      { spec: { kind: 'M1' as const, cachedPrefixLen: T, qRows: L }, expected: L * T + (L * (L + 1)) / 2 },
      { spec: { kind: 'M2' as const, cachedPrefixLen: T, blockSize: L }, expected: L * T + L * L },
      { spec: { kind: 'M3' as const, cachedPrefixLen: T, blockSize: L }, expected: L * T + 2 * L * L },
      { spec: { kind: 'M3_alt' as const, cachedPrefixLen: T, blockSize: L }, expected: 2 * L * T + 2 * L * L },
      {
        spec: { kind: 'M4' as const, cachedPrefixLen: T, cleanRows: k, blockSize: L, includeUncond: false },
        expected: k * T + (k * (k + 1)) / 2 + L * (T + k) + L * L,
      },
      {
        spec: { kind: 'M4' as const, cachedPrefixLen: T, cleanRows: k, blockSize: L, includeUncond: true },
        expected: k * T + (k * (k + 1)) / 2 + L * (T + k) + 2 * L * L,
      },
      { spec: { kind: 'M5' as const, cachedPrefixLen: T, candidateLen: lCand }, expected: lCand * T + lCand * lCand },
      {
        spec: { kind: 'M_III_A' as const, cachedPrefixLen: T, blockSize: L },
        expected: (L + 1) * (T + 1) + L * L,
      },
    ];

    for (const { spec, expected } of specs) {
      expect(computeExactAttentionPairs(spec.kind, spec)).toBe(expected);
      const mask = buildSigmaAttentionMask(spec);
      expect(mask.allowedPairs).toBe(expected);
      let popcount = 0;
      for (let i = 0; i < mask.allow.length; i++) {
        popcount += mask.allow[i];
      }
      expect(popcount).toBe(expected);
    }

    // M3 1x prefix conservation: U rows have exact zero weight on prefix 0..T-1
    const m3 = buildSigmaAttentionMask({ kind: 'M3', cachedPrefixLen: T, blockSize: L });
    const m3Alt = buildSigmaAttentionMask({ kind: 'M3_alt', cachedPrefixLen: T, blockSize: L });
    expect(m3.preservesSinglePrefixRead).toBe(true);
    expect(m3Alt.preservesSinglePrefixRead).toBe(false);
    expect(m3Alt.allowedPairs - m3.allowedPairs).toBe(L * T);

    for (let u = 0; u < L; u++) {
      const row = L + u;
      expect(m3.queryRoles[row]).toBe('U');
      for (let c = 0; c < T + L; c++) {
        expect(m3.allow[row * m3.numKeys + c]).toBe(0);
      }
    }

    // Live GQA check: U-branch outputs & captured attention weights have zero prefix leakage
    const rng = createSigmaPrng(404);
    const q = rng.fillGaussianF32(new Float32Array(2 * L * 32));
    const kCacheA = rng.fillGaussianF32(new Float32Array(T * 8));
    const vCacheA = rng.fillGaussianF32(new Float32Array(T * 8));
    const kCacheB = rng.fillGaussianF32(new Float32Array(T * 8));
    const vCacheB = rng.fillGaussianF32(new Float32Array(T * 8));
    const kCur = rng.fillGaussianF32(new Float32Array(2 * L * 8));
    const vCur = rng.fillGaussianF32(new Float32Array(2 * L * 8));

    const resA = runGqaAttention({
      q,
      kCache: kCacheA,
      vCache: vCacheA,
      kCur,
      vCur,
      mask: m3,
      qRows: 2 * L,
      cachedPrefixLen: T,
      numQueryHeads: 8,
      numKvHeads: 2,
      headDim: 4,
      captureHeadIndex: 0,
    });
    const resB = runGqaAttention({
      q,
      kCache: kCacheB,
      vCache: vCacheB,
      kCur,
      vCur,
      mask: m3,
      qRows: 2 * L,
      cachedPrefixLen: T,
      numQueryHeads: 8,
      numKvHeads: 2,
      headDim: 4,
    });

    // U rows (L..2L-1) have exact 0.0 weight on prefix 0..T-1 and 0.0 output delta when KV prefix changes
    for (let u = 0; u < L; u++) {
      const row = L + u;
      for (let c = 0; c < T; c++) {
        expect(resA.inspectedHeadWeights![row * m3.numKeys + c]).toBe(0);
      }
    }
    expect(maxAbsDiff(resA.output.subarray(L * 32), resB.output.subarray(L * 32))).toBe(0);
    expect(maxAbsDiff(resA.output.subarray(0, L * 32), resB.output.subarray(0, L * 32))).toBeGreaterThan(
      1e-3,
    );

    // Analytical Mode C pair parity check
    const parity = computeModeCPairParity(13, 8);
    expect(parity.exactParity).toBe(true);
    expect(parity.activeRows).toBe(17);
    expect(parity.closedFormPairs).toBe(17 * 13 + (3 * 64 + 8) / 2);
  });

  it('proves exact dead dense fraction 35/37 (3B/C1) and 25/26 (8B/C2)', () => {
    for (const cfg of [SIGMA_PROD_CONFIGS['3b'], SIGMA_MINI_CONFIGS['3b']]) {
      const res = computeLayerNLDeadDenseFraction(cfg);
      expect(res.numerator).toBe(35);
      expect(res.denominator).toBe(37);
      expect(res.fraction).toBeCloseTo(35 / 37, 15);
      expect(res.liveOpCountM4M1).toBe(3);
      expect(res.deadOpCountM4M1).toBe(7);
    }
    for (const cfg of [SIGMA_PROD_CONFIGS['8b'], SIGMA_MINI_CONFIGS['8b']]) {
      const res = computeLayerNLDeadDenseFraction(cfg);
      expect(res.numerator).toBe(25);
      expect(res.denominator).toBe(26);
      expect(res.fraction).toBeCloseTo(25 / 26, 15);
    }
  });

  it('proves Live Layer-N_L Zero-Out Hook produces exact 0.000000 delta at N_L vs non-zero at N_L - 1', () => {
    for (const weights of [W_C1, W_C2]) {
      const nL = weights.config.numHiddenLayers;
      const d = weights.config.hiddenSize;
      const dKv = weights.config.kvProjOutDim;
      const kClean = 3;
      const lPrime = 8;

      const kv = createKvCacheSlab(weights, 32);
      encodeCleanTokensToKvCache([1, 6, 64, 70], kv, weights);
      const tPrev = kv.materializedLen;

      const rng = createSigmaPrng(9001);
      const zT = rng.fillGaussianF64(new Float64Array(lPrime * 16));
      const l0 = assembleLayer0Continuous(zT, null, 1.5, false, weights);
      const cleanHidden = embedCleanTokens([72, 75, 88], weights);

      const packedInput = new Float32Array((kClean + lPrime) * d);
      packedInput.set(cleanHidden, 0);
      packedInput.set(l0.hCond, kClean * d);

      const maskM4 = buildSigmaAttentionMask({
        kind: 'M4',
        cachedPrefixLen: tPrev,
        cleanRows: kClean,
        blockSize: lPrime,
        includeUncond: false,
      });
      const posIds = new Int32Array(kClean + lPrime);
      for (let i = 0; i < kClean + lPrime; i++) {
        posIds[i] = tPrev + i;
      }

      const baseline = runBackboneForward({
        weights,
        inputHidden: packedInput,
        mask: maskM4,
        positionIds: posIds,
        kvCache: kv,
      });

      const prunedAtNL = runBackboneForward({
        weights,
        inputHidden: packedInput,
        mask: maskM4,
        positionIds: posIds,
        kvCache: kv,
        zeroOutPrunedRowMask: { layerIndex: nL, rowIndices: [0, 1, 2] },
      });

      const prunedAtNLMinus1 = runBackboneForward({
        weights,
        inputHidden: packedInput,
        mask: maskM4,
        positionIds: posIds,
        kvCache: kv,
        zeroOutPrunedRowMask: { layerIndex: nL - 1, rowIndices: [0, 1, 2] },
      });

      // At layer N_L: noisy block outputs & ALL persistent KV writes have EXACT 0.000000 delta
      expect(
        maxAbsDiff(
          baseline.finalHidden.subarray(kClean * d),
          prunedAtNL.finalHidden.subarray(kClean * d),
        ),
      ).toBe(0);
      for (let l = 0; l < nL; l++) {
        expect(
          maxAbsDiff(
            baseline.keys[l].subarray(0, kClean * dKv),
            prunedAtNL.keys[l].subarray(0, kClean * dKv),
          ),
        ).toBe(0);
        expect(
          maxAbsDiff(
            baseline.values[l].subarray(0, kClean * dKv),
            prunedAtNL.values[l].subarray(0, kClean * dKv),
          ),
        ).toBe(0);
      }
      // Clean rows' finalHidden genuinely zeroed (Ops 4-10 zeroed)
      expect(l2Norm(prunedAtNL.finalHidden.subarray(0, kClean * d))).toBe(0);

      // At layer N_L - 1: strictly NON-ZERO corruption on both noisy outputs & final-layer KV
      expect(
        maxAbsDiff(
          baseline.finalHidden.subarray(kClean * d),
          prunedAtNLMinus1.finalHidden.subarray(kClean * d),
        ),
      ).toBeGreaterThan(1e-4);
      expect(
        maxAbsDiff(
          baseline.keys[nL - 1].subarray(0, kClean * dKv),
          prunedAtNLMinus1.keys[nL - 1].subarray(0, kClean * dKv),
        ),
      ).toBeGreaterThan(1e-4);
      expect(
        maxAbsDiff(
          baseline.values[nL - 1].subarray(0, kClean * dKv),
          prunedAtNLMinus1.values[nL - 1].subarray(0, kClean * dKv),
        ),
      ).toBeGreaterThan(1e-4);
    }
  });
});

// ============================================================================
// 5. NON-COLLAPSIBLE READOUT, OP-LOGITPOST, A-10 TILING, A-11, A-12
// ============================================================================

describe('SIGMA1 Readout, Op-LogitPost, A-10 Online Tiling (<= 1 ULP), A-11 & A-12', () => {
  it('normalizes NLCDEmbeddingMatrix with m / (||m|| + 1e-8) yielding zero on 0-row and 0.5 norm on 1e-8-row', () => {
    const raw = new Float32Array(3 * 16);
    // Row 0: exact zero vector
    // Row 1: exact norm 1e-8
    raw[16] = 1e-8;
    // Row 2: normal vector
    raw[32] = 3.0;
    raw[33] = 4.0;

    const normed = normalizeEmbeddingMatrixFp32(raw, 3, 16, 1e-8);
    for (let i = 0; i < normed.length; i++) {
      expect(Number.isFinite(normed[i])).toBe(true);
    }

    // Row 0: exact zero vector, zero NaN
    expect(l2Norm(normed.subarray(0, 16))).toBe(0.0);
    // Row 1: norm === 1e-8 / (1e-8 + 1e-8) === 0.5
    expect(l2Norm(normed.subarray(16, 32))).toBeCloseTo(0.5, 6);
    // Row 2: norm === 5 / (5 + 1e-8) ~= 1.0
    expect(l2Norm(normed.subarray(32, 48))).toBeCloseTo(1.0, 6);
  });

  it('defaults Op-LogitPost ON upstream of argmax and cleanly ablates it when disabled', () => {
    const d = W_C1.config.hiddenSize;
    const V = W_C1.config.vocabSize;
    const dE = W_C1.config.latentDim;

    const hidden = new Float32Array(d); // zero hidden => headLogits == 0
    const targetToken = 42;
    const zT = new Float64Array(dE);
    for (let j = 0; j < dE; j++) {
      zT[j] = W_C1.eTilde[targetToken * dE + j];
    }

    const withPrior = denseReadoutFp64Acc({
      hidden,
      diffusionHead: W_C1.diffusionHead,
      eTilde: W_C1.eTilde,
      zT,
      alphaT: alphaFromGammaFp64(-3.0),
      sigmaT: sigmaFromGammaFp64(-3.0),
      seqLen: 1,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
    });
    expect(withPrior.outputPriorEnabled).toBe(true);
    expect(withPrior.argmaxTokenIds[0]).toBe(targetToken);
    expect(l2Norm(withPrior.priorLogits)).toBeGreaterThan(0);

    const withoutPrior = denseReadoutFp64Acc({
      hidden,
      diffusionHead: W_C1.diffusionHead,
      eTilde: W_C1.eTilde,
      zT,
      alphaT: alphaFromGammaFp64(-3.0),
      sigmaT: sigmaFromGammaFp64(-3.0),
      seqLen: 1,
      hiddenSize: d,
      vocabSize: V,
      latentDim: dE,
      disableOutputPrior: true,
    });
    expect(withoutPrior.outputPriorEnabled).toBe(false);
    expect(l2Norm(withoutPrior.priorLogits)).toBe(0);
    expect(maxAbsDiff(withoutPrior.posteriorLogits, withoutPrior.headLogits)).toBe(0);
  });

  it('proves A-10 online tiled readout (B_V=64, FP64-acc) <= 1 ULP vs dense at V=256 and V=1,920 (30x64)', () => {
    const rng = createSigmaPrng(2026);
    const seqLen = 8;
    const d = W_C1.config.hiddenSize;
    const dE = W_C1.config.latentDim;
    const alphaT = alphaFromGammaFp64(-1.2);
    const sigmaT = sigmaFromGammaFp64(-1.2);
    const hidden = rng.fillGaussianF32(new Float32Array(seqLen * d), 0.9);
    const zT = rng.fillGaussianF64(new Float64Array(seqLen * dE), 1.0);

    // Case 1: V = 256 (4 x 64)
    const dense256 = denseReadoutFp64Acc({
      hidden,
      diffusionHead: W_C1.diffusionHead,
      eTilde: W_C1.eTilde,
      zT,
      alphaT,
      sigmaT,
      seqLen,
      hiddenSize: d,
      vocabSize: 256,
      latentDim: dE,
    });
    const tiled256 = tiledReadoutOnlineFp64Acc(
      {
        hidden,
        diffusionHead: W_C1.diffusionHead,
        eTilde: W_C1.eTilde,
        zT,
        alphaT,
        sigmaT,
        seqLen,
        hiddenSize: d,
        vocabSize: 256,
        latentDim: dE,
        denseReference: dense256.expectedEmbed,
      },
      64,
    );
    expect(tiled256.numTiles).toBe(4);
    expect(tiled256.maxUlpVsDense).toBeLessThanOrEqual(1);
    expect(Array.from(tiled256.argmaxTokenIds)).toEqual(Array.from(dense256.argmaxTokenIds));
    expect(tiled256.peakTileBufferBytes).toBeLessThan(tiled256.denseLogitsBufferBytes);

    // Case 2: V = 1,920 (30 x 64)
    const V1920 = 1920;
    const head1920 = rng.fillGaussianF32(new Float32Array(V1920 * d), 1.5 / Math.sqrt(d));
    const rawE1920 = rng.fillGaussianF32(new Float32Array(V1920 * dE), 1.0);
    const eTilde1920 = normalizeEmbeddingMatrixFp32(rawE1920, V1920, dE, 1e-8);

    const dense1920 = denseReadoutFp64Acc({
      hidden,
      diffusionHead: head1920,
      eTilde: eTilde1920,
      zT,
      alphaT,
      sigmaT,
      seqLen,
      hiddenSize: d,
      vocabSize: V1920,
      latentDim: dE,
    });
    const tiled1920 = tiledReadoutOnlineFp64Acc(
      {
        hidden,
        diffusionHead: head1920,
        eTilde: eTilde1920,
        zT,
        alphaT,
        sigmaT,
        seqLen,
        hiddenSize: d,
        vocabSize: V1920,
        latentDim: dE,
        denseReference: dense1920.expectedEmbed,
      },
      64,
    );
    expect(tiled1920.numTiles).toBe(30);
    expect(tiled1920.maxUlpVsDense).toBeLessThanOrEqual(1);
    expect(Array.from(tiled1920.argmaxTokenIds)).toEqual(Array.from(dense1920.argmaxTokenIds));
    expect(tiled1920.peakTileBufferBytes).toBe(64 * 4);
    expect(tiled1920.denseLogitsBufferBytes).toBe(seqLen * V1920 * 4);
  });

  it('proves A-11 curved locus stays <= 1 while linear ray escapes B^16, and A-12 tail closure < 1e-12', () => {
    const rng = createSigmaPrng(1112);
    const V = 256;
    const dE = 16;
    const logitsHead = rng.fillGaussianF32(new Float32Array(V), 1.4);
    const logitsPrior = rng.fillGaussianF32(new Float32Array(V), 0.3);
    const cValues = [0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];

    const curve = evaluateScalingHomogeneityCurve(logitsHead, logitsPrior, W_C1.eTilde, cValues, dE);
    expect(curve).toHaveLength(cValues.length);
    for (const pt of curve) {
      expect(pt.nonlinearNorm).toBeLessThanOrEqual(1.0 + 1e-12);
    }
    const atOne = curve.find((p) => p.scaleC === 1.0)!;
    const atMax = curve[curve.length - 1];
    expect(atOne.deviationNorm).toBeLessThan(1e-14);
    expect(atMax.linearEscapesBall).toBe(true);
    expect(atMax.linearRayNorm).toBeGreaterThan(1.0);
    expect(atMax.deviationNorm).toBeGreaterThan(1.0);

    // A-12 progressive accumulation + exact tail closure < 1e-12
    const dense = denseReadoutFp64Acc({
      hidden: rng.fillGaussianF32(new Float32Array(W_C1.config.hiddenSize), 1.0),
      diffusionHead: W_C1.diffusionHead,
      eTilde: W_C1.eTilde,
      zT: rng.fillGaussianF64(new Float64Array(dE)),
      alphaT: alphaFromGammaFp64(-0.5),
      sigmaT: sigmaFromGammaFp64(-0.5),
      seqLen: 1,
      hiddenSize: W_C1.config.hiddenSize,
      vocabSize: V,
      latentDim: dE,
    });
    const prog = computeProgressiveAccumulation(dense.probs, W_C1.eTilde, 16);
    expect(prog.topK).toBe(16);
    expect(prog.steps).toHaveLength(16);
    for (let i = 1; i < prog.steps.length; i++) {
      expect(prog.steps[i].prob).toBeLessThanOrEqual(prog.steps[i - 1].prob);
    }
    expect(prog.steps[15].cumulativeProb + prog.tailProb).toBeCloseTo(1.0, 5);
    expect(prog.closureError).toBeLessThan(1e-12);
  });
});

// ============================================================================
// 6. STEERING CONE, 16D GEOMETRY, 2D INVERSION, RANK GATE & A-17
// ============================================================================

describe('SIGMA1 16D Hypersphere Projection, Steering Cone, 2D Inversion, Guard #5 & A-17', () => {
  it('constructs orthonormal FP64 Q_3, live rho_3(x) distinct from 18.75% ref, and linear projections', () => {
    const rng = createSigmaPrng(31415);
    const v1 = rng.fillGaussianF64(new Float64Array(16));
    const v2 = rng.fillGaussianF64(new Float64Array(16));
    const v3 = rng.fillGaussianF64(new Float64Array(16));

    for (const basis of [
      computeProjectionBasis3DFp64('trajectory', [v1, v2, v3]),
      computeProjectionBasis3DFp64('steering', [v1]),
      computeProjectionBasis3DFp64('trajectory', []),
      computeProjectionBasis3DFp64('vocab_svd', [], W_C1.eTilde),
    ]) {
      const cols = [basis.q1, basis.q2, basis.q3];
      for (let i = 0; i < 3; i++) {
        expect(l2Norm(cols[i])).toBeCloseTo(1.0, 13);
        for (let j = i + 1; j < 3; j++) {
          expect(Math.abs(dot(cols[i], cols[j]))).toBeLessThan(1e-13);
        }
      }
      expect(basis.isotropicEnergyRef).toBe(ISOTROPIC_RHO3_REF);
      expect(basis.rmsProjectedRadius).toBe(RMS_PROJECTED_RADIUS_16D);
    }

    const basis = computeProjectionBasis3DFp64('trajectory', [v1, v2, v3]);
    // In-subspace vector has rho_3 ~= 1.0 (distinct from 18.75% isotropic ref)
    const rhoIn = computeRetainedEnergyRho3(basis.q1, basis);
    expect(rhoIn).toBeCloseTo(1.0, 14);
    expect(Math.abs(rhoIn - ISOTROPIC_RHO3_REF)).toBeGreaterThan(0.5);

    // Orthogonal complement vector has rho_3 ~= 0.0 (distinct from 18.75% ref)
    const ortho = new Float64Array(16);
    ortho[7] = 1.0;
    for (const q of [basis.q1, basis.q2, basis.q3]) {
      const p = dot(ortho, q);
      for (let i = 0; i < 16; i++) ortho[i] -= p * q[i];
    }
    const rhoOut = computeRetainedEnergyRho3(ortho, basis);
    expect(rhoOut).toBeLessThan(1e-14);
    expect(computeRetainedEnergyRho3(new Float64Array(16), basis)).toBe(0);

    // Linear projection preserves interior radius (< 1 for out-of-subspace unit vector, never S^2 re-normed)
    const unitMix = new Float64Array(16);
    const orthoNorm = l2Norm(ortho);
    for (let i = 0; i < 16; i++) {
      unitMix[i] = 0.6 * basis.q1[i] + 0.8 * (ortho[i] / orthoNorm);
    }
    const proj = projectTo3D(unitMix, basis);
    expect(l2Norm(proj)).toBeCloseTo(0.6, 12);
    expect(l2Norm(proj)).toBeLessThan(1.0);
  });

  it('verifies commutative affine steering, ray-sphere exit ||e_c + s_max*d|| == 1, and < 1e-10 2D inversion', () => {
    const eC = new Float64Array(16);
    const eU = new Float64Array(16);
    const zT = new Float64Array(16);
    eC[0] = 0.35;
    eC[1] = 0.25;
    eC[2] = 0.15;
    eU[0] = -0.15;
    eU[1] = 0.45;
    eU[2] = 0.10;
    zT[0] = 0.10;
    zT[1] = -0.30;
    zT[2] = 0.20;
    zT[3] = 0.40;
    const alphaT = 0.8;
    const w = 2.35;
    const tau = 0.62;

    const direct = computeAffineSteering(eC, eU, zT, alphaT, w, tau);
    // Commutativity: CFG first then ST === ST first then CFG
    const cfgFirst = new Float64Array(16);
    const cfgThenSt = new Float64Array(16);
    const stFirstC = new Float64Array(16);
    const stFirstU = new Float64Array(16);
    const stThenCfg = new Float64Array(16);
    for (let i = 0; i < 16; i++) {
      const zScaled = zT[i] / alphaT;
      cfgFirst[i] = w * eC[i] + (1 - w) * eU[i];
      cfgThenSt[i] = (1 / tau) * cfgFirst[i] + (1 - 1 / tau) * zScaled;

      stFirstC[i] = (1 / tau) * eC[i] + (1 - 1 / tau) * zScaled;
      stFirstU[i] = (1 / tau) * eU[i] + (1 - 1 / tau) * zScaled;
      stThenCfg[i] = w * stFirstC[i] + (1 - w) * stFirstU[i];
    }
    expect(maxAbsDiff(direct.eHat, cfgThenSt)).toBeLessThan(1e-14);
    expect(maxAbsDiff(direct.eHat, stThenCfg)).toBeLessThan(1e-14);
    expect(direct.escapesUnitBall).toBe(true);
    expect(direct.normEHat).toBeGreaterThan(1.0);

    // Exact ray-sphere exit for both positive and negative <e_c, d>
    for (const dir of [direct.u, direct.v, direct.u.map((x) => -x)]) {
      const sMax = computeRaySphereExit(eC, dir);
      expect(sMax).not.toBeNull();
      expect(sMax!).toBeGreaterThan(0);
      const hit = new Float64Array(16);
      for (let i = 0; i < 16; i++) hit[i] = eC[i] + sMax! * dir[i];
      expect(l2Norm(hit)).toBeCloseTo(1.0, 12);
    }
    expect(computeRaySphereExit(eC, new Float64Array(16))).toBeNull();

    // Exact 2D Gram inversion round-trip < 1e-10 when rank = 2
    const analysis = analyzeSteeringConeAndDisk2D(eC, eU, zT, alphaT, 5.0, 0.2, 2.5, w, tau);
    expect(analysis.rank).toBe(2);
    expect(analysis.canInvert2D).toBe(true);
    expect(analysis.isInvertible2D).toBe(true);

    const inv = invertSteeringPoint2D(analysis.disk, analysis.eHat2D, 5.0, 0.2);
    expect(inv.valid).toBe(true);
    expect(Math.abs(inv.guidanceScale - w)).toBeLessThan(1e-10);
    expect(Math.abs(inv.scoreTemp - tau)).toBeLessThan(1e-10);
    expect(inv.residualNorm).toBeLessThan(1e-10);
    expect(maxAbsDiff(inv.eHat, direct.eHat)).toBeLessThan(1e-10);

    // Bare SigmaCoplanarDisk2D (without Extended eCond/rayU/rayV) retains exact 16D cPerp reconstruction
    expect(analysis.disk.dPerp).toBeGreaterThan(1e-2);
    const bareDisk: SigmaCoplanarDisk2D = {
      rank: analysis.disk.rank,
      isInvertible2D: analysis.disk.isInvertible2D,
      basisQ1: analysis.disk.basisQ1,
      basisQ2: analysis.disk.basisQ2,
      cPerp: analysis.disk.cPerp,
      dPerp: analysis.disk.dPerp,
      diskRadius: analysis.disk.diskRadius,
      eCond2D: analysis.disk.eCond2D,
      eHat2D: analysis.disk.eHat2D,
      rayU2D: analysis.disk.rayU2D,
      rayV2D: analysis.disk.rayV2D,
      clipRadius: analysis.disk.clipRadius,
      conditionNumber: analysis.disk.conditionNumber,
      fallbackNotice: analysis.disk.fallbackNotice,
    };
    const invBare = invertSteeringPoint2D(bareDisk, analysis.eHat2D, 5.0, 0.2);
    expect(invBare.valid).toBe(true);
    expect(maxAbsDiff(invBare.eHat, direct.eHat)).toBeLessThan(1e-10);
    expect(maxAbsDiff(invBare.eHat, inv.eHat)).toBeLessThan(1e-12);
  });

  it('cleanly disables 2D inversion for degenerate rank=1 (e_u==e_c, collinear, ill-conditioned) and rank=0', () => {
    const eC = new Float64Array(16);
    eC[0] = 0.4;
    eC[1] = 0.2;
    const zT = new Float64Array(16);
    zT[2] = 0.6;
    const alphaT = 0.8;

    // Rank 1: e_u == e_c (u = 0)
    const r1Equal = analyzeSteeringConeAndDisk2D(eC, eC, zT, alphaT, 4.0, 0.2);
    expect(r1Equal.rank).toBe(1);
    expect(r1Equal.canInvert2D).toBe(false);
    expect(invertSteeringPoint2D(r1Equal.disk, [0.5, 0.5], 4.0, 0.2).valid).toBe(false);

    // Rank 1: collinear u || v
    const eUCollinear = new Float64Array(16);
    for (let i = 0; i < 16; i++) {
      const vI = eC[i] - zT[i] / alphaT;
      eUCollinear[i] = eC[i] - 0.5 * vI;
    }
    const r1Collinear = analyzeSteeringConeAndDisk2D(eC, eUCollinear, zT, alphaT, 4.0, 0.2);
    expect(r1Collinear.rank).toBe(1);
    expect(r1Collinear.canInvert2D).toBe(false);
    expect(invertSteeringPoint2D(r1Collinear.disk, [0.5, 0.5], 4.0, 0.2).valid).toBe(false);

    // Rank 1: ill-conditioned orthogonal rays (|sin(theta)| = 1, ||u|| = 1, ||v|| = 5e-4 => kappa_2 = 2000 >= 1e3)
    const eUIll = Float64Array.from(eC);
    eUIll[4] -= 1.0;
    const zTIll = Float64Array.from(eC, (x) => x * alphaT);
    zTIll[5] -= 5e-4 * alphaT;
    const r1Ill = analyzeSteeringConeAndDisk2D(eC, eUIll, zTIll, alphaT, 4.0, 0.2);
    expect(r1Ill.rank).toBe(1);
    expect(r1Ill.canInvert2D).toBe(false);
    expect(r1Ill.conditionNumber).not.toBeNull();
    expect(r1Ill.conditionNumber!).toBeGreaterThanOrEqual(1e3);
    expect(invertSteeringPoint2D(r1Ill.disk, [0.5, 0.5], 4.0, 0.2).valid).toBe(false);

    // Rank 0: e_u == e_c and z_t / alpha_t == e_c (u = v = 0)
    const zMatch = new Float64Array(16);
    for (let i = 0; i < 16; i++) zMatch[i] = eC[i] * alphaT;
    const r0 = analyzeSteeringConeAndDisk2D(eC, eC, zMatch, alphaT, 4.0, 0.2);
    expect(r0.rank).toBe(0);
    expect(r0.canInvert2D).toBe(false);
    expect(r0.conditionNumber).toBeNull();
    expect(invertSteeringPoint2D(r0.disk, [0.5, 0.5], 4.0, 0.2).valid).toBe(false);

    // Bare rank-1 disk refusal still preserves cPerp in reconstructed base eHat === e_c
    const bareR1: SigmaCoplanarDisk2D = {
      rank: r1Equal.disk.rank,
      isInvertible2D: r1Equal.disk.isInvertible2D,
      basisQ1: r1Equal.disk.basisQ1,
      basisQ2: r1Equal.disk.basisQ2,
      cPerp: r1Equal.disk.cPerp,
      dPerp: r1Equal.disk.dPerp,
      diskRadius: r1Equal.disk.diskRadius,
      eCond2D: r1Equal.disk.eCond2D,
      eHat2D: r1Equal.disk.eHat2D,
      rayU2D: r1Equal.disk.rayU2D,
      rayV2D: r1Equal.disk.rayV2D,
      clipRadius: r1Equal.disk.clipRadius,
      conditionNumber: r1Equal.disk.conditionNumber,
      fallbackNotice: r1Equal.disk.fallbackNotice,
    };
    const bareR1Inv = invertSteeringPoint2D(bareR1, [0.5, 0.5], 4.0, 0.2);
    expect(bareR1Inv.valid).toBe(false);
    expect(maxAbsDiff(bareR1Inv.eHat, eC)).toBeLessThan(1e-12);
  });

  it('enforces A-17 zero-halving truth table (LCFG w/ SC = 2L\', LT w/ SC = 2L\', uncomposed throws)', () => {
    for (const L of [8, 32]) {
      expect(getA17SoftmaxRowCount(L, { contractId: 'unguided_or_st', selfCondActive: false })).toBe(L);
      expect(getA17SoftmaxRowCount(L, { contractId: 'unguided_or_st', selfCondActive: true })).toBe(L);

      expect(getA17SoftmaxRowCount(L, { contractId: 'emb_cfg_with_st', selfCondActive: false })).toBe(2 * L);
      expect(getA17SoftmaxRowCount(L, { contractId: 'emb_cfg_with_st', selfCondActive: true })).toBe(2 * L);

      // LCFG with active SC: ZERO halving (2 * L')
      expect(getA17SoftmaxRowCount(L, { contractId: 'prenorm_lcfg', selfCondActive: false })).toBe(L);
      expect(getA17SoftmaxRowCount(L, { contractId: 'prenorm_lcfg', selfCondActive: true })).toBe(2 * L);

      // LT with active SC: DOUBLED vs ST (2 * L')
      expect(getA17SoftmaxRowCount(L, { contractId: 'prenorm_lt', selfCondActive: false })).toBe(L);
      expect(getA17SoftmaxRowCount(L, { contractId: 'prenorm_lt', selfCondActive: true })).toBe(2 * L);

      // LT + Emb-CFG
      expect(
        getA17SoftmaxRowCount(L, { contractId: 'prenorm_lt_with_emb_cfg', selfCondActive: false }),
      ).toBe(2 * L);
      expect(
        getA17SoftmaxRowCount(L, { contractId: 'prenorm_lt_with_emb_cfg', selfCondActive: true }),
      ).toBe(3 * L);

      // Pre-norm LCFG + Pre-norm LT is uncomposed
      expect(() =>
        getA17SoftmaxRowCount(L, {
          cfgKind: 'prenorm_lcfg',
          tempKind: 'prenorm_lt',
          selfCondActive: true,
        }),
      ).toThrow(/uncomposed/i);
    }
  });
});

// ============================================================================
// 7. FORWARD, 4L CHUNK EQUIVALENCE, MODES A/A'/B, A-06 DRAG & 0.9 STABILIZATION
// ============================================================================

describe('SIGMA1 Forward, 4L Chunk Equivalence, Modes A/A\'/B, A-06 Drag & 0.9 Stabilization', () => {
  it('proves 4L chunked forward === unchunked forward bit-for-bit (0 diff) across C1 (26L) and C2 (34L)', () => {
    for (const weights of [W_C1, W_C2]) {
      const nL = weights.config.numHiddenLayers;
      const kv = createKvCacheSlab(weights, 32);
      encodeCleanTokensToKvCache([1, 6, 70, 75], kv, weights);

      const rng = createSigmaPrng(5150);
      const lPrime = 8;
      const zT = rng.fillGaussianF64(new Float64Array(lPrime * 16));
      const eFb = rng.fillGaussianF32(new Float32Array(lPrime * 16), 0.15);
      const l0 = assembleLayer0Continuous(zT, eFb, -0.8, true, weights);

      const mask = buildSigmaAttentionMask({
        kind: 'M2',
        cachedPrefixLen: kv.materializedLen,
        blockSize: lPrime,
      });
      const posIds = new Int32Array(lPrime);
      for (let i = 0; i < lPrime; i++) posIds[i] = kv.materializedLen + i;

      const unchunked = runBackboneForward({
        weights,
        inputHidden: l0.hCond,
        mask,
        positionIds: posIds,
        kvCache: kv,
        chunkSize: nL,
      });

      let state = initLayerChunkState({
        weights,
        inputHidden: l0.hCond,
        mask,
        positionIds: posIds,
        kvCache: kv,
        chunkSize: 4,
      });
      let chunkSteps = 0;
      while (!state.done) {
        state = stepLayerChunk(state, 4);
        chunkSteps++;
      }
      expect(chunkSteps).toBe(Math.ceil(nL / 4));
      const chunked = finalizeLayerChunkState(state);

      expect(maxAbsDiff(unchunked.finalHidden, chunked.finalHidden)).toBe(0);
      expect(maxAbsDiff(unchunked.preNormHidden, chunked.preNormHidden)).toBe(0);
      expect(maxAbsDiff(unchunked.layerNorms, chunked.layerNorms)).toBe(0);
      for (let l = 0; l < nL; l++) {
        expect(maxAbsDiff(unchunked.keys[l], chunked.keys[l])).toBe(0);
        expect(maxAbsDiff(unchunked.values[l], chunked.values[l])).toBe(0);
      }
    }
  });

  it('enforces Mode A unsteered e_fb === e_c, Paper terminal MAP bypass, and Mode A\' M vs M+1 passes', () => {
    const kvBase = createKvCacheSlab(W_C1, 32);
    encodeCleanTokensToKvCache([1, 6, 64, 70], kvBase, W_C1);

    const rng = createSigmaPrng(7007);
    const initialZ = rng.fillGaussianF64(new Float64Array(8 * 16));

    // Mode A with CFG + ST under Paper-Optimal policy
    const tracePaper = runModeAWindow({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvBase),
      policy: SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
      sampler: 'U2_ddim',
      numSteps: 3,
      guidanceScale: 2.5,
      scoreTemp: 0.6,
      useSelfCond: true,
      initialZ,
    });

    // Unsteered self-conditioning invariant: e_fb[i] === e_c[i-1] (0 diff) and != e_hat[i-1]
    expect(l2Norm(tracePaper.steps[0].eFbIn)).toBe(0);
    for (let i = 1; i < tracePaper.steps.length; i++) {
      expect(maxAbsDiff(tracePaper.steps[i].eFbIn, tracePaper.steps[i - 1].eCond)).toBe(0);
      expect(maxAbsDiff(tracePaper.steps[i].eFbIn, tracePaper.steps[i - 1].eHat)).toBeGreaterThan(1e-3);
    }

    // Paper terminal MAP bypass skips U branch, softmax, and pE
    expect(tracePaper.terminalReadout.terminalMapBypassed).toBe(true);
    expect(tracePaper.terminalReadout.probs).toHaveLength(0);
    expect(tracePaper.terminalReadout.expectedEmbed).toHaveLength(0);
    expect(tracePaper.terminalUncondDiscarded).toBe(false);

    // Compare against HF-eager terminal readout (usePackedM3=false isolates +1 discarded U pass on terminal)
    const seqNoBypass: SigmaExecutionPolicy = {
      ...SIGMA_POLICY_HF_SHIPPED,
      terminalMapBypass: false,
    };
    const seqWithBypass: SigmaExecutionPolicy = {
      ...SIGMA_POLICY_HF_SHIPPED,
      terminalMapBypass: true,
    };
    const traceHfEager = runModeAWindow({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvBase),
      policy: seqNoBypass,
      sampler: 'U2_ddim',
      numSteps: 2,
      guidanceScale: 2.0,
      scoreTemp: 0.8,
      initialZ,
    });
    const traceSeqBypass = runModeAWindow({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvBase),
      policy: seqWithBypass,
      sampler: 'U2_ddim',
      numSteps: 2,
      guidanceScale: 2.0,
      scoreTemp: 0.8,
      initialZ,
    });
    expect(traceHfEager.terminalReadout.terminalMapBypassed).toBe(false);
    expect(traceHfEager.terminalReadout.probs).toHaveLength(8 * 256);
    expect(traceHfEager.terminalUncondDiscarded).toBe(true);
    expect(traceHfEager.totalForwardPasses).toBe(traceSeqBypass.totalForwardPasses + 1);
    expect(Array.from(traceHfEager.committedTokenIds)).toEqual(
      Array.from(traceSeqBypass.committedTokenIds),
    );

    // Mode A' Phased DMD: Paper Alg. 3 (M=2 passes) vs HF generate() (M+1=3 passes)
    const dmdPaper = runModeAPrimeWindow({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvBase),
      dmdVariant: 'paper_alg3_M',
      numPhases: 2,
      dmdSelfCondFlag: 0,
      seed: 123,
    });
    const dmdHf = runModeAPrimeWindow({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvBase),
      dmdVariant: 'hf_generate_M_plus_1',
      numPhases: 2,
      dmdSelfCondFlag: 1,
      seed: 123,
    });
    expect(dmdPaper.totalForwardPasses).toBe(2);
    expect(dmdHf.totalForwardPasses).toBe(3);
    expect(l2Norm(dmdPaper.finalEFb)).toBe(0);
    expect(l2Norm(dmdHf.finalEFb)).toBeGreaterThan(0);
  });

  it('advances KV by k_b = min(S, rem) for commit stride S < L\' and proves dual-path A-06 drag coupling', () => {
    const kvA = createKvCacheSlab(W_C1, 32);
    encodeCleanTokensToKvCache([1, 6, 64], kvA, W_C1);
    const startLen = kvA.materializedLen;

    const win1 = runModeAWindow({
      weights: W_C1,
      kvCache: kvA,
      sampler: 'U2_ddim',
      numSteps: 2,
      blockSize: 8,
      commitStride: 3,
      remainingTokens: 5,
      commitAfterWindow: true,
      seed: 42,
    });
    expect(win1.committedCount).toBe(3);
    expect(win1.committedTokenIds).toHaveLength(3);
    expect(win1.discardedLookaheadTokenIds).toHaveLength(5);
    expect(kvA.materializedLen).toBe(startLen + 3);
    expect(win1.nominalNfePerToken).toBeCloseTo(2 / 3, 12);
    expect(win1.trueNfePerToken).toBeCloseTo(3 / 3, 12);

    // Remaining budget smaller than stride: k_b = min(4, 2) = 2
    const win2 = runModeAWindow({
      weights: W_C1,
      kvCache: kvA,
      sampler: 'U2_ddim',
      numSteps: 2,
      blockSize: 8,
      commitStride: 4,
      remainingTokens: 2,
      commitAfterWindow: true,
      seed: 43,
    });
    expect(win2.committedCount).toBe(2);
    expect(kvA.materializedLen).toBe(startLen + 5);

    // Dual-path A-06 drag perturbs BOTH Op-LogitPost and Layer-0 (plus A-45 cross-slot lookahead)
    const snap = win1.steps[0];
    const deltaZ = new Float64Array(16);
    deltaZ[0] = 0.75;
    deltaZ[3] = -0.5;
    const baseState = {
      zT: snap.zT,
      eFb: snap.eFbIn,
      useSelfCond: true,
      gamma: snap.gamma,
      seqLen: 8,
      baseHeadLogits: snap.headLogits,
    };

    const preview = previewDualPathDrag(baseState, 7, deltaZ, W_C1);
    expect(preview.layer0DeltaNorm).toBeGreaterThan(1e-3);
    expect(l2Norm(preview.logitPriorDelta)).toBeGreaterThan(1e-3);
    expect(preview.outputPriorEnabled).toBe(true);

    const kvBeforeDrag = createKvCacheSlab(W_C1, 32);
    encodeCleanTokensToKvCache([1, 6, 64], kvBeforeDrag, W_C1);
    const fullDrag = evaluateDualPathDragFull(baseState, 7, deltaZ, W_C1, kvBeforeDrag);
    expect(fullDrag.draggedSlotPriorLogitDelta).toBeGreaterThan(1e-3);
    expect(fullDrag.draggedSlotHeadLogitDelta).toBeGreaterThan(1e-3);
    // Dragging doomed trailing slot 7 perturbs slots 0..6 via bidirectional block attention
    expect(fullDrag.crossSlotMaxHeadLogitDelta).toBeGreaterThan(1e-4);
  });

  it('computes post-hoc 0.9 stabilization with lowest-rank ties (1, 1, 3) and neverStabilized (rank: null)', () => {
    const V = 16;
    const finalArgmaxIds = [3, 5, 7, 9, 11];
    // 4 steps x 5 slots:
    //   slot 0: [0.40, 0.92, 0.95, 0.98] -> stabilizes at step 1 (rank 1, tied with slot 2)
    //   slot 1: [0.30, 0.70, 0.91, 0.96] -> stabilizes at step 2 (rank 3!)
    //   slot 2: [0.20, 0.90, 0.93, 0.99] -> stabilizes at step 1 (rank 1, tied with slot 0)
    //   slot 3: [0.50, 0.95, 0.85, 0.94] -> dips below 0.9 at step 2 -> stabilizes at step 3 (rank 4)
    //   slot 4: [0.60, 0.92, 0.91, 0.88] -> terminal prob < 0.9 -> neverStabilized (step: null, rank: null)
    const pMatrix = [
      [0.4, 0.3, 0.2, 0.5, 0.6],
      [0.92, 0.7, 0.9, 0.95, 0.92],
      [0.95, 0.91, 0.93, 0.85, 0.91],
      [0.98, 0.96, 0.99, 0.94, 0.88],
    ];
    const stepProbs = pMatrix.map((row) =>
      row.map((pStar, slotIdx) => makeOneHotProbs(V, [[finalArgmaxIds[slotIdx], pStar]])),
    );

    const stab = computePostHocStabilization(stepProbs, finalArgmaxIds, { layout: 'step_major' });
    expect(stab).toHaveLength(5);

    expect(stab[0].stabilizationStep).toBe(1);
    expect(stab[0].competitionRank).toBe(1);
    expect(stab[0].neverStabilized).toBe(false);

    expect(stab[2].stabilizationStep).toBe(1);
    expect(stab[2].competitionRank).toBe(1);
    expect(stab[2].neverStabilized).toBe(false);

    expect(stab[1].stabilizationStep).toBe(2);
    expect(stab[1].competitionRank).toBe(3);
    expect(stab[1].neverStabilized).toBe(false);

    expect(stab[3].stabilizationStep).toBe(3);
    expect(stab[3].competitionRank).toBe(4);
    expect(stab[3].neverStabilized).toBe(false);

    expect(stab[4].stabilizationStep).toBeNull();
    expect(stab[4].competitionRank).toBeNull();
    expect(stab[4].neverStabilized).toBe(true);
    expect(stab[4].badge).toBe('NEVER >= 0.9');
  });

  it('matches Mode B step-by-step causal NLL against batch scoreCausalNllSequence', () => {
    const prompt = [1, 6, 64];
    const candidate = [70, 75, 88, 97];
    const batch = scoreCausalNllSequence(prompt, candidate, W_C1);

    const kv = createKvCacheSlab(W_C1, 32);
    encodeCleanTokensToKvCache(prompt.slice(0, -1), kv, W_C1);
    let stepInput = prompt[prompt.length - 1];
    let sumNll = 0;
    for (let l = 0; l < candidate.length; l++) {
      const stepRes = runModeBStep(stepInput, kv, W_C1, SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL, {
        targetTokenId: candidate[l],
      });
      expect(stepRes.nllCausal).toBeCloseTo(batch.perTokenCausalNll[l], 5);
      sumNll += stepRes.nllCausal;
      stepInput = candidate[l];
    }
    expect(sumNll).toBeCloseTo(batch.totalCausalNll, 4);

    const seqTrace = runModeBSequence(prompt, 3, W_C1);
    expect(seqTrace.generatedTokenIds).toHaveLength(3);
    expect(seqTrace.steps).toHaveLength(3);
  });
});

// ============================================================================
// 8. MODE C SELF-SPECULATIVE DECODING
// ============================================================================

describe('SIGMA1 Mode C Self-Speculative Decoding (III-A === III-B, +a/(L\'-a), Row 0 & HF Eager)', () => {
  it('proves III-A === III-B bit-exact equivalence (draft IDs, verify logits, a, bonus, final KV & pair count)', () => {
    for (const drafterMode of ['paper_lora', 'hf_zero_lora'] as const) {
      const kvA = createKvCacheSlab(W_C1, 64);
      const prefill = prefillModeCPrompt([1, 6, 64, 70, 75], kvA, W_C1, { deferLastToken: true });
      expect(prefill.kPend).toBe(1);
      expect(prefill.pendingBonusTokenId).toBe(75);
      const kvB = cloneKvCacheSlab(kvA);

      const rng = createSigmaPrng(8080);
      const draftNoise = rng.fillGaussianF64(new Float64Array(8 * 16));

      const resA = runModeCRound({
        weights: W_C1,
        kvCache: kvA,
        schedule: 'III-A',
        drafterMode,
        pendingBonusTokenId: prefill.pendingBonusTokenId,
        draftNoiseZ1: draftNoise,
        roundIndex: 2,
      });
      const resB = runModeCRound({
        weights: W_C1,
        kvCache: kvB,
        schedule: 'III-B',
        drafterMode,
        pendingBonusTokenId: prefill.pendingBonusTokenId,
        draftNoiseZ1: draftNoise,
        roundIndex: 2,
      });

      // Exact call count difference (2 vs 3), identical active rows & attention pairs
      expect(resA.forwardCallCount).toBe(2);
      expect(resB.forwardCallCount).toBe(3);
      const L = W_C1.config.blockSize;
      const tCurr = prefill.committedLen;
      const expectedPairs = (2 * L + 1) * tCurr + (3 * L * L + L) / 2;
      expect(resA.totalActiveRows).toBe(2 * L + 1);
      expect(resB.totalActiveRows).toBe(2 * L + 1);
      expect(resA.totalAttentionPairs).toBe(expectedPairs);
      expect(resB.totalAttentionPairs).toBe(expectedPairs);

      // Bit-exact output & KV parity
      expect(maxAbsDiff(resA.row0Logits, resB.row0Logits)).toBe(0);
      expect(Array.from(resA.draftTokenIds)).toEqual(Array.from(resB.draftTokenIds));
      expect(maxAbsDiff(resA.verifyLogits, resB.verifyLogits)).toBe(0);
      expect(maxAbsDiff(resA.vStarLogits, resB.vStarLogits)).toBe(0);
      expect(resA.acceptedLen).toBe(resB.acceptedLen);
      expect(resA.bonusTokenId).toBe(resB.bonusTokenId);

      // Exact +a retained & L'-a evicted (NEVER +(a+1)!)
      const a = resA.acceptedLen;
      expect(resA.scissor.kvRetainedCount).toBe(a);
      expect(resA.evictedLen).toBe(L - a);
      expect(kvA.materializedLen).toBe(tCurr + a);
      expect(kvA.committedLen).toBe(tCurr + a + 1);
      expect(kvB.materializedLen).toBe(kvA.materializedLen);
      expect(kvB.committedLen).toBe(kvA.committedLen);
      expect(maxAbsDiff(kvA.tokenIds, kvB.tokenIds)).toBe(0);
      expect(maxAbsDiff(kvA.positionIds, kvB.positionIds)).toBe(0);
      for (let l = 0; l < W_C1.config.numHiddenLayers; l++) {
        expect(maxAbsDiff(kvA.keys[l], kvB.keys[l])).toBe(0);
        expect(maxAbsDiff(kvA.values[l], kvB.values[l])).toBe(0);
        // Evicted slots beyond tCurr + a are cleanly zeroed
        const evictedStart = (tCurr + a) * kvA.kvDim;
        expect(l2Norm(kvA.keys[l].subarray(evictedStart, (tCurr + L) * kvA.kvDim))).toBe(0);
      }
    }
  });

  it('verifies a=0 bonus-origin wire, premature Layer-N_L Row 0 zero-out corruption, A-54 scissor & HF eager k_pend=0', () => {
    const kvBase = createKvCacheSlab(W_C1, 64);
    const prefill = prefillModeCPrompt([1, 6, 64, 70], kvBase, W_C1, { deferLastToken: true });

    const rng = createSigmaPrng(9090);
    const noise1 = rng.fillGaussianF64(new Float64Array(8 * 16));
    const noise2 = rng.fillGaussianF64(new Float64Array(8 * 16));

    // Premature Layer-N_L zero-out on III-A Row 0 corrupts v_star[0]
    const healthy = runModeCRound({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvBase),
      schedule: 'III-A',
      drafterMode: 'paper_lora',
      pendingBonusTokenId: prefill.pendingBonusTokenId,
      draftNoiseZ1: noise1,
      roundIndex: 2,
    });
    const corrupted = runModeCRound({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvBase),
      schedule: 'III-A',
      drafterMode: 'paper_lora',
      pendingBonusTokenId: prefill.pendingBonusTokenId,
      draftNoiseZ1: noise1,
      roundIndex: 2,
      zeroOutRow0LayerNLTest: true,
    });
    expect(healthy.pass1Row0LayerNlLive).toBe(true);
    expect(healthy.row0LogitsMaxAbs).toBeGreaterThan(1e-3);
    expect(corrupted.pass1Row0LayerNlLive).toBe(false);
    expect(corrupted.row0LogitsMaxAbs).toBe(0.0);
    expect(maxAbsDiff(healthy.vStarLogits.subarray(0, 256), corrupted.vStarLogits.subarray(0, 256))).toBeGreaterThan(
      1e-3,
    );

    // A-54 scissor evaluation including a = 0 bonus-origin wire and full sweep
    const scZero = evaluateModeCScissor(healthy, 0);
    expect(scZero.acceptedCount).toBe(0);
    expect(scZero.evictedCount).toBe(8);
    expect(scZero.kvRetainedCount).toBe(0);
    expect(scZero.emittedTokensCount).toBe(1);
    expect(scZero.alMetric).toBe(0);
    expect(scZero.stepGainMu).toBe(1);
    expect(scZero.zeroAcceptBonusWireActive).toBe(true);
    expect(scZero.bonusOrigin).toBe('row0');
    expect(scZero.bonusSourceVerifyRow).toBeNull();
    expect(scZero.bonusTokenId).toBe(healthy.vStarTokenIds[0]);
    expect(scZero.slotStatuses[0]).toBe('first_mismatch');
    expect(scZero.slotStatuses[1]).toBe('evicted_after_mismatch');

    const scMid = evaluateModeCScissor(healthy, 3);
    expect(scMid.acceptedCount).toBe(3);
    expect(scMid.evictedCount).toBe(5);
    expect(scMid.kvRetainedCount).toBe(3);
    expect(scMid.zeroAcceptBonusWireActive).toBe(false);
    expect(scMid.bonusOrigin).toBe('verify_row');
    expect(scMid.bonusSourceVerifyRow).toBe(2);
    expect(scMid.bonusTokenId).toBe(healthy.vStarTokenIds[3]);
    expect(scMid.slotStatuses.slice(0, 3)).toEqual(['accepted', 'accepted', 'accepted']);
    expect(scMid.slotStatuses[3]).toBe('first_mismatch');

    const scFull = evaluateModeCScissor(healthy, 8);
    expect(scFull.acceptedCount).toBe(8);
    expect(scFull.evictedCount).toBe(0);
    expect(scFull.mismatchSlotIndex).toBeNull();
    expect(scFull.bonusTokenId).toBe(healthy.vStarTokenIds[8]);

    // HF eager k_pend = 0 vs lazy III-A k_pend = 1 across 2 rounds emit identical tokens
    const kvLazy = createKvCacheSlab(W_C1, 64);
    const preLazy = prefillModeCPrompt([1, 6, 64, 70], kvLazy, W_C1, { deferLastToken: false });
    const kvEager = cloneKvCacheSlab(kvLazy);

    const seqLazy = runModeCSequence({
      weights: W_C1,
      kvCache: kvLazy,
      numRounds: 2,
      schedule: 'III-A',
      drafterMode: 'paper_lora',
      initialPrefixLastLogits: preLazy.prefixLastLogits,
      perRoundNoises: [noise1, noise2],
    });
    const seqEager = runModeCSequence({
      weights: W_C1,
      kvCache: kvEager,
      numRounds: 2,
      schedule: 'hf_eager',
      drafterMode: 'paper_lora',
      initialPrefixLastLogits: preLazy.prefixLastLogits,
      perRoundNoises: [noise1, noise2],
    });

    expect(Array.from(seqLazy.emittedTokenIds)).toEqual(Array.from(seqEager.emittedTokenIds));
    expect(seqLazy.rounds[0].kPendOut).toBe(1);
    expect(seqLazy.rounds[1].kPendOut).toBe(1);
    expect(seqLazy.rounds[1].forwardCallCount).toBe(2);
    expect(seqLazy.kvCache.materializedLen).toBe(seqLazy.kvCache.committedLen - 1);

    expect(seqEager.rounds[0].kPendOut).toBe(0);
    expect(seqEager.rounds[1].kPendOut).toBe(0);
    expect(seqEager.rounds[1].forwardCallCount).toBe(3);
    expect(seqEager.rounds[1].nextPrefixLastLogits).not.toBeNull();
    expect(seqEager.kvCache.materializedLen).toBe(seqEager.kvCache.committedLen);

    // KV-to-latent analytical metrics parameterized by b_hist
    const m3b = computeModeCKvToLatentMetrics('3b', 1024, 2);
    const m8b = computeModeCKvToLatentMetrics('8b', 1024, 4);
    expect(m3b.prodPerTokenElementRatio).toBe(3328);
    expect(m3b.miniPerTokenElementRatio).toBe(26);
    expect(m8b.prodPerTokenElementRatio).toBe(4352);
    expect(m8b.miniPerTokenElementRatio).toBe(34);
  });

  it('matches runModeBSequence exact greedy tokens and proves paper_lora alters draft headLogits while keeping row0Logits & verifyLogits bit-exact', () => {
    const prompt = [1, 6, 64, 70];
    const rng = createSigmaPrng(7777);
    const noises = [
      rng.fillGaussianF64(new Float64Array(8 * 16)),
      rng.fillGaussianF64(new Float64Array(8 * 16)),
      rng.fillGaussianF64(new Float64Array(8 * 16)),
    ];

    // Exact greedy token equality against Mode B across III-A, III-B, hf_eager & both drafter modes
    for (const schedule of ['III-A', 'III-B', 'hf_eager'] as const) {
      for (const drafterMode of ['paper_lora', 'hf_zero_lora'] as const) {
        const kvC = createKvCacheSlab(W_C1, 64);
        const defer = schedule !== 'hf_eager';
        const pre = prefillModeCPrompt(prompt, kvC, W_C1, { deferLastToken: defer });
        const seqC = runModeCSequence({
          weights: W_C1,
          kvCache: kvC,
          numRounds: 3,
          schedule,
          drafterMode,
          initialPendingBonusTokenId: defer ? pre.pendingBonusTokenId : null,
          initialPrefixLastLogits: defer ? null : pre.prefixLastLogits,
          perRoundNoises: noises,
        });
        expect(seqC.totalEmittedTokens).toBeGreaterThanOrEqual(3);

        const seqB = runModeBSequence(prompt, seqC.totalEmittedTokens, W_C1);
        expect(Array.from(seqC.emittedTokenIds)).toEqual(Array.from(seqB.generatedTokenIds));
      }
    }

    // Explicit Pass-1 paper_lora vs hf_zero_lora isolation check:
    // (a) Full W_C1 drafter alters draftReadout.headLogits while keeping row0Logits bit-exact (0 diff)
    const kvBase = createKvCacheSlab(W_C1, 64);
    const pre = prefillModeCPrompt(prompt, kvBase, W_C1, { deferLastToken: true });
    const roundFullLora = runModeCRound({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvBase),
      schedule: 'III-A',
      drafterMode: 'paper_lora',
      pendingBonusTokenId: pre.pendingBonusTokenId,
      draftNoiseZ1: noises[0],
      roundIndex: 2,
    });
    const roundZeroLora = runModeCRound({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvBase),
      schedule: 'III-A',
      drafterMode: 'hf_zero_lora',
      pendingBonusTokenId: pre.pendingBonusTokenId,
      draftNoiseZ1: noises[0],
      roundIndex: 2,
    });
    expect(maxAbsDiff(roundFullLora.draftReadout.headLogits, roundZeroLora.draftReadout.headLogits)).toBeGreaterThan(
      1e-3,
    );
    expect(maxAbsDiff(roundFullLora.row0Logits, roundZeroLora.row0Logits)).toBe(0);

    // (b) Matched-draft subtle Q,V LoRA perturbation: alters draftReadout.headLogits (> 1e-6) without
    //     flipping draftTokenIds, proving BOTH row0Logits AND Pass-2 verifyLogits remain bit-exact (0 diff)
    const subtleWeights: SigmaWeights = {
      ...W_C1,
      drafter: {
        ...W_C1.drafter,
        alphaScale: 1e-4,
        wOut2Draft: W_C1.diffusionHead,
      },
    };
    const roundSubtleLora = runModeCRound({
      weights: subtleWeights,
      kvCache: cloneKvCacheSlab(kvBase),
      schedule: 'III-A',
      drafterMode: 'paper_lora',
      pendingBonusTokenId: pre.pendingBonusTokenId,
      draftNoiseZ1: noises[0],
      roundIndex: 2,
    });
    expect(
      maxAbsDiff(roundSubtleLora.draftReadout.headLogits, roundZeroLora.draftReadout.headLogits),
    ).toBeGreaterThan(1e-6);
    expect(Array.from(roundSubtleLora.draftTokenIds)).toEqual(Array.from(roundZeroLora.draftTokenIds));
    expect(maxAbsDiff(roundSubtleLora.row0Logits, roundZeroLora.row0Logits)).toBe(0);
    expect(maxAbsDiff(roundSubtleLora.verifyLogits, roundZeroLora.verifyLogits)).toBe(0);
  });
});

// ============================================================================
// 9. MODE D VARIATIONAL NELBO, COOPERATIVE 4L RUNNER & CANCELLATION
// ============================================================================

describe('SIGMA1 Mode D FP64 3-Term NELBO, Replicate SE, Cooperative 4L Runner & Cancellation', () => {
  it('runs canonical K_diff=128 + K_rec=8 at finite gamma_0, verifies 264 vs 128 contractions, shuffle invariance & Welford badge', () => {
    const promptTokenIds = [1, 6, 64];
    const candidateTokenIds = [70, 75, 88, 97, 101, 102, 118, 121];

    const resK2 = runModeDSync({
      weights: W_C1,
      promptTokenIds,
      candidateTokenIds,
      kappaFb: 2,
      seed: 202601,
    });
    expect(resK2.cancelled).toBe(false);
    expect(resK2.kDiff).toBe(128);
    expect(resK2.kRec).toBe(8);
    expect(resK2.lPrior).toBeGreaterThanOrEqual(0);
    expect(resK2.deltaVarGamma1).toBeGreaterThanOrEqual(0);
    expect(resK2.sigma0).toBeGreaterThan(0);
    expect(resK2.sigma0).toBeCloseTo(sigmaFromGammaFp64(resK2.gamma0), 15);
    expect(resK2.endpointLabel).toBe(SIGMA_MODE_D_ENDPOINT_LABEL);
    expect(resK2.contractionCount).toBe(264);
    expect(resK2.totalForwardPasses).toBe(272);
    expect(resK2.consumedSnrPrime).toBe(true);
    expect(resK2.diffDraws).toHaveLength(128);
    for (const d of resK2.diffDraws) {
      expect(d.snrPrime).toBeLessThan(0);
    }

    // Welford SE badged strictly as 'i.i.d. diagnostic approximation'
    expect(resK2.welfordSeLabel).toBe(SIGMA_MODE_D_WELFORD_BADGE);
    expect(resK2.welfordUncertaintyBadge).toBe('i.i.d. diagnostic approximation');
    expect(Number.isFinite(resK2.welfordSeIidApprox)).toBe(true);
    expect(resK2.welfordSeIidApprox).toBeGreaterThanOrEqual(0);

    // Draw-order shuffle invariance < 1e-14 on live 128 draw integrands
    const integrands = Float64Array.from(resK2.diffDraws, (d) => d.integrand);
    const shuffleCheck = verifyDrawOrderShuffleInvariance(integrands, 4242);
    expect(shuffleCheck.passed).toBe(true);
    expect(shuffleCheck.maxNormalizedDiff).toBeLessThan(1e-14);

    // Bipolar deltaCrossPerPos comparator & exact Stream-1 causal NLL match
    expect(resK2.deltaCrossPerPos).toHaveLength(candidateTokenIds.length);
    expect(resK2.isNonInequality).toBe(true);
    for (let l = 0; l < candidateTokenIds.length; l++) {
      expect(resK2.deltaCrossPerPos[l]).toBeCloseTo(
        resK2.nelboPerPos[l] - resK2.causalNllPerPos[l],
        13,
      );
      expect(Number.isFinite(resK2.deltaCrossPerPos[l])).toBe(true);
    }
    const directCausal = scoreCausalNllSequence(promptTokenIds, candidateTokenIds, W_C1);
    expect(Math.abs(resK2.causalNll - directCausal.totalCausalNll)).toBeLessThan(1e-10);

    // kappa_fb = 1: 128 contractions / 136 forward passes
    const resK1 = runModeDSync({
      weights: W_C1,
      promptTokenIds,
      candidateTokenIds,
      kappaFb: 1,
      seed: 202601,
    });
    expect(resK1.contractionCount).toBe(128);
    expect(resK1.totalForwardPasses).toBe(136);
    expect(resK1.diffContractionCount).toBe(128);
    expect(resK1.recContractionCount).toBe(0);

    // A-60 on-demand single-draw reconstruction matches recorded draw integrand
    const drill = reconstructModeDDiffDrawState(
      {
        weights: W_C1,
        promptTokenIds,
        candidateTokenIds,
        kappaFb: 1,
        seed: 202601,
      },
      7,
      0,
    );
    expect(Math.abs(drill.integrand - resK1.diffDraws[7].integrand)).toBeLessThan(1e-12);
  });

  it('verifies end-to-end drawOrderPermutation invariance (< 1e-14), 4x Replicate SE (> 0), cooperative == sync, cancellation & A-59 ranker', async () => {
    const promptTokenIds = [1, 6, 64];
    const candidateTokenIds = [70, 75, 88, 97, 101]; // L_cand = 5 != L' = 8

    // End-to-end drawOrderPermutation invariance < 1e-14
    const kDiff = 16;
    const perm = Array.from({ length: kDiff }, (_, i) => (i * 7 + 3) % kDiff);
    const syncNatural = runModeDSync({
      weights: W_C1,
      promptTokenIds,
      candidateTokenIds,
      kappaFb: 1,
      kDiff,
      kRec: 4,
      seed: 999,
      stratifiedOffsetU: 0.375,
    });
    const syncPermuted = runModeDSync({
      weights: W_C1,
      promptTokenIds,
      candidateTokenIds,
      kappaFb: 1,
      kDiff,
      kRec: 4,
      seed: 999,
      stratifiedOffsetU: 0.375,
      drawOrderPermutation: perm,
    });
    const normDiff =
      Math.abs(syncNatural.nelbo - syncPermuted.nelbo) / Math.max(1.0, Math.abs(syncNatural.nelbo));
    expect(normDiff).toBeLessThan(1e-14);

    // Cooperative 4L async === sync Mode D bit-for-bit
    let progressCount = 0;
    const coopRes = await runModeDCooperative(
      {
        weights: W_C1,
        promptTokenIds,
        candidateTokenIds,
        kappaFb: 1,
        kDiff,
        kRec: 4,
        seed: 999,
        stratifiedOffsetU: 0.375,
        sliceBudgetMs: 0,
        yieldTurn: () => Promise.resolve(),
      },
      () => {
        progressCount++;
      },
    );
    expect(coopRes.cancelled).toBe(false);
    expect(coopRes.yieldCount).toBeGreaterThan(0);
    expect(progressCount).toBeGreaterThan(0);
    expect(coopRes.nelbo).toBe(syncNatural.nelbo);
    expect(coopRes.lDiff).toBe(syncNatural.lDiff);
    expect(coopRes.lRec).toBe(syncNatural.lRec);
    expect(coopRes.lPrior).toBe(syncNatural.lPrior);
    expect(coopRes.causalNll).toBe(syncNatural.causalNll);
    expect(maxAbsDiff(coopRes.deltaCrossPerPos, syncNatural.deltaCrossPerPos)).toBe(0);

    // 4x Replicate SE (> 0 and finite)
    const repRes = await runModeDReplicateSE(
      {
        weights: W_C1,
        promptTokenIds,
        candidateTokenIds,
        kappaFb: 1,
        kDiff: 12,
        kRec: 4,
        seed: 7777,
        sliceBudgetMs: 8,
        yieldTurn: () => Promise.resolve(),
      },
      4,
    );
    expect(repRes.cancelled).toBe(false);
    expect(repRes.replicates).toBe(4);
    expect(repRes.replicateNelbos).toHaveLength(4);
    expect(new Set(repRes.replicateOffsetsU).size).toBe(4);
    expect(Number.isFinite(repRes.replicateSe)).toBe(true);
    expect(repRes.replicateSe).toBeGreaterThan(0);
    expect(repRes.replicateSeUnbiased).toBe(repRes.replicateSe);
    expect(repRes.sampleVariance).toBeGreaterThan(0);

    // requestGenId mid-run cancellation aborts cleanly with ZERO stale progress writes
    const gate = createRequestGenGate();
    const token1 = gate.nextToken();
    const seenProgress: SigmaModeDProgress[] = [];
    let cancelledAtCount = -1;

    const cancelledRes = await runModeDCooperative(
      {
        weights: W_C1,
        promptTokenIds,
        candidateTokenIds,
        kappaFb: 2,
        kDiff: 16,
        kRec: 4,
        seed: 555,
        sliceBudgetMs: 0,
        yieldTurn: () => Promise.resolve(),
        cancellation: token1,
      },
      (p) => {
        seenProgress.push(p);
        expect(p.requestGenId).toBe(token1.requestGenId);
        if (seenProgress.length === 2) {
          gate.nextToken(); // invalidate token1 mid-run!
          cancelledAtCount = seenProgress.length;
        }
      },
    );
    expect(cancelledRes.cancelled).toBe(true);
    expect(cancelledRes.requestGenId).toBe(token1.requestGenId);
    expect(cancelledAtCount).toBe(2);
    // Zero stale progress callbacks fired after cancellation
    expect(seenProgress).toHaveLength(2);

    // Pre-cancelled token emits zero progress callbacks
    const staleSeen: SigmaModeDProgress[] = [];
    const preCancelled = await runModeDCooperative(
      {
        weights: W_C1,
        promptTokenIds,
        candidateTokenIds,
        kDiff: 8,
        kRec: 2,
        cancellation: token1,
      },
      (p) => staleSeen.push(p),
    );
    expect(preCancelled.cancelled).toBe(true);
    expect(staleSeen).toHaveLength(0);

    // A-59 multi-candidate char-length ranker with L_cand != L' (zero L'-chunking)
    const ranked = rankModeDCandidates(
      [
        { id: 'short', tokenIds: [70, 75, 88, 97, 101] },
        { id: 'long', tokenIds: [70, 75, 88, 97, 101, 102, 118, 121, 125, 130, 141] },
      ],
      {
        weights: W_C1,
        promptTokenIds,
        kappaFb: 1,
        kDiff: 8,
        kRec: 2,
        seed: 303,
      },
    );
    expect(Array.isArray(ranked)).toBe(true);
    expect(ranked.cancelled).toBe(false);
    expect(ranked).toHaveLength(2);
    expect(ranked[0].rank).toBe(1);
    expect(ranked[1].rank).toBe(2);
    expect(ranked[0].nelboPerChar).toBeLessThanOrEqual(ranked[1].nelboPerChar);
    expect(ranked.every((c) => c.candidateLenDiffersFromBlockSize)).toBe(true);

    // Synchronous rankModeDCandidates short-circuits and surfaces cancelled=true on pre-cancelled and mid-run tokens
    const syncPreCancelled = rankModeDCandidates(
      [
        { id: 'short', tokenIds: [70, 75, 88, 97, 101] },
        { id: 'long', tokenIds: [70, 75, 88, 97, 101, 102, 118, 121, 125, 130, 141] },
      ],
      {
        weights: W_C1,
        promptTokenIds,
        kappaFb: 1,
        kDiff: 4,
        kRec: 2,
        seed: 303,
        cancellation: token1,
      },
    );
    expect(syncPreCancelled).toHaveLength(0);
    expect(syncPreCancelled.cancelled).toBe(true);
    expect(syncPreCancelled.requestGenId).toBe(token1.requestGenId);

    let cancelChecks = 0;
    const midCancelToken = {
      requestGenId: 42,
      isCancelled(): boolean {
        cancelChecks += 1;
        return cancelChecks >= 6;
      },
    };
    const syncMidCancelled = rankModeDCandidates(
      [
        { id: 'c0', tokenIds: [70, 75, 88, 97, 101] },
        { id: 'c1', tokenIds: [70, 75, 88, 97, 101, 102, 118, 121, 125, 130, 141] },
        { id: 'c2', tokenIds: [70, 75, 88, 97, 101, 102] },
      ],
      {
        weights: W_C1,
        promptTokenIds,
        kappaFb: 1,
        kDiff: 4,
        kRec: 2,
        seed: 303,
        cancellation: midCancelToken,
      },
    );
    expect(syncMidCancelled).toHaveLength(0);
    expect(syncMidCancelled.cancelled).toBe(true);
    expect(syncMidCancelled.requestGenId).toBe(42);
    // Short-circuited well before running all 3 candidates
    expect(cancelChecks).toBeLessThan(20);
  });
});

// ============================================================================
// 10. CLEAN-ROOM ISOLATION & BARREL COMPLETENESS CHECK
// ============================================================================

describe('SIGMA1 Clean-Room Isolation & Barrel Completeness', () => {
  it('verifies zero sibling, sheetInspector, Node built-in, DOM/WebGL, or Math.random usage in src/sigma/', () => {
    const here = dirname(fileURLToPath(import.meta.url));
    const sigmaDir = resolve(here, '../src/sigma');
    const files = readdirSync(sigmaDir)
      .filter((f) => f.endsWith('.ts'))
      .sort();

    // All 14 SIGMA1 core files present (additional SIGMA2+ modules also audited below)
    expect(files).toEqual(
      expect.arrayContaining([
        'attention.ts',
        'forward.ts',
        'index.ts',
        'ledger.ts',
        'modeC.ts',
        'modeD.ts',
        'parameters.ts',
        'prng.ts',
        'readout.ts',
        'rope.ts',
        'schedule.ts',
        'spec.ts',
        'steering.ts',
        'types.ts',
      ]),
    );

    const forbiddenImportPatterns: readonly [string, RegExp][] = [
      ['sibling twotower', /from\s+['"][^'"]*(?:\/|^)twotower(?:\/|['"])/],
      ['sibling diffusion', /from\s+['"][^'"]*(?:\/|^)diffusion(?:\/|['"])/],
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

    // Barrel exports are defined and non-empty
    const barrelEntries = Object.entries(SigmaBarrel);
    expect(barrelEntries.length).toBeGreaterThan(80);
    for (const [name, value] of barrelEntries) {
      expect(value, `Barrel export "${name}" must not be undefined`).toBeDefined();
    }
  });
});

describe('Revision-qualified sampling contracts', () => {
  it('keeps 14 separate pins and just eight native DMD samplers', () => {
    const dec = SigmaBarrel.SIGMA_DECEMBER_INVENTORY;
    expect(dec).toHaveLength(14);
    expect(dec.filter(x => x.samplingBounds)).toHaveLength(8);
    for (const [i, x] of dec.entries()) {
      expect(x.pinnedCommitSha).toMatch(/^[0-9a-f]{40}$/);
      expect(x.pinnedCommitSha).not.toBe(SigmaBarrel.SIGMA_CHECKPOINT_INVENTORY[i].pinnedCommitSha);
      expect(x.samplingBounds).toEqual(/-nfe/.test(x.repoId) ? [-3, 6] : null);
    }
  });

  it('resolves native NFE, explicit bounds, learned fallback and separate draft bypass', () => {
    for (const weights of [W_C1, W_C2]) {
      const kvCache = createKvCacheSlab(weights, 32);
      encodeCleanTokensToKvCache([10,11,12,13], kvCache, weights);
      const policy = SigmaBarrel.SIGMA_POLICY_HF_DECEMBER;
      const options = { weights, kvCache, policy };
      expect(() => runModeAPrimeWindow({ ...options, numPhases: 3 })).toThrow(/native NFE/);
      const dmd = runModeAPrimeWindow(options);
      expect([dmd.totalForwardPasses, dmd.scoreTemp, dmd.terminalGamma]).toEqual([3, 1, -3]);
      expect(dmd.steps[0].gammaT).toBe(6);
      expect(runModeAPrimeWindow({ ...options, gammaBounds: [-1, 2] }).terminalGamma).toBe(-1);
      const win = runModeAWindow({ ...options, sampler: 'U1_ddpm', numSteps: 2 });
      expect(win.timeGrid).toBe('G2_uniform_gamma');
      expect(win.terminalGamma).toBe(weights.gammaBounds[0]);
      const round = runModeCRound(options);
      expect(round.forwardCallCount).toBe(2);
      expect(round.divergence.draftTerminalMapBypassed).toBe(true);
      expect(policy.terminalMapBypass).toBe(false);
    }
  });

  it('uses absolute unconditional HF positions without expanding the session horizon', () => {
    const weights = W_C1;
    const kvCache = createKvCacheSlab(weights, 32);
    encodeCleanTokensToKvCache([10,11,12,13], kvCache, weights);
    const options = { weights, kvCache, policy: SigmaBarrel.SIGMA_POLICY_HF_DECEMBER, guidanceScale: 2, numSteps: 1 };
    const u = (uncondPositionOffset?: number) => runModeAWindow({ ...options, uncondPositionOffset }).steps[0].eUncond;
    expect(u()).toEqual(u(4));
    expect(u(16384)).not.toEqual(u(0));
  });
});

it('preflights the final KV layer and preserves raw slab identity on rejection/success', () => {
  const kv = createKvCacheSlab(W_C1, 32);
  const rows = kv.keys.map(() => new Float32Array(kv.kvDim).fill(1));
  const bad = [...rows];
  bad[bad.length-1] = new Float32Array(0);
  expect(() => SigmaBarrel.appendKvCacheSlab(kv, rows, bad, 1)).toThrow();
  expect(kv.keys[0][0]).toBe(0);
  expect(() => runModeBStep(11, kv, W_C1, undefined, {targetTokenId:-1})).toThrow();
  expect(kv.materializedLen).toBe(0);
  expect(runModeBStep(11, kv, W_C1).kvCache).toBe(kv);
  const before = cloneKvCacheSlab(kv);
  expect(() => runModeAWindow({ weights:W_C1, kvCache:kv, pendingCleanTokenIds:[12],
    numSteps:1, sampler:'U1_ddpm', stepNoises:[new Float64Array(1)] })).toThrow();
  expect(kv).toEqual(before);
});

describe('Math-parity regressions (SIGMA-V25, V26, V39, V40)', () => {
  it('SIGMA-V25: defaults Mode D drawOrder to seeded Fisher-Yates for unbiased runningLDiff while keeping stratum-indexed diffDraws and < 1e-14 parity', async () => {
    const promptTokenIds = [10, 11, 12, 13];
    const candidateTokenIds = [14, 15, 16, 17, 18];
    const kDiff = 64;
    const ascending = Array.from({ length: kDiff }, (_, i) => i);

    let clockDefault = 0;
    const progressDefault = new Map<number, number>();
    const coopDefault = await runModeDCooperative({
      weights: W_C1,
      promptTokenIds,
      candidateTokenIds,
      kappaFb: 1,
      kDiff,
      kRec: 4,
      seed: 202601,
      sliceBudgetMs: 1,
      now: () => (clockDefault += 5),
      yieldTurn: () => Promise.resolve(),
      onProgress: (p) => {
        if (p.phase === 'diffusion' && !progressDefault.has(p.completedDiffDraws)) {
          progressDefault.set(p.completedDiffDraws, p.runningLDiff);
        }
      },
    });

    let clockAscending = 0;
    const progressAscending = new Map<number, number>();
    const coopAscending = await runModeDCooperative({
      weights: W_C1,
      promptTokenIds,
      candidateTokenIds,
      kappaFb: 1,
      kDiff,
      kRec: 4,
      seed: 202601,
      drawOrderPermutation: ascending,
      sliceBudgetMs: 1,
      now: () => (clockAscending += 5),
      yieldTurn: () => Promise.resolve(),
      onProgress: (p) => {
        if (p.phase === 'diffusion' && !progressAscending.has(p.completedDiffDraws)) {
          progressAscending.set(p.completedDiffDraws, p.runningLDiff);
        }
      },
    });

    // Final lDiff and nelbo remain invariant to < 1e-14 vs. explicit ascending strata.
    const relLDiff =
      Math.abs(coopDefault.lDiff - coopAscending.lDiff) / Math.max(1.0, Math.abs(coopAscending.lDiff));
    const relNelbo =
      Math.abs(coopDefault.nelbo - coopAscending.nelbo) / Math.max(1.0, Math.abs(coopAscending.nelbo));
    expect(relLDiff).toBeLessThan(1e-14);
    expect(relNelbo).toBeLessThan(1e-14);

    // diffDraws stays strictly indexed by stratumIndex (0..kDiff-1) with monotone t_k and exact A-60 drilldown.
    expect(coopDefault.diffDraws).toHaveLength(kDiff);
    for (let k = 0; k < kDiff; k++) {
      expect(coopDefault.diffDraws[k].drawIndex).toBe(k);
      expect(coopDefault.diffDraws[k].integrand).toBe(coopAscending.diffDraws[k].integrand);
      if (k > 0) {
        expect(coopDefault.diffDraws[k].t).toBeGreaterThan(coopDefault.diffDraws[k - 1].t);
      }
    }
    const drill7 = SigmaBarrel.reconstructModeDDiffDrawState(
      { weights: W_C1, promptTokenIds, candidateTokenIds, kappaFb: 1, kDiff, kRec: 4, seed: 202601 },
      7,
      0,
    );
    expect(Math.abs(drill7.integrand - coopDefault.diffDraws[7].integrand)).toBeLessThan(1e-12);

    // Mid-run runningLDiff is non-degenerate early (unlike ascending ~0) and closer to final lDiff at 50% progress.
    expect(progressAscending.get(4)!).toBeLessThan(1e-6);
    expect(progressDefault.get(8)!).toBeGreaterThan(1.0);
    const errDefaultHalf = Math.abs(progressDefault.get(32)! - coopDefault.lDiff);
    const errAscendingHalf = Math.abs(progressAscending.get(32)! - coopAscending.lDiff);
    expect(errDefaultHalf).toBeLessThan(errAscendingHalf);
  });

  it('SIGMA-V26: passes absolute T + i unconditional positions at T >= 16,384 for both November and December HF policies while keeping [0..L\'-1] for packed M3', () => {
    const T = 16384;
    const kvLong = createKvCacheSlab(W_C1, T + 8);
    const seedKv = createKvCacheSlab(W_C1, 8);
    encodeCleanTokensToKvCache([10, 11, 12, 13], seedKv, W_C1);
    for (let l = 0; l < kvLong.numLayers; l++) {
      for (let pos = 0; pos < T; pos++) {
        const src = (pos & 3) * kvLong.kvDim;
        kvLong.keys[l].set(seedKv.keys[l].subarray(src, src + kvLong.kvDim), pos * kvLong.kvDim);
        kvLong.values[l].set(seedKv.values[l].subarray(src, src + kvLong.kvDim), pos * kvLong.kvDim);
      }
    }
    for (let pos = 0; pos < T; pos++) {
      kvLong.tokenIds[pos] = 10 + (pos & 3);
      kvLong.positionIds[pos] = pos;
    }
    kvLong.materializedLen = T;
    kvLong.committedLen = T;

    const evalModeAU = (policy: SigmaBarrel.SigmaExecutionPolicy, uncondPositionOffset?: number) =>
      runModeAWindow({
        weights: W_C1,
        kvCache: cloneKvCacheSlab(kvLong),
        policy,
        blockSize: 4,
        commitStride: 4,
        guidanceScale: 2.0,
        numSteps: 1,
        seed: 4242,
        uncondPositionOffset,
      }).steps[0].eUncond;

    const novDefault = evalModeAU(SIGMA_POLICY_HF_SHIPPED);
    const novAtT = evalModeAU(SIGMA_POLICY_HF_SHIPPED, T);
    const novAt0 = evalModeAU(SIGMA_POLICY_HF_SHIPPED, 0);
    expect(novDefault).toEqual(novAtT);
    expect(novDefault).not.toEqual(novAt0);

    const aPrimeNovDefault = SigmaBarrel.runModeAPrimeWindow({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvLong),
      policy: SIGMA_POLICY_HF_SHIPPED,
      blockSize: 4,
      commitStride: 4,
      guidanceScale: 2.0,
      numPhases: 1,
      seed: 4242,
    }).steps[0].eUncond;
    const aPrimeNovAtT = SigmaBarrel.runModeAPrimeWindow({
      weights: W_C1,
      kvCache: cloneKvCacheSlab(kvLong),
      policy: SIGMA_POLICY_HF_SHIPPED,
      blockSize: 4,
      commitStride: 4,
      guidanceScale: 2.0,
      numPhases: 1,
      seed: 4242,
      uncondPositionOffset: T,
    }).steps[0].eUncond;
    expect(aPrimeNovDefault).toEqual(aPrimeNovAtT);

    const paperDefault = evalModeAU(SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL);
    const paperAt0 = evalModeAU(SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL, 0);
    expect(paperDefault).toEqual(paperAt0);
  });

  it('SIGMA-V39 & V40: rejects invalid Mode D scheduleKind with RangeError and documents dtype="auto" + mps float64 caveats in S21/S23', async () => {
    const badKind = 'bernstein' as unknown as SigmaBarrel.SigmaScheduleKind;
    expect(() =>
      runModeDSync({
        weights: W_C1,
        promptTokenIds: [10, 11],
        candidateTokenIds: [12, 13],
        kDiff: 4,
        kRec: 2,
        scheduleKind: badKind,
      }),
    ).toThrow(RangeError);
    await expect(
      runModeDCooperative({
        weights: W_C1,
        promptTokenIds: [10, 11],
        candidateTokenIds: [12, 13],
        kDiff: 4,
        kRec: 2,
        scheduleKind: badKind,
      }),
    ).rejects.toThrow(RangeError);

    const s21 = SigmaBarrel.getSigmaLedgerEntry('S21');
    const s23 = SigmaBarrel.getSigmaLedgerEntry('S23');
    expect(s21.hfBehavior).toContain('dtype="auto"');
    expect(s21.hfBehavior).toContain('"torch_dtype": "bfloat16"');
    expect(s23.hfBehavior).toContain('torch.float64');
    expect(s23.hfBehavior).toContain('mps');
  });
});
