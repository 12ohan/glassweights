import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  computeCanonicalWeightsDigest,
  createMiniModelForArm,
  denoiseSingleBlock,
  prefillPromptForMiniModel,
  runMiniMbeRollbackCheck,
  runMiniSamplerBlock,
} from '../src/tt209m/miniEngine';
import {
  assembleMbeSlotTable,
  buildDct2Basis,
  computeCrossD4Bias,
  computeD4BiasPerBlock,
  computeD4Params,
  computeDctSlotTable,
  computeEdlmImportanceWeights,
  d2RegTwoTowerAttention,
  dilutionTowerALayerPrefill,
  exactEntropyFp32,
  forwardCaseBCrossAttention,
  projectCaseBBridgeKv,
  sampleCategoricalFp64,
} from '../src/tt209m/operators';
import { sha1Hex, sha256Hex, utf8Bytes } from '../src/tt209m/prng';
import { CORE_ARM_IDS, TT209M_MINI_CONFIG } from '../src/tt209m/types';

const ROOT = resolve(__dirname, '..');
const SPEC_PATH = resolve(ROOT, 'src/tt209m/data/spec_and_telemetry.json');
const TRACES_PATH = resolve(ROOT, 'src/tt209m/data/traces.json');
const PARITY_PATH = resolve(ROOT, 'tests/fixtures/tt209m-reference-math-parity.json');

interface ParityFixture {
  readonly schemaVersion: string;
  readonly cat01_config_and_digest: {
    readonly framingPrefix: string;
    readonly seed: number;
    readonly miniConfig: typeof TT209M_MINI_CONFIG;
    readonly canonicalWeightCount: number;
    readonly canonicalWeightsSha256: string;
  };
  readonly cat02_dct2_slots: {
    readonly basisCondBySlots: Record<string, number>;
    readonly basisOrthoMaxErrBySlots: Record<string, number>;
    readonly maxAbsDeviationFromOne: number;
    readonly phi4: number[][];
    readonly wSlot4: number[][];
    readonly delta4: number[][];
    readonly eSlot4: number[][];
    readonly zeroRightSlotTailMaxAbs: number;
    readonly tiledLeftRightCosine: number[];
  };
  readonly cat03_dilution_attention_cblk: {
    readonly qA: number[][][][];
    readonly kA: number[][][][];
    readonly vA: number[][][][];
    readonly validMask: boolean[];
    readonly chunkId: number[];
    readonly contiguous: {
      readonly oA: number[][][][];
      readonly cBlk: number[][][][];
      readonly block0MaxAbsCBlk: number;
      readonly paddedKeyMaxCBlk: number;
    };
    readonly spliced2x4: {
      readonly oA: number[][][][];
      readonly cBlk: number[][][][];
    };
  };
  readonly cat04_option2c_d4_bias: {
    readonly uBeta: number[][];
    readonly uTau: number[][];
    readonly beta: number[][];
    readonly tauClipped: number[][];
    readonly d4BiasLayer0PerBlock: number[][][][];
    readonly d4BiasLayer0Opt2cShape: number[];
    readonly d2RegOutput: number[][][][];
    readonly d2RegAttnRowSumMaxErr: number;
  };
  readonly cat05_case_b_bridge_cross_d4: {
    readonly weights: {
      readonly gamma_k: number[][][][];
      readonly gamma_v: number[][][][];
      readonly a_k: number[][];
      readonly b_k: number[][];
      readonly a_v: number[][];
      readonly b_v: number[][];
      readonly alpha: number[][][][];
      readonly u_dil: number[][];
      readonly u_tau: number[][];
    };
    readonly qUnrot: number[][][][];
    readonly kA: number[][][][];
    readonly vA: number[][][][];
    readonly cBlk: number[][][][];
    readonly kTilde: number[][][][];
    readonly vTilde: number[][][][];
    readonly crossD4Bias: number[][][][];
    readonly gatedCrossWithPrior: number[][][][];
    readonly noPriorGuard: {
      readonly hasPrior: boolean;
      readonly allFinite: boolean;
      readonly maxAbsOutput: number;
      readonly gatedCrossNoPrior: number[][][][];
    };
  };
  readonly cat06_mbe_k2_rollback: {
    readonly promptIds: number[];
    readonly anchorTok: number;
    readonly commitPrevIds: number[];
    readonly sha1Before: string;
    readonly sha1AfterReadonly: string;
    readonly firewallSha1Invariant: boolean;
    readonly max_kv_err: number;
    readonly max_committed_err: number;
    readonly naiveTruncationBaselineGap: number;
  };
  readonly cat07_samplers_s2d2_edlm: {
    readonly sampleLogits: number[][];
    readonly exactEntropyTemp09: number[];
    readonly categoricalTemp09Tokens: number[];
    readonly categoricalTemp09Probs: number[];
    readonly categoricalGreedyTokens: number[];
    readonly categoricalGreedyProbs: number[];
    readonly edlmFormulaVector: {
      readonly logPa: number[];
      readonly logPb: number[];
      readonly weights: number[];
      readonly essExactFp64: number;
    };
    readonly miniBlockDecode: {
      readonly staticTokens: number[];
      readonly s2d2RejectTokens: number[];
      readonly edlmK4Tokens: number[];
      readonly edlmK4Ess: number;
    };
  };
  readonly cat08_mini_dual_tower_4arm_forward: {
    readonly promptIds: number[];
    readonly blockInputIds: number[];
    readonly arms: Record<
      string,
      {
        readonly weightsSha256: string;
        readonly cacheSha1: string;
        readonly allFinite: boolean;
        readonly logitsRealVocab: number[][];
        readonly top5Indices: number[][];
        readonly top5Logits: number[][];
      }
    >;
  };
}

function flatten(nested: unknown): number[] {
  const out: number[] = [];
  const walk = (x: unknown): void => {
    if (typeof x === 'number') {
      out.push(x);
    } else if (Array.isArray(x)) {
      for (const item of x) walk(item);
    }
  };
  walk(nested);
  return out;
}

function maxAbsDiff(actual: ArrayLike<number>, expected: ArrayLike<number>): number {
  expect(actual.length).toBe(expected.length);
  let maxErr = 0;
  for (let i = 0; i < actual.length; i++) {
    const d = Math.abs(actual[i]! - expected[i]!);
    if (d > maxErr) maxErr = d;
  }
  return maxErr;
}

const parity = JSON.parse(readFileSync(PARITY_PATH, 'utf8')) as ParityFixture;

describe('TT209M Reference Math Parity (MLX-Vector Checks + Frozen-Fixture Contract & TS Self-Consistency)', () => {
  it('verifies DAG SHA-256 locks and pure-TS SHA-1 / SHA-256 parity against node:crypto', () => {
    const specBytes = readFileSync(SPEC_PATH);
    const tracesBytes = readFileSync(TRACES_PATH);
    const parityBytes = readFileSync(PARITY_PATH);

    const spec = JSON.parse(specBytes.toString('utf8'));
    const traces = JSON.parse(tracesBytes.toString('utf8'));

    const parityShaNode = createHash('sha256').update(parityBytes).digest('hex');
    const tracesShaNode = createHash('sha256').update(tracesBytes).digest('hex');
    expect(spec.provenance.companionFiles.parityFixtureSha256).toBe(parityShaNode);
    expect(spec.provenance.companionFiles.tracesSha256).toBe(tracesShaNode);
    expect(traces.parityFixtureSha256).toBe(parityShaNode);

    // Pure-TS synchronous SHA-1 and SHA-256 match node:crypto bit-for-bit
    const probeBytes = utf8Bytes('TT209M-MINI-F32-V1\ncheck-sync-digest');
    expect(sha256Hex([probeBytes])).toBe(createHash('sha256').update(probeBytes).digest('hex'));
    expect(sha1Hex([probeBytes])).toBe(createHash('sha1').update(probeBytes).digest('hex'));
    expect(sha256Hex([parityBytes])).toBe(parityShaNode);
  });

  it('cat01 [Contract + TS Self-Consistency]: matches TT209M_MINI_CONFIG 1:1 and produces repeatable TS canonical weight digests', () => {
    // Frozen Step 1 fixture (Option A) checks config schema & framing; Step 1 did not export
    // miniature weight arrays for cat01, so TS digest repeatability is verified here.
    expect(parity.schemaVersion).toBe('tt209m-glassweights-parity-v1');
    expect(TT209M_MINI_CONFIG).toEqual(parity.cat01_config_and_digest.miniConfig);
    expect(parity.cat01_config_and_digest.framingPrefix).toBe('TT209M-MINI-F32-V1\n');
    expect(parity.cat01_config_and_digest.canonicalWeightCount).toBe(36);

    const m1 = createMiniModelForArm('arm3_dilution', 20261204);
    const m2 = createMiniModelForArm('arm3_dilution', 20261204);
    expect(m1.weightsDigestSha256).toBe(m2.weightsDigestSha256);
    expect(computeCanonicalWeightsDigest(m1)).toBe(m1.weightsDigestSha256);
  });

  it('cat02 [MLX-Vector Parity]: DCT-II basis (4,9,16,17,33) orthonormality, phi4/eSlot4 parity & MBE tiled cosine vs MLX', () => {
    for (const n of [4, 9, 16, 17, 33]) {
      const phi = buildDct2Basis(n);
      let orthoErr = 0;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          let dot = 0;
          for (let k = 0; k < n; k++) {
            dot += phi[i * n + k]! * phi[j * n + k]!;
          }
          const target = i === j ? 1.0 : 0.0;
          orthoErr = Math.max(orthoErr, Math.abs(dot - target));
        }
      }
      expect(orthoErr).toBeLessThan(1e-5);
      expect(parity.cat02_dct2_slots.basisCondBySlots[`cond_n${n}`]).toBeCloseTo(1.0, 5);
    }

    const phi4 = buildDct2Basis(4);
    expect(maxAbsDiff(phi4, flatten(parity.cat02_dct2_slots.phi4))).toBeLessThan(1e-6);

    const wSlot4 = Float32Array.from(flatten(parity.cat02_dct2_slots.wSlot4));
    const delta4 = Float32Array.from(flatten(parity.cat02_dct2_slots.delta4));
    const eSlot4 = computeDctSlotTable(phi4, wSlot4, delta4, 4, 16);
    expect(maxAbsDiff(eSlot4, flatten(parity.cat02_dct2_slots.eSlot4))).toBeLessThan(1e-6);

    const zeroRight = assembleMbeSlotTable(eSlot4, 4, 4, 16, false, true);
    let tailMax = 0;
    for (let i = 4 * 16; i < zeroRight.length; i++) {
      tailMax = Math.max(tailMax, Math.abs(zeroRight[i]!));
    }
    expect(tailMax).toBe(0.0);
    expect(parity.cat02_dct2_slots.zeroRightSlotTailMaxAbs).toBe(0.0);

    const tiled = assembleMbeSlotTable(eSlot4, 4, 4, 16, false, false);
    for (let slot = 0; slot < 4; slot++) {
      let dot = 0;
      let nL = 0;
      let nR = 0;
      for (let d = 0; d < 16; d++) {
        const a = tiled[slot * 16 + d]!;
        const b = tiled[(slot + 4) * 16 + d]!;
        dot += a * b;
        nL += a * a;
        nR += b * b;
      }
      expect(dot / Math.sqrt(nL * nR)).toBeCloseTo(
        parity.cat02_dct2_slots.tiledLeftRightCosine[slot]!,
        5,
      );
    }
  });

  it('cat03 [MLX-Vector Parity]: Dilution Tower A prefill oA & per-block c_blk (contiguous & 2x4 spliced) vs MLX', () => {
    const c3 = parity.cat03_dilution_attention_cblk;
    const qA = Float32Array.from(flatten(c3.qA));
    const kA = Float32Array.from(flatten(c3.kA));
    const vA = Float32Array.from(flatten(c3.vA));
    const docId = [0, 0, 0, 0, 0, 0, 0, 0];

    const contig = dilutionTowerALayerPrefill(
      qA,
      kA,
      vA,
      1,
      4,
      8,
      4,
      docId,
      c3.validMask,
      c3.chunkId,
      [false],
      4,
    );
    // Note: Apple Silicon M5 Ultra `mx.gpu` matmul (`q @ k^T`, `a_a @ v_a`) uses ~10-bit Metal tensor precision
    // (~8.14e-4 on oA, ~1.30e-4 on cBlk vs exact IEEE-754 FP32 CPU).
    expect(maxAbsDiff(contig.oA, flatten(c3.contiguous.oA))).toBeLessThan(1.5e-3);
    expect(maxAbsDiff(contig.cBlk, flatten(c3.contiguous.cBlk))).toBeLessThan(5e-4);
    expect(c3.contiguous.block0MaxAbsCBlk).toBe(0.0);
    expect(c3.contiguous.paddedKeyMaxCBlk).toBe(0.0);

    const spliced = dilutionTowerALayerPrefill(
      qA,
      kA,
      vA,
      1,
      4,
      8,
      4,
      docId,
      c3.validMask,
      c3.chunkId,
      [true],
      4,
    );
    expect(maxAbsDiff(spliced.oA, flatten(c3.spliced2x4.oA))).toBeLessThan(1.5e-3);
    expect(maxAbsDiff(spliced.cBlk, flatten(c3.spliced2x4.cBlk))).toBeLessThan(5e-4);
  });

  it('cat04 [MLX-Vector Parity: D4 bias | TS Self-Consistency: D2-reg]: Option 2C D4 bias vs MLX & D2-reg row-sum self-check', () => {
    const c4 = parity.cat04_option2c_d4_bias;
    const uBeta = Float32Array.from(flatten(c4.uBeta));
    const uTau = Float32Array.from(flatten(c4.uTau));
    const { beta, tauClipped, invTau } = computeD4Params(uBeta, uTau);

    expect(maxAbsDiff(beta, flatten(c4.beta))).toBeLessThan(1e-5);
    expect(maxAbsDiff(tauClipped, flatten(c4.tauClipped))).toBeLessThan(1e-5);

    const cBlkL0 = Float32Array.from(flatten(parity.cat03_dilution_attention_cblk.contiguous.cBlk));
    const d4Bias = computeD4BiasPerBlock(
      beta.subarray(0, 4),
      invTau.subarray(0, 4),
      cBlkL0,
      1,
      4,
      2,
      8,
    );
    expect(maxAbsDiff(d4Bias, flatten(c4.d4BiasLayer0PerBlock))).toBeLessThan(1e-5);
    expect(c4.d2RegAttnRowSumMaxErr).toBeLessThan(1e-5);

    // Frozen Step 1 fixture (Option A) does not export D2-reg Q/K/V inputs; verify fixture scalar + TS row-sum self-consistency
    const zeros = new Float32Array(1 * 4 * 4 * 4);
    const c1 = new Float32Array(1 * 4 * 1 * 4);
    const bmask = new Array<boolean>(4 * 8).fill(true);
    const vq = [true, true, true, true];
    const d2 = d2RegTwoTowerAttention(zeros, zeros, zeros, zeros, zeros, c1, bmask, vq, 1, 4, 4, 4, 4, 4, 0.5);
    for (let h = 0; h < 4; h++) {
      for (let q = 0; q < 4; q++) {
        let sum = 0;
        for (let k = 0; k < 8; k++) sum += d2.attn[(h * 4 + q) * 8 + k]!;
        expect(Math.abs(sum - 1.0)).toBeLessThan(1e-5);
      }
    }
  });

  it('cat05 [MLX-Vector Parity]: Case B bridge KV projection, Cross-D4 bias, split-softmax & has_prior=False guard vs MLX', () => {
    const c5 = parity.cat05_case_b_bridge_cross_d4;
    const weights = {
      gammaK: Float32Array.from(flatten(c5.weights.gamma_k)),
      gammaV: Float32Array.from(flatten(c5.weights.gamma_v)),
      aK: Float32Array.from(flatten(c5.weights.a_k)),
      bK: Float32Array.from(flatten(c5.weights.b_k)),
      aV: Float32Array.from(flatten(c5.weights.a_v)),
      bV: Float32Array.from(flatten(c5.weights.b_v)),
      alpha: Float32Array.from(flatten(c5.weights.alpha)),
      uDil: Float32Array.from(flatten(c5.weights.u_dil)),
      uTau: Float32Array.from(flatten(c5.weights.u_tau)),
    };
    const qUnrot = Float32Array.from(flatten(c5.qUnrot));
    const kA = Float32Array.from(flatten(c5.kA));
    const vA = Float32Array.from(flatten(c5.vA));
    const cBlk = Float32Array.from(flatten(c5.cBlk));

    // Note: Apple Silicon M5 Ultra `mx.gpu` matmul (`(x_flat @ a) @ b` and `-w_dil @ u_a`) uses ~10-bit Metal tensor precision
    // (~1.24e-3 on kTilde, ~3.29e-3 on vTilde, and ~2.49e-3 on crossD4Bias vs exact IEEE-754 FP32 CPU).
    const { kTilde, vTilde } = projectCaseBBridgeKv(kA, vA, weights, 1, 4, 4, 4, 4, 4, 4);
    expect(maxAbsDiff(kTilde, flatten(c5.kTilde))).toBeLessThan(2e-3);
    expect(maxAbsDiff(vTilde, flatten(c5.vTilde))).toBeLessThan(5e-3);

    const crossBias = computeCrossD4Bias(weights.uDil, weights.uTau, cBlk, 1, 4, 4, 1, 4, 4);
    expect(maxAbsDiff(crossBias, flatten(c5.crossD4Bias))).toBeLessThan(5e-3);

    const allowAll = new Array<boolean>(4 * 4).fill(true);
    const outWithPrior = forwardCaseBCrossAttention(
      qUnrot,
      kA,
      vA,
      weights,
      allowAll,
      1,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      0.5,
      cBlk,
      4,
    );
    expect(maxAbsDiff(outWithPrior, flatten(c5.gatedCrossWithPrior))).toBeLessThan(5e-3);

    const allowNone = new Array<boolean>(4 * 4).fill(false);
    const outNoPrior = forwardCaseBCrossAttention(
      qUnrot,
      kA,
      vA,
      weights,
      allowNone,
      1,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      0.5,
      cBlk,
      4,
    );
    let maxNoPrior = 0;
    for (let i = 0; i < outNoPrior.length; i++) {
      expect(Number.isFinite(outNoPrior[i]!)).toBe(true);
      maxNoPrior = Math.max(maxNoPrior, Math.abs(outNoPrior[i]!));
    }
    expect(maxNoPrior).toBe(0.0);
    expect(c5.noPriorGuard.allFinite).toBe(true);
    expect(c5.noPriorGuard.maxAbsOutput).toBe(0.0);
  });

  it('cat06 [Fixture Contract + TS Self-Consistency]: K=2 MBE rollback SHA-1 firewall & < 1e-5 committed error vs naive gap', () => {
    // Frozen Step 1 fixture (Option A) records scalar rollback bounds without exporting mini weights;
    // verify both fixture contract scalars and TS live miniature rollback self-consistency.
    const c6 = parity.cat06_mbe_k2_rollback;
    expect(c6.firewallSha1Invariant).toBe(true);
    expect(c6.max_kv_err).toBe(0.0);
    expect(c6.max_committed_err).toBeLessThan(1e-5);
    expect(c6.naiveTruncationBaselineGap).toBeGreaterThan(0.5);

    const liveRb = runMiniMbeRollbackCheck('arm3_dilution');
    expect(liveRb.firewallSha1Invariant).toBe(true);
    expect(liveRb.sha1Before).toBe(liveRb.sha1AfterReadonly);
    expect(liveRb.maxKvErr).toBe(0.0);
    expect(liveRb.maxCommittedErr).toBeLessThan(1e-5);
    expect(liveRb.naiveTruncationCommittedErr).toBeGreaterThan(0.1);
  });

  it('cat07 [MLX-Vector Parity: Entropy/Greedy/EDLM Formula | TS Self-Consistency: Mini Samplers]: FP32 entropy, FP64 greedy & EDLM ESS vs MLX', () => {
    const c7 = parity.cat07_samplers_s2d2_edlm;
    const sampleLogits = Float32Array.from(flatten(c7.sampleLogits));
    const ent = exactEntropyFp32(sampleLogits, 4, 60, 0.9, 60);
    expect(maxAbsDiff(ent, c7.exactEntropyTemp09)).toBeLessThan(1e-5);

    const greedy = sampleCategoricalFp64(sampleLogits, 4, 60, [0, 0, 0, 0], 0.0, 60);
    expect(Array.from(greedy.tokens)).toEqual(c7.categoricalGreedyTokens);
    expect(maxAbsDiff(greedy.probs, c7.categoricalGreedyProbs)).toBeLessThan(1e-6);

    const edlm = computeEdlmImportanceWeights(
      c7.edlmFormulaVector.logPa,
      c7.edlmFormulaVector.logPb,
    );
    expect(maxAbsDiff(edlm.weights, c7.edlmFormulaVector.weights)).toBeLessThan(1e-12);
    expect(Math.abs(edlm.essExactFp64 - c7.edlmFormulaVector.essExactFp64)).toBeLessThan(1e-12);

    // Frozen Step 1 fixture (Option A) omits uniform RNG draws for stochastic/edlmK4 miniBlockDecode;
    // verify TS miniature block samplers across static_t16, s2d2_reject_only, and edlm_k8 (kDrafts=8, 1 batched Tower A pass => 8*4+1 = 33 NFEs).
    expect(c7.miniBlockDecode.edlmK4Tokens).toHaveLength(4);
    for (const sk of ['static_t16', 's2d2_reject_only', 'edlm_k8'] as const) {
      const res = runMiniSamplerBlock('arm3_dilution', sk);
      expect(res.tokens).toHaveLength(4);
      expect(res.nfe).toBeGreaterThan(0);
      expect(Number.isFinite(res.ess)).toBe(true);
      for (const tok of res.tokens) {
        expect(tok).toBeGreaterThanOrEqual(0);
        expect(tok).toBeLessThan(TT209M_MINI_CONFIG.vReal);
      }
      if (sk === 'edlm_k8') {
        expect(res.nfe).toBe(8 * TT209M_MINI_CONFIG.blockSize + 1);
        expect(res.ess).toBeGreaterThanOrEqual(1.0);
        expect(res.ess).toBeLessThanOrEqual(8.0 + 1e-9);
      }
    }
  });

  it('cat08 [Fixture Contract + TS Self-Consistency]: executes full 2-layer dual-tower TS forward deterministically across all 4 core arms', () => {
    // Frozen Step 1 fixture (Option A) did not export miniature weights for cat08; verifies fixture finiteness + TS repeat determinism.
    const c8 = parity.cat08_mini_dual_tower_4arm_forward;
    for (const armId of CORE_ARM_IDS) {
      expect(c8.arms[armId]?.allFinite).toBe(true);
      const model = createMiniModelForArm(armId, 20261204);
      const { cache, anchorTok } = prefillPromptForMiniModel(model, c8.promptIds);
      const logits = denoiseSingleBlock(model, c8.blockInputIds, cache, {
        blockOffset: TT209M_MINI_CONFIG.blockSize,
        blockSize: TT209M_MINI_CONFIG.blockSize,
        anchorTok,
      });
      expect(logits).toHaveLength(4 * TT209M_MINI_CONFIG.vReal);
      for (let i = 0; i < logits.length; i++) {
        expect(Number.isFinite(logits[i]!)).toBe(true);
      }

      // Deterministic repeat
      const logitsRepeat = denoiseSingleBlock(model, c8.blockInputIds, cache, {
        blockOffset: TT209M_MINI_CONFIG.blockSize,
        blockSize: TT209M_MINI_CONFIG.blockSize,
        anchorTok,
      });
      expect(maxAbsDiff(logits, logitsRepeat)).toBe(0.0);
    }
  });
});
